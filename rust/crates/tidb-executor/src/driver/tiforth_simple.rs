//! #refine:#390, never merged: the simplest connection of a host to the core.
//!
//! Read: one task at a time, on its own thread, reads a page, converts it and lets
//! the next task read before it goes on with the page. Write: the task that computed
//! a page writes it as a host chunk into a ring of twice as many places as there are
//! tasks, by the page's number. Take: the thread in Next swaps the chunks out of the
//! ring in order. That thread drives the run too, while it has nothing to take. No
//! rule chooses anything by time or amount of data. Memory is not accounted for
//! (`Unaccounted`), or each thread has its part of the account (`Account`), or it is
//! charged as today; its chunks never are.

use super::pipeline_run::{DispatchError, DispatchHost, PipelineRun};
use super::*;
use broken_pipeline::{
    Awaiter, Pipeline, Resumer, SharedAwaiter, SharedResumer, SinkOperator, SourceOperator, TaskHintType,
    TaskStatus,
};
use broken_pipeline_schedule::detail::CallbackResumer;
use std::pin::Pin;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::thread::Thread;
use std::time::Duration;
use tiforth_memory::{HostAllocator, HostBlock, HostRelease, MemoryError, RetainedLayout};
use tiforth_pipeline::wake::GroupWait;

/// Whether the statements that open from now on run this way.
pub(in crate::driver::physical_builder) fn on() -> bool {
    crate::r390::get(crate::r390::Rule::Simple) >= 2
}

/// How many pages a task reads in its turn.
fn pages() -> usize {
    usize::from(crate::r390::get(crate::r390::Rule::Pages)).max(1)
}

/// The memory of an operator whose charged memory is `charged`, on `tracker`, and its
/// account where each thread has a part of it.
pub(in crate::driver::physical_builder) fn memory(
    charged: HostMemory,
    tracker: impl FnOnce() -> Arc<tidb_memory::Tracker>,
) -> (HostMemory, Option<Arc<Account>>) {
    match crate::r390::get(crate::r390::Rule::Simple) {
        2 => (HostMemory::new(Arc::new(Unaccounted)), None),
        4 => {
            let account = Arc::new(Account {
                parts: std::array::from_fn(|_| Part::default()),
                charged: AtomicI64::new(0),
                tracker: tracker(),
            });
            (HostMemory::new(account.clone()), Some(account))
        }
        _ => (charged, None),
    }
}

/// A fresh block of `layout`, which `owner` releases.
fn block(
    layout: RetainedLayout,
    site: SiteId,
    owner: Arc<dyn HostRelease>,
) -> Result<HostBlock, MemoryError> {
    let own = layout.layout();
    let ptr = match own.size() {
        0 => std::ptr::without_provenance_mut(own.align()),
        // SAFETY: the size is not zero.
        _ => unsafe { std::alloc::alloc(own) },
    };
    let Some(ptr) = NonNull::new(ptr) else {
        std::alloc::handle_alloc_error(own)
    };
    // SAFETY: a fresh block of this layout, which both owners free as it was made.
    Ok(unsafe { HostBlock::from_raw_parts(ptr, layout, site, owner) })
}

/// # Safety
/// `block` made it with this layout.
unsafe fn free(ptr: NonNull<u8>, layout: RetainedLayout) {
    if layout.layout().size() != 0 {
        // SAFETY: as the caller says.
        unsafe { std::alloc::dealloc(ptr.as_ptr(), layout.layout()) };
    }
}

/// The allocator of the process, and no account.
struct Unaccounted;

impl HostAllocator for Unaccounted {
    fn allocate(
        self: Arc<Self>,
        layout: RetainedLayout,
        site: SiteId,
    ) -> Result<HostBlock, MemoryError> {
        block(layout, site, self)
    }
}

impl HostRelease for Unaccounted {
    unsafe fn release(&self, ptr: NonNull<u8>, layout: RetainedLayout, _: SiteId) {
        // SAFETY: `allocate` made it.
        unsafe { free(ptr, layout) };
    }
}

/// What one thread took less what it gave back, on a cache line of its own.
#[derive(Default)]
#[repr(align(128))]
struct Part(AtomicI64);

/// An account of which each thread writes its own part. The thread in Next adds them
/// up and charges the statement, once in each Next.
pub(in crate::driver::physical_builder) struct Account {
    parts: [Part; 64],
    charged: AtomicI64,
    tracker: Arc<tidb_memory::Tracker>,
}

impl Account {
    fn add(&self, bytes: i64) {
        static THREADS: AtomicUsize = AtomicUsize::new(0);
        thread_local!(static OWN: usize = THREADS.fetch_add(1, Relaxed) % 64);
        self.parts[OWN.with(|own| *own)].0.fetch_add(bytes, Relaxed);
    }

    fn settle(&self) {
        let now = self.parts.iter().map(|part| part.0.load(Relaxed)).sum();
        self.tracker.consume(now - self.charged.swap(now, Relaxed));
    }
}

impl Drop for Account {
    fn drop(&mut self) {
        self.tracker.consume(-self.charged.load(Relaxed));
    }
}

impl HostAllocator for Account {
    fn allocate(
        self: Arc<Self>,
        layout: RetainedLayout,
        site: SiteId,
    ) -> Result<HostBlock, MemoryError> {
        self.add(layout.layout().size() as i64);
        block(layout, site, self)
    }
}

impl HostRelease for Account {
    unsafe fn release(&self, ptr: NonNull<u8>, layout: RetainedLayout, _: SiteId) {
        self.add(-(layout.layout().size() as i64));
        // SAFETY: `allocate` made it.
        unsafe { free(ptr, layout) };
    }
}

/// The first error of the host's own in a run.
type Failed = Arc<Mutex<Option<ExecError>>>;

fn host_failed(failed: &Failed, error: ExecError) -> ArrowError {
    lock(failed).get_or_insert(error);
    ArrowError::ComputeError("the host failed".into())
}

/// What a run reads.
pub(in crate::driver::physical_builder) enum Input {
    Native(Native),
    /// The pages of members of the run's segment.
    Pages(Mutex<Box<dyn FnMut() -> Result<Option<Page>, ExecError> + Send>>),
}

/// A native child, whose pages have `schema`.
pub(in crate::driver::physical_builder) struct Native {
    next: Mutex<Box<dyn FnMut(&mut Chunk) -> Result<(), ExecError> + Send>>,
    empty: Box<dyn Fn() -> Chunk + Send + Sync>,
    types: Vec<FieldType>,
    schema: SchemaRef,
    memory: HostMemory,
    tape: Option<Tape>,
}

/// Measure without conversions (`Rule::Bare`): a run hands on the pages that an
/// earlier one of the same query converted, and the host takes its result as pages,
/// of which it reads the number of rows.
struct Tape {
    key: String,
    play: Option<Arc<Vec<Page>>>,
    at: AtomicUsize,
    record: Mutex<Vec<Page>>,
}

static TAPES: Mutex<Vec<(String, Arc<Vec<Page>>)>> = Mutex::new(Vec::new());

fn bare() -> bool {
    crate::r390::get(crate::r390::Rule::Bare) > 1
}

impl Tape {
    fn of(side: &str) -> Option<Self> {
        let key = format!("{} {side}", lock(&crate::r390::QUERY));
        let mut tapes = lock(&TAPES);
        tapes.retain(|(own, _)| own.split(' ').next() == key.split(' ').next());
        let play = tapes.iter().find(|(own, _)| *own == key);
        let play = play.map(|(_, pages)| pages.clone());
        bare().then(|| Self {
            key,
            play,
            at: AtomicUsize::new(0),
            record: Mutex::default(),
        })
    }
}

/// Runs `convert`, a conversion in (0) or out (1).
fn timed<T>(_way: usize, convert: impl FnOnce() -> T) -> T {
    let _start = std::time::Instant::now();
    let converted = convert();
    // CONVERTED
    converted
}

impl Input {
    pub(in crate::driver::physical_builder) fn native(
        side: &str,
        child: &dyn Executor,
        next: impl FnMut(&mut Chunk) -> Result<(), ExecError> + Send + 'static,
        schema: SchemaRef,
        memory: HostMemory,
    ) -> Self {
        let types = child.ret_field_types().to_vec();
        let (of, first, most) = (types.clone(), child.init_cap(), child.max_chunk_size());
        Self::Native(Native {
            next: Mutex::new(Box::new(next)),
            empty: Box::new(move || Chunk::new(&of, first, most)),
            types,
            schema,
            memory,
            tape: Tape::of(side),
        })
    }
}

impl Native {
    fn convert(&self, chunk: &Chunk) -> Result<Page, ArrowError> {
        timed(0, || {
            convert_input_page(chunk, &self.schema, &self.types, &self.memory, None, None)
        })
    }
}

/// What a task has read and not handed on.
#[derive(Default)]
struct Read {
    /// By their numbers; `None`: still a chunk.
    pages: VecDeque<(u64, Option<Page>)>,
    /// A chunk for each page of a turn.
    chunks: Vec<Chunk>,
    /// How many of them are converted.
    converted: usize,
}

#[derive(Default)]
struct Turn {
    /// The number of the next page.
    next: u64,
    reading: bool,
    ended: bool,
    waiting: VecDeque<SharedResumer>,
}

/// Of each task, the number of the page it read last.
type Numbers = Arc<[AtomicU64]>;

/// What the thread that reads has read, by number.
enum Fetch {
    Chunk(Chunk),
    Page(Page),
}

#[derive(Default)]
struct Fetched {
    started: bool,
    stopped: bool,
    /// The thread waits for room.
    full: bool,
    pages: VecDeque<(u64, Fetch)>,
    end: Option<Result<(), ArrowError>>,
    waiting: VecDeque<SharedResumer>,
    spare: Vec<Chunk>,
}

/// One thread that reads for all tasks of a source (`Rule::Reader`), up to `room`
/// pages ahead of them.
struct Reader {
    lane: LanePool,
    room: usize,
    fetched: Mutex<Fetched>,
    taken: Condvar,
}

impl Reader {
    fn stop(&self) {
        lock(&self.fetched).stopped = true;
        self.taken.notify_all();
        self.lane.wait();
    }
}

struct Source {
    turn: Mutex<Turn>,
    reader: Option<Arc<Reader>>,
    own: std::sync::Weak<Source>,
    input: Input,
    /// Of each task.
    read: Vec<Mutex<Read>>,
    /// How many pages a task reads in its turn.
    pages: usize,
    /// A task converts what it read once the next one reads.
    apart: bool,
    numbers: Numbers,
    failed: Failed,
}

impl Source {
    /// Reads the page `at` of a turn; `Some(None)`: it stays in its chunk for now.
    fn read(&self, own: &mut Read, at: usize) -> Result<Option<Option<Page>>, ArrowError> {
        let failed = |error| host_failed(&self.failed, error);
        let child = match &self.input {
            Input::Native(child) => child,
            Input::Pages(pages) => return Ok((lock(pages))().map_err(failed)?.map(Some)),
        };
        if let Some((tape, pages)) = (child.tape.as_ref()).and_then(|own| Some((own, own.play.as_ref()?))) {
            return Ok(pages.get(tape.at.fetch_add(1, Relaxed)).cloned().map(Some));
        }
        if own.chunks.len() == at {
            own.chunks.push((child.empty)());
        }
        let chunk = &mut own.chunks[at];
        (lock(&child.next))(chunk).map_err(failed)?;
        if let Some(tape) = &child.tape {
            if chunk.num_rows() == 0 {
                let pages = std::mem::take(&mut *lock(&tape.record));
                lock(&TAPES).push((tape.key.clone(), Arc::new(pages)));
                return Ok(None);
            }
            let page = child.convert(chunk)?;
            lock(&tape.record).push(page.clone());
            return Ok(Some(Some(page)));
        }
        Ok(match chunk.num_rows() {
            0 => None,
            _ if self.apart || self.reader.is_some() => Some(None),
            _ => Some(Some(child.convert(chunk)?)),
        })
    }

    /// Reads the whole input, on the thread of `reader`.
    fn fetch(&self, reader: &Reader) {
        let mut own = Read::default();
        for number in 0.. {
            let mut fetched = lock(&reader.fetched);
            while fetched.pages.len() >= reader.room && !fetched.stopped {
                fetched.full = true;
                fetched = reader.taken.wait(fetched).unwrap_or_else(|own| own.into_inner());
            }
            fetched.full = false;
            if fetched.stopped {
                return;
            }
            own.chunks.extend(fetched.spare.pop());
            drop(fetched);
            let read = self.read(&mut own, 0);
            let mut fetched = lock(&reader.fetched);
            let end = match read {
                Ok(Some(page)) => {
                    let page = page.map(Fetch::Page);
                    let page = page.unwrap_or_else(|| Fetch::Chunk(own.chunks.pop().expect("the chunk read")));
                    fetched.pages.push_back((number, page));
                    None
                }
                Ok(None) => Some(Ok(())),
                Err(error) => Some(Err(error)),
            };
            let (ended, all) = (end.is_some(), fetched.waiting.len());
            fetched.end = end;
            let woken: Vec<_> = fetched.waiting.drain(..if ended { all } else { all.min(1) }).collect();
            drop(fetched);
            woken.iter().for_each(|waiting| waiting.resume());
            if ended {
                return;
            }
        }
    }

    /// The next page that the thread of `reader` read.
    fn fetched(
        &self,
        reader: &Arc<Reader>,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let mut fetched = lock(&reader.fetched);
        if !fetched.started {
            fetched.started = true;
            let (own, of) = (self.own.upgrade().expect("a running source"), reader.clone());
            let started = reader.lane.submit_or_queue(move || own.fetch(&of));
            started.map_err(|()| ArrowError::ComputeError("no thread reads".into()))?;
        }
        let Some((number, page)) = fetched.pages.pop_front() else {
            if let Some(end) = &mut fetched.end {
                return std::mem::replace(end, Ok(())).map(|()| OpOutput::Finished(None));
            }
            let resumer = ctx.make_resumer()?;
            fetched.waiting.push_back(resumer.clone());
            return Ok(OpOutput::Blocked(resumer));
        };
        let full = fetched.full;
        drop(fetched);
        if full {
            reader.taken.notify_one();
        }
        self.numbers[task].store(number, Relaxed);
        let page = match (page, &self.input) {
            (Fetch::Page(page), _) => page,
            (Fetch::Chunk(chunk), Input::Native(child)) => {
                let page = child.convert(&chunk)?;
                lock(&reader.fetched).spare.push(chunk);
                page
            }
            (Fetch::Chunk(_), Input::Pages(_)) => unreachable!("pages are read as pages"),
        };
        Ok(OpOutput::SourcePipeHasMore(Batch::all(page)))
    }

    fn hand_on(&self, own: &mut Read, task: usize) -> Result<Option<OpOutput<Batch>>, ArrowError> {
        let Some((number, page)) = own.pages.pop_front() else {
            return Ok(None);
        };
        self.numbers[task].store(number, Relaxed);
        let page = match (page, &self.input) {
            (Some(page), _) => page,
            (None, Input::Native(child)) => {
                // The chunks of a turn are converted in the order they were read.
                let page = child.convert(&own.chunks[own.converted])?;
                own.converted += 1;
                page
            }
            (None, Input::Pages(_)) => unreachable!("pages are read as pages"),
        };
        if own.pages.is_empty() {
            own.converted = 0;
        }
        Ok(Some(OpOutput::SourcePipeHasMore(Batch::all(page))))
    }
}

impl SourceOperator<TiForthTypes> for Source {
    fn name(&self) -> &str {
        "simple read"
    }

    fn source(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        if let Some(reader) = &self.reader {
            return self.fetched(reader, ctx, task);
        }
        let mut own = lock(&self.read[task]);
        if let Some(page) = self.hand_on(&mut own, task)? {
            return Ok(page);
        }
        let mut turn = lock(&self.turn);
        if turn.ended {
            return Ok(OpOutput::Finished(None));
        }
        if turn.reading {
            let resumer = ctx.make_resumer()?;
            turn.waiting.push_back(resumer.clone());
            return Ok(OpOutput::Blocked(resumer));
        }
        turn.reading = true;
        let mut next = turn.next;
        drop(turn);
        let mut end = Ok(false);
        for at in 0..self.pages {
            match self.read(&mut own, at) {
                Ok(Some(page)) => own.pages.push_back((next, page)),
                Ok(None) => end = Ok(true),
                Err(error) => end = Err(error),
            }
            if !matches!(end, Ok(false)) {
                break;
            }
            next += 1;
        }
        let mut turn = lock(&self.turn);
        turn.reading = false;
        turn.ended = !matches!(end, Ok(false));
        turn.next = next;
        let woken = match turn.ended {
            true => turn.waiting.len(),
            false => turn.waiting.len().min(1),
        };
        let woken: Vec<_> = turn.waiting.drain(..woken).collect();
        drop(turn);
        woken.iter().for_each(|waiting| waiting.resume());
        end?;
        let page = self.hand_on(&mut own, task)?;
        Ok(page.unwrap_or(OpOutput::Finished(None)))
    }
}

/// The thread in Next, and whether it is to drive the run.
struct Consumer {
    thread: Mutex<Thread>,
    woken: AtomicBool,
}

impl Consumer {
    fn unpark(&self) {
        lock(&self.thread).unpark();
    }
}

impl std::task::Wake for Consumer {
    fn wake(self: Arc<Self>) {
        self.woken.store(true, SeqCst);
        self.unpark();
    }
}

#[derive(Default)]
struct Places {
    /// How many chunks the consumer took.
    taken: u64,
    /// Those after them.
    chunks: VecDeque<Option<Done>>,
    waiting: Vec<(u64, SharedResumer)>,
    /// Chunks to write to.
    spare: Vec<Chunk>,
}

/// A chunk of the result, and its pages where they are not converted.
type Done = (Chunk, Vec<Page>);

struct Ring {
    places: Mutex<Places>,
    room: u64,
    consumer: Arc<Consumer>,
}

impl Ring {
    /// Puts `chunk` in the place `at`; gives it back with what to wait for while
    /// there is no such place.
    fn put(
        &self,
        at: u64,
        chunk: Done,
        ctx: &TaskContext<TiForthTypes>,
    ) -> Result<Option<(Done, SharedResumer)>, ArrowError> {
        let mut places = lock(&self.places);
        if at >= places.taken + self.room {
            let resumer = ctx.make_resumer()?;
            places.waiting.push((at, resumer.clone()));
            return Ok(Some((chunk, resumer)));
        }
        let place = (at - places.taken) as usize;
        if places.chunks.len() <= place {
            places.chunks.resize_with(place + 1, || None);
        }
        places.chunks[place] = Some(chunk);
        drop(places);
        if place == 0 {
            self.consumer.unpark();
        }
        Ok(None)
    }

    /// Swaps the next chunk, if it is there, for the columns of `req`.
    fn take(&self, req: &mut Chunk) -> bool {
        let mut places = lock(&self.places);
        let Some((mut chunk, pages)) = places.chunks.front_mut().and_then(Option::take) else {
            return false;
        };
        places.chunks.pop_front();
        places.taken += 1;
        let end = places.taken + self.room;
        let mut woken = Vec::new();
        places.waiting.retain(|(at, waiting)| {
            let wait = *at >= end;
            if !wait {
                woken.push(waiting.clone());
            }
            wait
        });
        drop(places);
        woken.iter().for_each(|waiting| waiting.resume());
        req.swap_columns(&mut chunk);
        chunk.reset();
        // Without a conversion `chunk` has no columns, and what came for it does.
        if pages.is_empty() {
            lock(&self.places).spare.push(chunk);
        }
        true
    }
}

/// How the host receives pages.
pub(in crate::driver::physical_builder) struct Output {
    pub(in crate::driver::physical_builder) schema: SchemaRef,
    pub(in crate::driver::physical_builder) computed: Vec<bool>,
    pub(in crate::driver::physical_builder) times: Vec<(usize, (TimeType, i64))>,
    pub(in crate::driver::physical_builder) meta: ExecutorMeta,
    pub(in crate::driver::physical_builder) memory: HostMemory,
}

#[derive(Default)]
struct Writing {
    chunk: Option<Chunk>,
    pages: Vec<Page>,
    /// The place of the chunk, once nothing more goes into it.
    place: Option<u64>,
    /// The page whose rows from here on are not written.
    page: Option<(Page, usize)>,
}

struct Sink {
    ring: Arc<Ring>,
    output: Output,
    check: OutputCheck,
    bare: bool,
    tasks: Vec<Mutex<Writing>>,
    /// Each page makes one chunk, in the place of the page that its task read. Else
    /// a task fills its chunk across its pages, and the chunks have no order.
    numbers: Option<Numbers>,
    /// The next place, where the chunks have no order.
    next: AtomicU64,
    failed: Failed,
}

impl SinkOperator<TiForthTypes> for Sink {
    fn name(&self) -> &str {
        "simple write"
    }

    fn sink(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let mut own = lock(&self.tasks[task]);
        if let Some(page) = input {
            own.page = Some((materialize(&page, &self.output.memory)?, 0));
        }
        loop {
            if let Some(at) = own.place {
                let chunk = own.chunk.take().expect("a written chunk");
                let done = (chunk, std::mem::take(&mut own.pages));
                if let Some(((chunk, pages), resumer)) = self.ring.put(at, done, ctx)? {
                    (own.chunk, own.pages) = (Some(chunk), pages);
                    return Ok(OpOutput::Blocked(resumer));
                }
                own.place = None;
            }
            let Some((page, from)) = own.page.take() else {
                return Ok(OpOutput::PipeSinkNeedsMore);
            };
            let mut chunk = own.chunk.take().unwrap_or_else(|| {
                let spare = lock(&self.ring.places).spare.pop();
                spare.unwrap_or_else(|| match self.bare {
                    true => Chunk::new_empty_chunk(&[]),
                    false => self.output.meta.new_first_chunk(),
                })
            });
            let (rows, full) = (page.num_rows(), self.output.meta.max_chunk_size());
            let to = match self.numbers {
                Some(_) => rows,
                None => rows.min(from + full - chunk.num_rows()),
            };
            let columns = PageOutput {
                times: &self.output.times,
                ..PageOutput::passed(&self.output.schema, &self.output.computed)
            };
            let types = self.output.meta.ret_field_types();
            if self.bare {
                chunk.set_num_virtual_rows(chunk.num_rows() + to - from);
                own.pages.push(page.clone());
            } else {
                timed(1, || {
                    write_selection_page(&page, from..to, columns, types, &mut chunk, &self.check)
                })
                .map_err(|error| host_failed(&self.failed, error))?;
            }
            let filled = chunk.num_rows() == full;
            own.place = match &self.numbers {
                Some(numbers) => Some(numbers[task].load(Relaxed)),
                None => filled.then(|| self.next.fetch_add(1, Relaxed)),
            };
            own.chunk = Some(chunk);
            if to < rows {
                own.page = Some((page, to));
            }
        }
    }
}

struct Wait(Vec<SharedResumer>);

impl Awaiter for Wait {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Wait {
    fn of(wait: &SharedAwaiter) -> impl Iterator<Item = &CallbackResumer> {
        let wait: &Self = wait.as_any().downcast_ref().expect("the awaiter of this run");
        (wait.0.iter()).map(|own| own.as_any().downcast_ref().expect("its resumer"))
    }
}

/// The steps of a run on the pool whose threads the native workers have.
#[derive(Default)]
struct Steps {
    running: Mutex<usize>,
    idle: Condvar,
    stopped: AtomicBool,
}

struct Pool(Arc<Steps>);

impl GroupWait<ArrowError> for Pool {
    fn watch(&self, wait: &SharedAwaiter, notify: GroupNotify) -> Result<(), ArrowError> {
        for resumer in Wait::of(wait) {
            let notify = notify.clone();
            resumer.add_callback(move || notify.notify());
        }
        Ok(())
    }

    fn is_ready(&self, wait: &SharedAwaiter) -> Result<bool, ArrowError> {
        Ok(Wait::of(wait).any(|resumer| resumer.is_resumed()))
    }
}

impl DispatchHost<TiForthTypes> for Pool {
    async fn dispatch(
        &self,
        _: TaskHintType,
        step: impl FnOnce() -> TaskStatus + Send + 'static,
    ) -> Result<TaskStatus, ArrowError> {
        let (done, status) = oneshot::channel();
        let steps = self.0.clone();
        *lock(&steps.running) += 1;
        worker_pool::enqueue_public(Box::new(move || {
            match steps.stopped.load(SeqCst) {
                true => drop((step, done)),
                false => drop(done.send(step())),
            }
            let mut running = lock(&steps.running);
            *running -= 1;
            if *running == 0 {
                steps.idle.notify_all();
            }
        }));
        let stopped = |_| ArrowError::ComputeError("the run was stopped".into());
        status.await.map_err(stopped)
    }
}

async fn run(pipeline: &Pipeline<TiForthTypes>, tasks: usize, pool: &Pool) -> Result<(), ArrowError> {
    let context = Arc::new(TaskContext::<TiForthTypes>::new(
        (),
        Arc::new(|| Ok(Arc::new(CallbackResumer::default()) as SharedResumer)),
        Arc::new(|resumers| Ok(Arc::new(Wait(resumers)) as SharedAwaiter)),
    ));
    let steps = NonZeroUsize::new(256).expect("a number of steps");
    let run = PipelineRun::with_cpu_time_slice(steps, Duration::from_millis(5));
    let end = run.run(pipeline, tasks, context, pool, || Ok(())).await;
    end.map(drop).map_err(|error| match error {
        DispatchError::Callback(error) => error,
        error => ArrowError::ComputeError(format!("{error:?}")),
    })
}

fn pipeline(
    source: Arc<Source>,
    pipes: Vec<SharedPipeOp<TiForthTypes>>,
    sink: broken_pipeline::SharedSinkOp<TiForthTypes>,
) -> Pipeline<TiForthTypes> {
    let channel = broken_pipeline::PipelineChannel::new(source, pipes);
    Pipeline::new("simple", vec![channel], sink)
}

type Work = Pin<Box<dyn Future<Output = Result<(), ArrowError>> + Send>>;

/// The run of one opening.
pub(in crate::driver::physical_builder) struct Run {
    /// Until the run has ended.
    work: Option<Work>,
    steps: Arc<Steps>,
    readers: Mutex<Vec<Arc<Reader>>>,
    sink: Arc<Sink>,
    consumer: Arc<Consumer>,
    pub(in crate::driver::physical_builder) accounts: Vec<Arc<Account>>,
    error: Box<dyn Fn(ArrowError) -> ExecError + Send>,
}

impl Run {
    /// `pipes` over each page of `input`, in order.
    pub(in crate::driver::physical_builder) fn in_order(
        input: Input,
        pipes: Vec<SharedPipeOp<TiForthTypes>>,
        tasks: usize,
        output: Output,
        error: Box<dyn Fn(ArrowError) -> ExecError + Send>,
    ) -> Self {
        let (numbers, mut own) = (numbers(tasks), Self::new(tasks, output, error));
        Arc::get_mut(&mut own.sink).expect("not yet shared").numbers = Some(numbers.clone());
        let source = own.source(input, numbers);
        let pipeline = pipeline(source, pipes, own.sink.clone());
        let pool = Pool(own.steps.clone());
        own.work = Some(Box::pin(async move { run(&pipeline, tasks, &pool).await }));
        own
    }

    /// The join `join`, `inputs` and the tasks over each: the build side, then the other.
    pub(in crate::driver::physical_builder) fn join(
        join: tiforth_operator::hash_join::HashJoin,
        inputs: [(Input, Vec<SharedPipeOp<TiForthTypes>>, usize); 2],
        output: Output,
        error: Box<dyn Fn(ArrowError) -> ExecError + Send>,
    ) -> Self {
        let [(build, build_pipes, build_tasks), (probe, mut pipes, tasks)] = inputs;
        let mut own = Self::new(tasks, output, error);
        let build = own.source(build, numbers(build_tasks));
        let (probe, sink) = (own.source(probe, numbers(tasks)), own.sink.clone());
        let pool = Pool(own.steps.clone());
        own.work = Some(Box::pin(async move {
            let join = Arc::new(join);
            run(&pipeline(build, build_pipes, join.clone()), build_tasks, &pool).await?;
            pipes.push(Arc::new(join.probe()?));
            drop(join);
            run(&pipeline(probe, pipes, sink), tasks, &pool).await
        }));
        own
    }

    fn new(tasks: usize, output: Output, error: Box<dyn Fn(ArrowError) -> ExecError + Send>) -> Self {
        let consumer = Arc::new(Consumer {
            thread: Mutex::new(std::thread::current()),
            woken: AtomicBool::new(true),
        });
        let ring = Ring {
            places: Mutex::default(),
            room: (2 * tasks * pages()) as u64,
            consumer: consumer.clone(),
        };
        let sink = Sink {
            ring: Arc::new(ring),
            output,
            check: OutputCheck::default(),
            bare: bare(),
            tasks: (0..tasks).map(|_| Mutex::default()).collect(),
            numbers: None,
            next: AtomicU64::new(0),
            failed: Failed::default(),
        };
        Self {
            work: None,
            steps: Arc::default(),
            readers: Mutex::default(),
            sink: Arc::new(sink),
            consumer,
            accounts: Vec::new(),
            error,
        }
    }

    fn source(&self, input: Input, numbers: Numbers) -> Arc<Source> {
        let reader = (crate::r390::get(crate::r390::Rule::Reader) > 1).then(|| {
            Arc::new(Reader {
                lane: LanePool::new("tidb-tiforth-simple", 1),
                room: 2 * numbers.len(),
                fetched: Mutex::default(),
                taken: Condvar::new(),
            })
        });
        lock(&self.readers).extend(reader.clone());
        Arc::new_cyclic(|own| Source {
            own: own.clone(),
            reader,
            turn: Mutex::default(),
            input,
            read: numbers.iter().map(|_| Mutex::default()).collect(),
            pages: pages(),
            apart: crate::r390::get(crate::r390::Rule::Apart) > 1,
            numbers,
            failed: self.sink.failed.clone(),
        })
    }

    pub(in crate::driver::physical_builder) fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        req.grow_and_reset(self.sink.output.meta.max_chunk_size());
        *lock(&self.consumer.thread) = std::thread::current();
        self.accounts.iter().for_each(|account| account.settle());
        loop {
            if self.sink.ring.take(req) {
                return Ok(());
            }
            let Some(work) = &mut self.work else {
                // The chunks that no task filled.
                for own in &self.sink.tasks {
                    if let Some(mut chunk) = lock(own).chunk.take() {
                        if chunk.num_rows() > 0 {
                            req.swap_columns(&mut chunk);
                            break;
                        }
                    }
                }
                return Ok(());
            };
            if !self.consumer.woken.swap(false, SeqCst) {
                std::thread::park();
                continue;
            }
            let waker = Waker::from(self.consumer.clone());
            if let Poll::Ready(end) = work.as_mut().poll(&mut Context::from_waker(&waker)) {
                self.work = None;
                end.map_err(|error| {
                    let own = lock(&self.sink.failed).take();
                    own.unwrap_or_else(|| (self.error)(error))
                })?;
            }
        }
    }
}

impl Drop for Run {
    /// No task reads the child once this returns.
    fn drop(&mut self) {
        self.steps.stopped.store(true, SeqCst);
        lock(&self.readers).iter().for_each(|reader| reader.stop());
        self.work = None;
        let mut running = lock(&self.steps.running);
        while *running > 0 {
            running = self.steps.idle.wait(running).unwrap_or_else(|own| own.into_inner());
        }
    }
}

fn numbers(tasks: usize) -> Numbers {
    (0..tasks).map(|_| AtomicU64::new(0)).collect()
}
