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
    Awaiter, Pipeline, Resumer, SharedAwaiter, SharedResumer, SharedSinkOp, SharedSourceOp, SinkOperator, SourceOperator, TaskHintType,
    TaskStatus,
};
use broken_pipeline_schedule::detail::CallbackResumer;
use std::cell::Cell;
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

/// The thread in Next reads, computes and delivers (`Rule::Lead`).
fn leads() -> bool {
    crate::r390::get(crate::r390::Rule::Lead) > 1
}

/// How many pages a task reads in its turn.
fn pages() -> usize {
    usize::from(crate::r390::get(crate::r390::Rule::Pages)).max(1)
}

/// How many pages are read ahead, and how many places there are for results.
fn room(tasks: usize) -> usize {
    if leads() {
        return tasks;
    }
    match crate::r390::get(crate::r390::Rule::Room) {
        2.. => tasks,
        _ => 2 * tasks,
    }
}

/// A run has at most as many pages between its child and its parent as it has tasks,
/// as the native executors do (`Rule::Room` 3).
fn windowed() -> bool {
    crate::r390::get(crate::r390::Rule::Room) >= 3
}

/// Keeps `chunk`, whose rows are somewhere else now, for another page; or gives its
/// memory back at once (`Rule::Room` 4).
fn spared(chunk: Chunk, charged: &Chunks) -> Option<Chunk> {
    if crate::r390::get(crate::r390::Rule::Room) < 4 {
        return Some(chunk);
    }
    if let Some(account) = charged {
        account.seen(CHUNKS, -chunk.memory_usage());
        account.add(-chunk.memory_usage());
    }
    None
}

/// The memory of an operator whose charged memory is `charged`, on `tracker`, and its
/// account where each thread has a part of it.
pub(in crate::driver::physical_builder) fn memory(
    statement: &crate::StatementMemory,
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
                statement: statement.clone(),
                when: crate::r390::get(crate::r390::Rule::Settle),
                chunks: crate::r390::get(crate::r390::Rule::Charge) > 1,
                pages: crate::r390::get(crate::r390::Rule::Charge) == 3,
                sites: (crate::r390::get(crate::r390::Rule::Watch) > 1).then(Default::default),
                grows: Mutex::default(),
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
struct Part {
    bytes: AtomicI64,
    /// The most that `bytes` was since the statement's account last got it
    /// (`Rule::Settle` 4).
    most: AtomicI64,
}

/// A thread has less than this many bytes that the statement's account does not know
/// (`Rule::Settle` 2).
const STEP: i64 = 64 << 10;

/// An account of which each thread writes its own part. The thread in Next adds them
/// up and charges the statement, once in each Next; or each thread does for its own.
pub(in crate::driver::physical_builder) struct Account {
    parts: [Part; 64],
    charged: AtomicI64,
    tracker: Arc<tidb_memory::Tracker>,
    statement: crate::StatementMemory,
    when: u8,
    /// The chunks of the host are in it.
    chunks: bool,
    /// The pages that a run without conversions reads are in it, in place of chunks.
    pages: bool,
    /// `Rule::Watch`: what is live by where it was asked for, and that at the peak.
    sites: Option<Mutex<(Sites, Sites)>>,
    /// Its tables ask before they grow, one after the other, and spill if refused.
    grows: Mutex<bool>,
}

type Sites = std::collections::BTreeMap<(u16, u16), i64>;
/// The chunks of the host, and the pages that a run without conversions reads.
const CHUNKS: (u16, u16) = (0, 1);
const READ: (u16, u16) = (0, 2);

impl Account {
    /// As the native executors, a join does not charge the chunks it reads and hands
    /// on, and a Projection does (`Rule::Charge` 4).
    fn chunks(&self, ordered: bool) -> bool {
        self.chunks && (ordered || crate::r390::get(crate::r390::Rule::Charge) != 4)
    }

    /// What grows on it can spill instead (`Rule::Asks`).
    pub(in crate::driver::physical_builder) fn spills(&self) {
        *lock(&self.grows) = crate::r390::get(crate::r390::Rule::Asks) > 1;
    }

    /// The calling thread's.
    fn part(&self) -> &Part {
        static THREADS: AtomicUsize = AtomicUsize::new(0);
        thread_local!(static OWN: usize = THREADS.fetch_add(1, Relaxed) % 64);
        &self.parts[OWN.with(|own| *own)]
    }

    fn seen(&self, site: (u16, u16), bytes: i64) {
        let Some(sites) = &self.sites else { return };
        let (live, most) = &mut *lock(sites);
        *live.entry(site).or_default() += bytes;
        if bytes > 0 && live.values().sum::<i64>() > most.values().sum() {
            *most = live.clone();
        }
    }

    /// Whether the statement was charged, which may have reached its quota.
    fn add(&self, bytes: i64) -> bool {
        if self.when == 5 {
            return self.charge(bytes);
        }
        let part = self.part();
        let now = part.bytes.fetch_add(bytes, Relaxed) + bytes;
        if self.when == 4 && now > part.most.load(Relaxed) {
            part.most.store(now, Relaxed);
        }
        self.when == 2 && now.abs() >= STEP && self.charge(part.bytes.swap(0, Relaxed))
    }

    fn charge(&self, bytes: i64) -> bool {
        if bytes != 0 {
            self.charged.fetch_add(bytes, Relaxed);
            self.tracker.consume(bytes);
        }
        bytes > 0
    }

    /// The calling thread ends a page or a step.
    fn page(&self) -> Result<(), ExecError> {
        if !matches!(self.when, 3 | 4) {
            return Ok(());
        }
        let part = self.part();
        // What the page needed at most, and then what is left of it.
        let (most, now) = (part.most.swap(0, Relaxed), part.bytes.swap(0, Relaxed));
        // Near the quota it has to be right: what the others gave back since their last
        // page comes first.
        let session = self.statement.session_tracker();
        let soft = session.get_bytes_soft_limit();
        if soft > 0 && session.bytes_consumed().saturating_add(most) >= soft {
            let back = self.parts.iter().filter(|part| part.bytes.load(Relaxed) < 0);
            self.charge(back.map(|part| part.bytes.swap(0, Relaxed)).sum());
        }
        let charged = self.charge(most);
        let end = if charged { self.statement.check() } else { Ok(()) };
        if self.charge(now - most) && end.is_ok() {
            return Ok(self.statement.check()?);
        }
        Ok(end?)
    }

    /// The chunk `chunk` of the host, of which `charged` bytes are in the account, is
    /// to be in it as it is now.
    fn chunk(&self, chunk: &Chunk, charged: i64) -> Result<(), ExecError> {
        let more = chunk.memory_usage() - charged;
        self.seen(CHUNKS, more);
        if more != 0 && self.add(more) {
            self.statement.check()?;
        }
        Ok(())
    }

    /// No thread is at work: what they gave back since their last page.
    fn ends(&self) {
        if self.when > 2 {
            self.charge(self.parts.iter().map(|part| part.bytes.swap(0, Relaxed)).sum());
        }
    }

    fn settle(&self) {
        if self.when > 1 {
            return;
        }
        let now = self.parts.iter().map(|part| part.bytes.load(Relaxed)).sum();
        self.tracker.consume(now - self.charged.swap(now, Relaxed));
    }
}

impl Drop for Account {
    fn drop(&mut self) {
        if let Some(sites) = &self.sites {
            crate::r390::SITES.lock().unwrap().push(std::mem::take(&mut lock(sites).1));
        }
        self.tracker.consume(-self.charged.load(Relaxed));
    }
}

impl HostAllocator for Account {
    fn allocate(
        self: Arc<Self>,
        layout: RetainedLayout,
        site: SiteId,
    ) -> Result<HostBlock, MemoryError> {
        let bytes = layout.layout().size() as i64;
        self.seen((site.version(), site.site()), bytes);
        if self.add(bytes) && self.statement.check().is_err() {
            self.add(-bytes);
            return Err(MemoryError::Denied);
        }
        block(layout, site, self)
    }

    /// Below the soft limit alone, as the statement's allocator for groups that spill.
    fn allocate_growth(self: Arc<Self>, layout: RetainedLayout, site: SiteId) -> Result<HostBlock, MemoryError> {
        let grows = lock(&self.grows);
        let session = self.statement.session_tracker();
        let soft = session.get_bytes_soft_limit();
        if !*grows || soft <= 0 || self.statement.is_finished() {
            drop(grows);
            return self.allocate(layout, site);
        }
        // The account knows what this thread has, and then what it gets.
        self.page().map_err(|_| MemoryError::Denied)?;
        let more = layout.layout().size() as i64;
        // And what the others have in their pages now, which it does not know yet.
        let others: i64 = self.parts.iter().map(|part| part.bytes.load(Relaxed)).sum();
        let used = session.bytes_consumed().saturating_add(session.bytes_released()).saturating_add(others);
        if used.saturating_add(more) >= soft {
            return Err(MemoryError::Denied);
        }
        let block = self.clone().allocate(layout, site);
        self.page().map_err(|_| MemoryError::Denied)?;
        drop(grows);
        block
    }

    fn allocate_growth_to_limit(self: Arc<Self>, layout: RetainedLayout, site: SiteId) -> Result<HostBlock, MemoryError> {
        let asks = *lock(&self.grows) && !self.statement.allows_spill_buffer_past_query_quota(self.statement.session_tracker());
        if asks && !self.clone().has_room(layout, site) {
            return Err(MemoryError::Denied);
        }
        self.allocate(layout, site)
    }

    /// Asks for nothing, so that the question is not a part of the peak.
    fn has_room(self: Arc<Self>, layout: RetainedLayout, _: SiteId) -> bool {
        let session = self.statement.session_tracker();
        let (limit, more) = (session.get_bytes_limit(), layout.layout().size() as i64);
        limit <= 0 || session.bytes_consumed().saturating_add(more) < limit
    }
}

impl HostRelease for Account {
    unsafe fn release(&self, ptr: NonNull<u8>, layout: RetainedLayout, site: SiteId) {
        self.seen((site.version(), site.site()), -(layout.layout().size() as i64));
        self.add(-(layout.layout().size() as i64));
        // SAFETY: `allocate` made it.
        unsafe { free(ptr, layout) };
    }
}

/// The account of the host's chunks on one side of a run, if they are charged.
type Chunks = Option<Arc<Account>>;

/// What `chunk` holds, to be given to [`Account::chunk`] after it has changed.
fn held(chunks: &Chunks, chunk: &Chunk) -> i64 {
    chunks.as_ref().map_or(0, |_| chunk.memory_usage())
}

fn charge(chunks: &Chunks, chunk: &Chunk, charged: i64) -> Result<(), ExecError> {
    chunks.as_ref().map_or(Ok(()), |own| own.chunk(chunk, charged))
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

use crate::r390::TAPES;

use crate::r390::mark;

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

/// `Rule::Watch`: when a task or the thread that reads began to wait.
fn began() -> Option<std::time::Instant> {
    (crate::r390::get(crate::r390::Rule::Watch) > 1).then(std::time::Instant::now)
}

/// It goes on: 0, a task that waited for a page; 1, a task that waited for a place;
/// 2, the thread that reads, for room.
fn waited(what: usize, since: Option<std::time::Instant>) {
    if let Some(since) = since {
        crate::r390::WAITS[what].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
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
            tape: Some(side).filter(|side| !side.is_empty()).and_then(Tape::of),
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
    /// It is at work on a page of the reader.
    has: bool,
    waits: Option<std::time::Instant>,
    /// Measured as the chunk read would be, in a run without conversions.
    model: Option<Chunk>,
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
    /// How many pages the run is through with, if that is what the thread waits for.
    done: u64,
    end: Option<Result<(), ArrowError>>,
    waiting: VecDeque<SharedResumer>,
    /// `Rule::Inplace`: how many tasks wait on their threads.
    asleep: usize,
    spare: Vec<Chunk>,
    /// What is charged for the pages in the run, in a run without an order.
    sizes: VecDeque<i64>,
    /// `Rule::Lead`: the number of the next page, that of the oldest one that is not
    /// computed, and whether those from it on are.
    number: u64,
    oldest: u64,
    computed: VecDeque<bool>,
    /// The thread in Next sleeps, and has to know when it can read or compute.
    sleeps: bool,
}

/// The tasks of a run that have not started (`Rule::Start` 2): one starts for each page
/// that no started task waits for, and the others at the end of the input.
struct Gate {
    steps: Arc<Steps>,
    consumer: Arc<Consumer>,
    held: Mutex<Held>,
}

#[derive(Default)]
struct Held {
    first: VecDeque<Step>,
    /// How many tasks the driver has still to hand over.
    coming: usize,
    /// How many of those can start at once.
    pages: usize,
    ended: bool,
}

type Step = Box<dyn FnOnce() + Send>;

impl Gate {
    /// The driver hands over `step`. Its first one for each task comes before any
    /// second one.
    fn hand_over(&self, step: Step) {
        let mut held = lock(&self.held);
        if held.coming == 0 {
            drop(held);
            return self.steps.put(step, true);
        }
        held.coming -= 1;
        let starts = held.pages > 0;
        held.pages -= usize::from(starts);
        match starts || held.ended {
            // Without a page the thread in Next, which is here, does what is left.
            true => self.steps.put(step, starts),
            false => held.first.push_back(step),
        }
    }

    fn page(&self) {
        let mut held = lock(&self.held);
        match held.first.pop_front() {
            Some(step) => self.steps.put(step, true),
            None if held.coming > 0 => held.pages += 1,
            None => return,
        }
        drop(held);
        self.consumer.unpark();
    }

    fn end(&self) {
        let mut held = lock(&self.held);
        held.ended = true;
        for step in held.first.drain(..) {
            self.steps.put(step, false);
        }
        drop(held);
        self.consumer.unpark();
    }
}

/// One thread that reads for all tasks of a source (`Rule::Reader`), up to `room`
/// pages ahead of them.
struct Reader {
    lane: LanePool,
    room: usize,
    fetched: Mutex<Fetched>,
    taken: Condvar,
    /// `Rule::Inplace`: a page came, or the end.
    came: Condvar,
    /// Of the pages, if they are charged.
    charged: Chunks,
    gate: Option<Arc<Gate>>,
    consumer: Arc<Consumer>,
    steps: Arc<Steps>,
}

impl Reader {
    /// The run is through with one more page.
    fn through(&self) {
        if let Some(account) = &self.charged {
            let size = lock(&self.fetched).sizes.pop_front();
            account.seen(READ, -size.unwrap_or(0));
            account.add(-size.unwrap_or(0));
            crate::r390::HELD.fetch_sub(size.unwrap_or(0), Relaxed);
            let _ = account.page();
        }
        let mut fetched = lock(&self.fetched);
        fetched.done += 1;
        let full = fetched.full;
        drop(fetched);
        if full {
            self.taken.notify_one();
        }
    }

    fn stop(&self) {
        lock(&self.fetched).stopped = true;
        self.taken.notify_all();
        self.came.notify_all();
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
    /// `Rule::Lead`: of the thread in Next.
    own_read: Mutex<Read>,
    /// How many pages a task reads in its turn.
    pages: usize,
    /// A task converts what it read once the next one reads.
    apart: bool,
    windowed: bool,
    numbers: Numbers,
    failed: Failed,
    charged: Chunks,
    /// Each page makes one chunk, which the consumer takes in order.
    ordered: bool,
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
            // The child is read as in any run; only its conversion is left out.
            if crate::r390::get(crate::r390::Rule::Bare) > 2 {
                let mut before = 0;
                match own.chunks.get(at) {
                    Some(chunk) => before = held(&self.charged, chunk),
                    None => own.chunks.push((child.empty)()),
                }
                let chunk = &mut own.chunks[at];
                (lock(&child.next))(chunk).map_err(failed)?;
                charge(&self.charged, chunk, before).map_err(failed)?;
                self.charged.as_ref().map_or(Ok(()), |own| own.page()).map_err(failed)?;
                let page = (chunk.num_rows() > 0).then(|| pages[tape.at.fetch_add(1, Relaxed)].clone());
                assert!(page.as_ref().is_none_or(|page| page.num_rows() == chunk.num_rows()), "another page");
                return Ok(page.map(Some));
            }
            if self.charged.as_ref().is_some_and(|own| !own.pages) {
                let new = own.model.is_none();
                let model = own.model.get_or_insert_with(|| (child.empty)());
                let before = if new { 0 } else { held(&self.charged, std::hint::black_box(model)) };
                charge(&self.charged, std::hint::black_box(model), before).map_err(failed)?;
            }
            self.charged.as_ref().map_or(Ok(()), |own| own.page()).map_err(failed)?;
            return Ok(pages.get(tape.at.fetch_add(1, Relaxed)).cloned().map(Some));
        }
        let mut before = 0;
        match own.chunks.get(at) {
            Some(chunk) => before = held(&self.charged, chunk),
            None => own.chunks.push((child.empty)()),
        }
        let chunk = &mut own.chunks[at];
        (lock(&child.next))(chunk).map_err(failed)?;
        charge(&self.charged, chunk, before).map_err(failed)?;
        self.charged.as_ref().map_or(Ok(()), |own| own.page()).map_err(failed)?;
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
        mark("reader on");
        let mut own = Read::default();
        for number in 0.. {
            let mut fetched = lock(&reader.fetched);
            let full = |fetched: &Fetched| match self.windowed {
                true => number >= fetched.done + reader.room as u64,
                false => fetched.pages.len() >= reader.room,
            };
            let since = full(&fetched).then(began).flatten();
            while full(&fetched) && !fetched.stopped {
                fetched.full = true;
                fetched = reader.taken.wait(fetched).unwrap_or_else(|own| own.into_inner());
            }
            fetched.full = false;
            waited(2, since);
            if fetched.stopped {
                return;
            }
            own.chunks.extend(fetched.spare.pop());
            drop(fetched);
            let read = self.read(&mut own, 0);
            let mut fetched = lock(&reader.fetched);
            let end = match read {
                Ok(Some(page)) => {
                    if let (Some(account), Some(page)) = (&reader.charged, &page) {
                        let size = page.get_array_memory_size() as i64;
                        fetched.sizes.push_back(size);
                        account.seen(READ, size);
                        account.add(size);
                        crate::r390::HELD.fetch_add(size, Relaxed);
                        let _ = account.page();
                    }
                    let page = page.map(Fetch::Page);
                    let page = page.unwrap_or_else(|| Fetch::Chunk(own.chunks.pop().expect("the chunk read")));
                    fetched.pages.push_back((number, page));
                    None
                }
                Ok(None) => Some(Ok(())),
                Err(error) => Some(Err(error)),
            };
            let (ended, all) = (end.is_some(), fetched.waiting.len());
            mark(if ended { "input ended" } else { "page read" });
            fetched.end = end;
            let asleep = fetched.asleep;
            let woken: Vec<_> = fetched.waiting.drain(..if ended { all } else { all.min(usize::from(asleep == 0)) }).collect();
            drop(fetched);
            woken.iter().for_each(|waiting| waiting.resume());
            match asleep {
                0 => {}
                _ if ended => reader.came.notify_all(),
                _ => reader.came.notify_one(),
            }
            match &reader.gate {
                Some(gate) if ended => gate.end(),
                Some(gate) if woken.is_empty() && asleep == 0 => gate.page(),
                _ => {}
            }
            if ended {
                return;
            }
        }
    }

    /// `Rule::Lead`: whether the thread in Next can read one more page now.
    fn can_read(&self, reader: &Reader, fetched: &Fetched) -> bool {
        fetched.end.is_none() && match self.windowed {
            true => fetched.number < fetched.done + reader.room as u64,
            false => fetched.pages.len() < reader.room,
        }
    }

    /// `Rule::Lead`: whether the first page left is one for the thread in Next.
    fn mine(&self, fetched: &Fetched) -> bool {
        let awaited = if self.ordered { fetched.done } else { fetched.oldest };
        fetched.pages.front().is_some_and(|(number, _)| *number == awaited)
    }

    /// `Rule::Lead`: how many pages are left for the others.
    fn others(&self, fetched: &Fetched) -> usize {
        fetched.pages.len() - usize::from(self.mine(fetched))
    }

    /// `Rule::Lead`: the thread in Next reads a page.
    fn lead_reads(&self, reader: &Reader) {
        let mut own = lock(&self.own_read);
        let spare = lock(&reader.fetched).spare.pop();
        own.chunks.extend(spare);
        let read = self.read(&mut own, 0);
        let mut fetched = lock(&reader.fetched);
        let end = match read {
            Ok(Some(page)) => {
                if let (Some(account), Some(page)) = (&reader.charged, &page) {
                    let size = page.get_array_memory_size() as i64;
                    fetched.sizes.push_back(size);
                    account.seen(READ, size);
                    account.add(size);
                    crate::r390::HELD.fetch_add(size, Relaxed);
                    let _ = account.page();
                }
                let page = page.map(Fetch::Page);
                let page = page.unwrap_or_else(|| Fetch::Chunk(own.chunks.pop().expect("the chunk read")));
                let number = fetched.number;
                fetched.number += 1;
                fetched.computed.push_back(false);
                fetched.pages.push_back((number, page));
                None
            }
            Ok(None) => Some(Ok(())),
            Err(error) => Some(Err(error)),
        };
        mark(if end.is_some() { "input ended" } else { "page read" });
        fetched.end = end;
        let left = self.others(&fetched);
        let over = fetched.pages.is_empty() && fetched.end.is_some();
        drop(fetched);
        reader.steps.call(left);
        if over {
            reader.steps.everyone(false);
        }
    }

    /// `Rule::Lead`: the page that `task` goes on with.
    fn led(&self, reader: &Reader, ctx: &TaskContext<TiForthTypes>, task: ThreadId) -> Result<OpOutput<Batch>, ArrowError> {
        let had = std::mem::take(&mut lock(&self.read[task]).has);
        if had && !self.ordered && (self.windowed || reader.charged.is_some()) {
            reader.through();
        }
        let turn = TURN.get();
        let mut fetched = lock(&reader.fetched);
        if had && !self.ordered {
            let at = (self.numbers[task].load(Relaxed) - fetched.oldest) as usize;
            fetched.computed[at] = true;
            while fetched.computed.front() == Some(&true) {
                fetched.computed.pop_front();
                fetched.oldest += 1;
            }
        }
        let page = match turn {
            ELSEWHERE => fetched.pages.pop_front(),
            LEADS if self.mine(&fetched) => fetched.pages.pop_front(),
            _ => None,
        };
        let wakes = turn == ELSEWHERE && fetched.sleeps && (self.can_read(reader, &fetched) || self.mine(&fetched));
        fetched.sleeps &= !wakes;
        let left = fetched.pages.len();
        let over = page.is_some() && left == 0 && fetched.end.is_some();
        if page.is_none() && left == 0 {
            if let Some(end) = &mut fetched.end {
                mark("task ends");
                return std::mem::replace(end, Ok(())).map(|()| OpOutput::Finished(None));
            }
        }
        drop(fetched);
        if wakes {
            reader.consumer.unpark();
        }
        if over {
            reader.steps.everyone(false);
        }
        if let Some((number, page)) = page {
            match turn {
                LEADS => TURN.set(LED),
                _ => reader.steps.call(left),
            }
            lock(&self.read[task]).has = true;
            return self.goes_on(reader, task, number, page);
        }
        if turn < LEADS {
            mark("task without page");
        }
        IDLE.set(true);
        let resumer = ctx.make_resumer()?;
        resumer.resume();
        Ok(OpOutput::Blocked(resumer))
    }

    fn goes_on(&self, reader: &Reader, task: ThreadId, number: u64, page: Fetch) -> Result<OpOutput<Batch>, ArrowError> {
        mark("task has page");
        self.numbers[task].store(number, Relaxed);
        let page = match (page, &self.input) {
            (Fetch::Page(page), _) => page,
            (Fetch::Chunk(chunk), Input::Native(child)) => {
                let page = child.convert(&chunk)?;
                let spare = spared(chunk, &self.charged);
                lock(&reader.fetched).spare.extend(spare);
                page
            }
            (Fetch::Chunk(_), Input::Pages(_)) => unreachable!("pages are read as pages"),
        };
        Ok(OpOutput::SourcePipeHasMore(Batch::all(page)))
    }

    fn start(&self, reader: &Arc<Reader>) -> Result<(), ArrowError> {
        if std::mem::replace(&mut lock(&reader.fetched).started, true) {
            return Ok(());
        }
        mark("reader asked");
        let (own, of) = (self.own.upgrade().expect("a running source"), reader.clone());
        let started = reader.lane.submit_or_queue(move || own.fetch(&of));
        started.map(drop).map_err(|()| ArrowError::ComputeError("no thread reads".into()))
    }

    /// The next page that the thread of `reader` read.
    fn fetched(
        &self,
        reader: &Arc<Reader>,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.start(reader)?;
        let mut fetched = lock(&reader.fetched);
        // Not the thread in Next: it has to take the chunks that the reader waits for.
        if crate::r390::get(crate::r390::Rule::Inplace) > 1 && !HELPS.get() {
            while fetched.pages.is_empty() && fetched.end.is_none() && !fetched.stopped {
                mark("task waits");
                fetched.asleep += 1;
                fetched = reader.came.wait(fetched).unwrap_or_else(|own| own.into_inner());
                fetched.asleep -= 1;
            }
        }
        let Some((number, page)) = fetched.pages.pop_front() else {
            if let Some(end) = &mut fetched.end {
                mark("task ends");
                return std::mem::replace(end, Ok(())).map(|()| OpOutput::Finished(None));
            }
            mark("task without page");
            let resumer = ctx.make_resumer()?;
            lock(&self.read[task]).waits = began();
            fetched.waiting.push_back(resumer.clone());
            return Ok(OpOutput::Blocked(resumer));
        };
        let full = fetched.full;
        drop(fetched);
        if full {
            reader.taken.notify_one();
        }
        lock(&self.read[task]).has = true;
        self.goes_on(reader, task, number, page)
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
            waited(0, lock(&self.read[task]).waits.take());
            if leads() {
                return self.led(reader, ctx, task);
            }
            if (self.windowed || reader.charged.is_some()) && !self.ordered && std::mem::take(&mut lock(&self.read[task]).has) {
                reader.through();
            }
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
    /// `Rule::Direct`: it has nothing to do, and nobody has woken it for a step.
    sleeps: AtomicBool,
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
    model: Option<Chunk>,
    /// In a windowed run without an order: how many chunks are being filled or wait
    /// for the consumer, and who waits for one.
    out: u64,
    starved: Vec<SharedResumer>,
}

/// A chunk of the result, and its pages where they are not converted.
type Done = (Chunk, Vec<Page>);

struct Ring {
    places: Mutex<Places>,
    room: u64,
    consumer: Arc<Consumer>,
    charged: Chunks,
    accounts: Vec<Arc<Account>>,
    /// Of a windowed run in order.
    reader: std::sync::OnceLock<Arc<Reader>>,
}

impl Ring {
    /// Whether the consumer has something to take, or to drive the run.
    fn calls(&self) -> bool {
        self.consumer.woken.load(SeqCst) || matches!(lock(&self.places).chunks.front(), Some(Some(_)))
    }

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
        mark("took");
        places.chunks.pop_front();
        places.taken += 1;
        places.out = places.out.saturating_sub(1);
        let end = places.taken + self.room;
        let mut woken = Vec::from_iter(places.starved.pop());
        places.waiting.retain(|(at, waiting)| {
            let wait = *at >= end;
            if !wait {
                woken.push(waiting.clone());
            }
            wait
        });
        drop(places);
        woken.iter().for_each(|waiting| waiting.resume());
        let before = held(&self.charged, &chunk);
        req.swap_columns(&mut chunk);
        // The Next that takes a chunk does not fail; the task that fills the next one does.
        let _ = charge(&self.charged, &chunk, before);
        if let Some(model) = &lock(&self.places).model {
            let before = held(&self.charged, std::hint::black_box(model));
            let _ = charge(&self.charged, std::hint::black_box(model), before);
        }
        let converted = pages.is_empty() && !bare();
        drop(pages);
        chunk.reset();
        // Without a conversion `chunk` has no columns, and what came for it does.
        if let Some(chunk) = converted.then(|| spared(chunk, &self.charged)).flatten() {
            lock(&self.places).spare.push(chunk);
        }
        for account in &self.accounts {
            let _ = account.page();
        }
        if let Some(reader) = self.reader.get() {
            reader.through();
        }
        true
    }
}

/// How the host receives pages.
pub(in crate::driver::physical_builder) struct Output {
    pub(in crate::driver::physical_builder) schema: SchemaRef,
    pub(in crate::driver::physical_builder) computed: Vec<bool>,
    pub(in crate::driver::physical_builder) times: Vec<(usize, (TimeType, i64))>,
    /// Of an aggregation: the DECIMAL columns that are rounded, and to which scale.
    pub(in crate::driver::physical_builder) rounded: Option<Box<[(usize, i32)]>>,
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
    waits: Option<std::time::Instant>,
    /// As the chunk would be, in a run without conversions.
    model: Option<Chunk>,
}

struct Sink {
    ring: Arc<Ring>,
    output: Output,
    check: OutputCheck,
    bare: bool,
    windowed: bool,
    tasks: Vec<Mutex<Writing>>,
    /// Each page makes one chunk, in the place of the page that its task read. Else
    /// a task fills its chunk across its pages, and the chunks have no order.
    numbers: Option<Numbers>,
    /// The next place, where the chunks have no order.
    next: AtomicU64,
    failed: Failed,
    accounts: Vec<Arc<Account>>,
}

thread_local!(static HELPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

/// `Rule::Lead`: what the calling thread runs. A step on another thread than that in
/// Next; there, one that another thread has not come for; there, the lead's own, before
/// and after it has taken its page.
const ELSEWHERE: u8 = 0;
const HELPED: u8 = 1;
const LEADS: u8 = 2;
const LED: u8 = 3;
/// There, the lead's own, over the result of an aggregation: it goes on once a chunk was taken.
const GIVES: u8 = 4;
thread_local!(static TURN: std::cell::Cell<u8> = const { std::cell::Cell::new(ELSEWHERE) });
/// The step that ends on this thread has no page at hand.
thread_local!(static IDLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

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
        waited(1, own.waits.take());
        if let Some(page) = input {
            mark("computed");
            own.page = Some((materialize(&page, &self.output.memory)?, 0));
        }
        loop {
            if let Some(at) = own.place {
                let chunk = own.chunk.take().expect("a written chunk");
                let done = (chunk, std::mem::take(&mut own.pages));
                if let Some(((chunk, pages), resumer)) = self.ring.put(at, done, ctx)? {
                    (own.chunk, own.pages) = (Some(chunk), pages);
                    own.waits = began();
                    return Ok(OpOutput::Blocked(resumer));
                }
                own.place = None;
                mark("put");
                // The consumer runs this step, and is called: it goes on with the run.
                if (HELPS.get() || TURN.get() == GIVES) && self.ring.calls() {
                    let resumer = ctx.make_resumer()?;
                    resumer.resume();
                    return Ok(OpOutput::Blocked(resumer));
                }
            }
            let Some((page, from)) = own.page.take() else {
                for account in &self.accounts {
                    account.page().map_err(|error| host_failed(&self.failed, error))?;
                }
                return Ok(OpOutput::PipeSinkNeedsMore);
            };
            let mut before = 0;
            let mut chunk = match own.chunk.take() {
                Some(chunk) => {
                    before = held(&self.ring.charged, &chunk);
                    chunk
                }
                None => {
                    let mut places = lock(&self.ring.places);
                    if self.windowed && self.numbers.is_none() {
                        if places.out >= self.ring.room {
                            let resumer = ctx.make_resumer()?;
                            places.starved.push(resumer.clone());
                            drop(places);
                            own.page = Some((page, from));
                            own.waits = began();
                            return Ok(OpOutput::Blocked(resumer));
                        }
                        places.out += 1;
                    }
                    let spare = places.spare.pop();
                    drop(places);
                    match spare {
                        Some(chunk) => {
                            before = held(&self.ring.charged, &chunk);
                            chunk
                        }
                        None if self.bare => Chunk::new_empty_chunk(&[]),
                        None => self.output.meta.new_first_chunk(),
                    }
                }
            };
            let (rows, full) = (page.num_rows(), self.output.meta.max_chunk_size());
            let to = match self.numbers {
                Some(_) => rows,
                None => rows.min(from + full - chunk.num_rows()),
            };
            let columns = PageOutput {
                times: &self.output.times,
                ..match &self.output.rounded {
                    Some(scales) => PageOutput::aggregate(&self.output.schema, scales),
                    None => PageOutput::passed(&self.output.schema, &self.output.computed),
                }
            };
            let types = self.output.meta.ret_field_types();
            if self.bare {
                chunk.set_num_virtual_rows(chunk.num_rows() + to - from);
                if crate::r390::get(crate::r390::Rule::Bare) < 4 {
                    own.pages.push(page.clone());
                }
                if self.ring.charged.as_ref().is_some_and(|own| !own.pages) {
                    let new = own.model.is_none();
                    let model = own.model.get_or_insert_with(|| self.output.meta.new_first_chunk());
                    let before = if new { 0 } else { held(&self.ring.charged, std::hint::black_box(model)) };
                    charge(&self.ring.charged, std::hint::black_box(model), before)
                        .map_err(|error| host_failed(&self.failed, error))?;
                }
            } else {
                timed(1, || {
                    write_selection_page(&page, from..to, columns, types, &mut chunk, &self.check)
                })
                .and_then(|()| charge(&self.ring.charged, &chunk, before))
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
    /// `Rule::Help`: the steps that no thread has taken, and how many times the pool
    /// has still to come for one.
    helped: bool,
    queue: Mutex<(VecDeque<Step>, usize)>,
    /// `Rule::Direct`: the tasks that wait, by the number of the wait.
    waits: Mutex<(u64, std::collections::HashMap<u64, Task>)>,
    accounts: Vec<Arc<Account>>,
    consumer: Option<Arc<Consumer>>,
    crew: Mutex<Crew>,
    /// `Rule::Lead`: what the run reads now.
    source: Mutex<std::sync::Weak<Source>>,
    /// `Rule::Merge`: whether the lanes of an aggregation have so many groups that all
    /// merge them. Else the thread in Next does, and hands up the result.
    many: std::sync::OnceLock<Arc<AtomicBool>>,
}

/// The tasks of a run that the thread in Next leads (`Rule::Lead`).
#[derive(Default)]
struct Crew {
    /// All that no thread has and that wait for nothing, whatever they did before.
    parked: std::collections::BTreeMap<usize, Task>,
    /// The work that nobody took, by the task that it is done with; and whether that is
    /// more than a page to compute, which the thread in Next counts by the pages. Of a
    /// task that a thread has, that thread does it when it is through with its page.
    board: VecDeque<(usize, bool)>,
    /// What the thread in Next goes on with.
    lead: Option<(usize, Needs)>,
    /// Those without a page.
    idle: Vec<usize>,
    /// The tasks of the input: whether each still has groups, or will have.
    lanes: Vec<bool>,
    /// How many of them the driver has still to hand over.
    coming: usize,
    /// How many others it has handed over.
    others: usize,
    /// How many threads of the pool are on their way.
    calling: usize,
}

/// What the lead needs to go on.
enum Needs {
    Page,
    Nothing,
    Wait(SharedAwaiter, Task),
}

impl Crew {
    /// Some thread has the task `id` now, and with it its work.
    fn take(&mut self, id: usize) -> Option<Task> {
        let task = self.parked.remove(&id)?;
        self.idle.retain(|own| *own != id);
        self.board.retain(|(own, _)| *own != id);
        self.lead.take_if(|(own, _)| *own == id);
        Some(task)
    }

    fn post(&mut self, id: usize, more: bool) {
        match self.board.iter_mut().find(|(own, _)| *own == id) {
            Some(work) => work.1 |= more,
            None => self.board.push_back((id, more)),
        }
    }

    /// The work that a thread can take.
    fn free(&self) -> impl Iterator<Item = (usize, bool)> + '_ {
        self.board.iter().copied().filter(|(id, _)| self.parked.contains_key(id))
    }

    /// The first of it of which `is`.
    fn first(&mut self, is: impl Fn(bool) -> bool) -> Option<Task> {
        let (id, _) = self.free().find(|(_, more)| is(*more))?;
        self.take(id)
    }
}

/// A task that goes back into the pool without the driver (`Rule::Direct`).
struct Task {
    /// In its `Crew`.
    id: usize,
    step: Box<dyn FnMut() -> TaskStatus + Send>,
    done: oneshot::Sender<TaskStatus>,
}

impl Task {
    fn run(mut self, steps: &Arc<Steps>) {
        match (self.step)() {
            TaskStatus::Blocked(wait) => steps.wait(self, &wait),
            TaskStatus::Continue => steps.again(self),
            status => drop(self.done.send(status)),
        }
    }
}

impl Steps {
    fn again(self: &Arc<Self>, task: Task) {
        if leads() {
            return self.offer(task, 0);
        }
        let steps = self.clone();
        let step = Box::new(move || task.run(&steps));
        let direct = crate::r390::get(crate::r390::Rule::Direct);
        self.put(step, direct < 4);
        let consumer = self.consumer.as_ref().expect("the thread in Next");
        // It looks for steps once more after it says that it sleeps.
        if direct != 3 && consumer.sleeps.swap(false, SeqCst) {
            consumer.unpark();
        } else if direct > 3 {
            self.call_all();
        }
    }

    /// `Rule::Lead`: the driver hands over `task`.
    fn hand_over(self: &Arc<Self>, mut task: Task) {
        let mut crew = lock(&self.crew);
        if crew.coming > 0 {
            crew.coming -= 1;
            task.id = crew.coming;
            crew.idle.push(task.id);
            crew.parked.insert(task.id, task);
            return;
        }
        task.id = usize::MAX - crew.others;
        crew.others += 1;
        drop(crew);
        // The thread in Next is here, and takes one.
        self.offer(task, if self.few() { usize::MAX } else { 1 });
    }

    /// `Rule::Merge`: the input has ended, and has few groups.
    fn few(&self) -> bool {
        self.many.get().is_some_and(|many| !many.load(SeqCst))
    }

    /// `Rule::Lead`: some thread is to go on with `task`; the pool is called if there are
    /// more than `own` and nobody is on the way.
    fn offer(self: &Arc<Self>, task: Task, own: usize) {
        let mut crew = lock(&self.crew);
        if self.stopped.load(SeqCst) {
            drop(crew);
            return;
        }
        crew.post(task.id, true);
        crew.parked.insert(task.id, task);
        let call = crew.calling == 0 && crew.free().count() > own;
        crew.calling += usize::from(call);
        drop(crew);
        if call {
            self.pool();
        }
        let consumer = self.consumer.as_ref().expect("the thread in Next");
        if consumer.sleeps.swap(false, SeqCst) {
            consumer.unpark();
        }
    }

    /// `Rule::Lead`: `left` pages are there for others: one more comes, unless one is on
    /// the way or all are at work.
    fn call(self: &Arc<Self>, left: usize) {
        if left == 0 {
            return;
        }
        let mut crew = lock(&self.crew);
        if crew.calling > 0 {
            return;
        }
        let task = match crew.idle.pop() {
            Some(task) => task,
            None if matches!(crew.lead, Some((_, Needs::Page))) => crew.lead.take().expect("a task").0,
            None => return,
        };
        crew.post(task, false);
        crew.calling = 1;
        drop(crew);
        self.pool();
    }

    fn pool(self: &Arc<Self>) {
        // Counted in place of what `Rule::Watch` measures.
        if crate::r390::get(crate::r390::Rule::Watch) < 2 {
            crate::r390::WAITS[0].fetch_add(1, Relaxed);
        }
        let steps = self.clone();
        worker_pool::enqueue_public(Box::new(move || steps.come()));
    }

    /// `Rule::Lead`: a thread of the pool, which was called, is here.
    fn come(self: &Arc<Self>) {
        let mut crew = lock(&self.crew);
        crew.calling -= 1;
        let Some(task) = crew.first(|_| true) else { return };
        let call = crew.calling == 0 && crew.free().next().is_some();
        crew.calling += usize::from(call);
        *lock(&self.running) += 1;
        drop(crew);
        if call {
            self.pool();
        }
        let mut next = self.goes(task);
        // A page may have come while it became idle.
        while next && self.wanted() {
            let task = {
                let mut crew = lock(&self.crew);
                crew.idle.pop().and_then(|id| crew.take(id))
            };
            let Some(task) = task else { break };
            next = self.goes(task);
        }
        // `Rule::Merge` 4: and what is on the board, before another has to come for it.
        while crate::r390::get(crate::r390::Rule::Merge) > 3 {
            let Some(task) = lock(&self.crew).first(|more| more) else { break };
            self.goes(task);
        }
        for account in &self.accounts {
            let _ = account.page();
        }
        self.ran();
    }

    /// `Rule::Lead`: runs `task`; whether it is idle now.
    fn goes(self: &Arc<Self>, mut task: Task) -> bool {
        loop {
            let status = (task.step)();
            let idle = IDLE.replace(false);
            match status {
                TaskStatus::Blocked(_) if idle => {
                    let mut crew = lock(&self.crew);
                    if self.stopped.load(SeqCst) {
                        drop(crew);
                        return false;
                    }
                    // Its own work that came while it had its page.
                    if let Some(at) = crew.board.iter().position(|(id, _)| *id == task.id) {
                        crew.board.remove(at);
                        continue;
                    }
                    crew.idle.push(task.id);
                    crew.parked.insert(task.id, task);
                    return true;
                }
                TaskStatus::Blocked(wait) => self.wait(task, &wait),
                TaskStatus::Continue => self.offer(task, 0),
                status => self.ended(task, status),
            }
            return false;
        }
    }

    /// `Rule::Lead`: `task` has no more work.
    fn ended(&self, task: Task, status: TaskStatus) {
        let mut crew = lock(&self.crew);
        crew.board.retain(|(id, _)| *id != task.id);
        crew.lanes.get_mut(task.id).into_iter().for_each(|lane| *lane = false);
        drop(crew);
        drop(task.done.send(status));
    }

    /// What the run reads now.
    fn reads(&self) -> Option<Arc<Source>> {
        lock(&self.source).upgrade()
    }

    /// `Rule::Lead`: whether an idle task has something to do that nobody comes for.
    fn wanted(&self) -> bool {
        let Some(source) = self.reads() else { return false };
        let reader = source.reader.as_ref().expect("its queue");
        let fetched = lock(&reader.fetched);
        let (left, over) = (source.others(&fetched), fetched.pages.is_empty() && fetched.end.is_some());
        drop(fetched);
        over || left > lock(&self.crew).calling
    }

    /// `Rule::Lead`: the thread in Next takes a task that has work at hand.
    fn help(self: &Arc<Self>) -> bool {
        let mut crew = lock(&self.crew);
        let Some(task) = crew.first(|more| more) else {
            return false;
        };
        drop(crew);
        TURN.set(HELPED);
        self.goes(task);
        TURN.set(ELSEWHERE);
        for account in &self.accounts {
            let _ = account.page();
        }
        true
    }

    /// `Rule::Lead`: the thread in Next goes on with its task, if it can: `pages`, there
    /// is a page for it, or none will come.
    /// `any`: what the run reads has no pages to wait for (the result of an aggregation),
    /// so its task is any that is left.
    fn lead(&self, pages: bool, any: bool) -> bool {
        let mut crew = lock(&self.crew);
        let can = match &crew.lead {
            Some((_, Needs::Page)) | None => pages,
            Some((_, Needs::Nothing)) => true,
            Some((_, Needs::Wait(wait, _))) => Wait::of(wait).any(|resumer| resumer.is_resumed()),
        };
        if !can {
            return false;
        }
        let task = match crew.lead.take() {
            Some((_, Needs::Wait(_, task))) => Some(task),
            Some((id, _)) => crew.take(id),
            None => match crew.idle.last().copied() {
                Some(id) => crew.take(id),
                None => crew.first(|more| any || !more),
            },
        };
        drop(crew);
        let Some(mut task) = task else { return false };
        TURN.set(if any { GIVES } else { LEADS });
        let status = (task.step)();
        TURN.set(ELSEWHERE);
        let idle = IDLE.replace(false);
        let needs = match status {
            TaskStatus::Blocked(_) if idle => Needs::Page,
            TaskStatus::Blocked(wait) => {
                for resumer in Wait::of(&wait) {
                    let consumer = self.consumer.clone().expect("the thread in Next");
                    resumer.add_callback(move || consumer.unpark());
                }
                lock(&self.crew).lead = Some((task.id, Needs::Wait(wait, task)));
                return true;
            }
            TaskStatus::Continue => Needs::Nothing,
            status => {
                for account in &self.accounts {
                    let _ = account.page();
                }
                self.ended(task, status);
                return true;
            }
        };
        let mut crew = lock(&self.crew);
        crew.lead = Some((task.id, needs));
        crew.parked.insert(task.id, task);
        true
    }

    /// `Rule::Lead`: the thread in Next does one thing of the run; false: there is none.
    fn work(self: &Arc<Self>) -> bool {
        let Some(source) = self.reads() else {
            return self.lead(true, true) || self.help();
        };
        let reader = source.reader.as_ref().expect("its queue");
        let fetched = lock(&reader.fetched);
        let reads = source.can_read(reader, &fetched);
        let over = fetched.pages.is_empty() && fetched.end.is_some();
        let pages = source.mine(&fetched) || over;
        drop(fetched);
        if reads {
            source.lead_reads(reader);
            return true;
        }
        self.lead(pages, false) || self.help()
    }

    /// `Rule::Lead`: all that have groups are to write them, or to hand them on, as the
    /// input is over: one piece of work each, whatever their tasks do now. The thread in
    /// Next does what nobody took; the pool is `called` if it is worth it.
    fn everyone(self: &Arc<Self>, called: bool) {
        if std::env::var_os("T_OLD").is_some() {
            return;
        }
        let mut crew = lock(&self.crew);
        if self.stopped.load(SeqCst) {
            return;
        }
        for id in 0..crew.lanes.len() {
            if crew.lanes[id] {
                crew.post(id, true);
            }
        }
        let call = called && crew.calling == 0 && crew.free().next().is_some();
        crew.calling += usize::from(call);
        drop(crew);
        if call {
            self.pool();
        }
        let consumer = self.consumer.as_ref().expect("the thread in Next");
        if consumer.sleeps.swap(false, SeqCst) {
            consumer.unpark();
        }
    }

    /// `Rule::Lead`: whether the thread in Next can sleep; whoever brings work from now
    /// on wakes it.
    fn sleeps(&self) -> bool {
        let mut pages = false;
        if let Some(source) = self.reads() {
            let reader = source.reader.as_ref().expect("its queue");
            let mut fetched = lock(&reader.fetched);
            if source.can_read(reader, &fetched) {
                return false;
            }
            let over = fetched.pages.is_empty() && fetched.end.is_some();
            pages = source.mine(&fetched) || over;
            fetched.sleeps = true;
        }
        let crew = lock(&self.crew);
        let free = crew.lead.is_none() && !crew.idle.is_empty() || matches!(crew.lead, Some((_, Needs::Page)));
        !(pages && free) && crew.free().all(|(_, more)| !more && !pages)
    }

    /// What a run that nobody goes on with waits for (`T_STUCK`).
    fn stuck(&self) {
        let pages = self.reads().map(|source| {
            let fetched = lock(&source.reader.as_ref().expect("its queue").fetched);
            (fetched.pages.len(), fetched.end.is_some(), source.others(&fetched), source.mine(&fetched))
        });
        let crew = lock(&self.crew);
        let lead = match &crew.lead {
            None => "none",
            Some((_, Needs::Page)) => "a page",
            Some((_, Needs::Nothing)) => "nothing",
            Some((_, Needs::Wait(..))) => "a wait",
        };
        eprintln!("STUCK pages, ended, for others, for the lead {pages:?}; the lead needs {lead}; idle {} coming {} work {:?} calling {} waiting {} running {}", crew.idle.len(), crew.coming, crew.board, crew.calling, lock(&self.waits).1.len(), lock(&self.running));
    }

    /// Has the pool come for the steps that nobody was called for.
    fn call_all(self: &Arc<Self>) {
        let mut queue = lock(&self.queue);
        let calls = queue.0.len().saturating_sub(queue.1);
        queue.1 += calls;
        drop(queue);
        for _ in 0..calls {
            let steps = self.clone();
            worker_pool::enqueue_public(Box::new(move || drop(steps.take(true))));
        }
    }

    /// Whoever ends `wait` puts `task` into the pool.
    fn wait(self: &Arc<Self>, task: Task, wait: &SharedAwaiter) {
        let mut waits = lock(&self.waits);
        if self.stopped.load(SeqCst) {
            drop(waits);
            return;
        }
        waits.0 += 1;
        let at = waits.0;
        waits.1.insert(at, task);
        drop(waits);
        for resumer in Wait::of(wait) {
            let steps = self.clone();
            resumer.add_callback(move || {
                let task = lock(&steps.waits).1.remove(&at);
                if let Some(task) = task {
                    steps.again(task);
                }
            });
        }
    }

    /// Asks the pool, if it is to be `called`, to come for `step`, or for another of
    /// this run.
    fn put(self: &Arc<Self>, step: Step, called: bool) {
        let mut queue = lock(&self.queue);
        if self.stopped.load(SeqCst) {
            drop(queue);
            return;
        }
        queue.0.push_back(step);
        // No more calls than steps, however long the pool is busy.
        let call = called && queue.1 < queue.0.len() && crate::r390::get(crate::r390::Rule::Inline) < 2;
        queue.1 += usize::from(call);
        drop(queue);
        if call {
            let steps = self.clone();
            worker_pool::enqueue_public(Box::new(move || drop(steps.take(true))));
        }
    }

    /// Takes a step of this run and runs it; false: there is none. `called`: on a
    /// thread of the pool, which was asked to.
    fn take(&self, called: bool) -> bool {
        let mut queue = lock(&self.queue);
        queue.1 -= usize::from(called);
        let Some(step) = queue.0.pop_front() else {
            return false;
        };
        *lock(&self.running) += 1;
        drop(queue);
        step();
        // What is beyond the quota stops the next step that asks for memory.
        for account in &self.accounts {
            let _ = account.page();
        }
        self.ran();
        true
    }

    fn ran(&self) {
        let mut running = lock(&self.running);
        *running -= 1;
        if *running == 0 {
            self.idle.notify_all();
        }
    }
}

struct Pool(Arc<Steps>, Option<Arc<Gate>>);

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
        mut step: impl FnMut() -> TaskStatus + Send + 'static,
    ) -> Result<TaskStatus, ArrowError> {
        let (done, status) = oneshot::channel();
        let steps = self.0.clone();
        let stopped = |_| ArrowError::ComputeError("the run was stopped".into());
        if steps.helped {
            let step: Step = match crate::r390::get(crate::r390::Rule::Direct) {
                2.. => {
                    let task = Task { id: 0, step: Box::new(step), done };
                    Box::new(move || task.run(&steps))
                }
                _ if leads() => {
                    steps.hand_over(Task { id: 0, step: Box::new(step), done });
                    return status.await.map_err(stopped);
                }
                _ => Box::new(move || drop(done.send(step()))),
            };
            let steps = &self.0;
            match &self.1 {
                Some(gate) => gate.hand_over(step),
                None => steps.put(step, true),
            }
            return status.await.map_err(stopped);
        }
        *lock(&steps.running) += 1;
        worker_pool::enqueue_public(Box::new(move || {
            match steps.stopped.load(SeqCst) {
                true => drop((step, done)),
                false => drop(done.send(step())),
            }
            for account in &steps.accounts {
                let _ = account.page();
            }
            steps.ran();
        }));
        status.await.map_err(stopped)
    }
}

/// Returns what the sink hands up, if it is a source.
async fn run(
    source: Arc<Source>,
    pipes: Vec<SharedPipeOp<TiForthTypes>>,
    sink: SharedSinkOp<TiForthTypes>,
    tasks: usize,
    steps: &Arc<Steps>,
    around: Option<Around>,
) -> Result<Option<SharedSourceOp<TiForthTypes>>, ArrowError> {
    let gate = source.reader.as_ref().and_then(|reader| reader.gate.clone());
    if let (Some(gate), Some(reader)) = (&gate, &source.reader) {
        lock(&gate.held).coming = tasks;
        source.start(reader)?;
    }
    if leads() {
        let mut crew = lock(&steps.crew);
        crew.coming = tasks;
        crew.lanes = vec![true; tasks];
        drop(crew);
        *lock(&steps.source) = Arc::downgrade(&source);
    }
    let (source, pipes) = match around {
        Some(around) => {
            let all = Arc::downgrade(steps);
            let all = move || all.upgrade().into_iter().for_each(|steps| steps.everyone(true));
            around(source, pipes, Box::new(all))
        }
        None => (source as SharedSourceOp<TiForthTypes>, pipes),
    };
    drive(&pipeline(source, pipes, sink), tasks, &Pool(steps.clone(), gate)).await
}

async fn drive(
    pipeline: &Pipeline<TiForthTypes>,
    tasks: usize,
    pool: &Pool,
) -> Result<Option<SharedSourceOp<TiForthTypes>>, ArrowError> {
    let context = Arc::new(TaskContext::<TiForthTypes>::new(
        (),
        Arc::new(|| Ok(Arc::new(CallbackResumer::default()) as SharedResumer)),
        Arc::new(|resumers| Ok(Arc::new(Wait(resumers)) as SharedAwaiter)),
    ));
    let steps = NonZeroUsize::new(256).expect("a number of steps");
    let run = PipelineRun::with_cpu_time_slice(steps, Duration::from_millis(5));
    let end = run.run(pipeline, tasks, context, pool, || Ok(())).await;
    end.map_err(|error| match error {
        DispatchError::Callback(error) => error,
        error => ArrowError::ComputeError(format!("{error:?}")),
    })
}

fn pipeline(
    source: SharedSourceOp<TiForthTypes>,
    pipes: Vec<SharedPipeOp<TiForthTypes>>,
    sink: SharedSinkOp<TiForthTypes>,
) -> Pipeline<TiForthTypes> {
    let channel = broken_pipeline::PipelineChannel::new(source, pipes);
    Pipeline::new("simple", vec![channel], sink)
}

type Work = Pin<Box<dyn Future<Output = Result<(), ArrowError>> + Send>>;

/// An input, the pipes its pages go through, and how many tasks do that.
pub(in crate::driver::physical_builder) type Side = (Input, Vec<SharedPipeOp<TiForthTypes>>, usize);

/// A join of a stack: what it builds from, and the pipes between what it probes with and
/// its probe.
pub(in crate::driver::physical_builder) type Joined = (tiforth_operator::hash_join::HashJoin, Side, Vec<SharedPipeOp<TiForthTypes>>);

/// `Rule::Joins`: one opening of a join for the run of the join above it, which asks for it.
pub(in crate::driver::physical_builder) struct Handed {
    pub(in crate::driver::physical_builder) joins: Vec<Joined>,
    pub(in crate::driver::physical_builder) probe: Side,
    /// The pipes above it, whose pages have `schema`.
    pub(in crate::driver::physical_builder) above: Vec<SharedPipeOp<TiForthTypes>>,
    pub(in crate::driver::physical_builder) schema: SchemaRef,
    pub(in crate::driver::physical_builder) failures: Vec<super::members::MemberFailure>,
    pub(in crate::driver::physical_builder) accounts: Vec<Arc<Account>>,
}

thread_local! {
    pub(in crate::driver::physical_builder) static ASKS: Cell<bool> = const { Cell::new(false) };
    /// A join was opened for a run of its own; and which sides of the last join were one.
    pub(in crate::driver::physical_builder) static OPENED: Cell<bool> = const { Cell::new(false) };
    pub(in crate::driver::physical_builder) static BELOW: Cell<[bool; 2]> = const { Cell::new([false; 2]) };
    pub(in crate::driver::physical_builder) static HANDED: std::cell::RefCell<Option<Handed>> = const { std::cell::RefCell::new(None) };
}

/// The pages of the join below as those that the join above it reads.
pub(in crate::driver::physical_builder) struct Relabels(pub(in crate::driver::physical_builder) SchemaRef);

impl broken_pipeline::PipeOperator<TiForthTypes> for Relabels {
    fn name(&self) -> &str {
        "join below"
    }

    fn pipe(&self, _: &TaskContext<TiForthTypes>, _: ThreadId, input: Option<Batch>) -> Result<OpOutput<Batch>, ArrowError> {
        let input = input.ok_or_else(|| ArrowError::ComputeError("no page of the join below".into()))?;
        super::members::relabelled(&input, &self.0, "join below").map(OpOutput::PipeEven)
    }
}

/// An aggregation in a stack.
pub(in crate::driver::physical_builder) struct Groups {
    pub(in crate::driver::physical_builder) into: SharedSinkOp<TiForthTypes>,
    /// Whether its lanes have so many groups that all merge them (`Rule::Merge`).
    pub(in crate::driver::physical_builder) many: Option<Arc<AtomicBool>>,
    /// Those that hand up its result.
    pub(in crate::driver::physical_builder) tasks: usize,
    pub(in crate::driver::physical_builder) above: Vec<SharedPipeOp<TiForthTypes>>,
    /// What stands around its input where its tasks spill together.
    pub(in crate::driver::physical_builder) around: Option<Around>,
}

pub(in crate::driver::physical_builder) type Around = Box<
    dyn FnOnce(
            SharedSourceOp<TiForthTypes>,
            Vec<SharedPipeOp<TiForthTypes>>,
            // A round of writing starts: all tasks have work.
            Box<dyn Fn() + Send + Sync>,
        ) -> (SharedSourceOp<TiForthTypes>, Vec<SharedPipeOp<TiForthTypes>>)
        + Send,
>;

/// The run of one opening.
pub(in crate::driver::physical_builder) struct Run {
    /// Until the run has ended.
    work: Option<Work>,
    steps: Arc<Steps>,
    readers: Mutex<Vec<Arc<Reader>>>,
    sink: Arc<Sink>,
    consumer: Arc<Consumer>,
    accounts: Vec<Arc<Account>>,
    error: Box<dyn Fn(ArrowError) -> ExecError + Send>,
}

impl Run {
    /// `pipes` over each page of `input`, in order.
    pub(in crate::driver::physical_builder) fn in_order(
        input: Input,
        pipes: Vec<SharedPipeOp<TiForthTypes>>,
        tasks: usize,
        output: Output,
        accounts: Vec<Arc<Account>>,
        error: Box<dyn Fn(ArrowError) -> ExecError + Send>,
    ) -> Self {
        let (numbers, mut own) = (numbers(tasks), Self::new(tasks, true, output, accounts, error));
        Arc::get_mut(&mut own.sink).expect("not yet shared").numbers = Some(numbers.clone());
        let source = own.source(input, numbers, true);
        let (sink, steps) = (own.sink.clone(), own.steps.clone());
        own.work = Some(Box::pin(async move { run(source, pipes, sink, tasks, &steps, None).await.map(drop) }));
        own
    }

    /// A stack: the build side of `join` if it starts with one, `input` through its
    /// pipes, the probe and the pipes `above` it, and then, if there are `groups`, their
    /// result through the pipes above them. Each is one pipeline, run one after the other.
    pub(in crate::driver::physical_builder) fn stack(
        joins: Vec<Joined>,
        (input, mut pipes, tasks): Side,
        above: Vec<SharedPipeOp<TiForthTypes>>,
        groups: Option<Groups>,
        output: Output,
        accounts: Vec<Arc<Account>>,
        error: Box<dyn Fn(ArrowError) -> ExecError + Send>,
    ) -> Self {
        let last = groups.as_ref().map_or(tasks, |groups| groups.tasks);
        if std::env::var_os("T_PLAN").is_some() {
            let over = groups.as_ref().map(|groups| groups.above.iter().map(|own| own.name().to_owned()).collect::<Vec<_>>());
            let below: Vec<_> = above.iter().map(|own| own.name().to_owned()).collect();
            eprintln!("STACK joins={} input={} above={below:?} groups={over:?}", joins.len(), pipes.len());
        }
        let mut own = Self::new(last, false, output, accounts, error);
        let joins = joins.into_iter().map(|(join, (input, pipes, tasks), before)| {
            (join, own.source(input, numbers(tasks), false), pipes, tasks, before)
        });
        let joins: Vec<_> = joins.collect();
        let (input, sink) = (own.source(input, numbers(tasks), false), own.sink.clone());
        let steps = own.steps.clone();
        if let Some(many) = groups.as_ref().and_then(|groups| groups.many.clone()) {
            let _ = steps.many.set(many);
        }
        own.work = Some(Box::pin(async move {
            for (join, build, build_pipes, build_tasks, before) in joins {
                let join = Arc::new(join);
                run(build, build_pipes, join.clone(), build_tasks, &steps, None).await?;
                pipes.extend(before);
                pipes.push(Arc::new(join.probe()?));
            }
            pipes.extend(above);
            let Some(groups) = groups else {
                return run(input, pipes, sink, tasks, &steps, None).await.map(drop);
            };
            let result = run(input, pipes, groups.into, tasks, &steps, groups.around).await?;
            let result = result.ok_or_else(|| ArrowError::ComputeError("no result".into()))?;
            let tasks = if steps.few() { 1 } else { groups.tasks };
            drive(&pipeline(result, groups.above, sink), tasks, &Pool(steps, None)).await.map(drop)
        }));
        own
    }

    fn new(
        tasks: usize,
        ordered: bool,
        output: Output,
        accounts: Vec<Arc<Account>>,
        error: Box<dyn Fn(ArrowError) -> ExecError + Send>,
    ) -> Self {
        let charged = accounts.last().filter(|own| own.chunks(ordered)).cloned();
        let model = (bare() && charged.as_ref().is_some_and(|own| !own.pages)).then(|| output.meta.new_first_chunk());
        let consumer = Arc::new(Consumer {
            thread: Mutex::new(std::thread::current()),
            woken: AtomicBool::new(true),
            sleeps: AtomicBool::new(false),
        });
        let ring = Ring {
            places: Mutex::new(Places {
                model,
                ..Places::default()
            }),
            room: (room(tasks) * pages()) as u64,
            consumer: consumer.clone(),
            charged,
            accounts: accounts.clone(),
            reader: Default::default(),
        };
        let sink = Sink {
            ring: Arc::new(ring),
            output,
            check: OutputCheck::default(),
            bare: bare(),
            windowed: windowed(),
            tasks: (0..tasks).map(|_| Mutex::default()).collect(),
            numbers: None,
            next: AtomicU64::new(0),
            failed: Failed::default(),
            accounts: accounts.clone(),
        };
        let steps = Steps {
            helped: crate::r390::get(crate::r390::Rule::Help) > 1,
            accounts: accounts.clone(),
            consumer: Some(consumer.clone()),
            ..Steps::default()
        };
        Self {
            work: None,
            steps: Arc::new(steps),
            readers: Mutex::default(),
            sink: Arc::new(sink),
            consumer,
            accounts,
            error,
        }
    }

    fn source(&self, input: Input, numbers: Numbers, ordered: bool) -> Arc<Source> {
        let gate = (crate::r390::get(crate::r390::Rule::Start) > 1 && self.steps.helped && !leads()).then(|| {
            Arc::new(Gate {
                steps: self.steps.clone(),
                consumer: self.consumer.clone(),
                held: Mutex::default(),
            })
        });
        let reader = (crate::r390::get(crate::r390::Rule::Reader) > 1 || leads()).then(|| {
            Arc::new(Reader {
                lane: LanePool::new("tidb-tiforth-simple", 1),
                room: room(numbers.len()),
                fetched: Mutex::default(),
                taken: Condvar::new(),
                came: Condvar::new(),
                charged: self.accounts.first().filter(|own| own.pages && bare()).cloned(),
                gate,
                consumer: self.consumer.clone(),
                steps: self.steps.clone(),
            })
        });
        lock(&self.readers).extend(reader.clone());
        if let Some(reader) = reader.as_ref().filter(|own| ordered && (windowed() || leads() || own.charged.is_some())) {
            let _ = self.sink.ring.reader.set(reader.clone());
        }
        Arc::new_cyclic(|own| Source {
            own: own.clone(),
            reader,
            ordered,
            turn: Mutex::default(),
            input,
            read: numbers.iter().map(|_| Mutex::default()).collect(),
            own_read: Mutex::default(),
            pages: pages(),
            apart: crate::r390::get(crate::r390::Rule::Apart) > 1,
            windowed: windowed(),
            numbers,
            failed: self.sink.failed.clone(),
            charged: self.accounts.first().filter(|own| own.chunks(ordered)).cloned(),
        })
    }

    pub(in crate::driver::physical_builder) fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        req.grow_and_reset(self.sink.output.meta.max_chunk_size());
        *lock(&self.consumer.thread) = std::thread::current();
        self.accounts.iter().for_each(|account| account.settle());
        loop {
            if self.sink.ring.take(req) {
                if crate::r390::get(crate::r390::Rule::Direct) > 3 {
                    self.steps.call_all();
                }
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
            if leads() {
                // The driver, which hears of a task's end, last.
                let steps = self.steps.clone();
                if steps.work() {
                    continue;
                }
                if !self.consumer.woken.load(SeqCst) {
                    self.consumer.sleeps.store(true, SeqCst);
                    if steps.sleeps() {
                        if std::env::var_os("T_STUCK").is_some() {
                            let slept = std::time::Instant::now();
                            std::thread::park_timeout(Duration::from_secs(3));
                            if slept.elapsed().as_secs() > 2 && !self.consumer.woken.load(SeqCst) && self.consumer.sleeps.load(SeqCst) {
                                steps.stuck();
                            }
                        } else {
                            std::thread::park();
                        }
                    }
                    self.consumer.sleeps.store(false, SeqCst);
                    continue;
                }
            }
            if !self.consumer.woken.swap(false, SeqCst) {
                HELPS.set(crate::r390::get(crate::r390::Rule::Help) > 2);
                let helped = self.steps.helped && self.steps.take(false);
                HELPS.set(false);
                if !helped {
                    self.consumer.sleeps.store(true, SeqCst);
                    if lock(&self.steps.queue).0.is_empty() {
                        std::thread::park();
                    }
                    self.consumer.sleeps.store(false, SeqCst);
                }
                continue;
            }
            let waker = Waker::from(self.consumer.clone());
            mark("driver on");
            if let Poll::Ready(end) = work.as_mut().poll(&mut Context::from_waker(&waker)) {
                self.work = None;
                mark("run ended");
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
        mark("run dropped");
        self.steps.stopped.store(true, SeqCst);
        lock(&self.readers).iter().for_each(|reader| reader.stop());
        self.work = None;
        for gate in lock(&self.readers).iter().filter_map(|reader| reader.gate.as_ref()) {
            let held = std::mem::take(&mut lock(&gate.held).first);
            drop(held);
        }
        let left = std::mem::take(&mut lock(&self.steps.queue).0);
        drop(left);
        let left = std::mem::take(&mut lock(&self.steps.waits).1);
        drop(left);
        let left = {
            let mut crew = lock(&self.steps.crew);
            // Those of the pool that are on their way still come.
            let calling = crew.calling;
            std::mem::replace(&mut *crew, Crew { calling, ..Crew::default() })
        };
        drop(left);
        let mut running = lock(&self.steps.running);
        while *running > 0 {
            running = self.steps.idle.wait(running).unwrap_or_else(|own| own.into_inner());
        }
        drop(running);
        self.accounts.iter().for_each(|account| account.ends());
    }
}

fn numbers(tasks: usize) -> Numbers {
    (0..tasks).map(|_| AtomicU64::new(0)).collect()
}
