//! An Apply of a segment (#refine:#324): the lookup join asks for the inner rows
//! of one outer row after the other, and each request opens a native executor of
//! the inner side again, as Go's `NestedLoopApplyExec` and
//! `ParallelNestedLoopApplyExec` do.
//!
//! The requests wait in a [`Queue`] for an [`Inner`]. A serial Apply has one. The
//! thread that waits for the run's rows takes the requests with it, one after
//! the other: inside the Next that needs them, on the statement's thread. Its
//! whole run stays there, unless it is part of a stage's ([`ApplyNative`]). A
//! parallel one has a copy of the inner side for each worker, and each takes the
//! requests on a lane of its own. One that the cache answers takes none.
//!
//! The inner side of a serial Apply runs for no more outer rows than in Go:
//! before each request the join asks how many rows the operator above still
//! takes ([`Demand`]), and no further run begins once the answers may have as
//! many. The workers of a parallel one go on, as Go's do.

use std::sync::OnceLock;

use super::*;
use crate::apply::native::ApplyRuntimeSnapshot;
use crate::runtime_stats_groups::ApplyJoinRuntimeStats;
use tidb_driver_error::panic_recovery::{recover_executor_panic, recover_worker_panic};
use tidb_executor_internal_applycache::ApplyCache;
use tidb_expr::column::CorrelatedColumn;
use tidb_planner_core_operator_physicalop::PhysicalApply;
use tiforth_types::RecordBatchRows;

/// Test hook: runs in each run of an inner side on this thread.
#[cfg(test)]
pub(in crate::driver::physical_builder) mod inner_run {
    use std::cell::RefCell;

    type Hook = Box<dyn FnMut()>;

    thread_local! {
        static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    /// Sets the hook, or none, and returns the one there was.
    pub(in crate::driver::physical_builder) fn set(hook: Option<Hook>) -> Option<Hook> {
        HOOK.replace(hook)
    }

    pub(super) fn run() {
        // It may panic, and one inner side can run inside another.
        if let Some(mut hook) = set(None) {
            let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(&mut hook));
            set(Some(hook));
            if let Err(panic) = done {
                std::panic::resume_unwind(panic);
            }
        }
    }
}

/// The rows of a run, which the cache can hold.
type Pages = Arc<Vec<Page>>;

/// The inner side of an Apply, lowered for one execution.
pub(super) struct ApplySide {
    /// One for each worker.
    inners: Arc<Mutex<Vec<Inner>>>,
    workers: NonZeroUsize,
    keep_order: bool,
    parameters: Arc<Mutex<Parameters>>,
    /// Of the cache, if it has one, and that of this open.
    quota: Option<i64>,
    cache: Option<Arc<Cache>>,
    demand: Arc<Demand>,
    tracker: Arc<tidb_memory::Tracker>,
    stats: Option<Arc<dyn ExecutorRuntimeStatsSource>>,
}

/// How many more rows the operator above the Apply takes before it does
/// something else.
struct Demand {
    /// `SegmentLookup::required`.
    asked: Arc<AtomicUsize>,
    /// [`LoweredLookup::taken_as_asked`]; else it reads chunks of as many rows
    /// as it asks for, one after the other.
    by_next: bool,
    /// The rows the Apply handed on in this open, and those that the Nexts so
    /// far took.
    sent: AtomicUsize,
    taken: AtomicUsize,
}

impl Demand {
    fn left(&self) -> usize {
        let asked = self.asked.load(Ordering::Acquire).max(1);
        let sent = self.sent.load(Ordering::Acquire);
        match self.by_next {
            true => (self.taken.load(Ordering::Acquire) + asked).saturating_sub(sent),
            false => asked - sent % asked,
        }
    }
}

/// An executor of the inner side. A run has it to itself.
struct Inner {
    executor: Box<dyn Executor>,
    chunk: Chunk,
    rows: SchemaRef,
    types: Vec<FieldType>,
    /// The cells that it reads the outer row from, each with its column of
    /// [`Parameters`].
    columns: Vec<(usize, CorrelatedColumn)>,
    /// What it reads counts toward no Next of the join's parent.
    next_io: Arc<NextIoAcc>,
    boundary: Arc<Boundary>,
    edge: u32,
}

/// The outer rows as the inner side reads them.
struct Parameters {
    schema: SchemaRef,
    types: Vec<FieldType>,
    /// Of each column, whether a member below the join computed it.
    computed: Vec<bool>,
    check: OutputCheck,
    /// The latest page of outer rows, and these.
    page: Option<Page>,
    rows: Arc<Chunk>,
    stmt: crate::StmtContext,
    boundary: Arc<Boundary>,
}

/// The answers that one open keeps.
struct Cache {
    answers: ApplyCache<Vec<Page>>,
    tracker: Mutex<Arc<tidb_memory::Tracker>>,
    accesses: AtomicU64,
    hits: AtomicU64,
    chunk_sizes: (usize, usize),
}

impl ApplySide {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        inners: Vec<ApplyInner>,
        apply: &PhysicalApply,
        planned: &PlannedJoin,
        template: &LookupJoinTemplate,
        scoped: &crate::StmtContext,
        tracker: &Arc<tidb_memory::Tracker>,
        stats: Option<Arc<dyn ExecutorRuntimeStatsSource>>,
        boundary: &Arc<Boundary>,
        edge: u32,
        (by_next, asked): (bool, Arc<AtomicUsize>),
    ) -> Result<Self, DriverError> {
        let failed = |text| DriverError::from(ExecError::internal(text));
        let types = apply.outer_schema.iter();
        let types = types
            .map(|column| column.column.ret_type.clone())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| failed("Apply correlation has no type"))?;
        let outer = &planned.inputs[1 - planned.inner];
        let workers = NonZeroUsize::new(inners.len())
            .ok_or_else(|| failed("a TiForth Apply has no inner side"))?;
        let column = |column: CorrelatedColumn| {
            let mut parameters = apply.outer_schema.iter();
            let at = parameters.position(|own| own.column.index == column.column.index);
            Some((at?, column))
        };
        let inner = |(executor, columns): ApplyInner| {
            if !planned.inputs[planned.inner].reads(executor.as_ref()) {
                return Err(failed("TiForth Apply input schema mismatch"));
            }
            Ok(Inner {
                chunk: Chunk::default(),
                rows: template.subplan().rows.clone(),
                types: executor.ret_field_types().to_vec(),
                executor,
                columns: (columns.into_iter().map(column).collect::<Option<_>>())
                    .ok_or_else(|| failed("a worker of an Apply reads another outer column"))?,
                next_io: Arc::default(),
                boundary: boundary.clone(),
                edge,
            })
        };
        let inners = inners.into_iter().map(inner);
        let parameters = Parameters {
            schema: template.subplan().parameters.clone(),
            types,
            computed: (planned.parameters.iter())
                .map(|&column| outer.computed(column))
                .collect(),
            check: OutputCheck::default(),
            page: None,
            rows: Arc::default(),
            stmt: scoped.clone(),
            boundary: boundary.clone(),
        };
        Ok(Self {
            inners: Arc::new(Mutex::new(inners.collect::<Result<_, _>>()?)),
            workers,
            keep_order: apply.keep_order,
            parameters: Arc::new(Mutex::new(parameters)),
            quota: apply.can_use_cache.then(|| scoped.apply_cache_capacity()),
            cache: None,
            demand: Arc::new(Demand {
                asked,
                by_next,
                sent: AtomicUsize::new(0),
                taken: AtomicUsize::new(0),
            }),
            tracker: tracker.clone(),
            stats,
        })
    }

    /// Whether one thread can read the outer side and run the inner one.
    pub(super) fn is_serial(&self) -> bool {
        self.workers.get() == 1
    }

    pub(super) fn open(&mut self) {
        self.demand.sent.store(0, Ordering::Release);
        self.demand.taken.store(0, Ordering::Release);
        for inner in lock(&self.inners).iter_mut() {
            inner.chunk = inner.executor.new_chunk();
        }
        let mut parameters = lock(&self.parameters);
        parameters.rows = Arc::new(Chunk::new(&parameters.types, 1, 1));
        self.cache = self.quota.map(|quota| {
            let tracker = tidb_memory::Tracker::new(tidb_memory::LABEL_FOR_APPLY_CACHE, -1);
            tracker.attach_to(&self.tracker);
            Arc::new(Cache {
                answers: ApplyCache::new(quota),
                tracker: Mutex::new(tracker),
                accesses: AtomicU64::new(0),
                hits: AtomicU64::new(0),
                chunk_sizes: parameters.stmt.executor_chunk_sizes(),
            })
        });
    }

    pub(super) fn feed(&self) -> ApplyFeed {
        ApplyFeed {
            inners: self.inners.clone(),
            workers: self.workers,
            keep_order: self.keep_order,
            parameters: self.parameters.clone(),
            cache: self.cache.clone(),
            demand: self.demand.clone(),
        }
    }

    /// The join's parent took `rows` rows with a Next.
    pub(super) fn taken(&self, rows: usize) {
        self.demand.taken.fetch_add(rows, Ordering::AcqRel);
    }

    /// Once the run has joined.
    pub(super) fn close(&mut self, id: i32) {
        let cache = self.cache.take();
        if let Some(source) = &self.stats {
            let count = |of: fn(&Cache) -> &AtomicU64| {
                (cache.as_deref()).map_or(0, |cache| of(cache).load(Ordering::Relaxed))
            };
            let workers = self.workers.get();
            let snapshot = ApplyRuntimeSnapshot {
                enabled: self.quota.is_some(),
                concurrency: if workers > 1 { workers } else { 0 },
                accesses: count(|cache| &cache.accesses),
                hits: count(|cache| &cache.hits),
            };
            let stats = Box::new(ApplyJoinRuntimeStats { snapshot });
            source.register_stats(i64::from(id), stats);
        }
        let mut inners = lock(&self.inners);
        debug_assert_eq!(
            inners.len(),
            self.workers.get(),
            "a run of an Apply goes on"
        );
        for inner in inners.iter_mut() {
            inner.chunk = Chunk::default();
        }
        let mut parameters = lock(&self.parameters);
        parameters.page = None;
        parameters.rows = Arc::default();
        if let Some(cache) = cache {
            lock(&cache.tracker).detach();
        }
    }
}

impl Parameters {
    /// The outer row that `parameters` has, as a row of a chunk.
    fn take(&mut self, parameters: &[Batch]) -> Result<(Arc<Chunk>, usize), ExecError> {
        if self.types.is_empty() {
            return Ok((self.rows.clone(), 0));
        }
        let [batch] = parameters else {
            return Err(ExecError::internal("an Apply runs for one outer row"));
        };
        let page = batch.page().whole();
        let page = page.map_err(|error| diagnostic(&self.stmt.statement_memory(), error))?;
        if !(self.page.as_ref()).is_some_and(|taken| Arc::ptr_eq(taken, page)) {
            self.page = None;
            let count = page.num_rows();
            let mut rows = Chunk::new(&self.types, count, count);
            write_page(
                page,
                0..count,
                PageOutput::passed(&self.schema, &self.computed),
                &self.types,
                &mut rows,
                &self.check,
                &self.boundary,
            )?;
            self.rows = Arc::new(rows);
            self.page = Some(page.clone());
        }
        let row = match batch.rows() {
            RecordBatchRows::All => 0,
            RecordBatchRows::Slice { offset, .. } => *offset,
            RecordBatchRows::Gather(rows) => rows.value(0) as usize,
        };
        Ok((self.rows.clone(), row))
    }

    /// The key that the cache has the answer for the row `row` of `rows` under.
    fn key(&self, rows: &Chunk, row: usize) -> Result<Vec<u8>, ExecError> {
        let mut key = Vec::new();
        let zone = self.stmt.session_zone();
        let encoder = tidb_codec::Encoder::new(tidb_datatype::new_collation_enabled());
        for (index, ty) in self.types.iter().enumerate() {
            let value = rows.get_row(row).get_datum(index, ty);
            encoder
                .append_key_in_timezone(&zone, &mut key, std::slice::from_ref(&value))
                .map_err(|error| {
                    ExecError::internal(format!("cannot encode Apply cache key: {error}"))
                })?;
        }
        Ok(key)
    }
}

impl Cache {
    /// The answer under `key`. One access counts once, also if it looks twice.
    fn get(&self, key: &[u8], again: bool) -> Option<Pages> {
        if !again {
            self.accesses.fetch_add(1, Ordering::Relaxed);
        }
        let pages = self.answers.get(key)?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(pages)
    }

    fn set(&self, key: Vec<u8>, pages: &Pages) {
        let charge = charged(pages, self.chunk_sizes);
        let tracker = lock(&self.tracker);
        self.answers.set_shared(key, pages.clone(), charge);
        tracker.replace_bytes_used(self.answers.memory_consumed());
    }
}

impl Inner {
    /// Go `NestedLoopApplyExec.fetchAllInners` for the outer row of `request`.
    fn run(&mut self, runs: &Runs, request: Request) -> Result<Pages, ExecError> {
        let stmt = &runs.scope.statement;
        for (index, column) in &self.columns {
            let ty = &runs.types[*index];
            column.bind(request.rows.get_row(request.row).get_datum(*index, ty));
        }
        let _next_io = with_next_io_acc(Some(self.next_io.clone()));
        let rows = recover_executor_panic(|| {
            let mut pages = Vec::new();
            #[cfg(test)]
            inner_run::run();
            self.executor.open()?;
            runs.delay("github.com/pingcap/tidb/pkg/executor/parallelApplySlowInner")?;
            loop {
                self.executor.next(&mut self.chunk)?;
                if self.chunk.num_rows() == 0 {
                    return Ok(pages);
                }
                let inlet = self.boundary.inlet(self.edge);
                let page = input_page(&self.chunk, &self.rows, &self.types, &runs.memory, inlet);
                pages.push(page.map_err(|error| diagnostic(stmt, error))?);
                check(stmt)?;
            }
        });
        if let Err(error) = recover_executor_panic(|| self.executor.close()) {
            std::eprintln!("Apply inner close: {error:?}");
        }
        let pages = Arc::new(rows?);
        if let (Some(cache), Some(key)) = (&runs.cache, request.key) {
            runs.failpoint("github.com/pingcap/tidb/pkg/executor/parallelApplySetCachePanic");
            cache.set(key, &pages);
            check(stmt)?;
        }
        Ok(pages)
    }
}

/// What the cache charges for an answer, so that it evicts no answer that Go's
/// keeps, which would run the inner side once more. Go charges a chunk of its
/// list once the next one begins: nothing for an answer of one chunk
/// (`List.AppendRow`). Its chunks have `first` rows, then twice as many up to
/// `most`.
fn charged(pages: &[Page], (first, most): (usize, usize)) -> i64 {
    let rows: usize = pages.iter().map(|page| page.num_rows()).sum();
    let (mut sealed, mut chunk) = (0, first.max(1));
    while sealed + chunk < rows {
        sealed += chunk;
        chunk = (2 * chunk).min(most.max(1));
    }
    if sealed == 0 {
        return 0;
    }
    let bytes: usize = (pages.iter().map(|page| page.get_array_memory_size())).sum();
    i64::try_from(bytes / rows * sealed).unwrap_or(i64::MAX)
}

/// The runs of the inner side in one open of the Apply.
struct Runs {
    /// Those that no run has.
    idle: Arc<Mutex<Vec<Inner>>>,
    workers: NonZeroUsize,
    keep_order: bool,
    parameters: Arc<Mutex<Parameters>>,
    /// Of the parameters.
    types: Vec<FieldType>,
    cache: Option<Arc<Cache>>,
    /// Where the workers run. Without one, the thread that waits for the run's
    /// rows is the worker ([`Self::work_here`]).
    lane: Option<host_run::IoLane>,
    memory: HostMemory,
    scope: Arc<ReaderScope>,
    demand: Arc<Demand>,
    /// The outer row at hand is that of an aggregate without input.
    skips: Arc<AtomicBool>,
    queue: Mutex<Queue>,
}

/// Where a request gets its answer.
type Answer = OnceLock<Result<Pages, ExecError>>;

/// The requests that the join has not read to the end.
struct Queue {
    workers: usize,
    /// The join reads them in their order, else as they end.
    in_order: bool,
    /// Those that have not begun, in their order, and how many others there are.
    waits: VecDeque<(Arc<Answer>, Request)>,
    open: usize,
    /// The rows of the answers not read yet, one without rows counted as one, and
    /// how many the join still takes of all requests here ([`Subplan::take`]).
    rows: usize,
    takes: usize,
    /// The join waits for this request.
    waker: Option<(Arc<Answer>, Waker)>,
    /// None begins any more: one failed, or the join has ended.
    closed: bool,
}

/// An outer row.
struct Request {
    rows: Arc<Chunk>,
    row: usize,
    /// In the cache, and whether that had no answer when the join asked.
    key: Option<Vec<u8>>,
    missed: bool,
}

impl Queue {
    fn new(workers: NonZeroUsize, in_order: bool) -> Self {
        Self {
            workers: workers.get(),
            in_order,
            waits: VecDeque::new(),
            open: 0,
            rows: 0,
            takes: 0,
            waker: None,
            closed: false,
        }
    }

    /// Whether the join has read all.
    fn is_empty(&self) -> bool {
        self.open == 0 && self.waits.is_empty()
    }

    /// The next request whose turn it is. As many as there are workers go on, but
    /// a serial Apply runs for none that the join does not wait for: the operator
    /// above may have its rows.
    fn begin(&mut self) -> Option<(Arc<Answer>, Request)> {
        let has_worker = match self.workers {
            1 => self.open == 0 && self.waker.is_some(),
            workers => self.open < workers,
        };
        if self.closed || !has_worker && self.rows >= self.takes {
            return None;
        }
        let next = self.waits.pop_front()?;
        self.open += 1;
        Some(next)
    }

    /// The answer of a request, if it has ended. The join reads it once. Its rows
    /// count no longer, neither as those at hand nor as those the join takes, or
    /// else one more run could begin before the join says anew what it takes.
    fn read(&mut self, answer: &Answer) -> Option<Result<Pages, ExecError>> {
        let pages = answer.get()?.clone();
        self.open -= 1;
        self.waker = None;
        if let Ok(pages) = &pages {
            let rows = counted(pages);
            self.rows -= rows;
            self.takes = self.takes.saturating_sub(rows);
        }
        Some(pages)
    }

    /// A request has its answer. Gives the next one for the same worker, and the
    /// join's waker if it can go on: the one thread of a serial Apply takes what
    /// it can before.
    fn end(
        &mut self,
        answer: &Arc<Answer>,
        pages: Result<Pages, ExecError>,
    ) -> (Option<(Arc<Answer>, Request)>, Option<Waker>) {
        match &pages {
            Ok(pages) => self.rows += counted(pages),
            Err(_) => self.closed = true,
        }
        let unset = answer.set(pages);
        debug_assert!(unset.is_ok(), "a request has one answer");
        let next = self.begin();
        let woken = match self.workers {
            1 => next.is_none(),
            _ => {
                let due = |(waits, _): &(_, _)| Arc::ptr_eq(waits, answer);
                !self.in_order || self.waker.as_ref().is_some_and(due)
            }
        };
        let waker = self.waker.take_if(|_| woken);
        (next, waker.map(|(_, waker)| waker))
    }
}

/// How many rows an answer counts for.
fn counted(pages: &Pages) -> usize {
    (pages.iter().map(|page| page.num_rows()).sum::<usize>()).max(1)
}

impl Runs {
    fn parallel(&self) -> bool {
        self.workers.get() > 1
    }

    /// One of Go's `ParallelNestedLoopApplyExec`.
    fn failpoint(&self, name: &str) -> Option<tidb_failpoint::Value> {
        self.parallel()
            .then(|| tidb_failpoint::eval(name))
            .flatten()
    }

    /// Go's `parallelApplySlowInner` and `parallelApplyOrderedSleep`, which the
    /// end of the join cuts short.
    fn delay(&self, name: &str) -> Result<(), ExecError> {
        let Some(millis) = self.failpoint(name).and_then(|value| value.as_int()) else {
            return Ok(());
        };
        let end = Instant::now() + Duration::from_millis(millis.max(0) as u64);
        while Instant::now() < end {
            std::thread::sleep(Duration::from_millis(1));
            check(&self.scope.statement)?;
            self.scope.outlet.check_reads()?;
        }
        Ok(())
    }

    fn answer(&self, inner: &mut Inner, request: Request) -> Result<Pages, ExecError> {
        check(&self.scope.statement)?;
        self.scope.outlet.check_reads()?;
        if self.keep_order {
            self.failpoint(
                "github.com/pingcap/tidb/pkg/executor/parallelApplyInnerWorkerOrderedPanic",
            );
            self.delay("github.com/pingcap/tidb/pkg/executor/parallelApplyOrderedSleep")?;
        } else {
            self.failpoint("github.com/pingcap/tidb/pkg/executor/parallelApplyInnerWorkerPanic");
        }
        // Another worker may have had the same key since the join asked.
        if let (Some(cache), Some(key)) = (&self.cache, &request.key) {
            if !request.missed || self.parallel() {
                if let Some(pages) = cache.get(key, request.missed) {
                    return Ok(pages);
                }
            }
        }
        inner.run(self, request)
    }

    /// Takes this request, and those whose turn comes then.
    fn work(&self, mut inner: Inner, (mut answer, mut request): (Arc<Answer>, Request)) {
        loop {
            let pages = recover_worker_panic(|| self.answer(&mut inner, request));
            let mut queue = lock(&self.queue);
            let (next, waker) = queue.end(&answer, pages);
            let Some(next) = next else {
                lock(&self.idle).push(inner);
                drop(queue);
                waker.into_iter().for_each(Waker::wake);
                return;
            };
            drop(queue);
            waker.into_iter().for_each(Waker::wake);
            (answer, request) = next;
        }
    }

    /// Hands the requests whose turn it is to the workers without one. None runs
    /// inside this call.
    fn go_on(self: &Arc<Self>) -> Result<(), ExecError> {
        let Some(lane) = &self.lane else {
            return Ok(());
        };
        loop {
            let mut queue = lock(&self.queue);
            let mut idle = lock(&self.idle);
            if idle.is_empty() {
                return Ok(());
            }
            let Some(next) = queue.begin() else {
                return Ok(());
            };
            let inner = idle.pop().expect("an idle worker");
            drop((idle, queue));
            let runs = self.clone();
            let queued = lane.spawn(move || runs.work(inner, next));
            queued.map_err(|()| ExecError::internal("TiDB reader lanes closed"))?;
        }
    }

    /// Takes the requests whose turn it is on this thread, where no lane does.
    /// Whether there was one.
    fn work_here(&self) -> bool {
        let Some(next) = lock(&self.queue).begin() else {
            return false;
        };
        let inner = lock(&self.idle).pop().expect("an idle worker");
        self.work(inner, next);
        true
    }

    /// The answer of a request, for which the join otherwise waits with `waker`.
    fn poll(
        self: &Arc<Self>,
        answer: &Arc<Answer>,
        waker: &Waker,
    ) -> Result<Poll<Pages>, ExecError> {
        let mut queue = lock(&self.queue);
        let pages = queue.read(answer);
        if pages.is_none() {
            queue.waker = Some((answer.clone(), waker.clone()));
        }
        drop(queue);
        if pages.is_none() || self.parallel() {
            self.go_on()?;
        }
        match pages {
            Some(pages) => pages.map(Poll::Ready),
            None => Ok(Poll::Pending),
        }
    }
}

/// [`Runs`] as the join asks for them.
struct Asked(Arc<Runs>);

/// What a request comes to.
enum Asking {
    /// From the cache, or without a run.
    Pages(Pages),
    /// By a worker.
    Queued(Arc<Runs>, Arc<Answer>),
    Failed(ExecError),
}

struct Run {
    asking: Asking,
    /// The next page.
    next: usize,
}

impl Asked {
    fn ask(&self, parameters: Vec<Batch>) -> Result<Asking, ExecError> {
        let runs = &self.0;
        if runs.skips.swap(false, Ordering::AcqRel) {
            return Ok(Asking::Pages(Pages::default()));
        }
        let mut from = lock(&runs.parameters);
        let (rows, row) = from.take(&parameters)?;
        let mut request = Request {
            key: (runs.cache.as_ref())
                .map(|_| from.key(&rows, row))
                .transpose()?,
            missed: false,
            rows,
            row,
        };
        drop(from);
        // A serial Apply asks the cache in the order of the outer rows, and for
        // one that no Next waits for only with the next Next, if any.
        let now = runs.parallel() || lock(&runs.queue).is_empty() && runs.demand.left() > 0;
        if let (true, Some(cache), Some(key)) = (now, &runs.cache, &request.key) {
            runs.failpoint("github.com/pingcap/tidb/pkg/executor/parallelApplyGetCachePanic");
            if let Some(pages) = cache.get(key, false) {
                return Ok(Asking::Pages(pages));
            }
            request.missed = true;
        }
        let answer = Arc::<Answer>::default();
        lock(&runs.queue).waits.push_back((answer.clone(), request));
        if runs.parallel() {
            runs.go_on()?;
        }
        Ok(Asking::Queued(runs.clone(), answer))
    }
}

impl Subplan for Asked {
    fn start(&self, parameters: Vec<Batch>) -> Box<dyn SubplanRun> {
        let asking = recover_worker_panic(|| self.ask(parameters));
        Box::new(Run {
            asking: asking.unwrap_or_else(Asking::Failed),
            next: 0,
        })
    }

    fn take(&self, rows: usize) {
        lock(&self.0.queue).takes = rows;
        if self.0.parallel() {
            // A lane that is gone fails the run that waits for it.
            let _ = self.0.go_on();
        }
    }
}

impl SubplanRun for Run {
    fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<Batch, ArrowError>>> {
        if let Asking::Queued(runs, answer) = &self.asking {
            let polled = runs.poll(answer, cx.waker());
            self.asking = match polled {
                Ok(Poll::Pending) => return Poll::Pending,
                Ok(Poll::Ready(pages)) => Asking::Pages(pages),
                Err(error) => Asking::Failed(error),
            };
        }
        match &self.asking {
            Asking::Pages(pages) => {
                let page = pages.get(self.next).cloned();
                self.next += 1;
                Poll::Ready(page.map(|page| Ok(Batch::all(page))))
            }
            Asking::Failed(error) => Poll::Ready(Some(Err(LookupFailed::arrow(error.clone())))),
            Asking::Queued(..) => unreachable!("the request has its answer"),
        }
    }

    fn answered(&self) -> bool {
        match &self.asking {
            Asking::Queued(_, answer) => answer.get().is_some(),
            Asking::Pages(_) | Asking::Failed(_) => true,
        }
    }
}

impl Drop for Run {
    /// The join drops one that it has not read only at its own end.
    fn drop(&mut self) {
        if let Asking::Queued(runs, _) = &self.asking {
            lock(&runs.queue).closed = true;
        }
    }
}

/// The outer side as the run reads it.
struct Outer {
    read: JoinRead,
    begun: bool,
    skips: Arc<AtomicBool>,
    parallel: bool,
}

impl NativeRead for Outer {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        self.read_for(0)
    }

    fn read_for(&mut self, task: usize) -> Result<Option<Page>, ExecError> {
        if self.parallel {
            tidb_failpoint::eval(
                "github.com/pingcap/tidb/pkg/executor/parallelApplyOuterWorkerPanic",
            );
        }
        let page = self.read.read_for(task)?;
        let first = !std::mem::replace(&mut self.begun, true);
        // Go does not run the inner side for the row of an aggregate that has
        // no input (`fetchSelectedOuterRow`).
        let skips = first
            && page.as_ref().is_some_and(|page| page.num_rows() == 1)
            && self.read.reader.agg_tree_input_empty();
        self.skips.store(skips, Ordering::Release);
        Ok(page)
    }
}

/// The join's pipe, whose rows count in its [`Demand`].
struct Counted {
    join: LookupJoin,
    demand: Arc<Demand>,
}

impl Counted {
    fn count(
        &self,
        output: Result<OpOutput<Batch>, ArrowError>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        if let Ok(
            OpOutput::PipeEven(page)
            | OpOutput::SourcePipeHasMore(page)
            | OpOutput::Finished(Some(page)),
        ) = &output
        {
            self.demand.sent.fetch_add(page.len(), Ordering::AcqRel);
        }
        output
    }
}

impl PipeOperator<TiForthTypes> for Counted {
    fn name(&self) -> &str {
        PipeOperator::<TiForthTypes>::name(&self.join)
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        page: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.count(self.join.pipe(ctx, task, page))
    }

    fn has_drain(&self) -> bool {
        PipeOperator::<TiForthTypes>::has_drain(&self.join)
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.count(self.join.drain(ctx, task))
    }
}

/// One open of the inner side as the run takes it.
pub(super) struct ApplyFeed {
    inners: Arc<Mutex<Vec<Inner>>>,
    workers: NonZeroUsize,
    keep_order: bool,
    parameters: Arc<Mutex<Parameters>>,
    cache: Option<Arc<Cache>>,
    demand: Arc<Demand>,
}

/// The join of one open and what goes with it.
pub(in crate::driver::physical_builder) struct StartedApply {
    pub(in crate::driver::physical_builder) native: ApplyNative,
    /// The members of its outer side and the join.
    pub(in crate::driver::physical_builder) pipes: Vec<SharedPipeOp<TiForthTypes>>,
    pub(in crate::driver::physical_builder) end: ProbeEnd,
}

/// The native work of an Apply: its outer side to read, and its inner side to
/// run where the workers have no lane.
pub(in crate::driver::physical_builder) struct ApplyNative {
    outer: Outer,
    runs: Arc<Runs>,
}

impl ApplyNative {
    /// The next page of the outer side.
    pub(in crate::driver::physical_builder) fn read(&mut self) -> Result<Option<Batch>, ExecError> {
        Ok(self.outer.read()?.map(Batch::all))
    }

    /// Runs the inner side for what the join waits for, if it does.
    pub(in crate::driver::physical_builder) fn work(&self) -> bool {
        self.runs.work_here()
    }
}

impl ApplyFeed {
    /// The start of the pipeline that takes the Apply's rows.
    pub(super) fn build(self, feed: OuterFeed, host: &RunHost) -> Result<JoinProbe, ArrowError> {
        let lane = match self.workers.get() {
            1 => host.io_lane(),
            workers => host.own_lanes("parallel-apply-worker", workers),
        };
        let StartedApply { native, pipes, end } = self.start(feed, Some(lane))?;
        let outer = Arc::new(Mutex::new(native.outer));
        let source = host.input::<TiForthTypes>("tidb-apply-reader", outer);
        Ok(JoinProbe {
            channels: vec![RunChannel { source, pipes }],
            pipes: Vec::new(),
            tasks: 1,
            parked: Vec::new(),
            ordered: None,
            end,
        })
    }

    /// The join, whose workers run on `lane`, or on the thread that calls
    /// [`ApplyNative::work`].
    pub(super) fn start(
        self,
        feed: OuterFeed,
        lane: Option<host_run::IoLane>,
    ) -> Result<StartedApply, ArrowError> {
        let skips = Arc::<AtomicBool>::default();
        let scope = feed.read.scope.clone();
        let outlet = scope.outlet.clone();
        let outer = Outer {
            read: feed.read,
            begun: false,
            skips: skips.clone(),
            parallel: self.workers.get() > 1,
        };
        let types = lock(&self.parameters).types.clone();
        let in_order = self.keep_order || self.workers.get() == 1;
        let runs = Arc::new(Runs {
            idle: self.inners,
            workers: self.workers,
            keep_order: self.keep_order,
            parameters: self.parameters,
            types,
            cache: self.cache,
            lane,
            memory: feed.memory.clone(),
            scope,
            demand: self.demand.clone(),
            skips,
            queue: Mutex::new(Queue::new(self.workers, in_order)),
        });
        let subplan = BoundSubplan {
            layout: feed.template.subplan().clone(),
            host: Arc::new(Asked(runs.clone())),
        };
        let demand = self.demand.clone();
        let execution = LookupJoinExecution {
            tasks: NonZeroUsize::MIN,
            // Zero ends the join.
            wanted: Arc::new(move || outlet.wants(demand.left().max(1))),
            batch: BatchRows::Wanted(1),
            runs: self.workers,
            in_order,
        };
        let join = feed
            .template
            .instance(feed.memory, feed.config, subplan, execution)?;
        let ([_, mut pipes], meters) = JoinSides::pipes([None, feed.members], [None, feed.filter]);
        pipes.push(Arc::new(Counted {
            join,
            demand: self.demand,
        }));
        let end = ProbeEnd {
            times: None,
            meters,
            _waiting: None,
            ordered: None,
        };
        let native = ApplyNative { outer, runs };
        Ok(StartedApply { native, pipes, end })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn four() -> Pages {
        let options = arrow_array::RecordBatchOptions::new().with_row_count(Some(4));
        let schema = Arc::new(arrow_schema::Schema::empty());
        let page = arrow_array::RecordBatch::try_new_with_options(schema, vec![], &options);
        Arc::new(vec![Arc::new(page.unwrap())])
    }

    fn queue(workers: usize, in_order: bool, requests: usize, takes: usize) -> Queue {
        let request = |_| {
            let request = Request {
                rows: Arc::default(),
                row: 0,
                key: None,
                missed: false,
            };
            (Arc::default(), request)
        };
        let mut queue = Queue {
            waits: (0..requests).map(request).collect(),
            takes,
            ..Queue::new(NonZeroUsize::new(workers).unwrap(), in_order)
        };
        wait(&mut queue, &Arc::default());
        queue
    }

    /// The join waits for this request.
    fn wait(queue: &mut Queue, answer: &Arc<Answer>) {
        queue.waker = Some((answer.clone(), Waker::noop().clone()));
    }

    fn begin(queue: &mut Queue) -> Option<Arc<Answer>> {
        queue.begin().map(|(answer, _)| answer)
    }

    /// What begins next, and whether the join wakes.
    fn end(queue: &mut Queue, answer: &Arc<Answer>) -> (Option<Arc<Answer>>, bool) {
        let (next, waker) = queue.end(answer, Ok(four()));
        (next.map(|(answer, _)| answer), waker.is_some())
    }

    /// Reading an answer makes no room for a later run: with 7 rows to take and
    /// 4 in each answer, the third never begins.
    #[test]
    fn an_answer_that_was_read_leaves_no_room_for_one_more_run() {
        let mut queue = queue(1, true, 3, 7);
        let first = begin(&mut queue).unwrap();
        let (second, woken) = end(&mut queue, &first);
        assert!(!woken, "its thread has more to do");
        // The join reads the first answer while the second run goes on.
        assert!(matches!(queue.read(&first), Some(Ok(_))));
        wait(&mut queue, second.as_ref().unwrap());
        let (third, woken) = end(&mut queue, &second.unwrap());
        assert!(third.is_none() && woken);
        // It wants more rows after all: the condition kept few.
        queue.takes = 5;
        assert!(begin(&mut queue).is_some());
    }

    /// The oldest run begins whatever the join takes, but only once it waits for
    /// it: the answer it read may be all that is wanted.
    #[test]
    fn a_serial_apply_runs_for_no_row_that_the_join_does_not_wait_for() {
        let mut queue = queue(1, true, 2, 4);
        let first = begin(&mut queue).unwrap();
        assert!(end(&mut queue, &first).0.is_none());
        assert!(matches!(queue.read(&first), Some(Ok(_))));
        assert!(begin(&mut queue).is_none());
        wait(&mut queue, &Arc::default());
        assert!(begin(&mut queue).is_some());
    }

    /// Three workers have three runs, read or not, and later ones begin while
    /// the join takes more rows than there are. None begins behind an error.
    #[test]
    fn a_parallel_apply_keeps_its_workers_busy() {
        let mut queue = queue(3, true, 7, 0);
        let runs: [_; 3] = std::array::from_fn(|_| begin(&mut queue).unwrap());
        assert!(begin(&mut queue).is_none());
        let (next, _) = end(&mut queue, &runs[1]);
        assert!(next.is_none(), "the first one still runs");
        queue.takes = 5;
        let fourth = begin(&mut queue).unwrap();
        queue.takes = 0;
        assert!(end(&mut queue, &runs[0]).0.is_none());
        assert!(matches!(queue.read(&runs[0]), Some(Ok(_))));
        assert!(begin(&mut queue).is_none());
        assert!(matches!(queue.read(&runs[1]), Some(Ok(_))));
        assert!(begin(&mut queue).is_some());
        queue.takes = 100;
        let failed = queue.end(&fourth, Err(ExecError::internal("inner")));
        assert!(failed.0.is_none() && begin(&mut queue).is_none());
    }

    /// With an order only the end of the run that the join waits for wakes it,
    /// else that of any run, and one that it has read makes room for another.
    #[test]
    fn the_end_of_a_run_wakes_a_join_that_can_read_it() {
        for in_order in [true, false] {
            let mut queue = queue(2, in_order, 4, 0);
            let [slow, fast] = std::array::from_fn(|_| begin(&mut queue).unwrap());
            wait(&mut queue, &slow);
            assert_eq!(end(&mut queue, &fast).1, !in_order);
            assert!(fast.get().is_some() && slow.get().is_none());
            assert!(queue.read(&slow).is_none());
            if !in_order {
                assert!(matches!(queue.read(&fast), Some(Ok(_))));
                assert!(begin(&mut queue).is_some());
            }
            wait(&mut queue, &slow);
            assert!(end(&mut queue, &slow).1);
        }
    }
}
