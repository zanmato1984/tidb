//! An IndexJoin (#refine:#320) or an Apply (#refine:#324) of a segment, as the
//! core's lookup join ([`tiforth_operator::lookup_join`]): each task of its
//! pipeline asks for the inner rows of some outer rows, and matches the two. The
//! outer side is read as a join's probe side is. The inner side is the join's
//! subplan ([`tiforth_operator::subplan`]).
//!
//! An IndexJoin asks for a batch of outer rows at a time: the native readers
//! that [`IndexJoinReaderBuilder`] builds for each batch are read on an I/O
//! lane. An Apply's is in [`apply`].
//!
//! The rows, errors and warnings come in the order of the outer rows, as Go
//! matches its batches in order. An IndexHashJoin that does not keep that order
//! hashes the outer rows of a batch, and takes the inner ones as they are read.

use super::*;
use broken_pipeline::SharedResumer;
use broken_pipeline_schedule::detail::CallbackResumer;
use std::sync::atomic::AtomicU64;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};
use tidb_driver_error::panic_recovery::recover_worker_panic;
use tidb_execdetails::runtime_stats::ExecutorRuntimeStatsSource;
use tidb_executor_internal_exec::ruv2::{with_next_io_acc, NextIoAcc};
use tidb_executor_join::index_lookup::{IndexJoinInnerWorker, IndexJoinReaderBuilder};
use tidb_executor_join::join::{IndexLookupPlan, IndexLookupSource, LookupContents};
use tidb_executor_join::join_stats::IndexLookUpJoinRuntimeStats;
use tiforth_operator::lookup_join::{
    BatchRows, LookupJoin, LookupJoinExecution, LookupJoinTemplate,
};
use tiforth_operator::subplan::{BoundSubplan, Subplan, SubplanLayout, SubplanRun};

#[path = "tiforth_sql_apply.rs"]
pub(in crate::driver::physical_builder) mod apply;
use apply::{ApplyFeed, ApplySide};
pub(super) use apply::{ApplyNative, StartedApply};

/// The error of a run of the inner side, on its way through the join's pipe.
#[derive(Debug)]
struct LookupFailed(ExecError);

impl std::fmt::Display for LookupFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl std::error::Error for LookupFailed {}

impl LookupFailed {
    fn arrow(error: ExecError) -> ArrowError {
        ArrowError::ExternalError(Box::new(Self(error)))
    }
}

/// The native error that `error` carries, if a lookup failed with it.
pub(in crate::driver::physical_builder) fn native_error(error: &ArrowError) -> Option<ExecError> {
    let ArrowError::ExternalError(cause) = error else {
        return None;
    };
    let failed = cause.downcast_ref::<LookupFailed>()?;
    Some(failed.0.clone())
}

/// An IndexJoin or an Apply of a segment as it is lowered: its node, its binding,
/// the segment's members on its outer side, the top one first, the built native
/// input there, and its inner side.
pub(in crate::driver::physical_builder) struct LoweredLookup<'a> {
    pub(in crate::driver::physical_builder) plan: &'a PhysicalPlan,
    pub(in crate::driver::physical_builder) join: JoinNode<'a>,
    pub(in crate::driver::physical_builder) planned: &'a PlannedJoin,
    pub(in crate::driver::physical_builder) members: Vec<FragmentMember<'a>>,
    pub(in crate::driver::physical_builder) outer: Box<dyn Executor>,
    pub(in crate::driver::physical_builder) inner: LoweredInner,
    /// Of the native join.
    pub(in crate::driver::physical_builder) meta: ExecutorMeta,
    /// Whether a stage takes its rows ([`Self::tasks`]).
    pub(in crate::driver::physical_builder) below_stage: bool,
    /// What takes its rows takes in each Next as many as it is asked for: no
    /// stage, and no member that drops rows.
    pub(in crate::driver::physical_builder) taken_as_asked: bool,
}

/// The inner side of a [`LoweredLookup`].
pub(in crate::driver::physical_builder) enum LoweredInner {
    Index(Box<IndexLookups>),
    /// The executors that an Apply opens again, one for each worker, built in the
    /// statement of the segment's run where there are several.
    Apply(Vec<ApplyInner>, Option<crate::StmtContext>),
}

/// What looks up the inner side of an IndexJoin.
pub(in crate::driver::physical_builder) struct IndexLookups {
    pub(in crate::driver::physical_builder) lookup: IndexLookupPlan,
    /// Its keys as native equalities over the rows of both children.
    pub(in crate::driver::physical_builder) equalities: Vec<Expression>,
    /// The bytes of the ranges that each native inner worker has a copy of.
    pub(in crate::driver::physical_builder) ranges_bytes: i64,
    /// Of the native executors of its left and right child.
    pub(in crate::driver::physical_builder) children: [ExecutorMeta; 2],
    /// The native executor is an IndexNestedLoopHashJoin.
    pub(in crate::driver::physical_builder) hashes_outer: bool,
}

impl LoweredLookup<'_> {
    /// The most tasks its pipeline has. The rows of one batch at a time leave,
    /// and a batch that waits for its turn keeps its task: with one task more
    /// than the native join has inner workers, as many lookups go on
    /// meanwhile. A stage has as many tasks as its native executor, and lets
    /// no batch wait for the writer. An Apply has one.
    pub(super) fn tasks(&self) -> NonZeroUsize {
        let workers = self.planned.tasks.tasks;
        let index = matches!(self.inner, LoweredInner::Index(_));
        if self.below_stage || self.planned.hashes_batch() || !index {
            workers
        } else {
            workers.saturating_add(1)
        }
    }

    /// The statement that its run is to have, if a part of it was built in one.
    pub(super) fn scoped(&self) -> Option<crate::StmtContext> {
        match &self.inner {
            LoweredInner::Index(_) => None,
            LoweredInner::Apply(_, scoped) => scoped.clone(),
        }
    }

    /// As [`LoweredJoin::build`].
    pub(super) fn build(
        self,
        scoped: &crate::StmtContext,
        state: &BuildState,
        boundary: &Arc<Boundary>,
        route: RouteStats,
    ) -> Result<(SegmentLookup, RouteStats), DriverError> {
        let (id, tasks, meta) = (self.plan.id(), self.tasks(), self.meta);
        let statement = scoped.statement_memory();
        let failed = |error: String| DriverError::from(diagnostic(&statement, error));
        let planned = self.planned;
        let (inner, outer) = (planned.inner, 1 - planned.inner);
        let (input, edge) = (&planned.inputs[outer], outer as u32);
        let mut child = self.outer;
        let reads = input.members || input.reads(child.as_ref());
        if input.members == self.members.is_empty() || !reads {
            return Err(ExecError::internal("TiForth lookup join input schema mismatch").into());
        }
        scope_reads(&mut child, scoped);
        let (side, route) = if self.members.is_empty() {
            let chunks = side_chunks(false, planned.algorithm, 1, &meta);
            let side = Side::native(input, child, chunks, &meta, boundary, edge, None);
            (side, route)
        } else {
            let (members, route) =
                InputMembers::lower(&self.members, child, tasks, scoped, state, boundary, route)?;
            let chunks = chunks_over_members(false, planned.algorithm, 1, members.init_cap());
            (Side::over(input, members.on_edge(edge), chunks), route)
        };
        let output_rows = NonZeroUsize::new(meta.max_chunk_size()).expect("nonempty host chunks");
        let JoinTemplate::Lookup(template) =
            planned.template(output_rows, false, None).map_err(failed)?
        else {
            return Err(failed("a lookup join is bound as another join".to_owned()));
        };
        let lists = self.join.condition_lists();
        let conditions = ConditionInputs::of(planned, &lists, scoped)?;
        let tracker = statement.operator_tracker(i64::from(id));
        sql_proof_trace!(
            "TiForth SQL LookupJoin id={id} tasks={tasks} {}",
            planned.describe()
        );
        let stats = state.executor_runtime_stats_source.clone();
        let stats = stats.filter(|_| !state.untraced);
        let (required, edge) = (Arc::<AtomicUsize>::default(), inner as u32);
        let inner = match (self.inner, self.join.apply()) {
            (LoweredInner::Index(lookups), _) => InnerSide::Index(Box::new(lookups.build(
                planned, &template, &meta, scoped, &tracker, stats, boundary, edge,
            )?)),
            (LoweredInner::Apply(inners, _), Some(apply)) => {
                let asked = (!self.below_stage && self.taken_as_asked, required.clone());
                InnerSide::Apply(ApplySide::new(
                    inners, apply, planned, &template, scoped, &tracker, stats, boundary, edge,
                    asked,
                )?)
            }
            (LoweredInner::Apply(..), None) => {
                return Err(failed("an Apply has another node".to_owned()));
            }
        };
        let lookup = SegmentLookup {
            id,
            side,
            pages: input.pages.clone(),
            input: (input.id, input.key),
            filter: SideFilter::of(input).map_err(failed)?,
            conditions,
            template,
            inner,
            tasks,
            statement: statement.clone(),
            tracker,
            required,
            read_charge: Arc::default(),
            opened: false,
        };
        Ok((lookup, route))
    }
}

impl IndexLookups {
    #[allow(clippy::too_many_arguments)]
    fn build(
        self,
        planned: &PlannedJoin,
        template: &LookupJoinTemplate,
        meta: &ExecutorMeta,
        scoped: &crate::StmtContext,
        tracker: &Arc<tidb_memory::Tracker>,
        stats: Option<Arc<dyn ExecutorRuntimeStatsSource>>,
        boundary: &Arc<Boundary>,
        edge: u32,
    ) -> Result<IndexSide, DriverError> {
        let outer = 1 - planned.inner;
        let input = &planned.inputs[outer];
        let types = self.children[outer].ret_field_types();
        let left_width = self.children[0].schema().len();
        let contents = LookupContents::new(
            &self.lookup,
            &self.equalities,
            left_width,
            types,
            &planned.parameters,
        )?;
        let IndexLookupSource::Builder(builder) = self.lookup.source;
        let inner = Inner {
            types: builder.ret_field_types().to_vec(),
            builder,
            idle: Mutex::default(),
            contents,
            layout: template.subplan().clone(),
            parameter_types: (planned.parameters.iter())
                .map(|&column| types[column].clone())
                .collect(),
            parameters_computed: (planned.parameters.iter())
                .map(|&column| input.computed(column))
                .collect(),
            parameter_check: OutputCheck::default(),
            stmt: scoped.clone(),
            tracker: tracker.clone(),
            chunk_rows: (meta.init_cap(), meta.max_chunk_size()),
            boundary: boundary.clone(),
            edge,
        };
        Ok(IndexSide {
            inner: Arc::new(inner),
            workers: planned.tasks.tasks,
            most: scoped.index_join_batch_size().max(1),
            reads_as_asked: planned.limits_probe() && !self.hashes_outer,
            ranges_bytes: self.ranges_bytes,
            outer_width: self.children[outer].schema().len(),
            stats,
            hashes_outer: self.hashes_outer,
            hashes_batch: planned.hashes_batch(),
            times: None,
        })
    }
}

/// What a lookup join's opens report to EXPLAIN ANALYZE, as Go's
/// `indexLookUpJoinRuntimeStats`.
struct LookupTimes {
    stats: IndexLookUpJoinRuntimeStats,
    /// Its native executor's workers match the rows, and not its Next.
    workers_match: bool,
    /// The nanoseconds spent in the join's pipe, and those of them in which
    /// it grouped inner rows.
    piped: AtomicU64,
    built: AtomicU64,
}

fn add_elapsed(total: &AtomicU64, start: Instant) {
    let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    total.fetch_add(nanos, Ordering::Relaxed);
}

impl LookupTimes {
    fn new(workers: NonZeroUsize, workers_match: bool) -> Self {
        Self {
            stats: IndexLookUpJoinRuntimeStats::new(workers.get()),
            workers_match,
            piped: AtomicU64::new(0),
            built: AtomicU64::new(0),
        }
    }

    fn register(&self, source: &Arc<dyn ExecutorRuntimeStatsSource>, plan_id: i32) {
        let built = self.built.load(Ordering::Relaxed);
        let piped = self.piped.load(Ordering::Relaxed);
        self.stats.record_build(Duration::from_nanos(built));
        let matched = Duration::from_nanos(piped.saturating_sub(built));
        match self.workers_match {
            true => self.stats.record_join(matched),
            false => self.stats.record_probe(matched),
        }
        source.register_stats(i64::from(plan_id), Box::new(self.stats.snapshot()));
    }
}

/// The join's pipe, timed.
struct TimedPipe {
    join: LookupJoin,
    times: Arc<LookupTimes>,
}

impl PipeOperator<TiForthTypes> for TimedPipe {
    fn name(&self) -> &str {
        PipeOperator::<TiForthTypes>::name(&self.join)
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        page: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let start = Instant::now();
        let output = self.join.pipe(ctx, task, page);
        add_elapsed(&self.times.piped, start);
        output
    }

    fn has_drain(&self) -> bool {
        PipeOperator::<TiForthTypes>::has_drain(&self.join)
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let start = Instant::now();
        let output = self.join.drain(ctx, task);
        add_elapsed(&self.times.piped, start);
        output
    }
}

/// The inner side, for every task and every open.
struct Inner {
    builder: Arc<dyn IndexJoinReaderBuilder>,
    /// The inner workers that no lookup uses now, until the join closes: at
    /// most one for each task.
    idle: Mutex<Vec<Box<dyn IndexJoinInnerWorker>>>,
    contents: LookupContents,
    layout: SubplanLayout,
    parameter_types: Vec<FieldType>,
    /// Of each parameter, whether a member below the join computed it.
    parameters_computed: Vec<bool>,
    parameter_check: OutputCheck,
    types: Vec<FieldType>,
    stmt: crate::StmtContext,
    tracker: Arc<tidb_memory::Tracker>,
    /// The capacity of the chunk its rows are read into, at first and at most.
    chunk_rows: (usize, usize),
    boundary: Arc<Boundary>,
    edge: u32,
}

/// The bytes of the chunk a lookup reads into, on the join's tracker.
struct ChunkBytes(Arc<tidb_memory::Tracker>, i64);

impl ChunkBytes {
    fn set(&mut self, bytes: i64) {
        // Counted before the charge, whose quota action may unwind.
        let grown = bytes - std::mem::replace(&mut self.1, bytes);
        self.0.consume(grown);
    }
}

impl Drop for ChunkBytes {
    fn drop(&mut self) {
        self.0.consume(-self.1);
    }
}

/// The full chunks of inner rows that a lookup reads at a time where the join
/// takes them as they come (`IndexSide::hashes_batch`). It reads on once the join
/// has taken them, so it holds no more than these, and stops soon if the join
/// ends.
const WINDOW_CHUNKS: usize = 4;

/// The inner side in one open of the join.
struct Lookups {
    inner: Arc<Inner>,
    lane: host_run::IoLane,
    memory: HostMemory,
    scope: Arc<ReaderScope>,
    reads: Arc<ReadCharge>,
    times: Option<Arc<LookupTimes>>,
    /// How many rows a lookup reads before the join takes them.
    window: usize,
}

/// A lookup that has begun and not ended: dropping it closes it, wherever that
/// is. It is dropped where its thread can wait, as Close can. Only the drop takes
/// what it has.
struct Open(Arc<Lookups>, Option<Box<Reading>>);

impl Drop for Open {
    fn drop(&mut self) {
        let Some(reading) = self.1.take() else { return };
        let Reading {
            mut executor,
            worker,
            next_io,
            fetched,
            ..
        } = *reading;
        let counts = with_next_io_acc(Some(next_io.clone()));
        // Go logs an error of this Close.
        let _ = recover_worker_panic(|| executor.close());
        drop(executor);
        drop(counts);
        self.0.reads.add_worker(&next_io);
        if let Some(times) = &self.0.times {
            times.stats.record_fetch(fetched);
        }
        lock(&self.0.inner.idle).extend(worker);
    }
}

/// What an [`Open`] lookup has.
struct Reading {
    executor: Box<dyn Executor>,
    /// None once a read has panicked: no other lookup takes it then.
    worker: Option<Box<dyn IndexJoinInnerWorker>>,
    chunk: Chunk,
    charge: ChunkBytes,
    _probes: tidb_executor_join::join::LookupCharge,
    next_io: Arc<NextIoAcc>,
    fetched: Duration,
}

impl Lookups {
    /// Fails once the statement is killed or no row is wanted.
    fn going(&self) -> Result<(), ExecError> {
        check(&self.scope.statement).and_then(|()| self.scope.outlet.check_reads())
    }

    /// Starts one lookup, on a thread that can wait.
    fn begin(&self, parameters: Vec<Batch>) -> Result<Reading, ExecError> {
        let (inner, statement) = (&*self.inner, &self.scope.statement);
        let failed = |error: ArrowError| diagnostic(statement, error);
        self.going()?;
        let start = Instant::now();
        let mut chunks = Vec::with_capacity(parameters.len());
        for page in parameters {
            let page = materialize(&page, &self.memory).map_err(failed)?;
            let rows = page.num_rows();
            let mut chunk = Chunk::new(&inner.parameter_types, rows, rows);
            write_page(
                &page,
                0..rows,
                PageOutput::passed(&inner.layout.parameters, &inner.parameters_computed),
                &inner.parameter_types,
                &mut chunk,
                &inner.parameter_check,
                &inner.boundary,
            )?;
            chunks.push(chunk);
        }
        let (probes, charge) = inner.contents.probes(&inner.stmt, chunks, &inner.tracker)?;
        if let Some(times) = &self.times {
            times.stats.record_construct(start.elapsed());
        }
        let start = Instant::now();
        // Its workers, too, count here what they read.
        let next_io = Arc::<NextIoAcc>::default();
        let _next_io = with_next_io_acc(Some(next_io.clone()));
        let idle = lock(&inner.idle).pop();
        let mut worker = idle.unwrap_or_else(|| inner.builder.clone().worker());
        let executor = worker.build_executor_for_index_join(probes)?;
        Ok(Reading {
            executor,
            worker: Some(worker),
            chunk: Chunk::new(&inner.types, inner.chunk_rows.0, inner.chunk_rows.1),
            charge: ChunkBytes(inner.tracker.clone(), 0),
            _probes: charge,
            next_io,
            fetched: start.elapsed(),
        })
    }

    /// Reads the next window. Returns whether the lookup has ended.
    fn window(&self, reading: &mut Reading, pages: &mut Vec<Page>) -> Result<bool, ExecError> {
        let inner = &*self.inner;
        let start = Instant::now();
        let _next_io = with_next_io_acc(Some(reading.next_io.clone()));
        let (mut rows, mut ended) = (0, false);
        while rows < self.window && !ended {
            self.going()?;
            reading.executor.next(&mut reading.chunk)?;
            reading.charge.set(reading.chunk.memory_usage());
            rows += reading.chunk.num_rows();
            ended = reading.chunk.num_rows() == 0;
            if !ended {
                let inlet = inner.boundary.inlet(inner.edge);
                let page = input_page(
                    &reading.chunk,
                    &inner.layout.rows,
                    &inner.types,
                    &self.memory,
                    inlet,
                );
                pages.push(page.map_err(|error| diagnostic(&self.scope.statement, error))?);
            }
        }
        reading.fetched += start.elapsed();
        Ok(ended)
    }

    /// Reads one window, and closes the lookup if that was the last one.
    fn step(
        self: &Arc<Self>,
        next: Next,
        pages: &mut Vec<Page>,
    ) -> Result<Option<Open>, ExecError> {
        let mut open = match next {
            Next::Begin(parameters) => {
                let begun = recover_worker_panic(|| self.begin(parameters))?;
                Open(self.clone(), Some(Box::new(begun)))
            }
            Next::Window(open) => open,
        };
        let reading = open.1.as_mut().expect("an open lookup");
        // The outer result is that of a panic.
        let read = recover_worker_panic(|| Ok(self.window(reading, pages)));
        if read.is_err() {
            reading.worker = None;
        }
        let ended = read??;
        Ok((!ended).then_some(open))
    }

    /// Reads the next window on a lane, into `answer`.
    fn go_on(self: &Arc<Self>, answer: &Arc<Mutex<Answer>>, next: Next) {
        let (lookups, shared) = (self.clone(), answer.clone());
        let run = move || {
            let mut pages = Vec::new();
            let read = lookups.step(next, &mut pages);
            let mut answer = lock(&shared);
            let mut abandoned = None;
            match read {
                Ok(open) => {
                    answer.pages.extend(pages);
                    match open {
                        // The join went away meanwhile.
                        Some(open) if answer.dropped => abandoned = Some(open),
                        Some(open) => answer.open = Some(open),
                        None => answer.ended = Some(Ok(())),
                    }
                }
                Err(error) => answer.ended = Some(Err(error)),
            }
            let waker = answer.waker.take();
            drop(answer);
            drop(abandoned);
            if let Some(waker) = waker {
                waker.wake();
            }
        };
        // Refused, `run` is dropped here, and closes the lookup it has.
        if self.lane.spawn(run).is_err() {
            lock(answer).ended = Some(Err(ExecError::internal("TiDB reader lanes closed")));
        }
    }
}

/// What a lane is to do for a lookup.
enum Next {
    Begin(Vec<Batch>),
    Window(Open),
}

/// [`Lookups`] as the join asks them.
struct Asked(Arc<Lookups>);

impl Subplan for Asked {
    fn start(&self, parameters: Vec<Batch>) -> Box<dyn SubplanRun> {
        let answer = Arc::new(Mutex::new(Answer::default()));
        self.0.go_on(&answer, Next::Begin(parameters));
        Box::new(Lookup {
            answer,
            lookups: self.0.clone(),
            handed: None,
        })
    }
}

/// The rows of a lookup that the join has not taken.
#[derive(Default)]
struct Answer {
    pages: std::collections::VecDeque<Page>,
    /// Between two windows.
    open: Option<Open>,
    ended: Option<Result<(), ExecError>>,
    /// The join takes no more.
    dropped: bool,
    waker: Option<Waker>,
}

struct Lookup {
    answer: Arc<Mutex<Answer>>,
    lookups: Arc<Lookups>,
    /// When the join got the page that it groups now.
    handed: Option<Instant>,
}

impl SubplanRun for Lookup {
    fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<Batch, ArrowError>>> {
        if let (Some(times), Some(handed)) = (&self.lookups.times, self.handed.take()) {
            add_elapsed(&times.built, handed);
        }
        let mut answer = lock(&self.answer);
        let page = answer.pages.pop_front();
        // The next window is read once the join has taken this one.
        let next = if page.is_none() {
            answer.open.take()
        } else {
            None
        };
        let polled = match (page, &answer.ended) {
            (Some(page), _) => {
                self.handed = self.lookups.times.as_ref().map(|_| Instant::now());
                Poll::Ready(Some(Ok(Batch::all(page))))
            }
            (None, Some(Ok(()))) => Poll::Ready(None),
            (None, Some(Err(error))) => Poll::Ready(Some(Err(LookupFailed::arrow(error.clone())))),
            (None, None) => {
                answer.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        };
        drop(answer);
        if let Some(next) = next {
            self.lookups.go_on(&self.answer, Next::Window(next));
        }
        polled
    }
}

impl Drop for Lookup {
    fn drop(&mut self) {
        let mut answer = lock(&self.answer);
        answer.dropped = true;
        let open = answer.open.take();
        drop(answer);
        if let Some(open) = open {
            // On a lane, as Close can wait, and there before the run has joined.
            // A run whose lanes have failed refuses it, which drops it here.
            let _ = self.lookups.lane.spawn(move || drop(open));
        }
    }
}

/// The outer side as the run reads it: in the sizes of the join's batches, as
/// Go's outer worker does, so that it reads no row that no batch needs yet.
struct OuterRead {
    read: JoinRead,
    /// What `read` asks its child for.
    asks: Arc<AtomicUsize>,
    /// What its native reads count in.
    next_io: Arc<NextIoAcc>,
    reads: Arc<ReadCharge>,
    batch: BatchRows,
    /// Of the batch at hand, and the rows it still takes.
    size: usize,
    left: usize,
    /// What the join's parent asks for now.
    required: Arc<AtomicUsize>,
}

impl NativeRead for OuterRead {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        self.read_for(0)
    }

    fn read_for(&mut self, task: usize) -> Result<Option<Page>, ExecError> {
        if self.left == 0 {
            self.size = match self.batch {
                BatchRows::Wanted(most) => self.required.load(Ordering::Acquire).clamp(1, most),
                BatchRows::Doubling { first, .. } if self.size == 0 => first,
                BatchRows::Doubling { most, .. } => self.size.saturating_mul(2).min(most),
            };
            self.left = self.size;
        }
        self.asks.store(self.left, Ordering::Release);
        let page = self.read.read_for(task);
        self.reads.add_worker(&self.next_io);
        let page = page?;
        let rows = page.as_ref().map_or(0, |page| page.num_rows());
        self.left = self.left.saturating_sub(rows);
        Ok(page)
    }
}

/// An IndexJoin or an Apply of a segment, lowered for one execution over its
/// built outer child: what each open of it runs.
pub(super) struct SegmentLookup {
    pub(super) id: i32,
    side: Side,
    /// The pages the outer side hands the join, its plan id and the first
    /// key's column there.
    pages: SchemaRef,
    input: (i32, Option<usize>),
    filter: Option<SideFilter>,
    conditions: ConditionInputs,
    template: Arc<LookupJoinTemplate>,
    inner: InnerSide,
    /// [`LoweredLookup::tasks`].
    pub(super) tasks: NonZeroUsize,
    pub(super) statement: crate::StatementMemory,
    tracker: Arc<tidb_memory::Tracker>,
    /// As `SegmentJoin::required` and `SegmentJoin::read_charge`.
    pub(super) required: Arc<AtomicUsize>,
    pub(super) read_charge: Arc<ReadCharge>,
    opened: bool,
}

/// The inner side of a [`SegmentLookup`].
enum InnerSide {
    Index(Box<IndexSide>),
    Apply(ApplySide),
}

struct IndexSide {
    inner: Arc<Inner>,
    /// The inner workers of the native join.
    workers: NonZeroUsize,
    /// `tidb_index_join_batch_size`.
    most: usize,
    /// It outputs every outer row (`PlannedJoin::limits_probe`), and reads as
    /// many as its parent asks for. Go's IndexNestedLoopHashJoin does not.
    reads_as_asked: bool,
    ranges_bytes: i64,
    /// The columns of its native outer child.
    outer_width: usize,
    stats: Option<Arc<dyn ExecutorRuntimeStatsSource>>,
    /// [`IndexLookups::hashes_outer`].
    hashes_outer: bool,
    /// The outer rows of a batch are the join's build side, and the results have
    /// no order.
    hashes_batch: bool,
    /// This open's.
    times: Option<Arc<LookupTimes>>,
}

impl SegmentLookup {
    /// Opens the outer child; a run of the inner side opens that.
    pub(super) fn open(&mut self) -> Result<(), ExecError> {
        self.opened = true;
        if let InnerSide::Apply(apply) = &mut self.inner {
            apply.open();
        }
        self.side
            .open(&self.statement, self.id, &self.tracker, None)
    }

    /// As `SegmentJoin::begin`. The workers of Go's IndexJoin start here, each
    /// with a copy of the ranges, which stay charged as long as the statement
    /// runs.
    pub(super) fn begin(&mut self) {
        if let InnerSide::Index(index) = &self.inner {
            let workers = i64::try_from(index.workers.get()).unwrap_or(i64::MAX);
            let ranges = index.ranges_bytes.saturating_mul(workers);
            self.statement.stmt_tracker().consume(ranges);
        }
        self.side.begin();
    }

    /// Whether its run is one task over one native input, so that the thread in
    /// Next can run all of it. That is a serial Apply: what its inner side needs
    /// is run between two turns, on that thread too. These keep the run whose
    /// steps go to other threads ([`StatementRound`]):
    ///
    /// - A parallel Apply: its workers run the inner side while the join and the
    ///   outer side go on.
    /// - An IndexJoin: its lookups are read on I/O lanes, several at once.
    /// - One below a stage, such as a Sort or an aggregate, which takes the join's
    ///   rows as part of its own run ([`JoinBelow`]).
    pub(super) fn is_serial(&self) -> bool {
        let one = matches!(&self.inner, InnerSide::Apply(apply) if apply.is_serial());
        self.tasks.get() == 1 && one
    }

    /// What a run whose reads answer to `scope` takes of this open.
    pub(super) fn feed(&mut self, scope: &Arc<ReaderScope>) -> Result<LookupFeed, ExecError> {
        let memory = tidb_tiforth_statement::bind_page_on(&self.statement, self.tracker.clone())
            .map_err(|error| diagnostic(&self.statement, error))?;
        self.read_charge = Arc::default();
        let failed = SqlErrorSlot::default();
        let config = self.conditions.config(&failed)?;
        let filter = self
            .filter
            .as_ref()
            .map(|filter| filter.pipe(&memory, self.tasks.get(), &config))
            .transpose()
            .map_err(|error| diagnostic(&self.statement, error))?;
        let (id, key) = self.input;
        let (inner, required, charged, width) = match &mut self.inner {
            InnerSide::Index(index) => {
                let feed = index.feed();
                let charged = match &self.side {
                    Side::Native(reader) => {
                        lock(reader).native.next_io = Some(feed.next_io.clone());
                        ChargedRows::ByRead
                    }
                    _ => ChargedRows::FirstNext(self.read_charge.clone()),
                };
                let asks = Some(feed.asks.clone());
                (FeedInner::Index(feed), asks, charged, index.outer_width)
            }
            // Go's NestedLoopApplyExec asks for full chunks, in its own Next.
            InnerSide::Apply(apply) => (FeedInner::Apply(apply.feed()), None, ChargedRows::All, 0),
        };
        let rows = Arc::new(SideRows {
            id,
            key,
            charge: self.read_charge.clone(),
            charged,
            width,
        });
        let members = self.side.pipes(&self.pages, &self.statement, &rows)?;
        // As in `SegmentJoin::feed`.
        let mut failures: Vec<_> = (members.iter())
            .map(|members| members.failure.clone())
            .collect();
        failures.push(MemberFailure::new(failed.clone()));
        let read = JoinRead {
            id,
            reader: self.side.reader(&rows)?,
            memory: memory.clone(),
            scope: scope.clone(),
            required,
        };
        let outer = OuterFeed {
            read,
            members,
            filter,
            memory,
            config,
            failures,
            failed,
            template: self.template.clone(),
            tasks: self.tasks,
            required: self.required.clone(),
            reads: self.read_charge.clone(),
            stmt: self.conditions.stmt.clone(),
        };
        Ok(LookupFeed { outer, inner })
    }

    /// Its parent took `rows` rows with a Next.
    pub(super) fn taken(&self, rows: usize) {
        if let InnerSide::Apply(apply) = &self.inner {
            apply.taken(rows);
        }
    }

    /// Closes the outer child, once the run has joined: every run of the inner
    /// side has closed its own executor by then.
    pub(super) fn close(&mut self) -> Result<(), ExecError> {
        if !std::mem::take(&mut self.opened) {
            return Ok(());
        }
        match &mut self.inner {
            InnerSide::Index(index) => index.close(self.id),
            InnerSide::Apply(apply) => apply.close(self.id),
        }
        tidb_driver_error::panic_recovery::recover_executor_panic(|| self.side.close())
    }
}

impl IndexSide {
    fn feed(&mut self) -> IndexFeed {
        self.times = self
            .stats
            .as_ref()
            .map(|_| Arc::new(LookupTimes::new(self.workers, self.hashes_outer)));
        IndexFeed {
            asks: Arc::default(),
            next_io: Arc::default(),
            inner: self.inner.clone(),
            workers: self.workers,
            most: self.most,
            reads_as_asked: self.reads_as_asked,
            hashes_batch: self.hashes_batch,
            times: self.times.clone(),
        }
    }

    fn close(&mut self, id: i32) {
        lock(&self.inner.idle).clear();
        if let (Some(source), Some(times)) = (&self.stats, self.times.take()) {
            times.register(source, id);
        }
    }
}

/// One open of a [`SegmentLookup`] as its run takes it.
pub(super) struct LookupFeed {
    pub(super) outer: OuterFeed,
    inner: FeedInner,
}

/// What it takes besides the inner side.
pub(super) struct OuterFeed {
    read: JoinRead,
    /// Below the filter.
    members: Option<SidePipes>,
    filter: Option<Arc<selection_pipe::SelectionPipe>>,
    pub(super) memory: HostMemory,
    config: ExpressionConfig,
    /// As `JoinSides::failures`; the last is `failed`.
    pub(super) failures: Vec<MemberFailure>,
    failed: SqlErrorSlot,
    template: Arc<LookupJoinTemplate>,
    tasks: NonZeroUsize,
    required: Arc<AtomicUsize>,
    reads: Arc<ReadCharge>,
    stmt: crate::StmtContext,
}

enum FeedInner {
    Index(IndexFeed),
    Apply(ApplyFeed),
}

struct IndexFeed {
    /// [`OuterRead::asks`] and [`OuterRead::next_io`].
    asks: Arc<AtomicUsize>,
    next_io: Arc<NextIoAcc>,
    inner: Arc<Inner>,
    workers: NonZeroUsize,
    most: usize,
    reads_as_asked: bool,
    hashes_batch: bool,
    times: Option<Arc<LookupTimes>>,
}

impl LookupFeed {
    /// The start of the pipeline that takes the join's rows.
    pub(super) async fn build(self, host: &RunHost) -> Result<JoinProbe, ArrowError> {
        match self.inner {
            FeedInner::Index(index) => index.build(self.outer, host).await,
            FeedInner::Apply(apply) => apply.build(self.outer, host),
        }
    }

    /// The same for a run on the thread in Next ([`SegmentLookup::is_serial`]).
    pub(super) fn build_serial(self) -> Result<StartedApply, ArrowError> {
        match self.inner {
            FeedInner::Index(_) => Err(ArrowError::host("an IndexJoin reads on I/O lanes")),
            FeedInner::Apply(apply) => apply.start(self.outer, None),
        }
    }
}

/// The gated source of an ordered run. A task that asks for its next input is
/// done with its current one before it waits at the gate: the task that reads
/// may itself wait for all the earlier inputs, to fail in their order, and the
/// rows of the later ones that wait for their turn need not wait for its read.
struct AheadOfGate {
    source: SharedSourceOp<TiForthTypes>,
    failure: host_run::InputOrderedFailure,
}

impl SourceOperator<TiForthTypes> for AheadOfGate {
    fn name(&self) -> &str {
        self.source.name()
    }

    fn source(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.failure.next_input(task);
        self.source.source(ctx, task)
    }

    fn frontend(&self) -> Vec<TaskGroup<TiForthTypes>> {
        self.source.frontend()
    }

    fn backend(&self) -> Option<TaskGroup<TiForthTypes>> {
        self.source.backend()
    }
}

impl IndexFeed {
    /// The start of the pipeline that takes the join's rows. The join reads
    /// its first batch here: an outer side that ends in it keeps one task
    /// busy, and more would only start and end.
    async fn build(self, feed: OuterFeed, host: &RunHost) -> Result<JoinProbe, ArrowError> {
        let wanted = feed.required.load(Ordering::Acquire).max(1);
        // Go doubles the size before its first batch.
        let first = wanted.saturating_mul(2).min(self.most);
        let (batch, first) = match self.reads_as_asked {
            true => (BatchRows::Wanted(usize::MAX), wanted),
            false => {
                let most = self.most;
                (BatchRows::Doubling { first, most }, first)
            }
        };
        let outer = OuterRead {
            read: feed.read,
            asks: self.asks,
            next_io: self.next_io,
            reads: feed.reads.clone(),
            batch,
            size: 0,
            left: 0,
            required: feed.required.clone(),
        };
        let outer = Arc::new(Mutex::new(outer));
        let (outer, ended) = host.read_first(outer, first, usize::MAX).await?;
        let tasks = if ended { NonZeroUsize::MIN } else { feed.tasks };
        // Beside each other the lookups have lanes of their own, and the read
        // of the outer side has one, so that the run's waiting thread stays
        // free for the rows of the other tasks.
        let (lane, reads_on) = match tasks.get() {
            1 => (host.io_lane(), None),
            _ => (
                host.own_lanes("IndexJoinInnerWorker", self.workers.get()),
                Some(host.own_lanes("IndexJoinOuterWorker", 1)),
            ),
        };
        let window = self.inner.chunk_rows.1.saturating_mul(WINDOW_CHUNKS);
        let subplan = BoundSubplan {
            layout: feed.template.subplan().clone(),
            host: Arc::new(Asked(Arc::new(Lookups {
                inner: self.inner,
                lane,
                memory: feed.memory.clone(),
                scope: host.reader_scope().clone(),
                reads: feed.reads,
                times: self.times.clone(),
                window: match self.hashes_batch {
                    true => window,
                    false => usize::MAX,
                },
            }))),
        };
        let (required, scope) = (feed.required, host.reader_scope().clone());
        let execution = LookupJoinExecution {
            tasks,
            // Zero ends the join.
            wanted: Arc::new(move || match scope.outlet.has_enough() {
                true => 0,
                false => required.load(Ordering::Acquire).max(1),
            }),
            batch,
            runs: NonZeroUsize::MIN,
            in_order: true,
        };
        let join = feed
            .template
            .instance(feed.memory, feed.config, subplan, execution)?;
        let input = host.input_on::<TiForthTypes>("tidb-indexjoin-reader", outer, reads_on);
        let ordered = (tasks.get() > 1 && !self.hashes_batch).then(|| {
            host.release_in_order(tasks.get());
            input.in_order();
            host.input_ordered_failure()
        });
        let ([_, mut pipes], meters) = JoinSides::pipes([None, feed.members], [None, feed.filter]);
        // The tasks behind the first one start when they can read.
        let parked: Vec<SharedResumer> = (1..tasks.get())
            .map(|_| Arc::new(CallbackResumer::default()) as SharedResumer)
            .collect();
        let mut source = join.gate(input, parked.iter().cloned());
        if let Some(failure) = &ordered {
            source = Arc::new(AheadOfGate {
                source,
                failure: failure.clone(),
            });
        }
        let pipe: SharedPipeOp<TiForthTypes> = match self.times {
            Some(times) => Arc::new(TimedPipe { join, times }),
            None => Arc::new(join),
        };
        match &ordered {
            Some(failure) => {
                let statement = host.statement();
                pipes =
                    InputOrderedPipe::wrap(pipes, tasks.get(), failure, statement, &feed.failed);
                // Go matches the batches in order, in its caller's Next.
                pipes.push(InputOrderedPipe::over(
                    pipe,
                    tasks.get(),
                    failure,
                    statement,
                    &feed.failed,
                    Some(feed.stmt.clone()),
                ));
            }
            None => pipes.push(pipe),
        }
        Ok(JoinProbe {
            channels: vec![RunChannel { source, pipes }],
            pipes: Vec::new(),
            tasks: tasks.get(),
            parked,
            ordered: ordered.clone().map(|failure| (failure, feed.stmt)),
            end: ProbeEnd {
                times: None,
                meters,
                _waiting: None,
                ordered,
            },
        })
    }
}
