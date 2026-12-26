//! The SQL adapter of the core HashJoin (#refine:#202): a join bound with
//! its plan ([`binding`]), run as two pipelines over its two children.

use super::host_run::{context, NativeRead, RunOptions, StatementRound};
use super::inner::ReopenRounds;
use super::*;
use crate::driver::physical_builder::tiforth_route_stats::RouteStats;
use crate::driver::physical_builder::tiforth_routes::{self, OrDecline};
use crate::driver::physical_builder::tiforth_sql_count::spill_io::NativeSpill;
use crate::driver::physical_builder::tiforth_tasks::{tiforth_tasks, NativeWorkers, TaskPlan};
use crate::tiforth_hashjoin_tcp_probe::Probe;
use binding::{JoinInput, PlannedJoin};
use broken_pipeline::{
    Continuation, PipeOperator, Pipeline, PipelineChannel, SharedSourceOp, SinkOperator,
    SourceOperator, Task, TaskGroup, TaskStatus,
};
use stats::{JoinStats, JoinTimes, TaskTimes};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tidb_planner_core_operator_physicalop::PhysicalHashJoin;
use tiforth_functions::scalar::Scalar;
use tiforth_operator::hash_join::{
    BuildSide, HashJoin, HashJoinExecution, HashJoinPlan, HashJoinProbe, HashJoinSpill,
    HashJoinTemplate, InputColumn, JoinConditions, JoinKey, JoinMode, JoinPredicate, KeyEquality,
    OutputColumn,
};
use tiforth_types::RecordBatchLayout;

#[path = "tiforth_sql_join_binding.rs"]
pub(in crate::driver::physical_builder) mod binding;
#[path = "tiforth_sql_join_stats.rs"]
mod stats;

#[derive(Clone, Copy, Debug)]
enum Stage {
    Build,
    Probe,
}

/// Traces the HashJoin's own task groups: the start of each group, its
/// continuation and its end.
#[derive(Clone)]
struct GroupTrace {
    id: i32,
    stage: Stage,
    // The join's times by task, where the statement reports them.
    times: Option<Arc<JoinTimes>>,
    // Host parity: the build index's first grant is refused. Only in this
    // crate's tests and `tiforth-count-test` builds (#216).
    #[cfg(any(test, feature = "tiforth-count-test"))]
    fail_build: Option<crate::StatementMemory>,
}

impl GroupTrace {
    fn groups(&self, groups: Vec<TaskGroup<TiForthTypes>>) -> Vec<TaskGroup<TiForthTypes>> {
        groups.into_iter().map(|group| self.group(group)).collect()
    }

    fn group(&self, group: TaskGroup<TiForthTypes>) -> TaskGroup<TiForthTypes> {
        let (id, stage) = (self.id, self.stage);
        let name: Arc<str> = group.name().into();
        let tasks = group.num_tasks();
        let continued = group.continuation().is_some();
        #[cfg(any(test, feature = "tiforth-count-test"))]
        let fail_build = self
            .fail_build
            .clone()
            .filter(|_| &*name == "hash-join-build-index");
        let started = AtomicBool::new(false);
        let finished = AtomicUsize::new(0);
        let step = group.task().clone();
        let times = self.times.clone();
        let task = {
            let name = name.clone();
            let hint = step.hint();
            Task::with_hint(
                step.name().to_owned(),
                move |ctx, task| {
                    if !started.swap(true, Ordering::AcqRel) {
                        eprintln!("HASHJOIN group id={id} stage={stage:?} name={name}");
                        #[cfg(any(test, feature = "tiforth-count-test"))]
                        if let Some(statement) = &fail_build {
                            tidb_tiforth_statement::host_parity_limit_next_grant(statement);
                        }
                    }
                    let spent = times.as_ref().map(|times| match stage {
                        Stage::Build => &times.build,
                        Stage::Probe => &times.probe,
                    });
                    let result = TaskTimes::timed(spent, task, || step.run(ctx, task));
                    #[cfg(any(test, feature = "tiforth-count-test"))]
                    if let Some((site, bytes)) = fail_build
                        .as_ref()
                        .and_then(tidb_tiforth_statement::host_parity_take_refusal)
                    {
                        eprintln!("HASHJOIN build_refused id={id} site={site} bytes={bytes}");
                    }
                    if !continued
                        && matches!(result, Ok(TaskStatus::Finished))
                        && finished.fetch_add(1, Ordering::AcqRel) + 1 == tasks
                    {
                        eprintln!("HASHJOIN group_done id={id} stage={stage:?} name={name}");
                    }
                    result
                },
                hint,
            )
        };
        let Some(next) = group.continuation().cloned() else {
            return TaskGroup::new(name.to_string(), task, tasks);
        };
        let hint = next.hint();
        let continuation = Continuation::with_hint(
            next.name().to_owned(),
            {
                let name = name.clone();
                move |ctx| {
                    let result = next.run(ctx);
                    if matches!(result, Ok(TaskStatus::Finished)) {
                        eprintln!(
                            "HASHJOIN continued id={id} stage={stage:?} name={}",
                            next.name()
                        );
                        eprintln!("HASHJOIN group_done id={id} stage={stage:?} name={name}");
                    }
                    result
                }
            },
            hint,
        );
        TaskGroup::with_continuation(name.to_string(), task, tasks, continuation)
    }
}

struct TracedBuild {
    join: Arc<HashJoin>,
    trace: GroupTrace,
}

impl SinkOperator<TiForthTypes> for TracedBuild {
    fn name(&self) -> &str {
        SinkOperator::<TiForthTypes>::name(&*self.join)
    }

    fn sink(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        page: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let spent = self.trace.times.as_ref().map(|times| &times.partition);
        TaskTimes::timed(spent, task, || self.join.sink(ctx, task, page))
    }

    fn frontend(&self) -> Vec<TaskGroup<TiForthTypes>> {
        self.trace
            .groups(SinkOperator::<TiForthTypes>::frontend(&*self.join))
    }

    fn backend(&self) -> Option<TaskGroup<TiForthTypes>> {
        SinkOperator::<TiForthTypes>::backend(&*self.join).map(|group| self.trace.group(group))
    }
}

struct TracedProbe {
    probe: HashJoinProbe,
    trace: GroupTrace,
}

impl PipeOperator<TiForthTypes> for TracedProbe {
    fn name(&self) -> &str {
        PipeOperator::<TiForthTypes>::name(&self.probe)
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        page: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let spent = self.trace.times.as_ref().map(|times| &times.probe);
        TaskTimes::timed(spent, task, || self.probe.pipe(ctx, task, page))
    }

    fn has_drain(&self) -> bool {
        PipeOperator::<TiForthTypes>::has_drain(&self.probe)
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let spent = self.trace.times.as_ref().map(|times| &times.probe);
        TaskTimes::timed(spent, task, || self.probe.drain(ctx, task))
    }

    fn implicit_source(&self) -> Option<SharedSourceOp<TiForthTypes>> {
        PipeOperator::<TiForthTypes>::implicit_source(&self.probe).map(|source| {
            Arc::new(TracedSource {
                source,
                trace: self.trace.clone(),
            }) as SharedSourceOp<TiForthTypes>
        })
    }
}

struct TracedSource {
    source: SharedSourceOp<TiForthTypes>,
    trace: GroupTrace,
}

impl SourceOperator<TiForthTypes> for TracedSource {
    fn name(&self) -> &str {
        self.source.name()
    }

    fn source(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let spent = self.trace.times.as_ref().map(|times| &times.probe);
        TaskTimes::timed(spent, task, || self.source.source(ctx, task))
    }

    fn frontend(&self) -> Vec<TaskGroup<TiForthTypes>> {
        self.trace.groups(self.source.frontend())
    }

    fn backend(&self) -> Option<TaskGroup<TiForthTypes>> {
        self.source.backend().map(|group| self.trace.group(group))
    }
}

/// One child of the join, read natively.
struct Reader {
    id: i32,
    pages: SchemaRef,
    /// The first key's column, whose NULLs the trace counts.
    key: Option<usize>,
    native: Source,
    /// The chunks it reads into, a part of the join's memory.
    chunk_tracker: Option<Arc<tidb_memory::Tracker>>,
    max_chunk_size: usize,
    needs_close: bool,
}

impl Reader {
    /// For the join `join`, whose memory is `tracker`'s.
    fn open(
        &mut self,
        statement: &crate::StatementMemory,
        join: i32,
        tracker: &Arc<tidb_memory::Tracker>,
    ) -> Result<(), ExecError> {
        self.needs_close = true;
        if self.chunk_tracker.is_none() {
            let chunks = statement.operator_tracker(i64::from(join));
            chunks.attach_to(tracker);
            self.chunk_tracker = Some(chunks);
        }
        self.native
            .open_accounted(statement, join, &mut self.chunk_tracker)?;
        eprintln!("HASHJOIN reader_open id={}", self.id);
        Ok(())
    }

    /// The next page; of at most `required` rows, where the join's parent
    /// limits the child's reads (`PlannedJoin::limits_probe`).
    fn read(
        &mut self,
        required: Option<usize>,
        memory: &HostMemory,
        scope: &ReaderScope,
    ) -> Result<Option<Page>, ExecError> {
        let id = self.id;
        if let (Some(rows), Some(input)) = (required, &mut self.native.input) {
            let rows = isize::try_from(rows).unwrap_or(isize::MAX);
            input.chunk.set_required_rows(rows, self.max_chunk_size);
        }
        check(&scope.statement)?;
        scope.outlet.check_producer()?;
        let page = self
            .native
            .read(&self.pages, memory, &scope.statement, &scope.outlet)?;
        let Some(page) = page else {
            eprintln!("HASHJOIN reader_eof id={id}");
            return Ok(None);
        };
        let rows = page.num_rows();
        let nulls = self.key.map_or(0, |key| page.column(key).null_count());
        eprintln!("HASHJOIN reader_page id={id} rows={rows} nulls={nulls}");
        Ok(Some(page))
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if !std::mem::take(&mut self.needs_close) {
            return Ok(());
        }
        self.native.input.take();
        self.native.reader.close()?;
        eprintln!("HASHJOIN reader_close id={}", self.id);
        Ok(())
    }
}

/// One side of the join as the run's read service sees it.
struct JoinRead {
    reader: Arc<Mutex<Reader>>,
    memory: HostMemory,
    scope: Arc<ReaderScope>,
    // The rows of the pages this side charges to the join's Next
    // (`SqlHashJoin::next`); None once it charges no more.
    charge: Option<Arc<AtomicUsize>>,
    // Only the first page is charged (V2's probe side).
    charge_first_only: bool,
    // The build side: the rows it delivered, counted here.
    built_rows: Option<Arc<AtomicUsize>>,
    // The rows the join's parent asked for last, where they limit a read of
    // this side.
    required: Option<Arc<AtomicUsize>>,
}

impl NativeRead for JoinRead {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        let required = self
            .required
            .as_ref()
            .map(|rows| rows.load(Ordering::Acquire));
        let page = lock(&self.reader).read(required, &self.memory, &self.scope)?;
        if let (Some(page), Some(built)) = (&page, &self.built_rows) {
            built.fetch_add(page.num_rows(), Ordering::AcqRel);
        }
        if let (Some(page), Some(charge)) = (&page, &self.charge) {
            charge.fetch_add(page.num_rows(), Ordering::AcqRel);
            if self.charge_first_only {
                self.charge = None;
            }
        }
        Ok(page)
    }
}

/// The warnings of the probe side of a join that an empty build settles
/// (`PlannedJoin::settled_empty`), which its executors give to `held`: the
/// statement's from the moment the build is known to hold a row, and nobody's
/// before.
pub(in crate::driver::physical_builder) struct ProbeWarnings {
    held: crate::StmtContext,
    statement: crate::StmtContext,
    counted: AtomicBool,
}

impl ProbeWarnings {
    /// Of an execution of `statement`; the probe child is built with
    /// [`Self::context`].
    pub(in crate::driver::physical_builder) fn new(statement: &crate::StmtContext) -> Arc<Self> {
        Arc::new(Self {
            held: statement.with_held_warnings(),
            statement: statement.clone(),
            counted: AtomicBool::new(false),
        })
    }

    pub(in crate::driver::physical_builder) fn context(&self) -> &crate::StmtContext {
        &self.held
    }

    /// A new open, whose build is not known yet.
    fn hold(&self) {
        self.counted.store(false, Ordering::Release);
        self.held.drop_held_warnings();
    }

    /// The build holds a row.
    fn count(&self) {
        self.counted.store(true, Ordering::Release);
        self.publish();
    }

    /// Gives the statement what the probe side warned of since.
    fn publish(&self) {
        if self.counted.load(Ordering::Acquire) {
            self.statement.count_held_warnings(&self.held);
        }
    }
}

/// The probe side. Its first page is read while the build runs, as Go's
/// fetcher reads its first chunk (`fetchProbeSideChunks`), and handed on once
/// the build is done. Where the build settles the result
/// (`PlannedJoin::settled_empty`) nothing of that page counts, an error
/// included, and no other is read.
struct ProbeRead {
    read: JoinRead,
    // The first page's read has started, and its result until the probe
    // takes it.
    started: bool,
    first: Option<Result<Option<Page>, ExecError>>,
    published: Arc<AtomicBool>,
    // Of a join that an empty build settles: whether this one did, known
    // once the build is published.
    settled: Option<Arc<AtomicBool>>,
    warnings: Option<Arc<ProbeWarnings>>,
}

impl ProbeRead {
    /// Reads the first page beside the build.
    fn read_first(&mut self) {
        if std::mem::replace(&mut self.started, true) {
            return;
        }
        let read = tidb_driver_error::panic_recovery::recover_worker_panic(|| self.read.read());
        self.first = Some(match read {
            // The run's, whatever the build holds.
            Err(error) if self.settled.is_none() => {
                let scope = &self.read.scope;
                let error = check(&scope.statement).err().unwrap_or(error);
                scope.outlet.fail_producer(&scope.statement, error);
                Ok(None)
            }
            read => read,
        });
    }
}

impl NativeRead for ProbeRead {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        if !self.published.load(Ordering::Acquire) {
            return Err(ExecError::internal("HashJoin probed before publication"));
        }
        if let Some(settled) = &self.settled {
            if settled.load(Ordering::Acquire) {
                self.started = true;
                if self.first.take().is_some() {
                    check(&self.read.scope.statement)?;
                }
                let id = lock(&self.read.reader).id;
                eprintln!("HASHJOIN probe_skipped id={id} build_rows=0");
                return Ok(None);
            }
        }
        self.started = true;
        let page = match self.first.take() {
            Some(first) => first,
            None => self.read.read(),
        };
        if let Some(warnings) = &self.warnings {
            warnings.publish();
        }
        page
    }
}

/// A join side's chunks of its reader's rows (`ChildChunks`), as the native
/// join takes them. The probe side's are never from the pool (Go
/// `hash_join_base.go` `initializeForProbeBase`, `exec.NewFirstChunk`; V1
/// `JoinExec::build_table`'s `probe.new_first_chunk()`, V2
/// `HashJoinV2Executor::prepare` and `ProbeStage`'s `new_first_chunk`).
/// The build side's are from the pool: the native V1 build takes one for
/// every fetch at growing capacities (`JoinExec::build_table`, Go
/// `fetchBuildSideRows`); the native V2 build takes its `concurrency + 2`
/// recycled chunks once as its build starts (`build_worker.rs`
/// `split_build_chunks`), where Go takes one for every fetch.
pub(super) fn side_chunks(
    build: bool,
    v2: bool,
    build_tasks: usize,
    meta: &ExecutorMeta,
) -> ChildChunks {
    match (build, v2) {
        (false, _) => ChildChunks::at_open(ChildChunk::First),
        (true, false) => ChildChunks::per_read_growing(meta),
        (true, true) => ChildChunks::at_open(ChildChunk::Pooled).holding(
            meta,
            std::iter::repeat(ChunkCap::Child).take(build_tasks + 1),
        ),
    }
}

/// The conditions of the plan's outer side, compiled for this executor.
struct SideFilter {
    plan: Arc<selection_pipe::SelectionPlan>,
    /// Every row goes on, with a flag column (`JoinInput::filter`).
    flags: bool,
    pages: SchemaRef,
}

impl SideFilter {
    fn of(input: &JoinInput) -> Result<Option<Self>, String> {
        Ok(input.filter()?.map(|(plan, flags)| Self {
            plan,
            flags,
            pages: input.pages.clone(),
        }))
    }

    fn pipe(
        &self,
        memory: &HostMemory,
        tasks: usize,
        config: &ExpressionConfig,
    ) -> Result<SharedPipeOp<TiForthTypes>, ProgramError> {
        let pipe =
            selection_pipe::SelectionPipe::from_bound(self.plan.clone(), memory.clone(), tasks)
                .with_config(config.clone())?;
        Ok(Arc::new(if self.flags {
            pipe.with_flag_column(&self.pages)
        } else {
            pipe
        }))
    }
}

/// What the join's conditions read besides its rows, for this execution.
struct ConditionInputs {
    parameters: Vec<Scalar<'static>>,
    /// The outer row's cells, read at each open.
    correlated: Option<tiforth_binding::CorrelatedCells>,
    context: Arc<StatementContext>,
    stmt: crate::StmtContext,
}

/// The statement error a condition reported, which ends the run.
type SqlErrorSlot = Arc<Mutex<Option<tidb_terror::MysqlError>>>;

impl ConditionInputs {
    /// The configuration of one open. A warning goes to the statement as its
    /// row is evaluated; the first error is kept in `failed`.
    fn config(&self, failed: &SqlErrorSlot) -> Result<ExpressionConfig, ExecError> {
        let correlated = self
            .correlated
            .as_ref()
            .map_or_else(|| Ok(Vec::new()), |cells| cells.snapshot())
            .map_err(|error| diagnostic(&self.stmt.statement_memory(), error))?;
        let (stmt, failed) = (self.stmt.clone(), failed.clone());
        let report = move |_: usize, level, condition: RenderedCondition<'_>| {
            let error = mysql_condition(condition).ok_or(KernelError::TypeMismatch)?;
            match level {
                ConditionLevel::Warning => {
                    stmt.append_mysql_error(tidb_context::WarningLevel::Warning, &error);
                }
                ConditionLevel::Error => {
                    lock(&failed).get_or_insert(error);
                }
            }
            Ok(())
        };
        let config = ExpressionConfig::default()
            .bindings(self.parameters.clone(), correlated)
            .context(self.context.clone());
        Ok(reporting(config, &self.stmt, report))
    }
}

/// The executor of the HashJoin `plan`, bound as `planned`, over its built
/// children `inputs`, for an execution of `ctx`'s statement; its probe child
/// was built with the context of `warnings`, if any. An Apply opens it again
/// for each outer row (`reopen`). Records its route receipt.
#[allow(clippy::too_many_arguments)]
pub(in crate::driver::physical_builder) fn lower(
    plan: &PhysicalPlan,
    join: &PhysicalHashJoin,
    planned: &PlannedJoin,
    inputs: [Box<dyn Executor>; 2],
    warnings: Option<Arc<ProbeWarnings>>,
    meta: ExecutorMeta,
    reopen: bool,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
) -> Result<Box<dyn Executor>, DriverError> {
    let id = plan.id();
    let boundary = Arc::<Boundary>::default();
    let lists = PlannedJoin::condition_lists(join);
    let mut executor = executor(id, planned, lists, inputs, meta, reopen, ctx, &boundary)?;
    executor.warnings = warnings;
    executor.stats = state
        .executor_runtime_stats_source
        .clone()
        .filter(|_| planned.v2 && !state.untraced)
        .map(|source| JoinStats {
            source,
            plan_id: id,
            ga: is_ga_for_hash_join_v2(join),
        });
    // Go meters the join it builds: V2's region when the native join here
    // would be V2 (#refine:#49 B2 PR4).
    let region = planned
        .v2
        .then_some("*join.HashJoinV2Exec.Next")
        .or_else(|| go_executor_next_region(plan));
    let executor = RouteStats::default()
        .boundary(state, &ctx.statement_memory(), id, &boundary)
        .wrap(Box::new(executor));
    state.decisions.delegated(plan, &[]);
    Ok(state.meter_as(plan, executor, ctx.statement_memory(), region))
}

/// The join `id` over `inputs`, its conditions' values from `lists`, the
/// expression lists they were bound from; its conversions count in
/// `boundary`.
#[allow(clippy::too_many_arguments)]
fn executor(
    id: i32,
    planned: &PlannedJoin,
    lists: [&[Expression]; 2],
    mut inputs: [Box<dyn Executor>; 2],
    meta: ExecutorMeta,
    reopen: bool,
    ctx: &crate::StmtContext,
    boundary: &Arc<Boundary>,
) -> Result<SqlHashJoin, DriverError> {
    let scoped = ctx.clone().with_coprocessor_worker_scope();
    let statement = scoped.statement_memory();
    let failed = |error: String| diagnostic(&statement, error);
    for (input, child) in planned.inputs.iter().zip(&inputs) {
        if !input.reads(child.as_ref()) {
            return Err(ExecError::internal("TiForth HashJoin input schema mismatch").into());
        }
    }
    let output_rows = NonZeroUsize::new(meta.max_chunk_size()).expect("nonempty host chunks");
    let template = planned
        .template(output_rows, statement.tmp_storage_on_oom())
        .map_err(failed)?;
    let [left_filter, right_filter] = planned.inputs.each_ref().map(SideFilter::of);
    let slots = &planned.slots;
    let conditions = ConditionInputs {
        parameters: slots
            .parameters
            .values(&lists)
            .map_err(|error| diagnostic(&statement, error))?,
        correlated: slots
            .correlated
            .as_ref()
            .map(|slots| {
                slots.resolve(lists.into_iter().flatten()).ok_or_else(|| {
                    diagnostic(&statement, "a correlated column has no cell in its plan")
                })
            })
            .transpose()?,
        context: statement_context(ctx)?,
        stmt: scoped.clone(),
    };
    // A plain TableReader's requests stop with this join's run. A host that
    // wraps one keeps its own.
    for input in &mut inputs {
        let scopes = input
            .union_scan_reader()
            .and_then(|reader| reader.downcast_mut::<crate::table_reader::TableReaderExecutor>())
            .is_some_and(|reader| reader.supports_tiforth_input());
        if scopes {
            native_reader(input)
                .scope_tiforth_push_reads(&scoped, |client| Arc::new(ScopedClient(client)));
        }
    }
    let (tasks, build) = (planned.tasks, planned.build_index());
    let [left, right] = inputs;
    // Each side's chunks of its child's rows, as the native join takes them
    // (`ChildChunks`, `side_chunks`). Input edge `side`: the plan's left (0)
    // or right (1) child.
    let make_reader = |side: usize, child| {
        let input = &planned.inputs[side];
        let chunks = side_chunks(side == build, planned.v2, tasks.build_tasks.get(), &meta);
        Arc::new(Mutex::new(Reader {
            id: input.id,
            pages: input.pages.clone(),
            key: input.key,
            native: Source::new(child, chunks, boundary, side as u32, Arc::default()),
            chunk_tracker: None,
            max_chunk_size: meta.max_chunk_size(),
            needs_close: false,
        }))
    };
    let readers = [make_reader(0, left), make_reader(1, right)];
    let ids = planned.inputs.each_ref().map(|input| input.id);
    eprintln!(
        "HASHJOIN binding id={id} left={} right={} build={} {}",
        ids[0],
        ids[1],
        ids[build],
        planned.describe()
    );
    // Several tasks only (B2 PR3's convention): one-task traces are unchanged.
    let (build_tasks, probe_tasks) = (tasks.build_tasks.get(), tasks.tasks.get());
    if build_tasks > 1 || probe_tasks > 1 {
        eprintln!(
            "HASHJOIN tasks id={id} build_tasks={build_tasks} probe_tasks={probe_tasks} ordered={}",
            tasks.ordered
        );
        let probe = (probe_tasks > 1)
            .then(|| format!(" tasks={probe_tasks}"))
            .unwrap_or_default();
        let build = (build_tasks > 1)
            .then(|| format!(" build_tasks={build_tasks}"))
            .unwrap_or_default();
        sql_proof_trace!("TiForth experimental SQL HashJoin tasks id={id}{probe}{build}");
    }
    Ok(SqlHashJoin {
        readers,
        filters: [left_filter.map_err(failed)?, right_filter.map_err(failed)?],
        conditions,
        id,
        build,
        output_schema: planned.output_schema.clone(),
        template: Arc::new(template),
        statement: statement.clone(),
        tracker: None,
        reopened: reopen.then(ReopenRounds::default),
        spill: None,
        meta,
        opened: false,
        run: None,
        producer: None,
        tcp_probe: None,
        tasks,
        v2: planned.v2,
        settled_empty: planned.settled_empty,
        warnings: None,
        limits_probe: planned.limits_probe,
        required: Arc::default(),
        read_charge: Arc::default(),
        boundary: boundary.clone(),
        stats: None,
        times: None,
    })
}

struct SqlHashJoin {
    readers: [Arc<Mutex<Reader>>; 2],
    filters: [Option<SideFilter>; 2],
    conditions: ConditionInputs,
    id: i32,
    build: usize,
    // Build and probe tasks, and the probe-order release.
    tasks: TaskPlan,
    output_schema: SchemaRef,
    template: Arc<HashJoinTemplate>,
    statement: crate::StatementMemory,
    // The join's memory under its plan id, of which EXPLAIN ANALYZE shows
    // the peak, over every open.
    tracker: Option<Arc<tidb_memory::Tracker>>,
    reopened: Option<ReopenRounds>,
    spill: Option<Arc<NativeSpill>>,
    meta: ExecutorMeta,
    opened: bool,
    run: Option<StatementRound>,
    // The run's producer until the first Next, which starts it, as Go's
    // joins start their workers.
    producer: Option<BoxFuture<'static, Result<(), ExecError>>>,
    tcp_probe: Option<Arc<Probe>>,
    // The native join is V2.
    v2: bool,
    // `PlannedJoin::settled_empty` and `limits_probe`.
    settled_empty: bool,
    warnings: Option<Arc<ProbeWarnings>>,
    limits_probe: bool,
    // The rows the last Next asked for.
    required: Arc<AtomicUsize>,
    // The rows the join read and its next `Next` charges as its input
    // (`JoinRead::charge`).
    read_charge: Arc<AtomicUsize>,
    // The join's conversions in and out, which its root reports
    // (`RouteStats::boundary`).
    boundary: Arc<Boundary>,
    // What a V2 join registers at Close, and this open's times.
    stats: Option<JoinStats>,
    times: Option<Arc<JoinTimes>>,
}

impl SqlHashJoin {
    /// The probe tasks release their outputs in probe-input order.
    fn ordered_tasks(&self) -> bool {
        self.tasks.ordered && self.tasks.tasks.get() > 1
    }

    /// Starts the run, once for each open.
    fn start(&mut self) -> Result<(), ExecError> {
        let run = self
            .run
            .as_mut()
            .ok_or_else(|| ExecError::internal("TiForth HashJoin is not open"))?;
        if let Some(producer) = self.producer.take() {
            if let Some(times) = &self.times {
                times.start();
            }
            run.spawn(producer);
        }
        Ok(())
    }
}

impl Executor for SqlHashJoin {
    fn open(&mut self) -> Result<(), ExecError> {
        self.close()?;
        check(&self.statement)?;
        self.opened = true;
        if let Some(warnings) = &self.warnings {
            warnings.hold();
        }
        self.tcp_probe = Probe::new(&self.statement);
        let id = self.id;
        let tracker = self
            .tracker
            .get_or_insert_with(|| self.statement.operator_tracker(i64::from(id)))
            .clone();
        let memory = tidb_tiforth_statement::bind_page_on(&self.statement, tracker.clone())
            .map_err(|error| diagnostic(&self.statement, error))?;
        let build = self.build;
        let probe = 1 - build;
        let output_rows =
            NonZeroUsize::new(self.meta.max_chunk_size()).expect("nonempty host chunks");
        // Use the statement's configured temporary storage. The native join's
        // restore target leaves half the query quota for other working memory.
        let spill = self
            .statement
            .tmp_storage_on_oom()
            .then(|| NativeSpill::new(&self.statement, i64::from(self.id)))
            .map(Arc::new);
        // Host parity's `TIFORTH_HASHJOIN_FAIL_BUILD`, a test switch as the
        // spill's below (#216).
        #[cfg(any(test, feature = "tiforth-count-test"))]
        let fail_build = (std::env::var("TIFORTH_HASHJOIN_FAIL_BUILD").as_deref() == Ok("on"))
            .then(|| self.statement.clone());
        let build_tasks = self.tasks.build_tasks;
        let probe_tasks = self.tasks.tasks;
        let ordered = self.ordered_tasks();
        self.times = self.stats.as_ref().map(|stats| stats.times(&self.tasks));
        let times = self.times.clone();
        let ends = times.clone();
        let trace = move |stage| GroupTrace {
            id,
            stage,
            times: times.clone(),
            #[cfg(any(test, feature = "tiforth-count-test"))]
            fail_build: fail_build.clone(),
        };
        let options = RunOptions {
            on_demand: false,
            quiet: super::untraced(),
            report_help: true,
            step_events: true,
            // Several probe tasks each flush a page per probe input;
            // the native join hands its parent chunks it filled (V1
            // coalesces its workers' outputs into the parent's chunk,
            // V2's workers send full chunks), so the writer fills the
            // parent's chunk across the pages. One task keeps its pages.
            fill: if probe_tasks.get() > 1 {
                self.meta.max_chunk_size()
            } else {
                0
            },
        };
        let (run, host) = if let Some(reopened) = &mut self.reopened {
            reopened.begin_scoped(&self.statement, id, options)?
        } else {
            let run = StatementRound::open(&self.statement, id, options);
            let host = run.host("tidb-tiforth-hashjoin-reader", 2);
            (run, host)
        };
        self.run = Some(run);
        self.spill.clone_from(&spill);
        // Both children open before either is read, as Go's joins open
        // theirs, and after the round renewed the readers' scope.
        for reader in &self.readers {
            lock(reader).open(&self.statement, id, &tracker)?;
        }
        let failed = SqlErrorSlot::default();
        let config = self.conditions.config(&failed)?;
        let filter = |side: usize, tasks: NonZeroUsize| {
            self.filters[side]
                .iter()
                .map(|filter| filter.pipe(&memory, tasks.get(), &config))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| diagnostic(&self.statement, error))
        };
        let build_filter = filter(build, build_tasks)?;
        let probe_filter = filter(probe, probe_tasks)?;
        let published = Arc::new(AtomicBool::new(false));
        // `Source::read` counts no read toward any Next, but the native join
        // charges its children's rows to its own Next: V1 every build and
        // probe chunk (`join.rs` fetchers on the session thread), V2 every
        // build chunk (the build coordinator inherits the first Next's
        // context) and the probe's first chunk only (read in the first Next;
        // the probe fetcher's later reads inherit none). Each read adds its
        // page's rows here and the join's next `Next` charges them.
        self.read_charge = Arc::default();
        let built_rows = Arc::new(AtomicUsize::new(0));
        let read = |side: usize| JoinRead {
            reader: self.readers[side].clone(),
            memory: memory.clone(),
            scope: host.reader_scope().clone(),
            charge: Some(self.read_charge.clone()),
            charge_first_only: self.v2 && side == probe,
            built_rows: (side == build).then(|| built_rows.clone()),
            required: (self.limits_probe && side == probe).then(|| self.required.clone()),
        };
        let build_source =
            host.input::<TiForthTypes>("tidb-hashjoin-reader", Arc::new(Mutex::new(read(build))));
        let settled = Arc::new(AtomicBool::new(false));
        let probe_read = Arc::new(Mutex::new(ProbeRead {
            read: read(probe),
            started: false,
            first: None,
            published: published.clone(),
            settled: self.settled_empty.then(|| settled.clone()),
            warnings: self.warnings.clone(),
        }));
        let probe_source = host.input::<TiForthTypes>("tidb-hashjoin-reader", probe_read.clone());
        if ordered {
            // V1's probe order, as PR3's ordered projection: each probe page
            // carries its read number, and the outlet releases the probe
            // tasks' outputs in that order. The restore stage after probing
            // (a spill) holds no number: its rows go to the outlet's
            // unsequenced tail, after every probe input ended.
            host.release_in_order(probe_tasks.get());
            probe_source.in_order();
        }
        let accepted = self.tcp_probe.clone().map(|tcp_probe| {
            Arc::new(move |rows| tcp_probe.accepted(rows)) as Arc<dyn Fn(usize) + Send + Sync>
        });
        let result = host.outlet::<TiForthTypes>(probe_tasks.get(), &memory, accepted);
        let statement = host.statement().clone();
        let template = self.template.clone();
        let (settled_empty, warnings) = (self.settled_empty, self.warnings.clone());
        let producer = async move {
            let produced = async {
                let spilling = spill.map(|service| {
                    let limit = statement.session_tracker().get_bytes_limit();
                    let target = usize::try_from(limit)
                        .ok()
                        .filter(|&n| n > 0)
                        .map_or(usize::MAX, |n| (n / 2).max(1));
                    let tracker = statement.session_tracker().clone();
                    // Test switches, only in this crate's tests and
                    // `tiforth-count-test` builds (#216): a forced spill, and
                    // the build's eviction target in bytes instead of half
                    // the quota. The request rule is unchanged.
                    #[cfg(any(test, feature = "tiforth-count-test"))]
                    let force =
                        std::env::var("TIFORTH_HASHJOIN_FORCE_SPILL").as_deref() == Ok("on");
                    #[cfg(not(any(test, feature = "tiforth-count-test")))]
                    let force = false;
                    #[cfg(any(test, feature = "tiforth-count-test"))]
                    let target = spill_target(std::env::var("TIFORTH_HASHJOIN_SPILL_TARGET"))
                        .unwrap_or(target);
                    let statement = statement.clone();
                    HashJoinSpill {
                        service,
                        target_build_bytes: NonZeroUsize::new(target).unwrap(),
                        max_page_rows: output_rows,
                        max_restore_rounds: 4,
                        requested: Arc::new(move || {
                            force || (limit > 0 && tracker.bytes_consumed() > limit / 2)
                        }),
                        check_cancel: Arc::new(move || {
                            check(&statement).map_err(|error| {
                                arrow_schema::ArrowError::ComputeError(format!("{error:?}"))
                            })
                        }),
                    }
                });
                host.read_ahead(move || lock(&probe_read).read_first())?;
                let join = Arc::new(template.instance(memory, config, spilling)?);
                let context = context::<TiForthTypes>();
                let pipeline = Pipeline::new(
                    "join-build",
                    vec![PipelineChannel::new(build_source, build_filter)],
                    Arc::new(TracedBuild {
                        join: join.clone(),
                        trace: trace(Stage::Build),
                    }),
                );
                host.run(&pipeline, build_tasks.get(), &context).await?;
                // The build is done: its rows are all counted. A build of
                // rows that can match none is empty to an inner or a semi
                // join, as to Go's, which count the rows of the hash table.
                let empty = settled_empty
                    && (built_rows.load(Ordering::Acquire) == 0 || join.can_skip_local_probe()?);
                settled.store(empty, Ordering::Release);
                if let (false, Some(warnings)) = (empty, &warnings) {
                    warnings.count();
                }
                let probe = join.probe()?;
                drop(pipeline);
                drop(join);
                // The probe side goes on past its first page only after the
                // actual publish continuation succeeds.
                published.store(true, Ordering::Release);
                if let Some(times) = &ends {
                    times.built();
                }
                eprintln!("HASHJOIN published id={id}");
                let mut pipes = probe_filter;
                pipes.push(Arc::new(TracedProbe {
                    probe,
                    trace: trace(Stage::Probe),
                }));
                let pipeline = Pipeline::new(
                    "join-probe",
                    vec![PipelineChannel::new(probe_source, pipes)],
                    result,
                );
                // The restore stage after probing runs at this DOP too.
                host.run(&pipeline, probe_tasks.get(), &context).await?;
                if let Some(times) = &ends {
                    times.probed();
                }
                Ok::<(), ArrowError>(())
            }
            .await;
            host.join().await;
            produced.map_err(|error| {
                lock(&failed)
                    .take()
                    .map(ExecError::Mysql)
                    .unwrap_or_else(|| run_error(host.statement(), error))
            })
        };
        self.producer = Some(producer.boxed());
        Ok(())
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        self.required.store(req.required_rows(), Ordering::Release);
        self.start()?;
        if let Some(tcp_probe) = &self.tcp_probe {
            tcp_probe.before_first_fetch()?;
        }
        req.grow_and_reset(self.meta.max_chunk_size());
        let run = self.run.as_mut().expect("a started run");
        let result = run.write_next(
            PageOutput::original(&self.output_schema),
            self.meta.ret_field_types(),
            req,
            &self.boundary,
        );
        // The join's own reads since the last Next are this Next's input, as
        // Window's (`SqlPush::next`); HashJoin's units count rows, not cells.
        let read = self.read_charge.swap(0, Ordering::AcqRel);
        if let Some(acc) = (read > 0)
            .then(tidb_executor_internal_exec::ruv2::current_next_io_acc)
            .flatten()
        {
            acc.add_input(read, 0);
        }
        if let Err(error) = &result {
            run.stop(Some(error.clone()));
        }
        result
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if !std::mem::take(&mut self.opened) {
            return Ok(());
        }
        // A producer no Next started holds the run's host.
        self.producer = None;
        let run = self.run.take();
        if let Some(rows) = run.as_ref().and_then(StatementRound::ordered_tail_rows) {
            // The rows the restore after probing delivered after every
            // probe input, out of V1's probe order.
            eprintln!("HASHJOIN ordered_tail id={} rows={rows}", self.id);
            sql_proof_trace!(
                "TiForth experimental SQL HashJoin ordered_tail id={} rows={rows}",
                self.id
            );
        }
        drop(run);
        if let (Some(stats), Some(times)) = (&self.stats, self.times.take()) {
            stats.register(&times);
        }
        let joined = self.reopened.as_ref().map_or(Ok(()), ReopenRounds::wait);
        let close = |reader: &Arc<Mutex<Reader>>| {
            tidb_driver_error::panic_recovery::recover_executor_panic(|| lock(reader).close())
        };
        let left = close(&self.readers[0]);
        let right = close(&self.readers[1]);
        if let Some(warnings) = &self.warnings {
            warnings.publish();
        }
        if let Some(service) = self.spill.take() {
            service.drain();
            let (writes, reads, peak, live) = service.stats();
            eprintln!(
                "HASHJOIN spill id={} writes={writes} reads={reads} peak={peak} live={live}",
                self.id
            );
        }
        let account = self.statement.tiforth_account();
        account.with_tracker(|tracker| {
            eprintln!(
                "HASHJOIN close id={} statement_bytes={} released={} session_bytes={}",
                self.id,
                tracker.bytes_consumed(),
                tracker.bytes_released(),
                self.statement.session_tracker().bytes_consumed(),
            );
        });
        if let Some(tcp_probe) = self.tcp_probe.take() {
            tcp_probe.closed();
        }
        joined.and(left).and(right)
    }

    fn schema(&self) -> &Schema {
        self.meta.schema()
    }

    fn ret_field_types(&self) -> &[FieldType] {
        self.meta.ret_field_types()
    }

    fn init_cap(&self) -> usize {
        self.meta.init_cap()
    }

    fn max_chunk_size(&self) -> usize {
        self.meta.max_chunk_size()
    }

    fn new_chunk(&self) -> Chunk {
        self.meta.new_chunk()
    }
}

impl Drop for SqlHashJoin {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// `TIFORTH_HASHJOIN_SPILL_TARGET`: a positive byte count overrides the
/// build's eviction target (a test switch, for a partial spill without a
/// quota). Unset, it has no effect; any other value has none either, and
/// says so in one trace line.
#[cfg(any(test, feature = "tiforth-count-test"))]
fn spill_target(value: Result<String, std::env::VarError>) -> Option<usize> {
    let value = match value {
        Err(std::env::VarError::NotPresent) => return None,
        Err(std::env::VarError::NotUnicode(value)) => format!("{value:?}"),
        Ok(value) => match value.parse::<usize>() {
            Ok(bytes) if bytes > 0 => return Some(bytes),
            _ => value,
        },
    };
    eprintln!("HASHJOIN spill_target ignored value={value:?}: not a positive byte count");
    None
}

#[cfg(test)]
mod tests {
    use super::super::tests::{native_projection, CopSnapshot, ScriptedCop};
    use super::*;
    use tidb_store_driver_txn::cluster_storage::{ClusterTableStorage, MutationBuffer};

    /// A child of `rows` rows `(n, n)`, which notes what each Next asks for.
    struct Numbers {
        meta: ExecutorMeta,
        rows: i64,
        at: i64,
        asked: Arc<Mutex<Vec<usize>>>,
    }

    impl Executor for Numbers {
        fn open(&mut self) -> Result<(), ExecError> {
            self.at = 0;
            Ok(())
        }

        fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
            lock(&self.asked).push(req.required_rows());
            req.reset();
            while self.at < self.rows && req.num_rows() < req.required_rows() {
                req.append_int64(0, self.at);
                req.append_int64(1, self.at);
                self.at += 1;
            }
            Ok(())
        }

        fn close(&mut self) -> Result<(), ExecError> {
            Ok(())
        }

        fn schema(&self) -> &Schema {
            self.meta.schema()
        }

        fn ret_field_types(&self) -> &[FieldType] {
            self.meta.ret_field_types()
        }

        fn init_cap(&self) -> usize {
            self.meta.init_cap()
        }

        fn max_chunk_size(&self) -> usize {
            self.meta.max_chunk_size()
        }

        fn new_chunk(&self) -> Chunk {
            self.meta.new_chunk()
        }
    }

    /// The probe side reads what the join's parent asked for where Go's
    /// fetcher does (`PlannedJoin::limits_probe`), and whole chunks elsewhere
    /// and on the build side.
    #[test]
    fn a_limited_probe_reads_what_the_parent_asked_for() {
        let cop = ScriptedCop(Arc::new(Mutex::new(std::sync::mpsc::channel().1)));
        let store =
            ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
                .with_client(Arc::new(cop));
        let ctx = crate::StmtContext::for_query_with_memory(crate::StatementMemory::default())
            .with_txn_store(Box::new(store));
        for limited in [true, false] {
            let (_, _, _, meta) = native_projection(&ctx, false);
            let asked = [0, 1].map(|_| Arc::<Mutex<Vec<usize>>>::default());
            let [left, right] = [(4, 0), (64, 1)].map(|(rows, side)| {
                Box::new(Numbers {
                    meta: meta.clone(),
                    rows,
                    at: 0,
                    asked: asked[side].clone(),
                }) as Box<dyn Executor>
            });
            let mut planned = PlannedJoin::inner_for_test(
                [(1, left.as_ref()), (2, right.as_ref())],
                1,
                [InputColumn::left(0), InputColumn::right(0)],
            );
            planned.limits_probe = limited;
            let lists: [&[Expression]; 2] = [&[]; 2];
            let max = meta.max_chunk_size();
            let boundary = Arc::default();
            let inputs = [left, right];
            let mut join =
                executor(3, &planned, lists, inputs, meta, false, &ctx, &boundary).unwrap();
            join.open().unwrap();
            let mut req = join.new_chunk();
            req.set_required_rows(3, max);
            join.next(&mut req).unwrap();
            assert_eq!(req.num_rows(), 3, "limited={limited}");
            join.close().unwrap();
            let [build, probe] = asked.map(|asked| std::mem::take(&mut *lock(&asked)));
            assert!(build.iter().all(|&rows| rows == max), "{build:?}");
            let expected = if limited { 3 } else { max };
            assert!(!probe.is_empty());
            assert!(
                probe.iter().all(|&rows| rows == expected),
                "limited={limited}: {probe:?}"
            );
        }
    }

    // `TIFORTH_HASHJOIN_SPILL_TARGET` takes effect only as a positive byte
    // count; unset, zero or garbage leave the quota's target.
    #[test]
    fn the_spill_target_switch_takes_only_a_positive_byte_count() {
        use std::env::VarError;
        assert_eq!(spill_target(Ok("4096".into())), Some(4096));
        assert_eq!(spill_target(Ok("1".into())), Some(1));
        assert_eq!(spill_target(Err(VarError::NotPresent)), None);
        for garbage in ["0", "-1", "", "4k", " 4096", "4096.0", "on"] {
            assert_eq!(spill_target(Ok(garbage.into())), None, "{garbage:?}");
        }
        assert_eq!(
            spill_target(Err(VarError::NotUnicode(std::ffi::OsString::from("x")))),
            None
        );
    }
}

#[cfg(test)]
#[path = "tiforth_sql_hashjoin_stale_read_tests.rs"]
mod stale_read_tests;
