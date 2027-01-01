//! The stages of a segment (`tiforth_segments`), each a HashAgg, a
//! StreamAgg, a Sort, a TopN or a Window: binds each for its plan and runs the
//! segment they are in.

use super::tiforth_sql_projection::{
    inner::ReopenRounds,
    members::{
        AggregateResult, InputMembers, JoinPages, MemberFailure, MemberPipes, MiddleMembers,
        OpenInput, OpenMembers, OpenMiddle, OpenResult, ResultMembers,
    },
    second_row_error,
    serial::SerialRun,
    tiforth_sql_push::{
        hashjoin::{JoinBelow, LoweredStart, OpenJoin},
        host_run::{FirstPages, NativeRead, RunHost, RunOptions, RunTasks, StatementRound},
    },
    FragmentMember, MemberOutput,
};
use super::tiforth_sql_projection::{
    ChildChunk, ChildChunks, ChunkCap, ChunkCharge, HeldError, InputMeter,
};
use super::tiforth_tasks::SpillKind;
use super::*;
use crate::ExecError;
use arrow_array::RecordBatch;
use arrow_schema::{ArrowError, SchemaRef};
use broken_pipeline::SharedPipeOp;
use product::Proof;
use std::num::NonZeroUsize;
use std::sync::Mutex;
use tidb_executor_internal_exec::ruv2;
use tidb_tiforth_statement::{bind_page_reopened, ChargeFloor, ReopenReserve};
use tiforth_memory::HostMemory;
use tiforth_operator::{limit::Limit, ordering::OrderingError, TiForthTypes};

#[path = "tiforth_input.rs"]
mod input;
#[path = "tiforth_hash_agg_run.rs"]
mod product;
#[path = "tiforth_sorted_side.rs"]
pub(super) mod sorted_side;
#[path = "tiforth_spill.rs"]
pub(in crate::driver) mod spill_io;
#[path = "tiforth_hash_agg_binding.rs"]
mod typed;
pub(super) use product::native_error;
#[cfg(test)]
pub(crate) use product::pause_next_spill_seal;
pub(super) use typed::StageDecimals;
pub(super) use typed::StageKind;

/// Execution settings shared by the declared and nullable aggregate binds.
#[derive(Clone, Copy)]
struct AggregateSettings {
    division_increment: u8,
    time_zone: tiforth_functions::cast::CivilTimeZone,
}

impl AggregateSettings {
    fn for_groups(ctx: &crate::StmtContext, groups: &[Expression]) -> Result<Self, DriverError> {
        // Only TIMESTAMP group keys need civil-to-UTC conversion. Keep the
        // session rules if a key's type will be known only after resolution.
        let needs_zone = groups.iter().any(|group| {
            group
                .static_type()
                .is_none_or(|field| field.code() == FieldTypeCode::Timestamp)
        });
        let time_zone = if needs_zone {
            tidb_expr::tiforth_binding::execution_zone(ctx.session_zone()).map_err(|name| {
                // SET normally rejects an invalid offset before planning.
                DriverError::Mysql(tidb_terror::MysqlError::from_terror(
                    &tidb_variable::variable_errors::ERR_UNKNOWN_TIME_ZONE
                        .gen_with_stack(format!("Unknown or incorrect time zone: '{name}'")),
                ))
            })?
        } else {
            tiforth_functions::cast::CivilTimeZone::UTC
        };
        Ok(Self {
            division_increment: u8::try_from(ctx.div_precision_increment()).unwrap_or(u8::MAX),
            time_zone,
        })
    }
}

/// What a segment its plan keeps holds of a stage
/// (#refine:#189): its binding over its input, and the tasks and spill of the
/// native executor it replaces. It holds no statement.
pub(super) struct PlannedStage {
    /// `None` with a GROUP_CONCAT, whose binding holds the statement it
    /// reports a cut result to, and with a Window whose constants an execution
    /// supplies: the cut decided the segment, and each execution's lowering
    /// binds the stage for its own statement.
    binding: Option<typed::TypedAggregate>,
    /// Those of the native executor (`stale_tasks`).
    tasks: tiforth_tasks::TaskPlan,
    kind: StageKind,
    /// What the member of its segment whose rows it reads hands it
    /// (#refine:#189 C1b); `None` over its segment's native input.
    member: Option<MemberOutput>,
    /// What a Sort, a TopN or a Window hands the member above it.
    above: Option<MemberOutput>,
}

impl PlannedStage {
    /// Whether this execution's native executor of `plan` runs other tasks or
    /// another spill action than the aggregate was bound for.
    pub(super) fn stale_tasks(
        &self,
        plan: &PhysicalPlan,
        ctx: &crate::StmtContext,
    ) -> Result<bool, DriverError> {
        // Every other one runs on the tasks of the members below it, or on
        // the lanes of the Shuffle it is in, which tell.
        Ok(self.kind == StageKind::HashAgg
            && aggregate_tasks(typed::Planned::of(plan)?, ctx) != self.tasks)
    }

    /// Whether it hands up rows while it reads.
    pub(super) fn is_stream(&self) -> bool {
        self.kind.is_stream()
    }

    /// Whether it is a Sort or a TopN.
    pub(super) fn is_order(&self) -> bool {
        self.kind.is_order()
    }

    /// The tasks that consume its input, and run the members below it in
    /// its segment.
    pub(super) fn input_tasks(&self) -> NonZeroUsize {
        self.tasks.tasks
    }

    /// The tasks that merge it, and run the members above it in its segment.
    pub(super) fn result_tasks(&self) -> NonZeroUsize {
        self.tasks.merge_tasks
    }

    /// It, a StreamAgg or a Window, on `lanes` tasks: each reads every row of
    /// its groups or partitions, in order.
    pub(super) fn on_lanes(mut self, lanes: NonZeroUsize) -> Self {
        (self.tasks.tasks, self.tasks.merge_tasks) = (lanes, lanes);
        self
    }

    /// The output it hands a member above it in its segment, whose native
    /// executor's meta is `meta`: what a member over the native executor
    /// reads. `None` where TiForth cannot declare it, or lays a result out
    /// in another way.
    pub(super) fn output(&self, meta: &ExecutorMeta) -> Option<MemberOutput> {
        if !self.kind.is_aggregate() {
            // Its pages reach that member under the names of its schema, not
            // of the columns a Projection below it computed.
            return self.above.clone()?.named(meta.schema());
        }
        let output = MemberOutput::of_input(meta)?;
        match &self.binding {
            Some(typed) if !output.reads(typed.bound.output_schema()) => None,
            _ => Some(output),
        }
    }
}

impl std::fmt::Debug for PlannedStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlannedStage")
            .field("bound", &self.binding.is_some())
            .field("tasks", &self.tasks)
            .field("kind", &self.kind)
            .field("member", &self.member)
            .finish()
    }
}

/// The tasks and spill a TiForth aggregate takes from the native executor of
/// `agg` (`tiforth_tasks`).
fn aggregate_tasks(agg: typed::Planned<'_>, ctx: &crate::StmtContext) -> tiforth_tasks::TaskPlan {
    if agg.kind != StageKind::HashAgg {
        return tiforth_tasks::tiforth_tasks(tiforth_tasks::NativeWorkers::Serial);
    }
    let native = native_hash_agg(agg.calls, ctx);
    let plan = tiforth_tasks::tiforth_tasks(tiforth_tasks::NativeWorkers::HashAgg {
        workers: native.workers,
        spill: native.spill(ctx),
    });
    if agg.groups.is_empty() {
        plan.ungrouped()
    } else {
        plan
    }
}

/// The HashAgg or StreamAgg `agg_plan` bound for a segment its plan keeps,
/// over any child (#refine:#189, #155). `member`: the child is a member of its
/// segment and hands it this. `None` where it stays native, for the cause a
/// check noted.
pub(super) fn plan_aggregate(
    agg_plan: &PhysicalPlan,
    input: &ExecutorMeta,
    ctx: &crate::StmtContext,
    member: Option<MemberOutput>,
) -> Result<Option<PlannedStage>, DriverError> {
    let planned = bind_plan(agg_plan, input, ctx, member)?;
    let reports = typed::Planned::of(agg_plan)?
        .calls
        .iter()
        .any(|descriptor| descriptor.base.name == "group_concat");
    Ok(planned.map(|planned| PlannedStage {
        binding: planned.binding.filter(|_| !reports),
        ..planned
    }))
}

// How many aggregates this thread bound.
#[cfg(test)]
thread_local!(pub(super) static BOUND: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

/// [`plan_aggregate`]'s binding, with GROUP_CONCAT's too.
fn bind_plan(
    agg_plan: &PhysicalPlan,
    input: &ExecutorMeta,
    ctx: &crate::StmtContext,
    member: Option<MemberOutput>,
) -> Result<Option<PlannedStage>, DriverError> {
    let agg = typed::Planned::of(agg_plan)?;
    // Where the native aggregate registers no spill action, and without
    // grouping keys (`TaskPlan::ungrouped`), the route runs resident and the
    // hard limit applies as natively (CANCEL 8175, LOG runs on).
    let settings = AggregateSettings::for_groups(ctx, agg.groups)?;
    let tasks = aggregate_tasks(agg, ctx);
    #[cfg(test)]
    BOUND.set(BOUND.get() + 1);
    let binding = typed::bind(
        agg,
        &plan_schema(agg_plan)?,
        input,
        member.as_ref(),
        ctx,
        settings,
        product::hash_agg_shape(tasks),
    )?;
    Ok(binding.map(|binding| PlannedStage {
        binding: Some(binding),
        tasks,
        kind: agg.kind,
        member,
        above: None,
    }))
}

/// The Sort or TopN that `bind` binds over pages of a schema, as a stage over
/// `input`, whose columns have the types `native`. It hands up the columns
/// `output` of it, `above`. `None` where TiForth cannot lay the input out or
/// order it.
pub(super) fn plan_sort(
    bind: impl FnOnce(SchemaRef) -> Result<tiforth_sort::StageSort, OrderingError>,
    input: &MemberOutput,
    above: &MemberOutput,
    output: &[usize],
    native: &[FieldType],
) -> Option<PlannedStage> {
    let schema = input.page_schema()?;
    let bound = bind(schema.clone()).ok()?;
    let (tasks, merge_tasks) = bound.tasks();
    let nullable = output
        .iter()
        .map(|&column| tidb_expr::tiforth_binding::nullable(&native[column]));
    let declared =
        super::tiforth_sql_projection::with_plan_nullability(bound.output_schema(), nullable);
    Some(PlannedStage {
        kind: bound.kind(),
        binding: Some(typed::TypedAggregate {
            bound: product::BoundStage::Sort(bound),
            one_task: None,
            schema,
            native: native.into(),
            declared_output: Arc::new(declared),
            decimals: StageDecimals::Passed(above.computed().into()),
            values: None,
        }),
        tasks: tiforth_tasks::TaskPlan {
            tasks,
            merge_tasks,
            ..tiforth_tasks::tiforth_tasks(tiforth_tasks::NativeWorkers::Serial)
        },
        member: None,
        above: Some(above.clone()),
    })
}

/// The Window `plan` as a stage over `input`, the rows of the types `native`
/// that the member below it, or its native child, whose schema is
/// `child`, hands it. `None` where it is a segment of its own or, noted why,
/// stays native.
pub(super) fn plan_window(
    plan: &PhysicalPlan,
    child: &Schema,
    native: &[FieldType],
    input: MemberOutput,
    ctx: &crate::StmtContext,
) -> Result<Option<PlannedStage>, DriverError> {
    let resolved = tiforth_window::resolved(plan, child)?;
    let (passed, output) = tiforth_window::handed_up(plan)?;
    if !tiforth_window::hands_up_all(&passed, native.len()) {
        return Ok(None);
    }
    let handed = tiforth_window::HandedUp::Rows;
    let Some(bound) = tiforth_window::bind(&resolved, &output, &input, native, handed, ctx) else {
        return Ok(None);
    };
    let types = native.iter().chain(output.iter().map(|(_, ty)| ty));
    let declared = super::tiforth_sql_projection::with_plan_nullability(
        bound.stage.output_schema(),
        types.map(tidb_expr::tiforth_binding::nullable),
    );
    let binding = typed::TypedAggregate {
        schema: bound.stage.schema().clone(),
        bound: product::BoundStage::Window(bound.stage),
        one_task: None,
        native: native.into(),
        declared_output: Arc::new(declared),
        decimals: StageDecimals::Each(bound.cells),
        values: None,
    };
    Ok(Some(PlannedStage {
        binding: Some(binding),
        tasks: tiforth_tasks::tiforth_tasks(tiforth_tasks::NativeWorkers::Serial),
        kind: StageKind::Window,
        member: Some(input),
        above: Some(bound.above),
    }))
}

/// A stage of a segment and the members directly above it.
pub(super) struct SegmentStage<'a> {
    pub(super) plan: &'a PhysicalPlan,
    pub(super) planned: &'a PlannedStage,
    /// Up to the next aggregate or the segment's root, the top one first.
    pub(super) above: Vec<FragmentMember<'a>>,
}

impl SegmentStage<'_> {
    /// Its binding for an execution of `ctx`'s statement.
    fn bind(&self, ctx: &crate::StmtContext) -> Result<typed::TypedAggregate, DriverError> {
        let mut binding = match &self.planned.binding {
            Some(binding) => binding.clone(),
            None => {
                let input_plan = only_child(self.plan)?;
                let input = meta(
                    ctx,
                    input_plan,
                    super::tiforth_segments::executor_schema(input_plan)?,
                );
                bind_plan(
                    self.plan,
                    &input,
                    ctx,
                    self.planned.member.clone(),
                )?
                .and_then(|planned| planned.binding)
                .ok_or_else(|| {
                    DriverError::from(ExecError::internal(
                        "a TiForth aggregate with a GROUP_CONCAT no longer binds for this execution",
                    ))
                })?
            }
        };
        // A result page holds a host chunk's rows, as the native final
        // workers fill theirs. Each page crosses from a task to the reading
        // thread, so small pages cost a handover every few groups.
        if let Some(rows) = NonZeroUsize::new(ctx.executor_chunk_sizes().1) {
            binding.bound = binding.bound.of_execution(self.plan, rows, ctx)?;
            let one = binding.one_task.take();
            binding.one_task = one
                .map(|one| one.of_execution(self.plan, rows, ctx))
                .transpose()?;
        }
        Ok(binding)
    }

    /// [`Self::bind`] for a run that chooses its tasks by its first pages.
    fn bind_both(&self, ctx: &crate::StmtContext) -> Result<typed::TypedAggregate, DriverError> {
        let mut binding = self.bind(ctx)?;
        if let product::BoundStage::Sort(bound) = &binding.bound {
            let rows = NonZeroUsize::new(ctx.executor_chunk_sizes().1);
            let one = bound.on_one_task(rows.unwrap_or(NonZeroUsize::MIN));
            let one = one.map_err(|error| ExecError::internal(error.to_string()))?;
            binding.one_task = one.map(product::BoundStage::Sort);
        }
        Ok(binding)
    }
}

/// What the lowest stage's segment reads: its built native input, or the join
/// or UnionAll it starts with.
pub(super) enum SegmentInput<'a> {
    Native(Box<dyn Executor>),
    Join(LoweredStart<'a>),
}

/// The executor of a segment with the stages `aggregates`, the lowest first,
/// over `input`, for an execution of `ctx`'s statement. `owner` is its root:
/// the top stage, or the top member above it. `members`: those below the
/// lowest stage and above `input`, the top one first. `chain_cut`: why the
/// segment chained no further, for its receipt. `reopen`: it is an Apply's
/// inner side; over a native input, `ctx` is scoped to its round.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower(
    owner: &PhysicalPlan,
    aggregates: &[SegmentStage<'_>],
    members: &[FragmentMember<'_>],
    chain_cut: Option<&'static str>,
    input: SegmentInput<'_>,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    reopen: bool,
) -> Result<Box<dyn Executor>, DriverError> {
    let statement = ctx.statement_memory();
    let boundary = Arc::<tiforth_route_stats::Boundary>::default();
    let mut route = tiforth_route_stats::RouteStats::default();
    let (child, join_plans, join, join_statement) = match input {
        SegmentInput::Native(child) => (child, Vec::new(), None, None),
        SegmentInput::Join(join) => {
            // The run's scope is that of the join's readers.
            let scoped = ctx.clone().with_coprocessor_worker_scope();
            let plans = join.plans();
            let (join, with_join) = JoinBelow::lower(join, &scoped, state, &boundary, route)?;
            route = with_join;
            let reader = join.member().reader();
            let statement = scoped.statement_memory();
            (reader, plans, Some(Box::new(join)), Some(statement))
        }
    };
    let chooses_tasks = join.is_none()
        && !aggregates
            .iter()
            .all(|stage| stage.planned.tasks.is_serial());
    let mut stages: Vec<Stage> = Vec::with_capacity(aggregates.len());
    // The result of the aggregate below, and the members above it.
    let mut result: Option<(AggregateResult, &SegmentStage<'_>)> = None;
    for aggregate in aggregates {
        let SegmentStage { plan, planned, .. } = aggregate;
        let agg = typed::Planned::of(plan)?;
        let workers = native_workers(agg, ctx);
        let binding = match chooses_tasks {
            true => aggregate.bind_both(ctx)?,
            false => aggregate.bind(ctx)?,
        };
        // A parallel native HashAgg builds a partial and a final function, and
        // each worker of a Shuffle its own.
        let builds = match workers {
            Some(_) => 2,
            None => planned.input_tasks().get(),
        };
        typed::report_percentages(agg, builds, ctx)?;
        let values = binding.read_values(agg, ctx)?;
        // The replaced executor's, now that the route is built.
        let agg_meta = meta(ctx, plan, super::tiforth_segments::executor_schema(plan)?);
        let default_val = agg
            .kind
            .is_aggregate()
            .then(|| super::default_val(&agg_meta, agg.groups.is_empty(), agg.calls))
            .flatten();
        let below = match result.take() {
            Some((result, below)) => {
                let (members, with_members) = MiddleMembers::lower(
                    &below.above,
                    result,
                    below.planned.result_tasks(),
                    &binding.schema,
                    held_chunks(agg.kind, workers),
                    ctx,
                    state,
                    &boundary,
                    route,
                )?;
                route = with_members;
                Some(members)
            }
            None => None,
        };
        let decimals = binding.decimals.clone();
        let own = AggregateResult::new(plan, owner, agg_meta, decimals, ctx, state);
        result = Some((own, aggregate));
        // The native HashAgg's worker stats, when it would run parallel (#17).
        route = route.hash_agg_workers(state, plan.id(), workers);
        stages.push(Stage {
            id: plan.id(),
            kind: agg.kind,
            binding,
            values,
            spill: planned.tasks.spill,
            tasks: planned.input_tasks(),
            merge_tasks: planned.result_tasks(),
            below,
            memory: None,
            chunk_tracker: None,
            chunk_floor: None,
            sort_tracker: None,
            _default_val: default_val,
        });
    }
    let (Some(lowest), Some((own, top))) = (aggregates.first(), result) else {
        return Err(ExecError::internal("a TiForth aggregate segment has no aggregate").into());
    };
    let (result, owner_meta) = if top.above.is_empty() {
        (None, own.into_meta())
    } else {
        let tasks = top.planned.result_tasks();
        let (members, with_members) =
            ResultMembers::lower(&top.above, own, tasks, ctx, state, &boundary, route)?;
        route = with_members;
        let meta = members.meta().clone();
        (Some(members), meta)
    };
    let agg = typed::Planned::of(lowest.plan)?;
    let workers = native_workers(agg, ctx);
    let input = if !members.is_empty() {
        let tasks = lowest.planned.input_tasks();
        let (members, with_members) = match &join {
            Some(join) => {
                InputMembers::over_join(members, join.member(), ctx, state, &boundary, route)?
            }
            None => InputMembers::lower(members, child, tasks, ctx, state, &boundary, route)?,
        };
        route = with_members;
        AggInput::Members(members, held_chunks(agg.kind, workers))
    } else {
        let chunks = match agg.kind {
            // Go `StreamAggExec.Open`: `childResult` from the pool.
            // And Go `PipelinedWindowExec.fetchChild`.
            StageKind::StreamAgg | StageKind::Window => ChildChunks::at_open(ChildChunk::Pooled),
            StageKind::HashAgg => hash_agg_chunks(workers, &owner_meta),
            // Go `SortExec.fetchChunksFromChild` and
            // `TopNExec.loadChunksUntilTotalLimit`: `exec.TryNewCacheChunk`.
            StageKind::Sort | StageKind::TopN => ChildChunks::at_open(ChildChunk::Pooled),
        };
        AggInput::Native(AggRead::shared(child, chunks, &statement, &boundary))
    };
    let rounds = || {
        join.as_ref()
            .map_or_else(Default::default, |join| join.reopened())
    };
    let reserve = reopen.then(|| ReopenReserve::new(&statement));
    let (mut input, mut result) = (input, result);
    if chooses_tasks {
        if let AggInput::Members(members, _) = &mut input {
            members.pipes_later();
        }
        for below in stages.iter_mut().filter_map(|stage| stage.below.as_mut()) {
            below.pipes_later();
        }
        if let Some(result) = &mut result {
            result.pipes_later();
        }
    }
    if let Some(reserve) = &reserve {
        if let AggInput::Members(members, _) = &mut input {
            members.reopens(reserve);
        }
        for below in stages.iter_mut().filter_map(|stage| stage.below.as_mut()) {
            below.reopens(reserve);
        }
        if let Some(result) = &mut result {
            result.reopens(reserve);
        }
    }
    let exec = SqlCountExec {
        reopened: reopen.then(rounds),
        reserve,
        input,
        join,
        chooses_tasks,
        stages,
        result,
        stream: (top.planned.kind == StageKind::StreamAgg).then(|| ctx.clone()),
        meta: owner_meta,
        join_statement,
        statement,
        reader_id: only_child(lowest.plan)?.id(),
        root_id: owner.id(),
        serial: None,
        run: None,
        simple: None,
        simple_below: None,
        simple_result: None,
        simple_spill: None,
        output_check: Default::default(),
        boundary: boundary.clone(),
    };
    let executor = route
        .boundary(state, &ctx.statement_memory(), owner.id(), &boundary)
        .wrap(Box::new(exec));
    let folded: Vec<&PhysicalPlan> = aggregates
        .iter()
        .rev()
        .flat_map(|aggregate| {
            let above = aggregate.above.iter().map(|(plan, _)| *plan);
            above.chain([aggregate.plan])
        })
        .chain(members.iter().map(|(plan, _)| *plan))
        .chain(join_plans)
        .filter(|plan| plan.id() != owner.id())
        .collect();
    state.decisions.delegated(owner, &folded);
    if let Some(cause) = chain_cut {
        state.decisions.segment_cut(owner, cause);
    }
    // Takes the receipt.
    Ok(state.meter(owner, executor, ctx.statement_memory()))
}

/// The partial and final workers of the native HashAgg `agg` stands for, when
/// it runs parallel; the other stages have none.
fn native_workers(agg: typed::Planned<'_>, ctx: &crate::StmtContext) -> Option<(usize, usize)> {
    (agg.kind == StageKind::HashAgg)
        .then(|| native_hash_agg_workers(agg.calls, ctx))
        .flatten()
}

/// The chunks of its child's rows that a native aggregate over a member takes
/// at Open, how many, the one it reads into included, and their capacity: a
/// StreamAgg, a Sort and a TopN take the one they read into; a HashAgg's are
/// those of [`hash_agg_chunks`].
fn held_chunks(kind: StageKind, workers: Option<(usize, usize)>) -> (usize, ChunkCap) {
    match workers {
        _ if kind != StageKind::HashAgg => (1, ChunkCap::Child),
        None => (2, ChunkCap::Child),
        Some((partial, _)) => (partial, ChunkCap::Rows(0)),
    }
}

struct Run {
    /// Of each aggregate, the lowest first.
    stages: Vec<OpenStage>,
    // Several tasks: their run, joined before the input is released and the
    // spill service closes. One task runs in `SqlCountExec::serial`.
    round: Option<StatementRound>,
    // What a run that chooses its tasks is made of, until its first Next.
    unstarted: Option<OpenRun>,
    // The pages one task reads first then.
    first: Option<FirstPages>,
    input: RunInput,
    // The rows of the join below, until they ended (`SqlCountExec::join`).
    join: Option<Arc<JoinPages>>,
    // What the segment's members report of a failure.
    failures: Arc<[MemberFailure]>,
    // The segment's members above the top aggregate
    // (`SqlCountExec::result`).
    result: Option<OpenResult>,
    // One task: the Limits its reads stop for.
    limits: Vec<Arc<Limit>>,
    finished: bool,
    // A StreamAgg's with no member above it.
    held: HeldError,
}

/// What the operators of an opening are made of, whatever their tasks
/// (`Segment::operators`).
struct OpenRun {
    stages: Vec<StageParts>,
    /// The members' above the top aggregate, with the Limits among them.
    result: (MemberPipes, Vec<Arc<Limit>>),
    /// The top aggregate's.
    memory: HostMemory,
}

/// Those of a [`Stage`].
struct StageParts {
    /// The members' below it, with the Limits among them.
    input: (MemberPipes, Vec<Arc<Limit>>),
    /// The pipe above them that adds its values.
    values: Option<SharedPipeOp<TiForthTypes>>,
    memory: HostMemory,
}

impl OpenRun {
    /// Whether a Limit of no rows is among its members: nothing below it runs.
    fn takes_no_rows(&self) -> bool {
        let stages = self.stages.iter().map(|stage| &stage.input.1);
        stages
            .chain([&self.result.1])
            .any(|limits| product::satisfied(limits))
    }
}

/// [`Stage`] open.
struct OpenStage {
    kind: StageKind,
    proof: Arc<Proof>,
    spill: Option<product::Spill>,
    /// A Sort's or a TopN's.
    sort_spill: Option<tiforth_sort::SortSpill>,
    below: Option<OpenMiddle>,
}

impl Drop for Run {
    fn drop(&mut self) {
        // No step of the run can be running after the producer joins.
        drop(self.round.take());
        self.release();
    }
}

impl Run {
    /// Releases the members' chunks and charges, once the run has joined.
    fn release(&mut self) {
        self.first = None;
        self.result = None;
        for stage in &mut self.stages {
            stage.below = None;
        }
        self.input.release();
    }

    /// Whether it hands up rows before its input has ended: every stage is a
    /// StreamAgg or a Window.
    fn streams(&self) -> bool {
        (self.stages.iter()).all(|stage| stage.kind.is_stream())
    }
}

/// What the lowest aggregate reads: the segment's native input, or its join's
/// rows (`SqlCountExec::join`), of which these hold the native HashAgg's
/// chunks.
enum AggInput {
    /// Its own native child.
    Native(Arc<Mutex<AggRead>>),
    /// Through its segment's members below it, its input pipes
    /// (#refine:#189 C1b); and the chunks of its child's rows the native
    /// aggregate takes at Open: how many, the one it reads into included,
    /// and their capacity.
    Members(InputMembers, (usize, ChunkCap)),
}

impl AggInput {
    fn agg_tree_input_empty(&self) -> bool {
        match self {
            Self::Native(reader) => lock_input(reader).reader.agg_tree_input_empty(),
            Self::Members(members, _) => members.agg_tree_input_empty(),
        }
    }

    fn close(&mut self) -> Result<(), ExecError> {
        match self {
            Self::Native(reader) => lock_input(reader).reader.close(),
            Self::Members(members, _) => members.close(),
        }
    }

    /// `pipes`, those of its members' last opening, on `tasks` tasks.
    fn pipes(
        &self,
        pipes: MemberPipes,
        tasks: RunTasks,
    ) -> Result<Vec<SharedPipeOp<TiForthTypes>>, ExecError> {
        match self {
            Self::Native(_) => Ok(Vec::new()),
            Self::Members(members, _) => members.pipes(pipes, tasks),
        }
    }
}

/// An open run's hold of its [`AggInput`].
enum RunInput {
    Native(Arc<Mutex<AggRead>>),
    Members(OpenInput),
}

impl RunInput {
    /// The native input, for the read service of a run on several tasks.
    fn reader(&self) -> Arc<Mutex<dyn NativeRead>> {
        match self {
            Self::Native(reader) => reader.clone(),
            Self::Members(members) => members.input(),
        }
    }

    /// Reads it on this thread.
    fn read(&self) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        match self {
            Self::Native(reader) => lock_input(reader).read(),
            Self::Members(members) => members.read(),
        }
    }

    /// The rows each read asks it for.
    fn read_limit(&self) -> usize {
        match self {
            Self::Native(reader) => {
                let reader = lock_input(reader);
                reader.chunk.as_ref().map_or(0, Chunk::required_rows)
            }
            Self::Members(members) => members.read_limit(),
        }
    }

    /// The last read of the native input failed.
    fn read_failed(&self) -> bool {
        match self {
            Self::Native(reader) => lock_input(reader).read_failed,
            Self::Members(input) => input.members.read_failed(),
        }
    }

    /// Releases the input's chunks and charges, once the run has joined.
    fn release(&mut self) {
        match self {
            Self::Native(reader) => lock_input(reader).release(),
            Self::Members(members) => members.release(),
        }
    }
}

fn lock_input(reader: &Mutex<AggRead>) -> std::sync::MutexGuard<'_, AggRead> {
    reader
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn diagnostic(statement: &crate::StatementMemory, error: impl std::fmt::Display) -> ExecError {
    match statement.check() {
        Err(stop) => ExecError::Mysql(stop.to_mysql_error()),
        Ok(()) => ExecError::internal(format!("TiForth aggregate: {error}")),
    }
}

/// How the native HashAgg at a route's position takes chunks of its child's
/// rows (`ChildChunks`), at its `workers` (`native_hash_agg_workers`). On
/// its serial path (no workers): its `childResult` and its
/// `tmpChkForSpill`, each from the pool at Open (`agg_hash_executor.rs`
/// `init_for_unparallel_exec`, Go `initForUnparallelExec`). On its
/// parallel path: each partial worker's chunk from the pool at Open, of no
/// capacity (`init_for_parallel_exec`, Go `NewChunkWithCapacity(child, 0,
/// max)`), and its fetcher's input chunks never from it (`chunk.New`).
pub(super) fn hash_agg_chunks(workers: Option<(usize, usize)>, meta: &ExecutorMeta) -> ChildChunks {
    match workers {
        None => ChildChunks::at_open(ChildChunk::Pooled).holding(meta, [ChunkCap::Child]),
        Some((partial, _)) => ChildChunks::at_open(ChildChunk::First)
            .holding(meta, std::iter::repeat(ChunkCap::Rows(0)).take(partial)),
    }
}

/// The aggregate's native child: with one task the thread in Next reads it
/// (`SerialRun`), with several the run's read service, on whichever thread
/// runs the read step.
struct AggRead {
    reader: Box<dyn Executor>,
    statement: crate::StatementMemory,
    // The route's conversions, its reads' pages counted in.
    boundary: Arc<tiforth_route_stats::Boundary>,
    // Set while a run is open.
    input: Option<input::Input>,
    // How the native aggregate takes chunks of its child's rows
    // (`ChildChunks`), and of them the ones it only holds, from Open until
    // the next Open, as native holds them.
    chunks: ChildChunks,
    _held: Vec<Chunk>,
    chunk: Option<Chunk>,
    chunk_charge: Option<ChunkCharge>,
    // What these rows count toward while a Next waits for them.
    meter: Option<InputMeter>,
    /// The child's Next failed.
    read_failed: bool,
}

impl AggRead {
    fn shared(
        reader: Box<dyn Executor>,
        chunks: ChildChunks,
        statement: &crate::StatementMemory,
        boundary: &Arc<tiforth_route_stats::Boundary>,
    ) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self {
            reader,
            statement: statement.clone(),
            boundary: boundary.clone(),
            input: None,
            chunks,
            _held: Vec::new(),
            chunk: None,
            chunk_charge: None,
            meter: None,
            read_failed: false,
        }))
    }

    /// Release the run's input chunk and its charge.
    fn release(&mut self) {
        self.input = None;
        self.chunk = None;
        self.meter = None;
        self.chunk_charge = None;
    }
}

impl NativeRead for AggRead {
    fn read(&mut self) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        let _next_io = ruv2::with_next_io_acc(self.meter.as_ref().and_then(InputMeter::current));
        // It has ended.
        let Some(chunk) = self.chunk.as_mut() else {
            return Ok(None);
        };
        let charge = self.chunk_charge.as_mut().expect("an open aggregate input");
        let before = chunk.memory_usage();
        chunk.reset();
        let fetched = self.reader.next(chunk);
        charge.consume(chunk.memory_usage() - before);
        self.read_failed = fetched.is_err();
        fetched?;
        self.statement
            .check()
            .map_err(|stop| ExecError::Mysql(stop.to_mysql_error()))?;
        if chunk.num_rows() == 0 {
            // No page holds cells of it, and the stages above can hold their
            // rows for long.
            self.chunk = None;
            self.chunk_charge = None;
            return Ok(None);
        }
        let input = self.input.as_ref().expect("an open aggregate input");
        input
            // An aggregate reads its one child.
            .page(chunk, self.boundary.inlet(0))
            .map(Some)
            .map_err(|e| diagnostic(&self.statement, e))
    }
}

fn producer_error(
    statement: &crate::StatementMemory,
    error: ArrowError,
    members: &[MemberFailure],
) -> ExecError {
    if let Err(stop) = statement.check() {
        return ExecError::Mysql(stop.to_mysql_error());
    }
    let native = product::native_error(&error);
    if let Some(error) = native.or_else(|| second_row_error(&error)) {
        return error;
    }
    if members.is_empty() {
        return diagnostic(statement, error);
    }
    MemberFailure::of(members, statement, error)
}

impl Run {
    /// The next rows of the result, at most `limit`. The first call starts a
    /// run that chooses its tasks. `meter`: what the rows it reads count
    /// toward.
    fn next_page(
        &mut self,
        segment: &mut Segment<'_>,
        limit: NonZeroUsize,
        meter: InputMeter,
    ) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        if self.finished {
            return Ok(None);
        }
        // Each aggregate's child hands it rows; the lowest reads the input.
        let below = self.stages.iter_mut().rev();
        let meter = below
            .filter_map(|stage| stage.below.as_mut())
            .fold(meter, |meter, below| below.begin_next(meter));
        match (&mut self.input, &self.join) {
            (RunInput::Members(input), _) => input.members.begin_next(meter),
            (RunInput::Native(_), Some(join)) => join.begin_next(meter),
            (RunInput::Native(reader), None) => lock_input(reader).meter = Some(meter),
        }
        if let Some(open) = self.unstarted.take() {
            segment.start_by_first_pages(self, open)?;
        }
        let rows = limit.get();
        let taken = match (&mut self.round, segment.serial.as_mut()) {
            (Some(round), _) => round.take(rows)?,
            (None, Some(serial)) => serial.take(
                rows,
                || {
                    // As the native LimitExec stops pulling.
                    if product::satisfied(&self.limits) {
                        return Ok(None);
                    }
                    match &mut self.first {
                        Some(first) => first.read(),
                        None => self.input.read(),
                    }
                },
                |error| producer_error(segment.statement, error, &self.failures),
            )?,
            (None, None) => return Err(ExecError::internal("TiForth aggregate is not open")),
        };
        // A HashAgg, a Sort and a TopN hand up rows once their input has ended.
        let mut ended = taken.is_none();
        for stage in self.stages.iter_mut().rev() {
            ended |= !stage.kind.is_stream();
            if let Some(below) = stage.below.as_mut().filter(|_| ended) {
                below.input.members.end();
            }
        }
        if ended {
            if let Some(join) = self.join.take() {
                join.end();
            }
            if let RunInput::Members(input) = &mut self.input {
                input.members.end();
            }
        }
        Ok(taken.map(|(page, rows)| {
            if rows == (0..page.num_rows()) {
                page
            } else {
                Arc::new(page.slice(rows.start, rows.len()))
            }
        }))
    }
}

fn fill_aggregate_chunk(
    req: &mut Chunk,
    limit: NonZeroUsize,
    mut read: impl FnMut(NonZeroUsize) -> Result<Option<Arc<RecordBatch>>, ExecError>,
    mut write: impl FnMut(&mut Chunk, &RecordBatch) -> Result<(), ExecError>,
) -> Result<(), ExecError> {
    let mut remaining = limit.get();
    while let Some(demand) = NonZeroUsize::new(remaining) {
        let Some(page) = read(demand)? else {
            break;
        };
        write(req, &page)?;
        // A read returns at most demand rows and keeps any unread suffix
        // for the next native request.
        remaining -= page.num_rows();
    }
    Ok(())
}

/// One aggregate of the segment, lowered for one execution.
struct Stage {
    id: i32,
    kind: StageKind,
    binding: typed::TypedAggregate,
    /// This execution's `binding.values`.
    values: Vec<typed::InputValue>,
    /// The TiForth counterpart of the native spill action (`tiforth_tasks`).
    spill: SpillKind,
    /// The aggregate's input tasks: the native partial workers, or those of
    /// its Shuffle.
    tasks: NonZeroUsize,
    /// Its merge tasks: the native final workers, or those of its Shuffle.
    merge_tasks: NonZeroUsize,
    /// How it reads the aggregate below it. `None` for the lowest one, which
    /// reads [`SqlCountExec::input`].
    below: Option<MiddleMembers>,
    /// Of its child's chunk, for all openings of an Apply's inner side: the
    /// statement keeps an attached tracker even after all its bytes are
    /// refunded.
    chunk_tracker: Option<Arc<tidb_memory::Tracker>>,
    /// That chunk's charge on it, where the aggregate opens again and does
    /// not spill.
    chunk_floor: Option<Arc<ChargeFloor>>,
    /// Of its pages and state, for all openings then.
    memory: Option<HostMemory>,
    /// A Sort's or a TopN's own, for all openings as natively.
    sort_tracker: Option<Arc<tidb_memory::Tracker>>,
    /// The native aggregate's `DefaultVal` (`physical_builder::default_val`),
    /// taken from the pool when the route is built, as native takes it when
    /// the executor is built, and held as long. The run answers the default
    /// row itself.
    _default_val: Option<Chunk>,
}

/// What an opening of a [`Stage`] takes before its child opens.
struct StageMemory {
    spill: Option<product::Spill>,
    sort_spill: Option<tiforth_sort::SortSpill>,
    memory: HostMemory,
    chunk_tracker: Arc<tidb_memory::Tracker>,
    chunk_floor: Option<Arc<ChargeFloor>>,
}

impl StageMemory {
    /// Of the chunk its native executor reads its child into.
    fn chunk_charge(&self) -> ChunkCharge {
        ChunkCharge::on(&self.chunk_tracker, self.chunk_floor.as_ref())
    }
}

impl Stage {
    /// Its operator on `tasks`.
    fn bound(&self, tasks: RunTasks) -> &product::BoundStage {
        let one = self.binding.one_task.as_ref();
        let one = one.filter(|_| tasks == RunTasks::One);
        one.unwrap_or(&self.binding.bound)
    }

    /// The spill of an opening of it, a Sort or a TopN, whose operator is
    /// `bound`.
    fn sort_spill(
        &self,
        bound: &product::BoundStage,
        statement: &crate::StatementMemory,
    ) -> Option<tiforth_sort::SortSpill> {
        match bound {
            product::BoundStage::Sort(bound) if statement.tmp_storage_on_oom() => {
                Some(bound.spill(statement, self.id))
            }
            _ => None,
        }
    }

    fn trace_name(&self) -> &'static str {
        match self.kind {
            StageKind::StreamAgg => self.binding.bound.name(),
            kind => kind.name(),
        }
    }

    /// `reserve`: that of a segment that opens again and again.
    /// `chooses_tasks`: a Sort's spill, which counts its tasks, waits for them.
    fn take_memory(
        &mut self,
        statement: &crate::StatementMemory,
        reserve: Option<&Arc<ReopenReserve>>,
        chooses_tasks: bool,
    ) -> Result<StageMemory, ExecError> {
        let mut pages = |owner: Option<&Arc<tidb_memory::Tracker>>| match (reserve, owner) {
            (Some(reserve), _) => Ok(self
                .memory
                .get_or_insert_with(|| bind_page_reopened(statement, owner.cloned(), reserve))
                .clone()),
            (None, Some(owner)) => tidb_tiforth_statement::bind_page_on(statement, owner.clone()),
            (None, None) => tidb_tiforth_statement::bind_page(statement),
        };
        let id = i64::from(self.id);
        let spill = match self.spill {
            SpillKind::SerialSpill => Some(product::Spill::serial(statement, id)),
            SpillKind::Spilling => Some(product::Spill::spilling(statement, id)),
            SpillKind::None => None,
        };
        let memory = if self.kind.is_order() {
            let tracker = self
                .sort_tracker
                .get_or_insert_with(|| statement.operator_tracker(id));
            pages(Some(&*tracker))
        } else if let Some(spill) = &spill {
            tidb_tiforth_statement::bind_spill_groups(statement, spill.tracker.clone())
        } else {
            // A StreamAgg, and a HashAgg position where native registers no
            // spill action (`SpillKind::None`), spill nothing: the
            // statement's hard limit applies to both.
            pages(None)
        };
        let sort_spill = (!chooses_tasks)
            .then(|| self.sort_spill(&self.binding.bound, statement))
            .flatten();
        let chunk_tracker = if reserve.is_some() {
            self.chunk_tracker
                .get_or_insert_with(|| statement.operator_tracker(id))
                .clone()
        } else {
            statement.operator_tracker(id)
        };
        let chunk_floor = reserve.filter(|_| spill.is_none()).map(|reserve| {
            let floor = || ChargeFloor::reopened(statement, chunk_tracker.clone(), reserve);
            self.chunk_floor.get_or_insert_with(floor).clone()
        });
        Ok(StageMemory {
            spill,
            sort_spill,
            memory: memory.map_err(|e| diagnostic(statement, e))?,
            chunk_tracker,
            chunk_floor,
        })
    }

    /// Closes `open`, this opening of it, whose run has joined.
    fn close(&self, open: &mut OpenStage, statement: &crate::StatementMemory) {
        use std::sync::atomic::Ordering;
        if self.kind.is_order() {
            if let (Some(spill), Some(tracker)) = (open.sort_spill.take(), &self.sort_tracker) {
                spill.close(self.id, tracker);
            }
            return;
        }
        if self.kind == StageKind::Window {
            return;
        }
        sql_proof_trace!(
            "TiForth BP aggregate={} merges={} output_calls={}",
            self.id,
            open.proof.merges.load(Ordering::Relaxed),
            open.proof.output_calls.load(Ordering::Relaxed)
        );
        let Some(spill) = open.spill.take() else {
            return;
        };
        if let Some(chunk) = &self.chunk_tracker {
            chunk.attach_to(statement.stmt_tracker());
        }
        // The SELECT driver and connection worker close this native
        // pull terminal before retiring the original disk-account tree.
        let (requests, writes, reads, peak, live) = spill.close();
        sql_proof_trace!(
            "TiForth BP native spill aggregate={} kind={} requests={requests} writes={writes} reads={reads} peak={peak} live={live} memory_peak={} memory_after={}",
            self.id,
            spill.kind(),
            spill.tracker.max_consumed(),
            spill.tracker.bytes_consumed(),
        );
    }
}

struct SqlCountExec {
    meta: ExecutorMeta,
    input: AggInput,
    /// The join or UnionAll the segment starts with, whose rows the lowest
    /// aggregate, or the members below it, read in its run.
    join: Option<Box<JoinBelow>>,
    /// Several tasks run the segment over a native input, or one does: its
    /// first pages tell (`Segment::start_by_first_pages`). Otherwise one task
    /// runs it, on the thread that calls Next, as native serial aggregates do,
    /// unless it starts with a join.
    chooses_tasks: bool,
    /// The segment's aggregates, the lowest first.
    stages: Vec<Stage>,
    /// The segment's members above the top aggregate, its result pipes,
    /// whose top one is this executor's plan node.
    result: Option<ResultMembers>,
    /// The top aggregate is a StreamAgg: the statement whose conditions it
    /// reports.
    stream: Option<crate::StmtContext>,
    statement: crate::StatementMemory,
    /// Its statement in the coprocessor scope of the join's readers.
    join_statement: Option<crate::StatementMemory>,
    reader_id: i32,
    root_id: i32,
    /// Of an Apply's inner side.
    reopened: Option<ReopenRounds>,
    /// What all of the segment keeps charged between two openings then.
    reserve: Option<Arc<ReopenReserve>>,
    /// The run of one task, for all openings. Its pages are dropped before
    /// `run` releases the input.
    serial: Option<SerialRun>,
    run: Option<Run>,
    /// #refine:#390: its run by the simplest connection, in place of `run`.
    simple: Option<super::tiforth_sql_projection::tiforth_sql_push::simple::Run>,
    /// That run's members below the aggregate, and above it.
    simple_below: Option<OpenInput>,
    simple_result: Option<OpenResult>,
    simple_spill: Option<product::Spill>,
    output_check: super::tiforth_sql_projection::OutputCheck,
    /// The route's conversions in and out, which its root reports
    /// (`RouteStats::boundary`).
    boundary: Arc<tiforth_route_stats::Boundary>,
}

/// Demand drives a round as it drives the native serial aggregate.
const ON_DEMAND: RunOptions = RunOptions {
    on_demand: true,
    step_events: true,
    fill: 0,
};

/// What starts a run of [`SqlCountExec`], at its open or in its first Next.
struct Segment<'a> {
    stages: &'a [Stage],
    input: &'a AggInput,
    result: Option<&'a ResultMembers>,
    statement: &'a crate::StatementMemory,
    reopened: Option<&'a mut ReopenRounds>,
    serial: &'a mut Option<SerialRun>,
}

impl Segment<'_> {
    /// The operators of `run`, made of `open` for `tasks`: each stage's splits
    /// its rows among the tasks that read or hand them up, and so all of them
    /// are made for the same choice.
    fn operators(
        &self,
        run: &mut Run,
        open: OpenRun,
        tasks: RunTasks,
        chosen: bool,
    ) -> Result<product::Stages, ExecError> {
        let mut aggregates = Vec::with_capacity(self.stages.len());
        let parts = self.stages.iter().zip(open.stages);
        for ((stage, parts), opened) in parts.zip(&mut run.stages) {
            let bound = stage.bound(tasks);
            let (members, limits) = parts.input;
            let mut input = match &stage.below {
                Some(below) => below.pipes(members, tasks)?,
                None => self.input.pipes(members, tasks)?,
            };
            input.extend(parts.values);
            if chosen {
                opened.sort_spill = stage.sort_spill(bound, self.statement);
            }
            let input_tasks = tasks.of(stage.tasks);
            aggregates.push(product::StageRun {
                bound,
                tasks: input_tasks,
                input,
                limits,
                memory: parts.memory,
                spill: (opened.spill.as_ref()).map(|spill| spill.binding(input_tasks)),
                sort_spill: (opened.sort_spill.as_ref()).map(tiforth_sort::SortSpill::of_stage),
                proof: opened.proof.clone(),
            });
        }
        let (members, limits) = open.result;
        let result = match self.result {
            Some(result) => result.pipes(members, tasks)?,
            None => Vec::new(),
        };
        product::stages(aggregates, result, limits, tasks, self.statement)
            .map_err(|error| producer_error(self.statement, error, &run.failures))
    }

    /// Runs `stages` over the opened input of `run`: as the producer of
    /// `round`, over the rows of `joined` if the segment starts with a join,
    /// or without a round in the thread that calls Next. `memory`: the top
    /// aggregate's.
    fn start(
        &mut self,
        run: &mut Run,
        stages: product::Stages,
        memory: HostMemory,
        round: Option<(StatementRound, RunHost)>,
        joined: Option<OpenJoin>,
    ) {
        let Some((round, host)) = round else {
            let serial = self
                .serial
                .get_or_insert_with(|| SerialRun::new("statement aggregate", self.statement));
            run.limits = stages.input_limits().to_vec();
            let (breakers, result) = stages.serial();
            serial.open(breakers, result, memory);
            return;
        };
        let top = self.stages.last().expect("an aggregate of this segment");
        let result_tasks = top.merge_tasks;
        let input = match joined {
            Some(join) => product::RunFeed::Join(join),
            None => {
                let reader = match run.first.take() {
                    Some(first) => Arc::new(Mutex::new(first)),
                    None => run.input.reader(),
                };
                let source = host.input::<TiForthTypes>("statement-backed TiDB reader", reader);
                // Some HashAgg has its whole input before a row goes to the
                // host: a segment of StreamAggs alone has one task and no
                // round.
                if stages.input_limits().is_empty() {
                    source.read_to_end();
                }
                product::RunFeed::Native(source)
            }
        };
        let failures = run.failures.clone();
        round.spawn(async move {
            let produced = product::produce(stages, result_tasks, input, memory, &host).await;
            host.join().await;
            produced.map_err(|error| producer_error(host.statement(), error, &failures))
        });
        run.round = Some(round);
    }

    /// Starts `run`, made of `open`, in its first Next: before that it reads
    /// nothing. This thread reads up to two pages. An input that ended with
    /// them has one task, which goes on on this thread; only then are the
    /// operators made.
    fn start_by_first_pages(&mut self, run: &mut Run, open: OpenRun) -> Result<(), ExecError> {
        let mut tasks = RunTasks::One;
        if !open.takes_no_rows() {
            let rows = run.input.read_limit();
            let first = FirstPages::of(run.input.reader(), rows, RunTasks::pages());
            tasks = RunTasks::after(&first);
            run.first = Some(first);
        }
        let memory = open.memory.clone();
        let stages = self.operators(run, open, tasks, true)?;
        let round = match (tasks, &mut self.reopened) {
            (RunTasks::One, _) => None,
            (RunTasks::Planned, Some(rounds)) => {
                Some(rounds.begin_renewed(self.statement, ON_DEMAND)?)
            }
            (RunTasks::Planned, None) => {
                let scoped = self.statement.clone().with_coprocessor_worker_scope();
                let round = StatementRound::open(&scoped, ON_DEMAND);
                let host = round.host("tidb-tiforth-aggregate-io", 2);
                Some((round, host))
            }
        };
        self.start(run, stages, memory, round, None);
        if tasks == RunTasks::Planned {
            trace_tasks(self.stages);
        }
        Ok(())
    }
}

fn trace_tasks(stages: &[Stage]) {
    for stage in stages {
        if stage.tasks.get() > 1 {
            sql_proof_trace!(
                "TiForth BP {}={} tasks={}",
                stage.kind.label(),
                stage.id,
                stage.tasks
            );
        }
        if stage.merge_tasks.get() > 1 {
            sql_proof_trace!(
                "TiForth BP aggregate={} merge_tasks={}",
                stage.id,
                stage.merge_tasks
            );
        }
    }
}

impl SqlCountExec {
    /// #refine:#390: by the simplest connection, for one HashAgg over its native child or a
    /// join, with members between them and above it.
    fn open_simple(&mut self) -> Result<(), ExecError> {
        use super::tiforth_sql_projection::tiforth_sql_push::simple;
        let refused = |what: &str| ExecError::internal(format!("the simple run has no {what}"));
        let [stage] = &mut self.stages[..] else {
            return Err(refused("second aggregation"));
        };
        let statement = self.statement.clone();
        let charged = stage.take_memory(&statement, None, true)?;
        let spill = charged.spill;
        let spilling = spill.as_ref().map(|spill| spill.binding(stage.tasks));
        let tracker = spill.as_ref().map_or(charged.chunk_tracker, |spill| spill.tracker.clone());
        let (memory, account) = simple::memory(&statement, charged.memory, || tracker);
        if let (Some(_), Some(account)) = (&spill, &account) {
            account.spills();
        }
        let binding = &stage.binding;
        let decimals = match &binding.decimals {
            typed::StageDecimals::Rounded(scales) => scales.clone(),
            _ => return Err(refused("such result")),
        };
        let (tasks, mut failures, mut accounts) = (stage.tasks.get(), Vec::new(), Vec::new());
        let (mut join, mut pipes) = (Vec::new(), Vec::<SharedPipeOp<TiForthTypes>>::new());
        let input = match (&mut self.input, &mut self.join) {
            (AggInput::Native(reader), None) => {
                lock_input(reader).reader.open()?;
                let next = reader.clone();
                let input = simple::Input::native(
                    "input",
                    lock_input(reader).reader.as_ref(),
                    move |chunk| lock_input(&next).reader.next(chunk),
                    binding.schema.clone(),
                    memory.clone(),
                );
                (input, Vec::new(), tasks)
            }
            (input, Some(below)) => {
                let (mut pages, mut meter) = (binding.schema.clone(), None);
                let mut members = None;
                if let AggInput::Members(lowered, held) = input {
                    let mut open = lowered.open(*held)?;
                    (pages, meter) = (open.pages.clone(), open.lowest_meter());
                    let made = open.members.take_member_pipes();
                    members = Some((lowered.pipes(made, RunTasks::Planned)?, open.members.failure()));
                    accounts.extend(open.members.accounts());
                    self.simple_below = Some(open);
                }
                let (open, last) = below.simple(pages, meter)?;
                accounts.splice(0..0, open.accounts);
                failures.extend(open.failures);
                pipes.push(last);
                if let Some((members, failure)) = members {
                    pipes.extend(members);
                    failures.push(failure);
                }
                assert_eq!(open.probe.2, tasks, "the tasks of the join and of the aggregation");
                join = open.joins;
                open.probe
            }
            (AggInput::Members(lowered, held), None) => {
                let mut open = lowered.open(*held)?;
                let made = open.members.take_member_pipes();
                let below = lowered.pipes(made, RunTasks::Planned)?;
                failures.push(open.members.failure());
                accounts.extend(open.members.accounts());
                let input = open.simple_input(memory.clone());
                self.simple_below = Some(open);
                (input, below, tasks)
            }
        };
        if let Some(values) = &binding.values {
            pipes.push(Arc::new(product::ValueColumns::new(values, &stage.values, memory.clone())));
        }
        let checked = statement.clone();
        let check = move || product::check_statement(&checked);
        // `Rule::Merge`: set by the timing copy, whose core has the rule.
        #[allow(unused_mut)]
        let mut many = None;
        let (joined, mut around) = (!join.is_empty(), None);
        let (sink, merge_tasks) = match &binding.bound {
            product::BoundStage::Single(bound) => {
                // MANY
                let sink = match spilling {
                    Some(product::SpillBinding::Serial(spill)) => {
                        bound.sink_with_serial_spill::<TiForthTypes>(memory.clone(), spill, check)
                    }
                    Some(product::SpillBinding::Spilling(spill, generations)) => {
                        around = Some(product::around(joined, generations));
                        bound.sink_with_spill::<TiForthTypes>(memory.clone(), spill, check)
                    }
                    None => bound.sink_with_cancel::<TiForthTypes>(memory.clone(), check),
                };
                (sink, stage.merge_tasks)
            }
            product::BoundStage::Scalar(bound) => {
                (bound.sink_with_cancel::<TiForthTypes>(memory.clone(), check), NonZeroUsize::MIN)
            }
            _ => return Err(refused("such aggregation")),
        };
        let mut groups = simple::Groups {
            into: sink.map_err(|error| diagnostic(&statement, error))?,
            many,
            tasks: merge_tasks.get(),
            above: Vec::new(),
            around,
        };
        self.simple_spill = spill;
        accounts.extend(account);
        let output = match &mut self.result {
            Some(result) => {
                let mut open = result.open(Arc::default())?;
                let made = open.members.take_member_pipes();
                groups.above = result.pipes(made, RunTasks::Planned)?;
                failures.push(open.members.failure());
                accounts.extend(open.members.accounts());
                self.simple_result = Some(open);
                result.simple_output(memory)
            }
            None => simple::Output {
                schema: binding.declared_output.clone(),
                computed: Vec::new(),
                times: Vec::new(),
                rounded: Some(decimals),
                meta: self.meta.clone(),
                memory,
            },
        };
        let error = move |error| producer_error(&statement, error, &failures);
        let run = simple::Run::stack(join, input, pipes, Some(groups), output, accounts, Box::new(error));
        self.simple = Some(run);
        trace_tasks(&self.stages);
        self.trace_open();
        Ok(())
    }

    /// The segment's other members than its lowest aggregate in its trace:
    /// its join and those below that one, and then those above it, from the
    /// lowest up.
    fn member_ids(&self) -> String {
        let mut ids = String::new();
        let mut add = |members: &str| {
            if !members.is_empty() {
                ids.push(' ');
                ids.push_str(members);
            }
        };
        if let Some(join) = &self.join {
            add(&join.ids());
        }
        if let AggInput::Members(members, _) = &self.input {
            add(members.ids());
        }
        for stage in &self.stages {
            if let Some(below) = &stage.below {
                add(below.ids());
                add(&format!("{}={}", stage.kind.label(), stage.id));
            }
        }
        if let Some(result) = &self.result {
            add(result.ids());
        }
        ids
    }

    /// Opens the native input, or the join, and the members around the aggregates, whose
    /// memory is `memories`: the input, what each aggregate reads the one
    /// below it through, and the members above the top one.
    #[allow(clippy::type_complexity)]
    fn open_sides(
        &mut self,
        memories: &[StageMemory],
    ) -> Result<(RunInput, Vec<Option<OpenMiddle>>, Option<OpenResult>), ExecError> {
        if let Some(join) = &mut self.join {
            join.open()?;
        }
        let mut input = match &mut self.input {
            AggInput::Native(reader) => {
                if self.join.is_none() {
                    lock_input(reader).reader.open()?;
                }
                RunInput::Native(reader.clone())
            }
            AggInput::Members(members, held) => RunInput::Members(members.open(*held)?),
        };
        for taken in memories {
            if let Some(spill) = &taken.spill {
                // Keep the Chunk's unwind-safe independent charge while its
                // tracked bytes contribute to native aggregate spill pressure.
                taken.chunk_tracker.attach_to(&spill.tracker);
            }
        }
        let (lowest, taken) = (&self.stages[0].binding, &memories[0]);
        match &mut input {
            RunInput::Members(members) => members.charge_chunk(taken.chunk_charge()),
            RunInput::Native(reader) => {
                let mut reader = lock_input(reader);
                // The native reader chunk remains live while BP consumes the
                // Arrow keys. Its column capacities belong to this aggregate
                // until the run closes. It and the chunks only held are taken as
                // the native aggregate takes them at its Open (`ChildChunks`).
                let chunk = reader.chunks.take_read(reader.reader.as_ref());
                let reader = &mut *reader;
                let held = reader.chunks.take_held(reader.reader.as_ref());
                reader._held = held;
                // Released by Drop even if the charge's quota action unwinds.
                let charge = reader.chunk_charge.insert(taken.chunk_charge());
                charge.consume(chunk.memory_usage());
                reader.input = Some(input::Input::new(
                    taken.memory.clone(),
                    lowest.schema.clone(),
                    lowest.native.clone(),
                ));
                reader.read_failed = false;
                reader.chunk = Some(chunk);
            }
        }
        let mut open_rest = || {
            let mut opened = Vec::with_capacity(memories.len());
            for (stage, taken) in self.stages.iter_mut().zip(memories) {
                let mut below = None;
                if let Some(members) = &mut stage.below {
                    let mut open = members.open(&taken.memory)?;
                    open.input.charge_chunk(taken.chunk_charge());
                    below = Some(open);
                }
                opened.push(below);
            }
            let result = self
                .result
                .as_mut()
                .map(|result| result.open(Arc::default()))
                .transpose()?;
            Ok::<_, ExecError>((opened, result))
        };
        match open_rest() {
            Ok((below, result)) => Ok((input, below, result)),
            Err(error) => {
                input.release();
                Err(error)
            }
        }
    }

    fn trace_open(&self) {
        let lowest = &self.stages[0];
        sql_proof_trace!(
            "TiForth experimental SQL {} opened reader={} {}={} root={}{}",
            lowest.trace_name(),
            self.reader_id,
            lowest.kind.label(),
            lowest.id,
            self.root_id,
            self.member_ids()
        );
        for stage in &self.stages {
            if !stage.kind.is_aggregate() {
                stage.kind.trace_opened(stage.id);
                continue;
            }
            sql_proof_trace!(
                "TiForth BP aggregate_strategy={} physical={} aggregate={}",
                stage.binding.bound.name(),
                stage.kind.name(),
                stage.id
            );
        }
    }

    /// Joins and closes what a failed Open of a reopened aggregate opened;
    /// any other's owner closes it.
    fn abandon_open(&mut self) {
        if let Some(reopened) = &self.reopened {
            let _ = reopened.wait();
            let _ = self.close_input();
        }
    }

    /// Closes what the segment reads, once its run has joined.
    fn close_input(&mut self) -> Result<(), ExecError> {
        match &mut self.join {
            Some(join) => join.close(),
            None => self.input.close(),
        }
    }
}

impl Drop for SqlCountExec {
    fn drop(&mut self) {
        if self.reopened.is_some() && self.run.is_some() {
            let _ = self.close();
        }
    }
}

impl Executor for SqlCountExec {
    fn agg_tree_input_empty(&self) -> bool {
        // Go asks the child first: an aggregate over an empty one reads its
        // default row, and the tree is still empty.
        self.input.agg_tree_input_empty()
            || self.run.as_ref().is_some_and(|run| {
                let mut stages = run.stages.iter();
                stages.any(|stage| stage.kind.is_aggregate() && stage.proof.input_empty())
            })
    }

    fn open(&mut self) -> Result<(), ExecError> {
        if self.run.is_some() || self.simple.is_some() {
            self.close()?;
        }
        if super::tiforth_sql_projection::tiforth_sql_push::simple::on() {
            return self.open_simple();
        }
        if let Some(reopened) = &self.reopened {
            reopened.check()?;
            self.output_check = Default::default();
        }
        // From the lowest up: the native one above registers its spill action
        // over that of its child.
        let mut memories = Vec::with_capacity(self.stages.len());
        for stage in &mut self.stages {
            let reserve = self.reserve.as_ref();
            memories.push(stage.take_memory(&self.statement, reserve, self.chooses_tasks)?);
        }
        let joins = self.join.is_some();
        let scope = self.join_statement.as_ref().unwrap_or(&self.statement);
        let prepared = match &mut self.reopened {
            Some(rounds) if joins => Some(rounds.begin_scoped(scope, ON_DEMAND)?),
            Some(_) if self.chooses_tasks => {
                // Before its readers can send a request.
                scope.renew_coprocessor_worker_scope();
                None
            }
            _ => None,
        };
        let sides = match self.open_sides(&memories) {
            Ok(sides) => sides,
            Err(error) => {
                drop(prepared);
                self.abandon_open();
                return Err(error);
            }
        };
        let (mut run_input, below, mut result) = sides;
        let round = prepared.or_else(|| {
            joins.then(|| {
                // Stopping the round cancels the requests of its scope: those
                // of the join's readers, and of no other executor.
                let scope = self.join_statement.as_ref().unwrap_or(&self.statement);
                let round = StatementRound::open(scope, ON_DEMAND);
                let lanes = self.join.as_ref().map_or(2, |join| join.read_lanes());
                let host = round.host("tidb-tiforth-aggregate-io", lanes);
                (round, host)
            })
        });
        let joined = match (&mut self.join, &round) {
            (Some(join), Some((_, host))) => Some(match &run_input {
                RunInput::Members(members) => {
                    join.feed(host, members.pages.clone(), members.lowest_meter())
                }
                RunInput::Native(_) => join.feed(host, self.stages[0].binding.schema.clone(), None),
            }),
            _ => None,
        };
        let mut joined = match joined.transpose() {
            Ok(joined) => joined,
            Err(error) => {
                drop((round, below, result));
                run_input.release();
                self.abandon_open();
                return Err(error);
            }
        };
        // The join's own first, whose rows the members read.
        let mut failures: Vec<_> = joined.iter().flat_map(OpenJoin::failures).collect();
        let mut pipes = |members: &mut OpenMembers| {
            failures.push(members.failure());
            (members.take_member_pipes(), members.limits().to_vec())
        };
        // The reads of the native input stop for the Limits below the lowest
        // aggregate themselves.
        let mut lowest = match &mut run_input {
            RunInput::Members(input) => {
                if let Some(join) = &mut joined {
                    join.above = Some(input.members.failure());
                }
                Some((pipes(&mut input.members).0, Vec::new()))
            }
            RunInput::Native(_) => None,
        };
        let mut opened = Vec::with_capacity(self.stages.len());
        let mut parts = Vec::with_capacity(self.stages.len());
        let mut windows = Vec::new();
        for ((stage, taken), mut below) in self.stages.iter().zip(memories).zip(below) {
            let input = match &mut below {
                Some(below) => pipes(&mut below.input.members),
                None => lowest.take().unwrap_or_default(),
            };
            let values = stage.binding.values.as_ref().map(|values| {
                let memory = taken.memory.clone();
                let values = product::ValueColumns::new(values, &stage.values, memory);
                Arc::new(values) as SharedPipeOp<TiForthTypes>
            });
            if let product::BoundStage::Window(window) = &stage.binding.bound {
                windows.push(window.failure());
            }
            parts.push(StageParts {
                input,
                values,
                memory: taken.memory,
            });
            opened.push(OpenStage {
                kind: stage.kind,
                proof: Arc::new(Proof::default()),
                spill: taken.spill,
                sort_spill: taken.sort_spill,
                below,
            });
        }
        let top = parts.last().expect("an aggregate of this segment");
        let memory = top.memory.clone();
        let result_pipes = match &mut result {
            Some(result) => pipes(&mut result.members),
            None => Default::default(),
        };
        failures.extend(windows);
        let open = OpenRun {
            stages: parts,
            result: result_pipes,
            memory: memory.clone(),
        };
        let mut run = Run {
            stages: opened,
            round: None,
            unstarted: None,
            first: None,
            input: run_input,
            join: joined.as_ref().map(|join| join.pages().clone()),
            failures: failures.into(),
            result,
            limits: Vec::new(),
            finished: false,
            held: Default::default(),
        };
        let mut started = Ok(());
        if self.chooses_tasks {
            run.unstarted = Some(open);
        } else {
            let mut segment = Segment {
                stages: &self.stages,
                input: &self.input,
                result: self.result.as_ref(),
                statement: &self.statement,
                reopened: self.reopened.as_mut(),
                serial: &mut self.serial,
            };
            started = segment
                .operators(&mut run, open, RunTasks::Planned, false)
                .map(|stages| segment.start(&mut run, stages, memory, round, joined));
        }
        self.run = Some(run);
        if let Err(error) = started {
            if self.reopened.is_some() {
                let _ = self.close();
            }
            return Err(error);
        }
        if !self.chooses_tasks {
            trace_tasks(&self.stages);
        }
        self.trace_open();
        Ok(())
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        if let Some(run) = &mut self.simple {
            return run.next(req);
        }
        req.reset();
        let limit = NonZeroUsize::new(req.required_rows().max(1)).unwrap();
        let run = self
            .run
            .as_mut()
            .ok_or_else(|| ExecError::internal("TiForth aggregate is not open"))?;
        let statement = &self.statement;
        let mut segment = Segment {
            stages: &self.stages,
            input: &self.input,
            result: self.result.as_ref(),
            statement,
            reopened: self.reopened.as_mut(),
            serial: &mut self.serial,
        };
        if let (Some(result), Some(mut open)) = (&self.result, run.result.take()) {
            let filled = result.next(&mut open, req, |limit, meter| {
                run.next_page(&mut segment, limit, meter).map_err(|error| {
                    // A HashAgg's input has ended before its first row.
                    let read_failed = run.streams() && run.input.read_failed();
                    (error, read_failed)
                })
            });
            run.result = Some(open);
            return filled;
        }
        let top = self.stages.last().expect("an aggregate of this segment");
        let binding = &top.binding;
        let write = |req: &mut Chunk, page: &RecordBatch| {
            super::tiforth_sql_projection::write_page(
                page,
                0..page.num_rows(),
                binding.page_output(),
                self.meta.ret_field_types(),
                req,
                &self.output_check,
                &self.boundary,
            )
        };
        // Every kind at every task count fills the caller's demand until
        // EOF, as native does: serial HashAgg (spilling or not) and
        // StreamAgg fill it, and native parallel HashAgg answers each Next
        // with a final worker's chunk filled to the max chunk size. A TiForth
        // page can hold fewer rows: a StreamAgg's are small, and each merge
        // task of a HashAgg ends with what it has left.
        let Some(ctx) = &self.stream else {
            let read = |demand| run.next_page(&mut segment, demand, InputMeter::of_next());
            return fill_aggregate_chunk(req, limit, read, write);
        };
        run.held.release(ctx);
        // The conditions reported before the read that failed.
        let mut failed = None;
        let read = |demand| {
            let reported = ctx.warning_count();
            run.next_page(&mut segment, demand, InputMeter::of_next())
                .inspect_err(|_| failed = Some(reported))
        };
        let mut result = fill_aggregate_chunk(req, limit, read, write);
        if let Err(error) = result {
            // The groups before the failing one go out first (`HeldError`).
            result = match failed {
                Some(reported) => {
                    let (rows, read_failed) = (req.num_rows(), run.input.read_failed());
                    run.held
                        .hold(error, rows, reported, read_failed, statement, ctx)
                }
                None => Err(error),
            };
            run.finished = result.is_err();
        }
        sql_proof_trace!(
            "TiForth BP stream aggregate={} requested={} rows={}",
            top.id,
            limit,
            req.num_rows()
        );
        result
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if self.reopened.is_some() && self.run.is_none() && self.simple.is_none() {
            return Ok(());
        }
        // No task reads the child once it is gone.
        drop(self.simple.take());
        drop((self.simple_below.take(), self.simple_result.take()));
        if let Some(spill) = self.simple_spill.take() {
            let (requests, writes, reads, peak, live) = spill.close();
            sql_proof_trace!(
                "TiForth BP native spill aggregate={} kind={} requests={requests} writes={writes} reads={reads} peak={peak} live={live} memory_peak={} memory_after={}",
                self.stages[0].id,
                spill.kind(),
                spill.tracker.max_consumed(),
                spill.tracker.bytes_consumed(),
            );
        }
        let mut joined = Ok(());
        if let Some(serial) = &mut self.serial {
            serial.close();
        }
        if let Some(mut run) = self.run.take() {
            drop(run.round.take());
            if let Some(reopened) = &self.reopened {
                joined = reopened.wait();
            }
            run.release();
            for (stage, open) in self.stages.iter().zip(&mut run.stages) {
                stage.close(open, &self.statement);
            }
        }
        let closed = self.close_input();
        joined.and(closed)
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

#[cfg(test)]
#[path = "tiforth_sql_count_spill_tests.rs"]
mod spill_tests;

#[cfg(test)]
mod tiforth_time_zone {
    use super::{AggregateSettings, Column, Expression, FieldType, FieldTypeCode};
    use tidb_datatype::SessionTimeZone;
    use tiforth_functions::cast::CivilTimeZone;
    use tiforth_types::DateTimeValue;

    fn key(code: FieldTypeCode) -> Expression {
        Expression::Column(Column::new(1, FieldType::new(code)))
    }

    #[test]
    fn timestamp_keys_use_the_session_rules_at_each_instant() {
        let ctx = crate::StmtContext::for_query()
            .with_time_zone(SessionTimeZone::Named(chrono_tz::America::New_York));
        let zone = AggregateSettings::for_groups(&ctx, &[key(FieldTypeCode::Timestamp)])
            .unwrap()
            .time_zone;
        // Go 455ad14a codec.HashGroupKey, excluding the leading uintFlag.
        // 2024-01/07-02 03:04:05.123456 becomes 08:04 in winter, 07:04 in summer.
        for (packed, expected) in [
            (0x19b244310501e240, 0x19b244810501e240),
            (0x19b3c4310501e240, 0x19b3c4710501e240),
            (0, 0),
        ] {
            let value = DateTimeValue::from_packed(packed, 6).unwrap();
            assert_eq!(zone.timestamp_key(value), Some(expected));
        }
    }

    #[test]
    fn only_timestamp_keys_require_a_valid_offset() {
        let context = |name: &str, offset_secs| {
            crate::StmtContext::for_query().with_time_zone(SessionTimeZone::Fixed {
                name: name.to_owned(),
                offset_secs,
            })
        };
        let keys = [key(FieldTypeCode::Timestamp)];
        assert_eq!(
            AggregateSettings::for_groups(&context("+05:45", 20_700), &keys)
                .unwrap()
                .time_zone,
            CivilTimeZone::fixed(20_700).unwrap()
        );
        let bad = context("+24:00", 86_400);
        let error = AggregateSettings::for_groups(&bad, &keys).err().unwrap();
        assert_eq!(error.to_mysql_error().code, 1298);
        assert!(AggregateSettings::for_groups(&bad, &[key(FieldTypeCode::LongLong)]).is_ok());
        assert!(AggregateSettings::for_groups(&bad, &[]).is_ok());
    }
}
