//! The HashAgg and StreamAgg route: binds the plan's aggregate and runs it.

use super::tiforth_routes;
use super::tiforth_sql_projection::{
    inner::ReopenRounds,
    members::{
        InputMembers, JoinPages, MemberFailure, OpenInput, OpenMembers, OpenResult, ResultMembers,
    },
    serial::SerialRun,
    tiforth_sql_push::{
        hashjoin::{JoinBelow, LoweredJoin, OpenJoin},
        host_run::{NativeRead, RunHost, RunOptions, StatementRound},
    },
    FragmentMember, MemberOutput,
};
use super::tiforth_sql_projection::{ChildChunk, ChildChunks, ChunkCap, HeldError};
use super::tiforth_tasks::SpillKind;
use super::*;
use crate::ExecError;
use arrow_array::RecordBatch;
use arrow_schema::ArrowError;
use product::Proof;
use std::num::NonZeroUsize;
use std::sync::Mutex;
use tidb_executor_internal_exec::ruv2;
use tiforth_memory::HostMemory;
use tiforth_operator::TiForthTypes;

#[path = "tiforth_input.rs"]
mod input;
#[path = "tiforth_hash_agg_run.rs"]
mod product;
#[path = "tiforth_spill.rs"]
pub(in crate::driver) mod spill_io;
#[path = "tiforth_hash_agg_binding.rs"]
mod typed;
#[cfg(test)]
pub(crate) use product::pause_next_spill_seal;

use tidb_planner_core_operator_physicalop::PhysicalHashAgg;

/// Execution settings shared by the declared and nullable aggregate binds.
#[derive(Clone, Copy)]
struct AggregateSettings {
    division_increment: u8,
    time_zone: tiforth_functions::cast::CivilTimeZone,
    /// The most groups one HashAgg result page holds: a host chunk's rows, as
    /// the native final workers fill theirs. Each page crosses from a task to
    /// the reading thread, so small pages cost a handover every few groups.
    result_page_rows: NonZeroUsize,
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
            result_page_rows: NonZeroUsize::new(ctx.executor_chunk_sizes().1)
                .unwrap_or(NonZeroUsize::MIN),
        })
    }
}

/// StreamAgg outside a Shuffle is serial: one task (`tiforth_tasks`).
const STREAM_TASKS: NonZeroUsize = NonZeroUsize::MIN;

pub(super) fn build_stream(
    plan: &PhysicalPlan,
    descriptors: &[AggFuncDesc],
    groups: &[Expression],
    child: Box<dyn Executor>,
    ctx: &crate::StmtContext,
    register: bool,
    state: &mut BuildState,
) -> Result<Box<dyn Executor>, DriverError> {
    let reopen = state.reopen_apply_inner;
    let statement = ctx.statement_memory();
    // StreamAgg consumes one native child cursor. Any parallel upstream
    // workers stay behind that cursor and its existing ordered merge.
    // The resident scalar state and the one open ordered group both use
    // the statement page account, regardless of the host spill setting.
    tiforth_routes::forget();
    let binding = if statement.allows_tiforth_page_budget() {
        let settings = AggregateSettings::for_groups(ctx, groups)?;
        typed::bind_stream(
            plan,
            descriptors,
            groups,
            child.schema(),
            child.ret_field_types(),
            ctx,
            settings,
            STREAM_TASKS,
        )?
    } else {
        tiforth_routes::note_as("R16", "budget.no_page_budget");
        None
    };
    if let Some(typed) = binding {
        state.decisions.delegated(plan, &[]);
        let boundary = Arc::<tiforth_route_stats::Boundary>::default();
        let meta = meta(ctx, plan, plan_schema(plan)?);
        let default_val = super::default_val(&meta, groups.is_empty(), descriptors);
        let executor = Box::new(SqlCountExec {
            meta,
            _default_val: default_val,
            // Go `StreamAggExec.Open`: `childResult` from the pool.
            input: AggInput::Native(AggRead::shared(
                child,
                ChildChunks::at_open(ChildChunk::Pooled),
                &statement,
                &boundary,
            )),
            join: None,
            run_statement: run_statement(ctx, reopen),
            statement,
            reader_id: only_child(plan)?.id(),
            agg_id: plan.id(),
            parent_id: plan.id(),
            stream: Some(ctx.clone()),
            result: None,
            binding: typed,
            spill: SpillKind::None,
            tasks: STREAM_TASKS,
            merge_tasks: STREAM_TASKS,
            reopened: reopen.then(ReopenedAggregate::default),
            serial: None,
            run: None,
            output_check: Default::default(),
            boundary: boundary.clone(),
        });
        return Ok(tiforth_route_stats::RouteStats::default()
            .boundary(state, &ctx.statement_memory(), plan.id(), &boundary)
            .wrap(executor));
    }
    state.decisions.native_declined(plan, "R37");
    build_agg_from_child_exec(plan, descriptors, groups, true, child, ctx, register)
}

/// What a segment its plan keeps holds of a HashAgg (#refine:#189): the
/// route's binding over its input, and the tasks and spill of the native
/// HashAgg it replaces. It holds no statement.
pub(super) struct PlannedAggregate {
    /// `None` where the binder read a value each execution supplies
    /// (`reads_execution_value`), which the binding would hold: the cut
    /// decided the segment, and each execution's lowering binds it with its
    /// own values (#refine:#189 D1).
    binding: Option<typed::TypedAggregate>,
    /// Those of the native HashAgg (`stale_tasks`).
    tasks: tiforth_tasks::TaskPlan,
    /// What the member of its segment whose rows it reads hands it
    /// (#refine:#189 C1b); `None` over its segment's native input.
    member: Option<MemberOutput>,
}

impl PlannedAggregate {
    /// Whether this execution's native HashAgg `agg` runs other tasks or
    /// another spill action than the aggregate was bound for.
    pub(super) fn stale_tasks(&self, agg: &PhysicalHashAgg, ctx: &crate::StmtContext) -> bool {
        hash_agg_tasks(agg, ctx) != self.tasks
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

    /// The output it hands a member above it in its segment, whose native
    /// executor's meta is `meta`: what a member over the native HashAgg
    /// reads. `None` where TiForth cannot declare it, or lays a result out
    /// in another way.
    pub(super) fn output(&self, meta: &ExecutorMeta) -> Option<MemberOutput> {
        let output = MemberOutput::of_input(meta.schema(), meta.ret_field_types())?;
        match &self.binding {
            Some(typed) if !output.reads(typed.bound.output_schema()) => None,
            _ => Some(output),
        }
    }
}

impl std::fmt::Debug for PlannedAggregate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlannedAggregate")
            .field("bound", &self.binding.is_some())
            .field("tasks", &self.tasks)
            .field("member", &self.member)
            .finish()
    }
}

/// The tasks and spill a TiForth HashAgg takes from the native HashAgg `agg`
/// (`tiforth_tasks`).
fn hash_agg_tasks(agg: &PhysicalHashAgg, ctx: &crate::StmtContext) -> tiforth_tasks::TaskPlan {
    let native = native_hash_agg(&agg.agg_funcs, ctx);
    let plan = tiforth_tasks::tiforth_tasks(tiforth_tasks::NativeWorkers::HashAgg {
        workers: native.workers,
        spill: native.spill(ctx),
    });
    if agg.group_by_items.is_empty() {
        plan.ungrouped()
    } else {
        plan
    }
}

fn hash_agg(plan: &PhysicalPlan) -> Result<&PhysicalHashAgg, DriverError> {
    match plan {
        PhysicalPlan::HashAgg(agg) => Ok(agg),
        _ => Err(DriverError::from(ExecError::internal(
            "a TiForth HashAgg segment has no HashAgg",
        ))),
    }
}

/// The HashAgg `agg_plan` bound for a segment its plan keeps, over any child
/// (#refine:#189, #155). `member`: the child is a member of its segment and
/// hands it this. `None` where it stays native, for the cause a check noted.
pub(super) fn plan_hash_agg(
    agg_plan: &PhysicalPlan,
    input_schema: &Schema,
    input_types: &[FieldType],
    ctx: &crate::StmtContext,
    member: Option<MemberOutput>,
) -> Result<Option<PlannedAggregate>, DriverError> {
    let agg = hash_agg(agg_plan)?;
    let planned = bind_hash_agg(agg_plan, input_schema, input_types, ctx, member)?;
    // The binder resolves its expressions as the executor does, each
    // value installed as a literal: a binding that read an execution's
    // value is not kept for the next one. GROUP_CONCAT binds its statement's
    // `group_concat_max_len` and reports a cut to it.
    let group_concat = agg
        .agg_funcs
        .iter()
        .any(|descriptor| descriptor.base.name == "group_concat");
    if !group_concat && !aggregate_reads_execution_values(agg) {
        return Ok(planned);
    }
    Ok(planned.map(|planned| PlannedAggregate {
        binding: None,
        ..planned
    }))
}

/// Whether `expression` reads a value each execution supplies: a parameter,
/// a deferred constant, or a correlated column, whose cell is the plan's.
fn reads_execution_value(expression: &Expression) -> bool {
    match expression {
        Expression::Constant(constant) => {
            constant.param_marker.is_some() || constant.deferred_expr.is_some()
        }
        Expression::CorrelatedColumn(_) => true,
        Expression::ScalarFunction(function) => function.args.iter().any(reads_execution_value),
        _ => false,
    }
}

/// Whether a HashAgg binder reads an execution's value of `agg`: in an
/// aggregate argument, an aggregate's ORDER BY item or a group item. A
/// COUNT's constant argument binds by its nullness, every other one as an
/// input column of its value (`typed::InputValues`).
fn aggregate_reads_execution_values(agg: &PhysicalHashAgg) -> bool {
    agg.group_by_items.iter().any(reads_execution_value)
        || agg.agg_funcs.iter().any(|descriptor| {
            descriptor.base.args.iter().any(reads_execution_value)
                || descriptor
                    .order_by_items
                    .iter()
                    .any(|item| reads_execution_value(&item.expr))
        })
}

/// [`plan_hash_agg`]'s binding, over the values the plan holds now.
fn bind_hash_agg(
    agg_plan: &PhysicalPlan,
    input_schema: &Schema,
    input_types: &[FieldType],
    ctx: &crate::StmtContext,
    member: Option<MemberOutput>,
) -> Result<Option<PlannedAggregate>, DriverError> {
    let agg = hash_agg(agg_plan)?;
    // The route takes its position under the statement's page budget when
    // the native aggregate registers no spill action there, when it has no
    // grouping keys (`TaskPlan::ungrouped`), or when it runs the TiForth
    // spill route for that action. Without a spill the route runs resident
    // and the hard limit applies as natively (CANCEL 8175, LOG runs on).
    if !ctx.statement_memory().allows_tiforth_page_budget() {
        return Ok(tiforth_routes::decline_as("R16", "budget.no_page_budget"));
    }
    let settings = AggregateSettings::for_groups(ctx, &agg.group_by_items)?;
    let tasks = hash_agg_tasks(agg, ctx);
    let binding = typed::bind(
        agg_plan,
        agg,
        input_schema,
        input_types,
        member.as_ref(),
        ctx,
        settings,
        product::hash_agg_shape(tasks),
    )?;
    Ok(binding.map(|binding| PlannedAggregate {
        binding: Some(binding),
        tasks,
        member,
    }))
}

/// What a HashAgg segment reads: its built native input, or the join it
/// starts with.
pub(super) enum SegmentInput<'a> {
    Native(Box<dyn Executor>),
    Join(LoweredJoin<'a>),
}

/// The executor of a HashAgg segment over `input`: rooted at `owner`, which
/// is `agg_plan` or the top one of `above`, the segment's members over it,
/// for an execution of `ctx`'s statement. `members`: those below the
/// aggregate and above `input`, the top one first. `chain_cut`: why the
/// segment chained no further, for its receipt. `reopen`: it is an Apply's
/// inner side; over a native input, `ctx` is scoped to its round.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower(
    agg_plan: &PhysicalPlan,
    owner: &PhysicalPlan,
    planned: &PlannedAggregate,
    above: &[FragmentMember<'_>],
    members: &[FragmentMember<'_>],
    chain_cut: Option<&'static str>,
    input: SegmentInput<'_>,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    reopen: bool,
) -> Result<Box<dyn Executor>, DriverError> {
    let agg = hash_agg(agg_plan)?;
    let statement = ctx.statement_memory();
    let native = native_hash_agg(&agg.agg_funcs, ctx);
    let tasks = planned.tasks;
    let input_plan = only_child(agg_plan)?;
    // An aggregate that reads an execution's values binds with this
    // execution's, once, as the cut bound it to decide the segment.
    let binding = match &planned.binding {
        Some(binding) => binding.clone(),
        None => {
            let input = meta(
                ctx,
                input_plan,
                super::tiforth_segments::executor_schema(input_plan)?,
            );
            bind_hash_agg(
                agg_plan,
                input.schema(),
                input.ret_field_types(),
                ctx,
                planned.member.clone(),
            )?
            .and_then(|planned| planned.binding)
            .ok_or_else(|| {
                DriverError::from(ExecError::internal(
                    "a TiForth HashAgg that reads a parameter no longer binds for this execution",
                ))
            })?
        }
    };
    let boundary = Arc::<tiforth_route_stats::Boundary>::default();
    let mut route = tiforth_route_stats::RouteStats::default();
    let (child, join_plans, join, run_statement) = match input {
        SegmentInput::Native(child) => (child, Vec::new(), None, run_statement(ctx, reopen)),
        SegmentInput::Join(join) => {
            // The run's scope is that of the join's readers.
            let scoped = ctx.clone().with_coprocessor_worker_scope();
            let mut plans = vec![join.plan];
            plans.extend(join.side_plans());
            let (join, with_join) = JoinBelow::lower(join, &scoped, state, &boundary, route)?;
            route = with_join;
            let reader = join.member().reader();
            (reader, plans, Some(join), scoped.statement_memory())
        }
    };
    let agg_schema = plan_schema(agg_plan)?;
    // The replaced HashAgg's, now that the route is built.
    let agg_meta = meta(ctx, agg_plan, agg_schema);
    let default_val = super::default_val(&agg_meta, agg.group_by_items.is_empty(), &agg.agg_funcs);
    let input_tasks = planned.input_tasks();
    let mut result = None;
    if !above.is_empty() {
        let (members, with_members) = ResultMembers::lower(
            above,
            agg_plan,
            planned.result_tasks(),
            agg_meta.clone(),
            binding.decimal_output_scales.clone(),
            ctx,
            state,
            &boundary,
            route,
        )?;
        route = with_members;
        result = Some(members);
    }
    let owner_meta = match &result {
        Some(result) => result.meta().clone(),
        None => agg_meta,
    };
    let input = if !members.is_empty() {
        let (members, with_members) = match &join {
            Some(join) => {
                InputMembers::over_join(members, join.member(), ctx, state, &boundary, route)?
            }
            None => InputMembers::lower(members, child, input_tasks, ctx, state, &boundary, route)?,
        };
        route = with_members;
        AggInput::Members(members, native.workers)
    } else {
        let chunks = hash_agg_chunks(native.workers, &owner_meta);
        AggInput::Native(AggRead::shared(child, chunks, &statement, &boundary))
    };
    let exec = SqlCountExec {
        input,
        join,
        meta: owner_meta,
        _default_val: default_val,
        run_statement,
        statement,
        reader_id: input_plan.id(),
        agg_id: agg_plan.id(),
        parent_id: owner.id(),
        stream: None,
        result,
        binding,
        spill: tasks.spill,
        tasks: input_tasks,
        merge_tasks: planned.result_tasks(),
        reopened: reopen.then(ReopenedAggregate::default),
        serial: None,
        run: None,
        output_check: Default::default(),
        boundary: boundary.clone(),
    };
    let mut executor: Box<dyn Executor> = Box::new(exec);
    // The native HashAgg's worker stats, when it would run parallel (#17).
    route = route
        .hash_agg_workers(state, agg_plan.id(), native.workers)
        .boundary(state, &ctx.statement_memory(), owner.id(), &boundary);
    executor = route.wrap(executor);
    let folded: Vec<&PhysicalPlan> = above
        .iter()
        .map(|(plan, _)| *plan)
        .chain([agg_plan])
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

struct Run {
    proof: Arc<Proof>,
    // Several tasks: their run, joined before the input is released and the
    // spill service closes. One task runs in `SqlCountExec::serial`.
    round: Option<StatementRound>,
    input: RunInput,
    // The rows of the join below, until they ended (`SqlCountExec::join`).
    join: Option<Arc<JoinPages>>,
    // What the segment's members report of a failure.
    failures: Arc<[MemberFailure]>,
    spill: Option<product::Spill>,
    // The segment's members above the aggregate (`SqlCountExec::result`).
    result: Option<OpenResult>,
    finished: bool,
    // A StreamAgg's.
    held: HeldError,
}

impl Drop for Run {
    fn drop(&mut self) {
        // No step of the run can be running after the producer joins.
        drop(self.round.take());
        self.result = None;
        self.input.release();
    }
}

/// What the aggregate reads: its segment's native input, or its join's rows
/// (`SqlCountExec::join`), of which these hold the native HashAgg's chunks.
enum AggInput {
    /// Its own native child.
    Native(Arc<Mutex<AggRead>>),
    /// Through its segment's members below it, its input pipes
    /// (#refine:#189 C1b); and the workers of the native HashAgg.
    Members(InputMembers, Option<(usize, usize)>),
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
    chunk_tracker: Option<Arc<tidb_memory::Tracker>>,
    // The RU input meter of the Next that is waiting for these rows.
    next_io: Option<Arc<ruv2::NextIoAcc>>,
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
            chunk_tracker: None,
            next_io: None,
            read_failed: false,
        }))
    }

    /// Release the run's input chunk and its charge.
    fn release(&mut self) {
        self.input = None;
        self.chunk = None;
        self.next_io = None;
        if let Some(tracker) = self.chunk_tracker.take() {
            tracker.replace_bytes_used(0);
        }
    }
}

impl NativeRead for AggRead {
    fn read(&mut self) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        let _next_io = ruv2::with_next_io_acc(self.next_io.clone());
        let chunk = self.chunk.as_mut().expect("an open aggregate input");
        let tracker = self
            .chunk_tracker
            .as_ref()
            .expect("an open aggregate input");
        let before = chunk.memory_usage();
        chunk.reset();
        let fetched = self.reader.next(chunk);
        tracker.consume(chunk.memory_usage() - before);
        self.read_failed = fetched.is_err();
        fetched?;
        self.statement
            .check()
            .map_err(|stop| ExecError::Mysql(stop.to_mysql_error()))?;
        if chunk.num_rows() == 0 {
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

/// The SQL session thread's statement with its own coprocessor scope, so
/// stopping the run cancels no other executor's requests.
fn run_statement(ctx: &crate::StmtContext, shares_reader_scope: bool) -> crate::StatementMemory {
    if shares_reader_scope {
        ctx.statement_memory()
    } else {
        ctx.clone()
            .with_coprocessor_worker_scope()
            .statement_memory()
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
    if let Some(error) = product::native_error(&error) {
        return error;
    }
    if members.is_empty() {
        return diagnostic(statement, error);
    }
    MemberFailure::of(members, statement, error)
}

impl Run {
    /// The next rows of the result, at most `limit`. `serial`: the run of
    /// one task. `next_io`: the RU input meter of the native HashAgg's Next,
    /// which waits for its child's rows.
    fn next_page(
        &mut self,
        serial: &mut Option<SerialRun>,
        statement: &crate::StatementMemory,
        limit: NonZeroUsize,
        next_io: Option<Arc<ruv2::NextIoAcc>>,
    ) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        if self.finished {
            return Ok(None);
        }
        match (&mut self.input, &self.join) {
            (RunInput::Members(input), _) => input.members.begin_next(next_io),
            (RunInput::Native(_), Some(join)) => join.begin_next(next_io),
            (RunInput::Native(reader), None) => lock_input(reader).next_io = next_io,
        }
        let rows = limit.get();
        let taken = match (&mut self.round, serial) {
            (Some(round), _) => round.take(rows)?,
            (None, Some(serial)) => serial.take(
                rows,
                || self.input.read(),
                |error| producer_error(statement, error, &self.failures),
            )?,
            (None, None) => return Err(ExecError::internal("TiForth aggregate is not open")),
        };
        // A HashAgg hands up rows once its input has ended.
        if let Some(join) = self.join.take() {
            join.end();
        }
        if let RunInput::Members(input) = &mut self.input {
            input.members.end();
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

#[derive(Default)]
struct ReopenedAggregate {
    rounds: ReopenRounds,
    // The statement retains attached trackers even after all bytes are
    // refunded. Keep one for this worker's native input chunk.
    chunk_tracker: Option<Arc<tidb_memory::Tracker>>,
}

struct SqlCountExec {
    meta: ExecutorMeta,
    input: AggInput,
    /// The join the segment starts with, whose rows the aggregate, or the
    /// members below it, read in its run.
    join: Option<JoinBelow>,
    statement: crate::StatementMemory,
    run_statement: crate::StatementMemory,
    reader_id: i32,
    agg_id: i32,
    parent_id: i32,
    /// A StreamAgg, with the statement whose conditions it reports.
    stream: Option<crate::StmtContext>,
    /// The segment's members above the aggregate, its result pipes, whose
    /// top one is this executor's plan node.
    result: Option<ResultMembers>,
    binding: typed::TypedAggregate,
    /// The TiForth counterpart of the native spill action (`tiforth_tasks`).
    spill: SpillKind,
    /// The aggregate's input tasks: the native partial workers.
    tasks: NonZeroUsize,
    /// Its merge tasks: the native final workers.
    merge_tasks: NonZeroUsize,
    reopened: Option<ReopenedAggregate>,
    /// The run of one task, for all openings. Its pages are dropped before
    /// `run` releases the input.
    serial: Option<SerialRun>,
    run: Option<Run>,
    output_check: super::tiforth_sql_projection::OutputCheck,
    /// The route's conversions in and out, which its root reports
    /// (`RouteStats::boundary`).
    boundary: Arc<tiforth_route_stats::Boundary>,
    /// The native aggregate's `DefaultVal` (`physical_builder::default_val`),
    /// taken from the pool when the route is built, as native takes it when
    /// the executor is built, and held as long. The run answers the default
    /// row itself.
    _default_val: Option<Chunk>,
}

/// Demand drives a round as it drives the native serial aggregate.
const ON_DEMAND: RunOptions = RunOptions {
    on_demand: true,
    step_events: true,
    fill: 0,
};

impl SqlCountExec {
    /// The segment's members below and above the aggregate in its trace,
    /// from the lowest up.
    fn member_ids(&self) -> String {
        let below = match &self.input {
            AggInput::Members(members, _) => Some(members.ids()),
            AggInput::Native(_) => None,
        };
        let above = self.result.as_ref().map(ResultMembers::ids);
        let join = self.join.as_ref().map(JoinBelow::ids);
        join.as_deref()
            .into_iter()
            .chain(below)
            .chain(above)
            .map(|ids| format!(" {ids}"))
            .collect()
    }

    /// Whether one task runs the whole aggregate over a native input: on the
    /// thread that calls Next, as a native serial aggregate does.
    fn is_serial(&self) -> bool {
        self.join.is_none()
            && self.spill != SpillKind::Spilling
            && self.binding.bound.tasks() == (NonZeroUsize::MIN, NonZeroUsize::MIN)
    }

    /// Runs `stages` over the opened input of `self.run`: as the producer of
    /// `round`, over the rows of `joined` if the segment starts with a join,
    /// or without a round in the thread that calls Next. Nothing is read
    /// before the first Next.
    fn start(
        &mut self,
        stages: Result<product::Stages, ArrowError>,
        memory: HostMemory,
        round: Option<(StatementRound, RunHost)>,
        joined: Option<OpenJoin>,
    ) -> Result<(), ExecError> {
        let run = self.run.as_mut().expect("the run of this opening");
        let failures = run.failures.clone();
        let failed = |error| producer_error(&self.statement, error, &failures);
        let stages = stages.map_err(failed)?;
        let Some((round, host)) = round else {
            let serial = self
                .serial
                .get_or_insert_with(|| SerialRun::new("statement aggregate", &self.statement));
            return serial
                .open(stages.breaker, stages.result, memory)
                .map_err(failed);
        };
        let input = match joined {
            Some(join) => product::RunFeed::Join(join),
            None => {
                let reader = run.input.reader();
                let source = host.input::<TiForthTypes>("statement-backed TiDB reader", reader);
                // A StreamAgg, whose groups go on as it reads, has one task
                // and no round.
                source.read_to_end();
                product::RunFeed::Native(source)
            }
        };
        let tasks = self.binding.bound.tasks();
        round.spawn(async move {
            let produced = product::produce(stages, tasks, input, memory, &host).await;
            host.join().await;
            produced.map_err(|error| producer_error(host.statement(), error, &failures))
        });
        run.round = Some(round);
        Ok(())
    }

    /// Joins and closes what a failed Open of a reopened aggregate opened;
    /// any other's owner closes it.
    fn abandon_open(&mut self) {
        if let Some(reopened) = &self.reopened {
            let _ = reopened.rounds.wait();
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
            || self.run.as_ref().is_some_and(|run| run.proof.input_empty())
    }

    fn open(&mut self) -> Result<(), ExecError> {
        if self.run.is_some() {
            self.close()?;
        }
        if let Some(reopened) = &self.reopened {
            reopened.rounds.check()?;
            self.output_check = Default::default();
        }
        let id = i64::from(self.agg_id);
        let spill = match self.spill {
            SpillKind::SerialSpill => Some(product::Spill::serial(&self.statement, id)),
            SpillKind::Spilling => Some(product::Spill::spilling(&self.statement, id, self.tasks)),
            SpillKind::None => None,
        };
        let memory = if let Some(spill) = &spill {
            tidb_tiforth_statement::bind_spill_groups(&self.statement, spill.tracker.clone())
        } else {
            // The page budget whatever the statement's temporary storage:
            // build_stream's admission, and a HashAgg position where native
            // registers no spill action (`SpillKind::None`) spills nothing
            // either, so the statement's hard limit applies to both.
            tidb_tiforth_statement::bind_page(&self.statement)
        };
        let memory = memory.map_err(|e| diagnostic(&self.statement, e))?;
        let input = input::Input::new(
            memory.clone(),
            self.binding.schema.clone(),
            self.binding.native.clone(),
        );
        let chunk_tracker = if let Some(reopened) = &mut self.reopened {
            reopened
                .chunk_tracker
                .get_or_insert_with(|| self.statement.operator_tracker(id))
                .clone()
        } else {
            self.statement.operator_tracker(id)
        };
        let is_serial = self.is_serial();
        let prepared = self
            .reopened
            .as_mut()
            .filter(|_| !is_serial)
            .map(|reopened| reopened.rounds.begin_scoped(&self.run_statement, ON_DEMAND))
            .transpose()?;
        let joined = self.join.as_mut().map_or(Ok(()), JoinBelow::open);
        let opened = joined.and_then(|()| match &mut self.input {
            AggInput::Native(reader) if self.join.is_some() => Ok(RunInput::Native(reader.clone())),
            AggInput::Native(reader) => lock_input(reader)
                .reader
                .open()
                .map(|()| RunInput::Native(reader.clone())),
            AggInput::Members(members, workers) => members.open(*workers).map(RunInput::Members),
        });
        let mut run_input = match opened {
            Ok(input) => input,
            Err(error) => {
                drop(prepared);
                self.abandon_open();
                return Err(error);
            }
        };
        if let Some(spill) = &spill {
            // Keep the Chunk's unwind-safe independent charge while its
            // tracked bytes contribute to native aggregate spill pressure.
            chunk_tracker.attach_to(&spill.tracker);
        }
        if let RunInput::Members(members) = &mut run_input {
            members.charge_chunk(chunk_tracker);
        } else if let RunInput::Native(reader) = &run_input {
            let mut reader = lock_input(reader);
            // The native reader chunk remains live while BP consumes the
            // Arrow keys. Its column capacities belong to this aggregate
            // until the run closes. It and the chunks only held are taken as
            // the native aggregate takes them at its Open (`ChildChunks`).
            let chunk = reader.chunks.take_read(reader.reader.as_ref());
            let reader = &mut *reader;
            let held = reader.chunks.take_held(reader.reader.as_ref());
            reader._held = held;
            chunk_tracker.consume(chunk.memory_usage());
            reader.input = Some(input);
            reader.read_failed = false;
            reader.chunk = Some(chunk);
            reader.chunk_tracker = Some(chunk_tracker);
        }
        let result = self
            .result
            .as_mut()
            .map(|result| result.open(Arc::default()))
            .transpose();
        let mut result = match result {
            Ok(result) => result,
            Err(error) => {
                drop(prepared);
                run_input.release();
                self.abandon_open();
                return Err(error);
            }
        };
        let proof = Arc::new(Proof::default());
        let round = prepared.or_else(|| {
            (!is_serial).then(|| {
                let round = StatementRound::open(&self.run_statement, ON_DEMAND);
                let host = round.host("tidb-tiforth-aggregate-io", 2);
                (round, host)
            })
        });
        let joined = match (&mut self.join, &round) {
            (Some(join), Some((_, host))) => Some(match &run_input {
                RunInput::Members(members) => {
                    join.feed(host, members.pages.clone(), members.lowest_meter())
                }
                RunInput::Native(_) => join.feed(host, self.binding.schema.clone(), None),
            }),
            _ => None,
        };
        let joined = match joined.transpose() {
            Ok(joined) => joined,
            Err(error) => {
                drop(round);
                run_input.release();
                self.abandon_open();
                return Err(error);
            }
        };
        // The join's own first, whose rows the members read.
        let mut failures: Vec<_> = joined.iter().flat_map(OpenJoin::failures).collect();
        let mut pipes = |members: &mut OpenMembers| {
            failures.push(members.failure());
            members.take_pipes()
        };
        let mut input_pipes = match &mut run_input {
            RunInput::Members(input) => pipes(&mut input.members),
            RunInput::Native(_) => Vec::new(),
        };
        if let Some(values) = &self.binding.values {
            input_pipes.push(Arc::new(product::ValueColumns::new(values, memory.clone())));
        }
        let (result_pipes, limits) = match &mut result {
            Some(result) => (pipes(&mut result.members), result.members.limits().to_vec()),
            None => Default::default(),
        };
        let stages = product::stages(
            &self.binding.bound,
            input_pipes,
            memory.clone(),
            spill.as_ref().map(product::Spill::binding),
            result_pipes,
            limits,
            &proof,
            &self.statement,
        );
        self.run = Some(Run {
            proof,
            round: None,
            input: run_input,
            join: joined.as_ref().map(|join| join.pages().clone()),
            failures: failures.into(),
            spill,
            result,
            finished: false,
            held: Default::default(),
        });
        if let Err(error) = self.start(stages, memory, round, joined) {
            if self.reopened.is_some() {
                let _ = self.close();
            }
            return Err(error);
        }
        if self.tasks.get() > 1 {
            sql_proof_trace!("TiForth BP aggregate={} tasks={}", self.agg_id, self.tasks);
        }
        if self.merge_tasks.get() > 1 {
            sql_proof_trace!(
                "TiForth BP aggregate={} merge_tasks={}",
                self.agg_id,
                self.merge_tasks
            );
        }
        let strategy = self.binding.bound.name();
        let (physical, trace_name, parent) = if self.stream.is_some() {
            ("StreamAgg", strategy, "stream")
        } else {
            ("HashAgg", "HashAgg", "root")
        };
        sql_proof_trace!(
            "TiForth experimental SQL {} opened reader={} aggregate={} {}={}{}",
            trace_name,
            self.reader_id,
            self.agg_id,
            parent,
            self.parent_id,
            self.member_ids()
        );
        sql_proof_trace!(
            "TiForth BP aggregate_strategy={} physical={} aggregate={}",
            strategy,
            physical,
            self.agg_id
        );
        Ok(())
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        req.reset();
        let limit = NonZeroUsize::new(req.required_rows().max(1)).unwrap();
        let run = self
            .run
            .as_mut()
            .ok_or_else(|| ExecError::internal("TiForth aggregate is not open"))?;
        let (serial, statement) = (&mut self.serial, &self.statement);
        if let (Some(result), Some(mut open)) = (&self.result, run.result.take()) {
            let take = |limit, next_io| run.next_page(serial, statement, limit, next_io);
            let filled = result.next(&mut open, req, take, || false);
            run.result = Some(open);
            return filled;
        }
        let write = |req: &mut Chunk, page: &RecordBatch| {
            super::tiforth_sql_projection::write_page(
                page,
                0..page.num_rows(),
                super::tiforth_sql_projection::PageOutput::aggregate(
                    &self.binding.declared_output,
                    &self.binding.decimal_output_scales,
                ),
                self.meta.ret_field_types(),
                req,
                &self.output_check,
                &self.boundary,
            )
        };
        // Every kind at every task count fills the caller's demand until
        // EOF, as native does: serial HashAgg (spilling or not) and
        // StreamAgg fill it, and native parallel HashAgg answers each Next
        // with a final worker's chunk filled to the max chunk size, while
        // TiForth's result pages are 32 rows. BP can emit a shorter page
        // between groups.
        let Some(ctx) = &self.stream else {
            let read = |demand| {
                run.next_page(serial, statement, demand, ruv2::current_next_io_acc())
            };
            return fill_aggregate_chunk(req, limit, read, write);
        };
        run.held.release(ctx);
        // The conditions reported before the read that failed.
        let mut failed = None;
        let read = |demand| {
            let reported = ctx.warning_count();
            run.next_page(serial, statement, demand, ruv2::current_next_io_acc())
                .inspect_err(|_| failed = Some(reported))
        };
        let mut result = fill_aggregate_chunk(req, limit, read, write);
        if let Err(error) = result {
            // The groups before the failing one go out first (`HeldError`).
            result = match failed {
                Some(reported) => {
                    let read_failed = match &run.input {
                        RunInput::Native(reader) => lock_input(reader).read_failed,
                        RunInput::Members(input) => input.members.read_failed(),
                    };
                    let rows = req.num_rows();
                    run.held
                        .hold(error, rows, reported, read_failed, statement, ctx)
                }
                None => Err(error),
            };
            run.finished = result.is_err();
        }
        sql_proof_trace!(
            "TiForth BP stream aggregate={} requested={} rows={}",
            self.agg_id,
            limit,
            req.num_rows()
        );
        result
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if self.reopened.is_some() && self.run.is_none() {
            return Ok(());
        }
        let mut joined = Ok(());
        if let Some(serial) = &mut self.serial {
            serial.close();
        }
        if let Some(mut run) = self.run.take() {
            drop(run.round.take());
            if let Some(reopened) = &self.reopened {
                joined = reopened.rounds.wait();
            }
            run.result = None;
            run.input.release();
            if run.spill.is_some() {
                if let Some(chunk) = self
                    .reopened
                    .as_ref()
                    .and_then(|reopened| reopened.chunk_tracker.as_ref())
                {
                    chunk.attach_to(self.statement.stmt_tracker());
                }
            }
            let (merges, outputs) = {
                use std::sync::atomic::Ordering;
                (
                    run.proof.merges.load(Ordering::Relaxed),
                    run.proof.output_calls.load(Ordering::Relaxed),
                )
            };
            sql_proof_trace!(
                "TiForth BP aggregate={} merges={} output_calls={}",
                self.agg_id,
                merges,
                outputs
            );
            if let Some(spill) = run.spill.take() {
                // The SELECT driver and connection worker close this native
                // pull terminal before retiring the original disk-account tree.
                let (requests, writes, reads, peak, live) = spill.close();
                sql_proof_trace!(
                    "TiForth BP native spill aggregate={} kind={} requests={requests} writes={writes} reads={reads} peak={peak} live={live} memory_peak={} memory_after={}",
                    self.agg_id,
                    spill.kind(),
                    spill.tracker.max_consumed(),
                    spill.tracker.bytes_consumed(),
                );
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
