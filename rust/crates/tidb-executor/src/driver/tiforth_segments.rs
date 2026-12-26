//! Plan-time TiForth segments (#refine:#189).
//!
//! Where `physical_optimize` ends, the [`Segmenter`] of the statement that
//! planned a plan plans its TiForth calls and cuts it: once for every
//! execution of the plan, it decides which Selection, Projection, Limit,
//! HashAgg and HashJoin nodes TiForth runs, chains them into segments, binds
//! each segment and marks every node it decides ([`TiForthMark`]). A host
//! node is marked [`TiForthMark::Host`]. Window and StreamAgg are still
//! routed while the executor is built, and stay unmarked, as every other
//! operator with no TiForth form does. The executor builds a segment root by
//! lowering its segment ([`lower`]): once per execution, for its memory,
//! values and correlated cells; it builds no member.
//!
//! The cut makes two passes over the plan, its CTE parts and its Shuffle
//! data sources included. Going down, it gives each node its [`Context`]:
//! below a Shuffle, pulled from the shared CPU pool, opened again while an
//! ancestor runs (an Apply's inner side, an index join's inner side, a
//! recursive CTE's recursive part). Going up, it checks each
//! Selection, Projection, Limit and HashAgg against the statement's switch
//! and role ([`StatementRole`]), then against its context, then binds it
//! over its child's plan schema with the route's binder; a node that fails
//! a check runs natively, with the reason and cause the check noted
//! ([`tiforth_routes::noted`]). A bound node joins its child's segment when
//! its child is bound, else it starts a segment that reads its child
//! natively. A segment is one fragment: a chain of Selections, Projections,
//! Limits and at most one HashAgg, each bound over the output of the one
//! below it. The members below the HashAgg are its input pipes, those above
//! it its result pipes. A member that cannot join the chain below it starts
//! its own segment over that one and records why ([`CHAIN_CUTS`]). A
//! HashJoin starts a segment over its two children's output (#refine:#202)
//! and is decided before them: one TiForth runs reads both on its own lane,
//! and so decides their [`Context`]. A child's segment of Selections and
//! Projections alone then joins the HashJoin's, which binds again over what
//! they declare: they are that side's first pipes, on its tasks. The members
//! above it in the chain are its result pipes, on its probe tasks, up to the
//! segment's HashAgg.
//!
//! A segment holds no statement: it keeps the bound members, the correlated
//! columns and parameters they read as slots (D1), and the inputs the cut
//! read ([`CutInputs`], D2). Each execution's values, memory, trackers and
//! correlated cells are the lowering's. Before each execution
//! ([`refresh`]) the inputs are read again, and a plan whose cut read other
//! inputs is cut again, in place, for that execution.

#[cfg(feature = "tiforth")]
use super::tiforth_routes::OrDecline;
#[cfg(feature = "tiforth")]
use super::tiforth_sql_projection::hashjoin::binding::{self as join_binding, PlannedJoin};
use super::*;
#[cfg(feature = "tiforth")]
use tidb_planner_core_operator_physicalop::{TiForthCut, TiForthMark, TiForthSegment};

/// The segmenter of one statement's plan: `role` is what the statement runs
/// the plan as.
#[cfg_attr(not(feature = "tiforth"), allow(dead_code))]
pub(crate) struct Segmenter<'a> {
    ctx: &'a crate::StmtContext,
    role: StatementRole,
}

impl<'a> Segmenter<'a> {
    pub(crate) fn new(ctx: &'a crate::StmtContext, role: StatementRole) -> Self {
        Self { ctx, role }
    }
}

impl tidb_planner_core_operator_physicalop::TiForthSegmenter for Segmenter<'_> {
    /// The calls are planned first (#refine:#177): a binder reads each
    /// call's plan. The plan is then cut before the execution that planned
    /// it plans its calls over parameters ([`Planning::Optimized`]).
    fn cut(&self, plan: &mut PhysicalPlan) -> Result<(), tidb_planner_core_base::PlanError> {
        tidb_planner::optimize::plan_tiforth_calls(plan);
        #[cfg(feature = "tiforth")]
        cut(plan, self.ctx, self.role, Planning::Optimized)
            .map_err(super::super::planner_bridge::driver_error_to_plan)?;
        Ok(())
    }
}

/// The execution about to run `plan` reads the inputs its cut read again
/// (D2); where they differ, `plan` is cut again, in place, for it. A DML
/// root's source is the plan its read was cut as. Runs once per execution,
/// once the execution has planned its calls over parameters
/// (`plan_tiforth_calls_for_execution`). A plan no cut marked is left
/// alone.
#[cfg(feature = "tiforth")]
pub(super) fn refresh(
    plan: &mut PhysicalPlan,
    ctx: &crate::StmtContext,
) -> Result<(), DriverError> {
    if let PhysicalPlan::Dml(dml) = plan {
        return match dml.select_plan.as_deref_mut() {
            Some(source) => refresh(source, ctx),
            None => Ok(()),
        };
    }
    let mut cuts = Vec::new();
    collect_cuts(plan, &mut cuts);
    let Some(first) = cuts.first() else {
        return Ok(());
    };
    let role = first.role;
    let current = CutInputs::of(plan, ctx, role, Planning::Execution);
    let stale = cuts.iter().any(|cut| **cut != current) || stale_tasks(plan, ctx)?;
    if stale {
        #[cfg(test)]
        EXECUTION_CUTS.set(EXECUTION_CUTS.get() + 1);
        cut(plan, ctx, role, Planning::Execution)?;
    }
    Ok(())
}

/// How often [`refresh`] cut a plan again on this thread.
#[cfg(all(test, feature = "tiforth"))]
thread_local!(pub(super) static EXECUTION_CUTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

/// While it lives, this thread's cuts keep every HashJoin native: what runs
/// below a native join is tested with it, as a join the cut declines leaves
/// it.
#[cfg(all(test, feature = "tiforth"))]
pub(super) struct NativeJoins(());

#[cfg(all(test, feature = "tiforth"))]
thread_local!(static NATIVE_JOINS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

#[cfg(all(test, feature = "tiforth"))]
impl NativeJoins {
    pub(super) fn keep() -> Self {
        NATIVE_JOINS.set(NATIVE_JOINS.get() + 1);
        Self(())
    }
}

#[cfg(all(test, feature = "tiforth"))]
impl Drop for NativeJoins {
    fn drop(&mut self) {
        NATIVE_JOINS.set(NATIVE_JOINS.get() - 1);
    }
}

/// The cut inputs of every node of `plan` a cut marked.
#[cfg(feature = "tiforth")]
fn collect_cuts<'p>(plan: &'p PhysicalPlan, cuts: &mut Vec<&'p CutInputs>) {
    if let Some(cut) = plan.base().tiforth.cut() {
        if let Some(inputs) = cut.as_any().downcast_ref::<CutInputs>() {
            if !cuts.iter().any(|seen| std::ptr::eq(*seen, inputs)) {
                cuts.push(inputs);
            }
        }
    }
    for part in parts(plan) {
        collect_cuts(part, cuts);
    }
}

/// The plans `plan` runs below it: its children, a CTE's seed and
/// recursive parts, and a Shuffle receiver's data source.
#[cfg(feature = "tiforth")]
fn parts(plan: &PhysicalPlan) -> Vec<&PhysicalPlan> {
    let mut parts: Vec<&PhysicalPlan> = plan.children().iter().collect();
    match plan {
        PhysicalPlan::CTE(cte) => {
            parts.push(&cte.seed_plan);
            parts.extend(cte.recur_plan.as_deref());
        }
        PhysicalPlan::ShuffleReceiver(receiver) => parts.push(&receiver.data_source),
        _ => {}
    }
    parts
}

/// Whether a segment of `plan` was bound for other tasks than this
/// execution's native executors would run (D2: the task counts are in the
/// snapshot, the inputs that decide them are read at lowering).
#[cfg(feature = "tiforth")]
fn stale_tasks(plan: &PhysicalPlan, ctx: &crate::StmtContext) -> Result<bool, DriverError> {
    if let TiForthMark::Root(segment) = &plan.base().tiforth {
        if let Some(segment) = segment.as_any().downcast_ref::<Segment>() {
            if segment.stale_tasks(plan, ctx)? {
                return Ok(true);
            }
        }
    }
    for part in parts(plan) {
        if stale_tasks(part, ctx)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// When a cut is made.
#[cfg(feature = "tiforth")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Planning {
    /// Where `physical_optimize` ends. A call over a parameter or a deferred
    /// constant is not planned yet, so a plan with one is not bound here: its
    /// capable nodes stay undecided, and the execution's refresh cuts it once.
    Optimized,
    /// For the execution about to run the plan, its calls planned for its
    /// parameters' types (#refine:#172).
    Execution,
}

/// The inputs a cut read that change which nodes TiForth runs or how they
/// are bound: the snapshot every node a cut decides holds, compared with
/// the execution's before it runs (D2). The plan cache key is unchanged.
///
/// Survey §7 R8, item by item:
///
/// | Input | Column | Why |
/// |---|---|---|
/// | TiForth switch (the statement's snapshot, `StatementMemory::tiforth_enabled`) | snapshot | Off marks every node native. |
/// | statement role | snapshot | It decides which operators the policy admits; a plan is always run in the role that planned it. |
/// | `tidb_projection_concurrency`, `tidb_hashagg_*_concurrency` | snapshot | They decide the native workers, hence each pipeline's tasks. |
/// | `tidb_enable_parallel_hashagg_spill`, `tidb_track_aggregate_memory_usage` | snapshot | They decide the native HashAgg's spill action: whether it routes (R31) and the bound aggregate's shape. |
/// | `tidb_enable_tmp_storage_on_oom` | snapshot | It decides the same spill action; the spill store itself is the lowering's. |
/// | `tidb_max_chunk_size` | execution | Chunk sizes are the lowering's; the Projection tasks it decides, and a recursive CTE entry's serial Projection, are compared ([`Segment::stale_tasks`], `recursive_entries`). |
/// | `tidb_enable_vectorized_expression` | execution | The native executors read it per build; the lowering sets each bound expression's evaluation mode. |
/// | `div_precision_increment` | snapshot | The HashAgg binding computes AVG's division with it; bound result types stay the plan's (README v2 item 7). |
/// | session function capabilities (user variables, digest lookup) | snapshot | A call needing an absent service does not bind. |
/// | page budget (the statement not registered with the memory arbitrator) | snapshot | Without it a route takes no page (R16). |
/// | memory quota | snapshot | Below the default quota no Projection folds over a key-only COUNT. |
/// | statement settings TiForth evaluates under | snapshot | Settings TiForth cannot take keep every node native. |
/// | `tidb_hash_join_v2` | snapshot | It decides which HashJoin child the shared pool pulls (R12). |
/// | chunk RPC (`tikv-client.enable-chunk-rpc`) | snapshot | Off, no route reads pages (R16). |
/// | COUNT route test mode | snapshot | It refuses the HashAgg route (R31). |
/// | parameter and deferred constant types, whether each value is NULL, and whether an error text can name it | snapshot | A call over one binds once per set of these (#refine:#172), and only a value its type holds binds. The text names each execution's own value (`with_parameter_values`). |
/// | session time zone | snapshot | TiForth binds a HashAgg's TIMESTAMP keys in it (`HashAgg::bind`); the key-only COUNT binds when it opens, in the execution's. |
#[cfg(feature = "tiforth")]
#[derive(Debug, PartialEq)]
pub(super) struct CutInputs {
    switch: bool,
    role: StatementRole,
    projection_concurrency: usize,
    hash_agg_concurrency: (usize, usize),
    parallel_hash_agg_spill: bool,
    track_aggregate_memory: bool,
    tmp_storage_on_oom: bool,
    div_precision_increment: u32,
    capabilities: tiforth_functions::scalar::SessionCapabilities,
    page_budget: bool,
    default_quota: bool,
    statement_settings: bool,
    hash_join_v2: bool,
    chunk_rpc: bool,
    count_mode: tiforth_sql_count::Mode,
    time_zone: tidb_datatype::SessionTimeZone,
    /// Each recursive CTE entry's Projection, by its CTE node's plan id, and
    /// the workers its native ProjectionExec runs: a serial one qualifies.
    recursive_entries: Vec<(i32, usize)>,
    /// How each parameter and deferred constant binds
    /// (`tiforth_binding::parameter_types`); `None` before the execution
    /// that planned the plan planned its calls over them.
    parameters: Option<Vec<tidb_expr::tiforth_binding::BoundParameter>>,
    /// Parameters bind as literals: the plan is not cached (Go
    /// `SetSkipPlanCache`), so its planning is this execution's.
    literal_parameters: bool,
}

#[cfg(feature = "tiforth")]
impl CutInputs {
    fn of(
        plan: &PhysicalPlan,
        ctx: &crate::StmtContext,
        role: StatementRole,
        planning: Planning,
    ) -> Self {
        let gates = native_hash_agg(&[], ctx).gates;
        let mut parameters = Vec::new();
        collect_parameter_types(plan, &mut parameters);
        let has_parameters = !parameters.is_empty();
        let quota = ctx.statement_memory().quota();
        let mut recursive_entries = Vec::new();
        collect_recursive_entries(plan, ctx, role, &mut false, &mut recursive_entries);
        Self {
            switch: ctx.tiforth_enabled() && !row_executor_trace::native_fixture(ctx),
            role,
            projection_concurrency: ctx.projection_concurrency(),
            hash_agg_concurrency: ctx.hashagg_concurrency(),
            parallel_hash_agg_spill: gates.enable_parallel_hashagg_spill,
            track_aggregate_memory: gates.track_aggregate_memory_usage,
            tmp_storage_on_oom: ctx.statement_memory().tmp_storage_on_oom(),
            div_precision_increment: ctx.div_precision_increment(),
            capabilities: tiforth_sql_projection::session_capabilities(ctx),
            page_budget: ctx.statement_memory().allows_tiforth_page_budget(),
            default_quota: quota <= 0 || quota >= tidb_memory::DEF_MEM_QUOTA_QUERY,
            statement_settings: tiforth_sql_projection::statement_settings_valid(ctx),
            hash_join_v2: tidb_planner::stmt_ctx::PlannerStmtCtx::optimizer_cost_env(ctx)
                .session
                .use_hash_join_v2,
            chunk_rpc: tidb_config::tikvcfg::get_global_config()
                .tikv_client
                .enable_chunk_rpc,
            count_mode: tiforth_sql_count::mode(),
            time_zone: ctx.session_zone(),
            recursive_entries,
            parameters: (planning == Planning::Execution || !has_parameters).then_some(parameters),
            literal_parameters: has_parameters && ctx.skip_plan_cache(),
        }
    }
}

#[cfg(feature = "tiforth")]
impl TiForthCut for CutInputs {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The types the parameters and deferred constants of `plan`'s Projections,
/// Selections and HashJoins bind with, its CTE parts' and Shuffle data
/// sources' included.
#[cfg(feature = "tiforth")]
fn collect_parameter_types(
    plan: &PhysicalPlan,
    types: &mut Vec<tidb_expr::tiforth_binding::BoundParameter>,
) {
    match plan {
        PhysicalPlan::Projection(projection) => {
            tidb_expr::tiforth_binding::parameter_types(&projection.exprs, types);
        }
        PhysicalPlan::Selection(selection) => {
            tidb_expr::tiforth_binding::parameter_types(&selection.conditions, types);
        }
        PhysicalPlan::HashJoin(join) => {
            for conditions in PlannedJoin::condition_lists(join) {
                tidb_expr::tiforth_binding::parameter_types(conditions, types);
            }
        }
        _ => {}
    }
    for part in parts(plan) {
        collect_parameter_types(part, types);
    }
}

/// The workers of each recursive CTE entry's Projection in `plan`, as the
/// cut decides them: in the order the cut visits the plan, serial once a
/// Lock is entered (`Cutter::workers_allowed`).
#[cfg(feature = "tiforth")]
fn collect_recursive_entries(
    plan: &PhysicalPlan,
    ctx: &crate::StmtContext,
    role: StatementRole,
    locked: &mut bool,
    entries: &mut Vec<(i32, usize)>,
) {
    if matches!(plan, PhysicalPlan::Lock(_)) {
        *locked = true;
    }
    match plan {
        PhysicalPlan::CTE(cte) => {
            collect_recursive_entries(&cte.seed_plan, ctx, role, locked, entries);
            if let Some(recursive) = cte.recur_plan.as_deref() {
                if matches!(recursive, PhysicalPlan::Projection(_)) {
                    let allowed = role.projection_workers() && !*locked;
                    let workers =
                        projection_workers(recursive, ctx.executor_chunk_sizes().1, ctx, allowed);
                    entries.push((plan.id(), workers));
                }
                collect_recursive_entries(recursive, ctx, role, locked, entries);
            }
        }
        PhysicalPlan::ShuffleReceiver(receiver) => {
            collect_recursive_entries(&receiver.data_source, ctx, role, locked, entries);
        }
        _ => {}
    }
    for child in plan.children() {
        collect_recursive_entries(child, ctx, role, locked, entries);
    }
}

/// Cuts `plan` for a statement running it in `role`, replacing every mark
/// a cut set before.
#[cfg(feature = "tiforth")]
fn cut(
    plan: &mut PhysicalPlan,
    ctx: &crate::StmtContext,
    role: StatementRole,
    planning: Planning,
) -> Result<(), DriverError> {
    cut_in(plan, ctx, role, planning, Context::root())
}

/// Cuts `plan` as an Apply's inner side: what the cut of a whole plan
/// decides for it below the Apply. For a test that builds the inner side
/// alone.
#[cfg(all(test, feature = "tiforth"))]
pub(super) fn cut_as_apply_inner(
    plan: &mut PhysicalPlan,
    ctx: &crate::StmtContext,
) -> Result<(), DriverError> {
    let inner = Context {
        reopen: Some(Reopen::ApplyInner),
        ..Context::root()
    };
    cut_in(plan, ctx, StatementRole::Query, Planning::Execution, inner)
}

/// [`cut`] of a plan run in `context`.
#[cfg(feature = "tiforth")]
fn cut_in(
    plan: &mut PhysicalPlan,
    ctx: &crate::StmtContext,
    role: StatementRole,
    planning: Planning,
    context: Context,
) -> Result<(), DriverError> {
    let inputs = Arc::new(CutInputs::of(plan, ctx, role, planning));
    let cutter = Cutter {
        ctx,
        callers: tiforth_cte::caller_paths(plan, ctx),
        cut: inputs.clone(),
        deferred: inputs.parameters.is_none(),
        inputs,
        locked: std::cell::Cell::new(false),
    };
    cutter.visit_closed(plan, context)
}

/// Where a node runs, as the plan above it decides.
#[cfg(feature = "tiforth")]
#[derive(Clone, Copy)]
struct Context {
    /// Below a Shuffle's workers or data sources: each runs on its own
    /// threads, one copy per worker (R12 `edge.shuffle`).
    shuffle: bool,
    /// Pulled from the shared CPU pool, below the V2 HashJoin's probe side
    /// (R12 `edge.shared_pool`; bp-framework-contracts *Thread rules*). The
    /// probe side keeps its nodes when it only reads leaf readers through
    /// operators that never submit to the pool (`reads_only_leaf_readers`).
    pool: bool,
    /// A HashAgg or a HashJoin directly below a V2 HashJoin. On the shared
    /// pool too it may run in TiForth, which reads its children on its own
    /// lane, as the native one does on its own threads. The nodes below a
    /// HashAgg stay the pool's.
    own_lane: bool,
    /// Opened again while an ancestor runs.
    reopen: Option<Reopen>,
    /// In a reopened subtree, at a position whose node binds for each open:
    /// the reopened side's root, a node below a node TiForth may run, below a
    /// MaxOneRow, below a StreamAgg for its argument Projection or Selection,
    /// a HashAgg directly below a V2 HashJoin, and the whole chain of a
    /// recursive CTE's entry or an index join's inner side. A TiForth node
    /// anywhere else in the subtree runs natively (R13 `edge.reopened`, R14
    /// `index_join.inner_shape`).
    entry: bool,
    /// The reader side of a UnionScan, which merges the transaction's
    /// buffer into its rows and so stays the host's (R11
    /// `edge.union_scan_reader`).
    union_scan_reader: bool,
}

/// What opens a subtree again.
#[cfg(feature = "tiforth")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reopen {
    /// An Apply's inner side, for each outer row, or a parallel Apply
    /// worker's copy of it: it reads the outer row's correlated values.
    ApplyInner,
    /// An index join's inner side, built for each lookup task and read by
    /// an inner worker.
    IndexJoinInner,
    /// A recursive CTE's recursive part, for each iteration.
    CteRecursive,
}

#[cfg(feature = "tiforth")]
impl Context {
    const fn root() -> Self {
        Self {
            shuffle: false,
            pool: false,
            own_lane: false,
            reopen: None,
            entry: true,
            union_scan_reader: false,
        }
    }

    /// Below a HashJoin TiForth runs in `context`: its children are read on
    /// the join's own lane, which opens them again with it.
    fn on_join_lane(context: Self) -> Self {
        Self {
            reopen: context.reopen,
            ..Self::root()
        }
    }

    /// Whether a TiForth node may run here; the reason and cause where not.
    fn admits(&self) -> Result<(), (&'static str, &'static str)> {
        if self.shuffle {
            Err(("R12", "edge.shuffle"))
        } else if self.pool && !self.own_lane {
            Err(("R12", "edge.shared_pool"))
        } else if self.union_scan_reader {
            Err(("R11", "edge.union_scan_reader"))
        } else if self.entry {
            Ok(())
        } else {
            Err(match self.reopen {
                Some(Reopen::IndexJoinInner) => ("R14", "index_join.inner_shape"),
                _ => ("R13", "edge.reopened"),
            })
        }
    }
}

/// The operators a segment holds. A HashJoin, over two children, only
/// starts one ([`Operator::of`]).
#[cfg(feature = "tiforth")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Operator {
    Selection,
    Projection,
    Limit,
    HashAgg,
    HashJoin,
}

#[cfg(feature = "tiforth")]
impl Operator {
    /// The operator of a node that runs over one child.
    fn of(plan: &PhysicalPlan) -> Option<Self> {
        match plan {
            PhysicalPlan::Selection(_) => Some(Self::Selection),
            PhysicalPlan::Projection(_) => Some(Self::Projection),
            PhysicalPlan::Limit(_) => Some(Self::Limit),
            PhysicalPlan::HashAgg(_) => Some(Self::HashAgg),
            _ => None,
        }
    }

    /// The reason of a binding that declined at a check that noted none.
    const fn reason(self) -> &'static str {
        match self {
            Self::Selection => "R19",
            Self::Projection => "R18",
            Self::Limit => "R44",
            Self::HashAgg => "R38",
            Self::HashJoin => "R41",
        }
    }

    /// The operator's name in a cause.
    const fn name(self) -> &'static str {
        match self {
            Self::Selection => "selection",
            Self::Projection => "projection",
            Self::Limit => "limit",
            Self::HashAgg => "hash_agg",
            Self::HashJoin => "hashjoin",
        }
    }
}

#[cfg(feature = "tiforth")]
impl StatementRole {
    /// Whether the role's policy takes `operator`; the reason and cause
    /// where not.
    fn admits(self, operator: Operator) -> Result<(), (&'static str, &'static str)> {
        match self {
            Self::Query => Ok(()),
            Self::InsertSource => match operator {
                Operator::Selection | Operator::Projection => Ok(()),
                Operator::Limit | Operator::HashAgg | Operator::HashJoin => {
                    Err(("R10", "policy.dml_source"))
                }
            },
            Self::UpdateDeleteSource => Err(("R10", "policy.update_delete_source")),
            Self::Standalone => Err(("R10", "policy.standalone_build")),
        }
    }

    /// Whether a Projection may run the native ProjectionExec's workers: Go
    /// keeps every Projection serial inside INSERT, UPDATE and DELETE.
    const fn projection_workers(self) -> bool {
        matches!(self, Self::Query | Self::Standalone)
    }
}

/// The receipt reason of a node the statement's switch keeps native.
#[cfg(feature = "tiforth")]
const SWITCH_OFF: &str = "switch_off";

#[cfg(feature = "tiforth")]
struct Cutter<'a> {
    ctx: &'a crate::StmtContext,
    inputs: Arc<CutInputs>,
    /// `inputs`, as every mark holds it.
    cut: Arc<dyn TiForthCut>,
    /// The cut binds nothing: its plan's calls over parameters are not
    /// planned yet (`Planning::Optimized`).
    deferred: bool,
    /// Whether every reader of a CTE pulls it on its caller's thread
    /// (`tiforth_cte::caller_paths`), by its storage id.
    callers: HashMap<i32, bool>,
    /// Whether the cut has entered a Lock: every Projection decided after
    /// it, above it included, runs serially, as every ProjectionExec the
    /// native builder builds after its SelectLock does (Go
    /// `executorBuilder.hasLock`).
    locked: std::cell::Cell<bool>,
}

/// A segment the cut is building: bound members over a native input, or
/// over a HashJoin and its two, which a bound parent can still join.
#[cfg(feature = "tiforth")]
struct Open {
    /// From the lowest member up: the last is the root so far.
    members: Vec<Member>,
    /// The members on each side of the HashJoin it starts with, from the
    /// lowest up.
    sides: [Vec<Member>; 2],
    reopen: Option<Reopen>,
    /// The output its top member hands a member above it (C1b), where
    /// TiForth can declare it.
    output: Option<tiforth_sql_projection::MemberOutput>,
    /// Why its root did not join the segment below it into one chain, when
    /// it starts over one ([`CHAIN_CUTS`]).
    cut: Option<&'static str>,
}

/// The causes a segment over another one records where the two could not
/// run as one chain yet (#refine:#189 C1b), in its root's receipt
/// (`segment_cut`):
///
/// - `segment.chain_tasks`: a Limit over a Projection of several tasks, or
///   such a Projection, or a HashAgg of several input tasks, over a Limit.
///   The tasks would reach TiForth's Limit in no order, and it counts rows
///   as they come; one task would take the native workers' parallelism
///   away. The push route counts them across its tasks
///   ([`tiforth_sql_projection::pushes_limit`]). Also a Projection of more
///   tasks than probe the HashJoin below it, or a HashAgg of other input
///   tasks: they would run on the probe's. And a Projection of more tasks
///   than read the side of the HashJoin it is on.
/// - `segment.chain_declaration`: the member does not bind over the declared
///   output of the one below.
/// - `segment.chain_session`: a Projection that depends on a session effect
///   sees each chunk of a native Selection below it whole; the native
///   Selection or Limit above one decides how many of its rows it
///   evaluates; and TiForth runs a member that asks for a host service, a
///   session effect or not, on one task, which a HashAgg of several input
///   tasks above it is not, nor the probe tasks of a HashJoin below it, nor
///   several tasks that read a side of one. A HashJoin reads its sides at
///   once: the session effects of a member on one stay in its own segment.
/// - `segment.chain_shape`: a HashAgg over another one's result, a member
///   over the Projection a key-only COUNT takes as its result pipe
///   ([`BoundMember::FusedProjection`]), or a Limit or a bounded
///   GROUP_CONCAT over a HashJoin: the native Limit stops reading the join
///   once it has its rows, and the GROUP_CONCAT is proved over its reader.
///   Also a HashJoin over a segment of other members than Selections and
///   Projections.
#[cfg(feature = "tiforth")]
pub(super) const CHAIN_CUTS: [&str; 4] = [
    "segment.chain_tasks",
    "segment.chain_declaration",
    "segment.chain_session",
    "segment.chain_shape",
];

/// How a node meets the segment below it.
#[cfg(feature = "tiforth")]
enum Join {
    /// It is the chain's new root.
    Chained(Bound),
    /// It starts a segment over the one below, for this cause.
    Cut(&'static str),
    /// The Selection below, the segment's one member, stays native for this
    /// reason and cause, and the node binds alone over it.
    Demoted(&'static str, &'static str),
    /// It stays native over the segment below.
    Refused,
}

/// A capable node the cut bound.
#[cfg(feature = "tiforth")]
struct Bound {
    member: BoundMember,
    /// It joins the segment below it.
    join: bool,
    /// The output it hands a member above it.
    output: Option<tiforth_sql_projection::MemberOutput>,
    /// Why it starts a segment over the one below instead of chaining.
    cut: Option<&'static str>,
}

/// A segment member: a node TiForth runs inside its segment.
#[cfg(feature = "tiforth")]
struct Member {
    plan_id: i32,
    bound: BoundMember,
}

/// A member's binding: the route binder's, without execution state.
#[cfg(feature = "tiforth")]
enum BoundMember {
    Selection(tiforth_sql_projection::PlannedBinding),
    Projection {
        binding: tiforth_sql_projection::PlannedBinding,
        /// Whether its native ProjectionExec may run workers here (its
        /// role, and no Lock built before it).
        workers_allowed: bool,
        tasks: tiforth_tasks::TaskPlan,
    },
    Limit {
        offset: u64,
        count: u64,
    },
    /// A Projection folded over the key-only COUNT below it as the
    /// aggregate's result pipe.
    FusedProjection(tiforth_sql_count::PlannedFusedProjection),
    HashAgg(tiforth_sql_count::PlannedAggregate),
    /// The lowest member of its segment, over two native inputs.
    HashJoin(Box<PlannedJoin>),
}

/// What the cut decides for one capable node.
#[cfg(feature = "tiforth")]
enum Decision {
    /// Undecided: the cut binds nothing (`Cutter::deferred`).
    Deferred,
    Native(&'static str, tiforth_routes::Cause),
    /// Bound: it joins the segment below it (`join`), or starts one over
    /// its child.
    Bound {
        member: Member,
        join: bool,
        output: Option<tiforth_sql_projection::MemberOutput>,
        cut: Option<&'static str>,
    },
}

#[cfg(feature = "tiforth")]
impl Open {
    /// Why its members cannot be those of a HashJoin's segment on the side
    /// the join reads with `tasks` tasks, if they cannot ([`CHAIN_CUTS`]).
    fn side_cut(&self, tasks: std::num::NonZeroUsize) -> Option<&'static str> {
        for member in &self.members {
            let binding = match &member.bound {
                BoundMember::Selection(binding) => binding,
                BoundMember::Projection {
                    binding,
                    tasks: own,
                    ..
                } => {
                    if own.tasks > tasks {
                        return Some("segment.chain_tasks");
                    }
                    binding
                }
                _ => return Some("segment.chain_shape"),
            };
            if !binding.can_reopen() || (binding.on_one_task() && tasks.get() > 1) {
                return Some("segment.chain_session");
            }
        }
        self.output.is_none().then_some("segment.chain_declaration")
    }

    /// The members a member over them joins into one fragment: those above
    /// its HashAgg or, without one, its HashJoin.
    fn fragment(&self) -> &[Member] {
        let below = self.members.iter().rposition(|member| {
            matches!(
                member.bound,
                BoundMember::HashAgg(_) | BoundMember::HashJoin(_)
            )
        });
        &self.members[below.map_or(0, |at| at + 1)..]
    }

    fn has_aggregate(&self) -> bool {
        self.members
            .iter()
            .any(|member| matches!(member.bound, BoundMember::HashAgg(_)))
    }

    /// The tasks a member over it runs on, where they are the probe tasks of
    /// its HashJoin.
    fn probe_tasks(&self) -> Option<std::num::NonZeroUsize> {
        match self.members.first() {
            Some(Member {
                bound: BoundMember::HashJoin(join),
                ..
            }) if !self.has_aggregate() => Some(join.probe_tasks()),
            _ => None,
        }
    }

    /// The bindings of its top fragment's Selections and Projections, from
    /// the lowest up.
    fn bindings(
        &self,
    ) -> impl DoubleEndedIterator<Item = &tiforth_sql_projection::PlannedBinding> + '_ {
        self.fragment()
            .iter()
            .filter_map(|member| match &member.bound {
                BoundMember::Selection(binding) | BoundMember::Projection { binding, .. } => {
                    Some(binding)
                }
                _ => None,
            })
    }

    fn has_limit(&self) -> bool {
        self.fragment()
            .iter()
            .any(|member| matches!(member.bound, BoundMember::Limit { .. }))
    }

    fn has_selection(&self) -> bool {
        self.fragment()
            .iter()
            .any(|member| matches!(member.bound, BoundMember::Selection(_)))
    }

    /// The runtime slots a member over it binds with: those of its top bound
    /// member, so that the chain reads one set of runtime inputs; `fresh`
    /// where it has none.
    fn slots(
        &self,
        fresh: tiforth_sql_projection::RuntimeSlots,
    ) -> tiforth_sql_projection::RuntimeSlots {
        let Some(top) = self.bindings().next_back() else {
            return fresh;
        };
        let mut slots = top.slots();
        slots.parameters.bind_source(self.bindings().count());
        slots
    }

    /// Whether the fragment runs several tasks: a Projection's native
    /// executor has several workers, and neither a Limit nor a HashAgg,
    /// whose result one task emits, makes it one.
    fn several_tasks(&self) -> bool {
        self.members.iter().any(|member| {
            matches!(&member.bound, BoundMember::Projection { tasks, .. } if tasks.tasks.get() > 1)
        }) && !self.has_limit()
            && !self.has_aggregate()
    }

    /// The HashAgg a Projection over this segment may fold over: the
    /// segment's only member.
    fn lone_aggregate(&self) -> Option<&tiforth_sql_count::PlannedAggregate> {
        match self.members.as_slice() {
            [Member {
                bound: BoundMember::HashAgg(aggregate),
                ..
            }] => Some(aggregate),
            _ => None,
        }
    }
}

#[cfg(feature = "tiforth")]
impl Cutter<'_> {
    /// Marks `plan`'s subtree, but for a segment rooted at `plan`, which it
    /// returns for `plan`'s parent to join or close.
    fn visit(
        &self,
        plan: &mut PhysicalPlan,
        context: Context,
    ) -> Result<Option<Open>, DriverError> {
        if matches!(plan, PhysicalPlan::Lock(_)) {
            self.locked.set(true);
        }
        match plan {
            PhysicalPlan::CTE(cte) => {
                let id = cte.cte.read().unwrap().id_for_storage;
                self.visit_closed(cte.seed_plan.as_mut(), self.descend(context))?;
                if let Some(recursive) = cte.recur_plan.as_deref_mut() {
                    let entry = self.recursive_entry(recursive, id);
                    let part = Context {
                        reopen: Some(Reopen::CteRecursive),
                        entry,
                        ..self.descend(context)
                    };
                    self.visit_closed(recursive, part)?;
                }
            }
            PhysicalPlan::ShuffleReceiver(receiver) => {
                let source = Context {
                    shuffle: true,
                    ..self.descend(context)
                };
                self.visit_closed(receiver.data_source.as_mut(), source)?;
            }
            _ => {}
        }
        // Decided before its children, whose contexts depend on it.
        let join = match plan {
            PhysicalPlan::HashJoin(_) => Some(self.decide_hash_join(plan, context)?),
            _ => None,
        };
        let contexts = (0..plan.children().len())
            .map(|index| match join {
                Some(Decision::Bound { .. }) => Context::on_join_lane(context),
                _ => self.child_context(plan, index, context),
            })
            .collect::<Vec<_>>();
        let mut opens = Vec::with_capacity(contexts.len());
        for (child, child_context) in plan.base_mut().children_mut().iter_mut().zip(contexts) {
            opens.push(self.visit(child, child_context)?);
        }
        if let Some(decision) = join {
            let mark = match decision {
                Decision::Bound { member, output, .. } => {
                    let open = Open {
                        members: vec![member],
                        sides: Default::default(),
                        reopen: context.reopen,
                        output,
                        cut: None,
                    };
                    return self.join_sides(plan, context, open, opens).map(Some);
                }
                Decision::Deferred => TiForthMark::Unplanned,
                Decision::Native(reason, cause) => TiForthMark::Native {
                    reason,
                    cause,
                    cut: self.cut.clone(),
                },
            };
            self.close_children(plan, opens);
            plan.base_mut().tiforth = mark;
            return Ok(None);
        }
        let Some(operator) = Operator::of(plan) else {
            self.close_children(plan, opens);
            if tiforth_routes::is_host(plan) {
                plan.base_mut().tiforth = TiForthMark::Host {
                    cut: self.cut.clone(),
                };
            }
            return Ok(None);
        };
        let below = opens.pop().flatten();
        let (decision, demoted) = self.decide(plan, operator, context, below.as_ref())?;
        if let Some((reason, cause)) = demoted {
            // The Selection below stays native for this parent.
            plan.base_mut().children_mut()[0].base_mut().tiforth = TiForthMark::Native {
                reason,
                cause: tiforth_routes::Cause::Borrowed(cause),
                cut: self.cut.clone(),
            };
        }
        let below = below.filter(|_| demoted.is_none());
        match decision {
            Decision::Deferred => {
                if let Some(below) = below {
                    self.close(&mut plan.base_mut().children_mut()[0], below);
                }
                plan.base_mut().tiforth = TiForthMark::Unplanned;
                Ok(None)
            }
            Decision::Native(reason, cause) => {
                if let Some(below) = below {
                    self.close(&mut plan.base_mut().children_mut()[0], below);
                }
                plan.base_mut().tiforth = TiForthMark::Native {
                    reason,
                    cause,
                    cut: self.cut.clone(),
                };
                Ok(None)
            }
            Decision::Bound {
                member,
                join,
                output,
                cut,
            } => {
                let mut open = match below {
                    Some(open) if join => open,
                    below => {
                        if let Some(below) = below {
                            self.close(&mut plan.base_mut().children_mut()[0], below);
                        }
                        Open {
                            members: Vec::new(),
                            sides: Default::default(),
                            reopen: context.reopen,
                            output: None,
                            cut,
                        }
                    }
                };
                open.members.push(member);
                open.output = output;
                Ok(Some(open))
            }
        }
    }

    /// `open`, the segment of the HashJoin `plan` bound over its children's
    /// native output, joined by those of the children's segments `opens`
    /// that can be its sides, the join bound again over what they declare.
    /// The others are closed, and the first cause recorded.
    fn join_sides(
        &self,
        plan: &mut PhysicalPlan,
        context: Context,
        mut open: Open,
        mut opens: Vec<Option<Open>>,
    ) -> Result<Open, DriverError> {
        let Some(BoundMember::HashJoin(native)) = open.members.first().map(|join| &join.bound)
        else {
            return Err(DriverError::from(crate::ExecError::internal(
                "a TiForth HashJoin segment starts with another member",
            )));
        };
        let mut declared = [None, None];
        for (side, below) in opens.iter_mut().enumerate() {
            let Some(segment) = below.as_ref() else {
                continue;
            };
            match segment.side_cut(native.side_tasks(side)) {
                None => {
                    declared[side] = segment.output.clone();
                    // Why it did not chain further down.
                    open.cut = open.cut.or(segment.cut);
                }
                Some(cause) => {
                    open.cut = open.cut.or(Some(cause));
                    if let Some(below) = below.take() {
                        self.close(&mut plan.base_mut().children_mut()[side], below);
                    }
                }
            }
        }
        if declared.iter().any(Option::is_some) {
            // A decline is not the join's: it stays bound over the native
            // output.
            let (bound, _) = tiforth_routes::noted(|| self.bind_hash_join(plan, context, declared));
            match bound? {
                Some(join) => {
                    open.output = join.output(&meta(self.ctx, plan, plan_schema(plan)?));
                    open.members[0].bound = BoundMember::HashJoin(Box::new(join));
                    for (side, below) in open.sides.iter_mut().zip(&mut opens) {
                        *side = below.take().map_or_else(Vec::new, |below| below.members);
                    }
                }
                None => open.cut = open.cut.or(Some("segment.chain_declaration")),
            }
        }
        self.close_children(plan, opens);
        Ok(open)
    }

    /// [`Self::visit`] for a plan nothing above it joins.
    fn visit_closed(&self, plan: &mut PhysicalPlan, context: Context) -> Result<(), DriverError> {
        if let Some(open) = self.visit(plan, context)? {
            self.close(plan, open);
        }
        Ok(())
    }

    /// Whether a recursive part's entry binds for each iteration: the
    /// Projection and the Selection, each where present, directly over the
    /// part's read of the previous iteration's rows, when every reader of
    /// the CTE pulls on its caller's thread, neither reads an outer row and
    /// the Projection is serial.
    fn recursive_entry(&self, recursive: &PhysicalPlan, id: i32) -> bool {
        if self.callers.get(&id) != Some(&true) {
            return false;
        }
        let mut input = recursive;
        if let PhysicalPlan::Projection(projection) = input {
            let workers = projection_workers(
                input,
                self.ctx.executor_chunk_sizes().1,
                self.ctx,
                self.workers_allowed(),
            );
            let [child] = input.children() else {
                return false;
            };
            if projection.exprs.iter().any(Expression::is_correlated) || workers != 0 {
                return false;
            }
            input = child;
        }
        if let PhysicalPlan::Selection(selection) = input {
            let [child] = input.children() else {
                return false;
            };
            if selection.conditions.iter().any(Expression::is_correlated) {
                return false;
            }
            input = child;
        }
        matches!(input, PhysicalPlan::CTETable(table) if table.id_for_storage == id)
    }

    /// The context of every node below `context`'s, before its parent's
    /// role for it is applied.
    fn descend(&self, context: Context) -> Context {
        Context {
            entry: context.reopen.is_none(),
            union_scan_reader: false,
            own_lane: false,
            ..context
        }
    }

    /// The context of `plan`'s child `index`, `plan` in `context`.
    fn child_context(&self, plan: &PhysicalPlan, index: usize, context: Context) -> Context {
        let child = &plan.children()[index];
        let mut below = self.descend(context);
        // In a reopened subtree, a child keeps its parent's admission where
        // the parent binds or reopens it as a whole.
        if context.reopen.is_some() && context.entry {
            below.entry = match plan {
                PhysicalPlan::Selection(_)
                | PhysicalPlan::Projection(_)
                | PhysicalPlan::Limit(_)
                | PhysicalPlan::HashAgg(_)
                | PhysicalPlan::MaxOneRow(_) => true,
                PhysicalPlan::StreamAgg(_) => matches!(
                    child,
                    PhysicalPlan::Projection(_) | PhysicalPlan::Selection(_)
                ),
                // Its build child reopens on the join's own lane; its probe
                // child is on the shared pool, set below.
                PhysicalPlan::HashJoin(join) => {
                    native_hash_join_uses_v2(join, self.ctx)
                        && matches!(child, PhysicalPlan::HashAgg(_))
                }
                _ => false,
            };
            // A recursive entry ends at its read of the previous rows.
            if context.reopen == Some(Reopen::CteRecursive) {
                below.entry &= Operator::of(child).is_some();
            }
        }
        match plan {
            PhysicalPlan::Shuffle(_) => below.shuffle = true,
            PhysicalPlan::UnionScan(_) => below.union_scan_reader = true,
            PhysicalPlan::HashJoin(join) if native_hash_join_uses_v2(join, self.ctx) => {
                let build = if join.use_outer_to_build {
                    1usize.saturating_sub(join.inner_child_idx)
                } else {
                    join.inner_child_idx
                };
                if index != build
                    && (context.reopen.is_some()
                        || !tiforth_route_edge::reads_only_leaf_readers(child))
                {
                    below.pool = true;
                }
                below.own_lane = context.reopen.is_none()
                    && matches!(child, PhysicalPlan::HashAgg(_) | PhysicalPlan::HashJoin(_));
            }
            PhysicalPlan::Apply(apply) if index == apply.hash_join.inner_child_idx => {
                below.reopen = Some(Reopen::ApplyInner);
                below.entry = true;
            }
            PhysicalPlan::IndexJoin(_) | PhysicalPlan::IndexHashJoin(_)
                if plan.inner_child_idx() == Some(index) =>
            {
                below.reopen = Some(Reopen::IndexJoinInner);
                below.entry = index_join_chain(child);
            }
            _ => {}
        }
        below
    }

    /// Whether a Projection's native ProjectionExec, built now, may run
    /// workers.
    fn workers_allowed(&self) -> bool {
        self.inputs.role.projection_workers() && !self.locked.get()
    }

    /// The decision for `plan`, a `operator` in `context` over the segment
    /// `below`, if its child is bound; and the reason and cause the
    /// Selection `below` stays native for under it, if it does.
    fn decide(
        &self,
        plan: &PhysicalPlan,
        operator: Operator,
        context: Context,
        below: Option<&Open>,
    ) -> Result<(Decision, Option<(&'static str, &'static str)>), DriverError> {
        if let Some(decision) = self.decided_unbound(operator, context) {
            return Ok((decision, None));
        }
        let child = only_child(plan)?;
        // An index join's inner fragment reads the task's reader; the chain
        // above it stays native.
        if context.reopen == Some(Reopen::IndexJoinInner)
            && below.is_none()
            && !is_leaf_reader(child)
        {
            let cause = tiforth_routes::Cause::Borrowed("index_join.above_fragment");
            return Ok((Decision::Native("R14", cause), None));
        }
        // Every binder declines at the check it notes. An error left is a
        // plan invariant the native builder fails on as well (a node without
        // its one child, a node without a schema): the statement fails with
        // it, as it does without TiForth.
        let (bound, noted) = tiforth_routes::noted(|| self.bind(plan, operator, context, below));
        let (bound, demoted) = bound?;
        let index_join = context.reopen == Some(Reopen::IndexJoinInner);
        Ok((
            match bound {
                // An index join's inner worker runs one fragment, over the
                // task's reader.
                Some(Bound { join: false, .. }) | None if index_join && below.is_some() => {
                    Decision::Native(
                        "R14",
                        tiforth_routes::Cause::Borrowed("index_join.above_fragment"),
                    )
                }
                Some(Bound {
                    member,
                    join,
                    output,
                    cut,
                }) => Decision::Bound {
                    member: Member {
                        plan_id: plan.id(),
                        bound: member,
                    },
                    join,
                    output,
                    cut,
                },
                None => Self::declined(operator, noted),
            },
            demoted,
        ))
    }

    /// The decision for a `operator` in `context` that needs no binding: the
    /// cut binds nothing, or the statement, its role or the context keeps it
    /// native.
    fn decided_unbound(&self, operator: Operator, context: Context) -> Option<Decision> {
        let refuse = |(reason, cause): (&'static str, &'static str)| {
            Decision::Native(reason, tiforth_routes::Cause::Borrowed(cause))
        };
        if self.deferred {
            return Some(Decision::Deferred);
        }
        if !self.inputs.switch {
            return Some(refuse((SWITCH_OFF, "")));
        }
        let admitted = self.inputs.role.admits(operator);
        if let Err(refusal) = admitted.and_then(|()| context.admits()) {
            return Some(refuse(refusal));
        }
        (!self.inputs.statement_settings).then(|| {
            Decision::Native(
                operator.reason(),
                tiforth_routes::Cause::Owned(format!("{}.statement_settings", operator.name())),
            )
        })
    }

    /// A `operator` whose binder declined at the check it `noted`.
    fn declined(
        operator: Operator,
        noted: Option<(Option<&'static str>, tiforth_routes::Cause)>,
    ) -> Decision {
        match noted {
            Some((reason, cause)) => Decision::Native(reason.unwrap_or(operator.reason()), cause),
            None => Decision::Native(
                operator.reason(),
                tiforth_routes::Cause::Borrowed("unrecorded"),
            ),
        }
    }

    /// The decision for the HashJoin `plan` in `context`.
    fn decide_hash_join(
        &self,
        plan: &PhysicalPlan,
        context: Context,
    ) -> Result<Decision, DriverError> {
        let operator = Operator::HashJoin;
        if let Some(decision) = self.decided_unbound(operator, context) {
            return Ok(decision);
        }
        #[cfg(test)]
        if NATIVE_JOINS.get() > 0 {
            let cause = tiforth_routes::Cause::Borrowed("policy.test_restriction");
            return Ok(Decision::Native("R55", cause));
        }
        let native = [None, None];
        let (bound, noted) = tiforth_routes::noted(|| self.bind_hash_join(plan, context, native));
        let Some(join) = bound? else {
            return Ok(Self::declined(operator, noted));
        };
        Ok(Decision::Bound {
            output: join.output(&meta(self.ctx, plan, plan_schema(plan)?)),
            member: Member {
                plan_id: plan.id(),
                bound: BoundMember::HashJoin(Box::new(join)),
            },
            join: false,
            cut: None,
        })
    }

    /// The HashJoin `plan` bound over what its children's executors produce,
    /// or, on a side with members of its segment, what the top one of them
    /// declares, in `sides`.
    fn bind_hash_join(
        &self,
        plan: &PhysicalPlan,
        context: Context,
        sides: [Option<tiforth_sql_projection::MemberOutput>; 2],
    ) -> Result<Option<PlannedJoin>, DriverError> {
        let (PhysicalPlan::HashJoin(join), [left, right]) = (plan, plan.children()) else {
            return Ok(tiforth_routes::decline("hashjoin.child_count"));
        };
        let left = meta(self.ctx, left, executor_schema(left)?);
        let right = meta(self.ctx, right, executor_schema(right)?);
        let outer = if join.inner_child_idx == 0 {
            &right
        } else {
            &left
        };
        let Some(outer) = self.expressions(
            Operator::HashJoin,
            join_binding::outer_conditions(join),
            outer.schema(),
        ) else {
            return Ok(None);
        };
        let columns = [&left, &right].map(|side| &side.schema().columns);
        let both = Schema::new(columns.into_iter().flatten().cloned().collect());
        let Some(pairs) = self.expressions(Operator::HashJoin, &join.other_conditions, &both)
        else {
            return Ok(None);
        };
        Ok(join_binding::plan_hash_join(
            plan,
            join,
            [&left, &right],
            sides,
            join_binding::ResolvedConditions { outer, pairs },
            self.ctx,
            self.fresh_slots(context),
            native_hash_join_uses_v2(join, self.ctx),
        ))
    }

    /// `plan` bound, with whether it joins the segment `below` and the
    /// output it hands a member above it; `None` when its binder declines,
    /// which noted why. Also the reason and cause the Selection `below`
    /// stays native for. A node over a fragment chains onto it where it can
    /// ([`Self::chain`]); where it cannot, it binds as it does over any
    /// child and records why ([`CHAIN_CUTS`]).
    #[allow(clippy::type_complexity)]
    fn bind(
        &self,
        plan: &PhysicalPlan,
        operator: Operator,
        context: Context,
        below: Option<&Open>,
    ) -> Result<(Option<Bound>, Option<(&'static str, &'static str)>), DriverError> {
        let child = only_child(plan)?;
        // The schema the built child produces, which can differ from its
        // plan's (a UnionScan's or a Lock's): what the native operator
        // resolves against, and what the fragment reads at open.
        let input = meta(self.ctx, child, executor_schema(child)?);
        let (mut cut, mut demoted) = (None, None);
        if let Some(open) = below {
            match self.chain(plan, operator, context, open, &input)? {
                Join::Chained(bound) => return Ok((Some(bound), None)),
                Join::Refused => return Ok((None, None)),
                Join::Cut(cause) => cut = Some(cause),
                Join::Demoted(reason, cause) => demoted = Some((reason, cause)),
            }
            // The attempt's declines are not this binding's.
            tiforth_routes::forget();
        }
        let Some(mut member) = self.bind_alone(plan, operator, context, &input)? else {
            return Ok((None, demoted));
        };
        // The output it hands a member above it: over its child's output
        // as natively read (a Selection or a Limit passes it on).
        let output = match &mut member {
            BoundMember::FusedProjection(_) => None,
            BoundMember::HashAgg(aggregate) => self.aggregate_output(plan, aggregate)?,
            member => tiforth_sql_projection::MemberOutput::of_input(
                input.schema(),
                input.ret_field_types(),
            )
            .and_then(|declared| handed_up(plan, member, input.schema(), declared)),
        };
        Ok((
            Some(Bound {
                member,
                join: false,
                output,
                cut,
            }),
            demoted,
        ))
    }

    /// The output the HashAgg `plan`, bound as `aggregate`, hands a member
    /// above it.
    fn aggregate_output(
        &self,
        plan: &PhysicalPlan,
        aggregate: &tiforth_sql_count::PlannedAggregate,
    ) -> Result<Option<tiforth_sql_projection::MemberOutput>, DriverError> {
        Ok(aggregate.output(&meta(self.ctx, plan, executor_schema(plan)?)))
    }

    /// `plan` as the new root of `open`, the segment below it, bound over
    /// the declared output of its top member (C1b), with `input` that
    /// member's native output; else how it meets the segment.
    fn chain(
        &self,
        plan: &PhysicalPlan,
        operator: Operator,
        context: Context,
        open: &Open,
        input: &ExecutorMeta,
    ) -> Result<Join, DriverError> {
        if operator == Operator::HashAgg && !open.has_aggregate() {
            return self.chain_hash_agg(plan, context, open, input);
        }
        let folded = |member: &Member| matches!(member.bound, BoundMember::FusedProjection(_));
        if operator == Operator::HashAgg || open.members.iter().any(folded) {
            return Ok(Join::Cut("segment.chain_shape"));
        }
        // Over a key-only COUNT, a column remap folds as the aggregate's
        // result pipe.
        if let Some(aggregate) = open
            .lone_aggregate()
            .filter(|_| operator == Operator::Projection)
        {
            let agg_plan = only_child(plan)?;
            if let Some(fused) =
                tiforth_sql_count::plan_fused_projection(plan, agg_plan, aggregate, self.ctx)?
            {
                return Ok(Join::Chained(Bound {
                    member: BoundMember::FusedProjection(fused),
                    join: true,
                    output: None,
                    cut: None,
                }));
            }
        }
        let index_join = context.reopen == Some(Reopen::IndexJoinInner);
        let recursive = context.reopen == Some(Reopen::CteRecursive);
        let session = open.bindings().any(|binding| !binding.can_reopen());
        let selection = open.has_selection();
        // What the native SelectionExec or LimitExec pulls of its child's
        // rows decides which rows' session effects happen.
        if session && operator != Operator::Projection {
            return Ok(Join::Cut("segment.chain_session"));
        }
        let probe_tasks = open.probe_tasks();
        if operator == Operator::Limit && probe_tasks.is_some() {
            return Ok(Join::Cut("segment.chain_shape"));
        }
        let Some(declared) = open.output.as_ref() else {
            return Ok(Join::Cut("segment.chain_declaration"));
        };
        let slots = open.slots(self.fresh_slots(context));
        let bound = match (operator, plan) {
            (Operator::Limit, PhysicalPlan::Limit(limit)) => {
                if open.several_tasks() {
                    return Ok(Join::Cut("segment.chain_tasks"));
                }
                let output = executor_schema(plan)?;
                let columns = tiforth_sql_projection::limit_columns(&output, input.schema());
                columns.map(|_| BoundMember::Limit {
                    offset: limit.offset,
                    count: limit.count,
                })
            }
            (Operator::Selection, _) => self.bind_selection(plan, input, slots, Some(declared))?,
            (Operator::Projection, _) => {
                self.bind_projection(plan, input, slots, Some(declared))?
            }
            _ => None,
        };
        let Some(mut member) = bound else {
            return Ok(if recursive {
                // A refused composition leaves no one-shot fragment under a
                // recursive Projection.
                Join::Demoted("R15", "selection.recursive_composition")
            } else {
                Join::Cut("segment.chain_declaration")
            });
        };
        let (reports, reopens) = match &member {
            BoundMember::Selection(binding) | BoundMember::Projection { binding, .. } => {
                (binding.may_report(), binding.can_reopen())
            }
            _ => (false, true),
        };
        // Where the fragment opens again for each task or iteration, a
        // reporting expression sees each of the native Selection's chunks
        // whole: the node does not take the Selection's output into one
        // fragment there. Under an index join the members below are the
        // fragment and the node stays native (R14); at a recursive CTE's
        // entry the Projection binds alone over the native Selection. Nor
        // must such a fragment depend on the session's ordered services.
        let reporting =
            selection && (reports || open.bindings().any(|binding| binding.may_report()));
        if index_join && (reporting || !reopens) {
            return Ok(Join::Refused);
        }
        if recursive && (reporting || !reopens) {
            return Ok(Join::Demoted("R15", "selection.recursive_composition"));
        }
        // A Projection that enters a session service sees each of the
        // Selection's chunks as the native Selection hands them up: a lone
        // Selection stays native (R20, until C3), and the Projection binds
        // alone over it.
        if !reopens && selection {
            return Ok(match open.members.as_slice() {
                [_] => Join::Demoted("R20", "selection.kept_under_session_projection"),
                _ => Join::Cut("segment.chain_session"),
            });
        }
        if let Some(probe_tasks) = probe_tasks {
            let one_task = matches!(
                &member,
                BoundMember::Selection(binding) | BoundMember::Projection { binding, .. }
                    if binding.on_one_task()
            );
            if one_task && probe_tasks.get() > 1 {
                return Ok(Join::Cut("segment.chain_session"));
            }
            if matches!(&member, BoundMember::Projection { tasks, .. } if tasks.tasks > probe_tasks)
            {
                return Ok(Join::Cut("segment.chain_tasks"));
            }
        }
        if let BoundMember::Projection { binding, tasks, .. } = &member {
            if tasks.tasks.get() > 1
                && !binding.on_one_task()
                && open.has_limit()
                && !open.has_aggregate()
                && !self.pushes_limit(plan, binding, open)?
            {
                return Ok(Join::Cut("segment.chain_tasks"));
            }
        }
        let output = handed_up(plan, &mut member, input.schema(), declared.clone());
        Ok(Join::Chained(Bound {
            member,
            join: true,
            output,
            cut: None,
        }))
    }

    /// Whether `plan`, a Projection bound as `projection`, and the members
    /// of `open` run as one push fragment.
    fn pushes_limit(
        &self,
        plan: &PhysicalPlan,
        projection: &tiforth_sql_projection::PlannedBinding,
        open: &Open,
    ) -> Result<bool, DriverError> {
        let [Member {
            bound: BoundMember::Selection(selection),
            ..
        }, Member {
            bound: BoundMember::Limit { .. },
            ..
        }] = open.members.as_slice()
        else {
            return Ok(false);
        };
        Ok(self.inputs.role == StatementRole::Query
            && open.reopen.is_none()
            && tiforth_sql_projection::pushes_limit(
                projection,
                only_child(plan)?,
                selection,
                self.ctx,
            ))
    }

    /// The HashAgg `plan` over the members of `open`, which become its input
    /// pipes, as [`Self::chain`].
    fn chain_hash_agg(
        &self,
        plan: &PhysicalPlan,
        context: Context,
        open: &Open,
        input: &ExecutorMeta,
    ) -> Result<Join, DriverError> {
        let Some(declared) = open.output.clone() else {
            return Ok(Join::Cut("segment.chain_declaration"));
        };
        let Some(aggregate) = self.bind_hash_agg(plan, context, input, Some(declared))? else {
            return Ok(Join::Cut("segment.chain_declaration"));
        };
        if let Some(probe_tasks) = open.probe_tasks() {
            if aggregate.group_concat() {
                return Ok(Join::Cut("segment.chain_shape"));
            }
            if aggregate.input_tasks() != probe_tasks {
                return Ok(Join::Cut("segment.chain_tasks"));
            }
        }
        if aggregate.input_tasks().get() > 1 {
            if open.has_limit() {
                return Ok(Join::Cut("segment.chain_tasks"));
            }
            // TiForth runs such a member on one task only, which its own
            // segment has (`Binding::pull_tasks`).
            if open.bindings().any(|binding| binding.on_one_task()) {
                return Ok(Join::Cut("segment.chain_session"));
            }
        }
        let output = self.aggregate_output(plan, &aggregate)?;
        Ok(Join::Chained(Bound {
            member: BoundMember::HashAgg(aggregate),
            join: true,
            output,
            cut: None,
        }))
    }

    /// The HashAgg `plan` bound over its child's output `input`, or, in a
    /// chain, over that of the segment's `member` below it.
    fn bind_hash_agg(
        &self,
        plan: &PhysicalPlan,
        context: Context,
        input: &ExecutorMeta,
        member: Option<tiforth_sql_projection::MemberOutput>,
    ) -> Result<Option<tiforth_sql_count::PlannedAggregate>, DriverError> {
        tiforth_sql_count::plan_hash_agg(
            plan,
            only_child(plan)?,
            input.schema(),
            input.ret_field_types(),
            self.ctx,
            context.reopen == Some(Reopen::ApplyInner),
            member,
        )
    }

    /// The runtime slots of a node that starts a segment in `context`: only
    /// an Apply's inner side reads an outer row.
    fn fresh_slots(&self, context: Context) -> tiforth_sql_projection::RuntimeSlots {
        tiforth_sql_projection::RuntimeSlots {
            correlated: (context.reopen == Some(Reopen::ApplyInner)).then(Default::default),
            parameters: Default::default(),
        }
    }

    /// The Selection `plan` bound with `slots`, over its native child's
    /// output `input`, or, in a chain, that output as the member below
    /// declares it.
    fn bind_selection(
        &self,
        plan: &PhysicalPlan,
        input: &ExecutorMeta,
        slots: tiforth_sql_projection::RuntimeSlots,
        declared: Option<&tiforth_sql_projection::MemberOutput>,
    ) -> Result<Option<BoundMember>, DriverError> {
        let PhysicalPlan::Selection(selection) = plan else {
            return Ok(None);
        };
        let Some(mut filters) =
            self.expressions(Operator::Selection, &selection.conditions, input.schema())
        else {
            return Ok(None);
        };
        let output = executor_schema(plan)?;
        let bound = tiforth_sql_projection::plan_selection(
            plan,
            input.schema(),
            input.ret_field_types(),
            &mut filters,
            &output,
            self.ctx,
            slots,
            declared,
        )?;
        Ok(bound.map(BoundMember::Selection))
    }

    /// The Projection `plan`, as [`Self::bind_selection`].
    fn bind_projection(
        &self,
        plan: &PhysicalPlan,
        input: &ExecutorMeta,
        slots: tiforth_sql_projection::RuntimeSlots,
        declared: Option<&tiforth_sql_projection::MemberOutput>,
    ) -> Result<Option<BoundMember>, DriverError> {
        let PhysicalPlan::Projection(projection) = plan else {
            return Ok(None);
        };
        let Some(mut expressions) =
            self.expressions(Operator::Projection, &projection.exprs, input.schema())
        else {
            return Ok(None);
        };
        let output = meta(self.ctx, plan, plan_schema(plan)?);
        let bound = tiforth_sql_projection::plan_projection(
            plan,
            input.schema(),
            input.ret_field_types(),
            &mut expressions,
            &output,
            self.ctx,
            slots,
            declared,
        )?;
        let workers_allowed = self.workers_allowed();
        Ok(bound.map(|binding| BoundMember::Projection {
            binding,
            workers_allowed,
            tasks: projection_tasks(plan, self.ctx, workers_allowed),
        }))
    }

    /// `plan` bound over its child's plan schema, `input`, as the first
    /// member of a segment; `None` when its binder declines, which noted why.
    fn bind_alone(
        &self,
        plan: &PhysicalPlan,
        operator: Operator,
        context: Context,
        input: &ExecutorMeta,
    ) -> Result<Option<BoundMember>, DriverError> {
        let slots = self.fresh_slots(context);
        Ok(match (operator, plan) {
            (Operator::Selection, _) => self.bind_selection(plan, input, slots, None)?,
            (Operator::Projection, _) => {
                let bound = self.bind_projection(plan, input, slots, None)?;
                // A fragment opened again for each iteration or each task
                // must not depend on the session's ordered services.
                let reopens = !matches!(
                    &bound,
                    Some(BoundMember::Projection { binding, .. }) if !binding.can_reopen()
                );
                match context.reopen {
                    Some(Reopen::CteRecursive) if !reopens => {
                        tiforth_routes::note_as("R15", "projection.recursive_cannot_reopen");
                        None
                    }
                    Some(Reopen::IndexJoinInner) if !reopens => {
                        tiforth_routes::note_as("R14", "index_join.bind");
                        None
                    }
                    _ => bound,
                }
            }
            // A Limit binds nothing; it reads pages as the fragment's other
            // members do. TiForth must declare the input it reads them from
            // (R24), as a binder over it would.
            (Operator::Limit, PhysicalPlan::Limit(limit)) => {
                let output = executor_schema(plan)?;
                (tiforth_sql_projection::page_admitted(self.ctx)
                    && tiforth_sql_projection::limit_columns(&output, input.schema())
                        .or_decline("limit.output_not_input")
                        .is_some()
                    && tiforth_sql_projection::input_declared(
                        input.schema(),
                        input.ret_field_types(),
                    ))
                .then_some(BoundMember::Limit {
                    offset: limit.offset,
                    count: limit.count,
                })
            }
            (Operator::HashAgg, _) => self
                .bind_hash_agg(plan, context, input, None)?
                .map(BoundMember::HashAgg),
            _ => None,
        })
    }

    /// The copies of a member's `expressions` it binds, resolved against its
    /// child's plan `schema` as the executor resolves them. A parameter keeps
    /// its marker and binds as a runtime input (D1), unless the plan is not
    /// cached: its planning is then this execution's, and it binds as the
    /// literal it holds. `None` where a column has no slot in `schema`
    /// (R27 `<operator>.column_slot:index`): the native builder resolves it
    /// against its built child, whose schema can differ from the plan's.
    fn expressions(
        &self,
        operator: Operator,
        expressions: &[Expression],
        schema: &Schema,
    ) -> Option<Vec<Expression>> {
        let resolved = expressions
            .iter()
            .cloned()
            .map(|mut expression| {
                if self.inputs.literal_parameters {
                    super::super::planner_bridge::materialize_physical_expression(&mut expression);
                }
                resolve_by_identity_or_bound_position(&mut expression, schema).ok()?;
                Some(expression)
            })
            .collect::<Option<Vec<_>>>();
        if resolved.is_none() {
            tiforth_routes::note_as("R27", format!("{}.column_slot:index", operator.name()));
        }
        resolved
    }

    /// Closes the segments `plan`'s children root.
    fn close_children(&self, plan: &mut PhysicalPlan, opens: Vec<Option<Open>>) {
        for (child, open) in plan.base_mut().children_mut().iter_mut().zip(opens) {
            if let Some(open) = open {
                self.close(child, open);
            }
        }
    }

    /// Marks `root`, the root of `open`, and the members below it.
    fn close(&self, root: &mut PhysicalPlan, open: Open) {
        let segment = Segment::new(open, self.cut.clone(), root);
        let root_id = segment.root;
        let count = segment.members.len();
        let sides = segment.sides.each_ref().map(Vec::len);
        root.base_mut().tiforth = TiForthMark::Root(Arc::new(segment));
        let mut node = root;
        for _ in 1..count {
            node = &mut node.base_mut().children_mut()[0];
            node.base_mut().tiforth = TiForthMark::Member { root: root_id };
        }
        for (side, count) in sides
            .into_iter()
            .enumerate()
            .filter(|(_, count)| *count > 0)
        {
            let mut node = &mut node.base_mut().children_mut()[side];
            node.base_mut().tiforth = TiForthMark::Member { root: root_id };
            for _ in 1..count {
                node = &mut node.base_mut().children_mut()[0];
                node.base_mut().tiforth = TiForthMark::Member { root: root_id };
            }
        }
    }
}

/// The output the bound fragment member `member`, `plan`'s, hands the member
/// above it, over `read`, the output it reads, of its child's schema
/// `input`: a Selection passes it on, a Limit the columns its plan names,
/// and a Projection declares its own.
#[cfg(feature = "tiforth")]
fn handed_up(
    plan: &PhysicalPlan,
    member: &mut BoundMember,
    input: &Schema,
    read: tiforth_sql_projection::MemberOutput,
) -> Option<tiforth_sql_projection::MemberOutput> {
    match member {
        BoundMember::Projection { binding, .. } => binding.declare_output(plan),
        BoundMember::Limit { .. } => {
            let output = executor_schema(plan).ok()?;
            match tiforth_sql_projection::limit_columns(&output, input)? {
                Some(columns) => read.limited(&columns, &output),
                None => Some(read),
            }
        }
        _ => Some(read),
    }
}

/// The schema the executor the native builder builds for `plan` produces
/// (#refine:#189 ruling 9): a UnionScan's executor takes its reader's
/// (`build_union_scan_from_reader`), a Lock's is its child or keeps its
/// child's (`select_lock_executor`), and a unary node without a schema of
/// its own takes its child's (`unary_schema`); any other node's is its plan
/// schema. Their plan schemas can differ from those.
#[cfg(feature = "tiforth")]
pub(super) fn executor_schema(plan: &PhysicalPlan) -> Result<Schema, DriverError> {
    match (plan, plan.children()) {
        (PhysicalPlan::UnionScan(_) | PhysicalPlan::Lock(_), [child]) => executor_schema(child),
        (_, [child]) if plan.base().base.schema().is_none() => executor_schema(child),
        _ => plan_schema(plan),
    }
}

/// Whether an index join's inner side `inner` is a chain of Selections and
/// Projections over a leaf reader: the inner fragment each worker opens for
/// each lookup task's reader (#36).
#[cfg(feature = "tiforth")]
fn index_join_chain(inner: &PhysicalPlan) -> bool {
    let mut node = inner;
    loop {
        match node {
            PhysicalPlan::Selection(_) | PhysicalPlan::Projection(_) => match node.children() {
                [child] => node = child,
                _ => return false,
            },
            node => return is_leaf_reader(node),
        }
    }
}

/// The tasks the native ProjectionExec at `plan` gives a Projection.
#[cfg(feature = "tiforth")]
fn projection_tasks(
    plan: &PhysicalPlan,
    ctx: &crate::StmtContext,
    allowed: bool,
) -> tiforth_tasks::TaskPlan {
    let workers = projection_workers(plan, ctx.executor_chunk_sizes().1, ctx, allowed);
    tiforth_tasks::tiforth_tasks(tiforth_tasks::NativeWorkers::Projection(workers))
}

/// The node `count` nodes below `plan` in the chain that starts there.
#[cfg(feature = "tiforth")]
fn down(mut plan: &PhysicalPlan, count: usize) -> &PhysicalPlan {
    for _ in 0..count {
        plan = &plan.children()[0];
    }
    plan
}

/// The `count` nodes of the chain that starts at `root`, from it down.
#[cfg(feature = "tiforth")]
fn chain_nodes(root: &PhysicalPlan, count: usize) -> Result<Vec<&PhysicalPlan>, DriverError> {
    let mut nodes = vec![root];
    for _ in 1..count {
        let below = only_child(nodes[nodes.len() - 1])?;
        nodes.push(below);
    }
    Ok(nodes)
}

/// A bound segment: a chain of members TiForth runs as one host executor
/// over one native input, or over the two of the HashJoin it starts with,
/// each below the members of the segment on that side.
#[cfg(feature = "tiforth")]
pub(super) struct Segment {
    /// The root member's plan id, the segment's id.
    root: i32,
    /// Root first, then down the chain.
    members: Vec<Member>,
    /// The members on each side of the HashJoin, the lowest of `members`:
    /// the join's child first.
    sides: [Vec<Member>; 2],
    /// The plan ids of the segment's native inputs: the children of the
    /// lowest member, or of the lowest on each side of the HashJoin.
    inputs: Vec<i32>,
    reopen: Option<Reopen>,
    /// Why its root did not chain onto the segment below it ([`CHAIN_CUTS`]).
    chain_cut: Option<&'static str>,
    cut: Arc<dyn TiForthCut>,
}

#[cfg(feature = "tiforth")]
impl Segment {
    fn new(open: Open, cut: Arc<dyn TiForthCut>, root: &PhysicalPlan) -> Self {
        let Open {
            mut members,
            mut sides,
            reopen,
            cut: chain_cut,
            ..
        } = open;
        members.reverse();
        sides.iter_mut().for_each(|side| side.reverse());
        let lowest = down(root, members.len() - 1);
        let inputs = lowest
            .children()
            .iter()
            .enumerate()
            .map(|(side, child)| down(child, sides.get(side).map_or(0, Vec::len)).id())
            .collect();
        Self {
            root: root.id(),
            members,
            sides,
            inputs,
            reopen,
            chain_cut,
            cut,
        }
    }

    /// The member nodes, root first, from `root`, the segment's root node.
    fn nodes<'p>(&self, root: &'p PhysicalPlan) -> Result<Vec<&'p PhysicalPlan>, DriverError> {
        chain_nodes(root, self.members.len())
    }

    /// The nodes of the members on side `side` of the HashJoin `join`, the
    /// join's child first.
    fn side_nodes<'p>(
        &self,
        join: &'p PhysicalPlan,
        side: usize,
    ) -> Result<Vec<&'p PhysicalPlan>, DriverError> {
        match (self.sides[side].len(), join.children().get(side)) {
            (0, _) => Ok(Vec::new()),
            (count, Some(child)) => chain_nodes(child, count),
            (_, None) => Err(DriverError::from(crate::ExecError::internal(
                "a TiForth HashJoin has no child on a side with members",
            ))),
        }
    }

    /// Whether this execution's native executors would run other tasks
    /// than the segment was bound for; `root` is the segment's root node.
    fn stale_tasks(
        &self,
        root: &PhysicalPlan,
        ctx: &crate::StmtContext,
    ) -> Result<bool, DriverError> {
        let nodes = self.nodes(root)?;
        let lowest = nodes[nodes.len() - 1];
        let mut members: Vec<_> = nodes.into_iter().zip(&self.members).collect();
        for (side, below) in self.sides.iter().enumerate() {
            members.extend(self.side_nodes(lowest, side)?.into_iter().zip(below));
        }
        for (node, member) in members {
            let stale = match &member.bound {
                BoundMember::Projection {
                    workers_allowed,
                    tasks,
                    ..
                } => projection_tasks(node, ctx, *workers_allowed) != *tasks,
                BoundMember::HashAgg(aggregate) => match node {
                    PhysicalPlan::HashAgg(agg) => aggregate.stale_tasks(&agg.agg_funcs, ctx),
                    _ => true,
                },
                BoundMember::HashJoin(bound) => match node {
                    PhysicalPlan::HashJoin(join) => {
                        bound.stale(join, native_hash_join_uses_v2(join, ctx))
                    }
                    _ => true,
                },
                BoundMember::Selection(_)
                | BoundMember::Limit { .. }
                | BoundMember::FusedProjection(_) => false,
            };
            if stale {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The members of a fragment segment with their bindings, root first;
    /// `None` for one with a HashAgg or a HashJoin.
    fn fragment<'a>(
        &'a self,
        root: &'a PhysicalPlan,
    ) -> Option<Vec<tiforth_sql_projection::FragmentMember<'a>>> {
        Self::fragment_of(&self.nodes(root).ok()?, &self.members)
    }

    /// The fragment `members` of the nodes `nodes` with their bindings;
    /// `None` when one is a HashAgg, folds over one or is a HashJoin.
    fn fragment_of<'a>(
        nodes: &[&'a PhysicalPlan],
        members: &'a [Member],
    ) -> Option<Vec<tiforth_sql_projection::FragmentMember<'a>>> {
        nodes
            .iter()
            .copied()
            .zip(members)
            .map(|(node, member)| match &member.bound {
                BoundMember::Selection(binding) | BoundMember::Projection { binding, .. } => {
                    Some((node, Some(binding)))
                }
                BoundMember::Limit { .. } => Some((node, None)),
                BoundMember::FusedProjection(_)
                | BoundMember::HashAgg(_)
                | BoundMember::HashJoin(_) => None,
            })
            .collect()
    }
}

#[cfg(feature = "tiforth")]
impl std::fmt::Debug for Segment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Segment")
            .field("root", &self.root)
            .field("members", &self.members)
            .field("sides", &self.sides)
            .field("inputs", &self.inputs)
            .field("reopen", &self.reopen)
            .field("chain_cut", &self.chain_cut)
            .field("cut", &self.cut)
            .finish()
    }
}

#[cfg(feature = "tiforth")]
impl std::fmt::Debug for Member {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut member = f.debug_struct("Member");
        member.field("plan_id", &self.plan_id);
        match &self.bound {
            BoundMember::Selection(binding) => member.field("selection", binding),
            BoundMember::Projection {
                binding,
                workers_allowed,
                tasks,
            } => member
                .field("projection", binding)
                .field("workers_allowed", workers_allowed)
                .field("tasks", tasks),
            BoundMember::Limit { offset, count } => {
                member.field("offset", offset).field("count", count)
            }
            BoundMember::FusedProjection(fused) => member.field("fused_projection", fused),
            BoundMember::HashAgg(aggregate) => member.field("hash_agg", aggregate),
            BoundMember::HashJoin(join) => member.field("hashjoin", join),
        };
        member.finish()
    }
}

#[cfg(feature = "tiforth")]
impl TiForthSegment for Segment {
    fn cut(&self) -> &Arc<dyn TiForthCut> {
        &self.cut
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The members of the fragment segment `root` roots, root first, each with
/// its binding; `None` when `root` roots no fragment segment.
#[cfg(feature = "tiforth")]
pub(super) fn fragment_members(
    root: &PhysicalPlan,
) -> Option<Vec<tiforth_sql_projection::FragmentMember<'_>>> {
    let TiForthMark::Root(segment) = &root.base().tiforth else {
        return None;
    };
    segment.as_any().downcast_ref::<Segment>()?.fragment(root)
}

/// The executor of the segment `root` roots, built on `edge` (#refine:#189):
/// its native inputs built as the plan's other nodes are, and the segment
/// lowered over them for this execution.
#[cfg(feature = "tiforth")]
pub(super) fn lower(
    root: &PhysicalPlan,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    edge: RouteEdge,
) -> Result<Box<dyn Executor>, DriverError> {
    let internal =
        |message: &str| DriverError::from(crate::ExecError::internal(message.to_owned()));
    let TiForthMark::Root(segment) = &root.base().tiforth else {
        return Err(internal("a TiForth segment root has no segment"));
    };
    let segment = segment
        .as_any()
        .downcast_ref::<Segment>()
        .ok_or_else(|| internal("a TiForth segment root holds another segment"))?;
    let nodes = segment.nodes(root)?;
    let lowest = nodes[nodes.len() - 1];
    let join = match segment.members.last() {
        Some(Member {
            bound: BoundMember::HashJoin(join),
            ..
        }) => Some(join.as_ref()),
        _ => None,
    };
    // The members but the HashJoin, and what the lowest of them reads.
    let chain = nodes.len() - usize::from(join.is_some());
    let input_plan = match join {
        Some(_) => lowest,
        None => only_child(lowest)?,
    };
    let aggregate =
        segment
            .members
            .iter()
            .enumerate()
            .find_map(|(at, member)| match &member.bound {
                BoundMember::HashAgg(aggregate) => Some((at, aggregate)),
                _ => None,
            });
    // Each member's edge, as its parent hands it, and that of `input_plan`.
    let mut edges = vec![edge];
    for (at, parent) in nodes[..chain].iter().copied().enumerate() {
        let child = nodes.get(at + 1).copied().unwrap_or(input_plan);
        let above = edges[at];
        let (role, routes) = match (parent, aggregate) {
            // The key-only COUNT and the bounded GROUP_CONCAT read their
            // reader themselves, on an edge that grants it no route; any
            // other child is built on the HashAgg's own child edge.
            (PhysicalPlan::HashAgg(_), Some((_, aggregate)))
                if aggregate.group_concat() || matches!(child, PhysicalPlan::TableReader(_)) =>
            {
                (Role::RouteReader, RouteSet::EMPTY)
            }
            (PhysicalPlan::HashAgg(agg), _) => (
                Role::HashAggChild {
                    parallel: native_hash_agg_workers(&agg.agg_funcs, ctx).is_some(),
                },
                state.routes_at(&above),
            ),
            _ => (Role::Child, state.routes_at(&above)),
        };
        edges.push(child_edge(parent, child, role, above, routes));
    }
    let input_edge = edges[chain];
    let reopen = segment.reopen;
    let fragment = |nodes, members| {
        Segment::fragment_of(nodes, members)
            .ok_or_else(|| internal("a TiForth segment holds an unsupported member chain"))
    };
    if let (Some(planned), None) = (join, aggregate) {
        let above = fragment(&nodes[..chain], &segment.members[..chain])?;
        let join = lower_hash_join(segment, lowest, planned, catalog, ctx, state, input_edge)?;
        return tiforth_sql_projection::hashjoin::lower(
            join,
            &above,
            segment.chain_cut,
            reopen == Some(Reopen::ApplyInner),
            ctx,
            state,
        );
    }
    // A run over a join scopes its readers itself.
    let scoped = (reopen == Some(Reopen::ApplyInner) && join.is_none())
        .then(|| ctx.clone().with_coprocessor_worker_scope());
    let ctx = scoped.as_ref().unwrap_or(ctx);
    let Some((at, aggregate)) = aggregate else {
        let lowest_edge = edges[chain - 1];
        let members = segment
            .fragment(root)
            .ok_or_else(|| internal("a TiForth segment folds over no HashAgg"))?;
        let child = build_with_state(input_plan, catalog, ctx, state, input_edge)?;
        let push = segment
            .cut
            .as_any()
            .downcast_ref::<CutInputs>()
            .is_some_and(|inputs| inputs.role == StatementRole::Query);
        let reopen = match reopen {
            Some(Reopen::ApplyInner) => Some(tiforth_sql_projection::FragmentReopen::ApplyInner),
            Some(Reopen::CteRecursive) => {
                Some(tiforth_sql_projection::FragmentReopen::CteRecursive)
            }
            Some(Reopen::IndexJoinInner) => {
                return Err(internal(
                    "an index join's inner fragment is built by its inner worker",
                ))
            }
            None => None,
        };
        return tiforth_sql_projection::lower_fragment(
            &members,
            child,
            reopen,
            push,
            segment.chain_cut,
            lowest_edge,
            catalog,
            ctx,
            state,
        );
    };
    let (fused, above) = match &segment.members[..at] {
        [Member {
            bound: BoundMember::FusedProjection(fused),
            ..
        }] => (Some(fused), Vec::new()),
        above => (None, fragment(&nodes[..at], above)?),
    };
    let members = fragment(&nodes[at + 1..chain], &segment.members[at + 1..chain])?;
    let input = match join {
        Some(planned) => tiforth_sql_count::SegmentInput::Join(lower_hash_join(
            segment, lowest, planned, catalog, ctx, state, input_edge,
        )?),
        None => tiforth_sql_count::SegmentInput::Native(build_with_state(
            input_plan, catalog, ctx, state, input_edge,
        )?),
    };
    tiforth_sql_count::lower(
        nodes[at],
        root,
        aggregate,
        fused,
        &above,
        &members,
        segment.chain_cut,
        input,
        ctx,
        state,
        reopen == Some(Reopen::ApplyInner),
    )
}

/// The HashJoin `plan` of `segment`, on `edge`, bound as `planned`, with the
/// segment's members on its sides over the two built native inputs, which it
/// reads on its segment's own lane.
#[cfg(feature = "tiforth")]
fn lower_hash_join<'a>(
    segment: &'a Segment,
    plan: &'a PhysicalPlan,
    planned: &'a PlannedJoin,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    edge: RouteEdge,
) -> Result<tiforth_sql_projection::hashjoin::LoweredJoin<'a>, DriverError> {
    let internal =
        |message: &str| DriverError::from(crate::ExecError::internal(message.to_owned()));
    let (PhysicalPlan::HashJoin(join), [left, right]) = (plan, plan.children()) else {
        return Err(internal("a TiForth HashJoin segment holds another plan"));
    };
    trace_physical_hash_join(plan, join);
    let routes = state.routes_at(&edge);
    let probe = 1 - planned.build_index();
    // Only the probe side's native input is read before the build is done.
    let warnings = planned
        .settled_by_empty_build()
        .then(|| tiforth_sql_projection::hashjoin::ProbeWarnings::new(ctx));
    let mut side = |index: usize, child: &'a PhysicalPlan| {
        let ctx = match &warnings {
            Some(warnings) if index == probe => warnings.context(),
            _ => ctx,
        };
        let nodes = segment.side_nodes(plan, index)?;
        let members = Segment::fragment_of(&nodes, &segment.sides[index])
            .ok_or_else(|| internal("a TiForth HashJoin side holds an unsupported member"))?;
        let mut input = child;
        let mut input_edge = child_edge(plan, child, Role::HashJoinRoute { index }, edge, routes);
        for node in nodes {
            input = only_child(node)?;
            let routes = state.routes_at(&input_edge);
            input_edge = child_edge(node, input, Role::Child, input_edge, routes);
        }
        let input = build_with_state(input, catalog, ctx, state, input_edge)?;
        Ok::<_, DriverError>((members, input))
    };
    let (left_members, left) = side(0, left)?;
    let (right_members, right) = side(1, right)?;
    Ok(tiforth_sql_projection::hashjoin::LoweredJoin {
        plan,
        join,
        planned,
        sides: [left_members, right_members],
        inputs: [left, right],
        warnings,
        meta: meta(ctx, plan, plan_schema(plan)?),
    })
}
