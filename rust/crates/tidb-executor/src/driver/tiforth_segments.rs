//! Plan-time TiForth segments (#refine:#189).
//!
//! Where the planner's physical optimization ends, [`segment`] plans the
//! TiForth calls of the statement's plan and cuts it: once for every
//! execution of the plan, it decides which Selection, Projection, Limit,
//! MaxOneRow, HashAgg, StreamAgg, Sort, TopN, Window, HashJoin, MergeJoin,
//! IndexJoin, IndexHashJoin and Apply nodes TiForth runs, chains them into
//! segments, binds each segment and marks every node it decides
//! ([`TiForthMark`]). A host node is marked
//! [`TiForthMark::Host`]. Every other operator has no TiForth form and stays
//! unmarked. The executor builds a segment root by lowering its segment
//! ([`lower`]): once per execution, for its memory, values and correlated
//! cells; it builds no member.
//!
//! The cut makes two passes over the plan, its CTE parts and its Shuffle
//! data sources included. Going down, it gives each node its [`Context`]:
//! the reader side of a UnionScan, or opened again while an ancestor runs
//! (an Apply's inner side, an index join's inner side, a recursive CTE's
//! recursive part). How often a segment opens does not count: each opening
//! reads this one's values, and none reads a row (#refine:#207). An index
//! join's inner worker keeps one executor of a segment over its lookup
//! readers and opens it for each task ([`super::tiforth_lookup`]). Nor does
//! the thread that reads it: the worker pool, a Shuffle's worker, an
//! Apply's worker and a join's own lane read one as the statement's thread
//! does (bp-framework-contracts *Thread rules*).
//! Going up, it checks each Selection, Projection, Limit, MaxOneRow and aggregate
//! against the statement's switch, then against its context, then binds it
//! over its child's plan schema with the route's binder; a node that fails
//! a check runs natively, with the reason and cause the check noted
//! ([`tiforth_routes::noted`]). A bound node joins its child's segment when
//! its child is bound, else it starts a segment that reads its child
//! natively. A segment is one fragment: a chain of Selections, Projections,
//! Limits, MaxOneRows, HashAggs and StreamAggs, each bound over the output of the one
//! below it. The members below an aggregate are its input pipes, those above
//! it its result pipes. A member that cannot join the chain below it starts
//! its own segment over that one and records why ([`CHAIN_CUTS`]). A join
//! starts a segment over its two children's output (#refine:#202) and is
//! decided before them: one TiForth runs reads both on its own lane, and so
//! decides their [`Context`]. A child's segment of Selections and
//! Projections alone then joins the join's, which binds again over what they
//! declare: they are that side's first pipes, on its tasks. The members
//! above it in the chain are its result pipes, on its probe tasks, up to the
//! segment's lowest aggregate, a HashAgg. An IndexJoin reads its outer child
//! alone so. Its inner child stays apart: the host builds its readers anew for
//! each batch of outer rows. So does an Apply, whose inner child the host opens
//! again for each outer row.
//! A UnionAll computes nothing (#refine:#207). It is a host node, but where a
//! member that computes is above it: it then starts that one's segment, and
//! each branch is a channel of the pipeline that takes its rows, with the
//! branch's own Selections and Projections as its first pipes.
//! A Shuffle joins with its whole worker or runs natively ([`Lanes`]).
//!
//! A segment holds no statement: it keeps the bound members, the correlated
//! columns and parameters they read as slots (D1), and the inputs the cut
//! read ([`CutInputs`], D2). Each execution's values, memory, trackers and
//! correlated cells are the lowering's. Before each execution
//! ([`refresh`]) the inputs are read again, and a plan whose cut read other
//! inputs is cut again, in place, for that execution.

#[cfg(feature = "tiforth")]
use super::tiforth_routes::{Noted, OrDecline};
#[cfg(feature = "tiforth")]
use super::tiforth_sql_projection::hashjoin::binding::{
    self as join_binding, JoinNode, PlannedJoin,
};
#[cfg(feature = "tiforth")]
use super::tiforth_sql_projection::hashjoin::{
    IndexLookups, LoweredInner, LoweredJoin, LoweredLookup, LoweredStart, LoweredUnion,
};
use super::*;
#[cfg(feature = "tiforth")]
use std::num::NonZeroUsize;
#[cfg(feature = "tiforth")]
use tidb_planner_core_operator_physicalop::{
    shuffle::PartitionSplitterType, tiforth::any_part, PhysicalHashJoin, PhysicalIndexJoin,
    TiForthCut, TiForthMark, TiForthSegment,
};

/// Plans the TiForth calls of `plan` and cuts it, for the statement of `ctx`
/// that planned it. `in_write_stmt`: it is the source of a write (Go
/// `executorBuilder.inInsertStmt` and the like).
///
/// The calls are planned first (#refine:#177): a binder reads each call's plan.
/// The plan is then cut before the execution that planned it plans its calls
/// over parameters ([`Planning::Optimized`]).
///
/// # Errors
///
/// An internal error of a binder.
#[cfg_attr(
    not(feature = "tiforth"),
    allow(unused_variables, clippy::unnecessary_wraps)
)]
pub(crate) fn segment(
    plan: &mut PhysicalPlan,
    ctx: &crate::StmtContext,
    in_write_stmt: bool,
) -> Result<(), DriverError> {
    tidb_planner::optimize::plan_tiforth_calls(plan, ctx);
    #[cfg(feature = "tiforth")]
    cut(plan, ctx, in_write_stmt, Planning::Optimized)?;
    Ok(())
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
        return match dml.select_plan.as_mut() {
            Some(source) => refresh(source, ctx),
            None => Ok(()),
        };
    }
    let mut cuts = Vec::new();
    collect_cuts(plan, &mut cuts);
    let Some(first) = cuts.first() else {
        return Ok(());
    };
    let in_write_stmt = first.in_write_stmt;
    let current = CutInputs::of(plan, ctx, in_write_stmt, Planning::Execution)?;
    let stale = cuts.iter().any(|cut| **cut != current) || stale_tasks(plan, ctx)?;
    if stale {
        #[cfg(test)]
        EXECUTION_CUTS.set(EXECUTION_CUTS.get() + 1);
        cut(plan, ctx, in_write_stmt, Planning::Execution)?;
    }
    Ok(())
}

// How often `refresh` cut a plan again on this thread.
#[cfg(all(test, feature = "tiforth"))]
thread_local!(pub(super) static EXECUTION_CUTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

/// While it lives, this thread's cuts leave every node of one kind out of
/// the segments.
#[cfg(all(test, feature = "tiforth"))]
pub(super) struct Kept(&'static std::thread::LocalKey<std::cell::Cell<usize>>);

#[cfg(all(test, feature = "tiforth"))]
thread_local! {
    static NATIVE_JOINS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static NATIVE_APPLIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HOST_UNIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// What a test puts around the native input of each side of a join.
    pub(super) static SIDE_INPUT: std::cell::RefCell<Option<WrapSide>> =
        const { std::cell::RefCell::new(None) };
    /// What a test puts around the lookups of an IndexJoin.
    pub(super) static INNER_READERS: std::cell::RefCell<Option<WrapReaders>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(all(test, feature = "tiforth"))]
pub(super) type WrapSide = Box<dyn Fn(usize, Box<dyn Executor>) -> Box<dyn Executor>>;

#[cfg(all(test, feature = "tiforth"))]
type InnerReaders = Arc<dyn tidb_executor_join::index_lookup::IndexJoinReaderBuilder>;

#[cfg(all(test, feature = "tiforth"))]
pub(super) type WrapReaders = Box<dyn Fn(InnerReaders) -> InnerReaders>;

#[cfg(all(test, feature = "tiforth"))]
impl Kept {
    /// Every join native: what runs below a native join is tested with it,
    /// as a join the cut declines leaves it.
    pub(super) fn native_joins() -> Self {
        Self::keep(&NATIVE_JOINS)
    }

    /// Every Apply native: a test that builds the inner side of one alone cuts
    /// it below the Apply.
    pub(super) fn native_applies() -> Self {
        Self::keep(&NATIVE_APPLIES)
    }

    /// Every UnionAll the host's: a test that needs a native input of
    /// several chunks reads one through a UnionAll, for the mock store
    /// answers each reader in one chunk.
    pub(super) fn host_unions() -> Self {
        Self::keep(&HOST_UNIONS)
    }

    fn keep(kind: &'static std::thread::LocalKey<std::cell::Cell<usize>>) -> Self {
        kind.set(kind.get() + 1);
        Self(kind)
    }
}

#[cfg(all(test, feature = "tiforth"))]
impl Drop for Kept {
    fn drop(&mut self) {
        self.0.set(self.0.get() - 1);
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
            parts.extend(cte.recur_plan.as_ref());
        }
        PhysicalPlan::ShuffleReceiver(receiver) => parts.push(&receiver.data_source),
        _ => {}
    }
    parts
}

/// The plan whose rows the unary `plan` reads: its child, or a Shuffle
/// receiver's data source.
#[cfg(feature = "tiforth")]
pub(super) fn input_of(plan: &PhysicalPlan) -> Result<&PhysicalPlan, DriverError> {
    match plan {
        PhysicalPlan::ShuffleReceiver(receiver) => Ok(&receiver.data_source),
        plan => only_child(plan),
    }
}

/// [`input_of`] the segment member `plan`.
#[cfg(feature = "tiforth")]
fn input_mut(plan: &mut PhysicalPlan) -> &mut PhysicalPlan {
    match plan {
        PhysicalPlan::ShuffleReceiver(receiver) => &mut receiver.data_source,
        plan => &mut plan.base_mut().children_mut()[0],
    }
}

/// Whether the Shuffle `plan` splits two data sources: the planner gives a
/// MergeJoin's two Sorts to one.
#[cfg(feature = "tiforth")]
fn is_shuffled_join(plan: &PhysicalPlan) -> bool {
    match plan {
        PhysicalPlan::Shuffle(shuffle) => {
            shuffle.by_item_arrays.len() == 2
                && matches!(plan.children(), [PhysicalPlan::MergeJoin(_)])
        }
        _ => false,
    }
}

/// The data source of the Shuffle worker `worker`, a chain down to its
/// receiver.
#[cfg(feature = "tiforth")]
fn receiver_mut(mut worker: &mut PhysicalPlan) -> Option<&mut PhysicalPlan> {
    loop {
        worker = match worker {
            PhysicalPlan::ShuffleReceiver(receiver) => return Some(&mut receiver.data_source),
            worker => worker.base_mut().children_mut().first_mut()?,
        };
    }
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
/// | whether it is the source of a write | snapshot | Its Projections run one task then; a plan is always run as it was planned. |
/// | `tidb_projection_concurrency`, `tidb_hashagg_*_concurrency` | snapshot | They decide the native workers, hence each pipeline's tasks. |
/// | `tidb_enable_parallel_hashagg_spill`, `tidb_track_aggregate_memory_usage` | snapshot | They decide the native HashAgg's spill action: the bound aggregate's shape. |
/// | `tidb_enable_tmp_storage_on_oom` | snapshot | It decides the same spill action; the spill store itself is the lowering's. |
/// | `tidb_max_chunk_size` | execution | Chunk sizes, and the rows of a HashAgg's result pages, are the lowering's; the Projection tasks it decides are compared ([`Segment::stale_tasks`]). |
/// | `tidb_enable_vectorized_expression` | execution | Only the native executors read it, per build. |
/// | `div_precision_increment` | snapshot | An aggregate's binding computes AVG's division with it, and a DECIMAL division binds with it; bound result types stay the plan's (README v2 item 7). |
/// | session function capabilities (user variables) | snapshot | A call needing an absent service does not bind. |
/// | `tidb_hash_join_v2` | snapshot | It decides the tasks of a TiForth join. |
/// | parameter and deferred constant types, whether each value is NULL, and whether an error text can name it | snapshot | A call over one binds once per set of these (#refine:#172), and only a value its type holds binds. The text names each execution's own value (`with_parameter_values`). A COUNT of one binds by whether it is NULL. |
/// | APPROX_PERCENTILE's percentage | snapshot | The bound aggregate holds it. |
/// | a Window's parameters and deferred constants | snapshot | The bound Window holds their values. |
/// | `windowing_use_high_precision`, `tidb_enable_pipelined_window_function`, `sql_mode` | snapshot, of a plan with a Window | It binds with them. |
/// | `group_concat_max_len` | execution | An aggregate with a GROUP_CONCAT binds for each execution. |
/// | session time zone | snapshot | TiForth binds an aggregate's TIMESTAMP keys in it (`HashAgg::bind`). |
#[cfg(feature = "tiforth")]
#[derive(Debug, PartialEq)]
pub(super) struct CutInputs {
    switch: bool,
    in_write_stmt: bool,
    projection_concurrency: usize,
    hash_agg_concurrency: (usize, usize),
    parallel_hash_agg_spill: bool,
    track_aggregate_memory: bool,
    tmp_storage_on_oom: bool,
    div_precision_increment: u32,
    capabilities: tiforth_functions::scalar::SessionCapabilities,
    hash_join_v2: bool,
    time_zone: tidb_datatype::SessionTimeZone,
    /// How each parameter and deferred constant binds
    /// (`tiforth_binding::parameter_types`); `None` before the execution
    /// that planned the plan planned its calls over them.
    parameters: Option<Vec<tidb_expr::tiforth_binding::BoundParameter>>,
    /// The values that bound operators hold: the percentage of each
    /// APPROX_PERCENTILE, and a Window's parameters and deferred constants;
    /// empty where `parameters` is `None`.
    held: Vec<tidb_datatype::Datum>,
    /// What the Windows bind with, of a plan that has one.
    window: Option<tiforth_window::Settings>,
    /// Parameters bind as literals: the plan is not cached (Go
    /// `SetSkipPlanCache`), so its planning is this execution's.
    literal_parameters: bool,
}

#[cfg(feature = "tiforth")]
impl CutInputs {
    fn of(
        plan: &PhysicalPlan,
        ctx: &crate::StmtContext,
        in_write_stmt: bool,
        planning: Planning,
    ) -> Result<Self, DriverError> {
        let gates = native_hash_agg(&[], ctx).gates;
        let (mut parameters, mut held, mut window) = (Vec::new(), Vec::new(), None);
        collect_values(plan, ctx, &mut parameters, &mut held, &mut window);
        let has_parameters = !parameters.is_empty();
        // Before the execution that planned the plan, a deferred constant has
        // no value yet; that execution cuts the plan again.
        let planned = planning == Planning::Execution || !has_parameters;
        let held = if planned {
            (held.into_iter())
                .map(|constant| constant.stored().cloned())
                .collect::<Result<_, _>>()
                .map_err(crate::ExecError::from)?
        } else {
            Vec::new()
        };
        Ok(Self {
            switch: ctx.tiforth_enabled(),
            in_write_stmt,
            projection_concurrency: ctx.projection_concurrency(),
            hash_agg_concurrency: ctx.hashagg_concurrency(),
            parallel_hash_agg_spill: gates.enable_parallel_hashagg_spill,
            track_aggregate_memory: gates.track_aggregate_memory_usage,
            tmp_storage_on_oom: ctx.statement_memory().tmp_storage_on_oom(),
            div_precision_increment: ctx.div_precision_increment(),
            capabilities: tiforth_sql_projection::session_capabilities(ctx),
            hash_join_v2: tidb_planner::stmt_ctx::PlannerStmtCtx::optimizer_cost_env(ctx)
                .session
                .use_hash_join_v2,
            time_zone: ctx.session_zone(),
            parameters: planned.then_some(parameters),
            held,
            window,
            literal_parameters: has_parameters && ctx.skip_plan_cache(),
        })
    }
}

#[cfg(feature = "tiforth")]
impl TiForthCut for CutInputs {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// How the parameters and deferred constants of `plan`'s Projections,
/// Selections, aggregates, Windows and joins bind, the values that bound
/// operators hold, and what the Windows bind with, its CTE parts' and Shuffle
/// data sources' included.
#[cfg(feature = "tiforth")]
fn collect_aggregate<'a>(
    calls: &'a [AggFuncDesc],
    group_by: &[Expression],
    types: &mut Vec<tidb_expr::tiforth_binding::BoundParameter>,
    held: &mut Vec<&'a tidb_expr::constant::Constant>,
) {
    use tidb_expression_aggregation::names::APPROX_PERCENTILE;

    tidb_expr::tiforth_binding::parameter_types(group_by, types);
    for call in calls {
        tidb_expr::tiforth_binding::parameter_types(&call.base.args, types);
        if let (APPROX_PERCENTILE, Some(Expression::Constant(percentage))) =
            (call.base.name.as_str(), call.base.args.get(1))
        {
            held.push(percentage);
        }
    }
}

#[cfg(feature = "tiforth")]
fn collect_values<'a>(
    plan: &'a PhysicalPlan,
    ctx: &crate::StmtContext,
    types: &mut Vec<tidb_expr::tiforth_binding::BoundParameter>,
    held: &mut Vec<&'a tidb_expr::constant::Constant>,
    window: &mut Option<tiforth_window::Settings>,
) {
    match plan {
        PhysicalPlan::Projection(projection) => {
            tidb_expr::tiforth_binding::parameter_types(&projection.exprs, types);
        }
        PhysicalPlan::Selection(selection) => {
            tidb_expr::tiforth_binding::parameter_types(&selection.conditions, types);
        }
        PhysicalPlan::HashAgg(agg) => {
            collect_aggregate(&agg.agg_funcs, &agg.group_by_items, types, held)
        }
        PhysicalPlan::StreamAgg(agg) => {
            collect_aggregate(&agg.agg_funcs, &agg.group_by_items, types, held);
        }
        PhysicalPlan::Window(plan) => {
            *window = Some(tiforth_window::Settings::of(ctx));
            let arguments = (plan.window_func_descs.iter()).map(|call| &call.base.args[..]);
            let edges = (plan.frame.iter()).flat_map(|frame| [&frame.start, &frame.end]);
            let bounds = edges.flatten().map(|edge| &edge.calc_funcs[..]);
            for expressions in arguments.chain(bounds) {
                tidb_expr::tiforth_binding::parameter_types(expressions, types);
                collect_runtime_constants(expressions, held);
            }
        }
        _ => {
            if let Some(join) = JoinNode::of(plan, ctx) {
                for conditions in join.condition_lists() {
                    tidb_expr::tiforth_binding::parameter_types(conditions, types);
                }
            }
        }
    }
    for part in parts(plan) {
        collect_values(part, ctx, types, held, window);
    }
}

/// The parameters and deferred constants of `expressions`.
#[cfg(feature = "tiforth")]
fn collect_runtime_constants<'a>(
    expressions: &'a [Expression],
    constants: &mut Vec<&'a tidb_expr::constant::Constant>,
) {
    for expression in expressions {
        match expression {
            Expression::Constant(constant)
                if constant.param_marker.is_some() || constant.deferred_expr.is_some() =>
            {
                constants.push(constant);
            }
            Expression::ScalarFunction(call) => collect_runtime_constants(&call.args, constants),
            _ => {}
        }
    }
}

/// Cuts `plan` for a statement, a write's source or not, replacing every mark
/// a cut set before.
#[cfg(feature = "tiforth")]
fn cut(
    plan: &mut PhysicalPlan,
    ctx: &crate::StmtContext,
    in_write_stmt: bool,
    planning: Planning,
) -> Result<(), DriverError> {
    let inputs = Arc::new(CutInputs::of(plan, ctx, in_write_stmt, planning)?);
    let cutter = Cutter {
        ctx,
        cut: inputs.clone(),
        deferred: inputs.parameters.is_none(),
        inputs,
        locked: std::cell::Cell::new(false),
        source_closed: std::cell::Cell::new(false),
    };
    cutter.visit_closed(plan, Context::root())
}

/// Where a node runs, as the plan above it decides.
#[cfg(feature = "tiforth")]
#[derive(Clone, Copy)]
struct Context {
    /// Opened again while an ancestor runs: an Apply's inner side, for each
    /// outer row, a parallel Apply worker's copy of it, a recursive CTE's
    /// recursive part, for each iteration, or an index join's inner side, for
    /// each lookup task. Each opening reads the values of the outer rows it
    /// is below.
    reopen: bool,
    /// The reader side of a UnionScan, which merges the transaction's
    /// buffer into its rows and so stays the host's (R11
    /// `edge.union_scan_reader`).
    union_scan_reader: bool,
}

#[cfg(feature = "tiforth")]
impl Context {
    const fn root() -> Self {
        Self {
            reopen: false,
            union_scan_reader: false,
        }
    }

    /// Below a join TiForth runs in `context`: its children are read on
    /// the join's own lane, which opens them again with it.
    fn on_join_lane(context: Self) -> Self {
        Self {
            union_scan_reader: false,
            ..context
        }
    }

    /// Whether TiForth may run an operator here; the reason and cause where
    /// not.
    fn admits(&self) -> Result<(), (&'static str, &'static str)> {
        if self.union_scan_reader {
            return Err(("R11", "edge.union_scan_reader"));
        }
        Ok(())
    }
}

/// Whether `expression` calls a function that `of` names, or one of an
/// extension, which may do anything.
#[cfg(feature = "tiforth")]
fn calls(expression: &Expression, of: fn(&str) -> bool) -> bool {
    let Expression::ScalarFunction(function) = expression else {
        return false;
    };
    function.is_extension_func()
        || of(function.func_name.lowercase())
        || function.get_args().iter().any(|arg| calls(arg, of))
}

/// The functions that write state of the session, or a lock or a sequence.
#[cfg(feature = "tiforth")]
fn writes_session(function: &str) -> bool {
    matches!(
        function,
        "setvar"
            | "last_insert_id"
            | "get_lock"
            | "release_lock"
            | "release_all_locks"
            | "nextval"
            | "setval"
    )
}

/// Whether to run `plan` does more than to return rows, warnings or an error, so
/// that it must not run for an outer row in vain: it writes state of the session
/// or locks rows. One that sleeps would make the statement wait for nothing.
#[cfg(feature = "tiforth")]
pub(super) fn has_effects(plan: &PhysicalPlan) -> bool {
    let node = |plan: &PhysicalPlan| match plan {
        PhysicalPlan::Lock(_) | PhysicalPlan::Dml(_) => true,
        PhysicalPlan::PointGet(get) => get.lock,
        PhysicalPlan::BatchPointGet(get) => get.lock,
        _ => false,
    };
    let of = |function: &str| writes_session(function) || function == "sleep";
    any_part(plan, &node, &|expression| calls(expression, of))
}

/// Whether an expression of `plan` itself reads or writes state of the
/// session that an operator of the same statement can write.
#[cfg(feature = "tiforth")]
fn uses_session(plan: &PhysicalPlan) -> bool {
    fn uses(expression: &Expression) -> bool {
        calls(expression, |function| {
            writes_session(function)
                || matches!(
                    function,
                    "getvar" | "is_free_lock" | "is_used_lock" | "lastval"
                )
        })
    }
    fn any(lists: &[&[Expression]]) -> bool {
        lists.iter().copied().flatten().any(uses)
    }
    let join = |join: &PhysicalHashJoin| {
        any(&[
            &join.left_conditions,
            &join.right_conditions,
            &join.other_conditions,
        ])
    };
    let index_join = |join: &PhysicalIndexJoin| {
        any(&[
            &join.left_conditions,
            &join.right_conditions,
            &join.other_conditions,
        ])
    };
    match plan {
        PhysicalPlan::Projection(projection) => any(&[&projection.exprs]),
        PhysicalPlan::Selection(selection) => any(&[&selection.conditions]),
        PhysicalPlan::HashJoin(plan) => join(plan),
        PhysicalPlan::Apply(apply) => join(&apply.hash_join),
        PhysicalPlan::MergeJoin(plan) => any(&[
            &plan.left_conditions,
            &plan.right_conditions,
            &plan.other_conditions,
        ]),
        PhysicalPlan::IndexJoin(plan) => index_join(plan),
        PhysicalPlan::IndexHashJoin(plan) => index_join(&plan.physical_index_join),
        _ => false,
    }
}

/// Whether `plan` or an operator below it does ([`uses_session`]) for the rows
/// of each chunk `plan` reads. How far it reads then decides what a later row
/// or statement sees.
#[cfg(feature = "tiforth")]
fn reading_uses_session(plan: &PhysicalPlan) -> bool {
    let reads_all = matches!(
        plan,
        PhysicalPlan::HashAgg(_) | PhysicalPlan::Sort(_) | PhysicalPlan::TopN(_)
    );
    !reads_all && (uses_session(plan) || plan.children().iter().any(reading_uses_session))
}

/// The operators a segment holds. A join, over two children, only starts
/// one ([`Operator::of`], [`Operator::of_join`]).
#[cfg(feature = "tiforth")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Operator {
    Selection,
    Projection,
    Limit,
    MaxOneRow,
    Expand,
    HashAgg,
    HashJoin,
    MergeJoin,
    IndexJoin,
    Apply,
    StreamAgg,
    Sort,
    TopN,
    Window,
}

#[cfg(feature = "tiforth")]
impl Operator {
    /// The operator of a node that runs over one child.
    fn of(plan: &PhysicalPlan) -> Option<Self> {
        match plan {
            PhysicalPlan::Selection(_) => Some(Self::Selection),
            PhysicalPlan::Projection(_) => Some(Self::Projection),
            PhysicalPlan::Limit(_) => Some(Self::Limit),
            PhysicalPlan::MaxOneRow(_) => Some(Self::MaxOneRow),
            PhysicalPlan::Expand(_) => Some(Self::Expand),
            PhysicalPlan::HashAgg(_) => Some(Self::HashAgg),
            PhysicalPlan::StreamAgg(_) => Some(Self::StreamAgg),
            PhysicalPlan::Sort(_) => Some(Self::Sort),
            PhysicalPlan::TopN(_) => Some(Self::TopN),
            PhysicalPlan::Window(_) => Some(Self::Window),
            _ => None,
        }
    }

    fn of_join(plan: &PhysicalPlan) -> Option<Self> {
        match plan {
            PhysicalPlan::HashJoin(_) => Some(Self::HashJoin),
            PhysicalPlan::MergeJoin(_) => Some(Self::MergeJoin),
            PhysicalPlan::IndexJoin(_) | PhysicalPlan::IndexHashJoin(_) => Some(Self::IndexJoin),
            PhysicalPlan::Apply(_) => Some(Self::Apply),
            _ => None,
        }
    }

    /// What the joins' shared binder noted as a HashJoin's, as this join's.
    fn named(self, (reason, cause): Noted) -> Noted {
        let cause = match (self, cause.strip_prefix("hashjoin.")) {
            (Self::MergeJoin, Some(rest)) => {
                tiforth_routes::Cause::Owned(format!("merge_join.{rest}"))
            }
            (Self::IndexJoin, Some(rest)) => {
                tiforth_routes::Cause::Owned(format!("index_join.{rest}"))
            }
            (Self::Apply, Some(rest)) => tiforth_routes::Cause::Owned(format!("apply.{rest}")),
            _ => cause,
        };
        (reason, cause)
    }

    /// The reason of a binding that declined at a check that noted none.
    const fn reason(self) -> &'static str {
        match self {
            Self::Selection => "R19",
            Self::Projection => "R18",
            Self::Limit | Self::Sort | Self::TopN => "R44",
            Self::HashAgg => "R38",
            Self::HashJoin => "R41",
            Self::IndexJoin => "R14",
            Self::Apply => "R13",
            Self::MaxOneRow | Self::Expand | Self::MergeJoin => "R52",
            Self::StreamAgg => "R37",
            Self::Window => "R46",
        }
    }
}

/// Whether the cut decides `plan`: a TiForth operator can take its place.
#[cfg(feature = "tiforth")]
pub(super) fn cuts(plan: &PhysicalPlan) -> bool {
    matches!(plan, PhysicalPlan::Shuffle(_))
        || Operator::of(plan).or(Operator::of_join(plan)).is_some()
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
    /// Whether the cut has entered a Lock: every Projection decided after
    /// it, above it included, runs serially, as every ProjectionExec the
    /// native builder builds after its SelectLock does (Go
    /// `executorBuilder.hasLock`).
    locked: std::cell::Cell<bool>,
    /// Whether the data source of the Shuffle whose worker it visits is
    /// decided.
    source_closed: std::cell::Cell<bool>,
}

/// A segment the cut is building: bound members over a native input, or
/// over a join and its two, which a bound parent can still join.
#[cfg(feature = "tiforth")]
struct Open {
    /// From the lowest member up: the last is the root so far.
    members: Vec<Member>,
    /// The members on each side of the join, or each branch of the UnionAll,
    /// it starts with, from the lowest up.
    sides: Vec<Vec<Member>>,
    /// The segments that the branches of the UnionAll it starts with root,
    /// until it closes: the tasks of its members say which join it.
    branches: Vec<Option<Open>>,
    reopen: bool,
    /// The output its top member hands a member above it (C1b), where
    /// TiForth can declare it.
    output: Option<tiforth_sql_projection::MemberOutput>,
    /// Why its root did not join the segment below it into one chain, when
    /// it starts over one ([`CHAIN_CUTS`]).
    cut: Option<&'static str>,
    lanes: Lanes,
}

/// What the cut made of a Shuffle over a MergeJoin.
#[cfg(feature = "tiforth")]
enum Shuffled {
    /// Its segment.
    Bound(Open),
    /// It stays native; the segments of its data sources are closed.
    Closed,
    /// And they are not visited yet.
    Unvisited,
}

/// The members a side of a Shuffle's MergeJoin has over its data source, from
/// the lowest up, and what the top one hands the join.
#[cfg(feature = "tiforth")]
struct SortedSide {
    members: Vec<Member>,
    output: Option<tiforth_sql_projection::MemberOutput>,
}

/// Where the root of an [`Open`] stands to a Shuffle among its members.
#[cfg(feature = "tiforth")]
#[derive(Clone, Default)]
enum Lanes {
    /// It has none, or a stage above it.
    #[default]
    None,
    /// Below its Sort, which splits the rows by these columns among so many
    /// tasks.
    Below(Vec<usize>, NonZeroUsize),
    /// In its workers. Each is a task, and has the rows of its keys in order.
    Within,
    /// Above it: the rows of the tasks come in no order.
    Above,
}

/// The causes a segment over another one records where the two could not
/// run as one chain yet (#refine:#189 C1b), in its root's receipt
/// (`segment_cut`):
///
/// - `segment.chain_tasks`: a Limit or a StreamAgg over a Projection of
///   several tasks, such a Projection over a Limit, a StreamAgg or a Sort, or
///   a HashAgg of several input tasks over a Limit or a MaxOneRow, which
///   run on one task. The tasks would pass
///   their rows on in no order, and TiForth's Limit counts rows, and its
///   StreamAgg closes groups, as they come; one task would take the native
///   workers' parallelism away. Or an aggregate over another one that hands
///   up its result on other tasks than the upper one reads it on. Also a
///   Projection that computes a value on more tasks than probe the join below
///   it, or a HashAgg of other input tasks: they would run on the probe's. A
///   Projection over a Limit over a join does run on the probe tasks, unless it
///   computes and these take turns to count (`PlannedJoin::takes_turns`). And a
///   Projection of more tasks than read the side of the join it is on. Or a
///   Window over a member of several tasks, except in the workers of a Shuffle.
/// - `segment.chain_declaration`: the member does not bind over the declared
///   output of the one below.
/// - `segment.chain_session`: the native Limit or MaxOneRow above a member
///   that depends on a session effect decides how many of its rows that one
///   evaluates, through a StreamAgg too, where a Selection does as well,
///   unless a Selection hands up one row at a time; a native aggregate, Sort,
///   TopN, Window, UnionAll or join hands such a member above it as many rows as it asks
///   for, where this one's pages have more or fewer; and TiForth runs a member
///   that asks for a host service, a session effect or not, on one task, which
///   a HashAgg of several input tasks above it, or of several merge tasks
///   below it, is not, nor the probe tasks of a join below it, nor several
///   tasks that read a side of one. A HashJoin reads its sides at once: the
///   session effects of a member on one stay in its own segment.
/// - `segment.chain_shape`: a StreamAgg or a Window over a join: the join's run
///   goes on reading while they hand up rows. An aggregate, a Sort, a TopN or a
///   Window over a Limit or a MaxOneRow over a join: only a join's own run ends
///   once its Limit has its rows (`tiforth_enough`). A Limit of no rows over a
///   join, whose native executor does not read the join. A Limit or a MaxOneRow
///   over a member of a segment that starts with a UnionAll, whose other
///   branches would go on. Also a join or a UnionAll over a segment of other
///   members than Selections and Projections.
/// - `segment.chain_prefix`: a TopN over a prefix index stops its input
///   itself.
/// - `segment.chain_rows`: a Sort, a TopN, a Window or a Limit over such ones
///   alone. Each hands up its input's cells out of the host's own chunks
///   (docs/requirements.md#declared-not-null-at-host-receipt), and in one
///   segment they would hand them up no cheaper.
///
/// A segment over a UnionAll that stays the host's records none: a join's,
/// or that of a Sort, a TopN or a Window where no branch computes.
#[cfg(feature = "tiforth")]
pub(super) const CHAIN_CUTS: [&str; 6] = [
    "segment.chain_tasks",
    "segment.chain_declaration",
    "segment.chain_session",
    "segment.chain_shape",
    "segment.chain_prefix",
    "segment.chain_rows",
];

/// How a node meets the segment below it.
#[cfg(feature = "tiforth")]
enum Join {
    /// It is the chain's new root.
    Chained(Bound),
    /// It starts a segment over the one below, for this cause.
    Cut(&'static str),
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
        /// What it reads, as TiForth lays it out.
        read: tiforth_sql_projection::MemberOutput,
    },
    /// As [`Self::Limit::read`].
    MaxOneRow(tiforth_sql_projection::MemberOutput),
    Expand(tiforth_sql_projection::PlannedBinding),
    /// The lowest member of its segment, over one native input for each
    /// branch.
    Union(BoundUnion),
    /// A Shuffle, or its receiver.
    Shuffle {
        /// The workers a Shuffle has.
        workers: Option<usize>,
        /// As [`Self::Limit::read`].
        read: tiforth_sql_projection::MemberOutput,
    },
    /// An aggregate, or a Sort, a TopN or a Window over another member.
    Stage(tiforth_sql_count::PlannedStage),
    /// The lowest member of its segment, over two native inputs.
    /// A HashJoin or a MergeJoin.
    Join(Box<PlannedJoin>),
    /// A Sort or a TopN over the segment's native input.
    Sort(tiforth_sort::PlannedSort),
    /// A Window over the segment's native input.
    Window(tiforth_window::PlannedWindow),
}

/// A UnionAll of a segment.
#[cfg(feature = "tiforth")]
#[derive(Clone, Debug)]
struct BoundUnion {
    /// The pages it hands on.
    pages: arrow_schema::SchemaRef,
    /// The workers of its native UnionExec.
    concurrency: usize,
    /// The tasks that take its rows, once its segment is closed.
    tasks: NonZeroUsize,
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
impl Member {
    /// Whether the join it is reads its child `side` as an input
    /// ([`PlannedJoin::reads`]).
    fn reads(&self, side: usize) -> bool {
        matches!(&self.bound, BoundMember::Join(join) if join.reads(side))
    }
}

#[cfg(feature = "tiforth")]
impl BoundMember {
    /// It as a stage, which other members can stand above; `None` for one
    /// that is a pipe, and for a Sort, a TopN or a Window that stays alone.
    fn stage(&self) -> Option<&tiforth_sql_count::PlannedStage> {
        match self {
            Self::Stage(stage) => Some(stage),
            Self::Sort(sort) => sort.stage(),
            Self::Window(window) => window.stage(),
            _ => None,
        }
    }

    /// It as a member of a fragment; `None` for a stage, a join and a
    /// UnionAll.
    fn in_fragment(&self) -> Option<tiforth_sql_projection::MemberBinding<'_>> {
        use tiforth_sql_projection::MemberBinding;
        Some(match self {
            Self::Selection(binding) | Self::Expand(binding) | Self::Projection { binding, .. } => {
                MemberBinding::Bound(binding)
            }
            Self::Limit { read, .. } | Self::MaxOneRow(read) | Self::Shuffle { read, .. } => {
                MemberBinding::Passing(read)
            }
            Self::Stage(_) | Self::Sort(_) | Self::Window(_) | Self::Union(_) | Self::Join(_) => {
                return None;
            }
        })
    }
}

#[cfg(feature = "tiforth")]
impl Open {
    /// Why its members cannot be those of a join's segment on the side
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
            if !binding.can_chain() || (binding.on_one_task() && tasks.get() > 1) {
                return Some("segment.chain_session");
            }
        }
        self.output.is_none().then_some("segment.chain_declaration")
    }

    /// Makes `member`, which hands up `output`, its root.
    fn push(&mut self, member: Member, output: Option<tiforth_sql_projection::MemberOutput>) {
        self.lanes = match (std::mem::take(&mut self.lanes), member.bound.stage()) {
            (Lanes::Below(..), _) => Lanes::Within,
            (Lanes::Above, Some(_)) => Lanes::None,
            (lanes, _) => lanes,
        };
        self.members.push(member);
        self.output = output;
    }

    /// Its members above the last one that is `below`.
    fn above(&self, below: impl Fn(&BoundMember) -> bool) -> &[Member] {
        let last = self.members.iter().rposition(|member| below(&member.bound));
        &self.members[last.map_or(0, |at| at + 1)..]
    }

    /// Whether each member hands up the cells of its input, and each branch
    /// of the UnionAll it starts with too.
    fn keeps_rows(&self) -> bool {
        self.members.iter().all(|member| {
            matches!(
                member.bound,
                BoundMember::Sort(_)
                    | BoundMember::Window(_)
                    | BoundMember::Limit { .. }
                    | BoundMember::Union(_)
            )
        }) && self.branches.iter().flatten().all(Self::keeps_rows)
    }

    /// Whether it starts with a UnionAll.
    fn over_union(&self) -> bool {
        matches!(
            self.members.first(),
            Some(Member {
                bound: BoundMember::Union(_),
                ..
            })
        )
    }

    /// Whether it is a UnionAll that no member above it has joined: closed
    /// now, it is the host's.
    fn lone_union(&self) -> bool {
        self.over_union() && self.members.len() == 1
    }

    /// What the segment over it records where `cause` keeps the two apart:
    /// nothing over a node of the host.
    fn recorded(&self, cause: &'static str) -> Option<&'static str> {
        (!self.lone_union()).then_some(cause)
    }

    /// The tasks a stage over it that reads its whole input takes its rows
    /// on: of a UnionAll's, as many as its branches' Projections have.
    fn input_tasks(&self) -> NonZeroUsize {
        match self.stage() {
            None if self.over_union() && !self.bindings().any(|binding| binding.on_one_task()) => {
                let branches = self.branches.iter().flatten();
                let tasks = branches.map(Self::projection_tasks).max();
                tasks.map_or(self.tasks(), |tasks| tasks.max(self.tasks()))
            }
            _ => self.tasks(),
        }
    }

    /// The tasks that take the rows of the UnionAll it starts with: those of
    /// its lowest stage or, without one, of its members.
    fn union_tasks(&self) -> NonZeroUsize {
        let mut stages = self
            .members
            .iter()
            .filter_map(|member| member.bound.stage());
        stages
            .next()
            .map_or_else(|| self.input_tasks(), |stage| stage.input_tasks())
    }

    /// The members a member over them joins into one fragment: those above
    /// its top stage or, without one, its join.
    fn fragment(&self) -> &[Member] {
        self.above(|member| {
            member.stage().is_some()
                || matches!(member, BoundMember::Join(_) | BoundMember::Union(_))
        })
    }

    /// Its top stage.
    fn stage(&self) -> Option<&tiforth_sql_count::PlannedStage> {
        (self.members.iter().rev()).find_map(|member| member.bound.stage())
    }

    /// Its join, where the probe tasks of that run a member over it.
    fn join(&self) -> Option<&PlannedJoin> {
        match self.members.first() {
            Some(Member {
                bound: BoundMember::Join(join),
                ..
            }) if self.stage().is_none() => Some(join),
            _ => None,
        }
    }

    /// The tasks a member over it runs on, where they are the probe tasks of
    /// its join.
    fn probe_tasks(&self) -> Option<NonZeroUsize> {
        self.join().map(|join| join.probe_tasks())
    }

    /// Whether its top stage is a StreamAgg or a Window, which hands up rows
    /// while it reads.
    fn streams(&self) -> bool {
        self.stage().is_some_and(|below| below.is_stream())
    }

    /// Whether the rows of its top member are in the order a StreamAgg, a
    /// Sort or a TopN gave them, or a Limit counted them in, that several
    /// tasks would lose.
    fn is_ordered(&self) -> bool {
        match self.stage() {
            Some(_) if !matches!(self.lanes, Lanes::None) => false,
            Some(below) => below.is_stream() || below.is_order(),
            None => self.has_limit(),
        }
    }

    /// Whether a member evaluates session effects while the segment hands up
    /// rows: a HashAgg, a Sort and a TopN have read their whole input before.
    fn has_session_effects(&self) -> bool {
        let reads_all =
            |member: &BoundMember| member.stage().is_some_and(|stage| !stage.is_stream());
        self.above(reads_all)
            .iter()
            .any(|member| match &member.bound {
                BoundMember::Selection(binding) | BoundMember::Projection { binding, .. } => {
                    !binding.can_chain()
                }
                _ => false,
            })
    }

    /// Whether the top Selection of its top fragment, if any, hands up one row
    /// at a time.
    fn selects_row_by_row(&self) -> bool {
        let top = self.bindings().rev().find(|binding| binding.is_selection());
        top.is_some_and(|binding| binding.selects_row_by_row())
    }

    /// The bindings of its top fragment's Selections, Projections and Expands,
    /// from the lowest up.
    fn bindings(
        &self,
    ) -> impl DoubleEndedIterator<Item = &tiforth_sql_projection::PlannedBinding> + '_ {
        self.fragment()
            .iter()
            .filter_map(|member| match &member.bound {
                BoundMember::Selection(binding)
                | BoundMember::Expand(binding)
                | BoundMember::Projection { binding, .. } => Some(binding),
                _ => None,
            })
    }

    fn has_limit(&self) -> bool {
        self.fragment()
            .iter()
            .any(|member| matches!(member.bound, BoundMember::Limit { .. }))
    }

    /// Whether a member counts the rows it reads, which without a stage below
    /// it one task does.
    fn counts_rows(&self) -> bool {
        let counts = |member: &Member| matches!(member.bound, BoundMember::MaxOneRow(_));
        self.has_limit() || self.fragment().iter().any(counts)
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

    /// Whether a segment without a stage runs several tasks: a Projection's
    /// native executor has several workers, and no member that counts its rows
    /// makes it one.
    fn several_tasks(&self) -> bool {
        self.stage().is_none() && !self.counts_rows() && self.projection_tasks().get() > 1
    }

    /// The most workers a native executor of its Projections has.
    fn projection_tasks(&self) -> NonZeroUsize {
        let tasks = self
            .members
            .iter()
            .filter_map(|member| match &member.bound {
                BoundMember::Projection { tasks, .. } => Some(tasks.tasks),
                _ => None,
            });
        tasks.max().unwrap_or(NonZeroUsize::MIN)
    }

    /// The tasks its rows come on, as its driver runs it (`pull_tasks`).
    fn tasks(&self) -> NonZeroUsize {
        match self.stage() {
            Some(below) => below.result_tasks(),
            None if self.counts_rows() || self.bindings().any(|binding| binding.on_one_task()) => {
                NonZeroUsize::MIN
            }
            None => self.probe_tasks().unwrap_or(self.projection_tasks()),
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
        if matches!(plan, PhysicalPlan::Shuffle(_)) {
            return self.visit_shuffle(plan, context);
        }
        match plan {
            PhysicalPlan::CTE(cte) => {
                self.visit_closed(&mut cte.seed_plan, self.descend(context))?;
                if let Some(recursive) = cte.recur_plan.as_mut() {
                    let part = Context {
                        reopen: true,
                        ..self.descend(context)
                    };
                    self.visit_closed(recursive, part)?;
                }
            }
            PhysicalPlan::ShuffleReceiver(receiver) if !self.source_closed.get() => {
                self.visit_closed(&mut receiver.data_source, self.descend(context))?;
            }
            _ => {}
        }
        // Decided before its children, whose contexts depend on it.
        let join = Operator::of_join(plan)
            .map(|operator| self.decide_join(plan, operator, context))
            .transpose()?;
        let contexts = (0..plan.children().len())
            .map(|index| match &join {
                Some(Decision::Bound { member, .. }) if member.reads(index) => {
                    Context::on_join_lane(context)
                }
                _ => self.child_context(plan, index, context),
            })
            .collect::<Vec<_>>();
        let mut opens = Vec::with_capacity(contexts.len());
        for (child, child_context) in plan.base_mut().children_mut().iter_mut().zip(contexts) {
            opens.push(self.visit(child, child_context)?);
        }
        if matches!(plan, PhysicalPlan::UnionAll(_)) && self.decided_unbound(context).is_none() {
            if let Some((bound, output)) = self.bind_union(plan)? {
                return Ok(Some(Open {
                    members: vec![Member {
                        plan_id: plan.id(),
                        bound: BoundMember::Union(bound),
                    }],
                    sides: Default::default(),
                    branches: opens,
                    reopen: context.reopen,
                    output: Some(output),
                    cut: None,
                    lanes: Lanes::None,
                }));
            }
        }
        if let Some(decision) = join {
            let mark = match decision {
                Decision::Bound { member, output, .. } => {
                    let open = Open {
                        members: vec![member],
                        sides: vec![Vec::new(), Vec::new()],
                        branches: Vec::new(),
                        reopen: context.reopen,
                        output,
                        cut: None,
                        lanes: Lanes::None,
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
        let mut below = opens.pop().flatten();
        // Neither computes: the UnionAll below stays the host's.
        if matches!(operator, Operator::Limit | Operator::MaxOneRow) {
            if let Some(union) = below.take_if(|below| below.lone_union()) {
                self.close(&mut plan.base_mut().children_mut()[0], union);
            }
        }
        match self.decide(plan, operator, context, below.as_ref())? {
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
                            branches: Vec::new(),
                            reopen: context.reopen,
                            output: None,
                            cut,
                            lanes: Lanes::None,
                        }
                    }
                };
                open.push(member, output);
                Ok(Some(open))
            }
        }
    }

    /// `open`, the segment of the join `plan` bound over its children's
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
        let Some(BoundMember::Join(native)) = open.members.first().map(|join| &join.bound) else {
            return Err(DriverError::from(crate::ExecError::internal(
                "a TiForth join segment starts with another member",
            )));
        };
        // Not the inner side of an IndexJoin or an Apply, which the host runs.
        let reads = [0, 1].map(|side| native.reads(side));
        let mut declared = [None, None];
        for (side, below) in opens.iter_mut().enumerate() {
            let Some(segment) = below.as_ref().filter(|_| reads[side]) else {
                continue;
            };
            match segment.side_cut(native.side_tasks(side)) {
                None => {
                    declared[side] = segment.output.clone();
                    // Why it did not chain further down.
                    open.cut = open.cut.or(segment.cut);
                }
                Some(cause) => {
                    open.cut = open.cut.or(segment.recorded(cause));
                    if let Some(below) = below.take() {
                        self.close(&mut plan.base_mut().children_mut()[side], below);
                    }
                }
            }
        }
        if declared.iter().any(Option::is_some) {
            // A decline is not the join's: it stays bound over the native
            // output.
            let (bound, _) = tiforth_routes::noted(|| self.bind_join(plan, context, declared))?;
            match bound {
                Some(join) => {
                    open.output = join.output(&meta(self.ctx, plan, plan_schema(plan)?));
                    open.members[0].bound = BoundMember::Join(Box::new(join));
                    for (side, below) in opens.iter_mut().enumerate() {
                        if let Some(below) = below.take_if(|_| reads[side]) {
                            open.sides[side] = below.members;
                        }
                    }
                }
                None => open.cut = open.cut.or(Some("segment.chain_declaration")),
            }
        }
        self.close_children(plan, opens);
        Ok(open)
    }

    /// [`Self::visit`] for the Shuffle `plan`. Where TiForth runs its whole
    /// worker, that and the Shuffle join the segment its data source roots, or
    /// start one: the Sort splits the rows, and a worker is a task
    /// ([`Lanes`]). Else the Shuffle runs natively, over the segments in its
    /// workers.
    fn visit_shuffle(
        &self,
        plan: &mut PhysicalPlan,
        context: Context,
    ) -> Result<Option<Open>, DriverError> {
        let below = self.descend(context);
        let joins = is_shuffled_join(plan);
        let lanes = self.lanes_of(plan);
        let mut sources_closed = false;
        if let (Some(lanes), true) = (lanes, joins) {
            match self.visit_shuffled_join(plan, lanes, context)? {
                Shuffled::Bound(open) => return Ok(Some(open)),
                Shuffled::Closed => sources_closed = true,
                Shuffled::Unvisited => {}
            }
        } else if let Some(lanes) = lanes {
            sources_closed = true;
            let mut source = match receiver_mut(&mut plan.base_mut().children_mut()[0]) {
                Some(source) => self.visit(source, below)?,
                None => None,
            };
            if let Some(open) = self.join_shuffle(plan, lanes, context, &mut source)? {
                return Ok(Some(open));
            }
            let closed = receiver_mut(&mut plan.base_mut().children_mut()[0]).zip(source);
            if let Some((root, open)) = closed {
                self.close(root, open);
            }
        }
        // Whether the data sources are decided.
        let outer = self.source_closed.replace(sources_closed);
        let visited = (plan.base_mut().children_mut().iter_mut())
            .try_for_each(|worker| self.visit_closed(worker, below));
        self.source_closed.set(outer);
        visited?;
        let native = |reason, cause| TiForthMark::Native {
            reason,
            cause: tiforth_routes::Cause::Borrowed(cause),
            cut: self.cut.clone(),
        };
        plan.base_mut().tiforth = match (self.deferred, self.inputs.switch, lanes) {
            (true, _, _) => TiForthMark::Unplanned,
            (_, false, _) => native(SWITCH_OFF, ""),
            (_, _, None) => native("R44", "shuffle.no_route"),
            _ => native("R44", "shuffle.worker"),
        };
        Ok(None)
    }

    /// The workers of the Shuffle `plan` as tasks of a segment; `None` where
    /// TiForth has no Shuffle.
    fn lanes_of(&self, plan: &PhysicalPlan) -> Option<NonZeroUsize> {
        let PhysicalPlan::Shuffle(shuffle) = plan else {
            return None;
        };
        let decides = !self.deferred && self.inputs.switch;
        let splits = shuffle.splitter_type == PartitionSplitterType::Hash
            && (shuffle.by_item_arrays.len() == 1 || is_shuffled_join(plan));
        (decides && splits)
            .then(|| NonZeroUsize::new(shuffle.concurrency))
            .flatten()
    }

    /// [`Self::visit_shuffle`] for the Shuffle `plan` of `workers` workers, each
    /// a MergeJoin over two Sorts: the join starts a segment, whose sides are
    /// the Sorts, the receivers and the members of the segments the data
    /// sources root. Each Sort splits its side among the join's tasks, by one
    /// hash of both sides' keys.
    fn visit_shuffled_join(
        &self,
        plan: &mut PhysicalPlan,
        workers: NonZeroUsize,
        context: Context,
    ) -> Result<Shuffled, DriverError> {
        let join = &mut plan.base_mut().children_mut()[0];
        let Some(operator) = Operator::of_join(join) else {
            return Ok(Shuffled::Unvisited);
        };
        let tasks = match self.decide_join(join, operator, context)? {
            Decision::Bound {
                member:
                    Member {
                        bound: BoundMember::Join(native),
                        ..
                    },
                ..
            } => native.shuffle_tasks(workers),
            _ => return Ok(Shuffled::Unvisited),
        };
        let below = Context::on_join_lane(context);
        let mut cut = None;
        let mut sides = Vec::with_capacity(2);
        for sort in join.base_mut().children_mut() {
            let Some(source) = receiver_mut(sort) else {
                return Ok(Shuffled::Unvisited);
            };
            let mut open = self.visit(source, below)?;
            // The Sort takes its input on the tasks it comes on.
            let apart = |open: &mut Open| {
                let cause = open.side_cut(open.input_tasks());
                cut = cut.or(cause.and_then(|cause| open.recorded(cause)).or(open.cut));
                cause.is_some()
            };
            if let Some(open) = open.take_if(apart) {
                self.close(source, open);
            }
            sides.push(open);
        }
        let mut sorted = Vec::with_capacity(2);
        for (side, source) in sides.iter_mut().enumerate() {
            sorted.push(self.sort_side(plan, side, tasks, source)?);
        }
        let bound = match <[_; 2]>::try_from(sorted) {
            Ok([Some(left), Some(right)]) => {
                let outputs = [left.output.clone(), right.output.clone()];
                let join = only_child(plan)?;
                let result = meta(self.ctx, join, plan_schema(join)?);
                let (bound, _) = tiforth_routes::noted(|| {
                    // The Shuffle reads what the join hands up.
                    self.bind_join(join, context, outputs).map(|bound| {
                        let join = bound?.shuffled(tasks);
                        let output = join.output(&result);
                        Some((join, output.or_decline_as("R24", "input.field_type")?))
                    })
                })?;
                bound.map(|(join, output)| (join, output, [left, right]))
            }
            _ => None,
        };
        let Some((join, output, sorted)) = bound else {
            let sorts = plan.base_mut().children_mut()[0].base_mut().children_mut();
            for (sort, open) in sorts.iter_mut().zip(sides) {
                if let Some((source, open)) = receiver_mut(sort).zip(open) {
                    self.close(source, open);
                }
            }
            return Ok(Shuffled::Closed);
        };
        let below = sides.into_iter().map(|open| open.map(|open| open.members));
        let sides = below.zip(sorted).map(|(below, sorted)| {
            let mut members = below.unwrap_or_default();
            members.extend(sorted.members);
            members
        });
        let node = only_child(plan)?;
        let mut open = Open {
            members: Vec::new(),
            sides: sides.collect(),
            branches: Vec::new(),
            reopen: context.reopen,
            output: None,
            cut,
            lanes: Lanes::None,
        };
        let member = |plan: &PhysicalPlan, bound| Member {
            plan_id: plan.id(),
            bound,
        };
        open.push(
            member(node, BoundMember::Join(Box::new(join))),
            Some(output.clone()),
        );
        let shuffle = BoundMember::Shuffle {
            workers: Some(workers.get()),
            read: output.clone(),
        };
        open.push(member(plan, shuffle), Some(output));
        open.lanes = Lanes::Above;
        Ok(Shuffled::Bound(open))
    }

    /// The receiver and the Sort on the side `side` of the MergeJoin in the
    /// workers of the Shuffle `plan`, over `source`, the segment its data
    /// source roots, if any: the Sort splits its rows among `tasks` tasks.
    /// `None` where one stays out.
    fn sort_side(
        &self,
        plan: &PhysicalPlan,
        side: usize,
        tasks: NonZeroUsize,
        source: &Option<Open>,
    ) -> Result<Option<SortedSide>, DriverError> {
        let (PhysicalPlan::Shuffle(shuffle), Some(sort)) =
            (plan, only_child(plan)?.children().get(side))
        else {
            return Ok(None);
        };
        let receiver = only_child(sort)?;
        let input = meta(self.ctx, receiver, executor_schema(receiver)?);
        // The Sort stands over the members of `source`, which stay there.
        let input_tasks = source.as_ref().map(Open::input_tasks);
        let declared = match source {
            Some(open) => open.output.clone(),
            None => tiforth_sql_projection::MemberOutput::of_input(&input),
        };
        let keys = &shuffle.by_item_arrays[side];
        let (Some(declared), Some(keys)) = (declared, self.split_columns(keys, &input)?) else {
            return Ok(None);
        };
        let PhysicalPlan::Sort(_) = sort else {
            return Ok(None);
        };
        let order = self.sort_keys(sort, &input)?;
        let schema = executor_schema(sort)?;
        // The execution takes the split of its join instead of this one.
        let lanes = (tasks.get() > 1).then_some((&keys[..], tasks));
        let input_tasks = input_tasks.unwrap_or(NonZeroUsize::MIN);
        let (bound, _) = tiforth_routes::noted(|| {
            let tasks = input_tasks;
            let bound =
                tiforth_sort::plan_over(sort, &schema, &order, &input, &declared, tasks, lanes);
            Ok::<_, DriverError>(bound)
        })?;
        Ok(bound.map(|(stage, output)| SortedSide {
            members: vec![
                Member {
                    plan_id: receiver.id(),
                    bound: BoundMember::Shuffle {
                        workers: None,
                        read: declared,
                    },
                },
                Member {
                    plan_id: sort.id(),
                    bound: BoundMember::Stage(stage),
                },
            ],
            output: Some(output),
        }))
    }

    /// The columns of `input` that the keys `keys` of a Shuffle are.
    fn split_columns(
        &self,
        keys: &[Expression],
        input: &BaseExecutorV2,
    ) -> Result<Option<Vec<usize>>, DriverError> {
        let keys = self.expressions(keys, input.schema())?;
        let slot = |key: &Expression| match key {
            Expression::Column(column) => usize::try_from(column.index).ok(),
            _ => None,
        };
        Ok(keys.iter().map(slot).collect())
    }

    /// The Shuffle `plan` of `lanes` workers, and those, over `source`, the
    /// segment its data source roots, if any. `None` where a member stays out,
    /// and `source` as it was.
    fn join_shuffle(
        &self,
        plan: &PhysicalPlan,
        lanes: NonZeroUsize,
        context: Context,
        source: &mut Option<Open>,
    ) -> Result<Option<Open>, DriverError> {
        // The worker, from its root down to the receiver.
        let mut nodes = vec![only_child(plan)?];
        while !matches!(nodes[nodes.len() - 1], PhysicalPlan::ShuffleReceiver(_)) {
            nodes.push(only_child(nodes[nodes.len() - 1])?);
        }
        let receiver = nodes[nodes.len() - 1];
        let input = meta(self.ctx, receiver, executor_schema(receiver)?);
        let mut open = source.take().unwrap_or_else(|| Open {
            members: Vec::new(),
            sides: Default::default(),
            branches: Vec::new(),
            reopen: context.reopen,
            output: tiforth_sql_projection::MemberOutput::of_input(&input),
            cut: None,
            lanes: Lanes::None,
        });
        let before = (open.members.len(), open.output.clone(), open.lanes.clone());
        if self.join_workers(plan, &nodes, lanes, context, &input, &mut open)? {
            return Ok(Some(open));
        }
        open.members.truncate(before.0);
        (open.output, open.lanes) = (before.1, before.2);
        *source = (before.0 > 0).then_some(open);
        Ok(None)
    }

    /// Whether `nodes`, the worker of the Shuffle `plan` from its root down to
    /// its receiver, whose output is `input`, and the Shuffle joined `open`.
    fn join_workers(
        &self,
        plan: &PhysicalPlan,
        nodes: &[&PhysicalPlan],
        lanes: NonZeroUsize,
        context: Context,
        input: &BaseExecutorV2,
        open: &mut Open,
    ) -> Result<bool, DriverError> {
        let PhysicalPlan::Shuffle(shuffle) = plan else {
            return Ok(false);
        };
        let Some(keys) = self.split_columns(&shuffle.by_item_arrays[0], input)? else {
            return Ok(false);
        };
        // `None` where the member below declares no output, which nothing joins.
        let shuffle = |plan: &PhysicalPlan, workers, open: &Open| {
            Some(Member {
                plan_id: plan.id(),
                bound: BoundMember::Shuffle {
                    workers,
                    read: open.output.clone()?,
                },
            })
        };
        let Some((receiver, workers)) = nodes.split_last() else {
            return Ok(false);
        };
        let Some(receiver) = shuffle(receiver, None, open) else {
            return Ok(false);
        };
        open.push(receiver, open.output.clone());
        open.lanes = Lanes::Below(keys, lanes);
        for node in workers.iter().rev() {
            let Some(operator) = Operator::of(node) else {
                return Ok(false);
            };
            // Any other would run once in each worker, not on all its rows.
            let splits = matches!(open.lanes, Lanes::Below(..));
            let runs = match operator {
                Operator::Sort => splits,
                Operator::Window
                | Operator::StreamAgg
                | Operator::Projection
                | Operator::Selection => !splits,
                _ => false,
            };
            if !runs {
                return Ok(false);
            }
            let child = only_child(node)?;
            let input = meta(self.ctx, child, executor_schema(child)?);
            let (joined, _) = tiforth_routes::noted(|| {
                let joined = self.chain(node, operator, context, open, &input);
                // The native binding of a worker that stays out notes its own.
                tiforth_routes::forget();
                joined
            })?;
            let Join::Chained(bound) = joined else {
                return Ok(false);
            };
            let member = Member {
                plan_id: node.id(),
                bound: bound.member,
            };
            open.push(member, bound.output);
        }
        let Some(member) = shuffle(plan, Some(lanes.get()), open) else {
            return Ok(false);
        };
        open.push(member, open.output.clone());
        open.lanes = Lanes::Above;
        Ok(true)
    }

    /// [`Self::visit`] for a plan nothing above it joins.
    fn visit_closed(&self, plan: &mut PhysicalPlan, context: Context) -> Result<(), DriverError> {
        if let Some(open) = self.visit(plan, context)? {
            self.close(plan, open);
        }
        Ok(())
    }

    /// The context of every node below `context`'s, before its parent's
    /// role for it is applied.
    fn descend(&self, context: Context) -> Context {
        Context {
            union_scan_reader: false,
            ..context
        }
    }

    /// The context of `plan`'s child `index`, `plan` in `context`.
    fn child_context(&self, plan: &PhysicalPlan, index: usize, context: Context) -> Context {
        let mut below = self.descend(context);
        match plan {
            PhysicalPlan::UnionScan(_) => below.union_scan_reader = true,
            PhysicalPlan::Apply(apply) if index == apply.hash_join.inner_child_idx => {
                below.reopen = true;
            }
            PhysicalPlan::IndexJoin(join) if index == join.inner_child_idx => below.reopen = true,
            PhysicalPlan::IndexHashJoin(join)
                if index == join.physical_index_join.inner_child_idx =>
            {
                below.reopen = true;
            }
            _ => {}
        }
        below
    }

    /// Whether a Projection's native ProjectionExec, built now, may run
    /// workers.
    fn workers_allowed(&self) -> bool {
        !self.inputs.in_write_stmt && !self.locked.get()
    }

    /// The UnionAll `plan` as a member, and the output it hands the one above
    /// it: that of the native UnionExec, whose every branch hands up cells of
    /// its own types. `None` where a branch's pages have another layout, or
    /// TiForth cannot declare them.
    fn bind_union(
        &self,
        plan: &PhysicalPlan,
    ) -> Result<Option<(BoundUnion, tiforth_sql_projection::MemberOutput)>, DriverError> {
        #[cfg(test)]
        if HOST_UNIONS.get() > 0 {
            return Ok(None);
        }
        let output = |plan: &PhysicalPlan, schema: Arc<Schema>| {
            // Its pages have one layout for every branch, whatever each reads.
            let meta = meta(self.ctx, plan, schema).with_stored(false);
            tiforth_sql_projection::MemberOutput::of_input(&meta)
        };
        // A decline is no node's.
        let (bound, _) = tiforth_routes::noted(|| {
            let Some(output_of_all) = output(plan, plan_schema(plan)?) else {
                return Ok(None);
            };
            for branch in plan.children() {
                let read = output(branch, executor_schema(branch)?);
                if !read.is_some_and(|read| output_of_all.takes(&read, false)) {
                    return Ok(None);
                }
            }
            Ok::<_, DriverError>(Some(output_of_all))
        })?;
        let Some(output) = bound else {
            return Ok(None);
        };
        let Some(pages) = output.page_schema() else {
            return Ok(None);
        };
        let bound = BoundUnion {
            pages,
            // Go `UnionConcurrency()` is the executor concurrency.
            concurrency: self.ctx.executor_concurrency(),
            tasks: NonZeroUsize::MIN,
        };
        Ok(Some((bound, output)))
    }

    /// The decision for `plan`, a `operator` in `context` over the segment
    /// `below`, if its child is bound.
    fn decide(
        &self,
        plan: &PhysicalPlan,
        operator: Operator,
        context: Context,
        below: Option<&Open>,
    ) -> Result<Decision, DriverError> {
        if let Some(decision) = self.decided_unbound(context) {
            return Ok(decision);
        }
        // Every binder declines at the check it notes. An error left is a
        // malformed plan, and the statement fails with it.
        let (bound, noted) = tiforth_routes::noted(|| self.bind(plan, operator, context, below))?;
        // The member above opens over the columns of the native executor.
        #[cfg(debug_assertions)]
        if let Some(output) = bound.as_ref().and_then(|bound| bound.output.as_ref()) {
            let columns = executor_schema(plan)?.len();
            assert_eq!(
                output.computed().len(),
                columns,
                "of plan node {}",
                plan.id()
            );
        }
        Ok(match bound {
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
        })
    }

    /// The decision for a node in `context` that needs no binding: the cut
    /// binds nothing, or the statement's switch or the context keeps it
    /// native.
    fn decided_unbound(&self, context: Context) -> Option<Decision> {
        let refuse = |(reason, cause): (&'static str, &'static str)| {
            Decision::Native(reason, tiforth_routes::Cause::Borrowed(cause))
        };
        if self.deferred {
            return Some(Decision::Deferred);
        }
        if !self.inputs.switch {
            return Some(refuse((SWITCH_OFF, "")));
        }
        context.admits().err().map(refuse)
    }

    /// A `operator` whose binder declined at the check it `noted`.
    fn declined(operator: Operator, noted: Option<Noted>) -> Decision {
        match noted {
            Some((reason, cause)) => Decision::Native(reason, cause),
            None => Decision::Native(
                operator.reason(),
                tiforth_routes::Cause::Borrowed("unrecorded"),
            ),
        }
    }

    /// The decision for the join `plan`, a `operator`, in `context`.
    fn decide_join(
        &self,
        plan: &PhysicalPlan,
        operator: Operator,
        context: Context,
    ) -> Result<Decision, DriverError> {
        if let Some(decision) = self.decided_unbound(context) {
            return Ok(decision);
        }
        #[cfg(test)]
        if NATIVE_JOINS.get() > 0 || operator == Operator::Apply && NATIVE_APPLIES.get() > 0 {
            let cause = tiforth_routes::Cause::Borrowed("policy.test_restriction");
            return Ok(Decision::Native("R55", cause));
        }
        let native = [None, None];
        let (bound, noted) = tiforth_routes::noted(|| self.bind_join(plan, context, native))?;
        let Some(join) = bound else {
            return Ok(Self::declined(
                operator,
                noted.map(|noted| operator.named(noted)),
            ));
        };
        Ok(Decision::Bound {
            output: join.output(&meta(self.ctx, plan, plan_schema(plan)?)),
            member: Member {
                plan_id: plan.id(),
                bound: BoundMember::Join(Box::new(join)),
            },
            join: false,
            cut: None,
        })
    }

    /// The join `plan` bound over what its children's executors produce, or,
    /// on a side with members of its segment, what the top one of them
    /// declares, in `sides`. It notes its declines as a HashJoin's.
    fn bind_join(
        &self,
        plan: &PhysicalPlan,
        context: Context,
        sides: [Option<tiforth_sql_projection::MemberOutput>; 2],
    ) -> Result<Option<PlannedJoin>, DriverError> {
        if join_binding::is_full_outer(plan) {
            return Ok(tiforth_routes::decline_as("R41", "hashjoin.full_outer"));
        }
        let (Some(join), [left, right]) = (JoinNode::of(plan, self.ctx), plan.children()) else {
            return Ok(tiforth_routes::impossible("hashjoin.child_count"));
        };
        let left = meta(self.ctx, left, executor_schema(left)?);
        let right = meta(self.ctx, right, executor_schema(right)?);
        let outer = if join.inner() == 0 { &right } else { &left };
        let outer = self.expressions(join.outer_conditions(), outer.schema())?;
        let columns = [&left, &right].map(|side| &side.schema().columns);
        let both = Schema::new(columns.into_iter().flatten().cloned().collect());
        let pairs = self.expressions(&join.pair_conditions, &both)?;
        join_binding::plan_join(
            plan,
            &join,
            [&left, &right],
            sides,
            join_binding::ResolvedConditions { outer, pairs },
            self.ctx,
            self.fresh_slots(context),
        )
        .transpose()
    }

    /// `plan` bound, with whether it joins the segment `below` and the
    /// output it hands a member above it; `None` when its binder declines,
    /// which noted why. A node over a fragment chains onto it where it can
    /// ([`Self::chain`]); where it cannot, it binds as it does over any
    /// child and records why ([`CHAIN_CUTS`]).
    fn bind(
        &self,
        plan: &PhysicalPlan,
        operator: Operator,
        context: Context,
        below: Option<&Open>,
    ) -> Result<Option<Bound>, DriverError> {
        let child = only_child(plan)?;
        // The schema the built child produces, which can differ from its
        // plan's (a UnionScan's or a Lock's): what the native operator
        // resolves against, and what the fragment reads at open.
        let input = meta(self.ctx, child, executor_schema(child)?);
        let mut cut = None;
        if let Some(open) = below {
            match self.chain(plan, operator, context, open, &input)? {
                Join::Chained(bound) => return Ok(Some(bound)),
                Join::Cut(cause) => cut = open.recorded(cause),
            }
            // The attempt's declines are not this binding's.
            tiforth_routes::forget();
        }
        let Some(mut member) = self.bind_alone(plan, operator, context, &input)? else {
            return Ok(None);
        };
        // The output it hands a member above it: over its child's output
        // as natively read (a Selection or a Limit passes it on). A Sort may
        // hand up fewer columns than it reads (`tiforth_sort::output_columns`).
        let handed = |stage: Option<&tiforth_sql_count::PlannedStage>| {
            stage.map_or(Ok(None), |stage| self.aggregate_output(plan, stage))
        };
        let output = match &mut member {
            BoundMember::Stage(aggregate) => self.aggregate_output(plan, aggregate)?,
            BoundMember::Sort(sort) => handed(sort.stage())?,
            BoundMember::Window(window) => handed(window.stage())?,
            member => tiforth_sql_projection::MemberOutput::of_input(&input)
                .and_then(|declared| handed_up(plan, member, input.schema(), declared)),
        };
        Ok(Some(Bound {
            member,
            join: false,
            output,
            cut,
        }))
    }

    /// The output the aggregate `plan`, bound as `aggregate`, hands a member
    /// above it.
    fn aggregate_output(
        &self,
        plan: &PhysicalPlan,
        aggregate: &tiforth_sql_count::PlannedStage,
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
        input: &BaseExecutorV2,
    ) -> Result<Join, DriverError> {
        let limits = operator == Operator::Limit && open.stage().is_none();
        let keeps_rows = matches!(
            operator,
            Operator::Sort | Operator::TopN | Operator::Window | Operator::Limit
        );
        if keeps_rows && !limits && open.keeps_rows() {
            return Ok(Join::Cut("segment.chain_rows"));
        }
        // The run of a stage has no end below it (`Enough`).
        let stage = matches!(
            operator,
            Operator::HashAgg
                | Operator::StreamAgg
                | Operator::Sort
                | Operator::TopN
                | Operator::Window
        );
        if stage && open.probe_tasks().is_some() && open.counts_rows() {
            return Ok(Join::Cut("segment.chain_shape"));
        }
        if matches!(operator, Operator::Sort | Operator::TopN) {
            return self.chain_sort(plan, open, input);
        }
        if operator == Operator::Window {
            return self.chain_window(plan, open, input);
        }
        if matches!(operator, Operator::HashAgg | Operator::StreamAgg) {
            if operator == Operator::StreamAgg {
                if open.probe_tasks().is_some() {
                    return Ok(Join::Cut("segment.chain_shape"));
                }
                if open.several_tasks() {
                    return Ok(Join::Cut("segment.chain_tasks"));
                }
            }
            return self.chain_aggregate(plan, open, input);
        }
        // What the native LimitExec or MaxOneRowExec pulls of its child's
        // rows decides which rows' session effects happen. A Selection that
        // hands up one row at a time computes none past those. Over a
        // StreamAgg, the native SelectionExec pulls as they do.
        let joins = match operator {
            Operator::Projection => true,
            Operator::Selection => !open.streams(),
            Operator::Limit | Operator::MaxOneRow => open.selects_row_by_row(),
            _ => false,
        };
        if open.has_session_effects() && !joins {
            return Ok(Join::Cut("segment.chain_session"));
        }
        let probe_tasks = open.probe_tasks();
        let streams = open.stage().is_none_or(|stage| stage.is_stream());
        let no_rows = matches!(plan, PhysicalPlan::Limit(limit) if limit.count == 0);
        if matches!(operator, Operator::Limit | Operator::MaxOneRow)
            && ((probe_tasks.is_some() && no_rows) || (open.over_union() && streams))
        {
            return Ok(Join::Cut("segment.chain_shape"));
        }
        let Some(declared) = open.output.as_ref() else {
            return Ok(Join::Cut("segment.chain_declaration"));
        };
        let slots = open.slots(self.fresh_slots(context));
        let bound = match (operator, plan) {
            (Operator::Limit, PhysicalPlan::Limit(limit)) => {
                // Over a join they are its probe's, and count together.
                if open.several_tasks() && probe_tasks.is_none() {
                    return Ok(Join::Cut("segment.chain_tasks"));
                }
                let output = executor_schema(plan)?;
                let columns = tiforth_sql_projection::limit_columns(&output, input.schema());
                columns.map(|_| BoundMember::Limit {
                    offset: limit.offset,
                    count: limit.count,
                    read: declared.clone(),
                })
            }
            (Operator::MaxOneRow, _) => Some(BoundMember::MaxOneRow(declared.clone())),
            (Operator::Selection, _) => self.bind_selection(plan, input, slots, declared)?,
            (Operator::Projection, _) => self.bind_projection(plan, input, slots, declared)?,
            (Operator::Expand, _) => self.bind_expand(plan, input, slots, declared)?,
            _ => None,
        };
        let Some(mut member) = bound else {
            return Ok(Join::Cut("segment.chain_declaration"));
        };
        let (chains, one_task) = match &member {
            BoundMember::Selection(binding) | BoundMember::Projection { binding, .. } => {
                (binding.can_chain(), binding.on_one_task())
            }
            _ => (true, false),
        };
        // A member that enters a session service sees each chunk of a join, a
        // UnionAll or a stage as the native one hands it up: with the rows it
        // asks for.
        let native_chunks = open.stage().is_some() || probe_tasks.is_some() || open.over_union();
        if !chains && native_chunks {
            return Ok(Join::Cut("segment.chain_session"));
        }
        if one_task
            && open
                .stage()
                .is_some_and(|below| below.result_tasks().get() > 1)
        {
            return Ok(Join::Cut("segment.chain_session"));
        }
        if let Some(probe_tasks) = probe_tasks {
            if one_task && probe_tasks.get() > 1 {
                return Ok(Join::Cut("segment.chain_session"));
            }
            let more_tasks = matches!(&member, BoundMember::Projection { binding, tasks, .. }
                if tasks.tasks > probe_tasks && binding.computes());
            if more_tasks {
                return Ok(Join::Cut("segment.chain_tasks"));
            }
        }
        if let BoundMember::Projection { binding, tasks, .. } = &member {
            // The Limits over a HashAgg count its groups, in any order, and so
            // do those over a join. Where its tasks take turns, one waits until
            // the others are done with the rows they counted, and that is above
            // the Limit: they would compute one after the other.
            let ordered = open.is_ordered()
                && (open.join()).is_none_or(|join| join.takes_turns() && binding.computes());
            if tasks.tasks.get() > 1 && !binding.on_one_task() && ordered {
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

    /// The Window `plan` over the members of `open`, as [`Self::chain`]: it
    /// reads their rows in order, on one task, or in the workers of a Shuffle.
    fn chain_window(
        &self,
        plan: &PhysicalPlan,
        open: &Open,
        input: &BaseExecutorV2,
    ) -> Result<Join, DriverError> {
        if open.probe_tasks().is_some() {
            return Ok(Join::Cut("segment.chain_shape"));
        }
        let (tasks, within) = (open.tasks(), matches!(open.lanes, Lanes::Within));
        if open.several_tasks() || (tasks.get() > 1 && !within) {
            return Ok(Join::Cut("segment.chain_tasks"));
        }
        let Some(declared) = open.output.clone() else {
            return Ok(Join::Cut("segment.chain_declaration"));
        };
        let Some(stage) = self.bind_window(plan, input, declared)? else {
            return Ok(Join::Cut("segment.chain_declaration"));
        };
        let stage = stage.on_lanes(tasks);
        let output = self.aggregate_output(plan, &stage)?;
        Ok(Join::Chained(Bound {
            member: BoundMember::Stage(stage),
            join: true,
            output,
            cut: None,
        }))
    }

    /// The Window `plan` over `declared`, the rows its child of the output
    /// `input` hands it.
    fn bind_window(
        &self,
        plan: &PhysicalPlan,
        input: &BaseExecutorV2,
        declared: tiforth_sql_projection::MemberOutput,
    ) -> Result<Option<tiforth_sql_count::PlannedStage>, DriverError> {
        let (schema, native) = (input.schema(), input.ret_field_types());
        tiforth_sql_count::plan_window(plan, schema, native, declared, self.ctx)
    }

    /// The Sort or TopN `plan` over the members of `open`, as
    /// [`Self::chain`]: it reads its whole input on the tasks they run on.
    fn chain_sort(
        &self,
        plan: &PhysicalPlan,
        open: &Open,
        input: &BaseExecutorV2,
    ) -> Result<Join, DriverError> {
        // It stops its input itself (`tiforth_sort`).
        if matches!(plan, PhysicalPlan::TopN(topn) if topn.prefix_col.is_some()) {
            return Ok(Join::Cut("segment.chain_prefix"));
        }
        let Some(declared) = &open.output else {
            return Ok(Join::Cut("segment.chain_declaration"));
        };
        let keys = self.sort_keys(plan, input)?;
        let schema = executor_schema(plan)?;
        let tasks = open.input_tasks();
        let lanes = match &open.lanes {
            Lanes::Below(columns, lanes) => Some((columns.as_slice(), *lanes)),
            _ => None,
        };
        let bound = tiforth_sort::plan_over(plan, &schema, &keys, input, declared, tasks, lanes);
        let Some((stage, _)) = bound else {
            return Ok(Join::Cut("segment.chain_declaration"));
        };
        let output = self.aggregate_output(plan, &stage)?;
        Ok(Join::Chained(Bound {
            member: BoundMember::Stage(stage),
            join: true,
            output,
            cut: None,
        }))
    }

    /// The keys of the Sort or TopN `plan`, resolved against its child's
    /// output `input`, each with whether it is descending.
    fn sort_keys(
        &self,
        plan: &PhysicalPlan,
        input: &BaseExecutorV2,
    ) -> Result<Vec<(Expression, bool)>, DriverError> {
        let items = match plan {
            PhysicalPlan::Sort(sort) => &sort.by_items,
            PhysicalPlan::TopN(topn) => &topn.by_items,
            _ => {
                let text = "a TiForth order is no Sort and no TopN";
                return Err(crate::ExecError::internal(text).into());
            }
        };
        let keys: Vec<Expression> = items.iter().map(|item| item.expr.clone()).collect();
        let keys = self.expressions(&keys, input.schema())?;
        let descending = items.iter().map(|item| item.desc);
        Ok(keys.into_iter().zip(descending).collect())
    }

    /// The aggregate `plan` over the members of `open`, as [`Self::chain`]:
    /// those above the top stage of `open`, or all of them without one,
    /// become its input pipes.
    fn chain_aggregate(
        &self,
        plan: &PhysicalPlan,
        open: &Open,
        input: &BaseExecutorV2,
    ) -> Result<Join, DriverError> {
        let Some(declared) = open.output.clone() else {
            return Ok(Join::Cut("segment.chain_declaration"));
        };
        let Some(mut aggregate) = self.bind_aggregate(plan, input, Some(declared))? else {
            return Ok(Join::Cut("segment.chain_declaration"));
        };
        if matches!(open.lanes, Lanes::Within) {
            aggregate = aggregate.on_lanes(open.tasks());
        }
        // The tasks that emit the result of the one below, or that probe the
        // join below, read it for this one.
        let below = open.stage().map(|below| below.result_tasks());
        if below
            .or(open.probe_tasks())
            .is_some_and(|tasks| tasks != aggregate.input_tasks())
        {
            return Ok(Join::Cut("segment.chain_tasks"));
        }
        if aggregate.input_tasks().get() > 1 {
            // The Limits over a HashAgg count its groups, in any order.
            if open.counts_rows() && open.stage().is_none() {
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
            member: BoundMember::Stage(aggregate),
            join: true,
            output,
            cut: None,
        }))
    }

    /// The aggregate `plan` bound over its child's output `input`, or, in a
    /// chain, over that of the segment's `member` below it.
    fn bind_aggregate(
        &self,
        plan: &PhysicalPlan,
        input: &BaseExecutorV2,
        member: Option<tiforth_sql_projection::MemberOutput>,
    ) -> Result<Option<tiforth_sql_count::PlannedStage>, DriverError> {
        tiforth_sql_count::plan_aggregate(plan, input, self.ctx, member)
    }

    /// The runtime slots of a node that starts a segment in `context`: only
    /// what opens again reads an outer row.
    fn fresh_slots(&self, context: Context) -> tiforth_sql_projection::RuntimeSlots {
        tiforth_sql_projection::RuntimeSlots {
            correlated: context.reopen.then(Default::default),
            parameters: Default::default(),
        }
    }

    /// The Selection `plan` bound with `slots`, over its child's output
    /// `input`, laid out as `read`: as natively read or, in a chain, as the
    /// member below declares it.
    fn bind_selection(
        &self,
        plan: &PhysicalPlan,
        input: &BaseExecutorV2,
        slots: tiforth_sql_projection::RuntimeSlots,
        read: &tiforth_sql_projection::MemberOutput,
    ) -> Result<Option<BoundMember>, DriverError> {
        let PhysicalPlan::Selection(selection) = plan else {
            return Ok(None);
        };
        let mut filters = self.expressions(&selection.conditions, input.schema())?;
        let output = executor_schema(plan)?;
        let bound = tiforth_sql_projection::plan_selection(
            input.schema(),
            input.ret_field_types(),
            read,
            &mut filters,
            &output,
            self.ctx,
            slots,
            reading_uses_session(plan),
        )?;
        Ok(bound.map(BoundMember::Selection))
    }

    /// The Projection `plan`, as [`Self::bind_selection`].
    fn bind_projection(
        &self,
        plan: &PhysicalPlan,
        input: &BaseExecutorV2,
        slots: tiforth_sql_projection::RuntimeSlots,
        read: &tiforth_sql_projection::MemberOutput,
    ) -> Result<Option<BoundMember>, DriverError> {
        let PhysicalPlan::Projection(projection) = plan else {
            return Ok(None);
        };
        let mut expressions = self.expressions(&projection.exprs, input.schema())?;
        let output = meta(self.ctx, plan, plan_schema(plan)?);
        let bound = tiforth_sql_projection::plan_projection(
            read,
            &mut expressions,
            &output,
            self.ctx,
            slots,
        )?;
        let workers_allowed = self.workers_allowed();
        Ok(bound.map(|binding| BoundMember::Projection {
            binding,
            workers_allowed,
            tasks: projection_tasks(plan, self.ctx, workers_allowed),
        }))
    }

    /// The Expand `plan`, as [`Self::bind_selection`].
    fn bind_expand(
        &self,
        plan: &PhysicalPlan,
        input: &BaseExecutorV2,
        slots: tiforth_sql_projection::RuntimeSlots,
        read: &tiforth_sql_projection::MemberOutput,
    ) -> Result<Option<BoundMember>, DriverError> {
        let PhysicalPlan::Expand(expand) = plan else {
            return Ok(None);
        };
        let levels = (expand.level_exprs.iter())
            .map(|level| self.expressions(level, input.schema()))
            .collect::<Result<Vec<_>, _>>()?;
        let bound = tiforth_sql_projection::expand::plan_expand(
            read,
            &levels,
            &meta(self.ctx, plan, plan_schema(plan)?),
            slots,
        )?;
        Ok(bound.map(BoundMember::Expand))
    }

    /// `plan` bound over its child's plan schema, `input`, as the first
    /// member of a segment; `None` when its binder declines, which noted why.
    fn bind_alone(
        &self,
        plan: &PhysicalPlan,
        operator: Operator,
        context: Context,
        input: &BaseExecutorV2,
    ) -> Result<Option<BoundMember>, DriverError> {
        let slots = self.fresh_slots(context);
        // `None` is an input TiForth cannot declare (R24), which is noted.
        let read = || tiforth_sql_projection::MemberOutput::of_input(input);
        Ok(match (operator, plan) {
            (Operator::Selection, _) => match read() {
                Some(read) => self.bind_selection(plan, input, slots, &read)?,
                None => None,
            },
            (Operator::Projection, _) => match read() {
                Some(read) => self.bind_projection(plan, input, slots, &read)?,
                None => None,
            },
            (Operator::Expand, _) => match read() {
                Some(read) => self.bind_expand(plan, input, slots, &read)?,
                None => None,
            },
            // A Limit binds nothing; it reads pages as the fragment's other
            // members do. TiForth must declare the input it reads them from
            // (R24), as a binder over it would.
            (Operator::Limit, PhysicalPlan::Limit(limit)) => {
                let output = executor_schema(plan)?;
                tiforth_sql_projection::limit_columns(&output, input.schema())
                    .or_impossible("limit.output_not_input")
                    .and_then(|_| read())
                    .map(|read| BoundMember::Limit {
                        offset: limit.offset,
                        count: limit.count,
                        read,
                    })
            }
            // As a Limit.
            (Operator::MaxOneRow, _) => read().map(BoundMember::MaxOneRow),
            (Operator::HashAgg | Operator::StreamAgg, _) => self
                .bind_aggregate(plan, input, None)?
                .map(BoundMember::Stage),
            (Operator::Window, _) => {
                tiforth_window::plan(plan, input, self.ctx)?.map(BoundMember::Window)
            }
            (Operator::Sort | Operator::TopN, _) => {
                let keys = self.sort_keys(plan, input)?;
                let schema = executor_schema(plan)?;
                tiforth_sort::plan(plan, &schema, &keys, input).map(BoundMember::Sort)
            }
            _ => None,
        })
    }

    /// The copies of a member's `expressions` it binds, resolved against its
    /// child's plan `schema` as the executor resolves them. A parameter keeps
    /// its marker and binds as a runtime input (D1), unless the plan is not
    /// cached: its planning is then this execution's, and it binds as the
    /// literal it holds.
    fn expressions(
        &self,
        expressions: &[Expression],
        schema: &Schema,
    ) -> Result<Vec<Expression>, DriverError> {
        expressions
            .iter()
            .cloned()
            .map(|mut expression| {
                if self.inputs.literal_parameters {
                    crate::driver::planner_bridge::materialize_physical_expression(&mut expression);
                }
                resolve_by_identity_or_bound_position(&mut expression, schema)?;
                Ok(expression)
            })
            .collect()
    }

    /// Closes the segments `plan`'s children root.
    fn close_children(&self, plan: &mut PhysicalPlan, opens: Vec<Option<Open>>) {
        for (child, open) in plan.base_mut().children_mut().iter_mut().zip(opens) {
            if let Some(open) = open {
                self.close(child, open);
            }
        }
    }

    /// Closes the segments the branches of the UnionAll `open` starts with
    /// root, but for those whose members its own tasks can run, which join it;
    /// the first cause of the others is recorded. `root`: that of `open`.
    fn close_branches(&self, root: &mut PhysicalPlan, open: &mut Open) {
        let tasks = open.union_tasks();
        let mut union = root;
        for _ in 1..open.members.len() {
            union = input_mut(union);
        }
        let output = match open.members.first_mut() {
            Some(Member {
                bound: BoundMember::Union(bound),
                ..
            }) => {
                bound.tasks = tasks;
                let schema = plan_schema(union).ok();
                schema.and_then(|schema| {
                    let meta = meta(self.ctx, union, schema);
                    tiforth_sql_projection::MemberOutput::of_input(&meta)
                })
            }
            _ => return,
        };
        let branches = std::mem::take(&mut open.branches);
        for (child, branch) in union.base_mut().children_mut().iter_mut().zip(branches) {
            let mut side = Vec::new();
            if let Some(branch) = branch {
                let handed = |read| {
                    output
                        .as_ref()
                        .is_some_and(|output| output.takes(read, true))
                };
                let cut = branch.side_cut(tasks).or_else(|| {
                    let lays_out = branch.output.as_ref().is_some_and(handed);
                    (!lays_out).then_some("segment.chain_declaration")
                });
                match cut {
                    None => {
                        // Why it did not chain further down.
                        open.cut = open.cut.or(branch.cut);
                        side = branch.members;
                    }
                    Some(cause) => {
                        open.cut = open.cut.or(branch.recorded(cause));
                        self.close(child, branch);
                    }
                }
            }
            open.sides.push(side);
        }
    }

    /// Marks `root`, the root of `open`, and the members below it. A UnionAll
    /// nothing above joined is the host's.
    fn close(&self, root: &mut PhysicalPlan, mut open: Open) {
        if open.over_union() {
            if open.lone_union() {
                self.close_children(root, open.branches);
                root.base_mut().tiforth = TiForthMark::Host {
                    cut: self.cut.clone(),
                };
                return;
            }
            self.close_branches(root, &mut open);
        }
        let segment = Segment::new(open, self.cut.clone(), root);
        let root_id = segment.root;
        let count = segment.members.len();
        let sides: Vec<usize> = segment.sides.iter().map(Vec::len).collect();
        root.base_mut().tiforth = TiForthMark::Root(Arc::new(segment));
        let mut node = root;
        for _ in 1..count {
            node = input_mut(node);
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
                node = input_mut(node);
                node.base_mut().tiforth = TiForthMark::Member { root: root_id };
            }
        }
    }
}

/// The output the bound fragment member `member`, `plan`'s, hands the member
/// above it, over `read`, the output it reads, of its child's schema
/// `input`: a Selection and a MaxOneRow pass it on, a Limit the columns its
/// plan names, and a Projection and an Expand declare their own.
#[cfg(feature = "tiforth")]
fn handed_up(
    plan: &PhysicalPlan,
    member: &mut BoundMember,
    input: &Schema,
    read: tiforth_sql_projection::MemberOutput,
) -> Option<tiforth_sql_projection::MemberOutput> {
    match (member, plan) {
        (BoundMember::Projection { binding, .. }, _) => binding.declare_output(plan),
        (BoundMember::Expand(binding), _) => binding.declared_output(),
        (_, PhysicalPlan::Limit(_)) => {
            let output = executor_schema(plan).ok()?;
            match tiforth_sql_projection::limit_columns(&output, input)? {
                Some(columns) => read.limited(&columns),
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
pub(super) fn executor_schema(plan: &PhysicalPlan) -> Result<Arc<Schema>, DriverError> {
    match (plan, plan.children()) {
        (PhysicalPlan::UnionScan(_) | PhysicalPlan::Lock(_), [child]) => executor_schema(child),
        (_, [child]) if plan.base().base.schema().is_none() => executor_schema(child),
        _ => plan_schema(plan),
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
        plan = match plan {
            PhysicalPlan::ShuffleReceiver(receiver) => &receiver.data_source,
            plan => &plan.children()[0],
        };
    }
    plan
}

/// The `count` nodes of the chain that starts at `root`, from it down.
#[cfg(feature = "tiforth")]
fn chain_nodes(root: &PhysicalPlan, count: usize) -> Result<Vec<&PhysicalPlan>, DriverError> {
    let mut nodes = vec![root];
    for _ in 1..count {
        let below = input_of(nodes[nodes.len() - 1])?;
        nodes.push(below);
    }
    Ok(nodes)
}

/// A bound segment: a chain of members TiForth runs as one host executor
/// over one native input, or over those of the join or the UnionAll it starts
/// with, each below the members of the segment on that side.
#[cfg(feature = "tiforth")]
pub(super) struct Segment {
    /// The root member's plan id, the segment's id.
    root: i32,
    /// Root first, then down the chain.
    members: Vec<Member>,
    /// The members on each side of the join, or each branch of the UnionAll,
    /// the lowest of `members`: its child first.
    sides: Vec<Vec<Member>>,
    /// The plan ids of the segment's native inputs: the children of the
    /// lowest member, or of the lowest on each side of the join or the
    /// UnionAll.
    inputs: Vec<i32>,
    reopen: bool,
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
        let inputs = match lowest {
            PhysicalPlan::ShuffleReceiver(receiver) => vec![receiver.data_source.id()],
            lowest => lowest
                .children()
                .iter()
                .enumerate()
                .map(|(side, child)| down(child, sides.get(side).map_or(0, Vec::len)).id())
                .collect(),
        };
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

    /// The nodes of the members on side `side` of the join, or the UnionAll,
    /// `join`, its child first.
    fn side_nodes<'p>(
        &self,
        join: &'p PhysicalPlan,
        side: usize,
    ) -> Result<Vec<&'p PhysicalPlan>, DriverError> {
        let count = self.sides.get(side).map_or(0, Vec::len);
        match (count, join.children().get(side)) {
            (0, _) => Ok(Vec::new()),
            (count, Some(child)) => chain_nodes(child, count),
            (_, None) => Err(DriverError::from(crate::ExecError::internal(
                "a TiForth join has no child on a side with members",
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
                BoundMember::Stage(stage) => stage.stale_tasks(node, ctx)?,
                BoundMember::Join(bound) => {
                    JoinNode::of(node, ctx).is_none_or(|join| bound.stale(&join))
                }
                BoundMember::Shuffle { workers, .. } => matches!(
                    node,
                    PhysicalPlan::Shuffle(shuffle) if Some(shuffle.concurrency) != *workers
                ),
                BoundMember::Union(union) => union.concurrency != ctx.executor_concurrency(),
                BoundMember::Selection(_)
                | BoundMember::Expand(_)
                | BoundMember::Limit { .. }
                | BoundMember::MaxOneRow(_)
                | BoundMember::Sort(_)
                | BoundMember::Window(_) => false,
            };
            if stale {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The members of a fragment segment with their bindings, root first;
    /// `None` for one with a stage or a join.
    fn fragment<'a>(
        &'a self,
        root: &'a PhysicalPlan,
    ) -> Option<Vec<tiforth_sql_projection::FragmentMember<'a>>> {
        Self::fragment_of(&self.nodes(root).ok()?, &self.members)
    }

    /// The fragment `members` of the nodes `nodes` with their bindings;
    /// `None` when one is an aggregate or a join.
    fn fragment_of<'a>(
        nodes: &[&'a PhysicalPlan],
        members: &'a [Member],
    ) -> Option<Vec<tiforth_sql_projection::FragmentMember<'a>>> {
        nodes
            .iter()
            .copied()
            .zip(members)
            .map(|(node, member)| Some((node, member.bound.in_fragment()?)))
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
            BoundMember::Limit { offset, count, .. } => {
                member.field("offset", offset).field("count", count)
            }
            BoundMember::MaxOneRow(_) => member.field("max_one_row", &true),
            BoundMember::Expand(binding) => member.field("expand", binding),
            BoundMember::Union(union) => member.field("union", union),
            BoundMember::Shuffle { workers, .. } => member.field("shuffle", workers),
            BoundMember::Stage(stage) => member.field("stage", stage),
            BoundMember::Join(join) => member.field("join", join),
            BoundMember::Sort(sort) => member.field("sort", sort),
            BoundMember::Window(window) => member.field("window", window),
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

/// The executor of the segment `root` roots (#refine:#189):
/// its native inputs built as the plan's other nodes are, and the segment
/// lowered over them for this execution.
#[cfg(feature = "tiforth")]
pub(super) fn lower(
    root: &PhysicalPlan,
    state: &mut ExecutorBuilder<'_>,
) -> Result<Box<dyn Executor>, DriverError> {
    let ctx = state.ctx;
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
    let start = match segment.members.last().map(|member| &member.bound) {
        Some(BoundMember::Join(join)) => Some(Start::Join(join)),
        Some(BoundMember::Union(union)) => Some(Start::Union(union)),
        _ => None,
    };
    // The members but the join or the UnionAll, and what the lowest of them
    // reads.
    let chain = nodes.len() - usize::from(start.is_some());
    let input_plan = match start {
        Some(_) => lowest,
        None => input_of(lowest)?,
    };
    let reopen = segment.reopen;
    // The members over the join: without an aggregate, a fragment.
    let over_start = start.and_then(|start| {
        let above = Segment::fragment_of(&nodes[..chain], &segment.members[..chain])?;
        Some((start, above))
    });
    if let Some((start, above)) = over_start {
        for (&plan, member) in nodes.iter().zip(&segment.members) {
            if let BoundMember::Shuffle {
                workers: Some(workers),
                ..
            } = member.bound
            {
                register_workers(plan, workers, ctx, state);
            }
        }
        let join = start.lower(segment, lowest, ctx, state)?;
        return tiforth_sql_projection::hashjoin::lower(
            join,
            &above,
            segment.chain_cut,
            reopen,
            ctx,
            state,
        );
    }
    // A run over a join scopes its readers itself.
    let scoped = (reopen && start.is_none()).then(|| ctx.clone().with_coprocessor_worker_scope());
    let ctx = scoped.as_ref().unwrap_or(ctx);
    if let Some(members) = segment.fragment(root) {
        let child = build_with_state(input_plan, ctx, state)?;
        return tiforth_sql_projection::lower_fragment(
            &members,
            child,
            segment.chain_cut,
            ctx,
            state,
        );
    }
    if let [Member {
        bound: bound @ (BoundMember::Sort(_) | BoundMember::Window(_)),
        ..
    }] = segment.members.as_slice()
    {
        let child = build_with_state(input_plan, ctx, state)?;
        return match bound {
            BoundMember::Window(planned) => {
                tiforth_window::lower(root, planned, segment.chain_cut, child, ctx, state)
            }
            BoundMember::Sort(planned) => {
                tiforth_sort::lower(root, planned, segment.chain_cut, child, ctx, state)
            }
            _ => Err(internal("a TiForth segment of another member")),
        };
    }
    // From the lowest up: each aggregate, Sort or TopN, and the members above it.
    let mut aggregates: Vec<tiforth_sql_count::SegmentStage<'_>> = Vec::new();
    let mut members = Vec::new();
    for (&plan, member) in nodes.iter().zip(&segment.members).rev() {
        let above = aggregates.last_mut().map(|aggregate| &mut aggregate.above);
        match &member.bound {
            BoundMember::Stage(_) | BoundMember::Sort(_) | BoundMember::Window(_) => {
                let planned = member.bound.stage();
                aggregates.push(tiforth_sql_count::SegmentStage {
                    plan,
                    planned: planned.ok_or_else(|| {
                        internal("a TiForth Sort, TopN or Window that stays alone")
                    })?,
                    above: Vec::new(),
                });
            }
            // The segment's input.
            BoundMember::Join(_) | BoundMember::Union(_) => {}
            bound => {
                let binding = bound
                    .in_fragment()
                    .ok_or_else(|| internal("a TiForth member that no fragment holds"))?;
                above.unwrap_or(&mut members).push((plan, binding));
                if let BoundMember::Shuffle {
                    workers: Some(workers),
                    ..
                } = bound
                {
                    register_workers(plan, *workers, ctx, state);
                }
            }
        }
    }
    // A fragment's members are listed root first.
    members.reverse();
    for aggregate in &mut aggregates {
        aggregate.above.reverse();
    }
    let input = match start {
        Some(start) => {
            tiforth_sql_count::SegmentInput::Join(start.lower(segment, lowest, ctx, state)?)
        }
        None => tiforth_sql_count::SegmentInput::Native(build_with_state(input_plan, ctx, state)?),
    };
    tiforth_sql_count::lower(
        root,
        &aggregates,
        &members,
        segment.chain_cut,
        input,
        ctx,
        state,
        reopen,
    )
}

/// Reports the `workers` workers of the Shuffle `plan`. Each has an executor of
/// its own for every node down to the receivers; the segment's members count
/// one.
#[cfg(feature = "tiforth")]
fn register_workers(
    plan: &PhysicalPlan,
    workers: usize,
    ctx: &crate::StmtContext,
    state: &ExecutorBuilder<'_>,
) {
    let Some(stats) = ctx.executor_runtime_stats_source() else {
        return;
    };
    stats.register_stats(
        i64::from(plan.id()),
        Box::new(concurrency_info("ShuffleConcurrency", workers)),
    );
    let mut nodes: Vec<&PhysicalPlan> = plan.children().iter().collect();
    while let Some(node) = nodes.pop() {
        for _ in 1..workers {
            state.segment_stats(node.id());
        }
        nodes.extend(node.children());
    }
}

/// What a segment over several native inputs starts with.
#[cfg(feature = "tiforth")]
#[derive(Clone, Copy)]
enum Start<'a> {
    Join(&'a PlannedJoin),
    Union(&'a BoundUnion),
}

#[cfg(feature = "tiforth")]
impl<'a> Start<'a> {
    /// It, `plan` of `segment`, over the built native inputs.
    fn lower(
        self,
        segment: &'a Segment,
        plan: &'a PhysicalPlan,
        ctx: &crate::StmtContext,
        state: &mut ExecutorBuilder<'_>,
    ) -> Result<LoweredStart<'a>, DriverError> {
        Ok(match self {
            Self::Join(planned) if planned.looks_up() => {
                let join = lower_lookup(segment, plan, planned, ctx, state)?;
                LoweredStart::Lookup(Box::new(join))
            }
            Self::Join(planned) => {
                LoweredStart::Join(lower_join(segment, plan, planned, ctx, state)?)
            }
            Self::Union(bound) => {
                LoweredStart::Union(lower_union(segment, plan, bound, ctx, state)?)
            }
        })
    }
}

/// A side of a segment's join or UnionAll as it is lowered.
#[cfg(feature = "tiforth")]
struct LoweredSide<'a> {
    /// The Sort over `members`, of a MergeJoin in the workers of a Shuffle.
    sort: Option<tiforth_sql_count::SegmentStage<'a>>,
    /// The top one first.
    members: Vec<tiforth_sql_projection::FragmentMember<'a>>,
    /// The native input of the lowest one.
    input: Box<dyn Executor>,
}

/// The members of `segment` on the side `side` of `plan`, the join or the
/// UnionAll it starts with, and the native input of the lowest, or of `plan`,
/// built for `ctx`.
#[cfg(feature = "tiforth")]
fn lower_side<'a>(
    segment: &'a Segment,
    plan: &'a PhysicalPlan,
    side: usize,
    ctx: &crate::StmtContext,
    state: &mut ExecutorBuilder<'_>,
) -> Result<LoweredSide<'a>, DriverError> {
    let internal =
        |message: &str| DriverError::from(crate::ExecError::internal(message.to_owned()));
    let nodes = segment.side_nodes(plan, side)?;
    let members = segment.sides.get(side).map_or(&[][..], Vec::as_slice);
    let (sort, below) = match (nodes.split_first(), members.split_first()) {
        (
            Some((&plan, nodes)),
            Some((
                Member {
                    bound: BoundMember::Stage(planned),
                    ..
                },
                members,
            )),
        ) => {
            let above = Vec::new();
            let sort = tiforth_sql_count::SegmentStage {
                plan,
                planned,
                above,
            };
            (Some(sort), (nodes, members))
        }
        _ => (None, (&nodes[..], members)),
    };
    let members = Segment::fragment_of(below.0, below.1)
        .ok_or_else(|| internal("a side of a TiForth segment holds an unsupported member"))?;
    let mut input = plan
        .children()
        .get(side)
        .ok_or_else(|| internal("a TiForth segment has no child on a side"))?;
    for node in &nodes {
        input = input_of(node)?;
    }
    let input = build_with_state(input, ctx, state)?;
    #[cfg(test)]
    let input = SIDE_INPUT.with_borrow(|wrap| match wrap {
        Some(wrap) => wrap(side, input),
        None => input,
    });
    Ok(LoweredSide {
        sort,
        members,
        input,
    })
}

/// The UnionAll `plan` of `segment`, bound as `bound`, as
/// [`lower_join`].
#[cfg(feature = "tiforth")]
fn lower_union<'a>(
    segment: &'a Segment,
    plan: &'a PhysicalPlan,
    bound: &BoundUnion,
    ctx: &crate::StmtContext,
    state: &mut ExecutorBuilder<'_>,
) -> Result<LoweredUnion<'a>, DriverError> {
    let mut branches = Vec::with_capacity(plan.children().len());
    for index in 0..plan.children().len() {
        let side = lower_side(segment, plan, index, ctx, state)?;
        branches.push((side.members, side.input));
    }
    Ok(LoweredUnion {
        plan,
        branches,
        concurrency: bound.concurrency,
        tasks: bound.tasks,
        pages: bound.pages.clone(),
        meta: meta(ctx, plan, plan_schema(plan)?),
    })
}

/// The join `plan` of `segment`, bound as `planned`, with the
/// segment's members on its sides over the two built native inputs, which it
/// reads on its segment's own lane.
#[cfg(feature = "tiforth")]
fn lower_join<'a>(
    segment: &'a Segment,
    plan: &'a PhysicalPlan,
    planned: &'a PlannedJoin,
    ctx: &crate::StmtContext,
    state: &mut ExecutorBuilder<'_>,
) -> Result<LoweredJoin<'a>, DriverError> {
    let internal =
        |message: &str| DriverError::from(crate::ExecError::internal(message.to_owned()));
    let Some(join) = JoinNode::of(plan, ctx) else {
        return Err(internal("a TiForth join segment holds another plan"));
    };
    let probe = 1 - planned.build_index();
    // Only the probe side's native input is read before the build is done.
    let warnings = planned
        .settled_by_empty_build()
        .then(|| tiforth_sql_projection::hashjoin::ProbeWarnings::new(ctx));
    let mut side = |index: usize| {
        let ctx = match &warnings {
            Some(warnings) if index == probe => warnings.context(),
            _ => ctx,
        };
        lower_side(segment, plan, index, ctx, state)
    };
    let (left, right) = (side(0)?, side(1)?);
    Ok(LoweredJoin {
        plan,
        join,
        planned,
        sorts: [left.sort, right.sort],
        sides: [left.members, right.members],
        inputs: [left.input, right.input],
        warnings,
        meta: meta(ctx, plan, plan_schema(plan)?),
        keeps: false,
        order: None,
    })
}

/// The IndexJoin or the Apply `plan` of `segment`, bound as `planned`, with the
/// segment's members on its outer side over the built native input there. Its
/// inner side is what the native join looks up in, or opens again.
#[cfg(feature = "tiforth")]
fn lower_lookup<'a>(
    segment: &'a Segment,
    plan: &'a PhysicalPlan,
    planned: &'a PlannedJoin,
    ctx: &crate::StmtContext,
    state: &mut ExecutorBuilder<'_>,
) -> Result<LoweredLookup<'a>, DriverError> {
    let (Some(join), [left, right]) = (JoinNode::of(plan, ctx), plan.children()) else {
        let text = "a TiForth lookup join segment holds another plan";
        return Err(crate::ExecError::internal(text).into());
    };
    let (side, inner) = if let Some(index_join) = join.index_join() {
        let side = lower_side(segment, plan, join.outer(), ctx, state)?;
        let lookups = lower_index_lookups(plan, index_join, &join, ctx, state)?;
        (side, LoweredInner::Index(Box::new(lookups)))
    } else {
        // An inner side that has no copy runs serially, as in Go's `buildApply`.
        let copies = join.apply().map_or(1, |apply| apply.concurrency);
        let inner_plan = [left, right][join.inner()];
        let parallel =
            copies > 1 && tidb_planner_core_operator_physicalop::safe_clone(inner_plan).is_ok();
        let scoped = parallel.then(|| ctx.clone().with_coprocessor_worker_scope());
        let inner_ctx = scoped.as_ref().unwrap_or(ctx);
        // The children are built in their order, as there.
        let inner_first = match join.inner() {
            0 => Some(build_with_state(left, inner_ctx, state)?),
            _ => None,
        };
        let side = lower_side(segment, plan, join.outer(), ctx, state)?;
        let inner = match inner_first {
            Some(inner) => inner,
            None => build_with_state(right, inner_ctx, state)?,
        };
        let mut inners = if parallel {
            let outer = executor_schema([left, right][join.outer()])?;
            (0..copies)
                .map(|_| state.build_apply_worker(inner_plan, &outer, inner_ctx))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let columns = join.apply().map(|apply| apply.outer_schema.clone());
            vec![(inner, columns.unwrap_or_default())]
        };
        #[cfg(test)]
        SIDE_INPUT.with_borrow(|wrap| {
            let Some(wrap) = wrap else { return };
            let wrapped = std::mem::take(&mut inners).into_iter();
            inners = wrapped
                .map(|(inner, columns)| (wrap(join.inner(), inner), columns))
                .collect();
        });
        // Without the planner's predicate pushdown (`mysql.opt_rule_blacklist`)
        // the conditions of the inner side alone are still the Apply's. Go's
        // selects the rows of each run by them, before its cache has them.
        let conditions = join.inner_conditions();
        if !conditions.is_empty() {
            let selected = |(inner, columns): ApplyInner| {
                let filters = resolve_expressions(conditions, inner.schema())?;
                let meta = meta(ctx, plan, inner.schema().clone());
                let memory = ctx.statement_memory();
                let context = inner_ctx.clone();
                let inner = SelectionExec::new(meta, filters, inner, context, memory);
                Ok::<ApplyInner, DriverError>((Box::new(inner), columns))
            };
            let all = std::mem::take(&mut inners).into_iter();
            inners = all.map(selected).collect::<Result<_, _>>()?;
        }
        (side, LoweredInner::Apply(inners, scoped))
    };
    Ok(LoweredLookup {
        plan,
        join,
        planned,
        members: side.members,
        outer: side.input,
        inner,
        meta: meta(ctx, plan, plan_schema(plan)?),
        below_stage: false,
        taken_as_asked: false,
    })
}

/// What looks up the inner side of the IndexJoin `plan`, seen as `join`.
#[cfg(feature = "tiforth")]
fn lower_index_lookups(
    plan: &PhysicalPlan,
    index_join: &PhysicalIndexJoin,
    join: &JoinNode<'_>,
    ctx: &crate::StmtContext,
    state: &mut ExecutorBuilder<'_>,
) -> Result<IndexLookups, DriverError> {
    let [left, right] = plan.children() else {
        return Err(crate::ExecError::internal("an IndexJoin has two children").into());
    };
    let outer_plan = [left, right][join.outer()];
    let outer_meta = meta(ctx, outer_plan, executor_schema(outer_plan)?);
    let inner_plan = [left, right][join.inner()];
    let contexts = state.with_ctx(ctx, |state| {
        state.index_join_contexts(index_join, inner_plan, &outer_meta)
    });
    let (outer, inner) = contexts?;
    #[cfg(test)]
    let inner = INNER_READERS.with_borrow(|wrap| match wrap {
        Some(wrap) => InnerCtx {
            reader_builder: wrap(inner.reader_builder),
            ..inner
        },
        None => inner,
    });
    let ranges = &index_join.ranges;
    let ranges_bytes = (ranges.first()).map_or(0, |range| {
        2 * tidb_datatype::estimated_mem_usage(&range.low_val, ranges.len())
    });
    Ok(IndexLookups {
        outer,
        inner,
        ranges_bytes,
        hashes_outer: matches!(plan, PhysicalPlan::IndexHashJoin(_)),
    })
}
