//! The TiForth route of [`super::ExecutorBuilder`]: what it keeps of a
//! statement while it builds the plan nodes that TiForth runs, and how it
//! builds them.
#![deny(clippy::disallowed_methods, clippy::disallowed_types)]

use super::*;
#[cfg(feature = "tiforth")]
use tidb_parser_types::field_type::FieldTypeCode;
#[cfg(feature = "tiforth")]
use tidb_planner_core_operator_physicalop::TiForthMark;

#[cfg(feature = "tiforth")]
#[macro_use]
#[path = "tiforth_sql_trace.rs"]
mod tiforth_sql_trace;
#[cfg(feature = "tiforth")]
#[path = "tiforth_host_rows.rs"]
mod tiforth_host_rows;
#[cfg(feature = "tiforth")]
#[path = "tiforth_lookup.rs"]
mod tiforth_lookup;
#[cfg(feature = "tiforth")]
#[path = "tiforth_route_stats.rs"]
mod tiforth_route_stats;
#[path = "tiforth_routes.rs"]
pub(crate) mod tiforth_routes;
#[path = "tiforth_segments.rs"]
mod tiforth_segments;
#[cfg(feature = "tiforth")]
#[path = "tiforth_sort.rs"]
mod tiforth_sort;
#[cfg(feature = "tiforth")]
#[path = "tiforth_sql_count.rs"]
mod tiforth_sql_count;
#[cfg(feature = "tiforth")]
#[path = "tiforth_sql_projection.rs"]
mod tiforth_sql_projection;
#[cfg(feature = "tiforth")]
#[path = "tiforth_tasks.rs"]
mod tiforth_tasks;
#[cfg(feature = "tiforth")]
#[path = "tiforth_window.rs"]
mod tiforth_window;

#[cfg(all(test, feature = "tiforth"))]
#[path = "tiforth_expand_tests.rs"]
mod tiforth_expand_tests;
#[cfg(all(test, feature = "tiforth"))]
#[path = "tiforth_hashjoin_child_spill_tests.rs"]
mod tiforth_hashjoin_child_spill_tests;
#[cfg(all(test, feature = "tiforth"))]
#[path = "tiforth_index_join_inner_tests.rs"]
mod tiforth_index_join_inner_tests;
#[cfg(all(test, feature = "tiforth"))]
#[path = "tiforth_integer_branch_tests.rs"]
mod tiforth_integer_branch_tests;
#[cfg(all(test, feature = "tiforth"))]
#[path = "tiforth_join_tests.rs"]
mod tiforth_join_tests;
#[cfg(all(test, feature = "tiforth"))]
#[path = "tiforth_reopened_route_tests.rs"]
mod tiforth_reopened_route_tests;
#[cfg(all(test, feature = "tiforth"))]
#[path = "tiforth_route_table_tests.rs"]
mod tiforth_route_table_tests;
#[cfg(all(test, feature = "tiforth"))]
#[path = "tiforth_row_number_window_tests.rs"]
mod tiforth_row_number_window_tests;
#[cfg(all(test, feature = "tiforth"))]
#[path = "tiforth_segment_chain_tests.rs"]
mod tiforth_segment_chain_tests;
#[cfg(all(test, feature = "tiforth"))]
#[path = "tiforth_shuffle_join_tests.rs"]
mod tiforth_shuffle_join_tests;
#[cfg(all(test, feature = "tiforth"))]
#[path = "tiforth_shuffle_stream_agg_tests.rs"]
mod tiforth_shuffle_stream_agg_tests;
#[cfg(all(test, feature = "tiforth"))]
#[path = "tiforth_shuffle_tests.rs"]
mod tiforth_shuffle_tests;

pub(crate) use tiforth_segments::segment;
#[cfg(all(test, feature = "tiforth"))]
pub(crate) use tiforth_sql_count::pause_next_spill_seal;
#[cfg(any(all(test, feature = "tiforth"), feature = "tiforth-count-test"))]
pub use tiforth_sql_projection::JoinTest;
#[cfg(all(test, feature = "tiforth"))]
pub(crate) use tiforth_sql_projection::{check_first_row_product, run_steps_off_writer};

/// What an [`ExecutorBuilder`] keeps of the nodes that TiForth runs.
#[derive(Default)]
pub(super) struct Routes {
    pub(super) decisions: tiforth_routes::Decisions,
    /// The plan id and the executor that an index join's inner worker reads
    /// its tasks from: the input of the segment this builds
    /// (`tiforth_lookup::WorkerSegment`).
    #[cfg(feature = "tiforth")]
    task_input: Option<(i32, Box<dyn Executor>)>,
    /// The plans of that segment above this input. Go
    /// `buildProjectionForIndexJoin` builds the Projections among them, which
    /// have no workers.
    #[cfg(feature = "tiforth")]
    above_task_input: Vec<i32>,
}

impl Routes {
    /// Those of another builder of the statement, for one of its workers.
    pub(super) fn worker(&self) -> Self {
        Self::of(&self.decisions)
    }

    fn of(decisions: &tiforth_routes::Decisions) -> Self {
        Self {
            decisions: decisions.worker(),
            ..Self::default()
        }
    }
}

/// The executor of `plan` where TiForth runs it. A segment's root lowers its
/// segment, whose members it builds none of; a native node records its cut's
/// reason.
#[cfg(feature = "tiforth")]
pub(super) fn build(
    plan: &PhysicalPlan,
    state: &mut ExecutorBuilder<'_>,
) -> Result<Option<Box<dyn Executor>>, DriverError> {
    if let Some((_, input)) = state.tiforth.task_input.take_if(|(id, _)| *id == plan.id()) {
        return Ok(Some(input));
    }
    match &plan.base().tiforth {
        TiForthMark::Root(_) => return tiforth_segments::lower(plan, state).map(Some),
        TiForthMark::Member { root } => {
            return Err(DriverError::from(crate::ExecError::internal(format!(
                "TiForth segment member {} is built outside its root {root}",
                plan.id()
            ))))
        }
        TiForthMark::Native { reason, cause, .. } => {
            state.tiforth.decisions.native(plan, reason, cause.clone())
        }
        TiForthMark::Unplanned | TiForthMark::Host { .. } => {}
    }
    Ok(None)
}

/// The executor of `plan`, built for `ctx`.
#[cfg(feature = "tiforth")]
fn build_with_state(
    plan: &PhysicalPlan,
    ctx: &crate::StmtContext,
    state: &mut ExecutorBuilder<'_>,
) -> Result<Box<dyn Executor>, DriverError> {
    state.with_ctx(ctx, |state| state.build(plan))
}

/// The executor of the whole `plan`.
#[cfg(all(test, feature = "tiforth"))]
fn build_root(
    plan: &PhysicalPlan,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
) -> Result<Box<dyn Executor>, DriverError> {
    ExecutorBuilder::new(catalog, ctx).build(plan)
}

#[cfg(all(test, feature = "tiforth"))]
pub(super) use tiforth_routes::record::enter;

/// Builds the table of functions every executor of TiForth attaches with.
#[cfg(feature = "tiforth")]
pub(crate) fn initialize_functions() {
    std::sync::LazyLock::force(&tiforth_sql_projection::tiforth_sql_functions::FUNCTIONS);
}

/// Plans the TiForth calls and segments of `plan` again for the execution
/// about to run or explain it, once the execution's values are in the plan and
/// before any executor copies an expression.
///
/// # Errors
///
/// An internal error of a binder.
pub(crate) fn prepare(
    plan: &mut PhysicalPlan,
    ctx: &crate::StmtContext,
) -> Result<(), DriverError> {
    if tidb_expr::plans_tiforth_calls() {
        // Once, before any binder or executor of TiForth reads a constant.
        tidb_planner::plan_cache_rebuild::evaluate_deferred(plan, ctx)
            .map_err(|error| crate::ExecError::internal(error.to_string()))?;
    }
    tidb_planner::optimize::plan_tiforth_calls_for_execution(plan, ctx)
        .map_err(crate::ExecError::internal)?;
    #[cfg(feature = "tiforth")]
    tiforth_segments::refresh(plan, ctx)?;
    Ok(())
}

/// The TiForth segments of an index join's inner side, for its workers.
pub(super) struct InnerSegments {
    decisions: tiforth_routes::Decisions,
    /// Each segment's executor that no task uses, by the segment's root.
    #[cfg(feature = "tiforth")]
    idle: tiforth_lookup::Idle,
}

impl InnerSegments {
    pub(super) fn new(routes: &Routes) -> Self {
        Self {
            decisions: routes.decisions.worker(),
            #[cfg(feature = "tiforth")]
            idle: Default::default(),
        }
    }

    /// Of a builder of what a task builds as any other plan: a segment, or a
    /// hash join's other side.
    pub(super) fn routes(&self) -> Routes {
        Routes::of(&self.decisions)
    }

    /// Records how the opened `executor` of `plan` runs, or closes it.
    pub(super) fn record(
        &self,
        plan: &PhysicalPlan,
        mut executor: Box<dyn Executor>,
        ctx: &crate::StmtContext,
    ) -> Result<Box<dyn Executor>, crate::ExecError> {
        let mut decisions = self.decisions.worker();
        #[cfg(feature = "tiforth")]
        if let TiForthMark::Native { reason, cause, .. } = &plan.base().tiforth {
            decisions.native(plan, reason, cause.clone());
        }
        match decisions.take(plan, &ctx.statement_memory()).record() {
            Ok(()) => Ok(executor),
            Err(error) => {
                let _ = executor.close();
                Err(error)
            }
        }
    }
}

/// The executor of the TiForth segment `root` roots, for the task of
/// `probes`, opened: one that an earlier task left idle, else a new one.
#[cfg(feature = "tiforth")]
pub(super) fn build_inner_segment(
    builder: &DataReaderBuilder,
    root: &PhysicalPlan,
    probes: &tidb_executor_join::index_lookup::IndexJoinProbes,
) -> Result<Box<dyn Executor>, crate::ExecError> {
    let driver = |error: DriverError| crate::ExecError::internal(error.to_string());
    let (input_plan, above) =
        tiforth_lookup::task_input(root, &builder.index_join_keys).map_err(driver)?;
    let mut input = builder.build_executor_for_index_join_internal(input_plan, probes)?;
    let idle = &builder.tiforth.idle;
    let segment = match idle.take(root.id()) {
        Some(segment) => segment,
        None => {
            let stats = builder.ctx.executor_runtime_stats_source().cloned();
            let built = tiforth_lookup::WorkerSegment::new(
                root,
                input_plan,
                input.as_ref(),
                stats,
                |tasks| {
                    let mut state = builder.executor_builder();
                    state.tiforth.task_input = Some(tasks);
                    state.tiforth.above_task_input = above;
                    state.build(root).map_err(driver)
                },
            );
            match built {
                Ok(segment) => segment,
                Err(error) => {
                    let _ = input.close();
                    return Err(error);
                }
            }
        }
    };
    segment.open(input, idle)
}

/// Whether the rows `plan` hands up are a table's or an index's, as it stores
/// them ([`BaseExecutorV2::is_stored`]): what it pushed down only selects them,
/// and so does it. Any operator not named here may compute a value.
pub(super) fn hands_up_stored_rows(plan: &PhysicalPlan) -> bool {
    if !cfg!(feature = "tiforth") {
        return false;
    }
    let scans = |pushed: &[&PhysicalPlan]| {
        let selects = |plan: &&PhysicalPlan| {
            matches!(
                plan,
                PhysicalPlan::TableScan(_)
                    | PhysicalPlan::IndexScan(_)
                    | PhysicalPlan::Selection(_)
                    | PhysicalPlan::Limit(_)
                    | PhysicalPlan::TopN(_)
            )
        };
        !pushed.is_empty() && pushed.iter().all(selects)
    };
    match plan {
        PhysicalPlan::TableReader(reader) => scans(&reader.table_plans()),
        PhysicalPlan::IndexReader(reader) => scans(&reader.index_plans()),
        PhysicalPlan::IndexLookUpReader(reader) => scans(&reader.table_plans()),
        PhysicalPlan::IndexMergeReader(reader) => scans(&reader.table_plans()),
        PhysicalPlan::PointGet(_) | PhysicalPlan::BatchPointGet(_) => true,
        PhysicalPlan::ShuffleReceiver(receiver) => hands_up_stored_rows(&receiver.data_source),
        PhysicalPlan::UnionScan(_)
        | PhysicalPlan::Lock(_)
        | PhysicalPlan::Selection(_)
        | PhysicalPlan::Limit(_)
        | PhysicalPlan::TopN(_)
        | PhysicalPlan::Sort(_) => {
            matches!(plan.children(), [child] if hands_up_stored_rows(child))
        }
        _ => false,
    }
}

/// Go `buildHashAggFromChildExec`'s HashAgg at a plan position: its partial
/// and final workers, `None` for the unparallel path, and the gates of the
/// soft-limit spill action it registers at open. The TiForth aggregate routes
/// take their task count and spill kind from it (`tiforth_tasks`).
#[cfg(feature = "tiforth")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NativeHashAgg {
    workers: Option<(usize, usize)>,
    gates: tidb_executor_aggregate::agg_hash_executor::HashAggSpillGates,
}

#[cfg(feature = "tiforth")]
impl NativeHashAgg {
    /// The soft-limit spill action the executor registers at open.
    fn spill(
        &self,
        ctx: &crate::StmtContext,
    ) -> tidb_executor_aggregate::agg_hash_executor::SoftLimitSpill {
        self.gates
            .soft_limit_spill(ctx.statement_memory().tmp_storage_on_oom())
    }
}

#[cfg(feature = "tiforth")]
fn native_hash_agg(descriptors: &[AggFuncDesc], ctx: &crate::StmtContext) -> NativeHashAgg {
    let is_unparallel_exec = is_unparallel_hash_agg(descriptors, ctx);
    NativeHashAgg {
        workers: (!is_unparallel_exec).then(|| ctx.hashagg_concurrency()),
        gates: tidb_executor_aggregate::agg_hash_executor::HashAggSpillGates {
            is_unparallel_exec,
            track_aggregate_memory_usage: track_aggregate_memory_usage(ctx),
            enable_parallel_hashagg_spill: enable_parallel_hashagg_spill(ctx),
        },
    }
}

/// Host-parity tests: a recording of executors' non-empty `Next` results,
/// as (`<operator> <engine>`, rows).
#[cfg(test)]
pub(crate) type NextRows = Arc<Mutex<Vec<(String, usize)>>>;

#[cfg(test)]
tidb_goruntime::goroutine_local! {
    // The recording each executor's non-empty `Next` results on this goroutine go
    // to. A host worker running a step of a statement opened while its thread
    // recorded takes that recording for the step (`StepScope`), as it takes
    // the statement's events.
    static NEXT_ROWS: std::cell::RefCell<Option<NextRows>> = const { std::cell::RefCell::new(None) };
}

/// Host-parity tests: records the executors' non-empty `Next` results on
/// this thread and on the host workers running the steps of the
/// statements it opens (`on`), or stops and returns them, as
/// (`<operator> <engine>`, rows).
#[cfg(all(test, feature = "tiforth"))]
pub(crate) fn record_next_rows(on: bool) -> Vec<(String, usize)> {
    NEXT_ROWS
        .with(|recording| recording.replace(on.then(NextRows::default)))
        .map(|rows| std::mem::take(&mut *rows.lock().unwrap()))
        .unwrap_or_default()
}

/// Host-parity tests: notes `rows` rows of a `Next` of the executor `opens`
/// records, if this thread records them.
#[cfg(test)]
pub(crate) fn note_next_rows(opens: &tiforth_routes::Opens, rows: usize) {
    NEXT_ROWS.with(|recording| {
        if let (Some(recording), Some(node), 1..) = (&*recording.borrow(), opens.node(), rows) {
            recording.lock().unwrap().push((node, rows));
        }
    });
}

/// Host-parity tests: the recording of this thread's `Next` results, for
/// a run's steps to take to their host workers.
#[cfg(all(test, feature = "tiforth"))]
fn next_rows_recording() -> Option<NextRows> {
    NEXT_ROWS.with(|recording| recording.borrow().clone())
}

/// Host-parity tests: runs `f` with this thread's `Next` results going to
/// `recording`, if any.
#[cfg(all(test, feature = "tiforth"))]
fn with_next_rows_recording<R>(recording: Option<&NextRows>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Option<NextRows>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some(previous) = self.0.take() {
                NEXT_ROWS.with(|recording| recording.replace(previous));
            }
        }
    }
    let _restore = Restore(
        recording.map(|recording| NEXT_ROWS.with(|outer| outer.replace(Some(recording.clone())))),
    );
    f()
}

/// One executor route receipt record a test captured ([`capture_routes`]).
#[cfg(any(test, feature = "test-util"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapturedRoute {
    /// The plan node (`<plan id>` or `<plan id>/<part>`).
    pub node: String,
    /// The operator the record names (the receipt's `operator` column).
    pub operator: String,
    /// `tiforth`, `native` or `host`.
    pub engine: &'static str,
    /// The inventory reason of a native record (`switch_off` with the switch off).
    pub reason: Option<&'static str>,
}

/// Test hook (#refine:#154): runs `run` and returns the executor route
/// receipt of the builds it makes on this thread, as a route receipt sink
/// would record them (none without the `tiforth` feature).
#[cfg(any(test, feature = "test-util"))]
pub fn capture_routes<T>(run: impl FnOnce() -> T) -> (T, Vec<CapturedRoute>) {
    let (result, rows) = tiforth_routes::capture::rows(run);
    let rows = rows
        .into_iter()
        .map(|row| CapturedRoute {
            node: row.node,
            operator: row.operator,
            engine: row.engine,
            reason: row.reason.map(|(reason, _)| reason),
        })
        .collect();
    (result, rows)
}

/// The inner side of an Apply for one of its workers, and the columns of it
/// that an outer row binds.
#[cfg(feature = "tiforth")]
type ApplyInner = (Box<dyn Executor>, Vec<tidb_expr::column::CorrelatedColumn>);

/// The columns of `schema`, each with a name of its own.
#[cfg(feature = "tiforth")]
fn named_columns(schema: &Schema) -> Vec<(String, FieldType)> {
    let named = |(index, column): (usize, &tidb_expr::column::Column)| {
        let ty = column
            .get_static_type()
            .expect("a plan's column has a type");
        (format!("Column#{}", index + 1), ty.clone())
    };
    schema.columns.iter().enumerate().map(named).collect()
}

/// [`projection_workers`] of the projection `plan` where `state` builds now.
#[cfg(feature = "tiforth")]
fn native_projection_workers(plan: &PhysicalPlan, state: &ExecutorBuilder<'_>) -> usize {
    let ctx = state.ctx;
    let allowed = !state.in_write_stmt && !state.has_lock;
    projection_workers(plan, ctx.executor_chunk_sizes().1, ctx, allowed)
}
