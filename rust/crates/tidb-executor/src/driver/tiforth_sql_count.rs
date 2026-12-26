//! Private, default-off physical binding for one serial grouped COUNT.

use super::tiforth_routes;
#[cfg(feature = "tiforth-product-hash-agg")]
use super::tiforth_sql_projection::{
    inner::ReopenRounds,
    members::{
        AggregateResult, InputMembers, JoinPages, MemberFailure, OpenInput, OpenMembers,
        OpenResult, ResultMembers,
    },
    tiforth_sql_push::{
        hashjoin::{JoinBelow, JoinTypes, LoweredJoin},
        host_run::{context, NativeRead, RunOptions, StatementRound},
    },
    FragmentMember, MemberOutput,
};
use super::tiforth_sql_projection::{ChildChunk, ChildChunks, ChunkCap};
use super::tiforth_tasks::SpillKind;
use super::*;
use crate::ExecError;
use arrow_array::{Int64Array, RecordBatch};
#[cfg(not(feature = "tiforth-product-hash-agg"))]
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
#[cfg(not(feature = "tiforth-product-hash-agg"))]
use grouped_count_probe::{
    bind_grouped_count, BoundGroupedCount, CountArgument, SpillGroups, UnsupportedOperator,
};
#[cfg(not(feature = "tiforth-product-hash-agg"))]
use grouped_count_probe::{hashagg::HashAgg, pull::CountPull, CountProjection, HashAggPipeline};
#[cfg(feature = "tiforth-product-hash-agg")]
use product::{CountProjection, Proof};
use std::num::NonZeroUsize;
use std::sync::Mutex;
#[cfg(not(feature = "tiforth-product-hash-agg"))]
use tidb_chunk::row::Row;
#[cfg(not(feature = "tiforth-product-hash-agg"))]
use tidb_executor_aggregate::agg_hash_executor::SerialGrouping;
use tidb_executor_internal_exec::ruv2;
#[cfg(feature = "tiforth-product-hash-agg")]
use tiforth_functions::aggregate::CountArgument;
#[cfg(feature = "tiforth-product-hash-agg")]
use tiforth_operator::UnsupportedOperator;

#[path = "tiforth_input.rs"]
mod input;
#[cfg(feature = "tiforth-product-hash-agg")]
#[path = "tiforth_hash_agg_run.rs"]
mod product;
#[cfg(feature = "tiforth-product-hash-agg")]
#[path = "tiforth_spill.rs"]
pub(in crate::driver) mod spill_io;
#[cfg(feature = "tiforth-product-hash-agg")]
#[path = "tiforth_hash_agg_binding.rs"]
mod typed;
#[cfg(all(test, feature = "tiforth-product-hash-agg"))]
pub(crate) use product::pause_next_spill_seal;
#[path = "tiforth_slice_proof.rs"]
mod slice_proof;

use tidb_planner_core_operator_physicalop::PhysicalHashAgg;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Run,
    FailBeforeWrite,
    RetainFirst,
}

#[cfg(feature = "tiforth-count-test")]
static COUNT_FAILURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The server test executable links this crate as a dependency.
#[cfg(feature = "tiforth-count-test")]
pub fn inject_count_write_failure() -> impl Drop {
    use std::sync::atomic::Ordering;
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            COUNT_FAILURE.store(false, Ordering::Release);
        }
    }
    COUNT_FAILURE.store(true, Ordering::Release);
    Reset
}

pub(super) fn mode() -> Mode {
    #[cfg(test)]
    match std::env::var("TIFORTH_COUNT_TEST_MODE").as_deref() {
        Ok("retain-first") => return Mode::RetainFirst,
        Ok("fail-before-write") => return Mode::FailBeforeWrite,
        _ => {}
    }
    #[cfg(feature = "tiforth-count-test")]
    if row_executor_trace::enabled() && COUNT_FAILURE.load(std::sync::atomic::Ordering::Acquire) {
        return Mode::FailBeforeWrite;
    }
    Mode::Run
}

/// Execution settings shared by the declared and nullable aggregate binds.
#[cfg(feature = "tiforth-product-hash-agg")]
#[derive(Clone, Copy)]
struct AggregateSettings {
    division_increment: u8,
    time_zone: tiforth_functions::cast::CivilTimeZone,
}

#[cfg(feature = "tiforth-product-hash-agg")]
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

/// StreamAgg outside a Shuffle is serial: one task (`tiforth_tasks`).
#[cfg(feature = "tiforth-product-hash-agg")]
const STREAM_TASKS: NonZeroUsize = NonZeroUsize::MIN;

#[cfg(feature = "tiforth-product-hash-agg")]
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
            parent_kind: "stream",
            order: None,
            projection: None,
            result: None,
            binding: ProductBinding::Typed(typed),
            spill: SpillKind::None,
            tasks: STREAM_TASKS,
            mode: Mode::Run,
            reopened: reopen.then(ReopenedAggregate::default),
            run: None,
            output_check: Default::default(),
            boundary: boundary.clone(),
            #[cfg(feature = "tiforth-product-hash-agg")]
            declared: None,
        });
        return Ok(tiforth_route_stats::RouteStats::default()
            .boundary(state, &ctx.statement_memory(), plan.id(), &boundary)
            .wrap(executor));
    }
    state.decisions.native_declined(plan, "R37");
    build_agg_from_child_exec(plan, descriptors, groups, true, child, ctx, register)
}

/// What a segment its plan keeps holds of a HashAgg (#refine:#189): the
/// bindings the route makes over its input, and the tasks and spill of the
/// native HashAgg it replaces. It holds no statement.
pub(super) struct PlannedAggregate {
    /// The key-only COUNT over a plain TiKV table scan, which decodes the
    /// reader's own chunks: bound only where the plan shows a reader that
    /// can be read so (`keyed_scan`), and taken over `typed` when both are.
    keyed: Option<CountBinding>,
    /// The typed binding, which reads any child's chunks.
    typed: Option<CountBinding>,
    /// `typed` is a bounded GROUP_CONCAT's, bound with its proof; `global`:
    /// it binds TiForth's `GlobalGroupConcat`.
    group_concat: Option<GroupConcat>,
    /// Those of the native HashAgg (`stale_tasks`).
    tasks: tiforth_tasks::TaskPlan,
    /// What the member of its segment whose rows it reads hands it
    /// (#refine:#189 C1b); `None` over its segment's native input.
    member: Option<MemberOutput>,
    /// The binders read a value each execution supplies: a parameter or a
    /// deferred constant as a COUNT argument (`reads_execution_value`),
    /// which TiForth's aggregate binding takes only as a literal (a COUNT's
    /// constant argument is bound by its nullness). The plan keeps no
    /// binding then (`keyed` and `typed` are `None`): the cut decided the
    /// segment, and each execution's lowering binds it with its own values
    /// (#refine:#189 D1).
    per_execution: bool,
}

/// A bounded GROUP_CONCAT's binding.
#[derive(Clone, Copy, Debug)]
struct GroupConcat {
    global: bool,
}

impl PlannedAggregate {
    /// Whether it is a bounded GROUP_CONCAT's, whose run reads its child
    /// itself.
    pub(super) fn group_concat(&self) -> bool {
        self.group_concat.is_some()
    }

    /// Whether this execution's native HashAgg over `descriptors` runs other
    /// tasks or another spill action than the aggregate was bound for.
    pub(super) fn stale_tasks(
        &self,
        descriptors: &[AggFuncDesc],
        ctx: &crate::StmtContext,
    ) -> bool {
        let global = self
            .group_concat
            .is_some_and(|group_concat| group_concat.global);
        hash_agg_tasks(descriptors, ctx, global) != self.tasks
    }

    /// The tasks that consume its input, and run the members below it in
    /// its segment.
    pub(super) fn input_tasks(&self) -> NonZeroUsize {
        self.tasks.tasks
    }

    /// The output it hands a member above it in its segment, whose native
    /// executor's meta is `meta`: what a member over the native HashAgg
    /// reads. `None` where TiForth cannot declare it, or lays a result out
    /// in another way.
    pub(super) fn output(&self, meta: &ExecutorMeta) -> Option<MemberOutput> {
        let output = MemberOutput::of_input(meta.schema(), meta.ret_field_types())?;
        match self.typed.as_ref().map(|typed| &typed.product) {
            Some(ProductBinding::Typed(typed)) if !output.reads(typed.bound.output_schema()) => {
                None
            }
            // The key-only COUNT's two results are BIGINTs (`bind`).
            _ => Some(output),
        }
    }

    /// Whether a Projection over it can be its result pipe: the key-only
    /// COUNT whose two outputs a column remap selects.
    fn projectable(&self) -> bool {
        self.keyed.as_ref().is_some_and(|keyed| keyed.projectable)
    }
}

impl std::fmt::Debug for PlannedAggregate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlannedAggregate")
            .field(
                "keyed",
                &self.keyed.as_ref().map(|keyed| keyed.output_order),
            )
            .field("typed", &self.typed.is_some())
            .field("group_concat", &self.group_concat)
            .field("tasks", &self.tasks)
            .field("member", &self.member)
            .field("per_execution", &self.per_execution)
            .finish()
    }
}

/// A Projection a segment folds over its key-only COUNT as the aggregate's
/// result pipe: the slots of the aggregate's two outputs it selects.
pub(super) struct PlannedFusedProjection {
    slots: Box<[usize]>,
}

impl std::fmt::Debug for PlannedFusedProjection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlannedFusedProjection")
            .field("slots", &self.slots)
            .finish()
    }
}

/// The tasks and spill a TiForth HashAgg takes from the native HashAgg over
/// `descriptors` (`tiforth_tasks`); `global_group_concat`: it binds TiForth's
/// `GlobalGroupConcat`.
pub(super) fn hash_agg_tasks(
    descriptors: &[AggFuncDesc],
    ctx: &crate::StmtContext,
    global_group_concat: bool,
) -> tiforth_tasks::TaskPlan {
    let native = native_hash_agg(descriptors, ctx);
    tiforth_tasks::tiforth_tasks(tiforth_tasks::NativeWorkers::HashAgg {
        workers: native.workers,
        spill: native.spill(ctx),
        global_group_concat,
    })
}

/// The plain TiKV table scan the key-only COUNT decodes, when `input` reads
/// one through chunk RPC and the reader holds no native post-processing a
/// key-only read would bypass. Decided from the plan alone, so the cut knows
/// the reader it binds over (#refine:#189 ruling 9): each term of
/// `TableReaderExecutor::supports_tiforth_input` is the plan fact the
/// reader's builder derives it from.
///
/// | Reader field | Plan fact |
/// |---|---|
/// | `dummy` | a temporary table's reader (a cached table's is a UnionScan's child, which the cut never binds over) |
/// | `virtual_column_index` | a virtual column in the reader's schema |
/// | `keep_order` | the scan's `keep_order` |
/// | `partitions` | a partitioned scan, statically or dynamically pruned |
/// | `grouped_ranges` | the scan's `group_by_col_idxs` and `grouped_ranges` |
/// | `range_rebuild` | a correlated column in the scan's access condition |
fn keyed_scan(
    input: &PhysicalPlan,
) -> Option<&tidb_planner_core_operator_physicalop::PhysicalTableScan> {
    let PhysicalPlan::TableReader(reader) = input else {
        return None;
    };
    let Some(PhysicalPlan::TableScan(scan)) = reader.table_plan.as_deref() else {
        return None;
    };
    let virtual_column = input.schema().is_some_and(|schema| {
        schema
            .columns
            .iter()
            .any(|column| column.virtual_expr.is_some())
    });
    (tidb_config::tikvcfg::get_global_config()
        .tikv_client
        .enable_chunk_rpc
        && reader.store_type == tidb_kv::store_type::StoreType::TiKv
        && !scan.is_partition
        && scan.dynamic_partition_access.is_none()
        && scan.group_by_col_idxs.is_empty()
        && scan.grouped_ranges.is_empty()
        && !scan.keep_order
        && !scan.have_cor_col()
        && !virtual_column
        && scan.table.as_ref().is_some_and(|table| {
            let table = table.read();
            !table.is_common_handle && table.temp_table_type == tidb_model::TempTableType::NONE
        }))
    .then_some(scan)
}

/// The HashAgg `agg_plan` bound for a segment its plan keeps, over its
/// input `input_plan` (#refine:#189): a bounded GROUP_CONCAT with its proof;
/// else the key-only COUNT where its input is a keyed scan, and the typed
/// binding the route binds over any child (#155). `reopen`: an Apply's
/// inner side opens it for each outer row. `member`: `input_plan` is a
/// member of its segment and hands it this. `None` when it declines, at a
/// check that noted why.
pub(super) fn plan_hash_agg(
    agg_plan: &PhysicalPlan,
    input_plan: &PhysicalPlan,
    input_schema: &Schema,
    input_types: &[FieldType],
    ctx: &crate::StmtContext,
    reopen: bool,
    member: Option<MemberOutput>,
) -> Result<Option<PlannedAggregate>, DriverError> {
    let PhysicalPlan::HashAgg(agg) = agg_plan else {
        return Ok(None);
    };
    let planned = bind_hash_agg(
        agg_plan,
        input_plan,
        input_schema,
        input_types,
        ctx,
        reopen,
        member,
    )?;
    // The binders resolve their expressions as the executor does, each
    // value installed as a literal: a binding that read an execution's
    // value is not kept for the next one.
    if !aggregate_reads_execution_values(agg) {
        return Ok(planned);
    }
    Ok(planned.map(|planned| PlannedAggregate {
        keyed: None,
        typed: None,
        per_execution: true,
        ..planned
    }))
}

/// Whether `expression` reads a value each execution supplies: a parameter
/// or a deferred constant.
fn reads_execution_value(expression: &Expression) -> bool {
    match expression {
        Expression::Constant(constant) => {
            constant.param_marker.is_some() || constant.deferred_expr.is_some()
        }
        Expression::ScalarFunction(function) => function.args.iter().any(reads_execution_value),
        _ => false,
    }
}

/// Whether a HashAgg binder reads an execution's value of `agg`: in an
/// aggregate argument, an aggregate's ORDER BY item or a group item. Only a
/// COUNT's constant argument binds at all (by its nullness); TiForth's
/// aggregates and keys take input columns, so every other such position
/// declines whatever its value.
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

/// [`plan_hash_agg`]'s bindings, over the values the plan holds now.
fn bind_hash_agg(
    agg_plan: &PhysicalPlan,
    input_plan: &PhysicalPlan,
    input_schema: &Schema,
    input_types: &[FieldType],
    ctx: &crate::StmtContext,
    reopen: bool,
    member: Option<MemberOutput>,
) -> Result<Option<PlannedAggregate>, DriverError> {
    let PhysicalPlan::HashAgg(agg) = agg_plan else {
        return Ok(None);
    };
    let mode = mode();
    let declared = member.as_ref();
    let input_declared =
        || declared.is_some() || tiforth_sql_projection::input_declared(input_schema, input_types);
    if reopen && mode != Mode::Run {
        return Ok(tiforth_routes::decline_as(
            "R31",
            "hash_agg.reopened_test_mode",
        ));
    }
    // The route takes its position under the statement's page budget when
    // the native aggregate registers no spill action there, or when the
    // TiForth spill route for that action is wired: grouped, and the
    // ordinary run mode. Native without an action spills nothing, so the
    // route runs resident and the hard limit applies as natively (CANCEL
    // 8175, LOG runs on).
    if !ctx.statement_memory().allows_tiforth_page_budget() {
        return Ok(tiforth_routes::decline_as("R16", "budget.no_page_budget"));
    }
    // TIMESTAMP keys convert in the session's time zone: one TiForth cannot
    // take is a statement setting it cannot take.
    let Ok(settings) = AggregateSettings::for_groups(ctx, &agg.group_by_items) else {
        return Ok(tiforth_routes::decline_as(
            "R38",
            "hash_agg.statement_settings",
        ));
    };
    let proof = if mode == Mode::Run {
        typed::group_concat_proof(agg, input_plan, ctx)?
    } else {
        None
    };
    // The binders resolve the aggregate over its input's plan schema. Where
    // it does not resolve there, the native builder may still resolve it
    // over the built child, whose schema can differ: it stays native.
    let reason = if proof.is_some() { "R39" } else { "R38" };
    if resolved_descriptors(&agg.agg_funcs, input_schema).is_err() {
        return Ok(tiforth_routes::decline_as(reason, "aggregate.descriptors"));
    }
    if resolve_expressions(&agg.group_by_items, input_schema).is_err() {
        return Ok(tiforth_routes::decline_as(
            reason,
            "aggregate.group_not_column",
        ));
    }
    if let Some(proof) = proof {
        let tasks = hash_agg_tasks(&agg.agg_funcs, ctx, proof.binds_global_group_concat());
        if !tasks.hash_agg_routes(!agg.group_by_items.is_empty()) {
            return Ok(tiforth_routes::decline_as(
                "R31",
                "hash_agg.scalar_spill_action",
            ));
        }
        // The typed binding builds TiForth's input declaration of the
        // child output (R24 where it cannot).
        let typed = if input_declared() {
            typed::bind(
                agg_plan,
                agg,
                input_schema,
                input_types,
                declared,
                Some(&proof),
                settings,
                product::hash_agg_shape(tasks.tasks, tasks.spill),
            )?
        } else {
            None
        };
        // A bounded GROUP_CONCAT's binding declines under R39, as its
        // build-time route recorded (`native_declined(.., "R39")`).
        if typed.is_none() {
            if let Some((reason, cause)) = tiforth_routes::take_declined() {
                tiforth_routes::note_as(reason.unwrap_or("R39"), cause);
            }
        }
        let group_concat = GroupConcat {
            global: proof.binds_global_group_concat(),
        };
        return Ok(typed.map(|typed| PlannedAggregate {
            keyed: None,
            typed: Some(CountBinding::typed(typed)),
            group_concat: Some(group_concat),
            tasks,
            member,
            per_execution: false,
        }));
    }
    let tasks = hash_agg_tasks(&agg.agg_funcs, ctx, false);
    if !tasks.hash_agg_routes(!agg.group_by_items.is_empty()) {
        return Ok(tiforth_routes::decline_as(
            "R31",
            "hash_agg.scalar_spill_action",
        ));
    }
    if tasks.spill != SpillKind::None && mode != Mode::Run {
        return Ok(tiforth_routes::decline_as(
            "R31",
            "hash_agg.spill_test_mode",
        ));
    }
    let keyed_scan = keyed_scan(input_plan).is_some();
    // Only the key-only binding has test modes; the typed binding runs.
    if !keyed_scan && mode != Mode::Run {
        return Ok(tiforth_routes::decline_as(
            "R31",
            "hash_agg.typed_test_mode",
        ));
    }
    // Reopened Apply retains the typed binding. The key-only one binds the
    // round's input and memory when it opens.
    let mut refused = None;
    let keyed = if keyed_scan && !reopen {
        match bind(
            agg_plan,
            agg,
            input_schema,
            input_types,
            tasks.spill != SpillKind::None,
            settings.time_zone,
        )? {
            KeyedMatch::Bound(binding) => Some(binding),
            KeyedMatch::Fallback => {
                tiforth_routes::note_as("R34", "count.keyed_shape");
                None
            }
            KeyedMatch::Refused(error) => {
                refused = Some(error);
                tiforth_routes::note_as("R34", "count.keyed_shape");
                None
            }
        }
    } else {
        None
    };
    let typed = if mode == Mode::Run {
        let keyed_declined = tiforth_routes::take_declined();
        // The typed binding builds TiForth's input declaration of the child
        // output (R24 where it cannot).
        let typed = if input_declared() {
            typed::bind(
                agg_plan,
                agg,
                input_schema,
                input_types,
                declared,
                None,
                settings,
                product::hash_agg_shape(tasks.tasks, tasks.spill),
            )?
        } else {
            None
        }
        .map(CountBinding::typed);
        // The typed binding's decline, else the key-only COUNT's.
        if typed.is_none() {
            match tiforth_routes::take_declined().or(keyed_declined) {
                Some((Some(reason), cause)) => tiforth_routes::note_as(reason, cause),
                Some((None, cause)) => tiforth_routes::note(cause),
                None => {}
            }
        }
        typed
    } else {
        None
    };
    if keyed.is_none() && typed.is_none() {
        if let Some(error) = refused {
            sql_proof_trace!("TiForth experimental SQL COUNT rejected {error}");
        }
        return Ok(None);
    }
    Ok(Some(PlannedAggregate {
        keyed,
        typed,
        group_concat: None,
        tasks,
        member,
        per_execution: false,
    }))
}

/// The Projection `parent` folded over the key-only COUNT `aggregate` of
/// `agg_plan` as its result pipe, where the projection only remaps the
/// aggregate's two BIGINT outputs, the statement keeps the default memory
/// quota (`quota` decides, D2) and the scanned table has no integer handle.
/// `None` when it does not fold.
pub(super) fn plan_fused_projection(
    parent: &PhysicalPlan,
    agg_plan: &PhysicalPlan,
    aggregate: &PlannedAggregate,
    ctx: &crate::StmtContext,
) -> Result<Option<PlannedFusedProjection>, DriverError> {
    let Some(keyed) = aggregate.keyed.as_ref().filter(|_| aggregate.projectable()) else {
        return Ok(None);
    };
    let scan = only_child(agg_plan).ok().and_then(keyed_scan);
    let quota = ctx.statement_memory().quota();
    if !(quota <= 0 || quota >= tidb_memory::DEF_MEM_QUOTA_QUERY)
        || mode() == Mode::RetainFirst
        || !scan.is_some_and(|scan| {
            scan.table
                .as_ref()
                .is_some_and(|table| !table.read().pk_is_handle)
        })
    {
        return Ok(None);
    }
    let Some(order) = keyed.output_order else {
        return Ok(None);
    };
    Ok(fused_slots(parent, &plan_schema(agg_plan)?, order)?
        .map(|slots| PlannedFusedProjection { slots }))
}

/// What a HashAgg segment reads: its built native input, or the join it
/// starts with.
pub(super) enum SegmentInput<'a> {
    Native(Box<dyn Executor>),
    Join(LoweredJoin<'a>),
}

/// The executor of a HashAgg segment over `input`: rooted at `owner`, which
/// is `agg_plan`, `fused`'s Projection over it, or the top one of `above`,
/// the segment's members over it, for an execution of `ctx`'s statement.
/// `members`: those below the aggregate and above `input`, the top one
/// first. `chain_cut`: why the segment chained no further, for its receipt.
/// `reopen`: it is an Apply's inner side; over a native input, `ctx` is
/// scoped to its round.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower(
    agg_plan: &PhysicalPlan,
    owner: &PhysicalPlan,
    planned: &PlannedAggregate,
    fused: Option<&PlannedFusedProjection>,
    above: &[FragmentMember<'_>],
    members: &[FragmentMember<'_>],
    chain_cut: Option<&'static str>,
    input: SegmentInput<'_>,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    reopen: bool,
) -> Result<Box<dyn Executor>, DriverError> {
    let PhysicalPlan::HashAgg(agg) = agg_plan else {
        return Err(DriverError::from(ExecError::internal(
            "a TiForth HashAgg segment has no HashAgg",
        )));
    };
    let statement = ctx.statement_memory();
    let native = native_hash_agg(&agg.agg_funcs, ctx);
    let tasks = planned.tasks;
    let input_plan = only_child(agg_plan)?;
    // An aggregate that reads an execution's values binds with this
    // execution's, once, as the cut bound it to decide the segment.
    let rebound;
    let planned = if planned.per_execution {
        let input = meta(
            ctx,
            input_plan,
            super::tiforth_segments::executor_schema(input_plan)?,
        );
        rebound = bind_hash_agg(
            agg_plan,
            input_plan,
            input.schema(),
            input.ret_field_types(),
            ctx,
            reopen,
            planned.member.clone(),
        )?
        .ok_or_else(|| {
            DriverError::from(ExecError::internal(
                "a TiForth HashAgg that reads a parameter no longer binds for this execution",
            ))
        })?;
        &rebound
    } else {
        planned
    };
    let boundary = Arc::<tiforth_route_stats::Boundary>::default();
    let mut route = tiforth_route_stats::RouteStats::default();
    let (mut child, join_plans, join, run_statement) = match input {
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
    // The cut decided from the plan that the reader hands the key-only
    // binding chunks it can decode (`keyed_scan`). A built reader this run
    // can see and that disagrees (a reader fact the plan does not show)
    // takes the typed binding where the cut made one; the choice is the
    // run's strategy over the same segment, not a route.
    let keyed_reader = child
        .union_scan_reader()
        .and_then(|r| r.downcast_ref::<crate::table_reader::TableReaderExecutor>())
        .is_none_or(crate::table_reader::TableReaderExecutor::supports_tiforth_input);
    let mut binding = match (&planned.keyed, &planned.typed) {
        (Some(keyed), None) => keyed.clone(),
        (Some(keyed), Some(_)) if keyed_reader => keyed.clone(),
        (_, Some(typed)) => typed.clone(),
        (None, None) => {
            return Err(DriverError::from(ExecError::internal(
                "a TiForth HashAgg segment holds no binding",
            )))
        }
    };
    if !keyed_reader && planned.keyed.is_some() {
        sql_proof_trace!(
            "TiForth SQL COUNT aggregate={} reader={} disagrees with its plan's key-only read",
            agg_plan.id(),
            input_plan.id()
        );
    }
    // The key-only COUNT converts TIMESTAMP keys in this execution's zone.
    if let ProductBinding::Key { time_zone, .. } = &mut binding.product {
        *time_zone = AggregateSettings::for_groups(ctx, &agg.group_by_items)?.time_zone;
    }
    let agg_schema = plan_schema(agg_plan)?;
    let projection = match fused {
        Some(fused) => {
            if binding.output_order.is_none() {
                return Err(DriverError::from(ExecError::internal(
                    "a TiForth Projection folds over a HashAgg without the key-only COUNT",
                )));
            }
            Some(OutputProjection {
                slots: fused.slots.clone(),
                aggregate_meter: ruv2::Ruv2NextCache::new(
                    "*aggregate.HashAggExec",
                    ctx.ruv2_metrics(),
                ),
            })
        }
        None => None,
    };
    let projected = projection.is_some();
    // The replaced HashAgg's, now that the route is built.
    let agg_meta = meta(ctx, agg_plan, agg_schema.clone());
    let default_val = super::default_val(&agg_meta, agg.group_by_items.is_empty(), &agg.agg_funcs);
    let schema = if projected {
        plan_schema(owner)?
    } else {
        agg_schema
    };
    let input_tasks = planned.input_tasks();
    let mut result = None;
    if !above.is_empty() {
        let decimal_scales = match &binding.product {
            ProductBinding::Typed(typed) => typed.decimal_output_scales.clone(),
            ProductBinding::Key { .. } => Box::default(),
        };
        let (members, with_members) = ResultMembers::lower(
            above,
            agg_plan,
            agg_meta.clone(),
            AggregateResult {
                order: binding.output_order,
                decimal_scales,
            },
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
        None => meta(ctx, owner, schema),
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
        let chunks = if planned.group_concat.is_some() {
            hash_agg_chunks(native.workers, &owner_meta)
        } else {
            // The covered HashAgg's output, which a serial native
            // ProjectionExec over it takes a chunk of at Open.
            let covered_projection = projected.then(|| {
                let workers =
                    native_projection_workers(owner, owner_meta.max_chunk_size(), ctx, state);
                (&agg_meta, workers)
            });
            hash_agg_route_chunks(native.workers, &owner_meta, covered_projection)
        };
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
        parent_kind: if projected { "projection" } else { "root" },
        order: binding.output_order,
        projection,
        result,
        binding: binding.product,
        spill: tasks.spill,
        tasks: input_tasks,
        mode: mode(),
        reopened: reopen.then(ReopenedAggregate::default),
        run: None,
        output_check: Default::default(),
        boundary: boundary.clone(),
        declared: None,
    };
    let mut executor: Box<dyn Executor> = Box::new(exec);
    // The native HashAgg's worker stats, when it would run parallel (#17).
    route = route
        .hash_agg_workers(state, agg_plan.id(), native.workers)
        .boundary(state, &ctx.statement_memory(), owner.id(), &boundary);
    if projected {
        // The HashAgg the fused Projection covers (#17): the Projection is
        // 1:1, so its pages are the HashAgg's. The Projection registers the
        // native ProjectionExec's `Concurrency`.
        let workers = native_projection_workers(owner, executor.max_chunk_size(), ctx, state);
        if !state.untraced && ctx.executor_runtime_stats_source().is_some() {
            // The native ProjectionExec's `memTracker` (Go `memory.
            // NewTracker(e.ID(), -1)`), for the memory column (#17 R4). The
            // route charges its pages to the HashAgg's.
            drop(
                ctx.statement_memory()
                    .operator_tracker(i64::from(owner.id())),
            );
        }
        route = route
            .mirror(state.covered_stats(agg_plan.id()))
            .projection_concurrency(state, owner.id(), workers);
    }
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

/// The slots of a key-only COUNT's two outputs, in its output `order`, the
/// Projection `parent` over it selects: each of its outputs a BIGINT column
/// of the aggregate's output `input`.
fn fused_slots(
    parent: &PhysicalPlan,
    input: &Schema,
    order: [usize; 2],
) -> Result<Option<Box<[usize]>>, DriverError> {
    let PhysicalPlan::Projection(projection) = parent else {
        return Ok(None);
    };
    let schema = plan_schema(parent)?;
    if schema.len() != projection.exprs.len()
        || schema.columns.is_empty()
        || !schema
            .columns
            .iter()
            .all(|col| col.ret_type.as_ref().is_some_and(signed_bigint))
    {
        return Ok(None);
    }
    let slots = projection
        .exprs
        .iter()
        .map(|expr| {
            let Expression::Column(col) = expr else {
                return None;
            };
            if col.virtual_expr.is_some() || !col.ret_type.as_ref().is_some_and(signed_bigint) {
                return None;
            }
            let slot = input
                .columns
                .iter()
                .position(|source| source.unique_id == col.unique_id)?;
            Some(order[slot])
        })
        .collect::<Option<Box<[_]>>>();
    Ok(slots)
}

fn signed_bigint(ty: &FieldType) -> bool {
    ty.code() == FieldTypeCode::LongLong && !ty.is_unsigned() && !ty.is_array()
}

#[cfg(feature = "tiforth-product-hash-agg")]
#[derive(Clone)]
enum ProductBinding {
    Key {
        slot: usize,
        /// The child's key declaration, which decides only whether every
        /// key page carries a validity bitmap (`input::Input::new`).
        nullable: bool,
        argument: CountArgument,
        time_zone: tiforth_functions::cast::CivilTimeZone,
        /// The plan's nullability of the key and the count, in the order
        /// TiForth emits them: the declared output the host checks at
        /// receipt (docs/requirements.md#declared-not-null-at-host-receipt).
        declared: [bool; 2],
    },
    Typed(typed::TypedAggregate),
}

#[cfg_attr(feature = "tiforth-product-hash-agg", derive(Clone))]
pub(super) struct CountBinding {
    #[cfg(not(feature = "tiforth-product-hash-agg"))]
    shared: BoundGroupedCount,
    #[cfg(not(feature = "tiforth-product-hash-agg"))]
    key_nullable: bool,
    #[cfg(not(feature = "tiforth-product-hash-agg"))]
    argument: CountArgument,
    #[cfg(feature = "tiforth-product-hash-agg")]
    product: ProductBinding,
    output_order: Option<[usize; 2]>,
    projectable: bool,
}

#[cfg(feature = "tiforth-product-hash-agg")]
impl CountBinding {
    /// The typed binding, which no output projection follows.
    fn typed(typed: typed::TypedAggregate) -> Self {
        Self {
            product: ProductBinding::Typed(typed),
            output_order: None,
            projectable: false,
        }
    }
}

#[cfg(not(feature = "tiforth-product-hash-agg"))]
impl CountBinding {
    pub(super) fn spill_aggregate(
        self,
        aggregate_id: i32,
        statement: crate::StatementMemory,
        owner: Arc<tidb_memory::Tracker>,
    ) -> Box<dyn SerialGrouping> {
        let memory = tidb_tiforth_statement::bind_spill_groups(&statement, owner)
            .expect("spill COUNT binds only under a native page budget");
        Box::new(SpillCount {
            groups: self.shared.spill_groups(memory),
            binding: self,
            aggregate_id,
            statement,
            started: false,
        })
    }
}

#[cfg(not(feature = "tiforth-product-hash-agg"))]
struct SpillCount {
    groups: SpillGroups,
    binding: CountBinding,
    aggregate_id: i32,
    statement: crate::StatementMemory,
    started: bool,
}

#[cfg(not(feature = "tiforth-product-hash-agg"))]
impl SerialGrouping for SpillCount {
    fn ingest(&mut self, row: Row<'_>, spilling: bool) -> Result<bool, ExecError> {
        let key = self.binding.shared.key_slot();
        if row.is_null(key) {
            return Err(ExecError::internal(
                "TiForth grouped COUNT received a NULL group key",
            ));
        }
        let counted = match self.binding.argument {
            CountArgument::Rows => true,
            CountArgument::Constant { is_null } => !is_null,
            CountArgument::Column(slot) => !row.is_null(slot),
        };
        let admitted = self
            .groups
            .ingest(row.get_int64(key), counted, spilling)
            .map_err(|error| diagnostic(&self.statement, error))?;
        if admitted && !self.started {
            self.started = true;
            sql_proof_trace!(
                "TiForth SQL COUNT spill groups aggregate={} key_slot={key} count_argument={:?}",
                self.aggregate_id,
                self.binding.argument
            );
        }
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *TRACE.get_or_init(|| std::env::var_os("TIFORTH_ROW_COUNT_SPILL_TRACE").is_some()) {
            eprintln!(
                "TIFORTH_ROW_COUNT_SPILL_GROUP plan_id={} admitted={admitted} counted={counted} spilling={spilling}",
                self.aggregate_id,
            );
        }
        Ok(admitted)
    }

    fn output(&self, index: usize, chunk: &mut Chunk) -> bool {
        let Some((key, count)) = self.groups.entry(index) else {
            return false;
        };
        let columns = [key, count];
        for (slot, index) in self.binding.output_order.unwrap().into_iter().enumerate() {
            chunk.append_int64(slot, columns[index]);
        }
        true
    }

    fn clear(&mut self) {
        self.groups.clear();
    }
}

/// The Arrow schema the key-only COUNT probe binds over its input
/// `input_schema` with result types `input_types`.
#[cfg(not(feature = "tiforth-product-hash-agg"))]
fn count_input_schema(input_schema: &Schema, input_types: &[FieldType]) -> ArrowSchema {
    ArrowSchema::new(
        input_schema
            .columns
            .iter()
            .zip(input_types)
            .map(|(column, ty)| {
                // Only the grouping field is imported to Arrow. The shared
                // binder uses the counted column's declared nullability.
                let physical = if signed_bigint(ty) {
                    DataType::Int64
                } else {
                    DataType::Null
                };
                Field::new(
                    &column.orig_name,
                    physical,
                    tidb_expr::tiforth_binding::nullable(ty),
                )
            })
            .collect::<Vec<_>>(),
    )
}

enum KeyedMatch {
    Bound(CountBinding),
    Fallback,
    Refused(UnsupportedOperator),
}

/// The key-only COUNT of `agg` over its input: the reader's schema
/// `input_schema` and result types `input_types`.
fn bind(
    agg_plan: &PhysicalPlan,
    agg: &PhysicalHashAgg,
    input_schema: &Schema,
    input_types: &[FieldType],
    preserve_spill: bool,
    #[cfg(feature = "tiforth-product-hash-agg")] time_zone: tiforth_functions::cast::CivilTimeZone,
) -> Result<KeyedMatch, DriverError> {
    let reject = |unsupported| {
        if preserve_spill {
            Ok(KeyedMatch::Fallback)
        } else {
            Ok(KeyedMatch::Refused(unsupported))
        }
    };
    let Some(bound) = resolved_descriptors(&agg.agg_funcs, input_schema)? else {
        return Ok(KeyedMatch::Fallback);
    };
    let schema = plan_schema(agg_plan)?;
    if bound.len() != 2
        || schema.len() != bound.len()
        || input_schema.len() != input_types.len()
        || !bound.iter().all(|d| {
            signed_bigint(&d.base.ret_type)
                && d.mode == AggFunctionMode::Complete
                && !d.has_distinct
                && d.order_by_items.is_empty()
                && d.grouping_id == 0
        })
        || !schema
            .columns
            .iter()
            .all(|col| col.ret_type.as_ref().is_some_and(signed_bigint))
    {
        return Ok(KeyedMatch::Fallback);
    }
    let mut count = None;
    let mut key = None;
    let mut count_star = false;
    for (desc, column) in bound.iter().zip(&schema.columns) {
        match (desc.base.name.as_str(), desc.base.args.as_slice()) {
            ("count", args) if count.is_none() => {
                let argument = match args {
                    [] => CountArgument::Rows,
                    [Expression::Constant(value)]
                        if value.deferred_expr.is_none() && value.param_marker.is_none() =>
                    {
                        count_star = matches!(value.value, tidb_datatype::Datum::Int(1));
                        let is_null = value.value.is_null();
                        #[cfg(feature = "tiforth-product-hash-agg")]
                        {
                            if is_null {
                                CountArgument::Null
                            } else {
                                CountArgument::Rows
                            }
                        }
                        #[cfg(not(feature = "tiforth-product-hash-agg"))]
                        CountArgument::Constant { is_null }
                    }
                    [Expression::Column(col)] => {
                        if preserve_spill && col.virtual_expr.is_some() {
                            return Ok(KeyedMatch::Fallback);
                        }
                        CountArgument::Column(usize::try_from(col.index).unwrap_or(usize::MAX))
                    }
                    _ => {
                        return reject(UnsupportedOperator::new(
                            "grouped-count",
                            "a count argument other than a row, constant or input column",
                        ));
                    }
                };
                count = Some((column.unique_id, argument));
            }
            ("firstrow", [Expression::Column(col)]) if key.is_none() => {
                key = Some((column.unique_id, col.index));
            }
            _ => return Ok(KeyedMatch::Fallback),
        }
    }
    let (Some((key_result, firstrow_slot)), Some((count_result, argument))) = (key, count) else {
        return Ok(KeyedMatch::Fallback);
    };
    if key_result == count_result {
        return Ok(KeyedMatch::Fallback);
    }
    let group = resolve_expressions(&agg.group_by_items, input_schema)?;
    let Some(group_slots) = group
        .iter()
        .map(|expr| match expr {
            Expression::Column(col) => Some(usize::try_from(col.index).unwrap_or(usize::MAX)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
    else {
        return reject(UnsupportedOperator::new(
            "grouped-count",
            "a grouping expression other than an input column",
        ));
    };
    #[cfg(not(feature = "tiforth-product-hash-agg"))]
    let (shared, key_slot) = {
        let input = count_input_schema(input_schema, input_types);
        match bind_grouped_count(&input, &group_slots, argument) {
            Ok(shared) => (shared, shared.key_slot()),
            Err(error) => return reject(error),
        }
    };
    #[cfg(feature = "tiforth-product-hash-agg")]
    let key_slot = {
        let unsupported = |detail| UnsupportedOperator::new("grouped-count", detail);
        let &[key_slot] = group_slots.as_slice() else {
            return reject(unsupported("a grouping list other than one column"));
        };
        let Some(key) = input_types.get(key_slot) else {
            return reject(unsupported("a missing grouping column"));
        };
        if !signed_bigint(key) {
            return reject(unsupported("a grouping key other than signed Int64"));
        }
        if let CountArgument::Column(slot) = argument {
            let Some(field) = input_types.get(slot) else {
                return reject(unsupported("a missing count column"));
            };
            if slot != key_slot && tidb_expr::tiforth_binding::nullable(field) {
                return reject(unsupported(
                    "a nullable count argument without an input carrier",
                ));
            }
        }
        key_slot
    };
    if usize::try_from(firstrow_slot) != Ok(key_slot) {
        return Ok(KeyedMatch::Fallback);
    }
    sql_proof_trace!("TiForth SQL COUNT bound key_slot={key_slot} count_argument={argument:?}");
    // BP emits [key, count]. Expose the complete native HashAgg schema in
    // its own order; the parent binds and evaluates its expressions as usual.
    let output_order = if schema.columns[0].unique_id == key_result {
        [0, 1]
    } else {
        [1, 0]
    };
    Ok(KeyedMatch::Bound(CountBinding {
        #[cfg(not(feature = "tiforth-product-hash-agg"))]
        shared,
        #[cfg(not(feature = "tiforth-product-hash-agg"))]
        key_nullable: tidb_expr::tiforth_binding::nullable(&input_types[key_slot]),
        #[cfg(not(feature = "tiforth-product-hash-agg"))]
        argument,
        #[cfg(feature = "tiforth-product-hash-agg")]
        product: ProductBinding::Key {
            time_zone,
            slot: key_slot,
            nullable: tidb_expr::tiforth_binding::nullable(&input_types[key_slot]),
            argument,
            declared: [key_result, count_result].map(|id| {
                schema
                    .columns
                    .iter()
                    .find(|column| column.unique_id == id)
                    .and_then(|column| column.ret_type.as_ref())
                    .is_none_or(tidb_expr::tiforth_binding::nullable)
            }),
        },
        output_order: Some(output_order),
        projectable: count_star && input_types.len() == 1 && key_slot == 0,
    }))
}

struct OutputProjection {
    slots: Box<[usize]>,
    aggregate_meter: Option<ruv2::Ruv2NextCache>,
}

impl OutputProjection {
    // Charge HashAgg when CountPull yields its page, even if the host
    // subsequently fails to deliver the projected result. The enclosing
    // Projection Next meter still commits only after its own successful write.
    fn next_page(
        &self,
        read: impl FnOnce() -> Result<Option<Arc<RecordBatch>>, ExecError>,
    ) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        let parent = ruv2::current_next_io_acc();
        let inputs = self
            .aggregate_meter
            .as_ref()
            .map(|_| Arc::new(ruv2::NextIoAcc::default()));
        let guard = ruv2::with_next_io_acc(inputs.clone());
        let page = read()?;
        drop(guard);
        let rows = page.as_ref().map_or(0, |page| page.num_rows());
        if let Some(parent) = parent {
            parent.add_input(rows, 2);
        }
        if let Some((cache, inputs)) = self.aggregate_meter.as_ref().zip(inputs) {
            ruv2::add_ruv2_executor_metric_cached(
                &cache.metrics,
                cache.info,
                &cache.recorder,
                inputs.in_rows(),
                rows as i64,
                inputs.in_cells(),
                ruv2::calc_cell_count(rows, 2),
            );
        }
        Ok(page)
    }
}

#[cfg(feature = "tiforth-product-hash-agg")]
struct Run {
    proof: Arc<Proof>,
    // Joined before the input is released and the spill service closes.
    run: Option<StatementRound>,
    input: RunInput,
    // The rows of the join below, until they ended (`SqlCountExec::join`).
    join: Option<Arc<JoinPages>>,
    spill: Option<product::Spill>,
    projection: Option<Arc<CountProjection>>,
    // The segment's members above the aggregate (`SqlCountExec::result`).
    result: Option<OpenResult>,
    finished: bool,
}

#[cfg(feature = "tiforth-product-hash-agg")]
impl Drop for Run {
    fn drop(&mut self) {
        // No step of the run can be running after the producer joins.
        drop(self.run.take());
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
        Ok(()) => ExecError::internal(format!("TiForth grouped COUNT: {error}")),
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

/// [`hash_agg_chunks`], and when the route also covers the HashAgg's parent
/// Projection (`parent`: the HashAgg's meta and the native ProjectionExec's
/// workers), the chunk of the HashAgg's output that the native
/// ProjectionExec takes at Open on its serial path, after the HashAgg's.
pub(super) fn hash_agg_route_chunks(
    workers: Option<(usize, usize)>,
    meta: &ExecutorMeta,
    parent: Option<(&ExecutorMeta, usize)>,
) -> ChildChunks {
    let chunks = hash_agg_chunks(workers, meta);
    match parent {
        Some((agg, projection_workers))
            if ChildChunk::of_projection(projection_workers, meta) == ChildChunk::Pooled =>
        {
            chunks.holding_typed(meta, agg.ret_field_types().to_vec(), agg.init_cap())
        }
        _ => chunks,
    }
}

/// The aggregate's native child as the run's read service calls it, on
/// whichever thread runs the read step.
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
    stream_input_empty: Option<bool>,
    // The RU input meter of the Next that is waiting for these rows.
    next_io: Option<Arc<ruv2::NextIoAcc>>,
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
            stream_input_empty: None,
            next_io: None,
        }))
    }

    /// Release the run's input chunk and its charge.
    fn release(&mut self) {
        self.input = None;
        self.chunk = None;
        self.stream_input_empty = None;
        self.next_io = None;
        if let Some(tracker) = self.chunk_tracker.take() {
            tracker.replace_bytes_used(0);
        }
    }
}

#[cfg(feature = "tiforth-product-hash-agg")]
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
        fetched?;
        if let Some(empty) = self.stream_input_empty.as_mut() {
            *empty &= chunk.num_rows() == 0;
            sql_proof_trace!(
                "TiForth BP stream child requested={} rows={}",
                chunk.required_rows(),
                chunk.num_rows()
            );
        }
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

#[cfg(feature = "tiforth-product-hash-agg")]
fn producer_error(
    statement: &crate::StatementMemory,
    error: product::Error,
    members: &[MemberFailure],
) -> ExecError {
    if let Err(stop) = statement.check() {
        return ExecError::Mysql(stop.to_mysql_error());
    }
    if let Some(error) = error.native_error() {
        return error;
    }
    if members.is_empty() {
        return diagnostic(statement, error);
    }
    match error.into_member_failure() {
        Ok(error) => MemberFailure::of(members, statement, error),
        Err(error) => diagnostic(statement, error),
    }
}

#[cfg(feature = "tiforth-product-hash-agg")]
impl Run {
    /// The next rows of the result, at most `limit`. `next_io`: the RU input
    /// meter of the native HashAgg's Next, which waits for its child's rows.
    fn next_page(
        &mut self,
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
        let run = self.run.as_mut().expect("an open aggregate run");
        let taken = run.take(limit.get())?;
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

/// Write a COUNT result page under the `declared` schema of the rows this
/// host receives. A NULL group reaching a declared NOT NULL key is rejected
/// with `NullabilityViolation`, as the other routes' `write_page` does; a
/// result that drops the key delivers its count
/// (docs/requirements.md#declared-not-null-at-host-receipt).
fn append_count_page(
    req: &mut Chunk,
    page: &RecordBatch,
    order: Option<[usize; 2]>,
    declared: &arrow_schema::SchemaRef,
) -> Result<(), ExecError> {
    let page = &tiforth_types::slice_as_declared(declared, page, 0..page.num_rows())
        .map_err(|code| ExecError::internal(format!("TiForth SQL fragment output: {code:?}")))?;
    for dest in 0..req.num_cols() {
        let slot = order.map_or(dest, |slots| slots[dest]);
        let values = page
            .column(slot)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| ExecError::internal("invalid TiForth grouped COUNT output"))?;
        for value in values {
            match value {
                Some(value) => req.append_int64(dest, value),
                None => req.append_null(dest),
            }
        }
    }
    Ok(())
}

/// [`Mode::RetainFirst`]: keeps the counts of `page`, the aggregate's.
fn capture_count(statement: &crate::StatementMemory, page: &RecordBatch) -> Result<(), ExecError> {
    let counts = page
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| ExecError::internal("missing COUNT proof column"))?;
    slice_proof::capture(statement, counts);
    Ok(())
}

#[cfg(feature = "tiforth-product-hash-agg")]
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

#[cfg(feature = "tiforth-product-hash-agg")]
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
    #[cfg(feature = "tiforth-product-hash-agg")]
    join: Option<JoinBelow>,
    statement: crate::StatementMemory,
    run_statement: crate::StatementMemory,
    reader_id: i32,
    agg_id: i32,
    parent_id: i32,
    parent_kind: &'static str,
    order: Option<[usize; 2]>,
    projection: Option<OutputProjection>,
    /// The segment's members above the aggregate, its result pipes, whose
    /// top one is this executor's plan node.
    #[cfg(feature = "tiforth-product-hash-agg")]
    result: Option<ResultMembers>,
    #[cfg(not(feature = "tiforth-product-hash-agg"))]
    key_slot: usize,
    #[cfg(not(feature = "tiforth-product-hash-agg"))]
    key_nullable: bool,
    #[cfg(feature = "tiforth-product-hash-agg")]
    binding: ProductBinding,
    /// The TiForth counterpart of the native spill action (`tiforth_tasks`).
    #[cfg(feature = "tiforth-product-hash-agg")]
    spill: SpillKind,
    /// The aggregate's input tasks: the native partial workers.
    #[cfg(feature = "tiforth-product-hash-agg")]
    tasks: NonZeroUsize,
    mode: Mode,
    #[cfg(feature = "tiforth-product-hash-agg")]
    reopened: Option<ReopenedAggregate>,
    run: Option<Run>,
    output_check: super::tiforth_sql_projection::OutputCheck,
    /// The route's conversions in and out, which its root reports
    /// (`RouteStats::boundary`).
    boundary: Arc<tiforth_route_stats::Boundary>,
    /// The COUNT key route's result schema as this host receives it, set
    /// when the run binds.
    #[cfg(feature = "tiforth-product-hash-agg")]
    declared: Option<arrow_schema::SchemaRef>,
    /// The native aggregate's `DefaultVal` (`physical_builder::default_val`),
    /// taken from the pool when the route is built, as native takes it when
    /// the executor is built, and held as long. The run answers the default
    /// row itself.
    _default_val: Option<Chunk>,
}

#[cfg(feature = "tiforth-product-hash-agg")]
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

#[cfg(feature = "tiforth-product-hash-agg")]
impl Drop for SqlCountExec {
    fn drop(&mut self) {
        if self.reopened.is_some() && self.run.is_some() {
            let _ = self.close();
        }
    }
}

impl Executor for SqlCountExec {
    fn agg_tree_input_empty(&self) -> bool {
        let AggInput::Native(reader) = &self.input else {
            return false;
        };
        self.run.is_some() && lock_input(reader).stream_input_empty == Some(true)
    }

    fn open(&mut self) -> Result<(), ExecError> {
        if self.reopened.is_some() && self.run.is_some() {
            self.close()?;
        }
        if let Some(reopened) = &self.reopened {
            reopened.rounds.check()?;
            self.output_check = Default::default();
        }
        if self.mode == Mode::RetainFirst {
            slice_proof::release_from_next_statement(&self.statement)?;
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
        let (input, shared) = match &self.binding {
            ProductBinding::Key {
                slot,
                nullable,
                argument,
                time_zone,
                declared: plan_nullable,
            } => {
                let counted = match argument {
                    CountArgument::Column(column) if column != slot => Some(*column),
                    _ => None,
                };
                let input = input::Input::new(memory.clone(), *slot, *nullable, counted);
                let bound = product::bind(
                    &input,
                    *argument,
                    *slot,
                    *time_zone,
                    product::hash_agg_shape(self.tasks, self.spill),
                )
                .map_err(|e| diagnostic(&self.statement, e))?;
                let bound = product::BoundAggregate::Single(bound);
                // The rows this host receives: [key, count] or the
                // CountProjection's slots of them, under the plan's
                // nullability.
                let declared = Arc::new(super::tiforth_sql_projection::with_plan_nullability(
                    &product::declared_output(&bound),
                    plan_nullable.iter().copied(),
                ));
                self.declared = Some(match &self.projection {
                    Some(projection) => Arc::new(
                        declared
                            .project(&projection.slots)
                            .map_err(|e| diagnostic(&self.statement, e))?,
                    ),
                    None => declared,
                });
                (input, bound)
            }
            ProductBinding::Typed(typed) => {
                let input =
                    input::Input::typed(memory.clone(), typed.schema.clone(), typed.native.clone());
                (input, typed.bound.clone())
            }
        };
        let chunk_tracker = if let Some(reopened) = &mut self.reopened {
            reopened
                .chunk_tracker
                .get_or_insert_with(|| self.statement.operator_tracker(id))
                .clone()
        } else {
            self.statement.operator_tracker(id)
        };
        // Demand drives the run as it drives the native serial aggregate.
        let options = || RunOptions {
            on_demand: true,
            quiet: true,
            report_help: true,
            step_events: true,
            fill: 0,
        };
        let prepared = self
            .reopened
            .as_mut()
            .map(|reopened| {
                reopened
                    .rounds
                    .begin_scoped(&self.run_statement, self.agg_id, options())
            })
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
            reader.chunk = Some(chunk);
            reader.chunk_tracker = Some(chunk_tracker);
            reader.stream_input_empty = (self.parent_kind == "stream").then_some(true);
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
        let projection = self
            .projection
            .as_ref()
            .map(|config| Arc::new(CountProjection::new(config.slots.clone())));
        let proof = Arc::new(Proof::default());
        let (run, host) = prepared.unwrap_or_else(|| {
            let run = StatementRound::open(&self.run_statement, self.agg_id, options());
            let host = run.host("tidb-tiforth-aggregate-io", 2);
            (run, host)
        });
        let joined = match (&mut self.join, &self.binding, &run_input) {
            (Some(join), _, RunInput::Members(members)) => {
                Some(join.feed(&host, members.pages.clone(), members.lowest_meter()))
            }
            (Some(join), ProductBinding::Typed(typed), RunInput::Native(_)) => {
                Some(join.feed(&host, typed.schema.clone(), None))
            }
            (Some(_), ProductBinding::Key { .. }, RunInput::Native(_)) => Some(Err(
                ExecError::internal("a TiForth HashAgg reads a join's rows as a reader's"),
            )),
            (None, ..) => None,
        };
        let joined = match joined.transpose() {
            Ok(joined) => joined,
            Err(error) => {
                drop((run, host));
                run_input.release();
                self.abandon_open();
                return Err(error);
            }
        };
        let join_pages = joined.as_ref().map(|join| join.pages().clone());
        let source = joined.is_none().then(|| {
            let native: Arc<Mutex<dyn NativeRead>> = match &run_input {
                RunInput::Members(members) => members.input(),
                RunInput::Native(reader) => reader.clone(),
            };
            host.input::<product::Types>("statement-backed TiDB reader", native)
        });
        let producer = {
            // The join's own first, whose rows the members read.
            let mut failures: Vec<_> = joined.iter().flat_map(|join| join.failures()).collect();
            let mut pipes = |members: &mut OpenMembers| {
                failures.push(members.failure());
                product::Types::members(members.take_pipes())
            };
            let input_pipes = match &mut run_input {
                RunInput::Members(input) => pipes(&mut input.members),
                RunInput::Native(_) => Vec::new(),
            };
            let (result_pipes, limits): (Vec<broken_pipeline::SharedPipeOp<product::Types>>, _) =
                match &mut result {
                    Some(result) => (pipes(&mut result.members), result.members.limits().to_vec()),
                    // The fused output Projection is the one pipe on the
                    // result.
                    None => (
                        projection.iter().map(|pipe| pipe.clone() as _).collect(),
                        Vec::new(),
                    ),
                };
            let spill = spill.as_ref().map(product::Spill::binding);
            let proof = proof.clone();
            async move {
                let produced = async {
                    let mut feed = match (joined, source) {
                        (Some(join), _) => {
                            let context = context::<product::Types>();
                            let probe = join.build(&host, &context).await?;
                            product::AggregateFeed {
                                source: probe.source,
                                pipes: probe.pipes,
                                joined: Some(probe.end),
                            }
                        }
                        (None, Some(source)) => product::AggregateFeed {
                            source,
                            pipes: Vec::new(),
                            joined: None,
                        },
                        (None, None) => {
                            return Err(product::Error::Protocol("an aggregate has no input"))
                        }
                    };
                    feed.pipes.extend(input_pipes);
                    product::produce(
                        shared,
                        feed,
                        memory,
                        spill,
                        result_pipes,
                        limits,
                        proof,
                        &host,
                    )
                    .await
                }
                .await;
                host.join().await;
                produced.map_err(|error| producer_error(host.statement(), error, &failures))
            }
        };
        run.spawn(producer);
        self.run = Some(Run {
            proof,
            run: Some(run),
            input: run_input,
            join: join_pages,
            spill,
            projection,
            result,
            finished: false,
        });
        if self.tasks.get() > 1 {
            sql_proof_trace!("TiForth BP aggregate={} tasks={}", self.agg_id, self.tasks);
        }
        if let Some(projection) = &self.projection {
            sql_proof_trace!(
                "TiForth experimental SQL CountProjection opened reader={} aggregate={} projection={} predecessor={} slots={:?}",
                self.reader_id,
                self.agg_id,
                self.parent_id,
                self.agg_id,
                projection.slots
            );
        } else {
            if let ProductBinding::Typed(typed) = &self.binding {
                let strategy = typed.bound.name();
                let (physical, trace_name) = if self.parent_kind == "stream" {
                    ("StreamAgg", strategy)
                } else {
                    ("HashAgg", "HashAgg")
                };
                sql_proof_trace!(
                    "TiForth experimental SQL {} opened reader={} aggregate={} {}={}{}",
                    trace_name,
                    self.reader_id,
                    self.agg_id,
                    self.parent_kind,
                    self.parent_id,
                    self.member_ids()
                );
                sql_proof_trace!(
                    "TiForth BP aggregate_strategy={} physical={} aggregate={}",
                    strategy,
                    physical,
                    self.agg_id
                );
                return Ok(());
            }
            sql_proof_trace!(
                "TiForth experimental SQL COUNT opened reader={} aggregate={} {}={} predecessor={}{}",
                self.reader_id,
                self.agg_id,
                self.parent_kind,
                self.parent_id,
                self.agg_id,
                self.member_ids()
            );
        }
        Ok(())
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        req.reset();
        crate::tiforth_window_probe::aggregate_next(self.agg_id);
        let limit = NonZeroUsize::new(req.required_rows().max(1)).unwrap();
        let run = self
            .run
            .as_mut()
            .ok_or_else(|| ExecError::internal("TiForth COUNT is not open"))?;
        if let (Some(result), Some(mut open)) = (&self.result, run.result.take()) {
            let (mode, statement) = (self.mode, &self.statement);
            let take = |limit, next_io| {
                let page = run.next_page(limit, next_io)?;
                if let Some(page) = page.as_deref().filter(|_| mode == Mode::RetainFirst) {
                    capture_count(statement, page)?;
                }
                Ok(page)
            };
            let filled = result.next(&mut open, req, take, || false);
            run.result = Some(open);
            return filled;
        }
        let projection = self.projection.as_ref();
        let order = projection.is_none().then_some(self.order).flatten();
        let declared = self.declared.as_ref();
        let write = |req: &mut Chunk, page: &RecordBatch| {
            if let ProductBinding::Typed(typed) = &self.binding {
                return super::tiforth_sql_projection::write_page(
                    page,
                    0..page.num_rows(),
                    super::tiforth_sql_projection::PageOutput::aggregate(
                        &typed.declared_output,
                        &typed.decimal_output_scales,
                    ),
                    self.meta.ret_field_types(),
                    req,
                    &self.output_check,
                    &self.boundary,
                );
            }
            let declared =
                declared.ok_or_else(|| ExecError::internal("TiForth COUNT is not open"))?;
            self.boundary
                .convert_out(req, |req| append_count_page(req, page, order, declared))
        };
        // Every kind at every task count fills the caller's demand until
        // EOF, as native does: serial HashAgg (spilling or not) and
        // StreamAgg fill it, and native parallel HashAgg answers each Next
        // with a final worker's chunk filled to the max chunk size, while
        // TiForth's result pages are 32 rows. BP can emit a shorter page
        // between groups.
        let stream = self.parent_kind == "stream";
        let mode = self.mode;
        let statement = &self.statement;
        let mut first = true;
        let read = |demand| {
            let mut next = || run.next_page(demand, ruv2::current_next_io_acc());
            match projection {
                Some(projection) => projection.next_page(next),
                None => next(),
            }
        };
        let write = |req: &mut Chunk, page: &RecordBatch| {
            if std::mem::take(&mut first) {
                if mode == Mode::FailBeforeWrite {
                    return Err(ExecError::Mysql(tidb_terror::MysqlError::unknown(
                        "TiForth injected failure before result write",
                    )));
                }
                if mode == Mode::RetainFirst {
                    capture_count(statement, page)?;
                }
            }
            write(req, page)
        };
        let result = fill_aggregate_chunk(req, limit, read, write);
        if stream {
            if result.is_err() {
                self.run.as_mut().expect("an open aggregate run").finished = true;
            }
            sql_proof_trace!(
                "TiForth BP stream aggregate={} requested={} rows={}",
                self.agg_id,
                limit,
                req.num_rows()
            );
        }
        result
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if self.reopened.is_some() && self.run.is_none() {
            return Ok(());
        }
        let mut joined = Ok(());
        if let Some(mut run) = self.run.take() {
            drop(run.run.take());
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
            if let Some(projection) = &run.projection {
                sql_proof_trace!(
                    "TiForth BP projection={} pages={}",
                    self.parent_id,
                    projection.pages()
                );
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

#[cfg(all(test, feature = "tiforth-product-hash-agg"))]
#[path = "tiforth_sql_count_spill_tests.rs"]
mod spill_tests;

#[cfg(all(test, feature = "tiforth-product-hash-agg"))]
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
