//! Private, default-off physical binding for one serial grouped COUNT.

use super::tiforth_routes;
#[cfg(feature = "tiforth-product-hash-agg")]
use super::tiforth_sql_projection::{
    inner::ReopenRounds,
    tiforth_sql_push::host_run::{NativeRead, RunOptions, StatementRound},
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

#[derive(Clone, Copy, PartialEq, Eq)]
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

pub(super) struct SelectedCount {
    pub executor: Box<dyn Executor>,
    pub projected: bool,
}

pub(super) fn select(
    root: &PhysicalPlan,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    mode: Mode,
    edge: RouteEdge,
) -> Result<Option<Box<dyn Executor>>, DriverError> {
    Ok(
        select_with_projection(root, catalog, ctx, state, mode, false, edge)?
            .map(|selection| selection.executor),
    )
}

pub(super) fn select_with_projection(
    root: &PhysicalPlan,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    mode: Mode,
    project: bool,
    edge: RouteEdge,
) -> Result<Option<SelectedCount>, DriverError> {
    build_count(
        only_child(root)?,
        root,
        catalog,
        ctx,
        state,
        mode,
        project,
        edge,
    )
}

/// Offer one grouped child while the native HashJoin keeps both input
/// terminals, the join itself and its output schema.
pub(super) fn select_aggregate(
    agg_plan: &PhysicalPlan,
    parent: &PhysicalPlan,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    mode: Mode,
    edge: RouteEdge,
) -> Result<Option<Box<dyn Executor>>, DriverError> {
    Ok(
        build_count(agg_plan, parent, catalog, ctx, state, mode, false, edge)?
            .map(|selection| selection.executor),
    )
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
            child.as_ref(),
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
            reader: AggRead::shared(
                child,
                ChildChunks::at_open(ChildChunk::Pooled),
                &statement,
                &boundary,
            ),
            run_statement: run_statement(ctx, reopen),
            statement,
            reader_id: only_child(plan)?.id(),
            agg_id: plan.id(),
            parent_id: plan.id(),
            parent_kind: "stream",
            order: None,
            projection: None,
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

/// `agg_plan` stays native for `reason`, at the check `cause`.
fn declined<T>(
    state: &mut BuildState,
    agg_plan: &PhysicalPlan,
    reason: &'static str,
    cause: &'static str,
) -> Result<Option<T>, DriverError> {
    state.decisions.native(agg_plan, reason, cause);
    Ok(None)
}

/// The COUNT/aggregate route over `agg_plan` for the node built on `edge`
/// (`parent`, or the HashAgg itself): its reader is built on a
/// [`Role::RouteReader`] edge.
#[allow(clippy::too_many_arguments)]
fn build_count(
    agg_plan: &PhysicalPlan,
    parent: &PhysicalPlan,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    mode: Mode,
    project: bool,
    edge: RouteEdge,
) -> Result<Option<SelectedCount>, DriverError> {
    let PhysicalPlan::HashAgg(agg) = agg_plan else {
        return Ok(None);
    };
    let reopen = state.reopen_apply_inner;
    if reopen && mode != Mode::Run {
        return declined(state, agg_plan, "R31", "hash_agg.reopened_test_mode");
    }
    let scoped = reopen.then(|| ctx.clone().with_coprocessor_worker_scope());
    let ctx = scoped.as_ref().unwrap_or(ctx);
    let statement = ctx.statement_memory();
    // The native HashAgg this route replaces, as the native builder builds
    // it: the route runs its partial workers as tasks and spills as its
    // registered soft-limit action does (`tiforth_tasks`).
    let native = native_hash_agg(&agg.agg_funcs, ctx);
    let plan = tiforth_tasks::tiforth_tasks(tiforth_tasks::NativeWorkers::HashAgg {
        workers: native.workers,
        spill: native.spill(ctx),
        global_group_concat: false,
    });
    let spill = plan.spill;
    // The route takes its position under the statement's page budget when
    // the native aggregate registers no spill action there, or when the
    // TiForth spill route for that action is wired: grouped, and the
    // ordinary run mode. Native without an action spills nothing, so the
    // route runs resident and the hard limit applies as natively (CANCEL
    // 8175, LOG runs on). It is also taken while the statement collects
    // runtime stats (#17).
    if !statement.allows_tiforth_page_budget() {
        return declined(state, agg_plan, "R16", "budget.no_page_budget");
    }
    if !plan.hash_agg_routes(!agg.group_by_items.is_empty()) {
        return declined(state, agg_plan, "R31", "hash_agg.scalar_spill_action");
    }
    if spill != SpillKind::None && mode != Mode::Run {
        return declined(state, agg_plan, "R31", "hash_agg.spill_test_mode");
    }
    // The grouped COUNT probe runs one task and spills only in place of
    // the native serial loop.
    #[cfg(not(feature = "tiforth-product-hash-agg"))]
    if plan.tasks.get() > 1 || spill == SpillKind::Spilling {
        return declined(state, agg_plan, "R31", "hash_agg.probe_parallel_or_spill");
    }
    #[cfg(feature = "tiforth-product-hash-agg")]
    let settings = AggregateSettings::for_groups(ctx, &agg.group_by_items)?;
    let input_plan = only_child(agg_plan)?;
    // The native child ProjectionExec below and a fused parent Projection
    // keep no gate on the projection concurrency: the child stays native
    // with its own workers behind the run's one read cursor, and the fused
    // output projection runs in the HashAgg's output stage, which is one
    // task and in order (PR3's rule gives a fused Projection the task count
    // of that stage: 1).
    #[cfg(feature = "tiforth-product-hash-agg")]
    if mode == Mode::Run && parent.id() == agg_plan.id() {
        if let Some(selected) = build_group_concat(
            agg_plan, parent, input_plan, catalog, ctx, state, native, edge, settings,
        )? {
            return Ok(Some(selected));
        }
    }
    // A plain TiKV table scan keeps the key-only COUNT binding and the
    // fused output projection. Any other child (#155) is built by the
    // ordinary builder on the HashAgg's own child edge, so it takes the
    // routes that edge grants, and the typed binding reads its chunks.
    let fast_scan = match input_plan {
        PhysicalPlan::TableReader(reader) => match reader.table_plan.as_deref() {
            Some(PhysicalPlan::TableScan(scan))
                if tidb_config::tikvcfg::get_global_config()
                    .tikv_client
                    .enable_chunk_rpc
                    && reader.store_type == tidb_kv::store_type::StoreType::TiKv
                    && !scan.is_partition
                    && scan.dynamic_partition_access.is_none()
                    && scan.group_by_col_idxs.is_empty()
                    && scan
                        .table
                        .as_ref()
                        .is_some_and(|table| !table.read().is_common_handle) =>
            {
                Some(scan)
            }
            _ => None,
        },
        _ => None,
    };
    #[cfg(not(feature = "tiforth-product-hash-agg"))]
    if fast_scan.is_none() {
        return declined(state, agg_plan, "R32", "hash_agg.source");
    }
    // Only the key-only binding has test modes; the typed binding runs.
    if fast_scan.is_none() && mode != Mode::Run {
        return declined(state, agg_plan, "R31", "hash_agg.typed_test_mode");
    }
    // Construction can shape the reader schema. Bind against that same
    // unopened child; a rejection must not rebuild it or acquire its cursor.
    let input_edge = if matches!(input_plan, PhysicalPlan::TableReader(_)) {
        child_edge(
            agg_plan,
            input_plan,
            Role::RouteReader,
            edge,
            RouteSet::EMPTY,
        )
    } else {
        let role = Role::HashAggChild {
            parallel: native.workers.is_some(),
        };
        child_edge(agg_plan, input_plan, role, edge, state.routes_at(&edge))
    };
    let mut child = build_with_state(input_plan, catalog, ctx, state, input_edge)?;
    // The key-only binding decodes the reader's own chunks. Native
    // post-processing or merged ranges leave only the typed binding.
    let keyed_reader = fast_scan.is_some()
        && child
            .union_scan_reader()
            .and_then(|r| r.downcast_ref::<crate::table_reader::TableReaderExecutor>())
            .is_some_and(crate::table_reader::TableReaderExecutor::supports_tiforth_input);
    tiforth_routes::forget();
    // Reopened Apply retains the typed binding. The older key-only path
    // constructs its binding from the round's input and memory.
    let keyed = if keyed_reader && !reopen {
        bind(
            agg_plan,
            agg,
            child.as_ref(),
            spill != SpillKind::None,
            #[cfg(feature = "tiforth-product-hash-agg")]
            settings.time_zone,
        )?
    } else {
        KeyedMatch::Fallback
    };
    let fragment = match keyed {
        KeyedMatch::Bound(binding) => Some(binding),
        other => {
            if keyed_reader {
                // The key-only COUNT's own decline, unless the typed
                // binding below is tried and notes its own.
                tiforth_routes::note_as("R34", "count.keyed_shape");
            }
            #[cfg(feature = "tiforth-product-hash-agg")]
            let typed_binding = if mode == Mode::Run {
                tiforth_routes::forget();
                typed::bind(
                    agg_plan,
                    agg,
                    child.as_ref(),
                    None,
                    settings,
                    product::hash_agg_shape(plan.tasks, plan.spill),
                )?
                .map(|bound| CountBinding {
                    product: ProductBinding::Typed(bound),
                    output_order: None,
                    projectable: false,
                })
            } else {
                None
            };
            #[cfg(not(feature = "tiforth-product-hash-agg"))]
            let typed_binding = None;
            if typed_binding.is_some() {
                typed_binding
            } else {
                other.unbound()?
            }
        }
    };
    if let Some(binding) = fragment {
        // Only at the native serial position: `set_serial_grouping`
        // asserts it.
        #[cfg(not(feature = "tiforth-product-hash-agg"))]
        if spill == SpillKind::SerialSpill && native.workers.is_none() {
            let build = build_hash_agg_from_child_exec(
                agg_plan,
                &agg.agg_funcs,
                &agg.group_by_items,
                &child,
                ctx,
                !state.untraced,
                Some(binding),
            )?
            .ok_or_else(|| {
                DriverError::unsupported("an aggregate function has no Go aggfuncs implementation")
            })?;
            state.decisions.delegated(agg_plan, &[]);
            return Ok(Some(SelectedCount {
                executor: state.meter(agg_plan, Box::new(build(child)), statement),
                projected: false,
            }));
        }
        let agg_schema = plan_schema(agg_plan)?;
        // The fused route removes the intermediate native Chunk. Keep the
        // existing admission and refusal points for reduced statement quotas.
        let quota = statement.quota();
        let projection = if project
            && (quota <= 0 || quota >= tidb_memory::DEF_MEM_QUOTA_QUERY)
            && mode != Mode::RetainFirst
            && binding.projectable
            && fast_scan.is_some_and(|scan| {
                scan.table
                    .as_ref()
                    .is_some_and(|table| !table.read().pk_is_handle)
            }) {
            output_projection(
                parent,
                &agg_schema,
                binding
                    .output_order
                    .expect("keyed projection has two output slots"),
                ctx,
            )?
        } else {
            None
        };
        let projected = projection.is_some();
        // The replaced HashAgg's, now that the route is built.
        let default_val = super::default_val(
            &meta(ctx, agg_plan, agg_schema.clone()),
            agg.group_by_items.is_empty(),
            &agg.agg_funcs,
        );
        // The covered HashAgg's output, which a serial native ProjectionExec
        // over it takes a chunk of at Open.
        let agg_meta = projected.then(|| meta(ctx, agg_plan, agg_schema.clone()));
        let (owner, schema) = if projected {
            (parent, plan_schema(parent)?)
        } else {
            (agg_plan, agg_schema)
        };
        let boundary = Arc::<tiforth_route_stats::Boundary>::default();
        let owner_meta = meta(ctx, owner, schema);
        let covered_projection = agg_meta.as_ref().map(|agg_meta| {
            let workers = native_projection_workers(owner, owner_meta.max_chunk_size(), ctx, state);
            (agg_meta, workers)
        });
        let chunks = hash_agg_route_chunks(native.workers, &owner_meta, covered_projection);
        let exec = SqlCountExec {
            reader: AggRead::shared(child, chunks, &statement, &boundary),
            meta: owner_meta,
            _default_val: default_val,
            run_statement: run_statement(ctx, reopen),
            statement,
            reader_id: input_plan.id(),
            agg_id: agg_plan.id(),
            parent_id: parent.id(),
            parent_kind: if matches!(parent, PhysicalPlan::HashJoin(_)) {
                "join"
            } else if parent.id() == agg_plan.id() {
                "root"
            } else {
                "projection"
            },
            order: binding.output_order,
            projection,
            #[cfg(not(feature = "tiforth-product-hash-agg"))]
            key_slot: binding.shared.key_slot(),
            #[cfg(not(feature = "tiforth-product-hash-agg"))]
            key_nullable: binding.key_nullable,
            #[cfg(feature = "tiforth-product-hash-agg")]
            binding: binding.product,
            #[cfg(feature = "tiforth-product-hash-agg")]
            spill,
            #[cfg(feature = "tiforth-product-hash-agg")]
            tasks: plan.tasks,
            mode,
            #[cfg(feature = "tiforth-product-hash-agg")]
            reopened: reopen.then(ReopenedAggregate::default),
            run: None,
            output_check: Default::default(),
            boundary: boundary.clone(),
            #[cfg(feature = "tiforth-product-hash-agg")]
            declared: None,
        };
        let mut executor: Box<dyn Executor> = Box::new(exec);
        // The native HashAgg's worker stats, when it would run parallel
        // (#17).
        let mut route = tiforth_route_stats::RouteStats::default()
            .hash_agg_workers(state, agg_plan.id(), native.workers)
            .boundary(state, &ctx.statement_memory(), owner.id(), &boundary);
        if projected {
            // The HashAgg the fused Projection covers (#17): the Projection
            // is 1:1, so its pages are the HashAgg's. The Projection
            // registers the native ProjectionExec's `Concurrency`.
            let workers = native_projection_workers(owner, executor.max_chunk_size(), ctx, state);
            if !state.untraced && ctx.executor_runtime_stats_source().is_some() {
                // The native ProjectionExec's `memTracker` (Go `memory.
                // NewTracker(e.ID(), -1)`), for the memory column (#17 R4).
                // The route charges its pages to the HashAgg's.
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
        if projected {
            state.decisions.delegated(owner, &[agg_plan]);
        } else {
            state.decisions.delegated(owner, &[]);
        }
        return Ok(Some(SelectedCount {
            executor: state.meter(owner, executor, ctx.statement_memory()),
            projected,
        }));
    }
    state.decisions.native_declined(agg_plan, "R38");
    let native = build_agg_from_child_exec(
        agg_plan,
        &agg.agg_funcs,
        &agg.group_by_items,
        false,
        child,
        ctx,
        !state.untraced,
    )?;
    Ok(Some(SelectedCount {
        executor: state.meter(agg_plan, native, ctx.statement_memory()),
        projected: false,
    }))
}

#[cfg(feature = "tiforth-product-hash-agg")]
#[allow(clippy::too_many_arguments)]
fn build_group_concat(
    agg_plan: &PhysicalPlan,
    parent: &PhysicalPlan,
    reader_plan: &PhysicalPlan,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    native: NativeHashAgg,
    edge: RouteEdge,
    settings: AggregateSettings,
) -> Result<Option<SelectedCount>, DriverError> {
    let PhysicalPlan::HashAgg(agg) = agg_plan else {
        return Ok(None);
    };
    let Some(proof) = typed::group_concat_proof(agg, reader_plan, ctx)? else {
        // Not a bounded GROUP_CONCAT: the general route decides.
        return Ok(None);
    };
    let plan = tiforth_tasks::tiforth_tasks(tiforth_tasks::NativeWorkers::HashAgg {
        workers: native.workers,
        spill: native.spill(ctx),
        global_group_concat: proof.binds_global_group_concat(),
    });
    let reader_edge = child_edge(
        agg_plan,
        reader_plan,
        Role::RouteReader,
        edge,
        RouteSet::EMPTY,
    );
    let child = build_with_state(reader_plan, catalog, ctx, state, reader_edge)?;
    tiforth_routes::forget();
    let executor: Box<dyn Executor> = if let Some(binding) = typed::bind(
        agg_plan,
        agg,
        child.as_ref(),
        Some(&proof),
        settings,
        product::hash_agg_shape(plan.tasks, plan.spill),
    )? {
        if matches!(reader_plan, PhysicalPlan::Projection(_)) {
            sql_proof_trace!(
                "TiForth bounded GROUP_CONCAT bound aggregate={} prepared_projection={}",
                agg_plan.id(),
                reader_plan.id()
            );
        } else {
            sql_proof_trace!(
                "TiForth bounded GROUP_CONCAT bound aggregate={} bounded_input={}",
                agg_plan.id(),
                reader_plan.id()
            );
        }
        let boundary = Arc::<tiforth_route_stats::Boundary>::default();
        let agg_meta = meta(ctx, agg_plan, plan_schema(agg_plan)?);
        let default_val =
            super::default_val(&agg_meta, agg.group_by_items.is_empty(), &agg.agg_funcs);
        let executor = Box::new(SqlCountExec {
            reader: AggRead::shared(
                child,
                hash_agg_chunks(native.workers, &agg_meta),
                &ctx.statement_memory(),
                &boundary,
            ),
            meta: agg_meta,
            _default_val: default_val,
            run_statement: run_statement(ctx, state.reopen_apply_inner),
            statement: ctx.statement_memory(),
            reader_id: reader_plan.id(),
            agg_id: agg_plan.id(),
            parent_id: parent.id(),
            parent_kind: if parent.id() == agg_plan.id() {
                "root"
            } else {
                "projection"
            },
            order: None,
            projection: None,
            binding: ProductBinding::Typed(binding),
            spill: plan.spill,
            tasks: plan.tasks,
            mode: Mode::Run,
            reopened: state.reopen_apply_inner.then(ReopenedAggregate::default),
            run: None,
            output_check: Default::default(),
            boundary: boundary.clone(),
            #[cfg(feature = "tiforth-product-hash-agg")]
            declared: None,
        });
        state.decisions.delegated(agg_plan, &[]);
        // The native HashAgg's worker stats, when it would run parallel
        // (#17).
        tiforth_route_stats::RouteStats::default()
            .hash_agg_workers(state, agg_plan.id(), native.workers)
            .boundary(state, &ctx.statement_memory(), agg_plan.id(), &boundary)
            .wrap(executor)
    } else {
        state.decisions.native_declined(agg_plan, "R39");
        // Reuse the same unopened native projection and its physical child.
        build_agg_from_child_exec(
            agg_plan,
            &agg.agg_funcs,
            &agg.group_by_items,
            false,
            child,
            ctx,
            !state.untraced,
        )?
    };
    Ok(Some(SelectedCount {
        executor: state.meter(agg_plan, executor, ctx.statement_memory()),
        projected: false,
    }))
}

fn output_projection(
    parent: &PhysicalPlan,
    input: &Schema,
    order: [usize; 2],
    ctx: &crate::StmtContext,
) -> Result<Option<OutputProjection>, DriverError> {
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
    Ok(slots.map(|slots| OutputProjection {
        slots,
        aggregate_meter: ruv2::Ruv2NextCache::new("*aggregate.HashAggExec", ctx.ruv2_metrics()),
    }))
}

fn signed_bigint(ty: &FieldType) -> bool {
    ty.code() == FieldTypeCode::LongLong && !ty.is_unsigned() && !ty.is_array()
}

#[cfg(feature = "tiforth-product-hash-agg")]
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

fn count_rejected(error: UnsupportedOperator) -> DriverError {
    sql_proof_trace!("TiForth experimental SQL COUNT rejected {error}");
    tidb_terror::MysqlError::from_parts(
        UnsupportedOperator::ERROR_CODE,
        UnsupportedOperator::SQLSTATE
            .as_bytes()
            .try_into()
            .expect("the shared SQLSTATE has five bytes"),
        error.to_string(),
    )
    .into()
}

#[cfg(not(feature = "tiforth-product-hash-agg"))]
fn count_input_schema(child: &dyn Executor) -> ArrowSchema {
    ArrowSchema::new(
        child
            .schema()
            .columns
            .iter()
            .zip(child.ret_field_types())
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

impl KeyedMatch {
    fn unbound(self) -> Result<Option<CountBinding>, DriverError> {
        match self {
            Self::Bound(binding) => Ok(Some(binding)),
            Self::Fallback => Ok(None),
            Self::Refused(reason) => Err(count_rejected(reason)),
        }
    }
}

fn bind(
    agg_plan: &PhysicalPlan,
    agg: &PhysicalHashAgg,
    child: &dyn Executor,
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
    let Some(bound) = resolved_descriptors(&agg.agg_funcs, child.schema())? else {
        return Ok(KeyedMatch::Fallback);
    };
    let schema = plan_schema(agg_plan)?;
    if bound.len() != 2
        || schema.len() != bound.len()
        || child.schema().len() != child.ret_field_types().len()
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
    let group = resolve_expressions(&agg.group_by_items, child.schema())?;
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
        let input = count_input_schema(child);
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
        let fields = child.ret_field_types();
        let Some(key) = fields.get(key_slot) else {
            return reject(unsupported("a missing grouping column"));
        };
        if !signed_bigint(key) {
            return reject(unsupported("a grouping key other than signed Int64"));
        }
        if let CountArgument::Column(slot) = argument {
            let Some(field) = fields.get(slot) else {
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
        key_nullable: tidb_expr::tiforth_binding::nullable(&child.ret_field_types()[key_slot]),
        #[cfg(not(feature = "tiforth-product-hash-agg"))]
        argument,
        #[cfg(feature = "tiforth-product-hash-agg")]
        product: ProductBinding::Key {
            time_zone,
            slot: key_slot,
            nullable: tidb_expr::tiforth_binding::nullable(&child.ret_field_types()[key_slot]),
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
        projectable: count_star && child.ret_field_types().len() == 1 && key_slot == 0,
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
    reader: Arc<Mutex<AggRead>>,
    spill: Option<product::Spill>,
    projection: Option<Arc<CountProjection>>,
    finished: bool,
}

#[cfg(feature = "tiforth-product-hash-agg")]
impl Drop for Run {
    fn drop(&mut self) {
        // No step of the run can be running after the producer joins.
        drop(self.run.take());
        self.reader
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .release();
    }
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
fn producer_error(statement: &crate::StatementMemory, error: product::Error) -> ExecError {
    if let Err(stop) = statement.check() {
        return ExecError::Mysql(stop.to_mysql_error());
    }
    if let Some(error) = error.native_error() {
        return error;
    }
    diagnostic(statement, error)
}

#[cfg(feature = "tiforth-product-hash-agg")]
impl Run {
    fn next_page(&mut self, limit: NonZeroUsize) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        if self.finished {
            return Ok(None);
        }
        let run = self.run.as_mut().expect("an open aggregate run");
        Ok(run.take(limit.get())?.map(|(page, rows)| {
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
    reader: Arc<Mutex<AggRead>>,
    statement: crate::StatementMemory,
    run_statement: crate::StatementMemory,
    reader_id: i32,
    agg_id: i32,
    parent_id: i32,
    parent_kind: &'static str,
    order: Option<[usize; 2]>,
    projection: Option<OutputProjection>,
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

impl SqlCountExec {
    fn input(&self) -> std::sync::MutexGuard<'_, AggRead> {
        self.reader
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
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
        self.run.is_some() && self.input().stream_input_empty == Some(true)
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
        let opened = self.input().reader.open();
        if let Err(error) = opened {
            drop(prepared);
            if let Some(reopened) = &self.reopened {
                let _ = reopened.rounds.wait();
                let _ = self.input().reader.close();
            }
            return Err(error);
        }
        {
            let mut reader = self.input();
            if let Some(spill) = &spill {
                // Keep the Chunk's unwind-safe independent charge while its
                // tracked bytes contribute to native aggregate spill pressure.
                chunk_tracker.attach_to(&spill.tracker);
            }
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
        let source =
            host.input::<product::Types>("statement-backed TiDB reader", self.reader.clone());
        let producer = {
            let spill = spill.as_ref().map(product::Spill::binding);
            let projection = projection.clone();
            let proof = proof.clone();
            async move {
                let produced =
                    product::produce(shared, source, memory, spill, projection, proof, &host).await;
                host.join().await;
                produced.map_err(|error| producer_error(host.statement(), error))
            }
        };
        run.spawn(producer);
        self.run = Some(Run {
            proof,
            run: Some(run),
            reader: self.reader.clone(),
            spill,
            projection,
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
                    "TiForth experimental SQL {} opened reader={} aggregate={} {}={}",
                    trace_name,
                    self.reader_id,
                    self.agg_id,
                    self.parent_kind,
                    self.parent_id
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
                "TiForth experimental SQL COUNT opened reader={} aggregate={} {}={} predecessor={}",
                self.reader_id,
                self.agg_id,
                self.parent_kind,
                self.parent_id,
                self.agg_id
            );
        }
        Ok(())
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        req.reset();
        crate::tiforth_window_probe::aggregate_next(self.agg_id);
        let limit = NonZeroUsize::new(req.required_rows().max(1)).unwrap();
        let reader = self.reader.clone();
        let run = self
            .run
            .as_mut()
            .ok_or_else(|| ExecError::internal("TiForth COUNT is not open"))?;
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
            let mut next = || {
                // The child's rows count toward the Next that waits for them.
                reader
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .next_io = ruv2::current_next_io_acc();
                run.next_page(demand)
            };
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
                    let counts = page
                        .column(1)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .ok_or_else(|| ExecError::internal("missing COUNT proof column"))?;
                    slice_proof::capture(statement, counts);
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
            self.input().release();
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
        let closed = self.input().reader.close();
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
