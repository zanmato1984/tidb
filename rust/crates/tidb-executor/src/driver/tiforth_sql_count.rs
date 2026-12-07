//! Private, default-off physical binding for one serial grouped COUNT.

use super::*;
use crate::ExecError;
use arrow_array::{Int64Array, RecordBatch};
#[cfg(not(feature = "tiforth-product-hash-agg"))]
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
#[cfg(not(feature = "tiforth-product-hash-agg"))]
use grouped_count_probe::{
    BoundGroupedCount, CountArgument, SpillGroups, UnsupportedOperator, bind_grouped_count,
};
#[cfg(not(feature = "tiforth-product-hash-agg"))]
use grouped_count_probe::{CountProjection, HashAggPipeline, hashagg::HashAgg, pull::CountPull};
#[cfg(feature = "tiforth-product-hash-agg")]
use product::{CountProjection, Proof};
use std::num::NonZeroUsize;
#[cfg(not(feature = "tiforth-product-hash-agg"))]
use tidb_chunk::row::Row;
#[cfg(not(feature = "tiforth-product-hash-agg"))]
use tidb_executor_aggregate::agg_hash_executor::SerialGrouping;
use tidb_executor_internal_exec::ruv2;
#[cfg(feature = "tiforth-product-hash-agg")]
use tiforth_operator::catalog::{CountArgument, UnsupportedOperator};
#[cfg(feature = "tiforth-product-hash-agg")]
use tiforth_pipeline::pull::BatchPull;

#[path = "tiforth_input.rs"]
mod input;
#[cfg(feature = "tiforth-product-hash-agg")]
#[path = "tiforth_spill.rs"]
pub(in crate::driver) mod spill_io;
#[cfg(feature = "tiforth-product-hash-agg")]
#[path = "tiforth_hash_agg_run.rs"]
mod product;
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

pub(super) fn mode() -> Option<Mode> {
    match std::env::var("TIFORTH_EXPERIMENT_SQL_COUNT").as_deref() {
        Ok("on") => Some(Mode::Run),
        Ok("retain-first") => Some(Mode::RetainFirst),
        Ok("fail-before-write") => Some(Mode::FailBeforeWrite),
        _ => None,
    }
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
) -> Result<Option<Box<dyn Executor>>, DriverError> {
    Ok(
        select_with_projection(root, catalog, ctx, state, mode, false)?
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
) -> Result<Option<SelectedCount>, DriverError> {
    build_count(only_child(root)?, root, catalog, ctx, state, mode, project)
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
) -> Result<Option<Box<dyn Executor>>, DriverError> {
    Ok(
        build_count(agg_plan, parent, catalog, ctx, state, mode, false)?
            .map(|selection| selection.executor),
    )
}

#[cfg(feature = "tiforth-product-hash-agg")]
pub(super) fn build_stream(
    plan: &PhysicalPlan,
    descriptors: &[AggFuncDesc],
    groups: &[Expression],
    child: Box<dyn Executor>,
    ctx: &crate::StmtContext,
    register: bool,
) -> Result<Box<dyn Executor>, DriverError> {
    let statement = ctx.statement_memory();
    // StreamAgg consumes one native child cursor. Any parallel upstream
    // workers stay behind that cursor and its existing ordered merge.
    // The resident scalar state and the one open ordered group both use
    // the statement page account, regardless of the host spill setting.
    let binding = if statement.allows_tiforth_page_budget()
        && ctx.executor_runtime_stats_source().is_none()
    {
        typed::bind_stream(plan, descriptors, groups, child.as_ref())?
    } else {
        None
    };
    if let Some(typed) = binding {
        return Ok(Box::new(SqlCountExec {
            meta: meta(ctx, plan, plan_schema(plan)?),
            reader: child,
            statement,
            reader_id: only_child(plan)?.id(),
            agg_id: plan.id(),
            parent_id: plan.id(),
            parent_kind: "stream",
            order: None,
            projection: None,
            binding: ProductBinding::Typed(typed),
            preserve_spill: false,
            mode: Mode::Run,
            run: None,
        }));
    }
    build_agg_from_child_exec(plan, descriptors, groups, true, child, ctx, register)
}

fn build_count(
    agg_plan: &PhysicalPlan,
    parent: &PhysicalPlan,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    mode: Mode,
    project: bool,
) -> Result<Option<SelectedCount>, DriverError> {
    let PhysicalPlan::HashAgg(agg) = agg_plan else {
        return Ok(None);
    };
    let statement = ctx.statement_memory();
    let preserve_spill = !agg.group_by_items.is_empty()
        && statement.tmp_storage_on_oom()
        && mode == Mode::Run
        && track_aggregate_memory_usage(ctx);
    #[cfg(feature = "tiforth-product-hash-agg")]
    if preserve_spill
        && (statement.configured_spill_storage().is_none()
            || matches!(parent, PhysicalPlan::HashJoin(_)))
    {
        // The native HashJoin's probe fetcher calls child Next from its CPU
        // pool. The spill route needs the SELECT's blocking pull terminal.
        return Ok(None);
    }
    if ctx.hashagg_concurrency() != (1, 1)
        || ctx.executor_concurrency() != 1
        || !(statement.allows_tiforth_serial_budget()
            || preserve_spill && statement.allows_tiforth_page_budget())
        || ctx.executor_runtime_stats_source().is_some()
    {
        return Ok(None);
    }
    let input_plan = only_child(agg_plan)?;
    #[cfg(feature = "tiforth-product-hash-agg")]
    if mode == Mode::Run && parent.id() == agg_plan.id()
        && ctx.projection_concurrency() == 1
    {
        if let Some(selected) =
            build_group_concat(agg_plan, parent, input_plan, catalog, ctx, state, preserve_spill)?
        {
            return Ok(Some(selected));
        }
    }
    let reader_plan = match input_plan {
        PhysicalPlan::TableReader(_) => input_plan,
        #[cfg(feature = "tiforth-product-hash-agg")]
        PhysicalPlan::Projection(projection)
            if mode == Mode::Run
                && ctx.projection_concurrency() == 1
                && typed::accepts_native_projection(agg, &projection.exprs) =>
        {
            only_child(input_plan)?
        }
        _ => return Ok(None),
    };
    let PhysicalPlan::TableReader(reader) = reader_plan else {
        return Ok(None);
    };
    let Some(PhysicalPlan::TableScan(scan)) = reader.table_plan.as_deref() else {
        return Ok(None);
    };
    if !tidb_config::tikvcfg::get_global_config()
        .tikv_client
        .enable_chunk_rpc
        || reader.store_type != tidb_kv::store_type::StoreType::TiKv
        || scan.is_partition
        || scan.dynamic_partition_access.is_some()
        || !scan.group_by_col_idxs.is_empty()
    {
        return Ok(None);
    }
    if scan
        .table
        .as_ref()
        .is_none_or(|table| table.read().is_common_handle)
    {
        return Ok(None);
    }
    // Construction can shape the reader schema. Bind against that same
    // unopened reader; a rejection must not rebuild it or acquire its cursor.
    let mut child = build_with_state(reader_plan, catalog, ctx, state)?;
    let ordinary_reader = child
        .union_scan_reader()
        .and_then(|r| r.downcast_ref::<crate::table_reader::TableReaderExecutor>())
        .is_some_and(crate::table_reader::TableReaderExecutor::supports_tiforth_input);
    #[cfg(feature = "tiforth-product-hash-agg")]
    if let PhysicalPlan::Projection(projection) = input_plan {
        let expressions = resolve_expressions(&projection.exprs, child.schema())?;
        let executor = native_projection_from_child(
            input_plan,
            meta(ctx, input_plan, plan_schema(input_plan)?),
            expressions,
            child,
            ctx,
            state,
            projection.avoid_column_evaluator,
        );
        child = if state.untraced {
            executor
        } else {
            state.meter(input_plan, executor, ctx.statement_memory())
        };
    }
    let fragment = if ordinary_reader {
        let keyed = if matches!(input_plan, PhysicalPlan::TableReader(_)) {
            bind(agg_plan, agg, child.as_ref(), preserve_spill)?
        } else {
            KeyedMatch::Fallback
        };
        match keyed {
            KeyedMatch::Bound(binding) => Some(binding),
            other => {
                #[cfg(feature = "tiforth-product-hash-agg")]
                let typed_binding = if mode == Mode::Run {
                    typed::bind(agg_plan, agg, child.as_ref(), None)?.map(|bound| CountBinding {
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
        }
    } else {
        None
    };
    if let Some(binding) = fragment {
        #[cfg(not(feature = "tiforth-product-hash-agg"))]
        if preserve_spill {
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
            && ctx.projection_concurrency() == 1
            && mode != Mode::RetainFirst
            && binding.projectable
            && scan
                .table
                .as_ref()
                .is_some_and(|table| !table.read().pk_is_handle)
        {
            output_projection(
                parent,
                &agg_schema,
                binding.output_order.expect("keyed projection has two output slots"),
                ctx,
            )?
        } else {
            None
        };
        let projected = projection.is_some();
        let (owner, schema) = if projected {
            (parent, plan_schema(parent)?)
        } else {
            (agg_plan, agg_schema)
        };
        let exec = SqlCountExec {
            meta: meta(ctx, owner, schema),
            reader: child,
            statement,
            reader_id: reader_plan.id(),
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
            preserve_spill,
            mode,
            run: None,
        };
        return Ok(Some(SelectedCount {
            executor: state.meter(owner, Box::new(exec), ctx.statement_memory()),
            projected,
        }));
    }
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
fn build_group_concat(
    agg_plan: &PhysicalPlan,
    parent: &PhysicalPlan,
    reader_plan: &PhysicalPlan,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    preserve_spill: bool,
) -> Result<Option<SelectedCount>, DriverError> {
    let PhysicalPlan::HashAgg(agg) = agg_plan else {
        return Ok(None);
    };
    let Some(proof) = typed::group_concat_proof(agg, reader_plan, ctx)? else {
        return Ok(None);
    };
    let child = build_with_state(reader_plan, catalog, ctx, state)?;
    let executor: Box<dyn Executor> = if let Some(binding) =
        typed::bind(agg_plan, agg, child.as_ref(), Some(&proof))?
    {
        if matches!(reader_plan, PhysicalPlan::Projection(_)) {
            sql_proof_trace!(
                "TiForth bounded GROUP_CONCAT bound aggregate={} prepared_projection={}",
                agg_plan.id(), reader_plan.id()
            );
        } else {
            sql_proof_trace!(
                "TiForth bounded GROUP_CONCAT bound aggregate={} bounded_input={}",
                agg_plan.id(), reader_plan.id()
            );
        }
        Box::new(SqlCountExec {
            meta: meta(ctx, agg_plan, plan_schema(agg_plan)?),
            reader: child,
            statement: ctx.statement_memory(),
            reader_id: reader_plan.id(),
            agg_id: agg_plan.id(),
            parent_id: parent.id(),
            parent_kind: if parent.id() == agg_plan.id() { "root" } else { "projection" },
            order: None,
            projection: None,
            binding: ProductBinding::Typed(binding),
            preserve_spill,
            mode: Mode::Run,
            run: None,
        })
    } else {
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
    Key { slot: usize, nullable: bool, argument: CountArgument },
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
            slot: key_slot,
            nullable: tidb_expr::tiforth_binding::nullable(&child.ret_field_types()[key_slot]),
            argument,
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

struct Run {
    #[cfg(not(feature = "tiforth-product-hash-agg"))]
    aggregate: Arc<HashAgg>,
    #[cfg(feature = "tiforth-product-hash-agg")]
    proof: Arc<Proof>,
    #[cfg(feature = "tiforth-product-hash-agg")]
    spill: Option<product::Spill>,
    input: Arc<input::Input>,
    #[cfg(not(feature = "tiforth-product-hash-agg"))]
    pull: CountPull,
    #[cfg(feature = "tiforth-product-hash-agg")]
    pull: BatchPull<product::Error>,
    projection: Option<Arc<CountProjection>>,
    chunk: Chunk,
    chunk_tracker: Arc<tidb_memory::Tracker>,
    stream_input_empty: Option<bool>,
    finished: bool,
}

impl Drop for Run {
    fn drop(&mut self) {
        self.chunk_tracker.replace_bytes_used(0);
    }
}

fn diagnostic(statement: &crate::StatementMemory, error: impl std::fmt::Display) -> ExecError {
    match statement.check() {
        Err(stop) => ExecError::Mysql(stop.to_mysql_error()),
        Ok(()) => ExecError::internal(format!("TiForth grouped COUNT: {error}")),
    }
}

// BP can reschedule its own continuation even at DOP 1.
// A dedicated wake slot does not enter another futures executor: TableReader
// is a synchronous native API and may drive its own executor internally.
struct PullWake(std::sync::mpsc::SyncSender<()>);

impl std::task::Wake for PullWake {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        let _ = self.0.try_send(());
    }
}

impl Run {
    fn next_page(
        &mut self,
        limit: NonZeroUsize,
        reader: &mut dyn Executor,
        statement: &crate::StatementMemory,
    ) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        use std::future::Future;
        use std::task::{Context, Poll, Waker};

        if self.finished {
            return Ok(None);
        }
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        let waker = Waker::from(Arc::new(PullWake(sender)));
        #[cfg(feature = "tiforth-product-hash-agg")]
        let _kill = self.spill.as_ref().map(|_| {
            let waker = waker.clone();
            statement.sql_killer().subscribe_kill(move |_| waker.wake_by_ref())
        });
        let mut cx = Context::from_waker(&waker);
        let mut pending = std::pin::pin!(self.pull.next(limit));
        let page = loop {
            if let Poll::Ready(page) = pending.as_mut().poll(&mut cx) {
                break page.map_err(|e| {
                    if let Err(stop) = statement.check() {
                        return ExecError::Mysql(stop.to_mysql_error());
                    }
                    #[cfg(feature = "tiforth-product-hash-agg")]
                    if let Some(error) = e.native_error() {
                        return error;
                    }
                    diagnostic(statement, e)
                })?;
            }
            if let Some(waiter) = self.input.waiter() {
                let before = self.chunk.memory_usage();
                self.chunk.reset();
                let fetched = reader.next(&mut self.chunk);
                self.chunk_tracker
                    .consume(self.chunk.memory_usage() - before);
                fetched?;
                if let Some(empty) = self.stream_input_empty.as_mut() {
                    *empty &= self.chunk.num_rows() == 0;
                    sql_proof_trace!(
                        "TiForth BP stream child requested={} rows={}",
                        self.chunk.required_rows(), self.chunk.num_rows()
                    );
                }
                statement
                    .check()
                    .map_err(|stop| ExecError::Mysql(stop.to_mysql_error()))?;
                self.input
                    .supply(&self.chunk)
                    .map_err(|e| diagnostic(statement, e))?;
                waiter.resume();
            }
            receiver.recv().expect("pull owns its wake sender");
        };
        self.finished = page.is_none();
        Ok(page)
    }
}

fn append_count_page(
    req: &mut Chunk,
    page: &RecordBatch,
    order: Option<[usize; 2]>,
) -> Result<(), ExecError> {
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
    write: impl Fn(&mut Chunk, &RecordBatch) -> Result<(), ExecError>,
) -> Result<(), ExecError> {
    let mut remaining = limit.get();
    while let Some(demand) = NonZeroUsize::new(remaining) {
        let Some(page) = read(demand)? else {
            break;
        };
        write(req, &page)?;
        // BatchPull promises at most demand rows and keeps any unread
        // suffix parked for the next native request.
        remaining -= page.num_rows();
    }
    Ok(())
}

struct SqlCountExec {
    meta: ExecutorMeta,
    reader: Box<dyn Executor>,
    statement: crate::StatementMemory,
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
    #[cfg(feature = "tiforth-product-hash-agg")]
    preserve_spill: bool,
    mode: Mode,
    run: Option<Run>,
}

impl Executor for SqlCountExec {
    fn agg_tree_input_empty(&self) -> bool {
        self.run.as_ref().and_then(|run| run.stream_input_empty) == Some(true)
    }

    fn open(&mut self) -> Result<(), ExecError> {
        if self.mode == Mode::RetainFirst {
            slice_proof::release_from_next_statement(&self.statement)?;
        }
        #[cfg(feature = "tiforth-product-hash-agg")]
        let spill = self.preserve_spill.then(|| {
            product::Spill::new(&self.statement, i64::from(self.agg_id))
                .expect("spill route was offered configured native storage")
        });
        #[cfg(feature = "tiforth-product-hash-agg")]
        let memory = if let Some(spill) = &spill {
            tidb_tiforth_statement::bind_spill_groups(&self.statement, spill.tracker.clone())
        } else if self.parent_kind == "stream" {
            // Match build_stream's page-budget admission when native temp
            // storage is enabled for the statement's other operators.
            tidb_tiforth_statement::bind_page(&self.statement)
        } else {
            tidb_tiforth_statement::bind(&self.statement)
        };
        #[cfg(not(feature = "tiforth-product-hash-agg"))]
        let memory = tidb_tiforth_statement::bind(&self.statement);
        let memory = memory.map_err(|e| diagnostic(&self.statement, e))?;
        #[cfg(not(feature = "tiforth-product-hash-agg"))]
        let aggregate = Arc::new(
            HashAgg::new(memory.clone(), 1, 32, 0).map_err(|e| diagnostic(&self.statement, e))?,
        );
        #[cfg(not(feature = "tiforth-product-hash-agg"))]
        let input = Arc::new(input::Input::new(
            memory.clone(),
            self.key_slot,
            self.key_nullable,
        ));
        #[cfg(feature = "tiforth-product-hash-agg")]
        let (input, shared) = match &self.binding {
            ProductBinding::Key { slot, nullable, argument } => {
                let input = Arc::new(input::Input::new(memory.clone(), *slot, *nullable));
                let bound = product::bind(&input, *argument, *slot)
                    .map_err(|e| diagnostic(&self.statement, e))?;
                (input, product::BoundAggregate::Single(bound))
            }
            ProductBinding::Typed(typed) => {
                let input = Arc::new(input::Input::typed(
                    memory.clone(), typed.schema.clone(), typed.native.clone(),
                ));
                (input, typed.bound.clone())
            }
        };
        self.reader.open()?;
        let projection = self
            .projection
            .as_ref()
            .map(|config| Arc::new(CountProjection::new(config.slots.clone())));
        #[cfg(not(feature = "tiforth-product-hash-agg"))]
        let pull = {
            let mut pipeline = HashAggPipeline::new(aggregate.clone(), input.clone());
            if let Some(pipe) = &projection {
                pipeline = pipeline.project_output(pipe.clone());
            }
            CountPull::new(pipeline)
        };
        #[cfg(feature = "tiforth-product-hash-agg")]
        let proof = Arc::new(Proof::default());
        #[cfg(feature = "tiforth-product-hash-agg")]
        let pull = product::pull(
            shared,
            input.clone(),
            memory,
            self.statement.clone(),
            spill.as_ref().map(product::Spill::binding),
            projection.clone(),
            proof.clone(),
        );
        let chunk_tracker = self.statement.operator_tracker(i64::from(self.agg_id));
        #[cfg(feature = "tiforth-product-hash-agg")]
        if let Some(spill) = &spill {
            // Keep the Chunk's unwind-safe independent charge while its
            // tracked bytes contribute to native aggregate spill pressure.
            chunk_tracker.attach_to(&spill.tracker);
        }
        let run = Run {
            pull,
            projection,
            #[cfg(not(feature = "tiforth-product-hash-agg"))]
            aggregate,
            #[cfg(feature = "tiforth-product-hash-agg")]
            proof,
            #[cfg(feature = "tiforth-product-hash-agg")]
            spill,
            input,
            chunk: self.reader.new_chunk(),
            chunk_tracker,
            stream_input_empty: (self.parent_kind == "stream").then_some(true),
            finished: false,
        };
        // The native reader chunk remains live while BP consumes the Arrow keys.
        // Its column capacities belong to this aggregate until the run closes.
        run.chunk_tracker.consume(run.chunk.memory_usage());
        self.run = Some(run);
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
            #[cfg(feature = "tiforth-product-hash-agg")]
            if let ProductBinding::Typed(typed) = &self.binding {
                let strategy = typed.bound.name();
                let (physical, trace_name) = if self.parent_kind == "stream" {
                    ("StreamAgg", strategy)
                } else {
                    ("HashAgg", "HashAgg")
                };
                sql_proof_trace!(
                    "TiForth experimental SQL {} opened reader={} aggregate={} {}={}",
                    trace_name, self.reader_id, self.agg_id, self.parent_kind, self.parent_id
                );
                sql_proof_trace!(
                    "TiForth BP aggregate_strategy={} physical={} aggregate={}",
                    strategy, physical, self.agg_id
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
        let limit = NonZeroUsize::new(req.required_rows().max(1)).unwrap();
        let run = self
            .run
            .as_mut()
            .ok_or_else(|| ExecError::internal("TiForth COUNT is not open"))?;
        let projection = self.projection.as_ref();
        let order = projection.is_none().then_some(self.order).flatten();
        let write = |req: &mut Chunk, page: &RecordBatch| {
            #[cfg(feature = "tiforth-product-hash-agg")]
            if let ProductBinding::Typed(typed) = &self.binding {
                return super::tiforth_sql_projection::write_page(
                    page,
                    0..page.num_rows(),
                    typed.bound.output_schema().as_ref(),
                    self.meta.ret_field_types(),
                    req,
                );
            }
            append_count_page(req, page, order)
        };
        #[cfg(feature = "tiforth-product-hash-agg")]
        let serial_spill = run.spill.is_some();
        #[cfg(feature = "tiforth-product-hash-agg")]
        let stream = run.stream_input_empty.is_some();
        let mut read = |demand| {
            let mut next = || run.next_page(demand, self.reader.as_mut(), &self.statement);
            match projection {
                Some(projection) => projection.next_page(next),
                None => next(),
            }
        };
        #[cfg(feature = "tiforth-product-hash-agg")]
        if stream || serial_spill {
            // Native StreamAgg and serial spilling HashAgg fill the caller's
            // demand until EOF. BP can emit a shorter page between groups.
            let result = fill_aggregate_chunk(req, limit, read, write);
            if stream {
                if result.is_err() {
                    run.finished = true;
                }
                sql_proof_trace!(
                    "TiForth BP stream aggregate={} requested={} rows={}",
                    self.agg_id, limit, req.num_rows()
                );
            }
            return result;
        }
        if let Some(page) = read(limit)? {
            if self.mode == Mode::FailBeforeWrite {
                return Err(ExecError::Mysql(tidb_terror::MysqlError::unknown(
                    "TiForth injected failure before result write",
                )));
            }
            if self.mode == Mode::RetainFirst {
                let counts = page
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| ExecError::internal("missing COUNT proof column"))?;
                slice_proof::capture(&self.statement, counts);
            }
            write(req, &page)?;
        }
        Ok(())
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if let Some(run) = self.run.take() {
            #[cfg(feature = "tiforth-product-hash-agg")]
            let mut run = run;
            if let Some(projection) = &run.projection {
                sql_proof_trace!(
                    "TiForth BP projection={} pages={}",
                    self.parent_id,
                    projection.pages()
                );
            }
            #[cfg(not(feature = "tiforth-product-hash-agg"))]
            let (merges, outputs) = (run.aggregate.merge_calls(), run.aggregate.source_calls());
            #[cfg(feature = "tiforth-product-hash-agg")]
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
            #[cfg(feature = "tiforth-product-hash-agg")]
            if let Some(spill) = run.spill.take() {
                // The SELECT driver and connection worker close this native
                // pull terminal before retiring the original disk-account tree.
                drop(run);
                let (requests, writes, reads, peak, live) = spill.close();
                sql_proof_trace!(
                    "TiForth BP native spill aggregate={} requests={requests} writes={writes} reads={reads} peak={peak} live={live} memory_peak={} memory_after={}",
                    self.agg_id,
                    spill.tracker.max_consumed(),
                    spill.tracker.bytes_consumed(),
                );
            }
        }
        self.reader.close()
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
