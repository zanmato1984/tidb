//! Opt-in streaming fragment over the native child's resolved SQL output.
//! Only this adapter knows about TiDB Chunk layout, plan IDs or SQL metadata.

use super::*;
use crate::ExecError;
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, DurationNanosecondArray, Float32Array, Float64Array,
    Int64Array, ListArray, RecordBatch, RecordBatchOptions, StructArray,
    UInt8Array, UInt64Array,
};
use arrow_buffer::{ArrowNativeType, NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Schema as ArrowSchema, SchemaRef, TimeUnit};
use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, Weak};
use tidb_expr::tiforth_binding::{self, field_type, nullable};
use tidb_exprctx::Columns;
use tidb_proto::tipb::ScalarFuncSig;
#[path = "statement_selection.rs"]
mod statement_selection;
#[path = "tiforth_sql_push.rs"]
pub(super) mod tiforth_sql_push;
#[path = "tiforth_window_values.rs"]
mod tiforth_window_values;
#[path = "tiforth_sql_functions.rs"]
mod tiforth_sql_functions;
use arrow_schema::ArrowError;
use broken_pipeline::{OpOutput, PipeOperator, SharedPipeOp, TaskContext, ThreadId};
use broken_pipeline::traits::arrow::{ArrowTypes, Batch};
use tiforth_sql_push::host_run::{self, NativeInput, NativeRead, StatementRun};
use tidb_executor_internal_exec::ruv2;
use tiforth_collation::charset::CharsetCondition;
use tiforth_expression::{BoundExpression, OutputEffectOrder, ReadOnlyWarningBudget};
use tiforth_functions::{
    cast::{IntegerCondition, NumericCondition},
    scalar::{ConditionLevel, FunctionRequirements, KernelError, SessionEffect, UnsupportedCall},
};
use tiforth_memory::{
    AdmittedScalars, BitmapLayout, HostMemory, MemoryError, ScalarLayout, SiteId,
};
use tidb_tiforth_statement::ChargeFloor;
use tiforth_operator::{
    catalog::{OperatorArguments, OperatorInput, OperatorKind, UnsupportedOperator},
    projection::{Projection, ProjectionError},
    selection as selection_pipe,
    spill::{poll_spill, SpillFuture, SpillPoll},
};
use tiforth_types::{
    statement::{
        AdmittedConditionPayload, KnownSourceFlags, RawSourceFlags, ReportedCondition,
        StatementTaskOrigin,
    },
    DateTimeValue, LogicalField, LogicalSchema,
};

fn input_fields(reader: &dyn Executor) -> Option<Vec<LogicalField<'_>>> {
    input_fields_for(reader, field_type)
}

pub(super) fn input_fields_for(
    reader: &dyn Executor,
    resolve: impl Fn(&FieldType) -> Option<tiforth_types::SqlType>,
) -> Option<Vec<LogicalField<'_>>> {
    input_fields_from(reader.schema(), reader.ret_field_types(), resolve)
}

fn input_fields_from<'a>(
    schema: &'a Schema,
    types: &[FieldType],
    resolve: impl Fn(&FieldType) -> Option<tiforth_types::SqlType>,
) -> Option<Vec<LogicalField<'a>>> {
    let columns = &schema.columns;
    if columns.len() != types.len() {
        return None;
    }
    columns
        .iter()
        .zip(types)
        .map(|(col, ty)| {
            Some(LogicalField {
                id: u64::try_from(col.unique_id).ok()?,
                name: &col.orig_name,
                nullable: nullable(ty),
                sql_type: resolve(ty)?,
            })
        })
        .collect()
}

pub(super) fn input_schema(fields: &[LogicalField<'_>]) -> ArrowSchema {
    ArrowSchema::new(
        fields
            .iter()
            .map(|f| {
                f.sql_type
                    .arrow_field(f.name, f.nullable)
                    .expect("validated host field")
            })
            .collect::<Vec<_>>(),
    )
}

#[derive(Clone, Copy)]
struct BoundedRead {
    session: usize,
    table: i64,
    rows: usize,
}

thread_local! {
    static BOUNDED_READ: std::cell::Cell<Option<BoundedRead>> = const { std::cell::Cell::new(None) };
}

/// A complete read of an exclusively owned, sealed table. The caller must
/// derive the bound from executed loads, exclude writers for the read's
/// lifetime and consume the result through EOF. Ordinary reads and cursors
/// carry no proof.
#[doc(hidden)]
pub fn begin_bounded_tiforth_read(
    memory: &crate::SessionMemory,
    table: i64,
    rows: usize,
) -> impl Drop {
    struct Scope(Option<BoundedRead>, std::marker::PhantomData<std::rc::Rc<()>>);
    impl Drop for Scope {
        fn drop(&mut self) {
            BOUNDED_READ.set(self.0);
        }
    }
    Scope(BOUNDED_READ.replace(Some(BoundedRead {
        session: Arc::as_ptr(memory.session_tracker()) as usize,
        table,
        rows,
    })), std::marker::PhantomData)
}

pub(super) struct Binding {
    bounded_read: Option<(usize, u64)>,
    requirements: FunctionRequirements,
    operator: BoundOperator,
    // Built once per statement; every written page shares it.
    output_schema: SchemaRef,
    statement_policy: (KnownSourceFlags, crate::StmtContext),
    signatures: Vec<ScalarFuncSig>,
    output_effect_order: OutputEffectOrder,
}

enum BoundOperator {
    Projection {
        outputs: Vec<(String, BoundExpression)>,
        selection: Option<SelectedInput>,
    },
    Selection {
        predicate: Vec<BoundExpression>,
        batched: bool,
    },
}

struct SelectedInput {
    id: i32,
    predicate: Vec<BoundExpression>,
    batched: bool,
    signature_count: usize,
    meter: Option<ruv2::Ruv2NextCache>,
}

/// Use the same resolved expressions, child and result metadata that the
/// native projection would receive. Names and SQL text do not select a route.
pub(super) fn bind(
    plan: &PhysicalPlan,
    child: &mut dyn Executor,
    expressions: &mut [Expression],
    output: &ExecutorMeta,
    ctx: &crate::StmtContext,
    moved_bytes: &mut bool,
) -> Option<Binding> {
    if !page_context(ctx) {
        return None;
    }
    let fields = input_fields(child)?;
    let input = LogicalSchema::new(&fields, [0; 32]).ok()?;
    bind_outputs(plan, expressions, output, input, None, ctx, moved_bytes, FallbackLog::Final)
}

fn check_catalog_calls(stage: &str, expressions: &[Expression]) -> Result<(), DriverError> {
    let rejection = if stage == "Projection" {
        tiforth_binding::first_projection_rejection(expressions)
    } else {
        tiforth_binding::first_rejection(expressions)
    };
    if let Some(error) = rejection {
        sql_proof_trace!("TiForth experimental SQL {stage} rejected {error}");
        let state = UnsupportedCall::SQLSTATE
            .as_bytes()
            .try_into()
            .expect("the shared SQLSTATE has five bytes");
        return Err(tidb_terror::MysqlError::from_parts(
            UnsupportedCall::ERROR_CODE,
            state,
            error.to_string(),
        )
        .into());
    }
    Ok(())
}

/// Who records a binder refusal for a delegation that stays native.
#[derive(Clone, Copy)]
enum FallbackLog {
    /// A later standalone attempt decides, and records, the same refusal.
    Deferred,
    /// This attempt makes the final decision.
    Final,
}

impl FallbackLog {
    /// Binding can move a literal's bytes out of the resolved expressions,
    /// so the node text comes from the untouched `plan` expressions.
    fn record(self, stage: &str, mut refusal: tiforth_binding::Refusal, plan: Option<&[Expression]>) {
        if let Self::Final = self {
            if let Some(plan) = plan {
                refusal.describe_from(plan);
            }
            trace_fallback(stage, &refusal);
        }
    }
}

/// The untouched expressions a Projection or Selection plan node holds.
fn plan_expressions(plan: &PhysicalPlan) -> Option<&[Expression]> {
    match plan {
        PhysicalPlan::Projection(projection) => Some(projection.exprs.as_slice()),
        PhysicalPlan::Selection(selection) => Some(selection.conditions.as_slice()),
        _ => None,
    }
}

/// The one record of a delegation that stays native because the binder
/// refused an expression. Only an enabled TIFORTH_EXPERIMENT_SQL_* stage binds.
fn trace_fallback(stage: &str, refusal: &tiforth_binding::Refusal) {
    sql_proof_trace!("TiForth experimental SQL {stage} fallback {refusal}");
    let site = refusal.site();
    let catalog = refusal.catalog_error();
    tracing::info!(
        stage,
        reason = refusal.reason(),
        rule = refusal.rule().map(tracing::field::debug),
        path = %site.path,
        node = site.node.as_deref(),
        signature = catalog.map(UnsupportedCall::signature),
        cause = catalog.and_then(UnsupportedCall::cause).map(tracing::field::debug),
        error = catalog.map(tracing::field::display),
        "TiForth SQL delegation fell back to the native executor"
    );
}

fn trace_signatures(expressions: &[Expression]) -> Vec<ScalarFuncSig> {
    fn collect(expr: &Expression, signatures: &mut Vec<ScalarFuncSig>) {
        if let Expression::ScalarFunction(f) = expr {
            signatures.push(f.pb_code());
            for (slot, child) in f.args.iter().enumerate() {
                let typed_operand = child.static_type().and_then(field_type).filter(|ty| {
                    matches!(
                        ty.kind,
                        tiforth_types::SqlKind::Bit { .. }
                            | tiforth_types::SqlKind::Enum(_)
                            | tiforth_types::SqlKind::Set(_)
                    )
                });
                if let Some(ty) = typed_operand {
                    sql_proof_trace!(
                        "TiForth experimental SQL bound typed operand {} slot={} kind={:?}",
                        f.pb_code().as_str_name(), slot, ty.kind
                    );
                }
                collect(child, signatures);
            }
        }
    }
    let mut signatures = Vec::new();
    if std::env::var("TIFORTH_EXPERIMENT_TRACE_BINDINGS").as_deref() == Ok("on") {
        for expr in expressions {
            collect(expr, &mut signatures);
        }
    }
    signatures
}

fn bind_outputs(
    plan: &PhysicalPlan,
    expressions: &mut [Expression],
    output: &ExecutorMeta,
    input: LogicalSchema<'_>,
    selection: Option<SelectedInput>,
    ctx: &crate::StmtContext,
    moved_bytes: &mut bool,
    log: FallbackLog,
) -> Option<Binding> {
    bind_projection_traced(
        expressions,
        physical_result_columns(plan, output.schema()),
        input,
        selection,
        ctx,
        moved_bytes,
        log,
        plan_expressions(plan),
    )
}

fn bind_projection(
    expressions: &mut [Expression],
    outputs: Vec<(String, FieldType)>,
    input: LogicalSchema<'_>,
    selection: Option<SelectedInput>,
    ctx: &crate::StmtContext,
    moved_bytes: &mut bool,
) -> Option<Binding> {
    bind_projection_traced(
        expressions, outputs, input, selection, ctx, moved_bytes, FallbackLog::Final, None,
    )
}

fn bind_projection_traced(
    expressions: &mut [Expression],
    outputs: Vec<(String, FieldType)>,
    input: LogicalSchema<'_>,
    selection: Option<SelectedInput>,
    ctx: &crate::StmtContext,
    moved_bytes: &mut bool,
    log: FallbackLog,
    plan: Option<&[Expression]>,
) -> Option<Binding> {
    // The host planner also represents column reordering and duplication as
    // a physical Projection. Bind those expressions against the same input.
    if expressions.is_empty() || expressions.len() != outputs.len() {
        return None;
    }
    let operator = OperatorKind::ALL
        .iter()
        .find(|op| **op == OperatorKind::Projection)?;
    let contract = operator.contract();
    if contract.input != OperatorInput::ArrowRecordBatch
        || contract.arguments != OperatorArguments::Projection
        || contract.input_batches_per_call != 1
        || contract.output_batches_per_input != 1
    {
        return None;
    }
    // Native EvaluatorSuite chooses the order of whole output columns
    // independently of the setting that chooses each expression's kernel.
    let output_effect_order =
        if tidb_expr::evaluator::vectorizable(expressions) {
            OutputEffectOrder::OutputMajor
        } else {
            OutputEffectOrder::RowMajor
        };
    tiforth_sql_functions::install();
    let (bound, requirements) = tiforth_binding::attach_projection(
        expressions,
        input,
        moved_bytes,
        tiforth_sql_functions::NativeFunctionContext::capabilities(ctx),
    )
    .map_err(|refusal| log.record("Projection", refusal, plan))
    .ok()?;
    let outputs = outputs.into_iter()
        .zip(expressions.iter().zip(bound))
        .enumerate()
        .map(|(index, ((name, native), (expr, bound)))| {
            tiforth_binding::compatible_output(index, expr, &bound, &native).map(|()| (name, bound))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|refusal| log.record("Projection", refusal, plan))
        .ok()?;
    let output_schema = Projection::<ArrowTypes>::bound_output_schema(&outputs).ok()?;
    Some(Binding {
        bounded_read: None,
        requirements,
        operator: BoundOperator::Projection { outputs, selection },
        output_schema: Arc::new(output_schema),
        statement_policy: (source_flags(ctx).ok()?, ctx.clone()),
        signatures: trace_signatures(expressions),
        output_effect_order,
    })
}

fn push_reader<'a>(
    plan: &PhysicalPlan,
    child: &'a mut dyn Executor,
) -> Option<&'a mut crate::table_reader::TableReaderExecutor> {
    let PhysicalPlan::TableReader(reader) = only_child(plan).ok()? else {
        return None;
    };
    let mut storage_plan = reader.table_plan.as_deref()?;
    if matches!(storage_plan, PhysicalPlan::Selection(_)) {
        // The host reader still executes its pushed predicate. The local
        // fragment sees exactly the reader's filtered output layout.
        storage_plan = only_child(storage_plan).ok()?;
    }
    let PhysicalPlan::TableScan(scan) = storage_plan else {
        return None;
    };
    if reader.store_type != tidb_kv::store_type::StoreType::TiKv
        || scan.is_partition
        || scan.dynamic_partition_access.is_some()
        || !scan.group_by_col_idxs.is_empty()
        || {
            let table = scan.table.as_ref()?.read();
            table.pk_is_handle || table.is_common_handle
        }
    {
        return None;
    }
    let native = child
        .union_scan_reader()?
        .downcast_mut::<crate::table_reader::TableReaderExecutor>()?;
    native.supports_tiforth_input().then_some(native)
}

/// The routes run as many tasks as the native executor they replace has
/// workers (#refine:#49 B2 PR3), so they are taken at any executor and
/// projection concurrency. A pull fragment does not detach: the server
/// uses its ordinary materialized cursor while the prepared statement
/// account is live. The native reader keeps its own workers beneath it.
fn page_context(ctx: &crate::StmtContext) -> bool {
    ctx.statement_memory().allows_tiforth_page_budget()
        && ctx.executor_runtime_stats_source().is_none()
        && tidb_config::tikvcfg::get_global_config().tikv_client.enable_chunk_rpc
}

pub(super) fn bind_selection(
    plan: &PhysicalPlan,
    child: &mut dyn Executor,
    filters: &mut [Expression],
    output: &Schema,
    ctx: &crate::StmtContext,
    moved_bytes: &mut bool,
) -> Result<Option<Binding>, DriverError> {
    if !page_context(ctx) || matches!(only_child(plan)?, PhysicalPlan::TableDual(_)) {
        return Ok(None);
    }
    let Some(fields) = input_fields(child) else {
        return Ok(None);
    };
    let Ok(input) = LogicalSchema::new(&fields, [0; 32]) else {
        return Ok(None);
    };
    let batched = tidb_expr::evaluator::vectorizable(filters);
    let Some(predicate) = bind_predicate(
        child, filters, output, input, moved_bytes, FallbackLog::Final, plan_expressions(plan),
    )? else {
        return Ok(None);
    };
    let Ok(flags) = source_flags(ctx) else {
        return Ok(None);
    };
    Ok(Some(Binding {
        bounded_read: None,
        requirements: FunctionRequirements::default(),
        operator: BoundOperator::Selection { predicate, batched },
        output_schema: Arc::new(input_schema(&fields)),
        statement_policy: (flags, ctx.clone()),
        signatures: trace_signatures(filters),
        output_effect_order: OutputEffectOrder::RowMajor,
    }))
}

fn bind_predicate(
    child: &dyn Executor,
    filters: &mut [Expression],
    output: &Schema,
    input: LogicalSchema<'_>,
    moved_bytes: &mut bool,
    log: FallbackLog,
    plan: Option<&[Expression]>,
) -> Result<Option<Vec<BoundExpression>>, DriverError> {
    if output.columns.iter().map(|c| c.unique_id).ne(child
        .schema()
        .columns
        .iter()
        .map(|c| c.unique_id))
        || output
            .columns
            .iter()
            .map(|c| c.ret_type.as_ref())
            .ne(child.ret_field_types().iter().map(Some))
    {
        return Ok(None);
    }
    check_catalog_calls("Selection", filters)?;
    if filters.is_empty() {
        return Ok(None);
    }
    let predicates = match tiforth_binding::attach(filters, input, moved_bytes) {
        Ok(predicates) => predicates,
        Err(refusal) => {
            log.record("Selection", refusal, plan);
            return Ok(None);
        }
    };
    Ok(predicates.into_iter().map(selection_pipe::bind_truth)
        .collect::<Result<Vec<_>, _>>().ok())
}

fn bind_composed(
    root: &PhysicalPlan,
    selection: &PhysicalPlan,
    reader: &mut dyn Executor,
    filters: &mut [Expression],
    selected_schema: &Schema,
    ctx: &crate::StmtContext,
    moved_bytes: &mut bool,
    retry_selection: bool,
    retry_projection: bool,
) -> Result<Option<(Binding, ExecutorMeta)>, DriverError> {
    let PhysicalPlan::Projection(projection) = root else {
        return Ok(None);
    };
    if !page_context(ctx) {
        return Ok(None);
    }
    let Some(fields) = input_fields(reader) else {
        return Ok(None);
    };
    let Ok(input) = LogicalSchema::new(&fields, [0; 32]) else {
        return Ok(None);
    };
    let batched = tidb_expr::evaluator::vectorizable(filters);
    // A standalone Selection retries these filters and records the refusal.
    let predicate_log = if retry_selection { FallbackLog::Deferred } else { FallbackLog::Final };
    let Some(predicate) = bind_predicate(
        reader, filters, selected_schema, input, moved_bytes, predicate_log,
        plan_expressions(selection),
    )?
    else {
        return Ok(None);
    };
    let mut expressions = resolve_expressions(&projection.exprs, selected_schema)?;
    let output = meta(ctx, root, plan_schema(root)?);
    let signatures = trace_signatures(filters);
    let selected = SelectedInput {
        id: selection.id(),
        predicate,
        batched,
        signature_count: signatures.len(),
        meter: ruv2::Ruv2NextCache::new("*executor.SelectionExec", ctx.ruv2_metrics()),
    };
    // This Projection's locally resolved vector can be dropped on refusal;
    // only the surviving Selection vector needs restoration for its native caller.
    Ok(bind_outputs(
        root,
        &mut expressions,
        &output,
        input,
        Some(selected),
        ctx,
        &mut false,
        // The standalone Projection retries these outputs and records the refusal.
        if retry_projection { FallbackLog::Deferred } else { FallbackLog::Final },
    )
    .map(|mut b| {
        b.signatures.splice(..0, signatures);
        (b, output)
    }))
}

/// Only the actual root projection can offer its local selection to a fragment.
/// Native selection construction still decides whether the filter goes to TiKV.
pub(super) struct ComposedRoot<'a> {
    projection: &'a PhysicalPlan,
    limit: Option<(&'a PhysicalPlan, NonZeroUsize)>,
    catalog: &'a SessionExtendedInfoSchema,
    push: bool,
    pull: bool,
    /// The native Selection retries the standalone adapter after a refusal.
    retry_selection: bool,
    /// The root Projection retries the standalone adapter after a refusal.
    retry_projection: bool,
}

pub(super) fn build_projection_child(
    projection: &PhysicalPlan,
    child: &PhysicalPlan,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
    push: bool,
    pull: bool,
    retry_projection: bool,
) -> Result<BuiltSelection, DriverError> {
    let rows = match child {
        PhysicalPlan::Limit(limit)
            if push
                && limit.offset == 0
                && limit.partition_by.is_empty()
                && limit.prefix_col.is_none()
                && limit.prefix_len == 0 =>
        {
            usize::try_from(limit.count)
                .ok()
                .and_then(NonZeroUsize::new)
        }
        _ => None,
    };
    let selection_plan = if rows.is_some() {
        only_child(child)?
    } else {
        child
    };
    let PhysicalPlan::Selection(selection) = selection_plan else {
        // Let the native Limit apply its own OFFSET and demand. Its Selection
        // still uses the shared filter if the retained child can bind.
        state.tiforth_selection_root = pull && matches!(child, PhysicalPlan::Limit(_));
        return build_with_state(child, catalog, ctx, state).map(BuiltSelection::Child);
    };
    let root = ComposedRoot {
        projection,
        limit: rows.map(|n| (child, n)),
        catalog,
        push,
        pull: pull && rows.is_none(),
        retry_selection: pull,
        retry_projection,
    };
    let result = build_selection(
        selection_plan,
        &selection.conditions,
        catalog,
        ctx,
        state,
        // A native LIMIT can keep its demand boundary while its Selection
        // independently uses the enabled pull adapter.
        pull,
        Some(root),
    )?;
    Ok(match (result, child) {
        (BuiltSelection::Child(selected), PhysicalPlan::Limit(limit)) => {
            // Keep the existing Selection and reader beneath the native LIMIT.
            let native = build_limit(child, limit, selected, ctx);
            BuiltSelection::Child(state.meter(child, native, ctx.statement_memory()))
        }
        (other, _) => other,
    })
}

impl ComposedRoot<'_> {
    pub(super) fn try_project(
        self,
        selection: &PhysicalPlan,
        mut reader: Box<dyn Executor>,
        filters: &mut [Expression],
        selected_schema: &Schema,
        ctx: &crate::StmtContext,
        state: &mut BuildState,
        moved_bytes: &mut bool,
        selection_root: &mut bool,
    ) -> Result<BuiltSelection, DriverError> {
        // A native Limit can narrow or reorder the schema inherited by Projection.
        // The BP Limit only truncates rows and preserves all input slots.
        if let Some(limit_schema) = self.limit.and_then(|(plan, _)| plan.base().base.schema()) {
            let same_slots = limit_schema
                .columns
                .iter()
                .map(|c| (c.unique_id, &c.ret_type))
                .eq(selected_schema
                    .columns
                    .iter()
                    .map(|c| (c.unique_id, &c.ret_type)));
            if !same_slots {
                return Ok(BuiltSelection::Child(reader));
            }
        }
        let Some((mut binding, output)) = bind_composed(
            self.projection,
            selection,
            reader.as_mut(),
            filters,
            selected_schema,
            ctx,
            moved_bytes,
            self.retry_selection,
            self.retry_projection,
        )?
        else {
            return Ok(BuiltSelection::Child(reader));
        };
        if binding.requirements.session_effect() != SessionEffect::Independent
            || binding.requirements.may_suspend()
        {
            // The single-operator Selection adapter can return its first
            // surviving run before the native page's required follow-up read.
            // Keep the host's SelectionExec here so its Next must complete
            // before the parent Projection can enter a session function.
            *selection_root = false;
            sql_proof_trace!("TiForth SQL Projection preserved native Selection {}", selection.id());
            return Ok(BuiltSelection::Child(reader));
        }
        let reader_plan = only_child(selection)?;
        let reader_id = reader_plan.id();
        let projection_id = self.projection.id();
        // At any executor concurrency: the run takes the native
        // ProjectionExec's workers as its tasks (#refine:#49 B2 PR3).
        let push = self.push && !ctx.is_prepared_execution() && binding.can_push();
        if let Some(first) = push.then(|| push_reader(selection, reader.as_mut())).flatten() {
            let unordered_full_scan = self.limit.is_none() && first.tiforth_full_handle_scan();
            // As many tasks as the native ProjectionExec here has workers,
            // releasing in input order as its workers do. The COMPUTE_DOP
            // experiment keeps its two unordered tasks over a full scan.
            let native_workers = super::native_projection_workers(
                self.projection,
                output.max_chunk_size(),
                ctx,
                state,
            );
            let native = super::tiforth_tasks::tiforth_tasks(
                super::tiforth_tasks::NativeWorkers::Projection(native_workers),
            );
            let (dop, ordered) = if unordered_full_scan
                && std::env::var("TIFORTH_EXPERIMENT_SQL_COMPUTE_DOP").as_deref() == Ok("2")
            {
                (2, false)
            } else {
                (native.tasks.get(), native.ordered)
            };
            // Interleaving two ranges changes the encounter order even with
            // one BP worker: only an experiment that explicitly selects its
            // range topology reads two ranges, at any executor concurrency.
            let split_range = matches!(
                std::env::var("TIFORTH_EXPERIMENT_SQL_SINGLE_RANGE").as_deref(),
                Ok("off")
            );
            let second = if unordered_full_scan && split_range {
                // Build the second unopened reader through the same native
                // plan, statement snapshot, catalog and per-reader metering.
                let mut other = build_with_state(reader_plan, self.catalog, ctx, state)?;
                let same_scan = other
                    .union_scan_reader()
                    .and_then(|r| r.downcast_ref())
                    .is_some_and(|r| first.same_tiforth_full_scan(r));
                same_scan.then_some(other)
            } else {
                None
            };
            let executor = tiforth_sql_push::executor(
                binding,
                reader,
                second,
                dop,
                ordered,
                native_workers,
                output,
                ctx,
                reader_id,
                projection_id,
                self.limit.map(|(plan, rows)| (plan.id(), rows)),
            );
            // The producer records stage RU during execution. Preserve just the
            // host's panic/killer boundary around the result handoff.
            return Ok(BuiltSelection::Projected(checked_executor(
                executor,
                ctx.statement_memory(),
            )));
        }
        if self.pull {
            let Some((tasks, native_workers)) =
                binding.pull_tasks(self.projection, reader.as_ref(), output.max_chunk_size(), ctx, state)
            else {
                return Ok(BuiltSelection::Child(reader));
            };
            binding.bounded_read = BOUNDED_READ.get().and_then(|proof| {
                let PhysicalPlan::TableReader(scan) = reader_plan else {
                    return None;
                };
                // Its warning batch takes the rows of one task in order.
                if proof.session != Arc::as_ptr(ctx.statement_memory().session_tracker()) as usize
                    || ctx.statement_class() != tidb_sessionctx::StatementClass::Select
                    || ctx.executor_concurrency() != 1
                    || tasks != 1
                    || scan.store_type != tidb_kv::store_type::StoreType::TiKv
                    || !matches!(scan.table_plan.as_deref(), Some(PhysicalPlan::TableScan(_)))
                {
                    return None;
                }
                let native = reader.union_scan_reader()?
                    .downcast_ref::<crate::table_reader::TableReaderExecutor>()?;
                let (table, snapshot) = native.tiforth_bounded_read_source()?;
                if table != proof.table {
                    return None;
                }
                // Only this root can take the caller's one-statement proof.
                BOUNDED_READ.take();
                Some((proof.rows, snapshot))
            });
            // An observable stage receives the result of one native Selection
            // Next, which may span reader chunks or fail before publishing.
            let (reader, child_id, link) =
                if let Some(boundary) = binding.take_selection_boundary(reader.as_ref()) {
                    // The native Selection is serial: one task.
                    let link = Arc::new(SelectionCharge::default());
                    let selected = boundary.executor_at(
                        reader,
                        meta(ctx, selection, selected_schema.clone()),
                        ctx.statement_memory(),
                        reader_id,
                        selection.id(),
                        1,
                        0,
                        Some(link.clone()),
                    );
                    (state.meter(selection, selected, ctx.statement_memory()), selection.id(), Some(link))
                } else {
                    (reader, reader_id, None)
                };
            let executor = binding.executor_at(
                reader,
                output,
                ctx.statement_memory(),
                child_id,
                projection_id,
                tasks,
                native_workers,
                link,
            );
            return Ok(BuiltSelection::Projected(state.meter(
                self.projection,
                executor,
                ctx.statement_memory(),
            )));
        }
        Ok(BuiltSelection::Child(reader))
    }
}

impl Binding {
    fn take_selection_boundary(&mut self, reader: &dyn Executor) -> Option<Self> {
        let BoundOperator::Projection { outputs, selection: Some(selected) } = &self.operator else {
            return None;
        };
        let selection_reports = selected.predicate.iter().any(BoundExpression::may_report);
        let projection_reports = outputs.iter().any(|(_, expression)| expression.may_report());
        if !selection_reports && !projection_reports {
            return None;
        }
        let schema = input_schema(&input_fields(reader)?);
        // A complete-read bound does not guarantee delivery of a Selection
        // page. Keep the native handoff, including its boundary read, before
        // Projection evaluates or buffers any diagnostics for that page.
        if selection_reports {
            self.bounded_read = None;
        }
        let BoundOperator::Projection { selection, .. } = &mut self.operator else {
            unreachable!()
        };
        let selected = selection.take().expect("the composed fragment has a Selection");
        Some(Self {
            bounded_read: None,
            requirements: FunctionRequirements::default(),
            operator: BoundOperator::Selection {
                predicate: selected.predicate,
                batched: selected.batched,
            },
            output_schema: Arc::new(schema),
            statement_policy: self.statement_policy.clone(),
            signatures: self.signatures.drain(..selected.signature_count).collect(),
            output_effect_order: OutputEffectOrder::RowMajor,
        })
    }

    fn warning_budget(&self) -> Option<ReadOnlyWarningBudget> {
        if self.requirements.may_suspend() || !self.requirements.services().is_empty() {
            return None;
        }
        if !self.statement_policy.1.statement_memory().allows_tiforth_warning_batches() {
            return None;
        }
        let (rows, snapshot) = self.bounded_read?;
        // DOUBLE casts stay on the ordered projection path.
        if self.signatures.contains(&ScalarFuncSig::CastRealAsInt) {
            return None;
        }
        let BoundOperator::Projection { outputs, selection: None } = &self.operator else {
            return None;
        };
        let (flags, stmt) = &self.statement_policy;
        let mut effects = outputs.iter().filter(|(_, expression)| expression.may_report());
        let (_, expression) = effects.next()?;
        // Direct warning callbacks can run in kernel order. Only enable them
        // when one output can report, so the host's row-major and output-major
        // policies agree about which diagnostics come first.
        if effects.next().is_some() {
            return None;
        }
        let per_row = expression.warning_bound_per_row(*flags)?;
        let slots = stmt.remaining_warning_slots();
        let bound = per_row.checked_mul(rows)?;
        if per_row == 0 || bound > slots {
            return None;
        }
        sql_proof_trace!(
            "TiForth SQL warning_batch snapshot={snapshot} input_bound={rows} per_row={per_row} warning_bound={bound} slots={slots}"
        );
        Some(ReadOnlyWarningBudget::Remaining { slots, max_rows: rows })
    }

    fn can_push(&self) -> bool {
        if !self.requirements.services().is_empty() || self.requirements.may_suspend() {
            return false;
        }
        matches!(&self.operator,
            BoundOperator::Projection { outputs, selection: Some(selected) }
                if !selected.predicate.iter().any(BoundExpression::may_report)
                    && outputs.iter().all(|(_, expr)| expr.references_column() && !expr.may_report()))
    }

    /// The pull route's tasks for this Projection binding: as many as the
    /// native ProjectionExec at `projection` has workers (`tiforth_tasks`).
    /// None refuses the route: the native ProjectionExec runs instead.
    /// Also returns the native workers, whose charge the route takes
    /// (`NativeCharge`).
    pub(super) fn pull_tasks(
        &self,
        projection: &PhysicalPlan,
        child: &dyn Executor,
        max_chunk_size: usize,
        ctx: &crate::StmtContext,
        state: &BuildState,
    ) -> Option<(usize, usize)> {
        let workers = super::native_projection_workers(projection, max_chunk_size, ctx, state);
        let native = super::tiforth_tasks::tiforth_tasks(
            super::tiforth_tasks::NativeWorkers::Projection(workers),
        );
        let tasks = native.tasks.get();
        // TiForth evaluates a projection that needs an ordered lane on its
        // first task only; any other task fails with
        // `SessionRequiresOrderedLane`. TiForth's own rule decides
        // (`Projection::requires_ordered_lane`, on the Projection the open
        // builds): with several native workers such a projection stays
        // native (#refine:#49 B2 PR3 ruling 1); with one it is routed as
        // before.
        if tasks > 1 && self.requires_ordered_lane(child, ctx) {
            sql_proof_trace!(
                "TiForth SQL Projection {} stays native: session services at {tasks} workers",
                projection.id()
            );
            return None;
        }
        Some((tasks, workers))
    }

    /// The Projection a run of this binding evaluates `outputs` with over
    /// `input`: in its output effect order, and with the execution host
    /// its session services read (`error`: where a service's error goes).
    fn projection(
        &self,
        outputs: &[(String, BoundExpression)],
        input: LogicalSchema<'_>,
        memory: HostMemory,
        error: Arc<Mutex<Option<tidb_terror::MysqlError>>>,
    ) -> Result<Projection<ArrowTypes>, ProjectionError> {
        let projection = Projection::build_bound(outputs, input, memory, 0)?
            .with_output_effect_order(self.output_effect_order);
        if self.requirements.services().is_empty() {
            return Ok(projection);
        }
        Ok(projection.with_execution_host(Arc::new(Mutex::new(
            tiforth_sql_functions::NativeFunctionContext {
                ctx: self.statement_policy.1.clone(),
                error,
            },
        ))))
    }

    /// Whether TiForth runs this binding's Projection on its first task
    /// only (`Projection::requires_ordered_lane`), asked of the Projection
    /// a run over `child` builds. One TiForth refuses to build is not
    /// refused here: its run's open reports that refusal, as at one task.
    fn requires_ordered_lane(&self, child: &dyn Executor, ctx: &crate::StmtContext) -> bool {
        let BoundOperator::Projection { outputs, .. } = &self.operator else {
            return false;
        };
        let Some(fields) = input_fields(child) else {
            return false;
        };
        let Ok(input) = LogicalSchema::new(&fields, [0; 32]) else {
            return false;
        };
        let Ok(memory) = tidb_tiforth_statement::bind_page(&ctx.statement_memory()) else {
            return false;
        };
        self.projection(outputs, input, memory, Default::default())
            .is_ok_and(|projection| projection.requires_ordered_lane())
    }

    /// The pull route at `tasks` BP tasks: 1 for a Selection, whose native
    /// executor is serial.
    pub(super) fn executor(
        self,
        reader: Box<dyn Executor>,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
        tasks: usize,
    ) -> Box<dyn Executor> {
        Box::new(self.fragment(reader, meta, statement, reader_id, operator_id, tasks))
    }

    /// As [`Self::executor`], a Projection standing for a native
    /// ProjectionExec of `native_workers` workers (`NativeCharge`); `link`:
    /// between a TiForth Selection and the TiForth Projection directly
    /// above it (`SelectionCharge`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn executor_at(
        self,
        reader: Box<dyn Executor>,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
        tasks: usize,
        native_workers: usize,
        link: Option<Arc<SelectionCharge>>,
    ) -> Box<dyn Executor> {
        let mut fragment = self.fragment(reader, meta, statement, reader_id, operator_id, tasks);
        fragment.native_workers = native_workers;
        fragment.link = link;
        Box::new(fragment)
    }

    fn fragment(
        self,
        reader: Box<dyn Executor>,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
        tasks: usize,
    ) -> SqlFragment {
        debug_assert!(
            tasks == 1 || matches!(self.operator, BoundOperator::Projection { .. }),
            "a Selection fragment runs one task"
        );
        let (label, ids) = match &self.operator {
            BoundOperator::Projection {
                selection: Some(s), ..
            } => (
                "FilterProjection",
                format!(
                    "reader={reader_id} selection={} projection={operator_id}",
                    s.id
                ),
            ),
            BoundOperator::Projection { .. } => (
                "Projection",
                format!("reader={reader_id} projection={operator_id}"),
            ),
            BoundOperator::Selection { .. } => (
                "Selection",
                format!("reader={reader_id} selection={operator_id}"),
            ),
        };
        let ids: Arc<str> = ids.into();
        SqlFragment {
            binding: self,
            reader: Arc::new(Mutex::new(FragmentRead {
                reader,
                statement: statement.clone(),
                label,
                ids: ids.clone(),
                input: None,
            })),
            meta,
            statement,
            label,
            ids,
            operator_id,
            sql_error: Default::default(),
            run: None,
            output_check: OutputCheck::default(),
            tasks: tasks.max(1),
            native_workers: NativeCharge::workers_of(tasks),
            link: None,
            #[cfg(test)]
            hooks: Default::default(),
        }
    }
}

/// How the native ProjectionExec a TiForth Projection route stands for
/// charges its own chunks (`projection.rs`). The route charges that as the
/// floor of its one charge (`ChargeFloor`): `max(floor, live)`, live being
/// what the route itself holds (the Projection's own child chunk, its
/// pages and their retained objects), so it never adds the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NativeCharge {
    /// The serial path (Go `isUnparallelExec`: no worker, or no output
    /// column): Open charges its child chunk (`child.new_chunk()`), which
    /// then holds the child's rows (each Next charges its growth). A route
    /// of one task takes it (#refine:#49 B2 PR4 ruling 2), also where the
    /// native ProjectionExec has one worker, whose parallel path charges
    /// its two chunks at the first Next instead.
    Serial,
    /// The parallel path at this many workers: Open charges nothing; the
    /// first Next (`parallel_next`'s `prepare`) charges one input chunk
    /// (its child's `new_first_chunk`) and one output chunk (its own
    /// `new_first_chunk`) per worker.
    Parallel(usize),
}

impl NativeCharge {
    /// The native workers of a route of `tasks` tasks built without them:
    /// several tasks stand for as many workers, one for the serial path.
    pub(super) fn workers_of(tasks: usize) -> usize {
        if tasks > 1 { tasks } else { 0 }
    }

    /// Go `isUnparallelExec` for `workers` (`native_projection_workers`),
    /// a route of one task taking the serial path.
    pub(super) fn of(workers: usize, meta: &ExecutorMeta) -> Self {
        if workers <= 1 || meta.ret_field_types().is_empty() {
            Self::Serial
        } else {
            Self::Parallel(workers)
        }
    }

    /// The floor at Open, and the floor the first Next sets. `child`: the
    /// executor below the route. `child_chunk`: on the serial path, the
    /// bytes of the native child chunk as opened, when the route does not
    /// hold that chunk itself; 0 when it does, its chunk being live bytes
    /// that change as the native one's do.
    pub(super) fn floors(self, child: &dyn Executor, child_chunk: i64, meta: &ExecutorMeta) -> (i64, Option<i64>) {
        match self {
            Self::Serial => (child_chunk, None),
            Self::Parallel(workers) => {
                let input = tidb_executor_internal_exec::new_first_chunk(child).memory_usage();
                let output = meta.new_first_chunk().memory_usage();
                let workers = i64::try_from(workers).expect("native projection workers fit i64");
                (0, Some(workers * (input + output)))
            }
        }
    }
}

/// A TiForth Selection below a TiForth Projection (built together, or the
/// Selection the builder built for the Projection's child): the
/// Projection, while it opens its child, lends its charge here, and the
/// Selection charges its pages to it, as live input of the Projection. The
/// native SelectionExec fills the native ProjectionExec's input chunks in
/// place, which the Projection's charge stands for; its own child chunk
/// the Selection still charges as the native one.
#[derive(Default)]
pub(super) struct SelectionCharge(Mutex<Option<Arc<ChargeFloor>>>);

impl SelectionCharge {
    fn lend(&self, floor: Option<Arc<ChargeFloor>>) {
        *self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = floor;
    }

    fn borrowed(&self) -> Option<Arc<ChargeFloor>> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }
}

/// Where the fragment's native child chunk is charged.
enum ChunkCharge {
    /// A native Selection's child chunk, as `SelectionExec` charges it.
    Tracker(Arc<tidb_memory::Tracker>),
    /// The Projection's own child chunk: live bytes of its charge, `bytes`
    /// of them so far.
    Floor { floor: Arc<ChargeFloor>, bytes: i64 },
}

impl ChunkCharge {
    fn consume(&mut self, delta: i64) {
        match self {
            Self::Tracker(tracker) => tracker.consume(delta),
            Self::Floor { floor, bytes } => {
                // Counted before the charge, whose quota action may unwind.
                *bytes += delta;
                floor.consume_live(delta);
            }
        }
    }
}

impl Drop for ChunkCharge {
    fn drop(&mut self) {
        match self {
            Self::Tracker(tracker) => tracker.replace_bytes_used(0),
            Self::Floor { floor, bytes } => floor.consume_live(-std::mem::take(bytes)),
        }
    }
}

fn diagnostic(statement: &crate::StatementMemory, error: impl std::fmt::Display) -> ExecError {
    match statement.check() {
        Err(stop) => ExecError::Mysql(stop.to_mysql_error()),
        Ok(()) => ExecError::internal(format!("TiForth SQL fragment: {error}")),
    }
}

// Transitional native Chunk -> Arrow terminal. Every data/validity buffer is
// admitted by this statement; the pipe receives immutable owned Arrow arrays.
fn admitted<T: ArrowNativeType>(
    count: usize,
    memory: &HostMemory,
    site: u16,
) -> Result<AdmittedScalars<T>, ArrowError> {
    ScalarLayout::<T>::try_new(count, 0)
        .and_then(|layout| layout.try_allocate(memory, SiteId { version: 1, site }))
        .map_err(|error| ArrowError::MemoryError(format!("{error:?}")))
}

struct RowWarning {
    row: usize,
    ordinal: usize,
    condition: WarningCondition,
}

type WarningCondition = AdmittedConditionPayload<tidb_terror::MysqlError, RetainedBytes>;

fn retain_warning_condition(
    statement: &crate::StatementMemory,
    error: tidb_terror::MysqlError,
) -> Result<WarningCondition, MemoryError> {
    let retained = tidb_tiforth_statement::retain_bytes(
        statement,
        error.message.capacity(),
        WARNING_MEMORY_SITE,
    )?;
    Ok(WarningCondition::new(error, retained))
}

const WARNING_MEMORY_SITE: SiteId = SiteId {
    version: 1,
    site: 0x4913,
};

#[derive(Default)]
struct PendingWarnings {
    // Drop the native entries and their backing before refunding the queue.
    entries: Vec<RowWarning>,
    _entries_memory: Option<RetainedBytes>,
}

impl PendingWarnings {
    fn reserve_entry(&mut self, statement: &crate::StatementMemory) -> Result<(), MemoryError> {
        let len = self.entries.len();
        if len < self.entries.capacity() {
            return Ok(());
        }
        let additional = len.max(4);
        let capacity = len
            .checked_add(additional)
            .ok_or(MemoryError::InvalidLayout)?;
        let bytes = std::alloc::Layout::array::<RowWarning>(capacity)
            .map_err(|_| MemoryError::InvalidLayout)?
            .size();
        // Growth can temporarily hold both allocations. Keep the old charge
        // until Vec has grown, and refund only the new charge if growth fails.
        let memory = tidb_tiforth_statement::retain_bytes(statement, bytes, WARNING_MEMORY_SITE)?;
        self.entries
            .try_reserve_exact(additional)
            .map_err(|_| MemoryError::AllocationFailure)?;
        self._entries_memory = Some(memory);
        Ok(())
    }
}

struct WarningBatch {
    statement: crate::StatementMemory,
    ctx: crate::StmtContext,
    // Bounded reads use one BP task and one statement context for all rows.
    execution: StatementTaskOrigin,
    warnings: Mutex<PendingWarnings>,
}

impl WarningBatch {
    fn warning(
        &self,
        row: usize,
        level: ConditionLevel,
        condition: ReportedCondition<'_>,
    ) -> Result<(), KernelError> {
        if level != ConditionLevel::Warning {
            return Err(KernelError::DiagnosticSink);
        }
        let warning = mysql_condition(condition).ok_or(KernelError::TypeMismatch)?;
        let condition =
            retain_warning_condition(&self.statement, warning).map_err(KernelError::Memory)?;
        let mut warnings = self.warnings.lock().unwrap();
        let ordinal = warnings.entries.len();
        warnings
            .reserve_entry(&self.statement)
            .map_err(KernelError::Memory)?;
        warnings.entries.push(RowWarning {
            row, ordinal, condition,
        });
        Ok(())
    }

    fn publish(&self) {
        let mut warnings = std::mem::take(&mut *self.warnings.lock().unwrap());
        // Length-preserving Projection consumes a completed native page.
        // Report order within each reached row follows callback order.
        warnings.entries.sort_unstable_by_key(|warning| (warning.row, warning.ordinal));
        debug_assert_eq!(self.execution.statement_id, self.ctx.context_id());
        debug_assert_eq!(self.execution.task_id, 0);
        for warning in warnings.entries.drain(..) {
            warning.condition.deliver(|error| {
                self.ctx.append_mysql_error(tidb_context::WarningLevel::Warning, error);
            });
        }
    }
}

// The caller relaxes a NOT NULL field that holds a physical NULL, so every
// NULL keeps its validity bit. See input_selection_page.
fn validity(
    chunk: &Chunk,
    slot: usize,
    nullable: bool,
    memory: &HostMemory,
) -> Result<Option<NullBuffer>, ArrowError> {
    let rows = chunk.num_rows();
    let column = chunk.column(slot);
    if !nullable && chunk.sel().is_none() && column.null_count() == 0 {
        return Ok(None);
    }
    let mut bits = if nullable {
        Some(
            BitmapLayout::try_new(chunk.num_rows(), 0)
                .and_then(|l| {
                    l.try_allocate(
                        memory,
                        SiteId {
                            version: 1,
                            site: 0x4905,
                        },
                    )
                })
                .map_err(|e| ArrowError::MemoryError(format!("{e:?}")))?,
        )
    } else {
        None
    };
    for row in 0..rows {
        let physical = chunk.sel().map_or(row, |sel| sel[row]);
        // The host crate is edition 2021, which has no let chains.
        if let Some(b) = &mut bits {
            if !column.is_null(physical) {
                b.as_mut_bytes()[row / 8] |= 1 << (row % 8);
            }
        }
    }
    Ok(bits.map(|b| b.freeze().into()))
}

fn byte_column(
    chunk: &Chunk,
    slot: usize,
    packed_enum_set: bool,
    valid: Option<NullBuffer>,
    memory: &HostMemory,
) -> Result<ArrayRef, ArrowError> {
    let rows = chunk.num_rows();
    let mut offsets = admitted::<i32>(
        rows.checked_add(1).ok_or(ArrowError::ArithmeticOverflow(
            "native Arrow input exceeds layout".into(),
        ))?,
        memory,
        0x4906,
    )?;
    let mut end = 0i32;
    for (i, dst) in offsets
        .as_mut_bytes()
        .chunks_exact_mut(4)
        .skip(1)
        .enumerate()
    {
        let row = chunk.get_row(i);
        if !row.is_null(slot) {
            let size = i32::try_from(row.get_raw_len(slot)).map_err(|_| {
                ArrowError::ArithmeticOverflow("native Arrow input exceeds layout".into())
            })?;
            end = end.checked_add(size).ok_or(ArrowError::ArithmeticOverflow(
                "native Arrow input exceeds layout".into(),
            ))?;
        }
        dst.copy_from_slice(&end.to_ne_bytes());
    }
    let mut bytes = admitted::<u8>(end as usize, memory, 0x4907)?;
    let mut dest = bytes.as_mut_bytes();
    for i in 0..rows {
        let row = chunk.get_row(i);
        if !row.is_null(slot) {
            let value = row.get_bytes(slot);
            let (head, tail) = dest.split_at_mut(value.len());
            head.copy_from_slice(&value);
            // Name/value numbers are native-endian in Chunk and little-endian
            // in the Arrow extension. Keep the original label bytes.
            if cfg!(target_endian = "big") && packed_enum_set && !head.is_empty() {
                head.get_mut(..8)
                    .ok_or_else(|| ArrowError::SchemaError("invalid ENUM/SET Chunk cell".into()))?
                    .reverse();
            }
            dest = tail;
        }
    }
    Ok(Arc::new(BinaryArray::try_new(
        OffsetBuffer::new(offsets.freeze()),
        bytes.freeze().into_inner(),
        valid,
    )?))
}

// Convert the legacy reader's physical values only. Preserve original bytes;
// packed DATETIME carries no UTC conversion. Every Arrow data buffer, including
// offsets and both DATETIME children, uses the same statement allocator.
pub(super) fn input_page(
    chunk: &Chunk, schema: &SchemaRef, native: &[FieldType], memory: &HostMemory,
) -> Result<Arc<RecordBatch>, ArrowError> {
    input_selection_page(chunk, schema, native, memory)
}

fn checked_average_subtotal_count(count: u64) -> Result<i64, ArrowError> {
    i64::try_from(count).map_err(|_| {
        ArrowError::ArithmeticOverflow("native AVG subtotal count exceeds signed BIGINT".into())
    })
}

#[cfg(test)]
#[test]
fn unsigned_average_subtotal_count_is_narrowed_without_wrapping() {
    assert_eq!(checked_average_subtotal_count(0).unwrap(), 0);
    assert_eq!(checked_average_subtotal_count(i64::MAX as u64).unwrap(), i64::MAX);
    assert!(matches!(
        checked_average_subtotal_count(i64::MAX as u64 + 1),
        Err(ArrowError::ArithmeticOverflow(_))
    ));
}

fn vector_payload(cell: &[u8]) -> Result<&[u8], ArrowError> {
    let invalid = || ArrowError::ComputeError("invalid VectorFloat32 Chunk cell".into());
    let (count, values) = cell.split_first_chunk::<4>().ok_or_else(invalid)?;
    let count = u32::from_le_bytes(*count) as usize;
    if count > usize::from(tiforth_types::MAX_VECTOR_FLOAT32_DIMENSION) {
        return Err(invalid());
    }
    values.get(..count * 4).ok_or_else(invalid)
}

fn vector_column(
    chunk: &Chunk,
    slot: usize,
    item: &Arc<Field>,
    valid: Option<NullBuffer>,
    memory: &HostMemory,
) -> Result<ArrayRef, ArrowError> {
    let rows = chunk.num_rows();
    let column = chunk.column(slot);
    let cells = column.raw_cells();
    let payload = |index| {
        let physical = chunk.sel().map_or(index, |sel| sel[index]);
        if cells.is_null(physical) { Ok(&[][..]) } else { vector_payload(cells.get(physical)) }
    };
    let mut offsets = admitted::<i32>(rows + 1, memory, 0x490b)?;
    let mut count = 0i32;
    for (index, target) in offsets.as_mut_bytes().chunks_exact_mut(4).enumerate() {
        if index > 0 {
            let lanes = (payload(index - 1)?.len() / 4) as i32;
            count = count.checked_add(lanes).ok_or_else(|| {
                ArrowError::ArithmeticOverflow("VectorFloat32 Arrow offsets overflow".into())
            })?;
        }
        target.copy_from_slice(&count.to_ne_bytes());
    }
    let mut values = admitted::<f32>(count as usize, memory, 0x4904)?;
    let mut output = values.as_mut_bytes().chunks_exact_mut(4);
    for row in 0..rows {
        for lane in payload(row)?.chunks_exact(4) {
            let value = f32::from_le_bytes(lane.try_into().expect("f32 width"));
            output.next().expect("sized vector output").copy_from_slice(&value.to_ne_bytes());
        }
    }
    ListArray::try_new(
        item.clone(),
        OffsetBuffer::new(offsets.freeze()),
        Arc::new(Float32Array::new(values.freeze(), None)),
        valid,
    ).map(|array| Arc::new(array) as ArrayRef)
}

fn input_selection_page(
    chunk: &Chunk,
    schema: &SchemaRef,
    native: &[FieldType],
    memory: &HostMemory,
) -> Result<Arc<RecordBatch>, ArrowError> {
    let rows = chunk.num_rows();
    if chunk.num_cols() != schema.fields().len() || native.len() != chunk.num_cols() {
        return Err(ArrowError::SchemaError(
            "native input schema mismatch".into(),
        ));
    }
    let source_has_null = |slot| {
        let column = chunk.column(slot);
        column.null_count() != 0 && chunk.sel().is_none_or(|sel| sel.iter().any(|&i| column.is_null(i)))
    };
    // Storage can hold a NULL under a NOT NULL declaration. Relax only those
    // fields of this page instead of failing the conversion. TiForth binds
    // the page's physical validity, and the host applies the declaration to
    // the rows it receives (docs/requirements.md#declared-not-null-at-host-receipt).
    let observed;
    let schema = if schema.fields().iter().enumerate()
        .any(|(i, f)| !f.is_nullable() && source_has_null(i))
    {
        observed = Arc::new(ArrowSchema::new(schema.fields().iter().enumerate().map(|(i, field)| {
            if !field.is_nullable() && source_has_null(i) {
                Arc::new(field.as_ref().clone().with_nullable(true))
            } else {
                field.clone()
            }
        }).collect::<Vec<_>>()));
        &observed
    } else {
        schema
    };
    let mut columns = Vec::with_capacity(native.len());
    for (slot, (field, ty)) in schema.fields().iter().zip(native).enumerate() {
        let valid = validity(chunk, slot, field.is_nullable(), memory)?;
        macro_rules! primitive {
            ($t:ty,$array:ty) => {{
                let mut values = admitted::<$t>(rows, memory, 0x4904)?;
                // All admitted numeric Chunk columns use native-endian fixed cells.
                // Borrow the backing storage once, including for a frozen reader page.
                let column = chunk.column(slot);
                let cells = column.raw_cells();
                for (i, dst) in values
                    .as_mut_bytes()
                    .chunks_exact_mut(size_of::<$t>())
                    .enumerate()
                {
                    let physical = chunk.sel().map_or(i, |sel| sel[i]);
                    if !cells.is_null(physical) {
                        let cell = cells.get(physical);
                        if cell.len() != dst.len() {
                            return Err(ArrowError::SchemaError(
                                "unexpected fixed Chunk cell width".into(),
                            ));
                        }
                        dst.copy_from_slice(cell);
                    }
                }
                Arc::new(<$array>::new(values.freeze(), valid))
            }};
        }
        let column: ArrayRef = match field.data_type() {
            // Only a bound aggregate subtotal requests an Int64 Arrow
            // carrier for a native unsigned LongLong declaration.
            DataType::Int64 if ty.code() == FieldTypeCode::LongLong && ty.is_unsigned() => {
                let mut values = admitted::<i64>(rows, memory, 0x4904)?;
                for (row, dst) in values.as_mut_bytes().chunks_exact_mut(8).enumerate() {
                    let row = chunk.get_row(row);
                    if !row.is_null(slot) {
                        let count = checked_average_subtotal_count(row.get_uint64(slot))?;
                        dst.copy_from_slice(&count.to_ne_bytes());
                    }
                }
                Arc::new(Int64Array::new(values.freeze(), valid))
            }
            DataType::Int64 => primitive!(i64, Int64Array),
            DataType::UInt64 => primitive!(u64, UInt64Array),
            DataType::Float32 => primitive!(f32, Float32Array),
            DataType::Float64 => primitive!(f64, Float64Array),
            DataType::Duration(TimeUnit::Nanosecond) => primitive!(i64, DurationNanosecondArray),
            data_type @ (DataType::Decimal128(_, _) | DataType::Decimal256(_, _)) => {
                tiforth_window_values::read_decimal(chunk, slot, data_type, valid, memory)?
            }
            DataType::Binary => byte_column(
                chunk,
                slot,
                matches!(ty.code(), FieldTypeCode::Enum | FieldTypeCode::Set),
                valid,
                memory,
            )?,
            DataType::List(item) => vector_column(chunk, slot, item, valid, memory)?,
            DataType::Struct(fields) => {
                let fsp = u8::try_from(ty.decimal().max(0)).map_err(|_| {
                    ArrowError::ArithmeticOverflow("native Arrow input exceeds layout".into())
                })?;
                let mut packed = admitted::<u64>(rows, memory, 0x4908)?;
                let mut status = admitted::<u8>(rows, memory, 0x4909)?;
                for (i, dst) in packed.as_mut_bytes().chunks_exact_mut(8).enumerate() {
                    let row = chunk.get_row(i);
                    if !row.is_null(slot) {
                        let n = row
                            .get_time(slot)
                            .to_packed_uint()
                            .map_err(|e| ArrowError::ComputeError(format!("{e:?}")))?;
                        let dt = DateTimeValue::from_packed(n, fsp)
                            .map_err(|e| ArrowError::ComputeError(format!("{e:?}")))?;
                        dst.copy_from_slice(&n.to_ne_bytes());
                        status.as_mut_bytes()[i] = dt.status_code();
                    }
                }
                let children: Vec<ArrayRef> = vec![
                    Arc::new(UInt64Array::new(packed.freeze(), None)),
                    Arc::new(UInt8Array::new(status.freeze(), None)),
                ];
                Arc::new(StructArray::try_new(fields.clone(), children, valid)?)
            }
            other => {
                return Err(ArrowError::SchemaError(format!(
                    "unsupported native input {other}"
                )));
            }
        };
        if matches!(ty.code(), FieldTypeCode::Enum | FieldTypeCode::Set) {
            sql_proof_trace!(
                "TiForth experimental SQL Projection Arrow input slot={} native={:?} array={:?} packed={:?} rows={} nulls={}",
                slot,
                ty.code(),
                column.data_type(),
                tiforth_types::TiDbEnumSet::is_arrow_field(field),
                column.len(),
                column.null_count(),
            );
        }
        columns.push(column);
    }
    RecordBatch::try_new_with_options(
        schema.clone(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(rows)),
    ).map(Arc::new)
}

fn append_ints(req: &mut Chunk, slot: usize, values: impl IntoIterator<Item = Option<i64>>) {
    for value in values {
        match value {
            Some(v) => req.append_int64(slot, v),
            None => req.append_null(slot),
        }
    }
}

/// Whether a statement's declared output schema has been checked against its
/// native field types. Both are fixed for the statement, so its first page
/// checks them and later pages do not.
#[derive(Default)]
pub(super) struct OutputCheck(std::sync::atomic::AtomicBool);

pub(super) fn write_page(
    page: &RecordBatch, rows: std::ops::Range<usize>, schema: &SchemaRef,
    native: &[FieldType], req: &mut Chunk, checked: &OutputCheck,
) -> Result<(), ExecError> {
    write_selection_page(page, rows, schema, native, req, checked)
}

struct RetainedSqlPage {
    // Drop the owned page before refunding its object capacity.
    batch: Arc<RecordBatch>,
    // None for a delivery whose route does not charge its Arrow objects.
    metadata: Option<tidb_tiforth_statement::RetainedBytes>,
}

type RetainedBytes = tidb_tiforth_statement::RetainedBytes;

const PROJECTION_INPUT_OBJECTS: SiteId = SiteId { version: 1, site: 0x4910 };
const PROJECTION_OUTPUT_OBJECTS: SiteId = SiteId { version: 1, site: 0x4911 };
const DELIVERY_OBJECTS: SiteId = SiteId { version: 1, site: 0x4912 };

#[derive(Default)]
struct ProjectionOutputMemory {
    // BP passes the Arrow batch between stages. A weak reference lets the
    // terminal pick up its charge without keeping a discarded page alive.
    pending: Mutex<HashMap<usize, (Weak<RecordBatch>, RetainedBytes)>>,
    // A Projection run's charge (`ProjectionCharge`): the retained bytes of
    // its pages count toward it.
    floor: Option<Arc<ChargeFloor>>,
}

impl ProjectionOutputMemory {
    fn with_floor(floor: Option<Arc<ChargeFloor>>) -> Self {
        Self {
            pending: Mutex::default(),
            floor,
        }
    }

    fn retain(
        &self,
        statement: &crate::StatementMemory,
        bytes: usize,
        site: SiteId,
    ) -> Result<RetainedBytes, MemoryError> {
        tidb_tiforth_statement::retain_bytes_on(statement, bytes, site, self.floor.as_ref())
    }

    fn prune(&self) {
        self.pending
            .lock()
            .unwrap()
            .retain(|_, (batch, _)| batch.strong_count() != 0);
    }

    fn remember(&self, batch: &Arc<RecordBatch>, metadata: RetainedBytes) {
        let key = Arc::as_ptr(batch) as usize;
        let previous = self.pending.lock().unwrap().insert(key, (Arc::downgrade(batch), metadata));
        assert!(previous.is_none());
    }

    fn take(&self, batch: &Arc<RecordBatch>) -> Option<RetainedBytes> {
        self.prune();
        self.pending
            .lock()
            .unwrap()
            .remove(&(Arc::as_ptr(batch) as usize))
            .map(|(_, metadata)| metadata)
    }
}

fn metadata_bytes(batch: &RecordBatch) -> (usize, HashMap<*const (), usize>) {
    // HostMemory already charges the backing buffers. Repeated columns may
    // reference the same Array object.
    let columns = batch
        .columns()
        .iter()
        .map(|array| (Arc::as_ptr(array) as *const (), std::mem::size_of_val(array.as_ref())))
        .collect::<HashMap<_, _>>();
    let bytes = std::mem::size_of_val(batch)
        + std::mem::size_of_val(batch.columns())
        + columns.values().sum::<usize>();
    (bytes, columns)
}

impl RetainedSqlPage {
    fn new(
        batch: Arc<RecordBatch>,
        statement: &crate::StatementMemory,
        allocated: &ProjectionOutputMemory,
    ) -> Result<Self, ExecError> {
        let metadata = match allocated.take(&batch) {
            Some(metadata) => metadata,
            None => allocated
                .retain(statement, metadata_bytes(&batch).0, DELIVERY_OBJECTS)
                .map_err(|error| diagnostic(statement, error))?,
        };
        Ok(Self {
            batch,
            metadata: Some(metadata),
        })
    }

    fn uncharged(batch: Arc<RecordBatch>) -> Self {
        Self {
            batch,
            metadata: None,
        }
    }
}

struct SqlProjectionPipe {
    projection: Projection<ArrowTypes>,
    statement: crate::StatementMemory,
    outputs: Arc<ProjectionOutputMemory>,
    warning_batch: Option<Arc<WarningBatch>>,
    // Per BP task: the input its Projection returned Blocked on.
    pending_input: Vec<Mutex<Option<RetainedSqlPage>>>,
    session_id: Option<u64>,
}

impl PipeOperator<ArrowTypes> for SqlProjectionPipe {
    fn name(&self) -> &str {
        self.projection.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<ArrowTypes>,
        thread: ThreadId,
        input: Option<Arc<RecordBatch>>,
    ) -> Result<OpOutput<Arc<RecordBatch>>, ArrowError> {
        self.outputs.prune();
        let pending_input = self
            .pending_input
            .get(thread)
            .ok_or_else(|| ArrowError::ComputeError(format!("no projection task {thread}")))?;
        let retain = |bytes, site| {
            self.outputs
                .retain(&self.statement, bytes, site)
                .map_err(|error| ArrowError::MemoryError(error.to_string()))
        };
        let (mut input, first_call, (input_bytes, input_columns)) = match input {
            Some(batch) => {
                if pending_input.lock().unwrap().is_some() {
                    return Err(ProjectionError::PendingBatch.into());
                }
                let objects = metadata_bytes(&batch);
                let metadata = retain(objects.0, PROJECTION_INPUT_OBJECTS)?;
                (
                    RetainedSqlPage {
                        batch,
                        metadata: Some(metadata),
                    },
                    true,
                    objects,
                )
            }
            None => {
                let input = pending_input.lock().unwrap().take()
                    .ok_or(ProjectionError::MissingInput)?;
                let objects = metadata_bytes(&input.batch);
                (input, false, objects)
            }
        };
        let progress = if let Some(warnings) = &self.warning_batch {
            // Bounded native Projection reports against the page already
            // delivered by Selection, before handing its result to the caller.
            let projected = self.projection.project(&input.batch);
            warnings.publish();
            OpOutput::PipeEven(Arc::new(projected?))
        } else {
            self.projection.pipe(ctx, thread, first_call.then(|| input.batch.clone()))?
        };
        let output = match progress {
            OpOutput::PipeEven(output) => output,
            OpOutput::Blocked(resumer) => {
                sql_proof_trace!(
                    "TiForth SQL Projection external blocked first_call={} input_rows={} session={:?}",
                    first_call,
                    input.batch.num_rows(),
                    self.session_id,
                );
                let previous = pending_input.lock().unwrap().replace(input);
                debug_assert!(previous.is_none());
                return Ok(OpOutput::Blocked(resumer));
            }
            _ => unreachable!("projection emits one batch for each input"),
        };
        let (output_bytes, output_columns) = metadata_bytes(&output);
        let transferred = output_columns
            .iter()
            .filter(|(column, _)| input_columns.contains_key(column))
            .map(|(_, bytes)| *bytes)
            .sum();
        sql_proof_trace!(
            "TiForth SQL Projection live objects input_bytes={input_bytes} output_bytes={output_bytes} shared_bytes={transferred} statement_before={}",
            self.statement.bytes_consumed(),
        );
        let mut metadata = retain(output_bytes - transferred, PROJECTION_OUTPUT_OBJECTS)?;
        input
            .metadata
            .as_mut()
            .expect("a projection input charges its objects")
            .transfer_to(&mut metadata, transferred);
        self.outputs.remember(&output, metadata);
        if self.warning_batch.is_some() {
            sql_proof_trace!(
                "TiForth SQL warning_batch_projection input_rows={} output_rows={} live={} peak={}",
                input.batch.num_rows(),
                output.num_rows(),
                self.statement.stmt_tracker().bytes_consumed(),
                self.statement.stmt_tracker().max_consumed(),
            );
        }
        Ok(OpOutput::PipeEven(output))
    }
}

/// A pipe of a run of several tasks (the pull or the push route) whose
/// failure fails the run in the order of the inputs (`host_run::InputOrderedFailure`): the native
/// ProjectionExec takes its workers' outputs in input order, so it returns
/// the error of the earliest input that failed, whichever failed first. The
/// error is the one its own task reported (`host_run::with_task_errors`):
/// the tasks report at once.
struct InputOrderedPipe {
    inner: SharedPipeOp<ArrowTypes>,
    failure: host_run::InputOrderedFailure,
    statement: crate::StatementMemory,
    // The route's slot for a reported error no task kept (the push route,
    // whose calls report no condition, has none).
    sql_error: Option<Arc<Mutex<Option<tidb_terror::MysqlError>>>>,
    // What the route makes of a pipe's own error.
    error: fn(&crate::StatementMemory, ArrowError) -> ExecError,
    // Per BP task: its failure, waiting for its input's turn.
    failing: Vec<Mutex<Option<SpillFuture<()>>>>,
}

impl InputOrderedPipe {
    /// `pipes`, each failing its run of `tasks` tasks in input order.
    ///
    /// A pipe's drain and implicit source are forwarded. Their outputs come
    /// from a task holding no input number, and the ordered release places
    /// them in its unsequenced tail, after every ordered input ended
    /// (#refine:#49 B2 PR4, `OrderState`). BP calls `drain` on a lane only
    /// once its source returned its end (`PipelineExec`), and a task asks
    /// for that end only after its sink accepted every output of its last
    /// input, which finishes that input's number (`Outlet::order_next`): the
    /// draining task holds no number. A drain's failure, like its outputs,
    /// waits for the inputs' end (`Outlet::fail_in_order`). An implicit
    /// source is a later stage's: every input has ended by then. It is the
    /// inner pipe's own and fails as it does.
    fn wrap(
        pipes: Vec<SharedPipeOp<ArrowTypes>>,
        tasks: usize,
        failure: &host_run::InputOrderedFailure,
        statement: &crate::StatementMemory,
        sql_error: Option<&Arc<Mutex<Option<tidb_terror::MysqlError>>>>,
        error: fn(&crate::StatementMemory, ArrowError) -> ExecError,
    ) -> Result<Vec<SharedPipeOp<ArrowTypes>>, ExecError> {
        Ok(pipes
            .into_iter()
            .map(|inner| -> SharedPipeOp<ArrowTypes> {
                Arc::new(Self {
                    inner,
                    failure: failure.clone(),
                    statement: statement.clone(),
                    sql_error: sql_error.cloned(),
                    error,
                    failing: (0..tasks).map(|_| Mutex::default()).collect(),
                })
            })
            .collect())
    }
}

impl PipeOperator<ArrowTypes> for InputOrderedPipe {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<ArrowTypes>,
        thread: ThreadId,
        input: Option<Arc<RecordBatch>>,
    ) -> Result<OpOutput<Arc<RecordBatch>>, ArrowError> {
        self.ordered(ctx, thread, |ctx| self.inner.pipe(ctx, thread, input))
    }

    fn has_drain(&self) -> bool {
        self.inner.has_drain()
    }

    /// The task holds no input number here: its outputs and its failure go
    /// after every ordered input (`InputOrderedPipe::wrap`).
    fn drain(
        &self,
        ctx: &TaskContext<ArrowTypes>,
        thread: ThreadId,
    ) -> Result<OpOutput<Arc<RecordBatch>>, ArrowError> {
        self.ordered(ctx, thread, |ctx| self.inner.drain(ctx, thread))
    }

    fn implicit_source(&self) -> Option<broken_pipeline::SharedSourceOp<ArrowTypes>> {
        self.inner.implicit_source()
    }
}

impl InputOrderedPipe {
    /// Runs one call of the inner pipe on task `thread`; a failure fails
    /// the run in input order, and the task waits until it does.
    fn ordered(
        &self,
        ctx: &TaskContext<ArrowTypes>,
        thread: ThreadId,
        call: impl FnOnce(&TaskContext<ArrowTypes>) -> Result<OpOutput<Arc<RecordBatch>>, ArrowError>,
    ) -> Result<OpOutput<Arc<RecordBatch>>, ArrowError> {
        let mut failing = self
            .failing
            .get(thread)
            .ok_or_else(|| ArrowError::ComputeError(format!("no task {thread}")))?
            .lock()
            .unwrap();
        if failing.is_none() {
            let (piped, reported) = host_run::with_task_errors(|| call(ctx));
            let error = match piped {
                Ok(output) => {
                    if let (Some(error), Some(slot)) = (reported, &self.sql_error) {
                        *slot.lock().unwrap() = Some(error);
                    }
                    return Ok(output);
                }
                Err(error) => error,
            };
            let error = reported
                .or_else(|| self.sql_error.as_ref().and_then(|slot| slot.lock().unwrap().take()))
                .map(ExecError::Mysql)
                .unwrap_or_else(|| (self.error)(&self.statement, error));
            *failing = Some(self.failure.fail(thread, error));
        }
        let future = failing.as_mut().expect("a failed task");
        match poll_spill(ctx, future)? {
            SpillPoll::Blocked(resume) => Ok(OpOutput::Blocked(resume)),
            SpillPoll::Ready(failed) => {
                *failing = None;
                Err(failed.err().unwrap_or_else(|| {
                    ArrowError::ComputeError("TiDB SQL input failed".into())
                }))
            }
        }
    }
}

fn write_selection_page(
    page: &RecordBatch,
    rows: std::ops::Range<usize>,
    schema: &SchemaRef,
    native: &[FieldType],
    req: &mut Chunk,
    checked: &OutputCheck,
) -> Result<(), ExecError> {
    // The rows this host receives must honour every declared NOT NULL field.
    // A NULL outside `rows`, such as one a Selection filtered out, is allowed
    // (docs/requirements.md#declared-not-null-at-host-receipt).
    let page = tiforth_types::slice_as_declared(schema, page, rows)
        .map_err(|code| ExecError::internal(format!("TiForth SQL fragment output: {code:?}")))?;
    let page = &page;
    let rows = 0..page.num_rows();
    if page.num_columns() != req.num_cols() {
        return Err(ExecError::internal(
            "TiForth SQL fragment output schema mismatch",
        ));
    }
    if !checked.0.load(std::sync::atomic::Ordering::Relaxed) {
        // Chunk stores BinaryJSON as the same type-code byte and payload, so
        // a binary field is JSON exactly when its native type is. The page
        // carries the declared fields (`slice_as_declared`).
        for (slot, field) in schema.fields().iter().enumerate() {
            if *field.data_type() == DataType::Binary
                && (native[slot].code() == FieldTypeCode::Json)
                    != tiforth_sql_push::window::is_json_field(field)
            {
                return Err(ExecError::internal("TiForth SQL JSON encoding mismatch"));
            }
        }
        checked.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    for (slot, column) in page.columns().iter().enumerate() {
        if let Some(ints) = column.as_any().downcast_ref::<Int64Array>() {
            append_ints(req, slot, ints.iter().skip(rows.start).take(rows.len()));
        } else if let Some(bools) = column.as_any().downcast_ref::<BooleanArray>() {
            append_ints(req, slot, bools.iter().skip(rows.start).take(rows.len()).map(|v| v.map(i64::from)));
        } else if let Some(values) = column.as_any().downcast_ref::<BinaryArray>() {
            // Preserve the SQL NULL bitmap and copy valid codec bytes as cells.
            let code = native[slot].code();
            for v in values.iter().skip(rows.start).take(rows.len()) {
                match v {
                    Some(v) if cfg!(target_endian = "big")
                        && matches!(code, FieldTypeCode::Enum | FieldTypeCode::Set) =>
                    {
                        let (number, label) = tiforth_types::TiDbEnumSet::value_and_label(v)
                            .map_err(|e| ExecError::internal(e.to_string()))?;
                        if code == FieldTypeCode::Enum {
                            req.append_enum(slot, &tidb_datatype::MysqlEnum::new(label, number));
                        } else {
                            req.append_set(slot, &tidb_datatype::MysqlSet::new(label, number));
                        }
                    }
                    Some(v) => req.append_bytes(slot, v),
                    None => req.append_null(slot),
                }
            }
        } else if let Some(values) = column.as_any().downcast_ref::<UInt64Array>() {
            for v in values.iter().skip(rows.start).take(rows.len()) {
                match v {
                    Some(v) => req.append_uint64(slot, v),
                    None => req.append_null(slot),
                }
            }
        } else if let Some(values) = column.as_any().downcast_ref::<Float32Array>() {
            for value in values.iter().skip(rows.start).take(rows.len()) {
                match value {
                    Some(value) => req.append_float32(slot, value),
                    None => req.append_null(slot),
                }
            }
        } else if let Some(values) = column.as_any().downcast_ref::<Float64Array>() {
            for v in values.iter().skip(rows.start).take(rows.len()) {
                match v {
                    Some(v) => req.append_float64(slot, v),
                    None => req.append_null(slot),
                }
            }
        } else if let Some(values) = column.as_any().downcast_ref::<DurationNanosecondArray>() {
            for value in values.iter().skip(rows.start).take(rows.len()) {
                match value {
                    Some(value) => req.append_duration(
                        slot,
                        tidb_datatype::MySqlDuration::from_raw_parts(value, native[slot].decimal()),
                    ),
                    None => req.append_null(slot),
                }
            }
        } else if matches!(column.data_type(), DataType::Decimal128(_, _) | DataType::Decimal256(_, _))
            || (matches!(column.data_type(), DataType::FixedSizeBinary(_))
                && native[slot].code() == FieldTypeCode::NewDecimal)
        {
            tiforth_window_values::write_decimal(
                schema.field(slot),
                column.as_ref(),
                rows.clone(),
                slot,
                req,
            )?;
        } else if let Some(values) = column.as_any().downcast_ref::<ListArray>() {
            if native[slot].code() != FieldTypeCode::VectorFloat32 || native[slot].is_array() {
                return Err(ExecError::internal("invalid TiForth SQL VectorFloat32 field"));
            }
            let mut encoded = Vec::new();
            for row in rows.clone() {
                match tiforth_types::vector_float32_at(values, row).map_err(|e| ExecError::internal(e.to_string()))? {
                    Some(values) => {
                        encoded.clear();
                        tiforth_types::append_tidb_vector_float32::<std::convert::Infallible>(values, |bytes| {
                            encoded.extend_from_slice(bytes);
                            Ok(())
                        }).expect("append to native vector cell");
                        req.append_bytes(slot, &encoded);
                    }
                    None => req.append_null(slot),
                }
            }
        } else if let Some(values) = column.as_any().downcast_ref::<StructArray>() {
            let kind = tiforth_window_values::civil_kind(&native[slot])
                .ok_or_else(|| ExecError::internal("invalid TiForth SQL civil field"))?;
            let packed = values
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| ExecError::internal("invalid packed DATETIME"))?;
            for i in rows.clone() {
                if values.is_null(i) {
                    req.append_null(slot);
                } else {
                    let value = tidb_datatype::Time::from_packed_uint(
                        packed.value(i),
                        kind,
                        native[slot].decimal().max(0),
                    )
                    .map_err(|e| ExecError::internal(format!("{e:?}")))?;
                    req.append_time(slot, value);
                }
            }
        } else {
            return Err(ExecError::internal(
                "invalid TiForth SQL fragment output type",
            ));
        }
    }
    Ok(())
}

struct NativeBatchSelection {
    pipe: selection_pipe::SelectionPipe,
    at_input_end: Arc<AtomicBool>,
}

impl PipeOperator<ArrowTypes> for NativeBatchSelection {
    fn name(&self) -> &str {
        self.pipe.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<ArrowTypes>,
        task: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let output = self.pipe.pipe(ctx, task, input)?;
        // A run ending before a rejected row still leaves a physical row
        // for SelectionExec's full-parent check.
        self.at_input_end
            .store(matches!(output, OpOutput::PipeEven(_)), Ordering::Relaxed);
        Ok(output)
    }
}

struct Run {
    // Joined before the child's input is released.
    run: Option<StatementRun>,
    input: Arc<NativeInput<ArrowTypes>>,
    reader: Arc<Mutex<FragmentRead>>,
    projection_output: Arc<ProjectionOutputMemory>,
    selection: Option<Arc<SelectionMeter>>,
    width: usize,
    pages: usize,
    reported_eof: bool,
    native_batch_end: Option<Arc<AtomicBool>>,
    row_selection: bool,
    // Several tasks: the writer's Next their work counts toward.
    charge: Option<Arc<NextCharge>>,
    // Several tasks: their reads are held until the first Next.
    reads_held_until_next: bool,
    // A Projection: its one charge (`NativeCharge`), and the floor its
    // first Next sets (the native parallel path's chunks).
    floor: Option<Arc<ChargeFloor>>,
    first_next_floor: Option<i64>,
}

impl Drop for Run {
    fn drop(&mut self) {
        // No step of the run, and so no read, runs after the producer joins.
        drop(self.run.take());
        lock_read(&self.reader).input = None;
        // The native Close releases its chunks: what stays charged is the
        // pages still alive, until they are dropped.
        if let Some(floor) = &self.floor {
            floor.set_floor(0);
        }
    }
}

fn lock_read(reader: &Mutex<FragmentRead>) -> std::sync::MutexGuard<'_, FragmentRead> {
    reader.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The fragment's native child as the run's read service calls it, on
/// whichever thread runs the read step: in a strictly on-demand run of one
/// task, usually the SQL session thread waiting for the page.
struct FragmentRead {
    reader: Box<dyn Executor>,
    statement: crate::StatementMemory,
    label: &'static str,
    ids: Arc<str>,
    // Set while a run is open.
    input: Option<FragmentInput>,
}

struct FragmentInput {
    // None until the first read for a Projection on the native parallel
    // path, whose workers' chunks exist only from the first Next.
    chunk: Option<Chunk>,
    chunk_charge: ChunkCharge,
    schema: SchemaRef,
    memory: HostMemory,
    selection: Option<Arc<SelectionMeter>>,
    standalone_selection: bool,
    max_chunk_size: usize,
    // Set by the writer for each Next: the child's row demand, and the RU
    // input meter of the Next waiting for these rows.
    read_limit: usize,
    next_io: Option<Arc<ruv2::NextIoAcc>>,
    // Several tasks: where the child's rows count instead of `next_io`.
    charge: Option<Arc<NextCharge>>,
    // The BP task the current read is for.
    task: usize,
    reads: usize,
    input_eof: bool,
}

impl NativeRead for FragmentRead {
    fn read_for(&mut self, task: usize) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        self.input.as_mut().expect("an open fragment input").task = task;
        self.read()
    }

    fn read(&mut self) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        let input = self.input.as_mut().expect("an open fragment input");
        // Only the TCP proof installs this gate. Pause a later native
        // input outside BP, without changing when the writer flushes.
        if input.selection.is_some() && input.reads == 64 {
            if let Some(gate) = std::env::var_os("TIFORTH_TEST_CLIENT_BATCH_GATE") {
                std::fs::File::open(gate)
                    .and_then(|file| file.lock_shared())
                    .map_err(|e| ExecError::internal(format!("client batch gate: {e}")))?;
                sql_proof_trace!(
                    "TiForth SQL FilterProjection client_batch_gate {} before_read={}",
                    self.ids,
                    input.reads + 1
                );
            }
        }
        if input.chunk.is_none() {
            let chunk = self.reader.new_chunk();
            let usage = chunk.memory_usage();
            input.chunk = Some(chunk);
            input.chunk_charge.consume(usage);
        }
        let chunk = input.chunk.as_mut().expect("the fragment's child chunk");
        if !input.standalone_selection {
            chunk.set_required_rows(
                isize::try_from(input.read_limit).unwrap_or(isize::MAX),
                input.max_chunk_size,
            );
        }
        let previous_bytes = chunk.memory_usage();
        // Several tasks: the child's rows count toward the Next running when
        // the read returns (`NextCharge`).
        let charged = (input.selection.is_none() && input.charge.is_some())
            .then(|| Arc::new(ruv2::NextIoAcc::default()));
        let fetched = {
            // The Selection's child input stays pending until its handoff;
            // otherwise the child's rows count toward the waiting Next.
            let _scope = match (&input.selection, &charged) {
                (Some(meter), _) => meter.reader_scope(input.task),
                (None, Some(read)) => ruv2::with_next_io_acc(Some(read.clone())),
                (None, None) => ruv2::with_next_io_acc(input.next_io.clone()),
            };
            self.reader.next(chunk)
        };
        if let (Some(read), Some(charge)) = (&charged, &input.charge) {
            charge.absorb(read);
        }
        input
            .chunk_charge
            .consume(chunk.memory_usage() - previous_bytes);
        fetched?;
        input.reads += 1;
        if self.label != "FilterProjection" {
            sql_proof_trace!(
                "TiForth SQL {} input {} read={} rows={}",
                self.label,
                self.ids,
                input.reads,
                chunk.num_rows()
            );
        }
        if chunk.num_rows() == 0 {
            input.input_eof = true;
            if input.selection.is_some() {
                sql_proof_trace!(
                    "TiForth SQL FilterProjection reader_eof {} reads={}",
                    self.ids,
                    input.reads
                );
            }
            Ok(None)
        } else {
            input_selection_page(
                chunk,
                &input.schema,
                self.reader.ret_field_types(),
                &input.memory,
            )
            .map(Some)
            .map_err(|e| diagnostic(&self.statement, e))
        }
    }
}

struct SqlFragment {
    binding: Binding,
    reader: Arc<Mutex<FragmentRead>>,
    meta: ExecutorMeta,
    statement: crate::StatementMemory,
    label: &'static str,
    ids: Arc<str>,
    operator_id: i32,
    sql_error: Arc<std::sync::Mutex<Option<tidb_terror::MysqlError>>>,
    run: Option<Run>,
    output_check: OutputCheck,
    // BP tasks (`Binding::pull_tasks`).
    tasks: usize,
    // The native ProjectionExec's workers, whose charge a Projection takes
    // (`NativeCharge`).
    native_workers: usize,
    // A Projection lends its charge to the TiForth Selection below it, a
    // Selection takes it (`SelectionCharge`).
    link: Option<Arc<SelectionCharge>>,
    // Tests: called on each input of the Selection and of the Projection.
    #[cfg(test)]
    hooks: tiforth_sql_push::TestHooks,
}

fn source_flags(ctx: &crate::StmtContext) -> Result<KnownSourceFlags, ExecError> {
    use tidb_exprctx::{Columns, ErrorLevel};
    use tiforth_types::statement::{SourceErrorGroup as Group, SourceErrorLevel as Level};
    let level = |l| match l {
        ErrorLevel::Warn => Level::Warn as u8,
        ErrorLevel::Ignore => Level::Ignore as u8,
        ErrorLevel::Error => Level::Error as u8,
    };
    // The pinned native expression Columns context exposes these three
    // groups. Only Truncate is consulted by the attached conversion; the
    // other four groups belong to native DML/table handling, not this
    // evaluator, and keep errctx's strict zero-value default.
    let mut levels = [Level::Error as u8; 7];
    levels[Group::Truncate as usize] = level(ctx.truncate_level());
    levels[Group::BadNull as usize] = level(ctx.bad_null_level());
    levels[Group::DividedByZero as usize] = level(ctx.division_by_zero_level());
    let mode = ctx.session_sql_mode().0 as u64;
    KnownSourceFlags::try_from_raw(RawSourceFlags {
        sql_mode_raw: mode,
        sql_mode_known: mode & tiforth_types::statement::SQL_MODE_DECLARED_MASK,
        conversion_flags_raw: ctx.type_flags().bits(),
        pushdown_flags_raw: Some(ctx.push_down_flags()),
        error_levels_raw: levels,
    })
    .map_err(|e| ExecError::internal(format!("invalid TiForth statement flags: {e:?}")))
}

fn integer_warning_operand(value: &[u8]) -> &[u8] {
    const MAX_RUNES: usize = 128;
    // Go fmt's string precision counts valid UTF-8 runes and counts each
    // invalid byte as one rune. At most four bytes are needed per rune.
    let length = value[..value.len().min(4 * MAX_RUNES)]
        .utf8_chunks()
        .flat_map(|chunk| {
            chunk
                .valid()
                .chars()
                .map(char::len_utf8)
                .chain(chunk.invalid().iter().map(|_| 1))
        })
        .take(MAX_RUNES)
        .sum::<usize>();
    &value[..length]
}

struct OperandHex<'a>(&'a [u8]);

impl std::fmt::Display for OperandHex<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for byte in self.0 {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

fn mysql_condition(report: ReportedCondition<'_>) -> Option<tidb_terror::MysqlError> {
    use tidb_datatype::types_errors::{
        ERR_CAST_AS_SIGNED_OVERFLOW, ERR_INVALID_JSON_TEXT, ERR_OVERFLOW, ERR_TRUNCATED_WRONG_VAL,
    };
    if report.template.template_id == tiforth_functions::scalar::SCALAR_RENDERED_DIAGNOSTIC {
        let [message] = report.byte_args else { return None };
        if report.template.signed_args != [0; 2] {
            return None;
        }
        let message = tidb_hack::raw_bytes::bytes_to_str(message).into_owned();
        let error = tidb_terror::MysqlError::from_parts(
            report.template.mysql_code, report.template.sqlstate, message,
        );
        return Some(error.from_evaluation());
    }
    let error = if let Some(condition) = IntegerCondition::from_report(report) {
        match condition {
            IntegerCondition::Truncated(value) => {
                if std::str::from_utf8(value).is_err() {
                    sql_proof_trace!("TiForth SQL condition 1292 operand_hex={}", OperandHex(value));
                }
                // Apply the catalog's operand precision before the wire
                // carrier can expand a valid escape-range rune. Keep the
                // prototype's redaction and omit its already-applied precision.
                let rendered = tidb_hack::raw_bytes::bytes_to_str(integer_warning_operand(value));
                ERR_TRUNCATED_WRONG_VAL.fast_gen(
                    "Truncated incorrect %-.64s value: '%s'",
                    &["INTEGER".into(), rendered.as_ref().into()],
                )
            }
            IntegerCondition::OutOfRange { unsigned, prefix } => ERR_OVERFLOW.fast_gen_by_args(&[
                (if unsigned {
                    "BIGINT UNSIGNED"
                } else {
                    "BIGINT"
                })
                .into(),
                tidb_hack::raw_bytes::bytes_to_str(prefix).as_ref().into(),
            ]),
            IntegerCondition::SignedComplement => ERR_CAST_AS_SIGNED_OVERFLOW.fast_gen_by_args(&[]),
        }
    } else if let Some(condition) = NumericCondition::from_report(report) {
        match condition {
            NumericCondition::TruncatedReal { kind, value } => {
                if std::str::from_utf8(value).is_err() {
                    sql_proof_trace!("TiForth SQL condition 1292 operand_hex={}", OperandHex(value));
                }
                let kind = std::str::from_utf8(kind).ok()?;
                let value = tidb_hack::raw_bytes::bytes_to_str(value);
                ERR_TRUNCATED_WRONG_VAL.fast_gen(
                    "Truncated incorrect %-.64s value: '%s'",
                    &[kind.into(), value.as_ref().into()],
                )
            }
            NumericCondition::InvalidCivilTime(input) => {
                let value = tidb_hack::raw_bytes::bytes_to_str(input);
                ERR_TRUNCATED_WRONG_VAL.fast_gen(
                    "Incorrect time value: '%s'",
                    &[value.as_ref().into()],
                )
            }
            NumericCondition::UnsignedOverflow(_) | NumericCondition::BareOverflow => {
                ERR_OVERFLOW.generate(String::from_utf8(condition.message()).ok()?)
            }
            NumericCondition::DoubleOverflow(rounded) => {
                let value = tidb_datatype::format_float_g_shortest(rounded);
                ERR_OVERFLOW.generate(format!("constant {value} overflows bigint"))
            }
        }
    } else if report.template.mysql_code == 3140
        && report.template.sqlstate == *b"22032"
        && report.template.template_id == 3140
        && report.template.signed_args == [0; 2]
    {
        let [message] = report.byte_args else { return None };
        ERR_INVALID_JSON_TEXT.fast_gen_by_args(&[std::str::from_utf8(message).ok()?.into()])
    } else {
        use tidb_terror::{TerrorClass, TerrorCode, TerrorError};
        match CharsetCondition::from_report(report)? {
            CharsetCondition::CannotConvert { value, from, to } => {
                tidb_dbterror::ErrClass(TerrorClass::Expression)
                    .new_std(3854)
                    .fast_gen_by_args(&[
                        std::str::from_utf8(value).ok()?.into(),
                        std::str::from_utf8(from).ok()?.into(),
                        std::str::from_utf8(to).ok()?.into(),
                    ])
            }
            CharsetCondition::InvalidCharacter { charset, hex } => {
                TerrorError::registered_from_catalog(TerrorClass::Parser, TerrorCode::new(1300))
                    .fast_gen_by_args(&[
                        std::str::from_utf8(charset).ok()?.into(),
                        std::str::from_utf8(hex).ok()?.into(),
                    ])
            }
        }
    };
    Some(tidb_terror::MysqlError::from_terror(&error).from_evaluation())
}

// A native Selection Next can read several rejected batches before it
// returns. Keep those child receipts pending until the equivalent successful
// handoff (or EOF); a failed read/predicate must not commit them.
struct SelectionMeter {
    cache: Option<ruv2::Ruv2NextCache>,
    // Per BP task: the rows its reads returned since its last handoff. A
    // task hands off only after its own read returned, so no read counts
    // toward a handoff it missed (#refine:#49 B2 PR3).
    inputs: Vec<std::sync::Mutex<Arc<ruv2::NextIoAcc>>>,
    // The RU input meter of the Next the handoff is for, set by the writer
    // for each Next: a step may run on another thread. One task only.
    parent: std::sync::Mutex<Option<Arc<ruv2::NextIoAcc>>>,
    // Several tasks: where their handoffs count instead of `parent`.
    charge: Option<Arc<NextCharge>>,
}

impl SelectionMeter {
    fn reader_scope(&self, task: usize) -> ruv2::NextIoAccGuard {
        ruv2::with_next_io_acc(Some(self.inputs[task].lock().unwrap().clone()))
    }

    // BP calls the next pipe in the same task before returning to the host.
    // Commit here, not when Projection succeeds or the host takes its page.
    fn handoff(&self, task: usize, rows: usize, width: usize) {
        let inputs = std::mem::take(&mut *self.inputs[task].lock().unwrap());
        self.record(&inputs, rows, width);
    }

    /// The handoff of the fragment's end, once every task has finished:
    /// the reads no handoff took yet, with no row.
    fn handoff_end(&self, width: usize) {
        if self.inputs.len() == 1 {
            return self.handoff(0, 0, width);
        }
        let inputs = ruv2::NextIoAcc::default();
        for task in &self.inputs {
            let read: Arc<ruv2::NextIoAcc> = std::mem::take(&mut *task.lock().unwrap());
            inputs.absorb(&read);
        }
        self.record(&inputs, 0, width);
    }

    fn record(&self, inputs: &ruv2::NextIoAcc, rows: usize, width: usize) {
        match &self.charge {
            Some(charge) => charge.add_input(rows, width),
            None => {
                if let Some(parent) = self.parent.lock().unwrap().clone() {
                    parent.add_input(rows, width);
                }
            }
        }
        if let Some(cache) = &self.cache {
            ruv2::add_ruv2_executor_metric_cached(
                &cache.metrics,
                cache.info,
                &cache.recorder,
                inputs.in_rows(),
                rows as i64,
                inputs.in_cells(),
                ruv2::calc_cell_count(rows, width),
            );
        }
    }
}

/// Where a pull run of several tasks counts its child's rows and its
/// Selection's handoffs (#refine:#49 B2 PR3): toward the writer's Next
/// running at the time, as the native ProjectionExec's fetcher reads inside
/// its parent's Next and forwards that Next's required rows. The tasks also
/// read between two Nexts; that work counts toward the next Next, so the
/// statement's totals are the native ones. (One task reads only while the
/// writer waits inside a Next, and counts there directly.)
#[derive(Default)]
struct NextCharge(std::sync::Mutex<NextChargeState>);

#[derive(Default)]
struct NextChargeState {
    // While a Next runs: its meter, if it has one.
    current: Option<Option<Arc<ruv2::NextIoAcc>>>,
    // The work since the last Next returned.
    between: ruv2::NextIoAcc,
}

impl NextCharge {
    /// A Next with `meter` runs until the returned guard drops.
    fn begin(self: Arc<Self>, meter: Option<Arc<ruv2::NextIoAcc>>) -> ChargedNext {
        {
            let mut state = self.0.lock().unwrap();
            let between = std::mem::take(&mut state.between);
            if let Some(meter) = &meter {
                meter.absorb(&between);
            }
            state.current = Some(meter);
        }
        ChargedNext(self)
    }

    fn charge(&self, add: impl FnOnce(&ruv2::NextIoAcc)) {
        let state = self.0.lock().unwrap();
        match &state.current {
            Some(Some(meter)) => add(meter),
            Some(None) => {}
            None => add(&state.between),
        }
    }

    fn absorb(&self, work: &ruv2::NextIoAcc) {
        self.charge(|meter| meter.absorb(work));
    }

    fn add_input(&self, rows: usize, width: usize) {
        self.charge(|meter| meter.add_input(rows, width));
    }
}

struct ChargedNext(Arc<NextCharge>);

impl Drop for ChargedNext {
    fn drop(&mut self) {
        self.0.0.lock().unwrap().current = None;
    }
}

enum Stage {
    Selection(Arc<SelectionMeter>),
    Projection,
}

// Observe the real callbacks, including Selection's re-entry with None.
// This evidence belongs to the host experiment, not the computation pipes.
fn observe(pipe: SharedPipeOp<ArrowTypes>, stage: Stage, ids: Arc<str>) -> SharedPipeOp<ArrowTypes> {
    struct Observed {
        pipe: SharedPipeOp<ArrowTypes>,
        stage: Stage,
        ids: Arc<str>,
    }
    impl PipeOperator<ArrowTypes> for Observed {
        fn name(&self) -> &str {
            self.pipe.name()
        }
        fn pipe(
            &self,
            ctx: &TaskContext<ArrowTypes>,
            thread: ThreadId,
            input: Option<Batch>,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            let rows = input.as_ref().map_or(0, |batch| batch.num_rows());
            let output = self.pipe.pipe(ctx, thread, input)?;
            let page = match &output {
                OpOutput::PipeEven(b) | OpOutput::SourcePipeHasMore(b) => Some(b),
                _ => None,
            };
            let stage = match &self.stage {
                Stage::Selection(meter) => {
                    if let Some(batch) = page {
                        meter.handoff(thread, batch.num_rows(), batch.num_columns());
                    }
                    "selection"
                }
                Stage::Projection => "projection",
            };
            sql_proof_trace!(
                "TiForth SQL FilterProjection stage {} pipe={} input_rows={} result={} output_rows={}",
                self.ids,
                stage,
                rows,
                output.label(),
                page.map_or(0, |batch| batch.num_rows())
            );
            Ok(output)
        }
        fn has_drain(&self) -> bool {
            self.pipe.has_drain()
        }
        fn drain(
            &self,
            ctx: &TaskContext<ArrowTypes>,
            thread: ThreadId,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            let output = self.pipe.drain(ctx, thread)?;
            if let (Stage::Selection(meter), OpOutput::Finished(Some(batch))) =
                (&self.stage, &output)
            {
                meter.handoff(thread, batch.num_rows(), batch.num_columns());
            }
            Ok(output)
        }
        fn implicit_source(&self) -> Option<broken_pipeline::SharedSourceOp<ArrowTypes>> {
            self.pipe.implicit_source()
        }
    }
    Arc::new(Observed { pipe, stage, ids })
}

impl Executor for SqlFragment {
    fn open(&mut self) -> Result<(), ExecError> {
        // A reopen without a close first joins the previous run and releases
        // its input. The run's drop takes the reader lock, and so may a read
        // step it waits for: join it before this thread takes that lock.
        drop(self.run.take());
        // A Projection charges one amount, `max(floor, live)`, on its own
        // tracker: its pages, their retained objects and (with no Selection
        // in the fragment) its child chunk are live bytes of it.
        let floor = matches!(self.binding.operator, BoundOperator::Projection { .. })
            .then(|| ChargeFloor::new(self.statement.operator_tracker(i64::from(self.operator_id))));
        // A Selection below a TiForth Projection charges its pages to the
        // Projection's charge (`SelectionCharge`).
        let page_floor = match &self.binding.operator {
            BoundOperator::Selection { .. } => self.link.as_ref().and_then(|link| link.borrowed()),
            BoundOperator::Projection { .. } => floor.clone(),
        };
        let memory = match &page_floor {
            Some(floor) => tidb_tiforth_statement::bind_page_floor(&self.statement, floor.clone()),
            None => tidb_tiforth_statement::bind_page(&self.statement),
        }
        .map_err(|e| diagnostic(&self.statement, e))?;
        let reader = self.reader.clone();
        let mut child = lock_read(&reader);
        let fields = input_fields(child.reader.as_ref())
            .ok_or_else(|| ExecError::internal("TiForth SQL fragment input schema mismatch"))?;
        let input = LogicalSchema::new(&fields, [0; 32])
            .map_err(|e| diagnostic(&self.statement, format!("{e:?}")))?;
        let schema = Arc::new(input_schema(&fields));
        let warning_budget = self.binding.warning_budget();
        let (flags, stmt) = self.binding.statement_policy.clone();
        let sql_error = self.sql_error.clone();
        let report = move |_: usize, level, condition: ReportedCondition<'_>| {
            let error = mysql_condition(condition).ok_or(KernelError::TypeMismatch)?;
            match level {
                ConditionLevel::Warning => {
                    stmt.append_mysql_error(tidb_context::WarningLevel::Warning, &error)
                }
                ConditionLevel::Error => {
                    // Several tasks: kept for the reporting task's input
                    // (`InputOrderedPipe`).
                    if let Some(error) = host_run::keep_task_error(error) {
                        *sql_error.lock().unwrap() = Some(error);
                    }
                }
            }
            Ok(())
        };
        let mut row_selection = false;
        let native_batch_end = matches!(
            &self.binding.operator,
            BoundOperator::Selection { batched: true, .. }
        )
        .then(|| Arc::new(AtomicBool::new(false)));
        let projection_output = Arc::new(ProjectionOutputMemory::with_floor(page_floor));
        let warning_batch = warning_budget.map(|_| Arc::new(WarningBatch {
            statement: self.statement.clone(),
            ctx: self.binding.statement_policy.1.clone(),
            execution: StatementTaskOrigin {
                statement_id: self.binding.statement_policy.1.context_id(),
                task_id: 0,
            },
            warnings: Mutex::default(),
        }));
        let tasks = self.tasks;
        // Several tasks: the writer's Next their work counts toward.
        let charge = (tasks > 1).then(|| Arc::new(NextCharge::default()));
        let mut select = |predicate: &[BoundExpression], row_ordered: bool|
         -> Result<SharedPipeOp<ArrowTypes>, ExecError> {
            let plan = selection_pipe::SelectionPlan::compile(predicate, input)
                .map_err(|e| diagnostic(&self.statement, e))?;
            let pipe = selection_pipe::SelectionPipe::from_bound(plan, memory.clone(), tasks)
                .with_native_source_validity();
            let pipe = pipe.with_statement(flags, report.clone());
            if let Some(at_input_end) = &native_batch_end {
                return Ok(Arc::new(NativeBatchSelection {
                    pipe: pipe.with_predicate_major_batch(),
                    at_input_end: at_input_end.clone(),
                }));
            }
            if !row_ordered {
                return Ok(Arc::new(pipe));
            }
            row_selection = true;
            Ok(Arc::new(statement_selection::StatementSelection::new(pipe)))
        };
        let mut selection_meter = None;
        let pipes: Vec<SharedPipeOp<ArrowTypes>> = match &self.binding.operator {
            BoundOperator::Projection { outputs, selection } => {
                let projection =
                    self.binding.projection(outputs, input, memory.clone(), self.sql_error.clone())
                        .map_err(|error| {
                            let Some(refusal) = error.unsupported() else {
                                return diagnostic(&self.statement, error);
                            };
                            sql_proof_trace!(
                                "TiForth experimental SQL Projection rejected {refusal}"
                            );
                            ExecError::Mysql(tidb_terror::MysqlError::from_parts(
                                UnsupportedOperator::ERROR_CODE,
                                UnsupportedOperator::SQLSTATE
                                    .as_bytes()
                                    .try_into()
                                    .expect("the shared SQLSTATE has five bytes"),
                                refusal.to_string(),
                            ))
                        })?;
                #[cfg(test)]
                let projection = match self.hooks.projection_rows {
                    Some(rows) => projection.with_expression_slice(
                        tiforth_operator::expression_step::ExpressionSlice::Rows(rows),
                    ),
                    None => projection,
                };
                let projection = match warning_budget.zip(warning_batch.as_ref()) {
                    Some((budget, batch)) => {
                        let batch = batch.clone();
                        projection.with_read_only_warning_budget(budget).with_statement(
                            flags,
                            move |row, level, condition| batch.warning(row, level, condition),
                        )
                    }
                    None => projection.with_statement(flags, report.clone()),
                };
                let projection = Arc::new(SqlProjectionPipe {
                    projection,
                    statement: self.statement.clone(),
                    outputs: projection_output.clone(),
                    warning_batch: warning_batch.clone(),
                    pending_input: (0..tasks).map(|_| Mutex::default()).collect(),
                    session_id: tidb_exprctx::Columns::connection_id(&self.binding.statement_policy.1),
                });
                #[cfg(test)]
                let projection = tiforth_sql_push::hooked(projection, self.hooks.projection.as_ref());
                match selection {
                    Some(s) => {
                        let meter = Arc::new(SelectionMeter {
                            cache: s.meter.clone(),
                            inputs: (0..tasks).map(|_| Default::default()).collect(),
                            parent: Default::default(),
                            charge: charge.clone(),
                        });
                        selection_meter = Some(meter.clone());
                        let selected = select(
                            &s.predicate,
                            s.predicate.iter().any(BoundExpression::may_report)
                                || outputs.iter().any(|(_, e)| e.may_report()),
                        )?;
                        #[cfg(test)]
                        let selected = tiforth_sql_push::hooked(selected, self.hooks.selection.as_ref());
                        vec![
                            observe(selected, Stage::Selection(meter), self.ids.clone()),
                            observe(projection, Stage::Projection, self.ids.clone()),
                        ]
                    }
                    None => vec![projection],
                }
            }
            BoundOperator::Selection { predicate, batched } => {
                let selected = select(predicate, !batched)?;
                #[cfg(test)]
                let selected = tiforth_sql_push::hooked(selected, self.hooks.selection.as_ref());
                vec![selected]
            }
        };
        if let Some(link) = &self.link {
            if floor.is_some() {
                link.lend(floor.clone());
            }
        }
        let opened = child.reader.open();
        if let (Some(link), Some(_)) = (&self.link, &floor) {
            // The Selection has bound its pages, if it opened.
            link.lend(None);
        }
        opened?;
        // The Projection's own child chunk counts toward its charge; a
        // fused Selection's is the native SelectionExec's, charged at Open.
        let chunk_charge = match (&floor, &self.binding.operator) {
            (Some(floor), BoundOperator::Projection { selection: None, .. }) => {
                ChunkCharge::Floor { floor: floor.clone(), bytes: 0 }
            }
            _ => ChunkCharge::Tracker(self.statement.operator_tracker(i64::from(self.operator_id))),
        };
        let native = NativeCharge::of(self.native_workers, &self.meta);
        // A Projection on the native parallel path creates its own child
        // chunk at its first read, as the native workers theirs at the
        // first Next; on the serial path, here, as the native Open.
        let deferred = matches!(chunk_charge, ChunkCharge::Floor { .. })
            && matches!(native, NativeCharge::Parallel(_));
        let input = FragmentInput {
            chunk: (!deferred).then(|| child.reader.new_chunk()),
            chunk_charge,
            schema: schema.clone(),
            memory,
            selection: selection_meter.clone(),
            standalone_selection: matches!(&self.binding.operator, BoundOperator::Selection { .. }),
            max_chunk_size: self.meta.max_chunk_size(),
            read_limit: 0,
            next_io: None,
            charge: charge.clone(),
            task: 0,
            reads: 0,
            input_eof: false,
        };
        // Keep native Chunk accounting distinct from admitted Arrow buffers.
        // Arm Drop before Consume, whose quota action may unwind.
        let usage = input.chunk.as_ref().map_or(0, Chunk::memory_usage);
        // The native ProjectionExec's charge (`NativeCharge`): its serial
        // path charges its child chunk here, its parallel path nothing
        // before the first Next. A bare Projection's chunk is its own,
        // live; a fused Selection's stands for the native one.
        let stands_for_native = match &input.chunk_charge {
            ChunkCharge::Floor { .. } => 0,
            ChunkCharge::Tracker(_) => usage,
        };
        let (open_floor, first_next_floor) = match &floor {
            Some(_) => native.floors(child.reader.as_ref(), stands_for_native, &self.meta),
            None => (0, None),
        };
        child.input
            .insert(input)
            .chunk_charge
            .consume(usage);
        if let Some(floor) = &floor {
            floor.charge_floor(&self.statement, open_floor);
        }
        drop(child);
        // The run's own coprocessor scope: stopping it cancels no request of
        // an enclosing executor (the child's requests keep their scope).
        let run_statement = self.statement.clone().with_coprocessor_worker_scope();
        // One task reads only while the writer waits for its page. Several
        // read ahead of it, as the native ProjectionExec's workers do, and
        // hand it their pages in read order, one page per writer Next from
        // the one-page outlet: its chunks are the native child's, as from
        // the native ProjectionExec. Like the native workers, they read
        // nothing before the first Next: their reads are held from here
        // until then (`limit_reads(0)`). Each task holds at most one page
        // read and not yet taken by the writer, the one in the outlet
        // included (`hold_pages_until_taken`): at most `tasks` child chunks
        // are in flight, each of at most the required rows of the Next
        // current at its read. The native ProjectionExec (projection.rs
        // `take_parallel_chunks`) holds at most one output chunk per worker
        // fetched and not yet returned to its parent, so at most `workers`
        // child chunks. It fetches only inside its parent's Next, at most
        // `workers - 1` ahead once a Next returned; the tasks also read
        // between two Nexts, up to `tasks` ahead: at most one chunk more
        // than native while the writer is outside Next.
        let statement_run = StatementRun::open(
            &run_statement,
            self.operator_id,
            host_run::RunOptions {
                on_demand: tasks == 1,
                quiet: true,
                report_help: false,
                step_events: true,
                fill: 0,
            },
        );
        let host = statement_run.host("tidb-tiforth-reader", 1);
        let native: Arc<Mutex<dyn NativeRead>> = reader.clone();
        let source = host.input::<ArrowTypes>("fragment reader", native);
        let input = source.clone();
        let sink = host.outlet::<ArrowTypes>(tasks, None);
        let pipes = if tasks > 1 {
            // Set before the run starts, so no task's request starts a read.
            input.limit_reads(0);
            host.release_in_order(tasks);
            source.in_order();
            host.hold_pages_until_taken();
            // A failed input fails the run in input order, with its own
            // task's error, as the native ProjectionExec's earliest one.
            InputOrderedPipe::wrap(
                pipes,
                tasks,
                &host.input_ordered_failure(),
                &self.statement,
                Some(&self.sql_error),
                |statement, error| diagnostic(statement, error),
            )?
        } else {
            pipes
        };
        let statement = self.statement.clone();
        let sql_error = self.sql_error.clone();
        statement_run.spawn(async move {
            let pipeline = broken_pipeline::Pipeline::new(
                "streaming expression fragment",
                vec![broken_pipeline::PipelineChannel::new(source, pipes)],
                sink,
            );
            let result = host
                .run(&pipeline, tasks, &host_run::context::<ArrowTypes>())
                .await;
            drop(pipeline);
            host.join().await;
            result.map(drop).map_err(|error| {
                sql_error
                    .lock()
                    .unwrap()
                    .take()
                    .map(ExecError::Mysql)
                    .unwrap_or_else(|| diagnostic(&statement, error))
            })
        });
        self.run = Some(Run {
            run: Some(statement_run),
            input,
            reader,
            projection_output,
            selection: selection_meter,
            width: schema.fields().len(),
            pages: 0,
            reported_eof: false,
            native_batch_end,
            row_selection,
            charge,
            reads_held_until_next: tasks > 1,
            floor,
            first_next_floor,
        });
        if !self.binding.signatures.is_empty() {
            sql_proof_trace!(
                "TiForth SQL bound {} calls={}",
                self.ids,
                self.binding
                    .signatures
                    .iter()
                    .map(ScalarFuncSig::as_str_name)
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
        let outputs = self.binding.output_schema.fields().len();
        sql_proof_trace!("TiForth experimental SQL {} opened {} outputs={}", self.label, self.ids, outputs);
        if tasks > 1 {
            sql_proof_trace!("TiForth experimental SQL {} tasks {} tasks={tasks}", self.label, self.ids);
        }
        // The external-UDF session fixtures (TIFORTH_EXPERIMENT_SQL_SESSION_TRACE=on)
        // also need the owning session and the output visitation order of this
        // operator; they match this line to the one above by its ids and outputs.
        if std::env::var("TIFORTH_EXPERIMENT_SQL_SESSION_TRACE").as_deref() == Ok("on") {
            sql_proof_trace!(
                "TiForth experimental SQL {} session {} outputs={} session={:?} order={:?}",
                self.label,
                self.ids,
                outputs,
                tidb_exprctx::Columns::connection_id(&self.binding.statement_policy.1),
                self.binding.output_effect_order,
            );
        }
        Ok(())
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        let max_chunk_size = self.meta.max_chunk_size();
        req.grow_and_reset(max_chunk_size);
        let limit = NonZeroUsize::new(req.required_rows().max(1)).unwrap();
        let run = self
            .run
            .as_mut()
            .ok_or_else(|| ExecError::internal("TiForth SQL fragment is not open"))?;
        if run.reported_eof {
            return Ok(());
        }
        // The native parallel path's first Next charges its chunks before
        // it fetches (`parallel_next`).
        if let (Some(floor), Some(first)) = (&run.floor, run.first_next_floor.take()) {
            floor.charge_floor(&self.statement, first);
        }
        let statement = &self.statement;
        statement
            .check()
            .map_err(|error| ExecError::Mysql(error.to_mysql_error()))?;
        // The child's rows and the Selection's handoffs count toward this
        // Next, on whichever thread its read and steps run.
        let next_io = ruv2::current_next_io_acc();
        {
            let mut reader = lock_read(&run.reader);
            let input = reader.input.as_mut().expect("an open fragment input");
            // A standalone Selection gives its child an independent native
            // Chunk. The parent's row limit only controls delivery of the
            // selected rows.
            input.read_limit = if run.row_selection {
                max_chunk_size
            } else {
                limit.get()
            };
            input.next_io = next_io.clone();
        }
        // Several tasks: their work counts toward this Next until it returns.
        let _charged = run.charge.clone().map(|charge| charge.begin(next_io.clone()));
        if let Some(meter) = &run.selection {
            *meter.parent.lock().unwrap() = next_io;
        }
        if std::mem::take(&mut run.reads_held_until_next) {
            // The first Next: the tasks start reading, with its read limit.
            run.input.unlimit_reads();
        }
        let statement_run = run.run.as_mut().expect("an open run");
        let mut remaining = limit;
        while let Some((page, rows)) = statement_run.take(remaining.get())? {
            let page = if rows.start == 0 && rows.end == page.num_rows() {
                page
            } else {
                Arc::new(page.slice(rows.start, rows.len()))
            };
            let page = RetainedSqlPage::new(page, statement, &run.projection_output)?;
            let delivery_reads = lock_read(&run.reader)
                .input
                .as_ref()
                .expect("an open fragment input")
                .reads;
            #[cfg(test)]
            crate::host_parity::trace(format_args!(
                "TiForth SQL {} handoff rows={} relaxed={}",
                self.label,
                page.batch.num_rows(),
                page.batch
                    .schema()
                    .fields()
                    .iter()
                    .zip(self.binding.output_schema.fields().iter())
                    .enumerate()
                    .filter(|(_, (observed, declared))| {
                        observed.is_nullable() && !declared.is_nullable()
                    })
                    .map(|(slot, _)| slot.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            ));
            if super::row_executor_trace::enabled()
                && matches!(self.label, "FilterProjection" | "Projection")
                && std::env::var("TIFORTH_ROW_WARNING_BATCH_DELIVERY_FAILURE")
                    .ok().and_then(|value| value.parse().ok()) == Some(delivery_reads)
            {
                return Err(ExecError::Mysql(tidb_terror::MysqlError::from_parts(
                    1105, *b"HY000", "injected host delivery failure after projection",
                )));
            }

            write_selection_page(
                &page.batch,
                0..page.batch.num_rows(),
                &self.binding.output_schema,
                self.meta.ret_field_types(),
                req,
                &self.output_check,
            )?;
            let Some(at_input_end) = &run.native_batch_end else {
                break;
            };
            let Some(demand) = NonZeroUsize::new(limit.get().saturating_sub(req.num_rows())) else {
                // Native Selection checks a full parent before the next
                // physical row. At the end of a child chunk it reads and
                // evaluates one new mask before that check can run again:
                // the run goes on with one read at most, and its output
                // waits for the next Next.
                if at_input_end.load(Ordering::Relaxed) {
                    run.input.limit_reads(1);
                    let input = &run.input;
                    let primed = statement_run.prime(&|| input.reads_held());
                    run.input.unlimit_reads();
                    primed?;
                }
                break;
            };
            remaining = demand;
        }
        let (reads, input_eof) = {
            let reader = lock_read(&run.reader);
            let input = reader.input.as_ref().expect("an open fragment input");
            (input.reads, input.input_eof)
        };
        if req.num_rows() != 0 {
            run.pages += 1;
            sql_proof_trace!(
                "TiForth SQL {} output {} page={} rows={} reads={} input_eof={}",
                self.label,
                self.ids,
                run.pages,
                req.num_rows(),
                reads,
                input_eof
            );
        } else {
            run.reported_eof = true;
            // Fragment completion is BP's Finished, not merely reader EOF.
            if let Some(meter) = &run.selection {
                meter.handoff_end(run.width);
            }
            sql_proof_trace!(
                "TiForth SQL {} EOF {} reads={} pages={}",
                self.label,
                self.ids,
                reads,
                run.pages
            );
        }
        Ok(())
    }

    fn close(&mut self) -> Result<(), ExecError> {
        self.run = None;
        lock_read(&self.reader).reader.close()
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
mod warning_queue_tests {
    use super::*;

    #[test]
    fn integer_warning_precision_counts_original_runes_and_keeps_bytes() {
        let mut mixed = b"1\0\xe2\x82'\\%".to_vec();
        mixed.extend_from_slice("é😊".as_bytes());
        mixed.extend_from_slice(&[b'x'; 117]);
        // The carrier expands this 127th rune into four escape scalars.
        mixed.extend_from_slice("\u{10ff80}y".as_bytes());
        let full_width = "😊".repeat(128).into_bytes();
        let invalid_boundary = [b"1".as_slice(), &[b'x'; 126], b"\xe2"].concat();
        for (prefix, tail) in [
            (mixed, b"\xff after precision".as_slice()),
            (full_width, "😊".as_bytes()),
            (invalid_boundary, b"\x82 after precision"),
        ] {
            let operand = [prefix.as_slice(), tail].concat();
            let error = IntegerCondition::Truncated(&operand)
                .report_with(mysql_condition)
                .unwrap();
            assert_eq!(error.code, 1292);
            assert_eq!(error.state, *b"22007");
            assert!(error.equal(&tidb_datatype::types_errors::ERR_TRUNCATED_WRONG_VAL));
            assert!(error.is_from_evaluation());
            let expected = [b"Truncated incorrect INTEGER value: '".as_slice(), &prefix, b"'"];
            assert_eq!(
                tidb_hack::raw_bytes::str_to_bytes(&error.message).as_ref(),
                expected.concat()
            );
        }
    }

    #[test]
    fn rejected_growth_keeps_original_entries_and_charge() {
        let statement = crate::StatementMemory::new(1 << 20, tidb_vardef::OomAction::Log, 1);
        assert!(statement.allows_tiforth_warning_batches());
        let tracker = statement.stmt_tracker();
        let mut warnings = PendingWarnings::default();
        // Two successful growths leave a full queue for the denied request.
        for row in 0..8 {
            warnings.reserve_entry(&statement).unwrap();
            let error = tidb_terror::MysqlError::from_parts(1292, *b"22007", String::new());
            let condition = retain_warning_condition(&statement, error).unwrap();
            warnings.entries.push(RowWarning { row, ordinal: row, condition });
        }
        let entry_bytes = size_of::<RowWarning>() as i64;
        let capacity = warnings.entries.capacity();
        let backing = warnings.entries.as_ptr();
        let live = 8 * entry_bytes;
        assert_eq!(capacity, 8);
        assert_eq!(tracker.bytes_consumed(), live);
        assert_eq!(statement.bytes_consumed(), live);
        assert_eq!(tracker.max_consumed(), 12 * entry_bytes);

        statement
            .sql_killer()
            .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
        let error = warnings.reserve_entry(&statement).unwrap_err();
        assert_eq!(error, MemoryError::Denied);
        let sql_error =
            crate::driver::DriverError::from(diagnostic(&statement, error)).to_mysql_error();
        assert_eq!(sql_error.code, 1317);
        assert_eq!(sql_error, statement.check().unwrap_err().to_mysql_error());
        assert_eq!(warnings.entries.capacity(), capacity);
        assert_eq!(statement.bytes_consumed(), live);

        statement.finish_statement();
        assert_eq!(
            warnings.reserve_entry(&statement),
            Err(MemoryError::HostClosing)
        );
        assert_eq!(warnings.entries.capacity(), capacity);
        assert_eq!(warnings.entries.as_ptr(), backing);
        assert!(warnings
            .entries
            .iter()
            .map(|entry| (entry.row, entry.ordinal))
            .eq((0..8).map(|row| (row, row))));
        assert_eq!(statement.bytes_consumed(), 0);
        assert_eq!(tracker.bytes_consumed(), live);
        assert_eq!(tracker.max_consumed(), 12 * entry_bytes);
        drop(warnings);
        assert_eq!(tracker.bytes_consumed(), 0);
        assert_eq!(statement.bytes_consumed(), 0);
    }

    #[test]
    fn retained_warning_payload_uses_original_storage_and_charge_at_scale() {
        const ROWS: usize = 2048;
        let statement = crate::StatementMemory::new(1 << 20, tidb_vardef::OomAction::Log, 1);
        let tracker = statement.stmt_tracker();
        let original = b"Truncated incorrect INTEGER value: '1\0\xff'";
        let mut pending = PendingWarnings::default();
        let mut payload_bytes = 0i64;
        let mut original_pointer = 0usize;
        for row in 0..ROWS {
            pending.reserve_entry(&statement).unwrap();
            let error = tidb_terror::MysqlError::from_parts(
                1292, *b"22007", tidb_hack::raw_bytes::bytes_to_str(original).into_owned(),
            );
            original_pointer = error.message.as_ptr() as usize;
            payload_bytes += error.message.capacity() as i64;
            let condition = retain_warning_condition(&statement, error).unwrap();
            assert_eq!(condition.payload().message.as_ptr() as usize, original_pointer);
            pending.entries.push(RowWarning { row, ordinal: row, condition });
        }
        // The original queue stored row, ordinal, the error and its charge.
        let original_entry = size_of::<(usize, usize, tidb_terror::MysqlError, RetainedBytes)>();
        assert_eq!(size_of::<RowWarning>(), original_entry);
        let metadata = (ROWS * original_entry) as i64;
        assert_eq!(pending.entries.capacity(), ROWS);
        assert_eq!(tracker.bytes_consumed(), metadata + payload_bytes);
        let saved = pending.entries.pop().unwrap();
        let saved_bytes = saved.condition.payload().message.capacity() as i64;
        statement.finish_statement();
        drop(pending);
        assert_eq!(tracker.bytes_consumed(), saved_bytes);
        saved.condition.deliver(|error| {
            assert_eq!(tracker.bytes_consumed(), saved_bytes);
            assert_eq!(error.message.as_ptr() as usize, original_pointer);
            assert_eq!(error.state, *b"22007");
            assert_eq!(tidb_hack::raw_bytes::str_to_bytes(&error.message).as_ref(), original);
        });
        assert_eq!(tracker.bytes_consumed(), 0);
        eprintln!("retained warning charge: rows={ROWS} metadata={metadata} bytes={payload_bytes}");
    }
}

#[path = "host_parity_row_bound_projection.rs"]
mod row_bound;
pub use row_bound::row_bound_projection;
#[cfg(test)]
pub(crate) use tiforth_sql_push::host_run::{native_reads_here, run_steps_off_writer, writer_takes_no_steps};

pub(super) use tiforth_sql_push::hashjoin;
