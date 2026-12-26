//! Opt-in streaming fragment over the native child's resolved SQL output.
//! Only this adapter knows about TiDB Chunk layout, plan IDs or SQL metadata.

use super::tiforth_route_stats::{Boundary, Inlet};
use super::tiforth_routes::{self, OrDecline};
use super::*;
use crate::ExecError;
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, DurationNanosecondArray, Float32Array,
    Float64Array, Int16Array, Int32Array, Int64Array, Int8Array, ListArray, RecordBatch,
    RecordBatchOptions, StructArray, UInt16Array, UInt32Array, UInt64Array, UInt8Array,
};
use arrow_buffer::{ArrowNativeType, NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Schema as ArrowSchema, SchemaRef, TimeUnit};
use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, Weak};
use tidb_expr::tiforth_binding::{self, field_type, nullable};
use tidb_exprctx::Columns;
use tidb_proto::tipb::ScalarFuncSig;
#[path = "tiforth_sql_inner.rs"]
pub(super) mod inner;
#[path = "tiforth_sql_members.rs"]
pub(super) mod members;
use inner::Template;
#[path = "tiforth_sql_functions.rs"]
mod tiforth_sql_functions;
#[path = "tiforth_sql_push.rs"]
pub(super) mod tiforth_sql_push;
#[path = "tiforth_window_values.rs"]
mod tiforth_window_values;
use arrow_schema::ArrowError;
use broken_pipeline::{OpOutput, PipeOperator, SharedPipeOp, SharedResumer, TaskContext, ThreadId};
use tidb_executor_internal_exec::ruv2;
use tidb_tiforth_statement::{input_sites, ChargeFloor, PROJECTION_OUTPUT_OBJECTS};
use tiforth_collation::charset::CharsetCondition;
use tiforth_expression::{BatchReporter, BoundExpression, EvaluationMode, OutputEffectOrder};
use tiforth_functions::{
    cast::{IntegerCondition, NumericCondition},
    scalar::{ConditionLevel, FunctionRequirements, KernelError, SessionEffect, UnsupportedCall},
    statement::StatementContext,
};
use tiforth_host_binding::{
    predicate_truth, settings_from_session, WireSessionSettings, WireTimeZone,
};
use tiforth_memory::{
    AdmittedScalars, BitmapLayout, HostMemory, MemoryError, ScalarLayout, SiteId,
};
use tiforth_operator::{
    batch_rows::materialize,
    expression_program::{ExpressionConfig, ProgramError},
    projection::Projection,
    selection as selection_pipe,
    slot_projection::SlotProjection,
    spill::{poll_spill, SpillFuture, SpillPoll},
    Batch, TiForthTypes,
};
use tiforth_sql_push::host_run::{self, NativeInput, NativeRead, StatementRound};
use tiforth_types::{
    statement::RenderedCondition, DecimalIntermediateLayout, LogicalField, LogicalSchema,
    PhysicalLayout, SqlKind,
};

/// The TiForth input fields of what `reader` returns: its schema and
/// result types, declared as [`input_fields_from`] declares them.
fn input_fields(reader: &dyn Executor) -> Option<Vec<LogicalField<'_>>> {
    input_fields_from(reader.schema(), reader.ret_field_types(), field_type)
}

/// The TiForth input fields of `schema`, the one place a route declares its
/// input. Every field is declared nullable, whatever the plan or the reader
/// declares: inside the fragment each operator binds the page's physical
/// validity and evaluates a NULL as SQL NULL, and a plan's NOT NULL is
/// applied only where the host receives TiForth's rows, under the route's
/// declared output (TiForth docs/requirements.md#declared-not-null-at-host-receipt).
/// A plan can declare NOT NULL on a column that carries NULL (a UNION ALL
/// over a NULL arm, as Go 455ad14a declares it too).
pub(super) fn input_fields_from<'a>(
    schema: &'a Schema,
    types: &[FieldType],
    resolve: impl Fn(&FieldType) -> Option<tiforth_types::SqlType>,
) -> Option<Vec<LogicalField<'a>>> {
    let columns = &schema.columns;
    if columns.len() != types.len() {
        return tiforth_routes::decline_as("R24", "input.column_count");
    }
    // The planner can carry one aggregate twice, once as the displayed
    // output and once for ORDER BY. Both slots retain the column identity.
    let mut first = HashMap::new();
    columns
        .iter()
        .zip(types)
        .enumerate()
        .map(|(index, (col, ty))| {
            let original = *first.entry(col.unique_id).or_insert(index);
            Some(LogicalField {
                id: tiforth_binding::input_field_id(col.unique_id, original, index)
                    .or_decline_as("R24", "input.field_id")?,
                name: &col.orig_name,
                nullable: true,
                sql_type: resolve(ty).or_decline_as("R24", "input.field_type")?,
            })
        })
        .collect()
}

#[test]
fn unsupported_input_declarations_stop_before_logical_schema() {
    use tidb_datatype::FieldTypeFlags;

    let check = |ty: &FieldType| {
        let column = Column::new(1, ty.clone());
        let schema = Schema::new(vec![column]);
        input_fields_from(&schema, std::slice::from_ref(ty), field_type).map(|fields| {
            LogicalSchema::new(&fields).unwrap();
            fields[0].nullable
        })
    };
    let mut null = FieldType::new(FieldTypeCode::Null);
    assert_eq!(tiforth_binding::wire_field(&null).code, 6);
    assert_eq!(check(&null), None);
    null.add_flags(FieldTypeFlags::NOT_NULL);
    assert_eq!(check(&null), None);
    let mut dt = FieldType::new(FieldTypeCode::Datetime);
    dt.set_decimal(7);
    assert_eq!(check(&dt), None);
    dt.set_decimal(6);
    assert_eq!(check(&dt), Some(true));
    // A NOT NULL declaration is not an input declaration: the field is
    // nullable, and only the host checks NOT NULL at receipt.
    dt.add_flags(FieldTypeFlags::NOT_NULL);
    assert_eq!(check(&dt), Some(true));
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

// The reader supplies MyDecimal cells, including hidden fractional words.
// Selection, Projection and aggregate readers must agree on their layout
// across executor boundaries. A division can carry more fractional digits
// than its declared scale through TopN and into an aggregate.
pub(super) fn page_layouts(input: LogicalSchema<'_>) -> Vec<PhysicalLayout> {
    if !input
        .fields()
        .iter()
        .any(|f| matches!(f.sql_type.kind, SqlKind::Decimal { .. }))
    {
        return input.layouts().to_vec();
    }
    input
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| match field.sql_type.kind {
            SqlKind::Decimal { .. } => {
                PhysicalLayout::DecimalIntermediate(DecimalIntermediateLayout::Words)
            }
            _ => input.layout(index),
        })
        .collect()
}

pub(super) fn page_schema(input: LogicalSchema<'_>) -> SchemaRef {
    Arc::new(ArrowSchema::new(
        (0..input.fields().len())
            .map(|index| input.arrow_field(index).expect("validated host field"))
            .collect::<Vec<_>>(),
    ))
}

/// `fields` as the logical schema a binder reads, where TiForth can declare
/// it (R24): a field TiForth cannot type or two fields with one id decline.
fn declared_input<'a>(fields: &'a [LogicalField<'a>]) -> Option<LogicalSchema<'a>> {
    match LogicalSchema::new(fields) {
        Ok(schema) => Some(schema),
        Err(tiforth_types::ErrorCode::DuplicateFieldId) => {
            tiforth_routes::decline_as("R24", "input.field_id")
        }
        Err(_) => tiforth_routes::decline_as("R24", "input.field_type"),
    }
}

/// Whether TiForth declares the child output `input_schema` with result
/// types `input_types` as a binder reads it, page layouts included (R24
/// where not): the input a member that binds no expression reads, and the
/// one the typed aggregate binding builds (`input_fields_from`).
pub(super) fn input_declared(input_schema: &Schema, input_types: &[FieldType]) -> bool {
    let Some(fields) = input_fields_from(input_schema, input_types, field_type) else {
        return false;
    };
    let Some(input) = declared_input(&fields) else {
        return false;
    };
    let layouts = page_layouts(input);
    input
        .with_layouts(&layouts)
        .ok()
        .or_decline_as("R24", "input.field_type")
        .is_some()
}

/// The output schema a route declares to the host: `schema`, the bound
/// output, with each field's nullability the plan's (`plan`, one per
/// field), whatever TiForth infers. Every route's input is nullable
/// (`input_fields_from`), so TiForth infers a nullable output over a plan
/// NOT NULL column; the host checks the plan's NOT NULL on the rows it
/// receives (TiForth docs/requirements.md#declared-not-null-at-host-receipt).
pub(super) fn with_plan_nullability(
    schema: &ArrowSchema,
    plan: impl IntoIterator<Item = bool>,
) -> ArrowSchema {
    ArrowSchema::new_with_metadata(
        schema
            .fields()
            .iter()
            .zip(plan)
            .map(|(field, nullable)| Arc::new(field.as_ref().clone().with_nullable(nullable)))
            .collect::<Vec<_>>(),
        schema.metadata().clone(),
    )
}

pub(super) struct Binding {
    /// The fragment's members, from the lowest up (#refine:#189 C1b): the
    /// lowest reads the native input, the last hands the host its rows.
    stages: Vec<FragmentStage>,
    // Built once per statement; every written page shares it.
    output_schema: SchemaRef,
    // Match EvaluatorSuite: plain column references swap their original
    // cells. Every computed output goes through the native datum writer.
    computed_outputs: Vec<bool>,
    input_layouts: Vec<PhysicalLayout>,
    statement_policy: (Arc<StatementContext>, crate::StmtContext),
    signatures: Vec<ScalarFuncSig>,
    // The correlated columns a binding for reopening reads; each build
    // resolves them to its own cells (`executor_at`).
    correlated: Option<tiforth_binding::CorrelatedSlots>,
    place: Place,
}

/// What a fragment's members stand between in their segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    /// The native input and the host: they are the segment.
    Whole,
    /// The native input, or the segment's HashJoin, and the segment's
    /// HashAgg, whose input pipes they are; or the native input and the
    /// segment's HashJoin, one of whose sides they are.
    BelowHashAgg,
    /// The segment's HashAgg, whose result pipes they are, and the host.
    AboveHashAgg,
    /// The segment's HashJoin, whose result pipes they are on its probe
    /// tasks, and the host.
    AboveHashJoin,
}

/// A member of a fragment, lowered for one execution.
struct FragmentStage {
    /// Its plan id.
    id: i32,
    operator: StageOperator,
    /// A Projection's: the workers its native ProjectionExec runs, whose
    /// charge it takes (`NativeCharge`).
    native_workers: usize,
    /// What a Projection, or a Limit that hands up other columns than it
    /// reads, hands the member above it. `None` for the segment's root, and
    /// for a Selection or another Limit, which pass their input's columns
    /// on.
    output: Option<StageOutput>,
    /// Below the segment's root: its native executor's RU v2 recording.
    meter: Option<ruv2::Ruv2NextCache>,
    /// Below the segment's root, its basic stats, when collected: the pages
    /// it hands up (#17).
    stats: Option<Arc<super::tiforth_route_stats::SegmentStats>>,
}

struct StageOutput {
    declared: MemberOutput,
    /// The meta of its native executor, whose chunks the native member
    /// above it takes.
    meta: ExecutorMeta,
}

enum StageOperator {
    Selection {
        predicate: Vec<BoundExpression>,
        batched: bool,
    },
    /// OFFSET and count: the fragment runs one task and stops reading once
    /// it is satisfied.
    Limit {
        offset: u64,
        count: u64,
        columns: LimitColumns,
    },
    Projection {
        outputs: Vec<(String, BoundExpression)>,
        requirements: FunctionRequirements,
        output_effect_order: OutputEffectOrder,
    },
}

impl StageOperator {
    const fn name(&self) -> &'static str {
        match self {
            Self::Selection { .. } => "selection",
            Self::Limit { .. } => "limit",
            Self::Projection { .. } => "projection",
        }
    }

    /// The Go executor type of the native operator it stands for.
    const fn native_type(&self) -> &'static str {
        match self {
            Self::Selection { .. } => "*executor.SelectionExec",
            Self::Limit { .. } => "*executor.LimitExec",
            Self::Projection { .. } => "*executor.ProjectionExec",
        }
    }

    /// Whether the push route can run it.
    fn can_push(&self) -> bool {
        match self {
            Self::Selection { .. } => !self.may_report(),
            Self::Limit { .. } => true,
            Self::Projection {
                outputs,
                requirements,
                ..
            } => pushes_outputs(outputs, requirements),
        }
    }

    /// Whether an expression it evaluates may report a condition.
    fn may_report(&self) -> bool {
        match self {
            Self::Selection { predicate, .. } => predicate.iter().any(BoundExpression::may_report),
            Self::Limit { .. } => false,
            Self::Projection { outputs, .. } => outputs.iter().any(|(_, e)| e.may_report()),
        }
    }
}

impl FragmentStage {
    fn new(id: i32, operator: StageOperator) -> Self {
        Self {
            id,
            operator,
            native_workers: 0,
            output: None,
            meter: None,
            stats: None,
        }
    }

    fn is_selection(&self) -> bool {
        matches!(self.operator, StageOperator::Selection { .. })
    }

    fn is_projection(&self) -> bool {
        matches!(self.operator, StageOperator::Projection { .. })
    }
}

/// The columns of its input a Limit hands up, in its output's order; `None`
/// where they are its input's own, in their order.
pub(super) type LimitColumns = Option<Arc<[usize]>>;

/// The columns a Limit of the plan schema `output` hands up of its child's,
/// `input`, resolved as the native LimitExec resolves them: a plan can
/// prune a column only the Limit's child reads by the Limit's schema alone.
/// `None` where `input` lacks one, which the native LimitExec fails on.
pub(super) fn limit_columns(output: &Schema, input: &Schema) -> Option<LimitColumns> {
    let columns = input.columns_indices(&output.columns)?;
    let own = columns.iter().copied().eq(0..input.len());
    Some((!own).then(|| columns.into()))
}

/// The pipe in front of a Limit's that hands up other `columns` than its
/// input's: the rows a page carries do not depend on them.
fn limit_columns_pipe(columns: LimitColumns) -> Option<SharedPipeOp<TiForthTypes>> {
    let columns = columns?;
    Some(Arc::new(SlotProjection::<TiForthTypes>::select(
        columns.iter().copied().collect(),
    )))
}

/// The output a fragment member hands the member above it, as TiForth
/// declares it inside the fragment (#refine:#189 C1b; survey 4.2 step 2c):
/// per output the field id (the plan column's, as `input_fields_from` makes
/// it), its name and declared SQL type (the binder checks a column against
/// its plan declaration, `tiforth_binding::slot`), its physical layout, and
/// whether it is computed rather than a native input cell passed through.
/// Every field is nullable: the member above sees physical validity.
#[derive(Clone, Debug)]
pub(super) struct MemberOutput {
    fields: Vec<(u64, String, tiforth_types::SqlType)>,
    layouts: Vec<PhysicalLayout>,
    computed: Vec<bool>,
}

impl MemberOutput {
    pub(super) fn layouts(&self) -> &[PhysicalLayout] {
        &self.layouts
    }

    pub(super) fn logical_fields(&self) -> Vec<LogicalField<'_>> {
        self.fields
            .iter()
            .map(|(id, name, sql_type)| LogicalField {
                id: *id,
                name,
                sql_type: *sql_type,
                nullable: true,
            })
            .collect()
    }

    /// Whether an aggregate's result pages, of `result`, become these pages
    /// (`members::ResultPages`): a column's layout is this output's, or a
    /// DECIMAL's, which becomes words.
    pub(super) fn reads(&self, result: &ArrowSchema) -> bool {
        let fields = self.logical_fields();
        let Some(pages) = LogicalSchema::new(&fields)
            .ok()
            .and_then(|schema| schema.with_layouts(&self.layouts).ok())
            .map(page_schema)
        else {
            return false;
        };
        pages.fields().len() == result.fields().len()
            && pages.fields().iter().zip(result.fields()).zip(&fields).all(
                |((page, result), field)| {
                    matches!(field.sql_type.kind, SqlKind::Decimal { .. })
                        || page.data_type() == result.data_type()
                },
            )
    }

    /// What a Limit over it that hands up `columns` hands the member above:
    /// `output` is the Limit's schema.
    pub(super) fn limited(&self, columns: &[usize], output: &Schema) -> Option<Self> {
        let mut first = HashMap::new();
        let fields = output
            .columns
            .iter()
            .zip(columns)
            .enumerate()
            .map(|(index, (column, &at))| {
                let original = *first.entry(column.unique_id).or_insert(index);
                let id = tiforth_binding::input_field_id(column.unique_id, original, index)?;
                let (_, name, sql_type) = self.fields.get(at)?;
                Some((id, name.clone(), *sql_type))
            })
            .collect::<Option<Vec<_>>>()?;
        // No layouts at all are the default ones.
        let layout = |&at: &usize| self.layouts.get(at).copied().unwrap_or_default();
        Some(Self {
            fields,
            layouts: columns.iter().map(layout).collect(),
            computed: columns
                .iter()
                .map(|&at| self.computed.get(at).copied())
                .collect::<Option<_>>()?,
        })
    }

    /// The native child output `schema`, with result types `types`, as a
    /// member over it reads it; `None` where TiForth cannot declare it.
    pub(super) fn of_input(schema: &Schema, types: &[FieldType]) -> Option<Self> {
        let fields = input_fields_from(schema, types, field_type)?;
        let layouts = page_layouts(LogicalSchema::new(&fields).ok()?);
        Some(Self {
            computed: vec![false; fields.len()],
            fields: fields
                .iter()
                .map(|field| (field.id, field.name.to_owned(), field.sql_type))
                .collect(),
            layouts,
        })
    }
}

/// What a segment its plan keeps holds of a Projection's or a Selection's
/// [`Binding`] for every execution of the plan (#refine:#189): no statement
/// and no execution state. The outer-row columns and the parameters its
/// expressions read are slots each execution supplies the values of (D1).
pub(super) struct PlannedBinding {
    requirements: FunctionRequirements,
    operator: PlannedOperator,
    output_schema: SchemaRef,
    computed_outputs: Vec<bool>,
    input_layouts: Vec<PhysicalLayout>,
    signatures: Vec<ScalarFuncSig>,
    output_effect_order: OutputEffectOrder,
    correlated: Option<tiforth_binding::CorrelatedSlots>,
    parameters: tiforth_binding::ParameterSlots,
    /// A Projection's: the output it hands the member above it, as the cut
    /// declared it (`declare_output`); `None` where it cannot be declared.
    declared_output: Option<MemberOutput>,
}

enum PlannedOperator {
    Projection {
        outputs: Vec<(String, BoundExpression)>,
    },
    Selection {
        predicate: Vec<BoundExpression>,
        batched: bool,
    },
}

/// Whether the push route can run a Projection of `outputs`.
fn pushes_outputs(
    outputs: &[(String, BoundExpression)],
    requirements: &FunctionRequirements,
) -> bool {
    requirements.services().is_empty()
        && !requirements.may_suspend()
        && outputs
            .iter()
            .all(|(_, expr)| expr.references_column() && !expr.may_report())
}

impl PlannedBinding {
    /// Whether a fragment of it can open again for each outer row, task or
    /// iteration: it depends on no session effect and never suspends.
    pub(super) fn can_reopen(&self) -> bool {
        reopenable(&self.requirements)
    }

    /// Whether TiForth runs it on its first task only: a call of it asks for
    /// a host service (`Projection::requires_ordered_lane`,
    /// `Binding::projection_config`), be it a session effect or not.
    pub(super) fn on_one_task(&self) -> bool {
        !self.requirements.services().is_empty()
    }

    /// As [`StageOperator::can_push`].
    fn can_push(&self) -> bool {
        match &self.operator {
            PlannedOperator::Selection { .. } => !self.may_report(),
            PlannedOperator::Projection { outputs } => pushes_outputs(outputs, &self.requirements),
        }
    }

    /// Whether an expression it evaluates may report a condition (a warning
    /// or an error) as it evaluates a row.
    pub(super) fn may_report(&self) -> bool {
        match &self.operator {
            PlannedOperator::Projection { outputs } => outputs
                .iter()
                .any(|(_, expression)| expression.may_report()),
            PlannedOperator::Selection { predicate, .. } => {
                predicate.iter().any(BoundExpression::may_report)
            }
        }
    }

    /// Declares the output this Projection of `plan` hands the member above
    /// it: its outputs as the plan declares them, in the layouts TiForth
    /// computes them in. `None` where an output's bound type is not its
    /// declared one (a working form): the member above could not bind over
    /// it.
    pub(super) fn declare_output(&mut self, plan: &PhysicalPlan) -> Option<MemberOutput> {
        self.declared_output = self.output_declaration(plan);
        self.declared_output.clone()
    }

    fn output_declaration(&self, plan: &PhysicalPlan) -> Option<MemberOutput> {
        let PlannedOperator::Projection { outputs } = &self.operator else {
            return None;
        };
        let schema = plan.schema()?;
        if schema.columns.len() != outputs.len() {
            return None;
        }
        let mut first = HashMap::new();
        let mut declared = MemberOutput {
            fields: Vec::with_capacity(outputs.len()),
            layouts: Vec::with_capacity(outputs.len()),
            computed: self.computed_outputs.clone(),
        };
        for (index, (column, (name, bound))) in schema.columns.iter().zip(outputs).enumerate() {
            let original = *first.entry(column.unique_id).or_insert(index);
            let id = tiforth_binding::input_field_id(column.unique_id, original, index)?;
            let sql_type = field_type(column.ret_type.as_ref()?)?;
            if bound.result_type().sql_type != sql_type {
                return None;
            }
            // The name its pages carry, which an aggregate over it checks.
            declared.fields.push((id, name.clone(), sql_type));
            declared.layouts.push(bound.physical_layout());
        }
        Some(declared)
    }

    /// The slots it reads: those a member bound over it in its segment starts
    /// from.
    pub(super) fn slots(&self) -> RuntimeSlots {
        RuntimeSlots {
            correlated: self.correlated.clone(),
            parameters: self.parameters.clone(),
        }
    }

    /// The bound operator, each expression in the evaluation mode the session
    /// gives `plan`'s (D2: the vectorized switch is read for each execution);
    /// as bound when no plan is given.
    fn stage_operator(
        &self,
        plan: Option<(&PhysicalPlan, &crate::StmtContext)>,
    ) -> Result<StageOperator, DriverError> {
        let projection = |outputs| StageOperator::Projection {
            outputs,
            requirements: self.requirements.clone(),
            output_effect_order: self.output_effect_order,
        };
        Ok(match (&self.operator, plan) {
            (PlannedOperator::Projection { outputs }, None) => projection(outputs.clone()),
            (PlannedOperator::Selection { predicate, batched }, None) => StageOperator::Selection {
                predicate: predicate.clone(),
                batched: *batched,
            },
            (
                PlannedOperator::Projection { outputs },
                Some((PhysicalPlan::Projection(plan), ctx)),
            ) => {
                let vectorizable = tidb_expr::evaluator::vectorizable(&plan.exprs);
                projection(
                    outputs
                        .iter()
                        .zip(&plan.exprs)
                        .map(|((name, bound), expr)| {
                            let mode = projection_mode(ctx, vectorizable, expr);
                            (name.clone(), bound.clone().with_evaluation_mode(mode))
                        })
                        .collect(),
                )
            }
            (
                PlannedOperator::Selection { predicate, batched },
                Some((PhysicalPlan::Selection(selection), ctx)),
            ) => {
                let mode = selection_mode(ctx, &selection.conditions);
                StageOperator::Selection {
                    predicate: predicate
                        .iter()
                        .map(|bound| bound.clone().with_evaluation_mode(mode))
                        .collect(),
                    batched: *batched,
                }
            }
            _ => {
                return Err(DriverError::from(ExecError::internal(
                    "a TiForth segment member is not the plan node it was bound for",
                )))
            }
        })
    }

    /// This binding alone, as bound, for an execution of `ctx`'s statement.
    fn with_statement(&self, ctx: &crate::StmtContext) -> Result<Binding, DriverError> {
        Ok(Binding {
            stages: vec![FragmentStage::new(0, self.stage_operator(None)?)],
            output_schema: self.output_schema.clone(),
            computed_outputs: self.computed_outputs.clone(),
            input_layouts: self.input_layouts.clone(),
            statement_policy: (statement_context(ctx)?, ctx.clone()),
            signatures: self.signatures.clone(),
            correlated: self.correlated.clone(),
            place: Place::Whole,
        })
    }
}

/// A fragment segment's member: its plan node and its binding, none for a
/// Limit.
pub(super) type FragmentMember<'a> = (&'a PhysicalPlan, Option<&'a PlannedBinding>);

/// The binding of a fragment's `members`, root first, lowered for an
/// execution of `ctx`'s statement over its input `input`, with the meta of
/// its output. The lowest member reads `input`; each other one the declared
/// output of the member below it. `native_workers`: the workers the native
/// ProjectionExec at a member runs. `place`: where the fragment stands in
/// its segment.
pub(super) fn fragment_binding(
    members: &[FragmentMember<'_>],
    input: &dyn Executor,
    ctx: &crate::StmtContext,
    native_workers: impl Fn(&PhysicalPlan) -> usize,
    place: Place,
) -> Result<(Binding, ExecutorMeta), DriverError> {
    let internal = |message: &str| DriverError::from(ExecError::internal(message.to_owned()));
    let (root, _) = members
        .first()
        .copied()
        .ok_or_else(|| internal("an empty TiForth segment"))?;
    let mut stages: Vec<FragmentStage> = Vec::with_capacity(members.len());
    let mut signatures = Vec::new();
    for (plan, planned) in members.iter().rev() {
        let operator = match (plan, planned) {
            (PhysicalPlan::Limit(limit), None) => {
                let schema = super::tiforth_segments::executor_schema(plan)?;
                let columns = if stages.is_empty() {
                    limit_columns(&schema, input.schema())
                } else {
                    let child = super::tiforth_segments::executor_schema(only_child(plan)?)?;
                    limit_columns(&schema, &child)
                };
                StageOperator::Limit {
                    offset: limit.offset,
                    count: limit.count,
                    columns: columns.ok_or_else(|| {
                        internal("a TiForth Limit hands up a column its input lacks")
                    })?,
                }
            }
            (_, Some(planned)) => {
                signatures.extend_from_slice(&planned.signatures);
                planned.stage_operator(Some((plan, ctx)))?
            }
            (_, None) => return Err(internal("a TiForth fragment member has no binding")),
        };
        let below_root = place == Place::BelowHashAgg || stages.len() + 1 < members.len();
        let output = match (plan, planned) {
            (PhysicalPlan::Projection(_), Some(planned)) if below_root => Some(StageOutput {
                declared: planned.declared_output.clone().ok_or_else(|| {
                    internal("a TiForth fragment member below another declared no output")
                })?,
                meta: meta(ctx, plan, plan_schema(plan)?),
            }),
            (PhysicalPlan::Limit(limit), None) if below_root => match &operator {
                StageOperator::Limit {
                    columns: Some(columns),
                    ..
                } => {
                    let schema = super::tiforth_segments::executor_schema(plan)?;
                    let below = stages.iter().rev().find_map(|stage| stage.output.as_ref());
                    let declared = match below {
                        Some(below) => below.declared.limited(columns, &schema),
                        None => MemberOutput::of_input(input.schema(), input.ret_field_types())
                            .and_then(|input| input.limited(columns, &schema)),
                    };
                    Some(StageOutput {
                        declared: declared.ok_or_else(|| {
                            internal("a TiForth fragment member below another declared no output")
                        })?,
                        meta: limit_meta(ctx, plan, limit.count, schema),
                    })
                }
                _ => None,
            },
            _ => None,
        };
        stages.push(FragmentStage {
            native_workers: match plan {
                PhysicalPlan::Projection(_) => native_workers(plan),
                _ => 0,
            },
            output,
            meter: below_root
                .then(|| ruv2::Ruv2NextCache::new(operator.native_type(), ctx.ruv2_metrics()))
                .flatten(),
            ..FragmentStage::new(plan.id(), operator)
        });
    }
    // The fragment reads the native input as its lowest member was bound over
    // it, and hands up the output of its top bound one: a Limit, which binds
    // nothing, passes its input's columns on. A bound member above the lowest
    // Limit read the columns that Limit hands up, not the native input's.
    let top = members.iter().find_map(|(_, planned)| *planned);
    let lowest = members.last().and_then(|(_, planned)| *planned);
    let declared = |error| diagnostic(&ctx.statement_memory(), format!("{error:?}"));
    let fields = input_fields(input)
        .ok_or_else(|| internal("a TiForth fragment input has no TiForth fields"))?;
    let schema = LogicalSchema::new(&fields).map_err(declared)?;
    let input_layouts = lowest.map_or_else(
        || page_layouts(schema),
        |lowest| lowest.input_layouts.clone(),
    );
    let (mut output_schema, mut computed_outputs) = match top {
        Some(top) => (top.output_schema.clone(), top.computed_outputs.clone()),
        None => {
            let output = page_schema(schema.with_layouts(&input_layouts).map_err(declared)?);
            (
                Arc::new(with_plan_nullability(
                    &output,
                    input.ret_field_types().iter().map(nullable),
                )),
                vec![false; fields.len()],
            )
        }
    };
    // Each Limit above that member hands up its own columns.
    let limits = stages
        .iter()
        .rposition(|stage| !matches!(stage.operator, StageOperator::Limit { .. }))
        .map_or(0, |at| at + 1);
    for stage in &stages[limits..] {
        if let StageOperator::Limit {
            columns: Some(columns),
            ..
        } = &stage.operator
        {
            let schema = output_schema.project(columns);
            output_schema = Arc::new(schema.map_err(|error| internal(&error.to_string()))?);
            computed_outputs = columns.iter().map(|&at| computed_outputs[at]).collect();
        }
    }
    let binding = Binding {
        stages,
        output_schema,
        computed_outputs,
        input_layouts,
        statement_policy: (statement_context(ctx)?, ctx.clone()),
        signatures,
        correlated: top.and_then(|top| top.correlated.clone()),
        place,
    };
    let output = match root {
        PhysicalPlan::Projection(_) => plan_schema(root)?,
        // Over a Projection: its schema, not the native input's.
        _ if binding.stages.iter().any(FragmentStage::is_projection) => {
            super::tiforth_segments::executor_schema(root)?
        }
        _ => unary_schema(root, input),
    };
    Ok((binding, meta(ctx, root, output)))
}

/// The meta of the native LimitExec of `plan`, of `count` rows and the
/// output `schema`, as `build_limit` makes it: its init cap is its count, at
/// most a chunk.
fn limit_meta(
    ctx: &crate::StmtContext,
    plan: &PhysicalPlan,
    count: u64,
    schema: Schema,
) -> ExecutorMeta {
    let max_chunk_size = ctx.executor_chunk_sizes().1;
    let init_cap = count.min(max_chunk_size as u64) as usize;
    ExecutorMeta::new(schema, i64::from(plan.id()), init_cap, max_chunk_size)
        .with_alloc_pool(ctx.chunk_allocator())
}

/// This execution's values of the parameters a fragment's `members` read,
/// root first: the slots of its top bound member, bound over each bound
/// member's expressions from the lowest up.
pub(super) fn fragment_parameters(
    members: &[FragmentMember<'_>],
    statement: &crate::StatementMemory,
) -> Result<Vec<tiforth_functions::scalar::Scalar<'static>>, ExecError> {
    let Some(top) = members.iter().find_map(|(_, binding)| *binding) else {
        return Ok(Vec::new());
    };
    let sources = members
        .iter()
        .rev()
        .filter(|(_, binding)| binding.is_some())
        .map(|(plan, _)| plan_expressions(plan).unwrap_or_default())
        .collect::<Vec<_>>();
    top.parameters
        .values(&sources)
        .map_err(|error| diagnostic(statement, error))
}

/// How an executor runs a fragment opened again while its ancestor runs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FragmentReopen {
    /// An Apply's inner side: each open reads the outer row's values.
    ApplyInner,
    /// A recursive CTE's entry: each iteration reopens it over the retained
    /// read of the previous iteration's rows.
    CteRecursive,
}

/// The executor of a fragment segment, its `members` root first, over
/// `child`, its built native input, for an execution of `ctx`'s statement
/// (#refine:#189). A Projection over a Selection, or over a Limit without
/// OFFSET over a Selection, over a TiKV reader the fragment can read
/// directly runs the push route when the statement's policy takes it
/// (`push`) and nothing reopens it; `lowest_edge` is the Selection's edge,
/// on which it builds its second reader. A fragment with a Limit runs one
/// task. Records the segment's route receipt.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_fragment(
    members: &[FragmentMember<'_>],
    mut child: Box<dyn Executor>,
    reopen: Option<FragmentReopen>,
    push: bool,
    chain_cut: Option<&'static str>,
    lowest_edge: RouteEdge,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
) -> Result<Box<dyn Executor>, DriverError> {
    let root = members
        .first()
        .map(|(plan, _)| *plan)
        .ok_or_else(|| DriverError::from(ExecError::internal("an empty TiForth segment")))?;
    let lowest = members.last().map_or(root, |(plan, _)| *plan);
    let input_id = only_child(lowest)?.id();
    // A recursive CTE's entry is serial: the cut took it so.
    let recursive = reopen == Some(FragmentReopen::CteRecursive);
    let max_chunk_size = ctx.executor_chunk_sizes().1;
    let native_workers = |plan: &PhysicalPlan| {
        if recursive {
            0
        } else {
            super::native_projection_workers(plan, max_chunk_size, ctx, state)
        }
    };
    let (mut binding, output) =
        fragment_binding(members, child.as_ref(), ctx, native_workers, Place::Whole)?;
    let parameters = fragment_parameters(members, &ctx.statement_memory())?;
    let folded: Vec<&PhysicalPlan> = members.iter().skip(1).map(|(plan, _)| *plan).collect();
    let boundary = Arc::<Boundary>::default();
    // The push route's Limit counts rows from the first: no OFFSET.
    let push_limit = match members {
        [(PhysicalPlan::Projection(_), _), (PhysicalPlan::Selection(_), _)] => Some(None),
        [(PhysicalPlan::Projection(_), _), (limit @ PhysicalPlan::Limit(physical), _), (PhysicalPlan::Selection(_), _)]
            if physical.offset == 0 =>
        {
            usize::try_from(physical.count)
                .ok()
                .and_then(NonZeroUsize::new)
                .map(|rows| Some((limit.id(), rows)))
        }
        _ => None,
    };
    if let (Some(push_limit), Some((selection, _))) = (push_limit, members.last()) {
        let push = push
            && reopen.is_none()
            && binding.correlated.is_none()
            && parameters.is_empty()
            && !ctx.is_prepared_execution()
            && binding.can_push();
        if let Some(first) = push
            .then(|| push_reader(selection, child.as_mut()))
            .flatten()
        {
            let unordered_full_scan = push_limit.is_none() && first.tiforth_full_handle_scan();
            let native_workers =
                super::native_projection_workers(root, output.max_chunk_size(), ctx, state);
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
            let split_range = matches!(
                std::env::var("TIFORTH_EXPERIMENT_SQL_SINGLE_RANGE").as_deref(),
                Ok("off")
            );
            let second = if unordered_full_scan && split_range {
                let reader_plan = only_child(selection)?;
                let reader_edge = child_edge(
                    selection,
                    reader_plan,
                    Role::RouteReader,
                    lowest_edge,
                    RouteSet::EMPTY,
                );
                let mut other = build_with_state(reader_plan, catalog, ctx, state, reader_edge)?;
                let same_scan = other
                    .union_scan_reader()
                    .and_then(|r| r.downcast_ref())
                    .is_some_and(|r| first.same_tiforth_full_scan(r));
                same_scan.then_some(other)
            } else {
                None
            };
            let mut executor = tiforth_sql_push::executor(
                binding,
                child,
                second,
                dop,
                ordered,
                native_workers,
                output,
                ctx,
                input_id,
                root.id(),
                push_limit,
                &boundary,
            );
            let selection_stats = state.segment_stats(selection.id());
            let limit_stats = push_limit.and_then(|(limit, _)| state.segment_stats(limit));
            executor.cover(selection_stats.clone(), limit_stats.clone());
            let executor = super::tiforth_route_stats::RouteStats::default()
                .segment(selection_stats)
                .segment(limit_stats)
                .projection_concurrency(state, root.id(), native_workers)
                .boundary(state, &ctx.statement_memory(), root.id(), &boundary)
                .wrap(executor);
            state.decisions.delegated(root, &folded);
            if let Some(cause) = chain_cut {
                state.decisions.segment_cut(root, cause);
            }
            let mut checked = checked_executor_with_stats(
                executor,
                ctx.statement_memory(),
                state.covered_stats(root.id()),
                state
                    .decisions
                    .take(root, &ctx.statement_memory(), state.route_policy.enabled),
            );
            checked.host_parity_plan_id = i64::from(root.id());
            return Ok(checked);
        }
    }
    let covered = binding.cover(|id| state.segment_stats(id));
    let mut route = super::tiforth_route_stats::RouteStats::default();
    for stats in covered {
        route = route.segment(Some(stats));
    }
    for stage in binding.stages.iter().filter(|stage| stage.is_projection()) {
        route = route.projection_concurrency(state, stage.id, stage.native_workers);
    }
    let executor = if recursive {
        binding.retained_executor(
            child,
            output,
            ctx.statement_memory(),
            input_id,
            root.id(),
            parameters,
            &boundary,
        )
    } else {
        let tasks = binding.pull_tasks(child.as_ref(), ctx)?;
        binding.executor_at(
            child,
            output,
            ctx.statement_memory(),
            input_id,
            root.id(),
            tasks,
            parameters,
            &boundary,
            &members.iter().map(|(plan, _)| *plan).collect::<Vec<_>>(),
        )?
    };
    let executor = route
        .boundary(state, &ctx.statement_memory(), root.id(), &boundary)
        .wrap(executor);
    state.decisions.delegated(root, &folded);
    if let Some(cause) = chain_cut {
        state.decisions.segment_cut(root, cause);
    }
    Ok(state.meter(root, executor, ctx.statement_memory()))
}

impl std::fmt::Debug for PlannedBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut binding = f.debug_struct("PlannedBinding");
        match &self.operator {
            PlannedOperator::Projection { outputs } => binding.field(
                "outputs",
                &outputs.iter().map(|(name, _)| name).collect::<Vec<_>>(),
            ),
            PlannedOperator::Selection { predicate, batched } => binding
                .field("predicates", &predicate.len())
                .field("batched", batched),
        };
        binding
            .field("output_schema", &self.output_schema)
            .field("computed_outputs", &self.computed_outputs)
            .field("input_layouts", &self.input_layouts.len())
            .field("signatures", &self.signatures)
            .field(
                "output_major",
                &(self.output_effect_order == OutputEffectOrder::OutputMajor),
            )
            .field("reopenable", &reopenable(&self.requirements))
            .field("correlated", &self.correlated)
            .field("parameters", &self.parameters)
            .finish()
    }
}

/// Whether a binding with `requirements` can open again: it depends on no
/// session effect and never suspends.
fn reopenable(requirements: &FunctionRequirements) -> bool {
    requirements.session_effect() == SessionEffect::Independent && !requirements.may_suspend()
}

/// The runtime slots a binding made for a plan starts from (#refine:#189
/// D1): those of the members of its segment bound below it, which run with
/// it in one fragment and read one set of runtime inputs; the outer-row
/// columns only where an Apply's inner side reopens it.
#[derive(Clone, Default)]
pub(super) struct RuntimeSlots {
    pub(super) correlated: Option<tiforth_binding::CorrelatedSlots>,
    pub(super) parameters: tiforth_binding::ParameterSlots,
}

/// The Projection `plan` bound for a segment its plan keeps, over its child
/// output: the child's plan schema `input_schema` and result types
/// `input_types` (`input_fields_from`). The expressions are the native
/// projection's, resolved against that schema; they keep their parameter
/// markers, and each parameter and deferred constant binds as a runtime
/// input in `slots` (D1). The binding keeps no statement. Names and SQL text
/// do not select a route.
pub(super) fn plan_projection(
    plan: &PhysicalPlan,
    input_schema: &Schema,
    input_types: &[FieldType],
    expressions: &mut [Expression],
    output: &ExecutorMeta,
    ctx: &crate::StmtContext,
    mut slots: RuntimeSlots,
    declared: Option<&MemberOutput>,
) -> Result<Option<PlannedBinding>, DriverError> {
    if !page_context(ctx) {
        return Ok(None);
    }
    // Over the member below it in its fragment, its input is that member's
    // declared output (C1b); else the child's output as natively read.
    // `input_fields_from` notes its own declining check.
    let fields = match declared {
        Some(declared) => declared.logical_fields(),
        None => match input_fields_from(input_schema, input_types, field_type) {
            Some(fields) => fields,
            None => return Ok(None),
        },
    };
    let Some(input) = declared_input(&fields) else {
        return Ok(None);
    };
    bind_outputs(
        plan,
        expressions,
        output,
        input,
        ctx,
        slots.correlated,
        &mut slots.parameters,
        declared,
    )
}

/// Whether TiForth can take the settings `ctx`'s statement evaluates under
/// (`statement_context`).
pub(super) fn statement_settings_valid(ctx: &crate::StmtContext) -> bool {
    statement_context(ctx).is_ok()
}

/// The TiForth session services this statement can bind.
pub(super) fn session_capabilities(
    ctx: &crate::StmtContext,
) -> tiforth_functions::scalar::SessionCapabilities {
    tiforth_sql_functions::capabilities(ctx)
}

fn check_projection_catalog_calls(expressions: &mut [Expression]) -> Result<(), DriverError> {
    tiforth_binding::plan_unplanned(expressions);
    let rejection = tiforth_binding::first_projection_rejection(expressions);
    if let Some(error) = rejection {
        sql_proof_trace!("TiForth experimental SQL Projection rejected {error}");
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

/// Records the binder's `refusal` of a delegation that stays native.
/// Binding can move a literal's bytes out of the resolved expressions, so
/// the node text comes from the untouched `plan` expressions.
fn record_fallback(
    stage: &'static str,
    mut refusal: tiforth_binding::Refusal,
    plan: Option<&[Expression]>,
) {
    if let Some(plan) = plan {
        refusal.describe_from(plan);
    }
    tiforth_routes::report_fallback(stage, refusal);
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
/// refused an expression. Binding follows the statement switch and the effective edge grants.
pub(super) fn trace_fallback(stage: &str, refusal: &tiforth_binding::Refusal) {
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
                        f.pb_code().as_str_name(),
                        slot,
                        ty.kind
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
    ctx: &crate::StmtContext,
    correlated: Option<tiforth_binding::CorrelatedSlots>,
    parameters: &mut tiforth_binding::ParameterSlots,
    declared: Option<&MemberOutput>,
) -> Result<Option<PlannedBinding>, DriverError> {
    bind_projection_traced(
        expressions,
        physical_result_columns(plan, output.schema()),
        input,
        ctx,
        &mut false,
        plan_expressions(plan),
        correlated,
        Some(parameters),
        declared,
    )
}

/// The Projection of `expressions` over `input` with `outputs`, bound for
/// this statement, its expressions' parameters bound as the literals they
/// hold.
fn bind_projection(
    expressions: &mut [Expression],
    outputs: Vec<(String, FieldType)>,
    input: LogicalSchema<'_>,
    ctx: &crate::StmtContext,
    moved_bytes: &mut bool,
) -> Result<Option<Binding>, DriverError> {
    let Some(planned) = bind_projection_traced(
        expressions,
        outputs,
        input,
        ctx,
        moved_bytes,
        None,
        None,
        None,
        None,
    )?
    else {
        return Ok(None);
    };
    Ok(Some(planned.with_statement(ctx)?))
}

#[allow(clippy::too_many_arguments)]
fn bind_projection_traced(
    expressions: &mut [Expression],
    outputs: Vec<(String, FieldType)>,
    input: LogicalSchema<'_>,
    ctx: &crate::StmtContext,
    moved_bytes: &mut bool,
    plan: Option<&[Expression]>,
    mut correlated: Option<tiforth_binding::CorrelatedSlots>,
    mut parameters: Option<&mut tiforth_binding::ParameterSlots>,
    declared: Option<&MemberOutput>,
) -> Result<Option<PlannedBinding>, DriverError> {
    // The host planner also represents column reordering and duplication as
    // a physical Projection. Bind those expressions against the same input.
    if expressions.is_empty() {
        tiforth_routes::note("projection.no_expressions");
        return Ok(None);
    }
    if expressions.len() != outputs.len() {
        tiforth_routes::note("projection.output_count");
        return Ok(None);
    }
    // Native EvaluatorSuite chooses the order of whole output columns
    // independently of the setting that chooses each expression's kernel.
    let output_effect_order = if tidb_expr::evaluator::vectorizable(expressions) {
        OutputEffectOrder::OutputMajor
    } else {
        OutputEffectOrder::RowMajor
    };
    let input_layouts =
        declared.map_or_else(|| page_layouts(input), |declared| declared.layouts.clone());
    let Some(input) = input
        .with_layouts(&input_layouts)
        .ok()
        .or_decline_as("R24", "input.field_type")
    else {
        return Ok(None);
    };
    tiforth_sql_functions::install();
    let capabilities = tiforth_sql_functions::capabilities(ctx);
    let Ok((bound, requirements)) = (match (parameters.as_deref_mut(), correlated.as_mut()) {
        (Some(parameters), correlated) => tiforth_binding::attach_projection_planned(
            expressions,
            input,
            moved_bytes,
            capabilities,
            correlated,
            parameters,
        ),
        (None, Some(bindings)) => tiforth_binding::attach_projection_reopened(
            expressions,
            input,
            moved_bytes,
            capabilities,
            bindings,
        ),
        (None, None) => {
            tiforth_binding::attach_projection(expressions, input, moved_bytes, capabilities)
        }
    })
    .map_err(|refusal| {
        tiforth_routes::note_refusal("projection", &refusal);
        record_fallback("Projection", refusal, plan)
    }) else {
        return Ok(None);
    };
    let vectorizable = output_effect_order == OutputEffectOrder::OutputMajor;
    let output_nullable: Vec<_> = outputs.iter().map(|(_, field)| nullable(field)).collect();
    let Ok(outputs) = outputs
        .into_iter()
        .zip(expressions.iter().zip(bound))
        .enumerate()
        .map(|(index, ((name, native), (expr, bound)))| {
            let mode = projection_mode(ctx, vectorizable, expr);
            tiforth_binding::compatible_output(index, expr, &bound, &native)
                .map(|()| (name, bound.with_evaluation_mode(mode)))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|refusal| {
            tiforth_routes::note_refusal("projection.output", &refusal);
            record_fallback("Projection", refusal, plan)
        })
    else {
        return Ok(None);
    };
    // An output layout TiForth cannot declare as an Arrow field.
    let Some(output_schema) = Projection::<TiForthTypes>::bound_output_schema(&outputs)
        .ok()
        .or_decline_as("R28", "projection.output.result_incompatible")
    else {
        return Ok(None);
    };
    let output_schema = with_plan_nullability(&output_schema, output_nullable);
    Ok(Some(PlannedBinding {
        requirements,
        operator: PlannedOperator::Projection { outputs },
        output_schema: Arc::new(output_schema),
        computed_outputs: expressions
            .iter()
            .map(|expr| match (expr, declared) {
                (Expression::Column(_), None) => false,
                // A column of the member below: native cells where that one
                // passed them through.
                (Expression::Column(column), Some(declared)) => usize::try_from(column.index)
                    .ok()
                    .and_then(|at| declared.computed.get(at).copied())
                    .unwrap_or(true),
                _ => true,
            })
            .collect(),
        input_layouts,
        signatures: trace_signatures(expressions),
        output_effect_order,
        correlated,
        parameters: parameters.as_deref().cloned().unwrap_or_default(),
        declared_output: None,
    }))
}

fn push_reader<'a>(
    plan: &PhysicalPlan,
    child: &'a mut dyn Executor,
) -> Option<&'a mut crate::table_reader::TableReaderExecutor> {
    if !reads_pushable_scan(plan) {
        return None;
    }
    let native = child
        .union_scan_reader()?
        .downcast_mut::<crate::table_reader::TableReaderExecutor>()?;
    native.supports_tiforth_input().then_some(native)
}

/// Whether the push route can read the reader below `plan` directly.
fn reads_pushable_scan(plan: &PhysicalPlan) -> bool {
    let scan = || {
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
        let table = scan.table.as_ref()?.read();
        Some(
            reader.store_type == tidb_kv::store_type::StoreType::TiKv
                && !scan.is_partition
                && scan.dynamic_partition_access.is_none()
                && scan.group_by_col_idxs.is_empty()
                && !table.pk_is_handle
                && !table.is_common_handle,
        )
    };
    scan().unwrap_or(false)
}

/// Whether [`lower_fragment`] pushes `limit`, a Limit between a Projection
/// and `selection`, each with its binding: the push route counts a Limit's
/// rows across its tasks, where a pulled fragment runs one.
pub(super) fn pushes_limit(
    projection: &PlannedBinding,
    limit: &PhysicalPlan,
    selection: &PlannedBinding,
    ctx: &crate::StmtContext,
) -> bool {
    let PhysicalPlan::Limit(physical) = limit else {
        return false;
    };
    physical.offset == 0
        && physical.count > 0
        && !ctx.is_prepared_execution()
        && projection.can_push()
        && selection.can_push()
        && only_child(limit).is_ok_and(reads_pushable_scan)
}

/// The routes run as many tasks as the native executor they replace has
/// workers (#refine:#49 B2 PR3), so they are taken at any executor and
/// projection concurrency. A pull fragment does not detach: the server
/// uses its ordinary materialized cursor while the prepared statement
/// account is live. The native reader keeps its own workers beneath it.
/// They are also taken while the statement collects runtime stats: each
/// plan id a route covers records them (`tiforth_route_stats`, #17).
fn page_context(ctx: &crate::StmtContext) -> bool {
    page_budget(ctx) && chunk_rpc()
}

/// Whether a member that binds nothing (a Limit) may read pages: the page
/// budget and chunk RPC, noting why not ([`page_context`]).
pub(super) fn page_admitted(ctx: &crate::StmtContext) -> bool {
    page_context(ctx)
}

/// Whether the statement's memory gives TiForth pages a budget.
fn page_budget(ctx: &crate::StmtContext) -> bool {
    if !ctx.statement_memory().allows_tiforth_page_budget() {
        tiforth_routes::note_as("R16", "budget.no_page_budget");
        return false;
    }
    true
}

/// Whether the TiKV client reads chunks, which a route reads its pages from.
fn chunk_rpc() -> bool {
    if !tidb_config::tikvcfg::get_global_config()
        .tikv_client
        .enable_chunk_rpc
    {
        tiforth_routes::note_as("R16", "budget.chunk_rpc_off");
        return false;
    }
    true
}

/// The Selection `plan` bound for a segment its plan keeps, over its child
/// output: the child's plan schema `input_schema` and result types
/// `input_types` (`input_fields_from`). `output` is the Selection's own
/// schema. As for [`plan_projection`], its filters keep their parameter
/// markers and bind their parameters as runtime inputs in `slots`.
pub(super) fn plan_selection(
    plan: &PhysicalPlan,
    input_schema: &Schema,
    input_types: &[FieldType],
    filters: &mut [Expression],
    output: &Schema,
    ctx: &crate::StmtContext,
    mut slots: RuntimeSlots,
    declared: Option<&MemberOutput>,
) -> Result<Option<PlannedBinding>, DriverError> {
    if !page_context(ctx) {
        return Ok(None);
    }
    if matches!(only_child(plan)?, PhysicalPlan::TableDual(_)) {
        tiforth_routes::note("selection.table_dual_child");
        return Ok(None);
    }
    // Over the member below it in its fragment: that member's declared
    // output (C1b), as for `plan_projection`.
    let fields = match declared {
        Some(declared) => declared.logical_fields(),
        None => match input_fields_from(input_schema, input_types, field_type) {
            Some(fields) => fields,
            None => return Ok(None),
        },
    };
    let Some(input) = declared_input(&fields) else {
        return Ok(None);
    };
    let input_layouts =
        declared.map_or_else(|| page_layouts(input), |declared| declared.layouts.clone());
    let Some(input) = input
        .with_layouts(&input_layouts)
        .ok()
        .or_decline_as("R24", "input.field_type")
    else {
        return Ok(None);
    };
    let batched = tidb_expr::evaluator::vectorizable(filters);
    let mode = selection_mode(ctx, filters);
    let Some(predicate) = bind_predicate(
        input_schema,
        input_types,
        filters,
        output,
        input,
        &mut false,
        plan_expressions(plan),
        slots.correlated.as_mut(),
        Some(&mut slots.parameters),
        mode,
    ) else {
        return Ok(None);
    };
    Ok(Some(PlannedBinding {
        requirements: FunctionRequirements::default(),
        operator: PlannedOperator::Selection { predicate, batched },
        // The Selection's output is its input columns, under the plan's
        // nullability (`bind_predicate` checks they are the child's).
        output_schema: Arc::new(with_plan_nullability(
            &page_schema(input),
            input_types.iter().map(nullable),
        )),
        computed_outputs: declared.map_or_else(
            || vec![false; input_types.len()],
            |declared| declared.computed.clone(),
        ),
        input_layouts,
        signatures: trace_signatures(filters),
        output_effect_order: OutputEffectOrder::RowMajor,
        correlated: slots.correlated,
        parameters: slots.parameters,
        declared_output: None,
    }))
}

/// Go 455ad14a `defaultEvaluator.run`: an output of a vectorizable list runs
/// in vector form when the session enables it and the whole tree has one.
/// Every output of a list that is not vectorizable runs by row.
fn projection_mode(
    ctx: &crate::StmtContext,
    vectorizable: bool,
    expr: &Expression,
) -> EvaluationMode {
    if vectorizable && ctx.enable_vectorized_expression() && tidb_expr::evaluator::vectorized(expr)
    {
        EvaluationMode::Vector
    } else {
        EvaluationMode::Row
    }
}

/// Go 455ad14a `SelectionExec`: a list that is not vectorizable runs
/// `EvalBool` by row. `VectorizedFilterConsiderNull` evaluates the others in
/// vector form only when the session enables it and every filter has one.
fn selection_mode(ctx: &crate::StmtContext, filters: &[Expression]) -> EvaluationMode {
    if ctx.enable_vectorized_expression()
        && tidb_expr::evaluator::vectorizable(filters)
        && filters.iter().all(tidb_expr::evaluator::vectorized)
    {
        EvaluationMode::Vector
    } else {
        EvaluationMode::Row
    }
}

/// The Selection's `filters` over `input`, the TiForth fields of its child
/// output `input_schema` and `input_types`. A Selection binds only when its
/// `output` is that child output unchanged.
fn bind_predicate(
    input_schema: &Schema,
    input_types: &[FieldType],
    filters: &mut [Expression],
    output: &Schema,
    input: LogicalSchema<'_>,
    moved_bytes: &mut bool,
    plan: Option<&[Expression]>,
    correlated: Option<&mut tiforth_binding::CorrelatedSlots>,
    parameters: Option<&mut tiforth_binding::ParameterSlots>,
    mode: EvaluationMode,
) -> Option<Vec<BoundExpression>> {
    if output
        .columns
        .iter()
        .map(|c| c.unique_id)
        .ne(input_schema.columns.iter().map(|c| c.unique_id))
        || output
            .columns
            .iter()
            .map(|c| c.ret_type.as_ref())
            .ne(input_types.iter().map(Some))
    {
        return tiforth_routes::decline("selection.output_not_input");
    }
    if filters.is_empty() {
        return tiforth_routes::decline("selection.no_conditions");
    }
    let attached = match (parameters, correlated) {
        (Some(parameters), correlated) => {
            tiforth_binding::attach_planned(filters, input, moved_bytes, correlated, parameters)
        }
        (None, Some(bindings)) => {
            tiforth_binding::attach_reopened(filters, input, moved_bytes, bindings)
        }
        (None, None) => tiforth_binding::attach(filters, input, moved_bytes),
    };
    let predicates = match attached {
        Ok(predicates) => predicates,
        Err(refusal) => {
            tiforth_routes::note_refusal("selection", &refusal);
            record_fallback("Selection", refusal, plan);
            return None;
        }
    };
    predicates
        .into_iter()
        .map(|predicate| predicate_truth(predicate).map(|truth| truth.with_evaluation_mode(mode)))
        .collect::<Result<Vec<_>, _>>()
        .or_decline("selection.predicate_truth")
}

impl Binding {
    /// The number of its stages below the segment's root.
    fn below_root(&self) -> usize {
        match self.place {
            Place::Whole | Place::AboveHashAgg | Place::AboveHashJoin => {
                self.stages.len().saturating_sub(1)
            }
            Place::BelowHashAgg => self.stages.len(),
        }
    }

    /// The output stage `at` reads: that of the Projection, or the Limit
    /// that hands up other columns than it reads, below it; `None` where it
    /// reads the native input's columns.
    fn below(&self, at: usize) -> Option<&StageOutput> {
        self.stages[..at]
            .iter()
            .rev()
            .find_map(|stage| stage.output.as_ref())
    }

    /// `run` over stage `at`'s input, as TiForth declares it: `native`, or
    /// the declared output of the member below it ([`Self::below`]).
    fn over_input<R, E: std::fmt::Display>(
        &self,
        at: usize,
        native: LogicalSchema<'_>,
        run: impl FnOnce(LogicalSchema<'_>) -> Result<R, E>,
    ) -> Result<R, String> {
        let Some(StageOutput { declared, .. }) = self.below(at) else {
            return run(native).map_err(|error| error.to_string());
        };
        let fields = declared.logical_fields();
        let input = LogicalSchema::new(&fields)
            .and_then(|schema| schema.with_layouts(&declared.layouts))
            .map_err(|error| format!("{error:?}"))?;
        run(input).map_err(|error| error.to_string())
    }

    /// The columns the one Limit of a push fragment hands up, if it has one.
    fn pushed_limit_columns(&self) -> LimitColumns {
        self.stages.iter().find_map(|stage| match &stage.operator {
            StageOperator::Limit { columns, .. } => columns.clone(),
            _ => None,
        })
    }

    /// For a segment of Limits alone, the columns of its native `input` ones
    /// each stage hands up, from the lowest: no stage computes a column, so
    /// the host hands up its own chunks' (`OwnRows`) and TiForth counts
    /// their rows.
    fn own_columns(&self, input: usize) -> Option<Vec<Vec<usize>>> {
        if self.place != Place::Whole {
            return None;
        }
        let mut below: Vec<usize> = (0..input).collect();
        self.stages
            .iter()
            .map(|stage| {
                let StageOperator::Limit { columns, .. } = &stage.operator else {
                    return None;
                };
                if let Some(columns) = columns {
                    below = columns.iter().map(|&at| below[at]).collect();
                }
                Some(below.clone())
            })
            .collect()
    }

    /// The lowest Projection stage, if any.
    fn first_projection(&self) -> Option<usize> {
        self.stages.iter().position(FragmentStage::is_projection)
    }

    /// Whether the Selection at stage `at` hands up its survivors in row
    /// order, one per handoff: under a Projection, where its predicate or
    /// one of the Projections above it may report a condition; else where
    /// its native SelectionExec is not batched.
    fn row_ordered(&self, at: usize) -> bool {
        let mut projections = self.stages[at..]
            .iter()
            .filter(|stage| stage.is_projection())
            .peekable();
        match &self.stages[at].operator {
            StageOperator::Selection { batched, .. } if projections.peek().is_none() => !batched,
            selection => {
                selection.may_report() || projections.any(|stage| stage.operator.may_report())
            }
        }
    }

    /// The Selection stage whose native SelectionExec fills its parent's
    /// chunk across its child's chunks, under the ProjectionExecs above it
    /// too (whose Next hands that chunk up as it is): the writer fills its
    /// chunk across pages as that one does. One that is not batched hands
    /// up one row per Next instead.
    fn filling_selection(&self) -> Option<usize> {
        let top = self.stages.iter().rposition(FragmentStage::is_selection)?;
        matches!(
            self.stages[top].operator,
            StageOperator::Selection { batched: true, .. }
        )
        .then_some(top)
    }

    /// The rows the members' source and then each member hand up in all, where
    /// a LIMIT above bounds what their native executors do: a Limit asks its
    /// child for the rows it still needs, a Projection for those it is asked
    /// for, a Selection for full chunks. Only a Selection and an aggregate
    /// stop at the rows asked for; over a reader, a Projection and a Limit pass
    /// on what it returned.
    fn demands(&self) -> Vec<Option<usize>> {
        let mut asked = None;
        let mut demands = vec![asked];
        for stage in self.stages.iter().rev() {
            asked = match stage.operator {
                StageOperator::Selection { .. } => None,
                StageOperator::Limit { offset, count, .. } => {
                    let [offset, count] =
                        [offset, count].map(|n| usize::try_from(n).unwrap_or(usize::MAX));
                    Some(offset.saturating_add(count.min(asked.unwrap_or(usize::MAX))))
                }
                StageOperator::Projection { .. } => asked,
            };
            demands.push(asked);
        }
        demands.reverse();
        let mut exact = self.place == Place::AboveHashAgg;
        for (demand, stage) in demands[1..].iter_mut().zip(&self.stages) {
            exact |= matches!(stage.operator, StageOperator::Selection { .. });
            *demand = demand.filter(|_| exact);
        }
        demands
    }

    /// Records the basic stats of each member below the segment's root into
    /// those `stats` gives its plan id (#17); they are returned.
    fn cover(
        &mut self,
        stats: impl Fn(i32) -> Option<Arc<super::tiforth_route_stats::SegmentStats>>,
    ) -> Vec<Arc<super::tiforth_route_stats::SegmentStats>> {
        let below_root = self.below_root();
        for stage in &mut self.stages[..below_root] {
            stage.stats = stats(stage.id);
        }
        self.stages
            .iter()
            .filter_map(|stage| stage.stats.clone())
            .collect()
    }

    /// The Selection below the Projection of a push fragment, whose members
    /// are the two, with at most a Limit between them.
    fn pushed(
        &self,
    ) -> Option<(
        &FragmentStage,
        &[BoundExpression],
        &[(String, BoundExpression)],
    )> {
        let (selection, projection) = match self.stages.as_slice() {
            [selection, projection] => (selection, projection),
            [selection, FragmentStage {
                operator: StageOperator::Limit { .. },
                ..
            }, projection] => (selection, projection),
            _ => return None,
        };
        match (&selection.operator, &projection.operator) {
            (
                StageOperator::Selection { predicate, .. },
                StageOperator::Projection { outputs, .. },
            ) => Some((selection, predicate, outputs)),
            _ => None,
        }
    }

    /// The order the root Projection evaluates its outputs in.
    fn output_effect_order(&self) -> OutputEffectOrder {
        match self.stages.last().map(|stage| &stage.operator) {
            Some(StageOperator::Projection {
                output_effect_order,
                ..
            }) => *output_effect_order,
            _ => OutputEffectOrder::RowMajor,
        }
    }

    fn can_push(&self) -> bool {
        self.pushed().is_some() && self.stages.iter().all(|stage| stage.operator.can_push())
    }

    /// The pull route's tasks: as many as the native ProjectionExecs its
    /// Projections stand for have workers (`tiforth_tasks`), the most of
    /// them, but one with a Limit, which counts its rows in order, and for a
    /// Projection TiForth runs on its ordered lane only. A correlated
    /// fragment runs them too: its outer values are taken as the round
    /// opens (`CorrelatedCells::snapshot`), and no task writes them.
    fn pull_tasks(
        &self,
        child: &dyn Executor,
        ctx: &crate::StmtContext,
    ) -> Result<usize, ExecError> {
        let tasks = self
            .stages
            .iter()
            .filter(|stage| stage.is_projection())
            .map(|stage| {
                super::tiforth_tasks::tiforth_tasks(
                    super::tiforth_tasks::NativeWorkers::Projection(stage.native_workers),
                )
                .tasks
                .get()
            })
            .max()
            .unwrap_or(1);
        let limited = self
            .stages
            .iter()
            .any(|stage| matches!(stage.operator, StageOperator::Limit { .. }));
        if tasks == 1 || limited {
            return Ok(1);
        }
        // TiForth evaluates a projection that enters ordered session
        // services on its first task only; any other task fails with
        // `SessionRequiresOrderedLane`. TiForth's own rule decides
        // (`Projection::requires_ordered_lane`, on the Projection the open
        // builds). Such a projection runs one task in input order wherever
        // the native ProjectionExec has several workers: the route's rows,
        // chunks and warnings are those of the native workers, which
        // release in input order too.
        if self.requires_ordered_lane(child, ctx)? {
            sql_proof_trace!(
                "TiForth SQL Projection {} runs its ordered lane: one task for {tasks} native workers",
                self.stages.last().map_or(0, |stage| stage.id)
            );
            return Ok(1);
        }
        Ok(tasks)
    }

    /// The Projection at stage `at`, over the fragment's native `input`. A
    /// fragment that is its segment, or tops its join, declares its root's
    /// output to the host; any other Projection's rows feed the member above
    /// it, which sees physical validity. Above a HashAgg the host checks the declared
    /// output as it receives the rows (`page_output`), as it does the
    /// aggregate's own.
    fn compile_projection(
        &self,
        at: usize,
        input: LogicalSchema<'_>,
        memory: HostMemory,
    ) -> Result<Projection<TiForthTypes>, String> {
        let StageOperator::Projection {
            outputs,
            output_effect_order,
            ..
        } = &self.stages[at].operator
        else {
            return Err("a TiForth fragment stage is no Projection".into());
        };
        let projection = self.over_input(at, input, |input| {
            if at >= self.below_root()
                && matches!(self.place, Place::Whole | Place::AboveHashJoin)
            {
                let output_nullable: Vec<_> = self
                    .output_schema
                    .fields()
                    .iter()
                    .map(|field| field.is_nullable())
                    .collect();
                Projection::build_bound(outputs, input, memory, 0, &output_nullable)
            } else {
                Projection::build_bound_for_fragment(outputs, input, memory, 0)
            }
        })?;
        Ok(projection.with_output_effect_order(*output_effect_order))
    }

    /// `config` with the session services a Projection of `requirements`
    /// enters.
    fn projection_config(
        &self,
        requirements: &FunctionRequirements,
        config: ExpressionConfig,
        error: Arc<Mutex<Option<tidb_terror::MysqlError>>>,
    ) -> ExpressionConfig {
        if requirements.services().is_empty() {
            return config;
        }
        config.host(Arc::new(Mutex::new(
            tiforth_sql_functions::NativeFunctionContext {
                ctx: self.statement_policy.1.clone(),
                error,
            },
        )))
    }

    /// Whether TiForth runs one of this binding's Projections on its first
    /// task only (`Projection::requires_ordered_lane`), asked of the
    /// Projections a run over `child` builds. One TiForth refuses to build
    /// is not refused here: its run's open reports that refusal, as at one
    /// task.
    fn requires_ordered_lane(
        &self,
        child: &dyn Executor,
        ctx: &crate::StmtContext,
    ) -> Result<bool, ExecError> {
        let Some(fields) = input_fields(child) else {
            return Ok(false);
        };
        let input = LogicalSchema::new(&fields)
            .and_then(|schema| schema.with_layouts(&self.input_layouts))
            .map_err(|error| diagnostic(&ctx.statement_memory(), format!("{error:?}")))?;
        let Ok(memory) = tidb_tiforth_statement::bind_page(&ctx.statement_memory()) else {
            return Ok(false);
        };
        Ok(self.stages.iter().enumerate().any(|(at, stage)| {
            let StageOperator::Projection { requirements, .. } = &stage.operator else {
                return false;
            };
            let config = self.projection_config(
                requirements,
                ExpressionConfig::default(),
                Default::default(),
            );
            self.compile_projection(at, input, memory.clone())
                .ok()
                .and_then(|projection| projection.with_config(config).ok())
                .is_some_and(|projection| projection.requires_ordered_lane())
        }))
    }

    /// The pull route at `tasks` BP tasks: 1 for a Selection, whose native
    /// executor is serial. Its conversions count in `boundary`.
    pub(super) fn executor(
        self,
        reader: Box<dyn Executor>,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
        tasks: usize,
        boundary: &Arc<Boundary>,
    ) -> Box<dyn Executor> {
        let mut fragment = self.fragment(reader, meta, statement, reader_id, operator_id, tasks);
        fragment.boundary = boundary.clone();
        Box::new(fragment)
    }

    /// As [`Self::executor`], its Projections standing for the native
    /// ProjectionExecs they were lowered for (`FragmentStage::native_workers`).
    /// A binding for reopening reads the outer row from this build's cells:
    /// those the plan nodes it was bound from, `plans`, hold
    /// (`CorrelatedSlots::resolve`), read as each round opens; every round
    /// reads this execution's `parameters`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn executor_at(
        self,
        reader: Box<dyn Executor>,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
        tasks: usize,
        parameters: Vec<tiforth_functions::scalar::Scalar<'static>>,
        boundary: &Arc<Boundary>,
        plans: &[&PhysicalPlan],
    ) -> Result<Box<dyn Executor>, ExecError> {
        Ok(Box::new(self.fragment_at(
            reader,
            meta,
            statement,
            reader_id,
            operator_id,
            tasks,
            parameters,
            boundary,
            plans,
        )?))
    }

    /// The fragment of [`Self::executor_at`].
    #[allow(clippy::too_many_arguments)]
    fn fragment_at(
        mut self,
        reader: Box<dyn Executor>,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
        tasks: usize,
        parameters: Vec<tiforth_functions::scalar::Scalar<'static>>,
        boundary: &Arc<Boundary>,
        plans: &[&PhysicalPlan],
    ) -> Result<SqlFragment, ExecError> {
        let correlated = self
            .correlated
            .take()
            .map(|slots| {
                let expressions = plans.iter().copied().filter_map(plan_expressions);
                slots.resolve(expressions.flatten()).ok_or_else(|| {
                    diagnostic(&statement, "a correlated column has no cell in its plan")
                })
            })
            .transpose()?;
        let mut fragment =
            self.with_child(Some(reader), meta, statement, reader_id, operator_id, tasks);
        if correlated.is_some() || !parameters.is_empty() {
            let scoped = correlated.is_some();
            let statement = fragment.statement.clone();
            let provide = Box::new(move || {
                let correlated = match &correlated {
                    Some(correlated) => correlated
                        .snapshot()
                        .map_err(|e| diagnostic(&statement, e))?,
                    None => Vec::new(),
                };
                Ok((
                    inner::Child::Retained,
                    inner::Bindings {
                        parameters: parameters.clone(),
                        correlated,
                    },
                ))
            });
            fragment.inner = Some(Box::new(if scoped {
                inner::Worker::new_scoped(provide)
            } else {
                inner::Worker::new(provide)
            }));
        }
        fragment.boundary = boundary.clone();
        Ok(fragment)
    }

    /// The fragment of `tasks` tasks, its Projections standing for native
    /// ProjectionExecs of as many workers.
    fn fragment(
        mut self,
        reader: Box<dyn Executor>,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
        tasks: usize,
    ) -> SqlFragment {
        for stage in self.stages.iter_mut().filter(|stage| stage.is_projection()) {
            stage.native_workers = NativeCharge::workers_of(tasks);
        }
        self.with_child(Some(reader), meta, statement, reader_id, operator_id, tasks)
    }

    fn with_child(
        mut self,
        reader: Option<Box<dyn Executor>>,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
        tasks: usize,
    ) -> SqlFragment {
        debug_assert!(
            tasks == 1
                || self.first_projection().is_some()
                || matches!(self.place, Place::BelowHashAgg | Place::AboveHashJoin),
            "a Selection fragment runs one task"
        );
        if let Some(root) = self.stages.last_mut() {
            root.id = operator_id;
        }
        let root_projects = self.stages.last().is_some_and(FragmentStage::is_projection);
        let label = match (
            root_projects,
            self.stages.iter().any(FragmentStage::is_selection),
        ) {
            (true, true) => "FilterProjection",
            (true, false) => "Projection",
            (false, true) => "Selection",
            (false, false) => "Limit",
        };
        let mut ids = format!("reader={reader_id}");
        for stage in &self.stages {
            ids.push_str(&format!(" {}={}", stage.operator.name(), stage.id));
        }
        let ids: Arc<str> = ids.into();
        SqlFragment {
            inner: None,
            cte_delta: false,
            binding: self,
            reader: Arc::new(Mutex::new(FragmentRead {
                reader,
                statement: statement.clone(),
                label,
                ids: ids.clone(),
                edge: 0,
                input: None,
                _held: Vec::new(),
            })),
            meta,
            statement,
            label,
            ids,
            operator_id,
            sql_error: Default::default(),
            run: None,
            output_check: OutputCheck::default(),
            boundary: Arc::default(),
            tasks: tasks.max(1),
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
    /// then holds the child's rows (each Next charges its growth). A fused
    /// CTETable read starts empty and sets the floor from the returned copy.
    /// A route of one task takes it (#refine:#49 B2 PR4 ruling 2), also where the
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
        if tasks > 1 {
            tasks
        } else {
            0
        }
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
    pub(super) fn floors(
        self,
        child: &dyn Executor,
        child_chunk: i64,
        meta: &ExecutorMeta,
    ) -> (i64, Option<i64>) {
        self.floors_over(
            || tidb_executor_internal_exec::new_first_chunk(child).memory_usage(),
            child_chunk,
            meta,
        )
    }

    /// [`Self::floors`] over a native child whose `new_first_chunk` takes
    /// `first_chunk` bytes.
    fn floors_over(
        self,
        first_chunk: impl FnOnce() -> i64,
        child_chunk: i64,
        meta: &ExecutorMeta,
    ) -> (i64, Option<i64>) {
        match self {
            Self::Serial => (child_chunk, None),
            Self::Parallel(workers) => {
                let input = first_chunk();
                let output = meta.new_first_chunk().memory_usage();
                let workers = i64::try_from(workers).expect("native projection workers fit i64");
                (0, Some(workers * (input + output)))
            }
        }
    }
}

/// How a native executor takes a chunk for its child's rows. The session's
/// chunk allocator (Go `AllocPool`) hands a statement the columns the
/// statements before it returned, so a route takes from it exactly what
/// the native operators it replaces take: as many chunks, of the same types
/// and capacities, at the same points, and none where they take none.
/// Every TiForth route that reads a native child takes its chunks of that
/// child's rows by this rule, through [`ChildChunks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChildChunk {
    /// Go `exec.TryNewCacheChunk(child)` / `AllocPool.Alloc`
    /// (`Executor::new_chunk`, `ExecutorMeta::new_chunk_with_capacity`):
    /// from the session's allocator.
    Pooled,
    /// Go `exec.NewFirstChunk(child)` / `chunk.New`: never from it.
    First,
}

impl ChildChunk {
    /// A native ProjectionExec's child chunk at `workers` workers, `meta`
    /// its output: on its serial path (Go `isUnparallelExec`: no worker, or
    /// no output column) from the pool at Open (`projection.rs` `open`); on
    /// its parallel path, one worker included, never (`parallel_next`'s
    /// `new_first_chunk`, Go `prepare`'s `NewFirstChunk`). Not
    /// [`NativeCharge::of`], whose serial path also stands for one worker.
    pub(super) fn of_projection(workers: usize, meta: &ExecutorMeta) -> Self {
        if crate::projection::is_unparallel_exec(workers, meta.ret_field_types()) {
            Self::Pooled
        } else {
            Self::First
        }
    }

    /// A chunk of `child`'s own types and sizes.
    pub(super) fn take(self, child: &dyn Executor) -> Chunk {
        match self {
            Self::Pooled => child.new_chunk(),
            Self::First => tidb_executor_internal_exec::new_first_chunk(child),
        }
    }

    /// A chunk of `fields` at `capacity` rows, from `pool` when pooled.
    fn take_sized(
        self,
        pool: Option<&Arc<dyn tidb_chunk::alloc::Allocator>>,
        fields: &[FieldType],
        capacity: usize,
        max_chunk_size: usize,
    ) -> Chunk {
        match self {
            Self::Pooled => tidb_executor_internal_exec::new_chunk_with_alloc_pool(
                pool,
                fields,
                capacity,
                max_chunk_size,
            ),
            Self::First => Chunk::new(fields, capacity, max_chunk_size),
        }
    }
}

/// The capacity of a chunk a native executor takes for its child's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChunkCap {
    /// The child's own (`Executor::new_chunk`).
    Child,
    /// This many rows, at the route's max chunk size (Go
    /// `AllocPool.Alloc(fields, rows, maxChunkSize)`).
    Rows(usize),
}

/// When a route takes the chunk it reads its native child into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cadence {
    /// Once, as the route opens its child, every read reusing it (Go
    /// `open`'s `childResult`, the probe fetcher's chunks).
    Open,
    /// Anew for every read, the read that ends the input included (Go
    /// `WindowExec.fetchChild`, `SortExec`'s fetch loop).
    EachRead,
    /// As `EachRead`, at the HashJoin V1 build's capacities (Go
    /// `fetchBuildSideRows`, `JoinExec::build_table`): from the join's init
    /// cap, doubled (or grown to the rows read) whenever a read fills its
    /// chunk.
    EachReadGrowing,
}

/// The chunks of a route's native child's rows that the native operators
/// it replaces take ([`ChildChunk`]): the one each read goes into, taken
/// at Open or anew for every read ([`Cadence`]), and the ones the
/// operators above the reading one take from the pool at Open beside it
/// (a covered LIMIT's, a serial ProjectionExec's, a serial HashAgg's spill
/// chunk, a parallel HashAgg's partial workers', a V2 build's spare
/// chunks). A route converts each read by copy, so it reads into the one
/// chunk and only holds the others, from its Open until the next, or until
/// it drops, as native holds them. A native PipelinedWindowExec also takes
/// one when it is built (`tidb-executor-windows` `builder.rs`; Go takes
/// none): the route takes it when it is built and drops it at its first
/// read, as native replaces it at its first fetch. Beside the chunks of
/// the child's rows, the native operators above the reading one take
/// chunks of their own child's types from the pool too, and the route
/// takes them as well: a native window's result chunk after every fetch
/// that returned rows, the native window over the Sort a partition window
/// replaces (its fetches of the sorted rows), and a serial ProjectionExec
/// over a HashAgg the route covers.
#[derive(Clone)]
pub(super) struct ChildChunks {
    read: ChildChunk,
    cadence: Cadence,
    held: Vec<ChunkCap>,
    // Held after `held`, of other types than the child's: a serial
    // ProjectionExec's over the covered HashAgg (the HashAgg's output, at
    // its init cap).
    held_typed: Vec<(Vec<FieldType>, usize)>,
    built: bool,
    // The native window's output types: its result chunk (Go
    // `AllocPool.Alloc(RetFieldTypes, 0, numRows)`) after every fetch that
    // returned rows.
    window_result: Option<Vec<FieldType>>,
    // The native window reads a Sort's output rather than the child: its
    // fetches and results are taken once the child ends, as the sorted
    // rows' pages (`over_sort`).
    over_sort: bool,
    // The `Rows` and growing chunks' allocator and sizes: the session's,
    // from the route's own meta, as the native operator's.
    pool: Option<Arc<dyn tidb_chunk::alloc::Allocator>>,
    init_cap: usize,
    max_chunk_size: usize,
    // `EachReadGrowing`: the next read's capacity.
    next_cap: usize,
}

impl ChildChunks {
    /// `read`, taken once at Open and reused.
    pub(super) fn at_open(read: ChildChunk) -> Self {
        Self {
            read,
            cadence: Cadence::Open,
            held: Vec::new(),
            held_typed: Vec::new(),
            built: false,
            window_result: None,
            over_sort: false,
            pool: None,
            init_cap: 0,
            max_chunk_size: 0,
            next_cap: 0,
        }
    }

    /// From the pool anew for every read.
    pub(super) fn per_read() -> Self {
        Self {
            cadence: Cadence::EachRead,
            ..Self::at_open(ChildChunk::Pooled)
        }
    }

    /// From `meta`'s pool anew for every read, at the V1 build's
    /// capacities.
    pub(super) fn per_read_growing(meta: &ExecutorMeta) -> Self {
        Self {
            cadence: Cadence::EachReadGrowing,
            ..Self::at_open(ChildChunk::Pooled)
        }
        .sized_by(meta)
    }

    /// Also `held`, from the pool at Open, after the read chunk; a `Rows`
    /// one from `meta`'s.
    pub(super) fn holding(
        mut self,
        meta: &ExecutorMeta,
        held: impl IntoIterator<Item = ChunkCap>,
    ) -> Self {
        self.held.extend(held);
        self.sized_by(meta)
    }

    /// Also one from the pool when the route is built, if `pipelined`: the
    /// native PipelinedWindowExec's.
    pub(super) fn built_by_pipelined_window(mut self, pipelined: bool) -> Self {
        self.built = pipelined;
        self
    }

    /// Also a chunk of `fields` at `rows` rows held from Open, after the
    /// others, from `meta`'s pool: a serial ProjectionExec's over the
    /// covered HashAgg.
    pub(super) fn holding_typed(
        mut self,
        meta: &ExecutorMeta,
        fields: Vec<FieldType>,
        rows: usize,
    ) -> Self {
        self.held_typed.push((fields, rows));
        self.sized_by(meta)
    }

    /// Also the native window's result chunks, `window` its output: after
    /// every fetch that returned rows (`window.rs` / `pipelined_window.rs`
    /// `fetch_child`, Go `fetchChild`). `over_sort`: the window reads the
    /// Sort the route replaces, so its fetches of the sorted rows and their
    /// results are taken from the child's end on, one fetch ahead of the
    /// Next that returns its result ([`Self::sorted_pages`]).
    pub(super) fn with_window_results(mut self, window: &ExecutorMeta, over_sort: bool) -> Self {
        self.window_result = Some(window.ret_field_types().to_vec());
        self.over_sort = over_sort;
        self.sized_by(window)
    }

    fn sized_by(mut self, meta: &ExecutorMeta) -> Self {
        self.pool = meta.alloc_pool().cloned();
        self.init_cap = meta.init_cap();
        self.max_chunk_size = meta.max_chunk_size();
        self
    }

    /// Whether each read takes its chunk anew (none is taken at Open).
    pub(super) fn reads_anew(&self) -> bool {
        self.cadence != Cadence::Open
    }

    /// The chunk taken when the route is built, if native takes one then.
    pub(super) fn take_built(&self, child: &dyn Executor) -> Option<Chunk> {
        self.built.then(|| ChildChunk::Pooled.take(child))
    }

    /// The chunk a read goes into: at Open, or for every read.
    pub(super) fn take_read(&self, child: &dyn Executor) -> Chunk {
        match self.cadence {
            Cadence::Open | Cadence::EachRead => self.read.take(child),
            Cadence::EachReadGrowing => self.read.take_sized(
                self.pool.as_ref(),
                child.ret_field_types(),
                self.next_cap.min(self.max_chunk_size),
                self.max_chunk_size,
            ),
        }
    }

    /// At Open, after the read chunk: the held chunks. Restarts the
    /// growing capacity.
    pub(super) fn take_held(&mut self, child: &dyn Executor) -> Vec<Chunk> {
        self.next_cap = self.init_cap.max(1);
        self.held
            .iter()
            .map(|cap| match *cap {
                ChunkCap::Child => ChildChunk::Pooled.take(child),
                ChunkCap::Rows(rows) => ChildChunk::Pooled.take_sized(
                    self.pool.as_ref(),
                    child.ret_field_types(),
                    rows,
                    self.max_chunk_size,
                ),
            })
            .chain(self.held_typed.iter().map(|(fields, rows)| {
                ChildChunk::Pooled.take_sized(
                    self.pool.as_ref(),
                    fields,
                    *rows,
                    self.max_chunk_size,
                )
            }))
            .collect()
    }

    /// After a read of the child that returned `rows` rows: the native
    /// window's result chunk, when the window reads the child itself.
    pub(super) fn take_after_read(&self, rows: usize) -> Option<Chunk> {
        let fields = self
            .window_result
            .as_ref()
            .filter(|_| rows > 0 && !self.over_sort)?;
        Some(ChildChunk::Pooled.take_sized(self.pool.as_ref(), fields, 0, rows))
    }

    /// When the native window reads the Sort the route replaces: one of the
    /// window's fetches of the sorted rows (Go `fetchChild`), of the
    /// child's types and sizes, the Sort's own. The first is taken before
    /// the first read of the child (`SortExec::next` fetches and sorts at
    /// the first Next it is asked for), each later one at the Next that
    /// returns the result chunk before it (`Source::fetch_after_delivery`).
    pub(super) fn take_sorted_fetch(&self, child: &dyn Executor) -> Option<Chunk> {
        (self.window_result.is_some() && self.over_sort).then(|| ChildChunk::Pooled.take(child))
    }

    /// Once the child ended after `rows` rows in all, when the native window
    /// reads the Sort the route replaces: the rows of each of its fetches
    /// that return rows, oldest first (the Sort fills each to the max chunk
    /// size, `SortExec::next`). Each such fetch is followed by its result
    /// chunk ([`Self::take_sorted_result`]); the fetch after the last ends
    /// the sorted rows.
    pub(super) fn sorted_pages(&self, rows: usize) -> Vec<usize> {
        if self.window_result.is_none() || !self.over_sort {
            return Vec::new();
        }
        let page = self.max_chunk_size.max(1);
        let mut pages = Vec::new();
        let mut left = rows;
        while left > 0 {
            let read = left.min(page);
            pages.push(read);
            left -= read;
        }
        pages
    }

    /// When the native window reads the Sort the route replaces: its result
    /// chunk of a fetch that returned `rows` sorted rows (Go
    /// `AllocPool.Alloc(RetFieldTypes, 0, numRows)`), taken right after
    /// that fetch.
    pub(super) fn take_sorted_result(&self, rows: usize) -> Option<Chunk> {
        let fields = self.window_result.as_ref().filter(|_| self.over_sort)?;
        Some(ChildChunk::Pooled.take_sized(self.pool.as_ref(), fields, 0, rows))
    }

    /// A read returned `rows` rows: Go `fetchBuildSideRows` grows the next
    /// chunk's capacity when a read filled its chunk.
    pub(super) fn read_returned(&mut self, rows: usize) {
        if self.cadence != Cadence::EachReadGrowing {
            return;
        }
        let capacity = self.next_cap.min(self.max_chunk_size);
        if rows >= capacity && self.next_cap < self.max_chunk_size {
            self.next_cap = (self.next_cap * 2).max(rows).min(self.max_chunk_size);
        }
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

/// A fragment's own failure at run time, when no SQL condition was reported
/// for it. A kernel failure Go raises as a plain error reaches the client as
/// Go's text (`go_kernel_text`), not as the TiForth error.
fn run_error(statement: &crate::StatementMemory, error: ArrowError) -> ExecError {
    if statement.check().is_ok() {
        if let Some(text) = go_kernel_text(&error) {
            return ExecError::internal(text);
        }
    }
    diagnostic(statement, error)
}

/// Go's text for a kernel failure that carries no MySQL condition. Go raises
/// each as a plain error, which the client sees as 1105 (HY000) with this
/// text, the same as Rust TiDB's native path.
fn go_kernel_text(error: &ArrowError) -> Option<String> {
    use tiforth_expression::{ExecutionError, ExpressionError};
    let ArrowError::ExternalError(cause) = error else {
        return None;
    };
    let program = cause.downcast_ref::<ProgramError>().or_else(|| {
        match cause.downcast_ref::<tiforth_operator::hash_join::HashJoinError>()? {
            tiforth_operator::hash_join::HashJoinError::Predicate(error) => Some(error),
            _ => None,
        }
    });
    let kernel = match program? {
        ProgramError::Execution(ExecutionError::Kernel(kernel))
        | ProgramError::Execution(ExecutionError::Expression(ExpressionError::Kernel(kernel)))
        | ProgramError::Expression(ExpressionError::Kernel(kernel)) => *kernel,
        _ => return None,
    };
    match kernel {
        // Go `unquoteJSONString`: the escape's four hex digits as written.
        KernelError::InvalidJsonUnicode { escape, .. } => Some(format!(
            "Invalid unicode: {}",
            String::from_utf8_lossy(&escape)
        )),
        // Go's pinyin collator panics in every method; the executor returns
        // the panic value as the error (`tidb_datatype::collation`).
        KernelError::Collation {
            error: tiforth_collation::CollationError::UnimplementedPinyinKey,
            ..
        } => Some("implement me".into()),
        // Go `builtinCastVectorFloat32AsUnsupportedSig`, which names the
        // BIGINT type code for SIGNED and UNSIGNED alike.
        KernelError::UnsupportedVectorToBigInt { .. } => {
            Some("cannot cast from vector to bigint".into())
        }
        _ => None,
    }
}

#[cfg(test)]
#[test]
fn kernel_failures_without_a_condition_have_go_text() {
    use tiforth_collation::CollationError;
    use tiforth_expression::{ExecutionError, ExpressionError};
    let wrapped = |kernel: KernelError| {
        [
            ProgramError::Execution(ExecutionError::Kernel(kernel)),
            ProgramError::Execution(ExecutionError::Expression(ExpressionError::Kernel(kernel))),
            ProgramError::Expression(ExpressionError::Kernel(kernel)),
        ]
        .map(ArrowError::from)
    };
    for (kernel, text) in [
        (
            KernelError::InvalidJsonUnicode {
                active: 3,
                escape: *b"d800",
            },
            "Invalid unicode: d800",
        ),
        (
            KernelError::InvalidJsonUnicode {
                active: 0,
                escape: *b"DC0A",
            },
            "Invalid unicode: DC0A",
        ),
        (
            KernelError::Collation {
                active: 0,
                error: CollationError::UnimplementedPinyinKey,
            },
            "implement me",
        ),
        (
            KernelError::UnsupportedVectorToBigInt { active: 1 },
            "cannot cast from vector to bigint",
        ),
    ] {
        for error in wrapped(kernel) {
            assert_eq!(go_kernel_text(&error).as_deref(), Some(text), "{error}");
        }
    }
    for error in wrapped(KernelError::TypeMismatch) {
        assert_eq!(go_kernel_text(&error), None, "{error}");
    }
    assert_eq!(
        go_kernel_text(&ArrowError::ComputeError("Invalid unicode: d800".into())),
        None
    );
}

// Transitional native Chunk -> Arrow terminal. Every data/validity buffer is
// admitted by this statement; the pipe receives immutable owned Arrow arrays.
pub(crate) use tidb_tiforth_statement::input_sites::NARROWED_INTEGERS;

fn admitted<T: ArrowNativeType>(
    count: usize,
    memory: &HostMemory,
    site: u16,
) -> Result<AdmittedScalars<T>, ArrowError> {
    ScalarLayout::<T>::try_new(count, 0)
        .and_then(|layout| layout.try_allocate(memory, SiteId::host(site)))
        .map_err(|error| ArrowError::MemoryError(format!("{error:?}")))
}

// The validity bitmap of a column the caller gives one (`bitmap`). Without
// one the array has no null buffer, as Arrow allows for a nullable field, so
// a column the plan declares NOT NULL charges no bitmap on a NULL-free page.
// The caller gives one to every column that stores a NULL, so every NULL
// keeps its validity bit. See input_selection_page.
fn validity(
    chunk: &Chunk,
    slot: usize,
    bitmap: bool,
    memory: &HostMemory,
) -> Result<Option<NullBuffer>, ArrowError> {
    let rows = chunk.num_rows();
    let column = chunk.column(slot);
    if !bitmap {
        return Ok(None);
    }
    let mut b = BitmapLayout::try_new(rows, 0)
        .and_then(|l| l.try_allocate(memory, SiteId::host(input_sites::VALIDITY)))
        .map_err(|e| ArrowError::MemoryError(format!("{e:?}")))?;
    // The Chunk null bitmap has Arrow's layout (LSB first, 1 = not NULL):
    // a page without a selection copies its bytes, the bits past its
    // rows cleared as the row loop leaves them.
    let copied = chunk.sel().is_none()
        && column.with_buffers(|_, nulls, _| {
            let target = b.as_mut_bytes();
            let Some(source) = nulls.get(..target.len()) else {
                return false;
            };
            target.copy_from_slice(source);
            if let (Some(last), tail @ 1..) = (target.last_mut(), rows % 8) {
                *last &= (1u8 << tail) - 1;
            }
            true
        });
    if !copied {
        for row in 0..rows {
            let physical = chunk.sel().map_or(row, |sel| sel[row]);
            if !column.is_null(physical) {
                b.as_mut_bytes()[row / 8] |= 1 << (row % 8);
            }
        }
    }
    Ok(Some(b.freeze().into()))
}

/// The NULL rows of a Chunk null bitmap's first `rows` rows, in order; a
/// byte of eight valid rows is skipped whole.
fn chunk_null_rows(nulls: &[u8], rows: usize) -> impl Iterator<Item = usize> + '_ {
    nulls
        .iter()
        .take(rows.div_ceil(8))
        .enumerate()
        .filter(|(_, byte)| **byte != 0xff)
        .flat_map(move |(index, byte)| {
            (0..8)
                .filter(move |bit| byte & (1 << bit) == 0)
                .map(move |bit| index * 8 + bit)
        })
        .take_while(move |row| *row < rows)
}

/// The validity of an Arrow array from row `start` for a batch append
/// ([`Chunk::append_fixed_cells`], [`Chunk::append_var_cells`]): its bitmap
/// and the bit of that row, or `None` when the array holds no NULL.
fn batch_validity(array: &dyn Array, start: usize) -> Option<(&[u8], usize)> {
    let nulls = array.nulls().filter(|nulls| nulls.null_count() > 0)?;
    Some((nulls.inner().values(), nulls.inner().offset() + start))
}

/// Whether column `slot` of `chunk` stores fixed cells of `width` bytes,
/// the cells a batch append of that width writes.
fn fixed_width(chunk: &Chunk, slot: usize, width: usize) -> bool {
    let column = chunk.column(slot);
    column.is_fixed() && usize::try_from(column.type_size()) == Ok(width)
}

/// Appends `rows` of a primitive array whose native-endian values are the
/// cells of column `slot` at once; false, appending nothing, when the
/// column stores cells of another width.
fn append_cells<T: arrow_array::ArrowPrimitiveType>(
    req: &mut Chunk,
    slot: usize,
    array: &arrow_array::PrimitiveArray<T>,
    rows: &std::ops::Range<usize>,
) -> bool {
    use arrow_buffer::ToByteSlice;
    if !fixed_width(req, slot, size_of::<T::Native>()) {
        return false;
    }
    let values = array.values()[rows.clone()].to_byte_slice();
    req.append_fixed_cells(
        slot,
        rows.len(),
        batch_validity(array, rows.start),
        |cells| {
            cells.copy_from_slice(values);
        },
    );
    true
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
        input_sites::BYTE_OFFSETS,
    )?;
    // A page without a selection has the Chunk's offsets and bytes in
    // Arrow's layout, but for the offsets' width: one copy of the bytes and
    // the offsets narrowed from where its first row starts. Every NULL row
    // of the Chunk is an empty cell; a page with any other NULL, or ENUM/SET
    // cells to reorder, takes the row loop.
    if chunk.sel().is_none() && !(cfg!(target_endian = "big") && packed_enum_set) {
        let column = chunk.column(slot);
        let bulk = column.with_buffers(|data, nulls, ends| {
            let ends = ends.get(..rows + 1)?;
            if chunk_null_rows(nulls, rows).any(|row| ends[row] != ends[row + 1]) {
                return None;
            }
            let first = ends[0];
            Some((|| {
                let overflow =
                    || ArrowError::ArithmeticOverflow("native Arrow input exceeds layout".into());
                for (target, end) in offsets.as_mut_bytes().chunks_exact_mut(4).zip(ends) {
                    let end = i32::try_from(end - first).map_err(|_| overflow())?;
                    target.copy_from_slice(&end.to_ne_bytes());
                }
                let (start, end) = (usize::try_from(first), usize::try_from(ends[rows]));
                let source = match (start, end) {
                    (Ok(start), Ok(end)) => data.get(start..end).ok_or_else(overflow)?,
                    _ => return Err(overflow()),
                };
                let mut bytes = admitted::<u8>(source.len(), memory, input_sites::BYTE_VALUES)?;
                bytes.as_mut_bytes().copy_from_slice(source);
                Ok(bytes)
            })())
        });
        if let Some(bytes) = bulk {
            let bytes = bytes?;
            return Ok(Arc::new(BinaryArray::try_new(
                OffsetBuffer::new(offsets.freeze()),
                bytes.freeze().into_inner(),
                valid,
            )?));
        }
    }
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
    let mut bytes = admitted::<u8>(end as usize, memory, input_sites::BYTE_VALUES)?;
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
    chunk: &Chunk,
    schema: &SchemaRef,
    native: &[FieldType],
    memory: &HostMemory,
    inlet: Inlet<'_>,
) -> Result<Arc<RecordBatch>, ArrowError> {
    input_selection_page(chunk, schema, native, memory, inlet)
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
    assert_eq!(
        checked_average_subtotal_count(i64::MAX as u64).unwrap(),
        i64::MAX
    );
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
        if cells.is_null(physical) {
            Ok(&[][..])
        } else {
            vector_payload(cells.get(physical))
        }
    };
    let mut offsets = admitted::<i32>(rows + 1, memory, input_sites::VECTOR_OFFSETS)?;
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
    let mut values = admitted::<f32>(count as usize, memory, input_sites::VALUES)?;
    let mut output = values.as_mut_bytes().chunks_exact_mut(4);
    for row in 0..rows {
        for lane in payload(row)?.chunks_exact(4) {
            let value = f32::from_le_bytes(lane.try_into().expect("f32 width"));
            output
                .next()
                .expect("sized vector output")
                .copy_from_slice(&value.to_ne_bytes());
        }
    }
    ListArray::try_new(
        item.clone(),
        OffsetBuffer::new(offsets.freeze()),
        Arc::new(Float32Array::new(values.freeze(), None)),
        valid,
    )
    .map(|array| Arc::new(array) as ArrayRef)
}

/// The input nullability of a page TiForth reads inside the fragment:
/// `base` with each NOT NULL field `i` for which `stores_null(i)` holds
/// made nullable, or `base` itself when there is none.
///
/// Inside the fragment an operator binds each page's physical validity, so
/// a NULL stored under a NOT NULL declaration is SQL NULL there. Only the
/// host applies the declaration, to the rows it receives (`write_page`;
/// docs/requirements.md#declared-not-null-at-host-receipt). Every input
/// conversion takes its page's nullability from here: native Chunks
/// ([`stamped_input_page`]) and the window RANGE comparator's operands
/// (`tiforth_sql_window::json_frame`). A route's bound input declares every
/// field nullable (`input_fields_from`), so it keeps such a base as is.
///
/// `stores_null` is asked only for NOT NULL fields. Callers decide it from
/// the column's null count first, so a page whose physical data matches its
/// declaration does no per-row work and keeps `base`'s `Arc`.
pub(super) fn physical_validity_schema(
    base: &SchemaRef,
    stores_null: impl Fn(usize) -> bool,
) -> SchemaRef {
    let relaxes = |index: usize, field: &Arc<Field>| !field.is_nullable() && stores_null(index);
    if !base
        .fields()
        .iter()
        .enumerate()
        .any(|(index, field)| relaxes(index, field))
    {
        return base.clone();
    }
    Arc::new(ArrowSchema::new_with_metadata(
        base.fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                if relaxes(index, field) {
                    Arc::new(field.as_ref().clone().with_nullable(true))
                } else {
                    field.clone()
                }
            })
            .collect::<Vec<_>>(),
        base.metadata().clone(),
    ))
}

/// [`input_page`] under the bound `carrier`, a schema built once at bind
/// time that differs from `schema` only by nullable fields. A page whose
/// NULLs the carrier admits takes `carrier` itself, so the per-page cost
/// is one reference count and no `Schema` or `Field` is built. A page that
/// stores a NULL in a field the carrier keeps NOT NULL relaxes that field,
/// as every input page does ([`physical_validity_schema`]).
pub(super) fn input_page_under(
    chunk: &Chunk,
    schema: &SchemaRef,
    native: &[FieldType],
    memory: &HostMemory,
    carrier: &SchemaRef,
    inlet: Inlet<'_>,
) -> Result<Arc<RecordBatch>, ArrowError> {
    stamped_input_page(chunk, schema, native, memory, Some(carrier), None, inlet)
}

/// [`input_page_under`] of the Chunk columns `slots` only: field `i` of
/// `schema` (and of `native`, `carrier`) is column `slots[i]` (the window
/// route's sent columns, `WindowBinding::sent`).
pub(super) fn input_page_of(
    chunk: &Chunk,
    schema: &SchemaRef,
    native: &[FieldType],
    slots: &[usize],
    memory: &HostMemory,
    carrier: &SchemaRef,
    inlet: Inlet<'_>,
) -> Result<Arc<RecordBatch>, ArrowError> {
    stamped_input_page(
        chunk,
        schema,
        native,
        memory,
        Some(carrier),
        Some(slots),
        inlet,
    )
}

fn input_selection_page(
    chunk: &Chunk,
    schema: &SchemaRef,
    native: &[FieldType],
    memory: &HostMemory,
    inlet: Inlet<'_>,
) -> Result<Arc<RecordBatch>, ArrowError> {
    stamped_input_page(chunk, schema, native, memory, None, None, inlet)
}

/// Every native page's conversion into an input page, its date and
/// DECIMAL columns' (`read_*`) included, counted in the route's boundary
/// on its input edge (`inlet`).
fn stamped_input_page(
    chunk: &Chunk,
    schema: &SchemaRef,
    native: &[FieldType],
    memory: &HostMemory,
    carrier: Option<&SchemaRef>,
    slots: Option<&[usize]>,
    inlet: Inlet<'_>,
) -> Result<Arc<RecordBatch>, ArrowError> {
    inlet.convert_in(|| convert_input_page(chunk, schema, native, memory, carrier, slots))
}

fn convert_input_page(
    chunk: &Chunk,
    schema: &SchemaRef,
    native: &[FieldType],
    memory: &HostMemory,
    carrier: Option<&SchemaRef>,
    // The Chunk column of each field (`input_page_of`); None: field `i`
    // is column `i`.
    slots: Option<&[usize]>,
) -> Result<Arc<RecordBatch>, ArrowError> {
    let rows = chunk.num_rows();
    let at = |index: usize| slots.map_or(index, |slots| slots[index]);
    let columns = slots.map_or(chunk.num_cols(), <[usize]>::len);
    // The page's nullability starts from the bound carrier, else the
    // declaration.
    let base = carrier.unwrap_or(schema);
    if columns != schema.fields().len()
        || native.len() != columns
        || base.fields().len() != columns
        || slots.is_some_and(|slots| slots.iter().any(|&slot| slot >= chunk.num_cols()))
    {
        return Err(ArrowError::SchemaError(
            "native input schema mismatch".into(),
        ));
    }
    // Whether a selected row stores a NULL. The null count decides first, so
    // a column without a NULL costs no row loop.
    let source_has_null = |slot| {
        let column = chunk.column(slot);
        column.null_count() != 0
            && chunk
                .sel()
                .is_none_or(|sel| sel.iter().any(|&i| column.is_null(i)))
    };
    // Storage can hold a NULL under a NOT NULL declaration. Such a column
    // keeps its validity bitmap, and the page relaxes the field when its
    // base keeps it NOT NULL (`physical_validity_schema`). A page whose NULLs
    // the base admits takes the base itself, so no `Schema` is built.
    let mut relaxed = false;
    let mut columns = Vec::with_capacity(native.len());
    for (index, (field, ty)) in schema.fields().iter().zip(native).enumerate() {
        let slot = at(index);
        let has_null = source_has_null(slot);
        let stores_null = !field.is_nullable() && has_null;
        relaxed |= stores_null && !base.field(index).is_nullable();
        // The bitmap is charged as the plan declares the column, as a native
        // Chunk keeps one: a nullable column always, a NOT NULL one only
        // when it stores a NULL. The field itself is nullable either way.
        let bitmap = has_null || !ty.has_flag(tidb_datatype::FieldTypeFlags::NOT_NULL);
        let valid = validity(chunk, slot, bitmap, memory)?;
        macro_rules! primitive {
            ($t:ty,$array:ty) => {{
                let mut values = admitted::<$t>(rows, memory, input_sites::VALUES)?;
                // All admitted numeric Chunk columns use native-endian fixed cells.
                // Borrow the backing storage once, including for a frozen reader page.
                let column = chunk.column(slot);
                // A page without a selection copies the cells at once, then
                // zeroes each NULL's, as the row loop leaves it.
                let copied = chunk.sel().is_none()
                    && column.is_fixed()
                    && column.type_size() == size_of::<$t>() as i64
                    && column.with_buffers(|data, nulls, _| {
                        let target = values.as_mut_bytes();
                        let Some(source) = data.get(..target.len()) else {
                            return false;
                        };
                        target.copy_from_slice(source);
                        for row in chunk_null_rows(nulls, rows) {
                            target[row * size_of::<$t>()..(row + 1) * size_of::<$t>()].fill(0);
                        }
                        true
                    });
                if !copied {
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
                }
                Arc::new(<$array>::new(values.freeze(), valid))
            }};
        }
        // A declared integer narrower than BIGINT is stored at its declared
        // width (#bootstrap:#130); the Chunk keeps every integer in an 8-byte
        // cell, so this handoff narrows each value under its own site.
        macro_rules! narrowed {
            ($t:ty,$array:ty) => {{
                let mut values = admitted::<$t>(rows, memory, NARROWED_INTEGERS)?;
                let column = chunk.column(slot);
                let narrow = |cell: [u8; 8]| {
                    <$t>::try_from(i64::from_ne_bytes(cell)).map_err(|_| {
                        ArrowError::SchemaError("integer cell exceeds its declared width".into())
                    })
                };
                let width =
                    || ArrowError::SchemaError("unexpected integer Chunk cell width".into());
                if chunk.sel().is_none() && column.is_fixed() && column.type_size() == 8 {
                    // A page without a selection reads its 8-byte cells in
                    // one pass over the backing bytes, skipping each NULL.
                    column.with_buffers(|data, nulls, _| {
                        let cells = data.get(..rows * 8).ok_or_else(width)?;
                        for (row, (dst, cell)) in values
                            .as_mut_bytes()
                            .chunks_exact_mut(size_of::<$t>())
                            .zip(cells.chunks_exact(8))
                            .enumerate()
                        {
                            if nulls[row / 8] & (1 << (row % 8)) != 0 {
                                let cell = cell.try_into().expect("an 8-byte cell");
                                dst.copy_from_slice(&narrow(cell)?.to_ne_bytes());
                            }
                        }
                        Ok::<_, ArrowError>(())
                    })?;
                } else {
                    let cells = column.raw_cells();
                    for (i, dst) in values
                        .as_mut_bytes()
                        .chunks_exact_mut(size_of::<$t>())
                        .enumerate()
                    {
                        let physical = chunk.sel().map_or(i, |sel| sel[i]);
                        if !cells.is_null(physical) {
                            let cell: [u8; 8] =
                                cells.get(physical).try_into().map_err(|_| width())?;
                            dst.copy_from_slice(&narrow(cell)?.to_ne_bytes());
                        }
                    }
                }
                Arc::new(<$array>::new(values.freeze(), valid))
            }};
        }
        let column: ArrayRef = match field.data_type() {
            DataType::Int8 => narrowed!(i8, Int8Array),
            DataType::Int16 => narrowed!(i16, Int16Array),
            DataType::Int32 => narrowed!(i32, Int32Array),
            DataType::UInt8 => narrowed!(u8, UInt8Array),
            DataType::UInt16 => narrowed!(u16, UInt16Array),
            DataType::UInt32 => narrowed!(u32, UInt32Array),
            // Only a bound aggregate subtotal requests an Int64 Arrow
            // carrier for a native unsigned LongLong declaration.
            DataType::Int64 if ty.code() == FieldTypeCode::LongLong && ty.is_unsigned() => {
                let mut values = admitted::<i64>(rows, memory, input_sites::VALUES)?;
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
            DataType::FixedSizeBinary(width)
                if ty.code() == FieldTypeCode::NewDecimal
                    && *width == tiforth_types::DecimalIntermediate::WIDTH as i32 =>
            {
                tiforth_window_values::read_words(chunk, slot, valid, memory)?
            }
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
                tiforth_window_values::read_civil(chunk, slot, ty, fields, valid, memory)?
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
    let stamp = if relaxed {
        physical_validity_schema(base, |index| source_has_null(at(index)))
    } else {
        base.clone()
    };
    RecordBatch::try_new_with_options(
        stamp,
        columns,
        &RecordBatchOptions::new().with_row_count(Some(rows)),
    )
    .map(Arc::new)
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

/// The rows `rows` of `page` received into `req`, the date and DECIMAL
/// columns' writes (`write_civil*`, `write_decimal`) included, counted in
/// the route's `boundary`.
pub(super) fn write_page(
    page: &RecordBatch,
    rows: std::ops::Range<usize>,
    output: PageOutput<'_>,
    native: &[FieldType],
    req: &mut Chunk,
    checked: &OutputCheck,
    boundary: &Boundary,
) -> Result<(), ExecError> {
    boundary.convert_out(req, |req| {
        write_selection_page(
            page,
            rows,
            output,
            native,
            req,
            checked,
            None,
            Receipt::Host,
        )
    })
}

/// [`write_page`] of `page`'s last column alone, the window function's, of
/// the one field of `field`, into the Chunk column `slot`, of native type
/// `native[slot]`; the page's other columns are not converted and the other
/// columns of `req` are not written (the window route's input columns, the
/// read's own: `tiforth_sql_push::WindowResult`). Only this column is
/// TiForth's delivery, so only its declared NOT NULL field is checked at
/// receipt (docs/requirements.md#declared-not-null-at-host-receipt): the
/// input columns are the native read's cells, which the host publishes as
/// native and Go do, reading a stored NULL from the null bitmap.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_page_column(
    page: &RecordBatch,
    rows: std::ops::Range<usize>,
    field: &SchemaRef,
    native: &[FieldType],
    req: &mut Chunk,
    checked: &OutputCheck,
    slot: usize,
    boundary: &Boundary,
) -> Result<(), ExecError> {
    let column = page
        .num_columns()
        .checked_sub(1)
        .and_then(|last| page.project(&[last]).ok())
        .ok_or_else(|| ExecError::internal("TiForth SQL fragment output schema mismatch"))?;
    boundary.convert_out(req, |req| {
        write_selection_page(
            &column,
            rows,
            PageOutput::original(field),
            native,
            req,
            checked,
            Some(&[slot]),
            Receipt::Host,
        )
    })
}

/// [`write_page`] of rows a host callback reads inside the fragment, such as
/// the window RANGE comparator's operands (`tiforth_sql_window::json_frame`),
/// not rows the host receives. Each column keeps the page's physical
/// validity, as the fragment's operators bind it, so no declared NOT NULL
/// field is applied (docs/requirements.md#declared-not-null-at-host-receipt).
/// The page's own schema describes it.
pub(super) fn write_fragment_page(
    page: &RecordBatch,
    rows: std::ops::Range<usize>,
    native: &[FieldType],
    req: &mut Chunk,
) -> Result<(), ExecError> {
    write_selection_page(
        page,
        rows,
        PageOutput::original(page.schema_ref()),
        native,
        req,
        &OutputCheck::default(),
        None,
        Receipt::Fragment,
    )
}

/// Who reads the rows a page write appends.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Receipt {
    /// The host receives them: each must honour its declared NOT NULL
    /// fields (`slice_as_declared`).
    Host,
    /// A host callback inside the fragment ([`write_fragment_page`]).
    Fragment,
}

struct RetainedSqlPage {
    // Drop the owned page before refunding its object capacity.
    batch: Arc<RecordBatch>,
    // None for a delivery whose route does not charge its Arrow objects.
    metadata: Option<tidb_tiforth_statement::RetainedBytes>,
}

type RetainedBytes = tidb_tiforth_statement::RetainedBytes;

const PROJECTION_INPUT_OBJECTS: SiteId = SiteId::host(input_sites::PROJECTION_OBJECTS);
const DELIVERY_OBJECTS: SiteId = SiteId::host(0x4912);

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
        let previous = self
            .pending
            .lock()
            .unwrap()
            .insert(key, (Arc::downgrade(batch), metadata));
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
        .map(|array| {
            (
                Arc::as_ptr(array) as *const (),
                std::mem::size_of_val(array.as_ref()),
            )
        })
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
    push: bool,
    projection: Projection<TiForthTypes>,
    statement: crate::StatementMemory,
    outputs: Arc<ProjectionOutputMemory>,
    // Per BP task: the input its Projection returned Blocked on.
    pending_input: Vec<Mutex<Option<RetainedSqlPage>>>,
    // Per BP task: the Projection handed on the rows before a row's error
    // (#refine:#187) and raises that error when BP re-enters it with `None`.
    ahead_of_error: Vec<AtomicBool>,
    session_id: Option<u64>,
}

// The push receipt distinguishes Projection's exit from the host's later
// write_page check. Retain the original text only for a push program error.
// A kernel failure with Go text stays typed for `window::diagnostic_error`.
fn projection_diagnostic(push: bool, error: ArrowError) -> ArrowError {
    let (true, ArrowError::ExternalError(cause)) = (push, &error) else {
        return error;
    };
    match cause.downcast_ref::<ProgramError>() {
        Some(ProgramError::MissingInput) => {
            ArrowError::ComputeError("projection needs input".into())
        }
        Some(_) if go_kernel_text(&error).is_some() => error,
        Some(program) => ArrowError::ComputeError(format!("expression projection: {program:?}")),
        None => error,
    }
}

/// The variant of a BP output, for an error that names it.
fn op_output_kind(output: &OpOutput<Batch>) -> &'static str {
    match output {
        OpOutput::PipeSinkNeedsMore => "PipeSinkNeedsMore",
        OpOutput::PipeEven(_) => "PipeEven",
        OpOutput::SourcePipeHasMore(_) => "SourcePipeHasMore",
        OpOutput::Blocked(_) => "Blocked",
        OpOutput::PipeYield => "PipeYield",
        OpOutput::PipeYieldBack => "PipeYieldBack",
        OpOutput::Finished(_) => "Finished",
        OpOutput::Cancelled => "Cancelled",
    }
}

impl PipeOperator<TiForthTypes> for SqlProjectionPipe {
    fn name(&self) -> &str {
        self.projection.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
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
        let ahead_of_error = self
            .ahead_of_error
            .get(thread)
            .ok_or_else(|| ArrowError::ComputeError(format!("no projection task {thread}")))?;
        if input.is_none() && ahead_of_error.swap(false, Ordering::Relaxed) {
            // The rows before the error went on; the Projection now raises
            // it, unless a later operator settled it.
            return self
                .projection
                .pipe(ctx, thread, None)
                .map_err(|error| projection_diagnostic(self.push, error));
        }
        let first_call = input.is_some();
        let (mut input, handoff, (input_bytes, input_columns)) = match input {
            Some(batch) => {
                if pending_input.lock().unwrap().is_some() {
                    return Err(projection_diagnostic(
                        self.push,
                        ProgramError::PendingBatch.into(),
                    ));
                }
                let objects = metadata_bytes(batch.page());
                let metadata = retain(objects.0, PROJECTION_INPUT_OBJECTS)?;
                (
                    RetainedSqlPage {
                        batch: batch.page().clone(),
                        metadata: Some(metadata),
                    },
                    Some(batch),
                    objects,
                )
            }
            None => {
                let input = pending_input.lock().unwrap().take().ok_or_else(|| {
                    projection_diagnostic(self.push, ProgramError::MissingInput.into())
                })?;
                let objects = metadata_bytes(&input.batch);
                (input, None, objects)
            }
        };
        let progress = self
            .projection
            .pipe(ctx, thread, handoff)
            .map_err(|error| projection_diagnostic(self.push, error))?;
        let (output, ahead) = match progress {
            OpOutput::PipeEven(output) => (output, false),
            // The rows before a row's error, carrying it (#refine:#187).
            OpOutput::SourcePipeHasMore(output) => (output, true),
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
            other => {
                return Err(ArrowError::ComputeError(format!(
                    "TiForth SQL Projection: unexpected {} from {} (one batch per input, or the rows before its error)",
                    op_output_kind(&other),
                    self.projection.name(),
                )));
            }
        };
        let (output_bytes, output_columns) = metadata_bytes(output.page());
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
        self.outputs.remember(output.page(), metadata);
        if ahead {
            ahead_of_error.store(true, Ordering::Relaxed);
            return Ok(OpOutput::SourcePipeHasMore(output));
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
    inner: SharedPipeOp<TiForthTypes>,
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
        pipes: Vec<SharedPipeOp<TiForthTypes>>,
        tasks: usize,
        failure: &host_run::InputOrderedFailure,
        statement: &crate::StatementMemory,
        sql_error: Option<&Arc<Mutex<Option<tidb_terror::MysqlError>>>>,
        error: fn(&crate::StatementMemory, ArrowError) -> ExecError,
    ) -> Result<Vec<SharedPipeOp<TiForthTypes>>, ExecError> {
        Ok(pipes
            .into_iter()
            .map(|inner| -> SharedPipeOp<TiForthTypes> {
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

impl PipeOperator<TiForthTypes> for InputOrderedPipe {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.ordered(ctx, thread, |ctx| self.inner.pipe(ctx, thread, input))
    }

    fn has_drain(&self) -> bool {
        self.inner.has_drain()
    }

    /// The task holds no input number here: its outputs and its failure go
    /// after every ordered input (`InputOrderedPipe::wrap`).
    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.ordered(ctx, thread, |ctx| self.inner.drain(ctx, thread))
    }

    fn implicit_source(&self) -> Option<broken_pipeline::SharedSourceOp<TiForthTypes>> {
        self.inner.implicit_source()
    }
}

impl InputOrderedPipe {
    /// Runs one call of the inner pipe on task `thread`; a failure fails
    /// the run in input order, and the task waits until it does.
    fn ordered(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
        call: impl FnOnce(&TaskContext<TiForthTypes>) -> Result<OpOutput<Batch>, ArrowError>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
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
                .or_else(|| {
                    self.sql_error
                        .as_ref()
                        .and_then(|slot| slot.lock().unwrap().take())
                })
                .map(ExecError::Mysql)
                .unwrap_or_else(|| (self.error)(&self.statement, error));
            *failing = Some(self.failure.fail(thread, error));
        }
        let future = failing.as_mut().expect("a failed task");
        match poll_spill(ctx, future)? {
            SpillPoll::Blocked(resume) => Ok(OpOutput::Blocked(resume)),
            SpillPoll::Ready(failed) => {
                *failing = None;
                Err(failed
                    .err()
                    .unwrap_or_else(|| ArrowError::ComputeError("TiDB SQL input failed".into())))
            }
        }
    }
}

/// The Chunk representation follows the producer. Slots only select
/// destination columns and do not change the source column's contract.
#[derive(Clone, Copy)]
pub(super) struct PageOutput<'a> {
    schema: &'a SchemaRef,
    decimals: DecimalOutput<'a>,
}

#[derive(Clone, Copy)]
enum DecimalOutput<'a> {
    Original,
    Aggregate(&'a [(usize, i32)]),
    Projection(&'a [bool]),
}

// Indexed by output position, independent of group-key and input positions.
// Go 455ad14a rounds at AppendFinalResult2Chunk, after merging work
// values. Partial SUM and AVG subtotals still feed another aggregate.
pub(super) fn decimal_output_scales(descriptors: &[AggFuncDesc]) -> Box<[(usize, i32)]> {
    use tidb_expression_aggregation::names;

    descriptors
        .iter()
        .enumerate()
        .filter_map(|(index, descriptor)| {
            let ty = descriptor.ret_type();
            if ty.code() != FieldTypeCode::NewDecimal {
                return None;
            }
            let round = match descriptor.base.name.as_str() {
                names::FIRST_ROW => true,
                names::SUM | names::AVG | names::MAX | names::MIN => {
                    !descriptor.has_distinct
                        && matches!(
                            descriptor.mode,
                            AggFunctionMode::Complete | AggFunctionMode::Final
                        )
                }
                _ => false,
            };
            if !round {
                return None;
            }
            let scale = match ty.decimal() {
                -1 => tidb_datatype::MAX_DECIMAL_SCALE as i32,
                scale => scale as i32,
            };
            Some((index, scale))
        })
        .collect()
}

#[derive(Clone, Copy)]
enum DecimalWrite {
    Original,
    Computed,
    Rounded(i32),
}

impl<'a> PageOutput<'a> {
    pub(super) fn original(schema: &'a SchemaRef) -> Self {
        Self {
            schema,
            decimals: DecimalOutput::Original,
        }
    }

    /// Of each column whether TiForth `computed` it.
    fn projection(schema: &'a SchemaRef, computed: &'a [bool]) -> Self {
        Self {
            schema,
            decimals: DecimalOutput::Projection(computed),
        }
    }

    pub(super) fn aggregate(schema: &'a SchemaRef, scales: &'a [(usize, i32)]) -> Self {
        Self {
            schema,
            decimals: DecimalOutput::Aggregate(scales),
        }
    }

    fn decimal_write(self, index: usize) -> DecimalWrite {
        match self.decimals {
            DecimalOutput::Original => DecimalWrite::Original,
            DecimalOutput::Projection(mask) if !mask[index] => DecimalWrite::Original,
            DecimalOutput::Aggregate(scales) => scales
                .binary_search_by_key(&index, |&(slot, _)| slot)
                .map_or(DecimalWrite::Computed, |i| {
                    DecimalWrite::Rounded(scales[i].1)
                }),
            _ => DecimalWrite::Computed,
        }
    }
}

impl Binding {
    fn page_output(&self) -> PageOutput<'_> {
        debug_assert_eq!(
            self.computed_outputs.len(),
            self.output_schema.fields().len()
        );
        PageOutput::projection(&self.output_schema, &self.computed_outputs)
    }
}

#[cfg(test)]
#[path = "tiforth_decimal_output_tests.rs"]
mod decimal_output_tests;

/// Compare the output for one DECIMAL group with the native aggregate.
/// The input is a real product cell, not a reconstruction from display text.
#[cfg(test)]
pub(crate) fn check_first_row_product(raw: [u8; 40]) -> [u8; 40] {
    use tidb_datatype::MyDecimal;
    use tidb_exprctx::NoColumns;
    use tidb_expression_aggregation::names;
    use tiforth_types::DecimalIntermediateLayout;

    let mut ty = FieldType::new(FieldTypeCode::NewDecimal);
    ty.set_flen(65);
    ty.set_decimal(i64::from(raw[2]));
    let mut column = Column::new(1, ty.clone());
    column.index = 0;
    let arg = Expression::Column(column);
    let first = AggFuncDesc::new(&NoColumns, names::FIRST_ROW, vec![arg.clone()], false).unwrap();
    let mut sum = AggFuncDesc::new(&NoColumns, names::SUM, vec![arg], false).unwrap();
    sum.mode = AggFunctionMode::Partial1;
    let aggregate = tidb_executor_aggfuncs::agg_builder::build(&NoColumns, &first, 0).unwrap();
    let mut input = Chunk::new(std::slice::from_ref(&ty), 1, 1);
    input.append_my_decimal(0, &MyDecimal::from_raw_bytes(raw).unwrap());
    let (mut state, _) = aggregate.alloc_partial_result();
    aggregate
        .update_partial_result(&NoColumns, &[input.get_row(0)], &mut state)
        .unwrap();
    let mut native = Chunk::new(std::slice::from_ref(first.ret_type()), 1, 1);
    aggregate
        .append_final_result_2_chunk(&NoColumns, &mut state, &mut native)
        .unwrap();
    let expected = native.get_row(0).get_my_decimal(0).to_raw_bytes();
    assert_ne!(expected, raw);

    // The group key need not be output slot zero. Feed the same working
    // value to a subtotal and the key to check the column mask.
    let types = [sum.ret_type().clone(), first.ret_type().clone()];
    let keys = decimal_output_scales(&[sum, first]);
    assert_eq!(keys.as_ref(), &[(1, i32::from(raw[2]))]);
    let field = |name, ty: &FieldType| {
        DecimalIntermediateLayout::Words
            .arrow_field(name, true, field_type(ty).unwrap())
            .unwrap()
    };
    let schema = Arc::new(ArrowSchema::new(vec![
        field("other", &types[0]),
        field("key", &types[1]),
    ]));
    let statement = crate::StatementMemory::new(1 << 26, tidb_vardef::OomAction::Log, 1);
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    let values = tiforth_window_values::read_words(&input, 0, None, &memory).unwrap();
    let page = RecordBatch::try_new(schema.clone(), vec![values.clone(), values]).unwrap();
    let mut result = Chunk::new(&types, 1, 1);
    write_page(
        &page,
        0..1,
        PageOutput::aggregate(&schema, &keys),
        &types,
        &mut result,
        &OutputCheck::default(),
        &Boundary::default(),
    )
    .unwrap();
    assert_eq!(result.num_rows(), 1);
    assert_eq!(result.get_row(0).get_my_decimal(0).to_raw_bytes(), raw);
    let got = result.get_row(0).get_my_decimal(1).to_raw_bytes();
    assert_eq!(got, expected);
    got
}

#[allow(clippy::too_many_arguments)]
fn write_selection_page(
    page: &RecordBatch,
    rows: std::ops::Range<usize>,
    output: PageOutput<'_>,
    native: &[FieldType],
    req: &mut Chunk,
    checked: &OutputCheck,
    slots: Option<&[usize]>,
    receipt: Receipt,
) -> Result<(), ExecError> {
    let schema = output.schema;
    let at = |index: usize| slots.map_or(index, |slots| slots[index]);
    let page = match receipt {
        // The rows this host receives must honour every declared NOT NULL
        // field. A NULL outside `rows`, such as one a Selection filtered
        // out, is allowed (docs/requirements.md#declared-not-null-at-host-receipt).
        Receipt::Host => tiforth_types::slice_as_declared(schema, page, rows).map_err(|code| {
            ExecError::internal(format!("TiForth SQL fragment output: {code:?}"))
        })?,
        // Rows read inside the fragment keep their physical validity.
        Receipt::Fragment => {
            if rows.start > rows.end || rows.end > page.num_rows() {
                return Err(ExecError::internal("TiForth SQL fragment page range"));
            }
            page.slice(rows.start, rows.len())
        }
    };
    let page = &page;
    let rows = 0..page.num_rows();
    if page.num_columns() != slots.map_or(req.num_cols(), <[usize]>::len)
        || slots.is_some_and(|slots| {
            slots
                .iter()
                .any(|&slot| slot >= req.num_cols() || slot >= native.len())
        })
    {
        return Err(ExecError::internal(
            "TiForth SQL fragment output schema mismatch",
        ));
    }
    if !checked.0.load(std::sync::atomic::Ordering::Relaxed) {
        // Chunk stores BinaryJSON as the same type-code byte and payload, so
        // a binary field is JSON exactly when its native type is. The page
        // carries the declared fields (`slice_as_declared`), or its own
        // (`write_fragment_page`).
        for (index, field) in schema.fields().iter().enumerate() {
            if *field.data_type() == DataType::Binary
                && (native[at(index)].code() == FieldTypeCode::Json)
                    != tiforth_sql_push::window::is_json_field(field)
            {
                return Err(ExecError::internal("TiForth SQL JSON encoding mismatch"));
            }
        }
        checked.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // A fixed-width column whose Arrow values are its Chunk cells (BIGINT,
    // BIGINT UNSIGNED, FLOAT, DOUBLE, TIME's nanoseconds), and the byte
    // columns, append each page's rows at once (`Chunk::append_fixed_cells`,
    // `Chunk::append_var_cells`), leaving the Chunk as the row appends do; a
    // declared-width integer or BOOLEAN widens into the cells it writes.
    for (index, column) in page.columns().iter().enumerate() {
        let slot = at(index);
        if let Some(ints) = column.as_any().downcast_ref::<Int64Array>() {
            if !append_cells(req, slot, ints, &rows) {
                append_ints(req, slot, ints.iter().skip(rows.start).take(rows.len()));
            }
        } else if let Some(storage) =
            tiforth_types::IntegerStorage::from_data_type(column.data_type())
                .filter(|storage| !storage.is_wide())
        {
            // A declared-width integer (#bootstrap:#130) widens into its
            // 8-byte Chunk cell; the word keeps an unsigned value's bits.
            tiforth_types::with_integer_storage!(storage, T => {
                let values = tiforth_types::integer_array::<T>(column.as_ref())
                    .map_err(|_| ExecError::internal("invalid TiForth SQL integer output"))?;
                if fixed_width(req, slot, 8) {
                    let natives = &values.values()[rows.clone()];
                    req.append_fixed_cells(slot, rows.len(), batch_validity(values, rows.start), |cells| {
                        for (cell, value) in cells.chunks_exact_mut(8).zip(natives) {
                            cell.copy_from_slice(&T::word(*value).to_ne_bytes());
                        }
                    });
                } else {
                    append_ints(
                        req,
                        slot,
                        values.iter().skip(rows.start).take(rows.len()).map(|v| v.map(T::word)),
                    );
                }
            })
        } else if let Some(bools) = column.as_any().downcast_ref::<BooleanArray>() {
            if fixed_width(req, slot, 8) {
                req.append_fixed_cells(
                    slot,
                    rows.len(),
                    batch_validity(bools, rows.start),
                    |cells| {
                        for (row, cell) in rows.clone().zip(cells.chunks_exact_mut(8)) {
                            cell.copy_from_slice(&i64::from(bools.value(row)).to_ne_bytes());
                        }
                    },
                );
            } else {
                append_ints(
                    req,
                    slot,
                    bools
                        .iter()
                        .skip(rows.start)
                        .take(rows.len())
                        .map(|v| v.map(i64::from)),
                );
            }
        } else if let Some(values) = column.as_any().downcast_ref::<BinaryArray>() {
            // Preserve the SQL NULL bitmap and copy valid codec bytes as cells.
            let code = native[slot].code();
            let reordered = cfg!(target_endian = "big")
                && matches!(code, FieldTypeCode::Enum | FieldTypeCode::Set);
            if !reordered && !req.column(slot).is_fixed() {
                // A NULL is an empty cell whatever its Arrow slot holds.
                let offsets = &values.value_offsets()[rows.start..rows.end + 1];
                req.append_var_cells(
                    slot,
                    values.value_data(),
                    offsets,
                    batch_validity(values, rows.start),
                );
                continue;
            }
            for v in values.iter().skip(rows.start).take(rows.len()) {
                match v {
                    Some(v) if reordered => {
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
            if append_cells(req, slot, values, &rows) {
                continue;
            }
            for v in values.iter().skip(rows.start).take(rows.len()) {
                match v {
                    Some(v) => req.append_uint64(slot, v),
                    None => req.append_null(slot),
                }
            }
        } else if let Some(values) = column.as_any().downcast_ref::<Float32Array>() {
            if append_cells(req, slot, values, &rows) {
                continue;
            }
            for value in values.iter().skip(rows.start).take(rows.len()) {
                match value {
                    Some(value) => req.append_float32(slot, value),
                    None => req.append_null(slot),
                }
            }
        } else if let Some(values) = column.as_any().downcast_ref::<Float64Array>() {
            if append_cells(req, slot, values, &rows) {
                continue;
            }
            for v in values.iter().skip(rows.start).take(rows.len()) {
                match v {
                    Some(v) => req.append_float64(slot, v),
                    None => req.append_null(slot),
                }
            }
        } else if let Some(values) = column.as_any().downcast_ref::<DurationNanosecondArray>() {
            // A TIME cell is its nanosecond count (`append_duration`).
            if append_cells(req, slot, values, &rows) {
                continue;
            }
            for value in values.iter().skip(rows.start).take(rows.len()) {
                match value {
                    Some(value) => req.append_duration(
                        slot,
                        tidb_datatype::MySqlDuration::from_raw_parts(value, native[slot].decimal()),
                    ),
                    None => req.append_null(slot),
                }
            }
        } else if matches!(
            column.data_type(),
            DataType::Decimal128(_, _) | DataType::Decimal256(_, _)
        ) || (matches!(column.data_type(), DataType::FixedSizeBinary(_))
            && native[slot].code() == FieldTypeCode::NewDecimal)
        {
            tiforth_window_values::write_decimal(
                schema.field(index),
                column.as_ref(),
                rows.clone(),
                slot,
                req,
                output.decimal_write(index),
            )?;
        } else if let Some(values) = column.as_any().downcast_ref::<ListArray>() {
            if native[slot].code() != FieldTypeCode::VectorFloat32 || native[slot].is_array() {
                return Err(ExecError::internal(
                    "invalid TiForth SQL VectorFloat32 field",
                ));
            }
            let mut encoded = Vec::new();
            for row in rows.clone() {
                match tiforth_types::vector_float32_at(values, row)
                    .map_err(|e| ExecError::internal(e.to_string()))?
                {
                    Some(values) => {
                        encoded.clear();
                        tiforth_types::append_tidb_vector_float32::<std::convert::Infallible>(
                            values,
                            |bytes| {
                                encoded.extend_from_slice(bytes);
                                Ok(())
                            },
                        )
                        .expect("append to native vector cell");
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
            // DATE, DATETIME and TIMESTAMP cells from the packed values in
            // one batch (`write_civil`).
            tiforth_window_values::write_civil(
                values,
                packed,
                rows.clone(),
                kind,
                native[slot].decimal().max(0),
                slot,
                req,
            )?;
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
    // A fused Projection above it: the single task's extra read stops here.
    hold: Option<Arc<PrimeHold>>,
}

/// The extra read a full parent makes at the end of a child chunk, for a
/// fused FilterProjection with one task (#17). The native SelectionExec
/// reads its child's next chunk and evaluates its filter there; the
/// ProjectionExec above it evaluates the survivors in its next Next. While
/// the writer primes that read, the Selection holds its output and parks,
/// so the run stops before the Projection; the next Next resumes it first.
#[derive(Default)]
struct PrimeHold(Mutex<HoldState>);

#[derive(Default)]
struct HoldState {
    priming: bool,
    held: Option<OpOutput<Batch>>,
    resumer: Option<SharedResumer>,
}

impl PrimeHold {
    fn priming(&self, priming: bool) {
        self.0.lock().unwrap().priming = priming;
    }

    /// The Selection holds the primed read's output.
    fn parked(&self) -> bool {
        self.0.lock().unwrap().resumer.is_some()
    }

    /// Resume a parked Selection: BP re-enters it and its output goes on.
    fn release(&self) {
        let resumer = self.0.lock().unwrap().resumer.take();
        if let Some(resumer) = resumer {
            resumer.resume();
        }
    }

    /// The run is closing: drop the held page and resume nothing.
    fn clear(&self) {
        let mut state = self.0.lock().unwrap();
        state.held = None;
        state.resumer = None;
    }
}

impl PipeOperator<TiForthTypes> for NativeBatchSelection {
    fn name(&self) -> &str {
        PipeOperator::<TiForthTypes>::name(&self.pipe)
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        if let Some(held) = self
            .hold
            .as_ref()
            .and_then(|hold| hold.0.lock().unwrap().held.take())
        {
            // Resumed by the next Next: BP re-enters a parked pipe with no input.
            debug_assert!(input.is_none());
            return Ok(held);
        }
        let output = self.pipe.pipe(ctx, task, input)?;
        // A run ending before a rejected row still leaves a physical row
        // for SelectionExec's full-parent check.
        self.at_input_end
            .store(matches!(output, OpOutput::PipeEven(_)), Ordering::Relaxed);
        if let Some(hold) = &self.hold {
            let mut state = hold.0.lock().unwrap();
            if state.priming
                && matches!(
                    output,
                    OpOutput::PipeEven(_) | OpOutput::SourcePipeHasMore(_)
                )
            {
                let resumer = ctx.make_resumer()?;
                state.held = Some(output);
                state.resumer = Some(resumer.clone());
                return Ok(OpOutput::Blocked(resumer));
            }
        }
        Ok(output)
    }
}

struct Run {
    // Joined before the child's input is released.
    run: Option<StatementRound>,
    input: Arc<NativeInput<TiForthTypes>>,
    reader: Arc<Mutex<FragmentRead>>,
    // The delivered pages' owner: the top Projection's outputs.
    delivered: Arc<ProjectionOutputMemory>,
    // Of each member below the root, from the lowest up.
    meters: Vec<Arc<MemberMeter>>,
    pages: usize,
    reported_eof: bool,
    held: HeldError,
    native_batch_end: Option<Arc<AtomicBool>>,
    // A fused Projection's Selection, where that end's read stops.
    prime_hold: Option<Arc<PrimeHold>>,
    // The writer fills its chunk across pages (a batched native Selection).
    fill: bool,
    // The child is read in full chunks whatever the writer's demand: into
    // a native SelectionExec's own child chunk.
    full_reads: bool,
    // Several tasks: the writer's Next their work counts toward.
    charge: Option<Arc<NextCharge>>,
    // Several tasks: their reads are held until the first Next.
    reads_held_until_next: bool,
    // The members' own charges (`NativeCharge`), from the lowest up, and
    // the floors the first Next sets (the native parallel path's chunks).
    floors: Vec<Arc<ChargeFloor>>,
    first_next_floors: Vec<(Arc<ChargeFloor>, i64)>,
}

impl Drop for Run {
    fn drop(&mut self) {
        if let Some(hold) = &self.prime_hold {
            hold.clear();
        }
        // No step of the run, and so no read, runs after the producer joins.
        drop(self.run.take());
        lock_read(&self.reader).input = None;
        // The native Close releases its chunks: what stays charged is the
        // pages still alive, until they are dropped.
        for floor in &self.floors {
            floor.set_floor(0);
        }
    }
}

/// The error a Next met after it had filled rows into its chunk. They reach
/// the client before it, as every row before a failing one does (TiForth
/// docs/requirements.md, "Design decisions at semantic boundaries"): that
/// Next returns them, and the next one gets the error from the run, which
/// keeps it. A parent that needs no more rows, as a LIMIT that has its own,
/// sees neither the error nor the conditions reported on the way to it, held
/// here.
#[derive(Default)]
struct HeldError(Vec<tidb_context::SqlWarn>);

impl HeldError {
    /// Holds `error`, met with `rows` rows filled and `reported` conditions
    /// in `ctx`, or returns it. A stopped statement fails at once, and so
    /// does a failed read of the child: the server repeats a statement whose
    /// read failed only while the client has no row of it.
    fn hold(
        &mut self,
        error: ExecError,
        rows: usize,
        reported: usize,
        read_failed: bool,
        statement: &crate::StatementMemory,
        ctx: &crate::StmtContext,
    ) -> Result<(), ExecError> {
        if rows == 0 || read_failed || statement.check().is_err() {
            return Err(error);
        }
        self.0 = ctx.split_off_warnings(reported);
        Ok(())
    }

    /// The next Next: the conditions precede the error it is about to get.
    fn release(&mut self, ctx: &crate::StmtContext) {
        if !self.0.is_empty() {
            ctx.extend_warnings(std::mem::take(&mut self.0));
        }
    }
}

fn lock_read(reader: &Mutex<FragmentRead>) -> std::sync::MutexGuard<'_, FragmentRead> {
    reader
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The fragment's native child as the run's read service calls it, on
/// whichever thread runs the read step: in a strictly on-demand run of one
/// task, usually the SQL session thread waiting for the page.
struct FragmentRead {
    reader: Option<Box<dyn Executor>>,
    statement: crate::StatementMemory,
    label: &'static str,
    ids: Arc<str>,
    // The input edge of the route it reads (`Boundary::inlet`).
    edge: u32,
    // Set while a run is open.
    input: Option<FragmentInput>,
    // The child chunks the native operators above the reading one take at
    // their Open and the fragment only holds (`ChildChunks`): from its
    // Open until the next, as native holds them.
    _held: Vec<Chunk>,
}

struct FragmentInput {
    // None until the first read for a Projection on the native parallel
    // path, whose workers' chunks exist only from the first Next.
    chunk: Option<Chunk>,
    // How that chunk is taken: as the native executor whose child chunk it
    // is takes it (`ChildChunks`).
    child_chunks: ChildChunks,
    chunk_charge: ChunkCharge,
    // On a fused recursive entry both operators follow the copy supplied
    // by CTETable, which replaces the input on every nonempty read.
    cte_projection_floor: Option<Arc<ChargeFloor>>,
    schema: SchemaRef,
    memory: HostMemory,
    // The fragment's conversions (`SqlFragment::boundary`).
    boundary: Arc<Boundary>,
    // The lowest member's, when the fragment has another above it.
    meter: Option<Arc<MemberMeter>>,
    // The lowest member is a native SelectionExec with no Projection above:
    // its own child chunk takes no demand.
    standalone_selection: bool,
    max_chunk_size: usize,
    // Set by the writer for each Next: the child's row demand, and the RU
    // input meter of the Next waiting for these rows.
    read_limit: usize,
    // The fragment's Limits: once one has its rows, the child is read no
    // more, as the native LimitExec stops pulling. Those below every
    // Selection also bound the rows a read asks for, as the native
    // LimitExec does its child's.
    limits: Vec<Arc<tiforth_operator::limit::Limit>>,
    bounding: Vec<Arc<tiforth_operator::limit::Limit>>,
    // A segment of Limits alone.
    own_rows: Option<OwnRows>,
    next_io: Option<Arc<ruv2::NextIoAcc>>,
    // Several tasks: where the child's rows count instead of `next_io`.
    charge: Option<Arc<NextCharge>>,
    // The BP task the current read is for.
    task: usize,
    reads: usize,
    input_eof: bool,
    read_failed: bool,
}

/// What a segment of Limits alone reads of its child (`Binding::own_columns`).
/// TiForth gets the number of each row and answers with those its Limits
/// pass; the host hands up the cells of its own chunk. They never leave the
/// host, so a stored NULL under a declared NOT NULL column comes back as
/// native returns it, as a window's passthrough columns do
/// (docs/requirements.md#declared-not-null-at-host-receipt).
struct OwnRows {
    schema: SchemaRef,
    /// The child's columns the segment hands up; `swap` moves them whole
    /// where they are not all of its columns in their order.
    columns: Vec<usize>,
    swap: Option<tidb_chunk::chunk_util::ColumnSwapHelper>,
    /// The number of the current chunk's first row, and of the next one's.
    first: i64,
    next: i64,
}

impl OwnRows {
    fn new(columns: Vec<usize>, input: usize) -> Self {
        let own = columns.iter().copied().eq(0..input);
        Self {
            schema: Arc::new(ArrowSchema::new(vec![Field::new(
                "row",
                DataType::Int64,
                false,
            )])),
            swap: (!own).then(|| tidb_chunk::chunk_util::ColumnSwapHelper::new(&columns)),
            columns,
            first: 0,
            next: 0,
        }
    }

    /// The page of the numbers of the `rows` rows just read.
    fn page(&mut self, rows: usize, memory: &HostMemory) -> Result<Arc<RecordBatch>, ArrowError> {
        self.first = self.next;
        self.next += rows as i64;
        let mut numbers = admitted::<i64>(rows, memory, input_sites::VALUES)?;
        for (cell, number) in numbers.as_mut_slice().iter_mut().zip(self.first..) {
            *cell = number;
        }
        let numbers = Int64Array::new(numbers.freeze(), None);
        RecordBatch::try_new(self.schema.clone(), vec![Arc::new(numbers)]).map(Arc::new)
    }

    /// Hands up in `req` the rows of `chunk`, the one read last, whose
    /// numbers `page` holds. As the native LimitExec, it moves the columns
    /// where the rows start the chunk and copies the cells otherwise.
    fn hand_up(
        &self,
        page: &RecordBatch,
        chunk: &mut Chunk,
        req: &mut Chunk,
    ) -> Result<(), ExecError> {
        let rows = page.num_rows();
        chunk.reconstruct();
        let start = page
            .columns()
            .first()
            .and_then(|numbers| numbers.as_any().downcast_ref::<Int64Array>())
            .and_then(|numbers| numbers.values().first())
            .and_then(|number| usize::try_from(number - self.first).ok())
            .filter(|start| start + rows <= chunk.num_rows())
            .ok_or_else(|| {
                ExecError::internal("a TiForth Limit answered rows its host does not hold")
            })?;
        if start == 0 {
            if rows < chunk.num_rows() {
                chunk.truncate_to(rows);
            }
            let Some(swap) = &self.swap else {
                req.swap_columns(chunk);
                return Ok(());
            };
            return swap.swap_columns(chunk, req).map_err(ExecError::internal);
        }
        let columns = chunk.prune(&self.columns);
        req.append_range_from(&columns, start, start + rows);
        Ok(())
    }
}

impl FragmentRead {
    fn child(&self) -> &dyn Executor {
        self.reader.as_deref().expect("a supplied fragment child")
    }
}

impl NativeRead for FragmentRead {
    fn read_for(&mut self, task: usize) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        self.input.as_mut().expect("an open fragment input").task = task;
        self.read()
    }

    fn read(&mut self) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        let input = self.input.as_mut().expect("an open fragment input");
        if input
            .limits
            .iter()
            .any(|limit| limit.remaining_input() == 0)
        {
            input.input_eof = true;
            return Ok(None);
        }
        // Only the TCP proof installs this gate. Pause a later native
        // input outside BP, without changing when the writer flushes.
        if self.label == "FilterProjection" && input.reads == 64 {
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
            let chunk = input
                .child_chunks
                .take_read(self.reader.as_deref().expect("an open child"));
            let usage = chunk.memory_usage();
            input.chunk = Some(chunk);
            input.chunk_charge.consume(usage);
        }
        let chunk = input.chunk.as_mut().expect("the fragment's child chunk");
        if !input.standalone_selection {
            let demand = input
                .bounding
                .iter()
                .map(|limit| usize::try_from(limit.remaining_input()).unwrap_or(usize::MAX))
                .fold(input.read_limit, usize::min);
            chunk.set_required_rows(
                isize::try_from(demand).unwrap_or(isize::MAX),
                input.max_chunk_size,
            );
        }
        let previous_bytes = chunk.memory_usage();
        // Several tasks: the child's rows count toward the Next running when
        // the read returns (`NextCharge`).
        let charged = (input.meter.is_none() && input.charge.is_some())
            .then(|| Arc::new(ruv2::NextIoAcc::default()));
        let fetched = {
            // The lowest member's child input stays pending until its handoff
            // to the member above it; the root's counts toward the waiting
            // Next.
            let _scope = match (&input.meter, &charged) {
                (Some(meter), _) => meter.reader_scope(input.task),
                (None, Some(read)) => ruv2::with_next_io_acc(Some(read.clone())),
                (None, None) => ruv2::with_next_io_acc(input.next_io.clone()),
            };
            self.reader
                .as_deref_mut()
                .expect("an open child")
                .next(chunk)
        };
        if let (Some(read), Some(charge)) = (&charged, &input.charge) {
            charge.absorb(read);
        }
        let bytes = chunk.memory_usage();
        input.chunk_charge.consume(bytes - previous_bytes);
        input.read_failed = fetched.is_err();
        fetched?;
        if let Some(floor) = &input.cte_projection_floor {
            if bytes != previous_bytes {
                floor.charge_floor(&self.statement, bytes);
            }
        }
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
            if self.label == "FilterProjection" {
                sql_proof_trace!(
                    "TiForth SQL FilterProjection reader_eof {} reads={}",
                    self.ids,
                    input.reads
                );
            }
            Ok(None)
        } else if let Some(own) = &mut input.own_rows {
            let rows = chunk.num_rows();
            input
                .boundary
                .inlet(self.edge)
                .convert_in(|| own.page(rows, &input.memory))
                .map(Some)
                .map_err(|e| diagnostic(&self.statement, e))
        } else {
            input_selection_page(
                chunk,
                &input.schema,
                self.reader
                    .as_deref()
                    .expect("an open child")
                    .ret_field_types(),
                &input.memory,
                // A fragment reads its one child.
                input.boundary.inlet(self.edge),
            )
            .map(Some)
            .map_err(|e| diagnostic(&self.statement, e))
        }
    }
}

struct SqlFragment {
    cte_delta: bool,
    inner: Option<Box<inner::Worker<inner::Expressions>>>,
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
    // The fragment's conversions in and out, which its root reports
    // (`RouteStats::boundary`).
    boundary: Arc<Boundary>,
    // BP tasks (`Binding::pull_tasks`).
    tasks: usize,
    // Tests: called on each input of the Selection and of the Projection.
    #[cfg(test)]
    hooks: tiforth_sql_push::TestHooks,
}

/// The statement snapshot every TiForth task of this statement evaluates
/// under, from the statement context's values (`settings_from_session`).
///
/// TEMPORARY: the time zone is always UTC. Before the shared binding no
/// statement zone reached a TiForth Projection or Selection, and every
/// TiForth aggregate binds with `CivilTimeZone::UTC`; no call the planner
/// binds reads it (CastTimeAsInt with fractional seconds stays native). The
/// time-zone task after #refine:#69 passes `ctx.time_zone()` instead.
///
/// The statement clock is absent: the planner binds no call that reads it,
/// and taking it here would fix Go's lazy statement clock early.
fn statement_context(ctx: &crate::StmtContext) -> Result<Arc<StatementContext>, ExecError> {
    use tidb_exprctx::{BlockEncryptionMode as Mode, Columns, ErrorLevel};
    use tiforth_types::statement::SourceErrorLevel as Level;
    let level = |l| match l {
        ErrorLevel::Warn => Level::Warn,
        ErrorLevel::Ignore => Level::Ignore,
        ErrorLevel::Error => Level::Error,
    };
    let invalid = |e: &dyn std::fmt::Debug| {
        ExecError::internal(format!("invalid TiForth statement settings: {e:?}"))
    };
    let settings = settings_from_session(&WireSessionSettings {
        sql_mode: ctx.session_sql_mode().0 as u64,
        type_flags: ctx.type_flags().bits(),
        pushdown_flags: ctx.push_down_flags(),
        // The pinned native expression Columns context exposes these three
        // groups. Only Truncate is consulted by the attached conversion; the
        // other four groups belong to native DML/table handling, not this
        // evaluator, and keep errctx's strict zero-value default.
        truncate_level: level(ctx.truncate_level()),
        bad_null_level: level(ctx.bad_null_level()),
        divided_by_zero_level: level(ctx.division_by_zero_level()),
        time_zone: WireTimeZone::OffsetSeconds(0),
        now: None,
        div_precision_increment: u64::from(ctx.div_precision_increment()),
        // A negative value is out of range: the conversion declines it.
        default_week_format: u64::try_from(ctx.default_week_format()).unwrap_or(u64::MAX),
        max_allowed_packet: ctx.max_allowed_packet(),
        block_encryption_mode: match ctx.block_encryption_mode() {
            Mode::Aes128Ecb => "aes-128-ecb",
            Mode::Aes192Ecb => "aes-192-ecb",
            Mode::Aes256Ecb => "aes-256-ecb",
            Mode::Aes128Cbc => "aes-128-cbc",
            Mode::Aes192Cbc => "aes-192-cbc",
            Mode::Aes256Cbc => "aes-256-cbc",
            Mode::Aes128Ofb => "aes-128-ofb",
            Mode::Aes192Ofb => "aes-192-ofb",
            Mode::Aes256Ofb => "aes-256-ofb",
            Mode::Aes128Cfb => "aes-128-cfb",
            Mode::Aes192Cfb => "aes-192-cfb",
            Mode::Aes256Cfb => "aes-256-cfb",
        },
    })
    .map_err(|e| invalid(&e))?;
    StatementContext::try_from(settings)
        .map(Arc::new)
        .map_err(|e| invalid(&e))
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

/// `config` with `report` as `stmt`'s reporter of its conditions. A
/// condition's text is rendered here, with the parameter values of this
/// execution: its call is bound once for every execution of a cached plan.
fn reporting(
    mut config: ExpressionConfig,
    stmt: &crate::StmtContext,
    report: impl Fn(usize, ConditionLevel, RenderedCondition<'_>) -> Result<(), KernelError>
        + Send
        + Sync
        + 'static,
) -> ExpressionConfig {
    let parameters = stmt.prepared_params().cloned();
    config.statement.diagnostics = Some(BatchReporter::forward(move |row, level, condition| {
        tiforth_binding::with_parameter_values(parameters.as_ref(), || {
            condition.with_rendered(|ready| report(row, level, ready))
        })
    }));
    config
}

fn mysql_condition(report: RenderedCondition<'_>) -> Option<tidb_terror::MysqlError> {
    use tidb_datatype::types_errors::{
        ERR_CAST_AS_SIGNED_OVERFLOW, ERR_INVALID_JSON_TEXT, ERR_OVERFLOW, ERR_TRUNCATED,
        ERR_TRUNCATED_WRONG_VAL,
    };
    use tidb_expr::expression_errors::ERR_DIVISION_BY_ZERO;
    if report.template.template_id == tiforth_functions::scalar::SCALAR_RENDERED_DIAGNOSTIC {
        let [message] = report.byte_args else {
            return None;
        };
        if report.template.signed_args != [0; 2] {
            return None;
        }
        let message = tidb_hack::raw_bytes::bytes_to_str(message).into_owned();
        let error = tidb_terror::MysqlError::from_parts(
            report.template.mysql_code,
            report.template.sqlstate,
            message,
        );
        return Some(error.from_evaluation());
    }
    let error = if let Some(condition) = IntegerCondition::from_report(report) {
        match condition {
            IntegerCondition::Truncated(value) => {
                if std::str::from_utf8(value).is_err() {
                    sql_proof_trace!(
                        "TiForth SQL condition 1292 operand_hex={}",
                        OperandHex(value)
                    );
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
                    sql_proof_trace!(
                        "TiForth SQL condition 1292 operand_hex={}",
                        OperandHex(value)
                    );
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
                ERR_TRUNCATED_WRONG_VAL
                    .fast_gen("Incorrect time value: '%s'", &[value.as_ref().into()])
            }
            NumericCondition::UnsignedOverflow(_) | NumericCondition::BareOverflow => {
                ERR_OVERFLOW.generate(String::from_utf8(condition.message()).ok()?)
            }
            NumericCondition::DoubleArithmeticOverflow(_)
            | NumericCondition::DecimalArithmeticOverflow(_) => {
                let message = condition.message();
                ERR_OVERFLOW.generate(tidb_hack::raw_bytes::bytes_to_str(&message).into_owned())
            }
            NumericCondition::DividedByZero => ERR_DIVISION_BY_ZERO.clone(),
            NumericCondition::DecimalRoundTruncated => ERR_TRUNCATED.clone(),
            NumericCondition::DoubleOverflow(rounded) => {
                let value = tidb_datatype::format_float_g_shortest(rounded);
                ERR_OVERFLOW.generate(format!("constant {value} overflows bigint"))
            }
        }
    } else if report.template.mysql_code == 1406
        && report.template.sqlstate == *b"22001"
        && report.template.template_id == 1406
        && report.byte_args.is_empty()
    {
        let [flen, data_len] = report.template.signed_args;
        if flen < 0 || data_len <= flen {
            return None;
        }
        tidb_datatype::types_errors::ERR_DATA_TOO_LONG.generate(format!(
            "Data Too Long, field len {flen}, data len {data_len}"
        ))
    } else if report.template.mysql_code == 3140
        && report.template.sqlstate == *b"22032"
        && report.template.template_id == 3140
        && report.template.signed_args == [0; 2]
    {
        let [message] = report.byte_args else {
            return None;
        };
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

// What a member below the segment's root counts as its native executor's
// Next does: the rows it read, those it hands the member above it, and its
// basic stats. A native Selection Next can read several rejected batches
// before it returns. Keep those child receipts pending until the equivalent
// successful handoff (or EOF); a failed read/predicate must not commit them.
pub(in crate::driver::physical_builder) struct MemberMeter {
    cache: Option<ruv2::Ruv2NextCache>,
    // The meter of the member above it, whose input its handoffs are; the
    // segment root's input counts toward its Next (`parent`, `charge`).
    above: Option<Arc<MemberMeter>>,
    // Per BP task: the rows its reads returned since its last handoff. A
    // task hands off only after its own read returned, so no read counts
    // toward a handoff it missed (#refine:#49 B2 PR3).
    inputs: Vec<std::sync::Mutex<Arc<ruv2::NextIoAcc>>>,
    // The RU input meter of the Next the handoff is for, set for each Next:
    // a step may run on another thread. Of a run that only a waiting Next
    // drives.
    parent: std::sync::Mutex<Option<Arc<ruv2::NextIoAcc>>>,
    // Several tasks: where their handoffs count instead of `parent`.
    charge: Option<Arc<NextCharge>>,
    // Its basic stats, when collected (#17).
    stats: Option<Arc<super::tiforth_route_stats::SegmentStats>>,
    loops: MemberLoops,
    // The rows a LIMIT above it still asks for (`demands`): a page can hold
    // more, which its native executor would not hand up.
    asked: Option<AtomicUsize>,
    // Its output columns, where its pages carry row numbers (`OwnRows`).
    width: Option<usize>,
}

/// What counts as one Next of a member's native executor.
enum MemberLoops {
    /// Each handoff.
    Handoff,
    /// Each Next of the writer that delivered rows: it fills its chunk
    /// across handoffs, as the native SelectionExec does under its parent's
    /// Next.
    WriterNext,
    /// Each `chunk` rows handed up, and the rest at the end: the native
    /// executor fills the chunks the operator above reads. `rows`: those
    /// handed up so far.
    Filled { chunk: usize, rows: AtomicUsize },
}

impl MemberLoops {
    fn filled(meta: &ExecutorMeta) -> Self {
        Self::Filled {
            chunk: meta.max_chunk_size().max(1),
            rows: AtomicUsize::new(0),
        }
    }

    /// The loops a handoff of `rows` rows ends.
    fn handoff(&self, rows: usize) -> usize {
        match self {
            Self::Handoff => 1,
            Self::WriterNext => 0,
            Self::Filled { chunk, rows: total } => {
                let before = total.fetch_add(rows, Ordering::Relaxed);
                (before + rows) / chunk - before / chunk
            }
        }
    }

    /// The loops of the member's end: the last rows' and the empty one.
    fn end(&self) -> usize {
        match self {
            Self::Handoff | Self::WriterNext => 1,
            Self::Filled { chunk, rows } => {
                1 + usize::from(rows.load(Ordering::Relaxed) % chunk != 0)
            }
        }
    }
}

impl MemberMeter {
    fn reader_scope(&self, task: usize) -> ruv2::NextIoAccGuard {
        ruv2::with_next_io_acc(Some(self.inputs[task].lock().unwrap().clone()))
    }

    // BP calls the next pipe in the same task before returning to the host.
    // Commit here, not when Projection succeeds or the host takes its page.
    fn handoff(&self, task: usize, rows: usize, width: usize) {
        let width = self.width.unwrap_or(width);
        let rows = self.asked.as_ref().map_or(rows, |asked| {
            let take = |left: usize| Some(left.saturating_sub(rows));
            let left = asked.try_update(Ordering::Relaxed, Ordering::Relaxed, take);
            left.unwrap_or_default().min(rows)
        });
        let inputs = std::mem::take(&mut *self.inputs[task].lock().unwrap());
        self.record(task, &inputs, rows, width, self.loops.handoff(rows));
    }

    /// A Next that filled its chunk across handoffs delivered rows: one
    /// native Selection Next.
    fn delivered_next(&self) {
        if let (MemberLoops::WriterNext, Some(stats)) = (&self.loops, &self.stats) {
            stats.handed_up(1, 0);
        }
    }

    /// The handoff of the fragment's end, once every task has finished:
    /// the reads no handoff took yet, with no row.
    fn handoff_end(&self) {
        if self.inputs.len() == 1 {
            let inputs = std::mem::take(&mut *self.inputs[0].lock().unwrap());
            return self.record(0, &inputs, 0, 0, self.loops.end());
        }
        let inputs = ruv2::NextIoAcc::default();
        for task in &self.inputs {
            let read: Arc<ruv2::NextIoAcc> = std::mem::take(&mut *task.lock().unwrap());
            inputs.absorb(&read);
        }
        self.record(0, &inputs, 0, 0, self.loops.end());
    }

    fn record(
        &self,
        task: usize,
        inputs: &ruv2::NextIoAcc,
        rows: usize,
        width: usize,
        loops: usize,
    ) {
        if let Some(stats) = &self.stats {
            stats.handed_up(loops, rows);
        }
        match (&self.above, &self.charge) {
            (Some(above), _) => above.inputs[task].lock().unwrap().add_input(rows, width),
            (None, Some(charge)) => charge.add_input(rows, width),
            (None, None) => {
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

/// Where a pull run of several tasks counts its child's rows and the
/// handoffs of the member below its root (#refine:#49 B2 PR3): toward the writer's Next
/// running at the time, as the native ProjectionExec's fetcher reads inside
/// its parent's Next and forwards that Next's required rows. The tasks also
/// read between two Nexts; that work counts toward the next Next, so the
/// statement's totals are the native ones. (One task reads only while the
/// writer waits inside a Next, and counts there directly.)
#[derive(Default)]
pub(in crate::driver::physical_builder) struct NextCharge(std::sync::Mutex<NextChargeState>);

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
        self.0 .0.lock().unwrap().current = None;
    }
}

// Observe the real callbacks, including Selection's re-entry with None.
// This evidence belongs to the host experiment, not the computation pipes.
// `meter`: the member's, below the root.
fn observe(
    pipe: SharedPipeOp<TiForthTypes>,
    member: &'static str,
    meter: Option<Arc<MemberMeter>>,
    label: &'static str,
    ids: Arc<str>,
) -> SharedPipeOp<TiForthTypes> {
    struct Observed {
        pipe: SharedPipeOp<TiForthTypes>,
        member: &'static str,
        meter: Option<Arc<MemberMeter>>,
        label: &'static str,
        ids: Arc<str>,
    }
    impl Observed {
        fn handoff(&self, thread: ThreadId, batch: &Batch) {
            if let Some(meter) = &self.meter {
                meter.handoff(thread, batch.len(), batch.page().num_columns());
            }
        }
    }
    impl PipeOperator<TiForthTypes> for Observed {
        fn name(&self) -> &str {
            self.pipe.name()
        }
        fn pipe(
            &self,
            ctx: &TaskContext<TiForthTypes>,
            thread: ThreadId,
            input: Option<Batch>,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            let rows = input.as_ref().map_or(0, |batch| batch.len());
            let output = self.pipe.pipe(ctx, thread, input)?;
            let page = match &output {
                OpOutput::PipeEven(b) | OpOutput::SourcePipeHasMore(b) => Some(b),
                _ => None,
            };
            if let Some(batch) = page {
                self.handoff(thread, batch);
            }
            sql_proof_trace!(
                "TiForth SQL {} stage {} pipe={} input_rows={} result={} output_rows={}",
                self.label,
                self.ids,
                self.member,
                rows,
                output.label(),
                page.map_or(0, |batch| batch.len())
            );
            Ok(output)
        }
        fn has_drain(&self) -> bool {
            self.pipe.has_drain()
        }
        fn drain(
            &self,
            ctx: &TaskContext<TiForthTypes>,
            thread: ThreadId,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            let output = self.pipe.drain(ctx, thread)?;
            if let OpOutput::Finished(Some(batch)) = &output {
                self.handoff(thread, batch);
            }
            Ok(output)
        }
        fn implicit_source(&self) -> Option<broken_pipeline::SharedSourceOp<TiForthTypes>> {
            self.pipe.implicit_source()
        }
    }
    Arc::new(Observed {
        pipe,
        member,
        meter,
        label,
        ids,
    })
}

/// One opening of a fragment's members (`SqlFragment::configure`): their
/// pipes, from the lowest up, and what drives, charges and records them.
struct Opening {
    pipes: Vec<SharedPipeOp<TiForthTypes>>,
    charges: inner::Charges,
    // The native input's pages: their schema, and the lowest member's
    // memory.
    schema: SchemaRef,
    memory: HostMemory,
    limits: Vec<Arc<tiforth_operator::limit::Limit>>,
    bounding: Vec<Arc<tiforth_operator::limit::Limit>>,
    // The child's columns a segment of Limits alone hands up.
    own_columns: Option<Vec<usize>>,
    // As in `Run`.
    fill: bool,
    full_reads: bool,
    native_batch_end: Option<Arc<AtomicBool>>,
    prime_hold: Option<Arc<PrimeHold>>,
    charge: Option<Arc<NextCharge>>,
    meters: Vec<Arc<MemberMeter>>,
    delivered: Arc<ProjectionOutputMemory>,
    // Set as the input is taken (`SqlFragment::take_input`).
    floors: Vec<Arc<ChargeFloor>>,
    first_next_floors: Vec<(Arc<ChargeFloor>, i64)>,
}

impl SqlFragment {
    /// This opening's pipes over the child's output, reading `values`.
    fn configure(&mut self, values: inner::Bindings) -> Result<Opening, ExecError> {
        let child = lock_read(&self.reader);
        let fields = input_fields(child.child())
            .ok_or_else(|| ExecError::internal("TiForth SQL fragment input schema mismatch"))?;
        let input = LogicalSchema::new(&fields)
            .and_then(|schema| schema.with_layouts(&self.binding.input_layouts))
            .map_err(|e| diagnostic(&self.statement, format!("{e:?}")))?;
        let schema = page_schema(input);
        let own_columns = self.binding.own_columns(fields.len());
        let tasks = self.tasks;
        let binding = &self.binding;
        let inner::Pipes {
            config,
            operators,
            charges,
        } = match &mut self.inner {
            Some(inner) => {
                let template = inner
                    .compile(|| inner::Expressions::compile(binding, input, &self.statement))?;
                template.check_input(input)?;
                template.instance(values, tasks)
            }
            None => {
                inner::Expressions::compile(binding, input, &self.statement)?.pipes(values, tasks)
            }
        };
        // The input's pages are the lowest member's.
        let memory = charges.memory[0].clone();
        let (statement, stmt) = self.binding.statement_policy.clone();
        let sql_error = self.sql_error.clone();
        let warnings = stmt.clone();
        let report = move |_: usize, level, condition: RenderedCondition<'_>| {
            let error = mysql_condition(condition).ok_or(KernelError::TypeMismatch)?;
            match level {
                ConditionLevel::Warning => {
                    warnings.append_mysql_error(tidb_context::WarningLevel::Warning, &error)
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
        let config = reporting(config.context(statement), &stmt, report);
        let stages = &self.binding.stages;
        let below_root = self.binding.below_root();
        let place = self.binding.place;
        let filling = self.binding.filling_selection();
        let fill = filling.is_some();
        // With one task, also the read a full parent makes at the end of a
        // child chunk, where the Selection that fills it reads the child
        // itself. Several tasks read ahead of the writer, as the native
        // ProjectionExec's fetcher does.
        let native_batch_end = (filling == Some(0)
            && tasks == 1
            && place == Place::Whole
            && !self.binding.row_ordered(0))
        .then(|| Arc::new(AtomicBool::new(false)));
        // Under a Projection that read stops after the Selection.
        let prime_hold = (native_batch_end.is_some() && self.binding.first_projection().is_some())
            .then(|| Arc::new(PrimeHold::default()));
        // Several tasks, or a join's: the writer's Next their work counts
        // toward. An aggregate's work only while its Next waits.
        let charge = ((tasks > 1 && place == Place::Whole) || place == Place::AboveHashJoin)
            .then(|| Arc::new(NextCharge::default()));
        // Each member below the segment's root counts as its native
        // executor's Next (`MemberMeter`): a loop for each handoff, but,
        // from the Selection its parent's chunk is filled from up, one for
        // each Next that filled it. An aggregate's result comes in smaller
        // pages than the chunks its native executor fills.
        let filled = || MemberLoops::filled(&self.meta);
        let demands = self.binding.demands();
        let mut meters: Vec<Arc<MemberMeter>> = Vec::with_capacity(below_root);
        for (at, stage) in stages[..below_root].iter().enumerate().rev() {
            meters.push(Arc::new(MemberMeter {
                cache: stage.meter.clone(),
                above: meters.last().cloned(),
                inputs: (0..tasks).map(|_| Default::default()).collect(),
                parent: Default::default(),
                charge: charge.clone(),
                stats: stage.stats.clone(),
                loops: match (place, filling.is_none_or(|filling| at >= filling)) {
                    (Place::BelowHashAgg, true) if fill => filled(),
                    (Place::Whole, true) if fill => MemberLoops::WriterNext,
                    (Place::AboveHashAgg | Place::AboveHashJoin, true) => MemberLoops::WriterNext,
                    (Place::AboveHashAgg | Place::AboveHashJoin, false) => filled(),
                    _ => MemberLoops::Handoff,
                },
                asked: demands[at + 1].map(AtomicUsize::new),
                width: own_columns.as_ref().map(|stages| stages[at].len()),
            }));
        }
        meters.reverse();
        // The pipes, from the lowest member up. Each Projection charges its
        // own tracker and attributes its own outputs; the top one's pages
        // are those the writer takes.
        let mut pipes: Vec<SharedPipeOp<TiForthTypes>> = Vec::with_capacity(stages.len());
        let mut limits = Vec::new();
        let mut bounding = Vec::new();
        let mut full_reads = false;
        let mut delivered = Arc::new(ProjectionOutputMemory::default());
        for (at, (stage, operator)) in stages.iter().zip(operators).enumerate() {
            let pipe: SharedPipeOp<TiForthTypes> = match operator {
                inner::StagePipe::Selection(pipe) => {
                    let pipe = pipe
                        .with_compacted_survivors()
                        .with_config(config.clone())
                        .map_err(|e| diagnostic(&self.statement, e))?;
                    // Its pages are the delivered ones, where no Projection
                    // is above it.
                    delivered = Arc::new(ProjectionOutputMemory::with_floor(
                        charges.floors[at].clone(),
                    ));
                    let row_ordered = self.binding.row_ordered(at);
                    full_reads |= row_ordered || at > 0;
                    let pipe: SharedPipeOp<TiForthTypes> = match &native_batch_end {
                        Some(at_input_end) if at == 0 && !row_ordered => {
                            Arc::new(NativeBatchSelection {
                                pipe,
                                at_input_end: at_input_end.clone(),
                                hold: prime_hold.clone(),
                            })
                        }
                        _ => Arc::new(pipe),
                    };
                    #[cfg(test)]
                    let pipe = tiforth_sql_push::hooked(pipe, self.hooks.selection.as_ref());
                    pipe
                }
                // One instance for this round: its tasks share its counts.
                inner::StagePipe::Limit(limit, columns) => {
                    limits.push(limit.clone());
                    if !stages[..at].iter().any(FragmentStage::is_selection) {
                        bounding.push(limit.clone());
                    }
                    if own_columns.is_none() {
                        pipes.extend(limit_columns_pipe(columns));
                    }
                    limit
                }
                inner::StagePipe::Projection(projection) => {
                    let StageOperator::Projection { requirements, .. } = &stage.operator else {
                        return Err(ExecError::internal(
                            "a TiForth fragment stage is no Projection",
                        ));
                    };
                    let config = self.binding.projection_config(
                        requirements,
                        config.clone(),
                        self.sql_error.clone(),
                    );
                    #[cfg(test)]
                    let config = match self.hooks.projection_rows {
                        Some(rows) => config.slice(
                            tiforth_operator::expression_step::ExpressionSlice::Rows(rows),
                        ),
                        None => config,
                    };
                    let projection = projection
                        .with_config(config)
                        .map_err(|e| diagnostic(&self.statement, e))?;
                    delivered = Arc::new(ProjectionOutputMemory::with_floor(
                        charges.floors[at].clone(),
                    ));
                    let pipe: SharedPipeOp<TiForthTypes> = Arc::new(SqlProjectionPipe {
                        projection,
                        push: false,
                        statement: self.statement.clone(),
                        outputs: delivered.clone(),
                        pending_input: (0..tasks).map(|_| Mutex::default()).collect(),
                        ahead_of_error: (0..tasks).map(|_| AtomicBool::new(false)).collect(),
                        session_id: tidb_exprctx::Columns::connection_id(
                            &self.binding.statement_policy.1,
                        ),
                    });
                    #[cfg(test)]
                    let pipe = tiforth_sql_push::hooked(pipe, self.hooks.projection.as_ref());
                    pipe
                }
            };
            pipes.push(if below_root == 0 {
                pipe
            } else {
                observe(
                    pipe,
                    stage.operator.name(),
                    meters.get(at).cloned(),
                    self.label,
                    self.ids.clone(),
                )
            });
        }
        Ok(Opening {
            pipes,
            charges,
            schema,
            memory,
            limits,
            bounding,
            own_columns: own_columns.and_then(|mut stages| stages.pop()),
            fill,
            full_reads,
            native_batch_end,
            prime_hold,
            charge,
            meters,
            delivered,
            floors: Vec::new(),
            first_next_floors: Vec::new(),
        })
    }

    /// Takes the opened `child` as the members' input: its chunks, as the
    /// native operators the members stand for take theirs, `above` adding
    /// those of the operator that takes the top member's rows, and their
    /// charges.
    fn take_input(
        &self,
        child: &mut FragmentRead,
        opening: &mut Opening,
        above: impl FnOnce(ChildChunks) -> ChildChunks,
    ) -> Result<(), ExecError> {
        // The first Projection's own child chunk counts toward its charge;
        // a Selection's below it is the native SelectionExec's, charged at
        // Open.
        let stages = &self.binding.stages;
        let charges = &opening.charges;
        let first_projection = self.binding.first_projection();
        let chunk_charge = match (&charges.chunk, first_projection) {
            (Some(tracker), _) => ChunkCharge::Tracker(tracker.clone()),
            (None, Some(at)) => ChunkCharge::Floor {
                floor: charges.floors[at].clone().ok_or_else(|| {
                    ExecError::internal("a TiForth fragment Projection has no charge")
                })?,
                bytes: 0,
            },
            (None, None) => {
                return Err(ExecError::internal(
                    "a TiForth fragment's child chunk has no charge",
                ))
            }
        };
        let own_chunk = matches!(chunk_charge, ChunkCharge::Floor { .. });
        // The meta of the native ProjectionExec at a stage.
        let projection_meta = |at: usize| {
            stages[at]
                .output
                .as_ref()
                .map_or(&self.meta, |output| &output.meta)
        };
        // The chunk a native operator takes of its child's rows: a
        // ProjectionExec none from the pool on its parallel path; the
        // SelectionExec and the LimitExec one from the pool at Open.
        let taken = |at: usize| match stages[at].operator {
            StageOperator::Projection { .. } => {
                ChildChunk::of_projection(stages[at].native_workers, projection_meta(at))
            }
            _ => ChildChunk::Pooled,
        };
        // The first Projection on the native parallel path creates its own
        // child chunk at its first read, as the native workers theirs at
        // the first Next; on the serial path, here, as the native Open.
        let reads_into = first_projection.filter(|_| own_chunk).unwrap_or(0);
        let deferred = own_chunk
            && matches!(
                NativeCharge::of(
                    stages[reads_into].native_workers,
                    projection_meta(reads_into)
                ),
                NativeCharge::Parallel(_)
            );
        // The chunks of the child's rows, taken as the native operators the
        // fragment replaces take them (`ChildChunks`): the one the child is
        // read into, and the ones the other members take from the pool at
        // their Open, each of its own child's types.
        let mut child_chunks = ChildChunks::at_open(taken(reads_into));
        for at in (0..stages.len()).filter(|at| *at != reads_into) {
            if taken(at) != ChildChunk::Pooled {
                continue;
            }
            child_chunks = match self.binding.below(at) {
                None => child_chunks.holding(&self.meta, [ChunkCap::Rows(self.meta.init_cap())]),
                Some(below) => child_chunks.holding_typed(
                    &self.meta,
                    below.meta.ret_field_types().to_vec(),
                    self.meta.init_cap(),
                ),
            };
        }
        let mut child_chunks = above(child_chunks);
        // Only a recursive Selection + Projection is guaranteed to read
        // CTETable directly here. Its Next replaces the entire request with
        // a delta copy, or just resets it at EOF, as it replaces the native
        // SelectionExec's: the Projection's charge follows each copy.
        let cte_projection_floor = first_projection
            .filter(|_| self.cte_delta && stages[0].is_selection())
            .and_then(|at| charges.floors[at].clone());
        let chunk = (!deferred).then(|| child_chunks.take_read(child.child()));
        // Taken after the chunk read into, as the native operators above
        // the reading one open after it.
        child._held = child_chunks.take_held(child.child());
        let input = FragmentInput {
            chunk,
            child_chunks,
            chunk_charge,
            cte_projection_floor,
            schema: opening.schema.clone(),
            memory: opening.memory.clone(),
            boundary: self.boundary.clone(),
            meter: opening.meters.first().cloned(),
            standalone_selection: first_projection.is_none() && stages[0].is_selection(),
            max_chunk_size: self.meta.max_chunk_size(),
            read_limit: self.meta.max_chunk_size(),
            next_io: None,
            charge: opening.charge.clone(),
            task: 0,
            reads: 0,
            input_eof: false,
            read_failed: false,
            limits: std::mem::take(&mut opening.limits),
            bounding: std::mem::take(&mut opening.bounding),
            own_rows: opening
                .own_columns
                .take()
                .map(|columns| OwnRows::new(columns, child.child().ret_field_types().len())),
        };
        // Keep native Chunk accounting distinct from admitted Arrow buffers.
        // Arm Drop before Consume, whose quota action may unwind.
        let usage = input.chunk.as_ref().map_or(0, Chunk::memory_usage);
        // Each native ProjectionExec's charge (`NativeCharge`): its serial
        // path charges its child chunk here, its parallel path nothing
        // before the first Next. The first Projection's chunk is its own,
        // live, where it reads the child; over a Selection the child's
        // stands for the native one. A Selection above another member
        // charges the child chunk its native SelectionExec takes at Open. A
        // CTETable request starts at zero until the reader supplies its
        // copy.
        let stands_for_native = if own_chunk { 0 } else { usage };
        let mut open_floors = Vec::new();
        let mut first_next_floors = Vec::new();
        for (at, floor) in charges.floors.iter().enumerate() {
            let Some(floor) = floor else { continue };
            let below = self.binding.below(at);
            let taken = below.map_or(stands_for_native, |below| {
                below.meta.new_first_chunk().memory_usage()
            });
            let (open, first_next) = match stages[at].operator {
                StageOperator::Projection { .. } => {
                    NativeCharge::of(stages[at].native_workers, projection_meta(at)).floors_over(
                        || match below {
                            Some(below) => below.meta.new_first_chunk().memory_usage(),
                            None => tidb_executor_internal_exec::new_first_chunk(child.child())
                                .memory_usage(),
                        },
                        taken,
                        projection_meta(at),
                    )
                }
                _ => (taken, None),
            };
            open_floors.push((floor.clone(), open));
            first_next_floors.extend(first_next.map(|bytes| (floor.clone(), bytes)));
        }
        opening.floors = open_floors.iter().map(|(floor, _)| floor.clone()).collect();
        opening.first_next_floors = first_next_floors;
        child.input.insert(input).chunk_charge.consume(usage);
        for (floor, bytes) in &open_floors {
            floor.charge_floor(&self.statement, *bytes);
        }
        Ok(())
    }

    fn start(&mut self, values: inner::Bindings) -> Result<(), ExecError> {
        // A reopen without a close first joins the previous run and releases
        // its input. The run's drop takes the reader lock, and so may a read
        // step it waits for: join it before this thread takes that lock.
        drop(self.run.take());
        let mut opening = self.configure(values)?;
        let tasks = self.tasks;
        let options = || host_run::RunOptions {
            on_demand: tasks == 1,
            quiet: true,
            report_help: false,
            step_events: true,
            fill: 0,
        };
        // Renew the native reader's private scope before a reopen can send
        // a request. The round is still unspawned while the reader opens.
        let prepared = self
            .inner
            .as_mut()
            .map(|inner| inner.begin(&self.statement, self.operator_id, options()))
            .transpose()?;
        // A supplied child arrives opened (`inner::Child::Fresh`).
        let fresh = self.inner.as_mut().is_some_and(|inner| {
            inner.opened = true;
            inner.fresh
        });
        let reader = self.reader.clone();
        let mut child = lock_read(&reader);
        if !fresh {
            child
                .reader
                .as_deref_mut()
                .expect("a supplied child")
                .open()?;
        }
        self.take_input(&mut child, &mut opening, |chunks| chunks)?;
        drop(child);
        let Opening {
            pipes,
            memory,
            fill,
            full_reads,
            native_batch_end,
            prime_hold,
            charge,
            meters,
            delivered,
            floors,
            first_next_floors,
            ..
        } = opening;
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
        let (statement_run, host) = prepared.unwrap_or_else(|| {
            let run_statement = self.statement.clone().with_coprocessor_worker_scope();
            let round = StatementRound::open(&run_statement, self.operator_id, options());
            let host = round.host("tidb-tiforth-reader", 1);
            (round, host)
        });
        let native: Arc<Mutex<dyn NativeRead>> = reader.clone();
        let source = host.input::<TiForthTypes>("fragment reader", native);
        let input = source.clone();
        let sink = host.outlet::<TiForthTypes>(tasks, &memory, None);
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
                run_error,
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
                .run(&pipeline, tasks, &host_run::context::<TiForthTypes>())
                .await;
            drop(pipeline);
            host.join().await;
            result.map(drop).map_err(|error| {
                sql_error
                    .lock()
                    .unwrap()
                    .take()
                    .map(ExecError::Mysql)
                    .unwrap_or_else(|| run_error(&statement, error))
            })
        });
        self.run = Some(Run {
            run: Some(statement_run),
            input,
            reader,
            delivered,
            meters,
            pages: 0,
            reported_eof: false,
            held: HeldError::default(),
            native_batch_end,
            prime_hold,
            fill,
            full_reads,
            charge,
            reads_held_until_next: tasks > 1,
            floors,
            first_next_floors,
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
        sql_proof_trace!(
            "TiForth experimental SQL {} opened {} outputs={}",
            self.label,
            self.ids,
            outputs
        );
        if tasks > 1 {
            sql_proof_trace!(
                "TiForth experimental SQL {} tasks {} tasks={tasks}",
                self.label,
                self.ids
            );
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
                self.binding.output_effect_order(),
            );
        }
        Ok(())
    }

    fn read_next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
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
        let ctx = &self.binding.statement_policy.1;
        run.held.release(ctx);
        // The native parallel path's first Next charges its chunks before
        // it fetches (`parallel_next`).
        for (floor, first) in run.first_next_floors.drain(..) {
            floor.charge_floor(&self.statement, first);
        }
        let statement = &self.statement;
        statement
            .check()
            .map_err(|error| ExecError::Mysql(error.to_mysql_error()))?;
        // The child's rows and the members' handoffs count toward this
        // Next, on whichever thread its read and steps run.
        let next_io = ruv2::current_next_io_acc();
        let previous_eof = {
            let mut reader = lock_read(&run.reader);
            let input = reader.input.as_mut().expect("an open fragment input");
            // A standalone Selection gives its child an independent native
            // Chunk. The parent's row limit only controls delivery of the
            // selected rows.
            input.read_limit = if run.full_reads {
                max_chunk_size
            } else {
                limit.get()
            };
            input.next_io = next_io.clone();
            input.input_eof
        };
        // Several tasks: their work counts toward this Next until it returns.
        let _charged = run
            .charge
            .clone()
            .map(|charge| charge.begin(next_io.clone()));
        if let Some(meter) = run.meters.last() {
            *meter.parent.lock().unwrap() = next_io;
        }
        if std::mem::take(&mut run.reads_held_until_next) {
            // The first Next: the tasks start reading, with its read limit.
            run.input.unlimit_reads();
        }
        if let Some(hold) = &run.prime_hold {
            // The last Next's read stopped after the Selection: its output
            // goes on to the Projection in this Next, as native's does.
            hold.release();
        }
        let statement_run = run.run.as_mut().expect("an open run");
        let own_rows = {
            let reader = lock_read(&run.reader);
            let input = reader.input.as_ref().expect("an open fragment input");
            input.own_rows.is_some()
        };
        // As the native ProjectionExec and LimitExec, whatever the parent
        // asks for: the rows of one child chunk.
        let selects = self.binding.stages.iter().any(FragmentStage::is_selection);
        let mut remaining = if selects { limit } else { NonZeroUsize::MAX };
        let read_failed = || {
            let reader = lock_read(&run.reader);
            reader.input.as_ref().is_some_and(|input| input.read_failed)
        };
        loop {
            let reported = ctx.warning_count();
            let (page, rows) = match statement_run.take(remaining.get()) {
                Ok(Some(taken)) => taken,
                Ok(None) => break,
                Err(error) => {
                    run.held.hold(
                        error,
                        req.num_rows(),
                        reported,
                        read_failed(),
                        statement,
                        ctx,
                    )?;
                    break;
                }
            };
            let page = if rows.start == 0 && rows.end == page.num_rows() {
                page
            } else {
                Arc::new(page.slice(rows.start, rows.len()))
            };
            if own_rows {
                // This run's one task reads on only when the writer waits
                // again: the chunk the rows are of is the one read last.
                let mut reader = lock_read(&run.reader);
                let input = reader.input.as_mut().expect("an open fragment input");
                let own = input.own_rows.as_ref().expect("a segment of Limits alone");
                let chunk = input.chunk.as_mut().expect("the chunk read last");
                let bytes = chunk.memory_usage();
                input
                    .boundary
                    .convert_out(req, |req| own.hand_up(&page, chunk, req))?;
                input.chunk_charge.consume(chunk.memory_usage() - bytes);
                #[cfg(test)]
                crate::host_parity::trace(format_args!(
                    "TiForth SQL {} handoff rows={} relaxed=",
                    self.label,
                    page.num_rows()
                ));
                break;
            }
            let page = RetainedSqlPage::new(page, statement, &run.delivered)?;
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
            write_page(
                &page.batch,
                0..page.batch.num_rows(),
                self.binding.page_output(),
                self.meta.ret_field_types(),
                req,
                &self.output_check,
                &self.boundary,
            )?;
            // The rows are in the parent's chunk: release the page before
            // reading on, as native holds no other copy of them.
            drop(page);
            if !run.fill {
                break;
            }
            let Some(demand) = NonZeroUsize::new(limit.get().saturating_sub(req.num_rows())) else {
                // Native Selection checks a full parent before the next
                // physical row. At the end of a child chunk it reads and
                // evaluates one new mask before that check can run again:
                // the run goes on with one read at most, and its output
                // waits for the next Next.
                if run
                    .native_batch_end
                    .as_ref()
                    .is_some_and(|end| end.load(Ordering::Relaxed))
                {
                    run.input.limit_reads(1);
                    let reported = ctx.warning_count();
                    let (input, hold) = (&run.input, run.prime_hold.as_deref());
                    if let Some(hold) = hold {
                        hold.priming(true);
                    }
                    let primed = statement_run
                        .prime(&|| input.reads_held() || hold.is_some_and(PrimeHold::parked));
                    if let Some(hold) = hold {
                        hold.priming(false);
                    }
                    run.input.unlimit_reads();
                    if let Err(error) = primed {
                        let rows = req.num_rows();
                        run.held
                            .hold(error, rows, reported, read_failed(), statement, ctx)?;
                    }
                }
                break;
            };
            remaining = demand;
        }
        let (reads, input_eof) = {
            let mut reader = lock_read(&run.reader);
            // A batched Selection may consume EOF while filling a nonempty
            // chunk. On the next demand Go asks the child again. Apply and
            // recursive CTE keep that child open for the round, even though
            // BP has finished. Forward the real read and any error before
            // closing this round. IndexJoin supplies a fresh reader per task.
            if run.fill
                && previous_eof
                && req.num_rows() == 0
                && self.inner.as_ref().is_some_and(|inner| !inner.fresh)
                && reader.read()?.is_some()
            {
                return Err(ExecError::internal(
                    "reopened Selection child returned rows after EOF",
                ));
            }
            let input = reader.input.as_ref().expect("an open fragment input");
            (input.reads, input.input_eof)
        };
        if req.num_rows() != 0 {
            run.pages += 1;
            for meter in &run.meters {
                meter.delivered_next();
            }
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
            for meter in &run.meters {
                meter.handoff_end();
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

    // Stop before joining. A child already inside next may finish that
    // batch; the stopped read service admits no further native calls.
    // Never hold the child lock while joining its producer.
    fn finish_inner(&mut self) -> Result<(), ExecError> {
        self.run = None;
        let inner = self.inner.as_mut().expect("a reopenable executor");
        let joined = inner.wait();
        let mut child = lock_read(&self.reader);
        child.input = None;
        let closed = if std::mem::take(&mut inner.opened) {
            child.reader.as_deref_mut().expect("an open child").close()
        } else {
            Ok(())
        };
        if std::mem::take(&mut inner.fresh) {
            child.reader = None;
        }
        joined.and(closed)
    }
}

impl Drop for SqlFragment {
    fn drop(&mut self) {
        if self.inner.is_some() {
            let _ = self.finish_inner();
        }
    }
}

impl Executor for SqlFragment {
    fn open(&mut self) -> Result<(), ExecError> {
        if self.inner.is_none() {
            return self.start(inner::Bindings::default());
        }
        self.finish_inner()?;
        let inner = self.inner.as_mut().unwrap();
        let (child, values) = inner.input()?;
        {
            let mut reader = lock_read(&self.reader);
            match child {
                inner::Child::Fresh(child) if reader.reader.is_none() => {
                    reader.reader = Some(child);
                    inner.fresh = true;
                    // Closed by `finish_inner` even if this round fails
                    // before it starts.
                    inner.opened = true;
                }
                inner::Child::Retained if reader.reader.is_some() => (),
                _ => {
                    return Err(ExecError::internal(
                        "TiForth inner child ownership mismatch",
                    ))
                }
            }
        }
        self.output_check = OutputCheck::default();
        self.sql_error = Default::default();
        let result = self.start(values);
        if result.is_err() {
            let _ = self.finish_inner();
        }
        result
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        let result = self.read_next(req);
        if result.is_err() && self.inner.is_some() {
            req.reset();
            let _ = self.finish_inner();
        }
        result
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if self.inner.is_some() {
            return self.finish_inner();
        }
        self.run = None;
        lock_read(&self.reader)
            .reader
            .as_deref_mut()
            .expect("a fixed child")
            .close()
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
mod diagnostic_tests {
    use super::*;

    #[test]
    fn only_push_restores_projection_program_diagnostics() {
        assert_eq!(
            projection_diagnostic(true, ProgramError::MissingInput.into()).to_string(),
            "Compute error: projection needs input",
        );
        assert_eq!(
            projection_diagnostic(true, ProgramError::PendingBatch.into()).to_string(),
            "Compute error: expression projection: PendingBatch",
        );
        let ArrowError::ExternalError(cause) =
            projection_diagnostic(false, ProgramError::MissingInput.into())
        else {
            panic!("pull must retain the typed cause");
        };
        assert!(matches!(
            cause.downcast_ref::<ProgramError>(),
            Some(ProgramError::MissingInput)
        ));
        let native = ArrowError::ExternalError(Box::new(std::io::Error::other("native")));
        let ArrowError::ExternalError(cause) = projection_diagnostic(true, native) else {
            panic!("push must retain a non-program cause");
        };
        assert!(cause.is::<std::io::Error>());
    }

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
                .report_with(|condition| condition.with_rendered(mysql_condition))
                .unwrap();
            assert_eq!(error.code, 1292);
            assert_eq!(error.state, *b"22007");
            assert!(error.equal(&tidb_datatype::types_errors::ERR_TRUNCATED_WRONG_VAL));
            assert!(error.is_from_evaluation());
            let expected = [
                b"Truncated incorrect INTEGER value: '".as_slice(),
                &prefix,
                b"'",
            ];
            assert_eq!(
                tidb_hack::raw_bytes::str_to_bytes(&error.message).as_ref(),
                expected.concat()
            );
        }
    }
}

#[path = "host_parity_row_bound_projection.rs"]
mod row_bound;
pub use row_bound::row_bound_projection;
#[cfg(test)]
pub(crate) use tiforth_sql_push::host_run::{
    native_reads_here, run_steps_off_writer, run_steps_on_writer, writer_takes_no_steps,
};
#[cfg(test)]
pub(crate) use tiforth_sql_push::kept_read_probe;

pub(super) use tiforth_sql_push::hashjoin;

#[cfg(test)]
mod carried_page_tests {
    use super::*;
    use tidb_datatype::{Datum, FieldTypeCode, FieldTypeFlags};
    use tidb_expr::{constant::Constant, new_function::new_function};

    #[test]
    fn projection_receipt_uses_the_wire_nullability() {
        let ctx = crate::StmtContext::for_query();
        let memory = tidb_tiforth_statement::bind_page(&ctx.statement_memory()).unwrap();
        let mut bigint = FieldType::new(FieldTypeCode::LongLong);
        bigint.add_flags(FieldTypeFlags::NOT_NULL);
        let fields = [LogicalField {
            id: 1,
            name: "c",
            sql_type: field_type(&bigint).unwrap(),
            // Every route input is, whatever the plan declares.
            nullable: true,
        }];
        let logical = LogicalSchema::new(&fields).unwrap();
        let input_types = [bigint.clone()];
        let mut input = Chunk::new(&input_types, 2, 2);
        input.append_int64(0, 7);
        input.append_null(0);
        let input = input_selection_page(
            &input,
            &page_schema(logical),
            &input_types,
            &memory,
            Boundary::default().inlet(0),
        )
        .unwrap();

        for is_nullable in [true, false] {
            let mut column = Column::new(1, bigint.clone());
            column.index = 0;
            let mut expression = new_function(
                &ctx,
                "plus",
                FieldType::new(FieldTypeCode::Unspecified),
                vec![
                    Expression::Column(column),
                    Expression::Constant(Constant::new(Datum::Int(1), bigint.clone())),
                ],
            )
            .unwrap();
            let Expression::ScalarFunction(function) = &mut expression else {
                panic!("PLUS over a column must remain a call");
            };
            let field = function.ret_type.as_mut().unwrap();
            if is_nullable {
                field.del_flag(FieldTypeFlags::NOT_NULL);
            } else {
                field.add_flags(FieldTypeFlags::NOT_NULL);
            }
            let result_type = field.clone();
            let expressions = std::slice::from_mut(&mut expression);
            tiforth_binding::plan_unplanned(expressions);
            let binding = bind_projection(
                expressions,
                vec![("x".into(), result_type.clone())],
                logical,
                &ctx,
                &mut false,
            )
            .unwrap()
            .expect("the native output declaration admits this bound call");
            let StageOperator::Projection { outputs, .. } = &binding.stages[0].operator else {
                panic!("expected Projection");
            };
            assert!(outputs[0].1.result_type().nullable);
            assert_eq!(binding.output_schema.field(0).is_nullable(), is_nullable);
            let projection = binding
                .compile_projection(0, logical, memory.clone())
                .unwrap();
            let projected = projection.project(&input);
            if is_nullable {
                let page = projected.unwrap();
                let native = [result_type];
                let mut chunk = Chunk::new(&native, 2, 2);
                write_page(
                    &page,
                    0..2,
                    binding.page_output(),
                    &native,
                    &mut chunk,
                    &OutputCheck::default(),
                    &Boundary::default(),
                )
                .unwrap();
                // Go 455ad14a: SELECT c + 1 with stored [7, NULL] and NOT NULL c.
                assert_eq!(chunk.get_row(0).get_datum_row(&native), vec![Datum::Int(8)]);
                assert_eq!(chunk.get_row(1).get_datum_row(&native), vec![Datum::Null]);
            } else {
                assert!(matches!(
                    projected,
                    Err(ProgramError::Layout(
                        tiforth_types::ErrorCode::NullabilityViolation
                    ))
                ));
            }
        }
    }

    #[test]
    fn truncated_string_keeps_native_condition_and_lengths() {
        use tiforth_types::statement::SqlCondition;

        let render = |signed_args| {
            mysql_condition(RenderedCondition::new(
                SqlCondition {
                    mysql_code: 1406,
                    sqlstate: *b"22001",
                    template_id: 1406,
                    signed_args,
                },
                &[],
            ))
        };
        let error = render([23, 26]).unwrap();
        assert_eq!(error.code, 1406);
        assert_eq!(error.state, *b"22001");
        assert_eq!(error.message, "Data Too Long, field len 23, data len 26");
        assert!(error.equal(&tidb_datatype::types_errors::ERR_DATA_TOO_LONG));
        assert!(render([-1, 26]).is_none());
        assert!(render([26, 26]).is_none());
    }

    #[test]
    fn decimal_division_conditions_keep_go_errors() {
        use tidb_datatype::types_errors::{ERR_OVERFLOW, ERR_TRUNCATED};
        use tidb_expr::expression_errors::ERR_DIVISION_BY_ZERO;
        use tiforth_types::statement::SqlCondition;

        let overflow_args: &[&[u8]] = &[b"DECIMAL", b"(Column#0 / Column#0)"];
        let cases = [
            (
                1690,
                *b"22003",
                0x1690_0006,
                overflow_args,
                "DECIMAL value is out of range in '(Column#0 / Column#0)'",
                &*ERR_OVERFLOW,
            ),
            (
                1365,
                *b"22012",
                1365,
                &[],
                "Division by 0",
                &*ERR_DIVISION_BY_ZERO,
            ),
            (
                1265,
                *b"01000",
                1265,
                &[],
                "Data truncated for column '%s' at row %d",
                &*ERR_TRUNCATED,
            ),
        ];
        for (code, sqlstate, template_id, byte_args, message, definition) in cases {
            let error = mysql_condition(RenderedCondition::new(
                SqlCondition {
                    mysql_code: code,
                    sqlstate,
                    template_id,
                    signed_args: [0; 2],
                },
                byte_args,
            ))
            .unwrap();
            assert_eq!(
                (error.code, error.state, error.message.as_str()),
                (code, sqlstate, message)
            );
            assert!(error.equal(definition));
        }
    }

    fn bigints(nullable: [bool; 2]) -> SchemaRef {
        Arc::new(ArrowSchema::new(vec![
            Field::new("k", DataType::Int64, nullable[0]),
            Field::new("v", DataType::Int64, nullable[1]),
        ]))
    }

    /// `k, v` BIGINT NOT NULL chunk rows; a None `k` is a stored NULL.
    fn bigint_chunk(rows: &[(Option<i64>, i64)]) -> (Chunk, Vec<FieldType>) {
        let mut bigint = FieldType::new(FieldTypeCode::LongLong);
        bigint.add_flags(FieldTypeFlags::NOT_NULL);
        let native = vec![bigint.clone(), bigint];
        let mut chunk = Chunk::new(&native, 4, 4);
        for &(k, v) in rows {
            match k {
                Some(k) => chunk.append_int64(0, k),
                None => chunk.append_null(0),
            }
            chunk.append_int64(1, v);
        }
        (chunk, native)
    }

    /// Declared `k, v` BIGINT NOT NULL; storage holds a NULL `k` in row 1.
    /// Every input conversion, with or without a bound carrier, accepts the
    /// page and relaxes `k` unless its base already admits the NULL
    /// (docs/requirements.md#declared-not-null-at-host-receipt).
    ///
    /// Before the shared conversion a carrier that kept `k` NOT NULL (the
    /// declaration itself: an ordered GROUP_CONCAT, or a HashAgg that outputs
    /// `k`) refused the page (`CarriedPage::Widened`), which `Input::page`
    /// reported as an input `NullabilityViolation`.
    #[test]
    fn every_input_page_relaxes_a_stored_null_under_its_base() {
        let statement = crate::StatementMemory::new(1 << 20, tidb_vardef::OomAction::Log, 1);
        let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
        let (chunk, native) = bigint_chunk(&[(Some(1), 10), (None, 20), (Some(3), 30)]);
        let declared = bigints([false, false]);

        // A carrier that keeps `k` NOT NULL: the page relaxes `k` only.
        let page = input_page_under(
            &chunk,
            &declared,
            &native,
            &memory,
            &declared,
            Boundary::default().inlet(0),
        )
        .unwrap();
        assert!(page.schema().field(0).is_nullable());
        assert!(!page.schema().field(1).is_nullable());
        assert!(page.column(0).is_null(1));

        // A carrier that admits the NULL: a clean page takes the carrier
        // itself without a validity bitmap.
        let carrier = bigints([true, false]);
        let (clean, _) = bigint_chunk(&[(Some(7), 70)]);
        let clean = input_page_under(
            &clean,
            &declared,
            &native,
            &memory,
            &carrier,
            Boundary::default().inlet(0),
        )
        .unwrap();
        assert!(Arc::ptr_eq(clean.schema_ref(), &carrier));
        assert!(clean.column(0).nulls().is_none());

        // So does the page that stores the NULL.
        let page = input_page_under(
            &chunk,
            &declared,
            &native,
            &memory,
            &carrier,
            Boundary::default().inlet(0),
        )
        .unwrap();
        assert!(Arc::ptr_eq(page.schema_ref(), &carrier));
        assert_eq!(page.num_rows(), 3);
        assert_eq!(page.column(0).null_count(), 1);
        assert!(page.column(0).is_null(1));
        assert_eq!(page.column(1).null_count(), 0);

        // Without a carrier (Projection and Selection input) the same.
        let relaxed = input_selection_page(
            &chunk,
            &declared,
            &native,
            &memory,
            Boundary::default().inlet(0),
        )
        .unwrap();
        assert!(relaxed.schema().field(0).is_nullable());
        assert!(!relaxed.schema().field(1).is_nullable());
        assert!(relaxed.column(0).is_null(1));
    }

    /// A column the plan declares nullable keeps a validity bitmap on a page
    /// without a NULL, as a native Chunk keeps and charges one; its NOT NULL
    /// neighbour gets none.
    #[test]
    fn a_nullable_column_keeps_its_bitmap_without_a_null() {
        let statement = crate::StatementMemory::new(1 << 20, tidb_vardef::OomAction::Log, 1);
        let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
        let declared = bigints([true, false]);
        let (clean, mut native) = bigint_chunk(&[(Some(1), 10), (Some(2), 20)]);
        native[0] = FieldType::new(FieldTypeCode::LongLong);
        let page = input_selection_page(
            &clean,
            &declared,
            &native,
            &memory,
            Boundary::default().inlet(0),
        )
        .unwrap();
        assert!(Arc::ptr_eq(page.schema_ref(), &declared));
        let bitmap = page.column(0).nulls().expect("a nullable column's bitmap");
        assert_eq!((bitmap.len(), bitmap.null_count()), (2, 0));
        assert!(page.column(1).nulls().is_none());
    }

    /// A page whose physical data matches its declaration keeps its base's
    /// `Arc` and gets no validity bitmap: the decision reads only each
    /// column's null count, and a stored NULL outside the selection does
    /// not relax the field.
    #[test]
    fn a_page_without_a_selected_null_keeps_its_base() {
        let statement = crate::StatementMemory::new(1 << 20, tidb_vardef::OomAction::Log, 1);
        let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
        let declared = bigints([false, false]);
        let carrier = bigints([true, false]);
        let (clean, native) = bigint_chunk(&[(Some(1), 10), (Some(2), 20)]);
        let page = input_selection_page(
            &clean,
            &declared,
            &native,
            &memory,
            Boundary::default().inlet(0),
        )
        .unwrap();
        assert!(Arc::ptr_eq(page.schema_ref(), &declared));
        assert!(page.column(0).nulls().is_none());
        let page = input_page_under(
            &clean,
            &declared,
            &native,
            &memory,
            &declared,
            Boundary::default().inlet(0),
        )
        .unwrap();
        assert!(Arc::ptr_eq(page.schema_ref(), &declared));
        let page = input_page_under(
            &clean,
            &declared,
            &native,
            &memory,
            &carrier,
            Boundary::default().inlet(0),
        )
        .unwrap();
        assert!(Arc::ptr_eq(page.schema_ref(), &carrier));
        assert!(page.column(0).nulls().is_none());

        // Row 1's NULL is not selected: the page is rows 0 and 2.
        let (mut filtered, _) = bigint_chunk(&[(Some(1), 10), (None, 20), (Some(3), 30)]);
        filtered.set_sel(Some(vec![0, 2]));
        let page = input_selection_page(
            &filtered,
            &declared,
            &native,
            &memory,
            Boundary::default().inlet(0),
        )
        .unwrap();
        assert!(Arc::ptr_eq(page.schema_ref(), &declared));
        assert_eq!(page.num_rows(), 2);
        assert_eq!(page.column(0).null_count(), 0);
        let page = input_page_under(
            &filtered,
            &declared,
            &native,
            &memory,
            &declared,
            Boundary::default().inlet(0),
        )
        .unwrap();
        assert!(Arc::ptr_eq(page.schema_ref(), &declared));
    }

    #[test]
    fn physical_validity_schema_relaxes_only_not_null_fields_that_store_a_null() {
        let declared = Arc::new(ArrowSchema::new_with_metadata(
            bigints([false, true]).fields().clone(),
            HashMap::from([("schema".to_owned(), "declared".to_owned())]),
        ));
        let asked = std::cell::RefCell::new(Vec::new());
        let kept = physical_validity_schema(&declared, |index| {
            asked.borrow_mut().push(index);
            false
        });
        assert!(Arc::ptr_eq(&kept, &declared));
        // A nullable field is never asked.
        assert_eq!(asked.take(), [0]);
        let relaxed = physical_validity_schema(&declared, |_| true);
        assert!(relaxed.field(0).is_nullable());
        assert!(relaxed.field(1).is_nullable());
        assert_eq!(relaxed.metadata(), declared.metadata());
    }
}

/// The page conversions copy whole buffers: a page without a selection
/// converts into Arrow as the row loop (a selection) does, and pages written
/// back into a Chunk leave every column -- values, NULL bits, the bytes of a
/// NULL cell, offsets and capacities -- as appending each row does.
#[cfg(test)]
mod batch_page_tests {
    use super::*;
    use tidb_datatype::{FieldTypeCode, FieldTypeFlags, MyDecimal, MySqlDuration, MysqlEnum};
    use tidb_goruntime::GoString;

    /// Rows per page: over a page of 32, so the write grows the Chunk.
    const ROWS: usize = 300;

    fn declared(
        code: FieldTypeCode,
        flen: i64,
        decimal: i64,
        collation: &str,
        unsigned: bool,
    ) -> FieldType {
        let mut ty = FieldType::new(code);
        ty.set_flen(flen);
        ty.set_decimal(decimal);
        if !collation.is_empty() {
            ty.set_charset_name(if collation == "binary" {
                "binary"
            } else {
                "utf8mb4"
            });
            ty.set_collation_name(collation);
        }
        if unsigned {
            ty.add_flags(FieldTypeFlags::UNSIGNED);
        }
        ty
    }

    fn decimal(text: &str) -> MyDecimal {
        let (value, error) = MyDecimal::from_string(text.as_bytes());
        assert!(error.is_none(), "{text}");
        value
    }

    type Append = fn(&mut Chunk, usize, usize);

    /// Each kind with a value for row `i`; NULLs come from [`null`].
    fn kinds() -> Vec<(&'static str, FieldType, Append)> {
        use FieldTypeCode::*;
        let mut enumeration = declared(Enum, 1, 0, "utf8mb4_bin", false);
        enumeration.set_elems(vec![
            GoString::from("x"),
            GoString::from("y"),
            GoString::from("z"),
        ]);
        let kinds: [(&'static str, FieldType, Append); 18] = [
            ("bigint", declared(LongLong, 20, 0, "", false), |c, s, i| {
                c.append_int64(s, i as i64 * 1_000_003 - 7)
            }),
            (
                "bigint_unsigned",
                declared(LongLong, 20, 0, "", true),
                |c, s, i| c.append_uint64(s, u64::MAX - i as u64),
            ),
            ("tinyint", declared(Tiny, 4, 0, "", false), |c, s, i| {
                c.append_int64(s, (i % 256) as i64 - 128)
            }),
            ("smallint", declared(Short, 6, 0, "", false), |c, s, i| {
                c.append_int64(s, i as i64 * 200 - 30_000)
            }),
            ("mediumint", declared(Int24, 9, 0, "", false), |c, s, i| {
                c.append_int64(s, i as i64 * 50_000 - 8_000_000)
            }),
            ("int", declared(Long, 11, 0, "", false), |c, s, i| {
                c.append_int64(s, i as i64 * 7_000_000 - 2_000_000_000)
            }),
            (
                "int_unsigned",
                declared(Long, 10, 0, "", true),
                |c, s, i| c.append_uint64(s, u64::from(u32::MAX) - i as u64),
            ),
            (
                "tinyint_unsigned",
                declared(Tiny, 3, 0, "", true),
                |c, s, i| c.append_uint64(s, 255 - (i % 256) as u64),
            ),
            ("year", declared(Year, 4, 0, "", false), |c, s, i| {
                c.append_int64(s, 1990 + (i % 40) as i64)
            }),
            ("float", declared(Float, 12, -1, "", false), |c, s, i| {
                c.append_float32(s, i as f32 * 0.5 - 3.0)
            }),
            ("double", declared(Double, 22, -1, "", false), |c, s, i| {
                c.append_float64(s, i as f64 * 0.25 - 7.0)
            }),
            ("time", declared(Duration, 12, 1, "", false), |c, s, i| {
                c.append_duration(
                    s,
                    MySqlDuration::from_raw_parts(i as i64 * 1_000_000_007 - 5_000_000_000, 1),
                )
            }),
            (
                "decimal",
                declared(NewDecimal, 12, 3, "", false),
                |c, s, i| {
                    let sign = if i < 150 { "-" } else { "" };
                    c.append_my_decimal(
                        s,
                        &decimal(&format!("{sign}{}.{:03}", i.abs_diff(150), i * 37 % 1000)),
                    )
                },
            ),
            (
                "wide_decimal",
                declared(NewDecimal, 65, 4, "", false),
                |c, s, i| {
                    // Canonical text (no leading zero), as the conversion back writes it.
                    let text = if i % 2 == 0 {
                        format!(
                            "{}1234567890123456789012345678901234567890123456789012345.{:04}",
                            i + 1,
                            i % 10_000
                        )
                    } else {
                        format!("-{i}.{:04}", i * 7 % 10_000)
                    };
                    c.append_my_decimal(s, &decimal(&text))
                },
            ),
            (
                "varchar_bin",
                declared(Varchar, 16, 0, "utf8mb4_bin", false),
                |c, s, i| {
                    c.append_bytes(
                        s,
                        if i % 9 == 0 {
                            "".as_bytes()
                        } else {
                            ["a", "bb", "ccc ", "dddddddd"][i % 4].as_bytes()
                        },
                    )
                },
            ),
            (
                "varchar_ci",
                declared(Varchar, 16, 0, "utf8mb4_general_ci", false),
                |c, s, i| c.append_bytes(s, format!("W{}", "x".repeat(i % 13)).as_bytes()),
            ),
            (
                "blob",
                declared(Blob, 65535, 0, "binary", false),
                |c, s, i| c.append_bytes(s, &[i as u8, 0, 255 - i as u8]),
            ),
            ("enum", enumeration, |c, s, i| {
                let (name, value) = [("x", 1), ("y", 2), ("z", 3)][i % 3];
                c.append_enum(s, &MysqlEnum::new(name, value))
            }),
        ];
        kinds.into()
    }

    /// NULL rows: scattered, an all-NULL run across a byte boundary, and an
    /// all-valid stretch.
    fn null(slot: usize, row: usize) -> bool {
        (60..69).contains(&row) || (row < 200 && (row * 7 + slot) % 5 == 0)
    }

    fn native_chunk(types: &[FieldType], appends: &[Append]) -> Chunk {
        let mut chunk = Chunk::new(types, 32, 1024);
        for row in 0..ROWS {
            for (slot, append) in appends.iter().enumerate() {
                if null(slot, row) {
                    chunk.append_null(slot);
                } else {
                    append(&mut chunk, slot, row);
                }
            }
        }
        chunk
    }

    #[test]
    fn projection_attributes_only_the_buffers_it_delivers() {
        use arrow_array::Decimal128Array;
        use tiforth_functions::{
            cast::CivilTimeZone,
            scalar::{CallOptions, Scalar, ScalarFunction, BIGINT},
            statement::StatementSettings,
        };
        use tiforth_types::statement::{KnownSourceFlags, RawSourceFlags, SourceErrorLevel};

        // At 1,023 rows the string offsets and the eight-byte values both
        // land on allocator size classes. The reported charge is comparable
        // to the Arrow backing capacities even when jemalloc is selected.
        const RESULTS: usize = 1023;
        let string_type = field_type(&declared(
            FieldTypeCode::Varchar,
            16,
            0,
            "utf8mb4_bin",
            false,
        ))
        .unwrap();
        let decimal_type =
            field_type(&declared(FieldTypeCode::NewDecimal, 20, 2, "", false)).unwrap();
        let fields = [
            ("number", BIGINT, false),
            ("label", string_type, true),
            ("left", BIGINT, true),
            ("right", BIGINT, true),
            ("decimal_left", decimal_type, true),
            ("decimal_right", decimal_type, true),
        ]
        .into_iter()
        .enumerate()
        .map(|(id, (name, sql_type, nullable))| LogicalField {
            id: id as u64,
            name,
            sql_type,
            nullable,
        })
        .collect::<Vec<_>>();
        let schema = LogicalSchema::new(&fields).unwrap();
        let nullable_decimal = || {
            Decimal128Array::from_iter((0..RESULTS).map(|row| (row != 1).then_some(row as i128)))
                .with_precision_and_scale(20, 2)
                .unwrap()
        };
        let input = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(
                fields
                    .iter()
                    .map(|field| {
                        field
                            .sql_type
                            .arrow_field(field.name, field.nullable)
                            .unwrap()
                    })
                    .collect::<Vec<_>>(),
            )),
            vec![
                Arc::new(Int64Array::from_iter_values(
                    (0..RESULTS).map(|row| 10_000_000 + row as i64),
                )),
                Arc::new(BinaryArray::from_iter(
                    (0..RESULTS).map(|row| (row != 1).then_some(b"four")),
                )),
                Arc::new(Int64Array::from_iter(
                    (0..RESULTS).map(|row| (row != 1).then_some(row as i64)),
                )),
                Arc::new(Int64Array::from_iter(
                    (0..RESULTS).map(|row| (row != 2).then_some(row as i64)),
                )),
                Arc::new(nullable_decimal()),
                Arc::new(nullable_decimal()),
            ],
        )
        .unwrap();
        let input_arrays: Vec<_> = input
            .columns()
            .iter()
            .map(|array| array.to_data())
            .collect();
        let input_buffers = input_arrays
            .iter()
            .flat_map(|data| {
                data.buffers()
                    .iter()
                    .chain(data.nulls().map(|nulls| nulls.buffer()))
            })
            .map(|buffer| buffer.data_ptr())
            .collect::<std::collections::HashSet<_>>();
        let number = BoundExpression::column(0, schema).unwrap();
        let text = BoundExpression::column(1, schema).unwrap();
        let literal = |n| BoundExpression::literal(BIGINT, Scalar::I64(Some(n))).unwrap();
        let sum =
            BoundExpression::call(ScalarFunction::PlusInt, [number.clone(), literal(1)]).unwrap();
        let nested =
            BoundExpression::call(ScalarFunction::MultiplyInt, [sum.clone(), literal(2)]).unwrap();
        let concat = BoundExpression::call_with_options(
            ScalarFunction::Concat,
            [text.clone(), text],
            CallOptions::result(string_type),
        )
        .unwrap();
        let cast_char = BoundExpression::call_with_options(
            ScalarFunction::CastSignedAsBytes,
            [number.clone()],
            CallOptions::result(string_type),
        )
        .unwrap();
        let cast_decimal = BoundExpression::call_with_options(
            ScalarFunction::CastIntAsDecimal,
            [number.clone()],
            CallOptions::result(decimal_type),
        )
        .unwrap();
        let nullable_sum = BoundExpression::call(
            ScalarFunction::PlusInt,
            [
                BoundExpression::column(2, schema).unwrap(),
                BoundExpression::column(3, schema).unwrap(),
            ],
        )
        .unwrap();
        let product_type =
            field_type(&declared(FieldTypeCode::NewDecimal, 40, 4, "", false)).unwrap();
        let working_decimal = BoundExpression::call_with_options(
            ScalarFunction::MultiplyDecimal,
            [
                BoundExpression::column(4, schema).unwrap(),
                BoundExpression::column(5, schema).unwrap(),
            ],
            CallOptions::result(product_type),
        )
        .unwrap();
        assert!(matches!(
            working_decimal.physical_layout(),
            PhysicalLayout::DecimalIntermediate(_)
        ));
        let context = Arc::new(
            StatementContext::try_from(StatementSettings {
                flags: KnownSourceFlags::try_from_raw(RawSourceFlags {
                    sql_mode_raw: 0,
                    sql_mode_known: 0,
                    conversion_flags_raw: 0,
                    pushdown_flags_raw: None,
                    error_levels_raw: [SourceErrorLevel::Error as u8; 7],
                })
                .unwrap(),
                time_zone: CivilTimeZone::UTC,
                now: None,
                div_precision_increment: 4,
                default_week_format: None,
                max_allowed_packet: Some(1 << 20),
                block_encryption_mode: None,
            })
            .unwrap(),
        );
        for (name, result) in [
            ("addition", sum),
            ("nested arithmetic", nested),
            ("concat", concat),
            ("cast as char", cast_char),
            ("cast as decimal", cast_decimal),
            ("nullable addition", nullable_sum),
            ("working decimal", working_decimal),
        ] {
            let statement = crate::StatementMemory::new(1 << 26, tidb_vardef::OomAction::Log, 1);
            let floor = ChargeFloor::new(statement.operator_tracker(9));
            let template_memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
            let result_memory =
                tidb_tiforth_statement::bind_page_floor(&statement, floor.clone()).unwrap();
            let nullable = result.result_type().nullable;
            let outputs = [
                (
                    "computed".into(),
                    result.with_evaluation_mode(EvaluationMode::Vector),
                ),
                ("borrowed".into(), number.clone()),
            ];
            let projection = Projection::<TiForthTypes>::build_bound(
                &outputs,
                schema,
                template_memory,
                0,
                &[nullable, false],
            )
            .unwrap()
            .instance(result_memory, 0)
            .with_config(ExpressionConfig::default().context(context.clone()))
            .unwrap();
            let output = projection.project(&input).unwrap();
            assert_eq!(output.num_rows(), RESULTS, "{name}");
            assert_eq!(
                output.column(1).to_data(),
                input.column(0).to_data(),
                "{name}"
            );
            let column = output.column(0).to_data();
            let expected = column
                .buffers()
                .iter()
                .chain(column.nulls().map(|nulls| nulls.buffer()))
                .filter(|buffer| !input_buffers.contains(&buffer.data_ptr()))
                .map(|buffer| buffer.capacity() as i64)
                .sum::<i64>();
            assert!(expected > 0, "{name}");
            let usage = floor.boundary_usage();
            assert_eq!(usage.input_peak, 0, "{name}");
            assert_eq!(usage.output_live, expected, "{name}");
            assert_eq!(usage.output_peak, expected, "{name}");
            match name {
                "nullable addition" => assert_eq!(output.column(0).null_count(), 2),
                "concat" | "working decimal" => assert_eq!(output.column(0).null_count(), 1),
                _ => {}
            }
            // The test holds the delivered column too; release it with the batch.
            drop(column);
            drop(output);
            assert_eq!(floor.boundary_usage().output_live, 0, "{name}");
            assert_eq!(floor.charges(), (0, 0, 0), "{name}");
        }
    }

    #[test]
    fn mixed_chunk_conversion_accounts_for_all_imported_buffers() {
        use tidb_datatype::{CoreTime, Time, TimeType, VectorFloat32};

        let statement = crate::StatementMemory::new(1 << 26, tidb_vardef::OomAction::Log, 1);
        let floor = ChargeFloor::new(statement.operator_tracker(9));
        let memory = tidb_tiforth_statement::bind_page_floor(&statement, floor.clone()).unwrap();
        let mut kinds: Vec<_> = kinds()
            .into_iter()
            .filter(|(name, _, _)| {
                matches!(
                    *name,
                    "int" | "bigint_unsigned" | "varchar_bin" | "decimal" | "double" | "float"
                )
            })
            .collect();
        kinds.push((
            "datetime",
            declared(FieldTypeCode::Datetime, 19, 0, "", false),
            |chunk, slot, _| {
                let value = CoreTime::from_date(2026, 3, 25, 12, 34, 56, 0);
                chunk.append_time(slot, Time::new(value, TimeType::DateTime, 0).unwrap());
            },
        ));
        kinds.push((
            "vector",
            declared(FieldTypeCode::VectorFloat32, 2, 0, "", false),
            |chunk, slot, _| {
                chunk.append_vector_float32(slot, &VectorFloat32::must_create(vec![1.0, -2.0]));
            },
        ));
        let types: Vec<_> = kinds.iter().map(|(_, ty, _)| ty.clone()).collect();
        let appends: Vec<_> = kinds.iter().map(|(_, _, append)| *append).collect();
        let schema: SchemaRef = Arc::new(ArrowSchema::new(
            kinds
                .iter()
                .map(|(name, ty, _)| field_type(ty).unwrap().arrow_field(*name, true).unwrap())
                .collect::<Vec<_>>(),
        ));
        let native = native_chunk(&types, &appends);
        let page = input_selection_page(
            &native,
            &schema,
            &types,
            &memory,
            Boundary::default().inlet(0),
        )
        .unwrap();
        assert_eq!(page.num_columns(), 8);
        let (_, live, charged) = floor.charges();
        assert!(live > 0);
        assert_eq!(live, charged);
        assert_eq!(floor.boundary_usage().input_live, charged);
        assert_eq!(floor.boundary_usage().peak_without_input, 0);

        drop(page);
        assert_eq!(floor.boundary_usage().input_live, 0);
        assert_eq!(floor.charges(), (0, 0, 0));
        assert_eq!(statement.bytes_consumed(), 0);
    }

    #[test]
    fn whole_buffer_pages_match_the_row_loops() {
        let statement = crate::StatementMemory::new(1 << 26, tidb_vardef::OomAction::Log, 1);
        let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
        let kinds = kinds();
        let types: Vec<_> = kinds.iter().map(|(_, ty, _)| ty.clone()).collect();
        let appends: Vec<_> = kinds.iter().map(|(_, _, append)| *append).collect();
        let schema: SchemaRef = Arc::new(ArrowSchema::new(
            kinds
                .iter()
                .map(|(name, ty, _)| {
                    field_type(ty)
                        .unwrap_or_else(|| panic!("{name} maps"))
                        .arrow_field(*name, true)
                        .unwrap()
                })
                .collect::<Vec<_>>(),
        ));
        let native = native_chunk(&types, &appends);

        // Into Arrow: the page without a selection (whole buffers) against
        // the same rows under an identity selection (the row loops).
        let page = input_selection_page(
            &native,
            &schema,
            &types,
            &memory,
            Boundary::default().inlet(0),
        )
        .unwrap();
        let mut selected = native_chunk(&types, &appends);
        selected.set_sel(Some((0..ROWS).collect()));
        let by_row = input_selection_page(
            &selected,
            &schema,
            &types,
            &memory,
            Boundary::default().inlet(0),
        )
        .unwrap();
        for (slot, (name, _, _)) in kinds.iter().enumerate() {
            let (bulk, rows) = (page.column(slot).to_data(), by_row.column(slot).to_data());
            assert_eq!(bulk, rows, "{name}");
            // The same buffers, a NULL's zeroed slot included.
            assert_eq!(bulk.buffers(), rows.buffers(), "{name}");
            assert_eq!(bulk.nulls(), rows.nulls(), "{name}");
            assert!(bulk.null_count() > 0, "{name}");
        }

        // Back into a Chunk in three pages, the first two ending mid-byte.
        let mut written = Chunk::new(&types, 32, 1024);
        let checked = OutputCheck::default();
        for rows in [0..37, 37..203, 203..ROWS] {
            write_page(
                &page,
                rows,
                PageOutput::original(&schema),
                &types,
                &mut written,
                &checked,
                &Boundary::default(),
            )
            .unwrap();
        }
        for (slot, (name, _, _)) in kinds.iter().enumerate() {
            assert_eq!(*written.column(slot), *native.column(slot), "{name}");
            assert_eq!(
                written.column(slot).memory_usage(),
                native.column(slot).memory_usage(),
                "{name}"
            );
        }
        drop((page, by_row));
        drop(memory);
        statement.finish_statement();
        assert_eq!(statement.bytes_consumed(), 0);
    }

    /// A BOOLEAN result widens into BIGINT cells, as `append_int64` does.
    #[test]
    fn boolean_pages_match_the_row_appends() {
        let types = [FieldType::new(FieldTypeCode::LongLong)];
        let schema: SchemaRef = Arc::new(ArrowSchema::new(vec![Field::new(
            "b",
            DataType::Boolean,
            true,
        )]));
        let values: Vec<_> = (0..ROWS)
            .map(|i| (!null(0, i)).then_some(i % 3 == 0))
            .collect();
        let page = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(BooleanArray::from(values.clone()))],
        )
        .unwrap();
        let mut written = Chunk::new(&types, 32, 1024);
        let checked = OutputCheck::default();
        for rows in [0..5, 5..203, 203..ROWS] {
            write_page(
                &page,
                rows,
                PageOutput::original(&schema),
                &types,
                &mut written,
                &checked,
                &Boundary::default(),
            )
            .unwrap();
        }
        let mut native = Chunk::new(&types, 32, 1024);
        for value in values {
            match value {
                Some(value) => native.append_int64(0, i64::from(value)),
                None => native.append_null(0),
            }
        }
        assert_eq!(*written.column(0), *native.column(0));
        assert_eq!(
            written.column(0).memory_usage(),
            native.column(0).memory_usage()
        );
    }
}
