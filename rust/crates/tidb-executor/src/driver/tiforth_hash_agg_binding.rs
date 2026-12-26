//! Bind native HashAgg descriptors to the common BP operator.

use super::super::tiforth_sql_projection as columns;
use super::*;
use crate::driver::physical_builder::tiforth_routes::{self, decline, OrDecline};
use arrow_schema::{ArrowError, SchemaRef};
use tidb_datatype::Datum;
use tidb_expr::tiforth_binding::{field_type, nullable};
use tiforth_functions::aggregate::{AggregateCall, CutReport, GroupConcatArgument};
use tiforth_host_binding::{
    bind_aggregate, bind_approx_count_distinct, bind_approx_percentile, bind_group_concat,
    bind_json_aggregate, AggregateArgument, AggregateBinding, AggregateMode, ExprTypeId,
    RejectedValueText, WireAggregate, WireGroupConcat,
};
use tiforth_operator::{
    hash_agg::{HashAgg, HashAggColumn, HashAggOutput, HashAggPlan, HashAggShape},
    ordered_agg::{OrderedAgg, OrderedAggPlan},
    scalar_agg::{ScalarAgg, ScalarAggEmptyInput, ScalarAggPlan},
};
use tiforth_types::{LogicalField, LogicalSchema, SqlType};

#[derive(Clone)]
pub(super) struct TypedAggregate {
    pub(super) bound: product::BoundAggregate,
    /// The input schema native chunks convert under and the aggregate
    /// binds: every field nullable (`input_fields_from`), so a page takes
    /// each column's NULLs from the chunk
    /// (`tiforth_sql_projection::input_page`).
    pub(super) schema: SchemaRef,
    pub(super) native: Arc<[FieldType]>,
    /// The result schema the host receives, with the plan's nullability of
    /// each output (docs/requirements.md#declared-not-null-at-host-receipt).
    pub(super) declared_output: SchemaRef,
    /// Output positions and scales rounded only when writing the result Chunk.
    pub(super) decimal_output_scales: Box<[(usize, i32)]>,
    /// The arguments and grouping keys that are no input column. The
    /// aggregate binds them as the columns after `schema`'s.
    pub(super) values: Option<InputValues>,
}

/// Values an aggregate reads that are the same on every row of one opening:
/// constants, parameters and correlated columns. Each is an input column of
/// the bound aggregate, after its child's.
#[derive(Clone)]
pub(super) struct InputValues {
    /// The bound aggregate's whole input: the child's columns, then these.
    pub(super) schema: SchemaRef,
    /// The native type of each value.
    pub(super) native: Arc<[FieldType]>,
    values: Arc<[InputValue]>,
}

#[derive(Clone)]
enum InputValue {
    /// A constant's, or this execution's of a parameter or deferred constant.
    Constant(Datum),
    /// Read at each Open: an Apply writes the cell between them.
    Correlated(tidb_expr::column::CorrelatedColumn),
}

impl InputValues {
    /// The values of the opening that starts now.
    pub(super) fn open(&self) -> Vec<Datum> {
        self.values
            .iter()
            .map(|value| match value {
                InputValue::Constant(value) => value.clone(),
                InputValue::Correlated(column) => column.eval(),
            })
            .collect()
    }
}

/// Whether `expression` has the type of an untyped NULL.
fn untyped(expression: &Expression) -> bool {
    let ty = expression.static_type();
    ty.is_some_and(|ty| ty.code() == FieldTypeCode::Null)
}

/// The type an untyped NULL and a call over untyped NULLs, such as
/// `MAX(NULL)`, have in TiForth. Each value of the native type is NULL.
fn untyped_null() -> FieldType {
    FieldType::new(FieldTypeCode::LongLong)
}

/// The type an untyped NULL has as the argument at `index` of `function`,
/// which returns `result`: SUM, AVG, the variances and GROUP_CONCAT read the
/// type they return, and the key of JSON_OBJECTAGG is a string.
fn null_argument(function: &str, index: usize, result: &FieldType) -> FieldType {
    match result.code() {
        FieldTypeCode::Float | FieldTypeCode::Double => FieldType::new(FieldTypeCode::Double),
        FieldTypeCode::NewDecimal | FieldTypeCode::VarString => result.clone(),
        FieldTypeCode::Json
            if function == tidb_expression_aggregation::names::JSON_OBJECTAGG && index == 0 =>
        {
            FieldType::new(FieldTypeCode::VarString)
        }
        _ => untyped_null(),
    }
}

/// The type an aggregate reads a child column of type `ty` as, and returns
/// for an output of that type. The coprocessor's half of `MAX(NULL)` returns
/// an untyped NULL column.
pub(super) fn input_type(ty: &FieldType) -> Option<SqlType> {
    match ty.code() {
        FieldTypeCode::Null => field_type(&untyped_null()),
        _ => field_type(ty),
    }
}

/// The arguments and grouping keys [`lift_values`] took out of an aggregate.
#[derive(Default)]
struct Lifted {
    expressions: Vec<Expression>,
    values: Vec<InputValue>,
    native: Vec<FieldType>,
}

impl Lifted {
    /// Makes `expression` the input column of its value, where it is the same
    /// on every row, as in an untyped NULL column; `first` is the first
    /// position after the child's columns, and `null` the type of an untyped
    /// NULL.
    fn lift(
        &mut self,
        expression: &mut Expression,
        null: &FieldType,
        first: usize,
        ctx: &crate::StmtContext,
    ) -> Option<()> {
        let value = match &*expression {
            Expression::Constant(constant) => InputValue::Constant(
                constant
                    .eval_in(ctx)
                    .ok()
                    .or_decline("aggregate.constant")?,
            ),
            Expression::CorrelatedColumn(column) => InputValue::Correlated(column.clone()),
            Expression::Column(_) if untyped(expression) => InputValue::Constant(Datum::Null),
            _ => return Some(()),
        };
        let mut ty = expression
            .static_type()
            .or_decline("aggregate.constant")?
            .clone();
        if ty.code() == FieldTypeCode::Null {
            ty = null.clone();
        }
        // A group key and the FIRST_ROW of it read one column. Constants of
        // two types can be equal.
        let seen = self
            .expressions
            .iter()
            .zip(&self.native)
            .position(|(seen, native)| seen.equal(expression) && native.equal(&ty));
        let at = match seen {
            Some(at) => at,
            None => {
                self.expressions.push(expression.clone());
                self.values.push(value);
                self.native.push(ty);
                self.values.len() - 1
            }
        };
        let mut column = Column::new(0, self.native[at].clone());
        column.index = i64::try_from(first + at).ok()?;
        *expression = Expression::Column(column);
        Some(())
    }
}

/// Takes the constant and correlated arguments and grouping keys out of
/// `descriptors` and `groups`: each becomes an input column at `first` or
/// after it. What an aggregate binds as a constant stays: a COUNT's row, the
/// separator and texts of GROUP_CONCAT and the percentage of
/// APPROX_PERCENTILE.
fn lift_values(
    descriptors: &mut [AggFuncDesc],
    groups: &mut [Expression],
    first: usize,
    ctx: &crate::StmtContext,
) -> Option<Lifted> {
    use tidb_expression_aggregation::names;

    let mut lifted = Lifted::default();
    for descriptor in descriptors {
        if descriptor.base.ret_type.code() == FieldTypeCode::Null {
            descriptor.base.ret_type = untyped_null();
        }
        let distinct = descriptor.has_distinct;
        let (name, ret_type) = (&descriptor.base.name, &descriptor.base.ret_type);
        let args = &mut descriptor.base.args;
        let count = args.len();
        for (index, argument) in args.iter_mut().enumerate() {
            let constant = matches!(argument, Expression::Constant(_));
            let bound = match name.as_str() {
                names::COUNT => constant && !distinct,
                names::GROUP_CONCAT => constant || index + 1 == count,
                names::APPROX_PERCENTILE => index == 1,
                _ => false,
            };
            if !bound {
                let null = null_argument(name, index, ret_type);
                lifted.lift(argument, &null, first, ctx)?;
            }
        }
    }
    for group in groups {
        lifted.lift(group, &untyped_null(), first, ctx)?;
    }
    Some(lifted)
}

fn slot(expression: &Expression) -> Option<usize> {
    match expression {
        Expression::Column(column) => usize::try_from(column.index).ok(),
        _ => None,
    }
}

/// tipb `AggFunctionMode` as the shared aggregate binding names it.
fn aggregate_mode(mode: AggFunctionMode) -> Option<AggregateMode> {
    match mode {
        AggFunctionMode::Complete => Some(AggregateMode::Complete),
        AggFunctionMode::Partial1 => Some(AggregateMode::Partial1),
        AggFunctionMode::Partial2 => Some(AggregateMode::Partial2),
        AggFunctionMode::Final => Some(AggregateMode::Final),
        _ => None,
    }
}

/// An aggregate argument as far as the shared binding reads it.
fn aggregate_argument(argument: &Expression) -> AggregateArgument {
    match argument {
        Expression::Constant(value)
            if value.param_marker.is_none() && value.deferred_expr.is_none() =>
        {
            AggregateArgument::Constant {
                null: value.value.is_null(),
            }
        }
        _ => slot(argument).map_or(AggregateArgument::Other, AggregateArgument::Column),
    }
}

/// A cut GROUP_CONCAT's error 1260, as `Error::native_error` reads it back
/// from the run.
#[derive(Debug)]
pub(super) struct GroupConcatCut(pub(super) tidb_exprctx::EvalError);

impl std::fmt::Display for GroupConcatCut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl std::error::Error for GroupConcatCut {}

/// The text of a constant GROUP_CONCAT argument, which the planner cast to
/// a string; `Some(None)` is NULL.
fn constant_text(value: &tidb_expr::constant::Constant) -> Option<Option<Vec<u8>>> {
    if value.param_marker.is_some() || value.deferred_expr.is_some() {
        return None;
    }
    match &value.value {
        Datum::Null => Some(None),
        text @ (Datum::String(_) | Datum::Bytes(_)) => text.sql_bytes().ok().map(Some),
        _ => None,
    }
}

/// GROUP_CONCAT with this statement's `group_concat_max_len`. A cut is
/// reported to the statement once, whichever tasks and groups see it.
fn group_concat(
    descriptor: &AggFuncDesc,
    mode: AggregateMode,
    ctx: &crate::StmtContext,
) -> Option<AggregateCall> {
    let (separator, arguments) = descriptor
        .base
        .args
        .split_last()
        .or_decline("group_concat.separator")?;
    let Expression::Constant(separator) = separator else {
        return decline("group_concat.separator");
    };
    let separator = constant_text(separator)
        .flatten()
        .or_decline("group_concat.separator")?;
    let first = arguments.first().or_decline("group_concat.argument")?;
    let report = {
        let (ctx, first) = (ctx.clone(), first.clone());
        let reported = std::sync::atomic::AtomicBool::new(false);
        move || {
            if reported.swap(true, std::sync::atomic::Ordering::Relaxed) {
                return Ok(());
            }
            tidb_executor_aggfuncs::func_group_concat::report_cut(&ctx, &first)
                .map_err(|error| ArrowError::ExternalError(Box::new(GroupConcatCut(error))))
        }
    };
    let arguments = arguments
        .iter()
        .map(|argument| match argument {
            Expression::Constant(value) => constant_text(value).map(GroupConcatArgument::Constant),
            _ => slot(argument).map(GroupConcatArgument::Column),
        })
        .collect::<Option<Vec<_>>>()
        .or_decline("group_concat.argument")?;
    let order_by = descriptor
        .order_by_items
        .iter()
        // The same value for every row orders nothing.
        .filter(|item| {
            !matches!(
                item.expr,
                Expression::Constant(_) | Expression::CorrelatedColumn(_)
            )
        })
        .map(|item| (aggregate_argument(&item.expr), item.desc))
        .collect::<Vec<_>>();
    bind_group_concat(WireGroupConcat {
        mode,
        distinct: descriptor.has_distinct,
        arguments,
        separator: &separator,
        order_by: &order_by,
        result: tidb_expr::tiforth_binding::wire(&descriptor.base.ret_type),
        grouping_id: u64::try_from(descriptor.grouping_id).or_decline("aggregate.grouping_id")?,
        max_len: tidb_executor_aggfuncs::aggfuncs::group_concat_max_len(ctx),
        on_cut: CutReport::new(report),
    })
    .or_decline("aggregate.call:group_concat")
}

/// APPROX_PERCENTILE of a column at its constant percentage, which the planner
/// checked against [1, 100]. As in Go, DISTINCT changes nothing.
fn approx_percentile(
    descriptor: &AggFuncDesc,
    mode: AggregateMode,
    ctx: &crate::StmtContext,
) -> Option<AggregateCall> {
    let [value, percent] = descriptor.base.args.as_slice() else {
        return None;
    };
    if mode != AggregateMode::Complete || descriptor.grouping_id != 0 {
        return None;
    }
    let (percent, null) =
        tidb_expression_aggregation::approx_percentile_percent(percent, ctx).ok()?;
    if null {
        return None;
    }
    let result = tidb_expr::tiforth_binding::wire(&descriptor.base.ret_type);
    bind_approx_percentile(slot(value)?, percent, &result).ok()
}

fn resolve_column(
    descriptor: &AggFuncDesc,
    groups: &[usize],
    fields: &[LogicalField<'_>],
    native: &[FieldType],
    calls: &mut Vec<AggregateCall>,
    ctx: &crate::StmtContext,
    division_increment: u8,
) -> Option<HashAggColumn> {
    let args = descriptor.base.args.as_slice();
    let name = descriptor.base.name.as_str();
    let refused = || {
        tiforth_routes::note(format!("aggregate.call:{}", name.to_ascii_lowercase()));
    };
    let mode = aggregate_mode(descriptor.mode).or_decline("aggregate.mode")?;
    let tp = ExprTypeId::from_raw(descriptor.base.get_tipb_expr(false) as i32);
    let mut push = |call| {
        calls.push(call);
        Some(HashAggColumn::Aggregate(calls.len() - 1))
    };
    if tp == ExprTypeId::GROUP_CONCAT {
        return push(group_concat(descriptor, mode, ctx)?);
    }
    // tipb has no number for APPROX_PERCENTILE.
    if name == tidb_expression_aggregation::names::APPROX_PERCENTILE {
        let Some(call) = approx_percentile(descriptor, mode, ctx) else {
            refused();
            return None;
        };
        return push(call);
    }
    let arguments = args.iter().map(aggregate_argument).collect::<Vec<_>>();
    let aggregate = WireAggregate {
        tp,
        mode,
        distinct: descriptor.has_distinct,
        arguments: &arguments,
        result: tidb_expr::tiforth_binding::wire(&descriptor.base.ret_type),
        ordered: !descriptor.order_by_items.is_empty(),
        grouping_id: u64::try_from(descriptor.grouping_id).or_decline("aggregate.grouping_id")?,
    };
    let binding = if tp == ExprTypeId::APPROX_COUNT_DISTINCT {
        let hash = tidb_executor_aggfuncs::approx_count_distinct::value_hash;
        bind_approx_count_distinct(&aggregate, hash).map(AggregateBinding::Call)
    } else if matches!(tp, ExprTypeId::JSON_ARRAY_AGG | ExprTypeId::JSON_OBJECT_AGG) {
        let value = args.last().and_then(slot);
        let Some((field, ty)) = value.and_then(|at| Some((fields.get(at)?, native.get(at)?)))
        else {
            refused();
            return None;
        };
        bind_json_aggregate(
            &aggregate,
            (tidb_expr::tiforth_binding::wire(ty), field.sql_type),
            RejectedValueText {
                enum_or_set: columns::describe_enum_or_set,
                vector: columns::describe_vector,
            },
        )
        .map(AggregateBinding::Call)
    } else {
        bind_aggregate(&aggregate, groups, division_increment)
    };
    match binding {
        Ok(AggregateBinding::GroupKey(index)) => Some(HashAggColumn::Group(index)),
        Ok(AggregateBinding::Call(call)) => push(call),
        Err(_) => {
            refused();
            None
        }
    }
}

/// The typed HashAgg `agg` over its child output: the child's schema and
/// result types (`input_fields_from`), or, where that child is a member of
/// its segment, the output it `declared` (#refine:#189 C1b).
#[allow(clippy::too_many_arguments)]
pub(super) fn bind(
    plan: &PhysicalPlan,
    agg: &PhysicalHashAgg,
    input_schema: &Schema,
    input_types: &[FieldType],
    declared: Option<&columns::MemberOutput>,
    ctx: &crate::StmtContext,
    settings: AggregateSettings,
    shape: HashAggShape,
) -> Result<Option<TypedAggregate>, DriverError> {
    let Some(descriptors) = resolved_descriptors(&agg.agg_funcs, input_schema)? else {
        return Ok(decline("aggregate.descriptors"));
    };
    let group_items = resolve_expressions(&agg.group_by_items, input_schema)?;
    let output = plan_schema(plan)?;
    one_output_each(&descriptors, &output)?;
    bind_resolved(
        &descriptors,
        &group_items,
        &output,
        input_schema,
        input_types,
        declared,
        ctx,
        false,
        settings,
        shape,
    )
}

/// An aggregate plan has one output column for each function.
fn one_output_each(descriptors: &[AggFuncDesc], output: &Schema) -> Result<(), DriverError> {
    if output.len() == descriptors.len() {
        return Ok(());
    }
    Err(crate::ExecError::internal(format!(
        "an aggregate plan of {} functions has {} output columns",
        descriptors.len(),
        output.len()
    ))
    .into())
}

/// The StreamAgg `plan` of `descriptors` grouped by `group_items` over its
/// child output, as [`bind`] reads it, on `tasks` tasks.
pub(super) fn bind_stream(
    plan: &PhysicalPlan,
    descriptors: &[AggFuncDesc],
    group_items: &[Expression],
    input_schema: &Schema,
    input_types: &[FieldType],
    ctx: &crate::StmtContext,
    settings: AggregateSettings,
    tasks: NonZeroUsize,
) -> Result<Option<TypedAggregate>, DriverError> {
    let Some(descriptors) = resolved_descriptors(descriptors, input_schema)? else {
        return Ok(decline("aggregate.descriptors"));
    };
    let groups = resolve_expressions(group_items, input_schema)?;
    let output = plan_schema(plan)?;
    one_output_each(&descriptors, &output)?;
    bind_resolved(
        &descriptors,
        &groups,
        &output,
        input_schema,
        input_types,
        None,
        ctx,
        true,
        settings,
        HashAggShape::resident(tasks),
    )
}

#[allow(clippy::too_many_arguments)]
fn bind_resolved(
    descriptors: &[AggFuncDesc],
    group_items: &[Expression],
    output: &Schema,
    input_schema: &Schema,
    input_types: &[FieldType],
    declared: Option<&columns::MemberOutput>,
    ctx: &crate::StmtContext,
    stream: bool,
    settings: AggregateSettings,
    shape: HashAggShape,
) -> Result<Option<TypedAggregate>, DriverError> {
    bind_typed(
        descriptors,
        group_items,
        output,
        input_schema,
        input_types,
        declared,
        ctx,
        stream,
        settings,
        shape,
    )
    .transpose()
}

/// The aggregate over the child output's input fields, every one nullable
/// (`input_fields_from`): an argument, a grouping column and a HashAgg key
/// take their NULLs from the page, and the aggregate reads a NULL stored
/// under a plan NOT NULL as SQL NULL, as the native operator does. The
/// result the host receives is declared with the plan's nullability of each
/// output (`declared_output`), whatever TiForth infers; the host checks it
/// on the rows it receives
/// (docs/requirements.md#declared-not-null-at-host-receipt). Each result's
/// type must still be the plan's. Over a member of its segment it reads the
/// pages that member hands it, as `declared`.
#[allow(clippy::too_many_arguments)]
fn bind_typed(
    descriptors: &[AggFuncDesc],
    group_items: &[Expression],
    output: &Schema,
    input_schema: &Schema,
    input_types: &[FieldType],
    declared: Option<&columns::MemberOutput>,
    ctx: &crate::StmtContext,
    stream: bool,
    settings: AggregateSettings,
    shape: HashAggShape,
) -> Option<Result<TypedAggregate, DriverError>> {
    let mut descriptors = descriptors.to_vec();
    let mut group_items = group_items.to_vec();
    let lifted = lift_values(&mut descriptors, &mut group_items, input_types.len(), ctx)?;
    let descriptors = descriptors.as_slice();
    let groups = group_items
        .iter()
        .map(slot)
        .collect::<Option<Vec<_>>>()
        .or_decline("aggregate.group_not_column")?;
    let mut fields = match declared {
        Some(declared) => declared.logical_fields(),
        None => columns::input_fields_from(input_schema, input_types, input_type)?,
    };
    let child_columns = fields.len();
    for (at, ty) in lifted.native.iter().enumerate() {
        fields.push(LogicalField {
            // No child column has it: a repeated slot's id names an earlier one.
            id: u64::MAX - at as u64,
            name: "value",
            nullable: true,
            sql_type: field_type(ty).or_decline_as("R24", "input.field_type")?,
        });
    }
    let native: Arc<[FieldType]> = input_types.iter().chain(&lifted.native).cloned().collect();
    let logical = match LogicalSchema::new(&fields) {
        Ok(schema) => schema,
        Err(error) => {
            return Some(Err(crate::ExecError::internal(format!(
                "TiForth aggregate input schema: {error:?}"
            ))
            .into()))
        }
    };
    // The page layouts preserve every MyDecimal word for keys, DISTINCT and
    // arguments.
    let mut layouts = columns::page_layouts(logical);
    if let Some(declared) = declared {
        // No layouts at all are the default ones.
        let own = std::mem::take(&mut layouts);
        let layout = |at: usize| match at < child_columns {
            true => declared.layouts().get(at),
            false => own.get(at),
        };
        layouts.extend((0..fields.len()).map(|at| layout(at).copied().unwrap_or_default()));
    }
    let logical = match logical.with_layouts(&layouts) {
        Ok(schema) => schema,
        Err(error) => {
            return Some(Err(crate::ExecError::internal(format!(
                "TiForth aggregate input layout: {error:?}"
            ))
            .into()))
        }
    };
    // Every field nullable: the aggregate binds the same schema a page
    // converts under.
    let schema = columns::page_schema(logical);
    let mut calls = Vec::new();
    let outputs = descriptors
        .iter()
        .zip(&output.columns)
        .map(|(descriptor, native_column)| {
            Some(HashAggOutput {
                column: resolve_column(
                    descriptor,
                    &groups,
                    &fields,
                    &native,
                    &mut calls,
                    ctx,
                    settings.division_increment,
                )?,
                name: native_column.orig_name.clone(),
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let all_first_row = tidb_expression_aggregation::is_all_first_row(descriptors);
    let final_agg = is_final_agg(descriptors);
    let page_rows = NonZeroUsize::new(32).unwrap();
    let bound = if groups.is_empty() {
        let empty_input = if final_agg && !all_first_row {
            ScalarAggEmptyInput::EmitDefault
        } else {
            ScalarAggEmptyInput::SkipEmpty
        };
        product::BoundAggregate::Scalar(
            ScalarAgg::bind_plan(
                schema.clone(),
                logical,
                ScalarAggPlan { calls, outputs },
                empty_input,
            )
            .or_decline("aggregate.scalar_bind")?
            .with_input_tasks(shape.input_tasks),
        )
    } else if !stream {
        // HashAgg groups a key's physical NULLs into one NULL group, and the
        // host checks the declared result.
        let plan = HashAggPlan {
            groups,
            calls,
            outputs,
        };
        product::BoundAggregate::Single(
            HashAgg::bind_plan(schema.clone(), logical, plan, settings.time_zone, page_rows)
                .and_then(|bound| bound.with_shape(shape))
                .or_decline("aggregate.hash_bind")?,
        )
    } else {
        // The original StreamAgg physical plan supplies contiguous SQL key
        // classes. Use the group expression's native comparison declaration;
        // a child column bound to a different collation stays on the host.
        if !group_items.iter().zip(&groups).all(|(group, &slot)| {
            let Some(field) = fields.get(slot) else {
                return false;
            };
            group.static_type().and_then(field_type) == Some(field.sql_type)
        }) {
            return decline("stream_agg.group_key_type");
        }
        product::BoundAggregate::Ordered(
            OrderedAgg::bind(
                schema.clone(),
                logical,
                OrderedAggPlan {
                    groups,
                    calls,
                    outputs,
                },
                settings.time_zone,
                page_rows,
            )
            .or_decline("stream_agg.ordered_bind")?,
        )
    };
    // Each result's type is the plan's; its declared nullability is the
    // plan's too, whatever TiForth infers from the nullable inputs.
    let types = bound.output_types();
    if types.len() != output.columns.len() {
        return decline("aggregate.output_type");
    }
    let mut declared = Vec::with_capacity(output.columns.len());
    for (result, col) in types.iter().zip(&output.columns) {
        let ty = col.ret_type.as_ref().or_decline("aggregate.output_type")?;
        if Some(result.sql_type) != input_type(ty) {
            return decline("aggregate.output_type");
        }
        declared.push(nullable(ty));
    }
    let declared_output = Arc::new(columns::with_plan_nullability(
        &product::declared_output(&bound),
        declared,
    ));
    let (child, values) = if lifted.values.is_empty() {
        (schema, None)
    } else {
        let child = schema.project(&(0..child_columns).collect::<Vec<_>>());
        let values = InputValues {
            schema,
            native: lifted.native.into(),
            values: lifted.values.into(),
        };
        (Arc::new(child.ok()?), Some(values))
    };
    let binding = TypedAggregate {
        decimal_output_scales: columns::decimal_output_scales(descriptors),
        declared_output,
        bound,
        schema: child,
        native: input_types.into(),
        values,
    };
    Some(Ok(binding))
}

#[test]
fn scalar_first_row_declares_the_plan_nullability() {
    use tidb_datatype::FieldTypeFlags;
    use tidb_exprctx::NoColumns;
    use tidb_expression_aggregation::names;

    let mut ty = FieldType::new(FieldTypeCode::LongLong);
    ty.add_flags(FieldTypeFlags::NOT_NULL);
    ty.set_flen(20);
    ty.set_decimal(0);
    let mut column = Column::new(1, ty);
    column.index = 0;
    let input = Schema::new(vec![column.clone()]);
    let empty = crate::table_dual::TableDualExec::new(ExecutorMeta::new(input, 1, 32, 1024), 0);
    let argument = Expression::Column(column);
    let first =
        AggFuncDesc::new(&NoColumns, names::FIRST_ROW, vec![argument.clone()], false).unwrap();
    let count = AggFuncDesc::new(&NoColumns, names::COUNT, vec![argument], false).unwrap();
    let bind = |calls: &[AggFuncDesc], output: &Schema| {
        bind_resolved(
            calls,
            &[],
            output,
            empty.schema(),
            empty.ret_field_types(),
            None,
            &crate::StmtContext::for_query(),
            false,
            AggregateSettings::for_groups(&crate::StmtContext::for_query(), &[]).unwrap(),
            HashAggShape::resident(NonZeroUsize::MIN),
        )
        .unwrap()
    };

    // FIRST_ROW alone skips empty input. Its input is nullable, so TiForth
    // infers a nullable result; the host receives it under the plan's NOT
    // NULL, which it checks at receipt.
    let output = Schema::new(vec![Column::new(2, first.ret_type().clone())]);
    assert!(!nullable(first.ret_type()));
    let binding = bind(std::slice::from_ref(&first), &output).expect("NOT NULL FIRST_ROW");
    assert!(binding.schema.field(0).is_nullable());
    assert!(binding.bound.output_types()[0].nullable);
    assert!(!binding.declared_output.field(0).is_nullable());

    // The native planner clears NOT NULL for FIRST_ROW with a COUNT
    // sibling and no GROUP BY. Empty input produces (NULL, 0).
    let mut calls = [first, count];
    let all_first = tidb_expression_aggregation::is_all_first_row(&calls);
    for call in &mut calls {
        call.update_not_null_flag_4_ret_type(false, all_first)
            .unwrap();
    }
    assert!(nullable(calls[0].ret_type()));
    let mut output = Schema::new(vec![
        Column::new(2, calls[0].ret_type().clone()),
        Column::new(3, calls[1].ret_type().clone()),
    ]);
    let binding = bind(&calls, &output).expect("nullable scalar FIRST_ROW");
    assert!(binding.bound.output_types()[0].nullable);
    assert!(binding.declared_output.field(0).is_nullable());

    // A NOT NULL output declaration binds too: the declared output is the
    // plan's NOT NULL, whatever TiForth infers, so a NULL that EmitDefault
    // gives FIRST_ROW is rejected where the host receives it
    // (docs/requirements.md#declared-not-null-at-host-receipt).
    output.columns[0]
        .ret_type
        .as_mut()
        .unwrap()
        .add_flags(FieldTypeFlags::NOT_NULL);
    let binding = bind(&calls, &output).expect("a NOT NULL FIRST_ROW declaration");
    assert!(binding.bound.output_types()[0].nullable);
    assert!(!binding.declared_output.field(0).is_nullable());
    // A different output type keeps it native.
    output.columns[0]
        .ret_type
        .as_mut()
        .unwrap()
        .set_code(FieldTypeCode::Double);
    assert!(
        bind(&calls, &output).is_none(),
        "a different output type must preserve the native fallback"
    );
}

#[test]
fn decimal_sum_and_avg_distinct_bind() {
    use tidb_exprctx::NoColumns;
    use tidb_expression_aggregation::names;

    let ctx = crate::StmtContext::for_query();
    let mut ty = FieldType::new(FieldTypeCode::NewDecimal);
    ty.set_flen(40);
    ty.set_decimal(26);
    let mut column = Column::new(1, ty);
    column.index = 0;
    let arg = Expression::Column(column);
    for name in [names::SUM, names::AVG] {
        let mut desc = AggFuncDesc::new(&NoColumns, name, vec![arg.clone()], false).unwrap();
        let mut calls = Vec::new();
        assert!(
            resolve_column(&desc, &[], &[], &[], &mut calls, &ctx, 4).is_some(),
            "{name}"
        );
        desc.has_distinct = true;
        assert!(resolve_column(&desc, &[], &[], &[], &mut calls, &ctx, 4).is_some());
        assert!(
            matches!(
                calls.as_slice(),
                [AggregateCall::Decimal(_), AggregateCall::DecimalDistinct(_)]
            ),
            "{name}"
        );
    }
}

/// A `memory` page allocator for an input page test.
#[cfg(test)]
fn test_page_memory() -> (crate::StatementMemory, tiforth_memory::HostMemory) {
    let statement = crate::StatementMemory::new(1 << 20, tidb_vardef::OomAction::Log, 1);
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    (statement, memory)
}

/// `SUM(5)` and `MAX(NULL)`: each value is a constant column of every page,
/// made at the opening's first page.
#[test]
fn values_make_their_columns_once_an_opening() {
    use tidb_exprctx::NoColumns;
    use tidb_expression_aggregation::names;

    let mut column = Column::new(1, FieldType::new(FieldTypeCode::LongLong));
    column.index = 0;
    let input = Schema::new(vec![column]);
    let child = crate::table_dual::TableDualExec::new(ExecutorMeta::new(input, 1, 32, 1024), 0);
    let constant = |value, code| {
        Expression::Constant(tidb_expr::constant::Constant::new(
            value,
            FieldType::new(code),
        ))
    };
    let calls = [
        (names::SUM, constant(Datum::Int(5), FieldTypeCode::LongLong)),
        (names::MAX, constant(Datum::Null, FieldTypeCode::Null)),
    ]
    .map(|(name, argument)| AggFuncDesc::new(&NoColumns, name, vec![argument], false).unwrap());
    assert_eq!(calls[1].ret_type().code(), FieldTypeCode::Null);
    let output = Schema::new(
        (2..)
            .zip(&calls)
            .map(|(id, call)| Column::new(id, call.ret_type().clone()))
            .collect(),
    );
    let binding = bind_resolved(
        &calls,
        &[],
        &output,
        child.schema(),
        child.ret_field_types(),
        None,
        &crate::StmtContext::for_query(),
        false,
        AggregateSettings::for_groups(&crate::StmtContext::for_query(), &[]).unwrap(),
        HashAggShape::resident(NonZeroUsize::MIN),
    )
    .unwrap()
    .expect("constant arguments bind");
    let values = binding.values.as_ref().unwrap();
    assert_eq!(binding.schema.fields().len(), 1);
    assert_eq!(values.schema.fields().len(), 3);

    let (_statement, memory) = test_page_memory();
    let input = super::input::Input::new(
        memory.clone(),
        binding.schema.clone(),
        binding.native.clone(),
    );
    let columns = product::ValueColumns::new(values, memory);
    let mut first = None;
    for rows in [3, 8, 1] {
        let mut chunk = Chunk::new(&binding.native, 8, 8);
        for row in 0..rows {
            chunk.append_int64(0, row);
        }
        let page = input
            .page(
                &chunk,
                super::super::tiforth_route_stats::Boundary::default().inlet(0),
            )
            .unwrap();
        let output = columns.append(&tiforth_operator::Batch::all(page)).unwrap();
        let output = output.page();
        assert_eq!(output.num_rows(), rows as usize);
        assert!(!output.column(0).is_constant());
        let (fives, nulls) = (output.column(1), output.column(2));
        assert!(fives.is_constant() && nulls.is_constant());
        assert_eq!(nulls.into_array().null_count(), 1);
        let fives = fives.into_array();
        let words = fives.as_any().downcast_ref::<arrow_array::Int64Array>();
        assert_eq!(words.unwrap().values(), &[5]);
        let first = first.get_or_insert_with(|| fives.clone());
        assert!(Arc::ptr_eq(first, fives), "one array for every page");
    }
}

/// I1: `GROUP_CONCAT(s ORDER BY s)` over a read of `s`, declared NOT NULL,
/// that stores a NULL. The aggregate's input declares `s` nullable, as
/// every input field (`input_fields_from`), so a page with the NULL enters
/// TiForth, and GROUP_CONCAT skips it as Go does. Its result is nullable in
/// the plan, so no row the host receives can violate a declaration.
///
/// Before the fix this path converted the page under the plan's NOT NULL, and
/// `Input::page` failed it with an input `NullabilityViolation`
/// (#refine:#216 I1).
#[test]
fn ordered_group_concat_reads_a_stored_null_argument_as_sql_null() {
    use tidb_datatype::FieldTypeFlags;
    use tidb_exprctx::NoColumns;
    use tidb_expression_aggregation::{names, ByItems};

    let mut ty = FieldType::new(FieldTypeCode::Varchar);
    ty.set_flen(10);
    ty.set_charset_name("utf8mb4");
    ty.set_collation_name("utf8mb4_bin");
    ty.add_flags(FieldTypeFlags::NOT_NULL);
    let mut column = Column::new(1, ty);
    column.index = 0;
    column.id = 7;
    let input = Schema::new(vec![column.clone()]);
    let child = crate::table_dual::TableDualExec::new(ExecutorMeta::new(input, 1, 32, 1024), 0);
    let argument = Expression::Column(column.clone());
    let separator = Expression::Constant(tidb_expr::constant::Constant::new(
        Datum::Bytes(b",".to_vec()),
        FieldType::new(FieldTypeCode::VarString),
    ));
    let mut descriptor = AggFuncDesc::new(
        &NoColumns,
        names::GROUP_CONCAT,
        vec![argument.clone(), separator],
        false,
    )
    .unwrap();
    descriptor
        .order_by_items
        .push(ByItems::new(argument, false));
    let output = Schema::new(vec![Column::new(2, descriptor.ret_type().clone())]);
    let binding = bind_resolved(
        std::slice::from_ref(&descriptor),
        &[],
        &output,
        child.schema(),
        child.ret_field_types(),
        None,
        &crate::StmtContext::for_query(),
        false,
        AggregateSettings::for_groups(&crate::StmtContext::for_query(), &[]).unwrap(),
        HashAggShape::resident(NonZeroUsize::MIN),
    )
    .unwrap()
    .expect("ordered GROUP_CONCAT binds");
    assert_eq!(binding.bound.name(), "ScalarAgg");
    // The argument takes its NULLs from the page.
    assert!(binding.schema.field(0).is_nullable());
    assert!(binding.declared_output.field(0).is_nullable());

    let (_statement, memory) = test_page_memory();
    let input = super::input::Input::new(memory, binding.schema.clone(), binding.native.clone());
    let mut chunk = Chunk::new(&binding.native, 4, 4);
    for value in [Some(&b"b"[..]), None, Some(&b"a"[..])] {
        match value {
            Some(value) => chunk.append_bytes(0, value),
            None => chunk.append_null(0),
        }
    }
    // The page takes the bound input itself, which the aggregate admits.
    let page = input
        .page(
            &chunk,
            super::super::tiforth_route_stats::Boundary::default().inlet(0),
        )
        .unwrap();
    assert_eq!(page.schema_ref(), &binding.schema);
    assert_eq!(page.num_rows(), 3);
    assert!(page.column(0).is_null(1));
}

/// I3: a HashAgg whose result outputs its only grouping key `k`, declared
/// NOT NULL, over a page that stores a NULL `k`. The key takes its NULLs
/// from the page, so the page enters TiForth and the NULL rows form one
/// NULL group. The host checks `k`'s declaration only on the rows it
/// receives: a LIMIT that stops before the NULL group's row succeeds, and
/// receiving that row fails with `NullabilityViolation`.
///
/// Before the fix every NOT NULL key that the result outputs kept the plan's
/// layout, and `Input::page` failed the page with an input
/// `NullabilityViolation` before the aggregate saw it. Now the key is
/// nullable in the input, as every input field (`input_fields_from`), and
/// only the declared output keeps the plan's NOT NULL.
#[test]
fn hash_agg_takes_an_output_null_key_from_the_page_and_checks_it_at_receipt() {
    use tidb_datatype::FieldTypeFlags;
    use tidb_exprctx::NoColumns;
    use tidb_expression_aggregation::names;

    let bigint = |not_null: bool| {
        let mut ty = FieldType::new(FieldTypeCode::LongLong);
        if not_null {
            ty.add_flags(FieldTypeFlags::NOT_NULL);
        }
        ty.set_flen(20);
        ty.set_decimal(0);
        ty
    };
    let mut k = Column::new(1, bigint(true));
    k.index = 0;
    let mut v = Column::new(2, bigint(false));
    v.index = 1;
    let input = Schema::new(vec![k.clone(), v.clone()]);
    let child = crate::table_dual::TableDualExec::new(ExecutorMeta::new(input, 1, 32, 1024), 0);
    let groups = [Expression::Column(k)];
    let first =
        AggFuncDesc::new(&NoColumns, names::FIRST_ROW, vec![groups[0].clone()], false).unwrap();
    let count =
        AggFuncDesc::new(&NoColumns, names::COUNT, vec![Expression::Column(v)], false).unwrap();
    assert!(!nullable(first.ret_type()));
    let output = Schema::new(vec![
        Column::new(3, first.ret_type().clone()),
        Column::new(4, count.ret_type().clone()),
    ]);
    let binding = bind_resolved(
        &[first.clone(), count.clone()],
        &groups,
        &output,
        child.schema(),
        child.ret_field_types(),
        None,
        &crate::StmtContext::for_query(),
        false,
        AggregateSettings::for_groups(&crate::StmtContext::for_query(), &groups).unwrap(),
        HashAggShape::resident(NonZeroUsize::MIN),
    )
    .unwrap()
    .expect("HashAgg binds");
    assert_eq!(binding.bound.name(), "HashAgg");
    // The output key takes its NULLs from the page.
    assert!(binding.schema.field(0).is_nullable());
    // The host receives `k` under its NOT NULL declaration.
    assert!(!binding.declared_output.field(0).is_nullable());

    let (_statement, memory) = test_page_memory();
    let input = super::input::Input::new(memory, binding.schema.clone(), binding.native.clone());
    let mut chunk = Chunk::new(&binding.native, 4, 4);
    for (k, v) in [(Some(1), 10), (None, 20), (Some(1), 30)] {
        match k {
            Some(k) => chunk.append_int64(0, k),
            None => chunk.append_null(0),
        }
        chunk.append_int64(1, v);
    }
    // The page takes the bound input itself, which HashAgg admits.
    let page = input
        .page(
            &chunk,
            super::super::tiforth_route_stats::Boundary::default().inlet(0),
        )
        .unwrap();
    assert_eq!(page.schema_ref(), &binding.schema);
    assert!(page.column(0).is_null(1));

    // The groups (1, 2) and (NULL, 1) as the aggregate emits them: its
    // output key is nullable over the nullable input, and only the declared
    // output applies `k`'s NOT NULL.
    assert!(binding.bound.output_schema().field(0).is_nullable());
    let groups_page = tiforth_types::record_batch_with_source_validity(
        binding.bound.output_schema(),
        vec![
            Arc::new(arrow_array::Int64Array::from(vec![Some(1), None])) as arrow_array::ArrayRef,
            Arc::new(arrow_array::Int64Array::from(vec![2, 1])) as arrow_array::ArrayRef,
        ],
        2,
    )
    .unwrap();
    let types = [first.ret_type().clone(), count.ret_type().clone()];
    let receive = |rows: std::ops::Range<usize>| {
        let mut req = Chunk::new(&types, 4, 4);
        columns::write_page(
            &groups_page,
            rows,
            columns::PageOutput::aggregate(
                &binding.declared_output,
                &binding.decimal_output_scales,
            ),
            &types,
            &mut req,
            &columns::OutputCheck::default(),
            &Default::default(),
        )
        .map(|()| req.num_rows())
    };
    // A LIMIT 1 above the aggregate receives the first group only.
    assert_eq!(receive(0..1).unwrap(), 1);
    // Receiving the NULL group's row violates `k`'s declaration.
    let error = receive(0..2).unwrap_err();
    assert!(
        format!("{error:?}").contains("TiForth SQL fragment output: NullabilityViolation"),
        "{error:?}"
    );
}
