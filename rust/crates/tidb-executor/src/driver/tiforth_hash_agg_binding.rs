//! Bind native HashAgg descriptors to the common BP operator.

use super::super::tiforth_sql_projection as columns;
use super::*;
use arrow_schema::SchemaRef;
use tidb_datatype::Datum;
use tidb_expr::tiforth_binding::{field_type, nullable, result_type};
use tidb_proto::tipb::ScalarFuncSig;
use tiforth_functions::aggregate::{AggregateCall, GroupConcat};
use tiforth_host_binding::{
    bind_aggregate, AggregateArgument, AggregateBinding, AggregateMode, Decline, ExprTypeId, WireAggregate,
};
use tiforth_operator::{
    hash_agg::{
        GlobalGroupConcat, GlobalGroupConcatMode, HashAgg, HashAggColumn, HashAggOutput,
        HashAggPlan, HashAggShape,
    },
    ordered_agg::{OrderedAgg, OrderedAggPlan},
    ordering::SortDirection,
    scalar_agg::{ScalarAgg, ScalarAggEmptyInput, ScalarAggPlan},
};
use tiforth_types::{LogicalSchema, SqlKind, SqlType};
use crate::driver::physical_builder::tiforth_routes::{self, decline, OrDecline};

pub(super) struct TypedAggregate {
    pub(super) bound: product::BoundAggregate,
    /// The declared input schema native chunks convert under.
    pub(super) schema: SchemaRef,
    pub(super) native: Arc<[FieldType]>,
    /// The bound Arrow input when the aggregate takes some NOT NULL columns'
    /// NULLs from the page: those fields are nullable. Without it a page
    /// binds under `schema`. Either way a page converts as every input page
    /// does (`tiforth_sql_projection::input_page_under`).
    pub(super) carrier: Option<SchemaRef>,
    /// The result schema the host receives, with the declared nullability
    /// of each output (docs/requirements.md#declared-not-null-at-host-receipt).
    pub(super) declared_output: SchemaRef,
    /// Output positions and scales rounded only when writing the result Chunk.
    pub(super) decimal_output_scales: Box<[(usize, i32)]>,
}

fn slot(expression: &Expression) -> Option<usize> {
    match expression {
        Expression::Column(column) if column.virtual_expr.is_none() => {
            usize::try_from(column.index).ok()
        }
        _ => None,
    }
}

pub(super) fn accepts_native_projection(agg: &PhysicalHashAgg, expressions: &[Expression]) -> bool {
    let (mut decimal, mut double) = (false, false);
    for agg in &agg.agg_funcs {
        let tp = ExprTypeId::from_raw(agg.base.get_tipb_expr(false) as i32);
        decimal |= matches!(tp, ExprTypeId::SUM | ExprTypeId::AVG);
        double |= tp.variance().is_some();
        if decimal && double {
            break;
        }
    }
    if !decimal && !double {
        return false;
    }
    let mut has_cast = false;
    for expr in expressions {
        if matches!(expr, Expression::Column(column) if column.virtual_expr.is_none()) {
            continue;
        }
        let Expression::ScalarFunction(cast) = expr else {
            return false;
        };
        let [Expression::Column(column)] = cast.args.as_slice() else {
            return false;
        };
        if cast.func_name.lowercase() != "cast"
            || column.virtual_expr.is_some()
            || !matches!(
                column
                    .ret_type
                    .as_ref()
                    .and_then(field_type)
                    .map(|ty| ty.kind),
                Some(SqlKind::Signed { .. } | SqlKind::Unsigned { .. })
            )
        {
            return false;
        }
        let target = cast
            .ret_type
            .as_ref()
            .and_then(result_type)
            .map(|ty| ty.kind);
        let eligible = match target {
            Some(SqlKind::Decimal { .. }) => decimal,
            Some(SqlKind::Float64) => double && cast.pb_code() == ScalarFuncSig::CastIntAsReal,
            _ => false,
        };
        if !eligible {
            return false;
        }
        has_cast = true;
    }
    has_cast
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

pub(super) struct GroupConcatProof {
    max_rows: usize,
    input: GroupConcatInput,
    max_len: u64,
}

impl GroupConcatProof {
    /// The aggregate binds TiForth's `GlobalGroupConcat`, which runs one
    /// task (`tiforth_tasks`).
    pub(super) fn binds_global_group_concat(&self) -> bool {
        matches!(self.input, GroupConcatInput::OrderedColumn { .. })
    }
}

enum GroupConcatInput {
    Projection(Vec<Option<usize>>),
    OrderedColumn {
        mode: GlobalGroupConcatMode,
        id: i64,
        max_bytes: usize,
    },
}

fn cast_width(expression: &Expression) -> Option<usize> {
    let Expression::ScalarFunction(cast) = expression else {
        return None;
    };
    let [input @ Expression::Column(column)] = cast.get_args() else {
        return None;
    };
    let source = input.static_type()?;
    let target = cast.ret_type.as_ref()?;
    // This is the native decimal spelling of one signed BIGINT. A
    // var_string(20) accommodates the sign plus every possible digit.
    // Keep the native projection and use its value bytes as-is.
    (column.virtual_expr.is_none()
        && signed_bigint(source)
        && cast.pb_code() == ScalarFuncSig::CastIntAsString
        && target.code() == FieldTypeCode::VarString
        && !target.is_array()
        && target.flen() == 20
        && matches!(result_type(target)?.kind, SqlKind::Binary(_)))
    .then_some(20)
}

fn root_row_bound(plan: &PhysicalPlan) -> Option<usize> {
    let (offset, count) = match plan {
        PhysicalPlan::TopN(topn) if topn.partition_by.is_empty() => (topn.offset, topn.count),
        PhysicalPlan::Limit(limit) if limit.partition_by.is_empty() => (limit.offset, limit.count),
        PhysicalPlan::TableDual(dual) => return Some(dual.row_count),
        _ => return None,
    };
    usize::try_from(count.min(u64::MAX - offset)).ok()
}

fn ordered_string_column(
    descriptor: &AggFuncDesc,
    root_bound: &PhysicalPlan,
) -> Option<GroupConcatInput> {
    let [Expression::Column(argument), _separator] = descriptor.base.args.as_slice() else {
        return None;
    };
    let argument_type = argument.ret_type.as_ref()?;
    if argument.virtual_expr.is_some() {
        return None;
    }
    let mode = match (
        descriptor.has_distinct,
        descriptor.order_by_items.as_slice(),
    ) {
        (true, []) => GlobalGroupConcatMode::Distinct,
        (false, [item]) => {
            let Expression::Column(order) = &item.expr else {
                return None;
            };
            if order.virtual_expr.is_some()
                || order.unique_id != argument.unique_id
                || field_type(order.ret_type.as_ref()?)? != field_type(argument_type)?
            {
                return None;
            }
            GlobalGroupConcatMode::OrderBy(if item.desc {
                SortDirection::Descending
            } else {
                SortDirection::Ascending
            })
        }
        _ => return None,
    };
    let PhysicalPlan::TableReader(reader) = only_child(root_bound).ok()? else {
        return None;
    };
    if reader.store_type != tidb_kv::store_type::StoreType::TiKv {
        return None;
    }
    let storage = reader.table_plan.as_deref()?;
    let scan = match storage {
        PhysicalPlan::Limit(limit) if limit.partition_by.is_empty() => only_child(storage).ok()?,
        _ => storage,
    };
    let PhysicalPlan::TableScan(scan) = scan else {
        return None;
    };
    // The root Limit enforces the row bound. The ordered table reader
    // establishes the input order before the serial aggregate sees any row.
    // Refuse scans whose storage fans out by partition or grouped range.
    if !scan.keep_order
        || scan.is_partition
        || scan.dynamic_partition_access.is_some()
        || !scan.group_by_col_idxs.is_empty()
        || scan
            .table
            .as_ref()
            .is_none_or(|table| table.read().is_common_handle)
    {
        return None;
    }
    let column = scan
        .columns
        .iter()
        .find(|column| column.read().id == argument.id)?
        .read();
    let ty = &column.field_type;
    if !column.generated_expr_string.is_empty()
        || ty.code() != FieldTypeCode::Varchar
        || ty.is_array()
        || field_type(ty)? != field_type(argument_type)?
        || !matches!(field_type(ty)?.kind, SqlKind::Binary(_))
    {
        return None;
    }
    let max_bytes = usize::try_from(ty.flen().checked_mul(ty.charset().maxlen())?).ok()?;
    Some(GroupConcatInput::OrderedColumn {
        mode,
        id: column.id,
        max_bytes,
    })
}

pub(super) fn group_concat_proof(
    agg: &PhysicalHashAgg,
    child: &PhysicalPlan,
    ctx: &crate::StmtContext,
) -> Result<Option<GroupConcatProof>, DriverError> {
    let [descriptor] = agg.agg_funcs.as_slice() else {
        return Ok(None);
    };
    if descriptor.base.name != "group_concat"
        || descriptor.mode != AggFunctionMode::Complete
        || descriptor.grouping_id != 0
    {
        return Ok(None);
    }
    let (root_bound, input) = if !descriptor.has_distinct && descriptor.order_by_items.is_empty() {
        let PhysicalPlan::Projection(project) = child else {
            return Ok(None);
        };
        (
            only_child(child)?,
            GroupConcatInput::Projection(project.exprs.iter().map(cast_width).collect()),
        )
    } else if agg.group_by_items.is_empty() && root_row_bound(child).is_some() {
        let Some(input) = ordered_string_column(descriptor, child) else {
            return Ok(None);
        };
        (child, input)
    } else {
        return Ok(None);
    };
    Ok(root_row_bound(root_bound).map(|max_rows| GroupConcatProof {
        max_rows,
        input,
        max_len: tidb_executor_aggfuncs::aggfuncs::group_concat_max_len(ctx),
    }))
}

fn group_concat_options(
    args: &[Expression],
    descriptor: &AggFuncDesc,
    proof: &GroupConcatProof,
) -> Option<(GroupConcat, Vec<usize>)> {
    let (separator, arguments) = args.split_last().or_decline("group_concat.separator")?;
    let Expression::Constant(separator) = separator else {
        return decline("group_concat.separator");
    };
    if separator.param_marker.is_some()
        || separator.deferred_expr.is_some()
        || !matches!(&separator.value, Datum::String(_) | Datum::Bytes(_))
    {
        return decline("group_concat.separator");
    }
    let slots = arguments.iter().map(slot).collect::<Option<Vec<_>>>().or_decline("group_concat.argument_not_column")?;
    let widths = match &proof.input {
        GroupConcatInput::Projection(widths) => slots
            .iter()
            .map(|&slot| widths.get(slot).copied().flatten())
            .collect::<Option<Vec<_>>>()
            .or_decline("group_concat.argument_width")?,
        GroupConcatInput::OrderedColumn { id, max_bytes, .. } => {
            let [Expression::Column(column)] = arguments else {
                return decline("group_concat.ordered_argument");
            };
            if column.id != *id {
                return decline("group_concat.ordered_argument");
            }
            vec![*max_bytes]
        }
    };
    Some((
        GroupConcat {
            arguments: slots,
            separator: separator.value.sql_bytes().or_decline("group_concat.separator")?,
            result: result_type(&descriptor.base.ret_type).or_decline("group_concat.result_type")?,
            max_len: proof.max_len,
            max_group_rows: Some(proof.max_rows),
        },
        widths,
    ))
}

fn resolve_column(
    descriptor: &AggFuncDesc,
    groups: &[usize],
    calls: &mut Vec<AggregateCall>,
    group_concat_proof: Option<&GroupConcatProof>,
    division_increment: u8,
) -> Option<HashAggColumn> {
    let args = descriptor.base.args.as_slice();
    let mode = aggregate_mode(descriptor.mode).or_decline("aggregate.mode")?;
    let tp = ExprTypeId::from_raw(descriptor.base.get_tipb_expr(false) as i32);
    let call = if tp == ExprTypeId::GROUP_CONCAT {
        // The shared binding declines GROUP_CONCAT: its result bound needs
        // this planner's proof of the row bound and argument widths.
        if descriptor.grouping_id != 0
            || !descriptor.order_by_items.is_empty()
            || descriptor.has_distinct
            || mode != AggregateMode::Complete
        {
            return decline("group_concat.shape");
        }
        let proof = group_concat_proof.or_decline("group_concat.no_row_bound")?;
        let (call, max_argument_bytes) = group_concat_options(args, descriptor, proof)?;
        AggregateCall::GroupConcatPrepared {
            call,
            max_argument_bytes,
        }
    } else {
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
        let binding = match bind_aggregate(&aggregate, groups, division_increment) {
            Ok(binding) => binding,
            Err(Decline::UnknownExprType(raw)) => {
                tiforth_routes::note_unknown_expr_type(raw);
                return None;
            }
            Err(_) => {
                tiforth_routes::note(format!("aggregate.call:{}", descriptor.base.name.to_ascii_lowercase()));
                return None;
            }
        };
        match binding {
            AggregateBinding::GroupKey(index) => return Some(HashAggColumn::Group(index)),
            AggregateBinding::Call(call) => call,
        }
    };
    let index = calls.len();
    calls.push(call);
    Some(HashAggColumn::Aggregate(index))
}

pub(super) fn bind(
    plan: &PhysicalPlan,
    agg: &PhysicalHashAgg,
    child: &dyn Executor,
    group_concat: Option<&GroupConcatProof>,
    settings: AggregateSettings,
    shape: HashAggShape,
) -> Result<Option<TypedAggregate>, DriverError> {
    let Some(descriptors) = resolved_descriptors(&agg.agg_funcs, child.schema())? else {
        return Ok(decline("aggregate.descriptors"));
    };
    let group_items = resolve_expressions(&agg.group_by_items, child.schema())?;
    let output = plan_schema(plan)?;
    if output.len() != descriptors.len() {
        return Ok(decline("aggregate.output_count"));
    }
    bind_resolved(
        &descriptors,
        &group_items,
        &output,
        child,
        group_concat,
        false,
        settings,
        shape,
    )
}

pub(super) fn bind_stream(
    plan: &PhysicalPlan,
    descriptors: &[AggFuncDesc],
    group_items: &[Expression],
    child: &dyn Executor,
    settings: AggregateSettings,
    tasks: NonZeroUsize,
) -> Result<Option<TypedAggregate>, DriverError> {
    let Some(descriptors) = resolved_descriptors(descriptors, child.schema())? else {
        return Ok(decline("aggregate.descriptors"));
    };
    let groups = resolve_expressions(group_items, child.schema())?;
    let output = plan_schema(plan)?;
    if output.len() != descriptors.len() {
        return Ok(decline("aggregate.output_count"));
    }
    if descriptors
        .iter()
        .any(|call| call.has_distinct && call.mode != AggFunctionMode::Complete)
    {
        return Ok(decline("stream_agg.partial_distinct"));
    }
    bind_resolved(
        &descriptors,
        &groups,
        &output,
        child,
        None,
        true,
        settings,
        HashAggShape::resident(tasks),
    )
}

fn bind_resolved(
    descriptors: &[AggFuncDesc],
    group_items: &[Expression],
    output: &Schema,
    child: &dyn Executor,
    group_concat: Option<&GroupConcatProof>,
    stream: bool,
    settings: AggregateSettings,
    shape: HashAggShape,
) -> Result<Option<TypedAggregate>, DriverError> {
    let bind = |relax| {
        bind_with_input_nullability(
            descriptors,
            group_items,
            output,
            child,
            group_concat,
            stream,
            settings,
            shape,
            relax,
        )
    };
    let Some((binding, check_declared)) = bind(true).transpose()? else {
        return Ok(None);
    };
    if check_declared {
        // FIRST_ROW with EmitDefault, for instance, can return NULL even
        // with a NOT NULL argument. Keep the native fallback if the same
        // plan bound against the declared inputs still disagrees.
        if bind(false).transpose()?.is_none() {
            tiforth_routes::note("aggregate.declared_nullability");
            return Ok(None);
        }
    }
    Ok(Some(binding))
}

// The returned flag means at least one nullable result needs a second
// check against the declared inputs before the host can use this binding.
fn bind_with_input_nullability(
    descriptors: &[AggFuncDesc],
    group_items: &[Expression],
    output: &Schema,
    child: &dyn Executor,
    group_concat: Option<&GroupConcatProof>,
    stream: bool,
    settings: AggregateSettings,
    shape: HashAggShape,
    relax: bool,
) -> Option<Result<(TypedAggregate, bool), DriverError>> {
    let groups = group_items.iter().map(slot).collect::<Option<Vec<_>>>().or_decline("aggregate.group_not_column")?;
    let mut fields = columns::input_fields_for(child, field_type)?;
    if stream || groups.is_empty() {
        let mut unsigned_counts = Vec::new();
        for descriptor in descriptors.iter().filter(|call| {
            call.mode == AggFunctionMode::Final && call.base.name.eq_ignore_ascii_case("avg")
        }) {
            let [count, _] = descriptor.base.args.as_slice() else {
                return decline("aggregate.final_avg_arguments");
            };
            let index = slot(count).or_decline("aggregate.final_avg_arguments")?;
            if matches!(
                fields.get(index).or_decline("aggregate.final_avg_arguments")?.sql_type.kind,
                SqlKind::Unsigned {
                    original_bits: 64,
                    ..
                }
            ) {
                unsigned_counts.push(index);
            }
        }
        for count in unsigned_counts {
            if groups.contains(&count)
                || descriptors.iter().any(|call| {
                    call.base.args.iter().enumerate().any(|(i, arg)| {
                        slot(arg) == Some(count)
                            && !(i == 0
                                && call.mode == AggFunctionMode::Final
                                && call.base.name.eq_ignore_ascii_case("avg"))
                    })
                })
            {
                // The requested slot also needs its original unsigned type.
                return decline("aggregate.final_avg_unsigned_count");
            }
            // Endpoint AVG declares U64. Retain the native FieldType for the
            // decoder and narrow only the final AVG's Arrow input carrier.
            fields[count].sql_type = SqlType::new(SqlKind::Signed {
                original_bits: 64,
                display_width: None,
            })
            .or_decline("aggregate.final_avg_unsigned_count")?;
        }
    }
    let logical = match LogicalSchema::new(&fields) {
        Ok(schema) => schema,
        Err(error) => {
            return Some(Err(crate::ExecError::internal(format!(
                "TiForth aggregate input schema: {error:?}"
            ))
            .into()))
        }
    };
    // Bind both views to the same physical input. Nullability relaxation
    // must preserve every MyDecimal word for keys, DISTINCT and arguments.
    let layouts = columns::page_layouts(logical);
    let logical = match logical.with_layouts(&layouts) {
        Ok(schema) => schema,
        Err(error) => {
            return Some(Err(crate::ExecError::internal(format!(
                "TiForth aggregate input layout: {error:?}"
            ))
            .into()))
        }
    };
    let schema = columns::page_schema(logical);
    // A column declared NOT NULL may store a NULL. The aggregate reads an
    // argument, and GlobalGroupConcat, OrderedAgg and ScalarAgg also a
    // grouping column, as declared nullable, so the NULL is aggregated as
    // the native operator aggregates it. The host checks the declared result
    // on the rows it receives (`declared_output`;
    // docs/requirements.md#declared-not-null-at-host-receipt). HashAgg keys
    // take their NULLs from the page (below).
    let relaxed: Vec<usize> = (0..fields.len())
        .filter(|slot| {
            relax
                && !fields[*slot].nullable
                && (stream || groups.is_empty() || !groups.contains(slot))
        })
        .collect();
    let mut nullable_fields = fields.clone();
    for &slot in &relaxed {
        nullable_fields[slot].nullable = true;
    }
    let logical = match LogicalSchema::new(&nullable_fields)
        .and_then(|schema| schema.with_layouts(&layouts))
    {
        Ok(schema) => schema,
        Err(error) => {
            return Some(Err(crate::ExecError::internal(format!(
                "TiForth aggregate input schema: {error:?}"
            ))
            .into()))
        }
    };
    if let Some(
        proof @ GroupConcatProof {
            input: GroupConcatInput::OrderedColumn { mode, .. },
            ..
        },
    ) = group_concat
    {
        let [descriptor] = descriptors else {
            return decline("group_concat.ordered_shape");
        };
        let [native_column] = output.columns.as_slice() else {
            return decline("group_concat.ordered_shape");
        };
        let (call, widths) = group_concat_options(&descriptor.base.args, descriptor, proof)?;
        let [max_argument_bytes] = widths.as_slice() else {
            return decline("group_concat.ordered_shape");
        };
        // GROUP_CONCAT skips a NULL argument, which its result declaration
        // admits: it is nullable, as checked below.
        let input = carrier(&schema, &relaxed);
        let bound = GlobalGroupConcat::bind(
            input.clone(),
            logical,
            *mode,
            call,
            *max_argument_bytes,
            native_column.orig_name.clone(),
            NonZeroUsize::new(32).unwrap(),
        )
        .or_decline("group_concat.ordered_bind")?;
        let result = bound.result_type();
        let ty = native_column.ret_type.as_ref().or_decline("aggregate.output_type")?;
        if result.sql_type != result_type(ty).or_decline("aggregate.output_type")?
            || result.nullable && !nullable(ty)
        {
            return decline("aggregate.output_type");
        }
        let bound = product::BoundAggregate::GlobalGroupConcat(bound);
        let binding = TypedAggregate {
            declared_output: product::declared_output(&bound),
            decimal_output_scales: Box::default(),
            bound,
            carrier: (!relaxed.is_empty()).then_some(input),
            schema,
            native: child.ret_field_types().into(),
        };
        return Some(Ok((binding, false)));
    }
    let mut calls = Vec::new();
    let outputs = descriptors
        .iter()
        .zip(&output.columns)
        .map(|(descriptor, native_column)| {
            Some(HashAggOutput {
                column: resolve_column(
                    descriptor,
                    &groups,
                    &mut calls,
                    group_concat,
                    settings.division_increment,
                )?,
                name: native_column.orig_name.clone(),
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let all_first_row = tidb_expression_aggregation::is_all_first_row(descriptors);
    let final_agg = is_final_agg(descriptors);
    let page_rows = NonZeroUsize::new(32).unwrap();
    let mut carried = relaxed.clone();
    let bound = if groups.is_empty() {
        let empty_input = if final_agg && !all_first_row {
            ScalarAggEmptyInput::EmitDefault
        } else {
            ScalarAggEmptyInput::SkipEmpty
        };
        product::BoundAggregate::Scalar(
            ScalarAgg::bind_with_empty_input(
                carrier(&schema, &carried),
                logical,
                ScalarAggPlan { calls, outputs },
                shape.input_tasks,
                empty_input,
            )
            .or_decline("aggregate.scalar_bind")?,
        )
    } else if !stream {
        // A grouping column declared NOT NULL takes its NULLs from the page:
        // they form one NULL group. The host checks that group's row where
        // it receives it, against the key's NOT NULL declaration when the
        // result outputs the key (`declared_output`;
        // docs/requirements.md#declared-not-null-at-host-receipt). Pages keep
        // the declared conversion, so a NULL-free page carries no extra
        // bitmap.
        let physical = groups.iter().any(|slot| !schema.field(*slot).is_nullable());
        if physical {
            carried.extend(
                groups
                    .iter()
                    .filter(|slot| !schema.field(**slot).is_nullable()),
            );
        }
        let input = carrier(&schema, &carried);
        let plan = HashAggPlan {
            groups,
            calls,
            outputs,
        };
        product::BoundAggregate::Single(if physical {
            HashAgg::bind_with_native_source_validity(
                input,
                logical,
                plan,
                settings.time_zone,
                shape,
                page_rows,
            )
            .or_decline("aggregate.hash_bind")?
        } else {
            HashAgg::bind(input, logical, plan, settings.time_zone, shape, page_rows)
                .or_decline("aggregate.hash_bind")?
        })
    } else {
        // The original StreamAgg physical plan supplies contiguous SQL key
        // classes. Use the group expression's native comparison declaration;
        // a child column bound to a different collation stays on the host.
        if !group_items.iter().zip(&groups).all(|(group, &slot)| {
            let Some(field) = fields.get(slot) else {
                return false;
            };
            group.static_type().and_then(field_type) == Some(field.sql_type)
                && matches!(
                    field.sql_type.kind,
                    SqlKind::Signed { .. }
                        | SqlKind::Unsigned { .. }
                        | SqlKind::Binary(_)
                        | SqlKind::Decimal { .. }
                        | SqlKind::DateTime { .. }
                )
        }) {
            return decline("stream_agg.group_key_type");
        }
        product::BoundAggregate::Ordered(
            OrderedAgg::bind(
                carrier(&schema, &carried),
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
    let mut declared = Vec::with_capacity(output.columns.len());
    let mut check_declared = false;
    for (result, col) in bound.output_types().or_decline("aggregate.output_type")?.iter().zip(&output.columns) {
        let ty = col.ret_type.as_ref().or_decline("aggregate.output_type")?;
        if result.sql_type != result_type(ty).or_decline("aggregate.output_type")? {
            return decline("aggregate.output_type");
        }
        let nullable = nullable(ty);
        if result.nullable && !nullable {
            if relaxed.is_empty() {
                return decline("aggregate.output_nullability");
            }
            check_declared = true;
        }
        declared.push(nullable);
    }
    let output_schema = product::declared_output(&bound);
    let declared_output = Arc::new(arrow_schema::Schema::new_with_metadata(
        output_schema
            .fields()
            .iter()
            .zip(declared)
            .map(|(field, nullable)| {
                let nullable = field.is_nullable() && nullable;
                Arc::new(field.as_ref().clone().with_nullable(nullable))
            })
            .collect::<Vec<_>>(),
        output_schema.metadata().clone(),
    ));
    let binding = TypedAggregate {
        decimal_output_scales: columns::decimal_output_scales(descriptors),
        declared_output,
        bound,
        carrier: (!carried.is_empty()).then(|| carrier(&schema, &carried)),
        schema,
        native: child.ret_field_types().into(),
    };
    Some(Ok((binding, check_declared)))
}

/// `schema` with the `nullable` slots' fields nullable.
fn carrier(schema: &SchemaRef, nullable: &[usize]) -> SchemaRef {
    if nullable.is_empty() {
        return schema.clone();
    }
    let fields = schema.fields().iter().enumerate().map(|(slot, field)| {
        if nullable.contains(&slot) {
            Arc::new(field.as_ref().clone().with_nullable(true))
        } else {
            field.clone()
        }
    });
    Arc::new(arrow_schema::Schema::new_with_metadata(
        fields.collect::<Vec<_>>(),
        schema.metadata().clone(),
    ))
}

#[test]
fn scalar_first_row_checks_the_declared_result_before_relaxing_input() {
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
            &empty,
            None,
            false,
            AggregateSettings::for_groups(&crate::StmtContext::for_query(), &[]).unwrap(),
            HashAggShape::resident(NonZeroUsize::MIN),
        )
        .unwrap()
    };

    // FIRST_ROW alone skips empty input. Only the physical carrier makes
    // its output nullable, so this route can enforce NOT NULL at receipt.
    let output = Schema::new(vec![Column::new(2, first.ret_type().clone())]);
    assert!(!nullable(first.ret_type()));
    assert!(bind(std::slice::from_ref(&first), &output).is_some());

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
    assert!(binding.bound.output_types().unwrap()[0].nullable);

    // With an incompatible output declaration the same plan must stay
    // native. EmitDefault itself makes FIRST_ROW nullable.
    output.columns[0]
        .ret_type
        .as_mut()
        .unwrap()
        .add_flags(FieldTypeFlags::NOT_NULL);
    assert!(
        bind(&calls, &output).is_none(),
        "EmitDefault must preserve the native fallback"
    );
}

#[test]
fn decimal_sum_and_avg_distinct_still_decline() {
    use tidb_exprctx::NoColumns;
    use tidb_expression_aggregation::names;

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
            resolve_column(&desc, &[], &mut calls, None, 4).is_some(),
            "{name}"
        );
        desc.has_distinct = true;
        assert!(resolve_column(&desc, &[], &mut calls, None, 4).is_none());
        assert_eq!(calls.len(), 1);
    }
}

/// A `memory` page allocator for an input page test.
#[cfg(test)]
fn test_page_memory() -> (crate::StatementMemory, tiforth_memory::HostMemory) {
    let statement = crate::StatementMemory::new(1 << 20, tidb_vardef::OomAction::Log, 1);
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    (statement, memory)
}

/// I1: `GROUP_CONCAT(s ORDER BY s)` over a bounded ordered read of `s`,
/// declared NOT NULL, that stores a NULL. The aggregate reads `s` as
/// nullable under the bound carrier, so a page with the NULL enters
/// TiForth, and GROUP_CONCAT skips it as Go does. Its result is nullable,
/// so no row the host receives can violate a declaration.
///
/// Before the fix this path bound `carrier: None`: the page converted under
/// the declared schema, and `Input::page` failed it with an input
/// `NullabilityViolation` (#refine:#216 I1).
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
    descriptor.order_by_items.push(ByItems::new(argument, false));
    let output = Schema::new(vec![Column::new(2, descriptor.ret_type().clone())]);
    let proof = GroupConcatProof {
        max_rows: 8,
        input: GroupConcatInput::OrderedColumn {
            mode: GlobalGroupConcatMode::OrderBy(SortDirection::Ascending),
            id: column.id,
            max_bytes: 40,
        },
        max_len: 1024,
    };
    let binding = bind_resolved(
        std::slice::from_ref(&descriptor),
        &[],
        &output,
        &child,
        Some(&proof),
        false,
        AggregateSettings::for_groups(&crate::StmtContext::for_query(), &[]).unwrap(),
        HashAggShape::resident(NonZeroUsize::MIN),
    )
    .unwrap()
    .expect("ordered GROUP_CONCAT binds");
    assert_eq!(binding.bound.name(), "GlobalGroupConcat");
    assert!(!binding.schema.field(0).is_nullable());
    let carrier = binding
        .carrier
        .clone()
        .expect("the argument takes its NULLs from the page");
    assert!(carrier.field(0).is_nullable());
    assert!(binding.declared_output.field(0).is_nullable());

    let (_statement, memory) = test_page_memory();
    let input = super::input::Input::typed(
        memory,
        binding.schema.clone(),
        binding.native.clone(),
        binding.carrier.clone(),
    );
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
    assert_eq!(page.schema_ref(), &carrier);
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
/// Before the fix every NOT NULL key that the result outputs kept the
/// declared layout: no carrier was bound, and `Input::page` failed the page
/// with an input `NullabilityViolation` before the aggregate saw it.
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
    let count = AggFuncDesc::new(&NoColumns, names::COUNT, vec![Expression::Column(v)], false)
        .unwrap();
    assert!(!nullable(first.ret_type()));
    let output = Schema::new(vec![
        Column::new(3, first.ret_type().clone()),
        Column::new(4, count.ret_type().clone()),
    ]);
    let binding = bind_resolved(
        &[first.clone(), count.clone()],
        &groups,
        &output,
        &child,
        None,
        false,
        AggregateSettings::for_groups(&crate::StmtContext::for_query(), &groups).unwrap(),
        HashAggShape::resident(NonZeroUsize::MIN),
    )
    .unwrap()
    .expect("HashAgg binds");
    assert_eq!(binding.bound.name(), "HashAgg");
    let carrier = binding
        .carrier
        .clone()
        .expect("the output key takes its NULLs from the page");
    assert!(carrier.field(0).is_nullable());
    // The host receives `k` under its NOT NULL declaration.
    assert!(!binding.declared_output.field(0).is_nullable());

    let (_statement, memory) = test_page_memory();
    let input = super::input::Input::typed(
        memory,
        binding.schema.clone(),
        binding.native.clone(),
        binding.carrier.clone(),
    );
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
    assert_eq!(page.schema_ref(), &carrier);
    assert!(page.column(0).is_null(1));

    // The groups (1, 2) and (NULL, 1) as the aggregate emits them.
    let groups_page = RecordBatch::try_new(
        binding.bound.output_schema().clone(),
        vec![
            Arc::new(Int64Array::from(vec![Some(1), None])) as arrow_array::ArrayRef,
            Arc::new(Int64Array::from(vec![2, 1])) as arrow_array::ArrayRef,
        ],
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
