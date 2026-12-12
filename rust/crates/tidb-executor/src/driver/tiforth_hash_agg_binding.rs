//! Bind native HashAgg descriptors to the common BP operator.

use super::super::tiforth_sql_projection as columns;
use super::*;
use arrow_schema::SchemaRef;
use tidb_datatype::Datum;
use tidb_expr::tiforth_binding::{field_type, nullable, result_type};
use tidb_proto::tipb::ScalarFuncSig;
use tiforth_functions::{
    aggregate::{
        AggregateCall, BitwiseAggregate, CountMode, DecimalAggregate, DecimalAggregateInput,
        DecimalAggregateOutput, GroupConcat, RealAggregate, RealAggregateInput,
        RealAggregateOutput, VarianceAggregate, VarianceEvaluation,
    },
    cast::CivilTimeZone,
};
use tiforth_operator::{
    hash_agg::{
        GlobalGroupConcat, GlobalGroupConcatMode, HashAgg, HashAggColumn, HashAggOutput,
        HashAggPlan,
    },
    ordered_agg::{OrderedAgg, OrderedAggPlan},
    ordering::SortDirection,
    scalar_agg::{ScalarAgg, ScalarAggEmptyInput, ScalarAggPlan},
};
use tiforth_types::{LogicalSchema, SqlKind, SqlType};

pub(super) struct TypedAggregate {
    pub(super) bound: product::BoundAggregate,
    /// The declared input schema native chunks convert under.
    pub(super) schema: SchemaRef,
    pub(super) native: Arc<[FieldType]>,
    /// The bound Arrow input when the aggregate takes some NOT NULL columns'
    /// NULLs from the page: those fields are nullable. Without it a page
    /// binds under `schema`, and a NULL in a field the bound input declares
    /// NOT NULL fails at input (`Input::page`).
    pub(super) carrier: Option<SchemaRef>,
    /// The result schema the host receives, with the declared nullability
    /// of each output (docs/requirements.md#declared-not-null-at-host-receipt).
    pub(super) declared_output: SchemaRef,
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
    let decimal = agg.agg_funcs.iter().any(|agg| matches!(agg.base.name.as_str(), "sum" | "avg"));
    let double = agg.agg_funcs.iter().any(|agg| VarianceAggregate::from_name(agg.base.name.as_str()).is_some());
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
            || !matches!(column.ret_type.as_ref().and_then(field_type).map(|ty| ty.kind),
                Some(SqlKind::Signed { .. } | SqlKind::Unsigned { .. }))
        {
            return false;
        }
        let target = cast.ret_type.as_ref().and_then(result_type).map(|ty| ty.kind);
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

fn count_mode(mode: AggFunctionMode) -> Option<CountMode> {
    match mode {
        AggFunctionMode::Complete => Some(CountMode::Complete),
        AggFunctionMode::Partial1 => Some(CountMode::Partial1),
        AggFunctionMode::Partial2 => Some(CountMode::Partial2),
        AggFunctionMode::Final => Some(CountMode::Final),
        _ => None,
    }
}

fn count_argument(args: &[Expression]) -> Option<CountArgument> {
    Some(match args {
        [] => CountArgument::Rows,
        [Expression::Constant(value)]
            if value.param_marker.is_none() && value.deferred_expr.is_none() =>
        {
            if value.value.is_null() {
                CountArgument::Null
            } else {
                CountArgument::Rows
            }
        }
        [value] => CountArgument::Column(slot(value)?),
        _ => return None,
    })
}

fn numeric_aggregate(
    name: &str,
    mode: CountMode,
    arguments: &[Expression],
    declaration: SqlType,
    division_increment: u8,
) -> Option<AggregateCall> {
    let average = name == "avg";
    let (sum, count) = match (name, mode, arguments) {
        ("sum", _, [value]) | ("avg", CountMode::Complete, [value]) => (slot(value)?, None),
        ("avg", CountMode::Final, [count, sum]) => (slot(sum)?, Some(slot(count)?)),
        _ => return None,
    };
    match declaration.kind {
        SqlKind::Decimal { .. } => Some(AggregateCall::Decimal(DecimalAggregate {
            input: match count {
                Some(count) => DecimalAggregateInput::Partials { count, sum },
                None => DecimalAggregateInput::Values(sum),
            },
            output: if average {
                DecimalAggregateOutput::Average { division_increment }
            } else {
                DecimalAggregateOutput::Sum
            },
            declaration,
        })),
        SqlKind::Float32 | SqlKind::Float64 => Some(AggregateCall::Real(RealAggregate {
            input: match count {
                Some(count) => RealAggregateInput::Partials { count, sum },
                None => RealAggregateInput::Values(sum),
            },
            output: if average {
                RealAggregateOutput::Average
            } else {
                RealAggregateOutput::Sum
            },
            declaration,
        })),
        _ => None,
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
    let mode = match (descriptor.has_distinct, descriptor.order_by_items.as_slice()) {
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
        || scan.table.as_ref().is_none_or(|table| table.read().is_common_handle)
    {
        return None;
    }
    let column = scan.columns.iter().find(|column| column.read().id == argument.id)?.read();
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
    Some(GroupConcatInput::OrderedColumn { mode, id: column.id, max_bytes })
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
        (only_child(child)?, GroupConcatInput::Projection(project.exprs.iter().map(cast_width).collect()))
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
    let (separator, arguments) = args.split_last()?;
    let Expression::Constant(separator) = separator else {
        return None;
    };
    if separator.param_marker.is_some()
        || separator.deferred_expr.is_some()
        || !matches!(&separator.value, Datum::String(_) | Datum::Bytes(_)) {
        return None;
    }
    let slots = arguments.iter().map(slot).collect::<Option<Vec<_>>>()?;
    let widths = match &proof.input {
        GroupConcatInput::Projection(widths) => slots.iter()
            .map(|&slot| widths.get(slot).copied().flatten())
            .collect::<Option<Vec<_>>>()?,
        GroupConcatInput::OrderedColumn { id, max_bytes, .. } => {
            let [Expression::Column(column)] = arguments else {
                return None;
            };
            if column.id != *id {
                return None;
            }
            vec![*max_bytes]
        }
    };
    Some((GroupConcat {
        arguments: slots,
        separator: separator.value.sql_bytes().ok()?,
        result: result_type(&descriptor.base.ret_type)?,
        max_len: proof.max_len,
        max_group_rows: Some(proof.max_rows),
    }, widths))
}

fn resolve_column(
    descriptor: &AggFuncDesc,
    groups: &[usize],
    calls: &mut Vec<AggregateCall>,
    group_concat_proof: Option<&GroupConcatProof>,
    division_increment: u8,
) -> Option<HashAggColumn> {
    let args = descriptor.base.args.as_slice();
    let mode = count_mode(descriptor.mode)?;
    if descriptor.grouping_id != 0 || !descriptor.order_by_items.is_empty() {
        return None;
    }
    let name = descriptor.base.name.as_str();
    // Pinned Rust TiDB does not split this family into wire subtotals.
    // Task-local partials are combined inside the common HashAgg.
    if let Some(function) = VarianceAggregate::from_name(name) {
        let [value] = args else {
            return None;
        };
        if mode != CountMode::Complete
            || result_type(&descriptor.base.ret_type)?.kind != SqlKind::Float64
        {
            return None;
        }
        let index = calls.len();
        calls.push(AggregateCall::Variance {
            argument: slot(value)?,
            function,
            distinct: descriptor.has_distinct,
            evaluation: VarianceEvaluation::Separate,
        });
        return Some(HashAggColumn::Aggregate(index));
    }
    if descriptor.has_distinct && name != "sum_int" {
        if name != "count" || !matches!(mode, CountMode::Complete | CountMode::Partial1) {
            return None;
        }
        let arguments = args.iter().map(slot).collect::<Option<Vec<_>>>()?;
        if arguments.is_empty() {
            return None;
        }
        let index = calls.len();
        calls.push(AggregateCall::CountDistinct { arguments });
        return Some(HashAggColumn::Aggregate(index));
    }
    let call = match (name, args) {
        ("firstrow", [value]) => {
            let argument = slot(value)?;
            if let Some(index) = groups.iter().position(|&group| group == argument) {
                return Some(HashAggColumn::Group(index));
            }
            AggregateCall::FirstRow { argument }
        }
        ("group_concat", args) if mode == CountMode::Complete => {
            let (call, max_argument_bytes) = group_concat_options(args, descriptor, group_concat_proof?)?;
            AggregateCall::GroupConcatPrepared { call, max_argument_bytes }
        }
        ("count", args) => AggregateCall::Count {
            mode,
            argument: count_argument(args)?,
        },
        ("min", [value]) => AggregateCall::Min {
            argument: slot(value)?,
        },
        ("max", [value]) => AggregateCall::Max {
            argument: slot(value)?,
        },
        ("sum_int", [value]) => AggregateCall::SumInt {
            argument: slot(value)?,
            distinct: descriptor.has_distinct,
        },
        ("bit_and" | "bit_or" | "bit_xor", [value]) => AggregateCall::Bitwise {
            function: match name {
                "bit_and" => BitwiseAggregate::And,
                "bit_or" => BitwiseAggregate::Or,
                _ => BitwiseAggregate::Xor,
            },
            argument: slot(value)?,
        },
        ("sum" | "avg", args) => {
            numeric_aggregate(
                name,
                mode,
                args,
                result_type(&descriptor.base.ret_type)?,
                division_increment,
            )?
        }
        _ => return None,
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
    division_increment: u8,
    tasks: NonZeroUsize,
) -> Result<Option<TypedAggregate>, DriverError> {
    let Some(descriptors) = resolved_descriptors(&agg.agg_funcs, child.schema())? else {
        return Ok(None);
    };
    let group_items = resolve_expressions(&agg.group_by_items, child.schema())?;
    let output = plan_schema(plan)?;
    if output.len() != descriptors.len() {
        return Ok(None);
    }
    Ok(bind_resolved(
        &descriptors, &group_items, &output, child, group_concat, false, division_increment, tasks,
    ))
}

pub(super) fn bind_stream(
    plan: &PhysicalPlan,
    descriptors: &[AggFuncDesc],
    group_items: &[Expression],
    child: &dyn Executor,
    division_increment: u8,
    tasks: NonZeroUsize,
) -> Result<Option<TypedAggregate>, DriverError> {
    let Some(descriptors) = resolved_descriptors(descriptors, child.schema())? else {
        return Ok(None);
    };
    let groups = resolve_expressions(group_items, child.schema())?;
    let output = plan_schema(plan)?;
    if output.len() != descriptors.len()
        || descriptors.iter().any(|call| call.has_distinct && call.mode != AggFunctionMode::Complete)
    {
        return Ok(None);
    }
    Ok(bind_resolved(&descriptors, &groups, &output, child, None, true, division_increment, tasks))
}

fn bind_resolved(
    descriptors: &[AggFuncDesc],
    group_items: &[Expression],
    output: &Schema,
    child: &dyn Executor,
    group_concat: Option<&GroupConcatProof>,
    stream: bool,
    division_increment: u8,
    // The input tasks of a HashAgg or ScalarAgg; GlobalGroupConcat and
    // OrderedAgg run one.
    tasks: NonZeroUsize,
) -> Option<TypedAggregate> {
    let bind = |relax| {
        bind_with_input_nullability(
            descriptors, group_items, output, child, group_concat,
            stream, division_increment, tasks, relax,
        )
    };
    let (binding, check_declared) = bind(true)?;
    if check_declared {
        // FIRST_ROW with EmitDefault, for instance, can return NULL even
        // with a NOT NULL argument. Keep the native fallback if the same
        // plan bound against the declared inputs still disagrees.
        bind(false)?;
    }
    Some(binding)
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
    division_increment: u8,
    tasks: NonZeroUsize,
    relax: bool,
) -> Option<(TypedAggregate, bool)> {
    let groups = group_items.iter().map(slot).collect::<Option<Vec<_>>>()?;
    let mut fields = columns::input_fields_for(child, field_type)?;
    if stream || groups.is_empty() {
        let mut unsigned_counts = Vec::new();
        for descriptor in descriptors.iter().filter(|call| {
            call.mode == AggFunctionMode::Final && call.base.name.eq_ignore_ascii_case("avg")
        }) {
            let [count, _] = descriptor.base.args.as_slice() else { return None; };
            let index = slot(count)?;
            if matches!(fields.get(index)?.sql_type.kind, SqlKind::Unsigned { original_bits: 64, .. }) {
                unsigned_counts.push(index);
            }
        }
        for count in unsigned_counts {
            if groups.contains(&count)
                || descriptors.iter().any(|call| {
                    call.base.args.iter().enumerate().any(|(i, arg)| {
                        slot(arg) == Some(count) && !(i == 0
                            && call.mode == AggFunctionMode::Final
                            && call.base.name.eq_ignore_ascii_case("avg"))
                    })
                })
            {
                // The requested slot also needs its original unsigned type.
                return None;
            }
            // Endpoint AVG declares U64. Retain the native FieldType for the
            // decoder and narrow only the final AVG's Arrow input carrier.
            fields[count].sql_type = SqlType::new(SqlKind::Signed {
                original_bits: 64,
                display_width: None,
            }).ok()?;
        }
    }
    let logical = LogicalSchema::new(&fields, [0; 32]).ok()?;
    let schema = Arc::new(columns::input_schema(&fields));
    if let Some(proof @ GroupConcatProof { input: GroupConcatInput::OrderedColumn { mode, .. }, .. }) = group_concat {
        let [descriptor] = descriptors else {
            return None;
        };
        let [native_column] = output.columns.as_slice() else {
            return None;
        };
        let (call, widths) = group_concat_options(&descriptor.base.args, descriptor, proof)?;
        let [max_argument_bytes] = widths.as_slice() else {
            return None;
        };
        let bound = GlobalGroupConcat::bind(
            schema.clone(), logical, *mode, call, *max_argument_bytes,
            native_column.orig_name.clone(), NonZeroUsize::new(32).unwrap(),
        ).ok()?;
        let result = bound.result_type();
        let ty = native_column.ret_type.as_ref()?;
        if result.sql_type != result_type(ty)?
            || result.nullable && !nullable(ty)
        {
            return None;
        }
        let bound = product::BoundAggregate::GlobalGroupConcat(bound);
        let binding = TypedAggregate {
            declared_output: product::declared_output(&bound),
            bound,
            schema,
            native: child.ret_field_types().into(),
            carrier: None,
        };
        return Some((binding, false));
    }
    // A column declared NOT NULL may store a NULL. The aggregate reads an
    // argument, and OrderedAgg and ScalarAgg also a grouping column, as
    // declared nullable, so the NULL is aggregated as the native operator
    // aggregates it. The host checks the declared result on the rows it
    // receives (`declared_output`;
    // docs/requirements.md#declared-not-null-at-host-receipt). HashAgg keys
    // follow the layout choice below.
    let relaxed: Vec<usize> = (0..fields.len())
        .filter(|slot| {
            relax && !fields[*slot].nullable
                && (stream || groups.is_empty() || !groups.contains(slot))
        })
        .collect();
    let mut nullable_fields = fields.clone();
    for &slot in &relaxed {
        nullable_fields[slot].nullable = true;
    }
    let logical = LogicalSchema::new(&nullable_fields, [0; 32]).ok()?;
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
                    division_increment,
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
                tasks,
                empty_input,
            ).ok()?,
        )
    } else if !stream {
        // A grouping column declared NOT NULL takes its NULLs from the page
        // when the result does not output it: they form one NULL group, whose
        // row the host receives without that key. Pages keep the declared
        // conversion, so a NULL-free page carries no extra bitmap. Binding
        // these keys' NULL flags can widen the key layout (two one-word keys
        // leave Words2), so only such a key binds them; the other keys then
        // share the physical layout and take their NULLs from the page too.
        //
        // When every NOT NULL key is output, the keys keep the declared
        // layout and a NULL key fails at input (`Input::page`). That is the
        // exit check's outcome: the NULL row forms a NULL group, which the
        // result outputs with that key, and the host rejects a NULL in a
        // declared NOT NULL output. HashAgg emits no row before it has
        // consumed all its input, so no row reaches the host first either
        // way; only the error text differs
        // (docs/requirements.md#declared-not-null-at-host-receipt).
        let output_groups: Vec<usize> = outputs
            .iter()
            .filter_map(|output| match output.column {
                HashAggColumn::Group(index) => Some(groups[index]),
                _ => None,
            })
            .collect();
        let physical = groups
            .iter()
            .any(|slot| !schema.field(*slot).is_nullable() && !output_groups.contains(slot));
        if physical {
            carried.extend(groups.iter().filter(|slot| !schema.field(**slot).is_nullable()));
        }
        let input = carrier(&schema, &carried);
        let plan = HashAggPlan { groups, calls, outputs };
        product::BoundAggregate::Single(if physical {
            HashAgg::bind_with_native_source_validity(
                input,
                logical,
                plan,
                CivilTimeZone::UTC,
                tasks,
                page_rows,
            ).ok()?
        } else {
            HashAgg::bind(
                input,
                logical,
                plan,
                CivilTimeZone::UTC,
                tasks,
                page_rows,
            ).ok()?
        })
    } else {
        // The original StreamAgg physical plan supplies contiguous SQL key
        // classes. Use the group expression's native comparison declaration;
        // a child column bound to a different collation stays on the host.
        if !group_items.iter().zip(&groups).all(|(group, &slot)| {
            let Some(field) = fields.get(slot) else { return false; };
            group.static_type().and_then(field_type) == Some(field.sql_type)
                && matches!(field.sql_type.kind,
                    SqlKind::Signed { .. } | SqlKind::Unsigned { .. }
                    | SqlKind::Binary(_) | SqlKind::Decimal { .. } | SqlKind::DateTime { .. })
        }) {
            return None;
        }
        product::BoundAggregate::Ordered(
            OrderedAgg::bind(
                carrier(&schema, &carried),
                logical,
                OrderedAggPlan { groups, calls, outputs },
                CivilTimeZone::UTC,
                page_rows,
            ).ok()?,
        )
    };
    let mut declared = Vec::with_capacity(output.columns.len());
    let mut check_declared = false;
    for (result, col) in bound.output_types()?.iter().zip(&output.columns) {
        let ty = col.ret_type.as_ref()?;
        if result.sql_type != result_type(ty)? {
            return None;
        }
        let nullable = nullable(ty);
        if result.nullable && !nullable {
            if relaxed.is_empty() {
                return None;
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
        declared_output,
        bound,
        carrier: (!carried.is_empty()).then(|| carrier(&schema, &carried)),
        schema,
        native: child.ret_field_types().into(),
    };
    Some((binding, check_declared))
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
            4,
            NonZeroUsize::MIN,
        )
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
