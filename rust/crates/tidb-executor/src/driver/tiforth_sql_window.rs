//! A serial, ordered Window over the native SQL reader. SQL planning, ordering
//! and field metadata remain with the host; the existing Push driver owns the
//! native reader and both BP terminals.

use super::*;
use broken_pipeline::traits::arrow::Batch;
use broken_pipeline::{BpResult, OpOutput, PipeOperator, TaskContext, ThreadId};
use std::cmp::Ordering;
use tiforth_functions::window::{
    frame::{
        FrameBound as EdgeBound, FrameEdge, FrameMode, OrderDirection, RangeBoundKind, WindowFrame,
    },
    RangeBoundOverflow, RangeOffset, RangeOffsetOp, RangeOffsetValue, RowsBound,
};
use tiforth_operator::{
    partition_keys::PartitionKey,
    window::{
        BoundRangeCompare, FramedAggregate, FramedAggregateBinding, FramedAggregatePipe,
        JsonArrayValue, NativeRangeCompare, RangeCompareKind, RangeOrderKey, RangeRow,
        RankingBinding, RankingFunction, UnsupportedJsonArrayValue,
    },
};
use tiforth_types::{binary_json::JsonEncoding, SqlKind, SqlType, TiDbEnumSet};

enum Function {
    RowNumber(RankingBinding),
    JsonArrayAgg(FramedAggregateBinding),
}

pub(in crate::driver::physical_builder) struct WindowBinding {
    pub(super) input: SchemaRef,
    pub(super) output: SchemaRef,
    function: Function,
    /// The rows of each page the window reads: its reader's chunks
    /// (`max_chunk_size`), or the Sort's pages made of them. ROW_NUMBER's
    /// output pages hold at most as many.
    pub(super) page_rows: NonZeroUsize,
    /// A native RANGE comparison's text of each offset edge's ORDER BY
    /// column and constant, for its overflow diagnostic.
    range_texts: Option<Arc<OffsetTexts>>,
}

pub(in crate::driver::physical_builder) fn supports_source(
    plan: &PhysicalPlan,
    window: &tidb_executor_windows::WindowPlan,
) -> bool {
    let unkeyed = window.partition_by.is_empty()
        && window.order_by.is_empty()
        && matches!(window.window_func_descs.as_slice(), [function] if function.base.name == "json_arrayagg");
    matches!(plan, PhysicalPlan::TableReader(reader)
        if reader.store_type == tidb_kv::store_type::StoreType::TiKv
            && matches!(reader.table_plan.as_deref(),
                Some(PhysicalPlan::TableScan(scan)) if scan.keep_order || unkeyed))
}

impl WindowBinding {
    pub(in crate::driver::physical_builder) fn bind(
        plan: &tidb_executor_windows::WindowPlan,
        child: &dyn Executor,
        meta: &ExecutorMeta,
        ctx: &crate::StmtContext,
    ) -> Option<Self> {
        let page_rows = NonZeroUsize::new(child.max_chunk_size())?;
        Self::bind_input(plan, child.schema(), child.ret_field_types(), meta, ctx, page_rows)
    }

    pub(super) fn bind_input(
        plan: &tidb_executor_windows::WindowPlan,
        schema: &Schema,
        native_fields: &[FieldType],
        meta: &ExecutorMeta,
        ctx: &crate::StmtContext,
        page_rows: NonZeroUsize,
    ) -> Option<Self> {
        let [descriptor] = plan.window_func_descs.as_slice() else {
            return None;
        };
        let json = descriptor.base.name == "json_arrayagg";
        let fields = input_fields_from(
            schema,
            native_fields,
            if json {
                tiforth_window_values::bind_type
            } else {
                field_type
            },
        )?;
        let input = input_schema(&fields);
        let input = Arc::new(if json {
            ArrowSchema::new_with_metadata(
                input
                    .fields()
                    .iter()
                    .zip(native_fields)
                    .map(|(field, native)| {
                        if matches!(native.code(), FieldTypeCode::Enum | FieldTypeCode::Set) {
                            Arc::new(TiDbEnumSet::arrow_field(field.name(), field.is_nullable()))
                        } else {
                            field.clone()
                        }
                    })
                    .collect::<Vec<_>>(),
                input.metadata().clone(),
            )
        } else {
            input
        });
        let partition_keys = plan
            .partition_by
            .iter()
            .map(|expr| match expr {
                Expression::Column(column) => {
                    let slot = usize::try_from(column.index).ok()?;
                    if native_fields.get(slot)?.code() == FieldTypeCode::VectorFloat32 {
                        return None;
                    }
                    Some(PartitionKey {
                        slot,
                        sql_type: fields.get(slot)?.sql_type,
                    })
                }
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let output = meta.ret_field_types();
        let fields_match =
            output.len() == fields.len() + 1 && output[..fields.len()] == *native_fields;
        if !fields_match {
            return None;
        }
        let result = output.last()?;
        let result_name = meta.schema().columns.last()?.orig_name.clone();
        let mut range_texts = None;
        let (function, output) = match (&*descriptor.base.name, descriptor.base.args.as_slice()) {
            ("row_number", []) if signed_bigint(result) => {
                if plan.order_by.is_empty()
                    || plan.order_by.iter().any(|(_, desc)| *desc)
                    || partition_keys.len() > 1
                    || fields.iter().any(|field| !former_int64(field.sql_type))
                {
                    return None;
                }
                // ROW_NUMBER compares no ORDER BY peers; TiForth checks the
                // keys as it checks the partition keys.
                let order_keys = plan
                    .order_by
                    .iter()
                    .map(|(column, _)| {
                        let slot = usize::try_from(column.index).ok()?;
                        Some(PartitionKey {
                            slot,
                            sql_type: fields.get(slot)?.sql_type,
                        })
                    })
                    .collect::<Option<Vec<_>>>()?;
                let binding = RankingBinding {
                    partition_keys,
                    order_keys,
                    function: RankingFunction::RowNumber,
                    result_name,
                };
                let output: SchemaRef = binding.output_schema(input.as_ref()).ok()?.clone();
                (Function::RowNumber(binding), output)
            }
            ("json_arrayagg", [Expression::Column(column)])
                if result.code() == FieldTypeCode::Json =>
            {
                let value = usize::try_from(column.index).ok()?;
                let ty = native_fields.get(value)?;
                if !nullable(result) {
                    return None;
                }
                let sql_type = fields.get(value)?.sql_type;
                let value_type = if matches!(
                    ty.code(),
                    FieldTypeCode::Enum | FieldTypeCode::Set | FieldTypeCode::VectorFloat32
                ) {
                    JsonArrayValue::RejectNonNull {
                        sql_type,
                        describe: if ty.code() == FieldTypeCode::VectorFloat32 {
                            tiforth_window_values::describe_vector
                        } else {
                            tiforth_window_values::describe_enum_or_set
                        },
                    }
                } else if matches!(sql_type.kind, SqlKind::Duration { .. }) {
                    // BinaryJSON keeps the declared TIME precision, including an
                    // unspecified -1, which the shared wire field rules accepted.
                    JsonArrayValue::Duration {
                        sql_type,
                        fsp: tidb_expr::tiforth_binding::wire_field(ty).decimal,
                    }
                } else if ty.code() == FieldTypeCode::Bit
                    || (matches!(sql_type.kind, SqlKind::Binary(_))
                        && ty.charset_name() == "binary")
                {
                    // The shared wire field rules have accepted this width.
                    let width = tidb_expr::tiforth_binding::field_metadata(
                        ty,
                        tiforth_types::mysql::FieldPurpose::InputColumn,
                    )?
                    .length;
                    JsonArrayValue::Opaque {
                        sql_type,
                        mysql_type: ty.code().mysql_type(),
                        fixed_width: (ty.code() == FieldTypeCode::String)
                            .then(|| width.and_then(|width| usize::try_from(width).ok()))
                            .flatten(),
                    }
                } else {
                    JsonArrayValue::Sql(sql_type)
                };
                let (frame, compares) =
                    json_frame(plan, native_fields, &fields, &input, meta, ctx)?;
                let mut binding = FramedAggregateBinding {
                    partition_keys,
                    frame,
                    mode: if ctx.enable_pipelined_window_exec() {
                        FrameMode::Pipelined
                    } else {
                        FrameMode::Ordinary
                    },
                    compare: None,
                    aggregate: FramedAggregate::JsonArrayAgg {
                        value,
                        value_type,
                        result_type: SqlType::new(SqlKind::Json(JsonEncoding::TiDbBinaryV1))
                            .ok()?,
                    },
                    result_name,
                };
                if let Some(compares) = compares {
                    // TiForth compares the frame itself when every bounded
                    // edge is CURRENT ROW or a column plus or minus a
                    // constant it computes as Go does; otherwise, or when
                    // it declines the binding, the host's comparison.
                    let native = compares.native.and_then(|([start, end], texts)| {
                        let native = FramedAggregateBinding {
                            compare: Some(RangeCompareKind::Native(NativeRangeCompare {
                                order_keys: compares.order_keys.clone(),
                                start,
                                end,
                            })),
                            ..binding.clone()
                        };
                        native
                            .output_schema(input.as_ref())
                            .is_ok()
                            .then_some((native, texts))
                    });
                    sql_proof_trace!(
                        "window range compare {}",
                        if native.is_some() { "native" } else { "host" }
                    );
                    match native {
                        Some((native, texts)) => {
                            binding = native;
                            range_texts =
                                texts.iter().any(Option::is_some).then(|| Arc::new(texts));
                        }
                        None => {
                            binding.compare = Some(RangeCompareKind::Host(BoundRangeCompare {
                                order_keys: compares.order_keys,
                                compare: compares.host,
                            }));
                        }
                    }
                }
                let output: SchemaRef = binding.output_schema(input.as_ref()).ok()?.clone();
                (Function::JsonArrayAgg(binding), output)
            }
            _ => return None,
        };
        Some(Self {
            input,
            output,
            function,
            page_rows,
            range_texts,
        })
    }

    pub(super) fn name(&self) -> &'static str {
        match self.function {
            Function::RowNumber(_) => "ROW_NUMBER",
            Function::JsonArrayAgg(_) => "JSON_ARRAYAGG",
        }
    }

    /// The Window pipe the run drives, with the window probes attached.
    pub(super) fn run_pipe(
        &self,
        memory: &HostMemory,
        statement: &crate::StatementMemory,
        probe: Option<&Arc<crate::tiforth_window_tcp_probe::Probe>>,
        tasks: NonZeroUsize,
    ) -> Result<SharedPipeOp<ArrowTypes>, ExecError> {
        let pip = self.pipe(memory, statement, tasks)?;
        let pip = crate::tiforth_window_probe::wrap(pip, statement);
        Ok(crate::tiforth_window_tcp_probe::wrap(pip, probe))
    }

    pub(super) fn json_binding(&self) -> Option<&FramedAggregateBinding> {
        match &self.function {
            Function::JsonArrayAgg(binding) => Some(binding),
            Function::RowNumber(_) => None,
        }
    }

    pub(super) fn pipe(
        &self,
        memory: &HostMemory,
        statement: &crate::StatementMemory,
        dop: NonZeroUsize,
    ) -> Result<SharedPipeOp<ArrowTypes>, ExecError> {
        let pip: SharedPipeOp<ArrowTypes> = match &self.function {
            // Output pages of at most the rows of the pages the window reads,
            // so each input page is one output page, as the route's reader
            // and the Sort page them.
            Function::RowNumber(binding) => Arc::new(
                FramedAggregatePipe::bind_ranking(
                    self.input.clone(),
                    binding.clone(),
                    self.page_rows,
                    NonZeroUsize::MIN,
                    &[0],
                    memory.clone(),
                )
                .map_err(|e| diagnostic(statement, e))?,
            ),
            Function::JsonArrayAgg(binding) => {
                let pipe: SharedPipeOp<ArrowTypes> = Arc::new(
                    FramedAggregatePipe::bind(
                        self.input.clone(),
                        binding.clone(),
                        // JSON_ARRAYAGG's own chunks: at most 64 rows, and
                        // within an input page.
                        NonZeroUsize::MAX,
                        dop,
                        // The input id of the window stage's one channel: a
                        // slot per task. One id per task would bind dop²
                        // slots, of which only dop are used.
                        &[0],
                        memory.clone(),
                    )
                    .map_err(|e| diagnostic(statement, e))?,
                );
                match &self.range_texts {
                    Some(texts) => Arc::new(OffsetTextsPipe {
                        pipe,
                        texts: texts.clone(),
                    }),
                    None => pipe,
                }
            }
        };
        Ok(pip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tidb_datatype::FieldTypeFlags;
    use tidb_expression_aggregation::WindowFuncDesc;
    use tidb_goruntime::GoString;

    fn members(code: FieldTypeCode, enum_set_as_int: bool) -> FieldType {
        let mut ty = FieldType::new(code);
        ty.set_charset_name("utf8mb4");
        ty.set_collation_name("utf8mb4_bin");
        ty.set_elems(vec![GoString::from("a"), GoString::from("b")]);
        // ENUM('a','b') and SET('a','b') display widths.
        ty.set_flen(if code == FieldTypeCode::Enum { 1 } else { 3 });
        if enum_set_as_int {
            ty.add_flags(FieldTypeFlags::ENUM_SET_AS_INT);
        }
        ty
    }

    // JSON_ARRAYAGG(v) OVER () over one stored column.
    fn bind_json_arrayagg(ty: FieldType) -> Option<WindowBinding> {
        let ctx = crate::StmtContext::for_query();
        let mut value = Column::new(1, ty.clone());
        value.index = 0;
        value.orig_name = "v".into();
        let descriptor = WindowFuncDesc::new(
            &ctx,
            "json_arrayagg",
            vec![Expression::Column(value.clone())],
            false,
        )
        .expect("JSON_ARRAYAGG type inference")
        .expect("JSON_ARRAYAGG descriptor");
        let mut result = Column::new(2, descriptor.base.ret_type.clone());
        result.index = 1;
        result.orig_name = "answer".into();
        let plan = tidb_executor_windows::WindowPlan {
            partition_by: vec![],
            order_by: vec![],
            window_func_descs: vec![descriptor],
            frame: None,
        };
        let input = Schema::new(vec![value.clone()]);
        let meta = ExecutorMeta::new(Schema::new(vec![value, result]), 2, 32, 32);
        let page_rows = NonZeroUsize::new(meta.max_chunk_size()).unwrap();
        WindowBinding::bind_input(&plan, &input, &[ty], &meta, &ctx, page_rows)
    }

    // The shared field mapping does not carry the ENUM/SET integer view
    // (EnumSetAsIntFlag), so such a column keeps Go's native window.
    #[test]
    fn json_arrayagg_declines_enum_set_as_int() {
        for code in [FieldTypeCode::Enum, FieldTypeCode::Set] {
            let binding = bind_json_arrayagg(members(code, false))
                .unwrap_or_else(|| panic!("{code:?} without ENUM_SET_AS_INT binds"));
            assert!(binding.json_binding().is_some(), "{code:?}");
            assert!(
                bind_json_arrayagg(members(code, true)).is_none(),
                "{code:?} with ENUM_SET_AS_INT stays native"
            );
        }
    }
}

fn signed_bigint(ty: &FieldType) -> bool {
    ty.code() == FieldTypeCode::LongLong && !ty.is_unsigned()
}

#[derive(Debug)]
pub(super) struct NativeWindowError(pub(super) ExecError);

impl std::fmt::Display for NativeWindowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl std::error::Error for NativeWindowError {}

/// The text Go renders for each offset edge's two arithmetic operands,
/// start then end: its ORDER BY column and its constant.
type OffsetTexts = [Option<(String, String)>; 2];

/// A RANGE frame's comparisons: the host's, and TiForth's native one with
/// its offset texts when Go's bound expressions admit it.
struct RangeCompares {
    order_keys: Vec<RangeOrderKey>,
    host: Arc<tiforth_operator::window::RangeCompare>,
    /// The start and end offsets of TiForth's native comparison.
    native: Option<([Option<RangeOffset>; 2], OffsetTexts)>,
}

/// TiForth's native form of one bounded RANGE edge, as Go's FrameBound
/// builds it (`buildWindowFunctionFrameBound`, `UpdateCompareCols`): CURRENT
/// ROW compares the plain ORDER BY columns; an offset edge computes Go's
/// `plus` or `minus` of the single ORDER BY column and a constant, with the
/// column compared uncast. The operation comes from that function, the
/// constant from its argument, typed as the function evaluates it:
/// a nonnegative signed constant for a signed integer key, an unsigned one
/// for an unsigned key (whose minus stays with the host under
/// NO_UNSIGNED_SUBTRACTION, where Go computes it as signed), a DOUBLE for a
/// FLOAT or DOUBLE key and a DECIMAL for a DECIMAL key. None leaves the frame
/// with the host's comparison.
fn native_edge(
    edge: &tidb_planner_core_operator_logicalop::window::FrameBound,
    keys: &[FieldType],
    ctx: &crate::StmtContext,
) -> Option<Option<(RangeOffset, (String, String))>> {
    use tidb_planner_core_operator_logicalop::window::BoundType;
    if edge.unbounded {
        return Some(None);
    }
    let column = |expr: &Expression| matches!(expr, Expression::Column(_));
    if !edge.compare_cols.iter().all(column) {
        return None;
    }
    if edge.bound_type == BoundType::CurrentRow {
        return edge.calc_funcs.iter().all(column).then_some(None);
    }
    let ([Expression::ScalarFunction(call)], [key]) = (edge.calc_funcs.as_slice(), keys) else {
        return None;
    };
    let op = match call.func_name.lowercase() {
        "plus" => RangeOffsetOp::Add,
        "minus" => RangeOffsetOp::Sub,
        _ => return None,
    };
    let [Expression::Column(_), Expression::Constant(constant)] = call.args.as_slice() else {
        return None;
    };
    if constant.deferred_expr.is_some() || constant.param_marker.is_some() {
        return None;
    }
    let result = call.ret_type.as_ref()?;
    let integer = matches!(
        key.code(),
        FieldTypeCode::Tiny
            | FieldTypeCode::Short
            | FieldTypeCode::Int24
            | FieldTypeCode::Long
            | FieldTypeCode::LongLong
    );
    use tidb_datatype::{Datum, EvalType};
    let value = match (key.code(), result.eval_type(), &constant.value) {
        (_, EvalType::Int, value) if integer && !key.is_unsigned() && !result.is_unsigned() => {
            match value {
                Datum::Int(value) if *value >= 0 => RangeOffsetValue::Signed(*value),
                _ => return None,
            }
        }
        (_, EvalType::Int, value)
            if integer
                && key.is_unsigned()
                && result.is_unsigned()
                && (op == RangeOffsetOp::Add
                    || !ctx.session_sql_mode().has_no_unsigned_subtraction_mode()) =>
        {
            RangeOffsetValue::Unsigned(match value {
                Datum::Int(value) => u64::try_from(*value).ok()?,
                Datum::UInt(value) => *value,
                _ => return None,
            })
        }
        (FieldTypeCode::Float | FieldTypeCode::Double, EvalType::Real, value) => {
            RangeOffsetValue::Double(match value {
                Datum::Real(value) | Datum::Float32(value) => *value,
                Datum::Int(value) => *value as f64,
                Datum::UInt(value) => *value as f64,
                Datum::Decimal(value) => value.to_string().parse().ok()?,
                _ => return None,
            })
        }
        (FieldTypeCode::NewDecimal, EvalType::Decimal, value) => {
            let text = match value {
                Datum::Decimal(value) => value.to_string(),
                Datum::Int(value) => value.to_string(),
                Datum::UInt(value) => value.to_string(),
                _ => return None,
            };
            let (integer, fraction) = text.split_once('.').unwrap_or((&text, ""));
            RangeOffsetValue::Decimal {
                value: arrow_buffer::i256::from_string(&format!("{integer}{fraction}"))?,
                scale: u8::try_from(fraction.len()).ok()?,
            }
        }
        _ => return None,
    };
    // Go's `(%s + %s)` operands of the 1690 overflow (`StringWithCtx`).
    let text = |expr: &Expression| {
        tidb_expr::explain::physical_expression_text_with_columns(
            ctx,
            expr,
            &[],
            tidb_expr::explain::ExpressionTextStyle::StringWithCtx,
        )
    };
    let texts = (text(&call.args[0])?, text(&call.args[1])?);
    Some(Some((RangeOffset { op, value }, texts)))
}

/// The bound JSON_ARRAYAGG pipe with Go's text for a native RANGE offset
/// overflow: TiForth reports which edge's bound overflowed, and this
/// attaches that edge's operand text for [`diagnostic_error`].
struct OffsetTextsPipe {
    pipe: SharedPipeOp<ArrowTypes>,
    texts: Arc<OffsetTexts>,
}

/// A native RANGE bound overflow with its edge's operand text.
#[derive(Debug)]
struct RangeOverflowText {
    overflow: RangeBoundOverflow,
    key: String,
    offset: String,
}

impl std::fmt::Display for RangeOverflowText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.overflow.sql_message(&self.key, &self.offset))
    }
}

impl std::error::Error for RangeOverflowText {}

impl OffsetTextsPipe {
    fn text(&self, error: ArrowError) -> ArrowError {
        let ArrowError::ExternalError(error) = error else {
            return error;
        };
        match error.downcast::<RangeBoundOverflow>() {
            Ok(overflow) => match &self.texts[usize::from(overflow.edge == FrameEdge::End)] {
                Some((key, offset)) => ArrowError::ExternalError(Box::new(RangeOverflowText {
                    overflow: *overflow,
                    key: key.clone(),
                    offset: offset.clone(),
                })),
                None => ArrowError::ExternalError(overflow),
            },
            Err(error) => ArrowError::ExternalError(error),
        }
    }
}

impl PipeOperator<ArrowTypes> for OffsetTextsPipe {
    fn name(&self) -> &str {
        self.pipe.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<ArrowTypes>,
        task: ThreadId,
        input: Option<Batch>,
    ) -> BpResult<OpOutput<Batch>, ArrowTypes> {
        self.pipe
            .pipe(ctx, task, input)
            .map_err(|error| self.text(error))
    }

    fn has_drain(&self) -> bool {
        self.pipe.has_drain()
    }

    fn drain(
        &self,
        ctx: &TaskContext<ArrowTypes>,
        task: ThreadId,
    ) -> BpResult<OpOutput<Batch>, ArrowTypes> {
        self.pipe.drain(ctx, task).map_err(|error| self.text(error))
    }
}

fn json_frame(
    plan: &tidb_executor_windows::WindowPlan,
    native_fields: &[FieldType],
    bound_fields: &[tiforth_types::LogicalField<'_>],
    input: &ArrowSchema,
    meta: &ExecutorMeta,
    ctx: &crate::StmtContext,
) -> Option<(WindowFrame, Option<RangeCompares>)> {
    use tidb_planner_core_operator_logicalop::window::{BoundType, FrameBound, FrameType};
    let Some(frame) = &plan.frame else {
        return Some((WindowFrame::WholePartition, None));
    };
    let bound = |edge: Option<&FrameBound>| {
        edge.filter(|edge| !edge.unbounded)
            .map_or(EdgeBound::Unbounded, |edge| {
                EdgeBound::Bounded(match edge.bound_type {
                    BoundType::Preceding => RowsBound::Preceding(edge.num),
                    BoundType::CurrentRow => RowsBound::CurrentRow,
                    BoundType::Following => RowsBound::Following(edge.num),
                })
            })
    };
    if frame.frame_type == FrameType::Rows {
        return Some((
            WindowFrame::Rows {
                start: bound(frame.start.as_ref()),
                end: bound(frame.end.as_ref()),
            },
            None,
        ));
    }
    let range = |edge: Option<&FrameBound>| {
        edge.filter(|edge| !edge.unbounded)
            .map_or(EdgeBound::Unbounded, |edge| {
                EdgeBound::Bounded(match edge.bound_type {
                    BoundType::Preceding => RangeBoundKind::Preceding,
                    BoundType::CurrentRow => RangeBoundKind::CurrentRow,
                    BoundType::Following => RangeBoundKind::Following,
                })
            })
    };
    let geometry = WindowFrame::Range {
        start: range(frame.start.as_ref()),
        end: range(frame.end.as_ref()),
        direction: if plan.order_by.first().is_some_and(|(_, desc)| *desc) {
            OrderDirection::Descending
        } else {
            OrderDirection::Ascending
        },
    };
    if plan.order_by.is_empty() {
        return Some((WindowFrame::WholePartition, None));
    }

    // Only the resolved ORDER BY columns are needed by the two bound
    // expressions. Keep result payloads outside the native comparison scratch.
    let mut cols = plan
        .order_by
        .iter()
        .map(|(col, _)| col.clone())
        .collect::<Vec<_>>();
    let slots = cols
        .iter()
        .map(|col| usize::try_from(col.index).ok())
        .collect::<Option<Vec<_>>>()?;
    let fields = slots
        .iter()
        .map(|&slot| native_fields.get(slot).cloned())
        .collect::<Option<Vec<_>>>()?;
    // TiForth extracts these operands once per page in ORDER BY order;
    // the Datum comparison orders NULLs itself. An ENUM or SET slot carries
    // the native cell, so it declares its native type rather than the
    // BINARY value declaration.
    let order_keys = slots
        .iter()
        .map(|&slot| {
            let native = native_fields.get(slot)?;
            Some(RangeOrderKey {
                slot,
                sql_type: if matches!(native.code(), FieldTypeCode::Enum | FieldTypeCode::Set) {
                    field_type(native)?
                } else {
                    bound_fields.get(slot)?.sql_type
                },
                nullable: true,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let schema = Arc::new(input.project(&slots).ok()?);
    for (index, col) in cols.iter_mut().enumerate() {
        col.index = index.try_into().ok()?;
    }
    fn remap(expr: &mut Expression, slots: &[usize]) -> Option<()> {
        match expr {
            Expression::Column(col) => {
                let old = usize::try_from(col.index).ok()?;
                col.index = slots
                    .iter()
                    .position(|slot| *slot == old)?
                    .try_into()
                    .ok()?;
            }
            Expression::ScalarFunction(call) => {
                for arg in &mut call.args {
                    remap(arg, slots)?;
                }
            }
            Expression::Constant(_) => {}
            _ => return None,
        }
        Some(())
    }
    let prepare = |edge: Option<&FrameBound>| -> Option<_> {
        let mut edge = match edge {
            Some(edge) => edge.clone(),
            None => FrameBound {
                unbounded: true,
                ..FrameBound::default()
            },
        };
        if !edge.unbounded {
            for expr in &mut edge.calc_funcs {
                remap(expr, &slots)?;
            }
            edge.update_compare_cols(ctx, &cols).ok()?;
            if edge.calc_funcs.len() != cols.len() || edge.compare_cols.len() != cols.len() {
                return None;
            }
        }
        Some(edge)
    };
    let start = prepare(frame.start.as_ref())?;
    let end = prepare(frame.end.as_ref())?;
    let native = (|| {
        let [start, end] = [&start, &end].map(|edge| native_edge(edge, &fields, ctx));
        let (start, end) = (start?, end?);
        let offsets = [
            start.as_ref().map(|(offset, _)| *offset),
            end.as_ref().map(|(offset, _)| *offset),
        ];
        Some((
            offsets,
            [start.map(|(_, texts)| texts), end.map(|(_, texts)| texts)],
        ))
    })();
    let ctx = ctx.clone();
    let meta = meta.clone();
    let compare = move |edge: FrameEdge, current: RangeRow<'_>, candidate: RangeRow<'_>| {
        let build = |row: RangeRow<'_>| -> Result<Chunk, ExecError> {
            let operands = row
                .order
                .iter()
                .map(|column| column.as_array().slice(row.row, 1))
                .collect();
            let page = RecordBatch::try_new(schema.clone(), operands)
                .map_err(|error| ExecError::internal(error.to_string()))?;
            let mut chunk = meta.new_chunk_with_capacity(&fields, 1, 1);
            write_page(
                &page,
                0..1,
                &schema,
                &fields,
                &mut chunk,
                &OutputCheck::default(),
            )?;
            Ok(chunk)
        };
        let run = || -> Result<Ordering, ExecError> {
            let current = build(current)?;
            let candidate = build(candidate)?;
            let (left, right, lhs, rhs) = match edge {
                FrameEdge::Start => (
                    &start.compare_cols,
                    &start.calc_funcs,
                    candidate.get_row(0),
                    current.get_row(0),
                ),
                FrameEdge::End => (
                    &end.calc_funcs,
                    &end.compare_cols,
                    current.get_row(0),
                    candidate.get_row(0),
                ),
            };
            for (l, r) in left.iter().zip(right) {
                let a = l.eval(&ctx, lhs)?;
                let b = r.eval(&ctx, rhs)?;
                let order = tidb_expr::compare_datums_with_collation(
                    &a,
                    &b,
                    tidb_expr::collation_derive::collation_of_node(l),
                )?;
                if !order.is_eq() {
                    return Ok(order);
                }
            }
            Ok(Ordering::Equal)
        };
        run().map_err(|error| ArrowError::ExternalError(Box::new(NativeWindowError(error))))
    };
    Some((
        geometry,
        Some(RangeCompares {
            order_keys,
            host: Arc::new(compare),
            native,
        }),
    ))
}

pub(super) fn diagnostic_error(statement: &crate::StatementMemory, error: ArrowError) -> ExecError {
    if let Err(stop) = statement.check() {
        return ExecError::Mysql(stop.to_mysql_error());
    }
    if let ArrowError::ExternalError(error) = error {
        let error = match error.downcast::<NativeWindowError>() {
            Ok(error) => return error.0,
            Err(error) => error,
        };
        if let Some(text) = error.downcast_ref::<RangeOverflowText>() {
            // Go's 1690 / 22003 `types.ErrOverflow` with the operands Go
            // renders: "<kind> value is out of range in '(<key> <op> <offset>)'".
            return ExecError::Mysql(tidb_terror::MysqlError::from_terror(
                &tidb_datatype::types_errors::ERR_OVERFLOW.generate(text.to_string()),
            ));
        }
        if let Some(value) = error.downcast_ref::<UnsupportedJsonArrayValue>() {
            return ExecError::Mysql(tidb_terror::MysqlError::from_terror(
                &tidb_datatype::types_errors::ERR_UNSUPPORTED_SECOND_ARGUMENT_TYPE
                    .gen_with_stack_by_args(&[value.0.clone().into()]),
            ));
        }
        if error.downcast_ref::<tiforth_functions::aggregate::JsonArrayError>()
            == Some(&tiforth_functions::aggregate::JsonArrayError::TooDeep)
        {
            return ExecError::Mysql(tidb_terror::MysqlError::from_terror(
                &tidb_datatype::types_errors::ERR_JSON_DOCUMENT_TOO_DEEP
                    .gen_with_stack_by_args(&[]),
            ));
        }
        return diagnostic(statement, error);
    }
    diagnostic(statement, error)
}

pub(in crate::driver::physical_builder) fn is_json_field(field: &Field) -> bool {
    *field == JsonEncoding::TiDbBinaryV1.arrow_field(field.name(), field.is_nullable())
}

/// Whether `ty` was stored in Int64 before integers took their declared
/// width (#bootstrap:#130). ROW_NUMBER keeps routing exactly those inputs:
/// signed integers of any width, YEAR and ENUM ordinals, and every other
/// declaration TiForth stores in Int64.
fn former_int64(ty: tiforth_types::SqlType) -> bool {
    matches!(
        ty.kind,
        SqlKind::Signed { .. } | SqlKind::Year { .. } | SqlKind::EnumOrdinal(_)
    ) || tiforth_types::physical_type(&ty) == DataType::Int64
}
