//! A serial, ordered Window over the native SQL reader. SQL planning, ordering
//! and field metadata remain with the host; the existing Push driver owns the
//! native reader and both BP terminals.

use super::*;
use std::cmp::Ordering;
use tiforth_functions::window::RowsBound;
use tiforth_functions::window::frame::{
    FrameBound as EdgeBound, FrameEdge, FrameMode, OrderDirection, RangeBoundKind, WindowFrame,
};
use tiforth_operator::window::{
    BoundRangeCompare, JsonArrayAggBinding, JsonArrayAggPipe, JsonArrayValue, JsonRangeRow,
    PartitionKey, RangeOrderKey, RowNumberBinding, RowNumberPipe, UnsupportedJsonArrayValue,
};
use tiforth_types::{JsonEncoding, SqlKind, SqlType, TiDbEnumSet};

enum Function {
    RowNumber {
        partition_keys: Vec<PartitionKey>,
        result_name: String,
    },
    JsonArrayAgg(JsonArrayAggBinding),
}

pub(in crate::driver::physical_builder) struct WindowBinding {
    pub(super) input: SchemaRef,
    pub(super) output: ArrowSchema,
    function: Function,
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
        Self::bind_input(plan, child.schema(), child.ret_field_types(), meta, ctx)
    }

    pub(super) fn bind_input(
        plan: &tidb_executor_windows::WindowPlan,
        schema: &Schema,
        native_fields: &[FieldType],
        meta: &ExecutorMeta,
        ctx: &crate::StmtContext,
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
        let (function, output) = match (&*descriptor.base.name, descriptor.base.args.as_slice()) {
            ("row_number", []) if signed_bigint(result) => {
                if plan.order_by.is_empty()
                    || plan.order_by.iter().any(|(_, desc)| *desc)
                    || partition_keys.len() > 1
                    || input
                        .fields()
                        .iter()
                        .any(|field| field.data_type() != &DataType::Int64)
                {
                    return None;
                }
                let binding = RowNumberBinding {
                    partition_keys: &partition_keys,
                    result_name: &result_name,
                };
                let output = binding.output_schema(input.as_ref()).ok()?.as_ref().clone();
                (
                    Function::RowNumber {
                        partition_keys,
                        result_name,
                    },
                    output,
                )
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
                let (frame, compare) = json_frame(plan, native_fields, &fields, &input, meta, ctx)?;
                let binding = JsonArrayAggBinding {
                    partition_keys,
                    value,
                    value_type,
                    frame,
                    mode: if ctx.enable_pipelined_window_exec() {
                        FrameMode::Pipelined
                    } else {
                        FrameMode::Ordinary
                    },
                    compare,
                    result_type: SqlType::new(SqlKind::Json(JsonEncoding::TiDbBinaryV1)).ok()?,
                    result_name,
                };
                let output = binding.output_schema(input.as_ref()).ok()?.as_ref().clone();
                (Function::JsonArrayAgg(binding), output)
            }
            _ => return None,
        };
        Some(Self {
            input,
            output,
            function,
        })
    }

    pub(super) fn name(&self) -> &'static str {
        match self.function {
            Function::RowNumber { .. } => "ROW_NUMBER",
            Function::JsonArrayAgg(_) => "JSON_ARRAYAGG",
        }
    }

    pub(super) fn tasks(
        &self,
        memory: &HostMemory,
        statement: &crate::StatementMemory,
        probe: Option<&Arc<crate::tiforth_window_tcp_probe::Probe>>,
    ) -> Result<(Vec<catalog_push::PushTask>, PushProgress, SchemaRef), ExecError> {
        let pip = self.pipe(memory, statement, NonZeroUsize::MIN)?;
        let pip = crate::tiforth_window_probe::wrap(pip, statement);
        let pip = crate::tiforth_window_tcp_probe::wrap(pip, probe);
        let progress = PushProgress::default();
        let tasks = crate::tiforth_window_tcp_probe::compile_with(probe, || {
            catalog_push::PushTask::compile(
                self.name(),
                vec![pip],
                NonZeroUsize::MIN,
                None,
                progress.clone(),
            )
        })
        .map_err(|e| diagnostic(statement, e))?;
        Ok((tasks, progress, self.input.clone()))
    }

    pub(super) fn json_binding(&self) -> Option<&JsonArrayAggBinding> {
        match &self.function {
            Function::JsonArrayAgg(binding) => Some(binding),
            Function::RowNumber { .. } => None,
        }
    }

    pub(super) fn pipe(
        &self,
        memory: &HostMemory,
        statement: &crate::StatementMemory,
        dop: NonZeroUsize,
    ) -> Result<SharedPipeOp<ArrowTypes>, ExecError> {
        let pip: SharedPipeOp<ArrowTypes> = match &self.function {
            Function::RowNumber {
                partition_keys,
                result_name,
            } => Arc::new(
                RowNumberPipe::try_new(
                    self.input.clone(),
                    RowNumberBinding {
                        partition_keys,
                        result_name,
                    },
                    NonZeroUsize::MIN,
                    &[0],
                    memory.clone(),
                )
                .map_err(|e| diagnostic(statement, e))?,
            ),
            Function::JsonArrayAgg(binding) => Arc::new(
                JsonArrayAggPipe::bind(
                    self.input.clone(),
                    binding.clone(),
                    dop,
                    &(0..dop.get()).collect::<Vec<_>>(),
                    memory.clone(),
                )
                .map_err(|e| diagnostic(statement, e))?,
            ),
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
        WindowBinding::bind_input(&plan, &input, &[ty], &meta, &ctx)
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

fn json_frame(
    plan: &tidb_executor_windows::WindowPlan,
    native_fields: &[FieldType],
    bound_fields: &[tiforth_types::LogicalField<'_>],
    input: &ArrowSchema,
    meta: &ExecutorMeta,
    ctx: &crate::StmtContext,
) -> Option<(WindowFrame, Option<BoundRangeCompare>)> {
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
    let ctx = ctx.clone();
    let meta = meta.clone();
    let compare = move |edge: FrameEdge, current: JsonRangeRow<'_>, candidate: JsonRangeRow<'_>| {
        let build = |row: JsonRangeRow<'_>| -> Result<Chunk, ExecError> {
            let operands = row
                .order
                .iter()
                .map(|column| column.as_array().slice(row.row, 1))
                .collect();
            let page = RecordBatch::try_new(schema.clone(), operands)
                .map_err(|error| ExecError::internal(error.to_string()))?;
            let mut chunk = meta.new_chunk_with_capacity(&fields, 1, 1);
            write_page(&page, 0..1, &schema, &fields, &mut chunk)?;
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
        Some(BoundRangeCompare {
            order_keys,
            compare: Arc::new(compare),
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
        if let Some(value) = error.downcast_ref::<UnsupportedJsonArrayValue>() {
            return ExecError::Mysql(tidb_terror::MysqlError::from_terror(
                &tidb_datatype::types_errors::ERR_UNSUPPORTED_SECOND_ARGUMENT_TYPE
                    .gen_with_stack_by_args(&[value.0.clone().into()]),
            ));
        }
        if error.downcast_ref::<tiforth_functions::window::JsonArrayError>()
            == Some(&tiforth_functions::window::JsonArrayError::TooDeep)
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
