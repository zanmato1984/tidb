//! A serial, ordered Window over the native SQL reader. SQL planning, ordering
//! and field metadata remain with the host; the existing Push driver owns the
//! native reader and both BP terminals.

use super::*;
use crate::driver::physical_builder::tiforth_routes::{
    decline_as, note_unknown_expr_type, OrDecline,
};
use broken_pipeline::{BpResult, OpOutput, PipeOperator, TaskContext, ThreadId};
use std::cmp::Ordering;
use tiforth_functions::window::{
    frame::{FrameEdge, FrameMode, WindowFrame},
    RangeBoundOverflow, RangeOffset, RangeOffsetOp, RangeOffsetValue,
};
use tiforth_host_binding::{
    frame_geometry, window_function, Decline, ExprTypeId, RejectedValueText, WindowFunction,
    WireBoundKind, WireFrame, WireFrameBound, WireFrameKind,
};
use tiforth_operator::{
    partition_keys::PartitionKey,
    window::{
        BoundRangeCompare, FramedAggregate, FramedAggregateBinding, FramedAggregatePipe,
        NativeRangeCompare, RangeCompareKind, RangeOrderKey, RangeRow, RankingBinding,
        RankingFunction, UnsupportedJsonArrayValue,
    },
};
use tiforth_types::{binary_json::JsonEncoding, SqlKind, SqlType, TiDbEnumSet};

enum Function {
    RowNumber(RankingBinding),
    JsonArrayAgg(FramedAggregateBinding),
}

pub(in crate::driver::physical_builder) struct WindowBinding {
    /// The declared input schema native chunks convert under.
    pub(super) input: SchemaRef,
    /// The window's bound Arrow input: `input` with every NOT NULL field
    /// nullable (`input` itself when it has none). A column declared NOT
    /// NULL may store a NULL (docs/requirements.md#declared-not-null-at-host-receipt),
    /// and TiForth's window admits only pages of its bound schema, so each
    /// page converts under this carrier (`input_page_under`,
    /// `input_page_of`): a page that stores no NULL takes it as is, one that
    /// does is no longer refused at the window's input. The window, and the
    /// partition route's repartition and Sort ahead of it, bind it.
    pub(super) carrier: SchemaRef,
    /// The result schema the host receives, bound over `input`: each output
    /// keeps its declared nullability, which the host checks on the rows it
    /// receives from TiForth (`slice_as_declared`), while TiForth's pages
    /// carry the carrier's. The plain window route receives only the result
    /// column from TiForth, so it checks only that field
    /// (`write_page_column`); its input columns are the read's own cells, as
    /// native's and Go's. The partition route checks every field.
    pub(super) output: SchemaRef,
    function: Function,
    /// The rows of each page the window reads: its reader's chunks
    /// (`max_chunk_size`), or the Sort's pages made of them. ROW_NUMBER's
    /// output pages hold at most as many.
    pub(super) page_rows: NonZeroUsize,
    /// A native RANGE comparison's text of each offset edge's ORDER BY
    /// column and constant, for its overflow diagnostic.
    range_texts: Option<Arc<OffsetTexts>>,
    /// The input slots TiForth reads, when the others pass around it
    /// ([`Self::without_passthrough`]): `input` holds these columns only,
    /// `output` these and the result.
    pub(super) sent: Option<Arc<[usize]>>,
    /// The native window's fetches the route mirrors within each Next
    /// (`NativeFetchPlan`, `Run::look_ahead`): its PARTITION BY over every
    /// input column (the reads', or the Sort's rows'), whatever TiForth
    /// reads of them, and its frame.
    pub(super) fetches: NativeFetchPlan,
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
        let page_rows = NonZeroUsize::new(child.max_chunk_size()).or_decline("window.page_rows")?;
        let (schema, native) = (child.schema(), child.ret_field_types());
        // The route takes the window on the whole input's binding, as
        // before; it then runs it on the columns the window reads.
        let whole = Self::bind_input(plan, schema, native, meta, ctx, page_rows)?;
        Some(Self::without_passthrough(plan, schema, native, meta, ctx, page_rows).unwrap_or(whole))
    }

    /// The binding over only the input columns the window reads: its
    /// PARTITION BY and ORDER BY columns, its function's arguments and its
    /// frame's expressions, renumbered in input order (`sent`). Every other
    /// input column passes around TiForth (Joe 9d19e00e): the route keeps its
    /// native cells, the read's own columns in the native window's result
    /// chunk beside TiForth's result, since a window's output rows are its
    /// input rows in input order (`tiforth_sql_push::WindowResult`). The
    /// route keeps every input column so, sent or not; TiForth's result
    /// column alone converts back. The window itself (partition and
    /// order rules, frame, function) binds as it binds over the whole input.
    /// None when the window reads every column, or none, or an expression
    /// this does not renumber.
    pub(super) fn without_passthrough(
        plan: &tidb_executor_windows::WindowPlan,
        schema: &Schema,
        native_fields: &[FieldType],
        meta: &ExecutorMeta,
        ctx: &crate::StmtContext,
        page_rows: NonZeroUsize,
    ) -> Option<Self> {
        let inputs = native_fields.len();
        if schema.columns.len() != inputs {
            return None;
        }
        // The native window's, over every input column: its result chunks
        // keep all of them (`WindowResult::of`). A RANGE frame native's
        // builder refuses binds no route (`bind_with` declines it).
        let fetches = NativeFetchPlan::new(plan, ctx).ok()?;
        fn visit(
            expr: &mut Expression,
            slot: &mut dyn FnMut(&mut Column) -> Option<()>,
        ) -> Option<()> {
            match expr {
                Expression::Column(column) => slot(column),
                Expression::ScalarFunction(call) => call
                    .args
                    .iter_mut()
                    .try_for_each(|arg| visit(arg, &mut *slot)),
                Expression::Constant(_) => Some(()),
                _ => None,
            }
        }
        let mut partition_by = plan.partition_by.clone();
        let mut order_by = plan.order_by.clone();
        let mut descriptors = plan.window_func_descs.clone();
        let mut frame = plan.frame.clone();
        let mut each = |slot: &mut dyn FnMut(&mut Column) -> Option<()>| -> Option<()> {
            for expr in &mut partition_by {
                visit(expr, slot)?;
            }
            for (column, _) in &mut order_by {
                slot(column)?;
            }
            for descriptor in &mut descriptors {
                for arg in &mut descriptor.base.args {
                    visit(arg, slot)?;
                }
            }
            for edge in frame
                .iter_mut()
                .flat_map(|frame| [&mut frame.start, &mut frame.end])
                .flatten()
            {
                for expr in edge.calc_funcs.iter_mut().chain(&mut edge.compare_cols) {
                    visit(expr, slot)?;
                }
            }
            Some(())
        };
        let mut read = vec![false; inputs];
        each(&mut |column| {
            *read.get_mut(usize::try_from(column.index).ok()?)? = true;
            Some(())
        })?;
        let sent: Vec<usize> = (0..inputs).filter(|&slot| read[slot]).collect();
        if sent.is_empty() || sent.len() == inputs {
            return None;
        }
        let mut renumbered = vec![None; inputs];
        for (index, &slot) in sent.iter().enumerate() {
            renumbered[slot] = Some(index);
        }
        each(&mut |column| {
            column.index = i64::try_from(renumbered[usize::try_from(column.index).ok()?]?).ok()?;
            Some(())
        })?;
        let plan = tidb_executor_windows::WindowPlan {
            partition_by,
            order_by,
            window_func_descs: descriptors,
            frame,
        };
        let schema = Schema::new(
            sent.iter()
                .enumerate()
                .map(|(index, &slot)| {
                    let mut column = schema.columns[slot].clone();
                    column.index = index as i64;
                    column
                })
                .collect(),
        );
        let native: Vec<FieldType> = sent
            .iter()
            .map(|&slot| native_fields[slot].clone())
            .collect();
        let output = meta.ret_field_types();
        if output.len() != inputs + 1 || output[..inputs] != *native_fields {
            return None;
        }
        let mut sent_output = native.clone();
        sent_output.push(output.last()?.clone());
        let mut binding =
            Self::bind_with(&plan, &schema, &native, &sent_output, meta, ctx, page_rows)?;
        binding.sent = Some(sent.into());
        binding.fetches = fetches;
        Some(binding)
    }

    pub(super) fn bind_input(
        plan: &tidb_executor_windows::WindowPlan,
        schema: &Schema,
        native_fields: &[FieldType],
        meta: &ExecutorMeta,
        ctx: &crate::StmtContext,
        page_rows: NonZeroUsize,
    ) -> Option<Self> {
        Self::bind_with(
            plan,
            schema,
            native_fields,
            meta.ret_field_types(),
            meta,
            ctx,
            page_rows,
        )
    }

    /// The binding over `schema`'s columns, whose native output fields are
    /// `output` (those columns', then the result's).
    fn bind_with(
        plan: &tidb_executor_windows::WindowPlan,
        schema: &Schema,
        native_fields: &[FieldType],
        output: &[FieldType],
        meta: &ExecutorMeta,
        ctx: &crate::StmtContext,
        page_rows: NonZeroUsize,
    ) -> Option<Self> {
        let [descriptor] = plan.window_func_descs.as_slice() else {
            return decline_as("R46", "window.function_count");
        };
        let json = descriptor.base.name == "json_arrayagg";
        // The window's input is not a table read: every field nullable
        // (`input_fields_from`, #refine:#155).
        let fields = input_fields_from(
            schema,
            native_fields,
            false,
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
        // Any column declared NOT NULL may store a NULL, as for the
        // aggregate's relaxed inputs (`tiforth_hash_agg_binding`): the
        // window binds over the carrier that admits it, and the host checks
        // the declaration on the columns it receives from TiForth (`output`).
        let carrier = physical_validity_schema(&input, |_| true);
        let partition_keys = plan
            .partition_by
            .iter()
            .map(|expr| match expr {
                Expression::Column(column) => {
                    let slot = usize::try_from(column.index)
                        .ok()
                        .or_decline_as("R46", "window.partition_slot")?;
                    let native = native_fields
                        .get(slot)
                        .or_decline_as("R46", "window.partition_slot")?;
                    if native.code() == FieldTypeCode::VectorFloat32 {
                        return decline_as("R46", "window.partition_vector");
                    }
                    Some(PartitionKey {
                        slot,
                        sql_type: fields
                            .get(slot)
                            .or_decline_as("R46", "window.partition_slot")?
                            .sql_type,
                    })
                }
                _ => decline_as("R46", "window.partition_not_column"),
            })
            .collect::<Option<Vec<_>>>()?;
        let fields_match =
            output.len() == fields.len() + 1 && output[..fields.len()] == *native_fields;
        if !fields_match {
            return decline_as("R46", "window.output_fields");
        }
        let result = output.last().or_decline_as("R46", "window.output_fields")?;
        let result_name = meta
            .schema()
            .columns
            .last()
            .or_decline_as("R46", "window.output_fields")?
            .orig_name
            .clone();
        let mut range_texts = None;
        // The column arguments with their bound types; any other argument
        // stays native.
        let arguments = descriptor
            .base
            .args
            .iter()
            .map(|arg| match arg {
                Expression::Column(column) => {
                    let slot = usize::try_from(column.index)
                        .ok()
                        .or_decline_as("R46", "window.argument_slot")?;
                    Some((
                        tidb_expr::tiforth_binding::wire(
                            native_fields
                                .get(slot)
                                .or_decline_as("R46", "window.argument_slot")?,
                        ),
                        fields
                            .get(slot)
                            .or_decline_as("R46", "window.argument_slot")?
                            .sql_type,
                    ))
                }
                _ => decline_as("R46", "window.argument_not_column"),
            })
            .collect::<Option<Vec<_>>>()?;
        let function = match window_function(
            ExprTypeId::from_raw(descriptor.base.get_tipb_expr(true) as i32),
            &arguments,
            &tidb_expr::tiforth_binding::wire(result),
            RejectedValueText {
                enum_or_set: tiforth_window_values::describe_enum_or_set,
                vector: tiforth_window_values::describe_vector,
            },
        ) {
            Ok(function) => function,
            Err(Decline::UnknownExprType(raw)) => {
                note_unknown_expr_type(raw);
                return None;
            }
            Err(_) => return decline_as("R46", "window.function_signature"),
        };
        let (function, output) = match function {
            WindowFunction::RowNumber => {
                // The reader delivers the rows in the window's order, so the
                // ORDER BY list may be empty or descending and the PARTITION
                // BY list may hold several keys. ROW_NUMBER compares no ORDER
                // BY peers; TiForth checks the keys as it checks the partition
                // keys, a VECTOR key aside, which stays native as a partition
                // key does. Every other input column passes through at the
                // kind `field_type` maps it to.
                //
                // A string PARTITION BY key routes only under a binary
                // collation (`binary` or a `_bin` one): TiForth compares
                // partition keys of every other collation (`_general_ci`,
                // `_unicode_ci`, `_0900_ai_ci`, `gbk_chinese_ci`, ...) at
                // about 120 ns a row against 19 for `_bin` (#refine:#36
                // msg=1180ae03), slower than the native window, so those
                // stay native until #bootstrap:#133 lands. The ORDER BY keys
                // take any collation: ROW_NUMBER's positional needs compare
                // no peers (tiforth-operator window/framed_aggregate/ranking.rs),
                // so TiForth never compares them at run time.
                if partition_keys
                    .iter()
                    .any(|key| !binary_collation(&native_fields[key.slot]))
                {
                    return decline_as("R47", "window.row_number.partition_collation");
                }
                let order_keys = plan
                    .order_by
                    .iter()
                    .map(|(column, _)| {
                        let slot = usize::try_from(column.index)
                            .ok()
                            .or_decline_as("R46", "window.order_slot")?;
                        let native = native_fields
                            .get(slot)
                            .or_decline_as("R46", "window.order_slot")?;
                        if native.code() == FieldTypeCode::VectorFloat32 {
                            return decline_as("R46", "window.row_number.order_vector");
                        }
                        Some(PartitionKey {
                            slot,
                            sql_type: fields
                                .get(slot)
                                .or_decline_as("R46", "window.order_slot")?
                                .sql_type,
                        })
                    })
                    .collect::<Option<Vec<_>>>()?;
                let binding = RankingBinding {
                    partition_keys,
                    order_keys,
                    function: RankingFunction::RowNumber,
                    result_name,
                };
                let output =
                    declared_output(|input| binding.output_schema(input), &input, &carrier)
                        .or_decline_as("R46", "window.row_number.output_schema")?;
                (Function::RowNumber(binding), output)
            }
            WindowFunction::JsonArrayAgg { value: value_type } => {
                let [Expression::Column(column)] = descriptor.base.args.as_slice() else {
                    return decline_as("R48", "window.json_arrayagg.argument");
                };
                let value = usize::try_from(column.index)
                    .or_decline_as("R48", "window.json_arrayagg.argument")?;
                let (frame, compares) = json_frame(plan, native_fields, &fields, &input, ctx)
                    .or_decline_as("R48", "window.json_arrayagg.frame")?;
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
                            .or_decline_as("R48", "window.json_arrayagg.result_type")?,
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
                            compare: Some(RangeCompareKind::Native(
                                NativeRangeCompare {
                                    order_keys: compares.order_keys.clone(),
                                    start,
                                    end,
                                }
                                .with_statement_sql_mode(ctx.session_sql_mode().0 as u64),
                            )),
                            ..binding.clone()
                        };
                        declared_output(|input| native.output_schema(input), &input, &carrier)
                            .is_some()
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
                let output =
                    declared_output(|input| binding.output_schema(input), &input, &carrier)
                        .or_decline_as("R48", "window.json_arrayagg.output_schema")?;
                (Function::JsonArrayAgg(binding), output)
            }
        };
        Some(Self {
            input,
            carrier,
            output,
            function,
            page_rows,
            range_texts,
            sent: None,
            fetches: NativeFetchPlan::new(plan, ctx)
                .or_decline_as("R46", "window.native_fetches")?,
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
    ) -> Result<SharedPipeOp<TiForthTypes>, ExecError> {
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
    ) -> Result<SharedPipeOp<TiForthTypes>, ExecError> {
        let pip: SharedPipeOp<TiForthTypes> = match &self.function {
            // Output pages of at most the rows of the pages the window reads,
            // so each input page is one output page, as the route's reader
            // and the Sort page them.
            Function::RowNumber(binding) => Arc::new(
                FramedAggregatePipe::bind_ranking(
                    self.carrier.clone(),
                    binding.clone(),
                    self.page_rows,
                    NonZeroUsize::MIN,
                    &[0],
                    memory.clone(),
                )
                .map_err(|e| diagnostic(statement, e))?,
            ),
            Function::JsonArrayAgg(binding) => {
                let pipe: SharedPipeOp<TiForthTypes> = Arc::new(
                    FramedAggregatePipe::bind(
                        self.carrier.clone(),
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

/// The result schema the host receives of a window bound over `carrier`
/// (`WindowBinding::carrier`): its `output_schema` over the declared
/// `input`, whose fields keep their declared nullability. TiForth's pages
/// carry the carrier's output, which must differ from it only by
/// nullability, as the host-receipt check requires (`slice_as_declared`).
/// None when either binding fails or the two differ otherwise.
fn declared_output(
    output_schema: impl Fn(&ArrowSchema) -> Result<SchemaRef, ArrowError>,
    input: &SchemaRef,
    carrier: &SchemaRef,
) -> Option<SchemaRef> {
    let declared = output_schema(input.as_ref()).ok()?;
    if Arc::ptr_eq(input, carrier) {
        return Some(declared);
    }
    let carried = output_schema(carrier.as_ref()).ok()?;
    let carries = declared.fields().len() == carried.fields().len()
        && declared
            .fields()
            .iter()
            .zip(carried.fields())
            .all(|(declared, carried)| {
                declared.name() == carried.name()
                    && declared.data_type() == carried.data_type()
                    && declared.metadata() == carried.metadata()
            });
    carries.then_some(declared)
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

    fn declared(code: FieldTypeCode, flen: i64, decimal: i64, collation: &str) -> FieldType {
        let mut ty = FieldType::new(code);
        ty.set_flen(flen);
        ty.set_decimal(decimal);
        if !collation.is_empty() {
            ty.set_charset_name("utf8mb4");
            ty.set_collation_name(collation);
        }
        ty.add_flags(FieldTypeFlags::NOT_NULL);
        ty
    }

    fn bigint() -> FieldType {
        declared(FieldTypeCode::LongLong, 20, 0, "")
    }

    // ROW_NUMBER() over stored columns of `types` (slots 0, 1, ...): the
    // PARTITION BY list `partition` builds from the columns and the ORDER BY
    // slots with their DESC.
    fn bind_row_number(
        types: &[FieldType],
        partition: impl FnOnce(&[Column]) -> Vec<Expression>,
        order: &[(usize, bool)],
    ) -> Option<WindowBinding> {
        let ctx = crate::StmtContext::for_query();
        let columns: Vec<_> = types
            .iter()
            .enumerate()
            .map(|(slot, ty)| {
                let mut column = Column::new(slot as i64 + 1, ty.clone());
                column.index = slot.try_into().unwrap();
                column.orig_name = format!("c{slot}").as_str().into();
                column
            })
            .collect();
        let descriptor = WindowFuncDesc::new(&ctx, "row_number", vec![], false)
            .expect("ROW_NUMBER type inference")
            .expect("ROW_NUMBER descriptor");
        let mut result = Column::new(types.len() as i64 + 1, descriptor.base.ret_type.clone());
        result.index = types.len().try_into().unwrap();
        result.orig_name = "rn".into();
        let plan = tidb_executor_windows::WindowPlan {
            partition_by: partition(&columns),
            order_by: order
                .iter()
                .map(|&(slot, desc)| (columns[slot].clone(), desc))
                .collect(),
            window_func_descs: vec![descriptor],
            frame: None,
        };
        let input = Schema::new(columns.clone());
        let mut output = columns;
        output.push(result);
        let meta = ExecutorMeta::new(Schema::new(output), 2, 32, 32);
        let page_rows = NonZeroUsize::new(meta.max_chunk_size()).unwrap();
        WindowBinding::bind_input(&plan, &input, types, &meta, &ctx, page_rows)
    }

    fn keys(slots: &'static [usize]) -> impl FnOnce(&[Column]) -> Vec<Expression> {
        move |columns| {
            slots
                .iter()
                .map(|&slot| Expression::Column(columns[slot].clone()))
                .collect()
        }
    }

    fn binds_row_number(binding: Option<WindowBinding>, case: &str) {
        let binding = binding.unwrap_or_else(|| panic!("{case}: ROW_NUMBER does not bind"));
        assert_eq!(binding.name(), "ROW_NUMBER", "{case}");
        assert!(binding.json_binding().is_none(), "{case}");
    }

    // #refine:#36: the ordered reader delivers the window's order, so
    // ROW_NUMBER binds without an ORDER BY, with a descending one, with
    // several partition keys of any key type, and over any input column the
    // shared field mapping carries.
    #[test]
    fn row_number_binds_the_relaxed_shapes() {
        let bin = declared(FieldTypeCode::Varchar, 8, 0, "utf8mb4_bin");
        let decimal = declared(FieldTypeCode::NewDecimal, 10, 2, "");
        binds_row_number(
            bind_row_number(&[bigint(), bigint()], keys(&[0]), &[]),
            "no ORDER BY",
        );
        binds_row_number(
            bind_row_number(&[bigint(), bigint()], keys(&[]), &[(0, true), (1, true)]),
            "ORDER BY g DESC, id DESC",
        );
        binds_row_number(
            bind_row_number(&[bigint(), bigint()], keys(&[0]), &[(1, true)]),
            "PARTITION BY g ORDER BY id DESC",
        );
        binds_row_number(
            bind_row_number(
                &[bin.clone(), decimal.clone(), bigint()],
                keys(&[0, 1]),
                &[(2, false)],
            ),
            "PARTITION BY s, d ORDER BY id",
        );
        binds_row_number(
            bind_row_number(
                &[bin, decimal, bigint()],
                keys(&[0]),
                &[(1, false), (2, false)],
            ),
            "PARTITION BY s ORDER BY d, id",
        );
    }

    /// A string column of `collation` in `charset`, at a VARCHAR(8) width.
    fn varchar(charset: &str, collation: &str) -> FieldType {
        let mut ty = declared(FieldTypeCode::Varchar, 8, 0, collation);
        ty.set_charset_name(charset);
        ty
    }

    // A string PARTITION BY key routes only under `binary` or a `_bin`
    // collation; TiForth compares the others' keys slowly (#refine:#36
    // msg=1180ae03, #bootstrap:#133). Each declined key's column binds when
    // it is passed through or is the ORDER BY key, so only the partition
    // key's collation declines it.
    #[test]
    fn row_number_partition_keys_take_binary_collations_only() {
        let mut varbinary = declared(FieldTypeCode::Varchar, 8, 0, "binary");
        varbinary.set_charset_name("binary");
        varbinary.add_flags(FieldTypeFlags::BINARY);
        let mut binary = declared(FieldTypeCode::String, 4, 0, "binary");
        binary.set_charset_name("binary");
        binary.add_flags(FieldTypeFlags::BINARY);
        let routed = [
            ("utf8mb4_bin", varchar("utf8mb4", "utf8mb4_bin")),
            ("varbinary", varbinary),
            ("binary", binary),
        ];
        for (name, ty) in routed {
            binds_row_number(
                bind_row_number(&[ty.clone(), bigint()], keys(&[0]), &[(1, false)]),
                name,
            );
            binds_row_number(
                bind_row_number(
                    &[ty.clone(), bigint(), bigint()],
                    keys(&[0, 1]),
                    &[(2, false)],
                ),
                &format!("{name}, BIGINT"),
            );
        }
        let declined = [
            (
                "utf8mb4_general_ci",
                varchar("utf8mb4", "utf8mb4_general_ci"),
            ),
            (
                "utf8mb4_unicode_ci",
                varchar("utf8mb4", "utf8mb4_unicode_ci"),
            ),
            (
                "utf8mb4_0900_ai_ci",
                varchar("utf8mb4", "utf8mb4_0900_ai_ci"),
            ),
            ("gbk_chinese_ci", varchar("gbk", "gbk_chinese_ci")),
        ];
        for (name, ty) in declined {
            let types = [bigint(), ty, bigint()];
            assert!(
                bind_row_number(&types, keys(&[1]), &[(2, false)]).is_none(),
                "{name} partition key"
            );
            assert!(
                bind_row_number(&types, keys(&[0, 1]), &[(2, false)]).is_none(),
                "BIGINT, {name} partition keys"
            );
            binds_row_number(
                bind_row_number(&types, keys(&[0]), &[(2, false)]),
                &format!("{name} passed through"),
            );
            binds_row_number(
                bind_row_number(&types, keys(&[0]), &[(1, false), (2, false)]),
                &format!("PARTITION BY BIGINT ORDER BY {name}"),
            );
        }
        // The `binary_collation` rule itself, for collations whose charsets
        // the bind tests above do not declare.
        for collation in [
            "utf8_bin",
            "latin1_bin",
            "ascii_bin",
            "gbk_bin",
            "gb18030_bin",
            "utf8mb4_0900_bin",
        ] {
            assert!(
                binary_collation(&varchar("utf8mb4", collation)),
                "{collation}"
            );
        }
        for collation in [
            "utf8_general_ci",
            "utf8mb4_unicode_520_ci",
            "gb18030_chinese_ci",
            "latin1_swedish_ci",
        ] {
            assert!(
                !binary_collation(&varchar("utf8mb4", collation)),
                "{collation}"
            );
        }
        assert!(binary_collation(&bigint()), "BIGINT");
        let mut ci_enum = members(FieldTypeCode::Enum, false);
        ci_enum.set_collation_name("utf8mb4_general_ci");
        assert!(!binary_collation(&ci_enum), "ENUM under _ci");
        assert!(
            binary_collation(&members(FieldTypeCode::Set, false)),
            "SET under _bin"
        );
    }

    // Each kind the shared field mapping carries passes through a routed
    // ROW_NUMBER; `tiforth_row_number_window_tests` runs each one. Each
    // declaration has the width and scale CREATE TABLE gives it.
    #[test]
    fn row_number_binds_every_mapped_passthrough_kind() {
        use FieldTypeCode::*;
        let enum_set = |code| {
            let mut ty = members(code, false);
            ty.set_decimal(0);
            ty
        };
        let unsigned = |code, flen| {
            let mut ty = declared(code, flen, 0, "");
            ty.add_flags(FieldTypeFlags::UNSIGNED);
            ty
        };
        let kinds = [
            ("varchar_ci", declared(Varchar, 16, 0, "utf8mb4_general_ci")),
            ("varchar_bin", declared(Varchar, 16, 0, "utf8mb4_bin")),
            ("blob", declared(Blob, 65535, 0, "")),
            ("json", declared(Json, 4_294_967_295, 0, "")),
            ("longblob", declared(LongBlob, 4_294_967_295, 0, "")),
            (
                "longtext",
                declared(LongBlob, 4_294_967_295, 0, "utf8mb4_bin"),
            ),
            ("binary", declared(String, 4, 0, "")),
            ("decimal", declared(NewDecimal, 12, 3, "")),
            ("wide_decimal", declared(NewDecimal, 65, 4, "")),
            ("double", declared(Double, 22, -1, "")),
            ("float", declared(Float, 12, -1, "")),
            ("date", declared(Date, 10, 0, "")),
            ("datetime", declared(Datetime, 23, 3, "")),
            ("timestamp", declared(Timestamp, 22, 2, "")),
            ("time", declared(Duration, 12, 1, "")),
            ("year", declared(Year, 4, 0, "")),
            ("bit", declared(Bit, 10, 0, "")),
            ("enum", enum_set(Enum)),
            ("set", enum_set(Set)),
            ("bigint_unsigned", unsigned(LongLong, 20)),
            ("int_unsigned", unsigned(Long, 10)),
            ("tinyint_unsigned", unsigned(Tiny, 3)),
            ("tinyint", declared(Tiny, 4, 0, "")),
            ("smallint", declared(Short, 6, 0, "")),
            ("mediumint", declared(Int24, 9, 0, "")),
            ("int", declared(Long, 11, 0, "")),
        ];
        for (name, ty) in kinds {
            binds_row_number(
                bind_row_number(&[bigint(), bigint(), ty], keys(&[0]), &[(1, false)]),
                name,
            );
        }
    }

    // The route runs a window on the columns it reads; the others pass
    // around TiForth (Joe 9d19e00e) and are not in its input schema.
    #[test]
    fn passthrough_columns_are_not_tiforth_input() {
        let ctx = crate::StmtContext::for_query();
        let bin = declared(FieldTypeCode::Varchar, 8, 0, "utf8mb4_bin");
        let decimal = declared(FieldTypeCode::NewDecimal, 10, 2, "");
        let double = declared(FieldTypeCode::Double, 22, -1, "");
        let datetime = declared(FieldTypeCode::Datetime, 19, 0, "");
        let types = [bin, decimal, bigint(), double.clone(), datetime];
        // PARTITION BY s ORDER BY d, id over (s, d, id, x, t).
        let columns: Vec<_> = types
            .iter()
            .enumerate()
            .map(|(slot, ty)| {
                let mut column = Column::new(slot as i64 + 1, ty.clone());
                column.index = slot as i64;
                column.orig_name = format!("c{slot}").as_str().into();
                column
            })
            .collect();
        let descriptor = WindowFuncDesc::new(&ctx, "row_number", vec![], false)
            .unwrap()
            .unwrap();
        let mut result = Column::new(9, descriptor.base.ret_type.clone());
        result.index = 5;
        result.orig_name = "rn".into();
        let plan = tidb_executor_windows::WindowPlan {
            partition_by: vec![Expression::Column(columns[0].clone())],
            order_by: vec![(columns[1].clone(), false), (columns[2].clone(), false)],
            window_func_descs: vec![descriptor],
            frame: None,
        };
        let input = Schema::new(columns.clone());
        let mut output = columns.clone();
        output.push(result);
        let meta = ExecutorMeta::new(Schema::new(output), 2, 32, 32);
        let page_rows = NonZeroUsize::new(32).unwrap();
        let whole =
            WindowBinding::bind_input(&plan, &input, &types, &meta, &ctx, page_rows).unwrap();
        assert_eq!(whole.input.fields().len(), 5);
        assert!(whole.sent.is_none());
        let sent =
            WindowBinding::without_passthrough(&plan, &input, &types, &meta, &ctx, page_rows)
                .unwrap();
        assert_eq!(sent.sent.as_deref(), Some(&[0, 1, 2][..]));
        let names = |schema: &SchemaRef| {
            schema
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&sent.input), ["c0", "c1", "c2"]);
        assert_eq!(names(&sent.output), ["c0", "c1", "c2", "rn"]);
        let Function::RowNumber(ranking) = &sent.function else {
            panic!("ROW_NUMBER")
        };
        assert_eq!(
            ranking
                .partition_keys
                .iter()
                .map(|key| key.slot)
                .collect::<Vec<_>>(),
            [0]
        );
        assert_eq!(
            ranking
                .order_keys
                .iter()
                .map(|key| key.slot)
                .collect::<Vec<_>>(),
            [1, 2]
        );

        // JSON_ARRAYAGG(v) OVER (): only `v` goes to TiForth.
        let types = [bigint(), double.clone(), bigint()];
        let mut value = Column::new(3, bigint());
        value.index = 2;
        value.orig_name = "v".into();
        let descriptor = WindowFuncDesc::new(
            &ctx,
            "json_arrayagg",
            vec![Expression::Column(value.clone())],
            false,
        )
        .unwrap()
        .unwrap();
        let columns: Vec<_> = types
            .iter()
            .enumerate()
            .map(|(slot, ty)| {
                let mut column = Column::new(slot as i64 + 1, ty.clone());
                column.index = slot as i64;
                column.orig_name = format!("c{slot}").as_str().into();
                column
            })
            .collect();
        let mut result = Column::new(9, descriptor.base.ret_type.clone());
        result.index = 3;
        result.orig_name = "j".into();
        let plan = tidb_executor_windows::WindowPlan {
            partition_by: vec![],
            order_by: vec![],
            window_func_descs: vec![descriptor],
            frame: None,
        };
        let mut output = columns.clone();
        output.push(result);
        let meta = ExecutorMeta::new(Schema::new(output), 2, 32, 32);
        let sent = WindowBinding::without_passthrough(
            &plan,
            &Schema::new(columns),
            &types,
            &meta,
            &ctx,
            page_rows,
        )
        .expect("JSON_ARRAYAGG binds on its argument");
        assert_eq!(sent.sent.as_deref(), Some(&[2][..]));
        assert_eq!(names(&sent.input), ["c2"]);
        let binding = sent.json_binding().unwrap();
        assert!(matches!(
            binding.aggregate,
            FramedAggregate::JsonArrayAgg { value: 0, .. }
        ));
    }

    // A VECTOR ORDER BY key stays native, as a VECTOR partition key does;
    // the same column passed through binds.
    #[test]
    fn row_number_declines_a_vector_key() {
        let vector = declared(FieldTypeCode::VectorFloat32, -1, 0, "");
        let types = [bigint(), bigint(), vector];
        binds_row_number(
            bind_row_number(&types, keys(&[0]), &[(1, false)]),
            "VECTOR passed through",
        );
        assert!(
            bind_row_number(&types, keys(&[0]), &[(2, false)]).is_none(),
            "VECTOR ORDER BY key"
        );
        assert!(
            bind_row_number(&types, keys(&[2]), &[(1, false)]).is_none(),
            "VECTOR partition key"
        );
    }

    // A partition key that is not a column stays native. (An ORDER BY item
    // is a column by construction: `WindowPlan::order_by` holds columns, and
    // the planner projects an expression below the window, which then reads
    // no ordered TableReader.)
    #[test]
    fn row_number_declines_an_expression_partition_key() {
        let types = [bigint(), bigint()];
        binds_row_number(
            bind_row_number(&types, keys(&[0]), &[(1, false)]),
            "column key",
        );
        let constant = |_: &[Column]| {
            vec![Expression::Constant(tidb_expr::constant::Constant::new(
                tidb_datatype::Datum::Int(1),
                bigint(),
            ))]
        };
        assert!(
            bind_row_number(&types, constant, &[(1, false)]).is_none(),
            "constant key"
        );
    }

    /// I2: the host RANGE comparator's operand rows. A stored NULL in an
    /// ORDER BY column declared NOT NULL is SQL NULL inside the fragment:
    /// the comparator reads it as a NULL Datum, which its Datum comparison
    /// orders. Only rows the host receives are checked against the
    /// declaration: a page range that stops before the NULL row (a LIMIT)
    /// is written, and one that delivers it fails with
    /// `NullabilityViolation`.
    ///
    /// Before the fix the comparator built each operand row under the
    /// declared projection, whose NOT NULL field `RecordBatch::try_new`
    /// rejects for a NULL, and wrote it through the host-receipt check
    /// (`write_page`), so the frame computation failed at input.
    #[test]
    fn range_compare_rows_read_a_stored_null_as_sql_null() {
        use tiforth_operator::window::RangeColumn;

        let fields = [bigint()];
        let declared: SchemaRef = Arc::new(ArrowSchema::new(vec![Field::new(
            "k",
            DataType::Int64,
            false,
        )]));
        let keys = Int64Array::from(vec![Some(5), None, Some(7)]);
        // The window's page, whose `k` the input conversion relaxed.
        let page = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "k",
                DataType::Int64,
                true,
            )])),
            vec![Arc::new(keys.clone()) as ArrayRef],
        )
        .unwrap();
        let order = [RangeColumn::Int64(keys)];
        let compare_row = |row: usize| {
            range_compare_row(
                &declared,
                RangeRow {
                    batch: &page,
                    row,
                    order: &order,
                },
                &fields,
                Chunk::new(&fields, 1, 1),
            )
        };
        let null = compare_row(1).unwrap();
        assert_eq!(null.num_rows(), 1);
        assert!(null.get_row(0).is_null(0));
        let value = compare_row(2).unwrap();
        assert_eq!(value.num_rows(), 1);
        assert_eq!(value.get_row(0).get_int64(0), 7);

        // The host-receipt boundary over the same page.
        let receive = |rows: std::ops::Range<usize>| {
            let mut req = Chunk::new(&fields, 4, 4);
            write_page(
                &page,
                rows,
                PageOutput::original(&declared),
                &fields,
                &mut req,
                &OutputCheck::default(),
                &Boundary::default(),
            )
            .map(|()| req.num_rows())
        };
        assert_eq!(receive(0..1).unwrap(), 1);
        let error = receive(0..3).unwrap_err();
        assert!(
            format!("{error:?}").contains("TiForth SQL fragment output: NullabilityViolation"),
            "{error:?}"
        );
    }

    /// The session's allocator, counting the chunks taken from it.
    #[derive(Default)]
    struct CountedPool {
        pool: tidb_chunk::alloc::ChunkAllocator,
        draws: std::sync::atomic::AtomicUsize,
    }

    impl tidb_chunk::alloc::Allocator for CountedPool {
        fn alloc(
            &self,
            fields: &[FieldType],
            capacity: usize,
            max_chunk_size: usize,
        ) -> tidb_chunk::alloc::AllocatedChunk {
            self.draws
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.pool.alloc(fields, capacity, max_chunk_size)
        }

        fn check_reuse_alloc_size(&self) -> bool {
            self.pool.check_reuse_alloc_size()
        }

        fn reset(&self) {
            self.pool.reset()
        }
    }

    /// #229 gap 4: the host RANGE comparison takes no chunk from the
    /// session's allocator. The native window compares its rows in place;
    /// the comparison's one-row operand chunks are scratch (`Chunk::new`),
    /// so a statement's later pooled draws get the same columns with the
    /// route as without it. Before the fix each comparison took two 1x1
    /// chunks from the window's meta pool. The comparison is evaluated by
    /// the host row by row, a deviation of its own (#refine:#204).
    ///
    /// JSON_ARRAYAGG(v) OVER (ORDER BY k RANGE BETWEEN CURRENT ROW AND
    /// CURRENT ROW) whose bound computes a constant rather than `k`: TiForth
    /// compares only column bounds, so this one takes the host comparison,
    /// as a DATETIME INTERVAL bound does.
    #[test]
    fn a_host_range_compare_takes_no_chunk_from_the_session_pool() {
        use tidb_planner_core_operator_logicalop::window::{
            BoundType, FrameBound, FrameType, WindowFrame,
        };
        use tiforth_operator::window::RangeColumn;

        let ctx = crate::StmtContext::for_query();
        let types = [bigint(), bigint()];
        let columns: Vec<_> = ["k", "v"]
            .iter()
            .enumerate()
            .map(|(slot, name)| {
                let mut column = Column::new(slot as i64 + 1, types[slot].clone());
                column.index = slot as i64;
                column.orig_name = (*name).into();
                column
            })
            .collect();
        let descriptor = WindowFuncDesc::new(
            &ctx,
            "json_arrayagg",
            vec![Expression::Column(columns[1].clone())],
            false,
        )
        .unwrap()
        .unwrap();
        let mut result = Column::new(3, descriptor.base.ret_type.clone());
        result.index = 2;
        result.orig_name = "j".into();
        let bound = || FrameBound {
            bound_type: BoundType::CurrentRow,
            unbounded: false,
            calc_funcs: vec![Expression::Constant(tidb_expr::constant::Constant::new(
                tidb_datatype::Datum::Int(5),
                bigint(),
            ))],
            ..FrameBound::default()
        };
        let plan = tidb_executor_windows::WindowPlan {
            partition_by: vec![],
            order_by: vec![(columns[0].clone(), false)],
            window_func_descs: vec![descriptor],
            frame: Some(WindowFrame {
                frame_type: FrameType::Ranges,
                start: Some(bound()),
                end: Some(bound()),
            }),
        };
        let pool = Arc::new(CountedPool::default());
        let allocator: Arc<dyn tidb_chunk::alloc::Allocator> = pool.clone();
        let mut output = columns.clone();
        output.push(result);
        let meta =
            ExecutorMeta::new(Schema::new(output), 2, 32, 32).with_alloc_pool(Some(allocator));
        let page_rows = NonZeroUsize::new(32).unwrap();
        let binding =
            WindowBinding::bind_input(&plan, &Schema::new(columns), &types, &meta, &ctx, page_rows)
                .expect("JSON_ARRAYAGG RANGE binds");
        let Some(RangeCompareKind::Host(host)) = &binding.json_binding().unwrap().compare else {
            panic!("a constant bound takes the host comparison");
        };
        let keys = Int64Array::from(vec![3, 5, 7]);
        let page = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "k",
                DataType::Int64,
                true,
            )])),
            vec![Arc::new(keys.clone()) as ArrayRef],
        )
        .unwrap();
        let order = [RangeColumn::Int64(keys)];
        let row = |row: usize| RangeRow {
            batch: &page,
            row,
            order: &order,
        };
        let drawn = pool.draws.load(std::sync::atomic::Ordering::Relaxed);
        // The start bound compares the candidate's `k` with the constant.
        for (candidate, expected) in [
            (0, Ordering::Less),
            (1, Ordering::Equal),
            (2, Ordering::Greater),
        ] {
            let order = (host.compare)(FrameEdge::Start, row(0), row(candidate)).unwrap();
            assert_eq!(order, expected, "candidate {candidate}");
        }
        assert_eq!(pool.draws.load(std::sync::atomic::Ordering::Relaxed), drawn);
    }
}

/// Whether a ROW_NUMBER partition key of `ty` compares as bytes: a key
/// that is not a string (nor ENUM, SET) or has no collation, or one under
/// `binary` or a `_bin` collation (`utf8mb4_bin`, `utf8mb4_0900_bin`,
/// `latin1_bin`, `gbk_bin`, ...).
fn binary_collation(ty: &FieldType) -> bool {
    if !ty.is_string() && !matches!(ty.code(), FieldTypeCode::Enum | FieldTypeCode::Set) {
        return true;
    }
    let collation = ty.collation_name();
    collation.is_empty() || collation == "binary" || collation.ends_with("_bin")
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
/// for an unsigned key, a DOUBLE for a FLOAT or DOUBLE key and a DECIMAL
/// for a DECIMAL key. TiForth chooses the result domain of unsigned
/// subtraction from the executing statement's SQL mode. None leaves the
/// frame with the host's comparison.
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
    // A prepared parameter or a deferred constant takes this execution's
    // value, read at each build as the host's frame evaluates it
    // (`Constant::eval_in`), never the plan's saved one (#refine:#154).
    let current = constant.eval_in(ctx).ok()?;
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
    let value = match (key.code(), result.eval_type(), &current) {
        (_, EvalType::Int, value) if integer && !key.is_unsigned() && !result.is_unsigned() => {
            match value {
                Datum::Int(value) if *value >= 0 => RangeOffsetValue::Signed(*value),
                _ => return None,
            }
        }
        (_, EvalType::Int, value)
            if integer
                && key.is_unsigned()
                && (result.is_unsigned() || op == RangeOffsetOp::Sub) =>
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
    pipe: SharedPipeOp<TiForthTypes>,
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

impl PipeOperator<TiForthTypes> for OffsetTextsPipe {
    fn name(&self) -> &str {
        self.pipe.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        input: Option<Batch>,
    ) -> BpResult<OpOutput<Batch>, TiForthTypes> {
        self.pipe
            .pipe(ctx, task, input)
            .map_err(|error| self.text(error))
    }

    fn has_drain(&self) -> bool {
        self.pipe.has_drain()
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> BpResult<OpOutput<Batch>, TiForthTypes> {
        self.pipe.drain(ctx, task).map_err(|error| self.text(error))
    }
}

fn json_frame(
    plan: &tidb_executor_windows::WindowPlan,
    native_fields: &[FieldType],
    bound_fields: &[tiforth_types::LogicalField<'_>],
    input: &ArrowSchema,
    ctx: &crate::StmtContext,
) -> Option<(WindowFrame, Option<RangeCompares>)> {
    use tidb_planner_core_operator_logicalop::window::{BoundType, FrameBound, FrameType};
    let Some(frame) = &plan.frame else {
        return Some((WindowFrame::WholePartition, None));
    };
    let edge = |edge: &FrameBound| WireFrameBound {
        kind: match edge.bound_type {
            BoundType::Preceding => WireBoundKind::Preceding,
            BoundType::CurrentRow => WireBoundKind::CurrentRow,
            BoundType::Following => WireBoundKind::Following,
        },
        unbounded: edge.unbounded,
        offset: edge.num,
    };
    let geometry = frame_geometry(
        Some(&WireFrame {
            kind: if frame.frame_type == FrameType::Rows {
                WireFrameKind::Rows
            } else {
                WireFrameKind::Range
            },
            start: frame.start.as_ref().map(edge),
            end: frame.end.as_ref().map(edge),
        }),
        plan.order_by.first().map(|(_, desc)| *desc),
    );
    // A RANGE frame without ORDER BY keys covers the whole partition.
    if frame.frame_type == FrameType::Rows || plan.order_by.is_empty() {
        return Some((geometry, None));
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
    let compare = move |edge: FrameEdge, current: RangeRow<'_>, candidate: RangeRow<'_>| {
        // A scratch chunk outside the session's allocator: the native
        // window compares its rows in place and takes nothing from it here
        // (`ChildChunk`).
        let build =
            |row: RangeRow<'_>| range_compare_row(&schema, row, &fields, Chunk::new(&fields, 1, 1));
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

/// `row` of its page's ORDER BY operands as the one-row `chunk` the host
/// comparator evaluates its frame expressions over. `declared` is the
/// window input's projection to the ORDER BY columns and `fields` their
/// native types.
///
/// The operands are the fragment's own, not rows the host receives: a
/// physical NULL in an ORDER BY column declared NOT NULL is SQL NULL here,
/// which the Datum comparison orders. So the row takes its nullability from
/// the common input conversion (`physical_validity_schema`, which reads only
/// each operand's null count) and is written without the host-receipt check
/// (`write_fragment_page`). The host checks the declaration only on the rows
/// it receives (docs/requirements.md#declared-not-null-at-host-receipt).
fn range_compare_row(
    declared: &SchemaRef,
    row: RangeRow<'_>,
    fields: &[FieldType],
    mut chunk: Chunk,
) -> Result<Chunk, ExecError> {
    let operands: Vec<ArrayRef> = row
        .order
        .iter()
        .map(|column| column.as_array().slice(row.row, 1))
        .collect();
    let schema = physical_validity_schema(declared, |index| operands[index].null_count() != 0);
    let page = RecordBatch::try_new(schema, operands)
        .map_err(|error| ExecError::internal(error.to_string()))?;
    write_fragment_page(&page, 0..1, fields, &mut chunk)?;
    Ok(chunk)
}

pub(super) fn diagnostic_error(statement: &crate::StatementMemory, error: ArrowError) -> ExecError {
    if let Err(stop) = statement.check() {
        return ExecError::Mysql(stop.to_mysql_error());
    }
    if let Some(text) = go_kernel_text(&error) {
        return ExecError::internal(text);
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
