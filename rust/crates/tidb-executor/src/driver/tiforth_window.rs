//! A Window of a segment (`tiforth_segments`).
//!
//! It is a stage of one task that hands up its rows while it reads, as a
//! StreamAgg's: pipes of the pipeline it stands in (`tiforth_sql_count`). Each
//! row it hands up is an input row with the results of its functions. The
//! columns a function or a RANGE frame reads that are no input column are
//! computed before it; what they report comes out when a frame uses their row
//! (`ComputedColumns`), as Go evaluates them then.
//!
//! Of one that is a segment of its own, TiForth reads those columns alone and
//! hands up the results alone. Its input's rows stay in the native chunks they
//! came in (`tiforth_host_rows`), as the native WindowExec's do, so a column
//! it does not read has any type, and a NULL stored under a NOT NULL column
//! comes back (docs/requirements.md#declared-not-null-at-host-receipt).

use super::tiforth_host_rows::{append_rows, append_runs, ChunkColumns};
use super::tiforth_route_stats::{Boundary, RouteStats};
use super::tiforth_routes::OrDecline;
use super::tiforth_sort::{read, KeyColumns};
use super::tiforth_sql_count::{
    native_error, plan_window, reads_null, untyped, PlannedStage, StageKind,
};
use super::tiforth_sql_projection::{
    condition_reporter, describe_enum_or_set, describe_vector, members::MemberFailure, mysql_error,
    serial::SerialRun, statement_context, with_plan_nullability, write_selection_page,
    DecimalWrite, MemberOutput, OutputCheck, PageOutput,
};
use super::*;
use crate::ExecError;
use arrow_buffer::i256;
use arrow_schema::{ArrowError, SchemaRef};
use broken_pipeline::{OpOutput, PipeOperator, SharedPipeOp, TaskContext, ThreadId};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::num::NonZeroUsize;
use tidb_datatype::Datum;
use tidb_executor_aggfuncs::agg_builder::lead_lag_default;
use tidb_executor_windows::WindowPlan;
use tidb_expr::tiforth_binding::{self, field_type, wire, AttachOptions};
use tidb_exprctx::Columns;
use tidb_goruntime::sync::Mutex;
use tidb_memory::Tracker;
use tidb_planner_core_operator_logicalop::window::{BoundType, FrameBound, FrameType, WindowFrame};
use tiforth_expression::BoundExpression;
use tiforth_functions::scalar::Scalar;
use tiforth_functions::window::frame::{FrameEdge, FrameMode};
use tiforth_functions::window::{RangeBoundOverflow, RangeOffset, RangeOffsetOp, RangeOffsetValue};
use tiforth_host_binding::{
    frame_geometry, stored, window_call, ExprTypeId, RejectedValueText, WindowArgument,
    WindowContext, WireBoundKind, WireFrame, WireFrameBound, WireFrameKind,
};
use tiforth_memory::HostMemory;
use tiforth_operator::expression_program::ExpressionConfig;
use tiforth_operator::partition_keys::PartitionKey;
use tiforth_operator::slot_projection::SlotProjection;
use tiforth_operator::window::{
    ComputedColumn, ComputedColumns, RangeBoundColumns, RangeBounds, Window, WindowCall,
    WindowPipes,
};
use tiforth_operator::{Batch, TiForthTypes};
use tiforth_types::{
    DecimalIntermediate, DecimalIntermediateLayout, LogicalField, LogicalSchema, PhysicalLayout,
    SqlKind, SqlType,
};

#[cfg(test)]
#[path = "tiforth_window_tests.rs"]
mod tests;

/// The session settings a binding takes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Settings {
    pipelined: bool,
    high_precision: bool,
    division_increment: u8,
    sql_mode: i64,
}

impl Settings {
    pub(super) fn of(ctx: &crate::StmtContext) -> Self {
        Self {
            pipelined: ctx.enable_pipelined_window_exec(),
            high_precision: ctx.get_windowing_use_high_precision(),
            division_increment: u8::try_from(ctx.div_precision_increment()).unwrap_or(u8::MAX),
            sql_mode: ctx.sql_mode().0,
        }
    }
}

/// A Window bound over the pages of its input.
#[derive(Clone)]
pub(super) struct StageWindow {
    window: Window,
    /// Of the bounds TiForth computes.
    operands: Arc<BoundOperands>,
    input: MemberOutput,
    /// Of its input's pages.
    schema: SchemaRef,
    computed: Arc<[ComputedColumn]>,
    output_schema: SchemaRef,
    page_rows: NonZeroUsize,
    config: ExpressionConfig,
    handed: HandedUp,
    /// The error a computed column or a bound reported.
    error: Arc<Mutex<Option<tidb_terror::MysqlError>>>,
}

/// The texts of the operands of a RANGE frame's bounds, of its start and of its
/// end, as Go names them in a bound's overflow.
type BoundOperands = [Option<[String; 2]>; 2];

/// The pipe of a Window whose bounds TiForth computes: one that overflows
/// reports the error 1690 Go's `plus` or `minus` fails with.
struct BoundErrors {
    window: SharedPipeOp<TiForthTypes>,
    operands: Arc<BoundOperands>,
    error: Arc<Mutex<Option<tidb_terror::MysqlError>>>,
}

impl BoundErrors {
    fn report(&self, error: ArrowError) -> ArrowError {
        if let ArrowError::ExternalError(cause) = &error {
            if let Some(overflow) = cause.downcast_ref::<RangeBoundOverflow>() {
                let operands = &self.operands[usize::from(overflow.edge == FrameEdge::End)];
                if let Some([key, offset]) = operands {
                    *self.error.lock().unwrap() = overflow.report(key, offset, mysql_error);
                }
            }
        }
        error
    }
}

impl PipeOperator<TiForthTypes> for BoundErrors {
    fn name(&self) -> &str {
        self.window.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.window
            .pipe(ctx, thread, input)
            .map_err(|error| self.report(error))
    }

    fn has_drain(&self) -> bool {
        self.window.has_drain()
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.window
            .drain(ctx, thread)
            .map_err(|error| self.report(error))
    }
}

/// The columns a Window hands up.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HandedUp {
    /// Its input's and its results.
    Rows,
    /// Its results: the host has its input's rows.
    Results,
}

/// The columns that a Window reads besides its input's.
struct Computed<'a> {
    ctx: &'a crate::StmtContext,
    /// The types of its input's columns, native and bound.
    native: &'a [FieldType],
    input: &'a [LogicalField<'a>],
    logical: LogicalSchema<'a>,
    columns: Vec<ComputedColumn>,
    /// The condition of a constant that TiForth has no value for.
    raised: &'a RefCell<Option<ExecError>>,
}

/// A column a Window reads.
struct Slot {
    slot: usize,
    sql_type: SqlType,
    native: FieldType,
}

/// An argument of a function.
enum Read {
    Constant(Option<u64>),
    Column(Slot),
}

impl Read {
    fn argument(&self) -> WindowArgument<'_> {
        match self {
            Self::Constant(value) => WindowArgument::Constant(*value),
            Self::Column(column) => WindowArgument::Column {
                slot: column.slot,
                sql_type: column.sql_type,
                declared: wire(&column.native),
            },
        }
    }
}

impl Slot {
    fn key(&self) -> PartitionKey {
        PartitionKey {
            slot: self.slot,
            sql_type: self.sql_type,
        }
    }
}

impl Computed<'_> {
    /// The input column `column`.
    fn input(&self, column: &Column) -> Option<Slot> {
        let slot = usize::try_from(column.index).ok()?;
        Some(Slot {
            slot,
            sql_type: self.input.get(slot)?.sql_type,
            native: self.native.get(slot)?.clone(),
        })
    }

    /// The column of the values of `expression`: an input column, or one
    /// computed.
    fn column(&mut self, expression: &Expression) -> Option<Slot> {
        if let Expression::Column(column) = expression {
            return self.input(column).or_impossible("window.argument_slot");
        }
        let native = expression.static_type()?.clone();
        Some(self.computed(self.bound(expression)?, native))
    }

    /// The column of the argument `expression` of a function whose results are
    /// of the type `result`. A FLOAT constant is a double until a FLOAT column
    /// stores it.
    fn argument(&mut self, expression: &Expression, result: &FieldType) -> Option<Slot> {
        if matches!(expression, Expression::Column(_)) || result.code() != FieldTypeCode::Float {
            return self.column(expression);
        }
        let value = stored(self.bound(expression)?, &wire(result))
            .ok()
            .or_decline_as("R46", "window.expression")?;
        Some(self.computed(value, expression.static_type()?.clone()))
    }

    /// The computed column `expression` of the type `native`.
    fn computed(&mut self, expression: BoundExpression, native: FieldType) -> Slot {
        let sql_type = expression.result_type().sql_type;
        self.columns.push(ComputedColumn {
            name: "window value".into(),
            expression,
        });
        Slot {
            slot: self.input.len() + self.columns.len() - 1,
            sql_type,
            native,
        }
    }

    fn bound(&self, expression: &Expression) -> Option<BoundExpression> {
        let mut expressions = [expression.clone()];
        expressions[0].detach_parameter_markers();
        let options = AttachOptions {
            functions: Some(&super::tiforth_sql_projection::tiforth_sql_functions::FUNCTIONS),
            ..AttachOptions::default()
        };
        let attached = tiforth_binding::attach(&mut expressions, self.logical, options);
        if let Err(tiforth_binding::Refusal::Constant(_, error)) = &attached {
            if let Ok(error) = super::tiforth_routes::condition(error) {
                *self.raised.borrow_mut() = Some(error);
                return None;
            }
        }
        let (mut bound, _) = attached.or_decline_as("R46", "window.expression")?;
        bound.pop().map(tiforth_binding::untyped_cell)
    }

    /// `expression` as the type `ty`.
    fn converted(&self, expression: &Expression, ty: &FieldType) -> Option<Expression> {
        let own = expression.static_type().and_then(field_type);
        if let (Some(own), Some(result)) = (own, field_type(ty)) {
            if stored_alike(own.kind, result.kind) {
                return Some(expression.clone());
            }
        }
        let is_time = |ty: SqlType| {
            matches!(
                ty.kind,
                SqlKind::DateTime { .. } | SqlKind::Timestamp { .. }
            )
        };
        if let (Expression::Constant(constant), true) =
            (expression, field_type(ty).is_some_and(is_time))
        {
            // Go hands up a constant time as it is: a DATE has no time of day
            // where the result is a DATETIME.
            if let time @ Datum::Time(_) = constant.eval_in(self.ctx).ok()? {
                let constant = tidb_expr::constant::Constant::new(time, ty.clone());
                return Some(Expression::Constant(constant));
            }
        }
        let mut ty = ty.clone();
        if ty.code() == FieldTypeCode::String {
            // Go leaves a BINARY(5) result without the zeros of a cast.
            ty.set_code(FieldTypeCode::VarString);
        }
        let build = tidb_expr::wrap_cast::ColumnsBuildContext(self.ctx);
        tidb_expr::builtin_cast::build_cast_function(&build, expression.clone(), ty)
            .or_decline_as("R46", "window.expression")
    }

    /// The digits of the constant DECIMAL `expression`, and how many of them are
    /// fraction digits.
    fn digits(&self, expression: &Expression) -> Option<(i256, u8)> {
        let Expression::Constant(constant) = expression else {
            return None;
        };
        match constant.eval_in(self.ctx).ok()? {
            Datum::Decimal(value) => coefficient(&value.to_string()),
            _ => None,
        }
    }

    /// The arguments of a LEAD or LAG whose results are of the type `ty`: its
    /// value and its default are both that type. TiForth copies the cells of
    /// the two, so both have one layout. The ones that keep digits of their own
    /// come bound too.
    fn offset_arguments(
        &self,
        args: &[Expression],
        ty: &FieldType,
    ) -> Option<(Vec<Expression>, [Option<BoundExpression>; 3])> {
        let mut args = args.to_vec();
        if let Some(default) = args.get_mut(2) {
            *default = lead_lag_default(self.ctx, default, ty);
        }
        let is_decimal = ty.eval_type() == tidb_datatype::EvalType::Decimal;
        let digits = [0, 1, 2].map(|at| match (at, args.get(at)) {
            (0 | 2, Some(argument)) if is_decimal => self.digits(argument),
            _ => None,
        });
        let scale = |digits: &(i256, u8)| i64::from(digits.1);
        if digits
            .iter()
            .flatten()
            .any(|own| scale(own) != ty.decimal())
        {
            return self.with_own_digits(args, digits, ty);
        }
        for at in [0, 2] {
            if let Some(argument) = args.get_mut(at) {
                *argument = self.converted(argument, ty)?;
            }
        }
        let mut words = [const { None }; 3];
        if let ([value, _, default], true) = (&args[..], is_decimal) {
            let values = [(0, self.bound(value)?), (2, self.bound(default)?)];
            if values[0].1.physical_layout() != values[1].1.physical_layout() {
                for (at, value) in values {
                    if value.physical_layout() == PhysicalLayout::Default {
                        let value = value.in_decimal_words().ok();
                        words[at] = Some(value.or_decline_as("R46", "window.expression")?);
                    }
                }
            }
        }
        Some((args, words))
    }

    /// [`Self::offset_arguments`] with the constants of `digits`, one of which
    /// has other fraction digits than the type: Go hands up the 1 of LAG(1)
    /// where the result is a DECIMAL(20,4).
    fn with_own_digits(
        &self,
        mut args: Vec<Expression>,
        digits: [Option<(i256, u8)>; 3],
        ty: &FieldType,
    ) -> Option<(Vec<Expression>, [Option<BoundExpression>; 3])> {
        let sql_type = field_type(ty)?;
        let mut layout = DecimalIntermediateLayout::Words;
        let mut bound = [const { None }; 3];
        for at in [0, 2] {
            if let (Some(argument), None) = (args.get_mut(at), digits[at]) {
                *argument = self.converted(argument, ty)?;
                let value = self.bound(argument)?;
                match value.physical_layout() {
                    PhysicalLayout::DecimalIntermediate(own) => layout = own,
                    PhysicalLayout::Default => {
                        let value = value.in_decimal_words().ok();
                        bound[at] = Some(value.or_decline_as("R46", "window.expression")?);
                    }
                }
            }
        }
        for (bound, digits) in bound.iter_mut().zip(digits) {
            let Some((coefficient, scale)) = digits else {
                continue;
            };
            let value = DecimalIntermediate::from_coefficient(coefficient, scale, layout);
            let value = Scalar::DecimalIntermediate(value.ok()?);
            *bound = Some(BoundExpression::literal(sql_type, value).ok()?);
        }
        Some((args, bound))
    }

    /// The bounds of the RANGE frame `frame`, ordered by `order_by`: offsets
    /// of its key where TiForth has the arithmetic Go's `plus` or `minus`
    /// does, and else columns computed before it.
    fn range_bounds(
        &mut self,
        frame: &WindowFrame,
        order_by: &[Column],
    ) -> Option<(RangeBounds, BoundOperands)> {
        let mut edges = Vec::new();
        for edge in [&frame.start, &frame.end] {
            let offset = |e: &&FrameBound| !e.unbounded && e.bound_type != BoundType::CurrentRow;
            let mut edge = edge.as_ref().filter(offset).cloned();
            if let Some(edge) = &mut edge {
                edge.update_compare_cols(self.ctx, order_by)
                    .or_impossible("window.range_bound")?;
            }
            edges.push(edge);
        }
        let offsets: Option<Vec<_>> = edges.iter().flatten().map(|e| self.offset(e)).collect();
        if let Some(offsets) = offsets.filter(|offsets| !offsets.is_empty()) {
            let mut offsets = offsets.into_iter();
            let mut bounds = [None; 2];
            let mut operands = BoundOperands::default();
            for (at, _) in edges.iter().enumerate().filter(|(_, edge)| edge.is_some()) {
                let (offset, texts) = offsets.next()?;
                bounds[at] = Some(offset);
                operands[at] = Some(texts);
            }
            return Some((RangeBounds::Offsets(bounds), operands));
        }
        let mut bounds = [None; 2];
        for (bound, edge) in bounds.iter_mut().zip(&edges) {
            let Some(edge) = edge else { continue };
            let ([key], [value]) = (&*edge.compare_cols, &*edge.calc_funcs) else {
                return None.or_impossible("window.range_bound");
            };
            // A BIT cell is bytes. Its bound is an integer.
            let key = match key.static_type().map(FieldType::code) {
                Some(FieldTypeCode::Bit) => {
                    let mut integer = FieldType::new(FieldTypeCode::LongLong);
                    integer.add_flags(tidb_datatype::FieldTypeFlags::UNSIGNED);
                    self.converted(key, &integer)?
                }
                _ => key.clone(),
            };
            *bound = Some(RangeBoundColumns {
                key: self.column(&key)?.key(),
                bound: self.column(value)?.key(),
            });
        }
        Some((RangeBounds::Columns(bounds), BoundOperands::default()))
    }

    /// The offset of `edge`, whose bound Go computes as the `plus` or `minus`
    /// of the ORDER BY column and a constant (`buildWindowFunctionFrameBound`),
    /// and the texts of the two operands. `None` for another bound, and for
    /// a constant or a key of another type.
    fn offset(&self, edge: &FrameBound) -> Option<(RangeOffset, [String; 2])> {
        use tidb_datatype::EvalType;
        let ([Expression::Column(_)], [Expression::ScalarFunction(call)]) =
            (&*edge.compare_cols, &*edge.calc_funcs)
        else {
            return None;
        };
        let op = match call.func_name.lowercase() {
            "plus" => RangeOffsetOp::Add,
            "minus" => RangeOffsetOp::Sub,
            _ => return None,
        };
        let [Expression::Column(key), Expression::Constant(constant)] = &*call.args else {
            return None;
        };
        let key = self.input(key)?.native;
        if key.code() == FieldTypeCode::Bit {
            return None;
        }
        let result = call.ret_type.as_ref()?;
        // A parameter's or a deferred constant's is this execution's value.
        let value = constant.eval_in(self.ctx).ok()?;
        let value = match (key.eval_type(), result.eval_type()) {
            (EvalType::Int, EvalType::Int) if key.is_unsigned() => {
                if !result.is_unsigned() && op == RangeOffsetOp::Add {
                    return None;
                }
                RangeOffsetValue::Unsigned(match value {
                    Datum::Int(value) => u64::try_from(value).ok()?,
                    Datum::UInt(value) => value,
                    _ => return None,
                })
            }
            (EvalType::Int, EvalType::Int) => match value {
                Datum::Int(value) if value >= 0 && !result.is_unsigned() => {
                    RangeOffsetValue::Signed(value)
                }
                _ => return None,
            },
            (EvalType::Real, EvalType::Real) => RangeOffsetValue::Double(match value {
                Datum::Real(value) | Datum::Float32(value) => value,
                Datum::Int(value) => value as f64,
                Datum::UInt(value) => value as f64,
                Datum::Decimal(value) => value.to_string().parse().ok()?,
                _ => return None,
            }),
            (EvalType::Decimal, EvalType::Decimal) => {
                let text = match value {
                    Datum::Decimal(value) => value.to_string(),
                    Datum::Int(value) => value.to_string(),
                    Datum::UInt(value) => value.to_string(),
                    _ => return None,
                };
                let (value, scale) = coefficient(&text)?;
                RangeOffsetValue::Decimal { value, scale }
            }
            _ => return None,
        };
        let text = |operand: &Expression| {
            tidb_expr::explain::physical_expression_text_with_columns(
                self.ctx,
                operand,
                &[],
                tidb_expr::explain::ExpressionTextStyle::StringWithCtx(
                    tidb_expr::explain::RedactionMode::Disabled,
                ),
            )
        };
        let operands = [text(&call.args[0])?, text(&call.args[1])?];
        let offset = RangeOffset { op, value };
        let sql_mode = self.ctx.sql_mode().0 as u64;
        Some((offset.with_statement_sql_mode(sql_mode), operands))
    }
}

/// The digits of the decimal number `text`, and how many of them follow its
/// point.
fn coefficient(text: &str) -> Option<(i256, u8)> {
    let (integer, fraction) = text.split_once('.').unwrap_or((text, ""));
    let digits = i256::from_string(&format!("{integer}{fraction}"))?;
    Some((digits, u8::try_from(fraction.len()).ok()?))
}

/// Whether the argument at `at` of `function` chooses what it does, and is no
/// value of a row.
fn is_choice(function: &str, at: usize) -> bool {
    matches!(
        (function, at),
        ("ntile", 0) | ("nth_value" | "lead" | "lag", 1)
    )
}

/// A Window's binding, and what a segment's cut has to know of it.
pub(super) struct Bound {
    pub(super) stage: StageWindow,
    /// What it hands the member above.
    pub(super) above: MemberOutput,
    /// How the DECIMAL cells of each column it hands up are written.
    pub(super) cells: Box<[DecimalWrite]>,
}

/// Binds the Window `plan` over the rows its child hands it: `input`, of the
/// native types `native`. `output` are the names and types of its results.
/// `None`, noted why, where it stays native.
///
/// # Errors
///
/// The condition of a constant that TiForth has no value for.
pub(super) fn bind(
    plan: &WindowPlan,
    output: &[(String, FieldType)],
    input: &MemberOutput,
    native: &[FieldType],
    handed: HandedUp,
    ctx: &crate::StmtContext,
) -> Result<Option<Bound>, ExecError> {
    let raised = RefCell::new(None);
    let bound = bind_or_raise(plan, output, input, native, handed, ctx, &raised);
    raised.into_inner().map_or(Ok(bound), Err)
}

/// [`bind`], which leaves the condition of a constant in `raised`.
fn bind_or_raise(
    plan: &WindowPlan,
    output: &[(String, FieldType)],
    input: &MemberOutput,
    native: &[FieldType],
    handed: HandedUp,
    ctx: &crate::StmtContext,
    raised: &RefCell<Option<ExecError>>,
) -> Option<Bound> {
    let fields = input.logical_fields();
    let logical = LogicalSchema::new(&fields)
        .and_then(|schema| schema.with_layouts(input.layouts()))
        .ok()
        .or_decline_as("R24", "input.field_type")?;
    let settings = Settings::of(ctx);
    let mut computed = Computed {
        ctx,
        native,
        input: &fields,
        logical,
        columns: Vec::new(),
        raised,
    };
    let key = |computed: &Computed<'_>, column: &Column| {
        let slot = computed.input(column).or_impossible("window.key_slot")?;
        Some(slot.key())
    };
    let partition_keys = plan
        .partition_by
        .iter()
        .map(|item| match item {
            Expression::Column(column) => key(&computed, column),
            _ => None.or_impossible("window.partition_not_column"),
        })
        .collect::<Option<Vec<_>>>()?;
    let order_keys = plan
        .order_by
        .iter()
        .map(|(column, _)| key(&computed, column))
        .collect::<Option<Vec<_>>>()?;
    let context = WindowContext {
        division_increment: settings.division_increment,
        high_precision: settings.high_precision,
        hash: tidb_executor_aggfuncs::approx_count_distinct::value_hash,
        rejected: RejectedValueText {
            enum_or_set: describe_enum_or_set,
            vector: describe_vector,
        },
    };
    if plan.window_func_descs.len() != output.len() {
        return None.or_impossible("window.output_fields");
    }
    let mut functions = Vec::with_capacity(output.len());
    let passed = input.computed().iter().map(|&computed| match computed {
        true => DecimalWrite::Computed,
        false => DecimalWrite::Original,
    });
    let mut cells: Vec<DecimalWrite> = match handed {
        HandedUp::Rows => passed.collect(),
        HandedUp::Results => Vec::new(),
    };
    for (descriptor, (name, ty)) in plan.window_func_descs.iter().zip(output) {
        let function = descriptor.base.name.as_str();
        let (arguments, mut decimals) = match function {
            "lead" | "lag" => computed.offset_arguments(&descriptor.base.args, ty)?,
            _ => (descriptor.base.args.to_vec(), Default::default()),
        };
        let mut read = Vec::with_capacity(arguments.len());
        for (at, argument) in arguments.iter().enumerate() {
            let constant = matches!(argument, Expression::Constant(_));
            let choice = is_choice(function, at);
            if choice || (constant && function == "count") {
                let value = tidb_expr::expr_util::get_uint64_from_constant(argument, ctx);
                if choice {
                    // The planner refuses one it cannot read, but a cached
                    // plan's execution can give it. Native then reads 0.
                    let (value, _) = value.unwrap_or_default();
                    read.push(Read::Constant(match function {
                        "lead" | "lag" => Some(value),
                        // NTILE of 0 buckets and NTH_VALUE of row 0 are NULL.
                        _ => (value > 0).then_some(value),
                    }));
                    continue;
                }
                // COUNT of any other constant counts its column.
                if let Some((value, false)) = value {
                    read.push(Read::Constant(Some(value)));
                    continue;
                }
            }
            let decimal = decimals.get_mut(at).and_then(Option::take);
            let as_double =
                |ty: &FieldType| matches!(ty.code(), FieldTypeCode::Float | FieldTypeCode::Null);
            read.push(Read::Column(match decimal {
                Some(decimal) => computed.computed(decimal, ty.clone()),
                // Go reads a FLOAT as a double. The planner puts no cast over
                // a column of the type NULL, and Go then fails to read it
                // (`index out of range`): it is converted as `m + 0` is.
                None if ty.code() == FieldTypeCode::Double
                    && argument.static_type().is_some_and(as_double) =>
                {
                    let argument = computed.converted(argument, ty)?;
                    computed.column(&argument)?
                }
                None if matches!(argument, Expression::Column(_))
                    && untyped(argument)
                    && reads_null(function, at) =>
                {
                    let null = tidb_expr::constant::Constant::new(Datum::Null, ty.clone());
                    computed.column(&Expression::Constant(null))?
                }
                None => computed.argument(argument, ty)?,
            }));
        }
        let arguments: Vec<_> = read.iter().map(Read::argument).collect();
        let tp = ExprTypeId::from_raw(descriptor.base.get_tipb_expr(true) as i32);
        let call = window_call(tp, &arguments, &wire(ty), &context)
            .ok()
            .or_decline_as("R46", "window.function_signature")?;
        cells.push(match (&call, read.first()) {
            // An input cell, as it was read or computed.
            (WindowCall::Pick { .. }, Some(Read::Column(value))) => {
                match input.computed().get(value.slot) {
                    Some(false) => DecimalWrite::Original,
                    _ => DecimalWrite::Computed,
                }
            }
            _ => rounded(function, ty),
        });
        functions.push((call, name.clone()));
    }
    let order_by: Vec<Column> = plan.order_by.iter().map(|(c, _)| c.clone()).collect();
    let direction = plan.order_by.first().map(|(_, descending)| *descending);
    let wire_frame = plan.frame.as_ref().map(|frame| WireFrame {
        kind: match frame.frame_type {
            FrameType::Rows => WireFrameKind::Rows,
            _ => WireFrameKind::Range,
        },
        start: frame.start.as_ref().map(wire_edge),
        end: frame.end.as_ref().map(wire_edge),
    });
    let range = plan
        .frame
        .as_ref()
        .filter(|frame| frame.frame_type == FrameType::Ranges && !order_by.is_empty());
    let (range_bounds, operands) = match range {
        Some(frame) => computed.range_bounds(frame, &order_by)?,
        None => Default::default(),
    };
    let window = Window {
        partition_keys,
        order_keys,
        frame: frame_geometry(wire_frame.as_ref(), direction),
        mode: match settings.pipelined {
            true => FrameMode::Pipelined,
            false => FrameMode::Ordinary,
        },
        range_bounds,
        functions,
    };
    let columns = computed.columns;
    let mut stage = StageWindow {
        window,
        operands: operands.into(),
        input: input.clone(),
        schema: input.page_schema()?,
        computed: columns.into(),
        output_schema: input.page_schema()?,
        page_rows: NonZeroUsize::MIN,
        config: ExpressionConfig::default(),
        handed,
        error: Default::default(),
    };
    let memory = tidb_tiforth_statement::bind_page(&ctx.statement_memory())
        .or_impossible("window.memory")?;
    let (_, output_schema) = stage
        .bind_pipes(memory, NonZeroUsize::MIN)
        .or_decline_as("R46", "window.binding")?;
    stage.output_schema = output_schema;
    let results = MemberOutput::of_types(output)?;
    let above = match handed {
        HandedUp::Rows => input.with(&results),
        HandedUp::Results => results,
    };
    above
        .reads(&stage.output_schema)
        .then_some(())
        .or_impossible("window.result_type")?;
    Some(Bound {
        stage,
        above,
        cells: cells.into(),
    })
}

/// Whether a LEAD or LAG hands up the cells of an argument of the type
/// `argument` as its results of the type `result`. The merged type of two equal
/// integers is one wider to display.
fn stored_alike(argument: SqlKind, result: SqlKind) -> bool {
    use SqlKind::{Binary, Signed, Unsigned, Year};
    let bits = |kind| match kind {
        Signed { original_bits, .. } | Unsigned { original_bits, .. } => original_bits,
        _ => 0,
    };
    let same_kind = std::mem::discriminant(&argument) == std::mem::discriminant(&result);
    argument == result
        || matches!(
            argument,
            Binary(_) | Year { .. } | Signed { .. } | Unsigned { .. }
        ) && same_kind
            && bits(argument) == bits(result)
}

/// How the native `function` writes a result of the type `ty`: SUM, AVG, MAX
/// and MIN round a DECIMAL to its scale.
fn rounded(function: &str, ty: &FieldType) -> DecimalWrite {
    match (function, ty.decimal()) {
        ("sum" | "avg" | "max" | "min", -1) => {
            DecimalWrite::Rounded(tidb_mysql::consts::MaxDecimalScale as i32)
        }
        ("sum" | "avg" | "max" | "min", scale) => DecimalWrite::Rounded(scale as i32),
        _ => DecimalWrite::Computed,
    }
}

fn wire_edge(edge: &FrameBound) -> WireFrameBound {
    WireFrameBound {
        kind: match edge.bound_type {
            BoundType::Preceding => WireBoundKind::Preceding,
            BoundType::CurrentRow => WireBoundKind::CurrentRow,
            BoundType::Following => WireBoundKind::Following,
        },
        unbounded: edge.unbounded,
        offset: edge.num,
    }
}

impl StageWindow {
    /// It for an execution of `ctx`'s statement, in result pages of at most
    /// `page_rows` rows.
    pub(super) fn of_execution(
        mut self,
        page_rows: NonZeroUsize,
        ctx: &crate::StmtContext,
    ) -> Result<Self, ExecError> {
        self.page_rows = page_rows;
        self.error = Default::default();
        if !self.computed.is_empty() {
            self.config = ExpressionConfig::default()
                .context(statement_context(ctx)?)
                .diagnostics(condition_reporter(ctx, &self.error));
        }
        Ok(self)
    }

    /// Of its input's pages.
    pub(super) fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub(super) fn output_schema(&self) -> &SchemaRef {
        &self.output_schema
    }

    /// Where its computed columns and its bounds report the error a run fails
    /// with.
    pub(super) fn failure(&self) -> MemberFailure {
        MemberFailure::new(self.error.clone())
    }

    /// The pipes of one opening, which charge `memory`. Each of `tasks` tasks
    /// reads whole partitions.
    pub(super) fn pipes(
        &self,
        memory: HostMemory,
        tasks: NonZeroUsize,
    ) -> Result<Vec<SharedPipeOp<TiForthTypes>>, ArrowError> {
        self.bind_pipes(memory, tasks).map(|(pipes, _)| pipes)
    }

    fn bind_pipes(
        &self,
        memory: HostMemory,
        tasks: NonZeroUsize,
    ) -> Result<(Vec<SharedPipeOp<TiForthTypes>>, SchemaRef), ArrowError> {
        let invalid = |error: &dyn std::fmt::Debug| {
            ArrowError::SchemaError(format!("a Window's input: {error:?}"))
        };
        let mut fields = self.input.logical_fields();
        let mut layouts = self.input.layouts().to_vec();
        // No layouts at all are the default ones.
        layouts.resize(fields.len(), Default::default());
        let inputs = fields.len();
        for ComputedColumn { name, expression } in &*self.computed {
            let ty = expression.result_type();
            fields.push(LogicalField {
                id: fields.len() as u64,
                name,
                sql_type: ty.sql_type,
                // As `ComputedColumns` declares it.
                nullable: ty.nullable || expression.may_report(),
            });
            layouts.push(expression.physical_layout());
        }
        let logical = |columns: usize| {
            LogicalSchema::new(&fields[..columns])
                .and_then(|schema| schema.with_layouts(&layouts[..columns]))
                .map_err(|error| invalid(&error))
        };
        let mut pipes: Vec<SharedPipeOp<TiForthTypes>> = Vec::new();
        let mut schema = self.schema.clone();
        let computed = match self.computed.is_empty() {
            true => None,
            false => Some(
                ComputedColumns::bind(
                    &self.schema,
                    logical(inputs)?,
                    &self.computed,
                    self.config.clone(),
                    tasks,
                    &[0],
                    memory.clone(),
                )
                .map_err(|error| invalid(&error))?,
            ),
        };
        if let Some(computed) = &computed {
            schema = computed.output_schema().clone();
            pipes.push(Arc::new(computed.clone()));
        }
        let windows = self.window.pipes::<TiForthTypes>(
            schema.clone(),
            WindowPipes {
                output_page_rows: self.page_rows,
                dop: tasks,
                input_ids: &[0],
                memory,
                logical: Some(logical(fields.len())?),
                computed: computed.as_ref(),
            },
        )?;
        for window in windows {
            schema = window.output_schema().clone();
            let window: SharedPipeOp<TiForthTypes> = Arc::new(window);
            pipes.push(match self.operands.iter().any(Option::is_some) {
                true => Arc::new(BoundErrors {
                    window,
                    operands: self.operands.clone(),
                    error: self.error.clone(),
                }),
                false => window,
            });
        }
        let kept = match self.handed {
            HandedUp::Rows => inputs,
            HandedUp::Results => 0,
        };
        if fields.len() > kept {
            let results = fields.len()..schema.fields().len();
            let columns: Vec<usize> = (0..kept).chain(results).collect();
            schema = Arc::new(schema.project(&columns)?);
            pipes.push(Arc::new(SlotProjection::<TiForthTypes>::select(
                columns.into(),
            )));
        }
        Ok((pipes, schema))
    }
}

/// The Window `plan`, its columns resolved against its child's output `child`.
pub(super) fn resolved(plan: &PhysicalPlan, child: &Schema) -> Result<WindowPlan, DriverError> {
    match plan {
        PhysicalPlan::Window(window) => super::resolve_window_plan(window, child),
        _ => Err(ExecError::internal("a TiForth Window's plan is another operator").into()),
    }
}

/// The columns of its child that the Window `plan` hands up, and the names and
/// types of its results, which follow them.
pub(super) fn handed_up(
    plan: &PhysicalPlan,
) -> Result<(Vec<usize>, Vec<(String, FieldType)>), DriverError> {
    let PhysicalPlan::Window(window) = plan else {
        return Err(ExecError::internal("a TiForth Window's plan is another operator").into());
    };
    let columns = &plan_schema(plan)?.columns;
    let width = columns.len().checked_sub(window.window_func_descs.len());
    let (passed, results) = columns.split_at(
        width.ok_or_else(|| ExecError::internal("a Window without a column for each result"))?,
    );
    let passed = passed
        .iter()
        .map(|column| usize::try_from(column.index))
        .collect::<Result<_, _>>()
        .map_err(|_| ExecError::internal("a Window's column has no child index"))?;
    let results = results
        .iter()
        .map(|column| {
            Some((
                column.orig_name.to_string(),
                column.ret_type.as_deref()?.clone(),
            ))
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| ExecError::internal("a Window's result has no type"))?;
    Ok((passed, results))
}

/// A Window bound over its native child's rows, for every execution of its
/// plan.
pub(super) struct PlannedWindow {
    alone: Alone,
    /// It as a stage below other members of its segment; `None` where TiForth
    /// cannot declare every column of its child.
    stage: Option<PlannedStage>,
}

/// A Window that is a segment of its own.
#[derive(Clone)]
struct Alone {
    /// The child columns it reads.
    columns: KeyColumns,
    stage: StageWindow,
    /// The child columns it hands up, before its results. Not all of them
    /// where a rule left it a schema without one that only it reads.
    passed: Box<[usize]>,
    /// Of its results, as the host receives them.
    declared: SchemaRef,
    cells: Box<[DecimalWrite]>,
}

/// Whether `passed` are all `width` columns of a Window's child, in order.
pub(super) fn hands_up_all(passed: &[usize], width: usize) -> bool {
    passed.iter().copied().eq(0..width)
}

impl PlannedWindow {
    pub(super) fn stage(&self) -> Option<&PlannedStage> {
        self.stage.as_ref()
    }
}

impl std::fmt::Debug for PlannedWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlannedWindow")
            .field("columns", &self.alone.columns.slots)
            .field("results", &self.alone.declared)
            .finish()
    }
}

/// Binds the Window `plan` over the rows of its native child, whose output is
/// `input`. `None`, noted why, where it stays native.
pub(super) fn plan(
    plan: &PhysicalPlan,
    input: &BaseExecutorV2,
    ctx: &crate::StmtContext,
) -> Result<Option<PlannedWindow>, DriverError> {
    let (schema, native) = (input.schema(), input.ret_field_types());
    let Some(alone) = Alone::bind(plan, input, ctx)? else {
        return Ok(None);
    };
    let stage = match MemberOutput::of_input(input) {
        Some(input) => plan_window(plan, schema, native, input, ctx)?,
        None => None,
    };
    Ok(Some(PlannedWindow { alone, stage }))
}

impl Alone {
    fn bind(
        plan: &PhysicalPlan,
        child: &BaseExecutorV2,
        ctx: &crate::StmtContext,
    ) -> Result<Option<Self>, DriverError> {
        let native = child.ret_field_types();
        let (passed, output) = handed_up(plan)?;
        let mut slots = columns_read(&resolved(plan, child.schema())?);
        if slots.is_empty() {
            // A page counts its rows by a column.
            let any = native.iter().position(|ty| field_type(ty).is_some());
            let Some(any) = any.or_decline_as("R24", "input.field_type") else {
                return Ok(None);
            };
            slots.push(any);
        }
        let columns = child.of_columns(&slots);
        let types = columns.ret_field_types().to_vec();
        let Some(input) = MemberOutput::of_input(&columns) else {
            return Ok(None);
        };
        let resolved = resolved(plan, columns.schema())?;
        let handed = HandedUp::Results;
        let Some(bound) = bind(&resolved, &output, &input, &types, handed, ctx)? else {
            return Ok(None);
        };
        let nullable = output.iter().map(|(_, ty)| tiforth_binding::nullable(ty));
        let declared = with_plan_nullability(bound.stage.output_schema(), nullable);
        Ok(Some(Self {
            columns: KeyColumns {
                slots,
                native: types,
                schema: bound.stage.schema().clone(),
            },
            stage: bound.stage,
            passed: passed.into(),
            declared: Arc::new(declared),
            cells: bound.cells,
        }))
    }
}

/// The columns of its child that `plan` reads, resolved against its output.
fn columns_read(plan: &WindowPlan) -> Vec<usize> {
    let arguments = (plan.window_func_descs.iter()).flat_map(|function| &function.base.args);
    let edges = plan
        .frame
        .iter()
        .flat_map(|frame| [&frame.start, &frame.end]);
    let bounds = edges.flatten().flat_map(|edge| &edge.calc_funcs);
    let expressions = plan.partition_by.iter().chain(arguments).chain(bounds);
    let mut slots: Vec<usize> = expressions
        .flat_map(tidb_expr::simple_expr::extract_columns)
        .chain(plan.order_by.iter().map(|(column, _)| column.clone()))
        .filter_map(|column| usize::try_from(column.index).ok())
        .collect();
    slots.sort_unstable();
    slots.dedup();
    slots
}

/// The executor of the Window `plan`, bound as `planned`, over `child`, its
/// built native input, for an execution of `ctx`'s statement. `chain_cut`:
/// why it did not join the segment below it, for its receipt.
pub(super) fn lower(
    plan: &PhysicalPlan,
    planned: &PlannedWindow,
    chain_cut: Option<&'static str>,
    child: Box<dyn Executor>,
    ctx: &crate::StmtContext,
    state: &mut ExecutorBuilder<'_>,
) -> Result<Box<dyn Executor>, DriverError> {
    let statement = ctx.statement_memory();
    let schema = super::tiforth_segments::executor_schema(plan)?;
    let meta = meta(ctx, plan, schema);
    let page_rows = NonZeroUsize::new(meta.max_chunk_size()).unwrap_or(NonZeroUsize::MIN);
    let mut alone = planned.alone.clone();
    alone.stage = alone.stage.of_execution(page_rows, ctx)?;
    let boundary = Arc::<Boundary>::default();
    let tracker = statement.operator_tracker(i64::from(plan.id()));
    let exec = SqlWindowExec {
        rows: ChunkColumns::new(
            child.ret_field_types().to_vec(),
            &statement,
            tracker.clone(),
        ),
        meta,
        id: plan.id(),
        child,
        alone,
        checked: OutputCheck::default(),
        run: SerialRun::new("statement window", &statement),
        pages: VecDeque::new(),
        memory: None,
        tracker,
        statement: statement.clone(),
        boundary: boundary.clone(),
    };
    let executor = RouteStats::default()
        .boundary(state, &statement, plan.id(), &boundary)
        .wrap(Box::new(exec));
    state.tiforth.decisions.delegated(plan, &[]);
    if let Some(cause) = chain_cut {
        state.tiforth.decisions.segment_cut(plan, cause);
    }
    Ok(state.meter(plan, executor))
}

struct SqlWindowExec {
    meta: BaseExecutorV2,
    id: i32,
    child: Box<dyn Executor>,
    alone: Alone,
    checked: OutputCheck,
    /// The child's rows, as the run holds them.
    rows: Arc<ChunkColumns>,
    run: SerialRun,
    /// The rows that no Next handed up yet of each input page read, the first
    /// page first.
    pages: VecDeque<usize>,
    /// This opening's.
    memory: Option<HostMemory>,
    tracker: Arc<Tracker>,
    statement: crate::StatementMemory,
    boundary: Arc<Boundary>,
}

impl SqlWindowExec {
    /// Drops what this opening holds.
    fn release(&mut self) {
        self.run.close();
        self.pages.clear();
        self.memory = None;
    }

    /// Counts `rows` rows more as handed up. Returns whether those are the last
    /// ones of an input page.
    fn handed(&mut self, mut rows: usize) -> bool {
        let mut ended = false;
        while let Some(page) = self.pages.front_mut() {
            if rows < *page {
                *page -= rows;
                break;
            }
            rows -= *page;
            self.pages.pop_front();
            ended = true;
        }
        ended
    }

    fn start(&mut self) -> Result<(), ArrowError> {
        let memory = tidb_tiforth_statement::bind_page_on(&self.statement, self.tracker.clone())
            .map_err(|error| ArrowError::MemoryError(error.to_string()))?;
        let pipes = self.alone.stage.pipes(memory.clone(), NonZeroUsize::MIN)?;
        self.run.open(Vec::new(), pipes, memory.clone());
        self.memory = Some(memory);
        Ok(())
    }

    fn failed(&self, error: ArrowError) -> ExecError {
        failed(self.alone.stage.failure(), &self.statement, error)
    }
}

/// What a Window reporting in `failure` fails with: a value its function does
/// not take, or a condition of its columns and bounds.
fn failed(
    failure: MemberFailure,
    statement: &crate::StatementMemory,
    error: ArrowError,
) -> ExecError {
    native_error(&error)
        .filter(|_| statement.check().is_ok())
        .unwrap_or_else(|| MemberFailure::of(&[failure], statement, error))
}

impl Executor for SqlWindowExec {
    fn agg_tree_input_empty(&self) -> bool {
        self.child.agg_tree_input_empty()
    }

    fn open(&mut self) -> Result<(), ExecError> {
        self.release();
        self.child.open()?;
        self.start().map_err(|error| self.failed(error))?;
        StageKind::Window.trace_opened(self.id);
        Ok(())
    }

    /// Hands up one page of its input, whatever rows `req` asks for, as the
    /// native WindowExec does. TiForth hands up the rows of a page in parts when
    /// the frames of its last ones reach into the next page.
    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        req.reset();
        let most = self.meta.max_chunk_size();
        loop {
            let memory = self
                .memory
                .as_ref()
                .ok_or_else(|| ExecError::internal("a TiForth Window is not open"))?;
            let (statement, boundary) = (&self.statement, &*self.boundary);
            let (columns, failure) = (&self.alone.columns, self.alone.stage.failure());
            let left = self.pages.front().map_or(most, |&rows| rows);
            let (child, pages) = (self.child.as_mut(), &mut self.pages);
            let taken = self.run.take_page(
                left,
                || {
                    let page = read(
                        child, columns, &self.rows, memory, statement, boundary, None,
                    )?;
                    pages.extend(page.as_ref().map(Batch::len));
                    Ok(page)
                },
                |error| failed(failure, statement, error),
            )?;
            let Some((page, range)) = taken else {
                return Ok(());
            };
            let [input] = page.host.sources() else {
                return Err(ExecError::internal("a Window's page without its rows"));
            };
            let rows = range.len();
            let input = input.slice(range.start, rows);
            let results = PageOutput::each(&self.alone.declared, &self.alone.cells)
                .after(self.alone.passed.len());
            boundary.convert_out(req, |req| {
                match hands_up_all(&self.alone.passed, self.child.ret_field_types().len()) {
                    true => append_runs(&input, req),
                    false => append_rows(&input, Some(&self.alone.passed), req),
                }
                let native = self.meta.ret_field_types();
                write_selection_page(&page.columns, range, results, native, req, &self.checked)
            })?;
            if self.handed(rows) {
                return Ok(());
            }
        }
    }

    fn close(&mut self) -> Result<(), ExecError> {
        self.release();
        self.child.close()
    }

    fn base(&self) -> &BaseExecutorV2 {
        &self.meta
    }
}
