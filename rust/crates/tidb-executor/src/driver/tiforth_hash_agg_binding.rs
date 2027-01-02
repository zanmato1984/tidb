//! Bind native HashAgg and StreamAgg descriptors to the common BP operators.

use super::super::tiforth_sql_projection as columns;
use super::*;
use crate::builder::tiforth::tiforth_routes;
use arrow_array::ArrayRef;
use arrow_schema::{ArrowError, SchemaRef};
use tidb_datatype::Datum;
use tidb_expr::tiforth_binding::{
    cell_type, column_declaration, field_type, input_value, nullable, InputType,
};
use tidb_expression_aggregation::AggDescError;
use tiforth_expression::ExecutionError;
use tiforth_functions::{
    aggregate::{AggregateCall, CutReport, GroupConcatArgument},
    scalar::{collect_arrow_with_layout, Scalar},
};
use tiforth_host_binding::{
    bind_aggregate, bind_approx_count_distinct, bind_approx_percentile, bind_group_concat,
    bind_json_aggregate, AggregateArgument, AggregateBinding, AggregateMode, ExprTypeId,
    RejectedValueText, WireAggregate, WireGroupConcat,
};
use tiforth_memory::HostMemory;
use tiforth_operator::{
    expression_program::ProgramError,
    hash_agg::{HashAgg, HashAggColumn, HashAggOutput, HashAggPlan, HashAggShape},
    ordered_agg::{OrderedAgg, OrderedAggPlan},
    scalar_agg::{ScalarAgg, ScalarAggEmptyInput, ScalarAggPlan},
};
use tiforth_types::{LogicalField, LogicalSchema, SqlKind, SqlType};

/// The most groups one ordered result page holds. A `LIMIT` above can be
/// satisfied by the first page, and every further group of that page has been
/// evaluated for nothing, warnings included
/// (docs/requirements.md, ordered aggregation), so it stays small.
const ORDERED_PAGE_ROWS: NonZeroUsize = NonZeroUsize::new(32).unwrap();

/// How the DECIMAL columns of a stage's result are written.
#[derive(Clone)]
pub(in crate::builder::tiforth) enum StageDecimals {
    /// An aggregate's: the output positions and scales rounded only when
    /// writing the result Chunk.
    Rounded(Box<[(usize, i32)]>),
    /// A Sort's or a TopN's, which hands its input's cells on: whether a member below
    /// computed each column.
    Passed(Box<[bool]>),
    /// A Window's, which hands its input's cells on too: how each column is
    /// written.
    Each(Box<[columns::DecimalWrite]>),
}

impl StageDecimals {
    pub(in crate::builder::tiforth) fn page_output<'a>(
        &'a self,
        schema: &'a SchemaRef,
    ) -> columns::PageOutput<'a> {
        match self {
            Self::Rounded(scales) => columns::PageOutput::aggregate(schema, scales),
            Self::Passed(computed) => columns::PageOutput::passed(schema, computed),
            Self::Each(cells) => columns::PageOutput::each(schema, cells),
        }
    }
}

/// An aggregate, a Sort, a TopN or a Window, bound for its plan.
#[derive(Clone)]
pub(super) struct TypedAggregate {
    pub(super) bound: product::BoundStage,
    /// It on one task, where `bound` is of several and splits its rows among
    /// them.
    pub(super) one_task: Option<product::BoundStage>,
    /// The input schema native chunks convert under and the aggregate
    /// binds: every field nullable (`input_fields_from`), so a page takes
    /// each column's NULLs from the chunk
    /// (`tiforth_sql_projection::input_page`).
    pub(super) schema: SchemaRef,
    pub(super) native: Arc<[FieldType]>,
    /// The result schema the host receives, with the plan's nullability of
    /// each output (docs/requirements.md#declared-not-null-at-host-receipt).
    pub(super) declared_output: SchemaRef,
    pub(super) decimals: StageDecimals,
    /// The arguments and grouping keys that are no input column. The
    /// aggregate binds them as the columns after `schema`'s.
    pub(super) values: Option<InputValues>,
}

/// The operator of a stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::builder::tiforth) enum StageKind {
    HashAgg,
    /// Its child's rows come group by group, and it hands up groups while it
    /// reads.
    StreamAgg,
    Sort,
    TopN,
    /// Its child's rows come partition by partition, and it hands up rows
    /// while it reads.
    Window,
}

impl StageKind {
    pub(in crate::builder::tiforth) fn name(self) -> &'static str {
        match self {
            Self::HashAgg => "HashAgg",
            Self::StreamAgg => "StreamAgg",
            Self::Sort => "Sort",
            Self::TopN => "TopN",
            Self::Window => "Window",
        }
    }

    /// Whether it is a Sort or a TopN, whose rows are its input's.
    pub(in crate::builder::tiforth) fn is_order(self) -> bool {
        matches!(self, Self::Sort | Self::TopN)
    }

    pub(in crate::builder::tiforth) fn is_aggregate(self) -> bool {
        matches!(self, Self::HashAgg | Self::StreamAgg)
    }

    /// Whether it hands up rows while it reads.
    pub(in crate::builder::tiforth) fn is_stream(self) -> bool {
        matches!(self, Self::StreamAgg | Self::Window)
    }

    /// Traces an opening of the Sort, TopN or Window with plan id `id`.
    pub(in crate::builder::tiforth) fn trace_opened(self, id: i32) {
        sql_proof_trace!("TiForth SQL {} opened {}={id}", self.name(), self.label());
    }

    /// What names its plan id in a trace.
    pub(in crate::builder::tiforth) fn label(self) -> &'static str {
        match self {
            Self::HashAgg | Self::StreamAgg => "aggregate",
            Self::Sort => "sort",
            Self::TopN => "topn",
            Self::Window => "window",
        }
    }
}

/// The aggregate functions and grouping keys as the plan holds them: its
/// parameters keep their markers, and its correlated columns the cells of the
/// execution, or of the Apply worker, the plan is of.
#[derive(Clone, Copy)]
pub(super) struct Planned<'a> {
    pub(super) calls: &'a [AggFuncDesc],
    pub(super) groups: &'a [Expression],
    pub(super) kind: StageKind,
}

impl<'a> Planned<'a> {
    /// The HashAgg, StreamAgg, Sort, TopN or Window `plan`; only an
    /// aggregate has functions and grouping keys here.
    pub(super) fn of(plan: &'a PhysicalPlan) -> Result<Self, DriverError> {
        let (calls, groups, kind) = match plan {
            PhysicalPlan::HashAgg(agg) => {
                (&*agg.agg_funcs, &*agg.group_by_items, StageKind::HashAgg)
            }
            PhysicalPlan::StreamAgg(agg) => {
                (&*agg.agg_funcs, &*agg.group_by_items, StageKind::StreamAgg)
            }
            PhysicalPlan::Sort(_) => (&[][..], &[][..], StageKind::Sort),
            PhysicalPlan::TopN(_) => (&[][..], &[][..], StageKind::TopN),
            PhysicalPlan::Window(_) => (&[][..], &[][..], StageKind::Window),
            _ => {
                let text = "a TiForth segment stage is no aggregate, Sort, TopN or Window";
                return Err(crate::ExecError::internal(text).into());
            }
        };
        Ok(Self {
            calls,
            groups,
            kind,
        })
    }

    fn at(self, place: Place) -> &'a Expression {
        match place {
            Place::Argument { call, index } => &self.calls[call].base.args[index],
            Place::Group(at) => &self.groups[at],
        }
    }
}

/// Why an aggregate does not bind.
enum Unbound {
    /// TiForth does not read or return one of its types yet, for the cause
    /// the check noted. The aggregate runs natively.
    Gap,
    /// No plan has this shape.
    Malformed(String),
    /// Go raises this.
    Raised(DriverError),
}

fn malformed(text: impl Into<String>) -> Unbound {
    Unbound::Malformed(text.into())
}

/// No plan calls `function` with `what`.
fn refused(function: &str, what: impl std::fmt::Display) -> Unbound {
    malformed(format!("{function}: {what}"))
}

/// Values an aggregate reads that are the same on every row of one opening:
/// constants, parameters and correlated columns. Each is an input column of
/// the bound aggregate, after its child's. The plan holds the values: this
/// holds where.
#[derive(Clone)]
pub(super) struct InputValues {
    /// The bound aggregate's whole input: the child's columns, then these.
    pub(super) schema: SchemaRef,
    values: Arc<[ValueColumn]>,
}

/// One of [`InputValues`]: where the plan holds it, its native type and the
/// input it is.
#[derive(Clone)]
pub(super) struct ValueColumn {
    /// `None` is a NULL-typed column that the function reads as NULL
    /// ([`reads_null`]).
    place: Option<Place>,
    native: FieldType,
    input: InputType,
}

/// Where a plan holds a value of its aggregate.
#[derive(Clone, Copy)]
enum Place {
    /// The argument at `index` of the aggregate function `call`.
    Argument {
        call: usize,
        index: usize,
    },
    Group(usize),
}

impl TypedAggregate {
    /// How the host receives its result.
    pub(super) fn page_output(&self) -> columns::PageOutput<'_> {
        self.decimals.page_output(&self.declared_output)
    }

    /// The [`InputValues`] of the execution that `planned` is the plan of.
    pub(super) fn read_values(
        &self,
        planned: Planned<'_>,
        ctx: &crate::StmtContext,
    ) -> Result<Vec<InputValue>, DriverError> {
        let value = |column: &ValueColumn| match column.place.map(|place| planned.at(place)) {
            None => Ok(InputValue::Constant(Datum::Null)),
            Some(Expression::CorrelatedColumn(column)) => {
                Ok(InputValue::Correlated(column.clone()))
            }
            Some(constant) => tidb_expr::eval_expression_once(&literal(constant), ctx)
                .map(InputValue::Constant)
                .map_err(|error| crate::ExecError::from(error).into()),
        };
        let columns = self.values.iter().flat_map(|values| &*values.values);
        columns.map(value).collect()
    }
}

/// A constant of the plan as an executor holds it: this execution's value,
/// without the marker of a parameter or the expression of a deferred
/// constant.
fn literal(constant: &Expression) -> Expression {
    let mut literal = constant.clone();
    literal.detach_parameter_markers();
    literal
}

/// Reads the percentages of `planned` for an execution whose native
/// aggregate builds each function `builds` times. Go reads a percentage in
/// each of these builds, and a text that is no integer warns each time.
pub(super) fn report_percentages(
    planned: Planned<'_>,
    builds: usize,
    ctx: &crate::StmtContext,
) -> Result<(), DriverError> {
    use tidb_expression_aggregation::{approx_percentile_percent, names::APPROX_PERCENTILE};

    let functions = planned.calls.iter().map(|call| &call.base);
    for function in functions.filter(|function| function.name == APPROX_PERCENTILE) {
        let percentage = literal(&function.args[1]);
        for _ in 0..builds {
            approx_percentile_percent(&percentage, ctx).map_err(percentage_error)?;
        }
    }
    Ok(())
}

fn percentage_error(error: AggDescError) -> DriverError {
    DriverError::Mysql(tidb_terror::MysqlError::unknown(error.to_string()))
}

/// One of the [`InputValues`] in an execution.
pub(super) enum InputValue {
    Constant(Datum),
    /// Read at each Open: an Apply writes the cell between them.
    Correlated(tidb_expr::column::CorrelatedColumn),
}

impl InputValue {
    /// The value in the opening that starts now.
    pub(super) fn open(&self) -> Datum {
        match self {
            Self::Constant(value) => value.clone(),
            Self::Correlated(column) => column.eval(),
        }
    }
}

impl InputValues {
    /// How many columns they are.
    pub(super) fn len(&self) -> usize {
        self.values.len()
    }

    /// The columns of one row that hold `row`, read at an opening.
    pub(super) fn columns(
        &self,
        row: &[Datum],
        memory: &HostMemory,
    ) -> Result<Vec<ArrayRef>, ArrowError> {
        let columns = self.values.iter().zip(row);
        columns
            .map(|(column, value)| column.one_row(value, memory))
            .collect()
    }
}

impl ValueColumn {
    fn one_row(&self, value: &Datum, memory: &HostMemory) -> Result<ArrayRef, ArrowError> {
        let (ty, layout) = self.input;
        let single = ty.sql_type.kind == SqlKind::Float32;
        let mut read = ty;
        if single {
            read.sql_type.kind = SqlKind::Float64;
        }
        let value = input_value(value, &self.native, (read, layout))
            .map_err(tiforth_routes::Raised::arrow)?;
        let row = |_: usize| match value {
            Scalar::F64(Some(value)) if single => Ok(Scalar::F32(value as f32)),
            _ if value.is_null() => Scalar::null_for_type(ty.sql_type),
            _ => Ok(value.clone()),
        };
        collect_arrow_with_layout(ty, layout, 1, memory, 0, row)
            .map_err(|error| ProgramError::from(ExecutionError::from(error)).into())
    }
}

/// Whether two expressions of a plan have one value in each of its
/// executions. Two parameters can be equal in one of them only.
fn always_equal(left: &Expression, right: &Expression) -> bool {
    let fixed = |constant: &tidb_expr::constant::Constant| {
        constant.param_marker.is_none() && constant.deferred_expr.is_none()
    };
    match (left, right) {
        (Expression::Constant(left), Expression::Constant(right))
            if !fixed(left) || !fixed(right) =>
        {
            left.equals(right)
        }
        _ => left.equal(right),
    }
}

/// Whether `expression` has the type of an untyped NULL.
pub(in crate::builder::tiforth) fn untyped(expression: &Expression) -> bool {
    let ty = expression.static_type();
    ty.is_some_and(|ty| ty.code() == FieldTypeCode::Null)
}

/// Whether `function` adds a FLOAT as the double Go evaluates. Any other
/// function, and a grouping key, stores it back into a FLOAT.
fn adds(function: &str) -> bool {
    use tidb_expression_aggregation::names::*;
    matches!(
        function,
        SUM | AVG | VAR_POP | VAR_SAMP | STDDEV_POP | STDDEV_SAMP
    )
}

/// Whether `function` reads a column of the type NULL at `index` as NULL on
/// every row, whatever its cells hold. Go's JSON aggregates do. The sums and
/// the variances read the cast that the planner puts over such an argument
/// (`Columns::casts_null_columns`), and a window converts it itself.
pub(in crate::builder::tiforth) fn reads_null(function: &str, index: usize) -> bool {
    use tidb_expression_aggregation::names;
    match function {
        names::JSON_ARRAYAGG => true,
        names::JSON_OBJECTAGG => index == 1,
        _ => false,
    }
}

/// The type that a constant NULL of no type has as the argument at `index` of
/// `function`, which returns `result`, when the function reads no string: the
/// sums, the variances and GROUP_CONCAT read the type they return. The key of
/// JSON_OBJECTAGG is a string, and no binary one.
fn null_argument(function: &str, index: usize, result: &FieldType) -> Option<FieldType> {
    use tidb_expression_aggregation::names;
    match function {
        names::GROUP_CONCAT => Some(result.clone()),
        names::JSON_OBJECTAGG if index == 0 => Some(FieldType::new(FieldTypeCode::VarString)),
        _ if !adds(function) => None,
        _ if result.code() == FieldTypeCode::NewDecimal => Some(result.clone()),
        _ => Some(FieldType::new(FieldTypeCode::Double)),
    }
}

/// The arguments and grouping keys [`lift_values`] took out of an aggregate.
struct Lifted<'a> {
    planned: Planned<'a>,
    /// The first position after the child's columns.
    first: usize,
    expressions: Vec<&'a Expression>,
    values: Vec<ValueColumn>,
}

impl Lifted<'_> {
    /// Makes `expression`, which the plan holds at `place`, the input column
    /// of its value, where it is the same on every row. `null` is the type of
    /// an untyped NULL where it is not the one of a NULL-typed column
    /// ([`column_declaration`]); `null_column` reads such a column as NULL
    /// ([`reads_null`]). `double` keeps a FLOAT's double.
    fn lift(
        &mut self,
        expression: &mut Expression,
        place: Place,
        null: Option<FieldType>,
        null_column: bool,
        double: bool,
    ) -> Result<(), Unbound> {
        let planned = self.planned.at(place);
        // `expression` holds the value this planning has of a parameter.
        let (place, value) = match &*expression {
            Expression::Constant(constant) => {
                let value = constant.eval().map_err(raised)?;
                (Some(place), value)
            }
            Expression::CorrelatedColumn(_) => (Some(place), Datum::Null),
            Expression::Column(_) if null_column && untyped(expression) => (None, Datum::Null),
            // Only a plan that EXPLAIN shows and nothing runs holds one.
            Expression::ScalarSubQuery(_) => return Err(Unbound::Gap),
            _ => return Ok(()),
        };
        let native = expression.static_type();
        let native = native.ok_or_else(|| malformed(format!("{expression:?} has no type")))?;
        let native = null
            .filter(|_| untyped(expression))
            .unwrap_or_else(|| column_declaration(native).clone());
        let declared = field_type(&native);
        let mut input = cell_type(&value, &native).map_err(|error| {
            if declared.is_some() {
                return tiforth_routes::condition(&error)
                    .map_or_else(malformed, |error| Unbound::Raised(error.into()));
            }
            tiforth_routes::note_as("R24", "input.field_type");
            Unbound::Gap
        })?;
        if let Some(declared) = declared.filter(|ty| ty.kind == SqlKind::Float32 && !double) {
            input.0.sql_type = declared;
        }
        // A group key and the FIRST_ROW of it read one column. Constants of
        // two types can be equal.
        let seen = self
            .expressions
            .iter()
            .zip(&self.values)
            .position(|(seen, value)| {
                always_equal(seen, planned) && value.native.equal(&native) && value.input == input
            });
        let at = seen.unwrap_or_else(|| {
            self.expressions.push(planned);
            self.values.push(ValueColumn {
                place,
                native,
                input,
            });
            self.values.len() - 1
        });
        let mut column = Column::new(0, self.values[at].native.clone());
        column.index = (self.first + at) as i64;
        *expression = Expression::Column(column);
        Ok(())
    }
}

/// Takes the constant and correlated arguments and grouping keys out of
/// `descriptors` and `groups`, those of `planned` resolved: each becomes an
/// input column at `first` or after it. What an aggregate binds as a constant
/// stays: a COUNT's row, the separator and texts of GROUP_CONCAT and the
/// percentage of APPROX_PERCENTILE.
fn lift_values<'a>(
    descriptors: &mut [AggFuncDesc],
    groups: &mut [Expression],
    planned: Planned<'a>,
    first: usize,
) -> Result<Lifted<'a>, Unbound> {
    use tidb_expression_aggregation::names;

    let mut lifted = Lifted {
        planned,
        first,
        expressions: Vec::new(),
        values: Vec::new(),
    };
    for (call, descriptor) in descriptors.iter_mut().enumerate() {
        let distinct = descriptor.has_distinct;
        let (name, ret_type) = (&descriptor.base.name, &descriptor.base.ret_type);
        let args = &mut descriptor.base.args;
        // The planner drops the DISTINCT over a unique key and keeps every
        // argument. Go's COUNT then reads the first one only.
        if name == names::COUNT && !distinct {
            args.items_mut().truncate(1);
        }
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
                let place = Place::Argument { call, index };
                lifted.lift(argument, place, null, reads_null(name, index), adds(name))?;
            }
        }
    }
    for (at, group) in groups.iter_mut().enumerate() {
        lifted.lift(group, Place::Group(at), None, false, false)?;
    }
    Ok(lifted)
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
fn aggregate_argument(argument: &Expression) -> Result<AggregateArgument, Unbound> {
    Ok(match argument {
        Expression::Constant(value) => AggregateArgument::Constant {
            null: value.stored().map_err(raised)?.is_null(),
        },
        _ => slot(argument).map_or(AggregateArgument::Other, AggregateArgument::Column),
    })
}

fn raised(error: tidb_exprctx::EvalError) -> Unbound {
    Unbound::Raised(crate::ExecError::from(error).into())
}

/// The text of a constant argument of GROUP_CONCAT; `None` is NULL. The
/// planner casts it to a string, except a hexadecimal literal, an ENUM and a
/// SET; the text of the last two is their name.
fn constant_text(value: &tidb_expr::constant::Constant) -> Result<Option<Vec<u8>>, Unbound> {
    match value.stored().map_err(raised)? {
        Datum::Null => Ok(None),
        text => match text.to_bytes() {
            Ok(text) => Ok(Some(text)),
            Err(error) => Err(refused("group_concat", error)),
        },
    }
}

/// GROUP_CONCAT with this statement's `group_concat_max_len`. A cut is
/// reported to the statement once, whichever tasks and groups see it.
fn group_concat(
    descriptor: &AggFuncDesc,
    mode: AggregateMode,
    ctx: &crate::StmtContext,
) -> Result<AggregateCall, Unbound> {
    let name = &descriptor.base.name;
    let separated = match descriptor.base.args.split_last() {
        Some((Expression::Constant(separator), arguments)) => {
            constant_text(separator)?.zip(Some(arguments))
        }
        _ => None,
    };
    let (separator, arguments) =
        separated.ok_or_else(|| refused(name, "its separator is no constant text"))?;
    let first = arguments
        .first()
        .ok_or_else(|| refused(name, "no argument"))?;
    let report = {
        let (ctx, first) = (ctx.clone(), first.clone());
        let reported = std::sync::atomic::AtomicBool::new(false);
        move || {
            if reported.swap(true, std::sync::atomic::Ordering::Relaxed) {
                return Ok(());
            }
            tidb_executor_aggfuncs::func_group_concat::report_cut(&ctx, &first)
                .map_err(|error| tiforth_routes::Raised::arrow(error))
        }
    };
    let arguments = arguments
        .iter()
        .enumerate()
        .map(|(at, argument)| match argument {
            Expression::Constant(value) => constant_text(value).map(GroupConcatArgument::Constant),
            _ => slot(argument)
                .map(GroupConcatArgument::Column)
                .ok_or_else(|| refused(name, format!("argument {at} is no input column"))),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let order_by = descriptor
        .order_by_items
        .iter()
        // The same value for every row orders nothing.
        .filter(|item| {
            !matches!(
                item.expr,
                Expression::Constant(_)
                    | Expression::CorrelatedColumn(_)
                    | Expression::ScalarSubQuery(_)
            )
        })
        .map(|item| Ok((aggregate_argument(&item.expr)?, item.desc)))
        .collect::<Result<Vec<_>, Unbound>>()?;
    bind_group_concat(WireGroupConcat {
        mode,
        distinct: descriptor.has_distinct,
        arguments,
        separator: &separator,
        order_by: &order_by,
        result: tidb_expr::tiforth_binding::wire(&descriptor.base.ret_type),
        grouping_id: 0,
        max_len: tidb_executor_aggfuncs::aggfuncs::group_concat_max_len(ctx),
        on_cut: CutReport::new(report),
    })
    .map_err(|decline| refused(name, format!("{decline:?}")))
}

/// APPROX_PERCENTILE of a column at its constant percentage. As in Go,
/// DISTINCT changes nothing. The planner checks the percentage against
/// [1, 100], but a cached plan takes each execution's: one over 100 selects
/// the last value, as 100 does, and one that selects none fails as planned.
/// It warns nobody: each execution does ([`report_percentages`]).
fn approx_percentile(
    descriptor: &AggFuncDesc,
    mode: AggregateMode,
) -> Result<AggregateCall, Unbound> {
    let name = &descriptor.base.name;
    let [value, percent] = descriptor.base.args.as_slice() else {
        return Err(refused(name, "it takes a value and a percentage"));
    };
    if mode != AggregateMode::Complete {
        return Err(refused(name, format!("mode {mode:?}")));
    }
    let value = slot(value).ok_or_else(|| refused(name, "its value is no input column"))?;
    // The copy to bind holds a literal, also for a deferred constant
    // (`resolved_descriptors`), so nothing here reads the statement.
    let quiet = &tidb_exprctx::NoColumns;
    let percent = match tidb_expression_aggregation::approx_percentile_percent(percent, quiet) {
        Ok((_, true)) => Err(AggDescError::ApproxPercentileNullPercentage),
        Ok((percent @ ..=0, _)) => Err(AggDescError::ApproxPercentileOutOfRange(percent)),
        Ok((percent, _)) => Ok(percent.min(100)),
        Err(error) => Err(error),
    };
    let percent = percent.map_err(|error| Unbound::Raised(percentage_error(error)))?;
    let result = tidb_expr::tiforth_binding::evaluated(&descriptor.base.ret_type);
    bind_approx_percentile(value, percent, &result)
        .map_err(|decline| refused(name, format!("{decline:?}")))
}

fn resolve_column(
    descriptor: &AggFuncDesc,
    groups: &[usize],
    fields: &[LogicalField<'_>],
    native: &[FieldType],
    calls: &mut Vec<AggregateCall>,
    ctx: &crate::StmtContext,
    division_increment: u8,
) -> Result<HashAggColumn, Unbound> {
    let args = descriptor.base.args.as_slice();
    let name = descriptor.base.name.as_str();
    let mode = aggregate_mode(descriptor.mode)
        .ok_or_else(|| refused(name, format!("mode {:?}", descriptor.mode)))?;
    if descriptor.grouping_id != 0 {
        let id = descriptor.grouping_id;
        return Err(refused(name, format!("grouping id {id}")));
    }
    let tp = ExprTypeId::from_raw(descriptor.base.get_tipb_expr(false) as i32);
    let call = if tp == ExprTypeId::GROUP_CONCAT {
        group_concat(descriptor, mode, ctx)?
    } else if name == tidb_expression_aggregation::names::APPROX_PERCENTILE {
        // tipb has no number for it.
        approx_percentile(descriptor, mode)?
    } else {
        let arguments = args
            .iter()
            .map(aggregate_argument)
            .collect::<Result<Vec<_>, _>>()?;
        let aggregate = WireAggregate {
            tp,
            mode,
            distinct: descriptor.has_distinct,
            arguments: &arguments,
            result: tidb_expr::tiforth_binding::wire(&descriptor.base.ret_type),
            ordered: !descriptor.order_by_items.is_empty(),
            grouping_id: 0,
        };
        let binding = if tp == ExprTypeId::APPROX_COUNT_DISTINCT {
            let hash = tidb_executor_aggfuncs::approx_count_distinct::value_hash;
            bind_approx_count_distinct(&aggregate, hash).map(AggregateBinding::Call)
        } else if matches!(tp, ExprTypeId::JSON_ARRAY_AGG | ExprTypeId::JSON_OBJECT_AGG) {
            let value = args.last().and_then(slot);
            let value = value.and_then(|at| Some((fields.get(at)?, native.get(at)?)));
            let (field, ty) = value.ok_or_else(|| refused(name, "its value is no input column"))?;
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
        match binding.map_err(|decline| refused(name, format!("{decline:?}")))? {
            AggregateBinding::GroupKey(index) => return Ok(HashAggColumn::Group(index)),
            AggregateBinding::Call(call) => call,
        }
    };
    calls.push(call);
    Ok(HashAggColumn::Aggregate(calls.len() - 1))
}

/// Whether a function whose plan declares `declared` can return `result`: its
/// type, or the wider one that a constant past its declaration has
/// (`tiforth_binding::constant_value`).
fn returns(result: SqlType, declared: SqlType) -> bool {
    use SqlKind::{Duration, Signed, Unsigned};
    let wide = 64;
    result == declared
        || match (result.kind, declared.kind) {
            (Signed { original_bits, .. }, Signed { .. })
            | (Unsigned { original_bits, .. }, Unsigned { .. }) => original_bits == wide,
            (Duration { fsp }, Duration { .. }) => fsp == 6,
            _ => false,
        }
}

/// The plan's functions over `input_schema`, one for each column of `output`.
fn calls_of_output(
    descriptors: &[AggFuncDesc],
    input_schema: &Schema,
    output: &Schema,
) -> Result<Vec<AggFuncDesc>, DriverError> {
    resolved_descriptors(descriptors, input_schema)?
        .filter(|resolved| resolved.len() == output.len())
        .ok_or_else(|| {
            crate::ExecError::internal(format!(
                "an aggregate plan of {} functions has {} output columns",
                descriptors.len(),
                output.len()
            ))
            .into()
        })
}

/// The aggregate `planned`, whose plan's schema is `output`, over its child's
/// output `input` (`MemberOutput::of_input`), or,
/// where that child is a member of its segment, the output it `declared`
/// (#refine:#189 C1b). `None` where it stays native, for the cause a check
/// noted.
#[allow(clippy::too_many_arguments)]
pub(super) fn bind(
    planned: Planned<'_>,
    output: &Schema,
    input: &BaseExecutorV2,
    declared: Option<&columns::MemberOutput>,
    ctx: &crate::StmtContext,
    settings: AggregateSettings,
    shape: HashAggShape,
) -> Result<Option<TypedAggregate>, DriverError> {
    use tidb_expression_aggregation::names::{MAX_COUNT, MIN_COUNT};
    let lacks = |call: &&AggFuncDesc| [MAX_COUNT, MIN_COUNT].contains(&call.base.name.as_str());
    if let Some(call) = planned.calls.iter().find(lacks) {
        let operator = tiforth_routes::snake(planned.kind.name());
        let cause = format!("{operator}.catalog:{}", call.base.name);
        tiforth_routes::note_as("R26", cause);
        return Ok(None);
    }
    let descriptors = calls_of_output(planned.calls, input.schema(), output)?;
    let group_items = resolve_expressions(planned.groups, input.schema())?;
    let bound = bind_typed(
        planned,
        descriptors,
        group_items,
        output,
        input,
        declared,
        ctx,
        settings,
        shape,
    );
    match bound {
        Ok(bound) => Ok(Some(bound)),
        Err(Unbound::Gap) => Ok(None),
        Err(Unbound::Raised(error)) => Err(error),
        Err(Unbound::Malformed(text)) => {
            let operator = planned.kind.name();
            Err(crate::ExecError::internal(format!("TiForth {operator}: {text}")).into())
        }
    }
}

/// The aggregate of `planned`, resolved as `descriptors` and `group_items`,
/// over the child output's input fields, every one nullable
/// (`MemberOutput::of_input`): an argument, a grouping column and a HashAgg key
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
    planned: Planned<'_>,
    mut descriptors: Vec<AggFuncDesc>,
    mut group_items: Vec<Expression>,
    output: &Schema,
    input: &BaseExecutorV2,
    declared: Option<&columns::MemberOutput>,
    ctx: &crate::StmtContext,
    settings: AggregateSettings,
    shape: HashAggShape,
) -> Result<TypedAggregate, Unbound> {
    let input_types = input.ret_field_types();
    let first = input_types.len();
    let lifted = lift_values(&mut descriptors, &mut group_items, planned, first)?;
    let descriptors = descriptors.as_slice();
    let groups = group_items
        .iter()
        .enumerate()
        .map(|(at, group)| {
            slot(group).ok_or_else(|| malformed(format!("grouping key {at} is no input column")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let over_native;
    let read = match declared {
        Some(declared) => declared,
        None => {
            over_native = columns::MemberOutput::of_input(input).ok_or(Unbound::Gap)?;
            &over_native
        }
    };
    let mut fields = read.logical_fields();
    let child_columns = fields.len();
    fields.extend(lifted.values.iter().enumerate().map(|(at, value)| {
        let (ty, _) = value.input;
        LogicalField {
            id: (child_columns + at) as u64,
            name: "value",
            nullable: ty.nullable,
            sql_type: ty.sql_type,
        }
    }));
    let values = lifted.values.iter().map(|value| &value.native);
    let native = input_types
        .iter()
        .chain(values)
        .cloned()
        .collect::<Vec<_>>();
    let logical = LogicalSchema::new(&fields)
        .map_err(|error| malformed(format!("input schema: {error:?}")))?;
    // Keys, DISTINCT and arguments read the digits of every value: a computed
    // DECIMAL and a lifted value keep each MyDecimal word.
    let own = columns::page_layouts(logical);
    let layout = |at: usize| match at < child_columns {
        // No layouts at all are the default ones.
        true => read.layouts().get(at),
        false => own.get(at),
    };
    let layouts = (0..fields.len())
        .map(|at| layout(at).copied().unwrap_or_default())
        .collect::<Vec<_>>();
    let logical = logical
        .with_layouts(&layouts)
        .map_err(|error| malformed(format!("input layout: {error:?}")))?;
    // Every field nullable: the aggregate binds the same schema a page
    // converts under.
    let schema = columns::page_schema(logical);
    let mut calls = Vec::new();
    let outputs = descriptors
        .iter()
        .zip(&output.columns)
        .map(|(descriptor, native_column)| {
            Ok(HashAggOutput {
                column: resolve_column(
                    descriptor,
                    &groups,
                    &fields,
                    &native,
                    &mut calls,
                    ctx,
                    settings.division_increment,
                )?,
                name: native_column.orig_name.to_string(),
            })
        })
        .collect::<Result<Vec<_>, Unbound>>()?;
    let all_first_row = tidb_expression_aggregation::is_all_first_row(descriptors);
    let final_agg = is_final_agg(descriptors);
    let one = product::one_task(shape);
    let several = one != shape;
    let mut one_task = None;
    let bound = if groups.is_empty() {
        let empty_input = if final_agg && !all_first_row {
            ScalarAggEmptyInput::EmitDefault
        } else {
            ScalarAggEmptyInput::SkipEmpty
        };
        let plan = ScalarAgg::bind_plan(
            schema.clone(),
            logical,
            ScalarAggPlan { calls, outputs },
            empty_input,
        )
        .map_err(|error| malformed(error.to_string()))?;
        let on = |shape: HashAggShape| {
            product::BoundStage::Scalar(plan.with_input_tasks(shape.input_tasks))
        };
        one_task = several.then(|| on(one));
        on(shape)
    } else if planned.kind == StageKind::HashAgg {
        // HashAgg groups a key's physical NULLs into one NULL group, and the
        // host checks the declared result.
        let plan = HashAggPlan {
            groups,
            calls,
            outputs,
        };
        let plan = HashAgg::bind_plan(
            schema.clone(),
            logical,
            plan,
            settings.time_zone,
            // Each execution sets its own (`BoundStage::with_page_rows`).
            NonZeroUsize::MIN,
        )
        .map_err(|error| malformed(error.to_string()))?;
        let on = |shape| {
            let bound = plan.with_shape(shape).map(product::BoundStage::Single);
            bound.map_err(|error| malformed(error.to_string()))
        };
        one_task = several.then(|| on(one)).transpose()?;
        on(shape)?
    } else {
        // The child's order makes the rows of a group contiguous under the
        // declaration of the key, which TiForth takes from its column. A
        // value is the same on every row.
        for (at, (group, &slot)) in group_items.iter().zip(&groups).enumerate() {
            if slot >= child_columns {
                continue;
            }
            let key = group.static_type().and_then(field_type).map(|ty| ty.kind);
            let column = fields.get(slot).map(|field| field.sql_type.kind);
            if key.is_none() || key != column {
                return Err(malformed(format!(
                    "grouping key {at} is {key:?}, its input column {column:?}"
                )));
            }
        }
        product::BoundStage::Ordered(
            OrderedAgg::bind(
                schema.clone(),
                logical,
                OrderedAggPlan {
                    groups,
                    calls,
                    outputs,
                },
                settings.time_zone,
                ORDERED_PAGE_ROWS,
            )
            .map_err(|error| malformed(error.to_string()))?,
        )
    };
    // Each result's type is the plan's; its declared nullability is the
    // plan's too, whatever TiForth infers from the nullable inputs.
    let mut declared = Vec::with_capacity(output.columns.len());
    for (at, (result, col)) in bound.output_types().iter().zip(&output.columns).enumerate() {
        let plan = col.ret_type.as_deref().and_then(field_type);
        match col.ret_type.as_deref() {
            Some(ty) if plan.is_some_and(|plan| returns(result.sql_type, plan)) => {
                declared.push(nullable(ty));
            }
            _ => {
                let result = result.sql_type.kind;
                let plan = plan.map(|ty| ty.kind);
                let what = format!("output {at} is {result:?}, in the plan {plan:?}");
                return Err(refused(&descriptors[at].base.name, what));
            }
        }
    }
    let declared_output = Arc::new(columns::with_plan_nullability(
        &product::declared_output(bound.output_schema(), bound.output_types()),
        declared,
    ));
    let (child, values) = if lifted.values.is_empty() {
        (schema, None)
    } else {
        let child = schema.project(&(0..child_columns).collect::<Vec<_>>());
        let values = InputValues {
            schema,
            values: lifted.values.into(),
        };
        let child = child.map_err(|error| malformed(error.to_string()))?;
        (Arc::new(child), Some(values))
    };
    Ok(TypedAggregate {
        decimals: StageDecimals::Rounded(columns::decimal_output_scales(descriptors)),
        declared_output,
        bound,
        one_task,
        schema: child,
        native: input_types.into(),
        values,
    })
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
    let empty = crate::table_dual::TableDualExec::new(BaseExecutorV2::new(input, 1, 32, 1024), 0);
    let argument = Expression::Column(column);
    let first =
        AggFuncDesc::new(&NoColumns, names::FIRST_ROW, vec![argument.clone()], false).unwrap();
    let count = AggFuncDesc::new(&NoColumns, names::COUNT, vec![argument], false).unwrap();
    let try_bind = |calls: &[AggFuncDesc], output: &Schema| {
        bind(
            Planned {
                calls,
                groups: &[],
                kind: StageKind::HashAgg,
            },
            output,
            &BaseExecutorV2::new(empty.schema().clone(), 0, 1, 1024),
            None,
            &crate::StmtContext::for_query(),
            AggregateSettings::for_groups(&crate::StmtContext::for_query(), &[]).unwrap(),
            HashAggShape::resident(NonZeroUsize::MIN),
        )
    };
    let bind = |calls: &[AggFuncDesc], output: &Schema| try_bind(calls, output).unwrap();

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
    // No plan declares another type than the function returns.
    output.columns[0]
        .ret_type
        .as_mut()
        .unwrap()
        .set_code(FieldTypeCode::Double);
    let error = try_bind(&calls, &output).err().unwrap();
    let text = format!("{error:?}");
    assert!(
        text.contains("TiForth HashAgg: firstrow: output 0 is Signed"),
        "{text}"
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
            resolve_column(&desc, &[], &[], &[], &mut calls, &ctx, 4).is_ok(),
            "{name}"
        );
        desc.has_distinct = true;
        assert!(resolve_column(&desc, &[], &[], &[], &mut calls, &ctx, 4).is_ok());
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
    use arrow_schema::DataType;
    use tidb_exprctx::NoColumns;
    use tidb_expression_aggregation::names;

    let mut column = Column::new(1, FieldType::new(FieldTypeCode::LongLong));
    column.index = 0;
    let input = Schema::new(vec![column]);
    let child = crate::table_dual::TableDualExec::new(BaseExecutorV2::new(input, 1, 32, 1024), 0);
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
    let planned = Planned {
        calls: &calls,
        groups: &[],
        kind: StageKind::HashAgg,
    };
    let binding = bind(
        planned,
        &output,
        &BaseExecutorV2::new(child.schema().clone(), 0, 1, 1024),
        None,
        &crate::StmtContext::for_query(),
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
    let row = binding.read_values(planned, &crate::StmtContext::for_query());
    let columns = product::ValueColumns::new(values, &row.unwrap(), memory);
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
        assert_eq!(nulls.into_array().data_type(), &DataType::Binary);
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
    let child = crate::table_dual::TableDualExec::new(BaseExecutorV2::new(input, 1, 32, 1024), 0);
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
    let planned = Planned {
        calls: std::slice::from_ref(&descriptor),
        groups: &[],
        kind: StageKind::HashAgg,
    };
    let binding = bind(
        planned,
        &output,
        &BaseExecutorV2::new(child.schema().clone(), 0, 1, 1024),
        None,
        &crate::StmtContext::for_query(),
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
    let child = crate::table_dual::TableDualExec::new(BaseExecutorV2::new(input, 1, 32, 1024), 0);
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
    let calls = [first.clone(), count.clone()];
    let planned = Planned {
        calls: &calls,
        groups: &groups,
        kind: StageKind::HashAgg,
    };
    let binding = bind(
        planned,
        &output,
        &BaseExecutorV2::new(child.schema().clone(), 0, 1, 1024),
        None,
        &crate::StmtContext::for_query(),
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
            binding.page_output(),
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
