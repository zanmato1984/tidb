//! Streaming fragment over the native child's resolved SQL output.
//! Only this adapter knows about TiDB Chunk layout, plan IDs or SQL metadata.

use super::tiforth_route_stats::{Boundary, Inlet};
use super::tiforth_routes::{self, OrDecline};
use super::*;
use crate::ExecError;
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, DurationNanosecondArray, Float32Array,
    Float64Array, Int16Array, Int32Array, Int64Array, Int8Array, ListArray, NullArray, RecordBatch,
    RecordBatchOptions, StructArray, UInt16Array, UInt32Array, UInt64Array, UInt8Array,
};
use arrow_buffer::{ArrowNativeType, NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Schema as ArrowSchema, SchemaRef, TimeUnit};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use tidb_datatype::TimeType;
use tidb_expr::tiforth_binding::{self, field_type, nullable};
#[cfg(test)]
use tidb_proto::tipb::ScalarFuncSig;
#[path = "tiforth_sql_expand.rs"]
pub(super) mod expand;
#[path = "tiforth_sql_inner.rs"]
pub(super) mod inner;
#[path = "tiforth_sql_members.rs"]
pub(super) mod members;
#[path = "tiforth_overlap.rs"]
pub(super) mod overlap;
#[path = "tiforth_serial_run.rs"]
pub(super) mod serial;
#[path = "tiforth_sql_functions.rs"]
mod tiforth_sql_functions;
#[path = "tiforth_sql_push.rs"]
pub(super) mod tiforth_sql_push;
#[path = "tiforth_window_values.rs"]
mod tiforth_window_values;
use arrow_schema::ArrowError;
use broken_pipeline::{OpOutput, PipeOperator, SharedPipeOp, TaskContext, ThreadId};
use overlap::Overlap;
use serial::SerialRun;
use tidb_driver_error::panic_recovery::recover_worker_panic;
use tidb_executor_internal_exec::ruv2;
use tidb_tiforth_statement::{input_sites, ChargeFloor, ReopenReserve};
use tiforth_expression::{BatchReporter, BoundExpression};
use tiforth_functions::{
    diagnostic,
    scalar::{ConditionLevel, FunctionRequirements, KernelError, SessionEffect, UnsupportedCall},
    statement::{StatementContext, StatementInstant},
};
use tiforth_host_binding::{predicate_truth, settings_from_session, WireSessionSettings};
use tiforth_memory::{AdmittedScalars, BitmapLayout, HostMemory, ScalarLayout, SiteId};
use tiforth_operator::{
    batch_rows::materialize,
    expression_program::{ExpressionConfig, ProgramError},
    projection::{Projection, ProjectionPlan},
    selection as selection_pipe,
    slot_projection::SlotProjection,
    spill::{poll_spill, SpillFuture, SpillPoll},
    Batch, TiForthTypes,
};
use tiforth_sql_push::host_run::{self, FirstPages, NativeRead, RunTasks, StatementRound};
use tiforth_types::{
    statement::RenderedCondition, DecimalIntermediateLayout, HostPage, LogicalField, LogicalSchema,
    PhysicalLayout, SqlKind,
};
pub(super) use tiforth_window_values::{describe_enum_or_set, describe_vector};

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
    debug_assert_eq!(
        columns.len(),
        types.len(),
        "`ExecutorMeta` types each column"
    );
    columns
        .iter()
        .zip(types)
        .enumerate()
        .map(|(index, (col, ty))| {
            Some(LogicalField {
                id: index as u64,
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
    assert_eq!(check(&null), Some(true));
    null.add_flags(FieldTypeFlags::NOT_NULL);
    assert_eq!(check(&null), Some(true));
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

#[cfg(test)]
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

// The layouts of cells a native executor may have computed: MyDecimal cells,
// including hidden fractional words. Selection, Projection and aggregate
// readers must agree on their layout across executor boundaries. A division
// can carry more fractional digits than its declared scale through TopN and
// into an aggregate. `MemberOutput::of_input` knows which cells are stored.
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
/// it (R24).
fn declared_input<'a>(fields: &'a [LogicalField<'a>]) -> Option<LogicalSchema<'a>> {
    LogicalSchema::new(fields)
        .ok()
        .or_decline_as("R24", "input.field_type")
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
    time_outputs: TimeOutputs,
    input_layouts: Vec<PhysicalLayout>,
    statement_policy: (Arc<StatementContext>, crate::StmtContext),
    // The bound calls, for the event of a host parity test.
    #[cfg(test)]
    signatures: Vec<ScalarFuncSig>,
    // The correlated columns a binding for reopening reads; each build
    // resolves them to its own cells (`fragment_at`).
    correlated: Option<tiforth_binding::CorrelatedSlots>,
    place: Place,
}

/// What a fragment's members stand between in their segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    /// The native input and the host: they are the segment.
    Whole,
    /// The native input, or the segment's HashJoin, and its lowest
    /// aggregate, whose input pipes they are; or the native input and the
    /// segment's HashJoin, one of whose sides they are.
    BelowAggregate,
    /// Two aggregates: pipes from the result of one to the other.
    BetweenAggregates,
    /// The segment's top aggregate, whose result pipes they are, and the
    /// host.
    AboveAggregate,
    /// The segment's HashJoin, whose result pipes they are on its probe
    /// tasks, and the host.
    AboveHashJoin,
}

impl Place {
    /// Whether they read an aggregate's result.
    fn reads_aggregate(self) -> bool {
        matches!(self, Self::BetweenAggregates | Self::AboveAggregate)
    }

    /// Whether an aggregate reads what they hand up.
    fn feeds_aggregate(self) -> bool {
        matches!(self, Self::BelowAggregate | Self::BetweenAggregates)
    }
}

/// A member of a fragment, lowered for one execution.
struct FragmentStage {
    /// Its plan id.
    id: i32,
    operator: StageOperator,
    /// A Projection's: the workers its native ProjectionExec runs, whose
    /// charge it takes (`NativeCharge`).
    native_workers: usize,
    /// What a Projection, an Expand, or a Limit that hands up other columns
    /// than it reads, hands the member above it. `None` for the segment's
    /// root, and for a Selection, a MaxOneRow or another Limit, which pass
    /// their input's columns on.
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
    Selection(Arc<BoundSelection>),
    /// OFFSET and count: the fragment runs one task and stops reading once
    /// it is satisfied.
    Limit {
        offset: u64,
        count: u64,
        columns: LimitColumns,
    },
    MaxOneRow,
    Projection(Arc<BoundProjection>),
    Expand(Arc<expand::BoundExpand>),
    /// A Shuffle or its receiver, which pass their input on: its Sort splits
    /// the rows.
    Shuffle,
}

/// A Selection's conditions as a plan binds them, and their program. The
/// first opening compiles it; every execution of the plan, each of its
/// workers and all their openings share it. Neither holds anything of a
/// statement.
struct BoundSelection {
    predicate: Vec<BoundExpression>,
    requirements: FunctionRequirements,
    /// Whether it hands on full pages ([`selection_pipe::FullPages`]).
    full_pages: bool,
    program: ProgramOnce<Arc<selection_pipe::SelectionPlan>>,
}

impl BoundSelection {
    fn new(
        predicate: Vec<BoundExpression>,
        requirements: FunctionRequirements,
        full_pages: bool,
    ) -> Arc<Self> {
        // A native one that hands up one row for each Next fills none.
        let full_pages = full_pages && requirements.session_effect() != SessionEffect::RowMajor;
        Arc::new(Self {
            predicate,
            requirements,
            full_pages,
            program: OnceLock::new(),
        })
    }

    /// Whether a condition reads or writes a user variable: the functions of
    /// [`SessionEffect::RowMajor`] are those that make Go's `Vectorizable`
    /// false.
    fn row_by_row(&self) -> bool {
        self.requirements.session_effect() == SessionEffect::RowMajor
    }

    fn on_one_task(&self) -> bool {
        self.full_pages || !self.requirements.services().is_empty()
    }
}

/// A Projection's outputs as a plan binds them, and their program, shared as
/// a [`BoundSelection`]'s.
struct BoundProjection {
    outputs: Vec<(String, BoundExpression)>,
    requirements: FunctionRequirements,
    program: ProgramOnce<ProjectionPlan>,
}

impl BoundProjection {
    fn new(
        outputs: Vec<(String, BoundExpression)>,
        requirements: FunctionRequirements,
    ) -> Arc<Self> {
        Arc::new(Self {
            outputs,
            requirements,
            program: OnceLock::new(),
        })
    }
}

/// A member's program, and the native input of its fragment when it was
/// compiled. The types of that input decide what the program computes, and
/// a page does not show all of them, such as a collation.
struct Program<P> {
    input: inner::InputFields,
    plan: P,
}

type ProgramOnce<P> = OnceLock<Result<Program<P>, String>>;

/// The program `once` holds, which the first call compiles. An execution
/// whose native `input` has other fields than that call's fails.
fn compiled<'a, P>(
    once: &'a ProgramOnce<P>,
    input: LogicalSchema<'_>,
    compile: impl FnOnce() -> Result<P, String>,
) -> Result<&'a P, String> {
    let program = once.get_or_init(|| {
        #[cfg(test)]
        inner::count_program();
        compile().map(|plan| Program {
            input: inner::InputFields::of(input),
            plan,
        })
    });
    let program = program.as_ref().map_err(Clone::clone)?;
    if !program.input.matches(input) {
        return Err("the input differs from the one its plan was compiled for".into());
    }
    Ok(&program.plan)
}

impl StageOperator {
    const fn name(&self) -> &'static str {
        match self {
            Self::Selection { .. } => "selection",
            Self::Limit { .. } => "limit",
            Self::MaxOneRow => "max_one_row",
            Self::Projection { .. } => "projection",
            Self::Expand(_) => "expand",
            Self::Shuffle => "shuffle",
        }
    }

    /// The Go executor type of the native operator it stands for.
    const fn native_type(&self) -> &'static str {
        match self {
            Self::Selection { .. } => "*executor.SelectionExec",
            Self::Limit { .. } => "*executor.LimitExec",
            Self::MaxOneRow => "*executor.MaxOneRowExec",
            Self::Projection { .. } => "*executor.ProjectionExec",
            Self::Expand(_) => "*executor.ExpandExec",
            Self::Shuffle => "*executor.ShuffleExec",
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

    /// Whether it is a Selection that hands on full pages.
    fn hands_on_full_pages(&self) -> bool {
        matches!(&self.operator, StageOperator::Selection(selection) if selection.full_pages)
    }

    /// Whether it is a Selection whose native executor hands up one row for
    /// each Next.
    fn selects_row_by_row(&self) -> bool {
        matches!(&self.operator, StageOperator::Selection(selection) if selection.row_by_row())
    }

    fn is_projection(&self) -> bool {
        matches!(self.operator, StageOperator::Projection { .. })
    }

    fn is_expand(&self) -> bool {
        matches!(self.operator, StageOperator::Expand(_))
    }

    /// Whether its native executor reads into a chunk it holds and charges
    /// from its Open.
    fn holds_input(&self) -> bool {
        self.is_selection() || self.is_expand()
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
/// per output its name and declared SQL type (the binder checks a column
/// against its plan declaration, `tiforth_binding::slot`), its physical
/// layout, and whether it is computed rather than a native input cell passed
/// through.
/// Every field is nullable: the member above sees physical validity.
#[derive(Clone, Debug)]
pub(super) struct MemberOutput {
    fields: Vec<(String, tiforth_types::SqlType)>,
    layouts: Vec<PhysicalLayout>,
    computed: Vec<bool>,
}

impl MemberOutput {
    pub(super) fn layouts(&self) -> &[PhysicalLayout] {
        &self.layouts
    }

    /// Its columns `columns`, in this order.
    pub(super) fn project(&self, columns: &[usize]) -> Self {
        // No layouts at all are the default ones.
        let layouts = match self.layouts.is_empty() {
            true => Vec::new(),
            false => columns.iter().map(|&at| self.layouts[at]).collect(),
        };
        Self {
            fields: columns.iter().map(|&at| self.fields[at].clone()).collect(),
            layouts,
            computed: columns.iter().map(|&at| self.computed[at]).collect(),
        }
    }

    pub(super) fn logical_fields(&self) -> Vec<LogicalField<'_>> {
        self.fields
            .iter()
            .enumerate()
            .map(|(index, (name, sql_type))| LogicalField {
                id: index as u64,
                name,
                sql_type: *sql_type,
                nullable: true,
            })
            .collect()
    }

    /// `fields`, its own ([`Self::logical_fields`]), as a binder reads them;
    /// `None` where TiForth cannot lay them out (R24).
    fn input<'a>(&'a self, fields: &'a [LogicalField<'a>]) -> Option<LogicalSchema<'a>> {
        declared_input(fields)?
            .with_layouts(&self.layouts)
            .ok()
            .or_decline_as("R24", "input.field_type")
    }

    /// The schema of its pages; `None` where TiForth cannot lay them out.
    pub(super) fn page_schema(&self) -> Option<SchemaRef> {
        let fields = self.logical_fields();
        let schema = LogicalSchema::new(&fields).ok()?;
        schema.with_layouts(&self.layouts).ok().map(page_schema)
    }

    /// Of each column, whether a member computed it.
    pub(super) fn computed(&self) -> &[bool] {
        &self.computed
    }

    /// Whether an aggregate's result pages, of `result`, become these pages
    /// (`members::ResultPages`): a column's layout is this output's, or a
    /// DECIMAL's, which becomes words.
    pub(super) fn reads(&self, result: &ArrowSchema) -> bool {
        let fields = self.logical_fields();
        let Some(pages) = self.page_schema() else {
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

    /// Whether the pages of a branch of a UnionAll, of `branch`, become these,
    /// the UnionAll's: each column has this output's layout or, where
    /// `converts`, is a DECIMAL that a member computed or that has another
    /// layout, which becomes the words of the cell its native executor writes.
    pub(super) fn takes(&self, branch: &Self, converts: bool) -> bool {
        let (Some(pages), Some(read)) = (self.page_schema(), branch.page_schema()) else {
            return false;
        };
        let decimal = |sql: &tiforth_types::SqlType| matches!(sql.kind, SqlKind::Decimal { .. });
        // The planner casts a branch to the UnionAll's type but for an
        // integer's display width.
        let kind = |sql: &tiforth_types::SqlType| std::mem::discriminant(&sql.kind);
        let columns = self.fields.iter().zip(&branch.fields).zip(&branch.computed);
        let layouts = pages.fields().iter().zip(read.fields());
        self.fields.len() == branch.fields.len()
            && columns.zip(layouts).all(
                |((((_, own), (_, read)), &computed), (page, read_page))| {
                    let same = page.data_type() == read_page.data_type();
                    match decimal(own) && decimal(read) {
                        true => converts || (same && !computed),
                        false => same && kind(own) == kind(read),
                    }
                },
            )
    }

    /// The columns of `types`, each with its name, as a member over a native
    /// executor that hands them up reads them.
    pub(super) fn of_types(types: &[(String, FieldType)]) -> Option<Self> {
        let column = |(name, ty): &(String, FieldType)| {
            let sql_type = field_type(ty).or_decline_as("R24", "input.field_type")?;
            Some((name.clone(), sql_type))
        };
        let mut output = Self {
            fields: types.iter().map(column).collect::<Option<_>>()?,
            layouts: Vec::new(),
            computed: vec![false; types.len()],
        };
        let fields = output.logical_fields();
        output.layouts = page_layouts(LogicalSchema::new(&fields).ok()?);
        Some(output)
    }

    /// Its columns, and then those of `more`.
    pub(super) fn with(&self, more: &Self) -> Self {
        // No layouts at all are the default ones.
        let layouts = |output: &Self| {
            let columns = 0..output.fields.len();
            let layout = |at| output.layouts.get(at).copied().unwrap_or_default();
            columns.map(layout).collect::<Vec<_>>()
        };
        Self {
            fields: [&*self.fields, &more.fields].concat(),
            layouts: [layouts(self), layouts(more)].concat(),
            computed: [&*self.computed, &more.computed].concat(),
        }
    }

    /// The same columns by the names of `schema`, as [`Self::of_input`] names
    /// them; `None` where that has another number of them.
    pub(super) fn named(mut self, schema: &Schema) -> Option<Self> {
        if self.fields.len() != schema.columns.len() {
            return None;
        }
        for ((name, _), column) in self.fields.iter_mut().zip(&schema.columns) {
            name.clone_from(&column.orig_name);
        }
        Some(self)
    }

    /// What a Limit over it that hands up `columns` hands the member above.
    pub(super) fn limited(&self, columns: &[usize]) -> Option<Self> {
        let fields = columns
            .iter()
            .map(|&at| self.fields.get(at).cloned())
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

    /// The native child output `input` as a member over it reads it; `None`
    /// where TiForth cannot declare it (R24). A stored DECIMAL has the digits
    /// of its declaration and no more, so its values take the storage of its
    /// precision; a computed one keeps the words of its cell.
    pub(super) fn of_input(input: &ExecutorMeta) -> Option<Self> {
        let fields = input_fields_from(input.schema(), input.ret_field_types(), field_type)?;
        let mut layouts = page_layouts(declared_input(&fields)?);
        for (at, layout) in layouts.iter_mut().enumerate() {
            if input.is_stored(at) {
                *layout = PhysicalLayout::default();
            }
        }
        Some(Self {
            computed: vec![false; fields.len()],
            fields: fields
                .iter()
                .map(|field| (field.name.to_owned(), field.sql_type))
                .collect(),
            layouts,
        })
    }
}

/// The outputs of a Projection that are times of another type than the plan
/// declares their columns, by position: the type of their values. Go prints a
/// time by its own type, which its cell holds, and not by its column's.
type TimeOutputs = Vec<(usize, (TimeType, i64))>;

/// The [`TimeOutputs`] of `outputs`, declared as `columns`.
fn time_outputs<'a>(
    outputs: &[(String, BoundExpression)],
    columns: impl IntoIterator<Item = &'a FieldType>,
) -> TimeOutputs {
    let own = |bound: &BoundExpression, column: &FieldType| {
        let kind = bound.result_type().sql_type.kind;
        let own = match kind {
            SqlKind::Date => (TimeType::Date, 0),
            SqlKind::DateTime { fsp } => (TimeType::DateTime, i64::from(fsp)),
            SqlKind::Timestamp { fsp } => (TimeType::Timestamp, i64::from(fsp)),
            _ => return None,
        };
        field_type(column)
            .is_none_or(|column| column.kind != kind)
            .then_some(own)
    };
    outputs
        .iter()
        .zip(columns)
        .enumerate()
        .filter_map(|(index, ((_, bound), column))| Some((index, own(bound, column)?)))
        .collect()
}

/// What a segment its plan keeps holds of a Projection's, a Selection's or an
/// Expand's [`Binding`] for every execution of the plan (#refine:#189): no
/// statement and no execution state. The outer-row columns and the parameters its
/// expressions read are slots each execution supplies the values of (D1).
pub(super) struct PlannedBinding {
    operator: PlannedOperator,
    output_schema: SchemaRef,
    computed_outputs: Vec<bool>,
    time_outputs: TimeOutputs,
    input_layouts: Vec<PhysicalLayout>,
    #[cfg(test)]
    signatures: Vec<ScalarFuncSig>,
    correlated: Option<tiforth_binding::CorrelatedSlots>,
    parameters: tiforth_binding::ParameterSlots,
    /// A Projection's: the output it hands the member above it, as the cut
    /// declared it (`declare_output`); `None` where it cannot be declared. An
    /// Expand's, as it was bound.
    declared_output: Option<MemberOutput>,
}

enum PlannedOperator {
    Projection(Arc<BoundProjection>),
    Selection(Arc<BoundSelection>),
    Expand(Arc<expand::BoundExpand>),
}

impl PlannedBinding {
    /// Whether other operators can run in one fragment with it: it depends on
    /// no session effect and never suspends. Either way it can open again for
    /// each outer row, task or iteration.
    pub(super) fn can_chain(&self) -> bool {
        match &self.operator {
            PlannedOperator::Projection(projection) => chains(&projection.requirements),
            PlannedOperator::Selection(selection) => chains(&selection.requirements),
            PlannedOperator::Expand(_) => true,
        }
    }

    /// Whether an output is more than a column of its input. Without one,
    /// several tasks have nothing to share.
    pub(super) fn computes(&self) -> bool {
        self.computed_outputs.contains(&true)
    }

    pub(super) fn is_selection(&self) -> bool {
        matches!(self.operator, PlannedOperator::Selection(_))
    }

    /// Whether it is a Selection whose native executor hands up one row for
    /// each Next (Go `SelectionExec.unBatchedNext`).
    pub(super) fn selects_row_by_row(&self) -> bool {
        matches!(&self.operator, PlannedOperator::Selection(selection) if selection.row_by_row())
    }

    /// Whether TiForth runs it on its first task only: a call of it asks for
    /// a host service (`Projection::requires_ordered_lane`,
    /// `Binding::session_config`), be it a session effect or not, or it hands
    /// on full pages.
    pub(super) fn on_one_task(&self) -> bool {
        match &self.operator {
            PlannedOperator::Projection(projection) => {
                !projection.requirements.services().is_empty()
            }
            PlannedOperator::Selection(selection) => selection.on_one_task(),
            PlannedOperator::Expand(_) => false,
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
        let PlannedOperator::Projection(projection) = &self.operator else {
            return None;
        };
        let outputs = &projection.outputs;
        let schema = plan.schema()?;
        if schema.columns.len() != outputs.len() {
            return None;
        }
        let mut declared = MemberOutput {
            fields: Vec::with_capacity(outputs.len()),
            layouts: Vec::with_capacity(outputs.len()),
            computed: self.computed_outputs.clone(),
        };
        for (column, (name, bound)) in schema.columns.iter().zip(outputs) {
            let sql_type = field_type(column.ret_type.as_ref()?)?;
            if bound.result_type().sql_type != sql_type {
                return None;
            }
            // The name its pages carry, which an aggregate over it checks.
            declared.fields.push((name.clone(), sql_type));
            declared.layouts.push(bound.physical_layout());
        }
        Some(declared)
    }

    /// The output an Expand hands the member above it.
    pub(super) fn declared_output(&self) -> Option<MemberOutput> {
        self.declared_output.clone()
    }

    /// The slots it reads: those a member bound over it in its segment starts
    /// from.
    pub(super) fn slots(&self) -> RuntimeSlots {
        RuntimeSlots {
            correlated: self.correlated.clone(),
            parameters: self.parameters.clone(),
        }
    }

    /// The bound operator, for one execution.
    fn stage_operator(&self) -> StageOperator {
        match &self.operator {
            PlannedOperator::Projection(bound) => StageOperator::Projection(bound.clone()),
            PlannedOperator::Selection(bound) => StageOperator::Selection(bound.clone()),
            PlannedOperator::Expand(bound) => StageOperator::Expand(bound.clone()),
        }
    }

    /// This binding alone, as bound, for an execution of `ctx`'s statement.
    #[cfg(test)]
    fn with_statement(&self, ctx: &crate::StmtContext) -> Result<Binding, DriverError> {
        Ok(Binding {
            stages: vec![FragmentStage::new(0, self.stage_operator())],
            output_schema: self.output_schema.clone(),
            computed_outputs: self.computed_outputs.clone(),
            time_outputs: self.time_outputs.clone(),
            input_layouts: self.input_layouts.clone(),
            statement_policy: (statement_context(ctx)?, ctx.clone()),
            #[cfg(test)]
            signatures: self.signatures.clone(),
            correlated: self.correlated.clone(),
            place: Place::Whole,
        })
    }
}

/// A fragment segment's member: its plan node and its binding.
pub(super) type FragmentMember<'a> = (&'a PhysicalPlan, MemberBinding<'a>);

/// How a member of a fragment is bound.
#[derive(Clone, Copy)]
pub(super) enum MemberBinding<'a> {
    Bound(&'a PlannedBinding),
    /// A Limit, a MaxOneRow, a Shuffle or its receiver binds nothing: it hands
    /// on columns of what it reads, this output.
    Passing(&'a MemberOutput),
}

impl<'a> MemberBinding<'a> {
    fn planned(self) -> Option<&'a PlannedBinding> {
        match self {
            Self::Bound(planned) => Some(planned),
            Self::Passing(_) => None,
        }
    }
}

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
    #[cfg(test)]
    let signatures = members
        .iter()
        .rev()
        .filter_map(|(_, binding)| binding.planned())
        .flat_map(|planned| planned.signatures.iter().copied())
        .collect();
    for (plan, binding) in members.iter().rev() {
        let planned = binding.planned();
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
            (PhysicalPlan::MaxOneRow(_), None) => StageOperator::MaxOneRow,
            (PhysicalPlan::Shuffle(_) | PhysicalPlan::ShuffleReceiver(_), None) => {
                StageOperator::Shuffle
            }
            (_, Some(planned)) => planned.stage_operator(),
            (_, None) => return Err(internal("a TiForth fragment member has no binding")),
        };
        let below_root = place.feeds_aggregate() || stages.len() + 1 < members.len();
        let output = match (plan, planned) {
            (PhysicalPlan::Projection(_) | PhysicalPlan::Expand(_), Some(planned))
                if below_root =>
            {
                Some(StageOutput {
                    declared: planned.declared_output.clone().ok_or_else(|| {
                        internal("a TiForth fragment member below another declared no output")
                    })?,
                    meta: meta(ctx, plan, plan_schema(plan)?),
                })
            }
            (PhysicalPlan::Limit(limit), None) if below_root => match &operator {
                StageOperator::Limit {
                    columns: Some(columns),
                    ..
                } => {
                    let declared = match binding {
                        MemberBinding::Passing(read) => read.limited(columns),
                        _ => None,
                    };
                    Some(StageOutput {
                        declared: declared.ok_or_else(|| {
                            internal("a TiForth fragment member below another declared no output")
                        })?,
                        meta: limit_meta(
                            ctx,
                            plan,
                            limit.count,
                            super::tiforth_segments::executor_schema(plan)?,
                        ),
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
    // it, and hands up the output of its top bound one: a Limit, a MaxOneRow
    // or a Shuffle, which bind nothing, pass their input's columns on. A
    // bound member above the lowest Limit read the columns that Limit hands
    // up, not the native input's.
    let top = members.iter().find_map(|(_, binding)| binding.planned());
    let declared = |error| diagnostic(&ctx.statement_memory(), format!("{error:?}"));
    let fields = input_fields(input)
        .ok_or_else(|| internal("a TiForth fragment input has no TiForth fields"))?;
    let schema = LogicalSchema::new(&fields).map_err(declared)?;
    let (input_layouts, input_computed) = match members.last().map(|(_, binding)| *binding) {
        Some(MemberBinding::Bound(lowest)) => (lowest.input_layouts.clone(), None),
        Some(MemberBinding::Passing(read)) => (read.layouts.clone(), Some(&read.computed)),
        None => return Err(internal("an empty TiForth segment")),
    };
    let (mut output_schema, mut computed_outputs) = match top {
        Some(top) => (top.output_schema.clone(), top.computed_outputs.clone()),
        None => {
            let output = page_schema(schema.with_layouts(&input_layouts).map_err(declared)?);
            (
                Arc::new(with_plan_nullability(
                    &output,
                    input.ret_field_types().iter().map(nullable),
                )),
                input_computed.map_or_else(|| vec![false; fields.len()], Vec::clone),
            )
        }
    };
    // Each Limit above that member hands up its own columns, and a MaxOneRow
    // a row of NULLs for an empty input.
    let above = stages
        .iter()
        .rposition(|stage| stage.holds_input() || stage.is_projection())
        .map_or(0, |at| at + 1);
    for stage in &stages[above..] {
        match &stage.operator {
            StageOperator::Limit {
                columns: Some(columns),
                ..
            } => {
                let schema = output_schema.project(columns);
                output_schema = Arc::new(schema.map_err(|error| internal(&error.to_string()))?);
                computed_outputs = columns.iter().map(|&at| computed_outputs[at]).collect();
            }
            StageOperator::MaxOneRow => {
                let nullable = computed_outputs.iter().map(|_| true);
                output_schema = Arc::new(with_plan_nullability(&output_schema, nullable));
            }
            _ => {}
        }
    }
    let binding = Binding {
        stages,
        output_schema,
        computed_outputs,
        // A Limit above a Projection reads the columns it declares, so each
        // has its column's type then (`output_declaration`).
        time_outputs: top.map_or_else(Vec::new, |top| top.time_outputs.clone()),
        input_layouts,
        statement_policy: (statement_context(ctx)?, ctx.clone()),
        #[cfg(test)]
        signatures,
        correlated: top.and_then(|top| top.correlated.clone()),
        place,
    };
    let output = match root {
        PhysicalPlan::Projection(_) | PhysicalPlan::Expand(_) => plan_schema(root)?,
        // Over a Projection or an Expand: its schema, not the native input's.
        _ if (binding.stages.iter()).any(|stage| stage.is_projection() || stage.is_expand()) => {
            super::tiforth_segments::executor_schema(root)?
        }
        // Of the top member with a schema of its own, as a Limit that hands up
        // fewer columns than it reads, or of the native input
        // (`unary_schema` at each).
        _ => members
            .iter()
            .find_map(|(plan, _)| plan.base().base.schema())
            .unwrap_or_else(|| input.schema())
            .clone(),
    };
    let output = match root {
        PhysicalPlan::MaxOneRow(_) => max_one_row_meta(ctx, root, output),
        _ => meta(ctx, root, output),
    };
    Ok((binding, output))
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

/// Go `buildMaxOneRow`: `SetInitCap(2)`, `SetMaxChunkSize(2)`.
const MAX_ONE_ROW_CHUNK: usize = 2;

/// The meta of the native MaxOneRowExec of `plan`, of the output `schema`.
pub(super) fn max_one_row_meta(
    ctx: &crate::StmtContext,
    plan: &PhysicalPlan,
    schema: Schema,
) -> ExecutorMeta {
    let (rows, id) = (MAX_ONE_ROW_CHUNK, i64::from(plan.id()));
    ExecutorMeta::new(schema, id, rows, rows).with_alloc_pool(ctx.chunk_allocator())
}

/// This execution's values of the parameters a fragment's `members` read,
/// root first: the slots of its top bound member, bound over each bound
/// member's expressions from the lowest up.
pub(super) fn fragment_parameters(
    members: &[FragmentMember<'_>],
    statement: &crate::StatementMemory,
) -> Result<Vec<tiforth_functions::scalar::Scalar<'static>>, ExecError> {
    let Some(top) = members.iter().find_map(|(_, binding)| binding.planned()) else {
        return Ok(Vec::new());
    };
    let sources = members
        .iter()
        .rev()
        .filter(|(_, binding)| binding.planned().is_some())
        .map(|(plan, _)| plan_expressions(plan).unwrap_or_default())
        .collect::<Vec<_>>();
    top.parameters
        .values(&sources)
        .map_err(|error| diagnostic(statement, error))
}

/// The executor of a fragment segment, its `members` root first, over
/// `child`, its built native input, for an execution of `ctx`'s statement
/// (#refine:#189). A fragment with a Limit or a MaxOneRow runs one task. Records the
/// segment's route receipt.
pub(super) fn lower_fragment(
    members: &[FragmentMember<'_>],
    child: Box<dyn Executor>,
    chain_cut: Option<&'static str>,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
) -> Result<Box<dyn Executor>, DriverError> {
    let root = members
        .first()
        .map(|(plan, _)| *plan)
        .ok_or_else(|| DriverError::from(ExecError::internal("an empty TiForth segment")))?;
    let lowest = members.last().map_or(root, |(plan, _)| *plan);
    let input_plan = only_child(lowest)?;
    let max_chunk_size = ctx.executor_chunk_sizes().1;
    let native_workers =
        |plan: &PhysicalPlan| super::native_projection_workers(plan, max_chunk_size, ctx, state);
    let (mut binding, output) =
        fragment_binding(members, child.as_ref(), ctx, native_workers, Place::Whole)?;
    let parameters = fragment_parameters(members, &ctx.statement_memory())?;
    let folded: Vec<&PhysicalPlan> = members.iter().skip(1).map(|(plan, _)| *plan).collect();
    let boundary = Arc::<Boundary>::default();
    let covered = binding.cover(|id| state.segment_stats(id));
    let mut route = super::tiforth_route_stats::RouteStats::default();
    for stats in covered {
        route = route.segment(Some(stats));
    }
    for stage in binding.stages.iter().filter(|stage| stage.is_projection()) {
        route = route.projection_concurrency(state, stage.id, stage.native_workers);
    }
    let tasks = binding.pull_tasks(child.as_ref(), ctx)?;
    let mut fragment = binding.fragment_at(
        child,
        output,
        ctx.statement_memory(),
        input_plan.id(),
        root.id(),
        tasks,
        parameters,
        &boundary,
        &members.iter().map(|(plan, _)| *plan).collect::<Vec<_>>(),
    )?;
    fragment.cte_delta = matches!(input_plan, PhysicalPlan::CTETable(_));
    let executor = route
        .boundary(state, &ctx.statement_memory(), root.id(), &boundary)
        .wrap(Box::new(fragment));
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
            PlannedOperator::Projection(projection) => {
                let names = projection.outputs.iter().map(|(name, _)| name);
                binding.field("outputs", &names.collect::<Vec<_>>())
            }
            PlannedOperator::Selection(selection) => {
                binding.field("predicates", &selection.predicate.len())
            }
            PlannedOperator::Expand(expand) => binding.field("expand", expand),
        };
        binding
            .field("output_schema", &self.output_schema)
            .field("computed_outputs", &self.computed_outputs)
            .field("time_outputs", &self.time_outputs)
            .field("input_layouts", &self.input_layouts.len())
            .field("can_chain", &self.can_chain())
            .field("correlated", &self.correlated)
            .field("parameters", &self.parameters)
            .finish()
    }
}

/// Whether a binding with `requirements` depends on no session effect and
/// never suspends.
fn chains(requirements: &FunctionRequirements) -> bool {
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

/// The Projection `plan` bound for a segment its plan keeps, over `read`: its
/// native child's output ([`MemberOutput::of_input`]) or, over the member
/// below it in its fragment, that member's declared output (C1b). The
/// expressions are the native projection's, resolved against the child's plan
/// schema; they keep their parameter markers, and each parameter and deferred
/// constant binds as a runtime input in `slots` (D1). The binding keeps no
/// statement. Names and SQL text do not select a route.
pub(super) fn plan_projection(
    plan: &PhysicalPlan,
    read: &MemberOutput,
    expressions: &mut [Expression],
    output: &ExecutorMeta,
    ctx: &crate::StmtContext,
    mut slots: RuntimeSlots,
) -> Result<Option<PlannedBinding>, DriverError> {
    bind_projection(
        expressions,
        physical_result_columns(plan, output.schema()),
        read,
        ctx,
        slots.correlated,
        Some(&mut slots.parameters),
    )
}

/// The TiForth session services this statement can bind.
pub(super) fn session_capabilities(
    ctx: &crate::StmtContext,
) -> tiforth_functions::scalar::SessionCapabilities {
    tiforth_sql_functions::capabilities(ctx)
}

/// The end of a binding whose binder refused an expression of its `stage`:
/// the stage stays native, or the statement fails
/// ([`tiforth_routes::note_refusal`]).
fn refused<T>(
    stage: &'static str,
    refusal: tiforth_binding::Refusal,
) -> Result<Option<T>, DriverError> {
    tiforth_routes::note_refusal(stage, &refusal)?;
    tiforth_routes::report_fallback(stage, refusal);
    Ok(None)
}

/// The expressions a Projection or Selection plan node holds.
fn plan_expressions(plan: &PhysicalPlan) -> Option<&[Expression]> {
    match plan {
        PhysicalPlan::Projection(projection) => Some(projection.exprs.as_slice()),
        PhysicalPlan::Selection(selection) => Some(selection.conditions.as_slice()),
        _ => None,
    }
}

/// The one record of a delegation that stays native because the binder
/// refused an expression. Binding follows the statement switch.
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

/// The calls of `expressions`, each before its arguments.
#[cfg(test)]
fn call_signatures(expressions: &[Expression]) -> Vec<ScalarFuncSig> {
    fn collect(expr: &Expression, signatures: &mut Vec<ScalarFuncSig>) {
        if let Expression::ScalarFunction(f) = expr {
            signatures.push(f.pb_code());
            for child in f.args.iter() {
                collect(child, signatures);
            }
        }
    }
    let mut signatures = Vec::new();
    for expr in expressions {
        collect(expr, &mut signatures);
    }
    signatures
}

fn bind_projection(
    expressions: &mut [Expression],
    outputs: Vec<(String, FieldType)>,
    read: &MemberOutput,
    ctx: &crate::StmtContext,
    mut correlated: Option<tiforth_binding::CorrelatedSlots>,
    mut parameters: Option<&mut tiforth_binding::ParameterSlots>,
) -> Result<Option<PlannedBinding>, DriverError> {
    // The host planner also represents column reordering and duplication as
    // a physical Projection. Bind those expressions against the same input.
    if expressions.is_empty() {
        return Ok(tiforth_routes::impossible("projection.no_expressions"));
    }
    if expressions.len() != outputs.len() {
        return Ok(tiforth_routes::impossible("projection.output_count"));
    }
    let fields = read.logical_fields();
    let Some(input) = read.input(&fields) else {
        return Ok(None);
    };
    tiforth_sql_functions::install();
    let attached = tiforth_binding::attach(
        expressions,
        input,
        tiforth_binding::AttachOptions {
            capabilities: Some(tiforth_sql_functions::capabilities(ctx)),
            correlated: correlated.as_mut(),
            parameters: parameters.as_deref_mut(),
        },
    );
    let (bound, requirements) = match attached {
        Ok(attached) => attached,
        Err(refusal) => return refused("Projection", refusal),
    };
    let (names, columns): (Vec<_>, Vec<_>) = outputs.into_iter().unzip();
    let outputs = names
        .into_iter()
        .zip(&columns)
        .zip(expressions.iter().zip(bound))
        .enumerate()
        .map(|(index, ((name, native), (expr, bound)))| {
            tiforth_binding::output(index, expr, bound, native).map(|bound| (name, bound))
        })
        .collect::<Result<Vec<_>, _>>();
    let outputs = match outputs {
        Ok(outputs) => outputs,
        Err(refusal) => return refused("Projection", refusal),
    };
    let output_schema = Projection::<TiForthTypes>::bound_output_schema(&outputs)
        .map_err(|error| ExecError::internal(format!("TiForth Projection output: {error}")))?;
    let output_schema = with_plan_nullability(&output_schema, columns.iter().map(nullable));
    Ok(Some(PlannedBinding {
        time_outputs: time_outputs(&outputs, &columns),
        operator: PlannedOperator::Projection(BoundProjection::new(outputs, requirements)),
        output_schema: Arc::new(output_schema),
        computed_outputs: expressions
            .iter()
            .map(|expr| match expr {
                // Native cells where the member below passed them through.
                Expression::Column(column) => usize::try_from(column.index)
                    .ok()
                    .and_then(|at| read.computed.get(at).copied())
                    .unwrap_or(true),
                _ => true,
            })
            .collect(),
        input_layouts: read.layouts.clone(),
        #[cfg(test)]
        signatures: call_signatures(expressions),
        correlated,
        parameters: parameters.as_deref().cloned().unwrap_or_default(),
        declared_output: None,
    }))
}

/// A Selection bound for a segment its plan keeps, over its child
/// output: the child's plan schema `input_schema` and result types
/// `input_types`, as `read` lays them out. `output` is the Selection's own
/// schema. As for [`plan_projection`], its filters keep their parameter
/// markers and bind their parameters as runtime inputs in `slots`.
/// `full_pages`: whether it hands on pages as full as the native one's.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_selection(
    input_schema: &Schema,
    input_types: &[FieldType],
    read: &MemberOutput,
    filters: &mut [Expression],
    output: &Schema,
    ctx: &crate::StmtContext,
    mut slots: RuntimeSlots,
    full_pages: bool,
) -> Result<Option<PlannedBinding>, DriverError> {
    let fields = read.logical_fields();
    let Some(input) = read.input(&fields) else {
        return Ok(None);
    };
    let Some((predicate, requirements)) = bind_predicate(
        input_schema,
        input_types,
        filters,
        output,
        input,
        ctx,
        slots.correlated.as_mut(),
        Some(&mut slots.parameters),
    )?
    else {
        return Ok(None);
    };
    Ok(Some(PlannedBinding {
        operator: PlannedOperator::Selection(BoundSelection::new(
            predicate,
            requirements,
            full_pages,
        )),
        // The Selection's output is its input columns, under the plan's
        // nullability (`bind_predicate` checks they are the child's).
        output_schema: Arc::new(with_plan_nullability(
            &page_schema(input),
            input_types.iter().map(nullable),
        )),
        computed_outputs: read.computed.clone(),
        time_outputs: Vec::new(),
        input_layouts: read.layouts.clone(),
        #[cfg(test)]
        signatures: call_signatures(filters),
        correlated: slots.correlated,
        parameters: slots.parameters,
        declared_output: None,
    }))
}

/// The predicate of a Selection without a condition: Go's
/// `VectorizedFilter` keeps every row then.
fn every_row() -> BoundExpression {
    let boolean = tiforth_types::SqlType::new(SqlKind::Boolean).expect("the boolean type");
    BoundExpression::literal(
        boolean,
        tiforth_functions::scalar::Scalar::Boolean(Some(true)),
    )
    .expect("a boolean literal")
}

/// The Selection's `filters` over `input`, the TiForth fields of its child
/// output `input_schema` and `input_types`, and what they ask of the session.
/// Its `output` is that child output unchanged.
#[allow(clippy::too_many_arguments)]
fn bind_predicate(
    input_schema: &Schema,
    input_types: &[FieldType],
    filters: &mut [Expression],
    output: &Schema,
    input: LogicalSchema<'_>,
    ctx: &crate::StmtContext,
    correlated: Option<&mut tiforth_binding::CorrelatedSlots>,
    parameters: Option<&mut tiforth_binding::ParameterSlots>,
) -> Result<Option<(Vec<BoundExpression>, FunctionRequirements)>, DriverError> {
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
        return Err(ExecError::internal("TiForth Selection: its output is not its input").into());
    }
    if filters.is_empty() {
        return Ok(Some((vec![every_row()], FunctionRequirements::default())));
    }
    tiforth_sql_functions::install();
    let attached = tiforth_binding::attach(
        filters,
        input,
        tiforth_binding::AttachOptions {
            capabilities: Some(tiforth_sql_functions::capabilities(ctx)),
            correlated,
            parameters,
        },
    );
    let (predicates, requirements) = match attached {
        Ok(attached) => attached,
        Err(refusal) => return refused("Selection", refusal),
    };
    let predicates = predicates
        .into_iter()
        .map(predicate_truth)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| ExecError::internal(format!("TiForth Selection condition: {error:?}")))?;
    Ok(Some((predicates, requirements)))
}

impl Binding {
    /// The number of its stages below the segment's root.
    fn below_root(&self) -> usize {
        match self.place.feeds_aggregate() {
            true => self.stages.len(),
            false => self.stages.len().saturating_sub(1),
        }
    }

    /// The output stage `at` reads: that of the Projection, the Expand or the
    /// Limit that hands up other columns than it reads, below it; `None` where
    /// it reads the native input's columns.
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

    /// The Selection stage whose native SelectionExec fills its parent's
    /// chunk across its child's chunks, under the ProjectionExecs above it
    /// too (whose Next hands that chunk up as it is): the writer fills its
    /// chunk across pages as that one does.
    /// None below a MaxOneRow, which hands up one row, and where that one
    /// does too (`PlannedBinding::selects_row_by_row`).
    fn filling_selection(&self) -> Option<usize> {
        let filling = self.stages.iter().rposition(FragmentStage::is_selection);
        filling.filter(|&at| {
            !self.stages[at].selects_row_by_row() && self.max_one_row().is_none_or(|top| at > top)
        })
    }

    /// The Selection on full pages the host's Next reaches, if any: the
    /// members above it, but for a Limit, ask it for the rows the host asks
    /// for with each Next, and hand its chunk up as it is. One below another
    /// is asked for full chunks.
    fn asked_selection(&self) -> Option<usize> {
        self.filling_selection()
            .filter(|&at| !self.place.feeds_aggregate() && self.stages[at].hands_on_full_pages())
    }

    /// The top MaxOneRow stage, if any.
    fn max_one_row(&self) -> Option<usize> {
        let stages = self.stages.iter();
        stages
            .rev()
            .position(|stage| matches!(stage.operator, StageOperator::MaxOneRow))
            .map(|below_top| self.stages.len() - 1 - below_top)
    }

    /// The initial and the largest number of rows in the chunks the native
    /// executors below the root read into, where `meta` is the root's: a
    /// MaxOneRowExec's own hold two rows.
    fn input_chunk_sizes(&self, meta: &ExecutorMeta) -> (usize, usize) {
        match self.stages.last().map(|root| &root.operator) {
            Some(StageOperator::MaxOneRow) => self.statement_policy.1.executor_chunk_sizes(),
            _ => (meta.init_cap(), meta.max_chunk_size()),
        }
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
                // An Expand asks for as many rows as it is, and hands them up
                // once per level.
                StageOperator::Selection { .. }
                | StageOperator::MaxOneRow
                | StageOperator::Expand(_)
                | StageOperator::Shuffle => None,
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
        // A join hands up pages of its own size, too.
        let mut exact = self.place.reads_aggregate() || self.place == Place::AboveHashJoin;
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

    /// The fragment route's tasks: as many as the native ProjectionExecs its
    /// Projections stand for have workers (`tiforth_tasks`), the most of
    /// them, but one with a Limit, which counts its rows in order, for one
    /// with a MaxOneRow, which reads no row after the second, and for a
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
        let limited = self.stages.iter().any(|stage| {
            matches!(
                stage.operator,
                StageOperator::Limit { .. } | StageOperator::MaxOneRow
            )
        });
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
            return Ok(1);
        }
        Ok(tasks)
    }

    /// The program of `projection`, the member at stage `at`, over the
    /// fragment's native `input`, which every execution of the plan reads
    /// alike. The member above it sees physical validity, and the host checks
    /// the declared output as it receives the rows (`write_page`).
    fn projection_program<'a>(
        &self,
        at: usize,
        projection: &'a BoundProjection,
        input: LogicalSchema<'_>,
    ) -> Result<&'a ProjectionPlan, String> {
        compiled(&projection.program, input, || {
            self.over_input(at, input, |input| {
                ProjectionPlan::compile(&projection.outputs, input)
            })
        })
    }

    /// The program of `selection`, the member at stage `at`, as
    /// [`Self::projection_program`].
    fn selection_program<'a>(
        &self,
        at: usize,
        selection: &'a BoundSelection,
        input: LogicalSchema<'_>,
    ) -> Result<&'a Arc<selection_pipe::SelectionPlan>, String> {
        compiled(&selection.program, input, || {
            self.over_input(at, input, |input| {
                selection_pipe::SelectionPlan::compile(&selection.predicate, input)
            })
        })
    }

    /// `config` with the session services a Selection or a Projection of
    /// `requirements` enters.
    fn session_config(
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

    /// Whether TiForth runs one of this binding's members on its first task
    /// only: a Selection (`BoundSelection::on_one_task`), or a Projection
    /// (`Projection::requires_ordered_lane`), asked of the Projections a run
    /// over `child` builds. One TiForth refuses to compile
    /// is not refused here: its run's open reports that refusal, as at one
    /// task.
    fn requires_ordered_lane(
        &self,
        child: &dyn Executor,
        ctx: &crate::StmtContext,
    ) -> Result<bool, ExecError> {
        let one_task = |stage: &FragmentStage| matches!(&stage.operator, StageOperator::Selection(selection) if selection.on_one_task());
        if self.stages.iter().any(one_task) {
            return Ok(true);
        }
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
            let StageOperator::Projection(projection) = &stage.operator else {
                return false;
            };
            let config = self.session_config(
                &projection.requirements,
                ExpressionConfig::default(),
                Default::default(),
            );
            self.projection_program(at, projection, input)
                .ok()
                .map(|plan| Projection::<TiForthTypes>::from_bound(plan, memory.clone(), 0))
                .and_then(|projection| projection.with_config(config).ok())
                .is_some_and(|projection| projection.requires_ordered_lane())
        }))
    }

    /// The fragment route at `tasks` BP tasks: 1 for a Selection, whose native
    /// executor is serial. Its conversions count in `boundary`, and its
    /// Projections stand for the native ProjectionExecs they were lowered
    /// for (`FragmentStage::native_workers`).
    /// A binding for reopening reads the outer row from this build's cells:
    /// those the plan nodes it was bound from, `plans`, hold
    /// (`CorrelatedSlots::resolve`), read as each round opens; every round
    /// reads this execution's `parameters`.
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
        let mut fragment = self.with_child(reader, meta, statement, reader_id, operator_id, tasks);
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
                Ok(inner::Bindings {
                    parameters: parameters.clone(),
                    correlated,
                })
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
    #[cfg(test)]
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
        self.with_child(reader, meta, statement, reader_id, operator_id, tasks)
    }

    fn with_child(
        mut self,
        reader: Box<dyn Executor>,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
        tasks: usize,
    ) -> SqlFragment {
        debug_assert!(
            tasks == 1 || self.first_projection().is_some() || self.place != Place::Whole,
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
            (false, false) if self.stages.iter().any(FragmentStage::is_expand) => "Expand",
            (false, false) if self.max_one_row().is_some() => "MaxOneRow",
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
            template: None,
            reserve: None,
            reader: Arc::new(Mutex::new(FragmentRead {
                kept: None,
                host: Default::default(),
                reader,
                statement: statement.clone(),
                label,
                ids: ids.clone(),
                edge: 0,
                unopened: false,
                input: None,
                _held: Vec::new(),
            })),
            meta,
            statement,
            label,
            ids,
            sql_error: Default::default(),
            serial: None,
            run: None,
            simple: None,
            output_check: OutputCheck::default(),
            boundary: Arc::default(),
            tasks: tasks.max(1),
            pipes_later: false,
            #[cfg(test)]
            hooks: Default::default(),
        }
    }
}

/// How the native ProjectionExec a TiForth Projection route stands for
/// charges its own chunks (`projection.rs`). The route charges that as the
/// floor of its one charge (`ChargeFloor`): `max(floor, live)`, live being
/// what the route itself holds (the Projection's own child chunk and its
/// pages), so it never adds the two.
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
    #[cfg(test)]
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

    /// The floor at Open, and the floor the first Next sets. `first_chunk`:
    /// the bytes the native child's `new_first_chunk` takes. `child_chunk`:
    /// on the serial path, the bytes of the native child chunk as opened,
    /// when the route does not hold that chunk itself; 0 when it does, its
    /// chunk being live bytes that change as the native one's do.
    fn floors(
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
/// and capacities, at the same points, and none where they take none. After
/// a route that returned none, an IndexLookUp took 2 to 4.6 times as many
/// new ones (#229). Every TiForth route that reads a native child takes its
/// chunks of that child's rows by this rule, through [`ChildChunks`].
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
    /// Anew for every read, the read that ends the input included, at the
    /// HashJoin V1 build's capacities (Go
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
/// it drops, as native holds them. Beside the chunks of the child's rows, the
/// native serial ProjectionExec over a HashAgg the route covers takes one of
/// the HashAgg's types, and the route takes it as well.
#[derive(Clone)]
pub(super) struct ChildChunks {
    read: ChildChunk,
    cadence: Cadence,
    held: Vec<ChunkCap>,
    // Held after `held`, of other types than the child's: a serial
    // ProjectionExec's over the covered HashAgg (the HashAgg's output, at
    // its init cap).
    held_typed: Vec<(Vec<FieldType>, usize)>,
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
            pool: None,
            init_cap: 0,
            max_chunk_size: 0,
            next_cap: 0,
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

    /// The chunk a read goes into: at Open, or for every read.
    pub(super) fn take_read(&self, child: &dyn Executor) -> Chunk {
        match self.cadence {
            Cadence::Open => self.read.take(child),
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

/// Where a fragment's or an aggregate's native child chunk is charged.
pub(super) enum ChunkCharge {
    /// A native Selection's child chunk, as `SelectionExec` charges it.
    Tracker(Arc<tidb_memory::Tracker>),
    /// The Projection's own child chunk, or that of an operator that opens
    /// again and again: live bytes of its charge, `bytes` of them so far.
    Floor { floor: Arc<ChargeFloor>, bytes: i64 },
}

impl ChunkCharge {
    /// On `tracker`, or on `floor`, a charge on it that keeps a reserve.
    pub(super) fn on(
        tracker: &Arc<tidb_memory::Tracker>,
        floor: Option<&Arc<ChargeFloor>>,
    ) -> Self {
        match floor {
            Some(floor) => Self::Floor {
                floor: floor.clone(),
                bytes: 0,
            },
            None => Self::Tracker(tracker.clone()),
        }
    }

    pub(super) fn consume(&mut self, delta: i64) {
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
        if let Some(error) = hashjoin::lookup::native_error(&error) {
            return error;
        }
        if let Some(text) = go_kernel_text(&error) {
            return ExecError::internal(text);
        }
    }
    diagnostic(statement, error)
}

/// The native MaxOneRowExec's error, where a run ended at the second row of
/// a MaxOneRow.
pub(super) fn second_row_error(error: &ArrowError) -> Option<ExecError> {
    let ArrowError::ExternalError(cause) = error else {
        return None;
    };
    cause
        .is::<tiforth_operator::max_one_row::MoreThanOneRow>()
        .then(|| {
            tidb_exeerrors::ERR_SUBQUERY_MORE_THAN1_ROW
                .gen_with_stack_by_args(&[])
                .into()
        })
}

/// What a fragment whose run ended with `error` reports: that the statement
/// is stopped, or the condition of the member that failed, if it reported
/// one (`reported`).
fn fragment_error(
    statement: &crate::StatementMemory,
    reported: &Mutex<Option<tidb_terror::MysqlError>>,
    error: ArrowError,
) -> ExecError {
    let reported = reported.lock().unwrap().take();
    // The condition of a row behind the second one, which the native
    // executor does not reach.
    if let Some(error) = second_row_error(&error).filter(|_| statement.check().is_ok()) {
        return error;
    }
    match reported.filter(|_| statement.check().is_ok()) {
        Some(condition) => ExecError::Mysql(condition),
        None => run_error(statement, error),
    }
}

/// Go's text for a kernel failure that carries no MySQL condition, which the
/// client reads as 1105 (HY000).
fn go_kernel_text(error: &ArrowError) -> Option<String> {
    let ArrowError::ExternalError(cause) = error else {
        return None;
    };
    let program = cause.downcast_ref::<ProgramError>().or_else(|| {
        match cause.downcast_ref::<tiforth_operator::hash_join::HashJoinError>()? {
            tiforth_operator::hash_join::HashJoinError::Predicate(error) => Some(error),
            _ => None,
        }
    });
    program?.client_text()
}

// The native Chunk -> Arrow terminal. Every data/validity buffer is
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

// Convert the native reader's physical values only. Preserve original bytes;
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
/// ([`stamped_input_page`]). A route's bound input declares every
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

/// [`input_page`] of the Chunk columns `slots` only, field `i` of `schema`
/// (and of `native`, `carrier`) from column `slots[i]`, under the bound
/// `carrier`, a schema built once at bind time that differs from `schema` only
/// by nullable fields. A page whose NULLs the carrier admits takes `carrier`
/// itself, so the per-page cost is one reference count and no `Schema` or
/// `Field` is built. A page that stores a NULL in a field the carrier keeps
/// NOT NULL relaxes that field, as every input page does
/// ([`physical_validity_schema`]).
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
        // A column of the type NULL holds no value and no validity bitmap.
        if field.data_type() == &DataType::Null {
            columns.push(Arc::new(NullArray::new(rows)) as ArrayRef);
            continue;
        }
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
        write_selection_page(page, rows, output, native, req, checked)
    })
}

/// A pipe of a run of several tasks whose failure fails the run in the
/// order of the inputs (`host_run::InputOrderedFailure`): the native
/// ProjectionExec takes its workers' outputs in input order, so it returns
/// the error of the earliest input that failed, whichever failed first. The
/// error is the one its own task reported (`host_run::with_task_errors`):
/// the tasks report at once.
struct InputOrderedPipe {
    inner: SharedPipeOp<TiForthTypes>,
    failure: host_run::InputOrderedFailure,
    statement: crate::StatementMemory,
    // The route's slot for a reported error no task kept.
    sql_error: Arc<Mutex<Option<tidb_terror::MysqlError>>>,
    /// Where the warnings of the pipe go, if they are to follow the inputs
    /// too: they wait until the native operator would come to the input.
    warnings: Option<crate::StmtContext>,
    tasks: Vec<Mutex<OrderedTask>>,
}

/// What a task of an [`InputOrderedPipe`] waits with for its input's turn.
#[derive(Default)]
struct OrderedTask {
    warnings: Vec<tidb_terror::MysqlError>,
    returning: Option<Returning>,
    failing: Option<SpillFuture<()>>,
}

/// What the pipe has returned once the warnings of its task went to the
/// statement, where `turn` says that the native operator comes so far.
struct Returning {
    turn: SpillFuture<bool>,
    piped: Result<OpOutput<Batch>, ExecError>,
}

/// A pipe that yields holds no more warnings than this and those of one call.
const HELD_WARNINGS: usize = 4096;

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
        sql_error: &Arc<Mutex<Option<tidb_terror::MysqlError>>>,
    ) -> Vec<SharedPipeOp<TiForthTypes>> {
        pipes
            .into_iter()
            .map(|inner| Self::over(inner, tasks, failure, statement, sql_error, None))
            .collect()
    }

    /// `inner`, whose `warnings` wait for their input's turn as well.
    fn over(
        inner: SharedPipeOp<TiForthTypes>,
        tasks: usize,
        failure: &host_run::InputOrderedFailure,
        statement: &crate::StatementMemory,
        sql_error: &Arc<Mutex<Option<tidb_terror::MysqlError>>>,
        warnings: Option<crate::StmtContext>,
    ) -> SharedPipeOp<TiForthTypes> {
        Arc::new(Self {
            inner,
            failure: failure.clone(),
            statement: statement.clone(),
            sql_error: sql_error.clone(),
            warnings,
            tasks: (0..tasks).map(|_| Mutex::default()).collect(),
        })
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
        let mut local = self
            .tasks
            .get(thread)
            .ok_or_else(|| ArrowError::ComputeError(format!("no task {thread}")))?
            .lock()
            .unwrap();
        let OrderedTask {
            warnings,
            returning,
            failing,
        } = &mut *local;
        if returning.is_none() && failing.is_none() {
            let call = || host_run::with_task_errors(|| call(ctx));
            let (piped, reported) = match self.warnings {
                Some(_) => host_run::with_task_warnings(warnings, call),
                None => call(),
            };
            let piped = match piped {
                Ok(output) => {
                    if let Some(error) = reported {
                        *self.sql_error.lock().unwrap() = Some(error);
                    }
                    let holds = match output {
                        OpOutput::Blocked(_) | OpOutput::PipeYieldBack => true,
                        OpOutput::PipeYield => warnings.len() < HELD_WARNINGS,
                        _ => false,
                    };
                    if warnings.is_empty() || holds {
                        return Ok(output);
                    }
                    Ok(output)
                }
                Err(error) => Err(second_row_error(&error).unwrap_or_else(|| {
                    reported
                        .or_else(|| self.sql_error.lock().unwrap().take())
                        .map(ExecError::Mysql)
                        .unwrap_or_else(|| run_error(&self.statement, error))
                })),
            };
            match piped {
                Err(error) if warnings.is_empty() => {
                    *failing = Some(self.failure.fail(thread, error));
                }
                piped => {
                    let turn = self.failure.turn(thread);
                    *returning = Some(Returning { turn, piped });
                }
            }
        }
        if let Some(Returning { turn, .. }) = returning {
            let shown = match poll_spill(ctx, turn)? {
                SpillPoll::Blocked(resume) => return Ok(OpOutput::Blocked(resume)),
                SpillPoll::Ready(shown) => shown?,
            };
            let held = std::mem::take(warnings);
            if let Some(stmt) = self.warnings.as_ref().filter(|_| shown) {
                for warning in &held {
                    stmt.append_mysql_error(tidb_context::WarningLevel::Warning, warning);
                }
            }
            match returning.take().expect("a task that waited").piped {
                Ok(output) => return Ok(output),
                Err(error) => *failing = Some(self.failure.fail(thread, error)),
            }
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
    /// The Chunk column its first one goes to.
    first: usize,
    times: &'a [(usize, (TimeType, i64))],
}

#[derive(Clone, Copy)]
enum DecimalOutput<'a> {
    Aggregate(&'a [(usize, i32)]),
    Projection(&'a [bool]),
    Each(&'a [DecimalWrite]),
}

// Indexed by output position, independent of group-key and input positions.
// Go 455ad14a rounds at AppendFinalResult2Chunk, after merging work
// values. Partial SUM and AVG subtotals still feed another aggregate, and
// SUM(DISTINCT) returns its sum as added (func_sum.go:430).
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
                    !(descriptor.has_distinct && descriptor.base.name == names::SUM)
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

/// How a DECIMAL cell of a page becomes one of a Chunk.
#[derive(Clone, Copy)]
pub(super) enum DecimalWrite {
    Original,
    Computed,
    Rounded(i32),
}

impl<'a> PageOutput<'a> {
    /// Columns a stage hands on as its input's, `computed` or not.
    pub(super) fn passed(schema: &'a SchemaRef, computed: &'a [bool]) -> Self {
        Self {
            schema,
            decimals: DecimalOutput::Projection(computed),
            first: 0,
            times: &[],
        }
    }

    pub(super) fn aggregate(schema: &'a SchemaRef, scales: &'a [(usize, i32)]) -> Self {
        Self {
            schema,
            decimals: DecimalOutput::Aggregate(scales),
            first: 0,
            times: &[],
        }
    }

    /// The type of the times of output `index`, declared `column`.
    fn time_type(self, index: usize, column: &FieldType) -> Option<(TimeType, i64)> {
        match self.times.iter().find(|(at, _)| *at == index) {
            Some((_, own)) => Some(*own),
            None => tiforth_window_values::civil_kind(column)
                .map(|kind| (kind, column.decimal().max(0))),
        }
    }

    /// Each column as `cells` says.
    pub(super) fn each(schema: &'a SchemaRef, cells: &'a [DecimalWrite]) -> Self {
        Self {
            schema,
            decimals: DecimalOutput::Each(cells),
            first: 0,
            times: &[],
        }
    }

    /// The same columns after `first` columns of the Chunk, which it leaves.
    pub(super) fn after(self, first: usize) -> Self {
        Self { first, ..self }
    }

    fn decimal_write(self, index: usize) -> DecimalWrite {
        match self.decimals {
            DecimalOutput::Each(cells) => cells[index],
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
        PageOutput {
            times: &self.time_outputs,
            ..PageOutput::passed(&self.output_schema, &self.computed_outputs)
        }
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
pub(super) fn write_selection_page(
    page: &RecordBatch,
    rows: std::ops::Range<usize>,
    output: PageOutput<'_>,
    native: &[FieldType],
    req: &mut Chunk,
    checked: &OutputCheck,
) -> Result<(), ExecError> {
    let schema = output.schema;
    // The rows this host receives must honour every declared NOT NULL
    // field. A NULL outside `rows`, such as one a Selection filtered
    // out, is allowed (docs/requirements.md#declared-not-null-at-host-receipt).
    let page = tiforth_types::slice_as_declared(schema, page, rows)
        .map_err(|code| ExecError::internal(format!("TiForth SQL fragment output: {code:?}")))?;
    let page = &page;
    let rows = 0..page.num_rows();
    if output.first + page.num_columns() != req.num_cols() {
        return Err(ExecError::internal(
            "TiForth SQL fragment output schema mismatch",
        ));
    }
    if !checked.0.load(std::sync::atomic::Ordering::Relaxed) {
        // Chunk stores BinaryJSON as the same type-code byte and payload, so
        // a binary field is JSON exactly when its native type is. The page
        // carries the declared fields (`slice_as_declared`).
        for (index, field) in schema.fields().iter().enumerate() {
            if *field.data_type() == DataType::Binary
                && (native[output.first + index].code() == FieldTypeCode::Json)
                    != is_json_field(field)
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
        let slot = output.first + index;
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
            let (kind, fsp) = output
                .time_type(index, &native[slot])
                .ok_or_else(|| ExecError::internal("invalid TiForth SQL civil field"))?;
            let packed = values
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| ExecError::internal("invalid packed DATETIME"))?;
            // DATE, DATETIME and TIMESTAMP cells from the packed values in
            // one batch (`write_civil`).
            tiforth_window_values::write_civil(values, packed, rows.clone(), kind, fsp, slot, req)?;
        } else if column.as_any().is::<NullArray>() {
            for _ in rows.clone() {
                req.append_null(slot);
            }
        } else {
            return Err(ExecError::internal(
                "invalid TiForth SQL fragment output type",
            ));
        }
    }
    if page.num_columns() == 0 {
        // A Chunk without columns holds a row count alone.
        req.set_num_virtual_rows(req.num_virtual_rows() + rows.len());
    }
    Ok(())
}

struct Run {
    // Several tasks: their run, joined before the child's input is released.
    // One task runs in `SqlFragment::serial`.
    round: Option<StatementRound>,
    // Several tasks planned: what the run is made of, until the first Next
    // starts it (`SqlFragment::start_planned`).
    planned: Option<PlannedRun>,
    // One of them runs alone, in `SqlFragment::serial`, until the others pay.
    alone: Option<(PlannedRun, Overlap)>,
    // The pages one task reads first then.
    first: Option<FirstPages>,
    // Its lock is held for as long as a read takes: no Next waits for it.
    reader: Arc<Mutex<FragmentRead>>,
    ask: Arc<ReadAsk>,
    // Those of its input (`FragmentInput`).
    own_rows: bool,
    max_chunk_size: usize,
    // Of each member below the root, from the lowest up.
    meters: Vec<Arc<MemberMeter>>,
    pages: usize,
    reported_eof: bool,
    held: HeldError,
    // The writer fills its chunk across pages (a batched native Selection).
    fill: bool,
    // With a Selection, the child is read in full chunks whatever the
    // writer's demand: a native SelectionExec reads into a chunk of its own.
    full_reads: bool,
    // The rows the writer's Next asks for, where a Selection's pages are
    // the chunks it hands up (`Binding::asked_selection`).
    asked: Option<Arc<AtomicUsize>>,
    // Several tasks planned: the writer's Next their work counts toward.
    charge: Option<Arc<NextCharge>>,
    // The members' own charges (`NativeCharge`), from the lowest up, and
    // the floors the first Next sets (the native parallel path's chunks).
    floors: Vec<Arc<ChargeFloor>>,
    first_next_floors: Vec<(Arc<ChargeFloor>, i64)>,
}

/// A run whose several planned tasks have not started.
struct PlannedRun {
    pipes: PipePlan,
    // Of the pages it hands up.
    memory: HostMemory,
}

impl Drop for Run {
    fn drop(&mut self) {
        // No step of the run, and so no read, runs after the producer joins.
        drop(self.round.take());
        self.first = None;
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
pub(super) struct HeldError(Vec<tidb_context::SqlWarn>);

impl HeldError {
    /// Holds `error`, met with `rows` rows filled and `reported` conditions
    /// in `ctx`, or returns it. A stopped statement fails at once, and so
    /// does a failed read of the child: the server repeats a statement whose
    /// read failed only while the client has no row of it.
    pub(super) fn hold(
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
    pub(super) fn release(&mut self, ctx: &crate::StmtContext) {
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

/// The fragment's native child: with one task the thread in Next reads it
/// (`SerialRun`), with several the run's read service, on whichever thread
/// runs the read step.
struct FragmentRead {
    /// Below a join that hands on columns of it that nothing in between reads.
    kept: Option<members::KeptBelow>,
    /// The kept columns of the page it read last.
    host: HostPage,
    reader: Box<dyn Executor>,
    statement: crate::StatementMemory,
    label: &'static str,
    ids: Arc<str>,
    // The input edge of the route it reads (`Boundary::inlet`).
    edge: u32,
    // The first read opens the child (`InputMembers::opened_by_first_read`),
    // and has not yet.
    unopened: bool,
    // Set while a run is open.
    input: Option<FragmentInput>,
    // The child chunks the native operators above the reading one take at
    // their Open and the fragment only holds (`ChildChunks`): from its
    // Open until the next, as native holds them.
    _held: Vec<Chunk>,
}

/// What the writer and the child's reads tell each other. It is not under
/// the reader's lock: a read holds that until its page is converted, and the
/// writer would wait for it in every Next.
struct ReadAsk {
    /// Set by the writer for each Next, for the reads that start after it: the
    /// child's row demand, and the RU input meter of the Next waiting for
    /// these rows.
    next: Mutex<(usize, Option<Arc<ruv2::NextIoAcc>>)>,
    /// The child's reads so far.
    reads: AtomicUsize,
}

impl ReadAsk {
    fn new(rows: usize) -> Arc<Self> {
        Arc::new(Self {
            next: Mutex::new((rows, None)),
            reads: AtomicUsize::new(0),
        })
    }

    fn rows(&self) -> usize {
        self.next.lock().unwrap().0
    }

    fn reads(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }
}

struct FragmentInput {
    // None until the first read for a Projection on the native parallel
    // path, whose workers' chunks exist only from the first Next. Without
    // cells once the child has ended (`Self::end`).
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
    max_chunk_size: usize,
    ask: Arc<ReadAsk>,
    // The fragment's Limits: once one has its rows, the child is read no
    // more, as the native LimitExec stops pulling. Those below every
    // Selection also bound the rows a read asks for, as the native
    // LimitExec does its child's.
    limits: Vec<Arc<tiforth_operator::limit::Limit>>,
    bounding: Vec<Arc<tiforth_operator::limit::Limit>>,
    // A MaxOneRow with no Selection below it: it asks for more than its row
    // only to learn that there is none, for a whole chunk as the native
    // MaxOneRowExec does.
    one_row: bool,
    // A segment of Limits alone.
    own_rows: Option<OwnRows>,
    // Several tasks: where the child's rows count instead of the Next's meter.
    charge: Option<Arc<NextCharge>>,
    // The BP task the current read is for.
    task: usize,
    input_eof: bool,
    read_failed: bool,
}

impl FragmentInput {
    /// The child, whose output has `types`, has no more rows. Its chunk's
    /// cells go, with their charge: no page holds any of them, and what is
    /// above can hold its own rows for long. A native Selection or a recursive
    /// CTE asks the child again after its end: that read finds an empty chunk,
    /// and no other is drawn for it.
    fn end(&mut self, types: &[FieldType]) {
        self.input_eof = true;
        if let Some(chunk) = &mut self.chunk {
            let held = chunk.memory_usage();
            *chunk = Chunk::new_empty_chunk(types);
            self.chunk_charge.consume(chunk.memory_usage() - held);
        }
    }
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
        self.reader.as_ref()
    }

    /// The last read of the child failed.
    fn read_failed(&self) -> bool {
        self.input.as_ref().is_some_and(|input| input.read_failed)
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
            input.end(self.reader.ret_field_types());
            return Ok(None);
        }
        if std::mem::take(&mut self.unopened) {
            self.reader
                .open()
                .inspect_err(|_| input.read_failed = true)?;
        }
        if input.chunk.is_none() {
            let chunk = input.child_chunks.take_read(self.reader.as_ref());
            let usage = chunk.memory_usage();
            input.chunk = Some(chunk);
            input.chunk_charge.consume(usage);
        }
        let chunk = input.chunk.as_mut().expect("the fragment's child chunk");
        let (rows, next_io) = input.ask.next.lock().unwrap().clone();
        let limit = match input.one_row && input.ask.reads() > 0 {
            true => input.max_chunk_size,
            false => rows,
        };
        let demand = input
            .bounding
            .iter()
            .map(|limit| usize::try_from(limit.remaining_input()).unwrap_or(usize::MAX))
            .fold(limit, usize::min);
        chunk.set_required_rows(
            isize::try_from(demand).unwrap_or(isize::MAX),
            input.max_chunk_size,
        );
        let previous_bytes = chunk.memory_usage();
        let reader = &mut self.reader;
        let fetched = match (&input.meter, &input.charge) {
            (Some(meter), _) => meter.read(input.task, || reader.next(chunk)),
            (None, Some(charge)) => charge.read(|| reader.next(chunk)),
            (None, None) => {
                let _scope = ruv2::with_next_io_acc(next_io);
                reader.next(chunk)
            }
        };
        let bytes = chunk.memory_usage();
        input.chunk_charge.consume(bytes - previous_bytes);
        input.read_failed = fetched.is_err();
        fetched?;
        if let Some(floor) = &input.cte_projection_floor {
            if bytes != previous_bytes {
                floor.charge_floor(&self.statement, bytes);
            }
        }
        input.ask.reads.fetch_add(1, Ordering::Relaxed);
        if self.label != "FilterProjection" {
            sql_proof_trace!(
                "TiForth SQL {} input {} read={} rows={}",
                self.label,
                self.ids,
                input.ask.reads(),
                chunk.num_rows()
            );
        }
        if chunk.num_rows() == 0 {
            input.end(self.reader.ret_field_types());
            if self.label == "FilterProjection" {
                sql_proof_trace!(
                    "TiForth SQL FilterProjection reader_eof {} reads={}",
                    self.ids,
                    input.ask.reads()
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
        } else if let Some(kept) = &self.kept {
            let (kept, inlet) = (kept.input(), input.boundary.inlet(self.edge));
            let next = || kept.next_chunk(self.reader.as_ref());
            let consume = |bytes| input.chunk_charge.consume(bytes);
            let (page, host) = kept
                .take(chunk, next, consume, &input.memory, inlet)
                .map_err(|e| diagnostic(&self.statement, e))?;
            self.host = host;
            Ok(Some(page))
        } else {
            input_selection_page(
                chunk,
                &input.schema,
                self.reader.ret_field_types(),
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
    /// It reads a CTETable, whose Next replaces the whole request.
    cte_delta: bool,
    inner: Option<Box<inner::Worker>>,
    binding: Binding,
    // Made by the first opening, for all of them.
    template: Option<Result<inner::Template, ExecError>>,
    // What it keeps charged between its openings, with the rest of its
    // segment, where it opens again and again.
    reserve: Option<Arc<ReopenReserve>>,
    reader: Arc<Mutex<FragmentRead>>,
    meta: ExecutorMeta,
    statement: crate::StatementMemory,
    label: &'static str,
    ids: Arc<str>,
    sql_error: Arc<std::sync::Mutex<Option<tidb_terror::MysqlError>>>,
    // The run of one task, for all openings. Its pages are dropped before
    // `run` releases their charges.
    serial: Option<SerialRun>,
    run: Option<Run>,
    /// #refine:#390.
    simple: Option<tiforth_sql_push::simple::Run>,
    output_check: OutputCheck,
    // The fragment's conversions in and out, which its root reports
    // (`RouteStats::boundary`).
    boundary: Arc<Boundary>,
    // BP tasks (`Binding::pull_tasks`).
    tasks: usize,
    // Its segment has several tasks planned and chooses them once it has read
    // its first pages: until then an opening has no pipes.
    pipes_later: bool,
    // Tests: called on each input of the Selection and of the Projection.
    #[cfg(test)]
    hooks: TestHooks,
}

#[cfg(test)]
#[derive(Default)]
struct TestHooks {
    selection: Option<Arc<dyn Fn(&Batch) + Send + Sync>>,
    projection: Option<Arc<dyn Fn(&Batch) + Send + Sync>>,
    // Called with each run of several tasks before its tasks start.
    started: Option<Arc<dyn Fn(&StatementRound) + Send + Sync>>,
}

#[cfg(test)]
fn hooked(
    pipe: SharedPipeOp<TiForthTypes>,
    hook: Option<&Arc<dyn Fn(&Batch) + Send + Sync>>,
) -> SharedPipeOp<TiForthTypes> {
    match hook {
        Some(hook) => Arc::new(HookPipe {
            inner: pipe,
            hook: hook.clone(),
        }),
        None => pipe,
    }
}

/// Tests: runs `hook` on each input of the wrapped pipe before it.
#[cfg(test)]
struct HookPipe {
    inner: SharedPipeOp<TiForthTypes>,
    hook: Arc<dyn Fn(&Batch) + Send + Sync>,
}

#[cfg(test)]
impl PipeOperator<TiForthTypes> for HookPipe {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        if let Some(page) = &input {
            (self.hook)(page);
        }
        self.inner.pipe(ctx, task, input)
    }

    fn has_drain(&self) -> bool {
        self.inner.has_drain()
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.inner.drain(ctx, task)
    }
}

/// Tests: traces each call of the wrapped pipe with what it returned
/// (`selection_handoffs` reads how far a statement got before a refusal, and
/// the grants before each call's end).
#[cfg(test)]
struct TracedPipe {
    inner: SharedPipeOp<TiForthTypes>,
    member: &'static str,
    label: &'static str,
    ids: Arc<str>,
}

#[cfg(test)]
impl PipeOperator<TiForthTypes> for TracedPipe {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let rows = input.as_ref().map_or(0, |page| page.len());
        let output = self.inner.pipe(ctx, task, input)?;
        let handed = match &output {
            OpOutput::PipeEven(page) | OpOutput::SourcePipeHasMore(page) => page.len(),
            _ => 0,
        };
        sql_proof_trace!(
            "TiForth SQL {} stage {} pipe={} input_rows={rows} result={} output_rows={handed}",
            self.label,
            self.ids,
            self.member,
            output.label(),
        );
        Ok(output)
    }

    fn has_drain(&self) -> bool {
        self.inner.has_drain()
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.inner.drain(ctx, task)
    }

    fn implicit_source(&self) -> Option<broken_pipeline::SharedSourceOp<TiForthTypes>> {
        self.inner.implicit_source()
    }
}

fn is_json_field(field: &Field) -> bool {
    *field
        == tiforth_types::binary_json::JsonEncoding::TiDbBinaryV1
            .arrow_field(field.name(), field.is_nullable())
}

/// Reports the conditions of an expression to `ctx`'s statement: its warnings
/// there, and the error a run fails with to `failed`.
pub(super) fn condition_reporter(
    ctx: &crate::StmtContext,
    failed: &Arc<Mutex<Option<tidb_terror::MysqlError>>>,
) -> impl Fn(usize, ConditionLevel, RenderedCondition<'_>) -> Result<(), KernelError>
       + Send
       + Sync
       + 'static {
    let (ctx, failed) = (ctx.clone(), failed.clone());
    move |_, level, condition| {
        let error = mysql_condition(condition).ok_or(KernelError::DiagnosticSink)?;
        match level {
            // Several tasks: kept for the reporting task's input
            // (`InputOrderedPipe`).
            ConditionLevel::Warning => {
                if let Some(error) = host_run::keep_task_warning(error) {
                    ctx.append_mysql_error(tidb_context::WarningLevel::Warning, &error);
                }
            }
            ConditionLevel::Error => {
                if let Some(error) = host_run::keep_task_error(error) {
                    *failed.lock().unwrap() = Some(error);
                }
            }
        }
        Ok(())
    }
}

/// The statement snapshot every TiForth task of this statement evaluates
/// under, from the statement context's values (`settings_from_session`).
///
/// This is a read of the statement's clock: like Go's first read, it fixes
/// the instant for the whole statement. A context without one (an internal
/// scan) takes the time now, as Go's `getStmtTimestamp` does.
pub(super) fn statement_context(
    ctx: &crate::StmtContext,
) -> Result<Arc<StatementContext>, ExecError> {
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
    let zone = tidb_expr::tiforth_binding::execution_zone(ctx.session_zone())
        .map_err(|name| invalid(&name))?;
    let (seconds, nanos, _) = ctx.now().unwrap_or_else(|| {
        let now = chrono::Utc::now();
        (now.timestamp(), now.timestamp_subsec_nanos(), 0)
    });
    let now = StatementInstant::from_unix(seconds, nanos).ok_or_else(|| invalid(&"clock"))?;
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
        time_zone: zone,
        now,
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

#[test]
fn a_statement_runs_at_its_own_instant() {
    use tidb_datatype::SessionTimeZone;

    let instant = |ctx: &crate::StmtContext| statement_context(ctx).unwrap().settings().now;
    let fixed = crate::StmtContext::for_query().with_clock(
        (1_700_020_000, 654_321_000, -18_000),
        SessionTimeZone::Local,
    );
    assert_eq!(
        Some(instant(&fixed)),
        StatementInstant::from_unix(1_700_020_000, 654_321_000)
    );
    // A clock nobody fixed is read when the statement first runs a fragment.
    let lazy = crate::StmtContext::for_query().with_lazy_clock(None, SessionTimeZone::Local);
    let planned = chrono::Utc::now();
    std::thread::sleep(std::time::Duration::from_millis(2));
    let started = instant(&lazy);
    assert!(
        (started.unix_seconds(), started.subsec_nanos())
            > (planned.timestamp(), planned.timestamp_subsec_nanos())
    );
    assert_eq!(instant(&lazy), started);
}

/// The error a condition of an expression reaches the client as.
fn mysql_condition(report: RenderedCondition<'_>) -> Option<tidb_terror::MysqlError> {
    Some(mysql_error(report)?.from_evaluation())
}

/// The error a report reaches the client as: TiForth's text and Go's error
/// class, with the user's data redacted as `tidb_redact_log` asks.
pub(super) fn mysql_error(report: RenderedCondition<'_>) -> Option<tidb_terror::MysqlError> {
    mysql_error_under(tidb_mysql::errors::redaction_mode(), report)
}

fn mysql_error_under(
    redaction: tidb_mysql::errors::RedactionMode,
    report: RenderedCondition<'_>,
) -> Option<tidb_terror::MysqlError> {
    use tidb_hack::raw_bytes::{bytes_to_str, str_to_bytes};
    use tidb_mysql::errors::RedactionMode;
    use tidb_terror::{class_for_rfc_code, MysqlError, TerrorCode, TerrorIdentity};
    let message = diagnostic::redacted_message(report, |data| match redaction {
        RedactionMode::Disabled => data.to_vec(),
        RedactionMode::Enabled => b"?".to_vec(),
        RedactionMode::Marker => {
            let marked = tidb_redact::string("MARKER", &bytes_to_str(data));
            str_to_bytes(&marked).into_owned()
        }
    })?;
    let code = report.template.mysql_code;
    let mut error = MysqlError::from_parts(
        code,
        report.template.sqlstate,
        bytes_to_str(&message).into_owned(),
    );
    if let Some(class) = diagnostic::class(report) {
        let class = class_for_rfc_code(&format!("{class}:{code}"))?;
        error.identity = Some(TerrorIdentity::new(class, TerrorCode::new(code as isize)));
    }
    Some(error)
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
    // Per BP task: the rows its reads returned since its last handoff. Of
    // several, one can hand a page on while its next read still runs
    // (`NativeInput::read_to_end`): a read counts once it has returned.
    inputs: Vec<std::sync::Mutex<Arc<ruv2::NextIoAcc>>>,
    // What the handoff counts toward, set for each Next: a step may run on
    // another thread. Of a run that only a waiting Next drives.
    parent: std::sync::Mutex<InputMeter>,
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
    // Whether its end is counted.
    ended: AtomicBool,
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

    /// Whether the native executor has filled a chunk.
    fn any_filled(&self) -> bool {
        matches!(self, Self::Filled { chunk, rows } if rows.load(Ordering::Relaxed) >= *chunk)
    }

    /// The loops of the member's end: the last rows' and the empty one.
    fn end(&self) -> usize {
        1 + self.last()
    }

    /// Those of its last rows alone.
    fn last(&self) -> usize {
        match self {
            Self::Handoff | Self::WriterNext => 0,
            Self::Filled { chunk, rows } => usize::from(rows.load(Ordering::Relaxed) % chunk != 0),
        }
    }
}

impl MemberMeter {
    /// `read`, for `task`, whose rows stay pending until the task's next
    /// handoff to the member above.
    fn read<T>(&self, task: usize, read: impl FnOnce() -> T) -> T {
        if let [inputs] = &self.inputs[..] {
            // The child's own workers may go on counting there until the
            // handoff, as toward the native executor's Next.
            let inputs = inputs.lock().unwrap().clone();
            let _scope = ruv2::with_next_io_acc(Some(inputs));
            return read();
        }
        let (result, rows) = counted(read);
        self.inputs[task].lock().unwrap().absorb(&rows);
        result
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
    /// the reads no handoff took yet, with no row. It counts once.
    fn handoff_end(&self) {
        self.end_after(self.loops.end());
    }

    /// [`Self::handoff_end`] below a LIMIT that has its rows, and calls no Next
    /// of the member that has none.
    fn handoff_last(&self) {
        self.end_after(self.loops.last());
    }

    fn end_after(&self, loops: usize) {
        if self.ended.swap(true, Ordering::Relaxed) {
            return;
        }
        if self.inputs.len() == 1 {
            let inputs = std::mem::take(&mut *self.inputs[0].lock().unwrap());
            return self.record(0, &inputs, 0, 0, loops);
        }
        let inputs = ruv2::NextIoAcc::default();
        for task in &self.inputs {
            let read: Arc<ruv2::NextIoAcc> = std::mem::take(&mut *task.lock().unwrap());
            inputs.absorb(&read);
        }
        self.record(0, &inputs, 0, 0, loops);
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
                if let Some(parent) = self.parent.lock().unwrap().current() {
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

/// `read`, and the rows it returned.
fn counted<T>(read: impl FnOnce() -> T) -> (T, Arc<ruv2::NextIoAcc>) {
    let rows = Arc::new(ruv2::NextIoAcc::default());
    let _scope = ruv2::with_next_io_acc(Some(rows.clone()));
    (read(), rows)
}

/// The RU input meter of the operator that reads some rows.
pub(super) struct InputMeter(InputOf);

enum InputOf {
    /// The Next that waits for them, if it has a meter.
    Next(Option<Arc<ruv2::NextIoAcc>>),
    /// The aggregate of the segment. A StreamAgg goes on reading after it
    /// handed groups to the member above it, for its next handoff.
    Aggregate(Arc<MemberMeter>),
}

impl InputMeter {
    /// Of no Next: the rows count nowhere.
    pub(super) fn uncounted() -> Self {
        Self(InputOf::Next(None))
    }

    /// Of the Next that runs on this thread.
    pub(super) fn of_next() -> Self {
        Self(InputOf::Next(ruv2::current_next_io_acc()))
    }

    /// Where rows read now count.
    pub(super) fn current(&self) -> Option<Arc<ruv2::NextIoAcc>> {
        match &self.0 {
            InputOf::Next(meter) => meter.clone(),
            InputOf::Aggregate(meter) => Some(meter.inputs[0].lock().unwrap().clone()),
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

    /// `read`, whose rows count toward the Next that runs when it returns.
    fn read<T>(&self, read: impl FnOnce() -> T) -> T {
        let (result, rows) = counted(read);
        self.charge(|meter| meter.absorb(&rows));
        result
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

/// A member that hands up its input.
struct Passed;

impl PipeOperator<TiForthTypes> for Passed {
    fn name(&self) -> &str {
        "shuffle"
    }

    fn pipe(
        &self,
        _: &TaskContext<TiForthTypes>,
        _: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let input = input.ok_or(ProgramError::MissingInput)?;
        Ok(OpOutput::PipeEven(input))
    }
}

/// A member below `limits`. Once one of them has its rows it does no more: a
/// native Limit calls its child's Next no further, where a Selection hands up
/// one row at a time.
struct Until {
    pipe: SharedPipeOp<TiForthTypes>,
    limits: Vec<Arc<tiforth_operator::limit::Limit>>,
}

impl Until {
    fn ended(&self) -> bool {
        self.limits.iter().any(|limit| limit.remaining_input() == 0)
    }
}

impl PipeOperator<TiForthTypes> for Until {
    fn name(&self) -> &str {
        self.pipe.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        if self.ended() {
            return Ok(OpOutput::PipeSinkNeedsMore);
        }
        self.pipe.pipe(ctx, thread, input)
    }

    fn has_drain(&self) -> bool {
        self.pipe.has_drain()
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        if self.ended() {
            return Ok(OpOutput::Finished(None));
        }
        self.pipe.drain(ctx, thread)
    }

    fn implicit_source(&self) -> Option<broken_pipeline::SharedSourceOp<TiForthTypes>> {
        self.pipe.implicit_source()
    }
}

// Observe the real callbacks, including Selection's re-entry with None.
/// `pipe`, a member's below the root, counting in `meter` what it hands on.
fn metered(
    pipe: SharedPipeOp<TiForthTypes>,
    meter: Arc<MemberMeter>,
) -> SharedPipeOp<TiForthTypes> {
    struct Metered {
        pipe: SharedPipeOp<TiForthTypes>,
        meter: Arc<MemberMeter>,
    }
    impl Metered {
        fn handoff(&self, thread: ThreadId, batch: &Batch) {
            self.meter
                .handoff(thread, batch.len(), batch.page().num_columns());
        }
    }
    impl PipeOperator<TiForthTypes> for Metered {
        fn name(&self) -> &str {
            self.pipe.name()
        }
        fn pipe(
            &self,
            ctx: &TaskContext<TiForthTypes>,
            thread: ThreadId,
            input: Option<Batch>,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            let output = self.pipe.pipe(ctx, thread, input)?;
            if let OpOutput::PipeEven(batch) | OpOutput::SourcePipeHasMore(batch) = &output {
                self.handoff(thread, batch);
            }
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
    Arc::new(Metered { pipe, meter })
}

/// What the pipes of one opening of a fragment's members are made of
/// (`SqlFragment::pipes`), whatever their tasks.
#[derive(Clone)]
struct PipePlan {
    config: ExpressionConfig,
    // Of each stage, its own, if it is a Limit.
    limits: Vec<Option<Arc<tiforth_operator::limit::Limit>>>,
    // Of each member below the segment's root, from the lowest up.
    meters: Vec<Arc<MemberMeter>>,
    // As in `Run`.
    asked: Option<Arc<AtomicUsize>>,
}

/// A member's pipe that counts the rows of all its tasks.
pub(in crate::driver::physical_builder) struct CountingPipe {
    /// The number of pipes below it.
    pub(in crate::driver::physical_builder) at: usize,
    pub(in crate::driver::physical_builder) counts: Counts,
}

pub(in crate::driver::physical_builder) enum Counts {
    Limit(Arc<tiforth_operator::limit::Limit>),
    /// A MaxOneRow, with where its run says how many tasks it has.
    OneRow(Arc<std::sync::OnceLock<usize>>),
}

/// One opening of a fragment's members (`SqlFragment::configure`): what their
/// pipes are made of, and what drives, charges and records them.
struct Opening {
    plan: PipePlan,
    // The native input's pages: their schema, and the lowest member's
    // memory.
    schema: SchemaRef,
    memory: HostMemory,
    limits: Vec<Arc<tiforth_operator::limit::Limit>>,
    bounding: Vec<Arc<tiforth_operator::limit::Limit>>,
    // As in `FragmentInput`.
    one_row: bool,
    // The child's columns a segment of Limits alone hands up.
    own_columns: Option<Vec<usize>>,
    // As in `Run`.
    fill: bool,
    full_reads: bool,
    charge: Option<Arc<NextCharge>>,
    // Set as the input is taken (`SqlFragment::take_input`).
    floors: Vec<Arc<ChargeFloor>>,
    first_next_floors: Vec<(Arc<ChargeFloor>, i64)>,
}

impl SqlFragment {
    /// The values of the opening that starts now. An executor whose template
    /// failed opens no more.
    fn opening_values(&mut self) -> Result<inner::Bindings, ExecError> {
        if let Some(Err(error)) = &self.template {
            return Err(error.clone());
        }
        match &mut self.inner {
            Some(inner) => inner.input(),
            None => Ok(inner::Bindings::default()),
        }
    }

    /// Makes the template at the first opening.
    fn make_template(&mut self) -> Result<(), ExecError> {
        if self.template.is_some() {
            return Ok(());
        }
        if self.inner.is_some() && self.reserve.is_none() {
            self.reserve = Some(ReopenReserve::new(&self.statement));
        }
        let child = lock_read(&self.reader);
        let fields = input_fields(child.child())
            .ok_or_else(|| ExecError::internal("TiForth SQL fragment input schema mismatch"))?;
        let input = LogicalSchema::new(&fields)
            .and_then(|schema| schema.with_layouts(&self.binding.input_layouts))
            .map_err(|e| diagnostic(&self.statement, format!("{e:?}")))?;
        #[cfg(test)]
        if self.inner.is_some() {
            inner::count_template();
        }
        let stmt = self.binding.statement_policy.1.clone();
        let sql_error = self.sql_error.clone();
        let report = condition_reporter(&stmt, &sql_error);
        let template = inner::Template::compile(
            &self.binding,
            input,
            &self.meta,
            &self.statement,
            self.reserve.as_ref(),
            report,
        );
        self.template = Some(template);
        Ok(())
    }

    /// Its segment opens again and again, and keeps `reserve` between two
    /// openings.
    pub(super) fn reopens(&mut self, reserve: &Arc<ReopenReserve>) {
        self.reserve = Some(reserve.clone());
    }

    fn template(&self) -> Result<&inner::Template, ExecError> {
        match &self.template {
            Some(template) => template.as_ref().map_err(Clone::clone),
            None => Err(ExecError::internal("a TiForth fragment has no template")),
        }
    }

    /// This opening over the child's output, reading `values`.
    fn configure(&mut self, values: inner::Bindings) -> Result<Opening, ExecError> {
        self.make_template()?;
        let template = self.template()?;
        #[cfg(test)]
        if self.inner.is_some() {
            inner::count_instance();
        }
        // The last opening's run has ended.
        *self.sql_error.lock().unwrap() = None;
        let tasks = self.tasks;
        let config = template.config(values);
        let own_columns = &template.own_columns;
        let stages = &self.binding.stages;
        let below_root = self.binding.below_root();
        let place = self.binding.place;
        let filling = self.binding.filling_selection();
        let fill = filling.is_some();
        // Several tasks, or a join's: the writer's Next their work counts
        // toward. An aggregate reads its input only while its Next waits.
        let charge = ((tasks > 1 && !place.feeds_aggregate()) || place == Place::AboveHashJoin)
            .then(|| Arc::new(NextCharge::default()));
        // Each member below the segment's root counts as its native
        // executor's Next (`MemberMeter`): a loop for each handoff, but,
        // from the Selection its parent's chunk is filled from up, one for
        // each Next that filled it. An aggregate's result comes in smaller
        // pages than the chunks its native executor fills, and no writer
        // fills one between two aggregates.
        // Below a MaxOneRow no more than one row is handed up.
        let filled = || MemberLoops::filled(&self.meta);
        let max_one_row = self.binding.max_one_row();
        let demands = &template.demands;
        let mut meters: Vec<Arc<MemberMeter>> = Vec::with_capacity(below_root);
        for (at, stage) in stages[..below_root].iter().enumerate().rev() {
            meters.push(Arc::new(MemberMeter {
                cache: stage.meter.clone(),
                above: meters.last().cloned(),
                inputs: (0..tasks).map(|_| Default::default()).collect(),
                parent: Mutex::new(InputMeter::uncounted()),
                charge: charge.clone(),
                stats: stage.stats.clone(),
                loops: match (place, filling.is_none_or(|filling| at >= filling)) {
                    _ if max_one_row.is_some_and(|top| at < top) => MemberLoops::Handoff,
                    (Place::BelowAggregate, true) if fill => filled(),
                    (Place::BetweenAggregates, _) => filled(),
                    (Place::Whole, true) if fill => MemberLoops::WriterNext,
                    (Place::AboveAggregate | Place::AboveHashJoin, true) => MemberLoops::WriterNext,
                    (Place::AboveAggregate | Place::AboveHashJoin, false) => filled(),
                    _ => MemberLoops::Handoff,
                },
                asked: demands[at + 1].map(AtomicUsize::new),
                width: own_columns.as_ref().map(|stages| stages[at].len()),
                ended: AtomicBool::new(false),
            }));
        }
        meters.reverse();
        let limits = template.limits();
        let mut bounding = Vec::new();
        let mut one_row = false;
        for (at, (stage, limit)) in stages.iter().zip(&limits).enumerate() {
            let selected = || stages[..at].iter().any(FragmentStage::is_selection);
            match (&stage.operator, limit) {
                (StageOperator::MaxOneRow, _) => one_row |= !selected(),
                (_, Some(limit)) if !one_row && !selected() => bounding.push(limit.clone()),
                _ => {}
            }
        }
        let full = self.meta.max_chunk_size();
        let asked = self.binding.asked_selection();
        Ok(Opening {
            schema: template.schema.clone(),
            // The input's pages are the lowest member's.
            memory: template.charges.memory[0].clone(),
            limits: limits.iter().flatten().cloned().collect(),
            bounding,
            one_row,
            own_columns: own_columns
                .as_ref()
                .and_then(|stages| stages.last().cloned()),
            fill,
            full_reads: stages.iter().any(FragmentStage::is_selection),
            charge,
            floors: Vec::new(),
            first_next_floors: Vec::new(),
            plan: PipePlan {
                config,
                limits,
                meters,
                asked: asked.map(|_| Arc::new(AtomicUsize::new(full))),
            },
        })
    }

    /// The members' pipes on `tasks` tasks, from the lowest up. Each Projection
    /// charges its own tracker.
    fn pipes(
        &self,
        plan: &PipePlan,
        tasks: usize,
    ) -> Result<Vec<SharedPipeOp<TiForthTypes>>, ExecError> {
        Ok(self.pipes_counting(plan, tasks)?.0)
    }

    /// [`Self::pipes`], and those of them that count the rows of all tasks.
    fn pipes_counting(
        &self,
        plan: &PipePlan,
        tasks: usize,
    ) -> Result<(Vec<SharedPipeOp<TiForthTypes>>, Vec<CountingPipe>), ExecError> {
        let mut counting = Vec::new();
        let template = self.template()?;
        let stages = &self.binding.stages;
        let below_root = self.binding.below_root();
        let asked = self.binding.asked_selection().zip(plan.asked.as_ref());
        let mut pipes: Vec<SharedPipeOp<TiForthTypes>> = Vec::with_capacity(stages.len());
        // The Limits, each with the number of pipes below it.
        let mut bounded = Vec::new();
        let operators: Vec<_> = template.pipes(tasks, &plan.limits).collect();
        // Of each stage, the Limits between it and the next Selection up,
        // from the lowest one. A Selection that fills its pages reads them.
        let fills = |stage: &FragmentStage| match &stage.operator {
            StageOperator::Selection(bound) => bound.full_pages,
            _ => false,
        };
        let mut limits_above: Vec<Vec<_>> = Vec::new();
        if stages.iter().any(fills) {
            limits_above.extend((1..=stages.len()).map(|above| {
                let above = operators[above..].iter();
                let above = above.take_while(|operator| {
                    use inner::StagePipe::{MaxOneRow, Selection};
                    !matches!(operator, Selection(_) | MaxOneRow(_))
                });
                let limits = above.filter_map(|operator| match operator {
                    inner::StagePipe::Limit(limit, _) => Some(limit.clone()),
                    _ => None,
                });
                limits.collect()
            }));
        }
        for (at, (stage, operator)) in stages.iter().zip(operators).enumerate() {
            let pipe: SharedPipeOp<TiForthTypes> = match operator {
                inner::StagePipe::Selection(pipe) => {
                    let StageOperator::Selection(bound) = &stage.operator else {
                        return Err(ExecError::internal(
                            "a TiForth fragment stage is no Selection",
                        ));
                    };
                    let config = self.binding.session_config(
                        &bound.requirements,
                        plan.config.clone(),
                        self.sql_error.clone(),
                    );
                    let pipe = pipe
                        .with_compacted_survivors()
                        .with_config(config)
                        .map_err(|e| diagnostic(&self.statement, e))?;
                    let pipe: SharedPipeOp<TiForthTypes> = match bound.full_pages {
                        true => {
                            let full = self.meta.max_chunk_size();
                            let host = match asked {
                                Some((asked, rows)) if asked == at => rows.clone(),
                                _ => Arc::new(AtomicUsize::new(full)),
                            };
                            let limits = limits_above[at].clone();
                            // Go `LimitExec.adjustRequiredRows`, from the top
                            // Limit down.
                            let rows = move || {
                                let host = host.load(Ordering::Relaxed).min(full) as u64;
                                let asked = limits.iter().rev().fold(host, |rows, limit| {
                                    limit.input_for(rows).min(full as u64)
                                });
                                NonZeroUsize::new(asked as usize).unwrap_or(NonZeroUsize::MIN)
                            };
                            Arc::new(pipe.with_full_pages(rows))
                        }
                        false => Arc::new(pipe),
                    };
                    #[cfg(test)]
                    let pipe = hooked(pipe, self.hooks.selection.as_ref());
                    pipe
                }
                // One instance for this round: its tasks share its counts.
                inner::StagePipe::Limit(limit, columns) => {
                    bounded.push((pipes.len(), limit.clone()));
                    if template.own_columns.is_none() {
                        pipes.extend(limit_columns_pipe(columns));
                    }
                    counting.push(CountingPipe {
                        at: pipes.len(),
                        counts: Counts::Limit(limit.clone()),
                    });
                    limit
                }
                inner::StagePipe::MaxOneRow(pipe) => {
                    counting.push(CountingPipe {
                        at: pipes.len(),
                        counts: Counts::OneRow(pipe.on_tasks()),
                    });
                    Arc::new(pipe)
                }
                inner::StagePipe::Projection(projection) => {
                    let StageOperator::Projection(bound) = &stage.operator else {
                        return Err(ExecError::internal(
                            "a TiForth fragment stage is no Projection",
                        ));
                    };
                    let config = self.binding.session_config(
                        &bound.requirements,
                        plan.config.clone(),
                        self.sql_error.clone(),
                    );
                    let projection = projection
                        .with_config(config)
                        .map_err(|e| diagnostic(&self.statement, e))?;
                    let pipe: SharedPipeOp<TiForthTypes> = Arc::new(projection);
                    #[cfg(test)]
                    let pipe = hooked(pipe, self.hooks.projection.as_ref());
                    pipe
                }
                inner::StagePipe::Expand(expand) => {
                    Arc::new(expand.map_err(|e| diagnostic(&self.statement, e))?)
                }
                inner::StagePipe::Shuffle => Arc::new(Passed),
            };
            #[cfg(test)]
            let pipe: SharedPipeOp<TiForthTypes> = match &stage.operator {
                StageOperator::Selection { .. } | StageOperator::Projection { .. }
                    if below_root > 0 =>
                {
                    Arc::new(TracedPipe {
                        inner: pipe,
                        member: if stage.is_selection() {
                            "selection"
                        } else {
                            "projection"
                        },
                        label: self.label,
                        ids: self.ids.clone(),
                    })
                }
                _ => pipe,
            };
            pipes.push(match plan.meters.get(at) {
                Some(meter) if below_root > 0 => metered(pipe, meter.clone()),
                _ => pipe,
            });
        }
        if stages.iter().any(FragmentStage::selects_row_by_row) {
            let below = |at| {
                let above = bounded.iter().filter(move |(pipes, _)| at < *pipes);
                above.map(|(_, limit)| limit.clone()).collect::<Vec<_>>()
            };
            let ending = pipes.into_iter().enumerate().map(|(at, pipe)| {
                let limits = below(at);
                match limits.is_empty() {
                    true => pipe,
                    false => Arc::new(Until { pipe, limits }) as SharedPipeOp<TiForthTypes>,
                }
            });
            pipes = ending.collect();
        }
        Ok((pipes, counting))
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
        let template = self.template()?;
        let charges = &template.charges;
        let first_projection = self.binding.first_projection();
        let chunk_charge = match (&charges.chunk, first_projection) {
            (Some(tracker), _) => ChunkCharge::on(tracker, charges.chunk_floor.as_ref()),
            (None, Some(at)) => ChunkCharge::Floor {
                floor: charges.floors[at].clone().ok_or_else(|| {
                    ExecError::internal("a TiForth fragment Projection has no charge")
                })?,
                bytes: 0,
            },
            (None, None) => {
                return Err(ExecError::internal(
                    "a TiForth fragment's child chunk has no charge",
                ));
            }
        };
        let own_chunk = charges.chunk.is_none();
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
            // The MaxOneRowExec reads into the chunk it is asked to fill.
            StageOperator::MaxOneRow if stages.len() > 1 => ChildChunk::First,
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
        let (init_cap, max_chunk_size) = self.binding.input_chunk_sizes(&self.meta);
        for at in (0..stages.len()).filter(|at| *at != reads_into) {
            if taken(at) != ChildChunk::Pooled {
                continue;
            }
            let rows = match stages[..at].last().map(|below| &below.operator) {
                // As `limit_meta`.
                Some(StageOperator::Limit { count, .. }) => {
                    (*count).min(max_chunk_size as u64) as usize
                }
                Some(StageOperator::MaxOneRow) => MAX_ONE_ROW_CHUNK,
                _ => init_cap,
            };
            child_chunks = match self.binding.below(at) {
                None => child_chunks.holding(&self.meta, [ChunkCap::Rows(rows)]),
                Some(below) => child_chunks.holding_typed(
                    &self.meta,
                    below.meta.ret_field_types().to_vec(),
                    rows,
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
            meter: opening.plan.meters.first().cloned(),
            max_chunk_size,
            ask: ReadAsk::new(max_chunk_size),
            charge: opening.charge.clone(),
            task: 0,
            input_eof: false,
            read_failed: false,
            limits: std::mem::take(&mut opening.limits),
            bounding: std::mem::take(&mut opening.bounding),
            one_row: opening.one_row,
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
            let taken = below.map_or(stands_for_native, |_| template.chunk_bytes[at]);
            let (open, first_next) = match stages[at].operator {
                StageOperator::Projection { .. } => {
                    NativeCharge::of(stages[at].native_workers, projection_meta(at)).floors(
                        || match below {
                            Some(_) => template.chunk_bytes[at],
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

    /// Ends this opening's run and releases its input. The run's drop takes
    /// the reader lock, and so may a read step it waits for: the caller must
    /// not hold that lock.
    fn stop(&mut self) {
        if let Some(serial) = &mut self.serial {
            serial.close();
        }
        self.simple = None;
        self.run = None;
    }

    fn start(&mut self, values: inner::Bindings) -> Result<(), ExecError> {
        // A reopen without a close.
        self.stop();
        let mut opening = self.configure(values)?;
        let projects = self.binding.stages.iter().all(FragmentStage::is_projection);
        if tiforth_sql_push::simple::on() && projects && self.inner.is_none() {
            return self.start_simple(&opening);
        }
        // One task reads only while the writer waits for its page. Several
        // are known once the first Next has read (`Self::start_planned`).
        let pipes = match self.tasks {
            1 => Some(self.pipes(&opening.plan, 1)?),
            _ => None,
        };
        if let Some(inner) = &mut self.inner {
            if pipes.is_none() {
                inner.renew_scope(&self.statement);
            }
            inner.opened = true;
        }
        let reader = self.reader.clone();
        let mut child = lock_read(&reader);
        child.reader.open()?;
        self.take_input(&mut child, &mut opening, |chunks| chunks)?;
        let input = child.input.as_ref().expect("an open fragment input");
        let (ask, max_chunk_size) = (input.ask.clone(), input.max_chunk_size);
        let own_rows = input.own_rows.is_some();
        drop(child);
        let Opening {
            plan,
            memory,
            fill,
            full_reads,
            charge,
            floors,
            first_next_floors,
            ..
        } = opening;
        let planned = pipes.is_none().then(|| PlannedRun {
            pipes: plan.clone(),
            memory: memory.clone(),
        });
        if let Some(pipes) = pipes {
            self.serial().open(Vec::new(), pipes, memory);
        }
        let PipePlan { meters, asked, .. } = plan;
        self.run = Some(Run {
            round: None,
            planned,
            alone: None,
            first: None,
            reader,
            ask,
            own_rows,
            max_chunk_size,
            meters,
            pages: 0,
            reported_eof: false,
            held: HeldError::default(),
            fill,
            full_reads,
            asked,
            charge,
            floors,
            first_next_floors,
        });
        #[cfg(test)]
        if !self.binding.signatures.is_empty() {
            crate::host_parity::trace(format_args!(
                "TiForth SQL bound {} calls={}",
                self.ids,
                self.binding
                    .signatures
                    .iter()
                    .map(ScalarFuncSig::as_str_name)
                    .collect::<Vec<_>>()
                    .join(",")
            ));
        }
        sql_proof_trace!(
            "TiForth experimental SQL {} opened {} outputs={}",
            self.label,
            self.ids,
            self.binding.output_schema.fields().len()
        );
        Ok(())
    }

    /// #refine:#390: by the simplest connection.
    fn start_simple(&mut self, opening: &Opening) -> Result<(), ExecError> {
        use tiforth_sql_push::simple;
        let pipes = self.pipes(&opening.plan, self.tasks)?;
        let mut child = lock_read(&self.reader);
        child.reader.open()?;
        let reader = self.reader.clone();
        let input = simple::Input::native(
            "input",
            child.child(),
            move |chunk| lock_read(&reader).reader.next(chunk),
            opening.schema.clone(),
            opening.memory.clone(),
        );
        drop(child);
        let output = simple::Output {
            schema: self.binding.output_schema.clone(),
            computed: self.binding.computed_outputs.clone(),
            times: self.binding.time_outputs.clone(),
            rounded: None,
            meta: self.meta.clone(),
            memory: opening.memory.clone(),
        };
        let (statement, reported) = (self.statement.clone(), self.sql_error.clone());
        let error = move |error| fragment_error(&statement, &reported, error);
        let accounts = self.template()?.charges.accounts.clone();
        let run = simple::Run::in_order(input, pipes, self.tasks, output, accounts, Box::new(error));
        self.simple = Some(run);
        Ok(())
    }

    fn serial(&mut self) -> &mut SerialRun {
        self.serial
            .get_or_insert_with(|| SerialRun::new("expression fragment", &self.statement))
    }

    /// Starts a run with several tasks planned, in its first Next: before that
    /// it reads nothing, as the native ProjectionExec's workers. This thread
    /// reads up to two pages, of the rows this Next asks for. An input that
    /// ended with them has one task, which goes on on this thread; only then
    /// are the members' pipes made. Of Projections alone one task goes on for
    /// a longer input too, until the others pay ([`Overlap`]).
    fn start_planned(&mut self) -> Result<(), ExecError> {
        let run = self.run.as_mut();
        let Some((run, planned)) = run.and_then(|run| run.planned.take().map(|own| (run, own)))
        else {
            return Ok(());
        };
        let first = FirstPages::of(run.reader.clone(), run.ask.rows(), RunTasks::pages());
        // A Projection hands up each page before the next is read and keeps
        // nothing of it, so the others can take over between any two.
        let mut stages = self.binding.stages.iter();
        let alone = match RunTasks::after(&first) {
            RunTasks::One => None,
            RunTasks::Planned => match stages.all(FragmentStage::is_projection) {
                true => Overlap::alone(self.tasks),
                false => None,
            },
        };
        if alone.is_none() && RunTasks::after(&first) == RunTasks::Planned {
            return self.start_several(planned, first);
        }
        run.first = Some(first);
        let pipes = self.pipes(&planned.pipes, 1)?;
        let memory = planned.memory.clone();
        self.serial().open(Vec::new(), pipes, memory);
        let run = self.run.as_mut().expect("the run of this opening");
        run.alone = alone.map(|overlap| (planned, overlap));
        Ok(())
    }

    /// The planned tasks take over from the one that ran alone, whose pages
    /// the writer has.
    fn take_over(&mut self, planned: PlannedRun) -> Result<(), ExecError> {
        self.serial().close();
        let run = self.run.as_mut().expect("the run of this opening");
        let first = run.first.take().expect("the input of the one task");
        self.start_several(planned, first)
    }

    /// Starts the planned tasks on the rest of the input: `first`.
    fn start_several(&mut self, planned: PlannedRun, first: FirstPages) -> Result<(), ExecError> {
        let PlannedRun { pipes, memory } = planned;
        let tasks = self.tasks;
        // Several read ahead of the writer, as the native ProjectionExec's
        // workers do, and hand it their pages in read order, one page per
        // writer Next from the one-page outlet: its chunks are the native
        // child's, as from the native ProjectionExec. Each task holds at most
        // one page read and not yet taken by the writer, the one in the outlet
        // included (`hold_pages_until_taken`): at most `tasks` child chunks are
        // in flight, each of at most the required rows of the Next current at
        // its read. The native ProjectionExec (projection.rs
        // `take_parallel_chunks`) holds at most one output chunk per worker
        // fetched and not yet returned to its parent, so at most `workers`
        // child chunks. It fetches only inside its parent's Next, at most
        // `workers - 1` ahead once a Next returned; the tasks also read between
        // two Nexts, up to `tasks` ahead: at most one chunk more than native
        // while the writer is outside Next.
        let options = host_run::RunOptions {
            on_demand: false,
            step_events: true,
            fill: 0,
        };
        let pipes = self.pipes(&pipes, tasks)?;
        let (round, host) = match &mut self.inner {
            Some(inner) => inner.begin(&self.statement, options)?,
            None => {
                let run_statement = self.statement.clone().with_coprocessor_worker_scope();
                let round = StatementRound::open(&run_statement, options);
                let host = round.host("tidb-tiforth-reader", 1);
                (round, host)
            }
        };
        let native: Arc<Mutex<dyn NativeRead>> = Arc::new(Mutex::new(first));
        let source = host.input::<TiForthTypes>("fragment reader", native);
        let sink = host.outlet::<TiForthTypes>(tasks, &memory, None);
        host.release_in_order(tasks);
        source.in_order();
        host.hold_pages_until_taken();
        if self.binding.stages.iter().all(FragmentStage::is_projection) {
            // A Projection makes one page of a page.
            host.one_output_each();
        }
        // A failed input fails the run in input order, with its own task's
        // error, as the native ProjectionExec's earliest one.
        let pipes = InputOrderedPipe::wrap(
            pipes,
            tasks,
            &host.input_ordered_failure(),
            &self.statement,
            &self.sql_error,
        );
        let statement = self.statement.clone();
        let sql_error = self.sql_error.clone();
        #[cfg(test)]
        if let Some(started) = &self.hooks.started {
            started(&round);
        }
        round.spawn(async move {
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
            result
                .map(drop)
                .map_err(|error| fragment_error(&statement, &sql_error, error))
        });
        if let Some(run) = &mut self.run {
            run.round = Some(round);
        }
        sql_proof_trace!(
            "TiForth experimental SQL {} tasks {} tasks={tasks}",
            self.label,
            self.ids
        );
        Ok(())
    }

    fn read_next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        if let Some(simple) = &mut self.simple {
            return simple.next(req);
        }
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
        if let Some(asked) = &run.asked {
            asked.store(limit.get(), Ordering::Relaxed);
        }
        let statement = &self.statement;
        statement
            .check()
            .map_err(|error| ExecError::Mysql(error.to_mysql_error()))?;
        // The child's rows and the members' handoffs count toward this
        // Next, on whichever thread its read and steps run.
        let next_io = ruv2::current_next_io_acc();
        {
            // A standalone Selection gives its child an independent native
            // Chunk. The parent's row limit only controls delivery of the
            // selected rows.
            let rows = match run.full_reads {
                true => run.max_chunk_size,
                false => limit.get(),
            };
            *run.ask.next.lock().unwrap() = (rows, next_io.clone());
        }
        // Only a child that is read again after its end needs to know it.
        let reads_again = run.fill && self.inner.is_some();
        let previous_eof = reads_again
            && lock_read(&run.reader)
                .input
                .as_ref()
                .expect("an open fragment input")
                .input_eof;
        // Several tasks: their work counts toward this Next until it returns.
        let _charged = run
            .charge
            .clone()
            .map(|charge| charge.begin(next_io.clone()));
        if let Some(meter) = run.meters.last() {
            *meter.parent.lock().unwrap() = InputMeter(InputOf::Next(next_io));
        }
        self.start_planned()?;
        // As the native ProjectionExec and LimitExec, whatever the parent
        // asks for: the rows of one child chunk.
        let selects = self.binding.stages.iter().any(FragmentStage::is_selection);
        let mut remaining = if selects { limit } else { NonZeroUsize::MAX };
        loop {
            let (statement, ctx) = (&self.statement, &self.binding.statement_policy.1);
            let run = self.run.as_mut().expect("the run of this opening");
            let reported = ctx.warning_count();
            let taken = match (&mut run.round, &mut self.serial) {
                (Some(round), _) => round.take(remaining.get()),
                (None, Some(serial)) => {
                    let mut overlap = run.alone.as_mut().map(|(_, overlap)| overlap);
                    if let Some(overlap) = &mut overlap {
                        overlap.entered();
                    }
                    let taken = serial.take(
                        remaining.get(),
                        || {
                            let mut read = || match &mut run.first {
                                // Fails as the read of a task does.
                                Some(first) => recover_worker_panic(|| first.read()),
                                None => lock_read(&run.reader).read(),
                            };
                            let Some(overlap) = &mut overlap else {
                                return read();
                            };
                            match overlap.pays() {
                                // For the one task the input ends here.
                                true => Ok(None),
                                false => overlap.read(read),
                            }
                        },
                        |error| fragment_error(statement, &self.sql_error, error),
                    );
                    let stopped = overlap.is_some_and(|overlap| {
                        overlap.left();
                        overlap.stopped()
                    });
                    if stopped && matches!(taken, Ok(None)) {
                        let (planned, _) = run.alone.take().expect("the planned tasks");
                        self.take_over(planned)?;
                        continue;
                    }
                    taken
                }
                (None, None) => Err(ExecError::internal("TiForth SQL fragment is not open")),
            };
            let (page, rows) = match taken {
                Ok(Some(taken)) => taken,
                Ok(None) => break,
                Err(error) => {
                    run.held.hold(
                        error,
                        req.num_rows(),
                        reported,
                        lock_read(&run.reader).read_failed(),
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
            if run.own_rows {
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
            #[cfg(test)]
            crate::host_parity::trace(format_args!(
                "TiForth SQL {} handoff rows={} relaxed={}",
                self.label,
                page.num_rows(),
                page.schema()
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
                &page,
                0..page.num_rows(),
                self.binding.page_output(),
                self.meta.ret_field_types(),
                req,
                &self.output_check,
                &self.boundary,
            )?;
            // The rows are in the parent's chunk: release the page before
            // reading on, as native holds no other copy of them.
            drop(page);
            // A Selection on full pages has filled its chunk.
            if !run.fill || run.asked.is_some() {
                break;
            }
            let Some(demand) = NonZeroUsize::new(limit.get().saturating_sub(req.num_rows())) else {
                break;
            };
            remaining = demand;
        }
        let run = self.run.as_mut().expect("the run of this opening");
        // A batched Selection may consume EOF while filling a nonempty
        // chunk. On the next demand Go asks the child again. Apply and
        // recursive CTE keep that child open for the round, even though
        // BP has finished. Forward the real read and any error before
        // closing this round.
        if previous_eof && req.num_rows() == 0 && lock_read(&run.reader).read()?.is_some() {
            return Err(ExecError::internal(
                "reopened Selection child returned rows after EOF",
            ));
        }
        if req.num_rows() != 0 {
            run.pages += 1;
            for meter in &run.meters {
                meter.delivered_next();
            }
            // Its row leaves after the end of what is below it.
            if let Some(top) = self.binding.max_one_row() {
                run.meters[..top]
                    .iter()
                    .for_each(|meter| meter.handoff_end());
            }
            sql_proof_trace!(
                "TiForth SQL {} output {} page={} rows={} reads={}",
                self.label,
                self.ids,
                run.pages,
                req.num_rows(),
                run.ask.reads()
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
                run.ask.reads(),
                run.pages
            );
        }
        Ok(())
    }

    // Stop before joining. A child already inside next may finish that
    // batch; the stopped read service admits no further native calls.
    // Never hold the child lock while joining its producer.
    fn finish_inner(&mut self) -> Result<(), ExecError> {
        self.stop();
        let inner = self.inner.as_mut().expect("a reopenable executor");
        let joined = inner.wait();
        let mut child = lock_read(&self.reader);
        child.input = None;
        let closed = if std::mem::take(&mut inner.opened) {
            child.reader.close()
        } else {
            Ok(())
        };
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
    fn agg_tree_input_empty(&self) -> bool {
        lock_read(&self.reader).reader.agg_tree_input_empty()
    }

    fn open(&mut self) -> Result<(), ExecError> {
        if self.inner.is_none() {
            return self.start(inner::Bindings::default());
        }
        self.finish_inner()?;
        let values = self.opening_values()?;
        self.output_check = OutputCheck::default();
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
        self.stop();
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
mod diagnostic_tests {
    use super::*;

    #[test]
    fn integer_warning_precision_counts_original_runes_and_keeps_bytes() {
        use tiforth_types::statement::SqlCondition;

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
            let error = mysql_condition(RenderedCondition::new(
                SqlCondition {
                    mysql_code: 1292,
                    sqlstate: *b"22007",
                    template_id: 1292,
                    signed_args: [0; 2],
                },
                &[b"INTEGER", &operand],
            ))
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

#[cfg(test)]
mod meter_tests {
    use super::*;

    /// A task hands its page on in the middle of its next read: the rows of
    /// that read count toward its next handoff, or the end.
    #[test]
    fn a_read_counts_after_the_handoff_it_overlaps() {
        let metrics = Arc::new(tidb_execdetails::ruv2_metrics::RUV2Metrics::new());
        let meter = MemberMeter {
            cache: ruv2::Ruv2NextCache::new("*executor.SelectionExec", Some(&metrics)),
            above: None,
            inputs: (0..2).map(|_| Default::default()).collect(),
            parent: Mutex::new(InputMeter::uncounted()),
            charge: None,
            stats: None,
            loops: MemberLoops::Handoff,
            asked: None,
            width: None,
            ended: AtomicBool::new(false),
        };
        // As the child's Next, which counts its rows as it returns.
        let returns = |rows| ruv2::current_next_io_acc().unwrap().add_input(rows, 1);
        let units = || crate::host_parity::ru(&metrics)["l2"]["SelectionExec"].clone();
        meter.read(1, || returns(4));
        meter.read(1, || {
            meter.handoff(1, 2, 1);
            assert_eq!(units(), 6);
            returns(3);
        });
        assert_eq!(units(), 6);
        meter.handoff_end();
        assert_eq!(units(), 9);
    }
}

#[cfg(any(test, feature = "tiforth-count-test"))]
pub use hashjoin::JoinTest;
#[cfg(test)]
pub(crate) use tiforth_sql_push::host_run::run_steps_off_writer;

pub(super) use tiforth_sql_push::hashjoin;

#[cfg(test)]
mod carried_page_tests {
    use super::*;

    /// [`input_page_of`] every column of `chunk`.
    fn input_page_under(
        chunk: &Chunk,
        schema: &SchemaRef,
        native: &[FieldType],
        memory: &HostMemory,
        carrier: &SchemaRef,
        inlet: Inlet<'_>,
    ) -> Result<Arc<RecordBatch>, ArrowError> {
        let slots: Vec<usize> = (0..native.len()).collect();
        input_page_of(chunk, schema, native, &slots, memory, carrier, inlet)
    }

    use tidb_datatype::{Datum, FieldTypeCode, FieldTypeFlags};
    use tidb_expr::{constant::Constant, new_function::new_function};

    #[test]
    fn a_selection_without_a_condition_keeps_every_row() {
        let ctx = crate::StmtContext::for_query();
        let memory = tidb_tiforth_statement::bind_page(&crate::StatementMemory::default()).unwrap();
        let types = [FieldType::new(FieldTypeCode::LongLong)];
        let schema = Schema::new(vec![Column::new(1, types[0].clone())]);
        let fields = input_fields_from(&schema, &types, field_type).unwrap();
        let input = LogicalSchema::new(&fields).unwrap();
        let (predicate, _) =
            bind_predicate(&schema, &types, &mut [], &schema, input, &ctx, None, None)
                .unwrap()
                .unwrap();
        let page = RecordBatch::try_new(
            page_schema(input),
            vec![Arc::new(Int64Array::from(vec![Some(1), None]))],
        )
        .unwrap();
        let plan = selection_pipe::SelectionPlan::compile(&predicate, input).unwrap();
        let kept = selection_pipe::SelectionPipe::from_bound(plan, memory, 1)
            .evaluate(&page)
            .unwrap();
        assert_eq!(kept, BooleanArray::from(vec![true, true]));
    }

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
            tiforth_binding::plan_unplanned(expressions, 4);
            let binding = bind_projection(
                expressions,
                vec![("x".into(), result_type.clone())],
                &MemberOutput::of_types(&[("c".into(), bigint.clone())]).unwrap(),
                &ctx,
                None,
                None,
            )
            .unwrap()
            .expect("the native output declaration admits this bound call")
            .with_statement(&ctx)
            .unwrap();
            let StageOperator::Projection(bound) = &binding.stages[0].operator else {
                panic!("expected Projection");
            };
            assert!(bound.outputs[0].1.result_type().nullable);
            assert_eq!(binding.output_schema.field(0).is_nullable(), is_nullable);
            let plan = binding.projection_program(0, bound, logical).unwrap();
            let projection = Projection::<TiForthTypes>::from_bound(plan, memory.clone(), 0);
            let page = projection.project(&input).unwrap();
            let native = [result_type];
            let mut chunk = Chunk::new(&native, 2, 2);
            let written = write_page(
                &page,
                0..2,
                binding.page_output(),
                &native,
                &mut chunk,
                &OutputCheck::default(),
                &Boundary::default(),
            );
            if is_nullable {
                written.unwrap();
                // Go 455ad14a: SELECT c + 1 with stored [7, NULL] and NOT NULL c.
                assert_eq!(chunk.get_row(0).get_datum_row(&native), vec![Datum::Int(8)]);
                assert_eq!(chunk.get_row(1).get_datum_row(&native), vec![Datum::Null]);
            } else {
                // The host checks the rows it receives, not the Projection.
                let error = format!("{:?}", written.unwrap_err());
                assert!(error.contains("NullabilityViolation"), "{error}");
            }
        }
    }

    /// Every condition is the Go error of its raise site: its class, which
    /// native code compares, and the argument Go redacts.
    #[test]
    fn conditions_are_the_errors_go_raises() {
        use tidb_datatype::types_errors as types;
        use tidb_expr::expression_errors as expression;
        use tidb_mysql::errors::RedactionMode;
        use tidb_terror::{TerrorClass, TerrorCode, TerrorError};
        use tiforth_types::statement::SqlCondition;

        let parser =
            TerrorError::registered_from_catalog(TerrorClass::Parser, TerrorCode::new(1300));
        let float = 1e19_f64.to_bits() as i64;
        type Raised<'a> = (&'a TerrorError, u32, [i64; 2], &'a [&'a [u8]], [&'a str; 3]);
        let same = |text| [text; 3];
        let raised: &[Raised<'_>] = &[
            (
                &types::ERR_TRUNCATED_WRONG_VAL,
                1292,
                [0; 2],
                &[b"INTEGER", "1‹x".as_bytes()],
                [
                    "Truncated incorrect INTEGER value: '1‹x'",
                    "Truncated incorrect INTEGER value: '?'",
                    "Truncated incorrect INTEGER value: '‹1‹‹x›'",
                ],
            ),
            (
                &types::ERR_WRONG_VALUE,
                0x1292_0002,
                [0; 2],
                &[b"time", b"25:00"],
                [
                    "Incorrect time value: '25:00'",
                    "Incorrect time value: '?'",
                    "Incorrect time value: '‹25:00›'",
                ],
            ),
            (
                &expression::ERR_TRUNCATED_WRONG_VALUE,
                0x1292_0003,
                [0; 2],
                &[b"DECIMAL", b"0.1"],
                [
                    "Truncated incorrect DECIMAL value: '0.1'",
                    "Truncated incorrect DECIMAL value: '?'",
                    "Truncated incorrect DECIMAL value: '‹0.1›'",
                ],
            ),
            (
                &parser,
                1300,
                [0; 2],
                &[b"gbk", b"80"],
                [
                    "Invalid gbk character string: '80'",
                    "Invalid gbk character string: '?'",
                    "Invalid gbk character string: '‹80›'",
                ],
            ),
            (
                &expression::ERR_WARN_ALLOWED_PACKET_OVERFLOWED,
                1301,
                [16, 0],
                &[b"concat"],
                same("Result of concat() was larger than max_allowed_packet (16) - truncated"),
            ),
            (
                &types::ERR_DATA_TOO_LONG,
                1406,
                [23, 26],
                &[],
                same("Data Too Long, field len 23, data len 26"),
            ),
            (
                &types::ERR_OVERFLOW,
                1690,
                [0; 2],
                &[b"DECIMAL", b"(Column#0 / Column#0)"],
                [
                    "DECIMAL value is out of range in '(Column#0 / Column#0)'",
                    "DECIMAL value is out of range in '?'",
                    "DECIMAL value is out of range in '‹(Column#0 / Column#0)›'",
                ],
            ),
            (
                &types::ERR_OVERFLOW,
                0x1690_0001,
                [float, 0],
                &[b"bigint"],
                same("constant 1e+19 overflows bigint"),
            ),
            (
                &types::ERR_OVERFLOW,
                0x1690_0002,
                [-1, 0],
                &[b"bigint"],
                same("constant 18446744073709551615 overflows bigint"),
            ),
            (
                &types::ERR_OVERFLOW,
                0x1690_0003,
                [-1, 0],
                &[b"bigint"],
                same("constant -1 overflows bigint"),
            ),
            (
                &types::ERR_OVERFLOW,
                0x1690_0005,
                [0; 2],
                &[],
                same("%s value is out of range in '%s'"),
            ),
            (
                &types::ERR_TRUNCATED,
                1265,
                [0; 2],
                &[],
                same("Data truncated for column '%s' at row %d"),
            ),
            (
                &expression::ERR_DIVISION_BY_ZERO,
                1365,
                [0; 2],
                &[],
                same("Division by 0"),
            ),
            (
                &types::ERR_INVALID_JSON_TEXT,
                3140,
                [0; 2],
                &[b"x"],
                [
                    "Invalid JSON text: x",
                    "Invalid JSON text: ?",
                    "Invalid JSON text: ‹x›",
                ],
            ),
            (
                &types::ERR_INVALID_JSON_CHARSET,
                3144,
                [0; 2],
                &[b"binary"],
                same("Cannot create a JSON value from a string with CHARACTER SET 'binary'."),
            ),
            (
                &types::ERR_JSON_DOCUMENT_TOO_DEEP,
                3157,
                [0; 2],
                &[],
                same("The JSON document exceeds the maximum depth."),
            ),
            (
                &types::ERR_JSON_DOCUMENT_NULL_KEY,
                3158,
                [0; 2],
                &[],
                same("JSON documents may not contain NULL member names."),
            ),
            (
                &types::ERR_UNSUPPORTED_SECOND_ARGUMENT_TYPE,
                8067,
                [0; 2],
                &[b"b"],
                same("JSON_OBJECTAGG: unsupported second argument type b"),
            ),
            (
                &types::ERR_JSON_OBJECT_KEY_TOO_LONG,
                8129,
                [0; 2],
                &[],
                same("TiDB does not yet support JSON objects with the key length >= 65536"),
            ),
            (
                &expression::ERR_CANNOT_CONVERT_STRING,
                3854,
                [0; 2],
                &[b"\\x80", b"binary", b"gbk"],
                same("Cannot convert string '\\x80' from binary to gbk"),
            ),
            (
                &types::ERR_CAST_AS_SIGNED_OVERFLOW,
                8030,
                [0; 2],
                &[],
                same(
                    "Cast to signed converted positive out-of-range integer to its negative \
                     complement",
                ),
            ),
        ];
        let modes = [
            RedactionMode::Disabled,
            RedactionMode::Enabled,
            RedactionMode::Marker,
        ];
        for &(go, template_id, signed_args, byte_args, texts) in raised {
            let native = go.to_sql_error();
            let mut sqlstate = [0; 5];
            sqlstate.copy_from_slice(native.state.as_bytes());
            let template = SqlCondition {
                mysql_code: native.code,
                sqlstate,
                template_id,
                signed_args,
            };
            for (mode, text) in modes.into_iter().zip(texts) {
                let report = RenderedCondition::new(template, byte_args);
                let error = mysql_error_under(mode, report).unwrap();
                assert!(error.equal(go), "{text}");
                assert_eq!(
                    (error.code, error.state, error.message.as_str()),
                    (native.code, sqlstate, text)
                );
            }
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
            std::collections::HashMap::from([("schema".to_owned(), "declared".to_owned())]),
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
                    // As stored: no integer digit below one.
                    let integer = match i.abs_diff(150) {
                        0 => "".to_owned(),
                        integer => integer.to_string(),
                    };
                    c.append_my_decimal(
                        s,
                        &decimal(&format!("{sign}{integer}.{:03}", i * 37 % 1000)),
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
        // A scale the two operands do not add up to keeps the product in words.
        let product_type =
            field_type(&declared(FieldTypeCode::NewDecimal, 40, 3, "", false)).unwrap();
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
                    conversion_flags_raw: 0,
                    pushdown_flags_raw: None,
                    error_levels_raw: [SourceErrorLevel::Error as u8; 7],
                })
                .unwrap(),
                time_zone: CivilTimeZone::UTC,
                now: StatementInstant::from_unix(0, 0).unwrap(),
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
            let result_memory =
                tidb_tiforth_statement::bind_page_floor(&statement, floor.clone()).unwrap();
            let outputs = [
                ("computed".into(), result),
                ("borrowed".into(), number.clone()),
            ];
            let plan = ProjectionPlan::compile(&outputs, schema).unwrap();
            let projection = Projection::<TiForthTypes>::from_bound(&plan, result_memory, 0)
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
            assert_eq!(floor.charges(), (0, expected, expected), "{name}");
            match name {
                "nullable addition" => assert_eq!(output.column(0).null_count(), 2),
                "concat" | "working decimal" => assert_eq!(output.column(0).null_count(), 1),
                _ => {}
            }
            // The test holds the delivered column too; release it with the batch.
            drop(column);
            drop(output);
            assert_eq!(floor.charges(), (0, 0, 0), "{name}");
        }
    }

    #[test]
    fn mixed_chunk_conversion_accounts_for_all_imported_buffers() {
        use tidb_datatype::{CoreTime, Time, VectorFloat32};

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
        tidb_tiforth_statement::host_parity_record_grants(&statement);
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
        let grants = tidb_tiforth_statement::host_parity_take_grants(&statement);
        assert!(!grants.is_empty());
        for (site, _, _) in grants {
            assert!(
                [
                    input_sites::VALUES,
                    input_sites::VALIDITY,
                    input_sites::BYTE_OFFSETS,
                    input_sites::BYTE_VALUES,
                    input_sites::PACKED_CIVIL,
                    input_sites::CIVIL_STATUS,
                    input_sites::VECTOR_OFFSETS,
                    input_sites::NARROWED_INTEGERS,
                ]
                .map(SiteId::host)
                .contains(&site),
                "{site}"
            );
        }

        drop(page);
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
                PageOutput::passed(&schema, &vec![false; schema.fields().len()]),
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

    /// A page without columns, as a Selection over the one-row dual table
    /// answers, adds its rows to the Chunk's count.
    #[test]
    fn pages_without_columns_keep_their_rows() {
        let schema: SchemaRef = Arc::new(ArrowSchema::empty());
        let page = RecordBatch::try_new_with_options(
            schema.clone(),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(3)),
        )
        .unwrap();
        let mut written = Chunk::new(&[], 32, 1024);
        let checked = OutputCheck::default();
        for (rows, count) in [(0..1, 1), (1..3, 3), (3..3, 3)] {
            write_page(
                &page,
                rows,
                PageOutput::passed(&schema, &vec![false; schema.fields().len()]),
                &[],
                &mut written,
                &checked,
                &Boundary::default(),
            )
            .unwrap();
            assert_eq!(written.num_rows(), count);
        }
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
                PageOutput::passed(&schema, &vec![false; schema.fields().len()]),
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
