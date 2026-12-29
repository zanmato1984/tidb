//! The Sorts and TopNs of the segments (`tiforth_segments`).
//!
//! One among other members is a stage of their segment (`StageSort`,
//! `tiforth_sql_count`): its rows are the pages the member below hands it.
//!
//! Of one that is a segment of its own, TiForth orders the key columns and
//! the native rows stay in their chunks (`tiforth_host_rows`), so a column
//! that is no key has any type and is copied once, into the caller's chunk.
//! One task reads, orders and hands up the rows on the thread that calls
//! Next, as the native SortExec does. It spills when the statement reaches
//! its memory quota, on the native executor's action.
//!
//! A TopN over a prefix index (`PhysicalTopN::prefix_col`) is always a
//! segment of its own: it stops its native input at the end of a group of
//! equal prefixes (`RankEnd`), which only rows in the index's order have.

use super::tiforth_host_rows::{append_rows, ChunkColumns};
use super::tiforth_route_stats::{Boundary, RouteStats};
use super::tiforth_routes::OrDecline;
use super::tiforth_sql_count::{
    native_error, plan_sort, spill_io::NativeSpill, PlannedStage, StageKind,
};
use super::tiforth_sql_projection::{
    input_fields_from, input_page_of, limit_columns, page_layouts, page_schema, serial::SerialRun,
    LimitColumns, MemberOutput,
};
use super::*;
use crate::ExecError;
use arrow_schema::{ArrowError, SchemaRef};
use broken_pipeline::{OpOutput, PipeOperator, SharedPipeOp, SharedSinkOp, TaskContext, ThreadId};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, Weak};
use tidb_datatype::Datum;
use tidb_executor_sortexec::{
    sort_partition::spill_action_of, topn::RankPrefix, topn_spill::TopNSpillAction,
};
use tidb_expr::tiforth_binding::field_type;
use tidb_memory::{ActionOnExceed, ArcAction, BaseOomAction, Tracker, DEF_LOG_PRIORITY};
use tiforth_memory::HostMemory;
use tiforth_operator::merge_join::MergeJoinSplit;
use tiforth_operator::ordering::sort::Sort;
use tiforth_operator::ordering::topn::{TopN, TopNCount};
use tiforth_operator::ordering::{
    Held, NullPlacement, OrderPlan, OrderScope, OrderingError, OrderingSpill, SealRun,
    SortDirection, SortKey, SortKeyType,
};
use tiforth_operator::partition_keys::PartitionKey;
use tiforth_operator::TiForthTypes;
use tiforth_pipeline::push::Breaker;
use tiforth_types::{Batch, HostError, HostPage, LogicalSchema};

#[cfg(test)]
#[path = "tiforth_sort_tests.rs"]
pub(super) mod tests;

/// The rows of its input, in order, that one hands up.
#[derive(Clone, Copy, Debug)]
enum Rows {
    /// A Sort.
    All,
    /// A TopN: `count` of them after the first `offset`.
    Top { offset: usize, count: usize },
}

impl Rows {
    /// Of the Sort or TopN `plan`, for this execution: a cached plan's rebuild
    /// can give a TopN another LIMIT.
    fn of(plan: &PhysicalPlan) -> Self {
        let PhysicalPlan::TopN(topn) = plan else {
            return Self::All;
        };
        let offset = usize::try_from(topn.offset).unwrap_or(usize::MAX);
        let count = usize::try_from(topn.count).unwrap_or(usize::MAX);
        Self::Top {
            offset,
            // There are no more rows than that, as in the native `totalLimit`.
            count: count.min(usize::MAX - offset),
        }
    }

    fn kind(self) -> StageKind {
        match self {
            Self::All => StageKind::Sort,
            Self::Top { .. } => StageKind::TopN,
        }
    }

    /// The most rows that a task keeps.
    fn kept(self) -> usize {
        match self {
            Self::All => usize::MAX,
            Self::Top { offset, count } => offset + count,
        }
    }
}

/// How a Shuffle's Sort hands up its rows: on `lanes` tasks, each in order, and
/// those of equal `keys` on one.
#[derive(Clone)]
struct Split {
    keys: Vec<PartitionKey>,
    lanes: NonZeroUsize,
}

/// A core Sort or TopN.
#[derive(Clone)]
enum Operator {
    Sort(Sort),
    TopN(TopN),
}

impl Operator {
    /// By `order` over pages of `schema`, which `tasks` tasks read, in result
    /// pages of the columns `output` and of `page_rows` rows. Those of one
    /// alone come out in the host's own rows, so no key does. `split`: of a
    /// Shuffle's Sort.
    fn bind(
        rows: Rows,
        schema: SchemaRef,
        order: Vec<SortKey>,
        output: Vec<usize>,
        page_rows: NonZeroUsize,
        tasks: NonZeroUsize,
        split: Option<&Split>,
    ) -> Result<Self, OrderingError> {
        Ok(match rows {
            Rows::All => {
                let scope = OrderScope::Global(());
                let plan = OrderPlan {
                    order,
                    output,
                    scope,
                };
                let sort = Sort::bind(schema, plan, page_rows, tasks)?;
                Self::Sort(match split {
                    Some(split) => sort.partitioned_by(&split.keys, split.lanes)?,
                    None => sort,
                })
            }
            Rows::Top { offset, count } => {
                let scope = OrderScope::Global(offset);
                let plan = OrderPlan {
                    order,
                    output,
                    scope,
                };
                let count = TopNCount::Limited(count);
                Self::TopN(TopN::bind_plan(schema, plan, count, page_rows, tasks)?)
            }
        })
    }

    fn sink(
        &self,
        memory: HostMemory,
        spill: Option<OrderingSpill>,
        check: impl Fn() -> Result<(), ArrowError> + Send + Sync + 'static,
    ) -> Result<SharedSinkOp<TiForthTypes>, OrderingError> {
        match (self, spill) {
            (Self::Sort(sort), spill) => sort.sink_with_cancel(memory, spill, check),
            // Its steps are short: the pipe before it checks the statement for
            // each page (`InputRows`), and `SerialRun` for each step.
            (Self::TopN(topn), Some(spill)) => Ok(topn.sink_with_spill(memory, spill)),
            (Self::TopN(topn), None) => Ok(topn.sink(memory)),
        }
    }
}

/// A Sort or a TopN bound over its child's rows, for every execution of its
/// plan.
pub(super) struct PlannedSort {
    /// Of `keys`.
    order: Vec<SortKey>,
    keys: KeyColumns,
    /// The columns of its child it hands up.
    output: LimitColumns,
    /// Of a TopN over a prefix index.
    rank: Option<RankPrefix>,
    /// It as a stage below other members of its segment; `None` where TiForth
    /// cannot declare every column of its child, and over a prefix index.
    stage: Option<PlannedStage>,
}

impl PlannedSort {
    pub(super) fn stage(&self) -> Option<&PlannedStage> {
        self.stage.as_ref()
    }
}

/// The child columns TiForth reads: field `i` is column `slots[i]`.
#[derive(Clone)]
pub(super) struct KeyColumns {
    pub(super) slots: Vec<usize>,
    pub(super) native: Vec<FieldType>,
    pub(super) schema: SchemaRef,
}

impl std::fmt::Debug for PlannedSort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlannedSort")
            .field("order", &self.order)
            .field("slots", &self.keys.slots)
            .field("output", &self.output)
            .field("rank", &self.rank)
            .finish()
    }
}

/// The child columns a Sort or a TopN orders by, of the `columns` there are,
/// each with whether it is descending: `keys`, resolved against the child's
/// output. `None`, noted why, where it stays native.
fn key_columns(keys: &[(Expression, bool)], columns: usize) -> Option<Vec<(usize, bool)>> {
    let mut order = Vec::with_capacity(keys.len());
    for (key, descending) in keys {
        let column = match key {
            Expression::Column(column) => column,
            // As natively: every row has the same key.
            Expression::Constant(_) => continue,
            // An EXPLAIN that leaves its subqueries unevaluated.
            Expression::ScalarSubQuery(_) => {
                return None.or_decline_as("R28", "sort.expression_variant");
            }
            _ => return None.or_impossible("sort.key_expression"),
        };
        let column = usize::try_from(column.index)
            .ok()
            .filter(|&column| column < columns)
            .or_impossible("sort.key_column")?;
        order.push((column, *descending));
    }
    if order.is_empty() {
        return None.or_impossible("sort.constant_keys");
    }
    Some(order)
}

fn sort_key(slot: usize, value_type: SortKeyType, descending: bool) -> SortKey {
    SortKey {
        slot,
        value_type,
        // NULL is the lowest value.
        direction: match descending {
            true => SortDirection::Descending,
            false => SortDirection::Ascending,
        },
        nulls: match descending {
            true => NullPlacement::Last,
            false => NullPlacement::First,
        },
    }
}

/// The child columns the Sort or TopN `plan`, with the output `schema`, hands
/// up: those a TopN's plan keeps, and of a Sort the first ones, as many as its
/// own schema has. A Projection injected below a Sort appends its keys to the
/// child's columns and leaves the Sort's schema as it was. Native `SortExec`
/// goes by position too: a plan can declare the columns under other ids.
fn output_columns(plan: &PhysicalPlan, schema: &Schema, input: &Schema) -> Option<LimitColumns> {
    match plan {
        PhysicalPlan::TopN(_) => limit_columns(schema, input).or_impossible("topn.output_column"),
        _ => {
            let first = 0..schema.len();
            (first.end <= input.len())
                .then(|| (first.end < input.len()).then(|| first.collect()))
                .or_impossible("sort.output_column")
        }
    }
}

/// Binds the Sort or TopN `plan` by `keys` (each with whether it is
/// descending), resolved against its child's output `input`, as a stage over
/// the members of its segment, which hand it `below` on `tasks` tasks. `schema`
/// is its output's. `lanes`: of a Shuffle's Sort, the columns that split its
/// rows among the workers, and how many those are. Also what it hands the
/// member above.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_over(
    plan: &PhysicalPlan,
    schema: &Schema,
    keys: &[(Expression, bool)],
    input: &ExecutorMeta,
    below: &MemberOutput,
    tasks: NonZeroUsize,
    lanes: Option<(&[usize], NonZeroUsize)>,
) -> Option<(PlannedStage, MemberOutput)> {
    let native = input.ret_field_types();
    let fields = below.logical_fields();
    let split = match lanes {
        Some((columns, lanes)) => {
            let key = |&slot: &usize| {
                let sql_type = fields.get(slot)?.sql_type;
                Some(PartitionKey { slot, sql_type })
            };
            let keys = columns.iter().map(key).collect::<Option<_>>()?;
            Some(Split { keys, lanes })
        }
        None => None,
    };
    let order = key_columns(keys, native.len())?
        .into_iter()
        .map(|(column, descending)| {
            let value_type = SortKeyType::Sql(fields.get(column)?.sql_type);
            Some(sort_key(column, value_type, descending))
        })
        .collect::<Option<Vec<_>>>()?;
    let output: Vec<usize> = match output_columns(plan, schema, input.schema())? {
        Some(columns) => columns.to_vec(),
        None => (0..native.len()).collect(),
    };
    let above = below.limited(&output)?;
    let bind =
        |schema| StageSort::bind(Rows::of(plan), schema, order, output.clone(), tasks, split);
    let stage = plan_sort(bind, below, &above, &output, native)?;
    Some((stage, above))
}

/// The prefix of the TopN `plan` over a prefix index whose groups end its
/// read; `None` within, where it has none.
fn rank_prefix(plan: &PhysicalPlan, input: &ExecutorMeta) -> Option<Option<RankPrefix>> {
    let PhysicalPlan::TopN(topn) = plan else {
        return Some(None);
    };
    let Some(prefix) = topn.prefix_col else {
        return Some(None);
    };
    let columns = &input.schema().columns;
    let column = columns
        .iter()
        .position(|column| column.unique_id == prefix)
        .or_impossible("topn.prefix_column")?;
    let ty = input.ret_field_types()[column].clone();
    Some(Some(RankPrefix::new(column, topn.prefix_len as i64, ty)))
}

/// Binds the Sort or TopN `plan` by `keys` (each with whether it is
/// descending), resolved against its native child's output `input`; `schema`
/// is its own output's. `None`, noted why, where it stays native.
pub(super) fn plan(
    plan: &PhysicalPlan,
    schema: &Schema,
    keys: &[(Expression, bool)],
    input: &ExecutorMeta,
) -> Option<PlannedSort> {
    let output = output_columns(plan, schema, input.schema())?;
    let rank = rank_prefix(plan, input)?;
    let mut slots: Vec<usize> = Vec::new();
    let mut order = key_columns(keys, input.ret_field_types().len())?;
    for (column, _) in &mut order {
        let slot = slots.iter().position(|slot| slot == column);
        *column = slot.unwrap_or_else(|| {
            slots.push(*column);
            slots.len() - 1
        });
    }
    let native: Vec<FieldType> = slots
        .iter()
        .map(|&slot| input.ret_field_types()[slot].clone())
        .collect();
    let columns = slots
        .iter()
        .map(|&slot| input.schema().columns[slot].clone());
    let columns = Schema::new(columns.collect());
    let fields = input_fields_from(&columns, &native, field_type)?;
    let declared = LogicalSchema::new(&fields)
        .ok()
        .or_decline_as("R24", "input.field_type")?;
    let layouts = page_layouts(declared);
    let declared = declared
        .with_layouts(&layouts)
        .ok()
        .or_decline_as("R24", "input.field_type")?;
    let order: Vec<SortKey> = order
        .into_iter()
        .map(|(slot, descending)| {
            sort_key(slot, SortKeyType::Sql(fields[slot].sql_type), descending)
        })
        .collect();
    let page = page_schema(declared);
    let key_order = OrderPlan {
        order: order.clone(),
        output: Vec::new(),
        scope: OrderScope::Global(()),
    };
    Sort::plan_schema(&page, &key_order)
        .ok()
        .or_impossible("sort.key_type")?;
    let stage = match rank {
        Some(_) => None,
        None => MemberOutput::of_input(input.schema(), input.ret_field_types())
            .and_then(|below| plan_over(plan, schema, keys, input, &below, NonZeroUsize::MIN, None))
            .map(|(stage, _)| stage),
    };
    Some(PlannedSort {
        stage,
        order,
        output,
        rank,
        keys: KeyColumns {
            slots,
            native,
            schema: page,
        },
    })
}

/// A Sort or a TopN as a stage.
#[derive(Clone)]
pub(super) struct StageSort {
    operator: Operator,
    rows: Rows,
    order: Vec<SortKey>,
    schema: SchemaRef,
    /// The columns of `schema` it hands up.
    output: Vec<usize>,
    split: Option<Split>,
}

impl StageSort {
    /// By `order` over pages of `schema`, which `tasks` tasks read. Each
    /// execution sets its own rows (`Self::of_execution`).
    fn bind(
        rows: Rows,
        schema: SchemaRef,
        order: Vec<SortKey>,
        output: Vec<usize>,
        tasks: NonZeroUsize,
        split: Option<Split>,
    ) -> Result<Self, OrderingError> {
        let page_rows = NonZeroUsize::MIN;
        let (keys, columns) = (order.clone(), output.clone());
        let pages = schema.clone();
        Ok(Self {
            operator: Operator::bind(rows, pages, keys, columns, page_rows, tasks, split.as_ref())?,
            rows,
            order,
            schema,
            output,
            split,
        })
    }

    /// It for an execution, as a side of the join that `split` is of.
    pub(super) fn split_for(self, split: &MergeJoinSplit) -> Result<Self, OrderingError> {
        let operator = match self.operator {
            Operator::Sort(sort) => Operator::Sort(sort.partitioned_for(split)?),
            Operator::TopN(_) => return Err(OrderingError::Protocol("a TopN is not split")),
        };
        Ok(Self { operator, ..self })
    }

    /// Of its input's pages.
    pub(super) fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// It for an execution of `plan`, in result pages of `page_rows` rows.
    pub(super) fn of_execution(
        mut self,
        plan: &PhysicalPlan,
        page_rows: NonZeroUsize,
    ) -> Result<Self, OrderingError> {
        self.rows = Rows::of(plan);
        let tasks = self.tasks().0;
        self.bound_on(tasks, page_rows)
    }

    /// It for the same execution where its input has one task, which then hands
    /// up all its rows; `None` where it has no other.
    pub(super) fn on_one_task(
        &self,
        page_rows: NonZeroUsize,
    ) -> Result<Option<Self>, OrderingError> {
        const ONE: NonZeroUsize = NonZeroUsize::MIN;
        if self.tasks() == (ONE, ONE) {
            return Ok(None);
        }
        let split = None;
        let one = Self {
            split,
            ..self.clone()
        };
        one.bound_on(ONE, page_rows).map(Some)
    }

    fn bound_on(
        mut self,
        tasks: NonZeroUsize,
        page_rows: NonZeroUsize,
    ) -> Result<Self, OrderingError> {
        self.operator = Operator::bind(
            self.rows,
            self.schema.clone(),
            self.order.clone(),
            self.output.clone(),
            page_rows,
            tasks,
            self.split.as_ref(),
        )?;
        Ok(self)
    }

    pub(super) fn kind(&self) -> StageKind {
        self.rows.kind()
    }

    pub(super) fn output_schema(&self) -> &SchemaRef {
        match &self.operator {
            Operator::Sort(sort) => sort.output_schema(),
            Operator::TopN(topn) => topn.output_schema(),
        }
    }

    /// The tasks that consume its input, and those that hand up its rows.
    pub(super) fn tasks(&self) -> (NonZeroUsize, NonZeroUsize) {
        match &self.operator {
            Operator::Sort(sort) => (sort.input_tasks(), sort.output_tasks()),
            Operator::TopN(topn) => (topn.input_tasks(), topn.output_tasks()),
        }
    }

    pub(super) fn sink(
        &self,
        memory: HostMemory,
        spill: Option<OrderingSpill>,
        check: impl Fn() -> Result<(), ArrowError> + Send + Sync + 'static,
    ) -> Result<SharedSinkOp<TiForthTypes>, OrderingError> {
        self.operator.sink(memory, spill, check)
    }

    /// The spill of one opening of it, with plan id `id`.
    pub(super) fn spill(&self, statement: &crate::StatementMemory, id: i32) -> SortSpill {
        SortSpill::of_pages(statement, id, self.rows, self.tasks())
    }
}

/// The executor of the Sort or TopN `plan`, bound as `planned`, over `child`, its
/// built native input, for an execution of `ctx`'s statement. `chain_cut`:
/// why it did not join the segment below it, for its receipt.
pub(super) fn lower(
    plan: &PhysicalPlan,
    planned: &PlannedSort,
    chain_cut: Option<&'static str>,
    child: Box<dyn Executor>,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
) -> Result<Box<dyn Executor>, DriverError> {
    let statement = ctx.statement_memory();
    let meta = meta(ctx, plan, unary_schema(plan, child.as_ref()));
    let page_rows = NonZeroUsize::new(meta.max_chunk_size()).unwrap_or(NonZeroUsize::MIN);
    let kept = Rows::of(plan);
    let operator = Operator::bind(
        kept,
        planned.keys.schema.clone(),
        planned.order.clone(),
        Vec::new(),
        page_rows,
        NonZeroUsize::MIN,
        None,
    )
    .map_err(|error| ExecError::internal(format!("TiForth {}: {error}", kept.kind().name())))?;
    let boundary = Arc::<Boundary>::default();
    // The native executor's: one for every opening.
    let tracker = statement.operator_tracker(i64::from(plan.id()));
    let exec = SqlSortExec {
        rows: ChunkColumns::new(
            child.ret_field_types().to_vec(),
            &statement,
            tracker.clone(),
        ),
        meta,
        id: plan.id(),
        child,
        operator,
        kept,
        output: planned.output.clone(),
        end: (planned.rank.clone()).map(|prefix| RankEnd::new(prefix, kept.kept())),
        keys: planned.keys.clone(),
        run: SerialRun::new("statement sort", &statement),
        memory: None,
        spill: None,
        tracker,
        statement: statement.clone(),
        boundary: boundary.clone(),
    };
    let executor = RouteStats::default()
        .boundary(state, &statement, plan.id(), &boundary)
        .wrap(Box::new(exec));
    state.decisions.delegated(plan, &[]);
    if let Some(cause) = chain_cut {
        state.decisions.segment_cut(plan, cause);
    }
    Ok(state.meter(plan, executor, statement))
}

struct SqlSortExec {
    meta: ExecutorMeta,
    id: i32,
    child: Box<dyn Executor>,
    operator: Operator,
    kept: Rows,
    output: LimitColumns,
    end: Option<RankEnd>,
    keys: KeyColumns,
    /// The child's rows, as the run keeps them.
    rows: Arc<ChunkColumns>,
    /// Its pages are dropped before `spill` ends.
    run: SerialRun,
    /// This opening's.
    memory: Option<HostMemory>,
    spill: Option<SortSpill>,
    tracker: Arc<Tracker>,
    statement: crate::StatementMemory,
    boundary: Arc<Boundary>,
}

/// Where a TopN over a prefix index stops reading, as the native
/// `fetch_rank_topn`: its input comes in the order of a prefix of its key, so
/// no row after the group of equal prefixes its last row falls in is among its
/// rows.
pub(super) struct RankEnd {
    prefix: RankPrefix,
    /// The rows it needs.
    rows: usize,
    read: usize,
    /// The prefix of the row that made them enough.
    last: Option<Vec<Datum>>,
    ended: bool,
}

impl RankEnd {
    fn new(prefix: RankPrefix, rows: usize) -> Self {
        Self {
            prefix,
            rows,
            read: 0,
            last: None,
            ended: false,
        }
    }

    fn restart(&mut self) {
        (self.read, self.last, self.ended) = (0, None, false);
    }

    /// Drops the rows of `chunk`, the next of its input, that it does not
    /// need. Natively the read ends there.
    fn cut(&mut self, chunk: &mut Chunk) -> Result<(), ExecError> {
        let rows = chunk.num_rows();
        for at in 0..rows {
            if let Some(last) = &self.last {
                if !self
                    .prefix
                    .equal(&self.prefix.key(chunk.get_row(at)), last)?
                {
                    self.ended = true;
                    chunk.truncate_to(at);
                    return Ok(());
                }
            }
            self.read += 1;
            if self.read == self.rows {
                self.last = Some(self.prefix.key(chunk.get_row(at)));
            }
        }
        Ok(())
    }
}

/// The spill of one opening. While it reads, the native action asks, and each
/// task writes the rows it holds after the page it is reading. After that
/// [`RestAction`] asks, and each output task writes the rows that it has not
/// handed up.
pub(super) struct SortSpill {
    service: Arc<NativeSpill>,
    asks: Arc<Asks>,
    /// Its first input task in [`Requests::seen`], and its first output task
    /// in [`Requests::rest`].
    first: [usize; 2],
    kind: StageKind,
}

/// The actions of one Sort or TopN, or of both Sorts of a join.
struct Asks {
    /// Until all tasks have read their input, the native one.
    reading: ArcAction,
    /// And from then on.
    rest: ArcAction,
    requests: Arc<Requests>,
    statement: crate::StatementMemory,
}

impl Asks {
    /// `task` read all of its input. After the last one the native action has
    /// nothing left to ask for.
    fn end(&self, task: usize) {
        self.requests.end(task);
        if self.requests.reading.fetch_sub(1, Ordering::SeqCst) == 1 {
            // Not the other way round: the statement would stop in between.
            self.statement
                .session_tracker()
                .fallback_old_and_set_new_action(self.rest.clone());
            self.reading.set_finished();
        }
    }
}

impl Drop for Asks {
    fn drop(&mut self) {
        let tracker = self.statement.session_tracker();
        tracker.unbind_action_from_hard_limit(&self.reading);
        tracker.unbind_action_from_hard_limit(&self.rest);
    }
}

/// Go and the native Sorts write rows until the last one is handed up. This
/// asks the output tasks to, after the actions of all that still read: a Sort
/// can write at once while it reads, and an output task only once its next
/// page is taken, which may be never.
///
/// So the statement goes on only where that brings it back to its quota
/// ([`Requests::ask_for_rest`]). Else the next action has its turn.
struct RestAction {
    base: BaseOomAction,
    requests: Arc<Requests>,
}

impl ActionOnExceed for RestAction {
    fn action(&self, tracker: &Arc<Tracker>) {
        if tracker.check_exceed() && !self.requests.ask_for_rest(tracker.bytes_consumed()) {
            self.base.trigger_fall_back_action(tracker);
        }
    }

    fn set_fallback(&self, action: Option<ArcAction>) {
        self.base.set_fallback(action);
    }

    fn get_fallback(&self) -> Option<ArcAction> {
        self.base.get_fallback()
    }

    fn get_priority(&self) -> i64 {
        // Below those that spill.
        DEF_LOG_PRIORITY
    }

    fn set_finished(&self) {
        self.base.set_finished();
    }

    fn is_finished(&self) -> bool {
        self.base.is_finished()
    }
}

/// [`SortSpill`] as a stage's operators take it.
pub(super) struct StageSpill {
    pub(super) binding: OrderingSpill,
    /// The pipe below it.
    pub(super) held_rows: SharedPipeOp<TiForthTypes>,
}

/// The requests of the native action, for each task.
struct Requests {
    /// The native action's flag.
    raised: Arc<AtomicBool>,
    /// How often a task found it raised, and how often each had then.
    rounds: AtomicU64,
    seen: Box<[AtomicU64]>,
    /// What the rows held are charged to, and the least worth a run.
    held: Arc<Tracker>,
    limit: i64,
    /// Of a stage, the part of `held` that is each task's: its pages stay
    /// charged to the members that made them.
    pages: Option<HeldPages>,
    /// How many tasks still read their input.
    reading: AtomicUsize,
    /// What each output task kept in memory before its last page. The most
    /// there is until its first one.
    rest: Box<[AtomicI64]>,
    /// Whether the output tasks write that. They do from the first time on.
    rest_asked: AtomicBool,
    /// What the statement held when it asked for that, since the last write.
    /// Zero when it did not ask.
    over: AtomicI64,
}

/// What each task of a stage has read since it last wrote its rows.
struct HeldPages {
    tasks: Box<[Mutex<ReadRows>]>,
    /// The most rows that a task keeps (`Rows::kept`).
    kept: usize,
}

#[derive(Default)]
struct ReadRows {
    rows: usize,
    bytes: i64,
    /// What `Requests::held` has of them.
    held: i64,
    /// And of the rows that it writes.
    writing: i64,
}

impl HeldPages {
    /// Counts `rows` rows of `bytes` bytes more for `task`. Returns how much
    /// more it holds then: of a TopN, that many of its rows on average.
    fn read(&self, task: usize, rows: usize, bytes: i64) -> i64 {
        let mut read = self.tasks[task].lock().unwrap();
        read.rows += rows;
        read.bytes = read.bytes.saturating_add(bytes);
        let held = if read.rows <= self.kept {
            read.bytes
        } else {
            (read.bytes as f64 / read.rows as f64 * self.kept as f64) as i64
        };
        held - std::mem::replace(&mut read.held, held)
    }

    /// `task` writes its rows. It holds them until that ends.
    fn write(&self, task: usize) {
        let mut read = self.tasks[task].lock().unwrap();
        let writing = read.writing + read.held;
        *read = ReadRows {
            writing,
            ..Default::default()
        };
    }

    /// What `task` holds and does not write yet.
    fn held(&self, task: usize) -> i64 {
        self.tasks[task].lock().unwrap().held
    }

    /// The write of `task` ended. Returns what it held of those rows.
    fn written(&self, task: usize) -> i64 {
        std::mem::take(&mut self.tasks[task].lock().unwrap().writing)
    }
}

impl Requests {
    /// Whether `task` writes the rows it holds now.
    fn requested(&self, task: usize) -> bool {
        if self.raised.swap(false, Ordering::SeqCst) {
            self.rounds.fetch_add(1, Ordering::SeqCst);
        }
        let round = self.rounds.load(Ordering::SeqCst);
        // The write of a run can raise the flag again: only what is held now
        // makes another one worth it.
        if self.seen[task].swap(round, Ordering::SeqCst) == round
            || self.held.bytes_consumed() <= self.limit
        {
            return false;
        }
        if let Some(pages) = &self.pages {
            // Others can hold the most, also after their input ended. A run of
            // each page would be no use then.
            let share = self.limit / i64::try_from(self.seen.len()).unwrap_or(i64::MAX);
            if pages.held(task) < share {
                return false;
            }
            // The write takes memory of its own while the rows are still
            // there. The action has to find them then, or it stops the
            // statement.
            pages.write(task);
        }
        true
    }

    /// `task` goes on, which it does only once its write ended.
    fn settle(&self, task: usize) {
        if let Some(pages) = &self.pages {
            self.held.consume(-pages.written(task));
        }
    }

    /// `task` read all of its input. The last write can have raised the flag
    /// again, and the action stops no statement while it is.
    fn end(&self, task: usize) {
        self.settle(task);
        if self.held.bytes_consumed() <= self.limit {
            self.raised.store(false, Ordering::SeqCst);
        }
    }

    /// What the output tasks can write. Tasks that share a page each count all
    /// of it.
    fn rest(&self) -> i64 {
        let bytes = self.rest.iter().map(|rest| rest.load(Ordering::SeqCst));
        let all = bytes.fold(0, i64::saturating_add);
        all.min(self.held.bytes_consumed())
    }

    /// Asks the output tasks to write their rows, now that the statement holds
    /// `consumed`. Returns whether it goes on: without these rows it would be
    /// no more than a tenth of its quota above that, which the pages it reads
    /// back can take, and since it asked it took no more than a fifth.
    fn ask_for_rest(&self, consumed: i64) -> bool {
        self.rest_asked.store(true, Ordering::SeqCst);
        let first = (self.over).compare_exchange(0, consumed, Ordering::SeqCst, Ordering::SeqCst);
        let over = first.err().unwrap_or(consumed);
        consumed.saturating_sub(self.rest()) <= self.limit.saturating_mul(11)
            && consumed <= over.saturating_add(self.limit.saturating_mul(2))
    }

    /// Whether the output task `task` writes the `bytes` it keeps before its
    /// next page.
    fn writes_rest(&self, task: usize, bytes: usize) -> bool {
        let bytes = i64::try_from(bytes).unwrap_or(i64::MAX);
        self.rest[task].store(bytes, Ordering::SeqCst);
        // A run is worth its part of a tenth of the quota.
        let tasks = i64::try_from(self.rest.len()).unwrap_or(i64::MAX);
        let writes = self.rest_asked.load(Ordering::SeqCst) && bytes >= (self.limit / tasks).max(1);
        if writes {
            self.over.store(0, Ordering::SeqCst);
        }
        writes
    }
}

/// Counts the pages that go into a stage ([`Requests::pages`]).
struct HeldRows {
    requests: Arc<Requests>,
    /// The pipes of a run can outlive its spill.
    asks: Weak<Asks>,
    /// The stage's first task.
    first: usize,
}

impl PipeOperator<TiForthTypes> for HeldRows {
    fn name(&self) -> &str {
        "sort held rows"
    }

    fn pipe(
        &self,
        _: &TaskContext<TiForthTypes>,
        task: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let input =
            input.ok_or_else(|| ArrowError::ComputeError("a Sort or TopN has no input".into()))?;
        let (requests, task) = (&self.requests, self.first + task);
        requests.settle(task);
        if let (Some(pages), false) = (&requests.pages, input.is_empty()) {
            let page = input.page().columns();
            let bytes = page.map(|column| column.into_array().get_array_memory_size());
            let bytes = i64::try_from(bytes.sum::<usize>()).unwrap_or(i64::MAX);
            let more = pages.read(task, input.len(), bytes);
            requests.held.consume(more);
        }
        Ok(OpOutput::PipeEven(input))
    }

    fn has_drain(&self) -> bool {
        true
    }

    fn drain(
        &self,
        _: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        if let Some(asks) = self.asks.upgrade() {
            asks.end(self.first + task);
        }
        Ok(OpOutput::Finished(None))
    }
}

impl SortSpill {
    /// Of one alone, whose rows are charged to `tracker`.
    fn new(
        statement: &crate::StatementMemory,
        id: i32,
        kind: StageKind,
        tracker: &Arc<Tracker>,
    ) -> Self {
        let asks = Asks::new(statement, kind, tracker, [1, 1], None);
        Self::with(&asks, [0, 0], id, kind)
    }

    /// Of a stage of `tasks` input and output tasks that hands up `rows`.
    fn of_pages(
        statement: &crate::StatementMemory,
        id: i32,
        rows: Rows,
        tasks: (NonZeroUsize, NonZeroUsize),
    ) -> Self {
        let tasks = [tasks.0, tasks.1].map(NonZeroUsize::get);
        let asks = Asks::of_pages(statement, id, rows, tasks);
        Self::with(&asks, [0, 0], id, rows.kind())
    }

    /// Of the two Sorts of a join, each with its plan id, its input tasks and
    /// its output tasks. They read at the same time, so what both hold decides
    /// when they write: neither alone has to reach the tenth of the quota.
    pub(super) fn of_sides(
        statement: &crate::StatementMemory,
        sides: [(i32, (NonZeroUsize, NonZeroUsize)); 2],
    ) -> [Self; 2] {
        let [(left, first), (right, second)] = sides;
        let [first, second] =
            [first, second].map(|tasks| [tasks.0, tasks.1].map(NonZeroUsize::get));
        let tasks = [first[0] + second[0], first[1] + second[1]];
        let asks = Asks::of_pages(statement, left, Rows::All, tasks);
        [([0, 0], left), (first, right)]
            .map(|(first, id)| Self::with(&asks, first, id, StageKind::Sort))
    }

    fn with(asks: &Arc<Asks>, first: [usize; 2], id: i32, kind: StageKind) -> Self {
        Self {
            service: Arc::new(NativeSpill::new(&asks.statement, i64::from(id))),
            asks: asks.clone(),
            first,
            kind,
        }
    }

    fn binding(&self) -> OrderingSpill {
        let [input, output] = self.first;
        let (reads, rest) = (self.asks.requests.clone(), self.asks.requests.clone());
        OrderingSpill {
            service: self.service.clone(),
            seal: SealRun::OnRequest {
                input: Arc::new(move |task| reads.requested(input + task)),
                output: Arc::new(move |held: Held| {
                    rest.writes_rest(output + held.task, held.bytes)
                }),
            },
        }
    }

    /// One alone read all of its input.
    fn input_ended(&self) {
        self.asks.end(self.first[0]);
    }

    pub(super) fn of_stage(&self) -> StageSpill {
        StageSpill {
            binding: self.binding(),
            held_rows: Arc::new(HeldRows {
                requests: self.asks.requests.clone(),
                asks: Arc::downgrade(&self.asks),
                first: self.first[0],
            }),
        }
    }

    /// Ends it once the run of this opening has: its files are gone.
    /// `tracker` is the operator's, `id` its plan id.
    pub(super) fn close(self, id: i32, tracker: &Tracker) {
        self.service.drain();
        let (writes, reads, peak, live) = self.service.stats();
        sql_proof_trace!(
            "TiForth BP native spill {}={id} writes={writes} reads={reads} peak={peak} live={live} memory_peak={} memory_after={}",
            self.kind.label(),
            tracker.max_consumed(),
            tracker.bytes_consumed(),
        );
    }
}

impl Drop for SortSpill {
    fn drop(&mut self) {
        self.service.drain();
    }
}

impl Asks {
    /// Of `tasks` input and output tasks. It counts the pages of the first.
    fn of_pages(
        statement: &crate::StatementMemory,
        id: i32,
        rows: Rows,
        tasks: [usize; 2],
    ) -> Arc<Self> {
        // A count of its own: the statement has the pages already.
        let held = Tracker::new(i64::from(id), -1);
        let pages = HeldPages {
            tasks: (0..tasks[0]).map(|_| Mutex::default()).collect(),
            kept: rows.kept(),
        };
        Self::new(statement, rows.kind(), &held, tasks, Some(pages))
    }

    fn new(
        statement: &crate::StatementMemory,
        kind: StageKind,
        held: &Arc<Tracker>,
        [inputs, outputs]: [usize; 2],
        pages: Option<HeldPages>,
    ) -> Arc<Self> {
        // Go: a tenth of the statement's quota is enough to spill.
        let limit = statement.quota() / 10;
        let (reading, raised): (ArcAction, _) = match kind {
            StageKind::TopN => {
                let (action, raised) = TopNSpillAction::new(held);
                (action, raised)
            }
            _ => {
                let (action, raised) = spill_action_of(held, limit);
                (action, raised)
            }
        };
        statement
            .session_tracker()
            .fallback_old_and_set_new_action(reading.clone());
        let requests = Arc::new(Requests {
            raised,
            rounds: AtomicU64::new(0),
            seen: (0..inputs).map(|_| AtomicU64::new(0)).collect(),
            held: held.clone(),
            limit,
            pages,
            reading: AtomicUsize::new(inputs),
            rest: (0..outputs).map(|_| AtomicI64::new(i64::MAX)).collect(),
            rest_asked: AtomicBool::new(false),
            over: AtomicI64::new(0),
        });
        Arc::new(Self {
            reading,
            rest: Arc::new(RestAction {
                base: BaseOomAction::default(),
                requests: requests.clone(),
            }),
            requests,
            statement: statement.clone(),
        })
    }
}

/// What the statement reports for `error` of the run.
fn run_failure(statement: &crate::StatementMemory, error: ArrowError) -> ExecError {
    match (statement.check(), native_error(&error)) {
        (Ok(()), Some(error)) => error,
        _ => failure(statement, error),
    }
}

fn failure(statement: &crate::StatementMemory, error: impl std::fmt::Display) -> ExecError {
    match statement.check() {
        Err(stop) => ExecError::Mysql(stop.to_mysql_error()),
        Ok(()) => ExecError::internal(format!("TiForth order: {error}")),
    }
}

/// The child's next chunk: its key columns as a page, and its rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn read(
    child: &mut dyn Executor,
    keys: &KeyColumns,
    rows: &Arc<ChunkColumns>,
    memory: &HostMemory,
    statement: &crate::StatementMemory,
    boundary: &Boundary,
    end: Option<&mut RankEnd>,
) -> Result<Option<Batch>, ExecError> {
    if end.as_ref().is_some_and(|end| end.ended) {
        return Ok(None);
    }
    // The run keeps every chunk, as the native executor does.
    let mut chunk = child.new_chunk();
    child.next(&mut chunk)?;
    statement
        .check()
        .map_err(|stop| ExecError::Mysql(stop.to_mysql_error()))?;
    if let Some(end) = end {
        end.cut(&mut chunk)?;
    }
    if chunk.num_rows() == 0 {
        return Ok(None);
    }
    let page = input_page_of(
        &chunk,
        &keys.schema,
        &keys.native,
        &keys.slots,
        memory,
        &keys.schema,
        boundary.inlet(0),
    )
    .map_err(|error| failure(statement, error))?;
    let host = rows
        .page(chunk)
        .map_err(|error: HostError| failure(statement, error))?;
    Batch::all(page)
        .with_host(HostPage::new(vec![host]))
        .map(Some)
        .map_err(|error| failure(statement, error))
}

impl SqlSortExec {
    fn start(&mut self) -> Result<(), ExecError> {
        let statement = &self.statement;
        let memory = tidb_tiforth_statement::bind_page_on(statement, self.tracker.clone())
            .map_err(|error| failure(statement, error))?;
        self.spill = statement
            .tmp_storage_on_oom()
            .then(|| SortSpill::new(statement, self.id, self.kept.kind(), &self.tracker));
        if let Some(end) = &mut self.end {
            end.restart();
        }
        let stop = statement.clone();
        let sink = self
            .operator
            .sink(
                memory.clone(),
                self.spill.as_ref().map(SortSpill::binding),
                move || {
                    stop.check()
                        .map_err(|stop| ArrowError::ComputeError(stop.to_mysql_error().to_string()))
                },
            )
            .map_err(|error| failure(statement, error))?;
        let input = Breaker {
            pipes: Vec::new(),
            sink,
        };
        self.run.open(vec![input], Vec::new(), memory.clone());
        self.memory = Some(memory);
        Ok(())
    }

    /// Drops what this opening holds.
    fn release(&mut self) {
        self.run.close();
        self.memory = None;
        if let Some(spill) = self.spill.take() {
            spill.close(self.id, &self.tracker);
        }
    }
}

impl Executor for SqlSortExec {
    fn agg_tree_input_empty(&self) -> bool {
        self.child.agg_tree_input_empty()
    }

    fn open(&mut self) -> Result<(), ExecError> {
        self.release();
        self.child.open()?;
        self.start()?;
        self.kept.kind().trace_opened(self.id);
        Ok(())
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        req.reset();
        let memory = self
            .memory
            .as_ref()
            .ok_or_else(|| ExecError::internal("a TiForth Sort or TopN is not open"))?;
        let rows = req.required_rows().min(self.meta.max_chunk_size()).max(1);
        while req.num_rows() < rows {
            let taken = self.run.take_page(
                rows - req.num_rows(),
                || {
                    let page = read(
                        self.child.as_mut(),
                        &self.keys,
                        &self.rows,
                        memory,
                        &self.statement,
                        &self.boundary,
                        self.end.as_mut(),
                    )?;
                    if let (None, Some(spill)) = (&page, &self.spill) {
                        spill.input_ended();
                    }
                    Ok(page)
                },
                |error| run_failure(&self.statement, error),
            )?;
            let Some((page, range)) = taken else {
                break;
            };
            let [sorted] = page.host.sources() else {
                return Err(ExecError::internal("a sorted page without its rows"));
            };
            let sorted = sorted.slice(range.start, range.len());
            self.boundary.convert_out(req, |req| {
                append_rows(&sorted, self.output.as_deref(), req);
                Ok::<_, ExecError>(())
            })?;
        }
        Ok(())
    }

    fn close(&mut self) -> Result<(), ExecError> {
        self.release();
        self.child.close()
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
