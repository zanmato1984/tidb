//! The members of a segment around its aggregates, each a HashAgg or a
//! StreamAgg (#refine:#189 C1b), and around its HashJoin (#refine:#202):
//! those below the lowest aggregate, those between two, those above the top
//! one, those on each side of the join and, without an aggregate, those
//! above it are each a fragment that runs in the segment's own run. A
//! fragment below an aggregate, or on a side of the join, runs as its input
//! pipes, on the tasks that consume its input: over the segment's native
//! input, over the rows of the join, whose probe tasks hand them on, or over
//! the result of the aggregate below, whose tasks emit it. The fragment
//! above the top aggregate, or above the join, runs as its result pipes, on
//! the tasks that emit its result, and the host receives its rows.

use super::*;
use crate::driver::physical_builder::tiforth_route_stats::{RouteStats, SegmentStats};
use crate::driver::physical_builder::tiforth_sql_count::StageDecimals;
use arrow_schema::FieldRef;
use host_run::HostError;
use std::collections::BTreeSet;
use tiforth_operator::batch_rows::{kept_host_rows, materialized};
use tiforth_operator::limit::Limit;
use tiforth_sql_push::{lane_writer::few_rows, KeptInput};
use tiforth_types::{BatchPage, HostRows, PageColumn};

/// The members below the lowest aggregate or on a side of the join, lowered
/// for one execution over their built native input, or over the segment's
/// join.
pub(in crate::driver::physical_builder) struct InputMembers {
    fragment: Box<SqlFragment>,
    over_join: bool,
    /// Its native input opens with the run's first read of it.
    opens_later: bool,
}

/// Whether `members` are Selections only that run on any task, a page at a time:
/// they hand on the host's rows of the pages they read.
pub(super) fn only_selects(members: &[FragmentMember<'_>]) -> bool {
    members.iter().all(|(_, binding)| {
        binding.planned().is_some_and(|planned| {
            matches!(planned.operator, PlannedOperator::Selection(_)) && !planned.on_one_task()
        })
    })
}

/// What the reader below the Selections on a side of a join keeps in its chunks.
pub(super) struct KeptBelow {
    /// Its pages have the columns that the Selections or the join read.
    input: KeptInput,
    /// Of the native input's columns, those that the join reads.
    join: Arc<[usize]>,
    /// Of this opening: the pipe below the Selections, and what is above them.
    open: Option<(Arc<Widened>, KeptSide)>,
}

impl KeptBelow {
    pub(super) fn input(&self) -> &KeptInput {
        &self.input
    }

    /// Lays its pages out for Selections over pages of `schema`, whose rows come in
    /// chunks of `max_chunk_size`. Copies of few of them are of `memory`.
    fn lay_out(
        &mut self,
        schema: &SchemaRef,
        max_chunk_size: usize,
        memory: &HostMemory,
    ) -> Result<(), ArrowError> {
        let read = &self.input.slots;
        self.input.schema = Arc::new(schema.project(read)?);
        let stand_in = |(at, field): (usize, &FieldRef)| {
            if read.binary_search(&at).is_ok() {
                return Ok(None);
            }
            let null = arrow_array::new_null_array(field.data_type(), 1);
            if field.is_nullable() {
                return Ok(Some(null));
            }
            let value = null.to_data().into_builder().nulls(None).build()?;
            Ok(Some(arrow_array::make_array(value)))
        };
        let stand_ins: Result<_, ArrowError> =
            schema.fields().iter().enumerate().map(stand_in).collect();
        let widened = Widened {
            stand_ins: stand_ins?,
            schema: schema.clone(),
        };
        let side = KeptSide::new(self.join.clone(), max_chunk_size, memory.clone());
        self.open = Some((Arc::new(widened), side));
        Ok(())
    }
}

/// Gives the pages below the Selections on a side of a join the columns that the
/// reader keeps. The Selections are bound over all columns of the input but read
/// none of these, so that each is a constant that nobody looks at.
struct Widened {
    /// For each column that the reader's pages do not have, one value.
    stand_ins: Vec<Option<ArrayRef>>,
    schema: SchemaRef,
}

impl PipeOperator<TiForthTypes> for Widened {
    fn name(&self) -> &str {
        "kept columns"
    }

    fn pipe(
        &self,
        _: &TaskContext<TiForthTypes>,
        _: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let input = input.ok_or_else(|| ArrowError::host("a kept column pipe has no input"))?;
        let mut read = input.page().columns().map(PageColumn::cloned);
        let columns = self.stand_ins.iter().map(|value| match value {
            Some(value) => PageColumn::Constant(value.clone()),
            None => read.next().expect("a column of the reader's pages"),
        });
        let (columns, rows) = (columns.collect(), input.page().num_rows());
        let page = BatchPage::try_new(self.schema.clone(), columns, rows)?;
        let output = input
            .with_page(page)
            .map_err(|error| ArrowError::SchemaError(format!("kept columns: {error:?}")))?;
        Ok(OpOutput::PipeEven(output))
    }
}

/// A side whose reader keeps columns below the members.
#[derive(Clone)]
pub(super) struct KeptSide {
    /// Of the members' pages, the columns that the join reads.
    reads: Arc<[usize]>,
    max_chunk_size: usize,
    memory: HostMemory,
}

impl KeptSide {
    pub(super) fn new(reads: Arc<[usize]>, max_chunk_size: usize, memory: HostMemory) -> Self {
        Self {
            reads,
            max_chunk_size,
            memory,
        }
    }

    /// `input`, a page of the members, as the join reads it. Where the members left
    /// few rows of a chunk ([`few_rows`]) they are copied out of it, and the chunk
    /// goes back.
    pub(super) fn page(&self, input: Batch) -> Result<Batch, ArrowError> {
        let failed = |error| ArrowError::SchemaError(format!("join side: {error:?}"));
        let page = input.page().project(&self.reads)?;
        let input = input.with_page(page).map_err(failed)?;
        let few = few_rows(input.len(), self.max_chunk_size);
        // A Selection may have gathered its page, but not the rows of the chunk.
        let whole = input.is_dense() && input.host().sources().iter().all(HostRows::is_whole);
        // An error that its rows end with stays with them.
        if whole || !few || input.unsettled_error().is_some() {
            return Ok(input);
        }
        let few = materialized(input, &self.memory)?;
        let host = kept_host_rows(&few, &self.memory)?;
        few.with_host(host).map_err(failed)
    }
}

/// How an aggregate reads the one below it, lowered for one execution.
pub(in crate::driver::physical_builder) struct MiddleMembers {
    between: Between,
    below: AggregateResult,
    /// The tasks that emit the result of the one below.
    tasks: usize,
    /// The chunks of its child's rows the native aggregate above takes.
    held: (usize, ChunkCap),
}

/// What stands between two aggregates.
enum Between {
    Members(Box<SqlFragment>),
    /// Nothing: the upper one reads the pages of the lower one, of `schema`.
    Nothing {
        reader: Arc<Mutex<FragmentRead>>,
        schema: SchemaRef,
        statement: crate::StatementMemory,
    },
}

/// The members above the top aggregate or a join, lowered for one execution.
pub(in crate::driver::physical_builder) struct ResultMembers {
    fragment: Box<SqlFragment>,
    below: Below,
}

/// The operator whose result pipes the members are.
enum Below {
    Aggregate(AggregateResult),
    Join(JoinMember),
}

/// The join of a segment whose root is above it: its native executor's
/// chunks, basic stats and RU v2 recording.
pub(in crate::driver::physical_builder) struct JoinMember {
    meta: ExecutorMeta,
    /// Its probe tasks, which run the members over it.
    tasks: NonZeroUsize,
    stats: Option<Arc<SegmentStats>>,
    meter: Option<ruv2::Ruv2NextCache>,
}

/// An aggregate of the segment as what is above it reads it.
pub(in crate::driver::physical_builder) struct AggregateResult {
    /// The meta of its native executor.
    meta: ExecutorMeta,
    /// How its DECIMAL results leave it.
    decimals: StageDecimals,
    /// Its basic stats and its native executor's RU v2 recording: the
    /// segment's root is above it.
    stats: Option<Arc<SegmentStats>>,
    meter: Option<ruv2::Ruv2NextCache>,
}

/// The fragment of `members`, the top one first, over `child`, on `tasks`
/// tasks, at `place` in their segment: with `route`, which reports
/// the members' runtime stats, and their conversions in `boundary`.
#[allow(clippy::too_many_arguments)]
fn lower_members(
    members: &[FragmentMember<'_>],
    child: Box<dyn Executor>,
    tasks: NonZeroUsize,
    place: Place,
    ctx: &crate::StmtContext,
    state: &BuildState,
    boundary: &Arc<Boundary>,
    mut route: RouteStats,
) -> Result<(Box<SqlFragment>, RouteStats), DriverError> {
    let max_chunk_size = ctx.executor_chunk_sizes().1;
    let native_workers =
        |plan: &PhysicalPlan| native_projection_workers(plan, max_chunk_size, ctx, state);
    let (mut binding, meta) =
        fragment_binding(members, child.as_ref(), ctx, native_workers, place)?;
    let statement = ctx.statement_memory();
    let parameters = fragment_parameters(members, &statement)?;
    for stats in binding.cover(|id| state.segment_stats(id)) {
        route = route.segment(Some(stats));
    }
    for stage in binding.stages.iter().filter(|stage| stage.is_projection()) {
        route = route.projection_concurrency(state, stage.id, stage.native_workers);
    }
    let plans: Vec<&PhysicalPlan> = members.iter().map(|(plan, _)| *plan).collect();
    let (Some(top), Some(lowest)) = (plans.first(), plans.last()) else {
        return Err(ExecError::internal("an empty TiForth fragment").into());
    };
    let (top, input) = (
        top.id(),
        super::super::tiforth_segments::input_of(lowest)?.id(),
    );
    let fragment = binding.fragment_at(
        child,
        meta,
        statement,
        input,
        top,
        tasks.get(),
        parameters,
        boundary,
        &plans,
    )?;
    Ok((Box::new(fragment), route))
}

/// The members of `fragment` in a trace, from the lowest up: each one's kind
/// and plan id.
fn member_ids(fragment: &SqlFragment) -> &str {
    fragment
        .ids
        .split_once(' ')
        .map_or("", |(_, members)| members)
}

/// The pipes of an opening's members, from the lowest up: made, or some of them
/// not before their run has its tasks ([`SqlFragment::pipes_later`]).
#[derive(Default)]
pub(in crate::driver::physical_builder) struct MemberPipes {
    made: Vec<SharedPipeOp<TiForthTypes>>,
    /// Those above them.
    later: Option<PipePlan>,
    /// Of those made, the ones that count the rows of all tasks.
    counting: Vec<CountingPipe>,
}

impl SqlFragment {
    /// `pipes`, those of an opening of its own, on `tasks` tasks.
    fn made(
        &self,
        pipes: MemberPipes,
        tasks: RunTasks,
    ) -> Result<Vec<SharedPipeOp<TiForthTypes>>, ExecError> {
        let mut made = pipes.made;
        if let Some(later) = &pipes.later {
            let tasks = match tasks {
                RunTasks::One => 1,
                RunTasks::Planned => self.tasks,
            };
            made.extend(self.pipes(later, tasks)?);
        }
        Ok(made)
    }
}

/// This opening of `fragment`, whose child is open: its pipes, and its
/// chunks of the child's rows with `above`'s ([`SqlFragment::take_input`]).
fn open_members(
    fragment: &mut SqlFragment,
    open_child: impl FnOnce(&mut dyn Executor) -> Result<(), ExecError>,
    above: impl FnOnce(ChildChunks) -> ChildChunks,
) -> Result<(OpenMembers, Opening), ExecError> {
    fragment.output_check = OutputCheck::default();
    let values = fragment.opening_values()?;
    let mut opening = fragment.configure(values)?;
    let fragment = &*fragment;
    let pipes = match fragment.pipes_later {
        true => MemberPipes {
            later: Some(opening.plan.clone()),
            ..Default::default()
        },
        false => {
            let (made, counting) = fragment.pipes_counting(&opening.plan, fragment.tasks)?;
            MemberPipes {
                made,
                later: None,
                counting,
            }
        }
    };
    let limits = opening.limits.clone();
    let mut child = lock_read(&fragment.reader);
    open_child(child.reader.as_mut())?;
    if let Err(error) = fragment.take_input(&mut child, &mut opening, above) {
        child.input = None;
        return Err(error);
    }
    drop(child);
    let open = OpenMembers {
        reader: fragment.reader.clone(),
        statement: fragment.statement.clone(),
        sql_error: fragment.sql_error.clone(),
        pipes,
        limits,
        accounts: fragment.template()?.charges.accounts.clone(),
        bounding: std::mem::take(&mut opening.bounding),
        asked: opening.plan.asked.take(),
        meters: std::mem::take(&mut opening.plan.meters),
        floors: std::mem::take(&mut opening.floors),
        first_next_floors: std::mem::take(&mut opening.first_next_floors),
    };
    Ok((open, opening))
}

/// `chunks` with those a native aggregate takes of its child's rows from the
/// pool, `held` of them; `child` is the meta of that child.
fn holding(mut chunks: ChildChunks, child: &ExecutorMeta, held: (usize, ChunkCap)) -> ChildChunks {
    let rows = match held.1 {
        ChunkCap::Child => child.init_cap(),
        ChunkCap::Rows(rows) => rows,
    };
    for _ in 0..held.0 {
        chunks = chunks.holding_typed(child, child.ret_field_types().to_vec(), rows);
    }
    chunks
}

impl AggregateResult {
    /// Of the aggregate `agg`, whose native executor's meta is `meta`, in the
    /// segment `root` roots. The route's executor counts the root's.
    pub(in crate::driver::physical_builder) fn new(
        agg: &PhysicalPlan,
        root: &PhysicalPlan,
        meta: ExecutorMeta,
        decimals: StageDecimals,
        ctx: &crate::StmtContext,
        state: &BuildState,
    ) -> Self {
        let native = match agg {
            PhysicalPlan::Sort(_) => "*sortexec.SortExec",
            PhysicalPlan::TopN(_) => "*sortexec.TopNExec",
            PhysicalPlan::Window(_) => "*windows.WindowExec",
            PhysicalPlan::StreamAgg(_) => "*aggregate.StreamAggExec",
            _ => "*aggregate.HashAggExec",
        };
        Self {
            meta,
            decimals,
            stats: (agg.id() != root.id())
                .then(|| state.segment_stats(agg.id()))
                .flatten(),
            meter: ruv2::Ruv2NextCache::new(native, ctx.ruv2_metrics()),
        }
    }

    /// The meta of its native executor.
    pub(in crate::driver::physical_builder) fn into_meta(self) -> ExecutorMeta {
        self.meta
    }

    /// Puts the aggregate's own pipe, whose pages are of `schema`, and its
    /// meter below `members`, those above it, which run on `tasks` tasks.
    #[allow(clippy::too_many_arguments)]
    fn open(
        &self,
        members: &mut OpenMembers,
        tasks: usize,
        charge: Option<Arc<NextCharge>>,
        loops: MemberLoops,
        asked: Option<usize>,
        schema: SchemaRef,
        memory: HostMemory,
    ) -> Arc<MemberMeter> {
        let meter = Arc::new(MemberMeter {
            cache: self.meter.clone(),
            above: members.meters.first().cloned(),
            inputs: (0..tasks).map(|_| Default::default()).collect(),
            parent: Mutex::new(InputMeter::uncounted()),
            charge,
            stats: self.stats.clone(),
            loops,
            asked: asked.map(AtomicUsize::new),
            width: None,
            ended: AtomicBool::new(false),
        });
        members.meters.insert(0, meter.clone());
        let pages = Arc::new(ResultPages {
            schema,
            decimals: self.decimals.clone(),
            memory,
            meter: meter.clone(),
        });
        members.pipes.made.insert(0, pages);
        meter
    }
}

impl InputMembers {
    pub(in crate::driver::physical_builder) fn reopens(&mut self, reserve: &Arc<ReopenReserve>) {
        self.fragment.reopens(reserve);
    }

    /// Their run chooses its tasks once it has read its first pages, and has
    /// their pipes made then ([`Self::pipes`]).
    pub(in crate::driver::physical_builder) fn pipes_later(&mut self) {
        self.fragment.pipes_later = true;
    }

    /// `pipes`, those of their last opening, on `tasks` tasks.
    pub(in crate::driver::physical_builder) fn pipes(
        &self,
        pipes: MemberPipes,
        tasks: RunTasks,
    ) -> Result<Vec<SharedPipeOp<TiForthTypes>>, ExecError> {
        self.fragment.made(pipes, tasks)
    }

    /// Of each column they hand up, whether a member computed it.
    pub(super) fn computed_outputs(&self) -> &[bool] {
        &self.fragment.binding.computed_outputs
    }

    pub(in crate::driver::physical_builder) fn agg_tree_input_empty(&self) -> bool {
        self.fragment.agg_tree_input_empty()
    }

    /// `members`, the top one first, over `child`, on the `tasks` tasks of
    /// the aggregate's or the join's that read them (`lower_members`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::driver::physical_builder) fn lower(
        members: &[FragmentMember<'_>],
        child: Box<dyn Executor>,
        tasks: NonZeroUsize,
        ctx: &crate::StmtContext,
        state: &BuildState,
        boundary: &Arc<Boundary>,
        route: RouteStats,
    ) -> Result<(Self, RouteStats), DriverError> {
        let place = Place::BelowAggregate;
        let (fragment, route) =
            lower_members(members, child, tasks, place, ctx, state, boundary, route)?;
        Ok((
            Self {
                fragment,
                over_join: false,
                opens_later: false,
            },
            route,
        ))
    }

    /// `members`, the top one first, over the rows of `join`, on its probe
    /// tasks.
    pub(in crate::driver::physical_builder) fn over_join(
        members: &[FragmentMember<'_>],
        join: &JoinMember,
        ctx: &crate::StmtContext,
        state: &BuildState,
        boundary: &Arc<Boundary>,
        route: RouteStats,
    ) -> Result<(Self, RouteStats), DriverError> {
        let child = join.reader();
        let (members, route) =
            Self::lower(members, child, join.tasks, ctx, state, boundary, route)?;
        let over_join = true;
        Ok((
            Self {
                over_join,
                ..members
            },
            route,
        ))
    }

    /// They read their route's input edge `edge` (`Boundary::inlet`).
    pub(in crate::driver::physical_builder) fn on_edge(self, edge: u32) -> Self {
        lock_read(&self.fragment.reader).edge = edge;
        self
    }

    /// The run's first read opens their native input, not [`Self::open`].
    pub(in crate::driver::physical_builder) fn opened_by_first_read(self) -> Self {
        Self {
            opens_later: true,
            ..self
        }
    }

    /// The types of their native input's columns.
    pub(super) fn input_types(&self) -> Vec<FieldType> {
        let read = lock_read(&self.fragment.reader);
        read.reader.ret_field_types().to_vec()
    }

    /// Their reader keeps the columns that neither they, who are Selections
    /// ([`only_selects`]), nor the join read. `kept` keeps those the join does not.
    pub(super) fn keep(&mut self, mut kept: KeptInput) {
        let join: Arc<[usize]> = kept.slots.as_slice().into();
        let mut read: BTreeSet<usize> = join.iter().copied().collect();
        for stage in &self.fragment.binding.stages {
            if let StageOperator::Selection(bound) = &stage.operator {
                for condition in &bound.predicate {
                    condition.visit_columns(&mut |at| {
                        read.insert(at);
                    });
                }
            }
        }
        let mut reader = lock_read(&self.fragment.reader);
        let types = reader.reader.ret_field_types();
        kept.native = read.iter().map(|&at| types[at].clone()).collect();
        kept.slots = read.into_iter().collect();
        reader.kept = Some(KeptBelow {
            input: kept,
            join,
            open: None,
        });
    }

    /// If columns are kept, once they are open: the pipe below them that gives
    /// their pages those columns, and how the join reads their pages.
    pub(super) fn kept(&self) -> Option<(SharedPipeOp<TiForthTypes>, KeptSide)> {
        let reader = lock_read(&self.fragment.reader);
        let (widened, side) = reader.kept.as_ref()?.open.clone()?;
        Some((widened, side))
    }

    pub(in crate::driver::physical_builder) fn ids(&self) -> &str {
        member_ids(&self.fragment)
    }

    /// The rows of a chunk their native executors hand up, where a Selection
    /// among them decides how many: it fills the chunk, or hands up one row
    /// at a time.
    pub(in crate::driver::physical_builder) fn selected_chunk(&self) -> Option<usize> {
        let binding = &self.fragment.binding;
        let selects = binding.stages.iter().any(FragmentStage::is_selection);
        selects.then(|| match binding.filling_selection() {
            Some(_) => self.fragment.meta.max_chunk_size(),
            None => 1,
        })
    }

    /// The rows the top one's first chunk holds.
    pub(in crate::driver::physical_builder) fn init_cap(&self) -> usize {
        self.fragment.meta.init_cap()
    }

    /// Opens the native input and the members over it. Beside the members'
    /// own chunks, `held` are held: those the native operator they feed
    /// takes of its child's rows from the pool at its Open, how many and
    /// their capacity.
    pub(in crate::driver::physical_builder) fn open(
        &mut self,
        held: (usize, ChunkCap),
    ) -> Result<OpenInput, ExecError> {
        let top = self.fragment.meta.clone();
        let opens = !self.over_join && !self.opens_later;
        lock_read(&self.fragment.reader).unopened = self.opens_later;
        let (members, opening) = open_members(
            &mut self.fragment,
            |child| if opens { child.open() } else { Ok(()) },
            |chunks| holding(chunks, &top, held),
        )?;
        if let Some(kept) = &mut lock_read(&self.fragment.reader).kept {
            let rows = self.fragment.meta.max_chunk_size();
            let laid_out = kept.lay_out(&opening.schema, rows, &opening.memory);
            laid_out.map_err(|error| diagnostic(&self.fragment.statement, error))?;
        }
        Ok(OpenInput {
            members,
            pages: opening.schema,
            chunk: self.fragment.template()?.top_chunk_bytes(),
            chunk_charge: None,
        })
    }

    /// Closes the native input, if it was opened. Its run has been joined and
    /// released.
    pub(in crate::driver::physical_builder) fn close(&mut self) -> Result<(), ExecError> {
        let mut read = lock_read(&self.fragment.reader);
        if std::mem::take(&mut read.unopened) {
            return Ok(());
        }
        if let Some(kept) = &read.kept {
            kept.input.columns.end_lending();
        }
        read.reader.close()
    }
}

impl MiddleMembers {
    pub(in crate::driver::physical_builder) fn reopens(&mut self, reserve: &Arc<ReopenReserve>) {
        if let Between::Members(fragment) = &mut self.between {
            fragment.reopens(reserve);
        }
    }

    /// As [`InputMembers::pipes_later`].
    pub(in crate::driver::physical_builder) fn pipes_later(&mut self) {
        if let Between::Members(fragment) = &mut self.between {
            fragment.pipes_later = true;
        }
    }

    /// As [`InputMembers::pipes`].
    pub(in crate::driver::physical_builder) fn pipes(
        &self,
        pipes: MemberPipes,
        tasks: RunTasks,
    ) -> Result<Vec<SharedPipeOp<TiForthTypes>>, ExecError> {
        match &self.between {
            Between::Members(fragment) => fragment.made(pipes, tasks),
            Between::Nothing { .. } => Ok(pipes.made),
        }
    }

    /// `members`, the top one first, between the aggregate whose result is
    /// `below`, on the `tasks` tasks that emit it, and the one above, which
    /// reads pages of `schema` and whose native executor takes `held` chunks
    /// of its child's rows, how many and their capacity.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::driver::physical_builder) fn lower(
        members: &[FragmentMember<'_>],
        below: AggregateResult,
        tasks: NonZeroUsize,
        schema: &SchemaRef,
        held: (usize, ChunkCap),
        ctx: &crate::StmtContext,
        state: &BuildState,
        boundary: &Arc<Boundary>,
        mut route: RouteStats,
    ) -> Result<(Self, RouteStats), DriverError> {
        let child = Box::new(inner::PlannedReader(below.meta.clone()));
        let between = if members.is_empty() {
            let statement = ctx.statement_memory();
            Between::Nothing {
                reader: Arc::new(Mutex::new(FragmentRead {
                    kept: None,
                    host: Default::default(),
                    reader: child,
                    statement: statement.clone(),
                    label: "Aggregate",
                    ids: "".into(),
                    edge: 0,
                    unopened: false,
                    input: None,
                    _held: Vec::new(),
                })),
                schema: schema.clone(),
                statement,
            }
        } else {
            let place = Place::BetweenAggregates;
            let (fragment, with_members) =
                lower_members(members, child, tasks, place, ctx, state, boundary, route)?;
            route = with_members;
            Between::Members(fragment)
        };
        let route = route.segment(below.stats.clone());
        let members = Self {
            between,
            below,
            tasks: tasks.get(),
            held,
        };
        Ok((members, route))
    }

    pub(in crate::driver::physical_builder) fn ids(&self) -> &str {
        match &self.between {
            Between::Members(fragment) => member_ids(fragment),
            Between::Nothing { .. } => "",
        }
    }

    /// Opens the members between the opened aggregates. `memory` is the one
    /// above's, which natively holds the rows it reads.
    pub(in crate::driver::physical_builder) fn open(
        &mut self,
        memory: &HostMemory,
    ) -> Result<OpenMiddle, ExecError> {
        let held = self.held;
        let (mut members, chunk, schema, memory, asked) = match &mut self.between {
            Between::Members(fragment) => {
                let top = fragment.meta.clone();
                let (members, opening) =
                    open_members(fragment, |_| Ok(()), |chunks| holding(chunks, &top, held))?;
                let template = fragment.template()?;
                let (asked, chunk) = (template.demands[0], template.top_chunk_bytes());
                (members, chunk, opening.schema, opening.memory, asked)
            }
            Between::Nothing {
                reader,
                schema,
                statement,
            } => {
                let top = self.below.meta.clone();
                let mut child = lock_read(reader);
                let mut chunks = holding(ChildChunks::at_open(ChildChunk::First), &top, held);
                child._held = chunks.take_held(child.child());
                drop(child);
                let members = OpenMembers {
                    reader: reader.clone(),
                    statement: statement.clone(),
                    sql_error: Default::default(),
                    pipes: MemberPipes::default(),
                    limits: Vec::new(),
                    accounts: Vec::new(),
                    bounding: Vec::new(),
                    asked: None,
                    meters: Vec::new(),
                    floors: Vec::new(),
                    first_next_floors: Vec::new(),
                };
                let chunk = top.new_first_chunk().memory_usage();
                (members, chunk, schema.clone(), memory.clone(), None)
            }
        };
        // Natively each fills the chunks the one above reads.
        let loops = MemberLoops::filled(&self.below.meta);
        let pages = schema.clone();
        let aggregate =
            self.below
                .open(&mut members, self.tasks, None, loops, asked, schema, memory);
        Ok(OpenMiddle {
            input: OpenInput {
                members,
                pages,
                chunk,
                chunk_charge: None,
            },
            aggregate,
        })
    }
}

impl ResultMembers {
    pub(in crate::driver::physical_builder) fn reopens(&mut self, reserve: &Arc<ReopenReserve>) {
        self.fragment.reopens(reserve);
    }

    /// As [`InputMembers::pipes_later`].
    pub(in crate::driver::physical_builder) fn pipes_later(&mut self) {
        self.fragment.pipes_later = true;
    }

    /// As [`InputMembers::pipes`].
    pub(in crate::driver::physical_builder) fn pipes(
        &self,
        pipes: MemberPipes,
        tasks: RunTasks,
    ) -> Result<Vec<SharedPipeOp<TiForthTypes>>, ExecError> {
        self.fragment.made(pipes, tasks)
    }

    /// `members`, the top one first, over the aggregate whose result is
    /// `below`, on its `tasks` merge tasks (`lower_members`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::driver::physical_builder) fn lower(
        members: &[FragmentMember<'_>],
        below: AggregateResult,
        tasks: NonZeroUsize,
        ctx: &crate::StmtContext,
        state: &BuildState,
        boundary: &Arc<Boundary>,
        route: RouteStats,
    ) -> Result<(Self, RouteStats), DriverError> {
        let child = Box::new(inner::PlannedReader(below.meta.clone()));
        let place = Place::AboveAggregate;
        let (fragment, route) =
            lower_members(members, child, tasks, place, ctx, state, boundary, route)?;
        let route = route.segment(below.stats.clone());
        let below = Below::Aggregate(below);
        Ok((Self { fragment, below }, route))
    }

    /// `members`, the top one first, over the rows of `join`, on its probe
    /// tasks.
    pub(in crate::driver::physical_builder) fn over_join(
        members: &[FragmentMember<'_>],
        join: JoinMember,
        ctx: &crate::StmtContext,
        state: &BuildState,
        boundary: &Arc<Boundary>,
        route: RouteStats,
    ) -> Result<(Self, RouteStats), DriverError> {
        let (child, tasks) = (join.reader(), join.tasks);
        let place = Place::AboveHashJoin;
        let (fragment, route) =
            lower_members(members, child, tasks, place, ctx, state, boundary, route)?;
        let below = Below::Join(join);
        Ok((Self { fragment, below }, route))
    }

    pub(in crate::driver::physical_builder) fn ids(&self) -> &str {
        member_ids(&self.fragment)
    }

    /// #refine:#390: how the simplest connection writes their rows, its copies of `memory`.
    pub(in crate::driver::physical_builder) fn simple_output(&self, memory: HostMemory) -> tiforth_sql_push::simple::Output {
        let binding = &self.fragment.binding;
        tiforth_sql_push::simple::Output {
            schema: binding.output_schema.clone(),
            computed: binding.computed_outputs.clone(),
            times: binding.time_outputs.clone(),
            rounded: None,
            meta: self.fragment.meta.clone(),
            memory,
        }
    }

    /// The meta of the segment's root.
    pub(in crate::driver::physical_builder) fn meta(&self) -> &ExecutorMeta {
        &self.fragment.meta
    }

    /// Opens the members over the opened aggregate, or over the opened join,
    /// whose reads count in `reads`.
    pub(in crate::driver::physical_builder) fn open(
        &mut self,
        reads: Arc<ReadCharge>,
    ) -> Result<OpenResult, ExecError> {
        let (mut members, opening) = open_members(&mut self.fragment, |_| Ok(()), |chunks| chunks)?;
        let fragment = &self.fragment;
        let below = match &self.below {
            Below::Aggregate(aggregate) => {
                // As the members' (`SqlFragment::configure`).
                let loops = match fragment.binding.filling_selection() {
                    _ if fragment.binding.max_one_row().is_some() => {
                        MemberLoops::filled(&aggregate.meta)
                    }
                    Some(_) => MemberLoops::filled(&fragment.meta),
                    None => MemberLoops::WriterNext,
                };
                OpenBelow::Aggregate(aggregate.open(
                    &mut members,
                    fragment.tasks,
                    opening.charge.clone(),
                    loops,
                    fragment.template()?.demands[0],
                    opening.schema,
                    opening.memory,
                ))
            }
            Below::Join(join) => {
                let above = members.meters.first().cloned();
                let charge = opening.charge.clone();
                let asked = fragment.template()?.demands[0];
                OpenBelow::Join(join.open(opening.schema, above, charge, reads, asked))
            }
        };
        Ok(OpenResult {
            members,
            below,
            charge: opening.charge,
            ended: false,
            taken: false,
            held: HeldError::default(),
        })
    }

    /// The rows the native operator below them is asked for by the root's
    /// Next that fills `req`: a SelectionExec asks for full chunks, a
    /// ProjectionExec for the rows it is asked for, and a LimitExec for those
    /// it skips too, and no more than it still needs.
    pub(in crate::driver::physical_builder) fn asks_below(
        &self,
        open: &OpenResult,
        req: &Chunk,
    ) -> usize {
        // `SqlFragment::pipes` does so for a Selection between them.
        let full = self.fragment.meta.max_chunk_size();
        let mut limits = open.members.limits.iter().rev();
        let stages = self.fragment.binding.stages.iter().rev();
        stages.fold(req.required_rows(), |rows, stage| match &stage.operator {
            StageOperator::Selection(_) => full,
            StageOperator::Limit { .. } => limits.next().map_or(rows, |limit| {
                let rows = limit.input_for(rows as u64);
                usize::try_from(rows).unwrap_or(usize::MAX).min(full)
            }),
            _ => rows,
        })
    }

    /// The rows of the operator below them that the root's Next used which
    /// filled `rows`, where no Selection is among them.
    pub(in crate::driver::physical_builder) fn taken_below(
        &self,
        open: &mut OpenResult,
        rows: usize,
    ) -> usize {
        if rows == 0 || std::mem::replace(&mut open.taken, true) {
            return rows;
        }
        let stages = self.fragment.binding.stages.iter();
        stages.fold(rows, |rows, stage| match &stage.operator {
            StageOperator::Limit { offset, .. } => {
                rows.saturating_add(usize::try_from(*offset).unwrap_or(usize::MAX))
            }
            _ => rows,
        })
    }

    /// The rows of the root's Next that asks for `rows`. A LimitExec hands up
    /// what its first chunk has behind the rows it skips.
    fn asked(&self, open: &OpenResult, rows: usize) -> usize {
        let full = self.fragment.meta.max_chunk_size().max(1);
        let mut stages = self.fragment.binding.stages.iter();
        let skipped = stages.try_fold(0, |skipped, stage| match &stage.operator {
            StageOperator::Selection(_) => None,
            StageOperator::Limit { offset, .. } => Some(skipped + offset % full as u64),
            _ => Some(skipped),
        });
        match (&open.below, skipped) {
            (OpenBelow::Join(_), Some(skipped)) if !open.taken => {
                rows.min(full - skipped as usize % full)
            }
            _ => rows,
        }
    }

    /// The members below the highest Limit that has its rows.
    fn below_satisfied(&self, open: &OpenResult) -> Option<usize> {
        let stages = self.fragment.binding.stages.iter().enumerate();
        let limits =
            stages.filter(|(_, stage)| matches!(stage.operator, StageOperator::Limit { .. }));
        let limits = limits.zip(&open.members.limits);
        let satisfied = limits.filter(|(_, limit)| limit.remaining_input() == 0);
        satisfied.map(|((at, _), _)| at).last()
    }

    /// The root's Next: fills `req` with the rows of the pages `take` takes
    /// of the run, at most the rows it is given, while an aggregate's own
    /// input counts toward the meter it is given. With an error it says
    /// whether a read or the join failed, not a member.
    pub(in crate::driver::physical_builder) fn next(
        &self,
        open: &mut OpenResult,
        req: &mut Chunk,
        mut take: impl FnMut(
            NonZeroUsize,
            InputMeter,
        ) -> Result<Option<Arc<RecordBatch>>, (ExecError, bool)>,
    ) -> Result<(), ExecError> {
        let fragment = &self.fragment;
        req.grow_and_reset(fragment.meta.max_chunk_size());
        if open.ended {
            return Ok(());
        }
        let ctx = &fragment.binding.statement_policy.1;
        open.held.release(ctx);
        let limit = self.asked(open, req.required_rows().max(1));
        if let Some(asked) = &open.members.asked {
            asked.store(limit, Ordering::Relaxed);
        }
        let next_io = ruv2::current_next_io_acc();
        // A join's tasks, or several of an aggregate's, go on between two
        // Nexts: their work counts toward this one until it returns.
        let _charged = open
            .charge
            .clone()
            .map(|charge| charge.begin(next_io.clone()));
        open.members.begin_next(InputMeter(InputOf::Next(next_io)));
        fragment
            .statement
            .check()
            .map_err(|error| ExecError::Mysql(error.to_mysql_error()))?;
        // The aggregate's and the join's pages are smaller than the chunks
        // of the native executors: the writer fills its chunk across them.
        while let Some(demand) = NonZeroUsize::new(limit.saturating_sub(req.num_rows())) {
            let input = match &open.below {
                OpenBelow::Aggregate(meter) => InputMeter(InputOf::Aggregate(meter.clone())),
                OpenBelow::Join(_) => InputMeter::uncounted(),
            };
            let reported = ctx.warning_count();
            let page = match take(demand, input) {
                Ok(Some(page)) => page,
                Ok(None) => break,
                Err((error, read_failed)) => {
                    let (rows, statement) = (req.num_rows(), &fragment.statement);
                    open.held
                        .hold(error, rows, reported, read_failed, statement, ctx)?;
                    break;
                }
            };
            write_page(
                &page,
                0..page.num_rows(),
                fragment.binding.page_output(),
                fragment.meta.ret_field_types(),
                req,
                &fragment.output_check,
                &fragment.boundary,
            )?;
            // A Selection on full pages over an aggregate has filled its
            // chunk. A join's run may have taken several of its pages.
            if open.members.asked.is_some() && matches!(open.below, OpenBelow::Aggregate(_)) {
                break;
            }
        }
        if let (OpenBelow::Join(join), Some(members)) = (&open.below, self.below_satisfied(open)) {
            // Their native executors' Nexts end here.
            join.end_with_last();
            let meters = open.members.meters.iter().take(members);
            meters.for_each(|meter| meter.handoff_last());
        }
        if req.num_rows() != 0 {
            for meter in &open.members.meters {
                meter.delivered_next();
            }
            // As a fragment's: the MaxOneRow's input, from the aggregate or
            // the join up, has ended.
            if let Some(top) = fragment.binding.max_one_row() {
                let below = match &open.below {
                    OpenBelow::Aggregate(_) => top + 1,
                    OpenBelow::Join(join) => {
                        join.end();
                        top
                    }
                };
                let meters = &open.members.meters[..below];
                meters.iter().for_each(|meter| meter.handoff_end());
            }
        } else {
            open.ended = true;
            if let OpenBelow::Join(join) = &open.below {
                join.end();
            }
            open.members.end();
        }
        Ok(())
    }
}

impl JoinMember {
    /// The join `plan`, whose native executor's meta is `meta` and whose RU
    /// v2 region is `region`, probed by `tasks` tasks; with `route`, which
    /// reports its runtime stats.
    pub(in crate::driver::physical_builder) fn lower(
        plan: &PhysicalPlan,
        meta: ExecutorMeta,
        tasks: NonZeroUsize,
        region: Option<&'static str>,
        ctx: &crate::StmtContext,
        state: &BuildState,
        route: RouteStats,
    ) -> (Self, RouteStats) {
        let stats = state.segment_stats(plan.id());
        let region = region.or_else(|| go_executor_ruv2_type(plan));
        let meter = region.and_then(|region| {
            ruv2::Ruv2NextCache::new(region.trim_end_matches(".Next"), ctx.ruv2_metrics())
        });
        let member = Self {
            meta,
            tasks,
            stats: stats.clone(),
            meter,
        };
        (member, route.segment(stats))
    }

    /// The rows a parent that takes full chunks asks it for.
    pub(in crate::driver::physical_builder) fn full_chunk(&self) -> usize {
        self.meta.max_chunk_size()
    }

    /// Its rows as what reads them binds over: its schema and types alone.
    pub(in crate::driver::physical_builder) fn reader(&self) -> Box<dyn Executor> {
        Box::new(inner::PlannedReader(self.meta.clone()))
    }

    /// The last pipe of this opening of the join, which hands its rows on as
    /// `pages`: to the member whose meter `above` is, or to the operator
    /// whose Next [`JoinPages::begin_next`] names or `charge` counts for.
    /// `reads`: what the join read since its last handoff. `asked`: the rows
    /// the LIMITs above it need in all, where they take it as it comes.
    pub(in crate::driver::physical_builder) fn open(
        &self,
        pages: SchemaRef,
        above: Option<Arc<MemberMeter>>,
        charge: Option<Arc<NextCharge>>,
        reads: Arc<ReadCharge>,
        asked: Option<usize>,
    ) -> Arc<JoinPages> {
        Arc::new(JoinPages {
            schema: pages,
            reads,
            // The native join fills the chunks it hands up.
            meter: self.meter(above, charge, asked, MemberLoops::filled(&self.meta)),
        })
    }

    /// This opening of the join below a Projection that has no pipe either: the
    /// writer hands the join's rows on as the Projection's.
    pub(in crate::driver::physical_builder) fn open_written(
        &self,
        reads: Arc<ReadCharge>,
    ) -> WrittenJoin {
        WrittenJoin {
            reads,
            // Each chunk that the writer takes, as of a join without a Projection.
            meter: self.meter(None, None, None, MemberLoops::Handoff),
            width: self.meta.schema().columns.len(),
        }
    }

    fn meter(
        &self,
        above: Option<Arc<MemberMeter>>,
        charge: Option<Arc<NextCharge>>,
        asked: Option<usize>,
        loops: MemberLoops,
    ) -> MemberMeter {
        MemberMeter {
            cache: self.meter.clone(),
            above,
            inputs: (0..self.tasks.get()).map(|_| Default::default()).collect(),
            parent: Mutex::new(InputMeter::uncounted()),
            charge,
            stats: self.stats.clone(),
            loops,
            asked: asked.map(AtomicUsize::new),
            width: None,
            ended: AtomicBool::new(false),
        }
    }
}

/// An opening of a join whose rows the writer hands on
/// ([`JoinMember::open_written`]): what each Next of the Projection above it wrote
/// counts as handed on by the native join.
pub(in crate::driver::physical_builder) struct WrittenJoin {
    /// What the join read since its last handoff.
    reads: Arc<ReadCharge>,
    /// The join's.
    meter: MemberMeter,
    /// Its columns.
    width: usize,
}

impl WrittenJoin {
    /// The Projection's Next runs: what the join hands on meanwhile is its input.
    pub(in crate::driver::physical_builder) fn begin_next(&self) {
        *self.meter.parent.lock().unwrap() = InputMeter::of_next();
    }

    /// That Next wrote `rows` rows, or none at the end.
    pub(in crate::driver::physical_builder) fn wrote(&self, rows: usize) {
        self.reads.charge(&self.meter.inputs[0].lock().unwrap());
        match rows {
            0 => self.meter.handoff_end(),
            rows => self.meter.handoff(0, rows, self.width),
        }
    }
}

/// One opening of the members on one side of an aggregate or a join. It is
/// released, or dropped, once the segment's run has joined.
pub(in crate::driver::physical_builder) struct OpenMembers {
    reader: Arc<Mutex<FragmentRead>>,
    statement: crate::StatementMemory,
    sql_error: Arc<Mutex<Option<tidb_terror::MysqlError>>>,
    pipes: MemberPipes,
    limits: Vec<Arc<Limit>>,
    accounts: Vec<Arc<tiforth_sql_push::simple::Account>>,
    /// Those of them that take the rows of the members' input as they are.
    bounding: Vec<Arc<Limit>>,
    /// As in the fragment's `Run`.
    asked: Option<Arc<AtomicUsize>>,
    /// Of each member, from the lowest up, the aggregate's own first above
    /// it; empty once they ended.
    meters: Vec<Arc<MemberMeter>>,
    floors: Vec<Arc<ChargeFloor>>,
    first_next_floors: Vec<(Arc<ChargeFloor>, i64)>,
}

/// [`InputMembers`] open, or the members of [`MiddleMembers`].
pub(in crate::driver::physical_builder) struct OpenInput {
    pub(in crate::driver::physical_builder) members: OpenMembers,
    /// The pages the lowest member reads.
    pub(in crate::driver::physical_builder) pages: SchemaRef,
    /// The bytes of the chunk the native operator above reads its child
    /// into, and the tracker charged for them.
    chunk: i64,
    chunk_charge: Option<ChunkCharge>,
}

/// The native input of a join's side with members.
#[derive(Clone)]
pub(in crate::driver::physical_builder) struct SideRead(Arc<Mutex<FragmentRead>>);

impl SideRead {
    /// The next page for the BP task `task`: of at most `required` rows,
    /// where the join's parent limits what the side reads.
    pub(in crate::driver::physical_builder) fn read(
        &self,
        task: usize,
        required: Option<usize>,
    ) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        let mut read = lock_read(&self.0);
        if let (Some(rows), Some(input)) = (required, &mut read.input) {
            input.ask.next.lock().unwrap().0 = rows;
        }
        read.read_for(task)
    }

    /// The kept columns of the page read last.
    pub(in crate::driver::physical_builder) fn host(&self) -> HostPage {
        std::mem::take(&mut lock_read(&self.0).host)
    }

    /// `Executor::agg_tree_input_empty` of the native input.
    pub(in crate::driver::physical_builder) fn agg_tree_input_empty(&self) -> bool {
        lock_read(&self.0).reader.agg_tree_input_empty()
    }
}

/// [`MiddleMembers`] open.
pub(in crate::driver::physical_builder) struct OpenMiddle {
    pub(in crate::driver::physical_builder) input: OpenInput,
    /// Of the aggregate below: its input is its child's rows.
    aggregate: Arc<MemberMeter>,
}

impl OpenMiddle {
    /// As [`OpenMembers::begin_next`], where `meter` is that of the aggregate
    /// above; returns what the aggregate below counts the rows it reads
    /// toward.
    pub(in crate::driver::physical_builder) fn begin_next(
        &mut self,
        meter: InputMeter,
    ) -> InputMeter {
        self.input.members.begin_next(meter);
        InputMeter(InputOf::Aggregate(self.aggregate.clone()))
    }
}

/// [`ResultMembers`] open.
pub(in crate::driver::physical_builder) struct OpenResult {
    pub(in crate::driver::physical_builder) members: OpenMembers,
    below: OpenBelow,
    // Several tasks, or a join's: the writer's Next their work counts toward.
    charge: Option<Arc<NextCharge>>,
    ended: bool,
    // A Next had rows.
    taken: bool,
    held: HeldError,
}

enum OpenBelow {
    /// Its own meter: its input is its child's rows.
    Aggregate(Arc<MemberMeter>),
    Join(Arc<JoinPages>),
}

impl OpenResult {
    /// The last pipe of the join below them.
    pub(in crate::driver::physical_builder) fn join_pages(&self) -> Option<Arc<JoinPages>> {
        match &self.below {
            OpenBelow::Join(pages) => Some(pages.clone()),
            OpenBelow::Aggregate(_) => None,
        }
    }
}

impl OpenInput {
    /// The meter of the lowest member, which counts what it reads.
    pub(in crate::driver::physical_builder) fn lowest_meter(&self) -> Option<Arc<MemberMeter>> {
        self.members.meters.first().cloned()
    }

    /// #refine:#390: as the simplest connection reads it, into `memory`.
    pub(in crate::driver::physical_builder) fn simple_input(&self, memory: HostMemory) -> tiforth_sql_push::simple::Input {
        let reader = self.members.reader.clone();
        let input = lock_read(&self.members.reader);
        let next = move |chunk: &mut Chunk| lock_read(&reader).reader.next(chunk);
        tiforth_sql_push::simple::Input::native("input", input.child(), next, self.pages.clone(), memory)
    }

    /// The native input the run reads.
    pub(in crate::driver::physical_builder) fn input(&self) -> Arc<Mutex<dyn NativeRead>> {
        self.members.reader.clone()
    }

    /// [`Self::input`] as a side of a join reads it.
    pub(in crate::driver::physical_builder) fn side_read(&self) -> SideRead {
        SideRead(self.members.reader.clone())
    }

    /// Reads it on this thread.
    pub(in crate::driver::physical_builder) fn read(
        &self,
    ) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        lock_read(&self.members.reader).read()
    }

    /// The rows each read asks it for.
    pub(in crate::driver::physical_builder) fn read_limit(&self) -> usize {
        let read = lock_read(&self.members.reader);
        read.input.as_ref().map_or(0, |input| input.ask.rows())
    }

    /// Charges `charge`, that of the operator above, for the chunk its
    /// native executor reads its child into, which no row of the segment
    /// passes through.
    pub(in crate::driver::physical_builder) fn charge_chunk(&mut self, charge: ChunkCharge) {
        // Released by Drop even if the charge's quota action unwinds.
        self.chunk_charge.insert(charge).consume(self.chunk);
    }

    /// Releases the members' ([`OpenMembers::release`]) and that of the
    /// operator above.
    pub(in crate::driver::physical_builder) fn release(&mut self) {
        self.members.release();
        self.chunk_charge = None;
    }
}

impl Drop for OpenInput {
    fn drop(&mut self) {
        self.release();
    }
}

impl OpenMembers {
    /// The members' pipes, from the lowest up, of a run whose tasks were known
    /// at its open.
    pub(in crate::driver::physical_builder) fn take_pipes(
        &mut self,
    ) -> Vec<SharedPipeOp<TiForthTypes>> {
        debug_assert!(self.pipes.later.is_none(), "pipes without their tasks");
        std::mem::take(&mut self.pipes.made)
    }

    /// #refine:#390: the accounts of their memory in a run by the simplest connection.
    pub(in crate::driver::physical_builder) fn accounts(&self) -> Vec<Arc<tiforth_sql_push::simple::Account>> {
        self.accounts.clone()
    }

    /// The members' pipes, which `InputMembers::pipes` and its like make.
    pub(in crate::driver::physical_builder) fn take_member_pipes(&mut self) -> MemberPipes {
        std::mem::take(&mut self.pipes)
    }

    /// Those of [`Self::take_pipes`] that count the rows of all their tasks.
    pub(in crate::driver::physical_builder) fn take_counting(&mut self) -> Vec<CountingPipe> {
        std::mem::take(&mut self.pipes.counting)
    }

    /// The Limits among them that take the rows of their input as they are.
    pub(in crate::driver::physical_builder) fn bounding(&self) -> &[Arc<Limit>] {
        &self.bounding
    }

    /// The Limits among them: once one has its rows, they need no more.
    pub(in crate::driver::physical_builder) fn limits(&self) -> &[Arc<Limit>] {
        &self.limits
    }

    /// The last read of their native child failed.
    pub(in crate::driver::physical_builder) fn read_failed(&self) -> bool {
        lock_read(&self.reader).read_failed()
    }

    /// The meters of the members, from the lowest up, for a run that tells
    /// them their end itself.
    pub(super) fn meters(&self) -> &[Arc<MemberMeter>] {
        &self.meters
    }

    /// What the members report of a failure of the run.
    pub(in crate::driver::physical_builder) fn failure(&self) -> MemberFailure {
        MemberFailure(self.sql_error.clone())
    }

    /// The Next of the operator above them runs: what they hand it meanwhile
    /// counts toward `meter`, and the first charges the chunks a native
    /// parallel ProjectionExec takes then.
    pub(in crate::driver::physical_builder) fn begin_next(&mut self, meter: InputMeter) {
        for (floor, first) in self.first_next_floors.drain(..) {
            floor.charge_floor(&self.statement, first);
        }
        if let Some(top) = self.meters.last() {
            *top.parent.lock().unwrap() = meter;
        }
    }

    /// They handed up their last row.
    pub(in crate::driver::physical_builder) fn end(&mut self) {
        for meter in self.meters.drain(..) {
            meter.handoff_end();
        }
    }

    /// Releases the members' input chunks and charges.
    fn release(&mut self) {
        lock_read(&self.reader).input = None;
        // As a fragment's run (`Run`).
        for floor in self.floors.drain(..) {
            floor.set_floor(0);
        }
    }
}

impl Drop for OpenMembers {
    fn drop(&mut self) {
        self.release();
    }
}

/// Where a member reports the condition it fails with.
#[derive(Clone)]
pub(in crate::driver::physical_builder) struct MemberFailure(
    Arc<Mutex<Option<tidb_terror::MysqlError>>>,
);

impl MemberFailure {
    /// Whose conditions report in `slot`.
    pub(in crate::driver::physical_builder) fn new(
        slot: Arc<Mutex<Option<tidb_terror::MysqlError>>>,
    ) -> Self {
        Self(slot)
    }

    /// Whether the member reported one, which no one took yet.
    pub(in crate::driver::physical_builder) fn reported(&self) -> bool {
        self.0.lock().unwrap().is_some()
    }

    /// `pipes`, those of the members, which run on the `tasks` tasks of a join
    /// that hands its rows on in the order of `failure`: each fails in it, and
    /// what it warns the statement of waits for its turn too.
    pub(in crate::driver::physical_builder) fn in_order(
        &self,
        pipes: Vec<SharedPipeOp<TiForthTypes>>,
        tasks: usize,
        (failure, stmt): &(host_run::InputOrderedFailure, crate::StmtContext),
    ) -> Vec<SharedPipeOp<TiForthTypes>> {
        let statement = stmt.statement_memory();
        let over = |(place, pipe)| {
            let (failure, warnings) = (failure.at(place), Some(stmt.clone()));
            InputOrderedPipe::over(pipe, tasks, &failure, &statement, &self.0, warnings)
        };
        pipes.into_iter().enumerate().map(over).collect()
    }

    /// `error`, which one of the members `sides` stand for failed with: the
    /// condition it reported, if any. Of several tasks' failures, any row's. A
    /// MaxOneRow reads no row behind its second one, whose condition does not
    /// count.
    pub(in crate::driver::physical_builder) fn of(
        sides: &[Self],
        statement: &crate::StatementMemory,
        error: ArrowError,
    ) -> ExecError {
        if let Some(error) = second_row_error(&error) {
            return error;
        }
        sides
            .iter()
            .find_map(|side| side.0.lock().unwrap().take())
            .map(ExecError::Mysql)
            .unwrap_or_else(|| run_error(statement, error))
    }
}

/// What a join has read, until a Next of it charges that as its input.
#[derive(Default)]
pub(in crate::driver::physical_builder) struct ReadCharge {
    read: ruv2::NextIoAcc,
    /// Its first Next has returned.
    first_ended: AtomicBool,
}

impl ReadCharge {
    /// Rows of `width` columns; 0 where the units of the native join count
    /// rows.
    pub(in crate::driver::physical_builder) fn add(&self, rows: usize, width: usize) {
        self.read.add_input(rows, width);
    }

    /// The reads that counted in `read` have returned, on a worker of the
    /// native join: it keeps the ctx of the join's first Next, so what it
    /// reads after that is no Next's.
    pub(in crate::driver::physical_builder) fn add_worker(&self, read: &ruv2::NextIoAcc) {
        if !self.first_ended() {
            self.read.absorb_all(read);
        }
    }

    pub(in crate::driver::physical_builder) fn first_ended(&self) -> bool {
        self.first_ended.load(Ordering::Acquire)
    }

    pub(in crate::driver::physical_builder) fn end_first(&self) {
        self.first_ended.store(true, Ordering::Release);
    }

    pub(in crate::driver::physical_builder) fn charge(&self, next: &ruv2::NextIoAcc) {
        next.absorb_all(&self.read);
    }
}

/// The last pipe of a join below its segment's root: its pages as the pages
/// its parent binds over, of the same columns, each counted as handed on by
/// the native join.
pub(in crate::driver::physical_builder) struct JoinPages {
    schema: SchemaRef,
    /// What the join read since its last handoff.
    reads: Arc<ReadCharge>,
    /// The join's.
    meter: MemberMeter,
}

impl JoinPages {
    /// The Next of the operator over the join runs, without a member
    /// between: what the join hands on meanwhile counts toward `meter`.
    pub(in crate::driver::physical_builder) fn begin_next(&self, meter: InputMeter) {
        *self.meter.parent.lock().unwrap() = meter;
    }

    /// What the join read since its last handoff, as `task`'s input.
    fn charge_reads(&self, task: usize) {
        self.reads.charge(&self.meter.inputs[task].lock().unwrap());
    }

    /// As [`Self::end`], where the LIMIT above has its rows.
    fn end_with_last(&self) {
        self.charge_reads(0);
        self.meter.handoff_last();
    }

    /// The join handed on its last row.
    pub(in crate::driver::physical_builder) fn end(&self) {
        self.charge_reads(0);
        self.meter.handoff_end();
    }
}

/// `input`'s rows as a page of `schema`, whose columns are the same ones, at
/// `place` in the run.
pub(in crate::driver::physical_builder) fn relabelled(
    input: &Batch,
    schema: &SchemaRef,
    place: &str,
) -> Result<Batch, ArrowError> {
    let page = input.page();
    let columns = page.columns().map(PageColumn::cloned).collect();
    let page = BatchPage::try_new(schema.clone(), columns, page.num_rows())?;
    input
        .with_page(page)
        .map_err(|error| ArrowError::SchemaError(format!("{place}: {error:?}")))
}

impl PipeOperator<TiForthTypes> for JoinPages {
    fn name(&self) -> &str {
        "join result"
    }

    fn pipe(
        &self,
        _: &TaskContext<TiForthTypes>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let input = input.ok_or_else(|| ArrowError::host("a join result pipe has no input"))?;
        let output = relabelled(&input, &self.schema, "join result")?;
        self.charge_reads(thread);
        self.meter
            .handoff(thread, output.len(), output.page().num_columns());
        if self.meter.loops.any_filled() {
            self.reads.end_first();
        }
        Ok(OpOutput::PipeEven(output))
    }
}

/// The first result pipe: the aggregate's pages as the pages a member over
/// the native aggregate reads. Its DECIMAL results leave rounded, as
/// [`write_page`] rounds those the host receives, each in the words a Chunk
/// cell keeps; every other column has the layout of a page
/// ([`MemberOutput::reads`]).
struct ResultPages {
    schema: SchemaRef,
    decimals: StageDecimals,
    memory: HostMemory,
    /// The aggregate's.
    meter: Arc<MemberMeter>,
}

impl PipeOperator<TiForthTypes> for ResultPages {
    fn name(&self) -> &str {
        "aggregate result"
    }

    fn pipe(
        &self,
        _: &TaskContext<TiForthTypes>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let input = input.ok_or_else(|| {
            ArrowError::ComputeError("an aggregate result pipe has no input".into())
        })?;
        // An aggregate writes every column of its results out.
        let page = input.page().whole()?;
        // A Sort or a TopN hands its cells on.
        let rounds = matches!(self.decimals, StageDecimals::Rounded(_));
        let output = self.decimals.page_output(&self.schema);
        let columns = (0..self.schema.fields().len())
            .map(|index| {
                let column = page.column(index);
                match self.schema.field(index).data_type() {
                    // Nor does a Window its input's.
                    DataType::FixedSizeBinary(_)
                        if rounds
                            || matches!(output.decimal_write(index), DecimalWrite::Rounded(_))
                            || column.data_type() != self.schema.field(index).data_type() =>
                    {
                        tiforth_window_values::decimal_words(
                            page.schema_ref().field(index),
                            column.as_ref(),
                            output.decimal_write(index),
                            &self.memory,
                        )
                    }
                    _ => Ok(column.clone()),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let page = RecordBatch::try_new_with_options(
            self.schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(page.num_rows())),
        )?;
        let output = input
            .with_page(Arc::new(page))
            .map_err(|error| ArrowError::SchemaError(format!("aggregate result: {error:?}")))?;
        self.meter
            .handoff(thread, output.len(), output.page().num_columns());
        Ok(OpOutput::PipeEven(output))
    }
}
