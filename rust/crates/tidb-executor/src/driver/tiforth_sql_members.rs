//! The members of a segment above and below its HashAgg (#refine:#189 C1b),
//! and above and below its HashJoin (#refine:#202): each side is a fragment
//! that runs in that operator's own run. Those below an aggregate, or on a
//! side of a join, run as its input pipes, on the tasks that consume that
//! input, over the segment's native input or, below an aggregate, its join's
//! rows. Those above run as its result pipes, on the tasks that merge an
//! aggregate's result, or on the join's probe tasks, and the host receives
//! their rows.

use super::*;
use crate::driver::physical_builder::tiforth_route_stats::{RouteStats, SegmentStats};
use host_run::HostError;
use tiforth_operator::limit::Limit;
use tiforth_types::{BatchPage, PageColumn};

/// The members below the aggregate or on a side of the join, lowered for
/// one execution over their built native input, or over the segment's join.
pub(in crate::driver::physical_builder) struct InputMembers {
    fragment: SqlFragment,
    over_join: bool,
}

/// The members above an aggregate or a join, lowered for one execution.
pub(in crate::driver::physical_builder) struct ResultMembers {
    fragment: SqlFragment,
    below: Below,
}

/// The operator whose result pipes the members are.
enum Below {
    Aggregate {
        /// The scales its DECIMAL results are rounded to as they leave it
        /// (`decimal_output_scales`).
        decimal_scales: Box<[(usize, i32)]>,
        /// Its basic stats and its native executor's RU v2 recording: the
        /// segment's root is above it.
        stats: Option<Arc<SegmentStats>>,
        meter: Option<ruv2::Ruv2NextCache>,
    },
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
) -> Result<(SqlFragment, RouteStats), DriverError> {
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
    let (top, input) = (top.id(), only_child(lowest)?.id());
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
    Ok((fragment, route))
}

/// The members of `fragment` in a trace, from the lowest up: each one's kind
/// and plan id.
fn member_ids(fragment: &SqlFragment) -> &str {
    fragment
        .ids
        .split_once(' ')
        .map_or("", |(_, members)| members)
}

/// This opening of `fragment`, whose child is open: its pipes, and its
/// chunks of the child's rows with `above`'s ([`SqlFragment::take_input`]).
fn open_members(
    fragment: &mut SqlFragment,
    open_child: impl FnOnce(&mut dyn Executor) -> Result<(), ExecError>,
    above: impl FnOnce(ChildChunks) -> ChildChunks,
) -> Result<(OpenMembers, Opening), ExecError> {
    fragment.output_check = OutputCheck::default();
    let (_, values) = fragment.opening_input()?;
    let mut opening = fragment.configure(values)?;
    let fragment = &*fragment;
    let limits = opening.limits.clone();
    let mut child = lock_read(&fragment.reader);
    open_child(
        child
            .reader
            .as_deref_mut()
            .expect("the child of a segment's members"),
    )?;
    if let Err(error) = fragment.take_input(&mut child, &mut opening, above) {
        child.input = None;
        return Err(error);
    }
    drop(child);
    let open = OpenMembers {
        reader: fragment.reader.clone(),
        statement: fragment.statement.clone(),
        sql_error: fragment.sql_error.clone(),
        pipes: std::mem::take(&mut opening.pipes),
        limits,
        meters: std::mem::take(&mut opening.meters),
        floors: std::mem::take(&mut opening.floors),
        first_next_floors: std::mem::take(&mut opening.first_next_floors),
    };
    Ok((open, opening))
}

impl InputMembers {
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
        let place = Place::BelowHashAgg;
        let (fragment, route) =
            lower_members(members, child, tasks, place, ctx, state, boundary, route)?;
        let over_join = false;
        Ok((
            Self {
                fragment,
                over_join,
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

    /// Opens the native input and the members over it. The native HashAgg
    /// they feed runs `workers` (`native_hash_agg_workers`).
    pub(in crate::driver::physical_builder) fn open(
        &mut self,
        workers: Option<(usize, usize)>,
    ) -> Result<OpenInput, ExecError> {
        // The rows it reads into, and a serial one's spill chunk; a parallel
        // one's partial workers', of no capacity (`hash_agg_chunks`).
        let (rows, count) = match workers {
            None => (self.fragment.meta.init_cap(), 2),
            Some((partial, _)) => (0, partial),
        };
        self.open_under(rows, count)
    }

    /// Opens the native input and the members over it, under a native
    /// operator that takes `count` chunks of their rows from the pool at its
    /// Open, of capacity `rows`: they are held beside the members' own.
    pub(in crate::driver::physical_builder) fn open_under(
        &mut self,
        rows: usize,
        count: usize,
    ) -> Result<OpenInput, ExecError> {
        let top = self.fragment.meta.clone();
        let over_join = self.over_join;
        let (members, opening) = open_members(
            &mut self.fragment,
            |child| if over_join { Ok(()) } else { child.open() },
            |chunks| {
                (0..count).fold(chunks, |chunks, _| {
                    chunks.holding_typed(&top, top.ret_field_types().to_vec(), rows)
                })
            },
        )?;
        Ok(OpenInput {
            members,
            pages: opening.schema,
            chunk: top.new_first_chunk().memory_usage(),
            chunk_tracker: None,
        })
    }

    /// Closes the native input. Its run has been joined and released.
    pub(in crate::driver::physical_builder) fn close(&mut self) -> Result<(), ExecError> {
        lock_read(&self.fragment.reader)
            .reader
            .as_deref_mut()
            .expect("an input members' child")
            .close()
    }
}

impl ResultMembers {
    /// `members`, the top one first, over the `result` of the aggregate
    /// `agg`, whose native executor's meta is `agg_meta`, on its `tasks`
    /// merge tasks (`lower_members`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::driver::physical_builder) fn lower(
        members: &[FragmentMember<'_>],
        agg: &PhysicalPlan,
        tasks: NonZeroUsize,
        agg_meta: ExecutorMeta,
        decimal_scales: Box<[(usize, i32)]>,
        ctx: &crate::StmtContext,
        state: &BuildState,
        boundary: &Arc<Boundary>,
        route: RouteStats,
    ) -> Result<(Self, RouteStats), DriverError> {
        let (fragment, route) = lower_members(
            members,
            Box::new(inner::PlannedReader(agg_meta)),
            tasks,
            Place::AboveHashAgg,
            ctx,
            state,
            boundary,
            route,
        )?;
        let stats = state.segment_stats(agg.id());
        let below = Below::Aggregate {
            decimal_scales,
            stats: stats.clone(),
            meter: ruv2::Ruv2NextCache::new("*aggregate.HashAggExec", ctx.ruv2_metrics()),
        };
        Ok((Self { fragment, below }, route.segment(stats)))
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
        let (fragment, route) = lower_members(
            members,
            join.reader(),
            join.tasks,
            Place::AboveHashJoin,
            ctx,
            state,
            boundary,
            route,
        )?;
        let below = Below::Join(join);
        Ok((Self { fragment, below }, route))
    }

    pub(in crate::driver::physical_builder) fn ids(&self) -> &str {
        member_ids(&self.fragment)
    }

    /// The meta of the segment's root.
    pub(in crate::driver::physical_builder) fn meta(&self) -> &ExecutorMeta {
        &self.fragment.meta
    }

    /// Opens the members over the opened aggregate, or over the opened join,
    /// whose reads count in `reads`.
    pub(in crate::driver::physical_builder) fn open(
        &mut self,
        reads: Arc<AtomicUsize>,
    ) -> Result<OpenResult, ExecError> {
        let (mut members, opening) = open_members(&mut self.fragment, |_| Ok(()), |chunks| chunks)?;
        let fragment = &self.fragment;
        let below = match &self.below {
            Below::Aggregate {
                decimal_scales,
                stats,
                meter,
            } => {
                let aggregate = Arc::new(MemberMeter {
                    cache: meter.clone(),
                    above: members.meters.first().cloned(),
                    inputs: (0..fragment.tasks).map(|_| Default::default()).collect(),
                    parent: Default::default(),
                    charge: opening.charge.clone(),
                    stats: stats.clone(),
                    // As the members' (`SqlFragment::configure`).
                    loops: match fragment.binding.filling_selection() {
                        Some(_) => MemberLoops::filled(&fragment.meta),
                        None => MemberLoops::WriterNext,
                    },
                    asked: fragment.binding.demands()[0].map(AtomicUsize::new),
                    width: None,
                });
                members.meters.insert(0, aggregate.clone());
                members.pipes.insert(
                    0,
                    Arc::new(ResultPages {
                        schema: opening.schema,
                        decimal_scales: decimal_scales.clone(),
                        memory: opening.memory,
                        meter: aggregate.clone(),
                    }),
                );
                OpenBelow::Aggregate(aggregate)
            }
            Below::Join(join) => {
                let above = members.meters.first().cloned();
                let charge = opening.charge.clone();
                OpenBelow::Join(join.open(opening.schema, above, charge, reads))
            }
        };
        Ok(OpenResult {
            members,
            below,
            charge: opening.charge,
            ended: false,
            held: HeldError::default(),
        })
    }

    /// The rows the native operator below them is asked for by the root's
    /// Next that fills `req`: a SelectionExec asks for full chunks, a
    /// ProjectionExec for the rows it is asked for.
    pub(in crate::driver::physical_builder) fn asks_below(&self, req: &Chunk) -> usize {
        let stages = &self.fragment.binding.stages;
        if stages.iter().any(FragmentStage::is_selection) {
            self.fragment.meta.max_chunk_size()
        } else {
            req.required_rows()
        }
    }

    /// The root's Next: fills `req` with the rows of the pages `take` takes
    /// of the run, at most the rows it is given, while an aggregate's own
    /// input counts toward the meter it is given. `below_failed`: whether an
    /// error of the run is a read's or the join's, not a member's.
    pub(in crate::driver::physical_builder) fn next(
        &self,
        open: &mut OpenResult,
        req: &mut Chunk,
        mut take: impl FnMut(
            NonZeroUsize,
            Option<Arc<ruv2::NextIoAcc>>,
        ) -> Result<Option<Arc<RecordBatch>>, ExecError>,
        below_failed: impl Fn() -> bool,
    ) -> Result<(), ExecError> {
        let fragment = &self.fragment;
        req.grow_and_reset(fragment.meta.max_chunk_size());
        if open.ended {
            return Ok(());
        }
        let ctx = &fragment.binding.statement_policy.1;
        open.held.release(ctx);
        let limit = req.required_rows().max(1);
        let next_io = ruv2::current_next_io_acc();
        // A join's tasks, or several of an aggregate's, go on between two
        // Nexts: their work counts toward this one until it returns.
        let _charged = open
            .charge
            .clone()
            .map(|charge| charge.begin(next_io.clone()));
        open.members.begin_next(next_io);
        fragment
            .statement
            .check()
            .map_err(|error| ExecError::Mysql(error.to_mysql_error()))?;
        // The aggregate's and the join's pages are smaller than the chunks
        // of the native executors: the writer fills its chunk across them.
        while let Some(demand) = NonZeroUsize::new(limit.saturating_sub(req.num_rows())) {
            let input = match &open.below {
                OpenBelow::Aggregate(meter) => Some(meter.inputs[0].lock().unwrap().clone()),
                OpenBelow::Join(_) => None,
            };
            let reported = ctx.warning_count();
            let page = match take(demand, input) {
                Ok(Some(page)) => page,
                Ok(None) => break,
                Err(error) => {
                    let (rows, statement) = (req.num_rows(), &fragment.statement);
                    let failed = below_failed();
                    open.held
                        .hold(error, rows, reported, failed, statement, ctx)?;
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
        }
        if req.num_rows() != 0 {
            for meter in &open.members.meters {
                meter.delivered_next();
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
    /// `reads`: the rows the join read since its last handoff.
    pub(in crate::driver::physical_builder) fn open(
        &self,
        pages: SchemaRef,
        above: Option<Arc<MemberMeter>>,
        charge: Option<Arc<NextCharge>>,
        reads: Arc<AtomicUsize>,
    ) -> Arc<JoinPages> {
        Arc::new(JoinPages {
            schema: pages,
            reads,
            meter: MemberMeter {
                cache: self.meter.clone(),
                above,
                inputs: (0..self.tasks.get()).map(|_| Default::default()).collect(),
                parent: Default::default(),
                charge,
                stats: self.stats.clone(),
                // The native join fills the chunks it hands up.
                loops: MemberLoops::filled(&self.meta),
                asked: None,
                width: None,
            },
        })
    }
}

/// One opening of the members on one side of the aggregate, or over the
/// join. It is released, or dropped, once the run has joined.
pub(in crate::driver::physical_builder) struct OpenMembers {
    reader: Arc<Mutex<FragmentRead>>,
    statement: crate::StatementMemory,
    sql_error: Arc<Mutex<Option<tidb_terror::MysqlError>>>,
    pipes: Vec<SharedPipeOp<TiForthTypes>>,
    limits: Vec<Arc<Limit>>,
    /// Of each member, from the lowest up, the aggregate's own first above
    /// it; empty once they ended.
    meters: Vec<Arc<MemberMeter>>,
    floors: Vec<Arc<ChargeFloor>>,
    first_next_floors: Vec<(Arc<ChargeFloor>, i64)>,
}

/// [`InputMembers`] open.
pub(in crate::driver::physical_builder) struct OpenInput {
    pub(in crate::driver::physical_builder) members: OpenMembers,
    /// The pages the lowest member reads.
    pub(in crate::driver::physical_builder) pages: SchemaRef,
    /// The bytes of the chunk the native operator above reads its child
    /// into, and the tracker charged for them.
    chunk: i64,
    chunk_tracker: Option<Arc<tidb_memory::Tracker>>,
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
            input.read_limit = rows;
        }
        read.read_for(task)
    }
}

/// [`ResultMembers`] open.
pub(in crate::driver::physical_builder) struct OpenResult {
    pub(in crate::driver::physical_builder) members: OpenMembers,
    below: OpenBelow,
    // Several tasks, or a join's: the writer's Next their work counts toward.
    charge: Option<Arc<NextCharge>>,
    ended: bool,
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

    /// Charges `tracker`, that of the operator above, for the chunk its
    /// native executor reads its child into, which no row of the segment
    /// passes through.
    pub(in crate::driver::physical_builder) fn charge_chunk(
        &mut self,
        tracker: Arc<tidb_memory::Tracker>,
    ) {
        // Released by Drop even if the charge's quota action unwinds.
        self.chunk_tracker.insert(tracker).consume(self.chunk);
    }

    /// Releases the members' ([`OpenMembers::release`]) and that of the
    /// operator above.
    pub(in crate::driver::physical_builder) fn release(&mut self) {
        self.members.release();
        if let Some(tracker) = self.chunk_tracker.take() {
            tracker.replace_bytes_used(0);
        }
    }
}

impl Drop for OpenInput {
    fn drop(&mut self) {
        self.release();
    }
}

impl OpenMembers {
    /// The members' pipes, from the lowest up.
    pub(in crate::driver::physical_builder) fn take_pipes(
        &mut self,
    ) -> Vec<SharedPipeOp<TiForthTypes>> {
        std::mem::take(&mut self.pipes)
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
    /// counts toward `next_io`, and the first charges the chunks a native
    /// parallel ProjectionExec takes then.
    pub(in crate::driver::physical_builder) fn begin_next(
        &mut self,
        next_io: Option<Arc<ruv2::NextIoAcc>>,
    ) {
        for (floor, first) in self.first_next_floors.drain(..) {
            floor.charge_floor(&self.statement, first);
        }
        if let Some(top) = self.meters.last() {
            *top.parent.lock().unwrap() = next_io;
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
    /// A join's, whose conditions report in `slot`.
    pub(in crate::driver::physical_builder) fn new(
        slot: Arc<Mutex<Option<tidb_terror::MysqlError>>>,
    ) -> Self {
        Self(slot)
    }

    /// Whether the member reported one, which no one took yet.
    pub(in crate::driver::physical_builder) fn reported(&self) -> bool {
        self.0.lock().unwrap().is_some()
    }

    /// `error`, which one of the members `sides` stand for failed with: the
    /// condition it reported, if any. Of several tasks' failures, any row's.
    pub(in crate::driver::physical_builder) fn of(
        sides: &[Self],
        statement: &crate::StatementMemory,
        error: ArrowError,
    ) -> ExecError {
        sides
            .iter()
            .find_map(|side| side.0.lock().unwrap().take())
            .map(ExecError::Mysql)
            .unwrap_or_else(|| run_error(statement, error))
    }
}

/// The last pipe of a join below its segment's root: its pages as the pages
/// its parent binds over, of the same columns, each counted as handed on by
/// the native join.
pub(in crate::driver::physical_builder) struct JoinPages {
    schema: SchemaRef,
    /// The rows the join read since its last handoff.
    reads: Arc<AtomicUsize>,
    /// The join's.
    meter: MemberMeter,
}

impl JoinPages {
    /// The Next of the operator over the join runs, without a member
    /// between: what the join hands on meanwhile counts toward `next_io`.
    pub(in crate::driver::physical_builder) fn begin_next(
        &self,
        next_io: Option<Arc<ruv2::NextIoAcc>>,
    ) {
        *self.meter.parent.lock().unwrap() = next_io;
    }

    /// What the join read since its last handoff, as `task`'s input.
    fn charge_reads(&self, task: usize) {
        let read = self.reads.swap(0, Ordering::AcqRel);
        if read > 0 {
            self.meter.inputs[task].lock().unwrap().add_input(read, 0);
        }
    }

    /// The join handed on its last row.
    pub(in crate::driver::physical_builder) fn end(&self) {
        self.charge_reads(0);
        self.meter.handoff_end();
    }
}

/// `input`'s rows as a page of `schema`, whose columns are the same ones, at
/// `place` in the run.
pub(super) fn relabelled(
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
        Ok(OpOutput::PipeEven(output))
    }
}

/// The first result pipe: the aggregate's pages as the pages a member over
/// the native HashAgg reads. Its DECIMAL results leave rounded, as
/// [`write_page`] rounds those the host receives, each in the words a Chunk
/// cell keeps; every other column has the layout of a page
/// ([`MemberOutput::reads`]).
struct ResultPages {
    schema: SchemaRef,
    decimal_scales: Box<[(usize, i32)]>,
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
        let output = PageOutput::aggregate(&self.schema, &self.decimal_scales);
        let columns = (0..self.schema.fields().len())
            .map(|index| {
                let column = page.column(index);
                match self.schema.field(index).data_type() {
                    DataType::FixedSizeBinary(_) => tiforth_window_values::decimal_words(
                        page.schema_ref().field(index),
                        column.as_ref(),
                        output.decimal_write(index),
                        &self.memory,
                    ),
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
