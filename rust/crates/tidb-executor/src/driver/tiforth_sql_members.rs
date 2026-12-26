//! The members of a segment around its aggregates, each a HashAgg or a
//! StreamAgg (#refine:#189 C1b): those below the lowest one, those between
//! two and those above the top one are each a fragment that runs in the
//! aggregates' own run. A fragment below an aggregate runs as its input
//! pipes, on the tasks that consume its input: over the segment's native
//! input, or over the result of the aggregate below, whose tasks emit it.
//! The fragment above the top one runs as its result pipes, on the tasks
//! that emit its result, and the host receives its rows.

use super::*;
use crate::driver::physical_builder::tiforth_route_stats::RouteStats;
use tiforth_operator::limit::Limit;

/// The members below the lowest aggregate, lowered for one execution over
/// their built native input.
pub(in crate::driver::physical_builder) struct InputMembers(SqlFragment);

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
    Members(SqlFragment),
    /// Nothing: the upper one reads the pages of the lower one, of `schema`.
    Nothing {
        reader: Arc<Mutex<FragmentRead>>,
        schema: SchemaRef,
        statement: crate::StatementMemory,
    },
}

/// The members above the top aggregate, lowered for one execution.
pub(in crate::driver::physical_builder) struct ResultMembers {
    fragment: SqlFragment,
    below: AggregateResult,
}

/// An aggregate of the segment as what is above it reads it.
pub(in crate::driver::physical_builder) struct AggregateResult {
    /// The meta of its native executor.
    meta: ExecutorMeta,
    /// The scales its DECIMAL results are rounded to as they leave it
    /// (`decimal_output_scales`).
    decimal_scales: Box<[(usize, i32)]>,
    /// Its basic stats and its native executor's RU v2 recording: the
    /// segment's root is above it.
    stats: Option<Arc<super::super::tiforth_route_stats::SegmentStats>>,
    meter: Option<ruv2::Ruv2NextCache>,
}

/// The fragment of `members`, the top one first, over `child`, on `tasks`
/// tasks, at `place` in the aggregate's segment: with `route`, which reports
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
            .expect("the child of an aggregate's members"),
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
    /// Of the aggregate `agg`, whose native executor's meta is `meta`.
    pub(in crate::driver::physical_builder) fn new(
        agg: &PhysicalPlan,
        meta: ExecutorMeta,
        decimal_scales: Box<[(usize, i32)]>,
        ctx: &crate::StmtContext,
        state: &BuildState,
    ) -> Self {
        let native = match agg {
            PhysicalPlan::StreamAgg(_) => "*aggregate.StreamAggExec",
            _ => "*aggregate.HashAggExec",
        };
        Self {
            meta,
            decimal_scales,
            stats: state.segment_stats(agg.id()),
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
            parent: Mutex::new(InputMeter(InputOf::Next(None))),
            charge,
            stats: self.stats.clone(),
            loops,
            asked: asked.map(AtomicUsize::new),
            width: None,
        });
        members.meters.insert(0, meter.clone());
        let pages = Arc::new(ResultPages {
            schema,
            decimal_scales: self.decimal_scales.clone(),
            memory,
            meter: meter.clone(),
        });
        members.pipes.insert(0, pages);
        meter
    }
}

impl InputMembers {
    pub(in crate::driver::physical_builder) fn agg_tree_input_empty(&self) -> bool {
        self.0.agg_tree_input_empty()
    }

    /// `members`, the top one first, over `child`, on the aggregate's
    /// `tasks` input tasks (`lower_members`).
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
        Ok((Self(fragment), route))
    }

    pub(in crate::driver::physical_builder) fn ids(&self) -> &str {
        member_ids(&self.0)
    }

    /// Opens the native input and the members over it. Beside the members'
    /// own chunks, `held` are held: those the native aggregate they feed
    /// takes of its child's rows, how many and their capacity.
    pub(in crate::driver::physical_builder) fn open(
        &mut self,
        held: (usize, ChunkCap),
    ) -> Result<OpenInput, ExecError> {
        let top = self.0.meta.clone();
        let (members, _) = open_members(
            &mut self.0,
            |child| child.open(),
            |chunks| holding(chunks, &top, held),
        )?;
        Ok(OpenInput {
            members,
            chunk: top.new_first_chunk().memory_usage(),
            chunk_tracker: None,
        })
    }

    /// Closes the native input. Its run has been joined and released.
    pub(in crate::driver::physical_builder) fn close(&mut self) -> Result<(), ExecError> {
        lock_read(&self.0.reader)
            .reader
            .as_deref_mut()
            .expect("an input members' child")
            .close()
    }
}

impl MiddleMembers {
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
                    reader: Some(child),
                    statement: statement.clone(),
                    label: "Aggregate",
                    ids: "".into(),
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
        let (mut members, top, schema, memory, asked) = match &mut self.between {
            Between::Members(fragment) => {
                let top = fragment.meta.clone();
                let (members, opening) =
                    open_members(fragment, |_| Ok(()), |chunks| holding(chunks, &top, held))?;
                let asked = fragment.binding.demands()[0];
                (members, top, opening.schema, opening.memory, asked)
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
                    pipes: Vec::new(),
                    limits: Vec::new(),
                    meters: Vec::new(),
                    floors: Vec::new(),
                    first_next_floors: Vec::new(),
                };
                (members, top, schema.clone(), memory.clone(), None)
            }
        };
        // Natively each fills the chunks the one above reads.
        let loops = MemberLoops::filled(&self.below.meta);
        let aggregate =
            self.below
                .open(&mut members, self.tasks, None, loops, asked, schema, memory);
        Ok(OpenMiddle {
            input: OpenInput {
                members,
                chunk: top.new_first_chunk().memory_usage(),
                chunk_tracker: None,
            },
            aggregate,
        })
    }
}

impl ResultMembers {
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
        Ok((Self { fragment, below }, route))
    }

    pub(in crate::driver::physical_builder) fn ids(&self) -> &str {
        member_ids(&self.fragment)
    }

    /// The meta of the segment's root.
    pub(in crate::driver::physical_builder) fn meta(&self) -> &ExecutorMeta {
        &self.fragment.meta
    }

    /// Opens the members over the opened aggregate.
    pub(in crate::driver::physical_builder) fn open(&mut self) -> Result<OpenResult, ExecError> {
        let (mut members, opening) = open_members(&mut self.fragment, |_| Ok(()), |chunks| chunks)?;
        let fragment = &self.fragment;
        // As the members' (`SqlFragment::configure`).
        let loops = match fragment.binding.filling_selection() {
            Some(_) => MemberLoops::filled(&fragment.meta),
            None => MemberLoops::WriterNext,
        };
        let aggregate = self.below.open(
            &mut members,
            fragment.tasks,
            opening.charge.clone(),
            loops,
            fragment.binding.demands()[0],
            opening.schema,
            opening.memory,
        );
        Ok(OpenResult {
            members,
            aggregate,
            charge: opening.charge,
            ended: false,
            held: HeldError::default(),
        })
    }

    /// The root's Next: fills `req` with the rows of the pages `take` takes
    /// of the run, at most the rows it is given, while the aggregate's own
    /// input counts toward the meter it is given. With an error it says
    /// whether the read of the native input failed.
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
        let limit = req.required_rows().max(1);
        let next_io = ruv2::current_next_io_acc();
        let _charged = open
            .charge
            .clone()
            .map(|charge| charge.begin(next_io.clone()));
        open.members.begin_next(InputMeter(InputOf::Next(next_io)));
        fragment
            .statement
            .check()
            .map_err(|error| ExecError::Mysql(error.to_mysql_error()))?;
        // The aggregate's pages are smaller than the chunks of the native
        // executors: the writer fills its chunk across them.
        while let Some(demand) = NonZeroUsize::new(limit.saturating_sub(req.num_rows())) {
            let input = InputMeter(InputOf::Aggregate(open.aggregate.clone()));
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
        }
        if req.num_rows() != 0 {
            for meter in &open.members.meters {
                meter.delivered_next();
            }
        } else {
            open.ended = true;
            open.members.end();
        }
        Ok(())
    }
}

/// One opening of the members on one side of an aggregate. It is released,
/// or dropped, once the segment's run has joined.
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

/// [`InputMembers`] open, or the members of [`MiddleMembers`].
pub(in crate::driver::physical_builder) struct OpenInput {
    pub(in crate::driver::physical_builder) members: OpenMembers,
    /// The bytes of the chunk the native aggregate reads its child into, and
    /// the tracker charged for them.
    chunk: i64,
    chunk_tracker: Option<Arc<tidb_memory::Tracker>>,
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
    /// The aggregate's own: its input is its child's rows.
    aggregate: Arc<MemberMeter>,
    // Several tasks: the writer's Next their work counts toward.
    charge: Option<Arc<NextCharge>>,
    ended: bool,
    held: HeldError,
}

impl OpenInput {
    /// The native input the run reads.
    pub(in crate::driver::physical_builder) fn input(&self) -> Arc<Mutex<dyn NativeRead>> {
        self.members.reader.clone()
    }

    /// Reads it on this thread.
    pub(in crate::driver::physical_builder) fn read(
        &self,
    ) -> Result<Option<Arc<RecordBatch>>, ExecError> {
        lock_read(&self.members.reader).read()
    }

    /// Charges `tracker`, the aggregate's, for the chunk the native one
    /// reads its child into, which no row of the segment passes through.
    pub(in crate::driver::physical_builder) fn charge_chunk(
        &mut self,
        tracker: Arc<tidb_memory::Tracker>,
    ) {
        // Released by Drop even if the charge's quota action unwinds.
        self.chunk_tracker.insert(tracker).consume(self.chunk);
    }

    /// Releases the members' ([`OpenMembers::release`]) and the
    /// aggregate's.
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
pub(in crate::driver::physical_builder) struct MemberFailure(
    Arc<Mutex<Option<tidb_terror::MysqlError>>>,
);

impl MemberFailure {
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

/// The first result pipe: the aggregate's pages as the pages a member over
/// the native aggregate reads. Its DECIMAL results leave rounded, as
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
