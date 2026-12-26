//! The members of a HashAgg's segment above and below the aggregate
//! (#refine:#189 C1b): each side is a fragment that runs in the aggregate's
//! own run. Those below run as its input pipes, on the tasks that consume
//! its input, over the segment's native input. Those above run as its result
//! pipes, on the one task that emits its result, and the host receives
//! their rows.

use super::*;
use crate::driver::physical_builder::tiforth_route_stats::RouteStats;
use tiforth_operator::limit::Limit;

/// The members below the aggregate, lowered for one execution over their
/// built native input.
pub(in crate::driver::physical_builder) struct InputMembers(SqlFragment);

/// The members above it, lowered for one execution.
pub(in crate::driver::physical_builder) struct ResultMembers {
    fragment: SqlFragment,
    /// The scales the aggregate's DECIMAL results are rounded to as they
    /// leave it (`decimal_output_scales`).
    decimal_scales: Box<[(usize, i32)]>,
    /// The aggregate's basic stats and its native executor's RU v2
    /// recording: the segment's root is above it.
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
    fragment.sql_error = Default::default();
    fragment.output_check = OutputCheck::default();
    let values = match &mut fragment.inner {
        Some(inner) => inner.input()?.1,
        None => inner::Bindings::default(),
    };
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
        let place = Place::BelowHashAgg;
        let (fragment, route) =
            lower_members(members, child, tasks, place, ctx, state, boundary, route)?;
        Ok((Self(fragment), route))
    }

    pub(in crate::driver::physical_builder) fn ids(&self) -> &str {
        member_ids(&self.0)
    }

    /// Opens the native input and the members over it. The native HashAgg
    /// they feed runs `workers` (`native_hash_agg_workers`): the chunks it
    /// takes of its child's rows are held beside the members' own.
    pub(in crate::driver::physical_builder) fn open(
        &mut self,
        workers: Option<(usize, usize)>,
    ) -> Result<OpenInput, ExecError> {
        let top = self.0.meta.clone();
        let (members, _) = open_members(
            &mut self.0,
            |child| child.open(),
            |chunks| {
                // The rows it reads into, and a serial one's spill chunk; a
                // parallel one's partial workers', of no capacity
                // (`hash_agg_chunks`).
                let (rows, count) = match workers {
                    None => (top.init_cap(), 2),
                    Some((partial, _)) => (0, partial),
                };
                (0..count).fold(chunks, |chunks, _| {
                    chunks.holding_typed(&top, top.ret_field_types().to_vec(), rows)
                })
            },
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
        let members = Self {
            fragment,
            decimal_scales,
            stats: stats.clone(),
            meter: ruv2::Ruv2NextCache::new("*aggregate.HashAggExec", ctx.ruv2_metrics()),
        };
        Ok((members, route.segment(stats)))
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
        let aggregate = Arc::new(MemberMeter {
            cache: self.meter.clone(),
            above: members.meters.first().cloned(),
            inputs: (0..fragment.tasks).map(|_| Default::default()).collect(),
            parent: Default::default(),
            charge: opening.charge.clone(),
            stats: self.stats.clone(),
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
                decimal_scales: self.decimal_scales.clone(),
                memory: opening.memory,
                meter: aggregate.clone(),
            }),
        );
        Ok(OpenResult {
            members,
            aggregate,
            delivered: opening.delivered,
            charge: opening.charge,
            ended: false,
            held: HeldError::default(),
        })
    }

    /// The root's Next: fills `req` with the rows of the pages `take` takes
    /// of the run, at most the rows it is given, while the aggregate's own
    /// input counts toward the meter it is given.
    pub(in crate::driver::physical_builder) fn next(
        &self,
        open: &mut OpenResult,
        req: &mut Chunk,
        mut take: impl FnMut(
            NonZeroUsize,
            Option<Arc<ruv2::NextIoAcc>>,
        ) -> Result<Option<Arc<RecordBatch>>, ExecError>,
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
        open.members.begin_next(next_io);
        fragment
            .statement
            .check()
            .map_err(|error| ExecError::Mysql(error.to_mysql_error()))?;
        // The aggregate's pages are smaller than the chunks of the native
        // executors: the writer fills its chunk across them.
        while let Some(demand) = NonZeroUsize::new(limit.saturating_sub(req.num_rows())) {
            let input = open.aggregate.inputs[0].lock().unwrap().clone();
            let reported = ctx.warning_count();
            let page = match take(demand, Some(input)) {
                Ok(Some(page)) => page,
                Ok(None) => break,
                Err(error) => {
                    // The aggregate read its whole input before its first row.
                    let (rows, statement) = (req.num_rows(), &fragment.statement);
                    open.held
                        .hold(error, rows, reported, false, statement, ctx)?;
                    break;
                }
            };
            let page = RetainedSqlPage::new(page, &fragment.statement, &open.delivered)?;
            write_page(
                &page.batch,
                0..page.batch.num_rows(),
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

/// One opening of the members on one side of the aggregate. It is released,
/// or dropped, once the aggregate's run has joined.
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
    /// The bytes of the chunk the native HashAgg reads its child into, and
    /// the tracker charged for them.
    chunk: i64,
    chunk_tracker: Option<Arc<tidb_memory::Tracker>>,
}

/// [`ResultMembers`] open.
pub(in crate::driver::physical_builder) struct OpenResult {
    pub(in crate::driver::physical_builder) members: OpenMembers,
    /// The aggregate's own: its input is its child's rows.
    aggregate: Arc<MemberMeter>,
    // The delivered pages' owner: the top Projection's outputs.
    delivered: Arc<ProjectionOutputMemory>,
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

    /// Charges `tracker`, the aggregate's, for the chunk the native HashAgg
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
        let page = input.page().dense_part();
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
