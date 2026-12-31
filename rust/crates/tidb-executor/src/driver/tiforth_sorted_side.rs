//! A side of a MergeJoin in the workers of a Shuffle (#refine:#207). Its rows
//! are the Sort's, which reads the side to its end and splits them among the
//! join's tasks, as the Shuffle its data source among its workers.

use super::*;
use crate::driver::physical_builder::tiforth_sql_projection::members::SideRead;
use broken_pipeline::{Pipeline, PipelineChannel, SharedPipeOp, SharedSourceOp, TaskContext};
use tidb_memory::Tracker;
use tiforth_operator::merge_join::MergeJoinSplit;
use tiforth_pipeline::push::Breaker;

/// It, lowered for one execution.
pub(in crate::driver::physical_builder) struct SortedSide {
    /// The Sort's plan id.
    id: i32,
    bound: product::BoundStage,
    /// The tasks that read its input.
    tasks: NonZeroUsize,
    /// Below the Sort: the Shuffle's receiver, and members of the segment
    /// that its data source is.
    input: InputMembers,
    /// Between the Sort and the join.
    result: MiddleMembers,
    /// The Sort's, and of the chunks it and the join read their children
    /// into, for all openings.
    trackers: Option<[Arc<Tracker>; 3]>,
    open: Option<OpenSorted>,
    needs_close: bool,
}

struct OpenSorted {
    memory: HostMemory,
    // The pages go before the files they were written to.
    input: OpenInput,
    result: OpenMiddle,
    spill: Option<tiforth_sort::SortSpill>,
}

/// One opening of it, for the run's producer.
pub(in crate::driver::physical_builder) struct SortedFeed {
    pub(in crate::driver::physical_builder) sort: SideSort,
    /// From the Sort to the join.
    pub(in crate::driver::physical_builder) pipes: Vec<SharedPipeOp<TiForthTypes>>,
    pub(in crate::driver::physical_builder) failure: MemberFailure,
}

/// The pipeline into the Sort.
pub(in crate::driver::physical_builder) struct SideSort {
    breaker: Breaker<TiForthTypes>,
    tasks: usize,
}

impl SideSort {
    /// Runs it over `source`. Returns the sorted rows, a stream for each task
    /// of the join.
    pub(in crate::driver::physical_builder) async fn run(
        self,
        source: SharedSourceOp<TiForthTypes>,
        host: &RunHost,
        context: &Arc<TaskContext<TiForthTypes>>,
    ) -> Result<SharedSourceOp<TiForthTypes>, ArrowError> {
        let Breaker { pipes, sink } = self.breaker;
        let channel = PipelineChannel::new(source, pipes);
        let pipeline = Pipeline::new("join side sort", vec![channel], sink);
        let sorted = host.run(&pipeline, self.tasks, context).await?;
        sorted.ok_or_else(|| ArrowError::ComputeError("a Sort has no result".into()))
    }
}

impl SortedSide {
    /// The Sort `stage` below the join `join`, over `members`, the top one
    /// first, over `child`, the input edge `edge` of the route. The join
    /// reads pages of `pages`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::driver::physical_builder) fn lower(
        join: &PhysicalPlan,
        stage: &SegmentStage<'_>,
        members: &[FragmentMember<'_>],
        child: Box<dyn Executor>,
        edge: u32,
        pages: &SchemaRef,
        ctx: &crate::StmtContext,
        state: &BuildState,
        boundary: &Arc<tiforth_route_stats::Boundary>,
        route: tiforth_route_stats::RouteStats,
    ) -> Result<(Self, tiforth_route_stats::RouteStats), DriverError> {
        let (plan, planned) = (stage.plan, stage.planned);
        let binding = stage.bind(ctx)?;
        let tasks = planned.input_tasks();
        let (input, route) =
            InputMembers::lower(members, child, tasks, ctx, state, boundary, route)?;
        let own = meta(
            ctx,
            plan,
            super::super::tiforth_segments::executor_schema(plan)?,
        );
        let sorted = AggregateResult::new(plan, join, own, binding.decimals, ctx, state);
        // Go's MergeJoin takes the chunk it reads its child into.
        let held = (1, ChunkCap::Child);
        let lanes = planned.result_tasks();
        let (result, route) =
            MiddleMembers::lower(&[], sorted, lanes, pages, held, ctx, state, boundary, route)?;
        let side = Self {
            id: plan.id(),
            bound: binding.bound,
            tasks,
            input: input.on_edge(edge),
            result,
            trackers: None,
            open: None,
            needs_close: false,
        };
        Ok((side, route))
    }

    /// Splits its rows as the join does.
    pub(in crate::driver::physical_builder) fn split_for(
        self,
        split: &MergeJoinSplit,
    ) -> Result<Self, OrderingError> {
        let product::BoundStage::Sort(sort) = self.bound else {
            return Err(OrderingError::Protocol("a side of a join is not sorted"));
        };
        let bound = product::BoundStage::Sort(sort.split_for(split)?);
        Ok(Self { bound, ..self })
    }

    /// The spill of an opening of both sides of a join. As the native Sorts',
    /// it starts before their children open.
    pub(in crate::driver::physical_builder) fn spills(
        sides: [&Self; 2],
        statement: &crate::StatementMemory,
    ) -> [Option<tiforth_sort::SortSpill>; 2] {
        if !statement.tmp_storage_on_oom() {
            return [None, None];
        }
        let sides = sides.map(|side| {
            let outputs = match &side.bound {
                product::BoundStage::Sort(sort) => sort.tasks().1,
                _ => NonZeroUsize::MIN,
            };
            (side.id, (side.tasks, outputs))
        });
        tiforth_sort::SortSpill::of_sides(statement, sides).map(Some)
    }

    /// Opens its native input.
    pub(in crate::driver::physical_builder) fn open(
        &mut self,
        statement: &crate::StatementMemory,
        join: i32,
        spill: Option<tiforth_sort::SortSpill>,
    ) -> Result<(), ExecError> {
        let [own, reads, joined] = self.trackers.get_or_insert_with(|| {
            [self.id, self.id, join].map(|id| statement.operator_tracker(i64::from(id)))
        });
        let memory = tidb_tiforth_statement::bind_page_on(statement, own.clone())
            .map_err(|error| diagnostic(statement, error))?;
        self.needs_close = true;
        let mut input = self.input.open(held_chunks(StageKind::Sort, None))?;
        input.charge_chunk(ChunkCharge::on(reads, None));
        let mut result = self.result.open(&memory)?;
        result.input.charge_chunk(ChunkCharge::on(joined, None));
        self.open = Some(OpenSorted {
            memory,
            input,
            result,
            spill,
        });
        Ok(())
    }

    /// The run of this opening starts.
    pub(in crate::driver::physical_builder) fn begin(&mut self) {
        if let Some(open) = &mut self.open {
            let below = open.result.begin_next(InputMeter::uncounted());
            open.input.members.begin_next(below);
        }
    }

    /// The native input, as the run reads it.
    pub(in crate::driver::physical_builder) fn read(&self) -> Result<SideRead, ExecError> {
        match &self.open {
            Some(open) => Ok(open.input.side_read()),
            None => Err(ExecError::internal("a sorted side of a join is not open")),
        }
    }

    /// What the run takes of this opening.
    pub(in crate::driver::physical_builder) fn feed(
        &mut self,
        statement: &crate::StatementMemory,
    ) -> Result<SortedFeed, ExecError> {
        let open = self
            .open
            .as_mut()
            .ok_or_else(|| ExecError::internal("a sorted side of a join is not open"))?;
        let run = product::StageRun {
            bound: &self.bound,
            tasks: self.tasks,
            input: open.input.members.take_pipes(),
            limits: Vec::new(),
            memory: open.memory.clone(),
            spill: None,
            sort_spill: (open.spill.as_ref()).map(tiforth_sort::SortSpill::of_stage),
            proof: Arc::default(),
        };
        let planned = RunTasks::Planned;
        let stages = product::stages(vec![run], Vec::new(), Vec::new(), planned, statement)
            .map_err(|error| diagnostic(statement, error))?;
        let (mut breakers, _) = stages.serial();
        let breaker = breakers
            .pop()
            .ok_or_else(|| ExecError::internal("a sorted side of a join has no Sort"))?;
        Ok(SortedFeed {
            sort: SideSort {
                breaker,
                tasks: self.tasks.get(),
            },
            pipes: open.result.input.members.take_pipes(),
            failure: open.input.members.failure(),
        })
    }

    /// Closes it once its run has joined.
    pub(in crate::driver::physical_builder) fn close(&mut self) -> Result<(), ExecError> {
        if let Some(mut open) = self.open.take() {
            open.input.members.end();
            open.result.input.members.end();
            let spill = open.spill.take();
            drop(open);
            if let (Some(spill), Some([own, ..])) = (spill, &self.trackers) {
                spill.close(self.id, own);
            }
        }
        if std::mem::take(&mut self.needs_close) {
            self.input.close()?;
        }
        Ok(())
    }
}
