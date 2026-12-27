//! Resources of one worker and the values of one opening of an inner plan.
//! The callback runs on the worker after a cache miss or a lookup task. No
//! borrowed outer row or mutable host binding reaches a BP step.

use super::*;
use tiforth_functions::scalar::Scalar;

/// A supplied child belongs to this round and arrives opened: an index
/// join's inner worker builds and opens a reader for each lookup task
/// (#36). The round does not open it again but closes and releases it. A
/// retained child belongs to the worker, is opened by each round and closed
/// between rounds.
pub(in crate::driver::physical_builder) enum Child {
    Fresh(Box<dyn Executor>),
    Retained,
}

#[derive(Default)]
pub(in crate::driver::physical_builder) struct Bindings {
    pub(in crate::driver::physical_builder) parameters: Vec<Scalar<'static>>,
    pub(in crate::driver::physical_builder) correlated: Vec<Scalar<'static>>,
}

pub(in crate::driver::physical_builder) type Provide =
    Box<dyn FnMut() -> Result<(Child, Bindings), ExecError> + Send>;

pub(in crate::driver::physical_builder) struct Worker {
    provide: Provide,
    rounds: ReopenRounds,
    scoped_child: bool,
    pub(super) fresh: bool,
    pub(super) opened: bool,
}

#[cfg(test)]
thread_local! {
    // Count actual initializations on the thread calling open.
    static PROGRAMS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEMPLATES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static INSTANCES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The program of one member was compiled.
#[cfg(test)]
pub(super) fn count_program() {
    PROGRAMS.set(PROGRAMS.get() + 1);
}

/// An executor that opens repeatedly made its template.
#[cfg(test)]
pub(super) fn count_template() {
    TEMPLATES.set(TEMPLATES.get() + 1);
}

/// Such an executor opened.
#[cfg(test)]
pub(super) fn count_instance() {
    INSTANCES.set(INSTANCES.get() + 1);
}

/// The members' programs compiled.
#[cfg(test)]
pub(in crate::driver::physical_builder) fn program_count() -> usize {
    PROGRAMS.get()
}

/// The templates of executors that open repeatedly, and their I/O lanes.
#[cfg(test)]
pub(in crate::driver::physical_builder) fn build_counts() -> (usize, usize) {
    (TEMPLATES.get(), RUNS.get())
}

/// [`build_counts`], and the openings of such executors.
#[cfg(test)]
pub(in crate::driver::physical_builder) fn lifecycle_counts() -> (usize, usize, usize) {
    let (templates, runs) = build_counts();
    (templates, runs, INSTANCES.get())
}

impl Worker {
    pub(in crate::driver::physical_builder) fn new(provide: Provide) -> Self {
        Self {
            provide,
            rounds: ReopenRounds::default(),
            scoped_child: false,
            fresh: false,
            opened: false,
        }
    }

    pub(super) fn new_scoped(provide: Provide) -> Self {
        Self {
            scoped_child: true,
            ..Self::new(provide)
        }
    }

    pub(in crate::driver::physical_builder) fn input(
        &mut self,
    ) -> Result<(Child, Bindings), ExecError> {
        self.rounds.check()?;
        (self.provide)()
    }

    pub(in crate::driver::physical_builder) fn begin(
        &mut self,
        statement: &crate::StatementMemory,
        options: host_run::RunOptions,
    ) -> Result<(StatementRound, host_run::RunHost), ExecError> {
        if self.scoped_child {
            self.rounds.begin_scoped(statement, options)
        } else {
            self.rounds.begin(statement, options)
        }
    }

    pub(in crate::driver::physical_builder) fn wait(&self) -> Result<(), ExecError> {
        self.rounds.wait()
    }
}

/// Lazily retain one I/O lane for an executor that opens repeatedly.
#[derive(Default)]
pub(in crate::driver::physical_builder) struct ReopenRounds {
    run: Option<host_run::StatementRun>,
}

impl ReopenRounds {
    pub(in crate::driver::physical_builder) fn check(&self) -> Result<(), ExecError> {
        self.run
            .as_ref()
            .map_or(Ok(()), host_run::StatementRun::check)
    }

    pub(in crate::driver::physical_builder) fn begin(
        &mut self,
        statement: &crate::StatementMemory,
        options: host_run::RunOptions,
    ) -> Result<(StatementRound, host_run::RunHost), ExecError> {
        self.worker_run().begin(statement, options)
    }

    pub(in crate::driver::physical_builder) fn begin_scoped(
        &mut self,
        statement: &crate::StatementMemory,
        options: host_run::RunOptions,
    ) -> Result<(StatementRound, host_run::RunHost), ExecError> {
        self.worker_run().begin_scoped(statement, options)
    }

    fn worker_run(&mut self) -> &mut host_run::StatementRun {
        self.run.get_or_insert_with(|| {
            #[cfg(test)]
            RUNS.set(RUNS.get() + 1);
            host_run::StatementRun::new()
        })
    }

    pub(in crate::driver::physical_builder) fn wait(&self) -> Result<(), ExecError> {
        self.run
            .as_ref()
            .map_or(Ok(()), host_run::StatementRun::wait)
    }
}

/// Whose bytes each member's pages and chunks are, one entry per stage, from
/// the lowest up. A statement retains every attached tracker, even after a
/// refund: a worker keeps these for all its rounds, and never uses another
/// worker's tracker with the same id.
#[derive(Clone)]
pub(super) struct Charges {
    /// What the stage's pages are allocated from.
    pub(super) memory: Vec<HostMemory>,
    /// The stage's own charge, `max(floor, live)` on its tracker: a
    /// Projection's, its pages, those of the members below it over the
    /// native input, and (with no Selection lowest) the child chunk being
    /// live bytes of it; and that of a Selection above another member.
    pub(super) floors: Vec<Option<Arc<ChargeFloor>>>,
    /// The native child chunk's tracker: the lowest Selection's, or, with
    /// no Projection, the lowest member's; `None` where the chunk is live
    /// bytes of the first Projection's charge.
    pub(super) chunk: Option<Arc<tidb_memory::Tracker>>,
}

impl Charges {
    fn bind(binding: &Binding, statement: &crate::StatementMemory) -> Result<Self, ExecError> {
        let stages = &binding.stages;
        let floors: Vec<_> = stages
            .iter()
            .enumerate()
            .map(|(at, stage)| {
                (stage.is_projection() || (stage.is_selection() && at > 0))
                    .then(|| ChargeFloor::new(statement.operator_tracker(i64::from(stage.id))))
            })
            .collect();
        let first_projection = binding.first_projection();
        let memory = (0..stages.len())
            .map(|at| {
                // A member with no charge of its own: over the native input
                // its pages are the first Projection's, over another
                // member's output that one's.
                let floor = floors[at].as_ref().or_else(|| match first_projection {
                    Some(first) if at < first => floors[first].as_ref(),
                    _ => floors[..at].iter().rev().find_map(Option::as_ref),
                });
                match floor {
                    Some(floor) => {
                        tidb_tiforth_statement::bind_page_floor(statement, floor.clone())
                    }
                    None => tidb_tiforth_statement::bind_page(statement),
                }
                .map_err(|e| diagnostic(statement, e))
            })
            .collect::<Result<_, _>>()?;
        let chunk = stages
            .first()
            .filter(|lowest| lowest.is_selection() || first_projection.is_none())
            .map(|lowest| statement.operator_tracker(i64::from(lowest.id)));
        Ok(Self {
            memory,
            floors,
            chunk,
        })
    }
}

/// The fields of a fragment's native input, as its members were compiled
/// over them.
pub(super) struct InputFields(Vec<(String, tiforth_types::SqlType, bool)>);

impl InputFields {
    pub(super) fn of(input: LogicalSchema<'_>) -> Self {
        let fields = input.fields().iter();
        Self(
            fields
                .map(|f| (f.name.to_owned(), f.sql_type, f.nullable))
                .collect(),
        )
    }

    /// Whether they are the fields of `input`.
    pub(super) fn matches(&self, input: LogicalSchema<'_>) -> bool {
        let fields = input.fields().iter();
        self.0
            .iter()
            .map(|(name, ty, nullable)| (name.as_str(), *ty, *nullable))
            .eq(fields.map(|f| (f.name, f.sql_type, f.nullable)))
    }
}

/// What a fragment's executor keeps for all its openings: its members, each
/// compiled over the output of the one below it, their charges, and what
/// their configuration and their input's pages do not take from an opening.
pub(super) struct Template {
    operators: Vec<Operator>,
    pub(super) charges: Charges,
    /// Of the native input's pages.
    pub(super) schema: SchemaRef,
    /// `Binding::own_columns`.
    pub(super) own_columns: Option<Vec<Vec<usize>>>,
    /// The statement and the reporter of its conditions.
    config: ExpressionConfig,
    input: InputFields,
}

enum Operator {
    Selection(Arc<selection_pipe::SelectionPlan>),
    Limit {
        offset: u64,
        count: u64,
        columns: LimitColumns,
    },
    Projection(ProjectionPlan),
    Shuffle,
}

/// One opening's instance of a member's operator.
pub(super) enum StagePipe {
    Selection(selection_pipe::SelectionPipe),
    Limit(Arc<tiforth_operator::limit::Limit>, LimitColumns),
    Projection(Projection<TiForthTypes>),
    Shuffle,
}

impl Template {
    /// The template of `binding` over its child's `input`. Each opening's
    /// conditions go to `report`.
    pub(super) fn compile(
        binding: &Binding,
        input: LogicalSchema<'_>,
        statement: &crate::StatementMemory,
        report: impl Fn(usize, ConditionLevel, RenderedCondition<'_>) -> Result<(), KernelError>
            + Send
            + Sync
            + 'static,
    ) -> Result<Self, ExecError> {
        let charges = Charges::bind(binding, statement)?;
        let operators = binding
            .stages
            .iter()
            .enumerate()
            .map(|(at, stage)| {
                Ok(match &stage.operator {
                    StageOperator::Projection(projection) => Operator::Projection(
                        binding.projection_program(at, projection, input)?.clone(),
                    ),
                    StageOperator::Selection(selection) => Operator::Selection(
                        binding.selection_program(at, selection, input)?.clone(),
                    ),
                    StageOperator::Limit {
                        offset,
                        count,
                        columns,
                    } => Operator::Limit {
                        offset: *offset,
                        count: *count,
                        columns: columns.clone(),
                    },
                    StageOperator::Shuffle => Operator::Shuffle,
                })
            })
            .collect::<Result<_, String>>()
            .map_err(|e| diagnostic(statement, e))?;
        Ok(Self {
            operators,
            charges,
            schema: page_schema(input),
            own_columns: binding.own_columns(input.fields().len()),
            config: reporting(
                ExpressionConfig::default().context(binding.statement_policy.0.clone()),
                &binding.statement_policy.1,
                report,
            ),
            input: InputFields::of(input),
        })
    }

    /// The operators of an opening of `tasks` tasks, from the lowest up.
    pub(super) fn pipes(&self, tasks: usize) -> impl Iterator<Item = StagePipe> + '_ {
        let members = self.operators.iter().zip(&self.charges.memory);
        members.map(move |(operator, memory)| match operator {
            Operator::Selection(plan) => StagePipe::Selection(
                selection_pipe::SelectionPipe::from_bound(plan.clone(), memory.clone(), tasks),
            ),
            Operator::Limit {
                offset,
                count,
                columns,
            } => StagePipe::Limit(
                Arc::new(tiforth_operator::limit::Limit::new(*offset, *count)),
                columns.clone(),
            ),
            Operator::Projection(plan) => {
                StagePipe::Projection(Projection::from_bound(plan, memory.clone(), 0))
            }
            Operator::Shuffle => StagePipe::Shuffle,
        })
    }

    /// Their configuration, reading `values`.
    pub(super) fn config(&self, values: Bindings) -> ExpressionConfig {
        self.config
            .clone()
            .bindings(values.parameters, values.correlated)
    }

    pub(super) fn check_input(&self, input: LogicalSchema<'_>) -> Result<(), ExecError> {
        if !self.input.matches(input) {
            return Err(ExecError::internal(
                "TiForth inner child changed its bound fields",
            ));
        }
        Ok(())
    }
}

impl Binding {
    /// The fragment reopened over its retained child, each round reading
    /// this execution's `parameters`; its conversions count in `boundary`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::driver::physical_builder) fn retained_executor(
        self,
        reader: Box<dyn Executor>,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
        parameters: Vec<Scalar<'static>>,
        boundary: &Arc<Boundary>,
    ) -> Box<dyn Executor> {
        let mut fragment = self.fragment(reader, meta, statement, reader_id, operator_id, 1);
        fragment.cte_delta = true;
        fragment.boundary = boundary.clone();
        fragment.inner = Some(Box::new(Worker::new(Box::new(move || {
            Ok((
                Child::Retained,
                Bindings {
                    parameters: parameters.clone(),
                    correlated: Vec::new(),
                },
            ))
        }))));
        Box::new(fragment)
    }

    /// Test providers can supply different children and bindings each round.
    #[cfg(test)]
    pub(in crate::driver::physical_builder) fn reopenable_executor(
        self,
        retained: Option<Box<dyn Executor>>,
        provide: Provide,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
    ) -> Box<dyn Executor> {
        let mut fragment = self.with_child(retained, meta, statement, reader_id, operator_id, 1);
        fragment.inner = Some(Box::new(Worker::new(provide)));
        Box::new(fragment)
    }
}

/// The chain of Selections and Projections directly over an index join's
/// per-task inner reader, run as one fragment per inner worker (#36): the
/// segment the cut made over the inner plan's reader (#refine:#189). Each
/// worker lowers its binding once; every task's reader has the schema the
/// plan gives it (`build_reader` builds each task's reader, a pruned
/// partition's TableDual too, with that schema), and each task checks its
/// reader's fields against the template (`Template::check_input`).
#[derive(Clone)]
pub(in crate::driver::physical_builder) struct IndexJoinShape {
    root: PhysicalPlan,
    /// The members folded into `root`, from the top down.
    folded: Vec<PhysicalPlan>,
    reader: PhysicalPlan,
}

impl IndexJoinShape {
    /// The fragment of `inner`, an index join's inner plan: the segment
    /// rooted on its chain of Selections and Projections over its leaf
    /// reader. `None` when the cut made none.
    pub(in crate::driver::physical_builder) fn of(inner: &PhysicalPlan) -> Option<Self> {
        let mut node = inner;
        loop {
            if let Some(members) = super::super::tiforth_segments::fragment_members(node) {
                let lowest = members.last()?.0;
                let reader = only_child(lowest).ok()?;
                if !is_leaf_reader(reader) {
                    return None;
                }
                return Some(Self {
                    root: node.clone(),
                    folded: members
                        .iter()
                        .skip(1)
                        .map(|(plan, _)| (*plan).clone())
                        .collect(),
                    reader: reader.clone(),
                });
            }
            match node {
                PhysicalPlan::Selection(_) | PhysicalPlan::Projection(_) => {
                    node = only_child(node).ok()?;
                }
                _ => return None,
            }
        }
    }

    pub(in crate::driver::physical_builder) fn folded(&self) -> Vec<&PhysicalPlan> {
        self.folded.iter().collect()
    }

    pub(in crate::driver::physical_builder) fn root_id(&self) -> i32 {
        self.root.id()
    }

    pub(in crate::driver::physical_builder) fn reader(&self) -> &PhysicalPlan {
        &self.reader
    }
}

/// A fragment's child by its schema and types alone, what a binding reads
/// of it: the reader a plan gives each index join task, or the HashAgg whose
/// result pipes the fragment's members are.
pub(super) struct PlannedReader(pub(super) ExecutorMeta);

impl Executor for PlannedReader {
    fn open(&mut self) -> Result<(), ExecError> {
        Err(ExecError::internal("a planned reader is not executed"))
    }
    fn next(&mut self, _: &mut Chunk) -> Result<(), ExecError> {
        Err(ExecError::internal("a planned reader is not executed"))
    }
    fn close(&mut self) -> Result<(), ExecError> {
        Ok(())
    }
    fn schema(&self) -> &Schema {
        self.0.schema()
    }
    fn ret_field_types(&self) -> &[FieldType] {
        self.0.ret_field_types()
    }
    fn init_cap(&self) -> usize {
        self.0.init_cap()
    }
    fn max_chunk_size(&self) -> usize {
        self.0.max_chunk_size()
    }
    fn new_chunk(&self) -> Chunk {
        self.0.new_chunk()
    }
}

type Supplied = Arc<Mutex<Option<Box<dyn Executor>>>>;

/// One inner worker's fragment of an [`IndexJoinShape`]: one template,
/// compiled on its first task, and one I/O lane, both kept across its
/// tasks; each task opens a new instance over the task's opened reader and
/// closes it, with the reader, when the task is read to the end.
pub(in crate::driver::physical_builder) struct IndexJoinFragment {
    fragment: Arc<Mutex<SqlFragment>>,
    supplied: Supplied,
    meta: ExecutorMeta,
    root: i32,
    /// The folded members' basic stats, as their native executors'.
    folded_stats: Vec<Arc<super::super::tiforth_route_stats::SegmentStats>>,
    /// The statement's runtime stats, where each task reports the worker
    /// fragment's conversions (`boundary`) on its root.
    runtime_stats: Option<Arc<dyn tidb_execdetails::runtime_stats::ExecutorRuntimeStatsSource>>,
    /// The root's close records, one per task, when a route receipt is
    /// recorded.
    closes: Option<super::super::tiforth_routes::Closes>,
}

impl IndexJoinFragment {
    pub(in crate::driver::physical_builder) fn new(
        shape: &IndexJoinShape,
        ctx: &crate::StmtContext,
        runtime_stats: Option<
            &Arc<dyn tidb_execdetails::runtime_stats::ExecutorRuntimeStatsSource>,
        >,
        closes: Option<super::super::tiforth_routes::Closes>,
    ) -> Result<Self, ExecError> {
        let internal = |error: DriverError| ExecError::internal(error.to_string());
        let members =
            super::super::tiforth_segments::fragment_members(&shape.root).ok_or_else(|| {
                ExecError::internal("a TiForth index join inner fragment has no segment")
            })?;
        let reader = PlannedReader(meta(
            ctx,
            &shape.reader,
            plan_schema(&shape.reader).map_err(internal)?,
        ));
        let (mut binding, meta) =
            fragment_binding(&members, &reader, ctx, |_| 0, Place::Whole).map_err(internal)?;
        let parameters = fragment_parameters(&members, &ctx.statement_memory())?;
        let folded_stats = binding.cover(|id| {
            Some(super::super::tiforth_route_stats::SegmentStats::per_build(
                runtime_stats?,
                id,
            ))
        });
        let supplied = Supplied::default();
        let slot = supplied.clone();
        let mut fragment = binding.with_child(
            None,
            meta.clone(),
            ctx.statement_memory(),
            shape.reader.id(),
            shape.root.id(),
            1,
        );
        fragment.inner = Some(Box::new(Worker::new(Box::new(move || {
            let reader = lock_supplied(&slot)
                .take()
                .ok_or_else(|| ExecError::internal("TiForth index join task has no reader"))?;
            Ok((
                Child::Fresh(reader),
                Bindings {
                    parameters: parameters.clone(),
                    correlated: Vec::new(),
                },
            ))
        }))));
        Ok(Self {
            fragment: Arc::new(Mutex::new(fragment)),
            supplied,
            meta,
            root: shape.root.id(),
            folded_stats,
            runtime_stats: runtime_stats.cloned(),
            closes,
        })
    }

    /// The task's executor over `reader`, opened: an instance of this
    /// worker's template. A refused open closes the reader too.
    pub(in crate::driver::physical_builder) fn task(
        &self,
        reader: Box<dyn Executor>,
    ) -> Result<Box<dyn Executor>, ExecError> {
        *lock_supplied(&self.supplied) = Some(reader);
        let opened = lock_fragment(&self.fragment).open();
        // Refused before the round took it (a failed template or lane).
        if let Some(mut reader) = lock_supplied(&self.supplied).take() {
            let _ = reader.close();
        }
        opened?;
        for stats in &self.folded_stats {
            stats.built();
        }
        let task = Box::new(TaskFragment {
            fragment: self.fragment.clone(),
            meta: self.meta.clone(),
            open: true,
        });
        let boundary = lock_fragment(&self.fragment).boundary.clone();
        let stats = self.folded_stats.iter().cloned().map(Some).fold(
            super::super::tiforth_route_stats::RouteStats::default(),
            super::super::tiforth_route_stats::RouteStats::segment,
        );
        Ok(stats
            .boundary_to(
                self.runtime_stats.clone(),
                self.closes.clone(),
                self.root,
                &boundary,
            )
            .wrap(task))
    }
}

fn lock_supplied(slot: &Supplied) -> std::sync::MutexGuard<'_, Option<Box<dyn Executor>>> {
    slot.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn lock_fragment(fragment: &Mutex<SqlFragment>) -> std::sync::MutexGuard<'_, SqlFragment> {
    fragment
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// One task's use of its worker's fragment. Dropping it unread (a task the
/// join abandons) closes the instance and the reader as its close would.
struct TaskFragment {
    fragment: Arc<Mutex<SqlFragment>>,
    meta: ExecutorMeta,
    open: bool,
}

impl Executor for TaskFragment {
    fn open(&mut self) -> Result<(), ExecError> {
        Err(ExecError::internal(
            "an index join task's inner executor arrives opened",
        ))
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        lock_fragment(&self.fragment).next(req)
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if !std::mem::take(&mut self.open) {
            return Ok(());
        }
        lock_fragment(&self.fragment).close()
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

impl Drop for TaskFragment {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
