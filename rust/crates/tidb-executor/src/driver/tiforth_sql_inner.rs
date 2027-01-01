//! Resources of one worker and the values of one opening of an inner plan.
//! The callback runs on the worker that opens it. No borrowed outer row or
//! mutable host binding reaches a BP step.

use super::*;
use tidb_tiforth_statement::bind_page_reopened;
use tiforth_functions::scalar::Scalar;
use tiforth_operator::max_one_row::{MaxOneRow, MaxOneRowPlan};

#[derive(Default)]
pub(in crate::driver::physical_builder) struct Bindings {
    pub(in crate::driver::physical_builder) parameters: Vec<Scalar<'static>>,
    pub(in crate::driver::physical_builder) correlated: Vec<Scalar<'static>>,
}

pub(in crate::driver::physical_builder) type Provide =
    Box<dyn FnMut() -> Result<Bindings, ExecError> + Send>;

pub(in crate::driver::physical_builder) struct Worker {
    provide: Provide,
    rounds: ReopenRounds,
    scoped_child: bool,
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
            opened: false,
        }
    }

    pub(super) fn new_scoped(provide: Provide) -> Self {
        Self {
            scoped_child: true,
            ..Self::new(provide)
        }
    }

    pub(in crate::driver::physical_builder) fn input(&mut self) -> Result<Bindings, ExecError> {
        self.rounds.check()?;
        (self.provide)()
    }

    /// Before the native child opens, which can send requests: `statement`'s
    /// scope is that of its readers.
    pub(super) fn renew_scope(&self, statement: &crate::StatementMemory) {
        if self.scoped_child {
            statement.renew_coprocessor_worker_scope();
        }
    }

    /// The round of an opening whose child has opened.
    pub(in crate::driver::physical_builder) fn begin(
        &mut self,
        statement: &crate::StatementMemory,
        options: host_run::RunOptions,
    ) -> Result<(StatementRound, host_run::RunHost), ExecError> {
        if self.scoped_child {
            self.rounds.begin_renewed(statement, options)
        } else {
            self.rounds.begin(statement, options)
        }
    }

    pub(in crate::driver::physical_builder) fn wait(&self) -> Result<(), ExecError> {
        self.rounds.wait()
    }
}

/// Lazily retain the I/O lanes of an executor that opens repeatedly.
pub(in crate::driver::physical_builder) struct ReopenRounds {
    run: Option<host_run::StatementRun>,
    lanes: usize,
}

impl Default for ReopenRounds {
    fn default() -> Self {
        Self::with_lanes(1)
    }
}

impl ReopenRounds {
    /// For a run that reads as many children at once.
    pub(in crate::driver::physical_builder) fn with_lanes(lanes: usize) -> Self {
        Self { run: None, lanes }
    }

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

    pub(in crate::driver::physical_builder) fn begin_renewed(
        &mut self,
        statement: &crate::StatementMemory,
        options: host_run::RunOptions,
    ) -> Result<(StatementRound, host_run::RunHost), ExecError> {
        self.worker_run().begin_renewed(statement, options)
    }

    fn worker_run(&mut self) -> &mut host_run::StatementRun {
        let lanes = self.lanes;
        self.run.get_or_insert_with(|| {
            #[cfg(test)]
            RUNS.set(RUNS.get() + 1);
            host_run::StatementRun::new(lanes)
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
    /// The chunk's charge on that tracker, where the fragment opens again.
    pub(super) chunk_floor: Option<Arc<ChargeFloor>>,
    /// #refine:#390.
    pub(super) accounts: Vec<Arc<super::tiforth_sql_push::simple::Account>>,
}

impl Charges {
    /// `reserve`: that of a fragment that opens again and again.
    fn bind(
        binding: &Binding,
        statement: &crate::StatementMemory,
        reserve: Option<&Arc<ReopenReserve>>,
    ) -> Result<Self, ExecError> {
        let stages = &binding.stages;
        let charge = |tracker| match reserve {
            Some(reserve) => ChargeFloor::reopened(statement, tracker, reserve),
            None => ChargeFloor::new(tracker),
        };
        let floors: Vec<_> = stages
            .iter()
            .enumerate()
            .map(|(at, stage)| {
                (stage.is_projection() || (stage.holds_input() && at > 0))
                    .then(|| charge(statement.operator_tracker(i64::from(stage.id))))
            })
            .collect();
        let first_projection = binding.first_projection();
        let mut pages = None;
        let mut accounts = Vec::new();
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
                    None => match reserve {
                        Some(reserve) => Ok(pages
                            .get_or_insert_with(|| bind_page_reopened(statement, None, reserve))
                            .clone()),
                        None => tidb_tiforth_statement::bind_page(statement),
                    },
                }
                .map_err(|e| diagnostic(statement, e))
                .map(|charged| {
                    let tracker = || statement.operator_tracker(i64::from(stages[at].id));
                    let (memory, account) =
                        super::tiforth_sql_push::simple::memory(statement, charged, tracker);
                    accounts.extend(account);
                    memory
                })
            })
            .collect::<Result<_, _>>()?;
        let chunk: Option<Arc<_>> = stages
            .first()
            .filter(|lowest| lowest.holds_input() || first_projection.is_none())
            .map(|lowest| statement.operator_tracker(i64::from(lowest.id)));
        Ok(Self {
            chunk_floor: chunk.clone().filter(|_| reserve.is_some()).map(charge),
            memory,
            floors,
            chunk,
            accounts,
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
    /// `Binding::demands`.
    pub(super) demands: Vec<Option<usize>>,
    /// Of each stage above a member with an output of its own, the bytes of
    /// the chunk its native executor takes of that one's rows
    /// (`Binding::below`), and then of the one above the top member.
    pub(super) chunk_bytes: Vec<i64>,
    /// The statement and the reporter of its conditions.
    config: ExpressionConfig,
}

/// The bytes of a new chunk of the rows of an executor of `meta`.
fn chunk_bytes(meta: &ExecutorMeta) -> i64 {
    meta.new_first_chunk().memory_usage()
}

enum Operator {
    Selection(Arc<selection_pipe::SelectionPlan>),
    Limit {
        offset: u64,
        count: u64,
        columns: LimitColumns,
    },
    MaxOneRow(MaxOneRowPlan),
    Projection(ProjectionPlan),
    /// Over pages of this schema.
    Expand(Arc<expand::BoundExpand>, SchemaRef),
    Shuffle,
}

/// A MaxOneRow whose run can have fewer tasks than its pipes were made for
/// ([`Self::on_tasks`]): it hands up its row once all of them have ended.
pub(super) struct OneRow {
    plan: MaxOneRowPlan,
    planned: usize,
    tasks: Arc<OnceLock<usize>>,
    row: OnceLock<MaxOneRow>,
}

impl OneRow {
    fn new(plan: &MaxOneRowPlan, tasks: usize) -> Self {
        Self {
            plan: plan.clone(),
            planned: tasks,
            tasks: Arc::default(),
            row: OnceLock::new(),
        }
    }

    /// Where its run says how many tasks it has, before it starts.
    pub(super) fn on_tasks(&self) -> Arc<OnceLock<usize>> {
        self.tasks.clone()
    }

    fn row(&self) -> &MaxOneRow {
        self.row.get_or_init(|| {
            let tasks = self.tasks.get().copied().unwrap_or(self.planned);
            MaxOneRow::from_bound(&self.plan, tasks)
        })
    }
}

impl PipeOperator<TiForthTypes> for OneRow {
    fn name(&self) -> &str {
        PipeOperator::<TiForthTypes>::name(self.row())
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.row().pipe(ctx, task, input)
    }

    fn has_drain(&self) -> bool {
        true
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.row().drain(ctx, task)
    }
}

/// One opening's instance of a member's operator.
pub(super) enum StagePipe {
    Selection(selection_pipe::SelectionPipe),
    Limit(Arc<tiforth_operator::limit::Limit>, LimitColumns),
    MaxOneRow(OneRow),
    Projection(Projection<TiForthTypes>),
    Expand(Result<tiforth_operator::expand::Expand, String>),
    Shuffle,
}

impl Template {
    /// The template of `binding` over its child's `input`. Each opening's
    /// conditions go to `report`. `meta`: of its top member. `reserve`: as in
    /// [`Charges::bind`].
    pub(super) fn compile(
        binding: &Binding,
        input: LogicalSchema<'_>,
        meta: &ExecutorMeta,
        statement: &crate::StatementMemory,
        reserve: Option<&Arc<ReopenReserve>>,
        report: impl Fn(usize, ConditionLevel, RenderedCondition<'_>) -> Result<(), KernelError>
            + Send
            + Sync
            + 'static,
    ) -> Result<Self, ExecError> {
        let charges = Charges::bind(binding, statement, reserve)?;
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
                    StageOperator::MaxOneRow => {
                        let plan = binding.over_input(at, input, |input| {
                            MaxOneRowPlan::compile(&page_schema(input))
                        })?;
                        Operator::MaxOneRow(plan)
                    }
                    StageOperator::Expand(bound) => {
                        let read = binding
                            .over_input(at, input, |input| Ok::<_, String>(page_schema(input)))?;
                        Operator::Expand(bound.clone(), read)
                    }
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
            demands: binding.demands(),
            chunk_bytes: (0..binding.stages.len())
                .map(|at| {
                    binding
                        .below(at)
                        .map_or(0, |below| chunk_bytes(&below.meta))
                })
                .chain([chunk_bytes(meta)])
                .collect(),
            config: reporting(
                ExpressionConfig::default().context(binding.statement_policy.0.clone()),
                &binding.statement_policy.1,
                report,
            ),
        })
    }

    /// Of the chunk that the native executor above its top member takes.
    pub(super) fn top_chunk_bytes(&self) -> i64 {
        self.chunk_bytes[self.operators.len()]
    }

    /// The Limits of an opening, whose tasks share their counts: of each
    /// member from the lowest up, its own.
    pub(super) fn limits(&self) -> Vec<Option<Arc<tiforth_operator::limit::Limit>>> {
        let limit = |operator: &Operator| match operator {
            Operator::Limit { offset, count, .. } => {
                let limit = tiforth_operator::limit::Limit::new(*offset, *count);
                Some(Arc::new(limit))
            }
            _ => None,
        };
        self.operators.iter().map(limit).collect()
    }

    /// The operators of an opening of `tasks` tasks with these `limits`, from
    /// the lowest up.
    pub(super) fn pipes<'a>(
        &'a self,
        tasks: usize,
        limits: &'a [Option<Arc<tiforth_operator::limit::Limit>>],
    ) -> impl Iterator<Item = StagePipe> + 'a {
        let members = self.operators.iter().zip(&self.charges.memory).zip(limits);
        members.map(move |((operator, memory), limit)| match operator {
            Operator::Selection(plan) => StagePipe::Selection(
                selection_pipe::SelectionPipe::from_bound(plan.clone(), memory.clone(), tasks),
            ),
            Operator::Limit { columns, .. } => {
                let limit = limit.clone().expect("the Limit of a Limit member");
                StagePipe::Limit(limit, columns.clone())
            }
            Operator::MaxOneRow(plan) => StagePipe::MaxOneRow(OneRow::new(plan, tasks)),
            Operator::Projection(plan) => {
                StagePipe::Projection(Projection::from_bound(plan, memory.clone(), 0))
            }
            Operator::Expand(bound, read) => StagePipe::Expand(bound.pipe(read, tasks)),
            Operator::Shuffle => StagePipe::Shuffle,
        })
    }

    /// Their configuration, reading `values`.
    pub(super) fn config(&self, values: Bindings) -> ExpressionConfig {
        self.config
            .clone()
            .bindings(values.parameters, values.correlated)
    }
}

impl Binding {
    /// Test providers can supply different bindings each round.
    #[cfg(test)]
    pub(in crate::driver::physical_builder) fn reopenable_executor(
        self,
        child: Box<dyn Executor>,
        provide: Provide,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
    ) -> Box<dyn Executor> {
        let mut fragment = self.with_child(child, meta, statement, reader_id, operator_id, 1);
        fragment.inner = Some(Box::new(Worker::new(provide)));
        Box::new(fragment)
    }
}

/// A fragment's child by its schema and types alone, what a binding reads
/// of it: the aggregate whose result pipes the fragment's members are.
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
