//! Resources of one worker and the values of one opening of an inner plan.
//! The callback runs on the worker after a cache miss or a lookup task. No
//! borrowed outer row or mutable host binding reaches a BP step.

use super::*;
use tiforth_functions::scalar::Scalar;

/// A supplied child belongs to this round. A retained child belongs to
/// the worker and is closed between rounds.
pub(in crate::driver::physical_builder) enum Child {
    #[cfg_attr(not(test), expect(dead_code, reason = "#36 supplies a new reader for each batch"))]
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

/// The execution state is never put back into a template. Other inner
/// operators supply their own instance type and share the same worker.
pub(in crate::driver::physical_builder) trait Template {
    type Instance;
    fn instance(&self, values: Bindings) -> Self::Instance;
}

pub(in crate::driver::physical_builder) struct Worker<T> {
    provide: Provide,
    template: Option<Result<T, ExecError>>,
    rounds: ReopenRounds,
    scoped_child: bool,
    pub(super) fresh: bool,
    pub(super) opened: bool,
}

#[cfg(test)]
thread_local! {
    // Count actual initializations on the thread calling open.
    static COMPILES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static INSTANCES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(in crate::driver::physical_builder) fn build_counts() -> (usize, usize) {
    (COMPILES.get(), RUNS.get())
}

#[cfg(test)]
pub(in crate::driver::physical_builder) fn lifecycle_counts() -> (usize, usize, usize) {
    let (compiles, runs) = build_counts();
    (compiles, runs, INSTANCES.get())
}

impl<T: Template> Worker<T> {
    pub(in crate::driver::physical_builder) fn new(provide: Provide) -> Self {
        Self {
            provide,
            template: None,
            rounds: ReopenRounds::default(),
            scoped_child: false,
            fresh: false,
            opened: false,
        }
    }

    pub(super) fn new_scoped(provide: Provide) -> Self {
        Self { scoped_child: true, ..Self::new(provide) }
    }

    pub(in crate::driver::physical_builder) fn input(
        &mut self,
    ) -> Result<(Child, Bindings), ExecError> {
        if let Some(Err(error)) = &self.template {
            return Err(error.clone());
        }
        self.rounds.check()?;
        (self.provide)()
    }

    pub(in crate::driver::physical_builder) fn compile(
        &mut self,
        build: impl FnOnce() -> Result<T, ExecError>,
    ) -> Result<&T, ExecError> {
        self.template
            .get_or_insert_with(|| {
                #[cfg(test)]
                COMPILES.set(COMPILES.get() + 1);
                build()
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    pub(in crate::driver::physical_builder) fn begin(
        &mut self,
        statement: &crate::StatementMemory,
        id: i32,
        options: host_run::RunOptions,
    ) -> Result<(StatementRound, host_run::RunHost), ExecError> {
        if self.scoped_child {
            self.rounds.begin_scoped(statement, id, options)
        } else {
            self.rounds.begin(statement, id, options)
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
        self.run.as_ref().map_or(Ok(()), host_run::StatementRun::check)
    }

    pub(in crate::driver::physical_builder) fn begin(
        &mut self,
        statement: &crate::StatementMemory,
        id: i32,
        options: host_run::RunOptions,
    ) -> Result<(StatementRound, host_run::RunHost), ExecError> {
        self.worker_run().begin(statement, id, options)
    }

    pub(in crate::driver::physical_builder) fn begin_scoped(
        &mut self,
        statement: &crate::StatementMemory,
        id: i32,
        options: host_run::RunOptions,
    ) -> Result<(StatementRound, host_run::RunHost), ExecError> {
        self.worker_run().begin_scoped(statement, id, options)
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

pub(super) struct Expressions {
    projection: Option<Projection<ArrowTypes>>,
    selection: Option<Arc<selection_pipe::SelectionPlan>>,
    pub(super) memory: HostMemory,
    // A statement retains every attached tracker, even after a refund.
    // Reuse this worker's tracker, never another worker's with the same id.
    pub(super) chunk: Option<Arc<tidb_memory::Tracker>>,
    pub(super) floor: Option<Arc<ChargeFloor>>,
    fields: Vec<(u64, String, tiforth_types::SqlType, bool)>,
}

#[derive(Default)]
pub(super) struct Pipes {
    pub(super) projection: Option<Projection<ArrowTypes>>,
    pub(super) selection: Option<selection_pipe::SelectionPipe>,
}

impl Template for Expressions {
    type Instance = Pipes;

    fn instance(&self, values: Bindings) -> Pipes {
        #[cfg(test)]
        INSTANCES.set(INSTANCES.get() + 1);
        let projection = self.projection.as_ref().map(|p| {
            p.instance()
                .with_runtime_bindings(values.parameters.clone(), values.correlated.clone())
        });
        let selection = self.selection.as_ref().map(|plan| {
            selection_pipe::SelectionPipe::from_bound(plan.clone(), self.memory.clone(), 1)
                .with_native_source_validity()
                .with_runtime_bindings(values.parameters, values.correlated)
        });
        Pipes {
            projection,
            selection,
        }
    }
}

impl Expressions {
    pub(super) fn compile(
        binding: &Binding,
        input: LogicalSchema<'_>,
        memory: &HostMemory,
        floor: Option<Arc<ChargeFloor>>,
        statement: &crate::StatementMemory,
        operator_id: i32,
    ) -> Result<Self, ExecError> {
        let (projection, predicates) = match &binding.operator {
            BoundOperator::Projection { outputs, selection } => {
                let projection = binding
                    .compile_projection(outputs, input, memory.clone())
                    .map_err(|e| projection_error(statement, e))?;
                (Some(projection), selection.as_ref().map(|s| &s.predicate))
            }
            BoundOperator::Selection { predicate, .. } => (None, Some(predicate)),
        };
        let selection = predicates
            .map(|p| selection_pipe::SelectionPlan::compile(p, input))
            .transpose()
            .map_err(|e| diagnostic(statement, e))?;
        let fields = input
            .fields()
            .iter()
            .map(|f| (f.id, f.name.to_owned(), f.sql_type, f.nullable))
            .collect();
        Ok(Self {
            projection,
            chunk: selection
                .as_ref()
                .map(|_| statement.operator_tracker(binding.chunk_tracker_id(operator_id))),
            selection,
            memory: memory.clone(),
            floor,
            fields,
        })
    }

    pub(super) fn check_input(&self, input: LogicalSchema<'_>) -> Result<(), ExecError> {
        if !self
            .fields
            .iter()
            .map(|(id, name, ty, nul)| (*id, name.as_str(), *ty, *nul))
            .eq(input
                .fields()
                .iter()
                .map(|f| (f.id, f.name, f.sql_type, f.nullable)))
        {
            return Err(ExecError::internal(
                "TiForth inner child changed its bound fields",
            ));
        }
        Ok(())
    }
}

impl Binding {
    pub(in crate::driver::physical_builder) fn retained_executor(
        self,
        reader: Box<dyn Executor>,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
    ) -> Box<dyn Executor> {
        let mut fragment = self.fragment(reader, meta, statement, reader_id, operator_id, 1);
        fragment.cte_delta = true;
        fragment.inner = Some(Box::new(Worker::new(Box::new(|| {
            Ok((Child::Retained, Bindings::default()))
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

impl Worker<Expressions> {
    pub(super) fn bound(&self) -> Option<&Expressions> {
        self.template.as_ref()?.as_ref().ok()
    }
}
