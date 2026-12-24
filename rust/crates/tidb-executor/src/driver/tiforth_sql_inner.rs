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
        Self {
            scoped_child: true,
            ..Self::new(provide)
        }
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
        self.run
            .as_ref()
            .map_or(Ok(()), host_run::StatementRun::check)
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
    projection: Option<Projection<TiForthTypes>>,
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
    // The caller adds this opening's reporter and services before configuring each pipe.
    pub(super) config: ExpressionConfig,
    pub(super) projection: Option<Projection<TiForthTypes>>,
    pub(super) selection: Option<selection_pipe::SelectionPipe>,
}

impl Template for Expressions {
    type Instance = Pipes;

    fn instance(&self, values: Bindings) -> Pipes {
        #[cfg(test)]
        INSTANCES.set(INSTANCES.get() + 1);
        Pipes {
            config: ExpressionConfig::default().bindings(values.parameters, values.correlated),
            projection: self
                .projection
                .as_ref()
                .map(|p| p.instance(self.memory.clone(), 0)),
            selection: self.selection.as_ref().map(|plan| {
                selection_pipe::SelectionPipe::from_bound(plan.clone(), self.memory.clone(), 1)
            }),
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
                    .map_err(|e| diagnostic(statement, e))?;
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
    /// The fragment reopened over its retained child; its conversions
    /// count in `boundary`.
    pub(in crate::driver::physical_builder) fn retained_executor(
        self,
        reader: Box<dyn Executor>,
        meta: ExecutorMeta,
        statement: crate::StatementMemory,
        reader_id: i32,
        operator_id: i32,
        boundary: &Arc<Boundary>,
    ) -> Box<dyn Executor> {
        let mut fragment = self.fragment(reader, meta, statement, reader_id, operator_id, 1);
        fragment.cte_delta = true;
        fragment.boundary = boundary.clone();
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

/// Why an index join's inner chain has no fragment, for its receipt.
#[derive(Clone)]
pub(in crate::driver::physical_builder) struct InnerUnbound {
    /// The R14 cause of the inner nodes outside any fragment.
    pub(in crate::driver::physical_builder) cause: tiforth_routes::Cause,
    /// The inner node whose own binding refused, with that refusal's reason
    /// and cause, as the node would record them outside an index join.
    pub(in crate::driver::physical_builder) refused:
        Option<(i32, &'static str, tiforth_routes::Cause)>,
}

impl InnerUnbound {
    /// No inner route was granted.
    pub(in crate::driver::physical_builder) fn not_granted() -> Self {
        Self {
            cause: tiforth_routes::Cause::Borrowed("index_join.not_granted"),
            refused: None,
        }
    }
}

/// The Selection, the Projection, or the Projection over a Selection
/// directly over an index join's per-task inner reader, run as one fragment
/// per inner worker (#36, design #tiforth-general:#31 S2/S3).
///
/// Decided once, when the join is built: from the plan, and from the schema
/// and types the plan gives every task's reader. `build_reader` builds each
/// task's reader, a pruned partition's TableDual too, with that schema, so
/// every worker and every task takes the same route; each task checks its
/// reader's fields against the template (`Expressions::check_input`).
#[derive(Clone)]
pub(in crate::driver::physical_builder) struct IndexJoinShape {
    root: PhysicalPlan,
    /// The Selection a root Projection composes with.
    selection: Option<PhysicalPlan>,
    reader: PhysicalPlan,
}

impl IndexJoinShape {
    /// The fragment of `inner`, an index join's inner plan, under `routes`.
    /// Only a chain of Selections and Projections from the inner root down
    /// to an IndexReader, IndexLookUpReader or TableReader qualifies; any
    /// other operator in the inner plan (a UnionScan over a transaction's
    /// writes or a cached table, an aggregate, a join) keeps it native. The
    /// fragment is the bottom of the chain: the Projection over the
    /// Selection over the reader when both bind together, else the
    /// operator directly over the reader. The chain above it stays native.
    ///
    /// `Err`: why there is none. A refusal is that of the chain's bottom
    /// operator binding alone, the last candidate tried; a composed
    /// candidate's refusal may be either operator's and is not kept.
    pub(in crate::driver::physical_builder) fn decide(
        inner: &PhysicalPlan,
        routes: RouteSet,
        ctx: &crate::StmtContext,
    ) -> Result<Result<Self, InnerUnbound>, DriverError> {
        tiforth_routes::forget();
        let unbound = |cause: &'static str| InnerUnbound {
            cause: tiforth_routes::Cause::Borrowed(cause),
            refused: None,
        };
        let mut chain = Vec::new();
        let mut node = inner;
        let reader = loop {
            match node {
                PhysicalPlan::Selection(_) | PhysicalPlan::Projection(_) => {
                    chain.push(node);
                    node = only_child(node)?;
                }
                node if is_leaf_reader(node) => break node,
                _ => return Ok(Err(unbound("index_join.inner_shape"))),
            }
        };
        let shape = |root: &PhysicalPlan, selection: Option<&PhysicalPlan>| Self {
            root: root.clone(),
            selection: selection.cloned(),
            reader: reader.clone(),
        };
        let selection = routes.contains(Route::Selection);
        let projection = routes.contains(Route::Projection);
        let last = chain.last().copied();
        let above = chain.len().checked_sub(2).map(|at| chain[at]);
        let mut candidates = Vec::new();
        match (above, last) {
            (Some(root @ PhysicalPlan::Projection(_)), Some(last @ PhysicalPlan::Selection(_))) => {
                if projection && selection {
                    candidates.push(shape(root, Some(last)));
                }
                if selection {
                    candidates.push(shape(last, None));
                }
            }
            (_, Some(last @ PhysicalPlan::Selection(_))) if selection => {
                candidates.push(shape(last, None))
            }
            (_, Some(last @ PhysicalPlan::Projection(_))) if projection => {
                candidates.push(shape(last, None))
            }
            _ => {}
        }
        if candidates.is_empty() {
            return Ok(Err(unbound("index_join.not_granted")));
        }
        let mut refused = None;
        for candidate in candidates {
            tiforth_routes::forget();
            let bound = candidate.bind(ctx);
            let noted = tiforth_routes::take_declined();
            if bound?.is_some() {
                sql_proof_trace!(
                    "TiForth SQL index join inner fragment root={} reader={}",
                    candidate.root.id(),
                    candidate.reader.id()
                );
                return Ok(Ok(candidate));
            }
            if candidate.selection.is_none() {
                // The reason the operator's own build records for a decline
                // that noted none (`native_declined`).
                let default = match candidate.root {
                    PhysicalPlan::Selection(_) => "R19",
                    _ => "R18",
                };
                refused = noted
                    .map(|(reason, cause)| (candidate.root.id(), reason.unwrap_or(default), cause));
            }
        }
        Ok(Err(match refused {
            Some(refused) => InnerUnbound {
                cause: tiforth_routes::Cause::Borrowed("index_join.inner_unbound"),
                refused: Some(refused),
            },
            // The binding declined at a check that noted no cause.
            None => unbound("index_join.bind"),
        }))
    }

    pub(in crate::driver::physical_builder) fn folded_selection(&self) -> Option<&PhysicalPlan> {
        self.selection.as_ref()
    }

    pub(in crate::driver::physical_builder) fn root_id(&self) -> i32 {
        self.root.id()
    }

    pub(in crate::driver::physical_builder) fn reader(&self) -> &PhysicalPlan {
        &self.reader
    }

    /// The binding over the reader schema the plan gives every task, as
    /// the native operators would bind over a task's reader. `None`: the
    /// fragment refuses, or could not open again for each task.
    fn bind(
        &self,
        ctx: &crate::StmtContext,
    ) -> Result<Option<(Binding, ExecutorMeta)>, DriverError> {
        let mut reader = PlannedReader(meta(ctx, &self.reader, plan_schema(&self.reader)?));
        let bound = match (&self.root, &self.selection) {
            (
                PhysicalPlan::Projection(_),
                Some(selection @ PhysicalPlan::Selection(conditions)),
            ) => {
                let selected = unary_schema(selection, &reader);
                let mut filters = resolve_expressions(&conditions.conditions, reader.schema())?;
                match bind_composed(
                    &self.root,
                    selection,
                    &mut reader,
                    &mut filters,
                    &selected,
                    ctx,
                    &mut false,
                    false,
                    false,
                    false,
                )? {
                    // A reporting expression must see a complete native
                    // Selection Next (as at a recursive CTE's entry).
                    Some((mut binding, output)) => binding
                        .take_selection_boundary(&reader)
                        .is_none()
                        .then_some((binding, output)),
                    None => None,
                }
            }
            (PhysicalPlan::Selection(conditions), None) => {
                let output = unary_schema(&self.root, &reader);
                let mut filters = resolve_expressions(&conditions.conditions, reader.schema())?;
                bind_selection(
                    &self.root,
                    &mut reader,
                    &mut filters,
                    &output,
                    ctx,
                    &mut false,
                    false,
                )?
                .map(|binding| (binding, meta(ctx, &self.root, output)))
            }
            (PhysicalPlan::Projection(projection), None) => {
                let output = meta(ctx, &self.root, plan_schema(&self.root)?);
                let mut expressions = resolve_expressions(&projection.exprs, reader.schema())?;
                bind(
                    &self.root,
                    &mut reader,
                    &mut expressions,
                    &output,
                    ctx,
                    &mut false,
                    false,
                )?
                .map(|binding| (binding, output))
            }
            _ => None,
        };
        Ok(bound.filter(|(binding, _)| binding.can_reopen()))
    }
}

/// The reader a plan gives each index join task, by its schema and types
/// alone: what a binding reads of its child. The aggregate binding's tests
/// bind over it as the table read a route's child is.
pub(in crate::driver::physical_builder) struct PlannedReader(
    pub(in crate::driver::physical_builder) ExecutorMeta,
);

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
    /// Each task's reader is the leaf reader the plan names
    /// (`is_leaf_reader`), which returns its table's stored columns.
    fn reads_stored_columns(&self) -> bool {
        true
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
    /// The statement's host-parity recorder (`DataReaderBuilder`).
    events: super::super::index_join_events::Events,
    /// A composed Selection's basic stats, as its native SelectionExec's.
    selection_stats: Option<Arc<super::super::tiforth_route_stats::SegmentStats>>,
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
        events: super::super::index_join_events::Events,
    ) -> Result<Self, ExecError> {
        let (mut binding, meta) = shape
            .bind(ctx)
            .map_err(|error| ExecError::internal(error.to_string()))?
            .ok_or_else(|| {
                ExecError::internal("TiForth index join inner fragment no longer binds")
            })?;
        let selection_stats = shape
            .selection
            .as_ref()
            .and_then(|selection| runtime_stats?.for_executor(i64::from(selection.id())))
            .map(super::super::tiforth_route_stats::SegmentStats::of);
        binding.cover_selection(selection_stats.clone());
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
            Ok((Child::Fresh(reader), Bindings::default()))
        }))));
        Ok(Self {
            fragment: Arc::new(Mutex::new(fragment)),
            supplied,
            meta,
            root: shape.root.id(),
            events,
            selection_stats,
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
        sql_proof_trace!("TiForth SQL index join task root={}", self.root);
        *lock_supplied(&self.supplied) = Some(reader);
        let opened = lock_fragment(&self.fragment).open();
        // Refused before the round took it (a failed template or lane).
        if let Some(mut reader) = lock_supplied(&self.supplied).take() {
            let _ = reader.close();
        }
        opened?;
        let task = Box::new(TaskFragment {
            fragment: self.fragment.clone(),
            meta: self.meta.clone(),
            events: self.events.clone(),
            open: true,
        });
        let boundary = lock_fragment(&self.fragment).boundary.clone();
        Ok(super::super::tiforth_route_stats::RouteStats::default()
            .segment(self.selection_stats.clone())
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
    events: super::super::index_join_events::Events,
    open: bool,
}

impl Executor for TaskFragment {
    fn open(&mut self) -> Result<(), ExecError> {
        Err(ExecError::internal(
            "an index join task's inner executor arrives opened",
        ))
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        super::super::index_join_events::with(&self.events, || {
            lock_fragment(&self.fragment).next(req)
        })
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if !std::mem::take(&mut self.open) {
            return Ok(());
        }
        super::super::index_join_events::with(&self.events, || {
            lock_fragment(&self.fragment).close()
        })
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
