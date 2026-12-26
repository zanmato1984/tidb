//! Disposable SQL adapter for the library HashJoin BP operator.

use super::host_run::{context, HostError, NativeRead, RunOptions, StatementRound};
use super::inner::ReopenRounds;
use super::*;
use crate::driver::physical_builder::tiforth_routes::{self, decline_as, OrDecline};
use crate::driver::physical_builder::tiforth_sql_count::spill_io::NativeSpill;
use crate::driver::physical_builder::tiforth_tasks::{tiforth_tasks, NativeWorkers, TaskPlan};
use crate::tiforth_hashjoin_tcp_probe::Probe;
use broken_pipeline::{
    CompileError, Continuation, PipeOperator, Pipeline, PipelineChannel, PipelineTypes,
    SharedSourceOp, SinkOperator, SourceOperator, Task, TaskGroup, TaskStatus,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tidb_planner_core_operator_physicalop::PhysicalHashJoin;
use tiforth_operator::hash_join::{
    BuildSide, HashJoin, HashJoinError, HashJoinExecution, HashJoinPlan, HashJoinProbe,
    HashJoinSpill, HashJoinTemplate, InputColumn, JoinConditions, JoinKey, JoinMode, OutputColumn,
};
use tiforth_types::RecordBatchLayout;

#[derive(Debug)]
enum JoinError {
    Operator(HashJoinError),
    Host(&'static str),
    /// An operator output broke the BP protocol (`PipelineTypes::protocol_error`).
    ProtocolViolation(String),
    /// BP's `compile` rejected a join pipeline.
    Compile(CompileError),
}

impl std::fmt::Display for JoinError {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Operator(error) => write!(fmt, "{error:?}"),
            Self::Host(error) => fmt.write_str(error),
            Self::ProtocolViolation(message) => {
                write!(fmt, "operator protocol violation: {message}")
            }
            Self::Compile(error) => write!(fmt, "BP rejected the pipeline: {error}"),
        }
    }
}

impl From<HashJoinError> for JoinError {
    fn from(error: HashJoinError) -> Self {
        Self::Operator(error)
    }
}

#[derive(Clone)]
struct JoinTypes;

impl PipelineTypes for JoinTypes {
    type Batch = Batch;
    type Error = JoinError;
    type Context = ();

    fn protocol_error(message: &str) -> Option<JoinError> {
        Some(JoinError::ProtocolViolation(message.to_owned()))
    }
}

#[derive(Clone, Copy, Debug)]
enum Stage {
    Build,
    Probe,
}

#[derive(Clone)]
struct InputBinding {
    schema: SchemaRef,
    key: usize,
}

/// The inputs are R42 in the inventory; the join's own checks are R41.
fn bind_input(plan: &PhysicalPlan, key: &Column) -> Option<InputBinding> {
    if !matches!(plan, PhysicalPlan::TableReader(_)) {
        return decline_as("R42", "hashjoin.input.not_table_reader");
    }
    let native = plan_schema(plan).or_decline_as("R42", "hashjoin.input.schema")?;
    let [_, _] = native.columns.as_slice() else {
        return decline_as("R42", "hashjoin.input.column_count");
    };
    let key = native
        .columns
        .iter()
        .position(|col| col.unique_id == key.unique_id)
        .or_decline_as("R42", "hashjoin.input.key_not_column")?;
    let id = 1 - key;
    let key_ty = native.columns[key]
        .ret_type
        .as_ref()
        .or_decline_as("R42", "hashjoin.input.field_type")?;
    let id_ty = native.columns[id]
        .ret_type
        .as_ref()
        .or_decline_as("R42", "hashjoin.input.field_type")?;
    let signed_bigint = |ty: &FieldType| {
        ty.code() == tidb_datatype::FieldTypeCode::LongLong && !ty.is_unsigned() && !ty.is_array()
    };
    if !signed_bigint(key_ty) || !signed_bigint(id_ty) || !nullable(key_ty) || nullable(id_ty) {
        return decline_as("R42", "hashjoin.input.column_types");
    }
    // Every TiForth input field is nullable, whatever the plan declares
    // (`input_fields_from`): a page keeps a stored NULL as SQL NULL.
    let fields: Vec<_> = native
        .columns
        .iter()
        .map(|column| Field::new(column.orig_name.clone(), DataType::Int64, true))
        .collect();
    Some(InputBinding {
        schema: Arc::new(ArrowSchema::new(fields)),
        key,
    })
}

pub(in crate::driver::physical_builder) struct JoinBinding {
    inputs: [InputBinding; 2],
    input_ids: [i32; 2],
    build: usize,
    output_offsets: Vec<usize>,
    /// The rows the host receives, with the plan's nullability of each
    /// output (docs/requirements.md#declared-not-null-at-host-receipt).
    /// TiForth binds the same columns nullable (`executor`).
    output_schema: SchemaRef,
    output: Box<[OutputColumn]>,
    tasks: TaskPlan,
    v2: bool,
    join_type: LogicalJoinType,
}

/// Whether a join of `join_type` outputs no row whenever its build side
/// delivered none: then its probe side need not be read at all (native V1
/// reads none of it, `HashJoinV1Exec` finishes on an empty build for an
/// inner join). Exhaustive, without a wildcard: a join type the route
/// binds in the future gets no short-circuit until it is decided here.
fn empty_build_empties_output(join_type: LogicalJoinType) -> bool {
    match join_type {
        LogicalJoinType::Inner => true,
        // Not decided (the route binds inner joins only). Each depends on
        // its build side: an outer join outputs its outer rows, an anti
        // join its probe rows, a left outer semi join each probe row with
        // its match flag, whether or not the build is empty.
        LogicalJoinType::LeftOuter
        | LogicalJoinType::RightOuter
        | LogicalJoinType::Semi
        | LogicalJoinType::AntiSemi
        | LogicalJoinType::LeftOuterSemi
        | LogicalJoinType::AntiLeftOuterSemi => false,
    }
}

#[cfg(test)]
thread_local! {
    static JOIN_TYPE_FOR_TEST: std::cell::Cell<Option<LogicalJoinType>> =
        const { std::cell::Cell::new(None) };
}

/// Tests: the joins this thread routes until the guard drops take
/// `join_type` in place of their plan's (an inner join; TiForth still
/// joins them as inner), to observe what a join type decides on the route.
#[cfg(test)]
pub(crate) fn route_join_type_for_test(join_type: LogicalJoinType) -> impl Drop {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            JOIN_TYPE_FOR_TEST.with(|cell| cell.set(None));
        }
    }
    JOIN_TYPE_FOR_TEST.with(|cell| cell.set(Some(join_type)));
    Reset
}

/// The route's join at the native join's position: `use_v2` is the
/// native builder's own choice (`native_hash_join_uses_v2`), and the task
/// counts are the native workers there (`tiforth_tasks`, #refine:#49 B2
/// PR4): V1 builds in one task and probes in `join.concurrency` tasks,
/// releasing in probe-input order; V2 builds and probes in
/// `join.concurrency` tasks each, unordered. A native parent
/// ProjectionExec fetches its child on its own thread, so the projection
/// concurrency is no gate; LIMIT never reaches here (HASHJOIN is granted
/// only through direct-column projections, `child_edge`).
pub(in crate::driver::physical_builder) fn bind(
    plan: &PhysicalPlan,
    join: &PhysicalHashJoin,
    ctx: &crate::StmtContext,
    use_v2: bool,
) -> Option<JoinBinding> {
    let declined = if !ctx.statement_memory().allows_tiforth_page_budget() {
        Some(("R16", "budget.no_page_budget"))
    } else if join.join_type != LogicalJoinType::Inner {
        Some(("R41", "hashjoin.join_type"))
    } else if join.is_null_eq.iter().any(|&value| value) {
        Some(("R41", "hashjoin.null_safe_key"))
    } else if !join.na_equal_conditions.is_empty() {
        Some(("R41", "hashjoin.null_aware"))
    } else if !join.left_conditions.is_empty() || !join.right_conditions.is_empty() {
        Some(("R41", "hashjoin.side_conditions"))
    } else if !join.other_conditions.is_empty() {
        Some(("R41", "hashjoin.other_conditions"))
    } else if !join.default_values.is_empty() {
        Some(("R41", "hashjoin.default_values"))
    } else if join.inner_child_idx > 1 {
        Some(("R41", "hashjoin.inner_child"))
    } else {
        None
    };
    if let Some((reason, cause)) = declined {
        return decline_as(reason, cause);
    }
    let [equal] = join.equal_conditions.as_slice() else {
        return decline_as("R41", "hashjoin.key_count");
    };
    if equal.pb_code() != ScalarFuncSig::EqInt {
        return decline_as("R41", "hashjoin.key_signature");
    }
    let [left_key] = join.left_join_keys.as_slice() else {
        return decline_as("R41", "hashjoin.key_count");
    };
    let [right_key] = join.right_join_keys.as_slice() else {
        return decline_as("R41", "hashjoin.key_count");
    };
    let [left, right] = plan.children() else {
        return decline_as("R41", "hashjoin.child_count");
    };
    let inputs = [bind_input(left, left_key)?, bind_input(right, right_key)?];
    let left_schema = plan_schema(left).or_decline_as("R42", "hashjoin.input.schema")?;
    let right_schema = plan_schema(right).or_decline_as("R42", "hashjoin.input.schema")?;
    let offsets = physical_join_output_offsets(plan, join.join_type, &left_schema, &right_schema)
        .or_decline_as("R42", "hashjoin.output.offsets")?;
    let [left_key, right_key] = inputs.each_ref().map(|binding| binding.key);
    let left_id = 1 - left_key;
    let right_id = 1 - right_key;
    let mut output_map = [0; 4];
    output_map[left_id] = 0;
    output_map[left_key] = 1;
    output_map[2 + right_id] = 2;
    output_map[2 + right_key] = 3;
    let output_offsets: Vec<_> = offsets.iter().map(|&slot| output_map[slot]).collect();
    let declared = plan_schema(plan).or_decline_as("R42", "hashjoin.output.schema")?;
    if declared.columns.len() != output_offsets.len() {
        return decline_as("R42", "hashjoin.output.schema");
    }
    let output_schema = Arc::new(with_plan_nullability(
        &ArrowSchema::new(vec![
            Field::new("lid", DataType::Int64, true),
            Field::new("lk", DataType::Int64, true),
            Field::new("rid", DataType::Int64, true),
            Field::new("rk", DataType::Int64, true),
        ])
        .project(&output_offsets)
        .or_decline_as("R42", "hashjoin.output.schema")?,
        declared
            .columns
            .iter()
            .map(|column| column.ret_type.as_ref().is_none_or(nullable)),
    ));
    let output = offsets
        .into_iter()
        .map(|slot| {
            OutputColumn::Input(if slot < 2 {
                InputColumn::left(slot)
            } else {
                InputColumn::right(slot - 2)
            })
        })
        .collect();
    let tasks = tiforth_tasks(NativeWorkers::HashJoin {
        concurrency: join.concurrency,
        v2: use_v2,
    });
    Some(JoinBinding {
        inputs,
        input_ids: [left.id(), right.id()],
        build: join.inner_child_idx ^ usize::from(join.use_outer_to_build),
        output_offsets,
        output_schema,
        output,
        tasks,
        v2: use_v2,
        join_type: join.join_type,
    })
}

impl From<arrow_schema::ArrowError> for JoinError {
    fn from(error: arrow_schema::ArrowError) -> Self {
        Self::Operator(error.into())
    }
}

impl HostError for JoinError {
    fn host(message: &'static str) -> Self {
        Self::Host(message)
    }

    fn compile(error: CompileError) -> Self {
        Self::Compile(error)
    }
}

/// Traces the HashJoin's own task groups: the start of each group, its
/// continuation and its end.
#[derive(Clone)]
struct GroupTrace {
    id: i32,
    stage: Stage,
    // Host parity: the build index's first grant is refused. Only in this
    // crate's tests and `tiforth-count-test` builds (#216).
    #[cfg(any(test, feature = "tiforth-count-test"))]
    fail_build: Option<crate::StatementMemory>,
}

impl GroupTrace {
    fn groups(&self, groups: Vec<TaskGroup<JoinTypes>>) -> Vec<TaskGroup<JoinTypes>> {
        groups.into_iter().map(|group| self.group(group)).collect()
    }

    fn group(&self, group: TaskGroup<JoinTypes>) -> TaskGroup<JoinTypes> {
        let (id, stage) = (self.id, self.stage);
        let name: Arc<str> = group.name().into();
        let tasks = group.num_tasks();
        let continued = group.continuation().is_some();
        #[cfg(any(test, feature = "tiforth-count-test"))]
        let fail_build = self
            .fail_build
            .clone()
            .filter(|_| &*name == "hash-join-build-index");
        let started = AtomicBool::new(false);
        let finished = AtomicUsize::new(0);
        let step = group.task().clone();
        let task = {
            let name = name.clone();
            let hint = step.hint();
            Task::with_hint(
                step.name().to_owned(),
                move |ctx, task| {
                    if !started.swap(true, Ordering::AcqRel) {
                        eprintln!("HASHJOIN group id={id} stage={stage:?} name={name}");
                        #[cfg(any(test, feature = "tiforth-count-test"))]
                        if let Some(statement) = &fail_build {
                            tidb_tiforth_statement::host_parity_limit_next_grant(statement);
                        }
                    }
                    let result = step.run(ctx, task);
                    #[cfg(any(test, feature = "tiforth-count-test"))]
                    if let Some((site, bytes)) = fail_build
                        .as_ref()
                        .and_then(tidb_tiforth_statement::host_parity_take_refusal)
                    {
                        eprintln!("HASHJOIN build_refused id={id} site={site} bytes={bytes}");
                    }
                    if !continued
                        && matches!(result, Ok(TaskStatus::Finished))
                        && finished.fetch_add(1, Ordering::AcqRel) + 1 == tasks
                    {
                        eprintln!("HASHJOIN group_done id={id} stage={stage:?} name={name}");
                    }
                    result
                },
                hint,
            )
        };
        let Some(next) = group.continuation().cloned() else {
            return TaskGroup::new(name.to_string(), task, tasks);
        };
        let hint = next.hint();
        let continuation = Continuation::with_hint(
            next.name().to_owned(),
            {
                let name = name.clone();
                move |ctx| {
                    let result = next.run(ctx);
                    if matches!(result, Ok(TaskStatus::Finished)) {
                        eprintln!(
                            "HASHJOIN continued id={id} stage={stage:?} name={}",
                            next.name()
                        );
                        eprintln!("HASHJOIN group_done id={id} stage={stage:?} name={name}");
                    }
                    result
                }
            },
            hint,
        );
        TaskGroup::with_continuation(name.to_string(), task, tasks, continuation)
    }
}

struct TracedBuild {
    join: Arc<HashJoin>,
    trace: GroupTrace,
}

impl SinkOperator<JoinTypes> for TracedBuild {
    fn name(&self) -> &str {
        SinkOperator::<JoinTypes>::name(&*self.join)
    }

    fn sink(
        &self,
        ctx: &TaskContext<JoinTypes>,
        task: ThreadId,
        page: Option<Batch>,
    ) -> Result<OpOutput<Batch>, JoinError> {
        self.join.sink(ctx, task, page)
    }

    fn frontend(&self) -> Vec<TaskGroup<JoinTypes>> {
        self.trace
            .groups(SinkOperator::<JoinTypes>::frontend(&*self.join))
    }

    fn backend(&self) -> Option<TaskGroup<JoinTypes>> {
        SinkOperator::<JoinTypes>::backend(&*self.join).map(|group| self.trace.group(group))
    }
}

struct TracedProbe {
    probe: HashJoinProbe,
    trace: GroupTrace,
}

impl PipeOperator<JoinTypes> for TracedProbe {
    fn name(&self) -> &str {
        PipeOperator::<JoinTypes>::name(&self.probe)
    }

    fn pipe(
        &self,
        ctx: &TaskContext<JoinTypes>,
        task: ThreadId,
        page: Option<Batch>,
    ) -> Result<OpOutput<Batch>, JoinError> {
        self.probe.pipe(ctx, task, page)
    }

    fn has_drain(&self) -> bool {
        PipeOperator::<JoinTypes>::has_drain(&self.probe)
    }

    fn drain(
        &self,
        ctx: &TaskContext<JoinTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, JoinError> {
        self.probe.drain(ctx, task)
    }

    fn implicit_source(&self) -> Option<SharedSourceOp<JoinTypes>> {
        PipeOperator::<JoinTypes>::implicit_source(&self.probe).map(|source| {
            Arc::new(TracedSource {
                source,
                trace: self.trace.clone(),
            }) as SharedSourceOp<JoinTypes>
        })
    }
}

struct TracedSource {
    source: SharedSourceOp<JoinTypes>,
    trace: GroupTrace,
}

impl SourceOperator<JoinTypes> for TracedSource {
    fn name(&self) -> &str {
        self.source.name()
    }

    fn source(
        &self,
        ctx: &TaskContext<JoinTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, JoinError> {
        self.source.source(ctx, task)
    }

    fn frontend(&self) -> Vec<TaskGroup<JoinTypes>> {
        self.trace.groups(self.source.frontend())
    }

    fn backend(&self) -> Option<TaskGroup<JoinTypes>> {
        self.source.backend().map(|group| self.trace.group(group))
    }
}

struct Reader {
    id: i32,
    binding: InputBinding,
    native: Source,
    chunk_tracker: Option<Arc<tidb_memory::Tracker>>,
    needs_close: bool,
}

impl Reader {
    fn read(
        &mut self,
        memory: &HostMemory,
        scope: &ReaderScope,
    ) -> Result<Option<Page>, ExecError> {
        let id = self.id;
        check(&scope.statement)?;
        scope.outlet.check_producer()?;
        if !self.needs_close {
            self.needs_close = true;
            self.native
                .open_accounted(&scope.statement, id, &mut self.chunk_tracker)?;
            eprintln!("HASHJOIN reader_open id={id}");
        }
        let page = self.native.read(
            &self.binding.schema,
            memory,
            &scope.statement,
            &scope.outlet,
        )?;
        let Some(page) = page else {
            eprintln!("HASHJOIN reader_eof id={id}");
            return Ok(None);
        };
        let key = self.binding.key;
        let rows = page.num_rows();
        let nulls = page.column(key).null_count();
        eprintln!("HASHJOIN reader_page id={id} rows={rows} nulls={nulls}");
        Ok(Some(page))
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if !std::mem::take(&mut self.needs_close) {
            return Ok(());
        }
        self.native.input.take();
        self.native.reader.close()?;
        eprintln!("HASHJOIN reader_close id={}", self.id);
        Ok(())
    }
}

/// One side of the join as the run's read service sees it.
struct JoinRead {
    reader: Arc<Mutex<Reader>>,
    memory: HostMemory,
    scope: Arc<ReaderScope>,
    // The probe side is read only after the build is published.
    published: Option<Arc<AtomicBool>>,
    // The rows of the pages this side charges to the join's Next
    // (`SqlHashJoin::next`); None once it charges no more.
    charge: Option<Arc<AtomicUsize>>,
    // Only the first page is charged (V2's probe side).
    charge_first_only: bool,
    // The build side: the rows it delivered, counted here.
    built_rows: Option<Arc<AtomicUsize>>,
    // The probe side of a join whose output is empty when its build is
    // (`empty_build_empties_output`): the build's delivered rows. None
    // delivered: the probe side ends without a read.
    empty_build_ends: Option<Arc<AtomicUsize>>,
    probe_skipped: bool,
}

impl NativeRead for JoinRead {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        if self
            .published
            .as_ref()
            .is_some_and(|published| !published.load(Ordering::Acquire))
        {
            return Err(ExecError::internal("HashJoin probed before publication"));
        }
        // The build is published: its rows are all counted.
        if let Some(built) = &self.empty_build_ends {
            if built.load(Ordering::Acquire) > 0 {
                self.empty_build_ends = None;
            } else {
                if !std::mem::replace(&mut self.probe_skipped, true) {
                    eprintln!(
                        "HASHJOIN probe_skipped id={} build_rows=0",
                        lock(&self.reader).id
                    );
                }
                return Ok(None);
            }
        }
        let page = lock(&self.reader).read(&self.memory, &self.scope)?;
        if let (Some(page), Some(built)) = (&page, &self.built_rows) {
            built.fetch_add(page.num_rows(), Ordering::AcqRel);
        }
        if let (Some(page), Some(charge)) = (&page, &self.charge) {
            charge.fetch_add(page.num_rows(), Ordering::AcqRel);
            if self.charge_first_only {
                self.charge = None;
            }
        }
        Ok(page)
    }
}

/// A join side's chunks of its reader's rows (`ChildChunks`), as the native
/// join takes them. The probe side's are never from the pool (Go
/// `hash_join_base.go` `initializeForProbeBase`, `exec.NewFirstChunk`; V1
/// `JoinExec::build_table`'s `probe.new_first_chunk()`, V2
/// `HashJoinV2Executor::prepare` and `ProbeStage`'s `new_first_chunk`).
/// The build side's are from the pool: the native V1 build takes one for
/// every fetch at growing capacities (`JoinExec::build_table`, Go
/// `fetchBuildSideRows`); the native V2 build takes its `concurrency + 2`
/// recycled chunks once as its build starts (`build_worker.rs`
/// `split_build_chunks`), where Go takes one for every fetch.
pub(super) fn side_chunks(
    build: bool,
    v2: bool,
    build_tasks: usize,
    meta: &ExecutorMeta,
) -> ChildChunks {
    match (build, v2) {
        (false, _) => ChildChunks::at_open(ChildChunk::First),
        (true, false) => ChildChunks::per_read_growing(meta),
        (true, true) => ChildChunks::at_open(ChildChunk::Pooled).holding(
            meta,
            std::iter::repeat(ChunkCap::Child).take(build_tasks + 1),
        ),
    }
}

pub(in crate::driver::physical_builder) enum BuiltJoin {
    Delegated(Box<dyn Executor>),
    Native([Box<dyn Executor>; 2]),
}

/// The join over `readers`; its conversions count in `boundary`.
pub(in crate::driver::physical_builder) fn executor(
    binding: JoinBinding,
    mut readers: [Box<dyn Executor>; 2],
    meta: ExecutorMeta,
    ctx: &crate::StmtContext,
    id: i32,
    reopen: bool,
    boundary: &Arc<Boundary>,
) -> Result<BuiltJoin, DriverError> {
    // A physical TableReader can still be wrapped by a host that buffers or
    // rebuilds its ranges. Preserve the already-built native children on fallback.
    if !readers.iter_mut().all(|reader| {
        reader
            .union_scan_reader()
            .and_then(|reader| reader.downcast_mut::<crate::table_reader::TableReaderExecutor>())
            .is_some_and(|reader| reader.supports_tiforth_input())
    }) {
        tiforth_routes::note_as("R42", "hashjoin.input.reader_capability");
        return Ok(BuiltJoin::Native(readers));
    }
    let [Some(left_fields), Some(right_fields)] = readers
        .each_ref()
        .map(|reader| input_fields(reader.as_ref()))
    else {
        tiforth_routes::note_as("R42", "hashjoin.input.fields");
        return Ok(BuiltJoin::Native(readers));
    };
    let left_declared = RecordBatchLayout::new(
        LogicalSchema::new(&left_fields)
            .map_err(|error| diagnostic(&ctx.statement_memory(), format!("{error:?}")))?,
    );
    let right_declared = RecordBatchLayout::new(
        LogicalSchema::new(&right_fields)
            .map_err(|error| diagnostic(&ctx.statement_memory(), format!("{error:?}")))?,
    );
    let scoped = ctx.clone().with_coprocessor_worker_scope();
    let statement = scoped.statement_memory();
    let spillable = statement.tmp_storage_on_oom();
    let [left, right] = &binding.inputs;
    let plan = HashJoinPlan {
        mode: JoinMode::Inner,
        build_side: if binding.build == 0 {
            BuildSide::Left
        } else {
            BuildSide::Right
        },
        inputs: [left.schema.clone(), right.schema.clone()],
        keys: Box::new([JoinKey::equal(left.key, right.key)]),
        conditions: JoinConditions::new([left_declared, right_declared]),
        output: binding.output.clone(),
        // TiForth's output over its nullable inputs: every column nullable.
        // The host receives it under `binding.output_schema`.
        output_schema: Arc::new(with_plan_nullability(
            &binding.output_schema,
            std::iter::repeat(true),
        )),
    };
    let execution = HashJoinExecution {
        build_tasks: binding.tasks.build_tasks,
        probe_tasks: binding.tasks.tasks,
        probe_channels: Box::new([0]),
        output_rows: NonZeroUsize::new(meta.max_chunk_size()).expect("nonempty host chunks"),
    };
    let Ok(template) = HashJoinTemplate::bind(plan, execution, spillable) else {
        tiforth_routes::note_as("R42", "hashjoin.template");
        return Ok(BuiltJoin::Native(readers));
    };
    for reader in &mut readers {
        native_reader(reader)
            .scope_tiforth_push_reads(&scoped, |client| Arc::new(ScopedClient(client)));
    }
    let JoinBinding {
        inputs,
        input_ids,
        build,
        output_offsets,
        output_schema,
        output: _,
        tasks,
        v2,
        join_type,
    } = binding;
    #[cfg(test)]
    let join_type = JOIN_TYPE_FOR_TEST
        .with(std::cell::Cell::get)
        .unwrap_or(join_type);
    let [left, right] = readers;
    let [left_id, right_id] = input_ids;
    let [left_binding, right_binding] = inputs;
    // Each side's chunks of its reader's rows, as the native join takes
    // them (`ChildChunks`, `side_chunks`).
    let [left_chunks, right_chunks] =
        [0, 1].map(|side| side_chunks(side == build, v2, tasks.build_tasks.get(), &meta));
    // Input edge `edge`: the plan's left (0) or right (1) child.
    let make_reader = |reader, id, binding, chunks, edge| {
        Arc::new(Mutex::new(Reader {
            id,
            binding,
            native: Source::new(reader, chunks, boundary, edge, Arc::default()),
            chunk_tracker: None,
            needs_close: false,
        }))
    };
    eprintln!(
        "HASHJOIN binding id={id} left={left_id} right={right_id} build={} output={output_offsets:?}",
        input_ids[build]
    );
    // Several tasks only (B2 PR3's convention): one-task traces are unchanged.
    let (build_tasks, probe_tasks) = (tasks.build_tasks.get(), tasks.tasks.get());
    if build_tasks > 1 || probe_tasks > 1 {
        eprintln!(
            "HASHJOIN tasks id={id} build_tasks={build_tasks} probe_tasks={probe_tasks} ordered={}",
            tasks.ordered
        );
        let probe = (probe_tasks > 1)
            .then(|| format!(" tasks={probe_tasks}"))
            .unwrap_or_default();
        let build = (build_tasks > 1)
            .then(|| format!(" build_tasks={build_tasks}"))
            .unwrap_or_default();
        sql_proof_trace!("TiForth experimental SQL HashJoin tasks id={id}{probe}{build}");
    }
    Ok(BuiltJoin::Delegated(Box::new(SqlHashJoin {
        readers: [
            make_reader(left, left_id, left_binding, left_chunks, 0),
            make_reader(right, right_id, right_binding, right_chunks, 1),
        ],
        id,
        build,
        output_schema,
        template: Arc::new(template),
        statement,
        reopened: reopen.then(ReopenRounds::default),
        spill: None,
        meta,
        run: None,
        tcp_probe: None,
        tasks,
        v2,
        join_type,
        read_charge: Arc::default(),
        boundary: boundary.clone(),
    })))
}

struct SqlHashJoin {
    readers: [Arc<Mutex<Reader>>; 2],
    id: i32,
    build: usize,
    // Build and probe tasks, and the probe-order release (`bind`).
    tasks: TaskPlan,
    output_schema: SchemaRef,
    template: Arc<HashJoinTemplate>,
    statement: crate::StatementMemory,
    reopened: Option<ReopenRounds>,
    spill: Option<Arc<NativeSpill>>,
    meta: ExecutorMeta,
    run: Option<StatementRound>,
    tcp_probe: Option<Arc<Probe>>,
    // The native join is V2 (`bind`'s `use_v2`).
    v2: bool,
    // The plan's join type (`bind`: inner).
    join_type: LogicalJoinType,
    // The rows the join read and its next `Next` charges as its input
    // (`JoinRead::charge`).
    read_charge: Arc<AtomicUsize>,
    // The join's conversions in and out, which its root reports
    // (`RouteStats::boundary`).
    boundary: Arc<Boundary>,
}

impl SqlHashJoin {
    /// The probe tasks release their outputs in probe-input order.
    fn ordered_tasks(&self) -> bool {
        self.tasks.ordered && self.tasks.tasks.get() > 1
    }
}

impl Executor for SqlHashJoin {
    fn open(&mut self) -> Result<(), ExecError> {
        self.close()?;
        check(&self.statement)?;
        self.tcp_probe = Probe::new(&self.statement);
        let memory = tidb_tiforth_statement::bind_page(&self.statement)
            .map_err(|error| diagnostic(&self.statement, error))?;
        let id = self.id;
        let build = self.build;
        let probe = 1 - build;
        let output_rows =
            NonZeroUsize::new(self.meta.max_chunk_size()).expect("nonempty host chunks");
        // Use the statement's configured temporary storage. The native join's
        // restore target leaves half the query quota for other working memory.
        let spill = self
            .statement
            .tmp_storage_on_oom()
            .then(|| NativeSpill::new(&self.statement, i64::from(self.id)))
            .map(Arc::new);
        // Host parity's `TIFORTH_HASHJOIN_FAIL_BUILD`, a test switch as the
        // spill's below (#216).
        #[cfg(any(test, feature = "tiforth-count-test"))]
        let fail_build = (std::env::var("TIFORTH_HASHJOIN_FAIL_BUILD").as_deref() == Ok("on"))
            .then(|| self.statement.clone());
        let build_tasks = self.tasks.build_tasks;
        let probe_tasks = self.tasks.tasks;
        let ordered = self.ordered_tasks();
        let trace = move |stage| GroupTrace {
            id,
            stage,
            #[cfg(any(test, feature = "tiforth-count-test"))]
            fail_build: fail_build.clone(),
        };
        let options = RunOptions {
            on_demand: false,
            quiet: super::untraced(),
            report_help: true,
            step_events: true,
            // Several probe tasks each flush a page per probe input;
            // the native join hands its parent chunks it filled (V1
            // coalesces its workers' outputs into the parent's chunk,
            // V2's workers send full chunks), so the writer fills the
            // parent's chunk across the pages. One task keeps its pages.
            fill: if probe_tasks.get() > 1 {
                self.meta.max_chunk_size()
            } else {
                0
            },
        };
        let (run, host) = if let Some(reopened) = &mut self.reopened {
            reopened.begin_scoped(&self.statement, id, options)?
        } else {
            let run = StatementRound::open(&self.statement, id, options);
            let host = run.host("tidb-tiforth-hashjoin-reader", 2);
            (run, host)
        };
        self.spill.clone_from(&spill);
        let published = Arc::new(AtomicBool::new(false));
        // `Source::read` counts no read toward any Next, but the native join
        // charges its children's rows to its own Next: V1 every build and
        // probe chunk (`join.rs` fetchers on the session thread), V2 every
        // build chunk (the build coordinator inherits the first Next's
        // context) and the probe's first chunk only (read in the first Next;
        // the probe fetcher's later reads inherit none). Each read adds its
        // page's rows here and the join's next `Next` charges them.
        self.read_charge = Arc::default();
        // A build that delivered no row ends the probe side before its first
        // read, where the join type's output is then empty: as native V1,
        // which reads no probe row then. Native V2 reads the probe's first
        // chunk first; the route reads none.
        let built_rows = Arc::new(AtomicUsize::new(0));
        let empty_build_ends =
            empty_build_empties_output(self.join_type).then_some(built_rows.clone());
        let input = |side: usize, published: Option<Arc<AtomicBool>>| {
            let charge_first_only = self.v2 && published.is_some();
            let probe = published.is_some();
            host.input::<JoinTypes>(
                "tidb-hashjoin-reader",
                Arc::new(Mutex::new(JoinRead {
                    reader: self.readers[side].clone(),
                    memory: memory.clone(),
                    scope: host.reader_scope().clone(),
                    published,
                    charge: Some(self.read_charge.clone()),
                    charge_first_only,
                    built_rows: (!probe).then(|| built_rows.clone()),
                    empty_build_ends: empty_build_ends.clone().filter(|_| probe),
                    probe_skipped: false,
                })),
            )
        };
        let build_source = input(build, None);
        build_source.read_to_end();
        let probe_source = input(probe, Some(published.clone()));
        if ordered {
            // V1's probe order, as PR3's ordered projection: each probe page
            // carries its read number, and the outlet releases the probe
            // tasks' outputs in that order. The restore stage after probing
            // (a spill) holds no number: its rows go to the outlet's
            // unsequenced tail, after every probe input ended.
            host.release_in_order(probe_tasks.get());
            probe_source.in_order();
        }
        let accepted = self.tcp_probe.clone().map(|tcp_probe| {
            Arc::new(move |rows| tcp_probe.accepted(rows)) as Arc<dyn Fn(usize) + Send + Sync>
        });
        let result = host.outlet::<JoinTypes>(probe_tasks.get(), &memory, accepted);
        let statement = host.statement().clone();
        let template = self.template.clone();
        let producer = async move {
            let produced = async {
                let spilling = spill.map(|service| {
                    let limit = statement.session_tracker().get_bytes_limit();
                    let target = usize::try_from(limit)
                        .ok()
                        .filter(|&n| n > 0)
                        .map_or(usize::MAX, |n| (n / 2).max(1));
                    let tracker = statement.session_tracker().clone();
                    // Test switches, only in this crate's tests and
                    // `tiforth-count-test` builds (#216): a forced spill, and
                    // the build's eviction target in bytes instead of half
                    // the quota. The request rule is unchanged.
                    #[cfg(any(test, feature = "tiforth-count-test"))]
                    let force =
                        std::env::var("TIFORTH_HASHJOIN_FORCE_SPILL").as_deref() == Ok("on");
                    #[cfg(not(any(test, feature = "tiforth-count-test")))]
                    let force = false;
                    #[cfg(any(test, feature = "tiforth-count-test"))]
                    let target = spill_target(std::env::var("TIFORTH_HASHJOIN_SPILL_TARGET"))
                        .unwrap_or(target);
                    let statement = statement.clone();
                    HashJoinSpill {
                        service,
                        target_build_bytes: NonZeroUsize::new(target).unwrap(),
                        max_page_rows: output_rows,
                        max_restore_rounds: 4,
                        requested: Arc::new(move || {
                            force || (limit > 0 && tracker.bytes_consumed() > limit / 2)
                        }),
                        check_cancel: Arc::new(move || {
                            check(&statement).map_err(|error| {
                                arrow_schema::ArrowError::ComputeError(format!("{error:?}"))
                            })
                        }),
                    }
                });
                let join = Arc::new(template.instance(memory, Default::default(), spilling)?);
                let context = context::<JoinTypes>();
                let pipeline = Pipeline::new(
                    "join-build",
                    vec![PipelineChannel::new(build_source, vec![])],
                    Arc::new(TracedBuild {
                        join: join.clone(),
                        trace: trace(Stage::Build),
                    }),
                );
                host.run(&pipeline, build_tasks.get(), &context).await?;
                let probe = join.probe()?;
                drop(pipeline);
                drop(join);
                // The probe side opens only after the actual publish
                // continuation succeeds.
                published.store(true, Ordering::Release);
                eprintln!("HASHJOIN published id={id}");
                let pipeline = Pipeline::new(
                    "join-probe",
                    vec![PipelineChannel::new(
                        probe_source,
                        vec![Arc::new(TracedProbe {
                            probe,
                            trace: trace(Stage::Probe),
                        })],
                    )],
                    result,
                );
                // The restore stage after probing runs at this DOP too.
                host.run(&pipeline, probe_tasks.get(), &context).await?;
                Ok::<(), JoinError>(())
            }
            .await;
            host.join().await;
            produced.map_err(|error| diagnostic(host.statement(), error.to_string()))
        };
        run.spawn(producer);
        self.run = Some(run);
        Ok(())
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        if let Some(tcp_probe) = &self.tcp_probe {
            tcp_probe.before_first_fetch()?;
        }
        req.grow_and_reset(self.meta.max_chunk_size());
        let run = self
            .run
            .as_mut()
            .ok_or_else(|| ExecError::internal("TiForth HashJoin is not open"))?;
        let result = run.write_next(
            PageOutput::original(&self.output_schema),
            self.meta.ret_field_types(),
            req,
            &self.boundary,
        );
        // The join's own reads since the last Next are this Next's input, as
        // Window's (`SqlPush::next`); HashJoin's units count rows, not cells.
        let read = self.read_charge.swap(0, Ordering::AcqRel);
        if let Some(acc) = (read > 0)
            .then(tidb_executor_internal_exec::ruv2::current_next_io_acc)
            .flatten()
        {
            acc.add_input(read, 0);
        }
        if let Err(error) = &result {
            run.stop(Some(error.clone()));
        }
        result
    }

    fn close(&mut self) -> Result<(), ExecError> {
        let Some(run) = self.run.take() else {
            return Ok(());
        };
        if let Some(rows) = run.ordered_tail_rows() {
            // The rows the restore after probing delivered after every
            // probe input, out of V1's probe order.
            eprintln!("HASHJOIN ordered_tail id={} rows={rows}", self.id);
            sql_proof_trace!(
                "TiForth experimental SQL HashJoin ordered_tail id={} rows={rows}",
                self.id
            );
        }
        drop(run);
        let joined = self.reopened.as_ref().map_or(Ok(()), ReopenRounds::wait);
        let close = |reader: &Arc<Mutex<Reader>>| {
            tidb_driver_error::panic_recovery::recover_executor_panic(|| lock(reader).close())
        };
        let left = close(&self.readers[0]);
        let right = close(&self.readers[1]);
        if let Some(service) = self.spill.take() {
            service.drain();
            let (writes, reads, peak, live) = service.stats();
            eprintln!(
                "HASHJOIN spill id={} writes={writes} reads={reads} peak={peak} live={live}",
                self.id
            );
        }
        let account = self.statement.tiforth_account();
        account.with_tracker(|tracker| {
            eprintln!(
                "HASHJOIN close id={} statement_bytes={} released={} session_bytes={}",
                self.id,
                tracker.bytes_consumed(),
                tracker.bytes_released(),
                self.statement.session_tracker().bytes_consumed(),
            );
        });
        if let Some(tcp_probe) = self.tcp_probe.take() {
            tcp_probe.closed();
        }
        joined.and(left).and(right)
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

impl Drop for SqlHashJoin {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// `TIFORTH_HASHJOIN_SPILL_TARGET`: a positive byte count overrides the
/// build's eviction target (a test switch, for a partial spill without a
/// quota). Unset, it has no effect; any other value has none either, and
/// says so in one trace line.
#[cfg(any(test, feature = "tiforth-count-test"))]
fn spill_target(value: Result<String, std::env::VarError>) -> Option<usize> {
    let value = match value {
        Err(std::env::VarError::NotPresent) => return None,
        Err(std::env::VarError::NotUnicode(value)) => format!("{value:?}"),
        Ok(value) => match value.parse::<usize>() {
            Ok(bytes) if bytes > 0 => return Some(bytes),
            _ => value,
        },
    };
    eprintln!("HASHJOIN spill_target ignored value={value:?}: not a positive byte count");
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    // The probe side ends on an empty build only for a join type whose
    // output is then necessarily empty: today the inner join alone. A join
    // type bound later must not inherit the short-circuit.
    #[test]
    fn only_an_inner_join_ends_its_probe_on_an_empty_build() {
        use LogicalJoinType::*;
        for join_type in [
            Inner,
            LeftOuter,
            RightOuter,
            Semi,
            AntiSemi,
            LeftOuterSemi,
            AntiLeftOuterSemi,
        ] {
            assert_eq!(
                empty_build_empties_output(join_type),
                join_type == Inner,
                "{join_type:?}"
            );
        }
    }

    // `TIFORTH_HASHJOIN_SPILL_TARGET` takes effect only as a positive byte
    // count; unset, zero or garbage leave the quota's target.
    #[test]
    fn the_spill_target_switch_takes_only_a_positive_byte_count() {
        use std::env::VarError;
        assert_eq!(spill_target(Ok("4096".into())), Some(4096));
        assert_eq!(spill_target(Ok("1".into())), Some(1));
        assert_eq!(spill_target(Err(VarError::NotPresent)), None);
        for garbage in ["0", "-1", "", "4k", " 4096", "4096.0", "on"] {
            assert_eq!(spill_target(Ok(garbage.into())), None, "{garbage:?}");
        }
        assert_eq!(
            spill_target(Err(VarError::NotUnicode(std::ffi::OsString::from("x")))),
            None
        );
    }
}

#[cfg(test)]
#[path = "tiforth_sql_hashjoin_stale_read_tests.rs"]
mod stale_read_tests;
