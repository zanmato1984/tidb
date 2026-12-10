//! Disposable SQL adapter for the library HashJoin BP operator.

use super::*;
use super::host_run::{context, HostError, NativeRead, RunOptions, StatementRun};
use crate::driver::physical_builder::tiforth_sql_count::spill_io::NativeSpill;
use crate::tiforth_hashjoin_tcp_probe::Probe;
use broken_pipeline::{
    CompileError, Continuation, PipeOperator, Pipeline, PipelineChannel, PipelineTypes,
    SharedSourceOp, SinkOperator, SourceOperator, Task, TaskGroup, TaskStatus,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tidb_planner_core_operator_physicalop::PhysicalHashJoin;
use tiforth_operator::hash_join::{
    BuildSide, HashJoin, HashJoinError, HashJoinExecution, HashJoinPlan, HashJoinProbe,
    HashJoinSpill, InputColumn, JoinConditions, JoinKey, JoinMode, OutputColumn,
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
    type Batch = Page;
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

fn bind_input(plan: &PhysicalPlan, key: &Column) -> Option<InputBinding> {
    if !matches!(plan, PhysicalPlan::TableReader(_)) {
        return None;
    }
    let native = plan_schema(plan).ok()?;
    let [_, _] = native.columns.as_slice() else {
        return None;
    };
    let key = native
        .columns
        .iter()
        .position(|col| col.unique_id == key.unique_id)?;
    let id = 1 - key;
    let key_ty = native.columns[key].ret_type.as_ref()?;
    let id_ty = native.columns[id].ret_type.as_ref()?;
    let signed_bigint = |ty: &FieldType| {
        ty.code() == tidb_datatype::FieldTypeCode::LongLong && !ty.is_unsigned() && !ty.is_array()
    };
    if !signed_bigint(key_ty) || !signed_bigint(id_ty) || !nullable(key_ty) || nullable(id_ty) {
        return None;
    }
    let fields: Vec<_> = native
        .columns
        .iter()
        .enumerate()
        .map(|(slot, column)| Field::new(column.orig_name.clone(), DataType::Int64, slot == key))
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
    output_schema: SchemaRef,
    output: Box<[OutputColumn]>,
}

pub(in crate::driver::physical_builder) fn bind(
    plan: &PhysicalPlan,
    join: &PhysicalHashJoin,
    ctx: &crate::StmtContext,
) -> Option<JoinBinding> {
    if !ctx.statement_memory().allows_tiforth_page_budget()
        || ctx.executor_concurrency() != 1
        || ctx.projection_concurrency() != 1
        || join.concurrency != 1
        || join.join_type != LogicalJoinType::Inner
        || join.is_null_eq.iter().any(|&value| value)
        || !join.na_equal_conditions.is_empty()
        || !join.left_conditions.is_empty()
        || !join.right_conditions.is_empty()
        || !join.other_conditions.is_empty()
        || !join.default_values.is_empty()
        || join.inner_child_idx > 1
    {
        return None;
    }
    let [equal] = join.equal_conditions.as_slice() else {
        return None;
    };
    if equal.pb_code() != ScalarFuncSig::EqInt {
        return None;
    }
    let [left_key] = join.left_join_keys.as_slice() else {
        return None;
    };
    let [right_key] = join.right_join_keys.as_slice() else {
        return None;
    };
    let [left, right] = plan.children() else {
        return None;
    };
    let inputs = [bind_input(left, left_key)?, bind_input(right, right_key)?];
    let left_schema = plan_schema(left).ok()?;
    let right_schema = plan_schema(right).ok()?;
    let offsets =
        physical_join_output_offsets(plan, join.join_type, &left_schema, &right_schema).ok()?;
    let [left_key, right_key] = inputs.each_ref().map(|binding| binding.key);
    let left_id = 1 - left_key;
    let right_id = 1 - right_key;
    let mut output_map = [0; 4];
    output_map[left_id] = 0;
    output_map[left_key] = 1;
    output_map[2 + right_id] = 2;
    output_map[2 + right_key] = 3;
    let output_offsets: Vec<_> = offsets.iter().map(|&slot| output_map[slot]).collect();
    let output_schema = Arc::new(
        ArrowSchema::new(vec![
            Field::new("lid", DataType::Int64, false),
            Field::new("lk", DataType::Int64, true),
            Field::new("rid", DataType::Int64, false),
            Field::new("rk", DataType::Int64, true),
        ])
        .project(&output_offsets)
        .ok()?,
    );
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
    Some(JoinBinding {
        inputs,
        input_ids: [left.id(), right.id()],
        build: join.inner_child_idx ^ usize::from(join.use_outer_to_build),
        output_offsets,
        output_schema,
        output,
    })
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
    // Host parity: the build index's first grant is refused.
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
                        if let Some(statement) = &fail_build {
                            tidb_tiforth_statement::host_parity_limit_next_grant(statement);
                        }
                    }
                    let result = step.run(ctx, task);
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
        page: Option<Page>,
    ) -> Result<OpOutput<Page>, JoinError> {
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
        page: Option<Page>,
    ) -> Result<OpOutput<Page>, JoinError> {
        self.probe.pipe(ctx, task, page)
    }

    fn has_drain(&self) -> bool {
        PipeOperator::<JoinTypes>::has_drain(&self.probe)
    }

    fn drain(
        &self,
        ctx: &TaskContext<JoinTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Page>, JoinError> {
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
    ) -> Result<OpOutput<Page>, JoinError> {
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
            self.native.open(&scope.statement, id)?;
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
        lock(&self.reader).read(&self.memory, &self.scope)
    }
}

pub(in crate::driver::physical_builder) enum BuiltJoin {
    Delegated(Box<dyn Executor>),
    Native([Box<dyn Executor>; 2]),
}

pub(in crate::driver::physical_builder) fn executor(
    binding: JoinBinding,
    mut readers: [Box<dyn Executor>; 2],
    meta: ExecutorMeta,
    ctx: &crate::StmtContext,
    id: i32,
) -> BuiltJoin {
    // A physical TableReader can still be wrapped by a host that buffers or
    // rebuilds its ranges. Preserve the already-built native children on fallback.
    if !readers.iter_mut().all(|reader| {
        reader
            .union_scan_reader()
            .and_then(|reader| reader.downcast_mut::<crate::table_reader::TableReaderExecutor>())
            .is_some_and(|reader| reader.supports_tiforth_input())
    }) {
        return BuiltJoin::Native(readers);
    }
    let scoped = ctx.clone().with_coprocessor_worker_scope();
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
        output,
    } = binding;
    let [left, right] = readers;
    let [left_id, right_id] = input_ids;
    let [left_binding, right_binding] = inputs;
    let make_reader = |reader, id, binding| {
        Arc::new(Mutex::new(Reader {
            id,
            binding,
            native: Source {
                reader,
                input: None,
                read_trace: false,
            },
            needs_close: false,
        }))
    };
    eprintln!(
        "HASHJOIN binding id={id} left={left_id} right={right_id} build={} output={output_offsets:?}",
        input_ids[build]
    );
    BuiltJoin::Delegated(Box::new(SqlHashJoin {
        readers: [
            make_reader(left, left_id, left_binding),
            make_reader(right, right_id, right_binding),
        ],
        id,
        build,
        output_schema,
        output,
        statement: scoped.statement_memory(),
        spill: None,
        meta,
        run: None,
        tcp_probe: None,
    }))
}

struct SqlHashJoin {
    readers: [Arc<Mutex<Reader>>; 2],
    id: i32,
    build: usize,
    output_schema: SchemaRef,
    output: Box<[OutputColumn]>,
    statement: crate::StatementMemory,
    spill: Option<Arc<NativeSpill>>,
    meta: ExecutorMeta,
    run: Option<StatementRun>,
    tcp_probe: Option<Arc<Probe>>,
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
        let build_side = if build == 0 {
            BuildSide::Left
        } else {
            BuildSide::Right
        };
        let output_rows =
            NonZeroUsize::new(self.meta.max_chunk_size()).expect("nonempty host chunks");
        let [left, right] = self
            .readers
            .each_ref()
            .map(|reader| lock(reader).binding.clone());
        let keys = Box::new([JoinKey::equal(left.key, right.key)]);
        // Declare both inputs with the readers' own TiDB column types.
        let [left_declared, right_declared] = self.readers.each_ref().map(|reader| {
            let reader = lock(reader);
            let fields = input_fields(reader.native.reader.as_ref())
                .ok_or_else(|| ExecError::internal("TiForth HashJoin input schema mismatch"))?;
            let schema =
                LogicalSchema::new(&fields, [0; 32]).map_err(|e| diagnostic(&self.statement, e))?;
            Ok::<_, ExecError>(RecordBatchLayout::new(schema))
        });
        let plan = HashJoinPlan {
            mode: JoinMode::Inner,
            build_side,
            inputs: [left.schema, right.schema],
            keys,
            conditions: JoinConditions {
                declared_inputs: Some([left_declared?, right_declared?]),
                ..Default::default()
            },
            output: self.output.clone(),
            output_schema: self.output_schema.clone(),
        };
        // Use the statement's configured temporary storage. The native join's
        // restore target leaves half the query quota for other working memory.
        let spill = self
            .statement
            .tmp_storage_on_oom()
            .then(|| NativeSpill::new(&self.statement, i64::from(self.id)))
            .flatten()
            .map(Arc::new);
        self.spill.clone_from(&spill);
        let fail_build = (std::env::var("TIFORTH_HASHJOIN_FAIL_BUILD").as_deref() == Ok("on"))
            .then(|| self.statement.clone());
        let trace = move |stage| GroupTrace {
            id,
            stage,
            fail_build: fail_build.clone(),
        };
        let run = StatementRun::open(
            &self.statement,
            id,
            RunOptions {
                on_demand: false,
                quiet: super::untraced(),
                report_help: true,
                step_events: true,
                fill: 0,
            },
        );
        let host = run.host("tidb-tiforth-hashjoin-reader", 2);
        let published = Arc::new(AtomicBool::new(false));
        let input = |side: usize, published: Option<Arc<AtomicBool>>| {
            host.input::<JoinTypes>(
                "tidb-hashjoin-reader",
                Arc::new(Mutex::new(JoinRead {
                    reader: self.readers[side].clone(),
                    memory: memory.clone(),
                    scope: host.reader_scope().clone(),
                    published,
                })),
            )
        };
        let build_source = input(build, None);
        let probe_source = input(probe, Some(published.clone()));
        let accepted = self.tcp_probe.clone().map(|tcp_probe| {
            Arc::new(move |rows| tcp_probe.accepted(rows)) as Arc<dyn Fn(usize) + Send + Sync>
        });
        let result = host.outlet::<JoinTypes>(1, accepted);
        let statement = self.statement.clone();
        let producer = async move {
            let produced = async {
                let execution = HashJoinExecution {
                    build_tasks: NonZeroUsize::MIN,
                    probe_tasks: NonZeroUsize::MIN,
                    probe_channels: Box::new([0]),
                    output_rows,
                };
                let join = Arc::new(if let Some(service) = spill {
                    let limit = statement.session_tracker().get_bytes_limit();
                    let target = usize::try_from(limit)
                        .ok()
                        .filter(|&n| n > 0)
                        .map_or(usize::MAX, |n| (n / 2).max(1));
                    let tracker = statement.session_tracker().clone();
                    let force =
                        std::env::var("TIFORTH_HASHJOIN_FORCE_SPILL").as_deref() == Ok("on");
                    let statement = statement.clone();
                    HashJoin::bind_with_spill(
                        plan,
                        execution,
                        memory.clone(),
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
                        },
                    )?
                } else {
                    HashJoin::bind(plan, execution, memory.clone())?
                });
                let context = context::<JoinTypes>();
                let pipeline = Pipeline::new(
                    "join-build",
                    vec![PipelineChannel::new(build_source, vec![])],
                    Arc::new(TracedBuild {
                        join: join.clone(),
                        trace: trace(Stage::Build),
                    }),
                );
                host.run(&pipeline, 1, &context).await?;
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
                host.run(&pipeline, 1, &context).await?;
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
        let result = run.write_next(&self.output_schema, self.meta.ret_field_types(), req);
        if let Err(error) = &result {
            run.stop(Some(error.clone()));
        }
        result
    }

    fn close(&mut self) -> Result<(), ExecError> {
        let Some(run) = self.run.take() else {
            return Ok(());
        };
        drop(run);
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
        left.and(right)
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
