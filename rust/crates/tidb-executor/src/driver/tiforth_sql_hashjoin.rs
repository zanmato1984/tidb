//! Disposable SQL adapter for the library HashJoin BP operator.

use super::*;
use crate::tiforth_hashjoin_tcp_probe::Probe;
use crate::driver::physical_builder::tiforth_sql_count::spill_io::NativeSpill;
use broken_pipeline::{
    Awaiter, Pipeline, PipelineChannel, PipelineTypes, SharedAwaiter, SharedResumer, SinkOperator,
    SourceOperator, Task, TaskGroup, compile,
};
use broken_pipeline_schedule::detail::SingleThreadResumer;
use futures::channel::mpsc as async_channel;
use futures::{StreamExt, future::join};
use std::any::Any;
use tidb_planner_core_operator_physicalop::PhysicalHashJoin;
use tiforth_operator::hash_join::HashJoinSpill;
use tiforth_operator::hash_join::{
    BuildSide, HashJoin, HashJoinError, HashJoinExecution, HashJoinPlan, InputColumn, JoinKey,
    JoinMode, OutputColumn,
};
use tiforth_pipeline::cpu::{CpuGroupRun, CpuRunError, GroupNotify, GroupWait};
use tiforth_pipeline::{SinkCompletion, SourceStageError, feed_compiled_stages};

#[derive(Debug)]
enum JoinError {
    Operator(HashJoinError),
    Protocol(&'static str),
    Cancelled,
    Host(&'static str),
}

impl std::fmt::Display for JoinError {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Operator(error) => write!(fmt, "{error:?}"),
            Self::Protocol(error) | Self::Host(error) => fmt.write_str(error),
            Self::Cancelled => fmt.write_str("HashJoin cancelled"),
        }
    }
}

impl From<HashJoinError> for JoinError {
    fn from(error: HashJoinError) -> Self {
        Self::Operator(error)
    }
}

impl From<SourceStageError> for JoinError {
    fn from(_: SourceStageError) -> Self {
        Self::Protocol("join expects frontend-only sources")
    }
}

#[derive(Clone)]
struct JoinTypes;

impl PipelineTypes for JoinTypes {
    type Batch = Page;
    type Error = JoinError;
    type Context = ();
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

// Only one BP task runs in each stage. It parks before issuing another
// request, so one native operation is in flight even while the host is full.
type Response = Arc<Mutex<Option<Option<Page>>>>;
type Requests = async_channel::UnboundedSender<Request>;

enum Request {
    Read {
        side: usize,
        response: Response,
        ready: SharedResumer,
    },
    Write {
        page: Page,
        ready: SharedResumer,
    },
}

struct Input {
    side: usize,
    requests: Requests,
    response: Response,
}

impl SourceOperator<JoinTypes> for Input {
    fn name(&self) -> &str {
        "tidb-hashjoin-reader"
    }

    fn source(
        &self,
        ctx: &TaskContext<JoinTypes>,
        _: ThreadId,
    ) -> Result<OpOutput<Page>, JoinError> {
        if let Some(page) = lock(&self.response).take() {
            return Ok(match page {
                Some(page) => OpOutput::SourcePipeHasMore(page),
                None => OpOutput::Finished(None),
            });
        }
        let ready = ctx.make_resumer()?;
        self.requests
            .unbounded_send(Request::Read {
                side: self.side,
                response: self.response.clone(),
                ready: ready.clone(),
            })
            .map_err(|_| JoinError::Host("reader service closed"))?;
        Ok(OpOutput::Blocked(ready))
    }
}

struct Output(Requests);

impl SinkOperator<JoinTypes> for Output {
    fn name(&self) -> &str {
        "tidb-hashjoin-outlet"
    }

    fn sink(
        &self,
        ctx: &TaskContext<JoinTypes>,
        _: ThreadId,
        page: Option<Page>,
    ) -> Result<OpOutput<Page>, JoinError> {
        // BP retries a parked sink with no batch. Only the host outlet owns
        // the offered batch by then.
        let Some(page) = page else {
            return Ok(OpOutput::PipeSinkNeedsMore);
        };
        let ready = ctx.make_resumer()?;
        self.0
            .unbounded_send(Request::Write {
                page,
                ready: ready.clone(),
            })
            .map_err(|_| JoinError::Host("outlet service closed"))?;
        Ok(OpOutput::Blocked(ready))
    }
}

struct Wait(SharedResumer);

impl Awaiter for Wait {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Wait {
    fn from_bp(wait: &SharedAwaiter) -> Result<&Self, JoinError> {
        wait.as_any()
            .downcast_ref::<Self>()
            .ok_or(JoinError::Protocol("unexpected HashJoin awaiter"))
    }
}

struct Waits;

impl GroupWait<JoinError> for Waits {
    fn is_ready(&self, wait: &SharedAwaiter) -> Result<bool, JoinError> {
        Ok(Wait::from_bp(wait)?.0.is_resumed())
    }

    fn watch(&self, wait: &SharedAwaiter, notify: GroupNotify) -> Result<(), JoinError> {
        Wait::from_bp(wait)?
            .0
            .as_any()
            .downcast_ref::<SingleThreadResumer>()
            .ok_or(JoinError::Protocol("unexpected HashJoin resumer"))?
            .add_callback(move || notify.notify());
        Ok(())
    }
}

struct GroupDriver {
    id: i32,
    scope: Arc<ReaderScope>,
    context: TaskContext<JoinTypes>,
    probe_read: Arc<std::sync::atomic::AtomicBool>,
    fail_build: bool,
}

impl GroupDriver {
    async fn run_pipeline(
        &self,
        stage: Stage,
        pipeline: &Pipeline<JoinTypes>,
    ) -> Result<(), JoinError> {
        let pipeline = compile(pipeline, 1);
        let run = |group| self.run(stage, group);
        SinkCompletion::try_new(pipeline.sink())
            .map_err(|_| JoinError::Protocol("join expects frontend-only sinks"))?
            .after_feed(feed_compiled_stages(&pipeline, &run), |group| {
                run(group.clone())
            })
            .await
    }

    async fn run(&self, stage: Stage, mut group: TaskGroup<JoinTypes>) -> Result<(), JoinError> {
        let id = self.id;
        let name = group.name().to_owned();
        let continuation = group.continuation().map(|step| step.name().to_owned());
        eprintln!("HASHJOIN group id={id} stage={stage:?} name={name}");
        if matches!(stage, Stage::Probe)
            && !self
                .probe_read
                .swap(true, std::sync::atomic::Ordering::Release)
        {
            // The finalized build exposes the probe only after the actual
            // OneKey64 publish continuation succeeds.
            eprintln!("HASHJOIN published id={id}");
        }
        if self.fail_build && name == "join-build-frontend" {
            let step = group.task().clone();
            let task = Task::with_hint(
                step.name().to_owned(),
                {
                    let step = step.clone();
                    move |ctx, task| {
                        tidb_tiforth_statement::host_parity_limit_next_grant();
                        let result = step.run(ctx, task);
                        if let Some((site, bytes)) =
                            tidb_tiforth_statement::host_parity_take_refusal()
                        {
                            eprintln!("HASHJOIN build_refused id={id} site={site} bytes={bytes}");
                        }
                        result
                    }
                },
                step.hint(),
            );
            group = TaskGroup::with_continuation(
                name.clone(),
                task,
                group.num_tasks(),
                group
                    .continuation()
                    .expect("OneKey64 publish continuation")
                    .clone(),
            );
        }
        let result = CpuGroupRun::<1>::default()
            .run(&group, &self.context, &Waits, || {
                self.scope
                    .outlet
                    .check_producer()
                    .map_err(|_| JoinError::Cancelled)?;
                check(&self.scope.statement).map_err(|_| JoinError::Cancelled)
            })
            .await;
        match result {
            Ok(()) => {
                if let Some(continuation) = continuation {
                    eprintln!("HASHJOIN continued id={id} stage={stage:?} name={continuation}");
                }
                eprintln!("HASHJOIN group_done id={id} stage={stage:?} name={name}");
                Ok(())
            }
            Err(CpuRunError::Callback(error)) => Err(error),
            Err(CpuRunError::Cancelled) => Err(JoinError::Cancelled),
            Err(_) => Err(JoinError::Protocol("cannot run the OneKey64 CPU group")),
        }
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

async fn serve(
    mut requests: async_channel::UnboundedReceiver<Request>,
    readers: &[Arc<Mutex<Reader>>; 2],
    probe: usize,
    probe_read: Arc<std::sync::atomic::AtomicBool>,
    scope: &Arc<ReaderScope>,
    memory: &HostMemory,
    tcp_probe: Option<Arc<Probe>>,
) {
    let pool = LanePool::new("tidb-tiforth-hashjoin-reader", 1);
    while let Some(request) = requests.next().await {
        match request {
            Request::Read {
                side,
                response,
                ready,
            } => {
                let page = async {
                    if side == probe && !probe_read.load(std::sync::atomic::Ordering::Acquire) {
                        return Err(ExecError::internal("HashJoin probed before publication"));
                    }
                    let reader = readers[side].clone();
                    let memory = memory.clone();
                    let scope = scope.clone();
                    let labels = labels::goroutine_labels();
                    let (reply, receive) = oneshot::channel();
                    pool.submit(move || {
                        let result =
                            tidb_driver_error::panic_recovery::recover_worker_panic(|| {
                                with_worker_labels(labels.as_ref(), || {
                                    lock(&reader).read(&memory, &scope)
                                })
                            });
                        let _ = reply.send(result);
                    })
                    .map_err(|_| ExecError::internal("HashJoin native reader pool closed"))?;
                    receive
                        .await
                        .map_err(|_| ExecError::internal("HashJoin reader did not return"))?
                }
                .await;
                match page {
                    Ok(page) => *lock(&response) = Some(page),
                    Err(error) => scope.outlet.fail_producer(&scope.statement, error),
                }
                ready.resume();
            }
            Request::Write { page, ready } => {
                let rows = page.num_rows();
                let result = scope.outlet.publish(page, &scope.statement).await;
                if let (Ok(_), Some(tcp_probe)) = (&result, &tcp_probe) {
                    tcp_probe.accepted(rows);
                }
                if let Err(error) = result {
                    scope.outlet.fail_producer(&scope.statement, error);
                }
                ready.resume();
            }
        }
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
    run: Option<Run>,
    tcp_probe: Option<Arc<Probe>>,
}

impl Executor for SqlHashJoin {
    fn open(&mut self) -> Result<(), ExecError> {
        self.close()?;
        check(&self.statement)?;
        self.tcp_probe = Probe::new(&self.statement);
        let memory = tidb_tiforth_statement::bind_page(&self.statement)
            .map_err(|error| diagnostic(&self.statement, error))?;
        let outlet = Arc::new(Outlet::new(
            self.id,
            Proof::Off,
            Arc::new(ProjectionOutputMemory::default()),
        ));
        self.statement.renew_coprocessor_worker_scope();
        let scope = Arc::new(ReaderScope {
            statement: self.statement.clone(),
            outlet: outlet.clone(),
            partition_wakes: None,
        });
        let kill_subscription = scope.subscribe();
        let (complete, done) = mpsc::channel();
        let (send, receive) = async_channel::unbounded();
        let build = self.build;
        let probe = 1 - build;
        let build_side = if build == 0 {
            BuildSide::Left
        } else {
            BuildSide::Right
        };
        let output_rows =
            NonZeroUsize::new(self.meta.max_chunk_size()).expect("nonempty host chunks");
        let input = |side| {
            Arc::new(Input {
                side,
                requests: send.clone(),
                response: Default::default(),
            })
        };
        let build_source = input(build);
        let probe_source = input(probe);
        let result = Arc::new(Output(send));
        let readers = self.readers.clone();
        let tcp_probe = self.tcp_probe.clone();
        let output_schema = self.output_schema.clone();
        let [left, right] = readers
            .each_ref()
            .map(|reader| lock(reader).binding.clone());
        let keys = Box::new([JoinKey::equal(left.key, right.key)]);
        let plan = HashJoinPlan {
            mode: JoinMode::Inner,
            build_side,
            inputs: [left.schema, right.schema],
            keys,
            conditions: Default::default(),
            output: self.output.clone(),
            output_schema,
        };
        let driver = GroupDriver {
            id: self.id,
            scope: scope.clone(),
            context: TaskContext::new(
                (),
                Arc::new(|| Ok(Arc::new(SingleThreadResumer::default()))),
                Arc::new(|resumers| {
                    let [event]: [SharedResumer; 1] = resumers.try_into().map_err(|_| {
                        JoinError::Protocol("a OneKey64 channel must wait on one event")
                    })?;
                    Ok(Arc::new(Wait(event)))
                }),
            ),
            probe_read: Default::default(),
            fail_build: std::env::var("TIFORTH_HASHJOIN_FAIL_BUILD").as_deref() == Ok("on"),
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
        let statement = self.statement.clone();
        let producer_scope = scope.clone();
        let producer = async move {
            let run = async {
                let execution = HashJoinExecution {
                    build_tasks: NonZeroUsize::MIN,
                    probe_tasks: NonZeroUsize::MIN,
                    probe_channels: Box::new([0]),
                    output_rows,
                };
                let build = Arc::new(if let Some(service) = spill {
                    let limit = statement.session_tracker().get_bytes_limit();
                    let target = usize::try_from(limit)
                        .ok()
                        .filter(|&n| n > 0)
                        .map_or(usize::MAX, |n| (n / 2).max(1));
                    let tracker = statement.session_tracker().clone();
                    let force =
                        std::env::var("TIFORTH_HASHJOIN_FORCE_SPILL").as_deref() == Ok("on");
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
                let pipeline = Pipeline::new(
                    "join-build",
                    vec![PipelineChannel::new(build_source, vec![])],
                    build.clone(),
                );
                driver.run_pipeline(Stage::Build, &pipeline).await?;
                let probe = build.probe()?;
                drop(pipeline);
                drop(build);

                let pipeline = Pipeline::new(
                    "join-probe",
                    vec![PipelineChannel::new(probe_source, vec![Arc::new(probe)])],
                    result,
                );
                driver.run_pipeline(Stage::Probe, &pipeline).await
            };
            let service = serve(
                receive,
                &readers,
                probe,
                driver.probe_read.clone(),
                &producer_scope,
                &memory,
                tcp_probe,
            );
            let (result, ()) = join(run, service).await;
            if let Err(error) = result {
                return Err(diagnostic(&producer_scope.statement, error.to_string()));
            }
            Ok(())
        };
        let producer = with_producer_labels(AssertUnwindSafe(producer).catch_unwind());
        let producer_scope = scope.clone();
        let future = async move {
            let result = producer
                .await
                .unwrap_or_else(|_| Err(ExecError::internal("TiForth HashJoin producer panicked")));
            if let Err(error) = result {
                producer_scope
                    .outlet
                    .fail_producer(&producer_scope.statement, error);
            }
            producer_scope
                .outlet
                .finish(1, false, StageCounts::default());
            let _ = complete.send(());
        }
        .boxed();
        self.run = Some(Run {
            // The window TCP fixture's probe never attaches to a HashJoin.
            tcp_probe: None,
            scope,
            kill_subscription: Some(kill_subscription),
            done,
            proof: Proof::Off,
        });
        HostTask::enqueue(&Arc::new(HostTask {
            state: Mutex::new(PollState {
                future: Some(future),
                notified: false,
            }),
            outlet,
        }));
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
            &self.statement,
            &self.output_schema,
            self.meta.ret_field_types(),
            req,
        );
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
