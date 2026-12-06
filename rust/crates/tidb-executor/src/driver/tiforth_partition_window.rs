//! The normal SQL Window path for a native Sort over an unordered TiKV reader.
//! The native outer Sort restores the query's output order across local buckets.

use super::*;
use broken_pipeline::{
    Awaiter, OpOutput, Pipeline, PipelineChannel, SharedAwaiter, SharedResumer, SharedSinkOp,
    SharedSourceOp, SinkOperator, SourceOperator, TaskContext, TaskGroup, TaskHintType, TaskId,
    TaskStatus,
};
use broken_pipeline_schedule::detail::CallbackResumer;
use futures::channel::mpsc as async_channel;
use futures::StreamExt;
use std::any::Any;
use std::task::Waker;
use tiforth_functions::window::frame::{FrameBound, WindowFrame};
use tiforth_functions::window::RowsBound;
use tiforth_operator::repartition::{
    BucketSource, HashRepartition, ProducerLease, RepartitionCancelled,
};
use tiforth_operator::sort::{
    NullPlacement, Sort, SortDirection, SortKey, SortKeyType, SortPlan, SortScope,
};
use tiforth_operator::spill::{poll_spill, SpillFuture, SpillPoll};
use tiforth_pipeline::cpu::{GroupNotify, GroupWait};
use tiforth_pipeline::dispatch::{DispatchError, DispatchHost, PipelineRun};
use tiforth_pipeline::CompletedSink;

const BUCKETS: NonZeroUsize = NonZeroUsize::new(2).unwrap();
const QUEUE_PAGES: usize = 1;

type BpContext = TaskContext<ArrowTypes>;
type OpResult = Result<OpOutput<Page>, ArrowError>;

pub(in crate::driver::physical_builder) struct PartitionWindowBinding {
    pub(super) window: window::WindowBinding,
    sort: Sort,
    keys: [usize; 2],
    pub(super) sort_id: i32,
}

pub(in crate::driver::physical_builder) fn reader_plan(
    sort: &PhysicalPlan,
) -> Option<&PhysicalPlan> {
    let PhysicalPlan::Sort(order) = sort else {
        return None;
    };
    let [reader_plan] = sort.children() else {
        return None;
    };
    let PhysicalPlan::TableReader(reader) = reader_plan else {
        return None;
    };
    let Some(PhysicalPlan::TableScan(scan)) = reader.table_plan.as_deref() else {
        return None;
    };
    (reader.store_type == tidb_kv::store_type::StoreType::TiKv
        && !order.is_partial_sort
        && !scan.keep_order
        && !scan.is_partition
        && !scan.is_temporary
        && scan.dynamic_partition_access.is_none()
        && scan.access_condition.is_empty()
        && scan.filter_condition.is_empty()
        && (scan.ranges.is_empty() || scan.ranges.iter().all(|range| range.is_full_range(false))))
    .then_some(reader_plan)
}

impl PartitionWindowBinding {
    pub(in crate::driver::physical_builder) fn bind(
        native: &tidb_executor_windows::WindowPlan,
        sort_plan: &PhysicalPlan,
        reader: &ExecutorMeta,
        result: &ExecutorMeta,
        ctx: &crate::StmtContext,
    ) -> Option<Self> {
        let PhysicalPlan::Sort(sort) = sort_plan else {
            return None;
        };
        let [Expression::Column(partition)] = native.partition_by.as_slice() else {
            return None;
        };
        let [(order, false)] = native.order_by.as_slice() else {
            return None;
        };
        let [group_item, order_item] = sort.by_items.as_slice() else {
            return None;
        };
        let is_key = |item: &Expression, column: &tidb_expr::column::Column| matches!(item, Expression::Column(key) if key.unique_id == column.unique_id);
        if group_item.desc
            || order_item.desc
            || !is_key(&group_item.expr, partition)
            || !is_key(&order_item.expr, order)
        {
            return None;
        }
        let fields = reader.ret_field_types();
        if fields
            .iter()
            .any(|ty| ty.code() != FieldTypeCode::LongLong || ty.is_unsigned())
        {
            return None;
        }
        let window =
            window::WindowBinding::bind_input(native, reader.schema(), fields, result, ctx)?;
        let json = window.json_binding()?;
        let WindowFrame::Rows {
            start: FrameBound::Bounded(RowsBound::Following(start)),
            end: FrameBound::Bounded(RowsBound::Following(end)),
        } = json.frame
        else {
            return None;
        };
        if start == 0 || end < start {
            return None;
        }
        let keys = [
            partition.index.try_into().ok()?,
            order.index.try_into().ok()?,
        ];
        let partition_key = json.partition_keys.first()?;
        let order_keys = keys.map(|slot| SortKey {
            slot,
            value_type: SortKeyType::Sql(partition_key.sql_type),
            direction: SortDirection::Ascending,
            nulls: NullPlacement::First,
        });
        let page_rows = NonZeroUsize::new(reader.max_chunk_size())?;
        let sort = Sort::bind(
            window.input.clone(),
            SortPlan {
                order: order_keys.into(),
                output: (0..fields.len()).collect(),
                scope: SortScope::Local,
            },
            page_rows,
            BUCKETS,
        )
        .ok()?;
        Some(Self {
            window,
            sort,
            keys,
            sort_id: sort_plan.id(),
        })
    }

    pub(super) fn prepare(
        &self,
        memory: &HostMemory,
        statement: &crate::StatementMemory,
        window_id: i32,
    ) -> Result<PartitionRun, ExecError> {
        let failure = |error| window::diagnostic_error(statement, error);
        let json = self
            .window
            .json_binding()
            .expect("partitioned JSON_ARRAYAGG");
        let input = self.window.input.clone();
        let (exchange, leases, buckets) =
            HashRepartition::try_new(input.clone(), &json.partition_keys, BUCKETS.get())
                .and_then(|bound| bound.bind(memory.clone(), 1, QUEUE_PAGES))
                .map_err(failure)?;
        let lease = leases.into_iter().next().expect("one native producer");
        let buckets = buckets.into_iter().collect();
        let scope = statement.clone();
        let sort = self
            .sort
            .sink_with_cancel::<ArrowTypes>(memory.clone(), None, move || {
                check(&scope).map_err(host_error)
            })
            .map_err(|error| failure(error.into()))?;
        let dop = self.sort.output_tasks();
        let pipe = self.window.pipe(memory, statement, dop)?;
        let pipe = crate::tiforth_window_probe::wrap(pipe, statement);
        Ok(PartitionRun {
            input,
            memory: memory.clone(),
            lease,
            exchange: Arc::new(exchange),
            buckets,
            sort,
            pipe,
            dop,
            runs: Default::default(),
            trace: Trace {
                id: window_id,
                enabled: std::env::var("TIFORTH_PARTITION_WINDOW_TRACE").as_deref() == Ok("on"),
            },
            keys: self.keys,
        })
    }
}

fn bp_error(message: &'static str) -> ArrowError {
    ArrowError::ComputeError(message.into())
}

fn host_error(error: ExecError) -> ArrowError {
    ArrowError::ExternalError(Box::new(window::NativeWindowError(error)))
}

struct Wait(Vec<SharedResumer>);

impl Awaiter for Wait {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn waiters(wait: &SharedAwaiter) -> Result<&[SharedResumer], ArrowError> {
    wait.as_any()
        .downcast_ref::<Wait>()
        .map(|wait| wait.0.as_slice())
        .ok_or_else(|| bp_error("unexpected TiDB BP awaiter"))
}

#[derive(Default)]
struct DispatchState {
    active: usize,
    waiter: Option<Waker>,
}

#[derive(Default)]
struct DispatchDrain {
    state: Mutex<DispatchState>,
}

impl DispatchDrain {
    async fn join(&self) {
        poll_fn(|cx| {
            let mut state = lock(&self.state);
            if state.active == 0 {
                Poll::Ready(())
            } else {
                state.waiter = Some(cx.waker().clone());
                Poll::Pending
            }
        })
        .await
    }
}

struct Admission(Arc<DispatchDrain>);

impl Drop for Admission {
    fn drop(&mut self) {
        let wake = {
            let mut state = lock(&self.0.state);
            state.active -= 1;
            if state.active == 0 {
                state.waiter.take()
            } else {
                None
            }
        };
        if let Some(wake) = wake {
            wake.wake();
        }
    }
}

struct Work<F> {
    step: F,
    // Release the step and its BP ownership before retiring this admission.
    _admission: Admission,
}

struct DispatchTicket<F>(Arc<Mutex<Option<Work<F>>>>);

impl<F> DispatchTicket<F> {
    fn new(step: F, drain: &Arc<DispatchDrain>) -> Self {
        lock(&drain.state).active += 1;
        Self(Arc::new(Mutex::new(Some(Work {
            step,
            _admission: Admission(drain.clone()),
        }))))
    }
}

impl<F> Drop for DispatchTicket<F> {
    fn drop(&mut self) {
        // A queued native job now retains only an empty slot. If it already
        // acquired the step, its admission keeps the fragment's join pending.
        let revoked = lock(&self.0).take();
        drop(revoked);
    }
}

struct HostDispatch {
    io: LanePool,
    labels: Option<labels::LabelSet>,
    drain: Arc<DispatchDrain>,
}

impl GroupWait<ArrowError> for HostDispatch {
    fn watch(&self, wait: &SharedAwaiter, notify: GroupNotify) -> Result<(), ArrowError> {
        for resumer in waiters(wait)? {
            let resumer = resumer
                .as_any()
                .downcast_ref::<CallbackResumer>()
                .ok_or_else(|| bp_error("unexpected TiDB BP resumer"))?;
            let notify = notify.clone();
            resumer.add_callback(move || notify.notify());
        }
        Ok(())
    }

    fn is_ready(&self, wait: &SharedAwaiter) -> Result<bool, ArrowError> {
        Ok(waiters(wait)?.iter().any(|resumer| resumer.is_resumed()))
    }
}

impl DispatchHost<ArrowTypes> for HostDispatch {
    async fn dispatch(
        &self,
        lane: TaskHintType,
        step: impl FnOnce() -> TaskStatus + Send + 'static,
    ) -> Result<TaskStatus, ArrowError> {
        let labels = self.labels.clone();
        let (reply, done) = oneshot::channel();
        let ticket = DispatchTicket::new(step, &self.drain);
        let queued = ticket.0.clone();
        let worker = move || {
            let work = lock(&queued).take();
            if let Some(Work { step, _admission }) = work {
                if reply.is_canceled() {
                    drop(step);
                    return;
                }
                let result = with_worker_labels(labels.as_ref(), step);
                let _ = reply.send(result);
            }
        };
        match lane {
            TaskHintType::Cpu => worker_pool::enqueue_public(Box::new(worker)),
            TaskHintType::Io => self
                .io
                .submit(worker)
                .map_err(|_| bp_error("TiDB BP I/O lanes closed"))?,
        }
        let result = done
            .await
            .map_err(|_| bp_error("TiDB BP worker did not return"));
        drop(ticket);
        result
    }
}

// One native P1 lane can have at most one outstanding read. The service
// remains joined until that read returns, even when BP itself is cancelled.
struct ReadRequest {
    resume: SharedResumer,
    reply: oneshot::Sender<Result<Option<Page>, ArrowError>>,
}

struct NativeSource {
    send: async_channel::UnboundedSender<ReadRequest>,
    pending: Mutex<Option<oneshot::Receiver<Result<Option<Page>, ArrowError>>>>,
    trace: Trace,
    keys: [usize; 2],
}

impl SourceOperator<ArrowTypes> for NativeSource {
    fn name(&self) -> &str {
        "TiDB TableReader"
    }

    fn source(&self, ctx: &BpContext, task: TaskId) -> OpResult {
        let mut pending = lock(&self.pending);
        if let Some(mut reply) = pending.take() {
            let page = reply
                .try_recv()
                .map_err(|_| bp_error("TiDB BP read reply lost"))?
                .ok_or_else(|| bp_error("TiDB BP read resumed before reply"))??;
            return match page {
                Some(page) => {
                    if self.trace.enabled {
                        let keys = self.keys.map(|slot| {
                            page.column(slot)
                                .as_any()
                                .downcast_ref::<Int64Array>()
                                .expect("bound BIGINT key")
                        });
                        let unordered = (1..page.num_rows())
                            .filter(|&row| {
                                let key = |row| {
                                    keys.map(|col| (!col.is_null(row)).then(|| col.value(row)))
                                };
                                key(row) < key(row - 1)
                            })
                            .count();
                        self.trace.event(format_args!(
                            "phase=read event=page task={task} rows={} descents={unordered}",
                            page.num_rows()
                        ));
                    }
                    Ok(OpOutput::SourcePipeHasMore(page))
                }
                None => {
                    self.trace
                        .event(format_args!("phase=read event=eof task={task}"));
                    Ok(OpOutput::Finished(None))
                }
            };
        }
        let resume = ctx.make_resumer()?;
        self.trace
            .event(format_args!("phase=read event=request task={task}"));
        let (reply, receiver) = oneshot::channel();
        self.send
            .unbounded_send(ReadRequest {
                resume: resume.clone(),
                reply,
            })
            .map_err(|_| bp_error("TiDB BP reader service closed"))?;
        *pending = Some(receiver);
        Ok(OpOutput::Blocked(resume))
    }
}

struct BucketSources(Vec<BucketSource>, Trace);

impl SourceOperator<ArrowTypes> for BucketSources {
    fn name(&self) -> &str {
        "TiForth Repartition Buckets"
    }

    fn source(&self, ctx: &BpContext, task: TaskId) -> OpResult {
        let source = &self.0[task];
        let output = source.source(ctx, task)?;
        let event = match output {
            OpOutput::Blocked(_) => "blocked",
            OpOutput::Finished(_) => "eof",
            _ => "page",
        };
        self.1.event(format_args!(
            "phase=bucket event={event} task={task} bucket={}",
            source.bucket()
        ));
        Ok(output)
    }
}

struct SortInput {
    statement: crate::StatementMemory,
    sink: SharedSinkOp<ArrowTypes>,
    trace: Trace,
}

impl SinkOperator<ArrowTypes> for SortInput {
    fn name(&self) -> &str {
        self.sink.name()
    }

    fn sink(&self, ctx: &BpContext, task: TaskId, input: Option<Page>) -> OpResult {
        let rows = input.as_ref().map(|page| page.num_rows());
        let output = self.sink.sink(ctx, task, input)?;
        if let (Some(rows), OpOutput::PipeSinkNeedsMore) = (rows, &output) {
            self.trace.event(format_args!(
                "phase=sort event=accepted task={task} rows={rows}"
            ));
            if crate::tiforth_window_probe::stop_partition(&self.statement) {
                self.trace.event(format_args!("phase=sort event=cancel_requested task={task}"));
            }
        }
        Ok(output)
    }

    fn frontend(&self) -> Vec<TaskGroup<ArrowTypes>> {
        self.sink.frontend()
    }

    fn backend(&self) -> Option<TaskGroup<ArrowTypes>> {
        self.sink.backend()
    }

    fn implicit_source(&self) -> Option<SharedSourceOp<ArrowTypes>> {
        self.sink.implicit_source()
    }
}

struct SortedSource(SharedSourceOp<ArrowTypes>, Trace);

impl SourceOperator<ArrowTypes> for SortedSource {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn source(&self, ctx: &BpContext, task: TaskId) -> OpResult {
        let output = self.0.source(ctx, task)?;
        match &output {
            OpOutput::SourcePipeHasMore(page) => self.1.event(format_args!(
                "phase=window event=sorted_page task={task} rows={}",
                page.num_rows()
            )),
            OpOutput::Finished(page) => self.1.event(format_args!(
                "phase=window event=sorted_eof task={task} rows={}",
                page.as_ref().map_or(0, |p| p.num_rows())
            )),
            _ => (),
        }
        Ok(output)
    }

    fn frontend(&self) -> Vec<TaskGroup<ArrowTypes>> {
        self.0.frontend()
    }

    fn backend(&self) -> Option<TaskGroup<ArrowTypes>> {
        self.0.backend()
    }
}

struct ResultOutlet {
    outlet: Arc<Outlet>,
    statement: crate::StatementMemory,
    pending: Vec<Mutex<Option<SpillFuture<PushControl>>>>,
}

impl SinkOperator<ArrowTypes> for ResultOutlet {
    fn name(&self) -> &str {
        "TiDB SQL result outlet"
    }

    fn sink(&self, ctx: &BpContext, task: TaskId, input: Option<Page>) -> OpResult {
        let mut slot = lock(&self.pending[task]);
        if let Some(page) = input {
            if slot.is_some() {
                return Err(bp_error("TiDB BP resumed outlet with a second page"));
            }
            let outlet = self.outlet.clone();
            let statement = self.statement.clone();
            *slot = Some(Box::pin(async move {
                outlet.publish(page, &statement).await.map_err(host_error)
            }));
        }
        let future = slot
            .as_mut()
            .ok_or_else(|| bp_error("TiDB BP outlet has no delivery"))?;
        match poll_spill(ctx, future)? {
            SpillPoll::Blocked(resume) => Ok(OpOutput::Blocked(resume)),
            SpillPoll::Ready(result) => {
                slot.take();
                match result? {
                    PushControl::Continue => Ok(OpOutput::PipeSinkNeedsMore),
                    PushControl::Stop => Err(bp_error("TiDB Window outlet stopped before EOF")),
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Trace {
    enabled: bool,
    id: i32,
}

impl Trace {
    fn event(self, event: std::fmt::Arguments<'_>) {
        if self.enabled {
            let worker = std::thread::current().id();
            eprintln!(
                "TiForth Partition Window window={} {event} worker={worker:?}",
                self.id
            );
        }
    }
}

pub(super) struct PartitionRun {
    input: SchemaRef,
    memory: HostMemory,
    lease: ProducerLease,
    exchange: SharedSinkOp<ArrowTypes>,
    buckets: Vec<BucketSource>,
    sort: SharedSinkOp<ArrowTypes>,
    pipe: SharedPipeOp<ArrowTypes>,
    dop: NonZeroUsize,
    runs: [PipelineRun; 3],
    trace: Trace,
    keys: [usize; 2],
}

impl PartitionRun {
    pub(super) fn notifiers(&self) -> [GroupNotify; 3] {
        std::array::from_fn(|index| self.runs[index].notifier())
    }

    pub(super) async fn run(
        self,
        source: Arc<futures::lock::Mutex<RangeSource>>,
        scope: Arc<ReaderScope>,
    ) -> Result<TaskEnd, ExecError> {
        let Self {
            input,
            memory,
            lease,
            exchange,
            buckets,
            sort,
            pipe,
            dop,
            runs,
            trace,
            keys,
        } = self;
        let [read, sort_run, window] = runs;
        let host = HostDispatch {
            // At most two data tasks are active on the I/O lane, with room
            // for the previous worker to finish returning its reply.
            io: LanePool::new("tidb-tiforth-window-resume", 2 * BUCKETS.get()),
            labels: labels::goroutine_labels(),
            drain: Arc::default(),
        };
        let drive = async {
            let context = Arc::new(BpContext::new(
                (),
                Arc::new(|| Ok(Arc::new(CallbackResumer::default()))),
                Arc::new(|resumers| Ok(Arc::new(Wait(resumers)))),
            ));
            let (send, mut requests) = async_channel::unbounded::<ReadRequest>();
            let produce = async {
                let source = Arc::new(NativeSource {
                    send,
                    pending: Mutex::default(),
                    trace,
                    keys,
                });
                let pipeline = Pipeline::new(
                    "TiDB Window Repartition",
                    vec![PipelineChannel::new(source, vec![])],
                    exchange,
                );
                let result = run_stage(read, &pipeline, 1, &context, &host, &scope).await;
                result.and_then(|_| {
                    stage_result(lease.finish().map_err(DispatchError::Callback), &scope)
                })?;
                trace.event(format_args!("phase=read event=finished"));
                Ok::<(), ExecError>(())
            };
            let service = async {
                while let Some(ReadRequest { resume, reply }) = requests.next().await {
                    let page = source
                        .lock()
                        .await
                        .next(&input, &memory, &scope.statement, trace.id)
                        .await
                        .map_err(host_error);
                    let _ = reply.send(page);
                    trace.event(format_args!("phase=read event=ready"));
                    resume.resume();
                }
            };
            let consume = async {
                let buckets = Arc::new(BucketSources(buckets, trace));
                let sink = Arc::new(SortInput {
                sink: sort, trace, statement: scope.statement.clone(),
            });
                let pipeline = Pipeline::new(
                    "TiDB Window Local Sort",
                    vec![PipelineChannel::new(buckets.clone(), vec![])],
                    sink,
                );
                let result =
                    run_stage(sort_run, &pipeline, BUCKETS.get(), &context, &host, &scope).await;
                if result.is_err() {
                    for bucket in &buckets.0 {
                        bucket.cancel();
                    }
                }
                result
            };
            let ((produced, ()), sorted) =
                futures::join!(futures::future::join(produce, service), consume);
            // The shared outlet carries the first substantive error. A peer's
            // exchange shutdown can arrive earlier without becoming that error.
            scope.outlet.check_producer()?;
            produced?;
            let sorted = sorted?.into_source().ok_or_else(|| {
                ExecError::internal("TiForth Local Sort completed without its implicit source")
            })?;
            trace.event(format_args!("phase=sort event=published"));
            let pipeline = Pipeline::new(
                "TiDB Partition Window",
                vec![PipelineChannel::new(
                    Arc::new(SortedSource(sorted, trace)),
                    vec![pipe],
                )],
                Arc::new(ResultOutlet {
                    outlet: scope.outlet.clone(),
                    statement: scope.statement.clone(),
                    pending: (0..dop.get()).map(|_| Mutex::default()).collect(),
                }),
            );
            run_stage(window, &pipeline, dop.get(), &context, &host, &scope).await?;
            trace.event(format_args!("phase=window event=finished"));
            Ok(TaskEnd::Finished)
        };
        let result = drive.await;
        host.drain.join().await;
        result
    }
}

async fn run_stage(
    run: PipelineRun,
    pipeline: &Pipeline<ArrowTypes>,
    dop: usize,
    context: &Arc<BpContext>,
    host: &HostDispatch,
    scope: &Arc<ReaderScope>,
) -> Result<CompletedSink<ArrowTypes>, ExecError> {
    let admission = scope.clone();
    let result = run
        .run(pipeline, dop, context.clone(), host, move || {
            check(&admission.statement)
                .and_then(|_| admission.outlet.check_producer())
                .map_err(host_error)
        })
        .await;
    stage_result(result, scope)
}

fn stage_result<T>(
    result: Result<T, DispatchError<ArrowError>>,
    scope: &ReaderScope,
) -> Result<T, ExecError> {
    let error = match result {
        Ok(result) => return Ok(result),
        Err(DispatchError::Callback(ArrowError::ExternalError(error)))
            if error.is::<RepartitionCancelled>() =>
        {
            return Err(ExecError::internal("TiForth Window exchange cancelled"));
        }
        Err(DispatchError::Callback(error)) => window::diagnostic_error(&scope.statement, error),
        Err(DispatchError::Cancelled) => ExecError::internal("TiForth Window BP stage cancelled"),
        Err(DispatchError::Panicked) => ExecError::internal("TiForth Window BP stage panicked"),
    };
    scope.outlet.fail_producer(&scope.statement, error.clone());
    scope.notify_partition();
    Err(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_dispatch_releases_queued_bp_ownership() {
        let drain = Arc::new(DispatchDrain::default());
        let page = Arc::new(());
        let owner = Arc::downgrade(&page);
        let ticket = DispatchTicket::new(move || drop(page), &drain);
        let queued = ticket.0.clone();
        drop(ticket);
        assert!(lock(&queued).is_none());
        assert!(owner.upgrade().is_none());
        let mut join = std::pin::pin!(drain.join());
        assert!(join
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_ready());
    }

    #[test]
    fn acquired_dispatch_keeps_join_pending_until_its_step_is_dropped() {
        let drain = Arc::new(DispatchDrain::default());
        let page = Arc::new(());
        let owner = Arc::downgrade(&page);
        let ticket = DispatchTicket::new(move || drop(page), &drain);
        let acquired = lock(&ticket.0).take().unwrap();
        drop(ticket);
        let mut join = std::pin::pin!(drain.join());
        let mut context = Context::from_waker(Waker::noop());
        assert!(join.as_mut().poll(&mut context).is_pending());
        assert!(owner.upgrade().is_some());
        drop(acquired);
        assert!(join.as_mut().poll(&mut context).is_ready());
        assert!(owner.upgrade().is_none());
    }
}
