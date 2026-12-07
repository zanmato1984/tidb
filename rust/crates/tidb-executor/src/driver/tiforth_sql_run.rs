//! The adapter's one runner for a statement's TiForth pipelines.
//!
//! Each pipeline runs through the driver in `pipeline_run`. Its CPU steps go
//! to the host CPU pool and its I/O steps to this run's own I/O lane; both go
//! through the run's queue on its outlet, so the thread waiting for a page
//! can run them as well. A native child is read only by the read service
//! below, one `next` at a time. Pages reach the SQL writer through the
//! run's outlet.

use super::*;
use broken_pipeline::{
    Awaiter, OpOutput, Pipeline, PipelineTypes, SharedAwaiter, SharedResumer, SharedSourceOp,
    SinkOperator, SourceOperator, TaskContext, TaskHintType, TaskId, TaskStatus,
};
use broken_pipeline_schedule::detail::CallbackResumer;
use std::any::Any;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use tiforth_operator::spill::{poll_spill, SpillFuture, SpillPoll};

use super::pipeline_run::{DispatchError, DispatchHost, GroupNotify, GroupWait, PipelineRun};

/// The host error of a route's BP types.
pub(in crate::driver::physical_builder) trait HostError:
    Sized + Send + 'static
{
    fn host(message: &'static str) -> Self;
}

impl HostError for ArrowError {
    fn host(message: &'static str) -> Self {
        ArrowError::ComputeError(message.into())
    }
}

struct Wait(Vec<SharedResumer>);

impl Awaiter for Wait {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn waiters<E: HostError>(wait: &SharedAwaiter) -> Result<&[SharedResumer], E> {
    wait.as_any()
        .downcast_ref::<Wait>()
        .map(|wait| wait.0.as_slice())
        .ok_or_else(|| E::host("unexpected TiDB BP awaiter"))
}

/// The BP task context of every run: callback resumers and one awaiter
/// over all of a step's resumers.
pub(in crate::driver::physical_builder) fn context<T>() -> Arc<TaskContext<T>>
where
    T: PipelineTypes<Context = ()>,
    T::Error: HostError,
{
    Arc::new(TaskContext::new(
        (),
        Arc::new(|| Ok(Arc::new(CallbackResumer::default()) as SharedResumer)),
        Arc::new(|resumers| Ok(Arc::new(Wait(resumers)) as SharedAwaiter)),
    ))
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

impl Admission {
    fn new(drain: &Arc<DispatchDrain>) -> Self {
        lock(&drain.state).active += 1;
        Self(drain.clone())
    }
}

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
        Self(Arc::new(Mutex::new(Some(Work {
            step,
            _admission: Admission::new(drain),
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

/// What a host worker takes on for one of the statement's steps: its
/// profiler labels, its trace subject and, in host parity, its recorder.
#[derive(Clone)]
pub(in crate::driver::physical_builder) struct StepScope {
    labels: Option<labels::LabelSet>,
    // The statement whose trace subject a step joins, if it does.
    subject: Option<crate::StatementMemory>,
    #[cfg(test)]
    forward: Option<crate::host_parity::Forward>,
}

impl StepScope {
    /// Capture on the thread that opens the run.
    pub(super) fn capture(subject: Option<&crate::StatementMemory>) -> Self {
        Self {
            labels: labels::goroutine_labels(),
            subject: subject.cloned(),
            #[cfg(test)]
            forward: crate::host_parity::forward(),
        }
    }

    fn enter<R>(&self, f: impl FnOnce() -> R) -> R {
        with_worker_labels(self.labels.as_ref(), || {
            let _subject = self
                .subject
                .as_ref()
                .map(super::row_executor_trace::enter_memory);
            #[cfg(test)]
            return crate::host_parity::with_forward(self.forward.as_ref(), f);
            #[cfg(not(test))]
            f()
        })
    }

    /// Hand the events recorded on host workers to the opening thread.
    fn flush(&self) {
        #[cfg(test)]
        crate::host_parity::flush_forward(self.forward.as_ref());
    }

    fn wrap<F: Future + Send + 'static>(self, future: F) -> BoxFuture<'static, F::Output> {
        let mut future = Box::pin(future);
        poll_fn(move |cx| self.enter(|| future.as_mut().poll(cx))).boxed()
    }
}

/// Dispatches a run's steps to the host CPU pool and the run's I/O lane.
pub(in crate::driver::physical_builder) struct HostDispatch {
    io: Arc<LanePool>,
    scope: StepScope,
    drain: Arc<DispatchDrain>,
    // A helped run queues each step where the waiting writer can take it.
    outlet: Arc<Outlet>,
    // The BP tasks of this run whose steps may run now, a backend group's
    // included (`DispatchHost::enter_tasks`).
    tasks: AtomicUsize,
}

impl HostDispatch {
    pub(super) fn new(
        name: &'static str,
        io_lanes: usize,
        scope: StepScope,
        outlet: Arc<Outlet>,
    ) -> Arc<Self> {
        let io = Arc::new(LanePool::new(name, io_lanes));
        let lanes = Arc::downgrade(&io);
        let pulled = Arc::downgrade(&outlet);
        // A pull the gate turned away is submitted again once it opens.
        outlet.set_repost(Arc::new(move |io| {
            let Some(outlet) = pulled.upgrade() else {
                return;
            };
            #[cfg(test)]
            outlet.jobs.pool_job();
            let pull = Self::pull(outlet, io);
            if io {
                if let Some(lanes) = lanes.upgrade() {
                    let _ = lanes.submit(pull);
                }
            } else {
                worker_pool::enqueue_public(Box::new(pull));
            }
        }));
        Arc::new(Self {
            io,
            scope,
            drain: Arc::default(),
            outlet,
            tasks: AtomicUsize::new(0),
        })
    }

    /// Whether the step dispatched now runs inline: the run has one task
    /// whose steps may run now, so no other step of it could run meanwhile
    /// or wait for this one, and the outlet's waiting
    /// thread is polling the producer with the gate open
    /// (`Outlet::runs_inline`).
    fn runs_inline(&self) -> bool {
        let inline = self.tasks.load(Ordering::SeqCst) == 1 && self.outlet.runs_inline();
        #[cfg(test)]
        if inline {
            self.outlet.jobs.inline_step();
        } else {
            self.outlet.jobs.queued_step();
        }
        inline
    }

    fn pull(outlet: Arc<Outlet>, io: bool) -> impl FnOnce() + Send + 'static {
        move || {
            if let Some(step) = outlet.pop_step(io) {
                step();
                #[cfg(test)]
                outlet.jobs.before_step_done(io);
                outlet.step_done();
            }
        }
    }

    fn submit(&self, io: bool, work: Step) -> Result<(), ()> {
        let helped = lock(&self.outlet.state).help.is_some();
        if helped {
            // A lane gets one pull per queued step that no idle waiting
            // thread takes. Whichever thread removes a step first runs it; a
            // later pull finds another step or nothing.
            let [cpu, io_pulls] = self.outlet.queue_step(io, work);
            for (lane, pulls) in [(false, cpu), (true, io_pulls)] {
                for _ in 0..pulls {
                    #[cfg(test)]
                    self.outlet.jobs.pool_job();
                    let pull = Self::pull(self.outlet.clone(), lane);
                    if lane {
                        self.io.submit(pull)?;
                    } else {
                        worker_pool::enqueue_public(Box::new(pull));
                    }
                }
            }
        } else if io {
            self.io.submit(work)?;
        } else {
            worker_pool::enqueue_public(work);
        }
        Ok(())
    }

    /// Runs a host step that is not a BP callback, such as a native read,
    /// under this run's admission: the run is not joined until it returns.
    fn spawn(&self, io: bool, step: impl FnOnce() + Send + 'static) -> Result<(), ()> {
        if self.runs_inline() {
            // Already in the step scope: the producer runs in it.
            step();
            return Ok(());
        }
        let admission = Admission::new(&self.drain);
        let scope = self.scope.clone();
        self.submit(
            io,
            Box::new(move || {
                scope.enter(step);
                drop(admission);
            }),
        )
    }

    /// Waits until no step admitted by this run can still run.
    pub(super) async fn join(&self) {
        self.drain.join().await
    }
}

impl<E: HostError> GroupWait<E> for HostDispatch {
    fn watch(&self, wait: &SharedAwaiter, notify: GroupNotify) -> Result<(), E> {
        for resumer in waiters::<E>(wait)? {
            let resumer = resumer
                .as_any()
                .downcast_ref::<CallbackResumer>()
                .ok_or_else(|| E::host("unexpected TiDB BP resumer"))?;
            let notify = notify.clone();
            resumer.add_callback(move || notify.notify());
        }
        Ok(())
    }

    fn is_ready(&self, wait: &SharedAwaiter) -> Result<bool, E> {
        Ok(waiters::<E>(wait)?
            .iter()
            .any(|resumer| resumer.is_resumed()))
    }
}

impl<T> DispatchHost<T> for HostDispatch
where
    T: PipelineTypes,
    T::Error: HostError,
{
    fn enter_tasks(&self, count: usize) {
        self.tasks.fetch_add(count, Ordering::SeqCst);
    }

    fn leave_tasks(&self, count: usize) {
        self.tasks.fetch_sub(count, Ordering::SeqCst);
    }

    async fn dispatch(
        &self,
        lane: TaskHintType,
        step: impl FnOnce() -> TaskStatus + Send + 'static,
    ) -> Result<TaskStatus, T::Error> {
        if self.runs_inline() {
            // Already in the step scope, and the producer cannot reach its
            // join while the step runs inside its poll.
            return Ok(step());
        }
        let (reply, done) = oneshot::channel();
        let ticket = DispatchTicket::new(step, &self.drain);
        let queued = ticket.0.clone();
        let scope = self.scope.clone();
        let worker = move || {
            let work = lock(&queued).take();
            if let Some(Work { step, _admission }) = work {
                if reply.is_canceled() {
                    drop(step);
                    return;
                }
                let result = scope.enter(step);
                let _ = reply.send(result);
            }
        };
        self.submit(matches!(lane, TaskHintType::Io), Box::new(worker))
            .map_err(|()| T::Error::host("TiDB BP I/O lanes closed"))?;
        let result = done
            .await
            .map_err(|_| T::Error::host("TiDB BP worker did not return"));
        drop(ticket);
        result
    }
}

/// The run's dispatch and statement scope, owned by its producer.
pub(in crate::driver::physical_builder) struct RunHost {
    dispatch: Arc<HostDispatch>,
    scope: Arc<ReaderScope>,
}

impl RunHost {
    pub(in crate::driver::physical_builder) fn statement(&self) -> &crate::StatementMemory {
        &self.scope.statement
    }

    /// The statement and outlet this run's native readers answer to.
    pub(super) fn reader_scope(&self) -> &Arc<ReaderScope> {
        &self.scope
    }

    /// Runs one pipeline through the driver and returns its sink's
    /// implicit source.
    pub(in crate::driver::physical_builder) async fn run<T>(
        &self,
        pipeline: &Pipeline<T>,
        dop: usize,
        context: &Arc<TaskContext<T>>,
    ) -> Result<Option<SharedSourceOp<T>>, T::Error>
    where
        T: PipelineTypes + 'static,
        T::Error: HostError,
    {
        let run = PipelineRun::default();
        self.scope.register_wake(run.notifier());
        let admission = self.scope.clone();
        let result = run
            .run(pipeline, dop, context.clone(), &*self.dispatch, move || {
                check(&admission.statement)
                    .and_then(|()| admission.outlet.check_producer())
                    .map_err(|_| T::Error::host("TiDB statement stopped"))
            })
            .await;
        match result {
            Ok(source) => Ok(source),
            Err(DispatchError::Callback(error)) => Err(error),
            Err(DispatchError::Cancelled) => Err(T::Error::host("TiDB BP stage cancelled")),
            Err(DispatchError::Panicked) => Err(T::Error::host("TiDB BP stage panicked")),
        }
    }

    /// A BP source over one native child, read by this run's read service.
    pub(in crate::driver::physical_builder) fn input<T: 'static>(
        &self,
        name: &'static str,
        reader: Arc<Mutex<dyn NativeRead>>,
    ) -> Arc<NativeInput<T>> {
        Arc::new(NativeInput {
            name,
            service: Arc::new(ReadService {
                reader,
                state: Mutex::default(),
                dispatch: self.dispatch.clone(),
                scope: self.scope.clone(),
            }),
            _types: PhantomData,
        })
    }

    /// The BP sink that delivers pages to the SQL writer.
    pub(in crate::driver::physical_builder) fn outlet<T: 'static>(
        &self,
        dop: usize,
        accepted: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    ) -> Arc<OutletSink<T>> {
        Arc::new(OutletSink {
            outlet: self.scope.outlet.clone(),
            statement: self.scope.statement.clone(),
            pending: (0..dop).map(|_| Mutex::default()).collect(),
            accepted,
            _types: PhantomData,
        })
    }

    /// Waits for every admitted step of this run.
    pub(in crate::driver::physical_builder) async fn join(&self) {
        self.dispatch.join().await
    }
}

/// A native child executor as the read service sees it.
pub(in crate::driver::physical_builder) trait NativeRead:
    Send
{
    /// One native `next`, converted. None at the child's end.
    fn read(&mut self) -> Result<Option<Page>, ExecError>;
}

enum Request {
    Idle,
    Waiting(SharedResumer),
    Ready(Result<Option<Page>, ()>),
}

#[derive(Default)]
struct InputState {
    // Per BP task.
    requests: Vec<Request>,
    // Tasks waiting for a read, in arrival order.
    queue: VecDeque<TaskId>,
    ended: bool,
}

/// One native child shared by the tasks of a BP source. Each request of a
/// task is served by one read step on the run's I/O lane, and the steps
/// call the child under the reader's own lock, in arrival order, so the
/// child sees one `next` at a time on whichever thread runs the step.
/// After the child's end or a failure, the child is not called again.
pub(in crate::driver::physical_builder) struct NativeInput<T> {
    name: &'static str,
    service: Arc<ReadService>,
    _types: PhantomData<fn() -> T>,
}

struct ReadService {
    // The read service's lock: the only thing that orders native calls.
    reader: Arc<Mutex<dyn NativeRead>>,
    state: Mutex<InputState>,
    dispatch: Arc<HostDispatch>,
    scope: Arc<ReaderScope>,
}

impl ReadService {
    fn read_one(&self) {
        let mut reader = lock(&self.reader);
        let Some(task) = lock(&self.state).queue.pop_front() else {
            return;
        };
        let ended = lock(&self.state).ended;
        let result = if ended {
            Ok(None)
        } else {
            // Admission: no native call after Close or a failure.
            self.scope.outlet.check_producer().and_then(|()| {
                // A panic in the native child is its error, as on the old
                // HashJoin reader: it must not unwind through a lane, the
                // waiting thread's help or the driver. The step's scope
                // already carries the statement's labels.
                tidb_driver_error::panic_recovery::recover_worker_panic(|| reader.read())
            })
        };
        if !matches!(result, Ok(Some(_))) {
            // Recorded before the next step can take the reader: the child
            // is not called after its end or a failure.
            lock(&self.state).ended = true;
        }
        drop(reader);
        let result = result.map_err(|error| {
            // The writer receives the native error itself.
            self.scope
                .outlet
                .fail_producer(&self.scope.statement, error);
        });
        let mut state = lock(&self.state);
        let Request::Waiting(resume) =
            std::mem::replace(&mut state.requests[task], Request::Ready(result))
        else {
            unreachable!("a queued read has a waiting task");
        };
        drop(state);
        resume.resume();
    }
}

impl<T> SourceOperator<T> for NativeInput<T>
where
    T: PipelineTypes<Batch = Page>,
    T::Error: HostError,
{
    fn name(&self) -> &str {
        self.name
    }

    fn source(&self, ctx: &TaskContext<T>, task: TaskId) -> Result<OpOutput<Page>, T::Error> {
        let service = &self.service;
        let mut state = lock(&service.state);
        if state.requests.len() <= task {
            state.requests.resize_with(task + 1, || Request::Idle);
        }
        match std::mem::replace(&mut state.requests[task], Request::Idle) {
            Request::Ready(Ok(Some(page))) => return Ok(OpOutput::SourcePipeHasMore(page)),
            Request::Ready(Ok(None)) => return Ok(OpOutput::Finished(None)),
            Request::Ready(Err(())) => return Err(T::Error::host("TiDB native input failed")),
            Request::Waiting(resume) => {
                state.requests[task] = Request::Waiting(resume.clone());
                return Ok(OpOutput::Blocked(resume));
            }
            Request::Idle if state.ended => return Ok(OpOutput::Finished(None)),
            Request::Idle => {}
        }
        let resume = ctx.make_resumer()?;
        state.requests[task] = Request::Waiting(resume.clone());
        state.queue.push_back(task);
        drop(state);
        let read = service.clone();
        service
            .dispatch
            .spawn(true, move || read.read_one())
            .map_err(|()| T::Error::host("TiDB reader lanes closed"))?;
        Ok(OpOutput::Blocked(resume))
    }
}

/// Delivers each page to the run's outlet; a page waits there for
/// capacity without holding a host worker.
pub(in crate::driver::physical_builder) struct OutletSink<T> {
    outlet: Arc<Outlet>,
    statement: crate::StatementMemory,
    pending: Vec<Mutex<Option<SpillFuture<usize>>>>,
    accepted: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    _types: PhantomData<fn() -> T>,
}

impl<T> SinkOperator<T> for OutletSink<T>
where
    T: PipelineTypes<Batch = Page>,
    T::Error: HostError,
{
    fn name(&self) -> &str {
        "TiDB SQL result outlet"
    }

    fn sink(
        &self,
        ctx: &TaskContext<T>,
        task: TaskId,
        input: Option<Page>,
    ) -> Result<OpOutput<Page>, T::Error> {
        let mut slot = lock(&self.pending[task]);
        if let Some(page) = input {
            if slot.is_some() {
                return Err(T::Error::host("TiDB BP resumed outlet with a second page"));
            }
            let outlet = self.outlet.clone();
            let statement = self.statement.clone();
            *slot = Some(Box::pin(async move {
                let rows = page.num_rows();
                match outlet.publish(page, &statement).await {
                    Ok(_) => Ok(rows),
                    Err(error) => {
                        // The writer receives the delivery's own error.
                        outlet.fail_producer(&statement, error);
                        Err(ArrowError::ComputeError("TiDB SQL outlet closed".into()))
                    }
                }
            }));
        }
        // BP retries a parked sink with no batch.
        let Some(future) = slot.as_mut() else {
            return Ok(OpOutput::PipeSinkNeedsMore);
        };
        match poll_spill(ctx, future)? {
            SpillPoll::Blocked(resume) => Ok(OpOutput::Blocked(resume)),
            SpillPoll::Ready(result) => {
                slot.take();
                let rows = result.map_err(|_| T::Error::host("TiDB SQL outlet closed"))?;
                if let Some(accepted) = &self.accepted {
                    accepted(rows);
                }
                Ok(OpOutput::PipeSinkNeedsMore)
            }
        }
    }
}

/// How a route's run delivers and when its steps may run.
pub(in crate::driver::physical_builder) struct RunOptions {
    /// Steps run only while the writer waits for a page.
    pub(in crate::driver::physical_builder) on_demand: bool,
    /// Without the SQL Push lines and the per-page delivery charge.
    pub(in crate::driver::physical_builder) quiet: bool,
}

/// The SQL writer's side of one run: opened on the SQL session thread,
/// joined when dropped.
pub(in crate::driver::physical_builder) struct StatementRun {
    // Dropped first: a spawned producer holds its own handle until it
    // retires, so the join below waits only for a spawned producer. A run
    // dropped before `spawn` (a failure between open and spawn) has none
    // and the join returns at once.
    group: Arc<ProducerGroup>,
    // Joins the producer.
    run: Run,
    // Dropped last: hands over what the producer recorded.
    step_scope: FlushOnDrop,
}

struct FlushOnDrop(StepScope);

impl Drop for FlushOnDrop {
    fn drop(&mut self) {
        self.0.flush();
    }
}

impl StatementRun {
    pub(in crate::driver::physical_builder) fn open(
        statement: &crate::StatementMemory,
        id: i32,
        options: RunOptions,
    ) -> Self {
        let mut outlet =
            Outlet::new(id, Proof::Off, Arc::new(ProjectionOutputMemory::default())).with_help();
        if options.on_demand {
            outlet = outlet.on_demand();
        }
        if options.quiet {
            outlet = outlet.quiet();
        }
        let outlet = Arc::new(outlet);
        statement.renew_coprocessor_worker_scope();
        let scope = Arc::new(ReaderScope::new(statement.clone(), outlet.clone()));
        let kill_subscription = scope.subscribe();
        let (complete, done) = mpsc::channel();
        let group = Arc::new(ProducerGroup {
            outlet,
            statement: statement.clone(),
            dop: 1,
            join: Mutex::new(GroupJoin {
                remaining: 1,
                peer_cancelled: false,
            }),
            complete,
            progress: PushProgress::default(),
            meters: StageMeters::default(),
            input_cols: 0,
            output_cols: 0,
        });
        Self {
            run: Run {
                tcp_probe: None,
                scope,
                kill_subscription: Some(kill_subscription),
                done,
                proof: Proof::Off,
            },
            group,
            step_scope: FlushOnDrop(StepScope::capture(Some(statement))),
        }
    }

    /// The producer's handle on this run, with an I/O lane of its own.
    pub(in crate::driver::physical_builder) fn host(
        &self,
        io_lane: &'static str,
        io_lanes: usize,
    ) -> RunHost {
        RunHost {
            dispatch: HostDispatch::new(
                io_lane,
                io_lanes,
                self.step_scope.0.clone(),
                self.run.scope.outlet.clone(),
            ),
            scope: self.run.scope.clone(),
        }
    }

    /// Starts the run's one producer. Its error, if any, is the writer's.
    pub(in crate::driver::physical_builder) fn spawn(
        &self,
        producer: impl Future<Output = Result<(), ExecError>> + Send + 'static,
    ) {
        let producer = self.step_scope.0.clone().wrap(producer);
        self.group
            .spawn(async move { producer.await.map(|()| TaskEnd::Finished) });
    }

    /// The next delivered rows, at most `required_rows` (at least one).
    pub(in crate::driver::physical_builder) fn take(
        &mut self,
        required_rows: usize,
    ) -> Result<Option<(Page, std::ops::Range<usize>)>, ExecError> {
        let taken = self
            .run
            .scope
            .outlet
            .take(required_rows, &mut self.run.proof);
        self.step_scope.0.flush();
        let taken = taken?;
        Ok(taken.map(|(page, rows)| (page.batch.clone(), rows)))
    }

    pub(in crate::driver::physical_builder) fn write_next(
        &mut self,
        output_schema: &ArrowSchema,
        types: &[FieldType],
        req: &mut Chunk,
    ) -> Result<(), ExecError> {
        let statement = self.run.scope.statement.clone();
        let written = self.run.write_next(&statement, output_schema, types, req);
        self.step_scope.0.flush();
        written
    }

    /// The writer stopped: no further steps start, and native transport
    /// is cancelled before the producer is joined.
    pub(in crate::driver::physical_builder) fn stop(&self, error: Option<ExecError>) {
        self.run.stop(error);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Int64Array;
    use arrow_schema::{DataType, Field};
    use broken_pipeline::traits::arrow::ArrowTypes;
    use broken_pipeline::PipelineChannel;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    const TIMEOUT: Duration = Duration::from_secs(20);

    /// A native child that counts what the read service's invariants forbid.
    struct FakeRead {
        pages: usize,
        served: usize,
        probe: Arc<ReadProbe>,
    }

    #[derive(Default)]
    struct ReadProbe {
        // Inside `read` right now.
        inside: AtomicBool,
        // A `read` entered while another was inside.
        overlaps: AtomicUsize,
        reads: AtomicUsize,
        // End-of-input answers, and reads after the first.
        ends: AtomicUsize,
        after_end: AtomicUsize,
        threads: Mutex<HashSet<std::thread::ThreadId>>,
        // Strict on-demand: the writer is inside `take`, and reads seen
        // while it is not.
        writer_waiting: AtomicBool,
        undemanded: AtomicUsize,
        // A step of the run still running when `take` returned.
        running_at_return: AtomicUsize,
        // With `check_end`, the EOF answer starts a checker that holds the
        // service's state, so the end cannot be recorded, and counts the
        // reader lock coming free meanwhile.
        check_end: AtomicBool,
        service: Mutex<Option<std::sync::Weak<ReadService>>>,
        checker: Mutex<Option<std::thread::JoinHandle<()>>>,
        released_before_end: AtomicUsize,
        // Deliveries whose `take` still counted its demand once the outlet
        // was released (`delivery_probe`).
        delivered_with_demand: AtomicUsize,
        // The run's outlet and the writer thread, for checks between takes.
        outlet: Mutex<Option<Arc<Outlet>>>,
        writer: Mutex<Option<std::thread::ThreadId>>,
        // The writer stops after this many takes (0: at the end).
        stop_after: AtomicUsize,
        // With `slow_writer_sink`, the counting sink holds the writer's first
        // sink step until a sink step runs on another thread, and counts the
        // holds that timed out.
        slow_writer_sink: AtomicBool,
        slowed: AtomicBool,
        sinks_elsewhere: AtomicUsize,
        busy_starved: AtomicUsize,
        // The waiting writer does not help: every step runs on a lane.
        no_assist: AtomicBool,
        // The host pool thread of the first pulled CPU step holds it after
        // the step returned and before it is counted done, until `take` has
        // seen the run end and returned (or 100 ms passed). The run goes on
        // on other threads meanwhile. (An I/O lane step cannot be in that
        // window at the end: the run's lanes are joined before it ends.)
        hold_step_done: AtomicBool,
        held: AtomicUsize,
        // The second read kills the run and stays in the child until `take`
        // has seen the kill and returned (or 100 ms passed).
        kill_in_read: AtomicBool,
        killed_in_read: AtomicUsize,
        take_errors: AtomicUsize,
        // Holds that gave up waiting for `take` to see the end.
        hold_timeouts: AtomicUsize,
    }

    /// Waits until the outlet's `take` has seen the run's end, then until
    /// the writer has left `take` or 100 ms have passed.
    fn until_take_saw_the_end(probe: &ReadProbe, outlet: &Outlet) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !outlet.jobs.saw_end.load(Ordering::SeqCst) {
            if Instant::now() > deadline {
                probe.hold_timeouts.fetch_add(1, Ordering::SeqCst);
                return;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
        let deadline = Instant::now() + Duration::from_millis(100);
        while probe.writer_waiting.load(Ordering::SeqCst) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    fn page(row: usize) -> Page {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "v",
            DataType::Int64,
            false,
        )]));
        let value = Int64Array::from(vec![i64::try_from(row).unwrap()]);
        Arc::new(RecordBatch::try_new(schema, vec![Arc::new(value)]).unwrap())
    }

    impl NativeRead for FakeRead {
        fn read(&mut self) -> Result<Option<Page>, ExecError> {
            let probe = &self.probe;
            if probe.inside.swap(true, Ordering::SeqCst) {
                probe.overlaps.fetch_add(1, Ordering::SeqCst);
            }
            if !probe.writer_waiting.load(Ordering::SeqCst) {
                probe.undemanded.fetch_add(1, Ordering::SeqCst);
            }
            probe.reads.fetch_add(1, Ordering::SeqCst);
            lock(&probe.threads).insert(std::thread::current().id());
            if self.served == 1 && probe.kill_in_read.load(Ordering::SeqCst) {
                let outlet = lock(&probe.outlet).clone().expect("the run's outlet");
                let killer = outlet.clone();
                std::thread::spawn(move || killer.interrupt(ExecError::internal("killed")));
                until_take_saw_the_end(probe, &outlet);
                probe.killed_in_read.fetch_add(1, Ordering::SeqCst);
            }
            if probe.ends.load(Ordering::SeqCst) > 0 {
                probe.after_end.fetch_add(1, Ordering::SeqCst);
            }
            // Widen the window a second caller would have to enter.
            let until = Instant::now() + Duration::from_micros(20);
            while Instant::now() < until {
                std::hint::spin_loop();
            }
            let result = if self.served == self.pages {
                probe.ends.fetch_add(1, Ordering::SeqCst);
                if probe.check_end.load(Ordering::SeqCst) {
                    check_end(probe);
                }
                None
            } else {
                self.served += 1;
                Some(page(self.served))
            };
            probe.inside.store(false, Ordering::SeqCst);
            Ok(result)
        }
    }

    /// Holds the read service's state from a second thread and, while the
    /// end cannot be recorded, waits a few milliseconds for the reader lock
    /// to come free. It does only if the caller releases the reader before
    /// recording the end. The window can only miss a regression (on a busy
    /// machine the checker may not run within it); correct code never
    /// releases the reader there, so it cannot fail.
    fn check_end(probe: &Arc<ReadProbe>) {
        let service = lock(&probe.service)
            .as_ref()
            .and_then(std::sync::Weak::upgrade);
        let Some(service) = service else { return };
        let probe_ = probe.clone();
        let (locked, held) = mpsc::channel();
        let checker = std::thread::spawn(move || {
            let state = lock(&service.state);
            locked.send(()).unwrap();
            let deadline = Instant::now() + Duration::from_millis(5);
            while Instant::now() < deadline {
                if service.reader.try_lock().is_ok() {
                    if !state.ended {
                        probe_.released_before_end.fetch_add(1, Ordering::SeqCst);
                    }
                    break;
                }
                std::thread::yield_now();
            }
        });
        held.recv().unwrap();
        *lock(&probe.checker) = Some(checker);
    }

    /// Counts rows without holding a task back, so every task keeps a read
    /// request outstanding.
    struct CountSink(AtomicUsize, Arc<ReadProbe>);

    impl SinkOperator<ArrowTypes> for CountSink {
        fn name(&self) -> &str {
            "count"
        }

        fn sink(
            &self,
            _: &TaskContext<ArrowTypes>,
            _: TaskId,
            input: Option<Page>,
        ) -> Result<OpOutput<Page>, ArrowError> {
            let probe = &self.1;
            if input.is_some() && probe.slow_writer_sink.load(Ordering::SeqCst) {
                let on_writer = *lock(&probe.writer) == Some(std::thread::current().id());
                if !on_writer {
                    probe.sinks_elsewhere.fetch_add(1, Ordering::SeqCst);
                } else if !probe.slowed.swap(true, Ordering::SeqCst) {
                    // A long step on the waiting writer: another task's step
                    // must run meanwhile on a host thread.
                    let before = probe.sinks_elsewhere.load(Ordering::SeqCst);
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while probe.sinks_elsewhere.load(Ordering::SeqCst) == before {
                        if Instant::now() > deadline {
                            probe.busy_starved.fetch_add(1, Ordering::SeqCst);
                            break;
                        }
                        std::thread::sleep(Duration::from_micros(200));
                    }
                }
            }
            if let Some(page) = input {
                self.0.fetch_add(page.num_rows(), Ordering::SeqCst);
            }
            Ok(OpOutput::PipeSinkNeedsMore)
        }
    }

    /// One native child read by `dop` BP tasks through the read service.
    /// Pages go to the writer's outlet, or with `counted` to a sink that
    /// never parks. Returns the rows delivered.
    fn read_through_service(
        pages: usize,
        dop: usize,
        options: RunOptions,
        counted: bool,
        probe: &Arc<ReadProbe>,
        mut between_takes: impl FnMut(&ReadProbe) + Send + 'static,
    ) -> usize {
        let statement = crate::StatementMemory::default();
        let mut run = StatementRun::open(&statement, 7, options);
        let host = run.host("tidb-tiforth-read-service-test", 2);
        let reader: Arc<Mutex<dyn NativeRead>> = Arc::new(Mutex::new(FakeRead {
            pages,
            served: 0,
            probe: probe.clone(),
        }));
        let input = host.input::<ArrowTypes>("fake native child", reader);
        *lock(&probe.service) = Some(Arc::downgrade(&input.service));
        let outlet = run.run.scope.outlet.clone();
        *lock(&probe.outlet) = Some(outlet.clone());
        if probe.no_assist.load(Ordering::SeqCst) {
            lock(&outlet.state)
                .help
                .as_mut()
                .expect("a helped run")
                .assist = false;
        }
        if probe.hold_step_done.load(Ordering::SeqCst) {
            let held = probe.clone();
            let weak = Arc::downgrade(&outlet);
            *lock(&outlet.jobs.before_step_done) = Some(Arc::new(move |io| {
                if io || held.held.fetch_add(1, Ordering::SeqCst) > 0 {
                    return;
                }
                if let Some(outlet) = weak.upgrade() {
                    until_take_saw_the_end(&held, &outlet);
                }
            }));
        }
        let count = Arc::new(CountSink(AtomicUsize::new(0), probe.clone()));
        let sink: Arc<dyn SinkOperator<ArrowTypes>> = if counted {
            count.clone()
        } else {
            host.outlet::<ArrowTypes>(dop, None)
        };
        run.spawn(async move {
            let pipeline = Pipeline::new(
                "read-service-test",
                vec![PipelineChannel::new(input, vec![])],
                sink,
            );
            let result = host.run(&pipeline, dop, &context::<ArrowTypes>()).await;
            drop(pipeline);
            host.join().await;
            result
                .map(drop)
                .map_err(|error| ExecError::internal(error.to_string()))
        });
        let (sender, done) = mpsc::channel();
        let probe = probe.clone();
        let writer = std::thread::spawn(move || {
            let mut rows = 0;
            let mut takes = 0;
            *lock(&probe.writer) = Some(std::thread::current().id());
            super::super::delivery_probe::ON.set(true);
            loop {
                probe.writer_waiting.store(true, Ordering::SeqCst);
                let taken = run.take(1024);
                let running = lock(&run.run.scope.outlet.state)
                    .help
                    .as_ref()
                    .map_or(0, |help| help.running);
                probe.writer_waiting.store(false, Ordering::SeqCst);
                if running > 0 {
                    probe.running_at_return.fetch_add(1, Ordering::SeqCst);
                }
                let Ok(Some((_, range))) = taken else {
                    if taken.is_err() {
                        probe.take_errors.fetch_add(1, Ordering::SeqCst);
                    }
                    break;
                };
                rows += range.len();
                takes += 1;
                between_takes(&probe);
                if takes == probe.stop_after.load(Ordering::SeqCst) {
                    break;
                }
            }
            probe.delivered_with_demand.store(
                super::super::delivery_probe::WITH_DEMAND.get(),
                Ordering::SeqCst,
            );
            drop(run);
            let _ = sender.send(rows);
        });
        let rows = done
            .recv_timeout(TIMEOUT)
            .expect("the read service run hung");
        writer.join().unwrap();
        rows + count.0.load(Ordering::SeqCst)
    }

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

    // Counterexample 2: four BP tasks share one native child. The read
    // steps run on two I/O lane threads and on the waiting writer, but the
    // child sees one `read` at a time, EOF once and nothing after it.
    #[test]
    fn read_service_calls_the_child_one_at_a_time_on_any_thread() {
        const PAGES: usize = 3000;
        let mut threads = HashSet::new();
        for _ in 0..4 {
            let probe = Arc::new(ReadProbe::default());
            let rows = read_through_service(
                PAGES,
                4,
                RunOptions {
                    on_demand: false,
                    quiet: true,
                },
                true,
                &probe,
                |_| {},
            );
            assert_eq!(
                probe.overlaps.load(Ordering::SeqCst),
                0,
                "overlapping native reads"
            );
            assert_eq!(rows, PAGES);
            assert_eq!(
                probe.ends.load(Ordering::SeqCst),
                1,
                "EOF not read exactly once"
            );
            assert_eq!(
                probe.after_end.load(Ordering::SeqCst),
                0,
                "a read after EOF"
            );
            assert_eq!(probe.reads.load(Ordering::SeqCst), PAGES + 1);
            threads.extend(lock(&probe.threads).iter().copied());
        }
        // Otherwise the test could not see an overlap.
        eprintln!("native reads ran on {} threads", threads.len());
        assert!(threads.len() >= 2, "reads ran on one thread only");
    }

    // The end is recorded before the reader lock is released, so a read
    // that takes the lock next does not call the child after its end. One
    // task, so that no other read is waiting for the lock.
    #[test]
    fn the_end_is_recorded_before_the_reader_is_released() {
        const PAGES: usize = 8;
        for _ in 0..20 {
            let probe = Arc::new(ReadProbe {
                check_end: AtomicBool::new(true),
                ..ReadProbe::default()
            });
            let rows = read_through_service(
                PAGES,
                1,
                RunOptions {
                    on_demand: false,
                    quiet: true,
                },
                true,
                &probe,
                |_| {},
            );
            let checker = lock(&probe.checker).take().expect("EOF was read");
            checker.join().unwrap();
            assert_eq!(rows, PAGES);
            assert_eq!(
                probe.released_before_end.load(Ordering::SeqCst),
                0,
                "the reader was released before the end was recorded"
            );
            assert_eq!(
                probe.ends.load(Ordering::SeqCst),
                1,
                "EOF not read exactly once"
            );
        }
    }

    // Counterexample 6: a strictly on-demand run reads its child only while
    // the writer waits in `take`, and nothing runs once `take` returns.
    #[test]
    fn on_demand_run_reads_only_while_the_writer_waits() {
        check_on_demand(1);
    }

    // Counterexample 6 with two tasks: the waiting writer runs one step and
    // the other goes to the host, so a host step can still run when the
    // page arrives; `take` returns only once it has returned.
    #[test]
    fn on_demand_run_with_two_tasks_reads_only_while_the_writer_waits() {
        for _ in 0..5 {
            check_on_demand(2);
        }
    }

    fn check_on_demand(dop: usize) {
        const PAGES: usize = 200;
        let probe = Arc::new(ReadProbe::default());
        let reads_at_return = Arc::new(Mutex::new(Vec::new()));
        let seen = reads_at_return.clone();
        let rows = read_through_service(
            PAGES,
            dop,
            RunOptions {
                on_demand: true,
                quiet: true,
            },
            false,
            &probe,
            move |probe| {
                // Give stray steps time to run, then check none did.
                let before = probe.reads.load(Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(1));
                lock(&seen).push((before, probe.reads.load(Ordering::SeqCst)));
            },
        );
        assert_eq!(rows, PAGES);
        assert_eq!(
            probe.undemanded.load(Ordering::SeqCst),
            0,
            "a read while no take waited"
        );
        assert_eq!(
            probe.delivered_with_demand.load(Ordering::SeqCst),
            0,
            "a delivery kept its demand after releasing the outlet"
        );
        assert_eq!(
            probe.running_at_return.load(Ordering::SeqCst),
            0,
            "a step still ran when take returned"
        );
        let moved: Vec<_> = lock(&reads_at_return)
            .iter()
            .copied()
            .filter(|(before, after)| before != after)
            .collect();
        assert!(moved.is_empty(), "reads ran between takes: {moved:?}");
        assert_eq!(probe.overlaps.load(Ordering::SeqCst), 0);
        assert_eq!(probe.ends.load(Ordering::SeqCst), 1);
    }

    fn on_demand() -> RunOptions {
        RunOptions {
            on_demand: true,
            quiet: true,
        }
    }

    fn read_ahead() -> RunOptions {
        RunOptions {
            on_demand: false,
            quiet: true,
        }
    }

    fn outlet_of(probe: &ReadProbe) -> Arc<Outlet> {
        lock(&probe.outlet).clone().expect("the run's outlet")
    }

    // One task, on demand: the writer waiting in `take` polls the runner and
    // runs its steps and reads itself; the host pool gets (almost) nothing.
    // Before, every runner wake queued a pool poll, about one per page.
    #[test]
    fn a_one_task_on_demand_run_stays_on_the_waiting_thread() {
        const PAGES: usize = 200;
        let probe = Arc::new(ReadProbe::default());
        let rows = read_through_service(PAGES, 1, on_demand(), false, &probe, |_| {});
        assert_eq!(rows, PAGES);
        let outlet = outlet_of(&probe);
        let pool_polls = outlet.jobs.pool_polls.load(Ordering::SeqCst);
        let pool_jobs = outlet.jobs.pool_jobs.load(Ordering::SeqCst);
        eprintln!(
            "one task on demand: {PAGES} pages, pool jobs {pool_jobs}, pool polls {pool_polls}"
        );
        assert!(
            pool_polls <= 1,
            "the runner was polled on the pool {pool_polls} times"
        );
        assert!(pool_jobs <= 4, "the run queued {pool_jobs} pool jobs");
        assert_eq!(probe.undemanded.load(Ordering::SeqCst), 0);
        assert_eq!(probe.overlaps.load(Ordering::SeqCst), 0);
        // The steps and reads run inside the writer's producer poll: after
        // a page closes the gate, the runner dispatches its next step only
        // in the next `take`'s poll.
        let inline = outlet.jobs.inline_steps.load(Ordering::SeqCst);
        let queued = outlet.jobs.queued_steps.load(Ordering::SeqCst);
        eprintln!("one task on demand: inline steps {inline}, queued steps {queued}");
        assert!(inline >= 2 * PAGES, "only {inline} steps ran inline");
        assert!(queued <= 4, "{queued} steps were queued");
    }

    // The run's end: a lane thread is held after its step returned (the
    // step's admission ended, so the run can finish) and before the step is
    // counted done. An on-demand `take` that sees the end waits for it.
    #[test]
    fn an_on_demand_take_at_the_end_waits_for_a_returning_step() {
        for _ in 0..5 {
            let probe = Arc::new(ReadProbe {
                no_assist: AtomicBool::new(true),
                hold_step_done: AtomicBool::new(true),
                ..ReadProbe::default()
            });
            let rows = read_through_service(0, 1, on_demand(), false, &probe, |_| {});
            assert_eq!(rows, 0);
            assert!(probe.held.load(Ordering::SeqCst) > 0, "no step was held");
            assert_eq!(probe.hold_timeouts.load(Ordering::SeqCst), 0);
            assert_eq!(
                probe.running_at_return.load(Ordering::SeqCst),
                0,
                "take returned at the end while a step was still running"
            );
        }
    }

    // A kill while a read is inside the native child: the on-demand `take`
    // returns the kill only once the read step has returned.
    #[test]
    fn an_on_demand_take_after_a_kill_waits_for_the_running_read() {
        for _ in 0..5 {
            let probe = Arc::new(ReadProbe {
                no_assist: AtomicBool::new(true),
                kill_in_read: AtomicBool::new(true),
                ..ReadProbe::default()
            });
            read_through_service(50, 1, on_demand(), false, &probe, |_| {});
            assert_eq!(probe.killed_in_read.load(Ordering::SeqCst), 1);
            assert_eq!(probe.hold_timeouts.load(Ordering::SeqCst), 0);
            assert_eq!(
                probe.take_errors.load(Ordering::SeqCst),
                1,
                "the kill was not returned"
            );
            assert_eq!(
                probe.running_at_return.load(Ordering::SeqCst),
                0,
                "take returned the kill while a read was still running"
            );
        }
    }

    // A step run inline wakes the producer while it runs: the wake is kept
    // and the producer is polled again after the step, so the run finishes.
    #[test]
    fn a_wake_during_an_inline_step_polls_the_producer_again() {
        const ROUNDS: usize = 50;
        for _ in 0..10 {
            let statement = crate::StatementMemory::default();
            let mut run = StatementRun::open(&statement, 7, on_demand());
            let outlet = run.run.scope.outlet.clone();
            let host = run.host("tidb-tiforth-inline-wake-test", 2);
            run.spawn(async move {
                DispatchHost::<ArrowTypes>::enter_tasks(&*host.dispatch, 1);
                for _ in 0..ROUNDS {
                    let woken = Arc::new(AtomicBool::new(false));
                    let parked: Arc<Mutex<Option<Waker>>> = Arc::default();
                    // Polled first, so its waker is parked when the step runs.
                    let waiter = poll_fn(|cx| {
                        if woken.load(Ordering::SeqCst) {
                            return Poll::Ready(());
                        }
                        *lock(&parked) = Some(cx.waker().clone());
                        Poll::Pending
                    });
                    let (wake, slot) = (woken.clone(), parked.clone());
                    let step = DispatchHost::<ArrowTypes>::dispatch(
                        &*host.dispatch,
                        TaskHintType::Cpu,
                        move || {
                            wake.store(true, Ordering::SeqCst);
                            if let Some(waker) = lock(&slot).take() {
                                waker.wake();
                            }
                            TaskStatus::Finished
                        },
                    );
                    let ((), status) = futures::join!(waiter, step);
                    status.map_err(|error| ExecError::internal(error.to_string()))?;
                }
                Ok(())
            });
            let (sender, done) = mpsc::channel();
            let writer = std::thread::spawn(move || {
                let taken = run.take(1024).map(|page| page.is_none());
                drop(run);
                let _ = sender.send(taken);
            });
            let ended = done
                .recv_timeout(TIMEOUT)
                .expect("a wake during an inline step was lost");
            writer.join().unwrap();
            assert!(ended.unwrap(), "the run delivered a page");
            let inline = outlet.jobs.inline_steps.load(Ordering::SeqCst);
            assert_eq!(inline, ROUNDS, "not every step ran inline");
        }
    }

    /// A source with a backend group whose one step waits, on its thread,
    /// for the source's first step to start, and counts the waits that
    /// timed out.
    struct BackendSource {
        pages: usize,
        served: AtomicUsize,
        started: Arc<AtomicBool>,
        starved: Arc<AtomicUsize>,
    }

    impl SourceOperator<ArrowTypes> for BackendSource {
        fn name(&self) -> &str {
            "backend source"
        }

        fn source(
            &self,
            _: &TaskContext<ArrowTypes>,
            _: TaskId,
        ) -> Result<OpOutput<Page>, ArrowError> {
            self.started.store(true, Ordering::SeqCst);
            let served = self.served.fetch_add(1, Ordering::SeqCst);
            if served < self.pages {
                Ok(OpOutput::SourcePipeHasMore(page(served + 1)))
            } else {
                Ok(OpOutput::Finished(None))
            }
        }

        fn backend(&self) -> Option<broken_pipeline::TaskGroup<ArrowTypes>> {
            let started = self.started.clone();
            let starved = self.starved.clone();
            let task = broken_pipeline::Task::new("waits for the foreground", move |_, _| {
                let deadline = Instant::now() + Duration::from_secs(2);
                while !started.load(Ordering::SeqCst) {
                    if Instant::now() > deadline {
                        starved.fetch_add(1, Ordering::SeqCst);
                        break;
                    }
                    std::thread::sleep(Duration::from_micros(200));
                }
                Ok(TaskStatus::Finished)
            });
            Some(broken_pipeline::TaskGroup::new("backend", task, 1))
        }
    }

    // One foreground task and a backend group: the run may run two steps
    // at once, so no step runs inline. A backend step run inline would
    // hold the runner, and the foreground step it waits for could not be
    // dispatched.
    #[test]
    fn a_backend_group_counts_as_a_task() {
        const PAGES: usize = 20;
        for _ in 0..10 {
            let statement = crate::StatementMemory::default();
            let mut run = StatementRun::open(&statement, 7, on_demand());
            let outlet = run.run.scope.outlet.clone();
            let host = run.host("tidb-tiforth-backend-test", 2);
            let starved = Arc::new(AtomicUsize::new(0));
            let source = Arc::new(BackendSource {
                pages: PAGES,
                served: AtomicUsize::new(0),
                started: Arc::default(),
                starved: starved.clone(),
            });
            let sink = host.outlet::<ArrowTypes>(1, None);
            run.spawn(async move {
                let pipeline = Pipeline::new(
                    "backend-test",
                    vec![PipelineChannel::new(source, vec![])],
                    sink,
                );
                let result = host.run(&pipeline, 1, &context::<ArrowTypes>()).await;
                drop(pipeline);
                host.join().await;
                result
                    .map(drop)
                    .map_err(|error| ExecError::internal(error.to_string()))
            });
            let (sender, done) = mpsc::channel();
            let writer = std::thread::spawn(move || {
                let mut rows = 0;
                while let Some((_, range)) = run.take(1024).unwrap() {
                    rows += range.len();
                }
                drop(run);
                let _ = sender.send(rows);
            });
            let rows = done.recv_timeout(TIMEOUT).expect("the backend run hung");
            writer.join().unwrap();
            assert_eq!(rows, PAGES);
            assert_eq!(
                starved.load(Ordering::SeqCst),
                0,
                "the backend step held the runner"
            );
            // Once the backend group has finished, the source's steps do
            // run inline.
            assert!(outlet.jobs.inline_steps.load(Ordering::SeqCst) > 0);
        }
    }

    /// A native child that fails (or with `panics`, panics in) its
    /// `fail_at`th read and otherwise never ends. Records the thread of the
    /// failing read and counts reads after it.
    struct FailingRead {
        served: usize,
        fail_at: usize,
        panics: bool,
        failed_on: Arc<Mutex<Option<String>>>,
        after_failure: Arc<AtomicUsize>,
    }

    impl NativeRead for FailingRead {
        fn read(&mut self) -> Result<Option<Page>, ExecError> {
            self.served += 1;
            if self.fail_at > 0 && self.served > self.fail_at {
                self.after_failure.fetch_add(1, Ordering::SeqCst);
            }
            if self.served == self.fail_at {
                let thread = std::thread::current();
                *lock(&self.failed_on) = Some(thread.name().unwrap_or("").to_owned());
                if self.panics {
                    panic!("injected native read panic");
                }
                return Err(ExecError::internal("injected native read failure"));
            }
            Ok(Some(page(self.served)))
        }
    }

    const FAULT_WRITER: &str = "tiforth-fault-writer";

    #[derive(Clone, Copy, Debug)]
    enum Fault {
        // The native child fails a read.
        Read,
        // A BP sink step returns an error.
        Step,
        // A BP sink step sends the statement a kill.
        Kill,
        // The outlet's charge for a page exceeds the statement's quota.
        Memory,
        // The native child panics in a read.
        Panic,
    }

    /// Where the run's steps run.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Site {
        // Inline in the waiting writer's producer poll.
        Inline,
        // Queued, and taken by the idle waiting writer.
        Helper,
        // Queued, and pulled by a host pool thread or the run's I/O lane:
        // the writer does not help.
        Lane,
    }

    /// What the writer of a faulted run saw.
    struct Faulted {
        error: String,
        inline_steps: usize,
        // The thread the failing read ran on.
        failed_on: Option<String>,
        reads_after_failure: usize,
    }

    /// Counts pages and injects `Step` or `Kill` at the third.
    struct FaultSink {
        fault: Fault,
        statement: crate::StatementMemory,
        pages: AtomicUsize,
    }

    impl SinkOperator<ArrowTypes> for FaultSink {
        fn name(&self) -> &str {
            "fault"
        }

        fn sink(
            &self,
            _: &TaskContext<ArrowTypes>,
            _: TaskId,
            input: Option<Page>,
        ) -> Result<OpOutput<Page>, ArrowError> {
            if input.is_some() && self.pages.fetch_add(1, Ordering::SeqCst) + 1 == 3 {
                match self.fault {
                    Fault::Step => {
                        return Err(ArrowError::ComputeError("injected sink failure".into()));
                    }
                    Fault::Kill => self
                        .statement
                        .sql_killer()
                        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted),
                    Fault::Read | Fault::Memory | Fault::Panic => {}
                }
            }
            Ok(OpOutput::PipeSinkNeedsMore)
        }
    }

    /// Runs a one-task pipeline into `fault` with its steps at `site`, and
    /// returns what the writer saw.
    fn writer_error(fault: Fault, site: Site) -> Faulted {
        let statement = match fault {
            Fault::Memory => crate::StatementMemory::new(1, tidb_vardef::OomAction::Cancel, 7),
            _ => crate::StatementMemory::default(),
        };
        // On demand, every producer poll is the waiting writer's, so the
        // inline run does run its steps inline.
        let options = RunOptions {
            on_demand: true,
            // The outlet charges pages only when not quiet.
            quiet: !matches!(fault, Fault::Memory),
        };
        let mut run = StatementRun::open(&statement, 7, options);
        let outlet = run.run.scope.outlet.clone();
        outlet
            .jobs
            .no_inline
            .store(site != Site::Inline, Ordering::SeqCst);
        if site == Site::Lane {
            lock(&outlet.state)
                .help
                .as_mut()
                .expect("a helped run")
                .assist = false;
        }
        let host = run.host("tidb-tiforth-inline-fault-test", 2);
        let failed_on = Arc::new(Mutex::new(None));
        let after_failure = Arc::new(AtomicUsize::new(0));
        let reader: Arc<Mutex<dyn NativeRead>> = Arc::new(Mutex::new(FailingRead {
            served: 0,
            fail_at: if matches!(fault, Fault::Read | Fault::Panic) {
                3
            } else {
                0
            },
            panics: matches!(fault, Fault::Panic),
            failed_on: failed_on.clone(),
            after_failure: after_failure.clone(),
        }));
        let input = host.input::<ArrowTypes>("fake native child", reader);
        let sink: Arc<dyn SinkOperator<ArrowTypes>> = match fault {
            Fault::Memory => host.outlet::<ArrowTypes>(1, None),
            _ => Arc::new(FaultSink {
                fault,
                statement: statement.clone(),
                pages: AtomicUsize::new(0),
            }),
        };
        run.spawn(async move {
            let pipeline = Pipeline::new(
                "inline-fault-test",
                vec![PipelineChannel::new(input, vec![])],
                sink,
            );
            let result = host.run(&pipeline, 1, &context::<ArrowTypes>()).await;
            drop(pipeline);
            host.join().await;
            result
                .map(drop)
                .map_err(|error| ExecError::internal(error.to_string()))
        });
        let (sender, done) = mpsc::channel();
        let writer = std::thread::Builder::new()
            .name(FAULT_WRITER.to_owned())
            .spawn(move || {
                let error = loop {
                    match run.take(1024) {
                        Ok(Some(_)) => {}
                        Ok(None) => break "the run ended without an error".to_owned(),
                        Err(error) => {
                            break format!(
                                "{:?}",
                                crate::driver::DriverError::from(error).to_mysql_error()
                            );
                        }
                    }
                };
                drop(run);
                let _ = sender.send(error);
            })
            .unwrap();
        let error = done.recv_timeout(TIMEOUT).expect("the faulted run hung");
        writer.join().unwrap();
        let failed_on = lock(&failed_on).clone();
        Faulted {
            error,
            inline_steps: outlet.jobs.inline_steps.load(Ordering::SeqCst),
            failed_on,
            reads_after_failure: after_failure.load(Ordering::SeqCst),
        }
    }

    // An inline step's error, a kill and a memory refusal reach the writer
    // as the same error as when every step is dispatched.
    #[test]
    fn inline_steps_fail_with_the_dispatched_error() {
        for fault in [Fault::Read, Fault::Step, Fault::Kill, Fault::Memory] {
            for _ in 0..5 {
                let dispatched = writer_error(fault, Site::Helper);
                let inline = writer_error(fault, Site::Inline);
                let (dispatched, none) = (dispatched.error, dispatched.inline_steps);
                let (inline, ran) = (inline.error, inline.inline_steps);
                eprintln!("{fault:?}: {inline} ({ran} inline steps)");
                assert_eq!(none, 0, "{fault:?}: a step ran inline");
                assert!(ran > 0, "{fault:?}: no step ran inline");
                assert_eq!(inline, dispatched, "{fault:?}: the inline error differs");
            }
        }
    }

    // A panic in the native child's `next` is the statement's error, the
    // same as on the old HashJoin reader, wherever the read step runs:
    // inline, on the waiting writer helping, or on the run's I/O lane. The
    // run neither hangs nor aborts, and the child is not called again.
    #[test]
    fn a_native_read_panic_fails_the_statement_on_every_site() {
        // The old HashJoin reader recovered the panic with
        // `recover_worker_panic` and failed the producer with it.
        let expected = format!(
            "{:?}",
            crate::driver::DriverError::from(ExecError::internal("injected native read panic"))
                .to_mysql_error()
        );
        for site in [Site::Inline, Site::Helper, Site::Lane] {
            for _ in 0..5 {
                let faulted = writer_error(Fault::Panic, site);
                eprintln!(
                    "{site:?}: {} on {:?} ({} inline steps)",
                    faulted.error, faulted.failed_on, faulted.inline_steps
                );
                assert_eq!(
                    faulted.error, expected,
                    "{site:?}: the panic's error differs"
                );
                let on_writer = faulted.failed_on.as_deref() == Some(FAULT_WRITER);
                assert_eq!(
                    on_writer,
                    site != Site::Lane,
                    "{site:?}: the read ran on {:?}",
                    faulted.failed_on
                );
                assert_eq!(
                    faulted.inline_steps > 0,
                    site == Site::Inline,
                    "{site:?}: inline steps"
                );
                assert_eq!(
                    faulted.reads_after_failure, 0,
                    "{site:?}: the child was called after its panic"
                );
            }
        }
    }

    // A read-ahead run keeps going after the writer leaves `take` with a
    // page: what was left to the writer (a queued step, a notified runner)
    // is handed to the lanes and the pool as it leaves.
    #[test]
    fn a_read_ahead_run_continues_after_the_writer_leaves_take() {
        const PAGES: usize = 6;
        for _ in 0..20 {
            let probe = Arc::new(ReadProbe {
                stop_after: AtomicUsize::new(1),
                ..ReadProbe::default()
            });
            let stalled = Arc::new(AtomicBool::new(false));
            let seen = stalled.clone();
            read_through_service(PAGES, 1, read_ahead(), false, &probe, move |probe| {
                // No further `take`: the next page must arrive by itself.
                let outlet = outlet_of(probe);
                let deadline = Instant::now() + Duration::from_secs(2);
                loop {
                    let state = lock(&outlet.state);
                    if state.page.is_some() || state.finished {
                        break;
                    }
                    drop(state);
                    if Instant::now() > deadline {
                        seen.store(true, Ordering::SeqCst);
                        break;
                    }
                    std::thread::sleep(Duration::from_micros(200));
                }
            });
            assert!(
                !stalled.load(Ordering::SeqCst),
                "the run stalled once the writer left take"
            );
        }
    }

    // Two tasks: while the waiting writer runs a long step, a step of the
    // other task runs on a host thread. A busy writer is no capacity.
    #[test]
    fn a_busy_waiting_thread_leaves_other_steps_to_the_host() {
        const PAGES: usize = 400;
        for _ in 0..20 {
            let probe = Arc::new(ReadProbe {
                slow_writer_sink: AtomicBool::new(true),
                ..ReadProbe::default()
            });
            let rows = read_through_service(PAGES, 2, read_ahead(), true, &probe, |_| {});
            assert_eq!(rows, PAGES);
            assert!(
                probe.slowed.load(Ordering::SeqCst),
                "the writer ran no sink step"
            );
            assert_eq!(
                probe.busy_starved.load(Ordering::SeqCst),
                0,
                "no step ran elsewhere while the waiting writer was busy"
            );
        }
    }

    // Close right after the first page of an on-demand run: the run ends
    // without another `take`.
    #[test]
    fn closing_after_the_first_page_ends_an_on_demand_run() {
        const PAGES: usize = 50;
        for _ in 0..20 {
            let probe = Arc::new(ReadProbe {
                stop_after: AtomicUsize::new(1),
                ..ReadProbe::default()
            });
            // read_through_service drops the run after the first take and
            // fails on a hang.
            let rows = read_through_service(PAGES, 1, on_demand(), false, &probe, |_| {});
            assert_eq!(rows, 1);
            assert!(probe.reads.load(Ordering::SeqCst) <= PAGES + 1);
            assert_eq!(probe.overlaps.load(Ordering::SeqCst), 0);
        }
    }

    // A kill while the runner of an on-demand run is notified but not
    // polled (left for the next `take`) ends the run without a `take`.
    #[test]
    fn a_kill_ends_a_notified_unpolled_on_demand_run() {
        const PAGES: usize = 50;
        for _ in 0..20 {
            let probe = Arc::new(ReadProbe {
                stop_after: AtomicUsize::new(1),
                ..ReadProbe::default()
            });
            let ended = Arc::new(AtomicBool::new(false));
            let seen = ended.clone();
            read_through_service(PAGES, 1, on_demand(), false, &probe, move |probe| {
                let outlet = outlet_of(probe);
                let producer = lock(&outlet.state)
                    .help
                    .as_ref()
                    .and_then(|help| help.producers.first().cloned())
                    .expect("the run's producer");
                HostTask::wake_by_ref(&producer);
                {
                    let state = lock(&producer.state);
                    assert!(state.notified && state.future.is_some() && !state.scheduled);
                }
                let killer = outlet.clone();
                std::thread::spawn(move || killer.interrupt(ExecError::internal("killed")))
                    .join()
                    .unwrap();
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline {
                    if lock(&outlet.state).finished {
                        seen.store(true, Ordering::SeqCst);
                        break;
                    }
                    std::thread::sleep(Duration::from_micros(200));
                }
            });
            assert!(
                ended.load(Ordering::SeqCst),
                "the killed run waited for a take"
            );
        }
    }

    // A run dropped between open and `spawn` (a failure in between) has no
    // producer to wait for: its drop returns at once.
    #[test]
    fn a_run_dropped_before_its_producer_is_spawned_does_not_wait() {
        for options in [on_demand as fn() -> RunOptions, read_ahead] {
            let (sender, done) = mpsc::channel();
            std::thread::spawn(move || {
                let statement = crate::StatementMemory::default();
                let run = StatementRun::open(&statement, 7, options());
                let host = run.host("tidb-tiforth-unspawned-test", 1);
                drop(host);
                drop(run);
                let _ = sender.send(());
            });
            done.recv_timeout(Duration::from_secs(5))
                .expect("the unspawned run waited for a producer");
        }
    }

    /// What the nested runs saw.
    #[derive(Default)]
    struct NestProbe {
        outer: AtomicUsize,
        inner: AtomicUsize,
        // Outer reads (inner takes) made from the outer run's help.
        nested_in_outer_help: AtomicUsize,
        // An inner take that left the thread's help marks changed.
        not_restored: AtomicUsize,
        // A step of one run made from the other run's help.
        crossed: AtomicUsize,
    }

    fn help_marks() -> (usize, usize) {
        (super::super::HELPING.get(), super::super::POLLING.get())
    }

    /// Whether the thread helps the run whose outlet is at `outlet` (0
    /// while not yet known).
    fn helps(outlet: &AtomicUsize) -> bool {
        let outlet = outlet.load(Ordering::SeqCst);
        outlet != 0 && help_marks().0 == outlet
    }

    /// The inner run's native child: counts reads made from the outer
    /// run's help.
    struct InnerChild {
        pages: usize,
        served: usize,
        probe: Arc<NestProbe>,
    }

    impl NativeRead for InnerChild {
        fn read(&mut self) -> Result<Option<Page>, ExecError> {
            if helps(&self.probe.outer) {
                self.probe.crossed.fetch_add(1, Ordering::SeqCst);
            }
            if self.served == self.pages {
                return Ok(None);
            }
            self.served += 1;
            Ok(Some(page(self.served)))
        }
    }

    /// The outer run's native child is the inner run: each read is a
    /// `take` of the inner run, on whichever thread runs the read step.
    struct RunChild {
        inner: StatementRun,
        probe: Arc<NestProbe>,
    }

    impl NativeRead for RunChild {
        fn read(&mut self) -> Result<Option<Page>, ExecError> {
            let probe = &self.probe;
            let before = help_marks();
            if helps(&probe.inner) {
                probe.crossed.fetch_add(1, Ordering::SeqCst);
            }
            if helps(&probe.outer) {
                probe.nested_in_outer_help.fetch_add(1, Ordering::SeqCst);
            }
            let taken = self.inner.take(1024);
            if help_marks() != before {
                probe.not_restored.fetch_add(1, Ordering::SeqCst);
            }
            Ok(taken?.map(|(page, rows)| Arc::new(page.slice(rows.start, rows.len()))))
        }
    }

    fn outlet_address(run: &StatementRun) -> usize {
        Arc::as_ptr(&run.run.scope.outlet) as usize
    }

    /// Opens a run over `reader` delivering to its outlet, and spawns it.
    fn spawn_run(
        statement: &crate::StatementMemory,
        options: RunOptions,
        lane: &'static str,
        reader: Arc<Mutex<dyn NativeRead>>,
    ) -> StatementRun {
        let run = StatementRun::open(statement, 7, options);
        let host = run.host(lane, 1);
        let input = host.input::<ArrowTypes>("fake native child", reader);
        let sink = host.outlet::<ArrowTypes>(1, None);
        run.spawn(async move {
            let pipeline = Pipeline::new(
                "nested-run-test",
                vec![PipelineChannel::new(input, vec![])],
                sink,
            );
            let result = host.run(&pipeline, 1, &context::<ArrowTypes>()).await;
            drop(pipeline);
            host.join().await;
            result
                .map(drop)
                .map_err(|error| ExecError::internal(error.to_string()))
        });
        run
    }

    // Two runs on one waiting thread: the outer run's native child is the
    // inner run (a TiForth HashJoin over a TiForth aggregate), so the outer
    // read step, inline or helped, waits in the inner `take` and helps the
    // inner run there. The thread's help marks come back after the inner
    // `take`, and neither run takes the other's steps.
    #[test]
    fn nested_runs_on_one_waiting_thread_keep_their_own_steps() {
        const PAGES: usize = 30;
        let modes = [on_demand as fn() -> RunOptions, read_ahead];
        for (outer_mode, inner_mode) in modes.iter().flat_map(|o| modes.iter().map(move |i| (o, i)))
        {
            for _ in 0..10 {
                let probe = Arc::new(NestProbe::default());
                let statement = crate::StatementMemory::default();
                let inner = spawn_run(
                    &statement,
                    inner_mode(),
                    "tidb-tiforth-nested-inner-test",
                    Arc::new(Mutex::new(InnerChild {
                        pages: PAGES,
                        served: 0,
                        probe: probe.clone(),
                    })),
                );
                probe.inner.store(outlet_address(&inner), Ordering::SeqCst);
                let outer_on_demand = outer_mode().on_demand;
                let child = Arc::new(Mutex::new(RunChild {
                    inner,
                    probe: probe.clone(),
                }));
                let mut outer = spawn_run(
                    &statement,
                    outer_mode(),
                    "tidb-tiforth-nested-outer-test",
                    child,
                );
                probe.outer.store(outlet_address(&outer), Ordering::SeqCst);
                let (sender, done) = mpsc::channel();
                let writer = std::thread::spawn(move || {
                    let mut rows = 0;
                    let result = loop {
                        match outer.take(1024) {
                            Ok(Some((_, range))) => rows += range.len(),
                            Ok(None) => break Ok(rows),
                            Err(error) => break Err(format!("{error:?}")),
                        }
                    };
                    drop(outer);
                    let _ = sender.send(result);
                });
                let rows = done.recv_timeout(TIMEOUT).expect("the nested runs hung");
                writer.join().unwrap();
                assert_eq!(rows, Ok(PAGES));
                assert_eq!(
                    probe.not_restored.load(Ordering::SeqCst),
                    0,
                    "help marks not restored"
                );
                assert_eq!(
                    probe.crossed.load(Ordering::SeqCst),
                    0,
                    "a run took the other's step"
                );
                if outer_on_demand {
                    // Every outer read is the waiting writer's.
                    assert!(
                        probe.nested_in_outer_help.load(Ordering::SeqCst) > 0,
                        "no inner take ran in the outer run's help"
                    );
                }
            }
        }
    }
}
