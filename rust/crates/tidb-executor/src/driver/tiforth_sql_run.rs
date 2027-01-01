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
    Awaiter, CompileError, OpOutput, Pipeline, PipelineTypes, SharedAwaiter, SharedResumer,
    SharedSourceOp, SinkOperator, SourceOperator, TaskContext, TaskHintType, TaskId, TaskStatus,
};
use broken_pipeline_schedule::detail::CallbackResumer;
use std::any::Any;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Weak;
use std::time::Duration;
use tiforth_operator::spill::{poll_spill, SpillFuture, SpillPoll};
use tiforth_pipeline::wake::{GroupNotify, GroupWait};

use super::pipeline_run::{DispatchError, DispatchHost, PipelineRun};

/// The host error of a route's BP types.
pub(in crate::driver::physical_builder) trait HostError:
    Sized + Send + 'static
{
    fn host(message: &'static str) -> Self;

    /// BP's `compile` rejected a pipeline before any of it ran.
    fn compile(error: CompileError) -> Self;
}

impl HostError for ArrowError {
    fn host(message: &'static str) -> Self {
        ArrowError::ComputeError(message.into())
    }

    fn compile(error: CompileError) -> Self {
        ArrowError::ComputeError(format!("BP rejected the pipeline: {error}"))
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
/// profiler labels, its `TRACE` span and, in host parity, its recorder.
#[derive(Clone)]
pub(in crate::driver::physical_builder) struct StepScope {
    labels: Option<labels::LabelSet>,
    // The span the regions of the steps' native calls are children of
    // ([`Self::follow`]), shared by the run's steps. None in a statement
    // that is not traced.
    span: Option<Arc<Mutex<tidb_tracing::Span>>>,
    #[cfg(test)]
    forward: Option<crate::host_parity::Forward>,
    // The steps' events are dropped rather than handed over.
    #[cfg(test)]
    drop_events: bool,
    // The opening thread's recording of `Next` results, which the steps'
    // native calls add to wherever they run.
    #[cfg(test)]
    next_rows: Option<crate::driver::physical_builder::NextRows>,
}

impl StepScope {
    /// Capture on the thread that opens the run. Without `events`, what the
    /// steps record is dropped, wherever they run.
    #[cfg_attr(not(test), allow(unused_variables))]
    pub(super) fn capture(events: bool) -> Self {
        Self {
            labels: labels::goroutine_labels(),
            span: tidb_tracing::current_span().map(|span| Arc::new(Mutex::new(span))),
            #[cfg(test)]
            forward: crate::host_parity::forward(events),
            #[cfg(test)]
            drop_events: !events,
            #[cfg(test)]
            next_rows: crate::driver::physical_builder::next_rows_recording(),
        }
    }

    /// The steps that run from here on make their native calls under this
    /// thread's span, as Go passes the ctx of a Next to the reads it makes.
    fn follow(&self) {
        if let (Some(span), Some(current)) = (&self.span, tidb_tracing::current_span()) {
            *lock(span) = current;
        }
    }

    pub(super) fn enter<R>(&self, f: impl FnOnce() -> R) -> R {
        let span = self.span.as_ref().map(|span| lock(span).clone());
        let _span = span.map(|span| tidb_tracing::with_thread_span(Some(span)));
        with_worker_labels(self.labels.as_ref(), || {
            #[cfg(test)]
            return crate::driver::physical_builder::with_next_rows_recording(
                self.next_rows.as_ref(),
                || crate::host_parity::with_forward(self.forward.as_ref(), f),
            );
            #[cfg(not(test))]
            f()
        })
    }

    /// Hand the events recorded on host workers to the opening thread.
    fn flush(&self) {
        #[cfg(test)]
        match &self.forward {
            Some(forward) if self.drop_events => forward.lock().unwrap().clear(),
            forward => crate::host_parity::flush_forward(forward.as_ref()),
        }
    }

    fn wrap<F: Future + Send + 'static>(self, future: F) -> BoxFuture<'static, F::Output> {
        let mut future = Box::pin(future);
        poll_fn(move |cx| self.enter(|| future.as_mut().poll(cx))).boxed()
    }
}

/// Dispatches a run's steps to the host CPU pool and the run's I/O lane.
///
/// A CPU step may wait on that pool for the memory arbitrator, as the native
/// HashAgg's and Projection's workers do on the same process-wide pool: it
/// adds no new way to starve it.
pub(in crate::driver::physical_builder) struct HostDispatch {
    io: Arc<LanePool>,
    failure: Option<LaneFailure>,
    scope: StepScope,
    drain: Arc<DispatchDrain>,
    // A helped run queues each step where the waiting writer can take it.
    outlet: Arc<Outlet>,
    // The BP tasks of this run whose steps may run now, a backend group's
    // included (`DispatchHost::enter_tasks`).
    tasks: Arc<AtomicUsize>,
    // I/O pulls asked for on one of this run's lanes, run by that lane
    // after its current step (`LanePull`).
    deferred_io: Arc<AtomicUsize>,
    // Its native reads go on beside each other (`RunHost::read_in_parallel`).
    parallel_reads: AtomicBool,
}

thread_local! {
    // The outlet whose I/O lane pull this thread is running, if any.
    static IO_PULL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Marks the calling thread as one of `outlet`'s I/O lanes while a pull
/// runs. A lane admits no more pulls than it has lanes, and this pull holds
/// one, so a pull this thread asks for meanwhile (a read step that fails
/// the producer and hands its queued peer read to the lanes) must not wait
/// for a lane: the lane runs it after its current step instead.
struct LanePull(usize);

impl LanePull {
    fn enter(outlet: &Outlet) -> Self {
        Self(IO_PULL.replace(std::ptr::from_ref(outlet) as usize))
    }

    fn on_lane(outlet: &Outlet) -> bool {
        IO_PULL.get() == std::ptr::from_ref(outlet) as usize
    }
}

impl Drop for LanePull {
    fn drop(&mut self) {
        IO_PULL.set(self.0);
    }
}

impl HostDispatch {
    pub(super) fn new(
        name: &'static str,
        io_lanes: usize,
        scope: StepScope,
        outlet: Arc<Outlet>,
    ) -> Arc<Self> {
        Self::with_io(Arc::new(LanePool::new(name, io_lanes)), scope, outlet, None)
    }

    fn with_io(
        io: Arc<LanePool>,
        scope: StepScope,
        outlet: Arc<Outlet>,
        failure: Option<LaneFailure>,
    ) -> Arc<Self> {
        let on_repost = failure.clone();
        let lanes = Arc::downgrade(&io);
        let pulled = Arc::downgrade(&outlet);
        let deferred_io = Arc::new(AtomicUsize::new(0));
        let deferred = deferred_io.clone();
        // A pull the gate turned away is submitted again once it opens.
        outlet.set_repost(Arc::new(move |io, queue| {
            let Some(outlet) = pulled.upgrade() else {
                return;
            };
            #[cfg(test)]
            outlet.jobs.pool_job();
            if io {
                if LanePull::on_lane(&outlet) {
                    deferred.fetch_add(1, Ordering::SeqCst);
                    return;
                }
                if let Some(lanes) = lanes.upgrade() {
                    let pull = Self::pull(outlet, io, deferred.clone());
                    let _ = submit_io(&lanes, &on_repost, queue, pull);
                }
            } else {
                worker_pool::enqueue_public(Box::new(Self::pull(outlet, io, deferred.clone())));
            }
        }));
        Arc::new(Self {
            io,
            failure,
            scope,
            drain: Arc::default(),
            outlet,
            tasks: Arc::default(),
            deferred_io,
            parallel_reads: AtomicBool::new(false),
        })
    }

    /// Whether the step dispatched now runs inline: the run has one task
    /// whose steps may run now, so no other step of it could run meanwhile
    /// or wait for this one, and the outlet's waiting
    /// thread is polling the producer with the gate open
    /// (`Outlet::runs_inline`). `io`: an I/O step or a native read, which
    /// never runs inline on a shared CPU pool thread, nor where the run's one
    /// task waits for several reads at once.
    fn runs_inline(&self, io: bool) -> bool {
        let inline = self.tasks.load(Ordering::SeqCst) == 1
            && !(io && self.parallel_reads.load(Ordering::Relaxed))
            && self.outlet.runs_inline(io);
        #[cfg(test)]
        if inline {
            self.outlet.jobs.inline_step();
        } else {
            self.outlet.jobs.queued_step();
        }
        inline
    }

    /// One lane pull. An I/O lane then runs the pulls asked for on it
    /// meanwhile (`LanePull`), one queued step each.
    fn pull(
        outlet: Arc<Outlet>,
        io: bool,
        deferred: Arc<AtomicUsize>,
    ) -> impl FnOnce() + Send + 'static {
        move || {
            let _lane = io.then(|| LanePull::enter(&outlet));
            let mut pulls = 1;
            while pulls > 0 {
                pulls -= 1;
                if let Some(step) = outlet.pop_step(io) {
                    // A lane task that unwinds still owes the writer the
                    // running-step decrement before the failure wakes it.
                    struct Running<'a>(&'a Outlet);
                    impl Drop for Running<'_> {
                        fn drop(&mut self) {
                            self.0.step_done();
                        }
                    }
                    let _running = Running(&outlet);
                    if io {
                        step();
                    } else {
                        // A CPU pull runs on a pool thread: the producer
                        // poll its step's result wakes runs here next, before
                        // the step is counted done (`carrying`). An I/O lane
                        // polls no producer.
                        super::carrying(&outlet, false, step);
                    }
                    #[cfg(test)]
                    outlet.jobs.before_step_done(io);
                }
                if io {
                    pulls += deferred.swap(0, Ordering::SeqCst);
                }
            }
        }
    }

    /// `queue`: the caller must not wait for a lane, not even its own: a
    /// read step handing the child's lock to the next read (`hand_off`),
    /// which then runs on a free lane or once one frees, while the caller
    /// finishes its own read. `busy`: the caller has a step to finish first,
    /// so it does not take this one itself (`Outlet::queue_step`).
    fn submit(&self, io: bool, queue: bool, busy: bool, work: Step) -> Result<(), ()> {
        let helped = lock(&self.outlet.state).help.is_some();
        if helped {
            // A lane gets one pull per queued step that no idle waiting
            // thread takes. Whichever thread removes a step first runs it; a
            // later pull finds another step or nothing.
            let [cpu, io_pulls] = self.outlet.queue_step(io, busy, work);
            // Pair with the failure path draining this queue. A concurrent
            // enqueue either precedes that drain or observes the failure.
            if io
                && self
                    .failure
                    .as_ref()
                    .is_some_and(|f| f.failed.load(Ordering::Acquire))
            {
                discard_io(&self.outlet);
                return Err(());
            }
            for (lane, pulls) in [(false, cpu), (true, io_pulls)] {
                for _ in 0..pulls {
                    #[cfg(test)]
                    self.outlet.jobs.pool_job();
                    if lane && !queue && LanePull::on_lane(&self.outlet) {
                        self.deferred_io.fetch_add(1, Ordering::SeqCst);
                        continue;
                    }
                    let pull = Self::pull(self.outlet.clone(), lane, self.deferred_io.clone());
                    if lane {
                        submit_io(&self.io, &self.failure, queue, pull)?;
                    } else {
                        worker_pool::enqueue_public(Box::new(pull));
                    }
                }
            }
        } else if io {
            submit_io(&self.io, &self.failure, queue, work)?;
        } else {
            worker_pool::enqueue_public(work);
        }
        Ok(())
    }

    /// Runs a host step that is not a BP callback, such as a native read,
    /// under this run's admission: the run is not joined until it returns.
    fn spawn(&self, io: bool, step: impl FnOnce() + Send + 'static) -> Result<(), ()> {
        self.spawn_with(io, false, false, step)
    }

    /// [`Self::spawn`] of a native read that must not wait for a lane
    /// (`submit`'s `queue`).
    fn spawn_queued(&self, step: impl FnOnce() + Send + 'static) -> Result<(), ()> {
        self.spawn_with(true, true, false, step)
    }

    /// [`Self::spawn_queued`] from inside a step that goes on after it.
    fn spawn_beside(&self, step: impl FnOnce() + Send + 'static) -> Result<(), ()> {
        self.spawn_with(true, true, true, step)
    }

    fn spawn_with(
        &self,
        io: bool,
        queue: bool,
        busy: bool,
        step: impl FnOnce() + Send + 'static,
    ) -> Result<(), ()> {
        if self.runs_inline(io) {
            // Already in the step scope: the producer runs in it.
            step();
            return Ok(());
        }
        let admission = Admission::new(&self.drain);
        let scope = self.scope.clone();
        self.submit(
            io,
            queue,
            busy,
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
        let io = matches!(lane, TaskHintType::Io);
        if self.runs_inline(io) {
            // Already in the step scope, and the producer cannot reach its
            // join while the step runs inside its poll.
            return Ok(step());
        }
        let (reply, done) = oneshot::channel();
        let ticket = DispatchTicket::new(step, &self.drain);
        let queued = ticket.0.clone();
        let scope = self.scope.clone();
        let outlet = self.outlet.clone();
        let worker = move || {
            let work = lock(&queued).take();
            if let Some(Work { step, _admission }) = work {
                if reply.is_canceled() {
                    drop(step);
                    return;
                }
                let result = scope.enter(step);
                super::carry_from_here(&outlet);
                let _ = reply.send(result);
            }
        };
        self.submit(io, false, false, Box::new(worker))
            .map_err(|()| T::Error::host("TiDB BP I/O lanes closed"))?;
        let result = done
            .await
            .map_err(|_| T::Error::host("TiDB BP worker did not return"));
        drop(ticket);
        result
    }
}

/// The tasks of a run whose steps may run now, for those of them that wait until
/// another one wakes them: they count as none meanwhile, so that the thread that
/// waits for the rows can run the last one that works (`HostDispatch::runs_inline`).
#[derive(Default)]
pub(super) struct StepTasks(Arc<AtomicUsize>);

impl StepTasks {
    pub(super) fn rests(&self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }

    /// Told before it is woken.
    pub(super) fn goes_on(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub(super) fn count(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

/// The run's dispatch and statement scope, owned by its producer.
pub(in crate::driver::physical_builder) struct RunHost {
    dispatch: Arc<HostDispatch>,
    scope: Arc<ReaderScope>,
    own_lanes: Mutex<Vec<Arc<LanePool>>>,
}

/// How long the tasks of a run over several workers go on in one dispatched
/// step ([`RunHost::run`]). Between two steps of a task the driver is polled
/// and a pool thread is woken, which costs as much as aggregating a page.
const TASK_SLICE: Duration = Duration::from_millis(5);
const TASK_SLICE_STEPS: NonZeroUsize = NonZeroUsize::new(256).unwrap();

impl RunHost {
    pub(in crate::driver::physical_builder) fn statement(&self) -> &crate::StatementMemory {
        &self.scope.statement
    }

    /// The statement and outlet this run's native readers answer to.
    pub(super) fn reader_scope(&self) -> &Arc<ReaderScope> {
        &self.scope
    }

    /// The tasks of this run whose steps may run now.
    pub(super) fn step_tasks(&self) -> StepTasks {
        StepTasks(self.dispatch.tasks.clone())
    }

    /// Runs one pipeline through the driver and returns its sink's
    /// implicit source. Each of several tasks goes on while it is ready, for
    /// up to [`TASK_SLICE`], as a native worker does. It stops where it would
    /// have without that: at a page the writer has not taken, at a read, and,
    /// checked before every step, at a KILL or a failure.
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
        self.run_parked(pipeline, dop, context, &[]).await
    }

    /// [`Self::run`], whose last tasks start when `parked` are resumed, one
    /// for each of them.
    pub(in crate::driver::physical_builder) async fn run_parked<T>(
        &self,
        pipeline: &Pipeline<T>,
        dop: usize,
        context: &Arc<TaskContext<T>>,
        parked: &[SharedResumer],
    ) -> Result<Option<SharedSourceOp<T>>, T::Error>
    where
        T: PipelineTypes + 'static,
        T::Error: HostError,
    {
        let run = if dop > 1 {
            match crate::r390::on(crate::r390::Rule::Slice) {
                true => PipelineRun::with_cpu_time_slice(TASK_SLICE_STEPS, TASK_SLICE),
                false => PipelineRun::default(),
            }
        } else {
            PipelineRun::default()
        };
        let wait = |resumer: &SharedResumer| Arc::new(Wait(vec![resumer.clone()])) as SharedAwaiter;
        let run = run.parked(parked.iter().map(wait).collect());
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
            Err(DispatchError::Compile(error)) => Err(T::Error::compile(error)),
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
        self.input_on(name, reader, None)
    }

    /// [`Self::input`], whose reads `lane` runs, if any: with
    /// [`Self::own_lanes`] the run's waiting thread hands up the pages of the
    /// other tasks during a long read.
    pub(super) fn input_on<T: 'static>(
        &self,
        name: &'static str,
        reader: Arc<Mutex<dyn NativeRead>>,
        lane: Option<IoLane>,
    ) -> Arc<NativeInput<T>> {
        let service = Arc::new(ReadService {
            reader,
            next_seq: AtomicU64::new(0),
            ordered: AtomicBool::new(false),
            state: Mutex::default(),
            dispatch: self.dispatch.clone(),
            lane,
            scope: self.scope.clone(),
            #[cfg(test)]
            after_read: Mutex::default(),
        });
        let killed = Arc::downgrade(&service);
        self.scope.on_kill(Arc::new(move || {
            if let Some(service) = killed.upgrade() {
                service.kill();
            }
        }));
        Arc::new(NativeInput {
            name,
            service,
            _types: PhantomData,
        })
    }

    /// The run's tasks read several children at once, each on an I/O lane,
    /// even where the run has one task. Set before the pipeline that reads
    /// them runs.
    pub(super) fn read_in_parallel(&self) {
        self.dispatch.parallel_reads.store(true, Ordering::Relaxed);
    }

    /// This run's I/O lanes, for reads its pipes ask for.
    pub(super) fn io_lane(&self) -> IoLane {
        IoLane {
            dispatch: self.dispatch.clone(),
            own: None,
        }
    }

    /// `lanes` more I/O lanes of this run, for the same, which only they run:
    /// its waiting thread stays free for other steps. They are idle lanes of
    /// the process, `name`'s, where it has some, and go back when the run is
    /// dropped, after its join.
    pub(super) fn own_lanes(&self, name: &'static str, lanes: usize) -> IoLane {
        let own = Arc::new(LanePool::new(name, lanes));
        lock(&self.own_lanes).push(own.clone());
        IoLane {
            dispatch: self.dispatch.clone(),
            own: Some(own),
        }
    }

    /// [`FirstPages::of`] on this run's I/O lane. Returns whether `reader` has
    /// ended, and a reader that hands the pages up first.
    pub(super) async fn read_first(
        &self,
        reader: Arc<Mutex<dyn NativeRead>>,
        rows: usize,
        most: usize,
    ) -> Result<(Arc<Mutex<dyn NativeRead>>, bool), ArrowError> {
        /// The run's one task meanwhile, so that its waiting thread reads.
        struct OneTask<'a>(&'a HostDispatch);
        impl Drop for OneTask<'_> {
            fn drop(&mut self) {
                self.0.tasks.fetch_sub(1, Ordering::SeqCst);
            }
        }
        self.dispatch.tasks.fetch_add(1, Ordering::SeqCst);
        let _task = OneTask(&self.dispatch);
        let (reply, done) = oneshot::channel();
        let read = move || {
            let _ = reply.send(FirstPages::of(reader, rows, most));
        };
        self.read_ahead(read)?;
        let first = done
            .await
            .map_err(|_| ArrowError::host("a TiDB read did not return"))?;
        let ended = first.ended();
        Ok((Arc::new(Mutex::new(first)), ended))
    }

    /// From now on the steps of this run go on whether or not the writer
    /// waits (`RunOptions::on_demand`).
    pub(super) fn run_ahead(&self) {
        self.scope.outlet.run_ahead();
    }

    /// Runs `read`, a native read no pipeline waits for yet, on this run's
    /// I/O lane. The run is not joined until it returns.
    pub(super) fn read_ahead(
        &self,
        read: impl FnOnce() + Send + 'static,
    ) -> Result<(), ArrowError> {
        self.dispatch
            .spawn(true, read)
            .map_err(|()| ArrowError::host("TiDB reader lanes closed"))
    }

    /// The BP sink that delivers pages to the SQL writer. It gathers the
    /// rows a batch carries into one page with `memory`, the fragment's.
    pub(in crate::driver::physical_builder) fn outlet<T: 'static>(
        &self,
        dop: usize,
        memory: &HostMemory,
        accepted: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    ) -> Arc<OutletSink<T>> {
        self.scope.outlet.lanes(dop);
        Arc::new(OutletSink {
            outlet: self.scope.outlet.clone(),
            statement: self.scope.statement.clone(),
            memory: memory.clone(),
            pending: (0..dop).map(|_| Mutex::default()).collect(),
            accepted,
            _types: PhantomData,
        })
    }

    /// The sink tasks of this run may write their rows with `writer`.
    pub(in crate::driver::physical_builder) fn write_on_lanes(&self, writer: LaneWriter) {
        let _ = self.scope.outlet.lane_writer.set(Arc::new(writer));
    }

    /// Tests: [`Self::outlet`] charging the run's statement.
    #[cfg(test)]
    pub(in crate::driver::physical_builder) fn statement_outlet<T: 'static>(
        &self,
        dop: usize,
    ) -> Arc<OutletSink<T>> {
        let memory = tidb_tiforth_statement::bind_page(self.statement()).expect("a page budget");
        self.outlet(dop, &memory, None)
    }

    /// The run's outlet releases the outputs of its `tasks` sink tasks in
    /// the order of their inputs (`Outlet::release_in_order`): each input's
    /// number is given where its task takes it (`NativeInput::in_order`).
    /// Only for several tasks: one task publishes in its input's order
    /// anyway.
    pub(in crate::driver::physical_builder) fn release_in_order(&self, tasks: usize) {
        if tasks > 1 {
            self.scope.outlet.release_in_order(tasks);
        }
    }

    /// Each sink task of this run holds its page until the writer takes it
    /// from the one-page outlet (`Outlet::hold_until_taken`).
    pub(in crate::driver::physical_builder) fn hold_pages_until_taken(&self) {
        self.scope.outlet.hold_until_taken();
    }

    /// Each input of this ordered run, which holds its pages until they are
    /// taken, has one output at most (`Outlet::one_output_each`).
    pub(in crate::driver::physical_builder) fn one_output_each(&self) {
        self.scope.outlet.one_output_each();
    }

    /// Fails this run with a task's error in the order of the inputs
    /// (`Outlet::fail_in_order`).
    pub(in crate::driver::physical_builder) fn input_ordered_failure(&self) -> InputOrderedFailure {
        InputOrderedFailure(self.scope.clone(), 0)
    }

    /// Whether the run ends once a LIMIT over its join has its rows
    /// (`Enough`).
    pub(super) fn has_limit(&self) -> bool {
        self.scope.outlet.enough.get().is_some()
    }

    /// The pipeline has ended for a LIMIT that has its rows
    /// (`Outlet::settle`).
    pub(in crate::driver::physical_builder) fn settle(&self) {
        self.scope.outlet.settle();
    }

    /// Waits for every admitted step of this run.
    pub(in crate::driver::physical_builder) async fn join(&self) {
        self.dispatch.join().await
    }
}

/// The first pages of a native child, and then its others. They are read before
/// the operators that take them are made: a run chooses its tasks by them.
pub(in crate::driver::physical_builder) struct FirstPages {
    reader: Arc<Mutex<dyn NativeRead>>,
    pages: VecDeque<Page>,
    /// How the child ended meanwhile.
    end: Option<Result<(), ExecError>>,
}

impl FirstPages {
    /// Reads pages of `reader` on this thread until they have `rows` rows or
    /// are `most`, or it ends. An error of it is its end, which comes after
    /// them.
    pub(in crate::driver::physical_builder) fn of(
        reader: Arc<Mutex<dyn NativeRead>>,
        mut rows: usize,
        most: usize,
    ) -> Self {
        let mut pages = VecDeque::new();
        let mut end = None;
        let mut child = lock(&reader);
        while rows > 0 && pages.len() < most && end.is_none() {
            let read =
                tidb_driver_error::panic_recovery::recover_worker_panic(|| child.read_for(0));
            match read {
                Ok(Some(page)) => {
                    rows = rows.saturating_sub(page.num_rows());
                    pages.push_back(page);
                }
                Ok(None) => end = Some(Ok(())),
                Err(error) => end = Some(Err(error)),
            }
        }
        drop(child);
        Self { reader, pages, end }
    }

    /// Whether these are all its pages.
    pub(in crate::driver::physical_builder) fn ended(&self) -> bool {
        self.end.is_some()
    }
}

/// The tasks of a run that knows its first pages: those of the native
/// executors it replaces, or one, where its input ended with them. More would
/// only start and end.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::driver::physical_builder) enum RunTasks {
    One,
    Planned,
}

impl RunTasks {
    /// The most pages read before the tasks are chosen: a first one with fewer
    /// rows than were asked for can be the only one, and the next read tells.
    pub(in crate::driver::physical_builder) fn pages() -> usize {
        match crate::r390::on(crate::r390::Rule::Short) {
            true => 2,
            false => 0,
        }
    }

    /// Of a run that has read `first`.
    pub(in crate::driver::physical_builder) fn after(first: &FirstPages) -> Self {
        match first.ended() {
            true => Self::One,
            false => Self::Planned,
        }
    }

    /// Of an operator or a pipeline of `planned` tasks.
    pub(in crate::driver::physical_builder) fn of(self, planned: NonZeroUsize) -> NonZeroUsize {
        match self {
            Self::One => NonZeroUsize::MIN,
            Self::Planned => planned,
        }
    }
}

impl NativeRead for FirstPages {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        self.read_for(0)
    }

    fn read_for(&mut self, task: TaskId) -> Result<Option<Page>, ExecError> {
        if let Some(page) = self.pages.pop_front() {
            return Ok(Some(page));
        }
        match self.end.take() {
            Some(end) => end.map(|()| None),
            None => lock(&self.reader).read_for(task),
        }
    }
}

/// I/O lanes of a run ([`RunHost::io_lane`], [`RunHost::own_lanes`]).
pub(super) struct IoLane {
    dispatch: Arc<HostDispatch>,
    own: Option<Arc<LanePool>>,
}

impl IoLane {
    /// Runs `read` on one of them, or on the run's waiting thread unless they
    /// are lanes of its own; never inside this call. The run is not joined
    /// until it returns.
    pub(super) fn spawn(&self, read: impl FnOnce() + Send + 'static) -> Result<(), ()> {
        let admission = Admission::new(&self.dispatch.drain);
        let scope = self.dispatch.scope.clone();
        let read = move || {
            scope.enter(read);
            drop(admission);
        };
        match &self.own {
            Some(own) => own.submit_or_queue(read).map(drop),
            None => self.dispatch.submit(true, true, false, Box::new(read)),
        }
    }
}

/// Fails an ordered run in input order: the error of the earliest input
/// that failed, as the native ProjectionExec returns it.
#[derive(Clone)]
pub(in crate::driver::physical_builder) struct InputOrderedFailure(Arc<ReaderScope>, usize);

impl InputOrderedFailure {
    /// The same for the pipe at `place` above the join of the run, whose
    /// failures count until a LIMIT from there up has its rows; the join and
    /// what it reads are at 0.
    pub(in crate::driver::physical_builder) fn at(&self, place: usize) -> Self {
        Self(self.0.clone(), place)
    }

    /// Task `task` failed on its current input with `error`. Ready once
    /// the run has failed: with `error` if no earlier input failed.
    pub(in crate::driver::physical_builder) fn fail(
        &self,
        task: TaskId,
        error: ExecError,
    ) -> SpillFuture<()> {
        let Self(scope, place) = self.clone();
        Box::pin(async move {
            scope
                .outlet
                .fail_in_order(&scope.statement, (task, place), error)
                .await;
            Err(ArrowError::ComputeError("TiDB SQL input failed".into()))
        })
    }

    /// Task `task` asks for its next input: its current one, if any, is done
    /// (`Outlet::order_next`).
    pub(in crate::driver::physical_builder) fn next_input(&self, task: TaskId) {
        self.0.outlet.order_next(task);
    }

    /// The pipeline whose tasks took the inputs has ended.
    pub(in crate::driver::physical_builder) fn ended(&self) {
        self.0.outlet.end_ordered_release();
    }

    /// Waits for the turn of `task`'s current input, and until the writer waits
    /// for rows (`Outlet::input_turn`).
    pub(in crate::driver::physical_builder) fn turn(&self, task: TaskId) -> SpillFuture<bool> {
        self.turn_with(task, true)
    }

    /// The same whether or not the writer waits.
    pub(super) fn next_in_order(&self, task: TaskId) -> SpillFuture<bool> {
        self.turn_with(task, false)
    }

    fn turn_with(&self, task: TaskId, asked: bool) -> SpillFuture<bool> {
        let Self(scope, place) = self.clone();
        Box::pin(async move { Ok(scope.outlet.input_turn((task, place), asked).await) })
    }
}

thread_local! {
    // Set while a task whose warnings wait for its input's turn evaluates on
    // this thread: the warnings its calls reported (`keep_task_warning`).
    static TASK_WARNINGS: std::cell::RefCell<Option<Vec<tidb_terror::MysqlError>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs one task's evaluation, whose warnings are added to `held` instead of
/// reaching the statement.
pub(in crate::driver::physical_builder) fn with_task_warnings<R>(
    held: &mut Vec<tidb_terror::MysqlError>,
    evaluate: impl FnOnce() -> R,
) -> R {
    /// Puts the enclosing list back on every exit, as `with_task_errors`.
    struct Restore<'a>(
        &'a mut Vec<tidb_terror::MysqlError>,
        Option<Vec<tidb_terror::MysqlError>>,
    );
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            let outer = self.1.take();
            let kept = TASK_WARNINGS.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), outer));
            *self.0 = kept.unwrap_or_default();
        }
    }
    let list = std::mem::take(held);
    let outer = TASK_WARNINGS.with(|slot| slot.borrow_mut().replace(list));
    let _restore = Restore(held, outer);
    evaluate()
}

/// A reported warning: kept for the task evaluating on this thread
/// (`with_task_warnings`), or returned to the caller when none does.
pub(in crate::driver::physical_builder) fn keep_task_warning(
    warning: tidb_terror::MysqlError,
) -> Option<tidb_terror::MysqlError> {
    TASK_WARNINGS.with(|slot| match &mut *slot.borrow_mut() {
        Some(kept) => {
            // A statement keeps no more.
            if kept.len() < usize::from(u16::MAX) {
                kept.push(warning);
            }
            None
        }
        None => Some(warning),
    })
}

thread_local! {
    // Set while a task of an ordered run evaluates on this thread: the
    // error its calls reported (`keep_task_error`).
    static TASK_ERROR: std::cell::RefCell<Option<Option<tidb_terror::MysqlError>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs one task's evaluation and returns, with its result, the error it
/// reported on this thread (`keep_task_error`): several tasks report at
/// once, and each run keeps the error of its earliest failed input.
pub(in crate::driver::physical_builder) fn with_task_errors<R>(
    evaluate: impl FnOnce() -> R,
) -> (R, Option<tidb_terror::MysqlError>) {
    /// Puts the enclosing slot back on every exit, a panic included: the
    /// driver catches a pipe's panic and keeps the thread, and a slot left
    /// set would swallow a later run's error on this thread.
    struct Restore(Option<Option<Option<tidb_terror::MysqlError>>>);
    impl Restore {
        fn finish(mut self) -> Option<Option<tidb_terror::MysqlError>> {
            let outer = self.0.take().expect("restored once");
            TASK_ERROR.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), outer))
        }
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some(outer) = self.0.take() {
                TASK_ERROR.with(|slot| *slot.borrow_mut() = outer);
            }
        }
    }
    let restore = Restore(Some(
        TASK_ERROR.with(|slot| slot.borrow_mut().replace(None)),
    ));
    let result = evaluate();
    let error = restore.finish();
    (result, error.flatten())
}

/// A reported error: kept for the task evaluating on this thread
/// (`with_task_errors`), or returned to the caller when none does.
pub(in crate::driver::physical_builder) fn keep_task_error(
    error: tidb_terror::MysqlError,
) -> Option<tidb_terror::MysqlError> {
    TASK_ERROR.with(|slot| match &mut *slot.borrow_mut() {
        Some(kept) => {
            // As the one task's slot (`SqlFragment::sql_error`).
            *kept = Some(error);
            None
        }
        None => Some(error),
    })
}

/// A native child executor as the read service sees it.
pub(in crate::driver::physical_builder) trait NativeRead:
    Send
{
    /// One native `next`, converted. None at the child's end.
    fn read(&mut self) -> Result<Option<Page>, ExecError>;

    /// [`Self::read`] for the request of BP task `task`.
    fn read_for(&mut self, task: TaskId) -> Result<Option<Page>, ExecError> {
        let _ = task;
        self.read()
    }

    /// The host's rows of the page it returned last.
    fn host(&mut self) -> HostPage {
        HostPage::default()
    }
}

enum Request {
    Idle,
    Waiting(SharedResumer),
    // A page with its number in the child's read order.
    Ready(Result<Option<(u64, Page, HostPage)>, ()>),
    // The child's own error in an ordered run: the task's failure of the
    // run, waiting for its turn (`Outlet::fail_in_order`).
    Failing(SpillFuture<()>),
}

#[derive(Default)]
struct InputState {
    // Per BP task.
    requests: Vec<Request>,
    // Tasks waiting for a read, in arrival order.
    queue: VecDeque<TaskId>,
    ended: bool,
    // While set, the read steps that may still start; a request beyond
    // them waits in the queue without a step (`held`).
    budget: Option<usize>,
    held: usize,
    // Read steps started and not yet given a job. At most one step job at a
    // time waits for or holds the child's lock (`running`): the child is read
    // under that lock anyway, so a second job would only wait on it, holding
    // an I/O thread (#refine:#155). The job hands the lock's turn to the next
    // started step as it lets the lock go, so a step's work after the read
    // still overlaps the next read, as with one job per step.
    starts: usize,
    running: bool,
    // The run reads the child to its end (`NativeInput::read_to_end`).
    to_end: bool,
}

/// One native child shared by the tasks of a BP source. Each request of a
/// task is served by one read step on the run's I/O lane, and the steps
/// call the child under the reader's own lock, in arrival order, so the
/// child sees one `next` at a time on whichever thread runs the step.
/// After the child's end or a failure, the child is not called again.
///
/// In an ordered run the child's own error (#216) holds its place in the
/// read order, as an operator's error does (`InputOrderedFailure`): the
/// task that asked for that read fails the run only once every page read
/// before it was delivered, and the other tasks take the input's end.
pub(in crate::driver::physical_builder) struct NativeInput<T> {
    name: &'static str,
    service: Arc<ReadService>,
    _types: PhantomData<fn() -> T>,
}

struct ReadService {
    // The read service's lock: the only thing that orders native calls.
    reader: Arc<Mutex<dyn NativeRead>>,
    // The number of the child's next page, taken under the reader's lock:
    // the child's read order.
    next_seq: AtomicU64,
    // Each task's page carries its read number to the outlet's ordered
    // release, the child's end the count of numbers issued, and the child's
    // error its task's failure in input order (`NativeInput::in_order`).
    ordered: AtomicBool,
    // Lock order: the reader, then the run's outlet, then this state.
    // Nothing calls into the outlet while holding it.
    state: Mutex<InputState>,
    dispatch: Arc<HostDispatch>,
    // What runs the reads instead (`RunHost::input_on`).
    lane: Option<IoLane>,
    scope: Arc<ReaderScope>,
    // Tests: a stop point after the child returns, before the state lock.
    #[cfg(test)]
    after_read: Mutex<Option<Box<dyn FnMut() + Send>>>,
}

impl ReadService {
    fn read_one(self: &Arc<Self>) {
        let mut reader = lock(&self.reader);
        let Some(task) = lock(&self.state).queue.pop_front() else {
            drop(reader);
            self.hand_off();
            return;
        };
        let ended = lock(&self.state).ended;
        // The child's own end, not a read after it or a failure.
        let mut eof = false;
        // The child's own error, a recovered panic included, not a failed
        // admission.
        let mut read_failed = false;
        let result = if ended {
            Ok(None)
        } else {
            // Admission: no native call after a KILL (the statement's kill
            // signal: an atomic read, no lock, stored before any KILL
            // subscription runs), Close or a failure.
            self.check_stopped()
                .and_then(|()| self.scope.outlet.check_reads())
                .and_then(|()| {
                    // A panic in the native child is its error, as on the old
                    // HashJoin reader: it must not unwind through a lane, the
                    // waiting thread's help or the driver. The step's scope
                    // already carries the statement's labels.
                    let read = tidb_driver_error::panic_recovery::recover_worker_panic(|| {
                        reader.read_for(task)
                    });
                    read_failed = read.is_err();
                    read
                })
        };
        // Its error comes after the rows a LIMIT needs.
        let result = match result {
            Err(_) if self.scope.outlet.has_enough() => {
                read_failed = false;
                Ok(None)
            }
            result => result,
        };
        if !matches!(result, Ok(Some(_))) {
            eof = !ended && matches!(result, Ok(None));
            // Recorded before the next step can take the reader: the child
            // is not called after its end or a failure.
            lock(&self.state).ended = true;
        }
        let result = result.map(|page| {
            page.map(|page| {
                let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
                (seq, page, reader.host())
            })
        });
        // The numbers issued in all: none is taken after the end, and every
        // earlier one under an earlier hold of the reader's lock.
        let issued = self.next_seq.load(Ordering::Relaxed);
        drop(reader);
        self.hand_off();
        let ordered = self.ordered.load(Ordering::Relaxed);
        if eof && ordered {
            // The outlet's unsequenced tail waits for this end and for
            // every issued number to be done (`OrderState`). Told with no
            // lock held, before this read's end is handed to its task.
            // Another task may take the end (`ended`, recorded above)
            // before this call: its tail publication then waits, and this
            // call, or the last number's `order_next`, opens the tail.
            self.scope.outlet.order_end(issued);
        }
        // The child's error in an ordered run goes after every page read
        // before it (#216), as an operator's error on an input does: the
        // pages with earlier numbers may still be in other tasks' pipes or
        // waiting for their turn, and failing the run now would drop them.
        // The input ends here, at `issued` (the child is not called again:
        // `ended`), and this read's task fails the run once every issued
        // number is done (`NativeInput::source`). Told, as the end is, with
        // no lock held and before the task is resumed. A read the KILL
        // cancelled fails the run now, as the KILL does; so does every
        // failed admission (a KILL, Close or an earlier failure), which
        // follows no input, and an unordered run's error.
        let in_order = read_failed && ordered && self.check_stopped().is_ok();
        if in_order {
            self.scope.outlet.order_end_failed(issued);
        }
        let result = result.map_err(|error| {
            if in_order {
                return Some(InputOrderedFailure(self.scope.clone(), 0).fail(task, error));
            }
            // The writer receives the native error itself.
            self.scope
                .outlet
                .fail_producer(&self.scope.statement, error);
            None
        });
        #[cfg(test)]
        if let Some(stop) = lock(&self.after_read).as_mut() {
            stop();
        }
        let mut state = lock(&self.state);
        // A KILL while the child ran or since: the page is not stored, and
        // is released below (never on the KILL's stack). Checked under the
        // lock the page would be stored under: a signal read as 0 here was
        // stored after this read, and the KILL's release, queued after that
        // store, takes this lock after this page is stored and finds it.
        let (request, stopped) = match result {
            Ok(Some(page)) => match self.check_stopped() {
                Ok(()) => (Request::Ready(Ok(Some(page))), None),
                Err(error) => (Request::Ready(Err(())), Some((page, error))),
            },
            Ok(None) => (Request::Ready(Ok(None)), None),
            Err(Some(failing)) => (Request::Failing(failing), None),
            Err(None) => (Request::Ready(Err(())), None),
        };
        let Request::Waiting(resume) = std::mem::replace(&mut state.requests[task], request) else {
            unreachable!("a queued read has a waiting task");
        };
        drop(state);
        if let Some((page, error)) = stopped {
            drop(page);
            self.scope
                .outlet
                .fail_producer(&self.scope.statement, error);
        }
        resume.resume();
    }
}

impl<T> SourceOperator<T> for NativeInput<T>
where
    T: PipelineTypes<Batch = Batch>,
    T::Error: HostError,
{
    fn name(&self) -> &str {
        self.name
    }

    fn source(&self, ctx: &TaskContext<T>, task: TaskId) -> Result<OpOutput<Batch>, T::Error> {
        let service = &self.service;
        let ordered = service.ordered.load(Ordering::Relaxed);
        if ordered {
            // The task asks for its next input only once its sink accepted
            // every output of its current one, if any.
            service.scope.outlet.order_next(task);
        }
        let mut state = lock(&service.state);
        if state.requests.len() <= task {
            state.requests.resize_with(task + 1, || Request::Idle);
        }
        // The input number this task takes, recorded with the outlet once
        // the state lock is released: lock order is the outlet, then the
        // read service, so nothing here calls into the outlet under
        // `state`. Recording it
        // later is safe: no other task can finish this number, and this
        // task publishes nothing of it before it returns.
        let mut took = None;
        let taken = match std::mem::replace(&mut state.requests[task], Request::Idle) {
            Request::Ready(Ok(Some((seq, page, host)))) => {
                if ordered {
                    took = Some(seq);
                }
                Some(Some((page, host)))
            }
            Request::Ready(Ok(None)) => Some(None),
            Request::Ready(Err(())) => return Err(T::Error::host("TiDB native input failed")),
            // The child's error on this task's read, in an ordered run
            // (`ReadService::read_one`): the task holds no input number (it
            // finished its last one above, before it asked for this read),
            // so it fails the run once every ordered input has ended. Every
            // page read before the error is then delivered: accepted by the
            // outlet, whose writer takes accepted rows before the error.
            // The task then returns the error to BP. Until then it is
            // blocked, as `InputOrderedPipe` blocks a failed task, and its
            // failure is kept here across BP's calls. Polled with no lock
            // held: it locks the outlet, and lock order is the outlet, then
            // `state`.
            //
            // The other tasks take the input's end (`ended`) and finish
            // normally; their drains' outputs wait in the unsequenced
            // tail, which stays closed after a failed read and fails with
            // the run (`OrderState`), as a drain's own failure waits for
            // the same end (`Outlet::fail_in_order`). A KILL or Close
            // meanwhile wakes the failure, which then only returns.
            Request::Failing(mut failing) => {
                drop(state);
                return match poll_spill(ctx, &mut failing)? {
                    SpillPoll::Blocked(resume) => {
                        // Nothing else takes this slot meanwhile: the task
                        // waits for no read, and a KILL's release takes
                        // only pages.
                        lock(&service.state).requests[task] = Request::Failing(failing);
                        Ok(OpOutput::Blocked(resume))
                    }
                    SpillPoll::Ready(_) => Err(T::Error::host("TiDB native input failed")),
                };
            }
            Request::Waiting(resume) => {
                state.requests[task] = Request::Waiting(resume.clone());
                return Ok(OpOutput::Blocked(resume));
            }
            Request::Idle if state.ended => Some(None),
            Request::Idle => None,
        };
        if let Some(page) = taken {
            // One of several tasks asks for its next page before it works on
            // this one, as the native fetchers fill a chunk for each worker
            // meanwhile. A single task would only move its read to another
            // thread.
            let ahead = match crate::r390::get(crate::r390::Rule::Ahead) {
                0 => false,
                1 => state.to_end,
                _ => true,
            };
            let ahead = ahead
                && page.is_some()
                && !state.ended
                && state.budget.is_none()
                && service.dispatch.tasks.load(Ordering::SeqCst) > 1;
            if ahead {
                state.requests[task] = Request::Waiting(ctx.make_resumer()?);
                state.queue.push_back(task);
            }
            drop(state);
            if let Some(seq) = took {
                service.scope.outlet.order_take(task, seq);
            }
            if ahead {
                service
                    .start_read(true)
                    .map_err(|()| T::Error::host("TiDB reader lanes closed"))?;
            }
            return Ok(match page {
                Some((page, host)) => {
                    let batch = Batch::all(page).with_host(host);
                    OpOutput::SourcePipeHasMore(batch.map_err(|_| T::Error::host("host rows"))?)
                }
                None => OpOutput::Finished(None),
            });
        }
        let resume = ctx.make_resumer()?;
        state.requests[task] = Request::Waiting(resume.clone());
        state.queue.push_back(task);
        let start = match state.budget.as_mut() {
            None => true,
            Some(0) => false,
            Some(reads) => {
                *reads -= 1;
                true
            }
        };
        if !start {
            state.held += 1;
        }
        drop(state);
        if !start {
            // The writer waiting for this run to need a read learns it.
            service.scope.outlet.signal();
            return Ok(OpOutput::Blocked(resume));
        }
        service
            .start_read(false)
            .map_err(|()| T::Error::host("TiDB reader lanes closed"))?;
        Ok(OpOutput::Blocked(resume))
    }
}

impl ReadService {
    /// Whether the statement was stopped (KILL, or a quota KILL): its kill
    /// signal, an atomic read.
    fn check_stopped(&self) -> Result<(), ExecError> {
        check(&self.scope.statement)
    }

    /// The statement's KILL subscription, on the KILL's own stack (possibly
    /// inside the TiForth allocator's tracker lock): nothing is locked or
    /// released here. The pages read and not yet taken are moved out under
    /// the state lock and released on the public pool; the writer joins
    /// that release before it returns.
    fn kill(self: &Arc<Self>) {
        let service = self.clone();
        self.scope
            .outlet
            .release_on_pool(Box::new(move || service.release_ready()));
    }

    fn release_ready(&self) {
        let mut pages = Vec::new();
        let mut state = lock(&self.state);
        for request in &mut state.requests {
            if matches!(request, Request::Ready(Ok(Some(_)))) {
                if let Request::Ready(Ok(Some(page))) =
                    std::mem::replace(request, Request::Ready(Err(())))
                {
                    pages.push(page);
                }
            }
        }
        drop(state);
        drop(pages);
    }

    /// `ahead`: the calling step goes on, with the page it took or with its
    /// own read.
    fn start_read(self: &Arc<Self>, ahead: bool) -> Result<(), ()> {
        {
            let mut state = lock(&self.state);
            state.starts += 1;
            if state.running {
                return Ok(());
            }
            state.running = true;
        }
        let spawned = match &self.lane {
            Some(lane) => lane.spawn(self.read_step()),
            None if ahead => self.dispatch.spawn_beside(self.read_step()),
            None => self.dispatch.spawn(true, self.read_step()),
        };
        spawned.inspect_err(|()| {
            let mut state = lock(&self.state);
            state.starts -= 1;
            state.running = false;
        })
    }

    fn read_step(self: &Arc<Self>) -> impl FnOnce() + Send + 'static {
        let read = self.clone();
        move || {
            lock(&read.state).starts -= 1;
            read.read_one();
        }
    }

    /// Called by a step job as it lets the child's lock go: gives the next
    /// started step its job, or records that none is running.
    fn hand_off(self: &Arc<Self>) {
        {
            let mut state = lock(&self.state);
            if state.starts == 0 {
                state.running = false;
                return;
            }
        }
        // On this read step's own lane, which the next read must not wait for.
        let spawned = match &self.lane {
            Some(lane) => lane.spawn(self.read_step()),
            None => self.dispatch.spawn_queued(self.read_step()),
        };
        if spawned.is_err() {
            // The run's lanes closed under started steps: the writer learns
            // it, as when lifting the read limit (`unlimit_reads_beside`).
            lock(&self.state).running = false;
            self.scope.outlet.fail_producer(
                &self.scope.statement,
                ExecError::internal("TiDB reader lanes closed"),
            );
        }
    }
}

impl<T> NativeInput<T> {
    /// The run reads this child to its end before it delivers a row, so its
    /// tasks may ask for pages ahead of their work (`source`): an
    /// aggregation's input, a join's build side. Not for a child whose rows
    /// go on to the writer: a LIMIT above may end the statement before the
    /// next page, whose error or warnings it then must not get. Set before
    /// the run starts.
    pub(in crate::driver::physical_builder) fn read_to_end(&self) {
        lock(&self.service.state).to_end = true;
    }

    /// Each page a task takes carries its read number to the run's ordered
    /// release (`RunHost::release_in_order`), and the child's error fails
    /// the run after every page read before it (#216). Set before the run
    /// starts.
    pub(in crate::driver::physical_builder) fn in_order(&self) {
        self.service.ordered.store(true, Ordering::Relaxed);
    }

    /// From now on at most `reads` read steps start; a request beyond
    /// them waits without one until [`Self::unlimit_reads_beside`].
    pub(in crate::driver::physical_builder) fn limit_reads(&self, reads: usize) {
        let mut state = lock(&self.service.state);
        state.budget = Some(reads);
    }

    /// Lifts the limit and starts the reads it held back, from a read of
    /// another child, which goes on after it.
    pub(super) fn unlimit_reads_beside(&self) {
        let held = {
            let mut state = lock(&self.service.state);
            state.budget = None;
            std::mem::take(&mut state.held)
        };
        for _ in 0..held {
            if self.service.start_read(true).is_err() {
                let service = &self.service;
                service.scope.outlet.fail_producer(
                    &service.scope.statement,
                    ExecError::internal("TiDB reader lanes closed"),
                );
            }
        }
    }
}

/// Hands the rows of `page` to the writer, on a thread of sink task `task`:
/// written by `lanes` a chunk at a time, first to the end of the last one that
/// still waits for the writer and is not full, and the next once there is room for
/// it. If the statement has no memory to spare they go as the page, where that is
/// not more.
pub(super) async fn publish_written(
    outlet: &Outlet,
    lanes: &Arc<LaneWriter>,
    (page, host): (Page, HostPage),
    task: TaskId,
    statement: &crate::StatementMemory,
) -> Result<(), ExecError> {
    if !has_spare_memory(statement) {
        lanes.release_spare();
        if let Some(unwritten) = lanes.unwritten(&page, &host) {
            drop((page, host));
            return outlet
                .publish_from(unwritten, Some(task), Some(statement))
                .await;
        }
    }
    let mut first = 0;
    let last = (page.num_rows() > 0).then(|| outlet.reopen(task));
    if let Some(mut last) = last.flatten() {
        let had = last.rows();
        let rows = page.num_rows().min(last.room());
        // If this fails the same rows fail below, behind this chunk.
        let more = Arc::get_mut(&mut last).expect("a chunk of its task alone");
        first = more.append(&page, 0..rows, &host).map_or(0, |()| rows);
        outlet.give_back(last, had, task);
    }
    let mut runs = lanes.chunks(first..page.num_rows()).peekable();
    let mut page = Some((page, host));
    if first > 0 {
        if runs.peek().is_none() {
            page = None;
        }
        outlet.wait_for_room(task, statement).await?;
    }
    while let Some(rows) = runs.next() {
        let (batch, host) = page.as_ref().expect("rows of the page");
        let written = lanes.write(batch, rows, host);
        if runs.peek().is_none() {
            // Not held while the last chunk waits for its room.
            page = None;
        }
        outlet
            .publish_from(written, Some(task), Some(statement))
            .await?;
    }
    Ok(())
}

/// Delivers each page to the run's outlet; a page waits there for
/// capacity without holding a host worker.
pub(in crate::driver::physical_builder) struct OutletSink<T> {
    outlet: Arc<Outlet>,
    statement: crate::StatementMemory,
    // Charged for gathering the rows a batch carries into one page.
    memory: HostMemory,
    pending: Vec<Mutex<Option<SpillFuture<usize>>>>,
    accepted: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    _types: PhantomData<fn() -> T>,
}

impl<T> SinkOperator<T> for OutletSink<T>
where
    T: PipelineTypes<Batch = Batch>,
    T::Error: HostError + From<ArrowError>,
{
    fn name(&self) -> &str {
        "TiDB SQL result outlet"
    }

    fn sink(
        &self,
        ctx: &TaskContext<T>,
        task: TaskId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, T::Error> {
        let mut slot = lock(&self.pending[task]);
        if let Some(page) = input {
            if slot.is_some() {
                return Err(T::Error::host("TiDB BP resumed outlet with a second page"));
            }
            if page.deferred_error().is_some() {
                self.outlet.order_fails(task);
            }
            let host = page.host().clone();
            let page = materialize(&page, &self.memory)?;
            let outlet = self.outlet.clone();
            let statement = self.statement.clone();
            let rows = page.num_rows();
            // The writer receives the delivery's own error.
            let taken = move |outlet: &Outlet, statement: &_, published| match published {
                Ok(()) => Ok(rows),
                Err(error) => {
                    outlet.fail_producer(statement, error);
                    Err(ArrowError::ComputeError("TiDB SQL outlet closed".into()))
                }
            };
            let lanes = outlet.lane_writer.get().filter(|lanes| lanes.is_on());
            *slot = Some(match lanes.cloned() {
                Some(lanes) => Box::pin(async move {
                    let published =
                        publish_written(&outlet, &lanes, (page, host), task, &statement);
                    let published = published.await;
                    taken(&outlet, &statement, published)
                }),
                None => Box::pin(async move {
                    let published = outlet.publish_from(page, Some(task), Some(&statement));
                    let published = published.await;
                    taken(&outlet, &statement, published)
                }),
            });
        }
        // BP retries a parked sink with no batch.
        let Some(future) = slot.as_mut() else {
            return Ok(OpOutput::PipeSinkNeedsMore);
        };
        // While the rows wait for the writer their task does not work.
        let probes = self.outlet.probes.get();
        if let Some(probes) = probes {
            probes.goes_on(task);
        }
        match poll_spill(ctx, future)? {
            SpillPoll::Blocked(resume) => {
                if let Some(probes) = probes {
                    probes.waits(task, &self.outlet);
                }
                Ok(OpOutput::Blocked(resume))
            }
            SpillPoll::Ready(result) => {
                slot.take();
                let rows = result.map_err(|_| T::Error::host("TiDB SQL outlet closed"))?;
                if let Some(accepted) = self.accepted.as_ref().filter(|_| rows > 0) {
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
    /// The host-parity events of the run's steps reach the statement's
    /// recorder.
    pub(in crate::driver::physical_builder) step_events: bool,
    /// Above 0: the writer takes the rows it asks for, at most this many,
    /// across the pages the outlet queues (`Outlet::filled`), as a native
    /// operator fills its chunk across its input's batches. Several sink
    /// tasks queue pages ahead of it (`Outlet::lanes`). A chunk that such a
    /// task wrote (`LaneWriter`) and that does not fit behind the rows already
    /// taken goes to the next Next whole: the writer then takes fewer rows.
    pub(in crate::driver::physical_builder) fill: usize,
}

/// One run per worker of a repeatedly opened inner subplan. Only the I/O
/// lanes and their health outlive a round. Calls can move between threads but
/// the owner closes and joins one round before beginning the next.
pub(in crate::driver::physical_builder) struct StatementRun {
    io: Arc<LanePool>,
    failed: Arc<AtomicBool>,
}

const INNER_IO: &str = "tidb-tiforth-inner-io";

impl StatementRun {
    /// With `lanes` I/O lanes.
    pub(in crate::driver::physical_builder) fn new(lanes: usize) -> Self {
        Self {
            io: Arc::new(LanePool::new(INNER_IO, lanes)),
            failed: Arc::default(),
        }
    }

    pub(in crate::driver::physical_builder) fn check(&self) -> Result<(), ExecError> {
        if self.failed.load(Ordering::Acquire) {
            return Err(ExecError::internal("TiForth inner I/O lane failed"));
        }
        Ok(())
    }

    pub(in crate::driver::physical_builder) fn begin(
        &mut self,
        statement: &crate::StatementMemory,
        options: RunOptions,
    ) -> Result<(StatementRound, RunHost), ExecError> {
        // A round owns its own generation under the worker. Closing a
        // sibling must neither renew nor cancel this scope.
        let local = statement.clone().with_coprocessor_worker_scope();
        self.begin_scoped(&local, options)
    }

    /// Use the private scope also installed in this worker's native readers.
    /// Opening renews it only after the previous round has joined.
    pub(in crate::driver::physical_builder) fn begin_scoped(
        &mut self,
        statement: &crate::StatementMemory,
        options: RunOptions,
    ) -> Result<(StatementRound, RunHost), ExecError> {
        self.check()?;
        statement.renew_coprocessor_worker_scope();
        self.begin_renewed(statement, options)
    }

    /// [`Self::begin_scoped`] where the native readers have opened in that
    /// scope since it was renewed.
    pub(in crate::driver::physical_builder) fn begin_renewed(
        &mut self,
        statement: &crate::StatementMemory,
        options: RunOptions,
    ) -> Result<(StatementRound, RunHost), ExecError> {
        self.check()?;
        let round = StatementRound::within(statement, options);
        let scope = round.run.scope.clone();
        let failure = LaneFailure {
            failed: self.failed.clone(),
            scope: Arc::downgrade(&scope),
        };
        let dispatch = HostDispatch::with_io(
            self.io.clone(),
            round.step_scope.0.clone(),
            scope.outlet.clone(),
            Some(failure),
        );
        let own_lanes = Mutex::default();
        let host = RunHost {
            dispatch,
            scope,
            own_lanes,
        };
        Ok((round, host))
    }

    // After joining the producer, retire even unclaimed lane pulls and
    // observe a dropped or unwound task before accepting another round.
    pub(in crate::driver::physical_builder) fn wait(&self) -> Result<(), ExecError> {
        self.io.wait();
        self.check()
    }
}

#[derive(Clone)]
struct LaneFailure {
    failed: Arc<AtomicBool>,
    scope: Weak<ReaderScope>,
}

// A failed lane can leave deferred reads holding admissions. Release the
// captures off the outlet lock: dropping a sender can wake its producer.
fn discard_io(outlet: &Outlet) {
    let pending = lock(&outlet.state)
        .help
        .as_mut()
        .map(|help| std::mem::take(&mut help.io));
    drop(pending);
}

// LanePool catches unwinds outside our task. An armed guard also observes a
// task that the lane could not accept. Ordinary child errors are returned by
// the read service and disarm this guard just like a successful read.
struct LaneTicket(Option<LaneFailure>);

impl Drop for LaneTicket {
    fn drop(&mut self) {
        let Some(failure) = self.0.take() else { return };
        if failure.failed.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(scope) = failure.scope.upgrade() {
            scope
                .outlet
                .interrupt(ExecError::internal("TiForth inner I/O lane failed"));
            discard_io(&scope.outlet);
            scope.statement.cancel_coprocessor_workers();
            scope.notify_partition();
        }
    }
}

/// Test count: I/O work a shared pool thread queued on a full lane.
#[cfg(test)]
pub(super) static QUEUED_FROM_POOL: AtomicUsize = AtomicUsize::new(0);

/// Submits one pull or step to the run's I/O lanes. A thread of the shared
/// CPU pool (the V2 HashJoin's probe fetcher waits for this run from one)
/// does not wait for a free lane, nor does a caller that asks to `queue`
/// (a run's close, which a memory-quota KILL reaches under the tracker's
/// action lock): the work is queued and the lane task that frees a slot
/// starts it (`LanePool::submit_or_queue`). Any other thread waits for a
/// slot, as before.
fn submit_io(
    io: &LanePool,
    failure: &Option<LaneFailure>,
    queue: bool,
    step: impl FnOnce() + Send + 'static,
) -> Result<(), ()> {
    let submit = |task: Box<dyn FnOnce() + Send + 'static>| {
        let on_pool = worker_pool::on_shared_pool();
        if queue || on_pool {
            let queued = io.submit_or_queue(task)?;
            #[cfg(test)]
            if queued && on_pool {
                QUEUED_FROM_POOL.fetch_add(1, Ordering::SeqCst);
            }
            let _ = queued;
            Ok(())
        } else {
            io.submit(task)
        }
    };
    let Some(failure) = failure else {
        return submit(Box::new(step));
    };
    if failure.failed.load(Ordering::Acquire) {
        return Err(());
    }
    let mut ticket = LaneTicket(Some(failure.clone()));
    submit(Box::new(move || {
        step();
        ticket.0.take();
    }))
}

/// SQL writer's side of one producer. A one-shot executor opens this
/// directly. Reopenable executors borrow their worker's lane via begin.
/// Dropping the round stops the outlet, cancels reads and joins the producer.
pub(in crate::driver::physical_builder) struct StatementRound {
    // Dropped first: a spawned producer holds its own handle until it
    // retires, so the join below waits only for a spawned producer. A run
    // dropped before `spawn` (a failure between open and spawn) has none
    // and the join returns at once.
    group: Arc<ProducerGroup>,
    // Joins the producer.
    run: Run,
    // Whose TRACE span the steps follow (`begin_next`).
    follows: Follows,
    // Dropped last: hands over what the producer recorded.
    step_scope: FlushOnDrop,
}

/// The Nexts of the writer whose ctx Go gives the reads a run makes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Follows {
    /// The run reads while a Next waits: that Next's.
    EachNext,
    /// The run reads ahead: Go starts its workers in the first Next, and
    /// they keep its ctx.
    FirstNext,
    /// The first Next has begun.
    Started,
}

struct FlushOnDrop(StepScope);

impl Drop for FlushOnDrop {
    fn drop(&mut self) {
        self.0.flush();
    }
}

#[cfg(test)]
thread_local! {
    // The runs a statement on this thread opens run their steps off the
    // waiting writer, as with a busy writer.
    static STEPS_OFF_WRITER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    // ... and their waiting writer takes none of their steps.
    static WRITER_TAKES_NO_STEPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    // The runs a statement on this thread opens leave every queued step to
    // their waiting writer: no lane or pool pull is submitted.
    static STEPS_ON_WRITER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Host-parity tests: the statements this thread runs next leave every
/// step to the run's lanes (`on`): their waiting writer neither runs steps
/// inline nor helps.
#[cfg(test)]
pub(crate) fn writer_takes_no_steps(on: bool) {
    WRITER_TAKES_NO_STEPS.set(on);
}

/// Host-parity tests: the statements this thread runs next leave every
/// queued step to their waiting writer (`on`); no lane or pool pull runs
/// one. Producer polls still go to the pool when the writer is busy, and
/// the steps they queue wait for the writer.
#[cfg(test)]
pub(crate) fn run_steps_on_writer(on: bool) {
    STEPS_ON_WRITER.set(on);
}

/// Host-parity tests: the statements this thread runs next run their steps
/// off the waiting writer (`on`) or inline as usual.
#[cfg(test)]
pub(crate) fn run_steps_off_writer(on: bool) {
    STEPS_OFF_WRITER.set(on);
}

impl StatementRound {
    pub(in crate::driver::physical_builder) fn open(
        statement: &crate::StatementMemory,
        options: RunOptions,
    ) -> Self {
        statement.renew_coprocessor_worker_scope();
        Self::within(statement, options)
    }

    /// In `statement`'s coprocessor scope as it is.
    fn within(statement: &crate::StatementMemory, options: RunOptions) -> Self {
        let mut outlet = Outlet::new();
        if options.on_demand {
            outlet = outlet.on_demand();
        }
        if options.fill > 0 {
            outlet = outlet.filled(options.fill);
        }
        let outlet = Arc::new(outlet);
        #[cfg(test)]
        if STEPS_OFF_WRITER.get() {
            outlet.jobs.no_inline.store(true, Ordering::SeqCst);
        }
        #[cfg(test)]
        if STEPS_ON_WRITER.get() {
            outlet.jobs.writer_only.store(true, Ordering::SeqCst);
        }
        #[cfg(test)]
        if WRITER_TAKES_NO_STEPS.get() {
            outlet.jobs.no_inline.store(true, Ordering::SeqCst);
            if let Some(help) = lock(&outlet.state).help.as_mut() {
                help.assist = false;
            }
        }
        let scope = Arc::new(ReaderScope::new(statement.clone(), outlet.clone()));
        let kill_subscription = scope.subscribe();
        let (complete, done) = mpsc::channel();
        let group = Arc::new(ProducerGroup {
            outlet,
            statement: statement.clone(),
            join: Mutex::new(GroupJoin { remaining: 1 }),
            complete,
        });
        Self {
            run: Run {
                scope,
                kill_subscription: Some(kill_subscription),
                done,
                output_check: OutputCheck::default(),
            },
            group,
            follows: if options.on_demand {
                Follows::EachNext
            } else {
                Follows::FirstNext
            },
            step_scope: FlushOnDrop(StepScope::capture(options.step_events)),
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
            own_lanes: Mutex::default(),
        }
    }

    /// Starts the run's one producer. Its error, if any, is the writer's:
    /// the statement's own error if it was stopped meanwhile. A KILL stops
    /// the statement before its subscription interrupts the outlet, and a
    /// step stopped in between fails as `TiDB statement stopped`.
    pub(in crate::driver::physical_builder) fn spawn(
        &self,
        producer: impl Future<Output = Result<(), ExecError>> + Send + 'static,
    ) {
        let statement = self.run.scope.statement.clone();
        let producer = self.step_scope.0.clone().wrap(async move {
            producer
                .await
                .map_err(|error| check(&statement).err().unwrap_or(error))
        });
        self.group.spawn(producer);
    }

    /// The writer's Next begins to wait for the run on this thread.
    fn begin_next(&mut self) {
        if self.follows == Follows::Started {
            return;
        }
        if self.follows == Follows::EachNext && !self.run.scope.outlet.is_on_demand() {
            // An earlier Next's run goes on ahead of the writer since.
            self.follows = Follows::Started;
            return;
        }
        self.step_scope.0.follow();
        if self.follows == Follows::FirstNext {
            self.follows = Follows::Started;
        }
    }

    /// The next delivered rows of a filled outlet, at most `required_rows`
    /// (at least one), across its pages.
    pub(in crate::driver::physical_builder) fn take_rows(
        &mut self,
        required_rows: usize,
    ) -> Result<Vec<(Page, std::ops::Range<usize>)>, ExecError> {
        self.begin_next();
        let taken = self.run.scope.outlet.take_rows(required_rows);
        self.step_scope.0.flush();
        Ok(taken?.unwrap_or_default())
    }

    /// The next delivered rows, at most `required_rows` (at least one).
    pub(in crate::driver::physical_builder) fn take(
        &mut self,
        required_rows: usize,
    ) -> Result<Option<(Page, std::ops::Range<usize>)>, ExecError> {
        self.begin_next();
        let taken = self.run.scope.outlet.take(required_rows);
        self.step_scope.0.flush();
        let taken = taken?;
        Ok(taken)
    }

    /// Writes the next delivered rows into `req`, counted in the route's
    /// `boundary`.
    pub(in crate::driver::physical_builder) fn write_next(
        &mut self,
        output: PageOutput<'_>,
        types: &[FieldType],
        req: &mut Chunk,
        boundary: &Boundary,
    ) -> Result<(), ExecError> {
        self.begin_next();
        let statement = self.run.scope.statement.clone();
        let written = self
            .run
            .write_next(&statement, output, types, req, boundary);
        self.step_scope.0.flush();
        written
    }

    /// The writer stopped: no further steps start, and native transport
    /// is cancelled before the producer is joined.
    pub(in crate::driver::physical_builder) fn stop(&self, error: Option<ExecError>) {
        self.run.stop(error);
    }

    #[cfg(test)]
    pub(super) fn outlet(&self) -> &Arc<Outlet> {
        &self.run.scope.outlet
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Int64Array;
    use arrow_schema::{DataType, Field};
    use broken_pipeline::PipelineChannel;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    const TIMEOUT: Duration = Duration::from_secs(20);

    #[test]
    fn nested_step_discards_only_its_own_events() {
        let (_, events) = crate::host_parity::record_events(|| {
            let outer = StepScope::capture(true);
            outer.enter(|| {
                crate::host_parity::trace(format_args!("outer-before"));
                let hidden = StepScope::capture(false);
                hidden.enter(|| crate::host_parity::trace(format_args!("hidden")));
                hidden.flush();

                let visible = StepScope::capture(true);
                visible.enter(|| crate::host_parity::trace(format_args!("visible")));
                visible.flush();
                crate::host_parity::trace(format_args!("outer-after"));
            });
            outer.flush();
        });
        assert_eq!(events, ["outer-before", "visible", "outer-after"]);
    }

    /// A step's regions are children of the span of the Next it reads for,
    /// whichever thread runs it. A run that reads ahead keeps the first one.
    #[test]
    fn steps_trace_under_the_next_they_read_for() {
        let spans = Arc::new(Mutex::new(Vec::new()));
        let sink = spans.clone();
        let tracer = Arc::new(tidb_tracing::Tracer::new(Arc::new(
            move |raw: tidb_tracing::RawSpan| sink.lock().unwrap().push(raw),
        )));
        let statement = crate::StatementMemory::default();
        for (on_demand, parents) in [(true, ["first", "second"]), (false, ["first", "first"])] {
            let root = tracer.start_span("trace");
            let _entered = tidb_tracing::with_thread_span(Some(root.clone()));
            let mut run = StatementRound::open(
                &statement,
                RunOptions {
                    on_demand,
                    step_events: false,
                    fill: 0,
                },
            );
            let mut nexts = Vec::new();
            for name in ["first", "second"] {
                let next = tidb_tracing::start_thread_region_ex(name);
                run.begin_next();
                nexts.push((name, next.span().unwrap().context().span_id));
                let step = run.step_scope.0.clone();
                std::thread::spawn(move || {
                    step.enter(|| tidb_tracing::start_thread_region("read").end());
                    // The worker's own span is untouched.
                    assert!(tidb_tracing::current_span().is_none());
                })
                .join()
                .unwrap();
            }
            let recorded = std::mem::take(&mut *spans.lock().unwrap());
            let read = |raw: &tidb_tracing::RawSpan| {
                let parent = nexts.iter().find(|(_, id)| *id == raw.parent_span_id);
                parent.expect("a read of a Next").0
            };
            let reads = recorded.iter().filter(|raw| raw.operation == "read");
            assert_eq!(reads.map(read).collect::<Vec<_>>(), parents);
        }
        // An untraced statement's steps run under no span.
        let scope = StepScope::capture(false);
        assert!(scope.span.is_none());
        scope.enter(|| assert!(tidb_tracing::current_span().is_none()));
    }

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

    impl SinkOperator<TiForthTypes> for CountSink {
        fn name(&self) -> &str {
            "count"
        }

        fn sink(
            &self,
            _: &TaskContext<TiForthTypes>,
            _: TaskId,
            input: Option<Batch>,
        ) -> Result<OpOutput<Batch>, ArrowError> {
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
                self.0.fetch_add(page.len(), Ordering::SeqCst);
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
        let mut run = StatementRound::open(&statement, options);
        let host = run.host("tidb-tiforth-read-service-test", 2);
        let reader: Arc<Mutex<dyn NativeRead>> = Arc::new(Mutex::new(FakeRead {
            pages,
            served: 0,
            probe: probe.clone(),
        }));
        let input = host.input::<TiForthTypes>("fake native child", reader);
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
        let sink: Arc<dyn SinkOperator<TiForthTypes>> = if counted {
            count.clone()
        } else {
            host.statement_outlet::<TiForthTypes>(dop)
        };
        run.spawn(async move {
            let pipeline = Pipeline::new(
                "read-service-test",
                vec![PipelineChannel::new(input, vec![])],
                sink,
            );
            let result = host.run(&pipeline, dop, &context::<TiForthTypes>()).await;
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
                    step_events: true,
                    fill: 0,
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

    /// A run on demand reads its first rows before it has a pipeline, and is
    /// told whether they are all. The pipeline gets them first. Then the run
    /// goes on without its writer only if it asked to.
    #[test]
    fn a_run_reads_its_first_rows_and_can_then_go_on_ahead() {
        for (pages, first, ahead) in [(1, 2, false), (2, 2, false), (6, 2, false), (6, 2, true)] {
            let probe = Arc::new(ReadProbe::default());
            let statement = crate::StatementMemory::default();
            let options = RunOptions {
                on_demand: true,
                step_events: false,
                fill: 0,
            };
            let mut run = StatementRound::open(&statement, options);
            let host = run.host("tidb-tiforth-read-service-test", 2);
            let reader = Arc::new(Mutex::new(FakeRead {
                pages,
                served: 0,
                probe: probe.clone(),
            }));
            let sink = host.statement_outlet::<TiForthTypes>(1);
            let (told, was_told) = mpsc::channel();
            run.spawn(async move {
                let result = async {
                    let (reader, ended) = host.read_first(reader, first, usize::MAX).await?;
                    told.send(ended).unwrap();
                    if ahead {
                        host.run_ahead();
                    }
                    let input = host.input::<TiForthTypes>("fake native child", reader);
                    let channels = vec![PipelineChannel::new(input, vec![])];
                    let pipeline = Pipeline::new("read-first-test", channels, sink);
                    let context = context::<TiForthTypes>();
                    host.run(&pipeline, 1, &context).await.map(drop)
                }
                .await;
                host.join().await;
                result.map_err(|error: ArrowError| ExecError::internal(error.to_string()))
            });
            let mut rows = Vec::new();
            loop {
                probe.writer_waiting.store(true, Ordering::SeqCst);
                let taken = run.take(1024).unwrap();
                probe.writer_waiting.store(false, Ordering::SeqCst);
                let Some((page, range)) = taken else { break };
                let values = page
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                rows.extend(range.map(|row| values.value(row)));
                let deadline = Instant::now() + TIMEOUT;
                while ahead && rows.len() == 1 && probe.undemanded.load(Ordering::SeqCst) == 0 {
                    assert!(Instant::now() < deadline, "the run waits for its writer");
                    std::thread::yield_now();
                }
            }
            drop(run);
            let last = i64::try_from(pages).unwrap();
            assert_eq!(rows, (1..=last).collect::<Vec<_>>());
            // Two pages of a row each: their end was not seen yet.
            assert_eq!(was_told.recv().unwrap(), pages < first);
            assert_eq!(probe.after_end.load(Ordering::SeqCst), 0);
            if !ahead {
                assert_eq!(probe.undemanded.load(Ordering::SeqCst), 0);
            }
        }
    }

    /// The tasks of a pipeline that are parked start when they are resumed,
    /// and the pipeline ends with the last of them.
    #[test]
    fn parked_tasks_start_when_they_are_resumed() {
        struct Resumes {
            parked: Vec<SharedResumer>,
            started: Arc<Mutex<Vec<TaskId>>>,
        }
        impl SourceOperator<TiForthTypes> for Resumes {
            fn name(&self) -> &str {
                "resumes the next task"
            }

            fn source(
                &self,
                _: &TaskContext<TiForthTypes>,
                task: TaskId,
            ) -> Result<OpOutput<Batch>, ArrowError> {
                lock(&self.started).push(task);
                // Time in which another one could start.
                std::thread::sleep(Duration::from_millis(5));
                if let Some(next) = self.parked.get(task) {
                    next.resume();
                }
                Ok(OpOutput::Finished(None))
            }
        }
        let started = Arc::<Mutex<Vec<TaskId>>>::default();
        let parked: Vec<SharedResumer> = (0..3)
            .map(|_| Arc::new(CallbackResumer::default()) as SharedResumer)
            .collect();
        let source = Arc::new(Resumes {
            parked: parked.clone(),
            started: started.clone(),
        });
        let statement = crate::StatementMemory::default();
        let options = RunOptions {
            on_demand: false,
            step_events: false,
            fill: 0,
        };
        let mut run = StatementRound::open(&statement, options);
        let host = run.host("tidb-tiforth-read-service-test", 1);
        let sink = host.statement_outlet::<TiForthTypes>(4);
        run.spawn(async move {
            let channels = vec![PipelineChannel::new(source, vec![])];
            let pipeline = Pipeline::new("parked-test", channels, sink);
            let context = context::<TiForthTypes>();
            let result = host.run_parked(&pipeline, 4, &context, &parked).await;
            host.join().await;
            result
                .map(drop)
                .map_err(|error| ExecError::internal(error.to_string()))
        });
        assert!(run.take(1024).unwrap().is_none());
        drop(run);
        assert_eq!(*lock(&started), [0, 1, 2, 3]);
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
                    step_events: true,
                    fill: 0,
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
                step_events: true,
                fill: 0,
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
            step_events: true,
            fill: 0,
        }
    }

    fn read_ahead() -> RunOptions {
        RunOptions {
            on_demand: false,
            step_events: true,
            fill: 0,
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
            let mut run = StatementRound::open(&statement, on_demand());
            let outlet = run.run.scope.outlet.clone();
            let host = run.host("tidb-tiforth-inline-wake-test", 2);
            run.spawn(async move {
                DispatchHost::<TiForthTypes>::enter_tasks(&*host.dispatch, 1);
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
                    let step = DispatchHost::<TiForthTypes>::dispatch(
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

    // A read step that fails the producer on the run's only I/O lane hands
    // the queued peer read to the lanes. That pull must not wait for the
    // lane this step holds: the lane runs it after the step. The peer read
    // was queued for an idle waiting thread that has since gone to poll the
    // producer (`idle` 0): here it is queued without a pull directly.
    #[test]
    fn a_pull_asked_for_on_the_io_lane_runs_after_its_step() {
        let statement = crate::StatementMemory::default();
        let run = StatementRound::open(&statement, read_ahead());
        let outlet = run.run.scope.outlet.clone();
        outlet.jobs.no_inline.store(true, Ordering::SeqCst);
        let host = run.host("tidb-tiforth-lane-repost-test", 1);
        let (returned, step_returned) = mpsc::channel();
        let peer_ran = Arc::new(AtomicBool::new(false));
        let (failing, ran) = (outlet.clone(), peer_ran.clone());
        run.spawn(async move {
            DispatchHost::<TiForthTypes>::enter_tasks(&*host.dispatch, 2);
            let status = DispatchHost::<TiForthTypes>::dispatch(
                &*host.dispatch,
                TaskHintType::Io,
                move || {
                    let ran = ran.clone();
                    let peer: Step = Box::new(move || ran.store(true, Ordering::SeqCst));
                    lock(&failing.state)
                        .help
                        .as_mut()
                        .unwrap()
                        .io
                        .push_back(peer);
                    failing.fail_producer(
                        &crate::StatementMemory::default(),
                        ExecError::internal("injected native read failure"),
                    );
                    let _ = returned.send(std::thread::current().name().map(str::to_owned));
                    TaskStatus::Finished
                },
            )
            .await;
            status.map_err(|error| ExecError::internal(error.to_string()))?;
            Ok(())
        });
        let Ok(lane) = step_returned.recv_timeout(TIMEOUT) else {
            // The run cannot be joined: leave it rather than hang the test.
            std::mem::forget(run);
            panic!("the failing step waited for its own lane");
        };
        assert_eq!(lane.as_deref(), Some("tidb-tiforth-lane-repost-test"));
        let deadline = Instant::now() + TIMEOUT;
        while !peer_ran.load(Ordering::SeqCst) {
            if Instant::now() > deadline {
                std::mem::forget(run);
                panic!("the lane did not run the peer read");
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let (sender, done) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            let mut run = run;
            let taken = run.take(1024).map(|page| page.is_some());
            drop(run);
            let _ = sender.send(taken);
        });
        let taken = done.recv_timeout(TIMEOUT).expect("the run did not end");
        writer.join().unwrap();
        assert!(taken.is_err(), "the run delivered a page");
    }

    // B1c: a pool thread whose pulled step's result wakes the producer
    // polls the producer itself once the step returns, instead of waking
    // another pool thread for that poll. No thread waits on the run, so
    // its polls and its step go to the pool: the first poll and the step's
    // pull are pool jobs, the poll the step's result wakes is not (it is
    // carried, on the step's thread). Without carrying it is a third pool
    // job. The step waits a little so that the first poll has returned
    // when its result wakes the producer.
    #[test]
    fn a_pool_thread_polls_the_producer_its_step_woke() {
        for carry in [true, false] {
            let statement = crate::StatementMemory::default();
            let run = StatementRound::open(&statement, read_ahead());
            let outlet = run.run.scope.outlet.clone();
            outlet.jobs.no_inline.store(true, Ordering::SeqCst);
            outlet.jobs.no_carry.store(!carry, Ordering::SeqCst);
            let host = run.host("tidb-tiforth-carry-test", 1);
            let (sender, polled) = mpsc::channel();
            run.spawn(async move {
                DispatchHost::<TiForthTypes>::enter_tasks(&*host.dispatch, 1);
                let (ran, step_thread) = mpsc::channel();
                let status = DispatchHost::<TiForthTypes>::dispatch(
                    &*host.dispatch,
                    TaskHintType::Cpu,
                    move || {
                        std::thread::sleep(Duration::from_millis(20));
                        let _ = ran.send(std::thread::current().id());
                        TaskStatus::Finished
                    },
                )
                .await;
                let step_thread = step_thread.recv().expect("the step ran");
                let _ = sender.send((
                    step_thread,
                    std::thread::current().id(),
                    std::thread::current().name().map(str::to_owned),
                ));
                status
                    .map(drop)
                    .map_err(|error| ExecError::internal(error.to_string()))
            });
            let (step_thread, poll_thread, name) = polled
                .recv_timeout(TIMEOUT)
                .expect("the producer was not polled after its step");
            assert_eq!(name.as_deref(), Some("tidb-exec-pool"));
            if carry {
                assert_eq!(poll_thread, step_thread, "the step's thread did not poll");
            }
            let (sender, done) = mpsc::channel();
            let writer = std::thread::spawn(move || {
                let mut run = run;
                let taken = run.take(1024).map(|page| page.is_some());
                drop(run);
                let _ = sender.send(taken);
            });
            let taken = done.recv_timeout(TIMEOUT).expect("the run did not end");
            writer.join().unwrap();
            assert!(matches!(taken, Ok(false)), "the run ended with {taken:?}");
            let jobs = outlet.jobs.pool_jobs.load(Ordering::SeqCst);
            let carried = outlet.jobs.carried_polls.load(Ordering::SeqCst);
            if carry {
                assert_eq!((jobs, carried), (2, 1), "pool jobs, carried polls");
            } else {
                assert_eq!((jobs, carried), (3, 0), "pool jobs, carried polls");
            }
        }
    }

    // B1c: a producer wake while a pulled step still runs is not kept for
    // that step's thread: the step may run long. Here the step wakes the
    // producer and waits for the poll that wake asks for; kept for after
    // the step, it would come only once the step gave up. No writer waits
    // until the producer is done, so the step runs on a pool thread (a
    // waiting writer would run it and keep that wake itself).
    #[test]
    fn a_wake_during_a_pulled_step_goes_to_the_pool() {
        let statement = crate::StatementMemory::default();
        let run = StatementRound::open(&statement, read_ahead());
        let outlet = run.run.scope.outlet.clone();
        outlet.jobs.no_inline.store(true, Ordering::SeqCst);
        let host = run.host("tidb-tiforth-carry-test", 1);
        let polled_mid = Arc::new(AtomicBool::new(false));
        let waited_out = Arc::new(AtomicBool::new(false));
        let (seen, waited) = (polled_mid.clone(), waited_out.clone());
        let (produced, producer_done) = mpsc::channel();
        run.spawn(async move {
            DispatchHost::<TiForthTypes>::enter_tasks(&*host.dispatch, 1);
            let (mid, woken) = oneshot::channel::<()>();
            let mut mid = Some(mid);
            let step =
                DispatchHost::<TiForthTypes>::dispatch(&*host.dispatch, TaskHintType::Cpu, {
                    let seen = seen.clone();
                    move || {
                        // The poll that dispatched this step has returned.
                        std::thread::sleep(Duration::from_millis(20));
                        let _ = mid.take().expect("one step").send(());
                        let deadline = Instant::now() + Duration::from_secs(5);
                        while !seen.load(Ordering::SeqCst) {
                            if Instant::now() > deadline {
                                waited.store(true, Ordering::SeqCst);
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        TaskStatus::Finished
                    }
                });
            let mid_poll = async {
                let _ = woken.await;
                seen.store(true, Ordering::SeqCst);
            };
            let ((), status) = futures::join!(mid_poll, step);
            let _ = produced.send(());
            status
                .map(drop)
                .map_err(|error| ExecError::internal(error.to_string()))
        });
        producer_done
            .recv_timeout(TIMEOUT)
            .expect("the producer did not finish");
        let (sender, done) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            let mut run = run;
            let taken = run.take(1024).map(|page| page.is_some());
            drop(run);
            let _ = sender.send(taken);
        });
        let taken = done.recv_timeout(TIMEOUT).expect("the run did not end");
        writer.join().unwrap();
        assert!(matches!(taken, Ok(false)), "the run ended with {taken:?}");
        assert!(polled_mid.load(Ordering::SeqCst));
        assert!(
            !waited_out.load(Ordering::SeqCst),
            "the producer was not polled while its step waited for it"
        );
    }

    /// A producer that wakes itself on every poll: `poll(n)` decides poll n.
    fn self_waking(
        mut poll: impl FnMut(usize) -> Option<Result<(), ExecError>> + Send + 'static,
    ) -> impl Future<Output = Result<(), ExecError>> + Send + 'static {
        let mut polls = 0;
        futures::future::poll_fn(move |cx| {
            polls += 1;
            if let Some(end) = poll(polls) {
                return std::task::Poll::Ready(end);
            }
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        })
    }

    /// Takes from `run` until its end, on a thread of its own.
    fn take_to_end(run: StatementRound) -> Result<bool, ExecError> {
        let (sender, done) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            let mut run = run;
            let taken = run.take(1024).map(|page| page.is_some());
            drop(run);
            let _ = sender.send(taken);
        });
        let taken = done.recv_timeout(TIMEOUT).expect("the run did not end");
        writer.join().unwrap();
        taken
    }

    // B1c: a pool thread polls a producer its own job woke at most
    // CARRIED_POLLS times in a row; the next poll goes back to the pool
    // queue, behind other jobs. A producer woken by each of its 40 pending
    // polls: the first poll is a pool job, then each pool job polls 16
    // more times, so 41 polls take 3 pool jobs and 38 carried polls. No
    // writer waits until the producer is done.
    #[test]
    fn a_pool_thread_polls_a_producer_at_most_16_times_in_a_row() {
        assert_eq!(super::CARRIED_POLLS, 16);
        let statement = crate::StatementMemory::default();
        let run = StatementRound::open(&statement, read_ahead());
        let outlet = run.run.scope.outlet.clone();
        let (finished, done) = mpsc::channel();
        run.spawn(self_waking(move |n| {
            (n == 41).then(|| {
                let _ = finished.send(());
                Ok(())
            })
        }));
        done.recv_timeout(TIMEOUT)
            .expect("the producer did not finish");
        assert!(matches!(take_to_end(run), Ok(false)));
        let jobs = outlet.jobs.pool_jobs.load(Ordering::SeqCst);
        let carried = outlet.jobs.carried_polls.load(Ordering::SeqCst);
        assert_eq!((jobs, carried), (3, 38), "pool jobs, carried polls");
    }

    // B1c: a KILL that lands while a pool thread polls a producer again and
    // again (carried polls) is seen at the producer's next poll, as at any
    // poll: the producer checks the statement on every poll, as the run's
    // stage loop does, and the statement ends with the kill. Here the fifth
    // poll (a carried one) stores the kill and the sixth (carried) ends the
    // producer.
    #[test]
    fn a_kill_during_carried_polls_ends_the_statement() {
        let statement = crate::StatementMemory::default();
        let run = StatementRound::open(&statement, read_ahead());
        let outlet = run.run.scope.outlet.clone();
        let (ended, done) = mpsc::channel();
        let killed = statement.clone();
        run.spawn(self_waking(move |n| {
            if let Err(error) = check(&killed) {
                let _ = ended.send(n);
                return Some(Err(error));
            }
            if n == 5 {
                killed
                    .sql_killer()
                    .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
            }
            (n > 1000).then(|| Ok(()))
        }));
        let ended_at = done
            .recv_timeout(TIMEOUT)
            .expect("the producer did not end");
        assert_eq!(ended_at, 6, "the kill was not seen at the next poll");
        assert_eq!(outlet.jobs.carried_polls.load(Ordering::SeqCst), 5);
        assert!(
            take_to_end(run).is_err(),
            "the statement did not end with the kill"
        );
        assert!(statement.check().is_err());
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

    impl SourceOperator<TiForthTypes> for BackendSource {
        fn name(&self) -> &str {
            "backend source"
        }

        fn source(
            &self,
            _: &TaskContext<TiForthTypes>,
            _: TaskId,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            self.started.store(true, Ordering::SeqCst);
            let served = self.served.fetch_add(1, Ordering::SeqCst);
            if served < self.pages {
                Ok(OpOutput::SourcePipeHasMore(Batch::all(page(served + 1))))
            } else {
                Ok(OpOutput::Finished(None))
            }
        }

        fn backend(&self) -> Option<broken_pipeline::TaskGroup<TiForthTypes>> {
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
            let mut run = StatementRound::open(&statement, on_demand());
            let outlet = run.run.scope.outlet.clone();
            let host = run.host("tidb-tiforth-backend-test", 2);
            let starved = Arc::new(AtomicUsize::new(0));
            let source = Arc::new(BackendSource {
                pages: PAGES,
                served: AtomicUsize::new(0),
                started: Arc::default(),
                starved: starved.clone(),
            });
            let sink = host.statement_outlet::<TiForthTypes>(1);
            run.spawn(async move {
                let pipeline = Pipeline::new(
                    "backend-test",
                    vec![PipelineChannel::new(source, vec![])],
                    sink,
                );
                let result = host.run(&pipeline, 1, &context::<TiForthTypes>()).await;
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
        // As `Kill`, held after the kill's signal is stored and before the
        // run's own subscription interrupts the outlet.
        HeldKill,
        // The statement's quota refuses a BP sink step an allocation.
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

    /// Counts pages and injects every fault but the child's at the third.
    struct FaultSink {
        fault: Fault,
        statement: crate::StatementMemory,
        pages: AtomicUsize,
        hold: Arc<KillHold>,
    }

    /// A kill subscription registered before the run's own, so it runs
    /// first: it holds the kill until released.
    #[derive(Default)]
    struct KillHold {
        entered: AtomicBool,
        released: Mutex<bool>,
        wake: std::sync::Condvar,
    }

    impl KillHold {
        fn subscribe(
            self: &Arc<Self>,
            statement: &crate::StatementMemory,
        ) -> tidb_sqlkiller::KillSubscription {
            let hold = self.clone();
            statement.sql_killer().subscribe_kill(move |_| {
                hold.entered.store(true, Ordering::SeqCst);
                let deadline = Instant::now() + TIMEOUT;
                let mut released = lock(&hold.released);
                while !*released && Instant::now() < deadline {
                    released = hold
                        .wake
                        .wait_timeout(released, Duration::from_millis(10))
                        .unwrap()
                        .0;
                }
            })
        }

        fn release(&self) {
            *lock(&self.released) = true;
            self.wake.notify_all();
        }
    }

    impl SinkOperator<TiForthTypes> for FaultSink {
        fn name(&self) -> &str {
            "fault"
        }

        fn sink(
            &self,
            _: &TaskContext<TiForthTypes>,
            _: TaskId,
            input: Option<Batch>,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            if input.is_some() && self.pages.fetch_add(1, Ordering::SeqCst) + 1 == 3 {
                match self.fault {
                    Fault::Step => {
                        return Err(ArrowError::ComputeError("injected sink failure".into()));
                    }
                    Fault::Kill => self
                        .statement
                        .sql_killer()
                        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted),
                    Fault::HeldKill => {
                        // The step goes on once the signal is stored.
                        let statement = self.statement.clone();
                        std::thread::spawn(move || {
                            statement
                                .sql_killer()
                                .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted)
                        });
                        let deadline = Instant::now() + TIMEOUT;
                        while !self.hold.entered.load(Ordering::SeqCst) {
                            assert!(Instant::now() < deadline, "the kill was not held");
                            std::thread::yield_now();
                        }
                    }
                    Fault::Memory => {
                        let refused = tidb_tiforth_statement::retain_bytes(
                            &self.statement,
                            4096,
                            SiteId::host(input_sites::VALUES),
                        );
                        let error = refused.err().expect("a quota of one byte");
                        return Err(ArrowError::ComputeError(error.to_string()));
                    }
                    Fault::Read | Fault::Panic => {}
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
            step_events: true,
            fill: 0,
        };
        let hold = Arc::new(KillHold::default());
        let _held = matches!(fault, Fault::HeldKill).then(|| hold.subscribe(&statement));
        let mut run = StatementRound::open(&statement, options);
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
        let input = host.input::<TiForthTypes>("fake native child", reader);
        let sink = Arc::new(FaultSink {
            fault,
            statement: statement.clone(),
            pages: AtomicUsize::new(0),
            hold: hold.clone(),
        });
        run.spawn(async move {
            let pipeline = Pipeline::new(
                "inline-fault-test",
                vec![PipelineChannel::new(input, vec![])],
                sink,
            );
            let result = host.run(&pipeline, 1, &context::<TiForthTypes>()).await;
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
        hold.release();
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

    /// Two tasks into a sink that breaks BP's protocol: task 1 parks on a
    /// resumer nobody resumes; once it has, task 0 returns `PipeEven`, which
    /// a sink may not return.
    struct ViolatingSink {
        parked: AtomicBool,
        resumer: Mutex<Option<SharedResumer>>,
        calls: [AtomicUsize; 2],
    }

    impl SinkOperator<TiForthTypes> for ViolatingSink {
        fn name(&self) -> &str {
            "protocol violation"
        }

        fn sink(
            &self,
            ctx: &TaskContext<TiForthTypes>,
            task: TaskId,
            input: Option<Batch>,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            self.calls[task].fetch_add(1, Ordering::SeqCst);
            if task == 1 {
                let resumer = ctx.make_resumer()?;
                *lock(&self.resumer) = Some(resumer.clone());
                self.parked.store(true, Ordering::SeqCst);
                return Ok(OpOutput::Blocked(resumer));
            }
            let deadline = Instant::now() + TIMEOUT;
            while !self.parked.load(Ordering::SeqCst) {
                assert!(Instant::now() < deadline, "task 1 never parked");
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(OpOutput::PipeEven(input.expect("a page")))
        }
    }

    // bp 0.2.0 reports an operator output the protocol forbids through
    // `PipelineTypes::protocol_error` (the old pin panicked in its
    // executor). The statement fails with that error; the other task, parked
    // on a resumer nobody resumes, is not called again and the run still
    // joins every admitted step; no panic reaches the run.
    #[test]
    fn a_sink_protocol_violation_fails_the_statement_and_ends_the_other_task() {
        for _ in 0..5 {
            let statement = crate::StatementMemory::default();
            let mut run = StatementRound::open(&statement, read_ahead());
            let outlet = run.run.scope.outlet.clone();
            outlet.jobs.no_inline.store(true, Ordering::SeqCst);
            let host = run.host("tidb-tiforth-protocol-violation-test", 2);
            let reader: Arc<Mutex<dyn NativeRead>> = Arc::new(Mutex::new(FailingRead {
                served: 0,
                fail_at: 0,
                panics: false,
                failed_on: Arc::default(),
                after_failure: Arc::default(),
            }));
            let input = host.input::<TiForthTypes>("fake native child", reader);
            let sink = Arc::new(ViolatingSink {
                parked: AtomicBool::new(false),
                resumer: Mutex::default(),
                calls: Default::default(),
            });
            let seen = sink.clone();
            let joined = Arc::new(AtomicBool::new(false));
            let joined_ = joined.clone();
            run.spawn(async move {
                let pipeline = Pipeline::new(
                    "protocol-violation-test",
                    vec![PipelineChannel::new(input, vec![])],
                    seen as Arc<dyn SinkOperator<TiForthTypes>>,
                );
                let result = host.run(&pipeline, 2, &context::<TiForthTypes>()).await;
                drop(pipeline);
                host.join().await;
                joined_.store(true, Ordering::SeqCst);
                result
                    .map(drop)
                    .map_err(|error| ExecError::internal(error.to_string()))
            });
            let (sender, done) = mpsc::channel();
            let writer = std::thread::spawn(move || {
                let error = loop {
                    match run.take(1024) {
                        Ok(Some(_)) => {}
                        Ok(None) => break None,
                        Err(error) => break Some(format!("{error:?}")),
                    }
                };
                drop(run);
                let _ = sender.send(error);
            });
            let error = done
                .recv_timeout(TIMEOUT)
                .expect("the violating run hung")
                .expect("the violating run failed");
            writer.join().expect("no panic reached the writer");
            assert!(
                error.contains("operator protocol violation: invalid sink output"),
                "{error}"
            );
            assert!(!error.contains("panicked"), "{error}");
            let deadline = Instant::now() + TIMEOUT;
            while !joined.load(Ordering::SeqCst) {
                assert!(Instant::now() < deadline, "the run never joined");
                std::thread::yield_now();
            }
            // Task 1 parked once, and was neither resumed nor called again.
            assert_eq!(sink.calls[1].load(Ordering::SeqCst), 1);
            assert!(!lock(&sink.resumer).as_ref().unwrap().is_resumed());
            assert_eq!(sink.calls[0].load(Ordering::SeqCst), 1);
        }
    }

    // A KILL stores its signal before its subscription interrupts the
    // outlet; a step stopped in between fails as `TiDB statement stopped`.
    // The writer receives the KILL itself, as when the outlet is
    // interrupted first, wherever the steps run.
    #[test]
    fn a_kill_before_its_outlet_interruption_reaches_the_writer() {
        for site in [Site::Inline, Site::Helper, Site::Lane] {
            let killed = writer_error(Fault::Kill, site).error;
            for _ in 0..5 {
                let held = writer_error(Fault::HeldKill, site);
                assert_eq!(held.error, killed, "{site:?}");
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

    /// Holds each of the first `hold` pages it gets inside its step until
    /// released, and counts them all.
    struct HoldSink {
        hold: usize,
        pages: Arc<AtomicUsize>,
        inside: Mutex<mpsc::Sender<()>>,
        release: Arc<(Mutex<bool>, std::sync::Condvar)>,
    }

    impl SinkOperator<TiForthTypes> for HoldSink {
        fn name(&self) -> &str {
            "hold"
        }

        fn sink(
            &self,
            _: &TaskContext<TiForthTypes>,
            _: TaskId,
            input: Option<Batch>,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            if input.is_some() && self.pages.fetch_add(1, Ordering::SeqCst) < self.hold {
                lock(&self.inside).send(()).unwrap();
                let (released, changed) = &*self.release;
                let (released, _) = changed
                    .wait_timeout_while(lock(released), TIMEOUT, |released| !*released)
                    .unwrap();
                assert!(*released, "the held step was never released");
            }
            Ok(OpOutput::PipeSinkNeedsMore)
        }
    }

    // Each of several tasks has its next page read while it works on one,
    // and no more than that, when the run reads its child to the end; a
    // single task, and a run whose rows go on to the writer, ask only once
    // their page is done. A KILL meanwhile frees the pages read ahead, and
    // no task takes another one.
    #[test]
    fn tasks_of_a_run_to_the_end_read_one_page_ahead() {
        const PAGES: usize = 9;
        for (tasks, to_end, kill) in [
            (3, true, false),
            (3, true, true),
            (3, false, false),
            (1, true, false),
        ] {
            let at = format!("{tasks} tasks, to_end {to_end}, kill {kill}");
            let statement = crate::StatementMemory::default();
            let baseline = statement.bytes_consumed();
            let mut run = StatementRound::open(&statement, read_ahead());
            let host = run.host("tidb-tiforth-read-to-end-test", 2);
            let reads = Arc::new(AtomicUsize::new(0));
            let reader: Arc<Mutex<dyn NativeRead>> = Arc::new(Mutex::new(FiniteCharged {
                memory: tidb_tiforth_statement::bind_page(&statement).unwrap(),
                reads: reads.clone(),
                pages: PAGES,
            }));
            let input = host.input::<TiForthTypes>("child read to the end", reader);
            if to_end {
                input.read_to_end();
            }
            let service = Arc::downgrade(&input.service);
            let (inside, entered) = mpsc::channel();
            let pages = Arc::new(AtomicUsize::new(0));
            let release = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
            let sink = Arc::new(HoldSink {
                hold: tasks,
                pages: pages.clone(),
                inside: Mutex::new(inside),
                release: release.clone(),
            });
            run.spawn(async move {
                let pipeline = Pipeline::new(
                    "read-to-end-test",
                    vec![PipelineChannel::new(input, vec![])],
                    sink,
                );
                let result = host.run(&pipeline, tasks, &context::<TiForthTypes>()).await;
                drop(pipeline);
                host.join().await;
                result
                    .map(drop)
                    .map_err(|error| ExecError::internal(error.to_string()))
            });
            for _ in 0..tasks {
                entered.recv_timeout(TIMEOUT).expect("a task got no page");
            }
            let ahead = if to_end && tasks > 1 { tasks } else { 0 };
            let ready = || {
                service.upgrade().map_or(0, |service| {
                    lock(&service.state)
                        .requests
                        .iter()
                        .filter(|request| matches!(request, Request::Ready(Ok(Some(_)))))
                        .count()
                })
            };
            let deadline = Instant::now() + TIMEOUT;
            while ready() != ahead && Instant::now() < deadline {
                std::thread::sleep(Duration::from_micros(200));
            }
            // Time for a read nobody should have asked for.
            std::thread::sleep(Duration::from_millis(5));
            assert_eq!(ready(), ahead, "{at}: pages read ahead");
            assert_eq!(reads.load(Ordering::SeqCst), tasks + ahead, "{at}: reads");
            if kill {
                statement
                    .sql_killer()
                    .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
            }
            *lock(&release.0) = true;
            release.1.notify_all();
            let end = run.take(1024);
            drop(run);
            if kill {
                assert!(end.is_err(), "{at}");
                assert_eq!(pages.load(Ordering::SeqCst), tasks, "{at}: pages taken");
                assert_eq!(reads.load(Ordering::SeqCst), tasks + ahead, "{at}: reads");
            } else {
                assert!(end.unwrap().is_none(), "{at}");
                assert_eq!(pages.load(Ordering::SeqCst), PAGES, "{at}: pages taken");
                assert_eq!(reads.load(Ordering::SeqCst), PAGES + 1, "{at}: reads");
            }
            assert_eq!(statement.bytes_consumed(), baseline, "{at}");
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
                let run = StatementRound::open(&statement, options());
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
        inner: StatementRound,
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

    fn outlet_address(run: &StatementRound) -> usize {
        Arc::as_ptr(&run.run.scope.outlet) as usize
    }

    /// Opens a run over `reader` delivering to its outlet, and spawns it.
    fn spawn_run(
        statement: &crate::StatementMemory,
        options: RunOptions,
        lane: &'static str,
        reader: Arc<Mutex<dyn NativeRead>>,
    ) -> StatementRound {
        let run = StatementRound::open(statement, options);
        let host = run.host(lane, 1);
        let input = host.input::<TiForthTypes>("fake native child", reader);
        let sink = host.statement_outlet::<TiForthTypes>(1);
        run.spawn(async move {
            let pipeline = Pipeline::new(
                "nested-run-test",
                vec![PipelineChannel::new(input, vec![])],
                sink,
            );
            let result = host.run(&pipeline, 1, &context::<TiForthTypes>()).await;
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

    /// Pages 1..=`pages`, then the end.
    struct PageRead {
        pages: usize,
        served: usize,
    }

    impl NativeRead for PageRead {
        fn read(&mut self) -> Result<Option<Page>, ExecError> {
            if self.served == self.pages {
                return Ok(None);
            }
            self.served += 1;
            Ok(Some(page(self.served)))
        }
    }

    fn value(page: &Page) -> i64 {
        page.column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0)
    }

    // A native page allocated by the statement's TiForth allocator, as a
    // converted native chunk is: charged to the statement, and refunded
    // through its TiForth account when the buffer drops.
    fn charged_page(memory: &tiforth_memory::HostMemory, value: i64) -> Page {
        const ROWS: usize = 256;
        let mut values = tiforth_memory::ScalarLayout::<i64>::try_new(ROWS, 0)
            .unwrap()
            .try_allocate(memory, tiforth_memory::SiteId::host(0x4949))
            .unwrap();
        for dest in values.as_mut_bytes().chunks_exact_mut(8) {
            dest.copy_from_slice(&value.to_ne_bytes());
        }
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "v",
            DataType::Int64,
            false,
        )]));
        let values = Int64Array::new(values.freeze(), None);
        Arc::new(RecordBatch::try_new(schema, vec![Arc::new(values)]).unwrap())
    }

    /// Charged pages without end; read `hold.0` waits inside the child until
    /// released.
    struct ChargedRead {
        memory: tiforth_memory::HostMemory,
        reads: Arc<AtomicUsize>,
        hold: Option<(usize, mpsc::Sender<()>, mpsc::Receiver<()>)>,
    }

    impl NativeRead for ChargedRead {
        fn read(&mut self) -> Result<Option<Page>, ExecError> {
            let read = self.reads.fetch_add(1, Ordering::SeqCst) + 1;
            // Converted before the hold: a KILL meanwhile finds the page
            // charged and not yet returned.
            let page = charged_page(&self.memory, i64::try_from(read).unwrap());
            if let Some((at, inside, release)) = &self.hold {
                if *at == read {
                    inside.send(()).unwrap();
                    release.recv_timeout(TIMEOUT).unwrap();
                }
            }
            Ok(Some(page))
        }
    }

    /// A read-ahead run's read service over `reader`, driven directly: the
    /// test calls `source` for each task, so a page read for a task waits in
    /// its `Ready` request until the task takes it.
    struct DirectInput {
        _held: Option<tidb_sqlkiller::KillSubscription>,
        statement: crate::StatementMemory,
        run: StatementRound,
        _host: RunHost,
        input: Arc<NativeInput<TiForthTypes>>,
        context: Arc<TaskContext<TiForthTypes>>,
        reads: Arc<AtomicUsize>,
    }

    fn direct_input(hold: Option<(usize, mpsc::Sender<()>, mpsc::Receiver<()>)>) -> DirectInput {
        direct_input_held(hold, None)
    }

    /// As `direct_input`; with `kill_hold`, a KILL subscription registered
    /// before the run's holds each KILL before the run sees it.
    fn direct_input_held(
        hold: Option<(usize, mpsc::Sender<()>, mpsc::Receiver<()>)>,
        kill_hold: Option<&Arc<KillHold>>,
    ) -> DirectInput {
        let statement = crate::StatementMemory::default();
        let held = kill_hold.map(|kill_hold| kill_hold.subscribe(&statement));
        let run = StatementRound::open(&statement, read_ahead());
        // A lane per task: a task's `source` never waits for a lane.
        let host = run.host("tidb-tiforth-kill-test", 4);
        let reads = Arc::new(AtomicUsize::new(0));
        let reader: Arc<Mutex<dyn NativeRead>> = Arc::new(Mutex::new(ChargedRead {
            memory: tidb_tiforth_statement::bind_page(&statement).unwrap(),
            reads: reads.clone(),
            hold,
        }));
        let input = host.input::<TiForthTypes>("charged native child", reader);
        DirectInput {
            _held: held,
            statement,
            run,
            _host: host,
            input,
            context: context::<TiForthTypes>(),
            reads,
        }
    }

    impl DirectInput {
        fn source(&self, task: TaskId) -> Result<OpOutput<Batch>, ArrowError> {
            self.input.source(&self.context, task)
        }

        fn kill(&self) {
            self.statement
                .sql_killer()
                .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
        }

        fn requests(&self, check: impl Fn(&[Request]) -> bool) -> bool {
            check(&lock(&self.input.service.state).requests)
        }

        fn wait_for(&self, what: &str, check: impl Fn(&[Request]) -> bool) {
            let deadline = Instant::now() + TIMEOUT;
            while !self.requests(&check) {
                if Instant::now() > deadline {
                    let state = lock(&self.input.service.state);
                    let requests = state
                        .requests
                        .iter()
                        .map(|request| match request {
                            Request::Idle => "idle",
                            Request::Waiting(_) => "waiting",
                            Request::Ready(Ok(Some(_))) => "page",
                            Request::Ready(Ok(None)) => "end",
                            Request::Ready(Err(())) => "failed",
                            Request::Failing(_) => "failing",
                        })
                        .collect::<Vec<_>>();
                    panic!("{what}: {requests:?}, queue {:?}", state.queue);
                }
                std::thread::sleep(Duration::from_micros(200));
            }
        }

        /// The statement's memory returns to `before` (a step may still be
        /// releasing a page off its locks).
        fn consumed_back_to(&self, before: i64, what: &str) {
            let deadline = Instant::now() + TIMEOUT;
            while self.statement.bytes_consumed() != before && Instant::now() < deadline {
                std::thread::sleep(Duration::from_micros(200));
            }
            assert_eq!(self.statement.bytes_consumed(), before, "{what}");
        }

        fn ready_pages(&self) -> usize {
            lock(&self.input.service.state)
                .requests
                .iter()
                .filter(|request| matches!(request, Request::Ready(Ok(Some(_)))))
                .count()
        }

        /// The kill's release has run (not the writer's join: the run is
        /// still open).
        fn released(&self) {
            let outlet = &self.run.run.scope.outlet;
            let (state, _) = outlet
                .changed
                .wait_timeout_while(lock(&outlet.state), TIMEOUT, |state| {
                    state.releasing_inputs > 0 || !state.pending_releases.is_empty()
                })
                .unwrap();
            assert_eq!(state.releasing_inputs, 0, "the release did not finish");
            assert!(
                state.pending_releases.is_empty(),
                "the release did not start"
            );
        }
    }

    fn is_failed(request: &Request) -> bool {
        matches!(request, Request::Ready(Err(())))
    }

    fn is_end(request: &Request) -> bool {
        matches!(request, Request::Ready(Ok(None)))
    }

    // #refine:#49 B2 PR1: three tasks wait for reads while the first is
    // inside the native child. A KILL stores its signal, and its run's
    // subscription (which closes the outlet) is held back. The read in the
    // child returns; no further native `next` starts, and no page waits.
    #[test]
    fn a_stopped_statement_makes_no_further_native_read() {
        let (inside, entered) = mpsc::channel();
        let (release, held) = mpsc::channel();
        let hold = Arc::new(KillHold::default());
        let run = direct_input_held(Some((1, inside, held)), Some(&hold));
        for task in 0..3 {
            assert!(matches!(run.source(task).unwrap(), OpOutput::Blocked(_)));
        }
        entered
            .recv_timeout(TIMEOUT)
            .expect("the first read did not start");
        let statement = run.statement.clone();
        let killer = std::thread::spawn(move || {
            statement
                .sql_killer()
                .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
        });
        let deadline = Instant::now() + TIMEOUT;
        while !hold.entered.load(Ordering::SeqCst) {
            assert!(Instant::now() < deadline, "the kill was not held");
            std::thread::yield_now();
        }
        release.send(()).unwrap();
        // The first stopped request fails; the service is then ended, and
        // the later ones take its end (the writer receives the KILL).
        run.wait_for("a task did not stop", |requests| {
            requests.len() == 3
                && requests
                    .iter()
                    .all(|request| is_failed(request) || is_end(request))
                && requests.iter().any(is_failed)
        });
        assert!(
            !lock(&run.run.run.scope.outlet.state).closed,
            "the outlet was closed: not the window before the subscription"
        );
        assert_eq!(
            run.reads.load(Ordering::SeqCst),
            1,
            "a native read after the KILL"
        );
        assert_eq!(run.ready_pages(), 0);
        for task in 0..3 {
            let taken = run.source(task);
            assert!(
                !matches!(
                    taken,
                    Ok(OpOutput::SourcePipeHasMore(_) | OpOutput::Blocked(_))
                ),
                "task {task} did not stop"
            );
        }
        hold.release();
        killer.join().unwrap();
        run.released();
        assert_eq!(
            run.reads.load(Ordering::SeqCst),
            1,
            "a native read after the KILL"
        );
    }

    // Two pages read and not taken wait in their tasks' `Ready` requests. A
    // KILL moves them out under the state lock and releases them on the
    // pool: once its callback has returned and that release has run, the
    // statement's memory is back where it was before the reads, while the
    // run (and its writer) is still open.
    #[test]
    fn a_kill_releases_the_pages_read_and_not_taken() {
        let run = direct_input(None);
        let before = run.statement.bytes_consumed();
        for task in 0..2 {
            assert!(matches!(run.source(task).unwrap(), OpOutput::Blocked(_)));
        }
        run.wait_for("the reads did not finish", |requests| {
            requests.len() == 2
                && requests
                    .iter()
                    .all(|request| matches!(request, Request::Ready(Ok(Some(_)))))
        });
        assert!(
            run.statement.bytes_consumed() > before,
            "the pages are charged"
        );
        run.kill();
        run.released();
        assert_eq!(run.ready_pages(), 0);
        assert_eq!(
            run.statement.bytes_consumed(),
            before,
            "the read pages were not released"
        );
        assert!(run.source(0).is_err());
    }

    // A quota KILL can come from inside the TiForth account's lock, held
    // alone (a charge under armed limits). Sent while another thread holds
    // it so, the KILL returns without waiting for it: releasing a page takes
    // the lock, so the release runs on the pool afterwards. As
    // `pull_kill_releases_the_waiting_pages_before_the_next`.
    #[test]
    fn a_kill_under_the_account_lock_does_not_wait_for_it() {
        let run = direct_input(None);
        let before = run.statement.bytes_consumed();
        assert!(matches!(run.source(0).unwrap(), OpOutput::Blocked(_)));
        run.wait_for("the read did not finish", |requests| {
            matches!(requests.first(), Some(Request::Ready(Ok(Some(_)))))
        });
        std::thread::scope(|threads| {
            let (sent, returned) = mpsc::channel();
            let result = run.statement.tiforth_account().with_tracker_alone(|_| {
                let statement = run.statement.clone();
                threads.spawn(move || {
                    statement
                        .sql_killer()
                        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
                    let _ = sent.send(());
                });
                returned.recv_timeout(TIMEOUT)
            });
            result.expect("KILL waited for the TiForth accounting lock");
        });
        run.released();
        assert_eq!(run.statement.bytes_consumed(), before);
    }

    // A KILL while a native `next` runs: the KILL's release finds nothing
    // and finishes first. The page the call then returns is released by the
    // read step itself, not kept in `Ready` until the writer joins.
    #[test]
    fn a_page_read_across_a_kill_is_released_by_its_read() {
        let (inside, entered) = mpsc::channel();
        let (release, held) = mpsc::channel();
        let run = direct_input(Some((1, inside, held)));
        let before = run.statement.bytes_consumed();
        assert!(matches!(run.source(0).unwrap(), OpOutput::Blocked(_)));
        entered
            .recv_timeout(TIMEOUT)
            .expect("the read did not start");
        run.kill();
        run.released();
        release.send(()).unwrap();
        run.wait_for("the read did not finish", |requests| {
            requests
                .first()
                .is_some_and(|request| !matches!(request, Request::Waiting(_)))
        });
        assert_eq!(run.ready_pages(), 0, "the page waits in Ready");
        // The step releases the page after it leaves the state lock, before
        // it resumes the task.
        run.consumed_back_to(before, "the page was not released");
        assert_eq!(run.reads.load(Ordering::SeqCst), 1);
    }

    // #refine:#49 B2 PR1: a KILL between a native `next` returning and its
    // page being stored. The page is read and charged; the step stops after
    // the reader's lock, before the state lock. A KILL stores its signal and
    // its release runs on the pool, finding no page yet. Let go, the step
    // reads the signal under the state lock and releases the page itself:
    // before the writer joins, no page waits in `Ready` and the statement's
    // memory is back where it was before the read.
    #[test]
    fn a_kill_before_a_read_page_is_stored_releases_it() {
        let run = direct_input(None);
        let (inside, entered) = mpsc::channel();
        let (release, held) = mpsc::channel::<()>();
        let held = Mutex::new(held);
        *lock(&run.input.service.after_read) = Some(Box::new(move || {
            inside.send(()).unwrap();
            lock(&held).recv_timeout(TIMEOUT).unwrap();
        }));
        let before = run.statement.bytes_consumed();
        assert!(matches!(run.source(0).unwrap(), OpOutput::Blocked(_)));
        entered
            .recv_timeout(TIMEOUT)
            .expect("the read did not return");
        assert!(
            run.statement.bytes_consumed() > before,
            "the page is charged"
        );
        run.kill();
        run.released();
        release.send(()).unwrap();
        run.wait_for("the read did not finish", |requests| {
            requests
                .first()
                .is_some_and(|request| !matches!(request, Request::Waiting(_)))
        });
        assert_eq!(run.ready_pages(), 0, "the page waits in Ready");
        // The step releases the page after it leaves the state lock, before
        // it resumes the task.
        run.consumed_back_to(before, "the page was not released");
        assert!(run.requests(|requests| is_failed(&requests[0])));
    }

    // #refine:#49 B2 PR1: a KILL's release whose pool task never starts (a
    // full public pool, or its threads inside native calls). The run's drop
    // (the writer's join) runs the release itself: it returns, and the
    // statement's memory is back where it was before the reads.
    #[test]
    fn the_writer_runs_a_kill_release_the_pool_has_not_started() {
        let run = direct_input(None);
        let before = run.statement.bytes_consumed();
        for task in 0..2 {
            assert!(matches!(run.source(task).unwrap(), OpOutput::Blocked(_)));
        }
        run.wait_for("the reads did not finish", |requests| {
            requests.len() == 2
                && requests
                    .iter()
                    .all(|request| matches!(request, Request::Ready(Ok(Some(_)))))
        });
        lock(&run.run.run.scope.outlet.state).pool_releases_stalled = true;
        run.kill();
        assert_eq!(run.ready_pages(), 2, "the release ran without the pool");
        assert!(run.statement.bytes_consumed() > before);
        let DirectInput {
            run: statement_run,
            statement,
            input,
            _host,
            ..
        } = run;
        let (dropped, done) = mpsc::channel();
        std::thread::spawn(move || {
            drop(statement_run);
            dropped.send(()).unwrap();
        });
        done.recv_timeout(TIMEOUT)
            .expect("the run's drop waited for the pool");
        assert_eq!(
            statement.bytes_consumed(),
            before,
            "the read pages were not released"
        );
        drop((input, _host));
    }

    /// Parks its call on an event another thread sends `delay` later (never
    /// without one), as a Projection call into an external function host
    /// does; the old pull driver rechecked such a wait every 10 ms.
    struct External {
        delay: Option<Duration>,
        parked: Mutex<Option<Batch>>,
    }

    impl broken_pipeline::PipeOperator<TiForthTypes> for External {
        fn name(&self) -> &str {
            "external"
        }

        fn pipe(
            &self,
            ctx: &TaskContext<TiForthTypes>,
            _: TaskId,
            input: Option<Batch>,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            let Some(page) = input else {
                let page = lock(&self.parked).take().expect("a parked page");
                return Ok(OpOutput::PipeEven(page));
            };
            let resumer = ctx.make_resumer()?;
            *lock(&self.parked) = Some(page);
            if let Some(delay) = self.delay {
                let event = resumer.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(delay);
                    event.resume();
                });
            }
            Ok(OpOutput::Blocked(resumer))
        }
    }

    /// An on-demand run of one task over one page and [`External`], as the
    /// fragment route runs.
    fn external_run(delay: Option<Duration>) -> StatementRound {
        let statement = crate::StatementMemory::default();
        let run = StatementRound::open(&statement, on_demand());
        let host = run.host("tidb-tiforth-pull-test", 1);
        let reader: Arc<Mutex<dyn NativeRead>> = Arc::new(Mutex::new(PageRead {
            pages: 1,
            served: 0,
        }));
        let input = host.input::<TiForthTypes>("pull child", reader);
        let sink = host.statement_outlet::<TiForthTypes>(1);
        let external: broken_pipeline::SharedPipeOp<TiForthTypes> = Arc::new(External {
            delay,
            parked: Mutex::default(),
        });
        run.spawn(async move {
            let pipeline = Pipeline::new(
                "pull-test",
                vec![PipelineChannel::new(input, vec![external])],
                sink,
            );
            let result = host.run(&pipeline, 1, &context::<TiForthTypes>()).await;
            drop(pipeline);
            host.join().await;
            result
                .map(drop)
                .map_err(|error| ExecError::internal(error.to_string()))
        });
        run
    }

    // The event wakes the run: the waiting writer polls the producer once
    // for it, not on a timer.
    #[test]
    fn an_external_wait_goes_on_when_its_event_arrives() {
        const DELAY: Duration = Duration::from_millis(300);
        for no_inline in [false, true] {
            let mut run = external_run(Some(DELAY));
            let outlet = run.run.scope.outlet.clone();
            outlet.jobs.no_inline.store(no_inline, Ordering::SeqCst);
            let start = Instant::now();
            let (page, _) = run.take(1).unwrap().unwrap();
            assert_eq!(value(&page), 1);
            assert!(start.elapsed() >= DELAY);
            let helped = lock(&outlet.state)
                .help
                .as_ref()
                .map_or(0, |help| help.helped_polls);
            let polls = helped + outlet.jobs.pool_polls.load(Ordering::SeqCst);
            eprintln!("external wait of {DELAY:?}: {polls} producer polls");
            // The whole run's polls; a 10 ms recheck alone would add 30.
            assert!(polls <= 8, "the producer was polled {polls} times");
            assert!(run.take(1).unwrap().is_none());
        }
    }

    // A kill during the wait ends it: the writer returns the kill and the
    // run is joined although the event never arrives.
    #[test]
    fn a_kill_ends_an_external_wait() {
        for no_inline in [false, true] {
            let mut run = external_run(None);
            let outlet = run.run.scope.outlet.clone();
            outlet.jobs.no_inline.store(no_inline, Ordering::SeqCst);
            let killer = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                outlet.interrupt(ExecError::internal("killed"));
            });
            let (done, ended) = mpsc::channel();
            std::thread::spawn(move || {
                let taken = run.take(1).map(|page| page.is_some());
                drop(run);
                let _ = done.send(taken);
            });
            let taken = ended
                .recv_timeout(TIMEOUT)
                .expect("the kill did not end the external wait");
            assert!(taken.is_err(), "the writer did not return the kill");
            killer.join().unwrap();
        }
    }

    // #refine:#49 B2 PR3: a run of several tasks that releases in read order.

    /// Charged pages without end, valued by their read ordinal; read
    /// `fail.0` fails once `fail.1` lets it.
    struct OrderedCharged {
        memory: tiforth_memory::HostMemory,
        reads: Arc<AtomicUsize>,
        fail: Option<(usize, mpsc::Receiver<()>)>,
    }

    impl NativeRead for OrderedCharged {
        fn read(&mut self) -> Result<Option<Page>, ExecError> {
            let read = self.reads.fetch_add(1, Ordering::SeqCst) + 1;
            if let Some((at, fail)) = &self.fail {
                if *at == read {
                    fail.recv_timeout(TIMEOUT).unwrap();
                    return Err(ExecError::internal("injected native read failure"));
                }
            }
            Ok(Some(charged_page(
                &self.memory,
                i64::try_from(read).unwrap(),
            )))
        }
    }

    /// Holds the page read first until released.
    struct HoldFirst {
        inside: Mutex<mpsc::Sender<()>>,
        release: Mutex<mpsc::Receiver<()>>,
    }

    impl broken_pipeline::PipeOperator<TiForthTypes> for HoldFirst {
        fn name(&self) -> &str {
            "hold first"
        }

        fn pipe(
            &self,
            _: &TaskContext<TiForthTypes>,
            _: TaskId,
            input: Option<Batch>,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            let page = input.expect("an input page");
            if value(page.page().dense_part()) == 1 {
                let _ = lock(&self.inside).send(());
                let _ = lock(&self.release).recv_timeout(TIMEOUT);
            }
            Ok(OpOutput::PipeEven(page))
        }
    }

    struct OrderedRun {
        statement: crate::StatementMemory,
        run: StatementRound,
        release: mpsc::Sender<()>,
        fail: mpsc::Sender<()>,
        reads: Arc<AtomicUsize>,
    }

    /// Waits, at most TIMEOUT, for `ready` on the run's outlet: a page that
    /// starts to wait for its turn signals nothing to poll for.
    fn wait_state(run: &StatementRound, ready: impl Fn(&OutletState) -> bool) -> bool {
        let deadline = Instant::now() + TIMEOUT;
        while Instant::now() < deadline {
            if ready(&lock(&run.outlet().state)) {
                return true;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        false
    }

    /// A read-ahead run of `tasks` tasks releasing in read order over
    /// charged pages. The task that takes the first page is held in its
    /// pipe; the next `tasks - 1` pages wait for their turn in their tasks'
    /// sinks before this returns.
    fn ordered_run(tasks: usize, fail_at: Option<usize>, waiting: usize) -> OrderedRun {
        let statement = crate::StatementMemory::default();
        let run = StatementRound::open(&statement, read_ahead());
        let host = run.host("tidb-tiforth-ordered-test", 1);
        let reads = Arc::new(AtomicUsize::new(0));
        let (fail, failing) = mpsc::channel();
        let reader: Arc<Mutex<dyn NativeRead>> = Arc::new(Mutex::new(OrderedCharged {
            memory: tidb_tiforth_statement::bind_page(&statement).unwrap(),
            reads: reads.clone(),
            fail: fail_at.map(|at| (at, failing)),
        }));
        let input = host.input::<TiForthTypes>("charged native child", reader);
        input.in_order();
        host.release_in_order(tasks);
        let (inside, entered) = mpsc::channel();
        let (release, held) = mpsc::channel();
        let pipe: broken_pipeline::SharedPipeOp<TiForthTypes> = Arc::new(HoldFirst {
            inside: Mutex::new(inside),
            release: Mutex::new(held),
        });
        let sink = host.statement_outlet::<TiForthTypes>(tasks);
        run.spawn(async move {
            let pipeline = Pipeline::new(
                "ordered-test",
                vec![PipelineChannel::new(input, vec![pipe])],
                sink,
            );
            let result = host.run(&pipeline, tasks, &context::<TiForthTypes>()).await;
            drop(pipeline);
            host.join().await;
            result
                .map(drop)
                .map_err(|error| ExecError::internal(error.to_string()))
        });
        entered
            .recv_timeout(TIMEOUT)
            .expect("the first page was not held");
        assert!(
            wait_state(&run, |state| ordered_waiting(state) == waiting),
            "the later pages did not wait"
        );
        let state = lock(&run.outlet().state);
        assert!(state.queue.is_empty() && state.page.is_none() && state.accepted == 0);
        drop(state);
        OrderedRun {
            statement,
            run,
            release,
            fail,
            reads,
        }
    }

    fn ordered_waiting(state: &OutletState) -> usize {
        state.order.as_ref().map_or(0, |order| {
            order.waiting.iter().filter(|w| w.is_some()).count()
        })
    }

    impl OrderedRun {
        /// Lets the held task go on; the run then ends, failed: no page
        /// was delivered, the waiting pages are released, and the
        /// statement's memory is back where it was before the reads while
        /// the run (its writer) is still open.
        fn released_after_failure(mut self, reads: usize) -> ExecError {
            self.release.send(()).unwrap();
            let outlet = self.run.outlet().clone();
            let (state, _) = outlet
                .changed
                .wait_timeout_while(lock(&outlet.state), TIMEOUT, |state| !state.finished)
                .unwrap();
            assert!(state.finished, "the run did not end");
            assert_eq!(state.accepted, 0, "a page was delivered after the failure");
            assert_eq!(ordered_waiting(&state), 0);
            drop(state);
            let deadline = Instant::now() + TIMEOUT;
            while self.statement.bytes_consumed() != 0 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_micros(200));
            }
            assert_eq!(
                self.statement.bytes_consumed(),
                0,
                "a page was not released"
            );
            assert_eq!(self.reads.load(Ordering::SeqCst), reads);
            let error = self
                .run
                .take(1)
                .expect_err("the writer did not receive the failure");
            let (dropped, done) = mpsc::channel();
            std::thread::spawn(move || {
                drop(self.run);
                dropped.send(()).unwrap();
            });
            done.recv_timeout(TIMEOUT)
                .expect("the writer's join did not return");
            error
        }
    }

    // A KILL while two pages wait for the held first one: their publishers
    // are woken and fail, no page is delivered, and every page is released
    // before the writer's join.
    #[test]
    fn an_ordered_run_kill_releases_the_pages_waiting_for_their_turn() {
        let run = ordered_run(3, None, 2);
        assert!(run.statement.bytes_consumed() > 0, "the pages are charged");
        run.statement
            .sql_killer()
            .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
        assert!(wait_state(&run.run, |state| state.closed));
        assert_eq!(
            ordered_waiting(&lock(&run.run.outlet().state)),
            0,
            "a waiting publisher was not woken"
        );
        run.released_after_failure(3);
    }

    /// Every delivered page's value, in delivery order, until the run's
    /// error (on a one-page or a filled outlet).
    fn values_until_error(run: &StatementRound) -> (Vec<i64>, ExecError) {
        let mut values = Vec::new();
        loop {
            match run.outlet().take_rows(256) {
                Ok(Some(pages)) => values.extend(pages.iter().map(|(page, _)| value(&page))),
                Ok(None) => panic!("the run ended without its error after {values:?}"),
                Err(error) => return (values, error),
            }
        }
    }

    /// Drops the run (the writer's join returns), then waits for the
    /// statement's memory to be back where it was before the reads.
    fn joined_and_released(run: StatementRound, statement: &crate::StatementMemory, at: &str) {
        let (dropped, done) = mpsc::channel();
        std::thread::spawn(move || {
            drop(run);
            dropped.send(()).unwrap();
        });
        done.recv_timeout(TIMEOUT)
            .unwrap_or_else(|_| panic!("{at}: the writer's join did not return"));
        let deadline = Instant::now() + TIMEOUT;
        while statement.bytes_consumed() != 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_micros(200));
        }
        assert_eq!(
            statement.bytes_consumed(),
            0,
            "{at}: a page was not released"
        );
    }

    // A native read error while a page waits for the held first one: the
    // error's task waits for its turn too, and once the held task goes on
    // the writer takes both pages read before the error, then the native
    // error; every page is released by the writer's join.
    // The expectation changed with #216: the read error used to fail the
    // run at once, overtaking (and dropping) the earlier input numbers.
    #[test]
    fn an_ordered_run_read_error_releases_the_pages_waiting_for_their_turn() {
        let OrderedRun {
            statement,
            run,
            release,
            fail,
            reads,
        } = ordered_run(3, Some(3), 1);
        assert!(statement.bytes_consumed() > 0, "the pages are charged");
        fail.send(()).unwrap();
        assert!(
            wait_state(&run, |state| ordered_waiting(state) == 2),
            "the read error did not wait for its turn"
        );
        let state = lock(&run.outlet().state);
        assert!(
            state.error.is_none(),
            "the read error overtook the earlier pages"
        );
        assert_eq!(state.order.as_ref().unwrap().issued, Some(2));
        drop(state);
        release.send(()).unwrap();
        let (values, error) = values_until_error(&run);
        assert_eq!(values, [1, 2], "the pages read before the error");
        let error = format!("{error:?}");
        assert!(error.contains("injected native read failure"), "{error}");
        assert_eq!(
            reads.load(Ordering::SeqCst),
            3,
            "the child was called after its error"
        );
        joined_and_released(run, &statement, "3 tasks");
    }

    /// A read-ahead run of `tasks` tasks over charged pages whose second
    /// read fails with the child's error, as #216's child fragment
    /// (Projection_12) under a five-task Projection_5. The task that took
    /// page 1 (the first read) is held in its pipe until `release`; this
    /// returns once it is. Several tasks release in read order (with each
    /// page held until taken when `hold`, as the fragment route's), and the
    /// second read is then another task's: the held one asks for no read.
    /// One task is unordered, as the routes run it.
    fn second_read_error_run(tasks: usize, hold: bool) -> OrderedRun {
        let statement = crate::StatementMemory::default();
        let run = StatementRound::open(&statement, read_ahead());
        let host = run.host("tidb-tiforth-read-error-test", 1);
        let reads = Arc::new(AtomicUsize::new(0));
        // The second read fails as soon as it is made.
        let (fail, failing) = mpsc::channel();
        fail.send(()).unwrap();
        let reader: Arc<Mutex<dyn NativeRead>> = Arc::new(Mutex::new(OrderedCharged {
            memory: tidb_tiforth_statement::bind_page(&statement).unwrap(),
            reads: reads.clone(),
            fail: Some((2, failing)),
        }));
        let input = host.input::<TiForthTypes>("charged native child", reader);
        if tasks > 1 {
            input.in_order();
            host.release_in_order(tasks);
            if hold {
                host.hold_pages_until_taken();
            }
        }
        let (inside, entered) = mpsc::channel();
        let (release, held) = mpsc::channel();
        let pipe: broken_pipeline::SharedPipeOp<TiForthTypes> = Arc::new(HoldFirst {
            inside: Mutex::new(inside),
            release: Mutex::new(held),
        });
        let sink = host.statement_outlet::<TiForthTypes>(tasks);
        run.spawn(async move {
            let pipeline = Pipeline::new(
                "read-error-test",
                vec![PipelineChannel::new(input, vec![pipe])],
                sink,
            );
            let result = host.run(&pipeline, tasks, &context::<TiForthTypes>()).await;
            drop(pipeline);
            host.join().await;
            result
                .map(drop)
                .map_err(|error| ExecError::internal(error.to_string()))
        });
        entered
            .recv_timeout(TIMEOUT)
            .expect("the first page was not held");
        OrderedRun {
            statement,
            run,
            release,
            fail,
            reads,
        }
    }

    // #216: an ordered run whose child fails on its second read, on another
    // task than the one holding page 1 (row 1) in its pipe. The error's
    // task waits for its turn while page 1 is held; once page 1 goes on,
    // the writer takes it, then the error. The other tasks (at five) take
    // the input's end and finish. Before the fix the read error failed the
    // run at once: the error's task never waited (the first wait below
    // timed out), page 1's publication then failed, and the writer's first
    // take returned the error without row 1. One task, unordered, for
    // contrast: its second read follows page 1's delivery, and its error
    // fails the run at once, as before.
    #[test]
    fn an_ordered_run_read_error_on_another_task_goes_after_the_held_first_page() {
        for (tasks, hold) in [(2, false), (2, true), (5, false), (5, true), (1, false)] {
            let at = format!("{tasks} tasks, held until taken {hold}");
            let OrderedRun {
                statement,
                run,
                release,
                reads,
                ..
            } = second_read_error_run(tasks, hold);
            if tasks > 1 {
                assert!(
                    wait_state(&run, |state| ordered_waiting(state) == 1),
                    "{at}: the read error did not wait for its turn"
                );
                let state = lock(&run.outlet().state);
                assert!(
                    state.error.is_none(),
                    "{at}: the read error overtook page 1"
                );
                assert_eq!(state.accepted, 0, "{at}");
                assert_eq!(state.order.as_ref().unwrap().issued, Some(1), "{at}");
                drop(state);
            } else {
                assert!(lock(&run.outlet().state).order.is_none(), "{at}");
            }
            release.send(()).unwrap();
            let (values, error) = values_until_error(&run);
            assert_eq!(values, [1], "{at}: page 1 goes before the error");
            let error = format!("{error:?}");
            assert!(
                error.contains("injected native read failure"),
                "{at}: {error}"
            );
            assert_eq!(
                reads.load(Ordering::SeqCst),
                2,
                "{at}: the child was called after its error"
            );
            joined_and_released(run, &statement, &at);
        }
    }

    #[test]
    fn a_task_that_panics_leaves_no_error_slot_on_its_thread() {
        let caught = std::panic::catch_unwind(|| {
            super::with_task_errors(|| -> () { panic!("injected pipe panic") })
        });
        assert!(caught.is_err());
        // A later run on this thread with no task evaluating: the error
        // must come back to its caller, not into the panicked task's slot.
        let error = tidb_terror::MysqlError::unknown("after the panic");
        let returned = super::keep_task_error(error);
        assert!(
            returned.is_some(),
            "the panicked task's slot kept the error"
        );
        // And a task's slot still works and is cleared afterwards.
        let ((), kept) = super::with_task_errors(|| {
            assert!(super::keep_task_error(tidb_terror::MysqlError::unknown("kept")).is_none());
        });
        assert!(kept.is_some());
        assert!(super::keep_task_error(tidb_terror::MysqlError::unknown("free")).is_some());
    }

    /// One opening of the production reader-to-outlet pipeline, with an optional
    /// stop immediately after a native read has returned its charged page.
    fn stale_read_run(
        statement: &crate::StatementMemory,
        reader: impl NativeRead + 'static,
        tasks: usize,
        after_read: Option<Box<dyn FnMut() + Send>>,
    ) -> StatementRound {
        let run = StatementRound::open(statement, read_ahead());
        let host = run.host("tidb-stale-read", tasks);
        let input = host.input::<TiForthTypes>("native child", Arc::new(Mutex::new(reader)));
        *lock(&input.service.after_read) = after_read;
        let sink = host.statement_outlet::<TiForthTypes>(tasks);
        run.spawn(async move {
            let pipeline = Pipeline::new("read", vec![PipelineChannel::new(input, vec![])], sink);
            let result = host.run(&pipeline, tasks, &context::<TiForthTypes>()).await;
            drop(pipeline);
            host.join().await;
            result
                .map(drop)
                .map_err(|e| ExecError::internal(e.to_string()))
        });
        run
    }

    #[test]
    fn stale_read_returning_across_close_is_refunded_before_reopen() {
        for peer_error in [false, true] {
            let statement = crate::StatementMemory::default().with_coprocessor_worker_scope();
            let usage = || {
                (
                    statement.stmt_tracker().bytes_consumed(),
                    statement.bytes_consumed(),
                )
            };
            let baseline = usage();
            let (fail, failing) = mpsc::channel();
            let reader = OrderedCharged {
                memory: tidb_tiforth_statement::bind_page(&statement).unwrap(),
                reads: Arc::default(),
                fail: peer_error.then_some((2, failing)),
            };
            let (inside, entered) = mpsc::channel();
            let (release, held) = mpsc::channel();
            let mut first = Some((inside, held));
            let stop = Box::new(move || {
                if let Some((inside, held)) = first.take() {
                    inside.send(()).unwrap();
                    held.recv_timeout(TIMEOUT).expect("release the first read");
                }
            });
            let old = stale_read_run(
                &statement,
                reader,
                if peer_error { 2 } else { 1 },
                Some(stop),
            );
            entered
                .recv_timeout(TIMEOUT)
                .expect("first page has been read");
            assert!(usage().0 > baseline.0);
            let token = statement.coprocessor_request_cancellation();
            let outlet = old.outlet().clone();
            if peer_error {
                fail.send(()).unwrap();
                assert!(
                    wait_state(&old, |state| state.error.is_some()),
                    "peer did not fail"
                );
            }

            // Keep holding the charged page until Close is under way. Snapshot
            // the account on the closing thread, at return, before any reopen.
            std::thread::scope(|threads| {
                let (closed, done) = mpsc::channel();
                threads.spawn(move || {
                    drop(old);
                    closed.send(usage()).unwrap();
                });
                assert!(token.unary_cancellation().wait_timeout(TIMEOUT));
                let early = done.recv_timeout(Duration::from_millis(100));
                release.send(()).unwrap();
                let outstanding = match early {
                    Ok(bytes) => {
                        panic!("Close returned with the native read held: {bytes:?} bytes")
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => done.recv_timeout(TIMEOUT).unwrap(),
                    Err(error) => panic!("closing thread disconnected: {error}"),
                };
                assert_eq!(
                    outstanding, baseline,
                    "Close returned with the old page charged"
                );
            });
            assert_eq!(lock(&outlet.state).accepted, 0, "old page was published");
            let terminal = outlet.take_rows(256);
            if peer_error {
                let error = terminal.err().expect("missing original error");
                let mysql = crate::driver::DriverError::from(error).to_mysql_error();
                let expected = ExecError::internal("injected native read failure");
                assert_eq!(
                    mysql,
                    crate::driver::DriverError::from(expected).to_mysql_error()
                );
            } else {
                assert!(terminal.unwrap().is_none());
            }

            // Reuse the statement and operator ID immediately. The old page
            // was all 1s. The new reader has exactly one page, all 2s.
            let fresh = FiniteCharged {
                memory: tidb_tiforth_statement::bind_page(&statement).unwrap(),
                reads: Arc::new(AtomicUsize::new(1)),
                pages: 2,
            };
            let mut reopened = stale_read_run(&statement, fresh, 1, None);
            {
                let (page, rows) = reopened.take(256).unwrap().expect("reopened page");
                assert_eq!(rows, 0..256);
                let values = page
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                assert!(values.iter().all(|v| v == Some(2)));
            }
            assert!(reopened.take(256).unwrap().is_none());
            drop(reopened);
            assert_eq!(usage(), baseline);
        }
    }

    #[test]
    fn stale_read_resumer_does_not_complete_the_tasks_next_wait() {
        let run = direct_input(None);
        let (inside, entered) = mpsc::channel();
        let (release, held) = mpsc::channel();
        *lock(&run.input.service.after_read) = Some(Box::new(move || {
            inside.send(()).unwrap();
            held.recv_timeout(TIMEOUT).expect("release the read");
        }));
        let blocked = || match run.source(0).unwrap() {
            OpOutput::Blocked(resume) => resume,
            _ => panic!("read completed while its page was held"),
        };
        let take_value = |expected| {
            let OpOutput::SourcePipeHasMore(page) = run.source(0).unwrap() else {
                panic!("expected one completed page");
            };
            assert_eq!(value(page.page().dense_part()), expected);
        };

        let first = blocked();
        entered.recv_timeout(TIMEOUT).unwrap();
        assert!(
            Arc::ptr_eq(&first, &blocked()),
            "repeat poll replaced the first wait"
        );
        release.send(()).unwrap();
        run.wait_for("first read did not resume", |_| first.is_resumed());
        take_value(1);

        let second = blocked();
        entered.recv_timeout(TIMEOUT).unwrap();
        first.resume();
        assert!(
            !second.is_resumed(),
            "the old resumer satisfied the next wait"
        );
        assert!(Arc::ptr_eq(&second, &blocked()));
        release.send(()).unwrap();
        run.wait_for("second read did not resume", |_| second.is_resumed());
        take_value(2);
        assert!(run.requests(|slots| matches!(slots, [Request::Idle])));
        assert_eq!(run.reads.load(Ordering::SeqCst), 2);
    }

    // #refine:#49 B2 PR4: the ordered release's unsequenced tail.

    /// Charged pages valued by their read ordinal, `pages` of them, then
    /// the end.
    struct FiniteCharged {
        memory: tiforth_memory::HostMemory,
        reads: Arc<AtomicUsize>,
        pages: usize,
    }

    impl NativeRead for FiniteCharged {
        fn read(&mut self) -> Result<Option<Page>, ExecError> {
            let read = self.reads.fetch_add(1, Ordering::SeqCst) + 1;
            Ok((read <= self.pages)
                .then(|| charged_page(&self.memory, i64::try_from(read).unwrap())))
        }
    }

    /// Holds page 1 until released (then passes it, or fails it with
    /// `fail_first`), passes page 2, keeps nothing of the later pages, and
    /// drains one charged page valued 100 + its task.
    struct TailPipe {
        memory: tiforth_memory::HostMemory,
        inside: Mutex<mpsc::Sender<()>>,
        release: Mutex<mpsc::Receiver<()>>,
        fail_first: bool,
    }

    impl broken_pipeline::PipeOperator<TiForthTypes> for TailPipe {
        fn name(&self) -> &str {
            "tail pipe"
        }

        fn pipe(
            &self,
            _: &TaskContext<TiForthTypes>,
            _: TaskId,
            input: Option<Batch>,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            let page = input.expect("an input page");
            match value(page.page().dense_part()) {
                1 => {
                    let _ = lock(&self.inside).send(());
                    let _ = lock(&self.release).recv_timeout(TIMEOUT);
                    if self.fail_first {
                        return Err(ArrowError::ComputeError("injected pipe failure".into()));
                    }
                    Ok(OpOutput::PipeEven(page))
                }
                2 => Ok(OpOutput::PipeEven(page)),
                _ => Ok(OpOutput::PipeSinkNeedsMore),
            }
        }

        fn has_drain(&self) -> bool {
            true
        }

        fn drain(
            &self,
            _: &TaskContext<TiForthTypes>,
            task: TaskId,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            let task = i64::try_from(task).unwrap();
            Ok(OpOutput::Finished(Some(Batch::all(charged_page(
                &self.memory,
                100 + task,
            )))))
        }
    }

    /// A run of three tasks releasing in read order over four charged
    /// pages, with a drain on every task (through `InputOrderedPipe` when
    /// `wrapped`; a filled outlet when `fill`). Returns once the task with
    /// page 1 is held in its pipe, the task with page 2 waits for its turn,
    /// and the third task took pages 3 and 4 (keeping nothing) and the end,
    /// and its drain's page waits in the tail.
    fn tail_run(wrapped: bool, fill: bool, fail_first: bool) -> OrderedRun {
        tail_run_with(wrapped, fill, fail_first, false)
    }

    /// As [`tail_run`]; with `read_error`, the fifth read fails with the
    /// child's error instead of returning the end. The third task then
    /// waits with that error for its turn (#216) and drains nothing.
    fn tail_run_with(wrapped: bool, fill: bool, fail_first: bool, read_error: bool) -> OrderedRun {
        const TASKS: usize = 3;
        let statement = crate::StatementMemory::default();
        let options = RunOptions {
            fill: if fill { 256 } else { 0 },
            ..read_ahead()
        };
        let run = StatementRound::open(&statement, options);
        let host = run.host("tidb-tiforth-tail-test", 1);
        let reads = Arc::new(AtomicUsize::new(0));
        let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
        // The fifth read, with `read_error`, fails as soon as it is made.
        let (fail, failing) = mpsc::channel();
        let reader = if read_error {
            fail.send(()).unwrap();
            Arc::new(Mutex::new(OrderedCharged {
                memory: memory.clone(),
                reads: reads.clone(),
                fail: Some((5, failing)),
            })) as Arc<Mutex<dyn NativeRead>>
        } else {
            Arc::new(Mutex::new(FiniteCharged {
                memory: memory.clone(),
                reads: reads.clone(),
                pages: 4,
            })) as Arc<Mutex<dyn NativeRead>>
        };
        let input = host.input::<TiForthTypes>("charged native child", reader);
        input.in_order();
        host.release_in_order(TASKS);
        let (inside, entered) = mpsc::channel();
        let (release, held) = mpsc::channel();
        let pipe: broken_pipeline::SharedPipeOp<TiForthTypes> = Arc::new(TailPipe {
            memory,
            inside: Mutex::new(inside),
            release: Mutex::new(held),
            fail_first,
        });
        let pipes = if wrapped {
            crate::driver::physical_builder::tiforth_sql_projection::InputOrderedPipe::wrap(
                vec![pipe],
                TASKS,
                &host.input_ordered_failure(),
                &statement,
                &Arc::default(),
            )
        } else {
            vec![pipe]
        };
        assert!(pipes[0].has_drain(), "the drain is forwarded");
        let sink = host.statement_outlet::<TiForthTypes>(TASKS);
        run.spawn(async move {
            let pipeline =
                Pipeline::new("tail-test", vec![PipelineChannel::new(input, pipes)], sink);
            let result = host.run(&pipeline, TASKS, &context::<TiForthTypes>()).await;
            drop(pipeline);
            host.join().await;
            result
                .map(drop)
                .map_err(|error| ExecError::internal(error.to_string()))
        });
        entered
            .recv_timeout(TIMEOUT)
            .expect("the first page was not held");
        // The third task's drain waits in the tail, or (`read_error`) its
        // failure waits for its turn.
        let tail = usize::from(!read_error);
        assert!(
            wait_state(&run, |state| {
                let order = state.order.as_ref().unwrap();
                ordered_waiting(state) == 2 && order.tail.len() == tail && order.issued == Some(4)
            }),
            "the drain did not wait in the tail"
        );
        let state = lock(&run.outlet().state);
        let order = state.order.as_ref().unwrap();
        // Pages 3 and 4 are done, 1 and 2 are not: the tail stays closed.
        assert_eq!(order.next_release, 0);
        assert!(!order.inputs_ended());
        assert_eq!(order.read_failed, read_error);
        assert!(state.queue.is_empty() && state.page.is_none() && state.accepted == 0);
        assert!(
            state.error.is_none(),
            "the read error overtook the earlier pages"
        );
        drop(state);
        assert_eq!(
            reads.load(Ordering::SeqCst),
            5,
            "four pages and the end (or the error)"
        );
        OrderedRun {
            statement,
            run,
            release,
            fail,
            reads,
        }
    }

    /// Every delivered page's value, in delivery order, until the end.
    fn delivered_values(run: &StatementRound) -> Result<Vec<i64>, ExecError> {
        let mut values = Vec::new();
        while let Some(pages) = run.outlet().take_rows(256)? {
            values.extend(pages.iter().map(|(page, _)| value(&page)));
        }
        Ok(values)
    }

    // The drains' pages (held by tasks with no input number) go after every
    // numbered output, whose order is unchanged, and only once every input
    // has ended; directly, through `InputOrderedPipe` (its drain forwarded),
    // and on a filled outlet.
    #[test]
    fn an_ordered_runs_tail_goes_after_every_input() {
        for (wrapped, fill) in [(false, false), (true, false), (false, true), (true, true)] {
            let at = format!("wrapped {wrapped} fill {fill}");
            let run = tail_run(wrapped, fill, false);
            assert!(
                run.statement.bytes_consumed() > 0,
                "{at}: the pages are charged"
            );
            run.release.send(()).unwrap();
            let values =
                delivered_values(&run.run).unwrap_or_else(|error| panic!("{at}: {error:?}"));
            assert_eq!(values[..2], [1, 2], "{at}: {values:?}");
            let mut tail = values[2..].to_vec();
            tail.sort_unstable();
            assert_eq!(tail, [100, 101, 102], "{at}: {values:?}");
            let OrderedRun { statement, run, .. } = run;
            drop(run);
            let deadline = Instant::now() + TIMEOUT;
            while statement.bytes_consumed() != 0 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_micros(200));
            }
            assert_eq!(
                statement.bytes_consumed(),
                0,
                "{at}: a page was not released"
            );
        }
    }

    // A KILL while a drain's page waits in the tail (and a numbered page
    // for its turn): both publishers are woken and fail, nothing is
    // delivered, and every page is released before the writer's join.
    #[test]
    fn an_ordered_run_kill_releases_its_waiting_tail() {
        for wrapped in [false, true] {
            let run = tail_run(wrapped, true, false);
            run.statement
                .sql_killer()
                .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
            assert!(wait_state(&run.run, |state| state.closed));
            assert_eq!(
                ordered_waiting(&lock(&run.run.outlet().state)),
                0,
                "a waiting publisher was not woken"
            );
            run.released_after_failure(5);
        }
    }

    // The held input fails (in input order, through `InputOrderedPipe`)
    // while a drain's page waits in the tail: the tail publisher is woken
    // and fails, nothing is delivered, the writer receives the failure, and
    // every page is released.
    #[test]
    fn an_ordered_run_failure_releases_its_waiting_tail() {
        let run = tail_run(true, false, true);
        let error = run.released_after_failure(5);
        let error = format!("{error:?}");
        assert!(error.contains("injected pipe failure"), "{error}");
    }

    // #216 and the tail: the fifth read fails with the child's error while
    // page 1 is held and page 2 waits for its turn. The error goes after
    // pages 1 and 2. The tasks that then take the input's end finish their
    // source normally and drain, and their drains' pages, which would go
    // after the error, wait in the tail and fail with the run: the writer
    // takes pages 1 and 2, then the error, never a tail page (without the
    // closed tail one could be accepted first, as the error's task and the
    // tail are woken together once the inputs ended). Directly, through
    // `InputOrderedPipe`, and on a filled outlet.
    #[test]
    fn an_ordered_run_read_error_goes_after_its_inputs_and_closes_its_tail() {
        for (wrapped, fill) in [(false, false), (true, false), (false, true), (true, true)] {
            let at = format!("wrapped {wrapped} fill {fill}");
            let OrderedRun {
                statement,
                run,
                release,
                reads,
                ..
            } = tail_run_with(wrapped, fill, false, true);
            release.send(()).unwrap();
            let (values, error) = values_until_error(&run);
            assert_eq!(values, [1, 2], "{at}");
            let error = format!("{error:?}");
            assert!(
                error.contains("injected native read failure"),
                "{at}: {error}"
            );
            assert_eq!(reads.load(Ordering::SeqCst), 5, "{at}");
            joined_and_released(run, &statement, &at);
        }
    }

    #[test]
    fn reusable_lane_unwind_fails_the_round_and_all_future_opens() {
        let statement = crate::StatementMemory::default();
        let mut worker = StatementRun::new(1);
        let (mut round, host) = worker.begin(&statement, read_ahead()).unwrap();
        let token = host.statement().coprocessor_request_cancellation();
        let dispatch = host.dispatch.clone();
        let (peer, seen) = mpsc::channel();
        host.dispatch
            .spawn(true, move || {
                // This admitted read is deferred until the current pull exits.
                dispatch
                    .spawn(true, move || peer.send(()).unwrap())
                    .unwrap();
                panic!("injected lane failure");
            })
            .unwrap();
        assert!(token.unary_cancellation().wait_timeout(TIMEOUT));
        assert_eq!(seen.try_recv(), Err(mpsc::TryRecvError::Disconnected));
        assert_eq!(lock(&host.dispatch.drain.state).active, 0);
        // What a refused step owns is dropped before the call returns, such as a
        // lookup that is closed then (`tiforth_sql_lookup::Open`).
        let (owned, dropped) = mpsc::channel::<()>();
        assert!(host.io_lane().spawn(move || drop(owned)).is_err());
        assert_eq!(dropped.try_recv(), Err(mpsc::TryRecvError::Disconnected));
        let error = round.take(1).unwrap_err();
        assert!(format!("{error:?}").contains("inner I/O lane failed"));
        drop(host);
        drop(round);
        assert!(worker.wait().is_err());
        for _ in 0..2 {
            let error = worker.begin(&statement, on_demand()).err().unwrap();
            assert!(format!("{error:?}").contains("inner I/O lane failed"));
        }
    }

    fn start_reader(round: &StatementRound, host: RunHost, reader: impl NativeRead + 'static) {
        let input = host.input::<TiForthTypes>("inner reader", Arc::new(Mutex::new(reader)));
        let sink = host.statement_outlet::<TiForthTypes>(1);
        round.spawn(async move {
            let pipeline = Pipeline::new("inner", vec![PipelineChannel::new(input, vec![])], sink);
            let result = host.run(&pipeline, 1, &context::<TiForthTypes>()).await;
            drop(pipeline);
            host.join().await;
            result
                .map(drop)
                .map_err(|e| ExecError::internal(e.to_string()))
        });
    }

    #[test]
    fn reusable_close_joins_just_the_read_in_progress() {
        let statement = crate::StatementMemory::default().with_coprocessor_worker_scope();
        statement.renew_coprocessor_worker_scope();
        let parent = statement.coprocessor_request_cancellation();
        let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
        let mut worker = StatementRun::new(1);
        let (round, host) = worker.begin(&statement, read_ahead()).unwrap();
        let request = host.statement().coprocessor_request_cancellation();
        let reads = Arc::new(AtomicUsize::new(0));
        let (inside, entered) = mpsc::channel();
        let (release, held) = mpsc::channel();
        let baseline = statement.bytes_consumed();
        start_reader(
            &round,
            host,
            ChargedRead {
                memory: memory.clone(),
                reads: reads.clone(),
                hold: Some((1, inside, held)),
            },
        );
        entered
            .recv_timeout(TIMEOUT)
            .expect("I/O lane entered native next");
        let (done, closed) = mpsc::channel();
        let join = std::thread::spawn(move || {
            drop(round);
            worker.wait().unwrap();
            done.send(worker).unwrap();
        });
        assert!(request.unary_cancellation().wait_timeout(TIMEOUT));
        assert!(matches!(closed.try_recv(), Err(mpsc::TryRecvError::Empty)));
        release.send(()).unwrap();
        let mut worker = closed
            .recv_timeout(TIMEOUT)
            .expect("close waited past one read");
        join.join().unwrap();
        assert_eq!(reads.load(Ordering::SeqCst), 1);
        assert_eq!(statement.bytes_consumed(), baseline);
        assert!(!parent.is_cancelled());
        let (mut round, host) = worker.begin(&statement, on_demand()).unwrap();
        start_reader(
            &round,
            host,
            FiniteCharged {
                memory,
                reads,
                pages: 2,
            },
        );
        assert_eq!(value(&round.take(256).unwrap().unwrap().0), 2);
        assert!(round.take(256).unwrap().is_none());
        drop(round);
        worker.wait().unwrap();
        assert_eq!(statement.bytes_consumed(), baseline);
    }

    #[test]
    fn reusable_workers_isolate_early_close_but_share_statement_kill() {
        let statement = crate::StatementMemory::default().with_coprocessor_worker_scope();
        statement.renew_coprocessor_worker_scope();
        let mut left = StatementRun::new(1);
        let mut right = StatementRun::new(1);
        let (a, ha) = left.begin(&statement, on_demand()).unwrap();
        let (mut b, hb) = right.begin(&statement, on_demand()).unwrap();
        let request = hb.statement().coprocessor_request_cancellation();
        let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
        let reader = || ChargedRead {
            memory: memory.clone(),
            reads: Arc::default(),
            hold: None,
        };
        start_reader(&a, ha, reader());
        start_reader(&b, hb, reader());
        drop(a);
        left.wait().unwrap();
        assert!(!request.is_cancelled());
        assert_eq!(value(&b.take(256).unwrap().unwrap().0), 1);
        let (mut a, ha) = left.begin(&statement, on_demand()).unwrap();
        let reopened = ha.statement().coprocessor_request_cancellation();
        start_reader(&a, ha, reader());
        statement
            .sql_killer()
            .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
        assert!(a.take(256).is_err());
        assert!(b.take(256).is_err());
        assert!(request.is_cancelled() && reopened.is_cancelled());
        drop((a, b));
        left.wait().unwrap();
        right.wait().unwrap();
    }

    // A registry entry is a cache, not a fixed six-thread pool. Warm one
    // three-lane worker set and three one-lane I/O sets. In the second case
    // hold those I/O sets busy before making the three workers request I/O.
    #[test]
    fn reusable_three_workers_make_progress_with_six_or_three_warm_lanes() {
        struct Gate {
            worker: std::thread::ThreadId,
            ready: mpsc::Sender<(std::thread::ThreadId, std::thread::ThreadId)>,
            held: mpsc::Receiver<()>,
        }
        impl NativeRead for Gate {
            fn read(&mut self) -> Result<Option<Page>, ExecError> {
                let lane = std::thread::current();
                assert_eq!(lane.name(), Some(INNER_IO));
                self.ready.send((self.worker, lane.id())).unwrap();
                self.held.recv_timeout(TIMEOUT).unwrap();
                Ok(None)
            }
        }
        const WORKERS: &str = "tidb-inner-worker-test";
        drop(LanePool::new(WORKERS, 3));
        let warm: Vec<_> = (0..3).map(|_| LanePool::new(INNER_IO, 1)).collect();
        drop(warm);
        for busy in [0, 3] {
            let mut occupied = vec![];
            for _ in 0..busy {
                let pool = LanePool::new(INNER_IO, 1);
                let (start, started) = mpsc::channel();
                let (release, held) = mpsc::channel();
                pool.submit(move || {
                    start.send(()).unwrap();
                    let _ = held.recv_timeout(TIMEOUT);
                })
                .unwrap();
                started.recv_timeout(TIMEOUT).unwrap();
                occupied.push((release, pool));
            }
            let workers = LanePool::new(WORKERS, 3);
            let (ready, all) = mpsc::channel();
            let mut gates = vec![];
            for _ in 0..3 {
                let ready = ready.clone();
                let (release, held) = mpsc::channel();
                gates.push(release);
                workers
                    .submit(move || {
                        let statement = crate::StatementMemory::default();
                        let mut worker = StatementRun::new(1);
                        writer_takes_no_steps(true);
                        let (mut round, host) = worker.begin(&statement, read_ahead()).unwrap();
                        writer_takes_no_steps(false);
                        start_reader(
                            &round,
                            host,
                            Gate {
                                worker: std::thread::current().id(),
                                ready,
                                held,
                            },
                        );
                        assert!(round.take(1).unwrap().is_none());
                        drop(round);
                        worker.wait().unwrap();
                    })
                    .unwrap();
            }
            drop(ready);
            let mut threads = HashSet::new();
            for _ in 0..3 {
                let (worker, io) = all.recv_timeout(TIMEOUT / 2).expect("starved inner lane");
                assert!(threads.insert(worker) && threads.insert(io));
            }
            for gate in gates {
                gate.send(()).unwrap();
            }
            workers.wait();
            for (release, pool) in occupied {
                release.send(()).unwrap();
                pool.wait();
            }
        }
    }

    /// Rule 2 with the lane full: a shared pool thread submits a run's I/O
    /// while the run's only lane is busy. It does not wait for the slot:
    /// the work is queued, the call returns, and the lane task that frees
    /// the slot starts it on that lane.
    #[test]
    fn a_shared_pool_thread_queues_io_on_a_full_lane() {
        let lane = Arc::new(LanePool::new("tidb-tiforth-full-lane-test", 1));
        let (release, held) = mpsc::channel::<()>();
        let (busy, started) = mpsc::channel();
        lane.submit(move || {
            let _ = busy.send(());
            let _ = held.recv();
        })
        .unwrap();
        started
            .recv_timeout(TIMEOUT)
            .expect("the lane's task did not start");
        let queued_before = QUEUED_FROM_POOL.load(Ordering::SeqCst);
        let (ran_on, ran) = mpsc::channel();
        let pool_lane = Arc::clone(&lane);
        // Returns while the lane is still busy: the pool thread did not wait.
        let submitted = worker_pool::submit(move || {
            assert!(worker_pool::on_shared_pool());
            submit_io(&pool_lane, &None, false, move || {
                let _ = ran_on.send(std::thread::current().name().map(str::to_owned));
            })
        });
        assert_eq!(submitted, Ok(()));
        assert!(QUEUED_FROM_POOL.load(Ordering::SeqCst) > queued_before);
        assert!(
            ran.recv_timeout(Duration::from_millis(50)).is_err(),
            "the queued work ran before the slot freed"
        );
        release.send(()).unwrap();
        assert_eq!(
            ran.recv_timeout(TIMEOUT)
                .expect("the queued work never ran")
                .as_deref(),
            Some("tidb-tiforth-full-lane-test")
        );
        lane.wait();
    }

    /// A memory-quota KILL runs its kill callback while the statement's
    /// tracker action lock is held (`CancelOnExceed` under
    /// `ActionSlot::try_action`), on whatever thread crossed the quota. Here
    /// that is a thread that is neither a shared pool thread nor one of the
    /// run's lanes. The run's only lane is busy with a read that charges the
    /// statement when it returns, and that charge waits for the action lock.
    /// So the close in the callback must not wait for a lane slot for the
    /// I/O step it hands off (`Outlet::close` -> `Handoff::submit` ->
    /// repost): the step is queued, and the read's lane starts it once the
    /// read returns. The statement then ends with the quota error, and its
    /// memory returns to 0.
    #[test]
    fn a_quota_kill_does_not_wait_for_the_lane_a_charging_read_holds() {
        // Before the fix this deadlocks, and the stuck threads also block
        // the statement's teardown: run it on its own thread and judge it
        // by a timeout, leaving the threads behind if it hangs.
        let (finished, done) = mpsc::channel();
        std::thread::spawn(move || {
            quota_kill_with_a_charging_read_on_the_only_lane();
            let _ = finished.send(());
        });
        match done.recv_timeout(TIMEOUT + TIMEOUT) {
            Ok(()) => {}
            Err(mpsc::RecvTimeoutError::Timeout) => {
                panic!("hung: the quota KILL waited for the lane under the action lock")
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                panic!("the scenario failed (see its panic above)")
            }
        }
    }

    fn quota_kill_with_a_charging_read_on_the_only_lane() {
        const QUOTA: i64 = 1 << 20;
        let statement = crate::StatementMemory::new(QUOTA, tidb_vardef::OomAction::Cancel, 1);
        let outlet = Arc::new(Outlet::new().on_demand());
        let scope = Arc::new(ReaderScope::new(statement.clone(), outlet.clone()));
        let _subscription = scope.subscribe();
        let lane = Arc::new(LanePool::new("tidb-tiforth-quota-kill-test", 1));
        let _dispatch = HostDispatch::with_io(
            lane.clone(),
            StepScope::capture(false),
            outlet.clone(),
            None,
        );
        // Queued while no writer waits: the gate is closed, so no lane pull
        // yet. The close opens the gate and hands this step to the lane.
        let (queued_ran, queued) = mpsc::channel();
        let missing = outlet.queue_step(
            true,
            false,
            Box::new(move || {
                let _ = queued_ran.send(());
            }),
        );
        assert_eq!(missing, [0, 0]);

        // The lane's one slot: a read that charges the statement once it
        // gets its rows.
        let (rows_ready, rows) = mpsc::channel::<()>();
        let (read_started, started) = mpsc::channel();
        let (read_charged, charged) = mpsc::channel();
        let tracker = Arc::clone(statement.stmt_tracker());
        let read_tracker = Arc::clone(&tracker);
        lane.submit(move || {
            let _ = read_started.send(());
            let _ = rows.recv();
            read_tracker.consume(64 << 10);
            let _ = read_charged.send(());
        })
        .unwrap();
        started
            .recv_timeout(TIMEOUT)
            .expect("the read did not start");

        // Another statement thread crosses the quota: CancelOnExceed kills
        // the statement from inside the action lock.
        let (killer_done, killed) = mpsc::channel();
        let killer_tracker = Arc::clone(&tracker);
        let killer = std::thread::spawn(move || {
            killer_tracker.consume(QUOTA);
            let _ = killer_done.send(());
        });
        // Release the read only once the kill callback has closed the run:
        // it then holds the action lock, so the read's charge waits for it
        // whichever of the two comes first.
        let deadline = Instant::now() + TIMEOUT;
        while !lock(&outlet.state).closed {
            assert!(
                Instant::now() < deadline,
                "the quota KILL never closed the run"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        rows_ready.send(()).unwrap();

        killed
            .recv_timeout(TIMEOUT)
            .expect("the quota KILL waited for the lane under the action lock");
        charged
            .recv_timeout(TIMEOUT)
            .expect("the read's charge never returned");
        queued
            .recv_timeout(TIMEOUT)
            .expect("the handed-off I/O step never ran");
        killer.join().unwrap();
        lane.wait();
        let Err(error) = outlet.take(1) else {
            panic!("the KILL did not fail the writer");
        };
        assert_eq!(
            crate::driver::DriverError::from(error)
                .to_mysql_error()
                .code,
            8175,
            "the quota KILL is the writer's error"
        );
        tracker.consume(-(QUOTA + (64 << 10)));
        assert_eq!(tracker.bytes_consumed(), 0);
        assert_eq!(statement.session_tracker().bytes_consumed(), 0);
    }
}
