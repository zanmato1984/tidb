//! Drive actual BP task groups through host-supplied CPU and I/O dispatch.
//!
//! The host owns its thread-pool driver: this is TiForth's former
//! `tiforth_pipeline::dispatch` driver, moved here unchanged. Its wake slot,
//! group notification, awaiter interpretation and BP group copy are local
//! copies of the TiForth `cpu` and crate-private helpers it used.

use std::future::{poll_fn, Future};
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::pin::{pin, Pin};
use std::sync::{Arc, Mutex, Weak};
use std::task::{Poll, Waker};
use std::time::{Duration, Instant};

use broken_pipeline::{
    compile, Pipeline, PipelineExec, PipelineTypes, Pipelinexe, SharedAwaiter, SharedSourceOp,
    TaskContext, TaskGroup, TaskHintType, TaskId, TaskStatus,
};

#[derive(Default)]
struct WakeSlot(Mutex<Option<Waker>>);

impl WakeSlot {
    fn notifier(self: &Arc<Self>) -> GroupNotify {
        GroupNotify(Arc::downgrade(self))
    }

    fn register(&self, waker: &Waker) {
        let new = waker.clone();
        let previous = self.0.lock().unwrap().replace(new);
        drop(previous);
    }

    fn notify(&self) {
        let waker = self.0.lock().unwrap().take();
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

/// A coalescing wakeup for this run only. Not readiness, a callback entry,
/// or an owner of the host waker. Late notifications after drop are harmless.
#[derive(Clone)]
pub(super) struct GroupNotify(Weak<WakeSlot>);

impl GroupNotify {
    pub(super) fn notify(&self) {
        if let Some(slot) = self.0.upgrade() {
            slot.notify();
        }
    }
}

/// The host's interpretation of the awaiters produced by its BP task context.
pub(super) trait GroupWait<E> {
    /// Subscribe once per Blocked result. Also notify if already ready. Never
    /// re-enter a BP callback from a notification.
    fn watch(&self, wait: &SharedAwaiter, notify: GroupNotify) -> Result<(), E>;

    /// Check the BP awaiter's durable readiness on a subsequent poll.
    fn is_ready(&self, wait: &SharedAwaiter) -> Result<bool, E>;
}

// BP lends its compiled groups and derives Clone with a T: Clone bound.
// Only the task and continuation handles need to be cloned here, not the
// caller's PipelineTypes or its data.
fn owned_group<T: PipelineTypes>(group: &TaskGroup<T>) -> TaskGroup<T> {
    let task = group.task().clone();
    match group.continuation() {
        Some(cont) => {
            TaskGroup::with_continuation(group.name(), task, group.num_tasks(), cont.clone())
        }
        None => TaskGroup::new(group.name(), task, group.num_tasks()),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum DispatchError<E> {
    Callback(E),
    Cancelled,
    Panicked,
}

/// Successful completion of data work feeding the indicated backend scope.
// TiDB's host keeps the default `data_finished`, which ignores the scope.
#[allow(dead_code)]
pub(super) enum DataFinished<'a, T: PipelineTypes> {
    Sources(&'a Pipelinexe<T>),
    Sink(&'a PipelineExec<T>),
}

/// The host schedules BP work on its own execution lanes
/// and interprets the awaiters from its original statement's task context.
pub(super) trait DispatchHost<T: PipelineTypes>: GroupWait<T::Error> + Sync {
    /// Submit a unit of work. Return its BP status after invocation, or the host error
    /// if admission fails. Drop may withdraw queued work. An invocation that
    /// starts concurrently with terminal failure retains its statement owner
    /// until it returns. The driver prevents later queued steps from entering
    /// BP callbacks. A task or continuation starts on its BP hint lane.
    /// Yield moves its next invocation to I/O. Continue or a ready
    /// awaiter restores the hinted lane.
    fn dispatch(
        &self,
        lane: TaskHintType,
        step: impl FnOnce() -> TaskStatus + Send + 'static,
    ) -> impl Future<Output = Result<TaskStatus, T::Error>> + Send;

    /// Optionally signal successful feed completion to a service backend that
    /// would otherwise remain parked. The host owns this signal and its
    /// operator-specific meaning. Completion still requires the backend to
    /// return Finished, including any continuation.
    fn data_finished(&self, _scope: DataFinished<'_, T>) -> Result<(), T::Error> {
        Ok(())
    }

    /// The run may now run `count` more steps at the same time: a task
    /// group's tasks, a backend group's included, while their steps run.
    fn enter_tasks(&self, _count: usize) {}

    /// Those tasks have ended, or their run stopped.
    fn leave_tasks(&self, _count: usize) {}

    /// On terminal failure, ask the host to stop outstanding statement
    /// operations while already entered callbacks leave their lanes. Called
    /// once by the run; the host retains ownership of the cancellation cause.
    /// This hook must return promptly so the host can continue polling.
    fn stop_requested(&self) {}
}

/// Run a pipeline with its compiled source, sink and data groups. The host
/// owns statement cancellation and can wake the run after recording its
/// terminal cause. A successful run returns the sink's implicit source.
#[derive(Default)]
pub(super) struct PipelineRun {
    wake: Arc<WakeSlot>,
    cpu_slice: Option<CpuSlice>,
}

#[derive(Clone, Copy)]
struct CpuSlice {
    steps: NonZeroUsize,
    duration: Duration,
}

impl CpuSlice {
    fn run(self, mut step: impl FnMut() -> TaskStatus) -> TaskStatus {
        let start = Instant::now();
        let mut status = step();
        for _ in 1..self.steps.get() {
            if !matches!(status, TaskStatus::Continue) || start.elapsed() >= self.duration {
                break;
            }
            status = step();
        }
        status
    }
}

impl PipelineRun {
    /// Allow a CPU worker to run consecutive ready steps within this dispatch.
    /// The host admits one job for the slice. The driver checks cancellation
    /// before each BP callback. The worker returns after either limit. The time limit is
    /// checked between callbacks, so the last callback may extend beyond it.
    /// Yield and Blocked immediately return control to the normal scheduler.
    /// The default driver submits one step at a time.
    // Unused by TiDB, which runs the default one-step dispatch.
    #[allow(dead_code)]
    pub(super) fn with_cpu_time_slice(steps: NonZeroUsize, duration: Duration) -> Self {
        Self {
            cpu_slice: Some(CpuSlice { steps, duration }),
            ..Self::default()
        }
    }

    pub(super) fn notifier(&self) -> GroupNotify {
        self.wake.notifier()
    }

    /// Compile the bound pipeline once and run its actual BP obligations.
    /// This driver schedules the sink backend once alongside the entire
    /// feed, and source backends alongside their compiled stage's preparation
    /// and data. That scope accommodates both finite work and services
    /// that finish after a host signal.
    /// Source preparations precede data. Sink frontend groups follow all
    /// successful feed and backend work. A dependent sink source becomes
    /// available only when every required task and continuation finishes.
    ///
    /// Backend readiness before a data callback depends on the operator's
    /// own frontend or BP waits. Callbacks share the supplied statement
    /// context, including its original resumer and awaiter factories. The
    /// host stops external operations through its statement state on
    /// cancellation. On error the driver stops admitting callbacks and
    /// awaits ones already running. Dropping
    /// this future also closes callback admission, without waiting.
    pub(super) async fn run<T, H, C>(
        self,
        pipeline: &Pipeline<T>,
        dop: usize,
        context: Arc<TaskContext<T>>,
        host: &H,
        check_active: C,
    ) -> Result<Option<SharedSourceOp<T>>, DispatchError<T::Error>>
    where
        T: PipelineTypes + 'static,
        T::Error: Send + 'static,
        H: DispatchHost<T>,
        C: Fn() -> Result<(), T::Error> + Send + Sync + 'static,
    {
        let notify = self.notifier();
        let control = Arc::new(Control {
            state: Mutex::new(RunState::default()),
            check_active,
            notify,
        });
        let driver = Driver {
            cpu_slice: self.cpu_slice,
            host,
            context,
            control: Arc::clone(&control),
        };
        let mut work = pin!(async {
            let compiled = compile(pipeline, dop);
            let sink = compiled.sink();
            let feed = async {
                for stage in compiled.pipelinexes() {
                    driver.stage(stage).await?;
                }
                if sink.backend.is_some() {
                    driver.signal(DataFinished::Sink(&compiled))?;
                }
                Ok(())
            };
            driver
                .with_backends(sink.backend.iter().map(owned_group), feed)
                .await?;
            for group in &sink.frontend {
                driver.group(group).await?;
            }
            Ok(())
        });

        let _stop_on_drop = StopOnDrop(&control.state);
        let mut stop_requested = false;
        poll_fn(|cx| {
            self.wake.register(cx.waker());
            if !control.stopped() {
                match call(&control.check_active) {
                    Err(error) => control.stop(Some(error)),
                    Ok(()) => match caught(|| work.as_mut().poll(cx)) {
                        Err(error) | Ok(Poll::Ready(Err(error))) => control.stop(Some(error)),
                        Ok(Poll::Ready(Ok(()))) if !control.stopped() => {
                            match call(&control.check_active) {
                                Ok(()) => return Poll::Ready(Ok(())),
                                Err(error) => control.stop(Some(error)),
                            }
                        }
                        _ => {}
                    },
                }
            }
            // A worker that stops after this check wakes the driver for
            // another poll. Only read the terminal result after notifying
            // the host, including when the last callback has already left.
            if !control.stopped() {
                return Poll::Pending;
            }
            if !stop_requested {
                stop_requested = true;
                if let Err(error) = caught(|| host.stop_requested()) {
                    control.stop(Some(error));
                }
            }
            match control.failure() {
                Some(DispatchError::Cancelled) => {
                    let error = call(&control.check_active)
                        .err()
                        .unwrap_or(DispatchError::Cancelled);
                    Poll::Ready(Err(error))
                }
                Some(error) => Poll::Ready(Err(error)),
                None => Poll::Pending,
            }
        })
        .await?;

        Ok(pipeline.sink().implicit_source())
    }
}

struct Driver<'a, T: PipelineTypes, H, C> {
    cpu_slice: Option<CpuSlice>,
    host: &'a H,
    context: Arc<TaskContext<T>>,
    control: Arc<Control<T::Error, C>>,
}

impl<T, H, C> Driver<'_, T, H, C>
where
    T: PipelineTypes + 'static,
    T::Error: Send + 'static,
    H: DispatchHost<T>,
    C: Fn() -> Result<(), T::Error> + Send + Sync + 'static,
{
    async fn stage(&self, stage: &Pipelinexe<T>) -> Result<(), DispatchError<T::Error>> {
        let mut preparations = Vec::new();
        let mut backends = Vec::new();
        for source in stage.source_execs() {
            preparations.extend(source.frontend);
            backends.extend(source.backend);
        }
        let has_backend = !backends.is_empty();
        let foreground = async {
            for group in &preparations {
                self.group(group).await?;
            }
            self.group(&stage.pipe_exec().task_group()).await?;
            if has_backend {
                self.signal(DataFinished::Sources(stage))?;
            }
            Ok(())
        };
        self.with_backends(backends, foreground).await
    }

    fn signal(&self, scope: DataFinished<'_, T>) -> Result<(), DispatchError<T::Error>> {
        if !self.control.stopped() {
            (self.control.check_active)().map_err(DispatchError::Callback)?;
            self.host
                .data_finished(scope)
                .map_err(DispatchError::Callback)?;
        }
        Ok(())
    }

    async fn with_backends(
        &self,
        backends: impl IntoIterator<Item = TaskGroup<T>>,
        foreground: impl Future<Output = Result<(), DispatchError<T::Error>>>,
    ) -> Result<(), DispatchError<T::Error>> {
        let mut backends: Vec<_> = backends
            .into_iter()
            .map(|group| Some(Box::pin(async move { self.group(&group).await })))
            .collect();
        // The foreground runs beside the backend groups: count it while
        // they run, also before its first step.
        let mut beside = (!backends.is_empty()).then(|| Tasks::<T, H>::enter(self.host, 1));
        let mut foreground = pin!(foreground);
        let mut fed = false;
        poll_fn(|cx| {
            for backend in &mut backends {
                if let Some(run) = backend {
                    if let Poll::Ready(result) = run.as_mut().poll(cx) {
                        result?;
                        *backend = None;
                    }
                }
            }
            if backends.iter().all(Option::is_none) {
                beside = None;
            }
            if !fed {
                if let Poll::Ready(result) = foreground.as_mut().poll(cx) {
                    result?;
                    fed = true;
                }
            }
            if fed && backends.iter().all(Option::is_none) {
                Poll::Ready(Ok(()))
            } else {
                Poll::Pending
            }
        })
        .await
    }

    // Boxed so the run's future type stays shallow enough to prove `Send`.
    fn group<'a>(
        &'a self,
        group: &'a TaskGroup<T>,
    ) -> Pin<Box<dyn Future<Output = Result<(), DispatchError<T::Error>>> + Send + 'a>> {
        Box::pin(self.group_steps(group))
    }

    async fn group_steps(&self, group: &TaskGroup<T>) -> Result<(), DispatchError<T::Error>> {
        let task = Arc::new(group.task().clone());
        self.steps(group.num_tasks(), task.hint().kind, |id| {
            let task = Arc::clone(&task);
            move |ctx| task.run(ctx, id)
        })
        .await?;
        if let Some(continuation) = group.continuation() {
            let continuation = Arc::new(continuation.clone());
            self.steps(1, continuation.hint().kind, |_| {
                let continuation = Arc::clone(&continuation);
                move |ctx| continuation.run(ctx)
            })
            .await?;
        }
        Ok(())
    }

    async fn steps<S>(
        &self,
        count: usize,
        hint: TaskHintType,
        make_step: impl Fn(TaskId) -> S,
    ) -> Result<(), DispatchError<T::Error>>
    where
        S: Fn(&TaskContext<T>) -> Result<TaskStatus, T::Error> + Send + 'static,
    {
        let _tasks = Tasks::<T, H>::enter(self.host, count);
        let mut slots: Vec<_> = (0..count).map(|_| Slot::Ready(hint)).collect();
        let mut remaining = count;
        poll_fn(|cx| {
            for (id, slot) in slots.iter_mut().enumerate() {
                if self.control.stopped() {
                    return Poll::Pending;
                }
                let lane = match slot {
                    Slot::Ready(lane) => Some(*lane),
                    Slot::Blocked(awaiter) => call(|| self.host.is_ready(awaiter))?.then_some(hint),
                    Slot::Running(_) | Slot::Finished => None,
                };
                if let Some(lane) = lane {
                    let context = Arc::clone(&self.context);
                    let control = Arc::clone(&self.control);
                    let step = make_step(id);
                    let slice = match (hint, lane) {
                        (TaskHintType::Cpu, TaskHintType::Cpu) => self.cpu_slice,
                        _ => None,
                    };
                    *slot = Slot::Running(Box::pin(self.host.dispatch(lane, move || {
                        // Each callback enters the same admission, cancellation and panic boundary.
                        let invoke = || control.invoke(|| step(&context));
                        match slice {
                            Some(slice) => slice.run(invoke),
                            None => invoke(),
                        }
                    })));
                }
                let Slot::Running(run) = slot else { continue };
                let Poll::Ready(result) = run.as_mut().poll(cx) else {
                    continue;
                };
                *slot = match result.map_err(DispatchError::Callback)? {
                    TaskStatus::Continue => Slot::Ready(hint),
                    TaskStatus::Yield => Slot::Ready(TaskHintType::Io),
                    TaskStatus::Blocked(awaiter) => {
                        self.host
                            .watch(&awaiter, self.control.notify.clone())
                            .map_err(DispatchError::Callback)?;
                        Slot::Blocked(awaiter)
                    }
                    TaskStatus::Finished => {
                        remaining -= 1;
                        Slot::Finished
                    }
                    TaskStatus::Cancelled => {
                        self.control.stop(None);
                        return Poll::Pending;
                    }
                };
                if matches!(slot, Slot::Ready(_)) {
                    cx.waker().wake_by_ref();
                }
            }
            if remaining == 0 {
                Poll::Ready(Ok(()))
            } else {
                Poll::Pending
            }
        })
        .await
    }
}

/// Tasks counted with the host (`DispatchHost::enter_tasks`) until dropped.
struct Tasks<'a, T: PipelineTypes, H: DispatchHost<T>>(&'a H, usize, PhantomData<fn() -> T>);

impl<'a, T: PipelineTypes, H: DispatchHost<T>> Tasks<'a, T, H> {
    fn enter(host: &'a H, count: usize) -> Self {
        host.enter_tasks(count);
        Self(host, count, PhantomData)
    }
}

impl<T: PipelineTypes, H: DispatchHost<T>> Drop for Tasks<'_, T, H> {
    fn drop(&mut self) {
        self.0.leave_tasks(self.1);
    }
}

enum Slot<F> {
    Ready(TaskHintType),
    Running(Pin<Box<F>>),
    Blocked(SharedAwaiter),
    Finished,
}

struct RunState<E> {
    stopped: bool,
    running: usize,
    error: Option<DispatchError<E>>,
}

impl<E> Default for RunState<E> {
    fn default() -> Self {
        Self {
            stopped: false,
            running: 0,
            error: None,
        }
    }
}

struct StopOnDrop<'a, E>(&'a Mutex<RunState<E>>);

impl<E> Drop for StopOnDrop<'_, E> {
    fn drop(&mut self) {
        self.0.lock().unwrap().stopped = true;
    }
}

struct Control<E, C> {
    state: Mutex<RunState<E>>,
    check_active: C,
    notify: GroupNotify,
}

impl<E, C: Fn() -> Result<(), E>> Control<E, C> {
    fn stopped(&self) -> bool {
        self.state.lock().unwrap().stopped
    }

    fn stop(&self, error: Option<DispatchError<E>>) {
        {
            let mut state = self.state.lock().unwrap();
            state.stopped = true;
            if state.error.is_none() {
                state.error = error;
            }
        }
        self.notify.notify();
    }

    fn failure(&self) -> Option<DispatchError<E>> {
        let mut state = self.state.lock().unwrap();
        (state.stopped && state.running == 0)
            .then(|| state.error.take().unwrap_or(DispatchError::Cancelled))
    }

    fn invoke(&self, step: impl FnOnce() -> Result<TaskStatus, E>) -> TaskStatus {
        {
            let mut state = self.state.lock().unwrap();
            if state.stopped {
                return TaskStatus::Cancelled;
            }
            state.running += 1;
        }
        let result = call(|| {
            (self.check_active)()?;
            step()
        });
        let (status, wake) = {
            let mut state = self.state.lock().unwrap();
            state.running -= 1;
            let status = match result {
                Err(error) => {
                    state.stopped = true;
                    if state.error.is_none() {
                        state.error = Some(error);
                    }
                    TaskStatus::Cancelled
                }
                Ok(TaskStatus::Cancelled) => {
                    state.stopped = true;
                    TaskStatus::Cancelled
                }
                Ok(status) => status,
            };
            (status, state.stopped)
        };
        if wake {
            self.notify.notify();
        }
        status
    }
}

fn call<R, E>(f: impl FnOnce() -> Result<R, E>) -> Result<R, DispatchError<E>> {
    caught(f)?.map_err(DispatchError::Callback)
}

fn caught<R, E>(f: impl FnOnce() -> R) -> Result<R, DispatchError<E>> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|_| DispatchError::Panicked)
}
