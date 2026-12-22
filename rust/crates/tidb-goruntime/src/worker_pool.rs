//! Persistent workers for ready, owned executor batches.
//! Go multiplexes executor goroutines onto reusable runtime threads. This
//! queue likewise keeps CPU workers alive, parking them when no work is ready.
//! Blocking input pipelines run on separate lanes; jobs move their buffers
//! and return ownership at a completion barrier.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type LaneTask = Box<dyn FnOnce() + Send + 'static>;

/// One reusable process-wide lane set. The width is part of the registry key
/// so changing the session concurrency still gets a matching lane set.
struct SharedLanePool {
    sender: std::sync::mpsc::SyncSender<LaneTask>,
    in_use: AtomicBool,
}

#[derive(Hash, PartialEq, Eq)]
struct LanePoolKey {
    name: &'static str,
    workers: usize,
}

fn lane_registry() -> &'static Mutex<HashMap<LanePoolKey, Vec<Arc<SharedLanePool>>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<LanePoolKey, Vec<Arc<SharedLanePool>>>>> =
        OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn shared_lane_pool(name: &'static str, workers: usize) -> Arc<SharedLanePool> {
    let mut registry = lane_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let pools = registry.entry(LanePoolKey { name, workers }).or_default();
    if let Some(pool) = pools.iter().find(|pool| {
        pool.in_use
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }) {
        return Arc::clone(pool);
    }
    let (sender, receiver) = std::sync::mpsc::sync_channel::<LaneTask>(workers);
    let receiver = Arc::new(Mutex::new(receiver));
    for _ in 0..workers {
        let receiver = Arc::clone(&receiver);
        std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || loop {
                let task = receiver
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .recv();
                let Ok(task) = task else { break };
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
            })
            .expect("spawn persistent exec lane");
    }
    let pool = Arc::new(SharedLanePool {
        sender,
        in_use: AtomicBool::new(true),
    });
    pools.push(Arc::clone(&pool));
    pool
}

struct LaneActivity {
    state: Mutex<LaneActivityState>,
    done: Condvar,
}

struct LaneActivityState {
    in_flight: usize,
    closed: bool,
    // Tasks `submit_or_queue` accepted while every slot was in use. A slot
    // that frees takes the first of them (`LaneActivityGuard`).
    pending: VecDeque<LaneTask>,
}

/// A per-executor view of a process-wide registry of reusable lanes for work
/// that may block on external I/O. Go's index-join workers are goroutines
/// reused for every task; idle sets are returned to the registry after Close,
/// while overlapping executors receive separate sets to preserve concurrency.
pub struct LanePool {
    shared: Arc<SharedLanePool>,
    activity: Arc<LaneActivity>,
    width: usize,
}

impl LanePool {
    /// Gets `concurrency` persistent lanes and bounds this executor's
    /// in-flight work to the same count, matching Go's buffered worker
    /// channel. Native workers are created once per concurrently active set
    /// and reused by later executors.
    pub fn new(name: &'static str, concurrency: usize) -> Self {
        let workers = concurrency.max(1);
        let shared = shared_lane_pool(name, workers);
        Self {
            shared,
            activity: Arc::new(LaneActivity {
                state: Mutex::new(LaneActivityState {
                    in_flight: 0,
                    closed: false,
                    pending: VecDeque::new(),
                }),
                done: Condvar::new(),
            }),
            width: workers,
        }
    }

    /// Queues one task for a reusable lane. Admission is bounded per
    /// executor, while idle lane sets are reused across executors.
    ///
    /// This may wait for a slot, so it must not be called from a memory
    /// tracker action ([`enter_memory_action`]): a lane task that charges
    /// memory waits for that action to return. Debug builds panic there;
    /// use [`Self::submit_or_queue`].
    pub fn submit<F>(&self, task: F) -> Result<(), ()>
    where
        F: FnOnce() + Send + 'static,
    {
        debug_assert!(
            !IN_MEMORY_ACTION.get(),
            "LanePool::submit may wait for a lane slot inside a memory tracker action; \
             a lane task that charges memory waits for the action: use submit_or_queue"
        );
        {
            let mut state = self
                .activity
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while state.in_flight >= self.width && !state.closed {
                state = self
                    .activity
                    .done
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if state.closed {
                return Err(());
            }
            state.in_flight += 1;
        }
        start_on_slot(&self.shared.sender, &self.activity, Box::new(task))
    }

    /// [`Self::submit`] for a caller that must not wait for a slot, such as
    /// a thread of the shared CPU pool ([`on_shared_pool`]): with every slot
    /// in use the task is queued, and the next task of this view to finish
    /// starts it on the slot it frees, whichever caller submitted either.
    /// The queued task runs on a lane thread, never under this view's lock.
    /// Returns whether the task was queued; fails only once the view is
    /// closed.
    pub fn submit_or_queue<F>(&self, task: F) -> Result<bool, ()>
    where
        F: FnOnce() + Send + 'static,
    {
        {
            let mut state = self
                .activity
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.closed {
                return Err(());
            }
            if state.in_flight >= self.width {
                state.pending.push_back(Box::new(task));
                return Ok(true);
            }
            state.in_flight += 1;
        }
        start_on_slot(&self.shared.sender, &self.activity, Box::new(task)).map(|()| false)
    }

    /// Waits for every task currently admitted through this executor view.
    /// Unlike `Drop`, this keeps the reusable lane set open for a later
    /// build/restore round.
    pub fn wait(&self) {
        let mut state = self
            .activity
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while state.in_flight != 0 {
            state = self
                .activity
                .done
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// Sends `task` to the lane set on a slot already counted in `in_flight`.
/// The slot is returned when the task ends, unwinding included, or here if
/// the send fails.
fn start_on_slot(
    sender: &std::sync::mpsc::SyncSender<LaneTask>,
    activity: &Arc<LaneActivity>,
    task: LaneTask,
) -> Result<(), ()> {
    let guard = LaneActivityGuard {
        activity: Arc::clone(activity),
        sender: sender.clone(),
    };
    let result = sender.send(Box::new(move || {
        let _guard = guard;
        task();
    }));
    // A failed send drops the task with its guard, which returns the slot
    // (and hands it on to a queued task, whose own send fails the same way).
    result.map_err(|_| ())
}

struct LaneActivityGuard {
    activity: Arc<LaneActivity>,
    sender: std::sync::mpsc::SyncSender<LaneTask>,
}

impl Drop for LaneActivityGuard {
    /// Returns the slot, or hands it to the first queued task. Only the
    /// hand-over happens under the lock: the queued task is sent after it is
    /// released and runs on a lane thread, so a slow task never holds the
    /// view's lock.
    fn drop(&mut self) {
        let next = {
            let mut state = self
                .activity
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let next = if state.closed {
                None
            } else {
                state.pending.pop_front()
            };
            if next.is_none() {
                state.in_flight = state.in_flight.saturating_sub(1);
                self.activity.done.notify_all();
            }
            next
        };
        if let Some(task) = next {
            // The slot stays counted for `task`. The set has a lane per slot
            // and this one is free once this task returns, so the send does
            // not wait for long.
            let _ = start_on_slot(&self.sender, &self.activity, task);
        }
    }
}
impl Drop for LanePool {
    fn drop(&mut self) {
        let mut state = self
            .activity
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed = true;
        // Queued tasks never started and own no slot: drop them unrun,
        // outside the lock.
        let pending = std::mem::take(&mut state.pending);
        self.activity.done.notify_all();
        drop(state);
        drop(pending);
        let mut state = self
            .activity
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while state.in_flight != 0 {
            state = self
                .activity
                .done
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        self.shared.in_use.store(false, Ordering::Release);
    }
}

/// One queued unit of work.
struct Task {
    run: Box<dyn FnOnce() + Send>,
    group: Option<Arc<AtomicBool>>,
}

/// Go's finish channel and worker wait group for one executor on the shared
/// CPU pool. Drop cancels queued work and joins evaluations already running.
/// The result channel is independent: receiving an error does not lose joins.
pub struct TaskGroup {
    pool: Arc<Shared>,
    cancelled: Arc<AtomicBool>,
    completion: Option<std::sync::mpsc::Sender<()>>,
    done: std::sync::mpsc::Receiver<()>,
}

impl TaskGroup {
    /// A task group on the process's shared worker pool.
    pub fn new() -> Self {
        Self::on_pool(Arc::clone(shared()))
    }

    fn on_pool(pool: Arc<Shared>) -> Self {
        let (completion, done) = std::sync::mpsc::channel();
        Self {
            pool,
            cancelled: Arc::new(AtomicBool::new(false)),
            completion: Some(completion),
            done,
        }
    }

    /// Runs `task` on the pool as a member of this group.
    pub fn submit(&self, task: impl FnOnce() + Send + 'static) {
        let completion = self.completion.as_ref().expect("live task group").clone();
        let cancelled = Arc::clone(&self.cancelled);
        enqueue_on(
            &self.pool,
            Task {
                run: Box::new(move || {
                    // This sender is dropped after all task captures, including
                    // on unwind. Channel EOF is the completion barrier.
                    let _completion = completion;
                    if cancelled.load(Ordering::Acquire) {
                        drop(task);
                    } else {
                        task();
                    }
                }),
                group: Some(Arc::clone(&self.cancelled)),
            },
        );
    }
}

impl Drop for TaskGroup {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        // A drained executor has no task holding its identity. Avoid touching
        // the shared queue on this usual close path. Rust's exclusive Drop
        // prevents new submissions after this observation.
        if Arc::strong_count(&self.cancelled) == 1 {
            return;
        }
        let mut cancelled = Vec::new();
        {
            let mut state = self
                .pool
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // Remove only this owner's queued work, preserving other owners'
            // order. A task already popped by a worker retains its join token.
            for _ in 0..state.pending.len() {
                let task = state.pending.pop_front().expect("queued task");
                if task
                    .group
                    .as_ref()
                    .is_some_and(|group| Arc::ptr_eq(group, &self.cancelled))
                {
                    cancelled.push(task);
                } else {
                    state.pending.push_back(task);
                }
            }
        }
        // Captures can own other executors; their Drop may acquire this queue.
        drop(cancelled);
        self.completion.take();
        let _ = self.done.recv();
    }
}

#[derive(Default)]
struct QueueState {
    pending: VecDeque<Task>,
}

#[derive(Default)]
struct Shared {
    queue: Mutex<QueueState>,
    signal: Condvar,
}

static PUBLIC_POOL: OnceLock<Arc<Shared>> = OnceLock::new();

thread_local! {
    // Set on every worker thread of a pool that all statements share.
    static SHARED_POOL_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    // Set while this thread runs a memory tracker action
    // (`enter_memory_action`).
    static IN_MEMORY_ACTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the calling thread as running a memory tracker action until the
/// guard drops (`tidb-memory`'s `ActionSlot::try_action`, which holds the
/// tracker's action lock meanwhile). Such a thread must not wait for a lane
/// slot ([`LanePool::submit`]): the lane task holding the slot may charge
/// memory and so wait for this action.
#[must_use]
pub fn enter_memory_action() -> MemoryActionGuard {
    MemoryActionGuard {
        outer: IN_MEMORY_ACTION.replace(true),
    }
}

/// See [`enter_memory_action`].
pub struct MemoryActionGuard {
    outer: bool,
}

impl Drop for MemoryActionGuard {
    fn drop(&mut self) {
        IN_MEMORY_ACTION.set(self.outer);
    }
}

/// Whether the calling thread is a worker of a CPU pool that all statements
/// share ([`PUBLIC_POOL`]). Such a thread must not block on external I/O:
/// work that may block goes to a lane instead (`LanePool::submit_or_queue`).
/// Lane sets (`LanePool`), owned by one executor at a time, and
/// [`spawn_lane`] threads are not shared pools.
#[must_use]
pub fn on_shared_pool() -> bool {
    SHARED_POOL_WORKER.get()
}

fn shared() -> &'static Arc<Shared> {
    PUBLIC_POOL.get_or_init(|| {
        // Go's GOMAXPROCS: one worker per core. Every task on this pool is
        // compute that runs to completion; a lane that blocks for a query's
        // lifetime (an aggregate partial lane, an index-join task draining
        // TiKV, a lookup batch) is a goroutine in Go and gets its own thread
        // here ([`spawn_lane`]), so a blocked lane never holds a core's
        // worker and the pool never starves behind one.
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .max(2);
        start_public_pool(workers)
    })
}

/// Starts the process pool with one worker. Call only in an isolated test
/// process, before any code uses the pool.
#[cfg(feature = "test-util")]
pub fn start_single_public_worker_for_test() {
    start_public_workers_for_test(1);
}

/// Starts the process pool with `workers` workers. Call only in an isolated
/// test process, before any code uses the pool.
#[cfg(feature = "test-util")]
pub fn start_public_workers_for_test(workers: usize) {
    let mut initialized = false;
    PUBLIC_POOL.get_or_init(|| {
        initialized = true;
        start_public_pool(workers)
    });
    assert!(initialized, "the public pool was already initialized");
}

fn start_public_pool(workers: usize) -> Arc<Shared> {
    let shared = Arc::new(Shared::default());
    for _ in 0..workers {
        let worker_shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("tidb-exec-pool".to_owned())
            .spawn(move || worker_loop(worker_shared))
            .expect("spawn persistent exec pool worker");
    }
    shared
}

fn worker_loop(shared: Arc<Shared>) {
    SHARED_POOL_WORKER.set(true);
    loop {
        let task = {
            let mut state = shared
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if let Some(task) = state.pending.pop_front() {
                    break task;
                }
                state = shared
                    .signal
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };
        (task.run)();
    }
}

/// [`enqueue`] for out-of-crate callers.
pub fn enqueue_public(task: Box<dyn FnOnce() + Send>) {
    enqueue(task);
}

fn enqueue(task: Box<dyn FnOnce() + Send>) {
    enqueue_on(
        shared(),
        Task {
            run: task,
            group: None,
        },
    );
}

fn enqueue_on(shared: &Shared, task: Task) {
    {
        let mut state = shared
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.pending.push_back(task);
    }
    shared.signal.notify_one();
}

/// Runs `task` on one of the pool's persistent workers and blocks until it
/// finishes, returning its result.
pub fn submit<F, R>(task: F) -> R
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let (result_tx, result_rx) = std::sync::mpsc::sync_channel::<R>(1);
    enqueue(Box::new(move || {
        // The receiver is only gone if the submitting thread died; either way
        // the value has nowhere to go.
        let _ = result_tx.send(task());
    }));
    result_rx
        .recv()
        .unwrap_or_else(|_| panic!("exec pool worker dropped the task result"))
}

/// Runs a long-lived lane on a thread of its own and returns a receiver for
/// its result: Go's goroutine for a worker that blocks on a channel or on
/// TiKV for a query's lifetime. Such a lane must not occupy one of the
/// pool's per-core workers, where it would starve the short compute tasks
/// (and deadlock a core-sized pool when the tasks it waits for are queued
/// behind it). A thread costs tens of microseconds, once per lane per query.
pub fn spawn_lane<F, R>(name: &'static str, task: F) -> std::sync::mpsc::Receiver<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let (result_tx, result_rx) = std::sync::mpsc::sync_channel::<R>(1);
    spawn_lane_detached(name, move || {
        // A disconnected receiver means the caller dropped it before joining;
        // the value has nowhere to go either way.
        let _ = result_tx.send(task());
    });
    result_rx
}

/// [`spawn_lane`] for a lane that reports through its own channel.
pub fn spawn_lane_detached<F>(name: &'static str, task: F)
where
    F: FnOnce() + Send + 'static,
{
    // Go's runtime aborts the process when it cannot create a thread
    // (`newosproc`); a lane that cannot start has no other home either.
    std::thread::Builder::new()
        .name(name.to_owned())
        .spawn(task)
        .expect("spawn exec lane thread");
}

/// Submits `task` without blocking and returns a receiver for its result.
/// Unlike [`submit`], the caller may keep working while the task runs.
pub fn spawn<F, R>(task: F) -> std::sync::mpsc::Receiver<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let (result_tx, result_rx) = std::sync::mpsc::sync_channel::<R>(1);
    enqueue(Box::new(move || {
        // A disconnected receiver means the caller dropped it before joining;
        // the value has nowhere to go either way.
        let _ = result_tx.send(task());
    }));
    result_rx
}

/// Whether the persistent pool exists in this process (it always does once
/// initialized; this gate lets callers fall back to a dedicated thread when
/// the pool feature is compiled out).
#[must_use]
pub fn available() -> bool {
    true
}

/// Runs one task per item across at most `concurrency` workers and returns
/// every result in submission order.
pub fn map<I, F, R>(tasks: I, concurrency: usize) -> Vec<R>
where
    I: IntoIterator<Item = F>,
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let all: Vec<F> = tasks.into_iter().collect();
    if all.len() <= 1 || concurrency <= 1 {
        return all.into_iter().map(|task| task()).collect();
    }
    let total = all.len();
    let tasks = Arc::new(Mutex::new(all.into_iter().enumerate()));
    let (result_tx, result_rx) = std::sync::mpsc::channel();
    let mut results: Vec<Option<R>> = Vec::with_capacity(total);
    results.resize_with(total, || None);

    // All input is ready. Each worker claims a whole batch, then computes
    // outside the lock; no worker waits for a producer or result consumer.
    for _ in 0..concurrency.min(total) {
        let tasks = Arc::clone(&tasks);
        let result_tx = result_tx.clone();
        enqueue(Box::new(move || loop {
            let next = tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .next();
            let Some((index, task)) = next else { break };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
            let _ = result_tx.send((index, result));
        }));
    }
    drop(result_tx);

    // Channel EOF joins every admitted worker, including on task panic.
    // Propagate the first panic only after all owned input has been released.
    let mut panic = None;
    for (index, result) in result_rx {
        match result {
            Ok(value) => results[index] = Some(value),
            Err(error) if panic.is_none() => panic = Some(error),
            Err(_) => {}
        }
    }
    if let Some(error) = panic {
        std::panic::resume_unwind(error);
    }
    results
        .into_iter()
        .map(|slot| slot.unwrap_or_else(|| panic!("missing mapped task result")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct QueuedCapture {
        pool: Arc<Shared>,
        dropped: Arc<AtomicBool>,
    }

    impl Drop for QueuedCapture {
        fn drop(&mut self) {
            assert!(
                self.pool.queue.try_lock().is_ok(),
                "capture dropped under queue lock"
            );
            self.dropped.store(true, Ordering::Release);
        }
    }

    #[test]
    fn task_group_cancels_only_its_queued_work_and_releases_captures() {
        // An isolated queue makes cancellation deterministic even when the
        // process pool has idle workers. No worker is needed for retired work.
        let pool = Arc::new(Shared::default());
        let group = TaskGroup::on_pool(Arc::clone(&pool));
        let other = TaskGroup::on_pool(Arc::clone(&pool));
        let dropped = Arc::new(AtomicBool::new(false));
        let capture = QueuedCapture {
            pool: Arc::clone(&pool),
            dropped: Arc::clone(&dropped),
        };
        group.submit(move || {
            drop(capture);
            panic!("cancelled work must not run");
        });
        let (tx, rx) = std::sync::mpsc::channel();
        for i in 0..3 {
            let tx = tx.clone();
            if i == 1 {
                other.submit(move || tx.send(i).unwrap());
            } else {
                enqueue_on(
                    &pool,
                    Task {
                        run: Box::new(move || tx.send(i).unwrap()),
                        group: None,
                    },
                );
            }
        }
        drop(group);
        assert!(dropped.load(Ordering::Acquire));
        let pending = std::mem::take(&mut pool.queue.lock().unwrap().pending);
        assert_eq!(pending.len(), 3);
        for task in pending {
            (task.run)();
        }
        drop(other);
        drop(tx);
        assert_eq!(rx.into_iter().collect::<Vec<_>>(), vec![0, 1, 2]);
    }

    #[test]
    fn task_group_waits_for_running_work_and_unwinding_captures() {
        for panic in [false, true] {
            let pool = Arc::new(Shared::default());
            let group = TaskGroup::on_pool(Arc::clone(&pool));
            let dropped = Arc::new(AtomicBool::new(false));
            let capture = QueuedCapture {
                pool: Arc::clone(&pool),
                dropped: Arc::clone(&dropped),
            };
            let (started, starting) = std::sync::mpsc::channel();
            let (release, released) = std::sync::mpsc::channel();
            group.submit(move || {
                let _capture = capture;
                started.send(()).unwrap();
                released.recv().unwrap();
                assert!(!panic, "task panic");
            });
            let task = pool.queue.lock().unwrap().pending.pop_front().unwrap();
            let worker = std::thread::spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(task.run))
            });
            starting.recv().unwrap();
            let (closing, closing_rx) = std::sync::mpsc::channel();
            let (closed, closed_rx) = std::sync::mpsc::channel();
            let closer = std::thread::spawn(move || {
                closing.send(()).unwrap();
                drop(group);
                closed.send(()).unwrap();
            });
            closing_rx.recv().unwrap();
            let early = closed_rx.recv_timeout(std::time::Duration::from_millis(100));
            release.send(()).unwrap();
            closed_rx.recv().unwrap();
            let captures_released_at_close = dropped.load(Ordering::Acquire);
            assert_eq!(worker.join().unwrap().is_err(), panic);
            closer.join().unwrap();
            assert!(early.is_err(), "close returned before the task completed");
            assert!(captures_released_at_close);
        }
    }

    #[test]
    fn task_group_cancels_work_claimed_but_not_started() {
        let pool = Arc::new(Shared::default());
        let group = TaskGroup::on_pool(Arc::clone(&pool));
        let cancelled = Arc::clone(&group.cancelled);
        let dropped = Arc::new(AtomicBool::new(false));
        let capture = QueuedCapture {
            pool: Arc::clone(&pool),
            dropped: Arc::clone(&dropped),
        };
        group.submit(move || {
            drop(capture);
            panic!("work claimed before close must still check cancellation");
        });
        let task = pool.queue.lock().unwrap().pending.pop_front().unwrap();
        let worker = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !cancelled.load(Ordering::Acquire) {
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            (task.run)();
        });
        drop(group);
        assert!(dropped.load(Ordering::Acquire));
        worker.join().unwrap();
    }

    #[test]
    fn submit_returns_the_task_value() {
        let value = 21 * 2;
        assert_eq!(submit(move || value), 42);
    }

    #[test]
    fn blocking_lane_workers_are_reused_across_handles() {
        // Width one makes the worker identity deterministic. A second handle
        // with the same Go-style lane shape must attach to the existing
        // process worker instead of starting another native thread.
        let (first_tx, first_rx) = std::sync::mpsc::sync_channel(1);
        let first = LanePool::new("tidb-worker-pool-reuse-test", 1);
        first
            .submit(move || first_tx.send(std::thread::current().id()).unwrap())
            .unwrap();
        drop(first);
        let first_id = first_rx.recv().unwrap();

        let (second_tx, second_rx) = std::sync::mpsc::sync_channel(1);
        let second = LanePool::new("tidb-worker-pool-reuse-test", 1);
        second
            .submit(move || second_tx.send(std::thread::current().id()).unwrap())
            .unwrap();
        drop(second);
        assert_eq!(first_id, second_rx.recv().unwrap());
    }

    #[test]
    fn blocking_lane_drop_waits_for_in_flight_work() {
        let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(0);
        let pool = LanePool::new("tidb-worker-pool-close-test", 1);
        pool.submit(move || {
            started_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        })
        .unwrap();
        started_rx.recv().unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            release_tx.send(()).unwrap();
        });
        drop(pool);
        releaser.join().unwrap();
    }

    /// The pool wakes a worker only when one is parked, so a lost wakeup
    /// would strand a task forever. Enqueue from several threads, both while
    /// the pool is idle and while it is saturated, and require every task to
    /// run.
    #[test]
    fn every_task_runs_whether_the_pool_is_idle_or_busy() {
        const PRODUCERS: usize = 4;
        const PER_PRODUCER: usize = 64;
        let (tx, rx) = std::sync::mpsc::channel::<usize>();
        // A first wave while the pool is idle (every worker parked).
        for index in 0..PER_PRODUCER {
            let tx = tx.clone();
            enqueue(Box::new(move || {
                let _ = tx.send(index);
            }));
        }
        // Then waves from several threads at once, on a pool that is still
        // draining the first.
        let threads: Vec<_> = (0..PRODUCERS)
            .map(|producer| {
                let tx = tx.clone();
                std::thread::spawn(move || {
                    for index in 0..PER_PRODUCER {
                        let tx = tx.clone();
                        enqueue(Box::new(move || {
                            let _ = tx.send(producer * PER_PRODUCER + index);
                        }));
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().expect("producer");
        }
        drop(tx);
        let mut seen = 0;
        while rx.recv_timeout(std::time::Duration::from_secs(30)).is_ok() {
            seen += 1;
        }
        assert_eq!(seen, PER_PRODUCER * (PRODUCERS + 1), "every task ran");
    }

    #[test]
    fn map_preserves_submission_order() {
        let inputs: Vec<usize> = (0..32).collect();
        let out = map(
            inputs.iter().map(|&i| {
                move || {
                    // Variable "work" so completion order differs from submission.
                    if i % 3 == 0 {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                    }
                    i * i
                }
            }),
            4,
        );
        assert_eq!(out, inputs.iter().map(|&i| i * i).collect::<Vec<_>>());
    }

    #[test]
    fn shared_arc_state_reaches_the_worker() {
        let data = Arc::new(vec![1u64, 2, 3]);
        let total = map(data.iter().map(|&v| move || v * 10).collect::<Vec<_>>(), 2);
        assert_eq!(total, vec![10, 20, 30]);
    }

    #[test]
    fn owned_buffers_round_trip_through_tasks() {
        let out = map((0..8).map(|i| move || vec![i; 3]), 4);
        assert_eq!(out.len(), 8);
        assert_eq!(out[7], vec![7, 7, 7]);
    }

    fn lane_thread_name() -> String {
        std::thread::current().name().unwrap_or_default().to_owned()
    }

    #[test]
    fn submit_or_queue_queues_on_a_full_view_and_the_freed_slot_starts_it() {
        let lanes = LanePool::new("test-queue-handover", 1);
        let (release, released) = std::sync::mpsc::channel::<()>();
        let (started, starting) = std::sync::mpsc::channel();
        let (ran, runs) = std::sync::mpsc::channel();
        lanes
            .submit(move || {
                started.send(()).unwrap();
                released.recv().unwrap();
            })
            .unwrap();
        starting.recv().unwrap();
        // Every slot is in use: the task is queued, and the call returns
        // without waiting for one.
        let queued_ran = ran.clone();
        assert!(lanes
            .submit_or_queue(move || queued_ran.send(lane_thread_name()).unwrap())
            .unwrap());
        assert_eq!(lanes.activity.state.lock().unwrap().pending.len(), 1);
        assert!(runs
            .recv_timeout(std::time::Duration::from_millis(50))
            .is_err());
        // The slot that frees starts it, on a lane thread.
        release.send(()).unwrap();
        assert_eq!(runs.recv().unwrap(), "test-queue-handover");
        lanes.wait();
        let state = lanes.activity.state.lock().unwrap();
        assert_eq!((state.in_flight, state.pending.len()), (0, 0));
    }

    #[test]
    fn a_queued_task_runs_outside_the_view_lock() {
        // The queued task submits again: under the view's lock it would
        // deadlock, and a slow queued task would hold every submitter.
        let lanes = Arc::new(LanePool::new("test-queue-unlocked", 1));
        let (release, released) = std::sync::mpsc::channel::<()>();
        let (done, finished) = std::sync::mpsc::channel();
        lanes.submit(move || released.recv().unwrap()).unwrap();
        let inner = Arc::clone(&lanes);
        lanes
            .submit_or_queue(move || {
                assert!(
                    inner.activity.state.try_lock().is_ok(),
                    "ran under the view lock"
                );
                let done = done.clone();
                inner
                    .submit_or_queue(move || done.send(()).unwrap())
                    .unwrap();
            })
            .unwrap();
        release.send(()).unwrap();
        finished
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the task queued by a queued task ran");
        lanes.wait();
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "inside a memory tracker action")]
    fn a_blocking_submit_inside_a_memory_action_panics_in_debug_builds() {
        let lanes = LanePool::new("test-memory-action", 1);
        let _action = enter_memory_action();
        let _ = lanes.submit(|| {});
    }

    #[test]
    fn submit_or_queue_is_allowed_inside_a_memory_action_and_the_mark_nests() {
        let lanes = LanePool::new("test-memory-action-queue", 1);
        {
            let _outer = enter_memory_action();
            {
                let _inner = enter_memory_action();
            }
            // The inner guard restores the outer mark, not a cleared one.
            assert!(IN_MEMORY_ACTION.get());
            let (ran, runs) = std::sync::mpsc::channel();
            assert!(!lanes
                .submit_or_queue(move || ran.send(()).unwrap())
                .unwrap());
            runs.recv().unwrap();
        }
        assert!(!IN_MEMORY_ACTION.get());
        lanes.submit(|| {}).unwrap();
        lanes.wait();
    }

    #[test]
    fn closing_a_view_drops_queued_tasks_unrun() {
        struct Dropped(Arc<AtomicBool>);
        impl Drop for Dropped {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let lanes = LanePool::new("test-queue-close", 1);
        let (release, released) = std::sync::mpsc::channel::<()>();
        lanes.submit(move || released.recv().unwrap()).unwrap();
        let dropped = Arc::new(AtomicBool::new(false));
        let capture = Dropped(Arc::clone(&dropped));
        lanes
            .submit_or_queue(move || {
                let _capture = capture;
                panic!("a queued task of a closed view must not run");
            })
            .unwrap();
        let activity = Arc::clone(&lanes.activity);
        let closer = std::thread::spawn(move || drop(lanes));
        // Close drops the queued task while the running one still holds
        // its slot.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !dropped.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "queued capture kept after close"
            );
            std::thread::yield_now();
        }
        assert!(activity.state.lock().unwrap().closed);
        release.send(()).unwrap();
        closer.join().unwrap();
        assert_eq!(activity.state.lock().unwrap().in_flight, 0);
    }

    #[test]
    fn only_public_pool_workers_are_marked_shared() {
        assert!(!on_shared_pool(), "a test thread is not a pool worker");
        assert!(submit(on_shared_pool), "a public pool worker is marked");
        let lanes = LanePool::new("test-not-shared", 1);
        let (tx, rx) = std::sync::mpsc::channel();
        lanes
            .submit(move || tx.send(on_shared_pool()).unwrap())
            .unwrap();
        assert!(!rx.recv().unwrap(), "a lane is not a shared pool");
        assert!(!spawn_lane("test-not-shared-lane", on_shared_pool)
            .recv()
            .unwrap());
    }
}
