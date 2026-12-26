//! Ordinary (non-cursor) SELECT: one BP group on TiDB's ready-task pool.
//! Each data task is polled independently. Synchronous range reads use TiDB
//! I/O workers. A full outlet parks the publishers until there is capacity.

macro_rules! eprintln {
    ($($arg:tt)*) => { super::row_executor_trace::log_adapter(format_args!($($arg)*)) };
}
use super::*;

/// Whether a run opened now goes without the adapter's driver lines: it is
/// outside a host parity subject and `TIFORTH_EXPERIMENT_SQL_ROUTE_TRACE` is
/// not on, so `row_executor_trace::log_adapter` would write none of them.
/// Such a run (its outlet, its HashJoin) is quiet and formats none.
fn untraced() -> bool {
    !(super::row_executor_trace::enabled() || super::row_executor_trace::route_trace())
}
use futures::channel::oneshot;
use futures::future::{poll_fn, BoxFuture, FutureExt};
use futures::task::{waker_ref, ArcWake};
use std::collections::VecDeque;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::{mpsc, Condvar, Mutex, MutexGuard};
use std::task::{Context, Poll, Waker};
use tidb_cpuprofile::labels;
use tidb_executor_internal_exec::ruv2::{
    add_ruv2_executor_metric_cached, calc_cell_count, Ruv2NextCache,
};
use tidb_goruntime::worker_pool::{self, LanePool};
#[path = "tiforth_sql_push_stages.rs"]
mod stages;
use stages::{PushProgress, StageCounts};
#[path = "tiforth_partition_window.rs"]
pub(in crate::driver::physical_builder) mod partition_window;
#[path = "tiforth_pipeline_run.rs"]
mod pipeline_run;
#[path = "tiforth_sql_window.rs"]
pub(in crate::driver::physical_builder) mod window;
use pipeline_run::GroupNotify;
#[path = "tiforth_sql_run.rs"]
pub(in crate::driver::physical_builder) mod host_run;

/// Test probe, on for the current thread: counts deliveries whose `take`
/// still counted its demand after releasing the outlet.
#[cfg(test)]
mod delivery_probe {
    use super::{lock, Outlet};
    use std::cell::Cell;

    thread_local! {
        pub(super) static ON: Cell<bool> = const { Cell::new(false) };
        pub(super) static WITH_DEMAND: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn check(outlet: &Outlet) {
        if ON.get()
            && lock(&outlet.state)
                .help
                .as_ref()
                .is_some_and(|help| help.waiting > 0)
        {
            WITH_DEMAND.set(WITH_DEMAND.get() + 1);
        }
    }
}

/// Test probe (host parity meters): the window route's kept reads
/// (`Source::read_kept`), on whichever thread reads, while started: for
/// each, whether its window had passthrough columns, the bytes charged for
/// it at `WINDOW_KEPT_READ` (0 when none are) and the read Chunk's
/// `memory_usage()`; and the most bytes charged at that site at once.
#[cfg(test)]
pub(crate) mod kept_read_probe {
    use std::sync::{Mutex, PoisonError};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct KeptRead {
        pub(crate) passthrough: bool,
        pub(crate) charged: usize,
        pub(crate) read_bytes: usize,
    }

    #[derive(Clone, Debug, Default)]
    pub(crate) struct KeptReads {
        /// Oldest first.
        pub(crate) reads: Vec<KeptRead>,
        /// Charged at `WINDOW_KEPT_READ` now: 0 once every kept read's
        /// result chunk dropped.
        pub(crate) live: usize,
        pub(crate) max_live: usize,
    }

    static PROBE: Mutex<Option<KeptReads>> = Mutex::new(None);

    fn with<R>(f: impl FnOnce(&mut Option<KeptReads>) -> R) -> R {
        f(&mut PROBE.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Records the kept reads of the statements run from here.
    pub(crate) fn start() {
        with(|probe| *probe = Some(KeptReads::default()));
    }

    /// Stops recording; what was recorded.
    pub(crate) fn take() -> KeptReads {
        with(Option::take).unwrap_or_default()
    }

    /// A kept read's charge, released with its result chunk.
    pub(crate) struct Held(usize);

    impl Drop for Held {
        fn drop(&mut self) {
            with(|probe| {
                if let Some(probe) = probe {
                    probe.live = probe.live.saturating_sub(self.0);
                }
            });
        }
    }

    pub(super) fn kept(passthrough: bool, charged: usize, read_bytes: usize) -> Option<Held> {
        with(|probe| {
            let probe = probe.as_mut()?;
            probe.reads.push(KeptRead {
                passthrough,
                charged,
                read_bytes,
            });
            probe.live += charged;
            probe.max_live = probe.max_live.max(probe.live);
            Some(Held(charged))
        })
    }
}

/// Test hook: runs once, on the writer's thread, after a Next wrote rows
/// and before it checks the statement.
#[cfg(test)]
mod after_write {
    use std::cell::RefCell;

    thread_local! {
        pub(super) static HOOK: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    }

    pub(super) fn run() {
        if let Some(hook) = HOOK.with_borrow_mut(Option::take) {
            hook();
        }
    }
}

// Test hook: the host pool jobs a run submitted (lane pulls and producer
// polls) and the producer polls run outside a waiting loop.
#[cfg(test)]
mod test_jobs {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    pub(super) struct Jobs {
        pub(super) pool_jobs: AtomicUsize,
        pub(super) pool_polls: AtomicUsize,
        // Steps and reads the waiting thread ran inside its producer poll.
        pub(super) inline_steps: AtomicUsize,
        // Steps and reads queued for a lane, the pool or a waiting thread.
        pub(super) queued_steps: AtomicUsize,
        // Every step and read is queued, as without inline steps.
        pub(super) no_inline: std::sync::atomic::AtomicBool,
        // No lane or pool pull is submitted: the waiting thread runs every
        // queued step (`tiforth_sql_run::run_steps_on_writer`).
        pub(super) writer_only: std::sync::atomic::AtomicBool,
        // Producer polls a pool thread ran after its own pool job instead
        // of queuing them (`HostTask::carry`).
        pub(super) carried_polls: AtomicUsize,
        // Every producer wake that needs the pool queues a pool job, as
        // before polls were carried.
        pub(super) no_carry: std::sync::atomic::AtomicBool,
        // A waiting `take` has seen the run finished or closed.
        pub(super) saw_end: std::sync::atomic::AtomicBool,
        // Runs on a lane thread (true: I/O) after a pulled step returned and
        // before it is counted done.
        pub(super) before_step_done:
            std::sync::Mutex<Option<std::sync::Arc<dyn Fn(bool) + Send + Sync>>>,
    }

    impl Jobs {
        pub(super) fn pool_job(&self) {
            self.pool_jobs.fetch_add(1, Ordering::SeqCst);
        }

        pub(super) fn pool_poll(&self) {
            self.pool_polls.fetch_add(1, Ordering::SeqCst);
        }

        pub(super) fn inline_step(&self) {
            self.inline_steps.fetch_add(1, Ordering::SeqCst);
        }

        pub(super) fn carried_poll(&self) {
            self.carried_polls.fetch_add(1, Ordering::SeqCst);
        }

        pub(super) fn queued_step(&self) {
            self.queued_steps.fetch_add(1, Ordering::SeqCst);
        }

        pub(super) fn before_step_done(&self, io: bool) {
            let hook = super::lock(&self.before_step_done).clone();
            if let Some(hook) = hook {
                hook(io);
            }
        }
    }
}

#[cfg(test)]
#[path = "tiforth_sql_push_tests.rs"]
pub(in crate::driver::physical_builder) mod tests;

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn check(statement: &crate::StatementMemory) -> Result<(), ExecError> {
    statement
        .check()
        .map_err(|e| ExecError::Mysql(e.to_mysql_error()))
}

// Unlike a newly spawned goroutine, a persistent worker already has its own
// labels. Restore them even if a synchronous native read unwinds.
fn with_worker_labels<T>(wanted: Option<&labels::LabelSet>, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<labels::LabelSet>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if labels::goroutine_labels() != self.0 {
                labels::set_goroutine_labels(self.0.take());
            }
        }
    }
    let previous = labels::goroutine_labels();
    let restore = Restore(previous);
    if restore.0.as_ref() != wanted {
        labels::set_goroutine_labels(wanted.cloned());
    }
    run()
}

fn with_producer_labels<F: Future + Send + 'static>(future: F) -> BoxFuture<'static, F::Output> {
    // Also clear an unrelated worker digest for a statement without labels.
    let statement_labels = labels::goroutine_labels();
    let mut future = Box::pin(future);
    poll_fn(move |cx| with_worker_labels(statement_labels.as_ref(), || future.as_mut().poll(cx)))
        .boxed()
}

type Page = Arc<RecordBatch>;
type OutputPage = Arc<RetainedSqlPage>;

#[derive(Default)]
struct OutletState {
    page: Option<OutputPage>,
    // The writer has taken this page (freeing sink capacity) and still
    // needs its rows starting at this offset.
    remainder: Option<(OutputPage, usize)>,
    // A filled outlet (`Outlet::filled`) holds its accepted pages here,
    // oldest first, instead of in `page`. The writer takes up to `fill` rows
    // across these pages; a publisher waits unless the writer waits for more
    // rows than are queued.
    fill: usize,
    // A window route's filled outlet (`Outlet::per_read`): the rows of each
    // native window result chunk not yet delivered, oldest first. A Next
    // takes exactly the oldest one's rows, whatever its parent asks for,
    // as the native window returns one result chunk per Next. A chunk's
    // rows are known only once its read ran (`Outlet::result_rows`), so
    // the writer reads them again under this lock on every turn.
    per_read: Option<VecDeque<usize>>,
    // A window route's reads ended (`Outlet::reads_ended`): no read follows
    // the last result chunk, whose Next then waits for none.
    reads_ended: bool,
    queue: VecDeque<OutputPage>,
    // The queued rows the writer has not taken. The first page's rows
    // before `queue_taken` are already taken.
    queued_rows: usize,
    queue_taken: usize,
    // The rows the waiting writer of a filled outlet needs: a publication
    // that reaches them wakes it, one that does not leaves it waiting.
    wanted: usize,
    accepted: usize,
    blocked: Vec<Waker>,
    // Indices into the stable list of publishers on the first held page.
    #[cfg(test)]
    first_page_yields: std::collections::BTreeSet<usize>,
    #[cfg(test)]
    retired_producers: usize,
    // Whether each retirement ran in the trace subject, and where.
    #[cfg(test)]
    retired_in_subject: Vec<(bool, std::thread::ThreadId)>,
    parked: bool,
    needs_pool_probe: bool,
    closed: bool,
    finished: bool,
    // A producer failure stops further reads and publications. The writer
    // can drain accepted pages while the group joins all tasks and reads.
    error: Option<Arc<ExecError>>,
    killed_pages: Option<Vec<OutputPage>>,
    releasing_killed_pages: bool,
    // Releases queued by `release_on_pool` and not started: the pool task
    // or the writer's join takes them, whichever comes first.
    pending_releases: Vec<Step>,
    // Releases taken from `pending_releases` that have not finished.
    releasing_inputs: usize,
    // Tests: the pool tasks of `release_on_pool` do not start.
    #[cfg(test)]
    pool_releases_stalled: bool,
    // Set for a run whose waiting writer helps run its own work.
    help: Option<RunHelp>,
    // Set for a run of several tasks that delivers in input order
    // (`Outlet::release_in_order`).
    order: Option<OrderState>,
    // A one-page outlet's publisher returns only once the writer took its
    // page (`Outlet::hold_until_taken`).
    hold_until_taken: bool,
    // The pages the writer took from a one-page outlet.
    taken: usize,
}

/// The ordered release of a run of several tasks (#refine:#49 B2 PR3): the
/// native ProjectionExec hands its parent its workers' outputs in fetch
/// order. Each input a task takes has a number, in the order its run read
/// them (`seq`). A task publishes its outputs only while its input's number
/// is `next_release`; an input is done once its task asks for its next input
/// or its end, which it does only after its sink accepted all its outputs,
/// whether it had any (a Selection can keep no row) or not. A publication
/// waiting for its number holds its page in its task's sink, outside the
/// outlet's queue and its filled-outlet gate: at most one page per task, and
/// the task holding `next_release` is never held back by later pages.
///
/// The unsequenced tail (#refine:#49 B2 PR4, ruling 3a): an output of a
/// task that holds no input number (a pipe's drain, which BP calls only
/// after the task took its source's end and so finished its last number,
/// or a later stage's implicit source, such as the HashJoin restore after
/// probing) has no place among the numbered ones. It waits, as a numbered
/// one does, until every ordered input has ended: the input's read reached
/// its end (`issued`, from `Outlet::order_end`) and every number it issued
/// is done (`next_release == issued`). The tail is then released in the
/// order its publications arrived, one at a time (`tail`). A tail page
/// waits in its task's sink like a numbered one, and close, a failure or a
/// KILL wake it the same way (`take_waiting`). Numbered outputs keep their
/// order: the tail opens only after the last of them was accepted.
///
/// A read of the ordered input that fails with the child's own error
/// (#216, `Outlet::order_end_failed`) ends the input there: it issued no
/// number, and its task fails the run once every number issued is done
/// (`Outlet::fail_in_order`, a task holding no number). The tail would go
/// after that error, as the native parent stops at its child's error, so it
/// never opens: a tail publication, whether it arrives before or after that
/// error, waits until the run fails and then fails with it.
struct OrderState {
    next_release: u64,
    // Per task: the number of the input it works on, until it asks for its
    // next input or its end.
    task_seq: Vec<Option<u64>>,
    // Done inputs above `next_release`.
    done: std::collections::BTreeSet<u64>,
    // Per task: its publication waiting for its number, or for the tail,
    // or its failure waiting for its input's turn.
    waiting: Vec<Option<Waker>>,
    // The numbers the ordered input issued in all, once its read reached
    // its end. Its last read issues none.
    issued: Option<u64>,
    // The ordered input's last read failed with the child's error: the
    // tail stays closed (the run fails once the inputs ended).
    read_failed: bool,
    // The tasks whose publication waits in the tail, in arrival order. The
    // first goes on once the inputs ended; the next once it was accepted.
    tail: VecDeque<usize>,
    // The tail rows accepted so far (`Outlet::ordered_tail_rows`).
    tail_rows: u64,
}

impl OrderState {
    fn new(tasks: usize) -> Self {
        Self {
            next_release: 0,
            task_seq: vec![None; tasks],
            done: std::collections::BTreeSet::new(),
            waiting: (0..tasks).map(|_| None).collect(),
            issued: None,
            read_failed: false,
            tail: VecDeque::new(),
            tail_rows: 0,
        }
    }

    /// Every ordered input has ended: its read reached its end and every
    /// number it issued is done. Only the tail can publish from now on.
    fn inputs_ended(&self) -> bool {
        self.issued == Some(self.next_release)
    }

    /// The task's current input is done. Returns the publications that may
    /// go on now: the one waiting for the next number, or, once the inputs
    /// ended, every waiting one (the tail's first goes on, the others wait
    /// again for their turn).
    fn finish_input(&mut self, task: usize) -> Vec<Waker> {
        let Some(seq) = self.task_seq.get_mut(task).and_then(Option::take) else {
            return Vec::new();
        };
        self.done.insert(seq);
        let released = self.next_release;
        while self.done.remove(&self.next_release) {
            self.next_release += 1;
        }
        if self.next_release == released {
            return Vec::new();
        }
        if self.inputs_ended() {
            return self.take_waiting();
        }
        self.task_seq
            .iter()
            .position(|seq| *seq == Some(self.next_release))
            .and_then(|holder| self.waiting[holder].take())
            .into_iter()
            .collect()
    }

    /// The ordered input's read reached its end after issuing `issued`
    /// numbers, or, `failed`, the child's error there. Returns the waiting
    /// publications (and failures) if the inputs ended.
    fn end_input(&mut self, issued: u64, failed: bool) -> Vec<Waker> {
        debug_assert!(self.issued.is_none_or(|before| before == issued));
        self.issued = Some(issued);
        self.read_failed |= failed;
        if self.inputs_ended() {
            self.take_waiting()
        } else {
            Vec::new()
        }
    }

    /// Whether `task`'s tail publication may go on now; queues it in
    /// arrival order on its first call. Never after a failed read: the
    /// run's failure, not the tail, follows the inputs then.
    fn tail_turn(&mut self, task: usize) -> bool {
        if !self.tail.contains(&task) {
            self.tail.push_back(task);
        }
        self.inputs_ended() && !self.read_failed && self.tail.front() == Some(&task)
    }

    /// The tail's first publication was accepted with `rows`: the next one
    /// goes on.
    fn pass_tail(&mut self, rows: usize) -> Option<Waker> {
        self.tail.pop_front();
        self.tail_rows += rows as u64;
        let next = *self.tail.front()?;
        self.waiting[next].take()
    }

    fn take_waiting(&mut self) -> Vec<Waker> {
        self.waiting.iter_mut().filter_map(Option::take).collect()
    }

    fn has_waiting(&self) -> bool {
        self.waiting.iter().any(Option::is_some)
    }
}

type Step = Box<dyn FnOnce() + Send>;

/// The work of one run that the thread waiting on its outlet may take over:
/// steps that the run's dispatch queued for the host pool or an I/O lane,
/// and the run's producer polls. Only this run's work is here. Each queued
/// step is removed under the outlet lock, so it runs exactly once, on
/// whichever thread removes it first.
#[derive(Default)]
struct RunHelp {
    cpu: VecDeque<Step>,
    io: VecDeque<Step>,
    // Held until it finishes: a wake left to a waiting thread queues no
    // pool job that would keep it alive.
    producers: Vec<Arc<HostTask>>,
    // Whether the waiting thread runs this work. Off only under the starved
    // pool replay's test hook; the lanes then run every queued step.
    assist: bool,
    // A strictly on-demand run starts queued steps only while the writer
    // waits for a page that is not there yet. Its writer returns only once
    // no step of the run is still running.
    on_demand: bool,
    waiting: usize,
    // Threads in a waiting loop (`take` or the producer join) that are not
    // running work: queued work up to this many needs no lane pull, and a
    // producer wake needs no pool poll.
    idle: usize,
    // Those of `idle` that are threads of the shared CPU pool (the V2
    // HashJoin's probe fetcher waits here from one): they take CPU steps and
    // producer polls, never an I/O step, which may block on a native read
    // (`worker_pool::on_shared_pool`).
    idle_pool: usize,
    running: usize,
    // Lane pulls submitted and not yet run, [CPU, I/O].
    pulls: [usize; 2],
    // Submits one more pull to a lane (`Repost`).
    repost: Option<Repost>,
    // Steps and producer polls the waiting thread ran itself.
    helped_steps: usize,
    helped_polls: usize,
}

enum Help {
    Step(Step),
    Poll(Arc<HostTask>),
}

impl RunHelp {
    /// Counts the calling thread as idle in this run's waiting loop.
    fn add_idle(&mut self) {
        self.idle += 1;
        self.idle_pool += usize::from(worker_pool::on_shared_pool());
    }

    /// The calling thread, counted by `add_idle`, leaves the idle count.
    fn remove_idle(&mut self) {
        self.idle -= 1;
        self.idle_pool -= usize::from(worker_pool::on_shared_pool());
    }

    /// The next piece of work for the calling waiting thread. A thread of
    /// the shared CPU pool takes no I/O step: it would block a pool thread
    /// on a native read, which goes to the run's I/O lane instead.
    fn take(&mut self) -> Option<Help> {
        if !self.assist {
            return None;
        }
        // A notified producer first: once this thread starts a step, what
        // is left to it goes to the pool (`OutletState::handoff`).
        // Lock order: outlet state, then the producer's poll slot.
        if let Some(producer) = self.producers.iter().find(|task| task.is_ready()).cloned() {
            self.helped_polls += 1;
            return Some(Help::Poll(producer));
        }
        let step = if worker_pool::on_shared_pool() {
            self.cpu.pop_front()?
        } else {
            self.cpu.pop_front().or_else(|| self.io.pop_front())?
        };
        self.helped_steps += 1;
        self.running += 1;
        Some(Help::Step(step))
    }
}

fn outlet_error(error: Option<Arc<ExecError>>) -> ExecError {
    error.map_or_else(
        || ExecError::internal("TiForth result outlet closed"),
        Arc::unwrap_or_clone,
    )
}

impl OutletState {
    fn accepts_work(&self) -> bool {
        !self.closed && self.error.is_none()
    }

    /// Whether accepted rows wait for the writer.
    fn holds_rows(&self) -> bool {
        self.page.is_some() || self.remainder.is_some() || self.queued_rows > 0
    }

    /// Whether queued steps may start now.
    fn gate_open(&self) -> bool {
        let Some(help) = &self.help else {
            return true;
        };
        !help.on_demand
            || self.closed
            || self.finished
            || self.error.is_some()
            || (help.waiting > 0 && !self.holds_rows())
    }

    /// The queued steps that need a lane pull once the gate is open: those
    /// beyond what idle waiting threads take themselves. `here` counts the
    /// calling thread when it runs this run's help work: it returns to its
    /// loop right after. The pulls are counted here; the caller submits them
    /// after releasing the lock.
    fn missing_pulls(&mut self, outlet: &Outlet, here: bool) -> [usize; 2] {
        if !self.gate_open() {
            return [0, 0];
        }
        let Some(help) = self.help.as_mut() else {
            return [0, 0];
        };
        // Only a run whose waiting thread helps: it then runs them all.
        #[cfg(test)]
        if help.assist
            && outlet
                .jobs
                .writer_only
                .load(std::sync::atomic::Ordering::SeqCst)
        {
            return [0, 0];
        }
        let this = usize::from(here && helping(outlet));
        let (capacity, pool) = if help.assist {
            let this_pool = if worker_pool::on_shared_pool() {
                this
            } else {
                0
            };
            (help.idle + this, help.idle_pool + this_pool)
        } else {
            (0, 0)
        };
        let cpu = help.cpu.len().saturating_sub(help.pulls[0]);
        let io = help.io.len().saturating_sub(help.pulls[1]);
        // A waiting thread takes CPU steps first (`RunHelp::take`), and a
        // shared pool thread takes nothing else: count the CPU steps it
        // takes against it first, so the I/O steps left to the others are
        // those that other idle threads can take.
        let cpu_kept = capacity.min(cpu);
        let cpu_by_others = cpu_kept - pool.min(cpu_kept);
        let io_kept = (capacity - pool - cpu_by_others).min(io);
        let missing = [cpu - cpu_kept, io - io_kept];
        help.pulls[0] += missing[0];
        help.pulls[1] += missing[1];
        missing
    }

    /// What no idle waiting thread will take once the gate is open: lane
    /// pulls for the queued steps beyond them, and the producers notified
    /// but not yet given to the pool. Called where a waiting thread leaves
    /// or starts work, and when the run is closed or fails; the caller
    /// submits it after releasing the lock.
    fn handoff(&mut self, outlet: &Outlet) -> Handoff {
        let pulls = self.missing_pulls(outlet, false);
        let repost = self.help.as_ref().and_then(|help| help.repost.clone());
        let mut producers = Vec::new();
        if self.gate_open() {
            if let Some(help) = self
                .help
                .as_ref()
                .filter(|help| !help.assist || help.idle == 0)
            {
                // Lock order: outlet state, then the producer's poll slot.
                for task in &help.producers {
                    if task.claim_for_pool() {
                        producers.push(task.clone());
                    }
                }
            }
        }
        Handoff {
            pulls,
            repost,
            producers,
            queue_io: false,
        }
    }

    fn check_open(&self) -> Result<(), ExecError> {
        if self.closed {
            Err(outlet_error(self.error.clone()))
        } else {
            Ok(())
        }
    }
}

/// Submits one more pull of a helped run to a lane: `(io, queue)`. `io`: an
/// I/O pull, which goes to the run's I/O lanes. `queue`: the caller must
/// not wait for a lane slot, so on a full lane the pull is queued and the
/// lane task that frees a slot starts it (`LanePool::submit_or_queue`).
type Repost = Arc<dyn Fn(bool, bool) + Send + Sync>;

/// Work handed to the lanes and the host pool, submitted after the outlet
/// lock is released.
#[must_use]
struct Handoff {
    pulls: [usize; 2],
    repost: Option<Repost>,
    producers: Vec<Arc<HostTask>>,
    // Never wait for a lane slot (`Outlet::close`).
    queue_io: bool,
}

impl Handoff {
    fn submit(self) {
        if let Some(repost) = self.repost {
            for _ in 0..self.pulls[0] {
                repost(false, self.queue_io);
            }
            for _ in 0..self.pulls[1] {
                repost(true, self.queue_io);
            }
        }
        for task in &self.producers {
            HostTask::enqueue(task);
        }
    }
}

thread_local! {
    // The outlet whose help work (a queued step or a producer poll) this
    // thread is running from a waiting loop, if any.
    static HELPING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    // The outlet whose producer this thread polls from a waiting loop, if
    // any: a step that run dispatches meanwhile may run inline.
    static POLLING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn helping(outlet: &Outlet) -> bool {
    HELPING.get() == std::ptr::from_ref(outlet) as usize
}

/// The calling thread's `HELPING` and `POLLING` marks, for tests.
#[cfg(test)]
pub(super) fn help_marks() -> (usize, usize) {
    (HELPING.get(), POLLING.get())
}

/// `HELPING`, and `POLLING` for a producer poll, set to one outlet while the
/// calling waiting thread runs that run's help work; the outer values come
/// back on drop, an unwind included.
struct HelpMarks {
    outer: usize,
    outer_poll: usize,
}

impl HelpMarks {
    fn enter(outlet: &Outlet, polling: bool) -> Self {
        let here = std::ptr::from_ref(outlet) as usize;
        Self {
            outer: HELPING.replace(here),
            outer_poll: POLLING.replace(if polling { here } else { 0 }),
        }
    }
}

impl Drop for HelpMarks {
    fn drop(&mut self) {
        POLLING.set(self.outer_poll);
        HELPING.set(self.outer);
    }
}

/// The waiting writer's demand on an outlet, from `take` or `prime` until
/// it returns. It opens an on-demand run's gate while no page is there, and
/// the writer counts as an idle waiting thread while it can take the run's
/// work. Withdrawing it, under the lock that decides to return or on drop,
/// hands what was left to this thread to the lanes and the pool in that
/// lock (an on-demand run's gate is closed then: it waits for the next
/// `take`).
struct WriterDemand<'a> {
    outlet: Option<&'a Outlet>,
    // Counted in `RunHelp::idle`. A waiting thread counted there must take
    // the run's work: queued steps up to `idle` get no lane pull and a
    // producer wake gets no pool poll (`keeps_poll`).
    counted: bool,
}

impl<'a> WriterDemand<'a> {
    fn enter(outlet: &'a Outlet) -> Self {
        // A writer waits here, and may run native reads when it is not a
        // shared CPU pool thread: never from an async runtime's worker,
        // which the coprocessor client's responses need.
        debug_assert!(
            tokio::runtime::Handle::try_current().is_err(),
            "a TiForth writer waits on an async runtime thread"
        );
        let mut counted = false;
        if let Some(help) = lock(&outlet.state).help.as_mut() {
            help.waiting += 1;
            counted = help.assist;
            if counted {
                help.add_idle();
            }
        }
        Self {
            outlet: Some(outlet),
            counted,
        }
    }

    /// The writer waits without taking work: no longer an idle waiting
    /// thread. What was left to it goes to the lanes and the pool.
    fn stand_by(&mut self, state: &mut OutletState) -> Option<Handoff> {
        if !self.counted {
            return None;
        }
        let outlet = self.outlet?;
        self.counted = false;
        state.help.as_mut()?.remove_idle();
        Some(state.handoff(outlet))
    }

    /// The writer can take work again.
    fn resume(&mut self, state: &mut OutletState) {
        if self.counted || self.outlet.is_none() {
            return;
        }
        if let Some(help) = state.help.as_mut().filter(|help| help.assist) {
            help.add_idle();
            self.counted = true;
        }
    }

    fn withdraw(&mut self, state: &mut OutletState) -> Option<Handoff> {
        let outlet = self.outlet.take()?;
        let help = state.help.as_mut()?;
        help.waiting -= 1;
        if std::mem::take(&mut self.counted) {
            help.remove_idle();
        }
        Some(state.handoff(outlet))
    }
}

impl Drop for WriterDemand<'_> {
    fn drop(&mut self) {
        if let Some(outlet) = self.outlet {
            let handoff = self.withdraw(&mut lock(&outlet.state));
            if let Some(handoff) = handoff {
                handoff.submit();
            }
        }
    }
}

struct Outlet {
    projection: i32,
    projection_output: Arc<ProjectionOutputMemory>,
    state: Mutex<OutletState>,
    changed: Condvar,
    // Print the SQL Push delivery lines (the push and window routes do).
    quiet: bool,
    // Print the line counting the waiting thread's help at the end.
    report_help: bool,
    // Charge each delivered page's Arrow objects to the statement.
    charge: bool,
    #[cfg(test)]
    jobs: test_jobs::Jobs,
}

impl Outlet {
    /// The thread waiting on this outlet also runs this run's queued steps
    /// and polls its producer, so the run finishes even when the host pool
    /// has no free thread (for example under a native HashJoin probe fetcher
    /// that waits here from a pool thread).
    fn new(projection: i32, proof: Proof, projection_output: Arc<ProjectionOutputMemory>) -> Self {
        Self {
            projection,
            projection_output,
            state: Mutex::new(OutletState {
                needs_pool_probe: !matches!(proof, Proof::Off),
                help: Some(RunHelp {
                    // A proof writer holds pages back without running the
                    // run's steps, so the producer runs on the host pool, as
                    // the push driver's did, where it can park.
                    assist: crate::tiforth_window_probe::helps() && matches!(proof, Proof::Off),
                    ..RunHelp::default()
                }),
                ..OutletState::default()
            }),
            changed: Condvar::new(),
            quiet: untraced(),
            report_help: true,
            charge: true,
            #[cfg(test)]
            jobs: test_jobs::Jobs::default(),
        }
    }

    /// Run queued steps only while the writer waits for a page: no step
    /// runs ahead of the writer's demand.
    fn on_demand(self) -> Self {
        lock(&self.state)
            .help
            .as_mut()
            .expect("an on-demand run queues its steps")
            .on_demand = true;
        self
    }

    /// Hand the writer the rows it asks for, at most `rows`, across the
    /// accepted pages, as a native operator fills its chunk across its
    /// input's batches. Pages are accepted only for the waiting writer's
    /// rows, so the run reads ahead of the writer no further than one page
    /// per sink task.
    fn filled(self, rows: usize) -> Self {
        lock(&self.state).fill = rows.max(1);
        self
    }

    /// A window route's filled outlet: each Next takes the rows of one
    /// native window result chunk (`OutletState::per_read`), not the rows
    /// its parent asks for. Set before the run reads.
    fn per_read(&self) {
        let mut state = lock(&self.state);
        debug_assert!(state.fill > 0, "a per-read outlet is a filled one");
        state.per_read = Some(VecDeque::new());
    }

    /// A native window result chunk of `rows` rows was taken, after the
    /// result chunks before it: a writer waiting for its rows learns how
    /// many it takes.
    fn result_rows(&self, rows: usize) {
        let mut state = lock(&self.state);
        let Some(reads) = state.per_read.as_mut() else {
            return;
        };
        reads.push_back(rows);
        if state.wanted > 0 {
            self.changed.notify_all();
        }
    }

    /// A window route's reads ended (its read that returned no row ran): the
    /// Next of its last result chunk waits for no read after it.
    fn reads_ended(&self) {
        let mut state = lock(&self.state);
        if state.per_read.is_none() {
            return;
        }
        state.reads_ended = true;
        if state.wanted > 0 {
            self.changed.notify_all();
        }
    }

    /// A window route's reads registered and not yet taken (their result
    /// chunks' rows, oldest first, `OutletState::per_read`), and whether its
    /// reads ended: once they did, the pages taken and these are every page
    /// there is.
    fn read_state(&self) -> (Vec<usize>, bool) {
        let state = lock(&self.state);
        let pending = state
            .per_read
            .as_ref()
            .map(|reads| reads.iter().copied().collect())
            .unwrap_or_default();
        (pending, state.reads_ended)
    }

    /// Deliver pages without the SQL Push lines or a delivery charge.
    fn quiet(mut self) -> Self {
        self.quiet = true;
        self.charge = false;
        self
    }

    /// Without the line counting the waiting thread's help.
    fn without_help_report(mut self) -> Self {
        self.report_help = false;
        self
    }

    fn set_repost(&self, repost: Repost) {
        if let Some(help) = lock(&self.state).help.as_mut() {
            help.repost = Some(repost);
        }
    }

    /// Queues a step of this run for the waiting thread. Returns the lane
    /// pulls, [CPU, I/O], the caller submits now: none while the gate is
    /// closed (the thread that opens it submits them), and none for what an
    /// idle waiting thread, or this thread returning to its waiting loop,
    /// takes itself. `busy`: this thread goes on with its own step first.
    fn queue_step(&self, io: bool, busy: bool, step: Step) -> [usize; 2] {
        let mut state = lock(&self.state);
        let help = state.help.as_mut().expect("a helped run");
        if io {
            help.io.push_back(step)
        } else {
            help.cpu.push_back(step)
        }
        let missing = state.missing_pulls(self, !busy);
        drop(state);
        self.changed.notify_all();
        missing
    }

    /// Whether a producer wake leaves the poll to this run's waiting
    /// threads: one is idle in its loop, or the wake comes from the waiting
    /// thread's own help work, or an on-demand run's gate is closed (the
    /// next `take` polls it). Otherwise the pool polls it.
    fn keeps_poll(&self) -> bool {
        let state = lock(&self.state);
        state.help.as_ref().is_some_and(|help| {
            help.assist && (help.idle > 0 || helping(self) || !state.gate_open())
        })
    }

    /// Whether a step or read the run dispatches now runs on the calling
    /// thread, inside the producer poll, instead of being queued: the
    /// calling thread is this run's waiting thread polling its producer and
    /// the gate is open. A wake of the producer meanwhile is kept as for any
    /// wake during a poll, so the producer is polled again after it.
    ///
    /// `io`: an I/O step or a native read. Those never run on a shared CPU
    /// pool thread (the V2 HashJoin's probe fetcher polls from one): they go
    /// to the run's I/O lane.
    fn runs_inline(&self, io: bool) -> bool {
        if POLLING.get() != std::ptr::from_ref(self) as usize {
            return false;
        }
        if io && worker_pool::on_shared_pool() {
            return false;
        }
        #[cfg(test)]
        if self
            .jobs
            .no_inline
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return false;
        }
        let state = lock(&self.state);
        state.help.as_ref().is_some_and(|help| help.assist) && state.gate_open()
    }

    /// One lane pull: removes a queued step if the gate is open.
    fn pop_step(&self, io: bool) -> Option<Step> {
        let mut state = lock(&self.state);
        let open = state.gate_open();
        let help = state.help.as_mut()?;
        help.pulls[usize::from(io)] = help.pulls[usize::from(io)].saturating_sub(1);
        if !open {
            return None;
        }
        let step = if io {
            help.io.pop_front()
        } else {
            help.cpu.pop_front()
        };
        if step.is_some() {
            help.running += 1;
        }
        step
    }

    /// A step removed by `pop_step` or by the waiting thread has returned.
    fn step_done(&self) {
        let mut state = lock(&self.state);
        if let Some(help) = state.help.as_mut() {
            help.running -= 1;
            let wake = help.on_demand && help.running == 0;
            drop(state);
            if wake {
                self.changed.notify_all();
            }
        }
    }

    /// The lane pulls the gate now admits, beyond the calling waiting
    /// thread and any other idle one.
    fn deficit(&self, state: &mut OutletState) -> Option<Handoff> {
        let pulls = state.missing_pulls(self, false);
        if pulls == [0, 0] {
            return None;
        }
        let repost = state.help.as_ref().and_then(|help| help.repost.clone());
        Some(Handoff {
            pulls,
            repost,
            producers: Vec::new(),
            queue_io: false,
        })
    }

    /// The one wake-up for the waiting thread. Every event it acts on (a
    /// page, a queued step, a producer that needs a poll, the run's end)
    /// signals the same condition under the same lock, so an event between
    /// its last check and its wait cannot be lost.
    fn signal(&self) {
        let state = lock(&self.state);
        if state.help.is_some() {
            drop(state);
            self.changed.notify_all();
        }
    }

    /// Runs one piece of this run's work on the calling thread, if any is
    /// ready. Returns the reacquired guard and whether it ran something.
    fn help<'a>(
        &'a self,
        mut state: MutexGuard<'a, OutletState>,
    ) -> (MutexGuard<'a, OutletState>, bool) {
        let Some(work) = state.help.as_mut().and_then(RunHelp::take) else {
            return (state, false);
        };
        // Busy now. A producer poll is short and this thread returns to its
        // loop right after, so it keeps what was left to it. A step may run
        // long: what was left to this thread goes to the lanes and the pool,
        // unless another waiting thread is idle.
        state.help.as_mut().expect("a helped run").remove_idle();
        let handoff = matches!(work, Help::Step(_)).then(|| state.handoff(self));
        drop(state);
        if let Some(handoff) = handoff {
            handoff.submit();
        }
        let polling = matches!(work, Help::Poll(_));
        {
            // Restored on every exit, an unwind included: a caller up the
            // stack (the V2 probe fetcher on a pool thread) may recover the
            // panic and keep the thread for other runs.
            let _marks = HelpMarks::enter(self, polling);
            match work {
                Help::Step(step) => {
                    step();
                    self.step_done();
                }
                Help::Poll(task) => HostTask::poll_once(&task),
            }
        }
        let mut state = lock(&self.state);
        state.help.as_mut().expect("a helped run").add_idle();
        (state, true)
    }

    fn register_producer(&self, task: &Arc<HostTask>) {
        if let Some(help) = lock(&self.state).help.as_mut() {
            help.producers.push(task.clone());
        }
    }

    fn retire_producer(&self, task: &Arc<HostTask>) {
        if let Some(help) = lock(&self.state).help.as_mut() {
            help.producers.retain(|held| !Arc::ptr_eq(held, task));
        }
    }

    /// Waits for the producer group to retire, helping its run meanwhile.
    fn join_producers(&self, done: &mpsc::Receiver<()>) {
        let mut state = lock(&self.state);
        let help = state.help.as_mut().expect("a helped run");
        let counted = help.assist;
        if counted {
            help.add_idle();
        }
        loop {
            if !matches!(done.try_recv(), Err(mpsc::TryRecvError::Empty)) {
                break;
            }
            if let Some(missing) = self.deficit(&mut state) {
                drop(state);
                missing.submit();
                state = lock(&self.state);
                continue;
            }
            let helped;
            (state, helped) = self.help(state);
            if !helped {
                state = self
                    .changed
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        if counted {
            state.help.as_mut().expect("a helped run").remove_idle();
        }
    }

    fn check_producer(&self) -> Result<(), ExecError> {
        let state = lock(&self.state);
        if state.accepts_work() {
            return Ok(());
        }
        let error = state.error.clone();
        drop(state);
        Err(outlet_error(error))
    }

    fn fail_producer(&self, statement: &crate::StatementMemory, error: ExecError) {
        let mut state = lock(&self.state);
        if !state.accepts_work() {
            return;
        }
        // Retire admission before waking any peer. Accepted deliveries belong
        // to the writer, including its partial page. Unaccepted offers do not.
        state.error = Some(Arc::new(error));
        let mut wake = std::mem::take(&mut state.blocked);
        // A publication waiting for its number fails as well: no task
        // waits for an input that will never be done.
        wake.extend(
            state
                .order
                .as_mut()
                .map(OrderState::take_waiting)
                .unwrap_or_default(),
        );
        // The gate is open now: no step or poll may wait for a `take`.
        let handoff = state.handoff(self);
        drop(state);
        handoff.submit();
        statement.cancel_coprocessor_workers();
        for publisher in wake {
            publisher.wake();
        }
        self.changed.notify_all();
    }

    /// Releases this run's outputs in input order across its `tasks` sink
    /// tasks (`OrderState`). Set before the run's producer starts.
    fn release_in_order(&self, tasks: usize) {
        lock(&self.state).order = Some(OrderState::new(tasks));
    }

    /// A publisher to this one-page outlet returns once the writer took
    /// its page, not once the page is accepted: its task holds the page,
    /// and reads no further, until then. Each task then holds at most one
    /// page read and not yet delivered, the accepted one included. Set
    /// before the run's producer starts.
    fn hold_until_taken(&self) {
        lock(&self.state).hold_until_taken = true;
    }

    /// Sink task `task` of an ordered run asks for its next input: it has
    /// delivered every output of its current one.
    fn order_next(&self, task: usize) {
        let mut state = lock(&self.state);
        let Some(order) = state.order.as_mut() else {
            return;
        };
        let wake = order.finish_input(task);
        drop(state);
        for publisher in wake {
            publisher.wake();
        }
    }

    /// The ordered input of this run reached its end after issuing `issued`
    /// numbers (`OrderState::end_input`): once they are all done, the
    /// unsequenced tail goes on. Called with no lock of the read held.
    fn order_end(&self, issued: u64) {
        self.end_order(issued, false);
    }

    /// The ordered input's read failed with the child's own error after
    /// `issued` numbers (#216): the input ends there, as at its end, and
    /// the task that asked for that read fails the run once they are all
    /// done (`fail_in_order`); the unsequenced tail stays closed
    /// (`OrderState`). Called with no lock of the read held.
    fn order_end_failed(&self, issued: u64) {
        self.end_order(issued, true);
    }

    fn end_order(&self, issued: u64, failed: bool) {
        let mut state = lock(&self.state);
        let Some(order) = state.order.as_mut() else {
            return;
        };
        let wake = order.end_input(issued, failed);
        drop(state);
        for publisher in wake {
            publisher.wake();
        }
    }

    /// The rows the unsequenced tail of an ordered run delivered so far;
    /// None for a run without an order.
    fn ordered_tail_rows(&self) -> Option<u64> {
        lock(&self.state)
            .order
            .as_ref()
            .map(|order| order.tail_rows)
    }

    /// Task `task` of an ordered run failed on its current input with
    /// `error`: the run fails with it once every earlier input is done, as
    /// the native ProjectionExec takes its workers' outputs in input order
    /// and returns the earliest failed input's error, after the outputs
    /// before it. An earlier input's failure fails the run first; this one
    /// then only returns. A task holding no input number (its drain, after
    /// it took its source's end) fails once every ordered input has ended,
    /// as its outputs would go after them (`OrderState`, the tail). So does
    /// the task whose read of the ordered input failed with the child's
    /// error (`NativeInput`, #216): that read issued no number, and every
    /// number issued before it goes first. Without an order the run fails
    /// now.
    async fn fail_in_order(
        &self,
        statement: &crate::StatementMemory,
        task: usize,
        error: ExecError,
    ) {
        let turn = poll_fn(|cx| {
            let mut state = lock(&self.state);
            if !state.accepts_work() {
                return Poll::Ready(false);
            }
            if let Some(order) = state.order.as_mut() {
                let turn = match order.task_seq.get(task).copied().flatten() {
                    Some(seq) => seq == order.next_release,
                    None => order.inputs_ended(),
                };
                // `finish_input` wakes it when its number is next, or (no
                // number) when the inputs ended, as does `end_input`;
                // `fail_producer` when an earlier input failed.
                if let Some(waiting) = order.waiting.get_mut(task) {
                    *waiting = (!turn).then(|| cx.waker().clone());
                }
                if !turn {
                    return Poll::Pending;
                }
            }
            Poll::Ready(true)
        });
        if turn.await {
            self.fail_producer(statement, error);
        }
    }

    /// Sink task `task` of an ordered run took input number `seq`.
    fn order_take(&self, task: usize, seq: u64) {
        if let Some(order) = lock(&self.state).order.as_mut() {
            debug_assert!(order.task_seq[task].is_none());
            order.task_seq[task] = Some(seq);
        }
    }

    /// Tests: a publication from no task of an ordered run.
    #[cfg(test)]
    async fn publish(
        &self,
        page: Page,
        statement: &crate::StatementMemory,
    ) -> Result<(), ExecError> {
        self.publish_from(page, statement, None).await
    }

    /// Delivers `page`, an output of sink task `task` (None: a publisher
    /// that is no task of an ordered run).
    async fn publish_from(
        &self,
        page: Page,
        statement: &crate::StatementMemory,
        task: Option<usize>,
    ) -> Result<(), ExecError> {
        let rows = page.num_rows();
        self.check_producer()?;
        // An empty page is no delivery: the writer would write its 0-row
        // chunk, which ends the parent's input. The producer goes on to its
        // next page or its end.
        if rows == 0 {
            return Ok(());
        }
        let mut page = Some(Arc::new(if self.charge {
            RetainedSqlPage::new(page, statement, &self.projection_output)?
        } else {
            RetainedSqlPage::uncharged(page)
        }));
        let mut waited = false;
        let mut ordered_wait = false;
        let mut tail_wait = false;
        // The accepted page this publisher waits for the writer to take.
        let mut held = None;
        poll_fn(|cx| {
            let mut state = lock(&self.state);
            let id = self.projection;
            let index = state.accepted + 1;
            if !state.accepts_work() {
                let error = state.error.clone();
                drop(state);
                return Poll::Ready(Err(outlet_error(error)));
            }
            if let Some(accepted) = held {
                // The writer wakes the publishers in `blocked` when it takes
                // the page, under this lock.
                if state.taken >= accepted {
                    return Poll::Ready(Ok(()));
                }
                if !state.blocked.iter().any(|w| w.will_wake(cx.waker())) {
                    state.blocked.push(cx.waker().clone());
                }
                return Poll::Pending;
            }
            // Whether this publication is the unsequenced tail's turn: once
            // accepted, it lets the next tail publication go on.
            let mut tail = false;
            if let (Some(order), Some(task)) = (state.order.as_mut(), task) {
                // An ordered run: only the task whose input is next goes on
                // to the gates below. A page waiting here stays in its
                // task's sink, outside the queue: the filled-outlet gate
                // and the writer's rows count accepted pages only. Its
                // waker is the order's, not `blocked`: the writer wakes the
                // publishers waiting for room, which this one is not.
                match order.task_seq.get(task).copied().flatten() {
                    Some(seq) if seq == order.next_release => order.waiting[task] = None,
                    Some(seq) => {
                        if !ordered_wait && !self.quiet {
                            eprintln!(
                                "TiForth SQL Push ordered projection={id} seq={seq} next={}",
                                order.next_release
                            );
                            ordered_wait = true;
                        }
                        order.waiting[task] = Some(cx.waker().clone());
                        return Poll::Pending;
                    }
                    // A task holding no input number: the unsequenced tail
                    // (`OrderState`), after every ordered input ended.
                    None if order.tail_turn(task) => {
                        order.waiting[task] = None;
                        tail = true;
                    }
                    None => {
                        if !tail_wait && !self.quiet {
                            eprintln!(
                                "TiForth SQL Push tail projection={id} next={} issued={:?}",
                                order.next_release, order.issued
                            );
                            tail_wait = true;
                        }
                        order.waiting[task] = Some(cx.waker().clone());
                        return Poll::Pending;
                    }
                }
            }
            // The next tail publication, woken once this one is accepted.
            let pass_tail = |state: &mut OutletState| {
                tail.then(|| state.order.as_mut()?.pass_tail(rows))
                    .flatten()
            };
            // An ordered run's accepted line names the input's number, so a
            // trace shows the release order (only for several tasks).
            let seq = match (state.order.as_ref(), task) {
                (Some(order), Some(task)) => order.task_seq.get(task).copied().flatten(),
                _ => None,
            };
            let seq = seq.map(|seq| format!(" seq={seq}")).unwrap_or_default();
            if state.fill > 0 {
                // Invariant: a publication is accepted only while the writer
                // waits (`wanted > 0`, set and cleared under this lock) and
                // the queued rows are short of what it asks for; the
                // accepted page may run past them. Once they are queued no
                // page is accepted, even before the woken writer takes them,
                // and none while no writer waits. Each sink task then holds
                // at most one page it cannot publish, and reads no further
                // while it waits here: the run reads at most the pages whose
                // rows the writer received and one page more per sink task
                // (window and partition window: one), the reads a native
                // window makes ahead of its parent.
                // This check and the waker's registration hold the outlet
                // state lock, under which the writer sets `wanted` and takes
                // the waiting publishers' wakers (`take_rows`): either this
                // publisher sees the writer waiting or the writer finds it
                // registered, so no wake is lost.
                if !(state.wanted > 0 && state.queued_rows < state.wanted) {
                    if !waited && !self.quiet {
                        eprintln!("TiForth SQL Push full projection={id} page={index} rows={rows}");
                        waited = true;
                    }
                    if !state.blocked.iter().any(|w| w.will_wake(cx.waker())) {
                        state.blocked.push(cx.waker().clone());
                    }
                    return Poll::Pending;
                }
                if waited && !self.quiet {
                    eprintln!("TiForth SQL Push resumed projection={id} page={index} rows={rows}");
                }
                let page = page.take().expect("one accepted delivery");
                if !self.quiet {
                    eprintln!(
                        "TiForth SQL Push accepted projection={id} page={index} rows={rows}{seq}"
                    );
                }
                state.queue.push_back(page);
                state.queued_rows += rows;
                state.accepted = index;
                // The waiting writer wakes once its rows are there; the
                // run's end and a failure wake it on their own.
                if state.wanted > 0 && state.queued_rows >= state.wanted {
                    self.changed.notify_all();
                }
                let next = pass_tail(&mut *state);
                drop(state);
                if let Some(next) = next {
                    next.wake();
                }
                return Poll::Ready(Ok(()));
            }
            if state.page.is_some() {
                if !waited && !self.quiet {
                    eprintln!("TiForth SQL Push full projection={id} page={index} rows={rows}");
                    waited = true;
                }
                if !state.blocked.iter().any(|w| w.will_wake(cx.waker())) {
                    state.blocked.push(cx.waker().clone());
                }
                return Poll::Pending;
            }
            if waited && !self.quiet {
                eprintln!("TiForth SQL Push resumed projection={id} page={index} rows={rows}");
            }
            let page = page.take().expect("one accepted delivery");
            if !self.quiet {
                eprintln!(
                    "TiForth SQL Push accepted projection={id} page={index} rows={}{seq}",
                    page.batch.num_rows()
                );
            }
            state.page = Some(page);
            state.accepted = index;
            self.changed.notify_all();
            let next = pass_tail(&mut *state);
            let hold = state.hold_until_taken;
            if hold {
                held = Some(index);
                state.blocked.push(cx.waker().clone());
            }
            drop(state);
            if let Some(next) = next {
                next.wake();
            }
            if hold {
                return Poll::Pending;
            }
            Poll::Ready(Ok(()))
        })
        .await
    }

    // Called only AFTER the producer future returned Pending to the host pool.
    // Tests count the first page's yields by the producer's waker.
    #[cfg_attr(not(test), allow(unused_variables))]
    fn yielded(self: &Arc<Self>, waker: &Waker) {
        let mut state = lock(&self.state);
        #[cfg(test)]
        if let Some(index) = state.blocked.iter().position(|w| w.will_wake(waker)) {
            if state.accepted == 1 && state.first_page_yields.insert(index) {
                self.changed.notify_all();
            }
        }
        // The producer gave its poll up while a page waits for the writer:
        // the producer's own delivery, or a step of its outlet sink.
        let waiting =
            !state.blocked.is_empty() || state.order.as_ref().is_some_and(OrderState::has_waiting);
        if !state.parked && waiting {
            state.parked = true;
            if state.needs_pool_probe {
                // The test writer stays paused until a different ready job
                // runs on the same host pool, after the producer gave up
                // ownership of its poll slot. This job does not consume data.
                let outlet = self.clone();
                worker_pool::enqueue_public(Box::new(move || {
                    let mut state = lock(&outlet.state);
                    state.needs_pool_probe = false;
                    #[cfg(test)]
                    crate::host_parity::bounded_history::producer_parked();
                    eprintln!("TiForth SQL Push parked projection={}", outlet.projection);
                    eprintln!(
                        "TiForth SQL Push pool_ready projection={}",
                        outlet.projection
                    );
                    outlet.changed.notify_all();
                }));
                return;
            }
            if !self.quiet {
                eprintln!("TiForth SQL Push parked projection={}", self.projection);
            }
            self.changed.notify_all();
        }
    }

    fn finish(&self, dop: usize, counts: StageCounts) {
        let mut state = lock(&self.state);
        let id = self.projection;
        let failed = !state.accepts_work();
        // Only the unordered two-task COMPUTE_DOP experiment reports partial results.
        let compute_dop = dop == 2
            && state.order.is_none()
            && std::env::var("TIFORTH_EXPERIMENT_SQL_COMPUTE_DOP").as_deref() == Ok("2");
        if !self.quiet && (!failed || compute_dop) {
            let event = if failed {
                "TiForth Compute partial"
            } else {
                "TiForth SQL Push done"
            };
            eprintln!(
                "{event} projection={id} filter_batches={} input_rows={} kept_rows={} projection_batches={} projected_rows={}",
                counts.filter_batches,
                counts.input_rows,
                counts.kept_rows,
                counts.projection_batches,
                counts.projected_rows
            );
        }
        if failed && !self.quiet {
            eprintln!("TiForth SQL Push error projection={id}");
        }
        if let Some(help) = state
            .help
            .as_ref()
            .filter(|_| !self.quiet && self.report_help)
        {
            eprintln!(
                "TiForth SQL Push helped projection={id} steps={} polls={}",
                help.helped_steps, help.helped_polls
            );
        }
        state.finished = true;
        drop(state);
        // An output a task made and never delivered (the run failed or was
        // killed meanwhile) no longer holds its charge once the run ended.
        self.projection_output.prune();
        self.changed.notify_all();
    }

    fn close(&self, error: Option<ExecError>) -> Vec<OutputPage> {
        let error = error.map(Arc::new);
        let mut state = lock(&self.state);
        if !state.closed && error.is_some() {
            // A writer abort or KILL pre-empts pending deliveries and their
            // later producer terminal.
            state.error = error;
        }
        state.closed = true;
        // Rows the writer has not taken are not delivered.
        let mut pages: Vec<_> = state
            .page
            .take()
            .into_iter()
            .chain(state.remainder.take().map(|(page, _)| page))
            .collect();
        pages.extend(state.queue.drain(..));
        state.queued_rows = 0;
        state.queue_taken = 0;
        let mut wake = std::mem::take(&mut state.blocked);
        wake.extend(
            state
                .order
                .as_mut()
                .map(OrderState::take_waiting)
                .unwrap_or_default(),
        );
        // The gate is open now: the run ends without another `take`.
        let mut handoff = state.handoff(self);
        // A memory-quota KILL closes the run from its kill callback, which
        // runs under the statement tracker's action lock (`CancelOnExceed`
        // in `ActionSlot::try_action`) on whichever thread crossed the
        // quota. A lane read that charges the statement waits for that
        // lock, so waiting here for its lane slot would deadlock: queue the
        // close's lane pulls instead.
        handoff.queue_io = true;
        drop(state);
        handoff.submit();
        for publisher in wake {
            publisher.wake();
        }
        self.changed.notify_all();
        pages
    }

    fn interrupt(self: &Arc<Self>, error: ExecError) {
        let pages = self.close(Some(error));
        if !pages.is_empty() {
            // A quota KILL can originate inside the TiForth allocator's
            // tracker lock. Releasing its Arrow buffers on that stack would
            // recursively acquire the lock. Close can also claim this work.
            let mut state = lock(&self.state);
            state.killed_pages = Some(pages);
            state.releasing_killed_pages = true;
            drop(state);
            let outlet = Arc::downgrade(self);
            worker_pool::enqueue_public(Box::new(move || {
                if let Some(outlet) = outlet.upgrade() {
                    outlet.release_killed_pages();
                }
            }));
        }
    }

    fn release_killed_pages(&self) {
        let pages = lock(&self.state).killed_pages.take();
        if let Some(pages) = pages {
            drop(pages);
            lock(&self.state).releasing_killed_pages = false;
            self.changed.notify_all();
        }
    }

    /// Runs `release` off the calling stack: a quota KILL can call from
    /// inside the TiForth allocator's tracker lock, as for `killed_pages`.
    /// It is queued in the outlet's state, and a public pool task or the
    /// writer's [`Self::join_killed_page_release`] runs it, whichever takes
    /// it first: the writer does not wait for a pool that is full.
    fn release_on_pool(self: &Arc<Self>, release: Step) {
        lock(&self.state).pending_releases.push(release);
        let outlet = Arc::downgrade(self);
        worker_pool::enqueue_public(Box::new(move || {
            if let Some(outlet) = outlet.upgrade() {
                #[cfg(test)]
                if lock(&outlet.state).pool_releases_stalled {
                    return;
                }
                outlet.run_pending_releases();
            }
        }));
    }

    /// Runs the queued releases not started yet, on this stack.
    fn run_pending_releases(&self) {
        let mut state = lock(&self.state);
        let releases = std::mem::take(&mut state.pending_releases);
        if releases.is_empty() {
            return;
        }
        state.releasing_inputs += releases.len();
        drop(state);
        let count = releases.len();
        for release in releases {
            release();
        }
        lock(&self.state).releasing_inputs -= count;
        self.changed.notify_all();
    }

    /// The writer, before it returns: it runs the releases the pool has not
    /// started (it holds no TiForth lock), and waits only for those already
    /// running.
    fn join_killed_page_release(&self) {
        loop {
            self.release_killed_pages();
            self.run_pending_releases();
            let state = self
                .changed
                .wait_while(lock(&self.state), |state| {
                    state.pending_releases.is_empty()
                        && state.killed_pages.is_none()
                        && (state.releasing_killed_pages || state.releasing_inputs > 0)
                })
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.pending_releases.is_empty() && state.killed_pages.is_none() {
                return;
            }
        }
    }

    /// The writer lets an on-demand run go on without taking a page: as
    /// [`Self::take`] waits, but it returns, leaving any page for the next
    /// `take`, once a page is there, the run has ended, or `held()`: the run
    /// waits for a read the writer holds back. Like `take` it returns only
    /// once no step of the run runs. A run that failed returns its error.
    fn prime(&self, held: &dyn Fn() -> bool) -> Result<(), ExecError> {
        // As in `take`: the demand is withdrawn under the lock that decides
        // to return, so no step starts after that, and on every return.
        let mut demand = WriterDemand::enter(self);
        let mut state = lock(&self.state);
        loop {
            if let Some(missing) = self.deficit(&mut state) {
                drop(state);
                missing.submit();
                state = lock(&self.state);
                continue;
            }
            let delivered = state.holds_rows();
            let terminal = state.finished || state.closed;
            // Lock order: the outlet, then the read service's state
            // (`ReadService::state`).
            let stop = delivered || terminal || held();
            if stop {
                if state
                    .help
                    .as_ref()
                    .is_some_and(|help| help.on_demand && help.running > 0)
                {
                    // As in `take`: this wait takes no work.
                    if let Some(handoff) = demand.stand_by(&mut state) {
                        drop(state);
                        handoff.submit();
                        state = lock(&self.state);
                        continue;
                    }
                    state = self
                        .changed
                        .wait(state)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    continue;
                }
                let handoff = demand.withdraw(&mut state);
                let error = (terminal && !delivered)
                    .then(|| state.error.clone())
                    .flatten();
                drop(state);
                if let Some(handoff) = handoff {
                    handoff.submit();
                }
                return error.map_or(Ok(()), |error| Err(Arc::unwrap_or_clone(error)));
            }
            demand.resume(&mut state);
            let helped;
            (state, helped) = self.help(state);
            if helped {
                continue;
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// Takes `need` queued rows, or all of them if fewer, oldest first, and
    /// the publishers waiting for room.
    fn take_queued(
        &self,
        state: &mut OutletState,
        need: usize,
    ) -> (Vec<(OutputPage, std::ops::Range<usize>)>, Vec<Waker>) {
        let rows = need.min(state.queued_rows);
        let first = state.accepted + 1 - state.queue.len();
        let mut pages = Vec::new();
        let mut left = rows;
        while left > 0 {
            let start = state.queue_taken;
            let page_rows = state.queue.front().expect("queued rows").batch.num_rows();
            let end = page_rows.min(start + left);
            left -= end - start;
            if end == page_rows {
                pages.push((state.queue.pop_front().expect("queued page"), start..end));
                state.queue_taken = 0;
            } else {
                let page = Arc::clone(state.queue.front().expect("queued page"));
                pages.push((page, start..end));
                state.queue_taken = end;
            }
        }
        state.queued_rows -= rows;
        if !self.quiet {
            eprintln!(
                "TiForth SQL Push take projection={} pages={first}..={} rows={rows}",
                self.projection,
                first + pages.len() - 1,
            );
        }
        state.parked = false;
        (pages, std::mem::take(&mut state.blocked))
    }

    // Only the native result writer waits. It never polls the producer.
    fn take(
        &self,
        required_rows: usize,
        proof: &mut Proof,
    ) -> Result<Option<(OutputPage, std::ops::Range<usize>)>, ExecError> {
        let taken = self.take_rows(required_rows, proof)?;
        Ok(taken.map(|mut pages| {
            assert_eq!(pages.len(), 1, "a one-page outlet delivers one page");
            pages.pop().expect("one page")
        }))
    }

    /// The writer's next rows: one page's (or the rest of one) from a
    /// one-page outlet; from a filled outlet, `required_rows` rows across
    /// its queued pages, fewer only at the run's end or after a failure;
    /// from a per-read one (`Outlet::per_read`), the oldest native window
    /// result chunk's rows, whatever `required_rows` is.
    fn take_rows(
        &self,
        required_rows: usize,
        proof: &mut Proof,
    ) -> Result<Option<Vec<(OutputPage, std::ops::Range<usize>)>>, ExecError> {
        // A delivery withdraws the demand under the lock that takes the
        // page, so no step starts once the page is taken.
        let mut demand = WriterDemand::enter(self);
        let mut state = lock(&self.state);
        // The rows this call asks a filled outlet for are traced whenever
        // they change, under the lock its publications and takes are traced
        // under.
        let mut traced_want = 0;
        loop {
            if let Some(missing) = self.deficit(&mut state) {
                drop(state);
                missing.submit();
                state = lock(&self.state);
                continue;
            }
            // An on-demand writer returns only once no step of its run runs,
            // on every return: with a page, at the run's end (a lane thread
            // may still be returning the last step, whose admission ended
            // before it is counted done) and after a kill (a step may still
            // be inside a native read; the kill cancels its transport).
            let delivered = state.holds_rows();
            #[cfg(test)]
            if state.finished || state.closed {
                self.jobs
                    .saw_end
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
            if (delivered || state.finished || state.closed)
                && state
                    .help
                    .as_ref()
                    .is_some_and(|help| help.on_demand && help.running > 0)
            {
                // This wait only lets the running steps return and takes no
                // work, so the writer is not an idle waiting thread meanwhile:
                // a step queued after a close goes to a lane and a producer
                // wake to the pool.
                if let Some(handoff) = demand.stand_by(&mut state) {
                    drop(state);
                    handoff.submit();
                    state = lock(&self.state);
                    continue;
                }
                state = self
                    .changed
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                continue;
            }
            demand.resume(&mut state);
            let terminal = state.finished || state.closed;
            let hold = match (*proof, state.parked && !state.needs_pool_probe, terminal) {
                (Proof::Off, _, _) | (_, _, true) => false,
                (_, false, _) | (Proof::CloseFirst, true, _) => true,
                (Proof::FailFirst, true, _) => {
                    state.wanted = 0;
                    return Err(ExecError::internal("injected TiForth push writer failure"));
                }
                (Proof::PauseFirst, true, _) => {
                    eprintln!("TiForth SQL Push release projection={}", self.projection);
                    *proof = Proof::Off;
                    false
                }
            };
            if state.fill > 0 {
                // A native operator fills its chunk across its input and
                // returns a short one only at its input's end; after a
                // failure the accepted rows go first. A close (KILL or
                // stop) took the queue: its rows are not delivered. With
                // none queued at the run's end the writer asks for nothing.
                // A window route's Next takes the oldest result chunk's
                // rows, re-read here on every turn: a read the writer runs
                // itself (`help`) or another thread runs adds its chunk
                // meanwhile. Before it is there, nothing is queued and the
                // writer waits for the fill.
                let read = state
                    .per_read
                    .as_ref()
                    .and_then(|reads| reads.front().copied());
                let need = match (&state.per_read, read) {
                    (_, Some(rows)) => rows,
                    (Some(_), None) => state.fill,
                    (None, None) => required_rows.max(1).min(state.fill),
                };
                // It delivers whole result chunks only: after a failure, or
                // at the end, a chunk's rows short of all of them are not
                // delivered, as the native window fails or ends before it
                // returns a chunk it has not filled.
                let short = read.is_some_and(|rows| state.queued_rows < rows);
                if terminal && (state.queued_rows == 0 || short) {
                    state.wanted = 0;
                    let error = state.error.clone();
                    drop(state);
                    return error.map_or(Ok(None), |error| Err(Arc::unwrap_or_clone(error)));
                }
                // A writer a proof holds asks for one row: its producer then
                // parks once a page is queued, whatever the statement's size
                // (a LIMIT below the fill would otherwise never park). It
                // asks for its rows once released.
                let want = if hold { 1 } else { need };
                if want != traced_want && !self.quiet {
                    eprintln!(
                        "TiForth SQL Push want projection={} rows={want}",
                        self.projection
                    );
                }
                traced_want = want;
                // The native window fetches the child chunk after the one
                // whose result chunk a Next returns before that Next returns
                // (the last group of a fetch fetches the next one:
                // `window.rs` `consume_one_group`, `pipelined_window.rs`
                // `get_rows_in_partition`). So a window route's chunk goes
                // out once the read after it ran (its chunk is known), or
                // the reads ended: that read's pool chunks come before the
                // chunk its parent takes after this Next, as native's. The
                // sink accepts no page while the rows are queued, so no read
                // runs further ahead.
                let read_after = match (&state.per_read, read) {
                    (Some(reads), Some(_)) => reads.len() > 1 || state.reads_ended,
                    _ => true,
                };
                // The native window fails the Next whose fetch failed, the
                // fetch after its result chunk included (`window.rs`
                // `next`: `consume_one_group`'s error fails the Next, its
                // prepared chunks unreturned): a run that failed before the
                // read after this chunk ran fails this Next, its rows
                // undelivered.
                if !read_after {
                    if let Some(error) = state.error.clone() {
                        state.wanted = 0;
                        drop(state);
                        return Err(Arc::unwrap_or_clone(error));
                    }
                }
                let ready = (state.queued_rows >= need && (read_after || terminal))
                    || (!short
                        && state.queued_rows > 0
                        && (state.finished || state.error.is_some()));
                if ready && !hold {
                    state.wanted = 0;
                    let (pages, wake) = self.take_queued(&mut state, need);
                    // The oldest result chunk's rows were all queued and
                    // are taken.
                    if let (Some(reads), Some(_)) = (state.per_read.as_mut(), read) {
                        reads.pop_front();
                    }
                    let handoff = demand.withdraw(&mut state);
                    drop(state);
                    if let Some(handoff) = handoff {
                        handoff.submit();
                    }
                    for publisher in wake {
                        publisher.wake();
                    }
                    #[cfg(test)]
                    delivery_probe::check(self);
                    return Ok(Some(pages));
                }
                // The writer now waits for `want` rows: the publishers waiting
                // for room (registered under this lock) go on. A writer a
                // proof holds takes nothing and does not help meanwhile.
                state.wanted = want;
                if !state.blocked.is_empty() {
                    let wake = std::mem::take(&mut state.blocked);
                    drop(state);
                    for publisher in wake {
                        publisher.wake();
                    }
                    state = lock(&self.state);
                    continue;
                }
                if !hold {
                    let helped;
                    (state, helped) = self.help(state);
                    if helped {
                        continue;
                    }
                }
            } else if !hold {
                let delivery = if let Some((page, offset)) = state.remainder.take() {
                    Some((page, offset, Vec::new()))
                } else if let Some(page) = state.page.take() {
                    state.taken += 1;
                    if !self.quiet {
                        eprintln!(
                            "TiForth SQL Push take projection={} page={} rows={}",
                            self.projection,
                            state.accepted,
                            page.batch.num_rows()
                        );
                    }
                    state.parked = false;
                    Some((page, 0, std::mem::take(&mut state.blocked)))
                } else {
                    None
                };
                if let Some((page, offset, wake)) = delivery {
                    let end = offset + required_rows.max(1).min(page.batch.num_rows() - offset);
                    if end < page.batch.num_rows() {
                        state.remainder = Some((Arc::clone(&page), end));
                    }
                    let handoff = demand.withdraw(&mut state);
                    drop(state);
                    if let Some(handoff) = handoff {
                        handoff.submit();
                    }
                    for publisher in wake {
                        publisher.wake();
                    }
                    #[cfg(test)]
                    delivery_probe::check(self);
                    return Ok(Some(vec![(page, offset..end)]));
                }
                if terminal {
                    let error = state.error.clone();
                    drop(state);
                    return error.map_or(Ok(None), |error| Err(Arc::unwrap_or_clone(error)));
                }
                let helped;
                (state, helped) = self.help(state);
                if helped {
                    continue;
                }
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

#[derive(Clone, Copy)]
enum Proof {
    Off,
    PauseFirst,
    FailFirst,
    CloseFirst,
}

impl Proof {
    fn mode() -> Self {
        match std::env::var("TIFORTH_EXPERIMENT_SQL_PUSH_PROOF").as_deref() {
            Ok("pause-first") => Self::PauseFirst,
            Ok("fail-first") => Self::FailFirst,
            Ok("close-first") => Self::CloseFirst,
            _ => Self::Off,
        }
    }
}

// Only one ready job can hold the future. A wake during a poll schedules
// another job after Pending, so another CPU worker never waits for that poll.
struct HostTask {
    state: Mutex<PollState>,
    outlet: Arc<Outlet>,
}

struct PollState {
    future: Option<BoxFuture<'static, ()>>,
    notified: bool,
    // A pool job for this task is queued and has not started.
    scheduled: bool,
}

impl HostTask {
    /// Marks a pending notification for a pool poll unless one is queued.
    fn claim_for_pool(&self) -> bool {
        let mut state = lock(&self.state);
        if state.notified && state.future.is_some() && !state.scheduled {
            state.scheduled = true;
            true
        } else {
            false
        }
    }

    /// Queues the pool poll `claim_for_pool` marked.
    fn enqueue(this: &Arc<Self>) {
        let task = Arc::clone(this);
        #[cfg(test)]
        this.outlet.jobs.pool_job();
        worker_pool::enqueue_public(Box::new(move || {
            let outlet = Arc::clone(&task.outlet);
            carrying(&outlet, true, || {
                lock(&task.state).scheduled = false;
                Self::poll_once(&task);
            });
        }));
    }

    /// After a wake: the pool polls unless the run's waiting threads do.
    fn schedule(this: &Arc<Self>) {
        if !this.outlet.keeps_poll() && this.claim_for_pool() && !Self::carry(this) {
            Self::enqueue(this);
        }
        this.outlet.signal();
    }

    /// Keeps the pool poll `claim_for_pool` marked for the calling thread
    /// when it is a pool thread running a job of the same run (`carrying`)
    /// past its step: it polls the producer once that job returns, instead
    /// of waking another pool thread for it. A wake while the step runs is
    /// not kept: the step may run long. At most one poll is kept per job.
    fn carry(this: &Arc<Self>) -> bool {
        #[cfg(test)]
        if this
            .outlet
            .jobs
            .no_carry
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return false;
        }
        CARRIED.with(|carried| {
            let mut carried = carried.borrow_mut();
            match &mut *carried {
                Some((outlet, next @ None, true))
                    if *outlet == std::ptr::from_ref(&*this.outlet) as usize =>
                {
                    *next = Some(Arc::clone(this));
                    true
                }
                _ => false,
            }
        })
    }

    /// A notification is pending and no thread holds the future.
    fn is_ready(&self) -> bool {
        let state = lock(&self.state);
        state.notified && state.future.is_some()
    }

    /// Polls the future once if a notification is pending. A thread that
    /// finds the future taken by another poll, or the notification already
    /// consumed, returns at once instead of waiting for that poll.
    fn poll_once(task: &Arc<Self>) {
        let mut future = {
            let mut state = lock(&task.state);
            if !state.notified {
                return;
            }
            let Some(future) = state.future.take() else {
                return;
            };
            state.notified = false;
            future
        };
        #[cfg(test)]
        if !helping(&task.outlet) {
            task.outlet.jobs.pool_poll();
        }
        let waker = waker_ref(task);
        if future
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending()
        {
            task.outlet.yielded(&waker);
            let mut state = lock(&task.state);
            state.future = Some(future);
            if state.notified {
                drop(state);
                Self::schedule(task);
            }
        } else {
            task.outlet.retire_producer(task);
        }
    }
}

thread_local! {
    // The run a pool thread runs a job of (a CPU lane pull or a producer
    // poll), the producer poll it keeps for after that job (`carry`), and
    // whether it keeps one now: not while a pulled step runs.
    static CARRIED: std::cell::RefCell<Option<(usize, Option<Arc<HostTask>>, bool)>> =
        const { std::cell::RefCell::new(None) };
}

/// The producer polls one pool thread runs in a row for a run before the
/// next one goes back to the pool queue behind other jobs.
const CARRIED_POLLS: usize = 16;

/// Runs a pool job of `outlet`'s run, then the producer polls that the run's
/// wakes on this thread kept for it (`HostTask::carry`): the thread whose
/// step woke the producer polls it next, as a queued pool job would, without
/// waking another pool thread.
///
/// `open`: from the job's start (a producer poll); a pulled step opens it
/// once it returns (`carry_from_here`).
fn carrying(outlet: &Outlet, open: bool, job: impl FnOnce()) {
    let here = std::ptr::from_ref(outlet) as usize;
    let carried = Carried(CARRIED.replace(Some((here, None, open))));
    job();
    for _ in 0..CARRIED_POLLS {
        let next = CARRIED.with(|carried| {
            carried.borrow_mut().as_mut().and_then(|(_, next, open)| {
                *open = true;
                next.take()
            })
        });
        let Some(task) = next else {
            break;
        };
        #[cfg(test)]
        task.outlet.jobs.carried_poll();
        lock(&task.state).scheduled = false;
        HostTask::poll_once(&task);
    }
    drop(carried);
}

/// Restores the outer `CARRIED` when a carrying job returns or unwinds. A
/// poll still kept (past the budget, or after an unwind) goes to the pool
/// queue, still marked for it.
struct Carried(Option<(usize, Option<Arc<HostTask>>, bool)>);

impl Drop for Carried {
    fn drop(&mut self) {
        if let Some((_, Some(task), _)) = CARRIED.replace(self.0.take()) {
            HostTask::enqueue(&task);
        }
    }
}

/// The pulled step of `outlet`'s run on this thread has returned: a
/// producer wake from here on is kept for this thread (`HostTask::carry`),
/// such as the one its result sends. Only for the run whose pool job this
/// thread carries: a step of another run that this thread ran meanwhile
/// (helping that run from a waiting loop inside the job) opens nothing.
fn carry_from_here(outlet: &Outlet) {
    let here = std::ptr::from_ref(outlet) as usize;
    CARRIED.with(|carried| {
        if let Some((carried, _, open)) = carried.borrow_mut().as_mut() {
            if *carried == here {
                *open = true;
            }
        }
    });
}

impl ArcWake for HostTask {
    fn wake_by_ref(this: &Arc<Self>) {
        let mut state = lock(&this.state);
        if !state.notified {
            state.notified = true;
            if state.future.is_some() {
                drop(state);
                Self::schedule(this);
            }
        }
    }
}

struct ChargedChunk {
    chunk: Chunk,
    tracker: Arc<tidb_memory::Tracker>,
}

impl Drop for ChargedChunk {
    fn drop(&mut self) {
        self.tracker.replace_bytes_used(0);
    }
}

// NativeCopResponse retains its request-local leaf, but not the execution
// handle its transport bound it under. CancelHandle registers children weakly.
// Keep that intermediate owner alive exactly as long as the real response;
// otherwise retiring the fragment cannot wake an already running RPC.
#[derive(Debug)]
struct ScopedClient(Arc<dyn tidb_txnkv::Client>);

impl tidb_txnkv::Client for ScopedClient {
    fn send(&self, request: &tidb_txnkv::TransportRequest) -> Box<dyn tidb_txnkv::Response + Send> {
        Box::new(ScopedResponse {
            response: self.0.send(request),
            _execution: Arc::clone(request.execution_cancellation()),
        })
    }

    fn is_request_type_supported(&self, request_type: i64, sub_type: i64) -> bool {
        self.0.is_request_type_supported(request_type, sub_type)
    }
}

struct ScopedResponse {
    response: Box<dyn tidb_txnkv::Response + Send>,
    _execution: Arc<tidb_txnkv::CancelHandle>,
}

impl tidb_txnkv::Response for ScopedResponse {
    fn next(
        &mut self,
    ) -> Result<Option<tidb_txnkv::QueryResultSubset>, tidb_txnkv::QueryResponseError> {
        self.response.next()
    }

    fn next_with_required_rows(
        &mut self,
        rows: usize,
    ) -> Result<Option<tidb_txnkv::QueryResultSubset>, tidb_txnkv::QueryResponseError> {
        self.response.next_with_required_rows(rows)
    }

    fn close(&mut self) -> Result<(), tidb_txnkv::QueryResponseError> {
        self.response.close()
    }

    fn limiter_wait_stats(&self) -> tidb_txnkv::LimiterWaitStats {
        self.response.limiter_wait_stats()
    }

    fn cop_info(&self) -> Option<tidb_txnkv::CopInfo> {
        self.response.cop_info()
    }

    fn store_batch_counts(&self) -> Option<Arc<tidb_txnkv::StoreBatchCounts>> {
        self.response.store_batch_counts()
    }
}

struct Source {
    reader: Box<dyn Executor>,
    input: Option<ChargedChunk>,
    // How the native operators the route replaces take chunks of the
    // reader's rows (`ChildChunks`).
    chunks: ChildChunks,
    // Of them, the ones only held: from Open until the next Open, or until
    // the source drops, as native holds them.
    _held: Vec<Chunk>,
    // The one a native PipelinedWindowExec takes when it is built, until
    // the first read replaces it.
    _built: Option<Chunk>,
    // The rows its reads returned since Open, and whether a read ended
    // them: a partition window's native window takes its first result
    // chunk then (`ChildChunks::sorted_pages`), once.
    read_since_open: usize,
    started: bool,
    ended: bool,
    // A window route's: the native window's result chunks, kept for its
    // writer (`WindowResults`); and a partition window's first fetch of
    // the sorted rows (`ChildChunks::take_sorted_fetch`), which its
    // first result chunk's input columns are, until the child ends.
    results: Option<Arc<WindowResults>>,
    first_fetch: Option<Chunk>,
    // A partition window's sorted pages after the child ended whose fetch
    // the native window has not taken yet, oldest first: it takes the next
    // fetch, and its result chunk, at the Next that returns the result
    // chunk before it (`Self::fetch_after_delivery`). None before the end,
    // and once the fetch that ends the sorted rows is taken.
    sorted: Option<VecDeque<usize>>,
    // The route's conversions, its reads' pages counted in on input edge
    // `edge` (`Boundary::inlet`).
    boundary: Arc<Boundary>,
    edge: u32,
    // The partition-window fixture's per-read line, switched when the source
    // opens rather than on every read.
    read_trace: bool,
    // The rows its reads returned, shared by the route's sources
    // (`SqlPush::rows_read`).
    rows_read: Arc<std::sync::atomic::AtomicUsize>,
}

impl Source {
    /// The source of `reader`, the route's input edge `edge`, whose rows
    /// the native operators the route replaces take chunks of as `chunks`
    /// describes.
    fn new(
        reader: Box<dyn Executor>,
        chunks: ChildChunks,
        boundary: &Arc<Boundary>,
        edge: u32,
        rows_read: Arc<std::sync::atomic::AtomicUsize>,
    ) -> Self {
        let built = chunks.take_built(reader.as_ref());
        Self {
            reader,
            input: None,
            chunks,
            _held: Vec::new(),
            _built: built,
            read_since_open: 0,
            started: false,
            ended: false,
            results: None,
            first_fetch: None,
            sorted: None,
            boundary: boundary.clone(),
            edge,
            read_trace: false,
            rows_read,
        }
    }

    /// A window route's source: it keeps the native window's result
    /// chunks in `results` for the route's writer (`WindowDelivery`).
    fn with_window_results(mut self, results: Arc<WindowResults>) -> Self {
        self.results = Some(results);
        self
    }

    fn open(
        &mut self,
        statement: &crate::StatementMemory,
        projection: i32,
    ) -> Result<(), ExecError> {
        self.open_accounted(statement, projection, &mut None)
    }

    fn open_accounted(
        &mut self,
        statement: &crate::StatementMemory,
        projection: i32,
        chunk_tracker: &mut Option<Arc<tidb_memory::Tracker>>,
    ) -> Result<(), ExecError> {
        self.reader.open()?;
        // Taken at Open (the native SelectionExec's, Go `open`'s
        // `TryNewCacheChunk`), or for every read (`read_kept`).
        let chunk = if self.chunks.reads_anew() {
            Chunk::default()
        } else {
            self.chunks.take_read(self.reader.as_ref())
        };
        let input = ChargedChunk {
            chunk,
            tracker: chunk_tracker
                .get_or_insert_with(|| statement.operator_tracker(i64::from(projection)))
                .clone(),
        };
        input.tracker.consume(input.chunk.memory_usage());
        // After it, as the native operators above the reading one open
        // after it.
        let held = self.chunks.take_held(self.reader.as_ref());
        self._held = held;
        self.read_since_open = 0;
        self.started = false;
        self.ended = false;
        self.first_fetch = None;
        self.sorted = None;
        check(statement)?;
        self.input = Some(input);
        self.read_trace = std::env::var("TIFORTH_PARTITION_WINDOW_TRACE").as_deref() == Ok("on");
        Ok(())
    }

    fn read(
        &mut self,
        schema: &SchemaRef,
        memory: &HostMemory,
        statement: &crate::StatementMemory,
        outlet: &Outlet,
    ) -> Result<Option<Page>, ExecError> {
        self.read_kept(schema, None, memory, statement, outlet, None)
    }

    /// [`Self::read`]; with a window's passthrough, the page of its sent
    /// columns only. A window route keeps the native window's result chunk
    /// of each read ([`WindowResult`]): its input columns are the read
    /// Chunk's (the reader reads on into a new Chunk, as the native window
    /// fetches each child chunk). A window's page converts under its bound
    /// input `carrier` (`WindowBinding::input`), else under `schema` as every
    /// input page.
    fn read_kept(
        &mut self,
        schema: &SchemaRef,
        carrier: Option<&SchemaRef>,
        memory: &HostMemory,
        statement: &crate::StatementMemory,
        outlet: &Outlet,
        passthrough: Option<&Passthrough>,
    ) -> Result<Option<Page>, ExecError> {
        check(statement)?;
        let input = self.input.as_mut().expect("opened reader");
        // The source mutex is held. This is the admission point even for a
        // worker queued before Close or a peer failure. Native Next can
        // consume buffered rows without ever consulting its transport.
        outlet.check_producer()?;
        if !self.started {
            self.started = true;
            // A partition window's first fetch of the sorted rows: the
            // Sort fills it, so it is kept until the child ends.
            self.first_fetch = self.chunks.take_sorted_fetch(self.reader.as_ref());
        }
        if self.chunks.reads_anew() {
            // A new chunk for every read, as native fetches each child
            // chunk (Go `fetchChild`, `fetchBuildSideRows`); the one before
            // is converted, or its columns are a kept result chunk's.
            let read = self.chunks.take_read(self.reader.as_ref());
            let replaced = std::mem::replace(&mut input.chunk, read);
            input
                .tracker
                .consume(input.chunk.memory_usage() - replaced.memory_usage());
            // Native drops the chunk it took when built at its first fetch.
            self._built = None;
        }
        let before = input.chunk.memory_usage();
        let result = {
            // No executor's Next counts this read, wherever the step runs:
            // the old driver read on its own lanes, where none was current.
            // A step the writer runs inline would otherwise add the native
            // rows to the input of the Next the writer is in.
            let _no_next = ruv2::with_next_io_acc(None);
            self.reader.next(&mut input.chunk)
        };
        if self.read_trace {
            std::eprintln!(
                "TiForth Partition Window window={} phase=native event=next rows={} worker={:?}",
                outlet.projection,
                input.chunk.num_rows(),
                std::thread::current().id(),
            );
        }
        input.tracker.consume(input.chunk.memory_usage() - before);
        result?;
        let rows = input.chunk.num_rows();
        self.chunks.read_returned(rows);
        if rows == 0 {
            if !self.ended {
                self.ended = true;
                // The native window's fetches of the sorted rows and their
                // result chunks: each result chunk's input columns are the
                // fetch before it (Go `copyChk`), which the Sort filled; the
                // writer writes the sorted rows through them. Its first
                // fetch returned the first page: that page's result chunk
                // is taken now, each later fetch and its result chunk at
                // the Next that returns the result chunk before it
                // (`Self::fetch_after_delivery`), as native takes them. A
                // fetch that ends the sorted rows is never filled.
                let mut pages: VecDeque<usize> =
                    self.chunks.sorted_pages(self.read_since_open).into();
                let each: Vec<usize> = pages.iter().copied().collect();
                if let (Some(fetch), Some(rows)) = (self.first_fetch.take(), pages.pop_front()) {
                    self.keep_sorted(fetch, rows)?;
                    self.sorted = Some(pages);
                }
                // Each sorted page is one Next's result chunk.
                if self.results.is_some() {
                    for rows in each {
                        outlet.result_rows(rows);
                    }
                    // No read follows the last result chunk.
                    outlet.reads_ended();
                }
            }
            return Ok(None);
        }
        self.read_since_open += rows;
        // The native window's result chunk for this fetch.
        let result = self.chunks.take_after_read(rows);
        self.rows_read
            .fetch_add(rows, std::sync::atomic::Ordering::Relaxed);
        // An already-admitted Next may return rows after retirement.
        // Recheck before charging the statement for a frozen Arrow page.
        outlet.check_producer()?;
        let types = self.reader.ret_field_types();
        let page = match (passthrough, carrier) {
            (None, Some(carrier)) => input_page_under(
                &input.chunk,
                schema,
                types,
                memory,
                carrier,
                self.boundary.inlet(self.edge),
            ),
            (None, None) => input_page(
                &input.chunk,
                schema,
                types,
                memory,
                self.boundary.inlet(self.edge),
            ),
            (Some(passthrough), carrier) => {
                let sent: Vec<FieldType> = passthrough
                    .sent
                    .iter()
                    .map(|&slot| types[slot].clone())
                    .collect();
                input_page_of(
                    &input.chunk,
                    schema,
                    &sent,
                    &passthrough.sent,
                    memory,
                    carrier.unwrap_or(schema),
                    self.boundary.inlet(self.edge),
                )
            }
        }
        .map_err(|e| diagnostic(statement, e))?;
        let (Some(results), Some(result)) = (&self.results, result) else {
            // No writer takes it: the pool gets its columns back as they
            // were taken.
            return Ok(Some(page));
        };
        // The native window's result chunk: its input columns are the read
        // Chunk's (Go `copyChk`). Its own input columns go back to the pool
        // as native's do; TiForth's window column is written into its last
        // (`Run::write_next`), and the chunk is swapped into its Next.
        let mut kept = WindowResult::of(result, &mut input.chunk, rows)?;
        #[cfg(test)]
        let read_bytes = usize::try_from(input.chunk.memory_usage()).unwrap_or(0);
        // The read Chunk's bytes move from the reader chunk's tracker to the
        // kept result chunk's charge, from this read until the Next that
        // returns the chunk: with passthrough as many as before its sent
        // columns were kept too (`kept_bytes`), else all of them. A native
        // window holds its fetches in its result chunks until it returns
        // them, and its Next may fetch several (`Run::look_ahead`): each
        // stays charged, not only the reader's latest. The new Chunk, if one
        // is taken here, is charged as the reader's. Taken for every read,
        // the next read takes it.
        //
        // Refunded first, then charged. Charged first, the retain's own quota
        // check would count this read twice (on the reader's tracker and on
        // `WINDOW_KEPT_READ`, the same buffers), every time, at the peak: a
        // false refusal. Refunded first, that check counts it once; the cost
        // is that for the few instructions between the two updates another
        // thread charging the statement (the reader's cop workers, other
        // lanes) can check against a statement one read low. An undercount
        // of one read in that race window is the lesser error.
        let bytes = match passthrough {
            Some(passthrough) => kept_bytes(&input.chunk, &passthrough.kept, types),
            None => usize::try_from(input.chunk.memory_usage()).unwrap_or(0),
        };
        let replacement = if self.chunks.reads_anew() {
            Chunk::default()
        } else {
            self.chunks.take_read(self.reader.as_ref())
        };
        let read = std::mem::replace(&mut input.chunk, replacement);
        input
            .tracker
            .consume(input.chunk.memory_usage() - read.memory_usage());
        kept._charge = Some(
            tidb_tiforth_statement::retain_bytes_on(statement, bytes, WINDOW_KEPT_READ, None)
                .map_err(|error| diagnostic(statement, error))?,
        );
        kept.charged = bytes;
        #[cfg(test)]
        {
            let charged = kept._charge.as_ref().map_or(0, |_| kept.charged);
            kept._probe = kept_read_probe::kept(passthrough.is_some(), charged, read_bytes);
        }
        // Kept before the page reaches TiForth: no output row of it comes
        // before its chunk, and the writer's Next takes its rows.
        results.push(kept);
        outlet.result_rows(rows);
        Ok(Some(page))
    }

    /// A partition window's: the native window's result chunk of its fetch
    /// `fetch`, which returned `rows` sorted rows, taken now. Its input
    /// columns are the fetch's (Go `copyChk`), which the writer fills with
    /// TiForth's sorted rows, as the Sort fills the fetch.
    fn keep_sorted(&mut self, mut fetch: Chunk, rows: usize) -> Result<(), ExecError> {
        let Some(result) = self.chunks.take_sorted_result(rows) else {
            return Ok(());
        };
        if let Some(results) = &self.results {
            results.push(WindowResult::of(result, &mut fetch, rows)?);
        }
        Ok(())
    }

    /// A partition window's next fetch of the sorted rows. The native
    /// window completes a result chunk only after it fetched the next page
    /// at least (the last group of a fetch always fetches the next one:
    /// `window.rs` `consume_one_group`, `pipelined_window.rs`
    /// `get_rows_in_partition`), and further while its condition needs
    /// (`NativeFetches::target`). So the Next that returns a result chunk
    /// takes each such fetch and, if it returns rows, its result chunk:
    /// taken here, on the Next's thread after the chunk its parent took for
    /// it, in native's order (`Run::look_ahead`). The fetch after the last
    /// page ends the sorted rows and drops unwritten. Whether a fetch was
    /// taken.
    fn fetch_after_delivery(&mut self) -> Result<bool, ExecError> {
        let Some(pages) = self.sorted.as_mut() else {
            return Ok(false);
        };
        let next = pages.pop_front();
        let Some(fetch) = self.chunks.take_sorted_fetch(self.reader.as_ref()) else {
            self.sorted = None;
            return Ok(false);
        };
        match next {
            Some(rows) => self.keep_sorted(fetch, rows)?,
            None => self.sorted = None,
        }
        Ok(true)
    }
}

/// The statement-memory site of the native input pages the window route
/// keeps in its result chunks (`WindowResult`), from the read until the
/// Next that returns them, with or without passthrough columns, as native
/// `fetch_child` holds each fetched child chunk through its result chunk.
const WINDOW_KEPT_READ: SiteId = SiteId::host(0x4914);

/// The statement-memory site of the result chunks a window route's Next
/// filled for later Nexts, as the native window fills its result chunks
/// ahead (`Run::look_ahead`): what each holds past its read's charge
/// (`WindowResult::charged`), until the Next that returns it.
const WINDOW_LOOK_AHEAD: SiteId = SiteId::host(0x4915);

/// The bytes the window route charges for a read Chunk it keeps for its
/// passthrough columns `kept` (`WINDOW_KEPT_READ`): the Chunk's, its
/// other columns but column 0 (which carries its physical row count)
/// counted as empty. Those are the columns TiForth reads; the result chunk
/// that keeps the read holds them too, uncharged.
fn kept_bytes(chunk: &Chunk, kept: &[usize], types: &[FieldType]) -> usize {
    let bytes: i64 = types
        .iter()
        .enumerate()
        .map(|(slot, ty)| {
            if slot == 0 || kept.contains(&slot) {
                chunk.column(slot).memory_usage()
            } else {
                tidb_chunk::column::Column::new_empty_column(ty).memory_usage()
            }
        })
        .sum();
    usize::try_from(bytes).unwrap_or(0)
}

/// A native window's result chunk (Go `fetchChild`'s `resultChk`), kept
/// from its fetch until the Next that returns it: from the pool at
/// capacity 0 (`ChildChunks::take_after_read` / `take_sorted_result`), its
/// input columns the fetch's (Go `copyChk`, `Chunk::make_ref_to`), so its
/// own input columns go back to the pool unwritten, as native's. The
/// writer converts TiForth's window column into its last column and swaps
/// its columns into the Next's chunk (`Run::write_next`), as the native
/// window's Next does (`chk.swap_columns`).
pub(super) struct WindowResult {
    chunk: Chunk,
    rows: usize,
    // A kept read's charge (`kept_bytes`, or the whole read without
    // passthrough), released with it, and its bytes.
    _charge: Option<tidb_tiforth_statement::RetainedBytes>,
    charged: usize,
    // Filled ahead of its Next (`Run::look_ahead`): the rest of its bytes,
    // released with it.
    _ahead: Option<tidb_tiforth_statement::RetainedBytes>,
    // The kept read's charge as the meters' probe saw it, released with it.
    #[cfg(test)]
    _probe: Option<kept_read_probe::Held>,
}

impl WindowResult {
    /// `result`, a result chunk of the `rows` rows of `fetch`, whose
    /// columns become its input columns.
    pub(super) fn of(mut result: Chunk, fetch: &mut Chunk, rows: usize) -> Result<Self, ExecError> {
        for slot in 0..fetch.num_cols() {
            result
                .make_ref_to(slot, fetch, slot)
                .map_err(ExecError::internal)?;
        }
        Ok(Self {
            chunk: result,
            rows,
            _charge: None,
            charged: 0,
            _ahead: None,
            #[cfg(test)]
            _probe: None,
        })
    }
}

/// The native window's result chunks the route keeps (Go `resultChunks`),
/// oldest first: one per read that returned rows (the window route) or per
/// sorted page (the partition window). Each Next returns the oldest, with
/// exactly its rows (`OutletState::per_read`). This holds because a
/// window's output rows are its input rows, one for one: in input order
/// for the window route -- TiForth's contract for every window it runs
/// here (ROW_NUMBER and the framed JSON_ARRAYAGG: "each row answered once,
/// in input order", tiforth-operator
/// tests/window/differential/ranking_paths.rs:564, `check_finished`) on
/// the route's one serial task -- and in TiForth's sorted order for the
/// partition window, whose input columns TiForth returns too. A count
/// that does not match (TiForth returns rows past the kept input, or ends
/// with kept rows unreturned) fails the statement: nothing is truncated,
/// padded or skipped.
#[derive(Default)]
pub(super) struct WindowResults(Mutex<VecDeque<WindowResult>>);

impl WindowResults {
    /// The result chunk of the rows TiForth receives next.
    pub(super) fn push(&self, result: WindowResult) {
        lock(&self.0).push_back(result);
    }

    /// The oldest result chunk, for a Next of `rows` TiForth rows.
    pub(super) fn pop(&self, rows: usize) -> Result<WindowResult, ExecError> {
        let mut results = lock(&self.0);
        let Some(oldest) = results.front() else {
            return Err(ExecError::internal(format!(
                "TiForth window returned {rows} rows past its input"
            )));
        };
        if oldest.rows != rows {
            return Err(ExecError::internal(format!(
                "TiForth window returned {rows} rows for a result chunk of {}",
                oldest.rows
            )));
        }
        Ok(results.pop_front().expect("the oldest result chunk"))
    }

    /// At the window's end: every kept row was returned.
    pub(super) fn finish(&self) -> Result<(), ExecError> {
        let left = self.pending_rows();
        if left > 0 {
            return Err(ExecError::internal(format!(
                "TiForth window ended with {left} of its input rows unreturned"
            )));
        }
        Ok(())
    }

    /// Drops the kept result chunks (Open, Close, or a run that stopped
    /// early).
    pub(super) fn clear(&self) {
        lock(&self.0).clear();
    }

    /// The rows kept and not yet returned.
    pub(super) fn pending_rows(&self) -> usize {
        lock(&self.0).iter().map(|result| result.rows).sum()
    }

    /// Calls `see` on each kept result chunk after the first `skip`, oldest
    /// first: the window route's reads, whose columns its result chunks
    /// are (`WindowResult::of`). Mutable so that `see` may alias those
    /// columns (`NativeFetches::see`); it changes no value.
    pub(super) fn each_from(
        &self,
        skip: usize,
        mut see: impl FnMut(&mut Chunk) -> Result<(), ExecError>,
    ) -> Result<(), ExecError> {
        lock(&self.0)
            .iter_mut()
            .skip(skip)
            .try_for_each(|result| see(&mut result.chunk))
    }
}

/// An edge of a ROWS frame as the native PipelinedWindowExec computes it
/// from the current row's index in its partition (`pipelined_window.rs`
/// `get_start` / `get_end`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RowsEdge {
    Preceding(usize),
    CurrentRow,
    Following(usize),
}

impl RowsEdge {
    /// Go `getStart`: the frame's first row of row `row`.
    fn start(self, row: usize) -> usize {
        match self {
            Self::Preceding(rows) => row.saturating_sub(rows),
            Self::CurrentRow => row,
            // Native `get_start` adds with `wrapping_add`.
            Self::Following(rows) => row.wrapping_add(rows),
        }
    }

    /// Go `getEnd`: the row after the frame's last of row `row`.
    fn end(self, row: usize) -> usize {
        match self {
            Self::Preceding(rows) if row >= rows => row - rows + 1,
            Self::Preceding(_) => 0,
            Self::CurrentRow => row.saturating_add(1),
            // Native `get_end` adds with `wrapping_add`.
            Self::Following(rows) => row.wrapping_add(rows).wrapping_add(1),
        }
    }
}

/// How far the native window the route replaces fetches before its Next
/// returns a result chunk (`NativeFetches::target`), by the executor it
/// builds (`tidb_executor_windows::build`, pipelined as the statement's
/// `tidb_enable_pipelined_window_function`) and its frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FetchRule {
    /// Through the fetch that shows where the partition of the chunk's last
    /// row ends: the WindowExec, whose Next consumes whole partitions
    /// (`window.rs` `consume_one_group`: `meet_last_group` fetches while the
    /// partition reaches the fetched chunk's end); and the
    /// PipelinedWindowExec over a frame with an unbounded edge, which
    /// produces no row of a partition before its end (an unbounded end:
    /// `get_end` is `row_cnt`, `enough_to_produce` needs `whole`) or drops
    /// none before then (an unbounded start: `produce` drops below
    /// `last_start_row`, 0, so `first_result_chunk_not_ready` holds until
    /// `reset`), or a RANGE frame without ORDER BY (every row a peer).
    Partitions,
    /// The PipelinedWindowExec over a ROWS frame of bounded edges: a chunk
    /// is ready once its last row is produced and dropped
    /// (`first_result_chunk_not_ready`), a row is produced once the row past
    /// its frame is fetched or its partition ended (`enough_to_produce`),
    /// and a row is dropped once a row whose frame starts past it is
    /// produced (`produce`'s `extend`), or its partition ends (`reset`).
    Rows { start: RowsEdge, end: RowsEdge },
    /// The PipelinedWindowExec over a RANGE frame of bounded edges, whose
    /// edges compare ORDER BY values: its Nexts are replayed over the pages
    /// seen (`RangeFetches`), each edge by native's own RANGE code
    /// (`tidb_executor_windows::RangeFrameWindowProcessor`).
    Range,
}

impl FetchRule {
    /// The rule of the native window over `frame` (`ordered`: with ORDER BY
    /// keys), `pipelined` or not.
    pub(super) fn of(
        frame: Option<&tidb_planner_core_operator_logicalop::window::WindowFrame>,
        ordered: bool,
        pipelined: bool,
    ) -> Self {
        use tidb_planner_core_operator_logicalop::window::{BoundType, FrameBound, FrameType};
        // `build_window`: no frame is the whole partition.
        let Some(frame) = frame.filter(|_| pipelined) else {
            return Self::Partitions;
        };
        // `frame_bound`: an absent edge is unbounded on its side.
        let edge = |bound: Option<&FrameBound>| {
            let bound = bound.filter(|bound| !bound.unbounded)?;
            let rows = usize::try_from(bound.num).unwrap_or(usize::MAX);
            Some(match bound.bound_type {
                BoundType::Preceding => RowsEdge::Preceding(rows),
                BoundType::CurrentRow => RowsEdge::CurrentRow,
                BoundType::Following => RowsEdge::Following(rows),
            })
        };
        match (edge(frame.start.as_ref()), edge(frame.end.as_ref())) {
            (Some(start), Some(end)) if frame.frame_type == FrameType::Rows => {
                Self::Rows { start, end }
            }
            (Some(_), Some(_)) if ordered => Self::Range,
            _ => Self::Partitions,
        }
    }
}

/// What a window route mirrors of its native window's fetches: the native
/// window's PARTITION BY over its child's columns, compared by native's own
/// group checker under the statement's context (so collation and NULL
/// equality are native's), and its `FetchRule`; for `FetchRule::Range` its
/// ORDER BY and frame, of which native sets up the RANGE edges
/// (`tidb_executor_windows::range_frame_processor`).
#[derive(Clone)]
pub(super) struct NativeFetchPlan {
    partition_by: Vec<tidb_expr::expression::Expression>,
    rule: FetchRule,
    ctx: crate::StmtContext,
    range: Option<(
        Vec<(tidb_expr::column::Column, bool)>,
        tidb_planner_core_operator_logicalop::window::WindowFrame,
    )>,
}

impl NativeFetchPlan {
    /// The native window `plan` builds under `ctx`, its expressions over
    /// the window's child (the route's reads, or the Sort's rows).
    pub(super) fn new(
        plan: &tidb_executor_windows::WindowPlan,
        ctx: &crate::StmtContext,
    ) -> Result<Self, ExecError> {
        Self::of(
            plan.partition_by.clone(),
            plan.order_by.clone(),
            plan.frame.as_ref(),
            ctx.enable_pipelined_window_exec(),
            ctx,
        )
    }

    /// A RANGE frame's edges are set up here once, as native's builder
    /// sets them up (`range_frame_processor`): a frame native refuses
    /// fails here, and the route is not bound.
    pub(super) fn of(
        partition_by: Vec<tidb_expr::expression::Expression>,
        order_by: Vec<(tidb_expr::column::Column, bool)>,
        frame: Option<&tidb_planner_core_operator_logicalop::window::WindowFrame>,
        pipelined: bool,
        ctx: &crate::StmtContext,
    ) -> Result<Self, ExecError> {
        let rule = FetchRule::of(frame, !order_by.is_empty(), pipelined);
        let range = match (rule, frame) {
            (FetchRule::Range, Some(frame)) => {
                tidb_executor_windows::range_frame_processor(ctx, &order_by, frame.clone())?;
                Some((order_by, frame.clone()))
            }
            _ => None,
        };
        Ok(Self {
            partition_by,
            rule,
            ctx: ctx.clone(),
            range,
        })
    }
}

/// What a window route's writer does next in a Next that returned a result
/// chunk (`NativeFetches::step`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FetchStep {
    /// The native window's Next made all its fetches: it returns.
    Done,
    /// It makes the next fetch.
    Fetch,
    /// It looks at the rows of the fetch after the pages seen, which it
    /// made.
    See,
}

/// The native window's fetches over the pages a window route delivers,
/// each page one native result chunk (a read, or a sorted page), numbered
/// from 1; the fetch after the last page, which ends the input, is the
/// last page's number plus one. It sees each page's rows in order, splits
/// them by native's group checker (`VecGroupChecker`, as `window.rs` and
/// `pipelined_window.rs` do), and answers which fetch the native window's
/// Next has made by the time it returns a page's result chunk. It keeps
/// the pages from the last one asked about on, and the partition starts
/// from that page's last row's on: one page's at most, past the pages it
/// must see (each answer needs at most the page holding the partition end
/// or the frame's row after the last asked about).
pub(super) struct NativeFetches {
    rule: FetchRule,
    checker: tidb_executor_internal_vecgroupchecker::VecGroupChecker,
    ctx: crate::StmtContext,
    // The rows of each page seen from page `first_page` on, its first row
    // the input's row `first_row`.
    pages: VecDeque<usize>,
    first_page: usize,
    first_row: usize,
    // The rows seen.
    rows: usize,
    // The pages seen.
    seen: usize,
    // The first row of each partition seen, from the one holding the last
    // row of the page last asked about on.
    starts: VecDeque<usize>,
    // Every page there is, once the input ended.
    total: Option<usize>,
    // The rows of the pages after those seen, known before they are seen
    // (`NativeFetches::unseen`).
    unseen: VecDeque<usize>,
    // `FetchRule::Range`: the native window's Nexts replayed; `pages` and
    // `starts` stay empty.
    range: Option<RangeFetches>,
}

impl NativeFetches {
    pub(super) fn new(plan: &NativeFetchPlan) -> Result<Self, ExecError> {
        let range = match &plan.range {
            Some((order_by, frame)) => Some(RangeFetches::new(
                tidb_executor_windows::range_frame_processor(&plan.ctx, order_by, frame.clone())?,
                // Native's evaluation, its warnings apart: the route's are
                // TiForth's comparison's, as before.
                plan.ctx.with_isolated_warnings(),
                order_by
                    .iter()
                    .filter_map(|(column, _)| usize::try_from(column.index).ok())
                    .max()
                    .map_or(0, |last| last + 1),
            )),
            None => None,
        };
        Ok(Self {
            rule: plan.rule,
            checker: tidb_executor_internal_vecgroupchecker::VecGroupChecker::new(
                plan.partition_by.clone(),
            ),
            ctx: plan.ctx.clone(),
            pages: VecDeque::new(),
            first_page: 1,
            first_row: 0,
            rows: 0,
            seen: 0,
            starts: VecDeque::new(),
            total: None,
            unseen: VecDeque::new(),
            range,
        })
    }

    /// The pages seen.
    pub(super) fn seen(&self) -> usize {
        self.seen
    }

    /// The next page, `chunk`: where its partitions start, by the native
    /// window's group checker (Go `splitIntoGroups`: its first group
    /// continues the page before's when their boundary keys are equal).
    /// `FetchRule::Range` keeps the split for its replay, and the page's
    /// input columns, aliased (`RangeFetches::see`).
    pub(super) fn see(&mut self, chunk: &mut Chunk) -> Result<(), ExecError> {
        let rows = chunk.num_rows();
        if rows == 0 {
            return Ok(());
        }
        let first = self.rows;
        let same = self.checker.split_into_groups(&self.ctx, chunk)?;
        if let Some(range) = &mut self.range {
            let mut groups = VecDeque::new();
            while !self.checker.is_exhausted() {
                groups.push_back(self.checker.get_next_group());
            }
            range.see(chunk, same, groups);
        } else {
            if first == 0 || !same {
                self.starts.push_back(first);
            }
            while !self.checker.is_exhausted() {
                let (begin, _) = self.checker.get_next_group();
                if begin > 0 {
                    self.starts.push_back(first + begin);
                }
            }
            self.pages.push_back(rows);
        }
        self.rows += rows;
        self.seen += 1;
        self.unseen.pop_front();
        Ok(())
    }

    /// The input ended after `pages` pages.
    pub(super) fn end(&mut self, pages: usize) {
        self.total = Some(pages);
    }

    /// The rows of the pages after those seen, oldest first, known before
    /// their rows are: the partition window's sorted pages, every one known
    /// once its child ended (`Source::read_kept`). With them a target that
    /// turns on no key of those pages is known without looking at them.
    pub(super) fn unseen(&mut self, rows: impl IntoIterator<Item = usize>) {
        self.unseen = rows.into_iter().collect();
    }

    /// Given the fetches made so far (`fetched`, the first page's
    /// included), what the Next that returns page `page`'s result chunk
    /// does next: the native window's Next fetches through `target`'s
    /// fetch before it returns; it looks at one more page while the target
    /// is not known. `FetchRule::Range` replays native's Nexts instead
    /// (`RangeFetches::target`), whose RANGE edges may fail (an overflow in
    /// an edge's `plus` or `minus`): that fails this Next, as native's Next
    /// fails at that edge.
    pub(super) fn step(&mut self, page: usize, fetched: usize) -> Result<FetchStep, ExecError> {
        let target = match self.range.as_mut() {
            Some(range) => range.target(page, self.total)?,
            None => self.target(page),
        };
        Ok(match target {
            Some(target) if fetched < target => FetchStep::Fetch,
            Some(_) => FetchStep::Done,
            None if fetched <= self.seen() => FetchStep::Fetch,
            None => FetchStep::See,
        })
    }

    /// Charges what the RANGE replay holds past the route's own pages
    /// (`RangeFetches::charge`).
    pub(super) fn charge(&mut self, statement: &crate::StatementMemory) -> Result<(), ExecError> {
        match self.range.as_mut() {
            Some(range) => range.charge(statement),
            None => Ok(()),
        }
    }

    /// The last fetch the native window has made when its Next returns
    /// page `page`'s result chunk; None while that turns on a page not seen
    /// yet. Asked for each page in order: the pages before it are forgotten.
    ///
    /// Let `last` be the page's last row and `[begin, end)` its partition
    /// (`end` the input's row count when the partition is the input's
    /// last). The fetch made last is the one of the page holding:
    /// - `Partitions`: row `end` (WindowExec: the partition is consumed and
    ///   `meet_last_group` fetches once more when it ends at a fetch's end,
    ///   whose first group then differs; the fetch that ends the input when
    ///   it is the last);
    /// - `Rows`: row `end` if the row whose production drops `last`
    ///   (`freed`: `last` itself for a FOLLOWING start, the row after it
    ///   for CURRENT ROW, `last + n + 1` for `n PRECEDING`) is past the
    ///   partition (`reset` drops it once the next partition shows); else
    ///   the row that row's production needs (`enough_to_produce`: its
    ///   index in the partition, its frame's start and its frame's end
    ///   below the rows fetched of the partition), or row `end` if that is
    ///   past the partition (`whole`). The rows before `freed` need no more
    ///   (the edges grow with the row), and a Next fetches only while its
    ///   current row cannot be produced (`get_rows_in_partition`, one page
    ///   at a time). While the partition's end is not seen, that row is on
    ///   the page after those seen if the row needed is (`unseen`);
    /// - `Range`: none here (`RangeFetches::target`).
    pub(super) fn target(&mut self, page: usize) -> Option<usize> {
        if page < self.first_page || page > self.seen() || self.rule == FetchRule::Range {
            return None;
        }
        while self.first_page < page {
            let rows = self.pages.pop_front().expect("a seen page");
            self.first_page += 1;
            self.first_row += rows;
        }
        let last = self.first_row + self.pages[0] - 1;
        while self.starts.get(1).is_some_and(|&start| start <= last) {
            self.starts.pop_front();
        }
        let begin = *self.starts.front()?;
        let all_seen = self.total.is_some_and(|total| total <= self.seen());
        let end = self
            .starts
            .get(1)
            .copied()
            .or_else(|| all_seen.then_some(self.rows));
        let row = match self.rule {
            FetchRule::Range => return None,
            FetchRule::Partitions => end?,
            FetchRule::Rows { start, end: edge } => {
                let freed = match start {
                    RowsEdge::Following(_) => last,
                    RowsEdge::CurrentRow => last + 1,
                    RowsEdge::Preceding(rows) => last.saturating_add(rows).saturating_add(1),
                };
                match end {
                    Some(end) if freed >= end => end,
                    _ => {
                        let at = freed - begin;
                        let needed =
                            begin.saturating_add(at.max(edge.end(at)).max(start.start(at)));
                        match end {
                            Some(end) => needed.min(end),
                            None if needed < self.rows => needed,
                            // The partition goes on past the rows seen, so
                            // the row is at least the first unseen one, and
                            // at most `needed`: if both are on the next page,
                            // that page holds it, whatever its keys.
                            None if self
                                .unseen
                                .front()
                                .is_some_and(|&rows| needed < self.rows + rows) =>
                            {
                                self.rows
                            }
                            None => return None,
                        }
                    }
                }
            }
        };
        Some(self.page_of(row))
    }

    /// The page holding row `row`; past the rows seen, the fetch that ends
    /// the input.
    fn page_of(&self, row: usize) -> usize {
        let mut first = self.first_row;
        for (index, rows) in self.pages.iter().enumerate() {
            if row < first + rows {
                return self.first_page + index;
            }
            first += rows;
        }
        self.seen() + 1
    }
}

/// A page of the window route's input the RANGE replay saw
/// (`RangeFetches::see`).
struct RangePage {
    // Its input columns through the last ORDER BY key, aliased from its
    // result chunk (`Chunk::prune`): no value is copied.
    chunk: Arc<Chunk>,
    rows: usize,
    // As native's group checker splits it (Go `splitIntoGroups`): whether
    // its first group continues the page before's, and its groups not yet
    // consumed (`get_next_group`).
    same: bool,
    groups: VecDeque<(usize, usize)>,
    // Go `dataInfo.accumulated`: the input's rows through this page, once
    // fetched.
    accumulated: u64,
    // The bytes it holds past its result chunk's (the alias, its handles,
    // its groups), charged at `WINDOW_LOOK_AHEAD` until it is dropped.
    bytes: usize,
    _charge: Option<tidb_tiforth_statement::RetainedBytes>,
}

/// The native PipelinedWindowExec's Nexts over a RANGE frame of bounded
/// edges (`FetchRule::Range`), replayed over the pages seen to count their
/// fetches (`pipelined_window.rs` `next`, `get_rows_in_partition`,
/// `enough_to_produce`, `produce`, `reset`). Its state is native's; each
/// frame edge is native's own RANGE code
/// (`RangeFrameWindowProcessor::get_start_offset` / `get_end_offset`, the
/// comparisons native's `get_start` / `get_end` make, over the rows of the
/// partition from `row_start` to `row_cnt`, resumed from native's
/// `max(last_*_row, staged_*_row)`). Only the window functions are not
/// evaluated: the route's are TiForth's. It holds the rows native holds,
/// from the oldest not dropped through the last consumed, as `RowRef`s into
/// its pages, and drops them where native's `produce` and `reset` do.
pub(super) struct RangeFetches {
    processor: Mutex<tidb_executor_windows::RangeFrameWindowProcessor>,
    ctx: crate::StmtContext,
    // The input columns a page keeps: through the last ORDER BY key.
    inputs: usize,
    // The pages seen and not dropped, page `first` first: those fetched,
    // then those not yet.
    pages: VecDeque<RangePage>,
    first: usize,
    // The pages fetched, and the fetches made (with the one that found the
    // input's end).
    fetched_pages: usize,
    fetches: usize,
    // The Nexts replayed, and the fetches made when the last returned.
    nexts: usize,
    returned: usize,
    // A replay that failed fails every later Next.
    failed: bool,
    // Native's.
    done: bool,
    // `data`: each fetched page's `remaining` and `accumulated`.
    data: VecDeque<(u64, u64)>,
    data_idx: usize,
    accumulated: u64,
    dropped: u64,
    row_to_consume: u64,
    new_partition: bool,
    cur_row_idx: u64,
    last_start_row: u64,
    last_end_row: u64,
    staged_start_row: u64,
    staged_end_row: u64,
    row_start: u64,
    rows: VecDeque<tidb_executor_windows::RowRef>,
    row_cnt: u64,
    whole: bool,
    // The bytes of `rows`', `data`'s and `pages`' buffers charged (their
    // capacities only grow), held until the replay is dropped.
    buffers_charged: usize,
    buffer_charge: Option<tidb_tiforth_statement::RetainedBytes>,
}

impl RangeFetches {
    fn new(
        processor: tidb_executor_windows::RangeFrameWindowProcessor,
        ctx: crate::StmtContext,
        inputs: usize,
    ) -> Self {
        Self {
            processor: Mutex::new(processor),
            ctx,
            inputs,
            pages: VecDeque::new(),
            first: 1,
            fetched_pages: 0,
            fetches: 0,
            nexts: 0,
            returned: 0,
            failed: false,
            done: false,
            data: VecDeque::new(),
            data_idx: 0,
            accumulated: 0,
            dropped: 0,
            row_to_consume: 0,
            new_partition: false,
            cur_row_idx: 0,
            last_start_row: 0,
            last_end_row: 0,
            staged_start_row: 0,
            staged_end_row: 0,
            row_start: 0,
            rows: VecDeque::new(),
            row_cnt: 0,
            whole: false,
            buffers_charged: 0,
            buffer_charge: None,
        }
    }

    /// The next page, `chunk`, as native's group checker split it (`same`,
    /// `groups`). Its input columns are aliased, not copied: they are the
    /// route's kept result chunk's (`WindowResult`), charged with it, and
    /// the replay drops a page's rows before the Next that returns the page
    /// ends (native returns a page once `produce` or `reset` dropped all its
    /// rows: `first_result_chunk_not_ready`), so no alias outlives the
    /// chunk's columns' charge.
    fn see(&mut self, chunk: &mut Chunk, same: bool, groups: VecDeque<(usize, usize)>) {
        let columns: Vec<usize> = (0..self.inputs.min(chunk.num_cols())).collect();
        let rows = chunk.num_rows();
        let alias = chunk.prune(&columns);
        let bytes = std::mem::size_of::<Chunk>()
            + 2 * std::mem::size_of::<usize>()
            + columns.len() * std::mem::size_of::<tidb_chunk::ColumnHandle>()
            + alias
                .sel()
                .map_or(0, |sel| sel.len() * std::mem::size_of::<usize>())
            + groups.capacity() * std::mem::size_of::<(usize, usize)>();
        self.pages.push_back(RangePage {
            chunk: Arc::new(alias),
            rows,
            same,
            groups,
            accumulated: 0,
            bytes,
            _charge: None,
        });
    }

    /// The fetches native has made when its Next returns page `page`
    /// (`NativeFetches::target`), every page there is being `total` once
    /// known: its Nexts replayed through that one. None while a Next needs
    /// the fetch of a page not seen: the replay stops before it changes
    /// anything, and runs again from there once the page is seen. A Next
    /// that fails (a RANGE edge's `plus` or `minus` overflows, as native's
    /// does at that edge) fails here; the rows held are dropped then.
    fn target(&mut self, page: usize, total: Option<usize>) -> Result<Option<usize>, ExecError> {
        if self.failed {
            return Err(ExecError::internal(
                "TiForth window route: the native RANGE frame's replay failed",
            ));
        }
        while self.nexts < page {
            match self.next(total) {
                Ok(true) => {
                    self.nexts += 1;
                    self.returned = self.fetches;
                }
                Ok(false) => return Ok(None),
                Err(error) => {
                    self.failed = true;
                    self.rows.clear();
                    self.pages.clear();
                    return Err(error);
                }
            }
        }
        Ok((self.nexts == page).then_some(self.returned))
    }

    /// Native's Next (`PipelinedWindowExec::next`), but for its window
    /// functions: whether it returned (false: it needs a page not seen).
    fn next(&mut self, total: Option<usize>) -> Result<bool, ExecError> {
        while self.first_result_chunk_not_ready() {
            let mut enough = self.enough_to_produce()?;
            if !enough {
                if !self.done && self.row_to_consume == 0 && !self.get_rows_in_partition(total) {
                    return Ok(false);
                }
                if self.done || self.new_partition {
                    // Go `finish`.
                    self.whole = true;
                    enough = self.enough_to_produce()?;
                    if enough {
                        continue;
                    }
                    self.new_partition = false;
                    self.reset();
                    if self.row_to_consume == 0 {
                        break;
                    }
                }
                self.row_cnt += self.row_to_consume;
                self.row_to_consume = 0;
            }
            if self.data.len() > self.data_idx && self.data[self.data_idx].0 != 0 {
                let remaining = self.data[self.data_idx].0;
                let produced = self.produce(remaining)?;
                self.data[self.data_idx].0 -= produced;
                if self.data[self.data_idx].0 == 0 {
                    self.data_idx += 1;
                }
            }
        }
        if self.data.pop_front().is_some() {
            self.data_idx = self.data_idx.saturating_sub(1);
        }
        Ok(true)
    }

    fn first_result_chunk_not_ready(&self) -> bool {
        if !self.done && self.data.is_empty() {
            return true;
        }
        self.data
            .front()
            .is_some_and(|&(remaining, accumulated)| remaining != 0 || accumulated > self.dropped)
    }

    /// The page native's group checker splits now, its last fetched.
    fn current(&mut self) -> Option<&mut RangePage> {
        let index = self.fetched_pages.checked_sub(self.first)?;
        self.pages.get_mut(index)
    }

    /// Go `getRowsInPartition`; false, before any change, when its fetch is
    /// of a page not seen and the input's end is not known.
    fn get_rows_in_partition(&mut self, total: Option<usize>) -> bool {
        let exhausted = self.current().is_none_or(|page| page.groups.is_empty());
        let seen = self.first - 1 + self.pages.len();
        // The fetch is past the pages seen: the input's end once every page
        // is seen, else not known yet.
        let past = exhausted && self.fetched_pages == seen;
        if past && total.is_none_or(|total| total > seen) {
            return false;
        }
        self.new_partition = !self.rows.is_empty();
        if exhausted {
            // Go `fetchChild`.
            self.fetches += 1;
            if past {
                self.done = true;
                return true;
            }
            self.fetched_pages += 1;
            let index = self.fetched_pages - self.first;
            let rows = self.pages[index].rows as u64;
            self.accumulated += rows;
            self.pages[index].accumulated = self.accumulated;
            self.data.push_back((rows, self.accumulated));
            if self.pages[index].same {
                self.new_partition = false;
            }
        }
        let Some(page) = self.current() else {
            return true;
        };
        let Some((begin, end)) = page.groups.pop_front() else {
            return true;
        };
        let chunk = Arc::clone(&page.chunk);
        self.row_to_consume += (end - begin) as u64;
        self.rows
            .extend((begin..end).map(|row| (Arc::clone(&chunk), row)));
        true
    }

    fn enough_to_produce(&mut self) -> Result<bool, ExecError> {
        if self.cur_row_idx >= self.row_cnt {
            return Ok(false);
        }
        if self.whole {
            return Ok(true);
        }
        let start = self.edge(true)?;
        let end = self.edge(false)?;
        Ok(end < self.row_cnt && start < self.row_cnt)
    }

    /// Go `getStart` (`start`) or `getEnd` of a RANGE frame: native's
    /// processor over the rows `row_start .. row_cnt`, the current row and
    /// the scan's resumption relative to `row_start` (never below it:
    /// `produce` drops below the last frame's start).
    fn edge(&mut self, start: bool) -> Result<u64, ExecError> {
        let base = self.row_start;
        let resume = if start {
            self.last_start_row.max(self.staged_start_row)
        } else {
            self.last_end_row.max(self.staged_end_row)
        };
        let rows = self.rows.make_contiguous();
        let len = usize::try_from(self.row_cnt - base)
            .unwrap_or(usize::MAX)
            .min(rows.len());
        let rows = &rows[..len];
        let processor = self
            .processor
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // The replay sets these fields rather than reading them: the
        // processor's offset methods scan from them, and the pipelined
        // window keeps that state itself (`cur_row_idx`, and its resume
        // point `max(last_*_row, staged_*_row)`) relative to `row_start`,
        // so each call positions the processor at the pipelined window's
        // own state, rebased to the rows it is asked over.
        processor.cur_row_idx = self.cur_row_idx - base;
        let row = base
            + if start {
                processor.last_start_offset = resume - base;
                processor.get_start_offset(&self.ctx, rows)?
            } else {
                processor.last_end_offset = resume - base;
                processor.get_end_offset(&self.ctx, rows)?
            };
        if start {
            self.staged_start_row = row;
        } else {
            self.staged_end_row = row;
        }
        Ok(row)
    }

    /// Go `produce`, its rows' frames only.
    fn produce(&mut self, mut remained: u64) -> Result<u64, ExecError> {
        let mut produced = 0;
        while remained > 0 {
            if !self.enough_to_produce()? {
                break;
            }
            let start = self.edge(true)?.min(self.row_cnt);
            let end = self.edge(false)?.min(self.row_cnt);
            self.cur_row_idx += 1;
            (self.last_start_row, self.last_end_row) = (start, end);
            produced += 1;
            remained -= 1;
        }
        let extend = self
            .cur_row_idx
            .min(self.last_end_row)
            .min(self.last_start_row);
        if extend > self.row_start {
            self.drop_rows(extend - self.row_start);
            self.row_start = extend;
        }
        Ok(produced)
    }

    /// Go `reset`.
    fn reset(&mut self) {
        (self.last_start_row, self.last_end_row) = (0, 0);
        (self.staged_start_row, self.staged_end_row) = (0, 0);
        self.cur_row_idx = 0;
        self.whole = false;
        self.drop_rows(self.row_cnt - self.row_start);
        self.row_start = 0;
        self.row_cnt = 0;
    }

    /// Drops the oldest `rows` rows held, as native drops them, and the
    /// pages fetched none of whose rows is held any more.
    fn drop_rows(&mut self, rows: u64) {
        self.dropped += rows;
        self.rows.drain(
            ..usize::try_from(rows)
                .unwrap_or(usize::MAX)
                .min(self.rows.len()),
        );
        while self.fetched_pages >= self.first
            && self
                .pages
                .front()
                .is_some_and(|page| page.groups.is_empty() && page.accumulated <= self.dropped)
        {
            self.pages.pop_front();
            self.first += 1;
        }
    }

    /// Charges the pages seen since, and the growth of its buffers, at
    /// `WINDOW_LOOK_AHEAD`; a page's charge goes with the page.
    fn charge(&mut self, statement: &crate::StatementMemory) -> Result<(), ExecError> {
        let retain = |bytes: usize| {
            tidb_tiforth_statement::retain_bytes_on(statement, bytes, WINDOW_LOOK_AHEAD, None)
                .map_err(|error| diagnostic(statement, error))
        };
        for page in self.pages.iter_mut().filter(|page| page._charge.is_none()) {
            page._charge = Some(retain(page.bytes)?);
        }
        let buffers = self.rows.capacity() * std::mem::size_of::<tidb_executor_windows::RowRef>()
            + self.data.capacity() * std::mem::size_of::<(u64, u64)>()
            + self.pages.capacity() * std::mem::size_of::<RangePage>();
        if buffers > self.buffers_charged {
            let grown = buffers - self.buffers_charged;
            let mut charge = retain(grown)?;
            match self.buffer_charge.as_mut() {
                Some(held) => charge.transfer_to(held, grown),
                None => self.buffer_charge = Some(charge),
            }
            self.buffers_charged = buffers;
        }
        Ok(())
    }
}

/// A window route's mirror of its native window's fetches within each Next
/// (`Run::look_ahead`): the pages it took from its outlet, the result
/// chunks a Next returned, the partition window's fetches of the sorted
/// rows, and the result chunks a Next filled for later Nexts, oldest first.
pub(super) struct LookAhead {
    fetches: NativeFetches,
    // The partition window: its fetches are of the sorted rows
    // (`Source::fetch_after_delivery`), whose rows it sees once written.
    // Else the fetches are the reads, seen at the read.
    sorted: bool,
    taken: usize,
    delivered: usize,
    // The native window's fetches made by now: the partition window's
    // fetches of the sorted rows, counted as taken; the window's reads that
    // ran, the one that ended them included (`LookAhead::note_end`).
    fetched: usize,
    filled: VecDeque<WindowResult>,
}

impl LookAhead {
    pub(super) fn new(plan: &NativeFetchPlan, sorted: bool) -> Result<Self, ExecError> {
        Ok(Self {
            fetches: NativeFetches::new(plan)?,
            sorted,
            taken: 0,
            delivered: 0,
            // The partition window takes its first fetch of the sorted rows
            // when its child ends (`Source::read_kept`).
            fetched: usize::from(sorted),
            filled: VecDeque::new(),
        })
    }

    /// The window route's reads not seen yet, kept in `results` (its pages
    /// not taken), oldest first.
    fn see_reads(&mut self, results: &WindowResults) -> Result<(), ExecError> {
        if self.sorted {
            return Ok(());
        }
        let skip = self.fetches.seen().saturating_sub(self.taken);
        let fetches = &mut self.fetches;
        results.each_from(skip, |chunk| fetches.see(chunk))
    }

    /// What the outlet knows of the pages not taken (`Outlet::read_state`).
    /// Once the reads ended, every page there is: those taken and those
    /// registered after them. The partition window's pages registered and
    /// not taken are those not seen (it sees each page as it is written),
    /// whose rows are known. The window's reads that ran: the pages taken,
    /// those registered after them, and the one that ended them (the one
    /// after the last page taken among them, which a page waits for,
    /// `Outlet::take_rows`). A read registers after its result chunk is
    /// kept (`Source::read_kept`), so the reads seen after this are at least
    /// those registered now.
    fn note_end(&mut self, outlet: &Outlet) {
        let (pending, ended) = outlet.read_state();
        let ran = self.taken + pending.len();
        if ended {
            self.fetches.end(ran);
        }
        if self.sorted {
            self.fetches.unseen(pending);
        } else {
            self.fetched = ran + usize::from(ended);
        }
    }
}

/// A window run's delivery (`Run::write_next`): each Next returns the
/// oldest of `results`, into which it writes the TiForth rows it took, or
/// the oldest result chunk an earlier Next filled (`ahead`).
pub(super) struct WindowDelivery {
    pub(super) results: Arc<WindowResults>,
    /// The window route: only its pages' last column, the window
    /// function's (of the one field here), converts, into the result
    /// chunk's column `slot`; the input columns are the read's own, so only
    /// the window column's declared NOT NULL field is checked at receipt
    /// (`write_page_column`). None: the partition window, whose pages carry
    /// every output column in TiForth's order, all converted and all
    /// checked (its input columns are the fetches' the native Sort fills,
    /// with TiForth's values). Its parent is always a full Sort
    /// (`physical_builder` marks the route only under one), which reads
    /// every page before any LIMIT above it, so each page's rows reached
    /// the check before #229 too.
    pub(super) result_column: Option<(SchemaRef, usize)>,
    /// The native window's fetches within each Next (`Run::look_ahead`).
    pub(super) ahead: LookAhead,
}

impl WindowDelivery {
    /// The result chunk of the TiForth rows `taken`, which are its rows:
    /// the oldest kept one, its rows written into it (only the window
    /// column, or every column: `result_column`). The window route's
    /// native group checker sees each read before its chunk goes; the
    /// partition window's sees the sorted rows once written.
    fn write(
        &mut self,
        taken: &[(OutputPage, std::ops::Range<usize>)],
        output: PageOutput<'_>,
        types: &[FieldType],
        output_check: &OutputCheck,
        boundary: &Boundary,
    ) -> Result<WindowResult, ExecError> {
        let rows = taken.iter().map(|(_, rows)| rows.len()).sum::<usize>();
        self.ahead.see_reads(&self.results)?;
        let mut result = self.results.pop(rows)?;
        for (page, rows) in taken {
            match &self.result_column {
                Some((field, slot)) => write_page_column(
                    &page.batch,
                    rows.clone(),
                    field,
                    types,
                    &mut result.chunk,
                    output_check,
                    *slot,
                    boundary,
                )?,
                None => write_page(
                    &page.batch,
                    rows.clone(),
                    output,
                    types,
                    &mut result.chunk,
                    output_check,
                    boundary,
                )?,
            }
        }
        if self.ahead.sorted {
            self.ahead.fetches.see(&mut result.chunk)?;
        }
        self.ahead.taken += 1;
        Ok(result)
    }

    /// Takes the next result chunk's rows from `outlet` and writes them
    /// into it, for a later Next, as the native window's Next fills the
    /// result chunks of the fetches it made (`Run::look_ahead`). The chunk
    /// is charged from here until the Next that returns it
    /// (`WINDOW_LOOK_AHEAD`: its bytes past its read's charge; all of them
    /// for the partition window's), before TiForth's pages go. Whether
    /// there were rows to take.
    #[allow(clippy::too_many_arguments)]
    fn fill_next(
        &mut self,
        outlet: &Outlet,
        proof: &mut Proof,
        statement: &crate::StatementMemory,
        output: PageOutput<'_>,
        types: &[FieldType],
        output_check: &OutputCheck,
        boundary: &Boundary,
    ) -> Result<bool, ExecError> {
        let Some(taken) = outlet.take_rows(0, proof)? else {
            return Ok(false);
        };
        let mut result = self.write(&taken, output, types, output_check, boundary)?;
        let bytes = usize::try_from(result.chunk.memory_usage())
            .unwrap_or(0)
            .saturating_sub(result.charged);
        result._ahead = Some(
            tidb_tiforth_statement::retain_bytes_on(statement, bytes, WINDOW_LOOK_AHEAD, None)
                .map_err(|error| diagnostic(statement, error))?,
        );
        self.ahead.filled.push_back(result);
        drop(taken);
        Ok(true)
    }
}

/// The window route's passthrough columns (Joe 9d19e00e): the input
/// columns the window does not read stay native and skip TiForth. They are
/// the kept read's own columns in its result chunk ([`WindowResult`]).
pub(super) struct Passthrough {
    /// The input slots TiForth reads (`WindowBinding::sent`).
    sent: Arc<[usize]>,
    /// The input slots that pass around TiForth.
    kept: Vec<usize>,
}

impl Passthrough {
    pub(super) fn new(sent: Arc<[usize]>, inputs: usize) -> Self {
        let kept = (0..inputs).filter(|slot| !sent.contains(slot)).collect();
        Self { sent, kept }
    }
}

fn close_sources(sources: &[Arc<Mutex<Source>>]) -> Result<(), ExecError> {
    let mut first_error = Ok(());
    for source in sources {
        let closed = tidb_driver_error::panic_recovery::recover_executor_panic(|| {
            let mut source = lock(source);
            source.input.take();
            source.reader.close()
        });
        if first_error.is_ok() {
            first_error = closed;
        }
    }
    first_error
}

pub(super) fn native_reader(
    reader: &mut Box<dyn Executor>,
) -> &mut crate::table_reader::TableReaderExecutor {
    reader
        .union_scan_reader()
        .and_then(|reader| reader.downcast_mut())
        .expect("push binding requires an unopened ordinary TableReader")
}

// The native reader retains its own Next meter. These three executors instead
// run as BP pipes: reader I/O on another worker and outlet fetches on the writer
// cannot measure their parent/child boundaries with nested Next calls.
#[derive(Clone, Default)]
struct StageMeters {
    selection: Option<Ruv2NextCache>,
    limit: Option<Ruv2NextCache>,
    projection: Option<Ruv2NextCache>,
    // The Selection's and the LIMIT's basic stats, when collected (#17).
    selection_stats: Option<Arc<super::super::tiforth_route_stats::SegmentStats>>,
    limit_stats: Option<Arc<super::super::tiforth_route_stats::SegmentStats>>,
    // The LIMIT's output columns, where not its input's.
    limit_cols: Option<usize>,
}

impl StageMeters {
    /// `pages`: the pages the Selection and the LIMIT handed up.
    fn record(
        &self,
        stages: StageCounts,
        limit_rows: Option<usize>,
        pages: (usize, usize),
        input_cols: usize,
        output_cols: usize,
    ) {
        // Each stage's pages and rows, its end one more page (as a native
        // Next that returns no row).
        if let Some(stats) = &self.selection_stats {
            stats.handed_up(pages.0 + 1, stages.kept_rows);
        }
        if let (Some(stats), Some(emitted)) = (&self.limit_stats, limit_rows) {
            stats.handed_up(pages.1 + 1, emitted);
        }
        // Each of its input's and its output's rows and columns.
        let record =
            |cache: &Option<Ruv2NextCache>, input: (usize, usize), output: (usize, usize)| {
                if let Some(cache) = cache {
                    add_ruv2_executor_metric_cached(
                        &cache.metrics,
                        cache.info,
                        &cache.recorder,
                        input.0 as i64,
                        output.0 as i64,
                        calc_cell_count(input.0, input.1),
                        calc_cell_count(output.0, output.1),
                    );
                }
            };
        let limit_cols = self.limit_cols.unwrap_or(input_cols);
        record(
            &self.selection,
            (stages.input_rows, input_cols),
            (stages.kept_rows, input_cols),
        );
        if let Some(emitted) = limit_rows {
            // A final survivor run may be longer than the remaining LIMIT.
            record(
                &self.limit,
                (stages.kept_rows, input_cols),
                (emitted, limit_cols),
            );
        }
        // Projection is 1:1. Native Next charges its input and output only
        // after projection succeeds; a child can have handed it more rows.
        record(
            &self.projection,
            (stages.projected_rows, limit_cols),
            (stages.projected_rows, output_cols),
        );
    }
}

enum PushBinding {
    Projection(Binding),
    Window(window::WindowBinding),
    PartitionWindow(partition_window::PartitionWindowBinding),
}

impl PushBinding {
    fn page_output(&self) -> PageOutput<'_> {
        match self {
            Self::Projection(binding) => binding.page_output(),
            // Only the input columns can be decimal. The added column
            // is ROW_NUMBER or JSON_ARRAYAGG.
            Self::Window(binding) => PageOutput::original(&binding.output),
            Self::PartitionWindow(binding) => PageOutput::original(&binding.window.output),
        }
    }
}

pub(super) struct SqlPush {
    tcp_probe: Option<Arc<crate::tiforth_window_tcp_probe::Probe>>,
    meta: ExecutorMeta,
    binding: PushBinding,
    statement: crate::StatementMemory,
    // Whether `statement` is in the host-parity trace subject, asked when the
    // executor opens rather than on every Next.
    joins_subject: Option<bool>,
    sources: Vec<Arc<Mutex<Source>>>,
    dop: usize,
    // A projection run of several tasks releases its outputs in input
    // order, as the native ProjectionExec's workers do (`tiforth_tasks`).
    ordered: bool,
    // The native ProjectionExec's workers, whose charge the projection
    // takes (`NativeCharge`); None: as many as `dop` stands for.
    native_workers: Option<usize>,
    // An open projection run's one charge, and the floor its first Next
    // sets (the native parallel path's chunks).
    floor: Option<Arc<ChargeFloor>>,
    first_next_floor: Option<i64>,
    // A projection run of several tasks: its input, whose reads are held
    // from Open until the first Next (`open_on_runner`).
    reads_held_until_next: Option<Arc<host_run::NativeInput<TiForthTypes>>>,
    reader_id: i32,
    projection_id: i32,
    limit: Option<(i32, NonZeroUsize)>,
    meters: StageMeters,
    // The partition window: the inner Sort's RU v2 recording (SortExec).
    sort_meter: Option<Ruv2NextCache>,
    // The rows its sources' reads returned, and of them the rows a Next
    // has charged as its input (the plain window).
    rows_read: Arc<std::sync::atomic::AtomicUsize>,
    charged_reads: usize,
    // The route's run, on the adapter's runner.
    runner: Option<host_run::StatementRound>,
    // The route's conversions in and out, which its root reports
    // (`RouteStats::boundary`).
    boundary: Arc<Boundary>,
    // Tests: called on each input of the Selection and of the Projection.
    #[cfg(test)]
    hooks: TestHooks,
}

#[cfg(test)]
#[derive(Default)]
pub(super) struct TestHooks {
    pub(super) selection: Option<Arc<dyn Fn(&Batch) + Send + Sync>>,
    pub(super) projection: Option<Arc<dyn Fn(&Batch) + Send + Sync>>,
    // The pull route's Projection returns to BP after this many rows.
    pub(super) projection_rows: Option<NonZeroUsize>,
    // The push route's Projection fails an input this returns an error for.
    pub(super) projection_failure:
        Option<Arc<dyn Fn(&Batch) -> Result<(), ArrowError> + Send + Sync>>,
    // A window opens with the Window TCP fixture's probe in its cancel arm.
    pub(super) window_tcp_cancel: bool,
}

#[cfg(test)]
pub(super) fn hooked(
    pipe: SharedPipeOp<TiForthTypes>,
    hook: Option<&Arc<dyn Fn(&Batch) + Send + Sync>>,
) -> SharedPipeOp<TiForthTypes> {
    match hook {
        Some(hook) => Arc::new(stages::HookPipe {
            inner: pipe,
            hook: hook.clone(),
        }),
        None => pipe,
    }
}

pub(super) fn executor(
    binding: Binding,
    reader: Box<dyn Executor>,
    second: Option<Box<dyn Executor>>,
    dop: usize,
    ordered: bool,
    native_workers: usize,
    meta: ExecutorMeta,
    ctx: &crate::StmtContext,
    reader_id: i32,
    projection_id: i32,
    limit: Option<(i32, NonZeroUsize)>,
    boundary: &Arc<Boundary>,
) -> Box<SqlPush> {
    let split = second.is_some();
    let scoped = ctx.clone().with_coprocessor_worker_scope();
    let rows_read = Arc::default();
    let limited = binding.below(binding.stages.len() - 1);
    let chunks = push_chunks(
        native_workers,
        limit,
        limited.map(|limited| limited.meta.ret_field_types()),
        &meta,
    );
    let mut sources = Vec::new();
    for (index, mut reader) in std::iter::once(reader).chain(second).enumerate() {
        let native = native_reader(&mut reader);
        if split {
            native.assign_tiforth_half(index == 1);
        }
        native.scope_tiforth_push_reads(&scoped, |client| Arc::new(ScopedClient(client)));
        // The split-range experiment's second range stands for no native
        // operator above the Selection: its own Selection's chunk only.
        let chunks = if index == 0 {
            chunks.clone()
        } else {
            ChildChunks::at_open(ChildChunk::Pooled)
        };
        sources.push(Arc::new(Mutex::new(Source::new(
            reader,
            chunks,
            boundary,
            // Both halves of a split scan read the one child.
            0,
            Arc::clone(&rows_read),
        ))));
    }
    let meter = |ty| Ruv2NextCache::new(ty, ctx.ruv2_metrics());
    let Some((selected, ..)) = binding.pushed() else {
        unreachable!("push binding requires a local Selection and Projection");
    };
    let meters = StageMeters {
        selection: selected.meter.clone(),
        limit: limit.and_then(|_| meter("*executor.LimitExec")),
        projection: meter("*executor.ProjectionExec"),
        limit_cols: binding.pushed_limit_columns().map(|columns| columns.len()),
        // Set by `cover` when the statement collects runtime stats.
        ..StageMeters::default()
    };
    Box::new(SqlPush {
        tcp_probe: None,
        dop,
        ordered,
        native_workers: Some(native_workers),
        floor: None,
        first_next_floor: None,
        reads_held_until_next: None,
        binding: PushBinding::Projection(binding),
        meta,
        statement: scoped.statement_memory(),
        joins_subject: None,
        reader_id,
        projection_id,
        limit,
        meters,
        sort_meter: None,
        rows_read,
        charged_reads: 0,
        sources,
        runner: None,
        boundary: boundary.clone(),
        #[cfg(test)]
        hooks: TestHooks::default(),
    })
}

/// The push route's chunks of its reader's rows (`ChildChunks`): the native
/// SelectionExec's from the pool at its Open (Go `open`'s
/// `TryNewCacheChunk`), which each read reuses; then, held, a covered
/// LIMIT's (its child the Selection, Go `LimitExec.open`) and a serial
/// ProjectionExec's (its child the LIMIT, of the LIMIT's init cap, else the
/// Selection), each from the pool at its Open. `limited`: the types of the
/// LIMIT's output, where not the Selection's.
pub(super) fn push_chunks(
    native_workers: usize,
    limit: Option<(i32, NonZeroUsize)>,
    limited: Option<&[FieldType]>,
    meta: &ExecutorMeta,
) -> ChildChunks {
    let mut held = Vec::new();
    if limit.is_some() {
        held.push(ChunkCap::Rows(meta.init_cap()));
    }
    if ChildChunk::of_projection(native_workers, meta) == ChildChunk::Pooled {
        // `build_limit`: the LIMIT's init cap is its count, at most a chunk.
        let rows = limit.map_or(meta.init_cap(), |(_, rows)| {
            rows.get().min(meta.max_chunk_size())
        });
        if let Some(types) = limited {
            return ChildChunks::at_open(ChildChunk::Pooled)
                .holding(meta, held)
                .holding_typed(meta, types.to_vec(), rows);
        }
        held.push(ChunkCap::Rows(rows));
    }
    ChildChunks::at_open(ChildChunk::Pooled).holding(meta, held)
}

/// The window routes' chunks of their reader's rows (`ChildChunks`): one
/// from the pool for every fetch, the fetch that ends the input included,
/// as the native WindowExec and PipelinedWindowExec (`fetch_child`, Go
/// `fetchChild`) and the SortExec a partition window replaces (Go
/// `fetchChunksUnparallel`); and, `pipelined`, the one the native
/// PipelinedWindowExec takes when it is built; and the native window's
/// own: its result chunk of `window`'s output after every fetch that
/// returned rows, and, `over_sort` (a partition window), its fetches of
/// the Sort's output too.
pub(super) fn window_chunks(
    pipelined: bool,
    window: &ExecutorMeta,
    over_sort: bool,
) -> ChildChunks {
    ChildChunks::per_read()
        .built_by_pipelined_window(pipelined)
        .with_window_results(window, over_sort)
}

impl SqlPush {
    /// The basic stats of the Selection and the LIMIT this push runs, when
    /// collected (#17).
    pub(super) fn cover(
        &mut self,
        selection: Option<Arc<super::super::tiforth_route_stats::SegmentStats>>,
        limit: Option<Arc<super::super::tiforth_route_stats::SegmentStats>>,
    ) {
        self.meters.selection_stats = selection;
        self.meters.limit_stats = limit;
    }
}

/// A single ordered child chunk stream feeds one Window pipe.
#[allow(clippy::too_many_arguments)]
pub(in crate::driver::physical_builder) fn window_executor(
    binding: window::WindowBinding,
    reader: Box<dyn Executor>,
    meta: ExecutorMeta,
    ctx: &crate::StmtContext,
    reader_id: i32,
    window_id: i32,
    tasks: NonZeroUsize,
    boundary: &Arc<Boundary>,
) -> Box<dyn Executor> {
    make_window_executor(
        PushBinding::Window(binding),
        reader,
        meta,
        ctx,
        reader_id,
        window_id,
        tasks,
        None,
        boundary,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::driver::physical_builder) fn partition_window_executor(
    binding: partition_window::PartitionWindowBinding,
    reader: Box<dyn Executor>,
    meta: ExecutorMeta,
    ctx: &crate::StmtContext,
    reader_id: i32,
    window_id: i32,
    sort_meter: Option<Ruv2NextCache>,
    boundary: &Arc<Boundary>,
) -> Box<dyn Executor> {
    // Its buckets are its tasks: the run takes them from the binding.
    make_window_executor(
        PushBinding::PartitionWindow(binding),
        reader,
        meta,
        ctx,
        reader_id,
        window_id,
        NonZeroUsize::MIN,
        sort_meter,
        boundary,
    )
}

#[allow(clippy::too_many_arguments)]
fn make_window_executor(
    binding: PushBinding,
    mut reader: Box<dyn Executor>,
    meta: ExecutorMeta,
    ctx: &crate::StmtContext,
    reader_id: i32,
    window_id: i32,
    tasks: NonZeroUsize,
    sort_meter: Option<Ruv2NextCache>,
    boundary: &Arc<Boundary>,
) -> Box<dyn Executor> {
    let scoped = ctx.clone().with_coprocessor_worker_scope();
    native_reader(&mut reader)
        .scope_tiforth_push_reads(&scoped, |client| Arc::new(ScopedClient(client)));
    let rows_read = Arc::default();
    let over_sort = matches!(binding, PushBinding::PartitionWindow(_));
    let chunks = window_chunks(ctx.enable_pipelined_window_exec(), &meta, over_sort);
    Box::new(SqlPush {
        tcp_probe: None,
        binding,
        meta,
        statement: scoped.statement_memory(),
        joins_subject: None,
        sources: vec![Arc::new(Mutex::new(
            Source::new(reader, chunks, boundary, 0, Arc::clone(&rows_read))
                .with_window_results(Arc::default()),
        ))],
        dop: tasks.get(),
        // The window keeps its own order (its partitions).
        ordered: false,
        native_workers: None,
        floor: None,
        first_next_floor: None,
        reads_held_until_next: None,
        reader_id,
        projection_id: window_id,
        limit: None,
        meters: StageMeters::default(),
        sort_meter,
        rows_read,
        charged_reads: 0,
        runner: None,
        boundary: boundary.clone(),
        #[cfg(test)]
        hooks: TestHooks::default(),
    })
}

pub(in crate::driver::physical_builder) fn is_window_reader(
    reader: &mut Box<dyn Executor>,
) -> bool {
    reader
        .union_scan_reader()
        .is_some_and(|native| native.is::<crate::table_reader::TableReaderExecutor>())
}

// Armed before the native reader opens (and creates its requests).
struct ReaderScope {
    statement: crate::StatementMemory,
    outlet: Arc<Outlet>,
    // The run's pipeline drivers, woken on KILL and stop.
    wakes: Mutex<Vec<GroupNotify>>,
    // Called on KILL, after the outlet is interrupted, on the KILL's own
    // stack: each only sets a flag and queues its work with
    // `Outlet::release_on_pool`.
    kills: Mutex<Vec<KillHook>>,
}

type KillHook = Arc<dyn Fn() + Send + Sync>;

impl ReaderScope {
    fn new(statement: crate::StatementMemory, outlet: Arc<Outlet>) -> Self {
        Self {
            statement,
            outlet,
            wakes: Mutex::default(),
            kills: Mutex::default(),
        }
    }

    fn on_kill(&self, hook: KillHook) {
        lock(&self.kills).push(hook);
    }

    fn register_wake(&self, wake: GroupNotify) {
        lock(&self.wakes).push(wake);
    }

    fn notify_partition(&self) {
        let wakes = lock(&self.wakes).clone();
        for wake in wakes {
            wake.notify();
        }
    }

    fn subscribe(self: &Arc<Self>) -> tidb_sqlkiller::KillSubscription {
        let scope = Arc::downgrade(self);
        self.statement.sql_killer().subscribe_kill(move |error| {
            if let Some(scope) = scope.upgrade() {
                scope.outlet.interrupt(error.into());
                let kills = lock(&scope.kills).clone();
                for kill in kills {
                    kill();
                }
                scope.statement.cancel_coprocessor_workers();
                scope.notify_partition();
            }
        })
    }
}

impl Drop for ReaderScope {
    fn drop(&mut self) {
        self.statement.cancel_coprocessor_workers();
    }
}

struct GroupJoin {
    remaining: usize,
}

struct ProducerGroup {
    outlet: Arc<Outlet>,
    statement: crate::StatementMemory,
    // BP tasks, for the end lines.
    tasks: usize,
    join: Mutex<GroupJoin>,
    complete: mpsc::Sender<()>,
    progress: PushProgress,
    meters: StageMeters,
    input_cols: usize,
    output_cols: usize,
}

impl ProducerGroup {
    /// Spawns one producer. It retires in `scope`, as its steps run: the
    /// group's end (the last retirement's lines) belongs to the statement's
    /// trace subject whichever thread polled the producer last.
    fn spawn(
        self: &Arc<Self>,
        scope: host_run::StepScope,
        producer: impl Future<Output = Result<(), ExecError>> + Send + 'static,
    ) {
        // Capture the statement's labels before submitting each independent poll.
        let producer = with_producer_labels(AssertUnwindSafe(producer).catch_unwind());
        let group = self.clone();
        let future = async move {
            let end = producer
                .await
                .unwrap_or_else(|_| Err(ExecError::internal("TiForth producer panicked")));
            scope.enter(|| group.retire(end));
        }
        .boxed();
        let task = Arc::new(HostTask {
            state: Mutex::new(PollState {
                future: Some(future),
                notified: false,
                scheduled: false,
            }),
            outlet: self.outlet.clone(),
        });
        self.outlet.register_producer(&task);
        HostTask::wake_by_ref(&task);
    }

    fn retire(&self, end: Result<(), ExecError>) {
        if let Err(error) = end {
            self.outlet.fail_producer(&self.statement, error);
        }
        let mut join = lock(&self.join);
        join.remaining -= 1;
        #[cfg(test)]
        {
            let mut state = lock(&self.outlet.state);
            state.retired_producers += 1;
            state.retired_in_subject.push((
                super::row_executor_trace::enabled(),
                std::thread::current().id(),
            ));
            drop(state);
            self.outlet.changed.notify_all();
        }
        if join.remaining != 0 {
            return;
        }
        // Only the last retirement publishes a terminal.
        drop(join);
        let (counts, limit_rows) = self.progress.snapshot();
        self.meters.record(
            counts,
            limit_rows,
            self.progress.pages(),
            self.input_cols,
            self.output_cols,
        );
        self.outlet.finish(self.tasks, counts);
        let _ = self.complete.send(());
        self.outlet.signal();
    }
}

struct Run {
    tcp_probe: Option<Arc<crate::tiforth_window_tcp_probe::Probe>>,
    scope: Arc<ReaderScope>,
    kill_subscription: Option<tidb_sqlkiller::KillSubscription>,
    done: mpsc::Receiver<()>,
    proof: Proof,
    output_check: OutputCheck,
    // A window run's result chunks: each Next returns one, with exactly its
    // rows (`WindowDelivery`).
    window: Option<WindowDelivery>,
}

impl Run {
    fn stop(&self, error: Option<ExecError>) {
        drop(self.scope.outlet.close(error));
        // A writer wake only reaches a blocked sink. A refill waiting on
        // transport must receive native cancellation BEFORE the producer join.
        self.scope.statement.cancel_coprocessor_workers();
        self.scope.notify_partition();
        if let Some(probe) = &self.tcp_probe {
            probe.disarm_on_stop();
        }
    }

    fn write_next(
        &mut self,
        statement: &crate::StatementMemory,
        output: PageOutput<'_>,
        types: &[FieldType],
        req: &mut Chunk,
        boundary: &Boundary,
    ) -> Result<(), ExecError> {
        check(statement)?;
        // A result chunk an earlier Next filled (`Run::look_ahead`), as the
        // native window's prepared chunk: this Next returns it and takes
        // nothing.
        if let Some(window) = self.window.as_mut() {
            if let Some(mut result) = window.ahead.filled.pop_front() {
                window.ahead.delivered += 1;
                req.swap_columns(&mut result.chunk);
                #[cfg(test)]
                if req.num_rows() > 0 {
                    after_write::run();
                }
                let returned =
                    check(statement).and_then(|()| lock(&self.scope.outlet.state).check_open());
                if returned.is_err() {
                    // As a failed write: no row (`req` holds the chunk's
                    // columns now, the chunk `req`'s).
                    req.reset();
                }
                return returned;
            }
        }
        let taken = self
            .scope
            .outlet
            .take_rows(req.required_rows(), &mut self.proof)?;
        let written = (|| {
            // The Window TCP fixture's hold, between the take and the write:
            // a hold that fails drops the taken pages unwritten. Before the
            // take it would stop the window short of its Yield: a filled
            // outlet accepts pages only while the writer waits in the take.
            if let Some(probe) = &self.tcp_probe {
                probe.hold_first_fetch(|| check(statement))?;
            }
            let Some(taken) = taken else {
                check(statement)?;
                lock(&self.scope.outlet.state).check_open()?;
                // The window's end: every kept input row was returned.
                return self
                    .window
                    .as_ref()
                    .map_or(Ok(()), |window| window.results.finish());
            };
            match self.window.as_mut() {
                None => {
                    for (page, rows) in taken {
                        write_page(
                            &page.batch,
                            rows,
                            output,
                            types,
                            req,
                            &self.output_check,
                            boundary,
                        )?;
                    }
                }
                // The native window's Next: its oldest result chunk, the
                // taken rows its window column (or, for the partition
                // window, all its columns, the input ones through the
                // fetch's), swapped into `req`, which the Next reset
                // (`SqlPush::next`). `req`'s columns go to the result
                // chunk, dropped with it (Go `SwapColumns`).
                Some(window) => {
                    let mut result =
                        window.write(&taken, output, types, &self.output_check, boundary)?;
                    window.ahead.delivered += 1;
                    req.swap_columns(&mut result.chunk);
                }
            }
            #[cfg(test)]
            if req.num_rows() > 0 {
                after_write::run();
            }
            check(statement)?;
            lock(&self.scope.outlet.state).check_open()
        })();
        if written.is_err() {
            // A failed Next delivers no row, as the pull route's, which
            // fails before it writes (#refine:#49 B2 PR4, ruling c1a10256
            // item 3): the pages written before the failure are dropped.
            req.reset();
        }
        written
    }
}

impl Run {
    /// A window run's Next returned a result chunk: before the native
    /// window's Next returns it, it fetches past it as far as its own
    /// condition needs (`NativeFetches::target`: WindowExec to the end of
    /// the chunk's last partition, PipelinedWindowExec to the row its frame
    /// needs), so this Next makes the same fetches, in native's order, on
    /// the Next's thread: the partition window's next fetches of the sorted
    /// rows and their result chunks (`fetch`, `Source::fetch_after_delivery`),
    /// the window's next reads. A fetch whose page must be looked at, or
    /// whose read must run, takes that page's rows from the outlet and
    /// fills its result chunk now (`WindowDelivery::fill_next`): a window's
    /// read runs once the page before it is taken (`Outlet::take_rows`).
    /// Any failure on the way fails this Next, as native's fetch failure
    /// fails its Next.
    fn look_ahead(
        &mut self,
        statement: &crate::StatementMemory,
        output: PageOutput<'_>,
        types: &[FieldType],
        boundary: &Boundary,
        fetch: &mut dyn FnMut() -> Result<bool, ExecError>,
    ) -> Result<(), ExecError> {
        let Run {
            scope,
            proof,
            output_check,
            window,
            ..
        } = self;
        let Some(window) = window.as_mut() else {
            return Ok(());
        };
        loop {
            check(statement)?;
            // The outlet first: every read it registered is kept by then.
            window.ahead.note_end(&scope.outlet);
            window.ahead.see_reads(&window.results)?;
            let ahead = &mut window.ahead;
            let (page, fetched) = (ahead.delivered, ahead.fetched);
            let step = ahead.fetches.step(page, fetched)?;
            // What a RANGE replay holds past the route's pages, before it
            // fetches on (`RangeFetches::charge`).
            ahead.fetches.charge(statement)?;
            match (step, ahead.sorted) {
                (FetchStep::Done, _) => return Ok(()),
                (FetchStep::Fetch, true) => {
                    if !fetch()? {
                        return Ok(());
                    }
                    ahead.fetched += 1;
                }
                // A window's reads are seen as they run: a page it has
                // read but not seen is none.
                (FetchStep::See, false) => {
                    return Err(ExecError::internal(
                        "TiForth window route: a read past its result chunk was not kept",
                    ))
                }
                (FetchStep::See, true) | (FetchStep::Fetch, false) => {
                    if !window.fill_next(
                        &scope.outlet,
                        proof,
                        statement,
                        output,
                        types,
                        output_check,
                        boundary,
                    )? {
                        return Ok(());
                    }
                }
            }
        }
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        // Unsubscribe and synchronize before another Open renews this
        // reader's coprocessor scope or reuses its SQL killer.
        drop(self.kill_subscription.take());
        self.stop(None);
        self.scope.outlet.join_killed_page_release();
        // No producer or queued read can outlive the originating statement.
        self.scope.outlet.join_producers(&self.done);
        // Nor a kept result chunk: a run closed early (a LIMIT, a failure)
        // releases those TiForth never returned.
        if let Some(window) = &self.window {
            window.results.clear();
        }
        // Nor the charge of an output page the writer never took back: the
        // page is gone by now, and the run's last prune may have come
        // before (a LIMIT that ends inside a page, #refine:#187).
        self.scope.outlet.projection_output.prune();
    }
}

// Push may evaluate the next page before the writer asks for it. The binder
// admits only trees with no reporting calls, including nested arguments.
// A violated contract must terminate the fragment before it publishes a page.
fn unexpected_condition(
    _: usize,
    _: ConditionLevel,
    _: RenderedCondition<'_>,
) -> Result<(), KernelError> {
    Err(KernelError::TypeMismatch)
}

impl SqlPush {
    fn fragment(
        &self,
        memory: &HostMemory,
        projection_output: Arc<ProjectionOutputMemory>,
    ) -> Result<
        (
            SharedPipeOp<TiForthTypes>,
            SharedPipeOp<TiForthTypes>,
            SchemaRef,
            i32,
        ),
        ExecError,
    > {
        let PushBinding::Projection(binding) = &self.binding else {
            return Err(ExecError::internal("expected a projection binding"));
        };
        let Some((selected, predicate, _)) = binding.pushed() else {
            return Err(ExecError::internal(
                "TiForth push requires Selection and Projection",
            ));
        };
        let source = lock(&self.sources[0]);
        let fields = input_fields(source.reader.as_ref())
            .ok_or_else(|| ExecError::internal("TiForth SQL fragment input schema mismatch"))?;
        let input = LogicalSchema::new(&fields)
            .and_then(|schema| schema.with_layouts(&binding.input_layouts))
            .map_err(|e| diagnostic(&self.statement, e))?;
        let schema = page_schema(input);
        let statement = binding.statement_policy.0.clone();
        #[cfg(test)]
        let _selection_scope =
            tiforth_functions::scalar::host_parity_binding::planning("selection");
        let plan = selection_pipe::SelectionPlan::compile(predicate, input)
            .map_err(|e| diagnostic(&self.statement, e))?;
        // Bind each page's physical validity, as the pull route does. A NULL
        // the Selection filters out never reaches the host; a surviving one
        // in a declared NOT NULL output is rejected at receipt (`write_page`)
        // (docs/requirements.md#declared-not-null-at-host-receipt).
        let config = ExpressionConfig::default()
            .context(statement)
            .diagnostics(unexpected_condition);
        let selection = selection_pipe::SelectionPipe::from_bound(plan, memory.clone(), self.dop)
            .with_compacted_survivors()
            .with_config(config.clone())
            .map_err(|e| diagnostic(&self.statement, e))?;
        #[cfg(test)]
        let _projection_scope =
            tiforth_functions::scalar::host_parity_binding::planning("projection");
        let projection = binding
            .compile_projection(binding.stages.len() - 1, input, memory.clone())
            .map_err(|e| diagnostic(&self.statement, e))?
            .with_config(config)
            .map_err(|e| diagnostic(&self.statement, e))?;
        let projection = SqlProjectionPipe {
            projection,
            push: true,
            statement: self.statement.clone(),
            outputs: projection_output,
            pending_input: (0..self.dop).map(|_| Mutex::default()).collect(),
            ahead_of_error: (0..self.dop)
                .map(|_| std::sync::atomic::AtomicBool::new(false))
                .collect(),
            session_id: tidb_exprctx::Columns::connection_id(&binding.statement_policy.1),
        };
        Ok((
            Arc::new(selection),
            Arc::new(projection),
            schema,
            selected.id,
        ))
    }
}

/// The ranges of a push or Window route as the run's read service reads
/// them, as the push driver read them: an empty queue is refilled with one
/// page of each range not at its end (two ranges are read at once), and
/// the queue is delivered in range order.
struct RangeRead {
    readers: Vec<Arc<Mutex<Source>>>,
    exhausted: Vec<bool>,
    ready: VecDeque<(usize, Page)>,
    // A window's passthrough: its pages carry the sent columns only.
    passthrough: Option<Arc<Passthrough>>,
    // The lanes reading two ranges at once.
    lanes: Option<LanePool>,
    schema: SchemaRef,
    // A window's bound input, under which its pages convert
    // (`WindowBinding::input`); None: `schema`.
    carrier: Option<SchemaRef>,
    memory: HostMemory,
    statement: crate::StatementMemory,
    outlet: Arc<Outlet>,
}

impl RangeRead {
    fn refill(&mut self) -> Result<(), ExecError> {
        let mut pages = Vec::new();
        if let [source] = self.readers.as_slice() {
            // The read service's step already carries the statement's labels
            // and recovers a native panic.
            let page = lock(source)
                .read_kept(
                    &self.schema,
                    self.carrier.as_ref(),
                    &self.memory,
                    &self.statement,
                    &self.outlet,
                    self.passthrough.as_deref(),
                )
                .unwrap_or_else(|error| {
                    self.outlet.fail_producer(&self.statement, error);
                    None
                });
            pages.push((0, page));
        } else {
            let lanes = self
                .lanes
                .get_or_insert_with(|| LanePool::new("tidb-tiforth-reader", 2));
            let labels = labels::goroutine_labels();
            // This read step waits for both reads: a failing read acts for
            // the step's I/O lane, so the pulls its failure hands to the
            // lanes do not wait for the lane this step holds.
            let lane = host_run::LanePull::current();
            let mut replies = Vec::new();
            for (index, source) in self.readers.iter().enumerate() {
                if self.exhausted[index] {
                    continue;
                }
                let source = source.clone();
                let scope = self.statement.clone();
                let outlet = self.outlet.clone();
                let schema = self.schema.clone();
                let carrier = self.carrier.clone();
                let memory = self.memory.clone();
                let labels = labels.clone();
                let passthrough = self.passthrough.clone();
                let (reply, result) = mpsc::channel();
                let submitted = lanes.submit(move || {
                    let _lane = host_run::LanePull::adopt(lane);
                    let read = tidb_driver_error::panic_recovery::recover_worker_panic(|| {
                        with_worker_labels(labels.as_ref(), || {
                            lock(&source).read_kept(
                                &schema,
                                carrier.as_ref(),
                                &memory,
                                &scope,
                                &outlet,
                                passthrough.as_deref(),
                            )
                        })
                    });
                    let page = read.unwrap_or_else(|error| {
                        outlet.fail_producer(&scope, error);
                        None
                    });
                    if let Some(page) = &page {
                        eprintln!(
                            "TiForth Source refill range={index} rows={}",
                            page.num_rows()
                        );
                    }
                    let _ = reply.send(page);
                });
                if submitted.is_err() {
                    self.outlet.fail_producer(
                        &self.statement,
                        ExecError::internal("TiForth reader pool closed"),
                    );
                    break;
                }
                replies.push((index, result));
            }
            // Every admitted read returns before this one does, even after a
            // sibling failed.
            for (index, result) in replies {
                let page = result.recv().unwrap_or_else(|_| {
                    self.outlet.fail_producer(
                        &self.statement,
                        diagnostic(&self.statement, "reader did not return"),
                    );
                    None
                });
                pages.push((index, page));
            }
        }
        self.outlet.check_producer()?;
        for (index, page) in pages {
            if let Some(page) = page {
                self.ready.push_back((index, page));
            } else {
                self.exhausted[index] = true;
            }
        }
        Ok(())
    }
}

impl host_run::NativeRead for RangeRead {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        if self.ready.is_empty() && self.exhausted.contains(&false) {
            self.refill()?;
        }
        let page = self.ready.pop_front();
        if self.readers.len() == 2 {
            if let Some((index, page)) = &page {
                eprintln!(
                    "TiForth Source deliver range={index} rows={} pending={}",
                    page.num_rows(),
                    self.ready.len()
                );
            }
        }
        Ok(page.map(|(_, page)| page))
    }
}

impl SqlPush {
    /// The push and ordinary Window routes: one run on the adapter's
    /// runner, reading ahead of the writer as the push driver did.
    fn open_on_runner(
        &mut self,
        statement: crate::StatementMemory,
        memory: HostMemory,
    ) -> Result<(), ExecError> {
        let id = self.projection_id;
        let progress = PushProgress::default();
        let projection_output = Arc::new(ProjectionOutputMemory::with_floor(self.floor.clone()));
        // A LIMIT run of several tasks: the reading task's stage, then the
        // projection stage's tasks (`stages::LimitQueue`).
        let mut projection_stage = None;
        let (name, pipes, schema, tasks, limit, selection_id, proof) = match &self.binding {
            PushBinding::Projection(binding) => {
                let (selection, projection, schema, selection_id) =
                    self.fragment(&memory, projection_output.clone())?;
                #[cfg(test)]
                let (selection, projection) = (
                    hooked(selection, self.hooks.selection.as_ref()),
                    hooked(projection, self.hooks.projection.as_ref()),
                );
                #[cfg(test)]
                let projection = match &self.hooks.projection_failure {
                    Some(fail) => Arc::new(stages::FailPipe {
                        inner: projection,
                        fail: fail.clone(),
                    }),
                    None => projection,
                };
                if self.dop == 0 {
                    return Err(diagnostic(
                        &statement,
                        "catalog push requires at least one BP task",
                    ));
                }
                // The LIMIT path keeps its serial read and early stop: one
                // task reads, filters and limits. With several tasks its
                // Projection runs in a stage of their own.
                let limit = self.limit.map(|(_, rows)| rows);
                let tasks = if limit.is_some() && !self.ordered {
                    1
                } else {
                    self.dop
                };
                let mut pipes = stages::pipes(selection, projection, limit, &progress, tasks);
                // Between the Selection and the LIMIT.
                if let Some(columns) = limit_columns_pipe(binding.pushed_limit_columns()) {
                    pipes.insert(1, columns);
                }
                if limit.is_some() && tasks > 1 {
                    projection_stage = pipes.pop();
                }
                (
                    "catalog Selection and Projection",
                    pipes,
                    schema,
                    tasks,
                    limit,
                    Some(selection_id),
                    Proof::mode(),
                )
            }
            PushBinding::Window(binding) => {
                let tasks = NonZeroUsize::new(self.dop).expect("the window runs at least one task");
                let pipe = binding.run_pipe(&memory, &statement, self.tcp_probe.as_ref(), tasks)?;
                (
                    binding.name(),
                    vec![pipe],
                    binding.input.clone(),
                    self.dop,
                    None,
                    None,
                    Proof::Off,
                )
            }
            PushBinding::PartitionWindow(_) => {
                unreachable!("the partition window runs its own stages")
            }
        };
        // A projection push hands its parent full chunks, filled across its
        // pages, as the native plan it replaces does: it always replaces a
        // native Selection (`executor` requires one), which fills the chunk
        // its parent asks for across child chunks and keeps the rows past it
        // for the next call (selection.rs `next`). The window does not fill
        // across its reads: as the native window, each Next returns one
        // read's result chunk, whatever its parent asks for (`per_read`
        // below); its reads are at most this many rows.
        let fill = self.meta.max_chunk_size();
        #[cfg(test)]
        tiforth_functions::scalar::host_parity_binding::graph();
        let mut run = host_run::StatementRound::open_with(
            &statement,
            id,
            host_run::RunOptions {
                on_demand: false,
                quiet: untraced(),
                report_help: false,
                step_events: false,
                fill,
            },
            host_run::RunReport {
                tasks,
                progress: progress.clone(),
                meters: self.meters.clone(),
                // A window's input is its whole input, passthrough columns
                // included, as the native window's.
                input_cols: match &self.binding {
                    PushBinding::Window(_) => self.meta.ret_field_types().len() - 1,
                    _ => schema.fields().len(),
                },
                output_cols: self.meta.ret_field_types().len(),
                proof,
                projection_output,
            },
        );
        run.set_tcp_probe(self.tcp_probe.clone());
        let inputs = self.meta.ret_field_types().len() - 1;
        let passthrough = match &self.binding {
            PushBinding::Window(binding) => binding
                .sent
                .as_ref()
                .map(|sent| Arc::new(Passthrough::new(sent.clone(), inputs))),
            _ => None,
        };
        // The window returns the native window's result chunks, one per
        // Next: their input columns are the reads' own, TiForth's window
        // column (its pages' last) converts into their last.
        if let PushBinding::Window(binding) = &self.binding {
            let results = lock(&self.sources[0])
                .results
                .clone()
                .expect("a window source keeps its result chunks");
            results.clear();
            let last = binding.output.fields().len() - 1;
            let field = binding
                .output
                .project(&[last])
                .map_err(|e| diagnostic(&statement, e))?;
            run.set_window(Some(WindowDelivery {
                results,
                result_column: Some((Arc::new(field), inputs)),
                ahead: LookAhead::new(&binding.fetches, false)?,
            }));
            run.per_read();
        }
        // The window's pages convert under the input it binds.
        let carrier = match &self.binding {
            PushBinding::Window(binding) => Some(binding.input.clone()),
            _ => None,
        };
        let host = run.host("tidb-tiforth-reader", 1);
        let outlet = host.reader_scope().outlet.clone();
        for (index, source) in self.sources.iter().enumerate() {
            let opened = tidb_driver_error::panic_recovery::recover_executor_panic(|| {
                check(&statement)?;
                lock(&outlet.state).check_open()?;
                // A push's child chunk is the native SelectionExec's, on
                // its own tracker (#17 R4).
                lock(source).open(&statement, selection_id.unwrap_or(id))?;
                lock(&outlet.state).check_open()
            });
            if let Err(error) = opened {
                drop(host);
                drop(run);
                let _ = close_sources(&self.sources[..=index]);
                return Err(error);
            }
        }
        // The native ProjectionExec's charge (`NativeCharge`): its serial
        // path charges its child chunk (the native Selection's chunk, as
        // the first range's) at Open, its parallel path nothing before the
        // first Next.
        if let Some(floor) = &self.floor {
            let workers = self
                .native_workers
                .unwrap_or(NativeCharge::workers_of(self.dop));
            let source = lock(&self.sources[0]);
            let opened = source
                .input
                .as_ref()
                .expect("opened reader")
                .chunk
                .memory_usage();
            let charge = NativeCharge::of(workers, &self.meta);
            let limited = match &self.binding {
                PushBinding::Projection(binding) => binding.below(binding.stages.len() - 1),
                _ => None,
            };
            let (open_floor, first_next_floor) = match limited {
                // Over a LIMIT that hands up other columns, that one's chunk.
                Some(limited) => {
                    let chunk = limited.meta.new_first_chunk().memory_usage();
                    charge.floors_over(|| chunk, chunk, &self.meta)
                }
                None => charge.floors(source.reader.as_ref(), opened, &self.meta),
            };
            drop(source);
            self.first_next_floor = first_next_floor;
            floor.charge_floor(&statement, open_floor);
        }
        match &self.binding {
            PushBinding::Projection(binding) => {
                let selection_id = selection_id.expect("bound Selection");
                if !binding.signatures.is_empty() {
                    eprintln!(
                        "TiForth SQL bound reader={} selection={selection_id} projection={id} calls={}",
                        self.reader_id,
                        binding.signatures.iter()
                            .map(ScalarFuncSig::as_str_name)
                            .collect::<Vec<_>>().join(",")
                    );
                }
                let limit_id = self.limit.map_or(0, |(plan_id, _)| plan_id);
                eprintln!(
                    "TiForth SQL Push start reader={} selection={selection_id} limit={limit_id} projection={id} fill={fill}",
                    self.reader_id
                );
            }
            PushBinding::Window(_) => {
                eprintln!(
                    "TiForth SQL Window open window={id} child={} operator={name}",
                    self.reader_id
                );
            }
            PushBinding::PartitionWindow(_) => unreachable!("not on this run"),
        }
        eprintln!(
            "TiForth SQL Push group projection={id} dop={tasks} ranges={}",
            self.sources.len()
        );
        // Each page and end a task takes, as the push driver counted its
        // reads.
        // Numbered and printed under one lock: a page is told under the
        // reader's lock but a task's end outside it, and the trace checks
        // the numbers in the order they are printed. Lock order: the
        // reader's lock outside, this one inside; nothing else is taken
        // while it is held.
        let reads = Mutex::new(0usize);
        let pulled: Arc<dyn Fn(usize) + Send + Sync> = Arc::new(move |rows| {
            let mut reads = lock(&reads);
            *reads += 1;
            eprintln!(
                "TiForth SQL Push input projection={id} read={} rows={rows}",
                *reads
            );
        });
        let input = host.input_with_pulls::<TiForthTypes>(
            "host reader",
            Arc::new(Mutex::new(RangeRead {
                exhausted: vec![false; self.sources.len()],
                readers: self.sources.clone(),
                ready: VecDeque::new(),
                passthrough,
                lanes: None,
                schema,
                carrier,
                memory: memory.clone(),
                statement: statement.clone(),
                outlet,
            })),
            Some(pulled),
        );
        // Several projection tasks read nothing before the first Next, as
        // the native ProjectionExec's workers (its parallel path) and the
        // pull route's tasks: their reads are held from here (before the
        // run starts, so no task's request starts one) until then
        // (`SqlPush::next`). A read in flight when the first Next's charge
        // (`NativeCharge`) crossed the quota would otherwise complete
        // outside it. A projection of one task reads ahead from Open, as
        // before.
        if tasks > 1 && matches!(self.binding, PushBinding::Projection(_)) {
            input.limit_reads(0);
            self.reads_held_until_next = Some(input.clone());
        }
        // The native window reads nothing before its first Next (its
        // `fetch_child` runs in Next), and its parent may take its own chunk
        // from the pool before that Next (a LIMIT at its Open, an outer Sort
        // before each Next): as the partition window's
        // (`open_partition_window`), the window's reads, and the chunks they
        // take (`ChildChunks`), are held from here until then.
        if matches!(self.binding, PushBinding::Window(_)) {
            input.limit_reads(0);
            self.reads_held_until_next = Some(input.clone());
        }
        // Several projection tasks release their outputs in input order:
        // each page's number comes from its read, or from the LIMIT queue.
        let ordered =
            self.ordered && tasks > 1 && matches!(self.binding, PushBinding::Projection(_));
        // A failed input fails the run in input order too, as the native
        // ProjectionExec's earliest one: every pipe of the one stage, or
        // the projection stage after the LIMIT queue (the LIMIT stage runs
        // one task, in input order).
        let (pipes, projection_stage) = if ordered {
            host.release_in_order(tasks);
            if projection_stage.is_none() {
                input.in_order();
            }
            let failure = host.input_ordered_failure();
            let wrap = |pipes| {
                InputOrderedPipe::wrap(
                    pipes,
                    tasks,
                    &failure,
                    &statement,
                    None,
                    window::diagnostic_error,
                )
            };
            match projection_stage {
                Some(projection) => (pipes, wrap(vec![projection])?.pop()),
                None => (wrap(pipes)?, None),
            }
        } else {
            (pipes, projection_stage)
        };
        let input: broken_pipeline::SharedSourceOp<TiForthTypes> = if selection_id.is_some() {
            Arc::new(stages::PushInput {
                input,
                progress,
                limit,
            })
        } else {
            input
        };
        let sink = host.outlet::<TiForthTypes>(tasks, &memory, None);
        if let Some(projection) = projection_stage {
            let queue = stages::LimitQueue::new(host.reader_scope().outlet.clone());
            run.spawn(async move {
                let scope = host.reader_scope().clone();
                let context = host_run::context::<TiForthTypes>();
                // A stage's failure is the run's: the other stage stops, and
                // the queue lets go of its waiting tasks.
                let failed = |error| {
                    let error = window::diagnostic_error(&statement, error);
                    scope.outlet.fail_producer(&statement, error.clone());
                    queue.end(false);
                    scope.notify_partition();
                    error
                };
                let limited = broken_pipeline::Pipeline::new(
                    name,
                    vec![broken_pipeline::PipelineChannel::new(input, pipes)],
                    queue.sink(),
                );
                let projected = broken_pipeline::Pipeline::new(
                    name,
                    vec![broken_pipeline::PipelineChannel::new(
                        queue.source(),
                        vec![projection],
                    )],
                    sink,
                );
                // The LIMIT stage's own failure waits in the queue for the
                // pages it queued (`LimitQueue::fail`): a Selection hands on
                // the rows before a row's error, and the LIMIT stage fails
                // when BP re-enters it, right after those rows entered the
                // queue (#refine:#187). The projection stage publishes them,
                // then fails the run with the error.
                let produce = async {
                    match host.run(&limited, 1, &context).await {
                        Ok(_) => queue.end(true),
                        Err(error) => queue.fail(error),
                    }
                };
                let consume = async {
                    host.run(&projected, tasks, &context)
                        .await
                        .map(drop)
                        .map_err(&failed)
                };
                // As the partition window's stages: the projection stage is
                // polled first, so its tasks are entered before the LIMIT
                // stage dispatches anything.
                let (consumed, ()) = futures::join!(consume, produce);
                drop((limited, projected));
                host.join().await;
                consumed
            });
            self.runner = Some(run);
            return Ok(());
        }
        run.spawn(async move {
            let pipeline = broken_pipeline::Pipeline::new(
                name,
                vec![broken_pipeline::PipelineChannel::new(input, pipes)],
                sink,
            );
            let result = host
                .run(&pipeline, tasks, &host_run::context::<TiForthTypes>())
                .await;
            drop(pipeline);
            host.join().await;
            result
                .map(drop)
                .map_err(|error| window::diagnostic_error(&statement, error))
        });
        self.runner = Some(run);
        Ok(())
    }
}

impl SqlPush {
    /// The partition window: its three stages as one run on the adapter's
    /// runner, its native reader behind the run's read service.
    fn open_partition_window(
        &mut self,
        statement: crate::StatementMemory,
        memory: HostMemory,
    ) -> Result<(), ExecError> {
        let PushBinding::PartitionWindow(binding) = &self.binding else {
            unreachable!("a partition window binding");
        };
        let id = self.projection_id;
        let partition = binding.prepare(&memory, &statement, id)?;
        let mut run = host_run::StatementRound::open_with(
            &statement,
            id,
            host_run::RunOptions {
                on_demand: false,
                quiet: untraced(),
                // Its outlet printed the line before it ran here.
                report_help: true,
                step_events: true,
                // The sorted rows' pages, each a native window result
                // chunk (`per_read` below).
                fill: self.meta.max_chunk_size(),
            },
            host_run::RunReport {
                tasks: partition.tasks(),
                meters: self.meters.clone(),
                input_cols: binding.window.input.fields().len(),
                output_cols: self.meta.ret_field_types().len(),
                ..Default::default()
            },
        );
        // As the native window over the Sort: one result chunk of the
        // sorted rows per Next, its input columns the Sort's fetch's.
        let results = lock(&self.sources[0])
            .results
            .clone()
            .expect("a window source keeps its result chunks");
        results.clear();
        run.set_window(Some(WindowDelivery {
            results,
            result_column: None,
            ahead: LookAhead::new(&binding.window.fetches, true)?,
        }));
        run.per_read();
        let host = run.host("tidb-tiforth-window-resume", partition.io_lanes());
        let outlet = host.reader_scope().outlet.clone();
        for (index, source) in self.sources.iter().enumerate() {
            let opened = tidb_driver_error::panic_recovery::recover_executor_panic(|| {
                check(&statement)?;
                lock(&outlet.state).check_open()?;
                lock(source).open(&statement, id)?;
                lock(&outlet.state).check_open()
            });
            if let Err(error) = opened {
                drop(host);
                drop(run);
                let _ = close_sources(&self.sources[..=index]);
                return Err(error);
            }
        }
        let opened = format!(
            "TiForth SQL Partition Window open window={id} reader={} replaced_sort={} operator={}",
            self.reader_id,
            binding.sort_id,
            binding.window.name()
        );
        let group = format!(
            "TiForth SQL Push group projection={id} dop={} ranges={}",
            partition.tasks(),
            self.sources.len()
        );
        for line in [opened, group] {
            eprintln!("{line}");
            #[cfg(test)]
            crate::host_parity::trace(format_args!("{line}"));
        }
        // Numbered and printed under one lock: a page is told under the
        // reader's lock but a task's end outside it, and the trace checks
        // the numbers in the order they are printed. Lock order: the
        // reader's lock outside, this one inside; nothing else is taken
        // while it is held.
        let reads = Mutex::new(0usize);
        let pulled: Arc<dyn Fn(usize) + Send + Sync> = Arc::new(move |rows| {
            let mut reads = lock(&reads);
            *reads += 1;
            eprintln!(
                "TiForth SQL Push input projection={id} read={} rows={rows}",
                *reads
            );
        });
        let input = host.input_with_pulls::<TiForthTypes>(
            "TiDB TableReader",
            Arc::new(Mutex::new(partition.traced(RangeRead {
                exhausted: vec![false; self.sources.len()],
                readers: self.sources.clone(),
                ready: VecDeque::new(),
                passthrough: None,
                lanes: None,
                schema: binding.window.input.clone(),
                carrier: Some(binding.window.input.clone()),
                memory: memory.clone(),
                statement: statement.clone(),
                outlet,
            }))),
            Some(pulled),
        );
        // The native window and the Sort below it read nothing before the
        // first Next (`SortExec::next` fetches at its first call), and its
        // parent takes its own chunk from the pool before that Next: the
        // reads, and the chunks they take (`ChildChunks`), are held from
        // here (before the run starts, so no task's request starts one)
        // until then (`SqlPush::next`).
        input.limit_reads(0);
        self.reads_held_until_next = Some(input.clone());
        let sink = host.outlet::<TiForthTypes>(partition.tasks(), &memory, None);
        run.spawn(async move {
            let result = partition.run(&host, input, sink).await;
            // Every admitted step returns before the run ends, whatever
            // the stages did.
            host.join().await;
            result
        });
        self.runner = Some(run);
        Ok(())
    }
}

#[cfg(test)]
impl SqlPush {
    /// Lets a run of several tasks read as its first Next does, without a
    /// Next: for tests that observe the pages waiting while the writer is
    /// away.
    fn start_reads(&mut self) {
        if let Some(input) = self.reads_held_until_next.take() {
            input.unlimit_reads();
        }
    }

    /// The open run, on the runner.
    fn test_runner(&self) -> &host_run::StatementRound {
        self.runner.as_ref().expect("a run on the runner")
    }

    /// The open run's outlet.
    fn test_outlet(&self) -> &Arc<Outlet> {
        self.test_runner().outlet()
    }
}

impl SqlPush {
    fn subject(&self) -> impl Drop {
        let joins = self
            .joins_subject
            .unwrap_or_else(|| super::row_executor_trace::joins_subject(&self.statement));
        super::row_executor_trace::enter_joined(joins)
    }
}

impl Executor for SqlPush {
    fn agg_tree_input_empty(&self) -> bool {
        // As in Go, only an operator with one child asks it.
        match self.sources.as_slice() {
            [source] => lock(source).reader.agg_tree_input_empty(),
            _ => false,
        }
    }

    fn open(&mut self) -> Result<(), ExecError> {
        let joins = super::row_executor_trace::joins_subject(&self.statement);
        self.joins_subject = Some(joins);
        let _subject = super::row_executor_trace::enter_joined(joins);
        if self.runner.is_some() {
            self.close()?;
        }
        let statement = self.statement.clone();
        check(&statement)?;
        // A projection charges one amount, `max(floor, live)`, on its own
        // tracker: its pages and their retained objects are live bytes of
        // it (`NativeCharge`).
        self.floor = matches!(self.binding, PushBinding::Projection(_))
            .then(|| ChargeFloor::new(statement.operator_tracker(i64::from(self.projection_id))));
        self.first_next_floor = None;
        self.reads_held_until_next = None;
        // A Next charges the reads of this run only.
        self.charged_reads = self.rows_read.load(std::sync::atomic::Ordering::Relaxed);
        let memory = match &self.floor {
            Some(floor) => tidb_tiforth_statement::bind_page_floor(&statement, floor.clone()),
            None => tidb_tiforth_statement::bind_page(&statement),
        }
        .map_err(|e| diagnostic(&statement, e))?;
        self.tcp_probe = match &self.binding {
            PushBinding::Projection(_) | PushBinding::PartitionWindow(_) => None,
            PushBinding::Window(binding) => {
                crate::tiforth_window_tcp_probe::Probe::new(&statement, binding.name())
            }
        };
        #[cfg(test)]
        if self.hooks.window_tcp_cancel && matches!(self.binding, PushBinding::Window(_)) {
            self.tcp_probe = Some(crate::tiforth_window_tcp_probe::Probe::cancelling(
                &statement,
            ));
        }
        if matches!(self.binding, PushBinding::PartitionWindow(_)) {
            return self.open_partition_window(statement, memory);
        }
        let opened = self.open_on_runner(statement, memory);
        if opened.is_err() {
            self.reads_held_until_next = None;
            self.release_floor();
        }
        opened
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        let _subject = self.subject();
        match self.binding {
            PushBinding::Projection(_) => req.grow_and_reset(self.meta.max_chunk_size()),
            // As the native window's Next (`chk.reset()`): its result
            // chunk's columns are then swapped in (`Run::write_next`).
            PushBinding::Window(_) | PushBinding::PartitionWindow(_) => req.reset(),
        }
        // The native parallel path's first Next charges its chunks before
        // it fetches (`parallel_next`).
        if let (Some(floor), Some(first)) = (&self.floor, self.first_next_floor.take()) {
            floor.charge_floor(&self.statement, first);
        }
        if let Some(input) = self.reads_held_until_next.take() {
            // The first Next: the tasks start reading, unless its charge
            // stopped the statement (the Next then fails, reading nothing).
            if check(&self.statement).is_ok() {
                input.unlimit_reads();
            }
        }
        let mut result = self
            .runner
            .as_mut()
            .ok_or_else(|| ExecError::internal("TiForth push is not open"))
            .and_then(|runner| {
                runner.write_next(
                    self.binding.page_output(),
                    self.meta.ret_field_types(),
                    req,
                    &self.boundary,
                )
            });
        // The native window made its fetches past the result chunk before
        // its Next returned it (`Run::look_ahead`): the window over the
        // Sort its next fetches of the sorted rows and their result chunks
        // (`Source::fetch_after_delivery`), the window its next reads. A
        // failure fails this Next, its chunk unreturned.
        if result.is_ok()
            && req.num_rows() > 0
            && matches!(
                self.binding,
                PushBinding::Window(_) | PushBinding::PartitionWindow(_)
            )
        {
            let source = Arc::clone(&self.sources[0]);
            result = self
                .runner
                .as_mut()
                .ok_or_else(|| ExecError::internal("TiForth push is not open"))
                .and_then(|runner| {
                    runner.look_ahead(
                        self.binding.page_output(),
                        self.meta.ret_field_types(),
                        &self.boundary,
                        &mut || lock(&source).fetch_after_delivery(),
                    )
                });
            if result.is_err() {
                req.reset();
            }
        }
        if let Err(error) = &result {
            // The client may delay Close after seeing an error. Free capacity
            // and wake the active transport as soon as the writer stops.
            if let Some(runner) = &self.runner {
                runner.stop(Some(error.clone()));
            }
        } else {
            self.charge_window_next(req);
        }
        result
    }

    fn close(&mut self) -> Result<(), ExecError> {
        let _subject = self.subject();
        self.reads_held_until_next = None;
        drop(self.runner.take());
        let closed = close_sources(&self.sources);
        self.release_floor();
        if let Some(probe) = self.tcp_probe.take() {
            probe.closed();
        }
        eprintln!("TiForth SQL Push close projection={}", self.projection_id);
        closed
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

impl SqlPush {
    /// A window's RU v2 charges for a Next that returned `req`, on the SQL
    /// session thread.
    fn charge_window_next(&mut self, req: &Chunk) {
        let input_cols = req.num_cols() - 1;
        match &self.binding {
            PushBinding::Projection(_) => {}
            // As the native WindowExec, whose Next charges every child chunk
            // it fetched, delivered or not (under a LIMIT, past the rows its
            // parent takes): the rows read since the last Next. The reads
            // after the last Next are charged to no Next.
            PushBinding::Window(_) => {
                let read = self.rows_read.load(std::sync::atomic::Ordering::Relaxed);
                let fetched = read - self.charged_reads;
                self.charged_reads = read;
                if let Some(acc) = ruv2::current_next_io_acc() {
                    acc.add_input(fetched, input_cols);
                }
            }
            // The partition window is 1:1 across lookahead and drain, and
            // reads all its input before it delivers a row: each input is
            // attributed once, when its result is delivered.
            PushBinding::PartitionWindow(_) => {
                let rows = req.num_rows();
                if let Some(acc) = ruv2::current_next_io_acc() {
                    acc.add_input(rows, input_cols);
                }
                // The inner SortExec it replaces: the delivered rows' cells
                // in and out. At completion that is the native Sort's charge
                // (its child's chunks in, its own out); before it, less
                // (the native Sort charges all its input on its first Next).
                if let Some(sort) = &self.sort_meter {
                    let cells = calc_cell_count(rows, input_cols);
                    add_ruv2_executor_metric_cached(
                        &sort.metrics,
                        sort.info,
                        &sort.recorder,
                        rows as i64,
                        rows as i64,
                        cells,
                        cells,
                    );
                }
            }
        }
    }

    /// The native Close releases its chunks: what stays charged is the
    /// pages still alive, until they are dropped.
    fn release_floor(&mut self) {
        self.first_next_floor = None;
        if let Some(floor) = self.floor.take() {
            floor.set_floor(0);
        }
    }
}

impl Drop for SqlPush {
    fn drop(&mut self) {
        if self.runner.is_some() {
            let _ = self.close();
        }
    }
}

#[path = "tiforth_sql_hashjoin.rs"]
pub(crate) mod hashjoin;

/// The window route's result chunks (`WindowResults`): each keeps its read's
/// columns, NULLs and all, and the passthrough charge (`kept_bytes`), until
/// a Next returns it with exactly its rows; a count that does not match
/// fails.
#[cfg(test)]
mod passthrough_tests {
    use super::*;
    use tidb_datatype::FieldTypeCode;

    fn types() -> Vec<FieldType> {
        let mut text = FieldType::new(FieldTypeCode::VarString);
        text.set_charset_name("utf8mb4");
        text.set_collation_name("utf8mb4_bin");
        vec![
            FieldType::new(FieldTypeCode::LongLong),
            FieldType::new(FieldTypeCode::Double),
            text,
            FieldType::new(FieldTypeCode::LongLong),
        ]
    }

    /// Page `page` of `rows` rows: `g` (sent), a DOUBLE and a string
    /// (kept) with NULLs, the result slot empty.
    fn page(page: usize, rows: usize) -> Chunk {
        let types = types();
        let mut chunk = Chunk::new(&types[..3], 32, 32);
        for row in 0..rows {
            let i = page * 100 + row;
            chunk.append_int64(0, i as i64);
            if i % 5 == 2 {
                chunk.append_null(1)
            } else {
                chunk.append_float64(1, i as f64 * 0.5)
            }
            if i % 7 == 3 {
                chunk.append_null(2)
            } else {
                chunk.append_bytes(2, format!("s{i}").as_bytes())
            }
        }
        chunk
    }

    #[test]
    fn window_results_keep_the_reads_and_hold_their_charge() {
        let statement = crate::StatementMemory::new(1 << 26, tidb_vardef::OomAction::Log, 1);
        let types = types();
        // TiForth reads `g` and the string; the DOUBLE passes around it.
        let passthrough = Passthrough::new(Arc::from([0usize, 2]), 3);
        assert_eq!(passthrough.kept, [1]);
        let results = WindowResults::default();
        let sizes = [32, 32, 7];
        let mut charges = vec![];
        for (index, &rows) in sizes.iter().enumerate() {
            let mut read = page(index, rows);
            // The charge is the read's with its sent columns but column 0
            // emptied, as before the result chunk kept them too.
            let mut emptied = page(index, rows);
            emptied.set_col(
                2,
                tidb_chunk::ColumnHandle::new(tidb_chunk::column::Column::new_empty_column(
                    &types[2],
                )),
            );
            let bytes = kept_bytes(&read, &passthrough.kept, &types[..3]);
            assert_eq!(i64::try_from(bytes).unwrap(), emptied.memory_usage());
            let before = statement.bytes_consumed();
            let mut kept = WindowResult::of(Chunk::new(&types, 0, rows), &mut read, rows).unwrap();
            kept._charge = Some(
                tidb_tiforth_statement::retain_bytes_on(&statement, bytes, WINDOW_KEPT_READ, None)
                    .unwrap(),
            );
            let charged = statement.bytes_consumed() - before;
            assert!(
                charged > 0 && charged == emptied.memory_usage(),
                "{charged}"
            );
            charges.push(charged);
            // The read Chunk goes; its columns stay the result chunk's.
            drop(read);
            results.push(kept);
        }
        let total: i64 = charges.iter().sum();
        assert_eq!(statement.bytes_consumed(), total);
        assert_eq!(results.pending_rows(), 71);
        // A Next of other rows than the oldest chunk's takes none.
        let error = results.pop(20).err().expect("a short Next");
        assert!(
            format!("{error:?}").contains("20 rows for a result chunk of 32"),
            "{error:?}"
        );
        let mut released = 0;
        for (index, &rows) in sizes.iter().enumerate() {
            let result = results.pop(rows).unwrap();
            // Its input columns are the read's own; its window column is
            // the writer's to fill.
            let expected = page(index, rows);
            for slot in 0..3 {
                assert_eq!(
                    *result.chunk.column(slot),
                    *expected.column(slot),
                    "slot {slot}"
                );
            }
            assert_eq!(result.chunk.num_rows(), rows);
            assert_eq!(result.chunk.column(3).rows(), 0);
            // It stays charged until it is returned.
            assert_eq!(statement.bytes_consumed(), total - released);
            drop(result);
            released += charges[index];
            assert_eq!(statement.bytes_consumed(), total - released);
        }
        results.finish().unwrap();
        assert_eq!(statement.bytes_consumed(), 0);

        // More rows than kept: an error, nothing padded.
        let error = results.pop(6).err().expect("rows past the input");
        assert!(
            format!("{error:?}").contains("6 rows past its input"),
            "{error:?}"
        );
        // Kept rows left at the end: an error, nothing dropped silently.
        results.push(WindowResult::of(Chunk::new(&types, 0, 4), &mut page(10, 4), 4).unwrap());
        let error = results.finish().unwrap_err();
        assert!(
            format!("{error:?}").contains("4 of its input rows unreturned"),
            "{error:?}"
        );
        // An early close releases what is kept.
        results.clear();
        assert_eq!(results.pending_rows(), 0);
    }
}
