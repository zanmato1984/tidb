//! The outlet and the producer of a TiForth run: one BP group on TiDB's
//! ready-task pool. Each data task is polled independently. Synchronous native
//! reads use TiDB I/O workers. A full outlet parks the publishers until there
//! is capacity.

use super::*;
use crate::driver::physical_builder::tiforth_host_rows::ChunkColumns;
use futures::channel::oneshot;
use futures::future::{poll_fn, BoxFuture, FutureExt};
use futures::task::{waker_ref, ArcWake};
use lane_writer::{Delivery, LaneWriter, Written};
use std::collections::VecDeque;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::{mpsc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use std::task::{Context, Poll, Waker};
use tidb_cpuprofile::labels;
use tidb_goruntime::worker_pool::{self, LanePool};
use tiforth_pipeline::wake::GroupNotify;
use tiforth_types::HostPage;
#[path = "tiforth_enough.rs"]
pub(in crate::driver::physical_builder) mod enough;
#[path = "tiforth_sql_run.rs"]
pub(in crate::driver::physical_builder) mod host_run;
#[path = "tiforth_lane_writer.rs"]
pub(in crate::driver::physical_builder) mod lane_writer;
#[path = "tiforth_pipeline_run.rs"]
mod pipeline_run;
#[path = "tiforth_probe_tasks.rs"]
pub(in crate::driver::physical_builder) mod probe_tasks;
#[path = "tiforth_simple.rs"]
pub(in crate::driver::physical_builder) mod simple;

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

/// How far a sink task goes on past the writer of a filled outlet
/// (`Outlet::lanes`): until it has this many chunks of rows there, or pages
/// that hold this many bytes.
const LANE_CHUNKS: usize = 8;
fn lane_chunks() -> usize {
    match crate::r390::on(crate::r390::Rule::Lanes) {
        true => LANE_CHUNKS,
        false => 1,
    }
}
const LANE_BYTES: usize = 128 << 10;
/// Or this many chunks its task wrote ([`LaneWriter`]), if they hold more: with
/// one the task would wait for the writer after each. However few rows such a
/// chunk has, it may hold the room of a full one.
const LANE_WRITTEN: usize = 2;

/// What one of several sink tasks has in a filled outlet (`Outlet::lanes`).
#[derive(Default)]
struct OutletLane {
    // Its rows the writer has not taken.
    rows: usize,
    // The bytes its pages hold, each until the writer took its last row.
    bytes: usize,
    // Its publication waiting for the writer to take rows of its own.
    waiting: Vec<Waker>,
    // How many of its pages are chunks its task wrote, each until the writer
    // took its last row.
    written: usize,
}

impl OutletLane {
    /// Whether its task may go on to its next page, with up to `chunks`
    /// chunks of `fill` rows here.
    fn has_room(&self, fill: usize, chunks: usize) -> bool {
        let few =
            self.bytes < LANE_BYTES || (chunks > 1 && (1..LANE_WRITTEN).contains(&self.written));
        few && self.rows < fill * chunks
    }
}

/// Whether a statement has memory to spare for pages that only save thread
/// switches: with them it uses at most half of its quota.
pub(in crate::driver::physical_builder) fn has_spare_memory(
    statement: &crate::StatementMemory,
) -> bool {
    let quota = statement.quota();
    quota <= 0 || statement.bytes_consumed() <= quota / 2
}

/// An accepted page of a filled outlet.
struct QueuedPage {
    page: Delivery,
    // The sink task that handed it over.
    task: Option<usize>,
    // The task whose `OutletLane` counts it, and the bytes counted.
    lane: Option<(usize, usize)>,
}

#[derive(Default)]
struct OutletState {
    page: Option<Delivery>,
    // The writer has taken this page (freeing sink capacity) and still
    // needs its rows starting at this offset.
    remainder: Option<(Delivery, usize)>,
    // A filled outlet (`Outlet::filled`) holds its accepted pages here,
    // oldest first, instead of in `page`. The writer takes up to `fill` rows
    // across these pages; a publisher waits unless the writer waits for more
    // rows than are queued. A task with room of its own (`lanes`) hands its
    // page over at once and waits after it instead, if that is full.
    fill: usize,
    queue: VecDeque<QueuedPage>,
    // Per sink task, if they are several (`Outlet::lanes`).
    lanes: Vec<OutletLane>,
    // The queued rows the writer has not taken. The first page's rows
    // before `queue_taken` are already taken.
    queued_rows: usize,
    queue_taken: usize,
    // The rows of chunks that their tasks took out of the queue for a moment, to
    // write more behind them (`Outlet::reopen`). Not in `queued_rows`.
    reopened_rows: usize,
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
    // Tests: the producer gave its poll up while a page waits for the
    // writer, until the writer's next take.
    #[cfg(test)]
    parked: bool,
    closed: bool,
    finished: bool,
    // The last row is accepted, though reads or lookups of the run go on
    // (`Outlet::settle`).
    settled: bool,
    // A producer failure stops further reads and publications. The writer
    // can drain accepted pages while the group joins all tasks and reads.
    error: Option<Arc<ExecError>>,
    killed_pages: Option<Vec<Delivery>>,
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
///
/// Where an input has one output at most (`Outlet::one_output_each`), its
/// task puts that in a slot of its own, whatever its number, and holds it
/// there until the writer took it. The writer goes from one number to the
/// next by itself: no task has to wake, find that it is next and hand its
/// page over first (#refine:#371). An input whose task fails after its output
/// (`Outlet::order_fails`) is not done with it: the failure comes next.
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
    // Per task, where an input has one output at most.
    slots: Option<Vec<OutputSlot>>,
}

/// Where a task leaves the only output of its input for the writer.
#[derive(Default)]
struct OutputSlot {
    // With the input's number, until the writer took it.
    output: Option<(u64, Delivery)>,
    // The task fails on this input after its output.
    fails: bool,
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
            slots: None,
        }
    }

    /// The task whose slot has the next number's output.
    fn ready_slot(&self) -> Option<usize> {
        let next = |slot: &OutputSlot| {
            (slot.output.as_ref()).is_some_and(|(seq, _)| *seq == self.next_release)
        };
        self.slots.as_ref()?.iter().position(next)
    }

    /// The writer takes the next number's output from its slot. Its task goes
    /// on and, as the input is done with it, what waits for the number after
    /// it.
    fn take_slot(&mut self) -> Option<(Delivery, Vec<Waker>)> {
        let task = self.ready_slot()?;
        let slot = &mut self.slots.as_mut()?[task];
        let (seq, page) = slot.output.take()?;
        let fails = std::mem::take(&mut slot.fails);
        let mut wake = Vec::from_iter(self.waiting[task].take());
        if !fails {
            wake.extend(self.finish(seq));
        }
        Some((page, wake))
    }

    /// Input `seq` is done. Returns the publications and failures that may go
    /// on now: the one waiting for the next number, or, once the inputs ended,
    /// every waiting one (the tail's first goes on, the others wait again for
    /// their turn). Not the task of an output in its slot: the writer takes
    /// that.
    fn finish(&mut self, seq: u64) -> Vec<Waker> {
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
        if self.ready_slot().is_some() {
            return Vec::new();
        }
        self.task_seq
            .iter()
            .position(|seq| *seq == Some(self.next_release))
            .and_then(|holder| self.waiting[holder].take())
            .into_iter()
            .collect()
    }

    /// Every ordered input has ended: its read reached its end and every
    /// number it issued is done. Only the tail can publish from now on.
    fn inputs_ended(&self) -> bool {
        self.issued == Some(self.next_release)
    }

    /// The task's current input is done, if it was not already when the writer
    /// took its output from the slot. Returns what may go on now
    /// ([`Self::finish`]).
    fn finish_input(&mut self, task: usize) -> Vec<Waker> {
        let Some(seq) = self.task_seq.get_mut(task).and_then(Option::take) else {
            return Vec::new();
        };
        if seq < self.next_release {
            return Vec::new();
        }
        self.finish(seq)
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

    /// The tail's first publication was accepted: the next one goes on.
    fn pass_tail(&mut self) -> Option<Waker> {
        self.tail.pop_front();
        let next = *self.tail.front()?;
        self.waiting[next].take()
    }

    fn take_waiting(&mut self) -> Vec<Waker> {
        self.waiting.iter_mut().filter_map(Option::take).collect()
    }

    #[cfg(test)]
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
    // Tests: the steps and producer polls the waiting thread ran itself.
    #[cfg(test)]
    helped_steps: usize,
    #[cfg(test)]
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

    /// Whether the thread in Next takes reads. Always while no other step of
    /// the run is under way: nothing else would wake it.
    fn reads(&self) -> bool {
        crate::r390::on(crate::r390::Rule::HelpReads) || self.running == 0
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
            #[cfg(test)]
            {
                self.helped_polls += 1;
            }
            return Some(Help::Poll(producer));
        }
        let step = if worker_pool::on_shared_pool() || !self.reads() {
            self.cpu.pop_front()?
        } else {
            self.cpu.pop_front().or_else(|| self.io.pop_front())?
        };
        #[cfg(test)]
        {
            self.helped_steps += 1;
        }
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
        !self.closed && !self.settled && self.error.is_none()
    }

    /// Whether accepted rows wait for the writer.
    fn holds_rows(&self) -> bool {
        self.page.is_some()
            || self.remainder.is_some()
            || self.queued_rows > 0
            || self.reopened_rows > 0
            || (self.order.as_ref()).is_some_and(|order| order.ready_slot().is_some())
    }

    /// Whether the sink tasks publish into room of their own. Not in a run
    /// that delivers in input order, whose pages wait for their turn in their
    /// sinks, nor while its steps run only for the waiting writer.
    fn has_lanes(&self) -> bool {
        !self.lanes.is_empty()
            && self.order.is_none()
            && !self.help.as_ref().is_some_and(|help| help.on_demand)
    }

    /// Whether sink task `task` has such room.
    fn has_lane(&self, task: usize) -> bool {
        self.has_lanes() && task < self.lanes.len()
    }

    /// Whether the writer waits for more rows than are queued.
    fn is_short(&self) -> bool {
        self.wanted > 0 && self.queued_rows < self.wanted
    }

    /// Puts `page`, of `bytes` bytes, at the end of the queue of a filled outlet.
    /// Returns whether the writer waits for no more than is there now.
    fn enqueue(&mut self, page: Delivery, bytes: usize, task: Option<usize>) -> bool {
        let rows = page.num_rows();
        let lane = task.filter(|task| self.has_lane(*task));
        if let Some(task) = lane {
            let lane = &mut self.lanes[task];
            lane.written += usize::from(page.is_written());
            lane.rows += rows;
            lane.bytes += bytes;
        }
        self.queue.push_back(QueuedPage {
            page,
            task,
            lane: lane.map(|task| (task, bytes)),
        });
        self.queued_rows += rows;
        self.wanted > 0 && !self.is_short()
    }

    /// Whether sink task `task`, which has room of its own, may go on: while it
    /// has some left, and always while the writer waits for more rows than are
    /// queued: these may be only its own to bring. This check and the waker's
    /// registration hold the lock under which the writer takes rows, or finds too
    /// few, and then takes the wakers of the tasks concerned (`take_rows`): no wake
    /// is lost. Nor is the writer's: it holds the lock from finding too few rows
    /// until it waits.
    fn poll_room(&mut self, task: usize, spare: bool, cx: &std::task::Context<'_>) -> Poll<()> {
        let chunks = if spare { lane_chunks() } else { 1 };
        if self.is_short() || self.lanes[task].has_room(self.fill, chunks) {
            return Poll::Ready(());
        }
        let waiting = &mut self.lanes[task].waiting;
        if !waiting.iter().any(|w| w.will_wake(cx.waker())) {
            waiting.push(cx.waker().clone());
        }
        Poll::Pending
    }

    /// The publications waiting for room of their own.
    fn take_lane_waiting(&mut self) -> impl Iterator<Item = Waker> + '_ {
        self.lanes
            .iter_mut()
            .flat_map(|lane| std::mem::take(&mut lane.waiting))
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
        let io_kept = match help.reads() {
            true => (capacity - pool - cpu_by_others).min(io),
            false => 0,
        };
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

/// The waiting writer's demand on an outlet, from `take` until it returns.
/// It opens an on-demand run's gate while no page is there, and the writer
/// counts as an idle waiting thread while it can take the run's work.
/// Withdrawing it, under the lock that decides to return or on drop, hands
/// what was left to this thread to the lanes and the pool in that lock (an
/// on-demand run's gate is closed then: it waits for the next `take`).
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
    state: Mutex<OutletState>,
    changed: Condvar,
    // Of a run with a LIMIT over its join.
    enough: OnceLock<Arc<enough::Enough>>,
    // Of a run whose sink tasks may write their rows in TiDB's form.
    lane_writer: OnceLock<Arc<LaneWriter>>,
    // Of a run over a HashJoin whose probe tasks do not all work all the time.
    probes: OnceLock<Arc<probe_tasks::ProbeTasks>>,
    #[cfg(test)]
    jobs: test_jobs::Jobs,
}

impl Outlet {
    /// The thread waiting on this outlet also runs this run's queued steps
    /// and polls its producer, so the run finishes even when the host pool
    /// has no free thread (for example under a native HashJoin probe fetcher
    /// that waits here from a pool thread).
    fn new() -> Self {
        Self {
            state: Mutex::new(OutletState {
                help: Some(RunHelp {
                    assist: true,
                    ..RunHelp::default()
                }),
                ..OutletState::default()
            }),
            changed: Condvar::new(),
            enough: OnceLock::new(),
            lane_writer: OnceLock::new(),
            probes: OnceLock::new(),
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
    /// per sink task; several tasks have room of their own ([`Self::lanes`]).
    fn filled(self, rows: usize) -> Self {
        lock(&self.state).fill = rows.max(1);
        self
    }

    /// Each of `tasks` sink tasks of a filled outlet, if several, has room of
    /// its own (#refine:#370): it hands over its page and goes on past the
    /// writer until it has `LANE_CHUNKS` chunks of rows or `LANE_BYTES` bytes
    /// here. A statement without memory to spare (`has_spare_memory`) queues
    /// one chunk per task. The writer wakes a task as it takes its rows, and
    /// no other. Native HashJoins queue their workers' chunks for the parent
    /// as well. With pages accepted for the waiting writer only, every take
    /// woke every task to accept one page.
    fn lanes(&self, tasks: usize) {
        let mut state = lock(&self.state);
        if state.fill > 0 && tasks > state.lanes.len().max(1) {
            state.lanes.resize_with(tasks, OutletLane::default);
        }
    }

    /// From now on the run goes on ahead of the writer: an on-demand run whose
    /// producer has found work for several tasks.
    fn run_ahead(&self) {
        let mut state = lock(&self.state);
        let on_demand = state.help.as_mut().map(|help| &mut help.on_demand);
        if !on_demand.is_some_and(std::mem::take) {
            return;
        }
        let handoff = state.handoff(self);
        drop(state);
        handoff.submit();
        self.changed.notify_all();
    }

    /// Whether its steps run only while the writer waits for a page.
    fn is_on_demand(&self) -> bool {
        lock(&self.state)
            .help
            .as_ref()
            .is_some_and(|help| help.on_demand)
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
        wake.extend(state.take_lane_waiting());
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

    /// Each input of this ordered run has one output at most, for a writer
    /// that takes one page at a time (`OrderState`). A second one fails the
    /// run. Set before the run's producer starts.
    fn one_output_each(&self) {
        let mut state = lock(&self.state);
        debug_assert!(state.fill == 0 && state.hold_until_taken);
        if let Some(order) = state.order.as_mut() {
            let slots = order.task_seq.iter().map(|_| OutputSlot::default());
            order.slots = Some(slots.collect());
        }
    }

    /// The output that sink task `task` publishes next has the rows of its
    /// input before the one it fails on.
    fn order_fails(&self, task: usize) {
        let mut state = lock(&self.state);
        if let Some(slots) = state.order.as_mut().and_then(|order| order.slots.as_mut()) {
            slots[task].fails = true;
        }
    }

    /// The ordered pipeline has ended, and what the run hands on after it
    /// comes in no order.
    fn end_ordered_release(&self) {
        let order = lock(&self.state).order.take();
        for publisher in order
            .map(|mut order| order.take_waiting())
            .unwrap_or_default()
        {
            publisher.wake();
        }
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
        let released = order.next_release;
        let wake = order.finish_input(task);
        // An input without an output made way for the one in a slot.
        let ready = order.next_release != released && order.ready_slot().is_some();
        drop(state);
        if ready {
            self.changed.notify_all();
        }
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
    /// now. It does not once a LIMIT over the place of the task's pipe has its
    /// rows (`Outlet::ended`).
    async fn fail_in_order(
        &self,
        statement: &crate::StatementMemory,
        (task, place): (usize, usize),
        error: ExecError,
    ) {
        let turn = poll_fn(|cx| {
            let mut state = lock(&self.state);
            if !state.accepts_work() || self.ended(place) {
                return Poll::Ready(false);
            }
            if let Some(order) = state.order.as_mut() {
                let turn = match order.task_seq.get(task).copied().flatten() {
                    // Also after the writer took its output from the slot.
                    Some(seq) => seq <= order.next_release,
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

    /// Waits until sink task `task` of an ordered run may show what its
    /// current input did: every earlier input is done and, where `asked`, the
    /// writer waits for rows, as a native operator comes to an input only then.
    /// False if the run was stopped or failed, or a LIMIT over the task's pipe
    /// at `place` has its rows.
    async fn input_turn(&self, (task, place): (usize, usize), asked: bool) -> bool {
        poll_fn(|cx| {
            let mut state = lock(&self.state);
            if !state.accepts_work() || self.ended(place) {
                return Poll::Ready(false);
            }
            if let Some(order) = state.order.as_mut() {
                let turn = match order.task_seq.get(task).copied().flatten() {
                    // Also after the writer took its output from the slot.
                    Some(seq) => seq <= order.next_release,
                    None => order.inputs_ended(),
                };
                // Woken as in `fail_in_order`.
                if let Some(waiting) = order.waiting.get_mut(task) {
                    *waiting = (!turn).then(|| cx.waker().clone());
                }
                if !turn {
                    return Poll::Pending;
                }
            }
            let idle = state.wanted == 0 || state.queued_rows >= state.wanted;
            if asked && state.fill > 0 && idle {
                // Woken as a publisher that waits for room.
                if !state.blocked.iter().any(|w| w.will_wake(cx.waker())) {
                    state.blocked.push(cx.waker().clone());
                }
                return Poll::Pending;
            }
            Poll::Ready(true)
        })
        .await
    }

    /// Sink task `task` of an ordered run took input number `seq`.
    fn order_take(&self, task: usize, seq: u64) {
        if let Some(order) = lock(&self.state).order.as_mut() {
            debug_assert!(order.task_seq[task].is_none());
            order.task_seq[task] = Some(seq);
            if let Some(slots) = order.slots.as_mut() {
                slots[task].fails = false;
            }
        }
    }

    /// Tests: a publication from no task of an ordered run.
    #[cfg(test)]
    async fn publish(&self, page: Page) -> Result<(), ExecError> {
        self.publish_from(page, None, None).await
    }

    /// Delivers `page`, an output of sink task `task` (None: a publisher
    /// that is no task of an ordered run).
    ///
    /// A task with room of its own (`Self::lanes`) uses it only as far as
    /// `statement` has memory to spare.
    async fn publish_from(
        &self,
        page: impl Into<Delivery>,
        task: Option<usize>,
        statement: Option<&crate::StatementMemory>,
    ) -> Result<(), ExecError> {
        let page = page.into();
        let rows = page.num_rows();
        self.check_producer()?;
        // An empty page is no delivery: the writer would write its 0-row
        // chunk, which ends the parent's input. The producer goes on to its
        // next page or its end.
        if rows == 0 {
            return Ok(());
        }
        let bytes = page.bytes();
        let mut page = Some(page);
        // The accepted page this publisher waits for the writer to take.
        let mut held = None;
        poll_fn(|cx| {
            // Read with no lock held: a charge that ends the statement locks
            // the outlet from under the trackers.
            let spare = statement.is_none_or(has_spare_memory);
            let mut state = lock(&self.state);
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
            if let (Some(order), Some(task)) = (state.order.as_mut(), task) {
                let seq = order.task_seq.get(task).copied().flatten();
                if let (Some(slots), Some(seq)) = (order.slots.as_mut(), seq) {
                    if let Some(page) = page.take() {
                        if seq < order.next_release {
                            drop(state);
                            return Poll::Ready(Err(ExecError::internal(
                                "a TiForth Projection gave two pages for one",
                            )));
                        }
                        slots[task].output = Some((seq, page));
                        if seq == order.next_release {
                            self.changed.notify_all();
                        }
                    } else if slots[task].output.is_none() {
                        return Poll::Ready(Ok(()));
                    }
                    // The writer takes the page and this waker under the lock.
                    order.waiting[task] = Some(cx.waker().clone());
                    return Poll::Pending;
                }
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
                    Some(_) => {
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
                        order.waiting[task] = Some(cx.waker().clone());
                        return Poll::Pending;
                    }
                }
            }
            // The next tail publication, woken once this one is accepted.
            let pass_tail =
                |state: &mut OutletState| tail.then(|| state.order.as_mut()?.pass_tail()).flatten();
            if state.fill > 0 {
                if let Some(task) = task.filter(|task| state.has_lane(*task)) {
                    if let Some(page) = page.take() {
                        state.accepted = index;
                        if state.enqueue(page, bytes, Some(task)) {
                            self.changed.notify_all();
                        }
                    }
                    return state.poll_room(task, spare, cx).map(Ok);
                }
                // Invariant without such room: a publication is accepted
                // only while the writer waits (`wanted > 0`, set and cleared
                // under this lock) and the queued rows are short of what it
                // asks for; the accepted page may run past them.
                // Once they are queued no page is accepted, even before the
                // woken writer takes them, and none while no writer waits.
                // Each sink task then holds at most one page it cannot
                // publish, and reads no further while it waits here: the run
                // reads at most the pages whose rows the writer received and
                // one page more per sink task.
                //
                // This check and the waker's registration hold the outlet
                // state lock, under which the writer sets `wanted` and takes
                // the waiting publishers' wakers (`take_rows`): either this
                // publisher sees the writer waiting or the writer finds it
                // registered, so no wake is lost.
                if !state.is_short() {
                    if !state.blocked.iter().any(|w| w.will_wake(cx.waker())) {
                        state.blocked.push(cx.waker().clone());
                    }
                    return Poll::Pending;
                }
                state.accepted = index;
                // The waiting writer wakes once its rows are there; the
                // run's end and a failure wake it on their own.
                if state.enqueue(page.take().expect("one accepted delivery"), bytes, task) {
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
                if !state.blocked.iter().any(|w| w.will_wake(cx.waker())) {
                    state.blocked.push(cx.waker().clone());
                }
                return Poll::Pending;
            }
            state.page = Some(page.take().expect("one accepted delivery"));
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

    /// Takes the chunk that sink task `task` handed over last out of the queue, for
    /// the task to write rows of its next page behind those in it, if it has room
    /// and the writer has taken nothing of it. The task gives it back in the same
    /// poll ([`Self::give_back`]); the writer meanwhile does without it, as without
    /// a page that the task still writes.
    ///
    /// Not in a run that delivers in input order: behind the chunk there may be
    /// rows of later inputs. Nor where a page would have to wait for the writer.
    fn reopen(&self, task: usize) -> Option<Arc<Written>> {
        if !crate::r390::on(crate::r390::Rule::Reopen) {
            return None;
        }
        let mut state = lock(&self.state);
        let accepts = state.has_lane(task) || state.is_short();
        if state.fill == 0 || state.order.is_some() || !accepts || !state.accepts_work() {
            return None;
        }
        let at = (state.queue.iter()).rposition(|queued| queued.task == Some(task))?;
        if at == 0 && state.queue_taken > 0 {
            return None;
        }
        match &mut state.queue[at].page {
            Delivery::Written(last) if last.room() > 0 => Arc::get_mut(last)?,
            _ => return None,
        };
        let queued = state.queue.remove(at)?;
        let rows = queued.page.num_rows();
        if let Some((task, bytes)) = queued.lane {
            let lane = &mut state.lanes[task];
            lane.rows -= rows;
            lane.bytes -= bytes;
            lane.written -= 1;
        }
        state.queued_rows -= rows;
        state.reopened_rows += rows;
        #[cfg(test)]
        lane_writer::REOPENED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        match queued.page {
            Delivery::Written(last) => Some(last),
            _ => unreachable!("a written chunk"),
        }
    }

    /// `chunk`, which had `had` rows when [`Self::reopen`] gave it to sink task
    /// `task`, goes back to the writer with those it has now. Also after a failure
    /// of the run: the writer had accepted its rows before.
    fn give_back(&self, chunk: Arc<Written>, had: usize, task: usize) {
        let chunk = Delivery::Written(chunk);
        let bytes = chunk.bytes();
        let mut state = lock(&self.state);
        state.reopened_rows -= had;
        if state.closed {
            // Not under the lock: it gives its bytes back to the statement.
            drop(state);
            drop(chunk);
            return;
        }
        if state.enqueue(chunk, bytes, Some(task)) {
            self.changed.notify_all();
        }
    }

    /// Sink task `task` gave a chunk back: it goes on as after a publication.
    async fn wait_for_room(
        &self,
        task: usize,
        statement: &crate::StatementMemory,
    ) -> Result<(), ExecError> {
        poll_fn(|cx| {
            // Read with no lock held, as in `publish_from`.
            let spare = has_spare_memory(statement);
            let mut state = lock(&self.state);
            if !state.accepts_work() {
                drop(state);
                return Poll::Ready(self.check_producer());
            }
            match state.has_lane(task) {
                true => state.poll_room(task, spare, cx).map(Ok),
                false => Poll::Ready(Ok(())),
            }
        })
        .await
    }

    // Tests: called only AFTER the producer future returned Pending to the
    // host pool. Counts the first page's yields by the producer's waker.
    #[cfg(test)]
    fn yielded(self: &Arc<Self>, waker: &Waker) {
        let mut state = lock(&self.state);
        if let Some(index) = state.blocked.iter().position(|w| w.will_wake(waker)) {
            if state.accepted == 1 && state.first_page_yields.insert(index) {
                self.changed.notify_all();
            }
        }
        // The producer gave its poll up while a page waits for the writer:
        // the producer's own delivery, or a step of its outlet sink.
        let waiting = !state.blocked.is_empty()
            || state.lanes.iter().any(|lane| !lane.waiting.is_empty())
            || state.order.as_ref().is_some_and(OrderState::has_waiting);
        if !state.parked && waiting {
            state.parked = true;
            self.changed.notify_all();
        }
    }

    fn finish(&self) {
        lock(&self.state).finished = true;
        self.changed.notify_all();
    }

    /// The run's pipeline has ended because a LIMIT has its rows, and all of
    /// them are accepted: the writer takes them, and then the end, whatever
    /// read or lookup still goes on. From now on the run is as a closed one,
    /// but for these rows: it starts nothing, and a failure of it is not the
    /// statement's. The gate of an on-demand run stays as it is.
    fn settle(&self) {
        lock(&self.state).settled = true;
        self.changed.notify_all();
    }

    fn close(&self, error: Option<ExecError>) -> Vec<Delivery> {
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
        pages.extend(state.queue.drain(..).map(|queued| queued.page));
        if let Some(slots) = state.order.as_mut().and_then(|order| order.slots.as_mut()) {
            let outputs = slots.iter_mut().filter_map(|slot| slot.output.take());
            pages.extend(outputs.map(|(_, page)| page));
        }
        state.queued_rows = 0;
        state.queue_taken = 0;
        let mut wake = std::mem::take(&mut state.blocked);
        wake.extend(state.take_lane_waiting());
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

    /// Takes `need` queued rows, or all of them if fewer, oldest first, and
    /// the publishers waiting for room: of those with room of their own only
    /// the ones whose rows it took.
    fn take_queued(
        &self,
        state: &mut OutletState,
        need: usize,
    ) -> (Vec<(Delivery, std::ops::Range<usize>)>, Vec<Waker>) {
        let mut rows = need.min(state.queued_rows);
        let mut pages: Vec<(Delivery, std::ops::Range<usize>)> = Vec::new();
        let mut wake = std::mem::take(&mut state.blocked);
        let mut left = rows;
        while left > 0 {
            let start = state.queue_taken;
            let first = state.queue.front().expect("queued rows");
            // A written chunk that no longer fits goes to the next Next whole,
            // by its columns; a native join returns short chunks as well. One that
            // could not be written fails its Next, without rows before it.
            let fits = first.page.num_rows() - start <= left && !first.page.has_failed();
            if !pages.is_empty() && first.page.is_written() && !fits {
                rows -= left;
                break;
            }
            let (page, lane) = (first.page.clone(), first.lane);
            let end = page.num_rows().min(start + left);
            let whole = end == page.num_rows();
            left -= end - start;
            state.queue_taken = if whole { 0 } else { end };
            if whole {
                state.queue.pop_front();
            }
            if let Some((task, bytes)) = lane {
                let lane = &mut state.lanes[task];
                lane.rows -= end - start;
                lane.bytes -= if whole { bytes } else { 0 };
                lane.written -= usize::from(whole && page.is_written());
                if lane.has_room(state.fill, lane_chunks()) {
                    wake.append(&mut lane.waiting);
                }
            }
            pages.push((page, start..end));
        }
        state.queued_rows -= rows;
        #[cfg(test)]
        {
            state.parked = false;
        }
        (pages, wake)
    }

    /// [`Self::take_deliveries`] of a run without a [`LaneWriter`].
    fn take_rows(
        &self,
        required_rows: usize,
    ) -> Result<Option<Vec<(Page, std::ops::Range<usize>)>>, ExecError> {
        let taken = self.take_deliveries(required_rows)?;
        let page = |(page, rows): (Delivery, _)| (page.into_page(), rows);
        Ok(taken.map(|(taken, _)| taken.into_iter().map(page).collect()))
    }

    // Only the native result writer waits. It never polls the producer.
    fn take(
        &self,
        required_rows: usize,
    ) -> Result<Option<(Page, std::ops::Range<usize>)>, ExecError> {
        let taken = self.take_rows(required_rows)?;
        Ok(taken.map(|mut pages| {
            assert_eq!(pages.len(), 1, "a one-page outlet delivers one page");
            pages.pop().expect("one page")
        }))
    }

    /// The writer's next rows: one page's (or the rest of one) from a
    /// one-page outlet; from a filled outlet, `required_rows` rows across
    /// its queued pages, fewer only at the run's end, after a failure or
    /// before a chunk that a task wrote and that does not fit (`take_queued`).
    /// With them, whether they were all there when it came.
    fn take_deliveries(
        &self,
        required_rows: usize,
    ) -> Result<Option<(Vec<(Delivery, std::ops::Range<usize>)>, bool)>, ExecError> {
        // A delivery withdraws the demand under the lock that takes the
        // page, so no step starts once the page is taken.
        let mut demand = WriterDemand::enter(self);
        let mut state = lock(&self.state);
        let waited = state.queued_rows >= required_rows.clamp(1, state.fill.max(1));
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
            if (delivered || state.finished || state.settled || state.closed)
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
            let ended = state.finished || state.settled;
            let terminal = ended || state.closed;
            if state.fill > 0 {
                // A native operator fills its chunk across its input and
                // returns a short one only at its input's end; after a
                // failure the accepted rows go first. A close (KILL or
                // stop) took the queue: its rows are not delivered. With
                // none queued at the run's end the writer asks for nothing.
                let need = required_rows.max(1).min(state.fill);
                if terminal && state.queued_rows == 0 {
                    state.wanted = 0;
                    let error = state.error.clone();
                    drop(state);
                    return error.map_or(Ok(None), |error| Err(Arc::unwrap_or_clone(error)));
                }
                let ready = state.queued_rows >= need
                    || (state.queued_rows > 0 && (ended || state.error.is_some()));
                if ready {
                    state.wanted = 0;
                    let (pages, wake) = self.take_queued(&mut state, need);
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
                    return Ok(Some((pages, waited)));
                }
                // The writer now waits for `need` rows: the publishers waiting
                // for room (registered under this lock) go on, those of
                // `lanes` that few rows holding many bytes fill as well.
                state.wanted = need;
                let mut wake = std::mem::take(&mut state.blocked);
                wake.extend(state.take_lane_waiting());
                if !wake.is_empty() {
                    drop(state);
                    for publisher in wake {
                        publisher.wake();
                    }
                    state = lock(&self.state);
                    continue;
                }
                let helped;
                (state, helped) = self.help(state);
                if helped {
                    continue;
                }
            } else {
                let delivery = if let Some((page, offset)) = state.remainder.take() {
                    Some((page, offset, Vec::new()))
                } else if let Some(page) = state.page.take() {
                    state.taken += 1;
                    #[cfg(test)]
                    {
                        state.parked = false;
                    }
                    Some((page, 0, std::mem::take(&mut state.blocked)))
                } else if let Some((page, wake)) =
                    state.order.as_mut().and_then(OrderState::take_slot)
                {
                    state.accepted += 1;
                    state.taken += 1;
                    #[cfg(test)]
                    {
                        state.parked = false;
                    }
                    Some((page, 0, wake))
                } else {
                    None
                };
                if let Some((page, offset, wake)) = delivery {
                    let end = offset + required_rows.max(1).min(page.num_rows() - offset);
                    if end < page.num_rows() {
                        state.remainder = Some((page.clone(), end));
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
                    return Ok(Some((vec![(page, offset..end)], waited)));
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
            #[cfg(test)]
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
    // The route's conversions, its reads' pages counted in on input edge
    // `edge` (`Boundary::inlet`).
    boundary: Arc<Boundary>,
    edge: u32,
    /// What its reads count in, if they do: the Next of the native operator
    /// that reads it, on whatever thread.
    next_io: Option<Arc<ruv2::NextIoAcc>>,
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
    ) -> Self {
        Self {
            reader,
            input: None,
            chunks,
            _held: Vec::new(),
            boundary: boundary.clone(),
            edge,
            next_io: None,
        }
    }

    fn open_accounted(
        &mut self,
        statement: &crate::StatementMemory,
        operator: i32,
        chunk_tracker: &mut Option<Arc<tidb_memory::Tracker>>,
    ) -> Result<(), ExecError> {
        self.reader.open()?;
        // Taken at Open, or for every read.
        let chunk = if self.chunks.reads_anew() {
            Chunk::default()
        } else {
            self.chunks.take_read(self.reader.as_ref())
        };
        let input = ChargedChunk {
            chunk,
            tracker: chunk_tracker
                .get_or_insert_with(|| statement.operator_tracker(i64::from(operator)))
                .clone(),
        };
        input.tracker.consume(input.chunk.memory_usage());
        // After it, as the native operators above the reading one open
        // after it.
        let held = self.chunks.take_held(self.reader.as_ref());
        self._held = held;
        check(statement)?;
        self.input = Some(input);
        Ok(())
    }

    fn read(
        &mut self,
        schema: &SchemaRef,
        memory: &HostMemory,
        statement: &crate::StatementMemory,
        outlet: &Outlet,
        kept: Option<&KeptInput>,
    ) -> Result<Option<(Page, HostPage)>, ExecError> {
        check(statement)?;
        let input = self.input.as_mut().expect("opened reader");
        // The source mutex is held. This is the admission point even for a
        // worker queued before Close or a peer failure. Native Next can
        // consume buffered rows without ever consulting its transport.
        outlet.check_producer()?;
        if self.chunks.reads_anew() {
            // A new chunk for every read, as native fetches each child
            // chunk (Go `fetchBuildSideRows`); the one before is converted.
            let read = self.chunks.take_read(self.reader.as_ref());
            let replaced = std::mem::replace(&mut input.chunk, read);
            input
                .tracker
                .consume(input.chunk.memory_usage() - replaced.memory_usage());
        }
        let before = input.chunk.memory_usage();
        let result = {
            // No other Next counts this read, wherever the step runs. A step
            // the writer runs inline would otherwise add the native rows to
            // the input of the Next the writer is in.
            let _next_io = ruv2::with_next_io_acc(self.next_io.clone());
            self.reader.next(&mut input.chunk)
        };
        input.tracker.consume(input.chunk.memory_usage() - before);
        result?;
        let rows = input.chunk.num_rows();
        self.chunks.read_returned(rows);
        if rows == 0 {
            return Ok(None);
        }
        // An already-admitted Next may return rows after retirement.
        // Recheck before charging the statement for a frozen Arrow page.
        outlet.check_producer()?;
        let Some(kept) = kept else {
            let page = input_page(
                &input.chunk,
                schema,
                self.reader.ret_field_types(),
                memory,
                self.boundary.inlet(self.edge),
            );
            return page
                .map(|page| Some((page, HostPage::default())))
                .map_err(|e| diagnostic(statement, e));
        };
        let inlet = self.boundary.inlet(self.edge);
        // A reader that reads anew gets its next chunk before the read.
        let next = || match self.chunks.reads_anew() {
            true => Chunk::default(),
            false => kept.next_chunk(self.reader.as_ref()),
        };
        let consume = |bytes| input.tracker.consume(bytes);
        kept.take(&mut input.chunk, next, consume, memory, inlet)
            .map(Some)
            .map_err(|e| diagnostic(statement, e))
    }
}

/// What a reader of a join's input leaves in its chunks (`PlannedJoin::kept`): its
/// pages have only the columns that the join reads.
pub(super) struct KeptInput {
    /// Its chunks, as the rows of its pages.
    pub(super) columns: Arc<ChunkColumns>,
    /// The columns that its pages have, and their types.
    pub(super) slots: Vec<usize>,
    pub(super) schema: SchemaRef,
    pub(super) native: Vec<FieldType>,
    /// It reads into a chunk again once the run is done with it: the join does not
    /// keep the rows of its probe input.
    pub(super) lent: bool,
}

impl KeptInput {
    /// The chunk that `reader` reads into after one that the run took over.
    pub(super) fn next_chunk(&self, reader: &dyn Executor) -> Chunk {
        let returned = self.columns.returned();
        returned.unwrap_or_else(|| reader.new_chunk())
    }

    /// The page of the rows that were read into `chunk`, and its host rows. The
    /// run takes the chunk over, and `next` is there in its place; `consume` is
    /// told by how many bytes that differs.
    pub(super) fn take(
        &self,
        chunk: &mut Chunk,
        next: impl FnOnce() -> Chunk,
        consume: impl FnOnce(i64),
        memory: &HostMemory,
        inlet: Inlet<'_>,
    ) -> Result<(Page, HostPage), ArrowError> {
        // Its rows are named by their places.
        chunk.reconstruct();
        let (schema, native) = (&self.schema, &self.native);
        let page = input_page_of(chunk, schema, native, &self.slots, memory, schema, inlet)?;
        let read = std::mem::replace(chunk, next());
        consume(chunk.memory_usage() - read.memory_usage());
        let host = match self.lent {
            true => self.columns.lent(read),
            false => self.columns.page(read),
        };
        let host = host.map_err(|error| ArrowError::ExternalError(Box::new(error)))?;
        Ok((page, HostPage::new(vec![host])))
    }
}

pub(super) fn native_reader(
    reader: &mut Box<dyn Executor>,
) -> &mut crate::table_reader::TableReaderExecutor {
    reader
        .union_scan_reader()
        .and_then(|reader| reader.downcast_mut())
        .expect("a TiForth route reads an unopened ordinary TableReader")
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
    join: Mutex<GroupJoin>,
    complete: mpsc::Sender<()>,
}

impl ProducerGroup {
    /// Spawns one producer.
    fn spawn(
        self: &Arc<Self>,
        producer: impl Future<Output = Result<(), ExecError>> + Send + 'static,
    ) {
        // Capture the statement's labels before submitting each independent poll.
        let producer = with_producer_labels(AssertUnwindSafe(producer).catch_unwind());
        let group = self.clone();
        let future = async move {
            let end = producer
                .await
                .unwrap_or_else(|_| Err(ExecError::internal("TiForth producer panicked")));
            group.retire(end);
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
            lock(&self.outlet.state).retired_producers += 1;
            self.outlet.changed.notify_all();
        }
        if join.remaining != 0 {
            return;
        }
        // Only the last retirement publishes a terminal.
        drop(join);
        self.outlet.finish();
        let _ = self.complete.send(());
        self.outlet.signal();
    }
}

struct Run {
    scope: Arc<ReaderScope>,
    kill_subscription: Option<tidb_sqlkiller::KillSubscription>,
    done: mpsc::Receiver<()>,
    output_check: OutputCheck,
}

impl Run {
    fn stop(&self, error: Option<ExecError>) {
        drop(self.scope.outlet.close(error));
        // A writer wake only reaches a blocked sink. A refill waiting on
        // transport must receive native cancellation BEFORE the producer join.
        self.scope.statement.cancel_coprocessor_workers();
        self.scope.notify_partition();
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
        let taken = self.scope.outlet.take_deliveries(req.required_rows())?;
        let written = (|| {
            let Some((taken, waited)) = taken else {
                check(statement)?;
                lock(&self.scope.outlet.state).check_open()?;
                return Ok(());
            };
            // Until the sink tasks write their rows: what those that waited
            // for the writer cost it.
            let lanes = self.scope.outlet.lane_writer.get();
            let lanes = lanes.filter(|lanes| !lanes.is_on());
            let since = (waited && lanes.is_some()).then(std::time::Instant::now);
            for (page, rows) in taken {
                let page = match page {
                    Delivery::Page(page) => page,
                    Delivery::Written(written) => {
                        written.hand_up(rows, req)?;
                        continue;
                    }
                    Delivery::Kept(kept) => {
                        kept.hand_up(rows, req)?;
                        continue;
                    }
                };
                write_page(
                    &page,
                    rows,
                    output,
                    types,
                    req,
                    &self.output_check,
                    boundary,
                )?;
            }
            if let Some(lanes) = lanes {
                lanes.wrote(since.map(|since| since.elapsed()));
            }
            #[cfg(test)]
            if req.num_rows() > 0 {
                after_write::run();
            }
            check(statement)?;
            lock(&self.scope.outlet.state).check_open()
        })();
        if written.is_err() {
            // A failed Next delivers no row (#refine:#49 B2 PR4, ruling
            // c1a10256 item 3): the pages written before the failure are
            // dropped.
            req.reset();
        }
        written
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
        // A pool thread may still hold the outlet for a moment.
        if let Some(lanes) = self.scope.outlet.lane_writer.get() {
            lanes.release_spare();
        }
    }
}

// The join's lines are for the HashJoin TCP replays only.
macro_rules! eprintln {
    ($($arg:tt)*) => {{
        static TRACED: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var_os("TIFORTH_HASHJOIN_TCP_TRACE").is_some());
        if cfg!(feature = "tiforth-count-test") && *TRACED {
            std::eprintln!($($arg)*);
        }
    }};
}
#[path = "tiforth_sql_hashjoin.rs"]
pub(crate) mod hashjoin;
