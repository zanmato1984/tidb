//! How many of a HashJoin's probe tasks work: one of them, or all.
//!
//! Every page that several tasks compute is handed from thread to thread, which
//! only pays for one that is dear to compute (`tiforth_overlap.rs`). While one
//! task works, the thread that waits for the rows runs it, and hands nothing on.
//! The join goes from one task to all once their pages pay, and back once they do
//! not. That is one rule for every join; two joins only differ in how many tasks
//! they start with ([`ProbeStart`]).
//!
//! No task waits for one that has ended. Whether a task may rest, whether
//! another one works and whether that one has met the end of the input is all
//! decided under one lock ([`ProbeTasks::state`]):
//! - a task rests only while another one works;
//! - a task that works comes back for its next page, or fails the run;
//! - the last one that works wakes the next when it meets the end of the input.
//!
//! So as long as a task rests one works, whichever of them ends first.

use super::host_run::{HostError, StepTasks};
use super::*;
use crate::driver::physical_builder::tiforth_sql_projection::overlap::PAYS;
use broken_pipeline::{
    OpOutput, SharedResumer, SharedSourceOp, SourceOperator, TaskContext, TaskGroup, ThreadId,
};
use broken_pipeline_schedule::detail::CallbackResumer;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tiforth_pipeline::types::Batch;

/// What pages in a row, each of which pays, have to save before all tasks start:
/// two that just pay, for the clock of one also counts what else the machine
/// does, or one that alone saves as much.
const START: Duration = Duration::from_micros(2 * PAYS.as_micros() as u64);

/// How many pages in a row, over all tasks, have to be too cheap before one task
/// goes on alone. Until then each was handed on for nothing, together for about
/// 0.1 ms (8 x 14 us, see [`PAYS`]): what it costs to wake the others again if
/// that was wrong. An input that is shorter ends first.
const CHEAP_PAGES: usize = 8;

/// The tasks a probe starts with.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ProbeStart {
    /// One, which starts the others.
    One,
    /// All: the rows of the join are dear to write, and in a short input the
    /// pages before that is known are most of the work.
    All,
}

impl ProbeStart {
    /// Of a join that `keeps` columns of its inputs in their chunks, or not. In
    /// tests all tasks work all the time, except inside [`tests::changing_at`].
    #[cfg_attr(test, expect(unused_variables))]
    pub(super) fn of(keeps: bool) -> Option<Self> {
        #[cfg(test)]
        return CHANGES.with_borrow(|changes| Some(changes.as_ref()?.0));
        #[cfg(not(test))]
        crate::r390::on(crate::r390::Rule::Probes).then_some(match keeps {
            true => Self::All,
            false => Self::One,
        })
    }
}

/// The time a task works on a page.
#[derive(Default)]
struct Clock {
    worked: Duration,
    since: Option<Instant>,
}

impl Clock {
    fn go(&mut self) {
        self.since.get_or_insert_with(Instant::now);
    }

    fn stop(&mut self) {
        if let Some(since) = self.since.take() {
            self.worked += since.elapsed();
        }
    }
}

enum ProbeTask {
    /// Starts when this is resumed.
    Unstarted(SharedResumer),
    /// Has not met the end of the input. The clock of its page, if it has one.
    Works(Option<Clock>),
    /// Waits at its next page for this.
    Rests(SharedResumer),
    Ended,
}

struct ProbeState {
    tasks: Vec<ProbeTask>,
    /// One is to work: the others rest when they come for a page.
    alone: bool,
    /// What the last pages in a row that paid have saved, or would have.
    saved: Duration,
    /// How many of the last pages did not pay.
    cheap: usize,
    /// This task gives its thread back once: the thread that waits for the
    /// rows is to run it from now on, or to start the others.
    leaves: Option<ThreadId>,
    /// Tests: the pages so far, and those after which the join changes from one
    /// task to all or back, whatever they cost.
    #[cfg(test)]
    changes: Option<(usize, tests::Changes)>,
}

/// The tasks that go on, for the caller to wake without the lock.
type Woken = Vec<SharedResumer>;

impl ProbeState {
    fn new(start: ProbeStart, tasks: usize) -> Self {
        let task = |task| match start {
            ProbeStart::One if task > 0 => {
                ProbeTask::Unstarted(Arc::new(CallbackResumer::default()))
            }
            _ => ProbeTask::Works(None),
        };
        Self {
            tasks: (0..tasks).map(task).collect(),
            alone: start == ProbeStart::One,
            saved: Duration::ZERO,
            cheap: 0,
            leaves: None,
            #[cfg(test)]
            changes: CHANGES.with_borrow(|changes| Some((0, changes.clone()?.1))),
        }
    }

    fn working(&self) -> impl Iterator<Item = ThreadId> + '_ {
        let works = |task: &ThreadId| matches!(self.tasks[*task], ProbeTask::Works(_));
        (0..self.tasks.len()).filter(works)
    }

    fn first_working(&self) -> Option<ThreadId> {
        self.working().next()
    }

    /// What all tasks save on a page that takes one so long.
    fn saves(&self, worked: Duration) -> Duration {
        worked - worked / u32::try_from(self.tasks.len()).unwrap_or(u32::MAX)
    }

    /// `task` comes for its next page, having `worked` on one if any.
    fn page(&mut self, worked: Duration, steps: &StepTasks) -> Woken {
        #[cfg(test)]
        if let Some((pages, changes)) = &mut self.changes {
            *pages += 1;
            return match (changes.contains(pages), self.alone) {
                (true, true) => self.all(steps),
                (true, false) => {
                    self.alone = true;
                    Woken::new()
                }
                (false, _) => Woken::new(),
            };
        }
        let saves = self.saves(worked);
        if saves >= PAYS {
            self.cheap = 0;
            self.saved += saves;
        } else {
            self.cheap += 1;
            self.saved = Duration::ZERO;
        }
        if self.alone && self.saved >= START {
            return self.all(steps);
        }
        if !self.alone && self.cheap >= CHEAP_PAGES {
            self.alone = true;
            self.saved = Duration::ZERO;
        }
        Woken::new()
    }

    /// `task` has worked so long on a page that it has not finished.
    fn part(&mut self, worked: Duration, steps: &StepTasks) -> Woken {
        #[cfg(test)]
        if self.changes.is_some() {
            return Woken::new();
        }
        match self.alone && self.saved + self.saves(worked) >= START {
            true => self.all(steps),
            false => Woken::new(),
        }
    }

    /// All tasks work from now on.
    fn all(&mut self, steps: &StepTasks) -> Woken {
        self.alone = false;
        (self.saved, self.cheap) = (Duration::ZERO, 0);
        self.leaves = self.first_working();
        (0..self.tasks.len())
            .filter_map(|task| self.wake(task, steps))
            .collect()
    }

    fn wake(&mut self, task: ThreadId, steps: &StepTasks) -> Option<SharedResumer> {
        let state = &mut self.tasks[task];
        let resumer = match state {
            // The run counts it when it starts.
            ProbeTask::Unstarted(resumer) => resumer.clone(),
            ProbeTask::Rests(resumer) => {
                steps.goes_on();
                resumer.clone()
            }
            ProbeTask::Works(_) | ProbeTask::Ended => return None,
        };
        *state = ProbeTask::Works(None);
        Some(resumer)
    }

    /// Whether `task`, which works, is to rest at its next page.
    fn may_rest(&self) -> bool {
        self.alone && self.working().nth(1).is_some()
    }

    fn rest(&mut self, task: ThreadId, resumer: SharedResumer, steps: &StepTasks) {
        debug_assert!(self.may_rest(), "the last task that works does not rest");
        self.tasks[task] = ProbeTask::Rests(resumer);
        steps.rests();
        #[cfg(test)]
        tests::RESTED.fetch_add(1, Ordering::SeqCst);
        if self.working().nth(1).is_none() {
            self.leaves = self.first_working();
        }
    }

    /// `task` has met the end of the input. The last that did wakes the next:
    /// each of them has to end, and may have a page that it asked for before.
    fn end(&mut self, task: ThreadId, steps: &StepTasks) -> Option<SharedResumer> {
        self.tasks[task] = ProbeTask::Ended;
        if self.working().next().is_some() {
            return None;
        }
        let next = (0..self.tasks.len()).find_map(|task| self.wake(task, steps));
        #[cfg(test)]
        tests::WOKEN_LAST.fetch_add(usize::from(next.is_some()), Ordering::SeqCst);
        next
    }
}

/// The probe tasks of a run whose rows the writer takes.
pub(super) struct ProbeTasks {
    state: Mutex<ProbeState>,
    /// The tasks whose steps the run may do now. One that rests is none.
    steps: StepTasks,
}

impl ProbeTasks {
    /// Those of the run of `scope`, which counts them in `steps`.
    pub(super) fn new(
        start: ProbeStart,
        tasks: usize,
        steps: StepTasks,
        scope: &ReaderScope,
    ) -> Arc<Self> {
        let probes = Arc::new(Self {
            state: Mutex::new(ProbeState::new(start, tasks)),
            steps,
        });
        let first = scope.outlet.probes.set(probes.clone()).is_ok();
        debug_assert!(first, "a run has one probe");
        probes
    }

    /// The last tasks of the run start once these are resumed
    /// ([`RunHost::run_parked`](super::host_run::RunHost::run_parked)).
    pub(super) fn unstarted(&self) -> Vec<SharedResumer> {
        let unstarted = |task: &ProbeTask| match task {
            ProbeTask::Unstarted(resumer) => Some(resumer.clone()),
            _ => None,
        };
        lock(&self.state)
            .tasks
            .iter()
            .filter_map(unstarted)
            .collect()
    }

    /// The probe side, which hands `source`'s pages to the tasks that work.
    /// `more`: once it has ended the join has other rows, which all tasks write:
    /// those of the build side without a match, or those that it spilled.
    pub(super) fn source(
        self: &Arc<Self>,
        source: SharedSourceOp<TiForthTypes>,
        more: bool,
        scope: &Arc<ReaderScope>,
    ) -> SharedSourceOp<TiForthTypes> {
        Arc::new(ProbeSource {
            source,
            more,
            probes: self.clone(),
            scope: scope.clone(),
        })
    }

    /// `task` waits until the writer of `outlet` takes rows of its page: it does
    /// not work until [`Self::goes_on`].
    pub(super) fn waits(&self, task: ThreadId, outlet: &Outlet) {
        let mut state = lock(&self.state);
        let ProbeTask::Works(Some(clock)) = &mut state.tasks[task] else {
            return;
        };
        clock.stop();
        let worked = clock.worked;
        let woken = state.part(worked, &self.steps);
        drop(state);
        Self::resume(woken, outlet);
    }

    pub(super) fn goes_on(&self, task: ThreadId) {
        if let ProbeTask::Works(Some(clock)) = &mut lock(&self.state).tasks[task] {
            clock.go();
        }
    }

    fn resume(woken: Woken, outlet: &Outlet) {
        if !woken.is_empty() {
            outlet.run_ahead();
        }
        for resumer in woken {
            resumer.resume();
        }
    }
}

struct ProbeSource {
    source: SharedSourceOp<TiForthTypes>,
    more: bool,
    probes: Arc<ProbeTasks>,
    scope: Arc<ReaderScope>,
}

impl SourceOperator<TiForthTypes> for ProbeSource {
    fn name(&self) -> &str {
        self.source.name()
    }

    fn source(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let ProbeTasks { state, steps } = &*self.probes;
        let mut state = lock(state);
        let worked = match &mut state.tasks[task] {
            ProbeTask::Works(clock) => clock.take().map(|mut clock| {
                clock.stop();
                clock.worked
            }),
            ProbeTask::Rests(resumer) => return Ok(OpOutput::Blocked(resumer.clone())),
            ProbeTask::Unstarted(_) | ProbeTask::Ended => {
                return Err(ArrowError::host("a probe task runs that does not work"))
            }
        };
        let woken = worked.map_or_else(Woken::new, |worked| state.page(worked, steps));
        if state.may_rest() {
            let resumer = ctx.make_resumer()?;
            state.rest(task, resumer.clone(), steps);
            return Ok(OpOutput::Blocked(resumer));
        }
        let leaves = state.leaves.take_if(|leaves| *leaves == task).is_some();
        drop(state);
        ProbeTasks::resume(woken, &self.scope.outlet);
        if leaves {
            let resumer = ctx.make_resumer()?;
            resumer.resume();
            return Ok(OpOutput::Blocked(resumer));
        }
        let page = self.source.source(ctx, task)?;
        match page {
            OpOutput::SourcePipeHasMore(_) => {
                let mut clock = Clock::default();
                clock.go();
                lock(&self.probes.state).tasks[task] = ProbeTask::Works(Some(clock));
            }
            OpOutput::Finished(_) => {
                let mut state = lock(&self.probes.state);
                let next = state.end(task, steps);
                let last = state.first_working().is_none();
                drop(state);
                if let Some(next) = next {
                    next.resume();
                }
                if last && self.more {
                    #[cfg(test)]
                    tests::WENT_AHEAD.fetch_add(1, Ordering::SeqCst);
                    self.scope.outlet.run_ahead();
                }
            }
            _ => {}
        }
        Ok(page)
    }

    fn frontend(&self) -> Vec<TaskGroup<TiForthTypes>> {
        self.source.frontend()
    }

    fn backend(&self) -> Option<TaskGroup<TiForthTypes>> {
        self.source.backend()
    }
}

#[cfg(test)]
thread_local! {
    static CHANGES: std::cell::RefCell<Option<(ProbeStart, tests::Changes)>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(in crate::driver::physical_builder) mod tests {
    use super::*;

    /// The numbers, from 1, of the pages after which the join changes.
    pub(super) type Changes = std::ops::RangeInclusive<usize>;

    /// How often a task rested, and was woken by the last one at the end of the
    /// input, in all tests.
    pub(in crate::driver::physical_builder) static RESTED: AtomicUsize = AtomicUsize::new(0);
    pub(in crate::driver::physical_builder) static WOKEN_LAST: AtomicUsize = AtomicUsize::new(0);

    /// How often a join had more rows after its probe side.
    pub(in crate::driver::physical_builder) static WENT_AHEAD: AtomicUsize = AtomicUsize::new(0);

    /// Runs `test`, on whose thread the probes of joins start with one task or
    /// `all`, and change from one to all and back after the pages of `changes`.
    pub(in crate::driver::physical_builder) fn changing_at<T>(
        all: bool,
        changes: Changes,
        test: impl FnOnce() -> T,
    ) -> T {
        struct Restore(Option<(ProbeStart, Changes)>);
        impl Drop for Restore {
            fn drop(&mut self) {
                CHANGES.set(self.0.take());
            }
        }
        let start = if all {
            ProbeStart::All
        } else {
            ProbeStart::One
        };
        let _restore = Restore(CHANGES.replace(Some((start, changes))));
        test()
    }

    fn us(us: u64) -> Duration {
        Duration::from_micros(us)
    }

    /// Whether one of 5 tasks is to work after each page of so many microseconds.
    fn alone(start: ProbeStart, pages: &[u64]) -> Vec<bool> {
        let mut state = ProbeState::new(start, 5);
        let steps = StepTasks::default();
        let page = |&page: &u64| {
            state.page(us(page), &steps);
            state.alone
        };
        pages.iter().map(page).collect()
    }

    #[test]
    fn all_tasks_start_once_pages_in_a_row_pay() {
        let first = |pages: &[u64]| {
            let alone = alone(ProbeStart::One, pages);
            alone.iter().position(|alone| !alone).map(|at| at + 1)
        };
        // 5 tasks save four fifths of a page.
        assert_eq!(first(&[24; 50]), None);
        assert_eq!(first(&[25; 50]), Some(2));
        assert_eq!(first(&[50; 50]), Some(1));
        assert_eq!(first(&[49, 5, 49, 5, 49]), None);
        assert_eq!(first(&[5, 30, 30]), Some(3));
    }

    #[test]
    fn one_task_goes_on_after_eight_cheap_pages_in_a_row() {
        let first = |pages: &[u64]| {
            let alone = alone(ProbeStart::All, pages);
            alone.iter().position(|alone| *alone).map(|at| at + 1)
        };
        assert_eq!(first(&[24; 50]), Some(8));
        assert_eq!(first(&[25; 50]), None);
        assert_eq!(first(&[5, 5, 5, 5, 5, 5, 5, 25, 5, 5, 5, 5, 5, 5, 5]), None);
        // The same rule takes it back to all.
        let pages = [[5; 8].as_slice(), &[25; 2]].concat();
        assert_eq!(alone(ProbeStart::All, &pages)[7..], [true, true, false]);
    }

    /// The part of a page that is done counts with the pages before it.
    #[test]
    fn a_dear_page_starts_the_others_before_its_end() {
        let steps = StepTasks::default();
        let mut state = ProbeState::new(ProbeStart::One, 5);
        assert!(state.part(us(49), &steps).is_empty());
        assert_eq!(state.part(us(50), &steps).len(), 4);
        let mut state = ProbeState::new(ProbeStart::One, 5);
        assert!(state.page(us(25), &steps).is_empty());
        assert_eq!(state.part(us(25), &steps).len(), 4);
        // They start once, and the one that worked lets the run do it.
        assert_eq!(state.leaves, Some(0));
        assert!(state.part(us(500), &steps).is_empty());
    }

    /// Any order of steps, pages and changes: as long as a task has not ended
    /// one of them works, and in the end all have ended. Every task takes the
    /// page that it asked for, also after the end of the input.
    #[test]
    fn a_task_rests_only_while_another_works() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = move |below: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % below as u64) as usize
        };
        let (mut rested, mut woken_by_end) = (0, 0);
        for round in 0..20_000 {
            let tasks = 2 + random(7);
            let start = [ProbeStart::One, ProbeStart::All][round % 2];
            let steps = StepTasks::default();
            let mut state = ProbeState::new(start, tasks);
            let mut left = random(40);
            loop {
                let working: Vec<_> = state.working().collect();
                if working.is_empty() {
                    break;
                }
                let task = working[random(working.len())];
                // The page before cost nothing, or enough to start all.
                state.page(us([0, 0, 0, 0, 0, 0, 0, 0, 0, 60][random(10)]), &steps);
                if random(4) == 0 {
                    // As if the last pages had been cheap.
                    state.alone = true;
                }
                if state.may_rest() {
                    state.rest(task, Arc::new(CallbackResumer::default()), &steps);
                    rested += 1;
                } else if left > 0 {
                    left -= 1;
                } else {
                    woken_by_end += usize::from(state.end(task, &steps).is_some());
                }
            }
            let ended = |task: &ProbeTask| matches!(task, ProbeTask::Ended);
            assert!(state.tasks.iter().all(ended), "round {round}");
            assert_eq!(steps.count(), 0, "round {round}");
        }
        assert!(rested > 1_000 && woken_by_end > 1_000);
    }
}
