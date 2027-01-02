//! The end of a run over a join whose LIMIT has its rows (#refine:#328).
//!
//! The Limit is a pipe above the join, on the tasks that hand up the join's
//! rows, and one count for all of them ([`Counting`]). Its native executor
//! stops calling the join's Next once it has its rows. Here every task then
//! ends as if its input had ended ([`Ending`]): one that waits, for a read, a
//! lookup or its turn, is woken and goes on without it. So what holds rows
//! above the Limit hands them up in its drain, and the run is over while a read
//! or a lookup still goes on. Its outlet then tells the writer the end
//! (`Outlet::settle`). Closing the join stops what still goes on, as it does
//! where the operator above needs no more rows.
//!
//! Nothing below the Limit counts from that moment: no read, lookup or run of an
//! inner side begins (`Outlet::check_reads`), and a failure there is none of the
//! statement's.

use super::host_run::InputOrderedFailure;
use super::members::MemberFailure;
use super::*;
use broken_pipeline::{
    OpOutput, PipeOperator, SharedPipeOp, SharedResumer, SharedSourceOp, SourceOperator,
    TaskContext, TaskGroup, ThreadId,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tiforth_operator::limit::Limit;
use tiforth_operator::spill::{poll_spill, SpillFuture, SpillPoll};
use tiforth_pipeline::types::Batch;

/// What a task below a Limit waited for last.
struct Wait {
    /// The pipe or source, by its number, and the task.
    by: (usize, ThreadId),
    /// Where that is above the join.
    place: usize,
    resumer: SharedResumer,
}

/// Whether the Limits of a run have their rows.
pub(super) struct Enough {
    /// The pipes above the join up to the highest Limit that has its rows,
    /// counted from the lowest one. They, the join and what it reads have ended.
    ended: AtomicUsize,
    /// The Limits that take the join's rows as they are.
    bounding: Vec<Arc<Limit>>,
    waits: Mutex<Vec<Wait>>,
    places: AtomicUsize,
    outlet: Weak<Outlet>,
}

impl Enough {
    pub(super) fn new(bounding: Vec<Arc<Limit>>, scope: &ReaderScope) -> Arc<Self> {
        let enough = Arc::new(Self {
            ended: AtomicUsize::new(0),
            bounding,
            waits: Mutex::default(),
            places: AtomicUsize::new(0),
            outlet: Arc::downgrade(&scope.outlet),
        });
        let first = scope.outlet.enough.set(enough.clone()).is_ok();
        debug_assert!(first, "a run has its Limits once");
        enough
    }

    /// Whether a Limit has its rows: nothing below it goes on.
    pub(super) fn reached(&self) -> bool {
        self.ended(0)
    }

    /// Whether the pipe at `place` above the join needs no more rows.
    fn ended(&self, place: usize) -> bool {
        place < self.ended.load(Ordering::SeqCst)
    }

    /// At most `rows`, which the join is asked for: how many the Limits still
    /// take.
    fn left(&self, rows: usize) -> usize {
        if self.reached() {
            return 0;
        }
        let left = |limit: &Arc<Limit>| usize::try_from(limit.remaining_input());
        self.bounding.iter().fold(rows, |rows, limit| {
            rows.min(left(limit).unwrap_or(usize::MAX))
        })
    }

    /// The Limit at `place` has its rows.
    fn end(&self, place: usize) {
        self.ended.fetch_max(place + 1, Ordering::SeqCst);
        // No later input has a turn: the rows counted so far are the last ones.
        if let Some(outlet) = self.outlet.upgrade() {
            outlet.end_ordered_release();
        }
        let waits = std::mem::take(&mut *lock(&self.waits));
        for wait in waits {
            if self.ended(wait.place) {
                wait.resumer.resume();
            }
        }
    }

    /// `task` waits at `place`, the `number`th one, for `resumer`.
    fn waits(&self, (number, place): (usize, usize), task: ThreadId, resumer: &SharedResumer) {
        let by = (number, task);
        let mut waits = lock(&self.waits);
        match waits.iter_mut().find(|wait| wait.by == by) {
            Some(wait) => wait.resumer = resumer.clone(),
            None => waits.push(Wait {
                by,
                place,
                resumer: resumer.clone(),
            }),
        }
        drop(waits);
        // `end` may have come before it was there.
        if self.ended(place) {
            resumer.resume();
        }
    }

    fn number(&self) -> usize {
        self.places.fetch_add(1, Ordering::Relaxed)
    }

    /// The tasks that start once `parked` are resumed start, and end, too.
    pub(super) fn parked(&self, parked: &[SharedResumer]) {
        let number = self.number();
        for (task, resumer) in parked.iter().enumerate() {
            self.waits((number, 0), task, resumer);
        }
    }

    /// `source`, which the join reads, or that of the pipe at `place` above it.
    pub(super) fn source(
        self: &Arc<Self>,
        source: SharedSourceOp<TiForthTypes>,
        place: usize,
    ) -> SharedSourceOp<TiForthTypes> {
        Arc::new(EndingSource {
            source,
            enough: self.clone(),
            at: (self.number(), place),
        })
    }

    /// `pipes`, on `tasks` tasks, up to the join.
    pub(super) fn below(self: &Arc<Self>, pipes: &mut [SharedPipeOp<TiForthTypes>], tasks: usize) {
        for pipe in pipes {
            *pipe = self.pipe(pipe.clone(), 0, tasks);
        }
    }

    /// `pipe`, on `tasks` tasks, at `place` above the join.
    fn pipe(
        self: &Arc<Self>,
        pipe: SharedPipeOp<TiForthTypes>,
        place: usize,
        tasks: usize,
    ) -> SharedPipeOp<TiForthTypes> {
        Arc::new(Ending {
            pipe,
            enough: self.clone(),
            at: (self.number(), place),
            yielded: (0..tasks).map(|_| AtomicBool::new(false)).collect(),
        })
    }
}

impl Outlet {
    /// Whether a LIMIT has its rows.
    pub(super) fn has_enough(&self) -> bool {
        self.ended(0)
    }

    /// Whether one has that is not below the pipe at `place` above the join.
    pub(super) fn ended(&self, place: usize) -> bool {
        (self.enough.get()).is_some_and(|enough| enough.ended(place))
    }

    /// Of `rows`, which the join is asked for, those still wanted.
    pub(super) fn wants(&self, rows: usize) -> usize {
        (self.enough.get()).map_or(rows, |enough| enough.left(rows))
    }

    /// Fails where no read of the join may begin: as [`Self::check_producer`],
    /// and once a LIMIT has its rows.
    pub(super) fn check_reads(&self) -> Result<(), ExecError> {
        if self.has_enough() {
            return Err(ExecError::internal("a TiForth LIMIT has its rows"));
        }
        self.check_producer()
    }
}

/// The pipes above a join for one opening, from the lowest up: the join's last
/// one, whose place is 0, and those of the members.
#[derive(Default)]
pub(super) struct Above {
    pub(super) pipes: Vec<SharedPipeOp<TiForthTypes>>,
    /// Those that count the rows of all tasks.
    pub(super) counting: Vec<CountingPipe>,
    /// The Limits that take the join's rows as they are.
    pub(super) bounding: Vec<Arc<Limit>>,
    /// Where the members report an error.
    pub(super) failure: Option<MemberFailure>,
}

impl Above {
    /// Whether the run ends once a Limit has its rows, for the run of `scope`.
    pub(super) fn enough(&self, scope: &ReaderScope) -> Option<Arc<Enough>> {
        let mut counting = self.counting.iter();
        let limited = counting.any(|pipe| matches!(pipe.counts, Counts::Limit(_)));
        limited.then(|| Enough::new(self.bounding.clone(), scope))
    }

    /// The pipes on `tasks` tasks, which hand the join's rows on in the order
    /// of its inputs where `ordered` is.
    pub(super) fn on(
        mut self,
        tasks: usize,
        ordered: Option<&(InputOrderedFailure, crate::StmtContext)>,
        enough: Option<&Arc<Enough>>,
    ) -> Vec<SharedPipeOp<TiForthTypes>> {
        let mut ends = 0;
        for CountingPipe { at, counts } in self.counting {
            let limit = match counts {
                Counts::Limit(limit) => {
                    ends = at + 1;
                    enough.map(|enough| (limit, enough.clone(), at))
                }
                Counts::OneRow(of) => {
                    let first = of.set(tasks).is_ok();
                    debug_assert!(first, "a MaxOneRow runs once");
                    None
                }
            };
            let turns = ordered.map(|(failure, _)| failure.at(at));
            let pipe = self.pipes[at].clone();
            self.pipes[at] = Counting::over(pipe, limit, turns, tasks);
        }
        if let (Some(ordered), Some(failure)) = (ordered, &self.failure) {
            self.pipes = failure.in_order(self.pipes, tasks, ordered);
        }
        if let Some(enough) = enough {
            for (place, pipe) in self.pipes.iter_mut().enumerate().take(ends) {
                *pipe = enough.pipe(pipe.clone(), place, tasks);
            }
        }
        self.pipes
    }
}

/// A pipe that ends once a Limit above it has its rows, or it has them itself.
struct Ending {
    pipe: SharedPipeOp<TiForthTypes>,
    enough: Arc<Enough>,
    at: (usize, usize),
    /// Of each task, whether BP waits for its `PipeYieldBack`.
    yielded: Vec<AtomicBool>,
}

impl Ending {
    /// One call: `ended` says how it ends.
    fn call(
        &self,
        task: ThreadId,
        ended: OpOutput<Batch>,
        call: impl FnOnce() -> Result<OpOutput<Batch>, ArrowError>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let yielded = &self.yielded[task];
        let end = || match yielded.swap(false, Ordering::Relaxed) {
            true => Ok(OpOutput::PipeYieldBack),
            false => Ok(ended),
        };
        if self.enough.ended(self.at.1) {
            return end();
        }
        let output = call();
        match &output {
            Err(_) if self.enough.ended(self.at.1) => return end(),
            Ok(OpOutput::Blocked(resumer)) => self.enough.waits(self.at, task, resumer),
            Ok(OpOutput::PipeYield) => yielded.store(true, Ordering::Relaxed),
            Ok(OpOutput::PipeYieldBack) => yielded.store(false, Ordering::Relaxed),
            _ => {}
        }
        output
    }
}

impl PipeOperator<TiForthTypes> for Ending {
    fn name(&self) -> &str {
        self.pipe.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let pipe = || self.pipe.pipe(ctx, task, input);
        self.call(task, OpOutput::PipeSinkNeedsMore, pipe)
    }

    fn has_drain(&self) -> bool {
        self.pipe.has_drain()
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let drain = || self.pipe.drain(ctx, task);
        self.call(task, OpOutput::Finished(None), drain)
    }

    /// Such as the build rows of a HashJoin that met none, and the partitions
    /// it wrote.
    fn implicit_source(&self) -> Option<SharedSourceOp<TiForthTypes>> {
        let source = self.pipe.implicit_source()?;
        Some(self.enough.source(source, self.at.1))
    }
}

/// A source that ends once a Limit above it has its rows.
struct EndingSource {
    source: SharedSourceOp<TiForthTypes>,
    enough: Arc<Enough>,
    at: (usize, usize),
}

impl SourceOperator<TiForthTypes> for EndingSource {
    fn name(&self) -> &str {
        self.source.name()
    }

    fn source(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        if self.enough.ended(self.at.1) {
            return Ok(OpOutput::Finished(None));
        }
        let output = self.source.source(ctx, task);
        match &output {
            Err(_) if self.enough.ended(self.at.1) => return Ok(OpOutput::Finished(None)),
            Ok(OpOutput::Blocked(resumer)) => self.enough.waits(self.at, task, resumer),
            _ => {}
        }
        output
    }

    fn frontend(&self) -> Vec<TaskGroup<TiForthTypes>> {
        match self.enough.ended(self.at.1) {
            true => Vec::new(),
            false => self.source.frontend(),
        }
    }

    fn backend(&self) -> Option<TaskGroup<TiForthTypes>> {
        match self.enough.ended(self.at.1) {
            true => None,
            false => self.source.backend(),
        }
    }
}

/// Rows that wait for their input's turn, and that turn.
type Waiting = (Batch, SpillFuture<bool>);

/// A pipe that counts the rows of all its tasks: a Limit or a MaxOneRow. Where
/// the join hands its rows on in the order of its inputs, a task counts only
/// once those of every earlier input are counted.
struct Counting {
    pipe: SharedPipeOp<TiForthTypes>,
    /// The Limit it is, with its place above the join.
    limit: Option<(Arc<Limit>, Arc<Enough>, usize)>,
    ordered: Option<InputOrderedFailure>,
    /// Of each task.
    waiting: Vec<Mutex<Option<Waiting>>>,
}

impl Counting {
    fn over(
        pipe: SharedPipeOp<TiForthTypes>,
        limit: Option<(Arc<Limit>, Arc<Enough>, usize)>,
        ordered: Option<InputOrderedFailure>,
        tasks: usize,
    ) -> SharedPipeOp<TiForthTypes> {
        let tasks = if ordered.is_some() { tasks } else { 0 };
        Arc::new(Self {
            pipe,
            limit,
            ordered,
            waiting: (0..tasks).map(|_| Mutex::default()).collect(),
        })
    }
}

impl PipeOperator<TiForthTypes> for Counting {
    fn name(&self) -> &str {
        self.pipe.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        mut input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        if let Some(ordered) = &self.ordered {
            let mut waiting = lock(&self.waiting[task]);
            if let Some(rows) = input.take() {
                *waiting = Some((rows, ordered.next_in_order(task)));
            }
            if let Some((_, turn)) = &mut *waiting {
                let goes_on = match poll_spill(ctx, turn)? {
                    SpillPoll::Blocked(resumer) => return Ok(OpOutput::Blocked(resumer)),
                    SpillPoll::Ready(goes_on) => goes_on?,
                };
                input = waiting.take().map(|(rows, _)| rows);
                if !goes_on {
                    // The run has stopped or failed.
                    return Ok(OpOutput::PipeSinkNeedsMore);
                }
            }
        }
        let output = self.pipe.pipe(ctx, task, input)?;
        if let Some((limit, enough, place)) = &self.limit {
            if limit.remaining_input() == 0 {
                enough.end(*place);
            }
        }
        Ok(output)
    }

    fn has_drain(&self) -> bool {
        self.pipe.has_drain()
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.pipe.drain(ctx, task)
    }

    fn implicit_source(&self) -> Option<SharedSourceOp<TiForthTypes>> {
        self.pipe.implicit_source()
    }
}
