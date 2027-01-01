//! Run the statement's aggregate pipelines on the adapter's runner.

use super::typed::{GroupConcatCut, InputValue, InputValues};
use crate::ExecError;
use arrow_array::RecordBatch;
use arrow_schema::{ArrowError, SchemaRef};
use broken_pipeline::{
    OpOutput, PipeOperator, SharedPipeOp, SharedResumer, SharedSinkOp, SharedSourceOp,
    SinkOperator, SourceOperator, TaskContext, ThreadId,
};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tidb_datatype::Datum;
use tidb_executor_aggregate::agg_spill::{AggSpillDiskAction, ParallelAggSpillDiskAction};
use tidb_memory::{ActionOnExceed, ArcAction, Tracker};
use tiforth_functions::{
    aggregate::DistinctCountError,
    diagnostic,
    scalar::{KernelError, ResultType},
    sql_key::SqlKeyError,
};
use tiforth_memory::HostMemory;
use tiforth_operator::{
    aggregate::AggregateError,
    expression_program::ProgramError,
    hash_agg::{HashAgg, HashAggRoute, HashAggSerialSpill, HashAggShape, HashAggSpill},
    limit::Limit,
    ordered_agg::OrderedAgg,
    scalar_agg::ScalarAgg,
    Batch, TiForthTypes,
};
use tiforth_pipeline::push::Breaker;
use tiforth_types::{BatchPage, PageColumn};

use super::super::tiforth_sql_projection::members::relabelled;
use super::super::tiforth_sql_projection::mysql_error;
use super::super::tiforth_sql_projection::tiforth_sql_push::hashjoin::{OpenJoin, RunChannel};
use super::super::tiforth_sql_projection::tiforth_sql_push::host_run::{
    context, HostError, RunHost, RunTasks,
};

use super::{
    spill_io, tiforth_sort, tiforth_tasks::TaskPlan, tiforth_window, PhysicalPlan, SpillKind,
};
#[cfg(test)]
pub(crate) use spill_io::pause_next_spill_seal;

/// The native spill action of the replaced HashAgg (`SpillKind`), on the
/// session soft-limit slot as the native executor registers it at open.
pub(super) struct Spill {
    service: Arc<spill_io::NativeSpill>,
    action: SpillAction,
    pub(super) tracker: Arc<Tracker>,
}

enum SpillAction {
    /// The native serial `AggSpillDiskAction` and its "in spill mode" flag.
    Serial {
        action: Arc<AggSpillDiskAction>,
        requested: Arc<AtomicBool>,
    },
    /// The native parallel flag action and its per-task generations.
    Spilling {
        action: Arc<ParallelAggSpillDiskAction>,
        flag: Arc<AtomicBool>,
    },
}

impl SpillAction {
    /// The native action's spill requests.
    fn spill_times(&self) -> u32 {
        match self {
            Self::Serial { action, .. } => action.spill_times(),
            Self::Spilling { action, .. } => action.spill_times(),
        }
    }
}

/// What `produce` binds the keyed sink with.
pub(super) enum SpillBinding {
    Serial(HashAggSerialSpill),
    /// The spill route and the generations its input tasks finish.
    Spilling(HashAggSpill, Arc<SpillGenerations>),
}

impl Spill {
    /// For the native serial position (`SpillKind::SerialSpill`).
    pub(super) fn serial(statement: &crate::StatementMemory, id: i64) -> Self {
        let service = Arc::new(spill_io::NativeSpill::new(statement, id));
        let tracker = statement.operator_tracker(id);
        // The native serial action owns the soft-limit request and its
        // spill-round cap. The existing Session hard-limit action still
        // owns refusal during native admission.
        let (action, requested) = AggSpillDiskAction::new(&tracker);
        statement
            .session_tracker()
            .fallback_old_and_set_new_action_for_soft_limit(action.clone() as ArcAction);
        Self {
            service,
            action: SpillAction::Serial { action, requested },
            tracker,
        }
    }

    /// For the native parallel position with parallel spill
    /// (`SpillKind::Spilling`). The native
    /// executor registers `ParallelAggSpillDiskAction` on the same slot;
    /// its flag-only variant: the helper variant blocks the allocating
    /// thread until the spill ends, which a BP task must never do.
    pub(super) fn spilling(statement: &crate::StatementMemory, id: i64) -> Self {
        let service = Arc::new(spill_io::NativeSpill::new(statement, id));
        let tracker = statement.operator_tracker(id);
        let (action, flag) = ParallelAggSpillDiskAction::new(&tracker);
        statement
            .session_tracker()
            .fallback_old_and_set_new_action_for_soft_limit(action.clone() as ArcAction);
        Self {
            service,
            action: SpillAction::Spilling { action, flag },
            tracker,
        }
    }

    /// `serial` or `spilling`, for the trace.
    pub(super) fn kind(&self) -> &'static str {
        match self.action {
            SpillAction::Serial { .. } => "serial",
            SpillAction::Spilling { .. } => "spilling",
        }
    }

    /// Of a run whose aggregate has `tasks` input tasks.
    pub(super) fn binding(&self, tasks: NonZeroUsize) -> SpillBinding {
        match &self.action {
            SpillAction::Serial { requested, .. } => {
                let reset = requested.clone();
                let requested = requested.clone();
                SpillBinding::Serial(HashAggSerialSpill {
                    service: self.service.clone(),
                    input_id: 0,
                    // The native "in spill mode" flag stays set through the
                    // pass. Clear it only after the old state's last output
                    // and before BP opens the reader of its deferred rows.
                    requested: Arc::new(move || requested.load(Ordering::SeqCst)),
                    begin_pass: Arc::new(move || reset.store(false, Ordering::SeqCst)),
                })
            }
            SpillAction::Spilling { flag, .. } => {
                let generations = Arc::new(SpillGenerations::new(flag.clone(), tasks));
                let requests = generations.clone();
                SpillBinding::Spilling(
                    HashAggSpill {
                        service: self.service.clone(),
                        input_id: 0,
                        requested: Arc::new(move |task| requests.requested(task)),
                    },
                    generations,
                )
            }
        }
    }

    /// The action's spill requests (a `spilling` generation each), and the
    /// service's writes, reads, peak and live counts.
    pub(super) fn close(&self) -> (u32, usize, usize, i64, i64) {
        self.service.drain();
        let (writes, reads, peak, live) = self.service.stats();
        (self.action.spill_times(), writes, reads, peak, live)
    }
}

impl Drop for Spill {
    fn drop(&mut self) {
        match &self.action {
            SpillAction::Serial { action, .. } => action.set_finished(),
            SpillAction::Spilling { action, .. } => action.set_finished(),
        }
        // Remaining host blocks can retain the original tracker through their
        // release owner even if native statement retirement already started.
    }
}

/// The native parallel spill flag as per-task spill requests for
/// `sink_with_spill`. Native spills every partial worker when the flag
/// rises; TiForth spills each task on its own, between row ranges. Each
/// rise of the flag opens a generation, which every live task takes at its
/// first `requested(task)` poll. While the flag is set, the native action
/// counts a further soft-limit overrun as served, as native.
///
/// A generation closes, and only then is the flag cleared, once no live
/// task still has to take it and no task that took it still writes it.
/// TiForth's HashAgg sink is blocked while a write is in flight, and polls
/// `requested` and asks for new input only after the write completes. So a
/// task that took the open generation and polls `requested` again has
/// written and continues the rest of its batch on a fresh lane: it is
/// asked again (true), so it spills again after one bounded input range
/// instead of growing a lane over the rest of its batch, and it writes the
/// generation again while that small write is in flight. A task that took
/// the generation has written all it holds once it asks for input again
/// (`next_input`) or ends its input (`finish`). One that asks for input
/// while the generation is still open (another task still writes it) is
/// blocked until it closes: native `waitForTheEndOfSpill`, which keeps
/// every partial worker from consuming more input during a spill. The
/// closer wakes every such task.
///
/// No task waits forever: a blocked task has written and is not a writer,
/// and a task that has not taken the open generation is never blocked, so
/// the generation waits only on running tasks: those that still have to
/// take it or end their input, and writers, each of which either writes
/// one more range or, with its batch done, asks for input and stops
/// writing.
///
/// Memory ordering. Every change of `generation`, `pending`, `hold`,
/// `writers`, `finished` and `live`, every write of `seen` and `open`, and
/// every clear of the flag happen under `state`, so a generation is opened
/// and closed exactly once: a holder of the lock that finds none open opens
/// one only if the flag is still set, and the closer cleared it before
/// releasing the lock, so a stale set flag from before the close cannot
/// reopen. A true `requested` answer and a block are given only under the
/// lock. Outside it, the fast paths only answer "no": in `requested`, a
/// clear flag (one not raised yet is seen at the next poll); in
/// `next_input`, `seen[task] != open`. Only `task` writes `seen[task]`, and
/// its values only grow, so a value equal to the open generation means the
/// task took it. A task that took the open generation finds it in `open`
/// (Release under the lock, Acquire here): its own lock acquisition when
/// taking it ordered the store before, and the generation cannot close
/// while the task still writes it. A stale `open` otherwise only means the
/// task has not taken the generation open now, which `next_input` never
/// blocks on.
pub(super) struct SpillGenerations {
    /// The native `ParallelAggSpillDiskAction`'s flag (SeqCst, as the
    /// action uses it).
    flag: Arc<AtomicBool>,
    /// The open generation, 0 while none is open.
    open: AtomicU64,
    /// The last generation each task took.
    seen: Box<[AtomicU64]>,
    state: Mutex<GenerationState>,
    /// #refine:#390: called when one opens: the tasks without a page have to take it too.
    opened: OnceLock<Box<dyn Fn() + Send + Sync>>,
}

struct GenerationState {
    /// The last generation opened.
    generation: u64,
    /// The live tasks that have not taken the open generation; 0 while
    /// none is open.
    pending: usize,
    /// What each task holds of the open generation; all `Free` while none
    /// is open.
    hold: Box<[Hold]>,
    /// How many `hold` are `Writing`; 0 while none is open.
    writers: usize,
    finished: Box<[bool]>,
    live: usize,
}

/// A task's part in the open generation.
enum Hold {
    /// It has not taken the open generation, or none is open.
    Free,
    /// It took the open generation and has not asked for input since: a
    /// write of it may be in flight, or the task is writing the rest of
    /// its batch range by range (re-requested).
    Writing,
    /// It took the open generation, wrote all it held, and waits at its
    /// next input pull for the generation to close.
    Written(SharedResumer),
}

impl GenerationState {
    /// Whether the last generation opened is still open.
    fn is_open(&self) -> bool {
        self.pending != 0 || self.writers != 0
    }
}

impl SpillGenerations {
    pub(super) fn new(flag: Arc<AtomicBool>, tasks: NonZeroUsize) -> Self {
        Self {
            flag,
            open: AtomicU64::new(0),
            seen: (0..tasks.get()).map(|_| AtomicU64::new(0)).collect(),
            state: Mutex::new(GenerationState {
                generation: 0,
                pending: 0,
                hold: (0..tasks.get()).map(|_| Hold::Free).collect(),
                writers: 0,
                finished: vec![false; tasks.get()].into(),
                live: tasks.get(),
            }),
            opened: OnceLock::new(),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, GenerationState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Whether `task` spills now: at its first poll in a generation (it
    /// takes it), and at every later poll while the generation is open (it
    /// wrote and continues its batch on a fresh lane).
    pub(super) fn requested(&self, task: usize) -> bool {
        let Some(seen) = self.seen.get(task) else {
            return false;
        };
        if !self.flag.load(Ordering::SeqCst) {
            return false;
        }
        let mut state = self.state();
        let opens = !state.is_open();
        if opens {
            // None is open, and a close clears the flag under this lock:
            // a set flag is a rise no generation has taken yet.
            if state.live == 0 || !self.flag.load(Ordering::SeqCst) {
                return false;
            }
            state.generation += 1;
            state.pending = state.live;
            self.open.store(state.generation, Ordering::Release);
        }
        if state.finished[task] {
            return false;
        }
        if seen.load(Ordering::Relaxed) != state.generation {
            // A live task that has not taken the open generation is
            // pending: it takes it now.
            seen.store(state.generation, Ordering::Relaxed);
            state.pending -= 1;
        }
        let opened = self.opened.get().filter(|_| opens);
        match std::mem::replace(&mut state.hold[task], Hold::Writing) {
            Hold::Writing => {}
            Hold::Free => {
                state.writers += 1;
                drop(state);
                opened.iter().for_each(|all| all());
            }
            // A waiter does not consume; should it, it writes again.
            Hold::Written(resumer) => {
                state.writers += 1;
                drop(state);
                resumer.resume();
            }
        }
        true
    }

    /// The open generation, if `task` has not taken it.
    fn owes(&self, task: usize) -> Option<u64> {
        let open = self.open.load(Ordering::Acquire);
        let seen = self.seen.get(task)?;
        (open != 0 && seen.load(Ordering::Relaxed) != open).then_some(open)
    }

    /// `task` asks for its next input: it has written all it held of the
    /// generation it took. The task waits on the returned resumer while
    /// that generation stays open; `None` lets it pull.
    fn next_input(
        &self,
        task: usize,
        ctx: &TaskContext<TiForthTypes>,
    ) -> Result<Option<SharedResumer>, ArrowError> {
        let Some(seen) = self.seen.get(task) else {
            return Ok(None);
        };
        let open = self.open.load(Ordering::Acquire);
        if open == 0 || seen.load(Ordering::Relaxed) != open {
            // It has not taken the open generation, if any: it neither
            // writes it nor waits for it.
            return Ok(None);
        }
        let mut state = self.state();
        if matches!(state.hold[task], Hold::Writing) {
            state.hold[task] = Hold::Free;
            state.writers -= 1;
        }
        let wake = self.close(&mut state);
        let blocked = if state.is_open()
            && !state.finished[task]
            && seen.load(Ordering::Relaxed) == state.generation
        {
            match &state.hold[task] {
                // A task polled again before the close keeps its resumer.
                Hold::Written(resumer) => Ok(Some(resumer.clone())),
                _ => ctx.make_resumer().map(|resumer| {
                    state.hold[task] = Hold::Written(resumer.clone());
                    Some(resumer)
                }),
            }
        } else {
            Ok(None)
        };
        drop(state);
        Self::wake(wake);
        blocked
    }

    /// `task` ended its input: it takes no further generation, and the open
    /// one no longer waits for it.
    pub(super) fn finish(&self, task: usize) {
        let Some(seen) = self.seen.get(task) else {
            return;
        };
        let mut state = self.state();
        if state.finished[task] {
            return;
        }
        state.finished[task] = true;
        state.live -= 1;
        if state.is_open() && seen.load(Ordering::Relaxed) != state.generation {
            state.pending -= 1;
        }
        let mut wake = Vec::new();
        match std::mem::replace(&mut state.hold[task], Hold::Free) {
            Hold::Free => {}
            Hold::Writing => state.writers -= 1,
            Hold::Written(resumer) => wake.push(resumer),
        }
        wake.extend(self.close(&mut state));
        drop(state);
        Self::wake(wake);
    }

    /// `task`, whose input had ended ([`Self::finish`]), has another: that of
    /// a later stage of its pipeline. It takes generations again, the open
    /// one included.
    fn restart(&self, task: usize) {
        let Some(seen) = self.seen.get(task) else {
            return;
        };
        let mut state = self.state();
        if !std::mem::replace(&mut state.finished[task], false) {
            return;
        }
        state.live += 1;
        if state.is_open() && seen.load(Ordering::Relaxed) != state.generation {
            state.pending += 1;
        }
    }

    /// Closes the open generation once no task has to take it or still
    /// writes it: clears the flag and returns the waiters to wake.
    fn close(&self, state: &mut GenerationState) -> Vec<SharedResumer> {
        if state.is_open() || self.open.load(Ordering::Relaxed) == 0 {
            return Vec::new();
        }
        self.open.store(0, Ordering::Release);
        self.flag.store(false, Ordering::SeqCst);
        state
            .hold
            .iter_mut()
            .filter_map(|hold| match std::mem::replace(hold, Hold::Free) {
                Hold::Written(resumer) => Some(resumer),
                Hold::Free | Hold::Writing => None,
            })
            .collect()
    }

    /// Wakes the waiters of a closed generation, outside the lock.
    fn wake(waiters: Vec<SharedResumer>) {
        for waiter in waiters {
            waiter.resume();
        }
    }

    /// The generations opened so far.
    #[cfg(test)]
    pub(super) fn generations(&self) -> u64 {
        self.state().generation
    }
}

/// The `spilling` sink's input. A task that took the open spill generation
/// has written it once it asks for input again, and then waits here until
/// every other task has written it too (`SpillGenerations::next_input`); a
/// task whose input ended no longer holds the open generation
/// (`SpillGenerations::finish`), until a later stage of the pipeline gives
/// it more (`SpillGenerations::restart`).
struct SpillingInput {
    input: SharedSourceOp<TiForthTypes>,
    generations: Arc<SpillGenerations>,
    /// Each task's first call of this source.
    started: Box<[AtomicBool]>,
    /// The channels of each task's stage that have not ended, this one
    /// included.
    channels: Arc<[AtomicUsize]>,
}

impl SpillingInput {
    /// The one input of its stage.
    fn new(input: SharedSourceOp<TiForthTypes>, generations: Arc<SpillGenerations>) -> Self {
        let channels = Self::channels(1, &generations);
        Self::among(channels, input, generations)
    }

    /// `count` channels of a stage, on each task.
    fn channels(count: usize, generations: &SpillGenerations) -> Arc<[AtomicUsize]> {
        let tasks = generations.seen.iter();
        tasks.map(|_| AtomicUsize::new(count)).collect()
    }

    /// One of the `channels` of its stage.
    fn among(
        channels: Arc<[AtomicUsize]>,
        input: SharedSourceOp<TiForthTypes>,
        generations: Arc<SpillGenerations>,
    ) -> Self {
        Self {
            channels,
            started: generations
                .seen
                .iter()
                .map(|_| AtomicBool::new(false))
                .collect(),
            input,
            generations,
        }
    }
}

impl SourceOperator<TiForthTypes> for SpillingInput {
    fn name(&self) -> &str {
        self.input.name()
    }

    fn source(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        if let Some(started) = self.started.get(thread) {
            if !started.swap(true, Ordering::Relaxed) {
                self.generations.restart(thread);
            }
        }
        if let Some(resumer) = self.generations.next_input(thread, ctx)? {
            return Ok(OpOutput::Blocked(resumer));
        }
        let output = self.input.source(ctx, thread)?;
        if matches!(output, OpOutput::Finished(_)) {
            let last = |open: &AtomicUsize| open.fetch_sub(1, Ordering::Relaxed) == 1;
            if self.channels.get(thread).is_none_or(last) {
                self.generations.finish(thread);
            }
        }
        Ok(output)
    }

    fn frontend(&self) -> Vec<broken_pipeline::TaskGroup<TiForthTypes>> {
        self.input.frontend()
    }

    fn backend(&self) -> Option<broken_pipeline::TaskGroup<TiForthTypes>> {
        self.input.backend()
    }
}

/// A pipe before the `spilling` sink whose own source (a join's rows
/// restored after a spill, its unmatched build rows) is an input of a later
/// stage: a [`SpillingInput`] too.
struct SpillingPipe {
    pipe: SharedPipeOp<TiForthTypes>,
    generations: Arc<SpillGenerations>,
}

/// The last pipe before the `spilling` sink where one input page can give
/// the sink many, as a join's: the sink asks for its next page here, not at
/// the source, and waits here as [`SpillingInput`] has it wait. `held`: the
/// page a waiting task holds.
struct SpillGate {
    generations: Arc<SpillGenerations>,
    held: Box<[Mutex<Option<Batch>>]>,
    /// No [`SpillingInput`] tells the end of a task's input: this does.
    ends: bool,
}

impl SpillGate {
    fn new(generations: Arc<SpillGenerations>, ends: bool) -> SharedPipeOp<TiForthTypes> {
        Arc::new(Self {
            held: generations.seen.iter().map(|_| Mutex::default()).collect(),
            generations,
            ends,
        })
    }
}

impl PipeOperator<TiForthTypes> for SpillGate {
    fn name(&self) -> &str {
        "aggregate spill gate"
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let mut held = self.held[thread]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let page = input
            .or_else(|| held.take())
            .ok_or_else(|| ArrowError::host("a spill gate has no page"))?;
        Ok(match self.generations.next_input(thread, ctx)? {
            Some(resumer) => {
                *held = Some(page);
                OpOutput::Blocked(resumer)
            }
            None => OpOutput::PipeEven(page),
        })
    }

    fn has_drain(&self) -> bool {
        self.ends
    }

    fn drain(
        &self,
        _: &TaskContext<TiForthTypes>,
        thread: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.generations.finish(thread);
        Ok(OpOutput::Finished(None))
    }
}

impl PipeOperator<TiForthTypes> for SpillingPipe {
    fn name(&self) -> &str {
        self.pipe.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.pipe.pipe(ctx, thread, input)
    }

    fn has_drain(&self) -> bool {
        self.pipe.has_drain()
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.pipe.drain(ctx, thread)
    }

    fn implicit_source(&self) -> Option<SharedSourceOp<TiForthTypes>> {
        let source = self.pipe.implicit_source()?;
        Some(Arc::new(SpillingInput::new(
            source,
            self.generations.clone(),
        )))
    }
}

/// `channels` and the `pipes` they share as the input of a `spilling` sink
/// whose tasks take the generations of `generations`.
fn spilling_input(
    channels: Vec<RunChannel>,
    pipes: Vec<SharedPipeOp<TiForthTypes>>,
    joined: bool,
    generations: &Arc<SpillGenerations>,
) -> (Vec<RunChannel>, Vec<SharedPipeOp<TiForthTypes>>) {
    let wrapped = |pipe: SharedPipeOp<TiForthTypes>| -> SharedPipeOp<TiForthTypes> {
        if !joined {
            return pipe;
        }
        Arc::new(SpillingPipe {
            pipe,
            generations: generations.clone(),
        })
    };
    let open = SpillingInput::channels(channels.len(), generations);
    let channels = channels
        .into_iter()
        .map(|RunChannel { source, pipes }| RunChannel {
            source: Arc::new(SpillingInput::among(
                open.clone(),
                source,
                generations.clone(),
            )),
            pipes: pipes.into_iter().map(wrapped).collect(),
        })
        .collect();
    let mut pipes: Vec<_> = pipes.into_iter().map(wrapped).collect();
    if joined {
        pipes.push(SpillGate::new(generations.clone(), false));
    }
    (channels, pipes)
}

/// #refine:#390: puts what makes the tasks spill together around the source and the pipes
/// of an input that the `spilling` sink reads.
pub(super) type Around = Box<
    dyn FnOnce(
            SharedSourceOp<TiForthTypes>,
            Vec<SharedPipeOp<TiForthTypes>>,
            Box<dyn Fn() + Send + Sync>,
        ) -> (SharedSourceOp<TiForthTypes>, Vec<SharedPipeOp<TiForthTypes>>)
        + Send,
>;

/// `joined`: behind a probe.
pub(super) fn around(joined: bool, generations: Arc<SpillGenerations>) -> Around {
    Box::new(move |source, pipes, all| {
        let _ = generations.opened.set(all);
        let channel = RunChannel { source, pipes: Vec::new() };
        let (mut channels, pipes) = spilling_input(vec![channel], pipes, joined, &generations);
        let source = Arc::new(Turns {
            input: channels.remove(0).source,
            told: generations.seen.iter().map(|_| AtomicU64::new(0)).collect(),
            generations,
        });
        let pipes = pipes.into_iter().map(|pipe| Arc::new(Passes(pipe)) as SharedPipeOp<TiForthTypes>);
        let mut pipes: Vec<_> = pipes.collect();
        pipes.push(Arc::new(Enters(OnceLock::new())));
        (source, pipes)
    })
}

/// A source whose tasks take the open generation before they look for a page: each gives
/// an empty page for that, which the sink gets, whatever is between.
struct Turns {
    input: SharedSourceOp<TiForthTypes>,
    generations: Arc<SpillGenerations>,
    /// The last generation that each task gave a page for.
    told: Box<[AtomicU64]>,
}

/// Such a page: no columns and no rows.
fn is_turn(page: &Batch) -> bool {
    page.page().num_columns() == 0 && page.page().num_rows() == 0
}

impl SourceOperator<TiForthTypes> for Turns {
    fn name(&self) -> &str {
        self.input.name()
    }

    fn source(&self, ctx: &TaskContext<TiForthTypes>, thread: ThreadId) -> Result<OpOutput<Batch>, ArrowError> {
        if let Some(open) = self.generations.owes(thread) {
            if self.told[thread].swap(open, Ordering::Relaxed) != open {
                let page = RecordBatch::new_empty(Arc::new(arrow_schema::Schema::empty()));
                return Ok(OpOutput::SourcePipeHasMore(Batch::all(Arc::new(page))));
            }
            // It has no groups.
            self.generations.requested(thread);
        }
        self.input.source(ctx, thread)
    }

    fn frontend(&self) -> Vec<broken_pipeline::TaskGroup<TiForthTypes>> {
        self.input.frontend()
    }

    fn backend(&self) -> Option<broken_pipeline::TaskGroup<TiForthTypes>> {
        self.input.backend()
    }
}

/// Lets those pages through.
struct Passes(SharedPipeOp<TiForthTypes>);

impl PipeOperator<TiForthTypes> for Passes {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        match input {
            Some(page) if is_turn(&page) => Ok(OpOutput::PipeEven(page)),
            input => self.0.pipe(ctx, thread, input),
        }
    }

    fn has_drain(&self) -> bool {
        self.0.has_drain()
    }

    fn drain(&self, ctx: &TaskContext<TiForthTypes>, thread: ThreadId) -> Result<OpOutput<Batch>, ArrowError> {
        self.0.drain(ctx, thread)
    }

    fn implicit_source(&self) -> Option<SharedSourceOp<TiForthTypes>> {
        self.0.implicit_source()
    }
}

/// Gives them the columns that the sink reads, as some page before had them.
struct Enters(OnceLock<SchemaRef>);

impl PipeOperator<TiForthTypes> for Enters {
    fn name(&self) -> &str {
        "turn to write"
    }

    fn pipe(
        &self,
        _: &TaskContext<TiForthTypes>,
        _: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let page = input.ok_or_else(|| ArrowError::host("no page before the sink"))?;
        if !is_turn(&page) {
            self.0.get_or_init(|| page.page().schema().clone());
            return Ok(OpOutput::PipeEven(page));
        }
        Ok(match self.0.get() {
            Some(schema) => OpOutput::PipeEven(Batch::all(Arc::new(RecordBatch::new_empty(schema.clone())))),
            None => OpOutput::PipeSinkNeedsMore,
        })
    }
}

/// What the native executor reports for `error`, a failure of the
/// aggregate's run (`From<AggregateError> for ArrowError`), where it is not a
/// diagnostic of the route.
pub(in crate::driver) fn native_error(error: &ArrowError) -> Option<ExecError> {
    let error = match error {
        ArrowError::ExternalError(error) => error.as_ref(),
        ArrowError::IoError(_, error) => return Some(ExecError::SpillFailed(error.to_string())),
        _ => return None,
    };
    if let Some(cut) = error.downcast_ref::<GroupConcatCut>() {
        return Some(ExecError::Eval(cut.0.clone()));
    }
    if let Some(error) = error.downcast_ref::<tidb_chunk::chunk_in_disk::DiskError>() {
        return Some(ExecError::SpillFailed(error.to_string()));
    }
    match error.downcast_ref::<AggregateError>() {
        // A DISTINCT or group key failed as a call over the same value
        // would: the client reads that call's text, 1105 (HY000).
        Some(
            &AggregateError::Distinct(DistinctCountError::Collation(error))
            | &AggregateError::Key(SqlKeyError::Collation(error)),
        ) => diagnostic::failure(&KernelError::Collation { active: 0, error })
            .map(ExecError::internal),
        _ => diagnostic::terminal(error, mysql_error)?.map(ExecError::Mysql),
    }
}

#[test]
fn key_collation_errors_keep_native_client_text() {
    let error = tiforth_collation::CollationError::UnimplementedPinyinKey;
    for failure in [
        AggregateError::Distinct(DistinctCountError::Collation(error)),
        AggregateError::Key(SqlKeyError::Collation(error)),
    ] {
        assert!(matches!(
            native_error(&failure.into()),
            Some(ExecError::Internal(text)) if text == "implement me"
        ));
    }
    let other = AggregateError::Distinct(DistinctCountError::EmptyArguments);
    assert!(native_error(&other.into()).is_none());
}

/// Appends an opening's [`InputValues`] to each input page as constant
/// columns. The first page makes their one-row arrays.
pub(super) struct ValueColumns {
    values: InputValues,
    row: Vec<Datum>,
    memory: HostMemory,
    /// Of the values' own columns.
    schema: SchemaRef,
    aliases: Arc<[Option<usize>]>,
    constants: OnceLock<RecordBatch>,
}

impl ValueColumns {
    /// Reads `row`, this execution's `values`, for the opening that starts
    /// now.
    pub(super) fn new(values: &InputValues, row: &[InputValue], memory: HostMemory) -> Self {
        let fields = values.schema.fields();
        let child = fields.len() - values.len();
        Self {
            row: row.iter().map(InputValue::open).collect(),
            memory,
            schema: Arc::new(arrow_schema::Schema::new(fields[child..].to_vec())),
            aliases: (0..fields.len())
                .map(|at| (at < child).then_some(at))
                .collect(),
            constants: OnceLock::new(),
            values: values.clone(),
        }
    }

    fn constants(&self) -> Result<&RecordBatch, ArrowError> {
        if let Some(constants) = self.constants.get() {
            return Ok(constants);
        }
        let columns = self.values.columns(&self.row, &self.memory)?;
        let page = RecordBatch::try_new(self.schema.clone(), columns)?;
        Ok(self.constants.get_or_init(|| page))
    }

    pub(super) fn append(&self, input: &Batch) -> Result<Batch, ArrowError> {
        let page = input.page();
        let values = self.constants()?.columns().iter().cloned();
        let columns = page.columns().map(PageColumn::cloned);
        let columns = columns.chain(values.map(PageColumn::Constant)).collect();
        let page = BatchPage::try_new(self.values.schema.clone(), columns, page.num_rows())?;
        let output = input.with_page(page).map_err(ProgramError::Layout)?;
        Ok(output.with_shared_columns(input, &self.aliases))
    }
}

impl PipeOperator<TiForthTypes> for ValueColumns {
    fn name(&self) -> &str {
        "aggregate values"
    }

    fn pipe(
        &self,
        _ctx: &TaskContext<TiForthTypes>,
        _thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let input = input.ok_or(ProgramError::MissingInput)?;
        Ok(OpOutput::PipeEven(self.append(&input)?))
    }
}

#[derive(Default)]
pub(super) struct Proof {
    pub(super) merges: AtomicUsize,
    pub(super) output_calls: AtomicUsize,
    /// Set by the first row the aggregate reads ([`InputRows`]).
    input_rows: AtomicBool,
}

impl Proof {
    /// Go's `IsChildReturnEmpty`, once the aggregate has a result: whether
    /// no row reached it.
    pub(super) fn input_empty(&self) -> bool {
        !self.input_rows.load(Ordering::Relaxed)
    }
}

/// A stage's last input pipe: notes that a row reached the stage.
struct InputRows {
    proof: Arc<Proof>,
    /// Those of the pages a Sort, a TopN or a Window was bound over. The
    /// member below declares the same columns by the names and the
    /// nullability of its own expressions.
    declared: Option<SchemaRef>,
}

impl PipeOperator<TiForthTypes> for InputRows {
    fn name(&self) -> &str {
        "stage input rows"
    }

    fn pipe(
        &self,
        _ctx: &TaskContext<TiForthTypes>,
        _thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let input = input.ok_or(ProgramError::MissingInput)?;
        if !input.is_empty() {
            self.proof.input_rows.store(true, Ordering::Relaxed);
        }
        Ok(OpOutput::PipeEven(match &self.declared {
            Some(schema) if input.page().schema_ref() != schema => {
                relabelled(&input, schema, "stage input")?
            }
            _ => input,
        }))
    }
}

/// The aggregate's sink. Its result is read through a [`ResultSource`].
struct ResultSink {
    sink: SharedSinkOp<TiForthTypes>,
    proof: Arc<Proof>,
    limits: Vec<Arc<Limit>>,
}

impl SinkOperator<TiForthTypes> for ResultSink {
    fn name(&self) -> &str {
        self.sink.name()
    }

    fn sink(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.sink.sink(ctx, thread, input)
    }

    fn frontend(&self) -> Vec<broken_pipeline::TaskGroup<TiForthTypes>> {
        self.sink.frontend()
    }

    fn backend(&self) -> Option<broken_pipeline::TaskGroup<TiForthTypes>> {
        self.sink.backend()
    }

    fn implicit_source(&self) -> Option<SharedSourceOp<TiForthTypes>> {
        self.proof.merges.fetch_add(1, Ordering::Relaxed);
        Some(Arc::new(ResultSource {
            source: self.sink.implicit_source(),
            proof: self.proof.clone(),
            limits: self.limits.clone(),
        }))
    }
}

/// The aggregate's result, until a Limit among the pipes it goes through has
/// its rows. An aggregate that published none fails here: a driver would
/// take it for a run without a result.
struct ResultSource {
    source: Option<SharedSourceOp<TiForthTypes>>,
    proof: Arc<Proof>,
    limits: Vec<Arc<Limit>>,
}

fn no_result() -> ArrowError {
    ArrowError::host("bound aggregate has no output")
}

impl SourceOperator<TiForthTypes> for ResultSource {
    fn name(&self) -> &str {
        "aggregate result"
    }

    fn source(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let source = self.source.as_ref().ok_or_else(no_result)?;
        if satisfied(&self.limits) {
            return Ok(OpOutput::Finished(None));
        }
        self.proof.output_calls.fetch_add(1, Ordering::Relaxed);
        source.source(ctx, thread)
    }

    /// A Sort or a TopN that wrote its rows merges them first.
    fn frontend(&self) -> Vec<broken_pipeline::TaskGroup<TiForthTypes>> {
        let source = self.source.as_ref();
        source.map_or_else(Vec::new, |source| source.frontend())
    }

    fn backend(&self) -> Option<broken_pipeline::TaskGroup<TiForthTypes>> {
        self.source.as_ref()?.backend()
    }
}

/// Whether one of `limits` has its rows: what goes through it needs no more.
pub(super) fn satisfied(limits: &[Arc<Limit>]) -> bool {
    limits.iter().any(|limit| limit.remaining_input() == 0)
}

/// The native input, until a Limit above the StreamAggs that read it has its
/// rows.
struct LimitedInput {
    input: SharedSourceOp<TiForthTypes>,
    limits: Vec<Arc<Limit>>,
}

impl SourceOperator<TiForthTypes> for LimitedInput {
    fn name(&self) -> &str {
        self.input.name()
    }

    fn source(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        thread: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        if satisfied(&self.limits) {
            return Ok(OpOutput::Finished(None));
        }
        self.input.source(ctx, thread)
    }

    fn frontend(&self) -> Vec<broken_pipeline::TaskGroup<TiForthTypes>> {
        self.input.frontend()
    }

    fn backend(&self) -> Option<broken_pipeline::TaskGroup<TiForthTypes>> {
        self.input.backend()
    }
}

pub(super) fn check_statement(statement: &crate::StatementMemory) -> Result<(), ArrowError> {
    statement
        .check()
        .map_err(|stop| ArrowError::ComputeError(stop.to_mysql_error().to_string()))
}

pub(super) fn hash_agg_shape(plan: TaskPlan) -> HashAggShape {
    let route = match plan.spill {
        SpillKind::None => HashAggRoute::Resident,
        SpillKind::SerialSpill => HashAggRoute::SerialSpill,
        SpillKind::Spilling => HashAggRoute::Spill,
    };
    HashAggShape {
        input_tasks: plan.tasks,
        merge_tasks: plan.merge_tasks,
        // One spill page at a time, as before the core let several be written.
        spill_writers: NonZeroUsize::MIN,
        // Each merge task restores spilled partitions, as each native final
        // worker does (Go `HashAggFinalWorker.restoreDataFromDisk`).
        restore_tasks: None,
        route,
    }
}

/// `shape` where one task consumes the input, merges it and hands up the
/// result.
pub(super) fn one_task(shape: HashAggShape) -> HashAggShape {
    HashAggShape {
        input_tasks: NonZeroUsize::MIN,
        merge_tasks: NonZeroUsize::MIN,
        ..shape
    }
}

/// The result schema the host checks when it receives the pages of an
/// aggregate, whose results have `types`.
pub(super) fn declared_output(schema: &SchemaRef, types: &[ResultType]) -> SchemaRef {
    if schema
        .fields()
        .iter()
        .zip(types)
        .all(|(field, ty)| field.is_nullable() == ty.nullable)
    {
        return schema.clone();
    }
    Arc::new(arrow_schema::Schema::new_with_metadata(
        schema
            .fields()
            .iter()
            .zip(types)
            .map(|(field, ty)| Arc::new(field.as_ref().clone().with_nullable(ty.nullable)))
            .collect::<Vec<_>>(),
        schema.metadata().clone(),
    ))
}

/// What a stage of a segment runs.
#[derive(Clone)]
pub(super) enum BoundStage {
    Single(HashAgg),
    Scalar(ScalarAgg),
    Ordered(OrderedAgg),
    /// Or a TopN.
    Sort(tiforth_sort::StageSort),
    Window(tiforth_window::StageWindow),
}

impl BoundStage {
    pub(super) fn output_schema(&self) -> &SchemaRef {
        match self {
            Self::Single(bound) => bound.output_schema(),
            Self::Scalar(bound) => bound.output_schema(),
            Self::Ordered(bound) => bound.output_schema(),
            Self::Sort(bound) => bound.output_schema(),
            Self::Window(bound) => bound.output_schema(),
        }
    }

    /// Of an aggregate. The others hand up their input's columns.
    pub(super) fn output_types(&self) -> &[ResultType] {
        match self {
            Self::Single(bound) => bound.output_types(),
            Self::Scalar(bound) => bound.output_types(),
            Self::Ordered(bound) => bound.output_types(),
            Self::Sort(_) | Self::Window(_) => &[],
        }
    }

    /// It for an execution of its `plan`, with result pages of at most `rows`
    /// rows. A ScalarAgg has one row, and an OrderedAgg's pages stay small
    /// (`ORDERED_PAGE_ROWS`).
    pub(super) fn of_execution(
        self,
        plan: &PhysicalPlan,
        rows: NonZeroUsize,
        ctx: &crate::StmtContext,
    ) -> Result<Self, ExecError> {
        Ok(match self {
            Self::Single(bound) => Self::Single(bound.with_output_page_rows(rows)),
            Self::Sort(bound) => {
                let bound = bound.of_execution(plan, rows);
                Self::Sort(bound.map_err(|error| ExecError::internal(error.to_string()))?)
            }
            Self::Window(bound) => Self::Window(bound.of_execution(rows, ctx)?),
            bound => bound,
        })
    }

    pub(super) fn name(&self) -> &'static str {
        match self {
            Self::Single(_) => "HashAgg",
            Self::Scalar(_) => "ScalarAgg",
            Self::Ordered(_) => "OrderedAgg",
            Self::Sort(bound) => bound.kind().name(),
            Self::Window(_) => "Window",
        }
    }
}

/// One stage of a segment, opened, for [`stages`].
pub(super) struct StageRun<'a> {
    pub(super) bound: &'a BoundStage,
    /// The tasks that consume its input.
    pub(super) tasks: NonZeroUsize,
    /// The pipes below it, up to the stage below or the native input,
    /// and the Limits among them that its source stops for.
    pub(super) input: Vec<SharedPipeOp<TiForthTypes>>,
    pub(super) limits: Vec<Arc<Limit>>,
    pub(super) memory: HostMemory,
    pub(super) spill: Option<SpillBinding>,
    /// A Sort's or a TopN's.
    pub(super) sort_spill: Option<tiforth_sort::StageSpill>,
    pub(super) proof: Arc<Proof>,
}

/// A HashAgg, a ScalarAgg, a Sort or a TopN in a segment's run, which has its
/// whole input before it hands up a row.
struct Stage {
    breaker: Breaker<TiForthTypes>,
    /// The tasks that consume its input.
    tasks: NonZeroUsize,
    /// Those these tasks finish (`SpillKind::Spilling`).
    generations: Option<Arc<SpillGenerations>>,
}

/// A segment's run as its driver takes it: the pipelines, in order, from the
/// native input to the host. Each stage reads the result of the one before
/// it. An OrderedAgg or a Window is no stage: it is pipes of the pipeline it
/// stands in.
pub(super) struct Stages {
    stages: Vec<Stage>,
    /// The pipes of the pipeline whose rows the host receives.
    result: Vec<SharedPipeOp<TiForthTypes>>,
    /// The Limits above the OrderedAggs and Windows that read the native input:
    /// once one has its rows, the driver reads no more.
    limits: Vec<Arc<Limit>>,
}

impl Stages {
    /// The Limits its driver stops reading the native input for.
    pub(super) fn input_limits(&self) -> &[Arc<Limit>] {
        &self.limits
    }

    /// For the driver of one task: its breakers and its result pipes.
    pub(super) fn serial(self) -> (Vec<Breaker<TiForthTypes>>, Vec<SharedPipeOp<TiForthTypes>>) {
        let breakers = self.stages.into_iter().map(|stage| stage.breaker);
        (breakers.collect(), self.result)
    }
}

/// The stages of `aggregates`, the lowest first. The tasks that consume an
/// aggregate's input run the pipes below it; those that merge the top one
/// run `result`, the pipes above it, with the Limits `limits` among them.
/// `tasks`: whether one task runs all of it, without a round.
pub(super) fn stages(
    aggregates: Vec<StageRun<'_>>,
    result: Vec<SharedPipeOp<TiForthTypes>>,
    mut limits: Vec<Arc<Limit>>,
    tasks: RunTasks,
    statement: &crate::StatementMemory,
) -> Result<Stages, ArrowError> {
    let one_task = tasks == RunTasks::One;
    // The Limits each aggregate's result goes through before the next breaker
    // or the host, from the top one down, and then the native input's.
    let mut above = Vec::with_capacity(aggregates.len());
    for aggregate in aggregates.iter().rev() {
        let mut below = aggregate.limits.clone();
        // A breaker has its whole input before a Limit above it counts a row,
        // but for a Limit of no rows nothing below it runs.
        let ordered = matches!(
            aggregate.bound,
            BoundStage::Ordered(_) | BoundStage::Window(_)
        );
        let reaches = |limit: &&Arc<Limit>| ordered || limit.remaining_input() == 0;
        below.extend(limits.iter().filter(reaches).cloned());
        above.push(std::mem::replace(&mut limits, below));
    }
    let mut stages = Vec::with_capacity(aggregates.len());
    // Of the pipeline that the next breaker, or the host, takes the rows of.
    let mut pipes = Vec::new();
    for (aggregate, above) in aggregates.into_iter().zip(above.into_iter().rev()) {
        let StageRun {
            bound,
            tasks,
            input,
            memory,
            spill,
            sort_spill,
            proof,
            ..
        } = aggregate;
        let statement = statement.clone();
        let check = move || check_statement(&statement);
        pipes.extend(input);
        let declared = match bound {
            BoundStage::Sort(bound) => Some(bound.schema()),
            BoundStage::Window(bound) => Some(bound.schema()),
            _ => None,
        };
        let rows: SharedPipeOp<TiForthTypes> = Arc::new(InputRows {
            proof: proof.clone(),
            declared: declared.cloned(),
        });
        pipes.push(rows);
        let mut generations = None;
        let sink = match bound {
            BoundStage::Ordered(bound) => {
                pipes.push(bound.pipe::<TiForthTypes>(0, tasks, memory, check)?);
                continue;
            }
            BoundStage::Window(bound) => {
                pipes.extend(bound.pipes(memory, tasks)?);
                continue;
            }
            BoundStage::Sort(bound) => {
                let spill = sort_spill.map(|spill| {
                    pipes.push(spill.held_rows);
                    spill.binding
                });
                bound.sink(memory, spill, check).map_err(ArrowError::from)?
            }
            BoundStage::Scalar(bound) => bound.sink_with_cancel::<TiForthTypes>(memory, check)?,
            BoundStage::Single(bound) => match spill {
                Some(SpillBinding::Serial(spill)) => {
                    // The native serial position runs one task
                    // (`tiforth_tasks`); `serial_spill` takes no other.
                    if bound.input_tasks() != NonZeroUsize::MIN {
                        return Err(ArrowError::host("serial spill runs one input task"));
                    }
                    bound.sink_with_serial_spill::<TiForthTypes>(memory, spill, check)?
                }
                Some(SpillBinding::Spilling(spill, finished)) => {
                    match one_task {
                        true => pipes.push(SpillGate::new(finished, true)),
                        false => generations = Some(finished),
                    }
                    bound.sink_with_spill::<TiForthTypes>(memory, spill, check)?
                }
                None => bound.sink_with_cancel::<TiForthTypes>(memory, check)?,
            },
        };
        let sink = Arc::new(ResultSink {
            sink,
            proof,
            limits: above,
        });
        stages.push(Stage {
            breaker: Breaker {
                pipes: std::mem::take(&mut pipes),
                sink,
            },
            tasks,
            generations,
        });
    }
    pipes.extend(result);
    Ok(Stages {
        stages,
        result: pipes,
        limits,
    })
}

/// What the lowest aggregate of a round reads.
pub(super) enum RunFeed {
    Native(SharedSourceOp<TiForthTypes>),
    /// The join its segment starts with.
    Join(OpenJoin),
}

/// The producer of a segment of several tasks, or over a join: runs `stages`
/// from `input` to the SQL outlet, the last pipeline on `result_tasks` tasks.
pub(super) async fn produce(
    stages: Stages,
    result_tasks: NonZeroUsize,
    input: RunFeed,
    memory: HostMemory,
    host: &RunHost,
) -> Result<(), ArrowError> {
    let context = context::<TiForthTypes>();
    let outlet = host.outlet::<TiForthTypes>(result_tasks.get(), &memory, None);
    let channel = |source| RunChannel {
        source,
        pipes: Vec::new(),
    };
    // The tasks of a join's pipeline, those of them that start later, and the
    // order they fail in.
    let mut start = None;
    // On the pages of all channels, on the tasks that take them.
    let (mut channels, mut pipes, mut joined) = match input {
        RunFeed::Native(mut source) => {
            if !stages.limits.is_empty() {
                source = Arc::new(LimitedInput {
                    input: source,
                    limits: stages.limits,
                });
            }
            (vec![channel(source)], Vec::new(), None)
        }
        // No Limit counts its rows: a HashAgg takes a join's all, and a Limit
        // over a stage that streams starts its own segment over a UnionAll.
        RunFeed::Join(mut join) => {
            let members = join.above.take();
            let probe = join.build(host, &context).await?;
            start = Some((probe.tasks, probe.parked, probe.ordered.zip(members)));
            (probe.channels, probe.pipes, Some(probe.end))
        }
    };
    for stage in stages.stages {
        let Breaker {
            pipes: mut input,
            sink,
        } = stage.breaker;
        let (tasks, parked) = match start.take() {
            Some((tasks, parked, ordered)) => {
                if let Some((ordered, members)) = ordered {
                    input = members.in_order(input, tasks, &ordered);
                }
                (tasks, parked)
            }
            None => (stage.tasks.get(), Vec::new()),
        };
        pipes.extend(input);
        if let Some(generations) = &stage.generations {
            (channels, pipes) = spilling_input(channels, pipes, joined.is_some(), generations);
        }
        let feed = RunChannel::pipeline("statement aggregate input", channels, &pipes, sink, tasks);
        let result = host.run_parked(&feed, tasks, &context, &parked).await?;
        if let Some(joined) = joined.take() {
            joined.reached();
        }
        channels = vec![channel(result.ok_or_else(no_result)?)];
        pipes = Vec::new();
    }
    pipes.extend(stages.result);
    let tasks = result_tasks.get();
    let pipeline = RunChannel::pipeline(
        "statement aggregate result",
        channels,
        &pipes,
        outlet,
        tasks,
    );
    host.run(&pipeline, tasks, &context).await?;
    // No stage took its whole input first.
    if let Some(joined) = joined {
        joined.reached();
    }
    Ok(())
}

#[cfg(test)]
#[path = "tiforth_hash_agg_serial_spill_tests.rs"]
mod serial_spill_tests;

/// #refine:#390: tasks that spill together wait for each other, and some have no page:
/// there are fewer than tasks, or all that are left are for others.
#[cfg(test)]
mod spill_round {
    use super::super::super::tiforth_sql_projection::tiforth_sql_push::simple;
    use super::*;
    use std::time::Duration;

    /// The threads of the pool, all busy until this is dropped.
    struct Busy(#[allow(dead_code)] Vec<std::sync::mpsc::Sender<()>>);

    fn busy(threads: usize) -> Busy {
        use tidb_goruntime::worker_pool;
        worker_pool::start_public_workers_for_test(threads);
        let all = (0..threads).map(|_| {
            let (end, busy) = std::sync::mpsc::channel();
            let (sent, started) = std::sync::mpsc::channel();
            worker_pool::enqueue_public(Box::new(move || {
                sent.send(()).unwrap();
                let _ = busy.recv();
            }));
            started.recv().unwrap();
            end
        });
        Busy(all.collect())
    }

    /// Takes part in the round at each page, but the first one of the thread in Next, if it
    /// is to be `Late`.
    struct Writes(Arc<SpillGenerations>, AtomicUsize, Option<Late>);

    /// Where the tasks stand when the round opens: the one thread of the pool has the
    /// first of them, and was called for a second one. The thread in Next has read all
    /// pages there is room for, and its task has none: they are for the others. Nobody
    /// was called for the last one.
    struct Late {
        next: std::thread::ThreadId,
        busy: Mutex<Option<Busy>>,
        /// The pool has a page.
        came: AtomicBool,
        /// How many pages were read, and how many there is room for then.
        read: Arc<AtomicUsize>,
        room: usize,
    }

    impl Late {
        /// Whether the thread takes part at this page.
        fn stands(&self) -> bool {
            if std::thread::current().id() == self.next {
                let Some(busy) = self.busy.lock().unwrap().take() else { return true };
                drop(busy);
                while !self.came.load(Ordering::SeqCst) {
                    std::thread::yield_now();
                }
                return false;
            }
            if !self.came.swap(true, Ordering::SeqCst) {
                while self.read.load(Ordering::SeqCst) < self.room {
                    std::thread::yield_now();
                }
            }
            true
        }
    }

    impl SinkOperator<TiForthTypes> for Writes {
        fn name(&self) -> &str {
            "writes"
        }

        fn sink(
            &self,
            _: &TaskContext<TiForthTypes>,
            task: ThreadId,
            input: Option<Batch>,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            if input.as_ref().is_some_and(|page| page.page().num_rows() == 0) {
                self.0.requested(task);
            } else if input.is_some() {
                if self.2.as_ref().is_none_or(Late::stands) {
                    self.0.requested(task);
                }
                self.1.fetch_add(1, Ordering::SeqCst);
            }
            Ok(OpOutput::PipeSinkNeedsMore)
        }
    }

    fn ends(pages: usize, tasks: usize, late: Option<Busy>) {
        for (rule, value) in [("SIMPLE", 4), ("HELP", 3), ("LEAD", 2), ("ROOM", 2)] {
            crate::r390::set(rule, value);
        }
        let (ended, end) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let statement = crate::StatementMemory::new(1 << 30, tidb_vardef::OomAction::Log, 1);
            let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
            let flag = Arc::new(AtomicBool::new(true));
            let count = NonZeroUsize::new(tasks).unwrap();
            let generations = Arc::new(SpillGenerations::new(flag.clone(), count));
            let schema: SchemaRef = Arc::new(arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("a", arrow_schema::DataType::Int64, false),
            ]));
            let (own, mut left) = (schema.clone(), pages);
            let read = Arc::new(AtomicUsize::new(0));
            let count = read.clone();
            let input = simple::Input::Pages(Mutex::new(Box::new(move || {
                if left == 0 {
                    return Ok(None);
                }
                left -= 1;
                count.fetch_add(1, Ordering::SeqCst);
                let column = Arc::new(arrow_array::Int64Array::from(vec![left as i64]));
                Ok(Some(Arc::new(RecordBatch::try_new(own.clone(), vec![column]).unwrap())))
            })));
            let late = late.map(|busy| Late {
                next: std::thread::current().id(),
                busy: Mutex::new(Some(busy)),
                came: AtomicBool::new(false),
                read,
                // Two are at work.
                room: tasks + 2,
            });
            let sink = Arc::new(Writes(generations.clone(), AtomicUsize::new(0), late));
            let groups = simple::Groups {
                into: sink.clone(),
                many: None,
                tasks: 1,
                above: Vec::new(),
                around: Some(around(false, generations.clone())),
            };
            let output = simple::Output {
                schema,
                computed: Vec::new(),
                times: Vec::new(),
                rounded: None,
                meta: crate::ExecutorMeta::new(Default::default(), 1, 32, 32),
                memory,
            };
            let mut run = simple::Run::stack(
                Vec::new(),
                (input, Vec::new(), tasks),
                Vec::new(),
                Some(groups),
                output,
                Vec::new(),
                Box::new(|error| ExecError::internal(error.to_string())),
            );
            // The sink has no result to read.
            let error = run.next(&mut tidb_chunk::chunk::Chunk::new_empty_chunk(&[])).unwrap_err();
            let _ = ended.send((format!("{error:?}"), sink.1.load(Ordering::SeqCst), generations.generations()));
        });
        let (error, read, rounds) = end.recv_timeout(Duration::from_secs(5)).expect("the run ends");
        assert!(error.contains("no result"), "{error}");
        assert_eq!(read, pages);
        assert!(rounds > 0);
    }

    /// The thread in Next alone writes the groups of all tasks. One of them was given to
    /// a thread of the pool, for a page, which does not come.
    #[test]
    fn they_all_write_while_the_pool_is_busy() {
        let _busy = busy(1);
        ends(1, 4, None);
        ends(64, 4, None);
    }

    /// The others have no page, and none will come.
    #[test]
    fn a_task_without_a_page_ends_its_part_when_the_input_is_over() {
        ends(1, 4, None);
    }

    /// That of the thread in Next has none, and one more, for which nobody was called:
    /// the pages left are for others, which wait.
    #[test]
    fn a_task_without_a_page_gets_one_when_the_others_wait_for_it() {
        ends(64, 4, Some(busy(1)));
    }
}
