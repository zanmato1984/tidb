//! Run the statement's aggregate pipelines on the adapter's runner.

use super::super::tiforth_sql_projection::tiforth_sql_push::window::json_aggregate_error;
use super::typed::{GroupConcatCut, InputValue, InputValues};
use crate::ExecError;
use arrow_array::RecordBatch;
use arrow_schema::{ArrowError, SchemaRef};
use broken_pipeline::{
    OpOutput, PipeOperator, Pipeline, SharedPipeOp, SharedResumer, SharedSinkOp, SharedSourceOp,
    SinkOperator, SourceOperator, TaskContext, ThreadId,
};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tidb_datatype::Datum;
use tidb_executor_aggregate::agg_spill::{AggSpillDiskAction, ParallelAggSpillDiskAction};
use tidb_memory::{ActionOnExceed, ArcAction, Tracker};
use tiforth_collation::CollationError;
use tiforth_functions::{aggregate::DistinctCountError, sql_key::SqlKeyError};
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

use super::super::tiforth_sql_projection::tiforth_sql_push::hashjoin::{OpenJoin, RunChannel};
use super::super::tiforth_sql_projection::tiforth_sql_push::host_run::{
    context, HostError, RunHost,
};

use super::{spill_io, tiforth_tasks::TaskPlan, SpillKind};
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
        generations: Arc<SpillGenerations>,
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
    /// (`SpillKind::Spilling`), over `tasks` input tasks. The native
    /// executor registers `ParallelAggSpillDiskAction` on the same slot;
    /// its flag-only variant: the helper variant blocks the allocating
    /// thread until the spill ends, which a BP task must never do.
    pub(super) fn spilling(
        statement: &crate::StatementMemory,
        id: i64,
        tasks: NonZeroUsize,
    ) -> Self {
        let service = Arc::new(spill_io::NativeSpill::new(statement, id));
        let tracker = statement.operator_tracker(id);
        let (action, flag) = ParallelAggSpillDiskAction::new(&tracker);
        statement
            .session_tracker()
            .fallback_old_and_set_new_action_for_soft_limit(action.clone() as ArcAction);
        Self {
            service,
            action: SpillAction::Spilling {
                action,
                generations: Arc::new(SpillGenerations::new(flag, tasks)),
            },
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

    pub(super) fn binding(&self) -> SpillBinding {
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
            SpillAction::Spilling { generations, .. } => {
                let requests = generations.clone();
                SpillBinding::Spilling(
                    HashAggSpill {
                        service: self.service.clone(),
                        input_id: 0,
                        requested: Arc::new(move |task| requests.requested(task)),
                    },
                    generations.clone(),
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
        if !state.is_open() {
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
        match std::mem::replace(&mut state.hold[task], Hold::Writing) {
            Hold::Writing => {}
            Hold::Free => state.writers += 1,
            // A waiter does not consume; should it, it writes again.
            Hold::Written(resumer) => {
                state.writers += 1;
                drop(state);
                resumer.resume();
            }
        }
        true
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
}

impl SpillGate {
    fn new(generations: Arc<SpillGenerations>) -> SharedPipeOp<TiForthTypes> {
        Arc::new(Self {
            held: generations.seen.iter().map(|_| Mutex::default()).collect(),
            generations,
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
        pipes.push(SpillGate::new(generations.clone()));
    }
    (channels, pipes)
}

/// What the native executor reports for `error`, a failure of the
/// aggregate's run (`From<AggregateError> for ArrowError`), where it is not a
/// diagnostic of the route.
pub(super) fn native_error(error: &ArrowError) -> Option<ExecError> {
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
        // Match the native executor's 1105/HY000 for a failed DISTINCT
        // or group key. Neither the wrapper nor the Rust variant is
        // client text.
        Some(
            AggregateError::Distinct(DistinctCountError::Collation(error))
            | AggregateError::Key(SqlKeyError::Collation(error)),
        ) => Some(ExecError::internal(match error {
            CollationError::UnimplementedPinyinKey => "implement me",
        })),
        Some(AggregateError::SumIntOverflow(error)) => Some(ExecError::from(
            tidb_datatype::types_errors::ERR_OVERFLOW.generate(error.to_string()),
        )),
        _ => json_aggregate_error(error),
    }
}

#[test]
fn key_collation_errors_keep_native_client_text() {
    for (error, expected) in [(CollationError::UnimplementedPinyinKey, "implement me")] {
        for failure in [
            AggregateError::Distinct(DistinctCountError::Collation(error)),
            AggregateError::Key(SqlKeyError::Collation(error)),
        ] {
            assert!(matches!(
                native_error(&failure.into()),
                Some(ExecError::Internal(text)) if text == expected
            ));
        }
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

/// The aggregate's last input pipe: notes that a row reached the aggregate.
struct InputRows(Arc<Proof>);

impl PipeOperator<TiForthTypes> for InputRows {
    fn name(&self) -> &str {
        "aggregate input rows"
    }

    fn pipe(
        &self,
        _ctx: &TaskContext<TiForthTypes>,
        _thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let input = input.ok_or(ProgramError::MissingInput)?;
        if !input.is_empty() {
            self.0.input_rows.store(true, Ordering::Relaxed);
        }
        Ok(OpOutput::PipeEven(input))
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

/// The aggregate's result, until a Limit among the result pipes has its
/// rows. An aggregate that published none fails here: a driver would take
/// it for a run without a result.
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
        let satisfied = |limit: &Arc<Limit>| limit.remaining_input() == 0;
        if self.limits.iter().any(satisfied) {
            return Ok(OpOutput::Finished(None));
        }
        self.proof.output_calls.fetch_add(1, Ordering::Relaxed);
        source.source(ctx, thread)
    }
}

fn check_statement(statement: &crate::StatementMemory) -> Result<(), ArrowError> {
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

/// The result schema the host checks when it receives aggregate pages.
pub(super) fn declared_output(bound: &BoundAggregate) -> SchemaRef {
    let schema = bound.output_schema();
    let types = bound.output_types();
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

#[derive(Clone)]
pub(super) enum BoundAggregate {
    Single(HashAgg),
    Scalar(ScalarAgg),
    Ordered(OrderedAgg),
}

impl BoundAggregate {
    pub(super) fn output_schema(&self) -> &SchemaRef {
        match self {
            Self::Single(bound) => bound.output_schema(),
            Self::Scalar(bound) => bound.output_schema(),
            Self::Ordered(bound) => bound.output_schema(),
        }
    }

    pub(super) fn output_types(&self) -> &[tiforth_functions::scalar::ResultType] {
        match self {
            Self::Single(bound) => bound.output_types(),
            Self::Scalar(bound) => bound.output_types(),
            Self::Ordered(bound) => bound.output_types(),
        }
    }

    /// The tasks that consume its input, and those that merge it.
    pub(super) fn tasks(&self) -> (NonZeroUsize, NonZeroUsize) {
        const ONE: NonZeroUsize = NonZeroUsize::MIN;
        match self {
            Self::Single(bound) => (bound.input_tasks(), bound.output_tasks()),
            Self::Scalar(bound) => (bound.input_tasks(), ONE),
            Self::Ordered(_) => (ONE, ONE),
        }
    }

    pub(super) fn name(&self) -> &'static str {
        match self {
            Self::Single(_) => "HashAgg",
            Self::Scalar(_) => "ScalarAgg",
            Self::Ordered(_) => "OrderedAgg",
        }
    }
}

/// An aggregate's run as its driver takes it: the pipelines, in order, from
/// the native input to the host.
pub(super) struct Stages {
    /// The pipes below the aggregate and the aggregate they feed. `None` for
    /// an OrderedAgg, which is a pipe of `result`.
    pub(super) breaker: Option<Breaker<TiForthTypes>>,
    /// The pipes of the pipeline whose rows the host receives.
    pub(super) result: Vec<SharedPipeOp<TiForthTypes>>,
    /// Those the input tasks finish (`SpillKind::Spilling`).
    generations: Option<Arc<SpillGenerations>>,
}

/// The stages of `bound`. The tasks that consume its input run `input`, the
/// pipes below it. The tasks that merge it run `result`, the pipes above it
/// in its segment, with the Limits `limits` among them: once one has its
/// rows, a breaker hands up no more, and the driver of an OrderedAgg reads no
/// more.
#[allow(clippy::too_many_arguments)]
pub(super) fn stages(
    bound: &BoundAggregate,
    mut input: Vec<SharedPipeOp<TiForthTypes>>,
    memory: HostMemory,
    spill: Option<SpillBinding>,
    result: Vec<SharedPipeOp<TiForthTypes>>,
    limits: Vec<Arc<Limit>>,
    proof: &Arc<Proof>,
    statement: &crate::StatementMemory,
) -> Result<Stages, ArrowError> {
    let statement = statement.clone();
    let check = move || check_statement(&statement);
    input.push(Arc::new(InputRows(proof.clone())));
    let mut generations = None;
    let sink = match bound {
        BoundAggregate::Ordered(bound) => {
            input.push(bound.pipe::<TiForthTypes>(0, memory, check)?);
            input.extend(result);
            return Ok(Stages {
                breaker: None,
                result: input,
                generations,
            });
        }
        BoundAggregate::Scalar(bound) => bound.sink_with_cancel::<TiForthTypes>(memory, check)?,
        BoundAggregate::Single(bound) => match spill {
            Some(SpillBinding::Serial(spill)) => {
                // The native serial position runs one task
                // (`tiforth_tasks`); `serial_spill` takes no other.
                if bound.input_tasks() != NonZeroUsize::MIN {
                    return Err(ArrowError::host("serial spill runs one input task"));
                }
                bound.sink_with_serial_spill::<TiForthTypes>(memory, spill, check)?
            }
            Some(SpillBinding::Spilling(spill, finished)) => {
                generations = Some(finished);
                bound.sink_with_spill::<TiForthTypes>(memory, spill, check)?
            }
            None => bound.sink_with_cancel::<TiForthTypes>(memory, check)?,
        },
    };
    let sink = Arc::new(ResultSink {
        sink,
        proof: proof.clone(),
        limits,
    });
    Ok(Stages {
        breaker: Some(Breaker { pipes: input, sink }),
        result,
        generations,
    })
}

/// What a round's aggregate reads.
pub(super) enum RunFeed {
    Native(SharedSourceOp<TiForthTypes>),
    /// The join its segment starts with.
    Join(OpenJoin),
}

/// The producer of an aggregate on several tasks, or over a join: runs
/// `stages` from `input` to the SQL outlet.
pub(super) async fn produce(
    stages: Stages,
    (input_tasks, result_tasks): (NonZeroUsize, NonZeroUsize),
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
    // On the pages of all channels, on the tasks that take them.
    let (mut channels, mut pipes, joined) = match input {
        RunFeed::Native(source) => (vec![channel(source)], Vec::new(), None),
        RunFeed::Join(join) => {
            let probe = join.build(host, &context).await?;
            (probe.channels, probe.pipes, Some(probe.end))
        }
    };
    if let Some(Breaker { pipes: input, sink }) = stages.breaker {
        pipes.extend(input);
        if let Some(generations) = &stages.generations {
            (channels, pipes) = spilling_input(channels, pipes, joined.is_some(), generations);
        }
        let feed = Pipeline::new(
            "statement aggregate input",
            RunChannel::joined(channels, &pipes),
            sink,
        );
        let result = host.run(&feed, input_tasks.get(), &context).await?;
        if let Some(joined) = joined {
            joined.reached();
        }
        channels = vec![channel(result.ok_or_else(no_result)?)];
        pipes = Vec::new();
    }
    pipes.extend(stages.result);
    let pipeline = Pipeline::new(
        "statement aggregate result",
        RunChannel::joined(channels, &pipes),
        outlet,
    );
    host.run(&pipeline, result_tasks.get(), &context).await?;
    Ok(())
}

#[cfg(test)]
#[path = "tiforth_hash_agg_serial_spill_tests.rs"]
mod serial_spill_tests;
