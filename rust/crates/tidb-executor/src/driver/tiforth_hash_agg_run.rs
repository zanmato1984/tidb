//! Run the statement's aggregate pipelines on the adapter's runner.

use super::input::Input;
use crate::ExecError;
use arrow_schema::{ArrowError, SchemaRef};
use broken_pipeline::{
    CompileError, OpOutput, PipeOperator, Pipeline, PipelineChannel, PipelineTypes, SharedPipeOp,
    SharedResumer, SharedSinkOp, SharedSourceOp, SourceOperator, TaskContext, ThreadId,
};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tidb_executor_aggregate::agg_spill::{AggSpillDiskAction, ParallelAggSpillDiskAction};
use tidb_memory::{ActionOnExceed, ArcAction, Tracker};
use tiforth_collation::CollationError;
use tiforth_functions::{
    aggregate::{AggregateCall, CountArgument, CountMode, DistinctCountError},
    cast::CivilTimeZone,
    sql_key::SqlKeyError,
};
use tiforth_memory::HostMemory;
use tiforth_operator::{
    aggregate::AggregateError,
    expression_program::ProgramError,
    hash_agg::{
        GlobalGroupConcat, HashAgg, HashAggColumn, HashAggOutput, HashAggPlan, HashAggRoute,
        HashAggSerialSpill, HashAggShape, HashAggSpill,
    },
    hash_join::HashJoinError,
    limit::Limit,
    ordered_agg::OrderedAgg,
    ordering::OrderingError,
    scalar_agg::ScalarAgg,
    slot_projection::SlotProjection,
    Batch, TiForthTypes,
};
use tiforth_types::{LogicalField, LogicalSchema, SqlKind, SqlType};

use super::super::tiforth_sql_projection::tiforth_sql_push::hashjoin::{JoinTypes, ProbeEnd};
use super::super::tiforth_sql_projection::tiforth_sql_push::host_run::{
    context, HostError, RunHost,
};

use super::{spill_io, SpillKind};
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
        ctx: &TaskContext<Types>,
    ) -> Result<Option<SharedResumer>, Error> {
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
    input: SharedSourceOp<Types>,
    generations: Arc<SpillGenerations>,
    /// Each task's first call of this source.
    started: Box<[AtomicBool]>,
}

impl SpillingInput {
    fn new(input: SharedSourceOp<Types>, generations: Arc<SpillGenerations>) -> Self {
        Self {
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

impl SourceOperator<Types> for SpillingInput {
    fn name(&self) -> &str {
        self.input.name()
    }

    fn source(&self, ctx: &TaskContext<Types>, thread: ThreadId) -> Result<OpOutput<Batch>, Error> {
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
            self.generations.finish(thread);
        }
        Ok(output)
    }

    fn frontend(&self) -> Vec<broken_pipeline::TaskGroup<Types>> {
        self.input.frontend()
    }

    fn backend(&self) -> Option<broken_pipeline::TaskGroup<Types>> {
        self.input.backend()
    }
}

/// A pipe before the `spilling` sink whose own source (a join's rows
/// restored after a spill, its unmatched build rows) is an input of a later
/// stage: a [`SpillingInput`] too.
struct SpillingPipe {
    pipe: SharedPipeOp<Types>,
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
    fn new(generations: Arc<SpillGenerations>) -> SharedPipeOp<Types> {
        Arc::new(Self {
            held: generations.seen.iter().map(|_| Mutex::default()).collect(),
            generations,
        })
    }
}

impl PipeOperator<Types> for SpillGate {
    fn name(&self) -> &str {
        "aggregate spill gate"
    }

    fn pipe(
        &self,
        ctx: &TaskContext<Types>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, Error> {
        let mut held = self.held[thread]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let page = input
            .or_else(|| held.take())
            .ok_or(Error::Protocol("a spill gate has no page"))?;
        Ok(match self.generations.next_input(thread, ctx)? {
            Some(resumer) => {
                *held = Some(page);
                OpOutput::Blocked(resumer)
            }
            None => OpOutput::PipeEven(page),
        })
    }
}

impl PipeOperator<Types> for SpillingPipe {
    fn name(&self) -> &str {
        self.pipe.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<Types>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, Error> {
        self.pipe.pipe(ctx, thread, input)
    }

    fn has_drain(&self) -> bool {
        self.pipe.has_drain()
    }

    fn drain(&self, ctx: &TaskContext<Types>, thread: ThreadId) -> Result<OpOutput<Batch>, Error> {
        self.pipe.drain(ctx, thread)
    }

    fn implicit_source(&self) -> Option<SharedSourceOp<Types>> {
        let source = self.pipe.implicit_source()?;
        Some(Arc::new(SpillingInput::new(
            source,
            self.generations.clone(),
        )))
    }
}

/// `source` and `pipes` as the input of a `spilling` sink whose tasks take
/// the generations of `generations`.
fn spilling_input(
    source: SharedSourceOp<Types>,
    pipes: Vec<SharedPipeOp<Types>>,
    joined: bool,
    generations: &Arc<SpillGenerations>,
) -> (SharedSourceOp<Types>, Vec<SharedPipeOp<Types>>) {
    let source = Arc::new(SpillingInput::new(source, generations.clone()));
    if !joined {
        return (source, pipes);
    }
    let pipes = pipes
        .into_iter()
        .map(|pipe| -> SharedPipeOp<Types> {
            Arc::new(SpillingPipe {
                pipe,
                generations: generations.clone(),
            })
        })
        .chain([SpillGate::new(generations.clone())])
        .collect();
    (source, pipes)
}

#[derive(Debug)]
pub(super) enum Error {
    Operator(AggregateError),
    Arrow(ArrowError),
    Protocol(&'static str),
    /// An operator output broke the BP protocol (`PipelineTypes::protocol_error`).
    ProtocolViolation(String),
    /// BP's `compile` rejected an aggregate pipeline.
    Compile(CompileError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Operator(error) => error.fmt(f),
            Self::Arrow(error) => error.fmt(f),
            Self::Protocol(error) => f.write_str(error),
            Self::ProtocolViolation(message) => {
                write!(f, "operator protocol violation: {message}")
            }
            Self::Compile(error) => write!(f, "BP rejected the pipeline: {error}"),
        }
    }
}

impl Error {
    /// The failure of a member of the aggregate's segment: its pipe's, or
    /// one a page of its rows carried into the aggregate or the outlet
    /// (`DeferredError`). `Err` where the aggregate itself failed.
    pub(super) fn into_member_failure(self) -> Result<ArrowError, Self> {
        match self {
            Self::Arrow(error) | Self::Operator(AggregateError::Arrow(error)) => Ok(error),
            error => Err(error),
        }
    }

    pub(super) fn native_error(&self) -> Option<ExecError> {
        match self {
            // Match the native executor's 1105/HY000 for a failed DISTINCT
            // or group key. Neither the wrapper nor the Rust variant is
            // client text.
            Self::Operator(
                AggregateError::Distinct(DistinctCountError::Collation(error))
                | AggregateError::Key(SqlKeyError::Collation(error)),
            ) => Some(ExecError::internal(match error {
                CollationError::UnimplementedPinyinKey => "implement me",
            })),
            Self::Operator(AggregateError::SumIntOverflow(error)) => Some(ExecError::from(
                tidb_datatype::types_errors::ERR_OVERFLOW.generate(error.to_string()),
            )),
            Self::Operator(AggregateError::Arrow(ArrowError::ExternalError(error))) => error
                .downcast_ref::<tidb_chunk::chunk_in_disk::DiskError>()
                .map(|error| ExecError::SpillFailed(error.to_string())),
            Self::Operator(AggregateError::Arrow(ArrowError::IoError(_, error))) => {
                Some(ExecError::SpillFailed(error.to_string()))
            }
            _ => None,
        }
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
                Error::Operator(failure).native_error(),
                Some(ExecError::Internal(text)) if text == expected
            ));
        }
    }
    let other = Error::Operator(AggregateError::Distinct(DistinctCountError::EmptyArguments));
    assert!(other.native_error().is_none());
}

impl From<AggregateError> for Error {
    fn from(error: AggregateError) -> Self {
        Self::Operator(error)
    }
}

impl From<OrderingError> for Error {
    fn from(error: OrderingError) -> Self {
        Self::Arrow(error.into())
    }
}

impl From<ProgramError> for Error {
    fn from(error: ProgramError) -> Self {
        Self::Arrow(error.into())
    }
}

impl From<ArrowError> for Error {
    fn from(error: ArrowError) -> Self {
        Self::Arrow(error)
    }
}

/// A join's of the aggregate's segment: its own, or one a condition of it
/// reported beside.
impl From<HashJoinError> for Error {
    fn from(error: HashJoinError) -> Self {
        Self::Arrow(error.into())
    }
}

impl From<tiforth_memory::MemoryError> for Error {
    fn from(error: tiforth_memory::MemoryError) -> Self {
        Self::Operator(error.into())
    }
}

impl HostError for Error {
    fn host(message: &'static str) -> Self {
        Self::Protocol(message)
    }

    fn compile(error: CompileError) -> Self {
        Self::Compile(error)
    }
}

pub(super) struct Types;
impl PipelineTypes for Types {
    type Batch = Batch;
    type Error = Error;
    type Context = ();

    fn protocol_error(message: &str) -> Option<Error> {
        Some(Error::ProtocolViolation(message.to_owned()))
    }
}

/// A member of the aggregate's segment as a pipe of the aggregate's
/// pipelines: a fragment's pipe fails with the `ArrowError` of
/// `TiForthTypes`. A Selection, a Limit and a Projection have no implicit
/// source.
struct MemberPipe {
    pipe: SharedPipeOp<TiForthTypes>,
    context: Arc<TaskContext<TiForthTypes>>,
}

impl MemberPipe {
    /// `ctx` as the member's own: every run's resumers are of one kind
    /// (`host_run::context`).
    fn context(&self, ctx: &TaskContext<Types>) -> TaskContext<TiForthTypes> {
        match ctx.input_id() {
            Some(input) => self.context.with_input_id(input),
            None => (*self.context).clone(),
        }
    }
}

impl PipeOperator<Types> for MemberPipe {
    fn name(&self) -> &str {
        self.pipe.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<Types>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, Error> {
        Ok(self.pipe.pipe(&self.context(ctx), thread, input)?)
    }

    fn has_drain(&self) -> bool {
        self.pipe.has_drain()
    }

    fn drain(&self, ctx: &TaskContext<Types>, thread: ThreadId) -> Result<OpOutput<Batch>, Error> {
        Ok(self.pipe.drain(&self.context(ctx), thread)?)
    }
}

/// A join's of the aggregate's segment.
impl JoinTypes for Types {
    fn members(pipes: Vec<SharedPipeOp<TiForthTypes>>) -> Vec<SharedPipeOp<Self>> {
        let context = context::<TiForthTypes>();
        pipes
            .into_iter()
            .map(|pipe| -> SharedPipeOp<Types> {
                Arc::new(MemberPipe {
                    pipe,
                    context: context.clone(),
                })
            })
            .collect()
    }
}

pub(super) struct CountProjection {
    plan: SlotProjection<Types>,
    pages: AtomicUsize,
}

impl CountProjection {
    pub(super) fn new(slots: Box<[usize]>) -> Self {
        Self {
            plan: SlotProjection::select(slots),
            pages: AtomicUsize::new(0),
        }
    }

    pub(super) fn pages(&self) -> usize {
        self.pages.load(Ordering::Relaxed)
    }
}

impl PipeOperator<Types> for CountProjection {
    fn name(&self) -> &str {
        self.plan.name()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<Types>,
        thread: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, Error> {
        let output = self.plan.pipe(ctx, thread, input)?;
        self.pages.fetch_add(1, Ordering::Relaxed);
        Ok(output)
    }
}

#[derive(Default)]
pub(super) struct Proof {
    pub(super) merges: AtomicUsize,
    pub(super) output_calls: AtomicUsize,
}

/// The aggregate's result, until a Limit among the result pipes has its
/// rows.
struct ResultSource(SharedSourceOp<Types>, Arc<Proof>, Vec<Arc<Limit>>);

impl SourceOperator<Types> for ResultSource {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn source(&self, ctx: &TaskContext<Types>, thread: ThreadId) -> Result<OpOutput<Batch>, Error> {
        if self.2.iter().any(|limit| limit.remaining_input() == 0) {
            return Ok(OpOutput::Finished(None));
        }
        self.1.output_calls.fetch_add(1, Ordering::Relaxed);
        self.0.source(ctx, thread)
    }
}

fn check_statement(statement: &crate::StatementMemory) -> Result<(), ArrowError> {
    statement
        .check()
        .map_err(|stop| ArrowError::ComputeError(stop.to_mysql_error().to_string()))
}

pub(super) fn hash_agg_shape(tasks: NonZeroUsize, spill: SpillKind) -> HashAggShape {
    let route = match spill {
        SpillKind::None => HashAggRoute::Resident,
        SpillKind::SerialSpill => HashAggRoute::SerialSpill,
        SpillKind::Spilling => HashAggRoute::Spill,
    };
    HashAggShape {
        route,
        ..HashAggShape::resident(tasks)
    }
}

/// Bind the COUNT key route. The logical key is nullable, as every TiForth
/// input field (`input_fields_from`): a physical NULL forms one NULL group,
/// and the result's receiver checks the plan's declaration
/// (`SqlCountExec`'s exit check;
/// docs/requirements.md#declared-not-null-at-host-receipt). A non-key COUNT
/// column counts by the validity `input` carries as its second field.
pub(super) fn bind(
    input: &Input,
    argument: CountArgument,
    native_key: usize,
    time_zone: CivilTimeZone,
    shape: HashAggShape,
) -> Result<HashAgg, Error> {
    let argument = match argument {
        CountArgument::Column(slot) if slot == native_key => CountArgument::Column(0),
        // Declared NOT NULL, it may still store a NULL (`Input::new`).
        CountArgument::Column(_) => CountArgument::Column(1),
        CountArgument::Rows | CountArgument::Null => argument,
    };
    let schema = input.schema();
    let bigint = SqlType::new(SqlKind::Signed {
        original_bits: 64,
        display_width: None,
    })
    .map_err(AggregateError::from)?;
    let field = [
        LogicalField {
            id: 0,
            name: "key",
            nullable: true,
            sql_type: bigint,
        },
        LogicalField {
            id: 1,
            name: "argument",
            nullable: true,
            sql_type: bigint,
        },
    ];
    let field = &field[..schema.fields().len()];
    let plan = HashAggPlan {
        groups: vec![0],
        calls: vec![AggregateCall::Count {
            mode: CountMode::Complete,
            argument,
        }],
        outputs: vec![
            HashAggOutput {
                column: HashAggColumn::Group(0),
                name: "key".into(),
            },
            HashAggOutput {
                column: HashAggColumn::Aggregate(0),
                name: "count".into(),
            },
        ],
    };
    Ok(HashAgg::bind_plan(
        schema,
        LogicalSchema::new(field).map_err(AggregateError::from)?,
        plan,
        time_zone,
        NonZeroUsize::new(32).unwrap(),
    )?
    .with_shape(shape)?)
}

/// The result schema the host checks when it receives aggregate pages.
pub(super) fn declared_output(bound: &BoundAggregate) -> SchemaRef {
    let schema = bound.output_schema();
    let Some(types) = bound.output_types() else {
        return schema.clone();
    };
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
    GlobalGroupConcat(GlobalGroupConcat),
}

impl BoundAggregate {
    pub(super) fn output_schema(&self) -> &SchemaRef {
        match self {
            Self::Single(bound) => bound.output_schema(),
            Self::Scalar(bound) => bound.output_schema(),
            Self::Ordered(bound) => bound.output_schema(),
            Self::GlobalGroupConcat(bound) => bound.output_schema(),
        }
    }

    pub(super) fn output_types(&self) -> Option<&[tiforth_functions::scalar::ResultType]> {
        match self {
            Self::Single(bound) => Some(bound.output_types()),
            Self::Scalar(bound) => Some(bound.output_types()),
            Self::Ordered(bound) => Some(bound.output_types()),
            Self::GlobalGroupConcat(_) => None,
        }
    }

    pub(super) fn name(&self) -> &'static str {
        match self {
            Self::Single(_) => "HashAgg",
            Self::Scalar(_) => "ScalarAgg",
            Self::Ordered(_) => "OrderedAgg",
            Self::GlobalGroupConcat(_) => "GlobalGroupConcat",
        }
    }
}

/// Run `source` through `pipes` into `sink` on `input_tasks` tasks, tell
/// `joined` its end, and return the source of the sink's result.
async fn complete_sink(
    host: &RunHost,
    context: &Arc<TaskContext<Types>>,
    source: SharedSourceOp<Types>,
    pipes: Vec<SharedPipeOp<Types>>,
    sink: SharedSinkOp<Types>,
    input_tasks: NonZeroUsize,
    joined: Option<ProbeEnd>,
) -> Result<SharedSourceOp<Types>, Error> {
    let feed = Pipeline::new(
        "statement HashAgg input",
        vec![PipelineChannel::new(source, pipes)],
        sink,
    );
    let output = host.run(&feed, input_tasks.get(), context).await?;
    if let Some(joined) = joined {
        joined.reached();
    }
    output.ok_or(Error::Protocol("bound aggregate has no output"))
}

/// What the aggregate's input pipeline starts with.
pub(super) struct AggregateFeed {
    pub(super) source: SharedSourceOp<Types>,
    /// On the source's pages before the aggregate consumes them, on the
    /// tasks that consume them.
    pub(super) pipes: Vec<SharedPipeOp<Types>>,
    /// They start with a join's, which is told when they have run.
    pub(super) joined: Option<ProbeEnd>,
}

/// The aggregate's producer: its pipelines, in order, from `feed` to the SQL
/// outlet. `result_pipes`, with the Limits `limits` among them, run on the
/// aggregate's result before the outlet (the members above it in its
/// segment, or a fused output Projection: one `CountProjection`).
#[allow(clippy::too_many_arguments)]
pub(super) async fn produce(
    bound: BoundAggregate,
    feed: AggregateFeed,
    memory: HostMemory,
    spill: Option<SpillBinding>,
    result_pipes: Vec<SharedPipeOp<Types>>,
    limits: Vec<Arc<Limit>>,
    proof: Arc<Proof>,
    host: &RunHost,
) -> Result<(), Error> {
    let statement = host.statement().clone();
    let check = move || check_statement(&statement);
    let context = context::<Types>();
    let downstream: SharedSinkOp<Types> = host.outlet::<Types>(1, &memory, None);
    let AggregateFeed {
        source: input,
        pipes: input_pipes,
        joined,
    } = feed;
    let (source, pipes, sink, input_tasks) = match bound {
        BoundAggregate::Scalar(bound) => {
            let sink = bound.sink_with_cancel::<Types>(memory, check)?;
            (input, input_pipes, sink, bound.input_tasks())
        }
        BoundAggregate::Ordered(bound) => {
            // The aggregate is itself a pipe: the result pipes follow it.
            let pipe = bound.pipe::<Types>(0, memory, check)?;
            let pipes = input_pipes
                .into_iter()
                .chain(std::iter::once(pipe))
                .chain(result_pipes)
                .collect();
            let pipeline = Pipeline::new(
                "statement OrderedAgg",
                vec![PipelineChannel::new(input, pipes)],
                downstream,
            );
            host.run(&pipeline, NonZeroUsize::MIN.get(), &context)
                .await?;
            return Ok(());
        }
        BoundAggregate::Single(bound) => {
            let tasks = bound.input_tasks();
            let (input, input_pipes, sink) = match spill {
                Some(SpillBinding::Serial(spill)) => {
                    // The native serial position runs one task
                    // (`tiforth_tasks`); `serial_spill` takes no other.
                    if tasks != NonZeroUsize::MIN {
                        return Err(Error::Protocol("serial spill runs one input task"));
                    }
                    let sink = bound.sink_with_serial_spill::<Types>(memory, spill, check)?;
                    (input, input_pipes, sink)
                }
                Some(SpillBinding::Spilling(spill, generations)) => {
                    let (input, input_pipes) =
                        spilling_input(input, input_pipes, joined.is_some(), &generations);
                    let sink = bound.sink_with_spill::<Types>(memory, spill, check)?;
                    (input, input_pipes, sink)
                }
                None => {
                    let sink = bound.sink_with_cancel::<Types>(memory, check)?;
                    (input, input_pipes, sink)
                }
            };
            (input, input_pipes, sink, tasks)
        }
        BoundAggregate::GlobalGroupConcat(bound) => {
            let prepare = bound.preparation_sink::<Types>(memory.clone(), check.clone())?;
            let prepared = complete_sink(
                host,
                &context,
                input,
                input_pipes,
                prepare,
                NonZeroUsize::MIN,
                None,
            )
            .await?;
            sql_proof_trace!(
                "TiForth BP GROUP_CONCAT prepared source={}",
                prepared.name()
            );
            let sink = bound.concat_sink::<Types>(memory, check)?;
            (prepared, Vec::new(), sink, NonZeroUsize::MIN)
        }
    };
    let output = complete_sink(host, &context, source, pipes, sink, input_tasks, joined).await?;
    proof.merges.fetch_add(1, Ordering::Relaxed);
    let output = Arc::new(ResultSource(output, proof, limits));
    let pipeline = Pipeline::new(
        "statement HashAgg result",
        vec![PipelineChannel::new(output, result_pipes)],
        downstream,
    );
    host.run(&pipeline, NonZeroUsize::MIN.get(), &context)
        .await?;
    Ok(())
}

#[cfg(test)]
#[path = "tiforth_hash_agg_serial_spill_tests.rs"]
mod serial_spill_tests;
