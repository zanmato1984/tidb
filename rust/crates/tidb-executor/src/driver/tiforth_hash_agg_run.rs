//! Run ordinary compiled HashAgg at the native Session's bounded pull boundary.

use super::input::Input;
use crate::ExecError;
use arrow_schema::{ArrowError, SchemaRef};
use broken_pipeline::traits::arrow::Batch;
use broken_pipeline::{
    compile, OpOutput, PipeOperator, Pipeline, PipelineChannel, PipelineTypes, SharedAwaiter,
    SharedResumer, SharedSinkOp, SharedSourceOp, SourceOperator, TaskContext, TaskGroup, ThreadId,
};
use broken_pipeline_schedule::detail::{SingleThreadAwaiter, SingleThreadResumer};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use tidb_executor_aggregate::agg_spill::AggSpillDiskAction;
use tidb_memory::{ActionOnExceed, ArcAction, Tracker};
use tiforth_functions::CivilTimeZone;
use tiforth_memory::HostMemory;
use tiforth_operator::catalog::{
    AggregateCall, CountArgument, CountMode, GlobalGroupConcat, HashAgg, HashAggColumn, HashAggError,
    HashAggOutput, HashAggPlan, SortError,
};
use tiforth_operator::hash_agg::HashAggSerialSpill;
use tiforth_operator::ordered_agg::OrderedAgg;
use tiforth_operator::scalar_agg::ScalarAgg;
use tiforth_operator::projection::{Projection, ProjectionError};
use tiforth_pipeline::cpu::{CpuGroupRun, CpuRunError, GroupNotify, GroupWait};
use tiforth_pipeline::pull::{BatchPull, PullError};
use tiforth_pipeline::{SinkProducer, SourceStageError};
use tiforth_types::{LogicalField, LogicalSchema, SqlKind, SqlType};

use super::spill_io;
#[cfg(test)]
pub(crate) use spill_io::pause_next_spill_seal;

pub(super) struct Spill {
    service: Arc<spill_io::NativeSpill>,
    action: Arc<AggSpillDiskAction>,
    requested: Arc<AtomicBool>,
    pub(super) tracker: Arc<Tracker>,
}

impl Spill {
    pub(super) fn new(statement: &crate::StatementMemory, id: i64) -> Option<Self> {
        let service = Arc::new(spill_io::NativeSpill::new(statement, id)?);
        let tracker = statement.operator_tracker(id);
        // The native serial action owns the soft-limit request and its
        // spill-round cap. The existing Session hard-limit action still
        // owns refusal during native admission.
        let (action, requested) = AggSpillDiskAction::new(&tracker);
        statement
            .session_tracker()
            .fallback_old_and_set_new_action_for_soft_limit(action.clone() as ArcAction);
        Some(Self {
            service,
            action,
            requested,
            tracker,
        })
    }

    pub(super) fn binding(&self) -> HashAggSerialSpill {
        let requested = self.requested.clone();
        let reset = self.requested.clone();
        HashAggSerialSpill {
            service: self.service.clone(),
            input_id: 0,
            // The native "in spill mode" flag stays set through the pass.
            // Clear it only after the old state's last output and before
            // BP opens the reader of its deferred rows.
            requested: Arc::new(move || requested.load(Ordering::SeqCst)),
            begin_pass: Arc::new(move || reset.store(false, Ordering::SeqCst)),
        }
    }

    pub(super) fn close(&self) -> (u32, usize, usize, i64, i64) {
        self.service.drain();
        let (writes, reads, peak, live) = self.service.stats();
        (self.action.spill_times(), writes, reads, peak, live)
    }
}

impl Drop for Spill {
    fn drop(&mut self) {
        self.action.set_finished();
        // Remaining host blocks can retain the original tracker through their
        // release owner even if native statement retirement already started.
    }
}

#[derive(Debug)]
pub(super) enum Error {
    Operator(HashAggError),
    Arrow(ArrowError),
    Protocol(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Operator(error) => error.fmt(f),
            Self::Arrow(error) => error.fmt(f),
            Self::Protocol(error) => f.write_str(error),
        }
    }
}

impl Error {
    pub(super) fn native_error(&self) -> Option<ExecError> {
        match self {
            Self::Operator(HashAggError::SumIntOverflow(error)) => Some(ExecError::from(
                tidb_datatype::types_errors::ERR_OVERFLOW.generate(error.to_string()),
            )),
            Self::Operator(HashAggError::Arrow(ArrowError::ExternalError(error))) => error
                .downcast_ref::<tidb_chunk::chunk_in_disk::DiskError>()
                .map(|error| ExecError::SpillFailed(error.to_string())),
            Self::Operator(HashAggError::Arrow(ArrowError::IoError(_, error))) => {
                Some(ExecError::SpillFailed(error.to_string()))
            }
            _ => None,
        }
    }
}

impl From<HashAggError> for Error {
    fn from(error: HashAggError) -> Self {
        Self::Operator(error)
    }
}

impl From<SortError> for Error {
    fn from(error: SortError) -> Self {
        Self::Arrow(error.into())
    }
}

impl From<ProjectionError> for Error {
    fn from(error: ProjectionError) -> Self {
        Self::Arrow(error.into())
    }
}

impl From<tiforth_memory::MemoryError> for Error {
    fn from(error: tiforth_memory::MemoryError) -> Self {
        Self::Operator(error.into())
    }
}

impl From<SourceStageError> for Error {
    fn from(_: SourceStageError) -> Self {
        Self::Protocol("unexpected aggregate source preparation")
    }
}

impl From<PullError> for Error {
    fn from(error: PullError) -> Self {
        match error {
            PullError::Closed => Self::Protocol("aggregate pull has closed"),
            PullError::PageStillParked => Self::Protocol("previous aggregate page is parked"),
        }
    }
}

pub(super) struct Types;
impl PipelineTypes for Types {
    type Batch = Batch;
    type Error = Error;
    type Context = ();
}

pub(super) struct CountProjection {
    plan: Projection<Types>,
    pages: AtomicUsize,
}

impl CountProjection {
    pub(super) fn new(slots: Box<[usize]>) -> Self {
        Self {
            plan: Projection::select(slots),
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

struct ResultSource(SharedSourceOp<Types>, Arc<Proof>);

impl SourceOperator<Types> for ResultSource {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn source(&self, ctx: &TaskContext<Types>, thread: ThreadId) -> Result<OpOutput<Batch>, Error> {
        self.1.output_calls.fetch_add(1, Ordering::Relaxed);
        self.0.source(ctx, thread)
    }
}

struct Wait;
fn awaiter(wait: &SharedAwaiter) -> Result<&SingleThreadAwaiter, Error> {
    wait.as_any()
        .downcast_ref()
        .ok_or(Error::Protocol("unexpected aggregate awaiter"))
}

impl GroupWait<Error> for Wait {
    fn watch(&self, wait: &SharedAwaiter, notify: GroupNotify) -> Result<(), Error> {
        for resumer in awaiter(wait)?.resumers() {
            let signal = resumer
                .as_any()
                .downcast_ref::<SingleThreadResumer>()
                .ok_or(Error::Protocol("unexpected aggregate resumer"))?;
            let notify = notify.clone();
            signal.add_callback(move || notify.notify());
        }
        Ok(())
    }

    fn is_ready(&self, wait: &SharedAwaiter) -> Result<bool, Error> {
        // This host constructs one-ready awaiters. CallbackResumer publishes
        // the signal before running its callbacks. A late watch can wake the
        // pull before SingleThreadAwaiter has counted its readiness callback.
        Ok(awaiter(wait)?
            .resumers()
            .iter()
            .any(|signal| signal.is_resumed()))
    }
}

fn check_statement(statement: &crate::StatementMemory) -> Result<(), ArrowError> {
    statement
        .check()
        .map_err(|stop| ArrowError::ComputeError(stop.to_mysql_error().to_string()))
}

async fn run(group: TaskGroup<Types>, statement: crate::StatementMemory) -> Result<(), Error> {
    let ctx = TaskContext::new(
        (),
        Arc::new(|| Ok(Arc::new(SingleThreadResumer::default()) as SharedResumer)),
        Arc::new(|signals| {
            SingleThreadAwaiter::new(1, signals)
                .map(|wait| wait as SharedAwaiter)
                .map_err(|_| Error::Protocol("failed to make aggregate awaiter"))
        }),
    );
    CpuGroupRun::<1>::default()
        .run(&group, &ctx, &Wait, || {
            check_statement(&statement).map_err(Error::Arrow)
        })
        .await
        .map_err(|error| match error {
            CpuRunError::Callback(cause) => cause,
            _ => Error::Protocol("native aggregate CPU group failed"),
        })
}

pub(super) fn bind(
    input: &Input,
    argument: CountArgument,
    native_key: usize,
) -> Result<HashAgg, Error> {
    let argument = match argument {
        CountArgument::Column(slot) if slot == native_key => CountArgument::Column(0),
        // Native admission proves non-group input columns non-NULL.
        CountArgument::Column(_) => CountArgument::Rows,
        CountArgument::Rows | CountArgument::Null => argument,
    };
    let schema = input.schema();
    let field = [LogicalField {
        id: 0,
        name: "key",
        nullable: schema.field(0).is_nullable(),
        sql_type: SqlType::new(SqlKind::Signed {
            original_bits: 64,
            display_width: None,
        })
        .map_err(HashAggError::from)?,
    }];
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
    Ok(HashAgg::bind(
        schema,
        LogicalSchema::new(&field, [0; 32]).map_err(HashAggError::from)?,
        plan,
        CivilTimeZone::UTC,
        NonZeroUsize::MIN,
        NonZeroUsize::new(32).unwrap(),
    )?)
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

    pub(super) fn output_types(&self) -> Option<&[tiforth_functions::ResultType]> {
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

async fn complete_sink(
    source: SharedSourceOp<Types>,
    sink: SharedSinkOp<Types>,
    input_tasks: NonZeroUsize,
    native_source: bool,
    statement: &crate::StatementMemory,
) -> Result<SharedSourceOp<Types>, Error> {
    let feed = Pipeline::new(
        "statement HashAgg input",
        vec![PipelineChannel::new(source, vec![])],
        sink,
    );
    let producer = SinkProducer::compile(&feed, input_tasks.get())
        .map_err(|_| Error::Protocol("unsupported aggregate backend"))?;
    drop(feed);
    let runner = |group| run(group, statement.clone());
    let fed = producer
        .feed(
            |groups| {
                if !native_source || groups.is_empty() {
                    Ok(())
                } else {
                    Err(Error::Protocol("unexpected native source frontend"))
                }
            },
            runner,
        )
        .await?;
    fed.complete(runner)
        .await?
        .into_source()
        .ok_or(Error::Protocol("bound aggregate has no output"))
}

pub(super) fn pull(
    bound: BoundAggregate,
    input: Arc<Input>,
    memory: HostMemory,
    statement: crate::StatementMemory,
    spill: Option<HashAggSerialSpill>,
    projection: Option<Arc<CountProjection>>,
    proof: Arc<Proof>,
) -> BatchPull<Error> {
    BatchPull::new::<Types, _>(|downstream: SharedSinkOp<Types>| async move {
        let cancel = statement.clone();
        let check = move || check_statement(&cancel);
        let (source, sink, input_tasks, native_source) = match bound {
            BoundAggregate::Scalar(bound) => {
                let sink = bound.sink_with_cancel::<Types>(memory, check)?;
                (input as SharedSourceOp<Types>, sink, bound.input_tasks(), true)
            }
            BoundAggregate::Ordered(bound) => {
                let pipe = bound.pipe::<Types>(0, memory, check)?;
                let pipeline = Pipeline::new(
                    "statement OrderedAgg",
                    vec![PipelineChannel::new(input, vec![pipe])],
                    downstream,
                );
                let compiled = compile(&pipeline, NonZeroUsize::MIN.get());
                let [stage] = compiled.pipelinexes() else {
                    return Err(Error::Protocol("unexpected statement OrderedAgg stage"));
                };
                return run(stage.pipe_exec().task_group(), statement).await;
            }
            BoundAggregate::Single(bound) => {
                let sink = match spill {
                    Some(spill) => bound.sink_with_serial_spill::<Types>(memory, spill, check)?,
                    None => bound.sink_with_cancel::<Types>(memory, check)?,
                };
                (input as SharedSourceOp<Types>, sink, bound.input_tasks(), true)
            }
            BoundAggregate::GlobalGroupConcat(bound) => {
                let prepare = bound.preparation_sink::<Types>(memory.clone(), check.clone())?;
                let prepared = complete_sink(input, prepare, NonZeroUsize::MIN, true, &statement).await?;
                sql_proof_trace!("TiForth BP GROUP_CONCAT prepared source={}", prepared.name());
                let sink = bound.concat_sink::<Types>(memory, check)?;
                (prepared, sink, NonZeroUsize::MIN, false)
            }
        };
        let output = complete_sink(source, sink, input_tasks, native_source, &statement).await?;
        proof.merges.fetch_add(1, Ordering::Relaxed);
        let output = Arc::new(ResultSource(output, proof));
        let pipes = projection.into_iter().map(|pipe| pipe as _).collect();
        let pipeline = Pipeline::new(
            "statement HashAgg result",
            vec![PipelineChannel::new(output, pipes)],
            downstream,
        );
        let compiled = compile(&pipeline, NonZeroUsize::MIN.get());
        let [stage] = compiled.pipelinexes() else {
            return Err(Error::Protocol("unexpected statement HashAgg output stage"));
        };
        run(stage.pipe_exec().task_group(), statement).await
    })
}

#[cfg(test)]
#[path = "tiforth_hash_agg_wait_tests.rs"]
mod wait_tests;

#[cfg(test)]
#[path = "tiforth_hash_agg_serial_spill_tests.rs"]
mod serial_spill_tests;
