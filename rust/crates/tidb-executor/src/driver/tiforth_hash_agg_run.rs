//! Run the statement's aggregate pipelines on the adapter's runner.

use super::input::Input;
use crate::ExecError;
use arrow_schema::{ArrowError, SchemaRef};
use broken_pipeline::traits::arrow::Batch;
use broken_pipeline::{
    CompileError, OpOutput, PipeOperator, Pipeline, PipelineChannel, PipelineTypes, SharedSinkOp,
    SharedSourceOp, SourceOperator, TaskContext, ThreadId,
};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use tidb_executor_aggregate::agg_spill::AggSpillDiskAction;
use tidb_memory::{ActionOnExceed, ArcAction, Tracker};
use tiforth_functions::{
    aggregate::{AggregateCall, CountArgument, CountMode},
    cast::CivilTimeZone,
};
use tiforth_memory::HostMemory;
use tiforth_operator::{
    aggregate::AggregateError,
    hash_agg::{
        GlobalGroupConcat, HashAgg, HashAggColumn, HashAggOutput, HashAggPlan, HashAggSerialSpill,
    },
    ordered_agg::OrderedAgg,
    ordering::OrderingError,
    projection::{Projection, ProjectionError},
    scalar_agg::ScalarAgg,
};
use tiforth_types::{LogicalField, LogicalSchema, SqlKind, SqlType};

use super::super::tiforth_sql_projection::tiforth_sql_push::host_run::{
    context, HostError, RunHost,
};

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
    pub(super) fn native_error(&self) -> Option<ExecError> {
        match self {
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

fn check_statement(statement: &crate::StatementMemory) -> Result<(), ArrowError> {
    statement
        .check()
        .map_err(|stop| ArrowError::ComputeError(stop.to_mysql_error().to_string()))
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
        .map_err(AggregateError::from)?,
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
        LogicalSchema::new(&field, [0; 32]).map_err(AggregateError::from)?,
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

async fn complete_sink(
    host: &RunHost,
    context: &Arc<TaskContext<Types>>,
    source: SharedSourceOp<Types>,
    sink: SharedSinkOp<Types>,
    input_tasks: NonZeroUsize,
) -> Result<SharedSourceOp<Types>, Error> {
    let feed = Pipeline::new(
        "statement HashAgg input",
        vec![PipelineChannel::new(source, vec![])],
        sink,
    );
    host.run(&feed, input_tasks.get(), context)
        .await?
        .ok_or(Error::Protocol("bound aggregate has no output"))
}

/// The aggregate's producer: its pipelines, in order, from the native
/// input to the SQL outlet.
pub(super) async fn produce(
    bound: BoundAggregate,
    input: SharedSourceOp<Types>,
    memory: HostMemory,
    spill: Option<HashAggSerialSpill>,
    projection: Option<Arc<CountProjection>>,
    proof: Arc<Proof>,
    host: &RunHost,
) -> Result<(), Error> {
    let statement = host.statement().clone();
    let check = move || check_statement(&statement);
    let context = context::<Types>();
    let downstream: SharedSinkOp<Types> = host.outlet::<Types>(1, None);
    let (source, sink, input_tasks) = match bound {
        BoundAggregate::Scalar(bound) => {
            let sink = bound.sink_with_cancel::<Types>(memory, check)?;
            (input, sink, bound.input_tasks())
        }
        BoundAggregate::Ordered(bound) => {
            let pipe = bound.pipe::<Types>(0, memory, check)?;
            let pipeline = Pipeline::new(
                "statement OrderedAgg",
                vec![PipelineChannel::new(input, vec![pipe])],
                downstream,
            );
            host.run(&pipeline, NonZeroUsize::MIN.get(), &context)
                .await?;
            return Ok(());
        }
        BoundAggregate::Single(bound) => {
            let sink = match spill {
                Some(spill) => bound.sink_with_serial_spill::<Types>(memory, spill, check)?,
                None => bound.sink_with_cancel::<Types>(memory, check)?,
            };
            (input, sink, bound.input_tasks())
        }
        BoundAggregate::GlobalGroupConcat(bound) => {
            let prepare = bound.preparation_sink::<Types>(memory.clone(), check.clone())?;
            let prepared = complete_sink(host, &context, input, prepare, NonZeroUsize::MIN).await?;
            sql_proof_trace!(
                "TiForth BP GROUP_CONCAT prepared source={}",
                prepared.name()
            );
            let sink = bound.concat_sink::<Types>(memory, check)?;
            (prepared, sink, NonZeroUsize::MIN)
        }
    };
    let output = complete_sink(host, &context, source, sink, input_tasks).await?;
    proof.merges.fetch_add(1, Ordering::Relaxed);
    let output = Arc::new(ResultSource(output, proof));
    let pipes = projection.into_iter().map(|pipe| pipe as _).collect();
    let pipeline = Pipeline::new(
        "statement HashAgg result",
        vec![PipelineChannel::new(output, pipes)],
        downstream,
    );
    host.run(&pipeline, NonZeroUsize::MIN.get(), &context)
        .await?;
    Ok(())
}

#[cfg(test)]
#[path = "tiforth_hash_agg_serial_spill_tests.rs"]
mod serial_spill_tests;
