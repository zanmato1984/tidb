//! Host-driven terminal adapter for the expression fragment at DOP 1.
//! Reader I/O runs outside BP. A single compiled task lives across host pulls;
//! its sink can retain at most one output batch.

use std::any::Any;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use broken_pipeline::traits::arrow::Batch;
use broken_pipeline::{
    Awaiter, OpOutput, Pipeline, PipelineChannel, SharedResumer, SinkOperator, SourceOperator,
    Task, TaskContext, TaskStatus, ThreadId, compile,
};
use broken_pipeline_schedule::detail::SingleThreadResumer;

use arrow_schema::ArrowError;
use broken_pipeline::traits::arrow::ArrowTypes;
use broken_pipeline::{PipeOperator, SharedPipeOp, SharedSourceOp};

fn invalid(message: &str) -> ArrowError {
    ArrowError::ComputeError(message.into())
}

type Context = TaskContext<ArrowTypes>;
type Output = Result<OpOutput<Batch>, ArrowError>;

pub(super) enum Stage {
    Selection(Arc<super::SelectionMeter>),
    Projection,
}

// Observe the real callbacks, including Selection's re-entry with None.
// This evidence belongs to the host experiment, not the computation pipes.
pub(super) fn observe(
    pipe: SharedPipeOp<ArrowTypes>,
    stage: Stage,
    ids: Arc<str>,
) -> SharedPipeOp<ArrowTypes> {
    struct Observed {
        pipe: SharedPipeOp<ArrowTypes>,
        stage: Stage,
        ids: Arc<str>,
    }
    impl PipeOperator<ArrowTypes> for Observed {
        fn name(&self) -> &str {
            self.pipe.name()
        }
        fn pipe(&self, ctx: &Context, thread: ThreadId, input: Option<Batch>) -> Output {
            let rows = input.as_ref().map_or(0, |batch| batch.num_rows());
            let output = self.pipe.pipe(ctx, thread, input)?;
            let page = match &output {
                OpOutput::PipeEven(b) | OpOutput::SourcePipeHasMore(b) => Some(b),
                _ => None,
            };
            let stage = match &self.stage {
                Stage::Selection(meter) => {
                    if let Some(batch) = page {
                        meter.handoff(batch.num_rows(), batch.num_columns());
                    }
                    "selection"
                }
                Stage::Projection => "projection",
            };
            sql_proof_trace!(
                "TiForth SQL FilterProjection stage {} pipe={} input_rows={} result={} output_rows={}",
                self.ids,
                stage,
                rows,
                output.label(),
                page.map_or(0, |batch| batch.num_rows())
            );
            Ok(output)
        }
        fn has_drain(&self) -> bool {
            self.pipe.has_drain()
        }
        fn drain(&self, ctx: &Context, thread: ThreadId) -> Output {
            let output = self.pipe.drain(ctx, thread)?;
            if let (Stage::Selection(meter), OpOutput::Finished(Some(batch))) =
                (&self.stage, &output)
            {
                meter.handoff(batch.num_rows(), batch.num_columns());
            }
            Ok(output)
        }
        fn implicit_source(&self) -> Option<SharedSourceOp<ArrowTypes>> {
            self.pipe.implicit_source()
        }
    }
    Arc::new(Observed { pipe, stage, ids })
}

struct FragmentWait {
    resumer: SharedResumer,
    reader: bool,
}

impl Awaiter for FragmentWait {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl FragmentWait {
    fn await_external<E>(&self, mut check: impl FnMut() -> Result<(), E>) -> Result<(), E> {
        let signal = Arc::new((Mutex::new(false), Condvar::new()));
        let resumed = signal.clone();
        self.resumer.as_any().downcast_ref::<SingleThreadResumer>()
            .expect("own task context")
            .add_callback(move || {
                let (ready, wake) = &*resumed;
                *ready.lock().unwrap() = true;
                wake.notify_one();
            });
        let (ready, wake) = &*signal;
        loop {
            check()?;
            let guard = ready.lock().unwrap();
            if *guard {
                return Ok(());
            }
            // The synchronous SQL caller waits after BP relinquishes the task.
            // Recheck the statement kill flag even when no I/O wake arrives.
            drop(wake.wait_timeout(guard, Duration::from_millis(10)).unwrap());
        }
    }
}

#[derive(Default)]
struct Input {
    page: Mutex<Option<OpOutput<Batch>>>,
    needs_reader: AtomicBool,
}

impl SourceOperator<ArrowTypes> for Input {
    fn name(&self) -> &str {
        "fragment reader"
    }

    fn source(&self, ctx: &Context, _: ThreadId) -> Output {
        match self.page.lock().unwrap().take() {
            Some(input) => Ok(input),
            None => {
                self.needs_reader.store(true, Ordering::Relaxed);
                Ok(OpOutput::Blocked(ctx.make_resumer()?))
            }
        }
    }
}

#[derive(Default)]
struct Sink(Mutex<Option<(Batch, usize)>>);

impl SinkOperator<ArrowTypes> for Sink {
    fn name(&self) -> &str {
        "fragment result"
    }

    fn sink(&self, _: &Context, _: ThreadId, page: Option<Batch>) -> Output {
        let page = page.ok_or(invalid("missing fragment input"))?;
        let mut slot = self.0.lock().unwrap();
        if slot.is_some() {
            return Err(invalid("unread fragment output"));
        }
        *slot = Some((page, 0));
        Ok(OpOutput::PipeSinkNeedsMore)
    }
}

impl Sink {
    fn poll(&self, limit: Option<NonZeroUsize>) -> Option<Poll> {
        let mut slot = self.0.lock().unwrap();
        let Some(limit) = limit else {
            return slot.as_ref().map(|_| Poll::OutputReady);
        };
        let (page, offset) = slot.take()?;
        if offset == 0 && page.num_rows() <= limit.get() {
            return Some(Poll::Page(page));
        }
        let rows = limit.get().min(page.num_rows() - offset);
        let slice = Arc::new(page.slice(offset, rows));
        if offset + rows < page.num_rows() {
            *slot = Some((page, offset + rows));
        }
        Some(Poll::Page(slice))
    }
}

#[derive(Debug)]
pub enum PullError<E> {
    Host(E),
    Pipeline(ArrowError),
}

struct Active {
    source: Arc<Input>,
    sink: Arc<Sink>,
    task: Task<ArrowTypes>,
    ctx: Context,
    reader_demand: Option<SharedResumer>,
}

enum Poll {
    Page(Batch),
    OutputReady,
    AwaitingReader,
    Finished,
}

enum State {
    Active(Active),
    Finished,
    Failed,
}

pub struct FragmentPull(State);

impl FragmentPull {
    /// Compile once for the fragment; this does not open or read a host cursor.
    pub fn new(pipes: Vec<SharedPipeOp<ArrowTypes>>) -> Self {
        let source = Arc::new(Input::default());
        let sink = Arc::new(Sink::default());
        let pipeline = Pipeline::new(
            "streaming expression fragment",
            vec![PipelineChannel::new(source.clone(), pipes)],
            sink.clone(),
        );
        let compiled = compile(&pipeline, 1);
        // Concrete source and sink have no preparation or completion hooks.
        // Both expression pipes stream without an implicit source.
        let [stage] = compiled.pipelinexes() else {
            unreachable!("fixed fragment must compile to exactly one stage");
        };
        let task = stage.pipe_exec().task_group().task().clone();
        let input = source.clone();
        let ctx = Context::new(
            (),
            Arc::new(|| Ok(Arc::new(SingleThreadResumer::default()))),
            Arc::new(move |resumers| match resumers.as_slice() {
                [one] => Ok(Arc::new(FragmentWait {
                    resumer: one.clone(),
                    reader: input.needs_reader.swap(false, Ordering::Relaxed),
                })),
                _ => Err(invalid("expected one blocked fragment operator")),
            }),
        );
        Self(State::Active(Active {
            source,
            sink,
            task,
            ctx,
            reader_demand: None,
        }))
    }

    /// Return no more than the requested rows. A reader fault is terminal.
    pub fn next<E>(
        &mut self,
        limit: NonZeroUsize,
        check: impl FnMut() -> Result<(), E>,
        mut read: impl FnMut() -> Result<Option<Batch>, E>,
    ) -> Result<Option<Batch>, PullError<E>> {
        match self.poll(Some(limit), check, || Some(read()))? {
            Poll::Page(page) => Ok(Some(page)),
            _ => Ok(None),
        }
    }

    /// Allow one source read while retaining ready output for the next host call.
    /// The task can park again if the new input has no survivors.
    pub fn prime_next_input<E>(
        &mut self,
        check: impl FnMut() -> Result<(), E>,
        read: impl FnOnce() -> Result<Option<Batch>, E>,
    ) -> Result<(), PullError<E>> {
        let mut read = Some(read);
        self.poll(None, check, || read.take().map(|read| read())).map(|_| ())
    }

    fn poll<E>(
        &mut self,
        limit: Option<NonZeroUsize>,
        check: impl FnMut() -> Result<(), E>,
        read: impl FnMut() -> Option<Result<Option<Batch>, E>>,
    ) -> Result<Poll, PullError<E>> {
        let result = match &mut self.0 {
            State::Active(run) => run.poll(limit, check, read),
            State::Finished => return Ok(Poll::Finished),
            State::Failed => {
                return Err(PullError::Pipeline(invalid("fragment pull already failed")));
            }
        };
        match result {
            Ok(Poll::Finished) => self.0 = State::Finished,
            Err(_) => self.0 = State::Failed,
            _ => {}
        }
        result
    }
}

impl Active {
    fn poll<E>(
        &mut self,
        limit: Option<NonZeroUsize>,
        mut check: impl FnMut() -> Result<(), E>,
        mut read: impl FnMut() -> Option<Result<Option<Batch>, E>>,
    ) -> Result<Poll, PullError<E>> {
        loop {
            check().map_err(PullError::Host)?;
            if let Some(ready) = self.sink.poll(limit) {
                return Ok(ready);
            }
            if let Some(demand) = &self.reader_demand {
                let Some(input) = read() else {
                    return Ok(Poll::AwaitingReader);
                };
                let input = match input.map_err(PullError::Host)? {
                    Some(batch) => OpOutput::SourcePipeHasMore(batch),
                    None => OpOutput::Finished(None),
                };
                *self.source.page.lock().unwrap() = Some(input);
                demand.resume();
                self.reader_demand = None;
            }
            match self.task.run(&self.ctx, 0).map_err(PullError::Pipeline)? {
                TaskStatus::Blocked(wait) => {
                    let wait = wait.as_any().downcast_ref::<FragmentWait>().expect("own task context");
                    if wait.reader {
                        self.reader_demand = Some(wait.resumer.clone());
                    } else {
                        wait.await_external(&mut check).map_err(PullError::Host)?;
                    }
                }
                TaskStatus::Continue => {}
                TaskStatus::Finished => return Ok(Poll::Finished),
                TaskStatus::Cancelled | TaskStatus::Yield => {
                    return Err(PullError::Pipeline(invalid(
                        "unexpected fragment task status",
                    )));
                }
            }
        }
    }
}
