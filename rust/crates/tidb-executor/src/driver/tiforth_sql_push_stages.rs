//! The push route's stage counts and LIMIT as BP pipes on the adapter's
//! runner. The counts feed the route's done line and its RU meters.

use super::*;
use broken_pipeline::traits::arrow::Batch;
use broken_pipeline::{
    PipeOperator, SharedResumer, SharedSourceOp, SinkOperator, SourceOperator, TaskContext,
    TaskId,
};

type Output = Result<OpOutput<Batch>, ArrowError>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct StageCounts {
    pub(super) filter_batches: usize,
    pub(super) input_rows: usize,
    pub(super) kept_rows: usize,
    pub(super) projection_batches: usize,
    pub(super) projected_rows: usize,
}

#[derive(Default)]
struct PendingInputs {
    batches: usize,
    rows: usize,
}

#[derive(Default)]
struct Counts {
    stages: StageCounts,
    limit_rows: Option<usize>,
    limit_bound: Option<usize>,
    pending: Vec<PendingInputs>,
    // The pages the Selection and the LIMIT handed up (#17).
    kept_pages: usize,
    limit_pages: usize,
}

impl Counts {
    fn limit_reached(&self) -> bool {
        self.limit_bound.is_some() && self.limit_rows == self.limit_bound
    }

    // A rejected input alone is not a successful child handoff to the parent.
    // Commit it on this task's next Selection output or its end of input.
    fn commit_inputs(&mut self, task: TaskId) {
        if let Some(pending) = self.pending.get_mut(task) {
            let pending = std::mem::take(pending);
            self.stages.filter_batches += pending.batches;
            self.stages.input_rows += pending.rows;
        }
    }
}

/// Observations can outlive the run without retaining its operators or pages.
#[derive(Clone, Default)]
pub(super) struct PushProgress(Arc<Mutex<Counts>>);

impl PushProgress {
    fn counts(&self) -> MutexGuard<'_, Counts> {
        lock(&self.0)
    }

    pub(super) fn snapshot(&self) -> (StageCounts, Option<usize>) {
        let counts = self.counts();
        (counts.stages, counts.limit_rows)
    }

    /// The pages the Selection and the LIMIT handed up.
    pub(super) fn pages(&self) -> (usize, usize) {
        let counts = self.counts();
        (counts.kept_pages, counts.limit_pages)
    }
}

#[derive(Clone, Copy)]
enum Stage {
    Selection,
    Projection,
}

impl Stage {
    #[cfg(test)]
    fn name(self) -> &'static str {
        match self {
            Self::Selection => "selection",
            Self::Projection => "projection",
        }
    }
}

struct MeasuredPipe {
    inner: SharedPipeOp<ArrowTypes>,
    stage: Stage,
    progress: PushProgress,
}

impl MeasuredPipe {
    // BP can discard a completed callback's output if a peer has just failed.
    // Measure the work here, even when BP never reaches the next operator.
    fn record(&self, task: TaskId, input_rows: Option<usize>, output: &OpOutput<Batch>) {
        let output_rows = match output {
            OpOutput::PipeEven(page)
            | OpOutput::SourcePipeHasMore(page)
            | OpOutput::Finished(Some(page)) => Some(page.num_rows()),
            _ => None,
        };
        let mut counts = self.progress.counts();
        match self.stage {
            Stage::Selection => {
                if let Some(rows) = input_rows {
                    counts.pending[task].batches += 1;
                    counts.pending[task].rows += rows;
                }
                if output_rows.is_some() || matches!(output, OpOutput::Finished(None)) {
                    counts.commit_inputs(task);
                }
                counts.kept_pages += usize::from(output_rows.is_some());
                counts.stages.kept_rows += output_rows.unwrap_or_default();
            }
            Stage::Projection => {
                if let Some(rows) = output_rows {
                    counts.stages.projection_batches += 1;
                    counts.stages.projected_rows += rows;
                }
            }
        }
    }
}

impl PipeOperator<ArrowTypes> for MeasuredPipe {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn pipe(&self, ctx: &TaskContext<ArrowTypes>, task: TaskId, input: Option<Batch>) -> Output {
        // Once the LIMIT has emitted its rows, the task ends without the
        // rest of the Selection's current input: the push driver stopped
        // after the page that filled the LIMIT was accepted.
        if input.is_none()
            && matches!(self.stage, Stage::Selection)
            && self.progress.counts().limit_reached()
        {
            return Ok(OpOutput::PipeSinkNeedsMore);
        }
        let input_rows = input.as_ref().map(|batch| batch.num_rows());
        #[cfg(test)]
        let _scope = tiforth_functions::scalar::host_parity_binding::pipe(
            self.stage.name(),
            task,
            self.inner.as_ref(),
        );
        let output = self.inner.pipe(ctx, task, input)?;
        self.record(task, input_rows, &output);
        Ok(output)
    }

    fn has_drain(&self) -> bool {
        self.inner.has_drain()
    }

    fn drain(&self, ctx: &TaskContext<ArrowTypes>, task: TaskId) -> Output {
        let output = self.inner.drain(ctx, task)?;
        self.record(task, None, &output);
        Ok(output)
    }

    fn implicit_source(&self) -> Option<SharedSourceOp<ArrowTypes>> {
        self.inner.implicit_source()
    }
}

/// The only admitted LIMIT has zero offset and a positive row count.
struct Limit {
    bound: NonZeroUsize,
    progress: PushProgress,
}

impl PipeOperator<ArrowTypes> for Limit {
    fn name(&self) -> &str {
        "limit"
    }

    fn pipe(&self, _: &TaskContext<ArrowTypes>, _: TaskId, input: Option<Batch>) -> Output {
        let page = input.ok_or_else(|| ArrowError::ComputeError("limit needs an input page".into()))?;
        let mut counts = self.progress.counts();
        let emitted = counts.limit_rows.as_mut().expect("configured limit");
        let rows = page.num_rows().min(self.bound.get() - *emitted);
        let page = if rows == page.num_rows() {
            page
        } else {
            Arc::new(page.slice(0, rows))
        };
        *emitted += rows;
        counts.limit_pages += 1;
        Ok(OpOutput::PipeEven(page))
    }
}

/// The Selection, LIMIT and Projection pipes of `tasks` BP tasks, counted
/// into `progress`. A LIMIT run's Selection and LIMIT have one task; its
/// Projection has one, or `tasks` in a stage of its own (`LimitQueue`).
pub(super) fn pipes(
    selection: SharedPipeOp<ArrowTypes>,
    projection: SharedPipeOp<ArrowTypes>,
    limit: Option<NonZeroUsize>,
    progress: &PushProgress,
    tasks: usize,
) -> Vec<SharedPipeOp<ArrowTypes>> {
    {
        let mut counts = progress.counts();
        counts.pending.resize_with(tasks, PendingInputs::default);
        if let Some(bound) = limit {
            counts.limit_rows = Some(0);
            counts.limit_bound = Some(bound.get());
        }
    }
    #[cfg(test)]
    {
        tiforth_functions::scalar::host_parity_binding::register("selection", selection.as_ref());
        tiforth_functions::scalar::host_parity_binding::register("projection", projection.as_ref());
    }
    let mut pipes: Vec<SharedPipeOp<ArrowTypes>> = vec![Arc::new(MeasuredPipe {
        inner: selection,
        stage: Stage::Selection,
        progress: progress.clone(),
    })];
    if let Some(bound) = limit {
        pipes.push(Arc::new(Limit {
            bound,
            progress: progress.clone(),
        }));
    }
    pipes.push(Arc::new(MeasuredPipe {
        inner: projection,
        stage: Stage::Projection,
        progress: progress.clone(),
    }));
    pipes
}

/// The push route's source over the run's native input. A task's end of
/// input commits the inputs its Selection rejected last; once the LIMIT has
/// emitted its rows, a task ends without reading again.
pub(super) struct PushInput {
    pub(super) input: SharedSourceOp<ArrowTypes>,
    pub(super) progress: PushProgress,
    pub(super) limit: Option<NonZeroUsize>,
}

impl SourceOperator<ArrowTypes> for PushInput {
    fn name(&self) -> &str {
        self.input.name()
    }

    fn source(&self, ctx: &TaskContext<ArrowTypes>, task: TaskId) -> Output {
        if self.limit.is_some() && self.progress.counts().limit_reached() {
            return Ok(OpOutput::Finished(None));
        }
        let output = self.input.source(ctx, task)?;
        if matches!(output, OpOutput::Finished(None)) {
            self.progress.counts().commit_inputs(task);
        }
        Ok(output)
    }
}

#[derive(Default)]
struct QueueState {
    // The one queued page.
    page: Option<Batch>,
    // The LIMIT task's next page, waiting for room.
    pending: Option<Batch>,
    // The LIMIT task waiting for room.
    producer: Option<SharedResumer>,
    // Projection tasks waiting for a page.
    consumers: Vec<SharedResumer>,
    // The LIMIT stage ended: `Some(true)` at its end, `Some(false)` after
    // its failure.
    ended: Option<bool>,
    // The number of the next page a projection task takes.
    next_seq: u64,
}

/// The push route's LIMIT with several projection tasks (#refine:#49 B2
/// PR3): one task reads, filters and limits, as the serial LIMIT does, so
/// it reads no more than that; it hands its pages through this one-page
/// queue to the projection stage's tasks. Each page a projection task takes
/// is numbered there, in the LIMIT's output order, for the outlet's ordered
/// release.
pub(super) struct LimitQueue {
    state: Mutex<QueueState>,
    outlet: Arc<Outlet>,
}

impl LimitQueue {
    pub(super) fn new(outlet: Arc<Outlet>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::default(),
            outlet,
        })
    }

    /// The LIMIT stage ended (`ok`: at its end; otherwise it failed or was
    /// stopped). The waiting projection tasks go on: to their end, or to
    /// fail.
    pub(super) fn end(&self, ok: bool) {
        let mut state = lock(&self.state);
        state.ended.get_or_insert(ok);
        let consumers = std::mem::take(&mut state.consumers);
        let producer = state.producer.take();
        drop(state);
        for consumer in consumers {
            consumer.resume();
        }
        if let Some(producer) = producer {
            producer.resume();
        }
    }

    pub(super) fn sink(self: &Arc<Self>) -> Arc<QueueSink> {
        Arc::new(QueueSink(self.clone()))
    }

    pub(super) fn source(self: &Arc<Self>) -> Arc<QueueSource> {
        Arc::new(QueueSource(self.clone()))
    }
}

/// The LIMIT stage's sink: the queue.
pub(super) struct QueueSink(Arc<LimitQueue>);

impl SinkOperator<ArrowTypes> for QueueSink {
    fn name(&self) -> &str {
        "TiDB LIMIT queue"
    }

    fn sink(&self, ctx: &TaskContext<ArrowTypes>, _: TaskId, input: Option<Batch>) -> Output {
        let mut state = lock(&self.0.state);
        if let Some(page) = input {
            if state.pending.is_some() {
                return Err(ArrowError::ComputeError(
                    "TiDB LIMIT queue resumed with a second page".into(),
                ));
            }
            state.pending = Some(page);
        }
        if state.ended == Some(false) {
            state.pending = None;
            return Err(ArrowError::ComputeError("TiDB LIMIT queue closed".into()));
        }
        let Some(page) = state.pending.take() else {
            return Ok(OpOutput::PipeSinkNeedsMore);
        };
        if state.page.is_none() {
            state.page = Some(page);
            let consumers = std::mem::take(&mut state.consumers);
            drop(state);
            for consumer in consumers {
                consumer.resume();
            }
            return Ok(OpOutput::PipeSinkNeedsMore);
        }
        state.pending = Some(page);
        let resumer = ctx.make_resumer()?;
        state.producer = Some(resumer.clone());
        Ok(OpOutput::Blocked(resumer))
    }
}

/// The projection stage's source: each page it takes from the queue is
/// numbered for the outlet's ordered release.
pub(super) struct QueueSource(Arc<LimitQueue>);

impl SourceOperator<ArrowTypes> for QueueSource {
    fn name(&self) -> &str {
        "TiDB LIMIT queue"
    }

    fn source(&self, ctx: &TaskContext<ArrowTypes>, task: TaskId) -> Output {
        let queue = &self.0;
        // The task asks for its next input only once its sink accepted
        // every output of its current one, if any.
        queue.outlet.order_next(task);
        let mut state = lock(&queue.state);
        if let Some(page) = state.page.take() {
            let seq = state.next_seq;
            state.next_seq += 1;
            queue.outlet.order_take(task, seq);
            let producer = state.producer.take();
            drop(state);
            if let Some(producer) = producer {
                producer.resume();
            }
            return Ok(OpOutput::SourcePipeHasMore(page));
        }
        match state.ended {
            Some(true) => {
                // The queue's end: the outlet's unsequenced tail opens once
                // every number issued is done (`OrderState`).
                let issued = state.next_seq;
                drop(state);
                queue.outlet.order_end(issued);
                return Ok(OpOutput::Finished(None));
            }
            Some(false) => {
                return Err(ArrowError::ComputeError("TiDB LIMIT stage failed".into()));
            }
            None => {}
        }
        let resumer = ctx.make_resumer()?;
        state.consumers.push(resumer.clone());
        Ok(OpOutput::Blocked(resumer))
    }
}

/// Tests: fails an input of the wrapped pipe that `fail` returns an error
/// for, before the pipe sees it.
#[cfg(test)]
pub(super) struct FailPipe {
    pub(super) inner: SharedPipeOp<ArrowTypes>,
    pub(super) fail: Arc<dyn Fn(&Batch) -> Result<(), ArrowError> + Send + Sync>,
}

#[cfg(test)]
impl PipeOperator<ArrowTypes> for FailPipe {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn pipe(&self, ctx: &TaskContext<ArrowTypes>, task: TaskId, input: Option<Batch>) -> Output {
        if let Some(page) = &input {
            (self.fail)(page)?;
        }
        self.inner.pipe(ctx, task, input)
    }

    fn has_drain(&self) -> bool {
        self.inner.has_drain()
    }

    fn drain(&self, ctx: &TaskContext<ArrowTypes>, task: TaskId) -> Output {
        self.inner.drain(ctx, task)
    }
}

/// Tests: runs `hook` on each input of the wrapped pipe before it.
#[cfg(test)]
pub(super) struct HookPipe {
    pub(super) inner: SharedPipeOp<ArrowTypes>,
    pub(super) hook: Arc<dyn Fn(&Batch) + Send + Sync>,
}

#[cfg(test)]
impl PipeOperator<ArrowTypes> for HookPipe {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn pipe(&self, ctx: &TaskContext<ArrowTypes>, task: TaskId, input: Option<Batch>) -> Output {
        if let Some(page) = &input {
            (self.hook)(page);
        }
        self.inner.pipe(ctx, task, input)
    }

    fn has_drain(&self) -> bool {
        self.inner.has_drain()
    }

    fn drain(&self, ctx: &TaskContext<ArrowTypes>, task: TaskId) -> Output {
        self.inner.drain(ctx, task)
    }
}
