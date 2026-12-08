//! The push route's stage counts and LIMIT as BP pipes on the adapter's
//! runner. The counts feed the route's done line and its RU meters.

use super::*;
use broken_pipeline::traits::arrow::Batch;
use broken_pipeline::{PipeOperator, SharedSourceOp, SourceOperator, TaskContext, TaskId};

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
        let _scope =
            tiforth_expression::host_parity_binding::pipe(self.stage.name(), task, self.inner.as_ref());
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
        Ok(OpOutput::PipeEven(page))
    }
}

/// The Selection, LIMIT and Projection pipes of `tasks` BP tasks, counted
/// into `progress`. A LIMIT run has one task.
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
        tiforth_expression::host_parity_binding::register("selection", selection.as_ref());
        tiforth_expression::host_parity_binding::register("projection", projection.as_ref());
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
