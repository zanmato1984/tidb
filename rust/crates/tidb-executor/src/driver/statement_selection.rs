//! BP facade for a host route that asks for one survivor at a time.
use super::*;
use broken_pipeline::{OpOutput, PipeOperator, TaskContext, ThreadId, traits::arrow::Batch};

pub(super) struct StatementSelection(selection_pipe::SelectionPipe);

impl StatementSelection {
    pub(super) fn new(predicate: selection_pipe::SelectionPipe) -> Self {
        Self(predicate.with_row_demand())
    }
}

impl PipeOperator<ArrowTypes> for StatementSelection {
    fn name(&self) -> &str {
        "statement selection"
    }

    fn pipe(
        &self,
        ctx: &TaskContext<ArrowTypes>,
        task: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.0.pipe(ctx, task, input)
    }
}
