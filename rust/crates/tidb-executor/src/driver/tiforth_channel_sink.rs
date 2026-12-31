//! The sink of a pipeline with several channels, such as a UnionAll's
//! branches. While a page of one channel waits in the sink, the runtime goes
//! on with the task's other channels, and they can bring pages of their own.
//! (A MergeJoin lets one of its two channels move at a time.) A sink here
//! keeps one page per task, so those pages wait in front of it and enter in
//! the order they came.

use super::*;
use broken_pipeline::{SharedResumer, SharedSinkOp};

pub(super) struct ChannelSink {
    sink: SharedSinkOp<TiForthTypes>,
    // One per task.
    lanes: Vec<Mutex<Lane>>,
}

#[derive(Default)]
struct Lane {
    /// The sink still has the page of a channel.
    busy: bool,
    /// The pages of other channels, each with what resumes its channel.
    waiting: VecDeque<(Batch, SharedResumer)>,
}

impl ChannelSink {
    /// `sink` for `channels` on `tasks` tasks.
    pub(super) fn of(
        sink: SharedSinkOp<TiForthTypes>,
        channels: usize,
        tasks: usize,
    ) -> SharedSinkOp<TiForthTypes> {
        if channels < 2 {
            return sink;
        }
        let lanes = (0..tasks).map(|_| Mutex::default()).collect();
        Arc::new(Self { sink, lanes })
    }
}

impl SinkOperator<TiForthTypes> for ChannelSink {
    fn name(&self) -> &str {
        self.sink.name()
    }

    fn sink(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        page: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let mut lane = self.lanes[task].lock().unwrap();
        let page = match page {
            Some(page) if lane.busy || !lane.waiting.is_empty() => {
                let resumer = ctx.make_resumer()?;
                lane.waiting.push_back((page, resumer.clone()));
                return Ok(OpOutput::Blocked(resumer));
            }
            // Of the channels without a new page, only the one whose page the
            // sink has can be back while it is busy, and else only the first
            // that waits.
            None if !lane.busy => lane.waiting.pop_front().map(|(page, _)| page),
            page => page,
        };
        let output = self.sink.sink(ctx, task, page)?;
        lane.busy = matches!(output, OpOutput::Blocked(_));
        if !lane.busy {
            if let Some((_, next)) = lane.waiting.front() {
                next.resume();
            }
        }
        Ok(output)
    }

    fn frontend(&self) -> Vec<TaskGroup<TiForthTypes>> {
        self.sink.frontend()
    }

    fn backend(&self) -> Option<TaskGroup<TiForthTypes>> {
        self.sink.backend()
    }

    fn implicit_source(&self) -> Option<SharedSourceOp<TiForthTypes>> {
        self.sink.implicit_source()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Int64Array;

    /// Keeps each page until its channel comes back, and takes no other.
    #[derive(Default)]
    struct Slow {
        page: Mutex<Option<Batch>>,
        taken: Mutex<Vec<usize>>,
    }

    impl SinkOperator<TiForthTypes> for Slow {
        fn name(&self) -> &str {
            "slow"
        }

        fn sink(
            &self,
            ctx: &TaskContext<TiForthTypes>,
            _: ThreadId,
            page: Option<Batch>,
        ) -> Result<OpOutput<Batch>, ArrowError> {
            let mut held = self.page.lock().unwrap();
            if let Some(page) = page {
                assert!(held.replace(page).is_none(), "a second page");
                return Ok(OpOutput::Blocked(ctx.make_resumer()?));
            }
            let page = held.take().expect("a page");
            self.taken.lock().unwrap().push(page.len());
            Ok(OpOutput::PipeSinkNeedsMore)
        }
    }

    fn page(rows: usize) -> Option<Batch> {
        let column = Arc::new(Int64Array::from(vec![0; rows])) as arrow_array::ArrayRef;
        let page = RecordBatch::try_from_iter([("v", column)]).unwrap();
        Some(Batch::all(page))
    }

    #[test]
    fn pages_of_other_channels_wait_for_their_turn() {
        let slow = Arc::new(Slow::default());
        let sink = ChannelSink::of(slow.clone(), 3, 1);
        let ctx = context::<TiForthTypes>();
        let blocked = |page| match sink.sink(&ctx, 0, page).unwrap() {
            OpOutput::Blocked(resumer) => resumer,
            _ => panic!("the sink took the page at once"),
        };
        let done = || {
            let output = sink.sink(&ctx, 0, None).unwrap();
            assert!(matches!(output, OpOutput::PipeSinkNeedsMore));
        };
        blocked(page(1));
        let (second, third) = (blocked(page(2)), blocked(page(3)));
        assert!(!second.is_resumed() && !third.is_resumed());
        done();
        assert!(second.is_resumed() && !third.is_resumed());
        // The first channel is back before the second had its turn.
        let first = blocked(page(4));
        blocked(None);
        assert!(!third.is_resumed());
        done();
        assert!(third.is_resumed() && !first.is_resumed());
        blocked(None);
        done();
        assert!(first.is_resumed());
        blocked(None);
        done();
        assert_eq!(*slow.taken.lock().unwrap(), [1, 2, 3, 4]);
    }
}
