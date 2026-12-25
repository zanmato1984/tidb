//! Go's index-join goroutines as tasks of the host's reusable lane sets.
//!
//! IndexLookUpJoin and IndexLookUpHashJoin each run one outer worker and N
//! inner workers that block on channels and on the inner reader for the
//! query's lifetime. They run as tasks of `LanePool` lane sets, as HashJoin
//! V2's build, probe and spill workers do, instead of threads of their own;
//! the worker loops are unchanged (TiForth design #tiforth-general:#31,
//! docs/bp-framework-contracts.md "Host-only operators that orchestrate
//! subplans"). The outer worker has a lane set of its own so it never takes
//! a lane an inner worker needs. Either algorithm can borrow an idle set
//! for the same role and width. Keep the algorithm-specific worker names
//! in errors even when the underlying threads are shared.

use std::sync::mpsc::{sync_channel, Receiver};

use tidb_driver_error::ExecError;
use tidb_executor_internal_exec::Executor;
use tidb_goruntime::worker_pool::LanePool;

/// Each `LanePool` takes a lane set exclusively (`SharedLanePool::in_use`)
/// with exactly as many lanes as its width, and admits at most that many
/// tasks; a set returns to the registry only after all its tasks end. So
/// each worker has a lane of its own, and a blocked worker never queues
/// behind another blocked task.
pub(super) struct IndexJoinWorkers<T = Box<dyn Executor>> {
    outer: Option<(LanePool, Receiver<T>)>,
    inner: Option<LanePool>,
}

impl<T> Default for IndexJoinWorkers<T> {
    fn default() -> Self {
        Self {
            outer: None,
            inner: None,
        }
    }
}

impl<T: Send + 'static> IndexJoinWorkers<T> {
    /// Run the outer worker; it returns the outer child it borrowed.
    pub(super) fn start_outer(
        &mut self,
        name: &'static str,
        task: impl FnOnce() -> T + Send + 'static,
    ) -> Result<(), ExecError> {
        let lane = LanePool::new("IndexJoinOuterWorker", 1);
        let (child_tx, child_rx) = sync_channel(1);
        lane.submit(move || {
            let _ = child_tx.send(task());
        })
        .map_err(|()| ExecError::internal(format!("{name}: the lane set is closed")))?;
        self.outer = Some((lane, child_rx));
        Ok(())
    }

    /// Admit `concurrency` lanes for the inner workers.
    pub(super) fn start_inner(&mut self, concurrency: usize) {
        self.inner = Some(LanePool::new("IndexJoinInnerWorker", concurrency));
    }

    /// Run one inner worker on a lane admitted by `start_inner`.
    pub(super) fn submit_inner(
        &self,
        name: &'static str,
        task: impl FnOnce() + Send + 'static,
    ) -> Result<(), ExecError> {
        self.inner
            .as_ref()
            .expect("inner lanes are admitted before their workers")
            .submit(task)
            .map_err(|()| ExecError::internal(format!("{name}: the lane set is closed")))
    }

    /// Go `Close`'s wait group: wait for the outer worker and take back its
    /// child, then wait for every inner worker, also when the outer worker
    /// panicked. `panicked` is the error when the outer worker ended without
    /// returning its child.
    pub(super) fn stop(&mut self, panicked: &'static str) -> Result<Option<T>, ExecError> {
        let child = self.outer.take().map(|(lane, child_rx)| {
            let child = child_rx.recv();
            drop(lane);
            child
        });
        if let Some(inner) = self.inner.take() {
            inner.wait();
        }
        child.transpose().map_err(|_| ExecError::internal(panicked))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::sync_channel;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::IndexJoinWorkers;

    /// The inner workers block until the outer worker hands them work, as
    /// IndexLookUpJoin's do. With as many inner lanes as inner workers, the
    /// outer worker on its own lane, and a second executor's workers running
    /// at the same time, every worker finishes and the outer worker's value
    /// comes back.
    #[test]
    fn blocked_inner_workers_and_the_outer_worker_each_have_a_lane() {
        let (done_tx, done_rx) = sync_channel(64);
        let run = |workers: usize, done_tx: std::sync::mpsc::SyncSender<usize>| {
            let mut lanes = IndexJoinWorkers::<usize>::default();
            lanes.start_inner(workers);
            let (task_tx, task_rx) = sync_channel::<usize>(0);
            let task_rx = Arc::new(Mutex::new(task_rx));
            for _ in 0..workers {
                let task_rx = Arc::clone(&task_rx);
                let done_tx = done_tx.clone();
                lanes
                    .submit_inner("index-join-workers-test-inner", move || {
                        let task = task_rx.lock().unwrap().recv().unwrap();
                        done_tx.send(task).unwrap();
                    })
                    .unwrap();
            }
            lanes
                .start_outer("index-join-workers-test-outer", move || {
                    for task in 0..workers {
                        task_tx.send(task).unwrap();
                    }
                    workers
                })
                .unwrap();
            lanes
        };
        let (finished_tx, finished_rx) = sync_channel(2);
        for workers in [1, 4] {
            let done_tx = done_tx.clone();
            let finished_tx = finished_tx.clone();
            std::thread::spawn(move || {
                let mut lanes = run(workers, done_tx);
                finished_tx
                    .send(lanes.stop("outer worker panicked").unwrap())
                    .unwrap();
            });
        }
        let mut returned: Vec<_> = (0..2)
            .map(|_| {
                finished_rx
                    .recv_timeout(Duration::from_secs(30))
                    .expect("workers finish")
            })
            .collect();
        returned.sort_unstable();
        assert_eq!(returned, [Some(1), Some(4)]);
        let mut tasks: Vec<_> = done_rx.try_iter().collect();
        tasks.sort_unstable();
        assert_eq!(tasks, [0, 0, 1, 2, 3]);
    }

    /// An outer worker that panics reports the given error, and the inner
    /// lanes are still waited for.
    #[test]
    fn a_panicking_outer_worker_is_reported() {
        let mut lanes = IndexJoinWorkers::<usize>::default();
        lanes.start_inner(1);
        let inner_ended = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ended = Arc::clone(&inner_ended);
        lanes
            .submit_inner("index-join-workers-test-inner", move || {
                std::thread::sleep(Duration::from_millis(200));
                ended.store(true, std::sync::atomic::Ordering::SeqCst);
            })
            .unwrap();
        lanes
            .start_outer("index-join-workers-test-outer", || {
                panic!("outer worker test panic")
            })
            .unwrap();
        let message = format!("{:?}", lanes.stop("the outer worker panicked").unwrap_err());
        assert!(message.contains("the outer worker panicked"), "{message}");
        assert!(inner_ended.load(std::sync::atomic::Ordering::SeqCst));
    }
}
