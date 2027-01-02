//! The TiForth segments of an index join's inner side (#refine:#207).
//!
//! Go builds the inner side anew for each lookup task
//! (`dataReaderBuilder.buildExecutorForIndexJoinInternal`). So does
//! [`super::DataReaderBuilder`] each task's readers, and the native executors
//! over them. The executor of a segment is kept: over a [`TaskInput`], which
//! each task gives the executor it built below the segment, and over the other
//! side of the segment's join, if it has one. Each task opens one that no other
//! uses ([`Idle`]), as an Apply opens its inner side for each outer row.

use std::sync::{Arc, PoisonError};

use tidb_chunk::chunk::Chunk;
use tidb_datatype::FieldType;
use tidb_execdetails::runtime_stats::ExecutorRuntimeStatsSource;
use tidb_executor_internal_exec::{BaseExecutorV2, Executor};
use tidb_expr::column::Column;
use tidb_goruntime::sync::{Mutex, MutexGuard};
use tidb_planner_core_operator_physicalop::{PhysicalPlan, TiForthMark};

use super::{index_join_lookup_child_idx, only_child, DriverError};
use crate::ExecError;

fn lock<T>(shared: &Mutex<T>) -> MutexGuard<'_, T> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The plan whose rows the segment `root` roots reads of each lookup task:
/// its native input, on the side of its join that holds the join `keys`. Also
/// the ids of the plans above it, which native builds anew for each task.
pub(super) fn task_input<'p>(
    root: &'p PhysicalPlan,
    keys: &[Column],
) -> Result<(&'p PhysicalPlan, Vec<i32>), DriverError> {
    let mut node = root;
    let mut above = Vec::new();
    loop {
        above.push(node.id());
        node = match node {
            PhysicalPlan::HashJoin(_) => {
                let side = index_join_lookup_child_idx(node, keys).ok_or_else(|| {
                    DriverError::from(ExecError::internal(
                        "index join inner hash join cannot locate lookup child",
                    ))
                })?;
                &node.children()[side]
            }
            _ => only_child(node)?,
        };
        let member = matches!(
            &node.base().tiforth,
            TiForthMark::Member { root: of } if *of == root.id()
        );
        if !member {
            return Ok((node, above));
        }
    }
}

/// The plans whose executors a [`WorkerSegment`] keeps for the segment `root`
/// roots: every one below it but those of a task, from `input` down.
fn retained(root: &PhysicalPlan, input: i32, ids: &mut Vec<i64>) {
    if root.id() == input {
        return;
    }
    ids.push(i64::from(root.id()));
    for child in root.children() {
        retained(child, input, ids);
    }
}

type Task = Arc<Mutex<Option<Box<dyn Executor>>>>;

/// What a segment's executor reads of its tasks: the executor of the running
/// one, which arrives opened. Its close drops that.
pub(super) struct TaskInput {
    task: Task,
    base: BaseExecutorV2,
}

impl TaskInput {
    fn missing() -> ExecError {
        ExecError::internal("a TiForth index join segment has no lookup task")
    }
}

impl Executor for TaskInput {
    fn open(&mut self) -> Result<(), ExecError> {
        lock(&self.task)
            .is_some()
            .then_some(())
            .ok_or_else(Self::missing)
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        lock(&self.task)
            .as_mut()
            .ok_or_else(Self::missing)?
            .next(req)
    }

    fn close(&mut self) -> Result<(), ExecError> {
        lock(&self.task)
            .take()
            .map_or(Ok(()), |mut task| task.close())
    }

    fn agg_tree_input_empty(&self) -> bool {
        lock(&self.task)
            .as_ref()
            .is_some_and(|task| task.agg_tree_input_empty())
    }

    fn base(&self) -> &BaseExecutorV2 {
        &self.base
    }
}

/// The executors of the segments of an index join's inner side that no task
/// uses, each with its root's plan id: at most one of each for every task that
/// ran at once.
#[derive(Clone, Default)]
pub(super) struct Idle(Arc<Mutex<Vec<(i32, WorkerSegment)>>>);

impl Idle {
    /// One of the segment that `root` roots.
    pub(super) fn take(&self, root: i32) -> Option<WorkerSegment> {
        let mut idle = lock(&self.0);
        let at = idle.iter().position(|(id, _)| *id == root)?;
        Some(idle.swap_remove(at).1)
    }
}

/// An executor of one segment, for one task after the other.
pub(super) struct WorkerSegment {
    root: i32,
    executor: Box<dyn Executor>,
    task: Task,
    /// The types of the rows it reads of each task.
    types: Vec<FieldType>,
    /// The statement's runtime stats, and the plans whose executors Go builds
    /// for each task: after the first, each task counts one more of each.
    stats: Option<Arc<dyn ExecutorRuntimeStatsSource>>,
    plans: Vec<i64>,
    built: bool,
}

impl WorkerSegment {
    /// The executor of the segment `root` roots that `build` builds over the
    /// plan id and the executor it reads its tasks from; `input` is its first
    /// task's executor of the plan `input_plan`.
    pub(super) fn new(
        root: &PhysicalPlan,
        input_plan: &PhysicalPlan,
        input: &dyn Executor,
        stats: Option<Arc<dyn ExecutorRuntimeStatsSource>>,
        build: impl FnOnce((i32, Box<dyn Executor>)) -> Result<Box<dyn Executor>, ExecError>,
    ) -> Result<Self, ExecError> {
        let task = Task::default();
        let executor = build((
            input_plan.id(),
            Box::new(TaskInput {
                task: task.clone(),
                base: input.base().clone(),
            }),
        ))?;
        let mut plans = Vec::new();
        retained(root, input_plan.id(), &mut plans);
        Ok(Self {
            root: root.id(),
            executor,
            task,
            types: input.ret_field_types().to_vec(),
            stats,
            plans,
            built: false,
        })
    }

    /// The executor of a task that reads `input`, opened. One that does not
    /// open is closed, `input` too. The task's close gives it back to `idle`.
    pub(super) fn open(
        mut self,
        mut input: Box<dyn Executor>,
        idle: &Idle,
    ) -> Result<Box<dyn Executor>, ExecError> {
        if input.ret_field_types() != self.types {
            let _ = input.close();
            return Err(ExecError::internal(
                "an index join task's reader changed its fields",
            ));
        }
        if let (true, Some(stats)) = (std::mem::replace(&mut self.built, true), &self.stats) {
            for plan in &self.plans {
                let _ = stats.for_executor(*plan);
            }
        }
        *lock(&self.task) = Some(input);
        if let Err(error) = self.executor.open() {
            let _ = self.executor.close();
            let input = lock(&self.task).take();
            if let Some(mut input) = input {
                let _ = input.close();
            }
            return Err(error);
        }
        Ok(Box::new(TaskSegment {
            base: self.executor.base().clone(),
            segment: Some(self),
            reading: false,
            idle: idle.clone(),
        }))
    }
}

/// One task's use of a [`WorkerSegment`]. A task the join abandons closes it
/// as it drops, and no other task takes it then.
struct TaskSegment {
    base: BaseExecutorV2,
    /// Until its close.
    segment: Option<WorkerSegment>,
    /// A read has not returned: it panicked.
    reading: bool,
    idle: Idle,
}

impl TaskSegment {
    fn closed() -> ExecError {
        ExecError::internal("an index join task's inner executor is closed")
    }
}

impl Executor for TaskSegment {
    fn open(&mut self) -> Result<(), ExecError> {
        Err(ExecError::internal(
            "an index join task's inner executor arrives opened",
        ))
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        let segment = self.segment.as_mut().ok_or_else(Self::closed)?;
        self.reading = true;
        let read = segment.executor.next(req);
        self.reading = false;
        read
    }

    fn close(&mut self) -> Result<(), ExecError> {
        let Some(mut segment) = self.segment.take() else {
            return Ok(());
        };
        let closed = segment.executor.close();
        if !self.reading {
            lock(&self.idle.0).push((segment.root, segment));
        }
        closed
    }

    fn agg_tree_input_empty(&self) -> bool {
        self.segment
            .as_ref()
            .is_some_and(|segment| segment.executor.agg_tree_input_empty())
    }

    fn base(&self) -> &BaseExecutorV2 {
        &self.base
    }
}

impl Drop for TaskSegment {
    fn drop(&mut self) {
        if let Some(mut segment) = self.segment.take() {
            let _ = segment.executor.close();
        }
    }
}
