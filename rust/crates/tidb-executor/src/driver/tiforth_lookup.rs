//! The TiForth segments of an index join's inner side (#refine:#207).
//!
//! Go builds the inner side anew for each lookup task
//! (`dataReaderBuilder.buildExecutorForIndexJoinInternal`). An inner worker
//! ([`super::DataReaderBuilder`]) builds each task's readers so, and the
//! native executors over them. It builds the executor of a segment once, on
//! its first task: over a [`TaskInput`], which each task gives the executor
//! it built below the segment, and over the other side of the segment's
//! join, if it has one. Each task opens it, as an Apply opens its inner side
//! for each outer row.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tidb_chunk::chunk::Chunk;
use tidb_datatype::FieldType;
use tidb_execdetails::runtime_stats::ExecutorRuntimeStatsSource;
use tidb_executor_internal_exec::Executor;
use tidb_expr::column::Column;
use tidb_expr::schema::Schema;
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

/// The plans whose executors a worker builds once for the segment `root`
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

/// The schema, types and sizes of an executor a mutex holds.
struct Shape {
    schema: Schema,
    types: Vec<FieldType>,
    init_cap: usize,
    max_chunk_size: usize,
}

impl Shape {
    fn of(executor: &dyn Executor) -> Self {
        Self {
            schema: executor.schema().clone(),
            types: executor.ret_field_types().to_vec(),
            init_cap: executor.init_cap(),
            max_chunk_size: executor.max_chunk_size(),
        }
    }
}

/// What a segment's executor reads of its worker's tasks: the executor of
/// the running one, which arrives opened. Its close drops that.
pub(super) struct TaskInput {
    task: Task,
    shape: Shape,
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

    fn schema(&self) -> &Schema {
        &self.shape.schema
    }

    fn ret_field_types(&self) -> &[FieldType] {
        &self.shape.types
    }

    fn init_cap(&self) -> usize {
        self.shape.init_cap
    }

    fn max_chunk_size(&self) -> usize {
        self.shape.max_chunk_size
    }

    fn new_chunk(&self) -> Chunk {
        match lock(&self.task).as_ref() {
            Some(task) => task.new_chunk(),
            None => self.new_first_chunk(),
        }
    }

    fn agg_tree_input_empty(&self) -> bool {
        lock(&self.task)
            .as_ref()
            .is_some_and(|task| task.agg_tree_input_empty())
    }
}

/// An inner worker's executor of one segment, for all its tasks.
pub(super) struct WorkerSegment {
    executor: Arc<Mutex<Box<dyn Executor>>>,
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
                shape: Shape::of(input),
            }),
        ))?;
        let mut plans = Vec::new();
        retained(root, input_plan.id(), &mut plans);
        Ok(Self {
            executor: Arc::new(Mutex::new(executor)),
            task,
            types: input.ret_field_types().to_vec(),
            stats,
            plans,
            built: false,
        })
    }

    /// The executor of a task that reads `input`, opened. One that does not
    /// open is closed, `input` too.
    pub(super) fn open(
        &mut self,
        mut input: Box<dyn Executor>,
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
        let mut executor = lock(&self.executor);
        if let Err(error) = executor.open() {
            let _ = executor.close();
            if let Some(mut input) = lock(&self.task).take() {
                let _ = input.close();
            }
            return Err(error);
        }
        Ok(Box::new(TaskSegment {
            shape: Shape::of(executor.as_ref()),
            executor: self.executor.clone(),
            open: true,
        }))
    }
}

/// One task's use of its worker's [`WorkerSegment`]. A task the join
/// abandons closes it as it drops.
struct TaskSegment {
    executor: Arc<Mutex<Box<dyn Executor>>>,
    shape: Shape,
    open: bool,
}

impl Executor for TaskSegment {
    fn open(&mut self) -> Result<(), ExecError> {
        Err(ExecError::internal(
            "an index join task's inner executor arrives opened",
        ))
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        lock(&self.executor).next(req)
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if !std::mem::take(&mut self.open) {
            return Ok(());
        }
        lock(&self.executor).close()
    }

    fn schema(&self) -> &Schema {
        &self.shape.schema
    }

    fn ret_field_types(&self) -> &[FieldType] {
        &self.shape.types
    }

    fn init_cap(&self) -> usize {
        self.shape.init_cap
    }

    fn max_chunk_size(&self) -> usize {
        self.shape.max_chunk_size
    }

    fn new_chunk(&self) -> Chunk {
        lock(&self.executor).new_chunk()
    }

    fn agg_tree_input_empty(&self) -> bool {
        lock(&self.executor).agg_tree_input_empty()
    }
}

impl Drop for TaskSegment {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
