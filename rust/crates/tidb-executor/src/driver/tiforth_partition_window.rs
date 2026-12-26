//! The normal SQL Window path for a native Sort over an unordered TiKV reader.
//! The native outer Sort restores the query's output order.

use super::*;
use broken_pipeline::{
    OpOutput, Pipeline, PipelineChannel, SharedSinkOp, SharedSourceOp, SinkOperator,
    SourceOperator, TaskContext, TaskGroup, TaskId,
};
use tiforth_functions::window::{
    frame::{FrameBound, WindowFrame},
    RowsBound,
};
use tiforth_operator::{
    ordering::{
        sort::Sort, NullPlacement, OrderPlan, OrderScope, SortDirection, SortKey, SortKeyType,
    },
    repartition::{BucketSource, HashRepartition, ProducerLease, RepartitionCancelled},
};

const QUEUE_PAGES: usize = 1;

use crate::driver::physical_builder::tiforth_routes::{decline_as, OrDecline};

type BpContext = TaskContext<TiForthTypes>;
type OpResult = Result<OpOutput<Batch>, ArrowError>;

pub(in crate::driver::physical_builder) struct PartitionWindowBinding {
    pub(super) window: window::WindowBinding,
    sort: Sort,
    keys: [usize; 2],
    pub(super) sort_id: i32,
}

pub(in crate::driver::physical_builder) fn reader_plan(
    sort: &PhysicalPlan,
) -> Option<&PhysicalPlan> {
    let [reader_plan] = sort.children() else {
        return None;
    };
    let PhysicalPlan::Sort(order) = sort else {
        return None;
    };
    let PhysicalPlan::TableReader(reader) = reader_plan else {
        return None;
    };
    let Some(PhysicalPlan::TableScan(scan)) = reader.table_plan.as_deref() else {
        return None;
    };
    (reader.store_type == tidb_kv::store_type::StoreType::TiKv
        && !order.is_partial_sort
        && !scan.keep_order
        && !scan.is_partition
        && !scan.is_temporary
        && scan.dynamic_partition_access.is_none()
        && scan.access_condition.is_empty()
        && scan.filter_condition.is_empty()
        && (scan.ranges.is_empty() || scan.ranges.iter().all(|range| range.is_full_range(false))))
    .then_some(reader_plan)
}

impl PartitionWindowBinding {
    pub(in crate::driver::physical_builder) fn bind(
        native: &tidb_executor_windows::WindowPlan,
        sort_plan: &PhysicalPlan,
        reader: &ExecutorMeta,
        result: &ExecutorMeta,
        ctx: &crate::StmtContext,
        buckets: NonZeroUsize,
    ) -> Option<Self> {
        let PhysicalPlan::Sort(sort) = sort_plan else {
            return decline_as("R50", "window.partition.sort_source");
        };
        let [Expression::Column(partition)] = native.partition_by.as_slice() else {
            return decline_as("R51", "window.partition.partition_keys");
        };
        let [(order, false)] = native.order_by.as_slice() else {
            return decline_as("R51", "window.partition.order_keys");
        };
        let [group_item, order_item] = sort.by_items.as_slice() else {
            return decline_as("R51", "window.partition.sort_keys");
        };
        let is_key = |item: &Expression, column: &tidb_expr::column::Column| matches!(item, Expression::Column(key) if key.unique_id == column.unique_id);
        if group_item.desc
            || order_item.desc
            || !is_key(&group_item.expr, partition)
            || !is_key(&order_item.expr, order)
        {
            return decline_as("R51", "window.partition.sort_keys");
        }
        let fields = reader.ret_field_types();
        if fields
            .iter()
            .any(|ty| ty.code() != FieldTypeCode::LongLong || ty.is_unsigned())
        {
            return decline_as("R51", "window.partition.column_types");
        }
        // The Sort's pages: the reader's chunks.
        let page_rows =
            NonZeroUsize::new(reader.max_chunk_size()).or_decline_as("R45", "window.page_rows")?;
        let window = window::WindowBinding::bind_input(
            native,
            reader.schema(),
            fields,
            result,
            ctx,
            page_rows,
        )?;
        let json = window
            .json_binding()
            .or_decline_as("R51", "window.partition.function")?;
        let WindowFrame::Rows {
            start: FrameBound::Bounded(RowsBound::Following(start)),
            end: FrameBound::Bounded(RowsBound::Following(end)),
        } = json.frame
        else {
            return decline_as("R51", "window.partition.frame");
        };
        if start == 0 || end < start {
            return decline_as("R51", "window.partition.frame");
        }
        let keys = [
            partition
                .index
                .try_into()
                .or_decline_as("R51", "window.partition.key_slot")?,
            order
                .index
                .try_into()
                .or_decline_as("R51", "window.partition.key_slot")?,
        ];
        let partition_key = json
            .partition_keys
            .first()
            .or_decline_as("R51", "window.partition.partition_keys")?;
        let order_keys = keys.map(|slot| SortKey {
            slot,
            value_type: SortKeyType::Sql(partition_key.sql_type),
            direction: SortDirection::Ascending,
            nulls: NullPlacement::First,
        });
        // The window's output pages are at most the Sort's pages.
        assert_eq!(window.page_rows, page_rows);
        // The repartition and the Sort pass the window's pages on: they bind
        // its input, which admits a stored NULL (`WindowBinding::input`).
        let sort = Sort::bind(
            window.input.clone(),
            OrderPlan {
                order: order_keys.into(),
                output: (0..fields.len()).collect(),
                scope: OrderScope::Local,
            },
            page_rows,
            buckets,
        )
        .or_decline_as("R51", "window.partition.sort_bind")?;
        Some(Self {
            window,
            sort,
            keys,
            sort_id: sort_plan.id(),
        })
    }

    pub(super) fn prepare(
        &self,
        memory: &HostMemory,
        statement: &crate::StatementMemory,
        window_id: i32,
    ) -> Result<PartitionRun, ExecError> {
        let json = self
            .window
            .json_binding()
            .expect("partitioned JSON_ARRAYAGG");
        let dop = self.sort.output_tasks();
        let pipe = self.window.pipe(memory, statement, dop)?;
        let pipe = crate::tiforth_window_probe::wrap(pipe, statement);
        // The local sort's pages count under the inner Sort's id, as the
        // native SortExec's tracker on the statement's (one for all its
        // buckets, kept across a reopen).
        let sort_tracker = statement.persistent_operator_tracker(i64::from(self.sort_id));
        let sort_memory = tidb_tiforth_statement::bind_page_on(statement, sort_tracker)
            .map_err(|error| diagnostic(statement, error))?;
        PartitionRun::new(
            self.window.input.clone(),
            &json.partition_keys,
            &self.sort,
            pipe,
            memory,
            &sort_memory,
            statement,
            Trace {
                id: window_id,
                enabled: std::env::var("TIFORTH_PARTITION_WINDOW_TRACE").as_deref() == Ok("on"),
            },
            self.keys,
        )
    }
}

impl PartitionRun {
    #[allow(clippy::too_many_arguments)]
    fn new(
        input: SchemaRef,
        partition_keys: &[tiforth_operator::partition_keys::PartitionKey],
        sort: &Sort,
        pipe: SharedPipeOp<TiForthTypes>,
        memory: &HostMemory,
        sort_memory: &HostMemory,
        statement: &crate::StatementMemory,
        trace: Trace,
        keys: [usize; 2],
    ) -> Result<Self, ExecError> {
        let failure = |error| window::diagnostic_error(statement, error);
        let (exchange, leases, buckets) =
            HashRepartition::try_new(input, partition_keys, sort.output_tasks().get())
                .and_then(|bound| bound.bind(memory.clone(), 1, QUEUE_PAGES))
                .map_err(failure)?;
        let lease = leases.into_iter().next().expect("one native producer");
        let buckets = buckets.into_iter().collect();
        let scope = statement.clone();
        let sort_sink = sort
            .sink_with_cancel::<TiForthTypes>(sort_memory.clone(), None, move || {
                check(&scope).map_err(host_error)
            })
            .map_err(|error| failure(error.into()))?;
        Ok(PartitionRun {
            lease,
            exchange: Arc::new(exchange),
            buckets,
            sort: sort_sink,
            pipe,
            dop: sort.output_tasks(),
            trace,
            keys,
            #[cfg(test)]
            sort_fault: None,
            #[cfg(test)]
            reject_window: false,
        })
    }
}

fn host_error(error: ExecError) -> ArrowError {
    ArrowError::ExternalError(Box::new(window::NativeWindowError(error)))
}

/// The repartition stage's source: the run's read service over the native
/// reader, with the fixture's read events. A task's `request` is traced
/// before the call that asks for a read, and `blocked` once that call has
/// returned without its page, so a read the same thread runs later is
/// traced after both.
struct TracedInput {
    input: SharedSourceOp<TiForthTypes>,
    // Per task: the last call returned `Blocked`.
    waiting: Vec<std::sync::atomic::AtomicBool>,
    trace: Trace,
    keys: [usize; 2],
}

impl SourceOperator<TiForthTypes> for TracedInput {
    fn name(&self) -> &str {
        self.input.name()
    }

    fn source(&self, ctx: &BpContext, task: TaskId) -> OpResult {
        use std::sync::atomic::Ordering;
        let waiting = &self.waiting[task];
        if !waiting.load(Ordering::SeqCst) {
            self.trace
                .event(format_args!("phase=read event=request task={task}"));
        }
        let output = self.input.source(ctx, task)?;
        waiting.store(matches!(output, OpOutput::Blocked(_)), Ordering::SeqCst);
        match &output {
            OpOutput::Blocked(_) => self
                .trace
                .event(format_args!("phase=read event=blocked task={task}")),
            OpOutput::SourcePipeHasMore(page) => {
                if self.trace.enabled {
                    let page = page.page().dense_part();
                    let keys = self.keys.map(|slot| {
                        page.column(slot)
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .expect("bound BIGINT key")
                    });
                    let unordered = (1..page.num_rows())
                        .filter(|&row| {
                            let key =
                                |row| keys.map(|col| (!col.is_null(row)).then(|| col.value(row)));
                            key(row) < key(row - 1)
                        })
                        .count();
                    self.trace.event(format_args!(
                        "phase=read event=page task={task} rows={} descents={unordered}",
                        page.num_rows()
                    ));
                }
            }
            OpOutput::Finished(_) => self
                .trace
                .event(format_args!("phase=read event=eof task={task}")),
            _ => (),
        }
        Ok(output)
    }
}

/// The native reader as the read service calls it, tracing when each read
/// has returned.
pub(super) struct TracedRead<R> {
    pub(super) read: R,
    trace: Trace,
}

impl<R: host_run::NativeRead> host_run::NativeRead for TracedRead<R> {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        let page = self.read.read();
        self.trace.event(format_args!("phase=read event=ready"));
        page
    }
}

struct BucketSources(Vec<BucketSource>, Trace);

impl SourceOperator<TiForthTypes> for BucketSources {
    fn name(&self) -> &str {
        "TiForth Repartition Buckets"
    }

    fn source(&self, ctx: &BpContext, task: TaskId) -> OpResult {
        let source = &self.0[task];
        let output = source.source(ctx, task)?;
        let event = match output {
            OpOutput::Blocked(_) => "blocked",
            OpOutput::Finished(_) => "eof",
            _ => "page",
        };
        self.1.event(format_args!(
            "phase=bucket event={event} task={task} bucket={}",
            source.bucket()
        ));
        Ok(output)
    }
}

struct SortInput {
    statement: crate::StatementMemory,
    sink: SharedSinkOp<TiForthTypes>,
    trace: Trace,
    // Tests: fail at this accepted page (counted here).
    #[cfg(test)]
    fault: Option<(usize, std::sync::atomic::AtomicUsize)>,
}

impl SinkOperator<TiForthTypes> for SortInput {
    fn name(&self) -> &str {
        self.sink.name()
    }

    fn sink(&self, ctx: &BpContext, task: TaskId, input: Option<Batch>) -> OpResult {
        let rows = input.as_ref().map(|page| page.len());
        #[cfg(test)]
        if let (Some(_), Some((page, seen))) = (rows, &self.fault) {
            if seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1 == *page {
                return Err(ArrowError::ComputeError("sort fault".into()));
            }
        }
        let output = self.sink.sink(ctx, task, input)?;
        if let (Some(rows), OpOutput::PipeSinkNeedsMore) = (rows, &output) {
            self.trace.event(format_args!(
                "phase=sort event=accepted task={task} rows={rows}"
            ));
            if crate::tiforth_window_probe::stop_partition(&self.statement) {
                self.trace.event(format_args!(
                    "phase=sort event=cancel_requested task={task}"
                ));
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

struct SortedSource(SharedSourceOp<TiForthTypes>, Trace);

impl SourceOperator<TiForthTypes> for SortedSource {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn source(&self, ctx: &BpContext, task: TaskId) -> OpResult {
        let output = self.0.source(ctx, task)?;
        match &output {
            OpOutput::SourcePipeHasMore(page) => self.1.event(format_args!(
                "phase=window event=sorted_page task={task} rows={}",
                page.len()
            )),
            OpOutput::Finished(page) => self.1.event(format_args!(
                "phase=window event=sorted_eof task={task} rows={}",
                page.as_ref().map_or(0, |p| p.len())
            )),
            _ => (),
        }
        Ok(output)
    }

    fn frontend(&self) -> Vec<TaskGroup<TiForthTypes>> {
        self.0.frontend()
    }

    fn backend(&self) -> Option<TaskGroup<TiForthTypes>> {
        self.0.backend()
    }
}

#[derive(Clone, Copy)]
pub(super) struct Trace {
    enabled: bool,
    id: i32,
}

#[cfg(test)]
pub(super) static TRACE_EVENTS: Mutex<Vec<(i32, String, std::thread::ThreadId)>> =
    Mutex::new(Vec::new());

impl Trace {
    fn event(self, event: std::fmt::Arguments<'_>) {
        if self.enabled {
            let worker = std::thread::current().id();
            #[cfg(test)]
            lock(&TRACE_EVENTS).push((self.id, event.to_string(), worker));
            eprintln!(
                "TiForth Partition Window window={} {event} worker={worker:?}",
                self.id
            );
        }
    }
}

/// The partition window's stages, prepared at Open, run by the statement's
/// run (`StatementRound`).
pub(super) struct PartitionRun {
    lease: ProducerLease,
    exchange: SharedSinkOp<TiForthTypes>,
    buckets: Vec<BucketSource>,
    sort: SharedSinkOp<TiForthTypes>,
    pipe: SharedPipeOp<TiForthTypes>,
    dop: NonZeroUsize,
    trace: Trace,
    keys: [usize; 2],
    // Tests: the sort stage fails at this accepted page.
    #[cfg(test)]
    sort_fault: Option<usize>,
    // Tests: BP's compile rejects the window stage (zero tasks).
    #[cfg(test)]
    reject_window: bool,
}

impl PartitionRun {
    /// The run's I/O lanes: two per bucket for the lanes the partition
    /// window resumes its BP tasks on (its sort and window stages), and one
    /// for the read steps, which run on a reader lane of their own.
    pub(super) fn io_lanes(&self) -> usize {
        2 * self.dop.get() + 1
    }

    /// The window stage's tasks: the outlet's.
    pub(super) fn tasks(&self) -> usize {
        self.dop.get()
    }

    /// The native reader as this run's read service calls it.
    pub(super) fn traced<R: host_run::NativeRead>(&self, read: R) -> TracedRead<R> {
        TracedRead {
            read,
            trace: self.trace,
        }
    }

    /// The stages: native repartition and the local sort of its buckets at
    /// once, then the window over the sorted buckets into the outlet.
    pub(super) async fn run(
        self,
        host: &host_run::RunHost,
        input: SharedSourceOp<TiForthTypes>,
        outlet: SharedSinkOp<TiForthTypes>,
    ) -> Result<(), ExecError> {
        let Self {
            lease,
            exchange,
            buckets,
            sort,
            pipe,
            dop,
            trace,
            keys,
            #[cfg(test)]
            sort_fault,
            #[cfg(test)]
            reject_window,
        } = self;
        let scope = host.reader_scope().clone();
        let context = host_run::context::<TiForthTypes>();
        let produce = async {
            let source = Arc::new(TracedInput {
                input,
                waiting: (0..1).map(|_| Default::default()).collect(),
                trace,
                keys,
            });
            let pipeline = Pipeline::new(
                "TiDB Window Repartition",
                vec![PipelineChannel::new(source, vec![])],
                exchange,
            );
            stage(host.run(&pipeline, 1, &context).await, &scope)?;
            // The buckets end only once the lease is finished: the sort
            // stage, which runs meanwhile, waits for that.
            stage(lease.finish(), &scope)?;
            trace.event(format_args!("phase=read event=finished"));
            Ok::<(), ExecError>(())
        };
        let consume = async {
            let buckets = Arc::new(BucketSources(buckets, trace));
            let sink = Arc::new(SortInput {
                sink: sort,
                trace,
                statement: scope.statement.clone(),
                #[cfg(test)]
                fault: sort_fault.map(|page| (page, Default::default())),
            });
            let pipeline = Pipeline::new(
                "TiDB Window Local Sort",
                vec![PipelineChannel::new(buckets.clone(), vec![])],
                sink,
            );
            let result = stage(host.run(&pipeline, dop.get(), &context).await, &scope);
            if result.is_err() {
                for bucket in &buckets.0 {
                    bucket.cancel();
                }
            }
            result
        };
        // The sort stage is polled first: its first poll enters its tasks
        // (one per bucket) before it dispatches anything (`PipelineRun::run`),
        // so when the repartition stage dispatches, the run already has all
        // its tasks and none of its steps runs inside the step that
        // dispatched it.
        let (sorted, produced) = futures::join!(consume, produce);
        // The shared outlet carries the first substantive error. A peer's
        // exchange shutdown can arrive earlier without becoming that error.
        scope.outlet.check_producer()?;
        produced?;
        let sorted = sorted?.ok_or_else(|| {
            ExecError::internal("TiForth Local Sort completed without its implicit source")
        })?;
        trace.event(format_args!("phase=sort event=published"));
        let pipeline = Pipeline::new(
            "TiDB Partition Window",
            vec![PipelineChannel::new(
                Arc::new(SortedSource(sorted, trace)),
                vec![pipe],
            )],
            outlet,
        );
        let tasks = dop.get();
        #[cfg(test)]
        let tasks = if reject_window { 0 } else { tasks };
        stage(host.run(&pipeline, tasks, &context).await, &scope)?;
        trace.event(format_args!("phase=window event=finished"));
        Ok(())
    }
}

/// A stage's end. A failure stops the whole run at once: the other stages
/// are woken and the writer receives it. A stopped statement's own error
/// comes first (`diagnostic_error`): a step stopped by a KILL whose outlet
/// interruption has not run yet fails as `TiDB statement stopped`. The
/// exchange's cancellation is not an error of its own.
fn stage<T>(result: Result<T, ArrowError>, scope: &ReaderScope) -> Result<T, ExecError> {
    let error = match result {
        Ok(result) => return Ok(result),
        Err(ArrowError::ExternalError(error)) if error.is::<RepartitionCancelled>() => {
            return Err(ExecError::internal("TiForth Window exchange cancelled"));
        }
        Err(error) => window::diagnostic_error(&scope.statement, error),
    };
    scope.outlet.fail_producer(&scope.statement, error.clone());
    scope.notify_partition();
    Err(error)
}

#[cfg(test)]
#[path = "tiforth_partition_window_tests.rs"]
mod tests;
