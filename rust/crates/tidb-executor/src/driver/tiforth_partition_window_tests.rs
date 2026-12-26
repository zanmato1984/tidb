//! The partition window's stages on the adapter's runner, over a fake
//! native reader: two BIGINT columns (`g`, `v`), repartitioned on `g`,
//! sorted on `(g, v)` and passed through unchanged.

use super::*;
use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use broken_pipeline::{PipeOperator, SinkOperator, TaskGroup};
use host_run::{NativeRead, RunOptions, RunReport, StatementRound};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread::ThreadId;
use std::time::{Duration, Instant};
use tiforth_types::{SqlKind, SqlType};

/// The SQL route runs one bucket without a Shuffle and the Shuffle's
/// concurrency below one (`tiforth_tasks`). These tests run two, so the
/// repartition spreads partitions across buckets and the stages overlap.
const BUCKETS: NonZeroUsize = NonZeroUsize::new(2).unwrap();

const TIMEOUT: Duration = Duration::from_secs(20);
const PAGE_ROWS: usize = 8;

/// What a run's reads did, in order, each on its thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    /// A task of the repartition stage is about to ask for a page.
    Request,
    /// The call that asked returned without its page.
    Blocked,
    /// The native reader is called.
    Read,
}

type Events = Arc<Mutex<Vec<(Event, ThreadId)>>>;

fn log(events: &Events, event: Event) {
    lock(events).push((event, std::thread::current().id()));
}

fn schema() -> SchemaRef {
    Arc::new(ArrowSchema::new(vec![
        Field::new("g", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]))
}

fn page(first: usize) -> Page {
    let values = (first..first + PAGE_ROWS).map(|row| i64::try_from(row).unwrap());
    let g = Int64Array::from_iter_values(values.clone().map(|v| v % 5));
    let v = Int64Array::from_iter_values(values.map(|v| 1000 - v));
    Arc::new(RecordBatch::try_new(schema(), vec![Arc::new(g), Arc::new(v)]).unwrap())
}

/// The native reader: `pages` pages, then the end; or `fail_at`'s error.
struct Pages {
    events: Events,
    pages: usize,
    served: usize,
    fail_at: Option<usize>,
}

impl NativeRead for Pages {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        log(&self.events, Event::Read);
        if self.fail_at == Some(self.served) {
            return Err(ExecError::internal("read fault"));
        }
        if self.served == self.pages {
            return Ok(None);
        }
        self.served += 1;
        Ok(Some(page(self.served * PAGE_ROWS)))
    }
}

/// The run's read service, logging each request of the repartition task
/// before the call that makes it, and whether that call returned blocked.
struct Requests {
    input: SharedSourceOp<TiForthTypes>,
    // The last call returned `Blocked`.
    waiting: AtomicBool,
    events: Events,
}

impl SourceOperator<TiForthTypes> for Requests {
    fn name(&self) -> &str {
        self.input.name()
    }

    fn source(&self, ctx: &BpContext, task: TaskId) -> OpResult {
        if !self.waiting.load(Ordering::SeqCst) {
            log(&self.events, Event::Request);
        }
        let output = self.input.source(ctx, task)?;
        let blocked = matches!(output, OpOutput::Blocked(_));
        self.waiting.store(blocked, Ordering::SeqCst);
        if blocked {
            log(&self.events, Event::Blocked);
        }
        Ok(output)
    }
}

/// The sort stage's sink, failing at its `page`th input page.
struct FailingSort {
    sink: SharedSinkOp<TiForthTypes>,
    page: usize,
    seen: AtomicUsize,
}

impl SinkOperator<TiForthTypes> for FailingSort {
    fn name(&self) -> &str {
        self.sink.name()
    }

    fn sink(&self, ctx: &BpContext, task: TaskId, input: Option<Batch>) -> OpResult {
        if input.is_some() && self.seen.fetch_add(1, Ordering::SeqCst) + 1 == self.page {
            return Err(ArrowError::ComputeError("sort fault".into()));
        }
        self.sink.sink(ctx, task, input)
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

/// The window stage's pipe: passes each page on, counting its calls.
#[derive(Default)]
struct Pass(AtomicUsize);

impl PipeOperator<TiForthTypes> for Pass {
    fn name(&self) -> &str {
        "pass"
    }

    fn pipe(&self, _: &BpContext, _: TaskId, input: Option<Batch>) -> OpResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(match input {
            Some(page) => OpOutput::PipeEven(page),
            None => OpOutput::PipeSinkNeedsMore,
        })
    }
}

fn partition(memory: &HostMemory, statement: &crate::StatementMemory) -> PartitionRun {
    let signed = SqlType::new(SqlKind::Signed {
        original_bits: 64,
        display_width: None,
    })
    .unwrap();
    let key = |slot| SortKey {
        slot,
        value_type: SortKeyType::Sql(signed.clone()),
        direction: SortDirection::Ascending,
        nulls: NullPlacement::First,
    };
    let sort = Sort::bind(
        schema(),
        OrderPlan {
            order: vec![key(0), key(1)].into(),
            output: vec![0, 1],
            scope: OrderScope::Local,
        },
        NonZeroUsize::new(PAGE_ROWS).unwrap(),
        BUCKETS,
    )
    .unwrap();
    PartitionRun::new(
        schema(),
        &[tiforth_operator::partition_keys::PartitionKey {
            slot: 0,
            sql_type: signed.clone(),
        }],
        &sort,
        Arc::new(Pass::default()),
        memory,
        memory,
        statement,
    )
    .unwrap()
}

struct Outcome {
    events: Vec<(Event, ThreadId)>,
    rows: usize,
    error: Option<ExecError>,
    writer: ThreadId,
    // Set once the producer's `host.join()` has returned.
    joined: Arc<AtomicBool>,
}

/// One partition run as `SqlPush` opens it. Its producer waits until the
/// writer is idle in `take` and `before_go` has run, so the producer's
/// first poll of the stages is the writer's help.
fn run_partition(
    statement: &crate::StatementMemory,
    pages: usize,
    fail_at: Option<usize>,
    before_go: impl FnOnce(),
) -> Outcome {
    run_partition_with(statement, pages, fail_at, |_| (), before_go)
}

/// As [`run_partition`], with `configure` applied to the prepared run.
fn run_partition_with(
    statement: &crate::StatementMemory,
    pages: usize,
    fail_at: Option<usize>,
    configure: impl FnOnce(&mut PartitionRun),
    before_go: impl FnOnce(),
) -> Outcome {
    let events = Events::default();
    let memory = tidb_tiforth_statement::bind_page(statement).unwrap();
    let mut partition = partition(&memory, statement);
    configure(&mut partition);
    let run = StatementRound::open_with(
        statement,
        RunOptions {
            on_demand: false,
            step_events: true,
            fill: 0,
        },
        RunReport::default(),
    );
    let host = run.host("tidb-tiforth-partition-test", partition.io_lanes());
    let input = host.input::<TiForthTypes>(
        "TiDB TableReader",
        Arc::new(Mutex::new(Pages {
            events: events.clone(),
            pages,
            served: 0,
            fail_at,
        })),
    );
    let input = Arc::new(Requests {
        input,
        waiting: AtomicBool::new(false),
        events: events.clone(),
    });
    let sink = host.statement_outlet::<TiForthTypes>(partition.tasks());
    let (go, gate) = futures::channel::oneshot::channel::<()>();
    let joined = Arc::new(AtomicBool::new(false));
    let joined_ = joined.clone();
    run.spawn(async move {
        let _ = gate.await;
        let result = partition.run(&host, input, sink).await;
        host.join().await;
        joined_.store(true, Ordering::SeqCst);
        result
    });
    let outlet = run.outlet().clone();
    let (sender, done) = mpsc::channel();
    let writer = std::thread::spawn(move || {
        let mut run = run;
        let mut rows = 0;
        let error = loop {
            match run.take(1024) {
                Ok(Some((_, range))) => rows += range.len(),
                Ok(None) => break None,
                Err(error) => break Some(error),
            }
        };
        drop(run);
        let _ = sender.send((rows, error));
    });
    let deadline = Instant::now() + TIMEOUT;
    while !lock(&outlet.state)
        .help
        .as_ref()
        .is_some_and(|help| help.idle > 0)
    {
        assert!(Instant::now() < deadline, "the writer never waited");
        std::thread::yield_now();
    }
    before_go();
    let _ = go.send(());
    let (rows, error) = done.recv_timeout(TIMEOUT).expect("the partition run hung");
    let writer_id = writer.thread().id();
    writer.join().unwrap();
    let events = lock(&events).clone();
    Outcome {
        events,
        rows,
        error,
        writer: writer_id,
        joined,
    }
}

// A native read failing while the sort stage runs ends the whole run with
// that error.
#[test]
fn a_failing_read_ends_both_running_stages_with_its_error() {
    for _ in 0..20 {
        let statement = crate::StatementMemory::default();
        let outcome = run_partition(&statement, 40, Some(5), || ());
        let error = outcome.error.expect("the run failed");
        assert!(format!("{error:?}").contains("read fault"), "{error:?}");
    }
}

// A sort stage failing while the repartition stage still reads stops the
// repartition at once, and the writer receives the sort stage's error, not
// the exchange's cancellation it causes.
#[test]
fn a_failing_sort_stage_ends_the_run_with_its_own_error() {
    for _ in 0..20 {
        let statement = crate::StatementMemory::default();
        let outcome = run_partition_with(
            &statement,
            200,
            None,
            |run| {
                run.sort = Arc::new(FailingSort {
                    sink: run.sort.clone(),
                    page: 2,
                    seen: AtomicUsize::new(0),
                });
            },
            || (),
        );
        let error = outcome.error.expect("the run failed");
        assert!(format!("{error:?}").contains("sort fault"), "{error:?}");
    }
}

// Each native read runs outside the BP call that asked for it: on another
// thread, or on the same thread after that call returned blocked. The
// writer's help polls the stages first; with the sort stage polled first,
// no step runs inside the one that dispatched it.
#[test]
fn each_native_read_runs_outside_the_call_that_asked_for_it() {
    let mut on_writer = 0;
    for _ in 0..20 {
        let statement = crate::StatementMemory::default();
        let outcome = run_partition(&statement, 30, None, || ());
        assert!(outcome.error.is_none(), "{:?}", outcome.error);
        assert_eq!(outcome.rows, 30 * PAGE_ROWS);
        let events = outcome.events;
        let at = |event| -> Vec<usize> {
            (0..events.len())
                .filter(|&index| events[index].0 == event)
                .collect()
        };
        let (requests, natives, blocked) =
            (at(Event::Request), at(Event::Read), at(Event::Blocked));
        assert_eq!(requests.len(), 31);
        assert_eq!(natives.len(), 31);
        for (&request, &native) in requests.iter().zip(&natives) {
            assert!(request < native, "{events:?}");
            let worker = events[request].1;
            if events[native].1 == worker {
                assert!(
                    blocked.iter().any(|&index| request < index
                        && index < native
                        && events[index].1 == worker),
                    "a read inside the call that asked for it: {events:?}"
                );
                if worker == outcome.writer {
                    on_writer += 1;
                }
            }
        }
    }
    assert!(on_writer > 0, "the writer never ran a read it asked for");
}

// A KILL stores its signal before its subscription interrupts the outlet.
// A stage stopped in between fails with the statement's own error, which
// the writer receives, not `TiDB statement stopped`.
#[test]
fn a_kill_before_its_outlet_interruption_reaches_the_writer() {
    for _ in 0..10 {
        let statement = crate::StatementMemory::default();
        // Subscribed before the run's own subscription, so it runs first
        // and holds the KILL between its signal and the run's interruption.
        let released = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let held = released.clone();
        let entered = Arc::new(AtomicUsize::new(0));
        let inside = entered.clone();
        let _hold = statement.sql_killer().subscribe_kill(move |_| {
            inside.fetch_add(1, Ordering::SeqCst);
            let (lock_, wake) = &*held;
            let mut released = lock(lock_);
            let deadline = Instant::now() + TIMEOUT;
            while !*released && Instant::now() < deadline {
                released = wake
                    .wait_timeout(released, Duration::from_millis(10))
                    .unwrap()
                    .0;
            }
        });
        let killer_statement = statement.clone();
        let killer = Mutex::new(None);
        let outcome = run_partition(&statement, 100_000, None, || {
            *lock(&killer) = Some(std::thread::spawn(move || {
                killer_statement
                    .sql_killer()
                    .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
            }));
        });
        {
            let (lock_, wake) = &*released;
            *lock(lock_) = true;
            wake.notify_all();
        }
        lock(&killer).take().unwrap().join().unwrap();
        assert_eq!(entered.load(Ordering::SeqCst), 1);
        let error = outcome.error.expect("the killed run failed");
        let sql_error = crate::driver::DriverError::from(error).to_mysql_error();
        assert_eq!(sql_error.code, 1317, "{sql_error:?}");
    }
}

// BP's compile rejecting a stage (bp 0.2.0 returns the rejection from
// `compile`): here the window stage, after the repartition and sort stages
// ended normally (it is compiled only once the sort's output is there, and
// the sort ends only once the producer lease is finished). No step of the
// rejected stage is dispatched, and the run still joins every admitted step.
#[test]
fn a_rejected_stage_dispatches_nothing_and_the_run_still_joins() {
    const PAGES: usize = 3;
    let reads = |outcome: &Outcome| {
        let events = outcome.events.iter();
        events.filter(|(event, _)| *event == Event::Read).count()
    };
    let statement = crate::StatementMemory::default();
    let normal = run_partition(&statement, PAGES, None, || ());
    assert!(normal.error.is_none(), "{:?}", normal.error);
    assert_eq!(normal.rows, PAGES * PAGE_ROWS);
    assert_eq!(reads(&normal), PAGES + 1);

    let statement = crate::StatementMemory::default();
    let calls = Arc::new(Pass::default());
    let pipe = calls.clone();
    let rejected = run_partition_with(
        &statement,
        PAGES,
        None,
        |run| {
            run.reject_window = true;
            run.pipe = pipe as SharedPipeOp<TiForthTypes>;
        },
        || (),
    );
    let error = rejected.error.as_ref().expect("the rejected run failed");
    assert!(
        format!("{error:?}").contains("BP rejected the pipeline"),
        "{error:?}"
    );
    assert_eq!(reads(&rejected), PAGES + 1);
    // Nothing of the window stage ran: no pipe call, no page delivered.
    assert_eq!(calls.0.load(Ordering::SeqCst), 0);
    assert_eq!(rejected.rows, 0);
    // The producer still reached its join of every admitted step.
    let deadline = Instant::now() + TIMEOUT;
    while !rejected.joined.load(Ordering::SeqCst) {
        assert!(Instant::now() < deadline, "the rejected run never joined");
        std::thread::yield_now();
    }
}
