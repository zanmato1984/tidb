//! Test observer on the actual bound Window pipe in the disposable host.
use arrow_array::RecordBatch;
use broken_pipeline::traits::arrow::{ArrowTypes, Batch};
use broken_pipeline::{BpResult, OpOutput, PipeOperator, SharedPipeOp, TaskContext, ThreadId};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex, Weak};
use tidb_memory::Tracker;
use tidb_sqlkiller::{KillSignal, SqlKiller};

type Output = BpResult<OpOutput<Batch>, ArrowTypes>;

#[derive(Default)]
struct Events {
    account: Option<Arc<Tracker>>,
    charged_at_partition_stop: Option<i64>,
    operator: Option<String>,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    input_owners: Vec<Weak<RecordBatch>>,
    output_owners: Vec<Weak<RecordBatch>>,
    yields: usize,
    yield_backs: usize,
    charged_at_first_yield: Option<i64>,
    live_input_pages_at_first_yield: Option<usize>,
    result_field: Option<Value>,
    drain: usize,
}

pub struct Probe {
    session: Arc<Tracker>,
    cancel: bool,
    events: Mutex<Events>,
}

static ACTIVE: Mutex<Option<Arc<Probe>>> = Mutex::new(None);

pub struct Scope(Arc<Probe>);

pub fn begin(memory: &crate::SessionMemory, cancel: bool) -> Scope {
    let probe = Arc::new(Probe {
        session: Arc::clone(memory.session_tracker()),
        cancel,
        events: Mutex::default(),
    });
    assert!(ACTIVE.lock().unwrap().replace(probe.clone()).is_none());
    Scope(probe)
}

fn live(owners: &[Weak<RecordBatch>]) -> usize {
    owners
        .iter()
        .filter(|owner| owner.strong_count() > 0)
        .count()
}

impl Scope {
    pub fn snapshot(&self) -> Value {
        let events = self.0.events.lock().unwrap();
        let mut snapshot = json!({
            "operator": events.operator,
            "charged_at_partition_stop": events.charged_at_partition_stop,
            "inputs": events.inputs,
            "outputs": events.outputs,
            "live_inputs": live(&events.input_owners),
            "live_outputs": live(&events.output_owners),
            "live_input_pages_at_first_yield": events.live_input_pages_at_first_yield,
            "yield": events.yields,
            "yield_back": events.yield_backs,
            "charged_at_first_yield": events.charged_at_first_yield,
            "drain_callbacks": events.drain,
            "result_field": events.result_field,
            "statement_bytes": events.account.as_ref().map(|tracker| tracker.bytes_consumed()),
            "statement_peak": events.account.as_ref().map(|tracker| tracker.max_consumed()),
        });
        // Only the partition-window fixture records its sort-stop charge; the
        // plain window fixture's receipt keeps its own fields.
        if !partition_fixture() {
            snapshot.as_object_mut().unwrap().remove("charged_at_partition_stop");
        }
        snapshot
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE.lock().unwrap().take();
    }
}

struct Observed {
    pipe: SharedPipeOp<ArrowTypes>,
    probe: Arc<Probe>,
    killer: Arc<SqlKiller>,
}

pub(crate) fn wrap(
    pipe: SharedPipeOp<ArrowTypes>,
    statement: &crate::StatementMemory,
) -> SharedPipeOp<ArrowTypes> {
    let active = ACTIVE.lock().unwrap().clone();
    let Some(probe) =
        active.filter(|probe| Arc::ptr_eq(&probe.session, statement.session_tracker()))
    else {
        return pipe;
    };
    let account = Arc::clone(statement.stmt_tracker());
    {
        let mut events = probe.events.lock().unwrap();
        assert!(events.account.replace(account).is_none());
        events.operator = Some(pipe.name().to_owned());
    }
    Arc::new(Observed {
        pipe,
        probe,
        killer: Arc::clone(statement.sql_killer()),
    })
}

impl Observed {
    fn observe(&self, output: &OpOutput<Batch>) {
        let mut events = self.probe.events.lock().unwrap();
        match output {
            OpOutput::PipeYield => {
                events.yields += 1;
                if events.yields == 1 {
                    events.charged_at_first_yield = events
                        .account
                        .as_ref()
                        .map(|tracker| tracker.bytes_consumed());
                    events.live_input_pages_at_first_yield = Some(live(&events.input_owners));
                    drop(events);
                    if self.probe.cancel {
                        self.killer.send_kill_signal(KillSignal::QueryInterrupted);
                    }
                }
            }
            OpOutput::PipeYieldBack => events.yield_backs += 1,
            OpOutput::PipeEven(page)
            | OpOutput::SourcePipeHasMore(page)
            | OpOutput::Finished(Some(page)) => {
                events.outputs.push(page.num_rows());
                events.output_owners.push(Arc::downgrade(page));
                events.result_field.get_or_insert_with(|| {
                    let schema = page.schema_ref();
                    let field = schema.fields().last().unwrap();
                    let metadata: std::collections::BTreeMap<_, _> =
                        field.metadata().iter().collect();
                    json!({"type":field.data_type().to_string(), "nullable":field.is_nullable(),
                           "metadata":metadata})
                });
            }
            _ => (),
        }
    }
}

impl PipeOperator<ArrowTypes> for Observed {
    fn name(&self) -> &str {
        self.pipe.name()
    }

    fn pipe(&self, ctx: &TaskContext<ArrowTypes>, task: ThreadId, input: Option<Batch>) -> Output {
        if let Some(page) = &input {
            let mut events = self.probe.events.lock().unwrap();
            events.inputs.push(page.num_rows());
            events.input_owners.push(Arc::downgrade(page));
        }
        if std::env::var("TIFORTH_PARTITION_WINDOW_TRACE").as_deref() == Ok("on") {
            eprintln!("TiForth Partition Window pipe_callback task={task} worker={:?}",
                      std::thread::current().id());
        }
        let output = self.pipe.pipe(ctx, task, input)?;
        self.observe(&output);
        Ok(output)
    }

    fn has_drain(&self) -> bool {
        self.pipe.has_drain()
    }

    fn drain(&self, ctx: &TaskContext<ArrowTypes>, task: ThreadId) -> Output {
        self.probe.events.lock().unwrap().drain += 1;
        let output = self.pipe.drain(ctx, task)?;
        self.observe(&output);
        Ok(output)
    }
}

/// The partition-window fixture selects its observations with this switch.
fn partition_fixture() -> bool {
    std::env::var("TIFORTH_PARTITION_WINDOW_TRACE").as_deref() == Ok("on")
}

/// Interrupt the original SQL statement just after a real sort input accepts.
/// Only the harness's selected cancellation arm is subscribed here.
pub(crate) fn stop_partition(statement: &crate::StatementMemory) -> bool {
    if !partition_fixture() {
        return false;
    }
    let probe = ACTIVE.lock().unwrap().clone();
    let Some(probe) = probe.filter(|probe| {
        probe.cancel && Arc::ptr_eq(&probe.session, statement.session_tracker())
    }) else {
        return false;
    };
    {
        let mut events = probe.events.lock().unwrap();
        if events.charged_at_partition_stop.is_some() {
            return false;
        }
        events.charged_at_partition_stop = Some(statement.stmt_tracker().bytes_consumed());
    }
    statement.sql_killer().send_kill_signal(KillSignal::QueryInterrupted);
    true
}
