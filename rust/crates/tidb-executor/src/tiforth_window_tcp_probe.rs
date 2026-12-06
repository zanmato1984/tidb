//! Disposable TCP fixture. The client sends KILL QUERY on a second connection.
use arrow_array::RecordBatch;
use broken_pipeline::traits::arrow::{ArrowTypes, Batch};
use broken_pipeline::{BpResult, OpOutput, PipeOperator, SharedPipeOp, TaskContext, ThreadId};
use futures::channel::oneshot;
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;
use tidb_memory::Tracker;
use tidb_sqlkiller::SqlKiller;

type Output = BpResult<OpOutput<Batch>, ArrowTypes>;

#[derive(Default)]
struct Pages {
    input_sizes: Vec<usize>,
    output_sizes: Vec<usize>,
    inputs: Vec<Weak<RecordBatch>>,
    outputs: Vec<Weak<RecordBatch>>,
    yields: usize,
    yield_backs: usize,
}

#[derive(Default)]
struct Pause {
    retired: bool,
    resume: Option<oneshot::Sender<()>>,
}

pub struct Probe {
    connection: u64,
    name: &'static str,
    cancel: bool,
    parked: AtomicBool,
    writer_waited: AtomicBool,
    killer: Arc<SqlKiller>,
    account: Arc<Tracker>,
    session: Arc<Tracker>,
    pages: Mutex<Pages>,
    pause: Mutex<Pause>,
}

fn live(pages: &[Weak<RecordBatch>]) -> usize {
    pages.iter().filter(|page| page.strong_count() > 0).count()
}

impl Probe {
    pub(crate) fn new(statement: &crate::StatementMemory, name: &'static str) -> Option<Arc<Self>> {
        if std::env::var_os("TIFORTH_WINDOW_TCP_TRACE").is_none() {
            return None;
        }
        let killer = statement.sql_killer();
        Some(Arc::new(Self {
            connection: killer.conn_id.load(Ordering::Acquire),
            name,
            cancel: name == "JSON_ARRAYAGG"
                && std::env::var_os("TIFORTH_WINDOW_TCP_CANCEL").is_some(),
            parked: AtomicBool::new(false),
            writer_waited: AtomicBool::new(false),
            killer: Arc::clone(killer),
            account: Arc::clone(statement.stmt_tracker()),
            session: Arc::clone(statement.session_tracker()),
            pages: Mutex::default(),
            pause: Mutex::default(),
        }))
    }

    pub(crate) async fn after_yield(self: &Arc<Self>) {
        if !self.cancel || self.parked.swap(true, Ordering::AcqRel) {
            return;
        }
        let (resume, killed) = oneshot::channel();
        {
            let mut pause = self.pause.lock().unwrap();
            if pause.retired {
                return;
            }
            pause.resume = Some(resume);
        }
        let connection = self.connection;
        let witness = Arc::downgrade(self);
        let subscription = self.killer.subscribe_kill(move |error| {
            let error = error.to_sql_error();
            eprintln!("TIFORTH_TCP_KILL conn={connection} code={}", error.code);
            if let Some(witness) = witness.upgrade() {
                witness.unpark();
            }
        });
        {
            let pages = self.pages.lock().unwrap();
            eprintln!(
                "TIFORTH_TCP_YIELD {}",
                json!({"connection": connection, "operator": self.name,
                       "yield": pages.yields, "yield_back": pages.yield_backs,
                       "live_inputs": live(&pages.inputs), "live_outputs": live(&pages.outputs),
                       "outputs": pages.output_sizes,
                       "statement_bytes": self.account.bytes_consumed()})
            );
        }
        let _ = killed.await;
        drop(subscription);
    }

    pub(crate) fn disarm_on_stop(&self) {
        // The native signal can wake the held writer before its callback runs.
        // Once the hold starts, that callback or the timeout releases the task.
        if self.cancel && !self.writer_waited.load(Ordering::Acquire) {
            self.unpark();
        }
    }

    fn unpark(&self) {
        let mut pause = self.pause.lock().unwrap();
        pause.retired = true;
        if let Some(resume) = pause.resume.take() {
            let _ = resume.send(());
        }
    }

    // Hold the first fetch's native chunk before it reaches the wire writer.
    // Taking that page frees the outlet for the next page and the BP Yield.
    pub(crate) fn hold_first_fetch(
        &self,
        check: impl FnOnce() -> Result<(), crate::ExecError>,
    ) -> Result<(), crate::ExecError> {
        if self.cancel && !self.writer_waited.swap(true, Ordering::AcqRel) {
            eprintln!("TIFORTH_TCP_WRITER_WAIT conn={}", self.connection);
            let _ = self
                .killer
                .get_kill_event_chan()
                .recv_timeout(Duration::from_secs(45));
            if self.killer.handle_signal().is_none() {
                self.unpark();
                return Err(crate::ExecError::internal(
                    "TCP fixture timed out waiting for KILL QUERY",
                ));
            }
            return check();
        }
        Ok(())
    }

    pub(crate) fn closed(&self) {
        let pages = self.pages.lock().unwrap();
        eprintln!(
            "TIFORTH_TCP_CLOSE {}",
            json!({"connection": self.connection, "operator": self.name,
                   "inputs": pages.input_sizes, "outputs": pages.output_sizes,
                   "yield": pages.yields, "yield_back": pages.yield_backs,
                   "live_inputs": live(&pages.inputs), "live_outputs": live(&pages.outputs),
                   "statement_bytes": self.account.bytes_consumed(),
                   "session_bytes": self.session.bytes_consumed()})
        );
    }
}

thread_local! {
    static COMPILING: std::cell::RefCell<Option<Arc<Probe>>> = const { std::cell::RefCell::new(None) };
}

/// Compile the Window statement's push tasks with this probe attached. The
/// push driver is TiForth source; its host-test instrumentation
/// (TiForth experiments/host-parity/host-tests/tidb/instrumentation.patch)
/// reads [`compiling`] for each task, as the yield hook of this fixture.
pub(crate) fn compile_with<T>(probe: Option<&Arc<Probe>>, compile: impl FnOnce() -> T) -> T {
    let previous = COMPILING.with_borrow_mut(|slot| std::mem::replace(slot, probe.cloned()));
    let compiled = compile();
    COMPILING.with_borrow_mut(|slot| *slot = previous);
    compiled
}

/// The probe of the push tasks being compiled on this thread, if any.
#[allow(dead_code)] // only the instrumented TiForth push driver calls this
pub(crate) fn compiling() -> Option<Arc<Probe>> {
    COMPILING.with_borrow(|slot| slot.clone())
}

pub(crate) fn wrap(
    pipe: SharedPipeOp<ArrowTypes>,
    probe: Option<&Arc<Probe>>,
) -> SharedPipeOp<ArrowTypes> {
    match probe {
        Some(probe) => Arc::new(Observed {
            pipe,
            probe: probe.clone(),
        }),
        None => pipe,
    }
}

struct Observed {
    pipe: SharedPipeOp<ArrowTypes>,
    probe: Arc<Probe>,
}

impl Observed {
    fn output(&self, output: &OpOutput<Batch>) {
        let mut pages = self.probe.pages.lock().unwrap();
        match output {
            OpOutput::PipeEven(page)
            | OpOutput::SourcePipeHasMore(page)
            | OpOutput::Finished(Some(page)) => {
                pages.output_sizes.push(page.num_rows());
                pages.outputs.push(Arc::downgrade(page));
            }
            OpOutput::PipeYield => pages.yields += 1,
            OpOutput::PipeYieldBack => pages.yield_backs += 1,
            _ => (),
        }
    }
}

impl PipeOperator<ArrowTypes> for Observed {
    fn name(&self) -> &str {
        self.pipe.name()
    }
    fn has_drain(&self) -> bool {
        self.pipe.has_drain()
    }

    fn pipe(&self, ctx: &TaskContext<ArrowTypes>, task: ThreadId, input: Option<Batch>) -> Output {
        if let Some(input) = &input {
            let mut pages = self.probe.pages.lock().unwrap();
            pages.input_sizes.push(input.num_rows());
            pages.inputs.push(Arc::downgrade(input));
        }
        let output = self.pipe.pipe(ctx, task, input)?;
        self.output(&output);
        Ok(output)
    }

    fn drain(&self, ctx: &TaskContext<ArrowTypes>, task: ThreadId) -> Output {
        let output = self.pipe.drain(ctx, task)?;
        self.output(&output);
        Ok(output)
    }
}
