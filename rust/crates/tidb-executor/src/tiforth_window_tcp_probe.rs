//! Disposable TCP fixture. The client sends KILL QUERY on a second connection.
use arrow_array::RecordBatch;
use broken_pipeline::{BpResult, OpOutput, PipeOperator, SharedPipeOp, TaskContext, ThreadId};
use futures::channel::oneshot;
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;
use tidb_memory::Tracker;
use tidb_sqlkiller::SqlKiller;
use tiforth_operator::{Batch, TiForthTypes};

type Output = BpResult<OpOutput<Batch>, TiForthTypes>;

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
        let cancel =
            name == "JSON_ARRAYAGG" && std::env::var_os("TIFORTH_WINDOW_TCP_CANCEL").is_some();
        Some(Self::armed(statement, name, cancel))
    }

    /// Tests: a probe in the cancellation arm, whatever the environment.
    #[cfg(test)]
    pub(crate) fn cancelling(statement: &crate::StatementMemory) -> Arc<Self> {
        Self::armed(statement, "test", true)
    }

    /// Tests: the writer's hold has started.
    #[cfg(test)]
    pub(crate) fn writer_holds(&self) -> bool {
        self.writer_waited.load(Ordering::Acquire)
    }

    /// Tests: each Window output page's rows and whether it is still alive.
    #[cfg(test)]
    pub(crate) fn output_pages(&self) -> Vec<(usize, bool)> {
        let pages = self.pages.lock().unwrap();
        let alive = pages.outputs.iter().map(|page| page.strong_count() > 0);
        pages.output_sizes.iter().copied().zip(alive).collect()
    }

    fn armed(statement: &crate::StatementMemory, name: &'static str, cancel: bool) -> Arc<Self> {
        let killer = statement.sql_killer();
        Arc::new(Self {
            connection: killer.conn_id.load(Ordering::Acquire),
            name,
            cancel,
            parked: AtomicBool::new(false),
            writer_waited: AtomicBool::new(false),
            killer: Arc::clone(killer),
            account: Arc::clone(statement.stmt_tracker()),
            session: Arc::clone(statement.session_tracker()),
            pages: Mutex::default(),
            pause: Mutex::default(),
        })
    }

    /// Holds the task after its yield until KILL or the writer's stop.
    /// Returns whether it held: the statement is stopping then.
    pub(crate) async fn after_yield(self: &Arc<Self>) -> bool {
        if !self.cancel || self.parked.swap(true, Ordering::AcqRel) {
            return false;
        }
        let (resume, killed) = oneshot::channel();
        {
            let mut pause = self.pause.lock().unwrap();
            if pause.retired {
                return true;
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
        true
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

    // Hold the first fetch's taken pages before they are written to the
    // native chunk (`Run::write_next`): on an error they are dropped
    // unwritten, so the failed Next delivers no row. In the fixture's run
    // the KILL fails the take first and this never holds.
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

pub(crate) fn wrap(
    pipe: SharedPipeOp<TiForthTypes>,
    probe: Option<&Arc<Probe>>,
) -> SharedPipeOp<TiForthTypes> {
    match probe {
        Some(probe) => Arc::new(Observed {
            pipe,
            probe: probe.clone(),
            yielded: AtomicBool::new(false),
        }),
        None => pipe,
    }
}

struct Observed {
    pipe: SharedPipeOp<TiForthTypes>,
    probe: Arc<Probe>,
    // The last call yielded: the next one, the step the runner moves to the
    // run's I/O lane, first holds as the fixture's yield hook.
    yielded: AtomicBool,
}

impl Observed {
    // After the hold the statement is stopping: the task ends here without
    // resuming the Window, as the push driver's next check ended it.
    fn after_yield(&self) -> Result<(), arrow_schema::ArrowError> {
        if self.yielded.swap(false, Ordering::AcqRel)
            && futures::executor::block_on(self.probe.after_yield())
        {
            return Err(arrow_schema::ArrowError::ComputeError(
                "TiDB statement stopped".into(),
            ));
        }
        Ok(())
    }

    fn output(&self, output: &OpOutput<Batch>) {
        let mut pages = self.probe.pages.lock().unwrap();
        match output {
            OpOutput::PipeEven(page)
            | OpOutput::SourcePipeHasMore(page)
            | OpOutput::Finished(Some(page)) => {
                pages.output_sizes.push(page.len());
                pages.outputs.push(Arc::downgrade(page.page().dense_part()));
            }
            OpOutput::PipeYield => {
                pages.yields += 1;
                self.yielded.store(true, Ordering::Release);
            }
            OpOutput::PipeYieldBack => pages.yield_backs += 1,
            _ => (),
        }
    }
}

impl PipeOperator<TiForthTypes> for Observed {
    fn name(&self) -> &str {
        self.pipe.name()
    }
    fn has_drain(&self) -> bool {
        self.pipe.has_drain()
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        input: Option<Batch>,
    ) -> Output {
        self.after_yield()?;
        if let Some(input) = &input {
            let mut pages = self.probe.pages.lock().unwrap();
            pages.input_sizes.push(input.len());
            pages.inputs.push(Arc::downgrade(input.page().dense_part()));
        }
        let output = self.pipe.pipe(ctx, task, input)?;
        self.output(&output);
        Ok(output)
    }

    fn drain(&self, ctx: &TaskContext<TiForthTypes>, task: ThreadId) -> Output {
        self.after_yield()?;
        let output = self.pipe.drain(ctx, task)?;
        self.output(&output);
        Ok(output)
    }
}
