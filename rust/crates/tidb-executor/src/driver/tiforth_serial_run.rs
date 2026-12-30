//! A run of one task on the thread that calls the executor's Next, as a
//! native serial executor runs.
//!
//! The run asks for a page of its native input by returning, and this thread
//! then calls the child's Next. So a read happens only inside the Next that
//! needs it, on the thread the child's native parent would call from: a
//! session, a Shuffle worker, an Apply worker or a thread of the pool. No
//! other thread runs a step or holds a page.

use super::*;
use std::ops::Range;
use std::task::{Context, Wake, Waker};
use tiforth_operator::batch_rows::host_rows;
use tiforth_pipeline::push::{Breaker, PushRun, Turn};
use tiforth_types::HostPage;

#[cfg(test)]
#[path = "tiforth_serial_run_tests.rs"]
mod tests;

pub(in crate::driver::physical_builder) struct SerialRun {
    name: &'static str,
    statement: crate::StatementMemory,
    // Kept for all openings, which give it new operators.
    run: Option<PushRun<TiForthTypes>>,
    // This opening's, for a result page whose rows are written out.
    memory: Option<HostMemory>,
    // A result page some of whose rows no Next has taken, and the first of
    // those.
    rest: Option<(ResultPage, usize)>,
    // How this opening's result ended: each Next after an error fails with it.
    end: Option<Result<(), ExecError>>,
}

/// A page of the result: its columns, and the rows of those the host kept.
#[derive(Clone)]
pub(in crate::driver::physical_builder) struct ResultPage {
    pub(in crate::driver::physical_builder) columns: Arc<RecordBatch>,
    pub(in crate::driver::physical_builder) host: HostPage,
}

/// Why a run stops before the end of its result.
enum Failure {
    /// The child's error.
    Read(ExecError),
    Run(ArrowError),
}

impl From<ArrowError> for Failure {
    fn from(error: ArrowError) -> Self {
        Self::Run(error)
    }
}

impl SerialRun {
    pub(in crate::driver::physical_builder) fn new(
        name: &'static str,
        statement: &crate::StatementMemory,
    ) -> Self {
        Self {
            name,
            statement: statement.clone(),
            run: None,
            memory: None,
            rest: None,
            end: None,
        }
    }

    /// Opens the run with this opening's operators: `breakers`, the first of
    /// which reads the native input and each other one the result of the one
    /// before it, and `pipes`, which read the last one's; without a breaker
    /// they read the native input. Nothing runs before the first Next.
    pub(in crate::driver::physical_builder) fn open(
        &mut self,
        breakers: Vec<Breaker<TiForthTypes>>,
        pipes: Vec<SharedPipeOp<TiForthTypes>>,
        memory: HostMemory,
    ) {
        self.close();
        match &mut self.run {
            Some(run) => run.reopen(breakers, pipes),
            None => self.run = Some(PushRun::new(self.name, (), 1, breakers, pipes)),
        }
        self.memory = Some(memory);
    }

    /// Drops this opening's operators and pages.
    pub(in crate::driver::physical_builder) fn close(&mut self) {
        if let Some(run) = &mut self.run {
            run.close();
        }
        self.memory = None;
        self.rest = None;
        self.end = None;
    }

    /// The next rows of the result, at most `rows` (at least one), all of
    /// one page. `read` calls the child's Next. `failed`: what the statement
    /// reports for a failure of the run.
    ///
    /// A panic of an operator is such a failure: `PushRun` catches it, drops
    /// the operators and pages, and each later Next fails too. A panic of
    /// the child unwinds through `read` to the caller, as through a native
    /// executor, and the run holds its pages until it is closed.
    pub(in crate::driver::physical_builder) fn take(
        &mut self,
        rows: usize,
        mut read: impl FnMut() -> Result<Option<Arc<RecordBatch>>, ExecError>,
        failed: impl FnOnce(ArrowError) -> ExecError,
    ) -> Result<Option<(Arc<RecordBatch>, Range<usize>)>, ExecError> {
        let read = || Ok(read()?.map(Batch::all));
        let taken = self.take_page(rows, read, failed)?;
        Ok(taken.map(|(page, rows)| (page.columns, rows)))
    }

    /// [`Self::take`] for an input whose pages carry rows the host kept.
    pub(in crate::driver::physical_builder) fn take_page(
        &mut self,
        rows: usize,
        read: impl FnMut() -> Result<Option<Batch>, ExecError>,
        failed: impl FnOnce(ArrowError) -> ExecError,
    ) -> Result<Option<(ResultPage, Range<usize>)>, ExecError> {
        self.take_page_beside(rows, read, || false, failed)
    }

    /// [`Self::take_page`] of a run whose operators ask for native work that
    /// this thread does, such as a run of an Apply's inner side: `work` does
    /// what they wait for, between two turns, and says whether there was any.
    pub(in crate::driver::physical_builder) fn take_page_beside(
        &mut self,
        rows: usize,
        read: impl FnMut() -> Result<Option<Batch>, ExecError>,
        work: impl FnMut() -> bool,
        failed: impl FnOnce(ArrowError) -> ExecError,
    ) -> Result<Option<(ResultPage, Range<usize>)>, ExecError> {
        let (page, start) = match self.rest.take() {
            Some(rest) => rest,
            None => {
                if let Some(end) = &self.end {
                    return end.clone().map(|()| None);
                }
                match self.next_page(read, work) {
                    Ok(Some(page)) => (page, 0),
                    ended => {
                        self.close();
                        let end = match ended {
                            Ok(_) => Ok(()),
                            // A KILL fails the read it interrupts.
                            Err(Failure::Read(error)) => Err(match self.statement.check() {
                                Err(stop) => ExecError::Mysql(stop.to_mysql_error()),
                                Ok(()) => error,
                            }),
                            Err(Failure::Run(error)) => Err(failed(error)),
                        };
                        self.end = Some(end.clone());
                        return end.map(|()| None);
                    }
                }
            }
        };
        let total = page.columns.num_rows();
        let end = start + rows.max(1).min(total - start);
        if end < total {
            self.rest = Some((page.clone(), end));
        }
        Ok(Some((page, start..end)))
    }

    /// The next page of the result that has rows.
    fn next_page(
        &mut self,
        mut read: impl FnMut() -> Result<Option<Batch>, ExecError>,
        mut work: impl FnMut() -> bool,
    ) -> Result<Option<ResultPage>, Failure> {
        let (Some(run), Some(memory)) = (&mut self.run, &self.memory) else {
            return Err(ArrowError::ComputeError("a TiForth run is not open".into()).into());
        };
        let statement = &self.statement;
        loop {
            match run.turn(|| check(statement).map(|()| true))? {
                Turn::NeedsInput => {
                    let page = read().map_err(Failure::Read)?;
                    let last = page.is_none();
                    run.push(page, last)?;
                }
                // An operator raises the error behind a page's rows at the
                // next turn. The run drops a page that only carries one
                // (`Batch::only_carries_error`); any other without rows is no
                // delivery either.
                Turn::Output(batch) if batch.is_empty() => {}
                Turn::Output(batch) => {
                    let columns = materialize(&batch, memory)?;
                    let host = host_rows(&batch, memory)?;
                    return Ok(Some(ResultPage { columns, host }));
                }
                Turn::Finished => return Ok(None),
                Turn::Yielded => {}
                Turn::Waiting if work() => {}
                Turn::Waiting => wait_outside(run, statement)?,
            }
        }
    }
}

/// Fails once the statement is stopped.
fn check(statement: &crate::StatementMemory) -> Result<(), ArrowError> {
    statement
        .check()
        .map_err(|stop| ArrowError::ComputeError(stop.to_mysql_error().to_string()))
}

/// Waits until `run` can go on: for a spill file, or for the lock of a
/// GET_LOCK. A KILL ends the wait.
fn wait_outside(
    run: &PushRun<TiForthTypes>,
    statement: &crate::StatementMemory,
) -> Result<(), ArrowError> {
    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let killed = waker.clone();
    let _killed = statement
        .sql_killer()
        .subscribe_kill(move |_| killed.wake_by_ref());
    let mut cx = Context::from_waker(&waker);
    // Each wake after the poll or the check ends the park, or keeps the next
    // one from blocking.
    while run.poll_resumed(&mut cx).is_pending() {
        check(statement)?;
        std::thread::park();
    }
    Ok(())
}
