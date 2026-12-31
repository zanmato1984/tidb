//! A run of one task waits, reads and fails on the thread that takes its
//! rows.
use super::*;
use broken_pipeline::SharedResumer;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::time::Duration;
use tidb_sqlkiller::KillSignal;
use tiforth_types::DeferredError;

/// Holds each page until the test resumes what it sends.
struct Held {
    waits: mpsc::Sender<SharedResumer>,
    page: Mutex<Option<Batch>>,
}

impl PipeOperator<TiForthTypes> for Held {
    fn name(&self) -> &str {
        "held"
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        _: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let mut page = self.page.lock().unwrap();
        if input.is_some() {
            *page = input;
            let resumer = ctx.make_resumer()?;
            self.waits.send(resumer.clone()).unwrap();
            return Ok(OpOutput::Blocked(resumer));
        }
        Ok(OpOutput::PipeEven(page.take().expect("a held page")))
    }
}

fn page(values: Vec<i64>) -> Arc<RecordBatch> {
    let column: ArrayRef = Arc::new(Int64Array::from(values));
    Arc::new(RecordBatch::try_from_iter([("a", column)]).unwrap())
}

/// Hands on `before`, the rows before one that fails, with the error behind
/// them, and raises it when it is called again.
struct Fails {
    before: Vec<i64>,
    error: DeferredError,
}

impl PipeOperator<TiForthTypes> for Fails {
    fn name(&self) -> &str {
        "fails"
    }

    fn pipe(
        &self,
        _: &TaskContext<TiForthTypes>,
        _: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        input.ok_or_else(|| self.error.take())?;
        let before = Batch::all(page(self.before.clone()));
        let before = before.with_deferred_error(Some(self.error.clone()));
        Ok(OpOutput::SourcePipeHasMore(before))
    }
}

/// Panics at its first page.
struct Panics;

impl PipeOperator<TiForthTypes> for Panics {
    fn name(&self) -> &str {
        "panics"
    }

    fn pipe(
        &self,
        _: &TaskContext<TiForthTypes>,
        _: ThreadId,
        _: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        panic!("a step");
    }
}

struct Test {
    statement: crate::StatementMemory,
    run: SerialRun,
}

impl Test {
    fn open(pipes: Vec<SharedPipeOp<TiForthTypes>>) -> Self {
        let statement = crate::StatementMemory::default();
        let run = SerialRun::new("test", &statement);
        let mut test = Self { statement, run };
        test.reopen(pipes);
        test
    }

    fn reopen(&mut self, pipes: Vec<SharedPipeOp<TiForthTypes>>) {
        let memory = tidb_tiforth_statement::bind_page(&self.statement).unwrap();
        self.run.open(Vec::new(), pipes, memory);
    }

    /// With a pipe that holds each page until what the receiver gets is
    /// resumed.
    fn held() -> (Self, mpsc::Receiver<SharedResumer>) {
        let (waits, waiting) = mpsc::channel();
        let page = Mutex::default();
        (Self::open(vec![Arc::new(Held { waits, page })]), waiting)
    }

    /// The next rows, at most `rows`, of the pages `input` reads, or the
    /// MySQL code of the error.
    fn take(
        &mut self,
        rows: usize,
        mut input: impl FnMut() -> Result<Option<Vec<i64>>, ExecError>,
    ) -> Result<Option<Vec<i64>>, u16> {
        let read = || Ok(input()?.map(page));
        let failed = |error| run_error(&self.statement, error);
        let taken = self.run.take(rows, read, failed).map_err(|error| {
            let error = crate::driver::DriverError::from(error);
            error.to_mysql_error().code
        })?;
        Ok(taken.map(|(page, rows)| {
            let column: &Int64Array = page.column(0).as_any().downcast_ref().unwrap();
            column.values()[rows].to_vec()
        }))
    }
}

#[test]
fn another_thread_ends_a_wait() {
    let (mut test, waiting) = Test::held();
    let resume = std::thread::spawn(move || waiting.iter().for_each(|held| held.resume()));
    let mut pages = (0..1000).map(|value| vec![value]);
    for value in 0..1000 {
        assert_eq!(test.take(1, || Ok(pages.next())), Ok(Some(vec![value])));
    }
    assert_eq!(test.take(1, || Ok(pages.next())), Ok(None));
    drop(test);
    resume.join().unwrap();
}

/// The thread does the work that an operator waits for, between two turns.
#[test]
fn the_thread_does_the_work_that_the_run_waits_for() {
    let (mut test, waiting) = Test::held();
    let (mut pages, mut worked) = ([vec![1], vec![2]].into_iter(), 0);
    let mut take = |test: &mut Test| {
        let read = || Ok(pages.next().map(|values| Batch::all(page(values))));
        let work = || {
            worked += 1;
            waiting.try_recv().map(|held| held.resume()).is_ok()
        };
        let failed = |error| run_error(&test.statement, error);
        let taken = test.run.take_page_beside(32, read, work, failed).unwrap();
        taken.map(|(page, rows)| (page.columns.num_rows(), rows))
    };
    for _ in 0..2 {
        assert_eq!(take(&mut test), Some((1, 0..1)));
    }
    assert_eq!(take(&mut test), None);
    assert_eq!(worked, 2);
}

#[test]
fn a_kill_ends_a_wait() {
    let (mut test, waiting) = Test::held();
    let killer = test.statement.sql_killer().clone();
    let kill = std::thread::spawn(move || {
        let held = waiting.recv().unwrap();
        // The other thread most likely waits by then.
        std::thread::sleep(Duration::from_millis(20));
        killer.send_kill_signal(KillSignal::QueryInterrupted);
        held
    });
    assert_eq!(test.take(1, || Ok(Some(vec![1]))), Err(1317));
    kill.join().unwrap().resume();
    assert_eq!(test.take(1, || panic!("a read after the KILL")), Err(1317));
    drop(test.run);
    assert_eq!(test.statement.bytes_consumed(), 0);
}

#[test]
fn a_page_is_taken_in_parts_before_the_next_read() {
    let mut test = Test::open(vec![]);
    let mut pages = [vec![1, 2, 3, 4, 5], vec![], vec![6]].into_iter();
    let mut reads = 0;
    let mut taken = vec![];
    loop {
        let rows = test.take(2, || {
            reads += 1;
            Ok(pages.next())
        });
        match rows.unwrap() {
            Some(rows) => taken.push((rows, reads)),
            None => break,
        }
    }
    assert_eq!(
        taken,
        [(vec![1, 2], 1), (vec![3, 4], 1), (vec![5], 1), (vec![6], 3)]
    );
    assert_eq!(test.take(2, || panic!("a read after the end")), Ok(None));
}

#[test]
fn a_failed_read_ends_the_run() {
    let mut test = Test::open(vec![]);
    let lost = || {
        Err(ExecError::Mysql(tidb_terror::MysqlError::sql_error(
            1205, "lost",
        )))
    };
    assert_eq!(test.take(1, lost), Err(1205));
    assert_eq!(test.take(1, || panic!("a read after the error")), Err(1205));
}

#[test]
fn an_error_behind_a_page_comes_before_the_next_read() {
    for before in [vec![1, 2], vec![]] {
        let error = DeferredError::new(ArrowError::ComputeError("a row".into()));
        let pipe = Fails {
            before: before.clone(),
            error,
        };
        let mut test = Test::open(vec![Arc::new(pipe)]);
        let mut pages = [vec![1, 2, 3]].into_iter();
        let mut input = || Ok(Some(pages.next().expect("a read past the error")));
        if !before.is_empty() {
            assert_eq!(test.take(32, &mut input), Ok(Some(before)));
        }
        assert_eq!(test.take(32, &mut input), Err(1105));
        assert_eq!(test.take(32, &mut input), Err(1105));
    }
}

/// A panic of an operator fails this statement alone: nothing unwinds into
/// the thread, and the run opens again.
#[test]
fn an_operators_panic_is_an_error_of_the_statement() {
    let pipe = Arc::new(Panics);
    let held = Arc::downgrade(&pipe);
    let mut test = Test::open(vec![pipe]);
    assert_eq!(test.take(1, || Ok(Some(vec![1]))), Err(1105));
    assert_eq!(test.take(1, || panic!("a read after the error")), Err(1105));
    assert!(
        held.upgrade().is_none(),
        "the failed run holds its operator"
    );
    assert_eq!(test.statement.bytes_consumed(), 0);
    test.reopen(vec![]);
    assert_eq!(test.take(1, || Ok(Some(vec![2]))), Ok(Some(vec![2])));
}

/// The child's panic is its caller's, as below a native executor. A Close
/// then frees what the run holds.
#[test]
fn a_childs_panic_unwinds_to_the_caller() {
    let (mut test, waiting) = Test::held();
    let next = AssertUnwindSafe(|| test.take(1, || panic!("the child")));
    let panic = catch_unwind(next).unwrap_err();
    assert_eq!(panic.downcast_ref(), Some(&"the child"));
    test.run.close();
    assert!(waiting.recv().is_err(), "the closed run holds its operator");
    assert_eq!(test.statement.bytes_consumed(), 0);
    test.reopen(vec![]);
    assert_eq!(test.take(1, || Ok(Some(vec![2]))), Ok(Some(vec![2])));
}
