//! An IndexJoin as the core's lookup join (`tiforth_sql_lookup.rs`): it
//! finishes over and under every other operator on one CPU worker, a join that
//! ends early ends its inner side first, and rows, errors and warnings keep
//! the order of the outer rows.
use super::tiforth_segments::{INNER_READERS, SIDE_INPUT};
use super::tiforth_sql_projection::tiforth_sql_push::tests::executor_thread_rules;
use super::*;
use crate::ExecError;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tidb_executor_join::index_lookup::{
    IndexJoinInnerWorker, IndexJoinProbes, IndexJoinReaderBuilder,
};

const TIMEOUT: Duration = Duration::from_secs(20);

/// What a test does in each lookup, which it knows by its first key.
type Hook = Arc<dyn Fn(&str) -> Result<(), ExecError> + Send + Sync>;

/// What a test does before each read of a lookup, which hands up one row then:
/// the first key of the lookup, and its reads counted from 1.
type ReadHook = Arc<dyn Fn(&str, usize) -> Result<(), ExecError> + Send + Sync>;

/// The lookups of the TiForth joins that this thread builds while it lives.
struct Lookups(Arc<Seen>);

#[derive(Default)]
struct Seen {
    /// The lookups whose reader lives.
    open: AtomicUsize,
    /// Those that were read and are gone without a Close.
    unclosed: AtomicUsize,
}

#[derive(Clone)]
struct Watch {
    hook: Hook,
    reads: Option<ReadHook>,
    seen: Arc<Seen>,
}

struct Readers {
    inner: Arc<dyn IndexJoinReaderBuilder>,
    watch: Watch,
}

struct Worker {
    inner: Box<dyn IndexJoinInnerWorker>,
    watch: Watch,
}

struct Reader {
    inner: Box<dyn Executor>,
    seen: Arc<Seen>,
    to_close: bool,
}

impl Lookups {
    fn watch(hook: Hook) -> Self {
        Self::watch_with(hook, None)
    }

    fn watch_reads(reads: ReadHook) -> Self {
        Self::watch_with(Arc::new(|_| Ok(())), Some(reads))
    }

    fn watch_with(hook: Hook, reads: Option<ReadHook>) -> Self {
        let seen = Arc::<Seen>::default();
        let watch = Watch {
            hook,
            reads,
            seen: seen.clone(),
        };
        INNER_READERS.set(Some(Box::new(move |inner| {
            let watch = watch.clone();
            Arc::new(Readers { inner, watch })
        })));
        Self(seen)
    }

    fn open(&self) -> usize {
        self.0.open.load(SeqCst)
    }

    fn unclosed(&self) -> usize {
        self.0.unclosed.load(SeqCst)
    }
}

impl Drop for Lookups {
    fn drop(&mut self) {
        INNER_READERS.set(None);
    }
}

impl IndexJoinReaderBuilder for Readers {
    fn ret_field_types(&self) -> &[FieldType] {
        self.inner.ret_field_types()
    }

    fn worker(self: Arc<Self>) -> Box<dyn IndexJoinInnerWorker> {
        Box::new(Worker {
            inner: self.inner.clone().worker(),
            watch: self.watch.clone(),
        })
    }
}

impl IndexJoinInnerWorker for Worker {
    fn build_executor_for_index_join(
        &mut self,
        probes: IndexJoinProbes,
    ) -> Result<Box<dyn Executor>, ExecError> {
        let first = probes.keys.first().and_then(|key| key.first()).map(text);
        let first = first.unwrap_or_default();
        let mut inner = self.inner.build_executor_for_index_join(probes)?;
        if let Some(reads) = self.watch.reads.clone() {
            let first = first.clone();
            inner = Box::new(ByRow {
                inner,
                hook: Arc::new(move |read| reads(&first, read)),
                reads: 0,
                held: None,
            });
        }
        let reader = Reader {
            inner,
            seen: self.watch.seen.clone(),
            to_close: false,
        };
        reader.seen.open.fetch_add(1, SeqCst);
        (self.watch.hook)(&first)?;
        Ok(Box::new(reader))
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.seen.open.fetch_sub(1, SeqCst);
        self.seen
            .unclosed
            .fetch_add(usize::from(self.to_close), SeqCst);
    }
}

impl Executor for Reader {
    fn open(&mut self) -> Result<(), ExecError> {
        self.inner.open()
    }

    fn next(&mut self, chunk: &mut Chunk) -> Result<(), ExecError> {
        self.to_close = true;
        self.inner.next(chunk)
    }

    fn close(&mut self) -> Result<(), ExecError> {
        self.to_close = false;
        self.inner.close()
    }

    fn schema(&self) -> &Schema {
        self.inner.schema()
    }

    fn ret_field_types(&self) -> &[FieldType] {
        self.inner.ret_field_types()
    }

    fn init_cap(&self) -> usize {
        self.inner.init_cap()
    }

    fn max_chunk_size(&self) -> usize {
        self.inner.max_chunk_size()
    }

    fn new_chunk(&self) -> Chunk {
        self.inner.new_chunk()
    }
}

struct Outcome {
    rows: Vec<String>,
    error: Option<String>,
    warnings: Vec<String>,
    /// The index joins that TiForth ran.
    joins: usize,
}

/// `sql` read to its end or its error, with the TiForth switch `on`.
fn run(fixture: &Fixture, sql: &str, tune: Tune, on: bool) -> Outcome {
    run_in(fixture, sql, fixture.ctx(tune, Fixture::memory(on)))
}

fn run_in(fixture: &Fixture, sql: &str, ctx: crate::StmtContext) -> Outcome {
    let ((rows, error), routes) = tiforth_routes::capture::rows(|| {
        let mut executor = fixture.build(sql, &ctx);
        let types: Vec<_> = executor.ret_field_types().to_vec();
        let (mut rows, mut error) = (Vec::new(), None);
        executor.open().unwrap();
        loop {
            let mut chunk = executor.new_chunk();
            if let Err(failed) = executor.next(&mut chunk) {
                error = Some(format!("{failed:?}"));
                break;
            }
            if chunk.num_rows() == 0 {
                break;
            }
            for i in 0..chunk.num_rows() {
                let row = chunk.get_row(i).get_datum_row(&types);
                rows.push(row.iter().map(text).collect::<Vec<_>>().join(" "));
            }
        }
        let closed = executor.close();
        assert!(closed.is_ok() || error.is_some(), "{sql}: {closed:?}");
        (rows, error)
    });
    let warnings = ctx.take_warnings();
    let warnings = warnings.iter().map(|warning| format!("{warning:?}"));
    let warnings = warnings.collect();
    ctx.statement_memory().finish_statement();
    let joins = |row: &&tiforth_routes::Row| {
        row.engine == "tiforth" && matches!(row.operator.as_str(), "IndexJoin" | "IndexHashJoin")
    };
    Outcome {
        rows,
        error,
        warnings,
        joins: routes.iter().filter(joins).count(),
    }
}

/// `(name, sql, the index joins in it)`.
const NESTED: &[(&str, &str, usize)] = &[
    (
        "apply_in_apply",
        "SELECT t.a, (SELECT /*+ NO_DECORRELATE() */ SUM(s.v + (SELECT /*+ NO_DECORRELATE() */ COUNT(*) FROM o WHERE o.k = s.k AND o.id > t.a)) FROM s WHERE s.k = t.b) AS x FROM t ORDER BY t.a",
        0,
    ),
    (
        "index_join_in_apply",
        "SELECT t.a, (SELECT /*+ NO_DECORRELATE(), INL_JOIN(s) */ SUM(s.v) FROM t t2 JOIN s ON t2.b = s.k WHERE s.v + s.w > t.a * 10) AS x FROM t ORDER BY t.a",
        1,
    ),
    (
        "aggregate_in_apply",
        "SELECT t.a, (SELECT /*+ NO_DECORRELATE() */ SUM(y.c) FROM (SELECT /*+ HASH_AGG() */ k, COUNT(*) AS c FROM o WHERE o.id > t.a GROUP BY k) y) AS x FROM t ORDER BY t.a",
        0,
    ),
    (
        "hash_join_in_apply",
        "SELECT t.a, (SELECT /*+ NO_DECORRELATE(), HASH_JOIN(s, o) */ COUNT(*) FROM s JOIN o ON s.k = o.k WHERE o.id + s.id > t.a * 3) AS x FROM t ORDER BY t.a",
        0,
    ),
    (
        "sort_in_apply",
        "SELECT t.a, (SELECT /*+ NO_DECORRELATE() */ o.id FROM o WHERE o.k = t.b AND o.id + 1 > t.a ORDER BY o.id + o.k DESC LIMIT 1) AS x FROM t ORDER BY t.a",
        0,
    ),
    (
        "aggregate_in_index_join",
        "SELECT /*+ INL_JOIN(x) */ t.a, x.c FROM t JOIN (SELECT k, COUNT(v + w) AS c FROM s GROUP BY k) x ON t.b = x.k",
        1,
    ),
    (
        "hash_join_in_index_join",
        "SELECT /*+ INL_JOIN(x) */ t.a, x.vo FROM t JOIN (SELECT /*+ HASH_JOIN(s, o) */ s.id, s.v + o.id AS vo FROM s JOIN o ON s.k = o.k WHERE o.id < 40) x ON t.a = x.id",
        1,
    ),
    (
        "index_join_over_index_join",
        "SELECT /*+ INL_JOIN(s), INL_JOIN(o), LEADING(t, s, o) */ t.a, s.v, o.k FROM t JOIN s ON t.b = s.k JOIN o ON s.id = o.id",
        2,
    ),
    // The LIMIT closes the join while it looks further rows up.
    (
        "limit_over_index_join_in_apply",
        "SELECT t.a, (SELECT /*+ NO_DECORRELATE(), INL_JOIN(s) */ s.v FROM t t2 JOIN s ON t2.b = s.k WHERE t2.a + s.v > t.a LIMIT 1) AS x FROM t ORDER BY t.a",
        1,
    ),
];

/// The inner side always finishes while the outer one waits, however the two
/// are nested: with one inner worker, on one CPU worker and one I/O lane.
#[test]
fn nested_index_joins_finish_on_one_worker() {
    executor_thread_rules::with_public_workers(
        module_path!(),
        "nested_index_joins_finish_on_one_worker",
        1,
        || {
            let fixture = Fixture::new();
            for &(name, sql, joins) in NESTED {
                for concurrency in [1.0, 5.0] {
                    let tune = Tune {
                        batch: 2.0,
                        concurrency,
                    };
                    let case = format!("{name} concurrency={concurrency}");
                    std::println!("{case}");
                    let lookups = Lookups::watch(Arc::new(|_| Ok(())));
                    let ours = run(&fixture, sql, tune, true);
                    assert_eq!(lookups.open(), 0, "{case}");
                    drop(lookups);
                    let native = run(&fixture, sql, tune, false);
                    assert_eq!((ours.error, native.error), (None, None), "{case}");
                    assert!(!ours.rows.is_empty(), "{case}");
                    // The tasks of the inner HashJoin race for one outer row.
                    if name == "hash_join_in_index_join" {
                        let outer = |rows: &[String]| -> Vec<String> {
                            let first = |row: &String| row.split(' ').next().unwrap().to_owned();
                            rows.iter().map(first).collect()
                        };
                        assert_eq!(outer(&ours.rows), outer(&native.rows), "{case}");
                        assert_eq!(sorted(ours.rows), sorted(native.rows), "{case}");
                    } else {
                        assert_eq!(ours.rows, native.rows, "{case}");
                    }
                    assert_eq!((ours.joins, native.joins), (joins, 0), "{case}");
                }
            }
        },
    );
}

const PLAIN: &str = concat!(
    "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM ",
    outer_t!(),
    " JOIN s ON t.a = s.id"
);

/// More rows than the join has.
const LIMITED: &str = concat!(
    "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM ",
    outer_t!(),
    " JOIN s ON t.a = s.id LIMIT 100"
);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Stop {
    /// It is read to its end.
    None,
    /// It is closed while a lookup runs.
    Close,
    Kill,
    /// A lookup fails.
    Error,
    /// The statement exceeds its quota.
    Quota,
}

/// What the statement holds after its Close, without the trackers of `reader`,
/// which the native inner readers leave attached.
fn held(memory: &crate::StatementMemory, reader: i64) -> i64 {
    let tracker = memory.stmt_tracker();
    let children = tracker.get_children_for_test();
    let readers = children.iter().filter(|child| child.label() == reader);
    let readers: i64 = readers.map(|child| child.bytes_consumed()).sum();
    tracker.bytes_consumed() - readers
}

fn wait_for(flag: &AtomicBool, what: &str) {
    let started = Instant::now();
    while !flag.load(SeqCst) {
        assert!(started.elapsed() < TIMEOUT, "{what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// `sql`, whose second lookup meets `stop`; the bytes it holds after its Close.
fn stopped(fixture: &Fixture, case: &str, sql: &str, concurrency: f64, stop: Stop) -> i64 {
    let memory = Fixture::memory(true);
    let tune = Tune {
        batch: 1.0,
        concurrency,
    };
    let ctx = fixture
        .ctx(tune, memory.clone())
        .with_executor_chunk_sizes(1, 1);
    let started = AtomicUsize::new(0);
    let inside = Arc::new(AtomicBool::new(false));
    let released = Arc::new(AtomicBool::new(false));
    let (seen, go, of_hook) = (inside.clone(), released.clone(), memory.clone());
    let lookups = Lookups::watch(Arc::new(move |first| {
        // The first Next needs the first row's lookup, whenever that comes.
        let passes = match stop {
            Stop::Close => first == "1" || started.fetch_add(1, SeqCst) != 0,
            _ => started.fetch_add(1, SeqCst) != 1,
        };
        if passes {
            return Ok(());
        }
        seen.store(true, SeqCst);
        match stop {
            Stop::None => {}
            Stop::Close | Stop::Kill => wait_for(&go, "the lookup is not released"),
            Stop::Error => return Err(ExecError::internal("this lookup fails")),
            Stop::Quota => of_hook.stmt_tracker().consume(2 << 30),
        }
        Ok(())
    }));
    let mut executor = fixture.build(sql, &ctx);
    executor.open().unwrap();
    // Releases the lookup well after it was told to stop.
    let closing = Arc::new(AtomicBool::new(false));
    let releaser = matches!(stop, Stop::Close | Stop::Kill).then(|| {
        let (inside, closing, memory) = (inside.clone(), closing.clone(), memory.clone());
        std::thread::spawn(move || {
            if stop == Stop::Kill {
                wait_for(&inside, "no second lookup");
                // The other tasks wait for it by then.
                std::thread::sleep(Duration::from_millis(20));
                memory
                    .sql_killer()
                    .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
            } else {
                wait_for(&closing, "the join is not closed");
            }
            std::thread::sleep(Duration::from_millis(100));
            released.store(true, SeqCst);
        })
    });
    let mut error = None;
    loop {
        let mut chunk = executor.new_chunk();
        if let Err(failed) = executor.next(&mut chunk) {
            error = Some(format!("{failed:?}"));
            break;
        }
        if chunk.num_rows() == 0 {
            assert_eq!(stop, Stop::None, "{case}: it ended");
            break;
        }
        if stop == Stop::Close {
            // One task looks up again only once its last rows are taken.
            let taken = Instant::now();
            while !inside.load(SeqCst) && taken.elapsed() < Duration::from_millis(50) {
                std::thread::sleep(Duration::from_millis(1));
            }
            if inside.load(SeqCst) {
                assert!(lookups.open() > 0, "{case}: no lookup runs");
                break;
            }
        }
    }
    closing.store(true, SeqCst);
    let _ = executor.close();
    assert_eq!(lookups.open(), 0, "{case}: a lookup outlives the join");
    if let Some(releaser) = releaser {
        releaser.join().unwrap();
    }
    drop(executor);
    if stop == Stop::Quota {
        memory.stmt_tracker().consume(-(2 << 30));
    }
    let plan = fixture.physical(sql, &ctx).1;
    let reader = index_join_inner(&plan).and_then(inner_reader);
    let left = held(&memory, reader.map_or(-1, i64::from));
    memory.finish_statement();
    assert_eq!(memory.session_tracker().bytes_consumed(), 0, "{case}");
    let error = error.unwrap_or_default();
    let expected = match stop {
        Stop::None | Stop::Close => error.is_empty(),
        Stop::Kill => error.contains("1317") || error.contains("nterrupted"),
        Stop::Error => error.contains("this lookup fails"),
        Stop::Quota => error.contains("8175") || error.contains("emory"),
    };
    assert!(expected, "{case}: {error}");
    left
}

/// A join that ends early, with a lookup in flight, ends that first, and
/// releases what it holds.
#[test]
fn an_index_join_that_ends_early_ends_its_lookups_first() {
    let fixture = Fixture::new();
    let in_apply = NESTED[1].1;
    for (name, sql, concurrency) in [
        ("index join", PLAIN, 1.0),
        ("index join", PLAIN, 5.0),
        ("index join in apply", in_apply, 5.0),
        // The other tasks wait to count theirs.
        ("index join under a LIMIT", LIMITED, 5.0),
    ] {
        let run = |stop| {
            let case = format!("{name} concurrency={concurrency} {stop:?}");
            stopped(&fixture, &case, sql, concurrency, stop)
        };
        let full = run(Stop::None);
        for stop in [Stop::Close, Stop::Kill, Stop::Error, Stop::Quota] {
            // Nothing of the inner side runs between two Nexts of an Apply.
            if stop == Stop::Close && sql == in_apply {
                continue;
            }
            let left = run(stop);
            assert!(
                left <= full,
                "{name} {stop:?}: {left} bytes, {full} at the end"
            );
        }
    }
}

/// The first lookup sleeps, and that of the key `fails` fails.
fn slow_first(fails: Option<&'static str>) -> Hook {
    Arc::new(move |first| {
        if first == "1" {
            std::thread::sleep(Duration::from_millis(100));
        }
        match fails {
            Some(at) if at == first => Err(ExecError::internal("this lookup fails")),
            _ => Ok(()),
        }
    })
}

const SINGLE: Tune = Tune {
    batch: 1.0,
    concurrency: 5.0,
};

/// The rows and the error of a join whose first lookup is the slowest.
#[test]
fn an_index_join_keeps_the_outer_order_of_rows_and_errors() {
    let fixture = Fixture::new();
    let native = run(&fixture, PLAIN, SINGLE, false);
    let ours = {
        let _lookups = Lookups::watch(slow_first(None));
        run(&fixture, PLAIN, SINGLE, true)
    };
    assert_eq!((ours.joins, &ours.rows), (1, &native.rows));

    let _lookups = Lookups::watch(slow_first(Some("7")));
    let failed = run(&fixture, PLAIN, SINGLE, true);
    let error = failed.error.expect("a failed lookup");
    assert!(error.contains("this lookup fails"), "{error}");
    // Six rows precede the failed lookup's. The Next that fails loses those
    // it has, as Go's does: here the two after a chunk of four.
    assert_eq!(failed.rows, native.rows[..4]);

    // A LIMIT that those satisfy never meets the error.
    let limited = run(&fixture, &format!("{PLAIN} LIMIT 2"), SINGLE, true);
    assert_eq!(
        (limited.error, &limited.rows[..]),
        (None, &native.rows[..2])
    );
}

/// What a test does before each read of a [`ByRow`], which it counts from 1.
type RowHook = Arc<dyn Fn(usize) -> Result<(), ExecError> + Send + Sync>;

/// A reader that hands up one row in each read.
struct ByRow {
    inner: Box<dyn Executor>,
    hook: RowHook,
    reads: usize,
    /// The rows of its last chunk, and how many it handed up.
    held: Option<(Chunk, usize)>,
}

impl Executor for ByRow {
    fn open(&mut self) -> Result<(), ExecError> {
        self.inner.open()
    }

    fn next(&mut self, chunk: &mut Chunk) -> Result<(), ExecError> {
        self.reads += 1;
        (self.hook)(self.reads)?;
        chunk.reset();
        let (mut held, mut at) = (self.held.take()).unwrap_or_else(|| (self.inner.new_chunk(), 0));
        if at == held.num_rows() {
            self.inner.next(&mut held)?;
            at = 0;
        }
        if at < held.num_rows() {
            chunk.append_row(held.get_row(at));
            at += 1;
        }
        self.held = Some((held, at));
        Ok(())
    }

    fn close(&mut self) -> Result<(), ExecError> {
        self.inner.close()
    }

    fn schema(&self) -> &Schema {
        self.inner.schema()
    }

    fn ret_field_types(&self) -> &[FieldType] {
        self.inner.ret_field_types()
    }

    fn init_cap(&self) -> usize {
        self.inner.init_cap()
    }

    fn max_chunk_size(&self) -> usize {
        self.inner.max_chunk_size()
    }

    fn new_chunk(&self) -> Chunk {
        self.inner.new_chunk()
    }
}

/// The rows of `sql` one at a time, to its end or its error, with `hook` in
/// the reads of its outer side; a statement that hangs is killed.
fn with_outer(
    sql: &str,
    on: bool,
    hook: RowHook,
    mut taken: impl FnMut(usize),
) -> (Vec<String>, String) {
    struct Unwrap;
    impl Drop for Unwrap {
        fn drop(&mut self) {
            SIDE_INPUT.set(None);
        }
    }
    let _unwrap = Unwrap;
    SIDE_INPUT.set(Some(Box::new(move |_, inner| {
        Box::new(ByRow {
            inner,
            hook: hook.clone(),
            reads: 0,
            held: None,
        })
    })));
    let fixture = Fixture::new();
    let memory = Fixture::memory(on);
    let ctx = fixture
        .ctx(SINGLE, memory.clone())
        .with_executor_chunk_sizes(1, 1);
    let mut executor = fixture.build(sql, &ctx);
    let types: Vec<_> = executor.ret_field_types().to_vec();
    let (ended, end) = std::sync::mpsc::channel::<()>();
    let watchdog = std::thread::spawn(move || {
        if end.recv_timeout(TIMEOUT / 2) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
            memory
                .sql_killer()
                .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
        }
    });
    let (mut rows, mut error) = (Vec::new(), String::new());
    executor.open().unwrap();
    loop {
        let mut chunk = executor.new_chunk();
        if let Err(failed) = executor.next(&mut chunk) {
            error = format!("{failed:?}");
            break;
        }
        if chunk.num_rows() == 0 {
            break;
        }
        for i in 0..chunk.num_rows() {
            let row = chunk.get_row(i).get_datum_row(&types);
            rows.push(row.iter().map(text).collect::<Vec<_>>().join(" "));
        }
        taken(rows.len());
    }
    drop(ended);
    watchdog.join().unwrap();
    let _ = executor.close();
    (rows, error)
}

/// An error of the outer side behind the first batch, of its reader or of a
/// member there, comes after the rows of the batches before it, though the
/// tasks that matched those wait to read on.
#[test]
fn an_index_join_reports_a_later_error_of_its_outer_side() {
    let reader: RowHook = Arc::new(|read| match read {
        6 => Err(ExecError::internal("this outer read fails")),
        _ => Ok(()),
    });
    let passes: RowHook = Arc::new(|_| Ok(()));
    let computed = "(SELECT a, v, 9223372036854775801 + a AS y FROM t) x";
    for (case, outer, value, hook, before, expected) in [
        ("reader", "t x", "x.v", &reader, 5, "this outer read fails"),
        ("Projection", computed, "x.y", &passes, 6, "1690"),
    ] {
        let plain =
            format!("SELECT /*+ INL_JOIN(s) */ {value}, s.v FROM {outer} JOIN s ON x.a = s.id");
        let (rows, error) = with_outer(&plain, true, hook.clone(), |_| ());
        assert!(error.contains(expected), "{case}: {error}");
        // Those of the outer rows before the one that fails.
        let good = format!("{plain} WHERE x.a <= {before}");
        let (expected_rows, _) = with_outer(&good, false, passes.clone(), |_| ());
        assert_eq!(expected_rows.len(), before, "{case}");
        assert_eq!(rows, expected_rows, "{case}");

        let above = format!(
            "SELECT /*+ INL_JOIN(s), HASH_AGG() */ s.k, MAX({value}) FROM {outer} JOIN s ON x.a = s.id GROUP BY s.k"
        );
        let (rows, error) = with_outer(&above, true, hook.clone(), |_| ());
        assert!(error.contains(expected), "{case} below a HashAgg: {error}");
        assert!(rows.is_empty(), "{case} below a HashAgg: {rows:?}");
    }
}

/// The rows of the batches that are matched go up while a task still waits
/// for the outer side's next ones.
#[test]
fn an_index_join_hands_up_its_rows_while_it_reads_on() {
    let taken = Arc::new(AtomicUsize::new(0));
    let of_hook = taken.clone();
    let hook: RowHook = Arc::new(move |read| {
        let started = Instant::now();
        while read == 6 && of_hook.load(SeqCst) < 5 {
            if started.elapsed() > TIMEOUT / 4 {
                return Err(ExecError::internal(
                    "the rows read before wait for this read",
                ));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(())
    });
    let sql = "SELECT /*+ INL_JOIN(s) */ x.v, s.v FROM t x JOIN s ON x.a = s.id";
    let (rows, error) = with_outer(sql, true, hook, |rows| taken.store(rows, SeqCst));
    assert_eq!((rows.len(), error.as_str()), (12, ""));
}

/// Of outer rows with one candidate each, every pair warns in the order of
/// the outer rows, and none behind a LIMIT, though it was read.
#[test]
fn an_index_join_warns_in_the_outer_order() {
    let fixture = Fixture::new();
    let _lookups = Lookups::watch(slow_first(None));
    let warns = concat!(
        "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM ",
        outer_t!(),
        " LEFT JOIN s ON t.a = s.id AND t.w < CONCAT(s.v, 'x')"
    );
    for limit in ["", " LIMIT 1", " LIMIT 4"] {
        let sql = format!("{warns}{limit}");
        let native = run(&fixture, &sql, SINGLE, false);
        let ours = run(&fixture, &sql, SINGLE, true);
        assert_eq!((ours.joins, &ours.rows), (1, &native.rows), "{sql}");
        assert!(!native.warnings.is_empty(), "{sql}");
        assert_eq!(ours.warnings, native.warnings, "{sql}");
    }
}

/// Where `sql` ran: the segment of its index join takes `members` more nodes
/// with it.
fn in_the_segment_of_its_join(fixture: &Fixture, sql: &str, members: &[&str]) {
    // As many tasks as the operators around the join have.
    let run = |on| {
        let ctx = fixture.ctx(SINGLE, Fixture::memory(on));
        // A native worker counts what it reads until the join's first Next
        // returns: here with every row.
        let ctx = ctx
            .with_executor_chunk_sizes(32, 1024)
            .with_ruv2_metrics(Some(Default::default()));
        let ran = fixture.run_in(sql, &ctx);
        (ran, crate::host_parity::ru(ctx.ruv2_metrics().unwrap()))
    };
    let ((native, native_units), (ours, units)) = (run(false), run(true));
    assert_eq!(sorted(ours.rows), sorted(native.rows), "{sql}");
    // The join's count cells, of both sides and its own.
    // Under a LIMIT the first Next returns before the workers have ended.
    if !sql.contains("LIMIT") {
        assert_eq!(units, native_units, "{sql}");
    }
    let is_join = |row: &&tiforth_routes::Row| row.operator == "IndexJoin";
    let join = ours.routes.iter().find(is_join).expect("an index join");
    assert_eq!(join.engine, "tiforth", "{sql}: {:?}", join.reason);
    let root = join.folded_into.as_ref().unwrap_or(&join.node);
    let within = |row: &&tiforth_routes::Row| {
        row.operator != "IndexJoin" && (row.node == *root || row.folded_into.as_ref() == Some(root))
    };
    let within = ours.routes.iter().filter(within);
    let mut within: Vec<_> = within.map(|row| row.operator.as_str()).collect();
    within.sort_unstable();
    let declined = ours
        .routes
        .iter()
        .map(|row| (&row.operator, &row.reason, &row.segment_cut));
    assert_eq!(within, members, "{sql}: {:?}", declined.collect::<Vec<_>>());
}

/// A HashAgg, a Sort, a Selection, a Projection and a LIMIT over the join run
/// in its segment, and so do a Selection and a Projection below it. An aggregate
/// below it has its own.
#[test]
fn an_index_join_shares_the_segment_of_the_operators_around_it() {
    let fixture = Fixture::new();
    for (sql, members) in [
        (
            "SELECT /*+ INL_JOIN(s) */ t.a + s.v FROM t JOIN s ON t.b = s.k WHERE t.v + s.w > 5",
            &["Projection"][..],
        ),
        (
            "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM t JOIN s ON t.b = s.k ORDER BY t.a + s.v, s.id",
            &["Projection", "Projection", "Projection", "Sort"],
        ),
        (
            "SELECT /*+ INL_JOIN(s), HASH_AGG() */ s.w, SUM(s.v) FROM t JOIN s ON t.b = s.k GROUP BY s.w",
            &["HashAgg", "Projection", "Projection"],
        ),
        (
            "SELECT /*+ INL_JOIN(s) */ x.y, s.v FROM (SELECT a, b, v + 1 AS y FROM t WHERE v + w > 4) x JOIN s ON x.b = s.k",
            &["Projection", "Projection", "Selection"],
        ),
        (
            "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM t JOIN s ON t.b = s.k LIMIT 3",
            &["Limit"],
        ),
    ] {
        in_the_segment_of_its_join(&fixture, sql, members);
    }
}

/// An IndexJoin of the inner side of an Apply opens again for each outer row:
/// it starts no thread that the opens before it did not leave. All joins of a
/// process share the lanes that are idle, so it has one to itself.
#[test]
fn a_reopened_index_join_reuses_its_lanes() {
    const ALONE: &str = "TIFORTH_TEST_REOPENED_INDEX_JOIN";
    if std::env::var_os(ALONE).is_none() {
        let (_, module) = module_path!().split_once("::").unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg(format!("{module}::a_reopened_index_join_reuses_its_lanes"))
            .arg("--exact")
            .env(ALONE, "on")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}\n{stderr}"
        );
        return;
    }
    let fixture = Fixture::new();
    let names = Arc::new(Mutex::new(std::collections::HashSet::new()));
    let seen = names.clone();
    let _lookups = Lookups::watch(Arc::new(move |_| {
        seen.lock().unwrap().insert(std::thread::current().id());
        Ok(())
    }));
    let tune = Tune {
        batch: 1.0,
        concurrency: 2.0,
    };
    let ours = run(&fixture, NESTED[1].1, tune, true);
    assert_eq!((ours.error, ours.joins), (None, 1));
    // 12 opens of a join with two inner workers: their two lanes, the run's
    // lane and its waiting thread.
    let threads = names.lock().unwrap().len();
    assert!((1..=4).contains(&threads), "{threads} threads");
}

/// The two differences from Go that TiForth's `docs/requirements.md` records:
/// the rows of a page warn in turns in a semi join, and a page of pairs warns
/// above which a LIMIT takes one.
#[test]
fn an_index_join_warns_of_a_page_at_a_time() {
    let fixture = Fixture::new();
    let semi = "SELECT /*+ INL_JOIN(s@sel_2) */ t.a FROM t WHERE t.a IN (3, 4) AND EXISTS (SELECT 1 FROM s WHERE s.k = t.b AND CONCAT(s.v, 'x', t.a) > 999)";
    let limit = "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM t JOIN s ON s.k = t.b AND CONCAT(s.v, 'x', t.a) > 0 WHERE t.a IN (3, 4) LIMIT 1";
    for (sql, rows, go, page) in [
        (
            semi,
            0,
            &["10x3", "30x3", "20x4", "120x4"][..],
            &["10x3", "20x4", "30x3", "120x4"][..],
        ),
        (limit, 1, &["10x3"], &["10x3", "30x3", "20x4", "120x4"]),
    ] {
        for (on, values) in [(false, go), (true, page)] {
            let ran = run(&fixture, sql, SINGLE, on);
            assert_eq!(
                (ran.joins, ran.rows.len()),
                (usize::from(on), rows),
                "{sql}"
            );
            assert_eq!(
                ran.warnings.len(),
                values.len(),
                "{sql}: {:?}",
                ran.warnings
            );
            for (warning, value) in ran.warnings.iter().zip(values) {
                assert!(warning.contains(&format!("'{value}'")), "{sql}: {warning}");
            }
        }
    }
}

/// Every pair that the native join tries warns, and no other one, whatever
/// the join. A semi join tries the first candidate of each outer row of a
/// page before the second one of any, where the native one goes row by row:
/// the order is the native one only where a row's candidates are tried
/// together.
#[test]
fn an_index_join_warns_of_the_pairs_the_native_one_tries() {
    let mut fixture = Fixture::new();
    let keys = [30, 40, 150, 60, 170, 80].iter().enumerate();
    let more = keys
        .flat_map(|(at, k)| (0..4).map(move |n| format!("({},{k},{n},{n})", 100 + at * 10 + n)));
    let insert = format!(
        "INSERT INTO s VALUES {}",
        more.collect::<Vec<_>>().join(",")
    );
    let ctx = fixture.ctx(SINGLE, Fixture::memory(false));
    crate::run_insert_on(&insert, &mut fixture.catalog, &ctx).unwrap();
    // It names the pair.
    const VALUE: &str = "CONCAT(s.v, 'x', t.a)";
    // No candidate matches, or the first one does.
    for condition in [
        format!("{VALUE} > 9999 + t.w * 0"),
        format!("{VALUE} >= 0 + t.w * 0"),
    ] {
        let on = format!("t.b = s.k AND {condition}");
        let exists = format!("EXISTS (SELECT 1 FROM s WHERE {on})");
        for (rows, in_order) in [
            (
                format!("SELECT /*+ INL_JOIN(s) */ t.a, s.id FROM t JOIN s ON {on}"),
                true,
            ),
            (
                format!("SELECT /*+ INL_JOIN(s) */ t.a, s.id FROM t LEFT JOIN s ON {on}"),
                true,
            ),
            (
                format!("SELECT /*+ INL_JOIN(s) */ t.a, s.id FROM s RIGHT JOIN t ON {on}"),
                true,
            ),
            (
                format!("SELECT /*+ INL_JOIN(s@sel_2) */ t.a FROM t WHERE {exists}"),
                false,
            ),
            (
                format!("SELECT /*+ INL_JOIN(s@sel_2) */ t.a FROM t WHERE NOT {exists}"),
                false,
            ),
            (
                format!("SELECT /*+ INL_JOIN(s@sel_2) */ t.a, {exists} FROM t"),
                false,
            ),
        ] {
            let native = run(&fixture, &rows, SINGLE, false);
            let ours = run(&fixture, &rows, SINGLE, true);
            assert_eq!((ours.joins, &ours.rows), (1, &native.rows), "{rows}");
            assert!(native.warnings.len() >= 10, "{rows}");
            if in_order {
                assert_eq!(ours.warnings, native.warnings, "{rows}");
            } else {
                assert_eq!(sorted(ours.warnings), sorted(native.warnings), "{rows}");
            }
        }
    }
}

#[path = "tiforth_unordered_lookup_tests.rs"]
mod unordered;

#[path = "tiforth_joined_limit_tests.rs"]
mod joined_limit;
