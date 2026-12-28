//! A Shuffle in TiForth against the native one: the same rows, errors and
//! memory left. Its Sort splits the rows, and each of its workers is a task.
use super::tiforth_sort::tests::{memory, spilling, spilling_quota, Fixture, Run, ROWS};
use super::*;

/// The rows of `sql` in no order, natively and in TiForth, and how it ran
/// there: with `shuffles` Shuffles in the segments, and none native.
fn compare(fixture: &Fixture, sql: &str, shuffles: usize) -> (Vec<String>, Run) {
    let mut native = fixture.run(sql, false, memory(1 << 30));
    let tiforth = fixture.run(sql, true, memory(1 << 30));
    assert!(
        shuffles == 0 || opens(&native, "Shuffle native") > 0,
        "{sql}: no Shuffle"
    );
    assert_eq!(sorted(&tiforth), sorted(&native), "{sql}");
    assert_eq!((native.after_close, tiforth.after_close), (0, 0), "{sql}");
    for operator in ["Shuffle", "Sort", "Window", "StreamAgg"] {
        let native = opens(&tiforth, &format!("{operator} native"));
        assert_eq!(native, 0, "{sql}: {operator}: {:#?}", tiforth.events);
    }
    let joined = opens(&tiforth, "Shuffle tiforth");
    assert_eq!(joined, shuffles, "{sql}: {:#?}", tiforth.events);
    (
        std::mem::replace(&mut native.rows, Ok(Vec::new())).unwrap(),
        tiforth,
    )
}

pub(super) fn sorted(run: &Run) -> Result<Vec<String>, String> {
    let mut rows = run.rows.clone()?;
    rows.sort();
    Ok(rows)
}

/// The `open_plan` events of `node`, an operator and its engine.
pub(super) fn opens(run: &Run, node: &str) -> usize {
    let opened = |event: &&String| {
        let plan = event.strip_prefix("open_plan ");
        plan.and_then(|plan| plan.split_once(' '))
            .is_some_and(|(_, opened)| opened.starts_with(node))
    };
    run.events.iter().filter(opened).count()
}

/// Statements with one Shuffle.
const SHAPES: &[&str] = &[
    // At the root, and below a Projection.
    "SELECT id, y, SUM(n) OVER (PARTITION BY y ORDER BY id) AS w FROM t",
    "SELECT id, w + 1 FROM (SELECT id, RANK() OVER (PARTITION BY s ORDER BY e) AS w FROM t) x",
    "SELECT /*+ STREAM_AGG() */ i, COUNT(s), SUM(n), MAX(dt) FROM t GROUP BY i",
    // Keys of which NULL is a value, compared by their collation; two keys.
    "SELECT id, c, COUNT(*) OVER (PARTITION BY c) AS w FROM t",
    // Which of its equal values stands for a group of `c` is open.
    "SELECT /*+ STREAM_AGG() */ y, COUNT(*) FROM t GROUP BY c, y",
    "SELECT id, FIRST_VALUE(id) OVER (PARTITION BY n, dd ORDER BY id) AS w FROM t",
    // One group.
    "SELECT id, ROW_NUMBER() OVER (PARTITION BY k ORDER BY id) AS w FROM (SELECT id, id * 0 AS k FROM t) x",
    // A Projection between the aggregate and its Sort.
    "SELECT /*+ STREAM_AGG() */ y, SUM(n * 2), COUNT(i + 1) FROM t GROUP BY y",
    // Over a Projection and a Selection, and below ones.
    "SELECT id, w * 2 FROM (SELECT id, SUM(n + 1) OVER (PARTITION BY y ORDER BY id) AS w FROM t WHERE i > -30) x WHERE w > 3",
    // Over a HashAgg.
    "SELECT y, e, k, SUM(k) OVER (PARTITION BY e ORDER BY y) AS w FROM (SELECT /*+ HASH_AGG() */ y, e, COUNT(*) AS k FROM t GROUP BY y, e) x",
    // Below aggregates.
    "SELECT /*+ HASH_AGG() */ w, COUNT(*) FROM (SELECT RANK() OVER (PARTITION BY y ORDER BY id) AS w FROM t) x GROUP BY w",
    "SELECT SUM(w), COUNT(*) FROM (SELECT RANK() OVER (PARTITION BY y ORDER BY id) AS w FROM t) x",
    // Below a Window that reads all rows.
    "SELECT id, w, COUNT(*) OVER () AS c FROM (SELECT id, RANK() OVER (PARTITION BY y ORDER BY id) AS w FROM t) x",
    // Over a Window whose rows the Sort orders again: Go plans no Shuffle for
    // that one.
    "SELECT id, RANK() OVER (PARTITION BY y ORDER BY id) AS a, SUM(n) OVER (PARTITION BY e ORDER BY id) AS b FROM t",
    // No row.
    "SELECT id, SUM(n) OVER (PARTITION BY y ORDER BY id) AS w FROM t WHERE id < 0",
];

#[test]
fn a_shuffle_matches_native() {
    let mut fixture = Fixture::new();
    for (shuffle, workers) in [(2, 1), (5, 4)] {
        (fixture.shuffle, fixture.workers, fixture.hash_agg) = (shuffle, workers, workers);
        for sql in SHAPES {
            compare(&fixture, sql, 1);
        }
    }
}

/// The rows a Sort or a TopN above orders are the native ones in order.
#[test]
fn an_order_above_a_shuffle_matches_native() {
    let mut fixture = Fixture::new();
    fixture.shuffle = 5;
    for limit in ["", " LIMIT 9, 80"] {
        let sql = format!(
            "SELECT id, SUM(n) OVER (PARTITION BY y ORDER BY id) AS w FROM t ORDER BY w, id{limit}"
        );
        let (rows, run) = compare(&fixture, &sql, 1);
        assert_eq!(run.rows.unwrap(), rows, "{sql}");
    }
}

/// Sets the workers of each Shuffle of `plan` to one.
fn one_worker(plan: &mut PhysicalPlan) {
    if let PhysicalPlan::Shuffle(shuffle) = plan {
        shuffle.concurrency = 1;
    }
    for child in plan.base_mut().children_mut() {
        one_worker(child);
    }
}

#[test]
fn a_shuffle_of_one_worker_matches_native() {
    let mut fixture = Fixture::new();
    (fixture.shuffle, fixture.plan) = (4, one_worker);
    for sql in &SHAPES[..3] {
        compare(&fixture, sql, 1);
    }
}

/// A Limit ends every worker.
#[test]
fn a_limit_above_a_shuffle_ends_it() {
    let mut fixture = Fixture::new();
    fixture.shuffle = 5;
    let sql = "SELECT id, SUM(n) OVER (PARTITION BY y ORDER BY id) AS w FROM t LIMIT 3, 40";
    let run = fixture.run(sql, true, memory(1 << 30));
    assert_eq!(run.rows.as_ref().unwrap().len(), 40);
    assert_eq!(opens(&run, "Shuffle tiforth"), 1, "{:#?}", run.events);
    assert_eq!(run.after_close, 0);
}

/// Once for each outer row, and that row read above the Shuffle and below it.
///
/// Below it, both engines read a NULL for `o.k`, a defect of the native plan
/// (#refine:#290): once that is mended, this has to check the rows themselves.
#[test]
fn a_shuffle_opened_again_matches_native() {
    let mut fixture = Fixture::new();
    fixture.shuffle = 3;
    let over = "ROW_NUMBER() OVER (PARTITION BY y ORDER BY id) AS w";
    for inner in [
        format!("SELECT SUM(w) FROM (SELECT {over} FROM t) x WHERE w % o.k = 0"),
        format!("SELECT SUM(w) FROM (SELECT {over} FROM t WHERE id % o.k = 0) x"),
    ] {
        let sql = format!("SELECT /*+ NO_DECORRELATE() */ k, ({inner}) FROM o");
        let native = fixture.run(&sql, false, memory(1 << 30));
        let tiforth = fixture.run(&sql, true, memory(1 << 30));
        assert_eq!(tiforth.rows, native.rows, "{sql}");
        assert_eq!((native.after_close, tiforth.after_close), (0, 0), "{sql}");
        // Of the statement whose outer row is read below the Shuffle, the
        // Apply's cache can answer each row but the first (#refine:#290).
        let opened = opens(&native, "Shuffle native");
        assert!(opened > 1 || inner.ends_with("x"), "{sql}: {opened}");
        assert_eq!(
            opens(&tiforth, "Shuffle tiforth"),
            opened,
            "{sql}: {:#?}",
            tiforth.events
        );
    }
}

/// The error of one worker, and a statement stopped, end them all.
#[test]
fn a_shuffle_that_fails_holds_nothing() {
    let mut fixture = Fixture::new();
    fixture.shuffle = 5;
    let sql = "SELECT /*+ STREAM_AGG() */ y, SUM(m + 1) FROM (SELECT y, IF(id = 611, \
               9223372036854775807, id) AS m FROM t) x GROUP BY y";
    let native = fixture.run(sql, false, memory(1 << 30));
    let tiforth = fixture.run(sql, true, memory(1 << 30));
    assert!(native.rows.is_err(), "{:?}", native.rows);
    assert_eq!(tiforth.rows, native.rows);
    let killed = memory(1 << 30);
    killed
        .sql_killer()
        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
    let stopped = fixture.run(SHAPES[0], true, killed);
    assert!(stopped.rows.is_err());
    assert_eq!((tiforth.after_close, stopped.after_close), (0, 0));
}

/// Its Sort writes the rows of every worker to files. Its merge holds a page of
/// each run it reads, so the rows have to be many times what those pages hold.
#[test]
fn a_shuffle_over_its_quota_spills() {
    let rows_read = 8 * ROWS;
    let mut fixture = Fixture::of(rows_read);
    fixture.shuffle = 4;
    for workers in [1, 4] {
        fixture.workers = workers;
        let sql = "SELECT id, s, b, j, x, SUM(m) OVER (PARTITION BY y ORDER BY id) AS w FROM \
                   (SELECT id, s, b, j, y, i + 1 AS x, n * 2 AS m FROM t) z";
        let (rows, resident) = compare(&fixture, sql, 1);
        assert_eq!(rows.len(), rows_read);
        let dir = tempfile::tempdir().unwrap();
        let quota = spilling_quota(&resident, workers);
        let spilled = fixture.run(sql, true, spilling(quota, dir.path()));
        assert_eq!(sorted(&spilled), sorted(&resident), "{workers}");
        let writes = spilled.spill("writes");
        assert!(writes[0] > 0, "{workers}: {:#?}", spilled.events);
        assert_eq!((spilled.spill("live"), spilled.after_close), (vec![0], 0));
        assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    }
}
