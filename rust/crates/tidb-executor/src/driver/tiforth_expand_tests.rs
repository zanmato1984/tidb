//! `GROUP BY ... WITH ROLLUP` in TiForth against the native one. Its Expand
//! hands up the rows of its input once per grouping set.
use super::tiforth_sort::tests::{memory, Fixture, Run};
use super::*;

/// The rows of `sql` in no order, the same natively and in TiForth, where no
/// Expand is native, and how it ran there.
fn compare(fixture: &Fixture, sql: &str) -> (Vec<String>, Run) {
    let native = fixture.run(sql, false, memory(1 << 30));
    let tiforth = fixture.run(sql, true, memory(1 << 30));
    assert!(opens(&native, "Expand native") > 0, "{sql}: no Expand");
    let rows = sorted(&native).unwrap();
    assert_eq!(sorted(&tiforth).as_ref(), Ok(&rows), "{sql}");
    assert_eq!((native.after_close, tiforth.after_close), (0, 0), "{sql}");
    assert_eq!(opens(&tiforth, "Expand native"), 0, "{sql}");
    let opened = opens(&tiforth, "Expand tiforth");
    assert!(opened > 0, "{sql}: {:#?}", tiforth.events);
    (rows, tiforth)
}

fn sorted(run: &Run) -> Result<Vec<String>, String> {
    let mut rows = run.rows.clone()?;
    rows.sort();
    Ok(rows)
}

/// The `open_plan` events of `node`, an operator and its engine.
fn opens(run: &Run, node: &str) -> usize {
    let opened = |event: &&String| {
        let plan = event.strip_prefix("open_plan ");
        plan.and_then(|plan| plan.split_once(' '))
            .is_some_and(|(_, opened)| opened.starts_with(node))
    };
    run.events.iter().filter(opened).count()
}

/// Statements whose Expand is a member of the segment of the operator above.
const SHAPES: &[&str] = &[
    "SELECT y, COUNT(*) FROM t GROUP BY y WITH ROLLUP",
    // Keys of each kind of column, which a level hands on or makes NULL.
    "SELECT i, n, COUNT(id), SUM(n) FROM t GROUP BY i, n WITH ROLLUP",
    // Which of its equal values stands for a group of `c` is open.
    "SELECT s, MIN(s), MAX(id) FROM t GROUP BY s, c WITH ROLLUP",
    "SELECT dd, dt, y, COUNT(e) FROM t GROUP BY dd, dt, y WITH ROLLUP",
    "SELECT e, COUNT(DISTINCT y), AVG(n) FROM t GROUP BY e WITH ROLLUP",
    // The key's own values, not those a level makes NULL.
    "SELECT y, SUM(y), COUNT(y) FROM t GROUP BY y WITH ROLLUP",
    // GROUPING tells a NULL of the data from one of a level.
    "SELECT i, y, GROUPING(i), GROUPING(y), GROUPING(i, y), COUNT(*) FROM t GROUP BY i, y WITH ROLLUP",
    // The same grouping set twice.
    "SELECT y, y + 0, COUNT(*) FROM t GROUP BY y, y WITH ROLLUP",
    // Computed keys, and arguments the Projection below computes.
    "SELECT i + 1, y * 2, SUM(n + 1) FROM t GROUP BY i + 1, y * 2 WITH ROLLUP",
    // Selections below the Expand and above it.
    "SELECT y, COUNT(*) FROM t WHERE i > -30 GROUP BY y WITH ROLLUP",
    "SELECT y, i, COUNT(*) AS k FROM t GROUP BY y, i WITH ROLLUP HAVING y IS NULL OR k > 2",
    // Over a join, an aggregate, a UnionAll and a Limit.
    "SELECT /*+ HASH_JOIN(a, b) */ a.y, b.i, COUNT(*) FROM t a JOIN t b ON a.id = b.id GROUP BY a.y, b.i WITH ROLLUP",
    "SELECT y, k, COUNT(*) FROM (SELECT y, i, COUNT(*) AS k FROM t GROUP BY y, i) x GROUP BY y, k WITH ROLLUP",
    "SELECT y, SUM(n) FROM (SELECT y, n FROM t UNION ALL SELECT i, n FROM t) x GROUP BY y WITH ROLLUP",
    "SELECT y, COUNT(*) FROM (SELECT * FROM t ORDER BY id LIMIT 100) x GROUP BY y WITH ROLLUP",
    // Aggregated in order, and below an order and a Limit.
    "SELECT /*+ STREAM_AGG() */ y, i, COUNT(*) FROM t GROUP BY y, i WITH ROLLUP",
    "SELECT y, i, COUNT(*) AS k FROM t GROUP BY y, i WITH ROLLUP ORDER BY y, i, k LIMIT 7",
    // On a side of a join.
    "SELECT /*+ HASH_JOIN(a, b) */ a.id, b.k FROM t a JOIN (SELECT y, COUNT(*) AS k FROM t GROUP BY y WITH ROLLUP) b ON a.y = b.y",
    // No row, which still is no group.
    "SELECT y, COUNT(*) FROM t WHERE id < 0 GROUP BY y WITH ROLLUP",
];

#[test]
fn a_rollup_matches_native() {
    let mut fixture = Fixture::new();
    for workers in [1, 4] {
        (fixture.workers, fixture.hash_agg) = (workers, workers);
        for sql in SHAPES {
            let (rows, _) = compare(&fixture, sql);
            assert_eq!(rows.is_empty(), sql.contains("id < 0"), "{sql}");
        }
    }
}

/// A NOT NULL key is NULL on the levels without it.
#[test]
fn a_rollup_makes_a_not_null_key_null() {
    let mut fixture = Fixture::new();
    fixture.create(
        "CREATE TABLE r (a BIGINT NOT NULL, b VARCHAR(8) NOT NULL, v DECIMAL(10,2) NOT NULL)",
    );
    fixture.insert("INSERT INTO r VALUES (1,'x',1.50),(1,'y',2.25),(2,'x',3.00)");
    let (rows, _) = compare(
        &fixture,
        "SELECT a, b, SUM(v), COUNT(*) FROM r GROUP BY a, b WITH ROLLUP",
    );
    assert_eq!(rows.len(), 6);
    assert_eq!(rows.iter().filter(|row| row.contains("<nil>")).count(), 3);
    // A DECIMAL key goes on in the words it was read in.
    compare(
        &fixture,
        "SELECT v, a, COUNT(*) FROM r GROUP BY v, a WITH ROLLUP",
    );
}

/// Once for each outer row, which the Selection below the Expand reads.
#[test]
fn a_rollup_opened_again_matches_native() {
    let fixture = Fixture::new();
    // The largest count is that of the level without a key.
    let sql = "SELECT k, (SELECT /*+ NO_DECORRELATE() */ COUNT(*) FROM t WHERE t.id % o.k = 0 \
               GROUP BY i WITH ROLLUP ORDER BY COUNT(*) DESC LIMIT 1) FROM o";
    let (rows, run) = compare(&fixture, sql);
    assert_eq!(rows.len(), 3);
    assert!(opens(&run, "Expand tiforth") > 1, "{:#?}", run.events);
}

/// `plan` without what is above its Expand.
fn expand_alone(plan: &mut PhysicalPlan) {
    while !matches!(plan, PhysicalPlan::Expand(_)) {
        *plan = plan.children()[0].clone();
    }
}

/// The host takes its rows: those of a level after those of the one before.
#[test]
fn an_expand_at_the_root_matches_native() {
    let mut fixture = Fixture::new();
    fixture.plan = expand_alone;
    for sql in [
        "SELECT y, s, SUM(n) FROM t GROUP BY y, s WITH ROLLUP",
        "SELECT y, c, SUM(n) FROM t WHERE i > -30 GROUP BY y, c WITH ROLLUP",
        "SELECT y + 1, dt, SUM(n) FROM t GROUP BY y + 1, dt WITH ROLLUP",
    ] {
        let (rows, run) = compare(&fixture, sql);
        assert!(rows.len() > 700, "{sql}: {}", rows.len());
        assert_eq!(opens(&run, "Expand tiforth"), 1, "{:#?}", run.events);
    }
}
