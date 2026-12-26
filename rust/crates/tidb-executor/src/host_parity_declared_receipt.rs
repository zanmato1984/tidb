//! A stored NULL under a declared NOT NULL column on the push Selection, the
//! COUNT key route and the typed HashAgg route. Each page records only its
//! physical validity; the host checks the declaration on the rows it
//! receives (docs/requirements.md#declared-not-null-at-host-receipt). A NULL
//! filtered away, or one in a column the result drops, succeeds; one that
//! reaches a declared NOT NULL output is rejected with NullabilityViolation.
//!
//! Each test runs under its route switch, `off` (native) or `on`. Both
//! settings compare their rows one by one with the same expectation,
//! computed from the inserted values, so a delegated result equals the
//! native one row for row. Native, like Go TiDB, returns the stored NULL.
use super::{check_shared_opens, collect_query, Fixture, EVENTS};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;

struct Observed {
    rows: Vec<Value>,
    error: Option<String>,
    events: Vec<String>,
    /// The statement tracker's peak.
    peak: i64,
    /// The statement disk tracker's peak: above 0 when an operator spilled.
    disk_peak: i64,
    /// The peak of the statement's HashAgg operator tracker (the statement
    /// tracker's child labelled by the HashAgg plan's ID), 0 without one.
    /// Both arms charge their aggregate state there: native `HashAggExec`
    /// and the TiForth route's spill tracker, which its soft-limit action
    /// watches.
    agg_peak: i64,
}

fn observe(fixture: &Fixture, spec: &Value, sql: &str) -> Observed {
    observe_in(fixture, fixture.ctx(spec), sql)
}

fn observe_in(fixture: &Fixture, ctx: crate::StmtContext, sql: &str) -> Observed {
    let before = ctx.statement_memory().stmt_tracker().bytes_consumed();
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
    let error = collect_query(
        sql,
        fixture,
        &ctx,
        false,
        &mut fields,
        &mut rows,
        &mut chunks,
    )
    .err()
    .map(|error| error.to_mysql_error().message.to_string());
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    assert_eq!(
        ctx.statement_memory().stmt_tracker().bytes_consumed(),
        before,
        "{sql}: unreleased statement memory after close"
    );
    let peak = ctx.statement_memory().stmt_tracker().max_consumed();
    let disk_peak = ctx.statement_memory().stmt_disk_tracker().max_consumed();
    let aggs: Vec<i64> = events
        .iter()
        .filter_map(|event| {
            event
                .strip_prefix("plan ")?
                .strip_suffix(" HashAgg")?
                .parse()
                .ok()
        })
        .collect();
    let agg_peak = ctx
        .statement_memory()
        .stmt_tracker()
        .get_children_for_test()
        .iter()
        .filter(|tracker| aggs.contains(&tracker.label()))
        .map(|tracker| tracker.max_consumed())
        .max()
        .unwrap_or(0);
    ctx.statement_memory().finish_statement();
    Observed {
        rows,
        error,
        events,
        peak,
        disk_peak,
        agg_peak,
    }
}

/// Whether the route switch `name` (`off` or `on`) delegates. Unset is
/// the process default, `on`, as the executor reads it.
fn switch(name: &str) -> bool {
    let mode = env::var(name).unwrap_or_else(|_| "on".to_owned());
    assert!(matches!(mode.as_str(), "off" | "on"), "{name}={mode}");
    mode == "on" && cfg!(feature = "tiforth")
}

fn sorted(mut rows: Vec<Value>) -> Vec<Value> {
    rows.sort_by_cached_key(Value::to_string);
    rows
}

// The Go record includes the invalid row. At receipt the host may have
// delivered earlier pages, never that row. Keep JSON types and multiplicity.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rejection {
    Output(usize),
    /// A fragment hands the declared column back to the host, which rejects
    /// its NULL, but an operator outside the fragment drops the column (a
    /// fragment cut point, `not_null_slot` null): the result has no slot
    /// to check, only the rows delivered before the rejection.
    Dropped,
}

impl Rejection {
    fn accepts(self, expected: &[Value], rows: &[Value], unordered: bool) -> bool {
        let slot = match self {
            Self::Output(slot) => Some(slot),
            Self::Dropped => None,
        };
        if rows.len() >= expected.len()
            || slot.is_some_and(|slot| rows.iter().any(|row| row[slot].is_null()))
        {
            return false;
        }
        if !unordered {
            return !rows.is_empty() && expected.starts_with(rows);
        }
        let mut remaining: Vec<_> = expected.iter().collect();
        for row in rows {
            let Some(i) = remaining.iter().position(|&candidate| candidate == row) else {
                return false;
            };
            remaining.swap_remove(i);
        }
        true
    }

    fn error(self, unordered: bool) -> &'static str {
        match self {
            Self::Output(_) | Self::Dropped if unordered => {
                "TiForth SQL fragment output: NullabilityViolation"
            }
            Self::Output(_) | Self::Dropped => "NullabilityViolation",
        }
    }
}

pub(super) fn check_violation(spec: &Value, rows: &[Value], message: Option<&str>, mode: &str) {
    let id = spec["id"].as_str().unwrap();
    let unordered = spec["unordered"] == true;
    // Present, and null when the declared column is not in the result.
    let rejection = match spec.get("not_null_slot").expect("NOT NULL output slot") {
        Value::Null => Rejection::Dropped,
        slot => Rejection::Output(slot.as_u64().expect("NOT NULL output slot") as usize),
    };
    assert!(
        message.is_some_and(|text| text.contains(rejection.error(unordered))),
        "{id}/{mode}: unexpected rejection {message:?}"
    );
    assert!(
        rejection.accepts(spec["go"]["rows"].as_array().unwrap(), rows, unordered),
        "{id}/{mode}: illegal rows before rejection {rows:?}"
    );
}

#[test]
fn rows_before_rejection_keep_types_multiplicity_and_the_declared_slot() {
    let go = vec![
        json!([0, 4]),
        json!([1, null]),
        json!([2, 3]),
        json!([2, 3]),
    ];
    let output = Rejection::Output(1);
    assert!(output.accepts(&go, &[], true));
    assert!(output.accepts(&go, &[go[2].clone(), go[0].clone(), go[2].clone()], true));
    assert!(!output.accepts(&go, &go[1..2], true));
    assert!(!output.accepts(&go, &[json!([0, 4]), json!([0, 4])], true));
    assert!(!output.accepts(&go, &[json!([false, 4])], true));
    assert!(!output.accepts(&go, &[json!([0, 99])], true));
    assert!(output.accepts(&go, &go[..1], false));
    assert!(!output.accepts(&go, &go[..2], false));
    assert!(!output.accepts(&go, &go[2..3], false));
    // No slot: a NULL in a delivered row is a result value, as in Go's.
    assert!(Rejection::Dropped.accepts(&go, &go[..2], false));
    assert!(!Rejection::Dropped.accepts(&go, &[], false));
    assert!(!Rejection::Dropped.accepts(&go, &go, false));
    assert!(!Rejection::Dropped.accepts(&go, &go[2..3], false));
    assert!(Rejection::Dropped.accepts(&go, &[], true));
    assert!(Rejection::Output(0).accepts(
        &[json!([0, null]), json!([null, 3])],
        &[json!([0, null])],
        true
    ));
}

const PUSH_ROWS: i64 = 80;

// Row 40 stores a NULL in v that `w > 0` filters; row 80 one that survives.
fn push_v(id: i64) -> Option<i64> {
    (id != 40 && id != PUSH_ROWS).then_some(id * 3)
}

fn push_w(id: i64) -> i64 {
    if id == 40 {
        -1
    } else {
        id
    }
}

/// The push route: Selection, then Projection, over a table whose handle
/// is not a column (push refuses a PK handle). `gt` stays in TiDB.
#[test]
fn push_selection_checks_declared_not_null_at_receipt() {
    let enabled = switch("TIDB_TIFORTH_ENABLED");
    let values = (1..=PUSH_ROWS)
        .map(|id| {
            let v = push_v(id).map_or("NULL".to_owned(), |v| v.to_string());
            format!("({id},{v},{})", push_w(id))
        })
        .collect::<Vec<_>>()
        .join(",");
    let spec = json!({
        "id": "receipt/push",
        "setup": [
            "CREATE TABLE push_receipt (id BIGINT, v BIGINT, w BIGINT)",
            format!("INSERT INTO push_receipt VALUES {values}"),
        ],
        "declare_not_null": ["push_receipt.v"],
        "blacklist": ["gt", "lt", "eq"],
        "chunk_rows": 32,
    });
    let mut fixture = Fixture::new();
    fixture.setup(&spec);
    let ids = |keep: &dyn Fn(i64) -> bool| -> Vec<i64> {
        (1..=PUSH_ROWS).filter(|&id| keep(id)).collect()
    };
    // Push takes a Projection with a computed output that reports no
    // error or warning (`can_push`): `w < 1000`, always 1 here.
    let id_v = |id: i64| json!([id, push_v(id), 1]);
    // (SQL, expected rows, whether a NULL reaches a declared NOT NULL output)
    let cases: Vec<(&str, Vec<Value>, bool)> = vec![
        // The Selection filters row 40's NULL on w and stops before row 80.
        (
            "SELECT id, v, w < 1000 AS x FROM push_receipt WHERE w > 0 AND w < 80",
            ids(&|id| push_w(id) > 0 && id < 80)
                .into_iter()
                .map(id_v)
                .collect(),
            false,
        ),
        // The predicate reads the NULLs: `v > 0` is NULL for them.
        (
            "SELECT id, v, w < 1000 AS x FROM push_receipt WHERE w > 0 AND v > 0",
            ids(&|id| push_w(id) > 0 && push_v(id).is_some())
                .into_iter()
                .map(id_v)
                .collect(),
            false,
        ),
        // Row 80 survives `v > 0 OR w = 80`, but the output drops v.
        (
            "SELECT id, w < 1000 AS x FROM push_receipt WHERE w > 0 AND (v > 0 OR w = 80)",
            ids(&|id| push_w(id) > 0)
                .into_iter()
                .map(|id| json!([id, 1]))
                .collect(),
            false,
        ),
        // Row 80 reaches the declared NOT NULL v. Go and native return
        // [80, NULL, 1]; TiForth rejects it at receipt.
        (
            "SELECT id, v, w < 1000 AS x FROM push_receipt WHERE w > 0",
            ids(&|id| push_w(id) > 0).into_iter().map(id_v).collect(),
            true,
        ),
        // Rows 65..69 and 80 are separate runs in the last 32-row
        // input chunk. Compaction must preserve the surviving NULL.
        (
            "SELECT id, v, w < 1000 AS x FROM push_receipt WHERE w > 0 AND (w < 70 OR w = 80)",
            ids(&|id| push_w(id) > 0 && (id < 70 || id == 80))
                .into_iter()
                .map(id_v)
                .collect(),
            true,
        ),
    ];
    for (sql, expected, survives) in cases {
        let observed = observe(&fixture, &spec, sql);
        let stages: &[&str] = if enabled { &["Push"] } else { &[] };
        check_shared_opens(&observed.events, stages, sql);
        if enabled && survives {
            // The push Projection's own exit check (TiForth projection.rs,
            // `slice_as_declared` on its declared output) stops the NULL
            // before the host's `write_page` check would.
            assert!(
                observed.error.as_deref().is_some_and(
                    |text| text.contains("expression projection: Layout(NullabilityViolation)")
                ),
                "{sql}: unexpected rejection {:?}",
                observed.error
            );
            assert!(
                Rejection::Output(1).accepts(&expected, &observed.rows, false),
                "{sql}: delivered prefix {:?}",
                observed.rows
            );
        } else {
            assert_eq!(observed.error, None, "{sql}: terminal");
            assert_eq!(sorted(observed.rows), sorted(expected), "{sql}: rows");
        }
    }
}

const COUNT_ROWS: i64 = 100;

// Rows 40, 41 and 90 store a NULL key: pages 2 and 3 of 32 rows hold one,
// pages 1 and 4 none.
fn count_k(i: i64) -> Option<i64> {
    (![40, 41, 90].contains(&i)).then_some(i % 7)
}

fn count_v(i: i64) -> Option<i64> {
    (i % 10 != 0).then_some(i)
}

#[derive(Default)]
struct Group {
    rows: i64,
    keys: i64,
    values: i64,
    max: Option<i64>,
}

fn count_groups(rows: i64, k: impl Fn(i64) -> Option<i64>) -> BTreeMap<Option<i64>, Group> {
    let mut groups = BTreeMap::<_, Group>::new();
    for i in 1..=rows {
        let group = groups.entry(k(i)).or_default();
        group.rows += 1;
        group.keys += i64::from(k(i).is_some());
        group.values += i64::from(count_v(i).is_some());
        group.max = group.max.max(count_v(i));
    }
    groups
}

fn count_fixture(
    table: &str,
    rows: i64,
    k: impl Fn(i64) -> Option<i64>,
    declared: &str,
) -> (Fixture, Value) {
    count_fixture_in(Fixture::new(), table, rows, k, declared)
}

fn count_fixture_in(
    fixture: Fixture,
    table: &str,
    rows: i64,
    k: impl Fn(i64) -> Option<i64>,
    declared: &str,
) -> (Fixture, Value) {
    let cell = |value: Option<i64>| value.map_or("NULL".to_owned(), |v| v.to_string());
    let mut setup = vec![format!("CREATE TABLE {table} (k BIGINT, v BIGINT)")];
    let values: Vec<_> = (1..=rows)
        .map(|i| format!("({},{})", cell(k(i)), cell(count_v(i))))
        .collect();
    setup.extend(
        values
            .chunks(1000)
            .map(|rows| format!("INSERT INTO {table} VALUES {}", rows.join(","))),
    );
    let spec = json!({
        "id": format!("receipt/{table}"),
        "setup": setup,
        "declare_not_null": [format!("{table}.{declared}")],
        "blacklist": ["count", "max"],
        "chunk_rows": 32,
    });
    let mut fixture = fixture;
    fixture.setup(&spec);
    (fixture, spec)
}

/// One grouped statement: `stages` are the shared stages that open with
/// the switch on. `rejected` names the boundary and, at output, the
/// declared NOT NULL slot. `expected` gives
/// the result row of each group.
struct GroupedCase {
    sql: String,
    stages: Vec<&'static str>,
    rejected: Option<Rejection>,
    expected: Vec<Value>,
}

fn grouped_cases(table: &str, groups: &BTreeMap<Option<i64>, Group>) -> Vec<GroupedCase> {
    let rows = |row: &dyn Fn(&Option<i64>, &Group) -> Value| {
        groups.iter().map(|(key, group)| row(key, group)).collect()
    };
    // Stages (#refine:#216): a statement whose select list reorders the
    // aggregate's output keeps a root Projection (the planner removes only
    // an identity one, `eliminate_physical_projection`). That Projection
    // runs in the aggregate's segment (#refine:#189): fused into the COUNT
    // route's CountProjection when `build_count` may project (key-only
    // COUNT(*), statement quota at least the default), otherwise as a member
    // above the HashAgg. `check_shared_opens` counts both as the aggregate
    // and a Projection, so both give the same list.
    vec![
        // The COUNT key route.
        GroupedCase {
            sql: format!("SELECT /*+ HASH_AGG() */ k AS k, COUNT(*) AS n FROM {table} GROUP BY k"),
            stages: vec!["COUNT", "Projection"],
            rejected: Some(Rejection::Output(0)),
            expected: rows(&|key, group| json!([key, group.rows])),
        },
        GroupedCase {
            sql: format!("SELECT /*+ HASH_AGG() */ k AS k, COUNT(k) AS n FROM {table} GROUP BY k"),
            stages: vec!["COUNT", "Projection"],
            rejected: Some(Rejection::Output(0)),
            expected: rows(&|key, group| json!([key, group.keys])),
        },
        // The typed HashAgg route: the NULL key forms a NULL group, which
        // the host rejects where it receives it in the NOT NULL `k`. Before
        // the key took its NULLs from the page, the page was refused at
        // input ("HashAgg input: NullabilityViolation").
        GroupedCase {
            sql: format!(
                "SELECT /*+ HASH_AGG() */ k, COUNT(*) AS n, MAX(v) AS m FROM {table} GROUP BY k"
            ),
            stages: vec!["HashAgg", "Projection"],
            rejected: Some(Rejection::Output(0)),
            expected: rows(&|key, group| json!([key, group.rows, group.max])),
        },
        // The key is not output: the NULL group's row reaches the host.
        GroupedCase {
            sql: format!("SELECT /*+ HASH_AGG() */ COUNT(*) AS n FROM {table} GROUP BY k"),
            stages: vec!["HashAgg"],
            rejected: None,
            expected: rows(&|_, group| json!([group.rows])),
        },
        GroupedCase {
            sql: format!(
                "SELECT /*+ HASH_AGG() */ COUNT(*) AS n, MAX(v) AS m FROM {table} GROUP BY k"
            ),
            stages: vec!["HashAgg"],
            rejected: None,
            expected: rows(&|_, group| json!([group.rows, group.max])),
        },
    ]
}

fn check_grouped(label: &str, case: &GroupedCase, observed: &Observed, enabled: bool) {
    let sql = &case.sql;
    let stages: &[&str] = if enabled { &case.stages } else { &[] };
    check_shared_opens(&observed.events, stages, &format!("{label}: {sql}"));
    if let Some(rejection) = case.rejected.filter(|_| enabled) {
        assert!(
            observed
                .error
                .as_deref()
                .is_some_and(|text| text.contains(rejection.error(true))),
            "{label}: {sql}: unexpected rejection {:?}",
            observed.error
        );
        if let Rejection::Output(_) = rejection {
            // In particular, typed ANY_VALUE(v) hands the NULL to write_page.
            // It must not claim that a push Projection rejected its own output.
            assert!(
                !observed
                    .error
                    .as_deref()
                    .unwrap()
                    .contains("expression projection:"),
                "{label}: {sql}: misattributed rejection {:?}",
                observed.error
            );
        }
        assert!(
            rejection.accepts(&case.expected, &observed.rows, true),
            "{label}: {sql}: delivered {:?}",
            observed.rows
        );
    } else {
        assert_eq!(observed.error, None, "{label}: {sql}: terminal");
        assert_eq!(
            sorted(observed.rows.clone()),
            sorted(case.expected.clone()),
            "{label}: {sql}: rows"
        );
    }
}

/// The COUNT key and typed HashAgg routes, resident.
#[test]
fn grouped_null_key_checks_declared_not_null_at_receipt() {
    let enabled = switch("TIDB_TIFORTH_ENABLED");
    let (fixture, spec) = count_fixture("count_receipt", COUNT_ROWS, count_k, "k");
    let groups = count_groups(COUNT_ROWS, count_k);
    assert!(groups.contains_key(&None));
    for case in grouped_cases("count_receipt", &groups) {
        let observed = observe(&fixture, &spec, &case.sql);
        check_grouped("resident", &case, &observed, enabled);
    }
    // Two keys: the NOT NULL k takes its NULLs from the page whether or
    // not it is output (every aggregate input is nullable, `bind_typed`).
    let mut pairs = BTreeMap::<_, i64>::new();
    for i in 1..=COUNT_ROWS {
        *pairs.entry((count_k(i), count_v(i))).or_default() += 1;
    }
    let both = [
        GroupedCase {
            sql: "SELECT /*+ HASH_AGG() */ k, v, COUNT(*) AS n FROM count_receipt GROUP BY k, v"
                .to_owned(),
            stages: vec!["HashAgg", "Projection"],
            rejected: Some(Rejection::Output(0)),
            expected: pairs.iter().map(|((k, v), n)| json!([k, v, n])).collect(),
        },
        GroupedCase {
            sql: "SELECT /*+ HASH_AGG() */ v, COUNT(*) AS n FROM count_receipt GROUP BY k, v"
                .to_owned(),
            stages: vec!["HashAgg", "Projection"],
            rejected: None,
            expected: pairs.iter().map(|((_, v), n)| json!([v, n])).collect(),
        },
    ];
    for case in both {
        let observed = observe(&fixture, &spec, &case.sql);
        check_grouped("two keys", &case, &observed, enabled);
    }
}

/// The bounded GROUP_CONCAT route (TiForth's GlobalGroupConcat over a
/// bounded ordered read) over `s`, declared NOT NULL, which stores NULLs at
/// ids 3 and 6. GROUP_CONCAT skips a NULL argument, and its result is
/// nullable, so no row the host receives violates a declaration: every
/// statement returns Go's rows, with no error. Before the aggregate read
/// `s` as nullable, a NULL that reached it failed the statement at input
/// ("HashAgg input: NullabilityViolation").
#[test]
fn ordered_group_concat_skips_a_stored_null_argument() {
    let enabled = switch("TIDB_TIFORTH_ENABLED");
    let spec = json!({
        "id": "receipt/group_concat_receipt",
        "setup": [
            "CREATE TABLE group_concat_receipt (id BIGINT PRIMARY KEY, s VARCHAR(10))",
            "INSERT INTO group_concat_receipt VALUES \
             (1,'b'),(2,'a'),(3,NULL),(4,'d'),(5,'c'),(6,NULL),(7,'e')",
        ],
        "declare_not_null": ["group_concat_receipt.s"],
        "chunk_rows": 32,
    });
    let mut fixture = Fixture::new();
    fixture.setup(&spec);
    let bounded = |order: &str, filter: &str, limit: u32| {
        format!(
            "SELECT /*+ HASH_AGG() */ GROUP_CONCAT(s ORDER BY s{order}) AS c FROM \
             (SELECT s FROM group_concat_receipt{filter} ORDER BY id LIMIT {limit}) x"
        )
    };
    // MySQL's GROUP_CONCAT ignores NULL values and returns NULL when no
    // value is left; Go TiDB returns the same.
    let cases = [
        // Ids 1..=6: 'b', 'a', NULL, 'd', 'c', NULL. Go returns "a,b,c,d".
        (bounded("", "", 6), json!([["a,b,c,d"]])),
        // The same rows descending. Go returns "d,c,b,a".
        (bounded(" DESC", "", 6), json!([["d,c,b,a"]])),
        // The LIMIT stops before id 3's NULL. Go returns "a,b".
        (bounded("", "", 2), json!([["a,b"]])),
        // Only id 3, whose s is NULL. Go returns NULL.
        (bounded("", " WHERE id >= 3", 1), json!([[null]])),
    ];
    for (sql, expected) in cases {
        let observed = observe(&fixture, &spec, &sql);
        // The LIMIT that bounds the aggregate's input runs in its segment.
        let stages: &[&str] = if enabled { &["HashAgg", "Limit"] } else { &[] };
        check_shared_opens(&observed.events, stages, &sql);
        assert_eq!(observed.error, None, "{sql}: terminal");
        assert_eq!(Value::Array(observed.rows), expected, "{sql}: rows");
    }
}

// Enough groups that the aggregate holds most of the statement's memory,
// as in the tasked COUNT fixture (host_parity_count_quota.rs): each key
// four times; every 100th row stores a NULL key. Each statement then reruns
// under the same route switch at its resident peak less half its HashAgg
// tracker's resident peak: the aggregate's state cannot reach its resident
// size, so the spill action fires, and the memory no spill releases (the
// reader's response, the child chunk) keeps the room it had resident.
const SPILL_ROWS: i64 = 24_000;
const SPILL_KEYS: i64 = 6_000;

fn spill_k(i: i64) -> Option<i64> {
    (i % 100 != 0).then_some((i * 7919) % SPILL_KEYS)
}

/// The same routes when the native serial spill action spills: each
/// delegated run writes spill runs, and the key-dropping ones restore them.
/// A NULL key is checked where the host receives its group, after the
/// aggregate consumed and spilled all its input.
#[test]
fn grouped_null_key_checks_declared_not_null_after_spill() {
    let enabled = switch("TIDB_TIFORTH_ENABLED");
    // The replay scripts name the native temporary space; alone, the test
    // spills to its own directory.
    let dir = tempfile::tempdir().unwrap();
    let path =
        env::var_os("TIFORTH_UNIT_SPILL_PATH").map_or_else(|| dir.path().to_owned(), Into::into);
    let (fixture, mut spec) = count_fixture_in(
        Fixture::with_spill_path(Some(path)),
        "count_spill_receipt",
        SPILL_ROWS,
        spill_k,
        "k",
    );
    spec["spill"] = json!(true);
    let groups = count_groups(SPILL_ROWS, spill_k);
    // Go TiDB 455ad14a's rows for these statements over the same table
    // (testdata/declared_receipt_spill_go.py).
    let go: Value =
        serde_json::from_str(include_str!("../testdata/declared_receipt_spill_go.json")).unwrap();
    for case in grouped_cases("count_spill_receipt", &groups) {
        let resident = observe(&fixture, &spec, &case.sql);
        assert!(
            resident.agg_peak > 0,
            "{}: no HashAgg tracker peak in {} resident",
            case.sql,
            resident.peak
        );
        let mut spec = spec.clone();
        // Spill must release at least half the aggregate's resident state.
        let quota = resident.peak - resident.agg_peak / 2;
        spec["quota"] = json!(quota);
        let observed = observe(&fixture, &spec, &case.sql);
        check_grouped("spill", &case, &observed, enabled);
        // Both arms spill at this quota, and return the resident rows.
        assert!(
            resident.disk_peak == 0 && observed.disk_peak > 0,
            "{}: disk peaks {} resident, {} at {quota} of {} (HashAgg {})",
            case.sql,
            resident.disk_peak,
            observed.disk_peak,
            resident.peak,
            resident.agg_peak
        );
        // A rejected statement may deliver a different prefix before the
        // rejection: only its error must match. Every other one returns the
        // resident rows, which equal Go TiDB's (quota-independent) rows.
        assert_eq!(observed.error, resident.error, "{}", case.sql);
        if resident.error.is_none() {
            assert_eq!(
                sorted(observed.rows.clone()),
                sorted(resident.rows.clone()),
                "{}",
                case.sql
            );
            let record = go["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|record| record["sql"] == case.sql.as_str())
                .unwrap_or_else(|| panic!("{}: no Go record", case.sql));
            assert_eq!(record["error"], Value::Null, "{}", case.sql);
            assert_eq!(
                sorted(observed.rows.clone()),
                sorted(record["rows"].as_array().unwrap().clone()),
                "{}: Go TiDB {}",
                case.sql,
                go["go_tidb"]
            );
        }
        if enabled {
            let writes: usize = observed
                .events
                .iter()
                .filter_map(|event| event.strip_prefix("TiForth BP native spill aggregate="))
                .flat_map(|event| event.split_whitespace())
                .filter_map(|entry| entry.strip_prefix("writes="))
                .map(|writes| writes.parse::<usize>().unwrap())
                .sum();
            assert!(
                writes > 0,
                "{}: no spill at {quota} of {}: {:?}",
                case.sql,
                resident.peak,
                observed.events
            );
        }
    }
}

// Every row with a NULL v (each tenth) is in group 9 or, at row 90, the NULL
// group: COUNT(v) is 0 there.
fn argument_k(i: i64) -> Option<i64> {
    match i {
        90 => None,
        _ if i % 10 == 0 => Some(9),
        _ => Some(i % 7),
    }
}

/// COUNT of a non-key column declared NOT NULL that stores a NULL counts
/// only its non-NULL rows, as Go TiDB 455ad14a does (`[9, 0]` and
/// `[NULL, 0]`), both natively and on the COUNT key route.
#[test]
fn count_argument_counts_its_non_null_rows() {
    let enabled = switch("TIDB_TIFORTH_ENABLED");
    let (fixture, spec) = count_fixture("count_argument", COUNT_ROWS, argument_k, "v");
    let groups = count_groups(COUNT_ROWS, argument_k);
    assert_eq!(groups[&Some(9)].values, 0);
    let case = GroupedCase {
        sql: "SELECT /*+ HASH_AGG() */ k AS k, COUNT(v) AS n FROM count_argument GROUP BY k"
            .to_owned(),
        stages: vec!["COUNT", "Projection"],
        rejected: None,
        expected: groups
            .iter()
            .map(|(key, group)| json!([key, group.values]))
            .collect(),
    };
    let observed = observe(&fixture, &spec, &case.sql);
    check_grouped("argument", &case, &observed, enabled);
}

struct ArgumentFixtures {
    // v declared NOT NULL: every group has a non-NULL v.
    mixed: (Fixture, Value),
    // v declared NOT NULL: group 9 and the NULL group have only NULL v.
    empty: (Fixture, Value),
    // k declared NOT NULL.
    keyed: (Fixture, Value),
    // v declared NOT NULL; group 2 stores only NULL v, each other group
    // one v.
    firstrow: (Fixture, Value),
}

fn argument_fixtures() -> ArgumentFixtures {
    ArgumentFixtures {
        mixed: count_fixture("argument_mixed", COUNT_ROWS, count_k, "v"),
        empty: count_fixture("count_argument", COUNT_ROWS, argument_k, "v"),
        keyed: count_fixture("stream_receipt", COUNT_ROWS, count_k, "k"),
        firstrow: firstrow_fixture(),
    }
}

/// `firstrow_receipt (k, v)`, 30 rows, k = i % 3, v declared NOT NULL: group
/// 2 stores only NULL v, groups 0 and 1 the v 0 and 10.
fn firstrow_fixture() -> (Fixture, Value) {
    let values = (1..=30)
        .map(|i| {
            let k = i % 3;
            let v = if k == 2 {
                "NULL".to_owned()
            } else {
                (k * 10).to_string()
            };
            format!("({k},{v})")
        })
        .collect::<Vec<_>>()
        .join(",");
    let spec = json!({
        "id": "receipt/firstrow_receipt",
        "setup": [
            "CREATE TABLE firstrow_receipt (k BIGINT, v BIGINT)",
            format!("INSERT INTO firstrow_receipt VALUES {values}"),
        ],
        "declare_not_null": ["firstrow_receipt.v"],
        "blacklist": ["count", "max", "firstrow"],
        "chunk_rows": 32,
    });
    let mut firstrow = Fixture::new();
    firstrow.setup(&spec);
    (firstrow, spec)
}

/// The statements of one aggregate route, under `hint`: `stage` opens for
/// a grouped statement, with a Projection where its select list reorders
/// the aggregate's output, and `scalar` for one without GROUP BY. Each case
/// names its fixture.
fn argument_cases<'a>(
    fixtures: &'a ArgumentFixtures,
    hint: &str,
    stage: &'static str,
    scalar: &'static str,
) -> Vec<(&'a (Fixture, Value), GroupedCase)> {
    let rows = |groups: &BTreeMap<Option<i64>, Group>,
                row: &dyn Fn(&Option<i64>, &Group) -> Value| {
        groups.iter().map(|(key, group)| row(key, group)).collect()
    };
    let mixed = count_groups(COUNT_ROWS, count_k);
    let total: i64 = mixed.values().map(|group| group.values).sum();
    let max = mixed.values().filter_map(|group| group.max).max();
    let empty = count_groups(COUNT_ROWS, argument_k);
    vec![
        // The NULL reaches ANY_VALUE(v), which keeps v's NOT NULL
        // declaration under GROUP BY (Go returns [2, NULL]).
        (
            &fixtures.firstrow,
            GroupedCase {
                sql: format!(
                    "SELECT /*+ {hint}() */ k, ANY_VALUE(v) AS a FROM firstrow_receipt GROUP BY k"
                ),
                stages: vec![stage],
                rejected: Some(Rejection::Output(1)),
                expected: vec![json!([0, 0]), json!([1, 10]), json!([2, null])],
            },
        ),
        // A NULL argument the aggregate skips.
        (
            &fixtures.mixed,
            GroupedCase {
                sql: format!(
                    "SELECT /*+ {hint}() */ k, COUNT(v) AS n, MAX(v) AS m FROM argument_mixed GROUP BY k"
                ),
                stages: vec![stage, "Projection"],
                rejected: None,
                expected: rows(&mixed, &|key, group| json!([key, group.values, group.max])),
            },
        ),
        (
            &fixtures.mixed,
            GroupedCase {
                sql: format!(
                    "SELECT /*+ {hint}() */ COUNT(v) AS n, MAX(v) AS m FROM argument_mixed"
                ),
                stages: vec![scalar],
                rejected: None,
                expected: vec![json!([total, max])],
            },
        ),
        // A group of only NULL arguments: MAX(v) is NULL, which its
        // nullable declaration admits (Go returns [9, 0, NULL]).
        (
            &fixtures.empty,
            GroupedCase {
                sql: format!(
                    "SELECT /*+ {hint}() */ k, COUNT(v) AS n, MAX(v) AS m FROM count_argument GROUP BY k"
                ),
                stages: vec![stage, "Projection"],
                rejected: None,
                expected: rows(&empty, &|key, group| json!([key, group.values, group.max])),
            },
        ),
    ]
}

fn check_argument_cases(cases: Vec<(&(Fixture, Value), GroupedCase)>, enabled: bool) {
    for ((fixture, spec), case) in cases {
        let observed = observe(fixture, spec, &case.sql);
        check_grouped("arguments", &case, &observed, enabled);
    }
}

/// The typed HashAgg and ScalarAgg routes over a NOT NULL argument that
/// stores a NULL read it as native does and check the declared result at
/// receipt. Rows equal native's, which follow Go's semantics: COUNT and
/// MAX skip the NULL.
#[test]
fn hash_aggregates_check_declared_not_null_arguments_at_receipt() {
    let enabled = switch("TIDB_TIFORTH_ENABLED");
    let fixtures = argument_fixtures();
    check_argument_cases(
        argument_cases(&fixtures, "HASH_AGG", "HashAgg", "HashAgg"),
        enabled,
    );
}

/// The StreamAgg route (OrderedAgg, and ScalarAgg without GROUP BY): the
/// same argument cases, and a NOT NULL key that stores a NULL, with and
/// without the key in the result.
#[test]
fn stream_aggregates_check_declared_not_null_at_receipt() {
    let enabled = switch("TIDB_TIFORTH_ENABLED");
    let fixtures = argument_fixtures();
    let mut cases = argument_cases(&fixtures, "STREAM_AGG", "OrderedAgg", "ScalarAgg");
    let keyed = count_groups(COUNT_ROWS, count_k);
    cases.push((
        &fixtures.keyed,
        GroupedCase {
            sql: "SELECT /*+ STREAM_AGG() */ k, COUNT(*) AS n FROM stream_receipt GROUP BY k"
                .to_owned(),
            stages: vec!["OrderedAgg", "Projection"],
            rejected: Some(Rejection::Output(0)),
            expected: keyed
                .iter()
                .map(|(key, group)| json!([key, group.rows]))
                .collect(),
        },
    ));
    cases.push((
        &fixtures.keyed,
        GroupedCase {
            sql: "SELECT /*+ STREAM_AGG() */ COUNT(*) AS n FROM stream_receipt GROUP BY k"
                .to_owned(),
            stages: vec!["OrderedAgg"],
            rejected: None,
            expected: keyed.values().map(|group| json!([group.rows])).collect(),
        },
    ));
    check_argument_cases(cases, enabled);
}

/// The typed HashAgg route's `k, ANY_VALUE(v)` over `firstrow_receipt`
/// (`firstrow_fixture`), read through the native operator `child`: `sql`
/// keeps `firstrow_receipt.v`'s declared NOT NULL up to ANY_VALUE(v), which
/// keeps it under GROUP BY, and group 2's NULL reaches it. Switch off, the
/// rows are native's, as Go's: `[2, NULL]` included. Switch on, the host
/// rejects that row at receipt with `NullabilityViolation`
/// (docs/requirements.md#declared-not-null-at-host-receipt). Either way the
/// route receipt names `child` native, so the aggregate's input is that
/// native operator, not a stored read (#refine:#155).
fn check_any_value_above_native(child: &str, sql: &str, fixture: &Fixture, spec: &Value) {
    check_any_value_above(child, "native", vec!["HashAgg"], sql, fixture, spec);
}

/// [`check_any_value_above_native`] over a `child` that runs on `engine`
/// with the switch on, among the segment's `stages`.
fn check_any_value_above(
    child: &str,
    engine: &str,
    stages: Vec<&'static str>,
    sql: &str,
    fixture: &Fixture,
    spec: &Value,
) {
    let enabled = switch("TIDB_TIFORTH_ENABLED");
    let case = GroupedCase {
        sql: sql.to_owned(),
        stages,
        rejected: Some(Rejection::Output(1)),
        expected: vec![json!([0, 0]), json!([1, 10]), json!([2, null])],
    };
    let (observed, routes) = crate::driver::capture_routes(|| observe(fixture, spec, sql));
    let table: Vec<_> = routes
        .iter()
        .map(|route| {
            format!(
                "{} {} {} {:?}",
                route.node, route.operator, route.engine, route.reason
            )
        })
        .collect();
    let engines = |operator: &str| -> Vec<&'static str> {
        routes
            .iter()
            .filter(|route| route.operator == operator)
            .map(|route| route.engine)
            .collect()
    };
    let children = engines(child);
    let engine = if enabled { engine } else { "native" };
    assert!(
        !children.is_empty() && children.iter().all(|&actual| actual == engine),
        "{sql}: no {engine} {child} under the aggregate in\n{}",
        table.join("\n")
    );
    let aggregate = if enabled { "tiforth" } else { "native" };
    assert!(
        engines("HashAgg").contains(&aggregate),
        "{sql}: no HashAgg {aggregate} in\n{}",
        table.join("\n")
    );
    check_grouped(child, &case, &observed, enabled);
}

/// A native root Selection under the typed HashAgg route. The Selection
/// stays in TiDB (`lt` is not pushed to the coprocessor) and native (the
/// TiForth catalog declines `intervalint`, so `bind_selection` refuses it), and
/// keeps every row, group 2's NULL v included. The aggregate reads a
/// SelectionExec, not a stored read (TableReader, IndexReader or
/// IndexLookUp): before every route took the plan's nullability, its
/// outputs were declared nullable over such a child and `[2, NULL]` reached
/// the host unchecked; now the host rejects it at receipt
/// (docs/requirements.md#declared-not-null-at-host-receipt, #refine:#155).
#[test]
fn hash_agg_over_a_native_selection_checks_declared_not_null_at_receipt() {
    let (fixture, mut spec) = firstrow_fixture();
    spec["blacklist"].as_array_mut().unwrap().push(json!("lt"));
    check_any_value_above_native(
        "Selection",
        "SELECT /*+ HASH_AGG() */ k, ANY_VALUE(v) AS a FROM firstrow_receipt \
         WHERE INTERVAL(k, 1) < 10 GROUP BY k",
        &fixture,
        &spec,
    );
}

/// A root Limit under the typed HashAgg route: LIMIT 100 keeps all 30 rows,
/// group 2's NULL v included. The Limit is one of the aggregate's input
/// pipes (#refine:#189), and its rows, NULL included, reach the aggregate
/// unchecked; the host rejects `[2, NULL]` at receipt
/// (docs/requirements.md#declared-not-null-at-host-receipt, #refine:#155).
#[test]
fn hash_agg_over_a_limit_checks_declared_not_null_at_receipt() {
    let (fixture, spec) = firstrow_fixture();
    check_any_value_above(
        "Limit",
        "tiforth",
        vec!["Limit", "HashAgg"],
        "SELECT /*+ HASH_AGG() */ k, ANY_VALUE(v) AS a FROM \
         (SELECT k, v FROM firstrow_receipt LIMIT 100) x GROUP BY k",
        &fixture,
        &spec,
    );
}

/// A native root TopN under the typed HashAgg route: ORDER BY k LIMIT 100
/// keeps all 30 rows, group 2's NULL v included. TopN has no TiForth route,
/// and the aggregate reads a TopNExec, not a stored read (TableReader,
/// IndexReader or IndexLookUp): before every route took the plan's
/// nullability, its outputs were declared nullable over such a child and
/// `[2, NULL]` reached the host unchecked; now the host rejects it at
/// receipt (docs/requirements.md#declared-not-null-at-host-receipt,
/// #refine:#155).
#[test]
fn hash_agg_over_a_native_top_n_checks_declared_not_null_at_receipt() {
    let (fixture, spec) = firstrow_fixture();
    check_any_value_above_native(
        "TopN",
        "SELECT /*+ HASH_AGG() */ k, ANY_VALUE(v) AS a FROM \
         (SELECT k, v FROM firstrow_receipt ORDER BY k LIMIT 100) x GROUP BY k",
        &fixture,
        &spec,
    );
}

/// A native inner HashJoin under the typed HashAgg route: the self-join on
/// k keeps every row of `l` (each k matches ten rows of `r`), group 2's
/// NULL `l.v` included, and an inner join keeps `l.v`'s NOT NULL. The join
/// stays native (the TiForth HashJoin route needs two-column readers on both
/// sides; `r` reads only k), and the aggregate reads a HashJoinExec, not a
/// stored read (TableReader, IndexReader or IndexLookUp): before every
/// route took the plan's nullability, its outputs were declared nullable
/// over such a child and `[2, NULL]` reached the host unchecked; now the
/// host rejects it at receipt
/// (docs/requirements.md#declared-not-null-at-host-receipt, #refine:#155).
/// Not a LEFT JOIN: under a duplicate-agnostic aggregate of outer columns
/// the planner eliminates it.
#[test]
fn hash_agg_over_a_native_hash_join_checks_declared_not_null_at_receipt() {
    let (fixture, spec) = firstrow_fixture();
    check_any_value_above_native(
        "HashJoin",
        "SELECT /*+ HASH_AGG(), HASH_JOIN(l, r) */ l.k, ANY_VALUE(l.v) AS a \
         FROM firstrow_receipt l JOIN firstrow_receipt r ON l.k = r.k GROUP BY l.k",
        &fixture,
        &spec,
    );
}

/// A native Window under the typed HashAgg route: RANK() passes every row
/// and column through, group 2's NULL v included. The window stays native
/// (TiForth's window binds only ROW_NUMBER and JSON_ARRAYAGG), and the
/// aggregate reads a WindowExec, not a stored read (TableReader,
/// IndexReader or IndexLookUp): before every route took the plan's
/// nullability, its outputs were declared nullable over such a child and
/// `[2, NULL]` reached the host unchecked; now the host rejects it at
/// receipt (docs/requirements.md#declared-not-null-at-host-receipt,
/// #refine:#155). The window's result is not read; column pruning keeps the
/// window (Go `LogicalWindow.PruneColumns`).
#[test]
fn hash_agg_over_a_native_window_checks_declared_not_null_at_receipt() {
    let (fixture, spec) = firstrow_fixture();
    check_any_value_above_native(
        "Window",
        "SELECT /*+ HASH_AGG() */ k, ANY_VALUE(v) AS a FROM \
         (SELECT k, v, RANK() OVER (ORDER BY k) AS r FROM firstrow_receipt) w GROUP BY k",
        &fixture,
        &spec,
    );
}

const WINDOW_ROWS: i64 = 64;

// Row 30 stores a NULL in v, in the first 32-row reader page.
fn window_v(id: i64) -> Option<i64> {
    (id != 30).then_some(id * 3)
}

/// The window route (I4): JSON_ARRAYAGG over a RANGE frame on the ordered
/// reader, whose argument `v`, declared NOT NULL, stores a NULL at id 30.
/// TiForth's window admits only pages of its bound input; that input
/// declares every field nullable (`WindowBinding::input`), so the NULL is
/// SQL NULL inside the fragment. The host receives only the window
/// column from TiForth and checks only its declaration
/// (docs/requirements.md#declared-not-null-at-host-receipt,
/// `write_page_column`); `g`, `id` and `v` are the native read's own cells,
/// as the native window aliases them (#229), so id 30's NULL `v` comes back
/// as Go returns it. As the native window, each Next returns one reader
/// page, whatever the LIMIT above asks for: a LIMIT that stops before id
/// 30, in its page, returns Go's rows too.
///
/// Before the window bound a nullable input, the first reader page, which holds
/// id 30, was refused at the window's input ("input schema differs from
/// bound schema"). Before #229 the route converted `v` out of TiForth, and
/// the statement that delivered id 30 failed with NullabilityViolation,
/// where Go returns it.
#[test]
fn window_range_frame_checks_declared_not_null_at_receipt() {
    use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
    let enabled = switch("TIDB_TIFORTH_ENABLED");
    let values = (1..=WINDOW_ROWS)
        .map(|id| {
            let v = window_v(id).map_or("NULL".to_owned(), |v| v.to_string());
            format!("(1,{id},{v})")
        })
        .collect::<Vec<_>>()
        .join(",");
    let spec = json!({
        "id": "receipt/window",
        "setup": [
            "CREATE TABLE window_receipt (g BIGINT NOT NULL, id BIGINT NOT NULL, v BIGINT, \
             PRIMARY KEY (g, id) CLUSTERED)",
            format!("INSERT INTO window_receipt VALUES {values}"),
        ],
        "declare_not_null": ["window_receipt.v"],
        "chunk_rows": 32,
    });
    let mut fixture = Fixture::new();
    fixture.setup(&spec);
    // The window's order is the reader's (g, id), so the route reads the
    // ordered reader; its frame is RANGE over id, `n` the frame's size,
    // JSON_ARRAYAGG keeping a NULL `v` as a JSON null.
    let sql = |limit: &str| {
        format!(
            "SELECT g, id, v, JSON_LENGTH(JSON_ARRAYAGG(v) OVER (PARTITION BY g ORDER BY id \
             RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING)) AS n FROM window_receipt \
             ORDER BY g, id{limit}"
        )
    };
    let row = |id: i64| {
        let n = if id == 1 || id == WINDOW_ROWS { 2 } else { 3 };
        json!([1, id, window_v(id), n])
    };
    // (SQL, expected rows): Go's, id 30's NULL `v` included where returned.
    let cases = [
        // The LIMIT stops at id 20, before the NULL row, in its page.
        (sql(" LIMIT 20"), (1..=20).map(row).collect::<Vec<_>>()),
        // The LIMIT stops at id 35, past the NULL row.
        (sql(" LIMIT 35"), (1..=35).map(row).collect()),
        // Every row.
        (sql(""), (1..=WINDOW_ROWS).map(row).collect()),
    ];
    for (sql, expected) in cases {
        // One window task, as the window route takes it.
        let ctx = fixture.ctx(&spec);
        let mut env = ctx.optimizer_cost_env().clone();
        env.session.shuffle_options.window_concurrency = 1;
        let observed = observe_in(&fixture, ctx.with_optimizer_cost_env(env), &sql);
        // The LIMIT over the window is a segment of its own.
        let stages: &[&str] = match (enabled, sql.contains("LIMIT")) {
            (false, _) => &[],
            (true, false) => &["Push"],
            (true, true) => &["Push", "Limit"],
        };
        check_shared_opens(&observed.events, stages, &sql);
        assert_eq!(
            observed
                .events
                .iter()
                .any(|event| event.starts_with("window range compare ")),
            enabled,
            "{sql}: the RANGE frame was not bound on the window route: {:?}",
            observed.events
        );
        assert_eq!(observed.error, None, "{sql}: terminal");
        assert_eq!(observed.rows, expected, "{sql}: rows");
    }
}

/// A UNION ALL column over a NULL arm returns Go's rows and column metadata.
/// Go 455ad14a declares that column nullable (the NULL arm's cast clears
/// the shared union type's NOT NULL, `BuildCastFunctionWithCheck`); Rust
/// TiDB's planner keeps NOT NULL there, a native defect (#refine:#252). Under
/// that NOT NULL the route declares its output NOT NULL, as every route
/// declares the plan's nullability, so with the switch on the NULL row is
/// rejected at receipt (docs/requirements.md#declared-not-null-at-host-receipt):
/// a known switch-on failure until #252 is fixed, when this passes as is.
#[test]
fn a_union_child_keeps_the_native_rows_and_column_metadata() {
    let spec = json!({"id": "declared/union-child", "setup": [
        "CREATE TABLE un (a BIGINT NOT NULL, s VARCHAR(8) NOT NULL)",
        "INSERT INTO un VALUES (1,'x'),(2,'y'),(2,'y')",
    ]});
    let mut fixture = Fixture::new();
    fixture.setup(&spec);
    let union = "(select a from un union all select null) x";
    let cases = [
        ("select null as a union (select 'abc') order by a".to_owned(), "HashAgg"),
        ("select greatest(cast('2020-01-01 01:01:01' as datetime), cast('2019-01-01 01:01:01' as datetime)) union select null".to_owned(), "HashAgg"),
        ("select a, s from un union select null, 'z' order by a, s".to_owned(), "HashAgg"),
        (format!("select x.a, count(*) from {union} group by x.a order by x.a"), "HashAgg"),
        // A Projection directly over the UNION ALL. The planner pushes a
        // filter into every UNION ALL arm, so a Selection reads the UNION
        // ALL's column through a LIMIT that keeps the filter above it.
        (format!("select x.a + 1 from {union}"), "Projection"),
        (format!("select y.a from (select x.a from {union} limit 100) y where y.a is null or y.a > 1"), "Selection"),
        // The route's nullable result under a native Sort and Window that
        // the plan declares NOT NULL.
        (format!("select x.a + 1 as b from {union} order by b"), "Projection"),
        (format!("select y.b, row_number() over (order by y.b) as r from (select x.a + 1 as b from {union}) y"), "Projection"),
    ];
    for (sql, operator) in &cases {
        let mut seen = Vec::new();
        for enabled in [false, true] {
            fixture.session.set_tiforth_enabled(enabled);
            let ctx = fixture.ctx(&spec);
            let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
            let (result, routes) = crate::driver::capture_routes(|| {
                collect_query(
                    sql,
                    &fixture,
                    &ctx,
                    false,
                    &mut fields,
                    &mut rows,
                    &mut chunks,
                )
            });
            ctx.statement_memory().finish_statement();
            let table: Vec<_> = routes
                .iter()
                .map(|route| {
                    format!(
                        "{} {} {} {:?}",
                        route.node, route.operator, route.engine, route.reason
                    )
                })
                .collect();
            result.unwrap_or_else(|error| {
                panic!(
                    "{sql} (switch {enabled}): {error:?}\nroutes:\n{}",
                    table.join("\n")
                )
            });
            let expected = if enabled { "tiforth" } else { "native" };
            assert!(
                routes
                    .iter()
                    .any(|route| route.operator == *operator && route.engine == expected),
                "{sql} (switch {enabled}): no {operator} {expected} in\n{}",
                table.join("\n")
            );
            seen.push((fields, rows));
        }
        assert_eq!(seen[1].0, seen[0].0, "{sql}: column metadata on vs off");
        // Without ORDER BY the group order may differ; the multiset may not.
        assert_eq!(
            sorted(seen[1].1.clone()),
            sorted(seen[0].1.clone()),
            "{sql}: rows on vs off"
        );
    }
    fixture.session.set_tiforth_enabled(false);
}
