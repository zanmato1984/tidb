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
use super::{EVENTS, Fixture, check_shared_opens, collect_query};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::env;

struct Observed {
    rows: Vec<Value>,
    error: Option<String>,
    events: Vec<String>,
}

fn observe(fixture: &Fixture, spec: &Value, sql: &str) -> Observed {
    let ctx = fixture.ctx(spec);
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
    ctx.statement_memory().finish_statement();
    Observed {
        rows,
        error,
        events,
    }
}

/// Whether the route switch `name` (`off` or `on`) delegates.
fn switch(name: &str) -> bool {
    let mode = env::var(name).unwrap_or_else(|_| panic!("set {name} to off or on"));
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
    Input,
    Output(usize),
}

impl Rejection {
    fn accepts(self, expected: &[Value], rows: &[Value], unordered: bool) -> bool {
        let Self::Output(slot) = self else {
            return rows.is_empty();
        };
        if rows.len() >= expected.len() || rows.iter().any(|row| row[slot].is_null()) {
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
            Self::Input => "HashAgg input: NullabilityViolation",
            Self::Output(_) if unordered => "TiForth SQL fragment output: NullabilityViolation",
            Self::Output(_) => "NullabilityViolation",
        }
    }
}

pub(super) fn check_violation(spec: &Value, rows: &[Value], message: Option<&str>, mode: &str) {
    let id = spec["id"].as_str().unwrap();
    let unordered = spec["unordered"] == true;
    let rejection = if spec["reject_at_input"] == true {
        Rejection::Input
    } else {
        Rejection::Output(
            spec["not_null_slot"]
                .as_u64()
                .expect("NOT NULL output slot") as usize,
        )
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
    assert!(Rejection::Input.accepts(&go, &[], true));
    assert!(!Rejection::Input.accepts(&go, &go[..1], true));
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
    if id == 40 { -1 } else { id }
}

/// The push route: Selection, then Projection, over a table whose handle
/// is not a column (push refuses a PK handle). `gt` stays in TiDB.
#[test]
#[ignore = "run with TIDB_TIFORTH_ENABLED=off and =on"]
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
    let mut fixture = Fixture::new();
    fixture.setup(&spec);
    (fixture, spec)
}

/// One grouped statement: `stage` is the shared stage that opens with the
/// switch on. `rejected` names the boundary and, at output, the
/// declared NOT NULL slot. `expected` gives
/// the result row of each group.
struct GroupedCase {
    sql: String,
    stage: &'static str,
    rejected: Option<Rejection>,
    expected: Vec<Value>,
}

fn grouped_cases(table: &str, groups: &BTreeMap<Option<i64>, Group>) -> Vec<GroupedCase> {
    let rows = |row: &dyn Fn(&Option<i64>, &Group) -> Value| {
        groups.iter().map(|(key, group)| row(key, group)).collect()
    };
    vec![
        // The COUNT key route.
        GroupedCase {
            sql: format!("SELECT /*+ HASH_AGG() */ k AS k, COUNT(*) AS n FROM {table} GROUP BY k"),
            stage: "COUNT",
            rejected: Some(Rejection::Output(0)),
            expected: rows(&|key, group| json!([key, group.rows])),
        },
        GroupedCase {
            sql: format!("SELECT /*+ HASH_AGG() */ k AS k, COUNT(k) AS n FROM {table} GROUP BY k"),
            stage: "COUNT",
            rejected: Some(Rejection::Output(0)),
            expected: rows(&|key, group| json!([key, group.keys])),
        },
        // The typed HashAgg route.
        GroupedCase {
            sql: format!(
                "SELECT /*+ HASH_AGG() */ k, COUNT(*) AS n, MAX(v) AS m FROM {table} GROUP BY k"
            ),
            stage: "HashAgg",
            rejected: Some(Rejection::Input),
            expected: rows(&|key, group| json!([key, group.rows, group.max])),
        },
        // The key is not output: the NULL group's row reaches the host.
        GroupedCase {
            sql: format!("SELECT /*+ HASH_AGG() */ COUNT(*) AS n FROM {table} GROUP BY k"),
            stage: "HashAgg",
            rejected: None,
            expected: rows(&|_, group| json!([group.rows])),
        },
        GroupedCase {
            sql: format!(
                "SELECT /*+ HASH_AGG() */ COUNT(*) AS n, MAX(v) AS m FROM {table} GROUP BY k"
            ),
            stage: "HashAgg",
            rejected: None,
            expected: rows(&|_, group| json!([group.rows, group.max])),
        },
    ]
}

fn check_grouped(label: &str, case: &GroupedCase, observed: &Observed, enabled: bool) {
    let sql = &case.sql;
    let stages: &[&str] = if enabled { &[case.stage] } else { &[] };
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
                !observed.error.as_deref().unwrap().contains("expression projection:"),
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
#[ignore = "run with TIDB_TIFORTH_ENABLED=off and =on"]
fn grouped_null_key_checks_declared_not_null_at_receipt() {
    let enabled = switch("TIDB_TIFORTH_ENABLED");
    let (fixture, spec) = count_fixture("count_receipt", COUNT_ROWS, count_k, "k");
    let groups = count_groups(COUNT_ROWS, count_k);
    assert!(groups.contains_key(&None));
    for case in grouped_cases("count_receipt", &groups) {
        let observed = observe(&fixture, &spec, &case.sql);
        check_grouped("resident", &case, &observed, enabled);
    }
    // Two keys: the NOT NULL k binds its NULL flag only when it is not
    // output (the key layout choice in `bind_resolved`).
    let mut pairs = BTreeMap::<_, i64>::new();
    for i in 1..=COUNT_ROWS {
        *pairs.entry((count_k(i), count_v(i))).or_default() += 1;
    }
    let both = [
        GroupedCase {
            sql: "SELECT /*+ HASH_AGG() */ k, v, COUNT(*) AS n FROM count_receipt GROUP BY k, v"
                .to_owned(),
            stage: "HashAgg",
            rejected: Some(Rejection::Input),
            expected: pairs.iter().map(|((k, v), n)| json!([k, v, n])).collect(),
        },
        GroupedCase {
            sql: "SELECT /*+ HASH_AGG() */ v, COUNT(*) AS n FROM count_receipt GROUP BY k, v"
                .to_owned(),
            stage: "HashAgg",
            rejected: None,
            expected: pairs.iter().map(|((_, v), n)| json!([v, n])).collect(),
        },
    ];
    for case in both {
        let observed = observe(&fixture, &spec, &case.sql);
        check_grouped("two keys", &case, &observed, enabled);
    }
}

// The 513 keys and 48 KiB quota of the native spill fixture
// (count/spill), each key twice; every 100th row stores a NULL key.
const SPILL_ROWS: i64 = 1026;
const SPILL_KEYS: i64 = 513;
const SPILL_QUOTA: i64 = 48 << 10;

fn spill_k(i: i64) -> Option<i64> {
    (i % 100 != 0).then_some((i * 7919) % SPILL_KEYS)
}

/// The same routes when the native serial spill action spills: each
/// delegated run that is not refused at input writes spill runs, and the
/// key-dropping ones restore them.
#[test]
#[ignore = "run with TIDB_TIFORTH_ENABLED=off and =on and TIFORTH_UNIT_SPILL_PATH"]
fn grouped_null_key_checks_declared_not_null_after_spill() {
    let enabled = switch("TIDB_TIFORTH_ENABLED");
    assert!(env::var_os("TIFORTH_UNIT_SPILL_PATH").is_some());
    let (fixture, mut spec) = count_fixture("count_spill_receipt", SPILL_ROWS, spill_k, "k");
    spec["spill"] = json!(true);
    spec["quota"] = json!(SPILL_QUOTA);
    let groups = count_groups(SPILL_ROWS, spill_k);
    for case in grouped_cases("count_spill_receipt", &groups) {
        let observed = observe(&fixture, &spec, &case.sql);
        check_grouped("spill", &case, &observed, enabled);
        // A NULL key refused at input fails the statement before it spills.
        if enabled && case.rejected != Some(Rejection::Input) {
            let writes: usize = observed
                .events
                .iter()
                .filter_map(|event| event.strip_prefix("TiForth BP native spill aggregate="))
                .flat_map(|event| event.split_whitespace())
                .filter_map(|entry| entry.strip_prefix("writes="))
                .map(|writes| writes.parse::<usize>().unwrap())
                .sum();
            assert!(writes > 0, "{}: no spill: {:?}", case.sql, observed.events);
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
#[ignore = "run with TIDB_TIFORTH_ENABLED=off and =on"]
fn count_argument_counts_its_non_null_rows() {
    let enabled = switch("TIDB_TIFORTH_ENABLED");
    let (fixture, spec) = count_fixture("count_argument", COUNT_ROWS, argument_k, "v");
    let groups = count_groups(COUNT_ROWS, argument_k);
    assert_eq!(groups[&Some(9)].values, 0);
    let case = GroupedCase {
        sql: "SELECT /*+ HASH_AGG() */ k AS k, COUNT(v) AS n FROM count_argument GROUP BY k"
            .to_owned(),
        stage: "COUNT",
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
    ArgumentFixtures {
        mixed: count_fixture("argument_mixed", COUNT_ROWS, count_k, "v"),
        empty: count_fixture("count_argument", COUNT_ROWS, argument_k, "v"),
        keyed: count_fixture("stream_receipt", COUNT_ROWS, count_k, "k"),
        firstrow: (firstrow, spec),
    }
}

/// The statements of one aggregate route, under `hint`: `stage` opens for
/// a grouped statement and `scalar` for one without GROUP BY. Each case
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
                stage,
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
                stage,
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
                stage: scalar,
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
                stage,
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
#[ignore = "run with TIDB_TIFORTH_ENABLED=off and =on"]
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
#[ignore = "run with TIDB_TIFORTH_ENABLED=off and =on"]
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
            stage: "OrderedAgg",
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
            stage: "OrderedAgg",
            rejected: None,
            expected: keyed.values().map(|group| json!([group.rows])).collect(),
        },
    ));
    check_argument_cases(cases, enabled);
}

/// Inputs that are not stored table columns are declared nullable inside
/// TiForth, and a result TiForth infers nullable binds even where the plan
/// declares NOT NULL (#refine:#155): a UNION ALL column can carry a NULL
/// its plan declares NOT NULL, and the native operators pass it through.
/// That declaration stays inside the route: the client's column metadata
/// (type, flags such as NOT NULL) and the rows are the switch-off ones, a
/// native Sort or Window above reads the route's nullable result as it
/// reads the native one, and the named operator takes the route.
#[cfg(feature = "tiforth-product-hash-agg")]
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
