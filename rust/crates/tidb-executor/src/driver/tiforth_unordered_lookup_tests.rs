//! An IndexHashJoin that does not keep the outer order, whose lookups are read
//! in windows while the join takes them, and an IndexJoin without equality
//! keys.
use super::*;
use std::collections::BTreeMap;
use tidb_planner_core_operator_physicalop::PhysicalIndexHashJoin;

/// The rows of `m` for each key.
const RUN: usize = 40;
/// The rows of a window with chunks of one row.
const WINDOW: usize = 4;

/// [`Fixture`] with `m`, whose `n` counts the rows of each key from 0.
fn fixture() -> Fixture {
    let mut fixture = Fixture::new();
    let create = "CREATE TABLE m (id BIGINT NOT NULL PRIMARY KEY CLUSTERED, k BIGINT, n BIGINT, v BIGINT, KEY ik (k))";
    crate::run_create_table_on(create, &mut fixture.catalog).unwrap();
    let keys = [30, 40, 150, 60, 170, 80, 90, 10, 110, 120];
    let rows = keys.iter().enumerate().flat_map(|(at, k)| {
        (0..RUN).map(move |n| format!("({},{k},{n},{})", at * RUN + n, 1000 + at * RUN + n))
    });
    let rows = rows.collect::<Vec<_>>().join(",");
    for insert in [
        format!("INSERT INTO m VALUES {rows}"),
        // Outer rows of one key, and one without.
        "INSERT INTO t VALUES (13,30,13,13),(14,30,14,14),(15,40,15,15),(16,NULL,16,16)".to_owned(),
    ] {
        let ctx = fixture.ctx(SINGLE, Fixture::memory(false));
        crate::tiforth_test_store::run_insert_on(&insert, &mut fixture.catalog, &ctx).unwrap();
    }
    fixture
}

const JOIN: &str = concat!(
    "SELECT /*+ INL_HASH_JOIN(m) */ t.a, m.v FROM ",
    outer_t!(),
    " JOIN m ON t.b = m.k"
);
const SEMI: &str = concat!(
    "SELECT /*+ INL_HASH_JOIN(m@sel_6) */ t.a FROM ",
    outer_t!(),
    " WHERE EXISTS (SELECT 1 FROM m WHERE t.b = m.k AND m.v + t.w > 1036)"
);
const IN_APPLY: &str = "SELECT t.a, (SELECT /*+ NO_DECORRELATE(), INL_HASH_JOIN(m) */ SUM(m.v) FROM t t2 JOIN m ON t2.b = m.k WHERE m.v + m.n > t.a * 10) AS x FROM t ORDER BY t.a";

/// A statement, a first key of its lookups, and the rows that lookup finds.
/// Below an Apply one lookup has all keys.
#[derive(Clone, Copy)]
struct Case {
    sql: &'static str,
    key: &'static str,
    rows: usize,
}

const CASES: &[Case] = &[
    Case {
        sql: JOIN,
        key: "30",
        rows: RUN,
    },
    Case {
        sql: SEMI,
        key: "30",
        rows: RUN,
    },
    Case {
        sql: IN_APPLY,
        key: "10",
        rows: 10 * RUN,
    },
];

/// Where a statement ends.
#[derive(Clone, Copy, Debug, PartialEq)]
enum At {
    /// It is read to its end.
    End,
    /// It is closed after so many rows.
    Close(usize),
    /// At this read of [`Case::key`]'s lookup, counted from 1.
    Kill(usize),
    Error(usize),
    Panic(usize),
    Quota(usize),
}

/// What a statement that ended has left.
struct Left {
    /// As [`held`].
    held: i64,
    /// The reads of the lookups of each first key.
    reads: BTreeMap<String, usize>,
}

fn ended(fixture: &Fixture, Case { sql, key, .. }: Case, concurrency: f64, at: At) -> Left {
    let case = format!("{sql} concurrency={concurrency} {at:?}");
    let memory = Fixture::memory(true);
    let tune = Tune {
        batch: 1.0,
        concurrency,
    };
    let ctx = fixture
        .ctx(tune, memory.clone())
        .with_executor_chunk_sizes(1, 1);
    let reads = Arc::new(Mutex::new(BTreeMap::new()));
    let (seen, of_hook) = (reads.clone(), memory.clone());
    let quota = Arc::new(AtomicBool::new(false));
    let charged = quota.clone();
    let lookups = Lookups::watch_reads(Arc::new(move |first, read| {
        seen.lock().unwrap().insert(first.to_owned(), read);
        if first != key {
            return Ok(());
        }
        match at {
            At::Kill(at) if at == read => of_hook
                .sql_killer()
                .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted),
            At::Error(at) if at == read => return Err(ExecError::internal("this read fails")),
            At::Panic(at) if at == read => panic!("this read panics"),
            At::Quota(at) if at == read && !charged.swap(true, SeqCst) => {
                of_hook.stmt_tracker().consume(2 << 30).unwrap();
            }
            _ => {}
        }
        Ok(())
    }));
    let mut executor = fixture.build(sql, &ctx);
    executor.open().unwrap();
    let (mut rows, mut error) = (0, String::new());
    while at != At::Close(rows) {
        let mut chunk = executor.new_chunk();
        if let Err(failed) = executor.next(&mut chunk) {
            error = format!("{failed:?}");
            break;
        }
        if chunk.num_rows() == 0 {
            break;
        }
        rows += chunk.num_rows();
    }
    let _ = executor.close();
    assert_eq!(lookups.open(), 0, "{case}: a lookup outlives the join");
    assert_eq!(lookups.unclosed(), 0, "{case}: a lookup is not closed");
    drop(executor);
    if quota.load(SeqCst) {
        memory.stmt_tracker().consume(-(2 << 30)).unwrap();
    }
    let plan = fixture.physical(sql, &ctx).1;
    let reader = index_join_inner(&plan).and_then(inner_reader);
    let held = held(&memory, reader.map_or(-1, i64::from));
    memory.finish_statement();
    assert_eq!(memory.session_tracker().bytes_consumed(), 0, "{case}");
    let expected = match at {
        At::End => error.is_empty(),
        At::Close(at) => error.is_empty() && rows == at,
        At::Kill(_) => error.contains("1317") || error.contains("nterrupted"),
        At::Error(_) => error.contains("this read fails"),
        At::Panic(_) => error.contains("this read panics"),
        At::Quota(_) => error.contains("8175") || error.contains("emory"),
    };
    assert!(expected, "{case}: {rows} rows, {error}");
    let reads = std::mem::take(&mut *reads.lock().unwrap());
    Left { held, reads }
}

/// Wherever a statement ends, in a window or between two, each lookup is closed
/// before its Close returns, and what it held is released.
#[test]
fn a_join_that_ends_closes_the_lookups_it_reads_in_windows() {
    let fixture = fixture();
    let mut between = 0;
    for &case in CASES {
        for concurrency in [1.0, 5.0] {
            let sql = case.sql;
            let full = ended(&fixture, case, concurrency, At::End);
            let whole = full.reads.get(case.key);
            assert_eq!(whole, Some(&(case.rows + 1)), "{sql}: {:?}", full.reads);
            let closes = if sql == JOIN { 1..=9 } else { 1..=2 };
            let stops = [1, WINDOW, WINDOW + 1, WINDOW + 3, 2 * WINDOW]
                .into_iter()
                .flat_map(|read| {
                    [
                        At::Kill(read),
                        At::Error(read),
                        At::Panic(read),
                        At::Quota(read),
                    ]
                });
            for at in closes.map(At::Close).chain(stops) {
                let left = ended(&fixture, case, concurrency, at);
                assert!(
                    left.held <= full.held,
                    "{sql} {concurrency} {at:?}: {} bytes, {} at the end",
                    left.held,
                    full.held
                );
                let ended = |reads: &&usize| **reads % WINDOW == 0 && **reads < case.rows;
                between += left.reads.values().filter(ended).count();
            }
        }
    }
    assert!(between > 0, "no lookup ended between two windows");
}

/// A LIMIT closes the join once it has its rows. From then on a lookup reads no
/// window but the one at hand.
#[test]
fn a_limit_ends_each_lookup_with_its_window() {
    let fixture = fixture();
    for (limited, concurrency) in [(JOIN, 1.0), (JOIN, 5.0), (SEMI, 1.0), (SEMI, 5.0)] {
        for limit in [1, 3, 6] {
            let sql = format!("{limited} LIMIT {limit}");
            let case = format!("{sql} concurrency={concurrency}");
            let memory = Fixture::memory(true);
            let tune = Tune {
                batch: 1.0,
                concurrency,
            };
            let ctx = fixture
                .ctx(tune, memory.clone())
                .with_executor_chunk_sizes(1, 1);
            let reads = Arc::new(AtomicUsize::new(0));
            let of_hook = reads.clone();
            let lookups = Lookups::watch_reads(Arc::new(move |_, _| {
                of_hook.fetch_add(1, SeqCst);
                std::thread::sleep(Duration::from_millis(1));
                Ok(())
            }));
            let mut executor = fixture.build(&sql, &ctx);
            executor.open().unwrap();
            for _ in 0..limit {
                let mut chunk = executor.new_chunk();
                executor.next(&mut chunk).unwrap();
                assert_eq!(chunk.num_rows(), 1, "{case}");
            }
            let mut chunk = executor.new_chunk();
            executor.next(&mut chunk).unwrap();
            assert_eq!(chunk.num_rows(), 0, "{case}");
            let at_limit = reads.load(SeqCst);
            executor.close().unwrap();
            assert_eq!((lookups.open(), lookups.unclosed()), (0, 0), "{case}");
            let late = reads.load(SeqCst) - at_limit;
            std::println!("{case}: {at_limit} reads, {late} late");
            assert!(late <= concurrency as usize * WINDOW, "{case}: {late}");
            drop(executor);
            memory.finish_statement();
            assert_eq!(memory.session_tracker().bytes_consumed(), 0, "{case}");
        }
    }
}

/// The rows and the warnings of `sql` on TiForth, whose lookups hand up one
/// row in each read, and of the native join.
fn both(fixture: &Fixture, sql: &str, tune: Tune) -> [Outcome; 2] {
    [true, false].map(|on| {
        let _lookups = Lookups::watch_reads(Arc::new(|_, _| Ok(())));
        let ctx = fixture.ctx(tune, Fixture::memory(on));
        run_in(fixture, sql, ctx.with_executor_chunk_sizes(1, 1))
    })
}

/// Every pair that the native join tries warns, and no other one: an outer
/// row takes part in no more pairs once it has matched, in the same window or
/// in a later one.
#[test]
fn a_join_that_hashes_its_outer_rows_warns_as_the_native_one() {
    let fixture = fixture();
    // It names the pair.
    const VALUE: &str = "CONCAT(m.n, 'x', t.a)";
    for least in [0, 2, 5, 30, 99] {
        let on = format!("t.b = m.k AND {VALUE} >= {least} + t.w * 0");
        let exists = format!("EXISTS (SELECT 1 FROM m WHERE {on})");
        for sql in [
            format!("SELECT /*+ INL_HASH_JOIN(m) */ t.a, m.id FROM t JOIN m ON {on}"),
            format!("SELECT /*+ INL_HASH_JOIN(m) */ t.a, m.id FROM t LEFT JOIN m ON {on}"),
            format!("SELECT /*+ INL_HASH_JOIN(m) */ t.a, m.id FROM m RIGHT JOIN t ON {on}"),
            format!("SELECT /*+ INL_HASH_JOIN(m@sel_2) */ t.a FROM t WHERE {exists}"),
            format!("SELECT /*+ INL_HASH_JOIN(m@sel_2) */ t.a FROM t WHERE NOT {exists}"),
            format!("SELECT /*+ INL_HASH_JOIN(m@sel_2) */ t.a, {exists} FROM t"),
        ] {
            for batch in [1.0, 16.0] {
                let tune = Tune {
                    batch,
                    concurrency: 5.0,
                };
                let [ours, native] = both(&fixture, &sql, tune);
                assert_eq!((ours.error, native.error), (None, None), "{sql}");
                assert_eq!((ours.joins, native.joins), (1, 0), "{sql}");
                assert_eq!(sorted(ours.rows), sorted(native.rows), "{sql}");
                assert!(native.warnings.len() >= 10, "{sql}");
                assert_eq!(sorted(ours.warnings), sorted(native.warnings), "{sql}");
            }
        }
    }
}

/// [`Fixture`] with `r`, whose rows a join finds by a compare filter only.
fn keyless() -> Fixture {
    let mut fixture = Fixture::new();
    let create = "CREATE TABLE r (c BIGINT NOT NULL, n BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (c, n) CLUSTERED)";
    crate::run_create_table_on(create, &mut fixture.catalog).unwrap();
    let rows = (0..30).flat_map(|n| [0, 1].map(|c| format!("({c},{n},{})", 100 * c + n)));
    let insert = format!(
        "INSERT INTO r VALUES {}",
        rows.collect::<Vec<_>>().join(",")
    );
    let ctx = fixture.ctx(SINGLE, Fixture::memory(false));
    crate::tiforth_test_store::run_insert_on(&insert, &mut fixture.catalog, &ctx).unwrap();
    fixture
}

/// An IndexJoin that finds its inner rows by a compare filter only has the rows
/// and the warnings of the native one, in the order of the outer rows.
#[test]
fn an_index_join_without_keys_is_the_native_one() {
    let fixture = keyless();
    let near = "r.c = 1 AND r.n > t.a AND r.n <= t.a + 3";
    let warns = format!("{near} AND CONCAT(r.v, 'x', t.a) > 104 + t.w * 0");
    for on in [near, &warns] {
        let exists = format!("EXISTS (SELECT 1 FROM r WHERE {on})");
        for (sql, in_order) in [
            (
                format!("SELECT /*+ INL_JOIN(r) */ t.a, r.v FROM t JOIN r ON {on}"),
                true,
            ),
            (
                format!("SELECT /*+ INL_JOIN(r) */ t.a, r.v FROM t LEFT JOIN r ON {on}"),
                true,
            ),
            (
                format!("SELECT /*+ INL_JOIN(r@sel_2) */ t.a FROM t WHERE {exists}"),
                false,
            ),
            (
                format!("SELECT /*+ INL_JOIN(r@sel_2) */ t.a FROM t WHERE NOT {exists}"),
                false,
            ),
            (
                format!("SELECT /*+ INL_JOIN(r@sel_2) */ t.a, {exists} FROM t"),
                false,
            ),
        ] {
            for batch in [1.0, 5.0, 100.0] {
                let tune = Tune {
                    batch,
                    concurrency: 5.0,
                };
                let [ours, native] = both(&fixture, &sql, tune);
                assert_eq!((ours.error, native.error), (None, None), "{sql}");
                assert_eq!((ours.joins, &ours.rows), (1, &native.rows), "{sql}");
                assert_eq!(native.warnings.is_empty(), on == near, "{sql}");
                if in_order {
                    assert_eq!(ours.warnings, native.warnings, "{sql} batch={batch}");
                } else {
                    assert_eq!(
                        sorted(ours.warnings),
                        sorted(native.warnings),
                        "{sql} batch={batch}"
                    );
                }
            }
        }
    }
}

/// The IndexHashJoin of `plan`.
fn index_hash_join(plan: &PhysicalPlan) -> Option<&PhysicalIndexHashJoin> {
    match plan {
        PhysicalPlan::IndexHashJoin(join) => Some(join),
        _ => plan.children().iter().find_map(index_hash_join),
    }
}

/// `sql`, whose IndexHashJoin is as `planned` says, has the rows and the
/// warnings of the native one, and warns where `warns`. Returns its rows.
fn as_native(
    fixture: &Fixture,
    sql: &str,
    planned: impl Fn(&PhysicalIndexHashJoin) -> bool,
    warns: bool,
) -> Vec<String> {
    let ctx = fixture.ctx(SINGLE, Fixture::memory(true));
    let plan = fixture.physical(sql, &ctx).1;
    let join = index_hash_join(&plan).unwrap_or_else(|| panic!("no IndexHashJoin: {sql}"));
    assert!(planned(join), "{sql}");
    let mut rows = Vec::new();
    for batch in [1.0, 5.0, 100.0] {
        let tune = Tune {
            batch,
            concurrency: 5.0,
        };
        let [mut ours, mut native] = both(fixture, sql, tune);
        assert_eq!((ours.error, native.error), (None, None), "{sql}");
        assert_eq!((ours.joins, native.joins), (1, 0), "{sql}");
        if !join.keep_outer_order {
            (ours.rows, native.rows) = (sorted(ours.rows), sorted(native.rows));
        }
        assert_eq!(ours.rows, native.rows, "{sql} batch={batch}");
        assert_eq!(native.warnings.is_empty(), !warns, "{sql}");
        let warnings = [ours.warnings, native.warnings].map(sorted);
        assert_eq!(warnings[0], warnings[1], "{sql} batch={batch}");
        rows = ours.rows;
    }
    rows
}

/// An IndexHashJoin that finds its inner rows by a compare filter only, with
/// the outer order and without.
#[test]
fn an_index_hash_join_without_keys_is_the_native_one() {
    let fixture = keyless();
    for (from, a, order) in [("t", "t.a", ""), ("o", "o.id", " ORDER BY o.id")] {
        // The rows from 9 on match nothing.
        let near = format!("r.c = 1 AND r.n > {a} + 20 AND r.n <= {a} + 23");
        let warns = format!("{near} AND CONCAT(r.v, 'x', {a}) > 124 + {a} * 0");
        for (on, warns) in [(&near, false), (&warns, true)] {
            let exists = format!("EXISTS (SELECT 1 FROM r WHERE {on})");
            let hint = |of: &str| format!("/*+ INL_HASH_JOIN({of}), ORDER_INDEX(o, primary) */");
            let (join, semi) = match from {
                "t" => (
                    "/*+ INL_HASH_JOIN(r) */".to_owned(),
                    "/*+ INL_HASH_JOIN(r@sel_2) */".to_owned(),
                ),
                _ => (hint("r"), hint("r@sel_2")),
            };
            for sql in [
                format!("SELECT {join} {a}, r.v FROM {from} JOIN r ON {on}{order}"),
                format!("SELECT {join} {a}, r.v FROM {from} LEFT JOIN r ON {on}{order}"),
                format!("SELECT {semi} {a} FROM {from} WHERE {exists}{order}"),
                format!("SELECT {semi} {a} FROM {from} WHERE NOT {exists}{order}"),
                format!("SELECT {semi} {a}, {exists} FROM {from}{order}"),
            ] {
                let planned = |join: &PhysicalIndexHashJoin| {
                    join.keep_outer_order != order.is_empty()
                        && join.physical_index_join.left_join_keys.is_empty()
                        && join.physical_index_join.outer_hash_keys.is_empty()
                };
                assert!(
                    !as_native(&fixture, &sql, planned, warns).is_empty(),
                    "{sql}"
                );
            }
        }
    }
}

/// [`fixture`] with rows of `m` that have no key either.
fn with_nulls() -> Fixture {
    let mut fixture = fixture();
    let ctx = fixture.ctx(SINGLE, Fixture::memory(false));
    for insert in [
        "INSERT INTO m VALUES (900,NULL,0,1900),(901,NULL,1,1901),(902,NULL,2,1902)",
        "INSERT INTO t VALUES (17,NULL,17,17)",
    ] {
        crate::tiforth_test_store::run_insert_on(insert, &mut fixture.catalog, &ctx).unwrap();
    }
    fixture
}

/// An IndexHashJoin that does not keep the outer order, whose key is a `<=>`:
/// NULL meets NULL.
#[test]
fn an_index_hash_join_whose_nulls_are_equal_is_the_native_one() {
    let fixture = with_nulls();
    for (more, warns) in [
        ("", false),
        (" AND CONCAT(m.n, 'x', t.a) >= 1 + t.w * 0", true),
    ] {
        let on = format!("t.b <=> m.k{more}");
        let exists = format!("EXISTS (SELECT 1 FROM m WHERE {on})");
        for (sql, null) in [
            (
                format!("SELECT /*+ INL_HASH_JOIN(m) */ t.a, m.id FROM t JOIN m ON {on}"),
                Some("16 901"),
            ),
            (
                format!("SELECT /*+ INL_HASH_JOIN(m) */ t.a, m.id FROM t LEFT JOIN m ON {on}"),
                Some("17 902"),
            ),
            (
                format!("SELECT /*+ INL_HASH_JOIN(m@sel_2) */ t.a FROM t WHERE {exists}"),
                Some("16"),
            ),
            (
                format!("SELECT /*+ INL_HASH_JOIN(m@sel_2) */ t.a FROM t WHERE NOT {exists}"),
                None,
            ),
            (
                format!("SELECT /*+ INL_HASH_JOIN(m@sel_2) */ t.a, {exists} FROM t"),
                Some("17 1"),
            ),
        ] {
            let planned = |join: &PhysicalIndexHashJoin| {
                !join.keep_outer_order && join.physical_index_join.is_null_eq == [true]
            };
            let rows = as_native(&fixture, &sql, planned, warns);
            match null {
                Some(null) => assert!(rows.iter().any(|row| row == null), "{sql}: {rows:?}"),
                None => assert!(!rows.iter().any(|row| row == "16" || row == "17"), "{sql}"),
            }
        }
    }
}

/// An IndexHashJoin that does not keep the outer order, with a condition on
/// the outer rows alone: those that fail it match nothing, and warn for no pair.
#[test]
fn an_index_hash_join_with_a_condition_on_its_outer_rows_is_the_native_one() {
    let fixture = with_nulls();
    for (more, warns) in [
        ("", false),
        (" AND CONCAT(m.n, 'x', t.a) >= 5 + t.w * 0", true),
    ] {
        let on = format!("t.b = m.k AND t.w > 5{more}");
        let exists = format!("EXISTS (SELECT 1 FROM m WHERE {on})");
        for (sql, unmatched) in [
            (
                format!("SELECT /*+ INL_HASH_JOIN(m) */ t.a, m.id FROM t LEFT JOIN m ON {on}"),
                "3 <nil>",
            ),
            (
                format!("SELECT /*+ INL_HASH_JOIN(m) */ t.a, m.id FROM m RIGHT JOIN t ON {on}"),
                "3 <nil>",
            ),
            (
                format!("SELECT /*+ INL_HASH_JOIN(m@sel_2) */ t.a FROM t WHERE NOT {exists}"),
                "3",
            ),
            (
                format!("SELECT /*+ INL_HASH_JOIN(m@sel_2) */ t.a, {exists} FROM t"),
                "3 0",
            ),
        ] {
            let planned = |join: &PhysicalIndexHashJoin| {
                let of = &join.physical_index_join;
                let outer = match of.inner_child_idx {
                    0 => &of.right_conditions,
                    _ => &of.left_conditions,
                };
                !join.keep_outer_order && outer.len() == 1
            };
            let rows = as_native(&fixture, &sql, planned, warns);
            assert!(rows.iter().any(|row| row == unmatched), "{sql}: {rows:?}");
        }
    }
}
