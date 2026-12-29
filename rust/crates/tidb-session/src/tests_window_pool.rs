#![cfg(test)]
//! What a Window in TiForth leaves in the session's chunk pool for the next
//! command, against the native window.
//!
//! The native WindowExec and PipelinedWindowExec take a result chunk from
//! the pool after every child fetch that returned rows, alias the child's
//! columns into it (`copy_chk`), and swap its columns into the parent's chunk
//! at Next. TiForth writes its rows into the parent's chunk itself
//! (`tiforth_window::SqlWindowExec`), and reads all its input into one chunk
//! where it runs with other members in one segment.
//!
//! Each test runs its own executable twice, with `TIDB_TIFORTH_ENABLED=off`
//! (native) and `on` (TiForth), as
//! `an_index_lookup_takes_its_chunks_from_the_session_allocator_as_native_under_routes`
//! does, and compares the two runs' values rather than pinned ones.
//!
//! Per statement, a child run prints:
//! - `pool`: the free 8-byte columns the next command would pop, newest
//!   first, each as its capacity in rows. The pool is emptied of 8-byte
//!   columns right before the statement, so the list is the statement's
//!   registered 8-byte column draws; trailing zero capacities cannot be told
//!   from fresh columns and are dropped.
//! - `lookup`: in a second session that runs the same statements without
//!   emptying the pool, the Memory cell of a later `EXPLAIN ANALYZE` of
//!   [`LOOKUP`], which takes its chunks from the pool the statement filled.
//! - `plan`: the whole EXPLAIN ANALYZE as `operator info memory`, where a
//!   segment of TiForth carries `boundary:{`.

use crate::tests_support::*;
use crate::*;
use tidb_chunk::alloc::Allocator;
use tidb_datatype::{FieldType, FieldTypeCode};

/// More than `DEFAULT_MAX_FREE_COLUMNS_PER_TYPE` (256), so one draw of this
/// many 8-byte columns empties the free list.
const SLOTS: usize = 512;

/// The later IndexLookUp (the shape of `index_lookup_allocator_charges`).
const LOOKUP: &str = "SELECT c FROM t USE INDEX(b) WHERE b > 1";

/// Set in the child runs.
const CHILD: &str = "TIDB_TEST_ALLOCATOR_CHILD";

const MEASURE: &str = "WINDOW_POOL\t";

fn values(rows: usize, row: impl Fn(usize) -> String) -> String {
    (1..=rows).map(row).collect::<Vec<_>>().join(",")
}

/// `t` for the later IndexLookUp; `p` (3000 rows, read as 1024 + 1024 + 952)
/// for the window; `q` (3000 rows, 10 partitions of `b`) for the partition
/// window.
fn setup() -> Vec<String> {
    vec![
        "CREATE TABLE t (a INT PRIMARY KEY, b INT, c INT, KEY(b))".into(),
        format!(
            "INSERT INTO t VALUES {}",
            values(100, |i| format!("({i},{i},{i})"))
        ),
        "CREATE TABLE p (a INT PRIMARY KEY, b INT)".into(),
        format!(
            "INSERT INTO p VALUES {}",
            values(3000, |i| format!("({i},{i})"))
        ),
        "CREATE TABLE q (a BIGINT PRIMARY KEY, b BIGINT, v BIGINT)".into(),
        format!(
            "INSERT INTO q VALUES {}",
            values(3000, |i| format!("({i},{},{i})", i % 10))
        ),
    ]
}

fn session_with(prelude: &[&str]) -> Session {
    let mut session = Session::new();
    for sql in setup()
        .iter()
        .map(String::as_str)
        .chain(prelude.iter().copied())
    {
        session.run(sql).unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    }
    session
}

fn fixed8() -> Vec<FieldType> {
    vec![FieldType::new(FieldTypeCode::LongLong); SLOTS]
}

/// Ends the command (Go `cc.chunkAlloc.Reset()`) and takes every free 8-byte
/// column out of the pool for good.
fn empty_fixed8(session: &mut Session) {
    session.reset_chunk_allocator();
    drop(session.chunk_alloc.alloc(&fixed8(), 0, 1024).into_chunk());
}

/// Ends the command and lists the free 8-byte columns the next command would
/// pop, newest first: each one's capacity in rows. Trailing zeros dropped.
fn free_fixed8(session: &mut Session) -> Vec<usize> {
    session.reset_chunk_allocator();
    let chunk = session.chunk_alloc.alloc(&fixed8(), 0, 1024).into_chunk();
    let mut caps: Vec<usize> = (0..SLOTS)
        .map(|i| chunk.column(i).get_data_cap() / 8)
        .collect();
    while caps.last() == Some(&0) {
        caps.pop();
    }
    caps
}

fn operator<'a>(rows: &'a [Vec<String>], prefix: &str) -> &'a Vec<String> {
    rows.iter()
        .find(|row| {
            row[0]
                .trim_start_matches(|c: char| !c.is_ascii_alphabetic())
                .starts_with(prefix)
        })
        .unwrap_or_else(|| panic!("no {prefix} in {rows:?}"))
}

/// A statement to measure: its label, the session settings before it, and
/// the statement.
type Case = (String, Vec<&'static str>, &'static str);

/// The child run: one [`MEASURE`] line per case.
fn print_measures(cases: &[Case]) {
    for (label, prelude, sql) in cases {
        let mut session = session_with(prelude);
        empty_fixed8(&mut session);
        session.run(sql).unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        let pool = free_fixed8(&mut session);
        let mut session = session_with(prelude);
        session.run(sql).unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        let rows = row_text(session.run(&format!("EXPLAIN ANALYZE {LOOKUP}")));
        let lookup = operator(&rows, "IndexLookUp")[7].clone();
        let mut session = session_with(prelude);
        let plan = plan_text(&row_text(session.run(&format!("EXPLAIN ANALYZE {sql}"))));
        println!("{MEASURE}{label}\t{}\t{lookup}\t{plan}", joined(&pool));
    }
}

/// A [`free_fixed8`] list as a child prints it.
fn joined(caps: &[usize]) -> String {
    caps.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// One EXPLAIN ANALYZE as a child prints it: each operator's name,
/// execution info and memory.
fn plan_text(rows: &[Vec<String>]) -> String {
    rows.iter()
        .map(|row| format!("{} {} {}", row[0].trim(), row[5], row[7]))
        .collect::<Vec<_>>()
        .join(" | ")
}

/// One statement's values in one run.
#[derive(Debug)]
struct Measure {
    label: String,
    pool: Vec<usize>,
    lookup: String,
    plan: String,
}

impl Measure {
    /// Whether TiForth ran the statement.
    fn routed(&self) -> bool {
        self.plan.contains("boundary:{")
    }
}

/// Runs test `name` of this executable as a child with the TiForth switch
/// at `switch`: its lines that start with `prefix`, without it, in order.
fn child_lines(name: &str, switch: &str, prefix: &str) -> Vec<String> {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture", "--test-threads", "1"])
        .env(CHILD, "1")
        .env("TIDB_TIFORTH_ENABLED", switch)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed; 0 failed"),
        "{switch}: {stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    stdout
        .lines()
        .filter_map(|line| line.strip_prefix(prefix))
        .map(str::to_owned)
        .collect()
}

/// Runs test `name` of this executable as a child with the TiForth switch
/// at `switch`: its [`MEASURE`] lines, in order.
fn measured(name: &str, switch: &str) -> Vec<Measure> {
    child_lines(name, switch, MEASURE)
        .iter()
        .map(|line| {
            let fields: Vec<&str> = line.splitn(4, '\t').collect();
            let [label, pool, lookup, plan] = fields[..] else {
                panic!("{switch}: malformed line {line:?}");
            };
            Measure {
                label: label.to_owned(),
                pool: pool
                    .split(',')
                    .filter(|rows| !rows.is_empty())
                    .map(|rows| rows.parse().unwrap())
                    .collect(),
                lookup: lookup.to_owned(),
                plan: plan.to_owned(),
            }
        })
        .collect()
}

/// The native (off) and routed (on) values of test `name`'s cases, paired
/// by label, each pair printed.
fn native_and_routed(name: &str, tag: &str) -> Vec<(Measure, Measure)> {
    let native = measured(name, "off");
    let routed = measured(name, "on");
    assert_eq!(native.len(), routed.len(), "{native:?}\n{routed:?}");
    native
        .into_iter()
        .zip(routed)
        .map(|(native, routed)| {
            assert_eq!(native.label, routed.label);
            println!(
                "{tag} {} routed={}\n  native pool={:?} lookup={}\n  routed pool={:?} lookup={}\n  native plan: {}\n  routed plan: {}",
                native.label,
                routed.routed(),
                native.pool,
                native.lookup,
                routed.pool,
                routed.lookup,
                native.plan,
                routed.plan,
            );
            (native, routed)
        })
        .collect()
}

fn pipelined(on: bool) -> &'static str {
    if on {
        "SET tidb_enable_pipelined_window_function = ON"
    } else {
        "SET tidb_enable_pipelined_window_function = OFF"
    }
}

/// A window over ordered rows and one over a Sort, each pipelined and not,
/// on one window task: no Shuffle.
fn acceptance_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for on in [false, true] {
        cases.push((
            format!("window pipelined={on}"),
            vec![pipelined(on)],
            "SELECT a, b, ROW_NUMBER() OVER (ORDER BY a) FROM p",
        ));
        cases.push((
            format!("partition window pipelined={on}"),
            vec![
                pipelined(on),
                "SET tidb_window_concurrency = 1",
                "SET @@global.tidb_enable_tmp_storage_on_oom = 0",
            ],
            "SELECT a, b, JSON_ARRAYAGG(v) OVER (PARTITION BY b ORDER BY a ROWS BETWEEN 1 FOLLOWING AND 2 FOLLOWING) AS j FROM q ORDER BY a",
        ));
    }
    for on in [false, true] {
        cases.extend(parent_cases(on));
    }
    cases
}

/// The window under a parent that takes its own chunk from the pool: a
/// Selection and a serial Projection (at their Open), a LIMIT (at its Open,
/// after the window's; its required rows below a chunk) and an outer Sort
/// (before each Next of the window). The Projection's estimate (`BETWEEN` on
/// the handle: a pseudo 250 rows) keeps it serial while it reads all 3000
/// rows (its plan row shows `Concurrency`). Its label starts with `parent`.
fn parent_cases(on: bool) -> Vec<Case> {
    [
        (
            "selection",
            "SELECT * FROM (SELECT a, b, ROW_NUMBER() OVER (ORDER BY a) AS rn FROM p) x WHERE rn > 0",
        ),
        (
            "limit",
            "SELECT a, b, ROW_NUMBER() OVER (ORDER BY a) AS rn FROM p LIMIT 2000",
        ),
        (
            "outer sort",
            "SELECT a, b, ROW_NUMBER() OVER (ORDER BY a) AS rn FROM p ORDER BY rn DESC",
        ),
        (
            "serial projection",
            "SELECT rn + 1, a FROM (SELECT a, b, ROW_NUMBER() OVER (ORDER BY a) AS rn FROM p WHERE a BETWEEN 1 AND 3000) x",
        ),
    ]
    .into_iter()
    .map(|(parent, sql)| {
        (
            format!("parent {parent} pipelined={on}"),
            vec![pipelined(on)],
            sql,
        )
    })
    .collect()
}

/// The later IndexLookUp's memory after a Window that is a segment of its
/// own, natively and after TiForth. The native window hands up its child's
/// columns, so the result chunk's own stay unwritten in the pool, and the
/// IndexLookUp pops some of them. TiForth copies its input's rows into the
/// parent's chunk, so all of its columns have the capacity of 1184 rows.
const AFTER_A_LONE_WINDOW: (&str, &str) = ("15.3 KB", "23.8 KB");

/// A Window in TiForth takes no more columns from the session's pool than
/// the native one, and the IndexLookUp after it, which pops what they left,
/// is charged as after the native one, but for [`AFTER_A_LONE_WINDOW`].
#[test]
fn a_window_leaves_no_more_columns_in_the_pool_than_the_native_window() {
    const NAME: &str =
        "tests_window_pool::a_window_leaves_no_more_columns_in_the_pool_than_the_native_window";
    if std::env::var_os(CHILD).is_some() {
        print_measures(&acceptance_cases());
        return;
    }
    let pairs = native_and_routed(NAME, "WINDOW_POOL_CHECK");
    assert_eq!(pairs.len(), acceptance_cases().len());
    let built = tidb_executor::tiforth_built();
    for (native, routed) in &pairs {
        let label = &native.label;
        assert!(!native.routed(), "{label}: {}", native.plan);
        assert_eq!(routed.routed(), built, "{label}: {}", routed.plan);
        assert!(
            routed.pool.len() <= native.pool.len(),
            "{label}: draws\nnative {:?}\nrouted {:?}",
            native.pool,
            routed.pool
        );
        // A parent that is a segment of its own, and none.
        let alone = label.starts_with("window") || label.starts_with("parent limit");
        let expected = match alone && built {
            true => AFTER_A_LONE_WINDOW,
            false => (&*native.lookup, &*native.lookup),
        };
        assert_eq!(
            (&*native.lookup, &*routed.lookup),
            expected,
            "{label}: later IndexLookUp memory"
        );
    }
}
