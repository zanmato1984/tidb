#![cfg(test)]
//! #229 window fill: what the window routes leave in the session's chunk
//! pool for the next command, against the native window they replace.
//!
//! The native WindowExec and PipelinedWindowExec take a result chunk from
//! the pool after every child fetch that returned rows
//! (`tidb-executor-windows/src/window.rs:160`, `pipelined_window.rs:156`),
//! alias the child's columns into it (`copy_chk`), append the window
//! function's values into its last column, and swap its columns into the
//! parent's chunk at Next (`window.rs:205`, `pipelined_window.rs:423`). The
//! routes take the same chunks in the same order
//! (`ChildChunks::take_after_read` / `take_sorted_result`). Before #229 they
//! dropped them unwritten, so their columns went back to the pool with no
//! capacity, and a later IndexLookUp that popped one had to grow a fresh
//! column (WINDOW-GAP.md (4): 6.84 KB routed against 15.3 KB native). They
//! now keep each one as native does (`tiforth_sql_push::WindowResult`):
//! its input columns the read's (or the sorted fetch's), TiForth's window
//! column written into its last, swapped into the parent's chunk at Next.
//!
//! Each test runs its own executable twice, with `TIDB_TIFORTH_ENABLED=off`
//! (native) and `on` (the routes), as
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
//! - `window`: the statement's Window execution info (a route's carries
//!   `boundary:{`), and the whole EXPLAIN ANALYZE as `operator info memory`.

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
/// window, whose route binds signed BIGINT columns only.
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
        let plan = row_text(session.run(&format!("EXPLAIN ANALYZE {sql}")));
        let window = operator(&plan, "Window")[5].clone();
        let plan = plan_text(&plan);
        println!(
            "{MEASURE}{label}\t{}\t{lookup}\t{}\t{plan}",
            joined(&pool),
            window.replace('\t', " ")
        );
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
    window: String,
    plan: String,
}

impl Measure {
    /// Whether the Window took a TiForth route.
    fn routed(&self) -> bool {
        self.window.contains("boundary:{")
    }

    /// Which of the pool's columns the next command can reuse as they are
    /// (a capacity), in pool order.
    fn reusable(&self) -> Vec<bool> {
        self.pool.iter().map(|&rows| rows > 0).collect()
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
            let fields: Vec<&str> = line.splitn(5, '\t').collect();
            let [label, pool, lookup, window, plan] = fields[..] else {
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
                window: window.to_owned(),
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
                "{tag} {} routed={} equal_pool={} equal_reuse={} equal_lookup={}\n  native pool={:?} lookup={} window={}\n  routed pool={:?} lookup={} window={}\n  native plan: {}\n  routed plan: {}",
                native.label,
                routed.routed(),
                native.pool == routed.pool,
                native.reusable() == routed.reusable(),
                native.lookup == routed.lookup,
                native.pool,
                native.lookup,
                native.window,
                routed.pool,
                routed.lookup,
                routed.window,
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

/// The window and the partition window, each pipelined and not. The
/// partition window route replaces the Sort below the window and is marked
/// only under an outer Sort (`physical_builder.rs` `PhysicalPlan::Sort`), so
/// its statement orders by another key; one window task, so no Shuffle. It
/// runs only within the serial budget, which tmp storage on OOM (on by
/// default) withholds (`partition_window_route`, R16), and binds only
/// JSON_ARRAYAGG over a `ROWS n FOLLOWING .. m FOLLOWING` frame of signed
/// BIGINT columns (`PartitionWindowBinding::bind`, R51), as
/// `host_parity::meters`' `SHUFFLE_WINDOW_SQL`. Its window column is JSON,
/// so the 8-byte pool shows its input columns (the fetches and the result
/// chunks' own input columns).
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

/// The acceptance case whose routed pool differs from native's: a known
/// residual of #229, pinned exactly ([`LIMIT_PIPELINED_NATIVE_POOL`]).
const LIMIT_PIPELINED: &str = "parent limit pipelined=true";

/// [`LIMIT_PIPELINED`]'s pool after the native window, newest first. It
/// differs from the route's ([`LIMIT_PIPELINED_ROUTED_POOL`]) in its first
/// column only: `rn`, the window column of r3, the result chunk of read 3.
/// Native returns r3 to the pool written (`rn` with capacity for 1184
/// rows), the route returns it unwritten.
///
/// The native PipelinedWindowExec writes the rows it can already compute
/// from the page it fetched into that page's result chunk before its Next
/// returns (`pipelined_window.rs` `next`, `produce` into
/// `data[data_idx]`). Its Next 2 fetches read 3 (row 2047's frame, ROWS
/// CURRENT ROW .. CURRENT ROW, needs row 2048 fetched) and writes rows
/// 2048..2998 into r3: 951 appends grow `rn` to 1184 rows (Go growth). The
/// LIMIT has its 2000 rows after Next 2 and closes, so r3 goes back to the
/// pool written. The route writes a result chunk only from TiForth's rows,
/// at the Next that returns it. Matching native would need either a read
/// native never makes (to take read 3's rows in Next 2 the outlet must
/// accept TiForth's page, and the run then reads again: f4, which native
/// never draws), or TiForth's framed pipe emitting rows before its next
/// read (a TiForth core change, with a deadlock risk for frames that need
/// later reads before they emit). Both pools are pinned, so a change on
/// either side fails; [`next_statement_after_the_limit_residual`]
/// measures what it costs the statement after it.
const LIMIT_PIPELINED_NATIVE_POOL: [usize; 20] = [
    1184, 0, 0, 1184, 1184, 1184, 0, 0, 1184, 1184, 1184, 0, 0, 1184, 1184, 32, 32, 32, 32, 32,
];

/// [`LIMIT_PIPELINED`]'s pool after the window route (with TiForth built).
const LIMIT_PIPELINED_ROUTED_POOL: [usize; 20] = [
    0, 0, 0, 1184, 1184, 1184, 0, 0, 1184, 1184, 1184, 0, 0, 1184, 1184, 32, 32, 32, 32, 32,
];

/// A window route takes the native window's result chunks from the session
/// pool, one after every read that returned rows (or every sorted page of a
/// partition window), and must give them back as native does: the same
/// draws in the same order, the same columns reusable, so a later
/// IndexLookUp, which pops them, is charged as after native (equal Memory,
/// ratio 1.0). Exact capacities, in order, are asserted for every case: the
/// window and the partition window, pipelined and not, and the window under
/// a parent that draws from the pool too ([`parent_cases`]). One case is a
/// known residual: under the LIMIT with the pipelined window the pools
/// differ in one column, and both are pinned ([`LIMIT_PIPELINED`]). Not
/// vacuous: with TiForth built, the Window must take the route.
///
/// The #229 window fill: before it, the routes returned every result
/// chunk's window column with no capacity (WINDOW-GAP.md), and this failed
/// on `reusable columns` and the later IndexLookUp's memory.
///
/// #229 design A: `ROW_NUMBER() OVER (ORDER BY a)` is one partition of
/// every row, and the non-pipelined WindowExec consumes a whole partition,
/// and the fetch after it, before it returns its first result chunk
/// (`window.rs` `consume_one_group`, `meet_last_group`), so its first Next
/// takes every read's chunks. The route's Next makes the same fetches
/// before it returns (`Run::look_ahead`). Before it the route fetched one
/// read ahead of each Next, and with the pipelined window off the pools
/// differed under a LIMIT (fewer reads) and an outer Sort (a draw before
/// each Next), which were then only printed.
#[test]
fn a_window_route_returns_its_result_chunks_to_the_pool_as_the_native_window() {
    const NAME: &str = "tests_window_pool::a_window_route_returns_its_result_chunks_to_the_pool_as_the_native_window";
    if std::env::var_os(CHILD).is_some() {
        print_measures(&acceptance_cases());
        return;
    }
    let pairs = native_and_routed(NAME, "WINDOW_POOL_CHECK");
    assert_eq!(pairs.len(), acceptance_cases().len());
    for (native, routed) in &pairs {
        let label = &native.label;
        assert!(
            !native.routed(),
            "{label}: native took a route: {}",
            native.window
        );
        if tidb_executor::tiforth_built() {
            assert!(
                routed.routed(),
                "{label}: the Window did not take the route: {}",
                routed.plan
            );
        }
        assert_eq!(
            routed.pool.len(),
            native.pool.len(),
            "{label}: draws\nnative {:?}\nrouted {:?}",
            native.pool,
            routed.pool
        );
        if label == LIMIT_PIPELINED {
            // The known residual, pinned on both sides
            // ([`LIMIT_PIPELINED_NATIVE_POOL`]).
            assert_eq!(
                native.pool, LIMIT_PIPELINED_NATIVE_POOL,
                "{label}: the native pool changed"
            );
            let routed_pool: &[usize] = if tidb_executor::tiforth_built() {
                &LIMIT_PIPELINED_ROUTED_POOL
            } else {
                &LIMIT_PIPELINED_NATIVE_POOL
            };
            assert_eq!(routed.pool, routed_pool, "{label}: the routed pool changed");
            assert_eq!(
                routed.lookup, native.lookup,
                "{label}: later IndexLookUp memory"
            );
            continue;
        }
        assert_eq!(
            routed.reusable(),
            native.reusable(),
            "{label}: reusable columns\nnative {:?}\nrouted {:?}",
            native.pool,
            routed.pool
        );
        // The route draws in native's order: none before the first Next,
        // and each Next makes the fetches its native window makes before it
        // returns, so under a parent that draws too the window's draws
        // interleave with the parent's as native's do (a LIMIT draws at its
        // Open, an outer Sort before each Next).
        assert_eq!(
            routed.pool, native.pool,
            "{label}: draw order\nnative {:?}\nrouted {:?}",
            native.pool, routed.pool
        );
        assert_eq!(
            routed.lookup, native.lookup,
            "{label}: later IndexLookUp memory"
        );
    }
}
