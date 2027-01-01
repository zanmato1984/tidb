//! Joins on TiForth answer as Go TiDB's (#refine:#202).
//!
//! `testdata/hash_join_go.jsonl` holds what Go 455ad14a answers, with either
//! hash join version, for each statement (`testdata/hash_join_go.py` records
//! it): every join type, build side and kind of key, one side empty or all
//! NULL, and conditions that fail over one side's rows in its first or in a
//! later chunk, with rows on the other side and with none. A statement's
//! rows are compared as a bag: SQL leaves a join's order open. Its `merge/`
//! statements run with hash joins off, as MergeJoins, whose rows keep the
//! native join's order.
//!
//! A join that spills is compared with the same statement resident.
//!
//! The members above a join and on its sides run in its segment ([`AROUND`],
//! [`AROUND_MERGED`]): their statements are compared with native Rust
//! TiDB's, which the record holds to Go's.
use super::tiforth_routes::{capture, Row};
use super::*;
use serde_json::Value;
use std::sync::atomic::Ordering;
use tidb_datatype::Datum;
use tidb_expr::infer_pushdown::blacklist_store_mask;
use tidb_spill_storage::{SpillEncryptionMethod, SpillStorage, SpillStorageSpec};
use tidb_vardef::OomAction;

const VERSIONS: [(&str, bool); 2] = [("optimized", true), ("legacy", false)];

/// The joins that an empty build settles, by the version they run with
/// (optimized, legacy): no row of the probe side is needed, so nothing it
/// fails on or warns of counts, in whichever chunk (docs/requirements.md,
/// "Design decisions at semantic boundaries"). Go reads the probe's first
/// chunk and tells of it, of the second where its batched Selection read
/// ahead, and of all of them in V1's outer joins and V2's joins that return
/// rows of their left build.
const SETTLED_EMPTY: &[(&str, [bool; 2])] = &[
    ("side/inner/build_left/r_", [true; 2]),
    ("side/inner/build_right/l_", [true; 2]),
    ("side/left/build_left/r_", [true; 2]),
    ("side/right/build_right/l_", [true; 2]),
    ("side/exists/l_", [false, true]),
    ("side/exists/build_left/r_", [true, false]),
    ("side/not_exists/build_left/r_", [true, false]),
];

/// Go's V2 semi joins evaluate up to four pairs of a row at once
/// (`base_semi_join.go` `maxMatchedRowNum`) and so warn for pairs past the
/// one that matches. TiForth stops at the match, as Go's V1 and MySQL do
/// (docs/requirements.md, "Design decisions at semantic boundaries"): these
/// answer Go's rows with these many of its warnings missing (#refine:#230).
const PAST_THE_MATCH: &[(&str, usize)] = &[
    ("on/exists/pair_warning", 2),
    ("on/not_exists/pair_warning", 2),
    ("on/exists_value/pair_warning", 2),
    ("on/not_exists_value/pair_warning", 2),
];

/// Go's V2 fails here on a pair past the one that matches. TiForth answers
/// as Go's V1.
const FAILS_PAST_THE_MATCH: &[&str] = &[
    "on/exists/pair_error_past",
    "on/not_exists/pair_error_past",
    "on/exists_value/pair_error_past",
    "on/not_exists_value/pair_error_past",
];

// A join under an Apply, opened again for each outer row.
const COUNT_APPLIED: &str =
    "SELECT x.id, (SELECT /*+ NO_DECORRELATE() HASH_JOIN(l, r) */ COUNT(r.id) FROM a l JOIN b r ON l.k = r.k AND l.v + x.v > 3) FROM a x";
const SUM_APPLIED: &str =
    "SELECT x.id, (SELECT /*+ NO_DECORRELATE() HASH_JOIN(l, r) */ SUM(l.v + x.id) FROM a l JOIN b r ON l.k = r.k AND r.v + x.v > 3) FROM a x";
const AGG_APPLIED: &str =
    "SELECT x.id, (SELECT /*+ NO_DECORRELATE() */ SUM(n) FROM (SELECT /*+ HASH_JOIN(l, r) HASH_AGG() */ l.v, COUNT(*) AS n FROM a l JOIN b r ON l.k = r.k AND r.v > x.v GROUP BY l.v) y) FROM a x";
/// Of the statements in [`AROUND`], those that build over no row for some
/// outer row of their Apply.
const EMPTY_BUILDS: &[&str] = &[COUNT_APPLIED, SUM_APPLIED, AGG_APPLIED];

/// Statements with members around a join, and the segments they are cut into:
/// of each one that holds a join its operators, the root first, with those on
/// the join's left and right side, and of each one that did not chain onto
/// the segment below it its root and the cause.
const AROUND: &[(&str, &[&str])] = &[
    (
        "SELECT /*+ HASH_JOIN(l, r) */ l.id + r.id, r.s, r.d FROM a l JOIN b r ON l.k = r.k",
        &["Projection HashJoin"],
    ),
    (
        "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, r.v + 2, r.s, r.d, l.u FROM a l LEFT JOIN b r ON l.k = r.k",
        &["Projection HashJoin"],
    ),
    (
        "SELECT /*+ HASH_JOIN_BUILD(r) */ l.id, r.v + 2, r.s, r.d, l.u FROM a l LEFT JOIN b r ON l.k = r.k",
        &["Projection HashJoin"],
    ),
    (
        "SELECT /*+ HASH_JOIN(l, r) */ l.id + 0, r.id FROM a l LEFT JOIN b r ON l.k = r.k WHERE r.v IS NULL OR l.v > r.v",
        &["Projection Selection HashJoin"],
    ),
    (
        "SELECT l.id, EXISTS (SELECT 1 FROM b r WHERE r.k = l.k AND r.v > l.v) + 1 FROM a l",
        &["Projection HashJoin"],
    ),
    (
        "SELECT l.id + 1 FROM a l WHERE NOT EXISTS (SELECT 1 FROM b r WHERE r.k = l.k AND r.v > l.v)",
        &["Projection HashJoin"],
    ),
    (
        "SELECT /*+ HASH_JOIN(l, r) HASH_AGG() */ l.v, COUNT(*), MAX(r.s), SUM(r.d), MIN(r.u) FROM a l JOIN b r ON l.k = r.k GROUP BY l.v",
        &["Projection HashAgg HashJoin"],
    ),
    (
        "SELECT /*+ HASH_JOIN_BUILD(l) HASH_AGG() */ r.c, COUNT(l.v), COUNT(*) FROM a l LEFT JOIN b r ON l.k = r.k GROUP BY r.c",
        &["Projection HashAgg HashJoin"],
    ),
    (
        "SELECT /*+ HASH_JOIN(l, r) HASH_AGG() */ r.i, SUM(l.v + r.v), COUNT(r.id) FROM a l JOIN b r ON l.k = r.k GROUP BY r.i",
        &["Projection HashAgg Projection HashJoin"],
    ),
    (
        "SELECT /*+ HASH_JOIN(l, r) HASH_AGG() */ r.i + 1, SUM(l.v + r.v) FROM a l LEFT JOIN b r ON l.k = r.k WHERE r.v IS NULL OR l.v > r.v GROUP BY r.i HAVING COUNT(*) > 1",
        &["Projection Selection HashAgg Projection Selection HashJoin"],
    ),
    // The rows are all of the join's.
    (
        "SELECT /*+ HASH_JOIN(l, r) */ l.id, r.id FROM a l JOIN b r ON l.k = r.k LIMIT 1000",
        &["Limit HashJoin"],
    ),
    (
        "SELECT /*+ HASH_JOIN(l, r, x) */ l.id + x.id FROM (SELECT l.id, r.v + 1 AS v FROM a l JOIN b r ON l.k = r.k) l JOIN a x ON l.v = x.v",
        &[
            "Projection Projection HashJoin",
            "Projection Projection HashJoin[Selection | -]",
            "Projection: segment.chain_shape",
        ],
    ),
    // On the join's sides.
    (
        "SELECT /*+ HASH_JOIN(l, r) */ l.id, r.id FROM a l JOIN b r ON l.k = r.v + 1",
        &["HashJoin[- | Projection]"],
    ),
    (
        "SELECT /*+ HASH_JOIN(l, r) */ l.id, r.id FROM a l JOIN b r ON l.k = r.k AND l.v + 1 > 2 AND r.v + 1 < 6",
        &["HashJoin[Selection | Selection]"],
    ),
    (
        "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, r.n, r.m, r.s FROM a l LEFT JOIN (SELECT k, s, v + 2 AS n, v + 3 AS m FROM b WHERE v + 1 > 0) r ON l.k = r.k",
        &["Projection HashJoin[- | Projection Selection]"],
    ),
    (
        "SELECT /*+ HASH_JOIN_BUILD(r) */ l.id, r.n, r.m, r.s FROM a l LEFT JOIN (SELECT k, s, v + 2 AS n, v + 3 AS m FROM b WHERE v + 1 > 0) r ON l.k = r.k AND l.v < r.m",
        &["Projection HashJoin[- | Projection Selection]"],
    ),
    (
        "SELECT /*+ HASH_JOIN(l, r) HASH_AGG() */ l.v, COUNT(*), MIN(r.m), MAX(r.m) FROM a l JOIN (SELECT k, v + 3 AS m FROM b) r ON l.k = r.k GROUP BY l.v",
        &["Projection HashAgg HashJoin[- | Projection]"],
    ),
    (
        "SELECT /*+ HASH_JOIN(l, r) */ l.id, r.m + 3 FROM a l JOIN (SELECT k, v + 3 AS m FROM b) r ON l.k = r.k WHERE l.v + 1 > 2",
        &["Projection HashJoin[Selection | Projection]"],
    ),
    (
        "SELECT /*+ HASH_JOIN(l, r) */ l.id, r.id FROM a l JOIN b r ON l.k = r.k WHERE l.v + 1 > 2 LIMIT 1000",
        &["Limit HashJoin[Selection | -]"],
    ),
    (
        COUNT_APPLIED,
        &["MaxOneRow HashAgg HashJoin[Selection | -]"],
    ),
    // Another operator on a side keeps its own segment.
    (
        "SELECT /*+ HASH_JOIN(l, r) */ l.id, r.n FROM a l JOIN (SELECT /*+ HASH_AGG() */ k, COUNT(*) AS n FROM b GROUP BY k) r ON l.k = r.k",
        &["HashJoin", "HashJoin: segment.chain_shape"],
    ),
    // Opened again for each outer row.
    (
        SUM_APPLIED,
        &["MaxOneRow HashAgg Projection HashJoin[Selection | -]"],
    ),
    (
        AGG_APPLIED,
        &["HashAgg HashJoin", "HashAgg: segment.chain_tasks"],
    ),
    // Over the join's rows a member warns, or fails.
    (
        "SELECT /*+ HASH_JOIN(l, r) */ l.id, CAST(r.s AS SIGNED) FROM a l JOIN first r ON l.k = r.k",
        &["Projection HashJoin"],
    ),
    (
        "SELECT /*+ HASH_JOIN(l, r) */ l.id, r.v + 1000 FROM a l JOIN first r ON l.k = r.k",
        &["Projection HashJoin"],
    ),
    (
        "SELECT /*+ HASH_JOIN(l, r) HASH_AGG() */ l.id, SUM(r.v + 1000) FROM a l JOIN first r ON l.k = r.k GROUP BY l.id",
        &["Projection HashAgg Projection HashJoin"],
    ),
    // No row leaves the join.
    (
        "SELECT /*+ HASH_JOIN(l, r) */ l.id, r.v + 1000 FROM a l JOIN first r ON l.k = r.k + 1000",
        &["Projection HashJoin[- | Projection]"],
    ),
    (
        "SELECT /*+ HASH_JOIN(l, r) HASH_AGG() */ l.id, COUNT(*) FROM e l JOIN b r ON l.k = r.k GROUP BY l.id",
        &["Projection HashAgg HashJoin"],
    ),
];

/// [`AROUND`] for MergeJoins, by the partial workers of a HashAgg.
const AROUND_MERGED: &[(usize, &str, &[&str])] = &[
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id + r.id, r.s, r.d FROM a l JOIN b r ON l.k = r.k",
        &["Projection MergeJoin", "Projection: segment.chain_shape"],
    ),
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.v + 2, r.s, r.d, l.u FROM a l LEFT JOIN b r ON l.k = r.k AND l.v > 0",
        &["Projection MergeJoin", "Projection: segment.chain_shape"],
    ),
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id + 0, r.id FROM a l LEFT JOIN b r ON l.k = r.k WHERE r.v IS NULL OR l.v > r.v",
        &["Projection Selection MergeJoin", "Projection: segment.chain_shape"],
    ),
    (
        5,
        "SELECT l.id + 1 FROM a l WHERE NOT EXISTS (SELECT 1 FROM b r WHERE r.k = l.k AND r.v > l.v)",
        &["Projection MergeJoin", "Projection: segment.chain_shape"],
    ),
    // The join runs one task: a HashAgg of several keeps its own segment.
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) HASH_AGG() */ l.v, COUNT(*), MAX(r.s), SUM(r.d) FROM a l JOIN b r ON l.k = r.k GROUP BY l.v",
        &[
            "MergeJoin",
            "MergeJoin: segment.chain_shape",
            "Projection: segment.chain_tasks",
        ],
    ),
    (
        1,
        "SELECT /*+ MERGE_JOIN(l, r) HASH_AGG() */ l.v, COUNT(*), MAX(r.s), SUM(r.d) FROM a l JOIN b r ON l.k = r.k GROUP BY l.v",
        &["Projection HashAgg MergeJoin", "Projection: segment.chain_shape"],
    ),
    (
        1,
        "SELECT /*+ MERGE_JOIN(l, r) HASH_AGG() */ r.i + 1, SUM(l.v + r.v) FROM a l LEFT JOIN b r ON l.k = r.k WHERE r.v IS NULL OR l.v > r.v GROUP BY r.i HAVING COUNT(*) > 1",
        &["Projection Selection HashAgg Projection Selection MergeJoin", "Projection: segment.chain_shape"],
    ),
    // Its readers keep the key's order, so members are its children.
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.v FROM a l JOIN b r ON l.id = r.id AND l.v + 1 > 2 AND r.v + 1 < 6",
        &["MergeJoin[Selection | Selection]"],
    ),
    (
        1,
        "SELECT /*+ MERGE_JOIN(l, r) HASH_AGG() */ l.k, COUNT(*), SUM(r.m) FROM a l LEFT JOIN (SELECT id, v + 3 AS m FROM b) r ON l.id = r.id GROUP BY l.k",
        &["Projection HashAgg Projection MergeJoin[- | Projection]"],
    ),
    // A LIMIT ends the reads where the native join's end: the RU tells.
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id FROM first l JOIN second r ON l.id = r.id LIMIT 3",
        &["Limit MergeJoin"],
    ),
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id FROM first l JOIN second r ON l.id = r.id LIMIT 40",
        &["Limit MergeJoin"],
    ),
    // Go limits the outer side too; it drops the upper LIMIT where an outer
    // row can match one row only.
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id FROM first l LEFT JOIN second r ON l.id = r.id LIMIT 5",
        &[
            "MergeJoin",
            "MergeJoin: segment.chain_shape",
            "Sort: segment.chain_rows",
        ],
    ),
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id FROM first l LEFT JOIN second r ON l.id = r.k LIMIT 5",
        &[
            "Limit MergeJoin",
            "Limit: segment.chain_shape",
            "Sort: segment.chain_rows",
        ],
    ),
    // The inner side ends first: the outer one is read to its end.
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id FROM first l JOIN a r ON l.id = r.id",
        &["MergeJoin"],
    ),
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id FROM a l JOIN first r ON l.id = r.id",
        &["MergeJoin"],
    ),
    // Opened again for each outer row.
    (
        5,
        "SELECT x.id, (SELECT /*+ NO_DECORRELATE() MERGE_JOIN(l, r) */ SUM(l.v + x.id) FROM a l JOIN b r ON l.id = r.id AND r.v > x.v) FROM a x",
        &["MaxOneRow: segment.chain_tasks", "Projection MergeJoin"],
    ),
    // Over the join's rows a member warns, or fails.
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, CAST(r.s AS SIGNED) FROM a l JOIN first r ON l.k = r.k",
        &["Projection MergeJoin", "Projection: segment.chain_shape"],
    ),
    (
        5,
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.v + 1000 FROM a l JOIN first r ON l.k = r.k",
        &["Projection MergeJoin", "Projection: segment.chain_shape"],
    ),
];

/// MergeJoins of a few outer rows with long groups of `grouped`, which spill,
/// and whether the inner rows of a key come in one order at every quota. They
/// do from a reader; a Sort below the join orders its ties as they come.
const SPILLED_MERGED: &[(&str, bool)] = &[
    (
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id, r.s FROM a l JOIN grouped r ON l.k = r.g",
        true,
    ),
    (
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id, r.s FROM a l LEFT JOIN grouped r ON l.k = r.g AND r.id > l.v + 1000",
        true,
    ),
    // `r.id % 7` is a key of the join, so its inner side is sorted.
    (
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id, r.s FROM a l LEFT JOIN grouped r ON l.k = r.g AND r.id % 7 = l.v",
        false,
    ),
    (
        "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id, r.s FROM grouped r RIGHT JOIN a l ON l.k = r.g AND r.id > 1000",
        true,
    ),
    (
        "SELECT /*+ MERGE_JOIN(l) */ l.id FROM a l WHERE NOT EXISTS (SELECT 1 FROM grouped r WHERE l.k = r.g AND r.id > l.id + 2390)",
        true,
    ),
];

struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: tidb_store_driver_txn::cluster_storage_test_util::SharedMemStorage,
    root_only: HashMap<String, u32>,
    agg_push_down: bool,
    /// Hash joins are off: the joins are MergeJoins.
    merge: bool,
    /// The partial workers of a HashAgg.
    agg_workers: usize,
    storage: Arc<SpillStorage>,
    /// The rows after which its parent closes the statement's executor.
    enough: usize,
    _dir: tempfile::TempDir,
}

/// What a statement answered, as the record holds Go's answer.
#[derive(Debug, PartialEq)]
enum Answer {
    Rows {
        rows: Vec<String>,
        warnings: Vec<(u16, String)>,
    },
    Error(u16, String),
}

struct Run {
    answer: Answer,
    /// The rows as they came.
    ordered: Vec<String>,
    routes: Vec<Row>,
    /// The statement's peak memory and disk.
    peak: (i64, i64),
    /// What EXPLAIN ANALYZE shows of each join: its peak memory and disk.
    joins: Vec<(Option<i64>, Option<i64>)>,
    /// The RU v2 of each executor type.
    ru: Value,
}

fn record() -> (Value, Vec<Value>) {
    let mut lines = include_str!("../../testdata/hash_join_go.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap());
    (lines.next().unwrap(), lines.collect())
}

fn go_answer(case: &Value, version: &str) -> Answer {
    let go = case.get("go").unwrap_or_else(|| &case[version]);
    let message = |entry: &Value| {
        let code = entry[0].as_u64().unwrap().try_into().unwrap();
        (code, entry[1].as_str().unwrap().to_owned())
    };
    if let Some(error) = go.get("error") {
        let (code, text) = message(error);
        return Answer::Error(code, text);
    }
    let list = |name: &str| go[name].as_array().unwrap().iter();
    let mut rows: Vec<_> = list("rows")
        .map(|row| row.as_str().unwrap().to_owned())
        .collect();
    rows.sort();
    let mut warnings: Vec<_> = list("warnings").map(message).collect();
    warnings.sort();
    Answer::Rows { rows, warnings }
}

/// Statements over a join that spills, its rows restored or never matched
/// going to the members above it, and the operators of the join's segment.
const SPILLED_BELOW: &[(&str, &str)] = &[
    (
        "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id + 1, r.s FROM big l LEFT JOIN big r ON l.k = r.v AND l.id > 9",
        "Projection HashJoin",
    ),
    (
        "SELECT /*+ HASH_JOIN_BUILD(l) HASH_AGG() */ r.k, COUNT(*), MAX(l.s) FROM big l JOIN big r ON l.k = r.k GROUP BY r.k",
        "Projection HashAgg HashJoin",
    ),
    (
        "SELECT /*+ HASH_JOIN_BUILD(l) HASH_AGG() */ l.v, COUNT(r.id), MAX(r.s) FROM big l LEFT JOIN big r ON l.k = r.v AND l.id > 9 GROUP BY l.v",
        "Projection HashAgg HashJoin",
    ),
    (
        "SELECT /*+ HASH_JOIN_BUILD(r) HASH_AGG() */ l.v, COUNT(r.id), MAX(r.s) FROM big l LEFT JOIN big r ON l.k = r.v AND l.id > 9 GROUP BY l.v",
        "Projection HashAgg HashJoin",
    ),
    (
        "SELECT /*+ HASH_AGG() */ l.v, COUNT(*), MAX(l.s) FROM big l WHERE NOT EXISTS (SELECT 1 FROM big r WHERE l.k = r.v AND l.s <> r.s) GROUP BY l.v",
        "Projection HashAgg HashJoin",
    ),
    (
        "SELECT /*+ HASH_JOIN_BUILD(r) */ l.id, r.n, r.s FROM big l JOIN (SELECT k, s, v + 1 AS n FROM big) r ON l.k = r.k",
        "Projection HashJoin[- | Projection]",
    ),
    (
        "SELECT /*+ HASH_JOIN_BUILD(l) HASH_AGG() */ r.n, COUNT(*), MAX(l.s) FROM big l JOIN (SELECT k + 0 AS n FROM big) r ON l.k = r.n GROUP BY r.n",
        "Projection HashAgg HashJoin[- | Projection Selection]",
    ),
];

/// The joins that spill, over [`BIG`] rows a side: every kind of join the
/// core runs, with the build on either side where the plan lets it be.
const SPILLED: &[&str] = &[
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, r.id FROM big l JOIN big r ON l.k = r.k AND l.s <= r.s",
    "SELECT /*+ HASH_JOIN_BUILD(r) */ l.id, r.id FROM big l JOIN big r ON l.k <=> r.k",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, r.id, r.s FROM big l LEFT JOIN big r ON l.k = r.v AND l.id > 9",
    "SELECT /*+ HASH_JOIN_BUILD(r) */ l.id, r.id, r.s FROM big l LEFT JOIN big r ON l.k = r.v AND l.id > 9",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, r.id, l.s FROM big l RIGHT JOIN big r ON l.v = r.k AND l.s < r.s",
    "SELECT /*+ HASH_JOIN_BUILD(r) */ l.id, r.id, l.s FROM big l RIGHT JOIN big r ON l.v = r.k AND l.s < r.s",
    "SELECT l.id FROM big l WHERE EXISTS (SELECT 1 FROM big r WHERE l.k = r.v AND l.s <> r.s)",
    "SELECT l.id FROM big l WHERE NOT EXISTS (SELECT 1 FROM big r WHERE l.k = r.v AND l.s <> r.s)",
    "SELECT l.id, EXISTS (SELECT 1 FROM big r WHERE l.k = r.v AND l.s <> r.s) FROM big l",
    "SELECT l.id, l.k NOT IN (SELECT v FROM big r WHERE l.s <> r.s) FROM big l",
];

const BIG: i64 = 3_000;

/// Joins over `wide`, whose inputs keep the columns that the join does not read,
/// and those that keep none (`PlannedJoin::kept`).
const KEEPING: &[&str] = &[
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, l.s, l.d, r.id, r.t, r.j, r.f FROM wide l JOIN wide r ON l.k = r.k",
    "SELECT /*+ HASH_JOIN_BUILD(r) */ l.k, l.s, l.t, r.k, r.s, r.d FROM wide l JOIN wide r ON l.k = r.v",
    // One side keeps nothing, or has no output.
    "SELECT /*+ HASH_JOIN_BUILD(r) */ l.k, r.id, r.d FROM wide l JOIN wide r ON l.k = r.k",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ r.s FROM wide l JOIN wide r ON l.k = r.k",
    // A string key that is an output.
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.s, r.s, r.d FROM wide l JOIN wide r ON l.s = r.s",
    // Rows without a match on either side, whose other columns are NULL.
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, l.s, r.k, r.s, r.d, r.t, r.j, r.f FROM wide l LEFT JOIN wide r ON l.k = r.v",
    "SELECT /*+ HASH_JOIN_BUILD(r) */ l.id, l.s, r.k, r.s, r.d, r.t, r.j, r.f FROM wide l LEFT JOIN wide r ON l.k = r.v",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.s, l.d, l.t, l.f, r.id, r.j FROM wide l RIGHT JOIN wide r ON l.v = r.k",
    "SELECT /*+ HASH_JOIN_BUILD(r) */ l.s, l.d, l.t, l.f, r.id, r.j FROM wide l RIGHT JOIN wide r ON l.v = r.k",
    // The conditions read outputs too.
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.s, l.d, r.s, r.d FROM wide l JOIN wide r ON l.k = r.k AND l.d <= r.d",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.s, l.d, r.s, r.d, r.t FROM wide l LEFT JOIN wide r ON l.k = r.v AND l.s < r.s",
    "SELECT /*+ HASH_JOIN_BUILD(r) */ l.s, l.d, r.s, r.d, r.t FROM wide l LEFT JOIN wide r ON l.k = r.v AND l.s < r.s",
    // Not in the order of the tables, some of the join's columns only, and one of
    // them again: a Projection above the join.
    "SELECT /*+ HASH_JOIN_BUILD(l) */ r.s, l.s FROM wide l JOIN wide r ON l.k = r.k",
    "SELECT /*+ HASH_JOIN_BUILD(r) */ r.d, l.s, l.k, r.d, l.s, l.k FROM wide l JOIN wide r ON l.k = r.k",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ r.s, l.t, r.k, r.s, l.id FROM wide l LEFT JOIN wide r ON l.k = r.v AND l.d < r.d",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ r.t, r.t FROM wide l RIGHT JOIN wide r ON l.v = r.k",
    // TiDB filters a side: with a column that the join reads, or a kept one.
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, l.s, r.s, r.d FROM wide l JOIN wide r ON l.k = r.k WHERE l.k + 1 > 700",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, l.s, r.s, r.d FROM wide l JOIN wide r ON l.k = r.k WHERE r.f + 1 > 1000",
    "SELECT /*+ HASH_JOIN_BUILD(r) */ r.j, l.s, l.v FROM wide l JOIN wide r ON l.k = r.k WHERE l.v + 1 < 30 AND LENGTH(r.s) + 1 > 9",
    "SELECT /*+ HASH_JOIN_BUILD(r) */ l.s, l.d, r.s, r.t FROM wide l LEFT JOIN wide r ON l.k = r.k AND r.v + 1 > 500 WHERE l.id + 1 > 900",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.s, l.d, r.t, r.s FROM wide l RIGHT JOIN wide r ON l.v = r.k AND l.d + 1 > 800",
];
/// As `KEEPING`, where the filter of the build side leaves few rows or none.
const KEEPING_FEW: &[&str] = &[
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, l.s, r.s, r.d FROM wide l JOIN wide r ON l.k = r.k WHERE l.id % 100 = 3 AND l.v + 1 > 0",
    "SELECT /*+ HASH_JOIN_BUILD(r) */ r.s, l.s, r.s, l.t FROM wide l LEFT JOIN wide r ON l.k = r.k AND r.v + 1 < 40",
    "SELECT /*+ HASH_JOIN_BUILD(r) */ l.s, l.t, r.s FROM wide l LEFT JOIN wide r ON l.k = r.k AND r.v + 1 < 0",
];
const KEEPING_NONE: &[&str] = &[
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, l.f, r.v FROM wide l JOIN wide r ON l.k = r.k",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, r.id FROM wide l JOIN wide r ON l.s = r.s",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.s, r.s FROM wide l JOIN wide r ON l.s = r.s",
    "SELECT l.s FROM wide l WHERE EXISTS (SELECT 1 FROM wide r WHERE l.k = r.v AND l.s <> r.s)",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.s, r.s FROM wide l LEFT JOIN wide r ON l.k = r.v AND l.id > 9",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ CONCAT(l.s, r.s) FROM wide l JOIN wide r ON l.k = r.k",
    "SELECT /*+ HASH_JOIN_BUILD(l) */ r.f, l.id, r.f FROM wide l JOIN wide r ON l.k = r.k WHERE l.v + 1 > 9",
    // A side with more than a filter.
    "SELECT /*+ HASH_JOIN_BUILD(l) */ l.s, r.s FROM wide l JOIN (SELECT k + 1 AS k, s FROM wide) r ON l.k = r.k",
    "SELECT /*+ MERGE_JOIN(l, r) */ l.s, r.s FROM wide l JOIN wide r ON l.k = r.k",
];

impl Fixture {
    fn new(record: &Value) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let storage = SpillStorage::open(SpillStorageSpec {
            path: dir.path().into(),
            quota_bytes: -1,
            encryption: SpillEncryptionMethod::Plaintext,
        });
        let strings = |name: &str| {
            let list = record[name].as_array().unwrap().iter();
            list.map(|text| text.as_str().unwrap().to_owned())
                .collect::<Vec<_>>()
        };
        let mut fixture = Self {
            catalog: tidb_infoschema_perfschema::mock_catalog(),
            store: Default::default(),
            root_only: strings("root_only")
                .into_iter()
                .map(|name| (name, blacklist_store_mask("tikv")))
                .collect(),
            agg_push_down: false,
            merge: false,
            agg_workers: 5,
            storage: Arc::new(storage.unwrap()),
            enough: usize::MAX,
            _dir: dir,
        };
        for sql in strings("setup") {
            if sql.starts_with("CREATE") {
                crate::run_create_table_on(&sql, &mut fixture.catalog).unwrap();
            } else {
                let ctx = fixture.ctx(false, 1 << 30, false);
                crate::run_insert_on(&sql, &mut fixture.catalog, &ctx).unwrap();
            }
        }
        fixture
    }

    /// `big`: two rows a key, a NULL key now and then, `v` with keys no `k`
    /// has, and a wide `s`.
    fn add_big(&mut self) {
        let table = "CREATE TABLE big (id BIGINT PRIMARY KEY, k BIGINT, v BIGINT, s VARCHAR(100))";
        crate::run_create_table_on(table, &mut self.catalog).unwrap();
        let rows: Vec<_> = (1..=BIG)
            .map(|id| {
                let k = match id % 100 {
                    0 => "NULL".to_owned(),
                    _ => (id / 2).to_string(),
                };
                format!("({id},{k},{},'{:0>60}')", id * 2 / 3, id * 7919 % BIG)
            })
            .collect();
        let ctx = self.ctx(false, 1 << 30, false);
        let insert = format!("INSERT INTO big VALUES {}", rows.join(","));
        crate::run_insert_on(&insert, &mut self.catalog, &ctx).unwrap();
    }

    /// `wide`: as `big`, with columns of other types, each with NULLs, and `none`
    /// without a row.
    fn add_wide(&mut self) {
        let ctx = self.ctx(false, 1 << 30, false);
        for name in ["wide", "none"] {
            let table = format!("CREATE TABLE {name} (id BIGINT PRIMARY KEY, k BIGINT, v BIGINT, s VARCHAR(100), d DECIMAL(20,4), t DATETIME(3), j JSON, f FLOAT)");
            crate::run_create_table_on(&table, &mut self.catalog).unwrap();
        }
        let rows: Vec<_> = (1..=BIG)
            .map(|id| {
                let or_null = |every: i64, value: String| match id % every {
                    0 => "NULL".to_owned(),
                    _ => value,
                };
                let row = [
                    id.to_string(),
                    or_null(100, (id / 2).to_string()),
                    (id * 2 / 3).to_string(),
                    or_null(
                        7,
                        format!("'{}{}'", id / 3, "s".repeat(id as usize / 3 * 7919 % 41)),
                    ),
                    or_null(11, format!("{}.{:04}", id * 7919 % BIG, id)),
                    or_null(
                        13,
                        format!("'2024-02-{:02} 03:04:05.{:03}'", 1 + id % 28, id % 1000),
                    ),
                    or_null(17, format!("'{{\"id\": {id}}}'")),
                    or_null(5, format!("{id}.5")),
                ];
                format!("({})", row.join(","))
            })
            .collect();
        let insert = format!("INSERT INTO wide VALUES {}", rows.join(","));
        crate::run_insert_on(&insert, &mut self.catalog, &ctx).unwrap();
    }

    /// `grouped`: 600 rows for each `k` of `a`, in its order.
    fn add_grouped(&mut self) {
        let table = "CREATE TABLE grouped (g BIGINT, id BIGINT, s VARCHAR(100), PRIMARY KEY (g, id) CLUSTERED)";
        crate::run_create_table_on(table, &mut self.catalog).unwrap();
        let rows: Vec<_> = (0..2_400)
            .map(|id| format!("({},{id},'{:0>60}')", id % 4, id * 7919 % 2_400))
            .collect();
        let ctx = self.ctx(false, 1 << 30, false);
        let insert = format!("INSERT INTO grouped VALUES {}", rows.join(","));
        crate::run_insert_on(&insert, &mut self.catalog, &ctx).unwrap();
    }

    /// The versions of the joins: a MergeJoin has one.
    fn versions(&self) -> &'static [(&'static str, bool)] {
        match self.merge {
            true => &[("merge", false)],
            false => &VERSIONS,
        }
    }

    fn ctx(&self, v2: bool, quota: i64, tiforth: bool) -> crate::StmtContext {
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = 1.0;
        env.session.projection_concurrency = 1.0;
        env.session.hash_join_concurrency = 5.0;
        env.session.use_hash_join_v2 = v2;
        let memory = crate::StatementMemory::new(quota, OomAction::Log, 1)
            .with_spill_storage(self.storage.clone())
            .with_tmp_storage_on_oom(true)
            .with_tiforth_enabled(tiforth);
        crate::StmtContext::for_query_with_memory(memory)
            .with_optimizer_cost_env(env)
            .with_enable_null_aware_anti_join(true)
            .with_allow_agg_push_down(self.agg_push_down)
            .with_pushdown_blacklists((self.root_only.clone().into(), Default::default()))
            .with_executor_chunk_sizes(32, 32)
            .with_hashagg_concurrency(self.agg_workers, 5)
            .with_enable_hash_join(!self.merge)
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_txn_store(Box::new(self.store.clone()))
            .with_ruv2_metrics(Some(Default::default()))
    }

    fn run(&self, sql: &str, v2: bool, quota: i64) -> Run {
        self.run_with(sql, v2, quota, true)
    }

    fn run_with(&self, sql: &str, v2: bool, quota: i64, tiforth: bool) -> Run {
        let ctx = self.ctx(v2, quota, tiforth);
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let mut plan = crate::driver::optimize_query_stmt(&query, &self.catalog, "test", &ctx)
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        prepare_execution_plan(&mut plan, &self.catalog, &ctx).unwrap();
        let state = role_build_state(StatementRole::Query);
        let mut rows = vec![];
        // An Apply builds its inner side as it runs.
        let (result, routes) = capture::rows(|| -> Result<(), DriverError> {
            let mut executor = build_root(&plan, &self.catalog, &ctx, state)?;
            let types: Vec<_> = executor.ret_field_types().to_vec();
            let mut drain = || -> Result<(), crate::ExecError> {
                executor.open()?;
                loop {
                    let mut chunk = executor.new_chunk();
                    executor.next(&mut chunk)?;
                    if chunk.num_rows() == 0 {
                        return Ok(());
                    }
                    for i in 0..chunk.num_rows() {
                        let row = chunk.get_row(i).get_datum_row(&types);
                        rows.push(row.iter().map(text).collect::<Vec<_>>().join(" "));
                    }
                    if rows.len() >= self.enough {
                        return Ok(());
                    }
                }
            };
            let result = drain();
            executor.close()?;
            Ok(result?)
        });
        let ordered = rows.clone();
        rows.sort();
        let mut warnings: Vec<_> = ctx
            .take_warnings()
            .iter()
            .map(|warning| (warning.code(), warning.message().to_string()))
            .collect();
        warnings.sort();
        let memory = ctx.statement_memory();
        let held = memory.stmt_disk_tracker().bytes_consumed();
        assert_eq!(held, 0, "{sql}: disk after the close");
        // Some native joins leave a few bytes until the statement ends.
        let held = memory.stmt_tracker().bytes_consumed();
        assert!(!tiforth || held == 0, "{sql}: {held} bytes after the close");
        let peak = (
            memory.stmt_tracker().max_consumed(),
            memory.stmt_disk_tracker().max_consumed(),
        );
        let joins = routes.iter().filter(|row| row.operator == "HashJoin");
        let joins = joins.map(|join| {
            let id = join.node.parse().unwrap();
            let memory_tracker = memory.stmt_tracker().search_tracker_without_lock(id);
            let disk_tracker = memory.stmt_disk_tracker().search_tracker_without_lock(id);
            (
                memory_tracker.map(|tracker| tracker.max_consumed()),
                disk_tracker.map(|tracker| tracker.max_consumed()),
            )
        });
        let joins = joins.collect();
        memory.finish_statement();
        let ru = crate::host_parity::ru(ctx.ruv2_metrics().unwrap());
        let answer = match result {
            Ok(()) => Answer::Rows { rows, warnings },
            Err(error) => {
                let error = error.to_mysql_error();
                Answer::Error(error.code, error.message.to_string())
            }
        };
        Run {
            answer,
            ordered,
            routes,
            peak,
            joins,
            ru,
        }
    }
}

fn text(value: &Datum) -> String {
    match value {
        Datum::Null => "<nil>".to_owned(),
        value => value.sql_string().unwrap(),
    }
}

fn joins(row: &Row) -> bool {
    matches!(row.operator.as_str(), "HashJoin" | "MergeJoin")
}

/// Every join of `run` is TiForth's.
fn check_routes(run: &Run) -> Result<(), String> {
    let mut joins = run.routes.iter().filter(|row| joins(row)).peekable();
    if joins.peek().is_none() || !joins.all(|row| row.engine == "tiforth") {
        return Err(format!("routes {:?}", run.routes));
    }
    Ok(())
}

/// The first row in which `got` differs from `want`, or the answers.
fn difference(got: &Run, want: &Run) -> String {
    if let Answer::Error(code, message) = &got.answer {
        return format!("error {code} after {} rows: {message}", got.ordered.len());
    }
    let [ours, theirs] = [got, want].map(|run| &run.ordered);
    let rows = ours.len().max(theirs.len());
    match (0..rows).find(|&at| ours.get(at) != theirs.get(at)) {
        Some(at) => format!(
            "row {at} is {:?} for {:?}, of {} for {} rows",
            ours.get(at),
            theirs.get(at),
            ours.len(),
            theirs.len()
        ),
        None => format!("{:?} for {:?}", got.answer, want.answer),
    }
}

/// The segments of `run` as [`AROUND`] writes them, sorted.
fn segments(run: &Run) -> Vec<String> {
    let mut rows: Vec<&Row> = Vec::new();
    // An Apply's inner side is built for each outer row.
    for row in &run.routes {
        if !rows.iter().any(|seen| seen.node == row.node) {
            rows.push(row);
        }
    }
    let node = |id: &String| rows.iter().find(|row| row.node == *id).copied();
    let root = |row: &Row| row.folded_into.clone().unwrap_or_else(|| row.node.clone());
    let roots = rows.iter().filter(|row| joins(row));
    // The members of the segment of `join` from the node `id` down to a join.
    let chain = |join: &Row, id: &String| {
        let mut at = node(id);
        let mut operators = vec![];
        while let Some(row) = at.filter(|row| root(row) == root(join)) {
            operators.push(row.operator.clone());
            at = match joins(row) {
                true => None,
                false => node(&row.children[0]),
            };
        }
        operators.join(" ")
    };
    let chains = roots.map(|join| {
        let sides = [0, 1].map(|side| chain(join, &join.children[side]));
        let above = chain(join, &root(join));
        if sides.iter().all(String::is_empty) {
            return above;
        }
        let [left, right] = sides.map(|side| match side.as_str() {
            "" => "-".to_owned(),
            _ => side,
        });
        format!("{above}[{left} | {right}]")
    });
    let cuts = rows.iter().filter_map(|row| {
        let cause = row.segment_cut.as_ref()?;
        Some(format!("{}: {cause}", row.operator))
    });
    let mut segments: Vec<_> = chains.chain(cuts).collect();
    segments.sort();
    segments
}

/// The statements of the record under `prefix`, with both versions.
fn answers_as_go(prefix: &str) {
    let (setup, cases) = record();
    let mut fixture = Fixture::new(&setup);
    fixture.agg_push_down = prefix == "pushed_agg/";
    fixture.merge = prefix.starts_with("merge/");
    let mut failed = vec![];
    let mut run = 0;
    for case in &cases {
        let id = case["id"].as_str().unwrap();
        if !id.starts_with(prefix) {
            continue;
        }
        let sql = case["sql"].as_str().unwrap();
        for &(version, v2) in fixture.versions() {
            run += 1;
            let got = fixture.run(sql, v2, 1 << 30);
            // A plan only V2 has.
            if case.get("go").is_none() && case.get(version).is_none() {
                continue;
            }
            let mut want = go_answer(case, version);
            if v2 && FAILS_PAST_THE_MATCH.contains(&id) {
                assert!(matches!(want, Answer::Error(1690, _)), "{id}: {want:?}");
                want = go_answer(case, "legacy");
            }
            let settled = id.ends_with("_empty")
                && SETTLED_EMPTY
                    .iter()
                    .any(|(side, versions)| id.starts_with(side) && versions[usize::from(!v2)]);
            if settled {
                match &mut want {
                    Answer::Rows { rows, warnings } if rows.is_empty() => warnings.clear(),
                    Answer::Error(1690, _) => {
                        want = Answer::Rows {
                            rows: vec![],
                            warnings: vec![],
                        }
                    }
                    want => panic!("{id} {version}: {want:?}"),
                }
            }
            let past = PAST_THE_MATCH.iter().find(|(past, _)| *past == id);
            if let (true, Some((_, missing)), Answer::Rows { warnings, .. }) = (v2, past, &mut want)
            {
                let Answer::Rows { warnings: ours, .. } = &got.answer else {
                    panic!("{id} {version}: {:?}", got.answer);
                };
                // Both are sorted.
                let mut ours = ours.iter().peekable();
                let all = warnings.len();
                warnings.retain(|warning| ours.next_if_eq(&warning).is_some());
                assert_eq!(all - warnings.len(), *missing, "{id}: Go's warnings kept");
            }
            if got.answer != want {
                failed.push(format!(
                    "{id} {version}: {sql}\n  TiForth {:?}\n  Go      {want:?}",
                    got.answer
                ));
            } else if id == "dual/no_column" {
                // TiForth has no RAND.
                let mut joins = got.routes.iter().filter(|row| row.operator == "HashJoin");
                assert!(joins.all(|join| join.engine == "native"), "{id} {version}");
            } else if let Err(error) = check_routes(&got) {
                failed.push(format!("{id} {version}: {sql}\n  {error}"));
            } else if fixture.merge {
                let native = fixture.run_with(sql, v2, 1 << 30, false);
                if got.ordered != native.ordered && matches!(got.answer, Answer::Rows { .. }) {
                    failed.push(format!(
                        "{id}: {sql}\n  TiForth's order {:?}\n  native {:?}",
                        got.ordered, native.ordered
                    ));
                }
            }
        }
    }
    assert!(run > 0, "no statement under {prefix}");
    assert!(
        failed.is_empty(),
        "{} of {run} differ:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

#[test]
fn joins_over_empty_and_null_sides_answer_as_go() {
    answers_as_go("tables/");
}

#[test]
fn joins_by_each_condition_answer_as_go() {
    answers_as_go("on/");
}

/// A side's own condition fails exactly where Go evaluates it: also when the
/// other side is empty.
#[test]
fn conditions_over_one_side_fail_as_go() {
    answers_as_go("side/");
}

#[test]
fn in_and_not_in_answer_as_go() {
    answers_as_go("in/");
}

/// Key columns of two types, which Go compares without a cast: as the wider
/// one of two, an ENUM as its number or as its label, and one column in two
/// keys. A NULL's column (`SELECT NULL`) matches a NULL alone, by `<=>`.
#[test]
fn keys_of_two_types_answer_as_go() {
    answers_as_go("types/");
}

/// An aggregate pushed below the join gives an unmatched row its values.
#[test]
fn joins_over_a_pushed_aggregate_answer_as_go() {
    answers_as_go("pushed_agg/");
}

#[test]
fn joins_around_other_operators_answer_as_go() {
    answers_as_go("around/");
}

/// A TableDual that no column is read of, on one side or on both, where a
/// condition on the pair reads no column either.
#[test]
fn joins_over_a_side_without_columns_answer_as_go() {
    answers_as_go("dual/");
}

#[test]
fn merge_joins_over_empty_and_null_sides_answer_as_go() {
    answers_as_go("merge/tables/");
}

#[test]
fn merge_joins_by_each_condition_answer_as_go() {
    answers_as_go("merge/on/");
}

/// The outer side is read to its end over an empty inner one, as Go reads
/// it: what it fails on or warns of counts.
#[test]
fn merge_joins_with_conditions_over_one_side_fail_as_go() {
    answers_as_go("merge/side/");
}

#[test]
fn merge_joins_of_in_and_not_in_answer_as_go() {
    answers_as_go("merge/in/");
}

#[test]
fn merge_joins_around_other_operators_answer_as_go() {
    answers_as_go("merge/around/");
}

/// A MergeJoin ends with its outer input, so it does not need the inner row
/// that fails here. TiForth answers, unless a HashAgg in its segment takes the
/// page that carries the error. Go 455ad14a fails in both statements, as that row
/// is in the chunk it reads; with the row in a later chunk it answers both.
/// Either outcome is allowed (TiForth docs/requirements.md, "A MergeJoin ends
/// with its outer input"), so these are not in the record.
#[test]
fn a_merge_join_answers_before_an_inner_row_it_does_not_need() {
    let mut fixture = Fixture::new(&record().0);
    let ctx = fixture.ctx(false, 1 << 30, false);
    for sql in [
        "CREATE TABLE one (k BIGINT PRIMARY KEY)",
        "CREATE TABLE four (k BIGINT PRIMARY KEY, v BIGINT)",
    ] {
        crate::run_create_table_on(sql, &mut fixture.catalog).unwrap();
    }
    for sql in [
        "INSERT INTO one VALUES (1)",
        "INSERT INTO four VALUES (1,1),(2,2),(3,3),(4,9223372036854775807)",
    ] {
        crate::run_insert_on(sql, &mut fixture.catalog, &ctx).unwrap();
    }
    fixture.merge = true;
    let joined = "one l LEFT JOIN (SELECT k, v + 1 AS w FROM four) s ON l.k = s.k";
    let run = |fixture: &Fixture, sql: &str| {
        let run = fixture.run(sql, false, 1 << 30);
        check_routes(&run).unwrap_or_else(|e| panic!("{sql}: {e}"));
        run.answer
    };
    let one_row = |row: &str| Answer::Rows {
        rows: vec![row.to_owned()],
        warnings: vec![],
    };
    let alone = run(&fixture, &format!("SELECT l.k, s.w FROM {joined}"));
    assert!(alone == one_row("1 2"), "{alone:?}");
    let grouped = format!("SELECT /*+ HASH_AGG() */ s.w, COUNT(*) FROM {joined} GROUP BY s.w");
    // Several partial workers keep the HashAgg in a segment of its own, which
    // receives the rows without the page.
    let apart = run(&fixture, &grouped);
    assert!(apart == one_row("2 1"), "{apart:?}");
    fixture.agg_workers = 1;
    let fused = run(&fixture, &grouped);
    assert!(matches!(fused, Answer::Error(1690, _)), "{fused:?}");
}

/// A MergeJoin below its memory quota writes the inner rows of a key to
/// disk, and answers in the same order.
#[test]
fn merge_joins_that_spill_answer_as_resident() {
    let mut fixture = Fixture::new(&record().0);
    fixture.add_grouped();
    fixture.merge = true;
    for &(sql, one_order) in SPILLED_MERGED {
        let resident = fixture.run(sql, false, 1 << 30);
        check_routes(&resident).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert_eq!(resident.peak.1, 0, "{sql}: resident");
        assert!(!resident.ordered.is_empty(), "{sql}: no rows");
        // `a` is sorted by the key in each.
        let sorts = resident.routes.iter().filter(|row| row.operator == "Sort");
        let sorts = sorts.count();
        assert_eq!(sorts, if one_order { 1 } else { 2 }, "{sql}: sorts");
        for part in [2, 4] {
            let spilled = fixture.run(sql, false, resident.peak.0 / part);
            assert!(spilled.peak.1 > 0, "{sql}: no spill at 1/{part}");
            assert!(
                spilled.answer == resident.answer
                    && (!one_order || spilled.ordered == resident.ordered),
                "{sql}: at 1/{part} {}",
                difference(&spilled, &resident)
            );
        }
    }
}

/// A join below its memory quota writes its rows to disk, answers what it
/// answers resident, and leaves nothing behind.
#[test]
fn joins_that_spill_answer_as_resident() {
    let mut fixture = Fixture::new(&record().0);
    fixture.add_big();
    for sql in SPILLED {
        for (version, v2) in VERSIONS {
            let resident = fixture.run(sql, v2, 1 << 30);
            check_routes(&resident).unwrap_or_else(|e| panic!("{sql} {version}: {e}"));
            assert_eq!(resident.peak.1, 0, "{sql} {version}: resident");
            let Answer::Rows { rows, .. } = &resident.answer else {
                panic!("{sql} {version}: {:?}", resident.answer)
            };
            assert!(!rows.is_empty(), "{sql} {version}: no rows");
            let spilled = fixture.run(sql, v2, resident.peak.0 / 2);
            assert!(
                spilled.peak.1 > 0,
                "{sql} {version}: no spill at half of {:?}",
                resident.peak
            );
            assert!(
                spilled.answer == resident.answer,
                "{sql} {version}: other rows"
            );
        }
    }
}

/// The columns that a join does not read stay in the chunks of its inputs, and
/// reach the parent as native ones do: with no row on a side, and from disk.
#[test]
fn joins_whose_inputs_keep_columns_answer_as_native() {
    use tiforth_sql_projection::tiforth_sql_push::hashjoin::KEEPING as JOINS;
    let mut fixture = Fixture::new(&record().0);
    fixture.add_wide();
    let check = |sql: &str, v2: bool, keeps: usize, spills: bool| -> Result<(), String> {
        let native = fixture.run_with(sql, v2, 1 << 30, false);
        JOINS.set(0);
        let resident = fixture.run(sql, v2, 1 << 30);
        check_routes(&resident)?;
        if JOINS.get() != keeps {
            let segments = segments(&resident);
            return Err(format!("{} keep, in {segments:?}", JOINS.get()));
        }
        if resident.answer != native.answer {
            return Err(difference(&resident, &native));
        }
        // An empty side leaves the native joins more or less to read.
        if !sql.contains("none ") && resident.ru != native.ru {
            return Err(format!("RU {}, native {}", resident.ru, native.ru));
        }
        if !spills {
            return Ok(());
        }
        let peak = resident.peak;
        if native.ordered.is_empty() || peak.1 > 0 {
            return Err(format!("{} rows, {peak:?}", native.ordered.len()));
        }
        let spilled = fixture.run(sql, v2, peak.0 / 2);
        if spilled.peak.1 == 0 {
            return Err(format!("no spill at half of {peak:?}"));
        }
        match spilled.answer == native.answer {
            true => Ok(()),
            false => Err(format!("spilled: {}", difference(&spilled, &native))),
        }
    };
    let mut failed = vec![];
    let keeps = [
        (KEEPING, 1, true),
        (KEEPING_FEW, 1, false),
        (KEEPING_NONE, 0, false),
    ];
    let keeps = (keeps.iter())
        .flat_map(|(all, keeps, spills)| all.iter().map(move |sql| (sql, *keeps, *spills)));
    for (sql, keeps, spills) in keeps {
        let empty = [("wide l", "none l"), ("wide r", "none r")];
        let empty = empty.map(|(side, none)| sql.replace(side, none));
        for (at, sql) in [*sql, &empty[0], &empty[1]].into_iter().enumerate() {
            for (version, v2) in VERSIONS {
                if let Err(error) = check(sql, v2, keeps, at == 0 && spills) {
                    failed.push(format!("{sql} {version}: {error}"));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Whatever the quota leaves a join whose inputs keep columns, and whichever pages
/// its tasks then write themselves, it answers as with enough or fails for its
/// quota. It holds nothing after that ([`Fixture::run`]), nor where its parent has
/// enough rows early.
#[test]
fn a_join_whose_inputs_keep_columns_ends_at_every_quota() {
    use tiforth_sql_projection::tiforth_sql_push::lane_writer::HANDED_UP;
    let mut fixture = Fixture::new(&record().0);
    fixture.add_wide();
    HANDED_UP.set([0; 2]);
    // Inner, with rows of either side without a match, with a condition, below a
    // Projection, and with filters.
    for sql in [0, 5, 6, 10, 13, 18, 19].map(|at| KEEPING[at]) {
        for (version, v2) in VERSIONS {
            fixture.enough = usize::MAX;
            let whole = fixture.run(sql, v2, 1 << 30);
            assert!(matches!(whole.answer, Answer::Rows { .. }), "{sql}");
            let all = whole.ordered.len();
            for part in 1..=6 {
                let quota = whole.peak.0 * part / 6;
                let case = format!("{version}, quota {quota} of {:?}: {sql}", whole.peak);
                fixture.enough = usize::MAX;
                let run = fixture.run(sql, v2, quota);
                assert!(
                    run.answer == whole.answer || matches!(run.answer, Answer::Error(8175, _)),
                    "{case}: {}",
                    difference(&run, &whole)
                );
                let enough = if part % 2 == 0 { 1 } else { all / 2 };
                fixture.enough = enough;
                let run = fixture.run(sql, v2, quota);
                let ended = run.ordered.len() >= enough && run.ordered.len() <= all;
                assert!(
                    ended || matches!(run.answer, Answer::Error(8175, _)),
                    "{case}: {} rows for {enough}",
                    run.ordered.len()
                );
            }
        }
    }
    let [written, pages] = HANDED_UP.get();
    assert!(written > 0 && pages > 0, "{written}, {pages}");
}

/// A Projection that computes nothing above a join whose inputs keep columns has no
/// pipe of its own. EXPLAIN ANALYZE shows it and the join as it shows those of the
/// same rows that TiForth projects: rows, time and workers. Both have the loops of
/// the same join without a Projection, if no chunk has rows of several pages.
#[test]
fn explain_analyze_shows_a_projection_that_a_join_does_the_work_of() {
    use tiforth_sql_projection::tiforth_sql_push::hashjoin::KEEPING as JOINS;
    use tiforth_sql_projection::tiforth_sql_push::lane_writer::page_by_page;
    // Name, rows, loops, workers.
    type Line = (String, String, Option<String>, Option<String>);
    let mut fixture = Fixture::new(&record().0);
    fixture.add_wide();
    let shown = |sql: &str, v2: bool, keeps: usize| {
        let ctx = fixture.ctx(v2, 1 << 30, true);
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let tidb_ast::QueryStmt::Select(select) = &*query else {
            panic!("not a SELECT: {sql}")
        };
        JOINS.set(0);
        let format = crate::ExplainFormat::Brief;
        let (_, lines) = page_by_page(|| {
            crate::explain_analyze_select_stmt(select, &fixture.catalog, "test", &ctx, format)
        })
        .unwrap();
        ctx.statement_memory().finish_statement();
        assert_eq!(JOINS.get(), keeps, "{sql}");
        let line = |line: &Vec<Datum>| {
            let (name, info) = (text(&line[0]), text(&line[5]));
            let part = |key: &str| {
                let part = info.split(", ").find_map(|part| part.strip_prefix(key));
                part.map(str::to_owned)
            };
            let time = part("time:").unwrap_or_else(|| panic!("{sql}: no time: {info}"));
            assert_ne!(time, "0s", "{sql}: {name}");
            assert!(
                text(&line[7]).ends_with("B") || text(&line[7]).ends_with("Bytes"),
                "{sql}: {line:?}"
            );
            (name, text(&line[2]), part("loops:"), part("Concurrency:"))
        };
        lines[..2].iter().map(line).collect::<Vec<Line>>()
    };
    for (version, v2) in VERSIONS {
        for (join, many) in [
            ("wide l JOIN wide r ON l.k = r.k", true),
            (
                "wide l JOIN wide r ON l.k = r.k WHERE l.id + 1 > 2900",
                false,
            ),
            ("wide l JOIN none r ON l.k = r.k", false),
        ] {
            let hint = "/*+ HASH_JOIN_BUILD(l) */";
            let alone = shown(&format!("SELECT {hint} l.id, l.s, r.s FROM {join}"), v2, 1);
            assert!(alone[0].0.contains("HashJoin"), "{alone:?}");
            // The same columns of the join, one of them computed.
            let projected = shown(
                &format!("SELECT {hint} r.s, l.id + 0, l.s FROM {join}"),
                v2,
                0,
            );
            for columns in [
                "r.s, l.id, l.s",
                "r.s, l.s, l.id, r.s, l.s",
                "l.s, r.s, l.id",
            ] {
                let sql = format!("SELECT {hint} {columns} FROM {join}");
                let kept = shown(&sql, v2, 1);
                for (kept, projected) in kept.iter().zip(&projected) {
                    let apart = |(name, rows, _, workers): &Line| {
                        (name.clone(), rows.clone(), workers.clone())
                    };
                    assert_eq!(apart(kept), apart(projected), "{sql} {version}");
                    assert_eq!(kept.2, alone[0].2, "{sql} {version}");
                }
                assert!(kept[0].0.contains("Projection"), "{sql}: {kept:?}");
                assert!(kept[1].0.contains("HashJoin"), "{sql}: {kept:?}");
                assert!(kept[0].3.is_some(), "{sql}: {kept:?}");
                assert_eq!(kept[0].1, kept[1].1, "{sql}");
                let rows: usize = kept[0].1.parse().unwrap();
                assert!(!many || rows > 1_000, "{sql}: {kept:?}");
            }
        }
    }
}

/// Runs `run` for each number of probe tasks that a join starts with, and each
/// choice of pages after which it goes from one to all or back: none, one of
/// `firsts`, or every one from there.
fn at_each_change(firsts: &[usize], mut run: impl FnMut(&str)) {
    use tiforth_sql_projection::tiforth_sql_push::probe_tasks::tests::changing_at;
    let changes = firsts
        .iter()
        .flat_map(|&first| [first..=first, first..=usize::MAX]);
    for changes in std::iter::once(0..=0).chain(changes) {
        for all in [false, true] {
            let case = format!("starts with all: {all}, changes at {changes:?}");
            changing_at(all, changes.clone(), || run(&case));
        }
    }
}

/// Runs `test`, which counts how often probe tasks rested and were woken by the last
/// one that worked: both happened.
fn with_resting_tasks(test: impl FnOnce() + Send + 'static) {
    use tiforth_sql_projection::tiforth_sql_push::{probe_tasks::tests, tests::in_time};
    let counts = || [&tests::RESTED, &tests::WOKEN_LAST].map(|count| count.load(Ordering::SeqCst));
    let before = counts();
    // Alone the longest takes 1.5 minutes, and over 4 beside other test programs.
    in_time(std::time::Duration::from_secs(1500), test);
    let after = counts();
    assert!(
        before[0] < after[0] && before[1] < after[1],
        "{before:?}, {after:?}"
    );
}

/// The first pages, one in the middle, and the last of the `rows` rows of a probe
/// side in the chunks of [`Fixture::ctx`]: by those some task has met its end.
fn some_pages(rows: usize) -> [usize; 8] {
    let last = rows.div_ceil(32);
    [1, 2, last / 2, last - 4, last - 3, last - 2, last - 1, last]
}

/// Whichever pages a join goes from one probe task to all or back after, also when
/// other tasks have met the end of its input, it answers the same. What a task wrote
/// to a chunk that is not full reaches the parent whether it goes on, rests or ends.
#[test]
fn a_join_whose_probe_tasks_change_answers_the_same() {
    use tiforth_sql_projection::tiforth_sql_push::lane_writer::REOPENED;
    let before = REOPENED.load(Ordering::SeqCst);
    with_resting_tasks(|| {
        let mut fixture = Fixture::new(&record().0);
        fixture.add_wide();
        let keeping = [0, 5, 6, 10].map(|at| KEEPING[at]);
        for sql in keeping
            .into_iter()
            .chain([KEEPING_NONE[0], KEEPING_NONE[5]])
        {
            let whole = fixture.run(sql, true, 1 << 30);
            assert!(!whole.ordered.is_empty(), "{sql}");
            at_each_change(&some_pages(BIG as usize), |case| {
                let run = fixture.run(sql, true, 1 << 30);
                check_routes(&run).unwrap_or_else(|e| panic!("{sql}, {case}: {e}"));
                let same = run.answer == whole.answer;
                assert!(same, "{sql}, {case}: {}", difference(&run, &whole));
            });
        }
    });
    assert!(REOPENED.load(Ordering::SeqCst) > before);
}

/// So it does from disk; and it ends, holding nothing ([`Fixture::run`]), where the
/// quota ends it and where its parent leaves early.
#[test]
fn a_join_whose_probe_tasks_change_ends_at_every_quota_and_early() {
    with_resting_tasks(|| {
        let mut fixture = Fixture::new(&record().0);
        fixture.add_wide();
        let mut spilled = 0;
        let [first, _, middle, .., last] = some_pages(BIG as usize);
        for sql in [KEEPING[6], KEEPING_NONE[0]] {
            fixture.enough = usize::MAX;
            let whole = fixture.run(sql, true, 1 << 30);
            let all = whole.ordered.len();
            at_each_change(&[first, middle, last], |case| {
                fixture.enough = usize::MAX;
                for part in [2, 5] {
                    let run = fixture.run(sql, true, whole.peak.0 * part / 10);
                    spilled += usize::from(run.peak.1 > 0);
                    assert!(
                        run.answer == whole.answer || matches!(run.answer, Answer::Error(8175, _)),
                        "{sql}, {case}, {part}/10: {}",
                        difference(&run, &whole)
                    );
                }
                for enough in [1, all / 2, all - 1] {
                    fixture.enough = enough;
                    let run = fixture.run(sql, true, 1 << 30);
                    let ended = (enough..=all).contains(&run.ordered.len());
                    assert!(ended, "{sql}, {case}: {} for {enough}", run.ordered.len());
                }
            });
        }
        assert!(spilled > 0);
    });
}

/// The rows that a join has after its probe side, build rows without a match or
/// spilled ones, are written by all tasks ahead of the writer, also if one did the
/// whole probe.
#[test]
fn a_join_probed_by_one_task_goes_on_with_all() {
    use tiforth_sql_projection::tiforth_sql_push::{probe_tasks::tests, tests::in_time};
    in_time(std::time::Duration::from_secs(120), || {
        let mut fixture = Fixture::new(&record().0);
        fixture.add_wide();
        let outer = "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, r.id FROM wide l LEFT JOIN wide r ON l.k = r.k AND r.id < 9";
        let inner =
            "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, r.id FROM wide l JOIN wide r ON l.k = r.k";
        for (sql, spills) in [(outer, false), (inner, true)] {
            let whole = fixture.run(sql, true, 1 << 30);
            let quota = if spills { whole.peak.0 / 2 } else { 1 << 30 };
            let before = tests::WENT_AHEAD.load(Ordering::SeqCst);
            let run = tests::changing_at(false, 0..=0, || fixture.run(sql, true, quota));
            assert_eq!(run.peak.1 > 0, spills, "{sql}: {:?}", run.peak);
            assert!(
                run.answer == whole.answer,
                "{sql}: {}",
                difference(&run, &whole)
            );
            assert!(tests::WENT_AHEAD.load(Ordering::SeqCst) > before, "{sql}");
        }
    });
}

/// A task that fails ends the run, whichever others rest.
#[test]
fn a_join_whose_probe_tasks_change_fails_as_with_all() {
    with_resting_tasks(|| {
        let mut fixture = Fixture::new(&record().0);
        let sql = repeated(&mut fixture, true);
        at_each_change(&some_pages(4_000), |case| {
            let run = fixture.run(&sql, true, 1 << 30);
            check_routes(&run).unwrap_or_else(|e| panic!("{case}: {e}"));
            assert!(
                matches!(run.answer, Answer::Error(1690, _)),
                "{case}: {:?}",
                run.answer
            );
        });
    });
}

/// EXPLAIN ANALYZE reads each join's own peaks: also a join's below another,
/// and those of one an Apply opens again.
#[test]
fn each_join_reports_its_memory_and_disk() {
    let mut fixture = Fixture::new(&record().0);
    fixture.add_big();
    let two = "SELECT /*+ HASH_JOIN(l, r, x) */ l.id FROM big l JOIN big r ON l.k = r.k JOIN a x ON l.id = x.id";
    let applied = "SELECT x.id, (SELECT /*+ NO_DECORRELATE() HASH_JOIN(l, r) */ COUNT(l.v) FROM a l JOIN b r ON l.k = r.k AND r.v > x.v) FROM a x";
    for (version, v2) in VERSIONS {
        for sql in [two, applied] {
            let run = fixture.run(sql, v2, 1 << 30);
            check_routes(&run).unwrap();
            for (memory, disk) in &run.joins {
                assert!(
                    memory.is_some_and(|bytes| bytes > 0) && *disk == Some(0),
                    "{sql} {version}: {:?}",
                    run.joins
                );
            }
        }
        let resident = fixture.run(SPILLED[0], v2, 1 << 30);
        let spilled = fixture.run(SPILLED[0], v2, resident.peak.0 / 2);
        let [(Some(memory), Some(disk))] = spilled.joins[..] else {
            panic!("{version}: {:?}", spilled.joins)
        };
        assert!(
            0 < memory && memory <= spilled.peak.0,
            "{version}: {memory}"
        );
        assert_eq!(disk, spilled.peak.1, "{version}");
    }
}

/// The rows before the one on which a preserved side's own condition fails
/// reach the LIMIT above the join, and one that has its rows tells of no
/// error (#refine:#270). Go evaluates the condition over the whole chunk
/// before it joins a row of it, and mostly fails.
#[test]
fn a_limit_with_its_rows_ends_before_a_failing_outer_condition() {
    let mut fixture = Fixture::new(&record().0);
    let table = "CREATE TABLE late (id BIGINT PRIMARY KEY, k BIGINT, v BIGINT)";
    crate::run_create_table_on(table, &mut fixture.catalog).unwrap();
    let ctx = fixture.ctx(false, 1 << 30, false);
    let insert = format!("INSERT INTO late VALUES (1,1,1),(2,2,2),(3,3,{})", i64::MAX);
    crate::run_insert_on(&insert, &mut fixture.catalog, &ctx).unwrap();
    // The filter above the join keeps the LIMIT from going below it.
    let joined = "SELECT /*+ HASH_JOIN_BUILD(r) */ l.id FROM late l LEFT JOIN a r ON l.k = r.k AND l.v + 1 > 0 WHERE IFNULL(r.id, 1) > 0";
    for (version, v2) in VERSIONS {
        let limited = fixture.run(&format!("{joined} LIMIT 1"), v2, 1 << 30);
        check_routes(&limited).unwrap();
        assert!(
            matches!(&limited.answer, Answer::Rows { rows, .. } if rows.len() == 1),
            "{version}: {:?}",
            limited.answer
        );
        let whole = fixture.run(joined, v2, 1 << 30);
        assert!(
            matches!(&whole.answer, Answer::Error(1690, ..)),
            "{version}: {:?}",
            whole.answer
        );
    }
}

/// A semi join stops at a row's first match, so a pair that comes later fails
/// nothing, whichever of the build tasks took a page: a page's last rows are
/// the first candidates of their keys, and in every page of `paired` those
/// match while all the others overflow. SQL orders no candidates; a failing
/// one ahead of the first match fails the statement.
#[test]
fn a_match_ahead_of_the_failing_pairs_answers_whichever_task_built() {
    let mut fixture = Fixture::new(&record().0);
    let table = "CREATE TABLE paired (id BIGINT PRIMARY KEY, k BIGINT, v BIGINT)";
    crate::run_create_table_on(table, &mut fixture.catalog).unwrap();
    let rows: Vec<_> = (0..8 * 32)
        .map(|id| {
            format!(
                "({id},{},{})",
                id % 4,
                if id % 32 < 28 { i64::MAX } else { 0 }
            )
        })
        .collect();
    let ctx = fixture.ctx(false, 1 << 30, false);
    let insert = format!("INSERT INTO paired VALUES {}", rows.join(","));
    crate::run_insert_on(&insert, &mut fixture.catalog, &ctx).unwrap();
    for (semi, keys) in [("EXISTS", "k IS NOT NULL"), ("NOT EXISTS", "k IS NULL")] {
        let sql = format!(
            "SELECT l.id FROM a l WHERE {semi} (SELECT 1 FROM paired r WHERE l.k = r.k AND l.id + r.v > 0)"
        );
        let want = fixture.run(&format!("SELECT id FROM a WHERE {keys}"), true, 1 << 30);
        assert!(matches!(&want.answer, Answer::Rows { rows, .. } if !rows.is_empty()));
        for (version, v2) in VERSIONS {
            for _ in 0..20 {
                let got = fixture.run(&sql, v2, 1 << 30);
                assert!(
                    got.answer == want.answer,
                    "{sql} {version}: {:?}",
                    got.answer
                );
                check_routes(&got).unwrap();
            }
        }
    }
}

/// The members above a join and on its sides run in its segment, and answer,
/// warn, fail and charge as native ones do.
#[test]
fn members_around_a_join_run_in_its_segment() {
    let mut fixture = Fixture::new(&record().0);
    let mut failed = vec![];
    let hashed = AROUND.iter().map(|(sql, cut)| (false, 5, sql, cut));
    let merged = AROUND_MERGED.iter();
    let merged = merged.map(|(workers, sql, cut)| (true, *workers, sql, cut));
    for (merge, workers, sql, cut) in hashed.chain(merged) {
        fixture.merge = merge;
        fixture.agg_workers = workers;
        for &(version, v2) in fixture.versions() {
            let [native, tiforth] = [false, true].map(|on| fixture.run_with(sql, v2, 1 << 30, on));
            let mut fail = |what: &str, ours: String, want: String| {
                failed.push(format!(
                    "{version} {sql}\n  {what}: TiForth {ours}\n  native {want}"
                ));
            };
            if tiforth.answer != native.answer {
                let [ours, want] = [&tiforth, &native].map(|run| format!("{:?}", run.answer));
                fail("answer", ours, want);
            }
            // How far each read before an error is not compared, nor what an
            // empty build leaves unread: Go's fetcher and TiForth read the
            // probe side's first chunk while either version builds
            // (`fetchProbeSideChunks`), the native V1 join none.
            let unread = !v2 && EMPTY_BUILDS.contains(sql);
            if tiforth.ru != native.ru && matches!(native.answer, Answer::Rows { .. }) && !unread {
                fail("RU", tiforth.ru.to_string(), native.ru.to_string());
            }
            if segments(&tiforth) != *cut {
                fail(
                    "segments",
                    format!("{:?}", segments(&tiforth)),
                    format!("{cut:?}\n  routes {:?}", tiforth.routes),
                );
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// A join spills below the members of its segment, a HashAgg of several
/// tasks that spills beside it too.
#[test]
fn joins_that_spill_below_their_members_answer_as_resident() {
    let mut fixture = Fixture::new(&record().0);
    fixture.add_big();
    for (sql, segment) in SPILLED_BELOW {
        for (version, v2) in VERSIONS {
            let resident = fixture.run(sql, v2, 1 << 30);
            assert_eq!(segments(&resident), [*segment], "{sql} {version}");
            assert_eq!(resident.peak.1, 0, "{sql} {version}: resident");
            for part in [2, 4] {
                let spilled = fixture.run(sql, v2, resident.peak.0 / part);
                assert!(spilled.peak.1 > 0, "{sql} {version}: no spill at 1/{part}");
                assert!(
                    spilled.answer == resident.answer,
                    "{sql} {version}: other rows at 1/{part}"
                );
            }
        }
    }
}

/// A LIMIT ends a HashJoin that spills wherever it has its rows: while the join
/// probes, among the partitions it restores and the build rows without a match,
/// or nowhere.
#[test]
fn a_limit_ends_a_join_that_spills_in_each_of_its_stages() {
    let mut fixture = Fixture::new(&record().0);
    fixture.add_big();
    // Its condition keeps the LIMIT above the join.
    let join = "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id + 1, r.s FROM big l LEFT JOIN big r ON l.k = r.v AND l.id > 9 WHERE r.s IS NULL OR l.id + r.id > 0";
    for (version, v2) in VERSIONS {
        let all = fixture.run(join, v2, 1 << 30);
        let Answer::Rows { rows: whole, .. } = &all.answer else {
            panic!("{version}: {:?}", all.answer)
        };
        let rows = whole.len();
        for limit in [1, 5, 1500, rows / 2, rows - 1, rows, rows + 1] {
            let sql = format!("{join} LIMIT {limit}");
            for part in [2, 4] {
                let ran = fixture.run(&sql, v2, all.peak.0 / part);
                let case = format!("{version} {sql} at 1/{part}");
                let one = segments(&ran);
                assert!(
                    one.len() == 1 && one[0].contains("Limit") && one[0].contains("HashJoin"),
                    "{case}: {one:?}"
                );
                assert!(ran.peak.1 > 0, "{case}: no spill");
                let Answer::Rows { rows: taken, .. } = &ran.answer else {
                    panic!("{case}: {:?}", ran.answer)
                };
                assert_eq!(taken.len(), limit.min(rows), "{case}");
                // Each is one of the join's rows, no more often than there.
                let mut left = std::collections::HashMap::<_, usize>::new();
                for row in whole {
                    *left.entry(row).or_default() += 1;
                }
                for row in taken {
                    let count = left.get_mut(row).filter(|count| **count > 0);
                    *count.unwrap_or_else(|| panic!("{case}: {row}")) -= 1;
                }
            }
        }
    }
}

/// One chunk of the outer side gives this join two pages, and the first row of
/// the second one fails in the Selection above it. A LIMIT of just the first
/// page needs nothing of the second, so the statement answers
/// (#refine:#270). Go 455ad14a fails: its Selection asks for the next chunk
/// when it is through with one, also once the chunk above is full.
#[test]
fn a_limit_of_a_joins_first_page_answers_before_the_next_one_fails() {
    let mut fixture = Fixture::new(&record().0);
    let ctx = fixture.ctx(false, 1 << 30, false);
    for table in ["probe", "twice"] {
        let sql = format!("CREATE TABLE {table} (id BIGINT PRIMARY KEY, k BIGINT, v BIGINT)");
        crate::run_create_table_on(&sql, &mut fixture.catalog).unwrap();
    }
    let probe = (1..=32_i64).map(|id| {
        let v = if id == 17 { 9223372036854775000 } else { id };
        format!("({id},{id},{v})")
    });
    // Rows 2k - 1 and 2k have key k.
    let twice = (1..=64).map(|id| format!("({id},{},{id})", (id + 1) / 2));
    for (table, rows) in [
        ("probe", probe.collect::<Vec<_>>()),
        ("twice", twice.collect()),
    ] {
        let sql = format!("INSERT INTO {table} VALUES {}", rows.join(","));
        crate::run_insert_on(&sql, &mut fixture.catalog, &ctx).unwrap();
    }
    let mut first: Vec<_> = (1..=32)
        .map(|id| format!("{} {id}", (id + 1) / 2))
        .collect();
    first.sort();
    for (merge, hint, segment) in [
        (false, "HASH_JOIN_BUILD(r)", "Selection HashJoin"),
        (true, "MERGE_JOIN(l, r)", "Selection MergeJoin"),
    ] {
        fixture.merge = merge;
        let sql = format!("SELECT /*+ {hint} */ l.id, r.id FROM probe l LEFT JOIN twice r ON l.k = r.k WHERE r.v IS NULL OR l.v + 1000 > r.v");
        for &(version, v2) in fixture.versions() {
            let run = |sql: &str| {
                let run = fixture.run(sql, v2, 1 << 30);
                check_routes(&run).unwrap_or_else(|e| panic!("{version} {sql}: {e}"));
                let segments = segments(&run);
                assert!(
                    segments.iter().any(|s| s.contains(segment)),
                    "{version} {sql}: {segments:?}"
                );
                run.answer
            };
            let answer = run(&format!("{sql} LIMIT 32"));
            let rows = first.clone();
            let warnings = vec![];
            assert_eq!(answer, Answer::Rows { rows, warnings }, "{version} {hint}");
            let answer = run(&format!("{sql} LIMIT 33"));
            assert!(
                matches!(answer, Answer::Error(1690, _)),
                "{version} {hint}: {answer:?}"
            );
        }
    }
}

/// A probe side of many chunks, of which each row has four matches, joined by
/// several tasks. With `bad`, a Selection above the join fails at the last
/// probe row.
fn repeated(fixture: &mut Fixture, bad: bool) -> String {
    const PROBE: i64 = 4000;
    const KEYS: i64 = 500;
    let ctx = fixture.ctx(false, 1 << 30, false);
    let probe = (1..=PROBE).map(|id| {
        let v = if bad && id == PROBE {
            9223372036854775000
        } else {
            id
        };
        format!("({id},{},{v})", id % KEYS)
    });
    let build = (1..=4 * KEYS).map(|id| format!("({id},{},{id})", id % KEYS));
    for (table, rows) in [
        ("many", probe.collect::<Vec<_>>()),
        ("four", build.collect()),
    ] {
        let sql = format!("CREATE TABLE {table} (id BIGINT PRIMARY KEY, k BIGINT, v BIGINT)");
        crate::run_create_table_on(&sql, &mut fixture.catalog).unwrap();
        let sql = format!("INSERT INTO {table} VALUES {}", rows.join(","));
        crate::run_insert_on(&sql, &mut fixture.catalog, &ctx).unwrap();
    }
    "SELECT /*+ HASH_JOIN_BUILD(r) */ l.id, r.id FROM many l JOIN four r ON l.k = r.k \
     WHERE l.v + 10000 > r.v"
        .to_owned()
}

/// The tasks of a join go on past the writer (#refine:#370), so one of them
/// can fail while rows of the others wait: they go first. A LIMIT they are
/// enough for answers, and without it the statement fails after them.
#[test]
fn a_limit_answers_before_a_later_failure_of_several_probe_tasks() {
    let mut fixture = Fixture::new(&record().0);
    let sql = repeated(&mut fixture, true);
    for &(version, v2) in fixture.versions() {
        let limited = fixture.run(&format!("{sql} LIMIT 100"), v2, 1 << 30);
        check_routes(&limited).unwrap_or_else(|e| panic!("{version}: {e}"));
        let Answer::Rows { rows, warnings } = limited.answer else {
            panic!("{version}: {:?}", limited.answer);
        };
        assert_eq!((rows.len(), warnings), (100, vec![]), "{version}");
        for limit in ["", " LIMIT 1000000"] {
            let whole = fixture.run(&format!("{sql}{limit}"), v2, 1 << 30);
            assert!(
                matches!(whole.answer, Answer::Error(1690, _)),
                "{version}: {:?}",
                whole.answer
            );
            assert!(!whole.ordered.is_empty(), "{version}: no row before it");
        }
    }
}

/// Pages waiting for the writer are the statement's memory. Whatever the
/// quota leaves the tasks, one whose request is refused keeps neither the
/// writer nor the others: the statement answers, or fails for its quota, and
/// holds nothing after it.
#[test]
fn several_probe_tasks_end_at_every_quota() {
    let mut fixture = Fixture::new(&record().0);
    let sql = repeated(&mut fixture, false);
    for &(version, v2) in fixture.versions() {
        let whole = fixture.run(&sql, v2, 1 << 30);
        check_routes(&whole).unwrap_or_else(|e| panic!("{version}: {e}"));
        assert!(matches!(&whole.answer, Answer::Rows { rows, .. } if rows.len() == 16_000));
        for part in 1..=20 {
            let quota = whole.peak.0 * part / 20;
            let run = fixture.run(&sql, v2, quota);
            assert!(
                run.answer == whole.answer || matches!(run.answer, Answer::Error(8175, _)),
                "{version}, quota {quota} of {:?}: {}",
                whole.peak,
                difference(&run, &whole)
            );
        }
    }
}

/// What an empty build drops is its own probe side's: the warnings of a join
/// inside that side, but not those of a CTE its build side reads as well. A
/// build row that is returned without a match is a row, so its probe side
/// counts whole.
#[test]
fn an_empty_build_drops_what_its_probe_side_alone_tells() {
    let (setup, _) = record();
    let mut fixture = Fixture::new(&setup);
    let nested = |build: &str| {
        format!(
            "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id FROM {build} l JOIN (SELECT y.k, COUNT(*) AS n \
             FROM a x JOIN first y ON x.k = y.k AND CAST(y.s AS SIGNED) >= 0 GROUP BY y.k) r ON l.k = r.k"
        )
    };
    let shared = |build: &str| {
        let [l, r] = ["l", "r"].map(|side| {
            let filter = if side == build {
                "WHERE n > 1000000"
            } else {
                ""
            };
            format!("(SELECT k, n FROM c {filter}) {side}")
        });
        format!(
            "WITH c AS (SELECT k, CAST(s AS SIGNED) AS n FROM first) \
             SELECT /*+ HASH_JOIN_BUILD({build}) */ l.n, r.n FROM {l} JOIN {r} ON l.k = r.k"
        )
    };
    for (sql, warned) in [
        (nested("e"), 0),
        (nested("a"), 4),
        (shared("l"), 4),
        (shared("r"), 4),
    ] {
        for (version, v2) in VERSIONS {
            let run = fixture.run(&sql, v2, 1 << 30);
            check_routes(&run).unwrap_or_else(|error| panic!("{sql} {version}: {error}"));
            let Answer::Rows { warnings, .. } = &run.answer else {
                panic!("{sql} {version}: {:?}", run.answer);
            };
            assert_eq!(warnings.len(), warned, "{sql} {version}: {warnings:?}");
        }
    }
    // The store evaluates the condition: its warnings are the response's.
    let root_only = std::mem::take(&mut fixture.root_only);
    for (build, warned) in [("e", 0), ("a", 4)] {
        for reads in ["first", "second", "third"] {
            let sql = format!(
                "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id FROM {build} l JOIN {reads} r \
                 ON l.k = r.k AND CAST(r.s AS SIGNED) >= 0"
            );
            for (version, v2) in VERSIONS {
                let run = fixture.run(&sql, v2, 1 << 30);
                let selections = run.routes.iter().filter(|row| row.operator == "Selection");
                assert_eq!(selections.count(), 0, "{sql} {version}: not pushed down");
                let Answer::Rows { warnings, .. } = &run.answer else {
                    panic!("{sql} {version}: {:?}", run.answer);
                };
                assert_eq!(warnings.len(), warned, "{sql} {version}: {warnings:?}");
            }
        }
    }
    fixture.root_only = root_only;
    for fails in ["first", "second", "third"] {
        let sql = format!(
            "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, r.id FROM n l LEFT JOIN {fails} r \
             ON l.k = r.k AND r.v + 1000 > 0"
        );
        for (version, v2) in VERSIONS {
            let run = fixture.run(&sql, v2, 1 << 30);
            assert!(
                matches!(run.answer, Answer::Error(1690, _)),
                "{sql} {version}: {:?}",
                run.answer
            );
        }
    }
}

/// The probe side's first chunk is read beside the build, and its rows count
/// in RU as Go counts them. Where the build is empty nothing else of it
/// counts, not even an error of its first row.
#[test]
fn an_empty_build_counts_only_the_ru_of_the_probe_chunk_it_read() {
    let (setup, _) = record();
    let fixture = Fixture::new(&setup);
    for (condition, on_the_reader) in [
        ("", true),
        ("AND r.v + 1000 > 0", false),
        ("AND CAST(r.s AS SIGNED) >= 0", false),
    ] {
        let sql = format!(
            "SELECT /*+ HASH_JOIN_BUILD(l) */ l.id, r.id FROM e l JOIN first r ON l.k = r.k {condition}"
        );
        for (version, v2) in VERSIONS {
            let run = fixture.run(&sql, v2, 1 << 30);
            check_routes(&run).unwrap_or_else(|error| panic!("{sql} {version}: {error}"));
            let nothing = Answer::Rows {
                rows: vec![],
                warnings: vec![],
            };
            assert_eq!(run.answer, nothing, "{sql} {version}");
            let units = |region: &str| run.ru["l2"][region].as_i64();
            assert_eq!(
                units("TableReaderExecutor"),
                Some(32),
                "{sql} {version}: {}",
                run.ru
            );
            if on_the_reader {
                let join = if v2 {
                    "HashJoinV2Exec"
                } else {
                    "HashJoinV1Exec"
                };
                assert_eq!(units(join), Some(32), "{sql} {version}: {}", run.ru);
            }
        }
    }
}
