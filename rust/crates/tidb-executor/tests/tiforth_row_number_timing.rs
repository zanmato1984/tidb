// Copyright 2026 PingCAP, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#![allow(missing_docs)]

//! Paired Release timing of ROW_NUMBER over the ordered TiKV reader
//! (#refine:#36): the SQL window route (TiForth, host switch
//! on) against the native window (the switch off), same process, same
//! in-memory data, same chunk size.
//!
//! An integration test target, so the library builds without `cfg(test)` and
//! links a plain (uninstrumented) TiForth checkout. Run it in Release, one
//! test thread:
//!
//! ```text
//! cargo test --release --locked -p tidb-executor --features tiforth-jemalloc \
//!     --test tiforth_row_number_timing -- --ignored --nocapture --test-threads=1
//! ```
//!
//! # Shapes
//!
//! Each over [`ROWS`] rows (default 65,536; `TIFORTH_RN_TIMING_ROWS`, any
//! count, not only a multiple of 257), with a unique `id` in every table's
//! clustered primary key. Every shape routes: the harness fails when the
//! routed arm takes the native window (a `_ci` PARTITION BY key stays
//! native, #refine:#36 msg=1180ae03, so the string partition keys here are
//! `utf8mb4_bin`).
//! - `reference`: `PARTITION BY g ORDER BY id` over BIGINT, 257-row
//!   partitions;
//! - `no_order`: `PARTITION BY g`, the same table;
//! - `desc`: `ORDER BY g DESC, id DESC`, one global partition;
//! - `two_keys_bin`: `PARTITION BY s, d ORDER BY id`, `s` a lower-case
//!   `utf8mb4_bin` VARCHAR and `d` a DECIMAL(10,2); 257-row partitions;
//! - `mixed_bin`: `PARTITION BY s ORDER BY d, id` over lower-case
//!   `utf8mb4_bin` strings, selecting DOUBLE, DATETIME and ENUM columns that
//!   pass through the window; 257-row partitions;
//! - `bin_key`: `PARTITION BY s ORDER BY id`, `s` a lower-case
//!   `utf8mb4_bin` VARCHAR(8), one per 257-row partition;
//! - `dec_key`: `PARTITION BY d ORDER BY id`, `d` a DECIMAL(10,2) that
//!   increases with the partition, negative ones included;
//! - `ref_pass`: `reference` selecting nullable DOUBLE, DATETIME and ENUM
//!   columns that pass through the window;
//! - `ci_order`: `PARTITION BY g ORDER BY s, id`, `s` a
//!   `utf8mb4_general_ci` VARCHAR(8) word distinct within its 257-row
//!   partition and out of `id` order there (ROW_NUMBER compares no ORDER BY
//!   key, so a `_ci` one routes).
//! - `range_json` (#229): `JSON_ARRAYAGG(id) OVER (PARTITION BY g ORDER BY
//!   o RANGE BETWEEN 1 PRECEDING AND 2 FOLLOWING)` over BIGINT, 257-row
//!   partitions, [`RANGE_PEERS`] rows sharing each `o`
//!   (`o = id % 257 / RANGE_PEERS`), so a frame spans up to 16 rows over
//!   four peer groups; with `tidb_enable_pipelined_window_function` forced
//!   on (`with_pipelined_window_exec(true)`), so the route mirrors the
//!   PipelinedWindowExec's RANGE fetches (`FetchRule::Range`). Its value is
//!   the JSON array, not a number: the checksum term of a row is
//!   [`cell_hash`] of the JSON cell's bytes (type code and binary value), and
//!   the generator's is the same hash of the array native's JSON_ARRAYAGG
//!   encodes (`BinaryJSON::from_typed_value` of the frame's ids, in id order).
//!
//! No statement has an outer ORDER BY, so the Window is the plan's root
//! over the ordered TableReader in both arms. The session's chunk size is
//! 512 rows (`with_executor_chunk_sizes(512, 512)`): the reader's chunks,
//! the route's input and output pages and the native window's chunks.
//! Executor, projection and window concurrency are 1 (no Shuffle).
//!
//! # What is timed
//!
//! Planning (parse, optimize) is outside both timers. Per sample:
//! - `open_ns`: [`tidb_executor::driver::open_query_meta_stmt_with_physical`]
//!   with the planned tree: the executor build, where the route binds, and
//!   `Executor::open`.
//! - `next_ns`: from the first `next` after open through the `next` that
//!   returns EOF, consuming every row inside: the checksum folds each row's
//!   `id` and ROW_NUMBER through a fixed mixing function ([`mix`]), so it
//!   binds each row to its number.
//! - `close_ns`: `finish` and drop of the result, where the routed arm
//!   drains and joins its run and flushes (`tiforth_sql_run.rs`).
//! - `total_ns = open_ns + next_ns + close_ns`, the time judged against the
//!   1.25 line (Joe 83a94816).
//! - `boundary_in_pages`, `boundary_in_ns`, `boundary_in_bytes`,
//!   `boundary_out_pages`, `boundary_out_ns`,
//!   `boundary_out_bytes`, `boundary_peak_bytes`: the routed arm's
//!   conversions between native Chunks and Arrow pages, inside the three
//!   timers ([`tidb_executor::TiForthBoundary`], summed over the plan's
//!   nodes); zero in the native arm. The time judged without them is
//!   `total_ns - boundary_in_ns - boundary_out_ns`.
//!
//! Both arms collect execution info (a `RuntimeStatsColl`, as EXPLAIN
//! ANALYZE and the default session do), where the routed root reports its
//! boundary. The statement's memory release after close is outside all
//! three. The routed arm runs with `tiforth_window_probe` active, which
//! costs one mutex lock per input and per output page (256 per sample at
//! the defaults); the probe proves the route each sample took: TiForth's
//! ROW_NUMBER pipe (`range_json`: its JSON_ARRAYAGG pipe) in the routed arm,
//! no TiForth window in the native arm.
//!
//! # Rounds
//!
//! `TIFORTH_RN_TIMING_ROUNDS` rounds (default 6) per shape. A round runs
//! `TIFORTH_RN_TIMING_WARMUPS` (default 3) then `TIFORTH_RN_TIMING_SAMPLES`
//! (default 15) pairs, native (base) and routed (cand) alternately; even
//! rounds start with native, odd rounds with routed.
//! `TIFORTH_RN_TIMING_SHAPES` (comma-separated) selects shapes.
//!
//! Every sample's checksum must equal the closed form computed from the data
//! generator, so the routed and native checksums agree in every round. On any
//! difference the test prints a `ROW_NUMBER_TIMING_FAILURE` line with the
//! shape, round and the first differing row (its `id` and both numbers, from
//! an untimed rerun of both arms) and panics; it does not continue timing.
//!
//! Output: one `ROW_NUMBER_TIMING {json}` line per run sample, warmups
//! included (`"phase":"warmup"`), after one `ROW_NUMBER_TIMING_CONFIG {json}`
//! line.

#[global_allocator]
static GLOBAL_ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

use serde_json::json;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;
use tidb_execdetails::runtime_stats::RuntimeStatsColl;
use tidb_executor::tiforth_window_probe;
use tidb_executor::SessionMemory;
use tidb_executor::TiForthBoundary;
use tidb_infoschema::SessionExtendedInfoSchema;
use tidb_sessionctx::StmtContext;
use tidb_store_driver_txn::cluster_storage_test_util::SharedMemStorage;

/// Rows per table.
const ROWS: usize = 65_536;
/// Rows per partition of the partitioned shapes.
const PARTITION: usize = 257;
/// The session's chunk size.
const CHUNK: usize = 512;
/// Rows per INSERT statement of the setup.
const INSERT_BATCH: usize = 2048;
/// Rows sharing each ORDER BY value `o` of `range_json`'s partitions.
const RANGE_PEERS: usize = 4;
const TRACE_CONTROLS: [&str; 2] = [
    "TIFORTH_EXPERIMENT_SQL_UDF",
    "TIFORTH_EXPERIMENT_SQL_SESSION_TRACE",
];

/// A fixed 64-bit mixer (SplitMix64's finalizer) over a row's `id` and its
/// ROW_NUMBER: a checksum term that changes when a row gets another number.
#[inline(always)]
fn mix(id: i64, rn: i64) -> u64 {
    let mut z = (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (rn as u64).rotate_left(32);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A row's checksum value of a JSON cell: its bytes (type code, then the
/// binary value) folded eight at a time, with their length.
#[inline(always)]
fn cell_hash(bytes: &[u8]) -> i64 {
    const PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut hash = 0xCBF2_9CE4_8422_2325u64 ^ bytes.len() as u64;
    let mut words = bytes.chunks_exact(8);
    for word in &mut words {
        let word = u64::from_le_bytes(word.try_into().unwrap());
        hash = (hash ^ word).wrapping_mul(PRIME).rotate_left(29);
    }
    for &byte in words.remainder() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(PRIME);
    }
    hash as i64
}

/// The window function a shape times, and the value its checksum folds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Function {
    /// ROW_NUMBER: the number.
    RowNumber,
    /// JSON_ARRAYAGG: [`cell_hash`] of the JSON cell.
    JsonArrayAgg,
}

impl Function {
    /// The name of the TiForth window pipe the routed arm runs.
    fn operator(self) -> &'static str {
        match self {
            Function::RowNumber => "ROW_NUMBER",
            Function::JsonArrayAgg => "JSON_ARRAYAGG",
        }
    }
}

#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    table: Table,
    sql: &'static str,
    /// The `id` column's position in the result; the window function's
    /// value is the last.
    id_column: usize,
    function: Function,
    /// `tidb_enable_pipelined_window_function` for this shape; None keeps
    /// the statement context's default (on, as Go's).
    pipelined: Option<bool>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Table {
    /// `rg (g, id)`: BIGINT keys, `g = id / 257`.
    Bigint,
    /// `rk (s, d, id)`: one (s, d) pair per 257 ids, `s` `utf8mb4_bin`.
    TwoKeysBin,
    /// `rm (s, d, id, x, t, e)`: one `utf8mb4_bin` `s` per 257 ids, `d`
    /// varying.
    MixedBin,
    /// `rb (s, id)`: one `utf8mb4_bin` `s` per 257 ids.
    BinKey,
    /// `rd (d, id)`: one DECIMAL(10,2) `d` per 257 ids.
    DecKey,
    /// `rx (g, id, x, t, e)`: `rg` with nullable DOUBLE, DATETIME and ENUM
    /// columns.
    RefPass,
    /// `rc (g, s, id)`: `g = id / 257`, `s` a `utf8mb4_general_ci` word
    /// distinct within `g` ([`ci_order_word`]).
    CiOrder,
    /// `rr (g, o, id)`: `g = id / 257`, `o` [`range_order`], shared by
    /// [`RANGE_PEERS`] rows.
    RangePeers,
}

const SHAPES: [Shape; 10] = [
    Shape {
        name: "reference",
        table: Table::Bigint,
        sql: "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM rg",
        id_column: 1,
        function: Function::RowNumber,
        pipelined: None,
    },
    Shape {
        name: "no_order",
        table: Table::Bigint,
        sql: "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g) AS rn FROM rg",
        id_column: 1,
        function: Function::RowNumber,
        pipelined: None,
    },
    Shape {
        name: "desc",
        table: Table::Bigint,
        sql: "SELECT g, id, ROW_NUMBER() OVER (ORDER BY g DESC, id DESC) AS rn FROM rg",
        id_column: 1,
        function: Function::RowNumber,
        pipelined: None,
    },
    Shape {
        name: "two_keys_bin",
        table: Table::TwoKeysBin,
        sql: "SELECT s, d, id, ROW_NUMBER() OVER (PARTITION BY s, d ORDER BY id) AS rn FROM rk",
        id_column: 2,
        function: Function::RowNumber,
        pipelined: None,
    },
    Shape {
        name: "mixed_bin",
        table: Table::MixedBin,
        sql: "SELECT s, d, id, x, t, e, ROW_NUMBER() OVER (PARTITION BY s ORDER BY d, id) AS rn FROM rm",
        id_column: 2,
        function: Function::RowNumber,
        pipelined: None,
    },
    Shape {
        name: "bin_key",
        table: Table::BinKey,
        sql: "SELECT s, id, ROW_NUMBER() OVER (PARTITION BY s ORDER BY id) AS rn FROM rb",
        id_column: 1,
        function: Function::RowNumber,
        pipelined: None,
    },
    Shape {
        name: "dec_key",
        table: Table::DecKey,
        sql: "SELECT d, id, ROW_NUMBER() OVER (PARTITION BY d ORDER BY id) AS rn FROM rd",
        id_column: 1,
        function: Function::RowNumber,
        pipelined: None,
    },
    Shape {
        name: "ref_pass",
        table: Table::RefPass,
        sql: "SELECT g, id, x, t, e, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM rx",
        id_column: 1,
        function: Function::RowNumber,
        pipelined: None,
    },
    Shape {
        name: "ci_order",
        table: Table::CiOrder,
        sql: "SELECT g, s, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY s, id) AS rn FROM rc",
        id_column: 2,
        function: Function::RowNumber,
        pipelined: None,
    },
    Shape {
        name: "range_json",
        table: Table::RangePeers,
        sql: "SELECT g, o, id, JSON_ARRAYAGG(id) OVER (PARTITION BY g ORDER BY o \
              RANGE BETWEEN 1 PRECEDING AND 2 FOLLOWING) AS j FROM rr",
        id_column: 2,
        function: Function::JsonArrayAgg,
        pipelined: Some(true),
    },
];

/// A lower-case word for partition `p`; zero-padded, so the words sort as
/// their partitions do.
fn word(prefix: char, p: usize) -> String {
    format!("{prefix}{p:05}")
}

/// `rc`'s `s` for row `id`: within each 257-row partition a distinct
/// lower-case word (131 is invertible modulo the prime 257), out of `id`
/// order, so ORDER BY s, id is not the `id` order.
fn ci_order_word(id: usize) -> usize {
    (id % PARTITION) * 131 % PARTITION
}

/// `rr`'s `o` for row `id`: [`RANGE_PEERS`] consecutive ids of a 257-row
/// partition share it, in `id` order.
fn range_order(id: usize) -> usize {
    id % PARTITION / RANGE_PEERS
}

/// `rm`'s `d` in cents: varies inside a partition, so ORDER BY d, id is not
/// the id order.
fn mixed_cents(id: usize) -> i64 {
    ((id * 37) % 11) as i64 * 25 - 100
}

fn decimal(cents: i64) -> String {
    let sign = if cents < 0 { "-" } else { "" };
    format!("{sign}{}.{:02}", cents.abs() / 100, cents.abs() % 100)
}

/// The nullable DOUBLE, DATETIME and ENUM values of row `id` (`rm`, `rx`).
fn passthrough(id: usize) -> String {
    let x = if id % 7 == 3 {
        "NULL".to_owned()
    } else {
        format!("{}", id as f64 * 0.25 - 100.0)
    };
    let t = if id % 9 == 4 {
        "NULL".to_owned()
    } else {
        format!(
            "'2026-{:02}-{:02} {:02}:{:02}:00'",
            1 + id % 12,
            1 + id % 28,
            id % 24,
            id % 60
        )
    };
    let e = if id % 5 == 2 {
        "NULL".to_owned()
    } else {
        format!("'{}'", ["a", "b", "c"][id % 3])
    };
    format!("{x},{t},{e}")
}

impl Table {
    fn setup(self, rows: usize) -> Vec<String> {
        let (create, name) = match self {
            Table::Bigint => (
                "CREATE TABLE rg (g BIGINT NOT NULL, id BIGINT NOT NULL, PRIMARY KEY (g, id) CLUSTERED)",
                "rg",
            ),
            Table::TwoKeysBin => (
                "CREATE TABLE rk (s VARCHAR(8) COLLATE utf8mb4_bin NOT NULL, d DECIMAL(10,2) NOT NULL, \
                 id BIGINT NOT NULL, PRIMARY KEY (s, d, id) CLUSTERED)",
                "rk",
            ),
            Table::MixedBin => (
                "CREATE TABLE rm (s VARCHAR(8) COLLATE utf8mb4_bin NOT NULL, d DECIMAL(10,2) NOT NULL, \
                 id BIGINT NOT NULL, x DOUBLE NULL, t DATETIME NULL, e ENUM('a','b','c') NULL, \
                 PRIMARY KEY (s, d, id) CLUSTERED)",
                "rm",
            ),
            Table::BinKey => (
                "CREATE TABLE rb (s VARCHAR(8) COLLATE utf8mb4_bin NOT NULL, id BIGINT NOT NULL, \
                 PRIMARY KEY (s, id) CLUSTERED)",
                "rb",
            ),
            Table::DecKey => (
                "CREATE TABLE rd (d DECIMAL(10,2) NOT NULL, id BIGINT NOT NULL, PRIMARY KEY (d, id) CLUSTERED)",
                "rd",
            ),
            Table::RefPass => (
                "CREATE TABLE rx (g BIGINT NOT NULL, id BIGINT NOT NULL, x DOUBLE NULL, t DATETIME NULL, \
                 e ENUM('a','b','c') NULL, PRIMARY KEY (g, id) CLUSTERED)",
                "rx",
            ),
            Table::CiOrder => (
                "CREATE TABLE rc (g BIGINT NOT NULL, s VARCHAR(8) COLLATE utf8mb4_general_ci NOT NULL, \
                 id BIGINT NOT NULL, PRIMARY KEY (g, s, id) CLUSTERED)",
                "rc",
            ),
            Table::RangePeers => (
                "CREATE TABLE rr (g BIGINT NOT NULL, o BIGINT NOT NULL, id BIGINT NOT NULL, \
                 PRIMARY KEY (g, o, id) CLUSTERED)",
                "rr",
            ),
        };
        let row = |id: usize| {
            let p = id / PARTITION;
            match self {
                Table::Bigint => format!("({p},{id})"),
                // 16 words by 16 decimals: one (s, d) pair per partition.
                Table::TwoKeysBin => format!(
                    "('{}',{},{id})",
                    word('k', p / 16),
                    decimal((p % 16) as i64 * 125 - 1000)
                ),
                Table::MixedBin => {
                    format!(
                        "('{}',{},{id},{})",
                        word('w', p),
                        decimal(mixed_cents(id)),
                        passthrough(id)
                    )
                }
                Table::BinKey => format!("('{}',{id})", word('b', p)),
                // -100.00 up, 1.25 a partition.
                Table::DecKey => format!("({},{id})", decimal(p as i64 * 125 - 10_000)),
                Table::RefPass => format!("({p},{id},{})", passthrough(id)),
                Table::CiOrder => format!("({p},'{}',{id})", word('s', ci_order_word(id))),
                Table::RangePeers => format!("({p},{},{id})", range_order(id)),
            }
        };
        let mut statements = vec![create.to_owned()];
        let ids: Vec<usize> = (0..rows).collect();
        for batch in ids.chunks(INSERT_BATCH) {
            let values: Vec<_> = batch.iter().map(|&id| row(id)).collect();
            statements.push(format!("INSERT INTO {name} VALUES {}", values.join(",")));
        }
        statements
    }
}

impl Shape {
    /// The value each `id` must get, from the data generator: its
    /// ROW_NUMBER, or for `range_json` the [`cell_hash`] of its JSON array.
    /// Each partition holds 257 ids but the last, which holds what is left.
    fn expected(&self, rows: usize) -> Vec<i64> {
        let mut numbers = vec![0; rows];
        // Numbers each partition's ids in the order of `key(id)`, then `id`.
        let mut number_by = |key: fn(usize) -> i64| {
            let mut partitions: BTreeMap<usize, Vec<(i64, usize)>> = BTreeMap::new();
            for id in 0..rows {
                partitions
                    .entry(id / PARTITION)
                    .or_default()
                    .push((key(id), id));
            }
            for mut members in partitions.into_values() {
                members.sort_unstable();
                for (position, (_, id)) in members.into_iter().enumerate() {
                    numbers[id] = position as i64 + 1;
                }
            }
        };
        match self.name {
            // Within a partition the reader delivers ascending ids.
            "reference" | "no_order" | "two_keys_bin" | "bin_key" | "dec_key" | "ref_pass" => {
                number_by(|_| 0)
            }
            "mixed_bin" => number_by(mixed_cents),
            // Lower-case zero-padded words compare under `_general_ci` as
            // their numbers do.
            "ci_order" => number_by(|id| ci_order_word(id) as i64),
            "desc" => {
                for (id, number) in numbers.iter_mut().enumerate() {
                    *number = (rows - id) as i64;
                }
            }
            // RANGE BETWEEN 1 PRECEDING AND 2 FOLLOWING over `o`: the rows of
            // the partition whose `o` is within [o - 1, o + 2], in the order
            // the reader delivers them (ascending id, which `o` follows),
            // each a JSON integer, as native's JSON_ARRAYAGG encodes them
            // (`create_binary_json_with_check`).
            "range_json" => {
                use tidb_datatype::{BinaryJSON, BinaryJSONValue};
                for (id, value) in numbers.iter_mut().enumerate() {
                    let first = id / PARTITION * PARTITION;
                    let last = rows.min(first + PARTITION);
                    let o = range_order(id) as i64;
                    let frame = (first..last)
                        .filter(|&member| {
                            let k = range_order(member) as i64;
                            o - 1 <= k && k <= o + 2
                        })
                        .map(|member| BinaryJSONValue::Int64(member as i64))
                        .collect();
                    let json = BinaryJSON::from_typed_value(&BinaryJSONValue::Array(frame))
                        .unwrap_or_else(|e| panic!("range_json id {id}: {e:?}"));
                    *value = cell_hash(&json.encoded());
                }
            }
            other => unreachable!("shape {other}"),
        }
        numbers
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .map(|value| {
            value
                .parse()
                .unwrap_or_else(|_| panic!("{name}={value}: not a count"))
        })
        .unwrap_or(default)
}

struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: SharedMemStorage,
    session: SessionMemory,
}

/// One statement's result: its timings, checksum and route evidence, and,
/// when asked for, every (id, ROW_NUMBER) in delivery order.
struct Outcome {
    open_ns: u64,
    next_ns: u64,
    close_ns: u64,
    rows: usize,
    checksum: u64,
    operator: Option<String>,
    output_pages: usize,
    boundary: TiForthBoundary,
    numbers: Vec<(i64, i64)>,
}

impl Fixture {
    fn ctx(&self) -> StmtContext {
        use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = 1.0;
        env.session.projection_concurrency = 1.0;
        env.session.shuffle_options.window_concurrency = 1;
        StmtContext::for_query_with_memory(self.session.statement())
            .with_optimizer_cost_env(env)
            .with_projection_push_down(false)
            .with_executor_chunk_sizes(CHUNK, CHUNK)
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_txn_store(Box::new(self.store.clone()))
    }

    fn setup(&mut self, statements: &[String]) {
        for sql in statements {
            if sql.starts_with("CREATE") {
                tidb_executor::run_create_table_on(sql, &mut self.catalog)
                    .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            } else {
                let ctx = self.ctx();
                tidb_executor::run_insert_on(sql, &mut self.catalog, &ctx)
                    .unwrap_or_else(|e| panic!("{}: {e:?}", &sql[..60]));
                ctx.statement_memory().finish_statement();
            }
        }
    }

    /// Runs `shape` with the window route on or off. `record` keeps every
    /// (id, ROW_NUMBER), for a failure report only (never in a timed sample).
    fn run(&self, shape: &Shape, routed: bool, record: bool) -> Outcome {
        self.session.set_tiforth_enabled(routed);
        let coll = Arc::new(RuntimeStatsColl::new(None));
        let mut ctx = self
            .ctx()
            .with_executor_runtime_stats_source(Some(coll.clone()));
        if let Some(pipelined) = shape.pipelined {
            ctx = ctx.with_pipelined_window_exec(pipelined);
        }
        let tidb_ast::Stmt::Query(query) = ctx.parse(shape.sql).unwrap() else {
            panic!("not a query: {}", shape.sql)
        };
        let mut physical = tidb_executor::plan_query_meta_stmt(&query, &self.catalog, "test", &ctx)
            .unwrap_or_else(|e| panic!("{}: {e:?}", shape.sql));
        let probe = tiforth_window_probe::begin(&self.session, false);
        let id_column = shape.id_column;

        let started = Instant::now();
        let mut result = tidb_executor::driver::open_query_meta_stmt_with_physical(
            &query,
            Some(&mut physical),
            &self.catalog,
            "test",
            &ctx,
        )
        .unwrap_or_else(|e| panic!("{}: open: {e:?}", shape.sql));
        let open_ns = u64::try_from(started.elapsed().as_nanos()).unwrap();

        // The window function's value is the result's last column.
        let rn_column = result.columns().len() - 1;
        let json = shape.function == Function::JsonArrayAgg;
        let mut chunk = result.new_chunk();
        let mut checksum = 0u64;
        let mut rows = 0usize;
        let mut numbers = Vec::new();
        let started = Instant::now();
        loop {
            result
                .next(&mut chunk)
                .unwrap_or_else(|e| panic!("{}: next: {e:?}", shape.sql));
            let count = chunk.num_rows();
            if count == 0 {
                break;
            }
            for index in 0..count {
                let row = chunk.get_row(index);
                let id = row.get_int64(id_column);
                let rn = if json {
                    cell_hash(&row.get_bytes(rn_column))
                } else {
                    row.get_int64(rn_column)
                };
                checksum = checksum.wrapping_add(mix(id, rn));
                if record {
                    numbers.push((id, rn));
                }
            }
            rows += count;
        }
        let next_ns = u64::try_from(started.elapsed().as_nanos()).unwrap();
        black_box(checksum);

        let started = Instant::now();
        result.finish().unwrap();
        drop(result);
        let close_ns = u64::try_from(started.elapsed().as_nanos()).unwrap();
        let snapshot = probe.snapshot();
        drop(probe);
        ctx.statement_memory().finish_statement();
        let mut boundary = TiForthBoundary::default();
        let mut plans = vec![&physical];
        while let Some(plan) = plans.pop() {
            if let Some(reported) = TiForthBoundary::reported(&coll, plan.id()) {
                boundary.in_ns += reported.in_ns;
                boundary.in_bytes += reported.in_bytes;
                boundary.out_ns += reported.out_ns;
                boundary.out_bytes += reported.out_bytes;
                boundary.peak_bytes = boundary.peak_bytes.max(reported.peak_bytes);
            }
            plans.extend(plan.children());
        }
        Outcome {
            open_ns,
            next_ns,
            close_ns,
            rows,
            checksum,
            operator: snapshot["operator"].as_str().map(str::to_owned),
            output_pages: snapshot["outputs"].as_array().map_or(0, Vec::len),
            boundary,
            numbers,
        }
    }
}

/// Reruns both arms untimed and reports the first row whose number differs
/// (between the arms, or from the generator), then panics.
fn fail(fixture: &Fixture, shape: &Shape, round: usize, expected: &[i64], why: &str) -> ! {
    let native = fixture.run(shape, false, true).numbers;
    let routed = fixture.run(shape, true, true).numbers;
    let mut first = None;
    for (position, (n, r)) in native.iter().zip(&routed).enumerate() {
        let want = usize::try_from(n.0)
            .ok()
            .and_then(|id| expected.get(id))
            .copied();
        if n != r || Some(n.1) != want || Some(r.1) != want {
            first = Some(
                json!({"position": position, "native": {"id": n.0, "rn": n.1},
                                "routed": {"id": r.0, "rn": r.1}, "expected_rn": want}),
            );
            break;
        }
    }
    let record = json!({"shape": shape.name, "round": round, "reason": why,
                        "native_rows": native.len(), "routed_rows": routed.len(),
                        "first_difference": first});
    println!("ROW_NUMBER_TIMING_FAILURE {record}");
    panic!("ROW_NUMBER timing gate failed: {record}");
}

#[test]
#[ignore = "Release timing harness: run explicitly (see the module docs)"]
fn row_number_route_timing() {
    let rows = env_usize("TIFORTH_RN_TIMING_ROWS", ROWS);
    let rounds = env_usize("TIFORTH_RN_TIMING_ROUNDS", 6);
    let warmups = env_usize("TIFORTH_RN_TIMING_WARMUPS", 3);
    let samples = env_usize("TIFORTH_RN_TIMING_SAMPLES", 15);
    let selected: Vec<Shape> = match std::env::var("TIFORTH_RN_TIMING_SHAPES") {
        Ok(names) => names
            .split(',')
            .map(|name| {
                *SHAPES
                    .iter()
                    .find(|shape| shape.name == name.trim())
                    .unwrap_or_else(|| panic!("unknown shape {name:?}"))
            })
            .collect(),
        Err(_) => SHAPES.to_vec(),
    };
    assert!(rows > 0 && rounds > 0 && samples > 0);
    for switch in TRACE_CONTROLS {
        std::env::remove_var(switch);
    }
    println!(
        "ROW_NUMBER_TIMING_CONFIG {}",
        json!({"rows": rows, "partition_rows": PARTITION, "chunk_rows": CHUNK, "rounds": rounds,
               "warmups": warmups, "samples": samples,
               "shapes": selected.iter().map(|shape| shape.name).collect::<Vec<_>>(),
               "base": "native", "cand": "routed",
               "timed": "open_ns: build and open; next_ns: first Next through EOF Next; close_ns: finish and drop; total_ns: the three summed; boundary_*: the routed root's Chunk/page conversions, inside total_ns",
               "runtime_stats": "collected in both arms"})
    );

    let mut fixture = Fixture {
        catalog: tidb_infoschema_perfschema::mock_catalog(),
        store: SharedMemStorage::default(),
        session: SessionMemory::new(1 << 32, tidb_vardef::OomAction::Cancel, 1),
    };
    let mut tables: Vec<Table> = selected.iter().map(|shape| shape.table).collect();
    tables.sort();
    tables.dedup();
    for table in tables {
        fixture.setup(&table.setup(rows));
    }

    for shape in &selected {
        let expected = shape.expected(rows);
        let closed_form = expected
            .iter()
            .enumerate()
            .fold(0u64, |sum, (id, rn)| sum.wrapping_add(mix(id as i64, *rn)));
        for round in 0..rounds {
            let order = if round % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for index in 0..warmups + samples {
                let phase = if index < warmups { "warmup" } else { "sample" };
                for routed in order {
                    let outcome = fixture.run(shape, routed, false);
                    let route = match outcome.operator.as_deref() {
                        Some(operator) if operator == shape.function.operator() => "tiforth",
                        None => "native",
                        Some(other) => panic!("{}: unexpected TiForth window {other}", shape.name),
                    };
                    let (arm, role) = if routed {
                        ("routed", "cand")
                    } else {
                        ("native", "base")
                    };
                    println!(
                        "ROW_NUMBER_TIMING {}",
                        json!({"shape": shape.name, "arm": arm, "role": role, "round": round,
                               "phase": phase, "index": index, "rows": outcome.rows,
                               "open_ns": outcome.open_ns, "next_ns": outcome.next_ns,
                               "close_ns": outcome.close_ns,
                               "total_ns": outcome.open_ns + outcome.next_ns + outcome.close_ns,
                               "checksum": outcome.checksum.to_string(),
                               "expected_checksum": closed_form.to_string(),
                               "boundary_in_pages": outcome.boundary.in_pages,
                               "boundary_in_ns": outcome.boundary.in_ns,
                               "boundary_in_bytes": outcome.boundary.in_bytes,
                               "boundary_out_pages": outcome.boundary.out_pages,
                               "boundary_out_ns": outcome.boundary.out_ns,
                               "boundary_out_bytes": outcome.boundary.out_bytes,
                               "boundary_peak_bytes": outcome.boundary.peak_bytes,
                               "route": route, "output_pages": outcome.output_pages})
                    );
                    if route != if routed { "tiforth" } else { "native" } {
                        fail(
                            &fixture,
                            shape,
                            round,
                            &expected,
                            &format!("{arm} arm took the {route} window"),
                        );
                    }
                    if outcome.rows != rows || outcome.checksum != closed_form {
                        fail(
                            &fixture,
                            shape,
                            round,
                            &expected,
                            &format!("{arm} arm checksum or row count"),
                        );
                    }
                }
            }
        }
    }
}
