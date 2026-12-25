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

//! Paired Release timing of the shapes #refine:#155 changes: the TiForth
//! HashAgg over any child, and Projection or Selection over a child whose
//! inputs the adapter now declares nullable. The routed arm (host switch on)
//! against the native arm (switch off), same process, same in-memory data,
//! same chunk size.
//!
//! An integration test target, so the library builds without `cfg(test)` and
//! links a plain (uninstrumented) TiForth checkout. Run it in Release, one
//! test thread:
//!
//! ```text
//! cargo test --release --locked -p tidb-executor --features tiforth-jemalloc,test-util \
//!     --test tiforth_hash_agg_child_timing -- --ignored --nocapture --test-threads=1
//! ```
//!
//! # Shapes
//!
//! Tables of [`ROWS`] rows (`TIFORTH_HA_TIMING_ROWS`), `p` in 513 values
//! (-256..=256), `v` NULL in every 7th row:
//! - `reader`: HashAgg directly over the table reader (the removed R33 path
//!   now takes the common chunk-to-page source); the partial aggregation
//!   runs in the coprocessor, so the reader yields one row per group;
//! - `reader_full`: `reader` with `count` blacklisted for pushdown, so the
//!   reader hands all [`ROWS`] rows to the TiDB HashAgg;
//! - `projection_key`: `GROUP BY p * p`, a Projection child;
//! - `union`: HashAgg over UNION ALL of two tables;
//! - `index_lookup`: HashAgg over an IndexLookUp (`p > 0`, half the rows);
//! - `common_handle`: HashAgg over a clustered VARCHAR primary key reader;
//! - `partition`: HashAgg over a 3-partition HASH table;
//! - `union_projection`: `x.p + 1` over UNION ALL (no aggregate): inputs
//!   declared nullable though the plan says NOT NULL;
//! - `union_selection`: `x.p + 1` with `x.v IS NULL OR x.p > 0` over UNION
//!   ALL under LIMIT (the planner pushes a bare filter into the arms).
//!
//! # What is timed
//!
//! Planning is outside the timers. Per sample: `open_ns` (build and open),
//! `next_ns` (first Next through EOF, every cell folded into a checksum) and
//! `close_ns` (finish and drop); `total_ns` is their sum. The routed arm
//! also reports `boundary_in_ns` and `boundary_out_ns`, its conversions
//! between native Chunks and Arrow pages inside those timers, and
//! `boundary_in_pages`, the Chunks it converted
//! ([`tidb_executor::TiForthBoundary`], summed over the plan's nodes; zero
//! in the native arm). The time judged against the 1.25 line is
//! `total_ns - boundary_in_ns - boundary_out_ns`. Both arms collect
//! execution info (a `RuntimeStatsColl`), where the routes report it.
//!
//! # Rounds
//!
//! `TIFORTH_HA_TIMING_ROUNDS` rounds (default 6) per shape, each
//! `TIFORTH_HA_TIMING_WARMUPS` (default 3) then `TIFORTH_HA_TIMING_SAMPLES`
//! (default 15) pairs, native and routed alternately; even rounds start with
//! native. Before every round both arms run once untimed under the route
//! capture: the routed arm must take the shape's TiForth node and the native
//! arm none. Each sample's row count and checksum must equal the native
//! arm's of the same round, else the test prints `HASH_AGG_TIMING_FAILURE`
//! and panics.
//!
//! `TIFORTH_HA_TIMING_SOURCE=memory` takes the store's scan out of both
//! arms: before a shape's rounds, one run of the first arm records every table
//! reader's chunks ([`tidb_executor::driver::reader_replay`]); every later
//! run, the route checks included, gets the same chunks from memory in place
//! of the reader, so the timing measures the operators above it.
//!
//! # Memory
//!
//! Every sample also records `tracker_peak_bytes`: the statement memory
//! tracker's peak (Go `MaxConsumed`), read after close. Native operators and
//! the TiForth account charge the same statement tracker, so both arms are
//! measured on the same scale.
//!
//! `TIFORTH_HA_TIMING_ARMS=native` or `routed` runs one arm only (default
//! `both`): the route check covers that arm, and with the memory source its
//! readers are recorded by that arm, so a process runs no statement of the
//! other arm and its peak resident set (`/usr/bin/time -l`) is that arm's.
//!
//! Output: `HASH_AGG_TIMING_CONFIG {json}`, then one `HASH_AGG_TIMING {json}`
//! line per run sample, warmups included.

#[global_allocator]
static GLOBAL_ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

use serde_json::json;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;
use tidb_execdetails::runtime_stats::RuntimeStatsColl;
use tidb_executor::driver::reader_replay;
use tidb_executor::SessionMemory;
use tidb_executor::TiForthBoundary;
use tidb_infoschema::SessionExtendedInfoSchema;
use tidb_sessionctx::StmtContext;
use tidb_store_driver_txn::cluster_storage_test_util::SharedMemStorage;

const ROWS: usize = 65_536;
const CHUNK: usize = 512;
const INSERT_BATCH: usize = 2048;
const TRACE_CONTROLS: [&str; 2] = [
    "TIFORTH_EXPERIMENT_SQL_UDF",
    "TIFORTH_EXPERIMENT_SQL_SESSION_TRACE",
];

#[inline(always)]
fn mix(a: u64, b: u64) -> u64 {
    let mut z = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.rotate_left(32);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    sql: &'static str,
    /// The operator the routed arm must take on TiForth.
    routed: &'static str,
    /// False: `count` is blacklisted for every store (Go
    /// `mysql.expr_pushdown_blacklist`), so no partial aggregation runs in the
    /// coprocessor and the readers hand every row to the TiDB HashAgg.
    cop_agg: bool,
}

const SHAPES: &[Shape] = &[
    Shape { name: "reader", sql: "SELECT p, COUNT(*), COUNT(v) FROM f GROUP BY p", routed: "HashAgg", cop_agg: true },
    Shape {
        name: "reader_full",
        sql: "SELECT p, COUNT(*), COUNT(v) FROM f GROUP BY p",
        routed: "HashAgg",
        cop_agg: false,
    },
    Shape { name: "projection_key", sql: "SELECT p * p AS s, COUNT(v) FROM f GROUP BY p * p", routed: "HashAgg", cop_agg: true },
    Shape {
        name: "union",
        sql: "SELECT x.p, COUNT(*), COUNT(x.v) FROM (SELECT p, v FROM f UNION ALL SELECT p, v FROM g) x GROUP BY x.p",
        routed: "HashAgg",
        cop_agg: true,
    },
    Shape {
        name: "index_lookup",
        sql: "SELECT /*+ USE_INDEX(f, ip), HASH_AGG() */ p, COUNT(v) FROM f WHERE p > 0 GROUP BY p",
        routed: "HashAgg",
        cop_agg: true,
    },
    Shape { name: "common_handle", sql: "SELECT p, COUNT(*), COUNT(v) FROM ch GROUP BY p", routed: "HashAgg", cop_agg: true },
    Shape { name: "partition", sql: "SELECT p, COUNT(*), COUNT(v) FROM pt GROUP BY p", routed: "HashAgg", cop_agg: true },
    Shape {
        name: "union_projection",
        sql: "SELECT x.p + 1, x.v FROM (SELECT p, v FROM f UNION ALL SELECT p, v FROM g) x",
        routed: "Projection",
        cop_agg: true,
    },
    Shape {
        name: "union_selection",
        sql: "SELECT y.q FROM (SELECT x.p + 1 AS q, x.v, x.p FROM (SELECT p, v FROM f UNION ALL SELECT p, v FROM g) x LIMIT 1000000000) y WHERE y.v IS NULL OR y.p > 0",
        routed: "Selection",
        cop_agg: true,
    },
];

fn setup_statements(rows: usize) -> Vec<String> {
    let mut out = vec![
        "CREATE TABLE f (id BIGINT NOT NULL, p BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (id) CLUSTERED, KEY ip (p))".to_owned(),
        "CREATE TABLE g (id BIGINT NOT NULL, p BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (id) CLUSTERED)".to_owned(),
        "CREATE TABLE ch (k VARCHAR(12) NOT NULL, p BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (k) CLUSTERED)".to_owned(),
        "CREATE TABLE pt (id BIGINT NOT NULL, p BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (id) CLUSTERED) PARTITION BY HASH (id) PARTITIONS 3".to_owned(),
    ];
    let value = |id: usize| {
        if id % 7 == 0 {
            "NULL".to_owned()
        } else {
            (id % 1000).to_string()
        }
    };
    let key = |id: usize| (id % 513) as i64 - 256;
    for table in ["f", "g", "ch", "pt"] {
        let mut start = 0;
        while start < rows {
            let end = (start + INSERT_BATCH).min(rows);
            let values: Vec<String> = (start..end)
                .map(|id| match table {
                    "ch" => format!("('k{id:010}',{},{})", key(id), value(id)),
                    "g" => format!("({id},{},{})", key(id * 31 + 7), value(id + 3)),
                    _ => format!("({id},{},{})", key(id), value(id)),
                })
                .collect();
            out.push(format!("INSERT INTO {table} VALUES {}", values.join(",")));
            start = end;
        }
    }
    out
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
    /// With `TIFORTH_HA_TIMING_SOURCE=memory`: the readers' chunks, recorded
    /// once per shape from a native run and handed back from memory.
    replay: Option<reader_replay::ReaderChunks>,
}

struct Outcome {
    open_ns: u64,
    next_ns: u64,
    close_ns: u64,
    rows: usize,
    checksum: u64,
    tracker_peak_bytes: i64,
    boundary: TiForthBoundary,
}

impl Fixture {
    fn shape_ctx(&self, shape: &Shape) -> StmtContext {
        let ctx = self.ctx();
        if shape.cop_agg {
            return ctx;
        }
        let blacklist = std::iter::once(("count".to_owned(), u32::MAX)).collect();
        ctx.with_pushdown_blacklists((Arc::new(blacklist), Arc::default()))
    }

    fn ctx(&self) -> StmtContext {
        use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = 1.0;
        env.session.projection_concurrency = 1.0;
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

    fn run(&self, shape: &Shape, routed: bool) -> Outcome {
        match &self.replay {
            Some(chunks) => reader_replay::replay_readers(chunks, || self.run_once(shape, routed)),
            None => self.run_once(shape, routed),
        }
    }

    fn run_once(&self, shape: &Shape, routed: bool) -> Outcome {
        self.session.set_tiforth_enabled(routed);
        let coll = Arc::new(RuntimeStatsColl::new(None));
        let ctx = self
            .shape_ctx(shape)
            .with_executor_runtime_stats_source(Some(coll.clone()));
        let tidb_ast::Stmt::Query(query) = ctx.parse(shape.sql).unwrap() else {
            panic!("not a query: {}", shape.sql)
        };
        let mut physical = tidb_executor::plan_query_meta_stmt(&query, &self.catalog, "test", &ctx)
            .unwrap_or_else(|e| panic!("{}: {e:?}", shape.sql));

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

        let columns = result.columns().len();
        let mut chunk = result.new_chunk();
        let mut checksum = 0u64;
        let mut rows = 0usize;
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
                let mut term = 0u64;
                for column in 0..columns {
                    let cell = if row.is_null(column) {
                        u64::MAX
                    } else {
                        row.get_int64(column) as u64
                    };
                    term = mix(term ^ column as u64, cell);
                }
                // Order-independent: HashAgg output order is not fixed.
                checksum = checksum.wrapping_add(term);
            }
            rows += count;
        }
        let next_ns = u64::try_from(started.elapsed().as_nanos()).unwrap();
        black_box(checksum);

        let started = Instant::now();
        result.finish().unwrap();
        drop(result);
        let close_ns = u64::try_from(started.elapsed().as_nanos()).unwrap();
        let tracker_peak_bytes = ctx.statement_memory().stmt_tracker().max_consumed();
        ctx.statement_memory().finish_statement();
        let mut boundary = TiForthBoundary::default();
        let mut plans = vec![&physical];
        while let Some(plan) = plans.pop() {
            if let Some(reported) = TiForthBoundary::reported(&coll, plan.id()) {
                boundary.in_pages += reported.in_pages;
                boundary.in_ns += reported.in_ns;
                boundary.out_ns += reported.out_ns;
            }
            plans.extend(plan.children());
        }
        Outcome {
            open_ns,
            next_ns,
            close_ns,
            rows,
            checksum,
            tracker_peak_bytes,
            boundary,
        }
    }

    /// The engine of `operator` in an untimed run, from the route capture.
    fn engine(&self, shape: &Shape, routed: bool) -> Vec<(String, &'static str)> {
        let (_, routes) = tidb_executor::driver::capture_routes(|| self.run(shape, routed));
        routes
            .into_iter()
            .filter(|route| route.operator == shape.routed)
            .map(|route| (route.node, route.engine))
            .collect()
    }
}

#[test]
#[ignore = "Release timing harness: run explicitly (see the module docs)"]
fn hash_agg_child_route_timing() {
    let rows = env_usize("TIFORTH_HA_TIMING_ROWS", ROWS);
    let rounds = env_usize("TIFORTH_HA_TIMING_ROUNDS", 6);
    let warmups = env_usize("TIFORTH_HA_TIMING_WARMUPS", 3);
    let samples = env_usize("TIFORTH_HA_TIMING_SAMPLES", 15);
    let selected: Vec<Shape> = match std::env::var("TIFORTH_HA_TIMING_SHAPES") {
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
    let memory_source = match std::env::var("TIFORTH_HA_TIMING_SOURCE").as_deref() {
        Ok("memory") => true,
        Ok("store") | Err(_) => false,
        Ok(other) => panic!("TIFORTH_HA_TIMING_SOURCE={other}: store or memory"),
    };
    let arms: &[bool] = match std::env::var("TIFORTH_HA_TIMING_ARMS").as_deref() {
        Ok("both") | Err(_) => &[false, true],
        Ok("native") => &[false],
        Ok("routed") => &[true],
        Ok(other) => panic!("TIFORTH_HA_TIMING_ARMS={other}: both, native or routed"),
    };
    for switch in TRACE_CONTROLS {
        std::env::remove_var(switch);
    }
    println!(
        "HASH_AGG_TIMING_CONFIG {}",
        json!({"rows": rows, "chunk_rows": CHUNK, "rounds": rounds, "warmups": warmups, "samples": samples,
               "shapes": selected.iter().map(|shape| json!({"name": shape.name, "sql": shape.sql})).collect::<Vec<_>>(),
               "base": "native", "cand": "routed",
               "arms": arms.iter().map(|&routed| if routed { "routed" } else { "native" }).collect::<Vec<_>>(),
               "source": if memory_source { "memory: each table reader's chunks recorded once from a run of the first arm (native unless TIFORTH_HA_TIMING_ARMS=routed), replayed from memory" } else { "store: the in-memory TiKV store" },
               "timed": "open_ns: build and open; next_ns: first Next through EOF Next; close_ns: finish and drop; total_ns: the three summed"})
    );
    let mut fixture = Fixture {
        catalog: tidb_infoschema_perfschema::mock_catalog(),
        store: SharedMemStorage::default(),
        session: SessionMemory::new(1 << 32, tidb_vardef::OomAction::Cancel, 1),
        replay: None,
    };
    fixture.setup(&setup_statements(rows));

    for shape in &selected {
        if memory_source {
            fixture.replay = None;
            let (_, chunks) = reader_replay::record_readers(|| fixture.run(shape, arms[0]));
            let (readers, rows) = chunks.summary();
            println!(
                "HASH_AGG_TIMING_SOURCE {}",
                json!({"shape": shape.name, "readers": readers, "rows": rows})
            );
            assert!(readers > 0, "{}: no table reader recorded", shape.name);
            fixture.replay = Some(chunks);
        }
        for round in 0..rounds {
            let routes = |routed: bool| {
                arms.contains(&routed)
                    .then(|| fixture.engine(shape, routed))
                    .unwrap_or_default()
            };
            let routed_nodes = routes(true);
            let native_nodes = routes(false);
            let routed_ok = !arms.contains(&true)
                || routed_nodes.iter().any(|(_, engine)| *engine == "tiforth");
            if !routed_ok || native_nodes.iter().any(|(_, engine)| *engine == "tiforth") {
                let record = json!({"shape": shape.name, "round": round, "reason": "route",
                    "routed": format!("{routed_nodes:?}"), "native": format!("{native_nodes:?}")});
                println!("HASH_AGG_TIMING_FAILURE {record}");
                panic!("HashAgg timing route check failed: {record}");
            }
            let mut base: Option<(usize, u64)> = None;
            let order = if round % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for index in 0..warmups + samples {
                let phase = if index < warmups { "warmup" } else { "sample" };
                for routed in order.into_iter().filter(|routed| arms.contains(routed)) {
                    let outcome = fixture.run(shape, routed);
                    let (arm, role) = if routed {
                        ("routed", "cand")
                    } else {
                        ("native", "base")
                    };
                    println!(
                        "HASH_AGG_TIMING {}",
                        json!({"shape": shape.name, "arm": arm, "role": role, "round": round,
                               "phase": phase, "index": index, "rows": outcome.rows,
                               "open_ns": outcome.open_ns, "next_ns": outcome.next_ns,
                               "close_ns": outcome.close_ns,
                               "total_ns": outcome.open_ns + outcome.next_ns + outcome.close_ns,
                               "boundary_in_pages": outcome.boundary.in_pages,
                               "boundary_in_ns": outcome.boundary.in_ns,
                               "boundary_out_ns": outcome.boundary.out_ns,
                               "tracker_peak_bytes": outcome.tracker_peak_bytes,
                               "checksum": outcome.checksum.to_string()})
                    );
                    let got = (outcome.rows, outcome.checksum);
                    match base {
                        None => base = Some(got),
                        Some(want) if want != got => {
                            let record = json!({"shape": shape.name, "round": round, "arm": arm,
                                "reason": "rows or checksum", "want": format!("{want:?}"), "got": format!("{got:?}")});
                            println!("HASH_AGG_TIMING_FAILURE {record}");
                            panic!("HashAgg timing gate failed: {record}");
                        }
                        Some(_) => {}
                    }
                }
            }
        }
    }
}
