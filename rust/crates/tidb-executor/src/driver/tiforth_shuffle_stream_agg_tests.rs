//! The StreamAgg route at a Shuffle worker's root (#34 item 2).
//!
//! A StreamAgg Shuffle runs one worker copy per concurrency slot, each on its
//! own thread, built once per worker on a `shuffle_worker` edge. The route
//! binds each copy separately and reads on demand. These cases run at
//! stream-agg concurrency 4 with the routes off and on, and assert:
//! - the route opens once per worker copy, and the rows match;
//! - a Window worker root and PR-B's grants inside a data source stay
//!   native;
//! - a LIMIT above the Shuffle that closes the workers early, and an error in
//!   one worker, leave no memory charge and no spill file.
use super::tiforth_route_edge::record;
use super::*;
use tidb_datatype::Datum;

const OFF: &[(&str, &str)] = &[];

const ALL_ON: &[(&str, &str)] = &[
    ("TIFORTH_EXPERIMENT_SQL_COUNT", "on"),
    ("TIFORTH_EXPERIMENT_SQL_PROJECTION", "on"),
    ("TIFORTH_EXPERIMENT_SQL_SELECTION", "on"),
    ("TIFORTH_EXPERIMENT_SQL_PUSH", "on"),
    ("TIFORTH_EXPERIMENT_SQL_HASHJOIN", "on"),
    ("TIFORTH_EXPERIMENT_SQL_WINDOW", "on"),
    ("TIFORTH_EXPERIMENT_SQL_STREAM_AGG", "on"),
];

const CONCURRENCY: usize = 4;

/// Keys per table.
const KEYS: i64 = 400;

/// `t` has `1 + a % 3` rows per key `a`, with `v` = `a` and `w` = the row's
/// index. Key 7's last row has `v` = 2^62, which `v * 4` overflows.
fn setup() -> Vec<String> {
    let t: Vec<_> = (1..=KEYS)
        .flat_map(|a| (0..=a % 3).map(move |k| format!("({a},{k},{},{k})", if a == 7 && k == 1 { 1i64 << 62 } else { a })))
        .collect();
    vec![
        "CREATE TABLE t (a BIGINT, b BIGINT, v BIGINT, w BIGINT)".to_owned(),
        format!("INSERT INTO t VALUES {}", t.join(",")),
    ]
}

struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: tidb_store_driver_txn::cluster_storage_test_util::SharedMemStorage,
}

struct Run {
    rows: Result<Vec<String>, String>,
    table: Vec<record::Entry>,
    events: Vec<String>,
    /// The statement tracker after the executor's close.
    after_close: i64,
}

impl Fixture {
    fn new() -> Self {
        let mut fixture = Self { catalog: tidb_infoschema_perfschema::mock_catalog(), store: Default::default() };
        for sql in setup() {
            if sql.starts_with("CREATE") {
                crate::run_create_table_on(&sql, &mut fixture.catalog).unwrap();
            } else {
                let ctx = fixture.ctx();
                crate::run_insert_on(&sql, &mut fixture.catalog, &ctx).unwrap();
            }
        }
        fixture
    }

    fn ctx(&self) -> crate::StmtContext {
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = 1.0;
        env.session.projection_concurrency = 1.0;
        env.session.shuffle_options.window_concurrency = CONCURRENCY;
        env.session.shuffle_options.stream_agg_concurrency = CONCURRENCY;
        let memory = tidb_variable::mem_quota::StatementMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 1);
        crate::StmtContext::for_query_with_memory(memory)
            .with_optimizer_cost_env(env)
            .with_projection_push_down(false)
            .with_executor_chunk_sizes(32, 32)
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_txn_store(Box::new(self.store.clone()))
    }

    fn run(&self, sql: &str, switches: &[(&str, &str)]) -> Run {
        let ctx = self.ctx();
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let mut physical = crate::driver::optimize_query_stmt(&query, &self.catalog, "test", &ctx)
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        prepare_execution_plan(&mut physical, &self.catalog, &ctx).unwrap();
        let switch = |name: &str| {
            switches.iter().find(|(key, _)| *key == name).map(|(_, value)| (*value).to_owned())
        };
        let ((rows, table), events) = crate::host_parity::record_events(|| {
            let state = query_build_state_with(&query, &ctx, &switch);
            let (built, table) = record::entries(|| build_root(&physical, &self.catalog, &ctx, state));
            let mut executor = built.unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            let types: Vec<_> = executor.ret_field_types().to_vec();
            let mut rows = vec![];
            let read = (|| -> Result<(), String> {
                executor.open().map_err(|e| format!("{e:?}"))?;
                loop {
                    let mut chunk = executor.new_chunk();
                    executor.next(&mut chunk).map_err(|e| format!("{e:?}"))?;
                    if chunk.num_rows() == 0 {
                        return Ok(());
                    }
                    for i in 0..chunk.num_rows() {
                        let row = chunk.get_row(i).get_datum_row(&types);
                        rows.push(row.iter().map(text).collect::<Vec<_>>().join(" "));
                    }
                }
            })();
            executor.close().unwrap();
            drop(executor);
            rows.sort();
            (read.map(|()| rows), table)
        });
        let after_close = ctx.statement_memory().stmt_tracker().bytes_consumed();
        ctx.statement_memory().finish_statement();
        Run { rows, table, events, after_close }
    }
}

fn text(value: &Datum) -> String {
    match value {
        Datum::Null => "<nil>".to_owned(),
        value => value.sql_string().unwrap(),
    }
}

/// The ids of the `kind` nodes built at a Shuffle worker's root.
fn worker_roots(table: &[record::Entry], kind: &str) -> Vec<i32> {
    table
        .iter()
        .filter(|entry| entry.edge.shuffle_worker)
        .filter_map(|entry| entry.plan.strip_prefix(&format!("{kind}_"))?.parse().ok())
        .collect()
}

/// The ids of the `kind` nodes built below a Shuffle, not at a worker root.
fn below_shuffle(table: &[record::Entry], kind: &str) -> Vec<i32> {
    table
        .iter()
        .filter(|entry| entry.edge.in_shuffle && !entry.edge.shuffle_worker)
        .filter_map(|entry| entry.plan.strip_prefix(&format!("{kind}_"))?.parse().ok())
        .collect()
}

/// The opens of a TiForth route executor at node `id`: its
/// `open_plan <id> <type>` events with a TiForth type.
fn route_opens(events: &[String], id: i32) -> usize {
    let prefix = format!("open_plan {id} ");
    events
        .iter()
        .filter(|event| event.strip_prefix(&prefix).is_some_and(|kind| kind.contains("::tiforth_")))
        .count()
}

/// Every TiForth route open in the run.
fn any_route_opens(events: &[String]) -> Vec<&String> {
    events.iter().filter(|event| event.starts_with("open_plan ") && event.contains("::tiforth_")).collect()
}

const SUM_SQL: &str = "SELECT /*+ STREAM_AGG() */ a, COUNT(w), SUM(w) FROM t GROUP BY a";

fn sum_rows() -> Vec<String> {
    let mut rows: Vec<_> = (1..=KEYS)
        .map(|a| {
            let n = 1 + a % 3;
            format!("{a} {n} {}", n * (n - 1) / 2)
        })
        .collect();
    rows.sort();
    rows
}

#[test]
fn stream_agg_route_opens_once_per_shuffle_worker() {
    let fixture = Fixture::new();
    let off = fixture.run(SUM_SQL, OFF);
    assert_eq!(off.rows.as_ref().unwrap(), &sum_rows());
    let ids = worker_roots(&off.table, "StreamAgg");
    // One StreamAgg plan, built once per worker copy.
    assert_eq!(ids.len(), CONCURRENCY, "{:#?}", off.table.iter().map(|e| &e.plan).collect::<Vec<_>>());
    assert!(ids.iter().all(|id| *id == ids[0]));
    assert_eq!(route_opens(&off.events, ids[0]), 0);
    let on = fixture.run(SUM_SQL, ALL_ON);
    assert_eq!(on.rows.as_ref().unwrap(), &sum_rows());
    assert_eq!(worker_roots(&on.table, "StreamAgg"), ids);
    assert_eq!(route_opens(&on.events, ids[0]), CONCURRENCY, "{:#?}", on.events);
    assert_eq!(on.after_close, 0);
}

#[test]
fn window_roots_and_data_source_routes_stay_native_below_a_shuffle() {
    let fixture = Fixture::new();
    // A Window worker root admits StreamAgg only: the Window stays native.
    // The partition window route (a whole Shuffle) is off without
    // `TIFORTH_EXPERIMENT_SQL_SHUFFLE_WINDOW`.
    let window = "SELECT a, w, ROW_NUMBER() OVER (PARTITION BY a ORDER BY w) AS rn FROM t";
    let off = fixture.run(window, OFF);
    let on = fixture.run(window, ALL_ON);
    assert_eq!(on.rows, off.rows);
    assert_eq!(worker_roots(&on.table, "Window").len(), CONCURRENCY);
    assert_eq!(any_route_opens(&on.events), Vec::<&String>::new());
    // A Limit over a Selection in the StreamAgg Shuffle's data source: PR-B
    // grants Selection on a Limit's child, but not below a Shuffle.
    let source = "SELECT /*+ STREAM_AGG() */ a, COUNT(w) FROM (SELECT * FROM t WHERE w > 0 LIMIT 300) x GROUP BY a";
    let off = fixture.run(source, OFF);
    let on = fixture.run(source, ALL_ON);
    assert_eq!(on.rows, off.rows);
    let selections = below_shuffle(&on.table, "Selection");
    assert!(!selections.is_empty(), "{:#?}", on.table.iter().map(|e| &e.plan).collect::<Vec<_>>());
    for id in selections {
        assert_eq!(route_opens(&on.events, id), 0, "{:#?}", on.events);
    }
    let ids = worker_roots(&on.table, "StreamAgg");
    assert_eq!(route_opens(&on.events, ids[0]), CONCURRENCY, "{:#?}", on.events);
    // A StreamAgg in the Shuffle's data source, below the receiver: only
    // the worker roots' StreamAgg takes the route.
    let nested = "SELECT /*+ STREAM_AGG() */ c, COUNT(a) FROM \
                  (SELECT /*+ STREAM_AGG() */ a, COUNT(w) AS c FROM t GROUP BY a) x GROUP BY c";
    let off = fixture.run(nested, OFF);
    let on = fixture.run(nested, ALL_ON);
    assert_eq!(on.rows, off.rows);
    let inner = below_shuffle(&on.table, "StreamAgg");
    assert!(!inner.is_empty(), "{:#?}", on.table.iter().map(|e| &e.plan).collect::<Vec<_>>());
    for id in inner {
        assert_eq!(route_opens(&on.events, id), 0, "{:#?}", on.events);
    }
    let ids = worker_roots(&on.table, "StreamAgg");
    assert_eq!(route_opens(&on.events, ids[0]), CONCURRENCY, "{:#?}", on.events);
}

#[test]
fn early_close_and_worker_error_release_everything() {
    let fixture = Fixture::new();
    // A LIMIT above the Shuffle closes the workers before they finish.
    let limited = "SELECT /*+ STREAM_AGG() */ a, COUNT(w) FROM t GROUP BY a LIMIT 5";
    let off = fixture.run(limited, OFF);
    let on = fixture.run(limited, ALL_ON);
    assert_eq!(on.rows.as_ref().unwrap().len(), 5);
    assert_eq!(off.rows.as_ref().unwrap().len(), 5);
    let ids = worker_roots(&on.table, "StreamAgg");
    assert_eq!(route_opens(&on.events, ids[0]), CONCURRENCY, "{:#?}", on.events);
    assert_eq!(on.after_close, 0);
    // `v * 4` overflows for key 7 only, in one worker.
    let failing = "SELECT /*+ STREAM_AGG() */ a, SUM(v * 4) FROM t GROUP BY a";
    let off = fixture.run(failing, OFF);
    let on = fixture.run(failing, ALL_ON);
    let error = off.rows.as_ref().unwrap_err();
    assert!(error.contains("1690") || error.contains("out of range"), "{error}");
    assert_eq!(on.rows.as_ref().unwrap_err(), error);
    let ids = worker_roots(&on.table, "StreamAgg");
    assert!(route_opens(&on.events, ids[0]) > 0, "{:#?}", on.events);
    assert_eq!(on.after_close, 0);
}
