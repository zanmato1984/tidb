//! The statement-wide Window and StreamAgg routes on re-opened subtrees
//! (#35): a node below a serial Apply's inner side is opened once per outer
//! row, and a recursive CTE's recursive part once per iteration, and
//! `route_table` shows the TiForth Window and StreamAgg routes reach such
//! nodes (`allowed=.....WA open=Reopened`). Each case here runs a statement
//! that puts a Window or StreamAgg there with the routes off, with the two
//! statement-wide routes on, and with every route on; asserts the route is
//! taken at each open (the routed executor's `open_plan` events); and
//! compares the rows with Go TiDB's.
//!
//! Go rejects a Window or aggregate written in the recursive query block,
//! derived tables, subqueries and LATERAL included (3575). It accepts one in
//! the seed of a recursive CTE nested in the recursive part, and turns
//! `> ANY` into an aggregate there: the two CTE cases use those.
//!
//! The Go rows were captured from TiDB 455ad14a (testkit, in-process store,
//! `tidb_enable_parallel_apply=0`, `tidb_mem_quota_apply_cache=0`, executor,
//! window and stream agg concurrency 1) with the same tables and rows, by
//! `proof/tg35/reopened/go/run-go.sh` (`go-20261212T030027Z/go.jsonl`).
use super::tiforth_route_edge::record;
use super::*;
use tidb_datatype::Datum;
use tidb_sessionctx::explain_format::ExplainFormat;

#[path = "tiforth_cte_tests.rs"]
mod tiforth_cte_tests;

const OFF: &[Route] = &[];

const WINDOW_STREAM_AGG: &[Route] = &[Route::Window, Route::StreamAgg];

const ALL_ON: &[Route] = &[
    Route::Count,
    Route::Projection,
    Route::Selection,
    Route::Push,
    Route::HashJoin,
    Route::Window,
    Route::StreamAgg,
];

const SETUP: &[&str] = &[
    "CREATE TABLE t (a BIGINT, b BIGINT, v BIGINT, w BIGINT)",
    "CREATE TABLE u (a BIGINT, b BIGINT, v BIGINT, w BIGINT)",
    "CREATE TABLE pk (id BIGINT NOT NULL PRIMARY KEY CLUSTERED, k BIGINT, v BIGINT)",
    // The HashJoin route's inputs: two columns, a nullable BIGINT key and a
    // NOT NULL BIGINT id (`tiforth_sql_hashjoin::bind_input`).
    "CREATE TABLE lhs (id BIGINT NOT NULL PRIMARY KEY, k BIGINT NULL)",
    "CREATE TABLE rhs (id BIGINT NOT NULL PRIMARY KEY, k BIGINT NULL)",
    "INSERT INTO t VALUES (1,10,1,1),(2,20,2,2),(3,30,3,3),(4,40,4,4),(5,50,5,5)",
    "INSERT INTO u VALUES (1,1,10,0),(2,2,20,0),(2,3,21,0),(3,1,30,0),(3,4,31,0),(3,5,32,0),(5,2,50,0),(5,2,51,0)",
    "INSERT INTO pk VALUES (10,1,100),(20,2,200),(30,2,300),(40,3,400)",
    "INSERT INTO lhs VALUES (1,1),(2,2),(3,NULL),(4,3)",
    "INSERT INTO rhs VALUES (10,1),(20,2),(30,2),(40,NULL)",
];

struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: tidb_store_driver_txn::cluster_storage_test_util::SharedMemStorage,
}

/// One run: the result rows (Go's `ResultSetToStringSlice` text), the
/// route-edge table of the built tree, and the trace events of the run.
struct Run {
    rows: Vec<String>,
    table: Vec<record::Entry>,
    events: Vec<String>,
}

impl Fixture {
    fn new() -> Self {
        let mut fixture = Self {
            catalog: tidb_infoschema_perfschema::mock_catalog(),
            store: Default::default(),
        };
        for sql in SETUP {
            if sql.starts_with("CREATE") {
                crate::run_create_table_on(sql, &mut fixture.catalog).unwrap();
            } else {
                let ctx = fixture.ctx();
                crate::run_insert_on(sql, &mut fixture.catalog, &ctx).unwrap();
            }
        }
        fixture
    }

    fn ctx(&self) -> crate::StmtContext {
        self.apply_ctx(false)
    }

    fn apply_ctx(&self, parallel: bool) -> crate::StmtContext {
        let memory = tidb_variable::mem_quota::StatementMemory::new(
            1 << 30,
            tidb_vardef::OomAction::Cancel,
            1,
        );
        self.apply_ctx_with_memory(parallel, memory)
    }

    fn apply_ctx_with_memory(
        &self,
        parallel: bool,
        memory: crate::StatementMemory,
    ) -> crate::StmtContext {
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = if parallel { 3.0 } else { 1.0 };
        env.session.projection_concurrency = 1.0;
        env.session.shuffle_options.window_concurrency = 1;
        env.session.shuffle_options.stream_agg_concurrency = 1;
        crate::StmtContext::for_query_with_memory(memory)
            .with_optimizer_cost_env(env)
            .with_projection_push_down(false)
            .with_executor_chunk_sizes(32, 32)
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_parallel_apply(parallel)
            .with_txn_store(Box::new(self.store.clone()))
    }

    fn run(&self, sql: &str, grants: &[Route]) -> Run {
        self.run_apply(sql, grants, false)
    }

    fn run_apply(&self, sql: &str, grants: &[Route], parallel: bool) -> Run {
        self.run_in(sql, grants, self.apply_ctx(parallel))
    }

    fn run_in(&self, sql: &str, grants: &[Route], ctx: crate::StmtContext) -> Run {
        let ctx = ctx.with_tiforth_enabled(!grants.is_empty());
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        // The plan's cut records what TiForth refuses to bind.
        let ((rows, table), events) = crate::host_parity::record_events(|| {
            let mut physical =
                crate::driver::optimize_query_stmt(&query, &self.catalog, "test", &ctx)
                    .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            prepare_execution_plan(&mut physical, &self.catalog, &ctx).unwrap();
            let state = query_build_state_with(&ctx, grants);
            let (built, table) =
                record::entries(|| build_root(&physical, &self.catalog, &ctx, state));
            let mut executor = built.unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            let types: Vec<_> = executor.ret_field_types().to_vec();
            let mut rows = vec![];
            executor.open().unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            loop {
                let mut chunk = executor.new_chunk();
                executor
                    .next(&mut chunk)
                    .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
                if chunk.num_rows() == 0 {
                    break;
                }
                for i in 0..chunk.num_rows() {
                    let row = chunk.get_row(i).get_datum_row(&types);
                    rows.push(row.iter().map(text).collect::<Vec<_>>().join(" "));
                }
            }
            executor.close().unwrap();
            ctx.statement_memory().finish_statement();
            (rows, table)
        });
        Run {
            rows,
            table,
            events,
        }
    }
}

fn text(value: &Datum) -> String {
    match value {
        Datum::Null => "<nil>".to_owned(),
        value => value.sql_string().unwrap(),
    }
}

/// The id of the one `kind` node built on a re-opened edge.
fn reopened(table: &[record::Entry], kind: &str) -> i32 {
    let ids: Vec<_> = table
        .iter()
        .filter(|entry| entry.plan.starts_with(&format!("{kind}_")))
        .map(|entry| {
            assert_eq!(
                entry.edge.open,
                super::tiforth_route_edge::Open::Reopened,
                "{}",
                entry.plan
            );
            entry.plan[kind.len() + 1..].parse::<i32>().unwrap()
        })
        .collect();
    assert_eq!(ids.len(), 1, "{kind}: {ids:?}");
    ids[0]
}

/// The opens of a TiForth route executor at node `id` (the Window route's
/// SQL Push executor, the StreamAgg route's aggregate): its
/// `open_plan <id> <type>` events with a TiForth type.
fn route_opens(events: &[String], id: i32) -> usize {
    let prefix = format!("open_plan {id} ");
    events
        .iter()
        .filter(|event| {
            event
                .strip_prefix(&prefix)
                .is_some_and(|kind| kind.contains("::tiforth_"))
        })
        .count()
}

/// `(name, sql, routed node kind, opens of that node, Go rows)`.
type Case = (
    &'static str,
    &'static str,
    &'static str,
    usize,
    &'static [&'static str],
);

/// Go TiDB 455ad14a rows (`go.jsonl` of `run-go.sh`), in statement order.
const CASES: &[Case] = &[
    // serial Apply inner side: Window over a keep-order reader (the direct window route).
    (
        "apply_window_routed",
        "SELECT a, (SELECT /*+ NO_DECORRELATE() */ x.id FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM pk) x WHERE x.rn = t.a) AS r FROM t ORDER BY a",
        "Window",
        5,
        &["1 10", "2 20", "3 30", "4 40", "5 <nil>"],
    ),
    // serial Apply inner side: scalar StreamAgg, one empty group (SUM NULL).
    (
        "apply_stream_agg_sum",
        "SELECT a, (SELECT /*+ NO_DECORRELATE() */ SUM(v) FROM u WHERE u.a = t.a) AS s FROM t ORDER BY a",
        "StreamAgg",
        5,
        &["1 10", "2 41", "3 93", "4 <nil>", "5 101"],
    ),
    // recursive CTE recursive part: a correlated nested recursive CTE whose seed has the Window (Go builds a nested CTE seed outside the 3575 check), recomputed per Apply row.
    (
        "cte_nested_recursive_window_routed",
        "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT c.n + 1 FROM c WHERE c.n < 5 AND EXISTS (WITH RECURSIVE d(k, rn) AS (SELECT k, rn FROM (SELECT k, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM pk) z WHERE z.k = c.n UNION ALL SELECT k, rn FROM d WHERE rn < 0) SELECT 1 FROM d WHERE d.rn >= c.n)) SELECT * FROM c",
        "Window",
        4,
        &["1", "2", "3", "4"],
    ),
    // recursive CTE recursive part: `> ANY` rewritten to a MIN/SUM/COUNT StreamAgg under an Apply, one open per iteration.
    (
        "cte_any_correlated",
        "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT c.n + 1 FROM c WHERE c.n < 10 AND c.n + 1 > ANY (SELECT b FROM u WHERE u.a = c.n)) SELECT * FROM c",
        "StreamAgg",
        4,
        &["1", "2", "3", "4"],
    ),
];

#[test]
fn reopened_routes_match_go() {
    let fixture = Fixture::new();
    for &(name, sql, kind, opens, go_rows) in CASES {
        let off = fixture.run(sql, OFF);
        let id = reopened(&off.table, kind);
        assert_eq!(off.rows, go_rows, "{name}: route off");
        assert_eq!(route_opens(&off.events, id), 0, "{name}: {:#?}", off.events);
        for grants in [WINDOW_STREAM_AGG, ALL_ON] {
            let before = tiforth_sql_projection::inner::build_counts();
            let on = fixture.run(sql, grants);
            assert_eq!(reopened(&on.table, kind), id, "{name}");
            // The route is taken at each open of the node.
            assert_eq!(
                route_opens(&on.events, id),
                opens,
                "{name}: {:#?}",
                on.events
            );
            assert_eq!(on.rows, go_rows, "{name}: route on");
            if name == "apply_stream_agg_sum" && grants == WINDOW_STREAM_AGG {
                let after = tiforth_sql_projection::inner::build_counts();
                assert_eq!(after.1 - before.1, 1, "one lane for all {opens} opens");
            }
        }
    }
}

#[test]
fn parallel_apply_reopens_stream_aggregate_for_each_outer_row() {
    use super::tiforth_route_edge::{Open, Pull, Route};

    let fixture = Fixture::new();
    let (_, sql, kind, _, go_rows) = CASES[1];
    let native = fixture.run_apply(sql, OFF, true);
    let routed = fixture.run_apply(sql, WINDOW_STREAM_AGG, true);
    assert_eq!(native.rows, go_rows);
    assert_eq!(routed.rows, go_rows);
    assert!(
        routed.table.iter().any(|entry| {
            entry.edge.open == Open::Reopened
                && entry.edge.pull == Pull::Thread
                && entry.allowed.contains(Route::StreamAgg)
        }),
        "the parallel Apply workers must admit StreamAgg"
    );
    assert!(routed.table.iter().any(|entry| {
        entry.plan.starts_with(kind)
            && entry.edge.open == Open::Reopened
            && entry.allowed.contains(Route::StreamAgg)
    }));
}

#[test]
fn apply_inner_hash_join_refunds_each_reopened_round() {
    use super::tiforth_route_edge::{Open, Route, RouteSet};
    use tidb_spill_storage::{SpillStorage, SpillStorageSpec};

    let fixture = Fixture::new();
    let dir = tempfile::tempdir().unwrap();
    let storage = Arc::new(
        SpillStorage::open(SpillStorageSpec {
            path: dir.path().join("spill"),
            quota_bytes: -1,
            encryption: "plaintext".parse().unwrap(),
        })
        .unwrap(),
    );
    let memory = crate::StatementMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 1)
        .with_tmp_storage_on_oom(true)
        .with_spill_storage(storage.clone());
    let ctx = fixture
        .apply_ctx_with_memory(false, memory.clone())
        .with_tiforth_enabled(true);
    let sql = "SELECT /*+ HASH_JOIN(l, r) */ l.id, r.id FROM pk l JOIN pk r ON l.k = r.k";
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("expected a SELECT");
    };
    let mut physical =
        crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx).unwrap();
    prepare_execution_plan(&mut physical, &fixture.catalog, &ctx).unwrap();
    tiforth_segments::cut_as_apply_inner(&mut physical, &ctx).unwrap();
    let mut state = query_build_state_with(&ctx, &[Route::HashJoin]);
    let mut executor = build_with_apply_reopen(
        &physical,
        &fixture.catalog,
        &ctx,
        &mut state,
        RouteEdge {
            open: Open::Reopened,
            grants: RouteSet::of(&[Route::HashJoin]),
            ..RouteEdge::root()
        },
        true,
    )
    .unwrap();

    let assert_refunded = || {
        assert_eq!(memory.stmt_tracker().bytes_consumed(), 0);
        assert_eq!(memory.stmt_disk_tracker().bytes_consumed(), 0);
        assert_eq!(storage.global_tracker().bytes_consumed(), 0);
        assert_eq!(storage.path().read_dir().unwrap().count(), 0);
    };
    let before = tiforth_sql_projection::inner::build_counts();
    for (round, complete) in [false, true, false].into_iter().enumerate() {
        executor.open().unwrap();
        let mut observed = 0;
        loop {
            let mut page = executor.new_chunk();
            executor.next(&mut page).unwrap();
            observed += page.num_rows();
            if !complete || page.num_rows() == 0 {
                break;
            }
        }
        if complete {
            assert_eq!(observed, 6);
        } else {
            assert!(observed > 0);
        }
        if round < 2 {
            executor.close().unwrap();
            assert_refunded();
        }
    }
    drop(executor);
    assert_refunded();
    let after = tiforth_sql_projection::inner::build_counts();
    assert_eq!(after.1 - before.1, 1, "all rounds share one TiForth lane");
    memory.finish_statement();
}

/// A route's root reports its boundary, the conversions between native
/// Chunks and Arrow pages (`boundary:{in:<time>/<bytes>/<n> pages,
/// out:<time>/<bytes>/<n> pages}` in its execution info): time, bytes and
/// pages each way once its route converted pages, summed over a reopened
/// route's rounds. With every node native, no
/// node reports one.
#[test]
fn route_roots_report_their_boundary_conversions() {
    let fixture = Fixture::new();
    let (_, window_sql, _, _, window_rows) = CASES[0];
    let cases: [(&str, &[Route], &[&str]); 2] = [
        // A Projection route, opened once.
        ("SELECT v + w FROM t WHERE a > 2", ALL_ON, &["6", "8", "10"]),
        // The Window route on a serial Apply's inner side, reopened per row.
        (window_sql, WINDOW_STREAM_AGG, window_rows),
    ];
    for (sql, grants, rows) in cases {
        for routed in [true, false] {
            let coll = Arc::new(tidb_execdetails::runtime_stats::RuntimeStatsColl::new(None));
            let ctx = fixture
                .ctx()
                .with_executor_runtime_stats_source(Some(coll.clone()));
            let run = fixture.run_in(sql, if routed { grants } else { OFF }, ctx);
            let (mut got, mut want) = (run.rows.clone(), rows.to_vec());
            got.sort();
            want.sort();
            assert_eq!(got, want, "{sql}");
            let reported: Vec<_> = run
                .table
                .iter()
                .filter_map(|entry| {
                    let id = entry.plan.rsplit_once('_')?.1.parse().ok()?;
                    let boundary = TiForthBoundary::reported(&coll, id)?;
                    Some((entry.plan.clone(), id, boundary))
                })
                .collect();
            if !routed {
                assert!(reported.is_empty(), "{sql}: native {reported:?}");
                continue;
            }
            assert!(
                !reported.is_empty(),
                "{sql}: no route root reported a boundary"
            );
            for (plan, id, boundary) in &reported {
                assert!(
                    boundary.in_ns > 0 && boundary.in_bytes > 0,
                    "{sql}: {plan} {boundary:?}"
                );
                assert!(
                    boundary.out_ns > 0 && boundary.out_bytes > 0,
                    "{sql}: {plan} {boundary:?}"
                );
                let info = coll.root_runtime_info(i64::from(*id)).unwrap_or_default();
                assert_eq!(
                    info.matches("boundary:{in:").count(),
                    1,
                    "{sql}: {plan} {info}"
                );
            }
        }
    }
}

/// With a route receipt recorded, a route's root writes a close record at
/// each Close: the input edges it converted pages in over (`imports`) and
/// whether it delivered pages to its parent (`exports`). A Projection route
/// reads one input and a HashJoin route two, each closed once; a Window on
/// a serial Apply's inner side closes once per outer row. With every node
/// native, none is written.
#[test]
fn route_roots_write_their_close_records() {
    use super::tiforth_routes::capture;
    let fixture = Fixture::new();
    let (_, window_sql, _, _, _) = CASES[0];
    let projection = "SELECT v + w FROM t WHERE a > 2";
    // A HashJoin route sits under a Projection that reorders its columns.
    let hash_join =
        "SELECT /*+ HASH_JOIN(l, r) */ r.id, l.k, l.id FROM lhs l JOIN rhs r ON l.k = r.k";
    // The statement, its routes, the root's operator, its input edges and
    // whether it is reopened.
    let cases: [(&str, &[Route], &str, u64, bool); 3] = [
        (projection, ALL_ON, "Projection", 1, false),
        (hash_join, ALL_ON, "HashJoin", 2, false),
        (window_sql, WINDOW_STREAM_AGG, "Window", 1, true),
    ];
    for (sql, grants, root, imports, reopened) in cases {
        let (native, closes) = capture::closes(|| fixture.run(sql, OFF));
        assert!(closes.is_empty(), "{sql}: native {closes:?}");
        let (run, closes) = capture::closes(|| fixture.run(sql, grants));
        let (mut got, mut want) = (run.rows.clone(), native.rows.clone());
        got.sort();
        want.sort();
        assert_eq!(got, want, "{sql}");
        let id = run
            .table
            .iter()
            .find_map(|entry| {
                let (name, id) = entry.plan.rsplit_once('_')?;
                (name == root).then(|| id.to_owned())
            })
            .unwrap_or_else(|| panic!("{sql}: no {root} in the plan"));
        let at_root: Vec<_> = closes
            .iter()
            .filter(|closed| closed.plan_id == id)
            .collect();
        assert!(
            !at_root.is_empty(),
            "{sql}: {root}_{id} wrote no close record: {closes:?}"
        );
        assert_eq!(at_root.len() > 1, reopened, "{sql}: {closes:?}");
        for closed in at_root {
            assert_eq!(
                (closed.imports, closed.exports),
                (imports, 1),
                "{sql}: {closed:?}"
            );
            assert!(
                closed.import_pages >= imports && closed.export_pages > 0,
                "{sql}: {closed:?}"
            );
            assert!(
                closed.import_ns > 0 && closed.export_ns > 0,
                "{sql}: {closed:?}"
            );
        }
    }
}

/// Prints each probe statement's route table, rows and route events with
/// the routes off and on (evidence for #35; not an assertion).
#[test]
#[ignore = "evidence printer: run with --nocapture"]
fn reopened_routes_probe() {
    let fixture = Fixture::new();
    let parallel = std::env::var("REOPENED_PROBE_PARALLEL").as_deref() == Ok("on");
    let sqls: Vec<String> = std::env::var("REOPENED_PROBE_SQL")
        .map(|sql| sql.split(";;").map(str::to_owned).collect())
        .unwrap_or_else(|_| CASES.iter().map(|case| case.1.to_owned()).collect());
    for sql in sqls {
        println!("==== {sql}");
        let ctx = fixture.apply_ctx(parallel);
        if let Ok(tidb_ast::Stmt::Query(query)) = ctx.parse(&sql) {
            if let tidb_ast::QueryStmt::Select(select) = &*query {
                match crate::explain_select_stmt(
                    select,
                    &fixture.catalog,
                    "test",
                    &ctx,
                    ExplainFormat::Brief,
                ) {
                    Ok((_, plan)) => {
                        for row in plan {
                            println!(
                                "plan| {}",
                                row.iter().map(text).collect::<Vec<_>>().join(" | ")
                            );
                        }
                    }
                    Err(error) => println!("explain error: {error:?}"),
                }
            }
        }
        for (arm, grants) in [("off", OFF), ("wa", WINDOW_STREAM_AGG), ("all", ALL_ON)] {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                fixture.run_apply(&sql, grants, parallel)
            }));
            let Ok(run) = result else {
                println!("[{arm}] panicked");
                continue;
            };
            if arm == "wa" {
                for entry in &run.table {
                    println!(
                        "table| {}{} allowed={:?} open={:?}",
                        "  ".repeat(entry.depth),
                        entry.plan,
                        entry.allowed,
                        entry.edge.open
                    );
                }
            }
            println!("[{arm}] rows={:?}", run.rows);
            for event in run
                .events
                .iter()
                .filter(|event| event.starts_with("TiForth") || event.starts_with("open_plan "))
            {
                println!("[{arm}] event| {event}");
            }
        }
    }
}
