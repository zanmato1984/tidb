//! The routes each node of a SQL statement's executor tree may take (#35):
//! the [`RouteEdge`] its parent built it on and `policy.allows &&
//! edge.admits`, per `build_with_state` entry.
//!
//! PR-A recorded the behavior of the one-shot root tokens. PR-B updates
//! the grants for the one-time edges listed in `child_edge`. The
//! statement-wide, Shuffle, reopened and shared-pool observations also
//! cover the edges where PR-B keeps the existing decisions.
//!
//! Columns, each route set printed `CPSUJWA` (COUNT, PROJECTION,
//! SELECTION, PUSH, HASHJOIN, WINDOW, STREAM_AGG; `.` when absent):
//! - `grants`: the edge-granted routes the parent granted this edge, within
//!   the policy;
//! - `sw`: the statement-wide routes that reach the node through the
//!   statement's switch (not an edge decision), within the policy;
//! - `shuffle`: `1` built below a Shuffle, where no route is taken; `2` a
//!   Shuffle worker's root, where only StreamAgg is (#34);
//! - `allowed`: `policy.allows && edge.admits`;
//! - `open` / `pull`: how the parent opens and pulls the node;
//! - `route`: the node's receipt as built with the switch on (#refine:#153):
//!   `tiforth`, `folded`, `host`, or `native` with its inventory reason and
//!   cause; `/<part>` records follow for a host driver's matching. Nodes a
//!   route built without `build_with_state` follow the case as `+` lines.
use super::tiforth_route_edge::record;
use super::tiforth_routes::{capture, Row};
use super::*;
use tidb_datatype::Datum;

const ALL_ON: &[Route] = &[
    Route::Count,
    Route::Projection,
    Route::Selection,
    Route::Push,
    Route::HashJoin,
    Route::Window,
    Route::StreamAgg,
];

const NO_PUSH: &[Route] = &[
    Route::Count,
    Route::Projection,
    Route::Selection,
    Route::HashJoin,
    Route::Window,
    Route::StreamAgg,
];

const SELECTION_ONLY: &[Route] = &[Route::Selection];

#[derive(Clone, Copy, Default)]
struct Tune {
    v2: bool,
    window_concurrency: usize,
    parallel_apply: bool,
    executor_concurrency: usize,
    tmp_storage_on_oom: bool,
    stream_agg_concurrency: usize,
    /// The plan's cut keeps every HashJoin native.
    native_joins: bool,
}

struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: tidb_store_driver_txn::cluster_storage_test_util::SharedMemStorage,
}

impl Fixture {
    fn new() -> Self {
        let mut catalog = tidb_infoschema_perfschema::mock_catalog();
        for ddl in [
            "CREATE TABLE t (a BIGINT, b BIGINT, v BIGINT, w BIGINT)",
            "CREATE TABLE u (a BIGINT, b BIGINT, v BIGINT, w BIGINT)",
            "CREATE TABLE pk (id BIGINT NOT NULL PRIMARY KEY CLUSTERED, k BIGINT, v BIGINT)",
            "CREATE TABLE ix (a BIGINT, k BIGINT, v BIGINT, KEY ik (k))",
        ] {
            crate::run_create_table_on(ddl, &mut catalog).unwrap();
        }
        Self {
            catalog,
            store: Default::default(),
        }
    }

    fn ctx(&self, tune: Tune) -> crate::StmtContext {
        let memory = tidb_variable::mem_quota::StatementMemory::new(
            1 << 30,
            tidb_vardef::OomAction::Cancel,
            1,
        );
        self.ctx_with(tune, memory)
    }

    fn ctx_with(
        &self,
        tune: Tune,
        memory: tidb_variable::mem_quota::StatementMemory,
    ) -> crate::StmtContext {
        use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = tune.executor_concurrency.max(1) as f64;
        env.session.projection_concurrency = 1.0;
        env.session.use_hash_join_v2 =
            tune.v2 && tidb_executor_join_joinversion::is_hash_join_v2_supported();
        env.session.shuffle_options.window_concurrency = tune.window_concurrency.max(1);
        env.session.shuffle_options.stream_agg_concurrency = tune.stream_agg_concurrency.max(1);
        let blacklist: HashMap<String, u32> = [("gt".to_owned(), 1), ("lt".to_owned(), 1)].into();
        crate::StmtContext::for_query_with_memory(memory)
            .with_optimizer_cost_env(env)
            .with_projection_push_down(false)
            .with_executor_chunk_sizes(32, 32)
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_pushdown_blacklists((blacklist.into(), Default::default()))
            .with_tmp_storage_on_oom(tune.tmp_storage_on_oom)
            .with_parallel_apply(tune.parallel_apply)
            .with_txn_store(Box::new(self.store.clone()))
    }

    /// The per-node route table of `sql`'s executor tree, built (not
    /// opened) with `grants` on, as `query_build_state` reads them, with
    /// each node's receipt.
    fn table(&self, sql: &str, grants: &[Route], tune: Tune) -> Vec<String> {
        let ctx = self.ctx(tune).with_tiforth_enabled(!grants.is_empty());
        let _native = tune
            .native_joins
            .then(super::tiforth_segments::NativeJoins::keep);
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let mut physical = crate::driver::optimize_query_stmt(&query, &self.catalog, "test", &ctx)
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        prepare_execution_plan(&mut physical, &self.catalog, &ctx).unwrap();
        let state = query_build_state_with(&ctx, grants);
        let ((built, entries), mut routes) =
            capture::rows(|| record::entries(|| build_root(&physical, &self.catalog, &ctx, state)));
        drop(built.unwrap_or_else(|e| panic!("{sql}: {e:?}")));
        let mut table: Vec<String> = entries
            .iter()
            .map(|entry| {
                let id = entry.plan.rsplit('_').next().unwrap();
                let mut line = row(entry);
                line.push_str(" route=");
                line.push_str(&take_route(&mut routes, id));
                line
            })
            .collect();
        while let Some(first) = routes.first() {
            let id = first.node.split('/').next().unwrap().to_owned();
            let operator = first.operator.clone();
            table.push(format!(
                "+ {operator}_{id} route={}",
                take_route(&mut routes, &id)
            ));
        }
        table
    }
}

const SHUFFLE_WINDOW: &str = "SELECT a, v, JSON_ARRAYAGG(w) OVER (PARTITION BY a ORDER BY v ROWS BETWEEN 1 FOLLOWING AND 2 FOLLOWING) AS j FROM t ORDER BY v, a";

const HASHJOIN_AGG_CHILDREN: &str = "SELECT /*+ HASH_JOIN(l, r) */ l.a, l.c, r.c FROM (SELECT a, COUNT(v) AS c FROM t GROUP BY a) l JOIN (SELECT a, COUNT(w) AS c FROM u GROUP BY a) r ON l.a = r.a";

const PROBE_SELECTION: &str =
    "SELECT /*+ HASH_JOIN_BUILD(l) */ * FROM t l JOIN (SELECT * FROM u WHERE v > 5) r ON l.a = r.a";

const PROBE_JOIN: &str = "SELECT /*+ HASH_JOIN_BUILD(l) */ * FROM t l JOIN (SELECT /*+ HASH_JOIN(a, b) */ a.a, b.v FROM u a JOIN pk b ON a.b = b.id WHERE a.v > 5 LIMIT 100) x ON l.a = x.a";

const PROBE_TOPN: &str = "SELECT /*+ HASH_JOIN_BUILD(l) */ * FROM t l JOIN (SELECT * FROM u WHERE v > 5 ORDER BY v LIMIT 10) r ON l.a = r.a";

const PROBE_AGG_OVER_JOIN: &str = "SELECT /*+ HASH_JOIN_BUILD(l) */ * FROM t l JOIN (SELECT /*+ HASH_AGG() HASH_JOIN(a, b) */ a.a, COUNT(b.v) AS c FROM u a JOIN pk b ON a.b = b.k GROUP BY a.a) r ON l.a = r.a";

fn cases() -> Vec<(&'static str, &'static str, &'static [Route], Tune)> {
    let v1 = Tune::default();
    let v2 = Tune {
        v2: true,
        ..Tune::default()
    };
    let native_v2 = Tune {
        native_joins: true,
        ..v2
    };
    vec![
        ("scalar_projection_selection", "SELECT v + w FROM t WHERE a > 5", ALL_ON, v1),
        ("scalar_projection_selection_pull", "SELECT v + w FROM t WHERE a > 5", NO_PUSH, v1),
        ("direct_projection_selection", "SELECT w, v FROM t WHERE a > 5", ALL_ON, v1),
        ("selection_only", "SELECT * FROM t WHERE a > 5", SELECTION_ONLY, v1),
        ("limit_selection", "SELECT * FROM t WHERE a > 5 LIMIT 10", ALL_ON, v1),
        ("projection_limit_selection_push", "SELECT v + w FROM t WHERE a > 5 LIMIT 10", ALL_ON, v1),
        ("projection_limit_selection_pull", "SELECT v + w FROM t WHERE a > 5 LIMIT 10", NO_PUSH, v1),
        ("projection_offset_limit_selection", "SELECT v + w FROM t WHERE a > 5 LIMIT 3, 10", ALL_ON, v1),
        ("mapped_projection", "SELECT c, v, c FROM (SELECT v, a < b AS c FROM t WHERE a > 5) s", ALL_ON, v1),
        ("count_projection", "SELECT COUNT(v) FROM t GROUP BY a", ALL_ON, v1),
        ("hash_agg", "SELECT a, COUNT(v) FROM t GROUP BY a", ALL_ON, v1),
        ("stream_agg", "SELECT /*+ STREAM_AGG() */ a, COUNT(v) FROM t GROUP BY a", ALL_ON, v1),
        ("sort_window", "SELECT a, v, ROW_NUMBER() OVER (PARTITION BY a ORDER BY v) AS rn FROM t ORDER BY a, v", ALL_ON, v1),
        ("shuffle_window", SHUFFLE_WINDOW, ALL_ON, Tune { window_concurrency: 2, ..v1 }),
        ("partition_window_declined", SHUFFLE_WINDOW, ALL_ON, Tune { tmp_storage_on_oom: true, ..v1 }),
        ("hashjoin_v1", "SELECT /*+ HASH_JOIN(l, r) */ * FROM t l JOIN u r ON l.a = r.a", ALL_ON, v1),
        ("hashjoin_v2", "SELECT /*+ HASH_JOIN(l, r) */ * FROM t l JOIN u r ON l.a = r.a", ALL_ON, v2),
        ("hashjoin_v1_projected", "SELECT /*+ HASH_JOIN(l, r) */ r.b, l.a FROM t l JOIN u r ON l.a = r.a", ALL_ON, v1),
        ("hashjoin_v2_agg_children", HASHJOIN_AGG_CHILDREN, ALL_ON, v2),
        // A TiForth join reads both children on its lanes, whatever they
        // hold (#refine:#202).
        ("hashjoin_v2_probe_selection", PROBE_SELECTION, ALL_ON, v2),
        ("hashjoin_v2_probe_projection", "SELECT /*+ HASH_JOIN_BUILD(l) */ l.a, r.s FROM t l JOIN (SELECT a, v + w AS s FROM u WHERE v > 5) r ON l.a = r.a", ALL_ON, v2),
        ("hashjoin_v2_probe_join", PROBE_JOIN, ALL_ON, v2),
        ("hashjoin_v2_probe_topn", PROBE_TOPN, ALL_ON, v2),
        // The catalog refuses RAND, whose Projection stays below the HashAgg.
        ("hashjoin_v2_probe_lower_projection", "SELECT /*+ HASH_JOIN_BUILD(l) */ * FROM t l JOIN (SELECT s AS a, COUNT(*) AS c FROM (SELECT v + RAND() AS s FROM u) p GROUP BY s) r ON l.a = r.a", ALL_ON, v2),
        ("hashjoin_v2_probe_agg_over_join", PROBE_AGG_OVER_JOIN, ALL_ON, v2),
        ("hashjoin_v2_probe_index_lookup", "SELECT /*+ HASH_JOIN_BUILD(l) */ * FROM t l JOIN (SELECT * FROM ix USE INDEX (ik) WHERE k > 5) r ON l.a = r.a", ALL_ON, v2),
        // Below a native V2 probe (#34 item 3, PR 2): a probe child that
        // reads only leaf readers takes the edge's routes; one holding a V2
        // HashJoin or a TopN, which submit to the shared pool, stays native.
        // The join's HashAgg child takes its route whatever it reads.
        ("native_hashjoin_v2_probe_selection", PROBE_SELECTION, ALL_ON, native_v2),
        ("native_hashjoin_v2_probe_join", PROBE_JOIN, ALL_ON, native_v2),
        ("native_hashjoin_v2_probe_topn", PROBE_TOPN, ALL_ON, native_v2),
        ("native_hashjoin_v2_probe_agg_over_join", PROBE_AGG_OVER_JOIN, ALL_ON, native_v2),
        ("hashjoin_v1_agg_children", HASHJOIN_AGG_CHILDREN, ALL_ON, v1),
        ("merge_join", "SELECT /*+ MERGE_JOIN(l, r) */ * FROM t l JOIN u r ON l.a = r.a", ALL_ON, v1),
        ("index_join", "SELECT /*+ INL_JOIN(r) */ * FROM t l JOIN pk r ON l.a = r.id", ALL_ON, v1),
        ("apply_serial", "SELECT a, (SELECT /*+ NO_DECORRELATE() */ COUNT(v) FROM u WHERE u.b = t.a) AS c FROM t", ALL_ON, v1),
        // Native: the Window is allowed here, but it sits over a Sort, not an
        // order-keeping TableReader, so the window route's binder declines it.
        ("apply_serial_window_native_over_sort", "SELECT a FROM t WHERE EXISTS (SELECT /*+ NO_DECORRELATE() */ 1 FROM (SELECT b, ROW_NUMBER() OVER (ORDER BY v) AS rn FROM u WHERE u.a = t.a) x WHERE x.rn > 1)", ALL_ON, v1),
        // The Window route is taken on each reopen (tiforth_reopened_route_tests).
        ("apply_serial_window_routed", "SELECT a, (SELECT /*+ NO_DECORRELATE() */ x.id FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM pk) x WHERE x.rn = t.a) AS r FROM t ORDER BY a", ALL_ON, v1),
        ("apply_parallel", "SELECT a, (SELECT /*+ NO_DECORRELATE() */ COUNT(v) FROM u WHERE u.b = t.a) AS c FROM t", ALL_ON, Tune { parallel_apply: true, executor_concurrency: 2, ..v1 }),
        ("partition_window", SHUFFLE_WINDOW, ALL_ON, v1),
        ("union_all", "SELECT * FROM (SELECT a FROM t UNION ALL SELECT b FROM u) x", ALL_ON, v1),
        ("set_operation", "SELECT a FROM t UNION ALL SELECT b FROM u", ALL_ON, v1),
        ("recursive_cte", "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c WHERE n < 5) SELECT * FROM c", ALL_ON, v1),
        ("recursive_cte_over_table", "WITH RECURSIVE c(n, m) AS (SELECT a, v FROM t UNION ALL SELECT c.n + 1, u.v FROM c JOIN u ON c.n = u.a WHERE c.n < 5) SELECT n, COUNT(m) FROM c GROUP BY n", ALL_ON, v1),
        // An uncorrelated CTE read from a recursive part is produced once into
        // shared storage: its subtree opens once.
        ("recursive_cte_outer_window_once", "WITH RECURSIVE w AS (SELECT id, k, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM pk), c(n, r) AS (SELECT 1, 0 UNION ALL SELECT c.n + 1, w.rn FROM c JOIN w ON w.k = c.n WHERE c.n < 5) SELECT n, r FROM c ORDER BY n, r", ALL_ON, v1),
        ("lock", "SELECT v + w FROM t WHERE a > 5 FOR UPDATE", ALL_ON, v1),
        ("topn_expand", "SELECT a, b, COUNT(v) FROM t GROUP BY a, b WITH ROLLUP ORDER BY a LIMIT 3", ALL_ON, v1),
        // A Shuffle's worker roots admit StreamAgg alone (#34); its data
        // source and the nodes below a worker's root admit nothing.
        ("shuffle_stream_agg", "SELECT /*+ STREAM_AGG() */ a, COUNT(v) FROM t GROUP BY a", ALL_ON, Tune { stream_agg_concurrency: 4, ..v1 }),
        // A Limit over a Selection in a data source: PR-B's grants stay off
        // below a Shuffle.
        ("shuffle_stream_agg_source_limit", "SELECT /*+ STREAM_AGG() */ a, COUNT(v) FROM (SELECT * FROM t WHERE a > 5 LIMIT 100) x GROUP BY a", ALL_ON, Tune { stream_agg_concurrency: 4, ..v1 }),
    ]
}

/// The receipt of node `id` (the first one recorded, as nodes reopen in
/// order), followed by its `/<part>` records; `-` when it recorded none.
fn take_route(routes: &mut Vec<Row>, id: &str) -> String {
    let Some(at) = routes.iter().position(|r| r.node == id) else {
        return "-".to_owned();
    };
    let mut text = receipt(&routes.remove(at));
    let prefix = format!("{id}/");
    while let Some(at) = routes.iter().position(|r| r.node.starts_with(&prefix)) {
        let part = routes.remove(at);
        text.push_str(&format!(" {}={}", &part.node[id.len()..], receipt(&part)));
    }
    text
}

fn receipt(row: &Row) -> String {
    match (&row.reason, &row.folded_into) {
        (Some((reason, cause)), _) => format!("native:{reason}:{cause}"),
        (None, Some(owner)) => format!("folded:{owner}"),
        (None, None) => row.engine.to_owned(),
    }
}

fn row(entry: &record::Entry) -> String {
    let edge = entry.edge;
    format!(
        "{}{} grants={:?} sw={:?} shuffle={} allowed={:?} open={:?} pull={:?}",
        "  ".repeat(entry.depth),
        entry.plan,
        edge.grants.intersection(entry.policy),
        edge.statement_wide.intersection(entry.policy),
        u8::from(edge.in_shuffle) + u8::from(edge.shuffle_worker),
        entry.allowed,
        edge.open,
        edge.pull,
    )
}

/// The window switch cannot replace a native Shuffle. Its source stays
/// on the splitter thread for both successful reads and storage errors.
#[test]
fn shuffle_window_keeps_native_reader_rows_and_errors() {
    use tidb_txnkv::{Client, QueryResponseError, QueryResultSubset, Response, TransportRequest};

    #[derive(Debug)]
    struct ReadError;
    impl Client for ReadError {
        fn send(&self, _: &TransportRequest) -> Box<dyn Response + Send> {
            Box::new(ReadError)
        }

        fn is_request_type_supported(&self, _: i64, _: i64) -> bool {
            true
        }
    }

    impl Response for ReadError {
        fn next(&mut self) -> Result<Option<QueryResultSubset>, QueryResponseError> {
            Err(QueryResponseError::Sql {
                code: 1205,
                message: "shuffle reader timeout".into(),
            })
        }

        fn close(&mut self) -> Result<(), QueryResponseError> {
            Ok(())
        }
    }

    let mut fixture = Fixture::new();
    let ctx = fixture.ctx(Tune::default());
    let values = (0..97)
        .map(|i| format!("({},0,{i},{})", i % 5, i * 3))
        .collect::<Vec<_>>()
        .join(",");
    crate::run_insert_on(
        &format!("INSERT INTO t VALUES {values}"),
        &mut fixture.catalog,
        &ctx,
    )
    .unwrap();
    let run = |grants: &[Route], fail_read: bool| {
        let mut ctx = fixture
            .ctx(Tune {
                window_concurrency: 4,
                ..Tune::default()
            })
            .with_tiforth_enabled(!grants.is_empty());
        if fail_read {
            ctx = ctx.with_txn_store(Box::new(
                fixture.store.clone().with_client(Arc::new(ReadError)),
            ));
        }
        let tidb_ast::Stmt::Query(query) = ctx.parse(SHUFFLE_WINDOW).unwrap() else {
            panic!("expected SELECT")
        };
        let mut plan =
            crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx).unwrap();
        prepare_execution_plan(&mut plan, &fixture.catalog, &ctx).unwrap();
        let state = query_build_state_with(&ctx, grants);
        let (built, entries) = record::entries(|| build_root(&plan, &fixture.catalog, &ctx, state));
        let mut executor = built.unwrap();
        let readers: Vec<_> = entries
            .iter()
            .filter(|e| e.plan.starts_with("TableReader_"))
            .collect();
        assert_eq!(readers.len(), 1, "{entries:#?}");
        assert!(readers[0].edge.in_shuffle);
        assert_eq!(readers[0].edge.pull, Pull::Thread);
        assert_eq!(
            entries
                .iter()
                .filter(|e| e.edge.shuffle_worker && e.plan.starts_with("Window_"))
                .count(),
            4
        );
        let (result, events) = crate::host_parity::record_events(|| {
            executor.open().unwrap();
            let mut rows = Vec::new();
            let mut chunk = executor.new_chunk();
            let error = loop {
                if let Err(e) = executor.next(&mut chunk) {
                    break Some(DriverError::from(e).to_mysql_error());
                }
                if chunk.num_rows() == 0 {
                    break None;
                }
                rows.extend(
                    (0..chunk.num_rows())
                        .map(|i| chunk.get_row(i).get_datum_row(executor.ret_field_types())),
                );
            };
            executor.close().unwrap();
            (rows, error)
        });
        drop(executor);
        let memory = ctx.statement_memory();
        memory.finish_statement();
        assert_eq!(memory.bytes_consumed(), 0);
        assert_eq!(
            events
                .iter()
                .filter(|e| e.starts_with("open ") && e.contains("::ShuffleExec"))
                .count(),
            1
        );
        // The root Projection above the outer Sort takes its own route.
        // Nothing inside Shuffle may route.
        let routes: Vec<_> = events
            .iter()
            .filter(|e| e.starts_with("open_plan ") && e.contains("::tiforth_"))
            .collect();
        if !grants.is_empty() {
            assert_eq!(routes.len(), 1, "{events:#?}");
            assert!(
                routes[0].starts_with(&format!("open_plan {} ", plan.id())),
                "{events:#?}"
            );
            assert!(
                routes[0].ends_with("::tiforth_sql_projection::SqlFragment"),
                "{events:#?}"
            );
        } else {
            assert!(routes.is_empty(), "{events:#?}");
        }
        assert!(
            !events
                .iter()
                .any(|e| e.starts_with("TiForth SQL Push group")),
            "{events:#?}"
        );
        result
    };
    let native = run(&[], false);
    assert_eq!(native.0.len(), 97);
    assert_eq!(native.1, None);
    let error = run(&[], true);
    assert!(error.0.is_empty());
    assert_eq!(error.1.as_ref().unwrap().code, 1205);
    assert_eq!(run(ALL_ON, false), native);
    assert_eq!(run(ALL_ON, true), error);
    assert_eq!(run(&[], false), native);
}

#[test]
fn only_a_join_lane_admits_count() {
    let fixture = Fixture::new();
    let ctx = fixture.ctx(Tune::default());
    let tidb_ast::Stmt::Query(query) = ctx.parse(HASHJOIN_AGG_CHILDREN).unwrap() else {
        panic!("expected a query");
    };
    let plan = crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx).unwrap();
    let join = only_child(&plan).unwrap();
    assert!(matches!(join, PhysicalPlan::HashJoin(_)));
    let [left, right] = join.children() else {
        panic!("expected two HashJoin children");
    };
    let incoming = RouteEdge::root();
    let here = incoming.admitted();
    assert!(here.contains(Route::Count));

    for (index, agg) in [left, right].into_iter().enumerate() {
        assert!(matches!(agg, PhysicalPlan::HashAgg(_)));
        let reader = only_child(agg).unwrap();
        assert!(matches!(reader, PhysicalPlan::TableReader(_)));
        // A TiForth join reads any child on its lane; a route's own reader
        // stays the host's.
        for (parent, child, role, admits) in [
            (agg, reader, Role::RouteReader, false),
            (join, agg, Role::HashJoinRoute { index }, true),
        ] {
            let edge = child_edge(parent, child, role, incoming, here);
            assert_eq!(edge.pull, Pull::Lane, "{role:?}");
            assert_eq!(
                edge.admitted().contains(Route::Count),
                admits,
                "{role:?} admits COUNT"
            );
        }
    }
}

#[test]
fn route_table() {
    let fixture = Fixture::new();
    let mut actual = String::new();
    for (name, sql, grants, tune) in cases() {
        actual.push_str(&format!("== {name}\n"));
        for row in fixture.table(sql, grants, tune) {
            actual.push_str(&row);
            actual.push('\n');
        }
    }
    // Every native node names the check that decided it (#refine:#153).
    assert!(!actual.contains(":unrecorded"), "{actual}");
    let actual: Vec<_> = actual.lines().collect();
    let expected: Vec<_> = EXPECTED.lines().collect();
    assert_eq!(actual, expected);
}

/// The receipt cause each declining check records (#refine:#153), for the
/// checks a statement reaches that `route_table` does not show.
#[test]
fn route_causes() {
    let v1 = Tune::default();
    let hash_join = "SELECT /*+ HASH_JOIN(l, r) */ * FROM t l JOIN u r ON l.a = r.a";
    let locked = format!("{hash_join} FOR UPDATE");
    let cases: &[(&str, &[Route], Tune, &[(&str, &str)])] = &[
        // The lock narrows neither the policy (#refine:#154) nor the plan's
        // cut, which needs no grant of the SelectLock parent's edge.
        (&locked, ALL_ON, v1, &[("HashJoin_", "tiforth")]),
        (
            "SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS r FROM pk",
            SELECTION_ONLY,
            v1,
            &[("Window_", "native:R55:policy.test_restriction")],
        ),
        (
            "SELECT id, LEAD(k) OVER (ORDER BY id) AS n FROM pk",
            ALL_ON,
            v1,
            &[("Window_", "native:R46:window.function_signature")],
        ),
        (
            "SELECT /*+ MERGE_JOIN(l, r) */ * FROM t l JOIN u r ON l.a = r.a",
            ALL_ON,
            v1,
            &[("MergeJoin_", "native:R52:merge_join.no_route")],
        ),
        (
            "SELECT * FROM t ORDER BY v LIMIT 3",
            ALL_ON,
            v1,
            &[("TopN_", "native:R44:top_n.no_route")],
        ),
        (
            "SELECT a, v, ROW_NUMBER() OVER (PARTITION BY a ORDER BY v) AS rn FROM t ORDER BY a, v",
            ALL_ON,
            v1,
            &[("Window_", "native:R45:window.source")],
        ),
        (
            "SELECT a FROM t UNION ALL SELECT b FROM u",
            ALL_ON,
            v1,
            &[("Union", "native:R52:union.no_route")],
        ),
    ];
    let fixture = Fixture::new();
    for (sql, grants, tune, expected) in cases {
        let table = fixture.table(sql, grants, *tune);
        for (plan, route) in *expected {
            let found = table.iter().any(|line| {
                line.trim_start().trim_start_matches("+ ").starts_with(plan)
                    && line.contains(&format!(" route={route}"))
            });
            assert!(
                found,
                "{sql}: no {plan} with route={route} in\n{}",
                table.join("\n")
            );
        }
        assert!(
            !table.iter().any(|line| line.contains(":unrecorded")),
            "{sql}:\n{}",
            table.join("\n")
        );
    }
}

/// The HashAgg route reads any child: the child is built on the HashAgg's
/// own edge, which grants the edge routes (R11), and the typed binding
/// reads its chunks (#refine:#155).
#[test]
fn hash_agg_reads_any_child() {
    let v1 = Tune::default();
    let cases: &[(&str, &[(&str, &str)])] = &[
        // An expression key computed by a Projection child.
        ("SELECT a * a AS p, COUNT(v) FROM t GROUP BY a * a", &[("HashAgg_", "tiforth")]),
        // A UNION ALL child.
        (
            "SELECT x.a, COUNT(x.v) FROM (SELECT a, v FROM t UNION ALL SELECT a, v FROM u) x GROUP BY x.a",
            &[("HashAgg_", "tiforth")],
        ),
        // An index lookup child.
        ("SELECT /*+ USE_INDEX(ix, ik) */ k, COUNT(v) FROM ix WHERE k > 3 GROUP BY k", &[("HashAgg_", "tiforth")]),
        // A reader over an integer primary-key handle.
        ("SELECT k, COUNT(v) FROM pk GROUP BY k", &[("HashAgg_", "tiforth")]),
    ];
    let fixture = Fixture::new();
    for (sql, expected) in cases {
        let table = fixture.table(sql, ALL_ON, v1);
        for (plan, route) in *expected {
            assert!(
                table.iter().any(|line| runs_as(&table, line, plan, route)),
                "{sql}: no {plan} with route={route} in\n{}",
                table.join("\n")
            );
        }
        assert!(
            !table.iter().any(|line| line.contains(":unrecorded")),
            "{sql}:\n{}",
            table.join("\n")
        );
        assert!(
            !table
                .iter()
                .any(|line| line.contains(":R32:") || line.contains(":R33:")),
            "{sql}: a HashAgg source gate remains:\n{}",
            table.join("\n")
        );
    }
}

/// Whether `line` is a `plan` node of `route`, itself or as a member of the
/// segment of a node of `route`.
fn runs_as(table: &[String], line: &str, plan: &str, route: &str) -> bool {
    let node = |line: &str| line.trim_start().trim_start_matches("+ ").to_owned();
    let of = |line: &str| {
        let (_, route) = line.split_once(" route=")?;
        route.split_whitespace().next().map(str::to_owned)
    };
    if !node(line).starts_with(plan) {
        return false;
    }
    let taken = of(line);
    let root = taken
        .as_deref()
        .and_then(|taken| taken.strip_prefix("folded:"));
    match root {
        Some(root) => table.iter().any(|line| {
            node(line)
                .split_whitespace()
                .next()
                .is_some_and(|name| name.ends_with(&format!("_{root}")))
                && of(line).as_deref() == Some(route)
        }),
        None => taken.as_deref() == Some(route),
    }
}

const EXPECTED: &str = "\
== scalar_projection_selection
Projection_4 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  TableReader_6 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
+ Selection_7 route=folded:4
== scalar_projection_selection_pull
Projection_4 grants=CPS.J.. sw=.....WA shuffle=0 allowed=CPS.JWA open=Once pull=Caller route=tiforth
  TableReader_6 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
+ Selection_7 route=folded:4
== direct_projection_selection
Projection_4 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  TableReader_6 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
+ Selection_7 route=folded:4
== selection_only
Selection_7 grants=..S.... sw=....... shuffle=0 allowed=..S.... open=Once pull=Caller route=tiforth
  TableReader_6 grants=....... sw=....... shuffle=0 allowed=....... open=Once pull=Caller route=host
== limit_selection
Limit_8 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  TableReader_12 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
+ Selection_13 route=folded:8
== projection_limit_selection_push
Projection_7 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  TableReader_12 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
+ Limit_8 route=folded:7
+ Selection_13 route=folded:7
== projection_limit_selection_pull
Projection_7 grants=CPS.J.. sw=.....WA shuffle=0 allowed=CPS.JWA open=Once pull=Caller route=tiforth
  TableReader_12 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
+ Limit_8 route=folded:7
+ Selection_13 route=folded:7
== projection_offset_limit_selection
Projection_7 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  TableReader_12 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
+ Limit_8 route=folded:7
+ Selection_13 route=folded:7
== mapped_projection
Projection_5 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  TableReader_7 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
+ Selection_8 route=folded:5
== count_projection
HashAgg_9 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  TableReader_10 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Lane route=host
== hash_agg
Projection_4 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  TableReader_10 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Lane route=host
+ HashAgg_9 route=folded:4
== stream_agg
Projection_4 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  StreamAgg_10 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=tiforth
    Sort_16 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=native:R44:sort.no_route
      TableReader_15 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host
== sort_window
Window_15 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=native:R45:window.source
  Sort_13 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R44:sort.no_route
    TableReader_12 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host
== shuffle_window
Projection_8 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  Sort_9 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R44:sort.no_route
    Shuffle_15 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=native:R44:shuffle.no_route
      TableReader_13 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Thread route=host
      Window_11 grants=....... sw=.....WA shuffle=2 allowed=......A open=Once pull=Thread route=native:R12:edge.shuffle
        Sort_14 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=native:R44:sort.no_route
          ShuffleReceiver_16 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=host
      Window_11 grants=....... sw=.....WA shuffle=2 allowed=......A open=Once pull=Thread route=native:R12:edge.shuffle
        Sort_14 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=native:R44:sort.no_route
          ShuffleReceiver_16 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=host
== partition_window_declined
Projection_8 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  Sort_9 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R44:sort.no_route
    Window_11 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=native:R16:budget.no_serial_budget
      Sort_14 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R44:sort.no_route
        TableReader_13 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host
== hashjoin_v1
HashJoin_9 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  TableReader_13 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
  TableReader_16 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
== hashjoin_v2
HashJoin_9 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  TableReader_13 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
  TableReader_16 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
== hashjoin_v1_projected
Projection_8 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  HashJoin_10 grants=C...J.. sw=.....WA shuffle=0 allowed=C...JWA open=Once pull=Caller route=tiforth
    TableReader_13 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
    TableReader_16 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
== hashjoin_v2_agg_children
Projection_14 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  HashJoin_15 grants=C...J.. sw=.....WA shuffle=0 allowed=C...JWA open=Once pull=Caller route=tiforth
    HashAgg_22 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=tiforth
      TableReader_23 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Lane route=host
    HashAgg_32 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=tiforth
      TableReader_33 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Lane route=host
== hashjoin_v2_probe_selection
Projection_13 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  HashJoin_14 grants=C...J.. sw=.....WA shuffle=0 allowed=C...JWA open=Once pull=Caller route=tiforth
    Selection_18 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=tiforth
      TableReader_17 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
    TableReader_21 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
== hashjoin_v2_probe_projection
Projection_12 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  HashJoin_13 grants=C...J.. sw=.....WA shuffle=0 allowed=C...JWA open=Once pull=Caller route=tiforth
    Projection_14 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=tiforth
      TableReader_17 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
    TableReader_21 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
+ Selection_18 route=folded:14
== hashjoin_v2_probe_join
HashJoin_22 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  TableReader_25 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
  Selection_26 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=tiforth
    HashJoin_31 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
      Selection_41 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=tiforth
        TableReader_40 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
      TableReader_43 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
+ Limit_29 route=folded:26
== hashjoin_v2_probe_topn
Projection_16 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  HashJoin_17 grants=C...J.. sw=.....WA shuffle=0 allowed=C...JWA open=Once pull=Caller route=tiforth
    Selection_18 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=tiforth
      TopN_19 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R44:top_n.no_route
        Selection_29 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
          TableReader_28 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
    TableReader_35 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
== hashjoin_v2_probe_lower_projection
Projection_14 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  HashJoin_15 grants=C...J.. sw=.....WA shuffle=0 allowed=C...JWA open=Once pull=Caller route=tiforth
    HashAgg_16 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=tiforth
      Projection_26 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Thread route=native:R26:projection.catalog:rand
        TableReader_20 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
    Projection_23 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=tiforth
      TableReader_25 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
== hashjoin_v2_probe_agg_over_join
Projection_17 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  HashJoin_18 grants=C...J.. sw=.....WA shuffle=0 allowed=C...JWA open=Once pull=Caller route=tiforth
    TableReader_21 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
    HashAgg_24 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=tiforth
      HashJoin_26 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Thread route=tiforth
        TableReader_29 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
        TableReader_32 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
== hashjoin_v2_probe_index_lookup
Projection_13 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  HashJoin_14 grants=C...J.. sw=.....WA shuffle=0 allowed=C...JWA open=Once pull=Caller route=tiforth
    IndexLookUp_18 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
    TableReader_21 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
== native_hashjoin_v2_probe_selection
Projection_13 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  HashJoin_14 grants=C...J.. sw=.....WA shuffle=0 allowed=C...JWA open=Once pull=Caller route=native:R55:policy.test_restriction
    Selection_18 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Pool route=tiforth
      TableReader_17 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
    TableReader_21 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
== native_hashjoin_v2_probe_join
HashJoin_22 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=native:R55:policy.test_restriction
  TableReader_25 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
  Selection_26 grants=C...... sw=.....WA shuffle=0 allowed=C....WA open=Once pull=Pool route=native:R12:edge.shared_pool
    Limit_29 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R12:edge.shared_pool
      HashJoin_31 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R12:edge.shared_pool
        Selection_41 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Lane route=native:R12:edge.shared_pool
          TableReader_40 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
        TableReader_43 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Pool route=host
== native_hashjoin_v2_probe_topn
Projection_16 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  HashJoin_17 grants=C...J.. sw=.....WA shuffle=0 allowed=C...JWA open=Once pull=Caller route=native:R55:policy.test_restriction
    Selection_18 grants=C...... sw=.....WA shuffle=0 allowed=C....WA open=Once pull=Pool route=native:R12:edge.shared_pool
      TopN_19 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R44:top_n.no_route
        Selection_29 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R12:edge.shared_pool
          TableReader_28 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
    TableReader_35 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
== native_hashjoin_v2_probe_agg_over_join
Projection_17 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  HashJoin_18 grants=C...J.. sw=.....WA shuffle=0 allowed=C...JWA open=Once pull=Caller route=native:R55:policy.test_restriction
    TableReader_21 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
    HashAgg_24 grants=C...... sw=.....WA shuffle=0 allowed=C....WA open=Once pull=Pool route=tiforth
      HashJoin_26 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Thread route=native:R12:edge.shared_pool
        TableReader_29 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Lane route=host
        TableReader_32 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Pool route=host
== hashjoin_v1_agg_children
Projection_14 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  HashJoin_15 grants=C...J.. sw=.....WA shuffle=0 allowed=C...JWA open=Once pull=Caller route=tiforth
    HashAgg_22 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=tiforth
      TableReader_23 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Lane route=host
    HashAgg_32 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=tiforth
      TableReader_33 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Lane route=host
== merge_join
MergeJoin_11 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=native:R52:merge_join.no_route
  Sort_15 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R44:sort.no_route
    TableReader_14 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host
  Sort_19 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R44:sort.no_route
    TableReader_18 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host
== index_join
IndexJoin_11 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host /match=native:R14:index_join.match
  TableReader_25 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Lane route=host
  TableReader_27 grants=.PS.... sw=.....WA shuffle=0 allowed=.PS..WA open=Reopened pull=Lane route=-
== apply_serial
Apply_12 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host /match=native:R13:apply.match
  TableReader_14 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host
  MaxOneRow_15 grants=CPS.J.. sw=.....WA shuffle=0 allowed=CPS.JWA open=Reopened pull=Caller route=native:R52:max_one_row.no_route
    StreamAgg_30 grants=CPS.J.. sw=.....WA shuffle=0 allowed=CPS.JWA open=Reopened pull=Caller route=tiforth
      TableReader_31 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=host
== apply_serial_window_native_over_sort
Apply_17 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host /match=native:R13:apply.match
  TableReader_19 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host
  Limit_22 grants=CPS.J.. sw=.....WA shuffle=0 allowed=CPS.JWA open=Reopened pull=Caller route=tiforth
    Window_24 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R45:window.source
      Sort_28 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R44:sort.no_route
        TableReader_27 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=host
+ Selection_23 route=folded:22
== apply_serial_window_routed
Sort_19 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=native:R44:sort.no_route
  Projection_21 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
    Apply_23 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host /match=native:R13:apply.match
      TableReader_25 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host
      MaxOneRow_26 grants=CPS.J.. sw=.....WA shuffle=0 allowed=CPS.JWA open=Reopened pull=Caller route=native:R52:max_one_row.no_route
        Selection_27 grants=CPS.J.. sw=.....WA shuffle=0 allowed=CPS.JWA open=Reopened pull=Caller route=tiforth
          Window_28 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=tiforth
            TableReader_30 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=host
== apply_parallel
Apply_12 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host /match=native:R13:apply.match
  TableReader_14 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Thread route=host
  MaxOneRow_15 grants=CPS.J.. sw=.....WA shuffle=0 allowed=CPS.JWA open=Reopened pull=Caller route=native:R52:max_one_row.no_route
    StreamAgg_30 grants=CPS.J.. sw=.....WA shuffle=0 allowed=CPS.JWA open=Reopened pull=Caller route=tiforth
      TableReader_31 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=host
  MaxOneRow_15 grants=CPS.J.. sw=......A shuffle=0 allowed=CPS.J.A open=Reopened pull=Thread route=native:R52:max_one_row.no_route
    StreamAgg_30 grants=CPS.J.. sw=......A shuffle=0 allowed=CPS.J.A open=Reopened pull=Caller route=tiforth
      TableReader_31 grants=....... sw=......A shuffle=0 allowed=......A open=Reopened pull=Caller route=host
  MaxOneRow_15 grants=CPS.J.. sw=......A shuffle=0 allowed=CPS.J.A open=Reopened pull=Thread route=native:R52:max_one_row.no_route
    StreamAgg_30 grants=CPS.J.. sw=......A shuffle=0 allowed=CPS.J.A open=Reopened pull=Caller route=tiforth
      TableReader_31 grants=....... sw=......A shuffle=0 allowed=......A open=Reopened pull=Caller route=host
== partition_window
Projection_8 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  Sort_9 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R44:sort.no_route
    Window_11 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
      TableReader_13 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Lane route=host
+ Sort_14 route=folded:11
== union_all
Union_10 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=native:R52:union.no_route
  TableReader_14 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Thread route=host
  TableReader_17 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Thread route=host
== set_operation
Union_8 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=native:R52:union.no_route
  TableReader_12 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Thread route=host
  TableReader_15 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Thread route=host
== recursive_cte
CTEFullScan_17 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host
  Projection_11 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=tiforth
    TableDual_12 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
  Projection_13 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R26:projection.catalog:castintasint
    Selection_14 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R15:selection.recursive_composition
      CTETable_15 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=host
== recursive_cte_over_table
Projection_46 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  CTEFullScan_50 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Thread route=host
    TableReader_17 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
    Projection_22 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R13:edge.reopened
      Projection_23 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R13:edge.reopened
        HashJoin_25 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R13:edge.reopened
          Selection_41 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R13:edge.reopened
            TableReader_40 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=host
          Selection_44 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R13:edge.reopened
            CTETable_45 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=host
+ HashAgg_49 route=folded:46
== recursive_cte_outer_window_once
Sort_58 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=native:R44:sort.no_route
  CTEFullScan_61 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=host
    Projection_20 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=tiforth
      TableDual_21 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
    Projection_34 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R13:edge.reopened
      HashJoin_37 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R13:edge.reopened
        Selection_50 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R13:edge.reopened
          CTETable_51 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=host
        Selection_56 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=native:R13:edge.reopened
          CTEFullScan_57 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Reopened pull=Caller route=host
            Window_25 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=tiforth
              TableReader_27 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
== lock
Projection_5 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  SelectLock_6 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
    Selection_9 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=tiforth
      TableReader_8 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
== topn_expand
Projection_10 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  TopN_13 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R44:top_n.no_route
    HashAgg_20 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
      Expand_25 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Thread route=native:R52:expand.no_route
        Projection_27 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=tiforth
          TableReader_29 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=host
== shuffle_stream_agg
Projection_4 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  Shuffle_17 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R44:shuffle.no_route
    TableReader_15 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Thread route=host
    StreamAgg_10 grants=....... sw=.....WA shuffle=2 allowed=......A open=Once pull=Thread route=tiforth
      Sort_16 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=native:R44:sort.no_route
        ShuffleReceiver_18 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=host
    StreamAgg_10 grants=....... sw=.....WA shuffle=2 allowed=......A open=Once pull=Thread route=tiforth
      Sort_16 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=native:R44:sort.no_route
        ShuffleReceiver_18 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=host
    StreamAgg_10 grants=....... sw=.....WA shuffle=2 allowed=......A open=Once pull=Thread route=tiforth
      Sort_16 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=native:R44:sort.no_route
        ShuffleReceiver_18 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=host
    StreamAgg_10 grants=....... sw=.....WA shuffle=2 allowed=......A open=Once pull=Thread route=tiforth
      Sort_16 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=native:R44:sort.no_route
        ShuffleReceiver_18 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=host
== shuffle_stream_agg_source_limit
Projection_9 grants=CPSUJ.. sw=.....WA shuffle=0 allowed=CPSUJWA open=Once pull=Caller route=tiforth
  Shuffle_27 grants=....... sw=.....WA shuffle=0 allowed=.....WA open=Once pull=Caller route=native:R44:shuffle.no_route
    Limit_16 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Thread route=native:R12:edge.shuffle
      Selection_21 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=native:R12:edge.shuffle
        TableReader_20 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=host
    StreamAgg_15 grants=....... sw=.....WA shuffle=2 allowed=......A open=Once pull=Thread route=tiforth
      Sort_22 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=native:R44:sort.no_route
        ShuffleReceiver_28 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=host
    StreamAgg_15 grants=....... sw=.....WA shuffle=2 allowed=......A open=Once pull=Thread route=tiforth
      Sort_22 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=native:R44:sort.no_route
        ShuffleReceiver_28 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=host
    StreamAgg_15 grants=....... sw=.....WA shuffle=2 allowed=......A open=Once pull=Thread route=tiforth
      Sort_22 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=native:R44:sort.no_route
        ShuffleReceiver_28 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=host
    StreamAgg_15 grants=....... sw=.....WA shuffle=2 allowed=......A open=Once pull=Thread route=tiforth
      Sort_22 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=native:R44:sort.no_route
        ShuffleReceiver_28 grants=....... sw=.....WA shuffle=1 allowed=....... open=Once pull=Caller route=host
";

#[test]
fn query_policy_reads_only_the_statement_switch() {
    let policy = RoutePolicy::for_statement(true);
    assert_eq!(format!("{:?}", policy.routes()), "CPSUJWA");
    let native = RoutePolicy::for_statement(false);
    assert_eq!(native.routes(), RouteSet::EMPTY);
}

/// A set operation, a locking read and a prepared execution take the
/// routes any query does (#refine:#154): their nodes record no statement
/// policy reason.
#[test]
fn statement_kind_lock_and_prepared_execution_do_not_narrow_routes() {
    let fixture = Fixture::new();
    let v1 = Tune::default();
    for sql in [
        "SELECT a FROM t UNION ALL SELECT b FROM u",
        "SELECT /*+ HASH_JOIN(l, r) */ * FROM t l JOIN u r ON l.a = r.a FOR UPDATE",
        "SELECT /*+ HASH_JOIN(l, r) */ * FROM t l JOIN u r ON l.a = r.a LOCK IN SHARE MODE",
        "SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS r FROM pk FOR UPDATE",
    ] {
        let table = fixture.table(sql, ALL_ON, v1);
        assert!(
            !table.iter().any(|line| line.contains(":policy.")),
            "{sql}:\n{}",
            table.join("\n")
        );
    }
    // The switch is set here, not read from TIDB_TIFORTH_ENABLED, so the
    // assertion holds with either setting of the process.
    let session = crate::SessionMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 44);
    session.set_tiforth_enabled(true);
    let ctx = crate::StmtContext::for_query_with_memory(session.statement())
        .with_prepared_params(vec![].into());
    assert!(ctx.is_prepared_execution());
    assert_eq!(
        format!("{:?}", query_build_state(&ctx).route_policy.routes()),
        "CPSUJWA"
    );
}

#[test]
fn dml_source_policy_takes_only_projection_and_selection() {
    let policy = RoutePolicy::for_dml_source(true);
    assert_eq!(format!("{:?}", policy.routes()), ".PS....");
    assert_eq!(RoutePolicy::for_dml_source(false).routes(), RouteSet::EMPTY);
}

/// Settings TiForth cannot evaluate under keep every node native, each with
/// its cause: the statement runs as it does without TiForth.
#[test]
fn invalid_statement_settings_keep_every_node_native() {
    const PROJECTION: (&str, &str, &str) = ("Projection", "R18", "projection.statement_settings");
    const SELECTION: (&str, &str, &str) = ("Selection", "R19", "selection.statement_settings");
    let fixture = Fixture::new();
    for (sql, expected) in [
        ("SELECT a + 1 FROM t", vec![PROJECTION]),
        ("SELECT * FROM t WHERE a > 5", vec![SELECTION]),
        (
            "SELECT v + w FROM t WHERE a > 5",
            vec![PROJECTION, SELECTION],
        ),
    ] {
        let ctx = fixture
            .ctx(Tune::default())
            .with_week_and_division_scale(-1, 4)
            .with_tiforth_enabled(true);
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let mut plan =
            crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx).unwrap();
        prepare_execution_plan(&mut plan, &fixture.catalog, &ctx).unwrap();
        let state = query_build_state_with(&ctx, ALL_ON);
        let (built, routes) = capture::rows(|| build_root(&plan, &fixture.catalog, &ctx, state));
        drop(built.unwrap_or_else(|e| panic!("{sql}: {e:?}")));
        let mut native: Vec<_> = routes
            .iter()
            .filter_map(|row| {
                let (reason, cause) = row.reason.as_ref()?;
                Some((row.operator.as_str(), *reason, cause.as_ref()))
            })
            .collect();
        native.sort();
        assert_eq!(native, expected, "{sql}");
    }
}

#[test]
fn the_host_switch_is_independent_across_sessions_and_stable_within_a_statement() {
    let a = crate::SessionMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 42);
    let b = crate::SessionMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 43);
    a.set_tiforth_enabled(true);
    b.set_tiforth_enabled(false);
    let on = crate::StmtContext::for_query_with_memory(a.statement());
    let off = crate::StmtContext::for_query_with_memory(b.statement());
    a.set_tiforth_enabled(false);
    b.set_tiforth_enabled(true);
    assert!(query_build_state(&on).route_policy.enabled);
    assert!(!query_build_state(&off).route_policy.enabled);
    assert!(!a.statement().tiforth_enabled());
    assert!(b.statement().tiforth_enabled());
    assert!(on
        .with_mem_quota(4096, tidb_vardef::OomAction::Cancel)
        .statement_memory()
        .tiforth_enabled());
}

#[test]
fn concurrent_projection_builds_share_the_native_registry() {
    const WORKERS: usize = 5;
    let start = std::sync::Barrier::new(WORKERS);
    std::thread::scope(|scope| {
        for _ in 0..WORKERS {
            scope.spawn(|| {
                start.wait();
                let fixture = Fixture::new();
                let ctx = fixture.ctx(Tune::default()).with_tiforth_enabled(true);
                let tidb_ast::Stmt::Query(query) = ctx.parse("SELECT a + 1 FROM t").unwrap() else {
                    unreachable!()
                };
                let mut plan =
                    crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx)
                        .unwrap();
                prepare_execution_plan(&mut plan, &fixture.catalog, &ctx).unwrap();
                let state = query_build_state_with(&ctx, ALL_ON);
                let mut executor = build_root(&plan, &fixture.catalog, &ctx, state).unwrap();
                let ((), events) = crate::host_parity::record_events(|| {
                    executor.open().unwrap();
                    executor.close().unwrap();
                });
                assert!(
                    events.iter().any(|line| line.starts_with("open_plan ")
                        && line.contains("::tiforth_sql_projection::")),
                    "{events:?}"
                );
            });
        }
    });
}

/// The switch is per statement, while a prepared plan is cached by whichever
/// switch executes it first. A node with TiForth off plans no call as it
/// optimizes, so a statement with TiForth on that reuses such a plan plans the
/// calls when it binds them and takes the route. A statement with TiForth
/// off runs a plan cached with it on without touching TiForth. The rows
/// agree throughout.
#[test]
fn a_cached_prepared_plan_follows_each_executions_switch() {
    // `>=` reaches the reader (the fixture keeps `>` and `<` in TiDB).
    const SQL: &str = "SELECT a + 1, b * 2 FROM t WHERE b >= ?";
    let mut fixture = Fixture::new();
    let session = crate::SessionMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 44);
    let ctx = fixture.ctx_with(Tune::default(), session.statement());
    let rows = "INSERT INTO t VALUES (1, 1, 0, 0), (2, 2, 0, 0), (3, 3, 0, 0)";
    crate::run_insert_on(rows, &mut fixture.catalog, &ctx).unwrap();
    ctx.statement_memory().finish_statement();
    let environment = crate::PreparedPlanCacheEnvironment::default();
    let stmt = tidb_parser::parse(SQL).unwrap();
    let execute = |cache: &crate::SessionPlanCache,
                   plan: &Arc<crate::PreparedSelectPlan>,
                   on: bool,
                   hit: bool| {
        session.set_tiforth_enabled(on);
        let ctx = fixture.ctx_with(Tune::default(), session.statement());
        let execution = plan
            .bind(
                cache,
                &[Datum::Int(2)],
                &fixture.catalog,
                "test",
                &ctx,
                &environment,
            )
            .unwrap();
        assert_eq!(execution.cache_hit(), hit, "switch on: {on}");
        let ((meta, events), routes) = capture::rows(|| {
            crate::host_parity::record_events(|| {
                crate::run_prepared_select_for_test(&execution, &fixture.catalog, "test", &ctx)
                    .unwrap()
            })
        });
        ctx.statement_memory().finish_statement();
        let receipts: Vec<_> = routes.iter().map(receipt).collect();
        let tiforth = routes.iter().any(|row| row.engine == "tiforth");
        let opened = events.iter().any(|line| line.contains("::tiforth_sql_"));
        assert_eq!(
            (tiforth, opened),
            (on, on),
            "switch on: {on}, routes: {receipts:?}, events: {events:?}"
        );
        if !on {
            let switch_off = |row: &Row| {
                row.reason
                    .as_ref()
                    .is_none_or(|(reason, _)| *reason == "switch_off")
            };
            assert!(routes.iter().all(switch_off), "{receipts:?}");
        }
        meta.1
    };
    let expected = vec![
        vec![Datum::Int(3), Datum::Int(4)],
        vec![Datum::Int(4), Datum::Int(6)],
    ];
    let prepare = || {
        let plan = crate::build_prepared_select_plan(&stmt, 1, &fixture.catalog, "test", &ctx);
        Arc::new(plan.unwrap())
    };

    // Cached by a node with TiForth off, reused with it on.
    let (cache, plan) = (crate::SessionPlanCache::default(), prepare());
    let off = tidb_expr::tiforth_binding::build_unplanned(|| execute(&cache, &plan, false, false));
    assert_eq!(off, expected);
    assert_eq!(execute(&cache, &plan, true, true), expected);

    // Cached with TiForth on, reused with it off.
    let (cache, plan) = (crate::SessionPlanCache::default(), prepare());
    assert_eq!(execute(&cache, &plan, true, false), expected);
    assert_eq!(execute(&cache, &plan, false, true), expected);
}

/// One prepared statement whose HashAgg reads a parameter as a COUNT
/// argument, grouped by a key a parameter computes, executed with other
/// values each time (#refine:#189 D1): each execution's rows are those of
/// the switch-off run with its values. The cached plan keeps no aggregate
/// binding of an earlier execution's value (`PlannedAggregate::per_execution`),
/// and the key's Projection reads its parameter as a runtime input.
#[test]
fn a_cached_hash_agg_reads_each_executions_parameters() {
    const SQL: &str = "SELECT k, COUNT(?) FROM (SELECT b + ? AS k FROM t) s GROUP BY k ORDER BY k";
    let mut fixture = Fixture::new();
    let session = crate::SessionMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 45);
    let ctx = fixture.ctx_with(Tune::default(), session.statement());
    let rows = "INSERT INTO t VALUES (1, 1, 0, 0), (2, 1, 0, 0), (3, 2, 0, 0)";
    crate::run_insert_on(rows, &mut fixture.catalog, &ctx).unwrap();
    ctx.statement_memory().finish_statement();
    let environment = crate::PreparedPlanCacheEnvironment::default();
    let stmt = tidb_parser::parse(SQL).unwrap();
    let prepare = || {
        let plan = crate::build_prepared_select_plan(&stmt, 2, &fixture.catalog, "test", &ctx);
        Arc::new(plan.unwrap())
    };
    // The rows of one execution with `values`, the switch `on`; whether the
    // plan came from the cache; whether TiForth ran the HashAgg.
    let execute = |cache: &crate::SessionPlanCache,
                   plan: &Arc<crate::PreparedSelectPlan>,
                   values: &[Datum],
                   on: bool| {
        session.set_tiforth_enabled(on);
        let ctx = fixture.ctx_with(Tune::default(), session.statement());
        let execution = plan
            .bind(cache, values, &fixture.catalog, "test", &ctx, &environment)
            .unwrap();
        let (meta, routes) = capture::rows(|| {
            crate::run_prepared_select_for_test(&execution, &fixture.catalog, "test", &ctx).unwrap()
        });
        ctx.statement_memory().finish_statement();
        let aggregated = routes
            .iter()
            .any(|row| row.operator == "HashAgg" && row.engine == "tiforth");
        (meta.1, execution.cache_hit(), aggregated)
    };
    let (on_cache, on_plan) = (crate::SessionPlanCache::default(), prepare());
    let (off_cache, off_plan) = (crate::SessionPlanCache::default(), prepare());
    for (round, values) in [
        vec![Datum::Int(7), Datum::Int(0)],
        vec![Datum::Int(8), Datum::Int(10)],
        vec![Datum::Null, Datum::Int(20)],
    ]
    .iter()
    .enumerate()
    {
        let (off, ..) = tidb_expr::tiforth_binding::build_unplanned(|| {
            execute(&off_cache, &off_plan, values, false)
        });
        let (on, hit, aggregated) = execute(&on_cache, &on_plan, values, true);
        assert_eq!(on, off, "execution {round} with {values:?}");
        assert!(aggregated, "execution {round}: TiForth ran no HashAgg");
        if round == 1 {
            assert!(hit, "the second execution reuses the cached plan");
        }
    }
    // The switch-off rows of the last execution: a NULL COUNT argument counts
    // nothing, and each key is the offset one.
    let (last, ..) = execute(&off_cache, &off_plan, &[Datum::Null, Datum::Int(20)], false);
    assert_eq!(
        last,
        vec![
            vec![Datum::Int(21), Datum::Int(0)],
            vec![Datum::Int(22), Datum::Int(0)],
        ]
    );
}

/// A parameter, or a constant folded over parameters, that is NULL in one
/// execution only (#refine:#189 D2): a call binds with its operand's
/// nullability, so that execution binds anew, once, and the next one reuses
/// the call's first binding. Each execution's rows are those of the
/// switch-off run with its values.
#[test]
fn a_cached_projection_binds_again_for_a_null_value() {
    let plans = tidb_expr::plans_tiforth_calls();
    let mut fixture = Fixture::new();
    let session = crate::SessionMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 47);
    let ctx = fixture.ctx_with(Tune::default(), session.statement());
    let rows = "INSERT INTO t VALUES (1, 1, 0, 0), (2, 2, 0, 0), (3, NULL, 0, 0)";
    crate::run_insert_on(rows, &mut fixture.catalog, &ctx).unwrap();
    ctx.statement_memory().finish_statement();
    let environment = crate::PreparedPlanCacheEnvironment::default();
    let int = Datum::Int;
    // Per execution: its values, the factor they give, then how many calls it
    // binds, how many it reuses, and how often it cuts the plan again.
    for (sql, count, executions) in [
        // NULL has a type of its own: another plan, with a call of its own.
        (
            "SELECT b * ? FROM t",
            1,
            [
                (vec![int(1747)], Some(1747), (1, 0, 1)),
                (vec![Datum::Null], None, (1, 0, 1)),
                (vec![int(1747)], Some(1747), (0, 1, 0)),
            ],
        ),
        // `1747 % 0` is NULL and still a BIGINT: only the nullability differs.
        (
            "SELECT b * (? % ?) FROM t",
            2,
            [
                (vec![int(1747), int(1000)], Some(747), (1, 0, 1)),
                (vec![int(1747), int(0)], None, (1, 0, 1)),
                (vec![int(1747), int(1000)], Some(747), (0, 1, 1)),
            ],
        ),
    ] {
        let stmt = tidb_parser::parse(sql).unwrap();
        for on in [true, false] {
            session.set_tiforth_enabled(on);
            let ctx = fixture.ctx_with(Tune::default(), session.statement());
            let plan = Arc::new(
                crate::build_prepared_select_plan(&stmt, count, &fixture.catalog, "test", &ctx)
                    .unwrap(),
            );
            ctx.statement_memory().finish_statement();
            let cache = crate::SessionPlanCache::default();
            for (round, (values, factor, counts)) in executions.iter().enumerate() {
                let label = format!("{sql} #{round}, switch on: {on}");
                let ctx = fixture.ctx_with(Tune::default(), session.statement());
                let bound = tidb_expr::tiforth_binding::execution_plans().len();
                let reused = tidb_expr::tiforth_binding::execution_reuses().len();
                let cuts = tiforth_segments::EXECUTION_CUTS.get();
                let execution = plan
                    .bind(&cache, values, &fixture.catalog, "test", &ctx, &environment)
                    .unwrap();
                let (meta, routes) = capture::rows(|| {
                    crate::run_prepared_select_for_test(&execution, &fixture.catalog, "test", &ctx)
                        .unwrap()
                });
                ctx.statement_memory().finish_statement();
                let product = |b: i64| factor.map_or(Datum::Null, |factor| int(b * factor));
                assert_eq!(
                    meta.1,
                    [vec![product(1)], vec![product(2)], vec![Datum::Null]],
                    "{label}"
                );
                let calls = |texts: Vec<String>, before: usize| {
                    let texts = texts[before..].iter();
                    texts.filter(|text| text.starts_with("mul(")).count()
                };
                let actual = (
                    calls(tidb_expr::tiforth_binding::execution_plans(), bound),
                    calls(tidb_expr::tiforth_binding::execution_reuses(), reused),
                    tiforth_segments::EXECUTION_CUTS.get() - cuts,
                );
                // A node with TiForth off plans no call as it optimizes.
                if on && plans {
                    assert_eq!(actual, *counts, "{label}");
                }
                let projected = routes
                    .iter()
                    .any(|row| row.operator == "Projection" && row.engine == "tiforth");
                assert_eq!(projected, on && counts.0 + counts.1 == 1, "{label}");
            }
        }
    }
}
