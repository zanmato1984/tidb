//! The routes each node of a SQL statement's executor tree may take (#35):
//! the [`RouteEdge`] its parent built it on and `policy.allows &&
//! edge.admits`, per `build_with_state` entry.
//!
//! PR-A recorded the behavior of the one-shot root tokens. PR-B updates
//! the grants for the one-time edges listed in `child_edge`. The
//! statement-wide, Shuffle, reopened and shared-pool observations also
//! cover the edges where PR-B keeps the existing decisions.
//!
//! Columns, each route set printed `CPSJA` (COUNT, PROJECTION, SELECTION,
//! HASHJOIN, STREAM_AGG; `.` when absent):
//! - `grants`: the edge-granted routes the parent granted this edge, within
//!   the policy;
//! - `sw`: the statement-wide routes that reach the node through the
//!   statement's switch (not an edge decision), within the policy;
//! - `shuffle`: `1` built below a Shuffle, `2` a Shuffle worker's root;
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
    /// opened) with the switch on, with each node's receipt.
    fn table(&self, sql: &str, tune: Tune) -> Vec<String> {
        let ctx = self.ctx(tune).with_tiforth_enabled(true);
        let _native = tune
            .native_joins
            .then(super::tiforth_segments::NativeJoins::keep);
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let mut physical = crate::driver::optimize_query_stmt(&query, &self.catalog, "test", &ctx)
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        prepare_execution_plan(&mut physical, &self.catalog, &ctx).unwrap();
        let state = query_build_state(&ctx);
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

fn cases() -> Vec<(&'static str, &'static str, Tune)> {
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
        ("scalar_projection_selection", "SELECT v + w FROM t WHERE a > 5", v1),
        ("direct_projection_selection", "SELECT w, v FROM t WHERE a > 5", v1),
        ("selection", "SELECT * FROM t WHERE a > 5", v1),
        ("limit_selection", "SELECT * FROM t WHERE a > 5 LIMIT 10", v1),
        ("projection_limit_selection", "SELECT v + w FROM t WHERE a > 5 LIMIT 10", v1),
        ("projection_offset_limit_selection", "SELECT v + w FROM t WHERE a > 5 LIMIT 3, 10", v1),
        ("mapped_projection", "SELECT c, v, c FROM (SELECT v, a < b AS c FROM t WHERE a > 5) s", v1),
        ("count_projection", "SELECT COUNT(v) FROM t GROUP BY a", v1),
        ("hash_agg", "SELECT a, COUNT(v) FROM t GROUP BY a", v1),
        ("stream_agg", "SELECT /*+ STREAM_AGG() */ a, COUNT(v) FROM t GROUP BY a", v1),
        ("sort_window", "SELECT a, v, ROW_NUMBER() OVER (PARTITION BY a ORDER BY v) AS rn FROM t ORDER BY a, v", v1),
        ("shuffle_window", SHUFFLE_WINDOW, Tune { window_concurrency: 2, ..v1 }),
        ("partition_window_can_spill", SHUFFLE_WINDOW, Tune { tmp_storage_on_oom: true, ..v1 }),
        ("hashjoin_v1", "SELECT /*+ HASH_JOIN(l, r) */ * FROM t l JOIN u r ON l.a = r.a", v1),
        ("hashjoin_v2", "SELECT /*+ HASH_JOIN(l, r) */ * FROM t l JOIN u r ON l.a = r.a", v2),
        ("hashjoin_v1_projected", "SELECT /*+ HASH_JOIN(l, r) */ r.b, l.a FROM t l JOIN u r ON l.a = r.a", v1),
        ("hashjoin_v2_agg_children", HASHJOIN_AGG_CHILDREN, v2),
        // A TiForth join reads both children on its lanes, whatever they
        // hold (#refine:#202).
        ("hashjoin_v2_probe_selection", PROBE_SELECTION, v2),
        ("hashjoin_v2_probe_projection", "SELECT /*+ HASH_JOIN_BUILD(l) */ l.a, r.s FROM t l JOIN (SELECT a, v + w AS s FROM u WHERE v > 5) r ON l.a = r.a", v2),
        ("hashjoin_v2_probe_join", PROBE_JOIN, v2),
        ("hashjoin_v2_probe_topn", PROBE_TOPN, v2),
        // The catalog refuses RAND, whose Projection stays below the HashAgg.
        ("hashjoin_v2_probe_lower_projection", "SELECT /*+ HASH_JOIN_BUILD(l) */ * FROM t l JOIN (SELECT s AS a, COUNT(*) AS c FROM (SELECT v + RAND() AS s FROM u) p GROUP BY s) r ON l.a = r.a", v2),
        ("hashjoin_v2_probe_agg_over_join", PROBE_AGG_OVER_JOIN, v2),
        ("hashjoin_v2_probe_index_lookup", "SELECT /*+ HASH_JOIN_BUILD(l) */ * FROM t l JOIN (SELECT * FROM ix USE INDEX (ik) WHERE k > 5) r ON l.a = r.a", v2),
        // Below a native V2 probe the plan's cut takes the operators it takes
        // anywhere, also over a V2 HashJoin or a TopN, which submit to the
        // shared pool.
        ("native_hashjoin_v2_probe_selection", PROBE_SELECTION, native_v2),
        ("native_hashjoin_v2_probe_join", PROBE_JOIN, native_v2),
        ("native_hashjoin_v2_probe_topn", PROBE_TOPN, native_v2),
        ("native_hashjoin_v2_probe_agg_over_join", PROBE_AGG_OVER_JOIN, native_v2),
        ("hashjoin_v1_agg_children", HASHJOIN_AGG_CHILDREN, v1),
        ("merge_join", "SELECT /*+ MERGE_JOIN(l, r) */ * FROM t l JOIN u r ON l.a = r.a", v1),
        ("index_join", "SELECT /*+ INL_JOIN(r) */ * FROM t l JOIN pk r ON l.a = r.id", v1),
        ("apply_serial", "SELECT a, (SELECT /*+ NO_DECORRELATE() */ COUNT(v) FROM u WHERE u.b = t.a) AS c FROM t", v1),
        // The Window and the Sort below it open again for each outer row.
        ("apply_serial_window_over_sort", "SELECT a FROM t WHERE EXISTS (SELECT /*+ NO_DECORRELATE() */ 1 FROM (SELECT b, ROW_NUMBER() OVER (ORDER BY v) AS rn FROM u WHERE u.a = t.a) x WHERE x.rn > 1)", v1),
        // As the Window over a reader (tiforth_reopened_route_tests).
        ("apply_serial_window_over_reader", "SELECT a, (SELECT /*+ NO_DECORRELATE() */ x.id FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM pk) x WHERE x.rn = t.a) AS r FROM t ORDER BY a", v1),
        ("apply_parallel", "SELECT a, (SELECT /*+ NO_DECORRELATE() */ COUNT(v) FROM u WHERE u.b = t.a) AS c FROM t", Tune { parallel_apply: true, executor_concurrency: 2, ..v1 }),
        ("partition_window", SHUFFLE_WINDOW, v1),
        ("union_all", "SELECT * FROM (SELECT a FROM t UNION ALL SELECT b FROM u) x", v1),
        ("set_operation", "SELECT a FROM t UNION ALL SELECT b FROM u", v1),
        ("recursive_cte", "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c WHERE n < 5) SELECT * FROM c", v1),
        ("recursive_cte_over_table", "WITH RECURSIVE c(n, m) AS (SELECT a, v FROM t UNION ALL SELECT c.n + 1, u.v FROM c JOIN u ON c.n = u.a WHERE c.n < 5) SELECT n, COUNT(m) FROM c GROUP BY n", v1),
        // An uncorrelated CTE read from a recursive part is produced once into
        // shared storage: its subtree opens once.
        ("recursive_cte_outer_window_once", "WITH RECURSIVE w AS (SELECT id, k, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM pk), c(n, r) AS (SELECT 1, 0 UNION ALL SELECT c.n + 1, w.rn FROM c JOIN w ON w.k = c.n WHERE c.n < 5) SELECT n, r FROM c ORDER BY n, r", v1),
        ("lock", "SELECT v + w FROM t WHERE a > 5 FOR UPDATE", v1),
        ("topn_expand", "SELECT a, b, COUNT(v) FROM t GROUP BY a, b WITH ROLLUP ORDER BY a LIMIT 3", v1),
        // A StreamAgg at each worker's root.
        ("shuffle_stream_agg", "SELECT /*+ STREAM_AGG() */ a, COUNT(v) FROM t GROUP BY a", Tune { stream_agg_concurrency: 4, ..v1 }),
        // A Limit over a Selection in a data source: one segment.
        ("shuffle_stream_agg_source_limit", "SELECT /*+ STREAM_AGG() */ a, COUNT(v) FROM (SELECT * FROM t WHERE a > 5 LIMIT 100) x GROUP BY a", Tune { stream_agg_concurrency: 4, ..v1 }),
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

/// A Shuffle reads its source on another thread than its caller's, for
/// successful reads and for storage errors, natively and in a segment.
#[test]
fn a_shuffle_keeps_native_reader_rows_and_errors() {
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
    let run = |switch: bool, fail_read: bool| {
        let mut ctx = fixture
            .ctx(Tune {
                window_concurrency: 4,
                ..Tune::default()
            })
            .with_tiforth_enabled(switch);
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
        let state = query_build_state(&ctx);
        // Built while events are recorded, so its open reports its nodes.
        let ((built, entries), _) = crate::host_parity::record_events(|| {
            record::entries(|| build_root(&plan, &fixture.catalog, &ctx, state))
        });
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
            if switch { 0 } else { 4 }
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
                .filter(|e| e.contains(" Shuffle native"))
                .count(),
            usize::from(!switch)
        );
        // The root Projection's segment holds every node above the reader.
        let routes: Vec<_> = events
            .iter()
            .filter(|e| e.starts_with("open_plan ") && e.ends_with(" tiforth"))
            .collect();
        if switch {
            let root = format!("open_plan {} Projection tiforth", plan.id());
            assert_eq!(routes, [&root], "{events:#?}");
        } else {
            assert!(routes.is_empty(), "{events:#?}");
        }
        result
    };
    let native = run(false, false);
    assert_eq!(native.0.len(), 97);
    assert_eq!(native.1, None);
    let error = run(false, true);
    assert!(error.0.is_empty());
    assert_eq!(error.1.as_ref().unwrap().code, 1205);
    assert_eq!(run(true, false), native);
    assert_eq!(run(true, true), error);
    assert_eq!(run(false, false), native);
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
            (join, agg, Role::JoinRoute { index }, true),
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
    for (name, sql, tune) in cases() {
        actual.push_str(&format!("== {name}\n"));
        for row in fixture.table(sql, tune) {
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
    let cases: &[(&str, Tune, &[(&str, &str)])] = &[
        // The lock narrows neither the policy (#refine:#154) nor the plan's
        // cut, which needs no grant of the SelectLock parent's edge.
        (&locked, v1, &[("HashJoin_", "tiforth")]),
        (
            "SELECT a FROM t UNION ALL SELECT b FROM u",
            v1,
            &[("Union", "native:R52:union.no_route")],
        ),
    ];
    let fixture = Fixture::new();
    for (sql, tune, expected) in cases {
        let table = fixture.table(sql, *tune);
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
        let table = fixture.table(sql, v1);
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
Projection_4 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_6 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
+ Selection_7 route=folded:4
== direct_projection_selection
Projection_4 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_6 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
+ Selection_7 route=folded:4
== selection
Selection_7 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_6 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
== limit_selection
Limit_8 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_12 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
+ Selection_13 route=folded:8
== projection_limit_selection
Projection_7 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_12 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
+ Limit_8 route=folded:7
+ Selection_13 route=folded:7
== projection_offset_limit_selection
Projection_7 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_12 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
+ Limit_8 route=folded:7
+ Selection_13 route=folded:7
== mapped_projection
Projection_5 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_7 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
+ Selection_8 route=folded:5
== count_projection
HashAgg_9 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_10 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Lane route=host
== hash_agg
Projection_4 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_10 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Lane route=host
+ HashAgg_9 route=folded:4
== stream_agg
Projection_4 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_15 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host
+ StreamAgg_10 route=folded:4
+ Sort_16 route=folded:4
== sort_window
Window_15 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  Sort_13 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=tiforth
    TableReader_12 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host
== shuffle_window
Projection_8 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_13 grants=..... sw=....A shuffle=1 allowed=..... open=Once pull=Thread route=host
+ Sort_9 route=folded:8
+ Shuffle_15 route=folded:8
+ Window_11 route=folded:8
+ Sort_14 route=folded:8
+ ShuffleReceiver_16 route=folded:8
== partition_window_can_spill
Projection_8 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  Window_11 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
    Sort_14 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=tiforth
      TableReader_13 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host
+ Sort_9 route=folded:8
== hashjoin_v1
HashJoin_9 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_13 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
  TableReader_16 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
== hashjoin_v2
HashJoin_9 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_13 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
  TableReader_16 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
== hashjoin_v1_projected
Projection_8 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_13 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
  TableReader_16 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
+ HashJoin_10 route=folded:8
== hashjoin_v2_agg_children
Projection_14 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  HashAgg_22 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=tiforth
    TableReader_23 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Lane route=host
  HashAgg_32 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=tiforth
    TableReader_33 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Lane route=host
+ HashJoin_15 route=folded:14
== hashjoin_v2_probe_selection
Projection_13 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_17 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
  TableReader_21 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
+ HashJoin_14 route=folded:13
+ Selection_18 route=folded:13
== hashjoin_v2_probe_projection
Projection_12 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_17 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
  TableReader_21 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
+ HashJoin_13 route=folded:12
+ Projection_14 route=folded:12
+ Selection_18 route=folded:12
== hashjoin_v2_probe_join
HashJoin_22 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_25 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
  Selection_26 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=tiforth
    HashJoin_31 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
      TableReader_40 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
      TableReader_43 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
+ Selection_41 route=folded:31
+ Limit_29 route=folded:26
== hashjoin_v2_probe_topn
Projection_16 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  Selection_18 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=tiforth
    TableReader_28 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
  TableReader_35 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
+ TopN_19 route=folded:18
+ Selection_29 route=folded:18
+ HashJoin_17 route=folded:16
== hashjoin_v2_probe_lower_projection
Projection_14 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  HashAgg_16 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=tiforth
    Projection_26 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Thread route=native:R26:projection.catalog:rand
      TableReader_20 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
  TableReader_25 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
+ HashJoin_15 route=folded:14
+ Projection_23 route=folded:14
== hashjoin_v2_probe_agg_over_join
Projection_17 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_21 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
  HashAgg_24 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=tiforth
    TableReader_29 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
    TableReader_32 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
+ HashJoin_26 route=folded:24
+ HashJoin_18 route=folded:17
== hashjoin_v2_probe_index_lookup
Projection_13 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  IndexLookUp_18 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
  TableReader_21 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
+ HashJoin_14 route=folded:13
== native_hashjoin_v2_probe_selection
Projection_13 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  HashJoin_14 grants=C..J. sw=....A shuffle=0 allowed=C..JA open=Once pull=Caller route=native:R55:policy.test_restriction
    Selection_18 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Pool route=tiforth
      TableReader_17 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
    TableReader_21 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
== native_hashjoin_v2_probe_join
HashJoin_22 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=native:R55:policy.test_restriction
  TableReader_25 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
  Selection_26 grants=C.... sw=....A shuffle=0 allowed=C...A open=Once pull=Pool route=tiforth
    HashJoin_31 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=native:R55:policy.test_restriction
      Selection_41 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Lane route=tiforth
        TableReader_40 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
      TableReader_43 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Pool route=host
+ Limit_29 route=folded:26
== native_hashjoin_v2_probe_topn
Projection_16 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  HashJoin_17 grants=C..J. sw=....A shuffle=0 allowed=C..JA open=Once pull=Caller route=native:R55:policy.test_restriction
    Selection_18 grants=C.... sw=....A shuffle=0 allowed=C...A open=Once pull=Pool route=tiforth
      TableReader_28 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
    TableReader_35 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
+ TopN_19 route=folded:18
+ Selection_29 route=folded:18
== native_hashjoin_v2_probe_agg_over_join
Projection_17 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  HashJoin_18 grants=C..J. sw=....A shuffle=0 allowed=C..JA open=Once pull=Caller route=native:R55:policy.test_restriction
    TableReader_21 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
    HashAgg_24 grants=C.... sw=....A shuffle=0 allowed=C...A open=Once pull=Pool route=tiforth
      HashJoin_26 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Thread route=native:R55:policy.test_restriction
        TableReader_29 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Lane route=host
        TableReader_32 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Pool route=host
== hashjoin_v1_agg_children
Projection_14 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  HashAgg_22 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=tiforth
    TableReader_23 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Lane route=host
  HashAgg_32 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=tiforth
    TableReader_33 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Lane route=host
+ HashJoin_15 route=folded:14
== merge_join
MergeJoin_11 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  Sort_15 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=tiforth
    TableReader_14 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host
  Sort_19 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=tiforth
    TableReader_18 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host
== index_join
IndexJoin_11 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host /match=native:R14:index_join.match
  TableReader_25 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Lane route=host
  TableReader_27 grants=.PS.. sw=....A shuffle=0 allowed=.PS.A open=Reopened pull=Lane route=-
== apply_serial
Apply_12 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host /match=native:R13:apply.match
  TableReader_14 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host
  MaxOneRow_15 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Reopened pull=Caller route=native:R52:max_one_row.no_route
    StreamAgg_30 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Reopened pull=Caller route=tiforth
      TableReader_31 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=host
== apply_serial_window_over_sort
Apply_17 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host /match=native:R13:apply.match
  TableReader_19 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host
  Limit_22 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Reopened pull=Caller route=tiforth
    Sort_28 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=tiforth
      TableReader_27 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=host
+ Selection_23 route=folded:22
+ Window_24 route=folded:22
== apply_serial_window_over_reader
Sort_19 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  Apply_23 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host /match=native:R13:apply.match
    TableReader_25 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host
    MaxOneRow_26 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Reopened pull=Caller route=native:R52:max_one_row.no_route
      Selection_27 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Reopened pull=Caller route=tiforth
        TableReader_30 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=host
+ Window_28 route=folded:27
+ Projection_21 route=folded:19
== apply_parallel
Apply_12 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host /match=native:R13:apply.match
  TableReader_14 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Thread route=host
  MaxOneRow_15 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Reopened pull=Caller route=native:R52:max_one_row.no_route
    StreamAgg_30 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Reopened pull=Caller route=tiforth
      TableReader_31 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=host
  MaxOneRow_15 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Reopened pull=Thread route=native:R52:max_one_row.no_route
    StreamAgg_30 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Reopened pull=Caller route=tiforth
      TableReader_31 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=host
  MaxOneRow_15 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Reopened pull=Thread route=native:R52:max_one_row.no_route
    StreamAgg_30 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Reopened pull=Caller route=tiforth
      TableReader_31 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=host
== partition_window
Projection_8 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  Window_11 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
    Sort_14 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=tiforth
      TableReader_13 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host
+ Sort_9 route=folded:8
== union_all
Union_10 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=native:R52:union.no_route
  TableReader_14 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Thread route=host
  TableReader_17 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Thread route=host
== set_operation
Union_8 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=native:R52:union.no_route
  TableReader_12 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Thread route=host
  TableReader_15 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Thread route=host
== recursive_cte
CTEFullScan_17 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host
  Projection_11 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=tiforth
    TableDual_12 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
  Projection_13 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=tiforth
    Selection_14 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=native:R15:selection.recursive_composition
      CTETable_15 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=host
== recursive_cte_over_table
Projection_46 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  CTEFullScan_50 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Thread route=host
    TableReader_17 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
    Projection_22 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=native:R13:edge.reopened
      Projection_23 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=native:R13:edge.reopened
        HashJoin_25 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=native:R13:edge.reopened
          Selection_41 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=native:R13:edge.reopened
            TableReader_40 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=host
          Selection_44 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=native:R13:edge.reopened
            CTETable_45 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=host
+ HashAgg_49 route=folded:46
== recursive_cte_outer_window_once
Sort_58 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  CTEFullScan_61 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=host
    Projection_20 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=tiforth
      TableDual_21 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
    Projection_34 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=native:R13:edge.reopened
      HashJoin_37 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=native:R13:edge.reopened
        Selection_50 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=native:R13:edge.reopened
          CTETable_51 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=host
        Selection_56 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=native:R13:edge.reopened
          CTEFullScan_57 grants=..... sw=....A shuffle=0 allowed=....A open=Reopened pull=Caller route=host
            Window_25 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=tiforth
              TableReader_27 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
== lock
Projection_5 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  SelectLock_6 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
    Selection_9 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=tiforth
      TableReader_8 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
== topn_expand
Projection_10 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  Expand_25 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Thread route=native:R52:expand.no_route
    Projection_27 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=tiforth
      TableReader_29 grants=..... sw=....A shuffle=0 allowed=....A open=Once pull=Caller route=host
+ TopN_13 route=folded:10
+ HashAgg_20 route=folded:10
== shuffle_stream_agg
Projection_4 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_15 grants=..... sw=....A shuffle=1 allowed=..... open=Once pull=Thread route=host
+ Shuffle_17 route=folded:4
+ StreamAgg_10 route=folded:4
+ Sort_16 route=folded:4
+ ShuffleReceiver_18 route=folded:4
== shuffle_stream_agg_source_limit
Projection_9 grants=CPSJ. sw=....A shuffle=0 allowed=CPSJA open=Once pull=Caller route=tiforth
  TableReader_20 grants=..... sw=....A shuffle=1 allowed=..... open=Once pull=Caller route=host
+ Shuffle_27 route=folded:9
+ StreamAgg_15 route=folded:9
+ Sort_22 route=folded:9
+ ShuffleReceiver_28 route=folded:9
+ Limit_16 route=folded:9
+ Selection_21 route=folded:9
";

#[test]
fn query_policy_reads_only_the_statement_switch() {
    let policy = RoutePolicy::for_statement(true);
    assert_eq!(format!("{:?}", policy.routes()), "CPSJA");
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
        let table = fixture.table(sql, v1);
        assert!(
            !table.iter().any(|line| line.contains(":policy.")),
            "{sql}:\n{}",
            table.join("\n")
        );
    }
    let ctx = fixture
        .ctx(v1)
        .with_tiforth_enabled(true)
        .with_prepared_params(vec![].into());
    assert!(ctx.is_prepared_execution());
    assert_eq!(
        format!("{:?}", query_build_state(&ctx).route_policy.routes()),
        "CPSJA"
    );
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
                let state = query_build_state(&ctx);
                let ((), events) = crate::host_parity::record_events(|| {
                    let mut executor = build_root(&plan, &fixture.catalog, &ctx, state).unwrap();
                    executor.open().unwrap();
                    executor.close().unwrap();
                });
                assert!(
                    events
                        .iter()
                        .any(|line| line.ends_with(" Projection tiforth")),
                    "{events:?}"
                );
            });
        }
    });
}

/// Prepared statements whose aggregate reads parameters, executed with other
/// values each time (#refine:#189 D1): each execution's rows and warnings are
/// those of the switch-off run with its values. The cached plan keeps where it
/// reads a value, not the value or a statement, and the aggregate binds again
/// only for values it binds in another way.
#[test]
fn a_cached_aggregate_reads_each_executions_parameters() {
    let int = Datum::Int;
    let text = |text: &str| Datum::new_string_datum(text);
    // Per execution: its values, and whether its aggregate is bound for it.
    let cases = [
        // A COUNT binds by whether its value is NULL. The key's Projection
        // reads its own parameter.
        (
            "SELECT k, COUNT(?) FROM (SELECT b + ? AS k FROM t) s GROUP BY k ORDER BY k",
            2,
            [
                (vec![int(7), int(0)], true),
                (vec![int(8), int(10)], false),
                (vec![Datum::Null, int(20)], true),
            ],
        ),
        // The same of a StreamAgg.
        (
            "SELECT /*+ STREAM_AGG() */ COUNT(?), SUM(b + ?) FROM (SELECT b FROM t LIMIT 10) s",
            2,
            [
                (vec![int(7), int(0)], true),
                (vec![int(8), int(10)], false),
                (vec![Datum::Null, int(20)], true),
            ],
        ),
        // Two parameters that are equal in the execution that binds them.
        (
            "SELECT /*+ HASH_AGG() */ b, MAX(?), MIN(?) FROM (SELECT b FROM t LIMIT 10) s GROUP BY b ORDER BY b",
            2,
            [
                (vec![int(5), int(5)], true),
                (vec![int(5), int(6)], false),
                (vec![int(8), int(7)], false),
            ],
        ),
        // The aggregate holds its percentage. Each execution warns of a text
        // that is no integer.
        (
            "SELECT /*+ HASH_AGG() */ APPROX_PERCENTILE(b, ?) FROM t",
            1,
            [
                (vec![text("50x")], true),
                (vec![text("50x")], false),
                (vec![text("99x")], true),
            ],
        ),
        // A percentage folded over a parameter, and one over the statement's
        // time, which is 59 minutes past the hour in the last execution.
        (
            "SELECT /*+ HASH_AGG() */ APPROX_PERCENTILE(b, CAST(? AS SIGNED)) FROM t",
            1,
            [
                (vec![int(50)], true),
                (vec![int(50)], false),
                (vec![int(83)], true),
            ],
        ),
        (
            "SELECT /*+ HASH_AGG() */ APPROX_PERCENTILE(b, MINUTE(NOW()) + 24) FROM t",
            0,
            [(vec![], true), (vec![], false), (vec![], true)],
        ),
        // Each execution warns of its own cut result.
        (
            "SELECT /*+ HASH_AGG() */ GROUP_CONCAT(b, ?) FROM (SELECT b FROM t LIMIT 10) s",
            1,
            [
                (vec![int(5)], true),
                (vec![int(6)], true),
                (vec![int(6)], true),
            ],
        ),
    ];
    let mut fixture = Fixture::new();
    let ctx = fixture.ctx(Tune::default());
    let rows = "INSERT INTO t VALUES (1, 1, 0, 0), (2, 1, 0, 0), (3, 2, 0, 0)";
    crate::run_insert_on(rows, &mut fixture.catalog, &ctx).unwrap();
    ctx.statement_memory().finish_statement();
    let environment = crate::PreparedPlanCacheEnvironment::default();
    // A statement that runs `minute` minutes past the hour.
    let statement = |minute: i64, on: bool| {
        let clock = (1_599_998_400 + minute * 60, 0, 0);
        fixture
            .ctx(Tune::default())
            .with_clock(clock, tidb_datatype::SessionTimeZone::utc())
            .with_group_concat_max_len(4)
            .with_tiforth_enabled(on)
    };
    for (sql, count, executions) in &cases {
        let stmt = tidb_parser::parse(sql).unwrap();
        // The rows and warnings of each execution, the switch `on`.
        let run = |on: bool| {
            let ctx = statement(26, on);
            let plan =
                crate::build_prepared_select_plan(&stmt, *count, &fixture.catalog, "test", &ctx);
            let plan = Arc::new(plan.unwrap());
            let cache = crate::SessionPlanCache::default();
            let mut results = Vec::new();
            for (round, (values, binds)) in executions.iter().enumerate() {
                let label = format!("{sql} #{round}, switch on: {on}");
                let ctx = statement(if round < 2 { 26 } else { 59 }, on);
                let bound = tiforth_sql_count::BOUND.get();
                let execution = plan
                    .bind(&cache, values, &fixture.catalog, "test", &ctx, &environment)
                    .unwrap();
                let (meta, routes) = capture::rows(|| {
                    crate::run_prepared_select_for_test(&execution, &fixture.catalog, "test", &ctx)
                        .unwrap()
                });
                if round == 1 {
                    assert!(execution.cache_hit(), "{label}");
                }
                let operator = match sql.contains("STREAM_AGG") {
                    true => "StreamAgg",
                    false => "HashAgg",
                };
                let aggregated = routes
                    .iter()
                    .any(|row| row.operator == operator && row.engine == "tiforth");
                assert_eq!(aggregated, on, "{label}");
                let bound = tiforth_sql_count::BOUND.get() - bound;
                assert_eq!(bound > 0, on && *binds, "{label}: {bound}");
                let warnings: Vec<_> = ctx
                    .take_warnings()
                    .iter()
                    .map(|warning| (warning.code(), warning.message().to_owned()))
                    .collect();
                results.push((meta.1, warnings));
                let memory = ctx.statement_memory();
                memory.finish_statement();
                let tracker = Arc::downgrade(memory.stmt_tracker());
                drop((execution, ctx, memory));
                assert!(
                    tracker.upgrade().is_none(),
                    "{label}: a plan holds a statement"
                );
            }
            results
        };
        let (on, off) = (run(true), run(false));
        assert_eq!(on, off, "{sql}");
        let warned = off.iter().filter(|(_, warnings)| !warnings.is_empty());
        let warns = sql.contains("(b, ?)");
        assert_eq!(warned.count(), if warns { 3 } else { 0 }, "{sql}: {off:?}");
        if sql.contains("CAST") || sql.contains("NOW") {
            let rows: Vec<_> = off.iter().map(|(rows, _)| rows.clone()).collect();
            assert_eq!(rows, [1, 1, 2].map(|value| vec![vec![int(value)]]), "{sql}");
        }
        if sql.contains("MIN(?)") {
            let row = |b: i64, max: i64, min: i64| vec![int(b), int(max), int(min)];
            let rows: Vec<_> = off.into_iter().map(|(rows, _)| rows).collect();
            assert_eq!(
                rows,
                [
                    vec![row(1, 5, 5), row(2, 5, 5)],
                    vec![row(1, 5, 6), row(2, 5, 6)],
                    vec![row(1, 8, 7), row(2, 8, 7)],
                ]
            );
        }
    }
}

/// Prepared statements whose Window reads parameters, executed with other
/// values each time, with the Window a segment of its own and a stage below a
/// Projection. Each execution's rows are those of its values, which the bound
/// Window holds, so other values cut the plan again.
///
/// The rows are Go's at 455ad14a but for the default of a LEAD or LAG: there
/// Go goes on reading the first execution's (native and MySQL do not). Go
/// checks an argument when it plans, not when it takes a cached plan: it then
/// reads -1 as 0, and NTILE and NTH_VALUE of 0 are NULL. Those arguments are
/// of `NOW()`, because the planner refuses a parameter there (Go does not).
#[test]
fn a_cached_window_reads_each_executions_parameters() {
    let int = Datum::Int;
    let null = || Datum::Null;
    // Per execution its values and its results for the rows 1 to 5.
    type Executions = Vec<(Vec<Datum>, [Datum; 5])>;
    let cases: Vec<(&str, usize, Executions)> = vec![
        // The minute of the hour is 26 plus the execution's number, so the
        // argument is 2, 1, 0 and -1.
        (
            "LEAD(a, 28 - MINUTE(NOW()))",
            0,
            vec![
                (vec![], [int(3), int(4), int(5), null(), null()]),
                (vec![], [int(2), int(3), int(4), int(5), null()]),
                (vec![], [1, 2, 3, 4, 5].map(int)),
                (vec![], [1, 2, 3, 4, 5].map(int)),
            ],
        ),
        (
            "NTILE(28 - MINUTE(NOW()))",
            0,
            vec![
                (vec![], [1, 1, 1, 2, 2].map(Datum::UInt)),
                (vec![], [1; 5].map(Datum::UInt)),
                (vec![], [(); 5].map(|()| null())),
                (vec![], [(); 5].map(|()| null())),
            ],
        ),
        (
            "NTH_VALUE(a, 28 - MINUTE(NOW()))",
            0,
            vec![
                (vec![], [null(), int(2), int(2), int(2), int(2)]),
                (vec![], [1; 5].map(int)),
                (vec![], [(); 5].map(|()| null())),
                (vec![], [(); 5].map(|()| null())),
            ],
        ),
        (
            "COUNT(?)",
            1,
            vec![
                (vec![int(7)], [1, 2, 3, 4, 5].map(int)),
                (vec![int(8)], [1, 2, 3, 4, 5].map(int)),
            ],
        ),
        (
            "MAX(? + a)",
            1,
            vec![
                (vec![int(10)], [11, 12, 13, 14, 15].map(int)),
                (vec![int(20)], [21, 22, 23, 24, 25].map(int)),
            ],
        ),
        (
            "LEAD(a, 1, ?)",
            1,
            vec![
                (vec![int(100)], [2, 3, 4, 5, 100].map(int)),
                (vec![int(200)], [2, 3, 4, 5, 200].map(int)),
            ],
        ),
        (
            "LAG(a, 2, ? + 1)",
            1,
            vec![
                (vec![int(7)], [8, 8, 1, 2, 3].map(int)),
                (vec![int(8)], [9, 9, 1, 2, 3].map(int)),
            ],
        ),
        (
            "LEAD(a, 1, MINUTE(NOW()))",
            0,
            vec![
                (vec![], [2, 3, 4, 5, 26].map(int)),
                (vec![], [2, 3, 4, 5, 27].map(int)),
            ],
        ),
    ];
    let mut fixture = Fixture::new();
    let ctx = fixture.ctx(Tune::default());
    let rows = "INSERT INTO t (a) VALUES (1), (2), (3), (4), (5)";
    crate::run_insert_on(rows, &mut fixture.catalog, &ctx).unwrap();
    ctx.statement_memory().finish_statement();
    let environment = crate::PreparedPlanCacheEnvironment::default();
    let statement = |minute: usize, on: bool| {
        let clock = (1_599_998_400 + minute as i64 * 60, 0, 0);
        fixture
            .ctx(Tune::default())
            .with_clock(clock, tidb_datatype::SessionTimeZone::utc())
            .with_tiforth_enabled(on)
    };
    for (call, count, executions) in &cases {
        for chained in [false, true] {
            let window = format!("SELECT a, {call} OVER (ORDER BY a) AS w FROM t");
            let sql = match chained {
                true => format!("SELECT a + 100, w FROM ({window}) x"),
                false => window,
            };
            let stmt = tidb_parser::parse(&sql).unwrap();
            for on in [false, true] {
                let ctx = statement(26, on);
                let plan = crate::build_prepared_select_plan(
                    &stmt,
                    *count,
                    &fixture.catalog,
                    "test",
                    &ctx,
                );
                let plan = Arc::new(plan.unwrap());
                let cache = crate::SessionPlanCache::default();
                // The second time with the values of the time before.
                let twice =
                    (executions.iter().enumerate()).flat_map(|run| [(run, false), (run, true)]);
                for ((round, (values, expected)), again) in twice {
                    let label = format!("{sql} #{round} {values:?} again: {again}, on: {on}");
                    let ctx = statement(26 + round, on);
                    let execution = plan
                        .bind(&cache, values, &fixture.catalog, "test", &ctx, &environment)
                        .unwrap_or_else(|| panic!("{label}"));
                    assert_eq!(execution.cache_hit(), round > 0 || again, "{label}");
                    let cuts = tiforth_segments::EXECUTION_CUTS.get();
                    let ((_, rows), routes) = capture::rows(|| {
                        crate::run_prepared_select_for_test(
                            &execution,
                            &fixture.catalog,
                            "test",
                            &ctx,
                        )
                        .unwrap()
                    });
                    let cuts = tiforth_segments::EXECUTION_CUTS.get() - cuts;
                    if again {
                        assert_eq!(cuts, 0, "{label}");
                    }
                    let results: Vec<_> = rows.into_iter().map(|mut row| row.remove(1)).collect();
                    assert_eq!(results, expected, "{label}");
                    let window = routes.iter().find(|row| row.operator == "Window").unwrap();
                    let engine = if on { "tiforth" } else { "native" };
                    assert_eq!(window.engine, engine, "{label}");
                    // A Projection below computes `? + a`.
                    let shares = chained || *call == "MAX(? + a)";
                    assert_eq!(window.folded_into.is_some(), on && shares, "{label}");
                    ctx.statement_memory().finish_statement();
                }
            }
        }
    }
}

/// A parameter, or a constant folded over parameters, that is NULL in one
/// execution only (#refine:#189 D2): a call binds with its operand's
/// nullability, so that execution binds anew, once, and the next one reuses
/// the call's first binding. Each execution's rows are those of the
/// switch-off run with its values.
#[test]
fn a_cached_projection_binds_again_for_a_null_value() {
    // An off node runs none of it on TiForth.
    if !tidb_expr::plans_tiforth_calls() {
        return;
    }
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
            let statement = || {
                fixture
                    .ctx_with(Tune::default(), session.statement())
                    .with_tiforth_enabled(on)
            };
            let ctx = statement();
            let plan = Arc::new(
                crate::build_prepared_select_plan(&stmt, count, &fixture.catalog, "test", &ctx)
                    .unwrap(),
            );
            ctx.statement_memory().finish_statement();
            let cache = crate::SessionPlanCache::default();
            for (round, (values, factor, counts)) in executions.iter().enumerate() {
                let label = format!("{sql} #{round}, switch on: {on}");
                let ctx = statement();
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
                if on {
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

/// A parameter in a Shuffle's data source: the plan is not cached, and each
/// execution plans the call over its own value and binds it.
#[test]
fn a_parameter_in_a_shuffles_data_source_binds_in_each_execution() {
    let mut fixture = Fixture::new();
    let session = crate::SessionMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 47);
    let tune = Tune {
        stream_agg_concurrency: 4,
        ..Tune::default()
    };
    let ctx = fixture.ctx_with(tune, session.statement());
    let rows = "INSERT INTO t VALUES (1, 1, 1, 0), (2, 2, 2, 0), (2, 3, 3, 0), (3, 4, 4, 0)";
    crate::run_insert_on(rows, &mut fixture.catalog, &ctx).unwrap();
    ctx.statement_memory().finish_statement();
    let environment = crate::PreparedPlanCacheEnvironment::default();
    let sql = "SELECT /*+ STREAM_AGG() */ a, COUNT(v) FROM \
               (SELECT * FROM t WHERE v > ? LIMIT 100) x GROUP BY a";
    let stmt = tidb_parser::parse(sql).unwrap();
    let statement = || {
        fixture
            .ctx_with(tune, session.statement())
            .with_tiforth_enabled(true)
    };
    let ctx = statement();
    let plan = Arc::new(
        crate::build_prepared_select_plan(&stmt, 1, &fixture.catalog, "test", &ctx).unwrap(),
    );
    ctx.statement_memory().finish_statement();
    let cache = crate::SessionPlanCache::default();
    for (above, expected) in [
        (0, vec![[1, 1], [2, 2], [3, 1]]),
        (2, vec![[2, 1], [3, 1]]),
        (0, vec![[1, 1], [2, 2], [3, 1]]),
    ] {
        let ctx = statement();
        let execution = plan
            .bind(
                &cache,
                &[Datum::Int(above)],
                &fixture.catalog,
                "test",
                &ctx,
                &environment,
            )
            .unwrap();
        let (meta, routes) = capture::rows(|| {
            crate::run_prepared_select_for_test(&execution, &fixture.catalog, "test", &ctx).unwrap()
        });
        ctx.statement_memory().finish_statement();
        let mut rows = meta.1;
        rows.sort_by_key(|row| format!("{row:?}"));
        let expected: Vec<_> = expected
            .into_iter()
            .map(|row| row.map(Datum::Int).to_vec())
            .collect();
        assert_eq!(rows, expected, "v > {above}");
        for operator in ["Shuffle", "Limit", "Selection"] {
            let engines: Vec<_> = routes
                .iter()
                .filter(|row| row.operator == operator)
                .map(|row| row.engine)
                .collect();
            assert_eq!(engines, ["tiforth"], "{operator}, v > {above}");
        }
    }
}
