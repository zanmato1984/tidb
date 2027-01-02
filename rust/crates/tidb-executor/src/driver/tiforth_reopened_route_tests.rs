//! The Window and StreamAgg routes on re-opened subtrees (#35): a node below
//! a serial Apply's inner side is opened once per outer row, and a recursive
//! CTE's recursive part once per iteration. Each case here runs a statement
//! that puts a Window or StreamAgg there with the TiForth switch off and on;
//! asserts the route is taken at each open (the routed executor's
//! `open_plan` events); and compares the rows with Go TiDB's.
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
use super::tiforth_routes::record;
use super::*;
use tidb_datatype::Datum;

#[path = "tiforth_apply_tests.rs"]
mod tiforth_apply_tests;
#[path = "tiforth_cte_tests.rs"]
mod tiforth_cte_tests;

const SETUP: &[&str] = &[
    "CREATE TABLE t (a BIGINT, b BIGINT, v BIGINT, w BIGINT)",
    "CREATE TABLE u (a BIGINT, b BIGINT, v BIGINT, w BIGINT)",
    "CREATE TABLE pk (id BIGINT NOT NULL PRIMARY KEY CLUSTERED, k BIGINT, v BIGINT)",
    // A HashJoin's inputs: a nullable BIGINT key and a NOT NULL BIGINT id.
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
    store: crate::tiforth_test_store::SharedMemStorage,
}

/// One run: the result rows (Go's `ResultSetToStringSlice` text), the
/// built tree, and the trace events of the run.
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
                crate::tiforth_test_store::run_insert_on(sql, &mut fixture.catalog, &ctx).unwrap();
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
        env.session.projection_concurrency = crate::tiforth_test_store::SERIAL_PROJECTION;
        env.session.shuffle_options.window_concurrency = 1;
        env.session.shuffle_options.stream_agg_concurrency = 1;
        crate::StmtContext::for_query_with_memory(memory)
            .with_optimizer_cost_env(env)
            .with_vars(|vars| vars.allow_projection_push_down = false)
            .with_executor_chunk_sizes(32, 32)
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_parallel_apply(parallel)
            .with_txn_store(Box::new(self.store.clone()))
    }

    fn run(&self, sql: &str, switch: bool) -> Run {
        self.run_apply(sql, switch, false)
    }

    fn run_apply(&self, sql: &str, switch: bool, parallel: bool) -> Run {
        self.run_in(sql, switch, self.apply_ctx(parallel))
    }

    fn run_in(&self, sql: &str, switch: bool, ctx: crate::StmtContext) -> Run {
        let ctx = ctx.with_tiforth_enabled(switch);
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        // The plan's cut records what TiForth refuses to bind.
        let ((rows, table), events) = crate::host_parity::record_events(|| {
            let mut physical =
                crate::driver::optimize_query_stmt(&query, &self.catalog, "test", &ctx)
                    .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            crate::mem_table_retrieval::prepare_execution_plan(&mut physical, &self.catalog, &ctx)
                .unwrap();
            let (built, table) = record::entries(|| build_root(&physical, &self.catalog, &ctx));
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

/// The id of the one `kind` node built.
fn node_id(table: &[record::Entry], kind: &str) -> i32 {
    let ids: Vec<_> = table
        .iter()
        .filter(|entry| entry.plan.starts_with(&format!("{kind}_")))
        .map(|entry| entry.plan[kind.len() + 1..].parse::<i32>().unwrap())
        .collect();
    assert_eq!(ids.len(), 1, "{kind}: {ids:?}");
    ids[0]
}

/// The opens of node `id` in TiForth, as a segment's root or a member: its
/// `open_plan <id> <operator> tiforth[ in=<root>]` events.
fn route_opens(events: &[String], id: i32) -> usize {
    let prefix = format!("open_plan {id} ");
    events
        .iter()
        .filter(|event| {
            event
                .strip_prefix(&prefix)
                .is_some_and(|node| node.split(' ').nth(1) == Some("tiforth"))
        })
        .count()
}

/// The root of the segment node `id` runs in below its top.
fn root_above(events: &[String], id: i32) -> Option<i32> {
    let prefix = format!("open_plan {id} ");
    let member = |event: &String| {
        let (_, root) = event.strip_prefix(&prefix)?.split_once(" tiforth in=")?;
        Some(root.parse().unwrap())
    };
    events.iter().find_map(member)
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
    // serial Apply inner side: Window over a keep-order reader.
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
        let off = fixture.run(sql, false);
        let id = node_id(&off.table, kind);
        assert_eq!(off.rows, go_rows, "{name}: route off");
        assert_eq!(route_opens(&off.events, id), 0, "{name}: {:#?}", off.events);
        let before = tiforth_sql_projection::inner::build_counts();
        let on = fixture.run(sql, true);
        // The route is taken at each open of the node.
        assert_eq!(
            route_opens(&on.events, id),
            opens,
            "{name}: {:#?}",
            on.events
        );
        assert_eq!(on.rows, go_rows, "{name}: route on");
        if name == "apply_stream_agg_sum" {
            let after = tiforth_sql_projection::inner::build_counts();
            assert_eq!(after.1, before.1, "one task reads on the calling thread");
        }
    }
}

#[test]
fn parallel_apply_reopens_stream_aggregate_for_each_outer_row() {
    let fixture = Fixture::new();
    let (_, sql, _, _, go_rows) = CASES[1];
    for (switch, engine) in [(false, "native"), (true, "tiforth")] {
        let ctx = fixture.apply_ctx(true);
        let (answer, nodes, _) = answer(&fixture, sql, switch, ctx, End::Drained);
        assert_eq!(answer.rows, go_rows);
        // The StreamAgg of each worker's inner side.
        let aggs: Vec<_> = nodes.iter().filter(|n| n.operator == "StreamAgg").collect();
        assert!(aggs.len() > 1, "{nodes:#?}");
        assert!(aggs.iter().all(|agg| agg.engine == engine), "{aggs:#?}");
    }
}

/// What a statement answers: its rows, sorted, and its error's code, with its
/// warnings.
#[derive(Debug, PartialEq, Eq)]
struct Answer {
    rows: Vec<String>,
    error: Option<u16>,
    warnings: Vec<(u16, String)>,
}

/// How a run of [`answer`] ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    /// With its last row or its error.
    Drained,
    /// With a KILL after its first chunk.
    Killed,
    /// With a close after its first chunk.
    Closed,
}

/// `sql` run to `end` with what its nodes record and the opens of its trace.
/// The statement holds no memory and no disk after its close.
fn answer(
    fixture: &Fixture,
    sql: &str,
    switch: bool,
    ctx: crate::StmtContext,
    end: End,
) -> (Answer, Vec<tiforth_routes::Row>, Vec<String>) {
    let ctx = ctx.with_tiforth_enabled(switch);
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("not a query: {sql}")
    };
    let mut plan = crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx)
        .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    crate::mem_table_retrieval::prepare_execution_plan(&mut plan, &fixture.catalog, &ctx).unwrap();
    let mut rows = vec![];
    let ((result, nodes), events) = crate::host_parity::record_events(|| {
        tiforth_routes::capture::rows(|| {
            let mut executor = build_root(&plan, &fixture.catalog, &ctx).unwrap();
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
                    match end {
                        End::Drained => {}
                        End::Killed => ctx
                            .statement_memory()
                            .sql_killer()
                            .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted),
                        End::Closed => return Ok(()),
                    }
                }
            };
            let result = drain();
            executor.close().unwrap();
            result
        })
    });
    rows.sort();
    let warnings = ctx.take_warnings();
    let mut warnings: Vec<_> = warnings
        .iter()
        .map(|warning| (warning.code(), warning.message().to_string()))
        .collect();
    warnings.sort();
    let memory = ctx.statement_memory();
    assert_eq!(memory.stmt_disk_tracker().bytes_consumed(), 0, "{sql}");
    memory.finish_statement();
    assert_eq!(memory.bytes_consumed(), 0, "{sql}");
    let error = result
        .err()
        .map(|error| DriverError::from(error).to_mysql_error().code);
    let answer = Answer {
        rows,
        error,
        warnings,
    };
    (answer, nodes, events)
}

/// The nodes of `rows` that ran natively.
fn native_nodes(rows: &[tiforth_routes::Row]) -> Vec<String> {
    let native = rows
        .iter()
        .filter(|row| row.engine == "native")
        .filter(|row| !row.node.contains('/'));
    native
        .map(|row| format!("{}_{} {:?}", row.operator, row.node, row.reason))
        .collect()
}

/// Statements whose Apply runs its inner side for each row of `t`, the
/// operators TiForth runs there, and their rows, worked out by hand.
const INNER_SIDES: &[(&str, &[&str], &[&str])] = &[
    // The outer row in an aggregate's argument.
    (
        "SELECT a, (SELECT /*+ NO_DECORRELATE() HASH_AGG() */ SUM(v + t.a) FROM u WHERE u.a = t.a) FROM t",
        &["HashAgg"],
        &["1 11", "2 45", "3 102", "4 <nil>", "5 111"],
    ),
    // An aggregate keeps no value of the outer row before.
    (
        "SELECT a, (SELECT /*+ NO_DECORRELATE() HASH_AGG() */ SUM(DISTINCT b) FROM u WHERE u.a = t.a) FROM t",
        &["HashAgg"],
        &["1 1", "2 5", "3 10", "4 <nil>", "5 2"],
    ),
    (
        "SELECT a, (SELECT /*+ NO_DECORRELATE() HASH_JOIN(u, pk) */ SUM(pk.v) FROM u JOIN pk ON u.b = pk.k WHERE u.a = t.a) FROM t",
        &["HashJoin"],
        &["1 100", "2 900", "3 100", "4 <nil>", "5 1000"],
    ),
    (
        "SELECT a, (SELECT /*+ NO_DECORRELATE() MERGE_JOIN(u, pk) */ SUM(pk.v) FROM u JOIN pk ON u.b = pk.k WHERE u.a = t.a) FROM t",
        &["MergeJoin"],
        &["1 100", "2 900", "3 100", "4 <nil>", "5 1000"],
    ),
    // No row and one, of a column that is NOT NULL below the MaxOneRow.
    (
        "SELECT a, (SELECT /*+ NO_DECORRELATE() */ id FROM pk WHERE pk.k = t.a AND pk.v <> 200) FROM t",
        &["MaxOneRow"],
        &["1 10", "2 30", "3 40", "4 <nil>", "5 <nil>"],
    ),
    (
        "SELECT a, (SELECT /*+ NO_DECORRELATE() */ v + t.a FROM u WHERE u.a = t.a AND u.b = 1) FROM t",
        &["MaxOneRow", "Projection"],
        &["1 11", "2 <nil>", "3 33", "4 <nil>", "5 <nil>"],
    ),
    // No group and one.
    (
        "SELECT a, (SELECT /*+ NO_DECORRELATE() HASH_AGG() */ SUM(v) FROM u WHERE u.a = t.a GROUP BY w) FROM t",
        &["MaxOneRow", "HashAgg"],
        &["1 10", "2 41", "3 93", "4 <nil>", "5 101"],
    ),
    (
        "SELECT a, (SELECT /*+ NO_DECORRELATE() STREAM_AGG() */ SUM(v) FROM u WHERE u.a = t.a GROUP BY w) FROM t",
        &["MaxOneRow", "StreamAgg"],
        &["1 10", "2 41", "3 93", "4 <nil>", "5 101"],
    ),
    // The inner side ends with its first row.
    (
        "SELECT a, (SELECT /*+ NO_DECORRELATE() */ v FROM u WHERE u.a = t.a ORDER BY b DESC, v LIMIT 1) FROM t",
        &["TopN"],
        &["1 10", "2 21", "3 32", "4 <nil>", "5 50"],
    ),
    (
        "SELECT a FROM t WHERE EXISTS (SELECT /*+ NO_DECORRELATE() HASH_AGG() */ SUM(v) FROM u WHERE u.a = t.a GROUP BY w HAVING SUM(v) > t.b)",
        &["Selection", "HashAgg"],
        &["2", "3", "5"],
    ),
];

#[test]
fn an_apply_runs_its_inner_side_in_tiforth_for_each_outer_row() {
    let fixture = Fixture::new();
    for &(sql, operators, expected) in INNER_SIDES {
        for (parallel, cache) in [(false, 0), (false, 1 << 30), (true, 0), (true, 1 << 30)] {
            let at = format!("parallel {parallel}, cache {cache}: {sql}");
            let ctx = || {
                fixture
                    .apply_ctx(parallel)
                    .with_vars(|vars| vars.apply_cache_capacity = cache)
            };
            let (off, _, native) = answer(&fixture, sql, false, ctx(), End::Drained);
            assert_eq!(off.rows, expected, "{at}");
            assert_eq!(off.error, None, "{at}");
            let (on, nodes, events) = answer(&fixture, sql, true, ctx(), End::Drained);
            assert_eq!(on, off, "{at}");
            assert_eq!(native_nodes(&nodes), Vec::<String>::new(), "{at}");
            for &operator in operators {
                let node = nodes
                    .iter()
                    .find(|row| row.operator == operator && row.engine == "tiforth")
                    .unwrap_or_else(|| panic!("{at}: no {operator} in TiForth"));
                // The trace has the opens of this thread.
                if !parallel {
                    let opened = format!("open_plan {} ", node.node);
                    let opens = |events: &[String]| {
                        events.iter().filter(|e| e.starts_with(&opened)).count()
                    };
                    assert_eq!(opens(&events), opens(&native), "{at}: {operator}");
                    assert_eq!(opens(&events), 5, "{at}: {operator}");
                }
            }
        }
    }
}

/// The error of outer row 5, and the warnings of outer row 2. The rows before
/// the error are answered whatever the chunk size, where the native Apply
/// answers its full chunks only (`docs/requirements.md` of the core).
#[test]
fn an_apply_inner_side_fails_and_warns_at_its_outer_row() {
    let fixture = Fixture::new();
    let overflow = "SELECT a, (SELECT /*+ NO_DECORRELATE() HASH_AGG() */ MAX(9223372036854775707 + u.v * t.a) FROM u WHERE u.a = t.a) FROM t";
    let warning = "SELECT a, (SELECT /*+ NO_DECORRELATE() HASH_AGG() */ SUM(u.v / (t.a - 2)) FROM u WHERE u.a = t.a) FROM t";
    for parallel in [false, true] {
        let ctx = || {
            fixture
                .apply_ctx(parallel)
                .with_vars(|vars| vars.apply_cache_capacity = 0)
        };
        for chunk in [1, 32] {
            let ctx = || ctx().with_executor_chunk_sizes(chunk, chunk);
            let at = format!("parallel {parallel}, chunk {chunk}");
            let (off, ..) = answer(&fixture, overflow, false, ctx(), End::Drained);
            let (on, nodes, _) = answer(&fixture, overflow, true, ctx(), End::Drained);
            assert_eq!(off.error, Some(1690), "{at}");
            assert_eq!(on.error, off.error, "{at}");
            assert_eq!(native_nodes(&nodes), Vec::<String>::new(), "{at}");
            // Parallel workers answer their rows in no order.
            if !parallel {
                let before = [
                    "1 9223372036854775717",
                    "2 9223372036854775749",
                    "3 9223372036854775803",
                    "4 <nil>",
                ];
                assert_eq!(on.rows, before, "{at}");
                assert_eq!(off.rows, before[..if chunk == 1 { 4 } else { 0 }], "{at}");
            }
            let (off, ..) = answer(&fixture, warning, false, ctx(), End::Drained);
            let (on, nodes, _) = answer(&fixture, warning, true, ctx(), End::Drained);
            assert_eq!(off.warnings.len(), 2, "{at}: {off:?}");
            assert_eq!(on, off, "{at}");
            assert_eq!(native_nodes(&nodes), Vec::<String>::new(), "{at}");
        }
    }
}

/// The outer row whose subquery has a second row fails the statement, also
/// where that is a second group.
#[test]
fn an_apply_inner_side_of_two_rows_fails() {
    let fixture = Fixture::new();
    for (sql, member) in [
        ("SELECT a, (SELECT /*+ NO_DECORRELATE() */ v + t.a FROM u WHERE u.a = t.a) FROM t", "Projection"),
        ("SELECT a, (SELECT /*+ NO_DECORRELATE() HASH_AGG() */ SUM(v) FROM u WHERE u.a = t.a GROUP BY b) FROM t", "HashAgg"),
        ("SELECT a, (SELECT /*+ NO_DECORRELATE() STREAM_AGG() */ SUM(v) FROM u WHERE u.a = t.a GROUP BY b) FROM t", "StreamAgg"),
    ] {
        for parallel in [false, true] {
            let at = format!("parallel {parallel}: {sql}");
            let ctx = || fixture.apply_ctx(parallel).with_executor_chunk_sizes(1, 1);
            let (off, ..) = answer(&fixture, sql, false, ctx(), End::Drained);
            let (on, nodes, _) = answer(&fixture, sql, true, ctx(), End::Drained);
            assert_eq!(off.error, Some(1242), "{at}");
            assert_eq!(on.error, off.error, "{at}");
            // Parallel workers answer their rows in no order.
            if !parallel {
                assert_eq!(on, off, "{at}");
            }
            assert_eq!(native_nodes(&nodes), Vec::<String>::new(), "{at}");
            let find = |operator: &str| nodes.iter().find(|row| row.operator == operator);
            let root = find("MaxOneRow").unwrap_or_else(|| panic!("{at}: no MaxOneRow"));
            assert_eq!(root.folded_into, None, "{at}");
            let member = find(member).unwrap_or_else(|| panic!("{at}: no {member}"));
            assert_eq!(member.folded_into.as_ref(), Some(&root.node), "{at}");
        }
    }
}

/// A KILL or a close while the Apply holds outer rows leaves nothing behind
/// ([`answer`]).
#[test]
fn an_apply_ends_early_with_its_inner_side_in_tiforth() {
    let fixture = Fixture::new();
    for &(sql, ..) in INNER_SIDES {
        for parallel in [false, true] {
            for end in [End::Killed, End::Closed] {
                let ctx = fixture.apply_ctx(parallel).with_executor_chunk_sizes(1, 1);
                let (on, ..) = answer(&fixture, sql, true, ctx, end);
                let error = (end == End::Killed).then_some(1317);
                assert_eq!(on.error, error, "parallel {parallel}, {end:?}: {sql}");
            }
        }
    }
}

/// A recursive part's operators open for each round, over the rows of the
/// round before.
#[test]
fn a_recursive_part_runs_in_tiforth_for_each_round() {
    let fixture = Fixture::new();
    let cases: &[(&str, &[&str])] = &[
        (
            "WITH RECURSIVE c(n) AS (SELECT a FROM t WHERE a = 1 UNION ALL SELECT /*+ HASH_JOIN(c, t) */ t.a + 1 FROM c JOIN t ON t.a = c.n WHERE c.n < 5) SELECT n FROM c",
            &["1", "2", "3", "4", "5"],
        ),
        // A round's rows feed the next one: two rows of `u` for some.
        (
            "WITH RECURSIVE c(n, v) AS (SELECT a, v FROM t WHERE a = 2 UNION ALL SELECT /*+ HASH_JOIN(c, u) */ u.b, u.v FROM c JOIN u ON u.a = c.n WHERE u.b > c.n) SELECT n, v FROM c",
            &["2 2", "3 21", "4 31", "5 32"],
        ),
        (
            "WITH RECURSIVE c(n) AS (SELECT a FROM t WHERE a = 1 UNION SELECT c.n + 1 FROM c WHERE c.n < 5 AND EXISTS (SELECT /*+ NO_DECORRELATE() */ 1 FROM u WHERE u.b = c.n)) SELECT n FROM c",
            &["1", "2", "3", "4", "5"],
        ),
    ];
    for &(sql, expected) in cases {
        let ctx = || {
            fixture
                .apply_ctx(false)
                .with_vars(|vars| vars.apply_cache_capacity = 0)
        };
        let (off, ..) = answer(&fixture, sql, false, ctx(), End::Drained);
        assert_eq!(off.rows, expected, "{sql}");
        let (on, nodes, _) = answer(&fixture, sql, true, ctx(), End::Drained);
        assert_eq!(on, off, "{sql}");
        assert_eq!(native_nodes(&nodes), Vec::<String>::new(), "{sql}");
    }
}

/// The first Apply of `plan`.
fn apply_in(
    plan: &mut PhysicalPlan,
) -> Option<&mut tidb_planner_core_operator_physicalop::PhysicalApply> {
    match plan {
        PhysicalPlan::Apply(apply) => Some(apply),
        _ => plan.base_mut().children_mut().iter_mut().find_map(apply_in),
    }
}

/// `inner` as the inner side of a serial Apply runs it, to build that side
/// alone: cut and prepared below the Apply of a whole plan.
pub(super) fn prepared_below_apply(
    inner: PhysicalPlan,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
) -> PhysicalPlan {
    let sql =
        "SELECT a, (SELECT /*+ NO_DECORRELATE() */ SUM(v) FROM u WHERE u.a = t.a) AS s FROM t";
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("not a query: {sql}")
    };
    let mut plan = crate::driver::optimize_query_stmt(&query, catalog, "test", ctx).unwrap();
    // One that TiForth takes would be bound over `inner`, which is another plan
    // than its own.
    let _native = super::tiforth_segments::Kept::native_applies();
    let apply = apply_in(&mut plan).expect("an Apply");
    let index = apply.hash_join.inner_child_idx;
    apply.hash_join.base.children_mut()[index] = inner;
    segment(&mut plan, ctx, false).unwrap();
    crate::mem_table_retrieval::prepare_execution_plan(&mut plan, catalog, ctx).unwrap();
    let apply = apply_in(&mut plan).expect("an Apply");
    apply.hash_join.base.children_mut().swap_remove(index)
}

/// The executor of `sql` as a serial Apply's inner side.
fn reopened(
    fixture: &Fixture,
    sql: &str,
    memory: &crate::StatementMemory,
) -> Box<dyn crate::Executor> {
    let ctx = fixture
        .apply_ctx_with_memory(false, memory.clone())
        .with_tiforth_enabled(true);
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("not a query: {sql}")
    };
    let plan = crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx).unwrap();
    let plan = prepared_below_apply(plan, &fixture.catalog, &ctx);
    build_root(&plan, &fixture.catalog, &ctx).unwrap()
}

// Between two openings a segment of an Apply's inner side keeps one reserve
// charged, whatever its operators, and as much of it however many rows it read
// and however often it opened. It is gone with the executor.
#[test]
fn a_reopened_segment_keeps_one_reserve() {
    use tidb_tiforth_statement::ReopenReserve;

    let mut fixture = Fixture::new();
    for table in ["few", "many"] {
        let sql = format!("CREATE TABLE {table} (a BIGINT, v BIGINT)");
        crate::run_create_table_on(&sql, &mut fixture.catalog).unwrap();
        // One short page, which one task reads, and several pages of groups.
        let (rows, groups) = if table == "few" { (3, 3) } else { (5000, 1999) };
        let rows: Vec<_> = (0..rows)
            .map(|n| format!("({}, {n})", n % groups))
            .collect();
        let sql = format!("INSERT INTO {table} VALUES {}", rows.join(","));
        let ctx = fixture.ctx();
        crate::tiforth_test_store::run_insert_on(&sql, &mut fixture.catalog, &ctx).unwrap();
    }
    for sql in [
        "SELECT v + 1 FROM t WHERE v >= 0",
        "SELECT /*+ HASH_AGG() */ a, SUM(v) FROM t GROUP BY a",
        "SELECT /*+ STREAM_AGG() */ a + 1, SUM(v) FROM t GROUP BY a HAVING SUM(v) >= 0",
        "SELECT v + 1 FROM t ORDER BY v DESC",
        "SELECT v + 1 FROM t ORDER BY v DESC LIMIT 2",
        "SELECT /*+ HASH_JOIN(l, r) */ SUM(l.v + r.v) FROM t l JOIN t r ON l.v = r.v",
    ] {
        for table in ["few", "many"] {
            let sql = sql.replace(" t ", &format!(" {table} "));
            let sql = sql
                .strip_suffix(" t")
                .map_or(sql.clone(), |sql| format!("{sql} {table}"));
            let memory = crate::StatementMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 1);
            let mut executor = reopened(&fixture, &sql, &memory);
            let consumed = || memory.stmt_tracker().bytes_consumed();
            assert_eq!(consumed(), 0, "{sql}");
            let mut rows = Vec::new();
            for opening in 0..if table == "few" { 40 } else { 10 } {
                executor.open().unwrap();
                let mut page = executor.new_chunk();
                let mut read = 0;
                // Every third is closed early.
                while {
                    executor.next(&mut page).unwrap();
                    page.num_rows() != 0
                } {
                    read += page.num_rows();
                    if opening % 3 == 1 {
                        break;
                    }
                }
                executor.close().unwrap();
                if opening % 3 != 1 {
                    rows.push(read);
                }
                let kept = consumed();
                assert!(
                    (1..=ReopenReserve::MOST).contains(&kept),
                    "{sql}, {opening}: {kept}"
                );
            }
            assert!(
                rows[0] != 0 && rows.iter().all(|read| *read == rows[0]),
                "{sql}: {rows:?}"
            );
            drop(executor);
            assert_eq!(consumed(), 0, "{sql}");
        }
    }
}

#[test]
fn apply_inner_hash_join_refunds_each_reopened_round() {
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
    let sql = "SELECT /*+ HASH_JOIN(l, r) */ l.id, r.id FROM pk l JOIN pk r ON l.k = r.k";
    let mut executor = reopened(&fixture, sql, &memory);

    // Until it is dropped, all but the reserve for its next opening.
    let assert_refunded = |kept: i64| {
        assert!((0..=kept).contains(&memory.stmt_tracker().bytes_consumed()));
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
            assert_refunded(tidb_tiforth_statement::ReopenReserve::MOST);
        }
    }
    drop(executor);
    assert_refunded(0);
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
    let cases: [(&str, &[&str]); 2] = [
        // A Projection route, opened once.
        ("SELECT v + w FROM t WHERE a > 2", &["6", "8", "10"]),
        // A Window on a serial Apply's inner side, reopened per row.
        (window_sql, window_rows),
    ];
    for (sql, rows) in cases {
        for routed in [true, false] {
            let coll = Arc::new(tidb_execdetails::runtime_stats::RuntimeStatsColl::new(None));
            let ctx = fixture
                .ctx()
                .with_executor_runtime_stats_source(Some(coll.clone()));
            let run = fixture.run_in(sql, routed, ctx);
            let (mut got, mut want) = (run.rows.clone(), rows.to_vec());
            got.sort();
            want.sort();
            assert_eq!(got, want, "{sql}");
            let reported: Vec<_> = run
                .table
                .iter()
                .filter_map(|entry| {
                    let id = entry.plan.rsplit_once('_')?.1.parse().ok()?;
                    let boundary = tiforth_route_stats::TiForthBoundary::reported(&coll, id)?;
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
/// reads one input and a segment with a HashJoin two, each closed once; a Window on
/// a serial Apply's inner side closes once per outer row, and its MaxOneRow
/// delivers one each time. With every node native, none is written.
#[test]
fn route_roots_write_their_close_records() {
    use super::tiforth_routes::capture;
    let fixture = Fixture::new();
    let (_, window_sql, _, _, _) = CASES[0];
    let projection = "SELECT v + w FROM t WHERE a > 2";
    let no_row = "SELECT v + w FROM t WHERE a > 200";
    // The HashJoin's segment is rooted at the Projection that reorders its
    // columns.
    let hash_join =
        "SELECT /*+ HASH_JOIN(l, r) */ r.id, l.k, l.id FROM lhs l JOIN rhs r ON l.k = r.k";
    // The statement, an operator of the segment, the segment's input edges,
    // whether it is reopened and whether it delivers rows.
    let cases: [(&str, &str, u64, bool, bool); 4] = [
        (projection, "Projection", 1, false, true),
        // An input that hands up no page writes no record.
        (no_row, "Projection", 0, false, false),
        (hash_join, "Projection", 2, false, true),
        (window_sql, "Window", 1, true, true),
    ];
    for (sql, operator, imports, reopened, delivers) in cases {
        let (native, closes) = capture::closes(|| fixture.run(sql, false));
        assert!(closes.is_empty(), "{sql}: native {closes:?}");
        let (run, closes) = capture::closes(|| fixture.run(sql, true));
        let (mut got, mut want) = (run.rows.clone(), native.rows.clone());
        got.sort();
        want.sort();
        assert_eq!(got, want, "{sql}");
        let id = native
            .table
            .iter()
            .find_map(|entry| {
                let (name, id) = entry.plan.rsplit_once('_')?;
                (name == operator).then(|| id.parse::<i32>().unwrap())
            })
            .unwrap_or_else(|| panic!("{sql}: no {operator} in the plan"));
        let id = root_above(&run.events, id).unwrap_or(id);
        let at_root: Vec<_> = closes
            .iter()
            .filter(|closed| closed.plan_id == id.to_string())
            .collect();
        assert!(
            !at_root.is_empty(),
            "{sql}: node {id} wrote no close record: {closes:?}"
        );
        assert_eq!(at_root.len() > 1, reopened, "{sql}: {closes:?}");
        for closed in at_root {
            assert_eq!(closed.imports, imports, "{sql}: {closed:?}");
            assert!(closed.import_pages >= imports, "{sql}: {closed:?}");
            assert_eq!(closed.import_ns > 0, imports > 0, "{sql}: {closed:?}");
            assert_eq!(closed.exports, u64::from(delivers), "{sql}: {closed:?}");
            assert_eq!(
                (closed.export_pages > 0, closed.export_ns > 0),
                (delivers, delivers),
                "{sql}: {closed:?}"
            );
        }
    }
}
