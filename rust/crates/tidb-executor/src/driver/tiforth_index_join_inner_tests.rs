//! An index join's inner side in TiForth: each inner worker keeps the
//! executors of its segments and opens them for each task
//! ([`super::tiforth_lookup`]).
//!
//! Each case runs a statement with the routes off and on, with small
//! `tidb_index_join_batch_size` so the inner workers run many tasks, and
//! compares the rows. The route receipt says what ran: the inner workers
//! record every node they build, a reader for each task and a segment once.
use super::*;
use tidb_datatype::Datum;
use tidb_execdetails::runtime_stats::RuntimeStatsColl;

const SETUP: &[&str] = &[
    "CREATE TABLE t (a BIGINT, b BIGINT, v BIGINT, w BIGINT)",
    "CREATE TABLE s (id BIGINT NOT NULL PRIMARY KEY CLUSTERED, k BIGINT, v BIGINT, w BIGINT, KEY ik (k))",
    "CREATE TABLE rp (id BIGINT NOT NULL, k BIGINT, v BIGINT, KEY ik (k)) PARTITION BY RANGE (k) (PARTITION p0 VALUES LESS THAN (100), PARTITION p1 VALUES LESS THAN (200))",
    // The first outer rows' keys reach no partition: their tasks read a TableDual.
    "INSERT INTO t VALUES (1,500,1,1),(2,600,2,2),(3,30,3,3),(4,40,4,4),(5,150,5,5),(6,60,6,6),(7,170,7,7),(8,80,8,8),(9,90,9,9),(10,10,10,10),(11,110,11,11),(12,120,12,12)",
    "INSERT INTO s VALUES (1,30,10,1),(2,40,20,2),(3,30,30,3),(4,150,40,4),(5,60,50,5),(6,170,60,6),(7,80,70,7),(8,90,80,8),(9,10,90,9),(10,110,100,10),(11,120,110,11),(12,40,120,12)",
    "INSERT INTO rp VALUES (1,30,10),(2,40,20),(3,30,30),(4,150,40),(5,60,50),(6,170,60),(7,80,70),(8,90,80),(9,10,90),(10,110,100),(11,120,110),(12,40,120)",
    "CREATE TABLE o (id BIGINT NOT NULL PRIMARY KEY CLUSTERED, k BIGINT)",
];

/// `o`'s rows: enough that the mock store answers an ordered read of `o` in
/// several response chunks, each `k` one of `s`'s.
fn o_rows() -> String {
    let keys = [30, 40, 150, 60, 170, 80, 90, 10, 110, 120];
    let rows: Vec<String> = (1..=O_ROWS)
        .map(|id| format!("({id},{})", keys[id % keys.len()]))
        .collect();
    format!("INSERT INTO o VALUES {}", rows.join(","))
}

const O_ROWS: usize = 200;

struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: tidb_store_driver_txn::cluster_storage_test_util::SharedMemStorage,
}

struct Run {
    rows: Vec<String>,
    routes: Vec<tiforth_routes::Row>,
    /// The index join's inner plan: its reader, and all its nodes.
    reader: i32,
    inner: Vec<i32>,
}

impl Run {
    fn new(rows: Vec<String>, routes: Vec<tiforth_routes::Row>, plan: &PhysicalPlan) -> Self {
        let plan = index_join_inner(plan).expect("an index join");
        let mut inner = vec![];
        collect_ids(plan, &mut inner);
        Self {
            rows,
            routes,
            reader: inner_reader(plan).expect("an inner reader"),
            inner,
        }
    }

    /// The inner nodes the workers built as the roots of TiForth segments,
    /// once each.
    fn routed_roots(&self) -> Vec<i32> {
        self.routes
            .iter()
            .filter(|row| row.engine == "tiforth" && row.folded_into.is_none())
            .filter_map(|row| row.node.parse().ok())
            .filter(|node| self.inner.contains(node))
            .collect()
    }

    /// Task readers the inner workers built.
    fn task_readers(&self) -> usize {
        let reader = self.reader.to_string();
        self.routes.iter().filter(|row| row.node == reader).count()
    }
}

#[derive(Clone, Copy)]
struct Tune {
    batch: f64,
    concurrency: f64,
}

const SMALL: Tune = Tune {
    batch: 2.0,
    concurrency: 2.0,
};

impl Fixture {
    fn new() -> Self {
        let mut fixture = Self {
            catalog: tidb_infoschema_perfschema::mock_catalog(),
            store: Default::default(),
        };
        let o = o_rows();
        for sql in SETUP.iter().copied().chain([o.as_str()]) {
            if sql.starts_with("CREATE") {
                crate::run_create_table_on(sql, &mut fixture.catalog)
                    .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            } else {
                let ctx = fixture.ctx(
                    SMALL,
                    crate::StatementMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 1),
                );
                crate::run_insert_on(sql, &mut fixture.catalog, &ctx)
                    .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            }
        }
        fixture
    }

    fn ctx(&self, tune: Tune, memory: crate::StatementMemory) -> crate::StmtContext {
        self.ctx_with_executors(tune, memory, 1.0)
    }

    /// [`Self::ctx`] with `tidb_executor_concurrency` at `executors`, the
    /// workers a parallel Apply runs.
    fn ctx_with_executors(
        &self,
        tune: Tune,
        memory: crate::StatementMemory,
        executors: f64,
    ) -> crate::StmtContext {
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = executors;
        env.session.projection_concurrency = 1.0;
        env.session.index_join_batch_size = tune.batch;
        env.session.index_lookup_join_concurrency = tune.concurrency;
        crate::StmtContext::for_query_with_memory(memory)
            .with_optimizer_cost_env(env)
            .with_projection_push_down(false)
            .with_executor_chunk_sizes(4, 4)
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_pushdown_blacklists((Arc::new(inner_filters_stay_at_the_root()), Arc::default()))
            .with_user_vars(tidb_variable::user_vars::UserVars::new())
            .with_txn_store(Box::new(self.store.clone()))
    }

    fn physical(
        &self,
        sql: &str,
        ctx: &crate::StmtContext,
    ) -> (tidb_ast::NodeBox<tidb_ast::QueryStmt>, PhysicalPlan) {
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let mut physical = crate::driver::optimize_query_stmt(&query, &self.catalog, "test", ctx)
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        prepare_execution_plan(&mut physical, &self.catalog, ctx).unwrap();
        (query, physical)
    }

    /// The statement memory of a run with the TiForth switch `on`.
    fn memory(on: bool) -> crate::StatementMemory {
        crate::StatementMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 1)
            .with_tiforth_enabled(on)
    }

    fn build(&self, sql: &str, ctx: &crate::StmtContext) -> Box<dyn Executor> {
        let (_query, physical) = self.physical(sql, ctx);
        let state = query_build_state();
        build_root(&physical, &self.catalog, ctx, state).unwrap_or_else(|e| panic!("{sql}: {e:?}"))
    }

    /// Runs `sql` with the TiForth switch `on`.
    fn run(&self, sql: &str, on: bool) -> Run {
        self.run_in(sql, &self.ctx(SMALL, Self::memory(on)))
    }

    fn run_in(&self, sql: &str, ctx: &crate::StmtContext) -> Run {
        let (rows, routes) = self.rows_and_routes(sql, ctx);
        Run::new(rows, routes, &self.physical(sql, ctx).1)
    }

    /// Its rows, and where each node of its plan ran.
    fn rows_and_routes(
        &self,
        sql: &str,
        ctx: &crate::StmtContext,
    ) -> (Vec<String>, Vec<tiforth_routes::Row>) {
        tiforth_routes::capture::rows(|| {
            let mut executor = self.build(sql, ctx);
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
            drop(executor);
            ctx.statement_memory().finish_statement();
            rows
        })
    }
}

/// `plus` and `gt` are not pushed to TiKV, so a Selection over them stays
/// above the inner reader, where TiForth can take it.
fn inner_filters_stay_at_the_root() -> tidb_expr::infer_pushdown::ExprPushDownBlacklist {
    let mut blacklist = tidb_expr::infer_pushdown::ExprPushDownBlacklist::new();
    for name in ["plus", "gt"] {
        blacklist.insert(
            name.to_owned(),
            tidb_expr::infer_pushdown::blacklist_store_mask("tikv"),
        );
    }
    blacklist
}

/// The outer side `t`, read in four parts: the mock store answers each
/// reader in one chunk whatever the required rows, so a UNION ALL keeps the
/// outer chunks, and so the index join's tasks, small.
macro_rules! outer_t {
    () => {
        "(SELECT * FROM t WHERE a <= 3 UNION ALL SELECT * FROM t WHERE a > 3 AND a <= 6 \
         UNION ALL SELECT * FROM t WHERE a > 6 AND a <= 9 UNION ALL SELECT * FROM t WHERE a > 9) t"
    };
}

// Below the macro, which it uses.
#[path = "tiforth_lookup_join_tests.rs"]
mod lookup_join;

fn text(value: &Datum) -> String {
    match value {
        Datum::Null => "<nil>".to_owned(),
        value => value.sql_string().unwrap(),
    }
}

fn sorted(mut rows: Vec<String>) -> Vec<String> {
    rows.sort();
    rows
}

/// The id of the one `kind` node in the inner plan.
fn plan_id(plan: &PhysicalPlan, kind: &str) -> Option<i32> {
    if plan.base().base.tp() == kind {
        return Some(plan.id());
    }
    plan.children()
        .iter()
        .find_map(|child| plan_id(child, kind))
}

/// The id of the reader in an index join's inner plan.
fn inner_reader(inner: &PhysicalPlan) -> Option<i32> {
    plan_id(inner, "IndexReader")
        .or_else(|| plan_id(inner, "IndexLookUp"))
        .or_else(|| plan_id(inner, "TableReader"))
}

/// The inner side of the one index join in `plan`.
fn index_join_inner(plan: &PhysicalPlan) -> Option<&PhysicalPlan> {
    match plan {
        PhysicalPlan::IndexJoin(join) => plan.children().get(join.inner_child_idx),
        PhysicalPlan::IndexHashJoin(join) => plan
            .children()
            .get(join.physical_index_join.inner_child_idx),
        _ => plan.children().iter().find_map(index_join_inner),
    }
}

/// An IndexHashJoin that keeps its outer order.
/// Its outer side reads `o` in key order, in several response chunks, so
/// its tasks keep their outer order across tasks.
const ORDERED: &str = "SELECT /*+ INL_HASH_JOIN(s), ORDER_INDEX(o, primary) */ o.id, s.v FROM o JOIN s ON o.k = s.k WHERE s.v + s.w > 25 ORDER BY o.id";

/// The one index join in `plan` keeps its outer order.
fn keeps_outer_order(plan: &PhysicalPlan) -> bool {
    match plan {
        PhysicalPlan::IndexHashJoin(join) => join.keep_outer_order,
        _ => plan.children().iter().any(keeps_outer_order),
    }
}

/// `(name, sql)`. With the routes on, the whole inner side over the reader is
/// one segment.
type Case = (&'static str, &'static str);

const CASES: &[Case] = &[
    // TableReader on the clustered key, a Selection over it.
    (
        "selection_over_table_reader",
        concat!(
            "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM ",
            outer_t!(),
            " JOIN s ON t.a = s.id WHERE s.v + s.w > 25"
        ),
    ),
    // IndexLookUp (its extra handle column read by the table side).
    (
        "selection_over_index_lookup",
        concat!(
            "SELECT /*+ INL_JOIN(s) */ t.a, s.v, s.w FROM ",
            outer_t!(),
            " JOIN s ON t.b = s.k WHERE s.v + s.w > 25"
        ),
    ),
    // IndexReader covering the key and the handle.
    (
        "selection_over_index_reader",
        concat!(
            "SELECT /*+ INL_JOIN(s) */ t.a, s.id FROM ",
            outer_t!(),
            " JOIN s ON t.b = s.k WHERE s.id + 1 > 4"
        ),
    ),
    // A Projection over a Selection: one fragment.
    (
        "projection_over_selection",
        concat!(
            "SELECT /*+ INL_JOIN(x) */ t.a, x.vw FROM ",
            outer_t!(),
            " JOIN (SELECT id, v > w AS vw FROM s WHERE v > 25) x ON t.a = x.id"
        ),
    ),
    // Arithmetic that may report (overflow).
    (
        "projection_over_reporting_selection",
        concat!(
            "SELECT /*+ INL_JOIN(x) */ t.a, x.vw FROM ",
            outer_t!(),
            " JOIN (SELECT id, v * 2 + w AS vw FROM s WHERE v + w > 25) x ON t.a = x.id"
        ),
    ),
    // A session effect, in every task.
    (
        "projection_that_sets_a_variable",
        concat!(
            "SELECT /*+ INL_JOIN(x) */ t.a, x.n FROM ",
            outer_t!(),
            " JOIN (SELECT id, @n := v AS n FROM s) x ON t.a = x.id"
        ),
    ),
    // IndexHashJoin, its outer order kept and not kept.
    (
        "index_hash_join_ordered",
        // `ORDER_INDEX` keeps the outer read in key order, so the join keeps
        // it (`keep_outer_order`) instead of sorting after.
        ORDERED,
    ),
    (
        "index_hash_join_unordered",
        concat!(
            "SELECT /*+ INL_HASH_JOIN(s) */ t.a, s.v FROM ",
            outer_t!(),
            " JOIN s ON t.b = s.k WHERE s.v + s.w > 25"
        ),
    ),
    // An outer join: unmatched outer rows take the miss path.
    (
        "left_join",
        concat!(
            "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM ",
            outer_t!(),
            " LEFT JOIN s ON t.b = s.k AND s.v + s.w > 25"
        ),
    ),
    // A dynamically pruned partitioned table: the first tasks reach no
    // partition (TableDual), later ones `_tidb_pid`-carrying readers.
    (
        "partition_first_task_dual",
        concat!(
            "SELECT /*+ INL_JOIN(rp) */ t.a, rp.v FROM ",
            outer_t!(),
            " JOIN rp ON t.b = rp.k WHERE rp.v + rp.id > 15"
        ),
    ),
    (
        "aggregate",
        concat!(
            "SELECT /*+ INL_JOIN(x) */ t.a, x.c FROM ",
            outer_t!(),
            " JOIN (SELECT k, COUNT(v + w) AS c FROM s GROUP BY k) x ON t.b = x.k"
        ),
    ),
    // A join, its other side read again by each task.
    (
        "hash_join",
        concat!(
            "SELECT /*+ INL_JOIN(x) */ t.a, x.vo FROM ",
            outer_t!(),
            " JOIN (SELECT /*+ HASH_JOIN(s, o) */ s.id, s.v + o.id AS vo FROM s JOIN o ON s.k = o.k WHERE o.id < 40) x ON t.a = x.id"
        ),
    ),
];

#[test]
fn index_join_inner_segments_match_native() {
    let fixture = Fixture::new();
    for &(name, sql) in CASES {
        let off = fixture.run(sql, false);
        assert!(!off.rows.is_empty(), "{name}: no rows");
        assert!(
            off.routed_roots().is_empty(),
            "{name}: routed with the routes off"
        );
        let on = fixture.run(sql, true);
        assert_eq!(sorted(on.rows.clone()), sorted(off.rows.clone()), "{name}");
        if sql.contains("ORDER BY") {
            assert_eq!(on.rows, off.rows, "{name}: order");
        }
        let tasks = on.task_readers();
        let ctx = fixture.ctx(SMALL, crate::StatementMemory::default());
        let (_, physical) = fixture.physical(sql, &ctx);
        assert_eq!(keeps_outer_order(&physical), sql == ORDERED, "{name}");
        let least = match name {
            "index_hash_join_ordered" => 3,
            // A worker that is free again takes the next batch with the same
            // reader, and one can take them all.
            "hash_join" => 1,
            _ => 2,
        };
        assert!(tasks >= least, "{name}: {tasks} tasks");
        // Each worker builds the segment once, for all its tasks.
        let inner_plan =
            index_join_inner(&physical).unwrap_or_else(|| panic!("{name}: no index join"));
        assert_in_one_segment(name, &on, inner_plan.id());
        assert!(on.routed_roots().len() <= 2, "{name}: {:#?}", on.routes);
    }
}

/// The inner side stays a segment of its own where the outer side has members of
/// the join's.
#[test]
fn an_inner_segment_stays_apart_from_outer_members() {
    let fixture = Fixture::new();
    for inner in [
        "(SELECT id, v AS x FROM s WHERE v + w > 25)",
        "(SELECT id, SUM(v + w) AS x FROM s GROUP BY id)",
        "(SELECT /*+ HASH_JOIN(s, o) */ s.id, s.v + o.id AS x FROM s JOIN o ON s.k = o.k WHERE o.id < 40)",
    ] {
        for outer in ["t", "(SELECT a, v + 1 AS y FROM t WHERE v + w > 0) t"] {
            let sql = format!(
                "SELECT /*+ INL_JOIN(i) */ t.a, i.x FROM {outer} JOIN {inner} i ON t.a = i.id"
            );
            let (off, on) = (fixture.run(&sql, false), fixture.run(&sql, true));
            assert!(!off.rows.is_empty(), "{sql}: no rows");
            assert_eq!(sorted(on.rows.clone()), sorted(off.rows.clone()), "{sql}");
            let ctx = fixture.ctx(SMALL, crate::StatementMemory::default());
            let (_, physical) = fixture.physical(&sql, &ctx);
            let inner = index_join_inner(&physical).unwrap_or_else(|| panic!("{sql}"));
            assert_in_one_segment(&sql, &on, inner.id());
            let unrecorded = on.routes.iter().find(|row| {
                (row.reason.as_ref()).is_some_and(|(_, cause)| *cause == "unrecorded")
            });
            assert!(unrecorded.is_none(), "{sql}: {unrecorded:?}");
        }
    }
}

/// Every worker of `run` ran its index join's inner side as the segment
/// `root` roots, and no node of it natively.
fn assert_in_one_segment(name: &str, run: &Run, root: i32) {
    let roots = run.routed_roots();
    assert!(!roots.is_empty(), "{name}: {:#?}", run.routes);
    assert!(
        roots.iter().all(|id| *id == root),
        "{name}: {roots:?} {:#?}",
        run.routes
    );
    let native = run.routes.iter().find(|row| {
        let inner = row.node.parse().is_ok_and(|id| run.inner.contains(&id));
        inner && row.engine == "native"
    });
    assert!(native.is_none(), "{name}: {native:?}");
}

/// An index join on an Apply's inner side, opened again for every Apply
/// row: its inner side reads that row's values.
#[test]
fn index_join_under_apply() {
    let fixture = Fixture::new();
    for (name, sql) in [
        (
            "uncorrelated_inner",
            "SELECT t.a, (SELECT /*+ NO_DECORRELATE(), INL_JOIN(s) */ SUM(s.v) FROM t t2 JOIN s ON t2.b = s.k WHERE s.v + s.w > 25 AND t2.a < t.a) AS x FROM t ORDER BY t.a",
        ),
        (
            "correlated_inner",
            "SELECT t.a, (SELECT /*+ NO_DECORRELATE(), INL_JOIN(s) */ SUM(s.v) FROM t t2 JOIN s ON t2.b = s.k WHERE s.v + s.w > t.a * 10) AS x FROM t ORDER BY t.a",
        ),
    ] {
        let off = fixture.run(sql, false);
        let on = fixture.run(sql, true);
        assert_eq!(on.rows, off.rows, "{name}");
        // Twelve Apply rows, each its own SUM.
        assert_eq!(off.rows.len(), 12, "{name}");
        // At least one task per Apply row with an outer row to join (the
        // first has none in `uncorrelated_inner`).
        let tasks = on.task_readers();
        assert!(tasks >= 11, "{name}: {tasks} tasks");
        assert_in_one_segment(name, &on, on.inner[0]);
    }
}

/// An operator of the inner side whose own binding refuses (#refine:#153) is
/// native for its own reason and cause, as it would be outside an index join.
#[test]
fn an_inner_refusal_is_recorded_by_the_refusing_operator() {
    let sql = concat!(
        "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM ",
        outer_t!(),
        " JOIN s ON t.b = s.k WHERE CAST(s.v + 0.5 AS DECIMAL(20,0)) > 25"
    );
    let fixture = Fixture::new();
    let switched = || fixture.ctx(SMALL, Fixture::memory(true));
    let (_, physical) = fixture.physical(sql, &switched());
    let inner =
        index_join_inner(&physical).unwrap_or_else(|| panic!("no index join in {physical:#?}"));
    fn node<'p>(plan: &'p PhysicalPlan, kind: &str) -> Option<&'p PhysicalPlan> {
        if plan.base().base.tp() == kind {
            return Some(plan);
        }
        plan.children().iter().find_map(|child| node(child, kind))
    }
    let selection =
        node(inner, "Selection").unwrap_or_else(|| panic!("no Selection in {inner:#?}"));
    match &selection.base().tiforth {
        TiForthMark::Native { reason, cause, .. } => assert_eq!(
            (*reason, &**cause),
            ("R26", "selection.catalog:castdecimalasdecimal"),
            "the refusing Selection records its own refusal"
        ),
        other => panic!("the Selection is not native for its refusal: {other:?}"),
    }
    let off = fixture.run(sql, false);
    let on = fixture.run_in(sql, &switched());
    assert_eq!(sorted(on.rows.clone()), sorted(off.rows.clone()));
    assert!(on.routed_roots().is_empty());
}

/// The inner plan ids' basic stats are the native ones: every id's loops
/// and rows. The outer join is left out: its outer worker batches by the
/// parent's required rows as it reads them, so its tasks differ run to run.
#[test]
fn inner_runtime_stats_match_native() {
    let fixture = Fixture::new();
    for &(name, sql) in CASES {
        if name == "left_join" {
            continue;
        }
        let stats = |on: bool| {
            let coll = Arc::new(RuntimeStatsColl::new(None));
            let ctx = fixture
                .ctx(
                    Tune {
                        batch: 2.0,
                        concurrency: 1.0,
                    },
                    Fixture::memory(on),
                )
                .with_executor_runtime_stats_source(Some(coll.clone()));
            let run = fixture.run_in(sql, &ctx);
            // The routed run's workers run the segment, the native run's none.
            assert_eq!(
                !run.routed_roots().is_empty(),
                on,
                "{name}: switch on: {on}"
            );
            let stats = run
                .inner
                .iter()
                .map(|&id| {
                    let info = coll.root_runtime_info(i64::from(id)).unwrap_or_default();
                    let loops = info
                        .split(", ")
                        .find_map(|part| part.strip_prefix("loops:"))
                        .map_or(0u64, |count| count.parse().unwrap());
                    (id, loops, coll.get_plan_act_rows(i64::from(id)))
                })
                .collect::<Vec<_>>();
            (stats, run.reader)
        };
        let ((mut on, reader), (mut off, _)) = (stats(true), stats(false));
        // In one task the last row of the reader's page fills the Selection's
        // chunk. Go's `SelectionExec.Next` reads its child once more before
        // it sees that the chunk is full; TiForth does not.
        if ["index_hash_join_ordered", "partition_first_task_dual"].contains(&name) {
            on.iter_mut().find(|(id, ..)| *id == reader).unwrap().1 += 1;
        }
        // Each worker of the native HashJoin fills a chunk of its own, so the
        // rows of the join and of those above it come in more chunks.
        if name == "hash_join" {
            let joined = on[0].2;
            let of_join = on.iter_mut().chain(&mut off);
            for (_, loops, _) in of_join.filter(|(.., rows)| *rows == joined) {
                *loops = 0;
            }
        }
        assert_eq!(on, off, "{name}");
    }
}

fn collect_ids(plan: &PhysicalPlan, ids: &mut Vec<i32>) {
    ids.push(plan.id());
    for child in plan.children() {
        collect_ids(child, ids);
    }
}

/// How a memory run ends.
#[derive(Clone, Copy, PartialEq, Debug)]
enum End {
    /// Read to the end, then Close.
    Full,
    /// Close after the first row, while inner workers still hold tasks
    /// and wait for their join chunks back.
    Early,
    /// KILL after the first row; Next fails, then Close.
    Kill,
}

/// The statement memory a run leaves.
#[derive(Debug, PartialEq)]
struct Left {
    /// The statement's bytes after Close.
    total: i64,
    /// [`Left::total`] less the inner readers' trackers.
    unreleased: i64,
    /// The inner readers' trackers still attached.
    reader_trackers: usize,
    /// The session's bytes after the statement ends: its end detaches the
    /// statement's tracker, with whatever the native trackers kept, from
    /// the session's.
    finished: i64,
}

/// Runs `sql` to `end`, with Close on another thread so a hang fails the
/// test instead of the run.
fn memory_run(fixture: &Fixture, sql: &'static str, on: bool, end: End) -> (Left, Run) {
    let memory = Fixture::memory(on);
    let ctx = fixture
        .ctx(
            Tune {
                batch: 1.0,
                concurrency: 2.0,
            },
            memory.clone(),
        )
        .with_executor_chunk_sizes(1, 1);
    let waits = tidb_executor_join::join::join_chunk_waits::Watch::new(memory.stmt_tracker());
    let ((), routes) = tiforth_routes::capture::rows(|| {
        let mut executor = fixture.build(sql, &ctx);
        executor.open().unwrap();
        let mut chunk = executor.new_chunk();
        executor.next(&mut chunk).unwrap();
        assert!(chunk.num_rows() > 0, "{sql}");
        match end {
            End::Full => loop {
                let mut chunk = executor.new_chunk();
                executor.next(&mut chunk).unwrap();
                if chunk.num_rows() == 0 {
                    break;
                }
            },
            // A native IndexHashJoin closes while an inner worker waits for its
            // join chunk back (IndexLookUpJoin workers never wait so).
            End::Early if sql.contains("INL_HASH_JOIN") && !on => {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
                while waits.count() == 0 {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{sql}: no inner worker waited for its join chunk"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            End::Early => {}
            End::Kill => {
                memory
                    .sql_killer()
                    .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
                let error = loop {
                    let mut chunk = executor.new_chunk();
                    match executor.next(&mut chunk) {
                        Err(error) => break error,
                        Ok(()) if chunk.num_rows() == 0 => {
                            panic!("{sql}: the killed statement finished")
                        }
                        Ok(()) => {}
                    }
                };
                let message = format!("{error:?}");
                assert!(
                    message.contains("1317") || message.contains("nterrupted"),
                    "{sql}: {message}"
                );
            }
        }
        let (closed_tx, closed_rx) = std::sync::mpsc::channel();
        let closer = std::thread::spawn(move || {
            let closed = executor.close();
            closed_tx.send((executor, closed)).unwrap();
        });
        let (executor, closed) = closed_rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .unwrap_or_else(|_| panic!("{sql} {end:?}: Close did not return"));
        closer.join().unwrap();
        if end != End::Kill {
            closed.unwrap();
        }
        drop(executor);
    });
    let run = Run::new(vec![], routes, &fixture.physical(sql, &ctx).1);
    let reader = i64::from(run.reader);
    let tracker = memory.stmt_tracker();
    let reader_trackers: Vec<_> = tracker
        .get_children_for_test()
        .into_iter()
        .filter(|child| child.label() == reader)
        .collect();
    let total = tracker.bytes_consumed();
    let unreleased = total
        - reader_trackers
            .iter()
            .map(|child| child.bytes_consumed())
            .sum::<i64>();
    let reader_trackers = reader_trackers.len();
    memory.finish_statement();
    let left = Left {
        total,
        unreleased,
        reader_trackers,
        finished: memory.session_tracker().bytes_consumed(),
    };
    (left, run)
}

/// The statements the memory runs use: each inner task reads an
/// IndexLookUp, which leaves its tracker attached to the statement after
/// Close (as native), until the statement ends.
const MEMORY_CASES: &[(&str, &str)] = &[
    (
        "index_lookup_join",
        concat!(
            "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM ",
            outer_t!(),
            " JOIN s ON t.b = s.k WHERE s.v + s.w > 5"
        ),
    ),
    ("index_hash_join_ordered", ORDERED),
    (
        "index_hash_join_unordered",
        concat!(
            "SELECT /*+ INL_HASH_JOIN(s) */ t.a, s.v FROM ",
            outer_t!(),
            " JOIN s ON t.b = s.k WHERE s.v + s.w > 5"
        ),
    ),
];

/// Read to the end, the routed statement leaves exactly what the native one
/// leaves (the timing is fixed): the inner readers' trackers and a few
/// hundred bytes of the join's own, both native, which the statement's end
/// takes off the session.
#[test]
fn full_runs_leave_the_native_memory() {
    let fixture = Fixture::new();
    for &(name, sql) in MEMORY_CASES {
        let (on, run) = memory_run(&fixture, sql, true, End::Full);
        let (off, _) = memory_run(&fixture, sql, false, End::Full);
        assert!(!run.routed_roots().is_empty(), "{name}: not routed");
        assert_eq!(on.total, off.total, "{name}: {on:?} {off:?}");
        assert_eq!((on.finished, off.finished), (0, 0), "{name}");
    }
}

/// Closed early or killed while inner workers hold tasks and wait for their
/// join chunks back (ordered and unordered IndexHashJoin, routed and
/// native): Close returns, and besides the inner readers' trackers the
/// routed statement leaves what the native one leaves. A native IndexHashJoin
/// closes only once an inner worker waits for its join chunk back. How many
/// tasks ran before Close depends on timing (two native runs of one
/// statement built 4 and 6 readers), so each run's attached reader trackers
/// are checked against the readers it built instead of across runs.
#[test]
fn early_close_and_kill_return_every_instance() {
    let fixture = Fixture::new();
    for end in [End::Early, End::Kill] {
        for &(name, sql) in MEMORY_CASES {
            let (on, run_on) = memory_run(&fixture, sql, true, end);
            let (off, run_off) = memory_run(&fixture, sql, false, end);
            assert!(
                !run_on.routed_roots().is_empty(),
                "{name} {end:?}: not routed"
            );
            assert_eq!(
                on.unreleased, off.unreleased,
                "{name} {end:?}: {on:?} {off:?}"
            );
            assert_eq!(
                on.reader_trackers,
                run_on.task_readers(),
                "{name} {end:?}: {on:?}"
            );
            assert_eq!(
                off.reader_trackers,
                run_off.task_readers(),
                "{name} {end:?}: {off:?}"
            );
            assert_eq!((on.finished, off.finished), (0, 0), "{name} {end:?}");
        }
    }
}

/// A task reader's rows, all in one page.
struct PlannedRows {
    meta: ExecutorMeta,
    rows: Vec<Vec<Datum>>,
}

impl Executor for PlannedRows {
    fn open(&mut self) -> Result<(), crate::ExecError> {
        Ok(())
    }
    fn next(&mut self, req: &mut Chunk) -> Result<(), crate::ExecError> {
        req.reset();
        for row in std::mem::take(&mut self.rows) {
            for (column, value) in row.iter().enumerate() {
                req.append_datum(column, value);
            }
        }
        Ok(())
    }
    fn close(&mut self) -> Result<(), crate::ExecError> {
        Ok(())
    }
    fn schema(&self) -> &Schema {
        self.meta.schema()
    }
    fn ret_field_types(&self) -> &[FieldType] {
        self.meta.ret_field_types()
    }
    fn init_cap(&self) -> usize {
        self.meta.init_cap()
    }
    fn max_chunk_size(&self) -> usize {
        self.meta.max_chunk_size()
    }
    fn new_chunk(&self) -> Chunk {
        self.meta.new_chunk()
    }
}

fn index_join_inner_mut(plan: &mut PhysicalPlan) -> Option<&mut PhysicalPlan> {
    let inner = match plan {
        PhysicalPlan::IndexJoin(join) => Some(join.inner_child_idx),
        PhysicalPlan::IndexHashJoin(join) => Some(join.physical_index_join.inner_child_idx),
        _ => None,
    };
    match inner {
        Some(at) => plan.base_mut().children_mut().get_mut(at),
        None => plan
            .base_mut()
            .children_mut()
            .iter_mut()
            .find_map(index_join_inner_mut),
    }
}

/// A keep-order IndexLookUp reads the table side's handle after the
/// planned columns (Go `ExtraHandleCol`, appended to the reader's schema).
/// No SQL here gives an index join's inner reader keep order (Rust TiDB
/// plans no IndexMergeJoin), so the reader plan is given one: the build
/// decision binds over the planned schema with the handle column, and a
/// task reader built from that plan (as `build_reader` builds every task's,
/// from `plan_schema`) passes the per-task field check and filters as the
/// native Selection does, the handle column passed through. The segment
/// compiles its program once for all the tasks.
#[test]
fn an_extra_handle_column_binds_and_checks_as_planned() {
    let fixture = Fixture::new();
    let (name, sql) = CASES[1];
    assert_eq!(name, "selection_over_index_lookup");
    let ctx = fixture.ctx(SMALL, Fixture::memory(true));
    let (_, mut physical) = fixture.physical(sql, &ctx);
    let inner = index_join_inner_mut(&mut physical).unwrap();
    let PhysicalPlan::Selection(_) = inner else {
        panic!("{name}: the inner root is not a Selection")
    };
    let mut handle = tidb_expr::column::Column::new(
        9_000,
        FieldType::new(tidb_datatype::FieldTypeCode::LongLong),
    );
    handle.id = tidb_model::column::EXTRA_HANDLE_ID;
    handle.orig_name = "test.s._tidb_rowid".to_owned();
    let reader = &mut inner.base_mut().children_mut()[0];
    let PhysicalPlan::IndexLookUpReader(lookup) = reader else {
        panic!("{name}: no IndexLookUp")
    };
    lookup.keep_order = true;
    lookup.extra_handle_col = Some(handle.clone());
    let mut schema = reader.schema().cloned().unwrap();
    schema.columns.push(handle);
    reader.base_mut().base.set_schema(Some(schema.clone()));
    if inner.schema().is_some() {
        inner.base_mut().base.set_schema(Some(schema.clone()));
    }
    // The cut binds the inner fragment over the plan as the test shapes it,
    // which the join's own schema does not follow.
    {
        let _native = super::tiforth_segments::Kept::native_joins();
        use tidb_planner_core_operator_physicalop::TiForthSegmenter as _;
        Segmenter::new(&ctx, StatementRole::Query)
            .cut(&mut physical)
            .unwrap();
    }
    let inner = index_join_inner(&physical).unwrap();
    assert!(
        matches!(inner.base().tiforth, TiForthMark::Root(_)),
        "the Selection over the keep-order reader binds"
    );
    let reader_plan = &inner.children()[0];
    let rows: Vec<Vec<Datum>> = (0..8i64)
        .map(|n| {
            (0..schema.columns.len() as i64)
                .map(|c| Datum::Int(n * 10 + c))
                .collect()
        })
        .collect();
    let task_reader = |rows: Vec<Vec<Datum>>| {
        Box::new(PlannedRows {
            meta: meta(&ctx, reader_plan, plan_schema(reader_plan).unwrap()),
            rows,
        }) as Box<dyn Executor>
    };
    let read = |executor: &mut dyn Executor| {
        let types = executor.ret_field_types().to_vec();
        let mut out = vec![];
        loop {
            let mut chunk = executor.new_chunk();
            executor.next(&mut chunk).unwrap();
            if chunk.num_rows() == 0 {
                return out;
            }
            for i in 0..chunk.num_rows() {
                out.push(
                    chunk
                        .get_row(i)
                        .get_datum_row(&types)
                        .iter()
                        .map(text)
                        .collect::<Vec<_>>()
                        .join(" "),
                );
            }
        }
    };
    let compiled = tiforth_sql_projection::inner::program_count();
    let first = task_reader(rows.clone());
    let mut segment =
        tiforth_lookup::WorkerSegment::new(inner, reader_plan, first.as_ref(), None, |tasks| {
            let mut state = query_build_state();
            state.task_input = Some(tasks);
            build_with_state(inner, &fixture.catalog, &ctx, &mut state)
                .map_err(|error| crate::ExecError::internal(error.to_string()))
        })
        .unwrap();
    let mut routed = segment
        .open(first)
        .expect("the planned reader passes the field check");
    let routed_rows = read(routed.as_mut());
    // A task the join abandons unread, then one more.
    drop(routed);
    drop(segment.open(task_reader(rows.clone())).unwrap());
    let mut routed = segment.open(task_reader(rows.clone())).unwrap();
    assert_eq!(read(routed.as_mut()), routed_rows);
    routed.close().unwrap();
    assert_eq!(tiforth_sql_projection::inner::program_count() - compiled, 1);
    let PhysicalPlan::Selection(selection) = inner else {
        unreachable!()
    };
    let child = task_reader(rows);
    let filters = resolve_expressions(&selection.conditions, child.schema()).unwrap();
    let mut native = SelectionExec::new(
        meta(&ctx, inner, unary_schema(inner, child.as_ref())),
        filters,
        child,
        ctx.clone(),
        ctx.statement_memory(),
    );
    native.open().unwrap();
    let native_rows = read(&mut native);
    native.close().unwrap();
    assert!(
        !native_rows.is_empty() && native_rows.len() < 8,
        "{native_rows:?}"
    );
    assert_eq!(routed_rows, native_rows);
    // The handle column comes through, last.
    assert_eq!(routed.schema().columns.len(), schema.columns.len());
    // Only a reader that left the plan's schema fails the check (an
    // internal error, never a silent rebind); `build_reader` builds every
    // task's from the plan, so none does.
    let mut planned = schema.clone();
    planned.columns.pop();
    let narrower = Box::new(PlannedRows {
        meta: meta(&ctx, reader_plan, planned),
        rows: vec![],
    });
    assert!(segment.open(narrower).is_err());
}

/// #refine:#172: a prepared statement's call over a parameter is bound once
/// for its parameter's type: its first execution binds it, before its
/// executor tree is built, though the executor copies its expressions many
/// times within it (an index join builds its inner side for each task and
/// each worker, a parallel Apply builds its inner side for each worker and
/// rebuilds its correlated ranges for each outer row); a later execution
/// with a value of the same type reuses that binding, once, and one with a
/// value of another type (a narrower DECIMAL) binds again, once. So does the
/// index join's comparison over the product: its operand's type is the
/// product's for this execution. A plan with an Apply is not cached (Go
/// `isPhysicalPlanCacheable`: "PhysicalApply plan is un-cacheable"), so each
/// of its executions optimizes it again and binds its call once. Each
/// execution binds or reuses each call exactly once: the executor's copies
/// add neither. With TiForth off nothing is bound or reused.
#[test]
fn a_prepared_execution_plans_its_parameter_calls_once() {
    let fixture = Fixture::new();
    let session = crate::SessionMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 172);
    let cache = crate::SessionPlanCache::default();
    let environment = crate::PreparedPlanCacheEnvironment::default();
    let plans = tidb_expr::plans_tiforth_calls();
    let index_join =
        "SELECT /*+ INL_JOIN(s) */ o.id, s.v FROM o JOIN s ON o.k = s.k WHERE s.v * ? > 25";
    // `s.id` is NOT NULL in the plan; its calls bind once all the same
    // (#refine:#155).
    let not_null =
        "SELECT /*+ INL_JOIN(s) */ o.id, s.v FROM o JOIN s ON o.k = s.k WHERE s.id * ? > 25";
    let apply = "SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ s.v * ? FROM s WHERE s.k = o.k ORDER BY s.id LIMIT 1) FROM o";
    let decimal =
        |text: &str| Datum::new_decimal(tidb_datatype::Decimal::from_signed_literal(text));
    let cached = [
        ("1729.25", 1),
        ("1729.75", 0),
        ("1729.5", 1),
        ("1729.25", 0),
    ];
    let uncached = [
        ("1729.25", 1),
        ("1729.75", 1),
        ("1729.5", 1),
        ("1729.25", 1),
    ];
    for (name, sql, parallel_apply, calls, executions) in [
        (
            "index_join",
            index_join,
            false,
            &["mul(", "gt("][..],
            cached,
        ),
        ("not_null", not_null, false, &["mul(", "gt("][..], cached),
        ("apply", apply, true, &["mul("][..], uncached),
    ] {
        let ctx = || {
            fixture
                .ctx_with_executors(SMALL, session.statement(), 2.0)
                .with_parallel_apply(parallel_apply)
        };
        let stmt = tidb_parser::parse(sql).unwrap();
        let plan = Arc::new(
            crate::build_prepared_select_plan(&stmt, 1, &fixture.catalog, "test", &ctx())
                .unwrap_or_else(|| panic!("{name}: not a prepared SELECT")),
        );
        for (execution, (value, binds)) in executions.into_iter().enumerate() {
            let ctx = ctx();
            let before = tidb_expr::tiforth_binding::execution_plans().len();
            let reused_before = tidb_expr::tiforth_binding::execution_reuses().len();
            let bound = plan
                .bind(
                    &cache,
                    &[decimal(value)],
                    &fixture.catalog,
                    "test",
                    &ctx,
                    &environment,
                )
                .unwrap_or_else(|| panic!("{name}: execution {execution} did not bind"));
            let ((_, rows), routes) = tiforth_routes::capture::rows(|| {
                crate::run_prepared_select_for_test(&bound, &fixture.catalog, "test", &ctx)
                    .unwrap_or_else(|e| panic!("{name}: {e:?}"))
            });
            ctx.statement_memory().finish_statement();
            let planned: Vec<String> = tidb_expr::tiforth_binding::execution_plans()[before..]
                .iter()
                .filter(|text| text.contains(value))
                .cloned()
                .collect();
            let reused: Vec<String> = tidb_expr::tiforth_binding::execution_reuses()
                [reused_before..]
                .iter()
                .filter(|text| text.contains(value))
                .cloned()
                .collect();
            for call in calls {
                let count =
                    |texts: &[String]| texts.iter().filter(|text| text.starts_with(call)).count();
                // The template bound the comparison over the product's
                // declared type, which is the layout it has.
                let binds = if *call == "gt(" && execution == 0 {
                    0
                } else {
                    binds
                };
                // One bind or one reuse for each call in each execution.
                assert_eq!(
                    (count(&planned), count(&reused)),
                    if plans { (binds, 1 - binds) } else { (0, 0) },
                    "{name} #{execution} {value} {call}: bound {planned:?}, reused {reused:?}"
                );
            }
            assert!(
                planned
                    .iter()
                    .chain(&reused)
                    .all(|text| calls.iter().any(|call| text.starts_with(call))),
                "{name} #{execution}: bound {planned:?}, reused {reused:?}"
            );
            // The expressions were copied more than once in this execution.
            match name {
                "index_join" | "not_null" => {
                    // The inner reader is built for each task, every other
                    // node of the join once.
                    let built = |node: &str| routes.iter().filter(|row| row.node == node).count();
                    let tasks = routes.iter().map(|row| built(&row.node)).max().unwrap();
                    assert!(tasks > 2, "{name} #{execution}: {tasks} inner tasks");
                    assert!(!rows.is_empty(), "{name}");
                }
                _ => assert_eq!(rows.len(), O_ROWS, "{name}"),
            }
        }
    }
}
