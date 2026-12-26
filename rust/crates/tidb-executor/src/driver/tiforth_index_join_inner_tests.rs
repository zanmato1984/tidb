//! An index join's inner Selection/Projection chain over each task's reader
//! as one TiForth fragment per inner worker (#36, design
//! #tiforth-general:#31 S2/S3).
//!
//! Each case runs a statement with the routes off and on, with small
//! `tidb_index_join_batch_size` so the inner workers run many tasks, and
//! compares the rows. The route is decided when the join is built: with the
//! routes on, every task of a routed case runs the fragment
//! (`TiForth SQL index join task` events, one per task reader) and no task
//! of a native case does.
use super::tiforth_route_edge::record;
use super::*;
use tidb_datatype::Datum;
use tidb_execdetails::runtime_stats::RuntimeStatsColl;
use tidb_sessionctx::explain_format::ExplainFormat;

const OFF: &[Route] = &[];

const ON: &[Route] = &[Route::Projection, Route::Selection];

const SELECTION_ONLY: &[Route] = &[Route::Selection];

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
    table: Vec<record::Entry>,
    events: Vec<String>,
}

impl Run {
    /// Tasks that ran the fragment rooted at `root` (any root when `None`).
    fn routed_tasks(&self, root: Option<i32>) -> usize {
        self.events
            .iter()
            .filter(
                |event| match event.strip_prefix("TiForth SQL index join task root=") {
                    Some(id) => root.is_none_or(|root| id == root.to_string()),
                    None => false,
                },
            )
            .count()
    }

    /// Task readers the inner workers built.
    fn task_readers(&self) -> usize {
        self.events
            .iter()
            .filter(|event| event.starts_with("index join task reader="))
            .count()
    }

    /// The fragment root the build decided (`IndexJoinShape::of`).
    fn fragment_root(&self) -> Option<i32> {
        self.events.iter().find_map(|event| {
            let rest = event.strip_prefix("TiForth SQL index join inner fragment root=")?;
            rest.split_once(' ')?.0.parse().ok()
        })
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

    /// The statement memory of a run with `grants`: its TiForth switch on
    /// exactly when any route is granted, since the plan-time cut reads the
    /// statement's switch, not the build's grants (#refine:#189).
    fn memory(grants: &[Route]) -> crate::StatementMemory {
        crate::StatementMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 1)
            .with_tiforth_enabled(!grants.is_empty())
    }

    fn build(
        &self,
        sql: &str,
        grants: &[Route],
        ctx: &crate::StmtContext,
    ) -> (Box<dyn Executor>, Vec<record::Entry>) {
        // A run with routes granted and the switch off would cut every node
        // native and pass by running natively.
        assert_eq!(
            ctx.tiforth_enabled(),
            !grants.is_empty(),
            "{sql}: the statement's switch does not follow the grants"
        );
        let (query, physical) = self.physical(sql, ctx);
        let state = query_build_state_with(ctx, grants);
        let (built, table) = record::entries(|| build_root(&physical, &self.catalog, ctx, state));
        (built.unwrap_or_else(|e| panic!("{sql}: {e:?}")), table)
    }

    fn run(&self, sql: &str, grants: &[Route]) -> Run {
        let ctx = self.ctx(SMALL, Self::memory(grants));
        self.run_in(sql, grants, &ctx)
    }

    fn run_in(&self, sql: &str, grants: &[Route], ctx: &crate::StmtContext) -> Run {
        let ((rows, table), events) = crate::host_parity::record_events(|| {
            let (mut executor, table) = self.build(sql, grants, ctx);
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
            (rows, table)
        });
        Run {
            rows,
            table,
            events,
        }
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

/// `(name, sql, the fragment root's kind under the routes on, if routed)`.
type Case = (&'static str, &'static str, Option<&'static str>);

const CASES: &[Case] = &[
    // TableReader on the clustered key, a Selection over it.
    (
        "selection_over_table_reader",
        concat!(
            "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM ",
            outer_t!(),
            " JOIN s ON t.a = s.id WHERE s.v + s.w > 25"
        ),
        Some("Selection"),
    ),
    // IndexLookUp (its extra handle column read by the table side).
    (
        "selection_over_index_lookup",
        concat!(
            "SELECT /*+ INL_JOIN(s) */ t.a, s.v, s.w FROM ",
            outer_t!(),
            " JOIN s ON t.b = s.k WHERE s.v + s.w > 25"
        ),
        Some("Selection"),
    ),
    // IndexReader covering the key and the handle.
    (
        "selection_over_index_reader",
        concat!(
            "SELECT /*+ INL_JOIN(s) */ t.a, s.id FROM ",
            outer_t!(),
            " JOIN s ON t.b = s.k WHERE s.id + 1 > 4"
        ),
        Some("Selection"),
    ),
    // A Projection over a Selection: one fragment.
    (
        "projection_over_selection",
        concat!(
            "SELECT /*+ INL_JOIN(x) */ t.a, x.vw FROM ",
            outer_t!(),
            " JOIN (SELECT id, v > w AS vw FROM s WHERE v > 25) x ON t.a = x.id"
        ),
        Some("Projection"),
    ),
    // Arithmetic may report (overflow), so the Projection cannot take the
    // Selection's output inside one fragment: the Selection over the
    // reader is the fragment and the Projection above stays native, as at
    // a recursive CTE's entry.
    (
        "projection_over_reporting_selection",
        concat!(
            "SELECT /*+ INL_JOIN(x) */ t.a, x.vw FROM ",
            outer_t!(),
            " JOIN (SELECT id, v * 2 + w AS vw FROM s WHERE v + w > 25) x ON t.a = x.id"
        ),
        Some("Selection"),
    ),
    // IndexHashJoin, its outer order kept and not kept.
    (
        "index_hash_join_ordered",
        // `ORDER_INDEX` keeps the outer read in key order, so the join keeps
        // it (`keep_outer_order`) instead of sorting after.
        ORDERED,
        Some("Selection"),
    ),
    (
        "index_hash_join_unordered",
        concat!(
            "SELECT /*+ INL_HASH_JOIN(s) */ t.a, s.v FROM ",
            outer_t!(),
            " JOIN s ON t.b = s.k WHERE s.v + s.w > 25"
        ),
        Some("Selection"),
    ),
    // An outer join: unmatched outer rows take the miss path.
    (
        "left_join",
        concat!(
            "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM ",
            outer_t!(),
            " LEFT JOIN s ON t.b = s.k AND s.v + s.w > 25"
        ),
        Some("Selection"),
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
        Some("Selection"),
    ),
    // An aggregate between the chain and the reader keeps the inner side native.
    (
        "aggregate_stays_native",
        concat!(
            "SELECT /*+ INL_JOIN(x) */ t.a, x.c FROM ",
            outer_t!(),
            " JOIN (SELECT k, COUNT(v + w) AS c FROM s GROUP BY k) x ON t.b = x.k"
        ),
        None,
    ),
];

#[test]
fn index_join_inner_fragments_match_native() {
    let fixture = Fixture::new();
    for &(name, sql, routed) in CASES {
        let off = fixture.run(sql, OFF);
        assert!(!off.rows.is_empty(), "{name}: no rows");
        assert_eq!(
            off.routed_tasks(None),
            0,
            "{name}: routed with the routes off"
        );
        let on = fixture.run(sql, ON);
        assert_eq!(sorted(on.rows.clone()), sorted(off.rows.clone()), "{name}");
        if sql.contains("ORDER BY") {
            assert_eq!(on.rows, off.rows, "{name}: order");
        }
        // The inner edge admits Projection and Selection, reopened, on a lane.
        let inner = on
            .table
            .iter()
            .find(|entry| entry.edge.open == super::tiforth_route_edge::Open::Reopened)
            .unwrap_or_else(|| panic!("{name}: no inner edge in {:#?}", on.table));
        assert_eq!(
            inner.edge.pull,
            super::tiforth_route_edge::Pull::Lane,
            "{name}"
        );
        let tasks = on.task_readers();
        let ctx = fixture.ctx(SMALL, crate::StatementMemory::default());
        let (_, physical) = fixture.physical(sql, &ctx);
        assert_eq!(keeps_outer_order(&physical), sql == ORDERED, "{name}");
        assert!(
            tasks >= if sql == ORDERED { 3 } else { 2 },
            "{name}: {tasks} tasks"
        );
        match routed {
            Some(kind) => {
                let inner_plan =
                    index_join_inner(&physical).unwrap_or_else(|| panic!("{name}: no index join"));
                let root = plan_id(inner_plan, kind).unwrap_or_else(|| panic!("{name}: no {kind}"));
                assert_eq!(on.fragment_root(), Some(root), "{name}: {:#?}", on.events);
                // Every task runs the fragment.
                assert_eq!(on.routed_tasks(Some(root)), tasks, "{name}");
            }
            None => {
                assert_eq!(on.fragment_root(), None, "{name}");
                assert_eq!(on.routed_tasks(None), 0, "{name}");
            }
        }
    }
}

/// An index join on an Apply's inner side, opened again for every Apply
/// row. With no correlated column in the inner chain, every task of every
/// open runs the fragment; an inner Selection over the Apply's correlated
/// column keeps the inner side native (the fragment binds no correlated
/// value), so each Apply row filters by its own value.
#[test]
fn index_join_under_apply() {
    let fixture = Fixture::new();
    for (name, sql, routed) in [
        (
            "uncorrelated_inner",
            "SELECT t.a, (SELECT /*+ NO_DECORRELATE(), INL_JOIN(s) */ SUM(s.v) FROM t t2 JOIN s ON t2.b = s.k WHERE s.v + s.w > 25 AND t2.a < t.a) AS x FROM t ORDER BY t.a",
            true,
        ),
        (
            "correlated_inner",
            "SELECT t.a, (SELECT /*+ NO_DECORRELATE(), INL_JOIN(s) */ SUM(s.v) FROM t t2 JOIN s ON t2.b = s.k WHERE s.v + s.w > t.a * 10) AS x FROM t ORDER BY t.a",
            false,
        ),
    ] {
        let off = fixture.run(sql, OFF);
        let on = fixture.run(sql, ON);
        assert_eq!(on.rows, off.rows, "{name}");
        // Twelve Apply rows, each its own SUM.
        assert_eq!(off.rows.len(), 12, "{name}");
        // At least one task per Apply row with an outer row to join (the
        // first has none in `uncorrelated_inner`).
        let tasks = on.task_readers();
        assert!(tasks >= 11, "{name}: {tasks} tasks");
        if routed {
            assert!(on.fragment_root().is_some(), "{name}");
            assert_eq!(on.routed_tasks(None), tasks, "{name}");
        } else {
            assert_eq!(on.fragment_root(), None, "{name}");
            assert_eq!(on.routed_tasks(None), 0, "{name}");
        }
    }
}

/// An inner chain that binds no fragment because its bottom operator's own
/// binding refused (#refine:#153): the plan-time cut marks that operator
/// native under its own refusal's reason and cause, as it would outside an
/// index join, not under its parent's or the inner side's R14. Here the
/// refusal is the Apply's correlated column in the inner Selection, the only
/// inner operator: an index join's inner side is opened by its own workers,
/// which read no outer row of the Apply.
#[test]
fn an_inner_refusal_is_recorded_by_the_refusing_operator() {
    let sql = "SELECT t.a, (SELECT /*+ NO_DECORRELATE(), INL_JOIN(s) */ SUM(s.v) FROM t t2 JOIN s ON t2.b = s.k WHERE s.v + s.w > t.a * 10) AS x FROM t ORDER BY t.a";
    let fixture = Fixture::new();
    let switched = || fixture.ctx(SMALL, Fixture::memory(ON));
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
            ("R28", "selection.expression_variant"),
            "the refusing Selection records its own refusal"
        ),
        other => panic!("the correlated Selection is not native for its refusal: {other:?}"),
    }
    // No inner fragment, so no inner node is a segment root or member.
    assert!(tiforth_sql_projection::inner::IndexJoinShape::of(inner).is_none());
    let off = fixture.run(sql, OFF);
    let on = fixture.run_in(sql, ON, &switched());
    assert_eq!(on.rows, off.rows);
    assert_eq!(on.routed_tasks(None), 0);
}

/// A build's grants no longer narrow an inner fragment: the plan-time cut
/// decides Selections and Projections from the statement's switch alone
/// (#refine:#189 D6), so with only the Selection route granted the
/// Projection over the Selection is still the fragment's root, and every
/// task runs it.
#[test]
fn build_grants_do_not_narrow_the_inner_fragment() {
    let fixture = Fixture::new();
    let (name, sql, routed) = CASES[3];
    assert_eq!(
        (name, routed),
        ("projection_over_selection", Some("Projection"))
    );
    let off = fixture.run(sql, OFF);
    let on = fixture.run(sql, SELECTION_ONLY);
    assert_eq!(sorted(on.rows.clone()), sorted(off.rows));
    let ctx = fixture.ctx(SMALL, crate::StatementMemory::default());
    let (_, physical) = fixture.physical(sql, &ctx);
    let projection = plan_id(index_join_inner(&physical).unwrap(), "Projection").unwrap();
    assert_eq!(on.fragment_root(), Some(projection));
    assert!(on.task_readers() > 0);
    assert_eq!(on.routed_tasks(Some(projection)), on.task_readers());
}

/// Each case's inner reader loops, `(routed, native)`. Go's
/// `SelectionExec.Next` pulls its child again after the child returned no
/// row, on the Next after a page that ended short of a full chunk; the
/// fragment reads its reader to the end once. So a task whose last page is
/// short makes one more native reader call (2 against 3 for the one-page
/// tasks here; one more per task in the ordered case, whose 7 tasks read
/// several pages each); the top-level Selection route has the same
/// difference.
const READER_LOOPS: &[(&str, (u64, u64))] = &[
    ("selection_over_table_reader", (8, 12)),
    ("selection_over_index_lookup", (8, 12)),
    ("selection_over_index_reader", (8, 11)),
    ("projection_over_selection", (8, 12)),
    ("projection_over_reporting_selection", (8, 12)),
    ("index_hash_join_ordered", (28, 35)),
    ("index_hash_join_unordered", (8, 12)),
    ("partition_first_task_dual", (8, 12)),
];

/// The inner plan ids' basic stats are the native ones: every id's loops
/// and rows, except the reader's loops, which are [`READER_LOOPS`]. The
/// outer join is left out: its outer worker batches by the parent's
/// required rows as it reads them, so its tasks differ run to run.
#[test]
fn inner_runtime_stats_match_native() {
    let fixture = Fixture::new();
    for &(name, sql, routed) in CASES {
        if routed.is_none() || name == "left_join" {
            continue;
        }
        let stats = |grants: &[Route]| {
            let coll = Arc::new(RuntimeStatsColl::new(None));
            let ctx = fixture
                .ctx(
                    Tune {
                        batch: 2.0,
                        concurrency: 1.0,
                    },
                    Fixture::memory(grants),
                )
                .with_executor_runtime_stats_source(Some(coll.clone()));
            let run = fixture.run_in(sql, grants, &ctx);
            // The routed run's tasks run the fragment, the native run's none.
            assert_eq!(
                run.routed_tasks(None) > 0,
                !grants.is_empty(),
                "{name}: grants {grants:?}"
            );
            let (_, physical) = fixture.physical(sql, &ctx);
            let inner = index_join_inner(&physical).unwrap();
            let reader = inner_reader(inner).unwrap_or_else(|| panic!("{name}: no reader"));
            let mut ids = vec![];
            collect_ids(inner, &mut ids);
            let stats = ids
                .into_iter()
                .map(|id| {
                    let info = coll.root_runtime_info(i64::from(id)).unwrap_or_default();
                    let loops = info
                        .split(", ")
                        .find_map(|part| part.strip_prefix("loops:"))
                        .map_or(0u64, |count| count.parse().unwrap());
                    (id, loops, coll.get_plan_act_rows(i64::from(id)))
                })
                .collect::<Vec<_>>();
            (stats, reader)
        };
        let (mut on, reader) = stats(ON);
        let (mut off, _) = stats(OFF);
        let (_, (routed_loops, native_loops)) = READER_LOOPS
            .iter()
            .find(|(case, _)| *case == name)
            .unwrap_or_else(|| panic!("{name}: no reader loops"));
        for (stats, loops) in [(&mut on, *routed_loops), (&mut off, *native_loops)] {
            let shown = format!("{stats:?}");
            let entry = stats.iter_mut().find(|(id, ..)| *id == reader).unwrap();
            assert_eq!(entry.1, loops, "{name}: reader loops in {shown}");
            entry.1 = 0;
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
fn memory_run(
    fixture: &Fixture,
    sql: &'static str,
    grants: &'static [Route],
    end: End,
) -> (Left, Run) {
    let memory = Fixture::memory(grants);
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
    let ((), events) = crate::host_parity::record_events(|| {
        let (mut executor, _) = fixture.build(sql, grants, &ctx);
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
            // An IndexHashJoin closes while an inner worker waits for its
            // join chunk back (IndexLookUpJoin workers never wait so).
            End::Early if sql.contains("INL_HASH_JOIN") => {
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
        // The executor comes back to be dropped here, where its events
        // reach this statement's recorder.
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
    let (_, physical) = fixture.physical(sql, &ctx);
    let reader = i64::from(inner_reader(index_join_inner(&physical).unwrap()).unwrap());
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
    (
        left,
        Run {
            rows: vec![],
            table: vec![],
            events,
        },
    )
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
        let (on, run) = memory_run(&fixture, sql, ON, End::Full);
        let (off, _) = memory_run(&fixture, sql, OFF, End::Full);
        assert!(run.routed_tasks(None) > 0, "{name}: not routed");
        assert_eq!(on.total, off.total, "{name}: {on:?} {off:?}");
        assert_eq!((on.finished, off.finished), (0, 0), "{name}");
    }
}

/// Closed early or killed while inner workers hold tasks and wait for their
/// join chunks back (ordered and unordered IndexHashJoin, routed and
/// native): Close returns, and besides the inner readers' trackers the
/// routed statement leaves what the native one leaves. An IndexHashJoin
/// closes only once an inner worker waits for its join chunk back. How many
/// tasks ran before Close depends on timing (two native runs of one
/// statement built 4 and 6 readers), so each run's attached reader trackers
/// are checked against the readers it built instead of across runs.
#[test]
fn early_close_and_kill_return_every_instance() {
    let fixture = Fixture::new();
    for end in [End::Early, End::Kill] {
        for &(name, sql) in MEMORY_CASES {
            let (on, run_on) = memory_run(&fixture, sql, ON, end);
            let (off, run_off) = memory_run(&fixture, sql, OFF, end);
            assert!(run_on.routed_tasks(None) > 0, "{name} {end:?}: not routed");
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

/// Prints each probe statement's plan, rows and route events with the
/// routes off and on (evidence; not an assertion).
#[test]
#[ignore = "evidence printer: run with --nocapture"]
fn index_join_inner_probe() {
    let fixture = Fixture::new();
    let sqls: Vec<String> = std::env::var("INDEX_JOIN_PROBE_SQL")
        .map(|sql| sql.split(";;").map(str::to_owned).collect())
        .unwrap_or_else(|_| CASES.iter().map(|case| case.1.to_owned()).collect());
    for sql in sqls {
        println!("==== {sql}");
        let ctx = fixture.ctx(SMALL, crate::StatementMemory::default());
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
        for (arm, grants) in [("off", OFF), ("on", ON)] {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                fixture.run(&sql, grants)
            }));
            let Ok(run) = result else {
                println!("[{arm}] panicked");
                continue;
            };
            println!(
                "[{arm}] rows={:?} tasks={} routed={}",
                run.rows,
                run.task_readers(),
                run.routed_tasks(None)
            );
            for event in run
                .events
                .iter()
                .filter(|event| event.starts_with("TiForth SQL index join"))
            {
                println!("[{arm}] event| {event}");
            }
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
/// native Selection does, the handle column passed through.
#[test]
fn an_extra_handle_column_binds_and_checks_as_planned() {
    let fixture = Fixture::new();
    let (name, sql, _) = CASES[1];
    assert_eq!(name, "selection_over_index_lookup");
    let ctx = fixture.ctx(SMALL, Fixture::memory(ON));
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
    // The cut binds the inner fragment over the plan as the test shapes it.
    {
        use tidb_planner_core_operator_physicalop::TiForthSegmenter as _;
        Segmenter::new(&ctx, StatementRole::Query)
            .cut(&mut physical)
            .unwrap();
    }
    let inner = index_join_inner(&physical).unwrap();
    let shape = tiforth_sql_projection::inner::IndexJoinShape::of(inner)
        .expect("the Selection over the keep-order reader binds");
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
    let fragment = tiforth_sql_projection::inner::IndexJoinFragment::new(
        &shape,
        &ctx,
        None,
        None,
        Default::default(),
    )
    .unwrap();
    let mut routed = fragment
        .task(task_reader(rows.clone()))
        .expect("the planned reader passes the field check");
    let routed_rows = read(routed.as_mut());
    routed.close().unwrap();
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
    assert!(fragment.task(narrower).is_err());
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
            let ((_, rows), events) = crate::host_parity::record_events(|| {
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
                    let readers = events
                        .iter()
                        .filter(|event| event.starts_with("index join task reader="))
                        .count();
                    assert!(readers > 2, "{name} #{execution}: {readers} task readers");
                    assert!(!rows.is_empty(), "{name}");
                }
                _ => assert_eq!(rows.len(), O_ROWS, "{name}"),
            }
        }
    }
}
