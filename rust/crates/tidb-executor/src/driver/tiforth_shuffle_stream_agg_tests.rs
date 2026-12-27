//! What TiForth runs below a Shuffle (#34 item 2, #refine:#207).
//!
//! A StreamAgg Shuffle runs one worker copy per concurrency slot, each on its
//! own thread. The plan binds the StreamAgg once; each copy is an executor
//! of its own, which reads on demand. These cases run at stream-agg
//! concurrency 4 with TiForth off and on, and assert:
//! - the route opens once per worker copy, and the rows match;
//! - a data source runs in TiForth as any other plan does, on the thread
//!   that splits its rows, while a Window worker root stays native;
//! - a LIMIT above the Shuffle that closes the workers early, an error in
//!   one worker and an error in the data source leave no memory charge;
//! - on an Apply's inner side, serial and parallel Apply requested, each
//!   worker copy opens in TiForth as often as natively, for each outer row.
//!   The expected rows are computed from the fixture data;
//! - a recursive CTE (#38 reopens its recursive part each round): a merge
//!   join Shuffle in the recursive part keeps its workers native, while a
//!   StreamAgg Shuffle in a non-recursive CTE read from the recursive part,
//!   produced once into shared storage, takes the route once per worker.
use super::tiforth_route_edge::record;
use super::*;
use tidb_datatype::Datum;

const CONCURRENCY: usize = 4;

/// Keys per table.
const KEYS: i64 = 400;

/// `t` has `1 + a % 3` rows per key `a`, with `v` = `a` and `w` = the row's
/// index. Key 7's last row has `v` = 2^62, which `v * 4` overflows. `o`
/// holds the [`OUTER`] values, the outer side of the Apply cases.
fn setup() -> Vec<String> {
    let t: Vec<_> = (1..=KEYS)
        .flat_map(|a| {
            (0..=a % 3).map(move |k| {
                format!(
                    "({a},{k},{},{k})",
                    if a == 7 && k == 1 { 1i64 << 62 } else { a }
                )
            })
        })
        .collect();
    let o: Vec<_> = OUTER.iter().map(|k| format!("({k})")).collect();
    vec![
        "CREATE TABLE t (a BIGINT, b BIGINT, v BIGINT, w BIGINT)".to_owned(),
        format!("INSERT INTO t VALUES {}", t.join(",")),
        "CREATE TABLE o (k BIGINT)".to_owned(),
        format!("INSERT INTO o VALUES {}", o.join(",")),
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
    /// The concurrency of the plan's first Apply, if it has one.
    apply_concurrency: Option<usize>,
}

impl Fixture {
    fn new() -> Self {
        let mut fixture = Self {
            catalog: tidb_infoschema_perfschema::mock_catalog(),
            store: Default::default(),
        };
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
        self.apply_ctx(false)
    }

    /// `parallel` asks for a parallel Apply at executor concurrency 3, as
    /// `tiforth_reopened_route_tests` does.
    fn apply_ctx(&self, parallel: bool) -> crate::StmtContext {
        use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = if parallel { 3.0 } else { 1.0 };
        env.session.projection_concurrency = 1.0;
        env.session.shuffle_options.window_concurrency = CONCURRENCY;
        env.session.shuffle_options.stream_agg_concurrency = CONCURRENCY;
        env.session.shuffle_options.merge_join_concurrency = CONCURRENCY;
        // `>` stays off the coprocessor (as in `tiforth_route_edge_tests`), so
        // a data source's `WHERE w > 0` is a root Selection under its Limit.
        let blacklist: HashMap<String, u32> = [("gt".to_owned(), 1)].into();
        let memory = tidb_variable::mem_quota::StatementMemory::new(
            1 << 30,
            tidb_vardef::OomAction::Cancel,
            1,
        );
        crate::StmtContext::for_query_with_memory(memory)
            .with_optimizer_cost_env(env)
            .with_projection_push_down(false)
            .with_executor_chunk_sizes(32, 32)
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_pushdown_blacklists((blacklist.into(), Default::default()))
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
        let mut physical = crate::driver::optimize_query_stmt(&query, &self.catalog, "test", &ctx)
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        prepare_execution_plan(&mut physical, &self.catalog, &ctx).unwrap();
        let apply_concurrency = apply_concurrency(&physical);
        let ((rows, table), events) = crate::host_parity::record_events(|| {
            let state = query_build_state(&ctx);
            let (built, table) =
                record::entries(|| build_root(&physical, &self.catalog, &ctx, state));
            let mut executor = built.unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            let types: Vec<_> = executor.ret_field_types().to_vec();
            let mut rows = vec![];
            // As a client receives it.
            let failed = |error: crate::ExecError| {
                let error = crate::driver::DriverError::from(error).to_mysql_error();
                format!("{} {}", error.code, error.message)
            };
            let read = (|| -> Result<(), String> {
                executor.open().map_err(failed)?;
                loop {
                    let mut chunk = executor.new_chunk();
                    executor.next(&mut chunk).map_err(failed)?;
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
        Run {
            rows,
            table,
            events,
            after_close,
            apply_concurrency,
        }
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

/// The opens of the TiForth route rooted at node `id`: its
/// `open_plan <id> <operator> tiforth` events.
fn route_opens(events: &[String], id: i32) -> usize {
    let prefix = format!("open_plan {id} ");
    events
        .iter()
        .filter(|event| {
            event
                .strip_prefix(&prefix)
                .is_some_and(|node| node.ends_with(" tiforth"))
        })
        .count()
}

/// Every TiForth route open in the run.
fn any_route_opens(events: &[String]) -> Vec<&String> {
    events
        .iter()
        .filter(|event| event.starts_with("open_plan ") && event.ends_with(" tiforth"))
        .collect()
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
    let off = fixture.run(SUM_SQL, false);
    assert_eq!(off.rows.as_ref().unwrap(), &sum_rows());
    let ids = worker_roots(&off.table, "StreamAgg");
    // One StreamAgg plan, built once per worker copy.
    assert_eq!(
        ids.len(),
        CONCURRENCY,
        "{:#?}",
        off.table.iter().map(|e| &e.plan).collect::<Vec<_>>()
    );
    assert!(ids.iter().all(|id| *id == ids[0]));
    assert_eq!(route_opens(&off.events, ids[0]), 0);
    let on = fixture.run(SUM_SQL, true);
    assert_eq!(on.rows.as_ref().unwrap(), &sum_rows());
    assert_eq!(worker_roots(&on.table, "StreamAgg"), ids);
    assert_eq!(
        route_opens(&on.events, ids[0]),
        CONCURRENCY,
        "{:#?}",
        on.events
    );
    assert_eq!(on.after_close, 0);
}

#[test]
fn window_roots_stay_native_below_a_shuffle() {
    let fixture = Fixture::new();
    let window = "SELECT a, w, ROW_NUMBER() OVER (PARTITION BY a ORDER BY w) AS rn FROM t";
    let off = fixture.run(window, false);
    let on = fixture.run(window, true);
    assert_eq!(on.rows, off.rows);
    assert_eq!(worker_roots(&on.table, "Window").len(), CONCURRENCY);
    assert_eq!(any_route_opens(&on.events), Vec::<&String>::new());
}

/// A Projection over a Limit over a Selection in the Shuffle's data source:
/// one segment, opened once, whatever the number of workers.
#[test]
fn a_shuffles_data_source_runs_in_tiforth() {
    let fixture = Fixture::new();
    let sql = "SELECT /*+ STREAM_AGG() */ c, COUNT(a) FROM \
               (SELECT a, w * 10 AS c FROM t WHERE w > 0 LIMIT 100000) x GROUP BY c";
    // `w` is 1 for the keys with two or three rows and 2 for those with three.
    let expected = [1, 2].map(|w| {
        let keys = (1..=KEYS).filter(|a| a % 3 >= w).count();
        format!("{} {keys}", w * 10)
    });
    let off = fixture.run(sql, false);
    assert_eq!(off.rows.as_ref().unwrap(), &expected);
    let on = fixture.run(sql, true);
    assert_eq!(on.rows.as_ref().unwrap(), &expected);
    let source = below_shuffle(&on.table, "Projection");
    assert_eq!(source.len(), 1, "{}", plan_text(&on.table));
    assert_eq!(
        route_opens(&on.events, source[0]),
        1,
        "{}\n{:#?}",
        plan_text(&on.table),
        on.events
    );
    for operator in ["Projection", "Limit", "Selection", "StreamAgg"] {
        assert_eq!(
            native_open_ids(&on.events, operator),
            Vec::<i32>::new(),
            "{operator}: {:#?}",
            on.events
        );
    }
    let ids = worker_roots(&on.table, "StreamAgg");
    assert_eq!(
        route_opens(&on.events, ids[0]),
        CONCURRENCY,
        "{:#?}",
        on.events
    );
    assert_eq!(on.after_close, 0);
}

/// A Projection between the StreamAgg and its Sort in each worker's copy:
/// a member of the StreamAgg's segment.
#[test]
fn a_projection_in_a_shuffles_workers_runs_in_tiforth() {
    let fixture = Fixture::new();
    let sql = "SELECT /*+ STREAM_AGG() */ a, SUM(w * 2) FROM t GROUP BY a";
    let mut expected: Vec<_> = (1..=KEYS)
        .map(|a| {
            let n = 1 + a % 3;
            format!("{a} {}", n * (n - 1))
        })
        .collect();
    expected.sort();
    let off = fixture.run(sql, false);
    assert_eq!(off.rows.as_ref().unwrap(), &expected);
    let on = fixture.run(sql, true);
    assert_eq!(on.rows.as_ref().unwrap(), &expected);
    let projections = below_shuffle(&off.table, "Projection");
    assert!(!projections.is_empty(), "{}", plan_text(&off.table));
    let root = worker_roots(&on.table, "StreamAgg")[0];
    for id in projections {
        let member = format!("open_plan {id} Projection tiforth in={root}");
        assert_eq!(
            on.events.iter().filter(|event| **event == member).count(),
            plan_opens(&off.events, id),
            "Projection_{id}: {:#?}",
            on.events
        );
    }
    assert_eq!(
        native_open_ids(&on.events, "Projection"),
        Vec::<i32>::new(),
        "{:#?}",
        on.events
    );
    assert_eq!(on.after_close, 0);
}

/// Each worker of a MergeJoin's Shuffle joins the rows of its own keys, on a
/// thread of the shared pool.
#[test]
fn a_merge_join_in_a_shuffles_workers_runs_in_tiforth() {
    let fixture = Fixture::new();
    // Key `a` has `1 + a % 3` rows on each side.
    let inner: usize = (1..=KEYS)
        .map(|a| ((1 + a % 3) * (1 + a % 3)) as usize)
        .sum();
    for (sql, count) in [
        (
            "SELECT /*+ MERGE_JOIN(l, r) */ l.a, l.b, r.b, r.v FROM t l JOIN t r ON l.a = r.a",
            Some(inner),
        ),
        (
            "SELECT /*+ MERGE_JOIN(l, r) */ l.a, l.b, r.b, r.v FROM t l LEFT JOIN t r ON l.a = r.a AND l.b > r.b AND r.v > 9",
            None,
        ),
        (
            "SELECT /*+ MERGE_JOIN(l, r) */ r.a, r.b, l.w FROM t l RIGHT JOIN t r ON l.a = r.a AND l.b > 0",
            None,
        ),
    ] {
        let off = fixture.run(sql, false);
        let on = fixture.run(sql, true);
        let rows = on.rows.as_ref().unwrap();
        assert!(rows.len() > KEYS as usize, "{sql}: {} rows", rows.len());
        assert_eq!(rows, off.rows.as_ref().unwrap(), "{sql}");
        if let Some(count) = count {
            assert_eq!(rows.len(), count, "{sql}");
        }
        let plan = plan_text(&on.table);
        // One entry for each worker's copy.
        let mut roots = ["MergeJoin", "Projection", "Selection"]
            .map(|kind| worker_roots(&on.table, kind))
            .concat();
        roots.dedup();
        let opens: Vec<usize> = roots
            .iter()
            .map(|&id| route_opens(&on.events, id))
            .collect();
        assert_eq!(opens, [CONCURRENCY], "{sql}: {plan}\n{:#?}", on.events);
        assert_eq!(
            native_open_ids(&on.events, "MergeJoin"),
            Vec::<i32>::new(),
            "{sql}: {plan}"
        );
        assert_eq!((off.after_close, on.after_close), (0, 0), "{sql}");
    }
}

/// A StreamAgg in the Shuffle's data source, which the thread that splits
/// its rows pulls, and one at the worker roots.
#[test]
fn a_stream_agg_in_a_shuffles_data_source_runs_in_tiforth() {
    let fixture = Fixture::new();
    let nested = "SELECT /*+ STREAM_AGG() */ c, COUNT(a) FROM \
                  (SELECT /*+ STREAM_AGG() */ a, COUNT(w) AS c FROM t GROUP BY a) x GROUP BY c";
    // The keys with one, two and three rows.
    let expected = [1, 2, 3].map(|c| {
        let keys = (1..=KEYS).filter(|a| 1 + a % 3 == c).count();
        format!("{c} {keys}")
    });
    let off = fixture.run(nested, false);
    assert_eq!(off.rows.as_ref().unwrap(), &expected);
    let on = fixture.run(nested, true);
    assert_eq!(on.rows.as_ref().unwrap(), &expected);
    let source = below_shuffle(&on.table, "StreamAgg");
    let workers = worker_roots(&on.table, "StreamAgg");
    assert!(!source.is_empty(), "{}", plan_text(&on.table));
    assert_eq!(workers.len(), CONCURRENCY, "{}", plan_text(&on.table));
    for id in [source[0], workers[0]] {
        assert_eq!(
            route_opens(&on.events, id),
            plan_opens(&off.events, id),
            "StreamAgg_{id}: {:#?}",
            on.events
        );
    }
    assert_eq!(native_open_ids(&on.events, "StreamAgg"), Vec::<i32>::new());
    assert_eq!(on.after_close, 0);
}

#[test]
fn early_close_and_errors_release_everything() {
    let fixture = Fixture::new();
    // A LIMIT above the Shuffle closes the workers before they finish.
    let limited = "SELECT /*+ STREAM_AGG() */ a, COUNT(w) FROM t GROUP BY a LIMIT 5";
    let off = fixture.run(limited, false);
    let on = fixture.run(limited, true);
    assert_eq!(on.rows.as_ref().unwrap().len(), 5);
    assert_eq!(off.rows.as_ref().unwrap().len(), 5);
    let ids = worker_roots(&on.table, "StreamAgg");
    assert_eq!(
        route_opens(&on.events, ids[0]),
        CONCURRENCY,
        "{:#?}",
        on.events
    );
    assert_eq!(on.after_close, 0);
    // `v * 4` overflows for key 7 only, in one worker.
    let failing = "SELECT /*+ STREAM_AGG() */ a, SUM(v * 4) FROM t GROUP BY a";
    let off = fixture.run(failing, false);
    let on = fixture.run(failing, true);
    let error = off.rows.as_ref().unwrap_err();
    assert!(
        error.starts_with("1690 ") && error.contains("(test.t.v * 4)"),
        "{error}"
    );
    assert_eq!(on.rows.as_ref().unwrap_err(), error);
    let ids = worker_roots(&on.table, "StreamAgg");
    assert!(route_opens(&on.events, ids[0]) > 0, "{:#?}", on.events);
    assert_eq!(on.after_close, 0);
    // The grouping key is computed, and overflows, in the data source.
    let failing = "SELECT /*+ STREAM_AGG() */ c, COUNT(a) FROM \
                   (SELECT a, v * 4 AS c FROM t LIMIT 100000) x GROUP BY c";
    let off = fixture.run(failing, false);
    let on = fixture.run(failing, true);
    let error = off.rows.as_ref().unwrap_err();
    assert!(
        error.starts_with("1690 ") && error.contains("(test.t.v * 4)"),
        "{error}"
    );
    assert_eq!(on.rows.as_ref().unwrap_err(), error);
    let source = below_shuffle(&on.table, "Projection");
    assert_eq!(source.len(), 1, "{}", plan_text(&on.table));
    assert_eq!(route_opens(&on.events, source[0]), 1, "{:#?}", on.events);
    assert_eq!(on.after_close, 0);
}

/// The `o.k` values: the outer rows of the Apply cases, all distinct, so
/// each opens the inner side (no Apply cache hit). Key 1 selects no group
/// (SUM is NULL); 405 selects them all.
const OUTER: &[i64] = &[1, 100, 250, 405];

/// A correlated scalar subquery over a grouped StreamAgg on the unindexed
/// `t.a`, which stream-agg concurrency 4 puts under a Shuffle. The
/// correlated filter reads the aggregate's output, so it stays above the
/// Shuffle and the StreamAgg reads the whole of `t` at each open.
const APPLY_SQL: &str = "SELECT o.k, (SELECT /*+ NO_DECORRELATE() */ SUM(x.c) FROM \
                         (SELECT /*+ STREAM_AGG() */ a, COUNT(w) AS c FROM t GROUP BY a) x \
                         WHERE x.a + x.c <= o.k) AS s FROM o";

/// [`APPLY_SQL`]'s inner side for `o.k` = 250, opened once (no Apply).
const ONCE_SQL: &str = "SELECT SUM(x.c) FROM \
                        (SELECT /*+ STREAM_AGG() */ a, COUNT(w) AS c FROM t GROUP BY a) x \
                        WHERE x.a + x.c <= 250";

/// The inner side's value for `o.k` = `k`, from [`setup`]'s data: key `a`
/// has `c` = `1 + a % 3` rows, and the groups with `a + c <= k` are summed.
fn inner_sum(k: i64) -> String {
    let counts: Vec<i64> = (1..=KEYS)
        .map(|a| (a, 1 + a % 3))
        .filter(|(a, c)| a + c <= k)
        .map(|(_, c)| c)
        .collect();
    if counts.is_empty() {
        "<nil>".to_owned()
    } else {
        counts.iter().sum::<i64>().to_string()
    }
}

/// The rows of [`APPLY_SQL`], sorted as [`Fixture::run_apply`] sorts them.
fn apply_rows() -> Vec<String> {
    let mut rows: Vec<_> = OUTER
        .iter()
        .map(|k| format!("{k} {}", inner_sum(*k)))
        .collect();
    rows.sort();
    rows
}

/// The concurrency of the first Apply in `plan`, if it has one.
fn apply_concurrency(plan: &PhysicalPlan) -> Option<usize> {
    if let PhysicalPlan::Apply(apply) = plan {
        return Some(apply.concurrency);
    }
    plan.children().iter().find_map(apply_concurrency)
}

/// The built tree, for failure messages.
fn plan_text(table: &[record::Entry]) -> String {
    table
        .iter()
        .map(|entry| {
            format!(
                "{}{} allowed={:?} open={:?} pull={:?} shuffle={}{}\n",
                "  ".repeat(entry.depth),
                entry.plan,
                entry.allowed,
                entry.edge.open,
                entry.edge.pull,
                u8::from(entry.edge.in_shuffle),
                u8::from(entry.edge.shuffle_worker),
            )
        })
        .collect()
}

/// Every open of node `id`, native or routed.
fn plan_opens(events: &[String], id: i32) -> usize {
    let prefix = format!("open_plan {id} ");
    events
        .iter()
        .filter(|event| event.starts_with(&prefix))
        .count()
}

/// The `kind` entries built at the root of a Shuffle's worker inside a
/// reopened subtree: below a Shuffle on a worker's edge, which is not
/// `shuffle_worker` because it is reopened. Panics with the tree if a
/// `kind` entry below a Shuffle is not reopened.
fn reopened_in_shuffle<'a>(table: &'a [record::Entry], kind: &str) -> Vec<&'a record::Entry> {
    use super::tiforth_route_edge::Open;
    let prefix = format!("{kind}_");
    let entries: Vec<_> = table
        .iter()
        .filter(|entry| entry.edge.in_shuffle && entry.plan.starts_with(&prefix))
        .collect();
    for entry in &entries {
        assert_eq!(
            entry.edge.open,
            Open::Reopened,
            "{}:\n{}",
            entry.plan,
            plan_text(table)
        );
        assert!(
            !entry.edge.shuffle_worker,
            "{}:\n{}",
            entry.plan,
            plan_text(table)
        );
    }
    entries
}

#[test]
fn stream_agg_shuffle_in_apply_inner_runs_for_each_outer_row() {
    use super::tiforth_route_edge::Open;
    let fixture = Fixture::new();
    let expected = apply_rows();
    for parallel in [false, true] {
        let name = if parallel { "parallel" } else { "serial" };
        let off = fixture.run_apply(APPLY_SQL, false, parallel);
        assert_eq!(off.rows.as_ref().unwrap(), &expected, "{name}: routes off");
        // Plan shape: an Apply whose inner side has the StreamAgg under a
        // Shuffle, both reopened. Go's `SafeClone` refuses a
        // PhysicalShuffle, so a parallel Apply requested over this inner
        // side runs serially (`enable_parallel_apply`, `build_apply`).
        let concurrency = off
            .apply_concurrency
            .unwrap_or_else(|| panic!("{name}: no Apply:\n{}", plan_text(&off.table)));
        assert!(
            concurrency <= 1,
            "{name}: Apply concurrency {concurrency}:\n{}",
            plan_text(&off.table)
        );
        let shuffles: Vec<_> = off
            .table
            .iter()
            .filter(|entry| entry.plan.starts_with("Shuffle_"))
            .collect();
        assert!(
            !shuffles.is_empty(),
            "{name}: no Shuffle:\n{}",
            plan_text(&off.table)
        );
        assert!(
            shuffles
                .iter()
                .all(|entry| entry.edge.open == Open::Reopened),
            "{name}:\n{}",
            plan_text(&off.table)
        );
        let workers = reopened_in_shuffle(&off.table, "StreamAgg");
        assert!(
            !workers.is_empty(),
            "{name}: no StreamAgg below the Shuffle:\n{}",
            plan_text(&off.table)
        );
        let id: i32 = workers[0].plan["StreamAgg_".len()..].parse().unwrap();
        assert!(
            workers.iter().all(|entry| entry.plan == workers[0].plan),
            "{name}:\n{}",
            plan_text(&off.table)
        );
        assert_eq!(route_opens(&off.events, id), 0, "{name}: {:#?}", off.events);

        let on = fixture.run_apply(APPLY_SQL, true, parallel);
        assert_eq!(on.rows.as_ref().unwrap(), &expected, "{name}: routes on");
        assert_eq!(
            reopened_in_shuffle(&on.table, "StreamAgg").len(),
            workers.len(),
            "{name}"
        );
        // Each copy opens for each outer row, on the caller's thread: the
        // Apply is serial.
        let native = plan_opens(&off.events, id);
        assert!(
            native >= OUTER.len(),
            "{name}: StreamAgg_{id} opened {native} times: {:#?}",
            off.events
        );
        assert_eq!(
            route_opens(&on.events, id),
            native,
            "{name}: {:#?}",
            on.events
        );
        assert_eq!(
            native_open_ids(&on.events, "StreamAgg"),
            Vec::<i32>::new(),
            "{name}"
        );
        assert_eq!(on.after_close, 0, "{name}");
    }
}

#[test]
fn stream_agg_shuffle_opened_once_routes_at_worker_roots() {
    // The control for the Apply case: the same StreamAgg under a Shuffle,
    // built and opened once.
    let fixture = Fixture::new();
    let expected = vec![inner_sum(250)];
    let off = fixture.run(ONCE_SQL, false);
    assert_eq!(off.rows.as_ref().unwrap(), &expected);
    assert_eq!(off.apply_concurrency, None);
    let ids = worker_roots(&off.table, "StreamAgg");
    assert_eq!(ids.len(), CONCURRENCY, "{}", plan_text(&off.table));
    assert!(ids.iter().all(|id| *id == ids[0]));
    assert_eq!(route_opens(&off.events, ids[0]), 0);
    let on = fixture.run(ONCE_SQL, true);
    assert_eq!(on.rows.as_ref().unwrap(), &expected);
    assert_eq!(worker_roots(&on.table, "StreamAgg"), ids);
    assert_eq!(
        route_opens(&on.events, ids[0]),
        CONCURRENCY,
        "{:#?}",
        on.events
    );
    assert_eq!(on.after_close, 0);
}

/// The rows of a recursive CTE whose recursive part runs a merge join under
/// a Shuffle (merge join concurrency 4, both sides sorted on the unindexed
/// `t.a`): `n` = 1..=6.
const CTE_MERGE_JOIN_SQL: &str = "WITH RECURSIVE r(n) AS (SELECT 1 UNION \
                                  SELECT /*+ MERGE_JOIN(r, t) */ t.a + 1 FROM r JOIN t ON t.a = r.n WHERE r.n < 6) \
                                  SELECT n FROM r";

/// A StreamAgg Shuffle in `d`, a non-recursive CTE read from the recursive
/// part. Aggregates are refused in a recursive part, so `d` is not inlined;
/// with no correlated column it is produced once into its shared storage and
/// every round reads the stored rows (`build_cte`).
const CTE_ONCE_STREAM_AGG_SQL: &str = "WITH RECURSIVE d AS (SELECT /*+ STREAM_AGG() */ a, COUNT(w) AS c FROM t GROUP BY a), \
                                       r(n, s) AS (SELECT 1, CAST(0 AS SIGNED) UNION ALL \
                                       SELECT r.n + 1, r.s + d.c FROM r JOIN d ON d.a = r.n WHERE r.n < 6) \
                                       SELECT n, s FROM r";

/// [`CTE_ONCE_STREAM_AGG_SQL`]'s rows: `s` adds key `n`'s count `1 + n % 3`
/// each round.
fn cte_once_rows() -> Vec<String> {
    let mut rows = vec![];
    let mut s = 0;
    for n in 1..=6 {
        rows.push(format!("{n} {s}"));
        s += 1 + n % 3;
    }
    rows.sort();
    rows
}

/// The ids of the `operator` nodes that opened natively.
fn native_open_ids(events: &[String], operator: &str) -> Vec<i32> {
    let native = format!("{operator} native");
    let mut ids: Vec<i32> = events
        .iter()
        .filter_map(|event| event.strip_prefix("open_plan ")?.split_once(' '))
        .filter_map(|(id, node)| node.starts_with(&native).then(|| id.parse().ok())?)
        .collect();
    ids.sort();
    ids.dedup();
    ids
}

#[test]
fn shuffle_in_recursive_cte_part_keeps_workers_native() {
    use super::tiforth_route_edge::Open;
    let fixture = Fixture::new();
    let expected: Vec<_> = (1..=6).map(|n| n.to_string()).collect();
    let off = fixture.run(CTE_MERGE_JOIN_SQL, false);
    assert_eq!(off.rows.as_ref().unwrap(), &expected);
    // The Shuffle sits in the recursive part, reopened each round: its
    // worker roots are the MergeJoin, reopened and not `shuffle_worker`.
    let shuffles: Vec<_> = off
        .table
        .iter()
        .filter(|entry| entry.plan.starts_with("Shuffle_"))
        .collect();
    assert!(
        !shuffles.is_empty(),
        "no Shuffle:\n{}",
        plan_text(&off.table)
    );
    assert!(
        shuffles
            .iter()
            .all(|entry| entry.edge.open == Open::Reopened),
        "{}",
        plan_text(&off.table)
    );
    let workers = reopened_in_shuffle(&off.table, "MergeJoin");
    assert!(
        !workers.is_empty(),
        "no MergeJoin below the Shuffle:\n{}",
        plan_text(&off.table)
    );
    let shuffle_ids = native_open_ids(&off.events, "Shuffle");
    assert!(!shuffle_ids.is_empty(), "{:#?}", off.events);
    // Opened once per round that reads a delta, not once per statement.
    assert!(
        plan_opens(&off.events, shuffle_ids[0]) > 1,
        "{:#?}",
        off.events
    );

    let on = fixture.run(CTE_MERGE_JOIN_SQL, true);
    assert_eq!(on.rows.as_ref().unwrap(), &expected);
    assert_eq!(worker_roots(&on.table, "StreamAgg"), Vec::<i32>::new());
    // Nothing built below the Shuffle opens a route.
    let below: Vec<i32> = on
        .table
        .iter()
        .filter(|entry| entry.edge.in_shuffle)
        .filter_map(|entry| entry.plan.rsplit_once('_')?.1.parse().ok())
        .collect();
    assert!(!below.is_empty(), "{}", plan_text(&on.table));
    for id in below {
        assert_eq!(
            route_opens(&on.events, id),
            0,
            "node {id}: {:#?}",
            on.events
        );
    }
    assert_eq!(on.after_close, 0);
}

#[test]
fn stream_agg_shuffle_in_cte_produced_once_routes_inside_recursive_part() {
    // The other side of the case above: the only StreamAgg Shuffle a
    // recursive part can read is in a separate CTE, produced once, so its
    // worker roots are opened once and take the route.
    let fixture = Fixture::new();
    let expected = cte_once_rows();
    let off = fixture.run(CTE_ONCE_STREAM_AGG_SQL, false);
    assert_eq!(
        off.rows.as_ref().unwrap(),
        &expected,
        "{}",
        plan_text(&off.table)
    );
    let ids = native_open_ids(&off.events, "StreamAgg");
    assert_eq!(ids.len(), 1, "{:#?}", off.events);
    assert_eq!(
        plan_opens(&off.events, ids[0]),
        CONCURRENCY,
        "{:#?}",
        off.events
    );
    let on = fixture.run(CTE_ONCE_STREAM_AGG_SQL, true);
    assert_eq!(on.rows.as_ref().unwrap(), &expected);
    assert_eq!(
        route_opens(&on.events, ids[0]),
        CONCURRENCY,
        "{:#?}",
        on.events
    );
    assert_eq!(
        native_open_ids(&on.events, "StreamAgg"),
        Vec::<i32>::new(),
        "{:#?}",
        on.events
    );
    assert_eq!(on.after_close, 0);
}

/// The session's chunk allocator, recording each chunk taken from it (Go
/// `AllocPool.Alloc`) in order: its column types and capacity.
#[derive(Default)]
struct DrawnPool {
    pool: tidb_chunk::alloc::ChunkAllocator,
    draws: std::sync::Mutex<Vec<(String, usize)>>,
}

impl tidb_chunk::alloc::Allocator for DrawnPool {
    fn alloc(
        &self,
        fields: &[tidb_datatype::FieldType],
        capacity: usize,
        max_chunk_size: usize,
    ) -> tidb_chunk::alloc::AllocatedChunk {
        self.draws
            .lock()
            .unwrap()
            .push((format!("{fields:?}"), capacity));
        self.pool.alloc(fields, capacity, max_chunk_size)
    }

    fn check_reuse_alloc_size(&self) -> bool {
        self.pool.check_reuse_alloc_size()
    }

    fn reset(&self) {
        self.pool.reset()
    }
}

/// A route that replaces a final aggregate with no GROUP BY takes the native
/// aggregate's `DefaultVal` from the session's allocator when it is built,
/// as the native HashAgg and StreamAgg do (Go `e.DefaultVal =
/// e.AllocPool.Alloc(RetTypes, 1, 1)`), so a statement leaves the pool as
/// native does. Each statement's whole draw sequence, routes on, equals its
/// sequence with them off.
#[test]
fn a_scalar_aggregate_route_takes_the_native_default_row_chunk() {
    let fixture = Fixture::new();
    for sql in [
        "SELECT /*+ STREAM_AGG() */ SUM(w) FROM t",
        "SELECT /*+ HASH_AGG() */ COUNT(w) FROM t",
    ] {
        let draws = |switch: bool| {
            let pool = std::sync::Arc::new(DrawnPool::default());
            let allocator: std::sync::Arc<dyn tidb_chunk::alloc::Allocator> = pool.clone();
            let run = fixture.run_in(
                sql,
                switch,
                fixture
                    .ctx()
                    .with_statement_chunk_alloc(true, Some(allocator)),
            );
            let draws = pool.draws.lock().unwrap().clone();
            (run, draws)
        };
        let (off, native) = draws(false);
        let (on, routed) = draws(true);
        assert_eq!(on.rows, off.rows, "{sql}");
        assert!(any_route_opens(&off.events).is_empty(), "{sql}");
        assert!(
            !any_route_opens(&on.events).is_empty(),
            "{sql}: {:#?}",
            on.events
        );
        // The default row's chunk: one row of the aggregate's output.
        assert!(
            native.iter().any(|&(_, capacity)| capacity == 1),
            "{sql}: {native:?}"
        );
        assert_eq!(routed, native, "{sql}");
    }
}
