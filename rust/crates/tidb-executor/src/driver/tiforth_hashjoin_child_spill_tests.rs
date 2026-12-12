//! The COUNT/aggregate route's spill mode below a native HashJoin (#34).
//!
//! With spill storage configured and `tmp_storage_on_oom` on, the native
//! HashAgg registers its soft-limit spill action, and the route would run
//! the spill mode in its place. A HashJoin child takes it only when the join
//! pulls it on the caller's thread: both children of the V1 join. The V2
//! join pulls its build input on a lane and its probe input on the shared
//! CPU pool, and both stay native there, so a blocking spill never runs on
//! a pool thread. Each case runs the statement at a quota below the
//! resident peak with the routes off and on, asserts which HashAgg node the
//! route opens (its `open_plan` event with a TiForth type) and that each
//! routed one wrote spill pages, and compares the rows with the expected
//! rows.
//!
//! The statements run under the LOG action. The join and the readers hold
//! memory no spill releases: under CANCEL the native V1 statement fails
//! (8175) at every quota below about 19/20 of its resident peak, where the
//! route, which holds less, spills nothing. Under LOG both arms finish at
//! the test quota and both spill.
//!
//! The same V1 join on an Apply's inner side (reopened per outer row, serial
//! and parallel Apply) takes no COUNT route: its child edges are reopened,
//! and `child_edge` grants them none. Those cases assert the HashAggs spill
//! natively, that no aggregate route opens, and that the statement's close
//! (after an outer LIMIT too) leaves no memory, disk charge or spill file.
//! Each reopened round's close leaves no disk charge or spill file; the
//! native operators keep some statement memory between rounds, which the
//! drop releases. The expected rows are computed from the fixture data.
use super::tiforth_route_edge::record;
use super::*;
use tidb_datatype::Datum;
use tidb_spill_storage::{SpillEncryptionMethod, SpillStorage, SpillStorageSpec};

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

/// Groups per side. Enough that a quota below the resident peak makes both
/// HashAggs spill.
const GROUPS: i64 = 2000;

/// `t` has two rows per key and `u` has `1 + key % 3`, so each joined row is
/// `key 2 (1 + key % 3)`. `o` holds the [`OUTER`] values, the outer side of
/// the Apply cases.
fn setup() -> Vec<String> {
    let t: Vec<_> = (1..=GROUPS).flat_map(|a| [format!("({a},{a},{a},1)"), format!("({a},{a},{},2)", a + 1)]).collect();
    let u: Vec<_> = (1..=GROUPS)
        .flat_map(|a| (0..=a % 3).map(move |k| format!("({a},{k},0,{k})")))
        .collect();
    let o: Vec<_> = OUTER.iter().map(|k| format!("({k})")).collect();
    vec![
        // `a` is NOT NULL: the inner join's derived `a IS NOT NULL` filter
        // would otherwise sit in each reader's coprocessor plan, and the
        // COUNT route binds a reader over a bare TableScan only.
        "CREATE TABLE t (a BIGINT NOT NULL, b BIGINT, v BIGINT, w BIGINT)".to_owned(),
        "CREATE TABLE u (a BIGINT NOT NULL, b BIGINT, v BIGINT, w BIGINT)".to_owned(),
        "CREATE TABLE o (k BIGINT)".to_owned(),
        format!("INSERT INTO t VALUES {}", t.join(",")),
        format!("INSERT INTO u VALUES {}", u.join(",")),
        format!("INSERT INTO o VALUES {}", o.join(",")),
    ]
}

/// Both join children are grouped HashAggs.
const SQL: &str = "SELECT /*+ HASH_JOIN(l, r) */ l.a, l.c, r.c FROM (SELECT a, COUNT(v) AS c FROM t GROUP BY a) l JOIN (SELECT a, COUNT(w) AS c FROM u GROUP BY a) r ON l.a = r.a";

/// The rows of [`SQL`], sorted as [`Fixture::run`] sorts them.
fn rows() -> Vec<String> {
    let mut rows: Vec<_> = (1..=GROUPS).map(|a| format!("{a} 2 {}", 1 + a % 3)).collect();
    rows.sort();
    rows
}

struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: tidb_store_driver_txn::cluster_storage_test_util::SharedMemStorage,
    dir: tempfile::TempDir,
    storage: Arc<SpillStorage>,
}

struct Run {
    rows: Vec<String>,
    table: Vec<record::Entry>,
    events: Vec<String>,
    /// The statement tracker's peak.
    peak: i64,
    /// The statement disk tracker's peak: above 0 when an operator spilled.
    disk_peak: i64,
    /// The statement memory and disk trackers after the executor's close.
    after_close: (i64, i64),
    /// The concurrency of the plan's first Apply, if it has one.
    apply_concurrency: Option<usize>,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(
            SpillStorage::open(SpillStorageSpec {
                path: dir.path().into(),
                quota_bytes: -1,
                encryption: SpillEncryptionMethod::Plaintext,
            })
            .unwrap(),
        );
        let mut fixture = Self {
            catalog: tidb_infoschema_perfschema::mock_catalog(),
            store: Default::default(),
            dir,
            storage,
        };
        for sql in setup() {
            if sql.starts_with("CREATE") {
                crate::run_create_table_on(&sql, &mut fixture.catalog).unwrap();
            } else {
                let ctx = fixture.ctx(false, 1 << 30);
                crate::run_insert_on(&sql, &mut fixture.catalog, &ctx).unwrap();
            }
        }
        fixture
    }

    fn ctx(&self, v2: bool, quota: i64) -> crate::StmtContext {
        self.apply_ctx(v2, quota, false)
    }

    /// `parallel` asks for a parallel Apply at executor concurrency 3, as
    /// `tiforth_reopened_route_tests` does.
    fn apply_ctx(&self, v2: bool, quota: i64, parallel: bool) -> crate::StmtContext {
        use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = if parallel { 3.0 } else { 1.0 };
        env.session.projection_concurrency = 1.0;
        env.session.use_hash_join_v2 = v2;
        // COUNT stays off the coprocessor, so each HashAgg counts in
        // complete mode at the root, where the route binds it.
        let blacklist: HashMap<String, u32> = [("count".to_owned(), 1)].into();
        let memory = tidb_variable::mem_quota::StatementMemory::new(quota, tidb_vardef::OomAction::Log, 1);
        crate::StmtContext::for_query_with_memory(memory)
            .with_optimizer_cost_env(env)
            .with_projection_push_down(false)
            .with_executor_chunk_sizes(32, 32)
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_pushdown_blacklists((blacklist.into(), Default::default()))
            .with_spill_storage(self.storage.clone())
            .with_tmp_storage_on_oom(true)
            .with_parallel_apply(parallel)
            .with_txn_store(Box::new(self.store.clone()))
    }

    fn run(&self, v2: bool, quota: i64, switches: &[(&str, &str)]) -> Run {
        self.run_sql(SQL, v2, quota, false, switches)
    }

    fn run_sql(&self, sql: &str, v2: bool, quota: i64, parallel: bool, switches: &[(&str, &str)]) -> Run {
        let ctx = self.apply_ctx(v2, quota, parallel);
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let mut physical = crate::driver::optimize_query_stmt(&query, &self.catalog, "test", &ctx)
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        prepare_execution_plan(&mut physical, &self.catalog, &ctx).unwrap();
        let apply_concurrency = apply_concurrency(&physical);
        let switch = |name: &str| {
            switches.iter().find(|(key, _)| *key == name).map(|(_, value)| (*value).to_owned())
        };
        let ((mut rows, table), events) = crate::host_parity::record_events(|| {
            let state = query_build_state_with(&query, &ctx, &switch);
            let (built, table) = record::entries(|| build_root(&physical, &self.catalog, &ctx, state));
            let mut executor = built.unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            let types: Vec<_> = executor.ret_field_types().to_vec();
            let mut rows = vec![];
            executor.open().unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            loop {
                let mut chunk = executor.new_chunk();
                executor.next(&mut chunk).unwrap_or_else(|e| panic!("{sql}: {e:?}"));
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
            (rows, table)
        });
        let memory = ctx.statement_memory();
        let peak = memory.stmt_tracker().max_consumed();
        let disk_peak = memory.stmt_disk_tracker().max_consumed();
        let after_close = (memory.stmt_tracker().bytes_consumed(), memory.stmt_disk_tracker().bytes_consumed());
        memory.finish_statement();
        rows.sort();
        Run { rows, table, events, peak, disk_peak, after_close, apply_concurrency }
    }
}

fn text(value: &Datum) -> String {
    match value {
        Datum::Null => "<nil>".to_owned(),
        value => value.sql_string().unwrap(),
    }
}

/// The HashAgg nodes the native build (routes off) builds below the join,
/// with the pull of the join's edge to each.
fn join_aggs(table: &[record::Entry]) -> Vec<(i32, super::tiforth_route_edge::Pull)> {
    table
        .iter()
        .filter_map(|entry| {
            let id = entry.plan.strip_prefix("HashAgg_")?.parse::<i32>().ok()?;
            Some((id, entry.edge.pull))
        })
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

/// Every open of the COUNT/aggregate route's executor in the run.
fn aggregate_route_opens(events: &[String]) -> Vec<&String> {
    events.iter().filter(|event| event.starts_with("open_plan ") && event.contains("::tiforth_sql_count::")).collect()
}

/// The `writes` of the route's native spill at node `id` (its close
/// trace), if the route ran the spill mode there.
fn spill_writes(events: &[String], id: i32) -> Option<u64> {
    let prefix = format!("TiForth BP native spill aggregate={id} ");
    let event = events.iter().find(|event| event.starts_with(&prefix))?;
    event.split(' ').find_map(|field| field.strip_prefix("writes=")).map(|value| value.parse().unwrap())
}

/// The quota for the spilling runs, as a fraction of the resident peak.
/// Measured at 2000 groups (peaks: V1 routes off 706,559 B, on 482,652 B;
/// V2 off 624,040 B, on 609,188 B): at a quarter of the routes-on peak both
/// routed V1 HashAggs write (1,794 and 1,810 pages) and every arm finishes
/// under LOG. At 7/8 one of them no longer writes.
const SPILL_QUOTA: (i64, i64) = (1, 4);

#[test]
fn hashjoin_children_take_the_spill_route_only_on_caller_pulls() {
    use super::tiforth_route_edge::Pull;
    let fixture = Fixture::new();
    let expected = rows();
    for (v2, pulls, routed) in [
        // V1 builds and probes on the caller: both children are routed.
        (false, [Pull::Caller, Pull::Caller], true),
        // V2: probe on the pool, build on a lane. Both stay native.
        (true, [Pull::Pool, Pull::Lane], false),
    ] {
        let name = if v2 { "v2" } else { "v1" };
        let resident = fixture.run(v2, 1 << 30, ALL_ON);
        assert_eq!(resident.rows, expected, "{name}: resident");
        let quota = resident.peak * SPILL_QUOTA.0 / SPILL_QUOTA.1;
        let off = fixture.run(v2, quota, OFF);
        assert_eq!(off.rows, expected, "{name}: routes off at quota {quota}");
        let aggs = join_aggs(&off.table);
        let mut actual_pulls: Vec<_> = aggs.iter().map(|(_, pull)| *pull as u8).collect();
        let mut expected_pulls: Vec<_> = pulls.iter().map(|pull| *pull as u8).collect();
        actual_pulls.sort();
        expected_pulls.sort();
        assert_eq!(actual_pulls, expected_pulls, "{name}: {aggs:?}");
        for &(id, _) in &aggs {
            assert_eq!(route_opens(&off.events, id), 0, "{name}: {:#?}", off.events);
        }
        let on = fixture.run(v2, quota, ALL_ON);
        assert_eq!(on.rows, expected, "{name}: routes on at quota {quota}");
        for &(id, pull) in &aggs {
            let opens = route_opens(&on.events, id);
            let writes = spill_writes(&on.events, id);
            if routed {
                assert_eq!(opens, 1, "{name}: HashAgg_{id} on {pull:?}: {:#?}", on.events);
                // The route ran its spill mode and wrote at this quota.
                assert!(writes.is_some_and(|writes| writes > 0), "{name}: HashAgg_{id} quota {quota}: {:#?}", on.events);
            } else {
                assert_eq!(opens, 0, "{name}: HashAgg_{id} on {pull:?}: {:#?}", on.events);
                assert_eq!(writes, None, "{name}: HashAgg_{id}");
            }
        }
    }
    // No spill file or disk charge outlives the statements.
    assert_eq!(fixture.dir.path().read_dir().unwrap().count(), 0);
    assert_eq!(fixture.storage.global_tracker().bytes_consumed(), 0);
}

/// The `o.k` values: the outer rows of the Apply cases, all distinct, so
/// each opens the inner side (no Apply cache hit). Key 1 joins no group
/// (SUM is NULL); 2004 joins them all.
const OUTER: &[i64] = &[1, 10, 1000, 1500, 2000, 2004];

/// A correlated scalar subquery over [`SQL`]'s V1 HashJoin of two grouped
/// HashAggs. The correlated filter reads both join sides, so it stays on
/// the join (an other condition), and each HashAgg aggregates its whole
/// table at each open of the inner side.
const APPLY_SQL: &str = "SELECT o.k, (SELECT /*+ NO_DECORRELATE() HASH_JOIN(l, r) */ SUM(l.c + r.c) FROM (SELECT a, COUNT(v) AS c FROM t GROUP BY a) l JOIN (SELECT a, COUNT(w) AS c FROM u GROUP BY a) r ON l.a = r.a WHERE l.a + r.c <= o.k) AS s FROM o";

/// [`APPLY_SQL`] with an outer LIMIT, which closes the Apply (and a
/// parallel Apply's in-flight inner rounds) after one row. The filter on
/// the subquery's value keeps the Limit above the Apply: a bare LIMIT would
/// be pushed through the outer join to `o`, leaving the Apply one outer row.
const APPLY_LIMIT_SQL: &str = "SELECT z.k, z.s FROM (SELECT o.k, (SELECT /*+ NO_DECORRELATE() HASH_JOIN(l, r) */ SUM(l.c + r.c) FROM (SELECT a, COUNT(v) AS c FROM t GROUP BY a) l JOIN (SELECT a, COUNT(w) AS c FROM u GROUP BY a) r ON l.a = r.a WHERE l.a + r.c <= o.k) AS s FROM o) z WHERE z.s IS NOT NULL LIMIT 1";

/// The inner side's value for `o.k` = `k`, from [`setup`]'s data: key `a`
/// joins `l.c` = 2 and `r.c` = `1 + a % 3`, and the keys with
/// `a + r.c <= k` are summed.
fn inner_sum(k: i64) -> String {
    let sums: Vec<i64> = (1..=GROUPS).filter(|a| a + 1 + a % 3 <= k).map(|a| 2 + 1 + a % 3).collect();
    if sums.is_empty() {
        "<nil>".to_owned()
    } else {
        sums.iter().sum::<i64>().to_string()
    }
}

/// The rows of [`APPLY_SQL`], sorted as [`Fixture::run_sql`] sorts them.
fn apply_rows() -> Vec<String> {
    let mut rows: Vec<_> = OUTER.iter().map(|k| format!("{k} {}", inner_sum(*k))).collect();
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
                "{}{} allowed={:?} open={:?} pull={:?}\n",
                "  ".repeat(entry.depth),
                entry.plan,
                entry.allowed,
                entry.edge.open,
                entry.edge.pull,
            )
        })
        .collect()
}

/// The `kind` entries built as a direct child of a HashJoin entry, in every
/// copy of the join (a parallel Apply builds one per worker and a serial
/// fallback).
fn join_children<'a>(table: &'a [record::Entry], kind: &str) -> Vec<&'a record::Entry> {
    let prefix = format!("{kind}_");
    let mut children = vec![];
    for (i, join) in table.iter().enumerate().filter(|(_, entry)| entry.plan.starts_with("HashJoin_")) {
        children.extend(
            table[i + 1..]
                .iter()
                .take_while(|entry| entry.depth > join.depth)
                .filter(|entry| entry.depth == join.depth + 1 && entry.plan.starts_with(&prefix)),
        );
    }
    children
}

/// Plan shape of the reopened cases: the HashAggs are the children of a V1
/// HashJoin (both pulled on the caller) on a reopened edge. 3aaaa538's
/// `child_edge` grants a reopened HashJoin child no edge route (the V1 arm
/// grants EDGE_GRANTED only when the edge is opened once, and APPLY_INNER
/// reaches only the Apply's inner root and a MaxOneRow or Limit child), so
/// COUNT is not admitted and #34 item 1's spill route is not reached: the
/// HashAggs stay native and spill natively. Returns their ids.
fn reopened_join_aggs(table: &[record::Entry], copies: usize, at: &str) -> Vec<i32> {
    use super::tiforth_route_edge::{Open, Pull, Route};
    let aggs = join_children(table, "HashAgg");
    assert_eq!(aggs.len(), 2 * copies, "{at}: join children:\n{}", plan_text(table));
    for entry in &aggs {
        assert_eq!(entry.edge.open, Open::Reopened, "{at}: {}:\n{}", entry.plan, plan_text(table));
        assert_eq!(entry.edge.pull, Pull::Caller, "{at}: {} (V1 pulls on the caller):\n{}", entry.plan, plan_text(table));
        assert!(!entry.allowed.contains(Route::Count), "{at}: {}:\n{}", entry.plan, plan_text(table));
    }
    let mut ids: Vec<i32> = aggs.iter().map(|entry| entry.plan["HashAgg_".len()..].parse().unwrap()).collect();
    ids.sort();
    ids.dedup();
    ids
}

#[test]
fn reopened_v1_hashjoin_children_spill_and_refund_under_apply() {
    let fixture = Fixture::new();
    let expected = apply_rows();
    for parallel in [false, true] {
        let name = if parallel { "parallel" } else { "serial" };
        let resident = fixture.run_sql(APPLY_SQL, false, 1 << 30, parallel, ALL_ON);
        assert_eq!(resident.rows, expected, "{name}: resident");
        assert_eq!(resident.disk_peak, 0, "{name}: spilled at the resident quota");
        // Plan shape: a serial Apply, or a parallel one at executor
        // concurrency 3.
        let concurrency = resident
            .apply_concurrency
            .unwrap_or_else(|| panic!("{name}: no Apply:\n{}", plan_text(&resident.table)));
        if parallel {
            assert_eq!(concurrency, 3, "{name}:\n{}", plan_text(&resident.table));
        } else {
            assert!(concurrency <= 1, "{name}: {concurrency}:\n{}", plan_text(&resident.table));
        }
        let quota = resident.peak * SPILL_QUOTA.0 / SPILL_QUOTA.1;
        for (arm, switches) in [("off", OFF), ("on", ALL_ON)] {
            let at = format!("{name} routes {arm} at quota {quota}");
            let run = fixture.run_sql(APPLY_SQL, false, quota, parallel, switches);
            assert_eq!(run.rows, expected, "{at}");
            // The Apply builds its inner side when it opens, so the recorded
            // build holds only the Apply's root edge: the trace events are
            // the evidence. No aggregate route opens and no route spill
            // trace is written (a parallel Apply's workers trace on their
            // own threads, unrecorded).
            assert_eq!(aggregate_route_opens(&run.events), Vec::<&String>::new(), "{at}");
            assert!(!run.events.iter().any(|event| event.starts_with("TiForth BP native spill")), "{at}: {:#?}", run.events);
            // The native HashAggs spilled, and the close refunded it all.
            assert!(run.disk_peak > 0, "{at}: no spill");
            assert_eq!(run.after_close, (0, 0), "{at}: memory and disk after close");
            assert_eq!(fixture.dir.path().read_dir().unwrap().count(), 0, "{at}");
            assert_eq!(fixture.storage.global_tracker().bytes_consumed(), 0, "{at}");
        }
        // An outer LIMIT stops the Apply after one row.
        let at = format!("{name} LIMIT at quota {quota}");
        let limited = fixture.run_sql(APPLY_LIMIT_SQL, false, quota, parallel, ALL_ON);
        assert_eq!(limited.rows.len(), 1, "{at}: {:?}", limited.rows);
        assert!(expected.contains(&limited.rows[0]) && !limited.rows[0].ends_with("<nil>"), "{at}: {:?}", limited.rows);
        assert!(limited.apply_concurrency.is_some(), "{at}: no Apply:\n{}", plan_text(&limited.table));
        assert_eq!(aggregate_route_opens(&limited.events), Vec::<&String>::new(), "{at}");
        assert_eq!(limited.after_close, (0, 0), "{at}: memory and disk after close");
        assert_eq!(fixture.dir.path().read_dir().unwrap().count(), 0, "{at}");
        assert_eq!(fixture.storage.global_tracker().bytes_consumed(), 0, "{at}");
    }
}

/// [`SQL`] built as an Apply's reopened inner side (the edge and
/// `build_with_apply_reopen` that `build_apply` uses, as
/// `tiforth_reopened_route_tests::apply_inner_hash_join_refunds_each_reopened_round`
/// does), at a quota that makes its HashAggs spill, and opened for four
/// rounds: two read to the end and two closed after the first chunk. After
/// each close the statement's memory and disk trackers, the spill
/// storage's tracker and its directory are empty.
#[test]
fn reopened_v1_hashjoin_children_refund_after_each_round() {
    let off = refund_after_each_round("off", OFF);
    let on = refund_after_each_round("on", ALL_ON);
    // A round's close leaves statement memory to the native operators,
    // which release it at the drop (asserted there). The routes add none,
    // and it does not grow across rounds.
    for (arm, rounds) in [("off", &off), ("on", &on)] {
        assert!(rounds.iter().all(|&bytes| bytes <= rounds[0]), "{arm}: memory grows across rounds: {rounds:?}");
    }
    assert!(on.iter().zip(&off).all(|(on, off)| on <= off), "routes on keep more: on {on:?}, off {off:?}");
}

/// Runs the four rounds with `switches` and returns the statement memory
/// after each round's close. Disk, spill storage and spill files are empty
/// after every close, and memory too after the drop.
fn refund_after_each_round(arm: &str, switches: &[(&str, &str)]) -> Vec<i64> {
    use super::tiforth_route_edge::{Open, Route, RouteSet};
    let fixture = Fixture::new();
    let resident = fixture.run(false, 1 << 30, OFF);
    let quota = resident.peak * SPILL_QUOTA.0 / SPILL_QUOTA.1;
    let ctx = fixture.ctx(false, quota);
    let memory = ctx.statement_memory();
    let tidb_ast::Stmt::Query(query) = ctx.parse(SQL).unwrap() else {
        panic!("not a query: {SQL}")
    };
    let mut physical = crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx)
        .unwrap_or_else(|e| panic!("{SQL}: {e:?}"));
    prepare_execution_plan(&mut physical, &fixture.catalog, &ctx).unwrap();
    let switch = |name: &str| switches.iter().find(|(key, _)| *key == name).map(|(_, value)| (*value).to_owned());
    let assert_no_disk = |at: &str| {
        assert_eq!(memory.stmt_disk_tracker().bytes_consumed(), 0, "{arm} {at}: disk");
        assert_eq!(fixture.storage.global_tracker().bytes_consumed(), 0, "{arm} {at}: spill storage");
        assert_eq!(fixture.dir.path().read_dir().unwrap().count(), 0, "{arm} {at}: spill files");
    };
    let expected = rows();
    let ((ids, after_rounds), events) = crate::host_parity::record_events(|| {
        let mut state = query_build_state_with(&query, &ctx, &switch);
        // The Apply's inner edge (`child_edge` grants APPLY_INNER there).
        let edge = RouteEdge {
            open: Open::Reopened,
            grants: RouteSet::of(&[Route::Count, Route::Projection, Route::Selection, Route::HashJoin]),
            ..RouteEdge::root()
        };
        let (built, table) = record::entries(|| {
            build_with_apply_reopen(&physical, &fixture.catalog, &ctx, &mut state, edge, true)
        });
        let mut executor = built.unwrap_or_else(|e| panic!("{SQL}: {e:?}"));
        let ids = reopened_join_aggs(&table, 1, "reopened inner");
        let types: Vec<_> = executor.ret_field_types().to_vec();
        let mut after_rounds = vec![];
        for (round, complete) in [true, false, true, false].into_iter().enumerate() {
            executor.open().unwrap_or_else(|e| panic!("round {round}: {e:?}"));
            let mut rows = vec![];
            loop {
                let mut chunk = executor.new_chunk();
                executor.next(&mut chunk).unwrap_or_else(|e| panic!("round {round}: {e:?}"));
                if chunk.num_rows() == 0 {
                    break;
                }
                for i in 0..chunk.num_rows() {
                    let row = chunk.get_row(i).get_datum_row(&types);
                    rows.push(row.iter().map(text).collect::<Vec<_>>().join(" "));
                }
                if !complete {
                    break;
                }
            }
            if complete {
                rows.sort();
                assert_eq!(rows, expected, "{arm} round {round}");
            } else {
                assert!(!rows.is_empty(), "{arm} round {round}");
            }
            executor.close().unwrap();
            assert_no_disk(&format!("after round {round}"));
            after_rounds.push(memory.stmt_tracker().bytes_consumed());
        }
        drop(executor);
        assert_no_disk("after drop");
        assert_eq!(memory.stmt_tracker().bytes_consumed(), 0, "{arm} after drop: memory");
        (ids, after_rounds)
    });
    eprintln!("{arm}: statement memory after each round's close: {after_rounds:?}");
    // The native HashAggs spilled; the route took neither.
    assert!(memory.stmt_disk_tracker().max_consumed() > 0, "{arm}: no spill at quota {quota}");
    for &id in &ids {
        assert_eq!(route_opens(&events, id), 0, "{arm} HashAgg_{id}: {events:#?}");
        assert_eq!(spill_writes(&events, id), None, "{arm} HashAgg_{id}");
    }
    memory.finish_statement();
    after_rounds
}
