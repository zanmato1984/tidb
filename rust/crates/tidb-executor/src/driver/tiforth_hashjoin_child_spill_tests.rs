//! The HashAgg route's spill mode below a native HashJoin (#34).
//!
//! With spill storage configured and `tmp_storage_on_oom` on, the native
//! HashAgg registers its soft-limit spill action, and the route would run
//! the spill mode in its place. V1 pulls both children on the caller's
//! thread. V2 reads its build child on a dedicated lane and its probe
//! child on the shared CPU pool, whose threads hand the spill I/O to the
//! lane (#34 PR 2). Each case runs the statement at a quota below the
//! resident peak with the routes off and on, asserts which HashAgg node the
//! route opens (its `open_plan` event) and that each routed one wrote spill
//! pages, and compares the rows with the expected rows.
//!
//! The statements run under the LOG action. The join and the readers hold
//! memory no spill releases: under CANCEL the native V1 statement fails
//! (8175) at every quota below about 19/20 of its resident peak, where the
//! route, which holds less, spills nothing. Under LOG both arms finish at
//! the test quota and the eligible children spill.
//!
//! The same V1 join runs on an Apply's inner side (reopened per outer row,
//! serial and parallel Apply), with serial and parallel HashAggs: both its
//! HashAggs run in TiForth there too, and the statement's close (after an
//! outer LIMIT too) leaves no memory, disk charge or spill file. Between
//! reopened rounds the native V1 join keeps its spilled build rows and some
//! statement memory until the drop; the routes are compared with that round
//! by round. The expected rows are computed from the fixture data.
use super::tiforth_reopened_route_tests::prepared_below_apply;
use super::*;
use std::time::Duration;
use tidb_datatype::Datum;
use tidb_spill_storage::{SpillEncryptionMethod, SpillStorage, SpillStorageSpec};
use tidb_sqlkiller::KillSignal;
use tidb_vardef::OomAction;

/// Groups per side. Enough that a quota below the resident peak makes both
/// HashAggs spill.
const GROUPS: i64 = 2000;

/// `t` has two rows per key and `u` has `1 + key % 3`, so each joined row is
/// `key 2 (1 + key % 3)`. `o` holds the [`OUTER`] values, the outer side of
/// the Apply cases.
fn setup() -> Vec<String> {
    let t: Vec<_> = (1..=GROUPS)
        .flat_map(|a| [format!("({a},{a},{a},1)"), format!("({a},{a},{},2)", a + 1)])
        .collect();
    let u: Vec<_> = (1..=GROUPS)
        .flat_map(|a| (0..=a % 3).map(move |k| format!("({a},{k},0,{k})")))
        .collect();
    let o: Vec<_> = OUTER.iter().map(|k| format!("({k})")).collect();
    vec![
        // `a` is NOT NULL: the inner join's derived `a IS NOT NULL` filter
        // would otherwise sit in each reader's coprocessor plan.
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
    let mut rows: Vec<_> = (1..=GROUPS)
        .map(|a| format!("{a} 2 {}", 1 + a % 3))
        .collect();
    rows.sort();
    rows
}

struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: tidb_store_driver_txn::cluster_storage_test_util::SharedMemStorage,
    dir: tempfile::TempDir,
    storage: Arc<SpillStorage>,
    /// The HashAgg partial and final concurrency, if not the defaults.
    hashagg: Option<(usize, usize)>,
    /// The joins these tests run routes below.
    _native: super::tiforth_segments::Kept,
}

#[derive(Clone, Copy)]
enum Fetch {
    All,
    FirstChunk,
    KillAtSpillSeal,
}

struct Run {
    /// The statement error's code, SQLSTATE and message.
    error: Option<(u16, [u8; 5], String)>,
    rows: Vec<String>,
    /// What each node built, on every thread, recorded.
    routes: Vec<tiforth_routes::Row>,
    events: Vec<String>,
    /// The statement tracker's peak.
    peak: i64,
    /// The statement disk tracker's peak: above 0 when an operator spilled.
    disk_peak: i64,
    explain_disk: Vec<(i32, String)>,
    /// The statement memory and disk trackers after the executor's close.
    after_close: (i64, i64),
    /// The concurrency of the plan's first Apply, if it has one.
    apply_concurrency: Option<usize>,
    /// The HashJoins' HashAgg children ([`join_child_aggs`]).
    join_child_aggs: Vec<(i32, Side)>,
    /// Each TiForth segment member's id with its segment root's, whose
    /// executor runs it.
    segment_roots: HashMap<i32, i32>,
    physical: PhysicalPlan,
    /// `physical`'s tree, for failure messages.
    plan: String,
}

/// A HashJoin's child.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Build,
    Probe,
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
            hashagg: None,
            _native: super::tiforth_segments::Kept::native_joins(),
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

    /// The fixture with serial HashAggs (partial and final concurrency 1).
    fn serial_hashagg() -> Self {
        Self {
            hashagg: Some((1, 1)),
            ..Self::new()
        }
    }

    fn ctx(&self, v2: bool, quota: i64) -> crate::StmtContext {
        self.apply_ctx(v2, quota, false, OomAction::Log)
    }

    /// `parallel` asks for a parallel Apply at executor concurrency 3, as
    /// `tiforth_reopened_route_tests` does.
    fn apply_ctx(
        &self,
        v2: bool,
        quota: i64,
        parallel: bool,
        action: OomAction,
    ) -> crate::StmtContext {
        use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = if parallel { 3.0 } else { 1.0 };
        env.session.projection_concurrency = 1.0;
        env.session.use_hash_join_v2 = v2;
        env.session.shuffle_options.window_concurrency = 1;
        env.session.shuffle_options.stream_agg_concurrency = 1;
        if let Some((_, final_)) = self.hashagg {
            env.session.hashagg_final_concurrency = final_ as f64;
        }
        // COUNT stays off the coprocessor, so each HashAgg counts in
        // complete mode at the root, where the route binds it.
        let blacklist: HashMap<String, u32> = [("count".to_owned(), 1)].into();
        let memory = tidb_variable::mem_quota::StatementMemory::new(quota, action, 1);
        let ctx = crate::StmtContext::for_query_with_memory(memory)
            .with_optimizer_cost_env(env)
            .with_projection_push_down(false)
            .with_executor_chunk_sizes(32, 32)
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_pushdown_blacklists((blacklist.into(), Default::default()))
            .with_spill_storage(self.storage.clone())
            .with_tmp_storage_on_oom(true)
            .with_parallel_apply(parallel)
            .with_txn_store(Box::new(self.store.clone()));
        match self.hashagg {
            Some((partial, final_)) => ctx.with_hashagg_concurrency(partial, final_),
            None => ctx,
        }
    }

    fn run(&self, v2: bool, quota: i64, switch: bool) -> Run {
        self.run_sql(SQL, v2, quota, false, switch)
    }

    fn run_sql(&self, sql: &str, v2: bool, quota: i64, parallel: bool, switch: bool) -> Run {
        let ctx = self.apply_ctx(v2, quota, parallel, OomAction::Log);
        self.run_with(sql, &ctx, switch)
    }

    /// Run the full query in an already configured context.
    fn run_with(&self, sql: &str, ctx: &crate::StmtContext, switch: bool) -> Run {
        let result = self.run_in_context(sql, ctx, switch, Fetch::All);
        assert_eq!(result.error, None, "{sql}: {:#?}", result.events);
        result
    }

    fn run_in_context(
        &self,
        sql: &str,
        ctx: &crate::StmtContext,
        switch: bool,
        fetch: Fetch,
    ) -> Run {
        let ctx = &ctx.clone().with_tiforth_enabled(switch);
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let mut physical = crate::driver::optimize_query_stmt(&query, &self.catalog, "test", ctx)
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        prepare_execution_plan(&mut physical, &self.catalog, ctx).unwrap();
        let apply_concurrency = apply_concurrency(&physical);
        let join_child_aggs = join_child_aggs(&physical);
        let mut segment_roots = HashMap::new();
        collect_segment_roots(&physical, &mut segment_roots);
        let plan = physical_text(&physical, 0);
        let run = || {
            let state = query_build_state();
            let mut executor = build_root(&physical, &self.catalog, ctx, state)
                .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            let types: Vec<_> = executor.ret_field_types().to_vec();
            let mut rows = vec![];
            let pause = matches!(fetch, Fetch::KillAtSpillSeal)
                .then(crate::driver::physical_builder::pause_next_spill_seal);
            executor.open().unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            let error = std::thread::scope(|scope| {
                let kill = pause.map(|(sealing, resume)| {
                    let killer = ctx.statement_memory().sql_killer().clone();
                    scope.spawn(move || {
                        sealing
                            .recv_timeout(Duration::from_secs(5))
                            .expect("spill reached seal");
                        killer.send_kill_signal(KillSignal::QueryInterrupted);
                        let _ = resume.send(());
                    })
                });
                let error = loop {
                    let mut chunk = executor.new_chunk();
                    if let Err(error) = executor.next(&mut chunk) {
                        let error = crate::driver::DriverError::from(error).to_mysql_error();
                        break Some((error.code, error.state, error.message));
                    }
                    if chunk.num_rows() == 0 {
                        break None;
                    }
                    for i in 0..chunk.num_rows() {
                        let row = chunk.get_row(i).get_datum_row(&types);
                        rows.push(row.iter().map(text).collect::<Vec<_>>().join(" "));
                    }
                    if matches!(fetch, Fetch::FirstChunk) {
                        break None;
                    }
                };
                if let Some(kill) = kill {
                    kill.join().unwrap();
                }
                error
            });
            executor.close().unwrap();
            drop(executor);
            (rows, error)
        };
        let (((mut rows, error), routes), events) =
            crate::host_parity::record_events(|| tiforth_routes::capture::rows(run));
        let memory = ctx.statement_memory();
        let peak = memory.stmt_tracker().max_consumed();
        let disk_peak = memory.stmt_disk_tracker().max_consumed();
        let after_close = (
            memory.stmt_tracker().bytes_consumed(),
            memory.stmt_disk_tracker().bytes_consumed(),
        );
        let explain_disk = if ctx.executor_runtime_stats_source().is_some() {
            explain_hashagg_disk(&physical, &self.catalog, ctx)
        } else {
            Vec::new()
        };
        memory.finish_statement();
        rows.sort();
        Run {
            rows,
            error,
            routes,
            events,
            peak,
            disk_peak,
            explain_disk,
            after_close,
            apply_concurrency,
            join_child_aggs,
            segment_roots,
            physical,
            plan,
        }
    }
}

impl Run {
    /// Whether every executor built for node `id` runs in TiForth, an Apply
    /// worker's included, whose opens `events` does not hold.
    fn in_tiforth(&self, id: i32) -> bool {
        let node = id.to_string();
        let mut rows = self.routes.iter().filter(|row| row.node == node).peekable();
        rows.peek().is_some() && rows.all(|row| row.engine == "tiforth")
    }

    /// The opens of the TiForth executor that runs node `id`: its segment
    /// root's.
    fn route_opens(&self, id: i32) -> usize {
        route_opens(
            &self.events,
            self.segment_roots.get(&id).copied().unwrap_or(id),
        )
    }
}

/// The members of `plan`'s TiForth segments, each with its segment's root.
fn collect_segment_roots(plan: &PhysicalPlan, roots: &mut HashMap<i32, i32>) {
    if let TiForthMark::Member { root } = &plan.base().tiforth {
        roots.insert(plan.id(), *root);
    }
    for child in plan.children() {
        collect_segment_roots(child, roots);
    }
}

fn text(value: &Datum) -> String {
    match value {
        Datum::Null => "<nil>".to_owned(),
        value => value.sql_string().unwrap(),
    }
}

fn explain_hashagg_disk(
    plan: &PhysicalPlan,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
) -> Vec<(i32, String)> {
    let (columns, rows) = crate::explain::explain_connection_plan(
        plan,
        catalog,
        ctx,
        tidb_sessionctx::explain_format::ExplainFormat::Row,
    )
    .unwrap();
    let disk = columns.iter().position(|(name, _)| name == "disk").unwrap();
    rows.iter()
        .filter_map(|row| {
            let name = text(&row[0]);
            let id = name.split_once("HashAgg_")?.1.split('(').next()?.trim();
            Some((id.parse().unwrap(), text(&row[disk])))
        })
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

/// The `writes` of the route's native spill at node `id` (its close
/// trace), if the route ran the spill mode there.
fn spill_writes(events: &[String], id: i32) -> Option<u64> {
    let prefix = format!("TiForth BP native spill aggregate={id} ");
    let event = events.iter().find(|event| event.starts_with(&prefix))?;
    event
        .split(' ')
        .find_map(|field| field.strip_prefix("writes="))
        .map(|value| value.parse().unwrap())
}

/// The quota for the spilling runs, as a fraction of the resident peak.
/// Measured at 2000 groups (peaks: V1 routes off 706,559 B, on 482,652 B;
/// V2 off 624,040 B, on 609,188 B): at a quarter of the routes-on peak both
/// routed V1 HashAggs write (1,794 and 1,810 pages) and every arm finishes
/// under LOG. At 7/8 one of them no longer writes.
const SPILL_QUOTA: (i64, i64) = (1, 4);

#[test]
fn explain_keeps_routed_hashagg_disk_peaks_after_close() {
    let fixture = Fixture::new();
    for v2 in [false, true] {
        let resident = fixture.run(v2, 1 << 30, true);
        let spill_quota = resident.peak * SPILL_QUOTA.0 / SPILL_QUOTA.1;
        for (quota, tmp_storage, spills) in [
            (spill_quota, true, true),
            (1 << 30, true, false),
            (1 << 30, false, false),
        ] {
            let context = || {
                crate::explain::explain_analyze_context(
                    &fixture.ctx(v2, quota).with_tmp_storage_on_oom(tmp_storage),
                )
            };
            let native = fixture.run_with(SQL, &context(), false);
            let routed = fixture.run_with(SQL, &context(), true);
            let targets: Vec<_> = native
                .join_child_aggs
                .iter()
                .filter(|(_, side)| !v2 || *side == Side::Build)
                .copied()
                .collect();
            assert_eq!(targets.len(), if v2 { 1 } else { 2 });
            for (id, _) in targets {
                let shape = format!("v2={v2}, quota={quota}, HashAgg_{id}");
                assert_eq!(routed.route_opens(id), 1, "{shape}");
                let disk = |run: &Run| {
                    run.explain_disk
                        .iter()
                        .find(|(node, _)| *node == id)
                        .unwrap_or_else(|| panic!("{shape}: {:?}", run.explain_disk))
                        .1
                        .clone()
                };
                if spills {
                    let prefix = format!("TiForth BP native spill aggregate={id} ");
                    let peak: i64 = routed
                        .events
                        .iter()
                        .find_map(|event| event.strip_prefix(&prefix))
                        .unwrap()
                        .split_whitespace()
                        .find_map(|field| field.strip_prefix("peak="))
                        .unwrap()
                        .parse()
                        .unwrap();
                    assert!(peak > 0, "{shape}");
                    assert_eq!(disk(&routed), tidb_memory::format_bytes(peak), "{shape}");
                } else {
                    let expected = if tmp_storage { "0 Bytes" } else { "N/A" };
                    assert_eq!(disk(&native), expected, "{shape}");
                    assert_eq!(disk(&routed), disk(&native), "{shape}");
                }
            }
            assert_eq!(routed.after_close, (0, 0));
            assert_eq!(fixture.dir.path().read_dir().unwrap().count(), 0);
        }
    }
}

#[test]
fn hashjoin_children_take_the_spill_route() {
    check_spill_route(false);
    check_spill_route(true);
}

/// R1-spill (#34 PR 2): the V2 probe child's spill route on a shared pool
/// with one worker. The route hands its spill I/O to the lane and the only
/// pool thread waits for it; nothing it waits for needs a second pool
/// thread.
#[test]
fn v2_probe_child_spills_on_one_pool_worker() {
    use super::tiforth_sql_projection::tiforth_sql_push::tests::executor_thread_rules::with_public_workers;
    with_public_workers(
        module_path!(),
        "v2_probe_child_spills_on_one_pool_worker",
        1,
        || {
            check_spill_route(true);
        },
    );
}

/// R1-spill under CANCEL (#34 PR 2): the quota KILL while the only shared
/// pool thread runs, or waits for, the V2 probe child's spill route. PR 1
/// fixed a deadlock between that KILL and a lane read; the route below the
/// probe puts the pool thread on the same path. At each quota the statement
/// either spills and finishes with the expected rows or fails with 8175,
/// within `with_public_workers`' deadline, and leaves no memory, disk
/// charge or spill file. The lowest quotas must reach the KILL.
#[test]
fn v2_probe_child_spill_under_cancel_on_one_pool_worker() {
    use super::tiforth_sql_projection::tiforth_sql_push::tests::executor_thread_rules::with_public_workers;
    with_public_workers(
        module_path!(),
        "v2_probe_child_spill_under_cancel_on_one_pool_worker",
        1,
        || {
            let fixture = Fixture::new();
            let expected = rows();
            let resident = fixture.run(true, 1 << 30, true);
            assert_eq!(resident.rows, expected, "resident");
            let probe = probe_agg(&resident);
            let mut killed = 0;
            for (num, den) in [(7, 8), (1, 2), (1, 4), (1, 8), (1, 16)] {
                let quota = resident.peak * num / den;
                let label = format!("CANCEL at {num}/{den} of {} = {quota}", resident.peak);
                let ctx = fixture.apply_ctx(true, quota, false, OomAction::Cancel);
                let run = fixture.run_in_context(SQL, &ctx, true, Fetch::All);
                assert_eq!(run.route_opens(probe), 1, "{label}: {:#?}", run.events);
                match run.error {
                    None => assert_eq!(run.rows, expected, "{label}"),
                    Some((code, state, ref message)) => {
                        assert_eq!(
                            (code, state),
                            (8175, *b"HY000"),
                            "{label}: {message}: {:#?}",
                            run.events
                        );
                        killed += 1;
                    }
                }
                assert_clean(&fixture, &run, &label);
            }
            assert!(killed > 0, "no quota reached the KILL");
        },
    );
}

/// Runs [`SQL`] at [`SPILL_QUOTA`] of its routes-on resident peak with
/// the routes off and on. With the routes on, the join's HashAgg child on
/// each side takes the route and its spill mode writes. Rows match the
/// expected rows in every arm, and no spill file or disk charge outlives the
/// statements.
fn check_spill_route(v2: bool) {
    let fixture = Fixture::new();
    let expected = rows();
    let name = if v2 { "v2" } else { "v1" };
    let resident = fixture.run(v2, 1 << 30, true);
    assert_eq!(resident.rows, expected, "{name}: resident");
    let quota = resident.peak * SPILL_QUOTA.0 / SPILL_QUOTA.1;
    let off = fixture.run(v2, quota, false);
    assert_eq!(off.rows, expected, "{name}: routes off at quota {quota}");
    let aggs = &off.join_child_aggs;
    assert_eq!(aggs.len(), 2, "{name}:\n{}", off.plan);
    for &(id, _) in aggs {
        assert_eq!(off.route_opens(id), 0, "{name}: {:#?}", off.events);
    }
    let on = fixture.run(v2, quota, true);
    assert_eq!(on.rows, expected, "{name}: routes on at quota {quota}");
    for &(id, side) in aggs {
        assert_eq!(
            on.route_opens(id),
            1,
            "{name}: {side:?} HashAgg_{id}: {:#?}",
            on.events
        );
        // The route ran its spill mode and wrote at this quota.
        let writes = spill_writes(&on.events, id);
        assert!(
            writes.is_some_and(|writes| writes > 0),
            "{name}: {side:?} HashAgg_{id} at quota {quota}: {:#?}",
            on.events
        );
    }
    assert_eq!(
        on.after_close,
        (0, 0),
        "{name}: memory and disk after close"
    );
    assert_eq!(
        fixture.dir.path().read_dir().unwrap().count(),
        0,
        "{name}: spill files"
    );
    assert_eq!(
        fixture.storage.global_tracker().bytes_consumed(),
        0,
        "{name}"
    );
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
    let sums: Vec<i64> = (1..=GROUPS)
        .filter(|a| a + 1 + a % 3 <= k)
        .map(|a| 2 + 1 + a % 3)
        .collect();
    if sums.is_empty() {
        "<nil>".to_owned()
    } else {
        sums.iter().sum::<i64>().to_string()
    }
}

/// The rows of [`APPLY_SQL`], sorted as [`Fixture::run_sql`] sorts them.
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

/// The build and the probe child of the HashJoin `plan`; `None` for any
/// other node.
fn join_sides(plan: &PhysicalPlan) -> Option<[(&PhysicalPlan, Side); 2]> {
    let PhysicalPlan::HashJoin(join) = plan else {
        return None;
    };
    let build = if join.use_outer_to_build {
        1 - join.inner_child_idx
    } else {
        join.inner_child_idx
    };
    let children = plan.children();
    Some([
        (&children[build], Side::Build),
        (&children[1 - build], Side::Probe),
    ])
}

/// The HashAggs below a HashJoin in `plan`, each the join's child or reached
/// through a Projection or Selection, with the side it is on.
fn join_child_aggs(plan: &PhysicalPlan) -> Vec<(i32, Side)> {
    fn agg_below(plan: &PhysicalPlan) -> Option<i32> {
        match plan {
            PhysicalPlan::HashAgg(_) => Some(plan.id()),
            PhysicalPlan::Projection(_) | PhysicalPlan::Selection(_) => {
                agg_below(plan.children().first()?)
            }
            _ => None,
        }
    }
    let mut ids = vec![];
    for (child, side) in join_sides(plan).into_iter().flatten() {
        ids.extend(agg_below(child).map(|id| (id, side)));
    }
    for child in plan.children() {
        ids.extend(join_child_aggs(child));
    }
    ids
}

/// The physical tree, for failure messages.
fn physical_text(plan: &PhysicalPlan, depth: usize) -> String {
    let mut text = format!(
        "{}{}_{}\n",
        "  ".repeat(depth),
        plan.base().base.tp(),
        plan.id()
    );
    for child in plan.children() {
        text += &physical_text(child, depth + 1);
    }
    text
}

/// The one HashAgg child on the probe side of `run`'s HashJoin.
fn probe_agg(run: &Run) -> i32 {
    let probe: Vec<_> = (run.join_child_aggs.iter())
        .filter(|(_, side)| *side == Side::Probe)
        .collect();
    let [(id, _)] = probe[..] else {
        panic!("one HashAgg on the probe side:\n{}", run.plan);
    };
    *id
}

#[test]
fn serial_hashagg_reopen_after_partial_read() {
    let fixture = Fixture::serial_hashagg();
    let ctx = fixture.ctx(false, 1 << 30).with_tiforth_enabled(false);
    let sql = "SELECT /*+ HASH_AGG() */ a, COUNT(w) AS c FROM u WHERE a <= 64 GROUP BY a";
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("expected SELECT");
    };
    let mut plan =
        crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx).unwrap();
    prepare_execution_plan(&mut plan, &fixture.catalog, &ctx).unwrap();
    let plan_text = physical_text(&plan, 0);
    assert!(plan_text.contains("HashAgg"), "{plan_text}");
    let state = query_build_state();
    let mut executor = build_root(&plan, &fixture.catalog, &ctx, state).unwrap();

    for (round, expected_rows) in [(1, 64), (2, 32), (3, 64)] {
        executor.open().unwrap();
        let mut keys = Vec::new();
        loop {
            let mut chunk = executor.new_chunk();
            executor.next(&mut chunk).unwrap();
            if chunk.num_rows() == 0 {
                break;
            }
            assert_eq!(chunk.num_rows(), 32, "execution {round}");
            keys.extend((0..chunk.num_rows()).map(|row| chunk.get_row(row).get_int64(0)));
            if round == 2 {
                break;
            }
        }
        executor.close().unwrap();
        keys.sort_unstable();
        assert_eq!(
            keys,
            (1..=expected_rows).collect::<Vec<_>>(),
            "execution {round}"
        );
    }
}

/// The Apply cases with serial HashAggs. The outer Apply still runs in
/// parallel when asked; [`reopened_v1_hashjoin_children_under_apply_parallel_hashagg`]
/// runs them with parallel HashAggs.
#[test]
fn reopened_v1_hashjoin_children_spill_and_refund_under_apply() {
    apply_inner_spill_and_refund(&Fixture::serial_hashagg());
}

/// [`reopened_v1_hashjoin_children_spill_and_refund_under_apply`] with the
/// default (parallel) HashAggs. It used to hang natively now and then,
/// routes off included (#45): a parallel HashAgg final worker's restore
/// crossed the quota and, holding the statement tracker's action lock,
/// waited in a V1 HashJoin row container's spill action for a HashJoin
/// build thread to finish its add. That add's next consume waited for the
/// same lock, and the other HashAgg workers waited on their `WaitGroup`s.
/// `tidb-chunk`'s `a_later_action_does_not_wait_for_another_threads_add`
/// pins the fix.
#[test]
fn reopened_v1_hashjoin_children_under_apply_parallel_hashagg() {
    apply_inner_spill_and_refund(&Fixture::new());
}

/// The Apply cases, serial and parallel Apply, on `fixture`.
fn apply_inner_spill_and_refund(fixture: &Fixture) {
    let expected = apply_rows();
    for parallel in [false, true] {
        let name = if parallel { "parallel" } else { "serial" };
        let resident = fixture.run_sql(APPLY_SQL, false, 1 << 30, parallel, true);
        assert_eq!(resident.rows, expected, "{name}: resident");
        assert_eq!(
            resident.disk_peak, 0,
            "{name}: spilled at the resident quota"
        );
        // Plan shape: a serial Apply, or a parallel one at executor
        // concurrency 3.
        let concurrency = resident
            .apply_concurrency
            .unwrap_or_else(|| panic!("{name}: no Apply:\n{}", resident.plan));
        if parallel {
            assert_eq!(concurrency, 3, "{name}:\n{}", resident.plan);
        } else {
            assert!(
                concurrency <= 1,
                "{name}: {concurrency}:\n{}",
                resident.plan
            );
        }
        let quota = resident.peak * SPILL_QUOTA.0 / SPILL_QUOTA.1;
        for (arm, switch) in [("off", false), ("on", true)] {
            let at = format!("{name} routes {arm} at quota {quota}");
            eprintln!("apply case: {at}");
            let run = fixture.run_sql(APPLY_SQL, false, quota, parallel, switch);
            assert_eq!(run.rows, expected, "{at}");
            assert_eq!(
                run.join_child_aggs.len(),
                2,
                "{at}: {:?}\n{}",
                run.join_child_aggs,
                run.plan
            );
            for &(id, _) in &run.join_child_aggs {
                let routes = &run.routes;
                assert_eq!(
                    run.in_tiforth(id),
                    switch,
                    "{at}: HashAgg_{id}: {routes:#?}"
                );
            }
            // The statement spilled, and the close refunded it all.
            assert!(run.disk_peak > 0, "{at}: no spill");
            assert_eq!(run.after_close, (0, 0), "{at}: memory and disk after close");
            assert_eq!(fixture.dir.path().read_dir().unwrap().count(), 0, "{at}");
            assert_eq!(fixture.storage.global_tracker().bytes_consumed(), 0, "{at}");
        }
        // An outer LIMIT stops the Apply after one row.
        let at = format!("{name} LIMIT at quota {quota}");
        eprintln!("apply case: {at}");
        let limited = fixture.run_sql(APPLY_LIMIT_SQL, false, quota, parallel, true);
        assert_eq!(limited.rows.len(), 1, "{at}: {:?}", limited.rows);
        assert!(
            expected.contains(&limited.rows[0]) && !limited.rows[0].ends_with("<nil>"),
            "{at}: {:?}",
            limited.rows
        );
        assert!(
            limited.apply_concurrency.is_some(),
            "{at}: no Apply:\n{}",
            limited.plan
        );
        for &(id, _) in &limited.join_child_aggs {
            let routes = &limited.routes;
            assert!(limited.in_tiforth(id), "{at}: HashAgg_{id}: {routes:#?}");
        }
        assert_eq!(
            limited.after_close,
            (0, 0),
            "{at}: memory and disk after close"
        );
        assert_eq!(fixture.dir.path().read_dir().unwrap().count(), 0, "{at}");
        assert_eq!(fixture.storage.global_tracker().bytes_consumed(), 0, "{at}");
    }
}

/// [`SQL`] built as an Apply's reopened inner side (as
/// `tiforth_reopened_route_tests::apply_inner_hash_join_refunds_each_reopened_round`
/// does), at a quota that makes its HashAggs spill, and opened for four
/// rounds: two read to the end and two closed after the first chunk.
///
/// Natively (routes off) a round's close does not release everything: the
/// V1 HashJoin keeps its spilled build rows (two `DataInDiskByRows` files,
/// 80,000 B of disk) until the drop, replacing them at each reopen, and
/// keeps 141,392 B of statement memory after a round read to the end. A
/// round closed early, and the drop, leave a few hundred bytes more that
/// vary from run to run (0 to 1,133 B and 0 to 863 B in ten runs). So the
/// routes are compared with the native run round by round:
/// - disk, spill storage and spill files are at most routes off's after
///   every close, do not grow across rounds, and are empty after the drop;
/// - statement memory after a round read to the end is at most routes off's;
/// - after a round closed early and after the drop, routes on keep at most
///   [`EARLY_CLOSE_SLACK`] above the full round's memory (and above 0).
/// TiForth's own allocations are charged to the statement tracker through
/// its host allocator; it keeps no separate reservation to check.
#[test]
fn reopened_v1_hashjoin_children_refund_after_each_round() {
    let off = refund_after_each_round("off", false);
    let on = refund_after_each_round("on", true);
    eprintln!("off: {off:?}\non: {on:?}");
    for (arm, rounds) in [("off", &off), ("on", &on)] {
        for round in 0..ROUNDS.len() {
            assert!(
                rounds.disk[round] <= rounds.disk[0] && rounds.files[round] <= rounds.files[0],
                "{arm}: disk grows: {rounds:?}"
            );
        }
    }
    for round in 0..ROUNDS.len() {
        assert!(
            on.disk[round] <= off.disk[round]
                && on.storage[round] <= off.storage[round]
                && on.files[round] <= off.files[round],
            "round {round}: disk, spill storage and spill files"
        );
        if ROUNDS[round] {
            assert!(
                on.memory[round] <= off.memory[round],
                "round {round}: memory after a full round"
            );
        } else {
            assert!(
                on.memory[round] <= on.memory[0] + EARLY_CLOSE_SLACK,
                "round {round}: memory after an early close: {on:?}"
            );
        }
    }
    assert!(
        on.after_drop <= EARLY_CLOSE_SLACK,
        "memory after the drop: {on:?}"
    );
}

/// Rounds of [`reopened_v1_hashjoin_children_refund_after_each_round`]:
/// `true` reads to the end, `false` closes after the first chunk.
const ROUNDS: [bool; 4] = [true, false, true, false];

/// The most statement memory routes on may keep after an early close or
/// the drop, above what a full round keeps: over three times the native
/// maximum seen (1,133 B). A leaked batch or hash table is far larger.
const EARLY_CLOSE_SLACK: i64 = 4096;

/// What each round's close left, per [`ROUNDS`] entry.
#[derive(Debug)]
struct Rounds {
    memory: Vec<i64>,
    disk: Vec<i64>,
    storage: Vec<i64>,
    files: Vec<usize>,
    /// Statement memory after the drop.
    after_drop: i64,
}

/// Runs the [`ROUNDS`] with the TiForth switch `switch`. Disk, spill storage
/// and spill files are empty after the drop.
fn refund_after_each_round(arm: &str, switch: bool) -> Rounds {
    let fixture = Fixture::new();
    let resident = fixture.run(false, 1 << 30, false);
    let quota = resident.peak * SPILL_QUOTA.0 / SPILL_QUOTA.1;
    let ctx = fixture.ctx(false, quota).with_tiforth_enabled(switch);
    let memory = ctx.statement_memory();
    let tidb_ast::Stmt::Query(query) = ctx.parse(SQL).unwrap() else {
        panic!("not a query: {SQL}")
    };
    let physical = crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx)
        .unwrap_or_else(|e| panic!("{SQL}: {e:?}"));
    let physical = prepared_below_apply(physical, &fixture.catalog, &ctx);
    let files = || fixture.dir.path().read_dir().unwrap().count();
    let expected = rows();
    let (rounds, events) = crate::host_parity::record_events(|| {
        let mut state = query_build_state();
        let mut executor = build_with_state(&physical, &fixture.catalog, &ctx, &mut state)
            .unwrap_or_else(|e| panic!("{SQL}: {e:?}"));
        let types: Vec<_> = executor.ret_field_types().to_vec();
        let mut rounds = Rounds {
            memory: vec![],
            disk: vec![],
            storage: vec![],
            files: vec![],
            after_drop: 0,
        };
        for (round, complete) in ROUNDS.into_iter().enumerate() {
            executor
                .open()
                .unwrap_or_else(|e| panic!("round {round}: {e:?}"));
            let mut rows = vec![];
            loop {
                let mut chunk = executor.new_chunk();
                executor
                    .next(&mut chunk)
                    .unwrap_or_else(|e| panic!("round {round}: {e:?}"));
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
            rounds.memory.push(memory.stmt_tracker().bytes_consumed());
            rounds
                .disk
                .push(memory.stmt_disk_tracker().bytes_consumed());
            rounds
                .storage
                .push(fixture.storage.global_tracker().bytes_consumed());
            rounds.files.push(files());
        }
        drop(executor);
        assert_eq!(
            memory.stmt_disk_tracker().bytes_consumed(),
            0,
            "{arm} after drop: disk"
        );
        assert_eq!(
            fixture.storage.global_tracker().bytes_consumed(),
            0,
            "{arm} after drop: spill storage"
        );
        assert_eq!(files(), 0, "{arm} after drop: spill files");
        rounds.after_drop = memory.stmt_tracker().bytes_consumed();
        rounds
    });
    assert!(
        memory.stmt_disk_tracker().max_consumed() > 0,
        "{arm}: no spill at quota {quota}"
    );
    // Each HashAgg opens in TiForth in every round.
    let aggs = join_child_aggs(&physical);
    assert_eq!(aggs.len(), 2, "{}", physical_text(&physical, 0));
    for (id, _) in aggs {
        assert_eq!(
            route_opens(&events, id),
            if switch { ROUNDS.len() } else { 0 },
            "{arm} HashAgg_{id}: {events:#?}"
        );
    }
    memory.finish_statement();
    rounds
}

/// The HashAgg route below the V2 join's probe, resident (no
/// spill action is registered). The probe fetcher waits for it from a
/// shared pool thread, so its native reads now go to the run's I/O lane
/// instead of running inline there (#tiforth-general:#34 item 3, PR 1).
/// That must not change what the statement is charged or what EXPLAIN
/// ANALYZE reports: RU, the coprocessor counters, and every plan node's
/// rows and coprocessor tasks are the same with the routes off and on.
#[test]
fn v2_probe_count_route_keeps_ru_and_cop_stats() {
    use tidb_execdetails::runtime_stats::RuntimeStatsColl;
    use tidb_execdetails::ruv2_metrics::{total_ru, RUV2Metrics};
    let fixture = Fixture::new();
    let expected = rows();
    let measure = |switch: bool| {
        let metrics = Arc::new(RUV2Metrics::new());
        let coll = Arc::new(RuntimeStatsColl::new(None));
        let ctx = fixture
            .ctx(true, 1 << 30)
            .with_tmp_storage_on_oom(false)
            .with_ruv2_metrics(Some(metrics.clone()))
            .with_executor_runtime_stats_source(Some(coll.clone()));
        let run = fixture.run_with(SQL, &ctx, switch);
        let nodes: Vec<_> = (0..512_i64)
            .map(|id| {
                (
                    id,
                    coll.get_plan_act_rows(id),
                    coll.get_cop_count_and_rows(id),
                )
            })
            .filter(|(_, rows, (tasks, cop_rows))| *rows != 0 || *tasks != 0 || *cop_rows != 0)
            .collect();
        let ru = (
            total_ru(
                Some(&metrics),
                tidb_variable::slow_log::ruv2_weights(),
                0.0,
                0.0,
            ),
            metrics.resource_manager_read_cnt(),
            metrics.tikv_coprocessor_response_bytes(),
            metrics.result_chunk_cells(),
        );
        (run, nodes, ru)
    };
    let (off, off_nodes, off_ru) = measure(false);
    let (on, on_nodes, on_ru) = measure(true);
    assert_eq!(off.rows, expected);
    assert_eq!(on.rows, expected);
    let probe = probe_agg(&off);
    assert_eq!(off.route_opens(probe), 0);
    assert_eq!(
        on.route_opens(probe),
        1,
        "the probe-side HashAgg route: {:#?}",
        on.events
    );
    assert!(!off_nodes.is_empty());
    assert_eq!(on_nodes, off_nodes, "plan rows and coprocessor tasks");
    assert_eq!(
        on_ru, off_ru,
        "RU, read count, cop response bytes, result cells"
    );
    assert_eq!(on.after_close, (0, 0));
}

const COUNT_SIDE: &str = "SELECT /*+ HASH_AGG() */ a, COUNT(w) AS c FROM u GROUP BY a";

fn nested_build_lane_cases() -> [(&'static str, String); 4] {
    [
        (
            "Sort",
            format!("SELECT a, c, ROW_NUMBER() OVER (ORDER BY c, a) AS n FROM ({COUNT_SIDE}) g"),
        ),
        (
            "TopN",
            format!("{COUNT_SIDE} ORDER BY c DESC, a LIMIT 1000"),
        ),
        ("Limit", format!("{COUNT_SIDE} LIMIT 4000")),
        (
            "StreamAgg",
            format!("SELECT /*+ STREAM_AGG() */ MIN(a) AS a, MAX(c) AS c FROM ({COUNT_SIDE}) g"),
        ),
    ]
}

fn nested_build_lane_sql(parent: &str, build: &str) -> String {
    let columns = if parent == "Sort" {
        "r.a, r.c, r.n"
    } else {
        "r.a, r.c"
    };
    format!("SELECT /*+ HASH_JOIN_BUILD(r) */ {columns} FROM t JOIN ({build}) r ON t.a = r.a")
}

/// The HashAgg that a `parent` node reads on a V2 HashJoin's build side in
/// `plan`.
fn build_lane_hashagg(plan: &PhysicalPlan, parent: &str) -> Option<i32> {
    fn below(plan: &PhysicalPlan, parent: &str) -> Option<i32> {
        match plan.children() {
            [agg @ PhysicalPlan::HashAgg(_)] if plan.base().base.tp() == parent => Some(agg.id()),
            children => children.iter().find_map(|child| below(child, parent)),
        }
    }
    join_sides(plan)
        .and_then(|[(build, _), _]| below(build, parent))
        .or_else(|| (plan.children().iter()).find_map(|child| build_lane_hashagg(child, parent)))
}

fn assert_clean(fixture: &Fixture, run: &Run, label: &str) {
    assert_eq!(
        run.after_close,
        (0, 0),
        "{label}: statement memory and disk"
    );
    assert_eq!(
        fixture.storage.global_tracker().bytes_consumed(),
        0,
        "{label}: storage"
    );
    assert_eq!(
        fixture.dir.path().read_dir().unwrap().count(),
        0,
        "{label}: spill files"
    );
}

#[test]
fn nested_v2_build_lane_hashaggs_spill_under_both_oom_actions() {
    let fixture = Fixture::serial_hashagg();
    for (parent, build) in nested_build_lane_cases() {
        let sql = nested_build_lane_sql(parent, &build);
        let resident = fixture.run_sql(&sql, true, 1 << 30, false, false);
        let id = build_lane_hashagg(&resident.physical, parent).unwrap_or_else(|| {
            panic!(
                "{parent}: no direct HashAgg child on the build lane:\n{}",
                resident.plan
            )
        });
        assert!(!resident.rows.is_empty(), "{parent}: empty control");
        for (action, quota) in [
            (OomAction::Log, resident.peak / 4),
            (OomAction::Cancel, resident.peak * 7 / 8),
        ] {
            let ctx = fixture.apply_ctx(true, quota, false, action);
            let run = fixture.run_in_context(&sql, &ctx, true, Fetch::All);
            let label = format!("{parent} {action:?} {quota}");
            assert_eq!(run.error, None, "{label}: {:#?}", run.events);
            assert_eq!(run.rows, resident.rows, "{label}");
            assert_eq!(run.route_opens(id), 1, "{label}: {:#?}", run.events);
            let writes = spill_writes(&run.events, id);
            assert!(
                writes.is_some_and(|count| count > 0),
                "{label}: {:#?}",
                run.events
            );
            assert_clean(&fixture, &run, &label);
        }
    }
}

#[test]
fn nested_v2_build_lane_hashagg_refunds_before_eof_and_after_kill() {
    let fixture = Fixture::serial_hashagg();
    let sql = nested_build_lane_sql("Limit", &format!("{COUNT_SIDE} LIMIT 4000"));
    let resident = fixture.run_sql(&sql, true, 1 << 30, false, false);
    let id = build_lane_hashagg(&resident.physical, "Limit")
        .unwrap_or_else(|| panic!("no Limit → HashAgg on the build lane:\n{}", resident.plan));
    let quota = resident.peak / 4;

    let ctx = fixture.apply_ctx(true, quota, false, OomAction::Log);
    let early = fixture.run_in_context(&sql, &ctx, true, Fetch::FirstChunk);
    assert_eq!(early.error, None);
    assert!(!early.rows.is_empty() && early.rows.len() < resident.rows.len());
    assert!(spill_writes(&early.events, id).is_some_and(|writes| writes > 0));
    assert_clean(&fixture, &early, "early close");

    let ctx = fixture.apply_ctx(true, quota, false, OomAction::Log);
    let killed = fixture.run_in_context(&sql, &ctx, true, Fetch::KillAtSpillSeal);
    let (code, state, message) = killed.error.as_ref().expect("the KILL ends the statement");
    assert_eq!((*code, *state), (1317, *b"70100"), "{message}");
    assert!(killed.rows.is_empty());
    assert!(killed.disk_peak > 0);
    assert_clean(&fixture, &killed, "kill during spill seal");
}

/// The `writes` of the one spilling aggregate of `run`, if it has one.
fn aggregate_writes(run: &Run) -> Option<u64> {
    let line = run
        .events
        .iter()
        .find(|event| event.starts_with("TiForth BP native spill aggregate="))?;
    line.split(' ')
        .find_map(|field| field.strip_prefix("writes="))
        .map(|writes| writes.parse().unwrap())
}

/// The merge tasks of the one TiForth aggregate of `run`.
fn merge_tasks(run: &Run) -> usize {
    run.events
        .iter()
        .find_map(|event| event.split_once(" merge_tasks="))
        .map_or(1, |(_, tasks)| tasks.parse().unwrap())
}

/// The HashAgg merges on the native final workers' tasks, which also run
/// the members above it: the native rows in memory and spilled, whatever
/// the two concurrencies.
#[test]
fn a_hash_agg_merges_on_the_native_final_workers() {
    let mut fixture = Fixture::new();
    for (sql, distinct) in [
        ("SELECT /*+ HASH_AGG() */ a, COUNT(v), SUM(w), MAX(v) FROM t GROUP BY a", false),
        // Members above it.
        (
            "SELECT /*+ HASH_AGG() */ a + 1, COUNT(v) * 2, MAX(v) / 0 FROM t GROUP BY a HAVING MIN(v) > 9",
            false,
        ),
        ("SELECT /*+ HASH_AGG() */ a, COUNT(DISTINCT v), COUNT(w) FROM t GROUP BY a", true),
    ] {
        for partial in [1, 4, 5] {
            for final_ in [1, 4, 5] {
                fixture.hashagg = Some((partial, final_));
                let at = format!("({partial}, {final_}) {sql}");
                let run = |quota, switch| {
                    let ctx = fixture.ctx(false, quota);
                    let run = fixture.run_with(sql, &ctx, switch);
                    (run, ctx.take_warnings().len())
                };
                let (native, warnings) = run(1 << 30, false);
                assert!(native.rows.len() > 1900, "{at}");
                let (resident, on_warnings) = run(1 << 30, true);
                assert_eq!(resident.rows, native.rows, "{at}");
                assert_eq!(on_warnings, warnings, "{at}");
                assert_eq!(merge_tasks(&resident), final_, "{at}: {:#?}", resident.events);
                assert_eq!(aggregate_writes(&resident).unwrap_or(0), 0, "{at}");
                assert_clean(&fixture, &resident, &at);
                let (spilled, on_warnings) = run(resident.peak / 4, true);
                assert_eq!(spilled.rows, native.rows, "{at}: over the quota");
                assert_eq!(on_warnings, warnings, "{at}: over the quota");
                assert_eq!(merge_tasks(&spilled), final_, "{at}");
                // A parallel native DISTINCT registers no spill action.
                if distinct && (partial, final_) != (1, 1) {
                    assert_eq!(aggregate_writes(&spilled), None, "{at}");
                } else {
                    assert!(aggregate_writes(&spilled) > Some(0), "{at}: {:#?}", spilled.events);
                }
                assert_clean(&fixture, &spilled, &at);
            }
        }
    }
}

/// An input of one page runs a parallel HashAgg, and the members above it, on
/// one task, and spills over the quota as on several. It hands up every group:
/// one made for several tasks would hand up this task's part of them, once it
/// has spilled or has over 256 groups of two keys.
#[test]
fn a_hash_agg_of_one_input_page_spills_on_one_task() {
    let mut fixture = Fixture::new();
    fixture.hashagg = Some((4, 5));
    for sql in [
        "SELECT /*+ HASH_AGG() */ a, COUNT(v), SUM(w), MAX(v) FROM t WHERE a <= 500 GROUP BY a",
        "SELECT /*+ HASH_AGG() */ a + 1, COUNT(v) * 2 FROM t WHERE a <= 500 GROUP BY a HAVING MIN(v) > 9",
        "SELECT /*+ HASH_AGG() */ a, COUNT(v) AS c FROM t WHERE a <= 500 GROUP BY a ORDER BY c, a DESC",
        "SELECT /*+ HASH_AGG() */ a, v, SUM(w) FROM t WHERE a <= 500 GROUP BY a, v",
    ] {
        // The 1,000 rows are a page of fewer than are asked for.
        let run = |quota, switch| {
            let ctx = fixture.ctx(false, quota).with_executor_chunk_sizes(1024, 1024);
            fixture.run_with(sql, &ctx, switch)
        };
        let native = run(1 << 30, false);
        assert!(native.rows.len() > 480, "{sql}");
        let resident = run(1 << 30, true);
        assert_eq!(resident.rows, native.rows, "{sql}");
        assert_eq!(merge_tasks(&resident), 1, "{sql}: {:#?}", resident.events);
        assert_eq!(aggregate_writes(&resident).unwrap_or(0), 0, "{sql}");
        assert_clean(&fixture, &resident, sql);
        let spilled = run(resident.peak / 4, true);
        assert_eq!(spilled.rows, native.rows, "{sql}: over the quota");
        assert_eq!(merge_tasks(&spilled), 1, "{sql}: {:#?}", spilled.events);
        assert!(aggregate_writes(&spilled) > Some(0), "{sql}: {:#?}", spilled.events);
        assert_clean(&fixture, &spilled, sql);
    }
}

/// A LIMIT with its rows, an early close, a KILL and the quota end the
/// aggregate's merge tasks, in memory and while they restore.
#[test]
fn a_hash_agg_of_several_merge_tasks_stops_early() {
    let mut fixture = Fixture::new();
    fixture.hashagg = Some((4, 5));
    let sql = "SELECT /*+ HASH_AGG() */ a, COUNT(v) FROM t GROUP BY a";
    let native = fixture.run_with(sql, &fixture.ctx(false, 1 << 30), false);
    let peak = fixture
        .run_with(sql, &fixture.ctx(false, 1 << 30), true)
        .peak;
    for quota in [1 << 30, peak / 4] {
        for limit in [1, 7, 1999, 3000] {
            let limited = format!("{sql} LIMIT {limit}");
            let run = fixture.run_with(&limited, &fixture.ctx(false, quota), true);
            assert_eq!(run.rows.len(), limit.min(native.rows.len()), "{limited}");
            assert!(
                run.rows
                    .iter()
                    .all(|row| native.rows.binary_search(row).is_ok()),
                "{limited}: {:?}",
                run.rows
            );
            assert_eq!(merge_tasks(&run), 5, "{limited}");
            assert_clean(&fixture, &run, &limited);
        }
        let ctx = fixture.ctx(false, quota);
        let early = fixture.run_in_context(sql, &ctx, true, Fetch::FirstChunk);
        assert_eq!((early.rows.len(), early.error.as_ref()), (32, None));
        assert_clean(&fixture, &early, "early close");
    }
    let ctx = fixture.ctx(false, peak / 4);
    let killed = fixture.run_in_context(sql, &ctx, true, Fetch::KillAtSpillSeal);
    let error = killed
        .error
        .as_ref()
        .map(|(code, state, _)| (*code, *state));
    assert_eq!(error, Some((1317, *b"70100")));
    assert_clean(&fixture, &killed, "kill");
    let sql = "SELECT /*+ HASH_AGG() */ a, COUNT(DISTINCT v) FROM t GROUP BY a";
    let peak = fixture
        .run_with(sql, &fixture.ctx(false, 1 << 30), true)
        .peak;
    let ctx = fixture.apply_ctx(false, peak / 2, false, OomAction::Cancel);
    let over = fixture.run_in_context(sql, &ctx, true, Fetch::All);
    // The first pages fit: the aggregate had started its tasks.
    assert_eq!(merge_tasks(&over), 5, "over the quota");
    assert_eq!(over.error.as_ref().map(|error| error.0), Some(8175));
    assert_clean(&fixture, &over, "over the quota");
}

/// A StreamAgg hands up the groups before a failing one, and a LIMIT they
/// satisfy never sees its error, whether the aggregate fails (its member name
/// is NULL) or its argument does.
#[test]
fn a_stream_agg_hands_up_the_groups_before_a_failing_one() {
    let fixture = Fixture::new();
    let member = "JSON_OBJECTAGG(IF(a = 40, NULL, v), w)";
    let argument = "SUM(v * IF(a = 40, 9223372036854775807, 1))";
    // Where an argument fails, the last group before it is still open.
    for (call, code, limit, rows, failed) in [
        (member, 3158, "", 39, true),
        (member, 3158, " LIMIT 40", 39, true),
        (member, 3158, " LIMIT 39", 39, false),
        (member, 3158, " LIMIT 1", 1, false),
        (argument, 1690, "", 38, true),
        (argument, 1690, " LIMIT 39", 38, true),
        (argument, 1690, " LIMIT 38", 38, false),
        (argument, 1690, " LIMIT 1", 1, false),
    ] {
        let sql = format!("SELECT /*+ STREAM_AGG() */ a, {call} FROM t GROUP BY a{limit}");
        let ctx = fixture.ctx(false, 1 << 30);
        let run = fixture.run_in_context(&sql, &ctx, true, Fetch::All);
        let error = run.error.as_ref().map(|(code, ..)| *code);
        assert_eq!(error, failed.then_some(code), "{sql}");
        let mut keys: Vec<i64> = run
            .rows
            .iter()
            .map(|row| row.split(' ').next().unwrap().parse().unwrap())
            .collect();
        keys.sort();
        assert!(keys.iter().copied().eq(1..=rows), "{sql}: {keys:?}");
        assert!(
            run.events
                .iter()
                .any(|event| event.contains("physical=StreamAgg")),
            "{sql}: {:#?}",
            run.events
        );
        assert_clean(&fixture, &run, &sql);
    }
}

#[test]
fn reopened_v2_hashjoin_build_spill_matches_native() {
    let sql = nested_build_lane_sql("direct", COUNT_SIDE);
    check_reopened_v2_hashjoin_build_spill(&sql, None);
}

#[test]
fn reopened_v2_hashjoin_build_spill_with_serial_probe_after_early_close() {
    check_reopened_v2_hashjoin_build_spill(SQL, Some(rows()));
}

fn check_reopened_v2_hashjoin_build_spill(
    sql: &str,
    expected_after_early_close: Option<Vec<String>>,
) {
    let fixture = Fixture::serial_hashagg();
    let resident = fixture.run_sql(sql, true, 1 << 30, false, false);
    let children = &resident.join_child_aggs;
    let (id, _) = *children
        .iter()
        .find(|(_, side)| *side == Side::Build)
        .unwrap_or_else(|| panic!("no V2 build aggregate:\n{}", resident.plan));
    let quota = resident.peak / 4;
    let close_early = expected_after_early_close.is_some();
    let expected = expected_after_early_close
        .as_ref()
        .unwrap_or(&resident.rows);
    assert_eq!(&resident.rows, expected, "fully drained resident result");
    for (arm, switch) in [("off", false), ("on", true)] {
        let ctx = crate::explain::explain_analyze_context(&fixture.ctx(true, quota))
            .with_tiforth_enabled(switch);
        let memory = ctx.statement_memory();
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("expected SELECT");
        };
        let plan =
            crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx).unwrap();
        let plan = prepared_below_apply(plan, &fixture.catalog, &ctx);
        let mut state = query_build_state();
        // Built while events are recorded, so each round's open reports its
        // nodes.
        let (built, _) = crate::host_parity::record_events(|| {
            build_with_state(&plan, &fixture.catalog, &ctx, &mut state)
        });
        let mut executor = built.unwrap();
        let types = executor.ret_field_types().to_vec();
        let mut previous_disk_peak = 0;
        let mut previous_tracker = None;
        for (round, complete) in [true, !close_early, true].into_iter().enumerate() {
            let (mut result, events) = crate::host_parity::record_events(|| {
                executor.open().unwrap();
                let mut rows = Vec::new();
                loop {
                    let mut chunk = executor.new_chunk();
                    executor.next(&mut chunk).unwrap();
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
                executor.close().unwrap();
                rows
            });
            result.sort();
            let writes = spill_writes(&events, id);
            if complete {
                assert_eq!(&result, expected, "{arm} round {round}");
            } else {
                assert!(!result.is_empty() && result.len() < expected.len());
                assert!(result.iter().all(|row| expected.binary_search(row).is_ok()));
            }
            // The probe side's aggregate too, on the shared pool.
            for (child, side) in children {
                assert_eq!(
                    route_opens(&events, *child),
                    usize::from(switch),
                    "{arm} round {round}: {side:?} HashAgg_{child}"
                );
            }
            if switch {
                assert!(
                    writes.is_some_and(|count| count > 0),
                    "routed round {round}: {events:#?}"
                );
            }
            let trackers: Vec<_> = memory
                .stmt_disk_tracker()
                .get_children_for_test()
                .into_iter()
                .filter(|tracker| tracker.label() == i64::from(id))
                .collect();
            let [tracker] = trackers.as_slice() else {
                panic!("{arm} round {round}: expected one HashAgg_{id} tracker, got {trackers:?}");
            };
            if let Some(previous) = previous_tracker.replace(tracker.clone()) {
                assert!(Arc::ptr_eq(&previous, tracker), "{arm} round {round}");
            }
            assert_eq!(tracker.bytes_consumed(), 0, "{arm} round {round}");
            let peak = tracker.max_consumed();
            assert!(
                peak > 0 && peak >= previous_disk_peak,
                "{arm} round {round}"
            );
            previous_disk_peak = peak;
            let rendered = explain_hashagg_disk(&plan, &fixture.catalog, &ctx);
            assert_eq!(
                rendered.iter().find(|(node, _)| *node == id).unwrap().1,
                tidb_memory::format_bytes(peak),
                "{arm} round {round}"
            );
            assert_eq!(
                memory.stmt_tracker().bytes_consumed(),
                0,
                "{arm} round {round}"
            );
            assert_eq!(
                memory.stmt_disk_tracker().bytes_consumed(),
                0,
                "{arm} round {round}"
            );
            assert_eq!(
                fixture.storage.global_tracker().bytes_consumed(),
                0,
                "{arm} round {round}"
            );
            assert_eq!(
                fixture.dir.path().read_dir().unwrap().count(),
                0,
                "{arm} round {round}"
            );
        }
        drop(executor);
        memory.finish_statement();
    }
}

/// Segments below the V2 HashJoin's probe (#34 item 3, PR 2): they run on
/// the shared pool's only worker, in a child process whose pool has one.
/// The rows match those with the routes off, or the expected ones, the
/// segment opens at the probe child with the routes on only, and the
/// statement's memory and disk return to 0 after close. `count`, `gt` and
/// `lt` stay off the coprocessor, so each side aggregates and filters at the
/// root.
mod probe_pool_routes {
    use super::super::tiforth_sql_projection::tiforth_sql_push::tests::executor_thread_rules::with_public_workers;
    use super::*;

    /// Both sides filter at the root; whichever the join probes takes the
    /// route on the pool.
    const SELECTION: &str = "SELECT /*+ HASH_JOIN(l, r) */ l.a, l.w, r.b FROM (SELECT a, w FROM t WHERE v > 1000) l JOIN (SELECT a, b FROM u WHERE b < 2) r ON l.a = r.a";
    const PROJECTION: &str = "SELECT /*+ HASH_JOIN(l, r) */ l.a, l.s, r.c FROM (SELECT a, v + w AS s FROM t WHERE v > 1000) l JOIN (SELECT a, b + 1 AS c FROM u WHERE b < 2) r ON l.a = r.a";
    /// [`PROJECTION`] with the projections above the join, for the native
    /// arm: a native Projection below the probe runs its workers on the
    /// shared pool and, with one pool worker, waits forever for the worker
    /// the probe fetcher holds. That is a native issue, recorded as
    /// #tiforth-general:#55; the native arm reads the same rows with the
    /// Projection on the caller.
    const PROJECTION_ABOVE: &str = "SELECT /*+ HASH_JOIN(l, r) */ l.a, l.v + l.w, r.b + 1 FROM (SELECT a, v, w FROM t WHERE v > 1000) l JOIN (SELECT a, b FROM u WHERE b < 2) r ON l.a = r.a";

    fn run(fixture: &Fixture, sql: &str, switch: bool) -> Run {
        let blacklist: HashMap<String, u32> = [
            ("count".to_owned(), 1),
            ("gt".to_owned(), 1),
            ("lt".to_owned(), 1),
        ]
        .into();
        let ctx = fixture
            .ctx(true, 1 << 30)
            .with_tmp_storage_on_oom(false)
            .with_pushdown_blacklists((blacklist.into(), Default::default()));
        fixture.run_with(sql, &ctx, switch)
    }

    /// The probe child of the one HashJoin in `plan`.
    fn probe_child(plan: &PhysicalPlan) -> Option<&PhysicalPlan> {
        match join_sides(plan) {
            Some([_, (probe, _)]) => Some(probe),
            None => plan.children().iter().find_map(probe_child),
        }
    }

    /// `sql` with the routes on, against `native_sql` with the routes off.
    fn check(sql: &str, native_sql: &str, kind: &str) {
        let fixture = Fixture::new();
        let off = run(&fixture, native_sql, false);
        let on = run(&fixture, sql, true);
        assert!(!off.rows.is_empty(), "{sql}");
        assert_eq!(on.rows, off.rows, "{sql}");
        let probe = probe_child(&on.physical).expect("a HashJoin");
        assert_eq!(probe.base().base.tp(), kind, "{}", on.plan);
        let native = probe_child(&off.physical).expect("a HashJoin");
        assert_eq!(route_opens(&off.events, native.id()), 0, "{sql}");
        assert_eq!(
            route_opens(&on.events, probe.id()),
            1,
            "the route below the probe: {:#?}",
            on.events
        );
        assert_eq!(on.after_close, (0, 0), "{sql}");
    }

    #[test]
    fn selection_route_below_the_probe_on_one_pool_worker() {
        with_public_workers(
            module_path!(),
            "selection_route_below_the_probe_on_one_pool_worker",
            1,
            || {
                check(SELECTION, SELECTION, "Selection");
            },
        );
    }

    #[test]
    fn projection_route_below_the_probe_on_one_pool_worker() {
        with_public_workers(
            module_path!(),
            "projection_route_below_the_probe_on_one_pool_worker",
            1,
            || {
                check(PROJECTION, PROJECTION_ABOVE, "Projection");
            },
        );
    }

    /// The ids of the `kind` nodes of `run`'s plan.
    fn nodes(run: &Run, kind: &str) -> Vec<i32> {
        run.plan
            .lines()
            .filter_map(|line| line.trim().strip_prefix(kind)?.strip_prefix('_'))
            .map(|id| id.parse().unwrap())
            .collect()
    }

    /// A HashAgg over a Projection below the probe: one segment, whose steps
    /// the pool's only worker runs while it waits for its reads. A native
    /// Projection there waits for that worker forever
    /// (#tiforth-general:#55), so the expected rows are computed.
    #[test]
    fn aggregate_over_projection_below_the_probe_on_one_pool_worker() {
        with_public_workers(
            module_path!(),
            "aggregate_over_projection_below_the_probe_on_one_pool_worker",
            1,
            || {
                let sql = "SELECT /*+ HASH_JOIN_BUILD(l) */ l.a, l.w, r.c FROM t l JOIN \
                           (SELECT /*+ HASH_AGG() */ a, COUNT(b + w) AS c FROM u GROUP BY a) r \
                           ON l.a = r.a";
                let mut expected: Vec<_> = (1..=GROUPS)
                    .flat_map(|a| [1, 2].map(|w| format!("{a} {w} {}", 1 + a % 3)))
                    .collect();
                expected.sort();
                let fixture = Fixture::new();
                let on = run(&fixture, sql, true);
                assert_eq!(on.rows, expected);
                let aggs = nodes(&on, "HashAgg");
                let probe = probe_child(&on.physical).expect("a HashJoin");
                assert_eq!(aggs, [probe.id()], "{}", on.plan);
                assert_eq!(on.route_opens(aggs[0]), 1, "{:#?}", on.events);
                let folded = nodes(&on, "Projection")
                    .into_iter()
                    .filter(|id| on.segment_roots.get(id) == Some(&aggs[0]))
                    .count();
                assert_eq!(folded, 1, "{}", on.plan);
                assert_eq!(on.after_close, (0, 0));
                // The quota's KILL while the worker runs or waits for the
                // segment.
                let mut killed = 0;
                for den in [2, 4, 8, 16] {
                    let quota = on.peak / den;
                    let label = format!("CANCEL at 1/{den} of {} = {quota}", on.peak);
                    let ctx = fixture.apply_ctx(true, quota, false, OomAction::Cancel);
                    let run = fixture.run_in_context(sql, &ctx, true, Fetch::All);
                    match run.error {
                        None => assert_eq!(run.rows, expected, "{label}"),
                        Some((code, _, ref message)) => {
                            assert_eq!(code, 8175, "{label}: {message}");
                            killed += 1;
                        }
                    }
                    assert_clean(&fixture, &run, &label);
                }
                assert!(killed > 0, "no quota reached the KILL");
            },
        );
    }

    /// Selections above and below a native Window and Sort: two segments,
    /// both pulled by the pool's only worker.
    #[test]
    fn segments_around_a_native_window_below_the_probe_on_one_pool_worker() {
        with_public_workers(
            module_path!(),
            "segments_around_a_native_window_below_the_probe_on_one_pool_worker",
            1,
            || {
                let sql = "SELECT /*+ HASH_JOIN_BUILD(l) */ l.a, l.w, r.n FROM t l JOIN \
                           (SELECT * FROM (SELECT a, ROW_NUMBER() OVER \
                           (PARTITION BY a ORDER BY b) AS n FROM u WHERE b < 2) x \
                           WHERE x.n > 1) r ON l.a = r.a";
                // The keys with two rows of `b` below 2.
                let mut expected: Vec<_> = (1..=GROUPS)
                    .filter(|a| a % 3 > 0)
                    .flat_map(|a| [1, 2].map(|w| format!("{a} {w} 2")))
                    .collect();
                expected.sort();
                let fixture = Fixture::new();
                let off = run(&fixture, sql, false);
                let on = run(&fixture, sql, true);
                assert_eq!(off.rows, expected);
                assert_eq!(on.rows, expected);
                let selections = nodes(&on, "Selection");
                assert_eq!(selections.len(), 2, "{}", on.plan);
                assert_eq!(nodes(&on, "Window").len(), 1, "{}", on.plan);
                for id in selections {
                    assert_eq!(off.route_opens(id), 0, "{}\n{:#?}", off.plan, off.events);
                    assert_eq!(on.route_opens(id), 1, "{}\n{:#?}", on.plan, on.events);
                }
                assert_eq!(on.after_close, (0, 0));
            },
        );
    }
}
