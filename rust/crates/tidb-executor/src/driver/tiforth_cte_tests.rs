//! Exercise the actual planner, retained delta reader and inner fragment.
//! A grant alone does not establish that an operator ever ran.
use super::*;
use tidb_execdetails::runtime_stats::RuntimeStatsColl;
use tiforth_sql_projection::inner::lifecycle_counts;

const P: &[(&str, &str)] = &[("TIFORTH_EXPERIMENT_SQL_PROJECTION", "on")];
const S: &[(&str, &str)] = &[("TIFORTH_EXPERIMENT_SQL_SELECTION", "on")];
const DELTA: &str =
    "WITH RECURSIVE r(n) AS (SELECT n FROM anchor WHERE id=1 UNION ALL SELECT n+1 FROM r WHERE n<5) SELECT n FROM r";

fn fixture() -> Fixture {
    let mut f = Fixture::new();
    crate::run_create_table_on(
        "CREATE TABLE anchor(id INT PRIMARY KEY, n BIGINT)",
        &mut f.catalog,
    )
    .unwrap();
    let ctx = f.ctx();
    crate::run_insert_on(
        "INSERT INTO anchor VALUES (1,1),(2,9223372036854775805)",
        &mut f.catalog,
        &ctx,
    )
    .unwrap();
    f
}

fn serial(f: &Fixture) -> crate::StmtContext {
    let ctx = f.ctx();
    let mut env = ctx.optimizer_cost_env().clone();
    env.session.use_hash_join_v2 = false;
    ctx.with_optimizer_cost_env(env)
        .with_hashagg_concurrency(1, 1)
        .with_apply_cache_capacity(0)
}

fn id(name: &str) -> i32 {
    name.rsplit_once('_').unwrap().1.parse().unwrap()
}

fn stats(coll: &RuntimeStatsColl, plan: i32) -> (u64, i64) {
    let plan = i64::from(plan);
    let info = coll.root_runtime_info(plan).unwrap_or_default();
    let loops = info
        .split(", ")
        .find_map(|part| part.strip_prefix("loops:"))
        .map_or(0, |count| count.parse().unwrap());
    (loops, coll.get_plan_act_rows(plan))
}

// The direct parent of the delta is normally the native Selection. The
// builder elides its entry during a composition attempt, so get the IDs
// from the original physical tree, independently of which path it takes.
fn recursive(plan: &PhysicalPlan) -> Option<&PhysicalPlan> {
    if let PhysicalPlan::CTE(cte) = plan {
        return cte.recur_plan.as_deref();
    }
    plan.children().iter().find_map(recursive)
}

#[test]
fn delta_opens_before_the_seed_but_reads_only_on_demand() {
    let f = fixture();
    let mut reference = None;
    let mut native_opens = None;
    for switches in [OFF, S, P, ALL_ON] {
        let coll = Arc::new(RuntimeStatsColl::new(None));
        let ctx = serial(&f).with_executor_runtime_stats_source(Some(coll.clone()));
        let tidb_ast::Stmt::Query(query) = ctx.parse(DELTA).unwrap() else {
            unreachable!()
        };
        let mut plan =
            crate::driver::optimize_query_stmt(&query, &f.catalog, "test", &ctx).unwrap();
        prepare_execution_plan(&mut plan, &f.catalog, &ctx).unwrap();
        let projection = recursive(&plan).unwrap();
        let filter = only_child(projection).unwrap();
        let delta = only_child(filter).unwrap();
        assert!(matches!(delta, PhysicalPlan::CTETable(_)));
        let switch = |key: &str| {
            switches
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| (*v).to_owned())
        };
        let enabled = switch(P[0].0).is_some();
        let (c, r, i) = lifecycle_counts();
        let (rows, trace) = crate::host_parity::record_events(|| {
            let state = query_build_state_with(&query, &ctx, &switch);
            let mut root = build_root(&plan, &f.catalog, &ctx, state).unwrap();
            root.open().unwrap();
            assert_eq!(
                stats(&coll, delta.id()).0,
                0,
                "read the empty delta on Open"
            );
            let mut rows = Vec::new();
            loop {
                let mut req = root.new_chunk();
                root.next(&mut req).unwrap();
                if req.num_rows() == 0 {
                    break;
                }
                for j in 0..req.num_rows() {
                    rows.push(text(
                        &req.get_row(j).get_datum_row(root.ret_field_types())[0],
                    ));
                }
            }
            root.close().unwrap();
            rows
        });
        assert_eq!(rows, ["1", "2", "3", "4", "5"]);
        let prefix = format!("open_plan {} ", projection.id());
        let total = trace.iter().filter(|s| s.starts_with(&prefix)).count();
        let rounds = *native_opens.get_or_insert(total);
        assert_eq!(rounds, 5);
        assert_eq!(total, rounds);
        let opens = if enabled { rounds } else { 0 };
        assert_eq!(route_opens(&trace, projection.id()), opens);
        // Addition can throw, so even with both switches the original
        // Selection must complete a native Next below each Projection.
        let prefix = format!("open_plan {} ", filter.id());
        assert_eq!(
            trace.iter().filter(|s| s.starts_with(&prefix)).count(),
            rounds
        );
        assert_eq!(route_opens(&trace, filter.id()), 0);
        assert_eq!(
            lifecycle_counts(),
            (
                c + usize::from(enabled),
                r + usize::from(enabled),
                i + opens
            )
        );
        let observed = [projection, filter, delta].map(|p| (p.id(), stats(&coll, p.id())));
        assert_eq!(observed[0].1 .1, 4);
        assert_eq!(observed[2].1 .1, 5);
        assert_eq!(*reference.get_or_insert(observed), observed);
        ctx.statement_memory().finish_statement();
        assert_eq!(ctx.statement_memory().bytes_consumed(), 0);
    }
}

fn compare(f: &Fixture, sql: &str, expected: &[&str], routed: bool) -> Run {
    compare_cache(f, sql, expected, routed, 0)
}

fn compare_cache(f: &Fixture, sql: &str, expected: &[&str], routed: bool, capacity: i64) -> Run {
    let observe = |switches: &[(&str, &str)]| {
        let coll = Arc::new(RuntimeStatsColl::new(None));
        let ctx = serial(f)
            .with_apply_cache_capacity(capacity)
            .with_executor_runtime_stats_source(Some(coll.clone()));
        let memory = ctx.statement_memory();
        let run = f.run_in(sql, switches, ctx);
        assert_eq!(
            memory.bytes_consumed(),
            0,
            "statement quota after close: {sql}"
        );
        assert_eq!(run.rows, expected, "{sql}");
        let table = &run.table;
        let delta = table
            .iter()
            .position(|e| e.plan.starts_with("CTETable_"))
            .unwrap();
        let reader = table[..delta]
            .iter()
            .rposition(|e| e.plan.starts_with("CTEFullScan_"))
            .unwrap();
        let entry = table[reader + 1..delta]
            .iter()
            .rev()
            .find(|e| e.depth == table[reader].depth + 1)
            .unwrap();
        assert_eq!(entry.edge.open, Open::Reopened);
        let operator = id(&entry.plan);
        let calls = route_opens(&run.events, operator);
        let measured = [operator, id(&table[delta].plan)].map(|p| (p, stats(&coll, p)));
        assert!(measured[1].1 .0 > 0, "{sql}");
        let prefix = format!("open_plan {operator} ");
        let opens = run.events.iter().filter(|s| s.starts_with(&prefix)).count();
        (run, calls, measured, opens)
    };
    let (_, baseline_routes, baseline, native) = observe(OFF);
    let (enabled, actual, measured, opens) = observe(ALL_ON);
    assert_eq!(baseline_routes, 0);
    assert!(native > 0);
    assert_eq!(opens, native, "{sql}");
    assert_eq!(actual, if routed { native } else { 0 }, "{sql}");
    assert_eq!(measured, baseline, "{sql}");
    enabled
}

#[test]
fn one_threaded_reader_vetoes_the_shared_producer() {
    let f = fixture();
    for (rhs, threaded) in [
        ("r", false),
        ("(SELECT n FROM r UNION ALL SELECT 0 AS n)", true),
    ] {
        let sql = format!(
            "WITH RECURSIVE r(n) AS (SELECT n FROM anchor WHERE id=1 UNION ALL SELECT n+1 FROM r WHERE n<4)
            SELECT a.n,b.n FROM r a JOIN {rhs} b ON a.n+1=b.n ORDER BY a.n"
        );
        let run = compare(&f, &sql, &["1 2", "2 3", "3 4"], !threaded);
        assert_eq!(
            run.table
                .iter()
                .filter(|e| e.plan.starts_with("CTEFullScan_"))
                .count(),
            2
        );
        assert_eq!(
            run.table.iter().any(|e| e.edge.pull == Pull::Thread),
            threaded
        );
        assert_eq!(run.table.iter().any(|e| e.edge.reopen_cte), !threaded);
    }
}

#[test]
fn only_seed_correlation_may_restart_a_routed_producer() {
    let mut f = fixture();
    crate::run_create_table_on(
        "CREATE TABLE bounds(id INT PRIMARY KEY, k BIGINT)",
        &mut f.catalog,
    )
    .unwrap();
    let ctx = f.ctx();
    crate::run_insert_on(
        "INSERT INTO bounds VALUES (1,1),(2,4),(3,2),(4,4)",
        &mut f.catalog,
        &ctx,
    )
    .unwrap();
    let bound = compare(
        &f,
        "SELECT b.id,(WITH RECURSIVE r(n) AS (SELECT n FROM anchor WHERE id=1 UNION ALL SELECT n+1 FROM r WHERE n<b.k)
        SELECT MAX(n) FROM r) FROM bounds b ORDER BY b.id",
        &["1 1", "2 4", "3 2", "4 4"],
        false,
    );
    assert!(!bound.table.iter().any(|e| e.edge.reopen_cte));
    // The duplicate k=4 may reuse its whole result. Use native opens
    // with the same cache capacity as the reference in both cases.
    for capacity in [0, 1 << 30] {
        let seed = compare_cache(
            &f,
            "SELECT b.id,(WITH RECURSIVE r(n) AS (SELECT b.k UNION ALL SELECT n+1 FROM r WHERE n<5)
            SELECT COUNT(*) FROM r) FROM bounds b ORDER BY b.id",
            &["1 5", "2 2", "3 4", "4 2"],
            true,
            capacity,
        );
        assert!(seed.table.iter().any(|e| e.edge.reopen_cte));
    }
}

#[test]
fn distinct_and_limit_keep_their_host_iteration_boundaries() {
    let f = fixture();
    // The BIGINT column removes the UNION cast. MinusInt itself is
    // outside the catalog, so this cycle must still run natively.
    let cycle = compare(
        &f,
        "WITH RECURSIVE r(n) AS (SELECT n FROM anchor WHERE id=1 UNION SELECT 3-n FROM r)
        SELECT n FROM r ORDER BY n",
        &["1", "2"],
        false,
    );
    assert!(cycle
        .events
        .iter()
        .any(|e| e.contains("signature=minusint") && e.contains("CatalogRejected")));
    // The first round emits 2 and 3. Only 3 is new and may feed the
    // second round. The third round drains the final delta.
    let distinct = compare(
        &f,
        "WITH RECURSIVE r(n) AS (SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 2) s
        UNION SELECT n+1 FROM r WHERE n<4) SELECT n FROM r ORDER BY n",
        &["1", "2", "3", "4"],
        true,
    );
    let projection = distinct
        .table
        .iter()
        .find(|e| e.edge.reopen_cte && e.plan.starts_with("Projection_"))
        .unwrap();
    assert_eq!(route_opens(&distinct.events, id(&projection.plan)), 3);
    compare(
        &f,
        "WITH RECURSIVE r(n) AS (SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 2) s UNION ALL
        SELECT n+10 FROM r WHERE n<100 LIMIT 3) SELECT n FROM r ORDER BY n",
        &["1", "2", "11"],
        true,
    );
}

#[test]
fn column_swap_fuses_without_a_reporting_boundary() {
    let f = fixture();
    let run = compare(
        &f,
        "WITH RECURSIVE r(a,b) AS (SELECT 1,2 UNION DISTINCT SELECT b,a FROM r WHERE a<3)
        SELECT a,b FROM r ORDER BY a",
        &["1 2", "2 1"],
        true,
    );
    assert!(
        run.events
            .iter()
            .any(|e| e.contains("FilterProjection opened ")),
        "{:?}",
        run.events
    );
}

#[test]
fn last_delta_must_be_filtered_before_the_addition() {
    let f = fixture();
    for (predicate, depth, code) in [("<", 3, 0), ("<=", 2, 3636), ("<=", 3, 1690)] {
        let mut reference = None;
        for switches in [OFF, P, ALL_ON] {
            let sql = format!(
                "WITH RECURSIVE r(n) AS (SELECT n FROM anchor WHERE id=2 UNION ALL
                SELECT n+1 FROM r WHERE n{predicate}9223372036854775807) SELECT n FROM r"
            );
            let ctx = serial(&f).with_cte_max_recursion_depth(depth);
            let tidb_ast::Stmt::Query(query) = ctx.parse(&sql).unwrap() else {
                unreachable!()
            };
            let mut plan =
                crate::driver::optimize_query_stmt(&query, &f.catalog, "test", &ctx).unwrap();
            prepare_execution_plan(&mut plan, &f.catalog, &ctx).unwrap();
            let operator = recursive(&plan).unwrap().id();
            let state = query_build_state_with(&query, &ctx, &|key| {
                switches
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| (*v).to_owned())
            });
            let ((rows, error), trace) = crate::host_parity::record_events(|| {
                let mut root = build_root(&plan, &f.catalog, &ctx, state).unwrap();
                root.open().unwrap();
                let mut rows = Vec::new();
                let failure = loop {
                    let mut req = root.new_chunk();
                    match root.next(&mut req) {
                        Ok(()) if req.num_rows() == 0 => break 0,
                        Ok(()) => {
                            for i in 0..req.num_rows() {
                                rows.push(text(
                                    &req.get_row(i).get_datum_row(root.ret_field_types())[0],
                                ));
                            }
                        }
                        Err(e) => break DriverError::from(e).to_mysql_error().code,
                    }
                };
                root.close().unwrap();
                (rows, failure)
            });
            assert_eq!(error, code, "{sql}");
            if code == 0 {
                assert_eq!(
                    rows,
                    [
                        "9223372036854775805",
                        "9223372036854775806",
                        "9223372036854775807"
                    ]
                );
            } else {
                assert!(rows.is_empty());
            }
            let prefix = format!("open_plan {operator} ");
            let rounds = trace.iter().filter(|s| s.starts_with(&prefix)).count();
            assert_eq!(*reference.get_or_insert(rounds), rounds);
            assert_eq!(rounds, depth as usize);
            assert_eq!(
                route_opens(&trace, operator),
                if switches.is_empty() { 0 } else { rounds }
            );
            ctx.statement_memory().finish_statement();
            assert_eq!(ctx.statement_memory().bytes_consumed(), 0);
        }
    }
}

#[test]
fn literal_seed_keeps_the_union_cast_native() {
    let f = fixture();
    let sql =
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r WHERE n<5) SELECT n FROM r";
    let ctx = serial(&f);
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        unreachable!()
    };
    let mut plan = crate::driver::optimize_query_stmt(&query, &f.catalog, "test", &ctx).unwrap();
    prepare_execution_plan(&mut plan, &f.catalog, &ctx).unwrap();
    let PhysicalPlan::Projection(p) = recursive(&plan).unwrap() else {
        unreachable!()
    };
    let Expression::ScalarFunction(cast) = &p.exprs[0] else {
        unreachable!()
    };
    let from = cast.args[0].static_type().unwrap();
    let to = cast.ret_type.as_ref().unwrap();
    assert!(cast.cast_in_union());
    assert_eq!((from.flen(), to.flen()), (20, 1));
    let run = compare(&f, sql, &["1", "2", "3", "4", "5"], false);
    assert!(run
        .events
        .iter()
        .any(|e| e.contains("signature=castintasint") && e.contains("CatalogRejected")));
}
