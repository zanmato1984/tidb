//! Exercise the actual planner, retained delta reader and inner fragment.
//! A decision alone does not establish that an operator ever ran.
use super::*;
use tidb_execdetails::runtime_stats::RuntimeStatsColl;
use tiforth_sql_projection::inner::lifecycle_counts;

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
    crate::tiforth_test_store::run_insert_on(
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
        .with_vars(|vars| vars.apply_cache_capacity = 0)
        .with_user_vars(&tidb_variable::user_vars::UserVars::new())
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

// A segment's members have no entry of their own, so get the IDs from the
// physical tree.
fn recursive(plan: &PhysicalPlan) -> Option<&PhysicalPlan> {
    if let PhysicalPlan::CTE(cte) = plan {
        return cte.recur_plan.as_ref();
    }
    plan.children().iter().find_map(recursive)
}

#[test]
fn delta_opens_before_the_seed_but_reads_only_on_demand() {
    let f = fixture();
    let mut reference = None;
    let mut native_opens = None;
    for enabled in [false, true] {
        let coll = Arc::new(RuntimeStatsColl::new(None));
        let ctx = serial(&f)
            .with_executor_runtime_stats_source(Some(coll.clone()))
            .with_tiforth_enabled(enabled);
        let tidb_ast::Stmt::Query(query) = ctx.parse(DELTA).unwrap() else {
            unreachable!()
        };
        let mut plan =
            crate::driver::optimize_query_stmt(&query, &f.catalog, "test", &ctx).unwrap();
        crate::mem_table_retrieval::prepare_execution_plan(&mut plan, &f.catalog, &ctx).unwrap();
        let projection = recursive(&plan).unwrap();
        let filter = only_child(projection).unwrap();
        let delta = only_child(filter).unwrap();
        assert!(matches!(delta, PhysicalPlan::CTETable(_)));
        let (c, r, i) = lifecycle_counts();
        let (rows, trace) = crate::host_parity::record_events(|| {
            let mut root = build_root(&plan, &f.catalog, &ctx).unwrap();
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
        // The Selection is a member of the Projection's segment.
        let filters: Vec<_> = trace
            .iter()
            .filter(|s| s.starts_with(&format!("open_plan {} ", filter.id())))
            .collect();
        assert_eq!(filters.len(), rounds, "{trace:#?}");
        let member = format!(" tiforth in={}", projection.id());
        let folded = filters.iter().filter(|s| s.contains(&member)).count();
        assert_eq!(folded, opens, "{trace:#?}");
        assert_eq!(lifecycle_counts(), (c + usize::from(enabled), r, i + opens));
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
    let observe = |switch: bool| {
        let coll = Arc::new(RuntimeStatsColl::new(None));
        let ctx = serial(f)
            .with_vars(|vars| vars.apply_cache_capacity = capacity)
            .with_executor_runtime_stats_source(Some(coll.clone()));
        let memory = ctx.statement_memory();
        let run = f.run_in(sql, switch, ctx);
        assert_eq!(
            memory.bytes_consumed(),
            0,
            "statement quota after close: {sql}"
        );
        assert_eq!(run.rows, expected, "{sql}");
        let table = &run.table;
        let (operator, delta) = recursive_entry(table);
        let calls = route_opens(&run.events, operator);
        let measured = [operator, id(&table[delta].plan)].map(|p| (p, stats(&coll, p)));
        assert!(measured[1].1 .0 > 0, "{sql}");
        let prefix = format!("open_plan {operator} ");
        let opens = run.events.iter().filter(|s| s.starts_with(&prefix)).count();
        (run, calls, measured, opens)
    };
    let (disabled, baseline_routes, baseline, native) = observe(false);
    let (enabled, actual, measured, opens) = observe(true);
    assert_eq!(baseline_routes, 0);
    // Only the opens on this thread are recorded. The sides of a HashJoin and
    // the branches of a UnionAll are read on threads of their own, which may
    // run some of the rounds. `measured` counts them all.
    if !reads_on_threads(&disabled) {
        assert!(native > 0, "{sql}");
        assert_eq!(opens, native, "{sql}");
    }
    assert_eq!(actual, if routed { opens } else { 0 }, "{sql}");
    assert_eq!(measured, baseline, "{sql}");
    enabled
}

/// Whether the plan of `run`, a run with the switch off, has an operator whose
/// inputs are read on threads of their own.
fn reads_on_threads(run: &Run) -> bool {
    let threaded = |plan: &str| plan.starts_with("Union_") || plan.starts_with("HashJoin_");
    run.table.iter().any(|entry| threaded(&entry.plan))
}

/// The recursive part's root in `table` and the read of the previous
/// iteration's rows below it: a plan id and a position.
fn recursive_entry(table: &[record::Entry]) -> (i32, usize) {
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
    (id(&entry.plan), delta)
}

#[test]
fn callers_and_threads_read_one_routed_producer() {
    let f = fixture();
    for rhs in ["r", "(SELECT n FROM r UNION ALL SELECT 0 AS n)"] {
        let sql = format!(
            "WITH RECURSIVE r(n) AS (SELECT n FROM anchor WHERE id=1 UNION ALL SELECT n+1 FROM r WHERE n<4)
            SELECT a.n,b.n FROM r a JOIN {rhs} b ON a.n+1=b.n ORDER BY a.n"
        );
        let run = compare(&f, &sql, &["1 2", "2 3", "3 4"], true);
        assert_eq!(
            run.table
                .iter()
                .filter(|e| e.plan.starts_with("CTEFullScan_"))
                .count(),
            2
        );
        // With TiForth on, the join is a member of a segment and has no entry.
        let stats = Arc::new(RuntimeStatsColl::new(None));
        let ctx = serial(&f).with_executor_runtime_stats_source(Some(stats));
        assert!(reads_on_threads(&f.run_in(&sql, false, ctx)), "{sql}");
    }
}

#[test]
fn an_outer_row_restarts_a_routed_producer() {
    let mut f = fixture();
    crate::run_create_table_on(
        "CREATE TABLE bounds(id INT PRIMARY KEY, k BIGINT)",
        &mut f.catalog,
    )
    .unwrap();
    let ctx = f.ctx();
    crate::tiforth_test_store::run_insert_on(
        "INSERT INTO bounds VALUES (1,1),(2,4),(3,2),(4,4)",
        &mut f.catalog,
        &ctx,
    )
    .unwrap();
    // The recursive part reads the outer row itself.
    compare(
        &f,
        "SELECT b.id,(WITH RECURSIVE r(n) AS (SELECT n FROM anchor WHERE id=1 UNION ALL SELECT n+1 FROM r WHERE n<b.k)
        SELECT MAX(n) FROM r) FROM bounds b ORDER BY b.id",
        &["1 1", "2 4", "3 2", "4 4"],
        true,
    );
    // The duplicate k=4 may reuse its whole result. Use native opens
    // with the same cache capacity as the reference in both cases.
    for capacity in [0, 1 << 30] {
        compare_cache(
            &f,
            "SELECT b.id,(WITH RECURSIVE r(n) AS (SELECT b.k UNION ALL SELECT n+1 FROM r WHERE n<5)
            SELECT COUNT(*) FROM r) FROM bounds b ORDER BY b.id",
            &["1 5", "2 2", "3 4", "4 2"],
            true,
            capacity,
        );
    }
}

#[test]
fn distinct_and_limit_keep_their_host_iteration_boundaries() {
    let f = fixture();
    // Only 2 is new in the first round; the second gives 1 again and ends
    // the cycle.
    compare(
        &f,
        "WITH RECURSIVE r(n) AS (SELECT n FROM anchor WHERE id=1 UNION SELECT 3-n FROM r)
        SELECT n FROM r ORDER BY n",
        &["1", "2"],
        true,
    );
    // The first round emits 2 and 3. Only 3 is new and may feed the
    // second round. The third round drains the final delta.
    let distinct = compare(
        &f,
        "WITH RECURSIVE r(n) AS (SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 2) s
        UNION SELECT n+1 FROM r WHERE n<4) SELECT n FROM r ORDER BY n",
        &["1", "2", "3", "4"],
        true,
    );
    let (projection, _) = recursive_entry(&distinct.table);
    assert_eq!(route_opens(&distinct.events, projection), 3);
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
        for switch in [false, true] {
            let sql = format!(
                "WITH RECURSIVE r(n) AS (SELECT n FROM anchor WHERE id=2 UNION ALL
                SELECT n+1 FROM r WHERE n{predicate}9223372036854775807) SELECT n FROM r"
            );
            let ctx = serial(&f)
                .with_vars(|vars| vars.cte_max_recursion_depth = depth)
                .with_tiforth_enabled(switch);
            let tidb_ast::Stmt::Query(query) = ctx.parse(&sql).unwrap() else {
                unreachable!()
            };
            let mut plan =
                crate::driver::optimize_query_stmt(&query, &f.catalog, "test", &ctx).unwrap();
            crate::mem_table_retrieval::prepare_execution_plan(&mut plan, &f.catalog, &ctx)
                .unwrap();
            let operator = recursive(&plan).unwrap().id();
            let ((rows, error), trace) = crate::host_parity::record_events(|| {
                let mut root = build_root(&plan, &f.catalog, &ctx).unwrap();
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
                if switch { rounds } else { 0 }
            );
            ctx.statement_memory().finish_statement();
            assert_eq!(ctx.statement_memory().bytes_consumed(), 0);
        }
    }
}

/// The Projection that sets the variable opens again for each round.
#[test]
fn a_recursive_part_sets_a_variable_in_tiforth() {
    compare(
        &fixture(),
        "WITH RECURSIVE r(n) AS (SELECT n FROM anchor WHERE id=1 UNION ALL SELECT @n := n+1 FROM r WHERE n<5) SELECT n FROM r",
        &["1", "2", "3", "4", "5"],
        true,
    );
}

#[test]
fn a_literal_seeds_union_cast_runs_in_tiforth() {
    let f = fixture();
    let sql =
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r WHERE n<5) SELECT n FROM r";
    let ctx = serial(&f);
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        unreachable!()
    };
    let mut plan = crate::driver::optimize_query_stmt(&query, &f.catalog, "test", &ctx).unwrap();
    crate::mem_table_retrieval::prepare_execution_plan(&mut plan, &f.catalog, &ctx).unwrap();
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
    compare(&f, sql, &["1", "2", "3", "4", "5"], true);
    // Under an UNSIGNED seed the UNION rule makes -5 0, as Go does
    // (pkg/expression/builtin_cast.go:998 at 455ad14a).
    compare(
        &f,
        "WITH RECURSIVE c(n,d) AS (SELECT CAST(1 AS UNSIGNED),0 UNION ALL SELECT d-5,d+1 FROM c WHERE d<1)
        SELECT n,d FROM c ORDER BY d",
        &["1 0", "0 1"],
        true,
    );
}
