//! An Apply as a member of its outer side's segment (#refine:#324)
//! against the native one: the rows and their order, the warnings in their
//! order, the errors, and how often each operator of the inner side opens.
use super::*;
use crate::builder::tiforth::tiforth_sql_projection::hashjoin::lookup::apply::inner_run;
use std::collections::BTreeMap;

const OUTER: &str = "INSERT INTO o VALUES (1,1,5,'1'),(2,2,NULL,'2x'),(3,NULL,7,'3'),(4,3,1,'4'),(5,1,9,'5'),(6,2,2,'6y'),(7,4,3,'7'),(8,3,8,'8'),(9,NULL,4,NULL),(10,1,6,'10'),(11,5,5,'11'),(12,2,0,'12')";
const INNER: &str = "INSERT INTO i VALUES (1,1,3,'3'),(2,1,8,'8a'),(3,2,1,'1'),(4,2,NULL,'2b'),(5,3,8,'8'),(6,3,1,'x'),(7,3,NULL,NULL),(8,5,5,'5'),(9,NULL,5,'5')";

fn fixture() -> Fixture {
    let mut fixture = Fixture::new();
    for sql in [
        "CREATE TABLE o (id BIGINT NOT NULL PRIMARY KEY, k BIGINT, v BIGINT, s VARCHAR(10))",
        "CREATE TABLE i (id BIGINT NOT NULL PRIMARY KEY, k BIGINT, v BIGINT, s VARCHAR(10))",
    ] {
        crate::run_create_table_on(sql, &mut fixture.catalog).unwrap();
    }
    for sql in [OUTER, INNER] {
        let ctx = fixture.ctx();
        crate::tiforth_test_store::run_insert_on(sql, &mut fixture.catalog, &ctx).unwrap();
    }
    fixture
}

/// What a client and the inner side see of one run.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Seen {
    rows: Vec<String>,
    error: Option<u16>,
    warnings: Vec<String>,
    /// By node: how often it opened.
    opens: BTreeMap<String, usize>,
}

impl Seen {
    /// No node opened more often than in `other`.
    fn opens_no_more_than(&self, other: &Self) -> bool {
        let most = |node: &str| other.opens.get(node).copied().unwrap_or(0);
        self.opens.iter().all(|(node, &count)| count <= most(node))
    }
}

/// `sql` to its end or its error, after which nothing holds memory, and the
/// engine of each Apply.
fn see(
    fixture: &Fixture,
    sql: &str,
    switch: bool,
    ctx: crate::StmtContext,
) -> (Seen, Vec<&'static str>) {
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
                let mut chunk = executor.new_chunk();
                loop {
                    executor.next(&mut chunk)?;
                    if chunk.num_rows() == 0 {
                        return Ok(());
                    }
                    for row in 0..chunk.num_rows() {
                        let row = chunk.get_row(row).get_datum_row(&types);
                        rows.push(row.iter().map(text).collect::<Vec<_>>().join(" "));
                    }
                }
            };
            let result = drain();
            executor.close().unwrap();
            result
        })
    });
    let warnings = ctx.take_warnings();
    let warnings = warnings.iter().map(|warning| warning.message().to_string());
    let warnings = warnings.collect();
    ctx.statement_memory().finish_statement();
    assert_eq!(ctx.statement_memory().bytes_consumed(), 0, "{sql}");
    let mut opens = BTreeMap::new();
    for event in &events {
        if let Some(node) = event.strip_prefix("open_plan ") {
            let node = node.split(' ').next().unwrap();
            *opens.entry(node.to_owned()).or_default() += 1;
        }
    }
    let error = result
        .err()
        .map(|error| DriverError::from(error).to_mysql_error().code);
    // The trace has the opens of this thread, on which a native Apply below a
    // HashAgg does not run. Nor do its groups have an order.
    if sql.contains("HASH_AGG") {
        opens.clear();
        rows.sort();
    }
    // Not the record of a host Apply's matching.
    let driver = |row: &&tiforth_routes::Row| row.operator == "Apply" && !row.node.contains('/');
    let applies = nodes.iter().filter(driver);
    let engines = applies.map(|row| row.engine).collect();
    let seen = Seen {
        rows,
        error,
        warnings,
        opens,
    };
    (seen, engines)
}

/// `sql` with TiForth off and on, where TiForth runs each of its Applies.
fn both(fixture: &Fixture, sql: &str, ctx: impl Fn() -> crate::StmtContext) -> [Seen; 2] {
    let (off, applies) = see(fixture, sql, false, ctx());
    assert!(!applies.is_empty(), "{sql}: no Apply");
    let (on, applies) = see(fixture, sql, true, ctx());
    assert!(
        applies.iter().all(|engine| *engine == "tiforth"),
        "{sql}: {applies:?}"
    );
    [off, on]
}

/// Every join kind, with a condition of the outer side and of the pair, under
/// and over other operators.
const STATEMENTS: &[&str] = &[
    "SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ SUM(i.v) FROM i WHERE i.k = o.k) FROM o",
    "SELECT o.id FROM o WHERE EXISTS (SELECT /*+ NO_DECORRELATE() */ 1 FROM i WHERE i.k = o.k AND i.v > o.v)",
    "SELECT o.id FROM o WHERE NOT EXISTS (SELECT /*+ NO_DECORRELATE() */ 1 FROM i WHERE i.k = o.k AND i.v > o.v)",
    "SELECT o.id FROM o WHERE o.v IN (SELECT /*+ NO_DECORRELATE() */ i.v FROM i WHERE i.k = o.k)",
    "SELECT o.id FROM o WHERE o.v NOT IN (SELECT /*+ NO_DECORRELATE() */ i.v FROM i WHERE i.k = o.k)",
    "SELECT o.id, o.v IN (SELECT /*+ NO_DECORRELATE() */ i.v FROM i WHERE i.k = o.k) FROM o",
    "SELECT o.id, o.v NOT IN (SELECT /*+ NO_DECORRELATE() */ i.v FROM i WHERE i.k = o.k) FROM o",
    "SELECT o.id, x.id, x.v FROM o, LATERAL (SELECT i.id, i.v FROM i WHERE i.k = o.k LIMIT 100) x",
    "SELECT o.id, x.id FROM o JOIN LATERAL (SELECT i.id, i.v FROM i WHERE i.k = o.k LIMIT 100) x ON o.v < x.v",
    // Members below the join and above it.
    "SELECT y + 1, x.id * 2 FROM (SELECT k, v + id AS y FROM o WHERE id > 2) p, LATERAL (SELECT i.id FROM i WHERE i.k = p.k LIMIT 100) x WHERE y + x.id > 9",
    "SELECT /*+ HASH_AGG() */ k, SUM(s), COUNT(*) FROM (SELECT o.k, (SELECT /*+ NO_DECORRELATE() */ SUM(i.v) FROM i WHERE i.k = o.k) s FROM o) y GROUP BY k HAVING k = 1 OR k > 1",
    "SELECT id, s FROM (SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ SUM(i.v) FROM i WHERE i.k = o.k) s FROM o) y ORDER BY s, id",
    // An Apply over another one, and one inside another one.
    "SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ SUM(i.v) FROM i WHERE i.k = o.k), (SELECT /*+ NO_DECORRELATE() */ COUNT(*) FROM i WHERE i.v < o.v) FROM o",
    "SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ SUM(i.v) FROM i WHERE i.k = o.k AND EXISTS (SELECT /*+ NO_DECORRELATE() */ 1 FROM i j WHERE j.v = i.v AND j.id <> i.id AND j.id < o.id)) FROM o",
    // Without a correlated column, and by a string.
    "SELECT o.id, o.v IN (SELECT /*+ NO_DECORRELATE() */ i.v FROM i WHERE i.s = o.s) FROM o",
];

#[test]
fn an_apply_answers_as_the_native_one_and_runs_its_inner_side_as_often() {
    let fixture = fixture();
    for sql in STATEMENTS {
        for chunk in [1, 3, 32] {
            // No cache, one that holds all answers and one that holds some.
            for cache in [0, 1 << 20, 40] {
                let ctx = || {
                    let ctx = fixture
                        .ctx()
                        .with_vars(|vars| vars.apply_cache_capacity = cache);
                    ctx.with_executor_chunk_sizes(chunk, chunk)
                };
                let at = format!("chunk {chunk}, cache {cache}: {sql}");
                let [off, mut on] = both(&fixture, sql, ctx);
                assert_eq!(off.error, None, "{at}");
                // The native cache charges an answer of several chunks the
                // chunks of those before it too, so it holds fewer answers.
                if cache == 40 && chunk < 32 {
                    assert!(on.opens_no_more_than(&off), "{at}: {on:?} {off:?}");
                    on.opens.clone_from(&off.opens);
                }
                assert_eq!(on, off, "{at}");
            }
        }
    }
}

/// A LIMIT above stops the inner side where it stops the native one's, or
/// before.
#[test]
fn an_apply_under_a_limit_runs_its_inner_side_no_more_often() {
    let fixture = fixture();
    for sql in STATEMENTS {
        for limit in [1, 2, 5] {
            for chunk in [1, 4, 32] {
                let sql = format!("{sql} LIMIT {limit}");
                let ctx = || {
                    let ctx = fixture
                        .ctx()
                        .with_vars(|vars| vars.apply_cache_capacity = 0);
                    ctx.with_executor_chunk_sizes(chunk, chunk)
                };
                let [off, on] = both(&fixture, &sql, ctx);
                // The groups of a HashAgg have no order.
                if !sql.contains("HASH_AGG") {
                    assert_eq!(on.rows, off.rows, "chunk {chunk}: {sql}");
                }
                assert!(
                    on.opens_no_more_than(&off),
                    "chunk {chunk}: {sql}: {on:?} {off:?}"
                );
            }
        }
    }
}

/// The inner side does not run for the row that an aggregate without input
/// hands up.
#[test]
fn an_apply_over_an_aggregate_without_input_does_not_run_its_inner_side() {
    let fixture = fixture();
    let opened = |from| {
        let input = format!("SELECT COUNT(*) c FROM o WHERE id > {from}");
        let sql = format!("SELECT x.c, (SELECT /*+ NO_DECORRELATE() */ MAX(i.v) FROM i WHERE i.k > x.c - 20) FROM ({input}) x");
        let [off, on] = both(&fixture, &sql, || fixture.ctx());
        assert_eq!(on, off, "{sql}");
        on.opens.len()
    };
    let (without, with) = (opened(100), opened(0));
    assert!(
        without < with,
        "{without} nodes open without input, {with} with it"
    );
}

/// A condition of the pair can warn and fail. The warnings of different outer
/// rows have no order. No run begins behind an outer row that fails if the inner
/// side does more than to return rows.
#[test]
fn an_apply_warns_and_fails_as_the_native_one() {
    let fixture = fixture();
    // The inner side warns of `i.s` and the join of `o.s`.
    let warns = "SELECT o.id, x.id FROM o JOIN LATERAL (SELECT i.id, i.v FROM i WHERE i.k = o.k AND i.s + 0 >= 0 LIMIT 100) x ON o.s < x.v";
    let fails = "SELECT o.id, x.id FROM o JOIN LATERAL (SELECT i.id, i.v FROM i WHERE i.k = o.k LIMIT 100) x ON o.v + x.v + 9223372036854775793 > 0";
    let fails_with_effects = "SELECT o.id, x.id FROM o JOIN LATERAL (SELECT i.id, i.v FROM i WHERE i.k = o.k AND (@n := o.id) > 0 LIMIT 100) x ON o.v + x.v + 9223372036854775793 > 0";
    let inner_fails = "SELECT o.id, x.id FROM o JOIN LATERAL (SELECT i.id, i.v FROM i WHERE i.k = o.k AND i.v + o.v + 9223372036854775793 > 0 LIMIT 100) x ON o.id > x.id";
    // The inner side of an Apply in the inner side of another one.
    let nested_fails = "SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ SUM(i.v) FROM i WHERE i.k = o.k AND EXISTS (SELECT /*+ NO_DECORRELATE() */ 1 FROM i j WHERE j.id >= i.id AND j.v + o.v + 9223372036854775793 > 0)) FROM o";
    for chunk in [1, 32] {
        let ctx = || {
            let ctx = fixture
                .ctx()
                .with_vars(|vars| vars.apply_cache_capacity = 0);
            ctx.with_executor_chunk_sizes(chunk, chunk)
        };
        let [mut off, mut on] = both(&fixture, warns, ctx);
        assert!(off.warnings.len() > 4, "{off:?}");
        off.warnings.sort();
        on.warnings.sort();
        assert_eq!(on, off, "chunk {chunk}: {warns}");
        for sql in [fails, fails_with_effects, inner_fails, nested_fails] {
            let [off, on] = both(&fixture, sql, ctx);
            assert_eq!(off.error, Some(1690), "{sql}");
            assert_eq!(on.error, off.error, "{sql}");
            // Some runs behind the row that fails have begun in vain.
            if sql == fails && chunk > 1 {
                assert!(off.opens_no_more_than(&on), "{on:?} {off:?}");
                assert_ne!(on.opens, off.opens);
            } else {
                assert_eq!(on.opens, off.opens, "chunk {chunk}: {sql}");
            }
            // The rows before the error, of which the native one hands up full
            // chunks only.
            assert!(on.rows.starts_with(&off.rows), "{sql}: {on:?} {off:?}");
        }
    }
}

/// What an inner side does beside returning rows, wherever in its plan.
#[test]
fn the_effects_of_an_inner_side_are_found_in_every_operator() {
    let fixture = fixture();
    let extension = tidb_extension::FunctionDef {
        name: "apply_effects_unknown".to_owned(),
        eval_int_func: Some(Arc::new(|_, _| Ok((1, false)))),
        ..Default::default()
    };
    tidb_expr::extension::register_extension_func(&extension).unwrap();
    let inner_plan = |inner: &str| {
        let (inner, lock) = match inner.strip_suffix(" FOR UPDATE") {
            Some(inner) => (inner, " FOR UPDATE"),
            None => (inner, ""),
        };
        let sql = format!("SELECT o.id, x.v FROM o, LATERAL ({inner} LIMIT 100{lock}) x");
        let ctx = fixture.ctx();
        let tidb_ast::Stmt::Query(query) = ctx.parse(&sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let plan = crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx)
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        fn apply(plan: &PhysicalPlan) -> Option<&PhysicalPlan> {
            match plan {
                PhysicalPlan::Apply(apply) => plan.children().get(apply.hash_join.inner_child_idx),
                _ => plan.children().iter().find_map(apply),
            }
        }
        let inner = apply(&plan).unwrap_or_else(|| panic!("{sql}: no Apply"));
        super::tiforth_segments::has_effects(inner)
    };
    for inner in [
        "SELECT i.v FROM i WHERE i.k = o.k",
        "SELECT i.v + @n AS v FROM i WHERE i.k = o.k",
        "SELECT i.v, IS_FREE_LOCK('l') FROM i WHERE i.k = o.k",
        "SELECT i.k, SUM(i.v) AS v FROM i WHERE i.k = o.k GROUP BY i.k ORDER BY v",
    ] {
        assert!(!inner_plan(inner), "{inner}");
    }
    for inner in [
        "SELECT (@n := i.v) AS v FROM i WHERE i.k = o.k",
        "SELECT i.v FROM i WHERE i.k = o.k AND (@n := i.v) > 0",
        "SELECT i.v FROM i WHERE i.k = o.k AND GET_LOCK('l', 0) = 1",
        "SELECT i.v FROM i WHERE i.k = o.k AND RELEASE_LOCK('l') = 1",
        "SELECT i.v FROM i WHERE i.k = o.k AND LAST_INSERT_ID(i.v) > 0",
        "SELECT i.v FROM i WHERE i.k = o.k AND SLEEP(i.v) = 0",
        "SELECT i.v + APPLY_EFFECTS_UNKNOWN() AS v FROM i WHERE i.k = o.k",
        "SELECT SUM(@n := i.v) AS v FROM i WHERE i.k = o.k",
        "SELECT COUNT(*) AS v FROM i WHERE i.k = o.k GROUP BY (@n := i.v)",
        "SELECT i.v FROM i WHERE i.k = o.k ORDER BY (@n := i.v)",
        "SELECT i.v FROM i JOIN i j ON i.id = j.id AND (@n := i.v + j.v) > 0 WHERE i.k = o.k",
        "SELECT SUM(@n := i.v) OVER (ORDER BY i.id) AS v FROM i WHERE i.k = o.k",
        "SELECT i.v FROM i WHERE i.k = o.k FOR UPDATE",
        "SELECT i.v FROM i WHERE i.id = 1 AND i.k = o.k FOR UPDATE",
    ] {
        assert!(inner_plan(inner), "{inner}");
    }
    tidb_expr::extension::remove_extension_func("apply_effects_unknown");
}

/// A KILL ends an Apply in a run of its inner side, or of one in that, and
/// nothing holds memory after that.
#[test]
fn a_kill_ends_an_apply_in_its_inner_side() {
    let fixture = fixture();
    let one = "SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ SUM(i.v) FROM i WHERE i.k = o.k AND SLEEP(IF(o.id = 5, 30, 0)) = 0) FROM o";
    let nested = "SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ SUM(i.v) FROM i WHERE i.k = o.k AND EXISTS (SELECT /*+ NO_DECORRELATE() */ 1 FROM i j WHERE j.id >= i.id AND SLEEP(IF(o.id = 5, 30, 0)) = 0)) FROM o";
    for (sql, chunk, switch) in [one, nested]
        .into_iter()
        .flat_map(|sql| [1, 32].map(|chunk| (sql, chunk)))
        .flat_map(|(sql, chunk)| [false, true].map(|switch| (sql, chunk, switch)))
    {
        let ctx = fixture
            .ctx()
            .with_vars(|vars| vars.apply_cache_capacity = 0);
        let ctx = ctx.with_executor_chunk_sizes(chunk, chunk);
        let killer = ctx.statement_memory().sql_killer().clone();
        let begun = std::time::Instant::now();
        let (seen, applies) = std::thread::scope(|scope| {
            scope.spawn(move || {
                // Time for the outer rows before the one that sleeps, on a busy
                // machine too.
                std::thread::sleep(std::time::Duration::from_secs(1));
                killer.send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
            });
            see(&fixture, sql, switch, ctx)
        });
        let at = format!("TiForth {switch}, chunk {chunk}, {sql}: {seen:?}");
        assert_eq!(applies.contains(&"tiforth"), switch, "{at}");
        assert_eq!(seen.error, Some(1317), "{at}");
        assert!(begun.elapsed().as_secs() < 10, "{at}");
        // The rows of the outer rows before that one, as far as chunks of them
        // were full.
        assert_eq!(seen.rows.len(), if chunk == 1 { 4 } else { 0 }, "{at}");
    }
}

/// EXPLAIN ANALYZE shows the rows of each operator, and how often an Apply and
/// its inner side were read, as it does for a native Apply. A native one reads
/// its outer side once more after the end of that.
#[test]
fn explain_analyze_counts_an_apply_and_its_inner_side_as_a_native_one() {
    let fixture = fixture();
    for sql in STATEMENTS {
        for chunk in [1, 32] {
            let [off, on] = [false, true].map(|on| explained(&fixture, sql, chunk, on));
            assert!(off.len() > 3, "{sql}: {off:?}");
            assert_eq!(on, off, "chunk {chunk}: {sql}");
        }
    }
}

/// By line of the EXPLAIN ANALYZE of `sql`: the operator and its rows, and the
/// loops of an Apply and of its inner side.
fn explained(fixture: &Fixture, sql: &str, chunk: usize, on: bool) -> Vec<String> {
    let ctx = fixture
        .ctx()
        .with_vars(|vars| vars.apply_cache_capacity = 0);
    let ctx = ctx.with_executor_chunk_sizes(chunk, chunk);
    let ctx = ctx.with_tiforth_enabled(on);
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("not a query: {sql}")
    };
    let tidb_ast::QueryStmt::Select(select) = &*query else {
        panic!("not a SELECT: {sql}")
    };
    let format = crate::ExplainFormat::Brief;
    let lines =
        crate::explain_analyze_select_stmt(select, &fixture.catalog, "test", &ctx, format).unwrap();
    ctx.statement_memory().finish_statement();
    let lines = lines.iter().map(|line| {
        let (name, info) = (text(&line[0]), text(&line[5]));
        let loops = info.split(", ").find(|part| part.starts_with("loops:"));
        let counted = ["Apply", "Probe"].iter().any(|part| name.contains(part));
        let loops = loops.filter(|_| counted && !name.contains("(Build)"));
        format!("{name} {} {loops:?}", text(&line[2]))
    });
    lines.collect()
}

/// The whole run of a serial Apply is on the statement's thread, whatever other
/// threads there are, and so is that of one in the inner side of another.
/// Under a LIMIT the inner side runs for the outer rows that give its rows, and
/// for none that waits behind them.
#[test]
fn a_serial_apply_runs_its_inner_side_on_the_statements_thread() {
    let fixture = fixture();
    let lateral =
        "SELECT o.id, x.id FROM o, LATERAL (SELECT i.id FROM i WHERE i.k = o.k LIMIT 100) x";
    let nested = "SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ SUM(i.v) FROM i WHERE i.id < 4 AND EXISTS (SELECT /*+ NO_DECORRELATE() */ 1 FROM i j WHERE j.id = i.id AND j.id < o.id)) FROM o";
    // The first outer rows have 2, 2, 0, 3 and 2 inner ones.
    for (sql, runs) in [
        (format!("{lateral} LIMIT 1"), 1),
        (format!("{lateral} LIMIT 2"), 1),
        (format!("{lateral} LIMIT 3"), 2),
        (format!("{lateral} LIMIT 5"), 4),
        (format!("{lateral} LIMIT 8"), 5),
        (lateral.to_owned(), 12),
        (nested.to_owned(), 12 * (1 + 3)),
    ] {
        for (off_writer, chunk) in [(false, 1), (false, 32), (true, 1), (true, 32)] {
            let ctx = fixture
                .ctx()
                .with_vars(|vars| vars.apply_cache_capacity = 0);
            let ctx = ctx.with_executor_chunk_sizes(chunk, chunk);
            let count = std::rc::Rc::new(std::cell::Cell::new(0));
            let counts = count.clone();
            inner_run::set(Some(Box::new(move || counts.set(counts.get() + 1))));
            crate::driver::run_steps_off_writer(off_writer);
            let (seen, _) = see(&fixture, &sql, true, ctx);
            crate::driver::run_steps_off_writer(false);
            inner_run::set(None);
            assert_eq!(seen.error, None, "{sql}");
            assert_eq!(
                count.get(),
                runs,
                "off the writer {off_writer}, {chunk}: {sql}"
            );
        }
    }
}

/// A panic in a run of the inner side is an error of the statement, after which
/// nothing holds memory. The rows before it stay.
#[test]
fn a_panic_in_the_inner_side_is_an_error_of_the_statement() {
    let fixture = fixture();
    let nested = STATEMENTS.iter().find(|sql| sql.contains("i j")).unwrap();
    for sql in [STATEMENTS[0], STATEMENTS[7], STATEMENTS[9], nested] {
        for chunk in [1, 32] {
            for at in [1, 5] {
                let ctx = || {
                    let ctx = fixture
                        .ctx()
                        .with_vars(|vars| vars.apply_cache_capacity = 0);
                    ctx.with_executor_chunk_sizes(chunk, chunk)
                };
                let mut runs = 0;
                inner_run::set(Some(Box::new(move || {
                    runs += 1;
                    assert!(runs != at, "the inner side");
                })));
                let (failed, _) = see(&fixture, sql, true, ctx());
                inner_run::set(None);
                assert_eq!(failed.error, Some(1105), "run {at}, chunk {chunk}: {sql}");
                let [off, on] = both(&fixture, sql, ctx);
                assert_eq!(on, off, "{sql}");
                assert!(on.rows.starts_with(&failed.rows), "{sql}: {failed:?}");
            }
        }
    }
}

/// How many workers the first Apply of `sql` has, and whether it keeps the
/// order of its outer rows.
fn planned(fixture: &Fixture, sql: &str, ctx: crate::StmtContext) -> (usize, bool) {
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("not a query: {sql}")
    };
    let mut plan =
        crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx).unwrap();
    let apply = apply_in(&mut plan).expect("an Apply");
    (apply.concurrency, apply.keep_order)
}

fn workers(fixture: &Fixture, sql: &str, ctx: crate::StmtContext) -> usize {
    planned(fixture, sql, ctx).0
}

/// What two runs with several workers have in common: the rows in any order,
/// how the statement ends and its warnings in any order.
fn unordered(mut seen: Seen) -> Seen {
    seen.rows.sort();
    seen.warnings.sort();
    seen.opens.clear();
    seen
}

#[test]
fn a_parallel_apply_answers_as_the_native_one() {
    let fixture = fixture();
    let mut parallel = 0;
    for sql in STATEMENTS {
        parallel += usize::from(workers(&fixture, sql, fixture.apply_ctx(true)) > 1);
        for chunk in [1, 3, 32] {
            for cache in [0, 1 << 20, 40] {
                let ctx = |parallel| {
                    let ctx = fixture.apply_ctx(parallel);
                    let ctx = ctx.with_vars(|vars| vars.apply_cache_capacity = cache);
                    ctx.with_executor_chunk_sizes(chunk, chunk)
                };
                let at = format!("chunk {chunk}, cache {cache}: {sql}");
                let [off, on] = both(&fixture, sql, || ctx(true));
                assert_eq!(on.error, None, "{at}");
                let [serial, _] = both(&fixture, sql, || ctx(false));
                assert_eq!(unordered(on.clone()).rows, unordered(serial).rows, "{at}");
                // Go's `fillInnerChunk` does not run the inner side for the row
                // after one without a match that fills its chunk, and takes it
                // for one without a match too.
                if chunk == 32 {
                    assert_eq!(unordered(on), unordered(off), "{at}");
                }
            }
        }
    }
    assert!(parallel > 10, "{parallel} statements have several workers");
}

/// An outer row whose inner side is slow holds up the others only where the
/// rows keep their order, and a LIMIT that the others fill does not wait for it.
#[test]
fn a_parallel_apply_hands_on_the_rows_as_they_come() {
    let fixture = fixture();
    let slow = "SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ SUM(i.v) FROM i WHERE i.k = o.k AND SLEEP(IF(o.id = 1, 0.3, 0)) = 0) FROM o";
    for chunk in [1, 3, 32] {
        let ctx = || {
            let ctx = fixture
                .apply_ctx(true)
                .with_vars(|vars| vars.apply_cache_capacity = 0);
            ctx.with_executor_chunk_sizes(chunk, chunk)
        };
        let id = |row: &String| row.split(' ').next().unwrap().parse::<i64>().unwrap();
        let ordered = format!("{slow} ORDER BY o.id");
        for (sql, keeps) in [(slow, false), (&ordered, true)] {
            let (workers, keep_order) = planned(&fixture, sql, ctx());
            assert!(workers > 1 && keep_order == keeps, "{sql}");
            let [off, on] = both(&fixture, sql, ctx);
            assert_eq!(on.error, None, "chunk {chunk}: {sql}");
            let ids: Vec<_> = on.rows.iter().map(id).collect();
            if keeps {
                assert_eq!(on.rows, off.rows, "chunk {chunk}: {sql}");
                assert!(ids.is_sorted(), "chunk {chunk}: {sql}");
            } else {
                assert_eq!(ids.last(), Some(&1), "chunk {chunk}: {ids:?}");
                assert_eq!(ids.len(), 12, "chunk {chunk}: {ids:?}");
            }
        }
        // Eight of the others have a match. The planner puts the LIMIT over the
        // Apply only, as not every outer row gives one.
        for limit in [1, 5, 8] {
            let sql = format!("SELECT o.id FROM o WHERE EXISTS (SELECT /*+ NO_DECORRELATE() */ 1 FROM i WHERE i.k = o.k AND SLEEP(IF(o.id = 1, 0.3, 0)) = 0) LIMIT {limit}");
            let (on, _) = see(&fixture, &sql, true, ctx());
            assert_eq!(on.rows.len(), limit, "chunk {chunk}: {sql}");
            assert!(
                on.rows.iter().all(|row| id(row) != 1),
                "chunk {chunk}: {sql}"
            );
        }
    }
}

/// A LIMIT ends the workers wherever they are.
#[test]
fn a_parallel_apply_ends_under_a_limit() {
    let fixture = fixture();
    let ctx = |chunk| {
        let ctx = fixture
            .apply_ctx(true)
            .with_vars(|vars| vars.apply_cache_capacity = 0);
        ctx.with_executor_chunk_sizes(chunk, chunk)
    };
    for sql in STATEMENTS.iter().filter(|sql| !sql.contains("HASH_AGG")) {
        for limit in [1, 2, 5] {
            for chunk in [1, 4, 32] {
                let [_, all] = both(&fixture, sql, || ctx(chunk));
                let sql = format!("{sql} LIMIT {limit}");
                let [_, on] = both(&fixture, &sql, || ctx(chunk));
                assert_eq!(on.error, None, "chunk {chunk}: {sql}");
                let rows = all.rows.len().min(limit);
                assert_eq!(on.rows.len(), rows, "chunk {chunk}: {sql}");
                // Each of them at most as often as without the LIMIT.
                let mut left = all.rows.clone();
                for row in &on.rows {
                    let at = left.iter().position(|other| other == row);
                    left.swap_remove(at.unwrap_or_else(|| panic!("chunk {chunk}: {sql}: {row}")));
                }
            }
        }
    }
}

/// Each warning of the inner side and of the join comes once, and an error of
/// either ends the statement.
#[test]
fn a_parallel_apply_warns_and_fails_as_the_native_one() {
    let fixture = fixture();
    let warns = "SELECT o.id, x.id FROM o JOIN LATERAL (SELECT i.id, i.v FROM i WHERE i.k = o.k AND i.s + 0 >= 0 LIMIT 100) x ON o.s < x.v";
    let fails = [
        "SELECT o.id, x.id FROM o JOIN LATERAL (SELECT i.id, i.v FROM i WHERE i.k = o.k LIMIT 100) x ON o.v + x.v + 9223372036854775793 > 0",
        "SELECT o.id, x.id FROM o JOIN LATERAL (SELECT i.id, i.v FROM i WHERE i.k = o.k AND i.v + o.v + 9223372036854775793 > 0 LIMIT 100) x ON o.id > x.id",
    ];
    for chunk in [1, 32] {
        let ctx = || {
            let ctx = fixture
                .apply_ctx(true)
                .with_vars(|vars| vars.apply_cache_capacity = 0);
            ctx.with_executor_chunk_sizes(chunk, chunk)
        };
        assert!(workers(&fixture, warns, ctx()) > 1);
        let [off, on] = both(&fixture, warns, ctx);
        assert!(off.warnings.len() > 4, "{off:?}");
        assert_eq!(unordered(on), unordered(off), "chunk {chunk}");
        for sql in fails {
            assert!(workers(&fixture, sql, ctx()) > 1);
            let [off, on] = both(&fixture, sql, ctx);
            assert_eq!(off.error, Some(1690), "{sql}");
            assert_eq!(on.error, off.error, "{sql}");
        }
    }
}

/// Without the predicate pushdown an Apply keeps the conditions of its inner
/// side, which select the rows of every run, those that a cache holds too.
#[test]
fn an_apply_selects_its_inner_rows_without_the_predicate_pushdown() {
    let fixture = fixture();
    for sql in [
        "SELECT o.id, x.id FROM o JOIN LATERAL (SELECT i.id, i.v, i.s FROM i WHERE i.k = o.k LIMIT 100) x ON x.s > 3 AND o.v < x.v + 5",
        "SELECT o.id FROM o WHERE 5 IN (SELECT /*+ NO_DECORRELATE() */ i.v FROM i WHERE i.k = o.k)",
        "SELECT o.id FROM o WHERE EXISTS (SELECT /*+ NO_DECORRELATE() */ 1 FROM i WHERE i.k = o.k AND i.s > 3)",
        "SELECT o.id, 5 IN (SELECT /*+ NO_DECORRELATE() */ i.v FROM i WHERE i.k = o.k AND i.s > 3) FROM o",
    ] {
        // Of one row per chunk the native parallel one has wrong rows, see
        // `a_parallel_apply_answers_as_the_native_one`.
        for (parallel, chunk) in [(false, 1), (false, 32), (true, 32)] {
            for cache in [0, 1 << 20] {
                let ctx = || {
                    let rules = ["predicate_push_down".to_owned()].into();
                    let ctx = fixture.apply_ctx(parallel);
                    let ctx = ctx.refresh_pushdown_blacklists(&crate::tiforth_test_store::blacklists(Default::default(), rules));
                    let ctx = ctx.with_vars(|vars| vars.apply_cache_capacity = cache);
                    ctx.with_executor_chunk_sizes(chunk, chunk)
                };
                let at = format!("parallel {parallel}, chunk {chunk}, cache {cache}: {sql}");
                let [mut off, mut on] = both(&fixture, sql, ctx);
                assert_eq!(off.error, None, "{at}");
                if parallel {
                    (off, on) = (unordered(off), unordered(on));
                    // Which worker has a key first is not the same each time.
                    if cache > 0 {
                        off.warnings.clone_from(&on.warnings);
                    }
                }
                assert_eq!(on, off, "{at}");
            }
        }
    }
}
