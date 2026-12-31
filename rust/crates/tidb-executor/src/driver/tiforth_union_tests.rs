//! A UnionAll below a member that computes: its branches are the channels of
//! the segment above it (#refine:#207 step 10). The module above keeps the
//! UnionAll of its source the host's, to read several chunks; here it joins.
use super::*;
use tidb_store_driver_txn::cluster_storage_test_util::UnistoreCoprocessor;

/// [`Fixture`] whose UnionAlls join segments, of `workers` native workers.
fn folding(workers: usize) -> Fixture {
    let mut fixture = Fixture::new();
    fixture.host_unions = None;
    fixture.executor_concurrency = workers as f64;
    fixture
}

/// `sql` with the switch off and on: the same rows, in the branches' order
/// where one worker reads them and one task computes, the same warnings, error and RU, and nothing
/// left in the statement's memory. Answers the run with the switch on.
fn compare(fixture: &Fixture, sql: &str) -> Run {
    let [off, on] = [false, true].map(|on| {
        let memory = crate::StatementMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 1)
            .with_tiforth_enabled(on);
        let ctx = fixture.ctx_with(memory.clone());
        let mut run = fixture.run(fixture.plan(sql, &ctx), &ctx);
        if fixture.executor_concurrency > 1.0 || fixture.projection_concurrency > 1.0 {
            run.rows.sort();
        }
        assert_eq!(memory.stmt_tracker().bytes_consumed(), 0, "{sql}: {on}");
        run
    });
    agree(sql, &off, &on);
    if on.error.is_none() {
        assert_eq!(on.ru, off.ru, "{sql}: RU");
    }
    on
}

fn union<'r>(name: &str, run: &'r Run) -> &'r Row {
    let mut unions = run.routes.iter().filter(|row| row.operator == "Union");
    let (Some(union), None) = (unions.next(), unions.next()) else {
        panic!("{name}: not one UnionAll: {:?}", run.routes)
    };
    union
}

/// The one UnionAll of `run` is a member of the segment above it, whose root
/// this answers; `joined` of its branches start with a member of it too.
fn joins<'r>(name: &str, run: &'r Run, joined: usize) -> &'r Row {
    let union = union(name, run);
    assert_eq!(union.engine, "tiforth", "{name}: {:?}", run.routes);
    let root = union.folded_into.as_deref();
    assert!(root.is_some(), "{name}: {:?}", run.routes);
    let members = union
        .children
        .iter()
        .filter(|child| receipt(run, child).folded_into.as_deref() == root)
        .count();
    assert_eq!(members, joined, "{name}: {:?}", run.routes);
    receipt(run, root.unwrap())
}

/// Each member that computes, over branches with and without members, of one
/// worker, of fewer than there are branches, and of more.
#[test]
fn a_member_that_computes_reads_the_branches() {
    // Two branches with a Projection, one the reader alone.
    let mixed = "SELECT v + w AS v, w FROM t UNION ALL SELECT v, w FROM u WHERE a > 1 UNION ALL SELECT x, y FROM pairs";
    let cases = [
        format!("SELECT x.v + 1, x.w FROM ({mixed}) x"),
        // A warning for each row whose `w` is 0, of a branch and of the
        // member above.
        "SELECT x.v / x.w FROM (SELECT v / w AS v, w FROM t UNION ALL SELECT v / 2, w FROM u) x"
            .to_owned(),
        // A DECIMAL a branch computes.
        "SELECT x.d / 2, x.k FROM (SELECT v / 3 AS d, w AS k FROM t UNION ALL SELECT v / 7, w FROM u) x"
            .to_owned(),
        format!("SELECT /*+ HASH_AGG() */ COUNT(*), SUM(x.v), MIN(x.w) FROM ({mixed}) x"),
        format!("SELECT /*+ STREAM_AGG() */ COUNT(*), SUM(x.v), MIN(x.w) FROM ({mixed}) x"),
        format!("SELECT /*+ HASH_AGG() */ x.w, COUNT(*), SUM(x.v) FROM ({mixed}) x GROUP BY x.w"),
        format!("SELECT /*+ STREAM_AGG() */ x.w, COUNT(*), SUM(x.v) FROM ({mixed}) x GROUP BY x.w"),
        // One group, which needs no Sort below it.
        format!("SELECT /*+ STREAM_AGG() */ COUNT(*), SUM(x.v) FROM ({mixed}) x GROUP BY 'k'"),
        format!("SELECT x.v, x.w FROM ({mixed}) x ORDER BY x.v, x.w"),
        format!("SELECT x.v, x.w, ROW_NUMBER() OVER (ORDER BY x.v, x.w) FROM ({mixed}) x"),
    ];
    for workers in [1, 2, 8] {
        for tasks in [1, 3] {
            let mut fixture = folding(workers);
            fixture.projection_concurrency = tasks as f64;
            fixture.hashagg_concurrency = (tasks, tasks);
            let create = "CREATE TABLE pairs (x BIGINT, y BIGINT)";
            crate::run_create_table_on(create, &mut fixture.catalog).unwrap();
            let ctx = fixture.ctx(false);
            let insert = "INSERT INTO pairs VALUES (40,3),(41,NULL),(NULL,2),(43,12),(44,0)";
            crate::run_insert_on(insert, &mut fixture.catalog, &ctx).unwrap();
            for sql in &cases {
                let name = format!("{workers} workers, {tasks} tasks: {sql}");
                let on = compare(&fixture, sql);
                assert_eq!(on.error, None, "{name}");
                assert!(!on.rows.is_empty(), "{name}");
                assert_eq!(on.warnings.is_empty(), !sql.contains("x.v / x.w"), "{name}");
                joins(&name, &on, 2);
            }
        }
    }
}

/// The rows of a statement worked by hand.
#[test]
fn a_union_below_a_projection_returns_every_branchs_rows() {
    let sql = "SELECT x.v * 10 + x.w FROM (SELECT v, w FROM u UNION ALL SELECT w + 1, v FROM u UNION ALL SELECT a, b FROM u WHERE a = 2) x";
    let on = compare(&folding(1), sql);
    assert_eq!(on.rows, ["53", "62", "71", "45", "36", "27", "40"]);
    joins(sql, &on, 1);
}

/// Without a member that computes, the UnionAll is the host's, and so are
/// its rows: below nothing, a Limit or a MaxOneRow, and below a Sort whose
/// branches do not compute either, which hands up the host's cells.
#[test]
fn a_union_no_member_computes_over_is_the_hosts() {
    let fixture = folding(1);
    for sql in [
        SOURCE,
        "SELECT a, b, v, w FROM t UNION ALL SELECT a, b, v, w FROM u ORDER BY a, v",
    ] {
        let on = compare(&fixture, sql);
        assert_eq!(on.error, None, "{sql}");
        assert_eq!(union(sql, &on).engine, "host", "{sql}: {:?}", on.routes);
        let mut roots = on.routes.iter().filter(|row| row.engine == "tiforth");
        assert!(
            roots.all(|row| row.segment_cut.is_none()),
            "{:?}",
            on.routes
        );
    }
    let on = fixture.parity("a Limit", &[Limit(2, 10)], None);
    assert_eq!(union("a Limit", &on).engine, "host", "{:?}", on.routes);
    // A Limit or a MaxOneRow over a member stops the segment below it.
    for layers in [[P("x + 1, y"), Limit(1, 11)], [S("x > 11"), One]] {
        let on = fixture.parity("a Limit", &layers, None);
        two_segments("a Limit", &on, layer(&on, 1), "segment.chain_shape");
        joins("a Limit", &on, 3);
    }
}

/// Members stacked over the UnionAll, over what its branches' own compute.
#[test]
fn a_chain_over_a_union_is_one_segment() {
    let fixture = folding(1);
    for (lower, filter, upper) in [
        ("x + 1, y * 2", "x > 3", "x + y, x"),
        ("x, IF(x / y IS NULL, y, x)", "x > 0", "x / 0, y"),
        // The first error is the upper member's, in the second branch.
        (
            "x, x * 800000000000000000",
            "(x + 1) * 1200000000000000000 > 0",
            "(x + 1) * 1200000000000000000, y",
        ),
    ] {
        for (name, layers) in shapes(lower, filter, upper) {
            let on = fixture.parity(&name, &layers, None);
            one_segment(&name, &on, layers.len() - 1);
            joins(&name, &on, 3);
        }
    }
}

/// `count` branches of `t`'s rows, of which `failing` overflows on its last.
fn branches(count: usize, failing: Option<usize>) -> String {
    let branch = |at| {
        let factor = if Some(at) == failing {
            "800000000000000000"
        } else {
            "2"
        };
        format!("SELECT a * {factor} AS v, w FROM t")
    };
    (0..count)
        .map(branch)
        .collect::<Vec<_>>()
        .join(" UNION ALL ")
}

/// More branches than workers, below a Projection: every one is read, and
/// the error of one, whether it is open from the start, waits for a worker
/// or is the last, is the statement's, and the others stop.
#[test]
fn more_branches_than_workers_and_one_fails() {
    for tasks in [1, 3] {
        let mut fixture = folding(2);
        fixture.projection_concurrency = tasks as f64;
        for failing in [None, Some(0), Some(3), Some(5)] {
            let sql = format!("SELECT x.v + 1, x.w FROM ({}) x", branches(6, failing));
            let name = format!("{tasks} tasks, {failing:?}");
            let runs = [false, true].map(|on| {
                let memory =
                    crate::StatementMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 1)
                        .with_tiforth_enabled(on);
                let ctx = fixture.ctx_with(memory.clone());
                let mut run = fixture.run(fixture.plan(&sql, &ctx), &ctx);
                run.rows.sort();
                assert_eq!(memory.stmt_tracker().bytes_consumed(), 0, "{name}: {on}");
                run
            });
            // How many rows the other branches hand up before the error
            // depends on timing, natively too.
            let [off, on] = &runs;
            assert_eq!(on.error, off.error, "{name}");
            assert_eq!(on.warnings, off.warnings, "{name}");
            joins(&name, on, 6);
            match failing {
                None => {
                    assert_eq!(on.rows, off.rows, "{name}");
                    assert_eq!(on.rows.len(), 72, "{name}");
                }
                Some(_) => assert_eq!(on.error.as_ref().unwrap().0, 1690, "{name}"),
            }
        }
    }
}

/// A Limit over a Projection over more branches than workers, which has its
/// rows from the first: it stops the segment below it before the last
/// branch, which would fail, is opened.
#[test]
fn a_limit_leaves_the_waiting_branches_unopened() {
    let source = branches(8, Some(7));
    for workers in [1, 2] {
        let fixture = folding(workers);
        let [off, on] = [false, true].map(|on| {
            let memory = crate::StatementMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 1)
                .with_tiforth_enabled(on);
            let ctx = fixture.ctx_with(memory.clone());
            let layers = [P("x + 1, y"), Limit(0, 2)];
            let run = fixture.run(fixture.chain_over(&source, &layers, None, &ctx), &ctx);
            assert_eq!(memory.stmt_tracker().bytes_consumed(), 0);
            run
        });
        agree("a Limit", &off, &on);
        assert_eq!((&on.error, on.rows.len()), (&None, 2));
        two_segments("a Limit", &on, layer(&on, 1), "segment.chain_shape");
        joins("a Limit", &on, 8);
        let mut opened: Vec<_> = on
            .events
            .iter()
            .filter_map(|event| {
                let read = event.strip_prefix("TiForth SQL Projection input reader=")?;
                read.split(' ').next()
            })
            .collect();
        opened.sort();
        opened.dedup();
        assert!(
            (1..8).contains(&opened.len()),
            "{workers} workers: {:?}",
            on.events
        );
    }
}

/// A KILL while some branches are open and others wait, and a parent that
/// closes the UnionAll there: the run stops and holds nothing.
#[test]
fn a_killed_or_closed_union_stops_its_branches() {
    let sql = format!("SELECT x.v + 1, x.w FROM ({}) x", branches(6, None));
    for workers in [1, 2] {
        for kill in [false, true] {
            let fixture = folding(workers);
            let memory = crate::StatementMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 1)
                .with_tiforth_enabled(true);
            let ctx = fixture.ctx_with(memory.clone());
            let mut plan = fixture.plan(&sql, &ctx);
            prepare_execution_plan(&mut plan, &fixture.catalog, &ctx).unwrap();
            let state = role_build_state(StatementRole::Query);
            let mut executor = build_root(&plan, &fixture.catalog, &ctx, state).unwrap();
            executor.open().unwrap();
            let mut chunk = executor.new_chunk();
            executor.next(&mut chunk).unwrap();
            assert!(chunk.num_rows() > 0);
            if kill {
                let interrupt = tidb_sqlkiller::KillSignal::QueryInterrupted;
                memory.sql_killer().send_kill_signal(interrupt);
                let error = loop {
                    match executor.next(&mut chunk) {
                        Ok(()) => assert!(chunk.num_rows() > 0, "it ended before the KILL"),
                        Err(error) => break error,
                    }
                };
                assert_eq!(DriverError::from(error).to_mysql_error().code, 1317);
            }
            drop(chunk);
            executor.close().unwrap();
            drop(executor);
            ctx.statement_memory().finish_statement();
            assert_eq!(memory.stmt_tracker().bytes_consumed(), 0);
        }
    }
}

/// An INSERT that reads its own table in each branch: it writes the rows the
/// table had before the statement. The coprocessor answers from those rows, as
/// a statement's snapshot does: the mock store shows a write at once, and a
/// branch may start after the first one.
#[test]
fn an_insert_reads_its_own_table_in_each_branch() {
    let insert = "INSERT INTO u SELECT x.a + 10, x.b, x.v * 2, x.w FROM (SELECT * FROM u UNION ALL SELECT a + 100, b, w, v FROM u) x";
    let [off, on] = [false, true].map(|on| {
        let mut fixture = folding(2);
        let before = fixture.store.pairs();
        let snapshot = UnistoreCoprocessor::new(move |_| before.clone());
        let store = fixture.store.clone().with_client(Arc::new(snapshot));
        let ctx = fixture.ctx(on).with_txn_store(Box::new(store));
        let (written, routes) =
            capture::rows(|| crate::run_insert_on(insert, &mut fixture.catalog, &ctx));
        assert_eq!(written.unwrap(), 6);
        ctx.statement_memory().finish_statement();
        let folded = routes
            .iter()
            .any(|row| row.operator == "Union" && row.folded_into.is_some());
        assert_eq!(folded, on, "{routes:?}");
        fixture.run_sql("SELECT * FROM u ORDER BY a", false).rows
    });
    assert_eq!(
        on,
        [
            "1 10 5 3",
            "2 20 6 2",
            "3 20 7 1",
            "11 10 10 3",
            "12 20 12 2",
            "13 20 14 1",
            "111 10 6 5",
            "112 20 4 6",
            "113 20 2 7"
        ]
    );
    assert_eq!(on, off);
}

/// Below an Apply, opened again for each outer row, which its branches and
/// the member above them read.
#[test]
fn a_union_reopens_for_each_outer_row() {
    let sql = "SELECT a, (SELECT /*+ NO_DECORRELATE() */ SUM(x.y + t.a) FROM (SELECT v + 0 AS y FROM u WHERE u.a <= t.a UNION ALL SELECT w FROM u WHERE u.b > t.b) x) AS r FROM t WHERE a <= 4";
    for workers in [1, 2] {
        let on = compare(&folding(workers), sql);
        assert_eq!(on.rows, ["1 11", "2 15", "3 27", "4 30"], "{:?}", on.routes);
        let mut unions = on.routes.iter().filter(|row| row.operator == "Union");
        assert!(
            unions.all(|row| row.folded_into.is_some()),
            "{:?}",
            on.routes
        );
    }
}

/// A branch that assigns a user variable keeps a segment of its own, over
/// which the UnionAll's starts.
#[test]
fn a_branch_with_a_session_effect_records_its_cut() {
    let sql = "SELECT x.n + 1 FROM (SELECT @n := v AS n FROM t WHERE a <= 4 UNION ALL SELECT w + 1 FROM u) x";
    let on = compare(&folding(1), sql);
    let root = joins(sql, &on, 1);
    assert_eq!(root.segment_cut.as_deref(), Some("segment.chain_session"));
    let kept = receipt(&on, &union(sql, &on).children[0]);
    assert_eq!((kept.engine, &kept.folded_into), ("tiforth", &None));
}
