//! A LIMIT or a MaxOneRow in the segment of the join below it (#refine:#328):
//! the run ends once the LIMIT has its rows, whatever the join still waits for.
use super::*;

/// Whether every `counting` node of `sql` runs in the segment of its join.
fn in_one_segment(fixture: &Fixture, sql: &str, ctx: &crate::StmtContext, counting: &str) -> bool {
    let (_, routes) = fixture.rows_and_routes(sql, ctx);
    let segment = |row: &tiforth_routes::Row| {
        assert_eq!(row.engine, "tiforth", "{sql}: {row:?}");
        row.folded_into.clone().unwrap_or(row.node.clone())
    };
    let of = |operator: fn(&str, &str) -> bool| {
        let rows = routes.iter();
        let rows = rows.filter(move |row| operator(&row.operator, counting));
        rows.map(segment).collect::<std::collections::BTreeSet<_>>()
    };
    let joins = of(|operator, _| matches!(operator, "IndexJoin" | "IndexHashJoin" | "HashJoin"));
    let counts = of(|operator, counting| operator == counting);
    assert!(!joins.is_empty() && !counts.is_empty(), "{sql}");
    counts.is_subset(&joins)
}

fn tuned(fixture: &Fixture, on: bool, concurrency: f64, chunk: usize) -> crate::StmtContext {
    let tune = Tune {
        batch: 1.0,
        concurrency,
    };
    let ctx = fixture.ctx(tune, Fixture::memory(on));
    ctx.with_executor_chunk_sizes(chunk, chunk)
}

/// The LIMIT counts the rows of the join alike on one task and on several, in
/// the outer order or in none; members above it get those rows and the end.
#[test]
fn a_limit_over_a_lookup_join_counts_as_the_native_one() {
    let fixture = Fixture::new();
    for (hint, ordered) in [("INL_JOIN(s)", true), ("INL_HASH_JOIN(s)", false)] {
        let join = format!("SELECT /*+ {hint} */ t.a, t.b, s.v FROM t JOIN s ON t.b = s.k");
        for (limit, concurrency, chunk) in ["1", "3", "2, 3", "11, 9", "1000"]
            .into_iter()
            .flat_map(|limit| [1.0, 5.0].map(|concurrency| (limit, concurrency)))
            .flat_map(|(limit, tasks)| [1, 4, 1024].map(|chunk| (limit, tasks, chunk)))
        {
            for (above, may_drop) in [
                ("SELECT * FROM", false),
                ("SELECT x.a + x.v FROM", false),
                ("SELECT x.a + x.v FROM", true),
            ] {
                let (filter, kept) = match may_drop {
                    true => (" WHERE x.a + x.v < 0", 0),
                    false => ("", usize::MAX),
                };
                let sql = format!("{above} ({join} LIMIT {limit}) x{filter}");
                let case = format!("{sql} concurrency={concurrency} chunk={chunk}");
                let ours = tuned(&fixture, true, concurrency, chunk);
                assert!(in_one_segment(&fixture, &sql, &ours, "Limit"), "{case}");
                // The rows of several tasks come in any order.
                for _ in 0..if ordered { 1 } else { 5 } {
                    let [ours, native] = [true, false].map(|on| {
                        let ctx = tuned(&fixture, on, concurrency, chunk);
                        run_in(&fixture, &sql, ctx)
                    });
                    assert_eq!((ours.error, ours.joins), (None, 1), "{case}");
                    assert_eq!(ours.rows.len(), native.rows.len(), "{case}");
                    assert!(ours.rows.len() <= kept, "{case}");
                    if ordered {
                        assert_eq!(ours.rows, native.rows, "{case}");
                    }
                }
            }
        }
    }
}

/// A read of the outer side, or a lookup, that goes on delays neither the rows
/// of the LIMIT nor the end behind them, also where a Selection above the LIMIT
/// drops them all.
#[test]
fn a_limit_does_not_wait_for_what_the_join_still_reads() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Stuck {
        Lookup,
        Outer,
    }
    struct Unwrap;
    impl Drop for Unwrap {
        fn drop(&mut self) {
            SIDE_INPUT.set(None);
        }
    }
    let _unwrap = Unwrap;
    let fixture = Fixture::new();
    for (stuck, hint) in [
        (Stuck::Lookup, "INL_JOIN(s)"),
        (Stuck::Lookup, "INL_HASH_JOIN(s)"),
        (Stuck::Outer, "INL_JOIN(s)"),
        (Stuck::Outer, "INL_HASH_JOIN(s)"),
        (Stuck::Outer, "HASH_JOIN_BUILD(s)"),
    ] {
        let join = format!("SELECT /*+ {hint} */ t.a, s.v FROM t JOIN s ON t.a = s.id LIMIT 1");
        for (sql, rows, chunk) in [
            (join.clone(), 1, 1),
            (join.clone(), 1, 1024),
            (
                format!("SELECT * FROM ({join}) x WHERE x.a + x.v < 0"),
                0,
                1024,
            ),
        ] {
            let case = format!("{stuck:?} {sql} chunk={chunk}");
            let ctx = tuned(&fixture, true, 5.0, chunk);
            let memory = ctx.statement_memory().clone();
            let inside = Arc::new(AtomicBool::new(false));
            let released = Arc::new(AtomicBool::new(false));
            let (seen, go) = (inside.clone(), released.clone());
            // The first row's lookup ends only once another read is stuck.
            let lookups = Lookups::watch(Arc::new(move |first| {
                if first == "1" {
                    wait_for(&seen, "no other read");
                } else if stuck == Stuck::Lookup {
                    seen.store(true, SeqCst);
                    wait_for(&go, "the lookup is not released");
                }
                Ok(())
            }));
            let (seen, go) = (inside.clone(), released.clone());
            let hook: RowHook = Arc::new(move |read| {
                if read == 2 && stuck == Stuck::Outer {
                    seen.store(true, SeqCst);
                    wait_for(&go, "the read is not released");
                }
                Ok(())
            });
            SIDE_INPUT.set(Some(Box::new(move |side, inner| match side {
                0 => Box::new(ByRow {
                    inner,
                    hook: hook.clone(),
                    reads: 0,
                    held: None,
                }),
                _ => inner,
            })));
            let mut executor = fixture.build(&sql, &ctx);
            executor.open().unwrap();
            let (mut taken, begun) = (0, Instant::now());
            loop {
                let mut out = executor.new_chunk();
                let next = executor.next(&mut out);
                next.unwrap_or_else(|error| panic!("{case}: {error:?}"));
                if out.num_rows() == 0 {
                    break;
                }
                taken += out.num_rows();
            }
            assert_eq!(taken, rows, "{case}");
            // A read that nothing releases fails after so long.
            assert!(begun.elapsed() < TIMEOUT, "{case}: it waited");
            if hint.starts_with("INL") {
                assert!(inside.load(SeqCst), "{case}: nothing was stuck");
            }
            let releaser = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                released.store(true, SeqCst);
            });
            executor.close().unwrap();
            releaser.join().unwrap();
            assert_eq!((lookups.open(), lookups.unclosed()), (0, 0), "{case}");
            drop(executor);
            memory.finish_statement();
            assert_eq!(memory.session_tracker().bytes_consumed(), 0, "{case}");
        }
    }
}

/// In the outer order, an error of a later outer row counts where the LIMIT
/// needs that row and not where it does not, whichever comes first.
#[test]
fn a_limit_meets_the_errors_before_its_last_row_only() {
    let fixture = Fixture::new();
    let slow = |slow: &'static str| -> Hook {
        Arc::new(move |first| {
            if first == slow {
                std::thread::sleep(Duration::from_millis(2));
            }
            match first {
                "4" => Err(ExecError::internal("this lookup fails")),
                _ => Ok(()),
            }
        })
    };
    let above_fails = "SELECT x.a + 9223372036854775804 FROM";
    for slow_key in ["1", "3", "4"] {
        let _lookups = Lookups::watch(slow(slow_key));
        for _ in 0..10 {
            for (limit, above, error) in [
                ("3", "SELECT * FROM", None),
                ("1, 2", "SELECT * FROM", None),
                ("4", "SELECT * FROM", Some("this lookup fails")),
                // The third row is still the LIMIT's and the fourth never is.
                ("3", above_fails, None),
            ] {
                let sql = format!("{above} ({PLAIN} LIMIT {limit}) x");
                let ran = run(&fixture, &sql, SINGLE, true);
                assert_eq!(ran.joins, 1, "{sql}");
                match error {
                    None => assert_eq!(ran.error, None, "{sql}"),
                    Some(text) => assert!(ran.error.unwrap().contains(text), "{sql}"),
                }
            }
            // The row that has the LIMIT's end fails above it.
            let sql = format!("SELECT x.a + 9223372036854775805 FROM ({PLAIN} LIMIT 3) x");
            let error = run(&fixture, &sql, SINGLE, true).error;
            assert!(error.is_some_and(|error| error.contains("1690")), "{sql}");
        }
    }
}

/// In the outer order, the lookups behind the one with the LIMIT's last row
/// warn of nothing, though the tasks have tried their pairs. Each limit ends
/// with a lookup's last pair, as a page of pairs is tried at a time.
#[test]
fn a_limit_drops_the_warnings_behind_its_last_row() {
    let fixture = Fixture::new();
    let warns = concat!(
        "SELECT /*+ INL_JOIN(s) */ t.a, s.v FROM ",
        outer_t!(),
        " JOIN s ON t.a = s.id AND t.w < CONCAT(s.v, 'x')"
    );
    let all = run(&fixture, warns, SINGLE, false).warnings.len();
    // A later lookup's pairs have warned by the time the first row comes.
    let tried = Arc::new(AtomicBool::new(false));
    let seen = tried.clone();
    let _lookups = Lookups::watch(Arc::new(move |first| {
        match first {
            "1" => {
                wait_for(&seen, "no other lookup");
                std::thread::sleep(Duration::from_millis(20));
            }
            _ => seen.store(true, SeqCst),
        }
        Ok(())
    }));
    for (limit, chunk) in ["3", "2, 4", "1000"]
        .into_iter()
        .flat_map(|limit| [1, 4, 1024].map(|chunk| (limit, chunk)))
    {
        let sql = format!("{warns} LIMIT {limit}");
        let case = format!("{sql} chunk={chunk}");
        let ctx = |on| tuned(&fixture, on, 5.0, chunk);
        assert!(
            in_one_segment(&fixture, &sql, &ctx(true), "Limit"),
            "{case}"
        );
        tried.store(false, SeqCst);
        let ours = run_in(&fixture, &sql, ctx(true));
        let native = run_in(&fixture, &sql, ctx(false));
        assert_eq!((ours.error, &ours.rows), (None, &native.rows), "{case}");
        assert!(!native.warnings.is_empty(), "{case}");
        assert_eq!(native.warnings.len() < all, limit != "1000", "{case}");
        assert_eq!(ours.warnings, native.warnings, "{case}");
    }
}

/// On the inner side of an Apply the join and its LIMIT open again for each
/// outer row. Some of these runs have rows behind the LIMIT, others too few.
#[test]
fn a_limit_over_a_join_counts_anew_in_each_run_of_an_apply() {
    let fixture = Fixture::new();
    for (hint, ordered) in [
        ("INL_JOIN(s)", true),
        ("INL_HASH_JOIN(s)", false),
        ("HASH_JOIN_BUILD(s)", false),
    ] {
        for (limit, concurrency) in ["1", "2, 1", "8, 1"]
            .into_iter()
            .flat_map(|limit| [1.0, 5.0].map(|concurrency| (limit, concurrency)))
        {
            let sql = format!("SELECT t.a, (SELECT /*+ NO_DECORRELATE(), {hint} */ s.v FROM t t2 JOIN s ON t2.b = s.k WHERE s.v > t.a * 10 LIMIT {limit}) AS x FROM t ORDER BY t.a");
            let case = format!("{sql} concurrency={concurrency}");
            let ours = tuned(&fixture, true, concurrency, 4);
            assert!(in_one_segment(&fixture, &sql, &ours, "Limit"), "{case}");
            let ctx = tuned(&fixture, true, concurrency, 4);
            let memory = ctx.statement_memory().clone();
            let ours = run_in(&fixture, &sql, ctx);
            assert_eq!(memory.session_tracker().bytes_consumed(), 0, "{case}");
            let native = run_in(&fixture, &sql, tuned(&fixture, false, concurrency, 4));
            assert_eq!((ours.error, native.error), (None, None), "{case}");
            // Without an order the LIMIT may return any of the join's rows.
            let empty = |rows: &[String]| -> Vec<_> {
                rows.iter().map(|row| row.ends_with("<nil>")).collect()
            };
            assert_eq!(empty(&ours.rows), empty(&native.rows), "{case}");
            assert!(!ordered || ours.rows == native.rows, "{case}");
            for some in [true, false] {
                assert!(empty(&ours.rows).contains(&some), "{case}: {some}");
            }
        }
    }
}

/// A Projection of several tasks that computes stays above a LIMIT whose tasks
/// count in turns: there one would compute after the other.
#[test]
fn a_projection_of_several_tasks_over_an_ordered_limit_has_its_own_segment() {
    let fixture = Fixture::new();
    for (hint, limit, cut) in [
        ("INL_JOIN(s)", 100_000, true),
        // It has one task for less than a chunk of rows.
        ("INL_JOIN(s)", 900, false),
        ("INL_HASH_JOIN(s)", 100_000, false),
        ("HASH_JOIN_BUILD(s)", 100_000, false),
    ] {
        let sql = format!("SELECT CONCAT(x.a, 'x', x.v) FROM (SELECT /*+ {hint} */ t.a, s.v FROM t JOIN s ON t.b = s.k LIMIT {limit}) x");
        let ctx = |on| {
            let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
            env.session.projection_concurrency = 5.0;
            env.session.index_join_batch_size = 1.0;
            env.session.index_lookup_join_concurrency = 5.0;
            let ctx = fixture.ctx(SINGLE, Fixture::memory(on));
            ctx.with_optimizer_cost_env(env)
                .with_executor_chunk_sizes(32, 1024)
        };
        let (rows, routes) = fixture.rows_and_routes(&sql, &ctx(true));
        let of = |operator: &str| {
            let mut rows = routes.iter().filter(|row| row.operator == operator);
            rows.next()
                .unwrap_or_else(|| panic!("{sql}: no {operator}"))
        };
        assert!(in_one_segment(&fixture, &sql, &ctx(true), "Limit"), "{sql}");
        let expected = cut.then_some("segment.chain_tasks");
        let [projection, limit] = ["Projection", "Limit"].map(of);
        assert_eq!(projection.segment_cut.as_deref(), expected, "{sql}");
        let [above, below] = [projection, limit].map(|row| {
            let folded = row.folded_into.as_ref();
            folded.unwrap_or(&row.node)
        });
        assert_eq!(above != below, cut, "{sql}");
        let native = run_in(&fixture, &sql, ctx(false));
        assert_eq!(sorted(rows), sorted(native.rows), "{sql}");
    }
}

/// One outer row that meets many inner ones: the join makes the pairs of a page
/// or two, not all of them. Each pair warns.
#[test]
fn a_limit_ends_a_join_within_the_matches_of_one_row() {
    const MATCHES: usize = 40_000;
    const PAGE: usize = 4096;
    let mut fixture = Fixture::new();
    let ctx = fixture.ctx(SINGLE, Fixture::memory(false));
    for sql in [
        "CREATE TABLE one (id BIGINT NOT NULL PRIMARY KEY CLUSTERED, k BIGINT)",
        "CREATE TABLE many (id BIGINT NOT NULL PRIMARY KEY CLUSTERED, k BIGINT, KEY ik (k))",
    ] {
        crate::run_create_table_on(sql, &mut fixture.catalog).unwrap();
    }
    let rows: Vec<_> = (0..MATCHES).map(|id| format!("({id},7)")).collect();
    for insert in [
        "INSERT INTO one VALUES (1,7)".to_owned(),
        format!("INSERT INTO many VALUES {}", rows.join(",")),
    ] {
        crate::tiforth_test_store::run_insert_on(&insert, &mut fixture.catalog, &ctx).unwrap();
    }
    for hint in [
        "INL_JOIN(many)",
        "INL_HASH_JOIN(many)",
        "HASH_JOIN_BUILD(many)",
    ] {
        let join = format!("SELECT /*+ {hint} */ many.id FROM one JOIN many ON one.k = many.k AND CONCAT(many.id, 'x', one.id) >= 0");
        let tries = |sql: &str| {
            let ctx = tuned(&fixture, true, 5.0, 1024);
            let warned = ctx.clone();
            let mut executor = fixture.build(sql, &ctx);
            executor.open().unwrap();
            let mut rows = 0;
            loop {
                let mut chunk = executor.new_chunk();
                executor.next(&mut chunk).unwrap();
                if chunk.num_rows() == 0 {
                    break;
                }
                rows += chunk.num_rows();
            }
            executor.close().unwrap();
            drop(executor);
            ctx.statement_memory().finish_statement();
            (rows, warned.warning_count())
        };
        assert_eq!(tries(&join), (MATCHES, MATCHES), "{hint}");
        let (rows, pairs) = tries(&format!("{join} LIMIT 5"));
        assert_eq!(rows, 5, "{hint}");
        assert!(pairs <= 2 * PAGE, "{hint}: {pairs} pairs");
    }
}

/// The MaxOneRow counts over all tasks the run has, which is one where the
/// outer side ends in its first batch.
#[test]
fn a_max_one_row_over_an_index_join_counts_its_rows() {
    let fixture = Fixture::new();
    for hint in ["INL_JOIN(s)", "INL_HASH_JOIN(s)"] {
        // `a` = 1: no row; 5: one; 3: two.
        for (a, error) in [("1", None), ("5", None), ("3", Some("1242"))] {
            for batch in [1.0, 100.0] {
                let sql = format!("SELECT t.a, (SELECT /*+ NO_DECORRELATE(), {hint} */ s.v FROM t t2 JOIN s ON t2.b = s.k WHERE t2.a = t.a) AS x FROM t WHERE t.a = {a}");
                let case = format!("{sql} batch={batch}");
                let tune = Tune {
                    batch,
                    concurrency: 5.0,
                };
                let ctx = || fixture.ctx(tune, Fixture::memory(true));
                let ours = run_in(&fixture, &sql, ctx());
                assert_eq!(ours.joins, 1, "{case}");
                let native = run_in(&fixture, &sql, fixture.ctx(tune, Fixture::memory(false)));
                match error {
                    Some(code) => {
                        for error in [ours.error, native.error] {
                            let error = error.expect("two rows");
                            assert!(error.contains(code), "{case}: {error}");
                        }
                    }
                    None => {
                        assert_eq!((ours.error, native.error), (None, None), "{case}");
                        assert_eq!(ours.rows, native.rows, "{case}");
                        assert_eq!(ours.rows.len(), 1, "{case}");
                        assert!(
                            in_one_segment(&fixture, &sql, &ctx(), "MaxOneRow"),
                            "{case}"
                        );
                    }
                }
            }
        }
    }
}

/// EXPLAIN ANALYZE shows the rows and the Nexts of the native executors. The
/// join hands up what the LIMIT takes, the rows it skips too: a native join that
/// hashes hands up whole chunks.
#[test]
fn explain_analyze_counts_a_join_below_a_limit_as_the_native_one() {
    let fixture = Fixture::new();
    let shown = |sql: &str, on: bool, concurrency: f64, chunk: usize| {
        let ctx = tuned(&fixture, on, concurrency, chunk);
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let tidb_ast::QueryStmt::Select(select) = &*query else {
            panic!("not a SELECT: {sql}")
        };
        let format = crate::ExplainFormat::Brief;
        let lines =
            crate::explain_analyze_select_stmt(select, &fixture.catalog, "test", &ctx, format)
                .unwrap();
        ctx.statement_memory().finish_statement();
        let lines = lines.iter().map(|line| {
            let (name, info) = (text(&line[0]), text(&line[5]));
            let loops = info.split(", ").find(|part| part.starts_with("loops:"));
            let rows: usize = text(&line[2]).parse().unwrap();
            (name, rows, loops.map(str::to_owned))
        });
        // Down to the join: what it reads ahead is its own.
        let mut above = Vec::new();
        for (name, rows, loops) in lines {
            if name.contains("Join") {
                return (above, rows, loops);
            }
            above.push((name, rows, loops));
        }
        panic!("no join: {sql}")
    };
    for hint in ["INL_JOIN(s)", "INL_HASH_JOIN(s)", "HASH_JOIN_BUILD(s)"] {
        let join = format!("SELECT /*+ {hint} */ t.a, s.v FROM t JOIN s ON t.b = s.k");
        for (limit, taken) in [("1", 1), ("3", 3), ("2, 3", 5), ("4, 4", 8), ("1000", 12)] {
            for sql in [
                format!("{join} LIMIT {limit}"),
                format!("SELECT x.a + x.v FROM ({join} LIMIT {limit}) x"),
            ] {
                for (concurrency, chunk) in [(1.0, 1), (1.0, 4), (1.0, 1024), (5.0, 1024)] {
                    let case = format!("{sql} concurrency={concurrency} chunk={chunk}");
                    let [ours, native] =
                        [true, false].map(|on| shown(&sql, on, concurrency, chunk));
                    assert_eq!(ours.0, native.0, "{case}");
                    assert_eq!((ours.1, &ours.2), (taken, &native.2), "{case}");
                    if hint.starts_with("INL_JOIN") {
                        assert_eq!(ours.1, native.1, "{case}");
                    }
                }
            }
        }
    }
}
