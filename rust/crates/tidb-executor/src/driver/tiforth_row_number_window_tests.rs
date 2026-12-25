//! ROW_NUMBER over the ordered TiKV reader (#refine:#36): the shapes the
//! window route now takes, each run with the window switch on against the
//! same statement with every switch off (the native window), and the shapes
//! it still leaves native.
//!
//! Each routed statement must open the window route (`SqlPush` at the
//! Window's plan id) and return the native rows in the native order. Each
//! declined one must open the native window with the switch on and return
//! the same rows. Every statement ends with no statement memory charged.
use super::*;
use tidb_datatype::Datum;

const OFF: &[Route] = &[];
const WINDOW: &[Route] = &[Route::Window];

/// Rows per table: three reader chunks of 32 and a short one, so pages
/// cross partition boundaries.
const ROWS: usize = 100;

/// The kinds a routed ROW_NUMBER passes through: each column of `kinds`
/// with its name, declaration and a value for row `i` (`None`: NULL).
fn kinds() -> Vec<(&'static str, &'static str, fn(usize) -> Option<String>)> {
    fn every(step: usize, at: usize, i: usize, value: String) -> Option<String> {
        (i % step != at).then_some(value)
    }
    vec![
        ("vs", "VARCHAR(16) COLLATE utf8mb4_general_ci", |i| {
            every(
                7,
                3,
                i,
                format!("'{}{}'", ["a", "A", "b", "B "][i % 4], i % 5),
            )
        }),
        ("vb", "VARCHAR(16) COLLATE utf8mb4_bin", |i| {
            every(7, 4, i, format!("'x{}y'", i % 9))
        }),
        ("bl", "BLOB", |i| {
            every(6, 1, i, format!("x'{:02x}00{:02x}'", i, 255 - i))
        }),
        ("bn", "BINARY(4)", |i| {
            every(6, 2, i, format!("x'{:02x}'", i))
        }),
        ("de", "DECIMAL(12,3)", |i| {
            every(5, 1, i, format!("{}.{:03}", i as i64 - 40, (i * 37) % 1000))
        }),
        ("dw", "DECIMAL(65,4)", |i| {
            every(
                5,
                2,
                i,
                format!("{}12345678901234567890.{:04}", i, i % 10000),
            )
        }),
        ("db", "DOUBLE", |i| {
            every(4, 1, i, format!("{}", i as f64 * 0.25 - 7.0))
        }),
        ("fl", "FLOAT", |i| {
            every(4, 2, i, format!("{}", i as f64 * 0.5 - 3.0))
        }),
        ("da", "DATE", |i| {
            every(
                9,
                1,
                i,
                format!("'2026-{:02}-{:02}'", 1 + i % 12, 1 + i % 28),
            )
        }),
        ("dt", "DATETIME(3)", |i| {
            every(
                9,
                2,
                i,
                format!(
                    "'2026-03-{:02} {:02}:{:02}:07.{:03}'",
                    1 + i % 28,
                    i % 24,
                    i % 60,
                    i * 7 % 1000
                ),
            )
        }),
        ("ts", "TIMESTAMP(2)", |i| {
            every(
                9,
                3,
                i,
                format!(
                    "'2026-04-{:02} {:02}:30:00.{:02}'",
                    1 + i % 28,
                    i % 24,
                    i % 100
                ),
            )
        }),
        ("tm", "TIME(1)", |i| {
            every(
                8,
                1,
                i,
                format!(
                    "'{}{:02}:{:02}:{:02}.{}'",
                    if i % 3 == 0 { "-" } else { "" },
                    i % 30,
                    i % 60,
                    i % 59,
                    i % 10
                ),
            )
        }),
        ("yr", "YEAR", |i| {
            every(8, 2, i, format!("{}", 1990 + i % 40))
        }),
        ("bt", "BIT(10)", |i| {
            every(8, 3, i, format!("{}", (i * 13) % 1024))
        }),
        ("en", "ENUM('x','y','z')", |i| {
            every(5, 3, i, format!("'{}'", ["x", "y", "z"][i % 3]))
        }),
        ("st", "SET('p','q','r')", |i| {
            every(5, 4, i, format!("'{}'", ["p", "q,r", "", "p,r"][i % 4]))
        }),
        ("ub", "BIGINT UNSIGNED", |i| {
            every(7, 5, i, format!("{}", u64::MAX - i as u64))
        }),
        ("ui", "INT UNSIGNED", |i| {
            every(7, 6, i, format!("{}", u32::MAX as usize - i))
        }),
        ("ut", "TINYINT UNSIGNED", |i| {
            every(7, 0, i, format!("{}", 200 + i % 56))
        }),
        ("ti", "TINYINT", |i| {
            every(6, 4, i, format!("{}", i as i64 % 128 - 64))
        }),
        ("si", "SMALLINT", |i| {
            every(6, 5, i, format!("{}", i as i64 * 300 - 15000))
        }),
        ("mi", "MEDIUMINT", |i| {
            every(6, 0, i, format!("{}", i as i64 * 80000 - 4000000))
        }),
        ("it", "INT", |i| {
            every(5, 0, i, format!("{}", i as i64 * 20000000 - 1000000000))
        }),
    ]
}

/// `rg` (g, id): BIGINT keys. `rk` (s, d, id): a `_ci` string, a DECIMAL
/// and a BIGINT key, with strings that differ only in case, so a `_ci`
/// partition merges them. `rb`: `rk`'s rows with a `utf8mb4_bin` string,
/// so each spelling is its own partition. `rc` (g, s, id): a BIGINT, then a
/// `_ci` string of `rk`'s spellings, then a BIGINT key. `rp` (g, id): one
/// column of each passthrough kind. `rl` (g, id): JSON, LONGBLOB and
/// LONGTEXT columns, which stay native, and a BIGINT `v`.
fn setup() -> Vec<String> {
    let rg: Vec<_> = (0..ROWS).map(|i| format!("({},{i})", i % 3)).collect();
    let rk: Vec<_> = (0..ROWS)
        .map(|i| {
            format!(
                "('{}',{}.{:02},{i},{})",
                ["a", "A", "b", "B", "c "][i % 5],
                (i / 5) % 4,
                (i * 25) % 100,
                i * 3
            )
        })
        .collect();
    let rc: Vec<_> = (0..ROWS)
        .map(|i| format!("({},'{}',{i})", i % 3, ["b", "A", "a", "B", "c "][i % 5]))
        .collect();
    let kinds = kinds();
    let columns: Vec<_> = kinds
        .iter()
        .map(|(name, ty, _)| format!("{name} {ty} NULL"))
        .collect();
    let rp: Vec<_> = (0..ROWS)
        .map(|i| {
            let values: Vec<_> = kinds
                .iter()
                .map(|(_, _, value)| value(i).unwrap_or_else(|| "NULL".to_owned()))
                .collect();
            format!("({},{i},{})", i % 3, values.join(","))
        })
        .collect();
    let rl: Vec<_> = (0..ROWS)
        .map(|i| {
            let value = |at: usize, value: String| {
                if i % 5 == at {
                    "NULL".to_owned()
                } else {
                    value
                }
            };
            format!(
                "({},{i},{},{},{},{})",
                i % 3,
                value(
                    1,
                    format!("'{{\"k\": {i}, \"a\": [{}, \"s{}\"]}}'", i % 4, i % 3)
                ),
                value(2, format!("x'{:02x}00{:02x}'", i, 255 - i)),
                value(3, format!("'t{}'", i % 7)),
                value(4, format!("{}", i * 3)),
            )
        })
        .collect();
    vec![
        "CREATE TABLE rg (g BIGINT NOT NULL, id BIGINT NOT NULL, PRIMARY KEY (g, id) CLUSTERED)".to_owned(),
        format!("INSERT INTO rg VALUES {}", rg.join(",")),
        "CREATE TABLE rk (s VARCHAR(8) COLLATE utf8mb4_general_ci NOT NULL, d DECIMAL(10,2) NOT NULL, \
         id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (s, d, id) CLUSTERED)"
            .to_owned(),
        format!("INSERT INTO rk VALUES {}", rk.join(",")),
        "CREATE TABLE rb (s VARCHAR(8) COLLATE utf8mb4_bin NOT NULL, d DECIMAL(10,2) NOT NULL, \
         id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (s, d, id) CLUSTERED)"
            .to_owned(),
        format!("INSERT INTO rb VALUES {}", rk.join(",")),
        "CREATE TABLE rc (g BIGINT NOT NULL, s VARCHAR(8) COLLATE utf8mb4_general_ci NOT NULL, \
         id BIGINT NOT NULL, PRIMARY KEY (g, s, id) CLUSTERED)"
            .to_owned(),
        format!("INSERT INTO rc VALUES {}", rc.join(",")),
        format!(
            "CREATE TABLE rp (g BIGINT NOT NULL, id BIGINT NOT NULL, {}, PRIMARY KEY (g, id) CLUSTERED)",
            columns.join(", ")
        ),
        format!("INSERT INTO rp VALUES {}", rp.join(",")),
        "CREATE TABLE rl (g BIGINT NOT NULL, id BIGINT NOT NULL, js JSON NULL, lb LONGBLOB NULL, \
         lt LONGTEXT NULL, v BIGINT NULL, PRIMARY KEY (g, id) CLUSTERED)"
            .to_owned(),
        format!("INSERT INTO rl VALUES {}", rl.join(",")),
    ]
}

struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: tidb_store_driver_txn::cluster_storage_test_util::SharedMemStorage,
}

struct Run {
    rows: Vec<Vec<Datum>>,
    events: Vec<String>,
    /// The Window's plan id.
    window: i32,
}

impl Run {
    /// The window route's opens at the Window.
    fn routed(&self) -> bool {
        let prefix = format!("open_plan {} ", self.window);
        self.events.iter().any(|event| {
            event
                .strip_prefix(&prefix)
                .is_some_and(|kind| kind.ends_with("::SqlPush"))
        })
    }

    /// The native window's opens at the Window.
    fn native(&self) -> bool {
        let prefix = format!("open_plan {} ", self.window);
        self.events.iter().any(|event| {
            event
                .strip_prefix(&prefix)
                .is_some_and(|kind| kind.contains("tidb_executor_windows::"))
        })
    }
}

/// The id of the plan's one Window.
fn window_id(plan: &PhysicalPlan) -> Option<i32> {
    if matches!(plan, PhysicalPlan::Window(_)) {
        return Some(plan.id());
    }
    plan.children().iter().find_map(window_id)
}

impl Fixture {
    fn new() -> Self {
        let mut fixture = Self {
            catalog: tidb_infoschema_perfschema::mock_catalog(),
            store: Default::default(),
        };
        for sql in setup() {
            if sql.starts_with("CREATE") {
                crate::run_create_table_on(&sql, &mut fixture.catalog)
                    .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            } else {
                let ctx = fixture.ctx();
                crate::run_insert_on(&sql, &mut fixture.catalog, &ctx)
                    .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            }
        }
        fixture
    }

    /// One task: no Shuffle above the reader, as `tiforth_route_edge_tests`.
    fn ctx(&self) -> crate::StmtContext {
        use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = 1.0;
        env.session.projection_concurrency = 1.0;
        env.session.shuffle_options.window_concurrency = 1;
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
            .with_txn_store(Box::new(self.store.clone()))
    }

    fn run(&self, sql: &str, grants: &[Route]) -> Run {
        let ctx = self.ctx().with_tiforth_enabled(!grants.is_empty());
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let mut physical = crate::driver::optimize_query_stmt(&query, &self.catalog, "test", &ctx)
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        prepare_execution_plan(&mut physical, &self.catalog, &ctx).unwrap();
        let window = window_id(&physical).unwrap_or_else(|| panic!("{sql}: no Window"));
        let (rows, events) = crate::host_parity::record_events(|| {
            let state = query_build_state_with(&ctx, grants);
            let mut executor = build_root(&physical, &self.catalog, &ctx, state)
                .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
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
                rows.extend((0..chunk.num_rows()).map(|i| chunk.get_row(i).get_datum_row(&types)));
            }
            executor.close().unwrap();
            drop(executor);
            rows
        });
        let memory = ctx.statement_memory();
        memory.finish_statement();
        assert_eq!(
            memory.bytes_consumed(),
            0,
            "{sql}: statement memory after close"
        );
        Run {
            rows,
            events,
            window,
        }
    }

    /// Runs `sql` native and with the window switch on: the same rows, and
    /// the route taken exactly when `routed`. Returns the rows.
    fn compare(&self, case: &str, sql: &str, routed: bool) -> Vec<Vec<Datum>> {
        self.compare_rows(case, sql, routed, ROWS)
    }

    /// [`Self::compare`] of a statement returning `rows` rows.
    fn compare_rows(&self, case: &str, sql: &str, routed: bool, rows: usize) -> Vec<Vec<Datum>> {
        let native = self.run(sql, OFF);
        assert!(
            native.native() && !native.routed(),
            "{case}: switch off: {:#?}",
            native.events
        );
        let on = self.run(sql, WINDOW);
        assert_eq!(on.routed(), routed, "{case}: routed: {:#?}", on.events);
        assert_eq!(on.native(), !routed, "{case}: native: {:#?}", on.events);
        assert_eq!(on.rows.len(), rows, "{case}");
        assert_eq!(
            on.rows, native.rows,
            "{case}: rows differ from the native window"
        );
        on.rows
    }
}

/// The ROW_NUMBER column (the last) of each row.
fn numbers(rows: &[Vec<Datum>]) -> Vec<i64> {
    rows.iter()
        .map(|row| match row.last() {
            Some(Datum::Int(n)) => *n,
            other => panic!("not a row number: {other:?}"),
        })
        .collect()
}

/// The shapes the route took on before #refine:#36 only with an ascending
/// ORDER BY, one partition key and integer inputs; and the `_ci` partition
/// keys that stay native.
#[test]
fn row_number_relaxed_shapes_route_and_match_native() {
    let fixture = Fixture::new();
    for (case, sql, routed) in [
        // The former shape, as the control.
        ("partition_order", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM rg ORDER BY g, id", true),
        // Empty ORDER BY: the reader's (g, id) order numbers each partition.
        ("no_order", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g) AS rn FROM rg ORDER BY g, id", true),
        // DESC, one partition: a descending ordered reader.
        ("desc", "SELECT g, id, ROW_NUMBER() OVER (ORDER BY g DESC, id DESC) AS rn FROM rg ORDER BY g DESC, id DESC", true),
        // Two partition keys: a `_bin` string and a DECIMAL.
        ("two_keys_bin", "SELECT s, d, id, ROW_NUMBER() OVER (PARTITION BY s, d ORDER BY id) AS rn FROM rb ORDER BY s, d, id", true),
        // Non-integer passthrough and ORDER BY columns under a `_bin` key.
        ("mixed_bin", "SELECT s, d, id, v, ROW_NUMBER() OVER (PARTITION BY s ORDER BY d, id) AS rn FROM rb ORDER BY s, d, id", true),
        // A `_ci` ORDER BY key: ROW_NUMBER never compares its ORDER BY
        // keys, so only partition keys keep to binary collations.
        ("ci_order", "SELECT g, s, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY s, id) AS rn FROM rc ORDER BY g, s, id", true),
        // `_ci` partition keys stay native: TiForth compares them slowly
        // (#refine:#36 msg=1180ae03, #bootstrap:#133).
        ("two_keys", "SELECT s, d, id, ROW_NUMBER() OVER (PARTITION BY s, d ORDER BY id) AS rn FROM rk ORDER BY s, d, id", false),
        ("mixed", "SELECT s, d, id, v, ROW_NUMBER() OVER (PARTITION BY s ORDER BY d, id) AS rn FROM rk ORDER BY s, d, id", false),
        ("ci_two_keys", "SELECT g, s, id, ROW_NUMBER() OVER (PARTITION BY g, s ORDER BY id) AS rn FROM rc ORDER BY g, s, id", false),
    ] {
        let rows = fixture.compare(case, sql, routed);
        let numbers = numbers(&rows);
        assert_eq!(numbers.first(), Some(&1), "{case}");
        if case == "desc" {
            assert_eq!(numbers, (1..=ROWS as i64).collect::<Vec<_>>(), "{case}");
        }
    }
    // The `_ci` partitions merge strings that differ only in case: `a`/`A`
    // and `b`/`B` are one partition each, `c ` another (PAD SPACE). The
    // `_bin` ones keep each spelling apart.
    for (case, table, routed, sizes) in [
        ("ci_partitions", "rk", false, vec![40, 40, 20]),
        ("bin_partitions", "rb", true, vec![20; 5]),
    ] {
        let rows = fixture.compare(
            case,
            &format!("SELECT s, ROW_NUMBER() OVER (PARTITION BY s ORDER BY d, id) AS rn FROM {table} ORDER BY s, d, id"),
            routed,
        );
        let mut partitions = std::collections::BTreeMap::new();
        for row in &rows {
            let Datum::String(s) = &row[0] else {
                panic!("not a string: {row:?}")
            };
            let text = String::from_utf8_lossy(s.bytes()).into_owned();
            let key = if routed {
                text
            } else {
                text.trim_end().to_lowercase()
            };
            let size = partitions.entry(key).or_insert(0i64);
            *size += 1;
            assert_eq!(row.last(), Some(&Datum::Int(*size)), "{case}: {row:?}");
        }
        assert_eq!(
            partitions.into_values().collect::<Vec<_>>(),
            sizes,
            "{case}"
        );
    }
}

/// Each passthrough kind converts into the route's input page and back
/// into the chunk (`stamped_input_page`, `write_selection_page`), with
/// NULLs, on pages that cross partitions.
#[test]
fn row_number_passes_every_mapped_kind_through() {
    let fixture = Fixture::new();
    for (name, ty, _) in kinds() {
        let sql = format!(
            "SELECT g, id, {name}, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM rp ORDER BY g, id"
        );
        let rows = fixture.compare(&format!("{name} {ty}"), &sql, true);
        assert!(
            rows.iter().any(|row| row[2] == Datum::Null),
            "{name}: no NULL"
        );
        assert!(
            rows.iter().any(|row| row[2] != Datum::Null),
            "{name}: no value"
        );
    }
    // All of them in one page, with the ORDER BY key among them.
    let names: Vec<_> = kinds().iter().map(|(name, _, _)| *name).collect();
    let sql = format!(
        "SELECT g, id, {}, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id DESC) AS rn FROM rp ORDER BY g, id",
        names.join(", ")
    );
    // PARTITION BY g ORDER BY id DESC needs a Sort (mixed directions).
    fixture.compare("every_kind_over_sort", &sql, false);
    let sql = format!(
        "SELECT g, id, {}, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM rp ORDER BY g, id",
        names.join(", ")
    );
    fixture.compare("every_kind", &sql, true);
}

/// The shapes that stay native with the window switch on.
#[test]
fn row_number_declined_shapes_stay_native() {
    let fixture = Fixture::new();
    for (case, sql) in [
        // No ordered reader: `supports_source` admits an unordered reader
        // for an unkeyed JSON_ARRAYAGG only.
        ("over_empty", "SELECT g, id, ROW_NUMBER() OVER () AS rn FROM rg ORDER BY g, id"),
        // Mixed directions: the reader cannot deliver (g ASC, id DESC), so a
        // Sort feeds the window.
        ("partition_desc", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id DESC) AS rn FROM rg ORDER BY g, id"),
        // Expression keys are projected below the window, which then reads
        // a Projection or a Sort, not the ordered reader.
        ("expression_partition", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g + 1 ORDER BY id) AS rn FROM rg ORDER BY g, id"),
        ("expression_order", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id * 2) AS rn FROM rg ORDER BY g, id"),
    ] {
        fixture.compare(case, sql, false);
    }
}

/// The default JSON, LONGBLOB and LONGTEXT width maps to the same
/// unspecified wire length as in Go. Each column passes through the window.
#[test]
fn row_number_long_columns_route_and_match_native() {
    let fixture = Fixture::new();
    for name in ["js", "lb", "lt"] {
        let sql = format!(
            "SELECT g, id, {name}, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM rl ORDER BY g, id"
        );
        let rows = fixture.compare(name, &sql, true);
        assert!(
            rows.iter().any(|row| row[2] == Datum::Null),
            "{name}: no NULL"
        );
        assert!(
            rows.iter().any(|row| row[2] != Datum::Null),
            "{name}: no value"
        );
    }
    fixture.compare(
        "without_long_columns",
        "SELECT g, id, v, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM rl ORDER BY g, id",
        true,
    );
}

/// The columns a routed window does not read pass around TiForth (Joe
/// 9d19e00e) and are copied beside its result row for row: over pages of 32
/// rows whose partitions span pages, with NULLs; for JSON_ARRAYAGG, whose
/// output pages are cut apart from its input pages; and under a LIMIT,
/// where the run closes with kept pages unreturned. Each matches the native
/// window and ends with no statement memory charged (`Fixture::run`).
#[test]
fn passthrough_columns_bypass_tiforth_and_match_native() {
    let fixture = Fixture::new();
    let every: Vec<_> = kinds().iter().map(|(name, _, _)| *name).collect();
    let every = every.join(", ");
    for (case, sql, rows) in [
        (
            "row_number_passthrough",
            format!("SELECT g, id, {every}, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM rp ORDER BY g, id"),
            ROWS,
        ),
        (
            // The kept columns sit between the window's (`g`, `id`, `it`).
            "json_arrayagg_passthrough",
            "SELECT g, id, db, vs, dt, en, JSON_ARRAYAGG(it) OVER (PARTITION BY g ORDER BY id ROWS BETWEEN 1 FOLLOWING AND 24 FOLLOWING) AS j FROM rp ORDER BY g, id".to_owned(),
            ROWS,
        ),
        (
            "row_number_limit",
            format!("SELECT g, id, {every}, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM rp ORDER BY g, id LIMIT 45"),
            45,
        ),
        (
            "row_number_page_limit",
            "SELECT g, id, db, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM rp ORDER BY g, id LIMIT 32".to_owned(),
            32,
        ),
        (
            "json_arrayagg_limit",
            "SELECT g, id, db, JSON_ARRAYAGG(it) OVER (PARTITION BY g ORDER BY id ROWS BETWEEN 1 FOLLOWING AND 24 FOLLOWING) AS j FROM rp ORDER BY g, id LIMIT 50".to_owned(),
            50,
        ),
    ] {
        fixture.compare_rows(case, &sql, true, rows);
    }
}
