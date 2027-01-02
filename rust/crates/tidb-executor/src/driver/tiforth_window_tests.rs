//! A Window in TiForth against the native WindowExec, over the tables of the
//! Sort's tests: the same rows in the same order, warnings and errors, and no
//! statement memory left.
use super::tiforth_sort::tests::{memory, Fixture, Run, COLUMNS, ROWS};

/// The rows of `sql` in both, with `windows` opens of a TiForth Window.
fn compare(fixture: &Fixture, sql: &str, windows: usize) -> (Vec<String>, Run) {
    let (rows, run) = fixture.compare(sql);
    let opened = run.opens("TiForth SQL Window opened");
    assert_eq!(opened, windows, "{sql}: {:#?}", run.events);
    (rows, run)
}

/// The rows of `sql`, whose RANGE frame has the BIT key `bt`, are the native
/// ones of the key `bt + 0`.
fn compare_bits(fixture: &Fixture, sql: &str) {
    let integer = sql.replace("ORDER BY bt", "ORDER BY bt + 0");
    let native = fixture.run(&integer, false, memory(1 << 30));
    let tiforth = fixture.run(sql, true, memory(1 << 30));
    assert!(native.rows.is_ok(), "{integer}");
    assert_eq!(tiforth.rows, native.rows, "{sql}");
    let opened = tiforth.opens("TiForth SQL Window opened");
    assert!(opened > 0, "{sql}: {:#?}", tiforth.events);
}

/// Every function over a frame that moves, one that grows and none.
#[test]
fn every_function_matches_native() {
    let fixture = Fixture::new();
    for call in [
        "ROW_NUMBER()",
        "RANK()",
        "DENSE_RANK()",
        "PERCENT_RANK()",
        "CUME_DIST()",
        "NTILE(7)",
        "NTILE(NULL)",
        "LEAD(s)",
        "LEAD(n, 3, 1)",
        "LEAD(n, 3, n * 2)",
        "LAG(n * 2, 3, n)",
        "LAG(i, 3, n)",
        "LAG(i, 3, 1.5)",
        "LAG(j, 2)",
        "LAG(i, 0, 5)",
        "LAG(1, 1, n)",
        "LEAD(1, 1, 2.50)",
        "LAG(n, 2, 1.23456)",
        "LAG(CAST(s AS BINARY(9)), 1, CAST('c' AS BINARY(3)))",
        "LAG(dt, 1, '2020-01-01')",
        "FIRST_VALUE(s)",
        "LAST_VALUE(e)",
        "NTH_VALUE(n, 4)",
        "COUNT(*)",
        "COUNT(s)",
        "COUNT(NULL)",
        "SUM(n)",
        "SUM(d)",
        "AVG(n)",
        "AVG(i)",
        "MAX(c)",
        "MIN(dt)",
        "MAX(n)",
        "MAX(j)",
        "MIN(j)",
        "BIT_AND(i)",
        "BIT_OR(i)",
        "BIT_XOR(u)",
        "JSON_ARRAYAGG(s)",
        "JSON_ARRAYAGG(n)",
        "JSON_ARRAYAGG(n / 3)",
        "JSON_OBJECTAGG(id, n)",
        "SUM(1)",
    ] {
        for frame in [
            "ORDER BY id",
            "PARTITION BY y ORDER BY id",
            "PARTITION BY y",
            "PARTITION BY y ORDER BY id ROWS BETWEEN 3 PRECEDING AND 5 FOLLOWING",
            "PARTITION BY y ORDER BY id ROWS BETWEEN 2 FOLLOWING AND 40 FOLLOWING",
        ] {
            let sql = format!("SELECT id, n, {call} OVER ({frame}) AS w FROM t");
            let native = [
                // The value or the default needs a cast from one DECIMAL type
                // to another, which TiForth has not.
                "LEAD(n, 3, n * 2)",
                "LAG(n * 2, 3, n)",
                "LAG(i, 3, n)",
                "LAG(i, 3, 1.5)",
                // Go declares the text of an ENUM, and TiForth hands up its
                // cell.
                "LAST_VALUE(e)",
                // The column would be cast to five fraction digits.
                "LAG(n, 2, 1.23456)",
                // It reads no computed DECIMAL.
                "JSON_ARRAYAGG(n / 3)",
            ];
            let windows = usize::from(!native.contains(&call));
            let (rows, _) = compare(&fixture, &sql, windows);
            assert_eq!(rows.len(), ROWS, "{sql}");
        }
    }
}

/// Each type as a partition key, an order key and a column that only comes
/// along.
#[test]
fn every_key_type_matches_native() {
    let fixture = Fixture::new();
    for (name, _) in COLUMNS {
        // Go plans RANK, which has no frame, and COUNT as two Windows. COUNT's
        // RANGE frame compares an ENUM or a SET key by its text, which TiForth
        // does not.
        let ordered = match *name {
            "e" | "st" => 1,
            _ => 2,
        };
        for (over, windows) in [
            (format!("PARTITION BY {name} ORDER BY id"), 2),
            (format!("PARTITION BY y ORDER BY {name}"), ordered),
            (format!("PARTITION BY y ORDER BY {name} DESC"), ordered),
        ] {
            let sql = format!(
                "SELECT *, RANK() OVER w AS r, COUNT({name}) OVER w AS c FROM t WINDOW w AS ({over})"
            );
            if *name == "bt" && over.contains("ORDER BY bt") {
                compare_bits(&fixture, &sql);
                continue;
            }
            let (rows, _) = compare(&fixture, &sql, windows);
            assert_eq!(rows.len(), ROWS, "{sql}");
        }
    }
}

/// `[0]` and `[-0]`, and `1` and `1.0`, are equal keys wherever a chunk ends
/// and on however many tasks. Natively they are only inside a chunk, which the
/// rows here do not fill.
#[test]
fn json_and_vector_keys_compare_by_value() {
    let mut fixture = Fixture::new();
    fixture.create("CREATE TABLE k (id BIGINT, v VECTOR, j JSON)");
    let rows = |ids: std::ops::Range<usize>| -> Vec<String> {
        ids.map(|id| {
            let vector = ["NULL", "'[0]'", "'[-0]'", "'[1]'", "'[-0,1]'", "'[0,1]'"][id % 6];
            let json = ["NULL", "'1'", "'1.0'", "'2'", "'[1]'", "'[1.0]'"][id % 6];
            format!("({id}, {vector}, {json})")
        })
        .collect()
    };
    let calls = "COUNT(*) OVER w AS c, ROW_NUMBER() OVER w AS n, RANK() OVER w AS r";
    let sql = |over: &str| format!("SELECT id, {calls} FROM k WINDOW w AS ({over})");
    fixture.insert(&format!("INSERT INTO k VALUES {}", rows(0..30).join(", ")));
    for key in ["v", "j"] {
        for over in [
            format!("PARTITION BY {key} ORDER BY id"),
            format!("PARTITION BY id % 2 ORDER BY {key}"),
            format!("ORDER BY {key} DESC"),
        ] {
            let (rows, run) = fixture.compare(&sql(&over));
            assert!(run.opens("TiForth SQL Window opened") > 0, "{over}");
            assert_eq!(rows.len(), 30, "{over}");
        }
    }
    fixture.insert(&format!(
        "INSERT INTO k VALUES {}",
        rows(30..600).join(", ")
    ));
    for key in ["v", "j"] {
        let sql = format!("SELECT id, COUNT(*) OVER (PARTITION BY {key}) AS c FROM k");
        for shuffle in [1, 4] {
            fixture.shuffle = shuffle;
            let run = fixture.run(&sql, true, memory(1 << 30));
            let mut rows = run.rows.unwrap();
            rows.sort();
            let expected = (0..600).map(|id| {
                let count = if matches!(id % 6, 0 | 3) { 100 } else { 200 };
                format!("Int({id}) Int({count})")
            });
            let mut expected: Vec<_> = expected.collect();
            expected.sort();
            assert_eq!(rows, expected, "{key} {shuffle}");
        }
    }
}

#[test]
fn a_range_frame_matches_native() {
    let fixture = Fixture::new();
    for (key, edge) in [
        ("i", "5"),
        ("d", "2.5"),
        ("n", "7.25"),
        ("dt", "INTERVAL 40 DAY"),
        ("dd", "INTERVAL 1 YEAR"),
    ] {
        for direction in ["", " DESC"] {
            for (start, end) in [
                (format!("{edge} PRECEDING"), format!("{edge} FOLLOWING")),
                ("UNBOUNDED PRECEDING".to_owned(), "CURRENT ROW".to_owned()),
                ("CURRENT ROW".to_owned(), format!("{edge} FOLLOWING")),
                (
                    format!("{edge} FOLLOWING"),
                    "UNBOUNDED FOLLOWING".to_owned(),
                ),
            ] {
                let sql = format!(
                    "SELECT id, COUNT(*) OVER w AS c, SUM(n) OVER w AS s FROM t WINDOW w AS \
                     (PARTITION BY e ORDER BY {key}{direction} RANGE BETWEEN {start} AND {end})"
                );
                // TiForth has no DATE_ADD, which such an offset is.
                let native = [&start, &end].iter().any(|edge| edge.contains("INTERVAL"));
                compare(&fixture, &sql, usize::from(!native));
            }
        }
    }
}

/// The bound of a BIT key is an integer, and never below zero. Go compares such
/// keys as integers, and the native Window here as text: its answer is that of
/// the integer key.
#[test]
fn a_range_frame_over_bits_matches_native() {
    let fixture = Fixture::new();
    for over in [
        "ORDER BY bt RANGE BETWEEN CURRENT ROW AND 5 FOLLOWING",
        "PARTITION BY e ORDER BY bt RANGE BETWEEN 5 FOLLOWING AND UNBOUNDED FOLLOWING",
        "ORDER BY bt DESC RANGE BETWEEN 300 PRECEDING AND CURRENT ROW",
    ] {
        let sql = format!("SELECT id, bt, COUNT(*) OVER ({over}) AS c FROM t");
        compare_bits(&fixture, &sql);
    }
    let sql = "SELECT COUNT(*) OVER (ORDER BY bt RANGE BETWEEN 5000 PRECEDING AND CURRENT ROW) \
               FROM t";
    let [native, tiforth] = [false, true].map(|on| fixture.run(sql, on, memory(1 << 30)));
    assert!(native.rows.is_err());
    assert_eq!(tiforth.rows, native.rows);
    assert_eq!(tiforth.opens("TiForth SQL Window opened"), 1);
}

/// JSON merged with a string is a string 4294967295 bytes wide. The Window
/// needs JSON as text, which TiForth does not have; what is above it runs.
#[test]
fn a_string_of_any_width_is_an_input() {
    let fixture = Fixture::new();
    let sql = "SELECT id + 1, x FROM (SELECT id, LEAD(j, 1, s) OVER (ORDER BY id) AS x FROM t) w";
    let (rows, run) = fixture.compare(sql);
    assert_eq!(rows.len(), ROWS);
    let projections = run.opens("TiForth experimental SQL Projection opened");
    assert_eq!(projections, 1, "{:#?}", run.events);
}

/// A TopN derived below the Window reads a column that the Window's own schema
/// leaves out. The embedded store's Limit knows no partitions, so all rows are
/// in one.
#[test]
fn a_window_hands_up_the_columns_of_its_schema() {
    let mut fixture = Fixture::new();
    fixture.derive_topn = true;
    fixture.create("CREATE TABLE c (a INT, b INT, d INT, PRIMARY KEY (b, a))");
    let rows: Vec<_> = (0..200).map(|n| format!("({n}, 1, {})", n % 5)).collect();
    fixture.insert(&format!("INSERT INTO c VALUES {}", rows.join(", ")));
    for (columns, over) in [
        ("n", "PARTITION BY b"),
        ("n", "PARTITION BY b ORDER BY a"),
        ("n, a", "PARTITION BY b"),
        ("d, n + 1, a", "PARTITION BY b"),
    ] {
        let sql = format!(
            "SELECT {columns} FROM (SELECT ROW_NUMBER() OVER ({over}) AS n, a, d FROM c \
             WHERE a >= 2) w WHERE n <= 3 ORDER BY n"
        );
        let (rows, _) = compare(&fixture, &sql, 1);
        assert_eq!(rows.len(), 3);
    }
}

/// Shapes in which a Window is a stage between other members of its segment.
#[test]
fn a_window_chains_with_the_members_around_it() {
    let mut fixture = Fixture::new();
    for workers in [1, 4] {
        fixture.workers = workers;
        for (sql, windows) in [
            // Over a Sort over a Projection, and below a Projection.
            ("SELECT id, w + 1, m FROM (SELECT id, n * 2 AS m, SUM(n * 2) OVER (PARTITION BY y ORDER BY id) AS w FROM t) x", 1),
            // Below a Sort and a TopN.
            ("SELECT id, SUM(n) OVER (PARTITION BY y ORDER BY id) AS w FROM t ORDER BY w, id", 1),
            ("SELECT id, AVG(n) OVER (PARTITION BY y ORDER BY id) AS w FROM t ORDER BY w, id LIMIT 9, 80", 1),
            // Below a Selection and a Limit.
            ("SELECT id, w FROM (SELECT id, RANK() OVER (PARTITION BY y ORDER BY e) AS w FROM t) x WHERE w < 4", 1),
            ("SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS w FROM t LIMIT 40", 1),
            // Over a HashAgg.
            ("SELECT /*+ HASH_AGG() */ y, SUM(n), RANK() OVER (ORDER BY SUM(n), y) AS w FROM t GROUP BY y", 1),
            // Below aggregates.
            ("SELECT /*+ HASH_AGG() */ w, COUNT(*), SUM(m) FROM (SELECT n AS m, NTILE(5) OVER (ORDER BY id) AS w FROM t) x GROUP BY w ORDER BY w", 1),
            ("SELECT /*+ STREAM_AGG() */ w, COUNT(*), SUM(m) FROM (SELECT n AS m, NTILE(5) OVER (ORDER BY id) AS w FROM t) x GROUP BY w", 1),
            // One over another.
            ("SELECT id, RANK() OVER (PARTITION BY y ORDER BY id) AS a, SUM(n) OVER (PARTITION BY e ORDER BY id) AS b FROM t", 2),
            // No row.
            ("SELECT id, SUM(n) OVER (PARTITION BY y ORDER BY id) AS w FROM t WHERE id < 0", 1),
        ] {
            compare(&fixture, sql, windows);
        }
    }
}

/// Over a HashAgg whose result comes on several tasks, of which each has some
/// of the rows.
#[test]
fn a_window_reads_every_task_of_the_hash_agg_below_it() {
    let mut fixture = Fixture::new();
    fixture.hash_agg = 4;
    let sql = "SELECT y, k, COUNT(*) OVER () AS c, SUM(k) OVER () AS s FROM \
               (SELECT /*+ HASH_AGG() */ y, COUNT(*) AS k FROM t GROUP BY y) x";
    let sorted = |on| {
        let mut rows = fixture.run(sql, on, memory(1 << 30)).rows.unwrap();
        rows.sort();
        rows
    };
    let native = sorted(false);
    assert!(native.len() > 4, "{native:?}");
    assert_eq!(sorted(true), native);
}

/// Members that hand up their input's cells are segments of their own, so
/// each reads only its keys and arguments. One with a Projection above is a
/// stage of its segment.
#[test]
fn members_that_keep_rows_do_not_chain() {
    let fixture = Fixture::new();
    let cuts = |sql: &str| {
        let run = || fixture.run(sql, true, memory(1 << 30));
        let (run, routes) = super::tiforth_routes::capture::rows(run);
        let native = fixture.run(sql, false, memory(1 << 30));
        assert_eq!(run.rows, native.rows, "{sql}");
        let keeps = |operator: &str| matches!(operator, "Sort" | "TopN" | "Window" | "Limit");
        let mut cuts = Vec::new();
        for row in routes.iter().filter(|row| keeps(&row.operator)) {
            assert_eq!(row.engine, "tiforth", "{sql}: {routes:?}");
            cuts.push((row.operator.clone(), row.segment_cut.clone()));
        }
        cuts.sort();
        cuts
    };
    let cut =
        |operator: &str, cut: Option<&'static str>| (operator.to_owned(), cut.map(Into::into));
    let over_a_sort = "SELECT *, RANK() OVER (PARTITION BY y ORDER BY e, id) AS r FROM t";
    let rows = Some("segment.chain_rows");
    assert_eq!(cuts(over_a_sort), [cut("Sort", None), cut("Window", rows)],);
    assert_eq!(
        cuts(&format!("{over_a_sort} ORDER BY r, id LIMIT 7, 90")),
        [cut("Sort", None), cut("TopN", rows), cut("Window", rows)],
    );
    assert_eq!(
        cuts(&format!("{over_a_sort} LIMIT 7, 90")),
        [cut("Limit", rows), cut("Sort", None), cut("Window", rows)],
    );
    let below = "SELECT id, r + 1 FROM (SELECT id, RANK() OVER (ORDER BY id) AS r FROM t) x";
    assert_eq!(cuts(below), [cut("Sort", None), cut("Window", None)]);
}

/// Once for each outer row.
#[test]
fn a_window_opened_again_matches_native() {
    let fixture = Fixture::new();
    let sql = "SELECT /*+ NO_DECORRELATE() */ k, (SELECT SUM(w) FROM (SELECT ROW_NUMBER() OVER \
               (ORDER BY i, id) AS w FROM t WHERE id % o.k = 0) x) FROM o";
    let (rows, run) = fixture.compare(sql);
    assert_eq!(rows.len(), 3);
    assert!(
        run.opens("TiForth SQL Window opened") >= 1,
        "{:#?}",
        run.events
    );
}

/// A computed bound that overflows fails the statement as native does.
#[test]
fn a_failing_bound_fails_as_native() {
    let fixture = Fixture::new();
    // Every `u` is at most 100 below the greatest BIGINT UNSIGNED.
    let sql = "SELECT id, COUNT(*) OVER (ORDER BY u RANGE BETWEEN 5 PRECEDING AND \
               200 FOLLOWING) AS c FROM t";
    let native = fixture.run(sql, false, memory(1 << 30));
    let tiforth = fixture.run(sql, true, memory(1 << 30));
    assert!(native.rows.is_err(), "{:?}", native.rows);
    assert_eq!(tiforth.rows, native.rows);
    assert_eq!((native.after_close, tiforth.after_close), (0, 0));
}

/// Every error an aggregate or a window ends a statement with, as Go TiDB's
/// at 455ad14a. The cases are those of TiForth's `tests/aggregate/errors`,
/// where Go recorded them, in each form that has one.
#[test]
fn aggregates_and_windows_fail_as_go() {
    let mut fixture = Fixture::new();
    fixture.create(
        "CREATE TABLE e (id BIGINT PRIMARY KEY, i BIGINT, u BIGINT UNSIGNED, f DOUBLE, \
         k LONGTEXT, b VARBINARY(8), j JSON, m ENUM('a','b'), d DECIMAL(65,0), \
         v VECTOR(2))",
    );
    fixture.insert(&format!(
        "INSERT INTO e VALUES \
         (1, 9223372036854775807, 18446744073709551615, 1.7976931348623157e308, 'k', 'k', '1', 'b', {}, '[1, 2.5]'), \
         (2, 1, 1, 1, NULL, 'k', '1', 'b', 1, NULL), \
         (3, 0, 0, 0, '{}', 'k', '{}{}', 'b', 0, NULL)",
        "9".repeat(45),
        "k".repeat(65536),
        "[".repeat(101),
        "]".repeat(101),
    ));
    let aggregate: &[&str] = &["HASH_AGG", "STREAM_AGG"];
    let either: &[&str] = &["HASH_AGG", "STREAM_AGG", "WINDOW"];
    let value = "8067: JSON_OBJECTAGG: unsupported second argument type b";
    let vector = "8067: JSON_OBJECTAGG: unsupported second argument type [1,2.5]";
    let depth = "3157: The JSON document exceeds the maximum depth.";
    let length = "8129: TiDB does not yet support JSON objects with the key length >= 65536";
    let mut statements = Vec::new();
    for (forms, call, rows, expected) in [
        (
            aggregate,
            "SUM_INT(i)",
            "id <= 2",
            "1690: BIGINT value is out of range in '(9223372036854775807, 1)'",
        ),
        (
            aggregate,
            "SUM_INT(u)",
            "id <= 2",
            "1690: BIGINT UNSIGNED value is out of range in '(18446744073709551615, 1)'",
        ),
        (either, "JSON_ARRAYAGG(m)", "id = 1", value),
        (either, "JSON_ARRAYAGG(v)", "id = 1", vector),
        (either, "JSON_OBJECTAGG(id, v)", "id = 1", vector),
        (either, "JSON_ARRAYAGG(j)", "id = 3", depth),
        (either, "JSON_OBJECTAGG(id, m)", "id = 1", value),
        (either, "JSON_OBJECTAGG(id, j)", "id = 3", depth),
        (
            either,
            "JSON_OBJECTAGG(k, id)",
            "id = 2",
            "3158: JSON documents may not contain NULL member names.",
        ),
        (
            either,
            "JSON_OBJECTAGG(b, id)",
            "id = 1",
            "3144: Cannot create a JSON value from a string with CHARACTER SET 'binary'.",
        ),
        (either, "JSON_OBJECTAGG(k, id)", "id = 3", length),
    ] {
        for form in forms {
            let sql = match *form {
                "WINDOW" => format!("SELECT {call} OVER () FROM e WHERE {rows}"),
                hint => format!(
                    "SELECT /*+ {hint}() */ {call} FROM (SELECT * FROM e WHERE {rows} ORDER BY id LIMIT 5) t"
                ),
            };
            statements.push((sql, expected));
        }
    }
    // A Window that is a segment of its own.
    for (call, expected) in [
        ("JSON_ARRAYAGG(m)", value),
        ("JSON_OBJECTAGG(id, v)", vector),
    ] {
        statements.push((format!("SELECT id, {call} OVER () FROM e"), expected));
    }
    let nines = "9".repeat(36);
    let cut = "1265: Data truncated for column '%s' at row %d";
    for (order, expected) in [
        (
            "i RANGE BETWEEN CURRENT ROW AND 1 FOLLOWING".to_owned(),
            "1690: BIGINT value is out of range in '(test.e.i + 1)'",
        ),
        (
            "u RANGE BETWEEN CURRENT ROW AND 1 FOLLOWING".to_owned(),
            "1690: BIGINT UNSIGNED value is out of range in '(test.e.u + 1)'",
        ),
        (
            "f RANGE BETWEEN CURRENT ROW AND 1.7976931348623157e308 FOLLOWING".to_owned(),
            "1690: DOUBLE value is out of range in '(test.e.f + 1.7976931348623157e+308)'",
        ),
        (
            format!("d * {nines} RANGE BETWEEN CURRENT ROW AND 1 FOLLOWING"),
            "1690: DECIMAL value is out of range in '(Column#13 + 1)'",
        ),
        (
            format!("d * {nines} RANGE BETWEEN 0.5 PRECEDING AND CURRENT ROW"),
            cut,
        ),
    ] {
        statements.push((
            format!("SELECT COUNT(*) OVER (ORDER BY {order}) FROM e WHERE id = 1"),
            expected,
        ));
    }
    for (sql, expected) in &statements {
        let native = fixture.run(sql, false, memory(1 << 30));
        let tiforth = fixture.run(sql, true, memory(1 << 30));
        assert_eq!(tiforth.rows, Err((*expected).to_owned()), "{sql}");
        assert_eq!(native.rows, tiforth.rows, "{sql}");
        let opened =
            tiforth.opens("TiForth SQL Window opened") + tiforth.opens("TiForth experimental SQL ");
        assert!(opened > 0, "{sql}: {:#?}", tiforth.events);
        // A native StreamAgg leaves some of the statement's memory behind.
        assert_eq!(tiforth.after_close, 0, "{sql}");
    }
}

/// Go merges a YEAR and a TINYINT into a TINYINT, whose chunks still hold the
/// YEAR.
#[test]
fn a_year_merged_with_a_tinyint_matches_native() {
    let mut fixture = Fixture::new();
    fixture.create("CREATE TABLE y (id BIGINT, y YEAR, t TINYINT, u TINYINT UNSIGNED)");
    fixture.insert(
        "INSERT INTO y VALUES (1, 2024, -1, 255), (2, 1901, 1, 0), (3, NULL, 2, 7), \
         (4, 2155, NULL, NULL), (5, 2024, -128, 255)",
    );
    for other in ["t", "u"] {
        let union = format!("(SELECT y v FROM y UNION ALL SELECT {other} FROM y) x");
        for sql in [
            format!("SELECT id, IFNULL(y, {other}) v FROM y ORDER BY v, id"),
            format!("SELECT id, IFNULL({other}, y) v FROM y ORDER BY v DESC, id"),
            format!("SELECT * FROM {union} ORDER BY v"),
            format!("SELECT v, COUNT(*), MAX(v), SUM(v) FROM {union} GROUP BY v ORDER BY v"),
            format!("SELECT MIN(v), MAX(v), BIT_OR(v), COUNT(DISTINCT v) FROM {union}"),
            format!("SELECT v + 1, v > 200 FROM {union} WHERE v > 100"),
            format!("SELECT * FROM {union} JOIN y ON x.v = y.y ORDER BY v, id"),
            format!("SELECT v, RANK() OVER (ORDER BY v) FROM {union}"),
            format!("SELECT v, SUM(v) OVER (PARTITION BY v) FROM {union}"),
            format!("SELECT id, LAG(y, 1, {other}) OVER (ORDER BY id) FROM y"),
            format!("SELECT id, LEAD({other}, 2, y) OVER (ORDER BY id) FROM y"),
        ] {
            fixture.compare(&sql);
        }
    }
}

/// Go hands up the value of a LEAD or LAG and a column that is its default in
/// their own form, and converts a constant default to the result's type.
#[test]
fn the_arguments_of_a_window_keep_their_form() {
    let mut fixture = Fixture::new();
    fixture.create(
        "CREATE TABLE f (id BIGINT, i INT, c CHAR(5), b BINARY(4), n DECIMAL(20,4),
         dt DATETIME(2), dd DATE, y YEAR, u BIGINT UNSIGNED, r FLOAT)",
    );
    fixture.insert(
        "INSERT INTO f VALUES (1, 7, 'a', 'b', 1.5, '2020-01-02 03:04:05.67', '2021-02-03',
          2001, 18446744073709551615, 1.1),
         (2, 8, 'cc', 'dd', 2, '1999-12-31 23:59:59', '2000-01-01', 2002, 2, 2.5),
         (3, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)",
    );
    for (call, windows) in [
        ("LAG(i, 1, c)", 1),
        ("LEAD(c, 1, i)", 1),
        ("LAG(c, 1, 'zz')", 1),
        ("LAG('z', 1, b)", 1),
        ("LAG(b, 1, 'z')", 1),
        ("LAG(b, 1, CAST('z' AS BINARY(2)))", 1),
        ("LAG(CAST(c AS BINARY(2)), 1, b)", 1),
        ("LAG(1, 1, n)", 1),
        ("LAG(n, 1, 1)", 1),
        ("LAG(n * 2, 1, 1.23)", 1),
        ("LAG(1, 1, 1.23456)", 1),
        ("LAG(-1.5, 1, 2)", 1),
        ("LAG(1.5, 1, n / 3)", 1),
        // TiForth has no cast from a DECIMAL to another one.
        ("LAG(n, 1, 1.23456)", 0),
        ("LAG(1.25, 1, 2.500)", 1),
        ("LEAD(NULL, 1, n)", 1),
        ("LEAD(1, 1, n * 2)", 1),
        ("LEAD(DATE '2020-02-02', 1, dt)", 1),
        (
            "LAG(DATE '2020-02-02', 1, TIMESTAMP '2020-02-02 01:02:03.4567')",
            1,
        ),
        ("LAG(TIMESTAMP '2020-02-02 01:02:03', 1, dt)", 1),
        ("LAG(dt, 1, DATE '2020-02-02')", 1),
        // The result is not NOT NULL as the default is. TiForth has no cast from
        // a TIME to a DATETIME, which reads the clock.
        ("LEAD(dt, 1, TIME '01:02:03')", 0),
        ("LAG(dd, 1, TIME '01:02:03.45')", 0),
        // Two of one integer type make one that is wider to display.
        ("LAG(y, 1, y)", 1),
        ("LAG(u, 1, u)", 1),
        // Neither argument is NULL, and the result is UNSIGNED all the same.
        ("LEAD(18446744073709551615, 1, 18446744073709551615)", 1),
        ("LAG(CAST(1 AS UNSIGNED), 1, CAST(1 AS UNSIGNED))", 1),
        // A FLOAT constant is a double, which its result column narrows.
        ("LAG(CAST(1.1 AS FLOAT), 1, r)", 1),
        ("LEAD(r, 1, CAST(1.1 AS FLOAT))", 1),
        ("FIRST_VALUE(CAST(1.1 AS FLOAT))", 1),
        ("MIN(CAST(1.1 AS FLOAT))", 1),
        ("SUM(CAST(1.1 AS FLOAT))", 1),
        ("SUM(r)", 1),
        ("AVG(r)", 1),
        ("STDDEV_POP(r)", 1),
        // An argument that is never NULL.
        ("JSON_OBJECTAGG(id, 1)", 1),
        ("JSON_OBJECTAGG('k', id)", 1),
    ] {
        let sql = format!("SELECT id, {call} OVER (ORDER BY id) FROM f");
        compare(&fixture, &sql, windows);
    }
    // Go drops the UNSIGNED of the result of two arguments that are never NULL
    // where the name is in lowercase. An INT result still hands up 4000000000,
    // which no INT holds, and so does what reads it.
    fixture
        .create("CREATE TABLE g (id BIGINT, i INT UNSIGNED NOT NULL, u BIGINT UNSIGNED NOT NULL)");
    fixture.insert("INSERT INTO g VALUES (1, 4000000000, 18446744073709551615), (2, 3, 4)");
    for (call, windows) in [
        ("lag(i, 1, i)", 1),
        ("LAG(i, 1, i)", 1),
        ("lag(u, 1, u)", 1),
        ("LAG(u, 1, u)", 1),
    ] {
        let sql = format!("SELECT id, {call} OVER (ORDER BY id) x FROM g");
        compare(&fixture, &sql, windows);
        let sql = format!("SELECT MAX(x), SUM(x / 2), COUNT(IF(id = 1, x, id)) FROM ({sql}) d");
        compare(&fixture, &sql, windows);
    }
}
