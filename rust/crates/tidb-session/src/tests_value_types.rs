// Copyright 2026 PingCAP, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! A value of every type on TiForth, as a literal, a parameter, a deferred
//! constant, a column of an outer row and a stored column (#refine:#205).
//! Each test runs again in a process with TiForth off, on the same rows.

use crate::tests_support::{
    assert_tiforth_route, cell_text, execute_binary_values, prepare_binary, ran_natively, row_text,
};
use crate::{Session, StmtOutput};
use tidb_executor::driver::{capture_routes, CapturedRoute};
use tidb_param::PreparedValue;

/// The columns of [`fixture`]'s `v`, in order.
const COLUMNS: &[(&str, &str, &str)] = &[
    ("ti", "TINYINT", "-7"),
    ("bu", "BIGINT UNSIGNED", "18446744073709551615"),
    ("d", "DECIMAL(10,4)", "-2.5"),
    ("du", "DECIMAL(10,2) UNSIGNED", "3.25"),
    ("f", "FLOAT", "0.1"),
    ("fd", "FLOAT(7,2)", "1.25"),
    ("r", "DOUBLE", "1e100"),
    ("ru", "DOUBLE UNSIGNED", "3.5"),
    ("y", "YEAR", "2024"),
    ("b", "BIT(9)", "b'101000001'"),
    ("s", "VARCHAR(20)", "'a\u{e9}'"),
    ("c", "CHAR(5)", "'c'"),
    ("vb", "VARBINARY(8)", "x'00ff'"),
    ("e", "ENUM('b','a')", "'a'"),
    ("st", "SET('x','y')", "'x,y'"),
    ("da", "DATE", "'2024-02-29'"),
    ("dt", "DATETIME(3)", "'2024-02-29 01:02:03.456'"),
    ("ts", "TIMESTAMP(2)", "'2024-02-29 01:02:03.45'"),
    ("tm", "TIME(1)", "'-12:34:56.7'"),
    ("j", "JSON", "'{\"a\": 1}'"),
    ("vec", "VECTOR(2)", "'[1,2.5]'"),
];

/// `t` has one row. `v` has a value in every column of row 1, and NULL in
/// every column of row 2.
fn fixture() -> Session {
    let mut session = Session::new();
    let list = |of: fn(&(&str, &str, &str)) -> String| {
        COLUMNS.iter().map(of).collect::<Vec<_>>().join(", ")
    };
    let columns = list(|(name, ty, _)| format!("{name} {ty}"));
    let values = list(|(_, _, value)| (*value).to_owned());
    for sql in [
        "SET time_zone = '+00:00'",
        "CREATE TABLE t (id BIGINT PRIMARY KEY, a BIGINT, r DOUBLE, s VARCHAR(20))",
        "INSERT INTO t VALUES (1, 2, 0.5, 'x')",
        &format!("CREATE TABLE v (id BIGINT PRIMARY KEY, {columns})"),
        &format!("INSERT INTO v VALUES (1, {values})"),
        "INSERT INTO v (id) VALUES (2)",
    ] {
        session.run(sql).unwrap();
    }
    session
}

/// TiForth ran an `operator`, and left none native for a type or a value.
fn assert_no_type_gap(routes: &[CapturedRoute], operator: &str) {
    if !tidb_expr::plans_tiforth_calls() {
        return;
    }
    let gap = |route: &CapturedRoute| matches!(route.reason, Some("R24" | "R28"));
    assert!(!routes.iter().any(gap), "{routes:?}");
    let ran = |route: &CapturedRoute| route.operator == operator && route.engine == "tiforth";
    assert!(routes.iter().any(ran), "no {operator} in {routes:?}");
}

fn check(session: &mut Session, sql: &str, operator: &str, expected: &[&[&str]]) {
    let (result, routes) = capture_routes(|| session.run(sql));
    assert_eq!(row_text(result), expected, "{sql}");
    assert_no_type_gap(&routes, operator);
}

#[test]
fn literals_of_every_type_return_go_values() {
    let mut session = fixture();
    let digits = format!("{}.5", "9".repeat(64));
    for (literal, expected) in [
        ("-7", "-7"),
        ("9223372036854775807", "9223372036854775807"),
        ("18446744073709551615", "18446744073709551615"),
        ("TRUE", "1"),
        ("-1.50", "-1.50"),
        (&*digits, &*digits),
        ("1.5e0", "1.5"),
        ("'a\u{e9}'", "a\u{e9}"),
        ("''", ""),
        ("x'4142'", "AB"),
        ("b'1000001'", "A"),
        ("DATE'2024-02-29'", "2024-02-29"),
        (
            "TIMESTAMP'2024-02-29 01:02:03.456'",
            "2024-02-29 01:02:03.456",
        ),
        ("TIME'-12:34:56.7'", "-12:34:56.7"),
        ("CAST('{\"a\": 1}' AS JSON)", "{\"a\": 1}"),
        ("VEC_FROM_TEXT('[1,2.5]')", "[1,2.5]"),
        ("NULL", "NULL"),
    ] {
        let sql = format!("SELECT {literal}, id FROM t");
        let (result, routes) = capture_routes(|| session.run(&sql));
        assert_eq!(row_text(result), [[expected, "1"]], "{sql}");
        // The planner folds no cast to JSON, as Go's, and TiForth has none of
        // a string.
        if !literal.contains("AS JSON") {
            assert_tiforth_route(&routes, "Projection");
        }
    }
    ran_natively("tests_value_types::literals_of_every_type_return_go_values");
}

/// Each statement runs twice, the second time from the plan cache with
/// another value of the same type. Rust TiDB refuses every FLOAT parameter
/// before it plans the statement (#refine:#285).
#[test]
fn parameters_of_every_type_follow_each_execution() {
    use PreparedValue::{
        Bytes, Decimal, Double, SignedLongLong as Int, String as Text, UnsignedLongLong as Uint,
    };

    let text = |text: &str| text.as_bytes().to_vec();
    let mut session = fixture();
    for (sql, executions) in [
        ("SELECT ?, id FROM t", [(Int(-7), "-7"), (Int(8), "8")]),
        ("SELECT a + ?, id FROM t", [(Int(-7), "-5"), (Int(5), "7")]),
        (
            "SELECT ?, id FROM t",
            [(Uint(u64::MAX), "18446744073709551615"), (Uint(3), "3")],
        ),
        (
            "SELECT a + ?, id FROM t",
            [(Uint(u64::MAX - 2), "18446744073709551615"), (Uint(3), "5")],
        ),
        (
            "SELECT ?, id FROM t",
            [(Double(1.5), "1.5"), (Double(-0.5), "-0.5")],
        ),
        (
            "SELECT r + ?, id FROM t",
            [(Double(0.25), "0.75"), (Double(-0.5), "0")],
        ),
        (
            "SELECT ?, id FROM t",
            [
                (Decimal(text("-1.25")), "-1.25"),
                (Decimal(text("-3.75")), "-3.75"),
            ],
        ),
        (
            "SELECT ?, id FROM t",
            [(Text(text("a\u{e9}")), "a\u{e9}"), (Text(text("")), "")],
        ),
        (
            "SELECT s = ?, id FROM t",
            [(Text(text("x")), "1"), (Text(text("")), "0")],
        ),
        (
            "SELECT ?, id FROM t",
            [(Bytes(text("AB")), "AB"), (Bytes(text("C")), "C")],
        ),
    ] {
        let prepared = prepare_binary(&mut session, sql);
        for (at, (value, expected)) in executions.into_iter().enumerate() {
            let what = format!("{sql} with {value:?}");
            let (result, routes) =
                capture_routes(|| execute_binary_values(&mut session, &prepared, &[value]));
            let StmtOutput::Rows { rows, .. } = result else {
                panic!("{what}: no rows");
            };
            let row = rows.iter().flatten().map(cell_text).collect::<Vec<_>>();
            assert_eq!(row, [expected, "1"], "{what}");
            assert_tiforth_route(&routes, "Projection");
            let hit = row_text(session.run("SELECT @@last_plan_from_cache"));
            assert_eq!(hit, [[at.to_string()]], "{what}");
        }
    }
    ran_natively("tests_value_types::parameters_of_every_type_follow_each_execution");
}

/// A NULL has the type NULL, so a value after it plans the statement again.
#[test]
fn a_null_parameter_and_a_value_follow_each_other() {
    let mut session = fixture();
    for sql in [
        "PREPARE p FROM 'SELECT ?, a + ?, r * ? FROM t'",
        "PREPARE q FROM 'SELECT id FROM (SELECT * FROM t LIMIT 5) l WHERE a < ? OR a IS NULL'",
    ] {
        session.run(sql).unwrap();
    }
    for (value, output, filtered) in [
        ("NULL", ["NULL"; 3], vec![]),
        ("5", ["5", "7", "2.5"], vec!["1"]),
        ("NULL", ["NULL"; 3], vec![]),
        ("1", ["1", "3", "0.5"], vec![]),
    ] {
        session.run(&format!("SET @v = {value}")).unwrap();
        let sql = "EXECUTE p USING @v, @v, @v";
        check(&mut session, sql, "Projection", &[&output]);
        let rows = row_text(session.run("EXECUTE q USING @v"));
        assert_eq!(rows.concat(), filtered, "{value}");
    }
    ran_natively("tests_value_types::a_null_parameter_and_a_value_follow_each_other");
}

/// A cached plan reads the clock of each execution.
#[test]
fn deferred_constants_follow_the_clock_of_each_execution() {
    let mut session = fixture();
    session
        .run(
            "PREPARE p FROM 'SELECT CURTIME(), CURTIME(3), NOW(2), CURDATE(), \
             a * UNIX_TIMESTAMP(), id FROM t'",
        )
        .unwrap();
    for (hit, clock, row) in [
        (
            "0",
            "1700000000.25",
            [
                "22:13:20",
                "22:13:20.250",
                "2023-11-14 22:13:20.25",
                "2023-11-14",
                "3400000000",
                "1",
            ],
        ),
        (
            "1",
            "1700010001.5",
            [
                "01:00:01",
                "01:00:01.500",
                "2023-11-15 01:00:01.50",
                "2023-11-15",
                "3400020002",
                "1",
            ],
        ),
    ] {
        session.run(&format!("SET timestamp = {clock}")).unwrap();
        let (result, routes) = capture_routes(|| session.run("EXECUTE p"));
        assert_eq!(row_text(result), [row], "{clock}");
        assert_tiforth_route(&routes, "Projection");
        assert_eq!(
            row_text(session.run("SELECT @@last_plan_from_cache")),
            [[hit]]
        );
    }
    ran_natively("tests_value_types::deferred_constants_follow_the_clock_of_each_execution");
}

/// An inner Projection hands on each outer cell as the column holds it, and
/// an inner aggregate counts and groups by it. An aggregate over outer columns
/// alone would be the outer query's.
#[test]
fn outer_columns_of_every_type_follow_the_outer_row() {
    let mut session = fixture();
    for (column, _, _) in COLUMNS {
        let sql = format!(
            "SELECT o.{column}, (SELECT /*+ NO_DECORRELATE() */ o.{column} FROM t) \
             FROM v o ORDER BY o.id"
        );
        let (result, routes) = capture_routes(|| session.run(&sql));
        let rows = row_text(result);
        assert_eq!(rows[0][0], rows[0][1], "{sql}");
        assert_ne!(rows[0][0], "NULL", "{sql}");
        assert_eq!(rows[1..], [["NULL", "NULL"]], "{sql}");
        assert_no_type_gap(&routes, "Projection");
        if *column == "vec" {
            continue;
        }
        for (hint, operator) in [("HASH_AGG()", "HashAgg"), ("STREAM_AGG()", "StreamAgg")] {
            let hint = format!("/*+ NO_DECORRELATE() {hint} */");
            let sql = format!(
                "SELECT (SELECT {hint} COUNT(DISTINCT o.{column}, t.a) FROM t) \
                 FROM v o ORDER BY o.id"
            );
            check(&mut session, &sql, operator, &[&["1"], &["0"]]);
        }
        // The planner has only a HashAgg for a key that no column of the
        // child is.
        let sql = format!(
            "SELECT (SELECT /*+ NO_DECORRELATE() */ MAX(t.id) FROM t GROUP BY o.{column}) FROM v o"
        );
        check(&mut session, &sql, "HashAgg", &[&["1"], &["1"]]);
    }
    // The sum adds the double of the FLOAT, and the calls read it.
    check(
        &mut session,
        "SELECT (SELECT /*+ NO_DECORRELATE() */ o.f + t.r FROM t), \
         (SELECT /*+ NO_DECORRELATE() */ SUM(IF(t.id = 1, o.f, NULL)) FROM t), \
         (SELECT /*+ NO_DECORRELATE() */ ~o.e FROM t) FROM v o ORDER BY o.id",
        "Projection",
        &[
            &[
                "0.6000000014901161",
                "0.10000000149011612",
                "18446744073709551613",
            ],
            &["NULL", "NULL", "NULL"],
        ],
    );
    ran_natively("tests_value_types::outer_columns_of_every_type_follow_the_outer_row");
}

/// An ENUM is its number where Go marks it, and a FLOAT is its double in a
/// call and its own text in a string.
#[test]
fn calls_read_stored_columns_as_go_does() {
    let mut session = fixture();
    let (result, routes) = capture_routes(|| {
        session
            .run("SELECT ~e, ru * 2, CAST(f AS CHAR), CAST(fd AS CHAR), f + 0e0 FROM v ORDER BY id")
    });
    assert_eq!(
        row_text(result),
        [
            [
                "18446744073709551613",
                "7",
                "0.1",
                "1.25",
                "0.10000000149011612",
            ],
            ["NULL"; 5]
        ]
    );
    assert_tiforth_route(&routes, "Projection");
    // The LIMIT keeps the condition out of the table scan.
    let sql = "SELECT id FROM (SELECT * FROM v LIMIT 5) l WHERE f > 0.1 AND ~e > 5 AND ru < 4";
    check(&mut session, sql, "Selection", &[&["1"]]);
    ran_natively("tests_value_types::calls_read_stored_columns_as_go_does");
}

/// The branch forms, a product, a UNION and a recursive CTE return DECIMAL
/// UNSIGNED. The CTE has the type of its seed, so its recursive part casts a
/// negative integer, which is 0 in every UNION.
#[test]
fn unsigned_decimals_are_returned_as_go_does() {
    let mut session = fixture();
    let sql = "SELECT IFNULL(du, du), IF(id > 0, du, du), du * 2 FROM v ORDER BY id";
    let expected: &[&[&str]] = &[&["3.25", "3.25", "6.50"], &["NULL"; 3]];
    check(&mut session, sql, "Projection", expected);
    let sql = "SELECT n FROM (SELECT bu AS n FROM v UNION ALL SELECT du FROM v) u ORDER BY n";
    let expected: &[&[&str]] = &[
        &["NULL"],
        &["NULL"],
        &["3.25"],
        &["18446744073709551615.00"],
    ];
    check(&mut session, sql, "Projection", expected);
    let sql = "WITH RECURSIVE c (n, m) AS \
               (SELECT du, ti FROM v WHERE id = 1 UNION SELECT m, m FROM c) \
               SELECT n, m FROM c ORDER BY n";
    let expected: &[&[&str]] = &[&["0.00", "-7"], &["3.25", "-7"]];
    check(&mut session, sql, "Projection", expected);
    ran_natively("tests_value_types::unsigned_decimals_are_returned_as_go_does");
}

/// `1/3` holds nine decimals and shows four, so the product holds twelve and
/// shows seven. A call, a condition and a group key read all twelve. The
/// client and an aggregate's result have seven, rounded.
#[test]
fn a_product_keeps_the_digits_it_does_not_show() {
    let mut session = fixture();
    for sql in [
        "CREATE TABLE p (id BIGINT PRIMARY KEY, d DECIMAL(12,3))",
        "INSERT INTO p VALUES (1, 9.989), (2, 9.989), (3, -0.005)",
    ] {
        session.run(sql).unwrap();
    }
    let sql = "SELECT 1/3, d * (1/3), IFNULL(d * (1/3), 0), d * (1/3) * 3 FROM p ORDER BY id";
    let first: &[&str] = &["0.3333", "3.3296667", "3.3296667", "9.9890000"];
    let last: &[&str] = &["0.3333", "-0.0016667", "-0.0016667", "-0.0050000"];
    check(&mut session, sql, "Projection", &[first, first, last]);

    // The LIMIT keeps each operator above it out of the table scan.
    let products = "(SELECT d * (1/3) AS x, id FROM p LIMIT 5) q";
    let sql = format!("SELECT x * 3 FROM {products} WHERE x < 3.32966667 AND id < 3");
    for operator in ["Selection", "Projection"] {
        check(
            &mut session,
            &sql,
            operator,
            &[&["9.9890000"], &["9.9890000"]],
        );
    }
    let sql = format!(
        "SELECT (SELECT /*+ NO_DECORRELATE() */ q.x * 3 FROM t) FROM {products} ORDER BY id"
    );
    let expected: &[&[&str]] = &[&["9.9890000"], &["9.9890000"], &["-0.0050000"]];
    check(&mut session, &sql, "Projection", expected);

    let alike = "(SELECT IF(id = 2, 3.3296667, d * (1/3)) AS x FROM p WHERE id < 3 LIMIT 5) q";
    for (hint, operator) in [("HASH_AGG()", "HashAgg"), ("STREAM_AGG()", "StreamAgg")] {
        // The group's own x has the seven digits of a result.
        let sql = format!(
            "SELECT /*+ {hint} */ x, COUNT(*), SUM(x), AVG(x), MAX(x), x * 3 \
             FROM {products} GROUP BY x ORDER BY x"
        );
        let expected: &[&[&str]] = &[
            &[
                "-0.0016667",
                "1",
                "-0.0016667",
                "-0.00166666667",
                "-0.0016667",
                "-0.0050001",
            ],
            &[
                "3.3296667",
                "2",
                "6.6593333",
                "3.32966666334",
                "3.3296667",
                "9.9890001",
            ],
        ];
        check(&mut session, &sql, operator, expected);
        // Two values that show the same digits are two groups. Rust TiDB's own
        // aggregates make them one (#refine:#284).
        if tidb_expr::plans_tiforth_calls() {
            let sql = format!("SELECT /*+ {hint} */ x, COUNT(*) FROM {alike} GROUP BY x");
            let expected: &[&[&str]] = &[&["3.3296667", "1"], &["3.3296667", "1"]];
            check(&mut session, &sql, operator, expected);
        }
        // JSON holds the double of the digits that are shown.
        let sql = format!("SELECT /*+ {hint} */ COUNT(DISTINCT x), JSON_ARRAYAGG(x) FROM {alike}");
        let expected: &[&[&str]] = &[&["2", "[3.3296667, 3.3296667]"]];
        check(&mut session, &sql, operator, expected);
    }
    ran_natively("tests_value_types::a_product_keeps_the_digits_it_does_not_show");
}

/// A column of a UNION or of a derived table that is only NULL has the type
/// NULL.
#[test]
fn null_columns_pass_every_operator() {
    let mut session = fixture();
    let sql = "SELECT a + 1, n FROM (SELECT a, NULL AS n FROM t UNION ALL SELECT a, NULL FROM t) u";
    let expected: &[&[&str]] = &[&["3", "NULL"], &["3", "NULL"]];
    check(&mut session, sql, "Projection", expected);
    let nulls = "(SELECT NULL AS n, id FROM v LIMIT 5) l";
    let sql = format!("SELECT id, n FROM {nulls} WHERE id + 1 > 2 AND n IS NULL");
    check(&mut session, &sql, "Selection", &[&["2", "NULL"]]);
    // The window is native: on TiForth it reads a table scan only.
    let sql = format!(
        "SELECT id, n, ROW_NUMBER() OVER (PARTITION BY n ORDER BY id) FROM {nulls} ORDER BY id"
    );
    check(
        &mut session,
        &sql,
        "Projection",
        &[&["1", "NULL", "1"], &["2", "NULL", "2"]],
    );
    let sql =
        format!("SELECT /*+ HASH_AGG() */ n, MAX(n), COUNT(n), SUM(id) FROM {nulls} GROUP BY n");
    check(
        &mut session,
        &sql,
        "HashAgg",
        &[&["NULL", "NULL", "0", "3"]],
    );
    ran_natively("tests_value_types::null_columns_pass_every_operator");
}

/// An aggregate over groups of one row is a Projection whose columns keep the
/// aggregate's types: a COUNT of rows, or of a NOT NULL argument, is the
/// constant 1 there, which Go declares TINYINT UNSIGNED.
#[test]
fn an_aggregate_over_a_key_keeps_its_column_types() {
    let mut session = Session::new();
    for sql in [
        "CREATE TABLE pk (id BIGINT PRIMARY KEY, a BIGINT, u INT UNSIGNED NOT NULL, w BIGINT)",
        "INSERT INTO pk VALUES (1, NULL, 7, 10), (2, -5, 4294967295, 20)",
    ] {
        session.run(sql).unwrap();
    }
    let sql =
        "SELECT w, COUNT(*), COUNT(a), COUNT(u), SUM(u), MIN(u) FROM pk GROUP BY id ORDER BY w";
    let expected: &[&[&str]] = &[
        &["10", "1", "0", "1", "7", "7"],
        &["20", "1", "1", "1", "4294967295", "4294967295"],
    ];
    check(&mut session, sql, "Projection", expected);
    // The planner puts the limit below the Projection.
    for (limit, w) in [("1", "10"), ("1 OFFSET 1", "20")] {
        let sql = format!("SELECT w, COUNT(*) FROM pk GROUP BY id LIMIT {limit}");
        check(&mut session, &sql, "Projection", &[&[w, "1"]]);
    }
    // An operator above it reads the count from its column.
    let counts = "(SELECT id, COUNT(*) AS n FROM pk GROUP BY id) c";
    let sql = format!("SELECT /*+ HASH_AGG() */ n, COUNT(id), SUM(n) FROM {counts} GROUP BY n");
    check(&mut session, &sql, "HashAgg", &[&["1", "2", "2"]]);
    let sql = format!("SELECT id, n - 2 FROM {counts} WHERE n > 0 ORDER BY id");
    check(
        &mut session,
        &sql,
        "Projection",
        &[&["1", "-1"], &["2", "-1"]],
    );
    // The inner limit keeps the outer one above the Projection.
    let inner = format!("(SELECT id, n FROM {counts} LIMIT 2) l WHERE n > 0");
    for (limit, id) in [("1", "1"), ("1 OFFSET 1", "2")] {
        let sql = format!("SELECT id, n FROM {inner} LIMIT {limit}");
        let plan = row_text(session.run(&format!("EXPLAIN FORMAT = 'brief' {sql}")));
        let plan: Vec<_> = plan.iter().map(|row| row[0].trim_start()).collect();
        assert_eq!(
            plan[..3],
            [
                "Limit",
                "\u{2514}\u{2500}Selection",
                "\u{2514}\u{2500}Projection"
            ],
            "{sql}"
        );
        check(&mut session, &sql, "Limit", &[&[id, "1"]]);
    }
    ran_natively("tests_value_types::an_aggregate_over_a_key_keeps_its_column_types");
}

/// A string cast to FLOAT keeps its double and fails past the range of a
/// FLOAT, at every error level. No other cast has that range.
#[test]
fn a_string_cast_to_float_has_the_range_of_a_float() {
    let mut session = fixture();
    for sql in [
        "CREATE TABLE f (id BIGINT PRIMARY KEY, s VARCHAR(40), r DOUBLE, d DECIMAL(65,0), j JSON)",
        "INSERT INTO f VALUES (1, '1.1', 1.1, 1, '1.1'), (2, '3.4028234e38', 1, 1, '1'), \
         (3, '3.4028235e38', 1e300, 1e64, '1e300'), (4, '-1e300x', -1e300, -1e64, '-1e300'), \
         (5, NULL, NULL, NULL, NULL)",
    ] {
        session.run(sql).unwrap();
    }
    let casts = "CAST(s AS FLOAT) = 1.1e0, CAST(s AS DOUBLE)";
    let sql = format!("SELECT {casts} FROM f WHERE id IN (1, 5) ORDER BY id");
    let expected: &[&[&str]] = &[&["1", "1.1"], &["NULL", "NULL"]];
    check(&mut session, &sql, "Projection", expected);
    for (id, value) in [(3, "3.4028235e+38"), (4, "-1e+300")] {
        for mode in ["", "STRICT_TRANS_TABLES"] {
            session.run(&format!("SET sql_mode = '{mode}'")).unwrap();
            // A LIMIT keeps the condition out of the table scan.
            for sql in [
                format!("SELECT CAST(s AS FLOAT) FROM f WHERE id = {id}"),
                format!("SELECT CAST(s AS FLOAT) + 1 FROM f WHERE id = {id}"),
                format!(
                    "SELECT id FROM (SELECT * FROM f WHERE id = {id} LIMIT 5) l \
                     WHERE CAST(s AS FLOAT) > 0 AND id + 1 > 0"
                ),
            ] {
                let error = session.run(&sql).err();
                let error = error.unwrap_or_else(|| panic!("{sql} was accepted"));
                let error = error.to_mysql_error();
                let expected = format!("constant {value} overflows float");
                assert_eq!((error.code, error.message), (1690, expected), "{sql}");
            }
        }
        // Go's other casts to FLOAT return the double as it is.
        let sql = format!(
            "SELECT CAST(r AS FLOAT) = r, CAST(j AS FLOAT) = r, \
             CAST(s AS DOUBLE) = CAST(r AS DOUBLE) OR id = 3 FROM f WHERE id = {id}"
        );
        check(&mut session, &sql, "Projection", &[&["1"; 3]]);
        // TiForth has no DECIMAL to DOUBLE cast yet.
        let sql = format!("SELECT CAST(d AS FLOAT) = d FROM f WHERE id = {id}");
        assert_eq!(row_text(session.run(&sql)), [["1"]], "{sql}");
    }
    ran_natively("tests_value_types::a_string_cast_to_float_has_the_range_of_a_float");
}

/// The bit functions read a YEAR, a BIT and an ENUM as their integers, which
/// Rust TiDB's own refuse (#refine:#278), and a sum of FLOAT(M,D) is a DOUBLE.
#[test]
fn aggregates_read_stored_columns_as_go_does() {
    let mut session = Session::new();
    for sql in [
        "CREATE TABLE g (f FLOAT(7,2), y YEAR, b BIT(9), e ENUM('b','a'))",
        "INSERT INTO g VALUES (1.25, 2023, b'101', 'b'), (2.5, 2024, b'110', 'a'), \
         (NULL, NULL, NULL, NULL)",
    ] {
        session.run(sql).unwrap();
    }
    for (hint, operator) in [("HASH_AGG()", "HashAgg"), ("STREAM_AGG()", "StreamAgg")] {
        let sql = format!("SELECT /*+ {hint} */ SUM(f), MAX(f) FROM (SELECT * FROM g LIMIT 5) l");
        check(&mut session, &sql, operator, &[&["3.75", "2.5"]]);
        if !tidb_expr::plans_tiforth_calls() {
            continue;
        }
        for (function, y, b, e) in [
            ("BIT_AND", "2016", "4", "0"),
            ("BIT_OR", "2031", "7", "3"),
            ("BIT_XOR", "15", "3", "3"),
        ] {
            let sql = format!(
                "SELECT /*+ {hint} */ {function}(y), {function}(b), {function}(e) \
                 FROM (SELECT * FROM g LIMIT 5) l"
            );
            check(&mut session, &sql, operator, &[&[y, b, e]]);
        }
    }
    ran_natively("tests_value_types::aggregates_read_stored_columns_as_go_does");
}

/// The key of JSON_OBJECTAGG is the name of an ENUM and the joined names of a
/// SET.
#[test]
fn json_objectagg_names_an_enum_or_set_key() {
    let mut session = fixture();
    for (hint, operator) in [("HASH_AGG()", "HashAgg"), ("STREAM_AGG()", "StreamAgg")] {
        let sql = format!(
            "SELECT /*+ {hint} */ JSON_OBJECTAGG(e, id), JSON_OBJECTAGG(st, ti) \
             FROM (SELECT * FROM v WHERE id = 1 LIMIT 5) l"
        );
        let expected: &[&[&str]] = &[&["{\"a\": 1}", "{\"x,y\": -7}"]];
        check(&mut session, &sql, operator, expected);
    }
    ran_natively("tests_value_types::json_objectagg_names_an_enum_or_set_key");
}

/// A cast to YEAR returns the whole number, and every operator above it reads
/// that number from the column. A string of it has four characters, and SUM
/// adds it as a DECIMAL(4,0).
#[test]
fn a_cast_to_year_keeps_its_number() {
    let mut session = fixture();
    for sql in [
        "CREATE TABLE n (id BIGINT PRIMARY KEY, i BIGINT, y YEAR)",
        "INSERT INTO n VALUES (1, 70000, 2024), (2, 0, 2023), (3, NULL, NULL)",
    ] {
        session.run(sql).unwrap();
    }
    let sql = "SELECT CAST(i AS YEAR), CAST(i AS YEAR) + 1, IF(id = 2, y, CAST(i AS YEAR)), \
               CAST(CAST(i AS YEAR) AS CHAR) FROM n ORDER BY id";
    let expected: &[&[&str]] = &[
        &["70000", "70001", "70000", "7000"],
        &["0", "1", "2023", "0000"],
        &["NULL", "NULL", "NULL", "NULL"],
    ];
    check(&mut session, sql, "Projection", expected);

    // The LIMIT keeps each operator above it out of the table scan.
    let casts = "(SELECT id, CAST(i AS YEAR) AS c FROM n LIMIT 5) l";
    let sql = format!("SELECT id, c + 1 FROM {casts} WHERE c + 1 > 65536");
    check(&mut session, &sql, "Selection", &[&["1", "70001"]]);
    let sql =
        format!("SELECT (SELECT /*+ NO_DECORRELATE() */ l.c + 1 FROM t) FROM {casts} ORDER BY id");
    let expected: &[&[&str]] = &[&["70001"], &["1"], &["NULL"]];
    check(&mut session, &sql, "Projection", expected);
    for (hint, operator) in [("HASH_AGG()", "HashAgg"), ("STREAM_AGG()", "StreamAgg")] {
        let sql = format!(
            "SELECT /*+ {hint} */ c, MAX(c), BIT_OR(c), SUM(c), COUNT(DISTINCT c), \
             JSON_ARRAYAGG(c), MIN(CAST(70001 AS YEAR)) FROM {casts} GROUP BY c ORDER BY c"
        );
        let expected: &[&[&str]] = &[
            &["NULL", "NULL", "0", "NULL", "0", "[null]", "70001"],
            &["0", "0", "0", "0", "1", "[0]", "70001"],
            &["70000", "70000", "70000", "9999", "1", "[70000]", "70001"],
        ];
        check(&mut session, &sql, operator, expected);
    }
    let sql = format!("SELECT /*+ HASH_AGG() */ APPROX_PERCENTILE(c, 100) FROM {casts}");
    check(&mut session, &sql, "HashAgg", &[&["70000"]]);
    ran_natively("tests_value_types::a_cast_to_year_keeps_its_number");
}

/// `builtinCastTimeAsIntSig` returns the number of a DATE under a YEAR
/// declaration too. Rust TiDB's own evaluator returns the year of the date.
#[test]
fn a_date_cast_to_year_is_its_number() {
    if !tidb_expr::plans_tiforth_calls() {
        return;
    }
    let mut session = fixture();
    let sql = "SELECT CAST(da AS YEAR) FROM v ORDER BY id";
    check(&mut session, sql, "Projection", &[&["20240229"], &["NULL"]]);
    let sql = "SELECT /*+ HASH_AGG() */ MAX(CAST(da AS YEAR)) FROM (SELECT * FROM v LIMIT 5) l";
    check(&mut session, sql, "HashAgg", &[&["20240229"]]);
}
