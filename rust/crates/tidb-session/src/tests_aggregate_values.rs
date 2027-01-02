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

//! Aggregates whose arguments and grouping keys are constants, parameters or
//! correlated columns, on TiForth (#refine:#203). Expected rows are Go
//! 455ad14a's.

use crate::tests_support::{assert_tiforth_route, ran_natively, row_text};
use crate::Session;

/// Group 0 has one row and group 1 two, one of them NULL in every column.
fn fixture() -> Session {
    let mut session = Session::new();
    for sql in [
        "CREATE TABLE v (id BIGINT PRIMARY KEY, k BIGINT, d DECIMAL(10,4), r DOUBLE, \
         s VARCHAR(20), ts TIMESTAMP, e ENUM('b','a'), j JSON)",
        "INSERT INTO v VALUES \
         (1, 1, 1.5, 0.5, 'x', '2026-01-02 03:04:05', 'b', '[1]'), \
         (2, 0, -2.25, -2, 'yy', '2025-12-31 03:04:05', 'a', '{\"a\": 2}'), \
         (3, 1, NULL, NULL, NULL, NULL, NULL, NULL)",
        "CREATE TABLE empty_v LIKE v",
    ] {
        session.run(sql).unwrap();
    }
    session
}

/// `sql`'s rows, and that TiForth ran its `operator`.
fn check(session: &mut Session, sql: &str, operator: &str, expected: &[&[&str]]) {
    let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(sql));
    assert_eq!(row_text(result), expected, "{sql}");
    assert_tiforth_route(&routes, operator);
}

#[test]
fn constant_arguments_return_go_rows() {
    // The results of the groups k = 0 and k = 1.
    const CASES: &[(&str, [&str; 2])] = &[
        ("SUM(5)", ["5", "10"]),
        ("AVG(2)", ["2.0000", "2.0000"]),
        ("SUM(1.5e0)", ["1.5", "3"]),
        ("MAX('x')", ["x", "x"]),
        ("MIN(2.50)", ["2.50", "2.50"]),
        ("BIT_XOR(6)", ["6", "0"]),
        ("MAX(DISTINCT 3)", ["3", "3"]),
        ("SUM(DISTINCT 5)", ["5", "5"]),
        ("COUNT(DISTINCT 1)", ["1", "1"]),
        ("COUNT(DISTINCT s, 1)", ["1", "1"]),
        ("COUNT(DISTINCT NULL)", ["0", "0"]),
        ("SUM(NULL)", ["NULL", "NULL"]),
        ("MAX(NULL)", ["NULL", "NULL"]),
        ("APPROX_COUNT_DISTINCT(1)", ["1", "1"]),
        ("APPROX_PERCENTILE(7, 50)", ["7", "7"]),
        ("JSON_ARRAYAGG(1)", ["[1]", "[1, 1]"]),
        ("JSON_ARRAYAGG('x')", ["[\"x\"]", "[\"x\", \"x\"]"]),
        ("JSON_ARRAYAGG(NULL)", ["[null]", "[null, null]"]),
        ("JSON_OBJECTAGG('n', 1)", ["{\"n\": 1}", "{\"n\": 1}"]),
        ("VAR_POP(4)", ["0", "0"]),
        ("MAX(DATE'2026-01-02')", ["2026-01-02", "2026-01-02"]),
    ];
    let mut session = fixture();
    for (hint, operator) in [("HASH_AGG()", "HashAgg"), ("STREAM_AGG()", "StreamAgg")] {
        for (call, [zero, one]) in CASES {
            let sql = format!("SELECT /*+ {hint} */ k, {call} FROM v GROUP BY k ORDER BY k");
            check(&mut session, &sql, operator, &[&["0", zero], &["1", one]]);
        }
    }
}

/// Without GROUP BY, over rows and over none. The session's default
/// concurrency and temporary storage register the parallel spill action.
#[test]
fn constant_arguments_of_one_group_return_go_rows() {
    const CASES: &[(&str, [&str; 2])] = &[
        ("SUM(5)", ["15", "NULL"]),
        ("SUM(d)", ["-0.7500", "NULL"]),
        ("COUNT(s)", ["2", "0"]),
        ("MAX('x')", ["x", "NULL"]),
        ("COUNT(DISTINCT 1)", ["1", "0"]),
        ("JSON_ARRAYAGG(1)", ["[1, 1, 1]", "NULL"]),
    ];
    let mut session = fixture();
    for (call, results) in CASES {
        for (table, expected) in ["v", "empty_v"].iter().zip(results) {
            for (hint, operator) in [("HASH_AGG()", "HashAgg"), ("STREAM_AGG()", "StreamAgg")] {
                let sql = format!("SELECT /*+ {hint} */ {call} FROM {table}");
                check(&mut session, &sql, operator, &[&[*expected]]);
            }
        }
    }
}

/// An untyped NULL column is an argument and a key as the constant NULL is.
#[test]
fn null_columns_return_go_rows() {
    const CASES: &[(&str, &str)] = &[
        ("SUM(x)", "NULL"),
        ("SUM(DISTINCT x)", "NULL"),
        ("AVG(x)", "NULL"),
        ("VAR_POP(x)", "NULL"),
        ("MAX(x)", "NULL"),
        ("BIT_OR(x)", "0"),
        ("COUNT(x)", "0"),
        // `id` is unique, so the planner drops the DISTINCT, and Go's COUNT
        // then reads its first argument only.
        ("COUNT(DISTINCT x, id)", "0"),
        ("COUNT(DISTINCT id, x)", "3"),
        ("GROUP_CONCAT(x)", "NULL"),
        ("GROUP_CONCAT(DISTINCT id, x)", "NULL"),
        ("JSON_ARRAYAGG(x)", "[null, null, null]"),
    ];
    let mut session = fixture();
    for (hint, operator) in [("HASH_AGG()", "HashAgg"), ("STREAM_AGG()", "StreamAgg")] {
        for (call, expected) in CASES {
            for (keys, group, row) in [
                ("", "", vec!["3", *expected]),
                ("x, ", "GROUP BY x", vec!["NULL", "3", *expected]),
            ] {
                let sql = format!(
                    "SELECT /*+ {hint} */ {keys}COUNT(*), {call} \
                     FROM (SELECT NULL AS x, id FROM v LIMIT 5) n {group}"
                );
                check(&mut session, &sql, operator, &[&row]);
            }
        }
    }
}

/// EXPLAIN can leave a subquery without a value and runs no plan.
#[test]
fn explain_shows_a_plan_of_an_unevaluated_subquery() {
    let mut session = fixture();
    session
        .run("SET tidb_opt_enable_non_eval_scalar_subquery = ON")
        .unwrap();
    for sql in [
        "SELECT MAX((SELECT s FROM v WHERE id = 1)) FROM v",
        "SELECT GROUP_CONCAT(s ORDER BY (SELECT k FROM v WHERE id = 1)) FROM v",
        "SELECT COUNT(*) FROM v GROUP BY (SELECT k FROM v WHERE id = 1)",
        "SELECT id FROM (SELECT id, (SELECT MAX(id) FROM v) k FROM v) d ORDER BY k LIMIT 3",
    ] {
        session.run(&format!("EXPLAIN {sql}")).unwrap();
    }
}

/// Text that is not UTF-8 goes into a JSON aggregate as it is, and the client
/// reads each bad byte as `\ufffd`, as in Go. The native aggregate refuses it.
#[test]
fn a_json_aggregate_takes_text_that_is_not_utf8() {
    let mut session = Session::new();
    for sql in [
        "SET tidb_skip_utf8_check = 1",
        "CREATE TABLE t (id BIGINT PRIMARY KEY, s VARCHAR(20))",
        "INSERT INTO t VALUES (1, x'e9'), (2, x'41e18042'), (3, 'ok')",
    ] {
        session.run(sql).unwrap();
    }
    for (call, text) in [
        ("JSON_ARRAYAGG(s)", r#"["\ufffd", "A\ufffd\ufffdB", "ok"]"#),
        (
            "JSON_OBJECTAGG(s, id)",
            r#"{"A\ufffd\ufffdB": 2, "ok": 3, "\ufffd": 1}"#,
        ),
    ] {
        let sql = format!("SELECT {call} FROM t");
        if tidb_expr::plans_tiforth_calls() {
            check(&mut session, &sql, "HashAgg", &[&[text]]);
        } else {
            let error = session.run(&sql).expect_err(&sql);
            assert!(
                format!("{error:?}").contains("cannot be encoded"),
                "{error:?}"
            );
        }
    }
}

/// Without grouping keys the one group is in memory whatever spills, so a
/// quota below it cancels the statement, with TiForth and natively.
#[test]
fn one_group_over_the_quota_cancels_the_statement() {
    ran_natively("tests_aggregate_values::one_group_over_the_quota_cancels_the_statement");
    let mut session = fixture();
    session
        .run("CREATE TABLE big (id BIGINT PRIMARY KEY, s VARCHAR(100))")
        .unwrap();
    let rows: Vec<_> = (0..3000).map(|id| format!("({id}, '{id:050}')")).collect();
    session
        .run(&format!("INSERT INTO big VALUES {}", rows.join(",")))
        .unwrap();
    for sql in [
        "SET GLOBAL tidb_mem_oom_action = 'CANCEL'",
        "SET tidb_max_chunk_size = 32",
    ] {
        session.run(sql).unwrap();
    }
    for concurrency in [1, 4] {
        for setting in ["partial", "final"] {
            session
                .run(&format!(
                    "SET tidb_hashagg_{setting}_concurrency = {concurrency}"
                ))
                .unwrap();
        }
        for call in ["JSON_ARRAYAGG(s)", "COUNT(DISTINCT s)"] {
            let sql = format!("SELECT /*+ HASH_AGG() */ {call} FROM big");
            session
                .run("SET tidb_mem_quota_query = 1073741824")
                .unwrap();
            let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(&sql));
            result.unwrap();
            assert_tiforth_route(&routes, "HashAgg");
            session.run("SET tidb_mem_quota_query = 100000").unwrap();
            let error = session.run(&sql).expect_err(&sql);
            assert!(
                format!("{error:?}").contains("8175"),
                "{sql} concurrency {concurrency}: {error:?}"
            );
        }
    }
}

/// Each outer row opens the aggregate again with its own values.
#[test]
fn correlated_arguments_and_keys_follow_the_outer_row() {
    const ARGUMENTS: &[(&str, [&str; 3])] = &[
        ("COUNT(DISTINCT i.id, o.d)", ["1", "1", "0"]),
        (
            "JSON_OBJECTAGG(i.s, o.j)",
            [
                "{\"yy\": [1]}",
                "{\"x\": {\"a\": 2}}",
                "{\"x\": null, \"yy\": null}",
            ],
        ),
        (
            "GROUP_CONCAT(i.id, o.s ORDER BY i.id)",
            ["2x", "1yy", "NULL"],
        ),
    ];
    let mut session = fixture();
    for (call, results) in ARGUMENTS {
        let sql = format!(
            "SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ {call} FROM v i \
                 WHERE i.id <> o.id AND i.s IS NOT NULL) FROM v o ORDER BY o.id"
        );
        let expected = ["1", "2", "3"]
            .iter()
            .zip(results)
            .map(|(id, value)| [*id, *value]);
        assert_eq!(
            row_text(session.run(&sql)),
            expected.collect::<Vec<_>>(),
            "{sql}"
        );
    }
    for key in ["d", "r", "s", "ts", "e", "j"] {
        // The planner has only a HashAgg for a key that no column of the
        // child is.
        let sql = format!(
            "SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ MAX(i.id) FROM v i \
                 WHERE i.id > o.id GROUP BY o.{key}) FROM v o ORDER BY o.id"
        );
        let expected: &[&[&str]] = &[&["1", "3"], &["2", "3"], &["3", "NULL"]];
        check(&mut session, &sql, "HashAgg", expected);
    }
}

/// A cached plan takes each execution's value and type.
#[test]
fn parameters_follow_each_execution() {
    let mut session = fixture();
    for sql in [
        "PREPARE p FROM 'SELECT /*+ HASH_AGG() */ k, MAX(?), COUNT(DISTINCT ?), \
             JSON_ARRAYAGG(?) FROM v GROUP BY k ORDER BY k'",
        "PREPARE q FROM 'SELECT /*+ HASH_AGG() */ COUNT(*), MAX(id) FROM v GROUP BY ?'",
    ] {
        session.run(sql).unwrap();
    }
    const VALUES: &[(&str, &[&[&str]])] = &[
        ("5", &[&["0", "5", "1", "[5]"], &["1", "5", "1", "[5, 5]"]]),
        ("7", &[&["0", "7", "1", "[7]"], &["1", "7", "1", "[7, 7]"]]),
        (
            "'xx'",
            &[
                &["0", "xx", "1", "[\"xx\"]"],
                &["1", "xx", "1", "[\"xx\", \"xx\"]"],
            ],
        ),
        (
            "NULL",
            &[
                &["0", "NULL", "0", "[null]"],
                &["1", "NULL", "0", "[null, null]"],
            ],
        ),
        (
            "2.50",
            &[
                &["0", "2.50", "1", "[2.5]"],
                &["1", "2.50", "1", "[2.5, 2.5]"],
            ],
        ),
        ("5", &[&["0", "5", "1", "[5]"], &["1", "5", "1", "[5, 5]"]]),
    ];
    for (value, expected) in VALUES {
        session.run(&format!("SET @a = {value}")).unwrap();
        check(
            &mut session,
            "EXECUTE p USING @a, @a, @a",
            "HashAgg",
            expected,
        );
        // An integer names a column by its position.
        if !matches!(*value, "5" | "7") {
            check(
                &mut session,
                "EXECUTE q USING @a",
                "HashAgg",
                &[&["3", "3"]],
            );
        }
    }
}

/// Go casts no argument of the type NULL, and a sum or a variance then fails on
/// the values that a recursive CTE can write into such a column. TiForth reads
/// the column as `m + 0`, with its warnings.
#[test]
fn a_column_of_the_type_null_adds_as_m_plus_zero() {
    let mut session = fixture();
    if !tidb_expr::plans_tiforth_calls() {
        return;
    }
    let cte = "WITH RECURSIVE c(n, m) AS \
               (SELECT 1, NULL UNION ALL SELECT n + 1, n FROM c WHERE n < 4)";
    let mut answer = |sql: &str| {
        let rows = row_text(session.run(sql));
        (rows, row_text(session.run("SHOW WARNINGS")))
    };
    for call in [
        "SUM",
        "AVG",
        "VAR_POP",
        "VAR_SAMP",
        "STDDEV_POP",
        "STDDEV_SAMP",
        "SUM(DISTINCT",
    ] {
        for (hint, over, tail) in [
            ("HASH_AGG()", "", ""),
            ("HASH_AGG()", "", " GROUP BY n ORDER BY n"),
            ("STREAM_AGG()", "", " GROUP BY n ORDER BY n"),
            ("HASH_AGG()", " OVER (ORDER BY n)", " ORDER BY n"),
        ] {
            let of = |argument: &str| {
                let call = match call.strip_suffix("(DISTINCT") {
                    Some(call) => format!("{call}(DISTINCT {argument})"),
                    None => format!("{call}({argument})"),
                };
                answer(&format!(
                    "{cte} SELECT /*+ {hint} */ {call}{over} FROM c{tail}"
                ))
            };
            if over.is_empty() || !call.ends_with("DISTINCT") {
                let [column, number] = ["m", "m + 0"].map(of);
                assert_eq!(column, number, "{call} {hint}{over}{tail}");
                assert!(!column.1.is_empty(), "{call} {hint}{over}{tail}");
            }
        }
    }
    // Two functions over the one column warn as often as over two sums.
    let [column, number] = ["m", "m + 0"].map(|argument| {
        answer(&format!(
            "{cte} SELECT SUM({argument}), AVG({argument}) FROM c"
        ))
    });
    assert_eq!(column.1.len(), number.1.len());
    assert_eq!(column, number);
    // What is computed of such a column has the type NULL too, as has the
    // column of an outer row.
    for (argument, from) in [
        ("IF(n > 1, m, m)", "c"),
        ("IFNULL(m, m)", "c"),
        ("(SELECT c.m)", "c"),
    ] {
        for call in ["SUM", "AVG", "VAR_POP"] {
            let [column, number] = [argument.to_owned(), format!("{argument} + 0")]
                .map(|argument| answer(&format!("{cte} SELECT {call}({argument}) FROM {from}")));
            assert_eq!(column, number, "{call}({argument})");
            assert!(!column.1.is_empty(), "{call}({argument})");
        }
    }
    // A sum of `c.m` alone would be the outer query's.
    for hint in ["HASH_AGG()", "STREAM_AGG()"] {
        let of = "IF(v.id > 0, c.m, c.m)";
        let [column, number] = [of.to_owned(), format!("{of} + 0")].map(|argument| {
            answer(&format!(
                "{cte} SELECT n, (SELECT /*+ NO_DECORRELATE() {hint} */ SUM({argument}) FROM v) \
                 FROM c ORDER BY n"
            ))
        });
        assert_eq!(column, number, "{hint}");
    }
}
