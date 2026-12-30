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
    session.run("SET tidb_max_chunk_size = 32").unwrap();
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
        for (hint, operator) in [("HASH_AGG()", "HashAgg"), ("STREAM_AGG()", "StreamAgg")] {
            let sql = format!(
                "SELECT o.id, (SELECT /*+ NO_DECORRELATE() {hint} */ MAX(i.id) FROM v i \
                     WHERE i.id > o.id GROUP BY o.{key}) FROM v o ORDER BY o.id"
            );
            let expected: &[&[&str]] = &[&["1", "3"], &["2", "3"], &["3", "NULL"]];
            check(&mut session, &sql, operator, expected);
        }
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
