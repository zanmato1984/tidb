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

//! TiForth keeps a computed DECIMAL as an integer or as nine words, whichever
//! its expression gives, so an operator reads each column as the one below it
//! hands it on (#refine:#339). A LIMIT and a scalar subquery compute nothing
//! themselves and hand on what they read. Each test holds with the switch on
//! and off.

use crate::tests_support::{assert_tiforth_route, ran_natively, row_text};
use crate::Session;

/// Constants, which are integers of their own digits.
const CONSTANTS: &str = "SELECT id, 1.25 c, IF(a > 0, 1.5, 2.5) d FROM t";
/// An integer as a DECIMAL, and a stored DECIMAL.
const CASTS: &str = "SELECT id, CAST(a AS DECIMAL(22,0)) c, d FROM t";
/// Quotients, which have more digits than they show.
const QUOTIENTS: &str = "SELECT id, a / 7000 c, d / 3 d FROM t";

/// On one task a segment is longer: a Window reads the Projection below it.
fn session(tasks: u8) -> Session {
    let mut session = Session::new();
    for sql in [
        "CREATE TABLE t (id BIGINT PRIMARY KEY, a BIGINT, d DECIMAL(10,2))",
        "INSERT INTO t VALUES (1, 7, 1.5), (2, 7, 0), (3, NULL, 2.25), (4, 0, -99999999.99)",
        "CREATE TABLE s (id BIGINT PRIMARY KEY, v BIGINT)",
        "INSERT INTO s VALUES (1, 1), (2, 2), (3, 3), (4, 4)",
    ] {
        session.run(sql).unwrap();
    }
    for variable in ["executor", "projection", "window"] {
        let sql = format!("SET tidb_{variable}_concurrency = {tasks}");
        session.run(&sql).unwrap();
    }
    session
}

/// The rows of `sql`, sorted, whose `operators` run in TiForth.
fn rows(session: &mut Session, sql: &str, operators: &[&str]) -> Vec<String> {
    let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(sql));
    let result = result.unwrap_or_else(|error| panic!("{sql}: {error:?}"));
    for operator in operators {
        assert_tiforth_route(&routes, operator);
    }
    let mut rows: Vec<_> = row_text(Ok(result))
        .iter()
        .map(|row| row.join(" "))
        .collect();
    rows.sort();
    rows
}

/// `lower` under a join, whose LIMIT each statement but the last reads: the
/// rows of each statement are in `expected`.
fn over_a_limit(lower: &str, expected: [&[&str]; 8]) {
    for tasks in [5, 1] {
        over_a_limit_on(&mut session(tasks), lower, &expected);
    }
}

fn over_a_limit_on(session: &mut Session, lower: &str, expected: &[&[&str]; 8]) {
    for (hint, join) in [
        ("HASH_JOIN(x, y)", "HashJoin"),
        ("MERGE_JOIN(x, y)", "MergeJoin"),
        ("INL_JOIN(y)", "IndexJoin"),
    ] {
        let from = format!("({lower}) x JOIN s y ON x.id = y.id");
        let limit = format!("(SELECT /*+ {hint} */ x.c, x.d FROM {from} LIMIT 100) z");
        let statements = [
            format!("SELECT /*+ {hint} */ x.d, x.c FROM {from} LIMIT 100"),
            format!("SELECT z.c * 3, z.d / 3 FROM {limit}"),
            format!("SELECT z.c, z.d FROM {limit} WHERE z.c > 0"),
            format!("SELECT /*+ HASH_AGG() */ SUM(z.c), MIN(z.c), MAX(z.d), COUNT(DISTINCT z.c) FROM {limit}"),
            format!("SELECT /*+ HASH_AGG() */ z.c, SUM(z.d) FROM {limit} GROUP BY z.c"),
            format!("SELECT z.c * 3, z.d FROM (SELECT * FROM {limit} ORDER BY d, c LIMIT 1, 2) z"),
            format!("SELECT z.c, SUM(z.d) OVER (PARTITION BY z.c) FROM {limit}"),
            format!("SELECT id, (SELECT /*+ {hint} */ x.c FROM {from} WHERE y.v < 2) FROM t"),
        ];
        for (at, (sql, expected)) in statements.iter().zip(expected).enumerate() {
            let operators: &[_] = match at {
                0 => &[join, "Limit"],
                1 => &[join, "Limit", "Projection"],
                2 => &[join, "Limit", "Selection"],
                3 | 4 => &[join, "Limit", "HashAgg"],
                5 => &[join, "Limit", "TopN"],
                6 => &[join, "Limit", "Window"],
                // The planner picks the join of a subquery itself.
                _ => &["MaxOneRow"],
            };
            assert_eq!(rows(session, sql, operators), *expected, "{sql}");
        }
    }
}

#[test]
fn a_limit_hands_on_constants() {
    over_a_limit(
        CONSTANTS,
        [
            &["1.5 1.25", "1.5 1.25", "2.5 1.25", "2.5 1.25"],
            &[
                "3.75 0.50000",
                "3.75 0.50000",
                "3.75 0.83333",
                "3.75 0.83333",
            ],
            &["1.25 1.5", "1.25 1.5", "1.25 2.5", "1.25 2.5"],
            &["5.00 1.25 2.5 1"],
            &["1.25 8.0"],
            &["3.75 1.5", "3.75 2.5"],
            &["1.25 8.0"; 4],
            &["1 1.25", "2 1.25", "3 1.25", "4 1.25"],
        ],
    );
    ran_natively("tests_decimal_layouts::a_limit_hands_on_constants");
}

#[test]
fn a_limit_hands_on_casts() {
    over_a_limit(
        CASTS,
        [
            &["-99999999.99 0", "0.00 7", "1.50 7", "2.25 NULL"],
            &[
                "0 -33333333.330000",
                "21 0.000000",
                "21 0.500000",
                "NULL 0.750000",
            ],
            &["7 0.00", "7 1.50"],
            &["14 0 2.25 2"],
            &["0 -99999999.99", "7 1.50", "NULL 2.25"],
            &["21 0.00", "21 1.50"],
            &["0 -99999999.99", "7 1.50", "7 1.50", "NULL 2.25"],
            &["1 7", "2 7", "3 7", "4 7"],
        ],
    );
    ran_natively("tests_decimal_layouts::a_limit_hands_on_casts");
}

#[test]
fn a_limit_hands_on_quotients() {
    over_a_limit(
        QUOTIENTS,
        [
            &[
                "-33333333.330000 0.0000",
                "0.000000 0.0010",
                "0.500000 0.0010",
                "0.750000 NULL",
            ],
            &[
                "0.0000 -11111111.1100000000",
                "0.0030 0.0000000000",
                "0.0030 0.1666666667",
                "NULL 0.2500000000",
            ],
            &["0.0010 0.000000", "0.0010 0.500000"],
            &["0.0020 0.0000 0.750000 2"],
            &[
                "0.0000 -33333333.330000",
                "0.0010 0.500000",
                "NULL 0.750000",
            ],
            &["0.0030 0.000000", "0.0030 0.500000"],
            &[
                "0.0000 -33333333.330000",
                "0.0010 0.500000",
                "0.0010 0.500000",
                "NULL 0.750000",
            ],
            &["1 0.0010", "2 0.0010", "3 0.0010", "4 0.0010"],
        ],
    );
    ran_natively("tests_decimal_layouts::a_limit_hands_on_quotients");
}

#[test]
fn an_aggregate_and_a_union_all_below() {
    let mut session = session(5);
    let mut check = |sql: &str, operators: &[&str], expected: &[&str]| {
        assert_eq!(rows(&mut session, sql, operators), expected, "{sql}");
    };
    for (lower, projected, grouped, summed, united) in [
        (
            CONSTANTS,
            &["3.75 7.5"][..],
            &["1.25 2 1.25"][..],
            &["1.25 10.00 1.25"][..],
            &[
                "3.75", "3.75", "3.75", "3.75", "4.50", "4.50", "7.50", "7.50",
            ][..],
        ),
        (
            CASTS,
            &["0 -299999999.97", "21 4.50", "NULL 6.75"],
            &["0 1 0", "7 2 7", "NULL 1 NULL"],
            &["0 0 0", "7 28 7", "NULL NULL NULL"],
            &[
                "-299999999.97",
                "0.00",
                "0.00",
                "21.00",
                "21.00",
                "4.50",
                "6.75",
                "NULL",
            ],
        ),
    ] {
        check(
            &format!(
                "SELECT k * 3, m * 3 FROM (SELECT c k, MAX(d) m FROM ({lower}) x GROUP BY c) z"
            ),
            &["HashAgg", "Projection"],
            projected,
        );
        check(
            &format!("SELECT m, COUNT(*), MIN(k) FROM (SELECT c k, MAX(c) m FROM ({lower}) x GROUP BY c, d) z GROUP BY m"),
            &["HashAgg"],
            grouped,
        );
        let union = |other: &str| {
            format!("(SELECT c FROM ({lower}) x UNION ALL SELECT {other} FROM ({lower}) y) z")
        };
        check(
            &format!("SELECT c, SUM(c), MAX(c) FROM {} GROUP BY c", union("c")),
            &["HashAgg"],
            summed,
        );
        check(&format!("SELECT c * 3 FROM {}", union("d")), &[], united);
    }
    ran_natively("tests_decimal_layouts::an_aggregate_and_a_union_all_below");
}

/// Go hands up a constant that LAG and LEAD copy with the digits it has. The
/// column beside it is an integer or nine words.
#[test]
fn a_constant_of_lag_keeps_its_own_digits() {
    let mut session = session(1);
    for (lower, expected) in [
        (
            "SELECT id, CAST(a AS DECIMAL(24,2)) c FROM t",
            ["1 7.00 1.00", "2 1 7.00", "3 1 7.00", "4 1 NULL"],
        ),
        (
            "SELECT id, a / 4 c FROM t",
            ["1 1.7500 1.0000", "2 1 1.7500", "3 1 1.7500", "4 1 NULL"],
        ),
    ] {
        let sql = format!("SELECT id, LAG(1, 1, c) OVER w, LAG(c, 1, 1) OVER w FROM ({lower}) x WINDOW w AS (ORDER BY id)");
        assert_eq!(rows(&mut session, &sql, &["Window"]), expected, "{sql}");
        // Without one form for the constant and the column, the Window would
        // start a fragment of its own.
        let plan = row_text(session.run(&format!("EXPLAIN ANALYZE {sql}")));
        let fragments = plan
            .iter()
            .filter(|row| row.concat().contains("boundary:{"));
        let on = tidb_config::config_tree::config::global_tiforth_enabled();
        assert_eq!(fragments.count(), usize::from(on), "{plan:?}");
    }
    ran_natively("tests_decimal_layouts::a_constant_of_lag_keeps_its_own_digits");
}

/// Go rounds a window's SUM in the running total itself: the next frame adds
/// the entering values to the rounded total and subtracts the leaving ones,
/// with the digits they have. A SUM so depends on the frames before it, until
/// a frame without a row or the next partition. The operator above reads the
/// rounded SUM, AVG, MIN or MAX. The rows are Go's.
#[test]
fn a_window_sum_continues_from_its_rounded_total() {
    for tasks in [5, 1] {
        let mut session = session(tasks);
        for sql in [
            "CREATE TABLE w (id BIGINT PRIMARY KEY, p BIGINT, k BIGINT, a BIGINT)",
            "INSERT INTO w VALUES (1,1,1,1), (2,1,2,1), (3,1,2,2), (4,1,3,NULL), (5,1,9,NULL), (6,1,10,1), (7,1,10,2), (8,1,11,-1), (9,2,1,1), (10,2,2,1)",
        ] {
            session.run(sql).unwrap();
        }
        for (window, expected) in [
            (
                "ORDER BY id",
                [
                    "1 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "2 0.6666 1.9998 0.99999999 0.9999 0.9999",
                    "3 1.3333 3.9999 1.33333332 0.9999 2.0001",
                    "4 1.3333 3.9999 1.33333332 0.9999 2.0001",
                    "5 1.3333 3.9999 1.33333332 0.9999 2.0001",
                    "6 1.6666 4.9998 1.25000001 0.9999 2.0001",
                    "7 2.3333 6.9999 1.40000001 0.9999 2.0001",
                    "8 2.0000 6.0000 0.99999999 -0.9999 2.0001",
                    "9 2.3333 6.9999 0.99999999 -0.9999 2.0001",
                    "10 2.6666 7.9998 0.99999999 -0.9999 2.0001",
                ],
            ),
            (
                "ORDER BY k",
                [
                    "1 0.6667 2.0001 0.99999999 0.9999 0.9999",
                    "2 2.0000 6.0000 1.20000000 0.9999 2.0001",
                    "3 2.0000 6.0000 1.20000000 0.9999 2.0001",
                    "4 2.0000 6.0000 1.20000000 0.9999 2.0001",
                    "5 2.0000 6.0000 1.20000000 0.9999 2.0001",
                    "6 3.0000 9.0000 1.28571429 0.9999 2.0001",
                    "7 3.0000 9.0000 1.28571429 0.9999 2.0001",
                    "8 2.6667 8.0001 0.99999999 -0.9999 2.0001",
                    "9 0.6667 2.0001 0.99999999 0.9999 0.9999",
                    "10 2.0000 6.0000 1.20000000 0.9999 2.0001",
                ],
            ),
            (
                "PARTITION BY p ORDER BY id",
                [
                    "1 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "2 0.6666 1.9998 0.99999999 0.9999 0.9999",
                    "3 1.3333 3.9999 1.33333332 0.9999 2.0001",
                    "4 1.3333 3.9999 1.33333332 0.9999 2.0001",
                    "5 1.3333 3.9999 1.33333332 0.9999 2.0001",
                    "6 1.6666 4.9998 1.25000001 0.9999 2.0001",
                    "7 2.3333 6.9999 1.40000001 0.9999 2.0001",
                    "8 2.0000 6.0000 0.99999999 -0.9999 2.0001",
                    "9 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "10 0.6666 1.9998 0.99999999 0.9999 0.9999",
                ],
            ),
            (
                "PARTITION BY p ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW",
                [
                    "1 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "2 0.6666 1.9998 0.99999999 0.9999 0.9999",
                    "3 0.9999 2.9997 1.50000000 0.9999 2.0001",
                    "4 0.6666 1.9998 2.00000001 2.0001 2.0001",
                    "5 NULL NULL NULL NULL NULL",
                    "6 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "7 1.0000 3.0000 1.50000000 0.9999 2.0001",
                    "8 0.3333 0.9999 0.50000001 -0.9999 2.0001",
                    "9 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "10 0.6666 1.9998 0.99999999 0.9999 0.9999",
                ],
            ),
            (
                "PARTITION BY p ORDER BY id ROWS BETWEEN CURRENT ROW AND CURRENT ROW",
                [
                    "1 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "2 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "3 0.6666 1.9998 2.00000001 2.0001 2.0001",
                    "4 NULL NULL NULL NULL NULL",
                    "5 NULL NULL NULL NULL NULL",
                    "6 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "7 0.6666 1.9998 2.00000001 2.0001 2.0001",
                    "8 -0.3334 -1.0002 -0.99999999 -0.9999 -0.9999",
                    "9 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "10 0.3333 0.9999 0.99999999 0.9999 0.9999",
                ],
            ),
            (
                "PARTITION BY p ORDER BY id ROWS BETWEEN 3 PRECEDING AND 2 PRECEDING",
                [
                    "1 NULL NULL NULL NULL NULL",
                    "2 NULL NULL NULL NULL NULL",
                    "3 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "4 0.6666 1.9998 0.99999999 0.9999 0.9999",
                    "5 0.9999 2.9997 1.50000000 0.9999 2.0001",
                    "6 0.6666 1.9998 2.00000001 2.0001 2.0001",
                    "7 NULL NULL NULL NULL NULL",
                    "8 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "9 NULL NULL NULL NULL NULL",
                    "10 NULL NULL NULL NULL NULL",
                ],
            ),
            (
                "PARTITION BY p ORDER BY k RANGE BETWEEN 2 PRECEDING AND 1 PRECEDING",
                [
                    "1 NULL NULL NULL NULL NULL",
                    "2 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "3 0.3333 0.9999 0.99999999 0.9999 0.9999",
                    "4 1.3333 3.9999 1.33333332 0.9999 2.0001",
                    "5 NULL NULL NULL NULL NULL",
                    "6 NULL NULL NULL NULL NULL",
                    "7 NULL NULL NULL NULL NULL",
                    "8 1.0000 3.0000 1.50000000 0.9999 2.0001",
                    "9 NULL NULL NULL NULL NULL",
                    "10 0.3333 0.9999 0.99999999 0.9999 0.9999",
                ],
            ),
            (
                "PARTITION BY p ORDER BY id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING",
                [
                    "1 2.0000 6.0000 0.99999999 -0.9999 2.0001",
                    "2 1.6667 5.0001 0.99999999 -0.9999 2.0001",
                    "3 1.3334 4.0002 0.99999999 -0.9999 2.0001",
                    "4 0.6667 2.0001 0.66666666 -0.9999 2.0001",
                    "5 0.6667 2.0001 0.66666666 -0.9999 2.0001",
                    "6 0.6667 2.0001 0.66666666 -0.9999 2.0001",
                    "7 0.3334 1.0002 0.50000001 -0.9999 2.0001",
                    "8 -0.3333 -0.9999 -0.99999999 -0.9999 -0.9999",
                    "9 0.6667 2.0001 0.99999999 0.9999 0.9999",
                    "10 0.3334 1.0002 0.99999999 0.9999 0.9999",
                ],
            ),
        ] {
            let sql = format!(
                "SELECT id, SUM(a / 3) OVER w, SUM(a / 3) OVER w * 3, AVG(a / 3) OVER w * 3, MIN(a / 3) OVER w * 3, MAX(a / 3) OVER w * 3 FROM w WINDOW w AS ({window})"
            );
            let mut expected = expected.map(str::to_owned);
            expected.sort();
            assert_eq!(rows(&mut session, &sql, &["Window"]), expected, "{sql}");
        }
    }
    ran_natively("tests_decimal_layouts::a_window_sum_continues_from_its_rounded_total");
}
