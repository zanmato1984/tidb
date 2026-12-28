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

//! DISTINCT aggregates and StreamAgg grouping keys of every type on TiForth
//! (#refine:#203). Expected rows are computed by hand under Go's rules.

use crate::tests_support::{assert_tiforth_route, row_text};
use crate::Session;

/// Rows 1 and 2 share every key, as do 4 and 5; 3 and 6 are NULL.
fn fixture() -> Session {
    let mut session = Session::new();
    for sql in [
        "CREATE TABLE a (id BIGINT PRIMARY KEY, k BIGINT, d DECIMAL(10,4), r DOUBLE, f FLOAT, \
         dt DATE, ts TIMESTAMP, t TIME, y YEAR, b BIT(10), e ENUM('b','a'), st SET('y','x'))",
        "INSERT INTO a VALUES \
         (1, 1, 1.5, 0.5, 0.5, '2026-01-02', '2026-01-02 03:04:05', '-01:00:00', 2001, 1, 'b', 'x,y'), \
         (2, 0, 1.5, 0.5, 0.5, '2026-01-02', '2026-01-02 03:04:05', '-01:00:00', 2001, 1, 'b', 'x,y'), \
         (3, 1, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL), \
         (4, 0, -2.25, -2, -2, '2025-12-31', '2025-12-31 03:04:05', '10:00:00', 1999, 512, 'a', ''), \
         (5, 1, 1.5, -2, -2, '2025-12-31', '2025-12-31 03:04:05', '10:00:00', 1999, 512, 'a', ''), \
         (6, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)",
    ] {
        session.run(sql).unwrap();
    }
    session
}

#[test]
fn distinct_aggregates_return_go_rows() {
    // The results of the groups k = 0 and k = 1.
    const CASES: &[(&str, [&str; 2])] = &[
        ("SUM(DISTINCT d)", ["-0.7500", "1.5000"]),
        ("AVG(DISTINCT d)", ["-0.37500000", "1.50000000"]),
        ("MAX(DISTINCT d)", ["1.5000", "1.5000"]),
        ("MIN(DISTINCT d)", ["-2.2500", "1.5000"]),
        ("SUM(DISTINCT d / 3)", ["-0.25000000", "0.50000000"]),
        ("AVG(DISTINCT d / 3)", ["-0.125000000000", "0.500000000000"]),
        ("SUM(DISTINCT k)", ["0", "1"]),
        ("SUM(DISTINCT r)", ["-1.5", "-1.5"]),
        ("AVG(DISTINCT r)", ["-0.75", "-0.75"]),
        ("SUM(DISTINCT f)", ["-1.5", "-1.5"]),
        ("MAX(DISTINCT e)", ["b", "b"]),
        // SUM keeps the digits past its scale for a parent, as in Go; the
        // others round first.
        (
            "SUM(DISTINCT d / 7) * 1000000000",
            ["-107142857.00000000", "214285714.00000000"],
        ),
        (
            "AVG(DISTINCT d / 7) * 1000000000",
            ["-53571428.500000000000", "214285714.000000000000"],
        ),
        (
            "MAX(DISTINCT d / 7) * 1000000000",
            ["214285710.00000000", "214285710.00000000"],
        ),
        (
            "MIN(DISTINCT d / 7) * 1000000000",
            ["-321428570.00000000", "214285710.00000000"],
        ),
    ];
    let mut session = fixture();
    for (hint, operator) in [("HASH_AGG()", "HashAgg"), ("STREAM_AGG()", "StreamAgg")] {
        for (call, expected) in CASES {
            let sql =
                format!("SELECT /*+ {hint} */ k, COUNT(*), {call} FROM a GROUP BY k ORDER BY k");
            let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(&sql));
            assert_eq!(
                row_text(result),
                [["0", "3", expected[0]], ["1", "3", expected[1]]],
                "{sql}"
            );
            assert_tiforth_route(&routes, operator);
        }
    }
}

#[test]
fn stream_agg_groups_every_ordered_key_type() {
    let mut session = fixture();
    for key in ["d", "r", "f", "dt", "ts", "t", "y", "b", "e", "st"] {
        let sql = format!(
            "SELECT /*+ STREAM_AGG() */ MIN(id), COUNT(*) FROM a GROUP BY {key} \
                 ORDER BY MIN(id)"
        );
        let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(&sql));
        let expected = if key == "d" {
            [["1", "3"], ["3", "2"], ["4", "1"]]
        } else {
            [["1", "2"], ["3", "2"], ["4", "2"]]
        };
        assert_eq!(row_text(result), expected, "{sql}");
        assert_tiforth_route(&routes, "StreamAgg");
    }
}

/// A StreamAgg compares every key by value where one of them is JSON; the
/// DECIMAL ones come in their working form.
#[test]
fn stream_agg_groups_a_json_key_with_a_decimal_one() {
    let mut session = fixture();
    session
        .run("CREATE TABLE jd (id BIGINT PRIMARY KEY, j JSON, d DECIMAL(10,4))")
        .unwrap();
    session
        .run(
            "INSERT INTO jd VALUES (1, '1', 1.5), (2, '1', 1.50), (3, '1', -2.25), \
             (4, NULL, 1.5), (5, '{\"a\": 1}', NULL), (6, '{\"a\": 1}', NULL)",
        )
        .unwrap();
    for keys in ["j, d", "d, j"] {
        let sql = format!(
            "SELECT /*+ STREAM_AGG() */ MIN(id), COUNT(*) FROM jd GROUP BY {keys} \
             ORDER BY MIN(id)"
        );
        let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(&sql));
        assert_eq!(
            row_text(result),
            [["1", "2"], ["3", "1"], ["4", "1"], ["5", "2"]],
            "{sql}"
        );
        assert_tiforth_route(&routes, "StreamAgg");
    }
}

/// The reader fills a virtual generated column in the rows it hands the
/// aggregate, as an argument, an ORDER BY item and a grouping key.
#[test]
fn virtual_columns_return_go_rows() {
    let mut session = Session::new();
    for sql in [
        "CREATE TABLE g (id BIGINT PRIMARY KEY, a BIGINT, k BIGINT AS (a % 2) VIRTUAL, \
         s VARCHAR(10) AS (CONCAT('v', a)) VIRTUAL)",
        "INSERT INTO g (id, a) VALUES (1, 1), (2, 2), (3, 3), (4, NULL)",
    ] {
        session.run(sql).unwrap();
    }
    for (hint, operator, call, expected) in [
        ("HASH_AGG()", "HashAgg", "MAX(s)", ["NULL", "v2", "v3"]),
        ("STREAM_AGG()", "StreamAgg", "MAX(s)", ["NULL", "v2", "v3"]),
        (
            "HASH_AGG()",
            "HashAgg",
            "GROUP_CONCAT(s ORDER BY k, s DESC)",
            ["NULL", "v2", "v3,v1"],
        ),
    ] {
        let sql = format!("SELECT /*+ {hint} */ k, COUNT(*), {call} FROM g GROUP BY k ORDER BY k");
        let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(&sql));
        assert_eq!(
            row_text(result),
            [
                ["NULL", "1", expected[0]],
                ["0", "1", expected[1]],
                ["1", "2", expected[2]]
            ],
            "{sql}"
        );
        assert_tiforth_route(&routes, operator);
    }
}

/// A key, MIN and MAX return the values they read, whatever width, scale and
/// sign their type declares.
#[test]
fn unsigned_and_scaled_columns_return_go_rows() {
    let mut session = Session::new();
    for sql in [
        "CREATE TABLE u (id BIGINT PRIMARY KEY, k BIGINT, d DECIMAL(10,2) UNSIGNED, \
         r DOUBLE UNSIGNED, f FLOAT(7,2), g DOUBLE(10,3))",
        "INSERT INTO u VALUES (1, 1, 1.50, 0.5, 1.25, 2.125), (2, 1, 1.50, 0.25, NULL, 1.375), \
         (3, 2, 2.25, 3.5, 3.75, NULL)",
    ] {
        session.run(sql).unwrap();
    }
    for (hint, operator) in [("HASH_AGG()", "HashAgg"), ("STREAM_AGG()", "StreamAgg")] {
        let sql = format!(
            "SELECT /*+ {hint} */ d, MAX(r), MIN(r), MAX(f), MIN(g), MAX(d) FROM u \
             GROUP BY d ORDER BY d"
        );
        let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(&sql));
        assert_eq!(
            row_text(result),
            [
                ["1.50", "0.5", "0.25", "1.25", "1.375", "1.50"],
                ["2.25", "3.5", "3.5", "3.75", "NULL", "2.25"]
            ],
            "{sql}"
        );
        assert_tiforth_route(&routes, operator);
    }
    // SUM and AVG keep the scale in the type of their result.
    assert_eq!(
        row_text(session.run("SELECT SUM(f), AVG(g) FROM u")),
        [["5", "1.75"]]
    );
}

/// Go reads a YEAR, BIT or ENUM column as an integer in the BIT functions,
/// without a cast. The native functions refuse a BIT or ENUM value
/// (#refine:#278), so this fails with the switch off.
#[test]
fn uncast_bit_aggregates_return_go_rows() {
    let mut session = fixture();
    let sql = "SELECT BIT_OR(y), BIT_OR(b), BIT_OR(e), BIT_AND(y), BIT_XOR(b) \
               FROM (SELECT * FROM a LIMIT 9) s";
    assert_eq!(
        row_text(session.run(sql)),
        [["2015", "513", "3", "1985", "0"]]
    );
}

/// Go reads an ENUM or SET key of JSON_OBJECTAGG as its name, without a cast.
#[test]
fn uncast_json_object_keys_return_go_rows() {
    let mut session = fixture();
    let sql = "SELECT JSON_OBJECTAGG(e, id), JSON_OBJECTAGG(st, id) FROM a WHERE id IN (1, 4)";
    assert_eq!(
        row_text(session.run(sql)),
        [[r#"{"a": 4, "b": 1}"#, r#"{"": 4, "y,x": 1}"#]]
    );
}
