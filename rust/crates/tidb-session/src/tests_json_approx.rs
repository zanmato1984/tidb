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

//! JSON_ARRAYAGG, JSON_OBJECTAGG, APPROX_COUNT_DISTINCT and
//! APPROX_PERCENTILE on the TiForth HashAgg (#refine:#203). Expected rows
//! and errors are Go TiDB 455ad14a's.

use crate::tests_support::{assert_err, assert_tiforth_route, row_text};
use crate::Session;

fn fixture() -> Session {
    let mut session = Session::new();
    for sql in [
        "CREATE TABLE a (id BIGINT PRIMARY KEY, k BIGINT, \
         s VARCHAR(10) CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci, \
         u BIGINT UNSIGNED, d DECIMAL(10,2), f DOUBLE, t DATETIME(3), y YEAR, \
         e ENUM('z','b','a'), j JSON, c BINARY(3))",
        "INSERT INTO a VALUES \
         (1, 1, 'b', 7, 1.50, 0.5, '2024-01-02 03:04:05.678', 2001, 'z', '[1]', 'x'), \
         (2, 1, 'a', 5, -2.25, -1, '2020-01-01 00:00:00', 1999, 'b', NULL, 'y'), \
         (3, 1, 'b', NULL, NULL, NULL, NULL, NULL, NULL, '{\"q\": null}', NULL), \
         (4, 2, 'B', 18446744073709551615, 10, 2.5, '1999-12-31 00:00:00', 2030, 'a', '7', 'z'), \
         (5, 2, 'b', 1, 9.99, 1e300, '2024-02-29 00:00:00', 1970, 'a', '\"w\"', 'zz')",
    ] {
        session.run(sql).unwrap();
    }
    session
}

fn workers(session: &mut Session, concurrency: u32) {
    for stage in ["partial", "final"] {
        session
            .run(&format!(
                "SET tidb_hashagg_{stage}_concurrency={concurrency}"
            ))
            .unwrap();
    }
}

/// The calls whose result does not depend on the order in which workers
/// merge their groups.
const ANY_ORDER: &[(&str, [&str; 2])] = &[
    // Keys compare as bytes: 'b' and 'B' are two members.
    (
        "JSON_OBJECTAGG(id, s)",
        [
            r#"{"1": "b", "2": "a", "3": "b"}"#,
            r#"{"4": "B", "5": "b"}"#,
        ],
    ),
    (
        "JSON_OBJECTAGG(id, d)",
        [
            r#"{"1": 1.5, "2": -2.25, "3": null}"#,
            r#"{"4": 10.0, "5": 9.99}"#,
        ],
    ),
    (
        "JSON_OBJECTAGG(CONCAT(id, s), j)",
        [
            r#"{"1b": [1], "2a": null, "3b": {"q": null}}"#,
            r#"{"4B": 7, "5b": "w"}"#,
        ],
    ),
    (
        "JSON_OBJECTAGG(id, t)",
        [
            r#"{"1": "2024-01-02 03:04:05.678000", "2": "2020-01-01 00:00:00.000000", "3": null}"#,
            r#"{"4": "1999-12-31 00:00:00.000000", "5": "2024-02-29 00:00:00.000000"}"#,
        ],
    ),
    ("APPROX_COUNT_DISTINCT(s)", ["2", "1"]),
    ("APPROX_COUNT_DISTINCT(u)", ["2", "2"]),
    ("APPROX_COUNT_DISTINCT(s, d)", ["2", "2"]),
    ("APPROX_COUNT_DISTINCT(DISTINCT e)", ["2", "1"]),
    ("APPROX_PERCENTILE(id, 50)", ["2", "4"]),
    ("APPROX_PERCENTILE(id, 100)", ["3", "5"]),
    ("APPROX_PERCENTILE(DISTINCT d, 50)", ["-2.25", "9.99"]),
    ("APPROX_PERCENTILE(d, 51)", ["1.50", "10.00"]),
    ("APPROX_PERCENTILE(f, 50)", ["-1", "2.5"]),
    // Go ranks and returns the signed word of an unsigned value.
    ("APPROX_PERCENTILE(u, 50)", ["5", "-1"]),
    (
        "APPROX_PERCENTILE(t, 50)",
        ["2020-01-01 00:00:00.000", "1999-12-31 00:00:00.000"],
    ),
    ("APPROX_PERCENTILE(y, 50)", ["1999", "1970"]),
    ("APPROX_PERCENTILE(s, 50)", ["NULL", "NULL"]),
];

#[test]
fn grouped_and_scalar_calls_return_go_rows() {
    let mut session = fixture();
    for concurrency in [1, 4] {
        workers(&mut session, concurrency);
        for (call, expected) in ANY_ORDER {
            let sql = format!("SELECT /*+ HASH_AGG() */ k, {call} FROM a GROUP BY k ORDER BY k");
            let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(&sql));
            assert_eq!(
                row_text(result),
                [["1", expected[0]], ["2", expected[1]]],
                "{call} concurrency {concurrency}"
            );
            assert_tiforth_route(&routes, "HashAgg");
            let scalar = format!("SELECT {call} FROM a WHERE k = 2");
            assert_eq!(
                row_text(session.run(&scalar)),
                [[expected[1]]],
                "{scalar} concurrency {concurrency}"
            );
        }
    }
}

/// One worker reads the rows in key order, which JSON_ARRAYAGG keeps and
/// which decides the last value of a repeated key.
#[test]
fn a_serial_plan_keeps_the_input_order() {
    let mut session = fixture();
    workers(&mut session, 1);
    for (call, expected) in [
        ("JSON_ARRAYAGG(s)", [r#"["b", "a", "b"]"#, r#"["B", "b"]"#]),
        ("JSON_ARRAYAGG(d)", ["[1.5, -2.25, null]", "[10.0, 9.99]"]),
        (
            "JSON_ARRAYAGG(u)",
            ["[7, 5, null]", "[18446744073709551615, 1]"],
        ),
        (
            "JSON_ARRAYAGG(j)",
            [r#"[[1], null, {"q": null}]"#, r#"[7, "w"]"#],
        ),
        (
            "JSON_ARRAYAGG(c)",
            [
                r#"["base64:type254:eAAA", "base64:type254:eQAA", null]"#,
                r#"["base64:type254:egAA", "base64:type254:enoA"]"#,
            ],
        ),
        (
            "JSON_OBJECTAGG(s, id)",
            [r#"{"a": 2, "b": 3}"#, r#"{"B": 4, "b": 5}"#],
        ),
    ] {
        let sql = format!(
            "SELECT /*+ HASH_AGG() */ k, {call} FROM a USE INDEX(PRIMARY) \
                 GROUP BY k ORDER BY k"
        );
        let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(&sql));
        assert_eq!(
            row_text(result),
            [["1", expected[0]], ["2", expected[1]]],
            "{call}"
        );
        assert_tiforth_route(&routes, "HashAgg");
    }
    assert_eq!(
        row_text(session.run(
            "SELECT JSON_ARRAYAGG(id), JSON_OBJECTAGG(s, id), APPROX_COUNT_DISTINCT(id), \
                 APPROX_PERCENTILE(id, 50) FROM a WHERE id > 9"
        )),
        [["NULL", "NULL", "0", "NULL"]]
    );
}

#[test]
fn json_aggregates_raise_go_errors() {
    let mut session = fixture();
    for sql in [
        "SELECT /*+ HASH_AGG() */ k, JSON_OBJECTAGG(u, id) FROM a GROUP BY k",
        "SELECT /*+ HASH_AGG() */ JSON_OBJECTAGG(NULL, id) FROM a",
        "SELECT /*+ HASH_AGG() */ JSON_OBJECTAGG(x, id) \
         FROM (SELECT NULL AS x, id FROM a LIMIT 5) n",
    ] {
        let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(sql));
        assert_err(
            result,
            3158,
            "JSON documents may not contain NULL member names.",
        );
        assert_tiforth_route(&routes, "HashAgg");
    }
    // StreamAgg finishes one group after another: a LIMIT that the groups
    // before the failing one satisfy hides its error.
    let stream = "SELECT /*+ STREAM_AGG() */ k, JSON_OBJECTAGG(IF(id = 5, NULL, id), s) FROM a GROUP BY k LIMIT";
    let (result, routes) =
        tidb_executor::driver::capture_routes(|| session.run(&format!("{stream} 1")));
    assert_eq!(
        row_text(result),
        [["1", r#"{"1": "b", "2": "a", "3": "b"}"#]]
    );
    assert_tiforth_route(&routes, "StreamAgg");
    assert_err(
        session.run(&format!("{stream} 2")),
        3158,
        "JSON documents may not contain NULL member names.",
    );
    // The same for a key whose length is checked when its group's result is
    // written, after the chunk's later groups took their rows.
    let stream = "SELECT /*+ STREAM_AGG() */ id, \
         JSON_OBJECTAGG(IF(id = 2, REPEAT('x', 65536), s), k) FROM a GROUP BY id LIMIT";
    assert_eq!(
        row_text(session.run(&format!("{stream} 1"))),
        [["1", r#"{"b": 1}"#]]
    );
    assert_err(
        session.run(&format!("{stream} 2")),
        8129,
        "TiDB does not yet support JSON objects with the key length >= 65536",
    );
    // An argument is evaluated below the aggregate, a chunk at a time: its
    // error reaches a LIMIT that the groups before the failing row satisfy.
    assert_err(
        session.run("SELECT /*+ STREAM_AGG() */ u, SUM(u * 2) FROM a GROUP BY u LIMIT 2"),
        1690,
        "BIGINT UNSIGNED value is out of range in '(test.a.u * 2)'",
    );
    assert_err(
        session.run("SELECT JSON_OBJECTAGG(c, id) FROM a WHERE id = 1"),
        3144,
        "Cannot create a JSON value from a string with CHARACTER SET 'binary'.",
    );
    for call in ["JSON_ARRAYAGG(e)", "JSON_OBJECTAGG(id, e)"] {
        assert_err(
            session.run(&format!("SELECT {call} FROM a WHERE id = 2")),
            8067,
            "JSON_OBJECTAGG: unsupported second argument type b",
        );
        // Only a value that is not NULL is refused.
        session
            .run(&format!("SELECT {call} FROM a WHERE id = 3"))
            .unwrap();
    }
}

/// Go checks the percentage where it plans. A cached plan takes a later
/// execution's: one over 100 selects the last value.
#[test]
fn a_cached_plan_takes_each_executions_percentage() {
    let mut session = fixture();
    session
        .run(
            "PREPARE p FROM 'SELECT /*+ HASH_AGG() */ k, APPROX_PERCENTILE(id, ?) \
                 FROM a GROUP BY k ORDER BY k'",
        )
        .unwrap();
    for (percent, expected) in [(50, ["2", "4"]), (100, ["3", "5"]), (1000, ["3", "5"])] {
        session.run(&format!("SET @p = {percent}")).unwrap();
        let (result, routes) =
            tidb_executor::driver::capture_routes(|| session.run("EXECUTE p USING @p"));
        assert_eq!(
            row_text(result),
            [["1", expected[0]], ["2", expected[1]]],
            "{percent}"
        );
        assert_tiforth_route(&routes, "HashAgg");
    }
    assert_eq!(
        row_text(session.run("SELECT @@last_plan_from_cache")),
        [["1"]]
    );
    for (percent, text) in [
        ("0", "Percentage value 0 is out of range [1, 100]"),
        ("-1", "Percentage value -1 is out of range [1, 100]"),
        ("NULL", "APPROX_PERCENTILE: Percentage value cannot be NULL"),
    ] {
        session.run(&format!("SET @p = {percent}")).unwrap();
        assert_err(session.run("EXECUTE p USING @p"), 1105, text);
    }
}

/// DECIMAL quotients keep digits past their scale. A JSON member rounds them
/// as Go's `MyDecimal.ToFloat64`; a percentile keeps them for its parent.
/// BIT values are opaque.
#[test]
fn hidden_digits_and_bit_values_follow_go() {
    let mut session = Session::new();
    for sql in [
        "CREATE TABLE x (id BIGINT PRIMARY KEY, a DECIMAL(10,0), b BIT(10), k LONGTEXT)",
        "INSERT INTO x VALUES (1, 1, b'1010000001', 'a'), \
             (2, 2, b'1', REPEAT('k', 65536)), (3, 5, NULL, 'c')",
    ] {
        session.run(sql).unwrap();
    }
    workers(&mut session, 1);
    for (call, expected) in [
        ("JSON_ARRAYAGG(a / 6)", "[0.1667, 0.3333, 0.8333]"),
        (
            "JSON_OBJECTAGG(id, a / 6)",
            r#"{"1": 0.1667, "2": 0.3333, "3": 0.8333}"#,
        ),
        ("APPROX_PERCENTILE(a / 6, 50)", "0.3333"),
        ("APPROX_PERCENTILE(a / 6, 50) * 3", "1.0000"),
        (
            "JSON_ARRAYAGG(b)",
            r#"["base64:type16:AoE=", "base64:type16:AAE=", null]"#,
        ),
        (
            "JSON_OBJECTAGG(id, b)",
            r#"{"1": "base64:type16:AoE=", "2": "base64:type16:AAE=", "3": null}"#,
        ),
    ] {
        let sql = format!("SELECT /*+ HASH_AGG() */ {call} FROM x");
        let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(&sql));
        assert_eq!(row_text(result), [[expected]], "{call}");
        assert_tiforth_route(&routes, "HashAgg");
    }
    assert_err(
        session.run("SELECT /*+ HASH_AGG() */ JSON_OBJECTAGG(k, id) FROM x"),
        8129,
        "TiDB does not yet support JSON objects with the key length >= 65536",
    );
}
