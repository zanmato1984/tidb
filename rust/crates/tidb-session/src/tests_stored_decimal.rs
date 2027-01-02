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

//! TiForth reads a stored DECIMAL as an integer at its column's scale
//! (#refine:#339), and a value with more digits than the column declares is an
//! internal error. Each way a table or an index can hand a DECIMAL up is read
//! here, so that none meets that error. Expected values are computed by hand;
//! each test holds with the switch on and off.

use crate::tests_support::{assert_tiforth_route, ran_natively, row_text, warnings_of};
use crate::Session;

/// The rows of `sql`, whose `operators` run in TiForth.
fn read(session: &mut Session, sql: &str, operators: &[&str]) -> Vec<String> {
    let (rows, routes) = tidb_executor::driver::capture_routes(|| row_text(session.run(sql)));
    let switched_on = routes.iter().any(|route| route.engine == "tiforth");
    for operator in operators {
        // The native Union has no route of its own.
        if *operator == "Union" && !switched_on {
            continue;
        }
        assert_tiforth_route(&routes, operator);
    }
    rows.iter().map(|row| row.join(" ")).collect()
}

fn session(setup: &[&str]) -> Session {
    let mut session = Session::new();
    for sql in setup {
        session
            .run(sql)
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
    }
    session
}

/// `d` fits a word, `w` 128 bits and `x` neither.
const TABLE: &str = "CREATE TABLE t (id BIGINT PRIMARY KEY, d DECIMAL(10,4), w DECIMAL(38,10), x DECIMAL(65,30), KEY dwx (d, w, x))";

#[test]
fn a_column_added_later_reads_its_default_on_old_rows() {
    let mut session = session(&[
        "CREATE TABLE t (id BIGINT PRIMARY KEY)",
        "INSERT INTO t VALUES (1),(2)",
        // The defaults have fewer digits than their columns.
        "ALTER TABLE t ADD COLUMN d DECIMAL(10,4) NOT NULL DEFAULT 1.5",
        "ALTER TABLE t ADD COLUMN w DECIMAL(38,10) DEFAULT '-7'",
        "ALTER TABLE t ADD COLUMN x DECIMAL(65,30) DEFAULT 12345678901234567890.25",
        "ALTER TABLE t ADD COLUMN n DECIMAL(10,4)",
        // One that its column rounds.
        "ALTER TABLE t ADD COLUMN r DECIMAL(5,1) DEFAULT 2.25",
        "INSERT INTO t (id, d) VALUES (3, 0.0001)",
    ]);
    let own = "12345678901234567890.250000000000000000000000000000";
    let twice = "24691357802469135780.500000000000000000000000000000";
    assert_eq!(
        read(
            &mut session,
            "SELECT d, d * 2, w, w * 2, x, x * 2, n, n * 2, r, r * 2 FROM t ORDER BY id",
            &["Projection"],
        ),
        [
            format!("1.5000 3.0000 -7.0000000000 -14.0000000000 {own} {twice} NULL NULL 2.3 4.6"),
            format!("1.5000 3.0000 -7.0000000000 -14.0000000000 {own} {twice} NULL NULL 2.3 4.6"),
            format!("0.0001 0.0002 -7.0000000000 -14.0000000000 {own} {twice} NULL NULL 2.3 4.6"),
        ]
    );
}

#[test]
fn a_changed_column_reads_its_new_type() {
    let mut session = session(&[
        "CREATE TABLE t (id BIGINT PRIMARY KEY, d DECIMAL(10,4))",
        "INSERT INTO t VALUES (1, 1.2345), (2, -99.9950), (3, NULL)",
    ]);
    for (ty, expected) in [
        (
            "DECIMAL(20,6)",
            ["1.234500 2.469000", "-99.995000 -199.990000"],
        ),
        ("DECIMAL(6,2)", ["1.23 2.46", "-100.00 -200.00"]),
        ("DECIMAL(9,0)", ["1 2", "-100 -200"]),
    ] {
        session
            .run(&format!("ALTER TABLE t MODIFY COLUMN d {ty}"))
            .unwrap();
        let rows = read(
            &mut session,
            "SELECT d, d * 2 FROM t ORDER BY id",
            &["Projection"],
        );
        assert_eq!(rows[..2], expected, "{ty}");
        assert_eq!(rows[2], "NULL NULL", "{ty}");
    }
}

/// The values an INSERT rounds, pads and takes from a computed value of more
/// digits, read from the table and from the index.
#[test]
fn an_index_and_a_table_hand_up_what_the_column_declares() {
    let mut session = session(&[
        TABLE,
        "INSERT INTO t VALUES (1, 1.23455, 1, 0.1), (2, -0.0, -0.0, -0.0), (3, NULL, NULL, NULL)",
        "INSERT INTO t VALUES (4, 999999.9999, 9999999999999999999999999999.9999999999, 99999999999999999999999999999999999.999999999999999999999999999999)",
        "INSERT INTO t SELECT 5, 2.0000 / 3, 2.0000000000 / 7, 1 / 3.000",
        "INSERT INTO t VALUES (6, '1e-4', '1e27', '-1e-30')",
    ]);
    let expected = [
        "1 1.2346 1.0000000000 0.100000000000000000000000000000 2.4692 2.0000000000",
        "2 0.0000 0.0000000000 0.000000000000000000000000000000 0.0000 0.0000000000",
        "3 NULL NULL NULL NULL NULL",
        "4 999999.9999 9999999999999999999999999999.9999999999 99999999999999999999999999999999999.999999999999999999999999999999 1999999.9998 19999999999999999999999999999.9999999998",
        "5 0.6667 0.2857142857 0.333333333000000000000000000000 1.3334 0.5714285714",
        "6 0.0001 1000000000000000000000000000.0000000000 -0.000000000000000000000000000001 0.0002 2000000000000000000000000000.0000000000",
    ];
    for hint in ["IGNORE_INDEX(t, dwx)", "USE_INDEX(t, dwx)"] {
        let sql = format!("SELECT /*+ {hint} */ id, d, w, x, d * 2, w * 2 FROM t");
        let mut rows = read(&mut session, &sql, &["Projection"]);
        rows.sort();
        assert_eq!(rows, expected, "{hint}");
    }
    // An index lookup: `id` is the handle, and `y` is in the table alone.
    session
        .run("ALTER TABLE t ADD COLUMN y INT DEFAULT 3")
        .unwrap();
    let sql = "SELECT /*+ USE_INDEX(t, dwx) */ id, d * y FROM t WHERE d > 1";
    let mut rows = read(&mut session, sql, &["Projection"]);
    rows.sort();
    assert_eq!(rows, ["1 3.7038", "4 2999999.9997"]);
}

#[test]
fn a_decimal_clustered_key_reads_from_the_handle() {
    let mut session = session(&[
        "SET tidb_enable_clustered_index = 'ON'",
        "CREATE TABLE c (d DECIMAL(10,4), w DECIMAL(38,10), a INT, PRIMARY KEY (d, w) CLUSTERED, KEY ia (a))",
        "INSERT INTO c VALUES (1.5, 2, 1), (-3, 0.5, 2), (0, 0, 3)",
    ]);
    let expected = [
        "-3.0000 0.5000000000 -6.0000 1.0000000000",
        "0.0000 0.0000000000 0.0000 0.0000000000",
        "1.5000 2.0000000000 3.0000 4.0000000000",
    ];
    for hint in ["IGNORE_INDEX(c, ia)", "USE_INDEX(c, ia)"] {
        let sql = format!("SELECT /*+ {hint} */ d, w, d * 2, w * 2 FROM c WHERE a > 0");
        let mut rows = read(&mut session, &sql, &["Projection"]);
        rows.sort();
        assert_eq!(rows, expected, "{hint}");
    }
    for sql in [
        "SELECT d, w, d * 2, w * 2 FROM c WHERE d = 1.5 AND w = 2",
        "SELECT d, w, d * 2, w * 2 FROM c WHERE (d, w) IN ((1.5, 2), (7, 7))",
    ] {
        assert_eq!(
            read(&mut session, sql, &["Projection"]),
            expected[2..],
            "{sql}"
        );
    }
}

#[test]
fn a_transaction_reads_the_decimals_it_has_not_committed() {
    let mut session = session(&[
        TABLE,
        "INSERT INTO t VALUES (1, 1, 1, 1), (2, 2, 2, 2)",
        "BEGIN",
        "INSERT INTO t VALUES (3, 3.00005, 3, 3), (4, '4', '4', '4')",
        "UPDATE t SET d = d / 3, w = w / 3, x = x / 3 WHERE id < 3",
        "INSERT INTO t (id, d) SELECT id + 4, d * 1.00001 FROM t WHERE id = 2",
    ]);
    let expected = [
        "1 0.3333 0.3333333333 0.333333333333333333333333333333 0.6666 0.6666666666",
        "2 0.6667 0.6666666667 0.666666666666666666666666666667 1.3334 1.3333333334",
        "3 3.0001 3.0000000000 3.000000000000000000000000000000 6.0002 6.0000000000",
        "4 4.0000 4.0000000000 4.000000000000000000000000000000 8.0000 8.0000000000",
        "6 0.6667 NULL NULL 1.3334 NULL",
    ];
    for hint in ["IGNORE_INDEX(t, dwx)", "USE_INDEX(t, dwx)"] {
        let sql = format!("SELECT /*+ {hint} */ id, d, w, x, d * 2, w * 2 FROM t");
        let mut rows = read(&mut session, &sql, &["Projection"]);
        rows.sort();
        assert_eq!(rows, expected, "{hint}");
    }
}

/// A NULL computes nothing: it divides by no zero and warns of none, while
/// each stored zero warns once.
#[test]
fn a_null_decimal_neither_warns_nor_overflows() {
    let mut session = session(&[
        TABLE,
        "INSERT INTO t VALUES (1, NULL, NULL, NULL), (2, 0, 0, 0), (3, 4, 4, 4)",
    ]);
    let rows = read(
        &mut session,
        "SELECT 1 / d, 1 / w, d * w, CAST(x AS SIGNED) FROM t ORDER BY id",
        &["Projection"],
    );
    assert_eq!(
        rows,
        [
            "NULL NULL NULL NULL",
            "NULL NULL 0.00000000000000 0",
            "0.2500 0.2500 16.00000000000000 4",
        ]
    );
    let warnings: Vec<_> = warnings_of(&session)
        .iter()
        .map(|(code, _)| *code)
        .collect();
    assert_eq!(warnings, [1365, 1365]);
}

/// The members that hand on what they read keep each DECIMAL as it is laid
/// out, a stored one and a computed one, over every member below them.
#[test]
fn members_that_bind_nothing_hand_both_kinds_on() {
    let mut session = session(&[
        TABLE,
        "INSERT INTO t VALUES (1, 1.5, 2.5, 3.5), (2, 1.5, 2.5, 3.5), (3, NULL, NULL, NULL)",
        "CREATE TABLE s (id BIGINT PRIMARY KEY, d DECIMAL(12,2), v BIGINT AS (id + 1) VIRTUAL)",
        "INSERT INTO s (id, d) VALUES (1, 1.5), (2, 1.5)",
    ]);
    let joined = "3.0000 1.50 2.5000000000";
    let cases: &[(&str, &[&str], &[&str])] = &[
        // Keys of two scales.
        (
            "SELECT /*+ HASH_JOIN(a, b) */ a.q, b.d, a.w FROM (SELECT d * 2 AS q, d, w FROM t WHERE x > 0) a JOIN s b ON a.d = b.d LIMIT 3",
            &["HashJoin", "Limit"],
            &[joined, joined, joined],
        ),
        (
            "SELECT /*+ MERGE_JOIN(a, b) */ a.d, b.d, a.w FROM t a JOIN s b ON a.id = b.id LIMIT 1",
            &["Limit"],
            &["1.5000 1.50 2.5000000000"],
        ),
        (
            "SELECT id, d FROM s WHERE v > 1 LIMIT 1",
            &["Limit", "Selection"],
            &["1 1.50"],
        ),
        (
            "SELECT id, (SELECT d FROM s WHERE v = 2) FROM t WHERE id = 1",
            &[],
            &["1 1.50"],
        ),
        // One branch is stored and one computed.
        (
            "SELECT u.d * 3 FROM (SELECT d FROM t WHERE x > 0 UNION ALL SELECT MAX(d) FROM t) u ORDER BY 1",
            &["Union", "StreamAgg"],
            &["4.5000", "4.5000", "4.5000"],
        ),
        // Branches of other types are cast first, natively.
        (
            "SELECT u.d * 3 FROM (SELECT d FROM t WHERE id = 1 UNION ALL SELECT d * 2 FROM t WHERE id = 1 UNION ALL SELECT d FROM s WHERE v = 2) u ORDER BY 1",
            &["Union", "Sort"],
            &["4.5000", "4.5000", "9.0000"],
        ),
        (
            "SELECT /*+ HASH_AGG() */ d, COUNT(*), SUM(w), AVG(d), MIN(x), MAX(x) FROM t GROUP BY d ORDER BY d",
            &["HashAgg"],
            &[
                "NULL 1 NULL NULL NULL NULL",
                "1.5000 2 5.0000000000 1.50000000 3.500000000000000000000000000000 3.500000000000000000000000000000",
            ],
        ),
        (
            "SELECT id, ROW_NUMBER() OVER (PARTITION BY d ORDER BY w, id), SUM(d) OVER (PARTITION BY d) FROM t ORDER BY id",
            &["Window"],
            &["1 1 3.0000", "2 2 3.0000", "3 1 NULL"],
        ),
        (
            "SELECT d, w FROM t ORDER BY w DESC, id DESC LIMIT 2",
            &[],
            &["1.5000 2.5000000000", "1.5000 2.5000000000"],
        ),
    ];
    for (sql, operators, expected) in cases {
        assert_eq!(read(&mut session, sql, operators), *expected, "{sql}");
    }
}

/// A DOUBLE made from a DECIMAL reads the digits of its cell one word after
/// the other, so the cells TiForth writes are the native ones.
#[test]
fn a_double_of_a_stored_or_computed_decimal_is_the_native_one() {
    ran_natively(
        "tests_stored_decimal::a_double_of_a_stored_or_computed_decimal_is_the_native_one",
    );
    let mut session = session(&[
        TABLE,
        "INSERT INTO t VALUES (1, 0, 0, 0), (2, 0.1, 0.1, 0.1), (3, -123456.789, 1234567890123456789012345678.1234567891, 0.000000000000000000000000000001), (4, 100000, 1000000000, 1000000000000000000)",
    ]);
    let rows = read(
        &mut session,
        "SELECT CAST(d AS DOUBLE), CAST(w AS DOUBLE), CAST(x AS DOUBLE), CAST(p AS DOUBLE), CAST(i AS DOUBLE) FROM (SELECT id, d, w, x, d * 2 AS p, CAST(id AS DECIMAL(10,0)) AS i FROM t ORDER BY d, id LIMIT 10) q ORDER BY id",
        &["TopN"],
    );
    assert_eq!(
        rows,
        [
            "0 0 0 0 1",
            "0.1 0.1 0.1 0.2 2",
            "-123456.789 1234567890123456900000000000 0.000000000000000000000000000001 -246913.578 3",
            "100000 1000000000 1000000000000000000 200000 4",
        ]
    );
}

/// A key that one side stores and the other computes has a layout on each
/// side, and the scales can differ too: the keys are compared by value, a
/// quotient with every digit it has. The rows are Go's.
#[test]
fn a_stored_key_joins_a_computed_one() {
    let mut session = session(&[
        "CREATE TABLE l (id BIGINT PRIMARY KEY, s4 DECIMAL(10,4), s2 DECIMAL(12,2), s8 DECIMAL(20,8), KEY k4 (s4), KEY k2 (s2), KEY k8 (s8))",
        "INSERT INTO l VALUES (1, 1, 1, 1), (2, 3, 3, 3), (3, 0.3333, 0.33, 0.33333333), (4, -1.5, -1.5, -0.5), (5, 0, 0, 0), (6, 9.9999, 9.99, 3.3333), (7, NULL, NULL, NULL)",
        "CREATE TABLE r (id BIGINT PRIMARY KEY, g BIGINT, d DECIMAL(10,4))",
        "INSERT INTO r VALUES (1, 1, 3), (2, 1, 1), (3, 2, -0.75), (4, 3, 0), (5, 4, 1.5), (6, 5, NULL), (7, 6, -1.5), (8, 7, 9.9999)",
    ]);
    // The key of `l`, the other key, the rows that meet, then the ids of `l`
    // whose key is IN the other keys and NOT IN them, NULL left out.
    let cases: &[(&str, &str, &[&str], &[&str], &[&str])] = &[
        (
            "s4",
            "MAX(d) q FROM r GROUP BY g",
            &[
                "2 1 3.0000 3.0000",
                "4 6 -1.5000 -1.5000",
                "5 3 0.0000 0.0000",
                "6 7 9.9999 9.9999",
            ],
            &["2", "4", "5", "6"],
            &["1", "3"],
        ),
        (
            "s2",
            "MAX(d) q FROM r GROUP BY g",
            &["2 1 3.00 3.0000", "4 6 -1.50 -1.5000", "5 3 0.00 0.0000"],
            &["2", "4", "5"],
            &["1", "3", "6"],
        ),
        (
            "s4",
            "d * 2 q FROM r",
            &[
                "2 4 3.0000 3.0000",
                "4 2 -1.5000 -1.5000",
                "5 3 0.0000 0.0000",
            ],
            &["2", "4", "5"],
            &["1", "3", "6"],
        ),
        (
            "s2",
            "d * 2 q FROM r",
            &["2 4 3.00 3.0000", "4 2 -1.50 -1.5000", "5 3 0.00 0.0000"],
            &["2", "4", "5"],
            &["1", "3", "6"],
        ),
        // 0.33333333 is not 1 / 3, which has a ninth digit. Go 455ad14a and
        // MySQL 8.4.8 return row 3 for IN. Row 3 is not met here: Go makes the
        // quotients distinct before the join, which rounds them to 8 digits,
        // and this planner joins first and makes `l.id` distinct after it.
        (
            "s8",
            "d / 3 q FROM r",
            &[
                "1 1 1.00000000 1.00000000",
                "4 6 -0.50000000 -0.50000000",
                "5 3 0.00000000 0.00000000",
                "6 7 3.33330000 3.33330000",
            ],
            &["1", "4", "5", "6"],
            &["2", "3"],
        ),
        (
            "s4",
            "d / 3 q FROM r",
            &["1 1 1.0000 1.00000000", "5 3 0.0000 0.00000000"],
            &["1", "5"],
            &["2", "3", "4", "6"],
        ),
    ];
    for tasks in [4, 1] {
        for variable in ["executor", "merge_join", "streamagg"] {
            let sql = format!("SET tidb_{variable}_concurrency = {tasks}");
            session.run(&sql).unwrap();
        }
        for (key, computed, joined, met, unmet) in cases {
            let other = format!("(SELECT g, {computed})");
            for (hint, join) in [
                ("HASH_JOIN_BUILD(l)", "HashJoin"),
                ("HASH_JOIN_BUILD(c)", "HashJoin"),
                ("MERGE_JOIN(l, c)", "MergeJoin"),
                ("INL_JOIN(l)", "IndexJoin"),
            ] {
                let sql = format!("SELECT /*+ {hint} */ l.id, c.g, l.{key}, c.q FROM l JOIN {other} c ON l.{key} = c.q");
                let mut rows = read(&mut session, &sql, &[join]);
                rows.sort();
                assert_eq!(rows, *joined, "{sql} on {tasks}");
            }
            let known = " WHERE q IS NOT NULL";
            for (within, only, expected) in [
                ("IN", known, *met),
                ("NOT IN", known, *unmet),
                ("NOT IN", "", &[]),
            ] {
                let sql = format!(
                    "SELECT id FROM l WHERE {key} {within} (SELECT q FROM {other} c{only})"
                );
                let mut rows = read(&mut session, &sql, &[]);
                rows.sort();
                assert_eq!(rows, expected, "{sql} on {tasks}");
            }
        }
        // Made distinct before the join, the quotients have 8 digits.
        let sql = "SELECT id FROM l WHERE s8 IN (SELECT DISTINCT d / 3 FROM r)";
        let mut rows = read(&mut session, sql, &[]);
        rows.sort();
        assert_eq!(rows, ["1", "3", "4", "5", "6"], "{sql} on {tasks}");
    }
}
