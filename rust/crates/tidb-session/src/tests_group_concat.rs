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

//! GROUP_CONCAT on the TiForth HashAgg (#refine:#203): DISTINCT, ORDER BY,
//! computed, constant and ENUM arguments, and the cut at
//! `group_concat_max_len`. Expected rows and warnings are Go TiDB
//! 455ad14a's. Every ORDER BY places all rows, so the text does not depend
//! on how equal keys are ordered.

use crate::tests_support::{assert_tiforth_route, row_text};
use crate::Session;

fn fixture() -> Session {
    let mut session = Session::new();
    for sql in [
        "CREATE TABLE g (id BIGINT PRIMARY KEY, k BIGINT, \
         s VARCHAR(10) CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci, \
         e ENUM('z','b','a'), n BIGINT, j JSON, b BIT(16), d DECIMAL(10,2))",
        "INSERT INTO g VALUES \
         (1, 1, 'b', 'z', 3, '5', 0x0200, 10.00), \
         (2, 1, 'a', 'b', NULL, NULL, 0x0003, -2.50), \
         (3, 1, NULL, 'a', 1, '-1', 0x0000, NULL), \
         (4, 2, 'B', 'a', 10, '7', NULL, 9.99), \
         (5, 2, 'b', 'b', 9, '1', 0x0001, -0.03), \
         (6, 2, '', 'z', 8, NULL, 0x0002, 10.00)",
    ] {
        session.run(sql).unwrap();
    }
    session
}

fn warnings(session: &Session) -> Vec<(u16, String)> {
    session
        .warnings()
        .iter()
        .map(|w| (w.code(), w.message().to_owned()))
        .collect()
}

fn cut(column: &str) -> (u16, String) {
    let text = format!("Some rows were cut by GROUPCONCAT(test.g.{column})");
    (1260, text)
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

#[test]
fn every_form_returns_go_rows() {
    const CASES: &[(&str, [&str; 2])] = &[
        // A NULL sorts first, so last when descending.
        (
            "GROUP_CONCAT(s ORDER BY n DESC SEPARATOR '-')",
            ["b-a", "B-b-"],
        ),
        (
            "GROUP_CONCAT(id, ':', s ORDER BY id)",
            ["1:b,2:a", "4:B,5:b,6:"],
        ),
        ("GROUP_CONCAT(id ORDER BY -id)", ["3,2,1", "6,5,4"]),
        ("GROUP_CONCAT(id ORDER BY n % 2, id)", ["2,1,3", "4,6,5"]),
        ("GROUP_CONCAT(id, NULL ORDER BY id)", ["NULL", "NULL"]),
        // An empty string comes before every other one.
        ("GROUP_CONCAT(DISTINCT s ORDER BY s)", ["a,b", ",B"]),
        ("GROUP_CONCAT(DISTINCT s ORDER BY s DESC)", ["b,a", "B,"]),
        ("GROUP_CONCAT(DISTINCT 'x' ORDER BY id)", ["x", "x"]),
        (
            "GROUP_CONCAT(x'41', id ORDER BY id)",
            ["A1,A2,A3", "A4,A5,A6"],
        ),
        // The planner runs the subquery, whose value is an ENUM.
        (
            "GROUP_CONCAT((SELECT e FROM g WHERE id = 2), id ORDER BY id)",
            ["b1,b2,b3", "b4,b5,b6"],
        ),
        // ENUM keys compare their labels, not their numbers.
        ("GROUP_CONCAT(e ORDER BY e)", ["a,b,z", "a,b,z"]),
        (
            "GROUP_CONCAT(DISTINCT e ORDER BY e DESC)",
            ["z,b,a", "z,b,a"],
        ),
        // BIT keys compare their bytes without leading zeros: '' < 02 00 <
        // 03. A NULL comes first.
        ("GROUP_CONCAT(id ORDER BY b)", ["3,1,2", "4,5,6"]),
        // A NULL follows every JSON value.
        ("GROUP_CONCAT(id ORDER BY j)", ["3,1,2", "5,4,6"]),
        // A DECIMAL column, and results at scales of their own.
        ("GROUP_CONCAT(id ORDER BY d)", ["3,2,1", "5,4,6"]),
        ("GROUP_CONCAT(id ORDER BY d * -1.5)", ["3,1,2", "6,4,5"]),
        ("GROUP_CONCAT(id ORDER BY d / 3 DESC)", ["1,2,3", "6,4,5"]),
    ];
    let mut session = fixture();
    for concurrency in [1, 4] {
        workers(&mut session, concurrency);
        for (call, expected) in CASES {
            let sql = format!(
                "SELECT /*+ HASH_AGG() */ k, COUNT(*), {call} FROM g GROUP BY k ORDER BY k"
            );
            let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(&sql));
            assert_eq!(
                row_text(result),
                [["1", "3", expected[0]], ["2", "3", expected[1]]],
                "{call} concurrency {concurrency}"
            );
            assert_tiforth_route(&routes, "HashAgg");
            let scalar = format!("SELECT {call} FROM g WHERE k = 1");
            assert_eq!(
                row_text(session.run(&scalar)),
                [[expected[0]]],
                "{scalar} concurrency {concurrency}"
            );
        }
    }
}

/// Each call reports its cut once, with its own first argument, however
/// many groups and workers cut it. A text of exactly the limit is whole.
#[test]
fn each_call_warns_once_with_its_own_argument() {
    let mut session = fixture();
    session.run("SET group_concat_max_len=4").unwrap();
    for concurrency in [1, 4] {
        workers(&mut session, concurrency);
        let sql = "SELECT /*+ HASH_AGG() */ k, GROUP_CONCAT(id ORDER BY id), \
                       GROUP_CONCAT(s, id ORDER BY id), GROUP_CONCAT(e ORDER BY id SEPARATOR '--') \
                       FROM g GROUP BY k ORDER BY k";
        assert_eq!(
            row_text(session.run(sql)),
            [["1", "1,2,", "b1,a", "z--b"], ["2", "4,5,", "B4,b", "a--b"]],
            "concurrency {concurrency}"
        );
        // The planner computes a cast below the aggregate, so these calls
        // name plan columns.
        let mut texts = warnings(&session);
        assert!(texts.iter().all(|(code, _)| *code == 1260), "{texts:?}");
        assert_eq!(texts.len(), 3, "{texts:?}");
        texts.sort_unstable();
        texts.dedup();
        assert_eq!(texts.len(), 3, "{texts:?}");
        let sql = "SELECT /*+ HASH_AGG() */ k, GROUP_CONCAT(s ORDER BY id SEPARATOR '----'), \
                       GROUP_CONCAT(e ORDER BY id), GROUP_CONCAT(s) FROM g GROUP BY k ORDER BY k";
        session.run(sql).unwrap();
        let mut texts = warnings(&session);
        // Calls cut at different rows warn in either order.
        texts.sort_unstable();
        assert_eq!(texts, [cut("e"), cut("s")]);
        let sql = "SELECT /*+ HASH_AGG() */ GROUP_CONCAT(e, e, 'xx' ORDER BY id) FROM g \
                       WHERE id < 2 GROUP BY k";
        assert_eq!(row_text(session.run(sql)), [["zzxx"]]);
        assert_eq!(warnings(&session), []);
    }
}

/// A cached plan runs with each execution's own limit and warns that
/// execution.
#[test]
fn a_cached_plan_reads_each_executions_limit() {
    let mut session = fixture();
    session
        .run(
            "PREPARE p FROM 'SELECT /*+ HASH_AGG() */ k, GROUP_CONCAT(e ORDER BY id) \
                 FROM g GROUP BY k ORDER BY k'",
        )
        .unwrap();
    for (limit, texts, cuts) in [
        (1024, ["z,b,a", "a,b,z"], vec![]),
        (4, ["z,b,", "a,b,"], vec![cut("e")]),
        (5, ["z,b,a", "a,b,z"], vec![]),
        (4, ["z,b,", "a,b,"], vec![cut("e")]),
    ] {
        session
            .run(&format!("SET group_concat_max_len={limit}"))
            .unwrap();
        let (result, routes) = tidb_executor::driver::capture_routes(|| session.run("EXECUTE p"));
        assert_eq!(
            row_text(result),
            [["1", texts[0]], ["2", texts[1]]],
            "limit {limit}"
        );
        assert_eq!(warnings(&session), cuts, "limit {limit}");
        assert_tiforth_route(&routes, "HashAgg");
    }
}

/// A cached plan's warning names the argument of the execution it cuts.
#[test]
fn a_cached_plan_names_each_executions_argument() {
    let mut session = fixture();
    session.run("SET group_concat_max_len=4").unwrap();
    session
        .run(
            "PREPARE p FROM 'SELECT /*+ HASH_AGG() */ k, GROUP_CONCAT(?, e ORDER BY id) \
                 FROM g GROUP BY k ORDER BY k'",
        )
        .unwrap();
    for (value, texts) in [
        ("xx", ["xxz,", "xxa,"]),
        ("yyy", ["yyyz", "yyya"]),
        ("xx", ["xxz,", "xxa,"]),
    ] {
        session.run(&format!("SET @a = '{value}'")).unwrap();
        assert_eq!(
            row_text(session.run("EXECUTE p USING @a")),
            [["1", texts[0]], ["2", texts[1]]],
            "{value}"
        );
        let warning = format!("Some rows were cut by GROUPCONCAT({value})");
        assert_eq!(warnings(&session), [(1260, warning)], "{value}");
    }
}

/// A reopened GROUP_CONCAT cuts in every round and still warns once.
#[test]
fn a_reopened_call_warns_once() {
    let sql = "SELECT o.id, (SELECT /*+ NO_DECORRELATE() */ GROUP_CONCAT(e, 'xx' ORDER BY id) \
               FROM g WHERE g.k = o.k AND g.id <> o.id) AS c FROM g o ORDER BY o.id";
    let mut session = fixture();
    session.run("SET group_concat_max_len=4").unwrap();
    assert_eq!(
        row_text(session.run(sql)),
        [
            ["1", "bxx,"],
            ["2", "zxx,"],
            ["3", "zxx,"],
            ["4", "bxx,"],
            ["5", "axx,"],
            ["6", "axx,"]
        ]
    );
    assert_eq!(warnings(&session), [cut("e")]);
}

/// A LIMIT needs only the first group, which fits. TiForth's page also holds
/// the second, whose cut leaves a warning that Go does not raise: a
/// compatibility difference (TiForth docs/requirements.md, "Functional
/// parity of host adapters").
#[test]
fn a_limit_keeps_the_warning_of_a_group_it_does_not_return() {
    let mut session = fixture();
    session.run("SET group_concat_max_len=4").unwrap();
    let sql = "SELECT /*+ STREAM_AGG() */ k, GROUP_CONCAT(IF(k = 1, 'x', 'yyyyy') ORDER BY id SEPARATOR '') FROM g GROUP BY k LIMIT 1";
    assert_eq!(row_text(session.run(sql)), [["1", "xxx"]]);
    assert_eq!(warnings(&session).len(), 1);
}

/// A HashAgg reads all its input before a result, so what a LIMIT above it
/// needs changes neither the warnings nor the rows' values: with and without
/// TiForth, 100 groups of which only one is cut warn once.
#[test]
fn a_limit_above_hash_agg_answers_as_native() {
    let mut session = fixture();
    session.run("CREATE TABLE l (k INT, s VARCHAR(9))").unwrap();
    let rows: Vec<_> = (0..100)
        .map(|k| format!("({k}, '{}')", if k == 70 { "yyyyy" } else { "x" }))
        .collect();
    session
        .run(&format!("INSERT INTO l VALUES {}", rows.join(",")))
        .unwrap();
    session.run("SET group_concat_max_len=4").unwrap();
    for concurrency in [1, 5] {
        workers(&mut session, concurrency);
        for limit in [1, 33, 100] {
            for tiforth in [false, true] {
                session.session_memory.set_tiforth_enabled(tiforth);
                let sql = format!(
                    "SELECT /*+ HASH_AGG() */ k, GROUP_CONCAT(s) FROM l GROUP BY k LIMIT {limit}"
                );
                let case = format!("{sql} concurrency {concurrency} tiforth {tiforth}");
                let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(&sql));
                let rows = row_text(result);
                assert_eq!(rows.len(), limit, "{case}");
                for row in rows {
                    let text = if row[0] == "70" { "yyyy" } else { "x" };
                    assert_eq!(row[1], text, "{case}");
                }
                let texts = warnings(&session);
                assert_eq!(texts.len(), 1, "{case}: {texts:?}");
                assert_eq!(texts[0].0, 1260, "{case}");
                if tiforth {
                    assert_tiforth_route(&routes, "HashAgg");
                }
            }
        }
    }
}
