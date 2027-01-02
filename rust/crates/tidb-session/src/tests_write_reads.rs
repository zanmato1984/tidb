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

//! The reads of INSERT, REPLACE, UPDATE and DELETE, the subqueries a
//! statement evaluates while it is planned, and SHOW run their operators in
//! TiForth, as a query does (#refine:#207). Expected values are computed by
//! hand from the fixture; each test holds with the switch on and off.

use crate::tests_support::{assert_tiforth_route, row_text};
use crate::{Session, StmtResult};

/// `v` is virtual: no condition on it is pushed to the storage.
fn fixture() -> Session {
    let mut session = Session::new();
    for sql in [
        "CREATE TABLE t (id BIGINT PRIMARY KEY, a BIGINT, b BIGINT, v BIGINT AS (a + 1) VIRTUAL)",
        "INSERT INTO t (id, a, b) VALUES (1,1,10),(2,2,20),(3,3,30),(4,4,40)",
        "CREATE TABLE s (a BIGINT, b BIGINT)",
        "INSERT INTO s VALUES (1,1),(1,2),(2,NULL),(5,5)",
        "CREATE TABLE d (a BIGINT PRIMARY KEY, c BIGINT NOT NULL)",
        "INSERT INTO d VALUES (2,7),(9,9)",
    ] {
        session.run(sql).unwrap();
    }
    session
}

/// [`fixture`] with `h`, whose 100 rows are several chunks.
fn chunks() -> Session {
    let mut session = fixture();
    let rows: Vec<_> = (1..=100).map(|n| format!("({n},{n})")).collect();
    for sql in [
        "CREATE TABLE h (id BIGINT PRIMARY KEY, a BIGINT, v BIGINT AS (a + 1) VIRTUAL, KEY ia (a))",
        &format!("INSERT INTO h (id, a) VALUES {}", rows.join(",")),
        "SET tidb_init_chunk_size=2",
        "SET tidb_max_chunk_size=32",
    ] {
        session.run(sql).unwrap();
    }
    session
}

fn rows(session: &mut Session, sql: &str) -> Vec<String> {
    let rows = row_text(session.run(sql));
    rows.iter().map(|row| row.join(",")).collect()
}

/// Runs `sql`, whose read holds each of `operators`, and returns the rows it
/// affects, or the code it fails with.
fn write(session: &mut Session, sql: &str, operators: &[&str]) -> Result<u64, u16> {
    let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(sql));
    for operator in operators {
        assert_tiforth_route(&routes, operator);
    }
    match result {
        Ok(StmtResult::Affected(rows)) => Ok(rows),
        Ok(other) => panic!("{sql}: {other:?}"),
        Err(error) => Err(error.to_mysql_error().code),
    }
}

#[test]
fn a_write_reads_in_tiforth() {
    let cases: &[(&str, &[&str], u64, &str, &[&str])] = &[
        (
            "UPDATE t, (SELECT /*+ HASH_AGG() */ a, COUNT(*) AS c FROM s GROUP BY a) x \
             SET t.b = x.c WHERE t.a = x.a",
            &["HashAgg"],
            2,
            "SELECT id, b FROM t ORDER BY id",
            &["1,2", "2,1", "3,30", "4,40"],
        ),
        (
            "DELETE FROM t WHERE v > 2 LIMIT 1",
            &["Limit", "Selection"],
            1,
            "SELECT id FROM t ORDER BY id",
            &["1", "3", "4"],
        ),
        (
            "INSERT INTO d SELECT /*+ HASH_AGG() */ a + 10, COUNT(*) FROM s GROUP BY a",
            &["HashAgg", "Projection"],
            3,
            "SELECT * FROM d ORDER BY a",
            &["2,7", "9,9", "11,2", "12,1", "15,1"],
        ),
        // It deletes the row of key 2 before it writes the new one.
        (
            "REPLACE INTO d SELECT a, v FROM t WHERE v > 2 LIMIT 2",
            &["Limit", "Selection"],
            3,
            "SELECT * FROM d ORDER BY a",
            &["2,3", "3,4", "9,9"],
        ),
        // A row it updates counts twice.
        (
            "INSERT INTO d SELECT /*+ HASH_AGG() */ a, COUNT(*) FROM t GROUP BY a \
             ON DUPLICATE KEY UPDATE c = d.c + VALUES(c)",
            &["HashAgg"],
            5,
            "SELECT * FROM d ORDER BY a",
            &["1,1", "2,8", "3,1", "4,1", "9,9"],
        ),
    ];
    for (sql, operators, affected, read, expected) in cases {
        let mut session = fixture();
        assert_eq!(write(&mut session, sql, operators), Ok(*affected), "{sql}");
        assert_eq!(rows(&mut session, read), *expected, "{sql}");
    }
}

/// A write reads its own target over several chunks and writes between them.
/// It finds each row once, as it was before the statement, also where the
/// transaction's buffer holds rows already.
#[test]
fn a_write_does_not_read_what_it_wrote() {
    for (in_transaction, n, sum) in [(false, 100, 5050), (true, 101, 5151)] {
        let mut session = chunks();
        if in_transaction {
            session.run("BEGIN").unwrap();
            session
                .run("INSERT INTO h (id, a) VALUES (101,101)")
                .unwrap();
        }
        let state = "SELECT COUNT(*), MIN(a), MAX(a), SUM(a) FROM h";
        // Read along the index of the column it writes.
        let update = "UPDATE /*+ USE_INDEX(h, ia) */ h SET a = a + 50 WHERE v > 0";
        assert_eq!(write(&mut session, update, &["Selection"]), Ok(n));
        let sum = sum + 50 * n;
        assert_eq!(
            rows(&mut session, state),
            [format!("{n},51,{},{sum}", n + 50)]
        );
        let insert = "INSERT INTO h (id, a) SELECT id + 1000, a FROM h WHERE v > 0";
        assert_eq!(write(&mut session, insert, &["Selection"]), Ok(n));
        assert_eq!(
            rows(&mut session, state),
            [format!("{},51,{},{}", 2 * n, n + 50, 2 * sum)]
        );
        // It leaves two rows of each `a` from 51 to 74.
        let delete = "DELETE FROM h WHERE v > 75";
        assert_eq!(write(&mut session, delete, &["Selection"]), Ok(2 * n - 48));
        assert_eq!(rows(&mut session, state), ["48,51,74,3000"]);
    }
}

/// An error in one of the rows it reads leaves nothing of a write.
#[test]
fn a_write_whose_read_fails_writes_nothing() {
    let mut session = chunks();
    // Overflows where `a` is over 80.
    let source = "SELECT /*+ HASH_AGG() */ a + 10 AS k, 9223372036854775727 + MAX(a) AS m \
                  FROM h GROUP BY a";
    for (sql, read, expected) in [
        (
            format!("INSERT INTO d {source}"),
            "SELECT * FROM d ORDER BY a",
            vec!["2,7", "9,9"],
        ),
        (
            format!("UPDATE h, ({source}) x SET h.a = x.m WHERE h.id = x.k"),
            "SELECT COUNT(*), SUM(a) FROM h",
            vec!["100,5050"],
        ),
    ] {
        let failed = write(&mut session, &sql, &["HashAgg", "Projection"]);
        assert_eq!(failed, Err(1690), "{sql}");
        assert_eq!(rows(&mut session, read), expected, "{sql}");
    }
}

/// A subquery the planner evaluates, below a lock and in a write too, and
/// the filter of a SHOW.
#[test]
fn a_planned_subquery_and_a_show_run_in_tiforth() {
    let mut session = fixture();
    let cases: &[(&str, &str, &[&str])] = &[
        (
            "SELECT id FROM t WHERE a > (SELECT /*+ HASH_AGG() */ COUNT(b) FROM s) FOR UPDATE",
            "HashAgg",
            &["4"],
        ),
        (
            "SELECT id FROM t WHERE EXISTS (SELECT COUNT(b) FROM s HAVING COUNT(b) > 2) ORDER BY id",
            "Selection",
            &["1", "2", "3", "4"],
        ),
        (
            "SELECT id FROM t WHERE EXISTS (SELECT COUNT(b) FROM s HAVING COUNT(b) > 3)",
            "Selection",
            &[],
        ),
    ];
    for (sql, operator, expected) in cases {
        let (result, routes) = tidb_executor::driver::capture_routes(|| rows(&mut session, sql));
        assert_eq!(result, *expected, "{sql}");
        assert_tiforth_route(&routes, operator);
    }
    let update = "UPDATE t SET b = 0 WHERE a > (SELECT /*+ HASH_AGG() */ COUNT(b) FROM s)";
    assert_eq!(write(&mut session, update, &["HashAgg"]), Ok(1));

    for (show, expected) in [
        (
            "SHOW COLUMNS FROM t WHERE Field > 'a' AND Field <> 'id'",
            &["b", "v"][..],
        ),
        // Its rows are read by another statement on the same session.
        ("SHOW TABLE STATUS WHERE Name = 't'", &["t"]),
    ] {
        let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(show));
        let names: Vec<_> = row_text(result).iter().map(|row| row[0].clone()).collect();
        assert_eq!(names, expected, "{show}");
        // That statement has a Selection too, over `lower(table_schema)`,
        // which TiForth does not evaluate. The SHOW's own comes last.
        let last = routes
            .iter()
            .rposition(|route| route.operator == "Selection");
        assert_tiforth_route(&routes[last.unwrap()..], "Selection");
    }
}
