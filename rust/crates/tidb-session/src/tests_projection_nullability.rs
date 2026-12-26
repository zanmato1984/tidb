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

//! A Projection keeps the TiForth route when a cast, a host function or a
//! parameter is an operand of a planned call (#refine:#155): both state one
//! nullability for that operand, whatever the plan declares. Rows are the
//! native ones; each test holds with the switch on and off, for one native
//! projection worker and for several.

use crate::tests_support::{assert_tiforth_route, row_text};
use crate::Session;

/// `sql` returns `expected`, one column a row, through the TiForth
/// Projection, at one native projection worker and at four.
fn projects(sql: &str, expected: &[&str]) {
    for workers in [1, 4] {
        projects_at(workers, sql, expected);
    }
}

fn projects_at(workers: usize, sql: &str, expected: &[&str]) {
    let mut session = Session::new();
    for setup in [
        "CREATE TABLE t (id BIGINT PRIMARY KEY, k BIGINT NOT NULL, n BIGINT, v VARCHAR(8) NOT NULL)",
        "INSERT INTO t VALUES (1, 14, NULL, 'MySQL'), (2, -10, 21, '')",
        "SET @d = 4",
    ] {
        session.run(setup).unwrap();
    }
    session
        .run(&format!("SET tidb_projection_concurrency = {workers}"))
        .unwrap();
    let sql = match sql.strip_prefix("PREPARED ") {
        Some(text) => {
            session.run(&format!("PREPARE p FROM '{text}'")).unwrap();
            "EXECUTE p USING @d"
        }
        None => sql,
    };
    for _ in 0..2 {
        let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(sql));
        let expected: Vec<_> = expected.iter().map(|row| vec![(*row).to_owned()]).collect();
        assert_eq!(row_text(result), expected, "{sql}");
        assert_tiforth_route(&routes, "Projection");
    }
}

/// The division is planned over the cast of the NOT NULL column to DECIMAL.
#[test]
fn a_division_of_a_not_null_integer_column() {
    projects("SELECT k / 7 FROM t", &["2.0000", "-1.4286"]);
}

/// CRC32 has no TiForth binding, so only the plan describes its result.
#[test]
fn a_host_function_inside_a_planned_call() {
    projects("SELECT CRC32(v) + 1 FROM t", &["3259397557", "1"]);
}

/// TiForth plans IFNULL with a non-NULL last argument, and the cast over it,
/// as NOT NULL.
#[test]
fn a_division_of_an_operand_planned_not_null() {
    projects("SELECT IFNULL(n, 9) / 7 FROM t", &["1.2857", "3.0000"]);
}

/// A parameter's value is not NULL, and neither is the cast over it.
#[test]
fn a_division_by_a_parameter() {
    projects("PREPARED SELECT k / ? FROM t", &["3.5000", "-2.5000"]);
}
