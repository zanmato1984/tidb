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

//! The TiForth HashAgg reads any child (#refine:#155): a Projection that
//! computes the key, a UNION ALL, an index lookup, a common-handle reader,
//! a partitioned table and an Apply's reopened inner. Each statement returns
//! the native rows with the switch on and off, serial and with parallel
//! HashAgg workers. Expected rows are computed by hand from the fixture.

use crate::tests_support::{assert_tiforth_route, row_text};
use crate::Session;

fn fixture() -> Session {
    let mut session = Session::new();
    for sql in [
        "CREATE TABLE f (p BIGINT NOT NULL, v BIGINT NULL, KEY ip (p))",
        "INSERT INTO f VALUES (-3,1),(3,2),(-2,NULL),(2,4),(1,5),(-1,6),(0,7),(3,8)",
        "CREATE TABLE g (p BIGINT NOT NULL, v BIGINT NULL)",
        "INSERT INTO g VALUES (3,9),(0,NULL),(5,11)",
        "CREATE TABLE ch (k VARCHAR(8) NOT NULL, p BIGINT NOT NULL, v BIGINT, PRIMARY KEY (k) CLUSTERED)",
        "INSERT INTO ch VALUES ('a',1,1),('b',1,2),('c',2,NULL),('d',3,4)",
        "CREATE TABLE pt (p BIGINT NOT NULL, v BIGINT) PARTITION BY HASH (p) PARTITIONS 3",
        "INSERT INTO pt VALUES (1,1),(2,2),(3,3),(4,NULL),(1,5),(2,6)",
        "SET tidb_init_chunk_size=2",
        "SET tidb_max_chunk_size=32",
    ] {
        session.run(sql).unwrap();
    }
    session
}

fn rows(text: &[&str]) -> Vec<Vec<String>> {
    text.iter()
        .map(|row| row.split(',').map(str::to_owned).collect())
        .collect()
}

const CASES: &[(&str, &[&str])] = &[
    // The key p*p comes from a Projection child.
    ("SELECT p * p AS s, COUNT(v), SUM(v) FROM f GROUP BY p * p ORDER BY s", &["0,1,7", "1,2,11", "4,1,4", "9,3,11"]),
    // A UNION ALL child.
    (
        "SELECT x.p, COUNT(*), COUNT(x.v) FROM (SELECT p, v FROM f UNION ALL SELECT p, v FROM g) x GROUP BY x.p ORDER BY x.p",
        &["-3,1,1", "-2,1,0", "-1,1,1", "0,2,1", "1,1,1", "2,1,1", "3,3,3", "5,1,1"],
    ),
    // An index lookup child.
    ("SELECT /*+ USE_INDEX(f, ip), HASH_AGG() */ p, COUNT(v) FROM f WHERE p > 0 GROUP BY p ORDER BY p", &["1,1", "2,1", "3,2"]),
    // A common-handle reader.
    ("SELECT p, COUNT(v), SUM(v) FROM ch GROUP BY p ORDER BY p", &["1,2,3", "2,0,NULL", "3,1,4"]),
    // A partitioned table.
    ("SELECT p, COUNT(v), SUM(v) FROM pt GROUP BY p ORDER BY p", &["1,2,6", "2,2,8", "3,1,3", "4,0,NULL"]),
];

/// The serial and the parallel HashAgg over each child return the native
/// rows and take the TiForth route when the switch is on.
#[test]
fn a_hash_agg_over_any_child_returns_the_native_rows() {
    let mut session = fixture();
    for concurrency in ["1", "4"] {
        session
            .run(&format!(
                "SET tidb_hashagg_partial_concurrency={concurrency}"
            ))
            .unwrap();
        session
            .run(&format!("SET tidb_hashagg_final_concurrency={concurrency}"))
            .unwrap();
        for (sql, expected) in CASES {
            let (result, routes) = tidb_executor::driver::capture_routes(|| session.run(sql));
            assert_eq!(
                row_text(result),
                rows(expected),
                "{sql} (concurrency {concurrency})"
            );
            assert_tiforth_route(&routes, "HashAgg");
        }
    }
}

/// An Apply's reopened inner HashAgg over a Projection child.
#[test]
fn a_reopened_hash_agg_over_a_projection_returns_the_native_rows() {
    let mut session = fixture();
    let sql = "SELECT g.p, (SELECT /*+ NO_DECORRELATE() */ COUNT(*) FROM (SELECT f.p * f.p AS s FROM f WHERE f.p <= g.p) y GROUP BY y.s ORDER BY 1 DESC LIMIT 1) AS c FROM g ORDER BY g.p";
    let (result, _) = tidb_executor::driver::capture_routes(|| session.run(sql));
    assert_eq!(row_text(result), rows(&["0,1", "3,3", "5,3"]), "{sql}");
}
