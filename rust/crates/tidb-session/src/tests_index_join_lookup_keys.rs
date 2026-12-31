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

//! An index join looks up by the outer key converted to the type of the inner
//! column, cut to the indexed prefix. That can find rows whose keys are not
//! equal, which the join then drops, but never miss one: every pair of key
//! types gives the rows a hash join gives.

use crate::tests_support::*;
use crate::*;

/// Of each column, its type and some of its values.
const COLUMNS: &[(&str, &str, &[&str])] = &[
    ("i", "INT", &["1", "2", "-3", "7", "100000", "0", "999999"]),
    (
        "bu",
        "BIGINT UNSIGNED",
        &["1", "2", "3", "18446744073709551615", "7", "0", "100000"],
    ),
    ("si", "SMALLINT", &["1", "2", "-3", "7", "0", "-1", "32767"]),
    (
        "d2",
        "DECIMAL(10,2)",
        &["1", "2.50", "-3", "100000", "7", "0", "1.01"],
    ),
    (
        "d0",
        "DECIMAL(6,0)",
        &["1", "2", "-3", "7", "100000", "0", "999999"],
    ),
    (
        "f",
        "DOUBLE",
        &["1", "2.5", "-3", "100000", "7", "0", "1.01"],
    ),
    ("vc", "VARCHAR(20) COLLATE utf8mb4_general_ci", ACCENTED),
    ("vu", "VARCHAR(20) COLLATE utf8mb4_unicode_ci", ACCENTED),
    ("vb", "VARCHAR(20) COLLATE utf8mb4_bin", ACCENTED),
    (
        "va",
        "VARCHAR(20) CHARACTER SET ascii COLLATE ascii_bin",
        ASCII,
    ),
    ("bi", "VARBINARY(20)", ASCII),
    ("c5", "CHAR(5) COLLATE utf8mb4_bin", SHORT),
    ("dt", "DATETIME", TIMES),
    ("dt3", "DATETIME(3)", FRACTIONS),
    (
        "da",
        "DATE",
        &[
            "'2024-01-01'",
            "'2024-01-02'",
            "'2024-02-01'",
            "'2030-01-01'",
        ],
    ),
    ("ts", "TIMESTAMP", TIMES),
];
const ACCENTED: &[&str] = &[
    "'a'",
    "'A'",
    "'abcdefgh'",
    "'1'",
    "'abc'",
    "'ABCDE'",
    "''",
    "'a '",
    "'01'",
    "'2024-01-01'",
    "'é'",
    "'e'",
];
const ASCII: &[&str] = &[
    "'a'",
    "'A'",
    "'abcdefgh'",
    "'1'",
    "'abc'",
    "'ABCDE'",
    "''",
    "'a '",
    "'01'",
    "'2024-01-01'",
    "'e'",
];
const SHORT: &[&str] = &[
    "'a'", "'A'", "'abcde'", "'1'", "'abc'", "'ABCDE'", "''", "'a '", "'01'",
];
const TIMES: &[&str] = &[
    "'2024-01-01'",
    "'2024-01-01 10:00:01'",
    "'2024-02-01'",
    "'2030-01-01'",
    "'2024-01-01 10:00:00'",
    "'2024-01-01 23:59:59'",
];
const FRACTIONS: &[&str] = &[
    "'2024-01-01'",
    "'2024-01-01 10:00:00.6'",
    "'2024-01-01 10:00:01.000'",
    "'2024-02-01'",
    "'2030-01-01'",
    "'2024-01-01 10:00:00'",
];
/// An index on the first two characters of a column.
const PREFIXES: &[(&str, &str)] = &[("pc", "vc"), ("pu", "vu"), ("pb", "vb"), ("pi", "bi")];
const ROWS: usize = 24;

fn fixture() -> Session {
    let row = |id: usize, row: usize| {
        let values = COLUMNS.iter().enumerate();
        let values = values.map(|(at, (_, _, of))| of[(row * (1 + at % 3) + at) % of.len()]);
        format!("({id},{})", values.collect::<Vec<_>>().join(","))
    };
    let nulls = |id: usize| format!("({id}{})", ",NULL".repeat(COLUMNS.len()));
    let rows = |times: usize| {
        let rows = (0..times * (ROWS + 1)).map(|id| match id % (ROWS + 1) {
            ROWS => nulls(id),
            at => row(id, at),
        });
        rows.collect::<Vec<_>>().join(",")
    };
    let columns: Vec<_> = COLUMNS
        .iter()
        .map(|(name, ty, _)| format!("{name} {ty} NULL"))
        .collect();
    let columns = columns.join(",");
    let indexes = COLUMNS
        .iter()
        .map(|(name, ..)| format!("KEY k_{name}({name})"));
    let prefixes = PREFIXES
        .iter()
        .map(|(name, column)| format!("KEY k_{name}({column}(2))"));
    let indexes = indexes.chain(prefixes).collect::<Vec<_>>().join(",");
    let mut session = Session::new();
    for sql in [
        "SET tidb_index_join_batch_size = 4".to_owned(),
        format!("CREATE TABLE t (id INT, {columns})"),
        format!("CREATE TABLE s (id INT, {columns}, {indexes}, KEY r(i, bu))"),
        format!("INSERT INTO t VALUES {}", rows(1)),
        format!("INSERT INTO s VALUES {}", rows(2)),
    ] {
        session
            .run(&sql)
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
    }
    session
}

/// `select` of a hint, with the hint of an index join and that of a hash join:
/// whether the first one is planned as an index join. The rows are the same.
/// Two collations cannot be compared, by either.
fn is_an_index_join(session: &mut Session, select: &dyn Fn(&str) -> String, table: &str) -> bool {
    let sql = select(&format!("INL_JOIN({table})"));
    let explained = session.run(&format!("EXPLAIN FORMAT = 'brief' {sql}"));
    if let Err(error) = &explained {
        assert!(
            format!("{error:?}").contains("IllegalMixCollation"),
            "{sql}: {error:?}"
        );
        return false;
    }
    let plan = row_text(explained);
    if !plan.iter().any(|row| row[0].contains("IndexJoin")) {
        return false;
    }
    let mut answer = |sql: &str| {
        let mut rows = row_text(session.run(sql));
        rows.sort();
        rows
    };
    let looked_up = answer(&sql);
    assert_eq!(
        looked_up,
        answer(&select(&format!("HASH_JOIN({table})"))),
        "{sql}"
    );
    true
}

/// Runs `select(outer column, inner column, index, hint)` for every pair of
/// columns. At least `least` pairs are index joins.
fn every_pair(select: fn(&str, &str, &str, &str) -> String, table: &str, least: usize) {
    let mut session = fixture();
    let own = COLUMNS.iter().map(|(name, ..)| (*name, *name));
    let inner: Vec<_> = own.chain(PREFIXES.iter().copied()).collect();
    let mut joins = 0;
    for (outer, ..) in COLUMNS {
        for (index, column) in &inner {
            let select = |hint: &str| select(outer, column, index, hint);
            joins += usize::from(is_an_index_join(&mut session, &select, table));
        }
    }
    assert!(joins >= least, "{joins} index joins");
}

#[test]
fn an_inner_index_join_misses_no_row_of_any_key_type() {
    every_pair(
        |outer, column, index, hint| {
            format!("SELECT /*+ {hint} */ t.id, s.id FROM t JOIN s USE INDEX(k_{index}) ON t.{outer} = s.{column}")
        },
        "s",
        90,
    );
}

#[test]
fn a_null_safe_index_join_misses_no_row_of_any_key_type() {
    every_pair(
        |outer, column, index, hint| {
            format!("SELECT /*+ {hint} */ t.id, s.id FROM t JOIN s USE INDEX(k_{index}) ON t.{outer} <=> s.{column}")
        },
        "s",
        60,
    );
}

#[test]
fn a_left_index_join_misses_no_row_of_any_key_type() {
    every_pair(
        |outer, column, index, hint| {
            format!("SELECT /*+ {hint} */ t.id, s.id FROM t LEFT JOIN s USE INDEX(k_{index}) ON t.{outer} = s.{column}")
        },
        "s",
        90,
    );
}

#[test]
fn a_semi_index_join_misses_no_row_of_any_key_type() {
    every_pair(
        |outer, column, index, hint| {
            format!("SELECT /*+ {hint} */ t.id FROM t WHERE EXISTS (SELECT 1 FROM s USE INDEX(k_{index}) WHERE t.{outer} = s.{column})")
        },
        "s@sel_2",
        90,
    );
}

/// The key and a bound that each outer row gives the next column.
#[test]
fn an_index_join_with_a_range_misses_no_row() {
    let mut session = fixture();
    for join in ["JOIN", "LEFT JOIN"] {
        let select = |hint: &str| {
            format!("SELECT /*+ {hint} */ t.id, s.id FROM t {join} s USE INDEX(r) ON s.i = t.i AND s.bu > t.si + 1")
        };
        assert!(is_an_index_join(&mut session, &select, "s"), "{join}");
    }
}
