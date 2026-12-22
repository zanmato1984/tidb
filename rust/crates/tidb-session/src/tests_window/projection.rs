//! A projection reading a materialized window slot copies the cell. It
//! must not cast it again to the declared result scale. Compare the Go
//! captures in value_functions and specs, also with the slots reordered.

use crate::tests_support::*;
use crate::*;

fn rows() -> Session {
    let mut session = Session::new();
    session
        .run(
            "CREATE TABLE carry (id BIGINT, v BIGINT, d DECIMAL(10,2), x DECIMAL(10,1), \
             t6 DATETIME(6), t0 DATETIME, tm TIME(3))",
        )
        .unwrap();
    session
        .run(
            "INSERT INTO carry VALUES \
             (1,10,1.50,7.5,'2020-01-01 10:20:30.123456','2020-01-01 10:20:30','01:02:03.456'),\
             (2,21,2.50,8.5,'2021-02-03 04:05:06.654321','2021-02-03 04:05:06','11:22:33.789')",
        )
        .unwrap();
    session
}

#[test]
fn window_projection_preserves_integer_in_decimal_result() {
    assert_eq!(
        row_text(rows().run("SELECT LAG(v,1,1.5) OVER (ORDER BY id), id FROM carry")),
        [["1.5", "1"], ["10", "2"]]
    );
}

#[test]
fn window_projection_keeps_column_and_literal_defaults_distinct() {
    assert_eq!(
        row_text(rows().run(
            "SELECT LAG(d,1,x) OVER w, LAG(d,1,7.5) OVER w FROM carry WINDOW w AS (ORDER BY id)"
        )),
        [["7.5", "7.50"], ["1.50", "1.50"]]
    );
}

#[test]
fn window_projection_keeps_zero_fsp_and_six_digits() {
    assert_eq!(
        row_text(rows().run("SELECT id, LAG(t0,1,t6) OVER (ORDER BY id) FROM carry")),
        [
            ["1", "2020-01-01 10:20:30.123456"],
            ["2", "2020-01-01 10:20:30"]
        ]
    );
}

#[test]
fn window_projection_keeps_six_digits_under_three_digit_declaration() {
    let result = row_text(rows().run("SELECT LAG(t6,1,tm) OVER (ORDER BY id), id FROM carry"));
    assert_eq!(result.len(), 2);
    assert!(result[0][0].ends_with(" 01:02:03.456"));
    assert_eq!(result[1], ["2020-01-01 10:20:30.123456", "2"]);
}

#[test]
fn window_projection_preserves_quotient_before_outer_sort() {
    let mut session = rows();
    session
        .run("INSERT INTO carry (id,v) VALUES (3,19)")
        .unwrap();
    assert_eq!(
        row_text(session.run("SELECT SUM(v) OVER () / COUNT(*) OVER () FROM carry ORDER BY id")),
        [["16.6667"], ["16.6667"], ["16.6667"]]
    );
}

// Go TiDB 455ad14a, pkg/executor/windows with the same input. A cast
// can apply a result scale even where reading the original column cannot.

#[test]
fn window_projection_decimal_add() {
    let mut session = rows();
    let result = row_text(session.run("SELECT LAG(v,1,1.5) OVER (ORDER BY id) + 1 FROM carry"));
    assert_eq!(result, [["2.5"], ["11"]]);
}

#[test]
fn window_projection_decimal_compare() {
    let mut session = rows();
    let result = row_text(session.run("SELECT LAG(d,1,x) OVER (ORDER BY id) > 2 FROM carry"));
    assert_eq!(result, [["1"], ["0"]]);
}

#[test]
fn window_projection_decimal_cast() {
    let mut session = rows();
    let result =
        row_text(session.run("SELECT CAST(LAG(d,1,x) OVER (ORDER BY id) AS CHAR) FROM carry"));
    assert_eq!(result, [["7.5"], ["1.50"]]);
}

#[test]
fn window_projection_civil_cast() {
    let mut session = rows();
    let result =
        row_text(session.run("SELECT CAST(LAG(t0,1,t6) OVER (ORDER BY id) AS CHAR) FROM carry"));
    assert_eq!(
        result,
        [["2020-01-01 10:20:30.123456"], ["2020-01-01 10:20:30"]]
    );
}

#[test]
fn window_projection_narrow_cast() {
    let mut session = rows();
    let result =
        row_text(session.run("SELECT CAST(LAG(t6,1,tm) OVER (ORDER BY id) AS CHAR) FROM carry"));
    assert_eq!(result.len(), 2);
    assert!(result[0][0].ends_with(" 01:02:03.456"));
    assert_eq!(result[1], ["2020-01-01 10:20:30.123"]);
    assert_eq!(
        row_text(session.run("SHOW WARNINGS")),
        [[
            "Warning",
            "1406",
            "Data Too Long, field len 23, data len 26"
        ]]
    );

    let wide = row_text(
        session.run("SELECT CAST(LAG(t6,1,tm) OVER (ORDER BY id) AS CHAR(26)) FROM carry"),
    );
    assert_eq!(wide.len(), 2);
    assert_eq!(wide[0], result[0]);
    assert_eq!(wide[1], ["2020-01-01 10:20:30.123456"]);
    assert!(row_text(session.run("SHOW WARNINGS")).is_empty());
}

#[test]
fn window_projection_decimal_divide() {
    let mut session = rows();
    let result = row_text(session.run("SELECT LAG(d,1,x) OVER (ORDER BY id) / 3 FROM carry"));
    assert_eq!(result, [["2.50000"], ["0.500000"]]);
}

#[test]
fn window_projection_integer_divide() {
    let mut session = rows();
    let result = row_text(session.run("SELECT LAG(v,1,1.5) OVER (ORDER BY id) / 3 FROM carry"));
    assert_eq!(result, [["0.50000"], ["3.3333"]]);
}

#[test]
fn window_projection_civil_compare() {
    let mut session = rows();
    let result =
        row_text(session.run(
            "SELECT LAG(t6,1,tm) OVER (ORDER BY id) > '2020-01-01 10:20:30.123400' FROM carry",
        ));
    assert_eq!(result, [["1"], ["1"]]);
}

#[test]
fn window_projection_copy_and_add() {
    let mut session = rows();
    let result = row_text(session.run(
        "SELECT LAG(d,1,x) OVER w, LAG(d,1,x) OVER w + 1 FROM carry WINDOW w AS (ORDER BY id)",
    ));
    assert_eq!(result, [["7.5", "8.5"], ["1.50", "2.50"]]);
}

#[test]
fn window_projection_divide_twice() {
    let mut session = rows();
    session
        .run("INSERT INTO carry (id,v) VALUES (3,19)")
        .unwrap();
    let result = row_text(
        session.run("SELECT (SUM(v) OVER () / COUNT(*) OVER ()) / 3 FROM carry ORDER BY id"),
    );
    assert_eq!(result, [["5.55555556"], ["5.55555556"], ["5.55555556"]]);
}

const ZERO: &str = "2020-01-02 12:00:00";
const SIX: &str = "2020-01-02 12:00:00.000000";
const TS: &str = "2020-01-02 12:00:00.123456";

fn mixed() -> Session {
    let mut session = Session::new();
    session.run("SET time_zone='+08:00'").unwrap();
    session
        .run("CREATE TABLE mix (id BIGINT PRIMARY KEY, d DATETIME, t DATETIME(6), s TIMESTAMP(6))")
        .unwrap();
    session.run("INSERT INTO mix VALUES (1,'2020-01-02 12:00:00','2020-01-02 12:00:00.000000','2020-01-02 12:00:00.123456'),(2,'2020-01-02 12:00:00','2020-01-02 12:00:00.000000','2020-01-02 12:00:00.123456')").unwrap();
    session
}

// Go TiDB 455ad14a at +08:00. The first row supplies the representative,
// including its fsp. Every combination of equal packed keys must join.
#[test]
fn window_mixed_precision_keys() {
    let mut session = mixed();
    for (lag, first, second) in [("LAG(d,1,t)", SIX, ZERO), ("LAG(t,1,d)", ZERO, SIX)] {
        let from = format!("(SELECT id, {lag} OVER (ORDER BY id) AS k FROM mix)");
        let mut query = |sql: &str| row_text(session.run(&sql.replace("@source", &from)));
        assert_eq!(
            query("SELECT k FROM @source x ORDER BY id"),
            [[first], [second]]
        );
        assert_eq!(
            query("SELECT k, COUNT(*) FROM @source x GROUP BY k"),
            [[first, "2"]]
        );
        assert_eq!(query("SELECT DISTINCT k FROM @source x"), [[first]]);
        assert_eq!(query("SELECT x.id,y.id,x.k,y.k FROM @source x JOIN @source y ON x.k=y.k ORDER BY x.id,y.id"),
        [["1","1",first,first],["1","2",first,second],["2","1",second,first],["2","2",second,second]]);
        assert_eq!(
            query("SELECT k FROM @source x ORDER BY k,id DESC"),
            [[second], [first]]
        );
    }
}

#[test]
fn window_civil_if_uses_statement_time_once() {
    let mut session = mixed();
    assert_eq!(row_text(session.run("SELECT id, IF(id=1,d,s), CAST(IF(id=1,d,s) AS CHAR), IF(id=1,d,s)>d FROM mix ORDER BY id")),
                [["1",SIX,SIX,"0"],["2",TS,TS,"1"]]);
    assert_eq!(row_text(session.run("SELECT id, IF(id=2,t,s), CAST(IF(id=2,t,s) AS CHAR), IF(id=2,t,s)=s FROM mix ORDER BY id")),
                [["1",TS,TS,"1"],["2",SIX,SIX,"0"]]);
    assert_eq!(row_text(session.run("SELECT id, IF(id=2,d,t), CAST(IF(id=2,d,t) AS CHAR), IF(id=2,d,t)=t FROM mix ORDER BY id")),
                [["1",SIX,SIX,"1"],["2",SIX,SIX,"1"]]);
}

#[test]
fn window_projection_duplicate_aggregate_slot() {
    assert_eq!(row_text(rows().run("SELECT id, SUM(v), RANK() OVER (ORDER BY SUM(v)) + 100 FROM carry GROUP BY id ORDER BY id")),
        [["1","10","101"],["2","21","102"]]);
}
