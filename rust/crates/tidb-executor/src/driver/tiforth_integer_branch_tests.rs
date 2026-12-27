//! IF, IFNULL, COALESCE and CASE over integers of two types in TiForth
//! against the native ones.
use super::tiforth_sort::tests::{memory, Fixture};

/// The columns, by type. The values of an UNSIGNED one and of the YEAR are
/// above every value of its bits with a sign.
const COLUMNS: &[(&str, &str, [&str; 2])] = &[
    ("t", "TINYINT", ["-128", "127"]),
    ("ut", "TINYINT UNSIGNED", ["255", "0"]),
    ("m", "SMALLINT", ["-32768", "32767"]),
    ("um", "SMALLINT UNSIGNED", ["65535", "0"]),
    ("i", "INT", ["-2147483648", "2147483647"]),
    ("ui", "INT UNSIGNED", ["4294967295", "0"]),
    (
        "b",
        "BIGINT",
        ["-9223372036854775808", "9223372036854775807"],
    ),
    ("ub", "BIGINT UNSIGNED", ["18446744073709551615", "0"]),
    ("y", "YEAR", ["2155", "1901"]),
    ("bt", "BIT(64)", ["0xFFFFFFFFFFFFFFFF", "0"]),
];

/// Whether TiForth does not have the form over two of [`COLUMNS`]: with a YEAR
/// it returns only a signed type wider than that, and Go declares BIT(65) for
/// two of BIT(64).
fn is_native(left: &str, right: &str) -> bool {
    match (left, right) {
        ("y", other) | (other, "y") => !matches!(other, "i" | "b"),
        _ => (left, right) == ("bt", "bt"),
    }
}

/// The result type holds every value of both: a wider signed one, or DECIMAL
/// where a BIGINT UNSIGNED or a BIT meets a signed one.
#[test]
fn integers_of_two_types_match_native() {
    let mut fixture = Fixture::new();
    let columns = COLUMNS.iter().map(|(name, ty, _)| format!("{name} {ty}"));
    let columns = columns.collect::<Vec<_>>().join(", ");
    fixture.create(&format!("CREATE TABLE v (c BIGINT, {columns})"));
    for c in ["1", "0", "NULL"] {
        for row in 0..3 {
            let values = COLUMNS
                .iter()
                .map(|(_, _, values)| *values.get(row).unwrap_or(&"NULL"));
            let values = values.collect::<Vec<_>>().join(", ");
            fixture.insert(&format!("INSERT INTO v VALUES ({c}, {values})"));
        }
    }
    for (left, ..) in COLUMNS {
        for (right, ..) in COLUMNS {
            let sql = format!(
                "SELECT IF(c, {left}, {right}), IFNULL({left}, {right}), \
                 COALESCE({left}, {right}), CASE WHEN c THEN {left} ELSE {right} END FROM v"
            );
            let expected = fixture.run(&sql, false, memory(1 << 30));
            let run = fixture.run(&sql, true, memory(1 << 30));
            assert_eq!(run.rows, expected.rows, "{sql}");
            let native = usize::from(is_native(left, right));
            for (engine, opens) in [("native", native), ("tiforth", 1 - native)] {
                let opened = |event: &&String| event.contains(&format!(" Projection {engine}"));
                let count = run.events.iter().filter(opened).count();
                assert_eq!(count, opens, "{sql}: {:#?}", run.events);
            }
        }
    }
}
