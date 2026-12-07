//! Observe the same native datum kinds as the pinned Go bare-table scans.
use super::{Fixture, context, driver};
use serde_json::{Value, json};
use tidb_datatype::Datum;
use tidb_tablecodec::table_key::hex;

fn cell(value: &Datum) -> Value {
    match value {
        Datum::Null => Value::Null,
        Datum::Int(n) => json!(n),
        Datum::UInt(n) => json!(n),
        Datum::Real(n) | Datum::Float32(n) => json!(n),
        Datum::Time(time) => json!(time.to_packed_uint().expect("packed LOCATE input time")),
        // Datum bytes retain the internal UTF-8 of a GBK VARCHAR (SQL HEX(b)
        // would re-encode it) and preserve arbitrary octets in VARBINARY.
        Datum::String(s) => json!(hex(s.bytes())),
        Datum::Bytes(b) => json!(hex(b)),
        _ => panic!("unexpected LOCATE input datum: {value:?}"),
    }
}

pub(super) fn observe(fixture: &Fixture, expected: &Value, id: &str, mode: &str) -> Value {
    let sql = expected["sql"].as_str().unwrap();
    let ctx = context(&fixture.store, &Value::Null);
    let (fields, records) = driver::run_select_meta_on(sql, &fixture.catalog, &ctx).unwrap();
    assert!(
        ctx.take_warnings().is_empty(),
        "{id}/{mode}: bare-table warnings"
    );
    let columns: Vec<_> = fields.iter().map(|(name, ty)| {
        let tp = ty.code().mysql_type();
        let mut column = json!({
            "name":name, "type":tp, "charset":ty.charset_name(), "unsigned":ty.flags() & 32 != 0,
        });
        if tp == 12 {
            column["fsp"] = json!(ty.decimal());
        }
        column
    }).collect();
    let rows: Vec<Vec<_>> = records
        .iter()
        .map(|row| row.iter().map(cell).collect())
        .collect();
    let actual = json!({"sql":sql, "columns":columns, "rows":rows});
    assert_eq!(&actual, expected, "{id}/{mode}: full source-table scan");
    actual
}
