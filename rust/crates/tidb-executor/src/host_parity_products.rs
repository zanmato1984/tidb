//! Compare the executor's actual chunk cell and result bytes across processes.
use super::*;
use tidb_datatype::{Decimal, MyDecimal};

fn fetch(fixture: &Fixture, sql: &str, decimal: bool, expected_opens: usize) -> Value {
    fetch_traced(fixture, sql, decimal, expected_opens, false)
}

fn fetch_traced(
    fixture: &Fixture,
    sql: &str,
    decimal: bool,
    expected_opens: usize,
    check_first_product: bool,
) -> Value {
    let ctx = fixture.ctx(&Value::Null);
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("expected a SELECT");
    };
    let (rows, events) = record_events(|| {
        let mut rs = driver::open_query_meta_stmt_with_physical(
            &query,
            None,
            &fixture.catalog,
            "test",
            &ctx,
        )
        .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        let types: Vec<_> = rs.columns().iter().map(|(_, ty)| ty.clone()).collect();
        let mut rows = Vec::new();
        let mut batch = rs.new_chunk();
        loop {
            rs.next(&mut batch)
                .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            if batch.num_rows() == 0 {
                break;
            }
            for i in 0..batch.num_rows() {
                let row = batch.get_row(i);
                let result = cell(&row.get_datum_row(&types)[0]);
                let raw = (decimal && !row.is_null(0))
                    .then(|| row.get_my_decimal(0).to_raw_bytes().to_vec());
                rows.push(json!({"result":result,"chunk":raw}));
            }
        }
        rs.finish().unwrap();
        rows
    });
    let warnings: Vec<_> = ctx
        .take_warnings()
        .iter()
        .map(|w| json!([w.level, w.code(), w.message()]))
        .collect();
    let opens = events
        .iter()
        .filter(|e| e.starts_with("open_plan ") && e.contains(" Projection tiforth"))
        .count();
    assert_eq!(opens, expected_opens, "{sql}: {events:?}");
    if check_first_product && expected_opens > 1 {
        // The projection that computes the product is a stage of the
        // window's segment.
        let stage = events
            .iter()
            .any(|e| e.starts_with("TiForth SQL Projection stage "));
        assert!(stage, "{sql}: {events:?}");
    } else if check_first_product {
        // The one projection must have evaluated the product.
        let mut products = events
            .iter()
            .filter(|e| e.starts_with("TiForth SQL bound ") && e.contains("MultiplyDecimal"));
        if expected_opens > 0 {
            let first = events
                .iter()
                .find_map(|e| e.strip_prefix("TiForth experimental SQL Projection opened "))
                .unwrap();
            let (ids, _) = first.split_once(" outputs=").unwrap();
            assert!(
                products
                    .next()
                    .is_some_and(|e| e.starts_with(&format!("TiForth SQL bound {ids} calls="))),
                "{sql}: {events:?}"
            );
        }
        assert_eq!(products.next(), None, "{sql}: {events:?}");
    }
    json!({"rows":rows,"warnings":warnings})
}

/// The fractional digits a product cell stores: TiForth keeps Go's 31 at
/// most, the native `mul_mysql` every one that fits.
fn stored_digits(enabled: bool, digits: u8) -> u8 {
    if enabled {
        digits.min(31)
    } else {
        digits
    }
}

#[test]
#[ignore = "run in separate native and TiForth executor processes"]
fn product_and_civil_outputs() {
    let mode = env::var("TIFORTH_UNIT_MODE").unwrap();
    assert!(matches!(mode.as_str(), "on" | "off"));
    let enabled = mode == "on";
    let mut fixture = Fixture::new();
    let power = |n| format!("1{}", "0".repeat(n));
    let first = "99999999999999998999999999999999999999999999999900000000000000001";
    fixture.setup(&json!({"setup":[
        "CREATE TABLE factors (a DECIMAL(48,0), b DECIMAL(17,0), c DECIMAL(10,0), d DECIMAL(65,0), e DECIMAL(65,0), f DECIMAL(17,0), g DECIMAL(57,1), h DECIMAL(27,1), i DECIMAL(64,18), j DECIMAL(34,0), k DECIMAL(40,30), l DECIMAL(40,30), m DECIMAL(10,1), n DECIMAL(10,1), p DECIMAL(40,30), q DECIMAL(40,15), r DECIMAL(40,16), s DECIMAL(1,0), t DECIMAL(1,0), u DECIMAL(45,0), v DECIMAL(45,30), w DECIMAL(40,20), x DECIMAL(40,0))",
        format!("INSERT INTO factors VALUES ({},{},{},{first},{},{},{}.0,{}.0,{}.000000000000000000,{}123,0.{},123456789.{}999,0.5,0.5,0.5,0.5,0.5,1,6,123456789012345678901234567890123456789012345,1.123456789012345678901234567890,0.00000000000000001,{})", "9".repeat(48),"9".repeat(17),"9".repeat(10),power(63),power(16),power(54),power(25),power(45),power(30),"9".repeat(30),"0".repeat(27),power(20)),
        "CREATE TABLE filtered (x BIGINT NOT NULL, y BIGINT NOT NULL, a DECIMAL(48,0), b DECIMAL(17,0), p DECIMAL(40,30))",
        format!("INSERT INTO filtered VALUES (1,2,{},{},0.5),(2,1,1,1,0.75),(3,3,NULL,NULL,NULL)", "9".repeat(48), "9".repeat(17)),
        "CREATE TABLE instants (t DATETIME(6))",
        "INSERT INTO instants VALUES ('2020-01-01 10:20:30.123456'),(NULL)"
    ]}));
    let mut report = json!({});

    // Check the actual cell including the storage scale, working digits,
    // padding and sign. Only the first row survives the selection.
    for (expr, visible, scale) in [
        (
            "a*b",
            "99999999999999998999999999999999999999999999999900000000000000001",
            0,
        ),
        ("p*p", "0.250000000000000000000000000000", 60),
    ] {
        let sql = format!("SELECT {expr} FROM filtered WHERE x<y");
        let output = fetch_traced(&fixture, &sql, true, usize::from(enabled), true);
        assert_eq!(output["warnings"], json!([]), "{sql}");
        assert_eq!(output["rows"].as_array().unwrap().len(), 1, "{sql}");
        let row = &output["rows"][0];
        assert_eq!(row["result"], visible, "{sql}");
        assert_eq!(row["chunk"][1], stored_digits(enabled, scale), "{sql}");
        let (left, right) = if expr == "a*b" {
            ("9".repeat(48), "9".repeat(17))
        } else {
            let half = format!("0.5{}", "0".repeat(29));
            (half.clone(), half)
        };
        let (native, warning) =
            Decimal::from_literal(&left).mul_mysql(&Decimal::from_literal(&right));
        assert_eq!(warning, None);
        if !enabled || expr == "a*b" {
            assert_eq!(
                row["chunk"],
                json!(native.to_chunk_my_decimal_lossy().to_raw_bytes().to_vec()),
                "{sql}"
            );
        }
        report[format!("{expr} where")] = output;
    }
    // The window reads a real product page. Verify its SQL
    // output and copy the whole returned cell to the two-process check.
    let lag_sql = "SELECT LAG(p*p) OVER (ORDER BY x) FROM filtered ORDER BY x";
    let lag = fetch_traced(&fixture, lag_sql, true, 2 * usize::from(enabled), true);
    assert_eq!(lag["warnings"], json!([]));
    assert_eq!(lag["rows"].as_array().unwrap().len(), 3);
    assert_eq!(lag["rows"][0], json!({"result": null, "chunk": null}));
    // TiForth copies the product as Go does, with the zero integer word it
    // computed. The native LAG materializes the numeric value again, which
    // removes that word from a proper fraction.
    for (row, expected, limb) in [
        (1, "0.250000000000000000000000000000", 250_000_000u32),
        (2, "0.562500000000000000000000000000", 562_500_000u32),
    ] {
        let mut image = [0u8; 40];
        let (integer, first) = if enabled { (9, 8) } else { (0, 4) };
        image[..3].copy_from_slice(&[integer, stored_digits(enabled, 60), 30]);
        image[first..first + 4].copy_from_slice(&limb.to_le_bytes());
        assert_eq!(lag["rows"][row]["result"], expected);
        assert_eq!(lag["rows"][row]["chunk"], json!(image.to_vec()));
    }
    report["lag(p*p)"] = lag;
    let product = "999999999899999990000000000999999999999999999999000000000100000009999999999";
    let rounded = "123456788.999999999999999999999876544210";
    let quarter = "0.250000000000000000000000000000";
    let wide = power(79);
    // The native nine-word budget cuts a live integer limb from the
    // wrong operand in this asymmetric case. Check both orders explicitly.
    let asymmetric = if enabled {
        format!("{}123{}", power(30), "0".repeat(45))
    } else {
        power(78)
    };
    // `w*w` is 1e-34. Go and MySQL keep it for the next factor, 1e20. The
    // native product is rounded to the 30 digits shown.
    let tiny = if enabled {
        "0.000000000000010000000000000000"
    } else {
        "0.000000000000000000000000000000"
    };
    let opens = usize::from(enabled);
    for (expr, expected, stored, visible) in [
        ("a*b*c", product, 0, 0),
        ("d*c", product, 0, 0),
        ("e*f", &wide, 0, 0),
        ("g*h", &wide, 0, 0),
        ("i*j", &asymmetric, 0, 0),
        ("j*i", &asymmetric, 0, 0),
        ("k*l", rounded, 60, 30),
        ("m*n", "0.25", 2, 2),
        ("p*p", quarter, 60, 30),
        ("q*q", quarter, 30, 30),
        ("q*r", quarter, 31, 30),
        ("if(a>0,d*c,d)", product, 0, 0),
        ("case when a>0 then d*c else d end", product, 0, 0),
        ("s/t", "0.1667", 9, 4),
        ("s/t*t", "1.0000", 9, 4),
        (
            "u*v",
            "138698367765584515651729919342798354934279834.730711782505183661103729615000",
            30,
            30,
        ),
        ("p*p*s", quarter, 60, 30),
        ("k*l*s", rounded, 60, 30),
        ("p*p*p", "0.125000000000000000000000000000", 72, 30),
        ("w*w*x", tiny, 40, 30),
        ("wrapped", product, 0, 0),
    ] {
        let sql = if expr == "wrapped" {
            "SELECT val FROM (SELECT d*c AS val FROM factors LIMIT 1) w".to_owned()
        } else {
            format!("SELECT {expr} FROM factors")
        };
        let output = fetch(&fixture, &sql, true, opens);
        assert_eq!(output["warnings"], json!([]), "{sql}");
        assert_eq!(output["rows"].as_array().unwrap().len(), 1, "{sql}");
        let row = &output["rows"][0];
        assert_eq!(row["result"], expected, "{sql}");
        let raw: Vec<u8> = serde_json::from_value(row["chunk"].clone()).unwrap();
        let raw: [u8; 40] = raw.try_into().unwrap();
        assert_eq!(
            &raw[1..3],
            &[stored_digits(enabled, stored), visible],
            "{sql}"
        );
        if stored == 0 {
            let (value, warning) = MyDecimal::from_string(expected.as_bytes());
            assert_eq!(warning, None);
            assert_eq!(raw, value.to_raw_bytes(), "{sql}");
        }
        if matches!(expr, "p*p" | "s/t*t") {
            // R11/R32 still prevent the complete SQL plan. Feed the
            // actual projection cell to both group-result writers.
            let grouped = driver::physical_builder::check_first_row_product(raw);
            assert_eq!(&grouped[1..3], &[visible, visible], "{sql}");
            report[format!("first_row({expr})")] = json!(grouped.to_vec());
        }
        if expr == "s/t*t" {
            assert_eq!(
                u32::from_ne_bytes(raw[8..12].try_into().unwrap()),
                999_999_996
            );
        }
        if matches!(expr, "k*l" | "p*p" | "q*r") {
            // A SQL +0 parent prevents child takeover. Feed the actual
            // projection cell to the native addition kernel instead.
            let returned = Decimal::from_my_decimal(&MyDecimal::from_raw_bytes(raw).unwrap());
            let (added, warning) = returned.add_mysql(&Decimal::from_literal("0"));
            assert_eq!(warning, None);
            assert_eq!(
                raw,
                added.to_chunk_my_decimal_lossy().to_raw_bytes(),
                "{sql}"
            );
        }
        report[expr] = output;
    }
    // Go 455ad14a compares the digits it keeps past the 30 shown, so the first
    // product is not the literal it prints as. The native comparison is by the
    // shown digits.
    for (expr, equal) in [
        (
            "k*l=123456788.999999999999999999999876544210",
            i32::from(!enabled),
        ),
        ("p*p=q*r", 1),
    ] {
        let output = fetch(
            &fixture,
            &format!("SELECT {expr} FROM factors"),
            false,
            opens,
        );
        assert_eq!(
            output,
            json!({"rows":[{"chunk":null,"result":equal}],"warnings":[]})
        );
        report[expr] = output;
    }
    for (expr, expected) in [("sum(p*p)", quarter), ("sum(k*l)", rounded)] {
        let output = fetch(&fixture, &format!("SELECT {expr} FROM factors"), true, 0);
        assert_eq!(output["rows"][0]["result"], expected);
        assert_eq!(output["rows"][0]["chunk"][1], 30);
        assert_eq!(output["warnings"], json!([]));
        report[expr] = output;
    }
    let civil = fetch(
        &fixture,
        "SELECT CAST(t AS CHAR(21)) FROM instants",
        false,
        opens,
    );
    assert_eq!(civil["rows"][0]["result"], "2020-01-01 10:20:30.1");
    assert_eq!(civil["rows"][1]["result"], Value::Null);
    assert_eq!(civil["rows"].as_array().unwrap().len(), 2);
    assert_eq!(
        civil["warnings"],
        json!([["Warning", 1406, "Data Too Long, field len 21, data len 26"]])
    );
    report["civil"] = civil;
    fs::write(
        env::var("TIFORTH_UNIT_RESULT").unwrap(),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
}

// Root aggregate over a working DECIMAL. These are the text cells and
// warnings of Go 455ad14a with vectorized expressions both on and off.
fn decimal_aggregate(
    fixture: &Fixture,
    spec: &Value,
    sql: &str,
    expected: Value,
    required: Option<&str>,
) {
    let ctx = fixture.ctx(spec);
    let mut rows = Vec::new();
    let (result, events) = record_events(|| {
        collect_query(
            sql,
            fixture,
            &ctx,
            false,
            &mut Vec::new(),
            &mut rows,
            &mut Vec::new(),
        )
    });
    result.unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    let warnings = ctx.take_warnings();
    assert!(warnings.is_empty(), "{sql}: {warnings:?}");
    let mut observed: Vec<Vec<String>> = rows
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| match v {
                    Value::String(s) => s.to_owned(),
                    v => v.to_string(),
                })
                .collect()
        })
        .collect();
    // The direct grouped HashAgg has no ORDER BY. Compare the whole row,
    // including trailing decimal zeros, without prescribing its position.
    if required == Some("HashAgg") {
        observed.sort();
    }
    assert_eq!(json!(observed), expected, "{sql}");
    if let Some(name) = required {
        // A StreamAgg by how it runs, a HashAgg by its plan's name.
        let opened = |event: &&String| {
            let binding = event.strip_prefix("TiForth BP aggregate_strategy=");
            binding.is_some_and(|binding| {
                let mut words = binding.split_whitespace();
                words.any(|word| word.trim_start_matches("physical=") == name)
            })
        };
        let count = events.iter().filter(opened).count();
        assert_eq!(
            count,
            usize::from(ctx.statement_memory().tiforth_enabled()),
            "{sql}: {events:?}"
        );
    }
}

#[test]
fn division_through_topn_preserves_aggregate_inputs() {
    let mut fixture = Fixture::new();
    fixture.setup(&json!({"setup":[
        "CREATE TABLE divs (id BIGINT PRIMARY KEY, n BIGINT)",
        "INSERT INTO divs VALUES (1,9220557287087669248),(2,1),(3,1),(4,-4),(5,NULL),(6,7),(7,-999)"
    ]}));
    // The division has nine working fractional digits and four result
    // digits. Finalize after aggregating, not while importing the chunk.
    let subquery = "(SELECT n/3 AS v FROM divs ORDER BY n DESC LIMIT 6) x";
    let scalar = json!([[
        "-333.0000",
        "3073519095695889749.3333",
        "3073519095695889418.0000",
        "512253182615981569.66666667",
        "6"
    ]]);
    let grouped = json!([
        ["-333.0000", "1"],
        ["-1.3333", "1"],
        ["0.3333", "2"],
        ["2.3333", "1"],
        ["3073519095695889749.3333", "1"]
    ]);
    // HashAgg above TopN currently uses the host reader. Its result is
    // still part of the comparison. Require a typed HashAgg below instead.
    for (hint, stream) in [("STREAM_AGG()", true), ("HASH_AGG()", false)] {
        decimal_aggregate(
            &fixture,
            &Value::Null,
            &format!(
                "SELECT /*+ {hint} */ MIN(v), MAX(v), SUM(v), AVG(v), COUNT(v) FROM {subquery}"
            ),
            scalar.clone(),
            stream.then_some("ScalarAgg"),
        );
        decimal_aggregate(
            &fixture,
            &Value::Null,
            &format!("SELECT /*+ {hint} */ v, COUNT(*) FROM {subquery} GROUP BY v ORDER BY v"),
            grouped.clone(),
            stream.then_some("OrderedAgg"),
        );
    }
    decimal_aggregate(
        &fixture,
        &Value::Null,
        &format!("SELECT /*+ STREAM_AGG() */ COUNT(DISTINCT v) FROM {subquery}"),
        json!([["5"]]),
        None,
    );
}

#[test]
fn hash_aggregate_reads_decimal_keys_and_values() {
    let mut fixture = Fixture::new();
    fixture.setup(&json!({"setup":[
        "CREATE TABLE sums (id BIGINT PRIMARY KEY, v DECIMAL(23,4))",
        "INSERT INTO sums VALUES (1,2.3333),(2,2.3333),(3,-1.3333),(4,1.0000)"
    ]}));
    decimal_aggregate(
        &fixture,
        &json!({"blacklist":["count","min","max","sum","avg","firstrow"]}),
        "SELECT /*+ HASH_AGG() */ v, MIN(v), MAX(v), SUM(v), AVG(v), COUNT(v) FROM sums GROUP BY v",
        json!([
            [
                "-1.3333",
                "-1.3333",
                "-1.3333",
                "-1.3333",
                "-1.33330000",
                "1"
            ],
            ["1.0000", "1.0000", "1.0000", "1.0000", "1.00000000", "1"],
            ["2.3333", "2.3333", "2.3333", "4.6666", "2.33330000", "2"]
        ]),
        Some("HashAgg"),
    );
}

// A product keeps up to 36 fraction digits within its expression. Every key
// over it has the 30 digits a DECIMAL shows, so the operators of a plan agree
// on the equal rows. The results are those of MySQL 8.4.8, except for the wide
// product, which MySQL cuts to 65 digits. Go 455ad14a fails with 8029 Bad
// Number for a DISTINCT or a hash join, and its other operators sort, group
// and partition by different digits.
#[test]
fn product_keys_have_thirty_fraction_digits() {
    let mut fixture = Fixture::new();
    fixture.setup(&json!({"setup":[
        "CREATE TABLE tiny (id BIGINT PRIMARY KEY, p DECIMAL(40,20), w BIGINT, h DECIMAL(40,30))",
        "INSERT INTO tiny VALUES (1,0.0000000000000000001,2,0.000000000000000000000000000001),(2,0.00000000000000000123,1,0.000000000000000000000000000001),(3,0.00000000000000001,2,0.000000000000000000000000000001),(4,-0.0000000000000000001,1,0.000000000000000000000000000001),(5,0.5,1,0.000000000000000000000000000001),(6,0.0000000000000009,2,0.000000000000000000000000000001),(7,0.000000000000001,1,0.000000000000000000000000000001)",
        "CREATE TABLE wide (id BIGINT PRIMARY KEY, p DECIMAL(40,20))",
        "INSERT INTO wide VALUES (1,9999999999999999999.0000000000000001),(2,9999999999999999999.0000000000000001),(3,9999999999999999999.0000000000000002),(4,0.9999999999999999999)"
    ]}));
    let ctx = fixture.ctx(&Value::Null);
    if !ctx.statement_memory().tiforth_enabled() {
        // The native HashAgg and PARTITION BY refuse such a product.
        return;
    }
    let check = |sql: &str, expected: Value| {
        decimal_aggregate(&fixture, &Value::Null, sql, expected, None);
    };
    let products = "(SELECT id, w, p*p AS v FROM tiny ORDER BY id LIMIT 100)";
    let zeros = "0".repeat(24);
    // Rows 1 to 4 show as 0 and rows 6 and 7 as 1e-30.
    let [zero, least, quarter] = ["000000", "000001", "250000"].map(|digits| {
        let (first, last) = digits.split_at(3);
        format!("0.{first}{zeros}{last}")
    });
    for hint in ["HASH_AGG()", "STREAM_AGG()"] {
        check(
            &format!(
                "SELECT /*+ {hint} */ v, COUNT(*), MIN(id) FROM {products} x GROUP BY v ORDER BY v"
            ),
            json!([[zero, "4", "1"], [least, "2", "6"], [quarter, "1", "5"]]),
        );
        check(
            &format!(
                "SELECT /*+ {hint} */ v, w, COUNT(*) FROM {products} x GROUP BY v, w ORDER BY v, w"
            ),
            json!([
                [zero, "1", "2"],
                [zero, "2", "2"],
                [least, "1", "1"],
                [least, "2", "1"],
                [quarter, "1", "1"]
            ]),
        );
    }
    for (sql, count) in [
        ("SELECT COUNT(DISTINCT p*p) FROM tiny", "3"),
        // A quotient of a value with 30 fraction digits has more, too.
        ("SELECT COUNT(DISTINCT h/(id+2)) FROM tiny", "1"),
        ("SELECT COUNT(DISTINCT p*p) FROM wide", "3"),
    ] {
        check(sql, json!([[count]]));
    }
    for hint in ["HASH_JOIN(a, b)", "MERGE_JOIN(a, b)"] {
        for (on, pairs) in [("a.v = b.v", "21"), ("a.v = b.v AND a.w = b.w", "11")] {
            check(
                &format!(
                    "SELECT /*+ {hint} */ COUNT(*) FROM {products} a JOIN {products} b ON {on}"
                ),
                json!([[pairs]]),
            );
        }
    }
    for (order, rows) in [("v, w, id", "2413765"), ("v DESC, w, id", "5762413")] {
        let rows: Vec<_> = rows.chars().map(|id| json!([id.to_string()])).collect();
        check(
            &format!("SELECT id FROM {products} x ORDER BY {order}"),
            json!(rows),
        );
        check(
            &format!("SELECT id FROM {products} x ORDER BY {order} LIMIT 3"),
            json!(rows[..3]),
        );
    }
    for (window, results) in [
        ("COUNT(*) OVER (PARTITION BY v)", "4444122"),
        (
            "ROW_NUMBER() OVER (PARTITION BY v ORDER BY w, id)",
            "3142121",
        ),
        ("SUM(w) OVER (PARTITION BY v ORDER BY w)", "6262131"),
        ("RANK() OVER (ORDER BY v)", "1111755"),
        (
            "COUNT(*) OVER (ORDER BY v RANGE BETWEEN 1 PRECEDING AND CURRENT ROW)",
            "4444766",
        ),
    ] {
        let rows: Vec<_> = results
            .chars()
            .map(|value| json!([value.to_string()]))
            .collect();
        check(
            &format!("SELECT r FROM (SELECT id, {window} AS r FROM {products} x) y ORDER BY id"),
            json!(rows),
        );
    }
}
