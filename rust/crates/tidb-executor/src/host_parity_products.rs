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
        let mut rs = driver::open_query_stmt(&query, &fixture.catalog, "test", &ctx)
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

/// The error a statement ends with before its first row.
fn refused(fixture: &Fixture, sql: &str) -> Value {
    let ctx = fixture.ctx(&Value::Null);
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("expected a SELECT");
    };
    let mut rs = driver::open_query_stmt(&query, &fixture.catalog, "test", &ctx).unwrap();
    let mut batch = rs.new_chunk();
    let error = rs.next(&mut batch).expect_err(sql).to_mysql_error();
    assert_eq!((error.code, batch.num_rows()), (1690, 0), "{sql}");
    json!({"error":[error.code, error.message.to_string()]})
}

// On both sides of the largest i128, a product keeps the fractional digit
// that its result scale of zero hides, as the native product does.
fn check_i128_boundary() {
    use tiforth_types::DecimalIntermediate;
    let one = DecimalIntermediate::from_words(false, 1, 0, 0, [1, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
    for sign in ["", "-"] {
        for (tenths, retained) in [(7, 700_000_000), (8, 800_000_000)] {
            let text = format!("{sign}17014118346046923173168730371588410572.{tenths}");
            let (value, err) = MyDecimal::from_string(text.as_bytes());
            assert_eq!(err, None);
            let mut raw = value.to_raw_bytes();
            raw[2] = 0;
            let native = Decimal::from_my_decimal(&MyDecimal::from_raw_bytes(raw).unwrap());
            let (oracle, warning) = native.decimal_mul(&Decimal::from_literal("1"));
            assert_eq!(warning, None);
            let expected = oracle.to_my_decimal().to_raw_bytes();
            let words = raw[4..].as_chunks::<4>().0;
            let left = DecimalIntermediate::from_words(
                raw[3] != 0,
                raw[0],
                raw[1],
                raw[2],
                std::array::from_fn(|i| u32::from_ne_bytes(words[i])),
            )
            .unwrap();
            let product = left.multiply_words(one).unwrap();
            let (neg, integer, fraction, result, limbs) = product.words().unwrap();
            let mut got = [0; 40];
            got[..4].copy_from_slice(&[integer, fraction, result, u8::from(neg)]);
            for (word, w) in got[4..].as_chunks_mut::<4>().0.iter_mut().zip(limbs) {
                word.copy_from_slice(&w.to_ne_bytes());
            }
            assert_eq!(got, expected, "{text}");
            assert_eq!(limbs[5], retained);
        }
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
        "CREATE TABLE factors (a DECIMAL(48,0), b DECIMAL(17,0), c DECIMAL(10,0), d DECIMAL(65,0), e DECIMAL(65,0), f DECIMAL(17,0), g DECIMAL(57,1), h DECIMAL(27,1), i DECIMAL(64,18), j DECIMAL(34,0), k DECIMAL(40,30), l DECIMAL(40,30), m DECIMAL(10,1), n DECIMAL(10,1), p DECIMAL(40,30), q DECIMAL(40,15), r DECIMAL(40,16), s DECIMAL(1,0), t DECIMAL(1,0), u DECIMAL(45,0), v DECIMAL(45,30))",
        format!("INSERT INTO factors VALUES ({},{},{},{first},{},{},{}.0,{}.0,{}.000000000000000000,{}123,0.{},123456789.{}999,0.5,0.5,0.5,0.5,0.5,1,6,123456789012345678901234567890123456789012345,1.123456789012345678901234567890)", "9".repeat(48),"9".repeat(17),"9".repeat(10),power(63),power(16),power(54),power(25),power(45),power(30),"9".repeat(30),"0".repeat(27)),
        "CREATE TABLE filtered (x BIGINT NOT NULL, y BIGINT NOT NULL, a DECIMAL(48,0), b DECIMAL(17,0), p DECIMAL(40,30))",
        format!("INSERT INTO filtered VALUES (1,2,{},{},0.5),(2,1,1,1,0.75),(3,3,NULL,NULL,NULL)", "9".repeat(48), "9".repeat(17)),
        "CREATE TABLE instants (t DATETIME(6))",
        "INSERT INTO instants VALUES ('2020-01-01 10:20:30.123456'),(NULL)"
    ]}));
    let mut report = json!({});

    check_i128_boundary();
    // Check the actual cell including the storage scale, working digits,
    // padding and sign. Only the first row survives the selection. The native
    // product counts the digits of whole words, also of ones that are zero.
    for (expr, visible, digits, scale) in [
        (
            "a*b",
            "99999999999999998999999999999999999999999999999900000000000000001",
            if enabled { 65 } else { 72 },
            0,
        ),
        ("p*p", "0.250000000000000000000000000000", 0, 31),
    ] {
        let sql = format!("SELECT {expr} FROM filtered WHERE x<y");
        let output = fetch_traced(&fixture, &sql, true, usize::from(enabled), true);
        assert_eq!(output["warnings"], json!([]), "{sql}");
        assert_eq!(output["rows"].as_array().unwrap().len(), 1, "{sql}");
        let row = &output["rows"][0];
        assert_eq!(row["result"], visible, "{sql}");
        let mut image = [0u8; 40];
        if expr == "a*b" {
            let (value, warning) = MyDecimal::from_string(visible.as_bytes());
            assert_eq!(warning, None);
            image = value.to_raw_bytes();
        } else {
            image[1..3].copy_from_slice(&[scale, 30]);
            image[4..8].copy_from_slice(&250_000_000u32.to_le_bytes());
        }
        image[0] = digits;
        assert_eq!(row["chunk"], json!(image.to_vec()), "{sql}");
        report[format!("{expr} where")] = output;
    }
    // The window reads a real product page. Verify its SQL
    // output and copy the whole returned cell to the two-process check.
    let lag_sql = "SELECT LAG(p*p) OVER (ORDER BY x) FROM filtered ORDER BY x";
    let lag = fetch_traced(&fixture, lag_sql, true, 2 * usize::from(enabled), true);
    assert_eq!(lag["warnings"], json!([]));
    assert_eq!(lag["rows"].as_array().unwrap().len(), 3);
    assert_eq!(lag["rows"][0], json!({"result": null, "chunk": null}));
    for (row, expected, limb) in [
        (1, "0.250000000000000000000000000000", 250_000_000u32),
        (2, "0.562500000000000000000000000000", 562_500_000u32),
    ] {
        let mut image = [0u8; 40];
        image[1..3].copy_from_slice(&[31, 30]);
        image[4..8].copy_from_slice(&limb.to_le_bytes());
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
    let opens = usize::from(enabled);
    for (expr, expected, stored, visible) in [
        ("a*b*c", product, 0, 0),
        ("d*c", product, 0, 0),
        ("e*f", &wide, 0, 0),
        ("g*h", &wide, 0, 2),
        ("i*j", &asymmetric, 0, 18),
        ("j*i", &asymmetric, 0, 18),
        ("k*l", rounded, 31, 30),
        ("m*n", "0.25", 2, 2),
        ("p*p", quarter, 31, 30),
        ("q*q", quarter, 30, 30),
        ("q*r", quarter, 31, 30),
        ("if(a>0,d*c,d)", product, 0, 0),
        ("case when a>0 then d*c else d end", product, 0, 0),
        ("s/t", "0.1667", 9, 4),
        ("s/t*t", "1.0000", 9, 4),
        (
            "u*v",
            "138698367765584515651729919342798354934279834.730711782505183661103729615000",
            27,
            30,
        ),
        ("p*p*s", quarter, 31, 30),
        ("k*l*s", rounded, 31, 30),
        ("p*p*p", "0.125000000000000000000000000000", 31, 30),
        ("wrapped", product, 0, 0),
    ] {
        let sql = if expr == "wrapped" {
            "SELECT val FROM (SELECT d*c AS val FROM factors LIMIT 1) w".to_owned()
        } else {
            format!("SELECT {expr} FROM factors")
        };
        // As Go, the native product adds up the digits that its operands
        // declare, here 82. TiForth looks at the product, which fits
        // (docs/decimal-representation.md).
        if !enabled && matches!(expr, "a*b*c" | "e*f" | "g*h") {
            report[expr] = refused(&fixture, &sql);
            continue;
        }
        let output = fetch(&fixture, &sql, true, opens);
        assert_eq!(output["warnings"], json!([]), "{sql}");
        assert_eq!(output["rows"].as_array().unwrap().len(), 1, "{sql}");
        let row = &output["rows"][0];
        assert_eq!(row["result"], expected, "{sql}");
        let raw: Vec<u8> = serde_json::from_value(row["chunk"].clone()).unwrap();
        let raw: [u8; 40] = raw.try_into().unwrap();
        assert_eq!(&raw[1..3], &[stored, visible], "{sql}");
        if stored == 0 {
            // The product counts the digits of whole words.
            let (value, warning) = MyDecimal::from_string(expected.as_bytes());
            assert_eq!(warning, None);
            let mut image = value.to_raw_bytes();
            image[0] = image[0].next_multiple_of(9);
            image[2] = visible;
            assert_eq!(raw, image, "{sql}");
        }
        if matches!(expr, "p*p" | "s/t*t") {
            // R11/R32 still prevent the complete SQL plan. Feed the
            // actual projection cell to both group-result writers.
            let grouped = crate::builder::tiforth::check_first_row_product(raw);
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
            let (added, warning) = returned.decimal_add(&Decimal::from_literal("0"));
            assert_eq!(warning, None);
            assert_eq!(returned, added, "{sql}");
            let image = added.to_my_decimal().to_raw_bytes();
            assert_eq!(raw[1..3], image[1..3], "{sql}");
        }
        report[expr] = output;
    }
    // The product has digits past the 30 that it shows.
    for (expr, equal) in [
        ("k*l=123456788.999999999999999999999876544210", 0),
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
    assert_eq!(json!(observed), expected, "{sql}: {events:?}");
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

// One statement can compute an expression twice, and TiForth and the native
// engine can each compute it once: a node with a function that TiForth does not
// have, such as LIKE, is native, and so are the keys of an IndexHashJoin. Both
// must give one value, in both modes.
#[test]
fn an_expression_computed_twice_is_equal_to_itself() {
    let mut fixture = Fixture::new();
    fixture.setup(&json!({"setup":[
        // `total` is the product, rounded to the 30 digits a column can hold.
        "CREATE TABLE t (id INT PRIMARY KEY, price DECIMAL(38,18), qty DECIMAL(38,18), total DECIMAL(65,30), KEY (total))",
        "INSERT INTO t VALUES (1,1.234567890123456789,2.000000000000000001,2.469135780246913579234567890123),(2,3.141592653589793238,1.000000000000000007,3.141592653589793259991148575129),(3,10.5,2.0,21),(4,2.718281828459045235,1.414213562373095049,3.844231028159116824893214146446)"
    ]}));
    let enabled = (fixture.ctx(&Value::Null).statement_memory()).tiforth_enabled();
    let check = |sql: &str, expected: Value| {
        decimal_aggregate(&fixture, &Value::Null, sql, expected, None);
    };
    for expr in [
        "price*qty",
        "price/3",
        "price/qty",
        "price*1.5",
        "price*2",
        "price*qty*qty",
        "price*qty/7",
        "price/3*qty",
        "price/3/7",
        "qty/id",
        "price*price/qty",
        "CAST(price AS DOUBLE)*qty",
        "price*id",
        "-price*qty",
        "IF(id>1,price*qty,price)",
        // A CAST of `price*qty` cuts digits and warns.
        "CAST(price*id AS DECIMAL(65,30))",
        "COALESCE(price*qty,0)",
        "price*qty*100000000",
    ] {
        let computed = format!("SELECT id, price, qty, {expr} AS v");
        for (rows, filter) in [
            ("FROM t ORDER BY id LIMIT 10", ""),
            ("FROM t ORDER BY id LIMIT 10", " AND id LIKE '%'"),
            ("FROM t WHERE id LIKE '%' ORDER BY id LIMIT 10", ""),
            ("FROM t ORDER BY price LIMIT 10", ""),
            (", ROW_NUMBER() OVER (ORDER BY id) r FROM t", ""),
            (", ROW_NUMBER() OVER (ORDER BY price) r FROM t", ""),
        ] {
            check(
                &format!("SELECT COUNT(*) FROM ({computed} {rows}) x WHERE v = {expr}{filter}"),
                json!([["4"]]),
            );
        }
        // A native join refuses a key with more than 30 fraction digits, which
        // a quotient and the product of the two columns have.
        if !enabled && (expr.contains('/') || expr.contains("price*qty")) {
            continue;
        }
        check(
            &format!(
                "SELECT COUNT(*) FROM t JOIN ({computed} FROM t) x ON t.id = x.id WHERE v = {}",
                ["price", "qty", "id"]
                    .iter()
                    .fold(expr.to_owned(), |text, name| {
                        text.replace(name, &format!("t.{name}"))
                    })
            ),
            json!([["4"]]),
        );
    }
    let products = "(SELECT id, price*qty v FROM t)";
    let ids = |last: i32| json!((1..=last).map(|id| [id.to_string()]).collect::<Vec<_>>());
    check(
        &format!(
            "SELECT id FROM {products} a WHERE NOT EXISTS (SELECT 1 FROM {products} b WHERE b.v < a.v)"
        ),
        ids(1),
    );
    check(
        &format!("SELECT COUNT(*) FROM {products} a, {products} b WHERE a.v <> b.v"),
        json!([["12"]]),
    );
    // The sums of the products in exact arithmetic, rounded to 30 digits.
    check(
        "SELECT id, SUM(price*qty) OVER (ORDER BY id) FROM t",
        json!([
            ["1", "2.469135780246913579234567890123"],
            ["2", "5.610728433836706839225716465252"],
            ["3", "26.610728433836706839225716465252"],
            ["4", "30.454959461995823664118930611698"]
        ]),
    );
    for order in ["id", "price"] {
        let window = format!(
            "(SELECT id, price, qty, price*qty v, ROW_NUMBER() OVER (ORDER BY {order}) r FROM t) x"
        );
        check(
            &format!("SELECT id FROM {window} WHERE v = price*qty ORDER BY id"),
            ids(4),
        );
        // A Selection hands up the rows of a Window by the names of its schema.
        check(
            &format!("SELECT id FROM {window} WHERE v > 20"),
            json!([["3"]]),
        );
        check(
            &format!("SELECT id, v = price*qty FROM {window} ORDER BY id"),
            json!((1..=4)
                .map(|id| [id.to_string(), "1".to_owned()])
                .collect::<Vec<_>>()),
        );
    }
    // A native join refuses such keys, cuts them or drops their rows.
    if !enabled {
        return;
    }
    for hint in [
        "HASH_JOIN(a, b)",
        "MERGE_JOIN(a, b)",
        "INL_HASH_JOIN(b)",
        "INL_JOIN(b)",
    ] {
        // The index join looks up by `id`, or by the stored product.
        for on in [
            "a.id = b.id AND a.price*a.qty = b.price*b.qty",
            "a.id = b.id AND a.price/7 = b.price/7",
            "a.id = b.id AND a.qty/a.price = b.qty/b.price",
            "a.id = b.id AND a.total = b.price*b.qty",
            "a.price*a.qty = b.total",
        ] {
            check(
                &format!("SELECT /*+ {hint} */ a.id FROM t a JOIN t b ON {on} ORDER BY a.id"),
                ids(4),
            );
        }
    }
}

/// A product has up to 36 fraction digits while it is computed. One that the
/// native engine computes and one that TiForth computes agree in all of them,
/// whichever of the two engines compares them.
#[test]
fn a_native_product_is_equal_to_a_tiforth_one_past_thirty_digits() {
    let mut fixture = Fixture::new();
    fixture.setup(&json!({"setup":[
        "CREATE TABLE t (id INT PRIMARY KEY, p DECIMAL(38,18), q DECIMAL(38,18))",
        "INSERT INTO t VALUES (1,1.234567890123456789,2.000000000000000001),(2,-3.141592653589793238,1.000000000000000007),(3,0.000000000000000999,0.000000000000000999),(4,2.718281828459045235,1.414213562373095049)"
    ]}));
    let enabled = (fixture.ctx(&Value::Null).statement_memory()).tiforth_enabled();
    // TiForth has no LIKE, so the Projection that computes one is native.
    let native = "(SELECT id, p, q, p*q AS v, id LIKE '%' AS l FROM t ORDER BY id LIMIT 10)";
    let tiforth = "(SELECT id, p, q, p*q AS v, id > 0 AS l FROM t ORDER BY id LIMIT 10)";
    // `projected`: a TiForth Projection computes a product. Otherwise only the
    // Selection does, which records no list of its functions.
    let check = |sql: &str, projected: bool| {
        let ctx = fixture.ctx(&Value::Null);
        let mut rows = Vec::new();
        let (result, events) = record_events(|| {
            let (names, chunks) = (&mut Vec::new(), &mut Vec::new());
            collect_query(sql, &fixture, &ctx, false, names, &mut rows, chunks)
        });
        result.unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(json!(rows), json!([[4]]), "{sql}: {events:?}");
        let products = events.iter().filter(|event| {
            event.starts_with("TiForth SQL bound ") && event.contains("MultiplyDecimal")
        });
        let expected = usize::from(enabled && projected);
        assert_eq!(products.count(), expected, "{sql}: {events:?}");
        let selection = |event: &String| event.contains(" Selection tiforth");
        assert!(
            projected || events.iter().any(selection) == enabled,
            "{sql}: {events:?}"
        );
    };
    // The products differ from what SQL shows of them.
    check(
        &format!("SELECT COUNT(*) FROM {tiforth} x WHERE v <> CAST(v AS DECIMAL(65,30)) AND l"),
        true,
    );
    check(
        &format!("SELECT COUNT(*) FROM {native} x WHERE v = p*q AND l"),
        false,
    );
    check(
        &format!("SELECT COUNT(*) FROM {tiforth} x WHERE v = p*q AND id LIKE '%'"),
        true,
    );
    // A native hash join refuses such keys.
    if !enabled {
        return;
    }
    for build in ["a", "b"] {
        check(
        &format!(
            "SELECT /*+ HASH_JOIN_BUILD({build}) */ COUNT(*) FROM {native} a JOIN {tiforth} b ON a.v = b.v WHERE a.l AND b.l"
            ),
            true,
        );
    }
}

/// A native Projection below a Sort appends the keys it computes to the
/// columns the Sort hands up. A member above reads only the latter, on any
/// number of tasks, whatever the keys' type.
#[test]
fn a_sort_by_a_native_expression_hands_up_its_own_columns() {
    let mut fixture = Fixture::new();
    fixture.setup(&json!({"setup":[
        "CREATE TABLE p (id INT PRIMARY KEY, n DECIMAL(10,2), m DECIMAL(20,4))",
        "INSERT INTO p VALUES (1,1.5,3.25),(2,-2.25,1),(3,NULL,2),(4,1000000.75,0),(5,0,-1)"
    ]}));
    let ids = |ids: &[u32]| json!(ids.iter().map(|id| [id.to_string()]).collect::<Vec<_>>());
    for (order, rows) in [
        ("n + m", ids(&[3, 2, 5, 1])),
        ("n + m DESC", ids(&[1, 5, 2, 3])),
        ("n + m, id DESC", ids(&[3, 2, 5, 1])),
        ("n IS NULL DESC, m - n DESC", ids(&[3, 2, 1, 5])),
        ("CONCAT(n, m) DESC", ids(&[1, 5, 2, 3])),
        ("n + m LIMIT 3", ids(&[3, 2, 5])),
        ("n + m LIMIT 1, 2", ids(&[2, 5])),
    ] {
        for filter in ["id IN (1, 2, 3, 5)", "id <> 4"] {
            let sql = format!("SELECT id FROM p WHERE {filter} ORDER BY {order}");
            decimal_aggregate(&fixture, &json!({}), &sql, rows.clone(), None);
        }
    }
    // The columns above are DECIMALs too, and an aggregate or a Window reads
    // them.
    for (sql, rows) in [
        (
            "SELECT n, id, m FROM p WHERE id IN (1, 2, 3, 5) ORDER BY n + m DESC",
            json!([
                ["1.50", "1", "3.2500"],
                ["0.00", "5", "-1.0000"],
                ["-2.25", "2", "1.0000"],
                ["null", "3", "2.0000"]
            ]),
        ),
        (
            "SELECT id, ROW_NUMBER() OVER (ORDER BY n + m DESC) FROM p WHERE id IN (1, 2, 3, 5)",
            json!([["1", "1"], ["5", "2"], ["2", "3"], ["3", "4"]]),
        ),
        (
            "SELECT id * 2, m FROM (SELECT id, m FROM p WHERE id IN (1, 2, 3, 5) ORDER BY n + m LIMIT 9) t",
            json!([["6", "2.0000"], ["4", "1.0000"], ["10", "-1.0000"], ["2", "3.2500"]]),
        ),
    ] {
        decimal_aggregate(&fixture, &json!({}), sql, rows, None);
    }
}

/// The pull-up of an aggregate above an Apply infers the AVG again. It took no
/// session then, so the AVG had 4 digits more than its argument whatever
/// `div_precision_increment` was. The rows are those of Go and MySQL.
#[test]
fn a_decorrelated_avg_has_the_digits_of_the_session() {
    let mut fixture = Fixture::new();
    fixture.setup(&json!({"setup":[
        "CREATE TABLE p (id INT PRIMARY KEY, g INT, i INT, v DECIMAL(10,2))",
        "INSERT INTO p VALUES (1,1,1,1.00),(2,1,1,1.00),(3,1,2,2.00),(4,2,5,0.50)"
    ]}));
    for (increment, i, v, five, half) in [
        (4, "1.3333", "1.333333", "5.0000", "0.500000"),
        (
            10,
            "1.3333333333",
            "1.333333333333",
            "5.0000000000",
            "0.500000000000",
        ),
    ] {
        decimal_aggregate(
            &fixture,
            &json!({"div_precision_increment": increment}),
            "SELECT id, (SELECT AVG(i) FROM p i WHERE i.g = o.g), (SELECT AVG(v) FROM p i WHERE i.g = o.g) FROM p o ORDER BY id",
            json!([["1", i, v], ["2", i, v], ["3", i, v], ["4", five, half]]),
            None,
        );
        decimal_aggregate(
            &fixture,
            &json!({"div_precision_increment": increment}),
            "SELECT id FROM p o WHERE v > (SELECT AVG(v) FROM p i WHERE i.g = o.g)",
            json!([["3"]]),
            None,
        );
    }
}

/// Go declares AVG of a DECIMAL(40,30) with 34 fraction digits and returns
/// them. With TiForth on every plan node returns 30, as MySQL 8.4.8 does
/// (#refine:#310).
#[test]
fn avg_has_at_most_thirty_fraction_digits() {
    let mut fixture = Fixture::new();
    fixture.setup(&json!({"setup":[
        "CREATE TABLE p (id INT PRIMARY KEY, g INT, v DECIMAL(40,30), a DECIMAL(38,18), b DECIMAL(38,18), d DATE DEFAULT '2020-01-01')",
        "INSERT INTO p (id, g, v, a, b) VALUES (1,1,1,1.234567890123456789,2.000000000000000001),(2,1,0,2.5,3.141592653589793238),(3,1,0,1.1,1.000000000000000007),(4,2,1.000000000000000000000000000001,0.1,0.000000000000000003),(5,2,2,NULL,1)"
    ]}));
    let ctx = fixture.ctx(&Value::Null);
    if !ctx.statement_memory().tiforth_enabled() {
        // Go's 34 digits.
        return;
    }
    let check = |sql: &str, expected: Value| {
        decimal_aggregate(&fixture, &Value::Null, sql, expected, None);
    };
    let third = format!("0.{}", "3".repeat(30));
    let half = format!("0.5{}", "0".repeat(29));
    let one = format!("1.{}", "0".repeat(30));
    let past_one = format!("1.{}1", "0".repeat(29));
    let past_half = format!("1.5{}1", "0".repeat(28));
    for hint in ["HASH_AGG()", "STREAM_AGG()"] {
        for rows in ["p", "(SELECT * FROM p ORDER BY g, id LIMIT 9) p"] {
            check(
                &format!("SELECT /*+ {hint} */ AVG(v) FROM {rows}"),
                json!([[format!("0.8{}", "0".repeat(29))]]),
            );
            check(
                &format!("SELECT /*+ {hint} */ AVG(DISTINCT v) FROM {rows} WHERE id < 4"),
                json!([[half]]),
            );
            check(
                &format!(
                    "SELECT /*+ {hint} */ g, AVG(v), AVG(a*b) FROM {rows} GROUP BY g ORDER BY g"
                ),
                json!([
                    ["1", third, "3.807705804740465560644855963374"],
                    ["2", past_half, "0.000000000000000000300000000000"]
                ]),
            );
        }
    }
    // The AVG of a group of one row is a cast, which stays native.
    let zero = format!("0.{}", "0".repeat(30));
    let two = format!("2.{}", "0".repeat(30));
    check(
        "SELECT id, AVG(a*b), AVG(v) FROM p GROUP BY id ORDER BY id",
        json!([
            ["1", "2.469135780246913579234567890123", one],
            ["2", "7.853981633974483095000000000000", zero],
            ["3", "1.100000000000000007700000000000", zero],
            ["4", "0.000000000000000000300000000000", past_one],
            ["5", "null", two]
        ]),
    );
    // What reads the mean reads those 30 digits.
    let doubled = format!("0.{}", "6".repeat(30));
    check(
        "SELECT IFNULL(AVG(v), 0), AVG(v) + 1, AVG(v) * 2 FROM p WHERE id < 4",
        json!([[third, format!("1.{}", "3".repeat(30)), doubled]]),
    );
    check(
        "SELECT AVG(v) OVER (PARTITION BY g ORDER BY id) FROM p ORDER BY id",
        json!([[one], [half], [third], [past_one], [past_half]]),
    );
    // A correlated AVG that becomes a Join below an aggregate keeps the type.
    check(
        "SELECT id FROM p o WHERE v > (SELECT AVG(v) FROM p i WHERE i.g = o.g) ORDER BY id",
        json!([["1"], ["5"]]),
    );
    check(
        "SELECT id, (SELECT AVG(v) FROM p i WHERE i.g = o.g) FROM p o WHERE id > 3 ORDER BY id",
        json!([["4", past_half], ["5", past_half]]),
    );
    let means = "(SELECT g, AVG(v) x FROM p GROUP BY g)";
    // An INTERVAL frame stays native. Its mean is that of the other window and
    // that of the aggregate.
    let native = "AVG(v) OVER (PARTITION BY g ORDER BY d RANGE BETWEEN INTERVAL 9 DAY PRECEDING AND INTERVAL 9 DAY FOLLOWING)";
    check(
        &format!("SELECT SUM(m = n), SUM(n = x), COUNT(*) FROM (SELECT g, AVG(v) OVER (PARTITION BY g) m, {native} n FROM p) w JOIN {means} y ON w.g = y.g"),
        json!([["5", "5", "5"]]),
    );
    check(
        &format!("SELECT MAX(x), MIN(x), SUM(x), AVG(x) FROM {means} y"),
        json!([[
            past_half,
            third,
            format!("1.8{}4", "3".repeat(28)),
            format!("0.91{}7", "6".repeat(27))
        ]]),
    );
    check(
        &format!("SELECT x, COUNT(*) FROM {means} y GROUP BY x ORDER BY x DESC"),
        json!([[past_half, "1"], [third, "1"]]),
    );
    for hint in ["HASH_JOIN(y, z)", "MERGE_JOIN(y, z)"] {
        check(
            &format!(
                "SELECT /*+ {hint} */ y.g FROM {means} y JOIN {means} z ON y.x = z.x ORDER BY y.g"
            ),
            json!([["1"], ["2"]]),
        );
    }
}
