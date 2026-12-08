//! Reproduce the two bounded-push Projection refusals in verify_push.py.
use super::{EVENTS, Fixture, RUV2Metrics, collect_query, go_case, ru};
use serde_json::{Value, json};
use std::{env, fs, sync::Arc};

fn probe(fixture: &Fixture, sql: &str, quota: i64, prefix: usize) -> Value {
    let metrics = Arc::new(RUV2Metrics::new());
    let ctx = fixture
        .ctx(&json!({"quota":quota, "blacklist":["lt","gt"]}))
        .with_ruv2_metrics(Some(metrics.clone()));
    assert_eq!(ctx.statement_memory().quota(), quota);
    // The producer and allocator can run on a worker. These boundaries let the
    // report match their native trace events to this particular statement.
    eprintln!("bounded refusal begin prefix={prefix} quota={quota}");
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
    let error = collect_query(
        sql,
        fixture,
        &ctx,
        false,
        &mut fields,
        &mut rows,
        &mut chunks,
    )
    .err()
    .map(|err| err.to_mysql_error().code);
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    ctx.statement_memory().finish_statement();
    eprintln!("bounded refusal end prefix={prefix} quota={quota}");
    assert!(
        events
            .iter()
            .any(|e| e.ends_with("::tiforth_sql_push::SqlPush")),
        "bounded push did not open at {quota}: {events:?}"
    );
    json!({"sql":sql,"quota":quota,"error":error,"rows":rows,"chunks":chunks,"ruv2":ru(&metrics),"route":"tiforth"})
}

#[test]
#[ignore = "run from host-tests/tidb-stream/run.sh in the jemalloc unit build"]
fn failed_projection() {
    let terms = (0..32)
        .map(|i| {
            let term = if i % 2 == 0 { "w < v" } else { "v < w" };
            format!("{term} AS c{i}")
        })
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!("SELECT {terms} FROM meter WHERE a < b");
    let mut cases = vec![];
    for prefix in [0, 32] {
        let mut fixture = Fixture::new();
        let mut input = vec!["(1,2,3,4)".to_owned(); prefix];
        for i in 0..32 {
            let v = if i % 3 == 0 { "NULL" } else { "3" };
            let w = if i % 3 == 1 { "NULL" } else { "4" };
            input.push(format!("(1,2,{v},{w})"));
        }
        let go = go_case(&format!("meter/push_{prefix}"));
        assert_eq!(sql, go["sql"].as_str().unwrap());
        let expected = go["rows"].as_array().unwrap();
        fixture.setup(&json!({"setup":[
            "CREATE TABLE meter (a BIGINT NOT NULL, b BIGINT NOT NULL, v BIGINT, w BIGINT)",
            format!("INSERT INTO meter VALUES {}", input.join(","))
        ]}));
        let mut high = 1 << 30;
        let normal = probe(&fixture, &sql, high, prefix);
        assert!(normal["error"].is_null());
        assert_eq!(normal["rows"], go["rows"]);
        let input_rows = input.len();
        let mut want = json!({"TableReaderExecutor":input_rows,"SelectionExec":2*input_rows});
        if prefix != 0 {
            want["ProjectionExec"] = json!((4 + 32) * prefix);
        }
        let mut low = 1;
        let refusal = loop {
            assert!(
                low <= high,
                "no Projection refusal after {prefix} accepted rows"
            );
            let quota = low + (high - low) / 2;
            let result = probe(&fixture, &sql, quota, prefix);
            if result["error"].is_null() {
                assert_eq!(result["rows"], go["rows"]);
                high = quota - 1;
                continue;
            }
            assert_eq!(result["error"], 8175, "unexpected error at {quota}");
            let rows = result["rows"].as_array().unwrap();
            assert!(rows.len() <= prefix && rows == &expected[..rows.len()]);
            if result["ruv2"]["l2"] == want {
                break result;
            }
            low = quota + 1;
        };
        cases.push(json!({"prefix":prefix, "control":normal, "refusal":refusal}));
    }
    fs::write(
        env::var("TIFORTH_UNIT_BOUNDED_RESULT").unwrap(),
        serde_json::to_vec(&cases).unwrap(),
    )
    .unwrap();
}
