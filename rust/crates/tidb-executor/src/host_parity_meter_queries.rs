//! Replay the original SQL memory-control statements under both route settings.
use super::{Fixture, read_fixture};
use serde_json::json;
use std::{env, fs};

#[test]
#[ignore = "run the in-process meter statements with isolated pull and push settings"]
fn original_queries() {
    let cases = read_fixture("TIFORTH_METER_INPUTS");
    let push = env::var("TIFORTH_METER_PATH").unwrap() == "push";
    let mut results = json!({});
    for case in cases.as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let name = id.strip_prefix("meter/").unwrap();
        if name.starts_with("push_") != push {
            continue;
        }
        let mut fixture = Fixture::new();
        // Go reuses its test database. Every Rust statement gets a fresh catalog and store.
        let setup = case["setup"].as_array().unwrap();
        assert!(
            setup[0]
                .as_str()
                .unwrap()
                .starts_with("DROP TABLE IF EXISTS ")
        );
        fixture.setup(&json!({"id":id, "setup":&setup[1..]}));
        let ctx = fixture.ctx(case);
        let sql = case["sql"].as_str().unwrap();
        results[id] = super::statement_replay::observe(&fixture, &ctx, sql, None);
    }
    assert!(!results.as_object().unwrap().is_empty());
    fs::write(
        env::var("TIFORTH_UNIT_RESULT").unwrap(),
        serde_json::to_vec(&results).unwrap(),
    )
    .unwrap();
}
