//! Execute both historical sparse-table patterns and interrupt a genuinely parked producer.
use super::{Fixture, read_fixture, statement_replay::observe};
use serde_json::{Value, json};
use std::sync::{Mutex, mpsc};
use std::time::Duration;
use std::{env, fs};

static WAKE: Mutex<Option<mpsc::Sender<()>>> = Mutex::new(None);

pub(crate) fn producer_parked() {
    if let Some(sender) = WAKE.lock().unwrap().take() {
        let _ = sender.send(());
    }
}

#[test]
#[ignore = "run each proof setting in a separate native host process"]
fn sparse_statements() {
    let inputs = read_fixture("TIFORTH_BOUNDED_HISTORY_INPUTS");
    let proof = env::var("TIFORTH_EXPERIMENT_SQL_PUSH_PROOF").unwrap();
    let dop = env::var("TIFORTH_EXPERIMENT_SQL_COMPUTE_DOP").unwrap();
    let mut results = json!({});
    for case in inputs.as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        if proof != "off"
            && !(id == "bounded/fault_predicate" || (id == "bounded/legacy_limit" && dop == "1"))
        {
            continue;
        }
        let mut fixture = Fixture::new();
        fixture.setup(case);
        let sql = case["sql"].as_str().unwrap();
        let ctx = fixture.ctx(case);
        let ctx = if case["prepared"] == true {
            ctx.with_prepared_params(vec![].into())
        } else {
            ctx
        };
        let fetch = (id == "bounded/legacy_prepared_cursor").then_some(17);
        let (sender, receiver) = mpsc::channel();
        *WAKE.lock().unwrap() = Some(sender);
        let killer = ctx.statement_memory().sql_killer().clone();
        let interrupt = if proof == "close-first" {
            let killer = killer.clone();
            Some(std::thread::spawn(move || {
                let parked = receiver.recv_timeout(Duration::from_secs(20)).is_ok();
                killer.send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
                parked
            }))
        } else {
            None
        };
        let mut result = observe(&fixture, &ctx, sql, fetch);
        let signalled = WAKE.lock().unwrap().take().is_none();
        if let Some(thread) = interrupt {
            assert!(
                thread.join().unwrap(),
                "{id}: the native producer did not park"
            );
            killer.reset();
        }
        result["parked"] = json!(signalled);
        result["prepared"] = case["prepared"].clone();
        if proof != "off" {
            assert!(
                signalled,
                "{id}/{proof}: native pool did not observe a yield"
            );
            let resumed = if id == "bounded/fault_predicate" {
                inputs
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|q| q["id"] == "bounded/recovery_limit2")
                    .unwrap()["sql"]
                    .as_str()
                    .unwrap()
            } else {
                "SELECT 42"
            };
            result["recovery"] = observe(&fixture, &fixture.ctx(case), resumed, None);
            assert_eq!(result["recovery"]["error"], Value::Null);
        }
        results[id] = result;
    }
    assert!(!results.as_object().unwrap().is_empty());
    fs::write(
        env::var("TIFORTH_UNIT_RESULT").unwrap(),
        serde_json::to_vec(&results).unwrap(),
    )
    .unwrap();
}
