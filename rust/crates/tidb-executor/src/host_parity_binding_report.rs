//! Finish the statement before persisting its normalized actual object references.
use serde_json::{Value, json};
use tiforth_functions::scalar::host_parity_binding;

pub(super) fn finish(id: &str, input_rows: usize, output_rows: usize) -> (Value, Vec<String>) {
    let unlimited = id == "all";
    let (proof, binding_events) = host_parity_binding::finish(if unlimited { 2 } else { 1 });
    let mut identities = json!({});
    for stage in proof {
        let mut by_task = json!({});
        let mut observed_rows = 0;
        for task in stage.by_task {
            by_task[task.task.to_string()] = json!({"operator":task.operator, "comparison":task.comparison,
                "kind":task.kind, "calls":task.calls, "rows":task.rows});
            observed_rows += task.rows;
        }
        if stage.stage == "projection" {
            assert_eq!(
                observed_rows, output_rows,
                "bound projection invocations and delivered rows"
            );
        } else if unlimited {
            assert_eq!(
                observed_rows, input_rows,
                "bound selection invocations and stored rows"
            );
        }
        identities[stage.stage] = json!({"registered_operator":stage.registered_operator,
            "planned_comparison":stage.planned_comparison,"kind":stage.kind,"by_task":by_task});
    }
    (identities, binding_events)
}
