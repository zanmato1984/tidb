//! Replay the two original Projection sources at the SQL driver's physical entry.
use super::{
    EVENTS, Fixture, cell, collect_query, context, field, meters::executor_units, read_fixture,
    values,
};
use serde_json::{Value, json};
use std::{env, fs, sync::Arc};
use tidb_execdetails::ruv2_metrics::RUV2Metrics;

#[test]
#[ignore = "changes to the two fragment switches require a fresh process"]
fn original_queries() {
    let input = read_fixture("TIFORTH_LEGACY_INPUT");
    let mut observations = json!({});
    for case in input["queries"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let sql = case["sql"].as_str().unwrap();
        let mut fixture = Fixture::new();
        fixture.setup(case);
        let table = case["table"].as_str().unwrap();
        let (scan_fields, source) = crate::driver::run_select_meta_on(
            &format!("SELECT * FROM {table}"),
            &fixture.catalog,
            &context(&fixture.store, &Value::Null),
        )
        .unwrap();
        let metrics = Arc::new(RUV2Metrics::new());
        let ctx = fixture.ctx(case).with_ruv2_metrics(Some(metrics.clone()));
        let tidb_ast::Stmt::Query(q) = ctx.parse(sql).unwrap() else {
            panic!("expected SELECT")
        };
        let tidb_ast::QueryStmt::Select(select) = &*q else {
            panic!("expected SELECT")
        };
        let (cols, plan) = crate::explain_select_stmt(
            select,
            &fixture.catalog,
            "test",
            &ctx,
            crate::ExplainFormat::parse("row").unwrap(),
        )
        .unwrap();
        let slot = |key| cols.iter().position(|(name, _)| name == key).unwrap();
        let plan: Vec<_> = plan
            .iter()
            .map(|row| json!([cell(&row[slot("id")]), cell(&row[slot("task")])]))
            .collect();
        EVENTS.with_borrow_mut(|e| *e = Some(vec![]));
        let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
        let response = collect_query(
            sql,
            &fixture,
            &ctx,
            false,
            &mut fields,
            &mut rows,
            &mut chunks,
        );
        let error = response.err().map(|err| {
            let e = err.to_mysql_error();
            json!({"code":e.code, "sqlstate":std::str::from_utf8(&e.state).unwrap(), "message":e.message})
        });
        let events = EVENTS.with_borrow_mut(|e| e.take().unwrap());
        let warnings: Vec<_> = ctx
            .take_warnings()
            .iter()
            .map(|w| json!([w.level, w.code(), w.message()]))
            .collect();
        ctx.statement_memory().finish_statement();
        observations[id] = json!({"sql":sql,"rows":rows,"fields":fields,"error":error,"warnings":warnings,
            "plan":plan,"chunks":chunks,"events":events,"scan_rows":values(&source),
            "scan_fields":scan_fields.iter().map(field).collect::<Vec<_>>(),"ru":executor_units(&metrics,"l2")});
    }
    fs::write(
        env::var("TIFORTH_LEGACY_RESULT").unwrap(),
        serde_json::to_vec(&json!({"queries":observations})).unwrap(),
    )
    .unwrap();
}
