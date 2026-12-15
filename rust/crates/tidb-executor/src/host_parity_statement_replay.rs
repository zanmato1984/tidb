//! Preserve the caller-visible result, route evidence and account of one native statement.
use super::{EVENTS, Fixture, StmtContext, collect_query_with_fetch_size};
use serde_json::{Value, json};

pub(super) fn observe(
    fixture: &Fixture,
    ctx: &StmtContext,
    sql: &str,
    fetch_size: Option<isize>,
) -> Value {
    let memory = ctx.statement_memory();
    let opening = memory.bytes_consumed();
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
    let result = collect_query_with_fetch_size(
        sql,
        fixture,
        ctx,
        fetch_size,
        &mut fields,
        &mut rows,
        &mut chunks,
    );
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    let error = result.err().map(|error| {
        let err = error.to_mysql_error();
        json!({"code":err.code, "sqlstate":std::str::from_utf8(&err.state).unwrap(), "message":err.message})
    });
    let warnings: Vec<_> = ctx
        .take_warnings()
        .iter()
        .map(|w| json!([w.level, w.code(), w.message()]))
        .collect();
    memory.finish_statement();
    json!({"sql":sql, "quota":memory.quota(), "opening_bytes":opening, "after_close":memory.bytes_consumed(),
        "fields":fields, "rows":rows, "chunks":chunks, "events":events, "error":error, "warnings":warnings})
}
