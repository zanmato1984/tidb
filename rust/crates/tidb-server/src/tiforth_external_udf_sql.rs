//! Compare the effect of native and TiForth-selected projection over fresh SQL sessions.
use serde_json::{Value, json};
use std::{env, fs, path::Path};
use tidb_datatype::Datum;
use tidb_executor::StmtOutput;
use tidb_expr::tiforth_scalar::counts;
use tidb_session::{Session, StmtResult};

// The lib test's process allocator is the one host_parity_legacy_cursor.rs
// installs (Jemalloc with the `jemalloc` feature), shared by every fixture.

const CASES: [&str; 4] = ["flow", "fresh", "null_only", "without_explain"];
const UNKNOWN_COLUMN: &str =
    "SELECT CAST(LAST_INSERT_ID(v) AS SIGNED) FROM udf6 WHERE udf6_missing_column=1";
const READ: &str = "SELECT CAST(LAST_INSERT_ID() AS SIGNED) AS remembered";

fn load(root: &Path, scenario: &str) -> Value {
    let path = root.join(scenario).join("input.json");
    serde_json::from_slice(&fs::read(&path).expect("read SQL fixture")).expect("valid fixture JSON")
}

fn rows_as_text(rows: Vec<Vec<Datum>>) -> Vec<Vec<Option<String>>> {
    rows.into_iter()
        .map(|row| {
            row.into_iter()
                .map(|value| {
                    (!value.is_null()).then(|| {
                        String::from_utf8(value.to_bytes().expect("SQL text value"))
                            .expect("UTF-8 fixture value")
                    })
                })
                .collect()
        })
        .collect()
}

fn record(session: &mut Session, scenario: &str, phase: &str, id: &str, sql: &str) -> Option<u16> {
    let before = counts();
    eprintln!("UDF6_BEGIN {scenario}/{phase}/{id}");
    let result = session.run_with_columns(sql);
    let after = counts();
    eprintln!("UDF6_END {scenario}/{phase}/{id}");
    let delta: [usize; 4] = std::array::from_fn(|index| {
        after[index]
            .checked_sub(before[index])
            .expect("monotonic counter")
    });
    let warnings = if phase == "setup" {
        None
    } else {
        let StmtResult::Rows(warnings) = session.run("SHOW WARNINGS").expect("warning result")
        else {
            panic!("SHOW WARNINGS did not return rows");
        };
        Some(rows_as_text(warnings))
    };
    let (output, error) = match result {
        Ok(StmtOutput::Rows { rows, columns }) => {
            let metadata: Vec<_> = columns
                .into_iter()
                .map(|(name, ty)| {
                    json!({
                        "name": name,
                        "type": ty.code().mysql_type(),
                        "flags": ty.raw_flags(),
                        "width": ty.flen(),
                        "decimal": ty.decimal(),
                        "charset": ty.charset_name(),
                        "collation": ty.collation_name(),
                    })
                })
                .collect();
            (
                json!({"kind": "rows", "rows": rows_as_text(rows), "fields": metadata}),
                None,
            )
        }
        Ok(StmtOutput::Affected(n)) => (json!({"kind": "affected", "rows": n}), None),
        Ok(StmtOutput::Done(done)) => (json!({"kind": "done", "changed": done}), None),
        Err(error) => {
            let error = error.to_mysql_error();
            (
                json!({
                    "kind": "error",
                    "code": error.code,
                    "sqlstate": std::str::from_utf8(&error.state).expect("error SQLSTATE"),
                    "message": error.message,
                }),
                Some(error.code),
            )
        }
    };
    println!(
        "UDF6_RESULT {}",
        json!({
            "scenario": scenario,
            "phase": phase,
            "id": id,
            "sql": sql,
            "output": output,
            "warnings": warnings,
            "counters": delta,
        })
    );
    error
}

fn setup(scenario: &str, input: &Value) -> Session {
    let mut session = Session::new();
    for (index, sql) in [
        "SET tidb_executor_concurrency=1",
        "SET tidb_enable_collect_execution_info=OFF",
    ]
    .into_iter()
    .chain(
        input["setup"]
            .as_array()
            .expect("setup statements")
            .iter()
            .map(|sql| sql.as_str().expect("setup SQL")),
    )
    .enumerate()
    {
        assert_eq!(
            record(&mut session, scenario, "setup", &index.to_string(), sql),
            None
        );
    }
    session
}

#[test]
fn external_udf_sql_replay() {
    let root = env::var_os("TIFORTH_UDF6_INPUT").expect("reference fixture directory");
    let root = Path::new(&root);
    for scenario in CASES {
        let input = load(root, scenario);
        let mut session = setup(scenario, &input);
        for query in input["queries"].as_array().expect("fixture queries") {
            let id = query["id"].as_str().expect("query ID");
            let sql = query["sql"].as_str().expect("query SQL");
            // Keep executing after a SQL error so the receipt includes the
            // session's subsequent statements and any observed partial effects.
            let _ = record(&mut session, scenario, "query", id, sql);
        }
    }

    let flow = load(root, "flow");
    let mut session = setup("recovery", &flow);
    assert_eq!(
        record(
            &mut session,
            "recovery",
            "query",
            "unknown_column",
            UNKNOWN_COLUMN
        ),
        Some(1054)
    );
    assert_eq!(
        record(&mut session, "recovery", "query", "read_after_error", READ),
        None
    );
    let write = flow["queries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|query| query["id"] == "masked_write")
        .expect("effectful recovery statement");
    assert_eq!(
        record(
            &mut session,
            "recovery",
            "query",
            "write_after_error",
            write["sql"].as_str().unwrap()
        ),
        None
    );
    assert_eq!(
        record(
            &mut session,
            "recovery",
            "query",
            "read_after_recovery",
            READ
        ),
        None
    );
}
