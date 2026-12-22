//! Planner-level replay of the bounded SELECT cases from verify_push.py.
use super::{EVENTS, Fixture, collect_query, context};
use serde_json::{Value, json};
use std::{env, fs, sync::Arc};
use tidb_execdetails::ruv2_metrics::RUV2Metrics;

#[cfg(feature = "tiforth")]
#[path = "host_parity_binding_report.rs"]
mod binding_report;
#[cfg(feature = "tiforth")]
#[path = "host_parity_push_refusal.rs"]
mod refusal;

fn ru(metrics: &RUV2Metrics) -> Value {
    json!({"l1": super::meters::executor_units(metrics, "l1"),
           "l2": super::meters::executor_units(metrics, "l2")})
}

pub(super) fn go_case(id: &str) -> &'static Value {
    static CASES: std::sync::LazyLock<Value> =
        std::sync::LazyLock::new(|| super::read_fixture("TIFORTH_BOUNDED_GO_ROWS"));
    CASES.get(id).unwrap_or_else(|| panic!("no fixed Go row result for {id}"))
}

#[test]
#[ignore = "run from host-tests/tidb/run.sh to select the native or TiForth route"]
fn sql_shapes() {
    let enabled = env::var("TIDB_TIFORTH_ENABLED").unwrap() == "on";
    let parallel = env::var("TIFORTH_UNIT_BOUNDED_PARALLEL").as_deref() == Ok("on");
    let mut fixture = Fixture::new();
    let spec = json!({"blacklist": ["lt", "gt"], "concurrency": 1});
    let ctx = context(&fixture.store, &spec);
    crate::run_create_table_on(
        "CREATE TABLE sparse_rows (a BIGINT, b BIGINT, tag BIGINT NOT NULL)",
        &mut fixture.catalog,
    )
    .unwrap();
    let mut inserts = Vec::new();
    let mut source = Vec::new();
    for i in 0..14 * 32_i64 {
        let (a, b) = if i >= 32 && matches!(i % 32, 5 | 6 | 24) {
            (
                Some(-i),
                match i % 32 {
                    5 => None,
                    6 => Some(-i),
                    _ => Some(i % 64),
                },
            )
        } else {
            ((i % 2 == 0).then_some(0), Some(i))
        };
        let sql_value = |v: Option<i64>| v.map_or_else(|| "NULL".to_owned(), |n| n.to_string());
        inserts.push(format!("({},{},{})", sql_value(a), sql_value(b), -(i + 1)));
        source.push((a, b));
    }
    let insert = format!("INSERT INTO sparse_rows VALUES {}", inserts.join(","));
    crate::run_insert_on(&insert, &mut fixture.catalog, &ctx).unwrap();
    let scan_sql = "SELECT _tidb_rowid, a, b, tag FROM sparse_rows ORDER BY _tidb_rowid";
    let (mut scan_fields, mut stored, mut scan_chunks) = (vec![], vec![], vec![]);
    collect_query(
        scan_sql,
        &fixture,
        &ctx,
        false,
        &mut scan_fields,
        &mut stored,
        &mut scan_chunks,
    )
    .unwrap();
    let scan_warnings: Vec<_> = ctx
        .take_warnings()
        .iter()
        .map(|w| json!([w.level, w.code(), w.message()]))
        .collect();
    assert_eq!(stored.len(), source.len());
    let handles: Vec<i64> = stored.iter().map(|row| row[0].as_i64().unwrap()).collect();
    assert!(handles.windows(2).all(|w| w[0] < w[1]));
    assert!(handles[0] < 200 && *handles.last().unwrap() > 305);
    for (i, (row, (a, b))) in stored.iter().zip(&source).enumerate() {
        assert_eq!(row[1], json!(a));
        assert_eq!(row[2], json!(b));
        assert_eq!(row[3], json!(-(i as i64 + 1)));
    }

    let mut observations = Vec::new();
    // The parallel control follows a drained two-task statement with a
    // fresh serial LIMIT on the same catalog and store.
    let two_ranges = env::var("TIFORTH_EXPERIMENT_SQL_SINGLE_RANGE").as_deref() == Ok("off");
    let cases: &[&str] = if parallel && two_ranges {
        &[
            "all",
            "limit",
            "handles",
            "ordered",
            "restricted",
            "unsupported",
            "prepared",
            "prepared_cursor",
        ]
    } else if parallel {
        &["all", "limit"]
    } else {
        &[
            "limit",
            "all",
            "handles",
            "reordered",
            "wrong_projection",
            "offset",
            "ordered",
            "restricted",
            "prepared",
            "prepared_cursor",
        ]
    };
    for &id in cases {
        let (projection, predicate) = match id {
            "handles" => (
                "_tidb_rowid AS row_handle, tag < _tidb_rowid AS comparison",
                "tag < 0",
            ),
            "reordered" => (
                "a AS signed_input, b < a AS comparison, b AS original_b, b AS repeated_b",
                "a < 0",
            ),
            "wrong_projection" | "unsupported" => ("b AS kept_b, a > b AS comparison", "a < 0"),
            _ => ("b AS kept_b, a < b AS comparison", "a < 0"),
        };
        let suffix = match id {
            "limit" | "reordered" | "wrong_projection" => " LIMIT 10",
            "prepared" if !parallel => " LIMIT 10",
            "offset" => " LIMIT 10 OFFSET 3",
            "ordered" => " ORDER BY _tidb_rowid DESC",
            "restricted" => " AND _tidb_rowid BETWEEN 200 AND 305",
            _ => "",
        };
        let sql = format!("SELECT {projection} FROM sparse_rows WHERE {predicate}{suffix}");
        let prepared = matches!(id, "prepared" | "prepared_cursor");
        let metrics = Arc::new(RUV2Metrics::new());
        let run_ctx = ctx.clone().with_ruv2_metrics(Some(metrics.clone()));
        let run_ctx = if prepared {
            run_ctx.with_prepared_params(vec![].into())
        } else {
            run_ctx
        };
        let (mut fields, mut rows, mut chunks) = (Vec::new(), Vec::new(), Vec::new());
        eprintln!("bounded statement begin {id}");
        #[cfg(feature = "tiforth")]
        let binding = enabled && parallel && matches!(id, "all" | "limit");
        #[cfg(feature = "tiforth")]
        if binding {
            tiforth_functions::scalar::host_parity_binding::begin();
        }
        EVENTS.with_borrow_mut(|e| *e = Some(Vec::new()));
        let error = collect_query(
            &sql,
            &fixture,
            &run_ctx,
            id == "prepared_cursor",
            &mut fields,
            &mut rows,
            &mut chunks,
        )
        .err()
        .map(|error| {
            let error = error.to_mysql_error();
            json!({"code":error.code, "message":error.message,
                   "sqlstate":std::str::from_utf8(&error.state).unwrap()})
        });
        let events = EVENTS.with_borrow_mut(|e| e.take().unwrap());
        let warnings: Vec<_> = run_ctx
            .take_warnings()
            .iter()
            .map(|w| json!([w.level, w.code(), w.message()]))
            .collect();
        eprintln!("bounded statement end {id}");
        let routed = enabled && cfg!(feature = "tiforth");
        if id == "prepared_cursor" && error.is_none() {
            if routed {
                // The pull fragment materializes its executor pages before
                // the server splits them into client FETCH packets.
                assert_eq!(chunks, [32, 7], "materialized cursor pages");
            } else {
                assert_eq!(chunks, [7, 7, 7, 7, 7, 4], "native cursor fetches");
            }
        }
        let stages: &[&str] = match id {
            _ if !routed => &[],
            "offset" => &["Selection", "Projection"],
            "ordered" => &["FilterProjection", "Projection"],
            "prepared" if !parallel => &["Selection", "Projection"],
            "prepared" | "prepared_cursor" => &["FilterProjection"],
            _ => &["Push"],
        };
        let opens = super::check_shared_opens(&events, stages, id);
        assert_eq!(opens, stages.len(), "{id} opens: {events:?}");
        let native = events
            .iter()
            .any(|e| e.contains("::projection::ProjectionExec<"));
        assert_eq!(native, !routed, "{id} result operator: {events:?}");
        observations.push(json!({
            "id":format!("bounded/{id}"), "sql":sql, "route":if opens > 0 {"tiforth"} else {"native"},
            "rows":rows, "fields":fields, "chunks":chunks, "events":events, "ruv2":ru(&metrics),
            "warnings":warnings, "prepared":prepared, "error":error,
        }));
        #[cfg(feature = "tiforth")]
        if binding {
            let (identities, events) = binding_report::finish(id, source.len(), rows.len());
            let result = observations.last_mut().unwrap();
            result["binding_identities"] = identities;
            result["binding_events"] = json!(events);
        }
        if id == "all" {
            observations.last_mut().unwrap()["source"] = json!({
                "sql":scan_sql, "fields":scan_fields, "rows":stored, "chunks":scan_chunks,
                "warnings":scan_warnings,
            });
            // Identify the scan split from the hidden handles actually read.
            observations.last_mut().unwrap()["range_split"] =
                json!(handles.partition_point(|key| *key < 256));
            observations.last_mut().unwrap()["selection_mask"] = json!(
                source
                    .iter()
                    .map(|(a, _)| a.is_some_and(|v| v < 0))
                    .collect::<Vec<_>>()
            );
        }
        if id == "restricted" {
            observations.last_mut().unwrap()["selection_mask"] = json!(
                source
                    .iter()
                    .zip(&handles)
                    .filter(|(_, handle)| (200..=305).contains(*handle))
                    .map(|((a, _), _)| a.is_some_and(|v| v < 0))
                    .collect::<Vec<_>>()
            );
        }
    }
    fs::write(
        env::var("TIFORTH_UNIT_BOUNDED_RESULT").unwrap(),
        serde_json::to_vec(&observations).unwrap(),
    )
    .unwrap();
}
