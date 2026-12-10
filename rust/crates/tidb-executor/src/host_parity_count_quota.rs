//! Original COUNT tables through the SQL RecordSet and statement tracker.
use super::*;

fn execute(fixture: &Fixture, spec: &Value, cap: i64, selected: bool) -> Value {
    let mut settings = spec.clone();
    settings["quota"] = json!(cap);
    let ctx = fixture.ctx(&settings);
    let memory = ctx.statement_memory();
    assert_eq!(memory.quota(), cap);
    assert_eq!(memory.bytes_consumed(), 0);
    #[cfg(feature = "tiforth")]
    assert!(tidb_tiforth_statement::host_parity_take_refusal(&memory).is_none());

    let tidb_ast::Stmt::Query(query) = ctx.parse(spec["sql"].as_str().unwrap()).unwrap() else {
        panic!("expected the archived COUNT SELECT");
    };
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let mut rs =
        driver::open_query_meta_stmt_with_physical(&query, None, &fixture.catalog, "test", &ctx)
            .unwrap();
    let fields: Vec<_> = rs.columns().iter().map(field).collect();
    let types: Vec<_> = rs.columns().iter().map(|(_, ty)| ty.clone()).collect();
    let mut saved = Vec::new();
    let error = loop {
        let mut batch = rs.new_chunk();
        if let Err(error) = rs.next(&mut batch) {
            assert_eq!(batch.num_rows(), 0);
            let error = error.to_mysql_error();
            break Some(
                json!({"code":error.code,"sqlstate":std::str::from_utf8(&error.state).unwrap(),
                              "message":error.message}),
            );
        }
        if batch.num_rows() == 0 {
            rs.finish().unwrap();
            break None;
        }
        saved.push(batch);
    };
    drop(rs);
    let tracker_after_close = memory.bytes_consumed();
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    let opened = events
        .iter()
        .filter(|event| event.starts_with("TiForth experimental SQL COUNT opened "))
        .count();
    assert_eq!(opened, usize::from(selected), "{events:?}");
    #[cfg(feature = "tiforth")]
    let refusal = tidb_tiforth_statement::host_parity_take_refusal(&memory)
        .map(|(site, bytes)| json!({"site":site,"bytes":bytes}));
    #[cfg(not(feature = "tiforth"))]
    let refusal: Option<Value> = None;

    let page_rows: Vec<_> = saved.iter().map(|page| page.num_rows()).collect();
    let delivered: Vec<Vec<Value>> = saved
        .iter()
        .map(|page| {
            (0..page.num_rows())
                .map(|idx| {
                    json!(
                        page.get_row(idx)
                            .get_datum_row(&types)
                            .iter()
                            .map(cell)
                            .collect::<Vec<_>>()
                    )
                })
                .collect()
        })
        .collect();
    let retained = spec["retained_page"]
        .as_u64()
        .and_then(|ordinal| delivered.get(ordinal as usize - 1));
    let rows: Vec<_> = delivered.iter().flatten().cloned().collect();
    drop(saved);
    let tracker_after_release = memory.bytes_consumed();
    let session_after_release = memory.session_tracker().bytes_consumed();
    assert_eq!((tracker_after_release, session_after_release), (0, 0));
    memory.finish_statement();
    let warning_count = ctx.take_warnings().len();
    if let Some(failure) = &error {
        assert_eq!(failure["code"], 8175);
    } else {
        if selected {
            let go = &spec["go"];
            let mut observed = rows.clone();
            let mut expected = go["rows"].as_array().unwrap().clone();
            observed.sort_by_cached_key(Value::to_string);
            expected.sort_by_cached_key(Value::to_string);
            assert_eq!(observed, expected, "{}: Go COUNT rows", spec["id"]);
            let names = fields.iter().map(|field| &field["name"]).collect::<Vec<_>>();
            assert_eq!(json!(names), go["field_names"]);
            assert!(go["error"].is_null());
            assert_eq!(json!(warning_count), go["warning_count"]);
        }
        assert!(refusal.is_none());
    }
    json!({"quota":cap,"route":if selected {"tiforth"} else {"native"},
           "fields":fields,"rows":rows,"page_rows":page_rows,"retained_after_close":retained,
           "tracker_after_close":tracker_after_close,"tracker_after_release":tracker_after_release,
           "session_after_release":session_after_release,"error":error,"refusal":refusal,
           "warnings":warning_count,"events":events})
}

#[test]
#[ignore = "run by the SQL host harness with isolated process settings"]
fn original_count_quotas() {
    let input = env::var_os("TIFORTH_COUNT_QUOTA_INPUT").unwrap();
    let fixtures: Vec<Value> = serde_json::from_slice(&fs::read(input).unwrap()).unwrap();
    let mode = env::var("TIFORTH_EXPERIMENT_SQL_COUNT").unwrap();
    let selected = mode == "on" && cfg!(feature = "tiforth");
    let mut observations = Vec::new();
    for spec in fixtures {
        let mut fixture = Fixture::new();
        fixture.setup(&spec);
        let scan = driver::run_select_on(
            spec["scan_sql"].as_str().unwrap(),
            &fixture.catalog,
            &context(&fixture.store, &Value::Null),
        )
        .unwrap();
        let scan_rows = values(&scan);
        assert_eq!(
            json!(scan_rows),
            json!(
                spec["keys"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|key| json!([key]))
                    .collect::<Vec<_>>()
            )
        );
        let probes: Vec<_> = spec["limits"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|_| selected)
            .map(|limit| {
                let attempt = execute(&fixture, &spec, limit["bytes"].as_i64().unwrap(), selected);
                json!({"input_control":limit["name"],"result":attempt})
            })
            .collect();
        let recovery = execute(
            &fixture,
            &spec,
            spec["recovery_bytes"].as_i64().unwrap(),
            selected,
        );
        assert!(recovery["error"].is_null());
        observations.push(json!({"id":spec["id"],"scan_rows":scan_rows,
                                  "probes":probes,"recovery":recovery}));
    }
    let result = json!({"host":"rust-tidb","mode":mode,
                        "allocator":if cfg!(feature = "tiforth-jemalloc") {"jemalloc"} else {"platform"},
                        "cases":observations});
    fs::write(
        env::var_os("TIFORTH_COUNT_QUOTA_OUTPUT").unwrap(),
        result.to_string(),
    )
    .unwrap();
}
