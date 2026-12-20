//! Locate observations at the Rust TiDB RecordSet boundary.
use super::*;

fn drain(fixture: &Fixture, spec: &Value, retained: usize, deny: bool, selected: bool) -> Value {
    let ctx = fixture.ctx(spec);
    let memory = ctx.statement_memory();
    let sql = spec["sql"].as_str().unwrap();
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("expected the original LOCATE SELECT");
    };
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let mut rs =
        driver::open_query_meta_stmt_with_physical(&query, None, &fixture.catalog, "test", &ctx)
            .unwrap();
    let fields: Vec<_> = rs.columns().iter().map(field).collect();
    let types: Vec<_> = rs.columns().iter().map(|(_, ty)| ty.clone()).collect();
    let mut saved = Vec::new();
    let error = loop {
        let mut page = rs.new_chunk();
        if retained != 0 && saved.is_empty() {
            page.set_required_rows(retained.min(32) as isize, 32);
        }
        if deny {
            #[cfg(feature = "tiforth")]
            {
                assert!(tidb_tiforth_statement::host_parity_take_refusal(&memory).is_none());
                tidb_tiforth_statement::host_parity_limit_next_grant(&memory);
            }
        }
        if let Err(error) = rs.next(&mut page) {
            let error = error.to_mysql_error();
            assert!(deny && saved.is_empty());
            assert_eq!(page.num_rows(), 0);
            assert_eq!(error.code, 8175);
            break Some(
                json!({"code":error.code, "sqlstate":std::str::from_utf8(&error.state).unwrap(),
                              "message":error.message}),
            );
        }
        assert!(!deny, "the limited allocation did not fail");
        if page.num_rows() == 0 {
            rs.finish().unwrap();
            break None;
        }
        saved.push(page);
    };
    drop(rs);
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    let opens = events
        .iter()
        .filter(|event| event.starts_with("TiForth experimental SQL Projection opened "))
        .count();
    assert_eq!(opens, usize::from(selected));
    memory.finish_statement();
    let after_close = memory.bytes_consumed();
    assert_eq!(after_close, 0);
    assert!(ctx.take_warnings().is_empty());

    // The RecordSet hands the caller its own native chunks. Read them after
    // closing the producer, then take the original logical slice size.
    let page_rows: Vec<_> = saved.iter().map(|page| page.num_rows()).collect();
    let rows: Vec<_> = saved
        .iter()
        .flat_map(|page| {
            let types = &types;
            (0..page.num_rows()).map(move |index| {
                json!(
                    page.get_row(index)
                        .get_datum_row(types)
                        .iter()
                        .map(cell)
                        .collect::<Vec<_>>()
                )
            })
        })
        .collect();
    if !deny {
        assert_eq!(rows, *spec["go"]["rows"].as_array().unwrap());
    }
    let prefix: Vec<_> = rows.iter().take(retained).collect();
    let mut result = json!({
        "fields":fields,"rows":rows,"retained_rows_after_close":prefix,"page_rows":page_rows,
        "after_close":after_close,"route":if selected {"tiforth"} else {"native"},
        "error":error,"warnings":0
    });
    #[cfg(feature = "tiforth")]
    if deny {
        let (site, bytes) = tidb_tiforth_statement::host_parity_take_refusal(&memory).unwrap();
        result["denied_site"] = json!(super::site_key(site));
        result["denied_bytes"] = json!(bytes);
    }
    result
}

pub(super) fn observe(fixture: &Fixture, spec: &Value, selected: bool) -> Option<Value> {
    if let Some(retain) = spec["locate_retained_rows"].as_u64() {
        let first_denial = (selected && spec["locate_first_denial"] == true)
            .then(|| drain(fixture, spec, 0, true, selected));
        let retained = drain(fixture, spec, retain as usize, false, selected);
        return Some(json!({"first_denial":first_denial, "retained":retained,
                           "carrier":"caller-owned Rust TiDB record-set chunks"}));
    }
    let partitions = spec["locate_partitions"].as_array()?;
    assert_eq!(partitions.len(), 2);
    let start = std::sync::Barrier::new(partitions.len());
    let partitions = std::thread::scope(|threads| {
        partitions
            .iter()
            .map(|partition| {
                let start = &start;
                threads.spawn(move || {
                    start.wait();
                    let mut fixture = Fixture::new();
                    fixture.setup(partition);
                    let ctx = context(&fixture.store, &Value::Null);
                    let scan = driver::run_select_on(
                        partition["scan_sql"].as_str().unwrap(),
                        &fixture.catalog,
                        &ctx,
                    )
                    .unwrap();
                    let scanned = json!(scan_values(&scan, partition));
                    assert_eq!(&scanned, &partition["scan_expected"]);
                    let mut result = drain(&fixture, partition, 0, false, selected);
                    result["scan_rows"] = scanned;
                    result
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect::<Vec<_>>()
    });
    Some(json!({"partitions":partitions, "scope":"independent Rust TiDB statements"}))
}
