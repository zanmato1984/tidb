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
        .map(|(site, bytes)| json!({"site":super::site_key(site),"bytes":bytes}));
    #[cfg(not(feature = "tiforth"))]
    let refusal: Option<Value> = None;

    let page_rows: Vec<_> = saved.iter().map(|page| page.num_rows()).collect();
    let delivered: Vec<Vec<Value>> = saved
        .iter()
        .map(|page| {
            (0..page.num_rows())
                .map(|idx| {
                    json!(page
                        .get_row(idx)
                        .get_datum_row(&types)
                        .iter()
                        .map(cell)
                        .collect::<Vec<_>>())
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
            let names = fields
                .iter()
                .map(|field| &field["name"])
                .collect::<Vec<_>>();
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
    let mode = env::var("TIDB_TIFORTH_ENABLED").unwrap();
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
            json!(spec["keys"]
                .as_array()
                .unwrap()
                .iter()
                .map(|key| json!([key]))
                .collect::<Vec<_>>())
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

/// One statement of the COUNT/HashAgg route tests at HashAgg concurrency
/// `(partial, final)`, on the route or (`native`) on the native executors.
#[cfg(feature = "tiforth")]
struct Tasked {
    rows: Vec<Value>,
    chunks: Vec<usize>,
    error: Option<u16>,
    message: Option<String>,
    events: Vec<String>,
    peak: i64,
}

#[cfg(feature = "tiforth")]
impl Tasked {
    fn opened(&self, needle: &str) -> bool {
        self.events.iter().any(|event| event.starts_with(needle))
    }

    /// The key-only COUNT's route opened: alone, or with the Projection that
    /// orders its outputs in its segment.
    fn opened_count(&self) -> bool {
        self.opened("TiForth experimental SQL COUNT opened ")
            || self.opened("TiForth experimental SQL CountProjection opened ")
    }

    fn event(&self, prefix: &str) -> Option<&str> {
        self.events
            .iter()
            .find(|event| event.starts_with(prefix))
            .map(String::as_str)
    }

    /// A `key=value` field of the first event with `prefix`.
    fn field(&self, prefix: &str, key: &str) -> Option<u64> {
        let key = format!("{key}=");
        self.event(prefix)?
            .split(' ')
            .find_map(|field| field.strip_prefix(key.as_str()))
            .map(|value| value.parse().unwrap())
    }
}

#[cfg(feature = "tiforth")]
fn tasked(
    fixture: &Fixture,
    sql: &str,
    workers: (usize, usize),
    quota: i64,
    oom: OomAction,
    native: bool,
) -> Tasked {
    tasked_spill(fixture, sql, workers, quota, oom, native, true)
}

/// The caller's chunk size of the route tests.
#[cfg(feature = "tiforth")]
const TASKED_MAX_CHUNK: usize = 1024;

/// [`tasked`] with temporary storage on OOM on or (`spill` false) off.
#[cfg(feature = "tiforth")]
fn tasked_spill(
    fixture: &Fixture,
    sql: &str,
    workers: (usize, usize),
    quota: i64,
    oom: OomAction,
    native: bool,
    spill: bool,
) -> Tasked {
    fixture.session.configure(quota, oom, false);
    let spec = json!({"spill": spill, "blacklist": ["count"], "chunk_rows": 32, "max_chunk_rows": TASKED_MAX_CHUNK});
    let ctx = statement(&fixture.store, &spec, fixture.session.statement(), false)
        .with_hashagg_concurrency(workers.0, workers.1);
    assert_eq!(ctx.hashagg_concurrency(), workers);
    let memory = ctx.statement_memory();
    let _native = native.then(|| crate::driver::begin_native_fixture(&fixture.session));
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
    let outcome = collect_query(
        sql,
        fixture,
        &ctx,
        false,
        &mut fields,
        &mut rows,
        &mut chunks,
    );
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    let peak = memory.stmt_tracker().max_consumed();
    memory.finish_statement();
    let error = outcome.err().map(|error| error.to_mysql_error());
    rows.sort_by_cached_key(Value::to_string);
    Tasked {
        rows,
        chunks,
        error: error.as_ref().map(|error| error.code),
        message: error.map(|error| error.message),
        events,
        peak,
    }
}

/// The route fills the caller's chunk across its 32-row result pages at
/// every spill kind and task count: ceil(rows / max) chunks, each full but
/// the last, and no more than the native executors' chunks.
#[cfg(feature = "tiforth")]
fn assert_filled(at: &str, route: &Tasked, native: &Tasked) {
    let rows: usize = route.chunks.iter().sum();
    let (route, native) = (&route.chunks, &native.chunks);
    assert_eq!(
        route.len(),
        rows.div_ceil(TASKED_MAX_CHUNK),
        "{at}: {route:?} native {native:?}"
    );
    assert!(
        route
            .iter()
            .rev()
            .skip(1)
            .all(|&rows| rows == TASKED_MAX_CHUNK),
        "{at}: {route:?}"
    );
    assert!(
        route.len() <= native.len(),
        "{at}: {route:?} native {native:?}"
    );
    println!("chunks {at}: route {route:?} native {native:?}");
}

#[cfg(feature = "tiforth")]
fn tasked_fixture(id: &str) -> (Fixture, tempfile::TempDir) {
    use tidb_spill_storage::{SpillEncryptionMethod, SpillStorage, SpillStorageSpec};
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new();
    fixture.session.set_spill_storage(std::sync::Arc::new(
        SpillStorage::open(SpillStorageSpec {
            path: dir.path().into(),
            quota_bytes: -1,
            encryption: SpillEncryptionMethod::Plaintext,
        })
        .unwrap(),
    ));
    // 24000 rows over 6000 keys, each key with four values, two distinct.
    let mut setup = vec![json!(
        "CREATE TABLE t (k BIGINT NOT NULL, v BIGINT NOT NULL)"
    )];
    for part in 0..24 {
        let rows =
            (part * 1000..(part + 1) * 1000).map(|i| format!("({},{})", (i * 7919) % 6000, i % 2));
        setup.push(json!(format!(
            "INSERT INTO t VALUES {}",
            rows.collect::<Vec<_>>().join(",")
        )));
    }
    fixture.setup(&json!({"id": id, "setup": setup}));
    (fixture, dir)
}

#[cfg(feature = "tiforth")]
const TASKED_COUNT: &str = "SELECT /*+ HASH_AGG() */ k AS k, COUNT(*) AS n FROM t GROUP BY k";
#[cfg(feature = "tiforth")]
const TASKED_DISTINCT: &str =
    "SELECT /*+ HASH_AGG() */ k AS k, COUNT(DISTINCT v) AS n FROM t GROUP BY k";

/// #refine:#49 B2 PR4: the COUNT/HashAgg route at the native HashAgg's
/// partial workers, resident and with the native parallel spill
/// (`spilling`), returns the native rows. Run with
/// `TIDB_TIFORTH_ENABLED=on`, one test thread.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the COUNT route switch set"]
fn count_route_at_native_partial_workers() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let (fixture, dir) = tasked_fixture("count_tasks/route");
    let normal = 1 << 30;
    let native = tasked(
        &fixture,
        TASKED_COUNT,
        (4, 3),
        normal,
        OomAction::Cancel,
        true,
    );
    assert!(
        native.error.is_none() && native.rows.len() == 6000,
        "{:?}",
        native.message
    );
    assert!(!native.opened_count());

    // Resident: no spill action fires below the soft limit.
    let resident = tasked(
        &fixture,
        TASKED_COUNT,
        (4, 3),
        normal,
        OomAction::Cancel,
        false,
    );
    assert!(resident.error.is_none(), "{:?}", resident.message);
    assert!(resident.opened_count(), "{:#?}", resident.events);
    assert!(
        resident.opened("TiForth BP aggregate="),
        "{:#?}",
        resident.events
    );
    assert_eq!(
        resident.field("TiForth BP aggregate=", "tasks"),
        Some(4),
        "{:#?}",
        resident.events
    );
    assert_eq!(resident.rows, native.rows);
    let spill_line = "TiForth BP native spill aggregate=";
    assert!(
        resident
            .event(spill_line)
            .unwrap()
            .contains(" kind=spilling "),
        "{:#?}",
        resident.events
    );
    assert_eq!(resident.field(spill_line, "writes"), Some(0));
    assert_filled("resident at (4, 3)", &resident, &native);

    // `spilling` at four tasks: the native flag action fires at the soft
    // limit, and every task writes its state.
    let quota = resident.peak * 3 / 5;
    let spilled = tasked(
        &fixture,
        TASKED_COUNT,
        (4, 3),
        quota,
        OomAction::Cancel,
        false,
    );
    assert!(
        spilled.error.is_none(),
        "quota {quota} of peak {}: {:?}",
        resident.peak,
        spilled.message
    );
    assert!(spilled.opened_count(), "{:#?}", spilled.events);
    assert!(
        spilled
            .event(spill_line)
            .unwrap()
            .contains(" kind=spilling "),
        "{:#?}",
        spilled.events
    );
    assert!(
        spilled.field(spill_line, "requests").unwrap() > 0,
        "{:#?}",
        spilled.events
    );
    assert!(
        spilled.field(spill_line, "writes").unwrap() > 0,
        "{:#?}",
        spilled.events
    );
    assert_eq!(spilled.field(spill_line, "live"), Some(0));
    assert_eq!(spilled.rows, native.rows);
    assert_filled("spilling at (4, 3)", &spilled, &native);

    // At partial concurrency 1 and final 3 native runs its parallel
    // path: `spilling` at one task, not `serial_spill`.
    let one = tasked(
        &fixture,
        TASKED_COUNT,
        (1, 3),
        normal,
        OomAction::Cancel,
        false,
    );
    assert!(one.error.is_none(), "{:?}", one.message);
    let quota = one.peak * 3 / 5;
    let one = tasked(
        &fixture,
        TASKED_COUNT,
        (1, 3),
        quota,
        OomAction::Cancel,
        false,
    );
    assert!(one.error.is_none(), "{:?}", one.message);
    assert!(one.opened_count(), "{:#?}", one.events);
    assert!(
        !one.opened("TiForth BP aggregate=")
            || one.field("TiForth BP aggregate=", "tasks").is_none()
    );
    assert!(
        one.event(spill_line).unwrap().contains(" kind=spilling "),
        "{:#?}",
        one.events
    );
    assert!(
        one.field(spill_line, "writes").unwrap() > 0,
        "{:#?}",
        one.events
    );
    assert_eq!(one.rows, native.rows);
    let native_one = tasked(
        &fixture,
        TASKED_COUNT,
        (1, 3),
        normal,
        OomAction::Cancel,
        true,
    );
    assert_filled("spilling at (1, 3)", &one, &native_one);

    // The serial position keeps `serial_spill`, which fills the demand.
    let serial = tasked(
        &fixture,
        TASKED_COUNT,
        (1, 1),
        normal,
        OomAction::Cancel,
        false,
    );
    assert!(serial.error.is_none(), "{:?}", serial.message);
    let quota = serial.peak * 3 / 5;
    let serial = tasked(
        &fixture,
        TASKED_COUNT,
        (1, 1),
        quota,
        OomAction::Cancel,
        false,
    );
    assert!(serial.error.is_none(), "{:?}", serial.message);
    assert!(
        serial.event(spill_line).unwrap().contains(" kind=serial "),
        "{:#?}",
        serial.events
    );
    assert!(
        serial.field(spill_line, "writes").unwrap() > 0,
        "{:#?}",
        serial.events
    );
    assert_eq!(serial.rows, native.rows);
    let native_serial = tasked(
        &fixture,
        TASKED_COUNT,
        (1, 1),
        normal,
        OomAction::Cancel,
        true,
    );
    assert_filled("serial_spill at (1, 1)", &serial, &native_serial);

    // Temporary storage off: no spill action, at P tasks and at one.
    for workers in [(4, 3), (1, 1)] {
        let native = tasked_spill(
            &fixture,
            TASKED_COUNT,
            workers,
            normal,
            OomAction::Cancel,
            true,
            false,
        );
        let route = tasked_spill(
            &fixture,
            TASKED_COUNT,
            workers,
            normal,
            OomAction::Cancel,
            false,
            false,
        );
        assert!(route.error.is_none(), "{:?}", route.message);
        assert!(route.opened_count(), "{:#?}", route.events);
        assert!(route.event(spill_line).is_none(), "{:#?}", route.events);
        assert_eq!(route.rows, native.rows);
        assert_filled(&format!("no spill at {workers:?}"), &route, &native);
    }
    drop(fixture);
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}

/// #refine:#49 B2 PR4: native parallel DISTINCT registers no spill action,
/// so the route takes it under temporary storage too and runs resident at
/// the partial workers: over the quota CANCEL fails with 8175 as natively,
/// and LOG runs on to the native rows. Run with
/// `TIDB_TIFORTH_ENABLED=on`, one test thread.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the COUNT route switch set"]
fn count_route_parallel_distinct_over_quota() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let (fixture, _dir) = tasked_fixture("count_tasks/distinct");
    let normal = 1 << 30;
    let native = tasked(
        &fixture,
        TASKED_DISTINCT,
        (4, 3),
        normal,
        OomAction::Cancel,
        true,
    );
    assert!(
        native.error.is_none() && native.rows.len() == 6000,
        "{:?}",
        native.message
    );
    let resident = tasked(
        &fixture,
        TASKED_DISTINCT,
        (4, 3),
        normal,
        OomAction::Cancel,
        false,
    );
    assert!(resident.error.is_none(), "{:?}", resident.message);
    assert!(
        resident.opened("TiForth experimental SQL HashAgg opened"),
        "{:#?}",
        resident.events
    );
    assert_eq!(
        resident.field("TiForth BP aggregate=", "tasks"),
        Some(4),
        "{:#?}",
        resident.events
    );
    assert!(
        resident.event("TiForth BP native spill").is_none(),
        "{:#?}",
        resident.events
    );
    assert_eq!(resident.rows, native.rows);
    assert_filled("DISTINCT at (4, 3)", &resident, &native);

    let quota = resident.peak.min(native.peak) / 4;
    let cancelled = tasked(
        &fixture,
        TASKED_DISTINCT,
        (4, 3),
        quota,
        OomAction::Cancel,
        false,
    );
    assert!(
        cancelled.opened("TiForth experimental SQL HashAgg opened"),
        "{:#?}",
        cancelled.events
    );
    assert_eq!(cancelled.error, Some(8175), "quota {quota}");
    let native_cancelled = tasked(
        &fixture,
        TASKED_DISTINCT,
        (4, 3),
        quota,
        OomAction::Cancel,
        true,
    );
    assert_eq!(
        native_cancelled.error,
        Some(8175),
        "native at quota {quota}"
    );

    let logged = tasked(
        &fixture,
        TASKED_DISTINCT,
        (4, 3),
        quota,
        OomAction::Log,
        false,
    );
    assert!(logged.error.is_none(), "{:?}", logged.message);
    assert!(
        logged.opened("TiForth experimental SQL HashAgg opened"),
        "{:#?}",
        logged.events
    );
    assert!(
        logged.peak > quota,
        "LOG ran over the quota: {} of {quota}",
        logged.peak
    );
    assert_eq!(logged.rows, native.rows);
    assert_filled("DISTINCT LOG at (4, 3)", &logged, &native);
}
