//! RUv2 accounting at native and TiForth Selection/Projection handoffs.
use super::{collect_query, Fixture, EVENTS};
use serde_json::{json, Value};
use std::{env, fs, sync::Arc};
use tidb_driver_error::DriverError;
use tidb_execdetails::ruv2_metrics::{format_ruv_2_metrics, RUV2Metrics};

#[cfg(feature = "tiforth")]
use {
    super::site_key,
    tiforth_functions::scalar::{BOOLEAN_VALIDITY_SITE, BOOLEAN_VALUES_SITE},
    tiforth_memory::SiteId,
    tiforth_operator::selection::{GATHER_VALUES_SITE, SURVIVOR_INDICES_SITE},
};

const NORMAL_QUOTA: i64 = 1 << 30;
#[cfg(feature = "tiforth")]
const SOURCE_VALUES: [u16; 2] = site_key(SiteId::host(0x4904));
#[cfg(feature = "tiforth")]
const SOURCE_VALIDITY: [u16; 2] = site_key(SiteId::host(0x4905));
#[cfg(feature = "tiforth")]
const PROJECTION_INPUT: [u16; 2] = site_key(SiteId::host(0x4910));
#[cfg(feature = "tiforth")]
const PROJECTION_OUTPUT: [u16; 2] = site_key(SiteId::host(0x4911));
#[cfg(feature = "tiforth")]
const BOOLEAN_VALUES: [u16; 2] = site_key(BOOLEAN_VALUES_SITE);
#[cfg(feature = "tiforth")]
const BOOLEAN_VALIDITY: [u16; 2] = site_key(BOOLEAN_VALIDITY_SITE);
#[cfg(feature = "tiforth")]
const GATHER_VALUES: [u16; 2] = site_key(GATHER_VALUES_SITE);
#[cfg(feature = "tiforth")]
const SURVIVOR_INDICES: [u16; 2] = site_key(SURVIVOR_INDICES_SITE);

struct Attempt {
    quota: i64,
    error: Option<Value>,
    rows: Vec<Value>,
    chunks: Vec<usize>,
    events: Vec<String>,
    refusal: Option<([u16; 2], i64)>,
    ru: Value,
}

// Read the same statement-local RUv2 detail emitted by the native slow log.
pub(super) fn executor_units(metrics: &RUV2Metrics, level: &str) -> Value {
    let detail = format_ruv_2_metrics(Some(metrics), Default::default(), 0.0, 0.0);
    let mut ru = json!({});
    if let Some((_, labels)) = detail.split_once(&format!("executor_{level}:{{")) {
        let (labels, _) = labels.split_once('}').expect("RU label map terminator");
        for entry in labels.split(',') {
            let (label, value) = entry.split_once(':').expect("RU counter label");
            ru[label] = json!(value.parse::<i64>().expect("RU counter value"));
        }
    }
    ru
}

impl Attempt {
    fn run(fixture: &Fixture, sql: &str, quota: i64) -> Self {
        Self::run_on(fixture, sql, quota, false)
    }

    /// As [`run`](Self::run); `native`: on the native executors.
    fn run_on(fixture: &Fixture, sql: &str, quota: i64, native: bool) -> Self {
        Self::measure(fixture, sql, quota, native, true)
    }

    // These grant and handoff probes measure pull execution. The host uses
    // pull for a prepared statement, including one with zero parameters.
    fn measure(fixture: &Fixture, sql: &str, quota: i64, native: bool, prepared: bool) -> Self {
        let _native = native.then(|| crate::driver::begin_native_fixture(&fixture.session));
        let metrics = Arc::new(RUV2Metrics::new());
        let ctx = fixture
            .ctx(&json!({"quota":quota, "prepared":prepared, "blacklist":["lt","gt"]}))
            .with_ruv2_metrics(Some(metrics.clone()));
        assert_eq!(ctx.statement_memory().quota(), quota);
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
        let error = outcome.err().map(|err| {
            let e = err.to_mysql_error();
            json!({"code":e.code, "message":e.message, "sqlstate":std::str::from_utf8(&e.state).unwrap()})
        });
        #[cfg(feature = "tiforth")]
        let refusal = tidb_tiforth_statement::host_parity_take_refusal(&ctx.statement_memory())
            .map(|(site, bytes)| (site_key(site), bytes));
        #[cfg(not(feature = "tiforth"))]
        let refusal = None;
        let ru = executor_units(&metrics, "l2");
        ctx.statement_memory().finish_statement();
        Self {
            quota,
            error,
            rows,
            chunks,
            events,
            refusal,
            ru,
        }
    }

    fn count_event(&self, needle: &str) -> usize {
        self.events
            .iter()
            .filter(|event| event.contains(needle))
            .count()
    }

    fn assert_error(&self, expected: Option<u64>) {
        assert_eq!(
            self.error.as_ref().and_then(|e| e["code"].as_u64()),
            expected,
            "quota {}: {:?} {:?}",
            self.quota,
            self.error,
            self.events
        );
    }

    fn report(&self) -> Value {
        json!({"quota":self.quota,"error":self.error,"rows":self.rows,"chunks":self.chunks,
               "ru":self.ru,"events":self.events,"refused_site":self.refusal.map(|v| v.0),
               "bytes":self.refusal.map(|v| v.1)})
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Earlier,
    Source,
    FirstSelection,
    AfterFirstSelection,
    SelectionAfterReject,
    GatherAfterReject,
    BeforeProjection,
    Projection,
    AfterPrefix,
}

impl Stage {
    fn case(self) -> (&'static str, Value) {
        match self {
            Self::Source => ("source_adapter", json!({"TableReaderExecutor":32})),
            Self::FirstSelection => ("failed_selection", json!({"TableReaderExecutor":32})),
            Self::SelectionAfterReject => (
                "failed_selection_after_reject",
                json!({"TableReaderExecutor":64}),
            ),
            Self::Projection => (
                "failed_projection",
                json!({"TableReaderExecutor":64,"SelectionExec":96}),
            ),
            Self::AfterPrefix => (
                "failed_after_prefix",
                json!({"TableReaderExecutor":64,"SelectionExec":128,"ProjectionExec":1152}),
            ),
            Self::Earlier
            | Self::AfterFirstSelection
            | Self::GatherAfterReject
            | Self::BeforeProjection => unreachable!(),
        }
    }
}

fn refused_stage(probe: &Attempt, condition: &str, after_prefix: bool) -> Stage {
    let selection: Vec<_> = probe
        .events
        .iter()
        .filter_map(|event| {
            event
                .split_once("pipe=selection input_rows=32 result=")
                .map(|(_, result)| result)
        })
        .collect();
    let Some((site, bytes)) = probe.refusal else {
        // A host-side quota failure can come after a successful shared handoff.
        // Use that progress to guide the search without accepting an untagged denial.
        return match selection.len() {
            0 => Stage::Earlier,
            1 => Stage::AfterFirstSelection,
            _ => Stage::BeforeProjection,
        };
    };
    #[cfg(not(feature = "tiforth"))]
    {
        let _ = (site, bytes, condition, after_prefix);
        unreachable!("a native-only build has no TiForth allocation refusals")
    }
    #[cfg(feature = "tiforth")]
    {
        assert!(bytes > 0);
        assert_eq!(probe.count_event("FilterProjection opened "), 1);
        let even = "PIPE_EVEN output_rows=32";
        let rejected = "PIPE_SINK_NEEDS_MORE output_rows=0";
        let projection = matches!(
            site,
            BOOLEAN_VALUES | BOOLEAN_VALIDITY | PROJECTION_INPUT | PROJECTION_OUTPUT
        );
        if after_prefix {
            // The full first chunk primes the next input. Selection parks
            // that page and hands it to Projection on re-entry with None.
            let reached = projection
                && selection == [even, "BLOCKED output_rows=0"]
                && probe.count_event("pipe=selection input_rows=0 result=PIPE_EVEN output_rows=32")
                    == 1
                && probe
                    .count_event("pipe=projection input_rows=32 result=PIPE_EVEN output_rows=32")
                    == 1
                && probe.count_event(" page=1 rows=32 reads=2 input_eof=false") == 1;
            return if reached {
                Stage::AfterPrefix
            } else {
                Stage::Earlier
            };
        }
        assert_eq!(probe.count_event("pipe=projection"), 0);
        let emitted = if condition == "v < w" {
            // nullable_64 has eleven isolated matches followed by a rejected row.
            "SOURCE_PIPE_HAS_MORE output_rows=11"
        } else {
            even
        };
        match (site, selection.as_slice()) {
            (SOURCE_VALUES | SOURCE_VALIDITY, []) => Stage::Source,
            (BOOLEAN_VALUES, []) => Stage::FirstSelection,
            (BOOLEAN_VALIDITY, [first]) if *first == rejected => Stage::SelectionAfterReject,
            (GATHER_VALUES, [first]) if condition == "v < w" && *first == rejected => {
                Stage::GatherAfterReject
            }
            (_, [first, next]) if projection && *first == rejected && *next == emitted => {
                Stage::Projection
            }
            _ => panic!("unclassified denial at {site:?}: {:?}", probe.events),
        }
    }
}

fn check_denials(
    fixture: &Fixture,
    table: &str,
    condition: &str,
    operands: (&str, &str),
    reference_id: &str,
    targets: &[Stage],
    cases: &mut Value,
    search: &mut Value,
) -> Vec<&'static str> {
    let (left, right) = operands;
    let terms: Vec<_> = (0..32)
        .map(|i| {
            let (a, b) = if i % 2 == 0 {
                (right, left)
            } else {
                (left, right)
            };
            format!("{a} < {b} AS c{i}")
        })
        .collect();
    let sql = format!("SELECT {} FROM {table} WHERE {condition}", terms.join(", "));
    let control = Attempt::run(fixture, &sql, NORMAL_QUOTA);
    control.assert_error(None);
    assert!(control.refusal.is_none());
    assert_eq!(control.count_event("FilterProjection opened "), 1);
    let go = super::bounded::go_case(reference_id);
    assert_eq!(sql, go["sql"].as_str().unwrap());
    assert_eq!(&control.rows, go["rows"].as_array().unwrap());
    let expected_count = go["rows"].as_array().unwrap().len();
    assert_eq!(
        control.ru,
        json!({"TableReaderExecutor":64,"SelectionExec":64+expected_count,
                                 "ProjectionExec":expected_count*(4+32)})
    );
    // Search every target, then judge: a target without a window does not
    // hide the others' results.
    let mut missing = vec![];
    for &target in targets {
        let (name, expected_ru) = target.case();
        let after_prefix = target == Stage::AfterPrefix;
        // Search native statement quotas separately for each handoff. The
        // allocation class and absolute boundary can differ between hosts.
        let (mut low, mut high) = (1, NORMAL_QUOTA);
        let found = loop {
            if low > high {
                break None;
            }
            let quota = low + (high - low) / 2;
            let probe = Attempt::run(fixture, &sql, quota);
            if probe.error.is_none() {
                assert_eq!(probe.rows, control.rows, "{name} successful SQL rows");
                high = quota - 1;
                continue;
            }
            probe.assert_error(Some(8175));
            assert!(probe.rows.len() <= if after_prefix { 32 } else { 0 });
            assert_eq!(probe.rows, control.rows[..probe.rows.len()]);
            match refused_stage(&probe, condition, after_prefix).cmp(&target) {
                std::cmp::Ordering::Less => low = quota + 1,
                std::cmp::Ordering::Greater => high = quota - 1,
                std::cmp::Ordering::Equal => break Some(probe),
            }
        };
        let Some(probe) = found else {
            // No quota reaches it: `high` is the highest quota refused
            // before it, `low` the lowest one past it.
            let at = |quota: i64| {
                let route = Attempt::run(fixture, &sql, quota);
                let stage = route
                    .error
                    .is_some()
                    .then(|| format!("{:?}", refused_stage(&route, condition, after_prefix)));
                let native = Attempt::run_on(fixture, &sql, quota, true);
                json!({"quota":quota, "route":{"stage":stage, "error":route.error.as_ref().map(|e| e["code"].clone()),
                       "rows":route.rows.len(), "ru":route.ru, "refused_site":route.refusal.map(|v| v.0),
                       "bytes":route.refusal.map(|v| v.1)},
                       "native":{"error":native.error.as_ref().map(|e| e["code"].clone()), "rows":native.rows.len(), "ru":native.ru}})
            };
            search[name] = json!({"window":null, "before":at(high), "past":at(low)});
            missing.push(name);
            continue;
        };
        assert_eq!(probe.ru, expected_ru, "{name} at quota {}", probe.quota);
        if after_prefix {
            assert_eq!(probe.chunks, [32]);
            assert_eq!(probe.rows, control.rows[..32]);
        }
        // Native at the same statement quota, for the comparison.
        let native = Attempt::run_on(fixture, &sql, probe.quota, true);
        search[name] = json!({"window":probe.quota, "route":{"error":8175, "rows":probe.rows.len(), "ru":probe.ru,
                              "refused_site":probe.refusal.map(|v| v.0), "bytes":probe.refusal.map(|v| v.1)},
                              "native":{"error":native.error.as_ref().map(|e| e["code"].clone()),
                                        "rows":native.rows.len(), "ru":native.ru}});
        cases[name] = probe.report();
    }
    missing
}

/// The source adapter and predicate evaluation have no quota window on this
/// host (#refine:#49 B2 PR4, rulings c1a10256 item 2 and 2ad4f413): at T=1
/// the Projection route charges at Open what the native ProjectionExec's
/// serial path charges there (its child chunk, `projection.rs` `open`;
/// `NativeCharge::Serial`), and the source adapter's and the Selection's
/// predicate grants fit under that charge. Gathering disjoint matches can
/// exceed the reservation. Check this separately against the quota sweep.
/// With `after_reject`, the Selection rejects its
/// first chunk and grows a validity buffer (0x4202) in the next; otherwise
/// it grows its first chunk's values (0x4201). A quota below the route's
/// Open charge fails the statement at Open with 8175 and no row, as the
/// native serial path's. In this harness's config the native
/// ProjectionExec has one worker and takes its parallel path instead (Open
/// charges nothing, the first Next one input and one output chunk); the
/// route keeps the serial path at one task (ruling 17e75ac7 item 2). Both
/// native arms are recorded. (The grants' own refusals, under a lowered
/// floor: `tiforth_sql_push_tests` `the_source_adapter_refuses_a_grant_above_a_lowered_floor`,
/// `the_selection_refuses_its_first_chunk_above_a_lowered_floor` and
/// `the_selection_refuses_a_chunk_after_a_reject_above_a_lowered_floor`.)
#[cfg(feature = "tiforth")]
fn open_pre_charge(fixture: &Fixture, sql: &str, after_reject: bool, sweep: &Value) -> Value {
    let serial = open_charges(fixture, sql, NORMAL_QUOTA, Arm::NativeSerial);
    let native = open_charges(fixture, sql, NORMAL_QUOTA, Arm::Native);
    let route = open_charges(fixture, sql, NORMAL_QUOTA, Arm::Route);
    for arm in [&serial, &native, &route] {
        assert!(
            arm["open_error"].is_null()
                && arm["next_error"].is_null()
                && arm["rows"].as_u64() > Some(0),
            "{arm}"
        );
    }
    // The native serial path's ProjectionExec tracker: its Open charge.
    let pre_charge = serial["projection"].as_array().unwrap();
    assert_eq!(pre_charge.len(), 1, "{serial}");
    let pre_charge = pre_charge[0].as_i64().unwrap();
    assert!(
        pre_charge > 0,
        "the native serial path charged nothing at Open: {serial}"
    );
    // The route's trackers under the Projection's plan id: its charge (the
    // floor) and the fused Selection's native chunk. The statement holds at
    // Open what the native serial path holds.
    assert!(
        route["projection"]
            .as_array()
            .unwrap()
            .contains(&json!(pre_charge)),
        "{serial} {route}"
    );
    assert_eq!(
        route["statement"], serial["statement"],
        "Open charges: {serial} {route}"
    );
    // The native parallel path of one worker: nothing at Open.
    assert_eq!(native["projection"], json!([0]), "{native}");
    let adapter: Vec<_> = route["grants"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|grant| [json!(SOURCE_VALUES), json!(SOURCE_VALIDITY)].contains(&grant[0]))
        .collect();
    assert!(!adapter.is_empty(), "no source adapter grant: {route}");
    assert!(
        adapter.iter().all(|grant| grant[2] == 0),
        "a source adapter grant charged: {route}"
    );
    let adapter_bytes: i64 = adapter.iter().map(|grant| grant[1].as_i64().unwrap()).sum();
    // The Selection's pipes up to the Projection's first: the grants
    // recorded before the end of each (`stages`).
    let grants = route["grants"].as_array().unwrap();
    let selection: Vec<(usize, &str)> = route["stages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|stage| {
            (
                stage[0].as_u64().unwrap() as usize,
                stage[1].as_str().unwrap(),
            )
        })
        .take_while(|(_, stage)| !stage.starts_with("pipe=projection "))
        .filter_map(|(grants, stage)| Some((grants, stage.strip_prefix("pipe=selection ")?)))
        .collect();
    let rejected = "input_rows=32 result=PIPE_SINK_NEEDS_MORE output_rows=0";
    assert!(
        selection.len() >= 2 && selection[0].1 == rejected,
        "{route}"
    );
    let (first, last) = (selection[0].0, selection[selection.len() - 1].0);
    // Before the Projection, separate the predicate from any gather.
    // This four-BIGINT fixture keeps all rows or eleven isolated rows.
    let (inside, gather) = grants[..last].split_at(
        grants[..last]
            .iter()
            .position(|g| g[0] == json!(SURVIVOR_INDICES))
            .unwrap_or(last),
    );
    let selection_sites = [json!(BOOLEAN_VALUES), json!(BOOLEAN_VALIDITY)];
    let source_sites = [json!(SOURCE_VALUES), json!(SOURCE_VALIDITY)];
    assert!(
        inside
            .iter()
            .all(|grant| selection_sites.contains(&grant[0]) || source_sites.contains(&grant[0])),
        "{route}",
    );
    assert!(
        inside.iter().all(|grant| grant[2] == 0),
        "a grant under the Open charge charged: {route}"
    );
    let selected: Vec<_> = inside
        .iter()
        .filter(|grant| selection_sites.contains(&grant[0]))
        .collect();
    let selection_bytes: i64 = selected
        .iter()
        .map(|grant| grant[1].as_i64().unwrap())
        .sum();
    // The grant of the handoff no quota reaches: the first chunk's values,
    // or the validity buffer of a chunk after the reject.
    let (site, at) = if after_reject {
        (BOOLEAN_VALIDITY, &inside[first..])
    } else {
        (BOOLEAN_VALUES, &inside[..first])
    };
    assert!(
        at.iter().any(|grant| grant[0] == json!(site)),
        "no {site:?} grant: {route}"
    );
    // Below the route's Open charge: the statement fails at Open, as the
    // native serial path's; the native one-worker path, recorded.
    let quota = route["statement"].as_i64().unwrap() - 1;
    let below = open_charges(fixture, sql, quota, Arm::Route);
    let serial_below = open_charges(fixture, sql, quota, Arm::NativeSerial);
    let native_below = open_charges(fixture, sql, quota, Arm::Native);
    // Stopped by the Open charge: the error at Open or, as an Open
    // consumes without checking, at the first Next before any read.
    for arm in [&below, &serial_below] {
        let at_open = arm["open_error"] == 8175
            || (arm["stopped_at_open"] == true
                && arm["next_error"] == 8175
                && arm["grants"] == json!([]));
        assert!(at_open, "quota {quota}: not stopped at Open: {arm}");
        assert_eq!(arm["rows"], 0, "quota {quota}: {arm}");
        assert_eq!(arm["after_close"], 0, "quota {quota}: {arm}");
    }
    assert_eq!(
        (&below["open_error"], &below["next_error"]),
        (&serial_below["open_error"], &serial_below["next_error"])
    );
    println!("open pre-charge {pre_charge} (native serial path); route Open statement {}, native one-worker Open \
              statement {} and after its first Next {} (ProjectionExec {}); source adapter grants {} of {adapter_bytes} B and Selection \
              grants {} of {selection_bytes} B charged 0; quota {quota}: route and native serial fail at Open; native \
              one worker: open {} next {} rows {}",
        route["statement"], native["statement"], native["after_next"]["statement"], native["projection_after_next"],
        adapter.len(), selected.len(),
        native_below["open_error"], native_below["next_error"], native_below["rows"]);
    let mut report = json!({"pre_charge":pre_charge, "adapter_grants":adapter.len(), "adapter_bytes":adapter_bytes,
                            "selection_grants":selected.len(), "selection_bytes":selection_bytes, "after_reject":after_reject,
                            "native_serial":serial, "native":native, "route":route,
                            "below":{"quota":quota, "route":below, "native_serial":serial_below, "native":native_below}});
    if after_reject {
        assert_eq!(
            selection[1].1,
            "input_rows=32 result=SOURCE_PIPE_HAS_MORE output_rows=11"
        );
        assert_eq!(gather.len(), 5, "{route}");
        assert_eq!(gather[0][0], json!(SURVIVOR_INDICES));
        assert!(
            gather[1..].iter().all(|g| g[0] == json!(GATHER_VALUES)),
            "{route}"
        );
        // The rejected page is gone. The second input and predicate are
        // still live while the index and four consecutive columns grow.
        let mut live: i64 = inside[first..].iter().map(|g| g[1].as_i64().unwrap()).sum();
        let mut charged = 0;
        for grant in gather {
            let bytes = grant[1].as_i64().unwrap();
            assert!(bytes > 0);
            let delta = pre_charge.max(live + bytes) - pre_charge.max(live);
            assert_eq!(grant[2], delta, "{route}");
            charged += delta;
            live += bytes;
        }
        assert!(charged > 0);
        report["gather_grants"] = json!(gather.len());
        report["gather_bytes"] = json!(gather.iter().map(|g| g[1].as_i64().unwrap()).sum::<i64>());
        report["gather_charged"] = json!(charged);
        let denied = sweep
            .as_array()
            .unwrap()
            .iter()
            .find(|step| step["outcome"]["route"]["site"] == json!(GATHER_VALUES))
            .expect("a quota that refuses the gather");
        let attempt = &denied["outcome"]["route"];
        assert_eq!(attempt["ru"], json!({"TableReaderExecutor":64}));
        assert_eq!(attempt["error"], 8175);
        assert_eq!(attempt["rows"], 0);
        let refused = open_charges(fixture, sql, denied["from"].as_i64().unwrap(), Arm::Route);
        assert!(refused["open_error"].is_null());
        assert_eq!(refused["refusal"], json!([GATHER_VALUES, attempt["bytes"]]));
        let granted = refused["grants"].as_array().unwrap();
        assert!((inside.len() + 1..last).contains(&granted.len()));
        assert_eq!(granted, &grants[..granted.len()]);
        assert_eq!(refused["next_error"], 8175);
        assert_eq!(refused["rows"], 0);
        assert_eq!(refused["stmt_after_close"], 0, "{refused}");
        assert_eq!(refused["session_after_finish"], 0, "{refused}");
        report["gather_refused"] = refused;
    } else {
        assert!(
            gather.is_empty(),
            "a contiguous run must stay a slice: {route}"
        );
    }
    report
}

#[cfg(feature = "tiforth")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Route,
    /// The native executors as this harness configures them.
    Native,
    /// The native executors with a serial ProjectionExec: chunks may grow
    /// past the table's estimated rows, so it gets no worker
    /// (`native_projection_workers`).
    NativeSerial,
}

/// Opens `sql` at `quota` (`native`: on the native executors) and runs its
/// first Next: the charges at Open (the statement's, and the trackers under
/// the Projection's plan id), the grants of the first Next, its rows, and
/// the statement after close.
#[cfg(feature = "tiforth")]
fn open_charges(fixture: &Fixture, sql: &str, quota: i64, arm: Arm) -> Value {
    let native = arm != Arm::Route;
    let _native = native.then(|| crate::driver::begin_native_fixture(&fixture.session));
    let mut spec = json!({"quota":quota, "prepared":true, "blacklist":["lt","gt"]});
    if arm == Arm::NativeSerial {
        spec["max_chunk_rows"] = json!(1 << 30);
    }
    let ctx = fixture.ctx(&spec);
    let memory = ctx.statement_memory();
    let code = |error: DriverError| error.to_mysql_error().code;
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("not a SELECT: {sql}")
    };
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let opened = crate::driver::open_query_meta_stmt_with_physical(
        &query,
        None,
        &fixture.catalog,
        "test",
        &ctx,
    );
    let projection_id = |events: &[String]| {
        events.iter().find_map(|event| {
            event
                .strip_prefix("plan ")?
                .strip_suffix(" Projection")?
                .parse::<i64>()
                .ok()
        })
    };
    let arm_name = match arm {
        Arm::Route => "route",
        Arm::Native => "native",
        Arm::NativeSerial => "native_serial",
    };
    let mut result =
        json!({"quota":quota, "arm":arm_name, "open_error":null, "next_error":null, "rows":0});
    match opened {
        Err(error) => result["open_error"] = json!(code(error)),
        Ok(mut rs) => {
            let events = EVENTS.with_borrow(|events| events.clone().unwrap());
            let id = projection_id(&events).expect("a Projection plan");
            let projection: Vec<i64> = memory
                .stmt_tracker()
                .get_children_for_test()
                .iter()
                .filter(|tracker| tracker.label() == id)
                .map(|tracker| tracker.bytes_consumed())
                .collect();
            result["projection"] = json!(projection);
            result["statement"] = json!(memory.bytes_consumed());
            // Whether the Open charge stopped the statement: an executor's
            // Open consumes without checking; its first Next reports it.
            result["stopped_at_open"] = json!(memory.check().is_err());
            tidb_tiforth_statement::host_parity_record_grants(&memory);
            super::mark_grants_of(&memory);
            let mut chunk = rs.new_chunk();
            let next = rs.next(&mut chunk);
            let marks = super::take_grant_marks();
            let grants: Vec<_> = tidb_tiforth_statement::host_parity_take_grants(&memory)
                .into_iter()
                .map(|(site, class, charged)| (site_key(site), class, charged))
                .collect();
            result["grants"] = json!(grants);
            // The stages' pipes, each with the grants recorded before its end.
            let stages: Vec<_> = marks
                .iter()
                .filter_map(|(grants, trace)| {
                    Some(json!([
                        grants,
                        format!("pipe={}", trace.split_once(" pipe=")?.1)
                    ]))
                })
                .collect();
            result["stages"] = json!(stages);
            let trackers: Vec<Value> = memory
                .stmt_tracker()
                .get_children_for_test()
                .iter()
                .map(|tracker| {
                    json!([
                        tracker.label(),
                        tracker.bytes_consumed(),
                        tracker.max_consumed()
                    ])
                })
                .collect();
            result["after_next"] =
                json!({"statement":memory.bytes_consumed(), "trackers":trackers});
            let projection: Vec<i64> = memory
                .stmt_tracker()
                .get_children_for_test()
                .iter()
                .filter(|tracker| tracker.label() == id)
                .map(|tracker| tracker.bytes_consumed())
                .collect();
            result["projection_after_next"] = json!(projection);
            result["rows"] = json!(chunk.num_rows());
            if let Err(error) = next {
                result["next_error"] = json!(code(error));
            }
            let _ = rs.finish();
        }
    }
    result["events"] = json!(EVENTS.with_borrow_mut(|events| events.take().unwrap()));
    result["refusal"] = json!(tidb_tiforth_statement::host_parity_take_refusal(&memory)
        .map(|(site, bytes)| (site_key(site), bytes)));
    result["stmt_after_close"] = json!(memory.stmt_tracker().bytes_consumed());
    memory.finish_statement();
    result["session_after_finish"] = json!(memory.session_tracker().bytes_consumed());
    result["after_close"] = json!(memory.bytes_consumed());
    result
}

fn insert(table: &str, rows: impl Iterator<Item = String>) -> String {
    format!(
        "INSERT INTO {table} VALUES {}",
        rows.collect::<Vec<_>>().join(",")
    )
}

/// The meter tables of [`selection_handoffs`]: `meter` (`meter/filter_64`)
/// and `meter_prefix` (`meter/prefix_64`).
#[cfg(feature = "tiforth")]
fn meter_fixture() -> Fixture {
    let mut fixture = Fixture::new();
    let columns = "(a BIGINT, b BIGINT, v BIGINT, w BIGINT)";
    let nullable_rows = (0..32).map(|i| {
        let v = if i % 3 == 1 { "NULL" } else { "6" };
        let w = if i % 3 == 2 { "NULL" } else { "7" };
        format!("(1,2,{v},{w})")
    });
    fixture.setup(
        &json!({"id":"meters","setup":[format!("CREATE TABLE meter {columns}"),
        insert("meter", (0..32).map(|_| "(1,1,7,7)".to_owned())), insert("meter", nullable_rows)]}),
    );
    let first = (0..32).map(|_| "(1,2,5,8)".to_owned());
    let second = (0..32).map(|i| {
        let v = if i % 3 == 0 { "NULL" } else { "5" };
        let w = if i % 3 == 1 { "NULL" } else { "8" };
        format!("(1,2,{v},{w})")
    });
    fixture.setup(
        &json!({"id":"meters/prefix","setup":[format!("CREATE TABLE meter_prefix {columns}"),
        insert("meter_prefix", first.chain(second))]}),
    );
    fixture
}

/// The single task's extra read at the end of a full child chunk stops
/// after the fused Selection (#17): the native SelectionExec reads its
/// child's next chunk and evaluates its filter there, and the ProjectionExec
/// above it evaluates those rows in its next Next. The written page is
/// released before that read. So `meter/prefix_64`'s first Next returns its
/// 32 rows with one Projection, and its second Next runs the second; every
/// quota the native default path completes, the route completes. A KILL
/// while the Selection holds the read's output ends the statement and
/// releases everything. Run with `TIDB_TIFORTH_ENABLED=on`.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the pull route switches set"]
fn fused_prime_stops_after_the_selection() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let fixture = meter_fixture();
    let prefix = super::bounded::go_case("meter/prefix_64")["sql"]
        .as_str()
        .unwrap()
        .to_owned();
    let filter = super::bounded::go_case("meter/filter_64")["sql"]
        .as_str()
        .unwrap()
        .to_owned();

    // The first Next: 32 rows, two reads (the second is the extra read),
    // and the Projection once; the second Next runs it again.
    let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "prepared":true, "blacklist":["lt","gt"]}));
    let memory = ctx.statement_memory();
    let tidb_ast::Stmt::Query(query) = ctx.parse(&prefix).unwrap() else {
        panic!("not a SELECT")
    };
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let mut rs = crate::driver::open_query_meta_stmt_with_physical(
        &query,
        None,
        &fixture.catalog,
        "test",
        &ctx,
    )
    .unwrap();
    let mut chunk = rs.new_chunk();
    let projections = |marks: &[(usize, String)]| {
        marks
            .iter()
            .filter(|(_, m)| m.contains(" pipe=projection "))
            .count()
    };
    macro_rules! next {
        () => {{
            tidb_tiforth_statement::host_parity_record_grants(&memory);
            super::mark_grants_of(&memory);
            rs.next(&mut chunk).unwrap();
            let _ = tidb_tiforth_statement::host_parity_take_grants(&memory);
            super::take_grant_marks()
        }};
    }
    let first = next!();
    assert_eq!(chunk.num_rows(), 32);
    assert_eq!(
        projections(&first),
        1,
        "the extra read ran the Projection: {first:?}"
    );
    let events = EVENTS.with_borrow(|events| events.clone().unwrap());
    assert!(
        events
            .iter()
            .any(|e| e.starts_with("TiForth SQL FilterProjection output ")
                && e.contains(" page=1 rows=32 reads=2 ")),
        "{events:#?}"
    );
    let second = next!();
    assert!(chunk.num_rows() > 0);
    assert!(
        projections(&second) >= 1,
        "the held page reached the Projection: {second:?}"
    );
    let _ = rs.finish();
    drop(rs);
    EVENTS.with_borrow_mut(|events| events.take());
    memory.finish_statement();
    assert_eq!(memory.bytes_consumed(), 0);

    // KILL while the Selection holds the extra read's output, then close.
    let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "prepared":true, "blacklist":["lt","gt"]}));
    let memory = ctx.statement_memory();
    let mut rs = crate::driver::open_query_meta_stmt_with_physical(
        &query,
        None,
        &fixture.catalog,
        "test",
        &ctx,
    )
    .unwrap();
    let mut chunk = rs.new_chunk();
    rs.next(&mut chunk).unwrap();
    assert_eq!(chunk.num_rows(), 32);
    memory
        .sql_killer()
        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
    assert_eq!(rs.next(&mut chunk).unwrap_err().to_mysql_error().code, 1317);
    let _ = rs.finish();
    drop(rs);
    memory.sql_killer().reset();
    memory.finish_statement();
    assert_eq!(
        memory.bytes_consumed(),
        0,
        "a KILL while parked left memory charged"
    );

    // Close while parked, without another Next.
    let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "prepared":true, "blacklist":["lt","gt"]}));
    let memory = ctx.statement_memory();
    let mut rs = crate::driver::open_query_meta_stmt_with_physical(
        &query,
        None,
        &fixture.catalog,
        "test",
        &ctx,
    )
    .unwrap();
    let mut chunk = rs.new_chunk();
    rs.next(&mut chunk).unwrap();
    let _ = rs.finish();
    drop(rs);
    memory.finish_statement();
    assert_eq!(
        memory.bytes_consumed(),
        0,
        "a close while parked left memory charged"
    );

    // Every quota from 4 KiB to 32 KiB in 32 B steps: the route completes
    // wherever the native default path does.
    let mut thresholds = json!({});
    for (name, sql) in [("meter/prefix_64", &prefix), ("meter/filter_64", &filter)] {
        let (mut route_first, mut native_first) = (None, None);
        let mut failed = vec![];
        for quota in (4096..=32768).step_by(32) {
            let route = Attempt::run(&fixture, sql, quota);
            let native = Attempt::run_on(&fixture, sql, quota, true);
            if route.error.is_none() {
                route_first.get_or_insert(quota);
            }
            if native.error.is_none() {
                native_first.get_or_insert(quota);
                if route.error.is_some() {
                    failed.push((quota, route.rows.len(), route.refusal));
                }
            }
        }
        thresholds[name] = json!({"route":route_first, "native":native_first});
        assert!(
            failed.is_empty(),
            "{name}: the route failed where native completed: {failed:?}"
        );
        assert!(route_first <= native_first, "{name}: {thresholds}");
    }
    println!("fused prime thresholds: {thresholds}");
}

#[test]
#[ignore = "run host-tests/tidb/run.sh to isolate executor route switches"]
fn selection_handoffs() {
    let mut fixture = Fixture::new();
    let columns = "(a BIGINT, b BIGINT, v BIGINT, w BIGINT)";
    fixture.setup(
        &json!({"id":"meters","setup":[format!("CREATE TABLE meter {columns}"),
        insert("meter", (0..32).map(|_| "(1,1,7,7)".to_owned()))]}),
    );

    let native = {
        // This control measures native overflow work. The normal enabled SQL
        // corpus independently observes any shared binding refusal.
        let _native = crate::driver::begin_native_fixture(&fixture.session);
        Attempt::run(
            &fixture,
            "SELECT v + 9223372036854775807 FROM meter WHERE a < v",
            NORMAL_QUOTA,
        )
    };
    let go = super::bounded::go_case("meter/native_overflow");
    native.assert_error(go["error"]["code"].as_u64());
    assert_eq!(&native.rows, go["rows"].as_array().unwrap());
    assert!(native.refusal.is_none());
    assert_eq!(native.count_event("TiForth experimental SQL "), 0);
    assert_eq!(
        native.ru,
        json!({"TableReaderExecutor":32,"SelectionExec":64})
    );

    let rejected = Attempt::run(
        &fixture,
        "SELECT v < w FROM meter WHERE a < b",
        NORMAL_QUOTA,
    );
    let go = super::bounded::go_case("meter/rejected_eof");
    rejected.assert_error(go["error"]["code"].as_u64());
    assert_eq!(&rejected.rows, go["rows"].as_array().unwrap());
    assert!(rejected.refusal.is_none());
    assert_eq!(
        rejected.ru,
        json!({"TableReaderExecutor":32,"SelectionExec":32})
    );
    let selected = cfg!(feature = "tiforth");
    assert_eq!(
        rejected.count_event("FilterProjection opened "),
        usize::from(selected)
    );
    assert_eq!(
        rejected.count_event("FilterProjection EOF "),
        usize::from(selected)
    );
    let ordinary = Attempt::measure(
        &fixture,
        "SELECT v < w FROM meter WHERE a < b",
        NORMAL_QUOTA,
        false,
        false,
    );
    assert_eq!(ordinary.rows, rejected.rows);
    assert_eq!(ordinary.error, rejected.error);
    assert_eq!(ordinary.ru, rejected.ru);
    assert_eq!(
        ordinary
            .events
            .iter()
            .filter(|event| { event.starts_with("open_plan ") && event.ends_with("::SqlPush") })
            .count(),
        usize::from(selected),
        "{:?}",
        ordinary.events,
    );
    let mut cases = json!({"native_overflow":native.report(),"rejected_eof":rejected.report()});
    let mut search = json!({});
    let mut missing = vec![];

    if selected {
        let nullable_rows = (0..32).map(|i| {
            let v = if i % 3 == 1 { "NULL" } else { "6" };
            let w = if i % 3 == 2 { "NULL" } else { "7" };
            format!("(1,2,{v},{w})")
        });
        fixture.setup(&json!({"id":"meters/denials","setup":[insert("meter", nullable_rows)]}));
        missing.extend(check_denials(
            &fixture,
            "meter",
            "a < b",
            ("v", "w"),
            "meter/filter_64",
            &[Stage::Source, Stage::FirstSelection, Stage::Projection],
            &mut cases,
            &mut search,
        ));
        missing.extend(check_denials(
            &fixture,
            "meter",
            "v < w",
            ("a", "b"),
            "meter/nullable_64",
            &[Stage::SelectionAfterReject],
            &mut cases,
            &mut search,
        ));

        let first = (0..32).map(|_| "(1,2,5,8)".to_owned());
        let second = (0..32).map(|i| {
            let v = if i % 3 == 0 { "NULL" } else { "5" };
            let w = if i % 3 == 1 { "NULL" } else { "8" };
            format!("(1,2,{v},{w})")
        });
        fixture.setup(
            &json!({"id":"meters/prefix","setup":[format!("CREATE TABLE meter_prefix {columns}"),
            insert("meter_prefix", first.chain(second))]}),
        );
        missing.extend(check_denials(
            &fixture,
            "meter_prefix",
            "a < b",
            ("v", "w"),
            "meter/prefix_64",
            &[Stage::AfterPrefix],
            &mut cases,
            &mut search,
        ));
        println!("quota search: {search}");
        // Route and native outcomes over the quotas around the handoffs,
        // as ranges of equal outcome: the record behind the windows.
        for (reference, condition, operands) in [
            ("meter/filter_64", "a < b", ("v", "w")),
            ("meter/nullable_64", "v < w", ("a", "b")),
        ] {
            let sql = super::bounded::go_case(reference)["sql"]
                .as_str()
                .unwrap()
                .to_owned();
            assert!(
                sql.ends_with(&format!("WHERE {condition}"))
                    && sql.contains(&format!("{} < {}", operands.0, operands.1))
            );
            search[format!("staircase {reference}")] = staircase(&fixture, &sql);
        }
        #[cfg(feature = "tiforth")]
        {
            // The handoffs without a quota window: the source adapter and
            // the Selection's first chunk (filter_64), and its chunk after a
            // reject (nullable_64).
            let mut pre_charge = json!({});
            for (reference, after_reject) in
                [("meter/filter_64", false), ("meter/nullable_64", true)]
            {
                let sql = super::bounded::go_case(reference)["sql"]
                    .as_str()
                    .unwrap()
                    .to_owned();
                let sweep = &search[format!("staircase {reference}")];
                pre_charge[reference] = open_pre_charge(&fixture, &sql, after_reject, sweep);
            }
            cases["open_pre_charge"] = pre_charge;
        }
    }
    let result = json!({"host":"rust-tidb", "harness":"tidb-executor::host_parity::meters::selection_handoffs",
                       "allocator":if selected { "jemalloc" } else { "platform" }, "cases":cases,
                       "quota_search":search});
    fs::write(
        env::var("TIFORTH_UNIT_METER_RESULT").unwrap(),
        serde_json::to_vec(&result).unwrap(),
    )
    .unwrap();
    if selected {
        // The source adapter and predicate grants fit under the Open
        // charge. Both Projection handoffs and the gather have a refusal
        // window. The gather uses the independent sweep in open_pre_charge.
        assert_eq!(
            missing,
            [
                "source_adapter",
                "failed_selection",
                "failed_selection_after_reject"
            ],
            "handoffs no quota reaches: {}",
            result["quota_search"]
        );
    }
}

/// Route and native outcomes of `sql` at quotas from 4096 to 13312 bytes in
/// steps of 32, as ranges of equal outcome (error, rows, RU units, refused
/// site and bytes).
fn staircase(fixture: &Fixture, sql: &str) -> Value {
    let outcome = |attempt: &Attempt| {
        json!({"error":attempt.error.as_ref().map(|e| e["code"].clone()), "rows":attempt.rows.len(), "ru":attempt.ru,
               "site":attempt.refusal.map(|v| v.0), "bytes":attempt.refusal.map(|v| v.1)})
    };
    let mut ranges: Vec<Value> = vec![];
    for quota in (4096..=13312).step_by(32) {
        let both = json!({"route":outcome(&Attempt::run(fixture, sql, quota)),
                          "native":outcome(&Attempt::run_on(fixture, sql, quota, true))});
        match ranges.last_mut() {
            Some(last) if last["outcome"] == both => last["to"] = json!(quota),
            _ => ranges.push(json!({"from":quota, "to":quota, "outcome":both})),
        }
    }
    json!(ranges)
}

/// The pull route's per-statement RUv2 detail and child reads are the same
/// whether its steps run on the waiting writer or off it. Run with
/// `TIDB_TIFORTH_ENABLED=on`; `TIFORTH_UNIT_PULL_UNITS` names a file
/// for the observations, to compare with another build.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the pull route switches set"]
fn pull_route_units() {
    let mut fixture = Fixture::new();
    // Whole child chunks of rejected rows, then sparse kept rows.
    let rows = (0..1000).map(|i| {
        let a = if (i / 32) % 2 == 0 { 0 } else { i % 7 };
        format!("({a},7,{i},{})", 3 * i)
    });
    fixture.setup(&json!({"id":"meters/pull","setup":[
        "CREATE TABLE pull (a BIGINT, b BIGINT, v BIGINT, w BIGINT)", insert("pull", rows)]}));
    // The executor units, and the child reads behind each output page, are
    // those of the catalog pull driver this route replaced (adapter fork
    // 32a8f51c). Pages are 32 rows: a Projection page reads one child chunk
    // and no more; a full Selection page primes one more read.
    let sparse_reads = json!({"Selection":[15, 29, 33]});
    let statements = [
        (
            "projection",
            "SELECT v + w, v FROM pull",
            json!({"ProjectionExec":4000,"TableReaderExecutor":1000}),
            json!({"Projection":(1..=32).collect::<Vec<_>>()}),
        ),
        // Every child chunk fills the parent: each Next primes one read. The
        // constant keeps the fragment on the pull route (`Binding::can_push`).
        (
            "selection_full",
            "SELECT v, w, 1 FROM pull WHERE a < b",
            json!({"ProjectionExec":7000,"SelectionExec":2000,"TableReaderExecutor":1000}),
            json!({"FilterProjection":(2..=33).collect::<Vec<_>>()}),
        ),
        // A Next reads several child chunks, some wholly rejected.
        (
            "selection_sparse",
            "SELECT v - w FROM pull WHERE a > 5",
            json!({"ProjectionExec":280,"SelectionExec":1070,"TableReaderExecutor":1000}),
            sparse_reads.clone(),
        ),
        (
            "selection_only",
            "SELECT * FROM pull WHERE a > 5",
            json!({"SelectionExec":1070,"TableReaderExecutor":1000}),
            sparse_reads,
        ),
    ];
    // The child reads at each output page, by route label.
    let page_reads = |events: &[String]| {
        let mut reads = json!({});
        for event in events {
            let Some((label, page)) = event
                .strip_prefix("TiForth SQL ")
                .and_then(|event| event.split_once(" output "))
            else {
                continue;
            };
            let count = page
                .split(' ')
                .find_map(|field| field.strip_prefix("reads="))
                .and_then(|count| count.parse::<u64>().ok())
                .expect("reads on an output line");
            match reads[label].as_array_mut() {
                Some(list) => list.push(json!(count)),
                None => reads[label] = json!([count]),
            }
        }
        reads
    };
    let mut cases = json!({});
    for (name, sql, units, reads) in statements {
        let mut sites = vec![];
        for off_writer in [false, true] {
            crate::driver::run_steps_off_writer(off_writer);
            let metrics = Arc::new(RUV2Metrics::new());
            let ctx = fixture
                .ctx(&json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"]}))
                .with_ruv2_metrics(Some(metrics.clone()));
            EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
            let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
            let outcome = collect_query(
                sql,
                &fixture,
                &ctx,
                false,
                &mut fields,
                &mut rows,
                &mut chunks,
            );
            let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
            crate::driver::run_steps_off_writer(false);
            ctx.statement_memory().finish_statement();
            assert!(outcome.is_ok(), "{name}: {:?}", outcome.err());
            assert!(
                events
                    .iter()
                    .any(|event| event.starts_with("TiForth experimental SQL ")),
                "{name} runs on the pull route: {events:?}"
            );
            let detail = format_ruv_2_metrics(Some(&metrics), Default::default(), 0.0, 0.0);
            sites.push(json!({"rows":rows, "chunks":chunks, "ru":detail,
                              "executor_l2":executor_units(&metrics, "l2"), "events":events}));
        }
        assert_eq!(
            sites[0], sites[1],
            "{name}: inline and off the writer differ"
        );
        assert_eq!(sites[0]["executor_l2"], units, "{name}");
        let events: Vec<String> = serde_json::from_value(sites[0]["events"].clone()).unwrap();
        assert_eq!(page_reads(&events), reads, "{name}");
        cases[name] = sites.swap_remove(0);
    }
    if let Ok(path) = env::var("TIFORTH_UNIT_PULL_UNITS") {
        fs::write(path, serde_json::to_vec_pretty(&cases).unwrap()).unwrap();
    }
}

#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the push route switch set"]
fn push_route_step_events() {
    let mut fixture = Fixture::new();
    let rows = (0..1000).map(|i| {
        let a = if (i / 32) % 2 == 0 { 0 } else { i % 7 };
        format!("({a},7,{i},{})", 3 * i)
    });
    fixture.setup(&json!({"id":"meters/push","setup":[
        "CREATE TABLE push (a BIGINT, b BIGINT, v BIGINT, w BIGINT)", insert("push", rows)]}));
    // The push driver ran its BP steps on host workers, so the events of its
    // operators (the Projection's live-object lines) were never recorded.
    // Steps the waiting writer runs inline must not record them either.
    for (name, sql) in [
        ("selection", "SELECT v, a < b FROM push WHERE a > 5"),
        ("limit", "SELECT v, a < b FROM push WHERE a > 5 LIMIT 10"),
    ] {
        let mut sites = vec![];
        for off_writer in [false, true] {
            crate::driver::run_steps_off_writer(off_writer);
            let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"]}));
            EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
            let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
            let outcome = collect_query(
                sql,
                &fixture,
                &ctx,
                false,
                &mut fields,
                &mut rows,
                &mut chunks,
            );
            let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
            crate::driver::run_steps_off_writer(false);
            ctx.statement_memory().finish_statement();
            assert!(outcome.is_ok(), "{name}: {:?}", outcome.err());
            assert!(
                events
                    .iter()
                    .any(|event| event.starts_with("open_plan ") && event.ends_with("::SqlPush")),
                "{name} runs on the push route: {events:?}"
            );
            assert!(
                !events
                    .iter()
                    .any(|event| event.starts_with("TiForth SQL Projection ")),
                "{name}: a step's event was recorded: {events:?}"
            );
            sites.push(json!({"rows":rows, "chunks":chunks, "events":events}));
        }
        assert_eq!(
            sites[0], sites[1],
            "{name}: inline and off the writer differ"
        );
    }
}

/// Runs each statement with its steps inline and off the writer, and returns
/// what both runs agree on: rows, chunks, the RUv2 detail and its executor
/// units. `route` is the `open_plan` suffix the statement must open. The
/// reads of a `read_ahead` statement vary by run: its sites agree on all
/// but its reader's units and the RUv2 detail, and its case lists each
/// site's reader units (`site_reads`) for the caller to bound.
#[cfg(feature = "tiforth")]
fn route_units(
    fixture: &Fixture,
    route: &str,
    statements: &[(&str, &str)],
    read_ahead: &[&str],
    spec: Value,
) -> Value {
    let mut cases = json!({});
    for (name, sql) in statements {
        let mut sites = vec![];
        for off_writer in [false, true] {
            crate::driver::run_steps_off_writer(off_writer);
            let metrics = Arc::new(RUV2Metrics::new());
            let mut ctx_spec = json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"]});
            ctx_spec
                .as_object_mut()
                .unwrap()
                .extend(spec.as_object().unwrap().clone());
            let ctx = fixture.ctx(&ctx_spec);
            // The hash join route takes one join worker,
            use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
            let mut env = ctx.optimizer_cost_env().clone();
            env.session.hash_join_concurrency = 1.0;
            // A window takes one worker: no Shuffle above the reader.
            env.session.shuffle_options.window_concurrency = 1;
            let ctx = ctx
                .with_optimizer_cost_env(env)
                .with_ruv2_metrics(Some(metrics.clone()));
            EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
            let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
            crate::driver::record_next_rows(true);
            let outcome = collect_query(
                sql,
                fixture,
                &ctx,
                false,
                &mut fields,
                &mut rows,
                &mut chunks,
            );
            let route_chunks = route_chunks(crate::driver::record_next_rows(false), route);
            let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
            crate::driver::run_steps_off_writer(false);
            ctx.statement_memory().finish_statement();
            assert!(outcome.is_ok(), "{name}: {:?}", outcome.err());
            assert!(
                events
                    .iter()
                    .any(|event| event.starts_with("open_plan ") && event.ends_with(route)),
                "{name} opens {route}: {events:?}"
            );
            let detail = format_ruv_2_metrics(Some(&metrics), Default::default(), 0.0, 0.0);
            sites.push(json!({"rows":rows, "chunks":chunks, "ru":detail,
                              "executor_l2":executor_units(&metrics, "l2"), "route_chunks":route_chunks}));
        }
        if read_ahead.contains(name) {
            let reads: Vec<Value> = sites
                .iter_mut()
                .map(|site| {
                    site.as_object_mut().unwrap().remove("ru");
                    site["executor_l2"]
                        .as_object_mut()
                        .unwrap()
                        .remove("TableReaderExecutor")
                        .unwrap()
                })
                .collect();
            sites[0]["site_reads"] = json!(reads);
            sites[1]["site_reads"] = json!(reads);
            // A window's input is the rows it read by its last Next.
            let windows: Vec<Value> = sites
                .iter_mut()
                .filter_map(|site| {
                    site["executor_l2"]
                        .as_object_mut()
                        .unwrap()
                        .remove("WindowExec")
                })
                .collect();
            if !windows.is_empty() {
                sites[0]["site_window"] = json!(windows);
                sites[1]["site_window"] = json!(windows);
            }
        }
        assert_eq!(
            sites[0], sites[1],
            "{name}: inline and off the writer differ"
        );
        cases[*name] = sites.swap_remove(0);
    }
    cases
}

// The rows of each non-empty `Next` result of the route's executor.
#[cfg(feature = "tiforth")]
fn route_chunks(next_rows: Vec<(String, usize)>, route: &str) -> Vec<usize> {
    next_rows
        .into_iter()
        .filter(|(kind, _)| kind.ends_with(route))
        .map(|(_, rows)| rows)
        .collect()
}

#[cfg(feature = "tiforth")]
fn route_fixture(id: &str) -> Fixture {
    let mut fixture = Fixture::new();
    let rows = (0..1000).map(|i| {
        let a = if (i / 32) % 2 == 0 { 0 } else { i % 7 };
        format!("({a},7,{i},{})", 3 * i)
    });
    fixture.setup(&json!({"id":id,"setup":[
        "CREATE TABLE t (a BIGINT, b BIGINT, v BIGINT, w BIGINT)", insert("t", rows)]}));
    fixture
}

// The push route's native reads count toward no executor's Next, wherever
// the read step runs: the old push driver read on its own lanes, where no
// Next was current. Units of the old driver (adapter fork 32a8f51c), one task.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the push route switch set"]
fn push_route_units() {
    let fixture = route_fixture("meters/push-units");
    let cases = route_units(
        &fixture,
        "::SqlPush",
        &[
            ("selection", "SELECT v, a < b FROM t WHERE a > 5"),
            ("limit", "SELECT v, a < b FROM t WHERE a > 5 LIMIT 10"),
            (
                "mapped",
                "SELECT c, v, c FROM (SELECT v, a < b AS c FROM t WHERE a > 5) s",
            ),
            (
                "mapped_limit",
                "SELECT c, v, c FROM (SELECT v, a < b AS c FROM t WHERE a > 5) s LIMIT 10",
            ),
        ],
        &[],
        json!({}),
    );
    if let Ok(path) = env::var("TIFORTH_UNIT_PUSH_UNITS") {
        fs::write(path, serde_json::to_vec_pretty(&cases).unwrap()).unwrap();
    }
    let expected: Value = serde_json::from_str(PUSH_UNITS).unwrap();
    for (name, units) in expected.as_object().unwrap() {
        assert_eq!(&cases[name]["executor_l2"], units, "{name}");
    }
    // The push fills its parent's chunk across its pages, as the native
    // Selection it replaces does (the same chunks with the push switch off).
    for (name, chunks) in [
        ("selection", json!([32, 32, 6])),
        ("mapped", json!([32, 32, 6])),
        ("limit", json!([10])),
        ("mapped_limit", json!([10])),
    ] {
        assert_eq!(cases[name]["route_chunks"], chunks, "{name}");
    }
}

// The plain window's input is the rows it read by each Next, charged on the
// session thread, wherever the read step runs. Units of the old driver
// (adapter fork 32a8f51c), which equal these without a LIMIT.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the window route switch set"]
fn window_route_units() {
    let mut fixture = Fixture::new();
    let rows = (0..1000).map(|i| format!("({},{i},{})", i % 3, 7 * i - 500));
    let [mixed_table, mixed_rows] = mixed_table();
    fixture.setup(&json!({"id":"meters/window-units","setup":[
        "CREATE TABLE w (g BIGINT NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, id) CLUSTERED)",
        insert("w", rows), mixed_table, mixed_rows]}));
    let cases = route_units(&fixture, "::SqlPush", &[
        ("row_number", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM w ORDER BY g, id"),
        ("json_arrayagg", "SELECT g, id, JSON_ARRAYAGG(v) OVER (PARTITION BY g ORDER BY id ROWS BETWEEN 1 FOLLOWING AND 24 FOLLOWING) AS j FROM w ORDER BY g, id"),
        ("under_limit", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM w ORDER BY g, id LIMIT 40"),
        // A LIMIT on a page boundary: the writer's one take is a whole page.
        ("page_limit", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM w ORDER BY g, id LIMIT 32"),
    ], &["under_limit", "page_limit"], json!({}));
    // The ROW_NUMBER shapes routed since #refine:#36, each with no LIMIT,
    // under_limit (LIMIT 40) and page_limit (LIMIT 32).
    let relaxed: Vec<(String, String)> = RELAXED_ROW_NUMBERS
        .iter()
        .flat_map(|(shape, sql)| {
            [
                ("", ""),
                ("_under_limit", " LIMIT 40"),
                ("_page_limit", " LIMIT 32"),
            ]
            .map(|(suffix, limit)| (format!("{shape}{suffix}"), format!("{sql}{limit}")))
        })
        .collect();
    let relaxed_statements: Vec<(&str, &str)> = relaxed
        .iter()
        .map(|(name, sql)| (name.as_str(), sql.as_str()))
        .collect();
    let limited: Vec<&str> = relaxed_statements
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| name.ends_with("_limit"))
        .collect();
    let relaxed_cases = route_units(
        &fixture,
        "::SqlPush",
        &relaxed_statements,
        &limited,
        json!({}),
    );
    let mut wide_fixture = Fixture::new();
    let rows = (0..10000).map(|i| format!("({},{i},{})", i % 3, 7 * i - 500));
    wide_fixture.setup(&json!({"id":"meters/window-wide-limit","setup":[
        "CREATE TABLE w (g BIGINT NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, id) CLUSTERED)",
        insert("w", rows)]}));
    let wide = route_units(&wide_fixture, "::SqlPush", &[
        ("wide_limit", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM w ORDER BY g, id LIMIT 40"),
    ], &["wide_limit"], json!({"chunk_rows":1024}));
    // With chunks of 1024 rows the same LIMIT reads no more than the native
    // window either (2048 rows: two reader chunks), on both sites. As the
    // native window, its one Next returns the first read's whole chunk.
    assert_eq!(wide["wide_limit"]["route_chunks"], json!([1024]));
    for reads in wide["wide_limit"]["site_reads"].as_array().unwrap() {
        assert!(
            reads.as_u64().unwrap() <= 2048,
            "wide_limit read {reads} rows"
        );
    }
    if let Ok(path) = env::var("TIFORTH_UNIT_WINDOW_UNITS") {
        fs::write(path, serde_json::to_vec_pretty(&cases).unwrap()).unwrap();
    }
    let expected: Value = serde_json::from_str(WINDOW_UNITS).unwrap();
    for (name, units) in expected.as_object().unwrap() {
        assert_eq!(&cases[name]["executor_l2"], units, "{name}");
    }
    // The window returns one read's chunk per Next as the native window
    // does (its chunks for these statements: 31 of 32 rows, then 8), under
    // a LIMIT too, whatever rows the LIMIT asks for.
    let full = json!([[32; 31].as_slice(), &[8]].concat());
    assert_eq!(cases["row_number"]["route_chunks"], full);
    assert_eq!(cases["json_arrayagg"]["route_chunks"], full);
    assert_eq!(cases["under_limit"]["route_chunks"], json!([32, 32]));
    for reads in cases["under_limit"]["site_reads"].as_array().unwrap() {
        assert!(
            reads.as_u64().unwrap() <= NATIVE_UNDER_LIMIT_READS,
            "under_limit read {reads} rows"
        );
    }
    // The native window reads 64 rows for it (TiForth off).
    assert_eq!(cases["page_limit"]["route_chunks"], json!([32]));
    for reads in cases["page_limit"]["site_reads"].as_array().unwrap() {
        assert!(
            reads.as_u64().unwrap() <= 64,
            "page_limit read {reads} rows"
        );
    }
    // Under a LIMIT the window's input is the rows it read by its last
    // Next, on each site: at least the pages of the rows it returned, at
    // most what the reader read in all. Its output is those pages' rows
    // (`window_output`), whatever the LIMIT keeps.
    for (name, delivered) in [("under_limit", 40), ("page_limit", 32)] {
        let case = &cases[name];
        let sites = case["site_reads"].as_array().unwrap();
        for (reads, window) in sites.iter().zip(case["site_window"].as_array().unwrap()) {
            let (reads, input) = (
                reads.as_u64().unwrap(),
                window.as_u64().unwrap() - window_output(delivered),
            );
            assert_window_input(name, input, delivered, reads);
        }
    }
    // The shapes routed since #refine:#36 read as the former one: whole
    // chunks without a LIMIT, and under one no more than the native window.
    for (shape, _) in RELAXED_ROW_NUMBERS {
        assert_eq!(relaxed_cases[shape]["route_chunks"], full, "{shape}");
        let under = format!("{shape}_under_limit");
        assert_eq!(
            relaxed_cases[&under]["route_chunks"],
            json!([32, 32]),
            "{under}"
        );
        for reads in relaxed_cases[&under]["site_reads"].as_array().unwrap() {
            assert!(
                reads.as_u64().unwrap() <= NATIVE_UNDER_LIMIT_READS,
                "{under} read {reads} rows"
            );
        }
        let page = format!("{shape}_page_limit");
        assert_eq!(relaxed_cases[&page]["route_chunks"], json!([32]), "{page}");
        for reads in relaxed_cases[&page]["site_reads"].as_array().unwrap() {
            assert!(reads.as_u64().unwrap() <= 64, "{page} read {reads} rows");
        }
        for (name, delivered) in [(under, 40), (page, 32)] {
            let case = &relaxed_cases[&name];
            let sites = case["site_reads"].as_array().unwrap();
            for (reads, window) in sites.iter().zip(case["site_window"].as_array().unwrap()) {
                let (reads, input) = (
                    reads.as_u64().unwrap(),
                    window.as_u64().unwrap() - window_output(delivered),
                );
                assert_window_input(&name, input, delivered, reads);
            }
        }
    }
}

/// The ROW_NUMBER shapes the window route takes since #refine:#36 (empty
/// ORDER BY, DESC, two partition keys, non-integer columns under a `_bin`
/// key: a `_ci` partition key stays native), each over the ordered reader
/// of `w` or [`mixed_table`]. The outer
/// ORDER BY is the window's order, so a LIMIT stops the window early (for
/// `no_order`, the reader's (g, id) order under `ORDER BY g`).
#[cfg(feature = "tiforth")]
const RELAXED_ROW_NUMBERS: [(&str, &str); 4] = [
    ("no_order", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g) AS rn FROM w ORDER BY g"),
    ("desc", "SELECT g, id, ROW_NUMBER() OVER (ORDER BY g DESC, id DESC) AS rn FROM w ORDER BY g DESC, id DESC"),
    ("two_keys", "SELECT s, d, id, ROW_NUMBER() OVER (PARTITION BY s, d ORDER BY id) AS rn FROM m ORDER BY s, d, id"),
    ("mixed", "SELECT s, d, id, x, ROW_NUMBER() OVER (PARTITION BY s ORDER BY d, id) AS rn FROM m ORDER BY s, d, id"),
];

/// Table `m`: 1000 rows keyed by a `utf8mb4_bin` string, a DECIMAL and a
/// BIGINT, with strings that differ only in case (one partition each: the
/// route takes no `_ci` partition key) and a nullable DOUBLE.
#[cfg(feature = "tiforth")]
fn mixed_table() -> [String; 2] {
    let words = ["a", "A", "b", "B", "c "];
    let rows = (0..1000).map(|i| {
        let x = if i % 9 == 4 {
            "NULL".to_owned()
        } else {
            format!("{}", f64::from(i) * 0.5)
        };
        format!(
            "('{}',{}.{:02},{i},{x})",
            words[i as usize % 5],
            (i / 5) % 7,
            (i * 25) % 100
        )
    });
    [
        concat!(
            "CREATE TABLE m (s VARCHAR(8) COLLATE utf8mb4_bin NOT NULL, d DECIMAL(10,2) NOT NULL, ",
            "id BIGINT NOT NULL, x DOUBLE NULL, PRIMARY KEY (s, d, id) CLUSTERED)"
        )
        .to_owned(),
        insert("m", rows),
    ]
}

/// The rows the plain window returns before a LIMIT of `delivered` rows
/// stops: whole 32-row reads, one per Next, as the native window returns
/// them, whatever rows the LIMIT asks for.
#[cfg(feature = "tiforth")]
fn window_output(delivered: u64) -> u64 {
    delivered.div_ceil(32) * 32
}

/// Asserts a window that returned `delivered` rows of 32-row chunks under
/// a LIMIT charged `input` read rows: the reads of the pages those rows are
/// on, or more, and no more than its reader's `reads`.
#[cfg(feature = "tiforth")]
fn assert_window_input(name: &str, input: u64, delivered: u64, reads: u64) {
    let pages = delivered.div_ceil(32) * 32;
    assert!(
        (pages..=reads).contains(&input),
        "{name}: input {input} not in {pages}..={reads}"
    );
}

// The plain window under a LIMIT charges the rows it read, as the native
// WindowExec charges every child chunk it fetched (window.rs `fetch_child`):
// never more than native, since it reads no more, and as much on a run
// that reads every row. The native run: the same statement with the
// statement switch off (`begin_native_fixture`).
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the window route switch set"]
fn window_route_reads_against_native() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let mut fixture = Fixture::new();
    let rows = (0..1000).map(|i| format!("({},{i},{})", i % 3, 7 * i - 500));
    let [mixed_table, mixed_rows] = mixed_table();
    fixture.setup(&json!({"id":"meters/window-reads","setup":[
        concat!("CREATE TABLE w (g BIGINT NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, ",
                "PRIMARY KEY (g, id) CLUSTERED)"),
        insert("w", rows), mixed_table, mixed_rows]}));
    let row_number = concat!(
        "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn ",
        "FROM w ORDER BY g, id"
    );
    let json = concat!(
        "SELECT g, id, JSON_ARRAYAGG(v) OVER (PARTITION BY g ORDER BY id ",
        "ROWS BETWEEN 1 FOLLOWING AND 24 FOLLOWING) AS j FROM w ORDER BY g, id"
    );
    // Name, statement, rows returned, whether its reads are deterministic
    // (every row: the route's input then equals native's).
    let mut cases = vec![
        ("no_limit".to_owned(), row_number.to_string(), 1000, true),
        (
            "all_rows".to_owned(),
            format!("{row_number} LIMIT 1000"),
            1000,
            true,
        ),
        (
            "past_rows".to_owned(),
            format!("{row_number} LIMIT 5000"),
            1000,
            true,
        ),
        (
            "json_all_rows".to_owned(),
            format!("{json} LIMIT 1000"),
            1000,
            true,
        ),
        (
            "under_limit".to_owned(),
            format!("{row_number} LIMIT 40"),
            40,
            false,
        ),
        (
            "page_limit".to_owned(),
            format!("{row_number} LIMIT 32"),
            32,
            false,
        ),
        (
            "mid_page".to_owned(),
            format!("{row_number} LIMIT 500"),
            500,
            false,
        ),
        (
            "json_under_limit".to_owned(),
            format!("{json} LIMIT 40"),
            40,
            false,
        ),
    ];
    // The shapes routed since #refine:#36, under the same limits.
    for (shape, sql) in RELAXED_ROW_NUMBERS {
        cases.extend([
            (format!("{shape}_no_limit"), sql.to_string(), 1000, true),
            (
                format!("{shape}_under_limit"),
                format!("{sql} LIMIT 40"),
                40,
                false,
            ),
            (
                format!("{shape}_page_limit"),
                format!("{sql} LIMIT 32"),
                32,
                false,
            ),
            (
                format!("{shape}_mid_page"),
                format!("{sql} LIMIT 500"),
                500,
                false,
            ),
        ]);
    }
    for (name, sql, delivered, all_rows) in cases {
        let name = name.as_str();
        let run = |native: bool| {
            let metrics = Arc::new(RUV2Metrics::new());
            let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"]}));
            use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
            let mut env = ctx.optimizer_cost_env().clone();
            // A window takes one worker: no Shuffle above the reader.
            env.session.shuffle_options.window_concurrency = 1;
            let ctx = ctx
                .with_optimizer_cost_env(env)
                .with_ruv2_metrics(Some(metrics.clone()));
            let _native = native.then(|| crate::driver::begin_native_fixture(&fixture.session));
            EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
            let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
            collect_query(
                &sql,
                &fixture,
                &ctx,
                false,
                &mut fields,
                &mut rows,
                &mut chunks,
            )
            .unwrap();
            let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
            ctx.statement_memory().finish_statement();
            let routed = events
                .iter()
                .any(|event| event.starts_with("open_plan ") && event.ends_with("::SqlPush"));
            assert_eq!(routed, !native, "{name} (native: {native}): {events:#?}");
            (rows, executor_units(&metrics, "l2"))
        };
        let (route_rows, route) = run(false);
        let (native_rows, native) = run(true);
        println!("{name}: route {route} native {native}");
        assert_eq!(route_rows.len(), delivered as usize, "{name}");
        assert_eq!(route_rows, native_rows, "{name}");
        let units = |l2: &Value, label: &str| l2[label].as_u64().unwrap();
        let window = |l2: &Value| units(l2, "WindowExec");
        assert!(
            window(&route) <= window(&native),
            "{name}: route {route} native {native}"
        );
        if all_rows {
            assert_eq!(route, native, "{name}");
        } else {
            let input = window(&route) - window_output(delivered);
            assert_window_input(name, input, delivered, units(&route, "TableReaderExecutor"));
            // #229 design A: each Next makes the native window's fetches,
            // and no read runs past them (the outlet takes no page while the
            // writer does not wait). ROW_NUMBER's pipelined frame (ROWS
            // CURRENT ROW .. CURRENT ROW) needs the page after the one a Next
            // returns, as TiForth's ROW_NUMBER, which emits each page as it
            // reads it, so the window reads native's rows.
            // TODO(#229): JSON_ARRAYAGG over `1 FOLLOWING .. 24 FOLLOWING`
            // needs the page after too, natively, but the route's Next also
            // waits for TiForth's framed pipe to emit its page, which may
            // read further first: not derived here, so only bounded above.
            if !name.starts_with("json") {
                assert_eq!(window(&route), window(&native), "{name}");
            }
        }
    }
}

// JSON_ARRAYAGG over RANGE frames on the window route: TiForth compares
// a frame natively when every bounded edge is CURRENT ROW or the ORDER BY
// column plus or minus a constant (BIGINT, BIGINT UNSIGNED, DECIMAL,
// DOUBLE keys, and CURRENT ROW over a `_ci` string and a BIGINT), and the
// host's comparison evaluates a DATETIME INTERVAL. Each statement takes the
// route and matches the native execution's rows and warnings, or, where
// a bound overflows, its error code, SQLSTATE and message verbatim.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the window route switch set"]
fn json_arrayagg_range_frames_compare_natively() {
    let enabled = match env::var("TIDB_TIFORTH_ENABLED").as_deref() {
        Ok("on") => true,
        Ok("off") => false,
        other => panic!("set TIDB_TIFORTH_ENABLED to on or off, got {other:?}"),
    };
    let mut fixture = Fixture::new();
    let words = ["a", "A", "b", "B ", "c"];
    fixture.setup(&json!({"id":"meters/window-range","setup":[
        "CREATE TABLE ri (g BIGINT NOT NULL, k BIGINT NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, k, id) CLUSTERED)",
        insert("ri", (0..120).map(|i| format!("({},{},{i},{})", i % 3, (i * 7) % 23 - 11, i * 5 - 300))),
        "CREATE TABLE rk (k BIGINT NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (k, id) CLUSTERED)",
        insert("rk", (0..80).map(|i| format!("({},{i},{})", (i * 7) % 23 - 11, i * 3 - 100))),
        "CREATE TABLE ru (g BIGINT NOT NULL, k BIGINT UNSIGNED NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, k, id) CLUSTERED)",
        insert("ru", (0..120).map(|i| format!("({},{},{i},{})", i % 2, (i * 5) % 17 + 1, i))),
        "CREATE TABLE rd (g BIGINT NOT NULL, k DECIMAL(10,2) NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, k, id) CLUSTERED)",
        insert("rd", (0..120).map(|i| format!("({},{}.{:02},{i},{i})", i % 2, (i * 3) % 7 - 3, (i * 25) % 100))),
        "CREATE TABLE rf (g BIGINT NOT NULL, k DOUBLE NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, k, id) CLUSTERED)",
        insert("rf", (0..120).map(|i| format!("({},{},{i},{i})", i % 2, f64::from((i * 3) % 11) / 4.0 - 1.0))),
        "CREATE TABLE rs (g BIGINT NOT NULL, s VARCHAR(8) COLLATE utf8mb4_general_ci NOT NULL, k BIGINT NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, s, k, id) CLUSTERED)",
        insert("rs", (0..60).map(|i| format!("({},'{}',{},{i},{i})", i % 2, words[i % 5], (i / 5) % 3))),
        "CREATE TABLE rt (g BIGINT NOT NULL, t DATETIME NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, t, id) CLUSTERED)",
        insert("rt", (0..60).map(|i| format!("({},'2026-01-{:02} 0{}:00:00',{i},{i})", i % 2, 1 + i % 9, i % 3))),
        "CREATE TABLE ovi (g BIGINT NOT NULL, k BIGINT NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, k, id) CLUSTERED)",
        "INSERT INTO ovi VALUES (1,-3,1,1),(1,0,2,2),(1,1,3,3),(2,9223372036854775807,4,4)",
        "CREATE TABLE ovu (g BIGINT NOT NULL, k BIGINT UNSIGNED NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, k, id) CLUSTERED)",
        "INSERT INTO ovu VALUES (1,3,1,1),(1,5,2,2),(2,18446744073709551615,3,3)",
        "CREATE TABLE ru_boundary (g BIGINT NOT NULL, k BIGINT UNSIGNED NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, k, id) CLUSTERED)",
        "INSERT INTO ru_boundary VALUES (1,0,1,1),(1,3,2,2),(1,7,3,3),(2,9223372036854775807,4,4),(2,9223372036854775808,5,5)",
        "CREATE TABLE ru_desc (k BIGINT UNSIGNED NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (k, id) CLUSTERED)",
        "INSERT INTO ru_desc VALUES (0,1,1),(3,2,2),(7,3,3)",
        "CREATE TABLE ovf (g BIGINT NOT NULL, k DOUBLE NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, k, id) CLUSTERED)",
        "INSERT INTO ovf VALUES (1,-3,1,1),(1,0,2,2),(2,1.7976931348623157e308,3,3)"]}));
    let json = |table: &str, order: &str, frame: &str| {
        format!("SELECT g, id, JSON_ARRAYAGG(v) OVER (PARTITION BY g ORDER BY {order} RANGE BETWEEN {frame}) AS j FROM {table} ORDER BY g, id")
    };
    // Name, statement, the comparison the route binds, whether it fails.
    // The unsigned_signed_ cases enable NO_UNSIGNED_SUBTRACTION.
    let cases = [
        ("bigint", json("ri", "k", "2 PRECEDING AND 1 FOLLOWING"), "native", false),
        ("unsigned_signed_minus", json("ru_boundary", "k", "5 PRECEDING AND CURRENT ROW"), "native", false),
        ("unsigned_signed_desc", "SELECT k, id, JSON_ARRAYAGG(v) OVER (ORDER BY k DESC RANGE BETWEEN CURRENT ROW AND 5 FOLLOWING) AS j FROM ru_desc ORDER BY id".to_string(), "native", false),
        ("unsigned_signed_max", json("ru_boundary", "k", "1 PRECEDING AND CURRENT ROW"), "native", false),
        ("unsigned_signed_overflow", json("ovu", "k", "1 PRECEDING AND CURRENT ROW"), "native", true),
        ("unsigned_underflow", json("ru_boundary", "k", "5 PRECEDING AND CURRENT ROW"), "native", true),
        ("unsigned_sub_max", json("ovu", "k", "1 PRECEDING AND CURRENT ROW"), "native", false),
        ("bigint_desc", "SELECT k, id, JSON_ARRAYAGG(v) OVER (ORDER BY k DESC RANGE BETWEEN 1 PRECEDING AND 3 FOLLOWING) AS j FROM rk ORDER BY id".to_string(), "native", false),
        ("unsigned", json("ru", "k", "1 PRECEDING AND 3 FOLLOWING"), "native", false),
        ("decimal", json("rd", "k", "0.5 PRECEDING AND 1.25 FOLLOWING"), "native", false),
        ("double", json("rf", "k", "1.5 PRECEDING AND CURRENT ROW"), "native", false),
        ("current_ci", json("rs", "s, k", "CURRENT ROW AND CURRENT ROW"), "native", false),
        ("interval", json("rt", "t", "INTERVAL 1 DAY PRECEDING AND CURRENT ROW"), "host", false),
        ("bigint_overflow", json("ovi", "k", "CURRENT ROW AND 1 FOLLOWING"), "native", true),
        ("unsigned_overflow", json("ovu", "k", "CURRENT ROW AND 1 FOLLOWING"), "native", true),
        ("double_overflow", json("ovf", "k", "CURRENT ROW AND 1e308 FOLLOWING"), "native", true),
    ];
    for (name, sql, compare, fails) in cases {
        let signed_minus = name.starts_with("unsigned_signed_");
        let run = |native: bool| {
            let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"]}));
            use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
            let mut env = ctx.optimizer_cost_env().clone();
            env.session.shuffle_options.window_concurrency = 1;
            let mut ctx = ctx.with_optimizer_cost_env(env);
            if signed_minus {
                let mode = ctx.session_sql_mode() | tidb_mysql::consts::ModeNoUnsignedSubtraction;
                ctx = ctx.with_ddl_sql_mode(mode.0);
            }
            let _native = native.then(|| crate::driver::begin_native_fixture(&fixture.session));
            EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
            let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
            let outcome = collect_query(
                &sql,
                &fixture,
                &ctx,
                false,
                &mut fields,
                &mut rows,
                &mut chunks,
            );
            let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
            ctx.statement_memory().finish_statement();
            let warnings: Vec<Value> = ctx
                .take_warnings()
                .iter()
                .map(|warning| json!([warning.level, warning.code(), warning.message()]))
                .collect();
            let outcome = outcome.map(|_| rows).map_err(|error| {
                let error = error.to_mysql_error();
                json!([
                    error.code,
                    String::from_utf8_lossy(&error.state),
                    error.message
                ])
            });
            (outcome, warnings, events)
        };
        let (route, route_warnings, events) = run(false);
        let (native, native_warnings, native_events) = run(true);
        let routed = |events: &[String]| {
            events
                .iter()
                .any(|event| event.starts_with("open_plan ") && event.ends_with("::SqlPush"))
        };
        assert_eq!(routed(&events), enabled, "{name}: {events:#?}");
        assert!(!routed(&native_events), "{name}: {native_events:#?}");
        let bound = format!("window range compare {compare}");
        assert_eq!(
            events.iter().any(|event| *event == bound),
            enabled,
            "{name}: {events:#?}"
        );
        println!("{name}: route {route:?} warnings {route_warnings:?}");
        assert_eq!(route.is_err(), fails, "{name}: {route:?}");
        assert_eq!(route, native, "{name}");
        assert_eq!(route_warnings, native_warnings, "{name}");
    }

    for mode in [0, tidb_mysql::consts::ModeNoUnsignedSubtraction.0] {
        for offset in [1_u64 << 63, (1_u64 << 63) + 1] {
            let sql = json(
                "ru_boundary",
                "k",
                &format!("{offset} PRECEDING AND CURRENT ROW"),
            );
            let ctx = fixture
                .ctx(&json!({"quota":NORMAL_QUOTA}))
                .with_ddl_sql_mode(mode);
            let error = collect_query(
                &sql,
                &fixture,
                &ctx,
                false,
                &mut vec![],
                &mut vec![],
                &mut vec![],
            )
            .unwrap_err()
            .to_mysql_error();
            ctx.statement_memory().finish_statement();
            assert_eq!(error.code, 3586, "{sql}");
            assert_eq!(&error.state, b"HY000", "{sql}");
            assert_eq!(
                error.message,
                "Window '<unnamed window>': frame start or end is negative, NULL or of non-integral type",
                "{sql}"
            );
        }
    }
}

// A window over an ordered reader remains serial. A partition window
// over a Sort routes only when the planner leaves out the Shuffle.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the window route switch set"]
fn window_routes_at_native_concurrency() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let mut fixture = Fixture::new();
    let rows = (0..1000).map(|i| format!("({},{i},{})", i % 3, 7 * i - 500));
    fixture.setup(&json!({"id":"meters/window-concurrency","setup":[
        "CREATE TABLE w (g BIGINT NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, id) CLUSTERED)",
        insert("w", rows),
        "CREATE TABLE pw (handle BIGINT NOT NULL PRIMARY KEY CLUSTERED, g BIGINT NOT NULL, ord BIGINT NOT NULL, v BIGINT NULL)",
        insert("pw", (0..1000).map(|i| format!("({i},{},{},{})", i % 5 - 2, (i * 37) % 1000, 13 * i - 400)))]}));
    for (name, sorts, sql) in [
        ("row_number", false, "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM w ORDER BY g, id"),
        ("partition", true, "SELECT g, ord, JSON_ARRAYAGG(v) OVER (PARTITION BY g ORDER BY ord ROWS BETWEEN 1 FOLLOWING AND 2 FOLLOWING) AS j FROM pw ORDER BY ord, g"),
    ] {
        let mut results = vec![];
        for (executor, projection, window) in [(1usize, 1usize, 1usize), (5, 4, 1), (5, 4, 4)] {
            let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"]}));
            use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
            let mut env = ctx.optimizer_cost_env().clone();
            env.session.union_concurrency = executor as f64;
            env.session.projection_concurrency = projection as f64;
            env.session.shuffle_options.window_concurrency = window;
            let ctx = ctx.with_optimizer_cost_env(env);
            assert_eq!((ctx.executor_concurrency(), ctx.projection_concurrency()), (executor, projection));
            EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
            let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
            collect_query(sql, &fixture, &ctx, false, &mut fields, &mut rows, &mut chunks).unwrap();
            let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
            ctx.statement_memory().finish_statement();
            let opened = |prefix: &str, name: &str| {
                events.iter().filter(|event| event.starts_with(prefix) && event.contains(name)).count()
            };
            let at = format!("{name} at {executor}/{projection}/{window}");
            let shuffle = sorts && window > 1;
            assert_eq!(opened("open_plan ", "::SqlPush"), usize::from(!shuffle), "{at}: {events:#?}");
            assert_eq!(opened("open ", "::ShuffleExec"), usize::from(shuffle), "{at}: {events:#?}");
            if shuffle {
                assert_eq!(opened("TiForth SQL Push group ", ""), 0, "{at}: {events:#?}");
            } else if sorts {
                assert_eq!(opened("TiForth SQL Push group ", " dop=1 "), 1, "{at}: {events:#?}");
            }
            results.push(rows.iter().map(|row| format!("{row:?}")).collect::<Vec<_>>());
        }
        assert_eq!(results[0].len(), 1000, "{name}");
        assert_eq!(results[0], results[1], "{name}");
        assert_eq!(results[0], results[2], "{name}");
    }
}

// The partition window (a JSON_ARRAYAGG over an unordered reader, its inner
// Sort replaced): its native reads count toward no executor's Next either,
// whether the waiting writer runs them or only the run's lanes do. Units of
// the partition window's own driver (adapter fork 6290fe62; its rows, chunks
// and RUv2 detail were the same).
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the window route switch set"]
fn partition_window_route_units() {
    let mut fixture = Fixture::new();
    let rows = (0..1000).map(|i| {
        format!(
            "({i},{},{},{})",
            i % 5 - 2,
            (i * 37) % 1000,
            if i % 7 == 0 {
                "NULL".to_string()
            } else {
                (13 * i - 400).to_string()
            }
        )
    });
    fixture.setup(&json!({"id":"meters/partition-window-units","setup":[
        "CREATE TABLE pw (handle BIGINT NOT NULL PRIMARY KEY CLUSTERED, g BIGINT NOT NULL, ord BIGINT NOT NULL, v BIGINT NULL)",
        insert("pw", rows)]}));
    let mut cases = json!({});
    for (name, sql) in [
        ("json_arrayagg", "SELECT g, ord, JSON_ARRAYAGG(v) OVER (PARTITION BY g ORDER BY ord ROWS BETWEEN 1 FOLLOWING AND 2 FOLLOWING) AS j FROM pw ORDER BY ord, g"),
        ("wide_frame", "SELECT g, ord, JSON_ARRAYAGG(v) OVER (PARTITION BY g ORDER BY ord ROWS BETWEEN 1 FOLLOWING AND 24 FOLLOWING) AS j FROM pw ORDER BY ord, g"),
    ] {
        let mut sites = vec![];
        // The partition window runs no step inline: its writer either helps
        // with the reads or leaves them all to the run's lanes.
        for lanes_only in [false, true] {
            crate::driver::writer_takes_no_steps(lanes_only);
            let metrics = Arc::new(RUV2Metrics::new());
            let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"]}));
            use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
            let mut env = ctx.optimizer_cost_env().clone();
            // A window takes one worker: no Shuffle above the reader.
            env.session.shuffle_options.window_concurrency = 1;
            let ctx = ctx
                .with_optimizer_cost_env(env)
                .with_ruv2_metrics(Some(metrics.clone()));
            EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
            let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
            let before = crate::driver::native_reads_here();
            crate::driver::record_next_rows(true);
            let outcome = collect_query(sql, &fixture, &ctx, false, &mut fields, &mut rows, &mut chunks);
            let route_chunks = route_chunks(crate::driver::record_next_rows(false), "::SqlPush");
            let on_writer = crate::driver::native_reads_here() - before;
            let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
            crate::driver::writer_takes_no_steps(false);
            ctx.statement_memory().finish_statement();
            assert!(outcome.is_ok(), "{name}: {:?}", outcome.err());
            assert!(
                events.iter().any(|event| event.starts_with("open_plan ") && event.ends_with("::SqlPush")),
                "{name} opens the push route: {events:?}"
            );
            if lanes_only {
                assert_eq!(on_writer, 0, "{name}: the writer read with its help off");
            } else {
                assert!(on_writer > 0, "{name}: the writer ran no read");
            }
            let detail = format_ruv_2_metrics(Some(&metrics), Default::default(), 0.0, 0.0);
            // The receipt's evidence that the comparison is not empty: the
            // route's Next results recorded on each side.
            println!(
                "ROUTE_CHUNKS {name} lanes_only={lanes_only} chunks={} rows={}",
                route_chunks.len(),
                route_chunks.iter().sum::<usize>()
            );
            sites.push(json!({"rows":rows, "chunks":chunks, "ru":detail,
                              "executor_l2":executor_units(&metrics, "l2"), "route_chunks":route_chunks}));
        }
        assert_eq!(sites[0], sites[1], "{name}: reads on the writer and on the lanes differ");
        cases[name] = sites.swap_remove(0);
    }
    if let Ok(path) = env::var("TIFORTH_UNIT_PARTITION_WINDOW_UNITS") {
        fs::write(path, serde_json::to_vec_pretty(&cases).unwrap()).unwrap();
    }
    let expected: Value = serde_json::from_str(PARTITION_WINDOW_UNITS).unwrap();
    for (name, units) in expected.as_object().unwrap() {
        // #229 design A, re-derived, unchanged: `wide_frame`'s Next 31
        // also takes the fetch that ends the sorted rows (row 991's frame
        // reaches past the last), which returns no row.
        assert_eq!(&cases[name]["executor_l2"], units, "{name}");
        // The window fills each chunk across partitions as the native
        // window does: 31 chunks of 32 rows, then 8.
        assert_eq!(
            cases[name]["route_chunks"],
            json!([[32; 31].as_slice(), &[8]].concat()),
            "{name}"
        );
    }
}

#[cfg(feature = "tiforth")]
const PARTITION_WINDOW_UNITS: &str = r#"{
  "json_arrayagg": {"ProjectionExec": 7000, "TableReaderExecutor": 1000, "WindowExec": 2000},
  "wide_frame": {"ProjectionExec": 7000, "TableReaderExecutor": 1000, "WindowExec": 2000}
}"#;

// The partition window's table for the Shuffle tests: `(ord, g)` is unique,
// so the outer Sort fixes the row order and runs compare exactly.
#[cfg(feature = "tiforth")]
fn shuffle_window_fixture(id: &str) -> Fixture {
    let count = 1000;
    let mut fixture = Fixture::new();
    let mut setup = vec![json!("CREATE TABLE pw (handle BIGINT NOT NULL PRIMARY KEY CLUSTERED, g BIGINT NOT NULL, ord BIGINT NOT NULL, v BIGINT NULL)")];
    for start in (0..count).step_by(4096) {
        let rows = (start..count.min(start + 4096)).map(|i| {
            format!(
                "({i},{},{},{})",
                i % 5 - 2,
                (i * 37) % count,
                if i % 7 == 0 {
                    "NULL".to_string()
                } else {
                    (13 * i - 400).to_string()
                }
            )
        });
        setup.push(json!(insert("pw", rows)));
    }
    fixture.setup(&json!({"id":id,"setup":setup}));
    fixture
}

#[cfg(feature = "tiforth")]
const SHUFFLE_WINDOW_SQL: &str = "SELECT g, ord, JSON_ARRAYAGG(v) OVER (PARTITION BY g ORDER BY ord ROWS BETWEEN 1 FOLLOWING AND 2 FOLLOWING) AS j FROM pw ORDER BY ord, g";

/// One run of a statement planned with a Shuffle, or of the partition
/// window's statement planned without one (window concurrency 1).
#[cfg(feature = "tiforth")]
struct ShuffleRun {
    rows: Vec<String>,
    events: Vec<String>,
    l2: Value,
    l3: Value,
    // The Shuffle's concurrency in the plan that ran; 1 without a Shuffle.
    concurrency: usize,
    shuffle: Option<i64>,
    window: i64,
    inner_sort: i64,
    reader: i64,
    // The Shuffle's registered runtime info (`ShuffleConcurrency`).
    shuffle_info: Option<String>,
    // Actual rows of the Shuffle and the Window plans.
    act_rows: (i64, i64),
    // The statement tracker's children after the last Next: label, peak.
    trackers: Vec<(i64, i64)>,
    peak: i64,
}

#[cfg(feature = "tiforth")]
impl ShuffleRun {
    fn opened(&self, prefix: &str, name: &str) -> usize {
        self.events
            .iter()
            .filter(|event| event.starts_with(prefix) && event.contains(name))
            .count()
    }
}

/// Runs `sql` planned at window concurrency `window` and stream agg
/// concurrency `stream_agg`, its Shuffle's concurrency set to `shuffle`
/// when given (as the planner's NDV cap would). At window concurrency 1 a
/// window has no Shuffle: the run is of its Window and inner Sort. `native`:
/// with temporary storage on, which every window route declines
/// (`allows_tiforth_serial_budget`).
#[cfg(feature = "tiforth")]
fn shuffle_run(
    fixture: &Fixture,
    sql: &str,
    (window, stream_agg): (usize, usize),
    shuffle: Option<usize>,
    native: bool,
) -> ShuffleRun {
    use tidb_planner_core_operator_physicalop::{PhysicalPlan, PhysicalShuffle};
    fn shuffle_in(plan: &mut PhysicalPlan) -> Option<&mut PhysicalShuffle> {
        match plan {
            PhysicalPlan::Shuffle(shuffle) => Some(shuffle),
            other => other
                .base_mut()
                .children_mut()
                .iter_mut()
                .find_map(shuffle_in),
        }
    }
    fn window_in(plan: &PhysicalPlan) -> Option<&PhysicalPlan> {
        match plan {
            PhysicalPlan::Window(_) => Some(plan),
            other => other.children().iter().find_map(window_in),
        }
    }
    let metrics = Arc::new(RUV2Metrics::new());
    let coll = Arc::new(tidb_execdetails::runtime_stats::RuntimeStatsColl::new(None));
    let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"], "spill":native, "max_chunk_rows":32}));
    use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
    let mut env = ctx.optimizer_cost_env().clone();
    env.session.shuffle_options.window_concurrency = window;
    env.session.shuffle_options.stream_agg_concurrency = stream_agg;
    let ctx = ctx
        .with_optimizer_cost_env(env)
        .with_ruv2_metrics(Some(metrics.clone()))
        .with_executor_runtime_stats_source(Some(coll.clone()));
    assert_eq!(ctx.statement_memory().tmp_storage_on_oom(), native);
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("not a SELECT: {sql}")
    };
    let mut physical =
        crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx).unwrap();
    let (concurrency, shuffle_id, reader, window, inner_sort) = match shuffle_in(&mut physical) {
        Some(plan) => {
            if let Some(concurrency) = shuffle {
                plan.concurrency = concurrency;
            }
            let window_id = plan.base.children()[0].id();
            let shuffle_id = Some(i64::from(plan.base.base.id()));
            let reader = i64::from(plan.data_sources[0]);
            (
                plan.concurrency,
                shuffle_id,
                reader,
                window_id,
                plan.tails[0],
            )
        }
        None => {
            assert_eq!(
                (window, shuffle),
                (1, None),
                "no Shuffle at {window}/{stream_agg}: {sql}"
            );
            let window_plan = window_in(&physical).expect("a Window");
            let [sort] = window_plan.children() else {
                panic!("the Window's one child")
            };
            let [reader] = sort.children() else {
                panic!("the inner Sort's one child")
            };
            (1, None, i64::from(reader.id()), window_plan.id(), sort.id())
        }
    };
    let memory = ctx.statement_memory();
    // Recorded, each grant is charged alone: the peak holds none of the
    // bytes a thread charges ahead (`tidb-tiforth-statement`, `Lane`).
    tidb_tiforth_statement::host_parity_record_grants(&memory);
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let mut rs = crate::driver::open_query_meta_stmt_with_physical(
        &query,
        Some(&mut physical),
        &fixture.catalog,
        "test",
        &ctx,
    )
    .unwrap();
    let types: Vec<_> = rs.columns().iter().map(|(_, ty)| ty.clone()).collect();
    let mut batch = rs.new_chunk();
    let mut rows = vec![];
    loop {
        rs.next(&mut batch).unwrap();
        if batch.num_rows() == 0 {
            break;
        }
        rows.extend((0..batch.num_rows()).map(|idx| {
            let row = Value::Array(
                batch
                    .get_row(idx)
                    .get_datum_row(&types)
                    .iter()
                    .map(super::cell)
                    .collect(),
            );
            format!("{row:?}")
        }));
    }
    let trackers = memory
        .stmt_tracker()
        .get_children_for_test()
        .iter()
        .map(|tracker| (tracker.label(), tracker.max_consumed()))
        .collect();
    let peak = memory.stmt_tracker().max_consumed();
    rs.finish().unwrap();
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    let _ = tidb_tiforth_statement::host_parity_take_grants(&memory);
    memory.finish_statement();
    ShuffleRun {
        rows,
        events,
        l2: executor_units(&metrics, "l2"),
        l3: executor_units(&metrics, "l3"),
        concurrency,
        shuffle: shuffle_id,
        window: i64::from(window),
        inner_sort: i64::from(inner_sort),
        reader,
        shuffle_info: shuffle_id.and_then(|id| coll.root_group_runtime_info(id)),
        act_rows: (
            shuffle_id.map_or(0, |id| coll.get_plan_act_rows(id)),
            coll.get_plan_act_rows(i64::from(window)),
        ),
        trackers,
        peak,
    }
}

/// Check the serial route against native execution, with both sorts
/// metered under their original node ids.
#[cfg(feature = "tiforth")]
fn assert_serial_route(route: &ShuffleRun, native: &ShuffleRun, at: &str) {
    assert_eq!(route.rows.len(), 1000, "{at}");
    assert_eq!(route.rows, native.rows, "{at}");
    assert_eq!((route.concurrency, native.concurrency), (1, 1), "{at}");
    assert_eq!((route.shuffle, native.shuffle), (None, None), "{at}");
    // The route: one SqlPush opened as the Window, no ShuffleExec.
    assert_eq!(
        route.opened("open_plan ", "::SqlPush"),
        1,
        "{at}: {:#?}",
        route.events
    );
    assert_eq!(
        route.opened(&format!("open_plan {} ", route.window), "::SqlPush"),
        1,
        "{at}: {:#?}",
        route.events
    );
    assert_eq!(
        route.opened("open ", "::ShuffleExec"),
        0,
        "{at}: {:#?}",
        route.events
    );
    let group = format!(
        "TiForth SQL Push group projection={} dop=1 ranges=1",
        route.window
    );
    assert_eq!(
        route.events.iter().filter(|event| **event == group).count(),
        1,
        "{at}: {:#?}",
        route.events
    );
    let opened = format!(
        "TiForth SQL Partition Window open window={} reader={} replaced_sort={} ",
        route.window, route.reader, route.inner_sort
    );
    assert_eq!(route.opened(&opened, ""), 1, "{at}: {:#?}", route.events);
    assert_eq!(
        native.opened("open_plan ", "::SqlPush"),
        0,
        "{at}: {:#?}",
        native.events
    );
    assert_eq!(
        native.opened("open ", "::ShuffleExec"),
        0,
        "{at}: {:#?}",
        native.events
    );
    // The same l2 units (WindowExec: input + output rows, under its label).
    assert_eq!(route.l2, native.l2, "{at}");
    assert_eq!(route.l2["WindowExec"], json!(2000), "{at}");
    // The same l3 units at completion: SortExec is the outer Sort's 1000 x 4
    // cells in and out (8000) and the inner Sort's 1000 x 3 in and out
    // (6000), which the route charges for the inner Sort it replaces.
    assert_eq!(route.l3, native.l3, "{at}");
    assert_eq!(route.l3["SortExec"], json!(14000), "{at}");
    for run in [route, native] {
        assert_eq!(run.act_rows.1, 1000, "{at}");
        assert!(run.peak > 0, "{at}");
        assert!(
            run.trackers
                .iter()
                .any(|(label, peak)| *label == run.inner_sort && *peak > 0),
            "{at}: {:?}",
            run.trackers
        );
    }
    assert!(
        route
            .trackers
            .iter()
            .any(|(label, peak)| *label == route.window && *peak > 0),
        "{at}: {:?}",
        route.trackers
    );
}

#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the window route switch set"]
fn partition_window_route_at_one_task() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let fixture = shuffle_window_fixture("meters/partition-window-one-task");
    let route = shuffle_run(&fixture, SHUFFLE_WINDOW_SQL, (1, 1), None, false);
    let spill = shuffle_run(&fixture, SHUFFLE_WINDOW_SQL, (1, 1), None, true);
    assert_serial_route(&route, &spill, "window concurrency 1, spill");
    fixture.session.set_tiforth_enabled(false);
    let native = shuffle_run(&fixture, SHUFFLE_WINDOW_SQL, (1, 1), None, false);
    assert_serial_route(&route, &native, "window concurrency 1, switch off");
    assert_eq!(
        native.opened("open_plan ", "::tiforth_"),
        0,
        "{:#?}",
        native.events
    );
    assert_eq!(
        route.opened("open_plan ", "::SqlFragment"),
        1,
        "{:#?}",
        route.events
    );
    // Before the local Sort moved under its own id (87822219). Its pages
    // must still count toward the statement exactly once.
    // 173448 since TiForth #545 put JSON_ARRAYAGG on the frame driver: its
    // stream state (5296 B in this run) moved from a host-allocated block
    // into a process-allocator box, declared as `RetainedLayout` overhead
    // of the STREAMS slot array. This host charges only the physical size
    // class (640 B instead of 6144 B), which the contract allows; the
    // overhead is fixed per slot, at most `dop` slots.
    // - JSON_ARRAYAGG bound as a FramedAggregatePipe, its RANGE comparison a
    //   RangeCompareKind (#refine:#36 PR 4): unchanged, the same driver pipe,
    //   sites and pages as the removed wrapper's.
    // - ROW_NUMBER bound by FramedAggregatePipe::bind_ranking: unchanged, as
    //   this route runs only JSON_ARRAYAGG.
    // - This host charging a retained layout's declared charge where it
    //   exceeds the size class, as the TiKV and TiFlash adapters do: 179136,
    //   +5272 for the STREAMS slot array (charge 5912 B, class 640 B) and
    //   +416 for the per-block retained overhead TiForth declares (32 B over
    //   the class of most blocks) on the blocks live at the peak.
    // With the host switch on the outer Projection also uses TiForth.
    // 177172 since TiForth #589 changed four window files: 568 B below
    // 177740, which returns when only those files are reverted on this host
    // (#refine:#114, msg c8b80d43).
    // 177740 since #229's base (0b08bca8c4) took the window's reader chunks as
    // the native Sort it replaces: a new pooled chunk for every fetch, the EOF
    // fetch's included, so the reader chunk held at the peak is 3 BIGINT columns
    // at capacity 32 (3 x 380 = 1140) where the reused chunk had shrunk to the
    // last 8-row page (192 + 192 + 188 = 572): +568.
    // 180696 since #229 returned the native window's result chunks (eeb096888f):
    // the peak is in the window's 30th Next, while the outer Sort holds the
    // first 29 result chunks. Their JSON column is now the result chunk's own,
    // taken at capacity 0 (payload 112 + null bitmap 8 + offsets 64 x 8 + data
    // 1152 or 1408: 1784 or 2040 B) rather than written into the Sort's
    // capacity-32 chunk (payload 112 + 4 + 264 + 1408: 1788 B). 12 of those
    // 29 chunks are +252 and 17 are -4: +2956. The outer Sort then ends at
    // the native run's 112000 B.
    // #229 r4, design A and RANGE, re-derived, unchanged (a run agrees): the
    // read hold is the plain window's (this route held its reads since
    // eeb096888f), the barrier waits on no read (the reads ended before the
    // first output page), no read keeps a result chunk and no Next fills a
    // page ahead.
    // 180472 with TiForth #203 and #264: 224 B less, not traced to a block.
    // The bytes a thread charges ahead since #264 are not in it, as
    // `shuffle_run` records the grants; with them the peak was 189271.
    // The native run's peak for the same statement (switch off), and the
    // routed/native ratio, for the #229 memory comparison (not asserted).
    println!(
        "PEAK_RATIO partition_window_route_at_one_task routed={} native={} ratio={:.3}",
        route.peak,
        native.peak,
        route.peak as f64 / native.peak as f64
    );
    assert_eq!(route.peak, 180472);
}

/// One run of a plain window route's statement, or of the same statement
/// with the switch off (`routed` false), its pipelined window set: its
/// rows, chunks and events, the statement-memory peak, the statement
/// tracker's children (label, peak) and the route's kept reads.
#[cfg(feature = "tiforth")]
struct WindowPeakRun {
    rows: Vec<String>,
    chunks: Vec<usize>,
    events: Vec<String>,
    window: i64,
    reader: i64,
    trackers: Vec<(i64, i64)>,
    peak: i64,
    kept: crate::driver::kept_read_probe::KeptReads,
}

#[cfg(feature = "tiforth")]
fn window_peak_run(
    fixture: &Fixture,
    sql: &str,
    pipelined: bool,
    routed: bool,
    on_writer: bool,
) -> WindowPeakRun {
    use tidb_planner_core_operator_physicalop::PhysicalPlan;
    fn window_in(plan: &PhysicalPlan) -> Option<&PhysicalPlan> {
        match plan {
            PhysicalPlan::Window(_) => Some(plan),
            other => other.children().iter().find_map(window_in),
        }
    }
    fixture.session.set_tiforth_enabled(routed);
    crate::driver::run_steps_off_writer(false);
    // Every queued step on this (the writer's) thread, or the default pool
    // and lanes (`window_route_without_passthrough_peaks`).
    crate::driver::run_steps_on_writer(on_writer);
    let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"],
                                  "chunk_rows":NOPASS_PAGE_ROWS}));
    use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
    let mut env = ctx.optimizer_cost_env().clone();
    // A window takes one worker: no Shuffle above the reader.
    env.session.shuffle_options.window_concurrency = 1;
    let ctx = ctx
        .with_optimizer_cost_env(env)
        .with_pipelined_window_exec(pipelined);
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("not a SELECT: {sql}")
    };
    let mut physical =
        crate::driver::optimize_query_stmt(&query, &fixture.catalog, "test", &ctx).unwrap();
    let (window, reader) = {
        let window_plan = window_in(&physical).expect("a Window");
        // The plain window: directly over its reader (no Sort to replace).
        let [reader @ PhysicalPlan::TableReader(_)] = window_plan.children() else {
            panic!("the Window's one child, its TableReader: {sql}")
        };
        (i64::from(window_plan.id()), i64::from(reader.id()))
    };
    let memory = ctx.statement_memory();
    // Recorded, each grant is charged alone: the peak holds none of the
    // bytes a thread charges ahead (`tidb-tiforth-statement`, `Lane`).
    tidb_tiforth_statement::host_parity_record_grants(&memory);
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    crate::driver::kept_read_probe::start();
    let mut rs = crate::driver::open_query_meta_stmt_with_physical(
        &query,
        Some(&mut physical),
        &fixture.catalog,
        "test",
        &ctx,
    )
    .unwrap();
    let types: Vec<_> = rs.columns().iter().map(|(_, ty)| ty.clone()).collect();
    let mut batch = rs.new_chunk();
    let (mut rows, mut chunks) = (vec![], vec![]);
    loop {
        rs.next(&mut batch).unwrap();
        if batch.num_rows() == 0 {
            break;
        }
        chunks.push(batch.num_rows());
        rows.extend((0..batch.num_rows()).map(|idx| {
            let row = Value::Array(
                batch
                    .get_row(idx)
                    .get_datum_row(&types)
                    .iter()
                    .map(super::cell)
                    .collect(),
            );
            format!("{row:?}")
        }));
    }
    let trackers = memory
        .stmt_tracker()
        .get_children_for_test()
        .iter()
        .map(|tracker| (tracker.label(), tracker.max_consumed()))
        .collect();
    let peak = memory.stmt_tracker().max_consumed();
    rs.finish().unwrap();
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    let kept = crate::driver::kept_read_probe::take();
    let _ = tidb_tiforth_statement::host_parity_take_grants(&memory);
    memory.finish_statement();
    WindowPeakRun {
        rows,
        chunks,
        events,
        window,
        reader,
        trackers,
        peak,
        kept,
    }
}

#[cfg(feature = "tiforth")]
const NOPASS_PAGE_ROWS: usize = 1024;

// The window reads g (PARTITION BY) and id (ORDER BY), the reader's only
// columns: `WindowBinding::without_passthrough` returns None (every input
// column is read), so the route runs on the whole-input binding, its
// `sent` None.
#[cfg(feature = "tiforth")]
const NOPASS_SQL: &str =
    "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM nw ORDER BY g, id";

// (case, pipelined window, the routed statement's peak with every step on
// the writer, what a pool thread's TiForth step can add to it when the
// steps run on the pool), derived in
// `window_route_without_passthrough_peaks`.
#[cfg(feature = "tiforth")]
const NOPASS_PEAKS: [(&str, bool, i64, &[i64]); 2] = [
    ("pipelined", true, 229618, &[0, 176, 176 + 8192]),
    (
        "whole_partition",
        false,
        265938,
        &[0, 176, 8192, 176 + 8192],
    ),
];

// A plain window route whose window reads every reader column (no
// passthrough) charges each read it keeps, whole, at WINDOW_KEPT_READ
// (0x4914) from the read until the Next that returns its result chunk
// (`Source::read_kept`, #229 design A): every unreturned read, not only the
// reader's latest. Pinned by the statement's peak in two modes, with the
// native run's peak beside it.
//
// Table `nw`: 9216 rows in (g, id) order, three partitions (g = 0, 1, 2) of
// 3072 rows, read in 1024-row chunks: nine full pages, three per
// partition, each partition ending on a page end, then the read that ends
// the input (the eof read, page 10).
//
// R, one read's bytes (`Chunk::memory_usage`): two BIGINT columns of 1024
// rows, each 112 + 128 null bitmap + 8192 data + 8 elem_buf = 8440:
// R = 16880. The eof read's chunk is a fresh 1024-row chunk of the same
// columns: E = R. rn, a filled result chunk's window column (grown from
// capacity 0 to 1024 rows by Go append, the pool test's 1184-row column):
// 112 + 128 + 9472 + 8 = 9720.
//
// At each read the route takes a new chunk on the reader's tracker (+R),
// reads into it, refunds the tracker (-R) and then charges the read at
// WINDOW_KEPT_READ (+R): the read is never counted twice (charged first, it
// was, by R at the peak; ablation k). The read k+1 that lets page k go (the
// read-after barrier) runs inside the take for page k, while read k is
// unreturned; no read runs further (the sink takes no page while rows are
// queued), TiForth's ROW_NUMBER emitting a page's rows once it read the
// page. So each kept read is charged R, and the reader-chunk tracker (the
// Window's label) holds R only while a read is in flight.
//
// pipelined (PipelinedWindowExec; ROW_NUMBER's frame ROWS CURRENT ROW ..
// CURRENT ROW, `FetchRule::Rows`, T(k) = k+1): no Next fills a page ahead.
// At read k+1, inside Next k: KEPT r_k + r_{k+1} = 2R = 33760
// (kept_read_charge_max).
//
// whole_partition (WindowExec, `FetchRule::Partitions`): Next 1 fetches
// through page 4 (row 3072, the start of g = 1, ends partition 0): it
// takes page 1 (reads 1, 2), returns it (r1 released), fills page 2
// (read 3) and page 3 (read 4): it learns where partition 0 ends only at
// read 4. When page 3's result chunk is filled, right after read 4: KEPT
// r2 + r3 + r4 = 3R = 50640 (kept_read_charge_max) and the window columns
// of pages 2 and 3 at WINDOW_LOOK_AHEAD, 2rn = 19440, held until Nexts 2 and
// 3 return them. The same in Next 4 (reads 6, 7); Next 7 stays lower, its
// read 10 being the eof read, which releases the reader's response.
//
// The rest of the peak is what no read-time rule touches, the same at both
// moments: the TableReader's one response of all 9216 rows, on its tracker
// as native's, 153794 from the first read to the eof read; and TiForth's
// pages bound on the statement (`bind_page`), 42064: two converted input
// pages, 2 x 16384 (the read's, and the page before's, alive one read
// longer under the read-after barrier), ROW_NUMBER's output buffer 8192,
// the driver state 1000, the output queue 96 and the input ids 8.
// pipelined = 153794 + 2R + 42064 = 229618 (at read k+1 in Next k; also
// just before, while read k+1's page converts: tracker R, KEPT r_k only);
// whole_partition = 153794 + 3R + 2rn + 42064 = 265938.
// Runs printing every statement holder at the peak (temporary
// instrumentation, 2026-12-23, #refine:#229 msgs 6e6e389c, c37a7fc3)
// attributed every byte to these holders, at these moments.
// Charged before the refund (ablation k), the read in flight counted twice:
// pipelined 229618 + R = 246498; whole_partition's read-4 instant
// 3R + R + rn = 77240 over the rest, above the fill (3R + 2rn): 273098,
// so the refund-first order lowers it by R - rn = 7160 only.
//
// Those pins hold with every queued step on the writer
// (`run_steps_on_writer`). With the steps on the pool (the default), a pool
// thread runs TiForth's step for the next page while the writer is inside
// the peak moment, and what that step holds then adds to the peak. Only
// one step: the route runs one BP task (Serial) and the driver gives a
// task its next step only after the last returned. Page k+1 reaches it
// only once read k+1 returned (after `read_kept`'s KEPT charge), and step
// k is done then: it asked for read k+1 only after the sink took page k.
// Step k+1 parks at the sink (no page is accepted while the writer is not
// waiting), so it asks for no read and no step follows until the writer's
// next take. Its grants, in code order: the retained page's descriptor
// (0x5709, 176, `Pages::append`, before `progress`), the page's ROW_NUMBER
// values (0x5701, 8192, staged from that page), then the descriptor's
// release (the page retires before its output goes out): it holds 0, 176,
// 8368, then 8192. Nothing else: ids and stream state are bound at open,
// the page ring at page 1, no start bits (partitions end on page ends), no
// validity (NOT NULL), no delivery charge (a quiet outlet: no route trace,
// not a host-parity subject). It frees nothing it did not grant, so the pin
// is a floor. pipelined: the step starts after the moment opens (KEPT
// r_{k+1}) and the writer only releases until it closes, so the step adds
// its running max: 0, 176 or 8368. whole_partition: the step for page 4
// (7) is handed off when page 3's take returns, before the writer writes
// page 3 and charges its look-ahead, so it may be past its release by
// then: 8192 too (not seen in 76 runs, not excluded by the code).
// (20 runs each: on the writer 20/20 the pins; default pipelined 229618
// x14, 229794 x5, 237986 x1, whole_partition 265938 x19, 274306 x1.)
// These bounds hold for this fixture only: one response for the whole
// read (the reader's tracker constant), partitions on page ends, one
// partition key, one task and one range.
//
// Charging only the reader's latest read (ablation j, A's charge
// reverted): nothing at WINDOW_KEPT_READ (kept_read_charge_max 0), the
// tracker holds the latest read; both peaks drop.
//
// The native window holds its fetches in its result chunks too, but
// charges none of them (tidb-executor-windows `fetch_child`): its tracked
// peak is the reader's. So the tracked routed/native ratio (1.493 and
// 1.729 here) is not TiForth's 1.5x memory line, and is printed, not
// asserted: the exact pins are the stricter check. Measured real memory
// after the statement opens (2026-12-23; temporary instrumentation, not
// committed: an exact counting wrapper of the global allocator and
// TiForth's direct jemalloc calls, and jemalloc `stats.allocated` sampled
// every ~0.45 ms with thread caches off): routed/native exact heap 1.092
// (pipelined) and 0.886 (whole_partition), jemalloc 1.043 and 0.949.
// Native's window really holds 320K and 419K there, against its 153794
// tracked.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the window route switch set"]
fn window_route_without_passthrough_peaks() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    // Preconditions of the pool-step bounds: a quiet outlet (no delivery
    // charge after the step's release).
    assert_ne!(
        env::var("TIFORTH_EXPERIMENT_SQL_ROUTE_TRACE").as_deref(),
        Ok("on"),
        "precondition: TIFORTH_EXPERIMENT_SQL_ROUTE_TRACE=on charges the outlet's delivery"
    );
    assert!(
        crate::driver::route_runs_untraced(),
        "precondition: under a host parity subject the outlet is traced and charges its delivery"
    );
    let mut fixture = Fixture::new();
    let partition = 3 * NOPASS_PAGE_ROWS;
    let rows = (0..3 * partition).map(|i| format!("({},{i})", i / partition));
    fixture.setup(&json!({"id":"meters/window-nopass-peak","setup":[
        "CREATE TABLE nw (g BIGINT NOT NULL, id BIGINT NOT NULL, PRIMARY KEY (g, id) CLUSTERED)",
        insert("nw", rows)]}));
    // Every number first, then the checks: one run gives them all.
    let runs: Vec<_> = NOPASS_PEAKS
        .iter()
        .map(|&(case, pipelined, pin, pool_steps)| {
            let routed = window_peak_run(&fixture, NOPASS_SQL, pipelined, true, true);
            let native = window_peak_run(&fixture, NOPASS_SQL, pipelined, false, true);
            let pooled = window_peak_run(&fixture, NOPASS_SQL, pipelined, true, false);
            let ratio = routed.peak as f64 / native.peak as f64;
            let reads: Vec<(usize, usize)> = routed
                .kept
                .reads
                .iter()
                .map(|read| (read.charged, read.read_bytes))
                .collect();
            println!(
                "NOPASS_PEAK case={case} routed={} native={} ratio={ratio:.3} kept_read_charge_max={} pooled={}",
                routed.peak, native.peak, routed.kept.max_live, pooled.peak
            );
            println!(
                "NOPASS_DETAIL case={case} window={} reader={} kept_reads(charged,read_bytes)={reads:?} routed_trackers={:?} native_trackers={:?}",
                routed.window, routed.reader, routed.trackers, native.trackers
            );
            (case, pin, pool_steps, routed, native, pooled)
        })
        .collect();
    fixture.session.set_tiforth_enabled(true);
    crate::driver::run_steps_on_writer(false);
    for (case, _, _, on_writer, native, pooled) in &runs {
        for routed in [on_writer, pooled] {
            // The plain window route opened as the Window (planned directly
            // over its TableReader, `window_peak_run`), not the partition
            // window; the switch-off run opened none.
            let plan = format!("open_plan {} ", routed.window);
            assert_eq!(
                routed
                    .events
                    .iter()
                    .filter(|event| event.starts_with(&plan) && event.contains("::SqlPush"))
                    .count(),
                1,
                "{case}: {:#?}",
                routed.events
            );
            assert!(
                !routed
                    .events
                    .iter()
                    .any(|event| event.starts_with("TiForth SQL Partition Window open ")),
                "{case}: {:#?}",
                routed.events
            );
            // No passthrough: each of the nine reads was kept by a window
            // without passthrough columns (`read_kept`'s `passthrough` None).
            assert_eq!(routed.kept.reads.len(), 9, "{case}: {:?}", routed.kept);
            assert!(
                routed.kept.reads.iter().all(|read| !read.passthrough),
                "{case}: {:?}",
                routed.kept
            );
            assert_eq!(routed.kept.live, 0, "{case}: {:?}", routed.kept);
            assert_eq!(routed.rows.len(), 9 * NOPASS_PAGE_ROWS, "{case}");
            assert_eq!(routed.rows, native.rows, "{case}");
            assert_eq!(routed.chunks, vec![NOPASS_PAGE_ROWS; 9], "{case}");
        }
        assert!(
            !native
                .events
                .iter()
                .any(|event| event.starts_with("open_plan ") && event.contains("::SqlPush")),
            "{case}: {:#?}",
            native.events
        );
        assert!(native.kept.reads.is_empty(), "{case}: {:?}", native.kept);
        assert_eq!(native.chunks, on_writer.chunks, "{case}");
    }
    // Both modes checked before any assert, so a failing run shows each.
    let checks: Vec<_> = runs
        .iter()
        .map(|(case, pin, pool_steps, on_writer, _, pooled)| {
            let exact = on_writer.peak == *pin;
            let pool_step = pool_steps.iter().any(|step| pooled.peak == pin + step);
            println!(
                "NOPASS_CHECK case={case} on_writer={} ok={exact} pooled={} ok={pool_step}",
                on_writer.peak, pooled.peak
            );
            (
                case,
                *pin,
                *pool_steps,
                on_writer.peak,
                exact,
                pooled.peak,
                pool_step,
            )
        })
        .collect();
    for (case, pin, pool_steps, on_writer, exact, pooled, pool_step) in checks {
        assert!(exact, "{case}: peak {on_writer}, not {pin}");
        assert!(
            pool_step,
            "{case}: pooled peak {pooled} is not {pin} + one of {pool_steps:?}"
        );
    }
}

// The Shuffle and its window workers stay native across frame and spill
// settings. StreamAgg at a worker root still has its independent grant.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the window and stream agg route switches set"]
fn shuffle_window_and_stream_agg_worker_roots() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let fixture = shuffle_window_fixture("meters/shuffle-window-declines");
    for (name, sql, ordered, spill) in [
        ("rank", "SELECT g, ord, RANK() OVER (PARTITION BY g ORDER BY ord) AS r FROM pw ORDER BY ord, g", true, false),
        ("no_outer_sort", "SELECT g, ord, JSON_ARRAYAGG(v) OVER (PARTITION BY g ORDER BY ord ROWS BETWEEN 1 FOLLOWING AND 2 FOLLOWING) AS j FROM pw", false, false),
        ("spill_enabled", SHUFFLE_WINDOW_SQL, true, true),
    ] {
        let declined = shuffle_run(&fixture, sql, (4, 1), None, spill);
        let native = shuffle_run(&fixture, sql, (4, 1), None, true);
        for run in [&declined, &native] {
            assert_eq!(run.concurrency, 4, "{name}");
            assert_eq!(run.opened("open ", "::ShuffleExec"), 1, "{name}: {:#?}", run.events);
            assert_eq!(run.opened("open_plan ", "::SqlPush"), 0, "{name}: {:#?}", run.events);
            assert_eq!(run.opened("TiForth SQL Push group", ""), 0, "{name}: {:#?}", run.events);
        }
        let (mut rows, mut expected) = (declined.rows.clone(), native.rows.clone());
        if !ordered {
            rows.sort();
            expected.sort();
        }
        assert_eq!(rows.len(), 1000, "{name}");
        assert_eq!(rows, expected, "{name}");
    }
    // Each worker opens its own StreamAgg. Compare with the serial native result.
    let mut fixture = Fixture::new();
    let rows = (0..2000).map(|i| format!("({i},{},{})", i % 37, i * 7 % 1000));
    fixture.setup(&json!({"id":"meters/shuffle-stream-agg-ordered","setup":[
        "CREATE TABLE p (id BIGINT NULL, k BIGINT NULL, v BIGINT NULL)", insert("p", rows)]}));
    let sql =
        "SELECT /*+ STREAM_AGG() */ k, COUNT(v), SUM(v) FROM p GROUP BY k ORDER BY COUNT(v), k";
    let declined = shuffle_run(&fixture, sql, (1, 4), None, false);
    assert_eq!(declined.concurrency, 4);
    assert_eq!(
        declined.opened("open ", "::ShuffleExec"),
        1,
        "{:#?}",
        declined.events
    );
    assert_eq!(
        declined.opened("open ", "::StreamAggExec"),
        0,
        "{:#?}",
        declined.events
    );
    assert_eq!(
        declined.opened("open ", "::SqlCountExec"),
        4,
        "one route per worker: {:#?}",
        declined.events
    );
    let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "spill":true}));
    let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
    collect_query(
        sql,
        &fixture,
        &ctx,
        false,
        &mut fields,
        &mut rows,
        &mut chunks,
    )
    .unwrap();
    ctx.statement_memory().finish_statement();
    let serial: Vec<String> = rows.iter().map(|row| format!("{row:?}")).collect();
    assert_eq!(serial.len(), 37);
    assert_eq!(declined.rows, serial);
}

// Test both the planned width and the planner's NDV cap, simulated by
// lowering the concurrency in the physical plan.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the window route switch set"]
fn shuffle_windows_stay_native() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let fixture = shuffle_window_fixture("meters/shuffle-window-native");
    for (window, cap) in [(2, None), (4, None), (5, None), (5, Some(2)), (5, Some(3))] {
        let enabled = shuffle_run(&fixture, SHUFFLE_WINDOW_SQL, (window, 1), cap, false);
        let native = shuffle_run(&fixture, SHUFFLE_WINDOW_SQL, (window, 1), cap, true);
        let width = cap.unwrap_or(window);
        let at = format!("window concurrency {window}, planned width {width}");
        for run in [&enabled, &native] {
            assert_eq!(run.concurrency, width, "{at}");
            let id = run.shuffle.expect("planned Shuffle");
            let info = run.shuffle_info.as_deref().unwrap_or_default();
            assert!(
                info.contains(&format!("ShuffleConcurrency:{width}")),
                "{at}: {info}"
            );
            assert_eq!(run.act_rows, (1000, 1000), "{at}");
            assert!(run.trackers.iter().all(|(label, _)| *label != id), "{at}");
            assert_eq!(
                run.opened("open ", "::ShuffleExec"),
                1,
                "{at}: {:#?}",
                run.events
            );
            assert_eq!(
                run.opened("open_plan ", "::SqlPush"),
                0,
                "{at}: {:#?}",
                run.events
            );
            assert_eq!(
                run.opened("TiForth SQL Push group", ""),
                0,
                "{at}: {:#?}",
                run.events
            );
        }
        assert_eq!(enabled.rows.len(), 1000, "{at}");
        assert_eq!(enabled.rows, native.rows, "{at}");
        assert_eq!(enabled.l2, native.l2, "{at}");
        assert_eq!(enabled.l3, native.l3, "{at}");
    }
    // Window concurrency 1 plans no Shuffle: the serial route is unaffected.
    let serial = shuffle_run(&fixture, SHUFFLE_WINDOW_SQL, (1, 1), None, false);
    assert_eq!(
        serial.opened("open_plan ", "::SqlPush"),
        1,
        "{:#?}",
        serial.events
    );
}

// The old driver's executor units for the same statements (fork 32a8f51c;
// its rows, chunks and whole RUv2 detail were the same too). Its window with
// a LIMIT read 96 or 64 rows by run: its producer could read ahead on the
// pool before the writer released a page; the runner reads 64.
#[cfg(feature = "tiforth")]
const PUSH_UNITS: &str = r#"{
  "selection": {"ProjectionExec": 350, "SelectionExec": 1070, "TableReaderExecutor": 1000},
  "limit": {"ProjectionExec": 50, "SelectionExec": 138, "TableReaderExecutor": 128},
  "mapped": {"ProjectionExec": 420, "SelectionExec": 1070, "TableReaderExecutor": 1000},
  "mapped_limit": {"ProjectionExec": 60, "SelectionExec": 138, "TableReaderExecutor": 128}
}"#;
#[cfg(feature = "tiforth")]
const WINDOW_UNITS: &str = r#"{
  "row_number": {"TableReaderExecutor": 1000, "WindowExec": 2000},
  "json_arrayagg": {"ProjectionExec": 7000, "TableReaderExecutor": 1000, "WindowExec": 2000},
  "under_limit": {}
}"#;
// The native window's reads under the LIMIT (TiForth off). A TiForth run
// read 64 or 96 before #229 r4 (whether its producer read one more page
// before the writer's last take); since the read-after barrier it reads 96,
// as native: its second Next returns once the third read ran. #229 design A
// (re-derived, unchanged): ROW_NUMBER's frame under the pipelined window,
// ROWS CURRENT ROW .. CURRENT ROW, needs the page after each returned page
// and no more (`NativeFetches::target`), so no Next takes a page ahead.
#[cfg(feature = "tiforth")]
const NATIVE_UNDER_LIMIT_READS: u64 = 96;

// HashJoin's native reads go through the same `Source::read`, which counts
// them toward no executor's Next, wherever the read step runs. Since B2 PR4
// the join charges its own reads to its Next as the native join does (V1:
// every build and probe row; V2: every build row and the probe's first
// chunk; `SqlHashJoin::next`), so its units equal native's, V1 and V2.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the hash join route switch set"]
fn hashjoin_route_units() {
    let mut fixture = Fixture::new();
    let lhs = (0..1000).map(|i| format!("({i},{})", (i * 7) % 211 - 100));
    let rhs = (0..700).map(|i| format!("({i},{})", (i * 11) % 197 - 90));
    fixture.setup(&json!({"id":"meters/hashjoin-units","setup":[
        "CREATE TABLE lhs (id BIGINT NOT NULL PRIMARY KEY, k BIGINT NULL)",
        "CREATE TABLE rhs (id BIGINT NOT NULL PRIMARY KEY, k BIGINT NULL)",
        insert("lhs", lhs), insert("rhs", rhs)]}));
    let cases = route_units(
        &fixture,
        "::SqlHashJoin",
        &[("reordered", HASHJOIN_REORDERED), ("direct", JOINED)],
        &[],
        json!({}),
    );
    if let Ok(path) = env::var("TIFORTH_UNIT_HASHJOIN_UNITS") {
        fs::write(path, serde_json::to_vec_pretty(&cases).unwrap()).unwrap();
    }
    // The same units as the native join, V2 (the fixture's) and V1.
    for (name, sql) in [("reordered", HASHJOIN_REORDERED), ("direct", JOINED)] {
        let native = one_join_units(&fixture, sql, true, true);
        assert_eq!(
            cases[name]["executor_l2"], native,
            "{name}: route V2 against native"
        );
        let route = one_join_units(&fixture, sql, false, false);
        let native = one_join_units(&fixture, sql, false, true);
        assert_eq!(route, native, "{name}: route V1 against native");
    }
    let expected: Value = serde_json::from_str(HASHJOIN_UNITS).unwrap();
    for (name, units) in expected.as_object().unwrap() {
        assert_eq!(&cases[name]["executor_l2"], units, "{name}");
    }
}

#[cfg(feature = "tiforth")]
const HASHJOIN_REORDERED: &str = "SELECT /*+ HASH_JOIN(l,r) */ r.id AS rid, l.k AS lk, l.id AS lid, r.k AS rk FROM lhs l JOIN rhs r ON l.k = r.k";

/// `route_units`' statement at one join worker, V2 or V1, on the route or
/// (`native`) on the native join: its executor units.
#[cfg(feature = "tiforth")]
fn one_join_units(fixture: &Fixture, sql: &str, v2: bool, native: bool) -> Value {
    let metrics = Arc::new(RUV2Metrics::new());
    let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"]}));
    use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
    let mut env = ctx.optimizer_cost_env().clone();
    env.session.hash_join_concurrency = 1.0;
    env.session.use_hash_join_v2 = v2;
    let ctx = ctx
        .with_optimizer_cost_env(env)
        .with_ruv2_metrics(Some(metrics.clone()));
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
    ctx.statement_memory().finish_statement();
    assert!(outcome.is_ok(), "{sql}: {:?}", outcome.err());
    let routed = events
        .iter()
        .any(|event| event.starts_with("open_plan ") && event.ends_with("::SqlHashJoin"));
    assert_eq!(routed, !native, "{sql}: {events:?}");
    executor_units(&metrics, "l2")
}

/// One HashJoin statement of the B2 PR4 route tests: on the route or
/// (`native`) on the native join, at join concurrency `workers`, V2 or V1.
#[cfg(feature = "tiforth")]
struct Joined {
    rows: Vec<Value>,
    chunks: Vec<usize>,
    events: Vec<String>,
    units: Value,
    error: Option<u16>,
    peak: i64,
    disk_peak: i64,
}

#[cfg(feature = "tiforth")]
impl Joined {
    fn routed(&self) -> bool {
        self.events
            .iter()
            .any(|event| event.starts_with("open_plan ") && event.ends_with("::SqlHashJoin"))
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

    fn sorted_rows(&self) -> Vec<Value> {
        let mut rows = self.rows.clone();
        rows.sort_by_cached_key(Value::to_string);
        rows
    }
}

#[cfg(feature = "tiforth")]
const JOINED: &str = "SELECT /*+ HASH_JOIN(l,r) */ * FROM lhs l JOIN rhs r ON l.k = r.k";
#[cfg(feature = "tiforth")]
const JOINED_MAX_CHUNK: usize = 1024;

#[cfg(feature = "tiforth")]
fn joined(
    fixture: &Fixture,
    workers: usize,
    v2: bool,
    quota: i64,
    oom: tidb_vardef::OomAction,
    native: bool,
) -> Joined {
    let (ctx, metrics) = joined_ctx(fixture, workers, v2, quota, oom);
    let memory = ctx.statement_memory();
    let _native = native.then(|| crate::driver::begin_native_fixture(&fixture.session));
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
    let outcome = collect_query(
        JOINED,
        fixture,
        &ctx,
        false,
        &mut fields,
        &mut rows,
        &mut chunks,
    );
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    let peak = memory.stmt_tracker().max_consumed();
    let disk_peak = memory.stmt_disk_tracker().max_consumed();
    memory.finish_statement();
    let joined = Joined {
        rows,
        chunks,
        events,
        units: executor_units(&metrics, "l2"),
        error: outcome.err().map(|error| error.to_mysql_error().code),
        peak,
        disk_peak,
    };
    assert_eq!(joined.routed(), !native, "{:#?}", joined.events);
    joined
}

/// `JOINED`'s statement at join concurrency `workers`, V2 or V1, metered.
#[cfg(feature = "tiforth")]
fn joined_ctx(
    fixture: &Fixture,
    workers: usize,
    v2: bool,
    quota: i64,
    oom: tidb_vardef::OomAction,
) -> (crate::StmtContext, Arc<RUV2Metrics>) {
    let metrics = Arc::new(RUV2Metrics::new());
    // Temporary storage on, as TiDB's default: the route binds its spill.
    fixture.session.configure(quota, oom, false);
    let spec = json!({"spill":true, "chunk_rows":32, "max_chunk_rows":JOINED_MAX_CHUNK});
    let ctx = super::statement(&fixture.store, &spec, fixture.session.statement(), false);
    use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
    let mut env = ctx.optimizer_cost_env().clone();
    env.session.hash_join_concurrency = workers as f64;
    env.session.use_hash_join_v2 = v2;
    let ctx = ctx
        .with_optimizer_cost_env(env)
        .with_ruv2_metrics(Some(metrics.clone()));
    (ctx, metrics)
}

/// With its own temporary storage. `dense`: `lhs` and `rhs` (24000 rows
/// each) with the same unique keys, so every probe row finds exactly one
/// build row. Otherwise probe `lhs` (24000 rows) against a unique build
/// `rhs` (6000 rows): about half the probe rows find their one build row,
/// some probe keys are NULL.
#[cfg(feature = "tiforth")]
fn joined_fixture(id: &str, dense: bool) -> (Fixture, tempfile::TempDir) {
    let mut setup = vec![];
    for part in 0..24 {
        let rows = (part * 1000..(part + 1) * 1000).map(|i: i64| match dense {
            true => format!("({i},{})", (i * 7919) % 24000),
            false if i % 101 == 0 => format!("({i},NULL)"),
            false => format!("({i},{})", (i * 7919) % 12011),
        });
        setup.push(json!(insert("lhs", rows)));
    }
    for part in 0..if dense { 24 } else { 6 } {
        let rows = (part * 1000..(part + 1) * 1000).map(|i: i64| match dense {
            true => format!("({i},{})", (i * 13) % 24000),
            false => format!("({i},{})", 2 * i),
        });
        setup.push(json!(insert("rhs", rows)));
    }
    joined_tables(id, setup)
}

/// `lhs` and `rhs` filled by `inserts`, with their own temporary storage.
#[cfg(feature = "tiforth")]
fn joined_tables(id: &str, inserts: Vec<Value>) -> (Fixture, tempfile::TempDir) {
    use tidb_spill_storage::{SpillEncryptionMethod, SpillStorage, SpillStorageSpec};
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new();
    fixture.session.set_spill_storage(Arc::new(
        SpillStorage::open(SpillStorageSpec {
            path: dir.path().into(),
            quota_bytes: -1,
            encryption: SpillEncryptionMethod::Plaintext,
        })
        .unwrap(),
    ));
    let mut setup = vec![
        json!("CREATE TABLE lhs (id BIGINT NOT NULL PRIMARY KEY, k BIGINT NULL)"),
        json!("CREATE TABLE rhs (id BIGINT NOT NULL PRIMARY KEY, k BIGINT NULL)"),
    ];
    setup.extend(inserts);
    fixture.setup(&json!({"id": id, "setup": setup}));
    (fixture, dir)
}

/// Duplicate build keys: probe `lhs` (24000 rows, keys 0..4000, some NULL)
/// against `rhs` (3000 rows, keys 0..1000 three times each): a quarter of
/// the probe rows find three build rows each.
#[cfg(feature = "tiforth")]
fn joined_duplicate_keys_fixture(id: &str) -> (Fixture, tempfile::TempDir) {
    let mut setup = vec![];
    for part in 0..24 {
        let rows = (part * 1000..(part + 1) * 1000).map(|i: i64| match i % 101 {
            0 => format!("({i},NULL)"),
            _ => format!("({i},{})", (i * 7919) % 4000),
        });
        setup.push(json!(insert("lhs", rows)));
    }
    for part in 0..3 {
        let rows =
            (part * 1000..(part + 1) * 1000).map(|i: i64| format!("({i},{})", (i * 7) % 1000));
        setup.push(json!(insert("rhs", rows)));
    }
    joined_tables(id, setup)
}

/// The tidb-hashjoin replay's input (`input.json`: `lhs` 97 rows, `rhs`
/// 113 rows, ids from 1, keys -6..6 and NULL): every build key repeats.
#[cfg(feature = "tiforth")]
fn joined_replay_fixture(id: &str) -> (Fixture, tempfile::TempDir) {
    const LHS: [Option<i64>; 97] = [
        Some(-1),
        Some(4),
        Some(-4),
        Some(1),
        Some(6),
        Some(-2),
        Some(3),
        Some(-5),
        None,
        Some(5),
        Some(-3),
        Some(2),
        Some(-6),
        Some(-1),
        Some(4),
        Some(-4),
        Some(1),
        None,
        Some(-2),
        Some(3),
        Some(-5),
        Some(0),
        Some(5),
        Some(-3),
        Some(2),
        Some(-6),
        None,
        Some(4),
        Some(-4),
        Some(1),
        Some(6),
        Some(-2),
        Some(3),
        Some(-5),
        Some(0),
        None,
        Some(-3),
        Some(2),
        Some(-6),
        Some(-1),
        Some(4),
        Some(-4),
        Some(1),
        Some(6),
        None,
        Some(3),
        Some(-5),
        Some(0),
        Some(5),
        Some(-3),
        Some(2),
        Some(-6),
        Some(-1),
        None,
        Some(-4),
        Some(1),
        Some(6),
        Some(-2),
        Some(3),
        Some(-5),
        Some(0),
        Some(5),
        None,
        Some(2),
        Some(-6),
        Some(-1),
        Some(4),
        Some(-4),
        Some(1),
        Some(6),
        Some(-2),
        None,
        Some(-5),
        Some(0),
        Some(5),
        Some(-3),
        Some(2),
        Some(-6),
        Some(-1),
        Some(4),
        None,
        Some(1),
        Some(6),
        Some(-2),
        Some(3),
        Some(-5),
        Some(0),
        Some(5),
        Some(-3),
        None,
        Some(-6),
        Some(-1),
        Some(4),
        Some(-4),
        Some(1),
        Some(6),
        Some(-2),
    ];
    const RHS: [Option<i64>; 113] = [
        Some(1),
        Some(-5),
        Some(2),
        Some(-4),
        Some(3),
        Some(-3),
        Some(4),
        Some(-2),
        Some(5),
        Some(-1),
        None,
        Some(0),
        Some(-6),
        Some(1),
        Some(-5),
        Some(2),
        Some(-4),
        Some(3),
        Some(-3),
        Some(4),
        Some(-2),
        None,
        Some(-1),
        Some(6),
        Some(0),
        Some(-6),
        Some(1),
        Some(-5),
        Some(2),
        Some(-4),
        Some(3),
        Some(-3),
        None,
        Some(-2),
        Some(5),
        Some(-1),
        Some(6),
        Some(0),
        Some(-6),
        Some(1),
        Some(-5),
        Some(2),
        Some(-4),
        None,
        Some(-3),
        Some(4),
        Some(-2),
        Some(5),
        Some(-1),
        Some(6),
        Some(0),
        Some(-6),
        Some(1),
        Some(-5),
        None,
        Some(-4),
        Some(3),
        Some(-3),
        Some(4),
        Some(-2),
        Some(5),
        Some(-1),
        Some(6),
        Some(0),
        Some(-6),
        None,
        Some(-5),
        Some(2),
        Some(-4),
        Some(3),
        Some(-3),
        Some(4),
        Some(-2),
        Some(5),
        Some(-1),
        Some(6),
        None,
        Some(-6),
        Some(1),
        Some(-5),
        Some(2),
        Some(-4),
        Some(3),
        Some(-3),
        Some(4),
        Some(-2),
        Some(5),
        None,
        Some(6),
        Some(0),
        Some(-6),
        Some(1),
        Some(-5),
        Some(2),
        Some(-4),
        Some(3),
        Some(-3),
        Some(4),
        None,
        Some(5),
        Some(-1),
        Some(6),
        Some(0),
        Some(-6),
        Some(1),
        Some(-5),
        Some(2),
        Some(-4),
        Some(3),
        None,
        Some(4),
        Some(-2),
        Some(5),
    ];
    let rows = |keys: &[Option<i64>]| {
        keys.iter()
            .zip(1..)
            .map(|(k, i): (&Option<i64>, i64)| match k {
                Some(k) => format!("({i},{k})"),
                None => format!("({i},NULL)"),
            })
            .collect::<Vec<_>>()
    };
    joined_tables(
        id,
        vec![
            json!(insert("lhs", rows(&LHS).into_iter())),
            json!(insert("rhs", rows(&RHS).into_iter())),
        ],
    )
}

/// The side of `JOINED`'s output (`lhs`: columns 0..2, `rhs`: 2..4) whose
/// rows come contiguously in `rows`: V1's probe side, whose order the
/// output follows.
#[cfg(feature = "tiforth")]
fn probe_columns(rows: &[Value]) -> std::ops::Range<usize> {
    let contiguous = |side: std::ops::Range<usize>| {
        let key = |row: &Value| side.clone().map(|i| row[i].to_string()).collect::<Vec<_>>();
        let runs = 1 + rows
            .windows(2)
            .filter(|pair| key(&pair[0]) != key(&pair[1]))
            .count();
        let distinct = rows
            .iter()
            .map(|row| key(row))
            .collect::<std::collections::HashSet<_>>()
            .len();
        runs == distinct
    };
    match (contiguous(0..2), contiguous(2..4)) {
        (true, false) => 0..2,
        (false, true) => 2..4,
        // One to one (unique keys on both sides): every group is one row,
        // on either side.
        (true, true)
            if rows
                .iter()
                .map(|row| row[0].to_string())
                .collect::<std::collections::HashSet<_>>()
                .len()
                == rows.len() =>
        {
            0..2
        }
        sides => panic!("no single probe side {sides:?} in {} rows", rows.len()),
    }
}

/// The HashJoin V1 order criterion (#refine:#49 B2 PR4, ruling 3b281f53):
/// rows in probe-input order, probe row by probe row; the matches of one
/// probe row compared as a multiset. A probe row is identified by all the
/// probe side's output columns (`probe`); adjacent identical probe rows
/// merge into one group.
#[cfg(feature = "tiforth")]
fn probe_row_groups<'a>(
    rows: impl IntoIterator<Item = &'a Value>,
    probe: std::ops::Range<usize>,
) -> Vec<(Vec<Value>, Vec<String>)> {
    let mut groups: Vec<(Vec<Value>, Vec<String>)> = vec![];
    for row in rows {
        let key: Vec<Value> = probe.clone().map(|i| row[i].clone()).collect();
        match groups.last_mut() {
            Some((last, matches)) if *last == key => matches.push(row.to_string()),
            _ => groups.push((key, vec![row.to_string()])),
        }
    }
    for (_, matches) in &mut groups {
        matches.sort_unstable();
    }
    groups
}

/// `rows` without `removed` (as a multiset), in `rows`' order.
#[cfg(feature = "tiforth")]
fn without<'a>(rows: &'a [Value], removed: &[Value]) -> Vec<&'a Value> {
    let mut left = std::collections::HashMap::<String, usize>::new();
    for row in removed {
        *left.entry(row.to_string()).or_default() += 1;
    }
    rows.iter()
        .filter(|row| match left.get_mut(&row.to_string()) {
            Some(n) if *n > 0 => {
                *n -= 1;
                false
            }
            _ => true,
        })
        .collect()
}

/// V1 with duplicate build keys (ruling 3b281f53): the route's rows equal
/// native V1's probe row by probe row, at several probe tasks and at one.
/// Within one probe row the matches come in TiForth's kernel order, which
/// is not native V1's (its chain appends: build order); that holds at one
/// task too, so it predates PR4's ordered release (the kernel and the
/// route's build path are unchanged by PR4). Returns what it observed.
#[cfg(feature = "tiforth")]
fn v1_duplicate_build_keys(fixture: &Fixture) -> Vec<String> {
    use tidb_vardef::OomAction::Cancel;
    let tasks_line = "TiForth experimental SQL HashJoin tasks ";
    let mut observed = vec![];
    for workers in [4, 3, 1] {
        let native = joined(fixture, workers, false, NORMAL_QUOTA, Cancel, true);
        let route = joined(fixture, workers, false, NORMAL_QUOTA, Cancel, false);
        let at = format!("V1 duplicate build keys at {workers}");
        assert!(
            native.error.is_none() && route.error.is_none(),
            "{at}: {:?} {:?}",
            native.error,
            route.error
        );
        assert!(
            native.units.get("HashJoinV1Exec").is_some(),
            "{}",
            native.units
        );
        let probe = probe_columns(&native.rows);
        let groups = probe_row_groups(&native.rows, probe.clone());
        assert!(
            groups.iter().any(|(_, matches)| matches.len() > 1),
            "{at}: no probe row with several matches"
        );
        assert_eq!(route.sorted_rows(), native.sorted_rows(), "{at}");
        assert!(
            probe_row_groups(&route.rows, probe.clone()) == groups,
            "{at}: not native V1's rows probe row by probe row"
        );
        if workers > 1 {
            assert_eq!(
                route.field(tasks_line, "tasks"),
                Some(workers as u64),
                "{:#?}",
                route.events
            );
        }
        let first = route
            .rows
            .iter()
            .zip(&native.rows)
            .position(|(a, b)| a != b);
        if workers == 1 {
            // Expected, not a defect: at one task (no ordered release) the
            // route's row-by-row order already differs from native V1's,
            // inside probe rows only (checked above).
            assert_ne!(
                route.rows, native.rows,
                "{at}: the kernel's within-row order now equals native V1's"
            );
        }
        observed.push(format!("{at}: probe columns {probe:?}, {} rows in {} probe rows, exact order equal {}, first difference at {first:?}",
            route.rows.len(), groups.len(), first.is_none()));
    }
    observed
}

/// #refine:#49 B2 PR4: the HashJoin route at the native join's workers.
/// V1 (`tidb_hash_join_version=legacy`) builds in one task and probes in
/// `concurrency` tasks in probe order: its rows come in native V1's order.
/// V2 builds and probes in `concurrency` tasks: its rows equal native's as
/// a multiset. Both fill the parent's chunk (`RunOptions::fill`), and the
/// join is metered as the native join it replaces. Run with
/// `TIDB_TIFORTH_ENABLED=on`, one test thread.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the hash join route switch set"]
fn hashjoin_route_at_native_workers() {
    use tidb_vardef::OomAction::Cancel;
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let tasks_line = "TiForth experimental SQL HashJoin tasks ";
    let tail_line = "TiForth experimental SQL HashJoin ordered_tail ";
    let mut observed = vec![];
    for dense in [false, true] {
        let (fixture, _dir) = joined_fixture("hashjoin_tasks/route", dense);
        for workers in [4, 3] {
            // V1: probe order across the probe tasks.
            let native = joined(&fixture, workers, false, NORMAL_QUOTA, Cancel, true);
            assert!(
                native.error.is_none() && !native.rows.is_empty(),
                "{:?}",
                native.error
            );
            let route = joined(&fixture, workers, false, NORMAL_QUOTA, Cancel, false);
            let at = format!("V1 at {workers} dense {dense}");
            assert!(route.error.is_none(), "{at}: {:?}", route.error);
            assert_eq!(route.rows.len(), native.rows.len(), "{at}");
            assert!(
                route.rows == native.rows,
                "{at}: the rows are not in native V1's order"
            );
            assert_eq!(
                route.field(tasks_line, "tasks"),
                Some(workers as u64),
                "{:#?}",
                route.events
            );
            assert_eq!(
                route.field(tasks_line, "build_tasks"),
                None,
                "{:#?}",
                route.events
            );
            assert_eq!(
                route.field(tail_line, "rows"),
                Some(0),
                "{:#?}",
                route.events
            );
            // The RU units are native V1's, region and counts: the join
            // charges every build and probe row it read, as native's.
            assert!(
                native.units.get("HashJoinV1Exec").is_some(),
                "{}",
                native.units
            );
            assert_eq!(route.units, native.units, "{at}");
            observed.push((at, route.chunks.clone(), native.chunks.clone()));

            // V2: build and probe tasks, any order.
            let native = joined(&fixture, workers, true, NORMAL_QUOTA, Cancel, true);
            assert!(native.error.is_none(), "{:?}", native.error);
            let route = joined(&fixture, workers, true, NORMAL_QUOTA, Cancel, false);
            let at = format!("V2 at {workers} dense {dense}");
            assert!(route.error.is_none(), "{at}: {:?}", route.error);
            assert_eq!(
                route.field(tasks_line, "tasks"),
                Some(workers as u64),
                "{:#?}",
                route.events
            );
            assert_eq!(
                route.field(tasks_line, "build_tasks"),
                Some(workers as u64),
                "{:#?}",
                route.events
            );
            assert!(route.event(tail_line).is_none(), "{:#?}", route.events);
            assert_eq!(route.sorted_rows(), native.sorted_rows(), "{at}");
            // The RU units are native V2's, region and counts: every build
            // row and the probe's first chunk, as native's.
            assert!(
                native.units.get("HashJoinV2Exec").is_some(),
                "{}",
                native.units
            );
            assert_eq!(route.units, native.units, "{at}");
            observed.push((at, route.chunks.clone(), native.chunks.clone()));
        }
    }
    // Chunks: the route fills the parent's chunk across its tasks' pages.
    // Where each probe input's output is a full chunk (dense), native V1
    // and V2 hand the parent the same full chunks. Native V1 coalesces
    // whole worker outputs into the parent's chunk, so outputs of about
    // half a chunk (sparse) go one per chunk there; native V2's workers
    // send full chunks and each its last partial one.
    for (at, route, native) in &observed {
        let rows: usize = route.iter().sum();
        let full = rows.div_ceil(JOINED_MAX_CHUNK);
        assert_eq!(route.len(), full, "{at}: {route:?} native {native:?}");
        assert!(
            route
                .iter()
                .rev()
                .skip(1)
                .all(|&rows| rows == JOINED_MAX_CHUNK),
            "{at}: {route:?}"
        );
        if at.contains("dense true") {
            assert_eq!(
                route.len(),
                native.len(),
                "{at}: {route:?} native {native:?}"
            );
        } else {
            assert!(native.len() >= full, "{at}: {route:?} native {native:?}");
        }
    }
    println!("chunks (route, native): {observed:?}");
    let (fixture, _dir) = joined_duplicate_keys_fixture("hashjoin_tasks/route_duplicates");
    for line in v1_duplicate_build_keys(&fixture) {
        println!("{line}");
    }
}

/// #refine:#49 B2 PR4: the route's RU units equal the native join's at one
/// and two workers too (`hashjoin_route_at_native_workers` compares three
/// and four), V1 and V2: V1 charges B+P+O to the join, V2 B+F+O (F: the
/// probe reader's first chunk). Run with `TIDB_TIFORTH_ENABLED=on`.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the hash join route switch set"]
fn hashjoin_route_units_at_native_workers() {
    use tidb_vardef::OomAction::Cancel;
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let mut observed = vec![];
    for dense in [false, true] {
        let (fixture, _dir) = joined_fixture("hashjoin_tasks/units", dense);
        for workers in [1, 2] {
            for v2 in [false, true] {
                let at = format!("V{} at {workers} dense {dense}", if v2 { 2 } else { 1 });
                let native = joined(&fixture, workers, v2, NORMAL_QUOTA, Cancel, true);
                let route = joined(&fixture, workers, v2, NORMAL_QUOTA, Cancel, false);
                assert!(
                    native.error.is_none() && route.error.is_none(),
                    "{at}: {:?} {:?}",
                    native.error,
                    route.error
                );
                assert_eq!(route.sorted_rows(), native.sorted_rows(), "{at}");
                let region = if v2 {
                    "HashJoinV2Exec"
                } else {
                    "HashJoinV1Exec"
                };
                assert!(native.units.get(region).is_some(), "{at}: {}", native.units);
                assert_eq!(route.units, native.units, "{at}");
                observed.push((at, route.units));
            }
        }
    }
    println!("units: {observed:?}");
}

/// #refine:#49 B2 PR4: an empty build side (every build key NULL, so its
/// reader returns no row). Native V1 then reads no probe row; native V2
/// reads the probe's first chunk F before it sees the empty build and
/// charges it to its reader and its join. The route's probe side ends
/// without a read when the build delivered no row and the join type's
/// output is then empty (an inner join, the route's only one): V1's join
/// and reader equal native's (0), V2's are native's less F (at most one
/// reader chunk). Everything else is equal. A join of any other type keeps
/// reading its probe side (the type forced on the route; TiForth still
/// joins it as inner, so its result is empty too). Run with
/// `TIDB_TIFORTH_ENABLED=on`.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the hash join route switch set"]
fn hashjoin_route_empty_build_units() {
    use tidb_vardef::OomAction::Cancel;
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new();
    fixture.session.set_spill_storage(Arc::new(
        tidb_spill_storage::SpillStorage::open(tidb_spill_storage::SpillStorageSpec {
            path: dir.path().into(),
            quota_bytes: -1,
            encryption: tidb_spill_storage::SpillEncryptionMethod::Plaintext,
        })
        .unwrap(),
    ));
    let mut setup = vec![
        json!("CREATE TABLE lhs (id BIGINT NOT NULL PRIMARY KEY, k BIGINT NULL)"),
        json!("CREATE TABLE rhs (id BIGINT NOT NULL PRIMARY KEY, k BIGINT NULL)"),
    ];
    let probe = 24000;
    for part in 0..24 {
        // No NULL probe key: the probe reader's chunks are full.
        let rows =
            (part * 1000..(part + 1) * 1000).map(|i: i64| format!("({i},{})", (i * 7919) % 24000));
        setup.push(json!(insert("lhs", rows)));
    }
    for part in 0..6 {
        let rows = (part * 1000..(part + 1) * 1000).map(|i: i64| format!("({i},NULL)"));
        setup.push(json!(insert("rhs", rows)));
    }
    fixture.setup(&json!({"id": "hashjoin_tasks/empty_build", "setup": setup}));
    let mut observed = vec![];
    for workers in [1, 4] {
        for v2 in [false, true] {
            let at = format!("V{} at {workers}", if v2 { 2 } else { 1 });
            let region = if v2 {
                "HashJoinV2Exec"
            } else {
                "HashJoinV1Exec"
            };
            let native = joined(&fixture, workers, v2, NORMAL_QUOTA, Cancel, true);
            let route = joined(&fixture, workers, v2, NORMAL_QUOTA, Cancel, false);
            assert!(
                native.error.is_none() && route.error.is_none(),
                "{at}: {:?} {:?}",
                native.error,
                route.error
            );
            assert!(native.rows.is_empty() && route.rows.is_empty(), "{at}");
            let units = |joined: &Joined, label: &str| {
                joined.units.get(label).and_then(Value::as_u64).unwrap_or(0)
            };
            let (native_join, native_reader) = (
                units(&native, region),
                units(&native, "TableReaderExecutor"),
            );
            let (route_join, route_reader) =
                (units(&route, region), units(&route, "TableReaderExecutor"));
            let shown = format!("{at}: native {} route {}", native.units, route.units);
            if v2 {
                // F: native V2's first probe chunk, at most one reader chunk.
                let f = native_join;
                assert!((1..=JOINED_MAX_CHUNK as u64).contains(&f), "{shown}");
                assert_eq!(native_reader, f, "{shown}");
                assert_eq!(
                    (route_join, route_reader),
                    (native_join - f, native_reader - f),
                    "{shown}"
                );
            } else {
                assert_eq!((native_join, native_reader), (0, 0), "{shown}");
                assert_eq!(
                    (route_join, route_reader),
                    (native_join, native_reader),
                    "{shown}"
                );
            }
            let rest = |joined: &Joined| {
                let mut units = joined.units.as_object().unwrap().clone();
                units.remove(region);
                units.remove("TableReaderExecutor");
                units
            };
            assert_eq!(rest(&route), rest(&native), "{shown}");
            observed.push(shown);
            // Any other join type reads the whole probe side: no
            // short-circuit it was not decided for.
            use tidb_planner_core_base::LogicalJoinType::*;
            for join_type in [
                LeftOuter,
                RightOuter,
                Semi,
                AntiSemi,
                LeftOuterSemi,
                AntiLeftOuterSemi,
            ] {
                let _forced = crate::driver::route_join_type_for_test(join_type);
                let other = joined(&fixture, workers, v2, NORMAL_QUOTA, Cancel, false);
                let shown = format!("{at} as {join_type:?}: {}", other.units);
                assert!(
                    other.error.is_none() && other.rows.is_empty(),
                    "{shown}: {:?}",
                    other.error
                );
                assert_eq!(units(&other, "TableReaderExecutor"), probe, "{shown}");
            }
        }
    }
    println!("empty build units: {observed:#?}");
    drop(fixture);
}

/// `JOINED` stopped by a KILL after its first `chunks` chunks: the rows
/// delivered and the executor units.
#[cfg(feature = "tiforth")]
fn joined_killed(
    fixture: &Fixture,
    workers: usize,
    v2: bool,
    native: bool,
    chunks: usize,
) -> (usize, Value) {
    let (ctx, metrics) = joined_ctx(
        fixture,
        workers,
        v2,
        NORMAL_QUOTA,
        tidb_vardef::OomAction::Cancel,
    );
    let memory = ctx.statement_memory();
    let _native = native.then(|| crate::driver::begin_native_fixture(&fixture.session));
    use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
    let tidb_ast::Stmt::Query(query) = ctx.parse(JOINED).unwrap() else {
        panic!("not a SELECT");
    };
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let mut rs = crate::driver::open_query_meta_stmt_with_physical(
        &query,
        None,
        &fixture.catalog,
        "test",
        &ctx,
    )
    .unwrap();
    let mut chunk = rs.new_chunk();
    let mut delivered = 0;
    for _ in 0..chunks {
        rs.next(&mut chunk).unwrap();
        assert!(chunk.num_rows() > 0);
        delivered += chunk.num_rows();
    }
    memory
        .sql_killer()
        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
    let error = rs.next(&mut chunk).unwrap_err().to_mysql_error();
    assert_eq!(error.code, 1317);
    let _ = rs.finish();
    drop(rs);
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    memory.sql_killer().reset();
    memory.finish_statement();
    let routed = events
        .iter()
        .any(|event| event.starts_with("open_plan ") && event.ends_with("::SqlHashJoin"));
    assert_eq!(routed, !native, "{events:#?}");
    (delivered, executor_units(&metrics, "l2"))
}

/// #refine:#49 B2 PR4: V1 stopped by a KILL mid-probe. The join charges the
/// reads finished before its last successful Next returned, so its units
/// stay within native V1's read-ahead bound: B + the probe rows delivered
/// (dense: one output row per probe row) + 4·T reader chunks
/// (`PARALLEL_PROBE_MAX_BATCH` per probe worker, `join.rs`), plus the output.
/// Run with `TIDB_TIFORTH_ENABLED=on`.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the hash join route switch set"]
fn hashjoin_route_v1_kill_units_bound() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let (fixture, _dir) = joined_fixture("hashjoin_tasks/kill", true);
    let build = 24000;
    let mut observed = vec![];
    for workers in [1, 2, 4] {
        for chunks in [1, 3] {
            let at = format!("V1 at {workers} killed after {chunks}");
            let (delivered, route) = joined_killed(&fixture, workers, false, false, chunks);
            let (native_delivered, native) = joined_killed(&fixture, workers, false, true, chunks);
            // The join's units are its reads plus its output (the rows
            // delivered; the killed Next charges nothing).
            let reads = route["HashJoinV1Exec"].as_u64().unwrap() as usize - delivered;
            let bound = build + delivered + 4 * workers * JOINED_MAX_CHUNK;
            assert!(reads <= bound, "{at}: read {reads} > {bound} ({route})");
            // The build was read and charged before the first row.
            assert!(reads >= build + delivered, "{at}: read {reads} ({route})");
            observed.push((at, delivered, route, native_delivered, native));
        }
    }
    println!("killed (delivered, route units, native delivered, native units): {observed:?}");
}

/// #refine:#49 B2 PR4: V1 over several probe tasks whose build spills in
/// part, at a quota (the route asks for a build spill above half of it).
/// Native V1 keeps the probe order across its spill; the route releases
/// its resident rows in probe order and the restored rows after every
/// probe input (the ordered release's unsequenced tail). So the rows
/// before the tail are native's rows without the tail's, probe row by
/// probe row (ruling 3b281f53; with unique build keys, in native's exact
/// order), and all rows equal native's as a multiset. Both parts are
/// nonempty at the chosen quota. Under LOG, so that a quota low enough to
/// spill the build fails neither run. Unique build keys (`dense`) and
/// duplicate ones. Run with `TIDB_TIFORTH_ENABLED=on`, one test
/// thread.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the hash join route switch set"]
fn hashjoin_route_v1_spill_at_native_workers() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let (fixture, dir) = joined_fixture("hashjoin_tasks/spill", true);
    println!("unique build keys: {}", v1_partial_spill(&fixture, true));
    drop(fixture);
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    let (fixture, dir) = joined_duplicate_keys_fixture("hashjoin_tasks/spill_duplicates");
    println!(
        "duplicate build keys: {}",
        v1_partial_spill(&fixture, false)
    );
    drop(fixture);
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}

/// `hashjoin_route_v1_spill_at_native_workers` on `fixture`; `exact`: the
/// build keys are unique, so the resident rows are in native's exact order.
#[cfg(feature = "tiforth")]
fn v1_partial_spill(fixture: &Fixture, exact: bool) -> String {
    use tidb_vardef::OomAction::{Cancel, Log};
    let workers = 4;
    let native = joined(fixture, workers, false, NORMAL_QUOTA, Cancel, true);
    let resident = joined(fixture, workers, false, NORMAL_QUOTA, Cancel, false);
    assert!(native.error.is_none() && resident.error.is_none());
    let tail_line = "TiForth experimental SQL HashJoin ordered_tail ";
    let mut tried = vec![];
    let mut spilled = None;
    for tenths in [20, 16, 14, 12, 10, 9, 8, 7, 6, 5, 4, 3, 2] {
        let quota = resident.peak * tenths / 10;
        let route = joined(fixture, workers, false, quota, Log, false);
        let tail = route.field(tail_line, "rows");
        tried.push((quota, route.error, tail));
        if route.error.is_none()
            && tail.is_some_and(|rows| rows > 0 && rows < route.rows.len() as u64)
        {
            spilled = Some((quota, route));
            break;
        }
    }
    let (quota, route) = spilled.unwrap_or_else(|| {
        panic!(
            "no quota spilled part of the build: {tried:?} of peak {}",
            resident.peak
        )
    });
    let native_spilled = joined(fixture, workers, false, quota, Log, true);
    assert!(
        native_spilled.error.is_none(),
        "native at quota {quota}: {:?}",
        native_spilled.error
    );
    assert!(
        native_spilled.rows == native.rows,
        "native V1 keeps its order across its spill"
    );
    let (tail, resident_rows) = partial_release(&route, &native, &format!("quota {quota}"));
    if exact {
        let expected = without(&native.rows, &route.rows[resident_rows..]);
        assert!(
            route.rows[..resident_rows]
                .iter()
                .eq(expected.iter().copied()),
            "quota {quota}: the resident rows are not in native V1's order ({tail} restored of {})",
            route.rows.len()
        );
    }
    format!("quota {quota} of peak {}: route resident {resident_rows} + tail {tail} of {} rows, disk peak {}; \
             native at the quota: disk peak {} (spilled {}), {} rows in probe order; tried {tried:?}",
        resident.peak, route.rows.len(), route.disk_peak, native_spilled.disk_peak, native_spilled.disk_peak > 0,
        native_spilled.rows.len())
}

/// A partial spill's release (`route`, V1 at several probe tasks) against
/// native V1's rows: resident rows > 0 and tail rows > 0; all rows native's
/// as a multiset; the resident rows native's without the tail's, probe row
/// by probe row (ruling 3b281f53). Returns (tail, resident) rows.
#[cfg(feature = "tiforth")]
fn partial_release(route: &Joined, native: &Joined, at: &str) -> (usize, usize) {
    let tail_line = "TiForth experimental SQL HashJoin ordered_tail ";
    assert!(route.error.is_none(), "{at}: {:?}", route.error);
    let tail = usize::try_from(route.field(tail_line, "rows").expect("an ordered run")).unwrap();
    let resident_rows = route.rows.len() - tail;
    assert!(
        resident_rows > 0 && tail > 0,
        "{at}: resident {resident_rows}, tail {tail}"
    );
    assert_eq!(route.sorted_rows(), native.sorted_rows(), "{at}");
    let probe = probe_columns(&native.rows);
    let expected = without(&native.rows, &route.rows[resident_rows..]);
    assert_eq!(expected.len(), resident_rows, "{at}");
    assert!(
        probe_row_groups(route.rows[..resident_rows].iter(), probe.clone()) == probe_row_groups(expected, probe),
        "{at}: the resident rows are not native V1's probe row by probe row ({tail} restored of {})",
        route.rows.len()
    );
    (tail, resident_rows)
}

/// #refine:#49 B2 PR4: the build's eviction target switch
/// (`TIFORTH_HASHJOIN_SPILL_TARGET`, as the tidb-hashjoin replay's partial
/// arm sets it) spills part of the build with no quota and no forced
/// spill: on the replay's input, V1 at the replay's five probe tasks
/// releases resident rows in probe order and restored rows in the tail,
/// both nonempty. Run with `TIDB_TIFORTH_ENABLED=on
/// TIFORTH_HASHJOIN_SPILL_TARGET=4096`, one test thread.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the hash join route and spill target switches set"]
fn hashjoin_route_v1_spill_target_partial() {
    use tidb_vardef::OomAction::Cancel;
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    assert!(env::var("TIFORTH_HASHJOIN_SPILL_TARGET")
        .is_ok_and(|bytes| bytes.parse::<usize>().is_ok_and(|n| n > 0)));
    assert_ne!(
        env::var("TIFORTH_HASHJOIN_FORCE_SPILL").as_deref(),
        Ok("on")
    );
    let (fixture, dir) = joined_replay_fixture("hashjoin_tasks/spill_target");
    let workers = 5;
    let native = joined(&fixture, workers, false, NORMAL_QUOTA, Cancel, true);
    assert!(native.error.is_none());
    let route = joined(&fixture, workers, false, NORMAL_QUOTA, Cancel, false);
    let (tail, resident) = partial_release(&route, &native, "spill target");
    println!(
        "spill target {}: resident {resident} + tail {tail} of {} rows, route disk peak {}",
        env::var("TIFORTH_HASHJOIN_SPILL_TARGET").unwrap(),
        route.rows.len(),
        route.disk_peak
    );
    drop(fixture);
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}

/// #refine:#49 B2 PR4: the build-failure hook arms on TiForth's join build
/// at every task count: V1 over several probe tasks, V2 over three tasks,
/// and V2 over two tasks without temporary storage, the single BIGINT key
/// shape that took the Fast path before TiForth #39 left one build. Run with
/// `TIDB_TIFORTH_ENABLED=on TIFORTH_HASHJOIN_FAIL_BUILD=on`.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the hash join route and build-failure switches set"]
fn hashjoin_route_build_failure_on_both_paths() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    assert_eq!(env::var("TIFORTH_HASHJOIN_FAIL_BUILD").as_deref(), Ok("on"));
    let (fixture, _dir) = joined_fixture("hashjoin_tasks/fail_build", false);
    for (workers, v2) in [(4, false), (3, true)] {
        let route = joined(
            &fixture,
            workers,
            v2,
            NORMAL_QUOTA,
            tidb_vardef::OomAction::Cancel,
            false,
        );
        assert_eq!(
            route.error,
            Some(8175),
            "{workers} tasks v2 {v2}: {:#?}",
            route.events
        );
        assert!(route.rows.is_empty());
    }
    // V2 at two tasks without temporary storage.
    let ctx_spec = json!({"quota":NORMAL_QUOTA, "spill":false, "chunk_rows":32, "max_chunk_rows":JOINED_MAX_CHUNK});
    let ctx = fixture.ctx(&ctx_spec);
    use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
    let mut env = ctx.optimizer_cost_env().clone();
    env.session.hash_join_concurrency = 2.0;
    env.session.use_hash_join_v2 = true;
    let ctx = ctx.with_optimizer_cost_env(env);
    let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
    let outcome = collect_query(
        JOINED,
        &fixture,
        &ctx,
        false,
        &mut fields,
        &mut rows,
        &mut chunks,
    );
    ctx.statement_memory().finish_statement();
    assert_eq!(
        outcome.err().map(|error| error.to_mysql_error().code),
        Some(8175),
        "two tasks v2"
    );
}

/// #refine:#49 B2 PR5 (reviewer note b): a failed join Next charges no
/// join units, as Go's `exec.Next` (`executor.go`: it returns the error
/// before it records) and `next_with_ruv2`. The build reads every build
/// row, then its index's first grant is refused, which fails the first
/// Next (8175): the readers' units count the rows they returned, the
/// join's are 0, V1 and V2.
/// Run with `TIDB_TIFORTH_ENABLED=on TIFORTH_HASHJOIN_FAIL_BUILD=on`.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the hash join route and build-failure switches set"]
fn hashjoin_route_failed_next_charges_no_join_units() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    assert_eq!(env::var("TIFORTH_HASHJOIN_FAIL_BUILD").as_deref(), Ok("on"));
    use tidb_vardef::OomAction::Cancel;
    let (fixture, _dir) = joined_fixture("hashjoin_tasks/failed_next_units", false);
    let units =
        |joined: &Joined, label: &str| joined.units.get(label).and_then(Value::as_u64).unwrap_or(0);
    for (workers, v2) in [(1, false), (4, false), (1, true), (3, true)] {
        let at = format!("V{} at {workers}", if v2 { 2 } else { 1 });
        let region = if v2 {
            "HashJoinV2Exec"
        } else {
            "HashJoinV1Exec"
        };
        let route = joined(&fixture, workers, v2, NORMAL_QUOTA, Cancel, false);
        assert_eq!(route.error, Some(8175), "{at}: {:#?}", route.events);
        assert!(route.rows.is_empty(), "{at}");
        let read = units(&route, "TableReaderExecutor");
        // The build table (`rhs`): 6000 rows; the probe side reads none.
        assert_eq!(read, 6000, "{at}: {}", route.units);
        assert_eq!(units(&route, region), 0, "{at}: {}", route.units);
        println!("failed Next {at}: {}", route.units);
    }
}

/// One statement at projection concurrency `projection` (the executor's
/// stays 1), on the pull route or (`native`) on the native executors: what
/// the writer received, the RUv2 executor units, the route's events and
/// the executors' non-empty Next results on the writer's thread and in the
/// route's steps, wherever they run.
#[cfg(feature = "tiforth")]
fn at_projection_concurrency(
    fixture: &Fixture,
    sql: &str,
    projection: usize,
    native: bool,
) -> Value {
    let metrics = Arc::new(RUV2Metrics::new());
    let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"]}));
    use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
    let mut env = ctx.optimizer_cost_env().clone();
    env.session.projection_concurrency = projection as f64;
    // GET_LOCK waits through a cancellable acquisition, which the
    // fixture's process-local lock service does not offer.
    let locks = tidb_sessionctx::advisory_lock_state::AdvisoryLockSession::new(Arc::new(
        CancellableLocks(Default::default()),
    ));
    let ctx = ctx
        .with_optimizer_cost_env(env)
        .with_ruv2_metrics(Some(metrics.clone()))
        .with_advisory_locks(locks);
    assert_eq!(
        (ctx.executor_concurrency(), ctx.projection_concurrency()),
        (1, projection)
    );
    let _native = native.then(|| crate::driver::begin_native_fixture(&fixture.session));
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
    crate::driver::record_next_rows(true);
    let outcome = collect_query(
        sql,
        fixture,
        &ctx,
        false,
        &mut fields,
        &mut rows,
        &mut chunks,
    );
    let next_rows = crate::driver::record_next_rows(false);
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    ctx.statement_memory().finish_statement();
    assert!(
        outcome.is_ok(),
        "{sql} at {projection}: {:?}",
        outcome.err()
    );
    let warnings: Vec<Value> = ctx
        .take_warnings()
        .iter()
        .map(|warning| json!([warning.level, warning.code(), warning.message()]))
        .collect();
    json!({"rows":rows, "chunks":chunks, "executor_l2":executor_units(&metrics, "l2"),
           "events":events, "next_rows":next_rows, "warnings":warnings})
}

/// A process-local lock service that grants a free lock at once, also to
/// a cancellable acquisition (GET_LOCK's).
#[cfg(feature = "tiforth")]
struct CancellableLocks(tidb_sessionctx::advisory_lock_state::LocalAdvisoryLockService);

#[cfg(feature = "tiforth")]
impl tidb_sessionctx::advisory_lock_state::AdvisoryLockService for CancellableLocks {
    fn acquire(
        &self,
        name: &str,
        timeout: std::time::Duration,
    ) -> Result<
        Box<dyn tidb_sessionctx::advisory_lock_state::AdvisoryLockLease>,
        tidb_sessionctx::advisory_lock_state::AdvisoryLockError,
    > {
        self.0.acquire(name, timeout)
    }

    fn acquire_cancellable(
        &self,
        name: &str,
        _: std::time::Duration,
        _: &tidb_txnkv::rpc::UnaryCancellation,
    ) -> Result<
        Box<dyn tidb_sessionctx::advisory_lock_state::AdvisoryLockLease>,
        tidb_sessionctx::advisory_lock_state::AdvisoryLockError,
    > {
        self.0.acquire(name, std::time::Duration::ZERO)
    }

    fn is_used(&self, name: &str) -> bool {
        self.0.is_used(name)
    }
}

/// The native ProjectionExec's child Nexts (non-empty) before each of its
/// results: it reads on the writer's thread, inside its Next.
#[cfg(feature = "tiforth")]
fn native_page_reads(site: &Value, child: &str) -> Vec<u64> {
    let next_rows: Vec<(String, usize)> =
        serde_json::from_value(site["next_rows"].clone()).unwrap();
    let mut reads = 0;
    let mut pages = vec![];
    for (kind, _) in next_rows {
        if kind.ends_with(child) {
            reads += 1;
        } else if kind.contains("::ProjectionExec<") {
            pages.push(reads);
        }
    }
    pages
}

/// The child reads behind each output page of a TiForth `label` fragment.
#[cfg(feature = "tiforth")]
fn route_page_reads(site: &Value, label: &str) -> Vec<u64> {
    let output = format!("TiForth SQL {label} output ");
    site["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .filter(|event| event.starts_with(&output))
        .filter_map(|event| {
            event
                .split(' ')
                .find_map(|field| field.strip_prefix("reads="))
        })
        .map(|reads| reads.parse().unwrap())
        .collect()
}

/// #refine:#49 B2 PR3 step C: the pull route at the native ProjectionExec's
/// workers. At projection concurrency 2 and 5 it runs that many tasks and
/// hands the writer the native rows, in the native order and chunks, with
/// the native RUv2 units: its Selection's totals (rows, and the handoffs'
/// rows and count against the one-task route) are not lost or doubled
/// across tasks. Under a LIMIT it reads no more than the native
/// ProjectionExec. A projection that calls a session service stays native
/// at several workers and takes the route at one. Run with
/// `TIDB_TIFORTH_ENABLED=on`; `TIFORTH_UNIT_PULL_CONCURRENCY` names a
/// file for the observations.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the pull route switches set"]
fn pull_route_at_native_concurrency() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let fixture = route_fixture("meters/pull-concurrency");
    let events =
        |site: &Value| -> Vec<String> { serde_json::from_value(site["events"].clone()).unwrap() };
    let count = |site: &Value, needle: &str| {
        events(site)
            .iter()
            .filter(|event| event.contains(needle))
            .count()
    };
    // The Selection handoffs of the route's FilterProjection: their count
    // and rows. Several tasks record them in no fixed order.
    let handoffs = |site: &Value| -> Value {
        let rows: Vec<u64> = events(site)
            .iter()
            .filter(|event| event.contains(" stage ") && event.contains("pipe=selection"))
            .filter_map(|event| {
                event
                    .split(' ')
                    .find_map(|field| field.strip_prefix("output_rows="))
            })
            .map(|rows| rows.parse::<u64>().unwrap())
            .filter(|rows| *rows > 0)
            .collect();
        json!({"count":rows.len(), "rows":rows.iter().sum::<u64>()})
    };
    // The child reads behind each output page of the route.
    let page_reads = |site: &Value| -> Vec<u64> {
        events(site)
            .iter()
            .filter(|event| event.starts_with("TiForth SQL ") && event.contains(" output "))
            .filter_map(|event| {
                event
                    .split(' ')
                    .find_map(|field| field.strip_prefix("reads="))
            })
            .map(|reads| reads.parse().unwrap())
            .collect()
    };
    // The native ProjectionExec's child Nexts (non-empty) before each of
    // its results: it reads on the writer's thread, inside its Next.
    let native_page_reads = |site: &Value, child: &str| -> Vec<u64> {
        let next_rows: Vec<(String, usize)> =
            serde_json::from_value(site["next_rows"].clone()).unwrap();
        let mut reads = 0;
        let mut pages = vec![];
        for (kind, _) in next_rows {
            if kind.ends_with(child) {
                reads += 1;
            } else if kind.contains("::ProjectionExec<") {
                pages.push(reads);
            }
        }
        pages
    };
    let mut cases = json!({});
    for (name, sql) in [
        ("projection", "SELECT v + w, v FROM t"),
        // A Projection that cannot report over a Selection. The constant
        // keeps the fragment on the pull route (`Binding::can_push`).
        ("filter_projection", "SELECT v, a < b, 1 FROM t WHERE a > 5"),
        (
            "filter_projection_full",
            "SELECT w, a < b, 1 FROM t WHERE a < b",
        ),
        // An overflow may report.
        ("selection_projection", "SELECT v + w FROM t WHERE a > 5"),
        // TiForth's own cast: it asks no session service.
        ("decimal_cast", "SELECT CAST(v AS DECIMAL(20,2)), w FROM t"),
        ("limit", "SELECT v + w, v FROM t LIMIT 100"),
    ] {
        let serial = at_projection_concurrency(&fixture, sql, 1, false);
        if name == "filter_projection" {
            // Each of the 16 nonempty input chunks now produces one batch,
            // even though all 70 matching rows are isolated.
            assert_eq!(handoffs(&serial), json!({"count":16, "rows":70}));
        }
        for projection in [2usize, 5] {
            let at = format!("{name} at {projection}");
            let native = at_projection_concurrency(&fixture, sql, projection, true);
            let routed = at_projection_concurrency(&fixture, sql, projection, false);
            assert_eq!(count(&native, "TiForth experimental SQL "), 0, "{at}");
            assert!(
                count(&routed, &format!(" tasks={projection}")) >= 1,
                "{at} runs {projection} tasks: {:#?}",
                events(&routed)
            );
            assert_eq!(routed["rows"], native["rows"], "{at}: rows");
            assert_eq!(routed["warnings"], native["warnings"], "{at}: warnings");
            // The native chunks: a Projection over a native child returns
            // that child's chunks, as the native ProjectionExec; the
            // FilterProjection fills its chunk across the Selection's runs,
            // as the native batched SelectionExec under it (#17).
            assert_eq!(routed["chunks"], native["chunks"], "{at}: chunks");
            assert_eq!(serial["chunks"], native["chunks"], "{name} at 1: chunks");
            let routed_reads = page_reads(&routed);
            if matches!(name, "projection" | "decimal_cast" | "limit") {
                // One page per child chunk; each task holds at most one
                // page the writer has not taken (its end's read included).
                for (page, reads) in routed_reads.iter().enumerate() {
                    assert!(
                        *reads as usize <= page + 1 + projection,
                        "{at}: {routed_reads:?}"
                    );
                }
            }
            if name == "limit" {
                let reads =
                    |site: &Value| site["executor_l2"]["TableReaderExecutor"].as_i64().unwrap();
                assert!(
                    reads(&routed) <= reads(&native),
                    "{at}: read {} rows, native {}",
                    reads(&routed),
                    reads(&native)
                );
                assert_eq!(
                    routed["executor_l2"]["ProjectionExec"],
                    native["executor_l2"]["ProjectionExec"],
                    "{at}"
                );
            } else {
                assert_eq!(routed["executor_l2"], native["executor_l2"], "{at}: units");
            }
            assert_eq!(
                handoffs(&routed),
                handoffs(&serial),
                "{at}: Selection handoffs"
            );
            let child = if name == "limit" {
                "::LimitExec"
            } else {
                "::CopIndexUsageExec"
            };
            cases[&at] = json!({"native":{"chunks":native["chunks"], "executor_l2":native["executor_l2"],
                                         "page_reads":native_page_reads(&native, child),
                                         "next_rows":native["next_rows"]},
                                "routed":{"chunks":routed["chunks"], "executor_l2":routed["executor_l2"],
                                          "page_reads":page_reads(&routed), "handoffs":handoffs(&routed),
                                          "next_rows":routed["next_rows"], "events":routed["events"]}});
        }
        cases[name] = json!({"chunks":serial["chunks"], "executor_l2":serial["executor_l2"],
                             "page_reads":page_reads(&serial), "handoffs":handoffs(&serial)});
    }
    // Strings: lock names, and positions that warn (20 rows of `p`).
    let warned = {
        let mut fixture = Fixture::new();
        let rows = (0..1000).map(|i| {
            let p = if i % 50 == 7 {
                format!("{i}x")
            } else {
                (i % 9).to_string()
            };
            format!("('a','{}','{p}',{i})", if i % 2 == 0 { "a" } else { "ba" })
        });
        fixture.setup(&json!({"id":"meters/pull-warnings","setup":[
            "CREATE TABLE src (n VARCHAR(20), h VARCHAR(20), p VARCHAR(30), v BIGINT)", insert("src", rows)]}));
        fixture
    };
    // A session service: GET_LOCK takes a lock and may suspend (its name
    // from a column: the planner folds GET_LOCK of constants). TiForth
    // evaluates such a projection on its first task only
    // (`Projection::requires_ordered_lane`): it takes the route at one task
    // whatever the native workers, with the native results.
    let session = "SELECT GET_LOCK(n, 0), v FROM src";
    for projection in [1usize, 2, 5] {
        let at = format!("get_lock at {projection}");
        let native = at_projection_concurrency(&warned, session, projection, true);
        let routed = at_projection_concurrency(&warned, session, projection, false);
        assert_eq!(routed["rows"], native["rows"], "{at}: rows");
        assert_eq!(routed["chunks"], native["chunks"], "{at}: chunks");
        assert_eq!(routed["warnings"], native["warnings"], "{at}: warnings");
        let opened = count(&routed, "TiForth experimental SQL Projection opened ");
        let ordered = count(&routed, " runs its ordered lane: one task for ");
        let tasks = count(&routed, " tasks=");
        assert_eq!(
            (opened, ordered, tasks),
            (1, usize::from(projection > 1), 0),
            "{at}: {:#?}",
            events(&routed)
        );
        cases[&at] = json!({"opened":opened, "ordered_lane":ordered, "chunks":routed["chunks"]});
    }
    // Warnings at several tasks: the tasks report at once, so the
    // statement's warnings are the native ones in no fixed order. Under
    // the statement's warning cap they compare as a multiset; past it
    // (every row warns), by count. The native ProjectionExec's workers
    // report in no fixed order either.
    for (name, sql, capped) in [
        ("warnings", "SELECT LOCATE(n, h, p), v FROM src", false),
        (
            "warnings_every_row",
            "SELECT LOCATE(n, h, h), v FROM src",
            true,
        ),
    ] {
        for projection in [2usize, 5] {
            let at = format!("{name} at {projection}");
            let native = at_projection_concurrency(&warned, sql, projection, true);
            let routed = at_projection_concurrency(&warned, sql, projection, false);
            assert!(
                count(&routed, &format!(" tasks={projection}")) >= 1,
                "{at}: {:#?}",
                events(&routed)
            );
            assert_eq!(routed["rows"], native["rows"], "{at}: rows");
            let sorted = |site: &Value| {
                let mut warnings = site["warnings"].as_array().unwrap().clone();
                warnings.sort_by_key(|warning| warning.to_string());
                warnings
            };
            let (routed_warnings, native_warnings) = (sorted(&routed), sorted(&native));
            assert!(!native_warnings.is_empty(), "{at}");
            assert_eq!(
                routed_warnings.len(),
                native_warnings.len(),
                "{at}: warning count"
            );
            if capped {
                // One warning per row: past a cap the warnings kept depend
                // on their order, the count does not.
                if native_warnings.len() == 1000 {
                    assert_eq!(
                        routed_warnings, native_warnings,
                        "{at}: warnings (none dropped)"
                    );
                }
            } else {
                assert_eq!(native_warnings.len(), 20, "{at}: under the cap");
                assert_eq!(routed_warnings, native_warnings, "{at}: warnings");
            }
            cases[&at] = json!({"native":native["warnings"], "routed":routed["warnings"]});
        }
    }
    if let Ok(path) = env::var("TIFORTH_UNIT_PULL_CONCURRENCY") {
        fs::write(path, serde_json::to_vec_pretty(&cases).unwrap()).unwrap();
    }
}

/// #refine:#49 B2 PR3 (Colvin bbcc0a72, 2): reads under a LIMIT the
/// TableReader does not take (a root Selection the coprocessor cannot
/// evaluate, `lt`/`gt` blacklisted, lies between), at projection
/// concurrency 2 and 5: the TableReader rows of the route and of the
/// native executors, and the child reads behind each writer Next side by
/// side. Run with `TIDB_TIFORTH_ENABLED=on`;
/// `TIFORTH_UNIT_PULL_LIMIT` names a file for the observations.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the pull route switches set"]
fn route_limit_reads_at_native_concurrency() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let fixture = route_fixture("meters/pull-limit");
    let filtered = {
        // About 10% of the rows pass `v < 100` (v = i * 7 % 1000).
        let mut fixture = Fixture::new();
        let rows = (0..10000).map(|i| format!("({i},{},{})", i % 1024, i * 7 % 1000));
        fixture.setup(&json!({"id":"meters/pull-limit-filter","setup":[
            "CREATE TABLE p (id BIGINT NULL, k BIGINT NULL, v BIGINT NULL)", insert("p", rows)]}));
        fixture
    };
    let mut cases = json!({});
    for (name, fixture, sql) in [
        (
            "projection_limit_100",
            &fixture,
            "SELECT v + w, v FROM t WHERE a > 0 LIMIT 100",
        ),
        (
            "projection_limit_40",
            &fixture,
            "SELECT v + w, v FROM t WHERE a > 0 LIMIT 40",
        ),
        (
            "filter_projection_limit_100",
            &fixture,
            "SELECT w, a < b FROM t WHERE a > 0 LIMIT 100",
        ),
        (
            "filter10_projection_limit_500",
            &filtered,
            "SELECT v + k, v FROM p WHERE v < 100 LIMIT 500",
        ),
        (
            "filter10_filter_projection_limit_500",
            &filtered,
            "SELECT k, v < k FROM p WHERE v < 100 LIMIT 500",
        ),
    ] {
        for projection in [2usize, 5] {
            let at = format!("{name} at {projection}");
            let native = at_projection_concurrency(fixture, sql, projection, true);
            let routed = at_projection_concurrency(fixture, sql, projection, false);
            assert_eq!(routed["rows"], native["rows"], "{at}: rows");
            let events: Vec<String> = serde_json::from_value(routed["events"].clone()).unwrap();
            let opened: Vec<&String> = events
                .iter()
                .filter(|event| event.contains(" opened "))
                .collect();
            let rows = |site: &Value| {
                site["executor_l2"]["TableReaderExecutor"]
                    .as_i64()
                    .unwrap_or(0)
            };
            // The native Limit lies under the Projection, and so under the
            // route's read-ahead: it reads no row more than native.
            assert!(
                rows(&routed) <= rows(&native),
                "{at}: read {} rows, native {}",
                rows(&routed),
                rows(&native)
            );
            let child = ["::LimitExec", "::SelectionExec", "::CopIndexUsageExec"]
                .into_iter()
                .find(|child| {
                    !native_page_reads(&native, child)
                        .iter()
                        .all(|reads| *reads == 0)
                })
                .unwrap_or("::LimitExec");
            cases[&at] = json!({
                "native":{"table_reader_rows":rows(&native), "child":child,
                          "reads_per_next":native_page_reads(&native, child),
                          "chunks":native["chunks"], "executor_l2":native["executor_l2"]},
                "routed":{"table_reader_rows":rows(&routed), "opened":opened,
                          "reads_per_next":route_page_reads(&routed, "Projection"),
                          "selection_reads_per_next":route_page_reads(&routed, "Selection"),
                          "chunks":routed["chunks"], "executor_l2":routed["executor_l2"],
                          "events":routed["events"]}});
        }
    }
    if let Ok(path) = env::var("TIFORTH_UNIT_PULL_LIMIT") {
        fs::write(path, serde_json::to_vec_pretty(&cases).unwrap()).unwrap();
    }
}

// #refine:#49 B2 PR1: no TiForth route below a Shuffle. With
// `tidb_streamagg_concurrency` above 1 a StreamAgg over a Sort becomes a
// Shuffle whose workers each build their own StreamAgg. Since
// #tiforth-general:#34 item 2 the StreamAgg at each worker's root takes its
// own route (`tiforth_shuffle_stream_agg_tests`); every node below the
// worker roots (the Sort, the receiver, the data source) still takes none,
// with a separate Projection above the Shuffle on the caller. At
// concurrency 1 the same statement takes the route without a Shuffle.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the stream agg route switch set"]
fn no_route_below_a_shuffle() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let mut fixture = Fixture::new();
    let rows = (0..2000).map(|i| format!("({i},{},{})", i % 37, i * 7 % 1000));
    fixture.setup(&json!({"id":"meters/no-route-below-shuffle","setup":[
        "CREATE TABLE p (id BIGINT NULL, k BIGINT NULL, v BIGINT NULL)", insert("p", rows)]}));
    let sql = "SELECT /*+ STREAM_AGG() */ k, COUNT(v), SUM(v) FROM p GROUP BY k";
    let mut results = vec![];
    for concurrency in [1usize, 4] {
        let ctx = fixture.ctx(&json!({"quota":NORMAL_QUOTA, "chunk_rows":32}));
        use tidb_planner::stmt_ctx::PlannerStmtCtx as _;
        let mut env = ctx.optimizer_cost_env().clone();
        env.session.shuffle_options.stream_agg_concurrency = concurrency;
        let ctx = ctx.with_optimizer_cost_env(env);
        EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
        let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
        collect_query(
            sql,
            &fixture,
            &ctx,
            false,
            &mut fields,
            &mut rows,
            &mut chunks,
        )
        .unwrap();
        let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
        ctx.statement_memory().finish_statement();
        let opened = |name: &str| {
            events
                .iter()
                .filter(|event| event.starts_with("open ") && event.contains(name))
                .count()
        };
        if concurrency == 1 {
            assert_eq!(opened("::ShuffleExec"), 0, "{events:#?}");
            assert_eq!(opened("::SqlCountExec"), 1, "{events:#?}");
        } else {
            assert_eq!(opened("::ShuffleExec"), 1, "{events:#?}");
            // The worker roots: one route each, no native StreamAgg.
            assert_eq!(opened("::StreamAggExec"), 0, "{events:#?}");
            assert_eq!(opened("::SqlCountExec"), concurrency, "{events:#?}");
            // The other route must be the parent Projection consuming
            // the Shuffle, never a worker child. Check both plan IDs.
            let opened_id = |kind: &str| {
                let mut ids = events.iter().filter_map(|event| {
                    let (id, implementation) = event.strip_prefix("open_plan ")?.split_once(' ')?;
                    implementation.contains(kind).then_some(id)
                });
                let id = ids.next().expect("missing open plan");
                assert_eq!(ids.next(), None, "{kind}: {events:#?}");
                id
            };
            let shuffle = opened_id("::ShuffleExec");
            let projection = opened_id("::tiforth_sql_projection::SqlFragment");
            assert_ne!(shuffle, projection);
            let parent = format!(
                "TiForth experimental SQL Projection opened reader={shuffle} projection={projection} outputs=3"
            );
            assert_eq!(
                events.iter().filter(|e| **e == parent).count(),
                1,
                "{events:#?}"
            );
            let routes = events.iter().filter(|event| {
                (event.starts_with("open_plan ")
                    && event.contains("::tiforth_")
                    && !event.ends_with("::SqlCountExec")
                    && !event.ends_with("::tiforth_sql_projection::SqlFragment"))
                    || event.starts_with("TiForth SQL Push group")
            });
            assert_eq!(
                routes.count(),
                0,
                "a TiForth route below the worker roots: {events:#?}"
            );
        }
        let mut rows = rows
            .iter()
            .map(|row| format!("{row:?}"))
            .collect::<Vec<_>>();
        rows.sort();
        assert_eq!(rows.len(), 37);
        results.push(rows);
    }
    assert_eq!(results[0], results[1]);
}

// The native V2 join's units (the fixture's join: `use_hash_join_v2`
// defaults on), which the route equals since B2 PR4: HashJoinV2Exec =
// build 700 + the probe's first chunk 32 (chunks of 32 rows here) + output
// 3311. Native V1 charges every probe row: 700 + 1000 + 3311 = 5011
// (`hashjoin_route_units` compares both with native). Before PR4 the
// route charged only the output (3311), as its driver before A1 (fork
// 74dfa041) did: its reads went through `Source::read`, which counts no
// read toward the join's Next. The other executors' units are unchanged.
#[cfg(feature = "tiforth")]
const HASHJOIN_UNITS: &str = r#"{
  "reordered": {"HashJoinV2Exec": 4043, "ProjectionExec": 26488, "TableReaderExecutor": 1700},
  "direct": {"HashJoinV2Exec": 4043, "TableReaderExecutor": 1700}
}"#;

/// Known difference J (#refine:#49, Colvin d68aded0): at the harness's
/// small quotas, the outcomes of the pull route, native at the harness's
/// projection concurrency (one worker, the parallel path) and native on
/// its serial path (projection concurrency 0), for the three statements of
/// the quota windows. Prints ranges of equal outcome from 4096 to 13312 in
/// steps of 32, and the four named quotas. Run with
/// `TIDB_TIFORTH_ENABLED=on`, one test thread.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the pull route switches set"]
fn small_quota_outcomes_against_the_native_serial_projection() {
    let mut fixture = Fixture::new();
    fixture.setup(
        &json!({"id":"meters","setup":["CREATE TABLE meter (a BIGINT, b BIGINT, v BIGINT, w BIGINT)",
        insert("meter", (0..32).map(|_| "(1,1,7,7)".to_owned()))]}),
    );
    let nullable_rows = (0..32).map(|i| {
        let v = if i % 3 == 1 { "NULL" } else { "6" };
        let w = if i % 3 == 2 { "NULL" } else { "7" };
        format!("(1,2,{v},{w})")
    });
    fixture.setup(&json!({"id":"meters/denials","setup":[insert("meter", nullable_rows)]}));
    // The `meter/prefix_64` table, as `quota_windows` builds it.
    let first = (0..32).map(|_| "(1,2,5,8)".to_owned());
    let second = (0..32).map(|i| {
        let v = if i % 3 == 0 { "NULL" } else { "5" };
        let w = if i % 3 == 1 { "NULL" } else { "8" };
        format!("(1,2,{v},{w})")
    });
    fixture.setup(&json!({"id":"meters/prefix","setup":[
        "CREATE TABLE meter_prefix (a BIGINT, b BIGINT, v BIGINT, w BIGINT)",
        insert("meter_prefix", first.chain(second))]}));
    let serial = |sql: &str, quota: i64| {
        let _native = crate::driver::begin_native_fixture(&fixture.session);
        let metrics = Arc::new(RUV2Metrics::new());
        let ctx = fixture.ctx(&json!({"quota":quota, "blacklist":["lt","gt"]}));
        let ctx = ctx.with_ruv2_metrics(Some(metrics.clone()));
        crate::driver::physical_builder::TEST_SERIAL_PROJECTION.with(|serial| serial.set(true));
        assert_eq!(ctx.statement_memory().quota(), quota);
        EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
        let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
        let outcome = collect_query(
            sql,
            &fixture,
            &ctx,
            false,
            &mut fields,
            &mut rows,
            &mut chunks,
        );
        crate::driver::physical_builder::TEST_SERIAL_PROJECTION.with(|serial| serial.set(false));
        let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
        assert_eq!(
            events
                .iter()
                .filter(|e| e.contains("TiForth experimental SQL "))
                .count(),
            0
        );
        let error = outcome.err().map(|err| err.to_mysql_error().code);
        let ru = executor_units(&metrics, "l2");
        ctx.statement_memory().finish_statement();
        json!({"error":error, "rows":rows.len(), "ru":ru})
    };
    let outcome = |attempt: &Attempt| json!({"error":attempt.error.as_ref().map(|e| e["code"].clone()), "rows":attempt.rows.len(), "ru":attempt.ru});
    let named = [10976, 12288, 12896, 13312];
    let mut report = json!({});
    for reference in ["meter/filter_64", "meter/nullable_64", "meter/prefix_64"] {
        let sql = super::bounded::go_case(reference)["sql"]
            .as_str()
            .unwrap()
            .to_owned();
        let mut ranges: Vec<Value> = vec![];
        let mut points = json!({});
        let (mut same_serial, mut quotas) = (0, 0);
        for quota in (4096..=13312).step_by(32) {
            let all = json!({"route":outcome(&Attempt::run(&fixture, &sql, quota)),
                             "native_parallel":outcome(&Attempt::run_on(&fixture, &sql, quota, true)),
                             "native_serial":serial(&sql, quota)});
            quotas += 1;
            for leg in ["route", "native_parallel", "native_serial"] {
                assert!(
                    matches!(all[leg]["error"].as_i64(), None | Some(8175)),
                    "{reference} {quota} {leg}: {}",
                    all[leg]
                );
            }
            let strip = |v: &Value| json!({"error":v["error"], "rows":v["rows"]});
            if strip(&all["route"]) == strip(&all["native_serial"]) {
                same_serial += 1;
            }
            if named.contains(&quota) {
                points[quota.to_string()] = all.clone();
            }
            match ranges.last_mut() {
                Some(last) if last["outcome"] == all => last["to"] = json!(quota),
                _ => ranges.push(json!({"from":quota, "to":quota, "outcome":all})),
            }
        }
        println!("J {reference} {sql}: route = native serial (error, rows) at {same_serial} of {quotas} quotas");
        report[reference] = json!({"sql":sql, "ranges":ranges, "named":points,
                                   "route_equals_native_serial":same_serial, "quotas":quotas});
    }
    println!("J report: {report}");
    if let Ok(path) = env::var("TIFORTH_UNIT_J_RESULT") {
        fs::write(path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    }
}

/// The keys of an `execution info` cell (`time:.., loops:.., cop_task:
/// {num:..}`), a key inside braces after its outer key and a dot
/// (`partial_worker.max`).
#[cfg(feature = "tiforth")]
fn execution_info_keys(info: &str) -> Vec<String> {
    let (mut parts, mut depth, mut start) = (vec![], 0i32, 0);
    for (at, byte) in info.bytes().enumerate() {
        match byte {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth -= 1,
            b',' if depth == 0 => {
                parts.push(&info[start..at]);
                start = at + 1;
            }
            _ => {}
        }
    }
    parts.push(&info[start..]);
    let mut keys = vec![];
    for part in parts {
        let (key, value) = part.split_once(':').unwrap_or((part, ""));
        let key = key.trim();
        if key.is_empty() {
            continue;
        }
        keys.push(key.to_owned());
        if let Some(inner) = value
            .trim()
            .strip_prefix('{')
            .and_then(|v| v.strip_suffix('}'))
        {
            keys.extend(
                execution_info_keys(inner)
                    .into_iter()
                    .map(|inner| format!("{key}.{inner}")),
            );
        }
    }
    keys
}

/// EXPLAIN ANALYZE of `sql` (`native`: on the native executors): each
/// operator's id, task, actRows, execution info and memory, and the
/// statement's events. `hashagg`: the HashAgg partial and final
/// concurrency, if not the fixture's.
#[cfg(feature = "tiforth")]
fn analyzed(
    fixture: &Fixture,
    sql: &str,
    native: bool,
    hashagg: Option<(usize, usize)>,
) -> (Vec<Value>, Vec<String>) {
    let _native = native.then(|| crate::driver::begin_native_fixture(&fixture.session));
    let ctx = route_stats_ctx(fixture, hashagg);
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("not a SELECT: {sql}");
    };
    let tidb_ast::QueryStmt::Select(select) = &*query else {
        panic!("not a SELECT: {sql}");
    };
    let format = crate::ExplainFormat::parse("row").unwrap();
    let ctx = ctx
        .with_in_explain_stmt(true)
        .with_in_explain_analyze_stmt(true)
        .with_explain_format(format);
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let (columns, rows) =
        crate::explain_analyze_select_stmt(select, &fixture.catalog, "test", &ctx, format).unwrap();
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    ctx.statement_memory().finish_statement();
    let slot = |name: &str| columns.iter().position(|(n, _)| n == name).unwrap();
    let operators = rows
        .iter()
        .map(|row| {
            let text = |name: &str| super::cell(&row[slot(name)]);
            json!({"id":text("id"), "task":text("task"), "actRows":text("actRows"),
                   "info":text("execution info"), "memory":text("memory")})
        })
        .collect();
    (operators, events)
}

/// The slow log's plans of `sql` run as an ordinary statement in a session
/// collecting execution info (`native`: on the native executors): the
/// binary plan (`Binary_plan`) and the encoded plan (`Plan`), each as the
/// operators' id, task, actRows, execution info and memory, and the
/// statement's events. The plans are rendered from the published
/// [`crate::PlanSource`] after the record set closed, as
/// `log_slow_query` renders them.
#[cfg(feature = "tiforth")]
fn slow_log_plans(
    fixture: &Fixture,
    sql: &str,
    native: bool,
    hashagg: Option<(usize, usize)>,
) -> (Vec<Value>, Vec<Value>, Vec<String>) {
    let _native = native.then(|| crate::driver::begin_native_fixture(&fixture.session));
    let sink = Arc::new(std::sync::Mutex::new(crate::ProcessPlanInfo::default()));
    let ctx = route_stats_ctx(fixture, hashagg)
        .with_executor_runtime_stats_source(Some(Arc::new(
            tidb_execdetails::runtime_stats::RuntimeStatsColl::new(None),
        )))
        .with_process_plan_info_sink(Arc::clone(&sink));
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
    collect_query(
        sql,
        fixture,
        &ctx,
        false,
        &mut fields,
        &mut rows,
        &mut chunks,
    )
    .unwrap();
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    let source = sink
        .lock()
        .unwrap()
        .plan_source
        .clone()
        .expect("no plan source published");
    let (encoded, binary) = source.render();
    ctx.statement_memory().finish_statement();
    // `row`: id, estRows, actRows, task, access object, execution info,
    // operator info, memory, disk.
    let binary = tidb_plancodec::decode_binary_plan_for_connection(&binary, "row", false)
        .unwrap()
        .into_iter()
        .map(|row| {
            assert_eq!(
                row.len(),
                9,
                "{sql}: binary plan without runtime stats: {row:?}"
            );
            json!({"id":row[0], "task":row[3], "actRows":row[2], "info":row[5], "memory":row[7]})
        })
        .collect();
    // depth, type_id, task, estRows, operator info, actRows, execution
    // info, memory, disk.
    let encoded =
        String::from_utf8(tidb_plancodec::decompress(encoded.as_bytes()).unwrap()).unwrap();
    let encoded = encoded
        .lines()
        .map(|line| {
            let field: Vec<&str> = line.split('\t').collect();
            assert_eq!(field.len(), 9, "{sql}: plan without runtime stats: {line}");
            json!({"id":field[1], "task":field[2], "actRows":field[5], "info":field[6], "memory":field[7]})
        })
        .collect();
    (binary, encoded, events)
}

/// `routed`'s operators against `native`'s, as #17 compares them: id,
/// task and actRows equal, the same execution info keys and Concurrency,
/// and memory `N/A` for the same operators.
#[cfg(feature = "tiforth")]
fn assert_route_stats(at: &str, native: &[Value], routed: &[Value]) {
    assert_eq!(native.len(), routed.len(), "{at}: {native:#?}\n{routed:#?}");
    for (native, routed) in native.iter().zip(routed) {
        let at = format!("{at} {}", native["id"]);
        for column in ["id", "task", "actRows"] {
            assert_eq!(routed[column], native[column], "{at}: {column}");
        }
        // A route root's `boundary` (its conversions) has no native counterpart.
        let keys = |op: &Value| {
            let mut keys = execution_info_keys(op["info"].as_str().unwrap());
            keys.retain(|key| key != "boundary" && !key.starts_with("boundary."));
            keys
        };
        assert!(
            !native["info"].as_str().unwrap().contains("boundary:"),
            "{at}: native {}",
            native["info"]
        );
        assert_eq!(
            keys(routed),
            keys(native),
            "{at}: execution info {} / {}",
            routed["info"],
            native["info"]
        );
        let concurrency = |op: &Value| {
            op["info"]
                .as_str()
                .unwrap()
                .split(", ")
                .find(|part| part.starts_with("Concurrency:"))
                .map(str::to_owned)
        };
        assert_eq!(
            concurrency(routed),
            concurrency(native),
            "{at}: Concurrency"
        );
        assert_eq!(
            routed["memory"] == "N/A",
            native["memory"] == "N/A",
            "{at}: memory {} / {}",
            routed["memory"],
            native["memory"]
        );
    }
}

/// The statement context of [`route_runtime_stats_match_native`]'s cases.
/// `hashagg`: a HashAgg partial and final concurrency; COUNT is then not
/// pushed to the coprocessor either (Go `IsPushDownEnabled` of the
/// aggregate's name), so the root HashAgg reads the TableScan itself, the
/// only reader the COUNT route takes.
#[cfg(feature = "tiforth")]
fn route_stats_ctx(fixture: &Fixture, hashagg: Option<(usize, usize)>) -> crate::StmtContext {
    let Some((partial, final_)) = hashagg else {
        return fixture.ctx(&json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"]}));
    };
    fixture
        .ctx(&json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt","count"]}))
        .with_hashagg_concurrency_values(partial, final_)
}

/// #17: with execution info collected (the default session), the TiForth
/// routes are taken, and EXPLAIN ANALYZE takes them as ordinary execution
/// does (R3). Each operator has the native id, task and actRows and the
/// native execution info keys (R1); a routed Projection registers the
/// native `Concurrency` (R2); an operator with a native memory tracker has
/// one (R4). A HashAgg route that replaces a parallel native HashAgg
/// registers its worker stats with the native keys (grouped, at HashAgg
/// concurrency 4). The slow log's `Binary_plan` and `Plan` of the
/// statement run ordinarily compare the same way. Loops, times and memory
/// amounts may differ (listed in
/// the adapter notes). Run with `TIDB_TIFORTH_ENABLED=on|off`; `TIFORTH_UNIT_ROUTE_STATS`
/// names a file for the observations.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the route switches set"]
fn route_runtime_stats_match_native() {
    let enabled = match env::var("TIDB_TIFORTH_ENABLED").as_deref() {
        Ok("on") => true,
        Ok("off") => false,
        other => panic!("expected TIDB_TIFORTH_ENABLED=on or off, got {other:?}"),
    };
    let fixture = route_fixture("meters/route-runtime-stats");
    let mut cases = vec![
        ("projection", "SELECT v + w, v FROM t", true, None),
        ("selection", "SELECT v FROM t WHERE a > 5", true, None),
        (
            "filter_projection",
            "SELECT v, a < b FROM t WHERE a > 5",
            true,
            None,
        ),
        (
            "selection_projection",
            "SELECT v + w FROM t WHERE a > 5",
            true,
            None,
        ),
        (
            "limit",
            "SELECT v, a < b FROM t WHERE a > 5 LIMIT 10",
            true,
            None,
        ),
        // A parallel native HashAgg (4 partial and 4 final workers) over
        // the TableScan: the enabled arm routes the COUNT.
        (
            "grouped_count_parallel",
            "SELECT /*+ HASH_AGG() */ a AS a, COUNT(*) AS n FROM t GROUP BY a",
            true,
            Some((4, 4)),
        ),
    ];
    // Whether the planner gives these the routed aggregate shape is not
    // asserted: their stats are compared either way.
    for (name, sql) in [
        ("count", "SELECT COUNT(v) FROM t"),
        ("grouped_count", "SELECT COUNT(v) FROM t GROUP BY a"),
        (
            "grouped_count_projection",
            "SELECT COUNT(*), a FROM t GROUP BY a",
        ),
    ] {
        cases.push((name, sql, false, None));
    }
    // A route's trace lines, or a route executor's open (the push route
    // prints no trace line of its own).
    let tiforth = |events: &[String]| {
        events
            .iter()
            .any(|event| event.starts_with("TiForth") || event.contains("::tiforth_sql_"))
    };
    let mut observed = json!({});
    for (name, sql, routed_shape, hashagg) in cases {
        let (native, native_events) = analyzed(&fixture, sql, true, hashagg);
        let (routed, routed_events) = analyzed(&fixture, sql, false, hashagg);
        assert!(
            !tiforth(&native_events),
            "{name}: the native control took a route: {native_events:#?}"
        );
        if !enabled {
            assert!(
                !tiforth(&routed_events),
                "{name}: a disabled statement took a route"
            );
        } else if routed_shape {
            assert!(
                tiforth(&routed_events),
                "{name}: no route taken: {routed_events:#?}\nnative plan: {native:#?}"
            );
        }
        if name == "grouped_count_parallel" {
            // The case is the parallel HashAgg's: native registers its
            // worker stats.
            assert!(
                native
                    .iter()
                    .any(|op| op["info"].as_str().unwrap().contains("partial_worker:{")),
                "{name}: no parallel native HashAgg: {native:#?}"
            );
        }
        assert_route_stats(&format!("{name} EXPLAIN ANALYZE"), &native, &routed);
        // Ordinary execution in a session collecting execution info: the
        // route EXPLAIN ANALYZE took, and the slow log's plans.
        let (native_binary, native_plan, native_plain_events) =
            slow_log_plans(&fixture, sql, true, hashagg);
        let (binary, plan, plain_events) = slow_log_plans(&fixture, sql, false, hashagg);
        assert!(
            !tiforth(&native_plain_events),
            "{name}: the native slow-log control took a route"
        );
        assert_eq!(
            tiforth(&plain_events),
            tiforth(&routed_events),
            "{name}: EXPLAIN ANALYZE route"
        );
        assert_route_stats(
            &format!("{name} slow-log Binary_plan"),
            &native_binary,
            &binary,
        );
        assert_route_stats(&format!("{name} slow-log Plan"), &native_plan, &plan);
        // The slow log's binary plan is EXPLAIN ANALYZE's operators.
        assert_eq!(
            binary.len(),
            routed.len(),
            "{name}: {binary:#?}\n{routed:#?}"
        );
        for (binary, analyzed) in binary.iter().zip(&routed) {
            assert_eq!(
                (&binary["id"], &binary["task"]),
                (&analyzed["id"], &analyzed["task"]),
                "{name}"
            );
        }
        observed[format!("{name}/slow_log")] = json!({"native_binary":native_binary, "binary":binary,
                                                      "native_plan":native_plan, "plan":plan});
        observed[name] = json!({"native":native, "routed":routed});
    }
    if let Ok(path) = env::var("TIFORTH_UNIT_ROUTE_STATS") {
        fs::write(path, serde_json::to_vec_pretty(&observed).unwrap()).unwrap();
    }
}

/// Go SelectionExec checks a full parent before the next physical row.
/// A rejected tail in the second chunk must defer reading the third chunk.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the pull route switches set"]
fn fused_selection_preserves_read_boundary() {
    for (parity, reads) in [(0, 2), (1, 3)] {
        let mut fixture = Fixture::new();
        let rows = (0..96).map(|i| format!("({},{i})", i % 2));
        fixture.setup(&json!({"id":"meters/fused-boundary","setup":[
            "CREATE TABLE t (a BIGINT, v BIGINT)", insert("t", rows)]}));
        // The constant keeps the fragment on the pull route
        // (`Binding::can_push`).
        let sql = if parity == 0 {
            "SELECT v, a < v, 1 FROM t WHERE a < 1"
        } else {
            "SELECT v, a < v, 1 FROM t WHERE a > 0"
        };
        let native = at_projection_concurrency(&fixture, sql, 1, true);
        let routed = at_projection_concurrency(&fixture, sql, 1, false);
        assert_eq!(native["chunks"], json!([32, 16]), "{sql}");
        assert_eq!(routed["chunks"], native["chunks"], "{sql}");
        assert_eq!(routed["rows"], native["rows"], "{sql}");
        let child = native_page_reads(&native, "::CopIndexUsageExec");
        let fused = route_page_reads(&routed, "FilterProjection");
        assert_eq!(child.first(), Some(&reads), "{sql} native {native}");
        assert_eq!(fused.first(), child.first(), "{sql} route {routed}");
    }
}

/// The plan ids of a plan's operators: the number after the last `_` of
/// an id (`Projection_4`, `└─Selection_7`, or the encoded plan's `3_4`).
#[cfg(feature = "tiforth")]
fn plan_id(op: &Value) -> &str {
    let id = op["id"].as_str().unwrap();
    id.rsplit_once('_').map_or(id, |(_, id)| id)
}

/// The `loops` of the operators with plan ids `ids` (execution info), each
/// present and with loops. The TableReader below a routed Selection has
/// one loop fewer than the native one on every Selection route: the native
/// SelectionExec asks its child again in the Next after the one that saw
/// its end; the route reads it to its end once.
#[cfg(feature = "tiforth")]
fn plan_loops(at: &str, operators: &[Value], ids: &[String]) -> Vec<(String, String)> {
    let loops: Vec<(String, String)> = operators
        .iter()
        .filter(|op| ids.iter().any(|id| id == plan_id(op)))
        .map(|op| {
            let info = op["info"].as_str().unwrap();
            let loops = info
                .split(", ")
                .find_map(|part| part.strip_prefix("loops:"));
            let loops = loops.unwrap_or_else(|| panic!("{at}: no loops in {op}"));
            (plan_id(op).to_owned(), loops.to_owned())
        })
        .collect();
    assert_eq!(
        loops.len(),
        ids.len(),
        "{at}: operators {ids:?} in {operators:#?}"
    );
    loops
}

/// A fused Selection and Projection on the pull route fills its parent's
/// chunk across its survivor pages, as the native batched SelectionExec
/// under the ProjectionExec it replaces fills it across child chunks (#17):
/// isolated survivors are gathered per input chunk. Each Next returns
/// the native rows, and the Selection's and the Projection's loops are the
/// native ones. Run with `TIDB_TIFORTH_ENABLED=on`.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the pull route switches set"]
fn fused_filter_projection_fills_chunks_as_native() {
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("on"));
    let fixture = route_fixture("meters/fused-sparse");
    // `a > 5` keeps the rows `i % 7 == 6` of every other 32-row block: 70
    // survivors, no two adjacent. The constant keeps the fragment on the
    // pull route (`Binding::can_push`).
    let sql = "SELECT v, a < b, 1 FROM t WHERE a > 5";
    let run = |native: bool, stats: bool| {
        let _native = native.then(|| crate::driver::begin_native_fixture(&fixture.session));
        let ctx = route_stats_ctx(&fixture, None);
        let ctx = if stats {
            ctx.with_executor_runtime_stats_source(Some(Arc::new(
                tidb_execdetails::runtime_stats::RuntimeStatsColl::new(None),
            )))
        } else {
            ctx
        };
        EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
        let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
        collect_query(
            sql,
            &fixture,
            &ctx,
            false,
            &mut fields,
            &mut rows,
            &mut chunks,
        )
        .unwrap();
        let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
        ctx.statement_memory().finish_statement();
        (rows, chunks, events)
    };
    for stats in [false, true] {
        let (native_rows, native_chunks, _) = run(true, stats);
        let (rows, chunks, events) = run(false, stats);
        assert!(
            events
                .iter()
                .any(|event| event.starts_with("TiForth SQL FilterProjection")),
            "stats={stats}: not the fused pull route: {events:#?}"
        );
        assert_eq!(native_chunks, [32, 32, 6], "stats={stats}: native chunks");
        assert_eq!(chunks, native_chunks, "stats={stats}: chunks");
        assert_eq!(rows, native_rows, "stats={stats}: rows");
    }
    let (native, _) = analyzed(&fixture, sql, true, None);
    let (routed, routed_events) = analyzed(&fixture, sql, false, None);
    assert!(
        routed_events
            .iter()
            .any(|event| event.starts_with("TiForth SQL FilterProjection")),
        "EXPLAIN ANALYZE: not the fused pull route: {routed_events:#?}"
    );
    assert_route_stats("fused sparse EXPLAIN ANALYZE", &native, &routed);
    // The Projection's and the Selection's plan ids.
    let ids: Vec<String> = native
        .iter()
        .filter(|op| {
            let id = op["id"].as_str().unwrap();
            id.contains("Projection_") || id.contains("Selection_")
        })
        .map(|op| plan_id(op).to_owned())
        .collect();
    assert_eq!(ids.len(), 2, "{native:#?}");
    let loops = |at: &str, native: &[Value], routed: &[Value]| {
        assert_eq!(
            plan_loops(at, routed, &ids),
            plan_loops(at, native, &ids),
            "{at} loops"
        );
    };
    loops("EXPLAIN ANALYZE", &native, &routed);
    let (native_binary, native_plan, _) = slow_log_plans(&fixture, sql, true, None);
    let (binary, plan, _) = slow_log_plans(&fixture, sql, false, None);
    loops("slow-log Binary_plan", &native_binary, &binary);
    loops("slow-log Plan", &native_plan, &plan);
}
