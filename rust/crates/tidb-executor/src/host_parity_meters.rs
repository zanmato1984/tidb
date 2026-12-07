//! RUv2 accounting at native and TiForth Selection/Projection handoffs.
use super::{EVENTS, Fixture, collect_query};
use serde_json::{Value, json};
use std::{env, fs, sync::Arc};
use tidb_execdetails::ruv2_metrics::{RUV2Metrics, format_ruv_2_metrics};

const NORMAL_QUOTA: i64 = 1 << 30;

struct Attempt {
    quota: i64,
    error: Option<Value>,
    rows: Vec<Value>,
    chunks: Vec<usize>,
    events: Vec<String>,
    refusal: Option<(u64, i64)>,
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
        let metrics = Arc::new(RUV2Metrics::new());
        let ctx = fixture
            .ctx(&json!({"quota":quota, "blacklist":["lt","gt"]}))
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
        let refusal = tidb_tiforth_statement::host_parity_take_refusal(&ctx.statement_memory());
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
            Self::Earlier | Self::AfterFirstSelection | Self::BeforeProjection => unreachable!(),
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
    assert!(bytes > 0);
    assert_eq!(probe.count_event("FilterProjection opened "), 1);
    let even = "PIPE_EVEN output_rows=32";
    let rejected = "PIPE_SINK_NEEDS_MORE output_rows=0";
    let projection = matches!(site, 0x4201 | 0x4202 | 0x4910 | 0x4911);
    if after_prefix {
        let reached = projection
            && selection == [even, even]
            && probe.count_event("pipe=projection input_rows=32 result=PIPE_EVEN output_rows=32")
                == 1
            && probe.count_event(" page=1 rows=32 reads=1 input_eof=false") == 1;
        return if reached {
            Stage::AfterPrefix
        } else {
            Stage::Earlier
        };
    }
    assert_eq!(probe.count_event("pipe=projection"), 0);
    let emitted = if condition == "v < w" {
        "SOURCE_PIPE_HAS_MORE output_rows=1"
    } else {
        even
    };
    match (site, selection.as_slice()) {
        (0x4904 | 0x4905, []) => Stage::Source,
        (0x4201, []) => Stage::FirstSelection,
        (0x4202, [first]) if *first == rejected => Stage::SelectionAfterReject,
        (_, [first, next]) if projection && *first == rejected && *next == emitted => Stage::Projection,
        _ => panic!("unclassified denial at {site:#x}: {:?}", probe.events),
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
) {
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
    for &target in targets {
        let (name, expected_ru) = target.case();
        let after_prefix = target == Stage::AfterPrefix;
        // Search native statement quotas separately for each handoff. The
        // allocation class and absolute boundary can differ between hosts.
        let (mut low, mut high) = (1, NORMAL_QUOTA);
        loop {
            assert!(low <= high, "no native quota reaches {name}");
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
                std::cmp::Ordering::Equal => {
                    assert_eq!(probe.ru, expected_ru, "{name} at quota {quota}");
                    if after_prefix {
                        assert_eq!(probe.chunks, [32]);
                        assert_eq!(probe.rows, control.rows[..32]);
                    }
                    cases[name] = probe.report();
                    break;
                }
            }
        }
    }
}

fn insert(table: &str, rows: impl Iterator<Item = String>) -> String {
    format!(
        "INSERT INTO {table} VALUES {}",
        rows.collect::<Vec<_>>().join(",")
    )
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
    let mut cases = json!({"native_overflow":native.report(),"rejected_eof":rejected.report()});

    if selected {
        let nullable_rows = (0..32).map(|i| {
            let v = if i % 3 == 1 { "NULL" } else { "6" };
            let w = if i % 3 == 2 { "NULL" } else { "7" };
            format!("(1,2,{v},{w})")
        });
        fixture.setup(&json!({"id":"meters/denials","setup":[insert("meter", nullable_rows)]}));
        check_denials(
            &fixture,
            "meter",
            "a < b",
            ("v", "w"),
            "meter/filter_64",
            &[Stage::Source, Stage::FirstSelection, Stage::Projection],
            &mut cases,
        );
        check_denials(
            &fixture,
            "meter",
            "v < w",
            ("a", "b"),
            "meter/nullable_64",
            &[Stage::SelectionAfterReject],
            &mut cases,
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
        check_denials(
            &fixture,
            "meter_prefix",
            "a < b",
            ("v", "w"),
            "meter/prefix_64",
            &[Stage::AfterPrefix],
            &mut cases,
        );
    }
    let result = json!({"host":"rust-tidb", "harness":"tidb-executor::host_parity::meters::selection_handoffs",
                       "allocator":if selected { "jemalloc" } else { "platform" }, "cases":cases});
    fs::write(
        env::var("TIFORTH_UNIT_METER_RESULT").unwrap(),
        serde_json::to_vec(&result).unwrap(),
    )
    .unwrap();
}
