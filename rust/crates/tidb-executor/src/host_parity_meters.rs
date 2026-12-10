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

/// The pull route's per-statement RUv2 detail and child reads are the same
/// whether its steps run on the waiting writer or off it. Run with
/// `TIFORTH_EXPERIMENT_SQL_PROJECTION=on TIFORTH_EXPERIMENT_SQL_SELECTION=on
/// TIFORTH_EXPERIMENT_SQL_PUSH=off`; `TIFORTH_UNIT_PULL_UNITS` names a file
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
        // Every child chunk fills the parent: each Next primes one read.
        (
            "selection_full",
            "SELECT v, w FROM pull WHERE a < b",
            json!({"ProjectionExec":6000,"SelectionExec":2000,"TableReaderExecutor":1000}),
            json!({"Selection":(2..=33).collect::<Vec<_>>(),
                   "Projection":(1..=32).collect::<Vec<_>>()}),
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
            let outcome = collect_query(sql, &fixture, &ctx, false, &mut fields, &mut rows, &mut chunks);
            let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
            crate::driver::run_steps_off_writer(false);
            ctx.statement_memory().finish_statement();
            assert!(outcome.is_ok(), "{name}: {:?}", outcome.err());
            assert!(
                events.iter().any(|event| event.starts_with("TiForth experimental SQL ")),
                "{name} runs on the pull route: {events:?}"
            );
            let detail = format_ruv_2_metrics(Some(&metrics), Default::default(), 0.0, 0.0);
            sites.push(json!({"rows":rows, "chunks":chunks, "ru":detail,
                              "executor_l2":executor_units(&metrics, "l2"), "events":events}));
        }
        assert_eq!(sites[0], sites[1], "{name}: inline and off the writer differ");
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
            let outcome = collect_query(sql, &fixture, &ctx, false, &mut fields, &mut rows, &mut chunks);
            let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
            crate::driver::run_steps_off_writer(false);
            ctx.statement_memory().finish_statement();
            assert!(outcome.is_ok(), "{name}: {:?}", outcome.err());
            assert!(
                events.iter().any(|event| event.starts_with("open_plan ") && event.ends_with("::SqlPush")),
                "{name} runs on the push route: {events:?}"
            );
            assert!(
                !events.iter().any(|event| event.starts_with("TiForth SQL Projection ")),
                "{name}: a step's event was recorded: {events:?}"
            );
            sites.push(json!({"rows":rows, "chunks":chunks, "events":events}));
        }
        assert_eq!(sites[0], sites[1], "{name}: inline and off the writer differ");
    }
}

/// Runs each statement with its steps inline and off the writer, and returns
/// what both runs agree on: rows, chunks, the RUv2 detail and its executor
/// units. `route` is the `open_plan` suffix the statement must open. The
/// reads of a `read_ahead` statement vary by run: its sites agree on all
/// but its reader's units and the RUv2 detail, and its case lists each
/// site's reader units (`site_reads`) for the caller to bound.
#[cfg(feature = "tiforth")]
fn route_units(fixture: &Fixture, route: &str, statements: &[(&str, &str)], read_ahead: &[&str], spec: Value) -> Value {
    let mut cases = json!({});
    for (name, sql) in statements {
        let mut sites = vec![];
        for off_writer in [false, true] {
            crate::driver::run_steps_off_writer(off_writer);
            let metrics = Arc::new(RUV2Metrics::new());
            let mut ctx_spec = json!({"quota":NORMAL_QUOTA, "blacklist":["lt","gt"]});
            ctx_spec.as_object_mut().unwrap().extend(spec.as_object().unwrap().clone());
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
            let outcome = collect_query(sql, fixture, &ctx, false, &mut fields, &mut rows, &mut chunks);
            let route_chunks = route_chunks(crate::driver::record_next_rows(false), route);
            let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
            crate::driver::run_steps_off_writer(false);
            ctx.statement_memory().finish_statement();
            assert!(outcome.is_ok(), "{name}: {:?}", outcome.err());
            assert!(
                events.iter().any(|event| event.starts_with("open_plan ") && event.ends_with(route)),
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
                    site["executor_l2"].as_object_mut().unwrap().remove("TableReaderExecutor").unwrap()
                })
                .collect();
            sites[0]["site_reads"] = json!(reads);
            sites[1]["site_reads"] = json!(reads);
        }
        assert_eq!(sites[0], sites[1], "{name}: inline and off the writer differ");
        cases[*name] = sites.swap_remove(0);
    }
    cases
}

// The rows of each non-empty `Next` result of the route's executor.
#[cfg(feature = "tiforth")]
fn route_chunks(next_rows: Vec<(String, usize)>, route: &str) -> Vec<usize> {
    next_rows.into_iter().filter(|(kind, _)| kind.ends_with(route)).map(|(_, rows)| rows).collect()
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
    let cases = route_units(&fixture, "::SqlPush", &[
        ("selection", "SELECT v, a < b FROM t WHERE a > 5"),
        ("limit", "SELECT v, a < b FROM t WHERE a > 5 LIMIT 10"),
        ("mapped", "SELECT c, v, c FROM (SELECT v, a < b AS c FROM t WHERE a > 5) s"),
        ("mapped_limit", "SELECT c, v, c FROM (SELECT v, a < b AS c FROM t WHERE a > 5) s LIMIT 10"),
    ], &[], json!({}));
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

// The plain window's input counts once, when its result is delivered on the
// session thread, wherever the read step runs. Units of the old driver
// (adapter fork 32a8f51c).
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the window route switch set"]
fn window_route_units() {
    let mut fixture = Fixture::new();
    let rows = (0..1000).map(|i| format!("({},{i},{})", i % 3, 7 * i - 500));
    fixture.setup(&json!({"id":"meters/window-units","setup":[
        "CREATE TABLE w (g BIGINT NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, id) CLUSTERED)",
        insert("w", rows)]}));
    let cases = route_units(&fixture, "::SqlPush", &[
        ("row_number", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM w ORDER BY g, id"),
        ("json_arrayagg", "SELECT g, id, JSON_ARRAYAGG(v) OVER (PARTITION BY g ORDER BY id ROWS BETWEEN 1 FOLLOWING AND 24 FOLLOWING) AS j FROM w ORDER BY g, id"),
        ("under_limit", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM w ORDER BY g, id LIMIT 40"),
        // A LIMIT on a page boundary: the writer's one take is a whole page.
        ("page_limit", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM w ORDER BY g, id LIMIT 32"),
    ], &["under_limit", "page_limit"], json!({}));
    let mut wide_fixture = Fixture::new();
    let rows = (0..10000).map(|i| format!("({},{i},{})", i % 3, 7 * i - 500));
    wide_fixture.setup(&json!({"id":"meters/window-wide-limit","setup":[
        "CREATE TABLE w (g BIGINT NOT NULL, id BIGINT NOT NULL, v BIGINT NULL, PRIMARY KEY (g, id) CLUSTERED)",
        insert("w", rows)]}));
    let wide = route_units(&wide_fixture, "::SqlPush", &[
        ("wide_limit", "SELECT g, id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM w ORDER BY g, id LIMIT 40"),
    ], &["wide_limit"], json!({"chunk_rows":1024}));
    // With chunks of 1024 rows the same LIMIT reads no more than the native
    // window either (2048 rows: two reader chunks), on both sites.
    assert_eq!(wide["wide_limit"]["route_chunks"], json!([40]));
    for reads in wide["wide_limit"]["site_reads"].as_array().unwrap() {
        assert!(reads.as_u64().unwrap() <= 2048, "wide_limit read {reads} rows");
    }
    if let Ok(path) = env::var("TIFORTH_UNIT_WINDOW_UNITS") {
        fs::write(path, serde_json::to_vec_pretty(&cases).unwrap()).unwrap();
    }
    let expected: Value = serde_json::from_str(WINDOW_UNITS).unwrap();
    for (name, units) in expected.as_object().unwrap() {
        assert_eq!(&cases[name]["executor_l2"], units, "{name}");
    }
    // The window fills each chunk across partitions as the native window
    // does (its chunks for these statements: 31 of 32 rows, then 8); under
    // a LIMIT it returns the rows asked for.
    let full = json!([[32; 31].as_slice(), &[8]].concat());
    assert_eq!(cases["row_number"]["route_chunks"], full);
    assert_eq!(cases["json_arrayagg"]["route_chunks"], full);
    assert_eq!(cases["under_limit"]["route_chunks"], json!([32, 8]));
    for reads in cases["under_limit"]["site_reads"].as_array().unwrap() {
        assert!(reads.as_u64().unwrap() <= NATIVE_UNDER_LIMIT_READS, "under_limit read {reads} rows");
    }
    // The native window reads 64 rows for it (TiForth off).
    assert_eq!(cases["page_limit"]["route_chunks"], json!([32]));
    for reads in cases["page_limit"]["site_reads"].as_array().unwrap() {
        assert!(reads.as_u64().unwrap() <= 64, "page_limit read {reads} rows");
    }
}

// The window routes run one task, as the serial native Sort and Window they
// replace (`tiforth_tasks`), so they are taken whatever the executor and
// projection concurrencies. A window concurrency above one plans a Shuffle
// only over a Sort (Go `optimizeByShuffle4Window`), whose workers take no
// route (`no_route_below_a_shuffle`); a window over an ordered reader stays
// serial and routed.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the window route switch set"]
fn window_routes_at_native_concurrency() {
    assert_eq!(env::var("TIFORTH_EXPERIMENT_SQL_WINDOW").as_deref(), Ok("on"));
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
            let routed = window == 1 || !sorts;
            let at = format!("{name} at {executor}/{projection}/{window}");
            assert_eq!(opened("open_plan ", "::SqlPush"), usize::from(routed), "{at}: {events:#?}");
            assert_eq!(opened("open ", "::ShuffleExec"), usize::from(!routed), "{at}: {events:#?}");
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
    let rows = (0..1000).map(|i| format!("({i},{},{},{})", i % 5 - 2, (i * 37) % 1000, if i % 7 == 0 { "NULL".to_string() } else { (13 * i - 400).to_string() }));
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
        assert_eq!(&cases[name]["executor_l2"], units, "{name}");
        // The window fills each chunk across partitions as the native
        // window does: 31 chunks of 32 rows, then 8.
        assert_eq!(cases[name]["route_chunks"], json!([[32; 31].as_slice(), &[8]].concat()), "{name}");
    }
}

#[cfg(feature = "tiforth")]
const PARTITION_WINDOW_UNITS: &str = r#"{
  "json_arrayagg": {"ProjectionExec": 7000, "TableReaderExecutor": 1000, "WindowExec": 2000},
  "wide_frame": {"ProjectionExec": 7000, "TableReaderExecutor": 1000, "WindowExec": 2000}
}"#;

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
  "under_limit": {"WindowExec": 80}
}"#;
// The native window's reads under the LIMIT (TiForth off). A TiForth run
// reads 64 or 96, on A3.1 as well: whether its producer read one more page
// before the writer's last take.
#[cfg(feature = "tiforth")]
const NATIVE_UNDER_LIMIT_READS: u64 = 96;

// HashJoin's native reads (A1: the same `Source::read`) count toward no
// executor's Next either, wherever the read step runs.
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
    let cases = route_units(&fixture, "::SqlHashJoin", &[
        ("reordered", "SELECT /*+ HASH_JOIN(l,r) */ r.id AS rid, l.k AS lk, l.id AS lid, r.k AS rk FROM lhs l JOIN rhs r ON l.k = r.k"),
        ("direct", "SELECT /*+ HASH_JOIN(l,r) */ * FROM lhs l JOIN rhs r ON l.k = r.k"),
    ], &[], json!({}));
    if let Ok(path) = env::var("TIFORTH_UNIT_HASHJOIN_UNITS") {
        fs::write(path, serde_json::to_vec_pretty(&cases).unwrap()).unwrap();
    }
    let expected: Value = serde_json::from_str(HASHJOIN_UNITS).unwrap();
    for (name, units) in expected.as_object().unwrap() {
        assert_eq!(&cases[name]["executor_l2"], units, "{name}");
    }
}

/// One statement at projection concurrency `projection` (the executor's
/// stays 1), on the pull route or (`native`) on the native executors: what
/// the writer received, the RUv2 executor units, the route's events and
/// the executors' non-empty Next results on the writer's thread.
#[cfg(feature = "tiforth")]
fn at_projection_concurrency(fixture: &Fixture, sql: &str, projection: usize, native: bool) -> Value {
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
    assert_eq!((ctx.executor_concurrency(), ctx.projection_concurrency()), (1, projection));
    let _native = native.then(|| crate::driver::begin_native_fixture(&fixture.session));
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
    crate::driver::record_next_rows(true);
    let outcome = collect_query(sql, fixture, &ctx, false, &mut fields, &mut rows, &mut chunks);
    let next_rows = crate::driver::record_next_rows(false);
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    ctx.statement_memory().finish_statement();
    assert!(outcome.is_ok(), "{sql} at {projection}: {:?}", outcome.err());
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
    let next_rows: Vec<(String, usize)> = serde_json::from_value(site["next_rows"].clone()).unwrap();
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
        .filter_map(|event| event.split(' ').find_map(|field| field.strip_prefix("reads=")))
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
/// `TIFORTH_EXPERIMENT_SQL_PROJECTION=on TIFORTH_EXPERIMENT_SQL_SELECTION=on
/// TIFORTH_EXPERIMENT_SQL_PUSH=off`; `TIFORTH_UNIT_PULL_CONCURRENCY` names a
/// file for the observations.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the pull route switches set"]
fn pull_route_at_native_concurrency() {
    assert_eq!(env::var("TIFORTH_EXPERIMENT_SQL_PROJECTION").as_deref(), Ok("on"));
    let fixture = route_fixture("meters/pull-concurrency");
    let events = |site: &Value| -> Vec<String> { serde_json::from_value(site["events"].clone()).unwrap() };
    let count = |site: &Value, needle: &str| events(site).iter().filter(|event| event.contains(needle)).count();
    // The Selection handoffs of the route's FilterProjection: their count
    // and rows. Several tasks record them in no fixed order.
    let handoffs = |site: &Value| -> Value {
        let rows: Vec<u64> = events(site)
            .iter()
            .filter(|event| event.contains(" stage ") && event.contains("pipe=selection"))
            .filter_map(|event| event.split(' ').find_map(|field| field.strip_prefix("output_rows=")))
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
            .filter_map(|event| event.split(' ').find_map(|field| field.strip_prefix("reads=")))
            .map(|reads| reads.parse().unwrap())
            .collect()
    };
    // The native ProjectionExec's child Nexts (non-empty) before each of
    // its results: it reads on the writer's thread, inside its Next.
    let native_page_reads = |site: &Value, child: &str| -> Vec<u64> {
        let next_rows: Vec<(String, usize)> = serde_json::from_value(site["next_rows"].clone()).unwrap();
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
        // A Projection that cannot report over a Selection: one FilterProjection.
        ("filter_projection", "SELECT v, a < b FROM t WHERE a > 5"),
        ("filter_projection_full", "SELECT w, a < b FROM t WHERE a < b"),
        // An overflow may report: a Selection fragment under the Projection.
        ("selection_projection", "SELECT v + w FROM t WHERE a > 5"),
        ("limit", "SELECT v + w, v FROM t LIMIT 100"),
    ] {
        let serial = at_projection_concurrency(&fixture, sql, 1, false);
        for projection in [2usize, 5] {
            let at = format!("{name} at {projection}");
            let native = at_projection_concurrency(&fixture, sql, projection, true);
            let routed = at_projection_concurrency(&fixture, sql, projection, false);
            assert_eq!(count(&native, "TiForth experimental SQL "), 0, "{at}");
            assert!(
                count(&routed, &format!(" tasks={projection}")) >= 1,
                "{at} runs {projection} tasks: {:#?}", events(&routed)
            );
            assert_eq!(routed["rows"], native["rows"], "{at}: rows");
            // One page per writer Next: a Projection over a native child
            // returns that child's chunks, as the native ProjectionExec. The
            // FilterProjection returns one page per Selection run at one
            // task already (not the native Selection's filled chunks).
            if name.starts_with("filter_projection") {
                assert_eq!(routed["chunks"], serial["chunks"], "{at}: chunks");
            } else {
                assert_eq!(routed["chunks"], native["chunks"], "{at}: chunks");
            }
            let routed_reads = page_reads(&routed);
            if matches!(name, "projection" | "limit") {
                // One page per child chunk; each task holds at most one
                // page the writer has not taken (its end's read included).
                for (page, reads) in routed_reads.iter().enumerate() {
                    assert!(*reads as usize <= page + 1 + projection, "{at}: {routed_reads:?}");
                }
            }
            if name == "limit" {
                let reads = |site: &Value| site["executor_l2"]["TableReaderExecutor"].as_i64().unwrap();
                assert!(reads(&routed) <= reads(&native), "{at}: read {} rows, native {}", reads(&routed), reads(&native));
                assert_eq!(routed["executor_l2"]["ProjectionExec"], native["executor_l2"]["ProjectionExec"], "{at}");
            } else {
                assert_eq!(routed["executor_l2"], native["executor_l2"], "{at}: units");
            }
            assert_eq!(handoffs(&routed), handoffs(&serial), "{at}: Selection handoffs");
            let child = if name == "limit" { "::LimitExec" } else { "::CopIndexUsageExec" };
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
            let p = if i % 50 == 7 { format!("{i}x") } else { (i % 9).to_string() };
            format!("('a','{}','{p}',{i})", if i % 2 == 0 { "a" } else { "ba" })
        });
        fixture.setup(&json!({"id":"meters/pull-warnings","setup":[
            "CREATE TABLE src (n VARCHAR(20), h VARCHAR(20), p VARCHAR(30), v BIGINT)", insert("src", rows)]}));
        fixture
    };
    // Session services: CAST(int AS DECIMAL) reads the statement's
    // value-cast state, GET_LOCK takes a lock and may suspend (its name
    // from a column: the planner folds GET_LOCK of constants). TiForth
    // evaluates such a projection on its first task only
    // (`Projection::requires_ordered_lane`): at several native workers it
    // stays native, with the native results; at one it takes the route.
    for (name, fixture, session) in [
        ("session", &fixture, "SELECT CAST(v AS DECIMAL(20,2)), w FROM t"),
        ("get_lock", &warned, "SELECT GET_LOCK(n, 0), v FROM src"),
    ] {
        for projection in [1usize, 2, 5] {
            let at = format!("{name} at {projection}");
            let native = at_projection_concurrency(fixture, session, projection, true);
            let routed = at_projection_concurrency(fixture, session, projection, false);
            assert_eq!(routed["rows"], native["rows"], "{at}: rows");
            assert_eq!(routed["chunks"], native["chunks"], "{at}: chunks");
            assert_eq!(routed["warnings"], native["warnings"], "{at}: warnings");
            let opened = count(&routed, "TiForth experimental SQL Projection opened ");
            let stays = count(&routed, " stays native: session services at ");
            assert_eq!((opened, stays), if projection == 1 { (1, 0) } else { (0, 1) }, "{at}: {:#?}", events(&routed));
            cases[&at] = json!({"opened":opened, "stays_native":stays, "chunks":routed["chunks"]});
        }
    }
    // Warnings at several tasks: the tasks report at once, so the
    // statement's warnings are the native ones in no fixed order. Under
    // the statement's warning cap they compare as a multiset; past it
    // (every row warns), by count. The native ProjectionExec's workers
    // report in no fixed order either.
    for (name, sql, capped) in [
        ("warnings", "SELECT LOCATE(n, h, p), v FROM src", false),
        ("warnings_every_row", "SELECT LOCATE(n, h, h), v FROM src", true),
    ] {
        for projection in [2usize, 5] {
            let at = format!("{name} at {projection}");
            let native = at_projection_concurrency(&warned, sql, projection, true);
            let routed = at_projection_concurrency(&warned, sql, projection, false);
            assert!(count(&routed, &format!(" tasks={projection}")) >= 1, "{at}: {:#?}", events(&routed));
            assert_eq!(routed["rows"], native["rows"], "{at}: rows");
            let sorted = |site: &Value| {
                let mut warnings = site["warnings"].as_array().unwrap().clone();
                warnings.sort_by_key(|warning| warning.to_string());
                warnings
            };
            let (routed_warnings, native_warnings) = (sorted(&routed), sorted(&native));
            assert!(!native_warnings.is_empty(), "{at}");
            assert_eq!(routed_warnings.len(), native_warnings.len(), "{at}: warning count");
            if capped {
                // One warning per row: past a cap the warnings kept depend
                // on their order, the count does not.
                if native_warnings.len() == 1000 {
                    assert_eq!(routed_warnings, native_warnings, "{at}: warnings (none dropped)");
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
/// side. Run with `TIFORTH_EXPERIMENT_SQL_PROJECTION=on
/// TIFORTH_EXPERIMENT_SQL_SELECTION=on` and the push switch on or off;
/// `TIFORTH_UNIT_PULL_LIMIT` names a file for the observations.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the pull route switches set"]
fn route_limit_reads_at_native_concurrency() {
    assert_eq!(env::var("TIFORTH_EXPERIMENT_SQL_PROJECTION").as_deref(), Ok("on"));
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
        ("projection_limit_100", &fixture, "SELECT v + w, v FROM t WHERE a > 0 LIMIT 100"),
        ("projection_limit_40", &fixture, "SELECT v + w, v FROM t WHERE a > 0 LIMIT 40"),
        ("filter_projection_limit_100", &fixture, "SELECT w, a < b FROM t WHERE a > 0 LIMIT 100"),
        ("filter10_projection_limit_500", &filtered, "SELECT v + k, v FROM p WHERE v < 100 LIMIT 500"),
        ("filter10_filter_projection_limit_500", &filtered, "SELECT k, v < k FROM p WHERE v < 100 LIMIT 500"),
    ] {
        for projection in [2usize, 5] {
            let at = format!("{name} at {projection}");
            let native = at_projection_concurrency(fixture, sql, projection, true);
            let routed = at_projection_concurrency(fixture, sql, projection, false);
            assert_eq!(routed["rows"], native["rows"], "{at}: rows");
            let events: Vec<String> = serde_json::from_value(routed["events"].clone()).unwrap();
            let opened: Vec<&String> = events.iter().filter(|event| event.contains(" opened ")).collect();
            let rows = |site: &Value| site["executor_l2"]["TableReaderExecutor"].as_i64().unwrap_or(0);
            // The native Limit lies under the Projection, and so under the
            // route's read-ahead: it reads no row more than native.
            assert!(rows(&routed) <= rows(&native), "{at}: read {} rows, native {}", rows(&routed), rows(&native));
            let child = ["::LimitExec", "::SelectionExec", "::CopIndexUsageExec"]
                .into_iter()
                .find(|child| !native_page_reads(&native, child).iter().all(|reads| *reads == 0))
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
// Shuffle whose workers each build their own StreamAgg; the StreamAgg route
// took every one of them (one TiForth run per worker thread). At
// concurrency 1 the same statement still takes the route.
#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run with the stream agg route switch set"]
fn no_route_below_a_shuffle() {
    assert_eq!(env::var("TIFORTH_EXPERIMENT_SQL_STREAM_AGG").as_deref(), Ok("on"));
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
        collect_query(sql, &fixture, &ctx, false, &mut fields, &mut rows, &mut chunks).unwrap();
        let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
        ctx.statement_memory().finish_statement();
        let opened = |name: &str| {
            events.iter().filter(|event| event.starts_with("open ") && event.contains(name)).count()
        };
        if concurrency == 1 {
            assert_eq!(opened("::ShuffleExec"), 0, "{events:#?}");
            assert_eq!(opened("::SqlCountExec"), 1, "{events:#?}");
        } else {
            assert_eq!(opened("::ShuffleExec"), 1, "{events:#?}");
            assert_eq!(opened("::StreamAggExec"), concurrency, "{events:#?}");
            assert_eq!(opened("::SqlCountExec"), 0, "a TiForth route below the Shuffle");
        }
        let mut rows = rows.iter().map(|row| format!("{row:?}")).collect::<Vec<_>>();
        rows.sort();
        assert_eq!(rows.len(), 37);
        results.push(rows);
    }
    assert_eq!(results[0], results[1]);
}

// The units before A1 (fork 74dfa041), whose driver read on its own lanes;
// its rows, chunks and whole RUv2 detail were the same too. The runner of A1
// (main, fork 32a8f51c) also counted the reads its writer ran inline toward
// the join's Next: HashJoinV1Exec 5011 (direct) and 4331 (reordered).
#[cfg(feature = "tiforth")]
const HASHJOIN_UNITS: &str = r#"{
  "reordered": {"HashJoinV1Exec": 3311, "ProjectionExec": 26488, "TableReaderExecutor": 1700},
  "direct": {"HashJoinV1Exec": 3311, "TableReaderExecutor": 1700}
}"#;
