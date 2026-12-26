//! Host unit-test overlay for the pinned Rust TiDB executor.
#[path = "host_parity_count_quota.rs"]
mod count_quota;
#[path = "host_parity_locate_resources.rs"]
mod locate_resources;

use crate::{driver, StmtContext};
use serde_json::{json, Value};
use std::{cell::RefCell, collections::HashMap, env, fmt, fs};
use tidb_datatype::{Datum, FieldType};
use tidb_driver_error::DriverError;
use tidb_infoschema::SessionExtendedInfoSchema;
use tidb_planner::{find_best_task::coster::CostEnv, stmt_ctx::PlannerStmtCtx};
use tidb_store_driver_txn::cluster_storage_test_util::SharedMemStorage;
use tidb_vardef::OomAction;
use tidb_variable::mem_quota::{SessionMemory, StatementMemory};

#[path = "host_parity_bounded_history.rs"]
pub(crate) mod bounded_history;
#[path = "host_parity_concurrent_locate.rs"]
mod concurrent_locate;
#[path = "host_parity_declared_receipt.rs"]
mod declared_receipt;
#[path = "host_parity_legacy.rs"]
mod legacy;
#[path = "host_parity_locate_scan.rs"]
mod locate_scan;
#[path = "host_parity_meter_queries.rs"]
mod meter_queries;
#[path = "host_parity_statement_replay.rs"]
mod statement_replay;

// Use the same allocator as the corresponding Rust TiDB binary in each build.
#[cfg(feature = "tiforth-jemalloc")]
#[global_allocator]
static GLOBAL_ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[cfg(feature = "tiforth")]
#[path = "host_parity_products.rs"]
mod products;

thread_local! {
    static RETAINED: RefCell<Value> = const { RefCell::new(Value::Null) };
    static EVENTS: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
}

thread_local! {
    // Set while a host worker runs a statement's TiForth step, so the step's
    // events reach the statement's recorder instead of the worker's own.
    static FORWARD: RefCell<Option<Forward>> = const { RefCell::new(None) };
}

/// Events of one statement recorded on host workers, in the order they occur.
pub(crate) type Forward = std::sync::Arc<std::sync::Mutex<Vec<String>>>;

/// A nested step that discards events must clear only its own buffer.
/// Steps that keep events share the parent buffer to preserve their order.
pub(crate) fn forward(keep_events: bool) -> Option<Forward> {
    FORWARD.with_borrow(|parent| match parent {
        Some(buffer) if keep_events => Some(buffer.clone()),
        Some(_) => Some(Forward::default()),
        None => recording().then(Forward::default),
    })
}

/// Runs `f` with this thread's events going to `forward`.
pub(crate) fn with_forward<R>(forward: Option<&Forward>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Forward>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORWARD.set(self.0.take());
        }
    }
    let _restore = Restore(FORWARD.replace(forward.cloned()));
    f()
}

/// Moves the events recorded on host workers into this thread's recorder.
pub(crate) fn flush_forward(forward: Option<&Forward>) {
    let Some(forward) = forward else { return };
    let events = std::mem::take(&mut *forward.lock().unwrap());
    for event in events {
        push_event(event);
    }
}

fn push_event(event: String) {
    if let Some(forward) = FORWARD.with_borrow(Clone::clone) {
        forward.lock().unwrap().push(event);
        return;
    }
    EVENTS.with_borrow_mut(|events| {
        if let Some(events) = events {
            events.push(event);
        }
    });
}

pub(crate) fn observed(name: &str) {
    if FORWARD.with_borrow(Option::is_some) || recording() {
        push_event(format!("open {name}"));
    }
}

pub(crate) fn trace(message: fmt::Arguments<'_>) {
    #[cfg(feature = "tiforth")]
    mark_grants(message);
    if FORWARD.with_borrow(Option::is_some) || recording() {
        push_event(message.to_string());
    }
}

/// While set: the statement whose recorded grants each trace marks, and the
/// marks, as `(grants recorded before the trace, trace)` in trace order. A
/// trace runs on whichever thread runs the step: the marks are global.
#[cfg(feature = "tiforth")]
static GRANT_MARKS: std::sync::Mutex<Option<(StatementMemory, Vec<(usize, String)>)>> =
    std::sync::Mutex::new(None);

#[cfg(feature = "tiforth")]
fn mark_grants(message: fmt::Arguments<'_>) {
    let mut marks = GRANT_MARKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some((statement, marks)) = marks.as_mut() else {
        return;
    };
    if let Some(grants) = tidb_tiforth_statement::host_parity_recorded_grants(statement) {
        marks.push((grants, message.to_string()));
    }
}

/// Marks the grants `statement` records (`host_parity_record_grants`) with
/// each trace until [`take_grant_marks`].
#[cfg(feature = "tiforth")]
pub(crate) fn mark_grants_of(statement: &StatementMemory) {
    let mut marks = GRANT_MARKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(marks.is_none(), "grant marks already taken for a statement");
    *marks = Some((statement.clone(), Vec::new()));
}

#[cfg(feature = "tiforth")]
pub(crate) fn take_grant_marks() -> Vec<(usize, String)> {
    let marks = GRANT_MARKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    marks.expect("grant marks not taken").1
}

pub(crate) fn recording() -> bool {
    EVENTS.with_borrow(|events| events.is_some())
}

/// Runs `f` with this thread's events recorded, as a host parity statement
/// records them, and returns them.
pub(crate) fn record_events<R>(f: impl FnOnce() -> R) -> (R, Vec<String>) {
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let result = f();
    (
        result,
        EVENTS.with_borrow_mut(|events| events.take().unwrap_or_default()),
    )
}

/// Whether a case's route expectations are asserted: they are written for
/// the harness's own concurrency. Under `TIFORTH_UNIT_CONCURRENCY` the
/// routes a case takes are recorded (`route`, `route_evidence`) and its
/// results compared with the disabled arm instead (#refine:#49 B2).
fn route_checks() -> bool {
    std::env::var_os("TIFORTH_UNIT_CONCURRENCY").is_none()
}

fn check_shared_opens(events: &[String], expected: &[&str], label: &str) -> usize {
    let mut planned = HashMap::new();
    let mut opened = HashMap::new();
    let mut pushed = Vec::new();
    for event in events {
        if let Some(node) = event.strip_prefix("plan ") {
            let (id, kind) = node.split_once(' ').unwrap();
            planned.entry(id).or_insert(kind);
        } else if let Some(executor) = event.strip_prefix("open_plan ") {
            let (id, kind) = executor.split_once(' ').unwrap();
            if kind.ends_with("::tiforth_sql_push::SqlPush") {
                // The push route logs no stage open of its own: its
                // Selection and Projection run as one push executor.
                pushed.push(id);
            } else if kind.contains("::tiforth_sql_") {
                assert!(
                    opened.insert(id, kind).is_none(),
                    "{label}: repeated shared open for physical node {id}"
                );
            }
        }
    }
    let mut actual = Vec::new();
    let mut witnesses = Vec::new();
    // The members a HashAgg's segment runs below and above it.
    let mut members = Vec::new();
    for &id in &pushed {
        actual.push("Push");
        witnesses.push(("Push", id));
    }
    for event in events {
        let Some((stage, details)) = event
            .strip_prefix("TiForth experimental SQL ")
            .and_then(|line| line.split_once(" opened "))
        else {
            continue;
        };
        let id_for = |role: &str, kinds: &[&str]| {
            let id = details
                .split_whitespace()
                .filter_map(|entry| entry.split_once('='))
                .filter_map(|(key, id)| (key == role).then_some(id))
                .last()
                .unwrap_or_else(|| panic!("{label}: missing {role} in {event}"));
            assert!(
                planned.get(id).is_some_and(|kind| kinds.contains(kind)),
                "{label}: {event} does not name a physical {kinds:?} node, {planned:?}"
            );
            id
        };
        // The plan nodes a segment runs, from the lowest up: a trace names
        // each by its kind.
        let nodes: Vec<_> = details
            .split_whitespace()
            .filter_map(|entry| entry.split_once('='))
            .filter_map(|(key, id)| {
                let (name, kinds): (_, &[_]) = match key {
                    "selection" => ("Selection", &["Selection"]),
                    "projection" => ("Projection", &["Projection", "ColumnMapping"]),
                    "limit" => ("Limit", &["Limit"]),
                    _ => return None,
                };
                assert!(
                    planned.get(id).is_some_and(|kind| kinds.contains(kind)),
                    "{label}: {event} does not name a physical {kinds:?} node, {planned:?}"
                );
                Some((name, id))
            })
            .collect();
        let fragment_root = || {
            let &(_, root) = nodes
                .last()
                .unwrap_or_else(|| panic!("{label}: no member in {event}"));
            (root, "::tiforth_sql_projection::SqlFragment")
        };
        let (owner, implementation) = match stage {
            // One executor runs the segment, at its root's node.
            "COUNT" | "HashAgg" => {
                id_for("aggregate", &["HashAgg"]);
                members.extend(nodes.iter().map(|&(name, _)| name));
                let root = id_for(
                    "root",
                    &[
                        "HashAgg",
                        "Selection",
                        "Projection",
                        "ColumnMapping",
                        "Limit",
                    ],
                );
                (root, "::tiforth_sql_count::SqlCountExec")
            }
            // The StreamAgg route logs its bound operator.
            "OrderedAgg" | "ScalarAgg" => (
                id_for("aggregate", &["StreamAgg"]),
                "::tiforth_sql_count::SqlCountExec",
            ),
            "CountProjection" => {
                let aggregate = id_for("aggregate", &["HashAgg"]);
                let projection = id_for("projection", &["Projection", "ColumnMapping"]);
                assert_ne!(
                    aggregate, projection,
                    "{label}: fused COUNT and Projection IDs"
                );
                (projection, "::tiforth_sql_count::SqlCountExec")
            }
            // A chain of members is one stage, which its label names.
            "Selection" | "Projection" | "FilterProjection" | "Limit" => fragment_root(),
            _ => panic!("{label}: unknown shared stage {stage}"),
        };
        assert!(
            opened
                .remove(owner)
                .is_some_and(|kind| kind.ends_with(implementation)),
            "{label}: {stage} at {owner} has no matching successful executor, {events:?}"
        );
        if stage == "CountProjection" {
            actual.extend(["COUNT", "Projection"]);
        } else {
            actual.push(stage);
        }
        witnesses.push((stage, owner));
    }
    assert!(
        opened.is_empty(),
        "{label}: unaccounted shared executor opens {opened:?}"
    );
    actual.extend(members);
    actual.sort_unstable();
    let mut expected = expected.to_vec();
    expected.sort_unstable();
    if !route_checks() {
        return witnesses.len();
    }
    assert_eq!(
        actual, expected,
        "{label}: actual stages and plan IDs {witnesses:?}"
    );
    witnesses.len()
}

fn read_fixture(key: &str) -> Value {
    serde_json::from_slice(&fs::read(env::var(key).unwrap()).unwrap()).unwrap()
}

fn cell(value: &Datum) -> Value {
    match value {
        Datum::Null => Value::Null,
        Datum::Int(n) => json!(n),
        Datum::UInt(n) => json!(n),
        _ => {
            json!(String::from_utf8(value.to_bytes().expect("print result")).expect("UTF8 result"))
        }
    }
}

fn field((name, ty): &(String, FieldType)) -> Value {
    json!({"name":name, "type":ty.code().mysql_type(), "flags":ty.flags(), "flen":ty.flen(),
           "decimal":ty.decimal(), "charset":ty.charset_name(), "collation":ty.collation_name()})
}

fn values(rows: &[Vec<Datum>]) -> Vec<Value> {
    rows.iter()
        .map(|r| Value::Array(r.iter().map(cell).collect()))
        .collect()
}

#[cfg(feature = "tiforth")]
pub(crate) fn retained(
    origin_before: i64,
    origin_after: i64,
    other_before: i64,
    other_after: i64,
    value: i64,
    cross_thread: bool,
) {
    RETAINED.with_borrow_mut(|r| *r = json!({"origin_before":origin_before, "origin_after":origin_after,
        "other_before":other_before, "other_after":other_after, "retained_value":value, "released_on_other_thread":cross_thread}));
}

fn scan_values(rows: &[Vec<Datum>], spec: &Value) -> Vec<Value> {
    let byte_columns = spec["scan_byte_columns"].as_u64().unwrap_or(0) as usize;
    if byte_columns == 0 {
        return values(rows);
    }
    rows.iter()
        .map(|row| {
            Value::Array(
                row.iter()
                    .enumerate()
                    .map(|(slot, value)| {
                        if slot < byte_columns && !value.is_null() {
                            let bytes = value
                                .get_binary_string_encoded()
                                .expect("encoded scan column");
                            json!(tidb_tablecodec::table_key::hex(&bytes))
                        } else {
                            cell(value)
                        }
                    })
                    .collect(),
            )
        })
        .collect()
}

fn context(store: &SharedMemStorage, spec: &Value) -> StmtContext {
    statement(
        store,
        spec,
        StatementMemory::new(1 << 30, OomAction::Cancel, 1),
        false,
    )
}

/// The concurrency a case runs under (#refine:#49 B2), from
/// `TIFORTH_UNIT_CONCURRENCY`; returns the HashAgg partial and final
/// concurrency.
/// - unset: the harness's own: executor, projection and HashAgg at 1 (a
///   case's `concurrency` sets the executor's), the planner's defaults for
///   the rest.
/// - `default`: TiDB's defaults: `tidb_executor_concurrency` 5, which the
///   per-operator values left at -1 resolve to; stream agg and merge join
///   1; the optimized HashJoin.
/// - `mixed`: each at a value of its own, the V1 HashJoin.
fn concurrency_config(env: &mut CostEnv) -> (usize, usize) {
    let config = std::env::var("TIFORTH_UNIT_CONCURRENCY").ok();
    let (executor, projection, hashagg, hash_join, window, stream_agg, merge_join, v2) =
        match config.as_deref() {
            None => return (1, 1),
            Some("default") => (5, 5, (5, 5), 5, 5, 1, 1, true),
            Some("mixed") => (3, 2, (4, 1), 6, 4, 5, 2, false),
            Some(other) => panic!("TIFORTH_UNIT_CONCURRENCY={other}: expected default or mixed"),
        };
    env.session.union_concurrency = executor as f64;
    env.session.projection_concurrency = projection as f64;
    env.session.hashagg_final_concurrency = hashagg.1 as f64;
    env.session.hash_join_concurrency = hash_join as f64;
    env.session.shuffle_options.window_concurrency = window;
    env.session.shuffle_options.stream_agg_concurrency = stream_agg;
    env.session.shuffle_options.merge_join_concurrency = merge_join;
    env.session.use_hash_join_v2 =
        v2 && tidb_executor_join_joinversion::is_hash_join_v2_supported();
    hashagg
}

fn statement(
    store: &SharedMemStorage,
    spec: &Value,
    memory: StatementMemory,
    write: bool,
) -> StmtContext {
    let mut env = CostEnv::default();
    env.session.union_concurrency = spec["concurrency"].as_f64().unwrap_or(1.0);
    env.session.projection_concurrency = 1.0;
    let hashagg = concurrency_config(&mut env);
    let blacklist: HashMap<_, _> = spec["blacklist"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|name| (name.as_str().unwrap().to_owned(), 1))
        .collect();
    let ctx = if write {
        let ignore = spec["sql"]
            .as_str()
            .is_some_and(|s| s.starts_with("INSERT IGNORE"));
        StmtContext::for_dml_with_memory(
            true,
            spec["strict"].as_bool().unwrap_or(true),
            ignore,
            memory,
        )
        .with_statement_class(tidb_sessionctx::StatementClass::Insert)
    } else {
        StmtContext::for_query_with_memory(memory)
    };
    let chunk_rows = spec["chunk_rows"].as_u64().unwrap_or(32) as usize;
    // Chunks start at `chunk_rows` and may grow to `max_chunk_rows`.
    let max_chunk_rows = spec["max_chunk_rows"]
        .as_u64()
        .map_or(chunk_rows, |rows| rows as usize);
    let mut ctx = ctx
        .with_optimizer_cost_env(env)
        .with_hashagg_concurrency(hashagg.0, hashagg.1)
        .with_projection_push_down(false)
        .with_executor_chunk_sizes(chunk_rows, max_chunk_rows)
        .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
        .with_new_collation_enabled(true)
        .with_pushdown_blacklists((blacklist.into(), Default::default()))
        .with_tmp_storage_on_oom(spec["spill"] == true)
        .with_txn_store(Box::new(store.clone()));
    if spec["truncate_error"] == true {
        ctx = ctx.with_truncate_level(tidb_exprctx::ErrorLevel::Error);
    }
    if !spec["fetch"].is_null() || spec["prepared"] == true {
        ctx = ctx.with_prepared_params(vec![].into());
    }
    ctx
}

#[test]
#[ignore = "run in a fresh process with TIDB_TIFORTH_ENABLED=bad"]
fn invalid_tiforth_setting_is_an_error_before_embedded_execution() {
    use tidb_config::config_tree::config::Config;
    assert_eq!(env::var("TIDB_TIFORTH_ENABLED").as_deref(), Ok("bad"));
    let expected = r#"TIDB_TIFORTH_ENABLED must be on or off, got "bad""#;
    let mut config = Config::default();
    assert_eq!(config.valid().unwrap_err(), expected);
    let fixture = Fixture::new();
    let ctx = fixture.ctx(&Value::Null);
    let err = collect_query(
        "SELECT 1",
        &fixture,
        &ctx,
        false,
        &mut Vec::new(),
        &mut Vec::new(),
        &mut Vec::new(),
    )
    .unwrap_err();
    assert!(err.to_string().contains(expected), "{err}");
}

struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: SharedMemStorage,
    session: SessionMemory,
}

impl Fixture {
    fn new() -> Self {
        Self::with_spill_path(std::env::var_os("TIFORTH_UNIT_SPILL_PATH").map(Into::into))
    }

    /// A fixture whose Session spills to `path`, when given.
    fn with_spill_path(path: Option<std::path::PathBuf>) -> Self {
        let mut session = SessionMemory::new(1 << 30, OomAction::Cancel, 1);
        if let Some(path) = path {
            use tidb_spill_storage::{SpillStorage, SpillStorageSpec};
            let storage = SpillStorage::open(SpillStorageSpec {
                path: path.into(),
                quota_bytes: std::env::var("TIFORTH_UNIT_SPILL_QUOTA").map_or(-1, |value| {
                    value.parse().expect("native temporary space quota")
                }),
                encryption: std::env::var("TIFORTH_UNIT_SPILL_ENCRYPTION")
                    .unwrap_or_else(|_| "plaintext".into())
                    .parse()
                    .expect("native temporary space encryption"),
            })
            .expect("configured Session temporary storage");
            session = session.with_spill_storage(std::sync::Arc::new(storage));
        }
        Self {
            catalog: tidb_infoschema_perfschema::mock_catalog(),
            store: SharedMemStorage::default(),
            session,
        }
    }

    fn setup(&mut self, spec: &Value) {
        for statement in spec["setup"].as_array().unwrap() {
            let sql = statement.as_str().unwrap();
            if sql.starts_with("CREATE TABLE") {
                crate::run_create_table_on(sql, &mut self.catalog).unwrap();
            } else {
                crate::run_insert_on(sql, &mut self.catalog, &context(&self.store, &Value::Null))
                    .unwrap_or_else(|e| panic!("setup {}: {e:?}", spec["id"]));
            }
        }
        // SQL cannot store a NULL under NOT NULL. Like the Go record, declare
        // the column NOT NULL after the insert so the scan reads a physical
        // NULL under that declaration. ColumnInfo is shared with TableInfo,
        // and table_mut_in drops the planner's schema view.
        // See docs/requirements.md#declared-not-null-at-host-receipt.
        for column in spec["declare_not_null"].as_array().into_iter().flatten() {
            let (table, name) = column.as_str().unwrap().split_once('.').unwrap();
            let Some(tidb_infoschema::TableEntry::Kv(entry)) = self
                .catalog
                .table_mut_in(tidb_infoschema::DEFAULT_DATABASE, table)
            else {
                panic!("setup {}: {table} is not storage-backed", spec["id"]);
            };
            let column = entry
                .columns()
                .iter()
                .find(|column| column.info.read().name.lowercase() == name)
                .unwrap_or_else(|| panic!("setup {}: missing column {table}.{name}", spec["id"]));
            column
                .info
                .write()
                .field_type
                .add_flags(tidb_datatype::FieldTypeFlags::NOT_NULL);
        }
    }

    fn ctx(&self, spec: &Value) -> StmtContext {
        self.session.configure(
            spec["quota"].as_i64().unwrap_or(1 << 30),
            OomAction::Cancel,
            false,
        );
        statement(
            &self.store,
            spec,
            self.session.statement(),
            spec["write"] == true,
        )
    }
}

/// `ctx` on the native executors when `native`, else as the process's
/// TiForth switch has it.
fn natively(ctx: StmtContext, native: bool) -> StmtContext {
    if native {
        ctx.with_tiforth_enabled(false)
    } else {
        ctx
    }
}

fn collect_query(
    sql: &str,
    fixture: &Fixture,
    ctx: &StmtContext,
    cursor: bool,
    fields: &mut Vec<Value>,
    rows: &mut Vec<Value>,
    chunks: &mut Vec<usize>,
) -> Result<(usize, bool), DriverError> {
    collect_query_with_fetch_size(sql, fixture, ctx, cursor.then_some(7), fields, rows, chunks)
}

fn collect_query_with_fetch_size(
    sql: &str,
    fixture: &Fixture,
    ctx: &StmtContext,
    fetch_size: Option<isize>,
    fields: &mut Vec<Value>,
    rows: &mut Vec<Value>,
    chunks: &mut Vec<usize>,
) -> Result<(usize, bool), DriverError> {
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql)? else {
        panic!("not a SELECT: {sql}")
    };
    let mut rs =
        driver::open_query_meta_stmt_with_physical(&query, None, &fixture.catalog, "test", ctx)?;
    fields.extend(rs.columns().iter().map(field));
    let types: Vec<_> = rs.columns().iter().map(|(_, ty)| ty.clone()).collect();
    let mut batch = rs.new_chunk();
    let mut reads = 0;
    let detached = fetch_size.and_then(|size| rs.try_detach().map(|result| (size, result)));
    let cursor_detached = detached.is_some();
    if let Some((fetch_size, result)) = detached {
        // A detachable record set can stream cursor pages after execution.
        let tracker = tidb_session_cursor::CursorTracker::new();
        let handle = tracker.new_cursor(tidb_session_cursor::State { start_ts: 0 });
        let id = handle.id();
        let mut detached = crate::staticrecordset::wrap_record_set_with_cursor(handle, result);
        loop {
            batch.set_required_rows(fetch_size, 32);
            reads += 1;
            detached.next(&mut batch)?;
            if batch.num_rows() == 0 {
                break;
            }
            chunks.push(batch.num_rows());
            rows.extend((0..batch.num_rows()).map(|idx| {
                Value::Array(
                    batch
                        .get_row(idx)
                        .get_datum_row(&types)
                        .iter()
                        .map(cell)
                        .collect(),
                )
            }));
        }
        detached.close()?;
        assert!(tracker.cursor(id).is_none());
    } else {
        // A materialized cursor drains the live statement first. These are the
        // actual executor pages. The server test observes the later FETCH packets.
        loop {
            reads += 1;
            rs.next(&mut batch)?;
            if batch.num_rows() == 0 {
                break;
            }
            chunks.push(batch.num_rows());
            rows.extend((0..batch.num_rows()).map(|idx| {
                Value::Array(
                    batch
                        .get_row(idx)
                        .get_datum_row(&types)
                        .iter()
                        .map(cell)
                        .collect(),
                )
            }));
        }
    }
    rs.finish()?;
    Ok((reads, cursor_detached))
}

// RecordSet is a pull interface. Its consumer can close the result early or
// the session can interrupt the next read. The first Chunk belongs to the caller.
fn stop_query_after_first_page(fixture: &Fixture, spec: &Value, interrupt: bool) -> Value {
    let ctx = fixture.ctx(spec);
    let memory = ctx.statement_memory();
    let opening_bytes = memory.bytes_consumed();
    let sql = spec["sql"].as_str().unwrap();
    let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
        panic!("expected the original SELECT");
    };
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
    let mut rs =
        driver::open_query_meta_stmt_with_physical(&query, None, &fixture.catalog, "test", &ctx)
            .unwrap();
    let fields: Vec<_> = rs.columns().iter().map(field).collect();
    let types: Vec<_> = rs.columns().iter().map(|(_, ty)| ty.clone()).collect();
    let mut first = rs.new_chunk();
    rs.next(&mut first).unwrap();
    let read_first = || -> Vec<_> {
        (0..first.num_rows())
            .map(|i| {
                json!(first
                    .get_row(i)
                    .get_datum_row(&types)
                    .iter()
                    .map(cell)
                    .collect::<Vec<_>>())
            })
            .collect()
    };
    let rows = read_first();
    let expected = spec["go"]["rows"].as_array().unwrap();
    assert!(!rows.is_empty() && rows.len() < expected.len());
    if spec["spill"] == true && spec["unordered"] == true {
        // Spill partition order is not observable SQL ordering.
        let mut unmatched = expected.clone();
        for row in &rows {
            let index = unmatched
                .iter()
                .position(|expected| expected == row)
                .expect("first spill page is a subset of the reference bag");
            unmatched.swap_remove(index);
        }
    } else {
        assert_eq!(rows, expected[..rows.len()]);
    }

    let error = if interrupt {
        memory
            .sql_killer()
            .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
        let mut next = rs.new_chunk();
        let error = rs.next(&mut next).unwrap_err().to_mysql_error();
        assert_eq!(next.num_rows(), 0);
        assert_eq!(error.code, 1317);
        Some(
            json!({"code":error.code, "sqlstate":std::str::from_utf8(&error.state).unwrap(),
                    "message":error.message}),
        )
    } else {
        None
    };
    rs.finish().unwrap();
    drop(rs);
    let retained = read_first();
    assert_eq!(rows, retained);
    let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
    let diagnostics: Vec<_> = ctx
        .take_warnings()
        .iter()
        .map(|warning| json!([warning.level, warning.code(), warning.message()]))
        .collect();
    if interrupt {
        memory.sql_killer().reset();
    }
    memory.finish_statement();
    let after_close = memory.bytes_consumed();
    assert_eq!(after_close, opening_bytes);
    json!({"fields":fields, "rows":rows, "rows_after_close":retained, "error":error,
           "diagnostics":diagnostics, "events":events, "opening_bytes":opening_bytes, "after_close":after_close})
}

/// EXPLAIN ANALYZE of the COUNT: the analyzed statement takes the route
/// ordinary execution takes in a session collecting execution info (the
/// default session), TiForth or native (#17 R3).
fn analyze_count_as_plain_route(fixture: &Fixture, spec: &Value, sql: &str) -> Value {
    use tidb_ast::{AdminStmt, QueryStmt, Stmt};
    let ctx = fixture.ctx(spec);
    let Stmt::Admin(admin) = ctx.parse(sql).unwrap() else {
        panic!("expected EXPLAIN ANALYZE");
    };
    let AdminStmt::Explain(explain) = &*admin else {
        panic!("expected EXPLAIN");
    };
    assert!(explain.analyze);
    let Some(Stmt::Query(query)) = explain.statement() else {
        panic!("expected analyzed query");
    };
    let QueryStmt::Select(select) = &**query else {
        panic!("expected analyzed SELECT");
    };
    let format = crate::ExplainFormat::parse(&explain.format).unwrap();
    let ctx = ctx
        .with_in_explain_stmt(true)
        .with_in_explain_analyze_stmt(true)
        .with_explain_format(format);
    // The host builds, opens, drains and closes the target under its real
    // RuntimeStatsColl. Keep the plan identity and actRows, omitting timings.
    EVENTS.with_borrow_mut(|e| *e = Some(vec![]));
    let (columns, rows) =
        crate::explain_analyze_select_stmt(select, &fixture.catalog, "test", &ctx, format).unwrap();
    let events = EVENTS.with_borrow_mut(|e| e.take().unwrap());
    let slot = |name| columns.iter().position(|(n, _)| n == name).unwrap();
    let (id, actual, task) = (slot("id"), slot("actRows"), slot("task"));
    let operators: Vec<_> = rows.iter().map(|row| {
        json!({"id": cell(&row[id]), "actRows": cell(&row[actual]), "task": cell(&row[task])})
    }).collect();
    let mut readers = operators
        .iter()
        .filter(|op| op["id"].as_str().unwrap().contains("TableReader_"));
    let reader = readers
        .next()
        .expect("analyzed COUNT must open its table reader");
    assert!(readers.next().is_none());
    assert_eq!(reader["task"], "root");
    let read_rows = reader["actRows"]
        .as_str()
        .unwrap()
        .parse::<usize>()
        .unwrap();
    assert_eq!(read_rows, spec["scan_expected"].as_array().unwrap().len());
    let diagnostics: Vec<_> = ctx
        .take_warnings()
        .iter()
        .map(|w| json!([w.level, w.code(), w.message()]))
        .collect();
    ctx.statement_memory().finish_statement();
    // Whether events show a TiForth route, and the native HashAggExec.
    let route = |events: &[String]| {
        (
            events
                .iter()
                .any(|event| event.contains("TiForth") || event.contains("::tiforth_sql_")),
            events.iter().any(|event| event.contains("::HashAggExec<")),
        )
    };
    // The same SELECT run as ordinary execution, collecting execution info.
    let plain = fixture
        .ctx(spec)
        .with_executor_runtime_stats_source(Some(std::sync::Arc::new(
            tidb_execdetails::runtime_stats::RuntimeStatsColl::new(None),
        )));
    EVENTS.with_borrow_mut(|e| *e = Some(vec![]));
    let mut rs =
        driver::open_query_meta_stmt_with_physical(query, None, &fixture.catalog, "test", &plain)
            .unwrap();
    let mut chunk = rs.new_chunk();
    loop {
        rs.next(&mut chunk).unwrap();
        if chunk.num_rows() == 0 {
            break;
        }
    }
    rs.finish().unwrap();
    drop(rs);
    let plain_events = EVENTS.with_borrow_mut(|e| e.take().unwrap());
    plain.statement_memory().finish_statement();
    assert_eq!(
        route(&events),
        route(&plain_events),
        "EXPLAIN ANALYZE takes the route of ordinary execution: {events:#?}\n{plain_events:#?}"
    );
    json!({"sql":sql, "fields":columns.iter().map(field).collect::<Vec<_>>(),
           "operators":operators, "events":events, "diagnostics":diagnostics})
}

#[cfg(feature = "tiforth")]
fn dense_projection_resources(spec: &Value, fixture: &Fixture, full_fields: &[Value]) -> Value {
    use tidb_tiforth_statement::{host_parity_limit_next_grant, host_parity_take_refusal};

    let sql = spec["sql"].as_str().unwrap();
    let expected = spec["go"]["rows"].as_array().unwrap();
    let mut refused = Vec::new();
    for prefix in [0, 32] {
        let ctx = fixture.ctx(spec);
        assert!(host_parity_take_refusal(&ctx.statement_memory()).is_none());
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            unreachable!()
        };
        EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
        let mut rs = driver::open_query_meta_stmt_with_physical(
            &query,
            None,
            &fixture.catalog,
            "test",
            &ctx,
        )
        .unwrap();
        let fields: Vec<_> = rs.columns().iter().map(field).collect();
        assert_eq!(fields, full_fields);
        let types: Vec<_> = rs.columns().iter().map(|(_, ty)| ty.clone()).collect();
        let mut first = None;
        if prefix != 0 {
            let mut batch = rs.new_chunk();
            rs.next(&mut batch).unwrap();
            assert_eq!(batch.num_rows(), prefix);
            first = Some(batch);
        }
        let mut failed = rs.new_chunk();
        host_parity_limit_next_grant(&ctx.statement_memory());
        let error = rs.next(&mut failed).unwrap_err().to_mysql_error();
        assert_eq!(error.code, 8175);
        assert_eq!(failed.num_rows(), 0);
        let (site, class) = host_parity_take_refusal(&ctx.statement_memory())
            .expect("dense adapter allocation was refused");
        drop(rs);
        ctx.statement_memory().finish_statement();
        let after_close = ctx.statement_memory().bytes_consumed();
        let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
        assert!(events
            .iter()
            .any(|event| { event.starts_with("TiForth experimental SQL Projection opened ") }));
        assert_eq!(
            ctx.statement_memory().quota(),
            spec["quota"].as_i64().unwrap()
        );
        let mut rows = Vec::new();
        if let Some(batch) = first {
            rows = (0..batch.num_rows())
                .map(|index| {
                    json!(batch
                        .get_row(index)
                        .get_datum_row(&types)
                        .iter()
                        .map(cell)
                        .collect::<Vec<_>>())
                })
                .collect();
        }
        assert_eq!(rows, expected[..prefix]);
        assert_eq!(after_close, 0);
        assert!(ctx.take_warnings().is_empty());
        refused.push(json!({
            "rows":rows, "fields":fields, "route":"tiforth", "error":{"code": error.code,
                "sqlstate":std::str::from_utf8(&error.state).unwrap(), "message":error.message},
            "denied_site":site_key(site), "denied_bytes":class, "after_close":after_close, "warnings":0
        }));
    }

    let ctx = fixture.ctx(spec);
    let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
    EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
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
    assert!(events
        .iter()
        .any(|event| { event.starts_with("TiForth experimental SQL Projection opened ") }));
    ctx.statement_memory().finish_statement();
    let after_close = ctx.statement_memory().bytes_consumed();
    assert_eq!(rows, *expected);
    assert_eq!(fields, full_fields);
    assert_eq!(after_close, 0);
    assert!(ctx.take_warnings().is_empty());
    json!({"deny_early":refused[0], "deny_after_prefix":refused[1],
           "recovery":{"rows":rows,"fields":fields,"page_rows":chunks,"after_close":after_close,
                       "route":"tiforth","warnings":0}})
}

fn run_case(spec: &Value, fixture: &mut Fixture, mode: &str) -> Value {
    let id = spec["id"].as_str().unwrap();
    let sql = spec["sql"].as_str().unwrap();
    let enabled = !matches!(mode, "off" | "default_off") && cfg!(feature = "tiforth");
    fixture.setup(spec);
    let mut result = json!({"id":id, "sql":sql});
    let stored_input = spec
        .get("locate_input")
        .map(|input| locate_scan::observe(fixture, input, id, mode));
    let ordered = id.starts_with("controls/ordered_");
    let mut scan_fields = Value::Null;
    let scan = spec["scan_sql"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| spec["scan"].as_str().map(|t| format!("SELECT * FROM {t}")));
    if let Some(query) = scan {
        let (columns, readback) = driver::run_select_meta_on(
            &query,
            &fixture.catalog,
            &context(&fixture.store, &Value::Null),
        )
        .unwrap();
        result["scan_rows"] = json!(scan_values(&readback, spec));
        if ordered {
            scan_fields = json!(columns.iter().map(field).collect::<Vec<_>>());
        }
        if !spec["scan_expected"].is_null() {
            assert_eq!(
                result["scan_rows"], spec["scan_expected"],
                "{id}/{mode} stored input"
            );
        }
    }
    if let Some(query) = spec["default_sql"].as_str() {
        let ctx = context(&fixture.store, &Value::Null);
        let readback = driver::run_select_on(query, &fixture.catalog, &ctx).unwrap();
        result["default_rows"] = json!(values(&readback));
        assert_eq!(
            result["default_rows"], spec["go"]["default_rows"],
            "{id}/{mode} column defaults"
        );
    }
    let ctx = fixture.ctx(spec);
    #[cfg(feature = "tiforth")]
    let observed_kernels: &[_] = match id {
        "projection/unsupported_term" => &["LtI64", "GtI64"],
        "projection/mixed_signedness" => &["LtI64U64"],
        _ => &[],
    };
    #[cfg(feature = "tiforth")]
    if !observed_kernels.is_empty() {
        tiforth_functions::scalar::host_parity_binding::begin_projection_calls();
    }
    #[cfg(feature = "tiforth")]
    if id == "count/refusal" {
        assert!(
            tidb_tiforth_statement::host_parity_take_refusal(&ctx.statement_memory()).is_none()
        );
    }
    let opening_bytes = ctx.statement_memory().bytes_consumed();
    let stmt_before = ctx.statement_memory().stmt_tracker().bytes_consumed();
    EVENTS.with_borrow_mut(|e| *e = Some(vec![]));
    let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
    let mut result_reads = 0;
    let mut cursor_detached = false;
    let outcome = if spec["write"] == true {
        // The session owns statement rollback. The same host storage staging API
        // guards an INSERT ... SELECT whose third input page raises an error.
        use tidb_kv::storage::TableStorage;
        let handle = fixture.store.staging();
        let inserted = crate::run_insert_on(sql, &mut fixture.catalog, &ctx);
        if inserted.is_ok() {
            fixture.store.release(handle);
        } else {
            fixture.store.cleanup(handle);
        }
        inserted.map(|_| ())
    } else {
        collect_query(
            sql,
            fixture,
            &ctx,
            !spec["fetch"].is_null(),
            &mut fields,
            &mut rows,
            &mut chunks,
        )
        .map(|(reads, detached)| {
            result_reads = reads;
            cursor_detached = detached;
        })
    };
    let events = EVENTS.with_borrow_mut(|e| e.take().unwrap());
    #[cfg(feature = "tiforth")]
    let comparison_calls = if observed_kernels.is_empty() {
        None
    } else {
        let calls = tiforth_functions::scalar::host_parity_binding::finish_projection_calls();
        if enabled && route_checks() {
            let mut actual = HashMap::new();
            for (kernel, rows) in &calls {
                *actual.entry(kernel.as_str()).or_insert(0) += rows;
            }
            assert_eq!(
                actual,
                observed_kernels
                    .iter()
                    .map(|&kernel| (kernel, rows.len()))
                    .collect(),
                "{id}: comparisons actually executed"
            );
        } else if !enabled {
            assert!(calls.is_empty(), "{id}: disabled projection called TiForth");
        }
        Some(calls)
    };
    let warnings = ctx.take_warnings();
    let conditions: Vec<_> = warnings
        .iter()
        .map(|warning| {
            let sqlstate = tidb_mysql::errors::mysql_state(warning.code());
            let bytes = tidb_hack::raw_bytes::str_to_bytes(warning.message());
            let mut entry = json!({"level":warning.level, "code":warning.code(),
                "sqlstate":sqlstate, "message":String::from_utf8_lossy(&bytes)});
            if std::str::from_utf8(&bytes).is_err() {
                let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
                entry["message_hex"] = json!(hex);
            }
            entry
        })
        .collect();
    let statement_warnings: Vec<_> = conditions
        .iter()
        .map(|condition| json!([condition["level"], condition["code"], condition["message"]]))
        .collect();
    let error = outcome.err().map(|e| {
        let error = e.to_mysql_error();
        let state = std::str::from_utf8(&error.state).unwrap();
        json!({"code":error.code, "sqlstate":state, "message":error.message})
    });
    // Require a routed refusal with memory-quota error 8175 and no rows.
    // Both arms check the session balance after statement finish below.
    // count/recovery resumes in this session. The refused allocation can
    // move when the reservation order changes.
    // run.sh checks that this assertion fails with an unrefused budget.
    #[cfg(feature = "tiforth")]
    let refusal = (enabled && id == "count/refusal" && route_checks()).then(|| {
        let refused = tidb_tiforth_statement::host_parity_take_refusal(&ctx.statement_memory());
        assert!(
            error.as_ref().is_some_and(|error| error["code"] == 8175)
                && rows.is_empty()
                && refused.is_some_and(|(site, bytes)| site
                    != tidb_tiforth_statement::NATIVE_CHARGE_SITE
                    && bytes > 0),
            "{id}/{mode}: query was not refused: error={error:?} rows={} allocator={refused:?}",
            rows.len()
        );
        refused.unwrap()
    });
    let stmt_after_close = ctx.statement_memory().stmt_tracker().bytes_consumed();
    ctx.statement_memory().finish_statement();
    if spec["write"] == true {
        rows = values(
            &driver::run_select_on(
                spec["readback"]
                    .as_str()
                    .unwrap_or("SELECT result FROM dst"),
                &fixture.catalog,
                &context(&fixture.store, &Value::Null),
            )
            .unwrap(),
        );
    }
    let mut refusals = events.iter().filter_map(|event| {
        event
            .strip_prefix("TiForth experimental SQL Projection rejected ")
            .or_else(|| event.strip_prefix("TiForth experimental SQL COUNT rejected "))
            .or_else(|| event.strip_prefix("TiForth experimental SQL Selection rejected "))
    });
    let core_message = refusals.next();
    assert!(
        refusals.next().is_none(),
        "{id}/{mode}: multiple final catalog refusals"
    );
    // tidb/catalog_declines.py: the shared catalog declines this resolved
    // call and Rust TiDB keeps its native operator.
    if let Some(signature) = spec["catalog_fallback"]
        .as_str()
        .filter(|_| enabled && route_checks())
    {
        let wanted = format!(" signature={signature} ");
        assert!(
            events.iter().any(|event| event.starts_with(
                "TiForth experimental SQL Projection fallback reason=CatalogRejected "
            ) && event.contains(&wanted)),
            "{id}/{mode}: missing the shared catalog decline of {signature}: {events:?}"
        );
    }
    let expected_refusal = enabled
        .then(|| spec["catalog_rejection"].as_str())
        .flatten();
    if route_checks() {
        assert_eq!(
            core_message, expected_refusal,
            "{id}/{mode}: catalog refusal"
        );
    }
    if let Some(message) = core_message {
        assert_eq!(
            error,
            Some(json!({"code":1235,"sqlstate":"42000","message":message}))
        );
    }
    let go = &spec["go"];
    let names = json!(fields
        .iter()
        .map(|field| &field["name"])
        .collect::<Vec<_>>());
    let injected = enabled && id == "count/fail_before_write";
    let go_comparison = if core_message.is_some() {
        assert!(
            rows.is_empty() && chunks.is_empty(),
            "{id}/{mode}: binding refusal delivered rows"
        );
        None
    } else if injected {
        assert_eq!(
            error,
            Some(json!({
                "code":1105, "sqlstate":"HY000", "message":"TiForth injected failure before result write"
            }))
        );
        assert!(
            rows.is_empty() && chunks.is_empty(),
            "{id}/{mode}: injection delivered rows"
        );
        assert_eq!(
            names, go["field_names"],
            "{id}/{mode}: header before write failure"
        );
        None
    } else if enabled && route_checks() && spec["receipt_violation"] == true {
        let message = error.as_ref().and_then(|error| error["message"].as_str());
        declared_receipt::check_violation(spec, &rows, message, mode);
        None
    } else {
        let mut observed = rows.clone();
        // The rows TiForth hands on before a failing row, where Go drops the
        // chunk that holds it (TiForth docs/bp-operator-contract.md, "A row's
        // error travels with its batch"); go_row_comparison still compares Go's.
        // LIMIT can settle that error too: `selected_error` is null then.
        let selected_rows = spec.get("rows_before_error").filter(|_| enabled);
        let selected_error = spec.get("selected_error").filter(|_| enabled);
        let mut expected = go["rows"].as_array().unwrap().clone();
        if spec["unordered"] == true {
            observed.sort_by_cached_key(Value::to_string);
            expected.sort_by_cached_key(Value::to_string);
        }
        let actual_error = error.as_ref().unwrap_or(&Value::Null);
        let expected_error = &go["error"];
        // The disabled arm records the native outcome for the same Go reference.
        // The hard quota control uses Go's explicit CANCEL observation in both arms.
        if enabled && (route_checks() || mode == "default_on") || id == "count/refusal" {
            match selected_rows {
                Some(selected) => {
                    assert_eq!(json!(rows), *selected, "{id}/{mode} rows before the error")
                }
                None => assert_eq!(observed, expected, "{id}/{mode} Go rows"),
            }
            assert_eq!(names, go["field_names"], "{id}/{mode} Go field names");
            let expected_error = selected_error.unwrap_or(expected_error);
            assert_eq!(actual_error, expected_error, "{id}/{mode} Go terminal");
        }
        Some(json!({
            "rows":observed == expected,
            "field_names":names == go["field_names"],
            "terminal":actual_error == expected_error
        }))
    };
    let joined_count = enabled && id == "count/joined";
    let mut expected_stages = Vec::new();
    if core_message.is_none() && enabled {
        if joined_count {
            expected_stages.extend(["COUNT", "COUNT"]);
        } else if let Some(stage) = spec["stage"].as_str() {
            expected_stages.push(stage);
        }
        if let Some(extra) = spec["extra_stages"].as_array() {
            expected_stages.extend(extra.iter().map(|stage| stage.as_str().unwrap()));
        }
    }
    let bp_opens = check_shared_opens(&events, &expected_stages, &format!("{id}/{mode}"));
    let native_calls = events
        .iter()
        .filter(|s| s.starts_with("open_plan ") && !s.contains("::tiforth_sql_"))
        .count();
    if core_message.is_some() {
        assert_eq!(
            (bp_opens, native_calls),
            (0, 0),
            "{id}: refusal opened an executor"
        );
    } else {
        assert!(native_calls > 0, "{id} missing native children: {events:?}");
    }
    if id == "count/joined" && route_checks() {
        for (kind, expected) in [
            ("::HashJoinV2Executor<", 1),
            ("::HashAggExec<", if joined_count { 0 } else { 2 }),
            ("::CopIndexUsageExec", 2),
        ] {
            let opened = events
                .iter()
                .filter(|event| event.starts_with("open_plan ") && event.contains(kind))
                .count();
            assert_eq!(opened, expected, "{id}/{mode} {kind}: {events:?}");
        }
    }
    let mut resources = Value::Null;
    if id == "projection_control/dense" {
        let remaining_bytes = ctx.statement_memory().bytes_consumed();
        assert_eq!(remaining_bytes, opening_bytes);
        resources = json!({"quota":ctx.statement_memory().quota(),
                           "before":opening_bytes, "after_close":remaining_bytes});
        #[cfg(feature = "tiforth")]
        if enabled && route_checks() {
            resources["controls"] = dense_projection_resources(spec, fixture, &fields);
        }
    }
    if id == "count/refusal" {
        resources =
            json!({"quota":ctx.statement_memory().quota(), "adapter_account_available":enabled});
        #[cfg(feature = "tiforth")]
        if let Some((site, bytes)) = refusal {
            resources["denied_site"] = json!(site_key(site));
            resources["denied_bytes"] = json!(bytes);
        }
    }
    if matches!(id, "count/refusal" | "count/recovery") {
        let session_after_finish = ctx.statement_memory().session_tracker().bytes_consumed();
        // Native parallel HashAgg can still be unwinding at Close after
        // cancellation. Keep that reading in the report. A TiForth route
        // and every successful recovery must balance at Close as well.
        let native_refusal = id == "count/refusal" && mode == "off" && bp_opens == 0;
        if !native_refusal {
            assert_eq!(
                stmt_after_close, stmt_before,
                "{id}/{mode}: unreleased statement memory at close"
            );
        }
        assert_eq!(
            session_after_finish, 0,
            "{id}/{mode}: unreleased memory after statement finish"
        );
        resources["stmt_before"] = json!(stmt_before);
        resources["stmt_after_close"] = json!(stmt_after_close);
        resources["session_after_finish"] = json!(session_after_finish);
    }
    if id == "count/reordered" {
        let session_after_finish = ctx.statement_memory().session_tracker().bytes_consumed();
        assert_eq!(
            stmt_after_close, stmt_before,
            "{id}/{mode}: unreleased statement memory at close"
        );
        assert_eq!(
            session_after_finish, 0,
            "{id}/{mode}: unreleased memory after statement finish"
        );
        resources = json!({"stmt_before":stmt_before, "stmt_after_close":stmt_after_close,
                           "session_after_finish":session_after_finish});
    }
    if id == "count/retained_owner" {
        resources = json!({"adapter_account_available":enabled});
        if enabled && route_checks() {
            let successor = fixture.ctx(spec);
            driver::run_select_on(sql, &fixture.catalog, &successor)
                .expect("same-session successor opens and releases retained result");
            resources = RETAINED.with_borrow_mut(Value::take);
            assert!(
                resources["released_on_other_thread"] == true
                    && resources["retained_value"] == rows[1][1],
                "{id}/{mode}: {resources}, {rows:?}"
            );
            resources["retained_row"] = rows[1].clone();
            resources["adapter_account_available"] = json!(true);
            successor.statement_memory().finish_statement();
        }
    }
    if cursor_detached {
        assert_eq!(json!(chunks), spec["fetch"], "detached cursor page sizes");
    }
    let output_stage = spec["handoff_stage"]
        .as_str()
        .or(spec["stage"].as_str())
        .map(|stage| format!("TiForth SQL {stage} output "));
    let handoff_rows: usize = events
        .iter()
        .filter(|event| {
            output_stage
                .as_ref()
                .is_some_and(|prefix| event.starts_with(prefix))
                && event.contains(" page=")
        })
        .filter_map(|event| {
            event
                .split_whitespace()
                .find_map(|v| v.strip_prefix("rows="))
        })
        .map(|v| v.parse::<usize>().unwrap())
        .sum();
    if let (None, Some(wanted), true) =
        (core_message, spec["handoff_rows"].as_u64(), route_checks())
    {
        assert_eq!(
            handoff_rows as u64,
            if enabled { wanted } else { 0 },
            "{id}/{mode} fragment handoff rows"
        );
    }
    // Rows the fragment handed to the adapter, before they are written to the
    // parent's chunk. A page written there and then returned together with a
    // later read's error is not an output page.
    let adapter_prefix = spec["handoff_stage"]
        .as_str()
        .or(spec["stage"].as_str())
        .map(|stage| format!("TiForth SQL {stage} handoff rows="));
    let adapter_handoff_rows: usize = events
        .iter()
        .filter_map(|event| event.strip_prefix(adapter_prefix.as_deref()?))
        .filter_map(|rest| rest.split_whitespace().next())
        .map(|v| v.parse::<usize>().unwrap())
        .sum();
    if let (None, Some(wanted), true) = (
        core_message,
        spec["adapter_handoff_rows"].as_u64(),
        route_checks(),
    ) {
        assert_eq!(
            adapter_handoff_rows as u64,
            if enabled { wanted } else { 0 },
            "{id}/{mode} adapter handoff rows"
        );
    }
    if id.starts_with("count/") {
        rows.sort_by_key(|r| (r[0].as_i64(), r[1].as_i64()));
    }
    let route = if core_message.is_some() {
        "tiforth_unsupported"
    } else if joined_count && bp_opens != 0 {
        "tiforth_partial"
    } else if bp_opens > 0 {
        "tiforth"
    } else {
        "native"
    };
    result["result"] = json!({"route":route, "rows":rows,
        "fields":fields, "handoff_rows":handoff_rows, "adapter_handoff_rows":adapter_handoff_rows, "error":error, "diagnostics":statement_warnings,
        "statement_warnings":statement_warnings, "conditions":conditions, "chunks":chunks,
        "route_evidence":{"bp_opens":bp_opens,"native_calls":native_calls}, "events":events,"resources":resources});
    if let Some(comparison) = go_comparison {
        result["result"]["go_row_comparison"] = comparison;
    }
    if !spec["fetch"].is_null() {
        result["result"]["cursor_detached"] = json!(cursor_detached);
    }
    // Asserted above (count/joined opens one HashJoinV2Executor).
    if joined_count && route_checks() {
        result["result"]["route_evidence"]["native_parent"] = json!("HashJoinV2");
    }
    if core_message.is_some() {
        result["result"]["route_evidence"]["core_rejection"] = json!(error);
        result["result"]["route_evidence"]["bind_attempts"] = json!(1);
    }
    #[cfg(feature = "tiforth")]
    if let Some(calls) = comparison_calls {
        result["result"]["comparison_calls"] = json!(calls);
    }
    if let Some(input) = stored_input {
        result["result"]["stored_input"] = input;
    }
    if let Some(observed) = locate_resources::observe(fixture, spec, bp_opens != 0) {
        result["result"]["locate_resources"] = observed;
    }
    if id == "selection/where_00" {
        result["result"]["first_page_controls"] = json!({
            "early_close":stop_query_after_first_page(fixture, spec, false),
            "query_interrupted":stop_query_after_first_page(fixture, spec, true),
        });
    }
    if id == "projection_control/dense" {
        result["result"]["caller_close"] = stop_query_after_first_page(fixture, spec, false);
    }
    if ordered {
        result["result"]["scan_fields"] = scan_fields;
        result["result"]["result_next_calls"] = json!(result_reads);
    }
    // The switch-on control inspects the reader's runtime statistics under
    // EXPLAIN ANALYZE, which takes the route ordinary execution takes.
    if let ("on", Some(analyze_sql)) = (mode, spec["analyze_sql"].as_str()) {
        result["result"]["explain_analyze"] =
            analyze_count_as_plain_route(fixture, spec, analyze_sql);
    }
    if id == "count/spill" {
        let spill_enabled = ctx.statement_memory().tmp_storage_on_oom();
        assert!(spill_enabled);
        result["result"]["tmp_storage_on_oom"] = json!(spill_enabled);
    }
    if id == "count/default_switch" {
        // Exercise the process default against an explicit native control.
        let setting = env::var("TIDB_TIFORTH_ENABLED").ok();
        assert_eq!(setting.as_deref(), (mode == "default_off").then_some("off"));
        assert_eq!(
            ctx.statement_memory().tiforth_enabled(),
            mode == "default_on"
        );
        let native_count = events
            .iter()
            .filter(|event| event.starts_with("open_plan ") && event.contains("::HashAggExec<"))
            .count();
        assert_eq!(
            native_count,
            usize::from(!enabled),
            "{id}/{mode}: {events:?}"
        );
        assert_eq!(bp_opens > 0, enabled, "{id}/{mode}: {events:?}");
        result["result"]["count_switch"] = json!(setting);
    }
    result
}

// Keep the historical SELECT text and projection. Request two compute
// tasks and two ranges, and record the executor the planner actually opens.
#[test]
#[ignore = "run by the SQL host harness with isolated process settings"]
fn selection_with_two_tasks_requested() {
    let requested = env::var("TIFORTH_EXPERIMENT_SQL_COMPUTE_DOP").unwrap();
    assert_eq!(requested, "2");
    let single_range = env::var("TIFORTH_EXPERIMENT_SQL_SINGLE_RANGE").unwrap();
    assert_eq!(single_range, "off");
    let enabled = env::var("TIDB_TIFORTH_ENABLED").unwrap() == "on" && cfg!(feature = "tiforth");
    let specs = read_fixture("TIFORTH_UNIT_FIXTURES");
    let mut results = json!({});
    for spec in specs.as_array().unwrap() {
        let id = spec["id"].as_str().unwrap();
        if !matches!(id, "selection/where_00" | "selection/where_nested_local") {
            continue;
        }
        let mut fixture = Fixture::new();
        fixture.setup(spec);
        let ctx = fixture.ctx(spec);
        let sql = spec["sql"].as_str().unwrap();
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
        // Without ORDER BY, two tasks return their rows in either order.
        let sorted = |mut rows: Vec<Value>| {
            rows.sort_by_cached_key(Value::to_string);
            rows
        };
        let expected = spec["go"]["rows"].as_array().unwrap();
        assert_eq!(sorted(rows.clone()), sorted(expected.clone()), "{id}");
        let physical_opens = || events.iter().filter_map(|e| e.strip_prefix("open_plan "));
        assert_eq!(
            physical_opens()
                .filter(|e| e.contains("::selection::SelectionExec<"))
                .count(),
            usize::from(!enabled),
            "{id}: native Selection opens: {events:?}"
        );
        let expected_shared: &[&str] = if enabled { &["Push"] } else { &[] };
        check_shared_opens(&events, expected_shared, id);
        let diagnostics: Vec<_> = ctx
            .take_warnings()
            .iter()
            .map(|warning| json!([warning.level, warning.code(), warning.message()]))
            .collect();
        ctx.statement_memory().finish_statement();
        results[id] = json!({"sql":sql, "requested_tasks":requested, "single_range":single_range,
            "fields":fields, "rows":rows, "chunks":chunks, "events":events, "diagnostics":diagnostics});

        // The statement's order comes from the read alone, which the push
        // route's two tasks would lose.
        let ctx = fixture.ctx(spec);
        EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
        let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
        collect_query(
            &format!("{sql} ORDER BY _tidb_rowid"),
            &fixture,
            &ctx,
            false,
            &mut fields,
            &mut rows,
            &mut chunks,
        )
        .unwrap();
        ctx.statement_memory().finish_statement();
        let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
        assert_eq!(rows, *expected, "{id}: ordered read");
        let has = |suffix: &str| events.iter().any(|event| event.ends_with(suffix));
        assert!(!has(" Sort") && !has("::SqlPush"), "{id}: {events:?}");
        assert_eq!(has("::SqlFragment"), enabled, "{id}: {events:?}");
    }
    assert_eq!(results.as_object().unwrap().len(), 2);
    fs::write(
        env::var("TIFORTH_UNIT_RESULT").unwrap(),
        serde_json::to_vec(&results).unwrap(),
    )
    .unwrap();
}

#[test]
#[ignore = "run by the SQL host harness with isolated projection switches"]
fn projection_first_error_order() {
    let enabled = env::var("TIDB_TIFORTH_ENABLED").unwrap() == "on" && cfg!(feature = "tiforth");
    let spec = json!({"setup": [
        "CREATE TABLE mixed_ordered (id BIGINT PRIMARY KEY, n VARCHAR(8), raw_a VARBINARY(8), err_n BIGINT NOT NULL)",
        "INSERT INTO mixed_ordered VALUES (1,'x',0x78,1),(2,'x',0xff,-1)"
    ]});
    let mut fixture = Fixture::new();
    fixture.setup(&spec);
    let locate = "LOCATE(n COLLATE utf8mb4_bin,raw_a)";
    let overflow = "err_n + 9223372036854775807";
    // The overflow is on row 1 and the conversion error on row 2. Natively, as
    // in pinned Go 455ad14a in both session vectorization modes, a root
    // Projection finishes one output first, so the first output's error wins.
    // TiForth replays the failing page a row at a time and reports row 1's.
    let conversion = (
        3854,
        "HY000",
        r"Cannot convert string '\xFF' from binary to utf8mb4",
    );
    let out_of_range = (
        1690,
        "22003",
        "BIGINT value is out of range in '(test.mixed_ordered.err_n + 9223372036854775807)'",
    );
    for vectorized in [false, true] {
        for (first, second, native) in [
            (locate, overflow, conversion),
            (overflow, locate, out_of_range),
        ] {
            let (code, state, message) = if enabled { out_of_range } else { native };
            let sql = format!("SELECT {first},{second} FROM mixed_ordered");
            let ctx = fixture
                .ctx(&spec)
                .with_enable_vectorized_expression(vectorized);
            EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
            let (mut fields, mut rows, mut chunks) = (vec![], vec![], vec![]);
            let error = collect_query(
                &sql,
                &fixture,
                &ctx,
                false,
                &mut fields,
                &mut rows,
                &mut chunks,
            )
            .unwrap_err()
            .to_mysql_error();
            let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
            assert_eq!(
                (
                    error.code,
                    std::str::from_utf8(&error.state).unwrap(),
                    error.message.as_str()
                ),
                (code, state, message),
                "{sql}, vectorized={vectorized}"
            );
            assert!(rows.is_empty() && chunks.is_empty(), "{sql}");
            assert!(
                ctx.take_warnings()
                    .iter()
                    .all(|warning| warning.level == "Error"),
                "{sql}"
            );
            let expected: &[_] = if enabled { &["Projection"] } else { &[] };
            check_shared_opens(&events, expected, &sql);
            ctx.statement_memory().finish_statement();
        }
    }
}

#[test]
#[ignore = "run by the SQL host harness with isolated Selection switches"]
fn selection_child_chunk_boundaries() {
    let mode = env::var("TIDB_TIFORTH_ENABLED").unwrap();
    let enabled = mode == "on" && cfg!(feature = "tiforth");
    assert!(matches!(mode.as_str(), "off" | "on"));
    // 33 rows, of which `a + b` is out of range on one.
    let fails_at = |failing: i64| {
        (0..=32)
            .map(|id| {
                let a = if id == failing { i64::MAX } else { 0 };
                format!("({a},1,3,{id})")
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    let text = (0..=64)
        .map(|id| {
            let start = if id == 64 { "1late" } else { "1" };
            format!("('x','ax','{start}',3,{id})")
        })
        .collect::<Vec<_>>()
        .join(",");
    // These are the pinned Go results for the identical inputs; those of LIMIT
    // 33 and of no LIMIT are Go TiDB v7.4.0's. Rust TiDB's local fixture uses
    // the test database, which also appears in SQL errors.
    let before_end = json!({
        "id": "selection/limit_before_child_end",
        "setup": [
            "CREATE TABLE fatal(a BIGINT,b BIGINT,lim BIGINT,id BIGINT)",
            format!("INSERT INTO fatal VALUES {}", fails_at(32)),
        ],
        "blacklist": ["lt", "plus"],
        "sql": "SELECT id FROM fatal WHERE (a+b)<lim LIMIT 31",
        "stage": "Selection",
        "handoff_rows": 31,
        "go": {"rows": (0..31).map(|id| [id]).collect::<Vec<_>>(), "field_names": ["id"], "error": null},
    });
    // Go's Selection reads its next child chunk before it finds its parent
    // full, so a LIMIT that the first chunk satisfies still fails on the row
    // after it. TiForth follows Go's row at a time (`unBatchedNext`), where
    // LIMIT stops reading first and settles that error; a LIMIT that needs the
    // row does not (docs/bp-operator-contract.md, #refine:#189).
    let mut at_end = before_end.clone();
    at_end["id"] = json!("selection/limit_at_child_end");
    at_end["sql"] = json!("SELECT id FROM fatal WHERE (a+b)<lim LIMIT 32");
    at_end["handoff_rows"] = json!(32);
    at_end["go"]["rows"] = json!([]);
    at_end["go"]["error"] = json!({
        "code": 1690, "sqlstate": "22003",
        "message": "BIGINT value is out of range in '(test.fatal.a + test.fatal.b)'",
    });
    let before = |rows: usize| json!((0..rows).map(|id| [id]).collect::<Vec<_>>());
    at_end["rows_before_error"] = before(32);
    let mut past_end = at_end.clone();
    past_end["id"] = json!("selection/limit_past_child_end");
    past_end["sql"] = json!("SELECT id FROM fatal WHERE (a+b)<lim LIMIT 33");
    // The rows before the failing one go to the client before its error, where
    // Go drops them with its chunk (docs/requirements.md, "Design decisions at
    // semantic boundaries").
    let mut no_limit = past_end.clone();
    no_limit["id"] = json!("selection/error_at_child_start");
    no_limit["sql"] = json!("SELECT id FROM fatal WHERE (a+b)<lim");
    no_limit["stage"] = json!("FilterProjection");
    let mut inside = no_limit.clone();
    inside["id"] = json!("selection/error_inside_child_chunk");
    inside["setup"][1] = json!(format!("INSERT INTO fatal VALUES {}", fails_at(9)));
    inside["handoff_rows"] = json!(9);
    inside["rows_before_error"] = before(9);
    at_end["selected_error"] = Value::Null;
    let write = json!({
        "id": "selection/strict_write_at_child_end",
        "setup": [
            "CREATE TABLE filtered(n VARCHAR(8),h VARCHAR(8),p VARCHAR(8),lim BIGINT,id BIGINT)",
            format!("INSERT INTO filtered VALUES {text}"),
            "CREATE TABLE boundary_dst(id BIGINT)",
        ],
        "blacklist": ["lt", "locate"],
        "sql": "INSERT INTO boundary_dst SELECT id FROM filtered WHERE LOCATE(n,h,p)<lim",
        "write": true,
        "strict": true,
        "readback": "SELECT id FROM boundary_dst",
        "stage": "FilterProjection",
        "handoff_rows": 64,
        "go": {"rows": [], "field_names": [], "error": {
            "code": 1292, "sqlstate": "22007", "message": "Truncated incorrect INTEGER value: '1late'",
        }},
    });
    let mut records = Vec::new();
    for (spec, inputs, outputs) in [
        (before_end, &[32][..], &[31][..]),
        (at_end, &[32][..], &[32][..]),
        (past_end, &[32, 1][..], &[32][..]),
        // A FilterProjection traces no reader chunk.
        (no_limit, &[][..], &[32][..]),
        (inside, &[][..], &[9][..]),
        // The write takes every row before the failing one, as Go's row at a
        // time does, and rolls back.
        (write, &[][..], &[32, 32][..]),
    ] {
        let record = run_case(&spec, &mut Fixture::new(), &mode);
        let result = &record["result"];
        for (key, selected) in [("rows", "rows_before_error"), ("error", "selected_error")] {
            let expected = spec.get(selected).filter(|_| enabled);
            let expected = expected.unwrap_or(&spec["go"][key]);
            assert_eq!(result[key], *expected, "{}: {key}", spec["id"]);
        }
        let stage = spec["stage"].as_str().unwrap();
        let trace_rows = |prefix: &str| {
            result["events"]
                .as_array()
                .unwrap()
                .iter()
                .map(|event| event.as_str().unwrap())
                .filter(|event| event.starts_with(prefix))
                .map(|event| {
                    event
                        .split_whitespace()
                        .find_map(|element| element.strip_prefix("rows="))
                        .unwrap()
                        .parse::<usize>()
                        .unwrap()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            trace_rows(&format!("TiForth SQL {stage} input ")),
            if enabled { inputs } else { &[][..] },
            "{}: actual reader chunks",
            spec["id"],
        );
        assert_eq!(
            trace_rows(&format!("TiForth SQL {stage} output ")),
            if enabled { outputs } else { &[][..] },
            "{}: completed handoffs",
            spec["id"],
        );
        records.push(record);
    }
    fs::write(
        env::var("TIFORTH_SELECTION_BOUNDARY_RESULT").unwrap(),
        serde_json::to_vec(&records).unwrap(),
    )
    .unwrap();
}

// docs/requirements.md#declared-not-null-at-host-receipt (Raft #refine task
// #17): each reader page carries its own physical validity under the route's
// input, which declares every field nullable (`input_fields_from`). The pull
// route reads the next page only after Selection and the fragment's outlet
// have drained the current one, so a page parked when the parent Chunk fills
// resumes and finishes before a page with another validity is read. Reader
// pages 2 and 4 store a NULL under the NOT NULL declaration of v; pages 1 and
// 3 do not.
#[test]
#[ignore = "run by the SQL host harness with isolated Selection switches"]
fn selection_page_validity_switches_between_parked_pages() {
    const ROWS: i64 = 128;
    const PAGE: i64 = 32;
    // Row 42 survives `w > 0` and is filtered by `v > 0`; row 100 by `w > 0`.
    const NULLS: [i64; 2] = [42, 100];
    let mode = env::var("TIDB_TIFORTH_ENABLED").unwrap();
    assert!(matches!(mode.as_str(), "off" | "on"));
    let enabled = mode == "on" && cfg!(feature = "tiforth");
    let w = |id: i64| if id % 5 == 0 { -1 } else { id };
    let values = (1..=ROWS)
        .map(|id| {
            let v = if NULLS.contains(&id) {
                "NULL".to_owned()
            } else {
                id.to_string()
            };
            format!("({id},{v},{})", w(id))
        })
        .collect::<Vec<_>>()
        .join(",");
    let spec = json!({
        "id": "receipt/page_validity_switches",
        "setup": [
            "CREATE TABLE page_validity (id BIGINT PRIMARY KEY, v BIGINT, w BIGINT)",
            format!("INSERT INTO page_validity VALUES {values}"),
        ],
        "declare_not_null": ["page_validity.v"],
        "blacklist": ["gt"],
        "chunk_rows": PAGE,
    });
    let sql = "SELECT * FROM page_validity WHERE w > 0 AND v > 0";
    // Computed from the inserted values, independently of either route.
    let expected: Vec<Value> = (1..=ROWS)
        .filter(|&id| w(id) > 0 && !NULLS.contains(&id))
        .map(|id| json!([id, id, id]))
        .collect();
    let mut fixture = Fixture::new();
    fixture.setup(&spec);
    let ctx = fixture.ctx(&spec);
    let stmt_before = ctx.statement_memory().stmt_tracker().bytes_consumed();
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
    assert_eq!(rows, expected, "{mode}: rows");
    assert!(
        chunks.len() > 1,
        "{mode}: the parent Chunk fills, {chunks:?}"
    );
    assert_eq!(
        ctx.statement_memory().stmt_tracker().bytes_consumed(),
        stmt_before,
        "{mode}: unreleased statement memory after close"
    );
    let shared: &[&str] = if enabled { &["Selection"] } else { &[] };
    check_shared_opens(&events, shared, "receipt/page_validity_switches");
    let value = |event: &str, key: &str| {
        event
            .split_whitespace()
            .find_map(|element| element.strip_prefix(key))
            .unwrap_or_else(|| panic!("{key} in {event}"))
            .to_owned()
    };
    let reads: Vec<usize> = events
        .iter()
        .filter(|event| event.starts_with("TiForth SQL Selection input "))
        .map(|event| value(event.as_str(), "rows=").parse::<usize>().unwrap())
        .filter(|&rows| rows != 0)
        .collect();
    // Each handoff of the pull route is one page's survivors (or a slice of
    // them) and records which slots its page carries nullable under the
    // declared NOT NULL output.
    let handoffs: Vec<(usize, String)> = events
        .iter()
        .filter(|event| event.starts_with("TiForth SQL Selection handoff "))
        .map(|event| {
            let rows: usize = value(event.as_str(), "rows=").parse().unwrap();
            (rows, value(event.as_str(), "relaxed="))
        })
        .collect();
    let id = |row: usize| rows[row][0].as_i64().unwrap();
    let page_of = |row: usize| (id(row) - 1) / PAGE;
    let page_has_null = |page: i64| NULLS.iter().any(|null| (null - 1) / PAGE == page);
    let mut checked = Vec::new();
    if enabled {
        assert_eq!(reads, [PAGE as usize; 4], "reader pages");
        assert_eq!(
            handoffs.iter().map(|(rows, _)| rows).sum::<usize>(),
            rows.len(),
            "handoff rows"
        );
        let mut start = 0usize;
        for (count, relaxed) in &handoffs {
            let page = page_of(start);
            assert!(
                (start..start + count).all(|row| page_of(row) == page),
                "a handoff spans reader pages at row {start}: {handoffs:?}"
            );
            // Slots 0 (id, the primary key) and 1 (v) are declared NOT NULL.
            // Every page carries both nullable, as the route's input declares
            // every field, whether or not the page stores a NULL; the host
            // applies their NOT NULL to the rows it receives.
            let wanted = "0,1";
            assert_eq!(relaxed, wanted, "page {page} handoff at row {start}");
            checked.push(json!({"page": page, "rows": count, "relaxed": relaxed}));
            start += count;
        }
        // A page cut by a full parent Chunk resumes in the next Next before
        // any later page is read. Both kinds of page must be cut this way.
        let mut paused = Vec::new();
        let mut boundary = 0usize;
        for chunk in &chunks[..chunks.len() - 1] {
            boundary += chunk;
            if page_of(boundary - 1) == page_of(boundary) {
                paused.push(page_of(boundary));
            }
        }
        assert!(paused.iter().any(|&page| page_has_null(page)), "{chunks:?}");
        assert!(
            paused.iter().any(|&page| !page_has_null(page)),
            "{chunks:?}"
        );
    } else {
        assert!(reads.is_empty() && handoffs.is_empty(), "{events:?}");
    }
    ctx.statement_memory().finish_statement();
    fs::write(
        env::var("TIFORTH_PAGE_VALIDITY_RESULT").unwrap(),
        serde_json::to_vec(&json!({
            "id": spec["id"], "sql": sql, "mode": mode, "fields": fields, "rows": rows.len(),
            "chunks": chunks, "reads": reads, "handoffs": checked,
        }))
        .unwrap(),
    )
    .unwrap();
}

#[test]
#[ignore = "run host-tests/tidb/run.sh to materialize fixtures and isolate process route switches"]
fn sql_cases() {
    let specs = read_fixture("TIFORTH_UNIT_FIXTURES");
    let mode = env::var("TIFORTH_UNIT_MODE").unwrap();
    let mut count_session = Fixture::new();
    let mut results = Vec::new();
    for spec in specs.as_array().unwrap() {
        let default_mode = matches!(mode.as_str(), "default_off" | "default_on");
        if default_mode != (spec["id"] == "count/default_switch") {
            continue;
        }
        let special = match spec["id"].as_str().unwrap() {
            "count/retained_owner" => "retain",
            "count/fail_before_write" => "injected",
            _ => "on",
        };
        if !default_mode && cfg!(feature = "tiforth") && mode != "off" && mode != special {
            continue;
        }
        let mut own;
        let fixture = if spec["shared"] == true {
            &mut count_session
        } else {
            own = Fixture::new();
            &mut own
        };
        results.push(run_case(spec, fixture, &mode));
    }
    fs::write(
        env::var("TIFORTH_UNIT_RESULT").unwrap(),
        serde_json::to_vec(&results).unwrap(),
    )
    .unwrap();
}

#[cfg(feature = "tiforth")]
#[test]
#[ignore = "replay with the archived SQL input and dedicated native temporary storage"]
fn native_hash_agg_spill() {
    let specs = read_fixture("TIFORTH_UNIT_FIXTURES");
    let stop = env::var("TIFORTH_UNIT_SPILL_STOP_AFTER_FIRST").as_deref() == Ok("on");
    let mut results = Vec::new();
    for spec in specs.as_array().unwrap() {
        let mut fixture = Fixture::new();
        fixture.setup(spec);
        let ctx = fixture.ctx(spec);
        let memory = ctx.statement_memory();
        let storage = memory
            .configured_spill_storage()
            .expect("fixture set native temp storage");
        let mut outcome =
            statement_replay::observe(&fixture, &ctx, spec["sql"].as_str().unwrap(), None);
        outcome["id"] = spec["id"].clone();
        outcome["remaining_files"] = json!(storage.path().read_dir().unwrap().count());
        outcome["process_spill_bytes"] = json!(storage.global_tracker().bytes_consumed());
        outcome["statement_spill_bytes"] = json!(memory.stmt_disk_tracker().bytes_consumed());
        if let Some(sql) = spec["same_session_rerun"].as_str() {
            let ctx = fixture.ctx(spec);
            let memory = ctx.statement_memory();
            let mut rerun = statement_replay::observe(&fixture, &ctx, sql, None);
            rerun["remaining_files"] = json!(storage.path().read_dir().unwrap().count());
            rerun["process_spill_bytes"] = json!(storage.global_tracker().bytes_consumed());
            rerun["statement_spill_bytes"] = json!(memory.stmt_disk_tracker().bytes_consumed());
            outcome["same_session_rerun"] = rerun;
        }
        if stop {
            outcome["caller_close"] = stop_query_after_first_page(&fixture, spec, false);
            outcome["caller_kill"] = stop_query_after_first_page(&fixture, spec, true);
            outcome["stop_remaining_files"] = json!(storage.path().read_dir().unwrap().count());
            outcome["stop_process_spill_bytes"] = json!(storage.global_tracker().bytes_consumed());
        }
        results.push(outcome);
    }
    fs::write(
        env::var("TIFORTH_UNIT_RESULT").unwrap(),
        serde_json::to_vec(&results).unwrap(),
    )
    .unwrap();
}

#[cfg(feature = "tiforth")]
#[test]
#[ignore = "run separate switch processes with the 513-group storage fixture"]
fn native_hash_agg_spill_pending_kill() {
    use std::sync::mpsc::sync_channel;
    use std::time::Duration;

    const DEADLINE: Duration = Duration::from_secs(5);
    let specs = read_fixture("TIFORTH_UNIT_FIXTURES");
    let [spec] = specs.as_array().unwrap().as_slice() else {
        panic!("one pressure fixture is required");
    };
    let enabled = env::var("TIDB_TIFORTH_ENABLED").as_deref() == Ok("on");
    let outcome = std::thread::scope(|scope| {
        let (opened, active) = sync_channel(1);
        let (begin, proceed) = sync_channel(1);
        let (stopped, terminal) = sync_channel(1);
        let owner = scope.spawn(move || {
            let mut fixture = Fixture::new();
            fixture.setup(spec);
            let ctx = fixture.ctx(spec);
            let memory = ctx.statement_memory();
            let opening = memory.stmt_tracker().bytes_consumed();
            let storage = memory.configured_spill_storage().unwrap();
            let pause = enabled.then(crate::driver::physical_builder::pause_next_spill_seal);
            let sql = spec["sql"].as_str().unwrap();
            let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
                panic!("expected the original SELECT");
            };
            EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
            let mut rs = driver::open_query_meta_stmt_with_physical(
                &query,
                None,
                &fixture.catalog,
                "test",
                &ctx,
            )
            .unwrap();
            opened
                .send((memory.sql_killer().clone(), storage.clone(), pause))
                .unwrap();
            proceed.recv_timeout(DEADLINE).unwrap();

            let mut page = rs.new_chunk();
            let error = rs.next(&mut page).unwrap_err().to_mysql_error();
            assert_eq!(page.num_rows(), 0);
            assert_eq!(error.code, 1317);
            assert_eq!(&error.state, b"70100");
            stopped
                .send(json!({
                    "code":error.code, "sqlstate":std::str::from_utf8(&error.state).unwrap(),
                    "message":error.message, "rows":page.num_rows(),
                }))
                .unwrap();
            rs.finish().unwrap();
            drop(rs);
            let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
            let close = json!({
                "opening_memory":opening, "statement_memory":memory.stmt_tracker().bytes_consumed(),
                "statement_disk":memory.stmt_disk_tracker().bytes_consumed(),
                "process_disk":storage.global_tracker().bytes_consumed(),
                "files":storage.path().read_dir().unwrap().count(), "events":events,
            });
            assert_eq!(close["statement_memory"], opening);
            for key in ["statement_disk", "process_disk", "files"] {
                assert_eq!(close[key], 0, "before statement retirement: {close}");
            }
            memory.finish_statement();
            let next = fixture.ctx(spec);
            assert!(std::sync::Arc::ptr_eq(
                &storage,
                &next.statement_memory().configured_spill_storage().unwrap()
            ));
            let successor = statement_replay::observe(&fixture, &next, sql, None);
            let mut rows = successor["rows"].as_array().unwrap().clone();
            let mut expected = spec["go"]["rows"].as_array().unwrap().clone();
            rows.sort_by_cached_key(Value::to_string);
            expected.sort_by_cached_key(Value::to_string);
            assert_eq!(rows, expected);
            assert!(successor["error"].is_null());
            assert_eq!(storage.path().read_dir().unwrap().count(), 0);
            assert_eq!(storage.global_tracker().bytes_consumed(), 0);
            (close, successor)
        });

        let (killer, storage, pause) = active.recv_timeout(DEADLINE).unwrap();
        let (error, pending) = if let Some((started, resume)) = pause {
            begin.send(()).unwrap();
            started
                .recv_timeout(DEADLINE)
                .expect("real spill seal to reach the worker");
            let file_bytes = storage
                .path()
                .read_dir()
                .unwrap()
                .map(|entry| entry.unwrap().metadata().unwrap().len())
                .sum::<u64>();
            let disk_bytes = storage.global_tracker().bytes_consumed();
            assert!(file_bytes > 0 && disk_bytes > 0);
            killer.send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
            // The worker is still paused. The native kill subscription must
            // wake Next without receiving its storage completion.
            let error = terminal
                .recv_timeout(DEADLINE)
                .expect("KILL woke pending spill");
            assert_eq!(storage.global_tracker().bytes_consumed(), disk_bytes);
            resume.send(()).unwrap();
            (
                error,
                json!({"physical_bytes":file_bytes, "tracked_bytes":disk_bytes}),
            )
        } else {
            // Native control for KILL before the first result can be delivered.
            killer.send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
            begin.send(()).unwrap();
            (terminal.recv_timeout(DEADLINE).unwrap(), Value::Null)
        };
        let (close, successor) = owner.join().unwrap();
        json!({"error":error, "pending":pending, "before_retirement":close, "next_statement":successor})
    });
    fs::write(
        env::var("TIFORTH_UNIT_RESULT").unwrap(),
        serde_json::to_vec(&outcome).unwrap(),
    )
    .unwrap();
}

// Use just the original cases that exercise allocator admission and ownership.
#[cfg(all(feature = "tiforth", not(feature = "tiforth-jemalloc")))]
#[test]
#[ignore = "run by the system allocator harness in separate switch processes"]
fn system_allocator() {
    let specs = read_fixture("TIFORTH_UNIT_FIXTURES");
    let mode = env::var("TIFORTH_UNIT_MODE").unwrap();
    let ids: &[&str] = match mode.as_str() {
        "off" => &[
            "projection/nested_and",
            "projection_control/dense",
            "count/retained_owner",
            "count/reordered",
        ],
        "on" => &[
            "projection/nested_and",
            "projection_control/dense",
            "count/reordered",
        ],
        "retain" => &["count/retained_owner"],
        _ => panic!("unexpected system allocator mode {mode}"),
    };
    let results: Vec<_> = ids
        .iter()
        .map(|id| {
            let spec = specs
                .as_array()
                .unwrap()
                .iter()
                .find(|spec| spec["id"] == *id)
                .unwrap_or_else(|| panic!("missing allocator fixture {id}"));
            run_case(spec, &mut Fixture::new(), &mode)
        })
        .collect();
    fs::write(
        env::var_os("TIFORTH_UNIT_RESULT").unwrap(),
        serde_json::to_vec(&results).unwrap(),
    )
    .unwrap();
}

#[path = "host_parity_bounded.rs"]
mod bounded;
pub(crate) use bounded::ru;

#[path = "host_parity_meters.rs"]
mod meters;

#[cfg(feature = "tiforth")]
const fn site_key(site: tiforth_memory::SiteId) -> [u16; 2] {
    [site.version(), site.site()]
}

#[path = "host_parity_physical_sql.rs"]
pub(crate) mod physical_sql;
