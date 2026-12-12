//! Observations on the disposable host's actual physical build and open paths.
use super::*;

use std::sync::atomic::{AtomicUsize, Ordering};

static SESSION_TRACKER: AtomicUsize = AtomicUsize::new(0);
static FIXTURE_SESSION: AtomicUsize = AtomicUsize::new(0);

pub fn begin_native_fixture(memory: &crate::SessionMemory) -> impl Drop {
    struct Fixture;
    impl Drop for Fixture {
        fn drop(&mut self) {
            FIXTURE_SESSION.store(0, Ordering::Release);
        }
    }
    let identity = std::sync::Arc::as_ptr(memory.session_tracker()) as usize;
    assert!(
        FIXTURE_SESSION
            .compare_exchange(0, identity, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    );
    Fixture
}

#[cfg(feature = "tiforth")]
pub(super) fn configure_fixture(ctx: &crate::StmtContext, state: &mut BuildState) {
    let fixture = FIXTURE_SESSION.load(Ordering::Acquire);
    if fixture != 0
        && std::sync::Arc::as_ptr(ctx.statement_memory().session_tracker()) as usize == fixture
    {
        state.tiforth_root = None;
        state.tiforth_projection_root = false;
        state.tiforth_selection_root = false;
        state.tiforth_push_root = false;
        state.tiforth_hashjoin_root = false;
        // The StreamAgg route no longer declines under execution-info
        // collection (#17), so a native EXPLAIN ANALYZE control clears it.
        #[cfg(feature = "tiforth-product-hash-agg")]
        {
            state.tiforth_stream_agg = false;
        }
    }
}
thread_local! { static IN_SUBJECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

struct TraceScope(bool);

impl Drop for TraceScope {
    fn drop(&mut self) {
        IN_SUBJECT.set(self.0);
    }
}

fn scope(active: bool) -> TraceScope {
    TraceScope(IN_SUBJECT.replace(active))
}

pub fn begin_subject(memory: &crate::SessionMemory) -> impl Drop {
    struct Subject {
        _scope: TraceScope,
    }
    impl Drop for Subject {
        fn drop(&mut self) {
            SESSION_TRACKER.store(0, Ordering::Release);
        }
    }
    let identity = std::sync::Arc::as_ptr(memory.session_tracker()) as usize;
    assert_eq!(SESSION_TRACKER.swap(identity, Ordering::AcqRel), 0);
    Subject {
        _scope: scope(true),
    }
}

fn belongs_to_subject(memory: &crate::StatementMemory) -> bool {
    // Either TCP fixture attributes its server's client statements.
    if (std::env::var_os("TIFORTH_WINDOW_TCP_TRACE").is_some()
        || std::env::var_os("TIFORTH_HASHJOIN_TCP_TRACE").is_some())
        && client_statement(memory)
    {
        return true;
    }
    let observed = SESSION_TRACKER.load(Ordering::Acquire);
    observed != 0 && std::sync::Arc::as_ptr(memory.session_tracker()) as usize == observed
}

/// A statement a client sent on its connection. The server's internal
/// sessions (the domain's session pool) carry connection ids too, but what
/// they run is restricted SQL.
fn client_statement(memory: &crate::StatementMemory) -> bool {
    memory.sql_killer().conn_id.load(Ordering::Acquire) != 0 && !memory.in_restricted_sql()
}

pub(super) fn enter(ctx: Option<&crate::StmtContext>) -> impl Drop {
    scope(ctx.is_some_and(|c| belongs_to_subject(&c.statement_memory())))
}

/// Whether a statement's executors and its run's steps are in the subject
/// (`enter_joined`, `join`). An executor asks once when it opens, and a run
/// once when it opens: the subject session and the TCP fixtures' switches do
/// not change while the statement runs, and asking reads the environment.
pub(super) fn joins_subject(memory: &crate::StatementMemory) -> bool {
    belongs_to_subject(memory)
}

/// Enters the subject exactly when `joins`, as `enter` does for an executor
/// whose statement's answer is `joins`.
pub(super) fn enter_joined(joins: bool) -> impl Drop {
    scope(joins)
}

/// A run's step joins its statement's subject when `joins`. A thread already
/// in the subject stays in it: the writer that runs a step inline keeps the
/// scope it waits under even when the step's statement is not the subject
/// session's (the row corpus's bound projection opens its own `StmtContext`).
pub(super) fn join(joins: bool) -> impl Drop {
    scope(enabled() || joins)
}

#[cfg(test)]
pub(super) fn test_subject(active: bool) -> impl Drop {
    scope(active)
}

/// `begin_subject` for lib tests, one test at a time: the subject session is
/// process-wide.
#[cfg(test)]
pub(super) fn test_session_subject(memory: &crate::SessionMemory) -> impl Drop {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    struct Serial<S, G> {
        _subject: S,
        _serial: G,
    }
    impl<S, G> Drop for Serial<S, G> {
        fn drop(&mut self) {}
    }
    let serial = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    Serial {
        _subject: begin_subject(memory),
        _serial: serial,
    }
}

pub(super) fn enabled() -> bool {
    IN_SUBJECT.get()
}

pub(crate) fn storage_plan(
    ctx: &crate::StmtContext,
    plans: &[&PhysicalPlan],
    executors: &[tidb_proto::tipb::Executor],
) {
    use prost::Message;
    if !belongs_to_subject(&ctx.statement_memory()) || executors.is_empty() {
        return;
    }
    assert_eq!(plans.len(), executors.len());
    for (ordinal, (plan, executor)) in plans.iter().zip(executors).enumerate() {
        if matches!(plan, PhysicalPlan::Selection(_)) {
            let descriptor = executor
                .encode_to_vec()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>();
            eprintln!(
                "TIFORTH_ROW_STORAGE_SELECTION {} {ordinal} {descriptor}",
                plan.id()
            );
        }
    }
}

/// The adapter's driver lines (per statement, per page, per read). A host
/// parity subject prefixes them; outside one they are written only with
/// `TIFORTH_EXPERIMENT_SQL_ROUTE_TRACE=on`, so a server with tracing off
/// writes nothing to stderr per statement or page.
pub(super) fn log_adapter(message: std::fmt::Arguments<'_>) {
    if enabled() {
        eprintln!("TIFORTH_ROW_ADAPTER {message}");
    } else if route_trace() {
        eprintln!("{message}");
    }
}

/// `TIFORTH_EXPERIMENT_SQL_ROUTE_TRACE=on`, read once per process.
pub(super) fn route_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TIFORTH_EXPERIMENT_SQL_ROUTE_TRACE").as_deref() == Ok("on"))
}

pub(super) fn plan(plan: &PhysicalPlan, place: &str) {
    let kind = match plan {
        PhysicalPlan::Projection(projection)
            if projection
                .exprs
                .iter()
                .any(|e| !matches!(e, Expression::Column(_))) =>
        {
            "Projection"
        }
        PhysicalPlan::Projection(_) => "ColumnMapping",
        PhysicalPlan::Selection(_) => "Selection",
        PhysicalPlan::HashAgg(_) => "HashAgg",
        PhysicalPlan::StreamAgg(_) => "StreamAgg",
        PhysicalPlan::HashJoin(_) => "HashJoin",
        PhysicalPlan::Limit(_) => "Limit",
        PhysicalPlan::Window(_) => "Window",
        PhysicalPlan::TableReader(_) => "TableReader",
        PhysicalPlan::IndexReader(_) => "IndexReader",
        PhysicalPlan::TableScan(_) => "TableScan",
        PhysicalPlan::IndexScan(_) => "IndexScan",
        _ => go_executor_next_region(plan).unwrap_or("PhysicalPlan"),
    };
    #[cfg(test)]
    if place == "root" {
        crate::host_parity::trace(format_args!("plan {} {kind}", plan.id()));
    }
    if !enabled() {
        return;
    }
    let children = plan
        .children()
        .iter()
        .map(|child| child.id().to_string())
        .collect::<Vec<_>>()
        .join(",");
    eprintln!("TIFORTH_ROW_PLAN {} {place} {kind} [{children}]", plan.id());
    if let PhysicalPlan::TableReader(reader) = plan {
        if let Some(storage) = reader.table_plan.as_deref() {
            tree(storage, "storage");
        }
    }
}

fn tree(root: &PhysicalPlan, place: &str) {
    plan(root, place);
    for child in root.children() {
        tree(child, place);
    }
}

pub(super) fn build(root: &PhysicalPlan) {
    if enabled() {
        tree(root, "root");
        return;
    }
    #[cfg(test)]
    if crate::host_parity::recording() {
        tree(root, "root");
    }
}

static CAPTURE_EDGES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_edge_capture(active: bool) {
    CAPTURE_EDGES.store(active, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn capturing_edges() -> bool {
    CAPTURE_EDGES.load(std::sync::atomic::Ordering::Relaxed)
}

static CAPTURE_BUDGET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_budget_capture(active: bool) {
    CAPTURE_BUDGET.store(active, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn trace_budget(plan: &PhysicalPlan, ctx: &crate::StmtContext) {
    if !enabled() || !CAPTURE_BUDGET.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let memory = ctx.statement_memory();
    let stmt = memory.stmt_tracker();
    let session = memory.session_tracker();
    eprintln!(
        "TIFORTH_ROW_BUDGET {}",
        serde_json::json!({"plan_id":plan.id(),
        "statement_label":stmt.label(),"session_label":session.label(),
        "statement_limit":stmt.get_bytes_limit(),"session_limit":session.get_bytes_limit(),
        "connection_id":session.session_id.load(std::sync::atomic::Ordering::Relaxed),
        "statement_peak":stmt.max_consumed(),"session_peak":session.max_consumed()})
    );
}

/// Fault the same TableReader in both native and TiForth routes before it
/// starts its second request. The existing Next observer records the error.
pub(super) fn before_reader_next(
    plan: i64,
    pulls: &mut Option<usize>,
) -> Result<(), crate::ExecError> {
    if !enabled() || std::env::var_os("TIFORTH_ROW_SECOND_READ_FAILURE").is_none() {
        return Ok(());
    }
    if let Some(pulls) = pulls {
        *pulls += 1;
        if *pulls == 2 {
            eprintln!("TIFORTH_ROW_READER_FAULT plan={plan} next={pulls}");
            return Err(crate::ExecError::Mysql(tidb_terror::MysqlError::from_parts(
                1105,
                *b"HY000",
                "injected native reader failure after the first chunk",
            )));
        }
    }
    Ok(())
}

pub(super) fn warning_bookmark(ctx: Option<&crate::StmtContext>) -> (usize, usize) {
    ctx.map(|ctx| (ctx.warning_count(), ctx.cop_warning_sink().len()))
        .unwrap_or_default()
}

pub(super) fn capture(
    plan_id: i64,
    child: &dyn Executor,
    batch: &Chunk,
    result: &Result<(), crate::ExecError>,
    ctx: Option<&crate::StmtContext>,
    bookmark: (usize, usize),
) {
    use serde_json::{Value, json};
    use tidb_datatype::Datum;
    let tracing_edges = plan_id > 0 && enabled() && capturing_edges();
    #[cfg(test)]
    let physical_reader = crate::host_parity::physical_sql::is_source_reader(child.host_parity_type());
    #[cfg(not(test))]
    let physical_reader = false;
    if !tracing_edges && !physical_reader {
        return;
    }
    let types = child.ret_field_types();
    let fields: Vec<_> = types.iter().zip(&child.schema().columns).map(|(ty, column)| {
        json!({"name":column.orig_name,"type":ty.code().mysql_type(),"flags":ty.raw_flags(),
            "width":ty.flen(),"decimal":ty.decimal(),"charset":ty.charset_name(),"collation":ty.collation_name()})
    }).collect();
    let hex = |bytes: &[u8]| {
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    let mut rows = Vec::new();
    let mut datum_hex: Vec<Vec<String>> = Vec::new();
    if result.is_ok() {
        for index in 0..batch.num_rows() {
            let datums = batch.get_row(index).get_datum_row(types);
            datum_hex.push(
                datums
                    .iter()
                    .map(|datum| {
                        hex(&tidb_codec::encode_value(std::slice::from_ref(datum))
                            .expect("edge SQL datum"))
                    })
                    .collect(),
            );
            rows.push(
                datums
                    .into_iter()
                    .map(|datum| match datum {
                        Datum::Null => Value::Null,
                        Datum::Int(value) => json!(value),
                        Datum::UInt(value) => json!(value),
                        Datum::Real(value) | Datum::Float32(value) => json!(value),
                        other => match String::from_utf8(other.to_bytes().expect("edge SQL datum"))
                        {
                            Ok(value) => json!(value),
                            Err(error) => json!({"hex":hex(error.as_bytes())}),
                        },
                    })
                    .collect::<Vec<_>>(),
            );
        }
    }
    let diagnostic = |code: u16, state: &str, level: &str, encoded: &str| {
        let bytes = tidb_hack::raw_bytes::str_to_bytes(encoded);
        let mut item =
            json!({"code":code,"sqlstate":state,"message":String::from_utf8_lossy(&bytes)});
        if !level.is_empty() {
            item["level"] = json!(level);
        }
        if std::str::from_utf8(&bytes).is_err() {
            item["message_hex"] = json!(hex(&bytes));
        }
        item
    };
    let warning = |code, level: &str, message: &str| {
        diagnostic(code, tidb_mysql::errors::mysql_state(code), level, message)
    };
    let mut conditions = Vec::new();
    if let Some(ctx) = ctx {
        conditions.extend(
            ctx.row_parity_local_warnings(bookmark.0)
                .iter()
                .map(|entry| warning(entry.code(), &entry.level, entry.message())),
        );
        conditions.extend(
            ctx.cop_warning_sink()
                .warnings()
                .iter()
                .skip(bookmark.1)
                .map(|entry| {
                    let code = u16::try_from(entry.code.unwrap_or(1105)).unwrap_or(1105);
                    warning(code, entry.level.as_str(), &entry.message)
                }),
        );
    }
    let error = result.as_ref().err().map(|err| {
        let error = DriverError::from(err.clone()).to_mysql_error();
        diagnostic(
            error.code,
            std::str::from_utf8(&error.state).unwrap(),
            "",
            &error.message,
        )
    });
    let page = json!({"plan_id":plan_id,"fields":fields,"rows":rows,
                      "datum_hex":datum_hex,"conditions":conditions,"eof":result.is_ok() && batch.num_rows() == 0,"error":error});
    #[cfg(test)]
    if physical_reader {
        crate::host_parity::physical_sql::reader_page(child.host_parity_type(), &page);
    }
    if tracing_edges {
        eprintln!("TIFORTH_ROW_NEXT {page}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The TCP fixtures attribute the statements clients send on their
    /// connections, not the restricted SQL of the server's internal sessions,
    /// which carry connection ids as well.
    #[test]
    fn tcp_fixtures_attribute_client_statements_not_internal_sessions() {
        let connection = crate::SessionMemory::new(-1, tidb_vardef::OomAction::Cancel, 7);
        assert!(client_statement(&connection.statement()));
        assert!(!client_statement(&connection.statement().with_restricted_sql(true)));
        let unconnected = crate::SessionMemory::new(-1, tidb_vardef::OomAction::Cancel, 0);
        assert!(!client_statement(&unconnected.statement()));
    }
}
