//! Run the shared SQL inputs through the jemalloc server's real session API.
use super::{GeneralExecuteOutcome, QueryResult, QuerySession};
use prost::Message;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, env, fs, io::Write};
use tidb_ast::{CreateTableTemporary, DdlStmt, DmlStmt, QueryStmt, Stmt};
use tidb_datatype::{Datum, FieldType};
use tidb_expr::EvalErrorSql;
use tidb_executor::stmt_ctx_build::StmtCtxSession;
use tidb_session::{
    Session,
    domain::{mock_store::MockStoreDomain, resultset_source::ResultSetSource},
};
use tidb_terror::MysqlError;

#[path = "host_parity_row_cop_capture.rs"]
mod cop_capture;

#[derive(Deserialize)]
struct Input {
    id: String,
    input_sha256: String,
    sql: String,
    #[serde(default)]
    prepared: bool,
    #[serde(default)]
    strict: bool,
    #[serde(default)]
    database: String,
    #[serde(default)]
    chunk_rows: usize,
    #[serde(default)]
    concurrency: usize,
    #[serde(default)]
    quota: i64,
    #[serde(default)]
    read_quota: bool,
    spill: Option<bool>,
    #[serde(default)]
    blacklist: Vec<String>,
    setup: Vec<String>,
    scans: BTreeMap<String, String>,
    #[serde(default)]
    edge_trace: bool,
    #[serde(default)]
    show_warnings: bool,
    #[serde(default)]
    readback: String,
    #[serde(default)]
    defaults: String,
    #[serde(default)]
    bound_expr: String,
    #[serde(default)]
    scan_sql: String,
}

fn diagnostic_message(mut detail: Value, encoded: &str) -> Value {
    let bytes = tidb_hack::raw_bytes::str_to_bytes(encoded);
    detail["message"] = json!(String::from_utf8_lossy(&bytes));
    if std::str::from_utf8(&bytes).is_err() {
        detail["message_hex"] = json!(hex(&bytes));
    }
    detail
}

fn error_value(error: MysqlError) -> Value {
    diagnostic_message(
        json!({"code":error.code,"sqlstate":std::str::from_utf8(&error.state).unwrap()}),
        &error.message,
    )
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn cell(datum: Datum) -> (Value, Option<String>) {
    let raw = match &datum {
        Datum::String(_)
        | Datum::Bytes(_)
        | Datum::BinaryLiteral(_)
        | Datum::Bit(_)
        | Datum::Raw(_) => Some(hex(&datum.to_bytes().expect("SQL bytes datum"))),
        _ => None,
    };
    let value = match datum {
        Datum::Null => Value::Null,
        Datum::Int(value) => json!(value),
        Datum::UInt(value) => json!(value),
        Datum::Real(value) | Datum::Float32(value) => json!(value),
        datum => match String::from_utf8(datum.to_bytes().expect("SQL result datum")) {
            Ok(text) => json!(text),
            Err(error) => {
                json!({"hex":hex(error.as_bytes())})
            }
        },
    };
    (value, raw)
}

fn field_value(name: &str, ty: &FieldType) -> Value {
    json!({"name":name,"type":ty.code().mysql_type(),"flags":ty.raw_flags(),
        "width":ty.flen(),"decimal":ty.decimal(),"charset":ty.charset_name(),"collation":ty.collation_name()})
}

fn open<'a>(
    session: &'a mut Session,
    sql: &str,
    prepared: bool,
) -> Result<Option<QueryResult<'a>>, MysqlError> {
    if prepared {
        let statement = QuerySession::prepare_general(session, sql)?;
        assert_eq!(statement.parameter_count(), 0, "{sql}");
        return match QuerySession::execute_general(session, &statement, &[])? {
            GeneralExecuteOutcome::Rows(result) => Ok(Some(result)),
            GeneralExecuteOutcome::Write(_) => Ok(None),
        };
    }
    let statement = QuerySession::parse_statement(session, sql)?;
    Ok(QuerySession::execute_stmt(session, sql, &statement)?)
}

pub(super) fn observe(session: &mut Session, sql: &str, prepared: bool, chunk: usize) -> Value {
    observe_with_kill(session, sql, prepared, chunk, None)
}

fn observe_with_kill(
    session: &mut Session,
    sql: &str,
    prepared: bool,
    chunk: usize,
    kill_after: Option<usize>,
) -> Value {
    let kill = kill_after.map(|rows| (rows, session.sql_killer()));
    let mut rows = Vec::new();
    let mut bytes_hex = Vec::new();
    let mut fields = Vec::new();
    let mut pages = Vec::new();
    let error = match open(session, sql, prepared) {
        Ok(Some(mut result)) => {
            let source = result.source();
            let mut pulled = source.next_batch(chunk);
            let types = source.field_types().to_vec();
            match source.fields() {
                Ok(metadata) => {
                    for (index, field) in metadata.into_iter().enumerate() {
                        let ft = field.field_type;
                        let value = match types.get(index) {
                            Some(ty) => field_value(&field.name, ty),
                            None => {
                                json!({"name":field.name,"type":ft.code.mysql_type(),"flags":ft.flags,
                                "width":ft.flen.map_or(-1, i64::from),"decimal":ft.decimal.map_or(-1, i64::from),
                                "charset":ft.collation.charset().name(),"collation":ft.collation.name()})
                            }
                        };
                        fields.push(value);
                    }
                }
                Err(error) if pulled.is_ok() => pulled = Err(error),
                Err(_) => (),
            }
            let failure = loop {
                match pulled {
                    Ok(batch) if batch.is_empty() => break source.finish().err(),
                    Ok(batch) => {
                        pages.push(batch.len());
                        for row in batch {
                            let (values, bytes): (Vec<_>, Vec<_>) =
                                row.into_iter().map(cell).unzip();
                            rows.push(values);
                            bytes_hex.push(bytes);
                        }
                        if let Some((count, killer)) = &kill {
                            if rows.len() == *count {
                                killer.send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
                            }
                        }
                        pulled = source.next_batch(chunk);
                    }
                    Err(error) => break Some(error),
                }
            };
            let close = source.close().err();
            failure.or(close)
        }
        Ok(None) => None,
        Err(error) => Some(error),
    };
    let conditions: Vec<_> = session
        .warnings()
        .iter()
        .map(|condition| {
            diagnostic_message(
                json!({"level":condition.level,"code":condition.code(),
                "sqlstate":tidb_mysql::errors::mysql_state(condition.code())}),
                condition.message(),
            )
        })
        .collect();
    json!({"sql":sql,"rows":rows,"bytes_hex":bytes_hex,"fields":fields,"pages":pages,"conditions":conditions,"error":error.map(error_value)})
}

fn bound_rows(session: &mut Session, spec: &Input, chunk: usize) -> Result<Value, MysqlError> {
    let data: Vec<_> = spec
        .bound_expr
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect();
    assert_eq!(data.len() * 2, spec.bound_expr.len());
    let pb = tidb_proto::tipb::Expr::decode(data.as_slice()).unwrap();
    let mut scan = open(session, &spec.scan_sql, false)?.expect("bound expression scan");
    let source = scan.source();
    let field_types = source.field_types().to_vec();
    let names: Vec<_> = source
        .fields()?
        .into_iter()
        .map(|field| field.name)
        .collect();
    let mut input_rows = Vec::new();
    loop {
        let batches = source.next_batch(chunk)?;
        if batches.is_empty() {
            break;
        }
        input_rows.extend(batches);
    }
    source.finish()?;
    source.close()?;
    let enabled = env::var("TIFORTH_EXPERIMENT_SQL_PROJECTION").as_deref() == Ok("on");
    let ctx = tidb_sessionctx::StmtContext::for_query();
    let mut rows = Vec::new();
    let mut bytes_hex = Vec::new();
    let mut emit = |row: Vec<Datum>| {
        let (values, bytes): (Vec<_>, Vec<_>) = row.into_iter().map(cell).unzip();
        rows.push(values);
        bytes_hex.push(bytes);
    };
    let mut fields = Vec::new();
    let decoded = if enabled {
        tidb_expr::distsql_builtin::row_bound_locate(&pb, &field_types)
    } else {
        tidb_expr::distsql_builtin::pb_to_expr(&pb, &field_types)
    };
    let error = match decoded {
        Ok(expr) => {
            fields.push(field_value(
                "",
                expr.static_type().expect("bound field type"),
            ));
            if enabled {
                tidb_executor::driver::row_bound_projection(
                    expr, &names, &field_types, input_rows, chunk, &ctx, &mut emit,
                )
                .err()
            } else {
                let mut row = tidb_chunk::mutrow::MutRow::mut_row_from_types(&field_types);
                let mut terminal = None;
                for values in input_rows {
                    row.set_datums(&values);
                    match expr.eval(&ctx, row.to_row()) {
                        Ok(value) => emit(vec![value]),
                        Err(error) => {
                            terminal = Some(error.to_mysql_error());
                            break;
                        }
                    }
                }
                terminal
            }
        }
        Err(error) => Some(MysqlError::from(error)),
    };
    let conditions: Vec<_> = ctx.row_parity_local_warnings(0).iter().map(|entry| {
        diagnostic_message(json!({"code":entry.code(),"level":entry.level,
            "sqlstate":tidb_mysql::errors::mysql_state(entry.code())}), entry.message())
    }).collect();
    let codec = if enabled {
        "tidb_expr::distsql_builtin::row_bound_locate"
    } else {
        "tidb_expr::distsql_builtin::pb_to_expr"
    };
    let executable = if enabled {
        "TiForth SQL projection adapter"
    } else {
        "Rust TiDB Expression::eval"
    };
    Ok(
        json!({"sql":spec.sql,"scan_sql":spec.scan_sql,"bound_expr":spec.bound_expr,
        "bound_codec":codec,"bound_executor":executable,
        "rows":rows,"bytes_hex":bytes_hex,"fields":fields,"conditions":conditions,"error":error.map(error_value)}),
    )
}

fn command(session: &mut Session, sql: &str) -> Result<(), Value> {
    match open(session, sql, false) {
        Ok(None) => Ok(()),
        Ok(Some(mut result)) => result
            .source()
            .close()
            .map_err(|err| json!({"sql":sql,"error":error_value(err)})),
        Err(error) => Err(json!({"sql":sql,"error":error_value(error)})),
    }
}

fn sealed_table_load(session: &mut Session, setup: &[String]) -> Result<(String, usize), Value> {
    let [create, insert] = setup else {
        return Err(json!({"proof":"one empty table and one load required"}));
    };
    let parse = |session: &mut Session, sql: &str| {
        QuerySession::parse_statement(session, sql)
            .map_err(|error| json!({"sql":sql,"error":error_value(error.into())}))
    };
    let create_node = parse(session, create)?;
    let insert_node = parse(session, insert)?;
    let (Stmt::Ddl(ddl), Stmt::Dml(dml)) = (&create_node, &insert_node) else {
        return Err(json!({"proof":"expected CREATE and INSERT"}));
    };
    let (DdlStmt::CreateTable(table), DmlStmt::Insert(load)) = (ddl.as_ref(), dml.as_ref()) else {
        return Err(json!({"proof":"expected CREATE TABLE and INSERT"}));
    };
    let [name] = table.name.as_slice() else {
        return Err(json!({"proof":"table must belong to the caller's fresh schema"}));
    };
    if table.temporary != CreateTableTemporary::None
        || table.if_not_exists || table.like_table.is_some() || table.ctas.is_some()
        || !table.table_options.is_empty() || table.partitioning.is_some()
        || table.name != load.table || load.replace || load.ignore || load.rows.is_empty()
        || load.source.is_some() || !load.on_duplicate.is_empty()
        || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(json!({"proof":"CREATE and INSERT must load one newly owned ordinary table"}));
    }
    for (sql, node) in [(create, &create_node), (insert, &insert_node)] {
        if QuerySession::execute_stmt(session, sql, node)
            .map_err(|error| json!({"sql":sql,"error":error_value(error.into())}))?.is_some()
        {
            return Err(json!({"proof":"setup must finish without an open result"}));
        }
    }
    let rows = usize::try_from(QuerySession::affected_rows(session)).unwrap();
    Ok((name.clone(), rows))
}

fn can_complete_read(session: &mut Session, sql: &str) -> bool {
    let Ok(Stmt::Query(query)) = QuerySession::parse_statement(session, sql) else {
        return false;
    };
    matches!(query.as_ref(), QueryStmt::Select(select)
        if select.limit.is_none() && select.lock.is_none() && select.into_outfile.is_none())
}

fn run_subject(
    domain: &std::sync::Arc<MockStoreDomain>,
    spec: &Input,
    index: usize,
    complete_read_pilot: bool,
) -> Result<Value, Value> {
    let spill_directory = spec
        .spill
        .filter(|enabled| *enabled)
        .map(|_| tempfile::tempdir().expect("isolated SQL spill directory"));
    let mut session = domain.new_session().unwrap();
    if let Some(directory) = &spill_directory {
        let storage = tidb_spill_storage::SpillStorage::open(tidb_spill_storage::SpillStorageSpec {
            path: directory.path().to_path_buf(),
            quota_bytes: -1,
            encryption: "plaintext".parse().expect("native spill encryption"),
        })
        .expect("the SQL spill case has a native temporary store");
        session.set_spill_storage(std::sync::Arc::new(storage));
    }
    let db = if spec.database.is_empty() {
        format!("host_parity_{index}")
    } else {
        spec.database.clone()
    };
    if spec.database.is_empty() {
        command(
            &mut session,
            &format!("CREATE DATABASE {db} CHARACTER SET utf8mb4 COLLATE utf8mb4_bin"),
        )?;
    }
    let use_db = format!("USE {db}");
    command(&mut session, &use_db)?;
    command(&mut session, "SET NAMES utf8mb4 COLLATE utf8mb4_bin")?;
    let chunk = if spec.chunk_rows == 0 {
        32
    } else {
        spec.chunk_rows
    };
    let concurrency = spec.concurrency.max(1);
    command(
        &mut session,
        &format!(
            "SET tidb_init_chunk_size={chunk},tidb_max_chunk_size={chunk},tidb_opt_projection_push_down=0,tidb_projection_concurrency=1,tidb_executor_concurrency={concurrency},tidb_enable_collect_execution_info=OFF"
        ),
    )?;
    let unit_concurrency = unit_concurrency();
    if let Some((_, settings, _)) = &unit_concurrency {
        command(&mut session, &format!("SET {settings}"))?;
    }
    let mode = if spec.strict {
        "STRICT_TRANS_TABLES"
    } else {
        ""
    };
    command(&mut session, &format!("SET sql_mode='{mode}'"))?;
    let mut prior_spill = None;
    let observation = (|| {
        for function in &spec.blacklist {
            assert!(
                function
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
            );
            command(
                &mut session,
                &format!(
                    "INSERT INTO mysql.expr_pushdown_blacklist VALUES ('{function}','tikv','host-parity')"
                ),
            )?;
        }
        if !spec.blacklist.is_empty() {
            command(&mut session, "ADMIN RELOAD EXPR_PUSHDOWN_BLACKLIST")?;
        }
        let mut sealed_table = None;
        {
            // Load the original data through the host before measuring the
            // subject. Some loaders use INSERT SELECT with unrelated functions.
            let _fixture = tidb_executor::driver::begin_native_fixture(session.session_memory_ref());
            if complete_read_pilot {
                // Only this caller opens the private schema for writes.
                sealed_table = Some(sealed_table_load(&mut session, &spec.setup)?);
            } else {
                for sql in &spec.setup {
                    command(&mut session, sql)?;
                }
            }
        }
        if let Some(spill) = spec.spill {
            let setting = observe(
                &mut session,
                "SELECT @@GLOBAL.tidb_enable_tmp_storage_on_oom",
                false,
                chunk,
            );
            let old = &setting["rows"][0][0];
            prior_spill = Some(match old.as_str() {
                Some("ON" | "OFF") => old.as_str().unwrap().to_owned(),
                _ if old == 1 => "ON".to_owned(),
                _ if old == 0 => "OFF".to_owned(),
                _ => return Err(setting),
            });
            let value = if spill { "ON" } else { "OFF" };
            command(
                &mut session,
                &format!("SET GLOBAL tidb_enable_tmp_storage_on_oom={value}"),
            )?;
        }
        let quota_set = if spec.quota > 0 {
            session.set_connection_id(1);
            let set = observe(
                &mut session,
                &format!("SET tidb_mem_quota_query={}", spec.quota),
                false,
                chunk,
            );
            if !set["error"].is_null() {
                return Err(set);
            }
            Some(set)
        } else {
            None
        };
        let quota = (spec.read_quota || spec.quota > 0).then(|| {
            observe(
                &mut session,
                "SELECT @@SESSION.tidb_mem_quota_query",
                false,
                chunk,
            )
        });
        let mut meta = domain.new_session().unwrap();
        command(&mut meta, &use_db)?;
        command(&mut meta, "SET NAMES utf8mb4 COLLATE utf8mb4_bin")?;
        let action = observe(
            &mut meta,
            "SELECT @@GLOBAL.tidb_mem_oom_action",
            false,
            chunk,
        );
        if !action["error"].is_null() {
            return Err(action);
        }
        let oom_action = action["rows"][0][0].as_str().expect("native OOM action");
        let scans: BTreeMap<_, _> = spec
            .scans
            .iter()
            .map(|(table, sql)| (table, observe(&mut meta, sql, false, chunk)))
            .collect();
        let storage = if cop_capture::Capture::requested(&spec.id) {
            let mut ids = Vec::new();
            for table in spec.scans.keys() {
                let sql = format!("SELECT TIDB_TABLE_ID FROM information_schema.tables WHERE table_schema=DATABASE() AND table_name='{table}'");
                let table_id = observe(&mut meta, &sql, false, chunk);
                let Some(id) = table_id["rows"][0][0].as_i64() else {
                    return Err(table_id);
                };
                ids.push(id);
            }
            Some(cop_capture::Capture::for_subject(&spec.id, session.connection_id(), ids))
        } else {
            None
        };
        let bounded_read = match &sealed_table {
            Some((name, rows)) if can_complete_read(&mut session, &spec.sql) => {
                let sql = format!("SELECT TIDB_TABLE_ID FROM information_schema.tables WHERE table_schema=DATABASE() AND table_name='{name}'");
                let table = observe(&mut meta, &sql, false, chunk);
                let Some(table_id) = table["rows"][0][0].as_i64() else {
                    return Err(table);
                };
                Some(tidb_executor::driver::begin_bounded_tiforth_read(
                    session.session_memory_ref(), table_id, *rows,
                ))
            }
            _ => None,
        };
        let supplied_proof = bounded_read.is_some();
        let subject = tidb_executor::driver::begin_subject(session.session_memory_ref());
        eprintln!("TIFORTH_ROW_BEGIN {}\tsession", spec.id);
        tidb_executor::driver::set_edge_capture(spec.edge_trace);
        tidb_executor::driver::set_budget_capture(
            spec.quota > 0 && env::var_os("TIFORTH_ROW_BUDGET_TRACE").is_some(),
        );
        let kill_after = env::var("TIFORTH_ROW_WARNING_BATCH_KILL_AFTER")
            .ok().map(|raw| raw.parse().expect("positive delivered row count"));
        let mut observed = if spec.bound_expr.is_empty() {
            observe_with_kill(&mut session, &spec.sql, spec.prepared, chunk, kill_after)
        } else {
            bound_rows(&mut session, spec, chunk).unwrap_or_else(|error| {
                json!({"sql":spec.sql,"bound_expr":spec.bound_expr,"bound_execution_error":error_value(error)})
            })
        };
        drop(bounded_read);
        if let Some((table, rows)) = sealed_table {
            observed["complete_read_proof"] = json!({
                "source": "affected_rows of the committed load into an exclusively owned empty table",
                "inserted_rows": rows,
                "table": table,
                "supplied": supplied_proof,
            });
        }
        tidb_executor::driver::set_budget_capture(false);
        tidb_executor::driver::set_edge_capture(false);
        eprintln!("TIFORTH_ROW_END {}", spec.id);
        drop(subject);
        if spec.show_warnings
            || (env::var("TIFORTH_ROW_WARNING_BATCH_CAPTURE").as_deref() == Ok("on")
                && spec.id == "locate/effectful_composed")
        {
            observed["show_warnings"] = observe(&mut session, "SHOW WARNINGS", false, chunk);
        }
        if complete_read_pilot
            && kill_after.is_none()
            && env::var_os("TIFORTH_ROW_WARNING_BATCH_READER_FAILURE").is_none()
            && env::var_os("TIFORTH_ROW_WARNING_BATCH_DELIVERY_FAILURE").is_none()
        {
            let _subject = tidb_executor::driver::begin_subject(session.session_memory_ref());
            eprintln!("TIFORTH_ROW_BEGIN {}/after_scope\tsession", spec.id);
            observed["after_scope"] = observe(&mut session, &spec.sql, false, chunk);
            eprintln!("TIFORTH_ROW_END {}/after_scope", spec.id);
        }
        if let Some(storage) = storage {
            observed["storage_requests"] = json!(storage.finish());
        }
        if spec.id.starts_with("locate/malformed_binary_start_dissent") {
            // Retain the real SHOW WARNINGS datum bytes before a readback can
            // replace the statement diagnostic area.
            let warnings = observe(&mut session, "SHOW WARNINGS", false, chunk);
            observed["show_warnings"] = warnings;
        }
        observed["scans"] = json!(scans);
        observed["strict"] = json!(spec.strict);
        observed["prepared"] = json!(spec.prepared);
        observed["session_settings"] = json!({"database":db,"max_chunk_rows":chunk,
            "executor_concurrency":concurrency,"strict":spec.strict,"pushdown_blacklist":spec.blacklist,
            "projection_concurrency":1,"projection_pushdown":false,"collect_execution_info":false,
            "charset":"utf8mb4","collation":"utf8mb4_bin","quota":spec.quota,"spill":spec.spill,
            "oom_action":oom_action});
        if let Some((config, _, (executor, projection))) = &unit_concurrency {
            observed["session_settings"]["executor_concurrency"] = json!(executor);
            observed["session_settings"]["projection_concurrency"] = json!(projection);
            observed["session_settings"]["unit_concurrency"] = json!(config);
        }
        if let Some(quota) = quota {
            observed["quota_read"] = quota;
        }
        if let Some(mut set) = quota_set {
            observed["quota_set_sql"] = set["sql"].take();
            observed["quota_set_conditions"] = set["conditions"].take();
        }
        if !spec.readback.is_empty() {
            let mut readback = observe(&mut session, &spec.readback, false, chunk);
            observed["emitted_rows"] = observed["rows"].take();
            observed["emitted_bytes_hex"] = observed["bytes_hex"].take();
            observed["rows"] = readback["rows"].take();
            observed["bytes_hex"] = readback["bytes_hex"].take();
            observed["readback_fields"] = readback["fields"].take();
            if !readback["error"].is_null() {
                observed["readback_error"] = readback["error"].take();
            }
        }
        if !spec.defaults.is_empty() {
            let mut defaults = observe(&mut session, &spec.defaults, false, chunk);
            observed["default_rows"] = defaults["rows"].take();
            observed["default_bytes_hex"] = defaults["bytes_hex"].take();
            observed["default_fields"] = defaults["fields"].take();
            if !defaults["error"].is_null() {
                observed["defaults_error"] = defaults["error"].take();
            }
        }
        Ok(observed)
    })();
    if prior_spill.is_some() || !spec.blacklist.is_empty() {
        // Cleanup is outside the subject's quota and statement diagnostics.
        let mut cleanup = domain.new_session().unwrap();
        if let Some(old) = prior_spill {
            command(
                &mut cleanup,
                &format!("SET GLOBAL tidb_enable_tmp_storage_on_oom={old}"),
            )?;
        }
        if !spec.blacklist.is_empty() {
            command(
                &mut cleanup,
                "DELETE FROM mysql.expr_pushdown_blacklist WHERE reason='host-parity'",
            )?;
            command(&mut cleanup, "ADMIN RELOAD EXPR_PUSHDOWN_BLACKLIST")?;
        }
    }
    observation
}

#[test]
#[ignore = "run by the jemalloc SQL host harness"]
fn go_row_corpus() {
    let inputs: Vec<Input> =
        serde_json::from_slice(&fs::read(env::var_os("TIFORTH_ROW_INPUT").unwrap()).unwrap())
            .unwrap();
    let complete_read_pilot = env::var("TIFORTH_ROW_COMPLETE_READ_PILOT").as_deref() == Ok("on");
    if complete_read_pilot {
        let [spec] = inputs.as_slice() else {
            panic!("the bounded read pilot needs a fresh domain for its sole subject");
        };
        assert!(spec.database.is_empty() && !spec.prepared && spec.bound_expr.is_empty());
    }
    let mut out = fs::File::create(env::var_os("TIFORTH_ROW_RAW").unwrap()).unwrap();
    let oom_action = env::var("TIFORTH_ROW_OOM_ACTION").ok();
    if let Some(action) = &oom_action {
        assert!(matches!(action.as_str(), "LOG" | "CANCEL"));
    }
    // The stock mock domain starts background SQL workers. Bound their number
    // while keeping earlier cases' DDL from accumulating in a single catalog.
    let group_size = inputs.len().div_ceil(8).max(32);
    for (group, cases) in inputs.chunks(group_size).enumerate() {
        let domain = MockStoreDomain::create().unwrap();
        if let Some(action) = &oom_action {
            let mut control = domain.new_session().unwrap();
            command(
                &mut control,
                &format!("SET GLOBAL tidb_mem_oom_action='{action}'"),
            )
            .unwrap();
        }
        for (offset, spec) in cases.iter().enumerate() {
            let index = group * group_size + offset;
            let mut value = match run_subject(&domain, spec, index, complete_read_pilot) {
                Ok(observation) => observation,
                Err(error) => json!({"sql":spec.sql,"setup_error":error}),
            };
            value["id"] = json!(spec.id);
            value["input_sha256"] = json!(spec.input_sha256);
            serde_json::to_writer(&mut out, &value).unwrap();
            writeln!(out).unwrap();
        }
    }
}

#[test]
#[ignore = "run the second TableReader fault and successful handoff on the pinned host"]
fn advisory_wait_observes_the_native_selection_delivery_boundary() {
    let domain = MockStoreDomain::create().unwrap();
    let mut subject = domain.new_session().unwrap();
    let mut peer = domain.new_session().unwrap();
    assert_ne!(subject.connection_id(), peer.connection_id());
    let setup = [
        "CREATE DATABASE session_boundary CHARACTER SET utf8mb4 COLLATE utf8mb4_bin",
        "USE session_boundary",
        "SET tidb_init_chunk_size=32,tidb_max_chunk_size=32,tidb_opt_projection_push_down=0,tidb_projection_concurrency=1,tidb_executor_concurrency=1,tidb_enable_collect_execution_info=OFF",
        "CREATE TABLE input_rows (id BIGINT PRIMARY KEY, lock_name VARCHAR(64) NOT NULL, n VARCHAR(8) NOT NULL, h VARCHAR(8) NOT NULL, p BIGINT NOT NULL)",
        "INSERT INTO mysql.expr_pushdown_blacklist VALUES ('locate','tikv','session-boundary proof')",
        "ADMIN RELOAD EXPR_PUSHDOWN_BLACKLIST",
    ];
    for sql in setup {
        command(&mut subject, sql).unwrap();
    }
    let inserts = (0..40)
        .map(|id| format!("({id},'selection-boundary','x','x',1)"))
        .collect::<Vec<_>>()
        .join(",");
    command(&mut subject, &format!("INSERT INTO input_rows VALUES {inserts}")).unwrap();

    let query = "SELECT GET_LOCK(lock_name,0) AS acquired FROM input_rows WHERE LOCATE(n,h,p)>0";
    let plan = observe(&mut subject, &format!("EXPLAIN {query}"), false, 32);
    assert!(plan["error"].is_null(), "{plan}");
    let fault = env::var_os("TIFORTH_ROW_WARNING_BATCH_READER_FAILURE").is_some();
    let subject_scope = tidb_executor::driver::begin_subject(subject.session_memory_ref());
    tidb_executor::driver::set_edge_capture(true);
    let observed = observe(&mut subject, query, false, 32);
    tidb_executor::driver::set_edge_capture(false);
    drop(subject_scope);

    if fault {
        assert_eq!(observed["error"]["code"], 1105, "{observed}");
        assert_eq!(
            observed["error"]["message"],
            "injected native reader failure after the first chunk",
            "{observed}"
        );
        assert_eq!(observed["rows"], json!([]), "{observed}");
        assert_eq!(observed["pages"], json!([]), "{observed}");
    } else {
        assert!(observed["error"].is_null(), "{observed}");
        assert_eq!(observed["rows"], json!(vec![[1]; 40]), "{observed}");
    }
    let peer_sql = "SELECT GET_LOCK('selection-boundary',0)";
    let peer_initial = observe(&mut peer, peer_sql, false, 32);
    assert_eq!(
        peer_initial["rows"], json!([[i64::from(fault)]]),
        "{peer_initial}"
    );
    let peer_after_release = if fault {
        peer_initial.clone()
    } else {
        let released = observe(&mut subject, "SELECT RELEASE_ALL_LOCKS()", false, 32);
        assert!(released["error"].is_null(), "{released}");
        observe(&mut peer, peer_sql, false, 32)
    };
    assert_eq!(peer_after_release["rows"], json!([[1]]), "{peer_after_release}");
    eprintln!(
        "TIFORTH_SESSION_BOUNDARY {}",
        json!({
            "fault": fault,
            "statement": observed,
            "plan": plan,
            "subject_connection": subject.connection_id(),
            "peer_connection": peer.connection_id(),
            "peer_initial": peer_initial,
            "peer_after_release": peer_after_release,
        })
    );
}

/// The concurrency a statement runs under (#refine:#49 B2), from
/// `TIFORTH_UNIT_CONCURRENCY` as in host_parity's `concurrency_config`:
/// unset keeps the corpus's own (projection 1, the case's executor
/// concurrency); `default` is TiDB's defaults (executor 5, which the
/// per-operator values left at -1 resolve to; stream agg and merge join 1;
/// the optimized HashJoin); `mixed` gives each its own value and the V1
/// HashJoin. Returns the name, the SET list and the executor and projection
/// concurrency.
fn unit_concurrency() -> Option<(String, &'static str, (usize, usize))> {
    let config = std::env::var("TIFORTH_UNIT_CONCURRENCY").ok()?;
    let (settings, workers) = match config.as_str() {
        "default" => (
            "tidb_executor_concurrency=5,tidb_projection_concurrency=-1,tidb_hashagg_partial_concurrency=-1,tidb_hashagg_final_concurrency=-1,tidb_hash_join_concurrency=-1,tidb_window_concurrency=-1,tidb_streamagg_concurrency=1,tidb_merge_join_concurrency=1,tidb_hash_join_version=optimized",
            (5, 5),
        ),
        "mixed" => (
            "tidb_executor_concurrency=3,tidb_projection_concurrency=2,tidb_hashagg_partial_concurrency=4,tidb_hashagg_final_concurrency=1,tidb_hash_join_concurrency=6,tidb_window_concurrency=4,tidb_streamagg_concurrency=5,tidb_merge_join_concurrency=2,tidb_hash_join_version=legacy",
            (3, 2),
        ),
        other => panic!("TIFORTH_UNIT_CONCURRENCY={other}: expected default or mixed"),
    };
    Some((config, settings, workers))
}
