//! Keep five real, independently bound SQL result sets live against one table.
use std::{
    collections::HashSet,
    sync::{Arc, mpsc},
    thread,
    time::Duration,
};

use super::*;
use tidb_tablecodec::table_key::hex;

const ROUNDS: usize = 8;
const NEEDLES: [&str; 5] = ["ff", "00", "", "62", "b8ad"];

fn select_context(fixture: &Fixture, spec: &Value) -> StmtContext {
    // The archived DAG leaves sql_mode at zero. The independent Go SQL
    // capture executes SET sql_mode='' before planning each equivalent SELECT.
    fixture
        .ctx(spec)
        .with_ddl_sql_mode(0)
        .with_sql_mode(Default::default())
        .with_strict(false)
        .with_only_full_group_by(false)
}

fn scan_table(table: &Fixture, spec: &Value) -> Value {
    let ctx = select_context(table, spec);
    let (columns, rows) =
        driver::run_select_meta_on("SELECT * FROM bytes_src", &table.catalog, &ctx).unwrap();
    assert!(ctx.take_warnings().is_empty());
    let fields: Vec<_> = columns.iter().map(field).collect();
    let rows: Vec<Vec<_>> = rows
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| match value {
                    Datum::Bytes(bytes) => json!(hex(bytes)),
                    Datum::String(text) => json!(hex(text.bytes())),
                    _ => cell(value),
                })
                .collect()
        })
        .collect();
    json!({"rows":rows,"fields":fields})
}

fn read_thread(
    reader: Fixture,
    spec: &Value,
    (index, needle): (usize, &str),
    ready: mpsc::Sender<(usize, usize, usize, usize)>,
    gate: mpsc::Receiver<usize>,
    enabled: bool,
) -> Value {
    let literal = if needle.is_empty() {
        "X''".to_owned()
    } else {
        format!("0x{needle}")
    };
    let sql = format!("SELECT LOCATE({literal},h) FROM bytes_src");
    let mut calls = Vec::new();
    let parse = select_context(&reader, spec);
    let tidb_ast::Stmt::Query(query) = parse.parse(&sql).unwrap() else {
        panic!("expected a SELECT")
    };
    let physical = driver::plan_query_meta_stmt(&query, &reader.catalog, "test", &parse).unwrap();
    let tidb_planner_core_operator_physicalop::PhysicalPlan::Projection(project) = &physical else {
        panic!("expected bound projection: {physical:?}");
    };
    let [tidb_expr::expression::Expression::ScalarFunction(call)] = project.exprs.as_slice() else {
        panic!("expected one scalar projection");
    };
    let zone = tidb_datatype::SessionTimeZone::utc();
    let converter = tidb_expr::expr_to_pb::PbConverter::new(&parse, true, &zone);
    let operands: Vec<_> = call
        .args
        .iter()
        .map(|arg| converter.expr_to_pb(arg).unwrap())
        .collect();
    let bound: Vec<_> = operands
        .iter()
        .map(|arg| {
            let ty = arg.field_type.as_ref().unwrap();
            let raw = hex(arg.val.as_deref().unwrap_or_default());
            json!({"kind":arg.tp,"value_hex":raw,"type":ty.tp,"width":ty.flen,"flags":ty.flag,
               "charset":ty.charset,"collation":ty.collate,"decimal":ty.decimal})
        })
        .collect();
    let tidb_expr::expression::Expression::Column(haystack) = &call.args[1] else {
        panic!("expected a bound haystack column");
    };
    let binding = json!({"sql_mode":parse.session_sql_mode().0,"signature":format!("{:?}",call.pb_code()),"operands":bound,
                         "haystack":{"id":haystack.id, "index":haystack.index, "name":haystack.orig_name}});
    drop(parse);
    for round in 0..ROUNDS {
        let ctx = select_context(&reader, spec);
        let memory = ctx.statement_memory();
        let before = memory.bytes_consumed();
        EVENTS.with_borrow_mut(|events| *events = Some(vec![]));
        let mut request = physical.clone();
        let mut rs = driver::open_query_meta_stmt_with_physical(
            &query,
            Some(&mut request),
            &reader.catalog,
            "test",
            &ctx,
        )
        .unwrap();
        let at_open = memory.bytes_consumed();
        let open_events = EVENTS.with_borrow(|events| events.clone().unwrap());
        let fields: Vec<_> = rs.columns().iter().map(field).collect();
        let types: Vec<_> = rs.columns().iter().map(|(_, ty)| ty.clone()).collect();
        assert_eq!(types.len(), 1);
        let mut batch = rs.new_chunk();
        // Both trackers stay live until this reader drains. The coordinator
        // records their cardinalities while all five result sets are open.
        let session = Arc::as_ptr(memory.session_tracker()) as usize;
        let statement = Arc::as_ptr(memory.stmt_tracker()) as usize;
        ready.send((index, round, session, statement)).unwrap();
        assert_eq!(gate.recv_timeout(Duration::from_secs(60)).unwrap(), round);
        rs.next(&mut batch).unwrap();
        let at_page = memory.bytes_consumed();
        let rows: Vec<_> = (0..batch.num_rows())
            .map(|i| {
                json!(
                    batch
                        .get_row(i)
                        .get_datum_row(&types)
                        .iter()
                        .map(cell)
                        .collect::<Vec<_>>()
                )
            })
            .collect();
        rs.next(&mut batch).unwrap();
        assert_eq!(batch.num_rows(), 0);
        let eof_rows = batch.num_rows();
        rs.finish().unwrap();
        drop(rs);
        let after_close = memory.bytes_consumed();
        let events = EVENTS.with_borrow_mut(|events| events.take().unwrap());
        // Only the plan event records a successful open. The ordinary open
        // event is emitted before attempting the same executor.
        let opened = events
            .iter()
            .filter_map(|event| event.strip_prefix("open_plan "))
            .map(|event| event.split_once(' ').unwrap().1);
        let native = opened
            .clone()
            .filter(|executor| executor.contains("::projection::ProjectionExec<"))
            .count();
        let bp = opened
            .filter(|executor| executor.ends_with("::tiforth_sql_projection::SqlFragment"))
            .count();
        assert_eq!(
            (native, bp),
            (usize::from(!enabled), usize::from(enabled)),
            "{sql}: {events:?}"
        );
        let warnings: Vec<_> = ctx
            .take_warnings()
            .iter()
            .map(|w| json!([w.level, w.code(), w.message()]))
            .collect();
        assert!(warnings.is_empty());
        memory.finish_statement();
        let after = memory.bytes_consumed();
        assert_eq!(after, before);
        calls.push(json!({"round":round,"sql_mode":ctx.session_sql_mode().0,"rows":rows,"fields":fields,"events":events,"open_events":open_events,
                          "warnings":warnings,"account_before":before,"account_open":at_open,"account_page":at_page,
                          "account_close":after_close,"account_after":after,"eof_rows":eof_rows}));
    }
    json!({"needle_hex":needle,"sql":sql,"binding":binding,"reader":format!("{:?}", thread::current().id()),"calls":calls})
}

#[test]
#[ignore = "run in the host fixture's independent switch processes"]
fn five_live_binary_literals() {
    let specs = read_fixture("TIFORTH_UNIT_FIXTURES");
    let spec = specs
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "locate/binary_literal")
        .unwrap();
    let enabled = env::var("TIFORTH_EXPERIMENT_SQL_PROJECTION").unwrap() == "on"
        && cfg!(feature = "tiforth");
    let mut table = Fixture::new();
    table.setup(spec);
    let scan = scan_table(&table, spec);

    let (ready, opened) = mpsc::channel();
    let result = thread::scope(|scope| {
        let mut gates = Vec::new();
        let mut handles = Vec::new();
        for (index, needle) in NEEDLES.into_iter().enumerate() {
            let (release, gate) = mpsc::channel();
            gates.push(release);
            let ready = ready.clone();
            let reader = Fixture {
                store: table.store.clone(),
                catalog: table.catalog.clone(),
                session: SessionMemory::new(1 << 30, OomAction::Cancel, 1),
            };
            let thread = scope.spawn(move || read_thread(reader, spec, (index, needle), ready, gate, enabled));
            handles.push(thread);
        }
        drop(ready);
        let mut opened_together = Vec::new();
        let mut live_accounts = Vec::new();
        for round in 0..ROUNDS {
            let mut group = Vec::new();
            let (mut sessions, mut statements) = (HashSet::new(), HashSet::new());
            for _ in 0..NEEDLES.len() {
                let (index, generation, session, statement) =
                    opened.recv_timeout(Duration::from_secs(60)).unwrap();
                assert_eq!(generation, round);
                group.push(index);
                sessions.insert(session);
                statements.insert(statement);
            }
            group.sort_unstable();
            assert_eq!(group, vec![0, 1, 2, 3, 4]);
            assert_eq!(sessions.len(), NEEDLES.len());
            assert_eq!(statements.len(), NEEDLES.len());
            live_accounts.push(json!({"sessions":sessions.len(), "statements":statements.len()}));
            opened_together.push(group);
            for gate in &gates {
                gate.send(round).unwrap();
            }
        }
        let readers: Vec<_> = handles
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect();
        json!({"scan":scan,"opened_before_drain":opened_together,"live_accounts":live_accounts,"readers":readers})
    });
    fs::write(
        env::var("TIFORTH_UNIT_RESULT").unwrap(),
        serde_json::to_vec(&result).unwrap(),
    )
    .unwrap();
}
