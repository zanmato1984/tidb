//! The COUNT/aggregate route's spill mode below a native HashJoin (#34).
//!
//! With spill storage configured and `tmp_storage_on_oom` on, the native
//! HashAgg registers its soft-limit spill action, and the route would run
//! the spill mode in its place. A HashJoin child takes it only when the join
//! pulls it on the caller's thread: both children of the V1 join. The V2
//! join pulls its build input on a lane and its probe input on the shared
//! CPU pool, and both stay native there, so a blocking spill never runs on
//! a pool thread. Each case runs the statement at a quota below the
//! resident peak with the routes off and on, asserts which HashAgg node the
//! route opens (its `open_plan` event with a TiForth type) and that each
//! routed one wrote spill pages, and compares the rows with the expected
//! rows.
use super::tiforth_route_edge::record;
use super::*;
use tidb_datatype::Datum;
use tidb_spill_storage::{SpillEncryptionMethod, SpillStorage, SpillStorageSpec};

const OFF: &[(&str, &str)] = &[];

const ALL_ON: &[(&str, &str)] = &[
    ("TIFORTH_EXPERIMENT_SQL_COUNT", "on"),
    ("TIFORTH_EXPERIMENT_SQL_PROJECTION", "on"),
    ("TIFORTH_EXPERIMENT_SQL_SELECTION", "on"),
    ("TIFORTH_EXPERIMENT_SQL_PUSH", "on"),
    ("TIFORTH_EXPERIMENT_SQL_HASHJOIN", "on"),
    ("TIFORTH_EXPERIMENT_SQL_WINDOW", "on"),
    ("TIFORTH_EXPERIMENT_SQL_STREAM_AGG", "on"),
];

/// Groups per side. Enough that a quota below the resident peak makes both
/// HashAggs spill.
const GROUPS: i64 = 2000;

/// `t` has two rows per key and `u` has `1 + key % 3`, so each joined row is
/// `key 2 (1 + key % 3)`.
fn setup() -> Vec<String> {
    let t: Vec<_> = (1..=GROUPS).flat_map(|a| [format!("({a},{a},{a},1)"), format!("({a},{a},{},2)", a + 1)]).collect();
    let u: Vec<_> = (1..=GROUPS)
        .flat_map(|a| (0..=a % 3).map(move |k| format!("({a},{k},0,{k})")))
        .collect();
    vec![
        "CREATE TABLE t (a BIGINT, b BIGINT, v BIGINT, w BIGINT)".to_owned(),
        "CREATE TABLE u (a BIGINT, b BIGINT, v BIGINT, w BIGINT)".to_owned(),
        format!("INSERT INTO t VALUES {}", t.join(",")),
        format!("INSERT INTO u VALUES {}", u.join(",")),
    ]
}

/// Both join children are grouped HashAggs.
const SQL: &str = "SELECT /*+ HASH_JOIN(l, r) */ l.a, l.c, r.c FROM (SELECT a, COUNT(v) AS c FROM t GROUP BY a) l JOIN (SELECT a, COUNT(w) AS c FROM u GROUP BY a) r ON l.a = r.a";

/// The rows of [`SQL`], sorted as [`Fixture::run`] sorts them.
fn rows() -> Vec<String> {
    let mut rows: Vec<_> = (1..=GROUPS).map(|a| format!("{a} 2 {}", 1 + a % 3)).collect();
    rows.sort();
    rows
}

struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: tidb_store_driver_txn::cluster_storage_test_util::SharedMemStorage,
    dir: tempfile::TempDir,
    storage: Arc<SpillStorage>,
}

struct Run {
    rows: Vec<String>,
    table: Vec<record::Entry>,
    events: Vec<String>,
    /// The statement tracker's peak.
    peak: i64,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(
            SpillStorage::open(SpillStorageSpec {
                path: dir.path().into(),
                quota_bytes: -1,
                encryption: SpillEncryptionMethod::Plaintext,
            })
            .unwrap(),
        );
        let mut fixture = Self {
            catalog: tidb_infoschema_perfschema::mock_catalog(),
            store: Default::default(),
            dir,
            storage,
        };
        for sql in setup() {
            if sql.starts_with("CREATE") {
                crate::run_create_table_on(&sql, &mut fixture.catalog).unwrap();
            } else {
                let ctx = fixture.ctx(false, 1 << 30);
                crate::run_insert_on(&sql, &mut fixture.catalog, &ctx).unwrap();
            }
        }
        fixture
    }

    fn ctx(&self, v2: bool, quota: i64) -> crate::StmtContext {
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = 1.0;
        env.session.projection_concurrency = 1.0;
        env.session.use_hash_join_v2 = v2;
        let memory = tidb_variable::mem_quota::StatementMemory::new(quota, tidb_vardef::OomAction::Cancel, 1);
        crate::StmtContext::for_query_with_memory(memory)
            .with_optimizer_cost_env(env)
            .with_projection_push_down(false)
            .with_executor_chunk_sizes(32, 32)
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_spill_storage(self.storage.clone())
            .with_tmp_storage_on_oom(true)
            .with_txn_store(Box::new(self.store.clone()))
    }

    fn run(&self, v2: bool, quota: i64, switches: &[(&str, &str)]) -> Run {
        let ctx = self.ctx(v2, quota);
        let tidb_ast::Stmt::Query(query) = ctx.parse(SQL).unwrap() else {
            panic!("not a query: {SQL}")
        };
        let mut physical = crate::driver::optimize_query_stmt(&query, &self.catalog, "test", &ctx)
            .unwrap_or_else(|e| panic!("{SQL}: {e:?}"));
        prepare_execution_plan(&mut physical, &self.catalog, &ctx).unwrap();
        let switch = |name: &str| {
            switches.iter().find(|(key, _)| *key == name).map(|(_, value)| (*value).to_owned())
        };
        let ((mut rows, table), events) = crate::host_parity::record_events(|| {
            let state = query_build_state_with(&query, &ctx, &switch);
            let (built, table) = record::entries(|| build_root(&physical, &self.catalog, &ctx, state));
            let mut executor = built.unwrap_or_else(|e| panic!("{SQL}: {e:?}"));
            let types: Vec<_> = executor.ret_field_types().to_vec();
            let mut rows = vec![];
            executor.open().unwrap_or_else(|e| panic!("{SQL}: {e:?}"));
            loop {
                let mut chunk = executor.new_chunk();
                executor.next(&mut chunk).unwrap_or_else(|e| panic!("{SQL}: {e:?}"));
                if chunk.num_rows() == 0 {
                    break;
                }
                for i in 0..chunk.num_rows() {
                    let row = chunk.get_row(i).get_datum_row(&types);
                    rows.push(row.iter().map(text).collect::<Vec<_>>().join(" "));
                }
            }
            executor.close().unwrap();
            (rows, table)
        });
        let peak = ctx.statement_memory().stmt_tracker().max_consumed();
        ctx.statement_memory().finish_statement();
        rows.sort();
        Run { rows, table, events, peak }
    }
}

fn text(value: &Datum) -> String {
    match value {
        Datum::Null => "<nil>".to_owned(),
        value => value.sql_string().unwrap(),
    }
}

/// The HashAgg nodes the native build (routes off) builds below the join,
/// with the pull of the join's edge to each.
fn join_aggs(table: &[record::Entry]) -> Vec<(i32, super::tiforth_route_edge::Pull)> {
    table
        .iter()
        .filter_map(|entry| {
            let id = entry.plan.strip_prefix("HashAgg_")?.parse::<i32>().ok()?;
            Some((id, entry.edge.pull))
        })
        .collect()
}

/// The opens of a TiForth route executor at node `id`: its
/// `open_plan <id> <type>` events with a TiForth type.
fn route_opens(events: &[String], id: i32) -> usize {
    let prefix = format!("open_plan {id} ");
    events
        .iter()
        .filter(|event| event.strip_prefix(&prefix).is_some_and(|kind| kind.contains("::tiforth_")))
        .count()
}

/// The `writes` of the route's native spill at node `id` (its close
/// trace), if the route ran the spill mode there.
fn spill_writes(events: &[String], id: i32) -> Option<u64> {
    let prefix = format!("TiForth BP native spill aggregate={id} ");
    let event = events.iter().find(|event| event.starts_with(&prefix))?;
    event.split(' ').find_map(|field| field.strip_prefix("writes=")).map(|value| value.parse().unwrap())
}

/// The quota for the spilling runs, as a fraction of the resident peak
/// with the routes on: low enough that both HashAggs write.
const SPILL_QUOTA: (i64, i64) = (1, 4);

#[test]
fn hashjoin_children_take_the_spill_route_only_on_caller_pulls() {
    use super::tiforth_route_edge::Pull;
    let fixture = Fixture::new();
    let expected = rows();
    for (v2, pulls, routed) in [
        // V1 builds and probes on the caller: both children are routed.
        (false, [Pull::Caller, Pull::Caller], true),
        // V2: probe on the pool, build on a lane. Both stay native.
        (true, [Pull::Pool, Pull::Lane], false),
    ] {
        let name = if v2 { "v2" } else { "v1" };
        let resident = fixture.run(v2, 1 << 30, ALL_ON);
        assert_eq!(resident.rows, expected, "{name}: resident");
        let quota = resident.peak * SPILL_QUOTA.0 / SPILL_QUOTA.1;
        let off = fixture.run(v2, quota, OFF);
        assert_eq!(off.rows, expected, "{name}: routes off at quota {quota}");
        let aggs = join_aggs(&off.table);
        let mut actual_pulls: Vec<_> = aggs.iter().map(|(_, pull)| *pull as u8).collect();
        let mut expected_pulls: Vec<_> = pulls.iter().map(|pull| *pull as u8).collect();
        actual_pulls.sort();
        expected_pulls.sort();
        assert_eq!(actual_pulls, expected_pulls, "{name}: {aggs:?}");
        for &(id, _) in &aggs {
            assert_eq!(route_opens(&off.events, id), 0, "{name}: {:#?}", off.events);
        }
        let on = fixture.run(v2, quota, ALL_ON);
        assert_eq!(on.rows, expected, "{name}: routes on at quota {quota}");
        for &(id, pull) in &aggs {
            let opens = route_opens(&on.events, id);
            let writes = spill_writes(&on.events, id);
            if routed {
                assert_eq!(opens, 1, "{name}: HashAgg_{id} on {pull:?}: {:#?}", on.events);
                // The route ran its spill mode and wrote at this quota.
                assert!(writes.is_some_and(|writes| writes > 0), "{name}: HashAgg_{id} quota {quota}: {:#?}", on.events);
            } else {
                assert_eq!(opens, 0, "{name}: HashAgg_{id} on {pull:?}: {:#?}", on.events);
                assert_eq!(writes, None, "{name}: HashAgg_{id}");
            }
        }
    }
    // No spill file or disk charge outlives the statements.
    assert_eq!(fixture.dir.path().read_dir().unwrap().count(), 0);
    assert_eq!(fixture.storage.global_tracker().bytes_consumed(), 0);
}
