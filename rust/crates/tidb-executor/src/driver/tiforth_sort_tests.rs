//! A Sort and a TopN in TiForth against the native SortExec and TopNExec:
//! rows in order, memory and temporary files.
use super::*;
use crate::builder::tiforth::tiforth_shuffle_tests::sorted;
use tidb_datatype::Datum;
use tidb_spill_storage::{SpillEncryptionMethod, SpillStorage, SpillStorageSpec};
use tidb_vardef::OomAction;

/// A column of each type a key can have. Its values repeat, one in seven is
/// NULL, and `id` is unique.
pub(in crate::builder::tiforth) const COLUMNS: &[(&str, &str)] = &[
    ("i", "BIGINT"),
    ("u", "BIGINT UNSIGNED"),
    ("f", "FLOAT"),
    ("d", "DOUBLE"),
    ("n", "DECIMAL(20,4)"),
    ("s", "VARCHAR(40)"),
    ("c", "VARCHAR(40) COLLATE utf8mb4_general_ci"),
    ("b", "VARBINARY(40)"),
    ("dt", "DATETIME(3)"),
    ("dd", "DATE"),
    ("tm", "TIME(2)"),
    ("y", "YEAR"),
    ("e", "ENUM('zeta','beta','alpha')"),
    ("st", "SET('q','p','a')"),
    ("bt", "BIT(12)"),
    ("j", "JSON"),
];

fn value(column: &str, id: usize) -> String {
    let seed = id * 7919 % 101;
    if (id + column.len() * 3 + column.as_bytes()[0] as usize).is_multiple_of(7) {
        return "NULL".into();
    }
    match column {
        "i" => format!("{}", seed as i64 - 50),
        "u" => format!("{}", u64::MAX - seed as u64),
        "f" | "d" => format!("{}", seed as f64 / 4.0 - 12.0),
        "n" => format!("{}.{:04}", seed as i64 - 50, seed * 37),
        "s" => format!("'{}'", "ab".repeat(seed % 5) + &seed.to_string()),
        "c" => format!("'{}'", ["a", "A", "b", "B", "\u{e4}"][seed % 5]),
        "b" => format!("x'{:02x}{:02x}'", seed % 3 * 100, seed),
        "dt" => format!(
            "'2024-0{}-11 10:0{}:00.12{}'",
            seed % 9 + 1,
            seed % 7,
            seed % 10
        ),
        "dd" => format!("'20{:02}-03-0{}'", seed % 30, seed % 9 + 1),
        "tm" => format!("'{}{}:10:0{}.5'", ["", "-"][seed % 2], seed, seed % 10),
        "y" => format!("{}", 1980 + seed % 40),
        "e" => format!("{}", seed % 3 + 1),
        "st" => format!("{}", seed % 8),
        "bt" => format!("{}", seed * 40),
        "j" => format!(
            "'{}'",
            [
                "1",
                "2.5",
                r#""x""#,
                "[1, 2]",
                r#"{"k": 3}"#,
                "true",
                "null"
            ][seed % 7]
        ),
        _ => unreachable!("{column}"),
    }
}

pub(in crate::builder::tiforth) const ROWS: usize = 700;

pub(in crate::builder::tiforth) struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: crate::tiforth_test_store::SharedMemStorage,
    /// `tidb_projection_concurrency`.
    pub(in crate::builder::tiforth) workers: usize,
    /// The workers of a Shuffle over a Window or a StreamAgg.
    pub(in crate::builder::tiforth) shuffle: usize,
    /// The workers of a Shuffle over a MergeJoin, with hash joins off.
    pub(in crate::builder::tiforth) merge_join: Option<usize>,
    pub(in crate::builder::tiforth) zone: tidb_datatype::SessionTimeZone,
    /// Those of a HashAgg, partial and final.
    pub(in crate::builder::tiforth) hash_agg: usize,
    /// `tidb_opt_derive_topn`.
    pub(in crate::builder::tiforth) derive_topn: bool,
    /// The logical rules that are off.
    rules_off: &'static [&'static str],
    /// Changes the optimized plan.
    pub(in crate::builder::tiforth) plan: fn(&mut PhysicalPlan),
}

pub(in crate::builder::tiforth) struct Run {
    pub(in crate::builder::tiforth) rows: Result<Vec<String>, String>,
    pub(in crate::builder::tiforth) events: Vec<String>,
    /// The Sort's or TopN's peak, or the statement's without one.
    pub(in crate::builder::tiforth) peak: i64,
    pub(in crate::builder::tiforth) after_close: i64,
}

impl Run {
    /// The opens of a TiForth Sort.
    fn sorts(&self) -> usize {
        self.opens("TiForth SQL Sort opened")
    }

    /// The opens of a TiForth TopN.
    fn topns(&self) -> usize {
        self.opens("TiForth SQL TopN opened")
    }

    pub(in crate::builder::tiforth) fn opens(&self, trace: &str) -> usize {
        let opened = |event: &&String| event.starts_with(trace);
        self.events.iter().filter(opened).count()
    }

    /// The opens of a segment in which a Sort, or a TopN, is a stage.
    fn chained(&self) -> usize {
        let opened = |event: &&String| {
            event.starts_with("TiForth experimental SQL ")
                && (event.contains(" sort=") || event.contains(" topn="))
        };
        self.events.iter().filter(opened).count()
    }

    /// `field` of each opening's spill trace.
    pub(in crate::builder::tiforth) fn spill(&self, field: &str) -> Vec<i64> {
        let traces = (self.events.iter()).filter(|event| {
            event.contains(" native spill sort=") || event.contains(" native spill topn=")
        });
        traces
            .map(|event| {
                let value = event.split(' ').find_map(|part| {
                    let (name, value) = part.split_once('=')?;
                    (name == field).then_some(value)
                });
                value.expect(field).parse().unwrap()
            })
            .collect()
    }
}

impl Fixture {
    pub(in crate::builder::tiforth) fn new() -> Self {
        Self::of(ROWS)
    }

    /// With `rows` rows in `t`.
    pub(in crate::builder::tiforth) fn of(rows: usize) -> Self {
        let mut fixture = Self {
            catalog: tidb_infoschema_perfschema::mock_catalog(),
            store: Default::default(),
            workers: 1,
            shuffle: 1,
            merge_join: None,
            zone: tidb_datatype::SessionTimeZone::utc(),
            hash_agg: 1,
            derive_topn: false,
            rules_off: &[],
            plan: |_| (),
        };
        let columns: Vec<_> = COLUMNS
            .iter()
            .map(|(name, ty)| format!("{name} {ty}"))
            .collect();
        for sql in [
            format!("CREATE TABLE t (id BIGINT, {})", columns.join(", ")),
            "CREATE TABLE o (k BIGINT)".to_owned(),
        ] {
            fixture.create(&sql);
        }
        let rows: Vec<_> = (0..rows)
            .map(|id| {
                let values: Vec<_> = COLUMNS.iter().map(|(name, _)| value(name, id)).collect();
                format!("({id}, {})", values.join(", "))
            })
            .collect();
        fixture.insert(&format!("INSERT INTO t VALUES {}", rows.join(", ")));
        fixture.insert("INSERT INTO o VALUES (3), (5), (3)");
        fixture
    }

    pub(in crate::builder::tiforth) fn create(&mut self, sql: &str) {
        crate::run_create_table_on(sql, &mut self.catalog).unwrap();
    }

    pub(in crate::builder::tiforth) fn insert(&mut self, sql: &str) {
        let ctx = self.ctx(memory(1 << 30));
        crate::tiforth_test_store::run_insert_on(sql, &mut self.catalog, &ctx)
            .unwrap_or_else(|e| panic!("{e:?}: {}", &sql[..sql.len().min(600)]));
    }

    fn ctx(&self, memory: crate::StatementMemory) -> crate::StmtContext {
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = 1.0;
        env.session.projection_concurrency = self.workers as f64;
        env.session.shuffle_options.window_concurrency = self.shuffle;
        env.session.shuffle_options.stream_agg_concurrency = self.shuffle;
        env.session.shuffle_options.merge_join_concurrency = self.merge_join.unwrap_or(1);
        crate::StmtContext::for_query_with_memory(memory)
            .with_optimizer_cost_env(env)
            .with_vars(|vars| vars.enable_hash_join = self.merge_join.is_none())
            // A statement that reads the clock runs in UTC.
            .with_clock((1_600_000_000, 0, 0), self.zone.clone())
            .with_hashagg_concurrency(self.hash_agg, self.hash_agg)
            .with_executor_chunk_sizes(32, 32)
            .with_vars(|vars| vars.allow_derive_topn = self.derive_topn)
            .refresh_pushdown_blacklists(&crate::tiforth_test_store::blacklists(
                Default::default(),
                self.rules_off.iter().map(|&rule| rule.into()).collect(),
            ))
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_txn_store(Box::new(self.store.clone()))
    }

    pub(in crate::builder::tiforth) fn run(
        &self,
        sql: &str,
        on: bool,
        memory: crate::StatementMemory,
    ) -> Run {
        let ctx = self.ctx(memory).with_tiforth_enabled(on);
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let mut physical = crate::driver::optimize_query_stmt(&query, &self.catalog, "test", &ctx)
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        let root = physical.id();
        (self.plan)(&mut physical);
        if physical.id() != root {
            // What was a member of the old root's segment has a new one.
            segment(&mut physical, &ctx, false).unwrap();
        }
        crate::mem_table_retrieval::prepare_execution_plan(&mut physical, &self.catalog, &ctx)
            .unwrap();
        let (rows, events) = crate::host_parity::record_events(|| {
            let mut executor = build_root(&physical, &self.catalog, &ctx)
                .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            let types: Vec<_> = executor.ret_field_types().to_vec();
            let mut rows = vec![];
            let read = (|| -> Result<(), String> {
                executor.open().map_err(message)?;
                // The caller's demand changes from one Next to the next.
                for demand in [32, 1, 7, 32].into_iter().cycle() {
                    let mut chunk = executor.new_chunk();
                    chunk.set_required_rows(demand, 32);
                    executor.next(&mut chunk).map_err(message)?;
                    if chunk.num_rows() == 0 {
                        break;
                    }
                    for i in 0..chunk.num_rows() {
                        let row = chunk.get_row(i).get_datum_row(&types);
                        rows.push(row.iter().map(text).collect::<Vec<_>>().join(" "));
                    }
                }
                Ok(())
            })();
            executor.close().unwrap();
            read.map(|()| rows)
        });
        let tracker = ctx.statement_memory().stmt_tracker().clone();
        let run = Run {
            rows,
            events,
            peak: tracker.max_consumed(),
            after_close: tracker.bytes_consumed(),
        };
        ctx.statement_memory().finish_statement();
        run
    }

    /// The rows of `sql`, which are the native ones in the native order, and
    /// its run in TiForth.
    pub(in crate::builder::tiforth) fn compare(&self, sql: &str) -> (Vec<String>, Run) {
        let native = self.run(sql, false, memory(1 << 30));
        let tiforth = self.run(sql, true, memory(1 << 30));
        assert_eq!((native.sorts(), native.topns()), (0, 0), "{sql}");
        assert_eq!(tiforth.rows, native.rows, "{sql}");
        assert_eq!((native.after_close, tiforth.after_close), (0, 0), "{sql}");
        (native.rows.unwrap(), tiforth)
    }
}

pub(in crate::builder::tiforth) fn memory(quota: i64) -> crate::StatementMemory {
    crate::StatementMemory::new(quota, OomAction::Cancel, 1)
}

/// `error` as the client reads it.
fn message(error: crate::ExecError) -> String {
    let error = crate::driver::DriverError::from(error).to_mysql_error();
    format!("{}: {}", error.code, error.message)
}

fn text(value: &Datum) -> String {
    match value {
        Datum::Null => "<nil>".to_owned(),
        value => format!("{value:?}"),
    }
}

/// Every key type in both directions; the other columns, whatever their
/// types, come along. Equal keys are ordered by `id`.
#[test]
fn every_key_type_sorts_as_the_native_sort() {
    let fixture = Fixture::new();
    for (name, _) in COLUMNS {
        for direction in ["", " DESC"] {
            let sql = format!("SELECT * FROM t ORDER BY {name}{direction}, id DESC");
            let (rows, run) = fixture.compare(&sql);
            assert_eq!((rows.len(), run.sorts()), (ROWS, 1), "{sql}");
        }
    }
}

#[test]
fn a_sort_below_other_operators_and_opened_again_matches_native() {
    let fixture = Fixture::new();
    for (sql, sorts) in [
        // A scalar key is a Projection's column below the Sort.
        ("SELECT id, s FROM t WHERE i > 3 ORDER BY i + 1 DESC, id", 1),
        // No row.
        ("SELECT id, s FROM t WHERE id < 0 ORDER BY i, id", 1),
        // The Sort a StreamAgg's input order needs.
        (
            "SELECT /*+ STREAM_AGG() */ i, COUNT(s) FROM t GROUP BY i",
            1,
        ),
        // Once for each outer row.
        (
            "SELECT /*+ NO_DECORRELATE() */ k, (SELECT /*+ STREAM_AGG() */ COUNT(*) FROM \
             (SELECT i FROM t WHERE id % o.k = 0 GROUP BY i) x) FROM o",
            0,
        ),
    ] {
        let (_, run) = fixture.compare(sql);
        assert!(run.sorts() >= sorts, "{sql}: {:?}", run.events);
    }
}

/// The rule that prunes columns also drops constant keys. Without it a Sort can
/// have no other key. A TopN never does: the planner makes it a Limit.
#[test]
fn a_sort_by_constants_only_hands_up_its_input() {
    let mut fixture = Fixture::new();
    fixture.rules_off = &["column_prune", "predicate_push_down"];
    for rows in ["0", "id = 1"] {
        let sql = format!("SELECT id FROM t WHERE {rows} ORDER BY -646041453");
        let (_, run) = fixture.compare(&sql);
        assert_eq!(run.sorts(), 1, "{sql}: {:?}", run.events);
        let sql = format!("{sql} LIMIT 3");
        let (_, run) = fixture.compare(&sql);
        assert_eq!(run.topns(), 0, "{sql}: {:?}", run.events);
    }
    // Of a constant alone, which is the column of its rows.
    for (sql, rows) in [
        ("SELECT 1 FROM DUAL ORDER BY 1 + 1", 1),
        ("SELECT 1 FROM DUAL WHERE 0 ORDER BY -5", 0),
    ] {
        let (read, run) = fixture.compare(sql);
        assert_eq!(read.len(), rows, "{sql}");
        assert_eq!(run.sorts(), 1, "{sql}: {:?}", run.events);
    }
}

/// No statement is known to plan a Sort over no column at all. Such a one is
/// left to the native operator.
#[test]
fn a_sort_without_a_column_stays_native() {
    let sort = PhysicalPlan::Sort(tidb_planner_core_operator_physicalop::PlanBox::new(
        Default::default(),
    ));
    let none = Schema::new(Vec::new());
    let input = BaseExecutorV2::new(none.clone(), 1, 32, 32);
    let five = Expression::Constant(tidb_expr::constant::Constant::new(
        Datum::Int(5),
        tidb_datatype::FieldType::new(tidb_datatype::FieldTypeCode::LongLong),
    ));
    use crate::builder::tiforth::tiforth_routes::{capture, declined};
    let (declined, _) = capture::rows(|| {
        assert!(plan(&sort, &none, &[(five, false)], &input).is_none());
        declined()
    });
    assert_eq!(
        declined.map(|(rule, cause)| (rule, cause.into_owned())),
        Some(("R24", "sort.no_column".to_owned()))
    );
}

/// Shapes in which a Sort is a stage between other members of its segment.
const CHAINED: &[&str] = &[
    // Between two Projections.
    "SELECT id, s, n, j FROM t WHERE i > -40 ORDER BY i + 1 DESC, id",
    // Its top member, over DECIMALs a Projection computed.
    "SELECT id, n * 1.5 AS m, d * 2 AS x, s FROM t ORDER BY m, id",
    // Below a StreamAgg, which reads its rows group by group.
    "SELECT /*+ STREAM_AGG() */ e, COUNT(s), SUM(n), MAX(dt) FROM t GROUP BY e",
    // Over a HashAgg.
    "SELECT /*+ HASH_AGG() */ y, COUNT(*) AS k, AVG(n) AS a, MIN(s) FROM t GROUP BY y \
     ORDER BY k DESC, a, y",
    // Over a HashAgg and below a StreamAgg.
    "SELECT /*+ STREAM_AGG() */ k, COUNT(*), SUM(m) FROM (SELECT /*+ HASH_AGG() */ s, \
     COUNT(*) AS k, SUM(n) AS m FROM t GROUP BY s) x GROUP BY k",
    // No row.
    "SELECT id, s FROM t WHERE id < 0 ORDER BY i + 1, id",
];

#[test]
fn a_sort_chains_with_the_members_around_it() {
    let mut fixture = Fixture::new();
    for workers in [1, 4] {
        fixture.workers = workers;
        for sql in CHAINED {
            let (_, run) = fixture.compare(sql);
            assert_eq!(run.chained(), 1, "{workers} {sql}: {:#?}", run.events);
        }
    }
}

/// Shapes in which a TopN is a stage between other members of its segment.
const CHAINED_TOPN: &[&str] = &[
    // Between two Projections. It drops the column it orders by.
    "SELECT id, s, n, j FROM t WHERE i > -40 ORDER BY i + 1 DESC, id LIMIT 20, 90",
    // Its top member, over DECIMALs a Projection computed.
    "SELECT id, n * 1.5 AS m, d * 2 AS x, s FROM t ORDER BY m, id LIMIT 300",
    // More rows than there are, and none left after the offset.
    "SELECT id, i + 1 AS x FROM t ORDER BY x, id LIMIT 5, 18446744073709551615",
    "SELECT id, i + 1 AS x FROM t ORDER BY x, id LIMIT 100000, 5",
    // Over a HashAgg.
    "SELECT /*+ HASH_AGG() */ y, COUNT(*) AS k, AVG(n) AS a, MIN(s) FROM t GROUP BY y \
     ORDER BY k DESC, a, y LIMIT 3, 9",
    // Below a HashAgg.
    "SELECT /*+ HASH_AGG() */ COUNT(*), SUM(m), MAX(s) FROM (SELECT n * 2 AS m, s FROM t \
     ORDER BY m, id LIMIT 111) x",
    // No row.
    "SELECT id, s FROM t WHERE id < 0 ORDER BY i + 1, id LIMIT 7",
];

#[test]
fn a_topn_chains_with_the_members_around_it() {
    let mut fixture = Fixture::new();
    for workers in [1, 4] {
        fixture.workers = workers;
        for sql in CHAINED_TOPN {
            let (_, run) = fixture.compare(sql);
            assert_eq!(run.chained(), 1, "{workers} {sql}: {:#?}", run.events);
            assert_eq!(run.topns(), 1, "{workers} {sql}: {:#?}", run.events);
        }
    }
}

/// Every key type in both directions, alone in its segment: the other
/// columns, whatever their types, come along.
#[test]
fn every_key_type_has_the_native_top_rows() {
    let fixture = Fixture::new();
    // The test storage runs a TopN of the reader, but none ordered by these.
    let ordered = |ty: &str| ty != "JSON" && !ty.starts_with("BIT");
    for (name, _) in COLUMNS.iter().filter(|(_, ty)| ordered(ty)) {
        for direction in ["", " DESC"] {
            let sql = format!("SELECT * FROM t ORDER BY {name}{direction}, id DESC LIMIT 30, 100");
            let (rows, run) = fixture.compare(&sql);
            assert_eq!((rows.len(), run.topns()), (100, 1), "{sql}");
        }
    }
}

#[test]
fn a_topn_alone_matches_native() {
    let fixture = Fixture::new();
    for (sql, rows) in [
        // Not all of its input's columns, and none of its keys.
        ("SELECT s, j FROM t ORDER BY i, id LIMIT 40", 40),
        ("SELECT id FROM t ORDER BY i, id LIMIT 690, 40", 10),
        ("SELECT id FROM t ORDER BY i, id LIMIT 700, 1", 0),
        ("SELECT id, s FROM t WHERE id < 0 ORDER BY i, id LIMIT 3", 0),
        (
            "SELECT id FROM t ORDER BY i, id LIMIT 3, 18446744073709551615",
            697,
        ),
        // Once for each outer row.
        (
            "SELECT /*+ NO_DECORRELATE() */ k, (SELECT SUM(i) FROM (SELECT i FROM t WHERE \
             id % o.k = 0 ORDER BY i, id LIMIT 50) x) FROM o",
            3,
        ),
    ] {
        let (found, run) = fixture.compare(sql);
        assert_eq!(found.len(), rows, "{sql}");
        assert!(run.topns() >= 1, "{sql}: {:#?}", run.events);
    }
}

/// Alone and in a chain, on one task and on several.
#[test]
fn a_topn_over_its_quota_spills() {
    let mut fixture = Fixture::new();
    for (workers, sql, chained) in [
        (1, "SELECT * FROM t ORDER BY s, id LIMIT 50, 600", 0),
        (
            1,
            "SELECT id, s, b, i + 1 AS x, n * 2 AS m, j FROM t ORDER BY x, id LIMIT 50, 600",
            1,
        ),
        (
            4,
            "SELECT id, s, b, i + 1 AS x, n * 2 AS m, j FROM t ORDER BY x, id LIMIT 50, 600",
            1,
        ),
    ] {
        fixture.workers = workers;
        let native = fixture.run(sql, false, memory(1 << 30));
        let resident = fixture.run(sql, true, memory(1 << 30));
        let dir = tempfile::tempdir().unwrap();
        let quota = spilling_quota(&resident, workers);
        let spilled = fixture.run(sql, true, spilling(quota, dir.path()));
        assert_eq!(spilled.rows, native.rows, "{workers} {sql}");
        assert_eq!((spilled.topns(), spilled.chained()), (1, chained), "{sql}");
        let writes = spilled.spill("writes");
        assert!(writes[0] > 0, "{workers} {sql}: {:#?}", spilled.events);
        assert_eq!(spilled.spill("live"), [0], "{sql}");
        assert_eq!(spilled.after_close, 0, "{sql}");
        assert_eq!(dir.path().read_dir().unwrap().count(), 0, "{sql}");
    }
}

/// Makes the TopN of `plan` one over a prefix index: of three characters of
/// its first key column, by which its input is in order.
fn over_a_prefix(plan: &mut PhysicalPlan) {
    if let PhysicalPlan::TopN(topn) = plan {
        let Expression::Column(key) = &topn.by_items[0].expr else {
            panic!("a key that is no column")
        };
        topn.prefix_col = Some(key.unique_id);
        topn.prefix_len = 3;
        return;
    }
    for child in plan.base_mut().children_mut() {
        over_a_prefix(child);
    }
}

/// It ends its input after the group of its last row, as native does: each
/// reads as many of the rows below it.
#[test]
fn a_topn_over_a_prefix_index_reads_what_native_reads() {
    let mut fixture = Fixture::new();
    fixture.plan = over_a_prefix;
    for (key, limit) in [
        ("s", "10"),
        ("s", "31, 1"),
        ("s", "200, 100"),
        ("s", "5000"),
        ("c", "3"),
        ("c", "150, 60"),
        ("b", "64"),
    ] {
        let sql = format!(
            "SELECT id, {key}, j FROM (SELECT id, {key}, j FROM t ORDER BY {key} LIMIT 690) x \
             ORDER BY {key}, id LIMIT {limit}"
        );
        let (_, run) = fixture.compare(&sql);
        assert!(run.topns() >= 1, "{sql}: {:#?}", run.events);
        assert_eq!(run.chained(), 0, "{sql}: {:#?}", run.events);
    }
}

#[test]
fn a_rank_ends_after_the_group_of_its_last_row() {
    use tidb_charset::Collation;
    use tidb_datatype::FieldTypeCode;
    let ty = FieldType::new(FieldTypeCode::Varchar).with_collation(Collation::Utf8Mb4GeneralCi);
    let chunk = |rows: &[&str]| {
        let mut chunk = Chunk::new_chunk_with_capacity(std::slice::from_ref(&ty), 4);
        rows.iter().for_each(|row| chunk.append_string(0, row));
        chunk
    };
    let mut end = RankEnd::new(RankPrefix::new(0, 2, ty.clone()), 3);
    for _ in 0..2 {
        end.restart();
        // The third row is in the group "ab", which goes on in the next chunk.
        for (rows, kept, ended) in [
            (&["aa", "aax", "abx", "ABy"][..], 4, false),
            (&["ab", "ac", "ab"], 1, true),
        ] {
            let mut chunk = chunk(rows);
            end.cut(&mut chunk).unwrap();
            assert_eq!((chunk.num_rows(), end.ended), (kept, ended), "{rows:?}");
        }
    }
}

/// The rows a chained Sort holds are pages of the members below it. It
/// writes them on the native action, on each of its input tasks.
#[test]
fn a_chained_sort_over_its_quota_spills() {
    let mut fixture = Fixture::new();
    for workers in [1, 4] {
        fixture.workers = workers;
        for sql in [
            "SELECT id, s, b, i + 1 AS x, n * 2 AS m, j FROM t ORDER BY x, id",
            "SELECT /*+ STREAM_AGG() */ s, COUNT(n), MAX(j), MIN(b) FROM t GROUP BY s",
        ] {
            let native = fixture.run(sql, false, memory(1 << 30));
            let resident = fixture.run(sql, true, memory(1 << 30));
            let dir = tempfile::tempdir().unwrap();
            let quota = spilling_quota(&resident, workers);
            let spilled = fixture.run(sql, true, spilling(quota, dir.path()));
            assert_eq!(spilled.rows, native.rows, "{workers} {sql}");
            assert_eq!(spilled.chained(), 1, "{sql}: {:#?}", spilled.events);
            let writes = spilled.spill("writes");
            assert!(writes[0] > 0, "{workers} {sql}: {:#?}", spilled.events);
            assert_eq!(spilled.spill("live"), [0], "{sql}");
            assert_eq!(spilled.after_close, 0, "{sql}");
            assert_eq!(dir.path().read_dir().unwrap().count(), 0, "{sql}");
        }
    }
}

/// A quota for the statement of `resident` that holds what it does not spill:
/// the reader's response and the pages of `workers` tasks. Of the peak of four
/// tasks, native needs 3/4 to finish a TopN and 9/10 a Shuffle.
pub(in crate::builder::tiforth) fn spilling_quota(resident: &Run, workers: usize) -> i64 {
    let twentieths = if workers == 1 { 12 } else { 17 };
    resident.peak * twentieths / 20
}

pub(in crate::builder::tiforth) fn spilling(
    quota: i64,
    dir: &std::path::Path,
) -> crate::StatementMemory {
    let storage = SpillStorage::open(SpillStorageSpec {
        path: dir.into(),
        quota_bytes: -1,
        encryption: SpillEncryptionMethod::Plaintext,
    })
    .unwrap();
    memory(quota)
        .with_spill_storage(Arc::new(storage))
        .with_tmp_storage_on_oom(true)
}

/// At a quota below what the Sort holds, it writes runs with temporary
/// storage on, and the statement stops with it off, as native.
#[test]
fn a_sort_over_its_quota_spills_as_native() {
    let fixture = Fixture::new();
    let sql = "SELECT * FROM t ORDER BY s, id";
    let native = fixture.run(sql, false, memory(1 << 30));
    let resident = fixture.run(sql, true, memory(1 << 30));
    let quota = resident.peak * 3 / 5;

    let dir = tempfile::tempdir().unwrap();
    let spilled = fixture.run(sql, true, spilling(quota, dir.path()));
    assert_eq!(spilled.rows, native.rows);
    assert!(spilled.spill("writes")[0] > 0, "{:?}", spilled.events);
    assert_eq!(spilled.spill("live"), [0]);
    assert_eq!(spilled.spill("memory_after"), [0]);
    assert_eq!(spilled.after_close, 0);

    let stopped = |on| fixture.run(sql, on, memory(quota).with_tmp_storage_on_oom(false));
    let (native, tiforth) = (stopped(false), stopped(true));
    assert!(native.rows.is_err(), "the quota is below the native peak");
    assert_eq!(
        native.rows.unwrap_err().contains("8175"),
        tiforth.rows.unwrap_err().contains("8175")
    );
    assert_eq!(tiforth.after_close, 0);
}

/// The memory above the Sorts grows past the quota after they read all of their
/// input, whatever they still write: the statement stops.
#[test]
fn a_statement_stops_above_its_quota_though_its_sorts_wrote_all() {
    let mut fixture = Fixture::new();
    let array = "LENGTH(JSON_ARRAYAGG(CONCAT(a.id, REPEAT('x', 400))))";
    let sorted = format!("SELECT {array} FROM (SELECT * FROM t ORDER BY s, id LIMIT 100000) a");
    let joined = format!(
        "SELECT /*+ MERGE_JOIN(a, b) */ {array} FROM t a JOIN t b ON a.i = b.i AND a.id = b.id"
    );
    for (sql, workers) in [(&sorted, None), (&joined, Some(1)), (&joined, Some(4))] {
        fixture.merge_join = workers;
        let resident = fixture.run(sql, true, memory(1 << 30));
        assert_eq!(resident.rows.unwrap().len(), 1, "{sql}");
        for fifth in 1..4 {
            let quota = resident.peak * fifth / 5;
            let dir = tempfile::tempdir().unwrap();
            let run = fixture.run(sql, true, spilling(quota, dir.path()));
            let label = format!("{sql}, {workers:?}, {quota} of {}", resident.peak);
            assert!(run.rows.expect_err(&label).contains("8175"), "{label}");
            assert_eq!(run.after_close, 0, "{label}");
            // The array doubles, and an allocation is counted once it is there.
            assert!(run.peak < quota * 5 / 2, "{label}: {}", run.peak);
        }
    }
}

/// From about the part of the memory where the native Sorts can finish the
/// statement on, TiForth's do: they too write rows while they hand them up. A
/// side of a join does in the middle of a group of equal keys. The statement
/// holds a tenth more than its quota at the most, and the pages of the runs.
#[test]
fn sorts_that_read_all_write_what_is_left_at_the_quota() {
    const ALLOWED: f64 = 1.15;
    let mut fixture = Fixture::of(5000);
    let joined = "SELECT /*+ MERGE_JOIN(a, b) */ a.*, b.* FROM t a JOIN t b ON a.i = b.i";
    let one = format!("{joined} AND a.id = b.id");
    let groups = format!("{joined} WHERE a.id % 9 = 0");
    for (sql, workers, from) in [
        ("SELECT * FROM t ORDER BY s, id", None, 10),
        (&*one, Some(1), 9),
        (&*one, Some(4), 14),
        (&*groups, Some(1), 11),
        (&*groups, Some(4), 14),
    ] {
        fixture.merge_join = workers;
        let native = fixture.run(sql, false, memory(1 << 30));
        let resident = fixture.run(sql, true, memory(1 << 30));
        let rows = sorted(&native);
        for part in (from..19).step_by(2) {
            let quota = resident.peak * part / 20;
            let dir = tempfile::tempdir().unwrap();
            let run = fixture.run(sql, true, spilling(quota, dir.path()));
            let label = format!("{sql}, {workers:?}, {quota} of {}", resident.peak);
            assert!(run.rows.is_ok(), "{label}: {:?}", run.rows);
            assert_eq!(sorted(&run), rows, "{label}");
            let peak = run.peak as f64 / quota as f64;
            assert!(peak < ALLOWED, "{label}: {peak}");
            // With memory to spare the tasks queue more pages for a caller that is
            // behind. The peak of `resident` can have some of them, which this run
            // does without: near that peak it may fit as it is.
            let wrote = run.spill("writes").iter().sum::<i64>() > 0;
            let fits = part > from && run.peak <= quota;
            assert!(wrote || fits, "{label}: {}", run.peak);
            assert_eq!(run.after_close, 0, "{label}");
            assert_eq!(dir.path().read_dir().unwrap().count(), 0, "{label}");
        }
    }
}

/// The Sort above it writes, though the one below still holds its rows.
#[test]
fn a_sort_above_a_finished_one_spills() {
    let fixture = Fixture::new();
    let sql = "SELECT id, s, i, REPEAT(s, 9) r FROM (SELECT id, s, i FROM t ORDER BY s, id \
               LIMIT 100000) x ORDER BY r DESC, id";
    let (rows, resident) = fixture.compare(sql);
    let dir = tempfile::tempdir().unwrap();
    let spilled = fixture.run(sql, true, spilling(resident.peak * 3 / 4, dir.path()));
    assert_eq!(spilled.rows.as_ref(), Ok(&rows), "{:#?}", spilled.events);
    let writes = spilled.spill("writes");
    assert!(
        writes.iter().any(|&writes| writes > 0),
        "{:#?}",
        spilled.events
    );
    assert_eq!(spilled.after_close, 0);
}

#[test]
fn a_sort_closed_early_or_stopped_holds_nothing() {
    let fixture = Fixture::new();
    // The Limit closes it after its first rows.
    let sql = "SELECT * FROM (SELECT id, s, i FROM t ORDER BY s, id LIMIT 600) x LIMIT 3";
    fixture.compare(sql);
    let killed = memory(1 << 30);
    killed
        .sql_killer()
        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
    let run = fixture.run("SELECT * FROM t ORDER BY s, id", true, killed);
    assert!(run.rows.is_err());
    assert_eq!(run.after_close, 0);
}
