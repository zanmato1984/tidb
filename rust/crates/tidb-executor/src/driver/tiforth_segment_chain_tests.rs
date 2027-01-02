//! Projections, Selections, Limits, HashAggs and StreamAggs over one another
//! in one TiForth segment (#refine:#189 C1b, #refine:#204).
//!
//! Each case runs with the statement's switch off and on and compares the
//! rows in order, the warnings (in any order: TiForth
//! docs/requirements.md, Functional parity of host adapters) and the error. The run with the switch on
//! also asserts from the build's receipts that the chain is one segment:
//! every member names the one root it is folded into, so a chain that falls
//! back to adjacent segments fails its case even where TiForth runs each
//! of them. Where a chain cannot form, the case names the recorded cause
//! ([`tiforth_segments::CHAIN_CUTS`]) and asserts that both sides still run
//! on TiForth.
//!
//! The planner merges most stacked Projections and pushes a Selection below
//! one, so the shapes are built by hand over a planned source, from
//! expressions the planner resolved and typed; the statements the planner
//! itself leaves with such a chain are run as SQL.
use super::tiforth_routes::{capture, Row};
use super::*;
use tidb_datatype::Datum;
use tidb_expr::infer_pushdown::blacklist_store_mask;
use tidb_planner_core_operator_physicalop::{
    BasePhysicalPlan, PhysicalLimit, PhysicalMaxOneRow, PhysicalProjection, PhysicalSelection,
    PlanBox,
};
use tidb_sessionctx::explain_format::ExplainFormat;

#[path = "tiforth_union_tests.rs"]
mod union;

const SETUP: &[&str] = &[
    "CREATE TABLE t (a BIGINT, b BIGINT, v BIGINT, w BIGINT)",
    "CREATE TABLE u (a BIGINT, b BIGINT, v BIGINT, w BIGINT)",
    // Each layer's expressions are planned over it: its columns stand for
    // the outputs of the layer below, by position.
    "CREATE TABLE d (x BIGINT, y BIGINT)",
    "CREATE TABLE k (a BIGINT PRIMARY KEY, b BIGINT NOT NULL)",
    "CREATE TABLE z (ts TIMESTAMP)",
    "INSERT INTO t VALUES (1,10,1,1),(2,20,2,NULL),(3,30,3,3),(4,40,4,4),(5,50,NULL,5),(6,60,6,0),(7,70,7,7),(8,80,8,8),(9,90,9,9),(10,100,10,0),(11,110,11,NULL),(12,120,12,12)",
    "INSERT INTO u VALUES (1,10,5,3),(2,20,6,2),(3,20,7,1)",
    "INSERT INTO k VALUES (1,10),(2,20)",
    "INSERT INTO z VALUES ('2026-10-31 09:30:00'),('2027-03-14 09:30:00'),('2027-03-14 09:30:00'),('2027-03-14 10:30:00')",
];

/// `t`'s `v` and `w`, in three child chunks: the mock store answers each
/// reader in one chunk whatever the required rows.
const SOURCE: &str = "SELECT v, w FROM t WHERE a <= 4 UNION ALL SELECT v, w FROM t WHERE a > 4 AND a <= 8 UNION ALL SELECT v, w FROM t WHERE a > 8";

/// The first id of a hand-built layer: above any the planner gives here.
const FIRST_LAYER: i32 = 9_000;

/// A layer over the one below, its expressions over `d`'s columns: `x` is
/// the lower output's first column, `y` its second.
#[derive(Clone, Copy, Debug)]
enum Layer {
    P(&'static str),
    S(&'static str),
    Limit(u64, u64),
    /// A Limit whose plan names these columns of the lower output.
    Pick(u64, u64, &'static [usize]),
    /// A MaxOneRow.
    One,
}

use Layer::{Limit, One, Pick, P, S};

struct Fixture {
    catalog: SessionExtendedInfoSchema,
    store: crate::tiforth_test_store::SharedMemStorage,
    projection_concurrency: f64,
    /// The native HashAgg's partial and final workers.
    hashagg_concurrency: (usize, usize),
    /// The workers of a Shuffle of StreamAggs. One of Windows has the
    /// planner's default, 5.
    stream_agg_concurrency: usize,
    /// The HashJoin's workers, and whether it is the native V2.
    hash_join: (usize, bool),
    /// The functions the store may not evaluate, which keeps a Selection or an
    /// aggregate of them over the reader.
    root_only: &'static [&'static str],
    /// `tidb_executor_concurrency`: the workers of a native UnionExec.
    executor_concurrency: f64,
    /// Keeps the UnionAll of [`SOURCE`] the host's: a native input of
    /// several chunks.
    host_unions: Option<tiforth_segments::Kept>,
}

/// One run: its rows, up to its error, its warnings, the build's receipts
/// and the trace of the run.
struct Run {
    rows: Vec<String>,
    warnings: Vec<(u16, String)>,
    error: Option<(u16, String)>,
    routes: Vec<Row>,
    events: Vec<String>,
    /// `@chain` after the statement.
    chain: Option<String>,
}

impl Run {
    /// The tasks of the chain rooted at `node`, or of the input of the
    /// aggregate `node`: a run traces them when there are several, after its
    /// members' ids, the root's last.
    fn tasks(&self, node: &Row) -> usize {
        self.events
            .iter()
            .filter_map(|event| event.strip_prefix("TiForth ")?.rsplit_once(" tasks="))
            .find(|(ids, _)| ids.rsplit_once('=').is_some_and(|(_, id)| id == node.node))
            .map_or(1, |(_, tasks)| tasks.parse().unwrap())
    }

    /// The merge tasks of the HashAgg `node`.
    fn merge_tasks(&self, node: &Row) -> usize {
        let prefix = format!("TiForth BP aggregate={} merge_tasks=", node.node);
        self.events
            .iter()
            .find_map(|event| event.strip_prefix(&prefix))
            .map_or(1, |tasks| tasks.parse().unwrap())
    }
}

/// Set in the process that runs every case over rows
/// ([`every_case_runs_without_chunk_rpc`]).
const WITHOUT_CHUNK_RPC: &str = "TIDB_EXECUTOR_SEGMENTS_WITHOUT_CHUNK_RPC";

impl Fixture {
    fn new() -> Self {
        if std::env::var_os(WITHOUT_CHUNK_RPC).is_some() {
            tidb_config::config_tree::config::update_global(|config| {
                config.tikv_client.enable_chunk_rpc = false;
            });
        }
        let mut fixture = Self {
            catalog: tidb_infoschema_perfschema::mock_catalog(),
            store: Default::default(),
            projection_concurrency: crate::tiforth_test_store::SERIAL_PROJECTION,
            hashagg_concurrency: (1, 1),
            stream_agg_concurrency: 1,
            hash_join: (1, false),
            root_only: &[],
            executor_concurrency: 1.0,
            host_unions: Some(tiforth_segments::Kept::host_unions()),
        };
        for sql in SETUP {
            if sql.starts_with("CREATE") {
                crate::run_create_table_on(sql, &mut fixture.catalog).unwrap();
            } else {
                let ctx = fixture.ctx(false);
                crate::tiforth_test_store::run_insert_on(sql, &mut fixture.catalog, &ctx).unwrap();
            }
        }
        fixture
    }

    /// The rows for an aggregate of `tasks` input tasks, no part of which runs
    /// in the store. Several tasks read them from the reader: a TopN hands its
    /// rows up on one.
    fn derived(&mut self, tasks: usize) -> &'static str {
        if tasks == 1 {
            self.root_only = &[];
            return DERIVED;
        }
        self.root_only = &["count", "max", "sum", "avg", "gt", "lt", "isnull"];
        "t"
    }

    fn ctx(&self, on: bool) -> crate::StmtContext {
        self.ctx_with(
            crate::StatementMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 1)
                .with_tiforth_enabled(on),
        )
    }

    fn ctx_with(&self, memory: crate::StatementMemory) -> crate::StmtContext {
        let mut env = tidb_planner::find_best_task::coster::CostEnv::default();
        env.session.union_concurrency = self.executor_concurrency;
        env.session.projection_concurrency = self.projection_concurrency;
        env.session.hash_join_concurrency = self.hash_join.0 as f64;
        env.session.use_hash_join_v2 = self.hash_join.1;
        env.session.shuffle_options.stream_agg_concurrency = self.stream_agg_concurrency;
        let root_only: HashMap<String, u32> = self
            .root_only
            .iter()
            .map(|name| ((*name).to_owned(), blacklist_store_mask("tikv")))
            .collect();
        crate::StmtContext::for_query_with_memory(memory)
            .with_optimizer_cost_env(env)
            .with_vars(|vars| vars.allow_projection_push_down = false)
            .refresh_pushdown_blacklists(&crate::tiforth_test_store::blacklists(
                root_only,
                Default::default(),
            ))
            .with_executor_chunk_sizes(4, 4)
            .with_hashagg_concurrency(self.hashagg_concurrency.0, self.hashagg_concurrency.1)
            .with_connection_charset_info("utf8mb4", "utf8mb4_bin")
            .with_new_collation_enabled(true)
            .with_user_vars(&tidb_variable::user_vars::UserVars::new())
            .with_txn_store(Box::new(self.store.clone()))
    }

    fn plan(&self, sql: &str, ctx: &crate::StmtContext) -> PhysicalPlan {
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        crate::driver::optimize_query_stmt(&query, &self.catalog, "test", ctx)
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"))
    }

    /// The expressions of `list`, planned over `d`, over `lower`'s columns
    /// instead of `d`'s; and the schema a Projection of them has.
    fn expressions(
        &self,
        list: &str,
        lower: &Schema,
        ctx: &crate::StmtContext,
    ) -> (Vec<Expression>, Schema) {
        let plan = self.plan(&format!("SELECT {list} FROM d"), ctx);
        let PhysicalPlan::Projection(projection) = &plan else {
            panic!("{list}: no Projection: {plan:?}")
        };
        let mut exprs = projection.exprs.clone();
        for expr in &mut exprs {
            // A planned call holds the columns it was planned over.
            tidb_expr::tiforth_binding::unplan(expr);
            over(expr, lower);
        }
        (exprs, plan.schema().cloned().unwrap())
    }

    /// `layers` over [`SOURCE`], from the lowest up, cut for `ctx`; `rows`
    /// is every Projection's estimate, which decides its native workers.
    fn chain(&self, layers: &[Layer], rows: Option<f64>, ctx: &crate::StmtContext) -> PhysicalPlan {
        self.chain_over(SOURCE, layers, rows, ctx)
    }

    /// As [`Self::chain`], over the plan of `source`, of two columns.
    fn chain_over(
        &self,
        source: &str,
        layers: &[Layer],
        rows: Option<f64>,
        ctx: &crate::StmtContext,
    ) -> PhysicalPlan {
        let mut plan = self.plan(source, ctx);
        for (id, layer) in (FIRST_LAYER..).zip(layers) {
            let lower = crate::builder::plan_schema_owned(&plan).unwrap();
            let base = |name, schema, child| {
                let mut base = BasePhysicalPlan::with_id(id, name, 0);
                base.base.set_schema(Some(schema));
                base.set_children(vec![child]);
                base
            };
            plan = match *layer {
                P(list) => {
                    let (exprs, mut schema) = self.expressions(list, &lower, ctx);
                    for (column, unique) in schema.columns.iter_mut().zip(i64::from(id) * 100..) {
                        column.unique_id = unique;
                    }
                    let mut plan = PhysicalPlan::Projection(PlanBox::new(PhysicalProjection {
                        base: base("Projection", schema, plan),
                        exprs,
                        ..Default::default()
                    }));
                    plan.set_stats(
                        rows.map(|rows| {
                            tidb_planner_property::stats_info::StatsInfo::new(rows, [])
                        }),
                    );
                    plan
                }
                S(list) => PhysicalPlan::Selection(PlanBox::new(PhysicalSelection {
                    conditions: self.expressions(list, &lower, ctx).0.into(),
                    base: base("Selection", lower, plan),
                    ..Default::default()
                })),
                Limit(offset, count) => PhysicalPlan::Limit(PlanBox::new(PhysicalLimit {
                    base: base("Limit", lower, plan),
                    offset,
                    count,
                    ..Default::default()
                })),
                Pick(offset, count, columns) => {
                    let picked = lower.columns_by_indices(columns);
                    let schema = Schema::new(picked.into_iter().cloned().collect());
                    PhysicalPlan::Limit(PlanBox::new(PhysicalLimit {
                        base: base("Limit", schema, plan),
                        offset,
                        count,
                        ..Default::default()
                    }))
                }
                One => {
                    // As the planner resets them: an empty input is a row of
                    // NULLs.
                    let mut schema = lower;
                    for column in &mut schema.columns {
                        if let Some(ty) = &mut column.ret_type {
                            ty.del_flag(tidb_datatype::FieldTypeFlags::NOT_NULL);
                        }
                    }
                    PhysicalPlan::MaxOneRow(PlanBox::new(PhysicalMaxOneRow {
                        base: base("MaxOneRow", schema, plan),
                    }))
                }
            };
        }
        // The cut binds the chain as the test shapes it.
        segment(&mut plan, ctx, false).unwrap();
        plan
    }

    fn run(&self, mut plan: PhysicalPlan, ctx: &crate::StmtContext) -> Run {
        crate::mem_table_retrieval::prepare_execution_plan(&mut plan, &self.catalog, ctx).unwrap();
        let (built, routes) = capture::rows(|| build_root(&plan, &self.catalog, ctx));
        let mut executor = built.unwrap_or_else(|e| panic!("{e:?}"));
        let types: Vec<_> = executor.ret_field_types().to_vec();
        let mut rows = vec![];
        let mut drain = || -> Result<(), crate::ExecError> {
            executor.open()?;
            loop {
                let mut chunk = executor.new_chunk();
                executor.next(&mut chunk)?;
                if chunk.num_rows() == 0 {
                    return Ok(());
                }
                for i in 0..chunk.num_rows() {
                    let row = chunk.get_row(i).get_datum_row(&types);
                    rows.push(row.iter().map(text).collect::<Vec<_>>().join(" "));
                }
            }
        };
        let (result, events) = crate::host_parity::record_events(&mut drain);
        let error = result.err().map(|error| {
            let error = DriverError::from(error).to_mysql_error();
            (error.code, error.message.to_string())
        });
        executor.close().unwrap();
        drop(executor);
        let mut warnings: Vec<_> = ctx
            .take_warnings()
            .iter()
            .map(|warning| (warning.code(), warning.message().to_string()))
            .collect();
        warnings.sort();
        ctx.statement_memory().finish_statement();
        use tidb_variable::user_vars::UserVarsReader as _;
        let chain = ctx
            .user_vars()
            .and_then(|vars| vars.get_user_var_val("chain"));
        Run {
            rows,
            warnings,
            error,
            routes,
            events,
            chain: chain.as_ref().map(text),
        }
    }

    /// `layers` with the switch off and on: the two agree. Answers the run
    /// with the switch on.
    fn parity(&self, name: &str, layers: &[Layer], rows: Option<f64>) -> Run {
        let [off, on] = [false, true].map(|on| self.run_layers(layers, rows, on));
        let name = format!("{name}: {layers:?}");
        agree(&name, &off, &on);
        on
    }

    fn run_layers(&self, layers: &[Layer], rows: Option<f64>, on: bool) -> Run {
        let ctx = self.ctx(on);
        self.run(self.chain(layers, rows, &ctx), &ctx)
    }

    fn run_sql(&self, sql: &str, on: bool) -> Run {
        let ctx = self.ctx(on);
        self.run(self.plan(sql, &ctx), &ctx)
    }

    /// `sql` with the switch off and on, as [`Self::parity`].
    fn sql_parity(&self, sql: &str) -> Run {
        let [off, on] = [false, true].map(|on| self.run_sql(sql, on));
        agree(sql, &off, &on);
        on
    }

    /// The lines of `sql`'s EXPLAIN ANALYZE, and its build's receipts.
    fn explain_analyze(&self, sql: &str, on: bool) -> (Vec<Vec<String>>, Vec<Row>) {
        let ctx = self.ctx(on);
        let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
            panic!("not a query: {sql}")
        };
        let tidb_ast::QueryStmt::Select(select) = &*query else {
            panic!("not a SELECT: {sql}")
        };
        let (lines, routes) = capture::rows(|| {
            let format = ExplainFormat::Row;
            crate::explain_analyze_select_stmt(select, &self.catalog, "test", &ctx, format).unwrap()
        });
        ctx.statement_memory().finish_statement();
        let lines = lines.iter().map(|line| line.iter().map(text).collect());
        (lines.collect(), routes)
    }
}

fn agree(name: &str, off: &Run, on: &Run) {
    assert!(
        off.routes.iter().all(|row| row.engine != "tiforth"),
        "{name}: the switch is off"
    );
    assert_eq!(on.error, off.error, "{name}");
    assert_eq!(on.warnings, off.warnings, "{name}");
    if on.error.is_some() {
        // TiForth may hand up more of the rows before the failing one
        // (docs/requirements.md, "Rows delivered before an evaluation error").
        assert!(
            on.rows.starts_with(&off.rows),
            "{name}: {:?} before the error, natively {:?}",
            on.rows,
            off.rows
        );
    } else {
        assert_eq!(on.rows, off.rows, "{name}");
        assert_eq!(on.chain, off.chain, "{name}: @chain");
    }
}

fn text(value: &Datum) -> String {
    match value {
        Datum::Null => "<nil>".to_owned(),
        value => value.sql_string().unwrap(),
    }
}

/// `expr` over the columns of `lower` in place of `d`'s.
fn over(expr: &mut Expression, lower: &Schema) {
    match expr {
        Expression::Column(column) => {
            let at = if column.orig_name.ends_with(".x") {
                0
            } else {
                1
            };
            let mut lower = lower.columns[at].clone();
            lower.index = at as i64;
            *column = lower;
        }
        Expression::ScalarFunction(function) => {
            for arg in &mut function.args {
                over(arg, lower);
            }
        }
        _ => {}
    }
}

/// The receipt of the hand-built layer `at`.
fn layer(run: &Run, at: usize) -> &Row {
    let id = (FIRST_LAYER + at as i32).to_string();
    receipt(run, &id)
}

fn receipt<'r>(run: &'r Run, id: &str) -> &'r Row {
    run.routes
        .iter()
        .find(|row| row.node == id)
        .unwrap_or_else(|| panic!("no receipt of {id}: {:?}", run.routes))
}

/// The layers `0..=root` run as one segment rooted at layer `root`.
fn one_segment(name: &str, run: &Run, root: usize) {
    let owner = layer(run, root);
    assert_eq!(owner.engine, "tiforth", "{name}: {:?}", run.routes);
    assert_eq!(owner.folded_into, None, "{name}: {:?}", run.routes);
    assert_eq!(owner.segment_cut, None, "{name}: {:?}", run.routes);
    for at in 0..root {
        let member = layer(run, at);
        assert_eq!(member.engine, "tiforth", "{name}: {:?}", run.routes);
        assert_eq!(
            member.folded_into.as_deref(),
            Some(owner.node.as_str()),
            "{name}: layer {at}: {:?}",
            run.routes
        );
    }
}

/// The segment whose lowest member is `upper` starts over its child's, for
/// the `cause` its root records, and both run on TiForth.
fn two_segments(name: &str, run: &Run, upper: &Row, cause: &str) {
    assert_eq!(upper.engine, "tiforth", "{name}: {:?}", run.routes);
    let root = receipt(run, upper.folded_into.as_deref().unwrap_or(&upper.node));
    assert_eq!(root.folded_into, None, "{name}: {:?}", run.routes);
    assert_eq!(
        root.segment_cut.as_deref(),
        Some(cause),
        "{name}: {:?}",
        run.routes
    );
    let lower = receipt(run, &upper.children[0]);
    assert_eq!(lower.engine, "tiforth", "{name}: {:?}", run.routes);
    assert_eq!(lower.folded_into, None, "{name}: {:?}", run.routes);
}

/// `upper` and the member directly below it run as one segment.
fn folded(name: &str, run: &Run, upper: &Row) {
    assert_eq!(upper.engine, "tiforth", "{name}: {:?}", run.routes);
    let root = upper.folded_into.as_deref().unwrap_or(&upper.node);
    let lower = receipt(run, &upper.children[0]);
    assert_eq!(
        lower.folded_into.as_deref(),
        Some(root),
        "{name}: {:?}",
        run.routes
    );
}

/// The one HashAgg or StreamAgg of `run`, on TiForth.
fn aggregate<'r>(name: &str, run: &'r Run) -> &'r Row {
    let mut aggregates = run
        .routes
        .iter()
        .filter(|row| matches!(row.operator.as_str(), "HashAgg" | "StreamAgg"));
    let (Some(aggregate), None) = (aggregates.next(), aggregates.next()) else {
        panic!("{name}: not one aggregate: {:?}", run.routes)
    };
    assert_eq!(aggregate.engine, "tiforth", "{name}: {:?}", run.routes);
    aggregate
}

/// Whether a segment's members are listed with `operator`: the Sorts and the
/// TopNs, which order the rows of these statements, are left out
/// (`tiforth_sort_tests`).
fn listed(operator: &str) -> bool {
    !matches!(operator, "Sort" | "TopN")
}

/// The operators of its segment below the one aggregate of `run`, the top
/// one first.
fn aggregate_members<'r>(name: &str, run: &'r Run) -> Vec<&'r str> {
    let mut at = aggregate(name, run);
    let root = at.folded_into.as_deref().unwrap_or(&at.node);
    let mut members = vec![];
    while let [child] = at.children.as_slice() {
        at = receipt(run, child);
        if at.folded_into.as_deref() != Some(root) {
            break;
        }
        members.push(at.operator.as_str());
    }
    members.retain(|operator| listed(operator));
    members
}

/// The operators of its segment above the one aggregate of `run`, the root
/// first.
fn aggregate_uppers<'r>(name: &str, run: &'r Run) -> Vec<&'r str> {
    let aggregate = aggregate(name, run);
    let mut at = receipt(
        run,
        aggregate.folded_into.as_deref().unwrap_or(&aggregate.node),
    );
    let mut members = vec![];
    while at.node != aggregate.node {
        members.push(at.operator.as_str());
        at = receipt(run, &at.children[0]);
    }
    members.retain(|operator| listed(operator));
    members
}

/// The `upper` nodes of `run` directly over a `lower`, by id.
fn stacked<'r>(run: &'r Run, upper: &str, lower: &str) -> Vec<&'r Row> {
    run.routes
        .iter()
        .filter(|row| row.operator == upper)
        .filter(|row| {
            row.children.iter().any(|child| {
                run.routes
                    .iter()
                    .any(|row| row.node == *child && row.operator == lower)
            })
        })
        .collect()
}

/// Every case of this module with `tikv-client.enable-chunk-rpc = false`:
/// the store answers in rows, the reader decodes them into chunks, and the
/// same nodes run on TiForth. The setting is the process's, so the cases run
/// in another one.
#[test]
fn every_case_runs_without_chunk_rpc() {
    if std::env::var_os(WITHOUT_CHUNK_RPC).is_some() {
        return;
    }
    let (_, module) = module_path!().split_once("::").unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .arg(format!("{module}::"))
        .env(WITHOUT_CHUNK_RPC, "on")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && !stdout.contains("running 0 tests"),
        "{stdout}\n{stderr}"
    );
}

/// P over P, S over P, and P over S over P.
fn shapes(
    lower: &'static str,
    filter: &'static str,
    upper: &'static str,
) -> [(String, Vec<Layer>); 3] {
    [
        (format!("P({upper}) P({lower})"), vec![P(lower), P(upper)]),
        (format!("S({filter}) P({lower})"), vec![P(lower), S(filter)]),
        (
            format!("P({upper}) S({filter}) P({lower})"),
            vec![P(lower), S(filter), P(upper)],
        ),
    ]
}

/// Rows with NULLs in each input column, through NULL-rejecting and
/// NULL-keeping members.
#[test]
fn chains_run_as_one_segment() {
    let fixture = Fixture::new();
    for (lower, filter, upper) in [
        ("x + 1, y * 2", "x > 3", "x + y, x"),
        // A Selection's NULL condition drops the row.
        ("x + y, y", "x > 6", "y, x * 2"),
        // IFNULL and IS NULL see the NULLs the member below computed.
        ("x + y, x", "x IS NULL OR y > 8", "IFNULL(x, -1), y"),
        // No row passes, and every row does.
        ("x, y + 0", "x > 100", "x + 1, y"),
        ("IFNULL(x, 0), y", "x >= 0", "x + 1, y"),
    ] {
        for (name, layers) in shapes(lower, filter, upper) {
            let on = fixture.parity(&name, &layers, None);
            assert_eq!(on.error, None, "{name}");
            one_segment(&name, &on, layers.len() - 1);
        }
    }
}

/// The session's zone has the host's rules in TiForth too. In the host's
/// tables of 2026 and later, Vancouver stays on summer time from 2026-11-01:
/// 02:30 on 2027-03-14 exists there, and not in an older table.
#[test]
fn a_named_zone_has_the_hosts_rules() {
    let fixture = Fixture::new();
    let zone = tidb_go_zoneinfo::Location::load("America/Vancouver").unwrap();
    let zone = tidb_datatype::SessionTimeZone::Named(zone);
    // 2026-12-15 20:00 UTC.
    let clock = (1_797_364_800, 0, 0);
    let ctx = |on| fixture.ctx(on).with_clock(clock, zone.clone());
    for (sql, operator) in [
        (
            "SELECT v, HOUR(NOW()), CURRENT_DATE() FROM t ORDER BY v",
            "Projection",
        ),
        (
            "SELECT ts, count(*) FROM z GROUP BY ts ORDER BY ts",
            "HashAgg",
        ),
    ] {
        let [off, on] = [false, true].map(|on| {
            let ctx = ctx(on);
            fixture.run(fixture.plan(sql, &ctx), &ctx)
        });
        agree(sql, &off, &on);
        assert_eq!(on.error, None, "{sql}");
        let ran = |row: &Row| row.operator == operator && row.engine == "tiforth";
        assert!(on.routes.iter().any(ran), "{sql}: {:?}", on.routes);
    }
}

/// A window calls a function that Rust TiDB evaluates in the first statement
/// of a process as in a later one: no statement brings the functions in for
/// the others.
#[test]
fn the_first_statement_has_the_hosts_functions() {
    const FIRST: &str = "TIDB_TEST_FIRST_STATEMENT";
    if std::env::var_os(FIRST).is_none() {
        let (_, module) = module_path!().split_once("::").unwrap();
        let name = format!("{module}::the_first_statement_has_the_hosts_functions");
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &name])
            .env(FIRST, "on")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("1 passed; 0 failed"), "{stdout}");
        return;
    }
    let fixture = Fixture::new();
    let run = |sql: &str, on| {
        let ctx = fixture.ctx(on);
        fixture.run(fixture.plan(sql, &ctx), &ctx)
    };
    let window = "SELECT a, SUM(CRC32(v)) OVER (ORDER BY a), \
                  LAG(w, 1, CRC32(v)) OVER (ORDER BY a) FROM t ORDER BY a";
    let first = run(window, true);
    let projection = run("SELECT CRC32(v) + 1 FROM t", true);
    assert_eq!(projection.error, None);
    let later = run(window, true);
    agree("first", &run(window, false), &first);
    assert_eq!((&first.error, &first.rows), (&None, &later.rows));
    let engines = |run: &Run| -> Vec<(String, String)> {
        let engine = |row: &Row| (row.operator.to_string(), row.engine.to_string());
        run.routes.iter().map(engine).collect()
    };
    assert_eq!(engines(&first), engines(&later));
    let ran = |(operator, engine): &(String, String)| operator == "Window" && engine == "tiforth";
    assert!(engines(&first).iter().any(ran), "{:?}", first.routes);
}

/// CAST AS UNSIGNED of a negative number is above every BIGINT, and a
/// difference of its result below 0 is out of range.
#[test]
fn chains_cast_integers_to_unsigned() {
    let fixture = Fixture::new();
    let lower = "IF(CAST(x - 5 AS UNSIGNED) > 3, x, 0), y";
    for (name, layers) in shapes(
        lower,
        "CAST(x - 9 AS UNSIGNED) > 3",
        "CAST(y - 5 AS UNSIGNED) > 0, x",
    ) {
        let on = fixture.parity(&name, &layers, None);
        assert_eq!(on.error, None, "{name}");
        one_segment(&name, &on, layers.len() - 1);
    }
    for (name, layers) in shapes(
        lower,
        "CAST(y AS UNSIGNED) - 3 > 0",
        "CAST(y AS UNSIGNED) - 3 > 0, x",
    ) {
        let on = fixture.parity(&name, &layers, None);
        assert_eq!(on.error.as_ref().map(|error| error.0), Some(1690), "{name}");
        one_segment(&name, &on, layers.len() - 1);
    }
}

/// Division by zero in the lower and the upper member: every warning, as
/// often.
#[test]
fn chains_report_warnings_as_native_operators_do() {
    let fixture = Fixture::new();
    for (lower, filter, upper) in [
        ("x, IF(x / y IS NULL, y, x)", "x > 0", "x / 0, y"),
        ("x, IF(x / y IS NULL, y, x)", "x / 0 IS NULL", "y / 0, x"),
    ] {
        for (name, layers) in shapes(lower, filter, upper) {
            let on = fixture.parity(&name, &layers, None);
            assert!(!on.warnings.is_empty(), "{name}: no warning");
            one_segment(&name, &on, layers.len() - 1);
        }
    }
}

/// The upper member fails on a row of the source's second chunk and the
/// lower one on a row of the third: native execution runs the upper member
/// over each chunk before it reads the next, so the upper error is the
/// statement's. The two errors have other texts.
#[test]
fn an_upper_error_precedes_a_later_lower_one() {
    let fixture = Fixture::new();
    // Out of range from v = 12, in the third chunk.
    let lower = "x, x * 800000000000000000";
    // Out of range from v = 7, in the second.
    let upper = "(x + 1) * 1200000000000000000, y";
    let filter = "(x + 1) * 1200000000000000000 > 0";
    for (name, layers) in shapes(lower, filter, upper) {
        let on = fixture.parity(&name, &layers, None);
        let error = on
            .error
            .as_ref()
            .unwrap_or_else(|| panic!("{name}: no error"));
        assert_eq!(error.0, 1690, "{name}: {error:?}");
        assert!(
            error.1.contains("1200000000000000000"),
            "{name}: not the upper error: {error:?}"
        );
        // Every row before the failing one, whatever its place in the chunk;
        // a Selection drops the NULL.
        let selects = layers.iter().any(|layer| matches!(layer, S(_)));
        assert_eq!(on.rows.len(), 6 - usize::from(selects), "{name}");
        one_segment(&name, &on, layers.len() - 1);
    }
    // The lower member's alone.
    for (name, layers) in shapes(lower, "x > 0", "x + 1, y") {
        let on = fixture.parity(&name, &layers, None);
        let error = on
            .error
            .as_ref()
            .unwrap_or_else(|| panic!("{name}: no error"));
        assert_eq!(error.0, 1690, "{name}: {error:?}");
        let selects = layers.iter().any(|layer| matches!(layer, S(_)));
        assert_eq!(on.rows.len(), 11 - usize::from(selects), "{name}");
        one_segment(&name, &on, layers.len() - 1);
    }
}

/// A Next that has rows when its run fails returns them. The next one gets
/// the error, after the failing row's warning; a parent that has its rows
/// sees neither. A KILL meanwhile is reported.
#[test]
fn an_error_waits_behind_the_rows_before_it() {
    let fixture = Fixture::new();
    // A warning for each row; the first of the second chunk (y = 5) fails.
    let layers = [S(
        "x / 0 IS NULL AND IFNULL(y, 1) * 2000000000000000000 > 0",
    )];
    for (kill, next) in [(false, Some(1690)), (true, Some(1317)), (false, None)] {
        let ctx = fixture.ctx(true);
        let mut plan = fixture.chain(&layers, None, &ctx);
        crate::mem_table_retrieval::prepare_execution_plan(&mut plan, &fixture.catalog, &ctx)
            .unwrap();
        let mut executor = build_root(&plan, &fixture.catalog, &ctx).unwrap();
        executor.open().unwrap();
        let mut chunk = executor.new_chunk();
        executor.next(&mut chunk).unwrap();
        assert_eq!((chunk.num_rows(), ctx.warning_count()), (4, 4));
        if kill {
            let memory = ctx.statement_memory();
            let interrupt = tidb_sqlkiller::KillSignal::QueryInterrupted;
            memory.sql_killer().send_kill_signal(interrupt);
        }
        if let Some(code) = next {
            let error = executor.next(&mut chunk).unwrap_err();
            assert_eq!(DriverError::from(error).to_mysql_error().code, code);
        }
        executor.close().unwrap();
        assert_eq!(ctx.warning_count() > 4, next == Some(1690), "{next:?}");
        ctx.statement_memory().finish_statement();
    }
}

/// A parent LIMIT that is satisfied by the first chunks stops the chain
/// before it reads the row that fails.
#[test]
fn a_limit_above_stops_a_chain_before_a_later_error() {
    let fixture = Fixture::new();
    let lower = "x, x * 800000000000000000";
    for (name, mut layers) in shapes(lower, "x > 0", "x + 1, y") {
        layers.push(Limit(1, 2));
        let on = fixture.parity(&name, &layers, None);
        assert_eq!(on.rows.len(), 2, "{name}");
        one_segment(&name, &on, layers.len() - 1);
        // Its last row ends a child chunk: the native Selection reads the next
        // one before it finds its parent full (docs/requirements.md, "Design
        // decisions at semantic boundaries").
        *layers.last_mut().unwrap() = Limit(1, 3);
        let [off, on] = [false, true].map(|on| fixture.run_layers(&layers, None, on));
        agree(&name, &off, &on);
        assert_eq!(on.error, None, "{name}");
        assert_eq!(on.rows.len(), 3, "{name}");
        one_segment(&name, &on, layers.len() - 1);
    }
}

/// Members over a Limit: they see the rows it passes, and no other.
#[test]
fn chains_run_over_a_limit() {
    let fixture = Fixture::new();
    for layers in [
        vec![Limit(2, 7), P("x + 1, y")],
        vec![Limit(2, 7), S("x > 4")],
        vec![P("x + 1, y"), Limit(2, 7), S("x > 4"), P("y, x * 2")],
        vec![S("x > 1"), Limit(1, 6), S("y > 3"), Limit(1, 3)],
    ] {
        let on = fixture.parity("over a limit", &layers, None);
        assert!(!on.rows.is_empty());
        one_segment("over a limit", &on, layers.len() - 1);
    }
    // The upper Limit has its row in the second child chunk. The native lower
    // Selection reads the third to fill the chunk the upper one asked for.
    let layers = [S("x > 1"), Limit(1, 6), S("y > 3"), Limit(1, 1)];
    let [off, on] = [false, true].map(|on| fixture.run_layers(&layers, None, on));
    agree("over a limit", &off, &on);
    assert_eq!((&on.error, on.rows.len()), (&None, 1));
    one_segment("over a limit", &on, layers.len() - 1);
}

/// A Limit hands up the columns its plan names, in that order, to the member
/// above it, to the host and to an aggregate: the planner prunes a column
/// only its child reads there.
#[test]
fn a_limit_hands_up_the_columns_its_plan_names() {
    let fixture = Fixture::new();
    for layers in [
        // Of one type: only the rows tell a wrong order.
        vec![Pick(1, 9, &[1, 0])],
        // Limits alone: the host hands up its own cells.
        vec![Pick(0, 12, &[1, 1])],
        vec![Limit(2, 9), Pick(3, 5, &[1])],
        vec![S("x > 1"), Pick(1, 6, &[1])],
        vec![Pick(0, 9, &[1, 0]), S("x > 2"), P("x * 2, y")],
        vec![P("x + 1, y"), Pick(1, 8, &[1]), P("x + 1")],
        vec![P("x / 3, y"), Pick(1, 8, &[1, 0]), Pick(0, 5, &[1])],
    ] {
        let on = fixture.parity("picked", &layers, None);
        assert!(!on.rows.is_empty());
        one_segment("picked", &on, layers.len() - 1);
    }
    // Filtered on a column the Limit drops.
    let on = fixture.sql_parity("SELECT v + 1 FROM t WHERE a > 2 LIMIT 5");
    let uppers = stacked(&on, "Projection", "Limit");
    assert_eq!(uppers.len(), 1, "{:?}", on.routes);
    folded("picked", &on, uppers[0]);
    let sql = format!(
        "SELECT /*+ HASH_AGG() */ w, COUNT(v) FROM (SELECT v, w FROM {DERIVED} WHERE a > 2 LIMIT 1, 8) l GROUP BY w ORDER BY w"
    );
    let on = fixture.sql_parity(&sql);
    assert_eq!(
        aggregate_members(&sql, &on),
        ["Limit", "Selection"],
        "{:?}",
        on.routes
    );
}

/// A MaxOneRow hands up its input's one row, or one of NULLs, to the host and
/// to the member above it.
#[test]
fn a_max_one_row_hands_up_one_row() {
    let mut fixture = Fixture::new();
    for (concurrency, estimate) in [(1.0, None), (4.0, Some(1e6))] {
        fixture.projection_concurrency = concurrency;
        for (layers, rows) in [
            (vec![S("x = 4"), One], &["4 4"][..]),
            (vec![S("x > 100"), One], &["<nil> <nil>"]),
            (vec![S("x = 4"), P("x + 1, y"), One], &["5 4"]),
            (
                vec![P("x + 1, y"), S("x = 5"), One, P("IFNULL(x, -1), y")],
                &["5 4"],
            ),
            (
                vec![S("x > 100"), One, P("IFNULL(x, -1), y")],
                &["-1 <nil>"],
            ),
            (vec![S("x > 100"), One, S("x > 0")], &[]),
            (vec![Limit(3, 1), One], &["4 4"]),
            (vec![Limit(20, 1), One], &["<nil> <nil>"]),
            (vec![S("x = 4"), One, Limit(0, 5)], &["4 4"]),
            (vec![S("x = 4"), One, Limit(1, 5)], &[]),
            // Of a Limit that hands up fewer columns than it reads.
            (vec![Pick(3, 1, &[1]), One], &["4"]),
            (vec![S("x > 100"), Pick(0, 1, &[1]), One], &["<nil>"]),
            (vec![Pick(3, 1, &[1]), One, S("x > 3")], &["4"]),
        ] {
            let on = fixture.parity("one row", &layers, estimate);
            assert_eq!(on.error, None, "{layers:?}");
            assert_eq!(on.rows, rows, "{layers:?}");
            one_segment("one row", &on, layers.len() - 1);
            assert_eq!(on.tasks(layer(&on, layers.len() - 1)), 1, "{layers:?}");
        }
    }
}

/// A scalar subquery the planner evaluates, for its first row alone: NULL
/// where it has none, whatever its column declares. EXPLAIN ANALYZE shows the
/// rows of the native operators below its MaxOneRow, and the loops of a lone
/// aggregate there: its row and its end.
#[test]
fn a_scalar_subquery_is_its_one_row_or_null() {
    const LONE_AGG: &str = "SELECT (SELECT MAX(v) FROM t)";
    let fixture = Fixture::new();
    for (sql, rows) in [
        ("SELECT (SELECT a FROM k WHERE b > 100)", &["<nil>"][..]),
        (
            "SELECT (SELECT a FROM k WHERE b > 100) + 1, a FROM k",
            &["<nil> 1", "<nil> 2"],
        ),
        (
            "SELECT (SELECT 1 FROM k WHERE b > 100 LIMIT 1), a FROM k",
            &["<nil> 1", "<nil> 2"],
        ),
        (
            "SELECT a FROM k WHERE (SELECT a FROM k WHERE b > 100) IS NULL",
            &["1", "2"],
        ),
        (
            "SELECT MAX((SELECT a FROM k WHERE b > 100)), COUNT(*) FROM k",
            &["<nil> 2"],
        ),
        ("SELECT (SELECT a FROM k WHERE a + b > 20 LIMIT 1)", &["2"]),
        (
            "SELECT (SELECT v FROM t GROUP BY v HAVING MAX(w) = 12 LIMIT 1)",
            &["12"],
        ),
        (
            "SELECT (SELECT v FROM t GROUP BY v HAVING MAX(w) = 13 LIMIT 1)",
            &["<nil>"],
        ),
        (LONE_AGG, &["12"]),
        (
            "SELECT (SELECT v + 1 FROM (SELECT v FROM t ORDER BY a LIMIT 3) s WHERE v > 2)",
            &["4"],
        ),
    ] {
        let on = fixture.sql_parity(sql);
        assert_eq!(on.error, None, "{sql}");
        assert_eq!(on.rows, rows, "{sql}");
        let explained = |on: bool| {
            let ctx = fixture.ctx(on);
            let tidb_ast::Stmt::Query(query) = ctx.parse(sql).unwrap() else {
                panic!("not a query: {sql}")
            };
            let tidb_ast::QueryStmt::Select(select) = &*query else {
                panic!("not a SELECT: {sql}")
            };
            let format = ExplainFormat::Brief;
            let lines =
                crate::explain_analyze_select_stmt(select, &fixture.catalog, "test", &ctx, format)
                    .unwrap();
            ctx.statement_memory().finish_statement();
            let lines = lines
                .iter()
                .skip_while(|line| !text(&line[0]).contains("ScalarSubQuery"));
            let root = lines.filter(|line| text(&line[3]) == "root");
            root.map(|line| {
                let info = text(&line[5]);
                let loops = info.split(", ").find(|part| part.starts_with("loops:"));
                let loops = loops.filter(|_| sql == LONE_AGG);
                (text(&line[0]), text(&line[2]), loops.map(str::to_owned))
            })
            .collect::<Vec<_>>()
        };
        let native = explained(false);
        assert!(native.len() > 2, "{sql}: {native:?}");
        assert_eq!(explained(true), native, "{sql}");
    }
    // One the planner does not evaluate, for each row of `t`: its Limit drops
    // the column its HAVING reads.
    for order in ["", "ORDER BY i.v"] {
        let sql = format!(
            "SELECT o.a FROM t o WHERE o.a > (SELECT i.v FROM t i WHERE i.w = o.w GROUP BY i.v HAVING MAX(i.b) = 60 {order} LIMIT 1)"
        );
        let on = fixture.sql_parity(&sql);
        assert_eq!(on.error, None, "{sql}");
        assert_eq!(on.rows, ["10"], "{sql}");
    }
}

/// A second row is an error, whatever the member above needs.
#[test]
fn a_max_one_row_refuses_a_second_row() {
    let fixture = Fixture::new();
    for layers in [
        vec![One],
        // The second row is in a later chunk of the source.
        vec![S("x = 4 OR x = 9"), One],
        vec![P("x / 0, y"), One],
        vec![Limit(0, 2), One],
        vec![S("x > 4"), One, Limit(0, 1)],
        vec![S("x > 4"), One, P("x + 1, y")],
    ] {
        let on = fixture.parity("two rows", &layers, None);
        let expected = (1242, "Subquery returns more than 1 row".to_owned());
        assert_eq!(on.error, Some(expected), "{layers:?}");
        assert!(on.rows.is_empty(), "{layers:?}");
        one_segment("two rows", &on, layers.len() - 1);
    }
}

/// A chain the planner leaves: the Projection ORDER BY adds below its Sort
/// over the select list's own, or an aggregate over the Projection of its
/// arguments and below the one of its results. EXPLAIN ANALYZE shows each member's memory on its own line,
/// and one executor of the two.
#[test]
fn explain_analyze_shows_each_members_memory() {
    for (sql, operator, below) in [
        ("SELECT v + 1, w FROM t ORDER BY b * 2", "Projection", "Projection"),
        (
            "SELECT /*+ HASH_AGG() */ v + 1, MAX(w * 2) FROM (SELECT v, w FROM t ORDER BY a LIMIT 10) s GROUP BY v + 1",
            "HashAgg",
            "Projection",
        ),
        (
            "SELECT /*+ HASH_AGG() */ v, MAX(w) + 1 FROM (SELECT v, w FROM t ORDER BY a LIMIT 10) s GROUP BY v",
            "Projection",
            "HashAgg",
        ),
        (
            "SELECT /*+ STREAM_AGG() */ v, MAX(w * 2) FROM (SELECT v, w FROM t ORDER BY a LIMIT 10) s GROUP BY v",
            "StreamAgg",
            "Projection",
        ),
        (
            "SELECT /*+ STREAM_AGG() */ v, MAX(w) + 1 FROM (SELECT v, w FROM t ORDER BY a LIMIT 10) s GROUP BY v",
            "Projection",
            "StreamAgg",
        ),
    ] {
        let fixture = Fixture::new();
        fixture.sql_parity(sql);
        let (lines, routes) = fixture.explain_analyze(sql, true);
        let run = Run {
            rows: vec![],
            warnings: vec![],
            error: None,
            routes,
            events: vec![],
            chain: None,
        };
        let uppers = stacked(&run, operator, below);
        assert!(!uppers.is_empty(), "no {operator} over a {below}: {:?}", run.routes);
        for upper in uppers {
            folded(sql, &run, upper);
            let lower = receipt(&run, &upper.children[0]);
            for member in [upper, lower] {
                let id = format!("{}_{}", member.operator, member.node);
                let line = lines
                    .iter()
                    .find(|line| line[0].trim_start_matches(['└', '├', '─', '│', ' ']) == id)
                    .unwrap_or_else(|| panic!("no line of {id}"));
                let memory = line[line.len() - 2].as_str();
                assert!(
                    (memory.ends_with(" Bytes") || memory.ends_with(" KB")) && memory != "0 Bytes",
                    "{id}: {line:?}"
                );
            }
        }
    }
}

/// `t`'s rows 2 to 11 of `a`, which the store hands no aggregate over.
const DERIVED: &str = "(SELECT a, v, w FROM t ORDER BY a LIMIT 1, 10) s";
/// [`DERIVED`], by a Limit.
const LIMITED: &str = "(SELECT a, v, w FROM t LIMIT 1, 10) s";

/// A HashAgg reads the members of its segment below it: the rows, the
/// warnings and the error are those of the native operators, for a serial
/// aggregate and for one of several input tasks, but for a Limit, which the
/// latter reads as another segment.
#[test]
fn a_hash_agg_reads_its_segments_members() {
    let mut fixture = Fixture::new();
    for workers in [(1, 1), (3, 2)] {
        fixture.hashagg_concurrency = workers;
        for (list, source, rest, members) in [
            // Grouped by a computed key, over NULL keys and arguments.
            (
                "v + 1, COUNT(w), MAX(v * 2)",
                DERIVED,
                "GROUP BY v + 1",
                &["Projection"][..],
            ),
            (
                "w * 3, COUNT(DISTINCT v + 1)",
                DERIVED,
                "GROUP BY w * 3",
                &["Projection"],
            ),
            // Over a Selection that drops NULLs, or every row.
            (
                "v, MAX(w)",
                DERIVED,
                "WHERE w > 2 GROUP BY v",
                &["Selection"],
            ),
            (
                "v, MAX(w)",
                DERIVED,
                "WHERE w > 200 GROUP BY v",
                &["Selection"],
            ),
            ("COUNT(v), MAX(w)", DERIVED, "WHERE w > 200", &["Selection"]),
            (
                "v + 1, MAX(w * 2)",
                DERIVED,
                "WHERE w > 2 GROUP BY v + 1",
                &["Projection", "Selection"],
            ),
            ("v, MAX(w)", LIMITED, "GROUP BY v", &["Limit"]),
            (
                "v + 1, MAX(w * 2)",
                LIMITED,
                "WHERE w > 2 GROUP BY v + 1",
                &["Projection", "Selection", "Limit"],
            ),
            // A warning for each row.
            (
                "COUNT(v), MAX(w)",
                DERIVED,
                "WHERE w / 0 IS NULL",
                &["Selection"],
            ),
            // Out of range from v = 11, the last row.
            (
                "COUNT(v * 850000000000000000)",
                DERIVED,
                "",
                &["Projection"],
            ),
        ] {
            let source = match source {
                DERIVED => fixture.derived(workers.0),
                source => source,
            };
            let sql = format!("SELECT /*+ HASH_AGG() */ {list} FROM {source} {rest} ORDER BY 1");
            let on = fixture.sql_parity(&sql);
            if workers.0 > 1 && members.contains(&"Limit") {
                let aggregate = aggregate(&sql, &on);
                two_segments(&sql, &on, aggregate, "segment.chain_tasks");
                assert_eq!(on.tasks(aggregate), workers.0, "{sql}: {:?}", on.events);
                continue;
            }
            assert_eq!(
                aggregate_members(&sql, &on),
                members,
                "{sql}: {:?}",
                on.routes
            );
        }
    }
}

/// TiForth calls a host service on one task: a serial aggregate reads the
/// member that asks for one, and an aggregate of several input tasks its
/// segment.
#[test]
fn a_hash_agg_of_several_tasks_over_a_host_service_records_its_cut() {
    let sql = "SELECT /*+ HASH_AGG() */ COUNT(k), MAX(k) FROM (SELECT @chain := v AS k FROM t) s";
    let mut fixture = Fixture::new();
    let on = fixture.sql_parity(sql);
    assert_eq!(
        aggregate_members(sql, &on),
        ["Projection"],
        "{sql}: {:?}",
        on.routes
    );
    fixture.hashagg_concurrency = (3, 2);
    let on = fixture.sql_parity(sql);
    two_segments(sql, &on, aggregate(sql, &on), "segment.chain_session");
}

/// A member above an aggregate that enters a session service sees each chunk
/// of groups as the native aggregate hands it up, from any number of tasks.
/// The order of the groups is free, so each assigns the same value.
#[test]
fn a_host_service_over_a_hash_agg_records_its_cut() {
    let sql = "SELECT /*+ HASH_AGG() */ w, @chain := COUNT(*) * 0 FROM t GROUP BY w ORDER BY 1";
    let mut fixture = Fixture::new();
    for workers in [(1, 1), (3, 1), (3, 2)] {
        fixture.hashagg_concurrency = workers;
        let on = fixture.sql_parity(sql);
        let aggregate = aggregate(sql, &on);
        let upper = one_stacked(sql, &on, "Projection", "HashAgg");
        two_segments(sql, &on, upper, "segment.chain_session");
        assert_eq!(on.merge_tasks(aggregate), workers.1, "{:?}", on.events);
    }
}

/// The BIGINT to DECIMAL cast the planner adds below SUM and AVG and to the
/// operands of `/` is TiForth's own and asks no host service: a HashAgg of
/// several input tasks reads it in its segment, on all of them.
#[test]
fn a_decimal_cast_runs_on_every_task_of_a_hash_agg() {
    let mut fixture = Fixture::new();
    fixture.hashagg_concurrency = (3, 2);
    for (list, rest, members) in [
        ("SUM(v), AVG(w)", "", &["Projection"][..]),
        ("w, SUM(v)", "GROUP BY w", &["Projection"]),
        // A warning for each row, from both members.
        (
            "COUNT(v / 0), MAX(w)",
            "WHERE w / 0 IS NULL",
            &["Projection", "Selection"],
        ),
    ] {
        let source = fixture.derived(3);
        let sql = format!("SELECT /*+ HASH_AGG() */ {list} FROM {source} {rest} ORDER BY 1");
        let on = fixture.sql_parity(&sql);
        assert_eq!(
            aggregate_members(&sql, &on),
            members,
            "{sql}: {:?}",
            on.routes
        );
        let tasks = on.tasks(aggregate(&sql, &on));
        assert_eq!(tasks, 3, "{sql}: {:?}", on.events);
    }
}

/// Members over a HashAgg are its result pipes: they read its rows as the
/// native operators read the native aggregate's, its DECIMAL results rounded
/// first.
#[test]
fn members_over_a_hash_agg_read_its_result() {
    let mut fixture = Fixture::new();
    for workers in [(1, 1), (3, 2)] {
        fixture.hashagg_concurrency = workers;
        for (list, rest, uppers, members) in [
            ("v, MAX(w) + 1", "GROUP BY v", &["Projection"][..], &[][..]),
            // Three rows' average has no finite DECIMAL: a member reads the
            // four digits the native aggregate hands up.
            (
                "w, AVG(v) * 3, SUM(v) / 7",
                "WHERE a < 9 GROUP BY w",
                &["Projection"],
                // The planner casts the arguments to DECIMAL.
                &["Projection", "Selection"],
            ),
            ("AVG(v) * 11, AVG(w)", "", &["Projection"], &["Projection"]),
            // The default row over no row.
            (
                "IFNULL(MAX(w), -1), COUNT(*) + 1",
                "WHERE w > 200",
                &["Projection"],
                &["Selection"],
            ),
            // Members on both sides, with NULL groups.
            (
                "w + 1, MAX(v * 2) + 1",
                "WHERE v > 1 GROUP BY w + 1 HAVING MAX(v * 2) > 6",
                &["Projection", "Selection"],
                &["Projection", "Selection"],
            ),
            // A warning for each group.
            ("v, MAX(w) / 0 IS NULL", "GROUP BY v", &["Projection"], &[]),
            // Out of range over the aggregate's one row, and below it, whose
            // error is the statement's. With COUNT, as the planner reads a
            // lone MAX from a TopN.
            (
                "COUNT(v), MAX(v) * 900000000000000000",
                "",
                &["Projection"],
                &[],
            ),
            (
                "COUNT(v), MAX(v * 850000000000000000) * 900000000000000000",
                "",
                &["Projection"],
                &["Projection"],
            ),
        ] {
            let source = fixture.derived(workers.0);
            let sql = format!("SELECT /*+ HASH_AGG() */ {list} FROM {source} {rest} ORDER BY 1");
            let on = fixture.sql_parity(&sql);
            assert_eq!(
                aggregate_uppers(&sql, &on),
                uppers,
                "{sql}: {:?}",
                on.routes
            );
            assert_eq!(
                aggregate_members(&sql, &on),
                members,
                "{sql}: {:?}",
                on.routes
            );
        }
    }
}

/// The groups before the one a member above the aggregate fails on.
#[test]
fn a_member_above_a_hash_agg_fails_after_the_rows_before() {
    let fixture = Fixture::new();
    let run = |list: &str| {
        let sql = format!("SELECT /*+ HASH_AGG() */ a, {list} FROM {DERIVED} GROUP BY a");
        let on = fixture.run_sql(&sql, true);
        assert_eq!(aggregate_uppers(&sql, &on), ["Projection"]);
        let groups = on.rows.iter().map(|row| row.split(' ').next().unwrap());
        (groups.map(str::to_owned).collect::<Vec<_>>(), on.error)
    };
    let (all, error) = run("MAX(v) + 1");
    assert_eq!((all.len(), error), (10, None));
    // Out of range for a = 11 alone.
    let (before, error) = run("MAX(v) * 900000000000000000");
    assert_eq!(error.map(|(code, _)| code), Some(1690));
    let failing = all.iter().position(|a| a == "11").unwrap();
    assert!(failing % 4 != 0, "no row in the failing Next: {all:?}");
    assert_eq!(before, all[..failing]);
}

/// A Limit over a HashAgg counts the rows of all its result tasks.
#[test]
fn a_limit_over_a_hash_agg_counts_its_result() {
    let mut fixture = Fixture::new();
    for workers in [(1, 1), (3, 2)] {
        fixture.hashagg_concurrency = workers;
        for (limit, rows) in [("100", 10), ("1, 3", 3)] {
            let sql = format!(
                "SELECT /*+ HASH_AGG() */ a, MAX(w) FROM {DERIVED} GROUP BY a LIMIT {limit}"
            );
            // The groups come in no order.
            let [off, on] = [false, true].map(|on| {
                let ctx = fixture.ctx(on);
                fixture.run(fixture.plan(&sql, &ctx), &ctx)
            });
            for run in [&off, &on] {
                assert_eq!(run.error, None, "{sql}");
                assert_eq!(run.rows.len(), rows, "{sql}");
            }
            assert!(
                aggregate_uppers(&sql, &on).contains(&"Limit"),
                "{sql}: {:?}",
                on.routes
            );
        }
    }
}

/// The one `upper` node of `run` directly over a `lower`.
fn one_stacked<'r>(name: &str, run: &'r Run, upper: &str, lower: &str) -> &'r Row {
    let uppers = stacked(run, upper, lower);
    let [one] = uppers.as_slice() else {
        panic!("{name}: not one {upper} over a {lower}: {:?}", run.routes)
    };
    one
}

/// The upper and the lower one of the two aggregates of `run`, on TiForth,
/// and the operators between them, the top one first.
fn two_aggregates<'r>(name: &str, run: &'r Run) -> (&'r Row, &'r Row, Vec<&'r str>) {
    let aggregates = run
        .routes
        .iter()
        .filter(|row| matches!(row.operator.as_str(), "HashAgg" | "StreamAgg"));
    let aggregates: Vec<_> = aggregates.collect();
    assert_eq!(aggregates.len(), 2, "{name}: {:?}", run.routes);
    for upper in aggregates {
        assert_eq!(upper.engine, "tiforth", "{name}: {:?}", run.routes);
        let (mut at, mut between) = (upper, vec![]);
        while let [child] = at.children.as_slice() {
            at = receipt(run, child);
            if matches!(at.operator.as_str(), "HashAgg" | "StreamAgg") {
                return (upper, at, between);
            }
            between.push(at.operator.as_str());
        }
    }
    panic!("{name}: no aggregate over another one: {:?}", run.routes)
}

/// The two aggregates of `run`, over each other in one segment: the
/// operators between them, and the tasks each reads its input on.
fn chained_aggregates<'r>(name: &str, run: &'r Run) -> (Vec<&'r str>, [usize; 2]) {
    let (upper, lower, between) = two_aggregates(name, run);
    let root = |row: &'r Row| row.folded_into.as_deref().unwrap_or(&row.node);
    assert_eq!(root(upper), root(lower), "{name}: {:?}", run.routes);
    (between, [upper, lower].map(|row| run.tasks(row)))
}

/// An aggregate over the result of another one runs in its segment, whether
/// each is a HashAgg or a StreamAgg, with members between them or none.
#[test]
fn an_aggregate_over_another_runs_in_its_segment() {
    let fixture = Fixture::new();
    for (list, inner, rest, between) in [
        (
            "COUNT(v), MAX(m)",
            "v, MAX(w) + 1 AS m",
            "",
            &["Projection"][..],
        ),
        ("COUNT(m), MAX(m)", "MAX(w) AS m", "", &[]),
        (
            "COUNT(m), MAX(m)",
            "MAX(w) AS m",
            "WHERE m > 2",
            &["Selection"],
        ),
    ] {
        for upper in ["HASH_AGG", "STREAM_AGG"] {
            for lower in ["HASH_AGG", "STREAM_AGG"] {
                let sql = format!(
                    "SELECT /*+ {upper}() */ {list} FROM (SELECT /*+ {lower}() */ {inner} FROM {DERIVED} GROUP BY v) x {rest}"
                );
                let on = fixture.sql_parity(&sql);
                let (members, tasks) = chained_aggregates(&sql, &on);
                assert_eq!(members, between, "{sql}: {:?}", on.routes);
                assert_eq!(tasks, [1, 1], "{sql}: {:?}", on.events);
            }
        }
    }
}

/// What the upper aggregate reads is what the native one hands up: DECIMAL
/// results rounded, the default row over no row, each group's warning, and
/// the error of a member between them.
#[test]
fn an_aggregate_reads_the_result_of_another() {
    let mut fixture = Fixture::new();
    for workers in [(1, 1), (3, 3)] {
        fixture.hashagg_concurrency = workers;
        for (list, inner, group) in [
            // Three rows' average has no finite DECIMAL: the upper one reads
            // the four digits the native aggregate hands up.
            ("SUM(m * 3), MAX(m)", "w, AVG(v) AS m", "GROUP BY w"),
            // By a key of the lower one's result, NULL among them.
            ("m, COUNT(v)", "v, MAX(w) + 1 AS m", "GROUP BY v"),
            ("m, COUNT(v)", "v, MAX(w) AS m", "WHERE w > 200 GROUP BY v"),
            (
                "COUNT(v), MAX(m)",
                "v, MAX(w) AS m",
                "WHERE w > 200 GROUP BY v",
            ),
            // A warning for each group.
            ("COUNT(v), COUNT(m)", "v, MAX(w) / 0 AS m", "GROUP BY v"),
            // Out of range over the result of the lower one, and below it.
            (
                "COUNT(v), MAX(m)",
                "v, MAX(v) * 900000000000000000 AS m",
                "GROUP BY v",
            ),
            (
                "COUNT(v), MAX(m)",
                "v, MAX(v * 850000000000000000) AS m",
                "GROUP BY v",
            ),
        ] {
            let by = if list.starts_with("m,") {
                "GROUP BY m"
            } else {
                ""
            };
            let sql = format!(
                "SELECT /*+ HASH_AGG() */ {list} FROM (SELECT /*+ HASH_AGG() */ {inner} FROM {DERIVED} {group}) x {by} ORDER BY 1, 2"
            );
            let on = fixture.sql_parity(&sql);
            let (_, tasks) = chained_aggregates(&sql, &on);
            // An input without a row runs on one task.
            let planned = if group.starts_with("WHERE") {
                1
            } else {
                workers.0
            };
            assert_eq!(tasks, [planned; 2], "{sql}: {:?}", on.events);
        }
    }
    // One default row is the upper one's one row.
    let sql = format!(
        "SELECT /*+ HASH_AGG() */ COUNT(m), MAX(n) FROM (SELECT /*+ HASH_AGG() */ MAX(w) AS m, COUNT(v) AS n FROM {DERIVED} WHERE w > 200) x"
    );
    fixture.hashagg_concurrency = (1, 1);
    let on = fixture.sql_parity(&sql);
    chained_aggregates(&sql, &on);
    assert_eq!(on.rows, ["0 0"], "{sql}");
}

/// A Limit between two aggregates counts the groups of the lower one, whose
/// tasks all stop once it has its rows.
#[test]
fn a_limit_between_two_aggregates_counts_groups() {
    let mut fixture = Fixture::new();
    for workers in [(1, 1), (3, 3)] {
        fixture.hashagg_concurrency = workers;
        for (limit, groups) in [("3", 3), ("1, 4", 4), ("100", 10), ("0", 0)] {
            // Which groups it passes on is open: their number is not.
            let sql = format!(
                "SELECT /*+ HASH_AGG() */ COUNT(a), COUNT(DISTINCT a) FROM (SELECT /*+ HASH_AGG() */ a, MAX(w) AS m FROM {DERIVED} GROUP BY a LIMIT {limit}) x"
            );
            for on in [false, true] {
                let run = fixture.run_sql(&sql, on);
                assert_eq!(run.error, None, "{sql}");
                assert_eq!(run.rows, [format!("{groups} {groups}")], "{sql}");
            }
        }
    }
}

/// The tasks that emit the result of the lower aggregate read it for the
/// upper one: other numbers of tasks keep them in two segments.
#[test]
fn aggregates_of_other_task_counts_record_their_cut() {
    let mut fixture = Fixture::new();
    let query = |list: &str, inner: &str, group: &str| {
        format!(
            "SELECT /*+ HASH_AGG() */ {list} FROM (SELECT /*+ HASH_AGG() */ {inner} FROM {DERIVED} {group}) x"
        )
    };
    let grouped = query("COUNT(v), MAX(m)", "v, MAX(w) AS m", "GROUP BY v");
    let one_row = query("COUNT(n), MAX(m)", "COUNT(v) AS n, MAX(w) AS m", "");
    for (workers, sql, cut) in [
        ((3, 3), &grouped, false),
        ((3, 2), &grouped, true),
        ((1, 3), &grouped, true),
        ((1, 1), &one_row, false),
        ((3, 3), &one_row, true),
    ] {
        fixture.hashagg_concurrency = workers;
        let on = fixture.sql_parity(sql);
        if cut {
            let (upper, _, _) = two_aggregates(sql, &on);
            two_segments(sql, &on, upper, "segment.chain_tasks");
        } else {
            chained_aggregates(sql, &on);
        }
    }
}

/// Three aggregates over one another are three stages of one segment.
#[test]
fn three_aggregates_run_as_one_segment() {
    let mut fixture = Fixture::new();
    let sql = format!(
        "SELECT /*+ HASH_AGG() */ n, COUNT(m) + 1 FROM (SELECT /*+ HASH_AGG() */ m, COUNT(v) AS n FROM (SELECT /*+ HASH_AGG() */ v, MAX(w) + 1 AS m FROM {DERIVED} GROUP BY v) x GROUP BY m) y GROUP BY n ORDER BY 1"
    );
    for workers in [(1, 1), (3, 3)] {
        fixture.hashagg_concurrency = workers;
        let on = fixture.sql_parity(&sql);
        let aggregates: Vec<_> = on
            .routes
            .iter()
            .filter(|row| row.operator == "HashAgg")
            .collect();
        assert_eq!(aggregates.len(), 3, "{sql}: {:?}", on.routes);
        let mut roots: Vec<_> = aggregates
            .iter()
            .map(|row| row.folded_into.as_deref().unwrap_or(&row.node))
            .collect();
        roots.dedup();
        assert_eq!(roots.len(), 1, "{sql}: {:?}", on.routes);
        for aggregate in aggregates {
            assert_eq!(on.tasks(aggregate), workers.0, "{sql}: {:?}", on.events);
        }
    }
}

/// A StreamAgg reads the members of its segment below it, with keys and
/// without: the rows, the warnings and the error are those of the native
/// operators.
#[test]
fn a_stream_agg_reads_its_segments_members() {
    let fixture = Fixture::new();
    for (list, source, rest, members) in [
        // Over a Selection that drops NULLs, or every row.
        (
            "COUNT(v), MAX(w)",
            DERIVED,
            "WHERE w > 2",
            &["Selection"][..],
        ),
        ("COUNT(v), MAX(w)", DERIVED, "WHERE w > 200", &["Selection"]),
        (
            "a, MAX(v)",
            DERIVED,
            "WHERE w > 2 GROUP BY a",
            &["Selection"],
        ),
        (
            "a, MAX(v)",
            DERIVED,
            "WHERE w > 200 GROUP BY a",
            &["Selection"],
        ),
        ("COUNT(v), MAX(w)", LIMITED, "", &["Limit"]),
        (
            "SUM(v), AVG(w)",
            LIMITED,
            "WHERE w > 2",
            &["Projection", "Selection", "Limit"],
        ),
        // Over NULL keys and arguments, sorted by the key.
        ("v, MAX(w * 2)", DERIVED, "GROUP BY v", &["Projection"]),
        ("GROUP_CONCAT(v * 2)", DERIVED, "", &["Projection"]),
        // A warning for each row, from both members.
        (
            "COUNT(v / 0), MAX(w)",
            DERIVED,
            "WHERE w / 0 IS NULL",
            &["Projection", "Selection"],
        ),
        // Out of range from v = 11, the last row.
        (
            "COUNT(v * 850000000000000000)",
            DERIVED,
            "",
            &["Projection"],
        ),
        (
            "a, MAX(v * 850000000000000000)",
            DERIVED,
            "GROUP BY a",
            &["Projection"],
        ),
        // It reads its input in order, on one task.
        (
            "COUNT(k), MAX(k)",
            "(SELECT @chain := v AS k FROM t) s",
            "",
            &["Projection"],
        ),
    ] {
        let sql = format!("SELECT /*+ STREAM_AGG() */ {list} FROM {source} {rest}");
        let on = fixture.sql_parity(&sql);
        assert_eq!(aggregate(&sql, &on).operator, "StreamAgg", "{sql}");
        assert_eq!(
            aggregate_members(&sql, &on),
            members,
            "{sql}: {:?}",
            on.routes
        );
    }
}

/// Members over a StreamAgg read its groups, as over a HashAgg.
#[test]
fn members_over_a_stream_agg_read_its_result() {
    let fixture = Fixture::new();
    for (list, rest, uppers, members) in [
        ("v, MAX(w) + 1", "GROUP BY v", &["Projection"][..], &[][..]),
        // The average is rounded first, and the arguments cast to DECIMAL.
        (
            "w, AVG(v) * 3, SUM(v) / 7",
            "WHERE a < 9 GROUP BY w",
            &["Projection"],
            &["Projection", "Selection"],
        ),
        ("AVG(v) * 11, AVG(w)", "", &["Projection"], &["Projection"]),
        // The default row over no row.
        (
            "IFNULL(MAX(w), -1), COUNT(*) + 1",
            "WHERE w > 200",
            &["Projection"],
            &["Selection"],
        ),
        (
            "v, MAX(w * 2) + 1",
            "GROUP BY v HAVING MAX(w * 2) > 6",
            &["Projection", "Selection"],
            &["Projection"],
        ),
        // A warning for each group.
        ("v, MAX(w) / 0 IS NULL", "GROUP BY v", &["Projection"], &[]),
        // Out of range for the last group, and over the one group, whose
        // argument's error is the statement's.
        (
            "a, MAX(v) * 850000000000000000",
            "GROUP BY a",
            &["Projection"],
            &[],
        ),
        (
            "COUNT(v), MAX(v * 850000000000000000) * 900000000000000000",
            "",
            &["Projection"],
            &["Projection"],
        ),
    ] {
        let sql = format!("SELECT /*+ STREAM_AGG() */ {list} FROM {DERIVED} {rest}");
        let on = fixture.sql_parity(&sql);
        assert_eq!(aggregate(&sql, &on).operator, "StreamAgg", "{sql}");
        assert_eq!(
            aggregate_uppers(&sql, &on),
            uppers,
            "{sql}: {:?}",
            on.routes
        );
        assert_eq!(
            aggregate_members(&sql, &on),
            members,
            "{sql}: {:?}",
            on.routes
        );
    }
}

/// A StreamAgg reads no more once a Limit above it has its rows, as the
/// native one.
#[test]
fn a_limit_over_a_stream_agg_stops_it() {
    let fixture = Fixture::new();
    // Out of range for the last row, in the third child chunk.
    let query = |limit| {
        format!(
            "SELECT /*+ STREAM_AGG() */ a, MAX(v * 850000000000000000) FROM {DERIVED} GROUP BY a LIMIT {limit}"
        )
    };
    for (limit, rows) in [("3", 3), ("2, 5", 5)] {
        let sql = query(limit);
        let on = fixture.sql_parity(&sql);
        assert_eq!((&on.error, on.rows.len()), (&None, rows), "{sql}");
        let uppers = aggregate_uppers(&sql, &on);
        assert!(uppers.contains(&"Limit"), "{sql}: {:?}", on.routes);
        let members = aggregate_members(&sql, &on);
        assert_eq!(members, ["Projection"], "{sql}: {:?}", on.routes);
    }
    // The chunk that ends the last group it returns holds the failing row:
    // the LIMIT settles its error (docs/requirements.md, "Rows delivered
    // before an evaluation error").
    let sql = query("8");
    let on = fixture.run_sql(&sql, true);
    assert_eq!((&on.error, on.rows.len()), (&None, 8), "{sql}");
    let on = fixture.run_sql(&query("9"), true);
    let code = on.error.map(|(code, _)| code);
    assert_eq!((code, on.rows.len()), (Some(1690), 8));
}

/// A StreamAgg reads its input in order: a Projection of several tasks below
/// it, or above it, keeps them in a segment of its own.
#[test]
fn a_stream_agg_and_several_tasks_record_their_cut() {
    let mut fixture = Fixture::new();
    fixture.projection_concurrency = 3.0;
    let sql = format!("SELECT /*+ STREAM_AGG() */ a, MAX(v * 2) + 1 FROM {DERIVED} GROUP BY a");
    let on = fixture.sql_parity(&sql);
    for (upper, lower) in [("StreamAgg", "Projection"), ("Projection", "StreamAgg")] {
        let node = one_stacked(&sql, &on, upper, lower);
        two_segments(&sql, &on, node, "segment.chain_tasks");
        let projection = match upper {
            "Projection" => node,
            _ => receipt(&on, &node.children[0]),
        };
        assert_eq!(on.tasks(projection), 3, "{sql}: {:?}", on.events);
    }
    // The Projection over one row runs one task anyway.
    let sql = format!("SELECT /*+ STREAM_AGG() */ COUNT(v), MAX(v * 2) + 1 FROM {DERIVED}");
    let on = fixture.sql_parity(&sql);
    two_segments(&sql, &on, aggregate(&sql, &on), "segment.chain_tasks");
    let uppers = aggregate_uppers(&sql, &on);
    assert_eq!(uppers, ["Projection"], "{sql}: {:?}", on.routes);
}

/// The native StreamAgg reads on until its chunk of groups is full. What it
/// then evaluated below a Selection that needs no more, and what a member
/// above it assigned meanwhile, is the statement's.
#[test]
fn a_session_effect_around_a_stream_agg_records_its_cut() {
    let fixture = Fixture::new();
    // The rows of the third chunk read what the groups of the first assigned.
    let sql = "SELECT /*+ STREAM_AGG() */ a, COUNT(p), @chain := MAX(v) FROM (SELECT a, v, @chain AS p FROM (SELECT a, v FROM t ORDER BY a LIMIT 10) o) s GROUP BY a";
    let on = fixture.sql_parity(sql);
    let upper = one_stacked(sql, &on, "Projection", "StreamAgg");
    two_segments(sql, &on, upper, "segment.chain_session");
    let mut counts = on.rows.iter().map(|row| row.split(' ').nth(1));
    assert!(
        counts.any(|count| count == Some("1")),
        "{:?}: {:?}",
        on.rows,
        on.routes
    );
    // The Limit has its row in the first chunk, the StreamAgg its groups in
    // the second.
    let sql = "SELECT /*+ STREAM_AGG() */ a, MAX(k) FROM (SELECT a, @chain := v AS k FROM (SELECT a, v FROM t ORDER BY a LIMIT 10) i) s GROUP BY a HAVING MAX(k) > 1 LIMIT 1";
    let on = fixture.sql_parity(sql);
    let upper = one_stacked(sql, &on, "Selection", "StreamAgg");
    two_segments(sql, &on, upper, "segment.chain_session");
    let members = aggregate_members(sql, &on);
    assert_eq!(members, ["Projection"], "{:?}", on.routes);
}

/// A comparison is a BOOLEAN in TiForth and a BIGINT in the plan: a HashAgg
/// over one reads the plan's type, from a segment of its own.
#[test]
fn a_hash_agg_over_a_comparison_records_its_cut() {
    let sql = format!(
        "SELECT /*+ HASH_AGG() */ w > 3, COUNT(DISTINCT v + 1) FROM {DERIVED} GROUP BY w > 3 ORDER BY 1"
    );
    let on = Fixture::new().sql_parity(&sql);
    two_segments(&sql, &on, aggregate(&sql, &on), "segment.chain_declaration");
}

/// Projections whose native executors run workers: one segment of as many
/// tasks, its rows, warnings and error those of the native operators. Those
/// run without workers here: native ones lose warnings now and then.
#[test]
fn chains_run_several_tasks() {
    let serial = Fixture::new();
    let mut fixture = Fixture::new();
    fixture.projection_concurrency = 3.0;
    // `/` casts its integers to DECIMAL.
    for (lower, filter, upper) in [
        ("x + 1, y * 2", "x > 3", "x + y, x"),
        ("x, IF(x / y IS NULL, y, x)", "x > 0", "x / 0, y"),
    ] {
        for (name, layers) in shapes(lower, filter, upper) {
            let off = serial.run_layers(&layers, Some(12.0), false);
            let on = fixture.run_layers(&layers, Some(12.0), true);
            agree(&name, &off, &on);
            let root = layers.len() - 1;
            one_segment(&name, &on, root);
            assert_eq!(on.tasks(layer(&on, root)), 3, "{name}: {:?}", on.events);
        }
    }
}

/// An input that ends with a page of fewer rows than were asked for has one
/// task, whatever the plan has. Every stage of its segment is made for that
/// one: an aggregate made for several hands up a part of its groups on each,
/// and a Shuffle's Sort a part of its rows. A full first page, or a second
/// one, runs the planned tasks, those of each stage named here among them.
#[test]
fn a_short_input_runs_every_stage_on_one_task() {
    let mut fixture = Fixture::new();
    fixture.projection_concurrency = 5.0;
    fixture.hashagg_concurrency = (5, 4);
    fixture.stream_agg_concurrency = 3;
    fixture.root_only = &["count", "max", "sum", "avg", "gt", "lt", "isnull"];
    let two = "(SELECT v, w FROM u WHERE a <= 2 UNION ALL SELECT v, w FROM u WHERE a > 2) s";
    for (source, planned) in [("u", false), ("t", true), (two, true)] {
        for (sql, stages) in [
            ("SELECT v + w, v FROM ?", &[][..]),
            ("SELECT /*+ HASH_AGG() */ v, COUNT(w) FROM ? GROUP BY v ORDER BY v", &["aggregate"]),
            ("SELECT /*+ HASH_AGG() */ v + 1, COUNT(w) * 2 FROM ? GROUP BY v HAVING MAX(w) > 0 ORDER BY 1", &["aggregate"]),
            ("SELECT /*+ HASH_AGG() */ v, COUNT(DISTINCT w) FROM ? GROUP BY v ORDER BY v DESC LIMIT 2", &["aggregate"]),
            ("SELECT /*+ HASH_AGG() */ COUNT(w), SUM(v) FROM ?", &["aggregate"]),
            ("SELECT /*+ HASH_AGG() */ c, COUNT(*) FROM (SELECT /*+ HASH_AGG() */ v, MAX(w) AS c FROM ? GROUP BY v) g GROUP BY c ORDER BY c", &["aggregate"]),
            ("SELECT /*+ STREAM_AGG() */ w, COUNT(v), MAX(v) FROM ? GROUP BY w ORDER BY MAX(v)", &["sort", "aggregate"]),
            ("SELECT v, w, ROW_NUMBER() OVER (PARTITION BY w ORDER BY v) AS r FROM ? ORDER BY v", &["sort", "window"]),
        ] {
            let sql = sql.replace('?', source);
            let on = fixture.sql_parity(&sql);
            assert!(!on.rows.is_empty(), "{sql}");
            let several = |event: &&String| {
                let (_, tasks) = event.rsplit_once("tasks=")?;
                Some(tasks.parse::<usize>().unwrap() > 1)
            };
            let several = on.events.iter().filter(|event| several(event) == Some(true));
            let several: Vec<_> = several.collect();
            assert_eq!(!several.is_empty(), planned, "{sql}: {:?}", on.events);
            for stage in stages.iter().filter(|_| planned) {
                let named = format!("TiForth BP {stage}=");
                assert!(
                    several.iter().any(|event| event.starts_with(&named)),
                    "{sql}: one task of {stage}: {:?}",
                    on.events
                );
            }
        }
    }
}

/// EXPLAIN ANALYZE shows the workers of the plan, as natively, for a segment
/// that ran on one task because its input had one short page.
#[test]
fn explain_analyze_shows_the_planned_concurrency_of_one_task() {
    let mut fixture = Fixture::new();
    fixture.projection_concurrency = 5.0;
    fixture.hashagg_concurrency = (3, 4);
    fixture.root_only = &["count"];
    for (sql, planned) in [
        ("SELECT v + w, v FROM u", &["Concurrency:5"][..]),
        (
            "SELECT /*+ HASH_AGG() */ v, COUNT(w) FROM u GROUP BY v",
            &["concurrency:3", "concurrency:4"],
        ),
    ] {
        let shown = |on| {
            let (lines, routes) = fixture.explain_analyze(sql, on);
            let taken = routes.iter().any(|row| row.engine == "tiforth");
            assert_eq!(taken, on, "{sql}: {routes:?}");
            let mut shown = Vec::new();
            for line in &lines {
                let parts = line[5].split([',', ' ', '{', '}']);
                let parts = parts.filter(|part| part.to_lowercase().starts_with("concurrency:"));
                shown.push(parts.map(str::to_owned).collect::<Vec<_>>());
            }
            shown
        };
        let native = shown(false);
        assert!(
            native.iter().any(|parts| parts == planned),
            "{sql}: {native:?}"
        );
        assert_eq!(shown(true), native, "{sql}");
    }
}

/// Several tasks still answer the first failing chunk's error, as Go's
/// workers do: the upper member's, in the second chunk, before the lower
/// one's in the third. The reference runs on one task, because this host's
/// parallel Projection answers whichever error reaches it first.
#[test]
fn several_tasks_answer_the_first_error() {
    let serial = Fixture::new();
    let mut fixture = Fixture::new();
    fixture.projection_concurrency = 3.0;
    let lower = "x, x * 800000000000000000";
    let upper = "(x + 1) * 1200000000000000000, y";
    let filter = "(x + 1) * 1200000000000000000 > 0";
    for (name, layers) in shapes(lower, filter, upper) {
        let off = serial.run_layers(&layers, Some(12.0), false);
        let on = fixture.run_layers(&layers, Some(12.0), true);
        assert!(on.error.is_some(), "{name}: no error");
        agree(&name, &off, &on);
        one_segment(&name, &on, layers.len() - 1);
    }
}

/// Projections whose one task runs alone for some pages, and then the planned
/// ones: the rows in order and the warnings are those of one task, and so is
/// the error, whichever of them meets it.
#[test]
fn tasks_that_take_over_answer_as_one() {
    let serial = Fixture::new();
    let mut fixture = Fixture::new();
    fixture.projection_concurrency = 3.0;
    let lower = "x, x * 800000000000000000";
    let upper = "(x + 1) * 1200000000000000000, y";
    let mut warned = false;
    for (layers, fails) in [
        ([P("x + 1, y"), P("x * 2, x + y")], false),
        // A warning in each chunk.
        ([P("x, y DIV (x - x)"), P("x + 1, y")], false),
        // The upper member's error in the second chunk, the lower one's in
        // the third.
        ([P(lower), P(upper)], true),
        ([P(lower), P("y, x")], true),
    ] {
        let off = serial.run_layers(&layers, Some(12.0), false);
        assert_eq!(off.error.is_some(), fails, "{layers:?}");
        warned |= !off.warnings.is_empty();
        for after in 0..=4 {
            let run = || fixture.run_layers(&layers, Some(12.0), true);
            let on = tiforth_sql_projection::overlap::several_after(after, run);
            let name = format!("{layers:?} after {after}");
            agree(&name, &off, &on);
            one_segment(&name, &on, 1);
            if !fails {
                // There are three chunks, and a read that ends them.
                let tasks = if after <= 3 { 3 } else { 1 };
                assert_eq!(on.tasks(layer(&on, 1)), tasks, "{name}: {:?}", on.events);
            }
        }
    }
    assert!(warned, "no case warns");
}

/// A LIMIT that has its rows in the first chunk, over a Projection of several
/// planned tasks, answers as over a native ProjectionExec without workers.
#[test]
fn a_limit_over_planned_tasks_answers_as_over_one() {
    let serial = Fixture::new();
    let mut fixture = Fixture::new();
    fixture.projection_concurrency = 3.0;
    let layers = [P("x + 1, y"), Limit(0, 2)];
    let off = serial.run_layers(&layers, Some(12.0), false);
    for after in [1, 2] {
        let run = || fixture.run_layers(&layers, Some(12.0), true);
        let on = tiforth_sql_projection::overlap::several_after(after, run);
        agree("limit", &off, &on);
    }
}

/// A Limit counts its rows in order, which several tasks do not keep: the
/// Projection below or above it keeps its tasks in a segment of its own.
#[test]
fn a_limit_and_several_tasks_record_their_cut() {
    let mut fixture = Fixture::new();
    fixture.projection_concurrency = 3.0;
    // Each Limit needs a row of the last child chunk.
    for (projection, layers) in [
        (0, vec![P("x + 1, y"), Limit(1, 11)]),
        (1, vec![Limit(1, 9), P("x + 1, y")]),
        (2, vec![S("x > 1"), Limit(0, 9), P("x + 1, y")]),
    ] {
        let on = fixture.parity("several tasks", &layers, Some(12.0));
        let top = layer(&on, layers.len() - 1);
        two_segments("several tasks", &on, top, "segment.chain_tasks");
        let tasks = on.tasks(layer(&on, projection));
        assert_eq!(tasks, 3, "layer {projection}: {:?}", on.events);
    }
    // A Projection that runs one task anyway loses nothing.
    for (list, rows) in [("x + 1, y", None), ("@chain := x, y", Some(12.0))] {
        let on = fixture.parity(list, &[Limit(1, 9), P(list)], rows);
        one_segment(list, &on, 1);
        assert_eq!(on.tasks(layer(&on, 1)), 1, "{list}: {:?}", on.events);
    }
    fixture.root_only = &["gt"];
    // This Limit has its rows before the last child chunk, and the
    // Projection's workers read ahead.
    let sql = "SELECT v, a < b FROM t WHERE a > 2 LIMIT 9";
    let [off, on] = [false, true].map(|on| fixture.run_sql(sql, on));
    agree(sql, &off, &on);
    let uppers = stacked(&on, "Projection", "Limit");
    assert_eq!(uppers.len(), 1, "{:?}", on.routes);
    two_segments(sql, &on, uppers[0], "segment.chain_tasks");
    assert_eq!(
        stacked(&on, "Limit", "Selection").len(),
        1,
        "{:?}",
        on.routes
    );
}

/// A Limit or a MaxOneRow reads a member that assigns a user variable for
/// each row it evaluates.
#[test]
fn a_session_effect_records_its_cut() {
    let fixture = Fixture::new();
    for layers in [
        vec![P("@chain := x, y"), Limit(1, 5)],
        vec![S("x = 4"), P("@chain := x, y"), One],
    ] {
        let on = fixture.parity("session", &layers, None);
        let top = layers.len() - 1;
        two_segments("session", &on, layer(&on, top), "segment.chain_session");
    }
}

/// A Selection and the members around it that read or write the session run
/// as one segment, and each member sees what the others assigned for the rows
/// Go gives it at once: `SelectionExec` hands up full chunks, of four rows
/// here, reading on over the source's three.
#[test]
fn a_selection_between_session_effects_hands_up_full_chunks() {
    let fixture = Fixture::new();
    for (layers, rows) in [
        // Nothing below the Selection sees the session.
        (
            vec![P("x + 1, y"), S("x > 9"), P("@chain := x, @chain")],
            &["10 10", "11 11", "12 12", "13 13"][..],
        ),
        // Nothing above it does.
        (
            vec![P("@chain := x, y"), S("x > 10")],
            &["11 <nil>", "12 12"],
        ),
        // 2 and 4, 6 and 8 fill the first chunk. The Selection reads the
        // third child chunk before it looks for another row.
        (
            vec![P("@chain := x, y"), S("x % 2 = 0"), P("x, @chain")],
            &["2 12", "4 12", "6 12", "8 12", "10 12", "12 12"],
        ),
        // 3, 4, 6 and 7 fill it, and 8 is in the same child chunk.
        (
            vec![P("@chain := x, y"), S("x > 2"), P("x, @chain")],
            &[
                "3 8", "4 8", "6 8", "7 8", "8 12", "9 12", "10 12", "11 12", "12 12",
            ],
        ),
        // The upper one also writes, after the whole chunk below is read.
        (
            vec![P("@chain := x, y"), S("x > 9"), P("@chain, @chain := y")],
            &["12 0", "0 <nil>", "0 12"],
        ),
        (
            // The lower one read the second child chunk before the upper wrote.
            vec![
                P("x, CAST(@chain AS SIGNED)"),
                S("x > 2"),
                P("@chain := x, y"),
            ],
            &[
                "3 <nil>", "4 <nil>", "6 <nil>", "7 <nil>", "8 <nil>", "9 7", "10 7", "11 7",
                "12 7",
            ],
        ),
    ] {
        let on = fixture.parity("session", &layers, None);
        assert_eq!(on.rows, rows, "{layers:?}");
        one_segment("session", &on, layers.len() - 1);
    }
}

/// A Limit asks a Selection that hands up full chunks for the rows it still
/// needs. That one stops within the child chunk where it has them; when the
/// last row of a child chunk is the last it needs, it has read the next one.
#[test]
fn a_limit_asks_a_selection_for_the_rows_it_needs() {
    let fixture = Fixture::new();
    let member = |list| vec![P("@chain := x, y"), S(list), P("x, @chain")];
    for (filter, limit, rows) in [
        ("x % 2 = 0", 1, &["2 4"][..]),
        ("x % 2 = 0", 2, &["2 8", "4 8"]),
        ("x % 2 = 0", 3, &["2 8", "4 8", "6 8"]),
        // Four rows, a full chunk, and then one.
        ("x > 2", 5, &["3 8", "4 8", "6 8", "7 8", "8 12"]),
    ] {
        let mut layers = member(filter);
        layers.push(Limit(0, limit));
        let on = fixture.parity("session", &layers, None);
        assert_eq!(on.rows, rows, "{layers:?}");
        two_segments("session", &on, layer(&on, 3), "segment.chain_session");
    }
}

/// Conditions that read or write a user variable: the native SelectionExec
/// then hands up one row for each Next, so what is above it alternates with
/// it row by row, and a Limit or a MaxOneRow stops it at its last row.
#[test]
fn a_selection_reads_and_writes_user_variables() {
    let fixture = Fixture::new();
    for (layers, rows, last) in [
        (
            vec![S("(@chain := x) > 8"), P("x, @chain")],
            &["9 9", "10 10", "11 11", "12 12"][..],
            "12",
        ),
        (
            vec![P("@chain := x, y"), S("x = @chain")],
            &["4 4", "8 8", "12 12"],
            "12",
        ),
        (
            vec![S("(@chain := x) > 1"), P("x, @chain"), Limit(1, 2)],
            &["3 3", "4 4"],
            "4",
        ),
        // The Limit has its rows within a child chunk.
        (
            vec![S("(@chain := x) > 0"), Limit(0, 2)],
            &["1 1", "2 <nil>"],
            "2",
        ),
        (vec![S("(@chain := x) = 12"), One], &["12 12"], "12"),
        // The upper Selection fills its chunk from single rows.
        (
            vec![S("(@chain := x) > 2"), S("y >= 0"), P("x, @chain")],
            &["3 8", "4 8", "6 8", "7 8", "8 12", "9 12", "10 12", "12 12"],
            "12",
        ),
    ] {
        let on = fixture.parity("session", &layers, None);
        assert_eq!(on.rows, rows, "{layers:?}");
        assert_eq!(on.chain.as_deref(), Some(last), "{layers:?}");
        one_segment("session", &on, layers.len() - 1);
    }
    // The upper Selection has its rows with one of the lower one's, and reads
    // the next: the Limit over it is not a member.
    let layers = [S("(@chain := x) > 1"), S("y > 2"), Limit(0, 3)];
    let on = fixture.parity("session", &layers, None);
    assert_eq!(on.rows, ["3 3", "4 4", "7 7"]);
    assert_eq!(on.chain.as_deref(), Some("8"));
    two_segments("session", &on, layer(&on, 2), "segment.chain_session");
}

/// Conditions whose session effects Go's `Vectorizable` allows run one after
/// another over each child chunk.
#[test]
fn a_selection_keeps_the_last_insert_id() {
    let fixture = Fixture::new();
    for (layers, rows) in [
        (
            vec![S("LAST_INSERT_ID(x) > 10")],
            &["11 <nil>", "12 12"][..],
        ),
        (
            vec![S("LAST_INSERT_ID(x) > 2"), P("LAST_INSERT_ID(x + 1), y")],
            &[
                "4 3", "5 4", "7 0", "8 7", "9 8", "10 9", "11 0", "12 <nil>", "13 12",
            ],
        ),
    ] {
        let on = fixture.parity("session", &layers, None);
        assert_eq!(on.rows, rows, "{layers:?}");
        one_segment("session", &on, layers.len() - 1);
    }
}

/// A user variable of each type an assignment keeps.
#[test]
fn user_variables_keep_every_type() {
    let fixture = Fixture::new();
    for list in [
        "@chain := CONCAT(x, 'é'), CONCAT(@chain, y)",
        "@chain := x / 7, @chain",
        "@chain := x + 0.5e0, @chain",
        "@chain := CAST(x AS UNSIGNED), @chain",
        "@chain := CAST(x - 9 AS UNSIGNED), @chain",
        "@chain := x > 3, @chain",
        "@chain := NULL, @chain",
        "@chain := CAST('2020-01-31 01:02:03.5' AS DATETIME(1)), @chain",
        "@other := @chain, @chain := x * 1.50",
    ] {
        let on = fixture.parity("session", &[P(list)], None);
        assert_eq!(on.error, None, "{list}");
        one_segment(list, &on, 0);
    }
}

struct NoSavedState;

impl tidb_memory::RecordMemState for NoSavedState {
    fn load(&self) -> Result<Option<tidb_memory::RuntimeMemStateV1>, String> {
        Ok(None)
    }

    fn store(&self, _: &tidb_memory::RuntimeMemStateV1) -> Result<(), String> {
        Ok(())
    }
}

/// Statements under the process memory arbitrator, at limits from too small
/// to large enough: each runs in TiForth, and answers native's rows or ends
/// with the arbitrator's error, without a panic, and holds nothing after it.
#[test]
fn an_arbitrated_statement_answers_its_rows_or_the_arbitrators_error() {
    let mut fixture = Fixture::new();
    // IF stays above the reader. In each page it takes half of the rows from
    // `s` and half from the constant, so TiForth writes every one of its 32
    // columns: they are larger than all the statement reads.
    fixture.root_only = &["if"];
    let texts = (0..24).map(|i| format!("({}, '{}')", i % 6, "x".repeat(1000 + i)));
    let pairs = (0..1024).map(|i| format!("({i}, {})", i * 7 % 1024));
    for (create, values) in [
        (
            "CREATE TABLE texts (a BIGINT, s VARCHAR(1024))",
            texts.collect::<Vec<_>>(),
        ),
        (
            "CREATE TABLE pairs (id BIGINT NOT NULL PRIMARY KEY CLUSTERED, k BIGINT)",
            pairs.collect(),
        ),
    ] {
        crate::run_create_table_on(create, &mut fixture.catalog).unwrap();
        let table = create.split(' ').nth(2).unwrap();
        let insert = format!("INSERT INTO {table} VALUES {}", values.join(","));
        let ctx = fixture.ctx(false);
        crate::tiforth_test_store::run_insert_on(&insert, &mut fixture.catalog, &ctx).unwrap();
    }

    // Three child chunks, of eight rows each.
    let source = [0, 1, 2]
        .map(|a| format!("SELECT a, s FROM texts WHERE a IN ({a}, {a} + 3)"))
        .join(" UNION ALL ");
    let list = |column: &dyn Fn(String) -> String| {
        (0..32)
            .map(|i| column(format!("IF(a < 3, s, '{i}')")))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let long = list(&|text| text);
    let largest = list(&|text| format!("MAX({text})"));
    let grouped = |hint: &str| {
        format!("SELECT /*+ {hint}() */ a, {largest}, COUNT(s) FROM ({source}) x GROUP BY a")
    };
    let joined = "SELECT /*+ HASH_JOIN(l, r) */ * FROM pairs l JOIN pairs r ON l.k = r.k";
    // It reads its rows in the order of the key.
    let window = "SELECT id, JSON_ARRAYAGG(k) OVER (ORDER BY id ROWS BETWEEN 63 PRECEDING AND CURRENT ROW) AS j FROM pairs";
    for (operator, workers, v2, sql) in [
        (
            "Projection",
            1,
            false,
            format!("SELECT a, {long} FROM ({source}) x"),
        ),
        ("HashAgg", 1, false, grouped("HASH_AGG")),
        ("HashAgg", 3, false, grouped("HASH_AGG")),
        ("StreamAgg", 1, false, grouped("STREAM_AGG")),
        ("HashJoin", 1, false, joined.to_owned()),
        ("HashJoin", 3, false, joined.to_owned()),
        ("HashJoin", 1, true, joined.to_owned()),
        ("HashJoin", 3, true, joined.to_owned()),
        ("Window", 1, false, window.to_owned()),
    ] {
        fixture.hashagg_concurrency = (workers, workers);
        fixture.hash_join = (workers, v2);
        let sorted = |mut run: Run| {
            run.rows.sort();
            run
        };
        let native = sorted(fixture.run_sql(&sql, false));
        assert_eq!(native.error, None, "{sql}");
        // How many limits ended the statement, and at how many of them a
        // TiForth allocation had asked for the memory.
        let (mut ended, mut refused) = (0, 0);
        for bits in 13..=26 {
            let name = format!("{operator}, {workers} workers, v2 {v2}, limit 1 << {bits}");
            let arbitrator =
                tidb_memory::MemArbitrator::new(1 << bits, 4, 3, 0, Box::new(NoSavedState));
            assert!(arbitrator.auto_run(
                tidb_memory::MemArbitratorActions::default(),
                tidb_memory::DEF_AWAIT_FREE_POOL_ALLOC_ALIGN_SIZE,
                4,
                tidb_memory::DEF_TASK_TICK_DUR,
            ));
            arbitrator.set_work_mode(tidb_memory::ArbitratorWorkMode::Standard);
            let memory = crate::SessionMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 48)
                .with_mem_arbitrator(Arc::clone(&arbitrator))
                .statement()
                .with_tiforth_enabled(true);
            let ctx = fixture.ctx_with(memory.clone());
            let run = sorted(fixture.run(fixture.plan(&sql, &ctx), &ctx));
            assert!(arbitrator.stop());
            let mut nodes = run.routes.iter().filter(|row| row.operator == operator);
            assert!(
                nodes.any(|row| row.engine == "tiforth"),
                "{name}: {:?}",
                run.routes
            );
            match &run.error {
                None => assert!(run.rows == native.rows, "{name}: other rows"),
                Some((code, message)) => {
                    assert_eq!(*code, 8180, "{name}: {message}");
                    assert!(message.contains("out-of-quota"), "{name}: {message}");
                    ended += 1;
                }
            }
            // Each task may have asked when the statement ends.
            let refusals = tidb_tiforth_statement::host_parity_take_refusals(&memory);
            refused += usize::from(!refusals.is_empty());
            assert_eq!(memory.stmt_tracker().bytes_consumed(), 0, "{name}");
            if bits == 26 {
                assert_eq!(run.error, None, "{name}");
            }
        }
        assert!(ended > 0, "{operator}: no limit ended it");
        if matches!(operator, "Projection" | "HashAgg") && workers == 1 {
            assert!(
                refused > 0,
                "{operator}: ended {ended} times, never in TiForth"
            );
        }
    }
}

/// Below an Apply's inner side, opened for each outer row, whose value the
/// chain's members read, below or above its aggregate or without one. The
/// aggregate groups by the value they join on: one group.
#[test]
fn a_chain_reopens_for_each_outer_row() {
    for (sql, operator, below) in [
        (
            "SELECT a, (SELECT /*+ NO_DECORRELATE() */ x.y + t.a FROM (SELECT v AS y FROM u WHERE u.b = t.b ORDER BY w LIMIT 2) x WHERE x.y > t.a * 3 LIMIT 1) AS r FROM t WHERE a <= 3",
            "Projection",
            "Limit",
        ),
        (
            "SELECT a, (SELECT /*+ NO_DECORRELATE() HASH_AGG() */ MAX(x.y + t.a) FROM (SELECT v AS y, b AS g FROM u WHERE u.b = t.b ORDER BY w LIMIT 2) x GROUP BY x.g LIMIT 1) AS r FROM t WHERE a <= 3",
            "HashAgg",
            "Projection",
        ),
        (
            "SELECT a, (SELECT /*+ NO_DECORRELATE() HASH_AGG() */ MAX(x.y) + t.a FROM (SELECT v AS y, b AS g FROM u WHERE u.b = t.b ORDER BY w LIMIT 2) x GROUP BY x.g LIMIT 1) AS r FROM t WHERE a <= 3",
            "Limit",
            "HashAgg",
        ),
        (
            "SELECT a, (SELECT /*+ NO_DECORRELATE() STREAM_AGG() */ SUM(x.y + t.a) FROM (SELECT v AS y FROM u WHERE u.b = t.b ORDER BY w LIMIT 2) x) AS r FROM t WHERE a <= 3",
            "StreamAgg",
            "Projection",
        ),
        (
            "SELECT a, (SELECT /*+ NO_DECORRELATE() */ z.s + t.a FROM (SELECT /*+ STREAM_AGG() */ COUNT(x.y) AS s FROM (SELECT v AS y FROM u WHERE u.b = t.b ORDER BY w LIMIT 2) x) z) AS r FROM t WHERE a <= 3",
            "Projection",
            "StreamAgg",
        ),
        (
            "SELECT a, (SELECT /*+ NO_DECORRELATE() HASH_AGG() */ COUNT(z.m + t.a) FROM (SELECT /*+ HASH_AGG() */ x.g, MAX(x.y) AS m FROM (SELECT v AS y, w AS g FROM u WHERE u.b = t.b ORDER BY w LIMIT 2) x GROUP BY x.g) z) AS r FROM t WHERE a <= 3",
            "Projection",
            "HashAgg",
        ),
    ] {
        let on = Fixture::new().sql_parity(sql);
        let uppers = stacked(&on, operator, below);
        assert!(!uppers.is_empty(), "no {operator} over a {below}: {:?}", on.routes);
        for upper in uppers {
            folded(sql, &on, upper);
        }
    }
}

/// A Projection below an Apply that reads the outer row runs as many tasks
/// as the native ProjectionExec has workers, at each open, with that row's
/// value: the rows in order (GROUP_CONCAT joins them as they come), the
/// warnings and the first error in input order are native's.
#[test]
fn a_correlated_projection_runs_several_tasks() {
    let mut fixture = Fixture::new();
    fixture.projection_concurrency = 3.0;
    for (value, opens) in [
        ("s.v * t.a + s.w", 3),
        // A warning for each row whose `w` is 0.
        ("IF(s.v * t.a / s.w IS NULL, t.a * 100, s.v * t.a)", 3),
        // `v` = 7, in the second chunk, overflows for `a` = 2.
        ("s.v * t.a * 700000000000000000", 2),
    ] {
        let sql = format!(
            "SELECT a, (SELECT /*+ NO_DECORRELATE() STREAM_AGG() */ GROUP_CONCAT({value}) FROM ({SOURCE}) s) AS r FROM t WHERE a <= 3"
        );
        let on = fixture.sql_parity(&sql);
        assert_eq!(on.error.is_some(), opens < 3, "{sql}: {:?}", on.error);
        let by_zero = on.warnings.iter().any(|(code, _)| *code == 1365);
        assert_eq!(by_zero, value.contains('/'), "{sql}: {:?}", on.warnings);
        if on.error.is_none() {
            let joined: std::collections::BTreeSet<_> = on.rows.iter().collect();
            assert_eq!(joined.len(), 3, "{sql}: {:?}", on.rows);
        }
        let several: Vec<_> = on
            .routes
            .iter()
            .filter(|row| row.operator == "Projection" && on.tasks(row) > 1)
            .collect();
        let [projection] = several.as_slice() else {
            panic!("{sql}: {:?}", on.routes)
        };
        assert_eq!(projection.engine, "tiforth", "{sql}: {:?}", on.routes);
        let tasks = format!("={} tasks=3", projection.node);
        let opened = on.events.iter().filter(|event| event.ends_with(&tasks));
        assert_eq!(opened.count(), opens, "{sql}: {:?}", on.events);
    }
}

/// A prepared statement whose chain reads a parameter, executed with two
/// values: each execution's rows are those of the run with the switch off.
#[test]
fn a_chain_reads_each_executions_parameter() {
    // An off node runs none of it on TiForth.
    if !tidb_expr::plans_tiforth_calls() {
        return;
    }
    for (sql, operator, below) in [
        ("SELECT v + ? AS x FROM t ORDER BY b * 2", "Projection", "Projection"),
        (
            "SELECT /*+ HASH_AGG() */ COUNT(w), MAX(v + ?) FROM (SELECT v, w FROM t ORDER BY a LIMIT 10) s",
            "HashAgg",
            "Projection",
        ),
        (
            "SELECT /*+ HASH_AGG() */ COUNT(w), MAX(v) + ? FROM (SELECT v, w FROM t ORDER BY a LIMIT 10) s",
            "Projection",
            "HashAgg",
        ),
    ] {
        // Every task reads it.
        for hashagg_concurrency in [(1, 1), (3, 2)] {
            let mut fixture = Fixture::new();
            fixture.hashagg_concurrency = hashagg_concurrency;
            fixture.projection_concurrency = hashagg_concurrency.0 as f64;
            each_executions_parameter(&fixture, sql, [2, 40], operator, below);
        }
    }
    for (sql, operator, below) in [
        (
            "SELECT /*+ STREAM_AGG() */ COUNT(w), MAX(v + ?) FROM (SELECT v, w FROM t ORDER BY a LIMIT 10) s",
            "StreamAgg",
            "Projection",
        ),
        (
            "SELECT /*+ STREAM_AGG() */ COUNT(w), MAX(v) + ? FROM (SELECT v, w FROM t ORDER BY a LIMIT 10) s",
            "Projection",
            "StreamAgg",
        ),
    ] {
        each_executions_parameter(&Fixture::new(), sql, [2, 40], operator, below);
    }
}

/// A prepared filter over no table: the planner evaluates it for each
/// execution, and one value drops the row of the dual table, which has no
/// columns.
#[test]
fn a_prepared_filter_over_the_dual_table_runs() {
    let sql = "SELECT 1 WHERE ? > 0";
    let run = |on| executions(&Fixture::new(), sql, [(1, 4), (0, 4)], on);
    for ((rows, ..), expected) in run(true).into_iter().zip(run(false)) {
        assert!(rows.is_ok(), "{rows:?}");
        assert_eq!(rows, expected.0);
    }
}

/// The rows or the error of an execution, its receipts and close records.
type Execution = (
    Result<Vec<Vec<Datum>>, String>,
    Vec<Row>,
    Vec<tiforth_routes::Closed>,
);

/// `sql`, prepared once with the switch `on`, executed with each parameter
/// and `tidb_max_chunk_size`.
fn executions<const N: usize>(
    fixture: &Fixture,
    sql: &str,
    runs: [(i64, usize); N],
    on: bool,
) -> [Execution; N] {
    let session = crate::SessionMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 46)
        .with_tmp_storage_on_oom(false);
    let statement = |chunk| {
        fixture
            .ctx_with(session.statement())
            .with_executor_chunk_sizes(chunk, chunk)
            .with_tiforth_enabled(on)
    };
    let plan = crate::tiforth_test_store::Prepared::new(sql);
    runs.map(|(value, chunk)| {
        let ctx = statement(chunk);
        let execution = plan.bind(&[Datum::Int(value)], &fixture.catalog, &ctx);
        let ((result, routes), closes) = capture::closes(|| {
            capture::rows(|| {
                crate::tiforth_test_store::run_prepared(&execution, &fixture.catalog, &ctx)
                    .map(|meta| meta.1)
                    .map_err(|error| error.to_string())
            })
        });
        ctx.statement_memory().finish_statement();
        (result, routes, closes)
    })
}

/// A plan bound once names, in an overflow, the value of the execution that
/// failed: Go's `Constant.StringWithCtx` reads the statement's parameters.
#[test]
fn an_overflow_names_each_executions_parameter() {
    // An off node runs none of it on TiForth.
    if !tidb_expr::plans_tiforth_calls() {
        return;
    }
    let mut fixture = Fixture::new();
    fixture.root_only = &["plus"];
    for (sql, operator) in [
        ("SELECT v + ? FROM t", "Projection"),
        ("SELECT a FROM t WHERE v + ? > 0", "Selection"),
        (
            "SELECT /*+ HASH_JOIN(l, r) */ l.a FROM t l JOIN t r ON l.a = r.a AND l.v + r.v + ? > 0",
            "HashJoin",
        ),
        (
            "SELECT /*+ HASH_JOIN(l, r) */ l.a FROM t l LEFT JOIN t r ON l.a = r.a AND l.v + ? > 0",
            "HashJoin",
        ),
    ] {
        let values = [1, i64::MAX, i64::MAX - 1, 2];
        let runs = values.map(|value| (value, 4));
        let native = executions(&fixture, sql, runs, false);
        let cuts = tiforth_segments::EXECUTION_CUTS.get();
        let ran = executions(&fixture, sql, runs, true);
        assert_eq!(tiforth_segments::EXECUTION_CUTS.get() - cuts, 1, "{sql}");
        // A join of several tasks leaves its rows' order open.
        let sorted = |mut rows: Vec<Vec<Datum>>| {
            rows.sort_by_key(|row| format!("{row:?}"));
            rows
        };
        for ((value, (got, routes, _)), (expected, ..)) in values.iter().zip(ran).zip(native) {
            let [got, expected] = [got, expected].map(|rows| rows.map(sorted));
            assert_eq!(got, expected, "{sql}: {value}");
            let named = got.is_err_and(|error| error.contains(&format!("+ {value})")));
            assert_eq!(named, *value > 2, "{sql}: {value}: {expected:?}");
            assert!(
                routes
                    .iter()
                    .any(|row| row.operator == operator && row.engine == "tiforth"),
                "{sql}: {routes:?}"
            );
        }
    }
}

/// A cached plan hands up an aggregate's result in pages of the
/// `tidb_max_chunk_size` of each execution, not of the one it was built for.
#[test]
fn a_cached_aggregate_follows_the_chunk_size() {
    // An off node runs none of it on TiForth.
    if !tidb_expr::plans_tiforth_calls() {
        return;
    }
    let sql = "SELECT /*+ HASH_AGG() */ v, MAX(w + ?) FROM (SELECT v, w FROM t ORDER BY a LIMIT 10) s GROUP BY v";
    // Ten groups.
    let runs = [(1, 4), (1, 2), (1, 32)];
    let pages = [3, 5, 1];
    let sorted = |mut rows: Vec<Vec<Datum>>| {
        rows.sort_by_key(|row| format!("{row:?}"));
        rows
    };
    let fixture = Fixture::new();
    let off = executions(&fixture, sql, runs, false);
    let on = executions(&fixture, sql, runs, true);
    for (((rows, routes, closes), (expected, ..)), pages) in on.into_iter().zip(off).zip(pages) {
        assert_eq!(rows.map(sorted), expected.map(sorted));
        let [closed] = closes.as_slice() else {
            panic!("not one root: {closes:?} {routes:?}")
        };
        assert_eq!(closed.export_pages, pages, "{closed:?}");
    }
}

fn each_executions_parameter(
    fixture: &Fixture,
    sql: &str,
    values: [i64; 2],
    operator: &str,
    below: &str,
) {
    let execute = |on| executions(fixture, sql, values.map(|value| (value, 4)), on);
    let off = execute(false);
    for ((rows, routes, _), (expected, ..)) in execute(true).into_iter().zip(off) {
        assert!(rows.is_ok(), "{sql}: {rows:?}");
        assert_eq!(rows, expected);
        let on = Run {
            rows: vec![],
            warnings: vec![],
            error: None,
            routes,
            events: vec![],
            chain: None,
        };
        let uppers = stacked(&on, operator, below);
        assert!(
            !uppers.is_empty(),
            "no {operator} over a {below}: {:?}",
            on.routes
        );
        for upper in uppers {
            folded(sql, &on, upper);
        }
    }
}
