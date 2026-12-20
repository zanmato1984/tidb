//! Record the executor that actually opens. Builders may discard speculative
//! children, so none of their decisions are written until the Open call.
use super::*;
use serde_json::json;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::OnceLock;

struct Sink {
    file: Mutex<File>,
    include_unnamed: bool,
}

fn sink() -> Option<&'static Sink> {
    static SINK: OnceLock<Option<Sink>> = OnceLock::new();
    SINK.get_or_init(|| {
        let path = std::env::var_os("TIDB_TIFORTH_ROUTES")?;
        Some(Sink {
            file: Mutex::new(OpenOptions::new().create(true).append(true).open(path)
                .expect("open SQL executor route receipt")),
            include_unnamed: std::env::var("TIDB_TIFORTH_TRACE_ALL").as_deref() == Ok("on"),
        })
    }).as_ref()
}

pub(super) fn recording() -> bool {
    sink().is_some()
}

// Unit fixtures may build multiple unrelated queries with one StmtContext.
// Use a fresh identity per root build there. Workers and reopened inners
// inherit the identity. An explicit replay subject always takes precedence.
pub(super) struct Decisions(HashMap<i32, Decision>, Option<Arc<str>>);

impl Default for Decisions {
    fn default() -> Self {
        let label = sink()
            .filter(|output| output.include_unnamed)
            .map(|_| crate::StatementMemory::next_route_subject());
        Self(HashMap::new(), label)
    }
}

#[derive(Default)]
struct Decision {
    delegated: bool,
    reason: Option<&'static str>,
    folds: Vec<(i32, String)>,
}

impl Decisions {
    pub(super) fn worker(&self) -> Self {
        Self(HashMap::new(), self.1.clone())
    }

    pub(super) fn delegated(&mut self, owner: &PhysicalPlan, folded: &[&PhysicalPlan]) {
        if sink().is_some() {
            self.0.insert(owner.id(), Decision {
                delegated: true,
                reason: None,
                folds: folded.iter().map(|plan| (plan.id(), name(plan).to_owned())).collect(),
            });
        }
    }

    pub(super) fn native(&mut self, plan: &PhysicalPlan, reason: &'static str) {
        if sink().is_some() {
            self.0.insert(plan.id(), Decision { reason: Some(reason), ..Decision::default() });
        }
    }

    #[cfg(feature = "tiforth")]
    pub(super) fn eligibility(
        &mut self, plan: &PhysicalPlan, policy: RoutePolicy, edge: RouteEdge, ctx: &crate::StmtContext,
    ) {
        if sink().is_none() {
            return;
        }
        let route = match plan {
            PhysicalPlan::HashAgg(_) => Route::Count,
            PhysicalPlan::StreamAgg(_) => Route::StreamAgg,
            PhysicalPlan::Selection(_) => Route::Selection,
            PhysicalPlan::Projection(_) => Route::Projection,
            PhysicalPlan::Window(_) => Route::Window,
            PhysicalPlan::HashJoin(_) => Route::HashJoin,
            _ => return,
        };
        if !policy.enabled {
            self.native(plan, "R10");
        } else if !policy.allows(route) {
            self.native(plan, "R09");
        } else if !edge.admitted().contains(route) {
            self.native(plan, if edge.in_shuffle || edge.under_pool { "R12" }
                else if edge.reopen_cte { "R15" }
                else if edge.open == Open::Reopened { "R13" } else { "R11" });
        } else if !ctx.statement_memory().allows_tiforth_page_budget() {
            self.native(plan, "R16");
        }
    }

    pub(super) fn take(&mut self, plan: &PhysicalPlan, memory: &crate::StatementMemory, enabled: bool) -> Opens {
        if sink().is_none() { return Opens::default() }
        let Some(stmt) = memory.lifetime.route_statement().or(self.1.as_deref()) else {
            self.0.remove(&plan.id());
            return Opens::default();
        };
        let decision = self.0.remove(&plan.id()).unwrap_or_default();
        let lines = decision.lines(plan, stmt, enabled);
        Opens(Some(lines.into_boxed_str()))
    }
}

#[derive(Default)]
pub(super) struct Opens(Option<Box<str>>);

impl Opens {
    // The bound-expression probe allocates its own two executor IDs outside
    // the SQL planner. Keep them distinct from its input query's plan IDs.
    #[cfg(feature = "tiforth")]
    pub(super) fn decoded(memory: &crate::StatementMemory, projection: bool) -> Self {
        let Some(stmt) = memory.lifetime.route_statement().filter(|_| recording()) else {
            return Self::default();
        };
        let (id, operator, engine) = if projection {
            ("decoded/2", "Projection", "tiforth")
        } else {
            ("decoded/1", "MemTable", "host")
        };
        let row = json!({
            "host": "rust-tidb", "stmt": stmt, "plan_id": id, "operator": operator,
            "engine": engine, "switch": "on",
        });
        Self(Some(format!("{row}\n").into_boxed_str()))
    }

    pub(super) fn record(&self) {
        if let Some(lines) = &self.0 {
            sink().expect("initialized route sink").file.lock().unwrap()
                .write_all(lines.as_bytes()).expect("write executor routes");
        }
    }
}

// The plan variant is stable even for scans with a different EXPLAIN suffix.
fn name(plan: &PhysicalPlan) -> &str {
    use PhysicalPlan::*;
    match plan {
        Dml(dml) => dml.go_operator.as_str(),
        TableReader(_) => "TableReader",
        IndexReader(_) => "IndexReader",
        IndexLookUpReader(_) => "IndexLookUpReader",
        IndexMergeReader(_) => "IndexMergeReader",
        TableScan(_) => "TableScan",
        IndexScan(_) => "IndexScan",
        TableSample(_) => "TableSample",
        PointGet(_) => "PointGet",
        BatchPointGet(_) => "BatchPointGet",
        MemTable(_) => "MemTable",
        TableDual(_) => "TableDual",
        UnionScan(_) => "UnionScan",
        Show(_) => "Show",
        ShowDDLJobs(_) => "ShowDDLJobs",
        Lock(_) => "Lock",
        ShuffleReceiver(_) => "ShuffleReceiver",
        Sequence(_) => "Sequence",
        Apply(_) => "Apply",
        IndexJoin(_) => "IndexJoin",
        IndexHashJoin(_) => "IndexHashJoin",
        CTE(_) => "CTE",
        CTETable(_) => "CTETable",
        _ => plan.tp(),
    }
}

fn native_reason(plan: &PhysicalPlan) -> Option<&'static str> {
    use PhysicalPlan::*;
    Some(match plan {
        Projection(_) => "R18",
        Selection(_) => "R19",
        HashAgg(_) => "R31",
        StreamAgg(_) => "R37",
        HashJoin(_) => "R41",
        Shuffle(_) | Sort(_) | NominalSort(_) | Limit(_) | TopN(_) => "R44",
        Window(_) => "R45",
        TableReader(_) | IndexReader(_) | IndexLookUpReader(_) | IndexMergeReader(_)
        | TableScan(_) | IndexScan(_) | TableSample(_) | PointGet(_) | BatchPointGet(_)
        | MemTable(_) | TableDual(_) | UnionScan(_) | Show(_) | ShowDDLJobs(_) | Lock(_)
        | ShuffleReceiver(_) | Sequence(_) | Apply(_) | IndexJoin(_) | IndexHashJoin(_)
        | CTE(_) | CTETable(_) | Dml(_) => return None,
        _ => "R52",
    })
}

impl Decision {
    fn lines(&self, plan: &PhysicalPlan, stmt: &str, enabled: bool) -> String {
        let mut lines = String::new();
        let id = plan.id().to_string();
        let mut emit = |node: &str, operator: &str, engine: &str,
                        reason: Option<&str>, folded: bool| {
            let mut row = json!({
                "host":"rust-tidb", "stmt":stmt, "plan_id":node, "operator":operator,
                "engine":engine, "switch":if enabled { "on" } else { "off" },
            });
            if let Some(reason) = reason {
                row["reason"] = json!(if enabled { reason } else { "switch_off" });
            }
            if folded {
                row["folded_into"] = json!(id);
            }
            lines.push_str(&row.to_string());
            lines.push('\n');
        };
        if self.delegated {
            emit(&id, name(plan), "tiforth", None, false);
            for (fold, operator) in &self.folds {
                emit(&fold.to_string(), operator, "tiforth", None, true);
            }
        } else if let Some(reason) = self.reason.or_else(|| native_reason(plan)) {
            emit(&id, name(plan), "native", Some(reason), false);
        } else {
            emit(&id, name(plan), "host", None, false);
            // The host driver and its matching computation are distinct work.
            let join = match plan {
                PhysicalPlan::Apply(p) => Some(("R13", &p.hash_join.left_conditions,
                    &p.hash_join.right_conditions, &p.hash_join.other_conditions)),
                PhysicalPlan::IndexJoin(p) => Some(("R14", &p.left_conditions,
                    &p.right_conditions, &p.other_conditions)),
                PhysicalPlan::IndexHashJoin(p) => {
                    let j = &p.physical_index_join;
                    Some(("R14", &j.left_conditions, &j.right_conditions, &j.other_conditions))
                }
                _ => None,
            };
            if let Some((reason, left, right, other)) = join {
                emit(&format!("{id}/match"), name(plan), "native", Some(reason), false);
                for (side, filters) in [("left", left), ("right", right), ("other", other)] {
                    if !filters.is_empty() {
                        emit(&format!("{id}/{side}"), "Selection", "native", Some(reason), false);
                    }
                }
            }
            if matches!(plan, PhysicalPlan::UnionScan(p) if !p.conditions.is_empty()) {
                emit(&format!("{id}/conditions"), "Selection", "native", Some("R17"), false);
            }
        }
        lines
    }
}
