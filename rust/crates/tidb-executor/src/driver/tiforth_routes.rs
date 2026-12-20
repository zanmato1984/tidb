//! Record the executor that actually opens. Builders may discard speculative
//! children. Emit once per instance, after the first successful open.
use super::*;
use serde_json::json;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::OnceLock;

struct Sink {
    path: std::path::PathBuf,
    file: Mutex<Option<File>>,
    include_unnamed: bool,
}

impl Sink {
    fn append(&self, lines: &str) -> std::io::Result<()> {
        let mut file = self
            .file
            .lock()
            .map_err(|_| std::io::Error::other("poisoned route sink"))?;
        let output = match file.as_mut() {
            Some(output) => output,
            None => file.insert(
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&self.path)?,
            ),
        };
        output.write_all(lines.as_bytes())
    }
}

fn sink() -> Option<&'static Sink> {
    static SINK: OnceLock<Option<Sink>> = OnceLock::new();
    SINK.get_or_init(|| {
        Some(Sink {
            path: std::env::var_os("TIDB_TIFORTH_ROUTES")?.into(),
            file: Mutex::new(None),
            include_unnamed: std::env::var("TIDB_TIFORTH_TRACE_ALL").as_deref() == Ok("on"),
        })
    })
    .as_ref()
}

pub(super) fn recording() -> bool {
    sink().is_some()
}

// Unit fixtures may build multiple unrelated queries with one StmtContext.
// Use a fresh identity per root build there. Workers and reopened inners
// inherit the identity. An explicit replay subject always takes precedence.
pub(super) struct Decisions {
    plans: HashMap<i32, Decision>,
    label: Option<Arc<str>>,
    detached_index_child: bool,
}

impl Default for Decisions {
    fn default() -> Self {
        let label = sink()
            .filter(|output| output.include_unnamed)
            .map(|_| crate::StatementMemory::next_route_subject());
        Self {
            plans: HashMap::new(),
            label,
            detached_index_child: false,
        }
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
        Self {
            plans: HashMap::new(),
            label: self.label.clone(),
            detached_index_child: self.detached_index_child,
        }
    }

    pub(super) fn index_other(&self) -> Self {
        Self {
            detached_index_child: true,
            ..self.worker()
        }
    }

    pub(super) fn delegated(&mut self, owner: &PhysicalPlan, folded: &[&PhysicalPlan]) {
        if sink().is_some() {
            self.plans.insert(
                owner.id(),
                Decision {
                    delegated: true,
                    reason: None,
                    folds: folded
                        .iter()
                        .map(|plan| (plan.id(), name(plan).to_owned()))
                        .collect(),
                },
            );
        }
    }

    pub(super) fn native(&mut self, plan: &PhysicalPlan, reason: &'static str) {
        if sink().is_some() {
            self.plans.insert(
                plan.id(),
                Decision {
                    reason: Some(reason),
                    ..Decision::default()
                },
            );
        }
    }

    #[cfg(feature = "tiforth")]
    fn policy_reason(&self, enabled: bool) -> Option<&'static str> {
        if self.detached_index_child {
            Some("R54")
        } else if !enabled {
            Some("R10")
        } else {
            None
        }
    }

    #[cfg(feature = "tiforth")]
    pub(super) fn eligibility(
        &mut self,
        plan: &PhysicalPlan,
        policy: RoutePolicy,
        edge: RouteEdge,
        ctx: &crate::StmtContext,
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
        if let Some(reason) = self.policy_reason(policy.enabled) {
            self.native(plan, reason);
        } else if !policy.allows(route) {
            self.native(plan, "R09");
        } else if !edge.admitted().contains(route) {
            self.native(
                plan,
                if edge.in_shuffle || edge.under_pool {
                    "R12"
                } else if edge.reopen_cte {
                    "R15"
                } else if edge.open == Open::Reopened {
                    "R13"
                } else {
                    "R11"
                },
            );
        } else if !ctx.statement_memory().allows_tiforth_page_budget() {
            self.native(plan, "R16");
        }
    }

    pub(super) fn take(
        &mut self,
        plan: &PhysicalPlan,
        memory: &crate::StatementMemory,
        enabled: bool,
    ) -> Opens {
        if sink().is_none() {
            return Opens::default();
        }
        let Some(stmt) = memory.lifetime.route_statement().or(self.label.as_deref()) else {
            self.plans.remove(&plan.id());
            return Opens::default();
        };
        let decision = self.plans.remove(&plan.id()).unwrap_or_default();
        let lines = decision.lines(plan, stmt, enabled);
        Opens::new(lines)
    }
}

#[derive(Default)]
pub(super) struct Opens(Option<Box<Mutex<Option<String>>>>);

impl Opens {
    // Only a traced instance carries state. DML's open takes a shared reference.
    #[cfg(test)]
    pub(super) fn pending(&self) -> bool {
        self.0.as_ref().is_some_and(|p| p.lock().unwrap().is_some())
    }

    pub(super) fn new(lines: String) -> Self {
        Self(Some(Box::new(Mutex::new(Some(lines)))))
    }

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
            "engine": engine, "switch": if memory.tiforth_enabled() { "on" } else { "off" },
        });
        Self::new(format!("{row}\n"))
    }

    pub(super) fn record(&self) -> Result<(), crate::ExecError> {
        self.record_with(|lines| {
            sink()
                .ok_or_else(|| std::io::Error::other("missing route sink"))?
                .append(lines)
        })
    }

    fn record_with(
        &self,
        write: impl FnOnce(&str) -> std::io::Result<()>,
    ) -> Result<(), crate::ExecError> {
        let Some(pending) = &self.0 else {
            return Ok(());
        };
        let mut pending = pending
            .lock()
            .map_err(|_| crate::ExecError::internal("poisoned executor receipt"))?;
        if let Some(lines) = pending.as_deref() {
            write(lines).map_err(|e| {
                crate::ExecError::internal(format!("write SQL executor routes: {e}"))
            })?;
            *pending = None;
        }
        Ok(())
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
        let mut emit =
            |node: &str, operator: &str, engine: &str, reason: Option<&str>, folded: bool| {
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
                PhysicalPlan::Apply(p) => Some((
                    "R13",
                    &p.hash_join.left_conditions,
                    &p.hash_join.right_conditions,
                    &p.hash_join.other_conditions,
                )),
                PhysicalPlan::IndexJoin(p) => Some((
                    "R14",
                    &p.left_conditions,
                    &p.right_conditions,
                    &p.other_conditions,
                )),
                PhysicalPlan::IndexHashJoin(p) => {
                    let j = &p.physical_index_join;
                    Some((
                        "R14",
                        &j.left_conditions,
                        &j.right_conditions,
                        &j.other_conditions,
                    ))
                }
                _ => None,
            };
            if let Some((reason, left, right, other)) = join {
                emit(
                    &format!("{id}/match"),
                    name(plan),
                    "native",
                    Some(reason),
                    false,
                );
                for (side, filters) in [("left", left), ("right", right), ("other", other)] {
                    if !filters.is_empty() {
                        emit(
                            &format!("{id}/{side}"),
                            "Selection",
                            "native",
                            Some(reason),
                            false,
                        );
                    }
                }
            }
            if matches!(plan, PhysicalPlan::UnionScan(p) if !p.conditions.is_empty()) {
                emit(
                    &format!("{id}/conditions"),
                    "Selection",
                    "native",
                    Some("R17"),
                    false,
                );
            }
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "tiforth")]
    #[test]
    fn detached_index_children_keep_their_own_reason_in_workers() {
        let root = Decisions::default();
        let inner = root.index_other();
        assert_eq!(inner.policy_reason(false), Some("R54"));
        assert_eq!(inner.worker().policy_reason(false), Some("R54"));
        assert_eq!(root.worker().policy_reason(false), Some("R10"));
        assert_eq!(root.policy_reason(true), None);
    }

    #[test]
    fn a_failed_write_is_reported_and_reopen_does_not_duplicate_a_success() {
        let opens = Opens::new("route\n".into());
        let sink = Sink {
            path: ".".into(),
            file: Mutex::new(None),
            include_unnamed: false,
        };
        let error = opens.record_with(|lines| sink.append(lines)).unwrap_err();
        let crate::ExecError::Internal(message) = error else {
            panic!("unexpected route write error: {error:?}");
        };
        assert!(message.starts_with("write SQL executor routes: "));
        let mut bytes = Vec::new();
        for _ in 0..2 {
            opens
                .record_with(|lines| bytes.write_all(lines.as_bytes()))
                .unwrap();
        }
        assert_eq!(bytes, b"route\n");
    }
}
