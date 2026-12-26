//! Record the executor that actually opens. Builders may discard speculative
//! children. Emit once per instance, after the first successful open. A
//! TiForth route root also records each Close ([`Closes`]).
use super::*;
use serde_json::json;
use std::borrow::Cow;
#[cfg(feature = "tiforth")]
use std::cell::RefCell;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::OnceLock;

/// Which check sent an operator native: a stable dotted name from the list in
/// TiForth tests/host-parity/routes.md (`cause`), or `<operator>.catalog:<signature>`
/// for a call the TiForth catalog refused.
pub(super) type Cause = Cow<'static, str>;

#[cfg(feature = "tiforth")]
thread_local! {
    // The check that last declined on this thread (`decline`): its cause,
    // and its inventory reason when that differs from the operator's. A route
    // attempt clears it first (`forget`) and its builder takes it when the
    // operator goes native (`Decisions::native_declined`).
    static DECLINED: RefCell<Option<(Option<&'static str>, Cause)>> = const { RefCell::new(None) };
    // Set while a plan-time cut binds (`noted`).
    static CUTTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    // The refusal of the plan-time cut's last binding attempt, not reported yet.
    static FALLBACK: RefCell<Option<(&'static str, tidb_expr::tiforth_binding::Refusal)>> = const { RefCell::new(None) };
}

#[cfg(feature = "tiforth")]
/// Reports the binder's `refusal` of a delegation that stays native. A
/// plan-time cut can try an operator twice, in the open segment and alone:
/// only the refusal it ends with is reported ([`noted`]).
pub(super) fn report_fallback(stage: &'static str, refusal: tidb_expr::tiforth_binding::Refusal) {
    if CUTTING.get() {
        FALLBACK.set(Some((stage, refusal)));
    } else {
        super::tiforth_sql_projection::trace_fallback(stage, &refusal);
    }
}

#[cfg(feature = "tiforth")]
/// Whether a declining check notes its cause: when a receipt is recorded,
/// and always while a plan-time cut binds, which keeps the cause in the
/// plan for every execution's receipt (#refine:#189).
fn noting() -> bool {
    recording() || CUTTING.get()
}

#[cfg(feature = "tiforth")]
/// Runs `attempt`, a plan-time cut's binding attempt, noting every cause
/// whether or not a receipt is recorded: the attempt's result and the cause
/// it noted, if it declined at a check that notes one.
pub(super) fn noted<R>(attempt: impl FnOnce() -> R) -> (R, Option<(Option<&'static str>, Cause)>) {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            CUTTING.set(self.0);
        }
    }
    let _restore = Restore(CUTTING.replace(true));
    forget();
    let result = attempt();
    if let Some((stage, refusal)) = FALLBACK.take() {
        super::tiforth_sql_projection::trace_fallback(stage, &refusal);
    }
    (result, declined())
}

#[cfg(feature = "tiforth")]
/// Notes why a route binding declines; nothing when no receipt is recorded.
pub(super) fn note(cause: impl Into<Cause>) {
    if noting() {
        DECLINED.set(Some((None, cause.into())));
    }
}

#[cfg(feature = "tiforth")]
/// [`note`], for a check whose inventory reason is `reason`, not the
/// declining operator's own.
pub(super) fn note_as(reason: &'static str, cause: impl Into<Cause>) {
    if noting() {
        DECLINED.set(Some((Some(reason), cause.into())));
    }
}

#[cfg(feature = "tiforth")]
/// Notes `cause` and declines.
pub(super) fn decline<T>(cause: &'static str) -> Option<T> {
    note(cause);
    None
}

#[cfg(feature = "tiforth")]
/// Notes `cause` under `reason` ([`note_as`]) and declines.
pub(super) fn decline_as<T>(reason: &'static str, cause: &'static str) -> Option<T> {
    note_as(reason, cause);
    None
}

/// The inventory reason of the binder's `refusal`; `None` for one that no
/// plan leads to.
#[cfg(feature = "tiforth")]
fn refusal_reason(refusal: &tidb_expr::tiforth_binding::Refusal) -> Option<&'static str> {
    use tidb_expr::tiforth_binding::{PlanRule, Refusal};
    Some(match refusal {
        Refusal::ColumnSlot(..)
        | Refusal::ResultIncompatible(_)
        | Refusal::CallNotPlanned(
            _,
            PlanRule::Unplanned
            | PlanRule::CallOption
            | PlanRule::Arity
            | PlanRule::OperandContract
            | PlanRule::Statement,
        ) => return None,
        Refusal::FieldType(_) => "R24",
        Refusal::CallNotPlanned(..) | Refusal::CatalogRejected(..) => "R26",
        Refusal::DeferredConstant(_) | Refusal::LiteralType(_) | Refusal::LiteralValue(..) => "R27",
        Refusal::ExpressionVariant(_) => "R28",
        Refusal::Registry(_) => "R29",
    })
}

/// Notes the binder's `refusal` of a `stage` (`Projection` or `Selection`)
/// under the inventory reason of its kind, the operator in snake case:
/// `<operator>.catalog:<signature>` for a call the TiForth catalog refused,
/// else `<operator>.<refusal>[:<rule>]`.
///
/// # Errors
///
/// A refusal that no plan leads to is an internal error of the statement.
#[cfg(feature = "tiforth")]
pub(super) fn note_refusal(
    stage: &str,
    refusal: &tidb_expr::tiforth_binding::Refusal,
) -> Result<(), crate::ExecError> {
    let Some(reason) = refusal_reason(refusal) else {
        return Err(crate::ExecError::internal(format!(
            "TiForth {stage}: {refusal}"
        )));
    };
    if !noting() {
        return Ok(());
    }
    let operator = snake(stage);
    let cause = match (refusal.catalog_error(), refusal.rule()) {
        (Some(call), _) => format!("{operator}.catalog:{}", call.signature()),
        (None, Some(rule)) => format!(
            "{operator}.{}:{}",
            snake(refusal.reason()),
            snake(&format!("{rule:?}"))
        ),
        (None, None) => format!("{operator}.{}", snake(refusal.reason())),
    };
    note_as(reason, cause);
    Ok(())
}

/// `CamelCase` as `camel_case`.
#[cfg(feature = "tiforth")]
fn snake(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    for (i, c) in name.chars().enumerate() {
        if c.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(feature = "tiforth")]
/// Clears the noted cause before a route attempt.
pub(super) fn forget() {
    FALLBACK.set(None);
    DECLINED.take();
}

#[cfg(feature = "tiforth")]
/// Runs `build` (a child's build, with route attempts of its own) and keeps
/// the cause this operator noted before it.
pub(super) fn keep<R>(build: impl FnOnce() -> R) -> R {
    let noted = DECLINED.take();
    let built = build();
    DECLINED.set(noted);
    built
}

#[cfg(feature = "tiforth")]
fn declined() -> Option<(Option<&'static str>, Cause)> {
    DECLINED.take()
}

#[cfg(feature = "tiforth")]
/// Notes `cause` where a binding step declines (`None`, or an error it
/// turns into a decline).
pub(super) trait OrDecline<T>: Sized {
    fn or_decline(self, cause: &'static str) -> Option<T>;

    /// [`OrDecline::or_decline`] under `reason` ([`note_as`]).
    fn or_decline_as(self, reason: &'static str, cause: &'static str) -> Option<T>;
}

#[cfg(feature = "tiforth")]
impl<T> OrDecline<T> for Option<T> {
    fn or_decline(self, cause: &'static str) -> Option<T> {
        if self.is_none() {
            note(cause);
        }
        self
    }

    fn or_decline_as(self, reason: &'static str, cause: &'static str) -> Option<T> {
        if self.is_none() {
            note_as(reason, cause);
        }
        self
    }
}

#[cfg(feature = "tiforth")]
impl<T, E> OrDecline<T> for Result<T, E> {
    fn or_decline(self, cause: &'static str) -> Option<T> {
        self.ok().or_decline(cause)
    }

    fn or_decline_as(self, reason: &'static str, cause: &'static str) -> Option<T> {
        self.ok().or_decline_as(reason, cause)
    }
}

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
    #[cfg(test)]
    if crate::host_parity::observing() {
        return true;
    }
    sink().is_some() || capture::on()
}

// Unit fixtures may build multiple unrelated queries with one StmtContext.
// Use a fresh identity per root build there. Workers and reopened inners
// inherit the identity. An explicit replay subject always takes precedence.
pub(super) struct Decisions {
    plans: HashMap<i32, Decision>,
    label: Option<Arc<str>>,
    detached_index_child: bool,
    // Of a worker: the capture of the test that built its statement.
    #[cfg(any(test, feature = "test-util"))]
    captured: Option<capture::Rows>,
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
            #[cfg(any(test, feature = "test-util"))]
            captured: None,
        }
    }
}

#[derive(Default)]
struct Decision {
    delegated: bool,
    reason: Option<&'static str>,
    cause: Option<Cause>,
    // Each folded node's id, operator and children.
    folds: Vec<(i32, String, Vec<String>)>,
    // A delegated root's: why its segment did not chain onto the one
    // below it (#refine:#189 C1b, `tiforth_segments::CHAIN_CUTS`).
    segment_cut: Option<Cause>,
}

impl Decisions {
    /// Whether the nodes of this build are recorded.
    fn recording(&self) -> bool {
        #[cfg(any(test, feature = "test-util"))]
        if self.captured().is_some() {
            return true;
        }
        recording()
    }

    /// The capture of the test that builds this statement.
    #[cfg(any(test, feature = "test-util"))]
    fn captured(&self) -> Option<capture::Rows> {
        self.captured.clone().or_else(capture::current)
    }

    pub(super) fn worker(&self) -> Self {
        Self {
            plans: HashMap::new(),
            label: self.label.clone(),
            detached_index_child: self.detached_index_child,
            #[cfg(any(test, feature = "test-util"))]
            captured: self.captured(),
        }
    }

    pub(super) fn index_other(&self) -> Self {
        Self {
            detached_index_child: true,
            ..self.worker()
        }
    }

    pub(super) fn delegated(&mut self, owner: &PhysicalPlan, folded: &[&PhysicalPlan]) {
        #[cfg(feature = "tiforth")]
        forget();
        if self.recording() {
            self.plans.insert(
                owner.id(),
                Decision {
                    delegated: true,
                    reason: None,
                    cause: None,
                    folds: folded
                        .iter()
                        .map(|plan| (plan.id(), name(plan).to_owned(), children(plan)))
                        .collect(),
                    segment_cut: None,
                },
            );
        }
    }

    /// The delegated root `owner`'s segment did not chain onto the segment
    /// below it, for `cause` (#refine:#189 C1b).
    #[cfg(feature = "tiforth")]
    pub(super) fn segment_cut(&mut self, owner: &PhysicalPlan, cause: &'static str) {
        debug_assert!(
            super::tiforth_segments::CHAIN_CUTS.contains(&cause),
            "{cause}"
        );
        if let Some(decision) = self.plans.get_mut(&owner.id()) {
            decision.segment_cut = Some(Cow::Borrowed(cause));
        }
    }

    /// `plan` runs natively for `reason`, at the check named `cause`.
    pub(super) fn native(
        &mut self,
        plan: &PhysicalPlan,
        reason: &'static str,
        cause: impl Into<Cause>,
    ) {
        if self.recording() {
            self.plans.insert(
                plan.id(),
                Decision {
                    reason: Some(reason),
                    cause: Some(cause.into()),
                    ..Decision::default()
                },
            );
        }
    }

    #[cfg(feature = "tiforth")]
    /// `plan` runs natively for `reason` after its route attempt declined,
    /// at the check the attempt noted (`decline`). An attempt that noted
    /// none is `unrecorded`, a gap in this receipt.
    pub(super) fn native_declined(&mut self, plan: &PhysicalPlan, reason: &'static str) {
        match declined() {
            Some((noted, cause)) => self.native(plan, noted.unwrap_or(reason), cause),
            None => self.native(plan, reason, "unrecorded"),
        }
    }

    #[cfg(feature = "tiforth")]
    fn policy_reason(&self, enabled: bool) -> Option<(&'static str, &'static str)> {
        if self.detached_index_child {
            Some(("R54", "policy.index_join_other_side"))
        } else if !enabled {
            Some(("R10", "policy.standalone_build"))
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
        // A parent that offered this node its route first (a HashJoin's or
        // Projection's aggregate attempt) recorded why it declined.
        if !self.recording() || self.plans.contains_key(&plan.id()) {
            return;
        }
        let route = match plan {
            PhysicalPlan::HashAgg(_) => Route::Count,
            PhysicalPlan::StreamAgg(_) => Route::StreamAgg,
            PhysicalPlan::Selection(_) => Route::Selection,
            PhysicalPlan::Projection(_) => Route::Projection,
            PhysicalPlan::Window(_) => Route::Window,
            PhysicalPlan::HashJoin(_) => Route::HashJoin,
            // No TiForth route exists for this operator: its build arm
            // always constructs the native executor.
            _ => {
                if let Some(reason) = native_reason(plan) {
                    self.native(plan, reason, format!("{}.no_route", snake(name(plan))));
                }
                return;
            }
        };
        if let Some((reason, cause)) = self.policy_reason(policy.enabled) {
            self.native(plan, reason, cause);
        } else if !policy.allows(route) {
            match policy.missing(route) {
                Some((reason, cause)) => self.native(plan, reason, cause),
                // A gap, under the operator's own reason (every routed
                // operator above has one).
                None => {
                    if let Some(reason) = native_reason(plan) {
                        self.native(plan, reason, "unrecorded");
                    }
                }
            }
        } else if !edge.admitted().contains(route) {
            let (reason, cause) = if edge.in_shuffle {
                ("R12", "edge.shuffle")
            } else if edge.under_pool {
                ("R12", "edge.shared_pool")
            } else if edge.open == Open::Reopened {
                ("R13", "edge.reopened")
            } else {
                ("R11", "edge.not_granted")
            };
            self.native(plan, reason, cause);
        } else if !ctx.statement_memory().allows_tiforth_page_budget() {
            self.native(plan, "R16", "budget.no_page_budget");
        }
    }

    pub(super) fn take(&mut self, plan: &PhysicalPlan, memory: &crate::StatementMemory) -> Opens {
        if !self.recording() {
            return Opens::default();
        }
        let enabled = cfg!(feature = "tiforth") && memory.tiforth_enabled();
        let decision = self.plans.remove(&plan.id()).unwrap_or_default();
        #[cfg(any(test, feature = "test-util"))]
        if let Some(captured) = self.captured() {
            captured.push(decision.rows(plan, enabled));
        }
        let lines = sink()
            .and_then(|_| memory.lifetime.route_statement().or(self.label.as_deref()))
            .map(|stmt| decision.lines(plan, stmt, enabled));
        Opens {
            lines: lines.map(|lines| Box::new(Mutex::new(Some(lines)))),
            #[cfg(test)]
            events: if crate::host_parity::observing() {
                decision
                    .rows(plan, enabled)
                    .iter()
                    .map(Row::event)
                    .collect()
            } else {
                Vec::new()
            },
        }
    }

    #[cfg(feature = "tiforth")]
    /// The close records of the TiForth route rooted at `plan_id` in
    /// `memory`'s statement, under its opens' statement; `None` when no
    /// receipt is recorded.
    pub(super) fn closes(&self, memory: &crate::StatementMemory, plan_id: i32) -> Option<Closes> {
        if capture::on() {
            return Some(Closes {
                stmt: None,
                plan_id: plan_id.to_string(),
            });
        }
        sink()?;
        let stmt = memory
            .lifetime
            .route_statement()
            .or(self.label.as_deref())?;
        Some(Closes {
            stmt: Some(stmt.into()),
            plan_id: plan_id.to_string(),
        })
    }
}

/// Where a TiForth route root writes a close record at each Close: the
/// statement and plan id of its opens ([`Decisions::closes`]).
#[cfg(feature = "tiforth")]
#[derive(Clone)]
pub(super) struct Closes {
    // `None`: captured by a test (`capture`).
    stmt: Option<Arc<str>>,
    plan_id: String,
}

#[cfg(feature = "tiforth")]
impl Closes {
    /// Writes the record of one Close: `boundary`, what the route
    /// converted since its last Close.
    pub(super) fn record(
        &self,
        boundary: &super::tiforth_route_stats::TiForthBoundary,
    ) -> Result<(), crate::ExecError> {
        let closed = Closed {
            plan_id: self.plan_id.clone(),
            imports: boundary.imports(),
            exports: boundary.exports(),
            import_pages: boundary.in_pages,
            export_pages: boundary.out_pages,
            import_ns: boundary.in_ns,
            export_ns: boundary.out_ns,
        };
        let Some(stmt) = &self.stmt else {
            capture::close(closed);
            return Ok(());
        };
        let line = json!({
            "host": "rust-tidb", "stmt": &**stmt, "plan_id": closed.plan_id, "switch": "on",
            "record": "close", "imports": closed.imports, "exports": closed.exports,
            "import_pages": closed.import_pages, "export_pages": closed.export_pages,
            "import_ns": closed.import_ns, "export_ns": closed.export_ns,
        });
        sink()
            .ok_or_else(|| std::io::Error::other("missing route sink"))
            .and_then(|sink| sink.append(&format!("{line}\n")))
            .map_err(|e| crate::ExecError::internal(format!("write SQL executor routes: {e}")))
    }
}

/// One close record of the receipt (`Closes::record`).
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "tiforth"), allow(dead_code))]
pub(super) struct Closed {
    pub(super) plan_id: String,
    /// Input edges a page was converted in over.
    pub(super) imports: u64,
    /// Output edges a page was written out over (0 or 1).
    pub(super) exports: u64,
    pub(super) import_pages: u64,
    pub(super) export_pages: u64,
    pub(super) import_ns: u64,
    pub(super) export_ns: u64,
}

#[derive(Default)]
pub(super) struct Opens {
    // Only a traced instance carries state. DML's open takes a shared reference.
    lines: Option<Box<Mutex<Option<String>>>>,
    // The node's rows as the events a host parity test records.
    #[cfg(test)]
    events: Vec<String>,
}

impl Opens {
    #[cfg(test)]
    pub(super) fn pending(&self) -> bool {
        self.lines
            .as_ref()
            .is_some_and(|p| p.lock().unwrap().is_some())
    }

    #[cfg(test)]
    pub(super) fn new(lines: String) -> Self {
        Self {
            lines: Some(Box::new(Mutex::new(Some(lines)))),
            events: Vec::new(),
        }
    }

    /// The operator and engine of the node, as its events name them.
    #[cfg(test)]
    pub(super) fn node(&self) -> Option<String> {
        let mut event = self.events.first()?.split(' ').skip(2);
        Some(format!("{} {}", event.next()?, event.next()?))
    }

    /// Records a successful open: its receipt lines the first time, its
    /// events every time.
    pub(super) fn record(&self) -> Result<(), crate::ExecError> {
        #[cfg(test)]
        for event in &self.events {
            crate::host_parity::trace(format_args!("{event}"));
        }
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
        let Some(pending) = &self.lines else {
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

/// The ids of `plan`'s children in the original plan.
fn children(plan: &PhysicalPlan) -> Vec<String> {
    plan.children()
        .iter()
        .map(|child| child.id().to_string())
        .collect()
}

/// Whether the host keeps `plan`: a source, a scan or a driver with no
/// TiForth form, recorded `host` in both arms.
#[cfg(feature = "tiforth")]
pub(super) fn is_host(plan: &PhysicalPlan) -> bool {
    native_reason(plan).is_none()
}

fn native_reason(plan: &PhysicalPlan) -> Option<&'static str> {
    use PhysicalPlan::*;
    Some(match plan {
        Projection(_) => "R18",
        Selection(_) => "R19",
        HashAgg(_) => "R38",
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

/// One record of the receipt, before its statement and switch are added.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Row {
    pub(super) node: String,
    /// The ids of the node's children in the original plan.
    pub(super) children: Vec<String>,
    pub(super) operator: String,
    pub(super) engine: &'static str,
    /// The inventory reason and cause of a native node, with the switch on.
    pub(super) reason: Option<(&'static str, Cause)>,
    pub(super) folded_into: Option<String>,
    /// A TiForth root's: why its segment did not chain onto the one below.
    pub(super) segment_cut: Option<Cause>,
}

#[cfg(test)]
impl Row {
    /// `open_plan <id> <operator> <engine>`, with the root a member runs in
    /// and why a node is native.
    fn event(&self) -> String {
        let mut event = format!("open_plan {} {} {}", self.node, self.operator, self.engine);
        if let Some(root) = &self.folded_into {
            event.push_str(&format!(" in={root}"));
        }
        if let Some((_, cause)) = self.reason.as_ref().filter(|(_, cause)| !cause.is_empty()) {
            event.push_str(&format!(" cause={cause}"));
        }
        event
    }
}

impl Decision {
    fn rows(&self, plan: &PhysicalPlan, enabled: bool) -> Vec<Row> {
        let id = plan.id().to_string();
        let mut rows = Vec::new();
        let mut emit = |node: String,
                        children: Vec<String>,
                        operator: &str,
                        engine: &'static str,
                        reason: Option<(&'static str, Cause)>,
                        folded: bool| {
            let segment_cut = (!folded && engine == "tiforth")
                .then(|| self.segment_cut.clone())
                .flatten();
            rows.push(Row {
                segment_cut,
                node,
                children,
                operator: operator.to_owned(),
                engine,
                reason: reason.map(|(reason, cause)| {
                    if enabled {
                        (reason, cause)
                    } else {
                        ("switch_off", Cow::Borrowed(""))
                    }
                }),
                folded_into: folded.then(|| id.clone()),
            });
        };
        if self.delegated {
            emit(
                id.clone(),
                children(plan),
                name(plan),
                "tiforth",
                None,
                false,
            );
            for (fold, operator, below) in &self.folds {
                emit(
                    fold.to_string(),
                    below.clone(),
                    operator,
                    "tiforth",
                    None,
                    true,
                );
            }
        } else if let Some(reason) = self.reason {
            let cause = self.cause.clone().unwrap_or(Cow::Borrowed("unrecorded"));
            emit(
                id.clone(),
                children(plan),
                name(plan),
                "native",
                Some((reason, cause)),
                false,
            );
        } else if let Some(reason) = native_reason(plan) {
            // No check recorded this native node: a gap in the receipt.
            emit(
                id.clone(),
                children(plan),
                name(plan),
                "native",
                Some((reason, Cow::Borrowed("unrecorded"))),
                false,
            );
        } else {
            emit(id.clone(), children(plan), name(plan), "host", None, false);
            // The host driver and its matching computation are distinct work.
            let join = match plan {
                PhysicalPlan::Apply(p) => Some((
                    "R13",
                    "apply",
                    &p.hash_join.left_conditions,
                    &p.hash_join.right_conditions,
                    &p.hash_join.other_conditions,
                )),
                PhysicalPlan::IndexJoin(p) => Some((
                    "R14",
                    "index_join",
                    &p.left_conditions,
                    &p.right_conditions,
                    &p.other_conditions,
                )),
                PhysicalPlan::IndexHashJoin(p) => {
                    let j = &p.physical_index_join;
                    Some((
                        "R14",
                        "index_join",
                        &j.left_conditions,
                        &j.right_conditions,
                        &j.other_conditions,
                    ))
                }
                _ => None,
            };
            if let Some((reason, driver, left, right, other)) = join {
                let cause = |part: &str| Cow::Owned(format!("{driver}.{part}"));
                emit(
                    format!("{id}/match"),
                    Vec::new(),
                    name(plan),
                    "native",
                    Some((reason, cause("match"))),
                    false,
                );
                for (side, filters) in [("left", left), ("right", right), ("other", other)] {
                    if !filters.is_empty() {
                        emit(
                            format!("{id}/{side}"),
                            Vec::new(),
                            "Selection",
                            "native",
                            Some((reason, cause(&format!("{side}_conditions")))),
                            false,
                        );
                    }
                }
            }
            if matches!(plan, PhysicalPlan::UnionScan(p) if !p.conditions.is_empty()) {
                emit(
                    format!("{id}/conditions"),
                    Vec::new(),
                    "Selection",
                    "native",
                    Some(("R17", Cow::Borrowed("union_scan.conditions"))),
                    false,
                );
            }
        }
        rows
    }

    fn lines(&self, plan: &PhysicalPlan, stmt: &str, enabled: bool) -> String {
        let mut lines = String::new();
        for row in self.rows(plan, enabled) {
            let mut line = json!({
                "host":"rust-tidb", "stmt":stmt, "plan_id":row.node, "children":row.children,
                "operator":row.operator, "engine":row.engine,
                "switch":if enabled { "on" } else { "off" },
            });
            if let Some((reason, cause)) = &row.reason {
                line["reason"] = json!(reason);
                if enabled {
                    line["cause"] = json!(cause);
                }
            }
            if let Some(owner) = &row.folded_into {
                line["folded_into"] = json!(owner);
            }
            if let (true, Some(cut)) = (enabled, &row.segment_cut) {
                line["segment_cut"] = json!(cut);
            }
            lines.push_str(&line.to_string());
            lines.push('\n');
        }
        lines
    }
}

/// Tests read the receipt rows of the builds `rows` runs, and the close
/// records of the roots `closes` builds and runs, without a sink.
pub(super) mod capture {
    use super::{Closed, Row};
    use std::cell::RefCell;
    use std::sync::{Arc, Mutex};

    /// The rows one `rows` captures. An index join's workers record the
    /// nodes of their tasks in it too.
    #[derive(Clone, Default)]
    pub(super) struct Rows(Arc<Mutex<Vec<Row>>>);

    #[cfg(any(test, feature = "test-util"))]
    impl Rows {
        pub(super) fn push(&self, rows: Vec<Row>) {
            self.0.lock().unwrap().extend(rows);
        }
    }

    thread_local! {
        static ROWS: RefCell<Option<Rows>> = const { RefCell::new(None) };
        static CLOSES: RefCell<Option<Vec<Closed>>> = const { RefCell::new(None) };
    }

    pub(in super::super) fn on() -> bool {
        cfg!(any(test, feature = "test-util"))
            && (ROWS.with_borrow(Option::is_some) || CLOSES.with_borrow(Option::is_some))
    }

    /// The capture of this thread's builds.
    #[cfg(any(test, feature = "test-util"))]
    pub(super) fn current() -> Option<Rows> {
        ROWS.with_borrow(Clone::clone)
    }

    #[cfg_attr(not(feature = "tiforth"), allow(dead_code))]
    pub(super) fn close(closed: Closed) {
        CLOSES.with_borrow_mut(|captured| {
            if let Some(captured) = captured {
                captured.push(closed);
            }
        });
    }

    /// The close records the route roots built and closed in `run` write
    /// on this thread.
    #[cfg(all(test, feature = "tiforth"))]
    pub(in super::super) fn closes<T>(run: impl FnOnce() -> T) -> (T, Vec<Closed>) {
        let previous = CLOSES.replace(Some(Vec::new()));
        let result = run();
        let closes = CLOSES.replace(previous).unwrap_or_default();
        (result, closes)
    }

    /// The rows the statements built in `run` on this thread record.
    #[cfg(any(test, feature = "test-util"))]
    pub(in super::super) fn rows<T>(run: impl FnOnce() -> T) -> (T, Vec<Row>) {
        let captured = Rows::default();
        let previous = ROWS.replace(Some(captured.clone()));
        let result = run();
        ROWS.replace(previous);
        let rows = std::mem::take(&mut *captured.0.lock().unwrap());
        (result, rows)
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
        let other_side = Some(("R54", "policy.index_join_other_side"));
        assert_eq!(inner.policy_reason(false), other_side);
        assert_eq!(inner.worker().policy_reason(false), other_side);
        assert_eq!(
            root.worker().policy_reason(false),
            Some(("R10", "policy.standalone_build"))
        );
        assert_eq!(root.policy_reason(true), None);
    }

    #[cfg(feature = "tiforth")]
    #[test]
    fn a_refusal_is_noted_once_without_opening_an_executor() {
        use tidb_expr::tiforth_binding::{PlanRule, Refusal, Site};
        let ((), rows) = capture::rows(|| {
            note_refusal(
                "Projection",
                &Refusal::CallNotPlanned(Site::UNLOCATED, PlanRule::Unspecified),
            )
            .unwrap();
            assert_eq!(
                declined(),
                Some((
                    Some("R26"),
                    Cow::Borrowed("projection.call_not_planned:unspecified")
                ))
            );
            assert_eq!(declined(), None);
        });
        assert!(rows.is_empty());
    }

    #[cfg(feature = "tiforth")]
    #[test]
    fn a_refusal_that_no_plan_leads_to_is_an_error() {
        use tidb_expr::tiforth_binding::{ExprPath, Refusal, Site, SlotRule};
        let site = Site {
            path: ExprPath(vec![0, 1]),
            node: Some("test.t.a".to_owned()),
        };
        let error =
            note_refusal("Selection", &Refusal::ColumnSlot(site, SlotRule::Index)).unwrap_err();
        let crate::ExecError::Internal(message) = error else {
            panic!("{error:?}");
        };
        assert_eq!(
            message,
            "TiForth Selection: reason=ColumnSlot rule=Index path=0.1 node=\"test.t.a\""
        );
        assert_eq!(declined(), None);
    }

    #[cfg(feature = "tiforth")]
    #[test]
    fn a_noted_decline_survives_child_builds_and_is_taken_once() {
        let ((), rows) = capture::rows(|| {
            assert_eq!(None::<()>.or_decline("a.first"), None);
            assert_eq!(Ok::<_, ()>(1).or_decline("a.unused"), Some(1));
            let child = keep(|| {
                note_as("R24", "child.own");
                declined()
            });
            assert_eq!(child, Some((Some("R24"), Cow::Borrowed("child.own"))));
            assert_eq!(declined(), Some((None, Cow::Borrowed("a.first"))));
            assert_eq!(declined(), None);
            assert_eq!(Err::<(), _>(()).or_decline_as("R16", "budget.x"), None);
            forget();
            assert_eq!(declined(), None);
            assert_eq!(decline_as::<()>("R27", "b.second"), None);
            assert_eq!(declined(), Some((Some("R27"), Cow::Borrowed("b.second"))));
        });
        assert!(rows.is_empty());
    }

    #[cfg(feature = "tiforth")]
    #[test]
    fn nothing_is_noted_without_a_receipt() {
        if recording() {
            return;
        }
        note("x.y");
        assert_eq!(declined(), None);
    }

    #[cfg(feature = "tiforth")]
    #[test]
    fn causes_name_the_refusal_in_snake_case() {
        assert_eq!(snake("ExpressionVariant"), "expression_variant");
        assert_eq!(snake("x"), "x");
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
