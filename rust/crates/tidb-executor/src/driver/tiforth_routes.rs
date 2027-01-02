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

/// The inventory reason and the cause that a declining check noted.
#[cfg(feature = "tiforth")]
pub(super) type Noted = (&'static str, Cause);

#[cfg(feature = "tiforth")]
tidb_goruntime::goroutine_local! {
    // What the check that last declined on this goroutine noted. A route
    // attempt clears it first (`forget`), and the plan-time cut that ran the
    // attempt takes it (`noted`).
    static DECLINED: RefCell<Option<Noted>> = const { RefCell::new(None) };
    // The check of a plan-time cut's attempt that no plan fails.
    static IMPOSSIBLE: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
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
        FALLBACK.with(|fallback| fallback.replace(Some((stage, refusal))));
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
///
/// # Errors
///
/// The attempt's, or an internal error where it failed a check that no plan
/// fails ([`impossible`]).
pub(super) fn noted<R, E: From<crate::ExecError>>(
    attempt: impl FnOnce() -> Result<R, E>,
) -> Result<(R, Option<Noted>), E> {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            CUTTING.set(self.0);
        }
    }
    let _restore = Restore(CUTTING.with(|cutting| cutting.replace(true)));
    forget();
    IMPOSSIBLE.set(None);
    let result = attempt()?;
    if let Some(check) = IMPOSSIBLE.with(std::cell::Cell::take) {
        let error = format!("TiForth: a plan failed the check {check}");
        return Err(crate::ExecError::internal(error).into());
    }
    if let Some((stage, refusal)) = FALLBACK.with(RefCell::take) {
        super::tiforth_sql_projection::trace_fallback(stage, &refusal);
    }
    Ok((result, declined()))
}

#[cfg(feature = "tiforth")]
/// Notes why a route binding declines: `cause`, under the inventory reason
/// `reason`. Nothing when no receipt is recorded.
pub(super) fn note_as(reason: &'static str, cause: impl Into<Cause>) {
    if noting() {
        DECLINED.with(|declined| declined.replace(Some((reason, cause.into()))));
    }
}

#[cfg(feature = "tiforth")]
/// Notes `cause` under `reason` ([`note_as`]) and declines.
pub(super) fn decline_as<T>(reason: &'static str, cause: &'static str) -> Option<T> {
    note_as(reason, cause);
    None
}

/// Declines at `check`, which no plan fails: the statement that it is part of
/// fails with an internal error ([`noted`]).
#[cfg(feature = "tiforth")]
pub(super) fn impossible<T>(check: &'static str) -> Option<T> {
    IMPOSSIBLE.set(Some(check));
    None
}

/// The inventory reason of the binder's `refusal`; `None` for one that no
/// plan leads to.
#[cfg(feature = "tiforth")]
fn refusal_reason(refusal: &tidb_expr::tiforth_binding::Refusal) -> Option<&'static str> {
    use tidb_expr::tiforth_binding::{PlanRule, Refusal};
    Some(match refusal {
        Refusal::Constant(..)
        | Refusal::ColumnSlot(..)
        | Refusal::CallNotPlanned(
            _,
            PlanRule::Unplanned
            | PlanRule::CallOption
            | PlanRule::Arity
            | PlanRule::OperandContract
            | PlanRule::BranchSign
            | PlanRule::Statement,
        ) => return None,
        // The score of a full text search is a FLOAT column that the plan can
        // hand up as DOUBLE.
        Refusal::FieldType(_) | Refusal::ResultIncompatible(_) => "R24",
        Refusal::CallNotPlanned(..) | Refusal::CatalogRejected(..) => "R26",
        Refusal::ExpressionVariant(_) => "R28",
        Refusal::Registry(_) => "R29",
    })
}

/// An error of the native evaluator on its way through a run.
#[cfg(feature = "tiforth")]
#[derive(Debug)]
pub(super) struct Raised(tidb_exprctx::EvalError);

#[cfg(feature = "tiforth")]
impl std::fmt::Display for Raised {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

#[cfg(feature = "tiforth")]
impl std::error::Error for Raised {}

#[cfg(feature = "tiforth")]
impl Raised {
    pub(super) fn arrow(error: tidb_exprctx::EvalError) -> arrow_schema::ArrowError {
        arrow_schema::ArrowError::ExternalError(Box::new(Self(error)))
    }

    /// What the statement reports for `error`, if it carries a SQL condition.
    pub(super) fn of(error: &arrow_schema::ArrowError) -> Option<crate::ExecError> {
        let arrow_schema::ArrowError::ExternalError(cause) = error else {
            return None;
        };
        condition(&cause.downcast_ref::<Self>()?.0).ok()
    }
}

/// What the statement reports for `error`, the one place that decides it. An
/// error without a code is the text of an internal one (1105) of its stage.
#[cfg(feature = "tiforth")]
pub(super) fn condition(error: &tidb_exprctx::EvalError) -> Result<crate::ExecError, String> {
    match error {
        tidb_exprctx::EvalError::Raw(text) => Err(text.clone()),
        error => Ok(error.clone().into()),
    }
}

/// Notes the binder's `refusal` of a `stage` (`Projection` or `Selection`)
/// under the inventory reason of its kind, the operator in snake case:
/// `<operator>.catalog:<signature>` for a call the TiForth catalog refused,
/// else `<operator>.<refusal>[:<rule>]`.
///
/// # Errors
///
/// A constant that no DATETIME holds fails with its condition. Another
/// refusal that no plan leads to is an internal error of the statement.
#[cfg(feature = "tiforth")]
pub(super) fn note_refusal(
    stage: &str,
    refusal: &tidb_expr::tiforth_binding::Refusal,
) -> Result<(), crate::ExecError> {
    if let tidb_expr::tiforth_binding::Refusal::Constant(_, error) = refusal {
        if let Ok(error) = condition(error) {
            return Err(error);
        }
    }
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
pub(super) fn snake(name: &str) -> String {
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
    FALLBACK.with(RefCell::take);
    DECLINED.with(RefCell::take);
}

#[cfg(feature = "tiforth")]
pub(super) fn declined() -> Option<Noted> {
    DECLINED.with(RefCell::take)
}

#[cfg(feature = "tiforth")]
/// Notes `cause` where a binding step declines (`None`, or an error it
/// turns into a decline).
pub(super) trait OrDecline<T>: Sized {
    fn or_decline_as(self, reason: &'static str, cause: &'static str) -> Option<T>;

    /// [`impossible`] in place of a decline.
    fn or_impossible(self, check: &'static str) -> Option<T>;
}

#[cfg(feature = "tiforth")]
impl<T> OrDecline<T> for Option<T> {
    fn or_decline_as(self, reason: &'static str, cause: &'static str) -> Option<T> {
        if self.is_none() {
            note_as(reason, cause);
        }
        self
    }

    fn or_impossible(self, check: &'static str) -> Option<T> {
        self.or_else(|| impossible(check))
    }
}

#[cfg(feature = "tiforth")]
impl<T, E> OrDecline<T> for Result<T, E> {
    fn or_decline_as(self, reason: &'static str, cause: &'static str) -> Option<T> {
        self.ok().or_decline_as(reason, cause)
    }

    fn or_impossible(self, check: &'static str) -> Option<T> {
        self.ok().or_impossible(check)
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
pub(crate) struct Decisions {
    plans: HashMap<i32, Decision>,
    label: Option<Arc<str>>,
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
            #[cfg(any(test, feature = "test-util"))]
            captured: self.captured(),
        }
    }

    #[cfg_attr(not(feature = "tiforth"), allow(dead_code))]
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
    #[cfg_attr(not(feature = "tiforth"), allow(dead_code))]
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

    pub(crate) fn take(&mut self, plan: &PhysicalPlan, memory: &crate::StatementMemory) -> Opens {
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
pub(crate) struct Opens {
    // Only a traced instance carries state. DML's open takes a shared reference.
    lines: Option<Box<Mutex<Option<String>>>>,
    // The node's rows as the events a host parity test records.
    #[cfg(test)]
    events: Vec<String>,
}

impl Opens {
    #[cfg(test)]
    pub(crate) fn pending(&self) -> bool {
        self.lines
            .as_ref()
            .is_some_and(|p| p.lock().unwrap().is_some())
    }

    #[cfg(test)]
    pub(crate) fn new(lines: String) -> Self {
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
    pub(crate) fn record(&self) -> Result<(), crate::ExecError> {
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
        Window(_) => "R46",
        IndexJoin(_) | IndexHashJoin(_) => "R14",
        Apply(_) => "R13",
        TableReader(_) | IndexReader(_) | IndexLookUpReader(_) | IndexMergeReader(_)
        | TableScan(_) | IndexScan(_) | TableSample(_) | PointGet(_) | BatchPointGet(_)
        | MemTable(_) | TableDual(_) | UnionScan(_) | Show(_) | ShowDDLJobs(_) | Lock(_)
        | ShuffleReceiver(_) | Sequence(_) | CTE(_) | CTETable(_) | UnionAll(_) | Dml(_) => {
            return None
        }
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
            #[cfg(feature = "tiforth")]
            let cut = super::tiforth_segments::cuts(plan);
            #[cfg(not(feature = "tiforth"))]
            let cut = false;
            let cause = if cut {
                // The cut recorded nothing: a gap in the receipt.
                Cow::Borrowed("unrecorded")
            } else {
                Cow::Owned(format!("{}.no_route", snake(name(plan))))
            };
            emit(
                id.clone(),
                children(plan),
                name(plan),
                "native",
                Some((reason, cause)),
                false,
            );
        } else {
            emit(id.clone(), children(plan), name(plan), "host", None, false);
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

/// Tests read which plans a build enters, and under which.
#[cfg(all(test, feature = "tiforth"))]
pub(super) mod record {
    use super::PhysicalPlan;
    use std::cell::{Cell, RefCell};

    /// A plan the build entered.
    #[derive(Clone, Debug)]
    pub(in super::super) struct Entry {
        pub(in super::super) depth: usize,
        pub(in super::super) plan: String,
    }

    thread_local! {
        static ENTRIES: RefCell<Option<Vec<Entry>>> = const { RefCell::new(None) };
        static DEPTH: Cell<usize> = const { Cell::new(0) };
    }

    /// Leaves the entry when dropped.
    pub(in crate::builder) struct Entered(bool);

    impl Drop for Entered {
        fn drop(&mut self) {
            if self.0 {
                DEPTH.set(DEPTH.get() - 1);
            }
        }
    }

    /// Records the entry into `plan`, if this thread records.
    pub(in crate::builder) fn enter(plan: &PhysicalPlan) -> Entered {
        let recording = ENTRIES.with_borrow_mut(|entries| {
            let Some(entries) = entries else {
                return false;
            };
            entries.push(Entry {
                depth: DEPTH.get(),
                plan: format!("{}_{}", plan.base().base.tp(), plan.id()),
            });
            true
        });
        if recording {
            DEPTH.set(DEPTH.get() + 1);
        }
        Entered(recording)
    }

    /// The entries `run` records on this thread.
    pub(in super::super) fn entries<T>(run: impl FnOnce() -> T) -> (T, Vec<Entry>) {
        ENTRIES.set(Some(Vec::new()));
        DEPTH.set(0);
        let result = run();
        (result, ENTRIES.take().unwrap_or_default())
    }
}

/// Tests read the receipt rows of the builds `rows` runs, and the close
/// records of the roots `closes` builds and runs, without a sink.
pub(super) mod capture {
    use super::{Closed, Row};
    use std::cell::RefCell;
    use std::sync::Arc;
    use tidb_goruntime::sync::Mutex;

    /// The rows one `rows` captures. An index join's workers record the
    /// nodes of their tasks in it too.
    #[derive(Clone, Default)]
    #[cfg_attr(not(any(test, feature = "test-util")), allow(dead_code))]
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
                    "R26",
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
    fn a_noted_decline_is_taken_once() {
        let ((), rows) = capture::rows(|| {
            assert_eq!(None::<()>.or_decline_as("R24", "a.first"), None);
            assert_eq!(Ok::<_, ()>(1).or_decline_as("R24", "a.unused"), Some(1));
            assert_eq!(declined(), Some(("R24", Cow::Borrowed("a.first"))));
            assert_eq!(declined(), None);
            assert_eq!(Err::<(), _>(()).or_decline_as("R16", "budget.x"), None);
            forget();
            assert_eq!(declined(), None);
            assert_eq!(decline_as::<()>("R24", "b.second"), None);
            assert_eq!(declined(), Some(("R24", Cow::Borrowed("b.second"))));
        });
        assert!(rows.is_empty());
    }

    #[cfg(feature = "tiforth")]
    #[test]
    fn a_check_that_no_plan_fails_fails_the_statement() {
        let failed: Result<(Option<()>, _), crate::ExecError> =
            noted(|| Ok(None.or_impossible("a.first")));
        let Err(crate::ExecError::Internal(message)) = failed else {
            panic!("{failed:?}");
        };
        assert_eq!(message, "TiForth: a plan failed the check a.first");
        // The next attempt starts anew.
        let (bound, cause) = noted(|| Ok::<_, crate::ExecError>(Some(()))).unwrap();
        assert_eq!((bound, cause), (Some(()), None));
    }

    #[cfg(feature = "tiforth")]
    #[test]
    fn nothing_is_noted_without_a_receipt() {
        if recording() {
            return;
        }
        note_as("R24", "x.y");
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
