//! TiDB expression-side bridge for the opted-in TiForth signatures.
//! Planner construction fixes the function and result, not physical reader slots.
use crate::tiforth_scalar::NativeScalar;
use crate::{
    column::{Column, CorrelatedColumn},
    constant::Constant,
    expression::Expression,
};
use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, LazyLock, RwLock},
};
use tidb_datatype::{Datum, Decimal, FieldType, FieldTypeCode, SessionTimeZone};
use tidb_proto::tipb::ScalarFuncSig;
use tiforth_expression::{BoundExpression, RuntimeInputKind};
use tiforth_functions::{
    cast::CivilTimeZone,
    scalar::{
        BoundCall, FunctionRegistry, FunctionRequirements, RegistryError, ResultType, Scalar,
        SessionCapabilities, UnsupportedCall,
    },
    statement::StatementSettings,
};
use tiforth_host_binding::{
    semantics::{HostSemantics, NanSign},
    CallMetadata, CarrierSupport, ConstantKind, DecimalCarrier, Decline, HostBinding, OperandNode,
    TreeError, WireCall, WireField, WireOperand,
};
use tiforth_types::{
    mysql::{FieldMetadata, FieldPurpose, WireFieldType},
    statement::{KnownSourceFlags, RawSourceFlags},
    LogicalSchema, PhysicalLayout, SqlKind, SqlType,
};

/// The codes Rust TiDB's SQL readers and literal binding convert. Numeric
/// ENUM/SET views have a different Arrow layout from the reader's packed
/// name/value cells, so those host-selected views stay native. DECIMAL
/// crosses fitted to its declaration.
pub const TIDB_CARRIERS: CarrierSupport = CarrierSupport::new(
    &[
        // TINYINT, SMALLINT, INT, MEDIUMINT, BIGINT, FLOAT, DOUBLE
        1, 2, 3, 9, 8, 4, 5, // DATE, DATETIME, TIMESTAMP, TIME, YEAR, BIT
        10, 12, 7, 11, 13, 16, // DECIMAL, JSON, VECTOR
        0xf6, 0xf5, 0xe1, // VARCHAR, VAR_STRING, STRING, the BLOBs, ENUM, SET
        15, 0xfd, 0xfe, 0xf9, 0xfa, 0xfb, 0xfc, 0xf7, 0xf8,
    ],
    false,
    DecimalCarrier::Fitted,
);

/// Resolve the session zone before taking ownership of native operands.
/// Keep historical and daylight-saving rules for named and local zones.
/// An invalid fixed offset reports its original session name.
pub fn execution_zone(zone: SessionTimeZone) -> Result<CivilTimeZone, String> {
    match zone {
        SessionTimeZone::Fixed { name, offset_secs } => {
            CivilTimeZone::fixed(offset_secs).ok_or(name)
        }
        SessionTimeZone::Named(zone) => Ok(CivilTimeZone::Named(zone)),
        SessionTimeZone::Local => Ok(CivilTimeZone::local()),
    }
}

/// The tipb collation ID of a collation name: negative under the new
/// collation framework, as Go `expr_to_pb` serializes it. An unknown name is
/// 0, which no shared rule resolves.
fn collate(name: &str) -> i32 {
    let id = tidb_charset::Collation::from_name(name).map_or(0, |collation| collation.id());
    if tidb_charset::charset::new_collation_enabled() {
        -id
    } else {
        id
    }
}

/// TiDB's field declaration as the plan states it, in the form every host
/// passes to the shared binding.
pub fn wire(ty: &FieldType) -> WireField<'_> {
    WireField {
        ty: wire_field(ty),
        collate: collate(ty.collation_name()),
        charset: ty.charset_name(),
    }
}

/// TiDB's field declaration in the form every host passes to the shared
/// mapping. Unrepresentable metadata is invalid after wire conversion.
pub fn wire_field(ty: &FieldType) -> WireFieldType {
    let narrow = |value: i64| i32::try_from(value).unwrap_or(i32::MIN);
    WireFieldType {
        code: i32::from(ty.code().mysql_type()),
        flags: ty.flags(),
        // The default JSON and LONGBLOB width is u32::MAX. Go's
        // ToPBFieldType (pkg/expression/expr_to_pb.go) sends it as -1.
        // Other out-of-range metadata remains invalid.
        flen: match ty.code() {
            FieldTypeCode::Json | FieldTypeCode::LongBlob if ty.flen() == i64::from(u32::MAX) => -1,
            _ => narrow(ty.flen()),
        },
        decimal: narrow(ty.decimal()),
        elems: ty.elems().len(),
        // Go's vectorized filter counts an ENUM/SET empty name true when ''
        // is a member (`toBool`).
        empty_member: ty.with_elems_visible(|elems| elems.iter().any(|elem| elem.is_empty())),
        array: ty.is_array(),
    }
}

/// Apply the shared wire field rules to a declaration this host can carry.
/// The host contributes its collation and its reader capabilities only.
pub fn field_metadata(ty: &FieldType, purpose: FieldPurpose) -> Option<FieldMetadata> {
    let field = wire(ty);
    TIDB_CARRIERS.check(&field).ok()?;
    field.metadata(purpose).ok()
}

/// The SQL type of a stored column or an already materialized value.
pub fn field_type(ty: &FieldType) -> Option<SqlType> {
    field_metadata(ty, FieldPurpose::InputColumn)?
        .sql_type()
        .ok()
}

/// The SQL type of a conversion target or an expression result, whose values
/// TiForth would produce.
pub fn result_type(ty: &FieldType) -> Option<SqlType> {
    field_metadata(ty, FieldPurpose::Result)?.sql_type().ok()
}

/// Preserve the host field's NOT NULL assertion.
pub fn nullable(ty: &FieldType) -> bool {
    wire_field(ty).declared_nullable()
}

fn column_type(column: &Column) -> Result<ResultType, Refusal> {
    let ty = column
        .ret_type
        .as_ref()
        .ok_or(Refusal::FieldType(Site::UNLOCATED))?;
    Ok(ResultType {
        sql_type: field_type(ty).ok_or(Refusal::FieldType(Site::UNLOCATED))?,
        nullable: nullable(ty),
    })
}

/// A column passes stored values through; any other expression produces them.
fn declared_type(expr: &Expression, ty: &FieldType) -> Option<SqlType> {
    match expr {
        Expression::Column(_) | Expression::CorrelatedColumn(_) | Expression::Constant(_) => {
            field_type(ty)
        }
        _ => result_type(ty),
    }
}

/// Where a refusal happened: the root expression's index in the bound set,
/// then the argument index at each call below it. Rendered as `2.0.1`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExprPath(pub Vec<usize>);

impl fmt::Display for ExprPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (depth, index) in self.0.iter().enumerate() {
            if depth > 0 {
                f.write_str(".")?;
            }
            write!(f, "{index}")?;
        }
        Ok(())
    }
}

/// The refused node in its expression set and the host's own text for it.
/// The binder locates a refusal once, at the deepest node that produced it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Site {
    /// The node's position in the bound expression set.
    pub path: ExprPath,
    /// The host's `string_with_ctx` text for the node.
    pub node: Option<String>,
}

impl Site {
    /// A refusal produced below `Attachments::attach` before it knows the node.
    pub const UNLOCATED: Self = Self {
        path: ExprPath(Vec::new()),
        node: None,
    };
}

/// The constant's value cannot be represented at its declared SQL type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiteralRule {
    /// A DECIMAL value retains more fractional digits than its declared scale.
    ScaleExceedsDeclared,
    /// A DECIMAL coefficient at the declared scale exceeds the declared precision.
    PrecisionOverflow,
    /// A temporal value has no packed DATE/DATETIME/TIMESTAMP form.
    DateTimePacking,
    /// TiForth refused the literal for its declared type.
    Unrepresentable,
}

/// The column does not name the matching slot of the reader layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotRule {
    /// The column's index is negative or past the reader layout.
    Index,
    /// A virtual (generated) column has no stored slot.
    Virtual,
    /// The slot holds another column.
    Identity,
    /// The slot's SQL type or nullability differs from the column's.
    Declaration,
}

/// The host check that declined to offer a call to the shared catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanRule {
    /// The expression was never planned (no planner construction ran).
    Unplanned,
    /// The call has no protobuf signature.
    Unspecified,
    /// castRealAsString of a FLOAT formats as float32; TiForth binds only DOUBLE.
    FloatAsString,
    /// A result or argument field type is missing or not carried.
    Declaration,
    /// A collation, charset or width option has no shared mapping.
    CallOption,
    /// The call has the wrong number of arguments for its options.
    Arity,
    /// An argument has no logical type.
    Operand,
    /// The attached arguments differ from the operands the call was planned for.
    OperandContract,
    /// The catalog's result type differs from the host's declared result.
    Result,
    /// An operand of an arithmetic call has overflow text the host cannot
    /// render ([`renders_operand_text`]). Go renders it; listed in the
    /// refusal inventory (#refine:#177).
    Diagnostic,
    /// The shared binding keeps this documented case native.
    Unsupported,
    /// A cached DECIMAL multiplication cannot use one execution's parameter widths.
    DecimalMultiplyParameter,
    /// The call has no reader for an operand's physical layout.
    Layout,
    /// The call needs a statement value planning does not have.
    Statement,
}

/// Why a host expression set stays on the native evaluator. Every binder
/// refusal is one of these; [`fmt::Display`] below is its only rendering.
#[derive(Clone, Debug)]
pub enum Refusal {
    /// A parameter marker or deferred constant has no value while planning.
    DeferredConstant(Site),
    /// The constant's datum has no literal form for its declared SQL type.
    LiteralType(Site),
    /// The constant's value does not fit its declared type.
    LiteralValue(Site, LiteralRule),
    /// The declared field type has no shared SQL mapping.
    FieldType(Site),
    /// A column is not the matching reader slot.
    ColumnSlot(Site, SlotRule),
    /// A host check did not offer the call, or its operands changed.
    CallNotPlanned(Site, PlanRule),
    /// The shared catalog refused the planned call.
    CatalogRejected(Site, Arc<UnsupportedCall>),
    /// A host-registered native function did not bind.
    Registry(Site),
    /// The expression kind has no bound form.
    ExpressionVariant(Site),
    /// The bound result type or nullability differs from the host field.
    ResultIncompatible(Site),
}

impl Refusal {
    /// The refused node.
    pub fn site(&self) -> &Site {
        match self {
            Self::DeferredConstant(site)
            | Self::LiteralType(site)
            | Self::LiteralValue(site, _)
            | Self::FieldType(site)
            | Self::ColumnSlot(site, _)
            | Self::CallNotPlanned(site, _)
            | Self::CatalogRejected(site, _)
            | Self::Registry(site)
            | Self::ExpressionVariant(site)
            | Self::ResultIncompatible(site) => site,
        }
    }

    fn site_mut(&mut self) -> &mut Site {
        match self {
            Self::DeferredConstant(site)
            | Self::LiteralType(site)
            | Self::LiteralValue(site, _)
            | Self::FieldType(site)
            | Self::ColumnSlot(site, _)
            | Self::CallNotPlanned(site, _)
            | Self::CatalogRejected(site, _)
            | Self::Registry(site)
            | Self::ExpressionVariant(site)
            | Self::ResultIncompatible(site) => site,
        }
    }

    /// The variant name, used as the `reason` field of a fallback log.
    pub fn reason(&self) -> &'static str {
        match self {
            Self::DeferredConstant(_) => "DeferredConstant",
            Self::LiteralType(_) => "LiteralType",
            Self::LiteralValue(..) => "LiteralValue",
            Self::FieldType(_) => "FieldType",
            Self::ColumnSlot(..) => "ColumnSlot",
            Self::CallNotPlanned(..) => "CallNotPlanned",
            Self::CatalogRejected(..) => "CatalogRejected",
            Self::Registry(_) => "Registry",
            Self::ExpressionVariant(_) => "ExpressionVariant",
            Self::ResultIncompatible(_) => "ResultIncompatible",
        }
    }

    /// The rule that refused, for the variants that have more than one.
    pub fn rule(&self) -> Option<&dyn fmt::Debug> {
        match self {
            Self::LiteralValue(_, rule) => Some(rule),
            Self::ColumnSlot(_, rule) => Some(rule),
            Self::CallNotPlanned(_, rule) => Some(rule),
            _ => None,
        }
    }

    /// The shared catalog's refusal, with its resolved signature and cause.
    pub fn catalog_error(&self) -> Option<&UnsupportedCall> {
        match self {
            Self::CatalogRejected(_, error) => Some(error),
            _ => None,
        }
    }

    /// Render the node text again from `roots`, the untouched expressions
    /// the bound set was resolved from. Binding can move a literal's bytes
    /// out of the bound set, so its own text can lack them.
    pub fn describe_from(&mut self, roots: &[Expression]) {
        let site = self.site_mut();
        let Some((&root, args)) = site.path.0.split_first() else {
            return;
        };
        let mut node = roots.get(root);
        for &index in args {
            node = match node {
                Some(Expression::ScalarFunction(call)) => call.args.get(index),
                _ => None,
            };
        }
        if let Some(text) =
            node.and_then(|node| crate::scalar_function::string_with_ctx(node, &crate::NoColumns))
        {
            site.node = Some(text);
        }
    }

    /// Record the node on a refusal that its producer could not locate.
    fn locate(mut self, path: &[usize], expr: &Expression) -> Self {
        let site = self.site_mut();
        if site.node.is_none() {
            site.path = ExprPath(path.to_vec());
            site.node = Some(
                crate::scalar_function::string_with_ctx(expr, &crate::NoColumns)
                    .unwrap_or_else(|| "?".to_owned()),
            );
        }
        self
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "reason={}", self.reason())?;
        if let Some(rule) = self.rule() {
            write!(f, " rule={rule:?}")?;
        }
        let site = self.site();
        write!(
            f,
            " path={} node={:?}",
            site.path,
            site.node.as_deref().unwrap_or("?")
        )?;
        if let Some(error) = self.catalog_error() {
            write!(f, " signature={}", error.signature())?;
            if let Some(cause) = error.cause() {
                write!(f, " cause={cause:?}")?;
            }
            write!(f, " error={:?}", error.to_string())?;
        }
        Ok(())
    }
}

/// Why planning did not produce a bound call.
#[derive(Clone, Debug)]
pub enum PlanRefusal {
    /// The shared catalog declined the offered call. The SQL adapter can
    /// leave the expression with its native executor.
    Catalog(Arc<UnsupportedCall>),
    /// A host check declined to offer the call.
    Host(PlanRule),
}

impl From<PlanRule> for PlanRefusal {
    fn from(rule: PlanRule) -> Self {
        Self::Host(rule)
    }
}

pub(crate) type PlannedCall = Result<Arc<Planned>, PlanRefusal>;

/// A call planned for TiForth: its binding and, for an arithmetic call, the
/// operands of its overflow text.
#[derive(Debug)]
pub(crate) struct Planned {
    call: BoundCall,
    /// The planned call renders it only when it reports an overflow. Its
    /// `Debug` renders it, so the built-plan check compares the text too.
    #[allow(dead_code)]
    operand_text: Option<Arc<OperandText>>,
}

impl std::ops::Deref for Planned {
    type Target = BoundCall;

    fn deref(&self) -> &BoundCall {
        &self.call
    }
}

/// Go's overflow text for an arithmetic call (`builtin_arithmetic.go:246`,
/// `:662`, `:700`, `:716`: `fmt.Sprintf("(%s + %s)", args[0].StringWithCtx,
/// args[1].StringWithCtx)`), from the operands the call was planned with.
/// Calls are planned once the physical plan is final ([`plan_unplanned`]
/// from `physical_optimize`), so these are the operands the executor
/// evaluates; the text is rendered only when the call reports the overflow
/// (#refine:#177).
pub(crate) struct OperandText {
    sig: &'static str,
    operands: [Expression; 2],
}

impl OperandText {
    fn render(&self) -> Option<String> {
        let [left, right] = &self.operands;
        let text = |operand| crate::scalar_function::string_with_ctx(operand, &crate::NoColumns);
        tiforth_host_binding::arithmetic_diagnostic_text(self.sig, &text(left)?, &text(right)?)
    }
}

impl fmt::Debug for OperandText {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("OperandText")
            .field(&self.render())
            .finish()
    }
}

/// Whether Go's overflow text names this signature's operands.
fn has_operand_text(sig: &str) -> bool {
    tiforth_host_binding::arithmetic_signatures().any(|name| name.eq_ignore_ascii_case(sig))
}

/// Whether `string_with_ctx` renders `expr` under [`crate::NoColumns`],
/// without rendering it: `explain.rs`'s `None` cases. Go renders each of
/// them; the call is refused until the host renders them as Go does
/// (refusal inventory, #refine:#177).
fn renders_operand_text(expr: &Expression) -> bool {
    match expr {
        Expression::Column(column) => match (column.is_hidden, column.virtual_expr.as_deref()) {
            (true, Some(virtual_expr)) => renders_operand_text(virtual_expr),
            _ => true,
        },
        Expression::CorrelatedColumn(_) => true,
        Expression::ScalarFunction(function) => {
            // `cast(arg, RetType.String())` needs the cast's result type.
            !(function.args.len() == 1
                && function.func_name.lowercase() == "cast"
                && function.ret_type.is_none())
                && function.args.iter().all(renders_operand_text)
        }
        Expression::Constant(constant) => constant_renders(constant),
        Expression::ScalarSubQuery(subquery) => constant_renders(&subquery.embedded_constant()),
    }
}

fn constant_renders(constant: &Constant) -> bool {
    if constant.param_marker.is_some() {
        // `?` under `NoColumns`.
        return true;
    }
    if let Some(deferred) = &constant.deferred_expr {
        return renders_operand_text(deferred);
    }
    // Only a value carrying bytes can fail `Datum::truncated_stringify` or
    // its UTF-8 check: bytes that are not UTF-8 in their first 64, a
    // character cut at the 64th byte, or `Raw` that does not decode.
    match &constant.value {
        Datum::String(_)
        | Datum::Bytes(_)
        | Datum::Json(_)
        | Datum::Enum(..)
        | Datum::Set(..)
        | Datum::Raw(_) => crate::explain::constant_value_text(&constant.value).is_some(),
        _ => true,
    }
}

fn contains_parameter(expr: &Expression) -> bool {
    match expr {
        Expression::Constant(value) => {
            value.param_marker.is_some()
                || value
                    .deferred_expr
                    .as_deref()
                    .is_some_and(contains_parameter)
        }
        Expression::ScalarFunction(call) => call.args.iter().any(contains_parameter),
        _ => false,
    }
}

thread_local! {
    /// Set inside [`build_unplanned`].
    static BUILD_UNPLANNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a final physical plan's calls are planned (#refine:#177). Calls
/// are planned once, when `physical_optimize` has finished rewriting them
/// and before the plan is cached ([`crate::plan_tiforth_calls`]); building
/// an expression plans nothing, since later rewrites replace operands, types
/// and nullability in place. Only a node with TiForth on plans; with the
/// switch off, optimizing runs no TiForth code. The switch is per statement,
/// so a plan can be optimized by one switch and executed by the other (a
/// cached prepared plan, a session that overrides the node). Every reader of
/// a plan therefore first plans what is still unplanned ([`plan_unplanned`]);
/// a plan made at the end of optimizing is kept.
pub(crate) fn plans_final_calls() -> bool {
    tidb_config::config_tree::config::global_tiforth_enabled() && !BUILD_UNPLANNED.get()
}

/// Run `build` as a node with TiForth off would: the plans it optimizes on
/// this thread stay unplanned. For tests of a plan optimized by one switch
/// and executed by the other.
#[doc(hidden)]
pub fn build_unplanned<R>(build: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            BUILD_UNPLANNED.set(self.0);
        }
    }
    let _restore = Restore(BUILD_UNPLANNED.replace(true));
    build()
}

/// Plan each still unplanned call in `expressions`, operands first. A call
/// over an operand planned here is planned again: its plan read that
/// operand's layout and result while it was unplanned. A failed plan is
/// stored too, so the route refuses it. The end of `physical_optimize`
/// calls this for root Projection and Selection expressions
/// ([`crate::plan_tiforth_calls`]); the TiForth route calls it before it
/// reads a plan, and before binding can move a literal's bytes out of an
/// operand, for a plan that was not optimized with TiForth on.
pub fn plan_unplanned(expressions: &mut [Expression]) {
    for expr in expressions {
        plan_unplanned_call(expr);
    }
}

/// [`plan_unplanned`] for one root; whether it planned anything in it.
fn plan_unplanned_call(expr: &mut Expression) -> bool {
    let Expression::ScalarFunction(function) = expr else {
        return false;
    };
    let mut operand_planned = false;
    for arg in &mut function.args {
        operand_planned |= plan_unplanned_call(arg);
    }
    if !operand_planned && function.tiforth_call.is_some() {
        return false;
    }
    function.tiforth_call = Some(plan_call(function));
    true
}

/// Test builds only: each call planned when its plan was optimized must plan
/// the same now, a refusal and the overflow text included. A call changed
/// after planning (its result type, an operand) would otherwise bind a stale
/// plan on the TiForth route.
///
/// One known case is listed instead of failing (#refine:#172): a prepared
/// statement's `?` has no type while the statement is optimized, so its call is
/// refused for the operand ([`PlanRule::Operand`]). The execution's value
/// types the marker, but the built refusal stays: a call that plans now is
/// kept native, and one refused now is recorded under the wrong reason.
/// Only a call [`note_parameter_refusals`] saw with that refusal and a
/// parameter operand is listed. #172 removes this.
#[cfg(any(test, feature = "tiforth-plan-check"))]
fn check_built_plans(expressions: &[Expression]) {
    for expr in expressions {
        let Expression::ScalarFunction(function) = expr else {
            continue;
        };
        check_built_plans(&function.args);
        if let Some(built) = &function.tiforth_call {
            let now = {
                // Only tidb-executor's tests turn the check on, and they build
                // the instrumented TiForth copy, which records each resolution
                // for the host-parity reports. This second planning is the
                // check's own, so this thread's resolutions stay out of them.
                #[cfg(feature = "tiforth-plan-check")]
                let _unrecorded = tiforth_functions::scalar::host_parity_binding::unrecorded();
                plan_call(function)
            };
            let text = call_text(expr);
            if matches!(built, Err(PlanRefusal::Host(PlanRule::Operand)))
                && PARAMETER_REFUSALS.lock().unwrap().contains(&text)
            {
                list_parameter_refusal(&text, &now);
                continue;
            }
            let built = format!("{built:?}");
            let now = format!("{now:?}");
            assert!(
                built == now,
                "TiForth plan of {text} changed after it was built\n built: {built}\n   now: {now}",
            );
        }
    }
}

#[cfg(any(test, feature = "tiforth-plan-check"))]
fn call_text(expr: &Expression) -> String {
    match crate::scalar_function::string_with_ctx(expr, &crate::NoColumns) {
        Some(text) => text,
        None => match expr {
            Expression::ScalarFunction(function) => function.func_name.to_string(),
            _ => String::new(),
        },
    }
}

/// Test builds with the built-plan check only (#refine:#172): the calls an
/// executor's copy carried with a planned [`PlanRule::Operand`] refusal
/// over a parameter operand, by their text once the markers are detached.
#[cfg(any(test, feature = "tiforth-plan-check"))]
static PARAMETER_REFUSALS: std::sync::Mutex<std::collections::BTreeSet<String>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Test builds with the built-plan check only (#refine:#172): remembers each
/// call in `expression` refused when planned for an operand while an operand
/// holds a parameter marker. Called right before the markers are detached.
#[cfg(any(test, feature = "tiforth-plan-check"))]
pub(crate) fn note_parameter_refusals(expression: &Expression) {
    fn walk(built: &Expression, detached: &Expression, found: &mut Vec<String>) {
        let (Expression::ScalarFunction(call), Expression::ScalarFunction(copy)) =
            (built, detached)
        else {
            return;
        };
        for (arg, copied) in call.args.iter().zip(&copy.args) {
            walk(arg, copied, found);
        }
        if matches!(
            call.tiforth_call,
            Some(Err(PlanRefusal::Host(PlanRule::Operand)))
        ) && call.args.iter().any(contains_parameter)
        {
            found.push(call_text(detached));
        }
    }
    let mut detached = expression.clone();
    detached.detach_markers();
    let mut found = Vec::new();
    walk(expression, &detached, &mut found);
    if !found.is_empty() {
        PARAMETER_REFUSALS.lock().unwrap().extend(found);
    }
}

/// One listed call: on stderr, and appended to the file named by
/// `TIDB_TIFORTH_PLAN_CHECK_EXEMPT` when it is set.
#[cfg(any(test, feature = "tiforth-plan-check"))]
fn list_parameter_refusal(text: &str, now: &PlannedCall) {
    let thread = std::thread::current();
    let test = thread.name().unwrap_or("?");
    let line = match now {
        Ok(_) => format!(
            "#refine:#172 parameter call kept native by its build-time refusal: {text} [{test}]"
        ),
        Err(refusal) => format!(
            "#refine:#172 parameter call refusal reason differs: built Host(Operand), now {refusal:?}: {text} [{test}]"
        ),
    };
    eprintln!("{line}");
    if let Some(path) = std::env::var_os("TIDB_TIFORTH_PLAN_CHECK_EXEMPT") {
        use std::io::Write as _;
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(file, "{line}");
        }
    }
}

/// Offer the call exactly as the plan states it. The shared binding derives
/// its options from these facts, while the shared catalog decides whether
/// the call can execute.
pub(crate) fn plan_call(call: &crate::scalar_function::ScalarFunction) -> PlannedCall {
    plan_call_with(call, None)
}

/// [`plan_call`] over operands bound nullable where the plan declares them
/// NOT NULL. Only a stored table column keeps its declared NOT NULL as a
/// TiForth input, so a call over another input (a UNION ALL column, which
/// Rust TiDB keeps NOT NULL over a NULL arm) is planned again with those
/// operands, and its result, nullable (#refine:#155). Every other fact of
/// the call is the plan's.
fn plan_call_relaxed(
    call: &crate::scalar_function::ScalarFunction,
    operands: &[ResultType],
) -> PlannedCall {
    plan_call_with(call, Some(operands))
}

fn plan_call_with(
    call: &crate::scalar_function::ScalarFunction,
    operands: Option<&[ResultType]>,
) -> PlannedCall {
    use PlanRule::{Declaration, Diagnostic, Operand};
    let args = &call.args;
    if operands.is_some_and(|operands| operands.len() != args.len()) {
        return Err(PlanRule::Arity.into());
    }
    // A relaxed operand and the call's result drop the plan's NOT NULL.
    let relaxed = |index: Option<usize>, ty: &FieldType| {
        let mut ty = ty.clone();
        let relax = match (operands, index) {
            (Some(operands), Some(index)) => operands[index].nullable,
            (Some(_), None) => true,
            (None, _) => false,
        };
        if relax {
            ty.del_flag(tidb_datatype::FieldTypeFlags::NOT_NULL);
        }
        ty
    };
    let native = &relaxed(None, call.ret_type.as_ref().ok_or(Declaration)?);
    let static_types = args
        .iter()
        .enumerate()
        .map(|(index, arg)| Some(relaxed(Some(index), arg.static_type()?)))
        .collect::<Vec<_>>();
    use ScalarFuncSig as Sig;
    let code = call.pb_code();
    // A call with no signature is refused before its operands are typed.
    if code == Sig::Unspecified {
        return Err(declined(code, Decline::Unspecified));
    }
    if code == Sig::MultiplyDecimal && args.iter().any(contains_parameter) {
        return Err(PlanRule::DecimalMultiplyParameter.into());
    }
    let binding = BINDING.read().unwrap();
    let arguments = args
        .iter()
        .zip(&static_types)
        .enumerate()
        .map(|(index, (arg, static_type))| {
            let declared = wire(static_type.as_ref()?);
            Some(WireOperand {
                bound: match operands {
                    Some(operands) => operands[index],
                    None => logical_type(arg)?,
                },
                layout: match arg {
                    Expression::ScalarFunction(function) => match &function.tiforth_call {
                        Some(Ok(planned)) => planned.result_layout(),
                        _ => PhysicalLayout::Default,
                    },
                    _ => binding.column_layout(&declared),
                },
                declared,
                node: operand_node(arg),
            })
        })
        .collect::<Option<Vec<_>>>()
        .ok_or(Operand)?;
    let mut result = wire(native);
    // A byte-string result declares the collation its values carry. Any
    // other result carries the call's evaluation collation, as Go
    // `expr_to_pb` serializes it: LOCATE and an ENUM/SET string comparison
    // compare under it.
    {
        use FieldTypeCode::*;
        if !matches!(
            native.code(),
            Varchar | VarString | String | TinyBlob | Blob | MediumBlob | LongBlob | Enum | Set
        ) {
            result.collate = collate(call.collation.charset_and_collation().1);
        }
    }
    // A fitted division has a result scale below Go's scale cap. Its planned
    // types determine the precision increment, including a session value of
    // zero. Do not bind it against the generic planning snapshot's default.
    let division_statement = if code == Sig::DivideDecimal {
        let [left, _] = &arguments[..] else {
            return Err(PlanRule::Arity.into());
        };
        let SqlKind::Decimal {
            scale: left_scale, ..
        } = left.bound.sql_type.kind
        else {
            return Err(Operand.into());
        };
        let SqlKind::Decimal {
            scale: result_scale,
            ..
        } = result
            .result_type()
            .map_err(|decline| declined(code, decline))?
            .kind
        else {
            return Err(Declaration.into());
        };
        if result_scale == 30 {
            return Err(PlanRule::Layout.into());
        }
        let increment = result_scale
            .checked_sub(left_scale)
            .ok_or(PlanRule::Result)?;
        Some(StatementSettings {
            div_precision_increment: increment,
            ..PLANNING.clone()
        })
    } else {
        None
    };
    let bound = binding
        .bind_node(
            &WireCall {
                sig: code.as_str_name(),
                result,
                arguments: &arguments,
                metadata: CallMetadata::InUnion(call.cast_in_union()),
                // The SQL planner knows the explicit-cast policy of FromBinary
                // and ToBinary, so the binding never needs the consuming call.
                explicit_cast_policy: Some(call.cannot_convert_string_as_warning()),
                parent: None,
            },
            SessionCapabilities::default(),
            division_statement.as_ref().unwrap_or(&PLANNING),
            // Go's overflow text is rendered only when the call reports the
            // overflow ([`OperandText`]), never while planning.
            |_| Ok(None),
        )
        .map_err(|error| match error {
            TreeError::Declined(decline) => declined(code, decline),
            TreeError::Host(rule) => PlanRefusal::Host(rule),
            // `bind_node` attaches no operands, so it reports none.
            TreeError::Expression(_) => PlanRefusal::Host(PlanRule::OperandContract),
        })?
        .call;
    drop(binding);
    let (call, operand_text) = match &args[..] {
        [left, right] if has_operand_text(code.as_str_name()) => {
            // Go's overflow text names each operand's `StringWithCtx`; an
            // operand the host cannot render refuses the call.
            if !(renders_operand_text(left) && renders_operand_text(right)) {
                return Err(Diagnostic.into());
            }
            let text = Arc::new(OperandText {
                sig: code.as_str_name(),
                operands: [left.clone(), right.clone()],
            });
            let render = Arc::clone(&text);
            let call = bound
                .with_arithmetic_diagnostic_renderer(Arc::new(move || {
                    let text = render.render();
                    debug_assert!(text.is_some(), "planning checked the operand text");
                    text.unwrap_or_default()
                }))
                .map_err(|_| declined(code, Decline::Unsupported("arithmetic diagnostic text")))?;
            (call, Some(text))
        }
        _ => (bound, None),
    };
    Ok(Arc::new(Planned { call, operand_text }))
}

/// What an operand is in the plan, as far as the shared binding reads it.
/// Go serializes a correlated column's current value as a constant; it is
/// never a binary literal, which is all the binding distinguishes.
fn operand_node(arg: &Expression) -> OperandNode<'static> {
    match arg {
        Expression::Column(_) | Expression::CorrelatedColumn(_) => OperandNode::Column,
        Expression::Constant(c) if matches!(c.value, Datum::BinaryLiteral(_)) => {
            OperandNode::Constant(ConstantKind::BinaryLiteral)
        }
        Expression::ScalarFunction(function) => OperandNode::Call(function.pb_code().as_str_name()),
        _ => OperandNode::Constant(ConstantKind::Other),
    }
}

/// The host's refusal for a shared decline. A catalog refusal keeps its
/// resolved signature and cause; every other decline is a host rule.
fn declined(code: ScalarFuncSig, decline: Decline) -> PlanRefusal {
    use PlanRule::{Arity, CallOption, Declaration, Layout, Statement, Unsupported};
    PlanRefusal::Host(match decline {
        Decline::Catalog(RegistryError::Standard(error)) => {
            return PlanRefusal::Catalog(Arc::new(error));
        }
        Decline::Catalog(_) => {
            return PlanRefusal::Catalog(Arc::new(UnsupportedCall::unavailable(
                code.as_str_name(),
            )));
        }
        Decline::Unspecified => PlanRule::Unspecified,
        // Go castRealAsString formats a FLOAT argument as float32; TiForth
        // binds castrealasstring only to CastDoubleAsBytes. This is the only
        // case the shared binding keeps native for this signature.
        Decline::Unsupported(_) if code == ScalarFuncSig::CastRealAsString => {
            PlanRule::FloatAsString
        }
        Decline::Unsupported(_) => Unsupported,
        Decline::FieldType(_) | Decline::Carrier(_) | Decline::Output(_) => Declaration,
        Decline::Collation(_) | Decline::Charset | Decline::Metadata | Decline::Policy => {
            CallOption
        }
        Decline::Arity => Arity,
        Decline::Result => PlanRule::Result,
        Decline::Layout => Layout,
        Decline::Statement(_) => Statement,
    })
}

/// Rust TiDB's binding: the standard catalog, SIGN's documented zero result
/// for NaN and the declarations its data path carries.
fn host_binding() -> HostBinding {
    HostBinding::new(
        HostSemantics {
            nan_sign: NanSign::Zero,
        },
        TIDB_CARRIERS,
    )
    .with_decimal_product_storage(tiforth_types::DecimalProductStorage::MulMysql)
}

static BINDING: LazyLock<RwLock<HostBinding>> = LazyLock::new(|| RwLock::new(host_binding()));

/// The planner binds a call when it builds it, before any execution
/// snapshot exists. Binding reads the snapshot only for the statement clock,
/// so a call that reads it stays native, as it did when TiForth took the
/// clock as an operand.
static PLANNING: LazyLock<StatementSettings> = LazyLock::new(|| StatementSettings {
    flags: KnownSourceFlags::try_from_raw(RawSourceFlags {
        sql_mode_raw: 0,
        sql_mode_known: 0,
        conversion_flags_raw: 0,
        pushdown_flags_raw: None,
        error_levels_raw: [0; 7],
    })
    .expect("empty source flags are valid"),
    time_zone: CivilTimeZone::UTC,
    now: None,
    div_precision_increment: 4,
    default_week_format: None,
    max_allowed_packet: None,
    block_encryption_mode: None,
});

/// Install the native overloads into the SQL planner's registry.
pub fn install_functions(install: impl FnOnce(&mut FunctionRegistry)) {
    // The executor test binary also links the normal executor through
    // tidb-session. Both callers share this binding, so the guard must
    // have the same lifetime and linkage as the registry itself.
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        let mut binding = BINDING.write().unwrap();
        let current = std::mem::replace(&mut *binding, host_binding());
        *binding = current
            .with_host_functions(|registry| {
                install(registry);
                Ok(())
            })
            .unwrap_or_else(|_| unreachable!("the installer reports no registry error"));
    });
}

/// Find the first catalog refusal in a row-bound Projection. Native scalars
/// bind through the Projection registry and do not use their planned call.
/// The caller plans unplanned calls first ([`plan_unplanned`]).
pub fn first_projection_rejection(expressions: &[Expression]) -> Option<&UnsupportedCall> {
    expressions.iter().find_map(|expr| {
        let Expression::ScalarFunction(call) = expr else {
            return None;
        };
        first_projection_rejection(&call.args).or_else(|| {
            if NativeScalar::resolved(call).is_some() {
                return None;
            }
            match call.tiforth_call.as_ref()? {
                Err(PlanRefusal::Catalog(error)) => Some(error.as_ref()),
                _ => None,
            }
        })
    })
}

/// A DECIMAL value at exactly the declared scale. Padding to a larger scale
/// is exact; a value with more fractional digits than declared, or one
/// whose coefficient needs more digits than the declared precision, is not
/// representable and stays native.
pub(crate) fn decimal_slot(
    value: &Decimal,
    precision: u8,
    scale: u8,
) -> Result<Scalar<'static>, LiteralRule> {
    let target_scale = u32::from(scale);
    if value.storage_scale() > target_scale {
        return Err(LiteralRule::ScaleExceedsDeclared);
    }
    let padded =
        (value.storage_scale() < target_scale).then(|| value.round_to_scale(i32::from(scale)));
    let value = padded.as_ref().unwrap_or(value);
    let digits = value.coefficient_digits();
    if digits.trim_start_matches('0').len() > usize::from(precision) {
        return Err(LiteralRule::PrecisionOverflow);
    }
    let coefficient = if value.is_negative() {
        format!("-{digits}").parse()
    } else {
        digits.parse()
    }
    .map_err(|_| LiteralRule::PrecisionOverflow)?;
    Ok(Scalar::Decimal { coefficient, scale })
}

fn literal(c: &mut Constant, moved_bytes: &mut bool) -> Result<BoundExpression, Refusal> {
    use Refusal::{DeferredConstant, FieldType as Field, LiteralType, LiteralValue};
    const HERE: Site = Site::UNLOCATED;
    if c.param_marker.is_some() || c.deferred_expr.is_some() {
        return Err(DeferredConstant(HERE));
    }
    let ty = c
        .ret_type
        .as_ref()
        .and_then(field_type)
        .ok_or(Field(HERE))?;
    let unrepresentable = |_| LiteralValue(HERE, LiteralRule::Unrepresentable);
    if matches!(ty.kind, SqlKind::Binary(_)) {
        if c.value.is_null() {
            return BoundExpression::bytes_literal(ty, None).map_err(unrepresentable);
        }
        if matches!(
            c.value,
            Datum::String(_) | Datum::Bytes(_) | Datum::BinaryLiteral(_)
        ) {
            // Transfer the normally slot-resolved execution plan's allocation.
            // The physical template remains unchanged for native fallback.
            let bytes = match std::mem::take(&mut c.value) {
                Datum::String(s) => s.into_bytes(),
                Datum::Bytes(s) => s,
                Datum::BinaryLiteral(s) => s.into_bytes(),
                _ => unreachable!(),
            };
            *moved_bytes = true;
            return BoundExpression::owned_bytes_literal(ty, Some(bytes)).map_err(unrepresentable);
        }
        return Err(LiteralType(HERE));
    }
    BoundExpression::literal(ty, scalar_input(&c.value, ty)?).map_err(unrepresentable)
}

fn scalar_input(value: &Datum, ty: SqlType) -> Result<Scalar<'static>, Refusal> {
    use Refusal::{LiteralType, LiteralValue};
    const HERE: Site = Site::UNLOCATED;
    let packed = |t: &tidb_datatype::Time, fsp| {
        let packed = t
            .to_packed_uint()
            .map_err(|_| LiteralValue(HERE, LiteralRule::DateTimePacking))?;
        tiforth_types::DateTimeValue::from_packed(packed, fsp)
            .map_err(|_| LiteralValue(HERE, LiteralRule::DateTimePacking))
    };
    Ok(match (value, ty.kind) {
        (Datum::String(text), SqlKind::Binary(_)) => {
            Scalar::OwnedBytes(text.bytes().to_vec().into())
        }
        (Datum::Bytes(bytes), SqlKind::Binary(_)) => Scalar::OwnedBytes(bytes.clone().into()),
        (Datum::BinaryLiteral(bytes), SqlKind::Binary(_)) => {
            Scalar::OwnedBytes(bytes.clone().into_bytes().into())
        }
        (Datum::Null, SqlKind::Binary(_)) => Scalar::Bytes(None),
        (Datum::Int(n), SqlKind::Signed { .. }) => Scalar::I64(Some(*n)),
        (Datum::UInt(n), SqlKind::Unsigned { .. }) => Scalar::U64(Some(*n)),
        (Datum::Real(n), SqlKind::Float64) => Scalar::F64(Some(*n)),
        (Datum::Decimal(value), SqlKind::Decimal { precision, scale }) => {
            decimal_slot(value, precision, scale).map_err(|rule| LiteralValue(HERE, rule))?
        }
        (Datum::Float32(n) | Datum::Real(n), SqlKind::Float32) => Scalar::F32(*n as f32),
        (Datum::Time(t), SqlKind::Date) => Scalar::Date(packed(t, 0)?),
        (Datum::Time(t), SqlKind::Timestamp { fsp }) => Scalar::Timestamp(packed(t, fsp)?),
        (
            Datum::Null,
            SqlKind::Float32
            | SqlKind::Date
            | SqlKind::Timestamp { .. }
            | SqlKind::Duration { .. }
            | SqlKind::VectorFloat32 { .. }
            | SqlKind::Decimal { .. },
        ) => Scalar::TypedNull(ty),
        (Datum::Time(t), SqlKind::DateTime { fsp }) => Scalar::DateTime(Some(packed(t, fsp)?)),
        (Datum::Null, SqlKind::Signed { .. }) => Scalar::I64(None),
        (Datum::Null, SqlKind::Unsigned { .. }) => Scalar::U64(None),
        (Datum::Null, SqlKind::Float64) => Scalar::F64(None),
        (Datum::Null, SqlKind::DateTime { .. }) => Scalar::DateTime(None),
        _ => return Err(LiteralType(HERE)),
    })
}

fn logical_type(expr: &Expression) -> Option<ResultType> {
    match expr {
        Expression::Column(column) => column_type(column).ok(),
        Expression::CorrelatedColumn(column) => column_type(&column.column).ok(),
        Expression::Constant(c) if c.param_marker.is_none() && c.deferred_expr.is_none() => {
            Some(ResultType {
                sql_type: field_type(c.ret_type.as_ref()?)?,
                nullable: c.value.is_null(),
            })
        }
        Expression::ScalarFunction(function) => {
            if let Some(Ok(bound)) = &function.tiforth_call {
                return Some(bound.result_type());
            }
            let ty = function.ret_type.as_ref()?;
            Some(ResultType {
                sql_type: result_type(ty)?,
                nullable: nullable(ty),
            })
        }
        _ => None,
    }
}

fn compatible_field(result: ResultType, declared: Option<SqlType>, _field: &FieldType) -> bool {
    let Some(native) = declared else {
        return false;
    };
    // MySQL uses signed BIGINT for comparison results; it can conservatively
    // declare nullable metadata, which the native executor keeps unchanged.
    (result.sql_type == native
        || matches!(
            (result.sql_type.kind, native.kind),
            (
                SqlKind::Boolean
                    | SqlKind::Signed {
                        original_bits: 64,
                        ..
                    },
                SqlKind::Signed {
                    original_bits: 64,
                    ..
                }
            )
        ))
    // Nullability is not compared. TiForth declares an input column
    // nullable unless it is a stored NOT NULL table column (#refine:#155),
    // so it can infer a nullable result where the plan declares NOT NULL.
    // The route binds that result as TiForth infers it; the client and the
    // operators above still read the plan's declaration, as natively.
    // Type, width and the other properties are compared through
    // `declared`, which the callers derive from `field`.
}

/// Native unique IDs are nonnegative i64. A repeated slot uses the high
/// bit and two plan indices so that binding can still validate the identity
/// against the first slot, even for three or more references.
pub fn input_field_id(unique_id: i64, first: usize, index: usize) -> Option<u64> {
    let id = u64::try_from(unique_id).ok()?;
    if first == index {
        return Some(id);
    }
    if first > index || first > i32::MAX as usize {
        return None;
    }
    Some((1 << 63) | ((first as u64) << 32) | u64::from(u32::try_from(index).ok()?))
}

fn slot(column: &Column, schema: LogicalSchema<'_>) -> Result<usize, Refusal> {
    let refuse = |rule| Refusal::ColumnSlot(Site::UNLOCATED, rule);
    let index = usize::try_from(column.index).map_err(|_| refuse(SlotRule::Index))?;
    let field = schema.fields().get(index).ok_or(refuse(SlotRule::Index))?;
    let ty = column_type(column)?;
    if column.virtual_expr.is_some() {
        return Err(refuse(SlotRule::Virtual));
    }
    let first = if field.id >> 63 == 0 {
        index
    } else {
        ((field.id >> 32) & 0x7fff_ffff) as usize
    };
    if input_field_id(column.unique_id, first, index) != Some(field.id)
        || u64::try_from(column.unique_id).ok() != Some(schema.fields()[first].id)
    {
        return Err(refuse(SlotRule::Identity));
    }
    // An input can be declared nullable where the plan's column is NOT
    // NULL: only a stored table column keeps its NOT NULL as an input
    // (#refine:#155). The column then binds with the input's nullability.
    if field.sql_type != ty.sql_type || (ty.nullable && !field.nullable) {
        return Err(refuse(SlotRule::Declaration));
    }
    Ok(index)
}

/// A planned invocation identifies the producer, not its post-rewrite operands.
/// Key it by both; independent SQL calls are never merged by signature or text.
#[derive(Eq, Hash, PartialEq)]
enum PhysicalNode {
    Column(usize),
    Correlated(usize),
    Literal(*const Constant),
    Call(*const Planned, Vec<usize>),
    Native(*const crate::scalar_function::ScalarFunction, Vec<usize>),
}

#[derive(Default)]
struct Attachments<'a> {
    nodes: HashMap<PhysicalNode, (usize, BoundExpression)>,
    /// The root index and argument indices of the node being attached.
    path: Vec<usize>,
    registry: Option<&'a HostBinding>,
    correlated: Option<&'a mut CorrelatedBindings>,
    capabilities: SessionCapabilities,
    requirements: FunctionRequirements,
}

/// Outer-row cells referenced by one bound fragment, in runtime slot order.
/// Snapshot after Apply writes the row's values and before the inner opens.
#[derive(Default)]
pub struct CorrelatedBindings {
    slots: Vec<(Arc<RwLock<Datum>>, ResultType)>,
}

impl CorrelatedBindings {
    fn slot(&mut self, column: &CorrelatedColumn) -> Result<(usize, ResultType), Refusal> {
        const HERE: Site = Site::UNLOCATED;
        let cell = column
            .data
            .as_ref()
            .ok_or(Refusal::ExpressionVariant(HERE))?;
        let result = column_type(&column.column)?;
        match result.sql_type.kind {
            SqlKind::Binary(_)
            | SqlKind::Signed { .. }
            | SqlKind::Unsigned { .. }
            | SqlKind::Float32
            | SqlKind::Float64
            | SqlKind::Decimal { .. }
            | SqlKind::Date
            | SqlKind::Timestamp { .. }
            | SqlKind::DateTime { .. } => {}
            _ => return Err(Refusal::ExpressionVariant(HERE)),
        }
        if let Some(index) = self
            .slots
            .iter()
            .position(|(existing, ty)| Arc::ptr_eq(existing, cell) && *ty == result)
        {
            return Ok((index, result));
        }
        let index = self.slots.len();
        self.slots.push((cell.clone(), result));
        Ok((index, result))
    }

    pub fn snapshot(&self) -> Result<Vec<Scalar<'static>>, Refusal> {
        self.slots
            .iter()
            .map(|(cell, result)| {
                let value = cell
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scalar_input(&value, result.sql_type)
            })
            .collect()
    }
}

impl Attachments<'_> {
    fn intern(
        &mut self,
        key: PhysicalNode,
        make: impl FnOnce() -> Result<BoundExpression, Refusal>,
    ) -> Result<(usize, BoundExpression), Refusal> {
        let next = self.nodes.len();
        use std::collections::hash_map::Entry;
        Ok(match self.nodes.entry(key) {
            Entry::Occupied(e) => e.get().clone(),
            Entry::Vacant(e) => e.insert((next, make()?)).clone(),
        })
    }

    /// Attach `expr` at the current path; a refusal names its deepest node.
    fn attach(
        &mut self,
        expr: &mut Expression,
        input: LogicalSchema<'_>,
        moved_bytes: &mut bool,
    ) -> Result<(usize, BoundExpression), Refusal> {
        self.attach_node(expr, input, moved_bytes)
            .map_err(|refusal| refusal.locate(&self.path, expr))
    }

    fn attach_node(
        &mut self,
        expr: &mut Expression,
        input: LogicalSchema<'_>,
        moved_bytes: &mut bool,
    ) -> Result<(usize, BoundExpression), Refusal> {
        const HERE: Site = Site::UNLOCATED;
        let node = match expr {
            Expression::Constant(c) => {
                self.intern(PhysicalNode::Literal(c), || literal(c, moved_bytes))?
            }
            Expression::Column(column) => {
                let index = slot(column, input)?;
                self.intern(PhysicalNode::Column(index), || {
                    BoundExpression::column(index, input)
                        .map_err(|_| Refusal::ColumnSlot(HERE, SlotRule::Declaration))
                })?
            }
            Expression::CorrelatedColumn(column) => {
                let (index, result) = self
                    .correlated
                    .as_deref_mut()
                    .ok_or(Refusal::ExpressionVariant(HERE))?
                    .slot(column)?;
                self.intern(PhysicalNode::Correlated(index), || {
                    BoundExpression::runtime_input(RuntimeInputKind::Correlated, index, result)
                        .map_err(|_| Refusal::ExpressionVariant(HERE))
                })?
            }
            Expression::ScalarFunction(function) => {
                let native = self.registry.and_then(|_| NativeScalar::resolved(function));
                // A registered native function binds through the registry;
                // every other call uses its planned binding.
                let planned = match &function.tiforth_call {
                    _ if native.is_some() => None,
                    Some(Ok(planned)) => Some(planned),
                    Some(Err(PlanRefusal::Catalog(error))) => {
                        return Err(Refusal::CatalogRejected(HERE, error.clone()));
                    }
                    Some(Err(PlanRefusal::Host(rule))) => {
                        return Err(Refusal::CallNotPlanned(HERE, *rule));
                    }
                    None => return Err(Refusal::CallNotPlanned(HERE, PlanRule::Unplanned)),
                };
                let mut children = Vec::with_capacity(function.args.len());
                for (index, arg) in function.args.iter_mut().enumerate() {
                    self.path.push(index);
                    let child = self.attach(arg, input, moved_bytes);
                    self.path.pop();
                    children.push(child?);
                }
                let (ids, args): (Vec<_>, Vec<_>) = children.into_iter().unzip();
                if let Some(planned) = planned {
                    // The same planned call over the same operands binds the
                    // same way, relaxed or not.
                    self.intern(PhysicalNode::Call(Arc::as_ptr(planned), ids), || {
                        let operands = args
                            .iter()
                            .map(BoundExpression::result_type)
                            .collect::<Vec<_>>();
                        let relax = operands.len() == planned.argument_types().len()
                            && operands.iter().zip(planned.argument_types()).any(
                                |(bound, plan)| {
                                    bound.sql_type == plan.sql_type
                                        && bound.nullable
                                        && !plan.nullable
                                },
                            );
                        let call = if relax {
                            match plan_call_relaxed(function, &operands) {
                                Ok(call) => call,
                                Err(PlanRefusal::Catalog(error)) => {
                                    return Err(Refusal::CatalogRejected(HERE, error))
                                }
                                Err(PlanRefusal::Host(rule)) => {
                                    return Err(Refusal::CallNotPlanned(HERE, rule))
                                }
                            }
                        } else {
                            planned.clone()
                        };
                        BoundExpression::from_bound_call(call.call.clone(), args)
                            .map_err(|_| Refusal::CallNotPlanned(HERE, PlanRule::OperandContract))
                    })?
                } else {
                    let kind = native.ok_or(Refusal::Registry(HERE))?;
                    let field = function.ret_type.as_ref().ok_or(Refusal::FieldType(HERE))?;
                    let result = ResultType {
                        sql_type: field_type(field).ok_or(Refusal::FieldType(HERE))?,
                        nullable: nullable(field),
                    };
                    let registry = self.registry.ok_or(Refusal::Registry(HERE))?;
                    let call =
                        bind_native(registry, self.capabilities, kind, function, &args, result)?;
                    self.requirements = self.requirements.merge(call.requirements());
                    self.intern(PhysicalNode::Native(function as *const _, ids), || {
                        BoundExpression::from_bound_call(call, args)
                            .map_err(|_| Refusal::Registry(HERE))
                    })?
                }
            }
            _ => return Err(Refusal::ExpressionVariant(HERE)),
        };
        let field = expr.static_type().ok_or(Refusal::FieldType(HERE))?;
        if compatible_field(node.1.result_type(), declared_type(expr, field), field) {
            Ok(node)
        } else {
            Err(Refusal::ResultIncompatible(HERE))
        }
    }

    /// Attach each root at its own index; the first refusal stops the set.
    fn attach_all(
        &mut self,
        expressions: &mut [Expression],
        input: LogicalSchema<'_>,
        moved_bytes: &mut bool,
    ) -> Result<Vec<BoundExpression>, Refusal> {
        // Before any literal's bytes move: the check renders each planned
        // call's overflow text.
        #[cfg(any(test, feature = "tiforth-plan-check"))]
        {
            #[cfg(test)]
            let keeps_stale_plan = tests::KEEPS_STALE_PLAN.get();
            #[cfg(not(test))]
            let keeps_stale_plan = false;
            if !*moved_bytes && !keeps_stale_plan {
                check_built_plans(expressions);
            }
        }
        plan_unplanned(expressions);
        expressions
            .iter_mut()
            .enumerate()
            .map(|(index, expr)| {
                self.path = vec![index];
                self.attach(expr, input, moved_bytes)
                    .map(|(_, bound)| bound)
            })
            .collect()
    }
}

/// Attach a whole set of host expressions to one reader layout. The expression
/// slice keeps all planned identities alive until the local memo is discarded.
pub fn attach(
    expressions: &mut [Expression],
    input: LogicalSchema<'_>,
    moved_bytes: &mut bool,
) -> Result<Vec<BoundExpression>, Refusal> {
    Attachments::default().attach_all(expressions, input, moved_bytes)
}

pub fn attach_reopened(
    expressions: &mut [Expression],
    input: LogicalSchema<'_>,
    moved_bytes: &mut bool,
    correlated: &mut CorrelatedBindings,
) -> Result<Vec<BoundExpression>, Refusal> {
    Attachments {
        correlated: Some(correlated),
        ..Attachments::default()
    }
    .attach_all(expressions, input, moved_bytes)
}

fn bind_native(
    registry: &HostBinding,
    capabilities: SessionCapabilities,
    kind: NativeScalar,
    function: &crate::scalar_function::ScalarFunction,
    operands: &[BoundExpression],
    result: ResultType,
) -> Result<BoundCall, Refusal> {
    let arguments = operands
        .iter()
        .map(BoundExpression::result_type)
        .collect::<Vec<_>>();
    registry
        .bind_host_function(kind.name(), &arguments, result, function, capabilities)
        .map_err(|_| Refusal::Registry(Site::UNLOCATED))
}

pub fn attach_projection(
    expressions: &mut [Expression],
    input: LogicalSchema<'_>,
    moved_bytes: &mut bool,
    capabilities: SessionCapabilities,
) -> Result<(Vec<BoundExpression>, FunctionRequirements), Refusal> {
    attach_projection_with_bindings(expressions, input, moved_bytes, capabilities, None)
}

pub fn attach_projection_reopened(
    expressions: &mut [Expression],
    input: LogicalSchema<'_>,
    moved_bytes: &mut bool,
    capabilities: SessionCapabilities,
    correlated: &mut CorrelatedBindings,
) -> Result<(Vec<BoundExpression>, FunctionRequirements), Refusal> {
    attach_projection_with_bindings(
        expressions,
        input,
        moved_bytes,
        capabilities,
        Some(correlated),
    )
}

fn attach_projection_with_bindings(
    expressions: &mut [Expression],
    input: LogicalSchema<'_>,
    moved_bytes: &mut bool,
    capabilities: SessionCapabilities,
    correlated: Option<&mut CorrelatedBindings>,
) -> Result<(Vec<BoundExpression>, FunctionRequirements), Refusal> {
    let registry = BINDING.read().unwrap();
    let mut bindings = Attachments {
        registry: Some(&registry),
        correlated,
        capabilities,
        ..Attachments::default()
    };
    let outputs = bindings.attach_all(expressions, input, moved_bytes)?;
    Ok((outputs, bindings.requirements))
}

/// An output can have more conservative native/wire nullability than the
/// bound logical result. Never change the MySQL metadata to enable this path.
/// A refusal names output `index`.
pub fn compatible_output(
    index: usize,
    expr: &Expression,
    bound: &BoundExpression,
    wire: &FieldType,
) -> Result<(), Refusal> {
    // The wire field describes the same output as the expression, which
    // either passes a stored column through or produces new values.
    let declared = expr.static_type().and_then(|ty| declared_type(expr, ty));
    if declared.is_some()
        && declared == declared_type(expr, wire)
        && compatible_field(bound.result_type(), declared, wire)
    {
        Ok(())
    } else {
        Err(Refusal::ResultIncompatible(Site::UNLOCATED).locate(&[index], expr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::new_function::new_function;
    use tidb_datatype::{Datum, FieldTypeFlags};
    use tiforth_expression::{compat::SynchronousEvaluation, CompiledExpressions, RuntimeBindings};
    use tiforth_functions::scalar::{Scalar, ScalarFunction};
    use tiforth_types::LogicalField;

    thread_local! {
        /// Set while a test binds a plan it made stale on purpose, to see the
        /// route refuse it; the built-plan check would stop it first.
        pub(super) static KEEPS_STALE_PLAN: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
    }

    #[test]
    fn execution_zone_keeps_named_rules_and_checks_offset_seconds() {
        let ny = chrono_tz::America::New_York;
        assert_eq!(
            execution_zone(SessionTimeZone::Named(ny)),
            Ok(CivilTimeZone::Named(ny))
        );
        let fixed = |offset_secs| SessionTimeZone::Fixed {
            name: String::new(),
            offset_secs,
        };
        for seconds in [0, 20_700, -12_601] {
            assert_eq!(
                execution_zone(fixed(seconds)).ok(),
                CivilTimeZone::fixed(seconds)
            );
        }
        for seconds in [-86_400, 86_400, i32::MAX] {
            assert!(execution_zone(fixed(seconds)).is_err());
        }
    }

    #[test]
    fn local_execution_zone_uses_the_process_rules() {
        assert_eq!(
            execution_zone(SessionTimeZone::Local),
            Ok(CivilTimeZone::local())
        );
    }

    struct Context;
    impl tidb_exprctx::Columns for Context {
        fn get(&self, _: &[String]) -> Option<Datum> {
            None
        }
    }

    #[test]
    fn json_and_long_blob_use_the_planners_wire_width() {
        // Go ToPBFieldType converts the default uint32 maximum to -1.
        for code in [FieldTypeCode::Json, FieldTypeCode::LongBlob] {
            let mut ty = FieldType::new(code);
            let (width, scale) = code.default_length_and_decimal();
            assert_eq!(width, i64::from(u32::MAX));
            ty.set_flen(width);
            ty.set_decimal(scale);
            assert_eq!(wire_field(&ty).flen, -1);
            if code == FieldTypeCode::Json {
                assert!(matches!(field_type(&ty).unwrap().kind, SqlKind::Json(_)));
            }
            ty.set_flen(width - 1);
            assert_eq!(wire_field(&ty).flen, i32::MIN);
            assert!(field_type(&ty).is_none());
        }
        let mut vector = FieldType::new(FieldTypeCode::VectorFloat32);
        vector.set_flen(i64::from(u32::MAX));
        assert_eq!(wire_field(&vector).flen, i32::MIN);
    }

    fn planned_lt(left_nullable: bool, right_nullable: bool) -> Expression {
        let args = [(20, left_nullable), (10, right_nullable)].map(|(id, nullable)| {
            let mut ty = FieldType::new(FieldTypeCode::LongLong);
            if !nullable {
                ty.add_flags(FieldTypeFlags::NOT_NULL);
            }
            let mut col = Column::new(id, ty);
            col.index = -1;
            Expression::Column(col)
        });
        let mut expr = new_function(
            &Context,
            "lt",
            FieldType::new(FieldTypeCode::Unspecified),
            args.into(),
        )
        .unwrap();
        plan_unplanned(std::slice::from_mut(&mut expr));
        expr
    }

    #[test]
    fn correlated_slots_reuse_bindings_and_take_an_owned_snapshot_per_open() {
        let mut ty = FieldType::new(FieldTypeCode::VarString);
        ty.set_collation_name("binary");
        let left = CorrelatedColumn::new(Column::new(10, ty.clone()));
        let right = CorrelatedColumn::new(Column::new(10, ty));
        let mut expressions =
            [left.clone(), left.clone(), right.clone()].map(Expression::CorrelatedColumn);
        let schema = LogicalSchema::new(&[]).unwrap();
        let mut moved = false;
        assert!(matches!(
            attach(&mut expressions, schema, &mut moved),
            Err(Refusal::ExpressionVariant(_)),
        ));
        let mut correlated = CorrelatedBindings::default();
        let bound = attach_reopened(&mut expressions, schema, &mut moved, &mut correlated).unwrap();
        let program = CompiledExpressions::from_bound(&bound, schema).unwrap();
        left.bind(Datum::new_bytes_datum(vec![0, 255]));
        right.bind(Datum::new_string_datum(b"right".to_vec()));
        let first = correlated.snapshot().unwrap();
        left.bind(Datum::new_string_datum(b"next".to_vec()));
        right.bind(Datum::Null);
        let second = correlated.snapshot().unwrap();
        assert!(!moved);
        assert_eq!(first.len(), 2);
        assert_eq!(second.len(), 2);
        for (snapshot, expected) in [
            (
                &first,
                [
                    Some(&[0, 255][..]),
                    Some(&[0, 255][..]),
                    Some(&b"right"[..]),
                ],
            ),
            (&second, [Some(&b"next"[..]), Some(&b"next"[..]), None]),
        ] {
            let row = program
                .execute_row_with_bindings(
                    &[],
                    RuntimeBindings {
                        parameters: &[],
                        correlated: snapshot,
                    },
                    0,
                    None,
                )
                .unwrap();
            assert_eq!(
                row.iter()
                    .map(|v| v.as_bytes().unwrap())
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn correlated_float_uses_the_chunk_datum_variant() {
        let column = CorrelatedColumn::with_value(
            Column::new(10, FieldType::new(FieldTypeCode::Float)),
            Datum::Float32(1.25),
        );
        let mut correlated = CorrelatedBindings::default();
        assert_eq!(correlated.slot(&column).unwrap().0, 0);
        assert!(
            matches!(&correlated.snapshot().unwrap()[..], [Scalar::F32(value)] if *value == 1.25)
        );
    }

    #[test]
    fn resolved_byte_literals_transfer_their_original_payload() {
        let mut ty = FieldType::new(FieldTypeCode::VarString);
        ty.set_collation_name("binary");
        let schema = LogicalSchema::new(&[]).unwrap();
        for value in [
            Datum::new_string_datum(b"str".to_vec()),
            Datum::new_bytes_datum(vec![0, 255]),
        ] {
            let original = value.as_raw_bytes().unwrap().as_ptr();
            let mut constant = Constant::new(value, ty.clone());
            let mut moved = false;
            let bound = literal(&mut constant, &mut moved).unwrap();
            assert!(moved && constant.value.is_null());
            let program = CompiledExpressions::from_bound(&[bound], schema).unwrap();
            let result = program.execute_row(&[]).unwrap();
            let Scalar::Bytes(Some(payload)) = result[0] else {
                panic!("expected literal bytes");
            };
            assert_eq!(payload.as_ptr(), original);
        }
    }

    #[test]
    fn planner_retains_all_four_operand_contracts_without_an_executor() {
        for left in [false, true] {
            for right in [false, true] {
                let expr = planned_lt(left, right);
                let Expression::ScalarFunction(function) = &expr else {
                    panic!("expected lt")
                };
                let bound = function
                    .tiforth_call
                    .as_ref()
                    .expect("missing planned binding")
                    .as_ref()
                    .expect("catalog refused signed LtInt");
                assert!(bound.supports_batch());
                assert!(bound
                    .argument_types()
                    .iter()
                    .map(|t| t.nullable)
                    .eq([left, right]));
                assert_eq!(logical_type(&expr), Some(bound.result_type()));
                assert_eq!(bound.result_type().sql_type.kind, SqlKind::Boolean);
                // Native LT declares a nullable result even for two NOT NULL operands.
                let native = function
                    .ret_type
                    .as_ref()
                    .expect("missing native LT return type");
                assert!(nullable(native));
                assert_eq!(bound.result_type().nullable, nullable(native));
            }
        }
    }

    #[test]
    fn repeated_input_slots_still_validate_the_planner_identity() {
        let ty = FieldType::new(FieldTypeCode::LongLong);
        let make_field = |id| LogicalField {
            id,
            name: "",
            sql_type: field_type(&ty).unwrap(),
            nullable: true,
        };
        let fields = [
            1,
            10,
            input_field_id(10, 1, 2).unwrap(),
            input_field_id(10, 1, 3).unwrap(),
        ]
        .map(make_field);
        let input = LogicalSchema::new(&fields).unwrap();
        for index in 1..=3 {
            let mut col = Column::new(10, ty.clone());
            col.index = index;
            assert_eq!(slot(&col, input).unwrap(), index as usize);
            col.unique_id = 1;
            assert!(matches!(
                slot(&col, input),
                Err(Refusal::ColumnSlot(_, SlotRule::Identity))
            ));
        }
        assert_eq!(input_field_id(-1, 1, 2), None);
        assert_eq!(input_field_id(10, 2, 1), None);
    }

    #[test]
    fn layout_attachment_handles_reordered_cloned_and_rewritten_operands() {
        let ty = FieldType::new(FieldTypeCode::LongLong);
        let mut expr = planned_lt(true, true);
        let Expression::ScalarFunction(function) = &mut expr else {
            panic!("expected call")
        };
        let wire = function.ret_type.clone().unwrap();
        for (arg, index) in function.args.iter_mut().zip([1, 0]) {
            let Expression::Column(col) = arg else {
                panic!("expected column")
            };
            col.index = index;
        }
        let fields = [10, 20].map(|id| LogicalField {
            id,
            name: "",
            sql_type: field_type(&ty).unwrap(),
            nullable: true,
        });
        let input = LogicalSchema::new(&fields).unwrap();
        let mut bindings = Attachments::default();
        let mut moved = false;
        let (id, bound) = bindings.attach(&mut expr, input, &mut moved).unwrap();
        assert!(compatible_output(0, &expr, &bound, &wire).is_ok());
        let mut cloned = expr.clone();
        assert_eq!(
            bindings.attach(&mut cloned, input, &mut moved).unwrap().0,
            id
        );
        // A rewritten clone of that same planned call is not the same producer.
        if let Expression::ScalarFunction(ref mut function) = expr {
            function.args.swap(0, 1);
        }
        assert_ne!(bindings.attach(&mut expr, input, &mut moved).unwrap().0, id);

        // The bridge is usable without Projection or a MySQL result writer.
        let roots = attach(&mut [cloned, expr.clone()], input, &mut moved).unwrap();
        let program = CompiledExpressions::from_bound(&roots, input).unwrap();
        assert_eq!(
            program
                .execute_row(&[Scalar::I64(Some(9)), Scalar::I64(Some(4))])
                .unwrap(),
            [Scalar::Boolean(Some(true)), Scalar::Boolean(Some(false))]
        );

        // An optimizer rewrite cannot attach the saved call to new contracts.
        let Expression::ScalarFunction(function) = &mut expr else {
            unreachable!()
        };
        let Expression::Column(col) = &mut function.args[0] else {
            unreachable!()
        };
        col.ret_type
            .as_mut()
            .unwrap()
            .add_flags(FieldTypeFlags::NOT_NULL);
        let mut changed = fields;
        changed[0].nullable = false;
        let keeps = KEEPS_STALE_PLAN.replace(true);
        let refusal = attach(
            &mut [expr],
            LogicalSchema::new(&changed).unwrap(),
            &mut moved,
        );
        KEEPS_STALE_PLAN.set(keeps);
        let refusal = refusal.unwrap_err();
        assert!(
            matches!(refusal, Refusal::CallNotPlanned(ref site, PlanRule::OperandContract)
                if site.path == ExprPath(vec![0])),
            "{refusal}"
        );
        assert!(!moved);
    }

    fn decimal_constant(text: &str, flen: i64, scale: i64) -> Constant {
        let mut ty = FieldType::new(FieldTypeCode::NewDecimal);
        ty.set_flen(flen);
        ty.set_decimal(scale);
        Constant::new(Datum::new_decimal(Decimal::from_signed_literal(text)), ty)
    }

    #[test]
    fn decimal_literals_bind_at_exactly_the_declared_scale() {
        let slot = |text, precision, scale| {
            decimal_slot(&Decimal::from_signed_literal(text), precision, scale)
        };
        // Padding a stored 3.25 to DECIMAL(10,4) is exact.
        assert_eq!(
            slot("3.25", 10, 4),
            Ok(Scalar::Decimal {
                coefficient: "32500".parse().unwrap(),
                scale: 4
            })
        );
        assert_eq!(
            slot("-3.25", 3, 2),
            Ok(Scalar::Decimal {
                coefficient: "-325".parse().unwrap(),
                scale: 2
            })
        );
        // More stored fractional digits than declared would round: refuse.
        assert_eq!(slot("3.255", 10, 2), Err(LiteralRule::ScaleExceedsDeclared));
        // 123.45 needs five digits; DECIMAL(4,2) holds four.
        assert_eq!(slot("123.45", 4, 2), Err(LiteralRule::PrecisionOverflow));

        assert!(literal(&mut decimal_constant("3.25", 3, 2), &mut false).is_ok());
        let mut null = decimal_constant("0", 10, 2);
        null.value = Datum::Null;
        assert!(literal(&mut null, &mut false).is_ok());
        assert!(matches!(
            literal(&mut decimal_constant("3.255", 10, 2), &mut false),
            Err(Refusal::LiteralValue(_, LiteralRule::ScaleExceedsDeclared))
        ));
    }

    /// A planned column at reader slot `index`, with unique ID `id`.
    fn special_form_column(id: i64, index: i64, code: FieldTypeCode, nullable: bool) -> Expression {
        let mut ty = FieldType::new(code);
        if !nullable {
            ty.add_flags(FieldTypeFlags::NOT_NULL);
        }
        let mut col = Column::new(id, ty);
        col.index = index;
        Expression::Column(col)
    }

    fn special_form(name: &str, args: Vec<Expression>) -> Expression {
        let mut expr = new_function(
            &Context,
            name,
            FieldType::new(FieldTypeCode::Unspecified),
            args,
        )
        .unwrap();
        plan_unplanned(std::slice::from_mut(&mut expr));
        expr
    }

    fn planned_call(expr: &Expression) -> &BoundCall {
        let Expression::ScalarFunction(function) = expr else {
            panic!("expected a call")
        };
        match function
            .tiforth_call
            .as_ref()
            .expect("missing planned binding")
        {
            Ok(bound) => &bound.call,
            Err(PlanRefusal::Catalog(error)) => panic!("catalog refused: {error}"),
            Err(PlanRefusal::Host(rule)) => panic!("host declined: {rule:?}"),
        }
    }

    /// Building a call plans nothing, whatever the switch (#refine:#177):
    /// later rewrites replace operands, types and nullability in place, so
    /// calls are planned once the physical plan is final. Planning then, or
    /// on the TiForth route before it reads a plan, plans operands first.
    #[test]
    fn building_a_call_plans_nothing() {
        use FieldTypeCode::LongLong;
        let int = |value: i64| {
            Expression::Constant(Constant::new(Datum::Int(value), FieldType::new(LongLong)))
        };
        let build = || {
            let plus = new_function(
                &Context,
                "plus",
                FieldType::new(FieldTypeCode::Unspecified),
                vec![special_form_column(2, 1, LongLong, true), int(7)],
            )
            .unwrap();
            new_function(
                &Context,
                "ifnull",
                FieldType::new(FieldTypeCode::Unspecified),
                vec![plus, int(9)],
            )
            .unwrap()
        };
        let plans = |expr: &Expression| {
            let Expression::ScalarFunction(root) = expr else {
                panic!("expected IFNULL")
            };
            let Expression::ScalarFunction(plus) = &root.args[0] else {
                panic!("expected PLUS")
            };
            [&root.tiforth_call, &plus.tiforth_call].map(|call| format!("{call:?}"))
        };
        let mut unplanned = build_unplanned(build);
        assert_eq!(plans(&unplanned), ["None", "None"]);
        let mut built = build();
        assert_eq!(plans(&built), ["None", "None"]);
        plan_unplanned(std::slice::from_mut(&mut built));
        plan_unplanned(std::slice::from_mut(&mut unplanned));
        assert!(!planned_call(&unplanned).result_type().nullable);
        assert_eq!(plans(&unplanned), plans(&built));
    }

    /// An arithmetic call's plan keeps the operands of its overflow text,
    /// not the text: TiForth renders it only when the call reports the
    /// overflow (#refine:#177). Its `Debug` renders it, so the built-plan
    /// check compares the text the plan would report.
    #[test]
    fn an_arithmetic_plan_keeps_its_overflow_operands_not_their_text() {
        use FieldTypeCode::LongLong;
        let seven = Expression::Constant(Constant::new(Datum::Int(7), FieldType::new(LongLong)));
        let mut plus = new_function(
            &Context,
            "plus",
            FieldType::new(FieldTypeCode::Unspecified),
            vec![special_form_column(2, 1, LongLong, true), seven],
        )
        .unwrap();
        plan_unplanned(std::slice::from_mut(&mut plus));
        let Expression::ScalarFunction(function) = &plus else {
            panic!("expected PLUS")
        };
        let Some(Ok(planned)) = &function.tiforth_call else {
            panic!("PLUS was not planned: {:?}", function.tiforth_call)
        };
        let text = planned
            .operand_text
            .as_ref()
            .expect("PLUS has overflow text");
        assert_eq!(text.render().as_deref(), Some("(Column#2 + 7)"));
        assert!(format!("{planned:?}").contains(r#"OperandText(Some("(Column#2 + 7)"))"#));
    }

    /// The operand texts Rust TiDB cannot render as `String` while Go
    /// renders their bytes (refusal inventory, #refine:#177): the check
    /// finds them without rendering any other operand, and their call is
    /// refused for [`PlanRule::Diagnostic`].
    #[test]
    fn an_operand_text_that_does_not_render_refuses_its_call() {
        use FieldTypeCode::{LongLong, VarString};
        let constant =
            |value, code| Expression::Constant(Constant::new(value, FieldType::new(code)));
        // 22 three-byte characters: the 64-byte cut splits the 22nd.
        let cut = "一二三四五六七八九十一二三四五六七八九十一二".to_owned();
        assert_eq!(cut.len(), 66);
        for (value, renders) in [
            (Datum::Bytes(vec![0xff]), false),
            (Datum::new_string_datum(cut.as_str()), false),
            (Datum::new_string_datum(&cut[..63]), true),
            (Datum::new_string_datum("abc"), true),
            (Datum::Int(1), true),
        ] {
            let operand = constant(value.clone(), VarString);
            assert_eq!(renders_operand_text(&operand), renders, "{value:?}");
            assert_eq!(
                crate::scalar_function::string_with_ctx(&operand, &crate::NoColumns).is_some(),
                renders,
                "{value:?}"
            );
            let concat = new_function(
                &Context,
                "concat",
                FieldType::new(FieldTypeCode::Unspecified),
                vec![special_form_column(3, 2, VarString, true), operand],
            )
            .unwrap();
            let length = new_function(
                &Context,
                "length",
                FieldType::new(FieldTypeCode::Unspecified),
                vec![concat],
            )
            .unwrap();
            let mut plus = new_function(
                &Context,
                "plus",
                FieldType::new(FieldTypeCode::Unspecified),
                vec![special_form_column(2, 1, LongLong, true), length],
            )
            .unwrap();
            plan_unplanned(std::slice::from_mut(&mut plus));
            let Expression::ScalarFunction(function) = &plus else {
                panic!("expected PLUS")
            };
            assert_eq!(
                matches!(
                    function.tiforth_call,
                    Some(Err(PlanRefusal::Host(PlanRule::Diagnostic)))
                ),
                !renders,
                "{value:?}: {:?}",
                function.tiforth_call
            );
        }
    }

    /// The reader layout of `special_form_column` IDs 1..=4 at slots 0..=3:
    /// three BIGINT columns and a DOUBLE.
    fn special_form_input(nullable: bool) -> Vec<LogicalField<'static>> {
        let codes = [
            FieldTypeCode::LongLong,
            FieldTypeCode::LongLong,
            FieldTypeCode::LongLong,
            FieldTypeCode::Double,
        ];
        (1..=4u64)
            .zip(codes)
            .map(|(id, code)| LogicalField {
                id,
                name: "",
                sql_type: field_type(&FieldType::new(code)).unwrap(),
                nullable,
            })
            .collect()
    }

    #[test]
    fn special_forms_bind_by_id_with_the_planned_result_type() {
        use FieldTypeCode::{Double, LongLong};
        let column = |id: i64, code| special_form_column(id, id - 1, code, true);
        let int = |value: i64| {
            Expression::Constant(Constant::new(Datum::Int(value), FieldType::new(LongLong)))
        };
        let roots = vec![
            // IF over BIGINT; the integer condition reads as SQL truth.
            special_form(
                "if",
                vec![
                    column(1, LongLong),
                    column(2, LongLong),
                    column(3, LongLong),
                ],
            ),
            // CASE without ELSE over DOUBLE, with a DOUBLE condition.
            special_form("case", vec![column(4, Double), column(4, Double)]),
            special_form("ifnull", vec![column(2, LongLong), int(7)]),
            special_form(
                "coalesce",
                vec![column(2, LongLong), column(3, LongLong), int(9)],
            ),
        ];
        let names: Vec<_> = roots
            .iter()
            .map(|expr| {
                let Expression::ScalarFunction(function) = expr else {
                    unreachable!()
                };
                function.pb_code()
            })
            .collect();
        assert_eq!(
            names,
            [
                ScalarFuncSig::IfInt,
                ScalarFuncSig::CaseWhenReal,
                ScalarFuncSig::IfNullInt,
                ScalarFuncSig::CoalesceInt
            ]
        );
        for expr in &roots {
            let bound = planned_call(expr);
            let declared = expr.static_type().unwrap();
            assert_eq!(bound.result_type().sql_type, result_type(declared).unwrap());
        }
        // A non-NULL last argument makes IFNULL and COALESCE NOT NULL.
        assert!(!planned_call(&roots[2]).result_type().nullable);
        assert!(!planned_call(&roots[3]).result_type().nullable);
        let fields = special_form_input(true);
        let input = LogicalSchema::new(&fields).unwrap();
        let mut roots = roots;
        let mut moved = false;
        let bound = attach(&mut roots, input, &mut moved).unwrap();
        let program = CompiledExpressions::from_bound(&bound, input).unwrap();
        let row = |c, a, b, d| {
            program
                .execute_row(&[
                    Scalar::I64(c),
                    Scalar::I64(a),
                    Scalar::I64(b),
                    Scalar::F64(d),
                ])
                .unwrap()
        };
        assert_eq!(
            row(Some(2), Some(5), Some(6), Some(0.5)),
            [
                Scalar::I64(Some(5)),
                Scalar::F64(Some(0.5)),
                Scalar::I64(Some(5)),
                Scalar::I64(Some(5))
            ]
        );
        // A FALSE or NULL condition takes the other branch; CASE without ELSE is NULL.
        assert_eq!(
            row(None, None, Some(6), Some(0.0)),
            [
                Scalar::I64(Some(6)),
                Scalar::F64(None),
                Scalar::I64(Some(7)),
                Scalar::I64(Some(6))
            ]
        );
        assert_eq!(
            row(Some(0), None, None, None),
            [
                Scalar::I64(None),
                Scalar::F64(None),
                Scalar::I64(Some(7)),
                Scalar::I64(Some(9))
            ]
        );
    }

    fn mixed_signedness_if_int(signed: &FieldType) -> Expression {
        use crate::scalar_function::{PbBuiltin, ScalarFunction};

        // The resolved IfInt carries the planner's BIGINT result declaration.
        let unsigned = signed.clone().with_added_flags(FieldTypeFlags::UNSIGNED);
        let args = vec![
            special_form_column(1, 0, FieldTypeCode::LongLong, true),
            Expression::Constant(Constant::new(Datum::Int(-7), signed.clone())),
            Expression::Constant(Constant::new(Datum::UInt(11), unsigned)),
        ];
        let function = ScalarFunction::from_pb(
            PbBuiltin::new(ScalarFuncSig::IfInt).unwrap(),
            signed.clone(),
            args,
        )
        .unwrap();
        let mut expr = Expression::ScalarFunction(function);
        plan_unplanned(std::slice::from_mut(&mut expr));
        let Expression::ScalarFunction(function) = &expr else {
            unreachable!()
        };
        assert!(matches!(
            function.tiforth_call,
            Some(Err(PlanRefusal::Catalog(_)))
        ));
        expr
    }

    #[test]
    fn selection_and_projection_return_the_first_catalog_refusal_before_execution() {
        use tiforth_functions::scalar::SignatureError;

        let signed = FieldType::new(FieldTypeCode::LongLong);
        let fields = [LogicalField {
            id: 1,
            name: "c",
            sql_type: field_type(&signed).unwrap(),
            nullable: true,
        }];
        let input = LogicalSchema::new(&fields).unwrap();
        let refused = mixed_signedness_if_int(&signed);
        let first = first_projection_rejection(std::slice::from_ref(&refused)).unwrap();
        assert_eq!(first.signature(), "ifint");
        assert_eq!(first.cause(), Some(SignatureError::TypeMismatch));

        // The second root would transfer its byte buffer during attachment.
        // Neither binder should reach it, let alone return an executable plan.
        for projection in [false, true] {
            let mut bytes = FieldType::new(FieldTypeCode::VarString);
            bytes.set_collation_name("binary");
            let mut roots = [
                refused.clone(),
                Expression::Constant(Constant::new(Datum::new_bytes_datum(vec![1]), bytes)),
            ];
            let mut moved = false;
            let refusal = if projection {
                attach_projection(
                    &mut roots,
                    input,
                    &mut moved,
                    SessionCapabilities::default(),
                )
                .unwrap_err()
            } else {
                attach(&mut roots, input, &mut moved).unwrap_err()
            };
            assert_eq!(refusal.site().path, ExprPath(vec![0]));
            assert_eq!(refusal.catalog_error(), Some(first));
            assert!(!moved);
        }
    }

    #[test]
    fn mixed_signedness_if_int_stays_native() {
        use tidb_chunk::chunk::Chunk;

        let signed = FieldType::new(FieldTypeCode::LongLong);
        let fields = [LogicalField {
            id: 1,
            name: "c",
            sql_type: field_type(&signed).unwrap(),
            nullable: true,
        }];
        let input = LogicalSchema::new(&fields).unwrap();
        let mut expr = mixed_signedness_if_int(&signed);
        let refusal = attach(std::slice::from_mut(&mut expr), input, &mut false).unwrap_err();
        assert!(
            matches!(refusal, Refusal::CatalogRejected(ref site, _) if site.path == ExprPath(vec![0])),
            "{refusal}"
        );
        // The SQL fallback log prints this Display after "fallback ": the
        // catalog's signature and its type-mismatch cause stay in the line.
        let logged = refusal.to_string();
        assert!(
            logged.starts_with("reason=CatalogRejected path=0 node=\""),
            "{logged}"
        );
        assert!(
            logged.contains(" signature=ifint cause=TypeMismatch error=\""),
            "{logged}"
        );

        let mut rows = Chunk::new_chunk_with_capacity(&[signed], 2);
        rows.append_int64(0, 1);
        rows.append_int64(0, 0);
        assert_eq!(
            expr.eval(&Context, rows.get_row(0)).unwrap(),
            Datum::Int(-7)
        );
        assert_eq!(
            expr.eval(&Context, rows.get_row(1)).unwrap(),
            Datum::Int(11)
        );
    }

    #[test]
    fn decimal_multiplication_keeps_the_planned_result_layout() {
        let decimal = |id, width| {
            let mut ty = FieldType::new(FieldTypeCode::NewDecimal);
            ty.set_flen(width);
            ty.set_decimal(0);
            let mut column = Column::new(id, ty);
            column.index = id - 1;
            Expression::Column(column)
        };
        let fitted = special_form("mul", vec![decimal(1, 48), decimal(2, 17)]);
        assert_eq!(
            planned_call(&fitted).result_layout(),
            PhysicalLayout::Default
        );
        for width in [49, 64] {
            let working = special_form("mul", vec![decimal(1, width), decimal(2, 17)]);
            assert!(matches!(
                planned_call(&working).result_layout(),
                PhysicalLayout::DecimalIntermediate(_)
            ));
        }
    }

    #[test]
    fn decimal_division_uses_the_planned_scale() {
        use crate::scalar_function::{PbBuiltin, ScalarFunction};

        for (increment, dividend_scale) in [(0, 9), (4, 5), (8, 1)] {
            let mut result = FieldType::new(FieldTypeCode::NewDecimal);
            result.set_flen(14 + increment);
            result.set_decimal(9);
            let args = vec![
                Expression::Constant(decimal_constant("1", 14, dividend_scale)),
                Expression::Constant(decimal_constant("6", 10, 0)),
            ];
            let function = ScalarFunction::from_pb(
                PbBuiltin::new(ScalarFuncSig::DivideDecimal).unwrap(),
                result,
                args,
            )
            .unwrap();
            let input = LogicalSchema::new(&[]).unwrap();
            let roots = attach(
                &mut [Expression::ScalarFunction(function)],
                input,
                &mut false,
            )
            .unwrap();
            let program = CompiledExpressions::from_bound(&roots, input).unwrap();
            assert_eq!(
                program.execute_row(&[]).unwrap(),
                [Scalar::Decimal {
                    coefficient: "166666666".parse().unwrap(),
                    scale: 9
                }],
                "planned increment {increment}",
            );
        }
    }

    #[test]
    fn decimal_multiplication_with_a_cached_parameter_stays_native() {
        let mut parameter = decimal_constant("1", 10, 0);
        parameter.param_marker = Some(crate::constant::ParamMarker { order: 0 });
        let mut ty = FieldType::new(FieldTypeCode::NewDecimal);
        ty.set_flen(20);
        ty.set_decimal(0);
        let mut column = Column::new(1, ty);
        column.index = 0;
        let expression = special_form(
            "mul",
            vec![Expression::Constant(parameter), Expression::Column(column)],
        );
        let Expression::ScalarFunction(function) = expression else {
            panic!("expected decimal multiplication");
        };
        assert_eq!(function.pb_code(), ScalarFuncSig::MultiplyDecimal);
        assert!(matches!(
            function.tiforth_call,
            Some(Err(PlanRefusal::Host(PlanRule::DecimalMultiplyParameter)))
        ));
    }

    /// #refine:#172: a prepared statement's parameter has no type while the
    /// statement is optimized, so its call is refused for the operand. Once the
    /// executor detaches the marker the call plans, and the built-plan check
    /// lists the call instead of failing.
    #[test]
    fn a_call_refused_for_a_parameter_operand_is_listed_not_failed() {
        let mut parameter = Constant::new(Datum::Int(172), FieldType::new(FieldTypeCode::LongLong));
        parameter.param_marker = Some(crate::constant::ParamMarker { order: 0 });
        let mut expr = special_form(
            "plus",
            vec![
                special_form_column(1, 0, FieldTypeCode::LongLong, true),
                Expression::Constant(parameter),
            ],
        );
        let Expression::ScalarFunction(function) = &expr else {
            panic!("expected plus");
        };
        assert!(matches!(
            function.tiforth_call,
            Some(Err(PlanRefusal::Host(PlanRule::Operand)))
        ));
        expr.detach_parameter_markers();
        let Expression::ScalarFunction(function) = &expr else {
            panic!("expected plus");
        };
        assert!(plan_call(function).is_ok());
        assert!(PARAMETER_REFUSALS
            .lock()
            .unwrap()
            .contains(&call_text(&expr)));
        check_built_plans(std::slice::from_ref(&expr));
    }

    /// A parameter call refused now for another reason is listed too: its
    /// built refusal names the operand, not the reason it is refused.
    #[test]
    fn a_parameter_call_refused_now_for_another_reason_is_listed() {
        let mut parameter =
            Constant::new(Datum::Int(1172), FieldType::new(FieldTypeCode::LongLong));
        parameter.param_marker = Some(crate::constant::ParamMarker { order: 0 });
        let mut expr = special_form(
            "plus",
            vec![
                special_form_column(3, 0, FieldTypeCode::LongLong, true),
                Expression::Constant(parameter),
            ],
        );
        expr.detach_parameter_markers();
        let Expression::ScalarFunction(function) = &mut expr else {
            panic!("expected plus");
        };
        function.ret_type = None;
        assert!(matches!(
            plan_call(function),
            Err(PlanRefusal::Host(PlanRule::Declaration))
        ));
        check_built_plans(std::slice::from_ref(&expr));
    }

    /// As `SELECT SUM(v) + ?` executes: the DECIMAL column's call over an
    /// integer parameter is refused by the catalog once the marker is
    /// detached, not for the operand its built refusal names. It is listed.
    #[test]
    fn a_decimal_parameter_call_refused_by_the_catalog_now_is_listed() {
        // The execution's value lets building fold the parameter's DECIMAL
        // cast into a constant that defers to it, as the executor's does.
        struct Execution;
        impl tidb_exprctx::Columns for Execution {
            fn get(&self, _: &[String]) -> Option<Datum> {
                None
            }
            fn param_value(&self, _: usize) -> Result<Datum, crate::EvalError> {
                Ok(Datum::Int(5))
            }
        }
        let mut ty = FieldType::new(FieldTypeCode::NewDecimal);
        ty.set_flen(32);
        ty.set_decimal(0);
        let mut column = Column::new(4, ty);
        column.index = 0;
        let mut parameter = Constant::new(Datum::Int(5), FieldType::new(FieldTypeCode::LongLong));
        parameter.param_marker = Some(crate::constant::ParamMarker { order: 0 });
        let mut expr = new_function(
            &Execution,
            "plus",
            FieldType::new(FieldTypeCode::Unspecified),
            vec![Expression::Column(column), Expression::Constant(parameter)],
        )
        .unwrap();
        plan_unplanned(std::slice::from_mut(&mut expr));
        let Expression::ScalarFunction(function) = &expr else {
            panic!("expected plus");
        };
        assert_eq!(function.pb_code(), ScalarFuncSig::PlusDecimal);
        assert!(
            matches!(&function.args[1], Expression::Constant(folded)
                if folded.param_marker.is_none() && folded.deferred_expr.is_some()),
            "{:?}",
            function.args[1]
        );
        assert!(
            matches!(
                function.tiforth_call,
                Some(Err(PlanRefusal::Host(PlanRule::Operand)))
            ),
            "{:?}",
            function
                .tiforth_call
                .as_ref()
                .map(|call| call.as_ref().err())
        );
        expr.detach_parameter_markers();
        let Expression::ScalarFunction(function) = &expr else {
            panic!("expected plus");
        };
        let now = plan_call(function);
        assert!(
            matches!(now, Err(PlanRefusal::Catalog(_))),
            "{:?}",
            now.as_ref().err()
        );
        assert!(PARAMETER_REFUSALS
            .lock()
            .unwrap()
            .contains(&call_text(&expr)));
        check_built_plans(std::slice::from_ref(&expr));
    }

    /// The same change without a parameter operand still fails the check.
    #[test]
    #[should_panic(expected = "changed after it was built")]
    fn a_call_refused_for_a_deferred_operand_still_fails_the_check() {
        let value = || Constant::new(Datum::Int(-172), FieldType::new(FieldTypeCode::LongLong));
        let mut deferred = value();
        deferred.deferred_expr = Some(Box::new(Expression::Constant(value())));
        let mut expr = special_form(
            "plus",
            vec![
                special_form_column(2, 0, FieldTypeCode::LongLong, true),
                Expression::Constant(deferred),
            ],
        );
        let Expression::ScalarFunction(function) = &expr else {
            panic!("expected plus");
        };
        assert!(matches!(
            function.tiforth_call,
            Some(Err(PlanRefusal::Host(PlanRule::Operand)))
        ));
        expr.detach_parameter_markers();
        check_built_plans(std::slice::from_ref(&expr));
    }

    #[test]
    fn resolved_multiply_real_carries_the_go_overflow_payload() {
        use tiforth_functions::{
            scalar::{ConditionLevel, EvalContext, KernelError},
            statement::StatementContext,
        };

        let real = |value| {
            Expression::Constant(Constant::new(
                Datum::Real(value),
                FieldType::new(FieldTypeCode::Double),
            ))
        };
        let expr = special_form("mul", vec![real(1e308), real(2.0)]);
        let Expression::ScalarFunction(function) = &expr else {
            panic!("expected a resolved real multiplication");
        };
        assert_eq!(function.pb_code(), ScalarFuncSig::MultiplyReal);
        let call = planned_call(&expr);

        let statement = StatementContext::try_from(PLANNING.clone()).unwrap();
        let mut reports = 0;
        let mut context = EvalContext {
            statement: &statement,
            report: &mut |row, level, reported| {
                assert_eq!(row, 0);
                assert_eq!(level, ConditionLevel::Error);
                assert_eq!(reported.template.mysql_code, 1690);
                assert_eq!(&reported.template.sqlstate, b"22003");
                assert_eq!(
                    reported.byte_args,
                    &[&b"DOUBLE"[..], &b"(1e+308 * 2)"[..], &b"*"[..]]
                );
                assert_eq!(
                    tiforth_functions::cast::double_arithmetic_operands(reported),
                    Some((
                        tiforth_functions::cast::DoubleOperator::Multiply,
                        [1e308, 2.0]
                    ))
                );
                reports += 1;
                Ok(())
            },
        };
        assert!(matches!(
            call.eval_row_slice(
                &[Scalar::F64(Some(1e308)), Scalar::F64(Some(2.0))],
                0,
                Some(&mut context),
            ),
            Err(KernelError::SqlCondition { code: 1690, .. })
        ));
        assert_eq!(reports, 1);
    }

    #[test]
    fn special_forms_evaluate_only_the_selected_branch() {
        use FieldTypeCode::LongLong;
        let column = |id: i64| special_form_column(id, id - 1, LongLong, true);
        let sum = special_form("plus", vec![column(2), column(3)]);
        let mut roots = vec![special_form(
            "if",
            vec![
                column(1),
                sum,
                Expression::Constant(Constant::new(Datum::Int(0), FieldType::new(LongLong))),
            ],
        )];
        let fields = special_form_input(true);
        let input = LogicalSchema::new(&fields).unwrap();
        let bound = attach(&mut roots, input, &mut false).unwrap();
        let program = CompiledExpressions::from_bound(&bound, input).unwrap();
        let row = |c| {
            [
                Scalar::I64(Some(c)),
                Scalar::I64(Some(i64::MAX)),
                Scalar::I64(Some(1)),
                Scalar::F64(None),
            ]
        };
        // The overflowing sum is not evaluated when the condition is FALSE.
        assert_eq!(
            program.execute_row(&row(0)).unwrap(),
            [Scalar::I64(Some(0))]
        );
        assert!(program.execute_row(&row(1)).is_err());
    }

    #[test]
    fn special_form_nullability_may_be_narrower_than_the_declaration() {
        use FieldTypeCode::LongLong;
        let column = |id: i64| special_form_column(id, id - 1, LongLong, false);
        // Rust TiDB declares every CASE nullable; with an ELSE over NOT NULL
        // branches TiForth infers NOT NULL. The output keeps the declaration.
        let mut expr = special_form("case", vec![column(1), column(2), column(3)]);
        let declared = expr.static_type().unwrap().clone();
        assert!(nullable(&declared));
        let planned = planned_call(&expr);
        assert!(!planned.result_type().nullable);
        assert_eq!(logical_type(&expr), Some(planned.result_type()));
        let fields = special_form_input(false);
        let input = LogicalSchema::new(&fields).unwrap();
        let bound = attach(std::slice::from_mut(&mut expr), input, &mut false).unwrap();
        assert!(!bound[0].result_type().nullable);
        assert!(compatible_output(0, &expr, &bound[0], &declared).is_ok());
        // The reverse, a NOT NULL declaration over a nullable result, is refused.
        let mut not_null = declared.clone();
        not_null.add_flags(FieldTypeFlags::NOT_NULL);
        let mut ifnull = special_form(
            "ifnull",
            vec![
                special_form_column(2, 1, LongLong, true),
                special_form_column(3, 2, LongLong, true),
            ],
        );
        assert!(planned_call(&ifnull).result_type().nullable);
        let nullable_fields = special_form_input(true);
        let input = LogicalSchema::new(&nullable_fields).unwrap();
        let bound = attach(std::slice::from_mut(&mut ifnull), input, &mut false).unwrap();
        assert!(matches!(
            compatible_output(0, &ifnull, &bound[0], &not_null),
            Err(Refusal::ResultIncompatible(_))
        ));
        let Expression::ScalarFunction(function) = &mut ifnull else {
            unreachable!()
        };
        function
            .ret_type
            .as_mut()
            .unwrap()
            .add_flags(FieldTypeFlags::NOT_NULL);
        assert!(matches!(
            plan_call(function),
            Err(PlanRefusal::Host(PlanRule::Result))
        ));
    }

    #[test]
    fn refusals_render_their_reason_rule_path_and_node() {
        let mut deferred = decimal_constant("3.25", 3, 2);
        deferred.deferred_expr = Some(Box::new(Expression::Constant(deferred.clone())));
        let refusal = attach(
            &mut [Expression::Constant(deferred)],
            LogicalSchema::new(&[]).unwrap(),
            &mut false,
        )
        .unwrap_err();
        assert_eq!(refusal.reason(), "DeferredConstant");
        assert_eq!(refusal.site().path, ExprPath(vec![0]));
        assert!(
            refusal
                .to_string()
                .starts_with("reason=DeferredConstant path=0 node=\""),
            "{refusal}"
        );
        let site = Site {
            path: ExprPath(vec![2, 1]),
            node: Some("3.255".into()),
        };
        assert_eq!(
            Refusal::LiteralValue(site, LiteralRule::ScaleExceedsDeclared).to_string(),
            "reason=LiteralValue rule=ScaleExceedsDeclared path=2.1 node=\"3.255\""
        );
    }
}
