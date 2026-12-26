//! TiDB expression-side bridge for the opted-in TiForth signatures.
//! Planner construction fixes the function and result, not physical reader slots.
use crate::tiforth_scalar::NativeScalar;
use crate::{
    column::{Column, CorrelatedColumn},
    constant::Constant,
    expression::Expression,
    Columns,
};
use std::{
    borrow::Cow,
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
    ScalarSig, TreeError, WireCall, WireField, WireOperand,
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

/// The SQL type a join key compares a column as. The host still hands over
/// the column as it is, so its carriers do not matter here: an ENUM flagged to
/// compare as its number arrives with its label.
pub fn compared_type(ty: &FieldType) -> Option<SqlType> {
    let field = wire(ty).metadata(FieldPurpose::InputColumn).ok()?;
    field.sql_type().ok()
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

/// `ty` without the plan's NOT NULL.
fn as_nullable(ty: &FieldType) -> Cow<'_, FieldType> {
    if nullable(ty) {
        return Cow::Borrowed(ty);
    }
    let mut ty = ty.clone();
    ty.del_flag(tidb_datatype::FieldTypeFlags::NOT_NULL);
    Cow::Owned(ty)
}

/// A column, an outer row's included, binds nullable whatever the plan
/// declares: a stored column can hold a NULL under a NOT NULL declaration,
/// and a UNION ALL column carries its NULL arm's NULL.
fn column_type(column: &Column) -> Result<ResultType, Refusal> {
    let ty = column
        .ret_type
        .as_ref()
        .ok_or(Refusal::FieldType(Site::UNLOCATED))?;
    Ok(ResultType {
        sql_type: field_type(ty).ok_or(Refusal::FieldType(Site::UNLOCATED))?,
        nullable: true,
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
    /// A scalar signature outside the protocol version known to the binder.
    UnknownScalar(i32),
    /// An expression type outside the protocol version known to the binder.
    UnknownExprType(i32),
    /// castRealAsString of a FLOAT formats as float32; TiForth binds only DOUBLE.
    FloatAsString,
    /// A result or argument field type is missing or not carried.
    Declaration,
    /// A collation, charset or width option has no shared mapping.
    CallOption,
    /// The call has the wrong number of arguments for its options.
    Arity,
    /// An argument has no logical type until an execution installs its
    /// values: a parameter or a deferred constant while the plan is cached,
    /// or an executor's copy of a parameter its value types otherwise
    /// ([`operand_type`]). The cached plan defers the call with it only when
    /// the catalog binds its signature ([`deferred`]); each execution plans
    /// it with its values ([`plan_for_execution`]). Planning for an
    /// execution never refuses with it.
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
    /// The result type this execution's parameter types give the call, when
    /// it is not the cached `ret_type` ([`plan_for_execution`]). The output
    /// keeps the cached type as its metadata, as Go's does.
    execution_type: Option<FieldType>,
}

impl Planned {
    /// The type the call's values have: this execution's, or the declared.
    fn produced_type<'a>(&'a self, declared: &'a FieldType) -> &'a FieldType {
        self.execution_type.as_ref().unwrap_or(declared)
    }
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
    sig: ScalarSig,
    operands: [Expression; 2],
    /// `operands` with their parameters still marked, where they have any:
    /// one binding serves every execution of a cached plan, and each renders
    /// its own values ([`with_parameter_values`]).
    marked: Option<[Expression; 2]>,
}

impl OperandText {
    fn render(&self) -> Option<String> {
        let parameters = self
            .marked
            .as_ref()
            .and_then(|marked| Some((marked, PARAMETER_VALUES.with_borrow(Clone::clone)?)));
        match &parameters {
            Some((marked, values)) => self.text(marked, &tidb_exprctx::PlanCacheParams(values)),
            None => self.text(&self.operands, &crate::NoColumns),
        }
    }

    fn text(&self, [left, right]: &[Expression; 2], values: &dyn Columns) -> Option<String> {
        let text = |operand| crate::scalar_function::string_with_ctx(operand, values);
        tiforth_host_binding::arithmetic_diagnostic_text(self.sig, &text(left)?, &text(right)?)
    }
}

thread_local! {
    /// Set inside [`with_parameter_values`].
    static PARAMETER_VALUES: std::cell::RefCell<Option<Arc<[Datum]>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `deliver`, which renders a condition's text on this thread, for the
/// execution whose parameters have `values`, by marker order: Go's overflow
/// text names the value the failing execution read (`Constant.StringWithCtx`).
/// Without it a text names the values its call was planned with.
pub fn with_parameter_values<T>(values: Option<&Arc<[Datum]>>, deliver: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<[Datum]>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PARAMETER_VALUES.set(self.0.take());
        }
    }
    let _restore = Restore(PARAMETER_VALUES.replace(values.cloned()));
    deliver()
}

impl fmt::Debug for OperandText {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("OperandText")
            .field(&self.render())
            .finish()
    }
}

/// Whether `string_with_ctx` renders `expr`, its parameters by their values,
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

/// A parameter renders as its value ([`OperandText`]), so it is checked too.
fn constant_renders(constant: &Constant) -> bool {
    if let (None, Some(deferred)) = (constant.param_marker, &constant.deferred_expr) {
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

/// Whether an execution plans its calls: on a node that plans final calls
/// ([`plans_final_calls`]), and for a statement that turns TiForth on
/// (`enabled`) on a node that has it off.
pub(crate) fn plans_execution_calls(enabled: bool) -> bool {
    (enabled || tidb_config::config_tree::config::global_tiforth_enabled())
        && !BUILD_UNPLANNED.get()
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
    // Its executions plan it again with their values and share what they
    // bind ([`ExecutionBindings`]), starting with the binding made here: an
    // execution whose operands have the cached types binds nothing.
    let bindings = function
        .args
        .iter()
        .any(carries_marker)
        .then(|| Arc::new(ExecutionBindings::default()));
    let planned = match plan_call_for(function, None, bindings.as_deref(), &mut Attempt::None) {
        Ok(planned) => planned,
        Err(error) => unreachable!("{error}"),
    };
    // An executor's copy of a parameter plans while its statement executes.
    #[cfg(any(test, feature = "test-util"))]
    if let Err(refusal) = &planned {
        if function.args.iter().any(carries_detached_parameter) {
            let rule = refusal_rule(refusal);
            trace_execution(&format!("copy-refused\t{rule}\t{}", function.func_name));
        }
    }
    let executes = matches!(&planned, Ok(_) | Err(PlanRefusal::Host(PlanRule::Operand)));
    function.tiforth_executions = bindings.filter(|_| executes);
    function.tiforth_call = Some(planned);
    function.tiforth_for_execution = false;
    true
}

/// Plan again, for this execution, each call the end of `physical_optimize`
/// planned over a parameter or a deferred constant, operands first, then the
/// planned calls over them (#refine:#172). Called once per execution on the
/// plan that execution runs, once its values are in it (a cached plan's
/// rebuilt by the plan cache, Go `RebuildPlan4CachedPlan`) and before the
/// executor builds its tree from it (`prepare_execution_plan`). Never from
/// an executor's copy: an index join builds its inner executors for each
/// task and each worker, a parallel Apply for each worker, and an Apply
/// rebuilds its correlated ranges for each outer row, from copies of the
/// same plan; they carry the plan made here.
///
/// The catalog decides first (#refine:#172): a call the cached plan refused
/// for itself (the catalog does not bind its signature, or the host cannot
/// declare an operand, [`deferred`]) keeps that refusal and runs natively in
/// every execution, which plans and binds nothing for it. Only a call the
/// cached plan bound, or deferred for its operands' values, is planned
/// here. Its binding is made once for each set of operand types: an
/// execution whose operands have the types an earlier one bound for reuses
/// that binding ([`ExecutionBindings`]); only new types bind again. Each
/// execution still renders its own overflow text, from its own values.
///
/// With this execution's values installed, a parameter is an operand of the
/// type Go gives it for this execution: its value's ([`parameter_type`]).
/// That is its cached type unless the plan, cached for a wider DECIMAL,
/// serves a narrower one (`checkTypesCompatibility4PC`): Go then computes
/// with the value's own scale (`d * ?` cached for 1.25 gives `2.250` for
/// 1.5). A call over an operand typed otherwise than the cached plan typed
/// it binds the result type its builder gives over this execution's types
/// ([`execution_result`]), and the output keeps the cached type as its
/// metadata, as Go's does. `statement` is the executing statement, whose
/// settings (`div_precision_increment`) the builder reads.
///
/// The overflow text renders a parameter as this execution's value and a
/// deferred constant as its expression, as Go's `Constant.StringWithCtx`
/// does. Detaching the markers erases both, so the built-plan check skips
/// these calls ([`ScalarFunction::tiforth_for_execution`]).
///
/// An error is internal ([`unbuilt_call`]): the execution fails with it,
/// and no call is left native for it.
///
/// [`ScalarFunction::tiforth_for_execution`]: crate::scalar_function::ScalarFunction
pub(crate) fn plan_for_execution(
    expressions: &mut [Expression],
    statement: &dyn Columns,
) -> Result<(), String> {
    for expr in expressions {
        plan_execution_call(expr, statement)?;
    }
    Ok(())
}

/// [`plan_for_execution`] for one root; whether it planned anything in it.
fn plan_execution_call(expr: &mut Expression, statement: &dyn Columns) -> Result<bool, String> {
    let Expression::ScalarFunction(function) = expr else {
        return Ok(false);
    };
    let mut operand_planned = false;
    for arg in &mut function.args {
        operand_planned |= plan_execution_call(arg, statement)?;
    }
    // Only a call the end of optimizing planned: the route binds no other.
    let Some(cached) = &function.tiforth_call else {
        return Ok(false);
    };
    if !(operand_planned || function.args.iter().any(carries_marker)) {
        return Ok(false);
    }
    if let Err(refusal) = cached {
        if !function.tiforth_for_execution
            && !matches!(refusal, PlanRefusal::Host(PlanRule::Operand))
        {
            #[cfg(any(test, feature = "test-util"))]
            trace_execution(&format!(
                "skip\t{}\t{}\t{}",
                refusal_rule(refusal),
                function.func_name,
                statement.context_id()
            ));
            return Ok(false);
        }
    }
    // A plan not cached by `plan_unplanned` shares nothing beyond this copy.
    let bindings = Arc::clone(
        function
            .tiforth_executions
            .get_or_insert_with(Default::default),
    );
    let mut attempt = Attempt::None;
    let planned = plan_call_for(function, Some(statement), Some(&bindings), &mut attempt)?;
    #[cfg(any(test, feature = "test-util"))]
    trace_execution(&format!(
        "{}\t{}>{}\t{}\t{}\t{:p}\t{}",
        match attempt {
            Attempt::None => "host",
            Attempt::Bound => "bind",
            Attempt::Reused => "reuse",
        },
        call_outcome(function.tiforth_call.as_ref()),
        call_outcome(Some(&planned)),
        function.func_name,
        statement.context_id(),
        Arc::as_ptr(&bindings),
        bindings.len(),
    ));
    function.tiforth_call = Some(planned);
    function.tiforth_for_execution = true;
    #[cfg(any(test, feature = "tiforth-plan-check"))]
    match attempt {
        Attempt::Bound => EXECUTION_PLANS
            .lock()
            .unwrap()
            .push(call_text(&execution_text_operand(expr))),
        Attempt::Reused => EXECUTION_REUSES
            .lock()
            .unwrap()
            .push(call_text(&execution_text_operand(expr))),
        Attempt::None => {}
    }
    Ok(true)
}

/// Whether planning a call for an execution called the shared binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Attempt {
    /// The host refused it before offering it to the binding.
    None,
    /// The binding bound it, or refused it, for these operand types.
    Bound,
    /// An earlier execution bound it for these operand types.
    Reused,
}

/// The bindings the executions of one cached call made, by what the shared
/// binding read: the call's signature, result and options and each
/// operand's declaration, bound type, layout and node ([`BindingInput`]).
/// The cached plan's copies share them, so an execution whose operands have
/// the types an earlier execution's had binds nothing (#refine:#172; TiForth
/// requirements, "Bind each host pipeline once"); a refusal is kept too. A
/// call over a parameter has a binding for each set of types its values
/// give, at most [`EXECUTION_BINDINGS`]; past that it binds each time.
#[derive(Default)]
pub(crate) struct ExecutionBindings(std::sync::Mutex<Vec<(BindingInput, BindingOutcome)>>);

type BindingOutcome = Result<BoundCall, PlanRefusal>;

const EXECUTION_BINDINGS: usize = 16;

impl ExecutionBindings {
    fn get(&self, input: &BindingInput) -> Option<BindingOutcome> {
        let bindings = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        bindings
            .iter()
            .find(|(bound, _)| bound == input)
            .map(|(_, outcome)| outcome.clone())
    }

    /// How many bindings it keeps.
    #[cfg(any(test, feature = "test-util"))]
    fn len(&self) -> usize {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    fn insert(&self, input: BindingInput, outcome: &BindingOutcome) {
        let mut bindings = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if bindings.len() < EXECUTION_BINDINGS && !bindings.iter().any(|(bound, _)| *bound == input)
        {
            bindings.push((input, outcome.clone()));
        }
    }
}

impl fmt::Debug for ExecutionBindings {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ExecutionBindings")
    }
}

/// Everything [`HostBinding::bind_node`] reads of a call, owned.
#[derive(PartialEq)]
struct BindingInput {
    sig: i32,
    result: BindingField,
    arguments: Vec<(ResultType, PhysicalLayout, BindingField, OperandNode)>,
    in_union: bool,
    explicit_cast_policy: Option<bool>,
    statement: StatementSettings,
}

#[derive(PartialEq)]
struct BindingField {
    ty: WireFieldType,
    collate: i32,
    charset: String,
}

impl BindingField {
    fn of(field: &WireField<'_>) -> Self {
        Self {
            ty: field.ty,
            collate: field.collate,
            charset: field.charset.to_owned(),
        }
    }
}

impl BindingInput {
    fn of(call: &WireCall<'_>, statement: &StatementSettings) -> Self {
        Self {
            sig: call.sig.raw(),
            result: BindingField::of(&call.result),
            arguments: call
                .arguments
                .iter()
                .map(|operand| {
                    (
                        operand.bound,
                        operand.layout,
                        BindingField::of(&operand.declared),
                        operand.node,
                    )
                })
                .collect(),
            in_union: matches!(call.metadata, CallMetadata::InUnion(true)),
            explicit_cast_policy: call.explicit_cast_policy,
            statement: statement.clone(),
        }
    }
}

/// Test builds only (`test-util`): with `TIDB_TIFORTH_EXECUTION_TRACE`
/// naming a file, one line for each call an execution plans: `bind` when it
/// called the shared binding, `reuse` when an earlier execution's binding
/// served it, `host` when the host refused it first, each with the outcome
/// it had and the one it has now, the statement's context, the call's
/// shared bindings ([`ExecutionBindings`]) and how many they keep now;
/// `skip` for each call it leaves with the cached plan's refusal; `unbuilt`
/// and `internal` for each call [`unbuilt_call`] or [`internal_error`]
/// decides; and `copy-refused` for each call over a parameter an executor's
/// copy refuses ([`plan_unplanned`]). Each line ends with the test that ran
/// it, so a run counts them (#refine:#172).
#[cfg(any(test, feature = "test-util"))]
fn call_outcome(call: Option<&PlannedCall>) -> String {
    match call {
        None => "Unplanned".to_owned(),
        Some(Ok(_)) => "Ok".to_owned(),
        Some(Err(refusal)) => refusal_rule(refusal),
    }
}

#[cfg(any(test, feature = "test-util"))]
fn carries_detached_parameter(expr: &Expression) -> bool {
    match expr {
        Expression::Constant(c) => c.detached_parameter,
        Expression::ScalarFunction(call) => call.args.iter().any(carries_detached_parameter),
        _ => false,
    }
}

#[cfg(any(test, feature = "test-util"))]
fn refusal_rule(refusal: &PlanRefusal) -> String {
    match refusal {
        PlanRefusal::Catalog(_) => "Catalog".to_owned(),
        PlanRefusal::Host(rule) => format!("{rule:?}"),
    }
}

#[cfg(any(test, feature = "test-util"))]
fn trace_execution(line: &str) {
    use std::io::Write;
    let Some(path) = std::env::var_os("TIDB_TIFORTH_EXECUTION_TRACE") else {
        return;
    };
    let test = std::env::args()
        .skip(1)
        .find(|arg| !arg.starts_with('-'))
        .unwrap_or_default();
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = file.write_all(format!("{line}\t{test}\n").as_bytes());
    }
}

/// Test builds with the built-plan check: the text of each call
/// [`plan_for_execution`] planned, its parameters rendered by their values.
#[cfg(any(test, feature = "tiforth-plan-check"))]
static EXECUTION_PLANS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The calls planned for an execution so far in this process, by their
/// text: a test counts how often one execution plans each (#refine:#172).
#[cfg(any(test, feature = "tiforth-plan-check"))]
#[doc(hidden)]
pub fn execution_plans() -> Vec<String> {
    EXECUTION_PLANS.lock().unwrap().clone()
}

/// Test builds with the built-plan check: the text of each call
/// [`plan_for_execution`] served from an earlier execution's binding.
#[cfg(any(test, feature = "tiforth-plan-check"))]
static EXECUTION_REUSES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The calls an execution reused an earlier binding for so far in this
/// process, by their text: with [`execution_plans`], a test counts that one
/// execution binds or reuses each call exactly once (#refine:#172).
#[cfg(any(test, feature = "tiforth-plan-check"))]
#[doc(hidden)]
pub fn execution_reuses() -> Vec<String> {
    EXECUTION_REUSES.lock().unwrap().clone()
}

/// Whether `expr` holds a parameter or a deferred constant: the operands the
/// cached plan could not plan with.
fn carries_marker(expr: &Expression) -> bool {
    match expr {
        Expression::Constant(c) => c.param_marker.is_some() || c.deferred_expr.is_some(),
        Expression::ScalarFunction(call) => call.args.iter().any(carries_marker),
        _ => false,
    }
}

/// A parameter's type for this execution, when it is not its cached type:
/// Go types a parameter by the value each execution reads
/// (`Constant.GetType`, `InferParamTypeFromDatum`), and a plan cached for a
/// wider DECIMAL serves a narrower value (`checkTypesCompatibility4PC`).
/// The same holds for a parameter an executor's copy detached
/// ([`Expression::detach_parameter_markers`]), at a root or not; any other
/// constant has its declared type.
fn parameter_type(c: &Constant) -> Option<FieldType> {
    if c.param_marker.is_none() && !c.detached_parameter {
        return None;
    }
    let ty = tidb_datatype::infer_param_type_from_datum(&c.value);
    (c.ret_type.as_ref().and_then(field_type) != field_type(&ty)).then_some(ty)
}

/// The type this planning gives operand `arg`. A parameter or a deferred
/// constant has none while the plan is cached; while an execution plans, a
/// parameter has this execution's type ([`parameter_type`]) and a deferred
/// constant its cached one. An executor's copy of a parameter has none when
/// its value types it otherwise than declared. A call planned for this
/// execution has the type it was planned with; any other operand, its
/// declared type.
fn operand_type(arg: &Expression, execution: bool) -> Option<Cow<'_, FieldType>> {
    match arg {
        Expression::Constant(c) if c.param_marker.is_some() || c.deferred_expr.is_some() => {
            if !execution {
                return None;
            }
            match parameter_type(c) {
                Some(ty) => Some(Cow::Owned(ty)),
                None => c.ret_type.as_ref().map(Cow::Borrowed),
            }
        }
        // Only an execution's planning types a call over it, from the plan.
        Expression::Constant(c) if parameter_type(c).is_some() => None,
        Expression::ScalarFunction(function) => {
            let declared = function.ret_type.as_ref()?;
            Some(Cow::Borrowed(match &function.tiforth_call {
                Some(Ok(planned)) => planned.produced_type(declared),
                _ => declared,
            }))
        }
        _ => arg.static_type().map(Cow::Borrowed),
    }
}

/// Why [`execution_result`] cannot give a call its type for this execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unbuilt {
    /// An operand has no declared type.
    Declaration,
    /// The builder, over the declared operand types with this execution's
    /// values, does not give the cached signature and type: it read a
    /// parameter's value (`UNIX_TIMESTAMP` takes a constant's fraction from
    /// it, Go `getExpressionFsp`).
    Rebuild,
    /// The builder cannot type this execution's operands.
    Operands,
    /// The builder picks another signature for this execution's operand
    /// types (`FLOOR` of a DECIMAL narrower than BIGINT is `FloorDecToInt`).
    Signature,
}

/// The result type `call` has over this execution's operand types
/// `operands`, when they change it. Go does not rebuild a cached call
/// (#refine:#172): it keeps its signature and its declared type, and a
/// DECIMAL value carries its own scale through the signature's arithmetic
/// (`d * ?` cached for 1.25 gives `2.250` for 1.5). The call's builder (Go
/// `getFunction`) over this execution's operand types gives that scale:
/// the call has the cached type with the width and the scale the builder
/// gives, when the builder gives the cached signature and type over the
/// declared operand types and picks the cached signature over this
/// execution's. When it does not ([`Unbuilt`]), the call keeps what Go runs,
/// and [`unbuilt_call`] decides how it plans. A cast and the charset
/// conversions have the type they convert to.
fn execution_result(
    call: &crate::scalar_function::ScalarFunction,
    cached: &FieldType,
    operands: &[Cow<'_, FieldType>],
    statement: &dyn Columns,
) -> Result<Option<FieldType>, Unbuilt> {
    use crate::convert_charset::{INTERNAL_FUNC_FROM_BINARY, INTERNAL_FUNC_TO_BINARY};
    let name = call.func_name.lowercase();
    if [
        "cast",
        "getvar",
        INTERNAL_FUNC_FROM_BINARY,
        INTERNAL_FUNC_TO_BINARY,
    ]
    .contains(&name)
    {
        return Ok(None);
    }
    let build = |types: &[&FieldType]| {
        let args = call
            .args
            .iter()
            .zip(types)
            .map(|(arg, ty)| retyped(arg, ty))
            .collect();
        let class = crate::builtin::funcs_or_extension(name)?;
        let built = class.get_function(&ExecutionBuild(statement), args).ok()?;
        Some((built.pb_code, built.get_ret_tp()))
    };
    let signature = |built: &(ScalarFuncSig, FieldType)| {
        (built.0, built.1.code(), built.1.flen(), built.1.decimal())
    };
    let cached_signature = (
        call.pb_code(),
        cached.code(),
        cached.flen(),
        cached.decimal(),
    );
    let declared = call
        .args
        .iter()
        .map(Expression::static_type)
        .collect::<Option<Vec<_>>>()
        .ok_or(Unbuilt::Declaration)?;
    if build(&declared).map(|built| signature(&built)) != Some(cached_signature) {
        return Err(Unbuilt::Rebuild);
    }
    let operands = operands.iter().map(|ty| &**ty).collect::<Vec<_>>();
    let (sig, built) = build(&operands).ok_or(Unbuilt::Operands)?;
    if sig != call.pb_code() {
        return Err(Unbuilt::Signature);
    }
    let mut ty = cached.clone();
    ty.set_flen(built.flen());
    ty.set_decimal(built.decimal());
    Ok((ty != *cached).then_some(ty))
}

/// A call [`execution_result`] cannot type for this execution. Its builder
/// picks the signature or the type by a width, a fraction or a value that a
/// parameter changes and the plan cache does not compare; Go keeps the call
/// it cached. No signature TiForth binds has such a builder: the catalog
/// does not bind `FLOOR` or `UNIX_TIMESTAMP`, and every signature it binds
/// is picked by the operands' evaluation types, which the plan cache keeps.
/// The catalog refuses such a call at its cached types, as it did when the
/// plan was cached, and the call runs natively, with Go's result. A call
/// the catalog binds is an internal error that fails the execution (and an
/// assertion in debug builds): it never falls back to native.
fn unbuilt_call(
    call: &crate::scalar_function::ScalarFunction,
    declared_result: &FieldType,
    operands: &[Cow<'_, FieldType>],
    unbuilt: Unbuilt,
    bindings: Option<&ExecutionBindings>,
    attempt: &mut Attempt,
) -> Result<PlannedCall, String> {
    let declared = call
        .args
        .iter()
        .map(|arg| arg.static_type().map(Cow::Borrowed))
        .collect::<Option<Vec<_>>>();
    let cached = bind_call(
        call,
        declared_result,
        declared.as_deref().unwrap_or(operands),
        None,
        bindings,
        attempt,
    );
    match cached {
        Err(PlanRefusal::Catalog(unsupported)) if unsupported.cause().is_none() => {
            #[cfg(any(test, feature = "test-util"))]
            trace_execution(&format!("unbuilt\t{unbuilt:?}\t{}", call.func_name));
            Ok(Err(PlanRefusal::Catalog(unsupported)))
        }
        _ => internal_error(call, &format!("{unbuilt:?}")),
    }
}

/// `arg` with the declared type `ty`, as its builder reads it.
fn retyped(arg: &Expression, ty: &FieldType) -> Expression {
    let mut arg = arg.clone();
    if arg.static_type() != Some(ty) {
        match &mut arg {
            Expression::Constant(c) => c.ret_type = Some(ty.clone()),
            Expression::ScalarFunction(function) => function.ret_type = Some(ty.clone()),
            _ => {}
        }
    }
    arg
}

/// What a builder reads from the executing statement while
/// [`execution_result`] types a call. The plan's own build folded its
/// arguments and reported its warnings, so this one does neither.
struct ExecutionBuild<'a>(&'a dyn Columns);

impl crate::builtin::BuildContext for ExecutionBuild<'_> {
    fn connection_charset_info(&self) -> (&str, &str) {
        self.0.connection_charset_info()
    }

    fn no_unsigned_subtraction(&self) -> bool {
        self.0.no_unsigned_subtraction()
    }

    fn div_precision_increment(&self) -> i64 {
        i64::from(self.0.div_precision_increment())
    }

    fn fold_constant(&self, _: &mut Expression) {}

    fn eval_constant(&self, expression: &Expression) -> Result<Datum, crate::EvalError> {
        expression.eval(self.0, tidb_chunk::row::Row::empty())
    }

    fn append_warning(&self, _: &tidb_terror::TerrorError) {}

    fn time_zone(&self) -> SessionTimeZone {
        self.0.time_zone()
    }

    fn date_modes(&self) -> tidb_datatype::DateModes {
        self.0.date_modes()
    }

    fn columns(&self) -> Option<&dyn Columns> {
        Some(self.0)
    }
}

/// An operand as Go's overflow text renders it for this execution: each
/// parameter by its value; a deferred constant by its expression, whose own
/// parameters render by their values (`Constant.StringWithCtx`).
fn execution_text_operand(arg: &Expression) -> Expression {
    fn strip(expr: &mut Expression) {
        match expr {
            Expression::Constant(c) => {
                c.param_marker = None;
                if let Some(deferred) = c.deferred_expr.as_deref_mut() {
                    strip(deferred);
                }
            }
            Expression::ScalarFunction(function) => function.args.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut operand = arg.clone();
    strip(&mut operand);
    operand
}

/// Test builds only: each call planned when its plan was optimized must plan
/// the same now, a refusal and the overflow text included. A call changed
/// after planning (its result type, an operand) would otherwise bind a stale
/// plan on the TiForth route. A call planned for this execution
/// ([`plan_for_execution`]) is skipped: its plan read the markers the copy
/// no longer carries.
#[cfg(any(test, feature = "tiforth-plan-check"))]
fn check_built_plans(expressions: &[Expression]) {
    for expr in expressions {
        let Expression::ScalarFunction(function) = expr else {
            continue;
        };
        check_built_plans(&function.args);
        if function.tiforth_for_execution {
            continue;
        }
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

/// Offer the call exactly as the plan states it. The shared binding derives
/// its options from these facts, while the shared catalog decides whether
/// the call can execute.
pub(crate) fn plan_call(call: &crate::scalar_function::ScalarFunction) -> PlannedCall {
    match plan_call_for(call, None, None, &mut Attempt::None) {
        Ok(planned) => planned,
        // Only an execution's planning types a call over operands it
        // retyped ([`unbuilt_call`]).
        Err(error) => unreachable!("{error}"),
    }
}

/// [`plan_call`]; with `execution`, the executing statement, for
/// [`plan_for_execution`]: its parameters are operands of this execution's
/// types, and so is the call's result when they change it. `bindings` are
/// the bindings earlier executions made; `attempt` says whether this
/// planning called the shared binding.
fn plan_call_for(
    call: &crate::scalar_function::ScalarFunction,
    execution: Option<&dyn Columns>,
    bindings: Option<&ExecutionBindings>,
    attempt: &mut Attempt,
) -> Result<PlannedCall, String> {
    let Some(declared_result) = call.ret_type.as_ref() else {
        return Ok(Err(PlanRule::Declaration.into()));
    };
    let code = call.pb_code();
    // A call with no signature is refused before its operands are typed.
    if code == ScalarFuncSig::Unspecified {
        return Ok(Err(declined(code, Decline::Unspecified)));
    }
    let typed = call
        .args
        .iter()
        .map(|arg| operand_type(arg, execution.is_some()))
        .collect::<Vec<_>>();
    if typed.iter().any(Option::is_none) {
        return match execution {
            None => Ok(Err(deferred(call, code, &typed))),
            // The cached plan deferred the call only when every operand
            // without a type was one an execution types ([`deferred`]).
            Some(_) => internal_error(call, "an operand has no type"),
        };
    }
    let operands = typed.into_iter().flatten().collect::<Vec<_>>();
    let changed = call
        .args
        .iter()
        .zip(&operands)
        .any(|(arg, ty)| arg.static_type() != Some(ty.as_ref()));
    let execution_type = match execution {
        Some(statement) if changed => {
            match execution_result(call, declared_result, &operands, statement) {
                Ok(ty) => ty,
                Err(unbuilt) => {
                    return unbuilt_call(
                        call,
                        declared_result,
                        &operands,
                        unbuilt,
                        bindings,
                        attempt,
                    )
                }
            }
        }
        _ => None,
    };
    Ok(bind_call(
        call,
        declared_result,
        &operands,
        execution_type,
        bindings,
        attempt,
    ))
}

/// The cached plan's refusal of a call some of whose operands have no type
/// until an execution installs its values ([`operand_type`]). The catalog
/// decides first, by the call's signature alone (#refine:#172): a signature
/// it never binds is refused now with the catalog's refusal, as binding it
/// would be, whatever the values; so is a call with an operand the host
/// cannot declare. Each execution then keeps the refusal without planning
/// or binding the call ([`plan_for_execution`]). Any other call is deferred
/// to its executions ([`PlanRule::Operand`]).
fn deferred(
    call: &crate::scalar_function::ScalarFunction,
    code: ScalarFuncSig,
    operands: &[Option<Cow<'_, FieldType>>],
) -> PlanRefusal {
    let Some(name) = ScalarSig::from_raw(code as i32).name() else {
        return declined(code, Decline::UnknownScalar(code as i32));
    };
    if !FunctionRegistry::new().contains(name) {
        return declined(
            code,
            Decline::Catalog(RegistryError::Unregistered(name.to_owned())),
        );
    }
    let declared = call.args.iter().zip(operands).all(|(arg, ty)| match ty {
        Some(ty) => bound_type(arg, ty).is_some(),
        // Only an execution's value types it, and the plan declares it.
        None => matches!(
            arg,
            Expression::Constant(c)
                if (c.param_marker.is_some() || c.deferred_expr.is_some() || c.detached_parameter)
                    && c.ret_type.is_some()
        ),
    });
    if !declared {
        return PlanRule::Declaration.into();
    }
    PlanRule::Operand.into()
}

/// A point of planning for an execution that the cached plan's refusals
/// leave unreachable: the execution fails with an internal error (and an
/// assertion in debug builds), and no call is left native for it.
fn internal_error(
    call: &crate::scalar_function::ScalarFunction,
    what: &str,
) -> Result<PlannedCall, String> {
    #[cfg(any(test, feature = "test-util"))]
    trace_execution(&format!("internal\t{what}\t{}", call.func_name));
    let error = format!(
        "TiForth planning of {} for an execution: {what}",
        call.func_name
    );
    if cfg!(debug_assertions) {
        panic!("{error}");
    }
    Err(error)
}

/// [`plan_call_for`] once the operands have their types: `operands` for the
/// call's arguments, and `execution_type` for its result when this
/// execution's operand types change it. With `bindings`, a binding an
/// earlier execution made for the same input serves this one
/// ([`ExecutionBindings`]); `attempt` says which.
///
/// The call binds nullable operands and a nullable result whatever the plan
/// declares ([`bound_type`]), so it is bound once: here, never again where
/// it is attached to its inputs. The plan's NOT NULL is the route's output
/// declaration, which the host checks at receipt
/// (TiForth docs/requirements.md#declared-not-null-at-host-receipt).
fn bind_call(
    call: &crate::scalar_function::ScalarFunction,
    declared_result: &FieldType,
    operands: &[Cow<'_, FieldType>],
    execution_type: Option<FieldType>,
    bindings: Option<&ExecutionBindings>,
    attempt: &mut Attempt,
) -> PlannedCall {
    use PlanRule::{Declaration, Diagnostic};
    use ScalarFuncSig as Sig;
    let args = &call.args;
    let code = call.pb_code();
    let sig = ScalarSig::from_raw(code as i32);
    let native = as_nullable(execution_type.as_ref().unwrap_or(declared_result));
    let binding = BINDING.read().unwrap();
    let operands = args
        .iter()
        .zip(operands)
        .map(|(arg, ty)| {
            let bound = bound_type(arg, ty)?;
            let ty = if bound.nullable {
                as_nullable(ty)
            } else {
                Cow::Borrowed(&**ty)
            };
            Some((bound, ty))
        })
        .collect::<Option<Vec<_>>>()
        .ok_or(Declaration)?;
    let arguments = args
        .iter()
        .zip(&operands)
        .map(|(arg, (bound, ty))| {
            let declared = wire(ty);
            WireOperand {
                bound: *bound,
                layout: match arg {
                    Expression::ScalarFunction(function) => match &function.tiforth_call {
                        Some(Ok(planned)) => planned.result_layout(),
                        _ => PhysicalLayout::Default,
                    },
                    _ => binding.column_layout(&declared),
                },
                declared,
                node: operand_node(arg),
            }
        })
        .collect::<Vec<_>>();
    let mut result = wire(&native);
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
            return Err(Declaration.into());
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
    let wire_call = WireCall {
        sig,
        result,
        arguments: &arguments,
        metadata: CallMetadata::InUnion(call.cast_in_union()),
        // The SQL planner knows the explicit-cast policy of FromBinary and
        // ToBinary, so the binding never needs the consuming call.
        explicit_cast_policy: Some(call.cannot_convert_string_as_warning()),
        parent: None,
    };
    let statement = division_statement.as_ref().unwrap_or(&PLANNING);
    let bind = || {
        #[cfg(test)]
        tests::BINDS.set(tests::BINDS.get() + 1);
        binding
            .bind_node(
                &wire_call,
                SessionCapabilities::default(),
                statement,
                // Go's overflow text is rendered only when the call reports
                // the overflow ([`OperandText`]), never while planning.
                |_| Ok(None),
            )
            .map(|node| node.call)
            .map_err(|error| match error {
                TreeError::Declined(decline) => declined(code, decline),
                TreeError::Host(rule) => PlanRefusal::Host(rule),
                // `bind_node` attaches no operands, so it reports none.
                TreeError::Expression(_) => PlanRefusal::Host(PlanRule::OperandContract),
            })
    };
    let bound = match bindings {
        Some(bindings) => {
            let input = BindingInput::of(&wire_call, statement);
            match bindings.get(&input) {
                Some(outcome) => {
                    *attempt = Attempt::Reused;
                    outcome
                }
                None => {
                    *attempt = Attempt::Bound;
                    let outcome = bind();
                    bindings.insert(input, &outcome);
                    outcome
                }
            }
        }
        None => {
            *attempt = Attempt::Bound;
            bind()
        }
    }?;
    drop(binding);
    let (call, operand_text) = match &args[..] {
        [left, right] if tiforth_host_binding::has_arithmetic_diagnostic(sig) => {
            // Go's overflow text names each operand's `StringWithCtx`; an
            // operand the host cannot render refuses the call.
            if !(renders_operand_text(left) && renders_operand_text(right)) {
                return Err(Diagnostic.into());
            }
            let text = Arc::new(OperandText {
                sig,
                operands: [execution_text_operand(left), execution_text_operand(right)],
                marked: args
                    .iter()
                    .any(carries_marker)
                    .then(|| [left.clone(), right.clone()]),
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
    Ok(Arc::new(Planned {
        call,
        operand_text,
        execution_type,
    }))
}

/// What an operand is in the plan, as far as the shared binding reads it.
/// Go serializes a correlated column's current value as a constant; it is
/// never a binary literal, which is all the binding distinguishes.
fn operand_node(arg: &Expression) -> OperandNode {
    match arg {
        Expression::Column(_) | Expression::CorrelatedColumn(_) => OperandNode::Column,
        Expression::Constant(c) if matches!(c.value, Datum::BinaryLiteral(_)) => {
            OperandNode::Constant(ConstantKind::BinaryLiteral)
        }
        Expression::ScalarFunction(function) => {
            OperandNode::Call(ScalarSig::from_raw(function.pb_code() as i32))
        }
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
        Decline::UnknownScalar(raw) | Decline::Catalog(RegistryError::UnknownScalar(raw)) => {
            PlanRule::UnknownScalar(raw)
        }
        Decline::UnknownExprType(raw) => PlanRule::UnknownExprType(raw),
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
fn decimal_slot(value: &Decimal, precision: u8, scale: u8) -> Result<Scalar<'static>, LiteralRule> {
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

/// The literal of `c`, of its type `parameter` for this execution when it is
/// a parameter its value types otherwise than declared ([`parameter_type`]),
/// else of its declared type.
fn literal(
    c: &mut Constant,
    parameter: Option<&FieldType>,
    moved_bytes: &mut bool,
) -> Result<BoundExpression, Refusal> {
    use Refusal::{DeferredConstant, FieldType as Field, LiteralType, LiteralValue};
    const HERE: Site = Site::UNLOCATED;
    if c.param_marker.is_some() || c.deferred_expr.is_some() {
        return Err(DeferredConstant(HERE));
    }
    let ty = parameter
        .or(c.ret_type.as_ref())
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

/// Whether [`scalar_input`] takes `value` as an input of type `ty`, for a
/// value no binding keeps.
fn check_input(value: &Datum, ty: SqlType) -> Result<(), Refusal> {
    match (value, ty.kind) {
        // Its bytes are not copied to be checked.
        (
            Datum::Null | Datum::String(_) | Datum::Bytes(_) | Datum::BinaryLiteral(_),
            SqlKind::Binary(_),
        ) => Ok(()),
        _ => scalar_input(value, ty).map(drop),
    }
}

/// The logical type of an operand while the plan is cached.
#[cfg(test)]
fn logical_type(expr: &Expression) -> Option<ResultType> {
    let ty = operand_type(expr, false)?;
    bound_type(expr, &ty)
}

/// The logical type operand `arg` binds with, of the type `ty` this
/// planning gives it ([`operand_type`]). A column is nullable whatever the
/// plan declares, as every TiForth input is ([`column_type`]), and so is a
/// planned call over it ([`bind_call`]). A call only the host implements is
/// nullable too ([`call_nullable`]).
fn bound_type(arg: &Expression, ty: &FieldType) -> Option<ResultType> {
    match arg {
        Expression::Column(column) => column_type(column).ok(),
        Expression::CorrelatedColumn(column) => column_type(&column.column).ok(),
        Expression::Constant(c) => Some(ResultType {
            sql_type: field_type(ty)?,
            nullable: c.value.is_null(),
        }),
        Expression::ScalarFunction(function) => {
            if let Some(Ok(bound)) = &function.tiforth_call {
                return Some(bound.result_type());
            }
            Some(ResultType {
                sql_type: result_type(ty)?,
                nullable: call_nullable(function),
            })
        }
        _ => None,
    }
}

/// The nullability of a call's result, wherever an operand or an attached
/// host function states it: what TiForth's own binding of the call infers,
/// or nullable when it has none. A host function that replaces a planned
/// call ([`NativeScalar`]) declares the same, because the call that reads
/// its result is already bound over the planned one.
fn call_nullable(function: &crate::scalar_function::ScalarFunction) -> bool {
    match &function.tiforth_call {
        Some(Ok(planned)) => planned.result_type().nullable,
        _ => true,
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
    // Nullability is not compared. TiForth declares every input column
    // nullable, so it can infer a nullable result where the plan declares
    // NOT NULL. The route declares the plan's nullability on its output,
    // and the host checks a plan NOT NULL on the rows it receives
    // (TiForth docs/requirements.md#declared-not-null-at-host-receipt).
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
    // Every TiForth input is declared nullable, where the plan's column is
    // NOT NULL too ([`column_type`]).
    if field.sql_type != ty.sql_type || field.nullable != ty.nullable {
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
    Parameter(usize),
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
    correlated: Option<&'a mut CorrelatedSlots>,
    parameters: Option<&'a mut ParameterSlots>,
    capabilities: SessionCapabilities,
    requirements: FunctionRequirements,
}

/// The parameters and deferred constants a binding made for a plan reads,
/// in runtime slot order (#refine:#189 D1): per slot the expression list it
/// was bound from (`source`), the constant's place there (the root's index,
/// then each argument's) and the type it binds with. Bindings that run
/// together share their slots: each binds its expressions under its own
/// source ([`Self::bind_source`]). It holds no value: a cached plan serves
/// every execution, and each one supplies the values its plan holds then
/// ([`Self::values`]). A parameter binds with the type this planning gives
/// it ([`parameter_type`]); a plan whose executions give it another type is
/// bound again.
#[derive(Clone, Debug, Default)]
pub struct ParameterSlots {
    slots: Vec<(usize, Vec<usize>, ResultType)>,
    source: usize,
}

impl ParameterSlots {
    /// The slot of the parameter or deferred constant `constant` at `path`,
    /// typed `produced` when this planning types it otherwise than declared.
    /// A runtime input is a value the host converts as it converts a
    /// correlated column's ([`CorrelatedSlots`]), so it takes those types.
    /// It refuses a value its type cannot hold, as a literal does: a folded
    /// deferred DECIMAL division keeps more digits than its declared scale.
    /// An execution whose value differs in that binds again
    /// ([`parameter_types`]).
    fn slot(
        &mut self,
        path: &[usize],
        constant: &Constant,
        produced: Option<&FieldType>,
    ) -> Result<(usize, ResultType), Refusal> {
        const HERE: Site = Site::UNLOCATED;
        let ty = produced
            .or(constant.ret_type.as_ref())
            .and_then(field_type)
            .ok_or(Refusal::FieldType(HERE))?;
        match ty.kind {
            SqlKind::Binary(_)
            | SqlKind::Signed { .. }
            | SqlKind::Unsigned { .. }
            | SqlKind::Float32
            | SqlKind::Float64
            | SqlKind::Decimal { .. }
            | SqlKind::Date
            | SqlKind::Timestamp { .. }
            | SqlKind::DateTime { .. } => {}
            _ => return Err(Refusal::DeferredConstant(HERE)),
        }
        check_input(&constant.value, ty)?;
        // The call over it is planned with this value's nullability
        // ([`bound_type`]); an execution that differs in it binds again
        // ([`parameter_types`]).
        let result = ResultType {
            sql_type: ty,
            nullable: constant.value.is_null(),
        };
        let index = self.slots.len();
        self.slots.push((self.source, path.to_vec(), result));
        Ok((index, result))
    }

    /// Records the slots of the next expressions bound under `source`.
    pub fn bind_source(&mut self, source: usize) {
        self.source = source;
    }

    /// Whether the binding reads none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// This execution's values of these slots, from `sources`: the
    /// expression lists the bindings were made from, by source, as the plan
    /// this execution runs holds them, its values installed.
    ///
    /// # Errors
    ///
    /// A slot whose place holds no constant, or a value of another type or
    /// nullability.
    pub fn values(&self, sources: &[&[Expression]]) -> Result<Vec<Scalar<'static>>, Refusal> {
        const HERE: Site = Site::UNLOCATED;
        self.slots
            .iter()
            .map(|(source, path, result)| {
                let expressions = sources
                    .get(*source)
                    .ok_or(Refusal::DeferredConstant(HERE))?;
                let (first, rest) = path.split_first().ok_or(Refusal::DeferredConstant(HERE))?;
                let mut node = expressions
                    .get(*first)
                    .ok_or(Refusal::DeferredConstant(HERE))?;
                for index in rest {
                    let Expression::ScalarFunction(function) = node else {
                        return Err(Refusal::DeferredConstant(HERE));
                    };
                    node = function
                        .args
                        .get(*index)
                        .ok_or(Refusal::DeferredConstant(HERE))?;
                }
                let Expression::Constant(constant) = node else {
                    return Err(Refusal::DeferredConstant(HERE));
                };
                // The call over it would read a NULL its binding rules out.
                if constant.value.is_null() && !result.nullable {
                    return Err(Refusal::DeferredConstant(HERE));
                }
                scalar_input(&constant.value, result.sql_type)
            })
            .collect()
    }
}

/// How a parameter or a deferred constant binds in one planning: its marker
/// order (-1 for a deferred constant), its type, and whether an overflow
/// text can name it ([`renders_operand_text`]).
pub type BoundParameter = (i64, Option<ResultType>, bool);

/// How each parameter and deferred constant of `expressions` binds in this
/// planning, added to `types`: with [`parameter_type`], else its declared
/// type, nullable when its value is NULL; `None` where its value does not
/// fit that type, which no binding takes ([`ParameterSlots::slot`]). Two
/// plannings that give the same bind the same way (#refine:#172,
/// #refine:#189 D2).
pub fn parameter_types(expressions: &[Expression], types: &mut Vec<BoundParameter>) {
    for expr in expressions {
        match expr {
            Expression::Constant(c) => {
                if c.param_marker.is_some() || c.deferred_expr.is_some() {
                    let ty = parameter_type(c);
                    types.push((
                        c.param_marker.as_ref().map_or(-1, |marker| marker.order),
                        ty.as_ref()
                            .or(c.ret_type.as_ref())
                            .and_then(field_type)
                            .filter(|ty| check_input(&c.value, *ty).is_ok())
                            .map(|sql_type| ResultType {
                                sql_type,
                                nullable: c.value.is_null(),
                            }),
                        constant_renders(c),
                    ));
                }
            }
            Expression::ScalarFunction(function) => parameter_types(&function.args, types),
            _ => {}
        }
    }
}

/// The outer-row columns one bound fragment reads, in runtime slot order:
/// per slot the column's identity (`unique_id`) and the type it binds with.
/// It holds no cell: the cells are re-created per execution and per
/// parallel Apply worker, and each build of the fragment finds its own
/// ([`Self::resolve`]).
#[derive(Clone, Debug, Default)]
pub struct CorrelatedSlots {
    slots: Vec<(i64, ResultType)>,
}

impl CorrelatedSlots {
    /// The slot of `column`, one per identity and type. A column without a
    /// cell (`data`) has no outer value to read and does not bind.
    fn slot(&mut self, column: &CorrelatedColumn) -> Result<(usize, ResultType), Refusal> {
        const HERE: Site = Site::UNLOCATED;
        if column.data.is_none() {
            return Err(Refusal::ExpressionVariant(HERE));
        }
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
        let id = column.column.unique_id;
        if let Some(index) = self
            .slots
            .iter()
            .position(|&(existing, ty)| existing == id && ty == result)
        {
            return Ok((index, result));
        }
        let index = self.slots.len();
        self.slots.push((id, result));
        Ok((index, result))
    }

    /// This build's cells of these slots, from `expressions`: the
    /// expressions the fragment binds, as the plan being built holds them.
    /// A slot reads the cell of the first correlated column of its identity
    /// there: one execution's plan, and each parallel Apply worker's, gives
    /// every column of one identity the same cell
    /// (`extract_cor_columns_by_schema_4_physical_plan`, Go
    /// `ExtractCorColumnsBySchema`). `None`: a slot no column there holds a
    /// cell for.
    pub fn resolve<'e>(
        &self,
        expressions: impl IntoIterator<Item = &'e Expression>,
    ) -> Option<CorrelatedCells> {
        let columns = expressions
            .into_iter()
            .flat_map(crate::simple_expr::extract_cor_columns)
            .collect::<Vec<_>>();
        let cells = self
            .slots
            .iter()
            .map(|&(id, result)| {
                let cell = columns
                    .iter()
                    .filter(|column| column.column.unique_id == id)
                    .find_map(|column| column.data.clone())?;
                Some((cell, result))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(CorrelatedCells { cells })
    }
}

/// One build's outer-row cells of a fragment's [`CorrelatedSlots`], in slot
/// order. Snapshot after Apply writes the row's values and before the inner
/// opens.
pub struct CorrelatedCells {
    cells: Vec<(Arc<RwLock<Datum>>, ResultType)>,
}

impl CorrelatedCells {
    /// The cells' current values, the fragment's correlated runtime inputs.
    pub fn snapshot(&self) -> Result<Vec<Scalar<'static>>, Refusal> {
        self.cells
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
        // The type of the values the node produces, when it is not the
        // declared type: this execution's ([`plan_for_execution`]).
        let mut produced = None;
        let node = match expr {
            Expression::Constant(c)
                if self.parameters.is_some()
                    && (c.param_marker.is_some() || c.deferred_expr.is_some()) =>
            {
                produced = parameter_type(c);
                let parameters = self
                    .parameters
                    .as_deref_mut()
                    .ok_or(Refusal::DeferredConstant(HERE))?;
                let (index, result) = parameters.slot(&self.path, c, produced.as_ref())?;
                self.intern(PhysicalNode::Parameter(index), || {
                    BoundExpression::runtime_input(RuntimeInputKind::Parameter, index, result)
                        .map_err(|_| Refusal::DeferredConstant(HERE))
                })?
            }
            Expression::Constant(c) => {
                produced = parameter_type(c);
                self.intern(PhysicalNode::Literal(c), || {
                    literal(c, produced.as_ref(), moved_bytes)
                })?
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
                    produced.clone_from(&planned.execution_type);
                    self.intern(PhysicalNode::Call(Arc::as_ptr(planned), ids), || {
                        BoundExpression::from_bound_call(planned.call.clone(), args)
                            .map_err(|_| Refusal::CallNotPlanned(HERE, PlanRule::OperandContract))
                    })?
                } else {
                    let kind = native.ok_or(Refusal::Registry(HERE))?;
                    let field = function.ret_type.as_ref().ok_or(Refusal::FieldType(HERE))?;
                    let result = ResultType {
                        sql_type: field_type(field).ok_or(Refusal::FieldType(HERE))?,
                        nullable: call_nullable(function),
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
        let declared = expr.static_type().ok_or(Refusal::FieldType(HERE))?;
        let field = produced.as_ref().unwrap_or(declared);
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

/// As [`attach`], for a fragment that reopens: each correlated column the
/// expressions read binds to its slot in `correlated`.
pub fn attach_reopened(
    expressions: &mut [Expression],
    input: LogicalSchema<'_>,
    moved_bytes: &mut bool,
    correlated: &mut CorrelatedSlots,
) -> Result<Vec<BoundExpression>, Refusal> {
    Attachments {
        correlated: Some(correlated),
        ..Attachments::default()
    }
    .attach_all(expressions, input, moved_bytes)
}

/// As [`attach`] and [`attach_reopened`], for a binding made for a plan
/// (#refine:#189 D1): the expressions keep their parameter markers, and each
/// parameter or deferred constant binds as a runtime input, its slot in
/// `parameters`.
pub fn attach_planned(
    expressions: &mut [Expression],
    input: LogicalSchema<'_>,
    moved_bytes: &mut bool,
    correlated: Option<&mut CorrelatedSlots>,
    parameters: &mut ParameterSlots,
) -> Result<Vec<BoundExpression>, Refusal> {
    Attachments {
        correlated,
        parameters: Some(parameters),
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
    attach_projection_with_bindings(expressions, input, moved_bytes, capabilities, None, None)
}

/// As [`attach_projection`], for a binding made for a plan: see
/// [`attach_planned`].
pub fn attach_projection_planned(
    expressions: &mut [Expression],
    input: LogicalSchema<'_>,
    moved_bytes: &mut bool,
    capabilities: SessionCapabilities,
    correlated: Option<&mut CorrelatedSlots>,
    parameters: &mut ParameterSlots,
) -> Result<(Vec<BoundExpression>, FunctionRequirements), Refusal> {
    attach_projection_with_bindings(
        expressions,
        input,
        moved_bytes,
        capabilities,
        correlated,
        Some(parameters),
    )
}

/// As [`attach_projection`], for a fragment that reopens: each correlated
/// column the expressions read binds to its slot in `correlated`.
pub fn attach_projection_reopened(
    expressions: &mut [Expression],
    input: LogicalSchema<'_>,
    moved_bytes: &mut bool,
    capabilities: SessionCapabilities,
    correlated: &mut CorrelatedSlots,
) -> Result<(Vec<BoundExpression>, FunctionRequirements), Refusal> {
    attach_projection_with_bindings(
        expressions,
        input,
        moved_bytes,
        capabilities,
        Some(correlated),
        None,
    )
}

fn attach_projection_with_bindings(
    expressions: &mut [Expression],
    input: LogicalSchema<'_>,
    moved_bytes: &mut bool,
    capabilities: SessionCapabilities,
    correlated: Option<&mut CorrelatedSlots>,
    parameters: Option<&mut ParameterSlots>,
) -> Result<(Vec<BoundExpression>, FunctionRequirements), Refusal> {
    let registry = BINDING.read().unwrap();
    let mut bindings = Attachments {
        registry: Some(&registry),
        correlated,
        parameters,
        capabilities,
        ..Attachments::default()
    };
    let outputs = bindings.attach_all(expressions, input, moved_bytes)?;
    Ok((outputs, bindings.requirements))
}

/// An output can have more conservative native/wire nullability than the
/// bound logical result. Never change the MySQL metadata to enable this path.
/// A call planned for this execution produces values of this execution's
/// type ([`plan_for_execution`]), and a parameter its value's
/// ([`parameter_type`]): the output keeps the declared type as its metadata,
/// as Go's does, and each value its own scale. A refusal names output
/// `index`.
pub fn compatible_output(
    index: usize,
    expr: &Expression,
    bound: &BoundExpression,
    wire: &FieldType,
) -> Result<(), Refusal> {
    // The wire field describes the same output as the expression, which
    // either passes a stored column through or produces new values.
    let declared = expr.static_type().and_then(|ty| declared_type(expr, ty));
    let produced = match expr {
        Expression::ScalarFunction(function) => match &function.tiforth_call {
            Some(Ok(planned)) => planned.execution_type.clone(),
            _ => None,
        },
        Expression::Constant(c) => parameter_type(c),
        _ => None,
    };
    if declared.is_some()
        && declared == declared_type(expr, wire)
        && compatible_field(
            bound.result_type(),
            produced
                .as_ref()
                .map_or(declared, |ty| declared_type(expr, ty)),
            wire,
        )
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

    #[test]
    fn unknown_wire_ids_keep_their_domain_and_signed_number() {
        let refuse = |cause| declined(ScalarFuncSig::PlusInt, cause);
        assert!(matches!(
            refuse(Decline::UnknownScalar(-1)),
            PlanRefusal::Host(PlanRule::UnknownScalar(-1))
        ));
        assert!(matches!(
            refuse(Decline::Catalog(RegistryError::UnknownScalar(i32::MIN))),
            PlanRefusal::Host(PlanRule::UnknownScalar(i32::MIN))
        ));
        assert!(matches!(
            refuse(Decline::UnknownExprType(-1)),
            PlanRefusal::Host(PlanRule::UnknownExprType(-1))
        ));
        assert!(matches!(
            refuse(Decline::Unspecified),
            PlanRefusal::Host(PlanRule::Unspecified)
        ));
    }

    thread_local! {
        /// Set while a test binds a plan it made stale on purpose, to see the
        /// route refuse it; the built-plan check would stop it first.
        pub(super) static KEEPS_STALE_PLAN: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
        /// How many times this thread offered a call to the shared binding.
        pub(super) static BINDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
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
        let right = CorrelatedColumn::new(Column::new(11, ty));
        let mut expressions =
            [left.clone(), left.clone(), right.clone()].map(Expression::CorrelatedColumn);
        let schema = LogicalSchema::new(&[]).unwrap();
        let mut moved = false;
        assert!(matches!(
            attach(&mut expressions, schema, &mut moved),
            Err(Refusal::ExpressionVariant(_)),
        ));
        let mut correlated = CorrelatedSlots::default();
        let bound = attach_reopened(&mut expressions, schema, &mut moved, &mut correlated).unwrap();
        let program = CompiledExpressions::from_bound(&bound, schema).unwrap();
        let cells = correlated.resolve(&expressions).unwrap();
        left.bind(Datum::new_bytes_datum(vec![0, 255]));
        right.bind(Datum::new_string_datum(b"right".to_vec()));
        let first = cells.snapshot().unwrap();
        left.bind(Datum::new_string_datum(b"next".to_vec()));
        right.bind(Datum::Null);
        let second = cells.snapshot().unwrap();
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
        let mut correlated = CorrelatedSlots::default();
        assert_eq!(correlated.slot(&column).unwrap().0, 0);
        // Each build reads the cell its own plan gives the column.
        let rebuilt = CorrelatedColumn::with_value(column.column.clone(), Datum::Float32(2.5));
        for (column, expected) in [(column, 1.25_f32), (rebuilt, 2.5_f32)] {
            let cells = correlated
                .resolve([&Expression::CorrelatedColumn(column)])
                .unwrap();
            assert!(
                matches!(&cells.snapshot().unwrap()[..], [Scalar::F32(value)] if *value == expected)
            );
        }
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
            let bound = literal(&mut constant, None, &mut moved).unwrap();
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
    fn a_column_operand_binds_nullable_whatever_the_plan_declares() {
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
                assert!(bound.argument_types().iter().all(|t| t.nullable));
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
        let ty = col.ret_type.as_mut().unwrap();
        ty.add_flags(FieldTypeFlags::UNSIGNED);
        let mut changed = fields;
        changed[0].sql_type = field_type(ty).unwrap();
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

        assert!(literal(&mut decimal_constant("3.25", 3, 2), None, &mut false).is_ok());
        let mut null = decimal_constant("0", 10, 2);
        null.value = Datum::Null;
        assert!(literal(&mut null, None, &mut false).is_ok());
        assert!(matches!(
            literal(&mut decimal_constant("3.255", 10, 2), None, &mut false),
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
    /// Reader fields as every route declares them: nullable.
    fn special_form_input() -> Vec<LogicalField<'static>> {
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
                nullable: true,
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
        let fields = special_form_input();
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

    /// `coefficient` at `scale` as `output` holds a DECIMAL: a call that
    /// keeps its working form (a product) compares as that form.
    fn decimal_scalar(output: &Scalar<'_>, coefficient: &str, scale: u8) -> Scalar<'static> {
        let coefficient = coefficient.parse().unwrap();
        match output {
            Scalar::DecimalIntermediate(working) => Scalar::DecimalIntermediate(
                tiforth_types::DecimalIntermediate::from_fitted(
                    coefficient,
                    scale,
                    working.layout(),
                )
                .unwrap(),
            ),
            _ => Scalar::Decimal { coefficient, scale },
        }
    }

    /// The planned call of `expr`, or its refusal.
    fn plan_of(expr: &Expression) -> &PlannedCall {
        let Expression::ScalarFunction(function) = expr else {
            panic!("expected a call")
        };
        function
            .tiforth_call
            .as_ref()
            .expect("the call was planned")
    }

    fn planned_for_execution(expr: &Expression) -> bool {
        matches!(expr, Expression::ScalarFunction(function) if function.tiforth_for_execution)
    }

    /// The overflow text the planned call would report.
    fn overflow_text(expr: &Expression) -> Option<String> {
        match plan_of(expr) {
            Ok(planned) => planned.operand_text.as_ref()?.render(),
            Err(refusal) => panic!("refused: {refusal:?}"),
        }
    }

    /// How many times planning for an execution called the shared binding
    /// for a call whose text starts with `call` and names `value`, while
    /// `run` ran.
    fn bindings_during(call: &str, value: &str, run: impl FnOnce()) -> usize {
        let before = execution_plans().len();
        run();
        execution_plans()[before..]
            .iter()
            .filter(|text| text.starts_with(call) && text.contains(value))
            .count()
    }

    /// #refine:#172: a prepared statement's `?` has no value while the
    /// statement is optimized, so the cached plan defers its call. Its first
    /// execution binds it at its value's type; a later execution whose value
    /// has that type runs a copy of the cached plan that binds nothing, and
    /// reuses that binding, while the overflow text names its own value, as
    /// Go's does (`'(test.t.a + 9223372036854775807)'`). The built-plan check
    /// skips it: the copy it binds has no marker left.
    #[test]
    fn a_parameter_call_binds_once_for_its_type() {
        let mut parameter = Constant::new(Datum::Int(172), FieldType::new(FieldTypeCode::LongLong));
        parameter.param_marker = Some(crate::constant::ParamMarker { order: 0 });
        let cached = special_form(
            "plus",
            vec![
                special_form_column(1, 0, FieldTypeCode::LongLong, true),
                Expression::Constant(parameter),
            ],
        );
        assert!(matches!(
            plan_of(&cached),
            Err(PlanRefusal::Host(PlanRule::Operand))
        ));
        for (value, binds) in [(1_720_172, 1), (i64::MAX, 0), (1_720_173, 0)] {
            let mut expr = cached.clone();
            let Expression::ScalarFunction(function) = &mut expr else {
                panic!("expected plus");
            };
            let Expression::Constant(parameter) = &mut function.args[1] else {
                panic!("expected the parameter");
            };
            parameter.replace_cached_value(Datum::Int(value));
            let bound = bindings_during("plus(", &value.to_string(), || {
                plan_for_execution(std::slice::from_mut(&mut expr), &Context).unwrap()
            });
            assert_eq!(bound, binds, "{value}: {:?}", execution_plans());
            assert!(planned_for_execution(&expr));
            assert_eq!(
                overflow_text(&expr).as_deref(),
                Some(format!("(Column#1 + {value})").as_str())
            );
            // A later execution that runs this binding names its own value.
            let later = [Datum::Int(value - 1)].into();
            assert_eq!(
                with_parameter_values(Some(&later), || overflow_text(&expr)).as_deref(),
                Some(format!("(Column#1 + {})", value - 1).as_str())
            );
            let mut copy = expr.clone();
            copy.detach_parameter_markers();
            check_built_plans(std::slice::from_ref(&copy));
        }
    }

    /// A deferred constant (`unix_timestamp()` cached by a prepared
    /// statement) is planned over the value its execution evaluated, and
    /// Go's overflow text names its expression, not the value:
    /// `'(mul(test.t.a, unix_timestamp()) * 99999999999)'`. The copy the
    /// executor binds has lost the expression, so the built-plan check
    /// skips the call: planned again, it would name the value.
    #[test]
    fn a_deferred_call_plans_for_each_execution_and_names_its_expression() {
        let now = crate::new_function::new_function_base(
            &Context,
            "unix_timestamp",
            FieldType::new(FieldTypeCode::LongLong),
            vec![],
        )
        .unwrap();
        let mut deferred = Constant::new(
            Datum::Int(1_766_361_600),
            FieldType::new(FieldTypeCode::LongLong),
        );
        deferred.deferred_expr = Some(Box::new(now));
        let mut expr = special_form(
            "plus",
            vec![
                special_form_column(2, 0, FieldTypeCode::LongLong, true),
                Expression::Constant(deferred),
            ],
        );
        assert!(matches!(
            plan_of(&expr),
            Err(PlanRefusal::Host(PlanRule::Operand))
        ));
        plan_for_execution(std::slice::from_mut(&mut expr), &Context).unwrap();
        assert!(planned_for_execution(&expr));
        assert_eq!(
            overflow_text(&expr).as_deref(),
            Some("(Column#2 + unix_timestamp())")
        );
        let mut copy = expr.clone();
        copy.detach_parameter_markers();
        check_built_plans(std::slice::from_ref(&copy));
    }

    /// The same call reports Go's text where it executes, over a NOT NULL
    /// column as over a nullable one, and binds once: its next execution
    /// reuses the binding, and attaching a copy to the route's nullable input
    /// binds nothing (#refine:#155).
    #[test]
    fn a_not_null_column_binds_once_and_keeps_the_overflow_text() {
        for nullable in [true, false] {
            let now = crate::new_function::new_function_base(
                &Context,
                "unix_timestamp",
                FieldType::new(FieldTypeCode::LongLong),
                vec![],
            )
            .unwrap();
            let mut deferred = Constant::new(
                Datum::Int(1_766_361_600),
                FieldType::new(FieldTypeCode::LongLong),
            );
            deferred.deferred_expr = Some(Box::new(now));
            let mut expr = special_form(
                "plus",
                vec![
                    special_form_column(1, 0, FieldTypeCode::LongLong, nullable),
                    Expression::Constant(deferred),
                ],
            );
            let fields = special_form_input();
            let input = LogicalSchema::new(&fields[..1]).unwrap();
            let before = BINDS.get();
            for _ in 0..2 {
                plan_for_execution(std::slice::from_mut(&mut expr), &Context).unwrap();
                let mut copy = expr.clone();
                copy.detach_parameter_markers();
                let bound = attach(std::slice::from_mut(&mut copy), input, &mut false).unwrap();
                let program = CompiledExpressions::from_bound(&bound, input).unwrap();
                let mut texts = vec![];
                let statement =
                    tiforth_functions::statement::StatementContext::try_from(PLANNING.clone())
                        .unwrap();
                let mut context = tiforth_functions::scalar::EvalContext {
                    statement: &statement,
                    report:
                        &mut |_, _, condition: tiforth_types::statement::RenderedCondition<'_>| {
                            texts.push(String::from_utf8(condition.byte_args[1].to_vec()).unwrap());
                            Ok(())
                        },
                };
                program
                    .execute_row_with_context(&[Scalar::I64(Some(i64::MAX))], 0, &mut context)
                    .unwrap_err();
                assert_eq!(texts, ["(Column#1 + unix_timestamp())"], "{nullable}");
            }
            assert_eq!(BINDS.get() - before, 1, "nullable={nullable}");
        }
    }

    /// A prepared statement's DECIMAL parameter, typed by its first value as
    /// the planner types it (Go `InferParamTypeFromDatum`).
    fn decimal_parameter(text: &str) -> Constant {
        let value = Datum::new_decimal(Decimal::from_signed_literal(text));
        let ty = tidb_datatype::infer_param_type_from_datum(&value);
        let mut parameter = Constant::new(value, ty);
        parameter.param_marker = Some(crate::constant::ParamMarker { order: 0 });
        parameter
    }

    /// Install `text` as this execution's value of the parameter at `path`
    /// below `expr`, as the plan cache rebuilds a cached plan.
    fn install_parameter(expr: &mut Expression, path: &[usize], text: &str) {
        let mut node = expr;
        for &index in path {
            let Expression::ScalarFunction(function) = node else {
                panic!("expected a call");
            };
            node = &mut function.args[index];
        }
        let Expression::Constant(parameter) = node else {
            panic!("expected the parameter");
        };
        parameter.replace_cached_value(Datum::new_decimal(Decimal::from_signed_literal(text)));
    }

    /// The constant at argument `index` of call `expr`.
    fn argument_constant(expr: &Expression, index: usize) -> &Constant {
        let Expression::ScalarFunction(function) = expr else {
            panic!("expected a call");
        };
        let Expression::Constant(constant) = &function.args[index] else {
            panic!("expected a constant");
        };
        constant
    }

    /// The DECIMAL(10,2) column `d` at reader slot 0, and its input field.
    fn decimal_column() -> (Expression, [LogicalField<'static>; 1]) {
        let mut ty = FieldType::new(FieldTypeCode::NewDecimal);
        ty.set_flen(10);
        ty.set_decimal(2);
        let field = LogicalField {
            id: 1,
            name: "d",
            sql_type: field_type(&ty).unwrap(),
            nullable: true,
        };
        let mut column = Column::new(1, ty);
        column.index = 0;
        (Expression::Column(column), [field])
    }

    /// `d * ?` as Go 455ad14a runs it with `d` 1.50 (#refine:#172): the plan
    /// cached for 1.25 serves 1.5 (`checkTypesCompatibility4PC`), and Go
    /// computes with the value's own scale, `1.8750` then `2.250`. That
    /// execution binds the parameter at its own type, of scale 1, on the
    /// executor's copy too, and the product at the scale its builder gives,
    /// 3; the output keeps the cached DECIMAL scale 4 as its metadata. A
    /// value of the cached type binds the cached types. Each set of types
    /// binds once: 1.25 again reuses its first execution's binding.
    #[test]
    fn a_narrower_decimal_parameter_computes_with_its_own_scale() {
        let (d, fields) = decimal_column();
        let input = LogicalSchema::new(&fields).unwrap();
        let mut expr = special_form(
            "mul",
            vec![d, Expression::Constant(decimal_parameter("1.25"))],
        );
        let Expression::ScalarFunction(function) = &expr else {
            panic!("expected mul");
        };
        assert_eq!(function.pb_code(), ScalarFuncSig::MultiplyDecimal);
        let declared = expr.static_type().unwrap().clone();
        assert_eq!(declared.decimal(), 4);
        for (value, product, scale, binds) in [
            ("1.25", "18750", 4, 1),
            ("1.5", "2250", 3, 1),
            ("1.25", "18750", 4, 0),
        ] {
            install_parameter(&mut expr, &[1], value);
            let bound = bindings_during("mul(", value, || {
                plan_for_execution(std::slice::from_mut(&mut expr), &Context).unwrap()
            });
            assert_eq!(bound, binds, "{value}");
            assert!(planned_for_execution(&expr));
            let planned = match plan_of(&expr) {
                Ok(planned) => planned,
                Err(refusal) => panic!("{value}: {refusal:?}"),
            };
            assert_eq!(
                planned.execution_type.as_ref().map(FieldType::decimal),
                (scale != 4).then_some(scale),
                "{value}"
            );
            let mut copy = expr.clone();
            copy.detach_parameter_markers();
            for parameter in [argument_constant(&expr, 1), argument_constant(&copy, 1)] {
                assert_eq!(
                    parameter_type(parameter).as_ref().map(FieldType::decimal),
                    (scale != 4).then_some(1),
                    "{value}"
                );
            }
            let bound = attach(std::slice::from_mut(&mut copy), input, &mut false).unwrap();
            assert!(
                compatible_output(0, &copy, &bound[0], &declared).is_ok(),
                "{value}"
            );
            let program = CompiledExpressions::from_bound(&bound, input).unwrap();
            let row = [decimal_slot(&Decimal::from_signed_literal("1.50"), 10, 2).unwrap()];
            let output = program.execute_row(&row).unwrap();
            assert_eq!(
                output,
                [decimal_scalar(&output[0], product, scale as u8)],
                "{value}"
            );
        }
    }

    /// `d * ?` bound for a plan that keeps its marker (#refine:#189 D1): the
    /// parameter binds as a runtime input where the call planned for this
    /// execution reads a constant operand, and each execution supplies its
    /// value from the plan (`ParameterSlots::values`), which the call
    /// computes with as it does with the literal.
    #[test]
    fn a_planned_parameter_binds_as_a_runtime_input() {
        let (d, fields) = decimal_column();
        let input = LogicalSchema::new(&fields).unwrap();
        let mut expr = special_form(
            "mul",
            vec![d, Expression::Constant(decimal_parameter("1.25"))],
        );
        install_parameter(&mut expr, &[1], "1.25");
        plan_for_execution(std::slice::from_mut(&mut expr), &Context).unwrap();
        let mut planned = expr.clone();
        let mut slots = ParameterSlots::default();
        let bound = attach_planned(
            std::slice::from_mut(&mut planned),
            input,
            &mut false,
            None,
            &mut slots,
        )
        .unwrap_or_else(|refusal| panic!("the parameter operand binds: {refusal:?}"));
        assert!(!slots.is_empty());
        let program = CompiledExpressions::from_bound(&bound, input).unwrap();
        let values = slots.values(&[std::slice::from_ref(&expr)]).unwrap();
        let row = [decimal_slot(&Decimal::from_signed_literal("1.50"), 10, 2).unwrap()];
        let output = program
            .execute_row_with_bindings(
                &row,
                RuntimeBindings {
                    parameters: &values,
                    correlated: &[],
                },
                0,
                None,
            )
            .unwrap();
        assert_eq!(output, [decimal_scalar(&output[0], "18750", 4)]);

        // The call was bound for a value that is not NULL.
        let Expression::ScalarFunction(function) = &mut expr else {
            panic!("expected a call");
        };
        let Expression::Constant(parameter) = &mut function.args[1] else {
            panic!("expected the parameter");
        };
        parameter.replace_cached_value(Datum::Null);
        assert!(slots.values(&[std::slice::from_ref(&expr)]).is_err());
    }

    /// `SELECT ?` with the plan cached for 1.25 and executed with 1.5: Go
    /// outputs `1.5` in a column described as DECIMAL scale 2. The
    /// executor's copy has detached the marker, and the parameter binds at
    /// its own type as it does below a call; the output keeps the
    /// declaration.
    #[test]
    fn a_narrower_decimal_parameter_at_a_root_keeps_its_own_scale() {
        let mut parameter = decimal_parameter("1.25");
        let declared = parameter.ret_type.clone().unwrap();
        for (value, coefficient, scale) in [("1.25", "125", 2), ("1.5", "15", 1)] {
            parameter.replace_cached_value(Datum::new_decimal(Decimal::from_signed_literal(value)));
            let mut root = Expression::Constant(parameter.clone());
            root.detach_parameter_markers();
            let input = LogicalSchema::new(&[]).unwrap();
            let bound = attach(std::slice::from_mut(&mut root), input, &mut false).unwrap();
            assert!(
                compatible_output(0, &root, &bound[0], &declared).is_ok(),
                "{value}"
            );
            let program = CompiledExpressions::from_bound(&bound, input).unwrap();
            assert_eq!(
                program.execute_row(&[]).unwrap(),
                [Scalar::Decimal {
                    coefficient: coefficient.parse().unwrap(),
                    scale,
                }],
                "{value}"
            );
        }
    }

    /// A call whose builder would pick another signature, or another type,
    /// for this execution than the cached plan's (#refine:#172; Go 455ad14a
    /// in tidb-session `prepared_calls_keep_their_cached_signature_as_go_does`).
    /// `FLOOR(d * ?)` cached for a product wider than BIGINT is
    /// `FloorDecToDec`; for 1.5 the product binds at its own scale 3, where
    /// the floor's builder would pick `FloorDecToInt`. `UNIX_TIMESTAMP(?)`
    /// cached for a string with one fraction digit is `UnixTimestampDec`
    /// with one: its builder read the fraction from the value (Go
    /// `getExpressionFsp`), and the string reaches it as a folded cast to
    /// DATETIME that keeps the parameter. TiForth binds neither function:
    /// each keeps the catalog's refusal the cached plan made (the catalog
    /// decides first by the signature, [`deferred`]) and runs natively with
    /// Go's result; its execution plans and binds nothing for it, and is
    /// neither refused for an operand nor failed.
    #[test]
    fn a_call_tiforth_does_not_bind_keeps_its_catalog_refusal_for_an_execution() {
        let unavailable = |planned: &PlannedCall, signature: &str| match planned {
            Err(PlanRefusal::Catalog(call)) => {
                assert_eq!(call.signature(), signature);
                assert!(call.cause().is_none(), "{call:?}");
            }
            other => panic!("{signature}: {other:?}"),
        };
        let (d, _) = decimal_column();
        let product = special_form(
            "mul",
            vec![
                d,
                Expression::Constant(decimal_parameter("1234567890123456.78")),
            ],
        );
        let mut floor = special_form("floor", vec![product]);
        let Expression::ScalarFunction(function) = &floor else {
            panic!("expected floor");
        };
        assert_eq!(function.pb_code(), ScalarFuncSig::FloorDecToDec);
        let declared = floor.static_type().unwrap().clone();
        unavailable(plan_of(&floor), "floordectodec");
        install_parameter(&mut floor, &[0, 1], "1.5");
        let bound = bindings_during("floor(", "1.5", || {
            plan_for_execution(std::slice::from_mut(&mut floor), &Context).unwrap()
        });
        assert_eq!(bound, 0);
        assert!(!planned_for_execution(&floor));
        let Expression::ScalarFunction(function) = &floor else {
            unreachable!()
        };
        let product_type = match plan_of(&function.args[0]) {
            Ok(planned) => planned.execution_type.clone().unwrap(),
            Err(refusal) => panic!("product: {refusal:?}"),
        };
        assert_eq!(product_type.decimal(), 3);
        assert_eq!(
            execution_result(function, &declared, &[Cow::Owned(product_type)], &Context),
            Err(Unbuilt::Signature)
        );
        assert_eq!(function.pb_code(), ScalarFuncSig::FloorDecToDec);
        unavailable(plan_of(&floor), "floordectodec");

        // UNIX_TIMESTAMP's builder evaluates its argument (Go
        // `getExpressionFsp`), so the statement serves the parameter.
        struct Parameter(Datum);
        impl tidb_exprctx::Columns for Parameter {
            fn get(&self, _: &[String]) -> Option<Datum> {
                None
            }
            fn param_value(&self, order: usize) -> Result<Datum, crate::EvalError> {
                assert_eq!(order, 0);
                Ok(self.0.clone())
            }
        }
        let text = |text: &str| Datum::new_string_datum(text.as_bytes().to_vec());
        let cached = text("2024-01-01 00:00:00.5");
        let mut parameter = Constant::new(
            cached.clone(),
            tidb_datatype::infer_param_type_from_datum(&cached),
        );
        parameter.param_marker = Some(crate::constant::ParamMarker { order: 0 });
        let mut unix = crate::new_function::new_function_base(
            &Parameter(cached),
            "unix_timestamp",
            FieldType::new(FieldTypeCode::Unspecified),
            vec![Expression::Constant(parameter)],
        )
        .unwrap();
        plan_unplanned(std::slice::from_mut(&mut unix));
        let declared = unix.static_type().unwrap().clone();
        let Expression::ScalarFunction(function) = &mut unix else {
            panic!("expected unix_timestamp: {unix:?}");
        };
        assert_eq!(function.pb_code(), ScalarFuncSig::UnixTimestampDec);
        assert_eq!(declared.decimal(), 1);
        unavailable(function.tiforth_call.as_ref().unwrap(), "unixtimestampdec");
        // The argument is the folded `CAST(? AS DATETIME)`.
        let parameter = match &mut function.args[0] {
            Expression::Constant(Constant {
                deferred_expr: Some(cast),
                ..
            }) => match &mut **cast {
                Expression::ScalarFunction(cast) => match &mut cast.args[0] {
                    Expression::Constant(parameter) if parameter.param_marker.is_some() => {
                        parameter
                    }
                    other => panic!("expected the parameter: {other:?}"),
                },
                other => panic!("expected the cast: {other:?}"),
            },
            other => panic!("expected the folded cast: {other:?}"),
        };
        let value = text("2024-01-01 00:00:00.25");
        parameter.replace_cached_value(value.clone());
        let bound = bindings_during("unix_timestamp(", "", || {
            plan_for_execution(std::slice::from_mut(&mut unix), &Parameter(value)).unwrap()
        });
        assert_eq!(bound, 0);
        let Expression::ScalarFunction(function) = &unix else {
            unreachable!()
        };
        assert_eq!(function.pb_code(), ScalarFuncSig::UnixTimestampDec);
        assert!(!planned_for_execution(&unix));
        unavailable(plan_of(&unix), "unixtimestampdec");
    }

    /// Catalog first (#refine:#172): the cached plan asks the catalog about
    /// a call over a parameter by its signature alone. `d + ?` over DECIMALs
    /// is `PlusDecimal`, which TiForth does not bind: the cached plan refuses
    /// it with the catalog's refusal binding would give, and no execution
    /// plans or binds it. `d * ?` is `MultiplyDecimal`, which it binds: the
    /// cached plan defers it to its executions.
    #[test]
    fn a_call_the_catalog_does_not_bind_is_refused_when_cached() {
        let (d, _) = decimal_column();
        let mut plus = special_form(
            "plus",
            vec![d.clone(), Expression::Constant(decimal_parameter("1.25"))],
        );
        let Expression::ScalarFunction(function) = &plus else {
            panic!("expected plus");
        };
        assert_eq!(function.pb_code(), ScalarFuncSig::PlusDecimal);
        let refused = |planned: &PlannedCall| match planned {
            Err(PlanRefusal::Catalog(call)) => {
                assert_eq!(call.signature(), "plusdecimal");
                assert!(call.cause().is_none(), "{call:?}");
            }
            other => panic!("{other:?}"),
        };
        refused(plan_of(&plus));
        install_parameter(&mut plus, &[1], "1.5");
        let bound = bindings_during("plus(", "1.5", || {
            plan_for_execution(std::slice::from_mut(&mut plus), &Context).unwrap()
        });
        assert_eq!(bound, 0);
        assert!(!planned_for_execution(&plus));
        refused(plan_of(&plus));
        let mul = special_form(
            "mul",
            vec![d, Expression::Constant(decimal_parameter("1.25"))],
        );
        assert!(matches!(
            plan_of(&mul),
            Err(PlanRefusal::Host(PlanRule::Operand))
        ));
    }

    /// `d / ?`: a division's scale is its dividend's and the session's
    /// increment, so a narrower divisor binds at its own type and the
    /// quotient keeps the cached scale (Go `1.000000` for 1.5). Its width
    /// follows the divisor's scale, as Go's builder gives it (the dividend's
    /// width, the divisor's scale and the increment), one digit less here.
    #[test]
    fn a_narrower_decimal_divisor_keeps_the_quotient_scale() {
        let (d, _) = decimal_column();
        let mut expr = special_form(
            "div",
            vec![d, Expression::Constant(decimal_parameter("1.25"))],
        );
        let Expression::ScalarFunction(function) = &expr else {
            panic!("expected div");
        };
        assert_eq!(function.pb_code(), ScalarFuncSig::DivideDecimal);
        install_parameter(&mut expr, &[1], "1.5");
        plan_for_execution(std::slice::from_mut(&mut expr), &Context).unwrap();
        let planned = match plan_of(&expr) {
            Ok(planned) => planned,
            Err(refusal) => panic!("{refusal:?}"),
        };
        let cached = expr.static_type().unwrap();
        let quotient = planned.execution_type.as_ref().unwrap();
        assert_eq!(
            (quotient.flen(), quotient.decimal()),
            (cached.flen() - 1, cached.decimal())
        );
        let mut copy = expr.clone();
        copy.detach_parameter_markers();
        for divisor in [argument_constant(&expr, 1), argument_constant(&copy, 1)] {
            assert_eq!(
                parameter_type(divisor).as_ref().map(FieldType::decimal),
                Some(1)
            );
        }
        let (_, fields) = decimal_column();
        let input = LogicalSchema::new(&fields).unwrap();
        let bound = attach(std::slice::from_mut(&mut copy), input, &mut false).unwrap();
        let declared = expr.static_type().unwrap().clone();
        assert!(compatible_output(0, &copy, &bound[0], &declared).is_ok());
    }

    /// A constant that is not a parameter binds at its declared type, at a
    /// root and below a call, whatever scale its value has: Go pads a
    /// DECIMAL constant to its type (`adjustDecimal`), so
    /// `SELECT CAST(1.5 AS DECIMAL(10,2))` gives `1.50` (#refine:#172). So
    /// does a deferred constant once the executor's copy detached it, as
    /// `CAST(? AS DECIMAL(10,2))` folds to.
    #[test]
    fn a_constant_that_is_no_parameter_keeps_its_declared_type() {
        let mut ty = FieldType::new(FieldTypeCode::NewDecimal);
        ty.set_flen(10);
        ty.set_decimal(2);
        let narrow = Datum::new_decimal(Decimal::from_signed_literal("1.5"));
        let literal = Constant::new(narrow.clone(), ty.clone());
        let mut deferred = Constant::new(narrow, ty.clone());
        deferred.deferred_expr = Some(Box::new(Expression::Constant(decimal_parameter("1.5"))));
        for constant in [literal, deferred] {
            let mut root = Expression::Constant(constant);
            root.detach_parameter_markers();
            let Expression::Constant(c) = &root else {
                unreachable!()
            };
            assert_eq!(parameter_type(c), None);
            let input = LogicalSchema::new(&[]).unwrap();
            let bound = attach(std::slice::from_mut(&mut root), input, &mut false).unwrap();
            assert!(compatible_output(0, &root, &bound[0], &ty).is_ok());
            let program = CompiledExpressions::from_bound(&bound, input).unwrap();
            assert_eq!(
                program.execute_row(&[]).unwrap(),
                [Scalar::Decimal {
                    coefficient: "150".parse().unwrap(),
                    scale: 2,
                }]
            );
        }
    }

    /// A folded deferred division keeps more digits than its DECIMAL scale
    /// declares: no runtime input holds that value, so the binding refuses
    /// it, and an execution whose value fits, here NULL, does not share the
    /// binding.
    #[test]
    fn a_deferred_value_its_type_cannot_hold_binds_no_input() {
        let mut deferred = decimal_constant("0.625", 6, 2);
        deferred.deferred_expr = Some(Box::new(Expression::Constant(decimal_parameter("1.25"))));
        let bind = |constant: &Constant| {
            attach_planned(
                &mut [Expression::Constant(constant.clone())],
                LogicalSchema::new(&[]).unwrap(),
                &mut false,
                None,
                &mut ParameterSlots::default(),
            )
            .map(drop)
        };
        let types = |constant: &Constant| {
            let mut types = Vec::new();
            parameter_types(&[Expression::Constant(constant.clone())], &mut types);
            types
        };
        assert!(matches!(
            bind(&deferred),
            Err(Refusal::LiteralValue(_, LiteralRule::ScaleExceedsDeclared))
        ));
        assert_eq!(types(&deferred), [(-1, None, true)]);
        deferred.replace_cached_value(Datum::Null);
        bind(&deferred).unwrap();
        let sql_type = deferred.ret_type.as_ref().and_then(field_type).unwrap();
        assert_eq!(
            types(&deferred),
            [(
                -1,
                Some(ResultType {
                    sql_type,
                    nullable: true
                }),
                true
            )]
        );
    }

    /// `d * (? + 1)` with the plan cached for 1.25 and executed with 1.5
    /// (#refine:#172). `? + 1` has no TiForth signature (PlusDecimal,
    /// refusal inventory R-ADD): the cached plan refuses it with the
    /// catalog's refusal, and it runs natively in every execution, which
    /// plans and binds nothing for it. The multiplication is bound when the
    /// plan is cached, over the addition's declared type, which the native
    /// column carries; each execution plans it again for its overflow text
    /// and reuses that binding. Go computes `? + 1` with the value's own
    /// scale (`3.750`); the TiForth route reaches Go once #refine:#205 gives
    /// PlusDecimal a signature, whose plan for the execution then types this
    /// operand.
    #[test]
    fn a_call_over_a_refused_call_keeps_its_declared_operand_type() {
        let (d, _) = decimal_column();
        let mut expr = special_form(
            "mul",
            vec![
                d,
                special_form(
                    "plus",
                    vec![
                        Expression::Constant(decimal_parameter("1.25")),
                        Expression::Constant(decimal_constant("1", 1, 0)),
                    ],
                ),
            ],
        );
        let Expression::ScalarFunction(function) = &expr else {
            panic!("expected mul");
        };
        assert_eq!(function.pb_code(), ScalarFuncSig::MultiplyDecimal);
        let refused = |planned: &PlannedCall| match planned {
            Err(PlanRefusal::Catalog(call)) => assert_eq!(call.signature(), "plusdecimal"),
            other => panic!("{other:?}"),
        };
        refused(plan_of(&function.args[1]));
        assert!(plan_of(&expr).is_ok());
        for value in ["1.25", "1.5"] {
            install_parameter(&mut expr, &[1, 0], value);
            let bound = bindings_during("", "", || {
                plan_for_execution(std::slice::from_mut(&mut expr), &Context).unwrap()
            });
            assert_eq!(bound, 0, "{value}: {:?}", execution_plans());
            let Expression::ScalarFunction(function) = &expr else {
                panic!("expected mul");
            };
            let plus = &function.args[1];
            assert!(planned_for_execution(&expr), "{value}");
            assert!(!planned_for_execution(plus), "{value}");
            refused(plan_of(plus));
            match plan_of(&expr) {
                Ok(planned) => assert_eq!(planned.execution_type, None, "{value}"),
                Err(refusal) => panic!("{value}: {refusal:?}"),
            }
        }
    }

    /// As `SELECT SUM(v) + ?` executes: the DECIMAL column's call over an
    /// integer parameter, folded into a constant that defers to it, is
    /// PlusDecimal, which the catalog does not bind (refusal inventory: to
    /// be removed). The cached plan refuses it with the catalog's refusal,
    /// not for the operand, and the execution keeps that refusal without
    /// planning or binding it.
    #[test]
    fn a_decimal_parameter_call_the_catalog_refuses_is_refused_when_cached() {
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
        let refused = |planned: &PlannedCall| match planned {
            Err(PlanRefusal::Catalog(call)) => assert_eq!(call.signature(), "plusdecimal"),
            other => panic!("{other:?}"),
        };
        refused(plan_of(&expr));
        let bound = bindings_during("", "", || {
            plan_for_execution(std::slice::from_mut(&mut expr), &Context).unwrap()
        });
        assert_eq!(bound, 0);
        assert!(!planned_for_execution(&expr));
        refused(plan_of(&expr));
        let mut copy = expr.clone();
        copy.detach_parameter_markers();
        check_built_plans(std::slice::from_ref(&copy));
    }

    /// An execution whose plan was not planned for it binds the cached
    /// refusal of a call over a marker: the check fails it, so every path
    /// that executes a cached or prepared plan must plan it first.
    #[test]
    #[should_panic(expected = "changed after it was built")]
    fn a_call_over_a_marker_not_planned_for_its_execution_fails_the_check() {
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
        assert!(matches!(
            plan_of(&expr),
            Err(PlanRefusal::Host(PlanRule::Operand))
        ));
        expr.detach_parameter_markers();
        check_built_plans(std::slice::from_ref(&expr));
    }

    /// A call that declares no result type is refused for its declaration,
    /// whatever its operands are.
    #[test]
    fn a_call_without_a_declared_result_is_refused_for_its_declaration() {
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
            report: &mut |row, level, reported: tiforth_types::statement::RenderedCondition<'_>| {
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
        let fields = special_form_input();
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
        let int = |value: i64| {
            Expression::Constant(Constant::new(Datum::Int(value), FieldType::new(LongLong)))
        };
        // Rust TiDB declares every CASE nullable; with an ELSE over constant
        // branches TiForth infers NOT NULL. The output keeps the declaration.
        let condition = special_form_column(1, 0, LongLong, false);
        let mut expr = special_form("case", vec![condition, int(7), int(9)]);
        let declared = expr.static_type().unwrap().clone();
        assert!(nullable(&declared));
        let planned = planned_call(&expr);
        assert!(!planned.result_type().nullable);
        assert_eq!(logical_type(&expr), Some(planned.result_type()));
        let fields = special_form_input();
        let input = LogicalSchema::new(&fields).unwrap();
        let bound = attach(std::slice::from_mut(&mut expr), input, &mut false).unwrap();
        assert!(!bound[0].result_type().nullable);
        assert!(compatible_output(0, &expr, &bound[0], &declared).is_ok());
        // The reverse, a NOT NULL declaration over a nullable result, binds
        // too: every input is nullable, so TiForth can infer a nullable
        // result under a NOT NULL plan column (`compatible_field` does not
        // compare nullability). The route declares the plan's NOT NULL, and
        // a NULL that reaches the host in that column is rejected at the
        // host-receipt boundary (TiForth docs/requirements.md,
        // "Declared NOT NULL at the host-receipt boundary").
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
        let bound = attach(std::slice::from_mut(&mut ifnull), input, &mut false).unwrap();
        assert!(compatible_output(0, &ifnull, &bound[0], &not_null).is_ok());
        let Expression::ScalarFunction(function) = &mut ifnull else {
            unreachable!()
        };
        function
            .ret_type
            .as_mut()
            .unwrap()
            .add_flags(FieldTypeFlags::NOT_NULL);
        // Planned so, it binds the same nullable result.
        assert!(plan_call(function).unwrap().result_type().nullable);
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
