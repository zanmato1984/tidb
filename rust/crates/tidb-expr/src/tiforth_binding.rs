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
use tidb_datatype::{Datum, Decimal, FieldType, FieldTypeCode, FieldTypeFlags};
use tidb_proto::tipb::ScalarFuncSig;
use tiforth_collation::{Collation, CollationMode, charset::Charset};
use tiforth_expression::{BoundExpression, RuntimeInputKind};
use tiforth_functions::scalar::{
    BindingRequest, BoundCall, CallOptions, FunctionRegistry, FunctionRequirements, RegistryError,
    ResultType, Scalar, SessionCapabilities, UnsupportedCall,
};
use tiforth_types::{
    LogicalSchema, SqlKind, SqlType,
    mysql::{FieldMetadata, FieldPurpose, WireFieldType},
};

fn semantics(name: &str) -> Option<tiforth_types::ByteSemantics> {
    let collation = tidb_charset::Collation::from_name(name)?;
    let mode = if tidb_charset::charset::new_collation_enabled() {
        CollationMode::New
    } else {
        CollationMode::Legacy
    };
    Collation::semantics(collation.id().try_into().ok()?, mode)
}

/// TiDB's field declaration in the form every host passes to the shared
/// mapping. A width or scale outside `i32` is malformed and stays native.
pub fn wire_field(ty: &FieldType) -> WireFieldType {
    let narrow = |value: i64| i32::try_from(value).unwrap_or(i32::MIN);
    WireFieldType {
        code: i32::from(ty.code().mysql_type()),
        flags: ty.flags(),
        flen: narrow(ty.flen()),
        decimal: narrow(ty.decimal()),
        elems: ty.elems().len(),
        array: ty.is_array(),
    }
}

/// Apply the shared wire field rules to a declaration this host can carry.
/// The host contributes its collation and its reader capabilities only.
pub fn field_metadata(ty: &FieldType, purpose: FieldPurpose) -> Option<FieldMetadata> {
    use FieldTypeCode::*;
    let bytes = match ty.code() {
        // The SQL reader and literal binding convert these codes.
        Tiny | Short | Long | Int24 | LongLong | Float | Double | Date | Datetime | Timestamp
        | Duration | Year | Bit | NewDecimal | Json | VectorFloat32 => None,
        // Numeric ENUM/SET views have a different Arrow layout from the
        // reader's packed name/value cells. Leave those host-selected views native.
        Enum | Set if ty.has_flag(FieldTypeFlags::ENUM_SET_AS_INT) => return None,
        Varchar | VarString | String | TinyBlob | Blob | MediumBlob | LongBlob | Enum | Set => {
            Some(semantics(ty.collation_name())?)
        }
        _ => return None,
    };
    wire_field(ty).field_metadata(bytes, purpose).ok()
}

/// The SQL type of a stored column or an already materialized value.
pub fn field_type(ty: &FieldType) -> Option<SqlType> {
    field_metadata(ty, FieldPurpose::InputColumn)?.sql_type().ok()
}

/// The SQL type of a conversion target or an expression result, whose values
/// TiForth would produce.
pub fn result_type(ty: &FieldType) -> Option<SqlType> {
    field_metadata(ty, FieldPurpose::Result)?.sql_type().ok()
}

/// The declared display width, or `None` when it is unspecified.
fn field_width(ty: &FieldType, purpose: FieldPurpose) -> Option<Option<u32>> {
    Some(field_metadata(ty, purpose)?.length)
}

/// Preserve the host field's NOT NULL assertion.
pub fn nullable(ty: &FieldType) -> bool {
    wire_field(ty).declared_nullable()
}

fn column_type(column: &Column) -> Result<ResultType, Refusal> {
    let ty = column.ret_type.as_ref().ok_or(Refusal::FieldType(Site::UNLOCATED))?;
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
    pub const UNLOCATED: Self = Self { path: ExprPath(Vec::new()), node: None };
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
    /// A result or argument field type is missing.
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
    /// The arithmetic diagnostic text could not be produced.
    Diagnostic,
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
        if let Some(text) = node.and_then(|node| {
            crate::scalar_function::string_with_ctx(node, &crate::NoColumns)
        }) {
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
        write!(f, " path={} node={:?}", site.path, site.node.as_deref().unwrap_or("?"))?;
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

pub(crate) type PlannedCall = Result<Arc<BoundCall>, PlanRefusal>;

/// Offer the overload chosen by the host. The host supplies its semantic
/// options, while the shared catalog decides whether the call can execute.
pub(crate) fn plan_call(call: &crate::scalar_function::ScalarFunction) -> PlannedCall {
    use PlanRule::{Arity, CallOption, Declaration, Diagnostic, Operand};
    let native = call.ret_type.as_ref().ok_or(Declaration)?;
    let args = &call.args;
    let arg_type = |index: usize| {
        args.get(index)
            .and_then(Expression::static_type)
            .ok_or(Declaration)
    };
    let result = || result_type(native).ok_or(CallOption);
    use ScalarFuncSig as Sig;
    let code = call.pb_code();
    let options = match code {
        Sig::Unspecified => return Err(PlanRule::Unspecified.into()),
        // Go castRealAsString formats a FLOAT argument as float32 and a DOUBLE
        // argument as float64. TiForth binds castrealasstring only to
        // CastDoubleAsBytes, so a FLOAT argument would fail to bind and
        // surface as SQL error 1235. Choose the native path before delegating.
        // See docs/mysql-field-mapping.md#input-real-and-decimal-attributes.
        Sig::CastRealAsString if arg_type(0)?.code() == FieldTypeCode::Float => {
            return Err(PlanRule::FloatAsString.into());
        }
        Sig::Locate2Args | Sig::Locate3Args | Sig::Locate2ArgsUtf8 | Sig::Locate3ArgsUtf8 => {
            CallOptions::Collation(
                semantics(call.collation.charset_and_collation().1).ok_or(CallOption)?,
            )
        }
        Sig::EqString | Sig::NullEqString | Sig::NeString | Sig::LtString | Sig::LeString
        | Sig::GtString | Sig::GeString
            if args.iter().any(|arg| arg.static_type().is_some_and(|ty|
                matches!(ty.code(), FieldTypeCode::Enum | FieldTypeCode::Set))) =>
        {
            CallOptions::Collation(
                semantics(call.collation.charset_and_collation().1).ok_or(CallOption)?,
            )
        }
        Sig::CastIntAsString
        | Sig::CastRealAsString
        | Sig::CastTimeAsString
        | Sig::CastStringAsString => {
            let source = arg_type(0)?;
            let target_width = field_width(native, FieldPurpose::Result).ok_or(CallOption)?;
            CallOptions::BytesCast {
                result: result()?,
                source_width: field_width(source, FieldPurpose::InputColumn).ok_or(CallOption)?,
                target_width,
                // Mirrors the bound TypeString binary padding in native
                // cast_with_string_type. Other string targets can truncate.
                pad_to_width: native.code() == FieldTypeCode::String
                    && native.is_binary_string()
                    && target_width.is_some_and(|width| width > 0),
            }
        }
        Sig::FromBinary | Sig::ToBinary => {
            // Wire operations can compare the result using a collation from a
            // different charset. The native conversion binds its storage codec
            // to the decoded result or the encoded argument, respectively.
            let storage = if code == Sig::FromBinary {
                native
            } else {
                arg_type(0)?
            };
            CallOptions::CharsetConversion {
                result: result()?,
                storage_charset_id: Charset::from_name(storage.charset_name())
                    .ok_or(CallOption)?
                    .id(),
                invalid_as_warning: call.cannot_convert_string_as_warning(),
            }
        }
        Sig::PlusInt | Sig::MultiplyInt | Sig::MultiplyIntUnsigned => {
            if args.len() != 2 {
                return Err(Arity.into());
            }
            CallOptions::IntegerArithmetic {
                unsigned_arguments: [arg_type(0)?.is_unsigned(), arg_type(1)?.is_unsigned()],
            }
        }
        Sig::Hour | Sig::Month => CallOptions::TemporalOperandErrorsPropagate,
        Sig::Sign => CallOptions::SignNaNAsZero,
        Sig::JsonUnquoteSig => CallOptions::BytesResult(result()?),
        Sig::CastIntAsInt | Sig::CastStringAsInt
            if !call.cast_in_union()
                && matches!(args.first(), Some(Expression::Constant(c)) if matches!(c.value, Datum::BinaryLiteral(_))) =>
        {
            CallOptions::BinaryLiteralInteger { result: result()? }
        }
        Sig::CastIntAsInt | Sig::CastStringAsInt | Sig::CastRealAsInt | Sig::CastDecimalAsInt => CallOptions::IntegerCast {
            result: result()?,
            in_union: call.cast_in_union(),
        },
        // CASE WHEN, IF, IFNULL and COALESCE take the result type the planner
        // chose for all branches. TiForth binds them by ID, converts their
        // conditions to Boolean, supplies CASE's missing ELSE and infers the
        // result's nullability, which may be narrower than the declaration.
        Sig::IfInt | Sig::IfReal | Sig::IfDecimal | Sig::IfString | Sig::IfTime
        | Sig::IfDuration | Sig::IfJson | Sig::CaseWhenInt | Sig::CaseWhenReal
        | Sig::CaseWhenDecimal | Sig::CaseWhenString | Sig::CaseWhenTime
        | Sig::CaseWhenDuration | Sig::CaseWhenJson | Sig::IfNullInt | Sig::IfNullReal
        | Sig::IfNullDecimal | Sig::IfNullString | Sig::IfNullTime | Sig::IfNullDuration
        | Sig::IfNullJson | Sig::CoalesceInt | Sig::CoalesceReal | Sig::CoalesceDecimal
        | Sig::CoalesceString | Sig::CoalesceTime | Sig::CoalesceDuration
        | Sig::CoalesceJson => CallOptions::ArmResult(result()?),
        _ => CallOptions::None,
    };
    let operands = args.iter().map(logical_type).collect::<Option<Vec<_>>>().ok_or(Operand)?;
    let request = BindingRequest {
        resolved_name: code.as_str_name(),
        arguments: &operands,
        result: None,
        options,
        host_declaration: None,
    };
    let bound = FUNCTIONS
        .read()
        .unwrap()
        .bind(request, SessionCapabilities::default())
        .map_err(|error| {
            PlanRefusal::Catalog(Arc::new(match error {
                RegistryError::Standard(error) => error,
                _ => UnsupportedCall::unavailable(code.as_str_name()),
            }))
        })?;
    if !compatible_field(bound.result_type(), result_type(native), native) {
        return Err(PlanRule::Result.into());
    }
    let symbol = match code {
        Sig::PlusInt => Some("+"),
        Sig::MultiplyInt | Sig::MultiplyIntUnsigned => Some("*"),
        _ => None,
    };
    let bound = if let Some(symbol) = symbol {
        use crate::scalar_function::string_with_ctx;
        let left = string_with_ctx(&args[0], &crate::NoColumns).ok_or(Diagnostic)?;
        let right = string_with_ctx(&args[1], &crate::NoColumns).ok_or(Diagnostic)?;
        bound
            .with_arithmetic_diagnostic_expression(Arc::from(format!("({left} {symbol} {right})")))
            .map_err(|_| Diagnostic)?
    } else {
        bound
    };
    Ok(Arc::new(bound))
}

static FUNCTIONS: LazyLock<RwLock<FunctionRegistry>> =
    LazyLock::new(|| RwLock::new(FunctionRegistry::new()));

/// Install the native overloads into the SQL planner's registry.
pub fn install_functions(install: impl FnOnce(&mut FunctionRegistry)) {
    install(&mut FUNCTIONS.write().unwrap());
}

/// Find the first catalog refusal in a row-bound Projection. Native scalars
/// bind through the Projection registry and do not use their planned call.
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
    use Refusal::{LiteralValue, DeferredConstant, FieldType as Field, LiteralType};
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
        (Datum::Null, SqlKind::Float32 | SqlKind::Date | SqlKind::Timestamp { .. }
                    | SqlKind::Duration { .. } | SqlKind::VectorFloat32 { .. }
                    | SqlKind::Decimal { .. }) => Scalar::TypedNull(ty),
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

fn compatible_field(result: ResultType, declared: Option<SqlType>, field: &FieldType) -> bool {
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
        && (!result.nullable || nullable(field))
}

fn slot(column: &Column, schema: LogicalSchema<'_>) -> Result<usize, Refusal> {
    let refuse = |rule| Refusal::ColumnSlot(Site::UNLOCATED, rule);
    let index = usize::try_from(column.index).map_err(|_| refuse(SlotRule::Index))?;
    let field = schema.fields().get(index).ok_or(refuse(SlotRule::Index))?;
    let ty = column_type(column)?;
    if column.virtual_expr.is_some() {
        return Err(refuse(SlotRule::Virtual));
    }
    if u64::try_from(column.unique_id).ok() != Some(field.id) {
        return Err(refuse(SlotRule::Identity));
    }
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
    Literal(*const Constant),
    Call(*const BoundCall, Vec<usize>),
    Native(*const crate::scalar_function::ScalarFunction, Vec<usize>),
}

#[derive(Default)]
struct Attachments<'a> {
    nodes: HashMap<PhysicalNode, (usize, BoundExpression)>,
    /// The root index and argument indices of the node being attached.
    path: Vec<usize>,
    registry: Option<&'a FunctionRegistry>,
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
                let (index, result) = self.correlated.as_deref_mut()
                    .ok_or(Refusal::ExpressionVariant(HERE))?.slot(column)?;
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
                    self.intern(PhysicalNode::Call(Arc::as_ptr(planned), ids), || {
                        BoundExpression::from_bound_call(planned.as_ref().clone(), args)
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
        expressions
            .iter_mut()
            .enumerate()
            .map(|(index, expr)| {
                self.path = vec![index];
                self.attach(expr, input, moved_bytes).map(|(_, bound)| bound)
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
    registry: &FunctionRegistry,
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
        .bind(
            BindingRequest {
                resolved_name: kind.name(),
                arguments: &arguments,
                result: Some(result),
                options: CallOptions::None,
                host_declaration: Some(function),
            },
            capabilities,
        )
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
    let registry = FUNCTIONS.read().unwrap();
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
    use tidb_datatype::Datum;
    use tiforth_expression::{CompiledExpressions, RuntimeBindings, compat::SynchronousEvaluation};
    use tiforth_functions::scalar::{Scalar, ScalarFunction};
    use tiforth_types::LogicalField;

    struct Context;
    impl tidb_exprctx::Columns for Context {
        fn get(&self, _: &[String]) -> Option<Datum> {
            None
        }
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
        new_function(
            &Context,
            "lt",
            FieldType::new(FieldTypeCode::Unspecified),
            args.into(),
        )
        .unwrap()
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
        assert!(matches!(&correlated.snapshot().unwrap()[..], [Scalar::F32(value)] if *value == 1.25));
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
                assert!(
                    bound
                        .argument_types()
                        .iter()
                        .map(|t| t.nullable)
                        .eq([left, right])
                );
                assert_eq!(logical_type(&expr), Some(bound.result_type()));
                assert_eq!(bound.result_type().sql_type.kind, SqlKind::Boolean);
                // Native LT declares a nullable result even for two NOT NULL operands.
                let native = function.ret_type.as_ref().expect("missing native LT return type");
                assert!(nullable(native));
                assert_eq!(bound.result_type().nullable, nullable(native));
            }
        }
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
        let refusal = attach(
            &mut [expr],
            LogicalSchema::new(&changed).unwrap(),
            &mut moved,
        )
        .unwrap_err();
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
            Ok(Scalar::Decimal { coefficient: "32500".parse().unwrap(), scale: 4 })
        );
        assert_eq!(
            slot("-3.25", 3, 2),
            Ok(Scalar::Decimal { coefficient: "-325".parse().unwrap(), scale: 2 })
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
        new_function(&Context, name, FieldType::new(FieldTypeCode::Unspecified), args).unwrap()
    }

    fn planned_call(expr: &Expression) -> &BoundCall {
        let Expression::ScalarFunction(function) = expr else {
            panic!("expected a call")
        };
        match function.tiforth_call.as_ref().expect("missing planned binding") {
            Ok(bound) => bound.as_ref(),
            Err(PlanRefusal::Catalog(error)) => panic!("catalog refused: {error}"),
            Err(PlanRefusal::Host(rule)) => panic!("host declined: {rule:?}"),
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
            special_form("if", vec![column(1, LongLong), column(2, LongLong), column(3, LongLong)]),
            // CASE without ELSE over DOUBLE, with a DOUBLE condition.
            special_form("case", vec![column(4, Double), column(4, Double)]),
            special_form("ifnull", vec![column(2, LongLong), int(7)]),
            special_form("coalesce", vec![column(2, LongLong), column(3, LongLong), int(9)]),
        ];
        let names: Vec<_> = roots
            .iter()
            .map(|expr| {
                let Expression::ScalarFunction(function) = expr else { unreachable!() };
                function.pb_code()
            })
            .collect();
        assert_eq!(
            names,
            [ScalarFuncSig::IfInt, ScalarFuncSig::CaseWhenReal, ScalarFuncSig::IfNullInt,
             ScalarFuncSig::CoalesceInt]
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
        let row = |c, a, b, d| program.execute_row(&[Scalar::I64(c), Scalar::I64(a), Scalar::I64(b), Scalar::F64(d)]).unwrap();
        assert_eq!(
            row(Some(2), Some(5), Some(6), Some(0.5)),
            [Scalar::I64(Some(5)), Scalar::F64(Some(0.5)), Scalar::I64(Some(5)), Scalar::I64(Some(5))]
        );
        // A FALSE or NULL condition takes the other branch; CASE without ELSE is NULL.
        assert_eq!(
            row(None, None, Some(6), Some(0.0)),
            [Scalar::I64(Some(6)), Scalar::F64(None), Scalar::I64(Some(7)), Scalar::I64(Some(6))]
        );
        assert_eq!(
            row(Some(0), None, None, None),
            [Scalar::I64(None), Scalar::F64(None), Scalar::I64(Some(7)), Scalar::I64(Some(9))]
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
        assert!(matches!(function.tiforth_call, Some(Err(PlanRefusal::Catalog(_)))));
        Expression::ScalarFunction(function)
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
                attach_projection(&mut roots, input, &mut moved, SessionCapabilities::default())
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

        let mut rows = Chunk::new_chunk_with_capacity(&[signed], 2);
        rows.append_int64(0, 1);
        rows.append_int64(0, 0);
        assert_eq!(expr.eval(&Context, rows.get_row(0)).unwrap(), Datum::Int(-7));
        assert_eq!(expr.eval(&Context, rows.get_row(1)).unwrap(), Datum::Int(11));
    }

    #[test]
    fn special_forms_evaluate_only_the_selected_branch() {
        use FieldTypeCode::LongLong;
        let column = |id: i64| special_form_column(id, id - 1, LongLong, true);
        let sum = special_form("plus", vec![column(2), column(3)]);
        let mut roots = vec![special_form(
            "if",
            vec![column(1), sum, Expression::Constant(Constant::new(Datum::Int(0), FieldType::new(LongLong)))],
        )];
        let fields = special_form_input(true);
        let input = LogicalSchema::new(&fields).unwrap();
        let bound = attach(&mut roots, input, &mut false).unwrap();
        let program = CompiledExpressions::from_bound(&bound, input).unwrap();
        let row = |c| [Scalar::I64(Some(c)), Scalar::I64(Some(i64::MAX)), Scalar::I64(Some(1)), Scalar::F64(None)];
        // The overflowing sum is not evaluated when the condition is FALSE.
        assert_eq!(program.execute_row(&row(0)).unwrap(), [Scalar::I64(Some(0))]);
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
            vec![special_form_column(2, 1, LongLong, true), special_form_column(3, 2, LongLong, true)],
        );
        assert!(planned_call(&ifnull).result_type().nullable);
        let nullable_fields = special_form_input(true);
        let input = LogicalSchema::new(&nullable_fields).unwrap();
        let bound = attach(std::slice::from_mut(&mut ifnull), input, &mut false).unwrap();
        assert!(matches!(
            compatible_output(0, &ifnull, &bound[0], &not_null),
            Err(Refusal::ResultIncompatible(_))
        ));
        let Expression::ScalarFunction(function) = &mut ifnull else { unreachable!() };
        function.ret_type.as_mut().unwrap().add_flags(FieldTypeFlags::NOT_NULL);
        assert!(matches!(plan_call(function), Err(PlanRefusal::Host(PlanRule::Result))));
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
        assert!(refusal.to_string().starts_with("reason=DeferredConstant path=0 node=\""), "{refusal}");
        let site = Site { path: ExprPath(vec![2, 1]), node: Some("3.255".into()) };
        assert_eq!(
            Refusal::LiteralValue(site, LiteralRule::ScaleExceedsDeclared).to_string(),
            "reason=LiteralValue rule=ScaleExceedsDeclared path=2.1 node=\"3.255\""
        );
    }
}
