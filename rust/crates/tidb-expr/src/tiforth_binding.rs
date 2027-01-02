//! TiDB expression-side bridge for the TiForth signatures.
//! Planner construction fixes the function and result, not physical reader slots.
use crate::tiforth_scalar::NativeScalar;
use crate::{
    column::{Column, CorrelatedColumn},
    constant::Constant,
    expression::Expression,
    Columns,
};
use chrono::{Offset, TimeZone};
use std::{
    borrow::Cow,
    collections::HashMap,
    fmt,
    sync::{Arc, LazyLock},
};
use tidb_datatype::{
    Datum, FieldType, FieldTypeCode, FieldTypeFlags, MyDecimal, SessionTimeZone, Time, TimeType,
};
use tidb_exprctx::EvalError;
use tidb_go_zoneinfo::Location;
use tidb_goruntime::sync::{Mutex, RwLock};
use tidb_proto::tipb::ScalarFuncSig;
use tiforth_expression::{BoundExpression, ExpressionError, RuntimeInputKind};
use tiforth_functions::{
    cast::{CivilTimeZone, ZoneRules},
    scalar::{
        BoundCall, CallOptions, FunctionRegistry, FunctionRequirements, GroupingMarks,
        GroupingMode, RegistryError, ResultType, Scalar, ScalarFunction, SessionCapabilities,
        UnsupportedCall, BIGINT,
    },
};
use tiforth_host_binding::{
    cast_operands, stored, CallMetadata, CarrierSupport, Constant as WireConstant, ConstantKind,
    DecimalCarrier, Decline, HostBinding, OperandNode, ScalarSig, TreeError, WireCall, WireField,
    WireOperand,
};
use tiforth_types::{
    mysql::WireFieldType, DecimalIntermediate, DecimalIntermediateLayout, LogicalSchema,
    PhysicalLayout, SqlKind, SqlType,
};

/// The codes Rust TiDB's SQL readers, writers and constants convert. A call
/// can read an ENUM as its number ([`reads_enum_number`]). DECIMAL crosses
/// fitted to its declaration.
pub const TIDB_CARRIERS: CarrierSupport = CarrierSupport::new(
    &[
        // TINYINT, SMALLINT, INT, MEDIUMINT, BIGINT, FLOAT, DOUBLE
        1, 2, 3, 9, 8, 4, 5, // DATE, DATETIME, TIMESTAMP, TIME, YEAR, BIT
        10, 12, 7, 11, 13, 16, // DECIMAL, JSON, VECTOR
        0xf6, 0xf5, 0xe1, // VARCHAR, VAR_STRING, STRING, the BLOBs, ENUM, SET
        15, 0xfd, 0xfe, 0xf9, 0xfa, 0xfb, 0xfc, 0xf7, 0xf8, // NULL
        6,
    ],
    true,
    DecimalCarrier::Fitted,
);

/// A named zone, or the process's own, with the rules native operators read.
#[derive(Debug)]
struct HostRules(Option<Location>);

impl ZoneRules for HostRules {
    fn offset_at(&self, utc: i64) -> i32 {
        let utc = chrono::DateTime::from_timestamp(utc, 0).expect("the second of a date");
        let utc = utc.naive_utc();
        match self.0 {
            Some(zone) => zone.offset_from_utc_datetime(&utc).fix(),
            None => chrono::Local.offset_from_utc_datetime(&utc).fix(),
        }
        .local_minus_utc()
    }
}

/// The one [`HostRules`] of a zone: bound plans compare zones by it.
fn host_zone(zone: Option<Location>) -> CivilTimeZone {
    static ZONES: LazyLock<RwLock<HashMap<Option<Location>, &'static HostRules>>> =
        LazyLock::new(Default::default);
    if let Some(rules) = ZONES.read().unwrap().get(&zone) {
        return CivilTimeZone::host(*rules);
    }
    let mut zones = ZONES.write().unwrap();
    let rules = zones
        .entry(zone)
        .or_insert_with(|| Box::leak(Box::new(HostRules(zone))));
    CivilTimeZone::host(*rules)
}

/// Resolve the session zone before taking ownership of native operands.
/// Keep historical and daylight-saving rules for named and local zones.
/// An invalid fixed offset reports its original session name.
pub fn execution_zone(zone: SessionTimeZone) -> Result<CivilTimeZone, String> {
    match zone {
        SessionTimeZone::Fixed { name, offset_secs } => {
            CivilTimeZone::fixed(offset_secs).ok_or_else(|| name.into_owned())
        }
        SessionTimeZone::Named(zone) => Ok(host_zone(Some(zone))),
        SessionTimeZone::Local => Ok(host_zone(None)),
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

/// The type of the cells of a column declared `ty`. A column of the type NULL
/// can hold values: `SELECT 1, NULL UNION ALL SELECT n + 1, n` declares a
/// recursive CTE's column by its seed, and the recursion writes into it. Such
/// a column is a nullable binary string wherever TiForth reads or writes it.
/// Only a constant NULL, and a cell of an outer row, which Go reads as NULL
/// (`chunk.Row.GetDatum`), keep the type NULL.
pub fn column_declaration(ty: &FieldType) -> &FieldType {
    static UNTYPED: LazyLock<FieldType> = LazyLock::new(|| {
        FieldType::new(FieldTypeCode::VarString).with_collation(tidb_charset::Collation::Binary)
    });
    match ty.code() {
        FieldTypeCode::Null => &UNTYPED,
        _ => ty,
    }
}

/// TiDB's field declaration of a column or a call's result, in the form every
/// host passes to the shared binding.
pub fn wire(ty: &FieldType) -> WireField<'_> {
    wire_constant_type(column_declaration(ty))
}

/// TiDB's field declaration as the plan states it, [`wire`]'s for a constant.
///
/// A TINYINT merged from a YEAR is a SMALLINT there, which holds the YEAR, and a
/// signed integer with the values of an UNSIGNED one a BIGINT.
fn wire_constant_type(ty: &FieldType) -> WireField<'_> {
    let mut field = WireField {
        ty: wire_field(ty),
        collate: collate(ty.collation_name()),
        charset: ty.charset_name(),
    };
    if ty.holds_year() {
        field.ty.code = i32::from(FieldTypeCode::Short.mysql_type());
    }
    if ty.holds_unsigned() {
        field.ty.code = i32::from(FieldTypeCode::LongLong.mysql_type());
    }
    field
}

/// TiDB's field declaration in the form every host passes to the shared
/// mapping. Unrepresentable metadata is invalid after wire conversion. The
/// NOT NULL of a type that holds a NULL (`@v`) is not passed on.
pub fn wire_field(ty: &FieldType) -> WireFieldType {
    let narrow = |value: i64| i32::try_from(value).unwrap_or(i32::MIN);
    WireFieldType {
        code: i32::from(ty.code().mysql_type()),
        flags: match ty.holds_null() {
            true => ty.flags() & !FieldTypeFlags::NOT_NULL,
            false => ty.flags(),
        },
        // The default JSON and LONGBLOB width is u32::MAX, and so is that of
        // a string merged with one. Go's ToPBFieldType
        // (pkg/expression/expr_to_pb.go) sends it as -1. Other out-of-range
        // metadata remains invalid.
        flen: match ty.code() {
            FieldTypeCode::Json
            | FieldTypeCode::LongBlob
            | FieldTypeCode::Varchar
            | FieldTypeCode::VarString
                if ty.flen() == i64::from(u32::MAX) =>
            {
                -1
            }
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

/// The declaration of the values of type `ty`. A cast to YEAR returns a
/// BIGINT (`CAST(d AS YEAR)` over a DATE is 20240229), and a chunk stores all
/// of it. Only the YEAR of a table is UNSIGNED, and it fits 16 bits.
pub fn evaluated(ty: &FieldType) -> WireField<'_> {
    evaluated_constant(column_declaration(ty))
}

/// [`evaluated`] for a constant.
fn evaluated_constant(ty: &FieldType) -> WireField<'_> {
    let mut field = wire_constant_type(ty);
    if ty.code() == FieldTypeCode::Year && !ty.is_unsigned() {
        field.ty.code = i32::from(FieldTypeCode::LongLong.mysql_type());
        field.ty.flen = 20;
    }
    field
}

/// The SQL type of a stored column or an evaluated value of type `ty`, by the
/// shared wire field rules. A column that a call reads as the number of its
/// ENUM stores the number and the name.
pub fn field_type(ty: &FieldType) -> Option<SqlType> {
    let mut field = evaluated(ty);
    field.ty.flags &= !FieldTypeFlags::ENUM_SET_AS_INT;
    TIDB_CARRIERS.check(&field).ok()?;
    field.sql_type().ok()
}

/// The SQL type a join key compares a column as. The host still hands over
/// the column as it is, so its carriers do not matter here: an ENUM flagged to
/// compare as its number arrives with its label.
pub fn compared_type(ty: &FieldType) -> Option<SqlType> {
    wire(ty).sql_type().ok()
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
    ty.del_flag(FieldTypeFlags::NOT_NULL);
    Cow::Owned(ty)
}

/// A column binds nullable whatever the plan declares: a stored column can
/// hold a NULL under a NOT NULL declaration, and a UNION ALL column carries
/// its NULL arm's NULL.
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

/// The number of the ENUM in `column`, as a call reads it.
fn enum_number(column: BoundExpression) -> Result<BoundExpression, ExpressionError> {
    let options = CallOptions::result(BIGINT);
    BoundExpression::call_with_options(ScalarFunction::CastIntAsSigned, [column], options)
}

/// Whether a call reads its operand `arg` as the number of an ENUM: Go marks
/// the column and puts no cast over it (`WrapWithCastAsInt`,
/// `EnumSetAsIntFlag`).
fn reads_enum_number(arg: &Expression) -> bool {
    let Expression::Column(column) = arg else {
        return false;
    };
    column.ret_type.as_ref().is_some_and(|ty| {
        ty.code() == FieldTypeCode::Enum && ty.has_flag(FieldTypeFlags::ENUM_SET_AS_INT)
    })
}

/// The words of a DECIMAL cell, with every digit it has.
pub fn decimal_words(value: &MyDecimal) -> tiforth_types::Result<DecimalIntermediate> {
    let bytes = value.to_raw_bytes();
    let mut words = [0; 9];
    for (dest, src) in words.iter_mut().zip(bytes[4..].as_chunks::<4>().0) {
        *dest = u32::from_ne_bytes(*src);
    }
    DecimalIntermediate::from_words(bytes[3] != 0, bytes[0], bytes[1], bytes[2], words)
}

/// The DECIMAL cell of `value`, the inverse of [`decimal_words`]; `None` for
/// another layout.
pub fn my_decimal(value: DecimalIntermediate) -> Option<MyDecimal> {
    let (negative, digits_int, digits_frac, result_frac, words) = value.words()?;
    let mut bytes = [0; tidb_datatype::MYDECIMAL_STRUCT_SIZE];
    bytes[..4].copy_from_slice(&[digits_int, digits_frac, result_frac, u8::from(negative)]);
    for (target, word) in bytes[4..].as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *target = word.to_ne_bytes();
    }
    MyDecimal::from_raw_bytes(bytes).ok()
}

/// The type a time has itself, which can differ from its declaration.
pub fn time_kind(kind: TimeType, fsp: u8) -> SqlKind {
    match kind {
        TimeType::Date => SqlKind::Date,
        TimeType::DateTime => SqlKind::DateTime { fsp },
        TimeType::Timestamp => SqlKind::Timestamp { fsp },
    }
}

/// `Time.ToPackedUint` of `time`, the value TiForth takes of it.
///
/// # Errors
///
/// 1292 past the year 9999, the last one of a DATETIME in MySQL and TiForth:
/// native's CONVERT_TZ goes on to the year 10000.
pub fn packed_civil(time: &Time) -> Result<u64, EvalError> {
    if time.core_time().year() > 9999 {
        let message = format!("Incorrect datetime value: '{time}'");
        return Err(EvalError::TruncatedWrongValue(message));
    }
    time.to_packed_uint()
        .map_err(|error| EvalError::Raw(format!("{error:?}")))
}

/// `value` as the shared rule for constants reads it ([`WireConstant`]).
/// `encoded` takes the bytes of a JSON or a VECTOR.
fn wire_constant<'a>(
    value: &'a Datum,
    encoded: &'a mut Vec<u8>,
) -> Result<WireConstant<'a>, EvalError> {
    let invalid = |error: &dyn fmt::Debug| EvalError::Raw(format!("constant {value:?}: {error:?}"));
    Ok(match value {
        Datum::Null => WireConstant::Null,
        Datum::Int(value) => WireConstant::Int64(*value),
        Datum::UInt(value) => WireConstant::Uint64(*value),
        Datum::Float32(value) => WireConstant::Float32(*value),
        Datum::Real(value) => WireConstant::Float64(*value),
        Datum::Decimal(decimal) => WireConstant::Decimal(
            decimal_words(&decimal.to_my_decimal()).map_err(|error| invalid(&error))?,
        ),
        Datum::String(text) => WireConstant::Bytes(text.bytes()),
        Datum::Bytes(bytes) => WireConstant::Bytes(bytes),
        Datum::BinaryLiteral(bytes) => WireConstant::Bytes(bytes.as_bytes()),
        Datum::Bit(bytes) => WireConstant::Bit(bytes.as_bytes()),
        Datum::Time(time) => WireConstant::TypedTime {
            packed: packed_civil(time)?,
            kind: time_kind(time.kind(), time.fsp()),
        },
        Datum::Duration(duration) => WireConstant::Duration(duration.nanoseconds()),
        Datum::Enum(value, _) => WireConstant::Enum {
            number: value.value(),
            name: value.name_bytes(),
        },
        Datum::Set(value, _) => WireConstant::Set {
            number: value.value(),
            name: value.name_bytes(),
        },
        Datum::Json(json) => {
            *encoded = json.encoded();
            WireConstant::Json(encoded)
        }
        Datum::VectorFloat32(vector) => {
            *encoded = vector.serialize();
            WireConstant::Vector(encoded)
        }
        Datum::MinNotNull | Datum::MaxValue | Datum::Raw(_) => {
            return Err(invalid(&"no value of SQL"));
        }
    })
}

/// An error that no plan leads to: an internal one (1105) with this text.
fn malformed(error: impl fmt::Display) -> EvalError {
    EvalError::Raw(error.to_string())
}

/// The value Go evaluates for `value` declared `ty`, and its type.
pub fn constant_value(
    value: &Datum,
    ty: &FieldType,
) -> Result<(SqlType, Scalar<'static>), EvalError> {
    let mut encoded = Vec::new();
    wire_constant(value, &mut encoded)?
        .value(&evaluated_constant(ty))
        .map_err(malformed)
}

/// The literal of `value` declared `ty`.
fn literal(value: &Datum, ty: &FieldType) -> Result<BoundExpression, EvalError> {
    let mut encoded = Vec::new();
    wire_constant(value, &mut encoded)?
        .bind(&evaluated_constant(ty))
        .map_err(malformed)
}

/// What a runtime input of a binding is: the type and the nullability of its
/// values, and their layout.
pub type InputType = (ResultType, PhysicalLayout);

/// The value this execution has of `constant`.
fn value_of(constant: &Constant) -> Result<&Datum, EvalError> {
    use crate::eval_error_sql::EvalErrorSql as _;

    constant
        .stored()
        .map_err(|error| malformed(error.to_sql_error().message))
}

/// The input that `value` declared `ty` is; only NULL is nullable.
fn constant_type(value: &Datum, ty: &FieldType) -> Result<InputType, EvalError> {
    let (sql_type, scalar) = match value {
        // The bytes of a string are not copied for its type.
        Datum::String(_) | Datum::Bytes(_) | Datum::BinaryLiteral(_) => WireConstant::Bytes(&[])
            .value(&wire_constant_type(ty))
            .map_err(malformed)?,
        _ => constant_value(value, ty)?,
    };
    let nullable = scalar.is_null();
    Ok((ResultType { sql_type, nullable }, scalar.physical_layout()))
}

/// `value` declared `ty` as a value of the input `(input, layout)`.
pub fn input_value(
    value: &Datum,
    ty: &FieldType,
    (input, layout): InputType,
) -> Result<Scalar<'static>, EvalError> {
    let (sql_type, scalar) = constant_value(value, ty)?;
    if sql_type != input.sql_type || (scalar.is_null() && !input.nullable) {
        let bound = input.sql_type.kind;
        return Err(malformed(format!(
            "{value:?} is no value of its input {bound:?}"
        )));
    }
    scalar
        .into_physical_layout(layout)
        .map_err(|error| malformed(format!("{value:?}: {error:?}")))
}

/// The input that cells declared `ty` are, `value` among them. A cell can be
/// NULL and is read as a constant, so a FLOAT is a DOUBLE, and a DECIMAL has
/// every digit of the cell.
pub fn cell_type(value: &Datum, ty: &FieldType) -> Result<InputType, EvalError> {
    let (mut input, _) = constant_type(value, ty)?;
    input.nullable = true;
    let layout = match input.sql_type.kind {
        SqlKind::Decimal { .. } => {
            PhysicalLayout::DecimalIntermediate(DecimalIntermediateLayout::Words)
        }
        _ => PhysicalLayout::Default,
    };
    Ok((input, layout))
}

/// The input that a column of an outer row is.
fn outer_type(column: &Column) -> Result<InputType, Refusal> {
    let ty = column.ret_type.as_ref();
    ty.and_then(|ty| cell_type(&Datum::Null, ty).ok())
        .ok_or(Refusal::FieldType(Site::UNLOCATED))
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

/// The column has no slot in the reader layout, or one of another type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotRule {
    /// The column's index is negative or past the reader layout.
    Index,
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
    /// An integer branch form declares a signed BIGINT over a BIGINT UNSIGNED
    /// value ([`signed_over_unsigned`]). No plan does.
    BranchSign,
    /// The shared binding keeps this documented case native.
    Unsupported,
    /// The call has no reader for an operand's physical layout.
    Layout,
    /// The shared binding refused a statement value.
    Statement,
}

/// Why a host expression set does not bind. Every binder refusal is one of
/// these; [`fmt::Display`] below is its only rendering.
#[derive(Clone, Debug)]
pub enum Refusal {
    /// A constant of the node has no value of its declared type.
    Constant(Site, EvalError),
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
            Self::Constant(site, _)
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
            Self::Constant(site, _)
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
            Self::Constant(..) => "Constant",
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
        if let Self::Constant(_, error) = self {
            use crate::eval_error_sql::EvalErrorSql as _;
            write!(f, " error={:?}", error.to_sql_error().message)?;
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
    /// A constant operand has no value of its declared type.
    Constant(EvalError),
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
        let parameters = self.marked.as_ref().and_then(|marked| {
            Some((
                marked,
                PARAMETER_VALUES.with(|values| values.borrow().clone())?,
            ))
        });
        match &parameters {
            Some((marked, values)) => self.text(marked, &tidb_exprctx::PlanCacheParams(values)),
            None => self.text(&self.operands, &crate::NoColumns),
        }
    }

    fn text(&self, [left, right]: &[Expression; 2], values: &dyn Columns) -> Option<String> {
        let style = crate::explain::ExpressionTextStyle::StringWithCtx(
            crate::explain::RedactionMode::Disabled,
        );
        let text = |operand| {
            crate::explain::physical_expression_text_with_columns(values, operand, &[], style)
        };
        tiforth_host_binding::arithmetic_diagnostic_text(self.sig, &text(left)?, &text(right)?)
    }
}

tidb_goruntime::goroutine_local! {
    /// Set inside [`with_parameter_values`].
    static PARAMETER_VALUES: std::cell::RefCell<Option<Arc<[Datum]>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `deliver`, which renders a condition's text on this goroutine, for the
/// execution whose parameters have `values`, by marker order: Go's overflow
/// text names the value the failing execution read (`Constant.StringWithCtx`).
/// Without it a text names the values its call was planned with.
pub fn with_parameter_values<T>(values: Option<&Arc<[Datum]>>, deliver: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<[Datum]>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PARAMETER_VALUES.with(|values| values.replace(self.0.take()));
        }
    }
    let _restore = Restore(PARAMETER_VALUES.with(|outer| outer.replace(values.cloned())));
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

/// A call of a test without its plan, for a test that changes its operands
/// after the plan was made.
#[cfg(any(test, feature = "tiforth-plan-check"))]
pub fn unplan(expr: &mut Expression) {
    if let Expression::ScalarFunction(function) = expr {
        function.args.iter_mut().for_each(unplan);
        function.tiforth_call = None;
        function.tiforth_for_execution = false;
        function.tiforth_executions = None;
    }
}

/// Plan each still unplanned call in `expressions`, operands first. A call
/// over an operand planned here is planned again: its plan read that
/// operand's layout and result while it was unplanned. A failed plan is
/// stored too, so the route refuses it. The end of `physical_optimize`
/// calls this for root Projection and Selection expressions
/// ([`crate::plan_tiforth_calls`]): once, when it has finished rewriting
/// them and before the plan is cached. Building an expression plans nothing
/// (#refine:#177), since later rewrites replace operands, types and
/// nullability in place. The TiForth route calls it before it reads a plan,
/// for an expression no optimizer planned. `increment` is the statement's
/// `div_precision_increment`.
pub fn plan_unplanned(expressions: &mut [Expression], increment: u32) {
    for expr in expressions {
        plan_unplanned_call(expr, increment);
    }
}

/// [`plan_unplanned`] for one root; whether it planned anything in it.
fn plan_unplanned_call(expr: &mut Expression, increment: u32) -> bool {
    let Expression::ScalarFunction(function) = expr else {
        return false;
    };
    let mut operand_planned = false;
    for arg in &mut function.args {
        operand_planned |= plan_unplanned_call(arg, increment);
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
    function.tiforth_increment = increment;
    let planned = match plan_call_for(function, None, bindings.as_deref(), &mut Attempt::None) {
        Ok(planned) => planned,
        Err(error) => unreachable!("{error}"),
    };
    let executes = matches!(&planned, Ok(_) | Err(PlanRefusal::Host(PlanRule::Operand)));
    function.tiforth_executions = bindings.filter(|_| executes);
    function.tiforth_call = Some(planned);
    function.tiforth_for_execution = false;
    true
}

/// Plan again, for this execution, each call the end of `physical_optimize`
/// planned over a parameter or a deferred constant, operands first, then the
/// planned calls over them (#refine:#172), and each DECIMAL division planned
/// under another `div_precision_increment`. Called once per execution on the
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
    let increment = statement.div_precision_increment();
    let other_increment = function.pb_code() == ScalarFuncSig::DivideDecimal
        && function.tiforth_increment != increment;
    if !(operand_planned || other_increment || function.args.iter().any(carries_marker)) {
        return Ok(false);
    }
    if let Err(refusal) = cached {
        if !function.tiforth_for_execution
            && !other_increment
            && !matches!(refusal, PlanRefusal::Host(PlanRule::Operand))
        {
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
    function.tiforth_increment = increment;
    let planned = plan_call_for(function, Some(statement), Some(&bindings), &mut attempt)?;
    function.tiforth_call = Some(planned);
    function.tiforth_for_execution = true;
    #[cfg(any(test, feature = "tiforth-plan-check"))]
    match attempt {
        Attempt::Bound => EXECUTION_PLANS.lock().unwrap().push((
            std::thread::current().id(),
            call_text(&execution_text_operand(expr)),
        )),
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
pub(crate) struct ExecutionBindings(Mutex<Vec<(BindingInput, BindingOutcome)>>);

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
    grouping: Option<Arc<GroupingMarks>>,
    explicit_cast_policy: Option<bool>,
    div_precision_increment: u8,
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
    fn of(call: &WireCall<'_>, div_precision_increment: u8) -> Self {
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
            grouping: match call.metadata {
                CallMetadata::Grouping(marks) => Some(Arc::clone(marks)),
                _ => None,
            },
            explicit_cast_policy: call.explicit_cast_policy,
            div_precision_increment,
        }
    }
}

/// Test builds with the built-plan check: the text of each call
/// [`plan_for_execution`] planned, its parameters rendered by their values,
/// and the thread that planned it.
#[cfg(any(test, feature = "tiforth-plan-check"))]
static EXECUTION_PLANS: Mutex<Vec<(std::thread::ThreadId, String)>> = Mutex::new(Vec::new());

/// The calls planned for an execution so far in this process, by their
/// text: a test counts how often one execution plans each (#refine:#172).
#[cfg(any(test, feature = "tiforth-plan-check"))]
#[doc(hidden)]
pub fn execution_plans() -> Vec<String> {
    let plans = EXECUTION_PLANS.lock().unwrap();
    plans.iter().map(|(_, text)| text.clone()).collect()
}

/// Test builds with the built-plan check: the text of each call
/// [`plan_for_execution`] served from an earlier execution's binding.
#[cfg(any(test, feature = "tiforth-plan-check"))]
static EXECUTION_REUSES: Mutex<Vec<String>> = Mutex::new(Vec::new());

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
        Expression::Constant(c) => is_marked(c),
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
/// constant has its declared type, but for the DECIMAL of a folded call over a
/// parameter ([`Constant::typed_by_value`]).
fn parameter_type(c: &Constant) -> Option<FieldType> {
    if !c.typed_by_value() {
        return None;
    }
    let ty = tidb_datatype::infer_param_type_from_datum(&c.value);
    (c.ret_type.as_deref().and_then(field_type) != field_type(&ty)).then_some(ty)
}

/// Whether `c` is a parameter or a deferred constant, whose value an
/// execution installs.
fn is_marked(c: &Constant) -> bool {
    c.param_marker.is_some() || c.deferred_expr.is_some()
}

/// The type of the values `expr` produces: a parameter has this execution's
/// type ([`parameter_type`]), and a call planned for this execution the type
/// it was planned with ([`plan_for_execution`]); any other expression has its
/// declared type.
fn produced_type(expr: &Expression) -> Option<Cow<'_, FieldType>> {
    let produced = match expr {
        Expression::Constant(c) => parameter_type(c).map(Cow::Owned),
        Expression::ScalarFunction(function) => match &function.tiforth_call {
            Some(Ok(planned)) => planned.execution_type.as_ref().map(Cow::Borrowed),
            _ => None,
        },
        _ => None,
    };
    produced.or_else(|| expr.static_type().map(Cow::Borrowed))
}

/// The type this planning gives operand `arg` ([`produced_type`]). A
/// parameter or a deferred constant has none while the plan is cached. An
/// executor's copy of a parameter has none when its value types it otherwise
/// than declared: only an execution's planning types a call over it.
fn operand_type(arg: &Expression, execution: bool) -> Option<Cow<'_, FieldType>> {
    if let Expression::Constant(c) = arg {
        let typed = if is_marked(c) {
            execution
        } else {
            parameter_type(c).is_none()
        };
        if !typed {
            return None;
        }
    }
    produced_type(arg)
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
            Expression::Constant(c) => c.ret_type = Some(ty.clone().into()),
            Expression::ScalarFunction(function) => function.ret_type = Some(ty.clone().into()),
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

    fn has_no_unsigned_subtraction_mode(&self) -> bool {
        self.0.no_unsigned_subtraction()
    }

    fn get_div_precision_increment(&self) -> i64 {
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
            let now = plan_call(function);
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
#[cfg(any(test, feature = "tiforth-plan-check"))]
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
    let code = signature(call);
    // A call with no signature is refused before its operands are typed.
    if code == ScalarFuncSig::Unspecified {
        return Ok(Err(declined(code, Decline::Unspecified)));
    }
    if let Some(refusal) = unregistered(code) {
        return Ok(Err(refusal));
    }
    let typed = call
        .args
        .iter()
        .map(|arg| operand_type(arg, execution.is_some()))
        .collect::<Vec<_>>();
    if typed.iter().any(Option::is_none) {
        return match execution {
            None => Ok(Err(deferred(call, &typed))),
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

/// The signature the catalog has for `call`. Go gives BIT_COUNT none, since it
/// pushes it to no store.
fn signature(call: &crate::scalar_function::ScalarFunction) -> ScalarFuncSig {
    match call.pb_code() {
        ScalarFuncSig::Unspecified if call.func_name.lowercase() == "bit_count" => {
            ScalarFuncSig::BitCount
        }
        code => code,
    }
}

/// The catalog decides first, by the call's signature alone
/// (#refine:#172): a signature it never binds is refused with the refusal
/// that binding it would give, whatever the operands are. Each execution of a
/// cached plan keeps that refusal without planning or binding the call
/// ([`plan_for_execution`]).
fn unregistered(code: ScalarFuncSig) -> Option<PlanRefusal> {
    let name = ScalarSig::from_raw(code as i32)
        .name()
        .expect("TiForth names every signature of the protocol");
    (!FunctionRegistry::new().contains(name)).then(|| {
        let error = RegistryError::Unregistered(name.to_owned());
        declined(code, Decline::Catalog(error))
    })
}

/// The cached plan's refusal of a call some of whose operands have no type
/// until an execution installs its values ([`operand_type`]). A call with an
/// operand the host cannot declare is refused for every execution; any other
/// call is deferred to its executions ([`PlanRule::Operand`]).
fn deferred(
    call: &crate::scalar_function::ScalarFunction,
    operands: &[Option<Cow<'_, FieldType>>],
) -> PlanRefusal {
    for (arg, ty) in call.args.iter().zip(operands) {
        let declared = match (ty, arg) {
            (Some(ty), _) => operand(arg, ty).map(drop),
            // Only an execution's value types it, and the plan declares it.
            (None, Expression::Constant(c))
                if (is_marked(c) || c.detached_parameter) && c.ret_type.is_some() =>
            {
                Ok(())
            }
            (None, _) => Err(PlanRule::Declaration.into()),
        };
        if let Err(refusal) = declared {
            return refusal;
        }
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
/// declares ([`operand`]), so it is bound once: here, never again where it
/// is attached to its inputs. The plan's NOT NULL is the route's output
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
    use ScalarFuncSig as Sig;
    let args = &call.args;
    let code = signature(call);
    let sig = ScalarSig::from_raw(code as i32);
    let native = as_nullable(execution_type.as_ref().unwrap_or(declared_result));
    let operands = args
        .iter()
        .zip(operands)
        .map(|(arg, ty)| {
            let bound = operand(arg, ty)?;
            let ty = if bound.result_type().nullable {
                as_nullable(ty)
            } else {
                Cow::Borrowed(&**ty)
            };
            Ok((bound, ty))
        })
        .collect::<Result<Vec<_>, PlanRefusal>>()?;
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
    let read =
        call_operands(sig, args, &operands, &result).map_err(|_| PlanRule::OperandContract)?;
    let arguments = args
        .iter()
        .zip(&operands)
        .zip(&read)
        .map(|((arg, (_, ty)), bound)| WireOperand {
            bound: bound.result_type(),
            layout: bound.physical_layout(),
            declared: wire_operand(arg, ty),
            node: operand_node(arg),
        })
        .collect::<Vec<_>>();
    if signed_over_unsigned(code, &native, &arguments) {
        return Err(PlanRule::BranchSign.into());
    }
    // Only a DECIMAL division reads the statement's precision increment. Go
    // divides with it whatever types the plan has (`builtin_arithmetic.go:810`):
    // a cached plan keeps its scales after `SET div_precision_increment`.
    let div_precision_increment = if code == Sig::DivideDecimal {
        u8::try_from(call.tiforth_increment).map_err(|_| PlanRule::CallOption)?
    } else {
        0
    };
    let grouping = grouping_marks(call).map_err(|decline| declined(code, decline))?;
    let wire_call = WireCall {
        sig,
        result,
        arguments: &arguments,
        metadata: match &grouping {
            Some(marks) => CallMetadata::Grouping(marks),
            None => CallMetadata::InUnion(call.cast_in_union()),
        },
        // The SQL planner knows the explicit-cast policy of FromBinary and
        // ToBinary, so the binding never needs the consuming call.
        explicit_cast_policy: Some(call.cannot_convert_string_as_warning()),
        parent: None,
    };
    let bind = || {
        #[cfg(test)]
        tests::BINDS.set(tests::BINDS.get() + 1);
        BINDING
            .bind_node(
                &wire_call,
                SessionCapabilities::default(),
                div_precision_increment,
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
            let input = BindingInput::of(&wire_call, div_precision_increment);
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
    let (call, operand_text) = match &args[..] {
        [left, right] if tiforth_host_binding::has_arithmetic_diagnostic(sig) => {
            // Go's overflow text names each operand's `StringWithCtx`.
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
                    debug_assert!(text.is_some(), "a planned call has a text");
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

/// Whether an integer branch form declares a signed BIGINT, which does not hold
/// every value of a BIGINT UNSIGNED it can return. Go declares DECIMAL wherever
/// one meets a signed value (`AggFieldType`), and infers the type again when a
/// rewrite or a parameter changes that of an argument.
fn signed_over_unsigned(
    code: ScalarFuncSig,
    result: &FieldType,
    arguments: &[WireOperand<'_>],
) -> bool {
    let is_value = |index: usize| match code {
        ScalarFuncSig::IfInt => index > 0,
        // Conditions and values in turn, then the ELSE.
        ScalarFuncSig::CaseWhenInt => index % 2 == 1 || index + 1 == arguments.len(),
        ScalarFuncSig::IfNullInt | ScalarFuncSig::CoalesceInt => true,
        _ => false,
    };
    let is_unsigned = |argument: &WireOperand<'_>| {
        matches!(
            argument.bound.sql_type.kind,
            SqlKind::Unsigned {
                original_bits: 64,
                ..
            }
        )
    };
    let mut arguments = arguments.iter().enumerate();
    result.code() == FieldTypeCode::LongLong
        && !result.is_unsigned()
        && arguments.any(|(index, argument)| is_value(index) && is_unsigned(argument))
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
            OperandNode::Call(ScalarSig::from_raw(signature(function) as i32))
        }
        _ => OperandNode::Constant(ConstantKind::Other),
    }
}

/// The mode and numbers the planner gave a GROUPING call.
fn grouping_marks(
    call: &crate::scalar_function::ScalarFunction,
) -> Result<Option<Arc<GroupingMarks>>, Decline> {
    let Ok(metadata) = call.grouping_metadata() else {
        return Ok(None);
    };
    let numbers = metadata.grouping_marks().iter();
    GroupingMode::from_raw(metadata.mode() as i32)
        .and_then(|mode| GroupingMarks::new(mode, numbers.map(|ids| ids.iter().copied())))
        .map(|marks| Some(Arc::new(marks)))
        .map_err(Decline::Grouping)
}

/// The host's refusal for a shared decline. A catalog refusal keeps its
/// resolved signature and cause; every other decline is a host rule.
fn declined(code: ScalarFuncSig, decline: Decline) -> PlanRefusal {
    use PlanRule::{Arity, CallOption, Declaration, Layout, Statement, Unsupported};
    PlanRefusal::Host(match decline {
        Decline::Catalog(RegistryError::Standard(error)) => {
            return PlanRefusal::Catalog(Arc::new(error));
        }
        // A number of a protocol newer than TiForth's stays native;
        // `tiforth_knows_every_protocol_number` lists those.
        Decline::UnknownScalar(_)
        | Decline::UnknownExprType(_)
        | Decline::Catalog(RegistryError::UnknownScalar(_)) => Unsupported,
        Decline::Catalog(_) => {
            return PlanRefusal::Catalog(Arc::new(UnsupportedCall::unavailable(
                code.as_str_name(),
            )));
        }
        Decline::Unspecified => PlanRule::Unspecified,
        Decline::Unsupported(_) => Unsupported,
        Decline::FieldType(_) | Decline::Carrier(_) | Decline::Output(_) => Declaration,
        Decline::Collation(_)
        | Decline::Charset
        | Decline::Metadata
        | Decline::MissingMetadata
        | Decline::Grouping(_)
        | Decline::Policy => CallOption,
        Decline::Arity => Arity,
        Decline::Result => PlanRule::Result,
        Decline::Layout => Layout,
        Decline::Statement(_) => Statement,
    })
}

/// Rust TiDB's binding: the standard catalog and the declarations its data
/// path carries.
fn host_binding() -> HostBinding {
    HostBinding::new(TIDB_CARRIERS)
}

/// What a plan's calls bind with ([`bind_call`]): TiForth's own functions.
/// Planning cannot reach the host's: [`with_functions`] hands the table that
/// has them to its caller, and only [`attach`] takes one.
static BINDING: LazyLock<HostBinding> = LazyLock::new(host_binding);

/// Builds the table [`bind_call`] reads, which its first call would build
/// otherwise.
pub fn initialize() {
    LazyLock::force(&BINDING);
}

/// TiForth's own functions and those that `register` adds, which the host
/// evaluates: what an executor attaches with ([`AttachOptions::functions`]).
pub fn with_functions(
    register: impl FnOnce(&mut FunctionRegistry) -> Result<(), RegistryError>,
) -> Result<HostBinding, RegistryError> {
    host_binding().with_host_functions(register)
}

/// The logical type of an operand while the plan is cached.
#[cfg(test)]
fn logical_type(expr: &Expression) -> Option<ResultType> {
    let ty = operand_type(expr, false)?;
    operand(expr, &ty).ok().map(|bound| bound.result_type())
}

/// Operand `arg` as a call over it is planned, of the type `ty` this planning
/// gives it ([`operand_type`]): NULL, or an input with the type and the
/// layout of its values. A column is nullable whatever the plan declares, as
/// every TiForth input is ([`column_type`]), and so is a planned call over it
/// ([`bind_call`]). A call only the host implements is nullable too
/// ([`call_nullable`]).
fn operand(arg: &Expression, ty: &FieldType) -> Result<BoundExpression, PlanRefusal> {
    use PlanRule::Declaration;
    let (input, layout) = match arg {
        // The layout of a page is known where the call is attached.
        Expression::Column(column) => (
            column_type(column).map_err(|_| Declaration)?,
            PhysicalLayout::Default,
        ),
        Expression::CorrelatedColumn(column) => {
            outer_type(&column.column).map_err(|_| Declaration)?
        }
        Expression::Constant(c) => {
            let unread = |error| match field_type(ty) {
                Some(_) => PlanRefusal::Constant(error),
                None => Declaration.into(),
            };
            let value = value_of(c).map_err(unread)?;
            let input = constant_type(value, ty).map_err(unread)?;
            if input.0.nullable {
                return literal(&Datum::Null, ty).map_err(unread);
            }
            input
        }
        Expression::ScalarFunction(function) => match &function.tiforth_call {
            Some(Ok(planned)) => (planned.result_type(), planned.result_layout()),
            _ => (
                ResultType {
                    sql_type: field_type(ty).ok_or(Declaration)?,
                    nullable: call_nullable(function),
                },
                PhysicalLayout::Default,
            ),
        },
        Expression::ScalarSubQuery(_) => return Err(Declaration.into()),
    };
    BoundExpression::runtime_input(RuntimeInputKind::Parameter, 0, input, layout)
        .map_err(|_| Declaration.into())
}

/// The declaration of operand `arg` of the type `ty`.
fn wire_operand<'a>(arg: &Expression, ty: &'a FieldType) -> WireField<'a> {
    match arg {
        Expression::Constant(_) | Expression::CorrelatedColumn(_) => wire_constant_type(ty),
        _ => wire(ty),
    }
}

/// `operands`, those of `args` with their types, as the call `sig` that
/// returns `result` reads them: an ENUM as its number where Go marks it, and
/// each under the casts that Go's plan does not spell out.
fn call_operands(
    sig: ScalarSig,
    args: &[Expression],
    operands: &[(BoundExpression, Cow<'_, FieldType>)],
    result: &WireField<'_>,
) -> Result<Vec<BoundExpression>, ExpressionError> {
    let operands = args
        .iter()
        .zip(operands)
        .map(|(arg, (bound, ty))| {
            let bound = bound.clone();
            let bound = if reads_enum_number(arg) {
                enum_number(bound)?
            } else {
                bound
            };
            Ok((bound, wire_operand(arg, ty)))
        })
        .collect::<Result<Vec<_>, ExpressionError>>()?;
    cast_operands(sig, operands, result)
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

/// Whether a call bound with `result` returns the values its plan declares
/// `declared`. MySQL declares a comparison as signed BIGINT. A call declared
/// FLOAT returns the double Go evaluates, until an output narrows it
/// ([`output`]). A branch form declared YEAR returns the type of its operands,
/// a table's YEAR or the BIGINT of a cast.
///
/// Nullability is not compared. TiForth declares every input column
/// nullable, so it can infer a nullable result where the plan declares NOT
/// NULL. The route declares the plan's nullability on its output, and the
/// host checks a plan NOT NULL on the rows it receives
/// (TiForth docs/requirements.md#declared-not-null-at-host-receipt).
fn compatible_result(result: ResultType, declared: SqlType) -> bool {
    result.sql_type == declared
        || matches!(
            (result.sql_type.kind, declared.kind),
            (
                SqlKind::Boolean
                    | SqlKind::Year { .. }
                    | SqlKind::Signed {
                        original_bits: 64,
                        ..
                    },
                SqlKind::Year { .. }
                    | SqlKind::Signed {
                        original_bits: 64,
                        ..
                    }
            ) | (SqlKind::Float64, SqlKind::Float32)
        )
}

/// The reader slot of `column`: its index decides, as in the native
/// evaluator.
fn slot(column: &Column, schema: LogicalSchema<'_>) -> Result<usize, Refusal> {
    let refuse = |rule| Refusal::ColumnSlot(Site::UNLOCATED, rule);
    let index = usize::try_from(column.index).map_err(|_| refuse(SlotRule::Index))?;
    let field = schema.fields().get(index).ok_or(refuse(SlotRule::Index))?;
    let ty = column_type(column)?;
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
    /// The host's functions, and whether those that need a session bind.
    registry: Option<&'a HostBinding>,
    session: bool,
    correlated: Option<&'a mut CorrelatedSlots>,
    parameters: Option<&'a mut ParameterSlots>,
    capabilities: SessionCapabilities,
    requirements: FunctionRequirements,
}

/// The parameters and deferred constants a binding made for a plan reads,
/// in runtime slot order (#refine:#189 D1): per slot the expression list it
/// was bound from (`source`), the constant's place there (the root's index,
/// then each argument's) and the input it is. Bindings that run together
/// share their slots: each binds its expressions under its own source
/// ([`Self::bind_source`]). It holds no value: a cached plan serves every
/// execution, and each one supplies the values its plan holds then
/// ([`Self::values`]). An execution that gives a parameter another type binds
/// again ([`parameter_types`]).
#[derive(Clone, Debug, Default)]
pub struct ParameterSlots {
    slots: Vec<(usize, Vec<usize>, InputType)>,
    source: usize,
}

impl ParameterSlots {
    /// The slot of the parameter or deferred constant `constant` at `path`,
    /// typed `ty` ([`produced_type`]). A NULL has none and binds as the
    /// literal: the calls over it are planned with it, and an execution with a
    /// value binds again.
    fn slot(
        &mut self,
        path: &[usize],
        constant: &Constant,
        ty: &FieldType,
    ) -> Result<Option<(usize, InputType)>, EvalError> {
        let input = constant_type(value_of(constant)?, ty)?;
        if input.0.nullable {
            return Ok(None);
        }
        let index = self.slots.len();
        self.slots.push((self.source, path.to_vec(), input));
        Ok(Some((index, input)))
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
    pub fn values(&self, sources: &[&[Expression]]) -> Result<Vec<Scalar<'static>>, EvalError> {
        self.slots
            .iter()
            .map(|(source, path, input)| {
                let (constant, ty) =
                    constant_at(sources.get(*source).copied(), path).ok_or_else(|| {
                        malformed(format!(
                            "no constant at {source}:{}",
                            ExprPath(path.clone())
                        ))
                    })?;
                input_value(value_of(constant)?, &ty, *input)
            })
            .collect()
    }
}

/// How a parameter or a deferred constant binds in one planning: its marker
/// order (-1 for a deferred constant) and the input it is
/// ([`constant_type`]).
pub type BoundParameter = (i64, Option<InputType>);

/// The constant at `path` in `expressions`, and its type ([`produced_type`]).
fn constant_at<'e>(
    expressions: Option<&'e [Expression]>,
    path: &[usize],
) -> Option<(&'e Constant, Cow<'e, FieldType>)> {
    let (first, rest) = path.split_first()?;
    let mut node = expressions?.get(*first)?;
    for index in rest {
        let Expression::ScalarFunction(function) = node else {
            return None;
        };
        node = function.args.get(*index)?;
    }
    match node {
        Expression::Constant(constant) => Some((constant, produced_type(node)?)),
        _ => None,
    }
}

/// How each parameter and deferred constant of `expressions` binds in this
/// planning, added to `types`: with no input where its value has no declared
/// type. Two plannings that give the same bind the same way (#refine:#172,
/// #refine:#189 D2).
pub fn parameter_types(expressions: &[Expression], types: &mut Vec<BoundParameter>) {
    for expr in expressions {
        match expr {
            Expression::Constant(c) if is_marked(c) => types.push((
                c.param_marker.as_ref().map_or(-1, |marker| marker.order),
                produced_type(expr).and_then(|ty| constant_type(value_of(c).ok()?, &ty).ok()),
            )),
            Expression::ScalarFunction(function) => parameter_types(&function.args, types),
            _ => {}
        }
    }
}

/// The outer-row columns one bound fragment reads, in runtime slot order:
/// per slot the column's identity (`unique_id`), its declaration and the
/// input it is. It holds no cell: the cells are re-created per execution and
/// per parallel Apply worker, and each build of the fragment finds its own
/// ([`Self::resolve`]).
#[derive(Clone, Debug, Default)]
pub struct CorrelatedSlots {
    slots: Vec<(i64, FieldType, InputType)>,
}

impl CorrelatedSlots {
    /// The slot of `column`, one per identity and input. A column without a
    /// cell (`data`) has no outer value to read and does not bind.
    fn slot(&mut self, column: &CorrelatedColumn) -> Result<(usize, InputType), Refusal> {
        const HERE: Site = Site::UNLOCATED;
        if column.data.is_none() {
            return Err(Refusal::ExpressionVariant(HERE));
        }
        let input = outer_type(&column.column)?;
        let id = column.column.unique_id;
        if let Some(index) = self
            .slots
            .iter()
            .position(|(existing, _, bound)| *existing == id && *bound == input)
        {
            return Ok((index, input));
        }
        let ty = column.column.ret_type.clone();
        let index = self.slots.len();
        self.slots
            .push((id, ty.ok_or(Refusal::FieldType(HERE))?.into_inner(), input));
        Ok((index, input))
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
            .map(|(id, ty, input)| {
                let cell = columns
                    .iter()
                    .filter(|column| column.column.unique_id == *id)
                    .find_map(|column| column.data.clone())?;
                Some((cell, ty.clone(), *input))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(CorrelatedCells { cells })
    }
}

/// One build's outer-row cells of a fragment's [`CorrelatedSlots`], in slot
/// order. Snapshot after Apply writes the row's values and before the inner
/// opens.
pub struct CorrelatedCells {
    cells: Vec<(Arc<RwLock<Datum>>, FieldType, InputType)>,
}

impl CorrelatedCells {
    /// The cells' current values, the fragment's correlated runtime inputs.
    ///
    /// # Errors
    ///
    /// A value its column does not declare.
    pub fn snapshot(&self) -> Result<Vec<Scalar<'static>>, EvalError> {
        self.cells
            .iter()
            .map(|(cell, ty, input)| {
                let value = cell
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                input_value(&value, ty, *input)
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
        expr: &Expression,
        input: LogicalSchema<'_>,
    ) -> Result<(usize, BoundExpression), Refusal> {
        self.attach_node(expr, input)
            .map_err(|refusal| refusal.locate(&self.path, expr))
    }

    fn attach_node(
        &mut self,
        expr: &Expression,
        input: LogicalSchema<'_>,
    ) -> Result<(usize, BoundExpression), Refusal> {
        const HERE: Site = Site::UNLOCATED;
        let undeclared = |_| Refusal::FieldType(HERE);
        match expr {
            Expression::Constant(c) => {
                let ty = produced_type(expr).ok_or(Refusal::FieldType(HERE))?;
                let unread = |error| match field_type(&ty) {
                    Some(_) => Refusal::Constant(HERE, error),
                    None => Refusal::FieldType(HERE),
                };
                let slot = match self.parameters.as_deref_mut() {
                    Some(slots) if is_marked(c) => {
                        slots.slot(&self.path, c, &ty).map_err(unread)?
                    }
                    _ => None,
                };
                match slot {
                    Some((at, (ty, layout))) => self.intern(PhysicalNode::Parameter(at), || {
                        BoundExpression::runtime_input(RuntimeInputKind::Parameter, at, ty, layout)
                            .map_err(undeclared)
                    }),
                    None => self.intern(PhysicalNode::Literal(c), || {
                        let value = value_of(c).map_err(unread)?;
                        literal(value, &ty).map_err(unread)
                    }),
                }
            }
            Expression::Column(column) => {
                let index = slot(column, input)?;
                self.intern(PhysicalNode::Column(index), || {
                    BoundExpression::column(index, input)
                        .map_err(|_| Refusal::ColumnSlot(HERE, SlotRule::Declaration))
                })
            }
            Expression::CorrelatedColumn(column) => {
                let (at, (ty, layout)) = self
                    .correlated
                    .as_deref_mut()
                    .ok_or(Refusal::ExpressionVariant(HERE))?
                    .slot(column)?;
                self.intern(PhysicalNode::Correlated(at), || {
                    BoundExpression::runtime_input(RuntimeInputKind::Correlated, at, ty, layout)
                        .map_err(undeclared)
                })
            }
            Expression::ScalarFunction(function) => {
                let ty = produced_type(expr).ok_or(Refusal::FieldType(HERE))?;
                let node = self.attach_call(function, &ty, input)?;
                let declared = field_type(&ty).ok_or(Refusal::FieldType(HERE))?;
                if compatible_result(node.1.result_type(), declared) {
                    Ok(node)
                } else {
                    Err(Refusal::ResultIncompatible(HERE))
                }
            }
            Expression::ScalarSubQuery(_) => Err(Refusal::ExpressionVariant(HERE)),
        }
    }

    /// Attach the call `function`, whose values have the type `ty`.
    fn attach_call(
        &mut self,
        function: &crate::scalar_function::ScalarFunction,
        ty: &FieldType,
        input: LogicalSchema<'_>,
    ) -> Result<(usize, BoundExpression), Refusal> {
        const HERE: Site = Site::UNLOCATED;
        let native = NativeScalar::resolved(function)
            .filter(|kind| self.registry.is_some() && (self.session || !kind.needs_session()));
        // A registered native function binds through the registry; every
        // other call uses its planned binding.
        let planned = match &function.tiforth_call {
            _ if native.is_some() => None,
            Some(Ok(planned)) => Some(planned),
            Some(Err(PlanRefusal::Catalog(error))) => {
                return Err(Refusal::CatalogRejected(HERE, error.clone()));
            }
            Some(Err(PlanRefusal::Host(rule))) => {
                return Err(Refusal::CallNotPlanned(HERE, *rule));
            }
            Some(Err(PlanRefusal::Constant(error))) => {
                return Err(Refusal::Constant(HERE, error.clone()));
            }
            None => return Err(Refusal::CallNotPlanned(HERE, PlanRule::Unplanned)),
        };
        let mut children = Vec::with_capacity(function.args.len());
        for (index, arg) in function.args.iter().enumerate() {
            self.path.push(index);
            let child = self.attach(arg, input);
            self.path.pop();
            children.push(child?);
        }
        let (ids, args): (Vec<_>, Vec<_>) = children.into_iter().unzip();
        if let Some(planned) = planned {
            return self.intern(PhysicalNode::Call(Arc::as_ptr(planned), ids), || {
                let operands = args
                    .into_iter()
                    .zip(&function.args)
                    .map(|(bound, arg)| Some((bound, produced_type(arg)?)))
                    .collect::<Option<Vec<_>>>()
                    .ok_or(Refusal::FieldType(HERE))?;
                let sig = ScalarSig::from_raw(signature(function) as i32);
                call_operands(sig, &function.args, &operands, &wire(ty))
                    .and_then(|args| BoundExpression::from_bound_call(planned.call.clone(), args))
                    .map_err(|_| Refusal::CallNotPlanned(HERE, PlanRule::OperandContract))
            });
        }
        let kind = native.ok_or(Refusal::Registry(HERE))?;
        let result = ResultType {
            sql_type: field_type(ty).ok_or(Refusal::FieldType(HERE))?,
            nullable: call_nullable(function),
        };
        let registry = self.registry.ok_or(Refusal::Registry(HERE))?;
        let call = bind_native(registry, self.capabilities, kind, function, &args, result)?;
        self.requirements = self.requirements.merge(call.requirements());
        self.intern(PhysicalNode::Native(function as *const _, ids), || {
            BoundExpression::from_bound_call(call, args).map_err(|_| Refusal::Registry(HERE))
        })
    }

    /// Attach each root at its own index; the first refusal stops the set.
    fn attach_all(
        &mut self,
        expressions: &mut [Expression],
        input: LogicalSchema<'_>,
    ) -> Result<Vec<BoundExpression>, Refusal> {
        #[cfg(any(test, feature = "tiforth-plan-check"))]
        {
            #[cfg(test)]
            let keeps_stale_plan = tests::KEEPS_STALE_PLAN.get();
            #[cfg(not(test))]
            let keeps_stale_plan = false;
            if !keeps_stale_plan {
                check_built_plans(expressions);
            }
        }
        // Only a test attaches an expression no statement planned; it gets
        // Go's default increment.
        plan_unplanned(
            expressions,
            crate::Columns::div_precision_increment(&crate::NoColumns),
        );
        expressions
            .iter()
            .enumerate()
            .map(|(index, expr)| {
                self.path = vec![index];
                self.attach(expr, input).map(|(_, bound)| bound)
            })
            .collect()
    }
}

/// What a set of expressions may bind besides the columns of its input.
#[derive(Default)]
pub struct AttachOptions<'a> {
    /// The functions the host evaluates ([`with_functions`]); without them a
    /// call to one is refused.
    pub functions: Option<&'a HostBinding>,
    /// The session's capabilities, for the outputs of a Projection and the
    /// conditions of a Selection: only they may call the host's functions
    /// that need a session.
    pub capabilities: Option<SessionCapabilities>,
    /// For a fragment that reopens: each correlated column the expressions
    /// read binds to its slot here.
    pub correlated: Option<&'a mut CorrelatedSlots>,
    /// For a binding made for a plan (#refine:#189 D1): the expressions keep
    /// their parameter markers, and each parameter or deferred constant
    /// binds as a runtime input, its slot here. Without it each binds as the
    /// value it holds.
    pub parameters: Option<&'a mut ParameterSlots>,
}

/// Attach a whole set of host expressions to one reader layout, with what
/// they require of the session. The expression slice keeps all planned
/// identities alive until the local memo is discarded.
pub fn attach(
    expressions: &mut [Expression],
    input: LogicalSchema<'_>,
    options: AttachOptions<'_>,
) -> Result<(Vec<BoundExpression>, FunctionRequirements), Refusal> {
    let mut bindings = Attachments {
        registry: Some(options.functions.unwrap_or(&BINDING)),
        session: options.capabilities.is_some(),
        correlated: options.correlated,
        parameters: options.parameters,
        capabilities: options.capabilities.unwrap_or_default(),
        ..Attachments::default()
    };
    let bound = bindings.attach_all(expressions, input)?;
    Ok((bound, bindings.requirements))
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

/// Whether a Chunk column declared `column` stores the values of a `value`
/// as they are. Go writes an output in the form its expression's type has
/// (`evalOneVec`, pkg/expression/chunk_executor.go) into the column the plan
/// declares, and never compares the two: every integer is an 8-byte word
/// whatever its sign, every DATE, DATETIME and TIMESTAMP one packed cell, and
/// a width, a scale, a precision or a collation is no part of a cell. A FLOAT
/// and a DOUBLE have cells of different widths.
fn stores(column: SqlKind, value: SqlKind) -> bool {
    use SqlKind::{Boolean, Date, DateTime, Signed, Timestamp, Unsigned, Year};
    let word = |kind| {
        matches!(
            kind,
            Signed { .. } | Unsigned { .. } | Boolean | Year { .. }
        )
    };
    let time = |kind| matches!(kind, Date | DateTime { .. } | Timestamp { .. });
    (word(column) && word(value))
        || (time(column) && time(value))
        || std::mem::discriminant(&column) == std::mem::discriminant(&value)
}

/// `bound` as a cell of a column of the type NULL: an untyped NULL is one of
/// the column's type ([`column_declaration`]).
pub fn untyped_cell(bound: BoundExpression) -> BoundExpression {
    static NULL: LazyLock<BoundExpression> = LazyLock::new(|| {
        let ty = column_declaration(&FieldType::new(FieldTypeCode::Null)).clone();
        literal(&Datum::Null, &ty).expect("a NULL string")
    });
    match bound.result_type().sql_type.kind {
        SqlKind::Null => NULL.clone(),
        _ => bound,
    }
}

/// `bound`, the values of `expr`, as output `index` of a Projection stores
/// them, declared `wire_type`. A call planned for this execution produces
/// values of this execution's type ([`plan_for_execution`]), a constant can
/// have a value past its declaration ([`constant_value`]), and a rule can put
/// an expression of another width or sign where the plan already declared the
/// column: `COUNT(*)` over a unique key is the constant 1, which Go declares
/// TINYINT UNSIGNED. The output keeps the declared type as its metadata, as
/// Go's does, and each value its own scale and width. Only an expression whose
/// values the column cannot store ([`stores`]) is refused, and the refusal
/// names the output. An untyped NULL fits every column.
pub fn output(
    index: usize,
    expr: &Expression,
    bound: BoundExpression,
    wire_type: &FieldType,
) -> Result<BoundExpression, Refusal> {
    let refuse = |refusal: Refusal| refusal.locate(&[index], expr);
    let declared = expr.static_type().and_then(field_type);
    let (Some(produced), Some(output)) = (declared, field_type(wire_type)) else {
        return Err(refuse(Refusal::FieldType(Site::UNLOCATED)));
    };
    let untyped = bound.result_type().sql_type.kind == SqlKind::Null;
    if !untyped && !stores(output.kind, produced.kind) {
        return Err(refuse(Refusal::ResultIncompatible(Site::UNLOCATED)));
    }
    let bound = match wire_type.code() {
        FieldTypeCode::Null => untyped_cell(bound),
        _ => bound,
    };
    stored(bound, &wire(wire_type))
        .map_err(|_| refuse(Refusal::ResultIncompatible(Site::UNLOCATED)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::new_function::new_function;
    use chrono::{Datelike, Timelike};
    use tidb_charset::Collation;
    use tidb_datatype::{BinaryLiteral, Decimal, MySqlDuration, MysqlEnum, MysqlSet, Time};
    use tiforth_expression::RuntimeBindings;
    use tiforth_functions::scalar::{EnumSetValue, ScalarBytes};
    use tiforth_test_expression::Programs;
    use tiforth_types::{DateTimeValue, LogicalField};

    #[test]
    fn tiforth_knows_every_protocol_number() {
        use tidb_proto::tipb::ExprType;
        use tiforth_host_binding::ExprTypeId;
        // Nothing in TiDB makes a call of it yet.
        let newer = [ScalarFuncSig::LocalMatchAgainstBoolean as i32];
        for raw in -1..=20_000 {
            assert_eq!(
                ScalarSig::from_raw(raw).is_known(),
                ScalarFuncSig::try_from(raw).is_ok() && !newer.contains(&raw),
                "scalar signature {raw}"
            );
            assert_eq!(
                ExprTypeId::from_raw(raw).is_known(),
                ExprType::try_from(raw).is_ok(),
                "expression type {raw}"
            );
        }
    }

    /// Expressions that bind nothing but the columns of their input.
    fn attach(
        expressions: &mut [Expression],
        input: LogicalSchema<'_>,
    ) -> Result<Vec<BoundExpression>, Refusal> {
        super::attach(expressions, input, AttachOptions::default()).map(|(bound, _)| bound)
    }

    thread_local! {
        /// Set while a test binds a plan it made stale on purpose, to see the
        /// route refuse it; the built-plan check would stop it first.
        pub(super) static KEEPS_STALE_PLAN: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
        /// How many times this thread offered a call to the shared binding.
        pub(super) static BINDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// A statement with no flags, in UTC at the epoch.
    fn statement() -> tiforth_functions::statement::StatementContext {
        statement_with_flags(0)
    }

    /// The same statement with the `flags` of a pushed request.
    fn statement_with_flags(flags: u64) -> tiforth_functions::statement::StatementContext {
        use tiforth_functions::statement::StatementInstant;
        use tiforth_host_binding::{settings_from_dag, WireDagSettings};
        let settings = settings_from_dag(&WireDagSettings {
            flags,
            sql_mode: 0,
            div_precision_increment: None,
            max_allowed_packet: None,
            time_zone: CivilTimeZone::UTC,
            now: StatementInstant::from_unix(0, 0).unwrap(),
        });
        settings.unwrap().try_into().unwrap()
    }

    #[test]
    fn execution_zone_checks_offset_seconds() {
        let fixed = |offset_secs| SessionTimeZone::Fixed {
            name: Cow::Borrowed(""),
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

    fn location(name: &str) -> Location {
        Location::load(name).unwrap()
    }

    /// The TIMESTAMP key of a civil time in `zone`.
    fn timestamp_key(zone: CivilTimeZone, civil: chrono::NaiveDateTime) -> Option<u64> {
        zone.timestamp_key(DateTimeValue::from_packed(pack(civil), 0).unwrap())
    }

    fn pack(civil: chrono::NaiveDateTime) -> u64 {
        (u64::from(civil.year() as u32 * 13 + civil.month()) << 46)
            | (u64::from(civil.day()) << 41)
            | (u64::from(civil.hour()) << 36)
            | (u64::from(civil.minute()) << 30)
            | (u64::from(civil.second()) << 24)
    }

    #[test]
    fn a_plan_binds_without_the_hosts_functions() {
        with_functions(|registry| {
            for kind in NativeScalar::ALL {
                assert!(!registry.contains(kind.name()), "{}", kind.name());
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn a_zone_is_one_value() {
        let zone = |zone| execution_zone(zone).unwrap();
        let named = |name| zone(SessionTimeZone::Named(location(name)));
        assert_eq!(named("America/New_York"), named("America/New_York"));
        assert_ne!(named("America/New_York"), named("America/Los_Angeles"));
        assert_eq!(zone(SessionTimeZone::Local), zone(SessionTimeZone::Local));
        assert_ne!(zone(SessionTimeZone::Local), named("America/New_York"));
    }

    /// The rules of Los Angeles are the same in every table since 1970: around
    /// each change of its clocks, the skipped and the repeated hour included,
    /// the host's rules and the table of TiForth give the same keys.
    #[test]
    fn host_rules_agree_with_the_table_around_every_change() {
        let name = "America/Los_Angeles";
        let (host, table) = (
            execution_zone(SessionTimeZone::Named(location(name))).unwrap(),
            CivilTimeZone::named(name).unwrap(),
        );
        let rules = HostRules(Some(location(name)));
        let (mut changes, mut skipped) = (0, 0);
        let hour = 3600;
        // The hours of 1970 to 2037.
        for hours in 1..(68 * 365 + 17) * 24 {
            let change = hours * hour;
            let before = rules.offset_at(change - 1);
            if before == rules.offset_at(change) {
                continue;
            }
            changes += 1;
            let clock = change + i64::from(before);
            for quarter in -8..=8 {
                for second in -1..=1 {
                    let civil = clock + quarter * 900 + second;
                    let civil = chrono::DateTime::from_timestamp(civil, 0).unwrap();
                    let key = timestamp_key(host, civil.naive_utc());
                    assert_eq!(key, timestamp_key(table, civil.naive_utc()), "{civil}");
                    skipped += usize::from(key.is_none());
                }
            }
        }
        assert_eq!(changes, 2 * 68);
        assert_ne!(skipped, 0);
    }

    /// Vancouver stays on summer time from 2026-11-01 in tables of 2026 and
    /// later, and not in older ones: whichever the host has, TiForth agrees.
    #[test]
    fn host_rules_are_those_of_native_operators() {
        let zone = location("America/Vancouver");
        let bound = execution_zone(SessionTimeZone::Named(zone)).unwrap();
        for (month, day) in [(10, 31), (11, 2)] {
            let civil = chrono::NaiveDate::from_ymd_opt(2026, month, day)
                .and_then(|date| date.and_hms_opt(12, 0, 0))
                .unwrap();
            let native = tidb_go_zoneinfo::date(&zone, civil).naive_utc();
            assert_eq!(timestamp_key(bound, civil), Some(pack(native)), "{civil}");
        }
    }

    struct Context;
    impl tidb_exprctx::Columns for Context {
        fn get(&self, _: &[tidb_ast::Name]) -> Option<Datum> {
            None
        }
    }

    #[test]
    fn strings_of_the_default_width_use_the_planners_wire_width() {
        // Go ToPBFieldType converts the default uint32 maximum to -1.
        for code in [FieldTypeCode::Json, FieldTypeCode::LongBlob] {
            let mut ty = FieldType::new(code);
            let (width, scale) = code.get_default_field_length_and_decimal();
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
        for code in [FieldTypeCode::Varchar, FieldTypeCode::VarString] {
            let mut ty = FieldType::new(code);
            ty.set_flen(i64::from(u32::MAX));
            assert_eq!(wire_field(&ty).flen, -1);
        }
        let mut vector = FieldType::new(FieldTypeCode::VectorFloat32);
        vector.set_flen(i64::from(u32::MAX));
        assert_eq!(wire_field(&vector).flen, i32::MIN);
    }

    /// The NOT NULL of a type that holds a NULL is the plan's alone, and what
    /// is made of such a value holds one too.
    #[test]
    fn a_type_that_holds_a_null_is_declared_nullable() {
        let mut variable = FieldType::new(FieldTypeCode::LongLong);
        variable.add_flags(FieldTypeFlags::NOT_NULL);
        let column = variable.clone();
        assert!(!nullable(&column));
        variable.set_holds_null();
        assert!(nullable(&variable) && variable.has_flag(FieldTypeFlags::NOT_NULL));
        for types in [[&variable, &column], [&column, &variable]] {
            let merged = tidb_datatype::agg_field_type(&types.map(FieldType::clone));
            assert!(nullable(&merged) && merged.has_flag(FieldTypeFlags::NOT_NULL));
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
        let mut expr = new_function(
            &Context,
            "lt",
            FieldType::new(FieldTypeCode::Unspecified),
            args.into(),
        )
        .unwrap();
        plan_unplanned(std::slice::from_mut(&mut expr), 4);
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
        assert!(matches!(
            attach(&mut expressions, schema),
            Err(Refusal::ExpressionVariant(_)),
        ));
        let mut correlated = CorrelatedSlots::default();
        let (bound, _) = super::attach(
            &mut expressions,
            schema,
            AttachOptions {
                correlated: Some(&mut correlated),
                ..AttachOptions::default()
            },
        )
        .unwrap();
        let program = Programs::from_bound(&bound, schema).unwrap();
        let cells = correlated.resolve(&expressions).unwrap();
        left.bind(Datum::new_bytes_datum(vec![0, 255]));
        right.bind(Datum::new_string_datum(b"right".to_vec()));
        let first = cells.snapshot().unwrap();
        left.bind(Datum::new_string_datum(b"next".to_vec()));
        right.bind(Datum::Null);
        let second = cells.snapshot().unwrap();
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
    fn a_correlated_float_is_the_double_go_evaluates() {
        let column = CorrelatedColumn::with_value(
            Column::new(10, FieldType::new(FieldTypeCode::Float)),
            Datum::Float32(1.25),
        );
        let mut correlated = CorrelatedSlots::default();
        assert_eq!(correlated.slot(&column).unwrap().0, 0);
        // Each build reads the cell its own plan gives the column.
        let rebuilt = CorrelatedColumn::with_value(column.column.clone(), Datum::Float32(2.5));
        for (column, expected) in [(column, 1.25), (rebuilt, 2.5)] {
            let cells = correlated
                .resolve([&Expression::CorrelatedColumn(column)])
                .unwrap();
            assert_eq!(cells.snapshot().unwrap(), [Scalar::F64(Some(expected))]);
        }
    }

    /// Every kind of value a TiDB constant, a parameter or a cell of an outer
    /// row has, as Go evaluates it under its declaration.
    #[test]
    fn each_value_a_datum_holds_has_its_sql_value() {
        use FieldTypeCode::*;
        let declared = FieldType::new;
        let decimal = |flen, scale| {
            let mut ty = FieldType::new(NewDecimal);
            ty.set_flen(flen);
            ty.set_decimal(scale);
            ty
        };
        let bytes = |value: &[u8]| Scalar::OwnedBytes(value.to_vec().into());
        let owned = |value: &[u8]| ScalarBytes::Owned(value.to_vec().into());
        let named = |number, name: &[u8]| EnumSetValue {
            number,
            label: owned(name),
        };
        let unsigned = declared(LongLong).with_added_flags(FieldTypeFlags::UNSIGNED);
        let members = |code| declared(code).with_elems(["a", "b"]);
        let mut bit = declared(Bit);
        bit.set_flen(9);
        let real = f64::from(1.1_f32);
        let json = tidb_datatype::BinaryJSON::parse("1").unwrap();
        let vector = tidb_datatype::VectorFloat32::must_create(vec![1.5, -0.0]);
        let mut time = declared(Duration);
        time.set_decimal(0);
        let duration = MySqlDuration::new(1, 0, 0, 0, 0).unwrap();
        // `TIDB_PARSE_TSO` declares DATETIME(0) and returns DATETIME(6).
        let packed = ((1970 * 13 + 1) << 46) | (1 << 41) | 1_000;
        let parsed = Time::from_packed_uint(packed, TimeType::DateTime, 6).unwrap();
        let mut seconds = declared(Datetime);
        seconds.set_decimal(0);
        let micros = DateTimeValue::from_cell(packed, SqlKind::DateTime { fsp: 6 }).unwrap();
        for (value, ty, expected) in [
            (Datum::Int(-5), declared(LongLong), Scalar::I64(Some(-5))),
            (Datum::UInt(u64::MAX), unsigned, Scalar::U64(Some(u64::MAX))),
            // An integer its declared width does not hold.
            (Datum::Int(300), declared(Tiny), Scalar::I64(Some(300))),
            (Datum::Int(2024), declared(Year), Scalar::I64(Some(2024))),
            (
                Datum::Int(20_240_229),
                declared(Year),
                Scalar::I64(Some(20_240_229)),
            ),
            // Go evaluates a FLOAT as a double.
            (
                Datum::Float32(real),
                declared(Float),
                Scalar::F64(Some(real)),
            ),
            (Datum::Real(1.1), declared(Float), Scalar::F64(Some(1.1))),
            (Datum::Real(1.1), declared(Double), Scalar::F64(Some(1.1))),
            (
                Datum::new_decimal(Decimal::from_literal("-3.25")),
                decimal(10, 4),
                Scalar::Decimal {
                    coefficient: "-32500".parse().unwrap(),
                    scale: 4,
                },
            ),
            (
                Datum::new_string_datum("str"),
                declared(VarString),
                bytes(b"str"),
            ),
            (
                Datum::new_bytes_datum(vec![0, 255]),
                declared(Blob),
                bytes(&[0, 255]),
            ),
            (
                Datum::BinaryLiteral(BinaryLiteral::from_uint(65, None)),
                declared(VarString),
                bytes(b"A"),
            ),
            (
                Datum::Bit(BinaryLiteral::from_uint(257, None)),
                bit,
                Scalar::Bit(owned(&[1, 1])),
            ),
            (
                Datum::Duration(duration),
                time,
                Scalar::Duration {
                    nanoseconds: 3_600_000_000_000,
                    fsp: 0,
                },
            ),
            (Datum::Time(parsed), seconds, Scalar::DateTime(Some(micros))),
            (
                Datum::Enum(MysqlEnum::new("b", 2), Collation::Binary),
                members(Enum),
                Scalar::Enum(named(2, b"b")),
            ),
            (
                Datum::Enum(MysqlEnum::new("b", 2), Collation::Binary),
                members(Enum).with_added_flags(FieldTypeFlags::ENUM_SET_AS_INT),
                Scalar::I64(Some(2)),
            ),
            (
                Datum::Set(MysqlSet::new("a,b", 3), Collation::Binary),
                members(Set),
                Scalar::Set(named(3, b"a,b")),
            ),
            (
                Datum::Json(json.clone()),
                declared(Json),
                Scalar::Json(owned(&json.encoded())),
            ),
            (
                Datum::VectorFloat32(vector),
                declared(VectorFloat32),
                Scalar::OwnedVectorFloat32(vec![1.5, -0.0].into()),
            ),
        ] {
            let (sql_type, scalar) = constant_value(&value, &ty).unwrap();
            assert_eq!(scalar, expected, "{value:?}");
            let input = constant_type(&value, &ty).unwrap();
            let bound = ResultType {
                sql_type,
                nullable: false,
            };
            assert_eq!(input, (bound, scalar.physical_layout()), "{value:?}");
            assert_eq!(input_value(&value, &ty, input).unwrap(), expected);
            // NULL has the declared type, and is no value of this input.
            let (null_type, null) = constant_type(&Datum::Null, &ty).unwrap();
            assert!(null_type.nullable, "{value:?}: {null:?}");
            assert!(input_value(&Datum::Null, &ty, input).is_err());
        }
        // The type NULL has no other value.
        let (sql_type, null) = constant_value(&Datum::Int(1), &declared(Null)).unwrap();
        assert_eq!(sql_type.kind, SqlKind::Null);
        assert!(null.is_null());
        // No plan holds these.
        for (value, ty) in [
            (Datum::new_string_datum("1"), declared(LongLong)),
            (Datum::Int(1), declared(Double)),
            (Datum::MaxValue, declared(LongLong)),
        ] {
            assert!(constant_value(&value, &ty).is_err(), "{value:?}");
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

    /// The index names the slot, for a virtual column and for one column the
    /// reader hands up twice too.
    #[test]
    fn a_column_reads_the_slot_of_its_index() {
        let bigint = FieldType::new(FieldTypeCode::LongLong);
        let double = FieldType::new(FieldTypeCode::Double);
        let fields = [(0, &bigint), (1, &bigint), (2, &double)].map(|(id, ty)| LogicalField {
            id,
            name: "",
            sql_type: field_type(ty).unwrap(),
            nullable: true,
        });
        let input = LogicalSchema::new(&fields).unwrap();
        let mut column = Column::new(10, bigint);
        for virtual_expr in [None, Some(Expression::Column(column.clone()))] {
            column.virtual_expr = virtual_expr.map(Box::new);
            for index in 0..2 {
                column.index = index;
                assert_eq!(slot(&column, input).unwrap(), index as usize);
            }
        }
        for (index, expected) in [
            (-1, SlotRule::Index),
            (3, SlotRule::Index),
            (2, SlotRule::Declaration),
        ] {
            column.index = index;
            match slot(&column, input) {
                Err(Refusal::ColumnSlot(_, rule)) => assert_eq!(rule, expected, "{index}"),
                other => panic!("{index}: {other:?}"),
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
        let (id, bound) = bindings.attach(&expr, input).unwrap();
        assert!(output(0, &expr, bound, &wire).is_ok());
        let cloned = expr.clone();
        assert_eq!(bindings.attach(&cloned, input).unwrap().0, id);
        // A rewritten clone of that same planned call is not the same producer.
        if let Expression::ScalarFunction(ref mut function) = expr {
            function.args.swap(0, 1);
        }
        assert_ne!(bindings.attach(&expr, input).unwrap().0, id);

        // The bridge is usable without Projection or a MySQL result writer.
        let roots = attach(&mut [cloned, expr.clone()], input).unwrap();
        let program = Programs::from_bound(&roots, input).unwrap();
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
        let refusal = attach(&mut [expr], LogicalSchema::new(&changed).unwrap());
        KEEPS_STALE_PLAN.set(keeps);
        let refusal = refusal.unwrap_err();
        assert!(
            matches!(refusal, Refusal::CallNotPlanned(ref site, PlanRule::OperandContract)
                if site.path == ExprPath(vec![0])),
            "{refusal}"
        );
    }

    fn decimal_constant(text: &str, flen: i64, scale: i64) -> Constant {
        let mut ty = FieldType::new(FieldTypeCode::NewDecimal);
        ty.set_flen(flen);
        ty.set_decimal(scale);
        Constant::new(Datum::new_decimal(Decimal::from_literal(text)), ty)
    }

    /// Go pads a DECIMAL to its declaration and never rounds it to it.
    #[test]
    fn a_decimal_constant_keeps_the_digits_it_has() {
        let value = |text, flen, scale| {
            let constant = decimal_constant(text, flen, scale);
            constant_value(&constant.value, constant.ret_type.as_ref().unwrap())
                .unwrap()
                .1
        };
        for (text, flen, scale, coefficient) in [("3.25", 10, 4, "32500"), ("-3.25", 3, 2, "-325")]
        {
            assert_eq!(
                value(text, flen, scale),
                Scalar::Decimal {
                    coefficient: coefficient.parse().unwrap(),
                    scale: scale as u8,
                }
            );
        }
        // More fraction digits, and more integer digits, than declared.
        for (text, flen, scale) in [("3.255", 10, 2), ("123.45", 4, 2)] {
            let decimal = Decimal::from_literal(text).to_my_decimal();
            assert_eq!(
                value(text, flen, scale),
                Scalar::DecimalIntermediate(decimal_words(&decimal).unwrap())
            );
        }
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

    /// The outputs of `row` in a SELECT, where a cut value is a warning, and
    /// the codes it warned with.
    fn execute_in_statement<'a>(
        program: &'a Programs,
        row: &[Scalar<'a>],
    ) -> (Vec<Scalar<'a>>, Vec<u16>) {
        let statement = statement_with_flags(
            tiforth_types::statement::pushdown_flags::FLAG_TRUNCATE_AS_WARNING,
        );
        let mut codes = Vec::new();
        let mut context = tiforth_functions::scalar::EvalContext {
            statement: &statement,
            report: &mut |_, _, condition: tiforth_types::statement::RenderedCondition<'_>| {
                codes.push(condition.template.mysql_code);
                Ok(())
            },
        };
        let values = program
            .execute_row_with_context(row, 0, &mut context)
            .unwrap();
        (values, codes)
    }

    fn special_form(name: &str, args: Vec<Expression>) -> Expression {
        let mut expr = new_function(
            &Context,
            name,
            FieldType::new(FieldTypeCode::Unspecified),
            args,
        )
        .unwrap();
        plan_unplanned(std::slice::from_mut(&mut expr), 4);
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
            Err(PlanRefusal::Constant(error)) => panic!("malformed constant: {error:?}"),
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
        let mut built = build();
        assert_eq!(plans(&built), ["None", "None"]);
        plan_unplanned(std::slice::from_mut(&mut built), 4);
        assert!(!planned_call(&built).result_type().nullable);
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
        plan_unplanned(std::slice::from_mut(&mut plus), 4);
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

    /// An operand whose text is not UTF-8 binds like any other: Go prints
    /// its bytes in the overflow text, the host U+FFFD in their place.
    #[test]
    fn an_operand_text_that_is_not_utf8_binds_and_renders() {
        use FieldTypeCode::{LongLong, VarString};
        let constant =
            |value, code| Expression::Constant(Constant::new(value, FieldType::new(code)));
        // 22 three-byte characters: the 64-byte cut splits the 22nd.
        let cut = "一二三四五六七八九十一二三四五六七八九十一二".to_owned();
        assert_eq!(cut.len(), 66);
        for (value, expected) in [
            (Datum::Bytes(vec![b'a', 0xff]), "a\u{fffd}".to_owned()),
            (
                Datum::new_string_datum(cut.as_str()),
                format!("{}\u{fffd}...(len:66)", &cut[..63]),
            ),
            (Datum::new_string_datum(&cut[..63]), cut[..63].to_owned()),
        ] {
            let operand = constant(value, VarString);
            let unspecified = || FieldType::new(FieldTypeCode::Unspecified);
            let concat = vec![special_form_column(3, 2, VarString, true), operand];
            let concat = new_function(&Context, "concat", unspecified(), concat).unwrap();
            let length = new_function(&Context, "length", unspecified(), vec![concat]).unwrap();
            let plus = vec![special_form_column(2, 1, LongLong, true), length];
            let mut plus = new_function(&Context, "plus", unspecified(), plus).unwrap();
            plan_unplanned(std::slice::from_mut(&mut plus), 4);
            let Expression::ScalarFunction(function) = &plus else {
                panic!("expected PLUS")
            };
            let Some(Ok(planned)) = &function.tiforth_call else {
                panic!("PLUS was not planned: {:?}", function.tiforth_call)
            };
            assert_eq!(
                planned.operand_text.as_ref().unwrap().render(),
                Some(format!("(Column#2 + length(concat(Column#3, {expected})))"))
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
            assert_eq!(bound.result_type().sql_type, field_type(declared).unwrap());
        }
        // A non-NULL last argument makes IFNULL and COALESCE NOT NULL.
        assert!(!planned_call(&roots[2]).result_type().nullable);
        assert!(!planned_call(&roots[3]).result_type().nullable);
        let fields = special_form_input();
        let input = LogicalSchema::new(&fields).unwrap();
        let mut roots = roots;
        let bound = attach(&mut roots, input).unwrap();
        let program = Programs::from_bound(&bound, input).unwrap();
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

    /// `IF(c, -7, 11)` with the types of its result and its second value.
    fn if_int(result: &FieldType, second: Expression) -> Expression {
        use crate::scalar_function::{PbBuiltin, ScalarFunction};

        let args = vec![
            special_form_column(1, 0, FieldTypeCode::LongLong, true),
            Expression::Constant(Constant::new(Datum::Int(-7), result.clone())),
            second,
        ];
        let function = ScalarFunction::from_pb(
            PbBuiltin::get_signature_by_pb(ScalarFuncSig::IfInt).unwrap(),
            result.clone(),
            args,
        )
        .unwrap();
        let mut expr = Expression::ScalarFunction(function.into());
        plan_unplanned(std::slice::from_mut(&mut expr), 4);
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
        let eleven = Expression::Constant(Constant::new(Datum::Int(11), signed.clone()));
        let refused = if_int(&FieldType::new(FieldTypeCode::Long), eleven);
        let Expression::ScalarFunction(call) = &refused else {
            unreachable!()
        };
        let Some(Err(PlanRefusal::Catalog(first))) = &call.tiforth_call else {
            unreachable!()
        };
        let first = first.as_ref();
        assert_eq!(first.signature(), "ifint");
        assert_eq!(first.cause(), Some(SignatureError::TypeMismatch));

        // Neither binder returns an executable plan for the second root.
        for projection in [false, true] {
            let mut bytes = FieldType::new(FieldTypeCode::VarString);
            bytes.set_collation_name("binary");
            let mut roots = [
                refused.clone(),
                Expression::Constant(Constant::new(Datum::new_bytes_datum(vec![1]), bytes)),
            ];
            let options = AttachOptions {
                capabilities: projection.then(SessionCapabilities::default),
                ..AttachOptions::default()
            };
            let refusal = super::attach(&mut roots, input, options).unwrap_err();
            assert_eq!(refusal.site().path, ExprPath(vec![0]));
            assert_eq!(refusal.catalog_error(), Some(first));
        }
    }

    /// Go declares DECIMAL there, so the host makes this refusal an error.
    #[test]
    fn a_signed_result_over_a_bigint_unsigned_value_is_no_plan() {
        let signed = FieldType::new(FieldTypeCode::LongLong);
        let unsigned = |ty: &FieldType| ty.clone().with_added_flags(FieldTypeFlags::UNSIGNED);
        let eleven = |ty| Expression::Constant(Constant::new(Datum::UInt(11), ty));
        let fields = [LogicalField {
            id: 1,
            name: "c",
            sql_type: field_type(&signed).unwrap(),
            nullable: true,
        }];
        let input = LogicalSchema::new(&fields).unwrap();
        let mut expr = if_int(&signed, eleven(unsigned(&signed)));
        let refusal = attach(std::slice::from_mut(&mut expr), input).unwrap_err();
        assert!(
            matches!(refusal, Refusal::CallNotPlanned(ref site, PlanRule::BranchSign)
                if site.path == ExprPath(vec![0])),
            "{refusal}"
        );
        // A BIGINT holds every value of a narrower one.
        let narrow = unsigned(&FieldType::new(FieldTypeCode::Long));
        let mut expr = if_int(&signed, eleven(narrow));
        attach(std::slice::from_mut(&mut expr), input).unwrap();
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

    /// The digits of 1/6 and their count after the point.
    fn sixth(digits: u8) -> (String, u8) {
        (format!("1{}", "6".repeat(usize::from(digits) - 1)), digits)
    }

    /// The coefficient and the scale of a DECIMAL output.
    fn quotient(output: &Scalar<'_>) -> (String, u8) {
        match output {
            Scalar::Decimal { coefficient, scale } => (coefficient.to_string(), *scale),
            Scalar::DecimalIntermediate(value) => (
                value.coefficient().unwrap().to_string(),
                value.words().unwrap().2,
            ),
            other => panic!("not a DECIMAL: {other:?}"),
        }
    }

    /// Go declares a quotient at the dividend's scale plus the increment, at
    /// most 30, and divides with the increment itself. At 30 the declared
    /// scales no longer tell it: 1/6 has 36 digits under 4 and 63 under 30.
    #[test]
    fn decimal_division_uses_the_statements_increment() {
        use crate::scalar_function::{PbBuiltin, ScalarFunction};

        for (increment, dividend_scale, scale, digits) in [
            (4, 5, 9, 9),
            (8, 1, 9, 9),
            (30, 0, 30, 36),
            (4, 28, 30, 36),
            (30, 28, 30, 63),
        ] {
            let mut result = FieldType::new(FieldTypeCode::NewDecimal);
            result.set_flen(30 + scale);
            result.set_decimal(scale);
            let args = vec![
                Expression::Constant(decimal_constant("1", 30, dividend_scale)),
                Expression::Constant(decimal_constant("6", 10, 0)),
            ];
            let function = ScalarFunction::from_pb(
                PbBuiltin::get_signature_by_pb(ScalarFuncSig::DivideDecimal).unwrap(),
                result,
                args,
            )
            .unwrap();
            let input = LogicalSchema::new(&[]).unwrap();
            let mut roots = [Expression::ScalarFunction(function.into())];
            plan_unplanned(&mut roots, increment);
            let roots = attach(&mut roots, input).unwrap();
            let program = Programs::from_bound(&roots, input).unwrap();
            assert_eq!(
                quotient(&program.execute_row(&[]).unwrap()[0]),
                sixth(digits),
                "increment {increment} over scale {dividend_scale}",
            );
        }
    }

    /// Go keeps the types of a cached plan and divides with the increment of
    /// the execution: one under another increment binds its own.
    #[test]
    fn a_cached_division_follows_the_increment_of_each_execution() {
        struct Increment(u32);
        impl tidb_exprctx::Columns for Increment {
            fn get(&self, _: &[tidb_ast::Name]) -> Option<Datum> {
                None
            }
            fn div_precision_increment(&self) -> u32 {
                self.0
            }
        }
        let six = || Expression::Constant(decimal_constant("6", 1, 0));
        let execute = |expr: &mut Expression, increment| {
            plan_for_execution(std::slice::from_mut(expr), &Increment(increment)).unwrap();
        };

        let (d, _) = decimal_column();
        let mut expr = special_form("div", vec![d, six()]);
        execute(&mut expr, 4);
        assert!(plan_of(&expr).is_ok() && !planned_for_execution(&expr));
        for _ in 0..2 {
            execute(&mut expr, 10);
            assert!(plan_of(&expr).is_ok());
        }
        execute(&mut expr, 4);
        assert!(plan_of(&expr).is_ok());

        let mut ty = FieldType::new(FieldTypeCode::NewDecimal);
        ty.set_flen(30);
        ty.set_decimal(28);
        let field = LogicalField {
            id: 1,
            name: "x",
            sql_type: field_type(&ty).unwrap(),
            nullable: true,
        };
        let mut column = Column::new(1, ty);
        column.index = 0;
        let mut expr = special_form("div", vec![Expression::Column(column), six()]);
        let fields = [field];
        let input = LogicalSchema::new(&fields).unwrap();
        let one = [Scalar::Decimal {
            coefficient: format!("1{}", "0".repeat(28)).parse().unwrap(),
            scale: 28,
        }];
        for (increment, digits) in [(4, 36), (30, 63), (4, 36)] {
            execute(&mut expr, increment);
            let bound = attach(std::slice::from_mut(&mut expr.clone()), input).unwrap();
            let program = Programs::from_bound(&bound, input).unwrap();
            assert_eq!(
                quotient(&program.execute_row(&one).unwrap()[0]),
                sixth(digits),
                "increment {increment}",
            );
        }
    }

    /// Check that `output` is `coefficient` at `scale`. A product keeps its
    /// working form, whose integer words can have leading zeros.
    #[track_caller]
    fn assert_decimal(output: &Scalar<'_>, coefficient: &str, scale: u8) {
        let coefficient = coefficient.parse().unwrap();
        let Scalar::DecimalIntermediate(working) = output else {
            assert_eq!(*output, Scalar::Decimal { coefficient, scale });
            return;
        };
        let expected =
            tiforth_types::DecimalIntermediate::from_fitted(coefficient, scale, working.layout())
                .unwrap();
        let number = |value| tiforth_types::DecimalNumber::from(value).key();
        assert_eq!(number(*working), number(expected), "{working:?}");
        assert_eq!(
            (working.fraction_digits(), working.result_scale()),
            (scale, scale)
        );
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
    /// `run` ran. Other tests plan the same calls on their own threads.
    fn bindings_during(call: &str, value: &str, run: impl FnOnce()) -> usize {
        let before = execution_plans().len();
        run();
        let this = std::thread::current().id();
        EXECUTION_PLANS.lock().unwrap()[before..]
            .iter()
            .filter(|(thread, text)| {
                *thread == this && text.starts_with(call) && text.contains(value)
            })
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
                let bound = attach(std::slice::from_mut(&mut copy), input).unwrap();
                let program = Programs::from_bound(&bound, input).unwrap();
                let mut texts = vec![];
                let statement = statement();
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
        let value = Datum::new_decimal(Decimal::from_literal(text));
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
        parameter.replace_cached_value(Datum::new_decimal(Decimal::from_literal(text)));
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
            let bound = attach(std::slice::from_mut(&mut copy), input).unwrap();
            assert!(
                output(0, &copy, bound[0].clone(), &declared).is_ok(),
                "{value}"
            );
            let program = Programs::from_bound(&bound, input).unwrap();
            let row = [Scalar::Decimal {
                coefficient: "150".parse().unwrap(),
                scale: 2,
            }];
            let values = program.execute_row(&row).unwrap();
            assert_eq!(values.len(), 1, "{value}");
            assert_decimal(&values[0], product, scale as u8);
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
        let (bound, _) = super::attach(
            std::slice::from_mut(&mut planned),
            input,
            AttachOptions {
                parameters: Some(&mut slots),
                ..AttachOptions::default()
            },
        )
        .unwrap_or_else(|refusal| panic!("the parameter operand binds: {refusal:?}"));
        assert!(!slots.is_empty());
        let program = Programs::from_bound(&bound, input).unwrap();
        let values = slots.values(&[std::slice::from_ref(&expr)]).unwrap();
        let row = [Scalar::Decimal {
            coefficient: "150".parse().unwrap(),
            scale: 2,
        }];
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
        assert_eq!(output.len(), 1);
        assert_decimal(&output[0], "18750", 4);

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
            parameter.replace_cached_value(Datum::new_decimal(Decimal::from_literal(value)));
            let mut root = Expression::Constant(parameter.clone());
            root.detach_parameter_markers();
            let input = LogicalSchema::new(&[]).unwrap();
            let bound = attach(std::slice::from_mut(&mut root), input).unwrap();
            assert!(
                output(0, &root, bound[0].clone(), &declared).is_ok(),
                "{value}"
            );
            let program = Programs::from_bound(&bound, input).unwrap();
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
            fn get(&self, _: &[tidb_ast::Name]) -> Option<Datum> {
                None
            }
            fn get_param_value(&self, order: usize) -> Result<Datum, crate::EvalError> {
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
        plan_unplanned(std::slice::from_mut(&mut unix), 4);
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
        let bound = attach(std::slice::from_mut(&mut copy), input).unwrap();
        let declared = expr.static_type().unwrap().clone();
        assert!(output(0, &copy, bound[0].clone(), &declared).is_ok());
    }

    /// A constant that is not a parameter binds at its declared type, at a
    /// root and below a call, whatever scale its value has: Go pads a
    /// DECIMAL constant to its type (`adjustDecimal`), so
    /// `SELECT CAST(1.5 AS DECIMAL(10,2))` gives `1.50` (#refine:#172). A call
    /// folded over a parameter has the scale of its value, also once the
    /// executor's copy detached it: `? + 1`, planned for 1.25, gives `2.5`
    /// for 1.5.
    #[test]
    fn a_constant_that_is_no_parameter_keeps_its_declared_type() {
        let mut ty = FieldType::new(FieldTypeCode::NewDecimal);
        ty.set_flen(10);
        ty.set_decimal(2);
        let narrow = Datum::new_decimal(Decimal::from_literal("1.5"));
        let literal = Constant::new(narrow.clone(), ty.clone());
        let mut deferred = Constant::new(narrow, ty.clone());
        deferred.deferred_expr = Some(Box::new(Expression::Constant(decimal_parameter("1.5"))));
        for (constant, coefficient, scale) in [(literal, "150", 2), (deferred, "15", 1)] {
            let mut root = Expression::Constant(constant);
            root.detach_parameter_markers();
            let Expression::Constant(c) = &root else {
                unreachable!()
            };
            assert_eq!(parameter_type(c).is_some(), scale == 1);
            let input = LogicalSchema::new(&[]).unwrap();
            let bound = attach(std::slice::from_mut(&mut root), input).unwrap();
            assert!(output(0, &root, bound[0].clone(), &ty).is_ok());
            let program = Programs::from_bound(&bound, input).unwrap();
            assert_eq!(
                program.execute_row(&[]).unwrap(),
                [Scalar::Decimal {
                    coefficient: coefficient.parse().unwrap(),
                    scale,
                }]
            );
        }
    }

    /// A folded deferred division keeps more digits than its DECIMAL scale
    /// declares. The input binds at the type of the value, which holds them,
    /// and an execution with another value, or with NULL, does not share the
    /// binding.
    #[test]
    fn a_deferred_value_past_its_declaration_binds_with_every_digit() {
        let mut deferred = decimal_constant("0.625", 6, 2);
        deferred.deferred_expr = Some(Box::new(Expression::Constant(decimal_parameter("1.25"))));
        let declared = deferred.ret_type.as_deref().cloned().unwrap();
        for (value, scale) in [(Some("0.625"), 3), (Some("1.25"), 2), (None, 2)] {
            let datum = value.map_or(Datum::Null, |text| {
                Datum::new_decimal(Decimal::from_literal(text))
            });
            let ty = match value {
                Some(_) => tidb_datatype::infer_param_type_from_datum(&datum),
                None => declared.clone(),
            };
            deferred.replace_cached_value(datum);
            let mut root = [Expression::Constant(deferred.clone())];
            let mut types = Vec::new();
            parameter_types(&root, &mut types);
            let sql_type = field_type(&ty).unwrap();
            assert!(matches!(sql_type.kind, SqlKind::Decimal { scale: s, .. } if s == scale));
            let nullable = value.is_none();
            let expected = ResultType { sql_type, nullable };
            let expected = Some((expected, PhysicalLayout::Default));
            assert_eq!(types, [(-1, expected)], "{value:?}");
            let schema = LogicalSchema::new(&[]).unwrap();
            let mut slots = ParameterSlots::default();
            let options = AttachOptions {
                parameters: Some(&mut slots),
                ..AttachOptions::default()
            };
            let (bound, _) = super::attach(&mut root, schema, options).unwrap();
            // A NULL is a literal of the binding and no input.
            assert_eq!(slots.is_empty(), value.is_none());
            let program = Programs::from_bound(&bound, schema).unwrap();
            let parameters = slots.values(&[&root]).unwrap();
            let values = program
                .execute_row_with_bindings(
                    &[],
                    RuntimeBindings {
                        parameters: &parameters,
                        correlated: &[],
                    },
                    0,
                    None,
                )
                .unwrap();
            assert_eq!(values, [constant_value(&deferred.value, &ty).unwrap().1]);
        }
    }

    /// A call over a deferred constant whose value is NULL in one execution:
    /// it binds over the NULL, and again over a value.
    #[test]
    fn a_deferred_null_binds_its_call_over_null() {
        let mut deferred = Constant::new(Datum::Int(7), FieldType::new(FieldTypeCode::LongLong));
        deferred.deferred_expr = Some(Box::new(Expression::Constant(deferred.clone())));
        let mut expr = special_form(
            "plus",
            vec![
                special_form_column(1, 0, FieldTypeCode::LongLong, true),
                Expression::Constant(deferred),
            ],
        );
        let fields = special_form_input();
        let input = LogicalSchema::new(&fields[..1]).unwrap();
        for (value, sum, binds) in [
            (Datum::Int(7), Some(9), 1),
            (Datum::Null, None, 1),
            (Datum::Int(8), Some(10), 0),
        ] {
            let Expression::ScalarFunction(function) = &mut expr else {
                panic!("expected plus");
            };
            let Expression::Constant(deferred) = &mut function.args[1] else {
                panic!("expected the deferred constant");
            };
            deferred.replace_cached_value(value.clone());
            let before = BINDS.get();
            plan_for_execution(std::slice::from_mut(&mut expr), &Context).unwrap();
            assert_eq!(BINDS.get() - before, binds, "{value:?}");
            let mut slots = ParameterSlots::default();
            let options = AttachOptions {
                parameters: Some(&mut slots),
                ..AttachOptions::default()
            };
            let mut planned = expr.clone();
            let (bound, _) =
                super::attach(std::slice::from_mut(&mut planned), input, options).unwrap();
            assert_eq!(slots.is_empty(), value.is_null());
            let parameters = slots.values(&[std::slice::from_ref(&expr)]).unwrap();
            let program = Programs::from_bound(&bound, input).unwrap();
            let row = program
                .execute_row_with_bindings(
                    &[Scalar::I64(Some(2))],
                    RuntimeBindings {
                        parameters: &parameters,
                        correlated: &[],
                    },
                    0,
                    None,
                )
                .unwrap();
            assert_eq!(row, [Scalar::I64(sum)], "{value:?}");
        }
    }

    /// Operands that Go reads by their own `Eval*` and spells no cast for: the
    /// number of an ENUM, the shortest text of a FLOAT and a column of type
    /// NULL. A DOUBLE UNSIGNED is a DOUBLE.
    #[test]
    fn a_call_reads_an_operand_as_go_evaluates_it() {
        use crate::builtin::UnfoldedBuildContext;
        use crate::builtin_cast::build_cast_function;
        use FieldTypeCode::{Double, Enum, Float, LongLong, Null, VarString};
        let types = [
            FieldType::new(Enum).with_elems(["a", "b"]),
            FieldType::new(Float),
            FieldType::new(Double).with_added_flags(FieldTypeFlags::UNSIGNED),
            FieldType::new(Null),
        ];
        let column = |index: usize| {
            let mut column = Column::new(index as i64 + 1, types[index].clone());
            column.index = index as i64;
            Expression::Column(column)
        };
        let constant =
            |value, code| Expression::Constant(Constant::new(value, FieldType::new(code)));
        let mut roots = [
            special_form("bitneg", vec![column(0)]),
            build_cast_function(&UnfoldedBuildContext, column(1), FieldType::new(VarString))
                .unwrap(),
            special_form("mul", vec![column(2), constant(Datum::Real(2.0), Double)]),
            special_form("ifnull", vec![column(3), constant(Datum::Int(9), LongLong)]),
            column(3),
        ];
        let names = ["e", "f", "du", "n"];
        let fields = [0, 1, 2, 3].map(|index| LogicalField {
            id: index as u64 + 1,
            name: names[index],
            sql_type: field_type(&types[index]).unwrap(),
            nullable: true,
        });
        let input = LogicalSchema::new(&fields).unwrap();
        let bound = attach(&mut roots, input).unwrap_or_else(|refusal| panic!("{refusal}"));
        let program = Programs::from_bound(&bound, input).unwrap();
        let member = EnumSetValue {
            number: 2,
            label: ScalarBytes::Borrowed(b"b"),
        };
        let null = Scalar::null_for_type(fields[3].sql_type).unwrap();
        let row = [
            Scalar::Enum(member),
            Scalar::F32(1.1),
            Scalar::F64(Some(4.5)),
            null,
        ];
        let (values, codes) = execute_in_statement(&program, &row);
        assert!(codes.is_empty(), "{codes:?}");
        assert_eq!(values[0], Scalar::U64(Some(!2)));
        assert_eq!(values[1].as_bytes().unwrap(), Some(&b"1.1"[..]));
        assert_eq!(values[2], Scalar::F64(Some(9.0)));
        assert_eq!(values[3], Scalar::I64(Some(9)));
        assert!(values[4].is_null());
    }

    /// `builtinCastTimeAsIntSig` returns the number of a DATE under a YEAR
    /// declaration too, and a chunk hands the whole number on.
    #[test]
    fn a_cast_to_year_returns_the_number_go_evaluates() {
        use crate::builtin::UnfoldedBuildContext;
        use crate::builtin_cast::build_cast_function;
        use FieldTypeCode::{Date, LongLong, VarString, Year};

        let year = FieldType::new(Year);
        let stored = year.clone().with_added_flags(FieldTypeFlags::UNSIGNED);
        assert_eq!(field_type(&year), Some(BIGINT));
        assert!(matches!(
            field_type(&stored).unwrap().kind,
            SqlKind::Year { .. }
        ));
        let types = [
            FieldType::new(Date),
            FieldType::new(LongLong),
            stored,
            year.clone(),
        ];
        let column = |index: usize| {
            let mut column = Column::new(index as i64 + 1, types[index].clone());
            column.index = index as i64;
            Expression::Column(column)
        };
        let cast = |argument, ty: &FieldType| {
            build_cast_function(&UnfoldedBuildContext, argument, ty.clone()).unwrap()
        };
        let mut roots = [
            cast(column(0), &year),
            special_form("if", vec![column(1), column(2), cast(column(0), &year)]),
            cast(column(3), &FieldType::new(VarString)),
            column(3),
        ];
        let names = ["d", "b", "y", "c"];
        let fields = [0, 1, 2, 3].map(|index| LogicalField {
            id: index as u64 + 1,
            name: names[index],
            sql_type: field_type(&types[index]).unwrap(),
            nullable: true,
        });
        let input = LogicalSchema::new(&fields).unwrap();
        let bound = attach(&mut roots, input).unwrap_or_else(|refusal| panic!("{refusal}"));
        for index in [0, 1, 3] {
            let output = output(index, &roots[index], bound[index].clone(), &year);
            let output = output.unwrap_or_else(|refusal| panic!("{refusal}"));
            assert_eq!(output.result_type().sql_type, BIGINT, "output {index}");
        }
        let program = Programs::from_bound(&bound, input).unwrap();
        let leap = ((2024 * 13 + 2) << 46) | (29 << 41);
        let leap = tiforth_types::DateTimeValue::from_packed(leap, 0).unwrap();
        for (choose, chosen) in [(0, 20_240_229), (1, 1999)] {
            let row = [
                Scalar::Date(leap),
                Scalar::I64(Some(choose)),
                Scalar::I64(Some(1999)),
                Scalar::I64(Some(20_240_229)),
            ];
            let (values, codes) = execute_in_statement(&program, &row);
            assert_eq!(values[0], Scalar::I64(Some(20_240_229)));
            assert_eq!(values[1], Scalar::I64(Some(chosen)));
            // Go cuts the text at the width of a YEAR, with a warning.
            assert_eq!(values[2].as_bytes().unwrap(), Some(&b"2024"[..]));
            assert_eq!(codes, [1406]);
            assert_eq!(values[3], Scalar::I64(Some(20_240_229)));
        }
    }

    /// `builtinCastIntAsDecimalSig` under a DECIMAL UNSIGNED target reads a
    /// signed word as unsigned, and a negative one as zero in a UNION. SQL
    /// shows only the UNION: it has no spelling for the other cast. The native
    /// row and batch evaluators, which run with TiForth off, agree.
    #[test]
    fn a_signed_integer_cast_to_decimal_unsigned_matches_native() {
        use crate::scalar_function::vec_eval;
        use tidb_chunk::chunk::Chunk;
        use tidb_datatype::EvalType;

        let bigint = FieldType::new(FieldTypeCode::LongLong);
        let mut target =
            FieldType::new(FieldTypeCode::NewDecimal).with_added_flags(FieldTypeFlags::UNSIGNED);
        target.set_flen(20);
        target.set_decimal(0);
        let fields = [LogicalField {
            id: 1,
            name: "a",
            sql_type: field_type(&bigint).unwrap(),
            nullable: true,
        }];
        let input = LogicalSchema::new(&fields).unwrap();
        let cells = [Some(-1), Some(i64::MIN), Some(7), None];
        let mut chunk = Chunk::new_chunk_with_capacity(&[bigint], cells.len());
        for cell in cells {
            chunk.append_datum(0, &cell.map_or(Datum::Null, Datum::Int));
        }
        let text = |value: Datum| match value {
            Datum::Null => None,
            Datum::Decimal(value) => Some(value.to_string()),
            other => panic!("{other:?}"),
        };
        for (in_union, minus_one, minimum) in [
            (false, "18446744073709551615", "9223372036854775808"),
            (true, "0", "0"),
        ] {
            let mut cast = crate::builtin_cast::build_cast_function_with_check(
                &crate::builtin::UnfoldedBuildContext,
                special_form_column(1, 0, FieldTypeCode::LongLong, true),
                target.clone(),
                in_union,
                false,
            )
            .unwrap();
            let mut batch = tidb_chunk::column::Column::default();
            vec_eval::eval_into(&cast, EvalType::Decimal, &Context, &chunk, &mut batch).unwrap();
            let native = cast.clone();
            let bound = attach(std::slice::from_mut(&mut cast), input)
                .unwrap_or_else(|refusal| panic!("{refusal}"));
            // An integer has all its digits in the declaration.
            assert_eq!(bound[0].physical_layout(), PhysicalLayout::Default);
            let program = Programs::from_bound(&bound, input).unwrap();
            let expected = [Some(minus_one), Some(minimum), Some("7"), None];
            for (row, (cell, expected)) in cells.into_iter().zip(expected).enumerate() {
                let what = format!("{cell:?}, UNION {in_union}");
                let value = text(native.eval(&Context, chunk.get_row(row)).unwrap());
                assert_eq!(value.as_deref(), expected, "native row, {what}");
                let value = text(vec_eval::value(&batch, row, EvalType::Decimal, None));
                assert_eq!(value.as_deref(), expected, "native batch, {what}");
                let values = program.execute_row(&[Scalar::I64(cell)]).unwrap();
                let value = (!values[0].is_null()).then(|| quotient(&values[0]));
                let expected = expected.map(|digits| (digits.to_owned(), 0));
                assert_eq!(value, expected, "TiForth, {what}");
            }
        }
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
            let bound = BINDS.get();
            plan_for_execution(std::slice::from_mut(&mut expr), &Context).unwrap();
            assert_eq!(BINDS.get(), bound, "{value}");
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
            fn get(&self, _: &[tidb_ast::Name]) -> Option<Datum> {
                None
            }
            fn get_param_value(&self, _: usize) -> Result<Datum, crate::EvalError> {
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
        plan_unplanned(std::slice::from_mut(&mut expr), 4);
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
        use tiforth_functions::scalar::{ConditionLevel, EvalContext, KernelError};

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

        let statement = statement();
        let mut reports = 0;
        let mut context = EvalContext {
            statement: &statement,
            report: &mut |row, level, reported: tiforth_types::statement::RenderedCondition<'_>| {
                assert_eq!(row, 0);
                assert_eq!(level, ConditionLevel::Error);
                assert_eq!(reported.template.mysql_code, 1690);
                assert_eq!(&reported.template.sqlstate, b"22003");
                assert_eq!(reported.byte_args, &[&b"DOUBLE"[..], &b"(1e+308 * 2)"[..]]);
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
        let bound = attach(&mut roots, input).unwrap();
        let program = Programs::from_bound(&bound, input).unwrap();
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

    /// Go writes an output in the form its expression's type has, whatever the
    /// plan declares its column (`evalOneVec`). Only a column with cells of
    /// another form cannot hold the values, and then the binding fails.
    #[test]
    fn an_output_column_stores_every_value_of_its_form() {
        use FieldTypeCode::{
            Bit, Blob, Date, Datetime, Double, Duration, Enum, Float, Json, Long, LongLong,
            NewDecimal, Null, Set, Timestamp, Tiny, VarString, VectorFloat32, Year,
        };
        let sized = |code, flen, decimal| {
            let mut ty = FieldType::new(code);
            ty.set_flen(flen);
            ty.set_decimal(decimal);
            ty
        };
        let unsigned = |code| FieldType::new(code).with_added_flags(FieldTypeFlags::UNSIGNED);
        let collated = |name: &str| {
            let mut ty = FieldType::new(VarString);
            ty.set_collation_name(name);
            ty
        };
        let members = |code, names: &[&str]| FieldType::new(code).with_elems(names.to_vec());
        let bound_output = |value: &FieldType, column: &FieldType| {
            let mut root = [Expression::Column(Column::new(1, value.clone()))];
            let fields = [LogicalField {
                id: 1,
                name: "v",
                sql_type: field_type(value).unwrap(),
                nullable: true,
            }];
            let input = LogicalSchema::new(&fields).unwrap();
            let bound = attach(&mut root, input).unwrap().remove(0);
            output(0, &root[0], bound, column).map(|bound| bound.result_type().sql_type)
        };
        for (value, column) in [
            (unsigned(Tiny), FieldType::new(LongLong)),
            (FieldType::new(LongLong), unsigned(LongLong)),
            (FieldType::new(LongLong), unsigned(Tiny)),
            (sized(LongLong, 1, 0), sized(LongLong, 20, 0)),
            (unsigned(Year), FieldType::new(Long)),
            (sized(NewDecimal, 10, 2), sized(NewDecimal, 12, 4)),
            (sized(NewDecimal, 60, 10), sized(NewDecimal, 10, 0)),
            (collated("utf8mb4_bin"), collated("utf8mb4_general_ci")),
            (collated("utf8mb4_bin"), FieldType::new(Blob)),
            (sized(VarString, 100, 0), sized(VarString, 1, 0)),
            (sized(Datetime, -1, 6), sized(Datetime, -1, 0)),
            (FieldType::new(Date), sized(Datetime, -1, 3)),
            (sized(Timestamp, -1, 2), FieldType::new(Date)),
            (sized(Duration, -1, 6), sized(Duration, -1, 0)),
            (sized(Bit, 1, 0), sized(Bit, 64, 0)),
            (members(Enum, &["a", "b"]), members(Enum, &["a"])),
            (members(Set, &["a"]), members(Set, &["a", "b"])),
            (sized(VectorFloat32, 2, -1), sized(VectorFloat32, -1, -1)),
            (FieldType::new(Null), FieldType::new(Null)),
            (FieldType::new(Null), FieldType::new(VarString)),
        ] {
            let not_null = column.clone().with_added_flags(FieldTypeFlags::NOT_NULL);
            for column in [column, not_null] {
                // Its values keep their own scale, width and precision.
                assert_eq!(
                    bound_output(&value, &column).ok(),
                    field_type(&value),
                    "{value:?} as {column:?}"
                );
            }
        }
        for (value, column) in [
            (Double, Float),
            (Float, Double),
            (LongLong, Double),
            (LongLong, NewDecimal),
            (LongLong, VarString),
            (LongLong, Null),
            (Null, LongLong),
            (Bit, LongLong),
            (Enum, LongLong),
            (Enum, VarString),
            (VarString, Json),
            (Date, Duration),
            (Date, LongLong),
        ] {
            let ty = |code| match code {
                NewDecimal => sized(code, 10, 2),
                Bit => sized(code, 8, 0),
                Enum => members(code, &["a"]),
                _ => FieldType::new(code),
            };
            assert!(
                matches!(
                    bound_output(&ty(value), &ty(column)),
                    Err(Refusal::ResultIncompatible(_))
                ),
                "{value:?} as {column:?}"
            );
        }

        // COUNT over a unique key is Go's constant 1, an unsigned TINYINT, in
        // the BIGINT column of the count.
        let one = Expression::Constant(Constant::new_one());
        let input = LogicalSchema::new(&[]).unwrap();
        let bound = attach(&mut [one.clone()], input).unwrap().remove(0);
        let mut count = sized(LongLong, 21, 0);
        count.add_flags(FieldTypeFlags::NOT_NULL);
        let bound = output(0, &one, bound, &count).unwrap();
        let program = Programs::from_bound(&[bound], input).unwrap();
        assert_eq!(program.execute_row(&[]).unwrap(), [Scalar::U64(Some(1))]);
        // A constant NULL fits every column, and is a value of one of its own
        // type.
        let null = Constant::new(Datum::Null, FieldType::new(Null));
        let mut root = [Expression::Constant(null)];
        let bound = attach(&mut root, LogicalSchema::new(&[]).unwrap()).unwrap();
        for (column, kind) in [
            (LongLong, SqlKind::Null),
            (Null, field_type(&FieldType::new(Null)).unwrap().kind),
        ] {
            let stored = output(0, &root[0], bound[0].clone(), &FieldType::new(column)).unwrap();
            assert_eq!(stored.result_type().sql_type.kind, kind);
        }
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
        let bound = attach(std::slice::from_mut(&mut expr), input).unwrap();
        assert!(!bound[0].result_type().nullable);
        assert!(output(0, &expr, bound[0].clone(), &declared).is_ok());
        // The reverse, a NOT NULL declaration over a nullable result, binds
        // too: every input is nullable, so TiForth can infer a nullable
        // result under a NOT NULL plan column (`compatible_result` does not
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
        let bound = attach(std::slice::from_mut(&mut ifnull), input).unwrap();
        assert!(output(0, &ifnull, bound[0].clone(), &not_null).is_ok());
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
        let malformed = Constant::new(
            Datum::new_string_datum("a"),
            FieldType::new(FieldTypeCode::LongLong),
        );
        let refusal = attach(
            &mut [Expression::Constant(malformed)],
            LogicalSchema::new(&[]).unwrap(),
        )
        .unwrap_err();
        assert_eq!(refusal.reason(), "Constant");
        assert_eq!(refusal.site().path, ExprPath(vec![0]));
        let text = refusal.to_string();
        assert!(text.starts_with("reason=Constant path=0 node=\""), "{text}");
        assert!(text.contains(" error=\"constant "), "{text}");
        let site = Site {
            path: ExprPath(vec![2, 1]),
            node: Some("Column#3".into()),
        };
        assert_eq!(
            Refusal::ColumnSlot(site, SlotRule::Index).to_string(),
            "reason=ColumnSlot rule=Index path=2.1 node=\"Column#3\""
        );
    }
}
