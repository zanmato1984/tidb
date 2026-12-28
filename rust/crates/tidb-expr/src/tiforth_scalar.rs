//! Resolved SQL declarations and native scalar adaptations for the registry.
use tidb_charset::Collation;
use tidb_datatype::{Datum, Decimal, Time, TimeType};
use tidb_exprctx::{Columns, EvalError};
use tidb_proto::tipb::ScalarFuncSig;
use tiforth_functions::scalar::{KernelError, ResultType, RowResources, Scalar};
use tiforth_types::{
    DateTimeValue, DecimalIntermediate, DecimalIntermediateLayout, SqlKind, SqlType,
};

use crate::{
    builtin::AdvisoryCall,
    scalar_function::ScalarFunction,
    tiforth_binding::{decimal_words, my_decimal, time_kind},
};

/// State downcast by a registered resolver. Both the ordinary executor
/// and its unit-test build must supply the very same concrete type.
pub struct NativeFunctionContext<C> {
    /// Statement state used to evaluate the native call.
    pub ctx: C,
    /// Original MySQL error for the executor to return after kernel failure.
    pub error: std::sync::Arc<std::sync::Mutex<Option<tidb_terror::MysqlError>>>,
}

#[derive(Clone, Copy)]
/// A SQL call that TiForth hands to the host, which registers one callback for
/// each.
pub enum NativeScalar {
    /// `GET_LOCK`.
    AdvisoryAcquire,
    /// `RELEASE_LOCK`, `IS_FREE_LOCK` or `IS_USED_LOCK`.
    AdvisoryAccess,
    /// The value of a user variable.
    VariableRead,
    /// An assignment to a user variable.
    VariableWrite,
    /// `LAST_INSERT_ID()`.
    PreviousLastId,
    /// `LAST_INSERT_ID(value)`.
    SetLastId,
    /// `CRC32`.
    Crc32,
}

impl NativeScalar {
    /// Every one of them.
    pub const ALL: [Self; 7] = [
        Self::AdvisoryAcquire,
        Self::AdvisoryAccess,
        Self::VariableRead,
        Self::VariableWrite,
        Self::PreviousLastId,
        Self::SetLastId,
        Self::Crc32,
    ];

    /// The host call that `function` is, if it is one.
    pub fn resolved(function: &ScalarFunction) -> Option<Self> {
        if let Some(call) = function.advisory_call() {
            return Some(match call {
                AdvisoryCall::Acquire => Self::AdvisoryAcquire,
                AdvisoryCall::Access => Self::AdvisoryAccess,
            });
        }
        if let Some(write) = function.tiforth_user_variable() {
            return Some(if write {
                Self::VariableWrite
            } else {
                Self::VariableRead
            });
        }
        match function.pb_code() {
            ScalarFuncSig::LastInsertId => Some(Self::PreviousLastId),
            ScalarFuncSig::LastInsertIdWithId => Some(Self::SetLastId),
            ScalarFuncSig::Crc32 => Some(Self::Crc32),
            _ => None,
        }
    }

    /// Whether it reads or changes the session.
    pub const fn needs_session(self) -> bool {
        !matches!(self, Self::Crc32)
    }

    /// The name its callback is registered under.
    pub const fn name(self) -> &'static str {
        match self {
            Self::AdvisoryAcquire => "tidb/advisory/acquire",
            Self::AdvisoryAccess => "tidb/advisory/access",
            Self::VariableRead => "tidb/variable/read",
            Self::VariableWrite => "tidb/variable/write",
            Self::PreviousLastId => "tidb/last_insert_id/read",
            Self::SetLastId => "tidb/last_insert_id/write",
            Self::Crc32 => "tidb/crc32",
        }
    }

    /// Whether its callback takes these arguments and gives this result.
    pub fn accepts(self, arguments: &[ResultType], result: ResultType) -> bool {
        let integer = |ty: &ResultType| {
            matches!(
                ty.sql_type.kind,
                SqlKind::Signed { .. } | SqlKind::Unsigned { .. }
            )
        };
        let bytes = |ty: &ResultType| matches!(ty.sql_type.kind, SqlKind::Binary(_));
        match (self, arguments) {
            (Self::AdvisoryAcquire, [name, timeout]) => {
                bytes(name)
                    && integer(timeout)
                    && matches!(result.sql_type.kind, SqlKind::Signed { .. })
            }
            (Self::AdvisoryAccess, [name]) => {
                bytes(name) && matches!(result.sql_type.kind, SqlKind::Signed { .. })
            }
            (Self::VariableRead, [name]) => bytes(name) && variable_kind(result).is_some(),
            (Self::VariableWrite, [name, value]) => {
                bytes(name) && variable_kind(result).is_some_and(|kind| kind.keeps(value.sql_type))
            }
            (Self::PreviousLastId, []) => integer(&result),
            (Self::SetLastId, [value]) => integer(value) && integer(&result),
            (Self::Crc32, [value]) => bytes(value) && integer(&result),
            _ => false,
        }
    }
}

/// Why a host call failed.
pub enum NativeScalarError {
    /// The native function's own error.
    Native(EvalError),
    /// Values of other types than the call was bound with.
    Kernel(KernelError),
}

/// The arguments of a host call as native values.
pub fn native_arguments<'a>(
    args: impl Iterator<Item = Scalar<'a>>,
) -> Result<Vec<Datum>, NativeScalarError> {
    args.map(|arg| match arg {
        arg if arg.is_null() => Ok(Datum::Null),
        Scalar::I64(Some(value)) => Ok(Datum::Int(value)),
        Scalar::U64(Some(value)) => Ok(Datum::UInt(value)),
        arg => arg
            .as_bytes()
            .flatten()
            .map(|bytes| Datum::new_bytes_datum(bytes.to_vec()))
            .ok_or(NativeScalarError::Kernel(KernelError::TypeMismatch)),
    })
    .collect()
}

/// The lock name and timeout of an advisory lock call.
pub fn advisory_arguments<'a>(
    function: &ScalarFunction,
    arguments: impl Iterator<Item = Scalar<'a>>,
    ctx: &dyn Columns,
) -> Result<(String, std::time::Duration), NativeScalarError> {
    let values = native_arguments(arguments)?;
    crate::scalar_function::class_kernels::get_lock_arguments(function, &values, ctx)
        .map_err(NativeScalarError::Native)
}

/// CRC32 consumes bytes already coerced by the resolved SQL call.
pub fn crc32(value: Scalar<'_>, result: ResultType) -> Result<Scalar<'static>, KernelError> {
    let value = value.as_bytes().ok_or(KernelError::TypeMismatch)?;
    let value = value.map(|bytes| i64::from(crate::math_fn::crc32_bytes(bytes)));
    Ok(match result.sql_type.kind {
        SqlKind::Signed { .. } => Scalar::I64(value),
        SqlKind::Unsigned { .. } => Scalar::U64(value.map(|value| value as u64)),
        _ => return Err(KernelError::TypeMismatch),
    })
}

/// Runs a host call that reads or writes only the session, natively.
pub fn invoke_native<'a>(
    kind: NativeScalar,
    function: &ScalarFunction,
    result: ResultType,
    arguments: &mut dyn Iterator<Item = Scalar<'a>>,
    native: &dyn Columns,
) -> Result<Scalar<'static>, NativeScalarError> {
    let values = native_arguments(arguments)?;
    let value = match kind {
        NativeScalar::AdvisoryAccess | NativeScalar::PreviousLastId | NativeScalar::SetLastId => {
            function.eval_for_tiforth(values, native)
        }
        _ => return Err(NativeScalarError::Kernel(KernelError::TypeMismatch)),
    }
    .map_err(NativeScalarError::Native)?;
    datum_to_slot(value, result)
}

fn datum_to_slot(value: Datum, result: ResultType) -> Result<Scalar<'static>, NativeScalarError> {
    Ok(match (value, result.sql_type.kind) {
        (Datum::Null, _) => {
            Scalar::null_for_type(result.sql_type).map_err(NativeScalarError::Kernel)?
        }
        (Datum::Int(value), SqlKind::Signed { .. }) => Scalar::I64(Some(value)),
        (Datum::Int(value), SqlKind::Unsigned { .. }) => Scalar::U64(Some(value as u64)),
        (Datum::UInt(value), SqlKind::Signed { .. }) => Scalar::I64(Some(value as i64)),
        (Datum::UInt(value), SqlKind::Unsigned { .. }) => Scalar::U64(Some(value)),
        _ => return Err(NativeScalarError::Kernel(KernelError::TypeMismatch)),
    })
}

/// The signatures of `GETVAR` and `SETVAR` (Go `builtinGet*VarSig`): the
/// value a call has, whatever its declared width.
#[derive(Clone, Copy, PartialEq, Eq)]
enum VariableKind {
    Int,
    Uint,
    Real,
    Decimal,
    Time,
    String,
}

fn variable_kind(result: ResultType) -> Option<VariableKind> {
    Some(match result.sql_type.kind {
        SqlKind::Signed { .. } => VariableKind::Int,
        SqlKind::Unsigned { .. } => VariableKind::Uint,
        SqlKind::Float64 => VariableKind::Real,
        SqlKind::Decimal { .. } => VariableKind::Decimal,
        SqlKind::Date | SqlKind::DateTime { .. } | SqlKind::Timestamp { .. } => VariableKind::Time,
        SqlKind::Binary(_) | SqlKind::LargeBinary(_) => VariableKind::String,
        _ => return None,
    })
}

impl VariableKind {
    /// The name `uservar_as_kind` has for it.
    const fn name(self) -> &'static str {
        match self {
            Self::Int => "int",
            Self::Uint => "uint",
            Self::Real => "real",
            Self::Decimal => "decimal",
            Self::Time => "time",
            Self::String => "string",
        }
    }

    /// Whether an assignment of this kind takes a value of `ty`.
    const fn keeps(self, ty: SqlType) -> bool {
        match ty.kind {
            // SETVAR declares a signed result for an unsigned value as well.
            SqlKind::Signed { .. }
            | SqlKind::Unsigned { .. }
            | SqlKind::Boolean
            | SqlKind::Year { .. } => matches!(self, Self::Int | Self::Uint),
            SqlKind::Float32 | SqlKind::Float64 => matches!(self, Self::Real),
            SqlKind::Decimal { .. } => matches!(self, Self::Decimal),
            SqlKind::Date | SqlKind::DateTime { .. } | SqlKind::Timestamp { .. } => {
                matches!(self, Self::Time)
            }
            SqlKind::Binary(_) | SqlKind::LargeBinary(_) => matches!(self, Self::String),
            _ => false,
        }
    }
}

/// Assigns `value`, of the type `ty`, to the user variable `name` and
/// returns it as `result`. The caller returns a NULL without a call. A string
/// keeps `collation`, that of the assigned expression.
pub fn write_user_variable<'a>(
    name: &str,
    value: Scalar<'a>,
    ty: SqlType,
    result: SqlType,
    collation: Collation,
    context: &dyn Columns,
) -> Result<Scalar<'a>, KernelError> {
    let time = |value: DateTimeValue| {
        let (kind, fsp) = match value.cell_kind(ty.kind) {
            SqlKind::Date => (TimeType::Date, 0),
            SqlKind::Timestamp { fsp } => (TimeType::Timestamp, fsp),
            _ => (TimeType::DateTime, value.fsp()),
        };
        Time::from_packed_uint(value.packed(), kind, i64::from(fsp))
            .map(Datum::Time)
            .map_err(|_| KernelError::TypeMismatch)
    };
    let kept = match &value {
        Scalar::I64(Some(value)) => Datum::Int(*value),
        Scalar::U64(Some(value)) => Datum::UInt(*value),
        Scalar::Boolean(Some(value)) => Datum::Int(i64::from(*value)),
        Scalar::F32(value) => Datum::Real(f64::from(*value)),
        Scalar::F64(Some(value)) => Datum::Real(*value),
        Scalar::Decimal { .. } | Scalar::DecimalIntermediate(_) => {
            let words = match &value {
                Scalar::Decimal { coefficient, scale } => {
                    let words = DecimalIntermediateLayout::Words;
                    DecimalIntermediate::from_fitted(*coefficient, *scale, words).ok()
                }
                Scalar::DecimalIntermediate(value) => Some(*value),
                _ => None,
            };
            let value = words
                .and_then(my_decimal)
                .ok_or(KernelError::TypeMismatch)?;
            Datum::new_decimal(Decimal::from_my_decimal(&value))
        }
        Scalar::Date(value) | Scalar::DateTime(Some(value)) | Scalar::Timestamp(value) => {
            time(*value)?
        }
        value => match value.as_bytes() {
            Some(Some(bytes)) => Datum::new_collation_string_datum(bytes, collation),
            _ => return Err(KernelError::TypeMismatch),
        },
    };
    context.set_uservar(name, kept.clone());
    match kept {
        Datum::String(_) | Datum::Time(_) if value.matches_type(result) => Ok(value),
        kept => variable_scalar(kept, result, None),
    }
}

/// The user variable `name` read as the type `result`, NULL where it is not
/// set.
pub fn read_user_variable(
    name: &str,
    result: ResultType,
    resources: Option<&RowResources>,
    context: &dyn Columns,
) -> Result<Scalar<'static>, NativeScalarError> {
    let mismatch = NativeScalarError::Kernel(KernelError::TypeMismatch);
    let kind = variable_kind(result).ok_or(mismatch)?;
    let value = context.get_uservar(name).unwrap_or(Datum::Null);
    let value = crate::scalar_function::uservar_as_kind(kind.name(), value, context)
        .map_err(NativeScalarError::Native)?;
    variable_scalar(value, result.sql_type, resources).map_err(NativeScalarError::Kernel)
}

/// `value`, one of the kinds a user variable is read as, in the type `ty`.
fn variable_scalar(
    value: Datum,
    ty: SqlType,
    resources: Option<&RowResources>,
) -> Result<Scalar<'static>, KernelError> {
    let bytes = match &value {
        Datum::Null => return Scalar::null_for_type(ty),
        Datum::Int(value) if matches!(ty.kind, SqlKind::Unsigned { .. }) => {
            return Ok(Scalar::U64(Some(*value as u64)));
        }
        Datum::Int(value) => return Ok(Scalar::I64(Some(*value))),
        Datum::UInt(value) if matches!(ty.kind, SqlKind::Signed { .. }) => {
            return Ok(Scalar::I64(Some(*value as i64)));
        }
        Datum::UInt(value) => return Ok(Scalar::U64(Some(*value))),
        Datum::Real(value) => return Ok(Scalar::F64(Some(*value))),
        Datum::Decimal(value) => {
            return decimal_words(&value.to_chunk_my_decimal_lossy())
                .map(Scalar::DecimalIntermediate)
                .map_err(|_| KernelError::TypeMismatch);
        }
        Datum::Time(time) => {
            let packed = time
                .to_packed_uint()
                .map_err(|_| KernelError::TypeMismatch)?;
            let own = time_kind(time.kind(), time.fsp());
            let value = match own == ty.kind {
                true => DateTimeValue::from_packed(packed, time.fsp()),
                false => DateTimeValue::from_cell(packed, own),
            }
            .map_err(|_| KernelError::TypeMismatch)?;
            return Ok(match ty.kind {
                SqlKind::Date => Scalar::Date(value.date()),
                SqlKind::Timestamp { .. } => Scalar::Timestamp(value),
                _ => Scalar::DateTime(Some(value)),
            });
        }
        Datum::String(text) => text.bytes(),
        Datum::Bytes(bytes) => bytes,
        _ => return Err(KernelError::TypeMismatch),
    };
    match resources {
        Some(resources) => Scalar::Bytes(Some(bytes)).into_owned(resources),
        None => Ok(Scalar::OwnedBytes(bytes.to_vec().into())),
    }
}
