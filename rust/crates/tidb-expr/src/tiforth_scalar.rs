//! Resolved SQL declarations and native scalar adaptations for the registry.
use tidb_datatype::Datum;
use tidb_exprctx::{Columns, EvalError};
use tidb_proto::tipb::ScalarFuncSig;
use tiforth_functions::scalar::{KernelError, ResultType, Scalar};
use tiforth_types::SqlKind;

use crate::{builtin::AdvisoryCall, scalar_function::ScalarFunction};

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
            (Self::VariableRead, [name]) => bytes(name) && integer(&result),
            (Self::VariableWrite, [name, value]) => {
                bytes(name) && integer(value) && value.sql_type == result.sql_type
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

/// A user variable read as the integer type `result`.
pub fn read_integer_user_variable(
    name: &str,
    result: tiforth_types::SqlType,
    context: &dyn Columns,
) -> Result<Scalar<'static>, NativeScalarError> {
    let kind = match result.kind {
        SqlKind::Signed { .. } => "int",
        SqlKind::Unsigned { .. } => "uint",
        _ => return Err(NativeScalarError::Kernel(KernelError::TypeMismatch)),
    };
    let value = context.get_uservar(name).unwrap_or(Datum::Null);
    match crate::scalar_function::uservar_as_kind(kind, value, context)
        .map_err(NativeScalarError::Native)?
    {
        Datum::Null => Scalar::null_for_type(result).map_err(NativeScalarError::Kernel),
        Datum::Int(value) => Ok(Scalar::I64(Some(value))),
        Datum::UInt(value) => Ok(Scalar::U64(Some(value))),
        _ => Err(NativeScalarError::Kernel(KernelError::TypeMismatch)),
    }
}
