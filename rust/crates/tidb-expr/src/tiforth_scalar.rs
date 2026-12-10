//! Resolved SQL declarations and native scalar adaptations for the registry.
use std::sync::atomic::{AtomicUsize, Ordering};
use tidb_datatype::Datum;
use tidb_exprctx::{Columns, EvalError};
use tidb_proto::tipb::ScalarFuncSig;
use tiforth_expression::{KernelError, ResultType, Scalar};
use tiforth_types::SqlKind;

use crate::{builtin::AdvisoryCall, scalar_function::ScalarFunction};

#[derive(Clone, Copy)]
pub enum NativeScalar {
    AdvisoryAcquire,
    AdvisoryAccess,
    VariableRead,
    VariableWrite,
    PreviousLastId,
    SetLastId,
    Crc32,
    CastDecimal,
    CoerceUnsigned,
    DecodeDigest,
}

impl NativeScalar {
    pub const ALL: [Self; 10] = [
        Self::AdvisoryAcquire,
        Self::AdvisoryAccess,
        Self::VariableRead,
        Self::VariableWrite,
        Self::PreviousLastId,
        Self::SetLastId,
        Self::Crc32,
        Self::CastDecimal,
        Self::CoerceUnsigned,
        Self::DecodeDigest,
    ];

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
        if function.tiforth_digest_lookup() {
            return Some(Self::DecodeDigest);
        }
        match function.pb_code() {
            ScalarFuncSig::LastInsertId => Some(Self::PreviousLastId),
            ScalarFuncSig::LastInsertIdWithId => Some(Self::SetLastId),
            ScalarFuncSig::Crc32 => Some(Self::Crc32),
            ScalarFuncSig::CastIntAsDecimal => Some(Self::CastDecimal),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::AdvisoryAcquire => "tidb/advisory/acquire",
            Self::AdvisoryAccess => "tidb/advisory/access",
            Self::VariableRead => "tidb/variable/read",
            Self::VariableWrite => "tidb/variable/write",
            Self::PreviousLastId => "tidb/last_insert_id/read",
            Self::SetLastId => "tidb/last_insert_id/write",
            Self::Crc32 => "tidb/crc32",
            Self::CastDecimal => "tidb/cast/int_to_decimal",
            Self::CoerceUnsigned => "tidb/if/coerce_unsigned",
            Self::DecodeDigest => "tidb/digest/decode",
        }
    }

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
            (Self::CastDecimal, [value]) => {
                integer(value) && matches!(result.sql_type.kind, SqlKind::Decimal { .. })
            }
            (Self::CoerceUnsigned, [value]) => {
                matches!(value.sql_type.kind, SqlKind::Signed { .. })
                    && matches!(
                        result.sql_type.kind,
                        SqlKind::Unsigned {
                            original_bits: 64,
                            ..
                        }
                    )
            }
            (Self::DecodeDigest, [text, rest @ ..]) => {
                bytes(text)
                    && bytes(&result)
                    && (rest.is_empty() || matches!(rest, [length] if integer(length)))
            }
            _ => false,
        }
    }
}

pub fn trace_sample_calls() -> bool {
    std::env::var("TIFORTH_EXPERIMENT_SQL_UDF").as_deref() == Ok("on")
}

static CRC32_CALLS: AtomicUsize = AtomicUsize::new(0);
static ID_READS: AtomicUsize = AtomicUsize::new(0);
static ID_WRITE_CALLS: AtomicUsize = AtomicUsize::new(0);
static ID_WRITES: AtomicUsize = AtomicUsize::new(0);

/// Entered CRC32 calls, native reads, entered write calls and actual writes.
pub fn counts() -> [usize; 4] {
    [&CRC32_CALLS, &ID_READS, &ID_WRITE_CALLS, &ID_WRITES]
        .map(|count| count.load(Ordering::Relaxed))
}

struct NativeColumns<'a>(&'a dyn Columns);

impl Columns for NativeColumns<'_> {
    fn get(&self, name: &[String]) -> Option<Datum> {
        self.0.get(name)
    }

    fn last_insert_id(&self) -> Option<u64> {
        let result = self.0.last_insert_id();
        ID_READS.fetch_add(1, Ordering::Relaxed);
        result
    }

    fn set_last_insert_id(&self, value: u64) {
        self.0.set_last_insert_id(value);
        ID_WRITES.fetch_add(1, Ordering::Relaxed);
        if std::env::var("TIFORTH_EXPERIMENT_SQL_UDF_TRACE_WRITES").as_deref() == Ok("on") {
            eprintln!("TiForth experimental SQL UDF LAST_INSERT_ID write {value}");
        }
    }
}

pub enum NativeScalarError {
    Native(EvalError),
    Kernel(KernelError),
}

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
pub fn crc32(
    value: Scalar<'_>,
    result: ResultType,
    trace: bool,
) -> Result<Scalar<'static>, KernelError> {
    let value = value.as_bytes().ok_or(KernelError::TypeMismatch)?;
    if trace {
        CRC32_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    let value = value.map(|bytes| i64::from(crate::math_fn::crc32_bytes(bytes)));
    Ok(match result.sql_type.kind {
        SqlKind::Signed { .. } => Scalar::I64(value),
        SqlKind::Unsigned { .. } => Scalar::U64(value.map(|value| value as u64)),
        _ => return Err(KernelError::TypeMismatch),
    })
}

pub fn invoke_native<'a>(
    kind: NativeScalar,
    function: &ScalarFunction,
    result: ResultType,
    arguments: &mut dyn Iterator<Item = Scalar<'a>>,
    native: &dyn Columns,
    trace: bool,
) -> Result<Scalar<'static>, NativeScalarError> {
    let values = native_arguments(arguments)?;
    let arity = || NativeScalarError::Kernel(KernelError::Arity);
    let value = match kind {
        NativeScalar::CastDecimal => {
            let [value]: [Datum; 1] = values.try_into().map_err(|_| arity())?;
            function.cast_for_tiforth(value, native)
        }
        NativeScalar::CoerceUnsigned => {
            let [value]: [Datum; 1] = values.try_into().map_err(|_| arity())?;
            function.coerce_evaluated_result(value)
        }
        NativeScalar::AdvisoryAccess | NativeScalar::PreviousLastId | NativeScalar::SetLastId => {
            if trace && matches!(kind, NativeScalar::SetLastId) {
                ID_WRITE_CALLS.fetch_add(1, Ordering::Relaxed);
            }
            if trace && matches!(kind, NativeScalar::PreviousLastId | NativeScalar::SetLastId) {
                function.eval_for_tiforth(values, &NativeColumns(native))
            } else {
                function.eval_for_tiforth(values, native)
            }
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
        // The same exact-scale rule as a DECIMAL literal.
        (Datum::Decimal(value), SqlKind::Decimal { precision, scale }) => {
            crate::tiforth_binding::decimal_slot(&value, precision, scale)
                .map_err(|_| NativeScalarError::Kernel(KernelError::TypeMismatch))?
        }
        _ => return Err(NativeScalarError::Kernel(KernelError::TypeMismatch)),
    })
}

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
