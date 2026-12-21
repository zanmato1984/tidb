//! Statement-free completion of the native digest builtin over the test peer.

use std::future::ready;

use tidb_datatype::Datum;
use tidb_expr::{
    SqlDigestArguments, prepare_sql_digests, sql_digest_read_warning,
    tiforth_scalar::NativeScalarError,
};
use tidb_exprctx::Columns;
use tiforth_functions::scalar::{
    ConditionLevel, KernelError, ResultType, RowResources, Scalar, ScalarCallCompletion,
    ScalarCallDiagnostic, ScalarCallFuture,
};

use crate::tiforth_digest_socket::DigestSocket;

/// Start only a reached SQL occurrence. Permission and argument validation
/// run before any I/O and the future owns its input and allocation binding.
pub fn start_digest_read(
    socket: DigestSocket,
    arguments: &[Scalar<'_>],
    result: ResultType,
    ctx: &dyn Columns,
    resources: &RowResources,
) -> Result<ScalarCallFuture, NativeScalarError> {
    let (input, length) = match arguments {
        [input] => (input, None),
        [input, length] => (input, Some(length)),
        _ => return Err(NativeScalarError::Kernel(KernelError::Arity)),
    };
    let input = input
        .as_bytes()
        .ok_or(NativeScalarError::Kernel(KernelError::TypeMismatch))?
        .map_or(Datum::Null, |bytes| Datum::new_bytes_datum(bytes.to_vec()));
    let length = length
        .map(|value| match value {
            Scalar::I64(Some(length)) => Ok(Datum::Int(*length)),
            Scalar::U64(Some(length)) => Ok(Datum::UInt(*length)),
            value if value.is_null() => Ok(Datum::Null),
            _ => Err(NativeScalarError::Kernel(KernelError::TypeMismatch)),
        })
        .transpose()?;
    let prepared =
        prepare_sql_digests(&input, length.as_ref(), ctx).map_err(NativeScalarError::Native)?;
    let null = move || Scalar::null_for_type(result.sql_type);
    match prepared {
        SqlDigestArguments::Null => Ok(Box::pin(ready(ScalarCallCompletion::new(
            null(),
            Vec::new(),
        )))),
        SqlDigestArguments::InvalidJson(message) => Ok(Box::pin(ready(ScalarCallCompletion::new(
            null(),
            vec![warning(1210, message)],
        )))),
        SqlDigestArguments::Read(prepared) => {
            let resources = resources.clone();
            Ok(Box::pin(async move {
                let texts = match socket.read(prepared.requested().to_vec()).await {
                    Ok(texts) => texts,
                    Err(error) => {
                        return ScalarCallCompletion::new(
                            null(),
                            vec![warning(1105, sql_digest_read_warning(&error))],
                        );
                    }
                };
                let text = prepared.finish(&texts);
                let outcome = text
                    .as_raw_bytes()
                    .ok_or(KernelError::TypeMismatch)
                    .and_then(|bytes| Scalar::Bytes(Some(bytes)).into_owned(&resources));
                ScalarCallCompletion::new(outcome, Vec::new())
            }))
        }
    }
}

fn warning(code: u16, message: String) -> ScalarCallDiagnostic {
    ScalarCallDiagnostic::rendered(ConditionLevel::Warning, code, *b"HY000", message)
}
