//! The functions Rust TiDB evaluates for TiForth, and the state supplied at Projection open.
use std::sync::LazyLock;
use tidb_goruntime::sync::Mutex;

use tidb_expr::{
    scalar_function::ScalarFunction,
    tiforth_scalar::{self, NativeScalar, NativeScalarError},
    EvalErrorSql,
};
use tiforth_functions::scalar::{
    BindingRequest, BoundCall, Determinism, FunctionRequirements, KernelError, RegisteredScalar,
    RegistryError, Scalar, ScalarCallContext, SessionCapabilities, SessionEffect,
};
use tiforth_host_binding::HostBinding;

const VARIABLES: SessionCapabilities = SessionCapabilities::service(0);
const LAST_ID: SessionCapabilities = SessionCapabilities::service(1);
const LOCKS: SessionCapabilities = SessionCapabilities::service(2);

pub(super) type NativeFunctionContext = tiforth_scalar::NativeFunctionContext<crate::StmtContext>;

/// TiForth's own functions and [`NativeScalar`]s, which Rust TiDB evaluates.
pub(in crate::builder::tiforth) static FUNCTIONS: LazyLock<HostBinding> = LazyLock::new(|| {
    tidb_expr::tiforth_binding::with_functions(|registry| {
        for kind in NativeScalar::ALL {
            registry.register_resolver(kind.name(), move |request| bind(kind, request))?;
        }
        Ok(())
    })
    .expect("each native resolved signature is registered once")
});

fn bind(kind: NativeScalar, request: &BindingRequest<'_>) -> Result<BoundCall, RegistryError> {
    use NativeScalar::*;
    use SessionEffect::*;
    let unsupported = || RegistryError::NoMatchingOverload(request.resolved_name.to_owned());
    let result = request.result.ok_or_else(unsupported)?;
    if !kind.accepts(request.arguments, result) {
        return Err(unsupported());
    }
    let arguments = request.arguments.to_vec();
    let function = || {
        request
            .host_declaration
            .and_then(|call| call.downcast_ref::<ScalarFunction>())
            .cloned()
            .ok_or_else(unsupported)
    };
    let registered = match kind {
        Crc32 => RegisteredScalar::synchronous(
            Determinism::Deterministic,
            arguments,
            result,
            FunctionRequirements::default(),
            move |args, _, _| tiforth_scalar::crc32(args.next().ok_or(KernelError::Arity)?, result),
        ),
        PreviousLastId | SetLastId | AdvisoryLock => {
            let function = function()?;
            let needs = match kind {
                AdvisoryLock => LOCKS,
                _ => LAST_ID,
            };
            let requirements = FunctionRequirements::new(needs, OutputMajor, false);
            RegisteredScalar::synchronous(
                Determinism::MayVary,
                arguments,
                result,
                requirements,
                move |args, _, context| {
                    let host = state(context)?;
                    tiforth_scalar::invoke_native(kind, &function, result, args, &host.ctx)
                        .map_err(|error| map_error(host, error))
                },
            )
        }
        VariableRead => {
            let requirements = FunctionRequirements::new(VARIABLES, RowMajor, false);
            RegisteredScalar::synchronous(
                Determinism::MayVary,
                arguments,
                result,
                requirements,
                move |args, _, context| {
                    let name = args.next().ok_or(KernelError::Arity)?;
                    let (resources, host) = (context.resources, state(context)?);
                    tiforth_scalar::read_user_variable(
                        variable_name(&name)?,
                        result,
                        resources,
                        &host.ctx,
                    )
                    .map_err(|error| map_error(host, error))
                },
            )
            .map(RegisteredScalar::with_every_digit)
        }
        VariableWrite => {
            let requirements = FunctionRequirements::new(VARIABLES, RowMajor, false);
            // Go `Datum.Collation`: the collation of the assigned expression.
            let collation = function()?
                .get_args()
                .get(1)
                .and_then(|value| value.static_type())
                .and_then(|ty| tidb_charset::Collation::from_name(ty.collation_name()))
                .unwrap_or(tidb_charset::Collation::DEFAULT);
            let ty = arguments[1].sql_type;
            RegisteredScalar::synchronous(
                Determinism::MayVary,
                arguments,
                result,
                requirements,
                move |args, _, context| {
                    let name = args.next().ok_or(KernelError::Arity)?;
                    let value = args.next().ok_or(KernelError::Arity)?;
                    tiforth_scalar::write_user_variable(
                        variable_name(&name)?,
                        value,
                        ty,
                        result.sql_type,
                        collation,
                        &state(context)?.ctx,
                    )
                },
            )
            // A NULL is returned and not assigned.
            .and_then(RegisteredScalar::null_propagating)
            .map(RegisteredScalar::with_every_digit)
        }
    }
    .map_err(|_| unsupported())?;
    Ok(registered.into())
}

/// The name of a user variable, a constant of its call.
fn variable_name<'a>(name: &'a Scalar<'_>) -> Result<&'a str, KernelError> {
    let name = name.as_bytes().flatten().ok_or(KernelError::TypeMismatch)?;
    std::str::from_utf8(name).map_err(|_| KernelError::TypeMismatch)
}

fn state<'call>(
    context: &'call mut ScalarCallContext<'_, '_>,
) -> Result<&'call mut NativeFunctionContext, KernelError> {
    context
        .host_mut()
        .ok_or(KernelError::MissingStatementContext)
}

fn native_error(
    error: tidb_exprctx::EvalError,
    slot: &Mutex<Option<tidb_terror::MysqlError>>,
) -> KernelError {
    *slot.lock().unwrap() = Some(error.to_mysql_error());
    KernelError::DiagnosticSink
}

pub(super) fn capabilities(ctx: &crate::StmtContext) -> SessionCapabilities {
    let mut capabilities = LAST_ID.union(LOCKS);
    if ctx.user_vars().is_some() {
        capabilities = capabilities.union(VARIABLES);
    }
    capabilities
}

fn map_error(host: &NativeFunctionContext, error: NativeScalarError) -> KernelError {
    match error {
        NativeScalarError::Kernel(error) => error,
        NativeScalarError::Native(error) => native_error(error, &host.error),
    }
}
