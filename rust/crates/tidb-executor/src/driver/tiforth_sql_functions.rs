//! Install Rust TiDB's SQL resolvers and the state supplied at Projection open.
use std::sync::{Arc, Mutex};

use tidb_expr::{
    scalar_function::ScalarFunction,
    tiforth_scalar::{self, NativeScalar, NativeScalarError},
    EvalErrorSql,
};
use tidb_exprctx::Columns;
use tidb_sessionctx::{advisory_lock_state::AdvisoryLockError, AdvisoryLockAcknowledgement};
use tiforth_functions::scalar::{
    BindingRequest, BoundCall, Determinism, FunctionRequirements, KernelError, RegisteredScalar,
    RegistryError, RowCallProgress, Scalar, ScalarCallAcknowledgement, ScalarCallCompletion,
    ScalarCallContext, ScalarCallFuture, SessionCapabilities, SessionEffect,
};

const VARIABLES: SessionCapabilities = SessionCapabilities::service(0);
const LAST_ID: SessionCapabilities = SessionCapabilities::service(1);
const LOCKS: SessionCapabilities = SessionCapabilities::service(2);

pub(super) type NativeFunctionContext = tiforth_scalar::NativeFunctionContext<crate::StmtContext>;

pub(super) fn install() {
    tidb_expr::tiforth_binding::install_functions(|registry| {
        for kind in NativeScalar::ALL {
            registry
                .register_resolver(kind.name(), move |request| bind(kind, request))
                .expect("each native resolved signature is registered once");
        }
    });
}

#[test]
fn the_planner_registry_is_installed_once_across_executor_callers() {
    install();
    tidb_expr::tiforth_binding::install_functions(|_| panic!("duplicate resolver installation"));
}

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
        PreviousLastId | SetLastId | AdvisoryAccess => {
            let function = function()?;
            let (needs, order) = match kind {
                AdvisoryAccess => (LOCKS, OutputMajor),
                _ => (LAST_ID, OutputMajor),
            };
            let requirements = FunctionRequirements::new(needs, order, false);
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
        AdvisoryAcquire => {
            let function = function()?;
            let requirements = FunctionRequirements::new(LOCKS, OutputMajor, true);
            RegisteredScalar::resumable(
                Determinism::MayVary,
                arguments,
                result,
                requirements,
                move |args, _, context| {
                    start_lock(state(context)?, &function, args).map(RowCallProgress::Pending)
                },
            )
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

struct LockLease {
    native: AdvisoryLockAcknowledgement,
    error: Arc<Mutex<Option<tidb_terror::MysqlError>>>,
}

fn native_error(
    error: tidb_exprctx::EvalError,
    slot: &Mutex<Option<tidb_terror::MysqlError>>,
) -> KernelError {
    *slot.lock().unwrap() = Some(error.to_mysql_error());
    KernelError::DiagnosticSink
}

impl ScalarCallAcknowledgement for LockLease {
    fn accept(self: Box<Self>) -> Result<(), KernelError> {
        let Self { native, error } = *self;
        native.accept().map_err(|failure| {
            failure
                .into_eval_error()
                .map_or(KernelError::TypeMismatch, |failure| {
                    native_error(failure, &error)
                })
        })?;
        Ok(())
    }
}

fn lock_failure(
    failure: AdvisoryLockError,
    error: &Mutex<Option<tidb_terror::MysqlError>>,
) -> ScalarCallCompletion {
    let value = failure.into_eval_error().map_or_else(
        || Ok(Scalar::I64(Some(0))),
        |failure| Err(native_error(failure, error)),
    );
    ScalarCallCompletion::new(value, Vec::new())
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

fn start_lock<'a>(
    host: &mut NativeFunctionContext,
    function: &ScalarFunction,
    arguments: &mut dyn Iterator<Item = Scalar<'a>>,
) -> Result<ScalarCallFuture, KernelError> {
    let (name, timeout) = tiforth_scalar::advisory_arguments(function, arguments, &host.ctx)
        .map_err(|error| map_error(host, error))?;
    let wait = host.ctx.start_advisory_lock(name, timeout);
    let error = host.error.clone();
    Ok(Box::pin(async move {
        let permit = match wait {
            Ok(wait) => wait.await,
            Err(failure) => Err(failure),
        };
        match permit {
            Ok(native) => ScalarCallCompletion::new(Ok(Scalar::I64(Some(1))), Vec::new())
                .with_acknowledgement(Box::new(LockLease { native, error })),
            Err(failure) => lock_failure(failure, &error),
        }
    }))
}

#[cfg(test)]
#[path = "shared_wait_contexts.rs"]
mod shared_wait_contexts;
