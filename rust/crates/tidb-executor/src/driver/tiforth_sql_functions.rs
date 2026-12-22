//! Install Rust TiDB's SQL resolvers and the state supplied at Projection open.
use std::{
    net::SocketAddr,
    sync::{Arc, Mutex, OnceLock},
};

use tidb_expr::{
    scalar_function::ScalarFunction,
    tiforth_scalar::{self, NativeScalar, NativeScalarError},
    EvalErrorSql,
};
use tidb_exprctx::Columns;
use tidb_sessionctx::{advisory_lock_state::AdvisoryLockError, AdvisoryLockAcknowledgement};
use tiforth_functions::scalar::{
    BindingRequest, BoundCall, Determinism, FunctionRequirements, KernelError, RegisteredScalar,
    RegistryError, ResultType, RowCallProgress, RowResources, Scalar, ScalarCallAcknowledgement,
    ScalarCallCompletion, ScalarCallContext, ScalarCallFuture, SessionCapabilities, SessionEffect,
};

const VARIABLES: SessionCapabilities = SessionCapabilities::service(0);
const LAST_ID: SessionCapabilities = SessionCapabilities::service(1);
const LOCKS: SessionCapabilities = SessionCapabilities::service(2);
const DIGEST_LOOKUP: SessionCapabilities = SessionCapabilities::service(3);
const VALUE_CASTS: SessionCapabilities = SessionCapabilities::service(4);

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
    let trace = tiforth_scalar::trace_sample_calls();
    let registered = match kind {
        Crc32 => RegisteredScalar::synchronous(
            Determinism::Deterministic,
            arguments,
            result,
            FunctionRequirements::default(),
            move |args, _, _| {
                tiforth_scalar::crc32(args.next().ok_or(KernelError::Arity)?, result, trace)
            },
        ),
        PreviousLastId | SetLastId | AdvisoryAccess | CastDecimal => {
            let function = function()?;
            let (needs, order) = match kind {
                AdvisoryAccess => (LOCKS, OutputMajor),
                CastDecimal => (VALUE_CASTS, Independent),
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
                    tiforth_scalar::invoke_native(kind, &function, result, args, &host.ctx, trace)
                        .map_err(|error| map_error(host, error))
                },
            )
        }
        VariableRead | VariableWrite => {
            let requirements = FunctionRequirements::new(VARIABLES, RowMajor, false);
            let scalar = RegisteredScalar::synchronous(
                Determinism::MayVary,
                arguments,
                result,
                requirements,
                move |args, _, context| {
                    let name = args.next().ok_or(KernelError::Arity)?;
                    let Some(name) = name.as_bytes().ok_or(KernelError::TypeMismatch)? else {
                        return Scalar::null_for_type(result.sql_type);
                    };
                    let name = std::str::from_utf8(name).map_err(|_| KernelError::TypeMismatch)?;
                    let host = state(context)?;
                    if matches!(kind, VariableRead) {
                        return tiforth_scalar::read_integer_user_variable(
                            name,
                            result.sql_type,
                            &host.ctx,
                        )
                        .map_err(|error| map_error(host, error));
                    }
                    let value = args.next().ok_or(KernelError::Arity)?;
                    match &value {
                        Scalar::I64(Some(value)) => host
                            .ctx
                            .set_uservar(name, tidb_datatype::Datum::Int(*value)),
                        Scalar::U64(Some(value)) => host
                            .ctx
                            .set_uservar(name, tidb_datatype::Datum::UInt(*value)),
                        value if value.is_null() => {}
                        _ => return Err(KernelError::TypeMismatch),
                    }
                    Ok(value)
                },
            );
            if matches!(kind, VariableWrite) {
                scalar.and_then(RegisteredScalar::strict_null_arguments)
            } else {
                scalar
            }
        }
        AdvisoryAcquire => {
            let function = function()?;
            let requirements = FunctionRequirements::new(LOCKS, OutputMajor, true);
            RegisteredScalar::resumable(
                Determinism::MayVary,
                arguments,
                result,
                requirements,
                move |args, active, context| {
                    start_lock(state(context)?, &function, args, active)
                        .map(RowCallProgress::Pending)
                },
            )
        }
        DecodeDigest => {
            let requirements = FunctionRequirements::new(DIGEST_LOOKUP, Independent, true);
            RegisteredScalar::resumable(
                Determinism::MayVary,
                arguments,
                result,
                requirements,
                move |args, _, context| {
                    let resources = context.resources.ok_or(KernelError::MissingHostMemory)?;
                    let first = args.next().ok_or(KernelError::Arity)?;
                    let second = args.next();
                    let len = 1 + usize::from(second.is_some());
                    let arguments = [first, second.unwrap_or(Scalar::I64(None))];
                    start_digest(state(context)?, &arguments[..len], result, resources)
                        .map(RowCallProgress::Pending)
                },
            )
        }
    }
    .map_err(|_| unsupported())?;
    Ok(registered.into())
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
    session_id: Option<u64>,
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
        let Self {
            native,
            session_id,
            error,
        } = *self;
        native.accept().map_err(|failure| {
            failure
                .into_eval_error()
                .map_or(KernelError::TypeMismatch, |failure| {
                    native_error(failure, &error)
                })
        })?;
        sql_proof_trace!("TiForth SQL GET_LOCK permit accepted session={session_id:?}");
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
    let mut capabilities = LAST_ID.union(LOCKS).union(VALUE_CASTS);
    if ctx.user_vars().is_some() {
        capabilities = capabilities.union(VARIABLES);
    }
    if digest_address().is_some() {
        capabilities = capabilities.union(DIGEST_LOOKUP);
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
    active: usize,
) -> Result<ScalarCallFuture, KernelError> {
    let (name, timeout) = tiforth_scalar::advisory_arguments(function, arguments, &host.ctx)
        .map_err(|error| map_error(host, error))?;
    let session_id = host.ctx.connection_id();
    sql_proof_trace!("TiForth SQL GET_LOCK started session={session_id:?} row={active}");
    let wait = host.ctx.start_advisory_lock(name, timeout);
    let error = host.error.clone();
    Ok(Box::pin(async move {
        let permit = match wait {
            Ok(wait) => wait.await,
            Err(failure) => Err(failure),
        };
        match permit {
            Ok(native) => {
                sql_proof_trace!("TiForth SQL GET_LOCK permit ready session={session_id:?}");
                ScalarCallCompletion::new(Ok(Scalar::I64(Some(1))), Vec::new())
                    .with_acknowledgement(Box::new(LockLease {
                        native,
                        session_id,
                        error,
                    }))
            }
            Err(failure) => lock_failure(failure, &error),
        }
    }))
}

fn start_digest(
    host: &mut NativeFunctionContext,
    arguments: &[Scalar<'_>],
    result: ResultType,
    resources: &RowResources,
) -> Result<ScalarCallFuture, KernelError> {
    use crate::tiforth_digest_socket::DigestSocket;
    use std::{future::poll_fn, time::Duration};
    use tokio::runtime::{Builder, Runtime};

    let address = digest_address().ok_or(KernelError::MissingStatementContext)?;
    let socket = DigestSocket::new(address, Duration::from_secs(30))
        .map_err(|_| KernelError::MissingStatementContext)?;
    let mut job = crate::tiforth_digest_call::start_digest_read(
        socket, arguments, result, &host.ctx, resources,
    )
    .map_err(|error| match error {
        NativeScalarError::Kernel(error) => error,
        NativeScalarError::Native(error) => {
            *host.error.lock().unwrap() = Some(error.to_mysql_error());
            KernelError::DiagnosticSink
        }
    })?;
    // The synchronous SQL session may execute on a regular OS thread.
    // A shared reactor supplies readiness while BP retains and polls the
    // actual job. Dropping that job also drops the in-flight socket.
    static REACTOR: OnceLock<std::io::Result<Runtime>> = OnceLock::new();
    let reactor = REACTOR
        .get_or_init(|| {
            Builder::new_multi_thread()
                .worker_threads(1)
                .enable_io()
                .enable_time()
                .build()
        })
        .as_ref()
        .map_err(|_| KernelError::MissingStatementContext)?;
    Ok(Box::pin(poll_fn(move |cx| {
        let _scope = reactor.enter();
        job.as_mut().poll(cx)
    })))
}

fn digest_address() -> Option<SocketAddr> {
    std::env::var("TIFORTH_EXPERIMENT_SQL_DIGEST_IO")
        .ok()?
        .parse()
        .ok()
}

#[cfg(test)]
#[path = "shared_wait_contexts.rs"]
mod shared_wait_contexts;
