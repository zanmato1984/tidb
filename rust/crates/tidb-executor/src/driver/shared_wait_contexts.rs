//! Exercise one native bound GET_LOCK plan in two open execution contexts.

use std::{
    future::poll_fn,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use arrow_schema::Schema;
use tidb_charset::Collation;
use tidb_datatype::{Datum, FieldType, FieldTypeCode};
use tidb_expr::{constant::Constant, expression::Expression, new_function_base, tiforth_binding};
use tidb_sessionctx::advisory_lock_state::{
    AdvisoryLockLease, AdvisoryLockService, AdvisoryLockSession, LocalAdvisoryLockService,
};
use tidb_sqlkiller::KillSignal;
use tidb_txnkv::rpc::UnaryCancellation;
use tiforth_expression::{BatchStatement, CompiledExpressions, RecordBatchEvaluation};
use tiforth_functions::scalar::{EvalProgress, RowResources};
use tiforth_types::{BatchPage, LogicalSchema, RecordBatchLayout, RecordBatchRows};

use super::{install, AdvisoryLockError, Arc, Mutex, NativeFunctionContext, Scalar};

const LOCK: &str = "shared-wait-context";
const DEADLINE: Duration = Duration::from_secs(10);

struct DelayedGrant {
    backend: LocalAdvisoryLockService,
    calls: AtomicUsize,
    entered: Sender<()>,
    permit: Mutex<Receiver<()>>,
    granted_after_cancel: Sender<bool>,
}

impl AdvisoryLockService for DelayedGrant {
    fn acquire(
        &self,
        name: &str,
        timeout: Duration,
    ) -> Result<Box<dyn AdvisoryLockLease>, AdvisoryLockError> {
        self.backend.acquire(name, timeout)
    }

    fn acquire_cancellable(
        &self,
        name: &str,
        timeout: Duration,
        cancellation: &UnaryCancellation,
    ) -> Result<Box<dyn AdvisoryLockLease>, AdvisoryLockError> {
        if self.calls.fetch_add(1, Ordering::Relaxed) == 0 {
            return self.acquire(name, timeout);
        }
        self.entered.send(()).unwrap();
        self.permit.lock().unwrap().recv_timeout(DEADLINE).unwrap();
        // Deliver an actual backend lease after the waiting caller has gone.
        let lease = self.acquire(name, Duration::ZERO)?;
        self.granted_after_cancel
            .send(cancellation.is_cancelled())
            .unwrap();
        Ok(lease)
    }

    fn is_used(&self, name: &str) -> bool {
        self.backend.is_used(name)
    }
}

#[test]
fn shared_native_advisory_plan_keeps_cancel_and_late_grant_in_its_own_context() {
    let (entered, waiting) = mpsc::channel();
    let (permit, allow) = mpsc::channel();
    let (granted_after_cancel, granted) = mpsc::channel();
    let backend = Arc::new(DelayedGrant {
        backend: LocalAdvisoryLockService::default(),
        calls: AtomicUsize::new(0),
        entered,
        permit: Mutex::new(allow),
        granted_after_cancel,
    });

    let context = |id| {
        let locks = AdvisoryLockSession::new(backend.clone());
        locks.set_owner(id);
        let ctx = crate::StmtContext::for_query()
            .with_connection_id(Some(id))
            .with_advisory_locks(locks.clone());
        let memory = ctx.statement_memory();
        let resources = RowResources::new(tidb_tiforth_statement::bind_page(&memory).unwrap(), 0);
        let host = NativeFunctionContext {
            ctx,
            error: Arc::default(),
        };
        (locks, memory, resources, host)
    };
    let (locks_a, memory_a, resources_a, host_a) = context(41);
    let (locks_b, memory_b, resources_b, host_b) = context(42);

    let string = FieldType::new(FieldTypeCode::VarString).with_collation(Collation::Utf8Mb4Bin);
    let int = FieldType::new(FieldTypeCode::LongLong);
    let call = new_function_base(
        &host_a.ctx,
        "get_lock",
        int.clone(),
        vec![
            Expression::Constant(Constant::new(
                Datum::new_bytes_datum(LOCK.as_bytes().to_vec()),
                string,
            )),
            Expression::Constant(Constant::new(Datum::Int(30), int)),
        ],
    )
    .unwrap();
    install();
    let schema = LogicalSchema::new(&[]).unwrap();
    let (bound, required) = tiforth_binding::attach(
        &mut [call],
        schema,
        &mut false,
        tiforth_binding::AttachOptions {
            capabilities: Some(super::capabilities(&host_a.ctx)),
            ..tiforth_binding::AttachOptions::default()
        },
    )
    .unwrap();
    assert!(required.may_suspend());
    let program = Arc::new(CompiledExpressions::from_bound(&bound, schema).unwrap());
    let result = bound[0].result_type().sql_type;

    // One row without columns.
    let page = BatchPage::try_new(Arc::new(Schema::empty()), vec![], 1).unwrap();
    let evaluation = |host: NativeFunctionContext, resources| {
        RecordBatchEvaluation::new(
            program.clone(),
            Arc::new(RecordBatchLayout::new(schema)),
            page.clone(),
            RecordBatchRows::All,
            resources,
            BatchStatement {
                host: Some(Arc::new(Mutex::new(host))),
                ..BatchStatement::default()
            },
        )
    };
    let mut run_a = evaluation(host_a, resources_a);
    let mut run_b = evaluation(host_b, resources_b);

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    let acquired = runtime.block_on(async {
        tokio::time::timeout(
            DEADLINE,
            poll_fn(|task| {
                let progress = run_a.advance(task, |_, _, _, outputs| {
                    outputs[0].value_at(0, result).unwrap() == Scalar::I64(Some(1))
                });
                match progress.unwrap() {
                    EvalProgress::Waiting => Poll::Pending,
                    EvalProgress::Complete(granted) => Poll::Ready(granted),
                }
            }),
        )
        .await
        .unwrap()
    });
    assert!(acquired);
    assert_eq!(locks_a.owner(LOCK), Some(41));

    let progress_b = run_b.advance(&mut Context::from_waker(Waker::noop()), |_, _, _, _| ());
    assert!(matches!(progress_b.unwrap(), EvalProgress::Waiting));
    waiting.recv_timeout(DEADLINE).unwrap();
    assert!(memory_b.bytes_consumed() > 0);

    // Close B's continuation when its own statement receives KILL, before
    // allowing the backend to return its lease.
    memory_b
        .sql_killer()
        .send_kill_signal(KillSignal::QueryInterrupted);
    drop(run_b);
    assert_eq!(memory_b.bytes_consumed(), 0);
    assert!(!locks_b.has_locks());
    assert_eq!(locks_a.owner(LOCK), Some(41));

    assert!(locks_a.release(LOCK));
    permit.send(()).unwrap();
    assert!(granted.recv_timeout(DEADLINE).unwrap());
    let deadline = Instant::now() + DEADLINE;
    while backend.is_used(LOCK) {
        assert!(
            Instant::now() < deadline,
            "B's late native grant did not refund"
        );
        std::thread::yield_now();
    }
    assert!(!locks_b.has_locks());
    assert_eq!(memory_a.bytes_consumed(), 0);
    locks_a.acquire(LOCK, Duration::ZERO).unwrap();
    assert_eq!(locks_a.owner(LOCK), Some(41));
    assert!(locks_a.release(LOCK));
}
