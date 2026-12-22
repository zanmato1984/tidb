//! The interface used by inner workers. Exercise actual native child calls,
//! BP delivery, host accounting, and the public Executor lifetime together.
use super::*;
use inner::{Bindings, Child};
use tidb_spill_storage::{SpillEncryptionMethod, SpillStorage, SpillStorageSpec};
use tiforth_expression::RuntimeInputKind;
use tiforth_functions::scalar::{ResultType, Scalar, ScalarFunction};

#[derive(Default)]
struct Counts {
    opens: AtomicUsize,
    reads: AtomicUsize,
    closes: AtomicUsize,
    drops: AtomicUsize,
    lanes: Mutex<std::collections::HashSet<std::thread::ThreadId>>,
}

impl Counts {
    fn seen(&self) -> [usize; 4] {
        [&self.opens, &self.reads, &self.closes, &self.drops].map(|v| v.load(Ordering::SeqCst))
    }
}

struct ChildRows {
    meta: ExecutorMeta,
    counts: Arc<Counts>,
    first: i64,
    at: usize,
    fail_on_read: Option<usize>,
}

impl ChildRows {
    fn new(meta: &ExecutorMeta, counts: &Arc<Counts>, first: i64) -> Self {
        Self {
            meta: meta.clone(),
            counts: counts.clone(),
            first,
            at: 0,
            fail_on_read: None,
        }
    }
}

impl Drop for ChildRows {
    fn drop(&mut self) {
        self.counts.drops.fetch_add(1, Ordering::SeqCst);
    }
}

impl Executor for ChildRows {
    fn open(&mut self) -> Result<(), ExecError> {
        self.counts.opens.fetch_add(1, Ordering::SeqCst);
        self.at = 0;
        Ok(())
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        let read = self.counts.reads.fetch_add(1, Ordering::SeqCst) + 1;
        let thread = std::thread::current();
        if thread.name() == Some("tidb-tiforth-inner-io") {
            lock(&self.counts.lanes).insert(thread.id());
        }
        req.reset();
        if self.fail_on_read == Some(read) {
            return Err(ExecError::internal("inner input data error"));
        }
        while self.at < 64 && req.num_rows() < req.required_rows() {
            let n = self.first + self.at as i64;
            req.append_int64(0, n);
            req.append_int64(1, n + 1);
            self.at += 1;
        }
        Ok(())
    }

    fn close(&mut self) -> Result<(), ExecError> {
        self.counts.closes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn schema(&self) -> &Schema {
        self.meta.schema()
    }
    fn ret_field_types(&self) -> &[FieldType] {
        self.meta.ret_field_types()
    }
    fn init_cap(&self) -> usize {
        self.meta.init_cap()
    }
    fn max_chunk_size(&self) -> usize {
        self.meta.max_chunk_size()
    }
    fn new_chunk(&self) -> Chunk {
        self.meta.new_chunk()
    }
}

fn fixture(statement: &crate::StatementMemory) -> (Binding, ExecutorMeta) {
    let cop = ScriptedCop(Arc::new(Mutex::new(mpsc::channel().1)));
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(Arc::new(cop));
    let ctx = crate::StmtContext::for_query_with_memory(statement.clone())
        .with_txn_store(Box::new(store));
    let (binding, _, _, meta) = native_projection(&ctx, false);
    (binding, meta)
}

fn read_all(executor: &mut dyn Executor) -> Vec<(i64, i64)> {
    let mut req = executor.new_chunk();
    let mut rows = vec![];
    loop {
        executor.next(&mut req).unwrap();
        if req.num_rows() == 0 {
            return rows;
        }
        rows.extend(writer_rows(&req));
        assert!(rows.len() <= 64, "reading an old page twice");
    }
}

fn retained() -> Result<(Child, Bindings), ExecError> {
    Ok((Child::Retained, Bindings::default()))
}

#[test]
fn early_close_and_hundreds_of_opens_reuse_the_template_and_lane() {
    in_time(Duration::from_secs(30), || {
        // On this dedicated thread, require a real I/O pull on every read.
        host_run::writer_takes_no_steps(true);
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(
            SpillStorage::open(SpillStorageSpec {
                path: dir.path().into(),
                quota_bytes: -1,
                encryption: SpillEncryptionMethod::Plaintext,
            })
            .unwrap(),
        );
        let statement = crate::StatementMemory::default()
            .with_spill_storage(storage.clone())
            .with_tmp_storage_on_oom(true)
            .with_coprocessor_worker_scope();
        statement.renew_coprocessor_worker_scope();
        let (binding, meta) = fixture(&statement);
        let counts = Arc::new(Counts::default());
        let child = ChildRows::new(&meta, &counts, 0);
        let selection_bytes = child.new_chunk().memory_usage();
        assert!(selection_bytes > 0);
        let mut executor = binding.reopenable_executor(
            Some(Box::new(child)),
            Box::new(retained),
            meta,
            statement.clone(),
            1,
            3,
        );
        let usage = || {
            (
                statement.stmt_tracker().bytes_consumed(),
                statement.bytes_consumed(),
                statement.stmt_disk_tracker().bytes_consumed(),
                storage.global_tracker().bytes_consumed(),
                dir.path().read_dir().unwrap().count(),
            )
        };
        let baseline = usage();
        let before = inner::build_counts();
        let expected: Vec<_> = (1..=64).map(|n| (n, 1)).collect();
        let trackers = || statement.stmt_tracker().get_children_for_test().len();
        let initial = trackers();
        let mut owners: Option<Vec<std::sync::Weak<tidb_memory::Tracker>>> = None;
        for round in 0..=256 {
            executor.open().unwrap();
            let mut current: Vec<_> = statement
                .stmt_tracker()
                .get_children_for_test()
                .into_iter()
                .filter(|t| matches!(t.label(), 2 | 3))
                .collect();
            current.sort_by_key(|t| t.label());
            assert_eq!(
                current.iter().map(|t| t.label()).collect::<Vec<_>>(),
                [2, 3]
            );
            assert_eq!(current[0].bytes_consumed(), selection_bytes);
            assert_eq!(trackers(), initial + 2);
            let current: Vec<_> = current.iter().map(Arc::downgrade).collect();
            if let Some(first) = &owners {
                assert!(first.iter().zip(&current).all(|(a, b)| a.ptr_eq(b)));
            } else {
                owners = Some(current);
            }
            if round == 0 {
                let mut page = executor.new_chunk();
                executor.next(&mut page).unwrap();
                assert_eq!(writer_rows(&page).collect::<Vec<_>>(), expected[..32]);
                // Row 32 fills the parent exactly at the child chunk boundary.
                // Native SelectionExec reads and filters the next chunk before
                // it checks the full parent at the next physical row. The
                // fused path holds that chunk before Projection until Next.
                assert_eq!(counts.seen(), [1, 2, 0, 0]);
            } else {
                assert_eq!(read_all(&mut *executor), expected, "round {round}");
            }
            executor.close().unwrap();
            assert_eq!(
                usage(),
                baseline,
                "reservation/file left after round {round}"
            );
            assert_eq!(inner::build_counts(), (before.0 + 1, before.1 + 1));
            // One floor, one child chunk, no new attached trackers per open.
            assert_eq!(trackers(), initial + 2);
            if round == 0 {
                assert_eq!(counts.seen(), [1, 2, 1, 0]);
            }
        }
        drop(executor);
        // Early close makes no further request. Each complete round reads
        // two chunks, observes EOF while priming and asks again on Next.
        assert_eq!(counts.seen(), [257, 2 + 256 * 4, 257, 1]);
        assert_eq!(lock(&counts.lanes).len(), 1);
    });
}

/// A supplied child arrives opened, as an index join task's reader (#36):
/// the round does not open it again, and closes and releases it.
#[test]
fn fresh_children_are_closed_and_released_before_the_next_lookup() {
    let statement = crate::StatementMemory::default();
    let (binding, meta) = fixture(&statement);
    let counts = Arc::new(Counts::default());
    let seen = counts.clone();
    let child_meta = meta.clone();
    let mut first = 0;
    let mut executor = binding.reopenable_executor(
        None,
        Box::new(move || {
            let mut child = ChildRows::new(&child_meta, &seen, first);
            child.open()?;
            first += 100;
            Ok((Child::Fresh(Box::new(child)), Bindings::default()))
        }),
        meta,
        statement,
        1,
        3,
    );
    assert_eq!(executor.schema().columns.len(), 2);
    assert_eq!(executor.ret_field_types().len(), 2);
    assert_eq!(executor.new_chunk().num_rows(), 0);
    assert_eq!(counts.seen(), [0; 4]);
    for i in 0..2 {
        executor.open().unwrap();
        let rows = read_all(&mut *executor);
        assert_eq!(rows, (1..=64).map(|n| (n + i * 100, 1)).collect::<Vec<_>>());
        executor.close().unwrap();
        assert_eq!(counts.drops.load(Ordering::SeqCst), i as usize + 1);
    }
    assert_eq!(counts.seen(), [2, 6, 2, 2]);
}

#[test]
fn retained_child_takes_new_correlated_and_parameter_slots_each_time() {
    let statement = crate::StatementMemory::default();
    let (mut binding, meta) = fixture(&statement);
    let counts = Arc::new(Counts::default());
    let child = ChildRows::new(&meta, &counts, 0);
    let fields = input_fields(&child).unwrap();
    let ty = ResultType {
        sql_type: fields[0].sql_type,
        nullable: false,
    };
    let outputs = vec![
        (
            "outer".into(),
            BoundExpression::runtime_input(RuntimeInputKind::Correlated, 0, ty).unwrap(),
        ),
        (
            "parameter".into(),
            BoundExpression::runtime_input(RuntimeInputKind::Parameter, 0, ty).unwrap(),
        ),
    ];
    binding.output_schema =
        Arc::new(Projection::<ArrowTypes>::bound_output_schema(&outputs).unwrap());
    binding.operator = BoundOperator::Projection {
        outputs,
        selection: None,
    };
    let mut value = 0;
    let mut executor = binding.reopenable_executor(
        Some(Box::new(child)),
        Box::new(move || {
            value += 1;
            Ok((
                Child::Retained,
                Bindings {
                    correlated: vec![Scalar::I64(Some(value))],
                    parameters: vec![Scalar::I64(Some(value + 10))],
                },
            ))
        }),
        meta,
        statement,
        1,
        3,
    );
    executor.open().unwrap();
    assert_eq!(read_all(&mut *executor), vec![(1, 11); 64]);
    // The direct reopen must do its own close before reusing the child.
    std::thread::spawn(move || {
        executor.open().unwrap();
        assert_eq!(read_all(&mut *executor), vec![(2, 12); 64]);
        executor.close().unwrap();
    })
    .join()
    .unwrap();
    assert_eq!(counts.seen(), [2, 6, 2, 1]);
}

#[test]
fn standalone_selection_rebinds_its_filter_without_compiling_again() {
    let statement = crate::StatementMemory::default();
    let (mut binding, meta) = fixture(&statement);
    let counts = Arc::new(Counts::default());
    let child = ChildRows::new(&meta, &counts, 0);
    let fields = input_fields(&child).unwrap();
    let input = LogicalSchema::new(&fields).unwrap();
    let bound = BoundExpression::runtime_input(
        RuntimeInputKind::Correlated,
        0,
        ResultType {
            sql_type: fields[0].sql_type,
            nullable: false,
        },
    )
    .unwrap();
    let lt = BoundExpression::call(
        ScalarFunction::LtI64,
        [BoundExpression::column(0, input).unwrap(), bound],
    )
    .unwrap();
    binding.output_schema = Arc::new(input_schema(&fields));
    binding.operator = BoundOperator::Selection {
        predicate: vec![lt],
        batched: true,
    };
    let mut cut = -20;
    let before = inner::build_counts();
    let mut executor = binding.reopenable_executor(
        Some(Box::new(child)),
        Box::new(move || {
            cut += 20;
            Ok((
                Child::Retained,
                Bindings {
                    correlated: vec![Scalar::I64(Some(cut))],
                    ..Default::default()
                },
            ))
        }),
        meta,
        statement,
        1,
        3,
    );
    for (limit, reads) in [(0, 3), (20, 7), (40, 11)] {
        executor.open().unwrap();
        assert_eq!(
            read_all(&mut *executor),
            (0..limit).map(|n| (n, n + 1)).collect::<Vec<_>>()
        );
        // No survivors means EOF on the first demand. Each short final
        // batch with survivors needs one further read before returning EOF.
        assert_eq!(counts.reads.load(Ordering::SeqCst), reads);
        executor.close().unwrap();
        assert_eq!(counts.reads.load(Ordering::SeqCst), reads);
    }
    assert_eq!(inner::build_counts(), (before.0 + 1, before.1 + 1));
}

#[test]
fn reopened_selection_propagates_a_child_error_after_a_nonempty_final_batch() {
    let statement = crate::StatementMemory::default();
    let (binding, meta) = fixture(&statement);
    let counts = Arc::new(Counts::default());
    let mut child = ChildRows::new(&meta, &counts, 0);
    child.fail_on_read = Some(4);
    let mut executor = binding.reopenable_executor(
        Some(Box::new(child)),
        Box::new(retained),
        meta,
        statement.clone(),
        1,
        3,
    );
    let baseline = statement.bytes_consumed();
    executor.open().unwrap();
    let mut req = executor.new_chunk();
    for _ in 0..2 {
        executor.next(&mut req).unwrap();
        assert_eq!(req.num_rows(), 32);
    }
    assert_eq!(counts.seen(), [1, 3, 0, 0]);
    let error = executor.next(&mut req).unwrap_err();
    assert!(format!("{error:?}").contains("inner input data error"));
    assert_eq!(req.num_rows(), 0);
    assert_eq!(counts.seen(), [1, 4, 1, 0]);
    assert_eq!(statement.bytes_consumed(), baseline);
    executor.open().unwrap();
    assert_eq!(read_all(&mut *executor).len(), 64);
    executor.close().unwrap();
    assert_eq!(counts.seen(), [2, 8, 2, 0]);
    assert_eq!(statement.bytes_consumed(), baseline);
}

#[test]
fn provider_and_data_errors_are_local_to_a_round() {
    let statement = crate::StatementMemory::default();
    let (binding, meta) = fixture(&statement);
    let counts = Arc::new(Counts::default());
    let mut child = ChildRows::new(&meta, &counts, 0);
    child.fail_on_read = Some(1);
    let mut fail = true;
    let mut executor = binding.reopenable_executor(
        Some(Box::new(child)),
        Box::new(move || {
            if std::mem::take(&mut fail) {
                return Err(ExecError::internal("missing binding"));
            }
            retained()
        }),
        meta,
        statement.clone(),
        1,
        3,
    );
    let before = inner::build_counts();
    let baseline = statement.bytes_consumed();
    assert!(format!("{:?}", executor.open().unwrap_err()).contains("missing binding"));
    assert_eq!(inner::build_counts(), before);
    assert_eq!(counts.seen(), [0; 4]);
    assert_eq!(statement.bytes_consumed(), baseline);
    executor.open().unwrap();
    let mut req = executor.new_chunk();
    let error = executor.next(&mut req).unwrap_err();
    assert!(
        format!("{error:?}").contains("inner input data error"),
        "{error:?}"
    );
    assert_eq!(req.num_rows(), 0);
    assert_eq!(counts.seen(), [1, 1, 1, 0]);
    assert_eq!(statement.bytes_consumed(), baseline);
    executor.open().unwrap();
    assert_eq!(
        read_all(&mut *executor),
        (1..=64).map(|n| (n, 1)).collect::<Vec<_>>()
    );
    executor.close().unwrap();
    assert_eq!(inner::build_counts(), (before.0 + 1, before.1 + 1));
}

/// An index join task's reader arrives opened (#36): when the worker's
/// template fails to compile, the round still closes and releases it, and a
/// later task fails with the same error before its reader is taken.
#[test]
fn a_failed_template_closes_the_opened_fresh_child() {
    let statement = crate::StatementMemory::default();
    let (mut binding, meta) = fixture(&statement);
    let counts = Arc::new(Counts::default());
    binding.operator = BoundOperator::Selection {
        predicate: vec![],
        batched: true,
    };
    let seen = counts.clone();
    let child_meta = meta.clone();
    let mut supplied = 0;
    let mut executor = binding.reopenable_executor(
        None,
        Box::new(move || {
            supplied += 1;
            let mut child = ChildRows::new(&child_meta, &seen, 0);
            child.open()?;
            Ok((Child::Fresh(Box::new(child)), Bindings::default()))
        }),
        meta,
        statement.clone(),
        1,
        3,
    );
    let baseline = statement.bytes_consumed();
    let error = format!("{:?}", executor.open().unwrap_err());
    assert!(error.contains("requires a predicate"), "{error}");
    assert_eq!(counts.seen(), [1, 0, 1, 1]);
    assert_eq!(format!("{:?}", executor.open().unwrap_err()), error);
    assert_eq!(counts.seen(), [1, 0, 1, 1]);
    drop(executor);
    assert_eq!(counts.seen(), [1, 0, 1, 1]);
    assert_eq!(statement.bytes_consumed(), baseline);
}

#[test]
fn compilation_error_replays_without_asking_the_host_for_new_inputs() {
    let statement = crate::StatementMemory::default();
    let (mut binding, meta) = fixture(&statement);
    let counts = Arc::new(Counts::default());
    let child = ChildRows::new(&meta, &counts, 0);
    binding.operator = BoundOperator::Selection {
        predicate: vec![],
        batched: true,
    };
    let mut called = false;
    let mut executor = binding.reopenable_executor(
        Some(Box::new(child)),
        Box::new(move || {
            assert!(!std::mem::replace(&mut called, true));
            retained()
        }),
        meta,
        statement,
        1,
        3,
    );
    let before = inner::build_counts();
    let error = format!("{:?}", executor.open().unwrap_err());
    assert!(error.contains("requires a predicate"), "{error}");
    executor.close().unwrap();
    assert_eq!(format!("{:?}", executor.open().unwrap_err()), error);
    assert_eq!(inner::build_counts(), (before.0 + 1, before.1));
    assert_eq!(counts.seen(), [0; 4]);
}

/// A supplied child of other fields is rejected and still closed: it arrived
/// opened. The template is not rebound.
#[test]
fn a_different_child_schema_is_rejected_closed_and_does_not_rebind() {
    let statement = crate::StatementMemory::default();
    let (binding, meta) = fixture(&statement);
    let counts = Arc::new(Counts::default());
    let mut other = meta.schema().clone();
    other.columns[0].unique_id += 100;
    let other = ExecutorMeta::new(other, 1, 32, 32);
    let mut children = [
        ChildRows::new(&meta, &counts, 0),
        ChildRows::new(&other, &counts, 100),
        ChildRows::new(&meta, &counts, 200),
    ]
    .into_iter();
    let before = inner::build_counts();
    let mut executor = binding.reopenable_executor(
        None,
        Box::new(move || {
            let mut child = children.next().unwrap();
            child.open()?;
            Ok((Child::Fresh(Box::new(child)), Bindings::default()))
        }),
        meta,
        statement,
        1,
        3,
    );
    executor.open().unwrap();
    executor.close().unwrap();
    let error = executor.open().unwrap_err();
    assert!(format!("{error:?}").contains("changed its bound fields"));
    assert_eq!(counts.seen(), [2, 0, 2, 2]);
    executor.open().unwrap();
    assert_eq!(
        read_all(&mut *executor),
        (201..=264).map(|v| (v, 1)).collect::<Vec<_>>()
    );
    drop(executor);
    assert_eq!(counts.seen(), [3, 3, 3, 3]);
    assert_eq!(inner::build_counts(), (before.0 + 1, before.1 + 1));
}

#[test]
fn single_and_reopened_selection_compact_each_sparse_cte_delta() {
    use crate::physical_cte::CteTableReaderExec;
    use tidb_cteutil::CteStorage;

    for reusable in [false, true] {
        let statement = crate::StatementMemory::default();
        let (binding, meta) = fixture(&statement);
        let mut storage = CteStorage::new(
            meta.ret_field_types().to_vec(),
            meta.max_chunk_size(),
            statement.clone(),
        );
        storage.open_and_ref().unwrap();
        let delta = Arc::new(Mutex::new(storage));
        let reader = CteTableReaderExec::new(meta.clone(), delta.clone());
        let mut fragment = binding.fragment(Box::new(reader), meta.clone(), statement, 1, 3, 1);
        if reusable {
            fragment.inner = Some(Box::new(inner::Worker::new(Box::new(retained))));
        }
        // Observe Selection's actual BP output before the writer can fill its
        // own chunk from several successive slices of the same input.
        let handoffs = Arc::new(Mutex::new(Vec::new()));
        let seen = handoffs.clone();
        fragment.hooks.projection = Some(Arc::new(move |page| {
            seen.lock().unwrap().push(page.num_rows());
        }));
        let rounds = if reusable { 3 } else { 1 };
        for round in 0..rounds {
            let mut page = meta.new_chunk();
            let mut expected = Vec::new();
            for i in 0..32 {
                let a = (32 * round + i) as i64;
                let b = if i % 7 == round { a + 1 } else { a };
                page.append_int64(0, a);
                page.append_int64(1, b);
                if a < b {
                    expected.push((b, 1));
                }
            }
            {
                let mut storage = delta.lock().unwrap();
                if round > 0 {
                    storage.reopen().unwrap();
                }
                storage.set_iter(round + 1);
                storage.add_chunk(page).unwrap();
            }
            fragment.open().unwrap();
            assert_eq!(read_all(&mut fragment), expected);
            fragment.close().unwrap();
            let observed = std::mem::take(&mut *handoffs.lock().unwrap());
            assert_eq!(
                observed,
                [expected.len()],
                "reusable={reusable}, round={round}"
            );
        }
        delta.lock().unwrap().deref_and_close().unwrap();
    }
}

#[test]
fn fused_cte_charges_each_copy_without_borrowing_a_cached_column() {
    use crate::physical_cte::CteTableReaderExec;
    use tidb_chunk::alloc::{new_allocator, Allocator};
    use tidb_cteutil::CteStorage;

    let statement = crate::StatementMemory::default();
    let (binding, meta) = fixture(&statement);
    let pool = Arc::new(new_allocator());
    let fields = &meta.ret_field_types()[..1];
    // Reproduce the high band without depending on the preceding SQL.
    // One BIGINT grows from 32 rows to 1,000, then returns to the pool.
    let mut wide = pool.alloc(fields, 32, 1024);
    for n in 0..1000 {
        wide.append_int64(0, n);
    }
    assert_eq!(wide.column(0).get_data_cap(), 9472);
    assert_eq!(wide.column(0).get_null_bitmap_cap(), 128);
    drop(wide);
    pool.reset();

    // Pop before any reset could hide a loan. A second allocation must
    // start cold. Only the wide column is returned for the next probe.
    let check_pool = || {
        let cached = pool.alloc(fields, 32, 1024);
        let probe = pool.alloc(fields, 1, 1024).into_chunk();
        assert_eq!(cached.column(0).get_data_cap(), 9472);
        assert_eq!(cached.column(0).get_null_bitmap_cap(), 128);
        assert_eq!(probe.column(0).get_data_cap(), 8);
        let cold = Chunk::new(fields, 32, 1024);
        assert_eq!(cached.memory_usage() - cold.memory_usage(), 9340);
        drop(cached);
        pool.reset();
    };
    check_pool();

    let mut storage = CteStorage::new(
        meta.ret_field_types().to_vec(),
        meta.max_chunk_size(),
        statement.clone(),
    );
    storage.open_and_ref().unwrap();
    let delta = Arc::new(Mutex::new(storage));
    let reader = CteTableReaderExec::new(
        meta.clone().with_alloc_pool(Some(pool.clone())),
        delta.clone(),
    );
    let mut fragment = binding.fragment(Box::new(reader), meta.clone(), statement.clone(), 1, 3, 1);
    fragment.cte_delta = true;
    fragment.inner = Some(Box::new(inner::Worker::new(Box::new(retained))));
    for (round, rows) in [1, 0, 17, 1].into_iter().enumerate() {
        let copy_bytes = {
            let mut storage = delta.lock().unwrap();
            storage.reopen().unwrap();
            storage.set_iter(round + 1);
            let mut page = meta.new_chunk();
            for a in 0..rows {
                page.append_int64(0, a);
                page.append_int64(1, a + 1);
            }
            if rows == 0 {
                0
            } else {
                let bytes = page.copy_construct_sel().memory_usage();
                storage.add_chunk(page).unwrap();
                bytes
            }
        };
        let baseline = statement.bytes_consumed();
        fragment.open().unwrap();
        let template = fragment.inner.as_ref().unwrap().bound().unwrap();
        let selection = template.chunk.clone().unwrap();
        let floor = template.floor.clone().unwrap();
        assert_eq!(selection.bytes_consumed(), 0);
        assert_eq!(floor.charges(), (0, 0, 0));
        let expected: Vec<_> = (1..=rows).map(|b| (b, 1)).collect();
        assert_eq!(read_all(&mut fragment), expected);
        assert_eq!(selection.bytes_consumed(), copy_bytes);
        let (minimum, live, charged) = floor.charges();
        assert_eq!(minimum, copy_bytes);
        assert_eq!(charged, live.max(copy_bytes));
        fragment.close().unwrap();
        assert_eq!(selection.bytes_consumed(), 0);
        assert_eq!(floor.charges(), (0, 0, 0));
        assert_eq!(statement.bytes_consumed(), baseline);
        check_pool();
    }
    delta.lock().unwrap().deref_and_close().unwrap();
    assert_eq!(statement.bytes_consumed(), 0);
}

#[test]
fn fused_cte_follows_the_native_copy_charge_within_a_round() {
    use crate::physical_cte::CteTableReaderExec;
    use crate::projection::ProjectionExec;
    use std::sync::OnceLock;
    use tidb_cteutil::CteStorage;
    use tidb_expr::expression::Expression;

    let statement = crate::StatementMemory::default();
    let (binding, meta) = fixture(&statement);
    let meta = ExecutorMeta::new(meta.schema().clone(), 1, 4, 4);
    let mut storage = CteStorage::new(meta.ret_field_types().to_vec(), 4, statement.clone());
    storage.open_and_ref().unwrap();
    storage.set_iter(1);
    for start in [0, 4, 8] {
        let mut page = meta.new_chunk();
        for a in start..(start + 4).min(9) {
            page.append_int64(0, a);
            page.append_int64(1, a + 1);
        }
        storage.add_chunk(page).unwrap();
    }
    let delta = Arc::new(Mutex::new(storage));
    let baseline = statement.bytes_consumed();

    // Use a separate reader of the same delta. Disable column swaps so
    // ProjectionExec measures the actual copy through the next read.
    let tracker = statement.operator_tracker(4);
    let mut native = ProjectionExec::new_projection_exec(
        meta.clone(),
        meta.schema()
            .columns
            .iter()
            .cloned()
            .map(Expression::Column)
            .collect(),
        Box::new(CteTableReaderExec::new(meta.clone(), delta.clone())),
        crate::StmtContext::for_query_with_memory(statement.clone()),
        true,
    )
    .with_mem_tracker(tracker.clone());
    native.open().unwrap();
    let mut output = native.new_chunk();
    let mut charges = Vec::new();
    for n in [4, 4, 1, 0] {
        native.next(&mut output).unwrap();
        assert_eq!(output.num_rows(), n);
        if n != 0 {
            charges.push((n, tracker.bytes_consumed()));
        }
    }
    assert_eq!(charges, [(4, 320), (4, 320), (1, 272)]);
    native.close().unwrap();
    assert_eq!(tracker.bytes_consumed(), 0);

    // A writer Next can already have fetched another input. Observe each
    // actual read at the Selection's input, before any further consumption.
    let reader = CteTableReaderExec::new(meta.clone(), delta.clone());
    let mut fragment = binding.fragment(Box::new(reader), meta, statement.clone(), 1, 3, 1);
    fragment.cte_delta = true;
    fragment.inner = Some(Box::new(inner::Worker::new(Box::new(retained))));
    let owners = Arc::new(OnceLock::<(Arc<tidb_memory::Tracker>, Arc<ChargeFloor>)>::new());
    let observed = Arc::new(Mutex::new(Vec::new()));
    let seen = observed.clone();
    let read = owners.clone();
    fragment.hooks.selection = Some(Arc::new(move |page| {
        let (selection, floor) = read.get().unwrap();
        let (minimum, live, charged) = floor.charges();
        seen.lock().unwrap().push((
            page.num_rows(),
            selection.bytes_consumed(),
            minimum,
            live,
            charged,
        ));
    }));
    fragment.open().unwrap();
    let template = fragment.inner.as_ref().unwrap().bound().unwrap();
    let selection = template.chunk.clone().unwrap();
    let floor = template.floor.clone().unwrap();
    assert!(owners.set((selection.clone(), floor.clone())).is_ok());
    assert_eq!(
        read_all(&mut fragment),
        (1..=9).map(|b| (b, 1)).collect::<Vec<_>>()
    );
    let samples = std::mem::take(&mut *observed.lock().unwrap());
    assert_eq!(samples.len(), charges.len());
    for ((n, bytes), (rows, actual, minimum, live, charged)) in charges.into_iter().zip(samples) {
        assert_eq!((rows, actual, minimum), (n, bytes, bytes));
        assert_eq!(charged, live.max(bytes));
    }
    fragment.close().unwrap();
    assert_eq!(selection.bytes_consumed(), 0);
    assert_eq!(floor.charges(), (0, 0, 0));
    assert_eq!(statement.bytes_consumed(), baseline);
    delta.lock().unwrap().deref_and_close().unwrap();
    assert_eq!(statement.bytes_consumed(), 0);
}
