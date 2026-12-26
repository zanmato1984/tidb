//! The interface used by inner workers. Exercise actual native child calls,
//! BP delivery, host accounting, and the public Executor lifetime together.
use super::*;
use hashjoin::binding::Algorithm;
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
    // Each row's `a` after the row before's.
    step: i64,
    at: usize,
    fail_on_read: Option<usize>,
}

impl ChildRows {
    fn new(meta: &ExecutorMeta, counts: &Arc<Counts>, first: i64) -> Self {
        Self {
            meta: meta.clone(),
            counts: counts.clone(),
            first,
            step: 1,
            at: 0,
            fail_on_read: None,
        }
    }

    /// Its 64 rows in reverse: `a` from `first + 63` down to `first`.
    fn descending(mut self) -> Self {
        self.first += 63;
        self.step = -1;
        self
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
            let n = self.first + self.step * self.at as i64;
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
    let (binding, _, meta) = native_projection(&ctx);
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

/// `binding` as one Selection of the child rows whose first column is below
/// `cut`.
fn keep_below(binding: &mut Binding, child: &ChildRows, cut: BoundExpression) {
    let fields = input_fields(child).unwrap();
    let input = LogicalSchema::new(&fields).unwrap();
    let below = [BoundExpression::column(0, input).unwrap(), cut];
    let predicate = BoundExpression::call(ScalarFunction::LtI64, below).unwrap();
    binding.output_schema = Arc::new(input_schema(&fields));
    binding.stages = vec![selection_stage(3, vec![predicate])];
}

/// The value `keep_below` compares with.
fn cut_at(child: &ChildRows, cut: i64) -> BoundExpression {
    let ty = input_fields(child).unwrap()[0].sql_type;
    BoundExpression::literal(ty, Scalar::I64(Some(cut))).unwrap()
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
                // Row 32 fills the parent: the next chunk waits for the next
                // Next.
                assert_eq!(counts.seen(), [1, 1, 0, 0]);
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
                assert_eq!(counts.seen(), [1, 1, 1, 0]);
            }
        }
        drop(executor);
        // Early close makes no further request. Each complete round reads
        // two chunks and the end.
        assert_eq!(counts.seen(), [257, 1 + 256 * 3, 257, 1]);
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
            BoundExpression::runtime_input(
                RuntimeInputKind::Correlated,
                0,
                ty,
                PhysicalLayout::Default,
            )
            .unwrap(),
        ),
        (
            "parameter".into(),
            BoundExpression::runtime_input(
                RuntimeInputKind::Parameter,
                0,
                ty,
                PhysicalLayout::Default,
            )
            .unwrap(),
        ),
    ];
    binding.output_schema =
        Arc::new(Projection::<TiForthTypes>::bound_output_schema(&outputs).unwrap());
    binding.stages = vec![projection_stage(3, outputs)];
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

/// The first opening compiles a member's program for every execution of its
/// plan. The plan keeps nothing of their statements.
#[test]
fn a_plan_compiles_once_and_holds_no_statement() {
    let (_, meta) = fixture(&crate::StatementMemory::default());
    let counts = Arc::new(Counts::default());
    let (planned, output) = swapped_columns(&meta, &counts);
    let before = inner::program_count();
    for first in [0, 100] {
        let statement = crate::StatementMemory::default();
        let tracker = Arc::downgrade(statement.stmt_tracker());
        let ctx = crate::StmtContext::for_query_with_memory(statement.clone());
        let mut executor = planned.with_statement(&ctx).unwrap().executor(
            Box::new(ChildRows::new(&meta, &counts, first)),
            output.clone(),
            statement.clone(),
            1,
            3,
            1,
            &Arc::default(),
        );
        let expected: Vec<_> = (first..first + 64).map(|n| (n + 1, n)).collect();
        for _ in 0..2 {
            executor.open().unwrap();
            assert_eq!(read_all(&mut *executor), expected);
            executor.close().unwrap();
        }
        drop((executor, ctx, statement));
        assert!(tracker.upgrade().is_none(), "the plan holds a statement");
    }
    assert_eq!(inner::program_count() - before, 1);
}

/// An execution whose child declares a column in another way than the first
/// one's fails, even where its pages would not show it. The plan is not
/// compiled again.
#[test]
fn an_input_the_plan_was_not_compiled_for_is_an_error() {
    let (_, meta) = fixture(&crate::StatementMemory::default());
    let counts = Arc::new(Counts::default());
    let (planned, output) = swapped_columns(&meta, &counts);
    let mut wider = meta.schema().clone();
    wider.columns[1].ret_type.as_mut().unwrap().set_flen(7);
    let wider = ExecutorMeta::new(wider, 1, 32, 32);
    let pages = |meta| {
        let child = ChildRows::new(meta, &counts, 0);
        let fields = input_fields(&child).unwrap();
        let schema = page_schema(LogicalSchema::new(&fields).unwrap());
        (schema, fields[1].sql_type)
    };
    let (first, other) = (pages(&meta), pages(&wider));
    assert_eq!(first.0, other.0);
    assert_ne!(first.1, other.1);

    let before = inner::program_count();
    for (meta, runs) in [(&meta, true), (&wider, false), (&meta, true)] {
        let statement = crate::StatementMemory::default();
        let ctx = crate::StmtContext::for_query_with_memory(statement.clone());
        let mut executor = planned.with_statement(&ctx).unwrap().executor(
            Box::new(ChildRows::new(meta, &counts, 0)),
            output.clone(),
            statement.clone(),
            1,
            3,
            1,
            &Arc::default(),
        );
        if runs {
            executor.open().unwrap();
            assert_eq!(read_all(&mut *executor).len(), 64);
        } else {
            let error = format!("{:?}", executor.open().unwrap_err());
            assert!(error.contains("its plan was compiled for"), "{error}");
        }
        executor.close().unwrap();
        drop(executor);
        assert_eq!(statement.stmt_tracker().bytes_consumed(), 0);
    }
    assert_eq!(inner::program_count() - before, 1);
}

/// A plan's Projection that hands up the two columns of a child of `meta`
/// in the other order, and its meta.
fn swapped_columns(meta: &ExecutorMeta, counts: &Arc<Counts>) -> (PlannedBinding, ExecutorMeta) {
    let mut columns = meta.schema().columns.clone();
    for (index, column) in (0..).zip(&mut columns) {
        column.index = index;
    }
    columns.reverse();
    let child = ChildRows::new(meta, counts, 0);
    let fields = input_fields(&child).unwrap();
    let outputs = columns
        .iter()
        .map(|column| (column.orig_name.clone(), column.ret_type.clone().unwrap()))
        .collect();
    let mut expressions: Vec<_> = columns.iter().cloned().map(Expression::Column).collect();
    let planned = bind_projection_traced(
        &mut expressions,
        outputs,
        LogicalSchema::new(&fields).unwrap(),
        &crate::StmtContext::for_query(),
        &mut false,
        None,
        None,
        None,
        None,
    )
    .unwrap()
    .expect("two columns bind");
    (planned, ExecutorMeta::new(Schema::new(columns), 3, 32, 32))
}

#[test]
fn standalone_selection_rebinds_its_filter_without_compiling_again() {
    let statement = crate::StatementMemory::default();
    let (mut binding, meta) = fixture(&statement);
    let counts = Arc::new(Counts::default());
    let child = ChildRows::new(&meta, &counts, 0);
    let bound = BoundExpression::runtime_input(
        RuntimeInputKind::Correlated,
        0,
        ResultType {
            sql_type: input_fields(&child).unwrap()[0].sql_type,
            nullable: false,
        },
        PhysicalLayout::Default,
    )
    .unwrap();
    keep_below(&mut binding, &child, bound);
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
    let (mut binding, meta) = fixture(&statement);
    let counts = Arc::new(Counts::default());
    let mut child = ChildRows::new(&meta, &counts, 0);
    child.fail_on_read = Some(4);
    let cut = cut_at(&child, 40);
    keep_below(&mut binding, &child, cut);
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
    for rows in [32, 8] {
        executor.next(&mut req).unwrap();
        assert_eq!(req.num_rows(), rows);
    }
    // The second Next read the child to its end to fill its chunk.
    assert_eq!(counts.seen(), [1, 3, 0, 0]);
    let error = executor.next(&mut req).unwrap_err();
    assert!(format!("{error:?}").contains("inner input data error"));
    assert_eq!(req.num_rows(), 0);
    assert_eq!(counts.seen(), [1, 4, 1, 0]);
    assert_eq!(statement.bytes_consumed(), baseline);
    executor.open().unwrap();
    assert_eq!(read_all(&mut *executor).len(), 40);
    executor.close().unwrap();
    assert_eq!(counts.seen(), [2, 8, 2, 0]);
    assert_eq!(statement.bytes_consumed(), baseline);
}

/// Unlike a row's error, a failed read is not held behind the rows the Next
/// has: the server repeats such a statement only before its first row.
#[test]
fn a_failed_read_fails_the_next_that_holds_rows() {
    let statement = crate::StatementMemory::default();
    let (mut binding, meta) = fixture(&statement);
    let counts = Arc::new(Counts::default());
    let mut child = ChildRows::new(&meta, &counts, 0);
    // The first read leaves 20 rows; the second is in the same Next.
    child.fail_on_read = Some(2);
    let cut = cut_at(&child, 20);
    keep_below(&mut binding, &child, cut);
    let mut executor = binding.reopenable_executor(
        Some(Box::new(child)),
        Box::new(retained),
        meta,
        statement,
        1,
        3,
    );
    executor.open().unwrap();
    let mut req = executor.new_chunk();
    let error = executor.next(&mut req).unwrap_err();
    assert!(
        format!("{error:?}").contains("inner input data error"),
        "{error:?}"
    );
    assert_eq!((req.num_rows(), counts.seen()[1]), (0, 2));
    executor.close().unwrap();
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
    binding.stages = vec![selection_stage(3, vec![])];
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
    binding.stages = vec![selection_stage(3, vec![])];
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
    other.columns[0].orig_name = "other".into();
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
            seen.lock().unwrap().push(page.len());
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
            page.len(),
            selection.bytes_consumed(),
            minimum,
            live,
            charged,
        ));
    }));
    fragment.open().unwrap();
    let template = fragment.template().unwrap();
    let selection = template.charges.chunk.clone().unwrap();
    let floor = template.charges.floors[1].clone().unwrap();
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

/// Each TiForth route takes its chunks of its native child's rows from the
/// session's chunk allocator as the native operators it replaces take them
/// (`ChildChunks`): as many, of the same capacities, in the same order. The
/// allocator records each chunk taken from it; the routes and the native
/// executors read the same child, every request taken outside it.
mod child_chunk_draws {
    use super::*;
    use tidb_chunk::alloc::{AllocatedChunk, Allocator, ChunkAllocator};
    use tidb_expr::expression::Expression;

    /// The session's allocator, recording each chunk taken from it (Go
    /// `AllocPool.Alloc`) in order: its column types and its capacity. The
    /// pool hands a draw the columns of its types returned to it before, in
    /// the order they were registered, so a route matches native only by
    /// the whole sequence.
    #[derive(Default)]
    struct DrawnPool {
        pool: ChunkAllocator,
        draws: Mutex<Vec<(String, usize)>>,
    }

    impl Allocator for DrawnPool {
        fn alloc(
            &self,
            fields: &[FieldType],
            capacity: usize,
            max_chunk_size: usize,
        ) -> AllocatedChunk {
            self.draws
                .lock()
                .unwrap()
                .push((format!("{fields:?}"), capacity));
            self.pool.alloc(fields, capacity, max_chunk_size)
        }

        fn check_reuse_alloc_size(&self) -> bool {
            self.pool.check_reuse_alloc_size()
        }

        fn reset(&self) {
            self.pool.reset()
        }
    }

    impl DrawnPool {
        fn draws(&self) -> Vec<(String, usize)> {
            self.draws.lock().unwrap().clone()
        }

        fn capacities(&self) -> Vec<usize> {
            capacities(&self.draws())
        }
    }

    fn capacities(draws: &[(String, usize)]) -> Vec<usize> {
        draws.iter().map(|&(_, capacity)| capacity).collect()
    }

    /// `meta`, taking its chunks from `pool`.
    fn pooled_meta(pool: &Arc<DrawnPool>, meta: &ExecutorMeta) -> ExecutorMeta {
        let pool: Arc<dyn Allocator> = pool.clone();
        meta.clone().with_alloc_pool(Some(pool))
    }

    /// Opens `executor`, reads it to its end into a request taken outside
    /// the pool, and closes it: the rows it returned.
    fn run(executor: &mut dyn Executor) -> usize {
        executor.open().unwrap();
        let mut req = Chunk::new(executor.ret_field_types(), 32, 32);
        let mut rows = 0;
        loop {
            executor.next(&mut req).unwrap();
            if req.num_rows() == 0 {
                break;
            }
            rows += req.num_rows();
        }
        executor.close().unwrap();
        rows
    }

    /// The native ProjectionExec of `workers` workers over `child`, its
    /// output `meta`'s columns.
    fn projection(
        meta: &ExecutorMeta,
        child: Box<dyn Executor>,
        statement: &crate::StatementMemory,
        workers: usize,
    ) -> Box<dyn Executor> {
        let columns = meta
            .schema()
            .columns
            .iter()
            .cloned()
            .map(Expression::Column)
            .collect();
        Box::new(
            crate::projection::ProjectionExec::new_projection_exec(
                meta.clone(),
                columns,
                child,
                crate::StmtContext::for_query_with_memory(statement.clone()),
                true,
            )
            .with_workers(workers),
        )
    }

    /// The native SelectionExec over `child`, passing every row.
    fn selection(
        meta: &ExecutorMeta,
        child: Box<dyn Executor>,
        statement: &crate::StatementMemory,
    ) -> Box<dyn Executor> {
        Box::new(crate::selection::SelectionExec::new(
            meta.clone(),
            Vec::new(),
            child,
            crate::StmtContext::for_query_with_memory(statement.clone()),
            statement.clone(),
        ))
    }

    /// Reads `source` to its end as the window and join routes read it:
    /// Open, every page, Close. The rows it read.
    fn read_source(source: &mut Source) -> usize {
        let statement = crate::StatementMemory::new(1 << 20, tidb_vardef::OomAction::Log, 1);
        let schema = {
            let fields = input_fields(source.reader.as_ref()).unwrap();
            page_schema(LogicalSchema::new(&fields).unwrap())
        };
        let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
        let outlet = Outlet::new();
        source.open(&statement, 2).unwrap();
        let mut rows = 0;
        while let Some(page) = source.read(&schema, &memory, &statement, &outlet).unwrap() {
            rows += page.num_rows();
        }
        source.input.take();
        source.reader.close().unwrap();
        rows
    }

    // D2: the bare Projection route at one task takes one chunk from the
    // pool at Open, which every read reuses, as the native serial
    // ProjectionExec; at three tasks none, as its parallel path (Go
    // `prepare`'s `NewFirstChunk`).
    #[test]
    fn a_bare_projection_route_takes_its_child_chunk_as_the_native_projection() {
        for (tasks, expected) in [(1, vec![32_usize]), (3, Vec::new())] {
            let statement = crate::StatementMemory::default();
            let (mut binding, meta) = fixture(&statement);
            binding.stages.remove(0);
            let counts = Arc::new(Counts::default());
            let routed = Arc::new(DrawnPool::default());
            let child = ChildRows::new(&pooled_meta(&routed, &meta), &counts, 0);
            let mut fragment = binding.fragment(
                Box::new(child),
                meta.clone(),
                statement.clone(),
                1,
                3,
                tasks,
            );
            assert_eq!(run(&mut fragment), 64, "tasks {tasks}");
            drop(fragment);
            let native = Arc::new(DrawnPool::default());
            let child = ChildRows::new(&pooled_meta(&native, &meta), &counts, 0);
            let workers = NativeCharge::workers_of(tasks);
            let mut native_projection = projection(&meta, Box::new(child), &statement, workers);
            assert_eq!(run(native_projection.as_mut()), 64, "tasks {tasks}");
            assert_eq!(routed.draws(), native.draws(), "tasks {tasks}");
            assert_eq!(routed.capacities(), expected, "tasks {tasks}");
        }
    }

    // The fused Selection + Projection route: the native SelectionExec's
    // chunk from the pool at Open; and on the native ProjectionExec's serial
    // path its own over the Selection, also at Open.
    #[test]
    fn a_filter_projection_route_takes_its_child_chunks_as_the_native_selection_and_projection() {
        for (tasks, expected) in [(1, vec![32_usize, 32]), (3, vec![32])] {
            let statement = crate::StatementMemory::default();
            let (binding, meta) = fixture(&statement);
            let counts = Arc::new(Counts::default());
            let routed = Arc::new(DrawnPool::default());
            let child = ChildRows::new(&pooled_meta(&routed, &meta), &counts, 0);
            let mut fragment = binding.fragment(
                Box::new(child),
                pooled_meta(&routed, &meta),
                statement.clone(),
                1,
                3,
                tasks,
            );
            assert_eq!(run(&mut fragment), 64, "tasks {tasks}");
            drop(fragment);
            let native = Arc::new(DrawnPool::default());
            let child = ChildRows::new(&pooled_meta(&native, &meta), &counts, 0);
            let selected = selection(&pooled_meta(&native, &meta), Box::new(child), &statement);
            let workers = NativeCharge::workers_of(tasks);
            let mut native_projection =
                projection(&pooled_meta(&native, &meta), selected, &statement, workers);
            assert_eq!(run(native_projection.as_mut()), 64, "tasks {tasks}");
            assert_eq!(routed.draws(), native.draws(), "tasks {tasks}");
            assert_eq!(routed.capacities(), expected, "tasks {tasks}");
        }
    }

    // Under a LIMIT too: the native LimitExec's chunk, then the serial
    // ProjectionExec's at the LIMIT's init cap (`build_limit`: its count, at
    // most a chunk), each from the pool at its Open.
    #[test]
    fn a_limit_route_takes_its_child_chunks_as_the_native_selection_limit_and_projection() {
        for (count, expected) in [(5_usize, vec![32_usize, 32, 5]), (40, vec![32, 32, 32])] {
            let statement = crate::StatementMemory::default();
            let (mut binding, meta) = fixture(&statement);
            let operator = StageOperator::Limit {
                offset: 0,
                count: count as u64,
                columns: None,
            };
            binding.stages.insert(1, FragmentStage::new(4, operator));
            let counts = Arc::new(Counts::default());
            let routed = Arc::new(DrawnPool::default());
            let child = ChildRows::new(&pooled_meta(&routed, &meta), &counts, 0);
            let mut fragment = binding.fragment(
                Box::new(child),
                pooled_meta(&routed, &meta),
                statement.clone(),
                1,
                3,
                1,
            );
            assert_eq!(run(&mut fragment), count, "LIMIT {count}");
            drop(fragment);
            let native = Arc::new(DrawnPool::default());
            let child = ChildRows::new(&pooled_meta(&native, &meta), &counts, 0);
            let selected = selection(&pooled_meta(&native, &meta), Box::new(child), &statement);
            let limit_meta = ExecutorMeta::new(
                meta.schema().clone(),
                4,
                count.min(meta.max_chunk_size()),
                meta.max_chunk_size(),
            );
            let limited = Box::new(crate::LimitExec::new(
                pooled_meta(&native, &limit_meta),
                0,
                count as u64,
                selected,
            ));
            let workers = NativeCharge::workers_of(1);
            let mut native_projection =
                projection(&pooled_meta(&native, &meta), limited, &statement, workers);
            assert_eq!(run(native_projection.as_mut()), count, "LIMIT {count}");
            assert_eq!(routed.draws(), native.draws(), "LIMIT {count}");
            assert_eq!(routed.capacities(), expected, "LIMIT {count}");
        }
    }

    /// The native window of the window-route tests over `child`, its output
    /// `child_meta`'s columns and a ROW_NUMBER, its meta from `pool`.
    fn native_window(
        pool: &Arc<DrawnPool>,
        child_meta: &ExecutorMeta,
        child: Box<dyn Executor>,
        statement: &crate::StatementMemory,
        pipelined: bool,
    ) -> Box<dyn Executor> {
        native_window_framed(
            pool,
            child_meta,
            child,
            statement,
            pipelined,
            None,
            Vec::new(),
        )
    }

    /// [`native_window`] over `frame`, ordered by `order_by`.
    fn native_window_framed(
        pool: &Arc<DrawnPool>,
        child_meta: &ExecutorMeta,
        child: Box<dyn Executor>,
        statement: &crate::StatementMemory,
        pipelined: bool,
        frame: Option<tidb_planner_core_operator_logicalop::window::WindowFrame>,
        order_by: Vec<(Column, bool)>,
    ) -> Box<dyn Executor> {
        let ctx = crate::StmtContext::for_query_with_memory(statement.clone());
        let row_number =
            tidb_expression_aggregation::WindowFuncDesc::new(&ctx, "row_number", Vec::new(), false)
                .unwrap()
                .unwrap();
        let plan = tidb_executor_windows::WindowPlan {
            partition_by: Vec::new(),
            order_by,
            window_func_descs: vec![row_number],
            frame,
        };
        tidb_executor_windows::build(
            pooled_meta(pool, &window_meta(child_meta)),
            ctx,
            plan,
            child,
            false,
            pipelined,
        )
        .unwrap()
    }

    /// The window-route tests' window output: `child_meta`'s columns and a
    /// BIGINT.
    fn window_meta(child_meta: &ExecutorMeta) -> ExecutorMeta {
        let mut columns = child_meta.schema().columns.clone();
        let mut result = Column::new(3, FieldType::new(FieldTypeCode::LongLong));
        result.id = 3;
        result.index = 2;
        columns.push(result);
        ExecutorMeta::new(Schema::new(columns), 4, 32, 32)
    }

    // The window route's source: a chunk from the pool for every read, the
    // read that ends the input included, as the native WindowExec's and
    // PipelinedWindowExec's `fetch_child`, each read that returned rows
    // followed by the window's result chunk; and the one the native
    // PipelinedWindowExec takes when it is built.
    #[test]
    fn a_window_route_takes_a_child_chunk_for_every_read_as_the_native_window() {
        for pipelined in [false, true] {
            let statement = crate::StatementMemory::default();
            let (_, meta) = fixture(&statement);
            let counts = Arc::new(Counts::default());
            let routed = Arc::new(DrawnPool::default());
            let child = ChildRows::new(&pooled_meta(&routed, &meta), &counts, 0);
            let window = pooled_meta(&routed, &window_meta(&meta));
            let mut source = Source::new(
                Box::new(child),
                window_chunks(pipelined, &window, false),
                &Arc::default(),
                0,
                Arc::default(),
            );
            assert_eq!(read_source(&mut source), 64);
            drop(source);
            let native = Arc::new(DrawnPool::default());
            let child = ChildRows::new(&pooled_meta(&native, &meta), &counts, 0);
            let mut window = native_window(&native, &meta, Box::new(child), &statement, pipelined);
            assert_eq!(run(window.as_mut()), 64, "pipelined {pipelined}");
            assert_eq!(routed.draws(), native.draws(), "pipelined {pipelined}");
            // Three reads (32, 32, the end), two result chunks.
            assert_eq!(
                native.draws().len(),
                5 + usize::from(pipelined),
                "pipelined {pipelined}"
            );
        }
    }

    // The partition window route replaces a native window over a Sort: the
    // Sort's fetches of the child, then the window's fetches of the sorted
    // rows, each that returned rows followed by its result chunk, and the
    // fetch that ends them. After the first page's result chunk, which the
    // route takes when the child ends, each Next that returns a result
    // chunk takes the next fetch and its result chunk, as the native
    // window's Next does (`Source::fetch_after_delivery`, replayed here).
    #[test]
    fn a_partition_window_route_takes_the_chunks_of_the_native_window_over_its_sort() {
        for pipelined in [false, true] {
            let statement = crate::StatementMemory::default();
            let (_, meta) = fixture(&statement);
            let counts = Arc::new(Counts::default());
            let routed = Arc::new(DrawnPool::default());
            let child = ChildRows::new(&pooled_meta(&routed, &meta), &counts, 0);
            let window = pooled_meta(&routed, &window_meta(&meta));
            let mut source = Source::new(
                Box::new(child),
                window_chunks(pipelined, &window, true),
                &Arc::default(),
                0,
                Arc::default(),
            );
            assert_eq!(read_source(&mut source), 64);
            // Two pages of 32: the Nexts that return them take the second
            // fetch and its result chunk, then the fetch that ends them.
            let mut nexts = 0;
            while source.fetch_after_delivery().unwrap() {
                nexts += 1;
            }
            assert_eq!(nexts, 2, "pipelined {pipelined}");
            drop(source);
            let native = Arc::new(DrawnPool::default());
            let child = ChildRows::new(&pooled_meta(&native, &meta), &counts, 0);
            let ctx = crate::StmtContext::for_query_with_memory(statement.clone());
            let sort = tidb_executor_sortexec::SortExec::new(
                pooled_meta(&native, &meta),
                Vec::new(),
                Box::new(child),
                ctx,
                statement.clone(),
            );
            let mut window = native_window(&native, &meta, Box::new(sort), &statement, pipelined);
            assert_eq!(run(window.as_mut()), 64, "pipelined {pipelined}");
            assert_eq!(routed.draws(), native.draws(), "pipelined {pipelined}");
        }
    }

    /// The sorted pages of `pages` rows each, as the partition window
    /// route's writer writes them: column `a` of the fixture's rows in
    /// order (`ChildRows`, `descending` or not), the replays' windows'
    /// ORDER BY key, if any (they have no PARTITION BY).
    fn sorted_pages(pages: &[usize], descending: bool) -> Vec<Chunk> {
        let (first, step) = if descending { (63, -1) } else { (0, 1) };
        let mut at = 0;
        pages
            .iter()
            .map(|&rows| {
                let mut page = Chunk::new(&[FieldType::new(FieldTypeCode::LongLong)], rows, rows);
                for _ in 0..rows {
                    page.append_int64(0, first + step * at);
                    at += 1;
                }
                page
            })
            .collect()
    }

    /// The partition window route's Next that returned sorted page `page`
    /// (of `pages`, the rows of each), replayed over `source` as
    /// `Run::look_ahead` runs it: the page is seen once written, then the
    /// fetches its native window makes before that Next returns
    /// (`NativeFetches::step`), each fetch a `Source::fetch_after_delivery`,
    /// each page looked at ahead written and seen. The rows of the pages not
    /// seen are known (`LookAhead::note_end`). `fetched`: the fetches of the
    /// sorted rows taken so far.
    fn replay_next(
        source: &mut Source,
        fetches: &mut NativeFetches,
        fetched: &mut usize,
        page: usize,
        pages: &mut [Chunk],
    ) {
        if fetches.seen() < page {
            fetches.see(&mut pages[page - 1]).unwrap();
        }
        loop {
            fetches.unseen(pages[fetches.seen()..].iter().map(Chunk::num_rows));
            match fetches.step(page, *fetched).unwrap() {
                FetchStep::Done => return,
                FetchStep::Fetch => {
                    if !source.fetch_after_delivery().unwrap() {
                        return;
                    }
                    *fetched += 1;
                }
                FetchStep::See => {
                    let Some(next) = pages.get_mut(fetches.seen()) else {
                        return;
                    };
                    fetches.see(next).unwrap();
                }
            }
        }
    }

    /// The pool draws of the partition window route over the fixture's 64
    /// rows (one partition of two 32-row sorted pages) under a parent that
    /// takes a chunk of the window's output from the pool before each Next,
    /// as an outer Sort does (`SortExec::fetch_and_sort`), then those of the
    /// native window over `frame`, `pipelined` or not, over a Sort under the
    /// same parent. The route's reads are held until its first Next; each
    /// Next that returns a page makes its native window's fetches
    /// (`replay_next`).
    fn partition_longer_than_a_page(
        pipelined: bool,
        frame: Option<tidb_planner_core_operator_logicalop::window::WindowFrame>,
    ) -> (Vec<(String, usize)>, Vec<(String, usize)>) {
        partition_window_draws(pipelined, frame, false, false)
    }

    /// [`partition_longer_than_a_page`], the windows ordered by the
    /// fixture's `a` (`ordered`), `descending` or not, its rows in that
    /// order (`ChildRows::descending`): `frame` builds over that key.
    fn partition_window_draws(
        pipelined: bool,
        frame: Option<tidb_planner_core_operator_logicalop::window::WindowFrame>,
        ordered: bool,
        descending: bool,
    ) -> (Vec<(String, usize)>, Vec<(String, usize)>) {
        let statement = crate::StatementMemory::default();
        let (_, meta) = fixture(&statement);
        let order_by = if ordered {
            vec![(meta.schema().columns[0].clone(), descending)]
        } else {
            Vec::new()
        };
        let child_rows = |meta: &ExecutorMeta, counts: &Arc<Counts>| {
            let child = ChildRows::new(meta, counts, 0);
            if descending {
                child.descending()
            } else {
                child
            }
        };
        let counts = Arc::new(Counts::default());
        let output = window_meta(&meta);
        // The parent's chunk of the window's output, from the pool.
        let parent = |pool: &Arc<DrawnPool>| drop(pooled_meta(pool, &output).new_chunk());
        let routed = Arc::new(DrawnPool::default());
        let child = child_rows(&pooled_meta(&routed, &meta), &counts);
        let window = pooled_meta(&routed, &output);
        let mut source = Source::new(
            Box::new(child),
            window_chunks(pipelined, &window, true),
            &Arc::default(),
            0,
            Arc::default(),
        );
        let ctx = crate::StmtContext::for_query_with_memory(statement.clone());
        let plan = NativeFetchPlan::of(
            Vec::new(),
            order_by.clone(),
            frame.as_ref(),
            pipelined,
            &ctx,
        )
        .unwrap();
        let mut fetches = NativeFetches::new(&plan).unwrap();
        // Before Next 1; then its reads, held until it.
        parent(&routed);
        assert_eq!(read_source(&mut source), 64);
        // Every sorted page is known once the child ended
        // (`Outlet::reads_ended`), and the first fetch was taken then.
        let mut pages = sorted_pages(&[32, 32], descending);
        fetches.end(pages.len());
        let mut fetched = 1;
        // Nexts 1 and 2 return the two pages, each followed by the parent's
        // next chunk; Next 3 returns nothing, every fetch taken.
        for page in 1..=pages.len() {
            replay_next(&mut source, &mut fetches, &mut fetched, page, &mut pages);
            parent(&routed);
        }
        assert!(!source.fetch_after_delivery().unwrap());
        drop(source);
        let native = Arc::new(DrawnPool::default());
        let child = child_rows(&pooled_meta(&native, &meta), &counts);
        let sort = tidb_executor_sortexec::SortExec::new(
            pooled_meta(&native, &meta),
            Vec::new(),
            Box::new(child),
            crate::StmtContext::for_query_with_memory(statement.clone()),
            statement.clone(),
        );
        let mut window = native_window_framed(
            &native,
            &meta,
            Box::new(sort),
            &statement,
            pipelined,
            frame,
            order_by,
        );
        window.open().unwrap();
        let mut req = Chunk::new(window.ret_field_types(), 32, 32);
        let mut rows = 0;
        loop {
            parent(&native);
            window.next(&mut req).unwrap();
            if req.num_rows() == 0 {
                break;
            }
            rows += req.num_rows();
        }
        window.close().unwrap();
        assert_eq!(rows, 64, "pipelined {pipelined}");
        (routed.draws(), native.draws())
    }

    /// A ROWS frame bound `start` .. `end`.
    fn rows_frame(
        start: tidb_planner_core_operator_logicalop::window::FrameBound,
        end: tidb_planner_core_operator_logicalop::window::FrameBound,
    ) -> tidb_planner_core_operator_logicalop::window::WindowFrame {
        tidb_planner_core_operator_logicalop::window::WindowFrame {
            frame_type: tidb_planner_core_operator_logicalop::window::FrameType::Rows,
            start: Some(start),
            end: Some(end),
        }
    }

    // A partition longer than a sorted page under a drawing parent: the
    // route's Nexts make their native window's fetches, in native's order
    // (#229 design A, `Run::look_ahead`).
    //
    // - Not pipelined: the WindowExec's Next consumes whole partitions: the
    //   last group of a fetch fetches the next one while the partition goes
    //   on to that fetch's end (`window.rs` `consume_one_group`,
    //   `meet_last_group`), so Next 1 takes every page of the partition and
    //   the fetch that ends it, before the parent's chunk: S1, f1, T1, T2,
    //   T3, r1, f2, r2, f3, S2, S3. Before design A the route took f3 in
    //   Next 2, after S2 (pinned as a swap of two draws, #229 r4).
    // - Pipelined, over ROW_NUMBER's own frame (ROWS CURRENT ROW .. CURRENT
    //   ROW): page 1 is ready once row 32 is produced, which needs page 2
    //   only (`pipelined_window.rs` `first_result_chunk_not_ready`,
    //   `enough_to_produce`): f3 comes in Next 2, after S2.
    #[test]
    fn a_partition_window_route_over_a_partition_longer_than_a_page_under_a_drawing_parent() {
        use tidb_planner_core_operator_logicalop::window::{BoundType, FrameBound};
        let current_row = || FrameBound {
            bound_type: BoundType::CurrentRow,
            ..FrameBound::default()
        };
        for pipelined in [false, true] {
            let frame = pipelined.then(|| rows_frame(current_row(), current_row()));
            let (routed, native) = partition_longer_than_a_page(pipelined, frame);
            // And the chunk the PipelinedWindowExec takes when it is built.
            let draws = 11 + usize::from(pipelined);
            assert_eq!(native.len(), draws, "pipelined {pipelined}: {native:?}");
            assert_eq!(routed, native, "pipelined {pipelined}");
        }
    }

    // The pipelined window over `ROWS BETWEEN 1 FOLLOWING AND 40 FOLLOWING`
    // (the partition window route binds `n FOLLOWING .. m FOLLOWING`), whose
    // frame reaches past the page end: page 1 is ready once its row 31 is
    // produced and dropped (`produce`'s `extend`: row 31's frame starts at
    // 32), and row 31's frame ends past the partition's 64 rows, so its
    // production needs the whole partition (`enough_to_produce` holds only
    // once `whole`): Next 1 fetches page 2 and the fetch that ends the
    // sorted rows before it returns, before the parent's chunk. A route
    // that fetches one page ahead takes f3 in Next 2, after S2.
    #[test]
    fn a_pipelined_partition_window_route_whose_frame_reaches_past_the_page_end() {
        use tidb_planner_core_operator_logicalop::window::{BoundType, FrameBound};
        let following = |num| FrameBound {
            bound_type: BoundType::Following,
            num,
            ..FrameBound::default()
        };
        let frame = rows_frame(following(1), following(40));
        let (routed, native) = partition_longer_than_a_page(true, Some(frame));
        // The chunk the PipelinedWindowExec takes when it is built, then
        // S1, f1, T1, T2, T3, r1, f2, r2, f3, S2, S3.
        assert_eq!(native.len(), 12, "{native:?}");
        assert_eq!(routed, native);
    }

    // The pipelined window over `RANGE BETWEEN 1 PRECEDING AND 40
    // FOLLOWING`, ordered by `a` (0..63 ascending, or 63..0 descending), whose
    // frame reaches past the page end: page 1 is ready once a row whose frame
    // starts past row 31 is produced and drops it (`produce`'s `extend`):
    // row 33 (its frame starts at `a` 32, row 32), whose frame ends past the
    // partition's 64 rows, so its production needs the whole partition
    // (`enough_to_produce` holds only once `whole`): Next 1 fetches page 2
    // and the fetch that ends the sorted rows before it returns, before the
    // parent's chunk, as its RANGE replay finds with native's own edges
    // (`RangeFetches`). The route's one fetch ahead for RANGE before this
    // (`FetchRule::NextOnly`) took f3 in Next 2, after S2.
    #[test]
    fn a_pipelined_partition_window_route_whose_range_frame_reaches_past_the_page_end() {
        use tidb_planner_core_operator_logicalop::window::BoundType;
        let statement = crate::StatementMemory::default();
        let (_, meta) = fixture(&statement);
        let key = meta.schema().columns[0].clone();
        for descending in [false, true] {
            let frame = tidb_planner_core_operator_logicalop::window::WindowFrame {
                frame_type: tidb_planner_core_operator_logicalop::window::FrameType::Ranges,
                start: Some(range_edge(&key, BoundType::Preceding, 1, descending)),
                end: Some(range_edge(&key, BoundType::Following, 40, descending)),
            };
            let (routed, native) = partition_window_draws(true, Some(frame), true, descending);
            // The chunk the PipelinedWindowExec takes when it is built, then
            // S1, f1, T1, T2, T3, r1, f2, r2, f3, S2, S3.
            assert_eq!(native.len(), 12, "descending {descending}: {native:?}");
            assert_eq!(routed, native, "descending {descending}");
        }
    }

    // The window routes take nothing from the pool, and read nothing, before
    // their first Next: the native window (and the Sort a partition window
    // replaces) fetches at its first Next, and its parent may take its own
    // chunk from the pool before it (a LIMIT at its Open, an outer Sort
    // before each Next). The run started at Open settles with its task's
    // read held back (`NativeInput::reads_held`); with no hold it reads at
    // once, and takes its result chunk (the partition window: at the end of
    // its input) from the pool.
    fn takes_nothing_before_its_first_next(partition: bool) {
        in_time(Duration::from_secs(60), move || {
            let (mut executor, _parent, steps) = scripted_reader();
            let ctx = crate::StmtContext::for_query();
            let pool = Arc::new(DrawnPool::default());
            let schema = two_columns();
            if partition {
                let (binding, meta) = partition_json_window(&schema, &ctx);
                into_partition_window_route(&mut executor, binding, pooled_meta(&pool, &meta));
            } else {
                let (binding, meta) = row_number_window(&schema, false, &ctx);
                into_window_route(&mut executor, binding, pooled_meta(&pool, &meta));
            }
            // 40 rows: reads of 32 and 8, then the end.
            steps.send(Ok(rows_in(0..40, true))).unwrap();
            drop(steps);
            executor.open().unwrap();
            let deadline = std::time::Instant::now() + STATE_WAIT;
            loop {
                let held = executor
                    .reads_held_until_next
                    .as_ref()
                    .is_some_and(|input| input.reads_held());
                if held || !pool.draws().is_empty() {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "partition {partition}: the run neither read nor asked for a read"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(
                pool.draws(),
                Vec::<(String, usize)>::new(),
                "partition {partition}: taken from the pool before the first Next"
            );
            // The first Next reads, and takes its result chunk.
            let mut req = Chunk::new(executor.ret_field_types(), 32, 32);
            executor.next(&mut req).unwrap();
            assert_eq!(req.num_rows(), 32, "partition {partition}");
            assert!(!pool.draws().is_empty(), "partition {partition}");
            loop {
                executor.next(&mut req).unwrap();
                if req.num_rows() == 0 {
                    break;
                }
            }
            executor.close().unwrap();
        });
    }

    #[test]
    fn a_window_route_takes_nothing_from_the_pool_before_its_first_next() {
        takes_nothing_before_its_first_next(false);
    }

    #[test]
    fn a_partition_window_route_takes_nothing_from_the_pool_before_its_first_next() {
        takes_nothing_before_its_first_next(true);
    }

    // The sides of a TiForth join. A HashJoin's probe side takes nothing from
    // the pool (`new_first_chunk`). The V1 build takes a chunk from the join's
    // pool for every fetch, its capacity growing from the join's init cap
    // (`JoinExec::build_table`, replayed here over the same child); the V2
    // build takes its `concurrency + 2` chunks once (`split_build_chunks`).
    // Each side of a MergeJoin takes its one chunk (`next_merged`).
    #[test]
    fn a_join_takes_each_sides_chunks_as_the_native_join() {
        let statement = crate::StatementMemory::default();
        let (_, meta) = fixture(&statement);
        let join = ExecutorMeta::new(meta.schema().clone(), 5, 4, 32);
        let counts = Arc::new(Counts::default());
        let routed = |build: bool, algorithm: Algorithm| {
            let pool = Arc::new(DrawnPool::default());
            let child = ChildRows::new(&pooled_meta(&pool, &meta), &counts, 0);
            let chunks = hashjoin::side_chunks(build, algorithm, 3, &pooled_meta(&pool, &join));
            let mut source =
                Source::new(Box::new(child), chunks, &Arc::default(), 0, Arc::default());
            assert_eq!(read_source(&mut source), 64);
            drop(source);
            pool.draws()
        };
        let native_v1_build = {
            let pool = Arc::new(DrawnPool::default());
            let mut child = ChildRows::new(&pooled_meta(&pool, &meta), &counts, 0);
            let join = pooled_meta(&pool, &join);
            child.open().unwrap();
            let max_chunk_size = join.max_chunk_size();
            let mut next_chunk_cap = join.init_cap().max(1);
            loop {
                let chunk_cap = next_chunk_cap.min(max_chunk_size);
                let mut chunk = join.new_chunk_with_capacity(
                    child.ret_field_types(),
                    chunk_cap,
                    max_chunk_size,
                );
                child.next(&mut chunk).unwrap();
                let rows = chunk.num_rows();
                if rows == 0 {
                    break;
                }
                if rows >= chunk_cap && next_chunk_cap < max_chunk_size {
                    next_chunk_cap = (next_chunk_cap * 2).max(rows).min(max_chunk_size);
                }
            }
            child.close().unwrap();
            pool.draws()
        };
        let [v1, v2] = [false, true].map(|v2| Algorithm::Hash { v2 });
        assert_eq!(routed(true, v1), native_v1_build);
        assert_eq!(capacities(&native_v1_build), [4_usize, 32, 32]);
        assert_eq!(capacities(&routed(true, v2)), [32_usize; 5]);
        assert!(routed(false, v1).is_empty());
        assert!(routed(false, v2).is_empty());
        let merge = Algorithm::Merge { descending: false };
        for inner in [true, false] {
            assert_eq!(capacities(&routed(inner, merge)), [32_usize]);
        }
    }

    // The HashAgg route: on the native serial path its `childResult` and
    // its `tmpChkForSpill` from the pool at Open; on the parallel path each
    // partial worker's chunk, of no capacity, and its input chunks never.
    #[test]
    fn a_hash_agg_route_takes_its_child_chunks_as_the_native_hash_agg() {
        let statement = crate::StatementMemory::default();
        let (_, meta) = fixture(&statement);
        let counts = Arc::new(Counts::default());
        let draws = |workers: Option<(usize, usize)>| {
            let pool = Arc::new(DrawnPool::default());
            let child = ChildRows::new(&pooled_meta(&pool, &meta), &counts, 0);
            let mut chunks = crate::driver::physical_builder::tiforth_sql_count::hash_agg_chunks(
                workers,
                &pooled_meta(&pool, &meta),
            );
            let read = chunks.take_read(&child);
            let held = chunks.take_held(&child);
            drop((read, held));
            pool.draws()
        };
        assert_eq!(capacities(&draws(None)), [32_usize, 32]);
        assert_eq!(capacities(&draws(Some((4, 5)))), [0_usize; 4]);
    }

    // The fused Selection + Projection over a recursive CTE's delta: each
    // round, the native SelectionExec's chunk from the pool at Open, which
    // CTETable replaces by its copy on every read, and the serial native
    // ProjectionExec's own over the Selection; the route reads the copies
    // into the same chunk.
    #[test]
    fn a_fused_cte_route_takes_its_chunks_as_the_native_selection_and_projection() {
        use crate::physical_cte::CteTableReaderExec;
        use tidb_cteutil::CteStorage;

        let statement = crate::StatementMemory::default();
        let (binding, meta) = fixture(&statement);
        let mut storage = CteStorage::new(
            meta.ret_field_types().to_vec(),
            meta.max_chunk_size(),
            statement.clone(),
        );
        storage.open_and_ref().unwrap();
        let delta = Arc::new(Mutex::new(storage));
        let routed = Arc::new(DrawnPool::default());
        let reader = CteTableReaderExec::new(pooled_meta(&routed, &meta), delta.clone());
        let mut fragment = binding.fragment(
            Box::new(reader),
            pooled_meta(&routed, &meta),
            statement.clone(),
            1,
            3,
            1,
        );
        fragment.cte_delta = true;
        fragment.inner = Some(Box::new(inner::Worker::new(Box::new(retained))));
        let native = Arc::new(DrawnPool::default());
        let reader = CteTableReaderExec::new(pooled_meta(&native, &meta), delta.clone());
        let selected = selection(&pooled_meta(&native, &meta), Box::new(reader), &statement);
        let mut native_projection = projection(
            &pooled_meta(&native, &meta),
            selected,
            &statement,
            NativeCharge::workers_of(1),
        );
        for (round, rows) in [1, 0, 17, 1].into_iter().enumerate() {
            {
                let mut storage = delta.lock().unwrap();
                storage.reopen().unwrap();
                storage.set_iter(round + 1);
                let mut page = meta.new_chunk();
                for a in 0..rows {
                    page.append_int64(0, a);
                    page.append_int64(1, a + 1);
                }
                if rows != 0 {
                    storage.add_chunk(page).unwrap();
                }
            }
            assert_eq!(run(native_projection.as_mut()), rows as usize);
            let baseline = statement.bytes_consumed();
            fragment.open().unwrap();
            let selection = fragment.template().unwrap().charges.chunk.clone().unwrap();
            let expected: Vec<_> = (1..=rows).map(|b| (b, 1)).collect();
            // The request chunk comes from outside the pool, as `run`'s
            // for the native operators: only the route's own chunks count.
            let mut req = meta.new_chunk();
            let mut rows = vec![];
            loop {
                fragment.next(&mut req).unwrap();
                if req.num_rows() == 0 {
                    break;
                }
                rows.extend(writer_rows(&req));
            }
            assert_eq!(rows, expected, "round {round}");
            fragment.close().unwrap();
            assert_eq!(selection.bytes_consumed(), 0, "round {round}");
            assert_eq!(statement.bytes_consumed(), baseline, "round {round}");
            assert_eq!(routed.draws(), native.draws(), "round {round}");
            assert_eq!(routed.capacities().len(), 2 * (round + 1), "round {round}");
        }
        delta.lock().unwrap().deref_and_close().unwrap();
    }
}
