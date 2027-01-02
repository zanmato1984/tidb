use super::*;
use broken_pipeline::SharedResumer;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tidb_executor_aggregate::agg_spill::MAX_SPILL_TIMES;
use tidb_spill_storage::{SpillEncryptionMethod, SpillStorage, SpillStorageSpec};
use tidb_vardef::OomAction;
use tidb_variable::mem_quota::KillStop;

fn spill_statement(dir: &tempfile::TempDir) -> crate::StatementMemory {
    let storage = SpillStorage::open(SpillStorageSpec {
        path: dir.path().into(),
        quota_bytes: -1,
        encryption: SpillEncryptionMethod::Plaintext,
    })
    .unwrap();
    crate::StatementMemory::new(10_000, OomAction::Cancel, 1)
        .with_spill_storage(Arc::new(storage))
        .with_tmp_storage_on_oom(true)
}

#[test]
fn native_spill_serial_action_preserves_sticky_requests_and_native_limits() {
    let dir = tempfile::tempdir().unwrap();
    let statement = spill_statement(&dir);
    let spill = Spill::serial(&statement, 4);
    assert_eq!(spill.kind(), "serial");
    let SpillBinding::Serial(binding) = spill.binding(NonZeroUsize::MIN) else {
        panic!("the serial action binds serial_spill");
    };

    // Another operator takes the Session past its soft limit while this
    // aggregate is below the native minimum resident fraction.
    let sibling = statement.operator_tracker(5);
    spill.tracker.consume(1_600).unwrap();
    sibling.consume(6_500).unwrap();
    assert!(!(binding.requested)());
    assert!(statement.check().is_ok());
    spill.tracker.consume(600).unwrap();
    assert!((binding.requested)());
    assert!((binding.requested)());
    assert_eq!(spill.action.spill_times(), 1);

    spill.tracker.release(2_200);
    sibling.release(6_500);
    (binding.begin_pass)();
    assert!(!(binding.requested)());

    for round in 2..=MAX_SPILL_TIMES {
        spill.tracker.consume(8_200).unwrap();
        assert!((binding.requested)());
        assert_eq!(spill.action.spill_times(), round);
        spill.tracker.release(8_200);
        (binding.begin_pass)();
        assert!(!(binding.requested)());
    }

    spill.tracker.consume(8_200).unwrap();
    assert!(
        !(binding.requested)(),
        "the native round cap is still in force"
    );
    assert!(statement.check().is_ok());
    assert!(matches!(
        spill.tracker.consume(1_900),
        Err(KillStop::MemoryExceedForQuery { conn_id: 1 })
    ));
    assert!(matches!(
        statement.check(),
        Err(KillStop::MemoryExceedForQuery { conn_id: 1 })
    ));
    spill.tracker.release(10_100);
    assert_eq!(statement.stmt_tracker().bytes_consumed(), 0);
}

/// A test double of the aggregate's input: counts each task's pulls and
/// yields an empty page until the task's input is ended.
struct Pages {
    pulls: Box<[AtomicUsize]>,
    ended: Box<[AtomicBool]>,
}

impl Pages {
    fn new(tasks: usize) -> Arc<Self> {
        Arc::new(Self {
            pulls: (0..tasks).map(|_| AtomicUsize::new(0)).collect(),
            ended: (0..tasks).map(|_| AtomicBool::new(false)).collect(),
        })
    }

    fn pulls(&self, task: usize) -> usize {
        self.pulls[task].load(Ordering::SeqCst)
    }

    fn end(&self, task: usize) {
        self.ended[task].store(true, Ordering::SeqCst);
    }

    /// `spilling`'s input over these pages, as `produce` wraps it.
    fn input(self: &Arc<Self>, generations: &Arc<SpillGenerations>) -> SpillingInput {
        SpillingInput::new(self.clone(), generations.clone())
    }
}

impl SourceOperator<TiForthTypes> for Pages {
    fn name(&self) -> &str {
        "test pages"
    }

    fn source(
        &self,
        _: &TaskContext<TiForthTypes>,
        thread: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        self.pulls[thread].fetch_add(1, Ordering::SeqCst);
        if self.ended[thread].load(Ordering::SeqCst) {
            return Ok(OpOutput::Finished(None));
        }
        let page = arrow_array::RecordBatch::new_empty(Arc::new(arrow_schema::Schema::empty()));
        Ok(OpOutput::SourcePipeHasMore(Batch::all(Arc::new(page))))
    }
}

/// One `SpillingInput::source` call of `task`, as BP makes it.
fn pull(input: &SpillingInput, ctx: &TaskContext<TiForthTypes>, task: usize) -> OpOutput<Batch> {
    input.source(ctx, task).unwrap()
}

/// `task` pulled a page.
#[track_caller]
fn page(input: &SpillingInput, ctx: &TaskContext<TiForthTypes>, task: usize) {
    let output = pull(input, ctx, task);
    assert!(
        matches!(output, OpOutput::SourcePipeHasMore(_)),
        "task {task}: {output:?}"
    );
}

/// `task` waits for the open generation to close, on the returned resumer.
#[track_caller]
fn blocked(input: &SpillingInput, ctx: &TaskContext<TiForthTypes>, task: usize) -> SharedResumer {
    match pull(input, ctx, task) {
        OpOutput::Blocked(resumer) => {
            assert!(!resumer.is_resumed(), "task {task}");
            resumer
        }
        output => panic!("task {task} is not blocked: {output:?}"),
    }
}

/// `spilling`'s requests (#refine:#49 B2 PR4): a rise of the native flag is
/// one generation, which each task takes at its first poll. A task that
/// took it and polls again has written and continues its batch on a fresh
/// lane: it is asked again while the generation is open. The flag clears
/// once no live task has to take it and every task that took it asked for
/// input again or ended its input; one that asks for input while the
/// generation is open waits for it to close.
#[test]
fn spilling_generations_ask_each_task_until_every_write_ends() {
    let flag = Arc::new(AtomicBool::new(false));
    let generations = Arc::new(SpillGenerations::new(
        flag.clone(),
        NonZeroUsize::new(3).unwrap(),
    ));
    let pages = Pages::new(3);
    let input = pages.input(&generations);
    let ctx = context::<TiForthTypes>();
    assert!((0..3).all(|task| !generations.requested(task)));
    assert!(!generations.requested(3), "no such task");
    (0..3).for_each(|task| page(&input, &ctx, task));

    flag.store(true, Ordering::SeqCst);
    assert!(generations.requested(0));
    assert!(
        flag.load(Ordering::SeqCst),
        "tasks 1 and 2 have not taken it"
    );
    assert!(generations.requested(1));
    // Task 0 wrote: it is asked again after its next range.
    assert!(generations.requested(0));
    assert!(generations.requested(2));
    assert!(
        flag.load(Ordering::SeqCst),
        "every task took it; none asked for input"
    );
    // Each task's next pull ends its writes; the last one closes it.
    let waits = [blocked(&input, &ctx, 0), blocked(&input, &ctx, 1)];
    assert!(flag.load(Ordering::SeqCst), "task 2 still writes");
    page(&input, &ctx, 2);
    assert!(!flag.load(Ordering::SeqCst), "every task wrote");
    assert!(waits.iter().all(|wait| wait.is_resumed()));
    assert!((0..3).all(|task| !generations.requested(task)), "no rise");
    page(&input, &ctx, 0);
    page(&input, &ctx, 1);
    assert_eq!(generations.generations(), 1);

    // The next rise is the next generation, for every task again.
    flag.store(true, Ordering::SeqCst);
    assert!(generations.requested(2));
    assert!(generations.requested(0));
    // Task 1 ends its input without taking it; tasks 0 and 2 still write.
    pages.end(1);
    assert!(matches!(pull(&input, &ctx, 1), OpOutput::Finished(None)));
    assert!(flag.load(Ordering::SeqCst));
    assert!(!generations.requested(1));
    let wait = blocked(&input, &ctx, 0);
    // Task 2 writes the rest of its batch range by range.
    assert!(generations.requested(2) && generations.requested(2));
    assert!(flag.load(Ordering::SeqCst) && !wait.is_resumed());
    page(&input, &ctx, 2);
    assert!(!flag.load(Ordering::SeqCst));
    assert!(wait.is_resumed());
    page(&input, &ctx, 0);
    assert_eq!(generations.generations(), 2);

    // An ended task is not waited for, nor asked. A task whose input ends
    // while it waits sees the end once the generation closed.
    flag.store(true, Ordering::SeqCst);
    assert!(!generations.requested(1));
    assert!(generations.requested(0));
    pages.end(0);
    let wait = blocked(&input, &ctx, 0);
    assert_eq!(pages.pulls(0), 3, "a waiter does not pull");
    assert!(flag.load(Ordering::SeqCst), "task 2 has not taken it");
    assert!(generations.requested(2));
    assert!(flag.load(Ordering::SeqCst), "task 2 writes");
    page(&input, &ctx, 2);
    assert!(!flag.load(Ordering::SeqCst));
    assert!(wait.is_resumed());
    assert!(matches!(pull(&input, &ctx, 0), OpOutput::Finished(None)));
    generations.finish(0);
    assert_eq!(generations.generations(), 3);

    // With every input ended no generation opens; the native action
    // counts a further overrun as served while the flag stays set.
    pages.end(2);
    assert!(matches!(pull(&input, &ctx, 2), OpOutput::Finished(None)));
    flag.store(true, Ordering::SeqCst);
    assert!((0..3).all(|task| !generations.requested(task)));
    assert_eq!(generations.generations(), 3);
}

/// The open generation also closes when its last holder ends its input:
/// the tasks that wrote it and wait are woken then. A task that has not
/// taken it is never blocked, so it can take it or end its input; a task
/// that takes it last, after the others wrote it, closes it with its own
/// write. A waiter polled again keeps its resumer.
#[test]
fn spilling_generation_waiters_wake_at_the_close() {
    let flag = Arc::new(AtomicBool::new(false));
    let generations = Arc::new(SpillGenerations::new(
        flag.clone(),
        NonZeroUsize::new(4).unwrap(),
    ));
    let pages = Pages::new(4);
    let input = pages.input(&generations);
    let ctx = context::<TiForthTypes>();

    flag.store(true, Ordering::SeqCst);
    assert!((0..3).all(|task| generations.requested(task)));
    // Tasks 0 and 1 wrote; task 2 had nothing to write and asks for input
    // at once. All three wait for task 3, which has not taken it.
    let waits: Vec<_> = (0..3).map(|task| blocked(&input, &ctx, task)).collect();
    let again = blocked(&input, &ctx, 1);
    assert!(Arc::ptr_eq(&again, &waits[1]));
    page(&input, &ctx, 3);
    assert_eq!(pages.pulls(3), 1, "a task that did not take it pulls");
    assert!(flag.load(Ordering::SeqCst));
    assert!(waits.iter().all(|wait| !wait.is_resumed()));
    assert!((0..3).all(|task| pages.pulls(task) == 0));
    // Task 3's input ends: the generation closes and wakes every waiter.
    pages.end(3);
    assert!(matches!(pull(&input, &ctx, 3), OpOutput::Finished(None)));
    assert!(!flag.load(Ordering::SeqCst));
    assert!(waits.iter().all(|wait| wait.is_resumed()));
    (0..3).for_each(|task| page(&input, &ctx, task));
    assert_eq!(generations.generations(), 1);

    // The last pending task takes it after the others wrote it.
    flag.store(true, Ordering::SeqCst);
    assert!(generations.requested(0) && generations.requested(1));
    let waits = [blocked(&input, &ctx, 0), blocked(&input, &ctx, 1)];
    assert!(generations.requested(2));
    assert!(flag.load(Ordering::SeqCst), "task 2 writes");
    assert!(waits.iter().all(|wait| !wait.is_resumed()));
    page(&input, &ctx, 2);
    assert!(!flag.load(Ordering::SeqCst));
    assert!(waits.iter().all(|wait| wait.is_resumed()));
    page(&input, &ctx, 0);
    page(&input, &ctx, 1);
    assert_eq!(generations.generations(), 2);
}

/// A join gives the sink many pages of one input page, and its rows of a
/// later stage as another input: a task that wrote the open generation waits
/// at the gate with its next page, and one whose input ended takes
/// generations again once the later stage's source gives it more.
#[test]
fn a_joined_input_waits_at_the_gate_and_starts_again() {
    let flag = Arc::new(AtomicBool::new(false));
    let generations = Arc::new(SpillGenerations::new(
        flag.clone(),
        NonZeroUsize::new(2).unwrap(),
    ));
    let (probed, restored) = (Pages::new(2), Pages::new(2));
    let probe = probed.input(&generations);
    let restore = restored.input(&generations);
    let gate = SpillGate::new(generations.clone(), false);
    let ctx = context::<TiForthTypes>();
    let batch = || {
        let page = arrow_array::RecordBatch::new_empty(Arc::new(arrow_schema::Schema::empty()));
        Batch::all(Arc::new(page))
    };
    (0..2).for_each(|task| page(&probe, &ctx, task));
    let passed = gate.pipe(&ctx, 0, Some(batch())).unwrap();
    assert!(matches!(passed, OpOutput::PipeEven(_)), "{passed:?}");

    flag.store(true, Ordering::SeqCst);
    assert!(generations.requested(0) && generations.requested(1));
    // Task 0 wrote, and has its next page already.
    let held = gate.pipe(&ctx, 0, Some(batch())).unwrap();
    let wait = held.resumer().cloned().expect("a blocked task");
    assert!(!wait.is_resumed());
    probed.end(1);
    assert!(matches!(pull(&probe, &ctx, 1), OpOutput::Finished(None)));
    assert!(!flag.load(Ordering::SeqCst) && wait.is_resumed());
    let passed = gate.pipe(&ctx, 0, None).unwrap();
    assert!(matches!(passed, OpOutput::PipeEven(_)), "{passed:?}");
    probed.end(0);
    assert!(matches!(pull(&probe, &ctx, 0), OpOutput::Finished(None)));

    // The later stage: task 0 takes a generation before task 1 starts, which
    // takes it too.
    page(&restore, &ctx, 0);
    flag.store(true, Ordering::SeqCst);
    assert!(!generations.requested(1), "its input has not started again");
    assert!(generations.requested(0));
    page(&restore, &ctx, 1);
    let wait = blocked(&restore, &ctx, 0);
    assert!(generations.requested(1));
    page(&restore, &ctx, 1);
    assert!(!flag.load(Ordering::SeqCst) && wait.is_resumed());
    assert_eq!(generations.generations(), 2);
}

/// The gate of a run on one task, whose source tells the generations nothing:
/// its next page, or the end of its input, closes the generation the task
/// took, and the one after it can open.
#[test]
fn the_gate_of_one_task_closes_its_generations() {
    let flag = Arc::new(AtomicBool::new(false));
    let generations = Arc::new(SpillGenerations::new(flag.clone(), NonZeroUsize::MIN));
    let gate = SpillGate::new(generations.clone(), true);
    let ctx = context::<TiForthTypes>();
    let page = || {
        let page = arrow_array::RecordBatch::new_empty(Arc::new(arrow_schema::Schema::empty()));
        let passed = gate
            .pipe(&ctx, 0, Some(Batch::all(Arc::new(page))))
            .unwrap();
        assert!(matches!(passed, OpOutput::PipeEven(_)), "{passed:?}");
    };
    page();
    assert!(!generations.requested(0));
    for generation in 1..=2 {
        flag.store(true, Ordering::SeqCst);
        assert!(generations.requested(0), "generation {generation}");
        page();
        assert!(!flag.load(Ordering::SeqCst), "generation {generation}");
        assert_eq!(generations.generations(), generation);
    }
    flag.store(true, Ordering::SeqCst);
    assert!(generations.requested(0));
    assert!(gate.has_drain());
    let ended = gate.drain(&ctx, 0).unwrap();
    assert!(matches!(ended, OpOutput::Finished(None)), "{ended:?}");
    assert!(!flag.load(Ordering::SeqCst), "the end of the input");
}

/// Tasks poll from their own threads while the flag rises again and
/// again, waiting as BP does on a blocked input: each task takes each
/// generation exactly once, and every rise clears once all of them took it
/// and wrote it.
#[test]
fn spilling_generations_from_concurrent_tasks() {
    use std::sync::atomic::AtomicU64;
    use std::time::{Duration, Instant};
    const TASKS: usize = 4;
    const RISES: u64 = 200;
    let flag = Arc::new(AtomicBool::new(false));
    let generations = Arc::new(SpillGenerations::new(
        flag.clone(),
        NonZeroUsize::new(TASKS).unwrap(),
    ));
    let input = Pages::new(TASKS).input(&generations);
    let ctx = context::<TiForthTypes>();
    let taken: Vec<AtomicU64> = (0..TASKS).map(|_| AtomicU64::new(0)).collect();
    let stop = AtomicBool::new(false);
    // Stop the pollers also when an assertion below fails, so the scope
    // joins them and the failure is reported.
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    std::thread::scope(|scope| {
        for task in 0..TASKS {
            let (generations, input, ctx) = (&generations, &input, &ctx);
            let (taken, stop) = (&taken, &stop);
            scope.spawn(move || {
                let mut wait: Option<SharedResumer> = None;
                while !stop.load(Ordering::SeqCst) {
                    if wait.as_ref().is_some_and(|wait| !wait.is_resumed()) {
                        std::hint::spin_loop();
                        continue;
                    }
                    wait = pull(input, ctx, task).resumer().cloned();
                    if wait.is_none() && generations.requested(task) {
                        taken[task].fetch_add(1, Ordering::SeqCst);
                    }
                    std::hint::spin_loop();
                }
            });
        }
        let _stop = Stop(&stop);
        let deadline = Instant::now() + Duration::from_secs(30);
        for rise in 1..=RISES {
            flag.store(true, Ordering::SeqCst);
            while flag.load(Ordering::SeqCst)
                || taken
                    .iter()
                    .any(|count| count.load(Ordering::SeqCst) < rise)
            {
                assert!(
                    Instant::now() < deadline,
                    "rise {rise} was not taken and written by every task"
                );
                std::thread::yield_now();
            }
            let counts: Vec<u64> = taken
                .iter()
                .map(|count| count.load(Ordering::SeqCst))
                .collect();
            assert!(
                counts.iter().all(|&count| count == rise),
                "rise {rise}: {counts:?}"
            );
        }
        // No task is asked again without a rise.
        std::thread::sleep(Duration::from_millis(20));
        stop.store(true, Ordering::SeqCst);
    });
    let counts: Vec<u64> = taken
        .iter()
        .map(|count| count.load(Ordering::SeqCst))
        .collect();
    assert_eq!(counts, vec![RISES; TASKS]);
    assert_eq!(generations.generations(), RISES);
}

/// The 8175 race of a four-task `spilling` HashAgg under a 512 KiB CANCEL
/// quota, with the session's real slots as production installs them:
/// `CancelOnExceed` on the hard limit (the quota) and the native parallel
/// flag action on the soft limit (`tidb-memory`'s `SOFT_SCALE`, 80%). While
/// a generation is open, a task whose write ended admits one input range
/// on its fresh lane and spills again, and asks for no input until the
/// generation closes; the flag stays set, so neither slot fires and the
/// statement stays below the quota. Once every write ended the generation
/// closes and the native rules apply again.
#[test]
fn spilling_generation_holds_every_task_until_every_write_ends() {
    const QUOTA: i64 = 512 << 10;
    // `tidb-memory` `limits_for`: `(bytes_limit as f64 * SOFT_SCALE) as i64`.
    const SOFT: i64 = 419_430;
    // `agg_spill::has_enough_data_to_spill`: the aggregate holds a fifth.
    const ENOUGH: i64 = QUOTA / 5;
    // What the statement may grow by from the soft limit before the hard
    // limit cancels it: 524,288 - 419,430 - 1 = 104,857.
    const HEADROOM: i64 = QUOTA - SOFT - 1;
    const TASKS: usize = 4;
    // What each task's partial state holds when the flag rises.
    const LANE: i64 = 100_000;
    // The input chunk (TiDB's `max_chunk_size`) of one nullable BIGINT key.
    const CHUNK_ROWS: i64 = 1_024;
    // TiForth's parallel feed range: min(128 rows, 16 KiB / 8 B = 2,048
    // rows, the rest of the chunk) = 128 rows.
    const RANGE_ROWS: i64 = 128;
    // A task spills after the first range of its chunk; the rest is
    // 1,024 - 128 = 896 rows, 7 ranges.
    const RANGES: i64 = (CHUNK_ROWS - RANGE_ROWS) / RANGE_ROWS;
    // One group of the TiForth state: its key-index entry (hash and key
    // range, 24 B), its representative (16 B), its COUNT (8 B) and its
    // encoded key (INT flag and a varint of at most 10 bytes, 11 B): 59 B.
    const GROUP: i64 = 24 + 16 + 8 + 11;
    // Item 1: a fresh lane's groups after one range, every row a new group,
    // without the lookup directory's capacity step: 128 * 59 = 7,552 B.
    const ITEM1: i64 = RANGE_ROWS * GROUP;
    // Item 2: the range's scratch, admitted rows and groups (u32 each) and
    // new-group rows (usize): 128 * 16 = 2,048 B.
    const ITEM2: i64 = RANGE_ROWS * (4 + 4 + 8);
    // Item 3: the chunk the task holds, 1,024 i64 values and the validity
    // bitmap: 8,192 + 128 = 8,320 B.
    const ITEM3: i64 = CHUNK_ROWS * 8 + CHUNK_ROWS / 8;
    // Every task at once: 4 * (7,552 + 2,048 + 8,320) = 71,680 <= 104,857.
    const BOUND: i64 = TASKS as i64 * (ITEM1 + ITEM2 + ITEM3);
    assert_eq!(SOFT, (QUOTA as f64 * 0.8) as i64);
    const { assert!(HEADROOM == 104_857 && BOUND == 71_680 && BOUND <= HEADROOM) };
    const { assert!(LANE < ENOUGH && RANGES == 7) };

    let dir = tempfile::tempdir().unwrap();
    let storage = SpillStorage::open(SpillStorageSpec {
        path: dir.path().into(),
        quota_bytes: -1,
        encryption: SpillEncryptionMethod::Plaintext,
    })
    .unwrap();
    let statement = crate::StatementMemory::new(QUOTA, OomAction::Cancel, 1)
        .with_spill_storage(Arc::new(storage))
        .with_tmp_storage_on_oom(true);
    let session = statement.session_tracker().clone();
    assert_eq!(session.get_bytes_limit(), QUOTA);
    let killed = || {
        statement.sql_killer().get_kill_signal()
            != tidb_sqlkiller::KillSignal::UnspecifiedKillSignal
    };
    let spill = Spill::spilling(&statement, 4);
    let SpillBinding::Spilling(_, generations) = spill.binding(NonZeroUsize::new(TASKS).unwrap())
    else {
        panic!("the parallel action binds spilling");
    };
    let SpillAction::Spilling { action, .. } = &spill.action else {
        unreachable!();
    };
    let flag = generations.flag.clone();
    let agg = &spill.tracker;
    let other = statement.operator_tracker(5);
    let pages = Pages::new(TASKS);
    let input = pages.input(&generations);
    let ctx = context::<TiForthTypes>();
    // The extra small runs, and the rows each task fed since it was last
    // asked to spill.
    let mut runs = 0;
    let mut fed = [0; TASKS];
    // `tasks` write the rest of their chunks on fresh lanes, range by
    // range, each asked to spill again after every range.
    let mut write_rest = |tasks: std::ops::Range<usize>| {
        other.consume(tasks.len() as i64 * ITEM3).unwrap();
        for _ in 0..RANGES {
            for task in tasks.clone() {
                agg.consume(ITEM1 + ITEM2).unwrap();
                fed[task] += RANGE_ROWS;
            }
            for task in tasks.clone() {
                assert!(generations.requested(task), "task {task} is asked again");
                assert!(fed[task] <= RANGE_ROWS, "task {task} fed {}", fed[task]);
                fed[task] = 0;
                runs += 1;
            }
            assert!(flag.load(Ordering::SeqCst));
            assert_eq!(action.spill_times(), 1);
            assert!(!killed() && statement.check().is_ok());
            // The small writes release the ranges' lanes.
            agg.release(tasks.len() as i64 * (ITEM1 + ITEM2));
        }
        other.release(tasks.len() as i64 * ITEM3);
    };

    // The four partial states reach the soft limit: one request.
    (0..TASKS).for_each(|_| agg.consume(LANE).unwrap());
    other.consume(SOFT - 1 - TASKS as i64 * LANE).unwrap();
    assert_eq!(action.spill_times(), 0);
    other.consume(1).unwrap();
    assert_eq!(session.bytes_consumed(), SOFT);
    assert_eq!(action.spill_times(), 1);
    assert!(flag.load(Ordering::SeqCst));

    // Every task takes it and starts its write.
    assert!((0..TASKS).all(|task| generations.requested(task)));
    assert!(
        flag.load(Ordering::SeqCst),
        "the generation is open while its writes are in flight"
    );

    // The writes of tasks 0 to 2 end and release their states. Other
    // memory takes the statement past the soft limit again while the
    // aggregate holds less than a fifth: served by the set flag.
    agg.release(3 * LANE);
    other.consume(SOFT + 1 - session.bytes_consumed()).unwrap();
    assert!(agg.bytes_consumed() < ENOUGH);
    assert_eq!(action.spill_times(), 1);
    assert!(!killed() && statement.check().is_ok());
    // Tasks 0 to 2 write the rest of their chunks in small runs, over the
    // soft limit and with a fifth in the aggregate, all served; then each
    // asks for input and waits, pulling nothing.
    write_rest(0..3);
    let waits: Vec<_> = (0..3).map(|task| blocked(&input, &ctx, task)).collect();
    (0..3).for_each(|task| drop(blocked(&input, &ctx, task)));
    assert!((0..TASKS).all(|task| pages.pulls(task) == 0));
    assert_eq!(generations.generations(), 1);
    let peak = session.max_consumed();
    assert!(peak - (SOFT + 1) <= BOUND && peak < QUOTA, "peak {peak}");

    // Task 3's write ends; it writes the rest of its chunk in small runs.
    // The generation stays open through each of them.
    agg.release(LANE);
    write_rest(3..4);
    assert!(
        flag.load(Ordering::SeqCst),
        "task 3 has not asked for input"
    );
    assert!(waits.iter().all(|wait| !wait.is_resumed()));
    assert_eq!(runs, TASKS as i64 * RANGES, "28 extra small runs");
    // Its pull closes the generation, clears the flag and wakes the
    // waiters, which pull again.
    page(&input, &ctx, 3);
    assert!(!flag.load(Ordering::SeqCst));
    assert!(waits.iter().all(|wait| wait.is_resumed()));
    (0..3).for_each(|task| page(&input, &ctx, task));
    assert!((0..TASKS).all(|task| pages.pulls(task) == 1));
    assert!(!killed() && statement.check().is_ok());
    let peak = session.max_consumed();
    assert!(peak - (SOFT + 1) <= BOUND && peak < QUOTA, "peak {peak}");

    // After the close the native rules apply: a soft overrun while the
    // aggregate holds less than a fifth asks for nothing (the soft slot
    // has no fallback here) ...
    let below = SOFT + 1 - session.bytes_consumed();
    other.consume(below).unwrap();
    assert!(agg.bytes_consumed() < ENOUGH);
    assert_eq!(action.spill_times(), 1);
    assert!(!flag.load(Ordering::SeqCst));
    assert!((0..TASKS).all(|task| !generations.requested(task)));
    other.release(below);
    // ... and one with a fifth is a new request, a new generation.
    agg.consume(ENOUGH).unwrap();
    assert!(session.bytes_consumed() > SOFT);
    assert_eq!(action.spill_times(), 2);
    assert!(flag.load(Ordering::SeqCst));
    assert!(generations.requested(0));
    assert_eq!(generations.generations(), 2);
    assert!(!killed() && statement.check().is_ok());
    // The hard limit still cancels.
    assert!(matches!(
        other.consume(QUOTA - session.bytes_consumed()),
        Err(KillStop::MemoryExceedForQuery { conn_id: 1 })
    ));
    assert!(matches!(
        statement.check(),
        Err(KillStop::MemoryExceedForQuery { conn_id: 1 })
    ));
    agg.release(agg.bytes_consumed());
    other.release(other.bytes_consumed());
    assert_eq!(statement.stmt_tracker().bytes_consumed(), 0);
}

/// The native flag action on the session's soft-limit slot raises the
/// generations: one request per rise (the action's `spill_times`), no cap
/// as natively, an overrun while a generation is open (not every task took
/// it or wrote it) is served without cancelling, and the hard limit still
/// cancels.
#[test]
fn spilling_registers_the_native_flag_action() {
    let dir = tempfile::tempdir().unwrap();
    let statement = spill_statement(&dir);
    let tasks = NonZeroUsize::new(2).unwrap();
    let spill = Spill::spilling(&statement, 4);
    assert_eq!(spill.kind(), "spilling");
    let SpillBinding::Spilling(binding, generations) = spill.binding(tasks) else {
        panic!("the parallel action binds spilling");
    };
    assert_eq!(binding.input_id, 0);
    let SpillAction::Spilling { action, .. } = &spill.action else {
        unreachable!();
    };
    let input = Pages::new(2).input(&generations);
    let ctx = context::<TiForthTypes>();

    // Another operator past the soft limit while this aggregate is below
    // the native minimum resident fraction asks for nothing.
    let sibling = statement.operator_tracker(5);
    spill.tracker.consume(1_600).unwrap();
    sibling.consume(6_500).unwrap();
    assert!(!(binding.requested)(0) && !(binding.requested)(1));
    sibling.release(6_500);
    spill.tracker.release(1_600);

    for round in 1..=MAX_SPILL_TIMES + 2 {
        spill.tracker.consume(8_200).unwrap();
        assert_eq!(action.spill_times(), round);
        assert!((binding.requested)(1));
        // Task 1 wrote: it is asked again after its next range.
        assert!((binding.requested)(1));
        // Another overrun while task 0 has not taken it is served.
        spill.tracker.consume(100).unwrap();
        spill.tracker.release(100);
        assert_eq!(action.spill_times(), round);
        assert!(statement.check().is_ok());
        assert!((binding.requested)(0));
        // Their writes release the state; the generation closes once both
        // asked for input again.
        spill.tracker.release(8_200);
        let wait = blocked(&input, &ctx, 1);
        page(&input, &ctx, 0);
        assert!(wait.is_resumed());
        page(&input, &ctx, 1);
    }
    assert_eq!(generations.generations(), u64::from(MAX_SPILL_TIMES + 2));

    spill.tracker.consume(8_200).unwrap();
    assert!((binding.requested)(0));
    assert!(matches!(
        spill.tracker.consume(1_900),
        Err(KillStop::MemoryExceedForQuery { conn_id: 1 })
    ));
    assert!(matches!(
        statement.check(),
        Err(KillStop::MemoryExceedForQuery { conn_id: 1 })
    ));
    spill.tracker.release(10_100);
    assert_eq!(statement.stmt_tracker().bytes_consumed(), 0);
}

/// The 512 KiB CANCEL statement of the growth tests, its `spilling`
/// HashAgg (the native flag action on the soft limit, `CancelOnExceed` on
/// the hard limit, as production installs them) and its spill binding.
struct Growth {
    _dir: tempfile::TempDir,
    statement: crate::StatementMemory,
    spill: Spill,
    memory: tiforth_memory::HostMemory,
}

impl Growth {
    const QUOTA: i64 = 512 << 10;
    // `tidb-memory` `limits_for`: `(bytes_limit as f64 * SOFT_SCALE) as i64`.
    const SOFT: i64 = 419_430;
    const ENOUGH: i64 = Self::QUOTA / 5;
    const SITE: tiforth_memory::SiteId = tiforth_memory::SiteId::host(17);

    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let storage = SpillStorage::open(SpillStorageSpec {
            path: dir.path().into(),
            quota_bytes: -1,
            encryption: SpillEncryptionMethod::Plaintext,
        })
        .unwrap();
        let statement = crate::StatementMemory::new(Self::QUOTA, OomAction::Cancel, 1)
            .with_spill_storage(Arc::new(storage))
            .with_tmp_storage_on_oom(true);
        assert_eq!(
            statement.session_tracker().get_bytes_soft_limit(),
            Self::SOFT
        );
        let spill = Spill::spilling(&statement, 4);
        let memory =
            tidb_tiforth_statement::bind_spill_groups(&statement, spill.tracker.clone()).unwrap();
        Self {
            _dir: dir,
            statement,
            spill,
            memory,
        }
    }

    fn spill_times(&self) -> u32 {
        self.spill.action.spill_times()
    }

    /// The session's consumed bytes and peak, the statement's and the
    /// aggregate's consumed bytes, the native requests and the kill signal.
    fn books(&self) -> (i64, i64, i64, i64, u32, tidb_sqlkiller::KillSignal) {
        let session = self.statement.session_tracker();
        (
            session.bytes_consumed(),
            session.max_consumed(),
            self.statement.stmt_tracker().bytes_consumed(),
            self.spill.tracker.bytes_consumed(),
            self.spill_times(),
            self.statement.sql_killer().get_kill_signal(),
        )
    }

    /// A growth request of `bytes` (a jemalloc size class: it charges
    /// exactly `bytes`).
    fn grow(
        &self,
        bytes: usize,
    ) -> Result<tiforth_memory::UninitHostAllocation, tiforth_memory::MemoryError> {
        let layout = tiforth_memory::RetainedLayout::new(bytes, 8, 0).unwrap();
        self.memory.growth().try_allocate_uninit(layout, Self::SITE)
    }
}

/// Check before charge: a growth request of the spill binding that would
/// take the session from below its soft limit past the hard limit in one
/// step is refused, and touches nothing: no charge, no peak, neither the
/// soft-limit request nor the hard-limit cancel. Ordinary allocation is
/// unchanged.
#[test]
fn spilling_growth_refuses_a_hard_crossing_without_charging() {
    let growth = Growth::new();
    let other = growth.statement.operator_tracker(5);
    // The aggregate holds a fifth; the statement is 1,000 B below the soft
    // limit, 105,858 B below the hard limit.
    growth.spill.tracker.consume(Growth::ENOUGH).unwrap();
    other
        .consume(Growth::SOFT - 1_000 - Growth::ENOUGH)
        .unwrap();
    let before = growth.books();
    assert_eq!(before.4, 0);
    // 128 KiB more would pass the hard limit at once.
    const LARGE: usize = 128 << 10;
    assert!(Growth::SOFT - 1_000 + LARGE as i64 > Growth::QUOTA);
    assert!(matches!(
        growth.grow(LARGE),
        Err(tiforth_memory::MemoryError::Denied)
    ));
    assert_eq!(growth.books(), before);
    assert!(growth.statement.check().is_ok());
    assert!(!growth.spill.tracker.check_exceed());
    // A growth that stays below the soft limit is an ordinary grant.
    let block = growth.grow(512).unwrap();
    assert_eq!(growth.books().0, before.0 + 512);
    assert_eq!(growth.books().4, 0);
    drop(block);
    assert_eq!(growth.books().0, before.0);
    // An ordinary allocation still answers only to the hard limit.
    let layout = tiforth_memory::RetainedLayout::new(LARGE, 8, 0).unwrap();
    assert!(growth
        .memory
        .try_allocate_uninit(layout, Growth::SITE)
        .is_err());
    assert!(matches!(
        growth.statement.check(),
        Err(KillStop::MemoryExceedForQuery { conn_id: 1 })
    ));
    growth.spill.tracker.release(Growth::ENOUGH);
    other.release(other.bytes_consumed());
    assert_eq!(growth.statement.stmt_tracker().bytes_consumed(), 0);
}

/// Two growth requests that each fit below the soft limit but not both,
/// made at once from two threads: exactly one is granted, the other
/// refused, and the session stays below the soft limit.
#[test]
fn spilling_growth_admits_one_of_two_that_fit_only_alone() {
    const EACH: usize = 40 << 10;
    let growth = Growth::new();
    let other = growth.statement.operator_tracker(5);
    let base = Growth::SOFT - 60_000;
    other.consume(base).unwrap();
    assert!(base + EACH as i64 * 2 >= Growth::SOFT && base + EACH as i64 * 2 < Growth::QUOTA);
    let barrier = tidb_goruntime::sync::Barrier::new(2);
    let results: Vec<_> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..2)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    growth.grow(EACH)
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect()
    });
    let granted = results.iter().filter(|result| result.is_ok()).count();
    assert_eq!(
        granted,
        1,
        "{:?}",
        results.iter().map(Result::is_ok).collect::<Vec<_>>()
    );
    assert!(results
        .iter()
        .any(|result| matches!(result, Err(tiforth_memory::MemoryError::Denied))));
    let session = growth.statement.session_tracker();
    assert_eq!(session.bytes_consumed(), base + EACH as i64);
    assert!(session.max_consumed() < Growth::SOFT);
    assert_eq!(growth.spill_times(), 0);
    assert!(growth.statement.check().is_ok());
    drop(results);
    other.release(base);
    assert_eq!(growth.statement.stmt_tracker().bytes_consumed(), 0);
}

/// A refused growth request leaves no trace: the session's consumed bytes,
/// its peak and the kill signal are exactly as before, and the native
/// action did not run. The boundary is the soft limit's own comparison:
/// a request the session would reach the soft limit with is refused, one
/// that stops a byte short is granted and runs no action. Without a soft
/// limit a growth request is an ordinary grant.
#[test]
fn spilling_growth_refusal_has_no_lasting_effect() {
    const EACH: usize = 16 << 10;
    let growth = Growth::new();
    let other = growth.statement.operator_tracker(5);
    let flag = {
        let SpillAction::Spilling { flag, .. } = &growth.spill.action else {
            unreachable!();
        };
        flag.clone()
    };
    // The aggregate holds a fifth: a charge reaching the soft limit would
    // raise a spill request.
    growth.spill.tracker.consume(Growth::ENOUGH).unwrap();
    other
        .consume(Growth::SOFT - EACH as i64 - Growth::ENOUGH)
        .unwrap();
    let before = growth.books();
    assert!(matches!(
        growth.grow(EACH),
        Err(tiforth_memory::MemoryError::Denied)
    ));
    assert_eq!(growth.books(), before);
    assert!(!flag.load(Ordering::SeqCst));
    assert!(growth.statement.check().is_ok());
    // One byte less in the session: granted, and the session stops one
    // byte short of the soft limit, so no request.
    other.release(1);
    let block = growth.grow(EACH).unwrap();
    assert_eq!(
        growth.statement.session_tracker().bytes_consumed(),
        Growth::SOFT - 1
    );
    assert_eq!(growth.spill_times(), 0);
    assert!(!flag.load(Ordering::SeqCst));
    drop(block);
    growth.spill.tracker.release(Growth::ENOUGH);
    other.release(other.bytes_consumed());
    assert_eq!(growth.statement.stmt_tracker().bytes_consumed(), 0);

    // No quota, no soft limit: an ordinary grant.
    let unlimited = crate::StatementMemory::new(0, OomAction::Cancel, 2);
    assert_eq!(unlimited.session_tracker().get_bytes_soft_limit(), -1);
    let memory =
        tidb_tiforth_statement::bind_spill_groups(&unlimited, unlimited.operator_tracker(4))
            .unwrap();
    let layout = tiforth_memory::RetainedLayout::new(EACH, 8, 0).unwrap();
    let block = memory
        .growth()
        .try_allocate_uninit(layout, Growth::SITE)
        .unwrap();
    // The thread charges an eighth of its live bytes ahead.
    let charged = EACH + EACH / 8;
    assert_eq!(unlimited.stmt_tracker().bytes_consumed(), charged as i64);
    drop(block);
    assert_eq!(unlimited.stmt_tracker().bytes_consumed(), 0);
}
