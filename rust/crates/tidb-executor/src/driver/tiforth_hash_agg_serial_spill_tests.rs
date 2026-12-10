use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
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
    let spill = Spill::serial(&statement, 4).unwrap();
    assert_eq!(spill.kind(), "serial");
    let SpillBinding::Serial(binding) = spill.binding() else {
        panic!("the serial action binds serial_spill");
    };

    // Another operator takes the Session past its soft limit while this
    // aggregate is below the native minimum resident fraction.
    let sibling = statement.operator_tracker(5);
    spill.tracker.consume(1_600);
    sibling.consume(6_500);
    assert!(!(binding.requested)());
    assert!(statement.check().is_ok());
    spill.tracker.consume(600);
    assert!((binding.requested)());
    assert!((binding.requested)());
    assert_eq!(spill.action.spill_times(), 1);

    spill.tracker.release(2_200);
    sibling.release(6_500);
    (binding.begin_pass)();
    assert!(!(binding.requested)());

    for round in 2..=MAX_SPILL_TIMES {
        spill.tracker.consume(8_200);
        assert!((binding.requested)());
        assert_eq!(spill.action.spill_times(), round);
        spill.tracker.release(8_200);
        (binding.begin_pass)();
        assert!(!(binding.requested)());
    }

    spill.tracker.consume(8_200);
    assert!(
        !(binding.requested)(),
        "the native round cap is still in force"
    );
    assert!(statement.check().is_ok());
    spill.tracker.consume(1_900);
    assert!(matches!(
        statement.check(),
        Err(KillStop::MemoryExceedForQuery { conn_id: 1 })
    ));
    spill.tracker.release(10_100);
    assert_eq!(statement.stmt_tracker().bytes_consumed(), 0);
}

/// `spilling`'s requests (#refine:#49 B2 PR4): a rise of the native flag is
/// one generation; each task takes it once, a task that took it is not
/// asked again until the next one, and the flag clears once every live
/// task took it or ended its input.
#[test]
fn spilling_generations_ask_each_task_once_per_rise() {
    let flag = Arc::new(AtomicBool::new(false));
    let generations = SpillGenerations::new(flag.clone(), NonZeroUsize::new(3).unwrap());
    assert!((0..3).all(|task| !generations.requested(task)));
    assert!(!generations.requested(3), "no such task");

    flag.store(true, Ordering::SeqCst);
    assert!(generations.requested(0));
    assert!(!generations.requested(0), "taken: not latched");
    assert!(flag.load(Ordering::SeqCst), "tasks 1 and 2 have not taken it");
    assert!(generations.requested(1));
    assert!(!generations.requested(1));
    assert!(!generations.requested(0));
    assert!(generations.requested(2));
    assert!(!flag.load(Ordering::SeqCst), "every task took it");
    assert!((0..3).all(|task| !generations.requested(task)));
    assert_eq!(generations.generations(), 1);

    // The next rise is the next generation, for every task again.
    flag.store(true, Ordering::SeqCst);
    assert!(generations.requested(2));
    assert!(generations.requested(0));
    assert!(!generations.requested(2));
    // Task 1 ends its input without taking it: the generation closes.
    generations.finish(1);
    assert!(!flag.load(Ordering::SeqCst));
    assert!(!generations.requested(1));
    assert_eq!(generations.generations(), 2);

    // An ended task is not waited for, nor asked.
    flag.store(true, Ordering::SeqCst);
    assert!(!generations.requested(1));
    assert!(generations.requested(0));
    assert!(!generations.requested(0));
    assert!(flag.load(Ordering::SeqCst));
    generations.finish(0);
    assert!(flag.load(Ordering::SeqCst), "task 2 has not taken it");
    // A finish after taking it does not close it again.
    generations.finish(0);
    assert!(generations.requested(2));
    assert!(!flag.load(Ordering::SeqCst));
    assert_eq!(generations.generations(), 3);

    // With every input ended no generation opens; the native action
    // counts a further overrun as served while the flag stays set.
    generations.finish(2);
    flag.store(true, Ordering::SeqCst);
    assert!((0..3).all(|task| !generations.requested(task)));
    assert_eq!(generations.generations(), 3);
}

/// Tasks poll from their own threads while the flag rises again and
/// again: each task takes each generation exactly once, and every rise
/// clears once all of them took it.
#[test]
fn spilling_generations_from_concurrent_tasks() {
    use std::sync::atomic::AtomicU64;
    use std::time::{Duration, Instant};
    const TASKS: usize = 4;
    const RISES: u64 = 200;
    let flag = Arc::new(AtomicBool::new(false));
    let generations = SpillGenerations::new(flag.clone(), NonZeroUsize::new(TASKS).unwrap());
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
            let (generations, taken, stop) = (&generations, &taken, &stop);
            scope.spawn(move || {
                while !stop.load(Ordering::SeqCst) {
                    if generations.requested(task) {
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
                || taken.iter().any(|count| count.load(Ordering::SeqCst) < rise)
            {
                assert!(Instant::now() < deadline, "rise {rise} was not taken by every task");
                std::thread::yield_now();
            }
            let counts: Vec<u64> = taken.iter().map(|count| count.load(Ordering::SeqCst)).collect();
            assert!(counts.iter().all(|&count| count == rise), "rise {rise}: {counts:?}");
        }
        // No task is asked again without a rise.
        std::thread::sleep(Duration::from_millis(20));
        stop.store(true, Ordering::SeqCst);
    });
    let counts: Vec<u64> = taken.iter().map(|count| count.load(Ordering::SeqCst)).collect();
    assert_eq!(counts, vec![RISES; TASKS]);
    assert_eq!(generations.generations(), RISES);
}

/// The native flag action on the session's soft-limit slot raises the
/// generations: one request per rise (the action's `spill_times`), no cap
/// as natively, an overrun while a generation is open is served without
/// cancelling, and the hard limit still cancels.
#[test]
fn spilling_registers_the_native_flag_action() {
    let dir = tempfile::tempdir().unwrap();
    let statement = spill_statement(&dir);
    let tasks = NonZeroUsize::new(2).unwrap();
    let spill = Spill::spilling(&statement, 4, tasks).unwrap();
    assert_eq!(spill.kind(), "spilling");
    let SpillBinding::Spilling(binding, generations) = spill.binding() else {
        panic!("the parallel action binds spilling");
    };
    assert_eq!(binding.input_id, 0);
    let SpillAction::Spilling { action, .. } = &spill.action else {
        unreachable!();
    };

    // Another operator past the soft limit while this aggregate is below
    // the native minimum resident fraction asks for nothing.
    let sibling = statement.operator_tracker(5);
    spill.tracker.consume(1_600);
    sibling.consume(6_500);
    assert!(!(binding.requested)(0) && !(binding.requested)(1));
    sibling.release(6_500);
    spill.tracker.release(1_600);

    for round in 1..=MAX_SPILL_TIMES + 2 {
        spill.tracker.consume(8_200);
        assert_eq!(action.spill_times(), round);
        assert!((binding.requested)(1));
        assert!(!(binding.requested)(1));
        // Another overrun while task 0 has not taken it is served.
        spill.tracker.consume(100);
        spill.tracker.release(100);
        assert_eq!(action.spill_times(), round);
        assert!(statement.check().is_ok());
        assert!((binding.requested)(0));
        assert!(!(binding.requested)(0));
        spill.tracker.release(8_200);
    }
    assert_eq!(generations.generations(), u64::from(MAX_SPILL_TIMES + 2));

    spill.tracker.consume(8_200);
    assert!((binding.requested)(0));
    spill.tracker.consume(1_900);
    assert!(matches!(
        statement.check(),
        Err(KillStop::MemoryExceedForQuery { conn_id: 1 })
    ));
    spill.tracker.release(10_100);
    assert_eq!(statement.stmt_tracker().bytes_consumed(), 0);
}
