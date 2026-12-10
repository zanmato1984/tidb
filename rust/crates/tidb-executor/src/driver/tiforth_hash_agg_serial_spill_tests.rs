use super::*;
use tidb_executor_aggregate::agg_spill::MAX_SPILL_TIMES;
use tidb_spill_storage::{SpillEncryptionMethod, SpillStorage, SpillStorageSpec};
use tidb_vardef::OomAction;
use tidb_variable::mem_quota::KillStop;

#[test]
fn native_spill_serial_action_preserves_sticky_requests_and_native_limits() {
    let dir = tempfile::tempdir().unwrap();
    let storage = SpillStorage::open(SpillStorageSpec {
        path: dir.path().into(),
        quota_bytes: -1,
        encryption: SpillEncryptionMethod::Plaintext,
    })
    .unwrap();
    let statement = crate::StatementMemory::new(10_000, OomAction::Cancel, 1)
        .with_spill_storage(Arc::new(storage))
        .with_tmp_storage_on_oom(true);
    let spill = Spill::new(&statement, 4).unwrap();
    let binding = spill.binding();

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
