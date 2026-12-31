use super::*;
use arrow_array::{BooleanArray, Int64Array, LargeBinaryArray, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use futures::executor::block_on;
use tidb_spill_storage::{SpillEncryptionMethod, SpillStorageSpec};
use tidb_vardef::OomAction;
use tidb_variable::mem_quota::SPILL_BUFFER_BUDGET_BYTES;
use tiforth_memory::ScalarLayout;

use std::cell::RefCell;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::time::Duration;

const DEADLINE: Duration = Duration::from_secs(15);

pub(super) struct SpillPause {
    started: SyncSender<()>,
    resume: Receiver<()>,
}

thread_local! {
    static NEXT_PAUSE: RefCell<Option<SpillPause>> = const { RefCell::new(None) };
}

pub(crate) fn pause_next_spill_seal() -> (Receiver<()>, SyncSender<()>) {
    let (started, event) = sync_channel(1);
    let (release, resume) = sync_channel(1);
    NEXT_PAUSE.with_borrow_mut(|pause| {
        assert!(pause.replace(SpillPause { started, resume }).is_none());
    });
    (event, release)
}

pub(super) fn take_pause() -> Option<SpillPause> {
    NEXT_PAUSE.with_borrow_mut(Option::take)
}

impl SpillPause {
    pub(super) fn wait(self) {
        if self.started.send(()).is_ok() {
            let _ = self.resume.recv_timeout(DEADLINE);
        }
    }
}

fn setup(
    encryption: SpillEncryptionMethod,
    quota: i64,
) -> (
    tempfile::TempDir,
    crate::StatementMemory,
    NativeSpill,
    Arc<SpillStorage>,
) {
    let dir = tempfile::tempdir().unwrap();
    let storage = Arc::new(
        SpillStorage::open(SpillStorageSpec {
            path: dir.path().into(),
            quota_bytes: quota,
            encryption,
        })
        .unwrap(),
    );
    let statement = crate::StatementMemory::new(1 << 20, OomAction::Cancel, 1)
        .with_spill_storage(storage.clone())
        .with_tmp_storage_on_oom(true);
    let spill = NativeSpill::new(&statement, 13);
    (dir, statement, spill, storage)
}

fn batch(statement: &crate::StatementMemory) -> RecordBatch {
    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("encoded", DataType::LargeBinary, true)
                .with_metadata([("group-state", "private/v1")]),
            Field::new("ordinal", DataType::UInt64, false),
            Field::new("subtotal", DataType::Int64, false),
            Field::new("flag", DataType::Boolean, true),
        ],
        [("tiforth", "group-run/v1")],
    ));
    let memory = tidb_tiforth_statement::bind_page(statement).unwrap();
    let mut signed = ScalarLayout::<i64>::try_new(4, 32)
        .unwrap()
        .try_allocate(&memory, WRITE_SCRATCH)
        .unwrap();
    for (output, value) in
        signed
            .as_mut_bytes()
            .chunks_exact_mut(8)
            .zip([0_i64, -19, i64::MIN, i64::MAX])
    {
        output.copy_from_slice(&value.to_ne_bytes());
    }
    let encoded = LargeBinaryArray::from(vec![
        Some(&b"unselected-prefix"[..]),
        Some(&b"private payload marker"[..]),
        None,
        Some(&b"unselected-suffix"[..]),
    ]);
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(encoded),
            Arc::new(UInt64Array::from(vec![0, u64::MAX, 1 << 63, 2])),
            Arc::new(Int64Array::new(signed.freeze(), None)),
            Arc::new(BooleanArray::from(vec![
                Some(false),
                None,
                Some(true),
                Some(false),
            ])),
        ],
    )
    .unwrap()
    .slice(1, 2)
}

fn assert_clean(
    dir: &tempfile::TempDir,
    statement: &crate::StatementMemory,
    spill: &NativeSpill,
    storage: &SpillStorage,
) {
    spill.drain();
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    assert_eq!(storage.global_tracker().bytes_consumed(), 0);
    assert_eq!(statement.stmt_disk_tracker().bytes_consumed(), 0);
    assert_eq!(spill.0.disk.bytes_consumed(), 0);
    assert_eq!(statement.stmt_tracker().bytes_consumed(), 0);
}

#[cfg(debug_assertions)]
#[test]
fn spill_debug_close_reports_live_runs_and_can_drain_after_release() {
    let (dir, statement, spill, storage) = setup(SpillEncryptionMethod::Plaintext, -1);
    let schema = batch(&statement).schema();
    let writer = block_on(spill.open_run(schema.clone().into())).unwrap();
    let buffered = block_on(spill.open_buffered_run(schema.into())).unwrap();
    {
        let active = spill.0.active.lock().unwrap();
        assert_eq!(active.locations.len(), 2);
        assert!(active
            .locations
            .values()
            .all(|location| location.file().ends_with("tiforth_spill.rs")));
        assert_ne!(active.locations[&0].line(), active.locations[&1].line());
    }

    let error = catch_unwind(AssertUnwindSafe(|| {
        spill.drain_with_timeout(Duration::from_millis(10));
    }))
    .expect_err("live runs should hit the drain deadline");
    assert!(error
        .downcast_ref::<String>()
        .unwrap()
        .contains("2 live runs"));

    drop(writer);
    drop(buffered);
    assert_clean(&dir, &statement, &spill, &storage);
}

#[test]
fn native_spill_preserves_sliced_pages_and_native_framing() {
    for method in [
        SpillEncryptionMethod::Plaintext,
        SpillEncryptionMethod::Aes128Ctr,
    ] {
        let (dir, statement, spill, storage) = setup(method, -1);
        let input = batch(&statement);
        let input_charge = statement.stmt_tracker().bytes_consumed();
        assert!(input_charge > 0);
        let schema = input.schema();
        let empty = RecordBatch::new_empty(schema.clone());
        let mut writer = block_on(spill.open_run(schema.clone().into())).unwrap();
        writer = block_on(writer.append(input.clone().into())).unwrap();
        writer = block_on(writer.append(empty.clone().into())).unwrap();
        let run = block_on(writer.seal()).unwrap();
        assert_eq!(statement.stmt_tracker().bytes_consumed(), input_charge);
        assert_eq!(dir.path().read_dir().unwrap().count(), 1);
        let marker = b"private payload marker";
        let backing = dir
            .path()
            .read_dir()
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let raw = std::fs::read(&backing).unwrap();
        assert!(!raw.is_empty(), "even a sub-block spill must be flushed");
        assert_eq!(
            raw.windows(marker.len()).any(|span| span == marker),
            method == SpillEncryptionMethod::Plaintext
        );
        assert!(storage.global_tracker().bytes_consumed() > 0);

        let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
        for _ in 0..2 {
            let reader = block_on(run.clone().open_reader(memory.clone())).unwrap();
            let SpillRead::Page { page, reader } = block_on(reader.read_next()).unwrap() else {
                panic!("missing sliced page");
            };
            assert_eq!(page.batch, input);
            assert_eq!(page.batch.schema(), schema);
            assert!(statement.stmt_tracker().bytes_consumed() > input_charge);
            drop(page);
            assert_eq!(statement.stmt_tracker().bytes_consumed(), input_charge);
            let SpillRead::Page { page, reader } = block_on(reader.read_next()).unwrap() else {
                panic!("missing zero-row page");
            };
            assert_eq!(page.batch, empty);
            drop(page);
            assert!(matches!(
                block_on(reader.read_next()).unwrap(),
                SpillRead::Eof
            ));
        }

        let mut corrupted = raw;
        corrupted[0] ^= 1;
        std::fs::write(backing, corrupted).unwrap();
        let reader = block_on(run.clone().open_reader(memory)).unwrap();
        assert!(matches!(
            block_on(reader.read_next()),
            Err(ArrowError::IoError(_, _))
        ));
        drop(run);
        drop(input);
        assert_clean(&dir, &statement, &spill, &storage);
    }
}

#[test]
fn buffered_spill_preserves_page_boundaries_with_and_without_read_budget() {
    for method in [
        SpillEncryptionMethod::Plaintext,
        SpillEncryptionMethod::Aes128Ctr,
    ] {
        let (dir, statement, spill, storage) = setup(method, -1);
        let input = batch(&statement);
        let schema = input.schema();
        let empty = RecordBatch::new_empty(schema.clone());
        let large = vec![b'x'; 8192];
        let mut columns = input.columns().to_vec();
        columns[0] = Arc::new(LargeBinaryArray::from(vec![Some(large.as_slice()), None]));
        let oversized = RecordBatch::try_new(schema.clone(), columns).unwrap();
        let pages = [&input, &empty, &oversized, &empty, &input];

        let mut writer = block_on(spill.open_buffered_run(schema.into())).unwrap();
        writer = block_on(writer.append(input.clone().into())).unwrap();
        assert_eq!(dir.path().read_dir().unwrap().count(), 0);
        for page in &pages[1..] {
            writer = block_on(writer.append((**page).clone().into())).unwrap();
        }
        let run = block_on(writer.seal()).unwrap();
        let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
        for exhaust in [false, true] {
            let _permit = exhaust.then(|| {
                statement
                    .tiforth_account()
                    .reserve_spill_buffer(SPILL_BUFFER_BUDGET_BYTES)
                    .unwrap()
            });
            let mut reader = block_on(run.clone().open_reader(memory.clone())).unwrap();
            for expected in pages {
                let SpillRead::Page { page, reader: next } = block_on(reader.read_next()).unwrap()
                else {
                    panic!("missing buffered spill page");
                };
                assert_eq!(&page.batch, expected);
                reader = next;
            }
            assert!(matches!(
                block_on(reader.read_next()).unwrap(),
                SpillRead::Eof
            ));
        }
        let file = dir
            .path()
            .read_dir()
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let mut raw = std::fs::read(&file).unwrap();
        raw[0] ^= 1;
        std::fs::write(file, raw).unwrap();
        let reader = block_on(run.clone().open_reader(memory)).unwrap();
        assert!(matches!(
            block_on(reader.read_next()),
            Err(ArrowError::IoError(_, _))
        ));
        drop(run);
        drop(oversized);
        drop(input);
        assert_clean(&dir, &statement, &spill, &storage);
    }
}

#[test]
fn pages_of_one_batch_are_stored_as_if_each_came_alone() {
    // Page by page: some that the buffer has room for together, one that needs
    // it empty, one that is larger than it, and small ones after that. A run that
    // begins with a larger one has another format.
    let small_first = [1, 17, 18, 40, 60, 200, 300, 302, 303, 330];
    let large_first = [300, 302, 303, 330];
    for method in [
        SpillEncryptionMethod::Plaintext,
        SpillEncryptionMethod::Aes128Ctr,
    ] {
        for (framed, room) in [(false, true), (true, true), (true, false)] {
            for ends in [&small_first[..], &large_first] {
                stored_as_if_each_came_alone(method, framed, room, ends);
            }
        }
    }
}

fn stored_as_if_each_came_alone(
    method: SpillEncryptionMethod,
    framed: bool,
    room: bool,
    ends: &[usize],
) {
    let (dir, statement, spill, storage) = setup(method, -1);
    let texts = (0..330_usize).map(|row| {
        let len = if row == 301 { 8192 } else { row % 47 };
        (row % 3 != 0).then(|| vec![row as u8; len])
    });
    // Pages with booleans are never joined.
    let schema = batch(&statement).schema().project(&[0, 1, 2]).unwrap();
    let input = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(LargeBinaryArray::from_iter(texts)),
            Arc::new(UInt64Array::from_iter_values(0..330)),
            Arc::new(Int64Array::from_iter_values((0..330).map(|row| -row))),
        ],
    )
    .unwrap();
    let starts = std::iter::once(&0).chain(ends);
    let parts: Vec<_> = starts
        .zip(ends)
        .map(|(start, end)| input.slice(*start, end - start))
        .collect();
    let permit = (!room).then(|| {
        statement
            .tiforth_account()
            .reserve_spill_buffer(SPILL_BUFFER_BUDGET_BYTES)
            .unwrap()
    });
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    let write = |together: bool| {
        let before = spill.stats();
        let layout = input.schema().into();
        let mut writer = block_on(if framed {
            spill.open_buffered_run(layout)
        } else {
            spill.open_run(layout)
        })
        .unwrap();
        if together {
            let pages = writer.append_pages(input.clone().into(), ends.to_vec());
            writer = block_on(pages).unwrap();
        } else {
            for part in &parts {
                writer = block_on(writer.append(part.clone().into())).unwrap();
            }
        }
        let run = block_on(writer.seal()).unwrap();
        let after = spill.stats();
        (run, (after.0 - before.0, after.3 - before.3))
    };
    let (together, stored) = write(true);
    let (alone, expected) = write(false);
    let case = format!("framed {framed}, room {room}, first page {}", ends[0]);
    assert_eq!(stored, expected, "writes and bytes, {case}");
    let open = |run: &Arc<dyn SpillRun>| {
        block_on(run.clone().open_reader_at(memory.clone(), 13, None)).unwrap()
    };
    let read = |reader: Box<dyn SpillReader>| match block_on(reader.read_next()).unwrap() {
        SpillRead::Page { page, reader } => (page.batch, reader),
        SpillRead::Eof => panic!("a page is missing, {case}"),
    };
    let mut readers = [&together, &alone].map(open);
    let mut positions = Vec::new();
    for part in &parts {
        let [position, expected] = [0, 1].map(|run| readers[run].position().unwrap().2);
        assert_eq!(position, expected, "{case}");
        positions.push(position);
        readers = readers.map(|reader| {
            let (page, reader) = read(reader);
            assert_eq!(page, *part);
            reader
        });
    }
    for reader in readers {
        assert!(matches!(
            block_on(reader.read_next()).unwrap(),
            SpillRead::Eof
        ));
    }
    // The pages that the reader already has come in their encoded form.
    for run in [&together, &alone] {
        let mut reader = open(run);
        let mut pages = page::Pages::new(memory.clone()).unwrap();
        let mut joined = 0;
        for (part, position) in parts.iter().zip(&positions) {
            assert_eq!(reader.position().unwrap().2, *position, "{case}");
            let page = match reader.join_next(&mut pages).unwrap() {
                page::Joined::Yes => {
                    joined += 1;
                    pages.restore(1, input.schema()).unwrap()
                }
                page::Joined::No => {
                    let page;
                    (page, reader) = read(reader);
                    page
                }
                page::Joined::Full => panic!("no page waits, {case}"),
            };
            assert_eq!(page, *part, "{case}");
        }
        let no = reader.join_next(&mut pages).unwrap();
        assert_eq!(no, page::Joined::No);
        assert!(matches!(
            block_on(reader.read_next()).unwrap(),
            SpillRead::Eof
        ));
        assert_eq!(joined > 0, framed && room && ends[0] == 1, "{case}");
    }
    drop((together, alone, permit, memory));
    assert_clean(&dir, &statement, &spill, &storage);
}

#[test]
fn spill_position_resumes_from_the_next_logical_page_after_a_refusal() {
    use std::sync::atomic::AtomicBool;
    use tiforth_memory::MemoryError;

    for method in [
        SpillEncryptionMethod::Plaintext,
        SpillEncryptionMethod::Aes128Ctr,
    ] {
        for (framed, single_page) in [(false, false), (true, false), (true, true)] {
            let (dir, statement, spill, storage) = setup(method, -1);
            let input = batch(&statement);
            let mut writer = if framed {
                block_on(spill.open_buffered_run(input.schema().into())).unwrap()
            } else {
                block_on(spill.open_run(input.schema().into())).unwrap()
            };
            let suffix = [
                input.slice(0, 1),
                RecordBatch::new_empty(input.schema()),
                input.slice(1, 1),
            ];
            writer = block_on(writer.append(input.clone().into())).unwrap();
            for page in &suffix {
                writer = block_on(writer.append(page.clone().into())).unwrap();
            }
            let run = block_on(writer.seal()).unwrap();
            let other = block_on(
                block_on(spill.open_run(input.schema().into()))
                    .unwrap()
                    .seal(),
            )
            .unwrap();
            let permit = single_page.then(|| {
                statement
                    .tiforth_account()
                    .reserve_spill_buffer(SPILL_BUFFER_BUDGET_BYTES)
                    .unwrap()
            });
            let baseline = statement.stmt_tracker().bytes_consumed();
            let refuse = Arc::new(AtomicBool::new(false));
            let memory = tidb_tiforth_statement::bind_page(&statement)
                .unwrap()
                .with_allocation_check({
                    let refuse = refuse.clone();
                    move || {
                        if refuse.swap(false, Relaxed) {
                            Err(MemoryError::Denied)
                        } else {
                            Ok(())
                        }
                    }
                });
            let section = 13;
            let reader =
                block_on(run.clone().open_reader_at(memory.clone(), section, None)).unwrap();
            let start = reader.position().unwrap();
            let SpillRead::Page { page, reader } = block_on(reader.read_next()).unwrap() else {
                panic!("the first page is missing");
            };
            assert_eq!(page.batch, input);
            drop(page);
            // Only the buffered reader retains bytes beyond one decoded page.
            assert_eq!(
                statement.stmt_tracker().bytes_consumed() > baseline,
                framed && !single_page,
            );
            let position = reader.position().unwrap();

            for (run, section, position) in [
                (run.clone(), section + 1, position),
                (other, section, start),
                (
                    run.clone(),
                    section,
                    SpillPosition(position.0, position.1, u64::MAX),
                ),
            ] {
                assert!(matches!(
                    block_on(run.open_reader_at(memory.clone(), section, Some(position))),
                    Err(ArrowError::InvalidArgumentError(_))
                ));
            }
            refuse.store(true, Relaxed);
            let Err(ArrowError::ExternalError(error)) = block_on(reader.read_next()) else {
                panic!("the next decoded page must be refused");
            };
            assert_eq!(
                error.downcast_ref::<MemoryError>(),
                Some(&MemoryError::Denied)
            );

            let reader = block_on(run.clone().open_reader_at(
                memory.clone(),
                section,
                Some(position),
            ))
            .unwrap();
            refuse.store(true, Relaxed);
            let Err(ArrowError::ExternalError(error)) = block_on(reader.read_next()) else {
                panic!("the reopened page must still use the statement's allocator");
            };
            assert_eq!(
                error.downcast_ref::<MemoryError>(),
                Some(&MemoryError::Denied)
            );

            let mut reader = block_on(run.clone().open_reader_at(
                memory.clone(),
                section,
                Some(position),
            ))
            .unwrap();
            for expected in suffix {
                let SpillRead::Page { page, reader: next } = block_on(reader.read_next()).unwrap()
                else {
                    panic!("the committed position skipped an unread page");
                };
                assert_eq!(page.batch, expected);
                reader = next;
            }
            assert_eq!(spill.stats().1, 4);
            let end = reader.position().unwrap();
            drop(reader);
            let reader = block_on(
                run.clone()
                    .open_reader_at(memory.clone(), section, Some(end)),
            )
            .unwrap();
            assert!(matches!(
                block_on(reader.read_next()).unwrap(),
                SpillRead::Eof
            ));

            let reader =
                block_on(run.clone().open_reader_at(memory, section, Some(position))).unwrap();
            statement
                .sql_killer()
                .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
            assert!(matches!(
                block_on(reader.read_next()),
                Err(ArrowError::ComputeError(_))
            ));
            assert_eq!(spill.stats().1, 4);
            drop(permit);
            drop(run);
            drop(input);
            assert_clean(&dir, &statement, &spill, &storage);
        }
    }
}

#[test]
fn buffered_spill_shares_its_allowance_across_bindings_and_refunds_abandoned_writers() {
    let (dir, statement, spill, storage) = setup(SpillEncryptionMethod::Plaintext, -1);
    let input = batch(&statement);
    let sibling = NativeSpill::new(&statement, 19);
    let bytes = statement.stmt_tracker().bytes_consumed();
    let mut writers = Vec::new();
    for _ in 0..(SPILL_BUFFER_BUDGET_BYTES / (4 * 1024)) {
        writers.push(block_on(spill.open_buffered_run(input.schema().into())).unwrap());
    }
    assert_eq!(
        statement.stmt_tracker().bytes_consumed(),
        bytes + SPILL_BUFFER_BUDGET_BYTES as i64
    );
    let fallback = block_on(sibling.open_buffered_run(input.schema().into())).unwrap();
    assert_eq!(
        statement.stmt_tracker().bytes_consumed(),
        bytes + SPILL_BUFFER_BUDGET_BYTES as i64
    );
    let fallback = block_on(fallback.append(input.clone().into())).unwrap();
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    drop(fallback);
    sibling.drain();

    drop(writers.pop().unwrap().append(input.clone().into()));
    drop(writers);
    drop(input);
    assert_clean(&dir, &statement, &spill, &storage);
    assert!(statement
        .tiforth_account()
        .reserve_spill_buffer(SPILL_BUFFER_BUDGET_BYTES)
        .is_some());
}

#[test]
fn native_spill_refuses_global_disk_quota_and_discards_partial_file() {
    let (dir, statement, spill, storage) = setup(SpillEncryptionMethod::Plaintext, 31);
    let input = batch(&statement);
    let writer = block_on(spill.open_run(input.schema().into())).unwrap();
    let Err(ArrowError::ExternalError(error)) = block_on(writer.append(input.into())) else {
        panic!("expected native temporary space quota")
    };
    assert!(matches!(
        error.downcast_ref::<DiskError>(),
        Some(DiskError::QuotaExceeded)
    ));
    assert_clean(&dir, &statement, &spill, &storage);
}

fn observe_unsealed_file(dir: &tempfile::TempDir) -> std::fs::File {
    let mut entries = dir.path().read_dir().unwrap();
    let path = entries.next().unwrap().unwrap().path();
    assert!(entries.next().is_none());
    let file = std::fs::File::open(path).unwrap();
    assert_eq!(file.metadata().unwrap().len(), 0);
    file
}

#[test]
fn native_spill_drops_a_queued_append_and_discards_the_healthy_tail_after_cancel() {
    for method in [
        SpillEncryptionMethod::Plaintext,
        SpillEncryptionMethod::Aes128Ctr,
    ] {
        let (dir, statement, spill, storage) = setup(method, -1);
        let input = batch(&statement);
        let writer = block_on(spill.open_run(input.schema().into())).unwrap();
        let writer = block_on(writer.append(input.clone().into())).unwrap();
        assert!(storage.global_tracker().bytes_consumed() > 0);
        let observer = observe_unsealed_file(&dir);

        let (started_tx, started_rx) = crossbeam_channel::bounded(2);
        let (release_tx, release_rx) = crossbeam_channel::bounded::<()>(0);
        for _ in 0..2 {
            let started = started_tx.clone();
            let release = release_rx.clone();
            enqueue(Box::new(move || {
                started.send(()).unwrap();
                let _ = release.recv();
            }));
        }
        for _ in 0..2 {
            started_rx.recv_timeout(DEADLINE).unwrap();
        }
        drop(writer.append(input.into()));
        statement
            .sql_killer()
            .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
        // Both work lanes are occupied. Disposal must unlink the file and
        // refund its charges without waiting for either worker or flushing.
        std::thread::scope(|scope| {
            let (cleaned, done) = sync_channel(1);
            scope.spawn(move || {
                assert_clean(&dir, &statement, &spill, &storage);
                assert_eq!(observer.metadata().unwrap().len(), 0);
                cleaned.send(()).unwrap();
            });
            let outcome = done.recv_timeout(DEADLINE);
            drop(release_tx);
            outcome.expect("disposal waited for unrelated I/O");
        });
    }
}

#[test]
fn native_spill_failed_append_discards_the_healthy_tail_on_the_work_lane() {
    for method in [
        SpillEncryptionMethod::Plaintext,
        SpillEncryptionMethod::Aes128Ctr,
    ] {
        let (dir, statement, spill, storage) = setup(method, -1);
        let input = batch(&statement);
        let writer = block_on(spill.open_run(input.schema().into())).unwrap();
        let writer = block_on(writer.append(input.into())).unwrap();
        assert!(storage.global_tracker().bytes_consumed() > 0);
        let observer = observe_unsealed_file(&dir);
        let wrong_schema = RecordBatch::new_empty(Arc::new(Schema::empty()));
        assert!(matches!(
            block_on(writer.append(wrong_schema.into())),
            Err(ArrowError::SchemaError(_))
        ));
        assert_clean(&dir, &statement, &spill, &storage);
        assert_eq!(observer.metadata().unwrap().len(), 0);
    }
}

#[test]
fn buffered_spill_refuses_a_page_with_other_schema_metadata_and_refunds() {
    for method in [
        SpillEncryptionMethod::Plaintext,
        SpillEncryptionMethod::Aes128Ctr,
    ] {
        let (dir, statement, spill, storage) = setup(method, -1);
        let input = batch(&statement);
        let before = statement.stmt_tracker().bytes_consumed();
        let writer = block_on(spill.open_buffered_run(input.schema().into())).unwrap();
        let writer = block_on(writer.append(input.clone().into())).unwrap();
        assert!(statement.stmt_tracker().bytes_consumed() > before);
        let mut metadata = input.schema().metadata().clone();
        metadata.insert("tiforth", "group-run/v2");
        let other = Arc::new(Schema::new_with_metadata(
            input.schema().fields().clone(),
            metadata,
        ));
        let wrong_schema = RecordBatch::try_new(other, input.columns().to_vec()).unwrap();
        drop(input);
        assert!(matches!(
            block_on(writer.append(wrong_schema.into())),
            Err(ArrowError::SchemaError(_))
        ));
        assert_clean(&dir, &statement, &spill, &storage);
    }
}

#[test]
fn native_spill_admits_the_actual_aes_read_scratch_separately_from_write_scratch() {
    let method = SpillEncryptionMethod::Aes128Ctr;
    let (dir, statement, spill, storage) = setup(method, -1);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "value",
        DataType::Int64,
        false,
    )]));
    let input = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values([42]))],
    )
    .unwrap();
    let writer = block_on(spill.open_run(schema.into())).unwrap();
    let writer = block_on(writer.append(input.into())).unwrap();
    let write_scratch = DiskFileReaderWriter::scratch_bytes(method) as i64;
    assert_eq!(write_scratch, 2_048);
    assert_eq!(statement.stmt_tracker().bytes_consumed(), write_scratch);
    let run = block_on(writer.seal()).unwrap();
    assert_eq!(statement.stmt_tracker().bytes_consumed(), 0);

    // The checksum frame and the restored Arrow value fit. Two native
    // framing blocks would still trip the real Session hard limit.
    statement.session_tracker().set_bytes_limit(1_280);
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    let reader = block_on(run.open_reader(memory)).unwrap();
    let SpillRead::Page { page, reader } = block_on(reader.read_next()).unwrap() else {
        panic!("expected a restored page");
    };
    assert_eq!(
        page.batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        42
    );
    assert!(statement.check().is_ok());
    drop(page);
    assert!(matches!(
        block_on(reader.read_next()).unwrap(),
        SpillRead::Eof
    ));
    assert_clean(&dir, &statement, &spill, &storage);
}

#[test]
fn native_spill_refuses_a_restored_arrow_buffer_under_statement_admission() {
    let method = SpillEncryptionMethod::Plaintext;
    let (dir, statement, spill, storage) = setup(method, -1);
    let input = batch(&statement);
    let writer = block_on(spill.open_run(input.schema().into())).unwrap();
    let writer = block_on(writer.append(input.into())).unwrap();
    let run = block_on(writer.seal()).unwrap();
    assert_eq!(statement.stmt_tracker().bytes_consumed(), 0);
    // The native framing buffer still fits. The first restored Arrow buffer
    // must take the original statement's allocator path and fail admission.
    let scratch = DiskFileReaderWriter::scratch_bytes(method) as i64;
    statement.session_tracker().set_bytes_limit(scratch + 1);
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    let reader = block_on(run.clone().open_reader(memory)).unwrap();
    let Err(ArrowError::ExternalError(error)) = block_on(reader.read_next()) else {
        panic!("expected native statement to refuse restored Arrow storage");
    };
    assert_eq!(
        error.downcast_ref::<tiforth_memory::MemoryError>(),
        Some(&tiforth_memory::MemoryError::Denied),
    );
    assert!(statement.check().is_err());
    drop(run);
    assert_clean(&dir, &statement, &spill, &storage);
}

#[test]
fn native_spill_interrupted_write_keeps_original_error_and_one_charge() {
    let (dir, statement, spill, storage) = setup(SpillEncryptionMethod::Plaintext, -1);
    let input = batch(&statement);
    let mut charge = Charge::new(&spill.0);
    let mut attempts = 0;
    let layout = input.schema().into();
    let page = input.into();
    let result = write_page(&mut charge, &statement, &layout, &page, |_bytes| {
        attempts += 1;
        Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "native writer interrupted",
        ))
    });
    let Err(ArrowError::IoError(_, error)) = result else {
        panic!("expected the native interrupted error");
    };
    assert_eq!(error.kind(), io::ErrorKind::Interrupted);
    assert_eq!(error.to_string(), "native writer interrupted");
    assert_eq!(attempts, 1);
    assert_eq!(
        storage.global_tracker().bytes_consumed(),
        size_of::<u64>() as i64
    );
    drop(charge);
    drop(page);
    assert_clean(&dir, &statement, &spill, &storage);
}

#[test]
fn native_spill_rejects_a_malformed_binary_page_before_the_next_page() {
    let (dir, statement, spill, storage) = setup(SpillEncryptionMethod::Plaintext, -1);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "encoded",
        DataType::LargeBinary,
        false,
    )]));
    let valid = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(LargeBinaryArray::from(vec![Some(&b"valid"[..])]))],
    )
    .unwrap();

    for malformed in [valid.clone(), RecordBatch::new_empty(schema.clone())] {
        let layout = RunLayout::from(schema.clone());
        let mut bytes = Vec::new();
        page::write(
            &mut |data| {
                bytes.extend_from_slice(data);
                Ok(())
            },
            &layout,
            &malformed.into(),
        )
        .unwrap();
        // Each page starts with the row count, its size in memory, a validity
        // tag and the length of its variable-width payload.
        let payload_len = u64::from_le_bytes(bytes[17..25].try_into().unwrap());
        bytes[17..25].copy_from_slice(&(payload_len + 1).to_le_bytes());
        page::write(
            &mut |data| {
                bytes.extend_from_slice(data);
                Ok(())
            },
            &layout,
            &valid.clone().into(),
        )
        .unwrap();

        let live = Live::new(spill.0.clone());
        let mut writer = Writer {
            file: UnsealedFile::default(),
            scratch: Some(
                spill
                    .0
                    .scratch(
                        DiskFileReaderWriter::scratch_bytes(storage.encryption()),
                        WRITE_SCRATCH,
                    )
                    .unwrap(),
            ),
            buffer: None,
            charge: Charge::new(&spill.0),
            live,
            layout,
        };
        writer
            .file
            .0
            .init_with_file_name(&storage, "malformed-")
            .unwrap();
        writer.charge.consume(bytes.len(), &statement).unwrap();
        writer.file.0.write(&bytes).unwrap();
        let run = block_on(Box::new(Dispose::new(writer)).seal()).unwrap();
        let reader =
            block_on(run.open_reader(tidb_tiforth_statement::bind_page(&statement).unwrap()))
                .unwrap();
        let Err(ArrowError::ParseError(message)) = block_on(reader.read_next()) else {
            panic!("malformed first page read through into the next page");
        };
        assert_eq!(
            message,
            "spilled lengths differ from the length of their values"
        );
        assert_clean(&dir, &statement, &spill, &storage);
    }
}

#[test]
fn aggregate_and_join_use_the_native_statement_storage_with_or_without_a_server() {
    let standalone =
        crate::StatementMemory::new(1 << 20, OomAction::Cancel, 1).with_tmp_storage_on_oom(true);
    assert!(standalone.configured_spill_storage().is_none());
    let (_dir, installed, _spill, server) = setup(SpillEncryptionMethod::Plaintext, -1);
    for (statement, expected) in [
        (&standalone, standalone.spill_storage()),
        (&installed, server),
    ] {
        let agg = NativeSpill::new(statement, 42);
        let join = NativeSpill::new(statement, 43);
        assert!(Arc::ptr_eq(&agg.0.storage, &expected));
        assert!(Arc::ptr_eq(&join.0.storage, &expected));
        assert!(Arc::ptr_eq(&statement.spill_storage(), &expected));
    }
    assert!(standalone.configured_spill_storage().is_none());
}
