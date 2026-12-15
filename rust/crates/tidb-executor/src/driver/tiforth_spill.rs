//! TiDB temporary storage for a compiled BP operator's Arrow pages.

use std::future::Future;
use std::io::{self, Read};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::task::{Context, Poll};

use arrow_array::RecordBatch;
use arrow_schema::{ArrowError, SchemaRef};
use crossbeam_channel::{unbounded, Sender};
use futures::channel::oneshot;
use tidb_chunk::chunk_in_disk::DiskError;
use tidb_chunk::chunk_util::{DiskFileReaderWriter, SealedDiskFile, SealedDiskReader};
use tidb_memory::LABEL_FOR_CHUNK_DATA_IN_DISK_BY_CHUNKS;
use tidb_spill_storage::SpillStorage;
use tidb_tiforth_statement::{retain_bytes, RetainedBytes};
use tiforth_memory::{HostMemory, SiteId};
use tiforth_operator::spill::{
    SpillFuture, SpillRead, SpillReader, SpillRun, SpillService, SpillWriter,
};

// TiForth's spill page codec, from the linked TiForth checkout.
#[path = "../../../../../../tiforth/test-support/fixtures/benches/spill_page.rs"]
mod page;

const WRITE_SCRATCH: SiteId = SiteId::host(0xb991);
const READ_SCRATCH: SiteId = SiteId::host(0xb992);

type Job = Box<dyn FnOnce() + Send>;

fn queue(threads: usize, name: &'static str) -> Sender<Job> {
    let (send, recv) = unbounded::<Job>();
    for _ in 0..threads {
        let recv = recv.clone();
        tidb_goruntime::worker_pool::spawn_lane_detached(name, move || {
            for job in recv {
                // Unwind drops the operation's completion and local state
                // before the lane accepts its next job.
                let _ = catch_unwind(AssertUnwindSafe(job));
            }
        });
    }
    send
}

fn enqueue(job: Job) {
    static WORK: OnceLock<Sender<Job>> = OnceLock::new();
    send_job(WORK.get_or_init(|| queue(2, "tidb-tiforth-spill")), job);
}

fn dispose(job: Job) {
    static CLEANUP: OnceLock<Sender<Job>> = OnceLock::new();
    send_job(
        CLEANUP.get_or_init(|| queue(1, "tidb-tiforth-spill-dispose")),
        job,
    );
}

fn send_job(queue: &Sender<Job>, job: Job) {
    queue
        .send(job)
        .unwrap_or_else(|_| unreachable!("the process owns the native spill lanes"));
}

struct Completion<T> {
    result: oneshot::Receiver<Result<T, ArrowError>>,
    queued: Arc<Mutex<Option<Job>>>,
}

impl<T> Future for Completion<T> {
    type Output = Result<T, ArrowError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.result).poll(cx).map(|result| {
            result.map_err(|_| {
                ArrowError::ComputeError("native spill job ended without completion".into())
            })?
        })
    }
}

impl<T> Drop for Completion<T> {
    fn drop(&mut self) {
        self.result.close();
        // Remove a queued operation immediately. Any captured native file
        // owner goes to the independent cleanup lane. The work queue retains
        // only an empty entry until a worker reaches it.
        let job = self.queued.lock().unwrap().take();
        drop(job);
    }
}

fn submit<T: Send + 'static>(
    job: impl FnOnce() -> Result<T, ArrowError> + Send + 'static,
) -> SpillFuture<T> {
    let (send, result) = oneshot::channel();
    let run: Job = Box::new(move || {
        if !send.is_canceled() {
            let _ = send.send(job());
        }
    });
    let queued = Arc::new(Mutex::new(Some(run)));
    let entry = queued.clone();
    enqueue(Box::new(move || {
        let job = entry.lock().unwrap().take();
        if let Some(job) = job {
            job();
        }
    }));
    Box::pin(Completion { result, queued })
}

/// The underlying native objects close and unlink from their Drop impls.
/// Any destructor reached on a BP worker only submits their ownership.
struct Dispose<T: Send + 'static>(Option<T>);

impl<T: Send + 'static> Dispose<T> {
    fn new(value: T) -> Self {
        Self(Some(value))
    }

    fn take(mut self) -> T {
        self.0.take().unwrap()
    }

    fn get(&self) -> &T {
        self.0.as_ref().unwrap()
    }
}

impl<T: Send + 'static> Drop for Dispose<T> {
    fn drop(&mut self) {
        if let Some(value) = self.0.take() {
            dispose(Box::new(move || drop(value)));
        }
    }
}

struct Origin {
    statement: crate::StatementMemory,
    storage: Arc<SpillStorage>,
    disk: Arc<tidb_disk::Tracker>,
    keep_disk_peak: bool,
    active: Mutex<usize>,
    idle: Condvar,
    writes: AtomicUsize,
    reads: AtomicUsize,
    #[cfg(test)]
    pause: Mutex<Option<tests::SpillPause>>,
}

impl Origin {
    fn check(&self) -> Result<(), ArrowError> {
        if self.statement.is_finished() {
            return Err(ArrowError::ComputeError(
                "native spill statement has closed".into(),
            ));
        }
        self.statement
            .check()
            .map_err(|stop| ArrowError::ComputeError(stop.to_mysql_error().to_string()))
    }

    fn scratch(&self, bytes: usize, site: SiteId) -> Result<RetainedBytes, ArrowError> {
        retain_bytes(&self.statement, bytes, site)
            .map_err(|error| ArrowError::ExternalError(Box::new(error)))
    }
}

impl Drop for Origin {
    fn drop(&mut self) {
        if !self.keep_disk_peak {
            self.statement
                .tiforth_account()
                .with_tracker(|_| self.disk.detach());
        }
    }
}

/// A spill binding for one operator and its original statement.
pub(in crate::driver) struct NativeSpill(Arc<Origin>);

impl NativeSpill {
    pub(in crate::driver) fn new(statement: &crate::StatementMemory, id: i64) -> Option<Self> {
        Self::with_disk_peak(statement, id, false)
    }

    pub(in crate::driver) fn for_hash_agg(statement: &crate::StatementMemory, id: i64) -> Option<Self> {
        Self::with_disk_peak(statement, id, true)
    }

    fn with_disk_peak(statement: &crate::StatementMemory, id: i64, keep_disk_peak: bool) -> Option<Self> {
        let storage = statement.configured_spill_storage()?;
        let disk = if keep_disk_peak {
            // Native HashAgg keeps its plan-ID tracker attached through
            // Close so EXPLAIN can read it. Reopens share that peak.
            statement.tiforth_account().with_tracker_alone(|_| {
                statement
                    .stmt_disk_tracker()
                    .search_tracker_without_lock(id)
                    .unwrap_or_else(|| statement.operator_disk_tracker(id))
            })
        } else {
            statement.operator_disk_tracker(id)
        };
        Some(Self(Arc::new(Origin {
            statement: statement.clone(),
            storage,
            disk,
            keep_disk_peak,
            active: Mutex::new(0),
            idle: Condvar::new(),
            writes: AtomicUsize::new(0),
            reads: AtomicUsize::new(0),
            #[cfg(test)]
            pause: Mutex::new(tests::take_pause()),
        })))
    }

    /// Native executor Close, after dropping the pull graph, can wait for
    /// the actual files to be gone before native statement teardown detaches
    /// its disk root. This method is never called from the BP callbacks.
    pub(in crate::driver) fn drain(&self) {
        drop(
            self.0
                .idle
                .wait_while(self.0.active.lock().unwrap(), |count| *count != 0)
                .unwrap(),
        );
    }

    pub(in crate::driver) fn stats(&self) -> (usize, usize, i64, i64) {
        (
            self.0.writes.load(Relaxed),
            self.0.reads.load(Relaxed),
            self.0.disk.max_consumed(),
            self.0.disk.bytes_consumed(),
        )
    }
}

/// A run (including queued open), ending only after native cleanup and refund.
struct Live(Arc<Origin>);

impl Live {
    fn new(origin: Arc<Origin>) -> Self {
        *origin.active.lock().unwrap() += 1;
        Self(origin)
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        let mut count = self.0.active.lock().unwrap();
        *count -= 1;
        if *count == 0 {
            self.0.idle.notify_all();
        }
    }
}

struct Charge {
    tracker: Arc<tidb_disk::Tracker>,
    account: Arc<tidb_variable::mem_quota::TiForthStatementAccount>,
    bytes: i64,
}

impl Charge {
    fn new(origin: &Origin) -> Self {
        let tracker = tidb_disk::new_tracker(LABEL_FOR_CHUNK_DATA_IN_DISK_BY_CHUNKS, -1);
        let account = origin.statement.tiforth_account();
        account.with_tracker(|_| tracker.attach_to(&origin.disk));
        Self {
            tracker,
            account,
            bytes: 0,
        }
    }

    fn consume(&mut self, len: usize, statement: &crate::StatementMemory) -> io::Result<()> {
        let len = i64::try_from(len).map_err(io::Error::other)?;
        let total = self
            .bytes
            .checked_add(len)
            .ok_or_else(|| io::Error::other("native spill byte count overflow"))?;
        self.account.with_tracker(|_| {
            if statement.is_finished() {
                return Err(io::Error::other("native spill statement has closed"));
            }
            self.bytes = total;
            if self.tracker.consume_and_check_exceed(len) {
                return Err(io::Error::other(DiskError::QuotaExceeded));
            }
            Ok(())
        })
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.account.with_tracker(|_| {
            self.tracker.release(self.bytes);
            self.tracker.detach();
        });
    }
}

/// The file can reach Drop only on the work or disposal lane. A successful
/// seal takes ownership out of this guard and flushes the native framing.
#[derive(Default)]
struct UnsealedFile(DiskFileReaderWriter);

impl Drop for UnsealedFile {
    fn drop(&mut self) {
        self.0.discard();
    }
}

struct Writer {
    file: UnsealedFile,
    scratch: Option<RetainedBytes>,
    charge: Charge,
    live: Live,
    schema: SchemaRef,
}

// A native file write either accepted the complete segment or returned its
// terminal error. In particular, a checksum/cipher error latches Interrupted.
fn write_page(
    charge: &mut Charge,
    statement: &crate::StatementMemory,
    batch: &RecordBatch,
    mut write: impl FnMut(&[u8]) -> io::Result<()>,
) -> Result<(), ArrowError> {
    page::write(
        &mut |bytes| {
            charge.consume(bytes.len(), statement)?;
            write(bytes)
        },
        batch,
    )
    .map_err(map_disk_error)
}

fn map_disk_error(error: ArrowError) -> ArrowError {
    let quota = match &error {
        ArrowError::IoError(_, source) => matches!(
            source
                .get_ref()
                .and_then(|inner| inner.downcast_ref::<DiskError>()),
            Some(DiskError::QuotaExceeded)
        ),
        _ => false,
    };
    if quota {
        ArrowError::ExternalError(Box::new(DiskError::QuotaExceeded))
    } else {
        error
    }
}

impl SpillService for NativeSpill {
    fn open_run(&self, schema: SchemaRef) -> SpillFuture<Box<dyn SpillWriter>> {
        let live = Live::new(self.0.clone());
        submit(move || {
            live.0.check()?;
            page::validate(&schema)?;
            let charge = Charge::new(&live.0);
            let writer = Writer {
                file: UnsealedFile::default(),
                scratch: None,
                charge,
                live,
                schema,
            };
            Ok(Box::new(Dispose::new(writer)) as Box<dyn SpillWriter>)
        })
    }
}

impl SpillWriter for Dispose<Writer> {
    fn append(self: Box<Self>, batch: RecordBatch) -> SpillFuture<Box<dyn SpillWriter>> {
        submit(move || {
            let mut writer = self.take();
            writer.live.0.check()?;
            if writer.schema != *batch.schema_ref() {
                return Err(ArrowError::SchemaError(
                    "native spill page differs from its run schema".into(),
                ));
            }
            if !writer.file.0.is_open() {
                let origin = &writer.live.0;
                let bytes = DiskFileReaderWriter::scratch_bytes(origin.storage.encryption());
                writer.scratch = Some(origin.scratch(bytes, WRITE_SCRATCH)?);
                writer
                    .file
                    .0
                    .init_with_file_name(&writer.live.0.storage, "tiforth-")?;
            }
            write_page(
                &mut writer.charge,
                &writer.live.0.statement,
                &batch,
                |bytes| writer.file.0.write(bytes).map(|_| ()),
            )?;
            drop(batch);
            writer.live.0.writes.fetch_add(1, Relaxed);
            writer.live.0.check()?;
            Ok(Box::new(Dispose::new(writer)) as Box<dyn SpillWriter>)
        })
    }

    fn seal(self: Box<Self>) -> SpillFuture<Arc<dyn SpillRun>> {
        submit(move || {
            let mut writer = self.take();
            writer.live.0.check()?;
            let len = usize::try_from(writer.file.0.off_write())
                .map_err(|_| ArrowError::ComputeError("native spill file size overflow".into()))?;
            let file = if writer.file.0.is_open() {
                Some(std::mem::take(&mut writer.file.0).seal()?)
            } else {
                None
            };
            let Writer {
                scratch,
                charge,
                live,
                schema,
                ..
            } = writer;
            drop(scratch);
            let sealed = Sealed {
                file,
                _charge: charge,
                live,
                schema,
                len,
            };
            #[cfg(test)]
            if sealed.file.is_some() {
                let pause = sealed.live.0.pause.lock().unwrap().take();
                if let Some(pause) = pause {
                    pause.wait();
                }
            }
            sealed.live.0.check()?;
            Ok(Arc::new(Dispose::new(sealed)) as Arc<dyn SpillRun>)
        })
    }
}

struct Sealed {
    file: Option<SealedDiskFile>,
    _charge: Charge,
    live: Live,
    schema: SchemaRef,
    len: usize,
}

impl SpillRun for Dispose<Sealed> {
    fn open_reader(self: Arc<Self>, memory: HostMemory) -> SpillFuture<Box<dyn SpillReader>> {
        submit(move || {
            self.get().live.0.check()?;
            Ok(Box::new(Reader {
                run: self,
                memory,
                offset: 0,
            }) as Box<dyn SpillReader>)
        })
    }
}

struct Reader {
    run: Arc<Dispose<Sealed>>,
    memory: HostMemory,
    offset: usize,
}

impl SpillReader for Reader {
    fn read_next(mut self: Box<Self>) -> SpillFuture<SpillRead> {
        submit(move || {
            let run = self.run.get();
            run.live.0.check()?;
            if self.offset == run.len {
                return Ok(SpillRead::Eof);
            }
            let file = run.file.as_ref().expect("nonempty run owns a sealed file");
            let _scratch = run
                .live
                .0
                .scratch(file.read_scratch_bytes(), READ_SCRATCH)?;
            let mut input = ReadPage {
                file: file.open_reader()?,
                len: run.len,
                offset: self.offset,
            };
            let batch = page::read(&mut input, run.schema.clone(), &self.memory)?;
            run.live.0.reads.fetch_add(1, Relaxed);
            run.live.0.check()?;
            self.offset = input.offset;
            Ok(SpillRead::Page {
                batch,
                reader: self,
            })
        })
    }
}

struct ReadPage<'a> {
    file: SealedDiskReader<'a>,
    len: usize,
    offset: usize,
}

impl Read for ReadPage<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let count = bytes.len().min(self.remaining());
        if count == 0 {
            return Ok(0);
        }
        let count = self
            .file
            .read_full_at(&mut bytes[..count], self.offset as i64)?;
        self.offset += count;
        Ok(count)
    }
}

impl page::PageInput for ReadPage<'_> {
    fn remaining(&self) -> usize {
        self.len - self.offset
    }
}

use page::PageInput;

#[cfg(test)]
#[path = "tiforth_spill_tests.rs"]
mod tests;

#[cfg(test)]
pub(crate) use tests::pause_next_spill_seal;
