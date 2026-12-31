//! TiDB temporary storage for a compiled BP operator's Arrow pages.

use std::fs::File;
use std::future::Future;
use std::io::{self, Read};
use std::num::NonZeroU64;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::task::{Context, Poll};

use arrow_schema::ArrowError;
use crossbeam_channel::{unbounded, Sender};
use futures::channel::oneshot;
use tidb_chunk::chunk_in_disk::DiskError;
use tidb_chunk::chunk_util::{DiskFileReaderWriter, SealedDiskFile, SealedDiskReader};
use tidb_memory::LABEL_FOR_CHUNK_DATA_IN_DISK_BY_CHUNKS;
use tidb_spill_storage::SpillStorage;
use tidb_tiforth_statement::{retain_bytes, RetainedBytes};
use tiforth_memory::{HostMemory, SiteId};
use tiforth_operator::spill::{
    RunLayout, SpillFuture, SpillPage, SpillPosition, SpillRead, SpillReader, SpillRun,
    SpillService, SpillWriter,
};

// TiForth's spill page codec (tiforth_operator::spill::page, #refine:#119).
use tiforth_operator::spill::page;

#[path = "tiforth_spill_buffered.rs"]
mod buffered;

#[path = "tiforth_spill_handles.rs"]
mod handles;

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

    fn get_mut(&mut self) -> &mut T {
        self.0.as_mut().unwrap()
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
    /// Under the operator's plan id. It stays attached past Close, as the
    /// native operators' do, so that EXPLAIN ANALYZE reads its peak.
    disk: Arc<tidb_disk::Tracker>,
    active: Mutex<ActiveRuns>,
    idle: Condvar,
    writes: AtomicUsize,
    reads: AtomicUsize,
    #[cfg(test)]
    pause: Mutex<Option<tests::SpillPause>>,
}

#[derive(Default)]
struct ActiveRuns {
    count: usize,
    #[cfg(debug_assertions)]
    next_id: usize,
    #[cfg(debug_assertions)]
    locations: std::collections::BTreeMap<usize, &'static std::panic::Location<'static>>,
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

/// A spill binding for one operator and its original statement.
pub(in crate::driver) struct NativeSpill(Arc<Origin>);

impl NativeSpill {
    pub(in crate::driver) fn new(statement: &crate::StatementMemory, id: i64) -> Self {
        // Use the same server-owned or lazy standalone storage as the native executor.
        let storage = statement.spill_storage();
        // Reopens share one tracker, and so its peak.
        let disk = statement.tiforth_account().with_tracker_alone(|_| {
            statement
                .stmt_disk_tracker()
                .search_tracker_without_lock(id)
                .unwrap_or_else(|| statement.operator_disk_tracker(id))
        });
        Self(Arc::new(Origin {
            statement: statement.clone(),
            storage,
            disk,
            active: Mutex::default(),
            idle: Condvar::new(),
            writes: AtomicUsize::new(0),
            reads: AtomicUsize::new(0),
            #[cfg(test)]
            pause: Mutex::new(tests::take_pause()),
        }))
    }

    /// Native executor Close, after dropping the pull graph, can wait for
    /// the actual files to be gone before native statement teardown detaches
    /// its disk root. This method is never called from the BP callbacks.
    pub(in crate::driver) fn drain(&self) {
        #[cfg(debug_assertions)]
        self.drain_with_timeout(std::time::Duration::from_secs(10));
        #[cfg(not(debug_assertions))]
        drop(
            self.0
                .idle
                .wait_while(self.0.active.lock().unwrap(), |active| active.count != 0)
                .unwrap(),
        );
    }

    #[cfg(debug_assertions)]
    fn drain_with_timeout(&self, timeout: std::time::Duration) {
        let deadline = std::time::Instant::now() + timeout;
        let mut active = self.0.active.lock().unwrap();
        while active.count != 0 {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                let locations = active.locations.clone();
                let count = active.count;
                drop(active);
                for (id, location) in locations {
                    eprintln!("native spill run {id} still live at Close, created at {location}");
                }
                panic!("native spill Close timed out after {timeout:?} with {count} live runs");
            }
            (active, _) = self.0.idle.wait_timeout(active, remaining).unwrap();
        }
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
struct Live(Arc<Origin>, #[cfg(debug_assertions)] usize);

impl Live {
    #[cfg_attr(debug_assertions, track_caller)]
    fn new(origin: Arc<Origin>) -> Self {
        let mut active = origin.active.lock().unwrap();
        active.count += 1;
        #[cfg(debug_assertions)]
        {
            let id = active.next_id;
            active.next_id += 1;
            active.locations.insert(id, std::panic::Location::caller());
            drop(active);
            Self(origin, id)
        }
        #[cfg(not(debug_assertions))]
        {
            drop(active);
            Self(origin)
        }
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        let mut active = self.0.active.lock().unwrap();
        #[cfg(debug_assertions)]
        debug_assert!(active.locations.remove(&self.1).is_some());
        active.count -= 1;
        if active.count == 0 {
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
    buffer: Option<buffered::WriteBuffer>,
    charge: Charge,
    live: Live,
    layout: RunLayout,
}

impl Writer {
    fn check_page(&self, page: &SpillPage) -> Result<(), ArrowError> {
        self.live.0.check()?;
        if self.layout.schema != *page.batch.schema_ref() {
            return Err(ArrowError::SchemaError(
                "native spill page differs from its run schema".into(),
            ));
        }
        Ok(())
    }

    fn open_file(&mut self) -> Result<(), ArrowError> {
        if !self.file.0.is_open() {
            let origin = &self.live.0;
            let bytes = DiskFileReaderWriter::scratch_bytes(origin.storage.encryption());
            self.scratch = Some(origin.scratch(bytes, WRITE_SCRATCH)?);
            self.file
                .0
                .init_with_file_name(&origin.storage, "tiforth-")?;
        }
        Ok(())
    }

    fn write_page(&mut self, page: &SpillPage) -> Result<(), ArrowError> {
        write_page(
            &mut self.charge,
            &self.live.0.statement,
            &self.layout,
            page,
            |bytes| self.file.0.write(bytes).map(|_| ()),
        )
    }
}

// A native file write either accepted the complete segment or returned its
// terminal error. In particular, a checksum/cipher error latches Interrupted.
fn write_page(
    charge: &mut Charge,
    statement: &crate::StatementMemory,
    layout: &RunLayout,
    page: &SpillPage,
    mut write: impl FnMut(&[u8]) -> io::Result<()>,
) -> Result<(), ArrowError> {
    page::write(
        &mut |bytes| {
            charge.consume(bytes.len(), statement)?;
            write(bytes)
        },
        layout,
        page,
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

impl NativeSpill {
    #[cfg_attr(debug_assertions, track_caller)]
    fn open(&self, layout: RunLayout, buffer: bool) -> SpillFuture<Box<dyn SpillWriter>> {
        let live = Live::new(self.0.clone());
        submit(move || {
            live.0.check()?;
            page::validate(&layout.schema)?;
            let charge = Charge::new(&live.0);
            let writer = Writer {
                file: UnsealedFile::default(),
                scratch: None,
                buffer: if buffer {
                    buffered::open_writer(&live.0)?
                } else {
                    None
                },
                charge,
                live,
                layout,
            };
            Ok(Box::new(Dispose::new(writer)) as Box<dyn SpillWriter>)
        })
    }
}

impl SpillService for NativeSpill {
    fn open_run(&self, layout: RunLayout) -> SpillFuture<Box<dyn SpillWriter>> {
        self.open(layout, false)
    }

    fn open_buffered_run(&self, layout: RunLayout) -> SpillFuture<Box<dyn SpillWriter>> {
        self.open(layout, true)
    }
}

impl SpillWriter for Dispose<Writer> {
    fn append(self: Box<Self>, page: SpillPage) -> SpillFuture<Box<dyn SpillWriter>> {
        if self.get().buffer.is_some() {
            return buffered::append(self, page);
        }
        submit(move || {
            let mut writer = self.take();
            writer.check_page(&page)?;
            writer.open_file()?;
            writer.write_page(&page)?;
            drop(page);
            writer.live.0.writes.fetch_add(1, Relaxed);
            writer.live.0.check()?;
            Ok(Box::new(Dispose::new(writer)) as Box<dyn SpillWriter>)
        })
    }

    fn append_pages(
        self: Box<Self>,
        page: SpillPage,
        ends: Vec<usize>,
    ) -> SpillFuture<Box<dyn SpillWriter>> {
        if self.get().buffer.is_some() && ends.len() > 1 {
            return buffered::append_pages(self, page, ends);
        }
        submit_pages(self, page, ends)
    }

    fn seal(self: Box<Self>) -> SpillFuture<Arc<dyn SpillRun>> {
        submit(move || {
            let mut writer = self.take();
            writer.live.0.check()?;
            buffered::flush(&mut writer)?;
            let framed = writer.buffer.take().is_some();
            let len = usize::try_from(writer.file.0.off_write())
                .map_err(|_| ArrowError::ComputeError("native spill file size overflow".into()))?;
            let id = sealed_run_id()?;
            let file = if writer.file.0.is_open() {
                Some(std::mem::take(&mut writer.file.0).seal()?)
            } else {
                None
            };
            let Writer {
                scratch,
                charge,
                live,
                layout,
                ..
            } = writer;
            drop(scratch);
            let sealed = Sealed {
                id,
                file,
                _charge: charge,
                live,
                layout,
                len,
                framed,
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

/// Append the pages one after the other.
fn submit_pages(
    writer: Box<dyn SpillWriter>,
    page: SpillPage,
    ends: Vec<usize>,
) -> SpillFuture<Box<dyn SpillWriter>> {
    Box::pin(async move {
        let (mut writer, mut start) = (writer, 0);
        for end in ends {
            let rows = page.batch.slice(start, end - start);
            writer = writer.append(rows.into()).await?;
            start = end;
        }
        Ok(writer)
    })
}

fn sealed_run_id() -> Result<NonZeroU64, ArrowError> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let id = NEXT
        .try_update(Relaxed, Relaxed, |id| id.checked_add(1))
        .map_err(|_| ArrowError::ComputeError("native spill run ID exhausted".into()))?;
    Ok(NonZeroU64::new(id).expect("the spill run ID starts at one"))
}

struct Sealed {
    id: NonZeroU64,
    file: Option<SealedDiskFile>,
    _charge: Charge,
    live: Live,
    layout: RunLayout,
    len: usize,
    framed: bool,
}

impl SpillRun for Dispose<Sealed> {
    fn open_reader(self: Arc<Self>, memory: HostMemory) -> SpillFuture<Box<dyn SpillReader>> {
        self.open_reader_at(memory, 0, None)
    }

    fn open_reader_at(
        self: Arc<Self>,
        memory: HostMemory,
        section: u64,
        position: Option<SpillPosition>,
    ) -> SpillFuture<Box<dyn SpillReader>> {
        submit(move || {
            let run = self.get();
            run.live.0.check()?;
            let offset = match position {
                None => 0,
                Some(SpillPosition(id, token_section, offset))
                    if id == run.id && token_section == section && offset <= run.len as u64 =>
                {
                    offset as usize
                }
                Some(_) => {
                    return Err(ArrowError::InvalidArgumentError(
                        "invalid native spill position for this run and section".into(),
                    ));
                }
            };
            Ok(Box::new(Reader {
                run: self,
                memory,
                section,
                offset,
                window: None,
                retained: None,
            }) as Box<dyn SpillReader>)
        })
    }
}

struct Reader {
    run: Arc<Dispose<Sealed>>,
    memory: HostMemory,
    section: u64,
    offset: usize,
    window: Option<buffered::ReadWindow>,
    retained: Option<Dispose<handles::RetainedHandle>>,
}

impl Reader {
    fn open_disk_reader(&self) -> io::Result<SealedDiskReader<'_>> {
        let file = self
            .run
            .get()
            .file
            .as_ref()
            .expect("nonempty run owns a sealed file");
        match &self.retained {
            Some(handle) => Ok(file.reader_from_handle(&handle.get().file)),
            None => file.open_reader(),
        }
    }

    fn keep_fallback_handle(&mut self, file: Option<File>) {
        if self.offset < self.run.get().len {
            if let Some(file) = file {
                self.retained = handles::retain(file, &self.run).map(Dispose::new);
            }
        }
    }
}

impl SpillReader for Reader {
    fn position(&self) -> Option<SpillPosition> {
        Some(SpillPosition(
            self.run.get().id,
            self.section,
            self.offset as u64,
        ))
    }

    fn join_next(&mut self, pages: &mut page::Pages) -> Result<page::Joined, ArrowError> {
        if self.run.get().framed {
            return buffered::join_next(self, pages);
        }
        Ok(page::Joined::No)
    }

    fn read_next(mut self: Box<Self>) -> SpillFuture<SpillRead> {
        if self.run.get().framed {
            return buffered::read_next(self);
        }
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
                file: self.open_disk_reader()?,
                len: run.len,
                offset: self.offset,
            };
            let page = page::read(&mut input, &run.layout, &self.memory)?;
            run.live.0.reads.fetch_add(1, Relaxed);
            run.live.0.check()?;
            let offset = input.offset;
            let handle = input.file.into_opened_handle();
            self.offset = offset;
            self.keep_fallback_handle(handle);
            Ok(SpillRead::Page { page, reader: self })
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
