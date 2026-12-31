//! The rows of a run of several tasks, written in TiDB's form by the tasks
//! (#refine:#346). The run's one writer otherwise writes every row, so the
//! tasks of a join with wide rows wait for it. Native workers fill the chunks
//! they hand up as well.

use super::*;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

/// What the writer has to spend on a chunk for the tasks to write it instead.
/// Handing a chunk from thread to thread takes about 14 us (macOS arm64;
/// `tiforth_overlap.rs`), and each written one is memory that waits. A chunk
/// of 1,024 rows takes about 1 us with two integers and 30 us with ten columns,
/// 295 bytes a row. For another machine, that is what to measure.
const PAYS: Duration = Duration::from_micros(20);

/// How many chunks in a row have to cost that much while others wait: the
/// clock of one also counts what else the machine does.
const CHUNKS: usize = 2;

/// What a sink task hands to the writer: a page, or its rows as the task
/// wrote them.
#[derive(Clone)]
pub(super) enum Delivery {
    Page(Page),
    Written(Arc<Written>),
}

impl From<Page> for Delivery {
    fn from(page: Page) -> Self {
        Self::Page(page)
    }
}

impl Delivery {
    pub(super) fn num_rows(&self) -> usize {
        match self {
            Self::Page(page) => page.num_rows(),
            Self::Written(written) => written.rows,
        }
    }

    /// What it keeps from the statement while it waits for the writer: whole
    /// blocks, also of a slice, and those of other pages its strings point
    /// into.
    pub(super) fn bytes(&self) -> usize {
        match self {
            Self::Page(page) => page.get_array_memory_size(),
            Self::Written(written) => usize::try_from(written.charged).unwrap_or(0),
        }
    }

    pub(super) fn is_written(&self) -> bool {
        matches!(self, Self::Written(_))
    }

    /// The page of a run without a [`LaneWriter`].
    pub(super) fn into_page(self) -> Page {
        match self {
            Self::Page(page) => page,
            Self::Written(_) => unreachable!("only a run with a lane writer writes its rows"),
        }
    }
}

/// Of a run whose tasks may write their rows. They hand over pages until the
/// writer finds that it falls behind.
pub(in crate::driver::physical_builder) struct LaneWriter {
    schema: SchemaRef,
    computed: Vec<bool>,
    types: Vec<FieldType>,
    max_chunk_size: usize,
    check: OutputCheck,
    boundary: Arc<Boundary>,
    /// The statement's: what the chunks hold is charged to it.
    tracker: Arc<tidb_memory::Tracker>,
    /// The tasks write from now on.
    on: AtomicBool,
    /// How many chunks in a row the writer wrote that cost `PAYS` while others
    /// waited. Only the writer counts.
    dear: AtomicUsize,
    /// Empty chunks for the next rows, charged.
    spare: Mutex<Vec<(Chunk, i64)>>,
}

/// Rows of one page as a task wrote them.
pub(super) struct Written {
    chunk: Mutex<Chunk>,
    rows: usize,
    charged: i64,
    writer: Arc<LaneWriter>,
}

impl LaneWriter {
    /// For a segment whose columns are `computed` or handed on.
    pub(in crate::driver::physical_builder) fn new(
        (schema, computed): (&SchemaRef, &[bool]),
        types: &[FieldType],
        max_chunk_size: usize,
        boundary: &Arc<Boundary>,
        statement: &crate::StatementMemory,
    ) -> Self {
        Self {
            schema: schema.clone(),
            computed: computed.to_vec(),
            types: types.to_vec(),
            max_chunk_size: max_chunk_size.max(1),
            check: OutputCheck::default(),
            boundary: boundary.clone(),
            tracker: statement.stmt_tracker().clone(),
            // The times of a test say nothing: there the tasks write at once.
            on: AtomicBool::new(cfg!(test)),
            dear: AtomicUsize::default(),
            spare: Mutex::default(),
        }
    }

    /// Tests: the tasks hand over pages until it pays, as in a product.
    #[cfg(test)]
    pub(super) fn once_it_pays(self) -> Self {
        self.on.store(false, Ordering::Relaxed);
        self
    }

    /// Whether the tasks write their rows.
    pub(super) fn is_on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    /// The writer wrote a chunk of the tasks' pages: in so long, if its rows
    /// waited for the writer.
    pub(super) fn wrote(&self, took: Option<Duration>) {
        let dear = match took.is_some_and(|took| took >= PAYS) {
            true => self.dear.load(Ordering::Relaxed) + 1,
            false => 0,
        };
        self.dear.store(dear, Ordering::Relaxed);
        if dear >= CHUNKS {
            self.on.store(true, Ordering::Relaxed);
        }
    }

    /// The rows of `page` in runs of one chunk.
    pub(super) fn chunks(&self, page: &RecordBatch) -> impl Iterator<Item = Range<usize>> {
        let (rows, chunk) = (page.num_rows(), self.max_chunk_size);
        (0..rows)
            .step_by(chunk)
            .map(move |first| first..rows.min(first + chunk))
    }

    /// The rows `rows` of `page`, written. If that fails, as a page: the
    /// statement fails only once the writer takes these rows, after those
    /// before them, and it then finds the error itself.
    pub(super) fn write(self: &Arc<Self>, page: &RecordBatch, rows: Range<usize>) -> Delivery {
        let (mut chunk, held) = lock(&self.spare).pop().unwrap_or_else(|| {
            let chunk = Chunk::new(&self.types, rows.len(), self.max_chunk_size);
            (chunk, 0)
        });
        let written = write_page(
            page,
            rows.clone(),
            PageOutput::passed(&self.schema, &self.computed),
            &self.types,
            &mut chunk,
            &self.check,
            &self.boundary,
        );
        let charged = chunk.memory_usage();
        self.tracker.consume(charged - held);
        let written_rows = Written {
            chunk: Mutex::new(chunk),
            rows: rows.len(),
            charged,
            writer: self.clone(),
        };
        match written {
            Ok(()) => Delivery::Written(Arc::new(written_rows)),
            Err(_) => Delivery::Page(Arc::new(page.slice(rows.start, rows.len()))),
        }
    }

    /// Gives the spare chunks back: the statement has no memory to spare, or
    /// its run has ended.
    pub(super) fn release_spare(&self) {
        let spare = std::mem::take(&mut *lock(&self.spare));
        self.tracker
            .consume(-spare.iter().map(|(_, held)| held).sum::<i64>());
    }
}

impl Drop for LaneWriter {
    fn drop(&mut self) {
        self.release_spare();
    }
}

impl Written {
    /// Its rows `rows` go to `req`: all of them into an empty one by its
    /// columns, as the chunks of native workers.
    pub(super) fn hand_up(&self, rows: Range<usize>, req: &mut Chunk) {
        let mut chunk = lock(&self.chunk);
        if req.num_rows() == 0 && rows == (0..self.rows) {
            req.swap_columns(&mut chunk);
        } else {
            req.append_range_from(&chunk, rows.start, rows.end);
        }
    }
}

impl Drop for Written {
    fn drop(&mut self) {
        let chunk = self.chunk.get_mut();
        let mut chunk = std::mem::take(chunk.unwrap_or_else(std::sync::PoisonError::into_inner));
        chunk.reset();
        // Of the columns that `hand_up` got for its own.
        let held = chunk.memory_usage();
        self.writer.tracker.consume(held - self.charged);
        lock(&self.writer.spare).push((chunk, held));
    }
}
