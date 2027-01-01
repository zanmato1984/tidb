//! The rows of a run of several tasks, written in TiDB's form by the tasks
//! (#refine:#346). The run's one writer otherwise writes every row, so the
//! tasks of a join with wide rows wait for it. Native workers fill the chunks
//! they hand up as well: as theirs, a chunk takes the rows of page after page
//! until it is full. It is the writer's all the same from its first row on, which
//! takes it as it is when it needs it (`Outlet::reopen`): no task holds rows back.

use super::*;
use crate::driver::physical_builder::tiforth_host_rows::append_column;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;
use tiforth_types::HostPage;

/// What the writer has to spend on a chunk for the tasks to write it instead.
/// Handing a chunk from thread to thread takes about 14 us (macOS arm64;
/// `tiforth_overlap.rs`), and each written one is memory that waits. A chunk
/// of 1,024 rows takes about 1 us with two integers and 30 us with ten columns,
/// 295 bytes a row. For another machine, that is what to measure.
const PAYS: Duration = Duration::from_micros(20);

/// How many chunks in a row have to cost that much while others wait: the
/// clock of one also counts what else the machine does.
const CHUNKS: usize = 2;

/// Whether `rows`, of a chunk of `max_chunk_size` rows or fewer, are better copied
/// at once than kept as rows of their input's chunks: a page of few rows holds as
/// many of those as a full one.
pub(in crate::driver::physical_builder) fn few_rows(rows: usize, max_chunk_size: usize) -> bool {
    2 * rows < max_chunk_size
}

/// What a sink task hands to the writer: a page, its rows as the task wrote
/// them, or a page without the columns that the join's inputs keep.
#[derive(Clone)]
pub(super) enum Delivery {
    Page(Page),
    Written(Arc<Written>),
    Kept(Arc<KeptPage>),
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
            Self::Kept(kept) => kept.page.num_rows(),
        }
    }

    /// What it keeps from the statement while it waits for the writer: whole
    /// blocks, also of a slice, and those of other pages its strings point
    /// into.
    pub(super) fn bytes(&self) -> usize {
        match self {
            Self::Page(page) => page.get_array_memory_size(),
            Self::Written(written) => usize::try_from(written.charged).unwrap_or(0),
            // With all the chunks that have its rows.
            Self::Kept(kept) => {
                let sources = kept.host.sources().iter();
                let chunks: usize = sources.map(|rows| rows.chunks().bytes()).sum();
                kept.page.get_array_memory_size() + chunks
            }
        }
    }

    pub(super) fn is_written(&self) -> bool {
        matches!(self, Self::Written(_))
    }

    /// Whether its rows could not be written: the Next that takes it fails.
    pub(super) fn has_failed(&self) -> bool {
        matches!(self, Self::Written(written) if written.failed.is_some())
    }

    /// The page of a run without a [`LaneWriter`].
    pub(super) fn into_page(self) -> Page {
        match self {
            Self::Page(page) => page,
            Self::Written(_) | Self::Kept(_) => {
                unreachable!("only a run with a lane writer writes its rows")
            }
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
    /// Of a join whose inputs keep columns. Its tasks write from the start.
    kept: Option<KeptWriter>,
    /// Empty chunks for the next rows, charged.
    spare: Mutex<Vec<(Chunk, i64)>>,
    /// Tests: no chunk takes rows of a second page ([`page_by_page`]).
    #[cfg(test)]
    page_by_page: bool,
}

/// What the pages of a join do not have, because its inputs keep it in their
/// chunks (`PlannedJoin::kept`).
#[derive(Clone)]
pub(in crate::driver::physical_builder) struct KeptOutput {
    /// For each source of the pages' host rows the output and the input column of
    /// what it has.
    pub(in crate::driver::physical_builder) sources: Vec<Vec<(usize, usize)>>,
    /// The outputs that the pages have.
    pub(in crate::driver::physical_builder) read: Vec<usize>,
}

/// How the rows of such a join are written: the kept columns, those of each source
/// in turn, and then the page's go to the first columns of a chunk, whose columns
/// change places for that.
struct KeptWriter {
    /// The exchanges that bring the output's columns into that order.
    swaps: Vec<(usize, usize)>,
    /// Their types then.
    types: Vec<FieldType>,
    /// The input columns of each source.
    sources: Vec<Vec<usize>>,
    /// Of the page.
    schema: SchemaRef,
    computed: Vec<bool>,
}

#[cfg(test)]
thread_local! {
    /// How often this thread took rows of joins that keep columns: written by
    /// their tasks, and as pages.
    pub(in crate::driver::physical_builder) static HANDED_UP: std::cell::Cell<[usize; 2]> =
        const { std::cell::Cell::new([0; 2]) };
}

/// How often a task wrote rows behind those of an earlier page, in all tests.
#[cfg(test)]
pub(in crate::driver::physical_builder) static REOPENED: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    static PAGE_BY_PAGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `test`, on whose thread the tasks of joins write each page to chunks of its
/// own. How many pages share a chunk, and so how many Nexts take the rows, otherwise
/// depends on when the writer takes it.
#[cfg(test)]
pub(in crate::driver::physical_builder) fn page_by_page<T>(test: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            PAGE_BY_PAGE.set(self.0);
        }
    }
    let _restore = Restore(PAGE_BY_PAGE.replace(true));
    test()
}

/// A page and the rows of the inputs' chunks that belong to it. Of a statement
/// without memory to spare: the writer copies them straight into its chunk.
pub(super) struct KeptPage {
    page: Page,
    host: HostPage,
    writer: Arc<LaneWriter>,
}

impl KeptPage {
    /// Its rows `rows` go to the end of `req`.
    pub(super) fn hand_up(&self, rows: Range<usize>, req: &mut Chunk) -> Result<(), ExecError> {
        #[cfg(test)]
        HANDED_UP.set([HANDED_UP.get()[0], HANDED_UP.get()[1] + 1]);
        let kept = self
            .writer
            .kept
            .as_ref()
            .expect("a join that keeps columns");
        self.writer
            .write_kept(kept, &self.page, rows, &self.host, req)
    }
}

/// Rows of one page or several as a task wrote them.
pub(super) struct Written {
    chunk: Mutex<Chunk>,
    /// Why they could not be written, which fails the Next that takes them.
    failed: Option<ExecError>,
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
            on: AtomicBool::new(cfg!(test) || !crate::r390::on(crate::r390::Rule::Writer)),
            dear: AtomicUsize::default(),
            kept: None,
            spare: Mutex::default(),
            #[cfg(test)]
            page_by_page: PAGE_BY_PAGE.get(),
        }
    }

    /// For a join whose inputs keep what `kept` says.
    pub(in crate::driver::physical_builder) fn keeping(mut self, kept: &KeptOutput) -> Self {
        let KeptOutput { sources, read } = kept;
        let outputs = sources.iter().flatten().map(|(output, _)| *output);
        let order: Vec<usize> = outputs.chain(read.iter().copied()).collect();
        let mut now: Vec<usize> = (0..order.len()).collect();
        let mut swaps = Vec::new();
        for (at, output) in order.iter().enumerate() {
            let from = now.iter().position(|now| now == output).expect("an output");
            if from != at {
                now.swap(at, from);
                swaps.push((at, from));
            }
        }
        self.kept = Some(KeptWriter {
            types: order.iter().map(|&at| self.types[at].clone()).collect(),
            swaps,
            sources: (sources.iter())
                .map(|columns| columns.iter().map(|(_, slot)| *slot).collect())
                .collect(),
            schema: Arc::new(self.schema.project(read).expect("outputs")),
            computed: read.iter().map(|&at| self.computed[at]).collect(),
        });
        self.on = AtomicBool::new(true);
        self
    }

    /// `page` as it is, for the writer to write, unless its rows are better
    /// written now ([`few_rows`]).
    pub(super) fn unwritten(self: &Arc<Self>, page: &Page, host: &HostPage) -> Option<Delivery> {
        if self.kept.is_none() {
            return Some(Delivery::Page(page.clone()));
        }
        (!few_rows(page.num_rows(), self.max_chunk_size)).then(|| {
            Delivery::Kept(Arc::new(KeptPage {
                page: page.clone(),
                host: host.clone(),
                writer: self.clone(),
            }))
        })
    }

    /// The rows `rows` of `page`, and those of `host` that belong to them, to the
    /// end of `chunk`.
    fn write_kept(
        &self,
        kept: &KeptWriter,
        page: &RecordBatch,
        rows: Range<usize>,
        host: &HostPage,
        chunk: &mut Chunk,
    ) -> Result<(), ExecError> {
        // The host checks for its rows where it receives a page (`Batch`).
        let complete = host.sources().len() == kept.sources.len()
            && (host.sources().iter()).all(|source| source.len() == page.num_rows());
        if !complete {
            return Err(ExecError::internal(
                "a TiForth join gave a page without the rows of its kept columns",
            ));
        }
        let swap = |chunk: &mut Chunk, (at, from): (usize, usize)| {
            chunk.swap_column(at, from).map_err(ExecError::internal)
        };
        for &pair in &kept.swaps {
            swap(chunk, pair)?;
        }
        let host = host.slice(rows.start, rows.len());
        let mut to = 0;
        for (source, columns) in host.sources().iter().zip(&kept.sources) {
            for &column in columns {
                append_column(source, column, chunk, to);
                to += 1;
            }
        }
        let written = write_page(
            page,
            rows,
            PageOutput::passed(&kept.schema, &kept.computed).after(to),
            &kept.types,
            chunk,
            &self.check,
            &self.boundary,
        );
        // Also after an error: the chunk is used again.
        for &pair in kept.swaps.iter().rev() {
            swap(chunk, pair)?;
        }
        written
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

    /// `rows` in runs of one chunk.
    pub(super) fn chunks(&self, rows: Range<usize>) -> impl Iterator<Item = Range<usize>> {
        let chunk = self.max_chunk_size;
        (rows.clone().step_by(chunk)).map(move |first| first..rows.end.min(first + chunk))
    }

    /// The rows `rows` of `page`, whose columns that the inputs kept are in
    /// `host`, written to a chunk of their own. If that fails, the statement fails
    /// only once the writer takes these rows, after those before them.
    pub(super) fn write(
        self: &Arc<Self>,
        page: &RecordBatch,
        rows: Range<usize>,
        host: &HostPage,
    ) -> Delivery {
        let (chunk, charged) = lock(&self.spare).pop().unwrap_or_else(|| {
            let chunk = Chunk::new(&self.types, rows.len(), self.max_chunk_size);
            (chunk, 0)
        });
        let mut written = Written {
            chunk: Mutex::new(chunk),
            failed: None,
            rows: 0,
            charged,
            writer: self.clone(),
        };
        let count = rows.len();
        if let Err(error) = written.append(page, rows, host) {
            (written.failed, written.rows) = (Some(error), count);
        }
        Delivery::Written(Arc::new(written))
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
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    /// How many rows more it takes.
    pub(super) fn room(&self) -> usize {
        match &self.failed {
            Some(_) => 0,
            #[cfg(test)]
            None if self.writer.page_by_page => 0,
            None => self.writer.max_chunk_size - self.rows,
        }
    }

    /// The rows `rows` of `page`, as [`LaneWriter::write`], behind its own. If that
    /// fails it keeps those it had.
    pub(super) fn append(
        &mut self,
        page: &RecordBatch,
        rows: Range<usize>,
        host: &HostPage,
    ) -> Result<(), ExecError> {
        let chunk = (self.chunk.get_mut()).unwrap_or_else(std::sync::PoisonError::into_inner);
        let (writer, count) = (&self.writer, rows.len());
        let written = match &writer.kept {
            Some(kept) => writer.write_kept(kept, page, rows, host, chunk),
            None => write_page(
                page,
                rows,
                PageOutput::passed(&writer.schema, &writer.computed),
                &writer.types,
                chunk,
                &writer.check,
                &writer.boundary,
            ),
        };
        match written {
            Ok(()) => self.rows += count,
            Err(_) => chunk.truncate_to(self.rows),
        }
        let held = std::mem::replace(&mut self.charged, chunk.memory_usage());
        writer.tracker.consume(self.charged - held);
        written
    }

    /// Its rows `rows` go to `req`: all of them into an empty one by its
    /// columns, as the chunks of native workers.
    pub(super) fn hand_up(&self, rows: Range<usize>, req: &mut Chunk) -> Result<(), ExecError> {
        #[cfg(test)]
        if self.writer.kept.is_some() {
            HANDED_UP.set([HANDED_UP.get()[0] + 1, HANDED_UP.get()[1]]);
        }
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        let mut chunk = lock(&self.chunk);
        if req.num_rows() == 0 && rows == (0..self.rows) {
            req.swap_columns(&mut chunk);
        } else {
            req.append_range_from(&chunk, rows.start, rows.end);
        }
        Ok(())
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
