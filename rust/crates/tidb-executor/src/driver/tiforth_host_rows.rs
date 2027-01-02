//! Native chunks as the host rows of a TiForth fragment.
//!
//! A fragment that computes on some of its input's columns reads only those
//! as Arrow arrays. The others stay in the native chunks they came in, and
//! each page of the fragment names their rows (`tiforth_types::HostRows`).
//! At its end the rows are copied straight into the caller's chunk, whatever
//! their columns' types are.

use super::tiforth_sql_projection::tiforth_sql_push::has_spare_memory;
use super::*;
use arrow_schema::ArrowError;
use std::io::{self, Read};
use tidb_chunk::row::Row;
use tidb_goruntime::sync::Mutex;
use tidb_memory::Tracker;
use tidb_tiforth_statement::{retain_bytes_on, RetainedBytes};
use tiforth_memory::{MemoryError, SiteId};
use tiforth_types::{HostChunks, HostColumns, HostError, HostRows, RowMap, NO_ROW};

#[cfg(test)]
#[path = "tiforth_host_rows_tests.rs"]
mod tests;

const HELD_CHUNK: SiteId = SiteId::host(0xb993);

/// The columns of the rows one native executor reads, and what their chunks
/// are charged to.
pub(super) struct ChunkColumns {
    fields: Vec<FieldType>,
    statement: crate::StatementMemory,
    tracker: Arc<Tracker>,
    /// An outer join makes rows that have none of these.
    nullable: bool,
    /// The columns that the fragment's pages have. Nothing reads them here: they
    /// are not copied or written with the rows.
    read: Vec<usize>,
    spare: Arc<Mutex<Spare>>,
}

/// Emptied chunks for the reader of [`ChunkColumns::lent`] ones, charged.
#[derive(Default)]
struct Spare {
    chunks: Vec<(Chunk, Option<RetainedBytes>)>,
    /// The reader still reads.
    wanted: bool,
}

fn lock(spare: &Mutex<Spare>) -> tidb_goruntime::sync::MutexGuard<'_, Spare> {
    spare
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A chunk the fragment holds, charged until its last page is gone.
struct HeldChunk {
    chunk: Chunk,
    /// Whether each column has a NULL.
    nulls: Vec<bool>,
    charge: Option<RetainedBytes>,
    /// Where it goes then, if its reader wants it back and this statement has
    /// memory to spare.
    spare: Option<(Arc<Mutex<Spare>>, crate::StatementMemory)>,
}

impl Drop for HeldChunk {
    fn drop(&mut self) {
        if let Some((spare, statement)) = &self.spare {
            let room = has_spare_memory(statement);
            let mut spare = lock(spare);
            if !room {
                spare.chunks.clear();
            } else if spare.wanted {
                let mut chunk = std::mem::take(&mut self.chunk);
                chunk.reset();
                spare.chunks.push((chunk, self.charge.take()));
            }
        }
    }
}

/// What a `HostChunks` of this host holds.
type HeldChunks = Vec<Arc<HeldChunk>>;

fn held(chunks: &HostChunks) -> &[Arc<HeldChunk>] {
    chunks.data::<HeldChunks>().map_or(&[], Vec::as_slice)
}

/// Each row that `rows` names. Only the last operator of a fragment makes rows
/// that have none of the host's ([`append_column`]), and nothing copies those
/// here.
fn picked(rows: &HostRows) -> Vec<Row<'_>> {
    let chunks = held(rows.chunks());
    let row = |chunk: u32, row: u32| chunks[chunk as usize].chunk.get_row(row as usize);
    match rows.map() {
        RowMap::Runs(runs) => runs
            .iter()
            .flat_map(|run| {
                let chunk = run.chunk.expect("a row of the host");
                (run.first..run.first + run.count).map(move |at| row(chunk, at))
            })
            .collect(),
        RowMap::Indexed {
            chunk: None,
            row: at,
        } => at.iter().map(|&at| row(0, at)).collect(),
        RowMap::Indexed {
            chunk: Some(chunk),
            row: at,
        } => (chunk.iter().zip(at.iter()))
            .map(|(&chunk, &at)| row(chunk, at))
            .collect(),
    }
}

/// Copies the rows that `rows` names to the end of `output`: all their
/// columns, or `columns` of them.
pub(super) fn append_rows(rows: &HostRows, columns: Option<&[usize]>, output: &mut Chunk) {
    output.append_rows_by_col_idxs(&picked(rows), columns);
}

/// Copies column `column` of the rows that `rows` names, whose chunks have no
/// selection, to the end of column `to` of `output`: NULL for a row that has none
/// of the host's.
pub(super) fn append_column(rows: &HostRows, column: usize, output: &mut Chunk, to: usize) {
    let chunks = held(rows.chunks());
    debug_assert!(chunks.iter().all(|held| held.chunk.sel().is_none()));
    let (chunk, at) = match rows.map() {
        RowMap::Runs(runs) => {
            for run in runs.iter() {
                let (first, count) = (run.first as usize, run.count as usize);
                let Some(chunk) = run.chunk else {
                    (0..count).for_each(|_| output.append_null(to));
                    continue;
                };
                let chunk = &chunks[chunk as usize].chunk;
                output.append_column_range_from(to, chunk, column, first, first + count);
            }
            return;
        }
        RowMap::Indexed { chunk, row } => (chunk.as_deref(), &row[..]),
    };
    if chunks.is_empty() {
        // An empty build: no row has one of the host's.
        at.iter().for_each(|_| output.append_null(to));
        return;
    }
    if at.is_empty() {
        return;
    }
    let columns: Vec<_> = (chunks.iter())
        .map(|held| held.chunk.column(column))
        .collect();
    let cells: Vec<_> = columns.iter().map(|column| column.raw_cells()).collect();
    let nullable = rows.columns().nullable();
    let nulls = nullable || chunks.iter().any(|held| held.nulls[column]);
    let place = |index: usize| {
        let chunk = chunk.map_or(0, |chunk| chunk[index] as usize);
        (chunk, at[index])
    };
    let valid = |index: usize| {
        let (chunk, row) = place(index);
        !nulls || (row != NO_ROW && !cells[chunk].is_null(row as usize))
    };
    // Of a NULL what its chunk has there, and nothing without a row.
    let cell = |index: usize| match place(index) {
        (_, NO_ROW) if nullable => &[][..],
        (chunk, row) => cells[chunk].get(row as usize),
    };
    let mut output = output.column_mut(to);
    if !columns[0].is_fixed() {
        let bytes = (0..at.len()).map(|index| cell(index).len()).sum();
        output.reserve(0, bytes, 0);
        output.append_raw_cells((0..at.len()).map(|index| (valid(index), cell(index))));
        return;
    }
    let bitmap = nulls.then(|| {
        let mut bits = vec![0u8; at.len().div_ceil(8)];
        for index in 0..at.len() {
            bits[index / 8] |= u8::from(valid(index)) << (index % 8);
        }
        bits
    });
    let width = usize::try_from(columns[0].type_size()).expect("a fixed width");
    output.append_fixed_cells(
        at.len(),
        bitmap.as_ref().map(|bits| (&bits[..], 0)),
        |out| {
            /// Cells of one width, which the compiler knows.
            fn fill<'a, const N: usize>(out: &mut [u8], cell: impl Fn(usize) -> &'a [u8]) {
                for (index, out) in out.chunks_exact_mut(N).enumerate() {
                    match cell(index).first_chunk::<N>() {
                        Some(cell) => out.copy_from_slice(cell),
                        None => out.fill(0),
                    }
                }
            }
            match width {
                4 => fill::<4>(out, cell),
                8 => fill::<8>(out, cell),
                40 => fill::<40>(out, cell),
                _ => unreachable!("a chunk has cells of 4, 8 or 40 bytes"),
            }
        },
    );
}

/// Copies the rows that `rows` names to the end of the first columns of
/// `output`. A Window hands up its input in runs, each copied whole.
pub(super) fn append_runs(rows: &HostRows, output: &mut Chunk) {
    let chunks = held(rows.chunks());
    match rows.map() {
        RowMap::Runs(runs) => {
            for run in runs.iter() {
                let chunk = run.chunk.expect("a row of the host");
                let (first, count) = (run.first as usize, run.count as usize);
                let chunk = &chunks[chunk as usize].chunk;
                for column in 0..chunk.num_cols() {
                    output.append_column_range_from(column, chunk, column, first, first + count);
                }
            }
        }
        RowMap::Indexed { .. } => {
            let width = chunks.first().map_or(0, |held| held.chunk.num_cols());
            let columns: Vec<usize> = (0..width).collect();
            append_rows(rows, Some(&columns), output);
        }
    }
}

impl ChunkColumns {
    /// `tracker`: the native executor's, attached to the statement's.
    pub(super) fn new(
        fields: Vec<FieldType>,
        statement: &crate::StatementMemory,
        tracker: Arc<Tracker>,
    ) -> Arc<Self> {
        Self::of_join(fields, statement, tracker, false, Vec::new())
    }

    /// [`Self::new`] of a join's input. Its columns are NULL in the rows that an
    /// outer join adds if they are `nullable`. The join's pages have `read`.
    pub(super) fn of_join(
        fields: Vec<FieldType>,
        statement: &crate::StatementMemory,
        tracker: Arc<Tracker>,
        nullable: bool,
        read: Vec<usize>,
    ) -> Arc<Self> {
        Arc::new(Self {
            fields,
            statement: statement.clone(),
            tracker,
            nullable,
            read,
            spare: Arc::default(),
        })
    }

    /// The columns that the pages do not have.
    fn unread(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.fields.len()).filter(|column| !self.read.contains(column))
    }

    /// `chunk` without the columns that the pages have. In their places are others
    /// of its own: a chunk has as many rows as its first column.
    fn without_read(&self, mut chunk: Chunk) -> Chunk {
        for &column in &self.read {
            let kept = self.unread().next().expect("a column to keep");
            chunk.make_ref(kept, column);
        }
        chunk
    }

    /// A chunk to read into, if one that was [`lent`](Self::lent) came back.
    pub(super) fn returned(&self) -> Option<Chunk> {
        lock(&self.spare).chunks.pop().map(|(chunk, _)| chunk)
    }

    /// Nobody reads any more: the chunks that came back, and those that still
    /// do, go back to the statement.
    pub(super) fn end_lending(&self) {
        *lock(&self.spare) = Spare::default();
    }

    /// [`Self::page`] of a chunk that comes back once no page names its rows.
    pub(super) fn lent(self: &Arc<Self>, chunk: Chunk) -> Result<HostRows, HostError> {
        lock(&self.spare).wanted = true;
        let spare = (self.spare.clone(), self.statement.clone());
        let chunk = self.held(chunk, Some(spare))?;
        Ok(HostRows::whole(self.clone(), chunk))
    }

    /// Every row of `chunk`, which the fragment takes over, as a page's host
    /// rows.
    pub(super) fn page(self: &Arc<Self>, chunk: Chunk) -> Result<HostRows, HostError> {
        let chunk = self.without_read(chunk);
        Ok(HostRows::whole(self.clone(), self.hold(chunk)?))
    }

    /// `chunk`, charged as the native executor charges a chunk it keeps.
    fn hold(&self, chunk: Chunk) -> Result<HostChunks, HostError> {
        self.held(chunk, None)
    }

    fn held(
        &self,
        chunk: Chunk,
        spare: Option<(Arc<Mutex<Spare>>, crate::StatementMemory)>,
    ) -> Result<HostChunks, HostError> {
        let nulls = (0..chunk.num_cols()).map(|at| chunk.column(at).null_count() > 0);
        let nulls = nulls.collect();
        let rows = u32::try_from(chunk.num_rows()).map_err(io::Error::other)?;
        let bytes = match spare {
            Some(_) => chunk.memory_usage(),
            None => (self.unread())
                .map(|column| chunk.column(column).memory_usage())
                .sum(),
        };
        let bytes = usize::try_from(bytes).map_err(io::Error::other)?;
        let charge = retain_bytes_on(&self.statement, self.tracker.clone(), bytes, HELD_CHUNK)
            .map_err(|error| match error {
                MemoryError::Denied => HostError::Denied,
                error => HostError::Failed(ArrowError::ExternalError(Box::new(error))),
            })?;
        let chunk = Arc::new(HeldChunk {
            chunk,
            nulls,
            charge: Some(charge),
            spare,
        });
        Ok(HostChunks::one(Arc::new(vec![chunk]), rows, bytes))
    }
}

impl HostColumns for ChunkColumns {
    fn nullable(&self) -> bool {
        self.nullable
    }

    fn list(&self, parts: &[HostChunks]) -> Result<HostChunks, HostError> {
        let list: HeldChunks = parts.iter().flat_map(held).cloned().collect();
        Ok(HostChunks::many(
            Arc::new(list),
            parts.iter().flat_map(HostChunks::rows).copied().collect(),
            parts.iter().map(HostChunks::bytes).sum(),
        ))
    }

    fn gather(&self, rows: &HostRows) -> Result<HostChunks, HostError> {
        let mut chunk = Chunk::new_chunk_with_capacity(&self.fields, rows.len());
        if self.read.is_empty() {
            append_rows(rows, None, &mut chunk);
            return self.hold(chunk);
        }
        for column in self.unread() {
            append_column(rows, column, &mut chunk, column);
        }
        self.hold(self.without_read(chunk))
    }

    // Each column is its NULL bitmap, then its cells: of one width, or a
    // 32-bit length for each and their bytes.
    fn encoded_len(&self, rows: &HostRows) -> Result<usize, HostError> {
        let rows = picked(rows);
        let column = |index: usize| -> usize {
            let width = tidb_chunk::column::get_fixed_len(&self.fields[index]);
            let cells = match usize::try_from(width) {
                Ok(width) => rows.len() * width,
                Err(_) => rows
                    .iter()
                    .map(|row| size_of::<u32>() + row.get_raw_len(index))
                    .sum(),
            };
            rows.len().div_ceil(8) + cells
        };
        Ok(self.unread().map(column).sum())
    }

    fn encode(
        &self,
        rows: &HostRows,
        output: &mut dyn FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), HostError> {
        let rows = picked(rows);
        // One column at a time, so that a cell is not a write of its own.
        let mut bytes = Vec::new();
        for index in self.unread() {
            let field = &self.fields[index];
            bytes.clear();
            bytes.resize(rows.len().div_ceil(8), 0);
            for (at, row) in rows.iter().enumerate() {
                bytes[at / 8] |= u8::from(!row.is_null(index)) << (at % 8);
            }
            if tidb_chunk::column::get_fixed_len(field) < 0 {
                for row in &rows {
                    let len = u32::try_from(row.get_raw_len(index)).map_err(io::Error::other)?;
                    bytes.extend_from_slice(&len.to_ne_bytes());
                }
            }
            for row in &rows {
                bytes.extend_from_slice(&row.get_raw(index));
            }
            output(&bytes)?;
        }
        Ok(())
    }

    fn decode(&self, rows: usize, input: &mut dyn Read) -> Result<HostChunks, HostError> {
        let mut chunk = Chunk::new_chunk_with_capacity(&self.fields, rows);
        let mut valid = vec![0; rows.div_ceil(8)];
        let mut lens = Vec::new();
        for index in self.unread() {
            let field = &self.fields[index];
            input.read_exact(&mut valid)?;
            let mut column = chunk.column_mut(index);
            if tidb_chunk::column::get_fixed_len(field) >= 0 {
                let mut read = Ok(());
                column.append_fixed_cells(rows, Some((&valid, 0)), |cells| {
                    read = input.read_exact(cells);
                });
                read?;
                continue;
            }
            lens.resize(rows * size_of::<u32>(), 0);
            input.read_exact(&mut lens)?;
            let lens = (lens.chunks_exact(size_of::<u32>()))
                .map(|len| u32::from_ne_bytes(len.try_into().expect("four bytes")) as usize);
            let mut cells = vec![0; lens.clone().sum()];
            input.read_exact(&mut cells)?;
            column.reserve(0, cells.len(), 0);
            let (valid, cells, mut end) = (&valid, &cells, 0);
            column.append_raw_cells(lens.enumerate().map(move |(at, len)| {
                let start = end;
                end += len;
                (valid[at / 8] >> (at % 8) & 1 == 1, &cells[start..end])
            }));
        }
        // The rows of a chunk that has columns are theirs; keep the count of
        // the row appends all the same.
        chunk.set_num_virtual_rows(rows);
        self.hold(self.without_read(chunk))
    }
}
