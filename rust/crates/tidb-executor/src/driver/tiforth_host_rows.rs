//! Native chunks as the host rows of a TiForth fragment.
//!
//! A fragment that computes on some of its input's columns reads only those
//! as Arrow arrays. The others stay in the native chunks they came in, and
//! each page of the fragment names their rows (`tiforth_types::HostRows`).
//! At its end the rows are copied straight into the caller's chunk, whatever
//! their columns' types are.

use super::*;
use arrow_schema::ArrowError;
use std::io::{self, Read};
use tidb_chunk::row::Row;
use tidb_memory::Tracker;
use tidb_tiforth_statement::{retain_bytes_on, RetainedBytes};
use tiforth_memory::{MemoryError, SiteId};
use tiforth_types::{HostChunks, HostColumns, HostError, HostRows, RowMap};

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
}

/// A chunk the fragment holds, charged until its last page is gone.
struct HeldChunk {
    chunk: Chunk,
    _charge: RetainedBytes,
}

/// What a `HostChunks` of this host holds.
type HeldChunks = Vec<Arc<HeldChunk>>;

fn held(chunks: &HostChunks) -> &[Arc<HeldChunk>] {
    chunks.data::<HeldChunks>().map_or(&[], Vec::as_slice)
}

/// Each row that `rows` names. No operator over these columns makes a row
/// that has none of the host's (`HostColumns::nullable`).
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
                output.append_partial_range_from(0, chunk, first, first + count);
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
        Arc::new(Self {
            fields,
            statement: statement.clone(),
            tracker,
        })
    }

    /// Every row of `chunk`, which the fragment takes over, as a page's host
    /// rows.
    pub(super) fn page(self: &Arc<Self>, chunk: Chunk) -> Result<HostRows, HostError> {
        Ok(HostRows::whole(self.clone(), self.hold(chunk)?))
    }

    /// `chunk`, charged as the native executor charges a chunk it keeps.
    fn hold(&self, chunk: Chunk) -> Result<HostChunks, HostError> {
        let rows = u32::try_from(chunk.num_rows()).map_err(io::Error::other)?;
        let bytes = usize::try_from(chunk.memory_usage()).map_err(io::Error::other)?;
        let charge = retain_bytes_on(&self.statement, self.tracker.clone(), bytes, HELD_CHUNK)
            .map_err(|error| match error {
                MemoryError::Denied => HostError::Denied,
                error => HostError::Failed(ArrowError::ExternalError(Box::new(error))),
            })?;
        let chunk = Arc::new(HeldChunk {
            chunk,
            _charge: charge,
        });
        Ok(HostChunks::one(Arc::new(vec![chunk]), rows, bytes))
    }
}

impl HostColumns for ChunkColumns {
    fn nullable(&self) -> bool {
        false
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
        append_rows(rows, None, &mut chunk);
        self.hold(chunk)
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
        Ok((0..self.fields.len()).map(column).sum())
    }

    fn encode(
        &self,
        rows: &HostRows,
        output: &mut dyn FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), HostError> {
        let rows = picked(rows);
        // One column at a time, so that a cell is not a write of its own.
        let mut bytes = Vec::new();
        for (index, field) in self.fields.iter().enumerate() {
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
        for (index, field) in self.fields.iter().enumerate() {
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
        self.hold(chunk)
    }
}
