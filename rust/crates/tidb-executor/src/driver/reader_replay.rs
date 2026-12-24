// Copyright 2026 PingCAP, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Test hook (#refine:#155 paired timing): record the chunks every TiKV table
//! reader of a build returns, then hand the same chunks back from memory in
//! later builds, so a timing measures the operators above the reader rather
//! than the in-memory store's scan.
//!
//! A reader is keyed by its physical table ID and its position among the
//! readers of that table in one build. Only builds on the calling thread see
//! the hook; the replay source answers [`Executor::reads_stored_columns`] as
//! the recorded reader did.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use tidb_chunk::chunk::Chunk;
use tidb_datatype::FieldType;
use tidb_driver_error::ExecError;
use tidb_executor_internal_exec::Executor;
use tidb_expr::schema::Schema;

/// The chunks of every reader one recorded build read, by key.
#[derive(Clone, Default)]
pub struct ReaderChunks(HashMap<String, Recorded>);

#[derive(Clone)]
struct Recorded {
    chunks: Arc<Mutex<Vec<Chunk>>>,
    reads_stored_columns: bool,
}

impl ReaderChunks {
    /// The number of readers recorded and the rows they returned.
    pub fn summary(&self) -> (usize, usize) {
        let rows = self
            .0
            .values()
            .map(|r| {
                r.chunks
                    .lock()
                    .unwrap()
                    .iter()
                    .map(Chunk::num_rows)
                    .sum::<usize>()
            })
            .sum();
        (self.0.len(), rows)
    }
}

enum Mode {
    Record(ReaderChunks),
    Replay(ReaderChunks),
}

thread_local! {
    static MODE: RefCell<Option<(Mode, HashMap<i64, usize>)>> = const { RefCell::new(None) };
}

/// Runs `run`, recording what each table reader it builds returns.
pub fn record_readers<T>(run: impl FnOnce() -> T) -> (T, ReaderChunks) {
    MODE.with(|m| *m.borrow_mut() = Some((Mode::Record(ReaderChunks::default()), HashMap::new())));
    let result = run();
    let chunks = MODE.with(|m| match m.borrow_mut().take() {
        Some((Mode::Record(chunks), _)) => chunks,
        _ => unreachable!(),
    });
    (result, chunks)
}

/// Runs `run` with every table reader it builds replaced by the chunks
/// [`record_readers`] recorded for it.
pub fn replay_readers<T>(chunks: &ReaderChunks, run: impl FnOnce() -> T) -> T {
    MODE.with(|m| *m.borrow_mut() = Some((Mode::Replay(chunks.clone()), HashMap::new())));
    let result = run();
    MODE.with(|m| *m.borrow_mut() = None);
    result
}

fn key(table_id: i64, seen: &mut HashMap<i64, usize>) -> String {
    let n = seen.entry(table_id).or_default();
    *n += 1;
    format!("{table_id}#{n}")
}

/// The replay source for this reader, when a replay is active.
pub(super) fn replay(
    table_id: i64,
    template: &dyn Executor,
) -> Option<Result<Box<dyn Executor>, String>> {
    MODE.with(|m| {
        let mut m = m.borrow_mut();
        let (Mode::Replay(chunks), seen) = m.as_mut()? else {
            return None;
        };
        let key = key(table_id, seen);
        Some(match chunks.0.get(&key) {
            Some(recorded) => Ok(Box::new(ReplaySource {
                chunks: recorded.chunks.lock().unwrap().clone(),
                next: 0,
                reads_stored_columns: recorded.reads_stored_columns,
                schema: template.schema().clone(),
                ret_field_types: template.ret_field_types().to_vec(),
                init_cap: template.init_cap(),
                max_chunk_size: template.max_chunk_size(),
                template_chunk: template.new_chunk(),
            }) as Box<dyn Executor>),
            None => Err(format!("no recorded reader {key}")),
        })
    })
}

/// Wraps a freshly built reader to record its chunks, when a recording is active.
pub(super) fn record(table_id: i64, reader: Box<dyn Executor>) -> Box<dyn Executor> {
    MODE.with(|m| {
        let mut m = m.borrow_mut();
        let Some((Mode::Record(chunks), seen)) = m.as_mut() else {
            return reader;
        };
        let key = key(table_id, seen);
        let sink = Arc::new(Mutex::new(Vec::new()));
        chunks.0.insert(
            key,
            Recorded {
                chunks: sink.clone(),
                reads_stored_columns: reader.reads_stored_columns(),
            },
        );
        Box::new(Recording {
            inner: reader,
            sink,
        }) as Box<dyn Executor>
    })
}

struct Recording {
    inner: Box<dyn Executor>,
    sink: Arc<Mutex<Vec<Chunk>>>,
}

impl Executor for Recording {
    fn open(&mut self) -> Result<(), ExecError> {
        self.sink.lock().unwrap().clear();
        self.inner.open()
    }
    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        self.inner.next(req)?;
        if req.num_rows() > 0 {
            self.sink.lock().unwrap().push(req.clone());
        }
        Ok(())
    }
    fn close(&mut self) -> Result<(), ExecError> {
        self.inner.close()
    }
    fn schema(&self) -> &Schema {
        self.inner.schema()
    }
    fn ret_field_types(&self) -> &[FieldType] {
        self.inner.ret_field_types()
    }
    fn init_cap(&self) -> usize {
        self.inner.init_cap()
    }
    fn max_chunk_size(&self) -> usize {
        self.inner.max_chunk_size()
    }
    fn new_chunk(&self) -> Chunk {
        self.inner.new_chunk()
    }
    fn reads_stored_columns(&self) -> bool {
        self.inner.reads_stored_columns()
    }
}

struct ReplaySource {
    chunks: Vec<Chunk>,
    next: usize,
    reads_stored_columns: bool,
    schema: Schema,
    ret_field_types: Vec<FieldType>,
    init_cap: usize,
    max_chunk_size: usize,
    template_chunk: Chunk,
}

impl Executor for ReplaySource {
    fn open(&mut self) -> Result<(), ExecError> {
        self.next = 0;
        Ok(())
    }
    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        req.reset();
        if let Some(chunk) = self.chunks.get(self.next) {
            req.append_range_from(chunk, 0, chunk.num_rows());
            self.next += 1;
        }
        Ok(())
    }
    fn close(&mut self) -> Result<(), ExecError> {
        Ok(())
    }
    fn schema(&self) -> &Schema {
        &self.schema
    }
    fn ret_field_types(&self) -> &[FieldType] {
        &self.ret_field_types
    }
    fn init_cap(&self) -> usize {
        self.init_cap
    }
    fn max_chunk_size(&self) -> usize {
        self.max_chunk_size
    }
    fn new_chunk(&self) -> Chunk {
        self.template_chunk.clone()
    }
    fn reads_stored_columns(&self) -> bool {
        self.reads_stored_columns
    }
}
