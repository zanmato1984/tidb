//! A one-page rendezvous. The native TableReader (including its RU meter)
//! runs on the host control thread, outside BP callbacks, only on demand.
use std::sync::{Arc, Mutex};

#[cfg(feature = "tiforth-product-hash-agg")]
use super::super::tiforth_sql_projection;
#[cfg(feature = "tiforth-product-hash-agg")]
use super::product::{Error as HashAggError, Types as HashAggTypes};
use arrow_array::{Int64Array, RecordBatch};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Schema};
use broken_pipeline::traits::arrow::Batch;
use broken_pipeline::{OpOutput, SharedResumer, SourceOperator, TaskContext};
#[cfg(not(feature = "tiforth-product-hash-agg"))]
use grouped_count_probe::hashagg::{HashAggError, HashAggTypes};
use tidb_chunk::chunk::Chunk;
#[cfg(feature = "tiforth-product-hash-agg")]
use tidb_datatype::FieldType;
use tiforth_arrow_buffers::{BitmapLayout, ScalarLayout};
use tiforth_memory::{HostMemory, SiteId};

enum Slot {
    Empty,
    Waiting(SharedResumer),
    Batch(Batch),
    Eof,
}

enum Layout {
    Key(usize),
    #[cfg(feature = "tiforth-product-hash-agg")]
    Native(Arc<[FieldType]>),
}

pub(super) struct Input {
    slot: Mutex<Slot>,
    memory: HostMemory,
    layout: Layout,
    schema: Arc<Schema>,
}

impl Input {
    pub(super) fn new(memory: HostMemory, key_slot: usize, nullable: bool) -> Self {
        Self {
            slot: Mutex::new(Slot::Empty),
            schema: Arc::new(Schema::new(vec![Field::new(
                "key",
                DataType::Int64,
                nullable,
            )])),
            memory,
            layout: Layout::Key(key_slot),
        }
    }

    #[cfg(feature = "tiforth-product-hash-agg")]
    pub(super) fn typed(memory: HostMemory, schema: Arc<Schema>, native: Arc<[FieldType]>) -> Self {
        Self {
            slot: Mutex::new(Slot::Empty),
            memory,
            layout: Layout::Native(native),
            schema,
        }
    }

    #[cfg(feature = "tiforth-product-hash-agg")]
    pub(super) fn schema(&self) -> Arc<Schema> {
        self.schema.clone()
    }

    pub(super) fn waiter(&self) -> Option<SharedResumer> {
        match &*self.slot.lock().unwrap() {
            Slot::Waiting(waiter) => Some(Arc::clone(waiter)),
            _ => None,
        }
    }

    pub(super) fn supply(&self, chunk: &Chunk) -> Result<(), HashAggError> {
        let slot = if chunk.num_rows() == 0 {
            Slot::Eof
        } else {
            let batch = match &self.layout {
                Layout::Key(key_slot) => self.key_page(chunk, *key_slot)?,
                #[cfg(feature = "tiforth-product-hash-agg")]
                Layout::Native(native) => {
                    tiforth_sql_projection::input_page(chunk, &self.schema, native, &self.memory)
                        .map_err(HashAggError::Arrow)?
                }
            };
            Slot::Batch(batch)
        };
        *self.slot.lock().unwrap() = slot;
        Ok(())
    }

    fn key_page(&self, chunk: &Chunk, key_slot: usize) -> Result<Batch, HashAggError> {
        let rows = chunk.num_rows();
        let mut keys = ScalarLayout::<i64>::try_new(rows, 0)?.try_allocate(
            &self.memory,
            SiteId {
                version: 1,
                site: 0x4903,
            },
        )?;
        let mut validity = if self.schema.field(0).is_nullable() {
            Some(BitmapLayout::try_new(rows, 0)?.try_allocate(
                &self.memory,
                SiteId {
                    version: 1,
                    site: 0x4905,
                },
            )?)
        } else {
            None
        };
        for (index, dest) in keys.as_mut_bytes().chunks_exact_mut(8).enumerate() {
            let row = chunk.get_row(index);
            if row.is_null(key_slot) {
                if validity.is_some() {
                    dest.fill(0);
                    continue;
                }
                #[cfg(not(feature = "tiforth-product-hash-agg"))]
                return Err(HashAggError::InvalidInput("unexpected null COUNT key"));
                #[cfg(feature = "tiforth-product-hash-agg")]
                return Err(HashAggError::Protocol("unexpected null COUNT key"));
            }
            dest.copy_from_slice(&row.get_int64(key_slot).to_ne_bytes());
            if let Some(bits) = &mut validity {
                bits.as_mut_bytes()[index / 8] |= 1 << (index % 8);
            }
        }
        let validity = validity.map(|bitmap| NullBuffer::new(bitmap.freeze()));
        let column = Arc::new(Int64Array::new(keys.freeze(), validity));
        let batch = RecordBatch::try_new(Arc::clone(&self.schema), vec![column]).map_err(|e| {
            #[cfg(not(feature = "tiforth-product-hash-agg"))]
            return HashAggError::from_source(Arc::new(e));
            #[cfg(feature = "tiforth-product-hash-agg")]
            return HashAggError::Arrow(e);
        })?;
        Ok(Arc::new(batch))
    }
}

impl SourceOperator<HashAggTypes> for Input {
    fn name(&self) -> &str {
        "statement-backed TiDB reader"
    }

    fn source(
        &self,
        ctx: &TaskContext<HashAggTypes>,
        _: usize,
    ) -> Result<OpOutput<Batch>, HashAggError> {
        let mut slot = self.slot.lock().unwrap();
        match &*slot {
            Slot::Eof => Ok(OpOutput::Finished(None)),
            Slot::Waiting(waiter) => Ok(OpOutput::Blocked(Arc::clone(waiter))),
            Slot::Batch(_) => {
                let Slot::Batch(batch) = std::mem::replace(&mut *slot, Slot::Empty) else {
                    unreachable!()
                };
                Ok(OpOutput::SourcePipeHasMore(batch))
            }
            Slot::Empty => {
                let waiter = ctx.make_resumer()?;
                *slot = Slot::Waiting(Arc::clone(&waiter));
                Ok(OpOutput::Blocked(waiter))
            }
        }
    }
}
