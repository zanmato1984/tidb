//! The aggregate's Arrow input pages, converted from its native child's
//! chunks by the run's read service.
use std::sync::Arc;

#[cfg(feature = "tiforth-product-hash-agg")]
use super::super::tiforth_sql_projection;
#[cfg(feature = "tiforth-product-hash-agg")]
use super::product::Error as HashAggError;
use arrow_array::{Int64Array, RecordBatch};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Schema};
use broken_pipeline::traits::arrow::Batch;
#[cfg(not(feature = "tiforth-product-hash-agg"))]
use grouped_count_probe::hashagg::HashAggError;
use tidb_chunk::chunk::Chunk;
#[cfg(feature = "tiforth-product-hash-agg")]
use tidb_datatype::FieldType;
use tiforth_arrow_buffers::{BitmapLayout, ScalarLayout};
use tiforth_memory::{HostMemory, SiteId};

enum Layout {
    Key(usize),
    #[cfg(feature = "tiforth-product-hash-agg")]
    Native(Arc<[FieldType]>),
}

pub(super) struct Input {
    memory: HostMemory,
    layout: Layout,
    schema: Arc<Schema>,
}

impl Input {
    pub(super) fn new(memory: HostMemory, key_slot: usize, nullable: bool) -> Self {
        Self {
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
            memory,
            layout: Layout::Native(native),
            schema,
        }
    }

    #[cfg(feature = "tiforth-product-hash-agg")]
    pub(super) fn schema(&self) -> Arc<Schema> {
        self.schema.clone()
    }

    /// One nonempty native chunk as an input page.
    pub(super) fn page(&self, chunk: &Chunk) -> Result<Batch, HashAggError> {
        match &self.layout {
            Layout::Key(key_slot) => self.key_page(chunk, *key_slot),
            #[cfg(feature = "tiforth-product-hash-agg")]
            Layout::Native(native) => {
                tiforth_sql_projection::input_page(chunk, &self.schema, native, &self.memory)
                    .map_err(HashAggError::Arrow)
            }
        }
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
