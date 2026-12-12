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
use tiforth_memory::{BitmapLayout, HostMemory, ScalarLayout, SiteId};

enum Layout {
    /// The COUNT key's slot, and whether every page carries a validity
    /// bitmap (a key declared nullable). A NOT NULL key gets one only for a
    /// chunk that stores a NULL. `argument` is the slot of a non-key COUNT
    /// column, whose validity rides as a second field.
    Key {
        slot: usize,
        bitmap: bool,
        argument: Option<usize>,
    },
    /// The native field types, and the bound Arrow input when it differs
    /// from the declared conversion schema (`Input::typed`).
    #[cfg(feature = "tiforth-product-hash-agg")]
    Native(Arc<[FieldType]>, Option<Arc<Schema>>),
}

pub(super) struct Input {
    memory: HostMemory,
    layout: Layout,
    schema: Arc<Schema>,
}

impl Input {
    /// The COUNT key input of a key declared `nullable` or not. Under
    /// TiForth the Arrow key field is nullable either way: a page records
    /// the chunk's physical NULLs, which form one NULL group, and the host
    /// applies the declaration where it receives the result
    /// (docs/requirements.md#declared-not-null-at-host-receipt). The field
    /// is the same on every page, because HashAgg admits only its bound
    /// input schema.
    ///
    /// A non-key COUNT `argument` declared NOT NULL may still store a NULL,
    /// which COUNT must not count, as Go does not. Its validity is the
    /// nullable second field: its values are the key's buffer, which COUNT
    /// does not read, and it has a bitmap only for a chunk whose argument
    /// stores a NULL. Without one, COUNT counts the page's rows as before.
    pub(super) fn new(
        memory: HostMemory,
        key_slot: usize,
        nullable: bool,
        argument: Option<usize>,
    ) -> Self {
        let carrier = cfg!(feature = "tiforth-product-hash-agg") || nullable;
        let mut fields = vec![Field::new("key", DataType::Int64, carrier)];
        if argument.is_some() {
            fields.push(Field::new("argument", DataType::Int64, true));
        }
        Self {
            schema: Arc::new(Schema::new(fields)),
            memory,
            layout: Layout::Key {
                slot: key_slot,
                bitmap: nullable,
                argument,
            },
        }
    }

    /// Native chunks converted under the declared `schema`. A page that
    /// stores a NULL in a NOT NULL field relaxes only that field
    /// (`input_page`). With a bound `carrier`, which marks the grouping
    /// columns the aggregate takes NULLs from as nullable, each page is
    /// handed over under that carrier when the carrier admits all its NULLs.
    #[cfg(feature = "tiforth-product-hash-agg")]
    pub(super) fn typed(
        memory: HostMemory,
        schema: Arc<Schema>,
        native: Arc<[FieldType]>,
        carrier: Option<Arc<Schema>>,
    ) -> Self {
        Self {
            memory,
            layout: Layout::Native(native, carrier),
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
            Layout::Key {
                slot,
                bitmap,
                argument,
            } => self.key_page(chunk, *slot, *bitmap, *argument),
            #[cfg(feature = "tiforth-product-hash-agg")]
            Layout::Native(native, carrier) => {
                // The carrier is built once at bind time; each page is
                // converted under that `Arc<Schema>`, so the per-page cost
                // is one reference count: no new `Schema` and no second batch.
                let carrier = carrier.as_ref().unwrap_or(&self.schema);
                match tiforth_sql_projection::input_page_under(
                    chunk,
                    &self.schema,
                    native,
                    &self.memory,
                    carrier,
                )
                .map_err(HashAggError::Arrow)?
                {
                    tiforth_sql_projection::CarriedPage::Fits(page) => Ok(page),
                    // A NULL in a field the carrier keeps NOT NULL
                    // (`TypedAggregate::carrier`).
                    tiforth_sql_projection::CarriedPage::Widened => {
                        Err(HashAggError::Operator(
                            tiforth_operator::aggregate::AggregateError::Input(
                                tiforth_types::ErrorCode::NullabilityViolation,
                            ),
                        ))
                    }
                }
            }
        }
    }

    fn key_page(
        &self,
        chunk: &Chunk,
        key_slot: usize,
        bitmap: bool,
        argument: Option<usize>,
    ) -> Result<Batch, HashAggError> {
        let rows = chunk.num_rows();
        let mut keys = ScalarLayout::<i64>::try_new(rows, 0)?.try_allocate(
            &self.memory,
            SiteId {
                version: 1,
                site: 0x4903,
            },
        )?;
        // A NOT NULL key allocates no bitmap unless this chunk stores a NULL,
        // so a NULL-free page is charged exactly as before.
        let mut validity =
            if bitmap || (self.schema.field(0).is_nullable() && has_null(chunk, key_slot)) {
                Some(self.bitmap(rows)?)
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
                // Only the probe build declares the key field NOT NULL;
                // under TiForth a chunk with a NULL key has a bitmap.
                #[cfg(not(feature = "tiforth-product-hash-agg"))]
                return Err(HashAggError::InvalidInput("unexpected null COUNT key"));
                #[cfg(feature = "tiforth-product-hash-agg")]
                return Err(HashAggError::Protocol("COUNT key page without a bitmap"));
            }
            dest.copy_from_slice(&row.get_int64(key_slot).to_ne_bytes());
            if let Some(bits) = &mut validity {
                bits.as_mut_bytes()[index / 8] |= 1 << (index % 8);
            }
        }
        let validity = validity.map(|bitmap| NullBuffer::new(bitmap.freeze()));
        let keys = keys.freeze();
        let mut columns: Vec<arrow_array::ArrayRef> =
            vec![Arc::new(Int64Array::new(keys.clone(), validity))];
        if let Some(slot) = argument {
            let validity = if has_null(chunk, slot) {
                let mut bits = self.bitmap(rows)?;
                for index in 0..rows {
                    if !chunk.get_row(index).is_null(slot) {
                        bits.as_mut_bytes()[index / 8] |= 1 << (index % 8);
                    }
                }
                Some(NullBuffer::new(bits.freeze()))
            } else {
                None
            };
            columns.push(Arc::new(Int64Array::new(keys, validity)));
        }
        let batch = RecordBatch::try_new(Arc::clone(&self.schema), columns).map_err(|e| {
            #[cfg(not(feature = "tiforth-product-hash-agg"))]
            return HashAggError::from_source(Arc::new(e));
            #[cfg(feature = "tiforth-product-hash-agg")]
            return HashAggError::Arrow(e);
        })?;
        Ok(Arc::new(batch))
    }

    fn bitmap(&self, rows: usize) -> Result<tiforth_memory::AdmittedBitmap, HashAggError> {
        Ok(BitmapLayout::try_new(rows, 0)?.try_allocate(
            &self.memory,
            SiteId {
                version: 1,
                site: 0x4905,
            },
        )?)
    }
}

/// Whether a selected row of `chunk` stores a NULL in `slot`.
fn has_null(chunk: &Chunk, slot: usize) -> bool {
    let column = chunk.column(slot);
    column.null_count() != 0
        && chunk
            .sel()
            .is_none_or(|sel| sel.iter().any(|&row| column.is_null(row)))
}
