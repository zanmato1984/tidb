//! The aggregate's Arrow input pages, converted from its native child's
//! chunks by the run's read service.
use std::sync::Arc;

use super::super::tiforth_route_stats::Inlet;
use super::super::tiforth_sql_projection;
use arrow_array::RecordBatch;
use arrow_schema::{ArrowError, Schema};
use tidb_chunk::chunk::Chunk;
use tidb_datatype::FieldType;
use tiforth_memory::HostMemory;

pub(super) struct Input {
    memory: HostMemory,
    schema: Arc<Schema>,
    native: Arc<[FieldType]>,
}

impl Input {
    /// Native chunks converted under the aggregate's bound input `schema`,
    /// whose every field is nullable (`input_fields_from`), so each page
    /// takes its NULLs from the chunk (`input_page`).
    pub(super) fn new(memory: HostMemory, schema: Arc<Schema>, native: Arc<[FieldType]>) -> Self {
        Self {
            memory,
            schema,
            native,
        }
    }

    /// One nonempty native chunk as an input page, counted on the route's
    /// input edge `inlet`.
    pub(super) fn page(
        &self,
        chunk: &Chunk,
        inlet: Inlet<'_>,
    ) -> Result<Arc<RecordBatch>, ArrowError> {
        // The schema is built once at bind time; each page is converted
        // under that `Arc<Schema>`, so the per-page cost is one reference
        // count: no new `Schema` and no second batch.
        tiforth_sql_projection::input_page(chunk, &self.schema, &self.native, &self.memory, inlet)
    }
}
