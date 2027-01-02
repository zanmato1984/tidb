//! The lookup contents of an index join that TiForth runs: it matches the
//! rows itself, and asks here only for what a batch of its outer rows looks up
//! on the inner side.

use super::*;

/// Go `constructLookupContent` and `sortAndDedupLookUpContents` of a join that
/// keeps no encoded keys, over the outer columns it hands over.
pub struct LookupContents<C: Columns>(IndexTaskShared<C>);

/// What a lookup's contents charge its inner worker, until the lookup ends.
pub struct LookupCharge(#[allow(dead_code)] InnerWorkerTracker);

impl<C: Columns> LookupContents<C> {
    /// For the join of `outer` and `inner`, which hands over the columns
    /// `columns` of its outer child: those of its keys or, where `inner`
    /// compares the column after the key ones, all in order.
    ///
    /// # Errors
    /// A key that `columns` leave out.
    pub fn new(
        mut outer: OuterCtx,
        inner: InnerCtx,
        columns: &[usize],
        ctx: C,
        memory: StatementMemory,
        tracker: Arc<Tracker>,
    ) -> Result<Self, ExecError> {
        if !inner.last_col_helper.is_empty()
            && !columns.iter().copied().eq(0..outer.row_types.len())
        {
            return Err(ExecError::internal(
                "an index lookup join with probe bounds is not handed its whole outer row",
            ));
        }
        for col in &mut outer.hash.cols {
            *col = columns
                .iter()
                .position(|column| column == col)
                .ok_or_else(|| {
                    ExecError::internal("an index lookup join is not handed one of its keys")
                })?;
        }
        outer.row_types = columns
            .iter()
            .map(|column| outer.row_types[*column].clone())
            .collect();
        // The rows handed over have passed it.
        outer.filter.clear();
        Ok(Self(IndexTaskShared {
            build_lookup_map: false,
            vectorized: false,
            outer_ctx: outer,
            inner_ctx: inner,
            ctx,
            init_cap: 1,
            max_chunk_size: 1,
            tracker,
            memory,
            stats: None,
        }))
    }

    /// The types of the outer columns it is handed.
    pub fn outer_types(&self) -> &[FieldType] {
        &self.0.outer_ctx.row_types
    }

    /// The types of the inner rows.
    pub fn inner_types(&self) -> &[FieldType] {
        &self.0.inner_ctx.row_types
    }

    /// What the rows of `chunks`, which all look something up, ask for, charged
    /// as [`IndexLookUpJoin`] charges it.
    ///
    /// # Errors
    /// A key that does not convert, or the statement's end.
    pub fn probes(&self, chunks: &[Chunk]) -> Result<(IndexJoinProbes, LookupCharge), ExecError> {
        let worker = InnerWorkerTracker::new(&self.0.tracker);
        let inner = &self.0.inner_ctx;
        let mut contents = Vec::with_capacity(chunks.iter().map(Chunk::num_rows).sum());
        for chunk in chunks {
            for at in 0..chunk.num_rows() {
                let row = chunk.get_row(at);
                let Some(mut keys) = self.lookup_keys(row)? else {
                    continue;
                };
                if at == 0 {
                    worker
                        .0
                        .consume(tidb_datatype::estimated_mem_usage(&keys, chunk.num_rows()))?;
                }
                inner.cut_keys(&mut keys);
                if let Some(bounds) = self.0.last_col_bounds(row)? {
                    contents.push(IndexJoinLookUpContent { keys, bounds });
                }
            }
        }
        self.0.sort_and_dedup_look_up_contents(&mut contents);
        let (keys, bound_values) = contents
            .into_iter()
            .map(|content| (content.keys, content.bounds))
            .unzip();
        let mem_tracker = Some(Arc::clone(&worker.0));
        Ok((
            IndexJoinProbes {
                keys,
                bound_values,
                mem_tracker,
            },
            LookupCharge(worker),
        ))
    }

    /// The values an outer row looks up by; `None` when no inner row can match
    /// it, as Go's `constructDatumLookupKey` finds. That one also drops a row
    /// whose key the inner type cuts. A computed DECIMAL, on either side, can
    /// hold more fraction digits than its type declares, and the join compares
    /// up to 30 of them. So only a DECIMAL that decides the range read, rounded
    /// to those 30, can drop its row here. The join compares the others.
    fn lookup_keys(&self, row: Row<'_>) -> Result<Option<Vec<Datum>>, ExecError> {
        const KEY_SCALE: u32 = 30;
        let (outer, inner) = (&self.0.outer_ctx, &self.0.inner_ctx);
        let mut hash_key = Vec::with_capacity(outer.hash.cols.len());
        for (i, &col) in outer.hash.cols.iter().enumerate() {
            let mut value = row.get_datum(col, &outer.row_types[col]);
            if value.is_null() {
                if !inner.hash_is_null_eq[i] {
                    return Ok(None);
                }
                hash_key.push(value);
                continue;
            }
            let compared_only = match &mut value {
                Datum::Decimal(computed) if inner.key_cols.contains(&i) => {
                    if computed.storage_scale() > KEY_SCALE {
                        *computed = computed.round_to_scale(KEY_SCALE as i32);
                    }
                    false
                }
                Datum::Decimal(computed) => {
                    let declared = outer.row_types[col].decimal().max(0);
                    if i64::from(computed.storage_scale()) > i64::from(declared) {
                        hash_key.push(value);
                        continue;
                    }
                    true
                }
                _ => false,
            };
            match self.0.convert_hash_key(i, &value)? {
                Some(value) => hash_key.push(value),
                None if compared_only => hash_key.push(value),
                None => return Ok(None),
            }
        }
        let keys = inner.key_cols.iter().map(|at| hash_key[*at].clone());
        Ok(Some(keys.collect()))
    }

    /// The executor that reads the inner rows of `probes`, opened.
    ///
    /// # Errors
    /// Of its build or its open.
    pub fn build_executor(&self, probes: IndexJoinProbes) -> Result<Box<dyn Executor>, ExecError> {
        self.0
            .inner_ctx
            .reader_builder
            .build_executor_for_index_join(probes)
    }
}

impl InnerCtx {
    /// The values of a prefix index's columns, cut to their lengths there.
    fn cut_keys(&self, keys: &mut [Datum]) {
        for ((value, len), key) in keys.iter_mut().zip(&self.col_lens).zip(&self.key_cols) {
            if *len != tidb_datatype::UNSPECIFIED_LENGTH && !value.is_null() {
                let field_type = &self.row_types[self.hash.cols[*key]];
                tidb_tablecodec::cut_datum_by_prefix_len(value, *len, field_type);
            }
        }
    }
}
