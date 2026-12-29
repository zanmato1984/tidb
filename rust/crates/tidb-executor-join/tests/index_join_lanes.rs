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

//! Run in its own test executable so no other test can take an idle lane
//! between the two queries that release it and the two that reuse it.

use std::collections::HashSet;
use std::sync::Arc;
use std::thread::{self, ThreadId};
use std::time::Duration;

use crossbeam_channel::{bounded, Receiver, Sender};
use tidb_chunk::chunk::Chunk;
use tidb_datatype::{FieldType, FieldTypeCode};
use tidb_driver_error::ExecError;
use tidb_executor_internal_exec::{Executor, ExecutorMeta};
use tidb_executor_join::index_lookup::{
    IndexJoinInnerWorker, IndexJoinProbes, IndexJoinReaderBuilder,
};
use tidb_executor_join::join::{
    IndexLookUpJoin, IndexLookUpJoinBuild, IndexLookupPlan, IndexLookupSource,
    IndexNestedLoopHashJoin, IndexProbeKeyDomain,
};
use tidb_executor_join::joiner::{new_joiner, JoinType, JoinerChunkSizes};
use tidb_expr::column::Column;
use tidb_expr::expression::Expression;
use tidb_expr::schema::Schema;
use tidb_exprctx::NoColumns;
use tidb_variable::mem_quota::StatementMemory;

const WAIT: Duration = Duration::from_secs(30);

fn column(index: i64) -> Column {
    let mut col = Column::new(index + 1, FieldType::new(FieldTypeCode::Long));
    col.index = index;
    col
}

struct OneRow {
    meta: ExecutorMeta,
    pending: bool,
    outer: Option<Sender<ThreadId>>,
}

impl OneRow {
    fn new(outer: Option<Sender<ThreadId>>) -> Self {
        Self {
            meta: ExecutorMeta::new(Schema::new(vec![column(0)]), 1, 4, 4),
            pending: true,
            outer,
        }
    }
}

impl Executor for OneRow {
    fn open(&mut self) -> Result<(), ExecError> {
        self.pending = true;
        Ok(())
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        req.reset();
        if self.pending {
            if let Some(tx) = &self.outer {
                tx.send(thread::current().id()).unwrap();
            }
            req.append_int64(0, 7);
            self.pending = false;
        }
        Ok(())
    }

    fn close(&mut self) -> Result<(), ExecError> {
        Ok(())
    }

    fn schema(&self) -> &Schema {
        self.meta.schema()
    }

    fn ret_field_types(&self) -> &[FieldType] {
        self.meta.ret_field_types()
    }

    fn init_cap(&self) -> usize {
        self.meta.init_cap()
    }

    fn max_chunk_size(&self) -> usize {
        self.meta.max_chunk_size()
    }

    fn new_chunk(&self) -> Chunk {
        self.meta.new_chunk()
    }
}

#[derive(Clone)]
struct Lookup {
    types: [FieldType; 1],
    inner: Sender<ThreadId>,
    release: Receiver<()>,
}

impl IndexJoinReaderBuilder for Lookup {
    fn ret_field_types(&self) -> &[FieldType] {
        &self.types
    }

    fn worker(self: Arc<Self>) -> Box<dyn IndexJoinInnerWorker> {
        Box::new((*self).clone())
    }
}

impl IndexJoinInnerWorker for Lookup {
    fn build_executor_for_index_join(
        &mut self,
        probes: IndexJoinProbes,
    ) -> Result<Box<dyn Executor>, ExecError> {
        assert_eq!(probes.keys.len(), 1);
        self.inner.send(thread::current().id()).unwrap();
        self.release
            .recv_timeout(WAIT)
            .expect("release inner reader");
        let mut reader = OneRow::new(None);
        reader.open()?;
        Ok(Box::new(reader))
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Lookup,
    Hash,
}

fn run(kind: Kind, ids: Sender<ThreadId>, release: Receiver<()>) {
    let types = [FieldType::new(FieldTypeCode::Long)];
    let eq = tidb_expr::new_function_base(
        &NoColumns,
        "eq",
        types[0].clone(),
        vec![Expression::Column(column(0)), Expression::Column(column(1))],
    )
    .unwrap();
    let build = IndexLookUpJoinBuild {
        meta: ExecutorMeta::new(Schema::new(vec![column(0), column(1)]), 2, 4, 4),
        outer: Box::new(OneRow::new(Some(ids.clone()))),
        plan: IndexLookupPlan {
            lookup_is_left: false,
            probe_keys: vec![0],
            probe_key_domains: vec![IndexProbeKeyDomain {
                field_type: types[0].clone(),
                prefix_length: -1,
            }],
            source: IndexLookupSource::Builder(Arc::new(Lookup {
                types: types.clone(),
                inner: ids,
                release,
            })),
            outer_filter: vec![],
            outer_not_null: vec![],
            inner_not_null: vec![],
            probe_bounds: vec![],
        },
        equalities: vec![eq],
        left_width: 1,
        joiner: new_joiner(
            NoColumns,
            JoinType::Inner,
            false,
            &[],
            vec![],
            &types,
            &types,
            None,
            false,
            JoinerChunkSizes {
                vectorized: true,
                init_chunk_size: 4,
                max_chunk_size: 4,
            },
        ),
        is_outer_join: false,
        ctx: NoColumns,
        memory: StatementMemory::default(),
        vectorized: true,
        concurrency: 1,
        max_batch_size: 4,
        index_ranges: vec![],
        runtime_stats: None,
    };
    let mut join: Box<dyn Executor> = match kind {
        Kind::Lookup => Box::new(IndexLookUpJoin::new(build).unwrap()),
        Kind::Hash => Box::new(IndexNestedLoopHashJoin::new(build, false).unwrap()),
    };
    join.open().unwrap();
    let mut rows = join.new_chunk();
    join.next(&mut rows).unwrap();
    assert_eq!(rows.num_rows(), 1);
    assert_eq!(
        (rows.get_row(0).get_int64(0), rows.get_row(0).get_int64(1)),
        (7, 7)
    );
    join.next(&mut rows).unwrap();
    assert_eq!(rows.num_rows(), 0);
    join.close().unwrap();
}

// A probe cannot reach the inner reader until its outer row was read. Hold
// the first reader there until the second join has acquired both lanes.
fn overlap(kinds: [Kind; 2]) -> [HashSet<ThreadId>; 2] {
    let (release, wait) = bounded(2);
    let mut outer = HashSet::new();
    let mut inner = HashSet::new();
    let joins = kinds.map(|kind| {
        let (tx, rx) = bounded(2);
        let wait = wait.clone();
        let join = thread::spawn(move || run(kind, tx, wait));
        assert!(outer.insert(rx.recv_timeout(WAIT).expect("outer worker")));
        assert!(inner.insert(rx.recv_timeout(WAIT).expect("inner worker")));
        join
    });
    assert!(outer.is_disjoint(&inner));
    for _ in &joins {
        release.send(()).unwrap();
    }
    for join in joins {
        join.join().unwrap();
    }
    [outer, inner]
}

#[test]
fn index_joins_borrow_separate_lanes_and_reuse_them_across_algorithms() {
    use Kind::{Hash, Lookup};
    let mixed = overlap([Lookup, Hash]);
    // Both algorithms must be able to reclaim both sets. Compare sets,
    // since the order in which idle lanes are borrowed is immaterial.
    assert_eq!(overlap([Hash, Hash]), mixed);
    assert_eq!(overlap([Lookup, Lookup]), mixed);
}
