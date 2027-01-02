//! The store TiForth's tests read and write, and the answers they can one of
//! its reads with.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use prost::Message;
use tidb_datatype::Datum;
use tidb_goruntime::sync::{Mutex, MutexGuard};
use tidb_kv::storage::{MemTableStorage, StorageError, StorageIterator, TableStorage};
use tidb_kv::{Client, Key, QueryResultSubset, StagingHandle};
use tidb_planner::plan_cache::PlanCacheExecution;
use tidb_proto::tipb;
use tidb_sessionctx::pushdown_blacklists::PushdownBlacklists;
use tidb_store_driver_txn::cluster_storage_test_util::UnistoreCoprocessor;

use crate::driver::{open_compiled_query, planner_bridge::driver_hooks, SelectMeta};
use crate::{DriverError, PlanCacheStmt, SessionExtendedInfoSchema};

/// A `tidb_projection_concurrency` of no worker, which a cost divides by as
/// by one. One worker reads its child ahead, on a goroutine of its own.
pub(crate) const SERIAL_PROJECTION: f64 = 0.999;

/// One in-memory store that every clone shares, as Go's mock store under
/// autocommit: a statement's writes are visible to the next statement and to
/// the test. Unistore's coprocessor answers its reads, as in Go.
#[derive(Clone, Debug, Default)]
pub(crate) struct SharedMemStorage {
    rows: Arc<Mutex<MemTableStorage>>,
    /// Answers the reads in unistore's place.
    client: Option<Arc<dyn Client>>,
}

impl SharedMemStorage {
    fn rows(&self) -> MutexGuard<'_, MemTableStorage> {
        self.rows.lock().unwrap()
    }

    /// This store, its reads answered by `client`.
    pub(crate) fn with_client(mut self, client: Arc<dyn Client>) -> Self {
        self.client = Some(client);
        self
    }

    /// Every pair the store holds, in key order.
    pub(crate) fn pairs(&self) -> Vec<(Vec<u8>, Vec<u8>)> {
        pairs(&self.rows())
    }
}

fn pairs(store: &MemTableStorage) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut iter = store.iter(None, None).unwrap();
    let mut pairs = vec![];
    while iter.valid() {
        pairs.push((iter.key().as_bytes().to_vec(), iter.value().to_vec()));
        iter.next().unwrap();
    }
    pairs
}

impl TableStorage for SharedMemStorage {
    fn staging(&self) -> StagingHandle {
        self.rows().staging()
    }

    fn cleanup(&self, handle: StagingHandle) {
        self.rows().cleanup(handle);
    }

    fn release(&self, handle: StagingHandle) {
        self.rows().release(handle);
    }

    fn get(&self, key: &Key) -> Result<Vec<u8>, StorageError> {
        self.rows().get(key)
    }

    fn size_bytes(&self) -> u64 {
        self.rows().size_bytes()
    }

    fn set(&self, key: Key, value: Vec<u8>) -> Result<(), StorageError> {
        self.rows().set(key, value)
    }

    fn delete(&self, key: Key) -> Result<(), StorageError> {
        self.rows().delete(key)
    }

    fn get_local(&self, key: &Key) -> Result<Vec<u8>, StorageError> {
        self.rows().get_local(key)
    }

    fn attach_txn_staging(&self, staging: Option<tidb_kv::staged_writes::TxnStaging>) {
        self.rows().attach_txn_staging(staging);
    }

    fn iter(
        &self,
        start: Option<&Key>,
        upper_bound: Option<&Key>,
    ) -> Result<Box<dyn StorageIterator>, StorageError> {
        self.rows().iter(start, upper_bound)
    }

    fn iter_reverse(
        &self,
        upper_bound: Option<&Key>,
        lower_bound: Option<&Key>,
    ) -> Result<Box<dyn StorageIterator>, StorageError> {
        self.rows().iter_reverse(upper_bound, lower_bound)
    }

    fn key_count(&self) -> usize {
        self.rows().key_count()
    }

    fn clear(&self) {
        self.rows().clear();
    }

    fn clone_box(&self) -> Box<dyn TableStorage> {
        Box::new(self.clone())
    }

    fn get_client(&self) -> Option<Arc<dyn Client>> {
        if let Some(client) = &self.client {
            return Some(Arc::clone(client));
        }
        let rows = Arc::clone(&self.rows);
        Some(Arc::new(UnistoreCoprocessor::new(move |_| {
            pairs(&rows.lock().unwrap())
        })))
    }
}

/// Runs the INSERT `sql` and returns the rows it wrote.
pub(crate) fn run_insert_on(
    sql: &str,
    catalog: &mut SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
) -> Result<u64, DriverError> {
    let tidb_ast::Stmt::Dml(dml) = ctx.parse(sql)? else {
        panic!("not an INSERT: {sql}")
    };
    let tidb_ast::DmlStmt::Insert(insert) = &*dml else {
        panic!("not an INSERT: {sql}")
    };
    crate::driver::run_insert_stmt(insert, catalog, "test", ctx).map(|(rows, _)| rows)
}

/// A PREPARE of one query, and the plan cache of its session.
pub(crate) struct Prepared {
    statement: Arc<PlanCacheStmt>,
    cache: crate::SessionPlanCache,
    environment: Arc<crate::PreparedPlanCacheEnvironment>,
}

impl Prepared {
    pub(crate) fn new(sql: &str) -> Self {
        let statement = tidb_parser::parse(sql).unwrap();
        let parameters = tidb_planner::plan_cache::parsed_parameter_count(&statement);
        let statement = PlanCacheStmt::new(&statement, parameters, "test").unwrap();
        Self {
            statement: Arc::new(statement),
            cache: Default::default(),
            environment: Default::default(),
        }
    }

    /// The plan an EXECUTE with `values` runs: the cached one, or a new one.
    pub(crate) fn bind(
        &self,
        values: &[Datum],
        catalog: &SessionExtendedInfoSchema,
        ctx: &crate::StmtContext,
    ) -> PlanCacheExecution {
        let statement = &self.statement;
        let plan = statement.bind_for_statement(
            &driver_hooks(catalog),
            &self.cache,
            values,
            catalog,
            "test",
            ctx,
            &[],
            &self.environment,
            &statement.statement,
            None,
        );
        plan.unwrap().expect("the plan cache serves the statement")
    }
}

/// Runs what [`Prepared::bind`] gave.
pub(crate) fn run_prepared(
    execution: &PlanCacheExecution,
    catalog: &SessionExtendedInfoSchema,
    ctx: &crate::StmtContext,
) -> Result<SelectMeta, DriverError> {
    let ctx = ctx.clone().with_prepared_params(execution.parameters());
    let run = execution.with_plan(|cached| {
        let tidb_ast::Stmt::Query(query) = cached.statement else {
            panic!("not a query")
        };
        open_compiled_query(query, cached.physical, catalog, &ctx)?.collect()
    });
    run.expect("no later execution was bound")
}

/// One answer of `rows`, in the datum encoding.
pub(crate) fn canned_rows(rows: &[Vec<Datum>]) -> QueryResultSubset {
    let encoded = rows
        .iter()
        .flat_map(|row| tidb_codec::encode_value(row).unwrap());
    let chunk = tipb::Chunk {
        rows_data: Some(encoded.collect::<Vec<u8>>().into()),
        rows_meta: vec![],
    };
    let response = tipb::SelectResponse {
        chunks: vec![chunk],
        ..Default::default()
    };
    QueryResultSubset {
        data: response.encode_to_vec().into(),
        runtime: None,
    }
}

/// The functions no store may evaluate and the logical rules that are off, as
/// a reload of their two tables publishes them.
pub(crate) fn blacklists(
    functions: HashMap<String, u32>,
    rules: HashSet<String>,
) -> PushdownBlacklists {
    let blacklists = PushdownBlacklists::default();
    blacklists.publish_expressions(functions);
    blacklists.publish_rules(rules);
    blacklists
}
