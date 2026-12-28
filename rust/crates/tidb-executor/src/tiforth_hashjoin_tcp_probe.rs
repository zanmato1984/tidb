//! Observe the HashJoin outlet and gate the first fetch in the TCP kill arm.
//! Only a server built with `tiforth-count-test` reads the variables below.
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tidb_memory::Tracker;
use tidb_sqlkiller::SqlKiller;

pub(crate) struct Probe {
    connection: u64,
    cancel: bool,
    accepted: AtomicBool,
    waited: AtomicBool,
    killer: Arc<SqlKiller>,
    origin: Arc<Tracker>,
    session: Arc<Tracker>,
}

impl Probe {
    pub(crate) fn new(statement: &crate::StatementMemory) -> Option<Arc<Self>> {
        if !cfg!(feature = "tiforth-count-test") {
            return None;
        }
        std::env::var_os("TIFORTH_HASHJOIN_TCP_TRACE")?;
        let killer = statement.sql_killer();
        let connection = killer.conn_id.load(Ordering::Acquire);
        if connection == 0 {
            return None;
        }
        Some(Arc::new(Self {
            connection,
            cancel: std::env::var_os("TIFORTH_HASHJOIN_TCP_CANCEL").is_some(),
            accepted: AtomicBool::default(),
            waited: AtomicBool::default(),
            killer: Arc::clone(killer),
            origin: Arc::clone(statement.stmt_tracker()),
            session: Arc::clone(statement.session_tracker()),
        }))
    }

    pub(crate) fn accepted(&self, rows: usize) {
        if !self.accepted.swap(true, Ordering::AcqRel) {
            eprintln!(
                "HASHJOIN_TCP_ACCEPT {}",
                json!({"connection": self.connection, "rows": rows,
                       "statement_bytes": self.origin.bytes_consumed()})
            );
        }
    }

    pub(crate) fn before_first_fetch(&self) -> Result<(), crate::ExecError> {
        if self.cancel && !self.waited.swap(true, Ordering::AcqRel) {
            let connection = self.connection;
            let killed = self.killer.get_kill_event_chan();
            eprintln!("HASHJOIN_TCP_WRITER_WAIT conn={connection}");
            let _ = killed.recv_timeout(Duration::from_secs(45));
            let error = self.killer.handle_signal().ok_or_else(|| {
                crate::ExecError::internal("HashJoin TCP fixture timed out waiting for KILL QUERY")
            })?;
            eprintln!(
                "HASHJOIN_TCP_KILL conn={connection} code={}",
                error.to_sql_error().code
            );
        }
        Ok(())
    }

    pub(crate) fn closed(&self) {
        eprintln!(
            "HASHJOIN_TCP_CLOSE {}",
            json!({"connection": self.connection,
                   "statement_bytes": self.origin.bytes_consumed(),
                   "session_bytes": self.session.bytes_consumed()})
        );
    }
}
