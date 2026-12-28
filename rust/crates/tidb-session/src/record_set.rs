// Copyright 2026 PingCAP, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.


//! The session side of `tidb_executor::record_set`: opening a statement's
//! record set and the session primitives it finishes through.

use crate::*;
use tidb_executor::record_set::{OpenedStatement, StatementRecordSet};
pub(crate) use tidb_executor::record_set::{PendingExecution, PendingQuery, QueryTransactionEnd};
pub(crate) use tidb_executor::stmt_ctx_build::StatementCompletion;

/// A statement either returns an opened query or has already executed.
pub type StatementExecution<'a> = tidb_executor::record_set::StatementExecution<'a, Session>;
/// An opened query over this session.
pub type SessionRecordSet<'a> = tidb_executor::record_set::SessionRecordSet<'a, Session>;

impl Session {
    pub(crate) fn return_opened_record_set(
        &mut self,
        result: Result<PendingExecution, DriverError>,
    ) -> Result<OpenedStatement, DriverError> {
        match result {
            Ok(PendingExecution::Query(query)) => {
                Ok(OpenedStatement::Rows(StatementRecordSet::new(query)))
            }
            // Go finishes an autocommit `EXPLAIN ANALYZE` write when its
            // `ExplainExec` record set closes, after `runStmt` committed it:
            // the statement's owner finishes it once it rendered.
            Ok(PendingExecution::Complete(output)) if self.pending_explain_analyze.is_some() => {
                Ok(OpenedStatement::Complete(output))
            }
            Ok(PendingExecution::Complete(output)) => self
                .finish_statement_execution(Ok(output))
                .map(OpenedStatement::Complete),
            Err(error) => self
                .finish_statement_execution(Err(error))
                .map(OpenedStatement::Complete),
        }
    }
}

impl tidb_executor::record_set::RecordSetSession for Session {
    fn discard_stale_statement_transaction(&mut self) {
        Session::discard_stale_statement_transaction(self)
    }

    fn clear_statement_snapshot(&mut self) {
        self.statement_snapshot = None;
    }

    fn drain_eval_warnings(&mut self, ctx: &tidb_sessionctx::StmtContext) {
        Session::drain_eval_warnings(self, ctx);
    }

    fn set_last_result_names(
        &mut self,
        names: Vec<tidb_datatype::FieldNameMetadata>,
        current_db: &str,
    ) {
        self.last_result_output_names = names;
        current_db.clone_into(&mut self.last_result_current_db);
    }

    fn finish_statement_state(&mut self, result: &Result<StatementCompletion, DriverError>) {
        Session::finish_statement_with_diagnostics(self, result, true);
    }

    fn add_write_sql_resp_duration(&mut self, duration: std::time::Duration) {
        Session::add_write_sql_resp_duration(self, duration);
    }

    fn add_result_chunk_cells(&mut self, cells: i64) {
        Session::add_result_chunk_cells(self, cells);
    }

    fn observe_execute_duration(seconds: f64, internal: bool) {
        tidb_metrics::session::observe_execute_duration(seconds, internal);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::resultset_source::ResultSetSource;
    use crate::tests_support::{execute_stmt, query_text, row_text};

    // Go pkg/executor/adapter_internal_test.go::TestRecordSetNewChunkAfterFinish
    // and TestRecordSetNextAfterFinish, through the session-owned wrapper.
    #[test]
    fn record_set_after_finish() {
        let mut session = Session::new();
        let mut result = crate::tests_support::execute_stmt(&mut session, "SELECT 1")
            .expect("SELECT must return an opened executor");
        let result = result.source();
        result.finish().unwrap();
        let mut req = result.new_chunk().expect("an executor's chunk");
        assert_eq!(req.num_cols(), 1);
        assert_eq!(result.fields().unwrap().len(), 1);
        assert_eq!(result.next_chunk(&mut req).unwrap_err().code, 1317);
        result.close().unwrap();
        result.close().unwrap();
    }

    const RECURSIVE_COUNTER: &str =
        "WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT n+1 FROM r WHERE n<5) \
         SELECT n FROM r ORDER BY n";

    fn next_error(session: &mut Session, sql: &str) -> tidb_terror::MysqlError {
        let mut result = execute_stmt(session, sql).expect("ExecuteStmt must return a record set");
        let source = result.source();
        let mut chunk = source.new_chunk().expect("result-set chunk");
        let error = source.next_chunk(&mut chunk).expect_err("Next must fail");
        source.close().expect("close after Next failure");
        error
    }

    fn check_diagnostics(
        session: &mut Session,
        warnings: &[[&str; 3]],
        errors: &[[&str; 3]],
        counts: [&str; 2],
    ) {
        assert_eq!(row_text(session.run("SHOW WARNINGS")), warnings);
        assert_eq!(row_text(session.run("SHOW ERRORS")), errors);
        assert_eq!(
            row_text(session.run("SELECT @@warning_count, @@error_count")),
            [counts],
        );
    }

    // Go 455ad14a, recursive counter with CTE depth 0 or 4. The same statement
    // still fails with 3636 and the refused round, without a diagnostic row.
    #[test]
    fn next_cte_depth_error_stays_out_of_diagnostics() {
        let mut session = Session::new();
        for depth in [0, 4] {
            session
                .run(&format!("SET cte_max_recursion_depth={depth}"))
                .unwrap();
            let error = next_error(&mut session, RECURSIVE_COUNTER);
            assert_eq!(error.code, 3636);
            assert_eq!(error.state, *b"HY000");
            assert_eq!(
                error.message,
                format!(
                    "Recursive query aborted after {} iterations. Try increasing \
                     @@cte_max_recursion_depth to a larger value",
                    depth + 1
                ),
            );
            check_diagnostics(&mut session, &[], &[], ["0", "0"]);
            assert_eq!(row_text(session.run("SELECT 42")), [["42"]]);
        }
    }

    // The cast of the first row warns before the second row overflows.
    // Go 455ad14a preserves that warning after the terminal Next error.
    #[test]
    fn next_error_preserves_executor_warnings() {
        let mut session = Session::new();
        for sql in [
            "SET tidb_enable_vectorized_expression=0",
            "CREATE TABLE diag_input (id INT PRIMARY KEY, amount BIGINT, val VARCHAR(16))",
            "INSERT INTO diag_input VALUES (1, 0, 'text'), (2, 1, '0')",
        ] {
            session.run(sql).unwrap();
        }
        let sql = "SELECT IF(id=1, CAST(val AS SIGNED), 9223372036854775807 + amount) \
                   FROM diag_input ORDER BY id";
        // The native ProjectionExec evaluates a whole chunk and fails it, so
        // the first Next fails. The TiForth route delivers the rows before a
        // row's error first (#187 9bb0348b): id=1, then 1690 on the next
        // Next, whatever task the failing row ran on (#216).
        let tiforth = tidb_executor::tiforth_built()
            && tidb_config::config_tree::config::global_tiforth_enabled();
        let error = if tiforth {
            let mut result =
                execute_stmt(&mut session, sql).expect("ExecuteStmt must return a record set");
            let source = result.source();
            let mut chunk = source.new_chunk().expect("result-set chunk");
            source
                .next_chunk(&mut chunk)
                .expect("the row before the error");
            assert_eq!(chunk.num_rows(), 1);
            assert_eq!(chunk.get_row(0).get_int64(0), 0);
            let error = source
                .next_chunk(&mut chunk)
                .expect_err("Next must fail after id=1");
            source.close().expect("close after Next failure");
            error
        } else {
            next_error(&mut session, sql)
        };
        assert_eq!(error.code, 1690);
        assert_eq!(error.state, *b"22003");
        check_diagnostics(
            &mut session,
            &[[
                "Warning",
                "1292",
                "Truncated incorrect INTEGER value: 'text'",
            ]],
            &[],
            ["1", "0"],
        );
    }

    // Go 455ad14a, a planning error returned directly by ExecuteStmt.
    #[test]
    fn execute_error_is_retained_in_diagnostics() {
        let mut session = Session::new();
        session.run("CREATE TABLE diag_input (id INT)").unwrap();
        let sql = "SELECT missing FROM diag_input";
        let stmt = session.parse_at_statement_boundary(sql).unwrap();
        let error = session
            .node_conn()
            .execute_stmt(sql, &stmt)
            .err()
            .expect("ExecuteStmt must fail before returning a record set");
        assert_eq!(error.code, 1054);
        assert_eq!(error.state, *b"42S22");
        let diagnostics = [["Error", "1054", error.message.as_str()]];
        check_diagnostics(&mut session, &diagnostics, &diagnostics, ["1", "1"]);
    }

    // Go pkg/expression/integration_test/integration_test.go::TestInfoBuiltin,
    // the found_rows sequence, using Next/Finish/Close rather than eager Run.
    #[test]
    fn info_builtin_found_rows() {
        let mut session = Session::new();
        session.run("CREATE TABLE t (a INT)").unwrap();
        query_text(&mut session, "SELECT * FROM t");
        assert_eq!(query_text(&mut session, "SELECT FOUND_ROWS()").1, [["0"]]);
        assert_eq!(query_text(&mut session, "SELECT FOUND_ROWS()").1, [["1"]]);
        session.run("INSERT INTO t VALUES (1),(2),(2)").unwrap();
        for (sql, count) in [
            ("SELECT * FROM t", "3"),
            ("SELECT * FROM t WHERE a=0", "0"),
            ("SELECT * FROM t WHERE a=1", "1"),
            ("SELECT * FROM t WHERE a LIKE '2'", "2"),
            ("SHOW TABLES LIKE 't'", "1"),
            ("SELECT COUNT(*) FROM t", "1"),
        ] {
            query_text(&mut session, sql);
            assert_eq!(query_text(&mut session, "SELECT FOUND_ROWS()").1, [[count]]);
        }
    }
}
