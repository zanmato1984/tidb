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

//! The parallel `HashAggExec::close` waits as Go's `Close` does: it closes
//! `finishCh` and then clears `finalOutputCh`, so the fetcher and every
//! worker have ended when it returns (#45). Each case stops the parallel
//! path at a point the test controls: the fetcher inside a slow child
//! `Next`, or a worker inside a tracker action.

use super::*;
use std::sync::atomic::AtomicUsize;
use std::time::Duration;

use crossbeam_channel::TryRecvError;
use tidb_datatype::FieldTypeCode;
use tidb_executor_aggfuncs::agg_func::BaseAggFunc;
use tidb_executor_aggfuncs::func_count::{BaseCount, CountOriginal4Int, CountPartial};
use tidb_expr::column::Column;
use tidb_memory::BaseOomAction;

const ROWS: usize = 32;
/// The child has this many chunks; a close that stops the fetcher reads a
/// few more at most, never all of them.
const CHUNKS: usize = 1000;
const LONG: Duration = Duration::from_secs(30);

#[derive(Clone)]
struct NoColumns;

impl Columns for NoColumns {
    fn get(&self, _: &[String]) -> Option<tidb_datatype::Datum> {
        None
    }
}

fn long() -> FieldType {
    FieldType::new(FieldTypeCode::LongLong)
}

/// What the child saw, shared with the test.
#[derive(Default)]
struct Seen {
    nexts: AtomicUsize,
    in_next: AtomicBool,
    closed: AtomicBool,
    /// A `Next` that started after the close, or a close during a `Next`.
    misuse: AtomicUsize,
}

/// One BIGINT column; chunk `n` holds keys `n * ROWS ..`, so every row is a
/// new group. `Next` number `gate` signals `entered` and then waits for
/// `release`, or for a kill when `killable` is set.
struct Child {
    meta: ExecutorMeta,
    seen: Arc<Seen>,
    gate: usize,
    entered: Sender<()>,
    release: Receiver<()>,
    killable: Option<StatementMemory>,
}

impl Executor for Child {
    fn open(&mut self) -> Result<(), ExecError> {
        Ok(())
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        req.reset();
        if self.seen.closed.load(SeqCst) {
            self.seen.misuse.fetch_add(1, SeqCst);
        }
        self.seen.in_next.store(true, SeqCst);
        let n = self.seen.nexts.fetch_add(1, SeqCst) + 1;
        let result = (|| {
            if n == self.gate {
                let _ = self.entered.send(());
                loop {
                    if self.release.recv_timeout(Duration::from_millis(1)).is_ok() {
                        break;
                    }
                    if let Some(memory) = &self.killable {
                        memory.check()?;
                    }
                }
            }
            if n <= CHUNKS {
                for i in 0..ROWS {
                    req.append_int64(0, (n * ROWS + i) as i64);
                }
            }
            Ok(())
        })();
        self.seen.in_next.store(false, SeqCst);
        result
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if self.seen.in_next.load(SeqCst) {
            self.seen.misuse.fetch_add(1, SeqCst);
        }
        self.seen.closed.store(true, SeqCst);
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

struct Fixture {
    exec: HashAggExec<NoColumns>,
    memory: StatementMemory,
    seen: Arc<Seen>,
    entered: Receiver<()>,
    release: Sender<()>,
}

/// `SELECT COUNT(k) FROM child GROUP BY k` as a parallel HashAgg (4 partial
/// and 3 final workers) whose memory the statement tracker counts.
fn fixture(gate: usize, killable: bool, memory: StatementMemory) -> Fixture {
    let key = Column::new(1, long());
    let child_meta = ExecutorMeta::new(Schema::new(vec![key.clone()]), 1, ROWS, ROWS);
    let seen = Arc::new(Seen::default());
    let (entered_tx, entered) = bounded(1);
    let (release, release_rx) = bounded(1);
    let child = Child {
        meta: child_meta,
        seen: Arc::clone(&seen),
        gate,
        entered: entered_tx,
        release: release_rx,
        killable: killable.then(|| memory.clone()),
    };
    let count = |args| BaseCount {
        base: BaseAggFunc {
            args,
            ordinal: 0,
            ret_tp: long(),
        },
    };
    let partial: Box<dyn AggFunc> = Box::new(CountOriginal4Int(count(vec![Expression::Column(
        key.clone(),
    )])));
    let final_: Box<dyn AggFunc> = Box::new(CountPartial(count(vec![Expression::Column(
        Column::new(2, long()),
    )])));
    let exec = HashAggExec::new(
        ExecutorMeta::new(Schema::new(vec![Column::new(3, long())]), 2, ROWS, ROWS),
        Box::new(child),
        NoColumns,
        memory.clone(),
        HashAggExecBuild {
            partial_agg_funcs: vec![partial],
            final_agg_funcs: vec![final_],
            group_by_items: vec![Expression::Column(key)],
            default_val: None,
            is_unparallel_exec: false,
            has_distinct: false,
            partial_concurrency: 4,
            final_concurrency: 3,
            track_aggregate_memory_usage: true,
            enable_parallel_hashagg_spill: false,
        },
    );
    Fixture {
        exec,
        memory,
        seen,
        entered,
        release,
    }
}

impl Fixture {
    /// Go's first `Next` starts the fetcher and the workers; the test starts
    /// them without waiting for a result, as a parent that closes the
    /// aggregate before its first row does.
    fn start(&mut self) -> Receiver<AfFinalResult> {
        self.exec.open().unwrap();
        self.exec.prepared = true;
        self.exec.prepare_4_parallel_exec();
        self.exec
            .parallel
            .as_ref()
            .expect("the parallel path")
            .final_output_ch
            .clone()
    }

    /// The close on its own thread; the receiver gets the executor back.
    fn close_on_a_thread(
        self,
    ) -> (
        Receiver<(Result<(), ExecError>, HashAggExec<NoColumns>)>,
        StatementMemory,
        Arc<Seen>,
        Sender<()>,
    ) {
        let Fixture {
            mut exec,
            memory,
            seen,
            release,
            ..
        } = self;
        let (done_tx, done) = bounded(1);
        std::thread::spawn(move || {
            let result = exec.close();
            let _ = done_tx.send((result, exec));
        });
        (done, memory, seen, release)
    }
}

/// The checks every case ends with: no worker outlived the close, the child
/// was not used after its close, and the memory is all back.
fn assert_ended(
    output: &Receiver<AfFinalResult>,
    exec: &HashAggExec<NoColumns>,
    memory: &StatementMemory,
    seen: &Seen,
) {
    assert!(
        matches!(output.try_recv(), Err(TryRecvError::Disconnected)),
        "a worker or the fetcher outlived close"
    );
    assert_eq!(
        seen.misuse.load(SeqCst),
        0,
        "the child was used after or during its close"
    );
    assert!(seen.closed.load(SeqCst));
    assert!(
        seen.nexts.load(SeqCst) < CHUNKS / 10,
        "close read the child on: {} of {CHUNKS} chunks",
        seen.nexts.load(SeqCst)
    );
    // Nothing consumes after the close: check again a little later.
    for _ in 0..2 {
        assert_eq!(
            exec.mem_tracker.bytes_consumed(),
            0,
            "the aggregate's memory after close"
        );
        assert_eq!(
            memory.bytes_consumed(),
            0,
            "the statement's memory after close"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Joe's #45 item 1: the close stops the fetcher first and then waits. With
/// the fetcher inside a slow child `Next`, the close returns once that `Next`
/// returns, the child's remaining chunks unread, and no worker or fetcher
/// is left to consume memory or call the child after the close. Before the
/// fix the close cleared the tracker and returned while they still ran.
#[test]
fn close_stops_the_fetcher_and_waits_for_the_slow_child_next() {
    let mut fixture = fixture(3, false, StatementMemory::default());
    let output = fixture.start();
    fixture
        .entered
        .recv_timeout(LONG)
        .expect("the fetcher reaches the slow Next");
    let (done, memory, seen, release) = fixture.close_on_a_thread();
    assert!(
        done.recv_timeout(Duration::from_millis(200)).is_err(),
        "close returned while the fetcher was inside the child's Next"
    );
    release.send(()).unwrap();
    let (result, exec) = done
        .recv_timeout(LONG)
        .expect("close ends once the child's Next returns");
    result.unwrap();
    assert_ended(&output, &exec, &memory, &seen);
}

/// An action that blocks the first worker that crosses the limit, holding
/// the tracker's action lock, until the test releases it.
struct Stuck {
    base: BaseOomAction,
    entered: Sender<()>,
    release: Receiver<()>,
    once: AtomicBool,
}

impl ActionOnExceed for Stuck {
    fn action(&self, _: &Arc<Tracker>) {
        if !self.once.swap(true, SeqCst) {
            let _ = self.entered.send(());
            let _ = self.release.recv_timeout(LONG);
        }
    }
    fn set_fallback(&self, a: Option<ArcAction>) {
        self.base.set_fallback(a);
    }
    fn get_fallback(&self) -> Option<ArcAction> {
        self.base.get_fallback()
    }
    fn get_priority(&self) -> i64 {
        0
    }
    fn set_finished(&self) {
        self.base.set_finished();
    }
    fn is_finished(&self) -> bool {
        self.base.is_finished()
    }
}

/// Joe's #45 item 2: the close waits holding no lock a worker inside an
/// action needs. A worker crosses the limit and stays in the action, under
/// the tracker's action lock; the close, started meanwhile, waits for it and
/// ends once the action returns -- it takes neither the action lock nor a
/// row container's while it waits (its only blocking step is the receive on
/// `final_output_ch`).
#[test]
fn close_waits_for_a_worker_stuck_in_an_action_without_holding_its_lock() {
    let memory = StatementMemory::default();
    let (entered_tx, entered) = bounded(1);
    let (release, release_rx) = bounded(1);
    memory.session_tracker().set_bytes_limit(64 << 10);
    let stuck: ArcAction = Arc::new(Stuck {
        base: BaseOomAction::default(),
        entered: entered_tx,
        release: release_rx,
        once: AtomicBool::new(false),
    });
    memory.session_tracker().set_action_on_exceed(Some(stuck));
    // No gate: the child streams until a worker blocks in the action.
    let mut fixture = fixture(0, false, memory);
    let output = fixture.start();
    entered
        .recv_timeout(LONG)
        .expect("a worker crosses the limit");
    let (done, memory, seen, _) = fixture.close_on_a_thread();
    assert!(
        done.recv_timeout(Duration::from_millis(200)).is_err(),
        "close returned while a worker was inside the action"
    );
    release.send(()).unwrap();
    let (result, exec) = done
        .recv_timeout(LONG)
        .expect("close ends once the action returns");
    result.unwrap();
    assert_ended(&output, &exec, &memory, &seen);
}

/// Joe's #45 item 3: a KILL while the close waits on a child `Next` that
/// only a kill ends. The child returns the kill error, the fetcher and the
/// workers end, the close returns, and the memory is all back.
#[test]
fn a_kill_while_close_waits_ends_the_statement() {
    let mut fixture = fixture(3, true, StatementMemory::default());
    let output = fixture.start();
    fixture
        .entered
        .recv_timeout(LONG)
        .expect("the fetcher reaches the slow Next");
    let (done, memory, seen, _release) = fixture.close_on_a_thread();
    assert!(
        done.recv_timeout(Duration::from_millis(200)).is_err(),
        "close returned while the fetcher was inside the child's Next"
    );
    memory
        .sql_killer()
        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
    let (result, exec) = done.recv_timeout(LONG).expect("the kill ends the close");
    result.unwrap();
    assert!(memory.check().is_err(), "the statement stays killed");
    assert_ended(&output, &exec, &memory, &seen);
}
