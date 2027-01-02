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

//! What a statement's memory holds for TiForth: its account, which charges
//! and releases the statement tracker from any goroutine, and its switch.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Weak};

// A charge can run an action that suspends its goroutine, so the locks held
// around it are the runtime's.
use tidb_goruntime::sync::{Mutex, RwLock, RwLockWriteGuard};
use tidb_memory::Tracker;

use crate::mem_quota::StatementMemory;

/// The node's settings a statement keeps for TiForth.
#[derive(Clone)]
pub(crate) struct TiForthSettings {
    /// The host switch, or why its value is malformed.
    pub(crate) enabled: Result<bool, String>,
    /// The query's quota when reaching it only logs and the memory
    /// arbitrator does not count the statement.
    pub(crate) log_quota: Option<i64>,
}

/// Per-statement allowance for optional encoded spill buffers.
pub const SPILL_BUFFER_BUDGET_BYTES: usize = 256 * 1024;

/// An original statement tracker and the lock shared with its native detach.
///
/// Charges and releases hold the gate shared: they only add to and take from
/// the tracker's atomic counters, so the statement's threads (its writer and
/// the goroutines running its steps) do not wait for each other.
/// Retirement holds it exclusively: no charge or release walks the tracker's
/// parent links while the native detach rewrites them.
pub struct TiForthStatementAccount {
    tracker: Arc<Tracker>,
    gate: RwLock<()>,
    spill_buffers: AtomicUsize,
    /// Set with the first of `kept`.
    keeps: AtomicBool,
    kept: Mutex<Vec<Weak<dyn KeptReserve>>>,
}

/// The reserve of an operator that opens again and again, such as the inner
/// side of an Apply: charged between two openings, for the next one. A charge
/// that would reach a limit takes back those of the whole statement first.
pub trait KeptReserve: Send + Sync {
    fn give_back(&self);
}

impl TiForthStatementAccount {
    pub(crate) fn retire(&self) -> RwLockWriteGuard<'_, ()> {
        self.gate
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    /// A native retained charge or release, ordered with statement retirement.
    pub fn with_tracker<R>(&self, f: impl FnOnce(&Arc<Tracker>) -> R) -> R {
        let _guard = self
            .gate
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&self.tracker)
    }
    /// As `with_tracker`, with no other charge or release of this statement
    /// meanwhile: for a charge that changes a limit around itself.
    pub fn with_tracker_alone<R>(&self, f: impl FnOnce(&Arc<Tracker>) -> R) -> R {
        let _guard = self.retire();
        f(&self.tracker)
    }

    /// Check and charge optional storage without racing other retained
    /// charges of the statement or waiting for its tracker to become free.
    pub fn try_with_tracker_alone<R>(&self, f: impl FnOnce(&Arc<Tracker>) -> R) -> Option<R> {
        let _guard = self.gate.try_write().ok()?;
        Some(f(&self.tracker))
    }

    /// Lets a charge near a limit take `reserve` back.
    pub fn keep_reserve(&self, reserve: Weak<dyn KeptReserve>) {
        let mut kept = self
            .kept
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kept.retain(|reserve| reserve.strong_count() != 0);
        kept.push(reserve);
        self.keeps.store(true, SeqCst);
    }

    /// Whether an operator of the statement ever kept a reserve.
    pub fn keeps_reserves(&self) -> bool {
        self.keeps.load(SeqCst)
    }

    /// Not to be called inside [`Self::with_tracker`]: the reserves are
    /// released through it.
    pub fn return_kept_reserves(&self) {
        if !self.keeps_reserves() {
            return;
        }
        let kept: Vec<_> = {
            let kept = self.kept.lock();
            let kept = kept.unwrap_or_else(std::sync::PoisonError::into_inner);
            kept.iter().filter_map(Weak::upgrade).collect()
        };
        for reserve in kept {
            reserve.give_back();
        }
    }

    /// All spill runs and outstanding I/O share the original statement's
    /// allowance for optional encoded buffers.
    pub fn reserve_spill_buffer(self: &Arc<Self>, bytes: usize) -> Option<SpillBufferPermit> {
        self.spill_buffers
            .try_update(SeqCst, SeqCst, |used| {
                used.checked_add(bytes)
                    .filter(|total| *total <= SPILL_BUFFER_BUDGET_BYTES)
            })
            .ok()?;
        Some(SpillBufferPermit {
            account: self.clone(),
            bytes,
        })
    }
}

/// One buffer of the allowance, returned on drop.
pub struct SpillBufferPermit {
    account: Arc<TiForthStatementAccount>,
    bytes: usize,
}

impl Drop for SpillBufferPermit {
    fn drop(&mut self) {
        self.account.spill_buffers.fetch_sub(self.bytes, SeqCst);
    }
}

impl StatementMemory {
    /// Name one unlabeled fixture build. The executor unit binary links the
    /// executor twice, but both builders share this statement implementation.
    /// Keeping the counter here prevents two plans from claiming the same ID.
    pub fn next_route_subject() -> Arc<str> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        Arc::from(format!("host-{}:{id}", std::process::id()))
    }

    /// Embedded clients may run a statement without the node's config loader.
    pub fn check_tiforth_config(&self) -> Result<(), String> {
        self.tiforth
            .enabled
            .as_ref()
            .map(|_| ())
            .map_err(Clone::clone)
    }

    /// The host switch, including when no operator is eligible on this plan.
    #[must_use]
    pub fn tiforth_enabled(&self) -> bool {
        matches!(self.tiforth.enabled, Ok(true))
    }

    /// This statement with its TiForth switch `enabled`, for a test that
    /// compares both engines in one process.
    #[cfg(any(test, feature = "test-util"))]
    #[must_use]
    pub fn with_tiforth_enabled(self, enabled: bool) -> Self {
        let mut parts = self.into_parts();
        Arc::make_mut(&mut parts).tiforth.enabled = Ok(enabled);
        Self::from_parts(parts)
    }

    /// Capture this specific statement. A block holds the account, not a
    /// StatementMemory clone: its lifetime cannot delay native query teardown.
    pub fn tiforth_account(&self) -> Arc<TiForthStatementAccount> {
        Arc::clone(self.lifetime.retained.get_or_init(|| {
            Arc::new(TiForthStatementAccount {
                tracker: Arc::clone(self.stmt_tracker()),
                gate: RwLock::new(()),
                spill_buffers: AtomicUsize::new(0),
                keeps: AtomicBool::new(false),
                kept: Mutex::default(),
            })
        }))
    }

    /// LOG may admit optional spill buffers past the original query quota.
    /// Other trackers and actively arbitrated statements keep their prechecks.
    pub fn allows_spill_buffer_past_query_quota(&self, tracker: &Arc<Tracker>) -> bool {
        self.tiforth.log_quota == Some(tracker.get_bytes_limit())
            && Arc::ptr_eq(tracker, self.session_tracker())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem_quota::StatementMemory;
    use std::sync::mpsc;
    use std::time::Duration;
    use tidb_vardef::OomAction;

    const WAIT: Duration = Duration::from_secs(10);
    // Long enough for a waiting thread to have got past an unheld gate.
    const HELD: Duration = Duration::from_millis(200);

    /// A thread inside `with_tracker` until `leave` is sent.
    fn charge_in_flight(
        account: &Arc<TiForthStatementAccount>,
    ) -> (mpsc::Sender<()>, std::thread::JoinHandle<()>) {
        let (inside, entered) = mpsc::channel();
        let (leave, left) = mpsc::channel::<()>();
        let account = Arc::clone(account);
        let holder = std::thread::spawn(move || {
            account.with_tracker(|tracker| {
                tracker.consume(64).unwrap();
                inside.send(()).unwrap();
                left.recv().unwrap();
                tracker.release(64);
            });
        });
        entered
            .recv_timeout(WAIT)
            .expect("the first charge entered");
        (leave, holder)
    }

    // B1c: the charges and releases of one statement do not wait for each
    // other (its writer and the host workers running its steps charge at
    // once); a charge alone does wait for them, and so does retirement.
    #[test]
    fn charges_share_the_gate_and_a_charge_alone_and_retirement_wait() {
        let statement = StatementMemory::new(-1, OomAction::Cancel, 1);
        let account = statement.tiforth_account();
        let (leave, holder) = charge_in_flight(&account);

        let (charged, done) = mpsc::channel();
        let other = Arc::clone(&account);
        std::thread::spawn(move || {
            other.with_tracker(|tracker| {
                tracker.consume(8).unwrap();
                tracker.release(8);
            });
            charged.send(()).unwrap();
        });
        done.recv_timeout(WAIT)
            .expect("a charge waited for another charge of its statement");

        let (alone_done, alone) = mpsc::channel();
        let other = Arc::clone(&account);
        let alone_thread = std::thread::spawn(move || {
            other.with_tracker_alone(|_| ());
            alone_done.send(()).unwrap();
        });
        assert!(
            alone.recv_timeout(HELD).is_err(),
            "a charge alone ran beside another charge"
        );
        leave.send(()).unwrap();
        holder.join().unwrap();
        alone.recv_timeout(WAIT).expect("the charge alone ran");
        alone_thread.join().unwrap();

        let (leave, holder) = charge_in_flight(&account);
        let (retired_done, retired) = mpsc::channel();
        let ending = statement.clone();
        let retiring = std::thread::spawn(move || {
            ending.finish_statement();
            retired_done.send(()).unwrap();
        });
        assert!(
            retired.recv_timeout(HELD).is_err(),
            "the statement retired during a charge"
        );
        leave.send(()).unwrap();
        holder.join().unwrap();
        retired.recv_timeout(WAIT).expect("the statement retired");
        retiring.join().unwrap();
        assert!(statement.is_finished());
        assert_eq!(account.tracker.bytes_consumed(), 0);
    }
}
