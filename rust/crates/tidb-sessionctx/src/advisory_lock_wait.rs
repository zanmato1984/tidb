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
// See the License for the specific language governing permissions and
// limitations under the License.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use crate::advisory_lock_state::{AdvisoryLockError, AdvisoryLockPermit, AdvisoryLockSession};
use futures::channel::oneshot;
use tidb_sqlkiller::{KillSignal, SqlKiller};
use tidb_txnkv::rpc::UnaryCancellation;

// The synchronous storage driver runs on these workers. Retain the slot
// across native rollback, including cleanup of an undelivered permit.
const MAX_ADVISORY_LOCK_WORKERS: usize = 32;
static ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);

struct WorkerSlot<'a>(&'a AtomicUsize);

impl<'a> WorkerSlot<'a> {
    fn try_reserve(active: &'a AtomicUsize) -> Result<Self, AdvisoryLockError> {
        active
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |active| {
                (active < MAX_ADVISORY_LOCK_WORKERS).then_some(active + 1)
            })
            .map(|_| Self(active))
            .map_err(|_| {
                AdvisoryLockError::Internal("too many concurrent advisory lock waits".to_owned())
            })
    }
}

impl Drop for WorkerSlot<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

struct AttemptState {
    permit: Option<AdvisoryLockPermit>,
    finished: bool,
}

struct Attempt {
    state: Mutex<AttemptState>,
    changed: Condvar,
    cancellation: UnaryCancellation,
}

impl Attempt {
    fn run(
        &self,
        locks: AdvisoryLockSession,
        name: String,
        timeout: Duration,
        ready: oneshot::Sender<Result<(), AdvisoryLockError>>,
    ) {
        let permit = match locks.acquire_pending(name, timeout, &self.cancellation) {
            Ok(permit) => permit,
            Err(error) => {
                let _ = ready.send(Err(error));
                return;
            }
        };
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.finished {
            drop(state);
            let _ = ready.send(Err(AdvisoryLockError::Cancelled));
            return;
        }
        state.permit = Some(permit);
        drop(state);
        let delivered = ready.send(Ok(())).is_ok();
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mut state = self
            .changed
            .wait_while(state, |state| delivered && !state.finished)
            .unwrap_or_else(PoisonError::into_inner);
        // Rollback may run native SQL. Keep it on the worker even when
        // cancellation happened after the grant reached the future.
        let discarded = state.permit.take();
        drop(state);
        drop(discarded);
    }
}

/// Ownership held by an external GET_LOCK call until the SQL value is accepted.
pub struct AdvisoryLockAcknowledgement {
    attempt: Arc<Attempt>,
    killer: Arc<SqlKiller>,
}

impl AdvisoryLockAcknowledgement {
    /// Transfers the grant into the originating session before the next
    /// scalar is evaluated. KILL winning the check leaves rollback to the worker.
    pub fn accept(self) -> Result<(), AdvisoryLockError> {
        let mut state = self
            .attempt
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if state.finished || self.killer.get_kill_signal() != KillSignal::UnspecifiedKillSignal {
            return Err(AdvisoryLockError::Cancelled);
        }
        state
            .permit
            .as_mut()
            .ok_or_else(|| AdvisoryLockError::Internal("missing advisory lock grant".to_owned()))?
            .accept()?;
        state.finished = true;
        self.attempt.changed.notify_one();
        Ok(())
    }
}

impl Drop for AdvisoryLockAcknowledgement {
    fn drop(&mut self) {
        let mut state = self
            .attempt
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !state.finished {
            state.finished = true;
            self.attempt.cancellation.cancel();
            self.attempt.changed.notify_one();
        }
    }
}

/// A cancellable native lock acquisition with no borrowed statement state.
pub type AdvisoryLockFuture = Pin<
    Box<
        dyn Future<Output = Result<AdvisoryLockAcknowledgement, AdvisoryLockError>>
            + Send
            + 'static,
    >,
>;

/// Starts the host wait for an already converted name and timeout.
pub(crate) fn start_advisory_lock(
    locks: AdvisoryLockSession,
    killer: Arc<SqlKiller>,
    name: String,
    timeout: Duration,
) -> Result<AdvisoryLockFuture, AdvisoryLockError> {
    if killer.get_kill_signal() != KillSignal::UnspecifiedKillSignal {
        return Err(AdvisoryLockError::Cancelled);
    }
    let slot = WorkerSlot::try_reserve(&ACTIVE_WORKERS)?;
    let attempt = Arc::new(Attempt {
        state: Mutex::new(AttemptState {
            permit: None,
            finished: false,
        }),
        changed: Condvar::new(),
        cancellation: UnaryCancellation::new(),
    });
    let acknowledgement = AdvisoryLockAcknowledgement {
        attempt: Arc::clone(&attempt),
        killer,
    };
    let (ready, result) = oneshot::channel();
    std::thread::Builder::new()
        .name("tidb-advisory-lock".to_owned())
        .spawn(move || {
            let _slot = slot;
            attempt.run(locks, name, timeout, ready);
        })
        .map_err(|error| AdvisoryLockError::Internal(error.to_string()))?;

    Ok(Box::pin(async move {
        result.await.map_err(|_| {
            AdvisoryLockError::Internal("the advisory lock worker exited".to_owned())
        })??;
        Ok(acknowledgement)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhausted_worker_slots_are_reusable_after_cleanup() {
        let active = AtomicUsize::new(0);
        let mut slots = (0..MAX_ADVISORY_LOCK_WORKERS)
            .map(|_| WorkerSlot::try_reserve(&active).unwrap())
            .collect::<Vec<_>>();
        assert!(WorkerSlot::try_reserve(&active).is_err());
        slots.pop();
        slots.push(WorkerSlot::try_reserve(&active).unwrap());
        drop(slots);
        assert_eq!(active.load(Ordering::Relaxed), 0);
    }
}
