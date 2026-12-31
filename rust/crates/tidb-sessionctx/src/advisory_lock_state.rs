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

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use tidb_txnkv::rpc::UnaryCancellation;

/// A backend failure while acquiring or inspecting an advisory lock.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AdvisoryLockError {
    /// The requested wait budget elapsed while another session held the lock.
    Timeout,
    /// The statement abandoned the pending lock acquisition.
    Cancelled,
    /// The storage lock manager detected a deadlock.
    Deadlock,
    /// The lock backend could not complete the operation.
    Internal(String),
}

impl fmt::Display for AdvisoryLockError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout => formatter.write_str("advisory lock wait timed out"),
            Self::Cancelled => formatter.write_str("Query execution was interrupted"),
            Self::Deadlock => formatter.write_str("advisory lock deadlock"),
            Self::Internal(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for AdvisoryLockError {}

impl AdvisoryLockError {
    /// The native SQL diagnostic. Timeout is a successful GET_LOCK value of 0.
    pub fn into_eval_error(self) -> Option<tidb_exprctx::EvalError> {
        let (code, message) = match self {
            Self::Timeout => return None,
            Self::Cancelled => (1317, "Query execution was interrupted".to_owned()),
            Self::Deadlock => (
                3058,
                "Deadlock found when trying to get user-level lock; try rolling back transaction/releasing locks and restarting lock acquisition.".to_owned(),
            ),
            Self::Internal(message) => (1105, message),
        };
        Some(tidb_exprctx::EvalError::AdvisoryLock { code, message })
    }
}

/// One acquired backend lock. Dropping it must release the physical lock.
pub trait AdvisoryLockLease: Send {
    /// Releases the physical lock now.
    fn release(self: Box<Self>);
}

/// The shared authority that arbitrates lock names between sessions.
pub trait AdvisoryLockService: Send + Sync {
    /// Acquires `name`, waiting at most `timeout`.
    fn acquire(
        &self,
        name: &str,
        timeout: Duration,
    ) -> Result<Box<dyn AdvisoryLockLease>, AdvisoryLockError>;

    /// Starts an acquisition whose wait is owned by the supplied caller.
    fn acquire_cancellable(
        &self,
        _name: &str,
        _timeout: Duration,
        _cancellation: &UnaryCancellation,
    ) -> Result<Box<dyn AdvisoryLockLease>, AdvisoryLockError> {
        Err(AdvisoryLockError::Internal(
            "this advisory lock service cannot interrupt a pending acquisition".to_owned(),
        ))
    }

    /// Returns whether some session currently owns `name`. Backends report an
    /// inspection failure as used, matching Go's `IsUsedAdvisoryLock`.
    fn is_used(&self, name: &str) -> bool;
}

#[derive(Debug, Default)]
struct LocalAdvisoryLocks {
    names: Mutex<HashSet<String>>,
    changed: Condvar,
}

/// Process-local backend used by the in-memory pipeline engine.
#[derive(Clone, Debug, Default)]
pub struct LocalAdvisoryLockService(Arc<LocalAdvisoryLocks>);

struct LocalAdvisoryLockLease {
    service: Arc<LocalAdvisoryLocks>,
    name: String,
}

impl Drop for LocalAdvisoryLockLease {
    fn drop(&mut self) {
        let mut names = self
            .service
            .names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if names.remove(&self.name) {
            self.service.changed.notify_all();
        }
    }
}

impl AdvisoryLockLease for LocalAdvisoryLockLease {
    fn release(self: Box<Self>) {
        drop(self);
    }
}

impl AdvisoryLockService for LocalAdvisoryLockService {
    fn acquire(
        &self,
        name: &str,
        timeout: Duration,
    ) -> Result<Box<dyn AdvisoryLockLease>, AdvisoryLockError> {
        let started = Instant::now();
        let mut names = self
            .0
            .names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while names.contains(name) {
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return Err(AdvisoryLockError::Timeout);
            }
            let (next, wait) = self
                .0
                .changed
                .wait_timeout(names, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            names = next;
            if wait.timed_out() && names.contains(name) {
                return Err(AdvisoryLockError::Timeout);
            }
        }
        names.insert(name.to_owned());
        Ok(Box::new(LocalAdvisoryLockLease {
            service: Arc::clone(&self.0),
            name: name.to_owned(),
        }))
    }

    fn is_used(&self, name: &str) -> bool {
        self.0
            .names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(name)
    }
}

struct HeldLock {
    references: usize,
    owner: u64,
    lease: Box<dyn AdvisoryLockLease>,
}

struct AdvisoryLockSessionState {
    service: Arc<dyn AdvisoryLockService>,
    owner: u64,
    closed: bool,
    held: HashMap<String, HeldLock>,
}

/// One SQL session's advisory-lock ownership and reference counts.
#[derive(Clone)]
pub struct AdvisoryLockSession(Arc<Mutex<AdvisoryLockSessionState>>);

/// A successful operation awaiting delivery to its original SQL session.
pub struct AdvisoryLockPermit {
    session: AdvisoryLockSession,
    name: String,
    lease: Option<Box<dyn AdvisoryLockLease>>,
}

impl AdvisoryLockPermit {
    /// Makes the acquired lock or reentrant reference visible to this session.
    /// A failed acceptance leaves a physical lease with the permit for rollback.
    pub fn accept(&mut self) -> Result<(), AdvisoryLockError> {
        let mut state = self
            .session
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.closed {
            return Err(AdvisoryLockError::Cancelled);
        }
        let owner = state.owner;
        let entry = state.held.entry(std::mem::take(&mut self.name));
        match (entry, self.lease.is_some()) {
            (std::collections::hash_map::Entry::Occupied(mut held), false) => {
                let held = held.get_mut();
                held.references = held.references.saturating_add(1);
            }
            (std::collections::hash_map::Entry::Vacant(slot), true) => {
                slot.insert(HeldLock {
                    references: 1,
                    owner,
                    lease: self.lease.take().unwrap(),
                });
            }
            _ => {
                return Err(AdvisoryLockError::Internal(
                    "advisory lock ownership changed before delivery".to_owned(),
                ))
            }
        }
        Ok(())
    }
}

impl Drop for AdvisoryLockPermit {
    fn drop(&mut self) {
        if let Some(lease) = self.lease.take() {
            lease.release();
        }
    }
}

impl fmt::Debug for AdvisoryLockSession {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        formatter
            .debug_struct("AdvisoryLockSession")
            .field("owner", &state.owner)
            .field("held", &state.held.len())
            .finish()
    }
}

impl Default for AdvisoryLockSession {
    fn default() -> Self {
        Self::new(Arc::new(LocalAdvisoryLockService::default()))
    }
}

impl AdvisoryLockSession {
    /// Whether this session owns any advisory lock, including recursive holds.
    #[must_use]
    pub fn has_locks(&self) -> bool {
        !self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).held.is_empty()
    }

    /// Creates session ownership over `service`.
    #[must_use]
    pub fn new(service: Arc<dyn AdvisoryLockService>) -> Self {
        Self(Arc::new(Mutex::new(AdvisoryLockSessionState {
            service,
            owner: 0,
            closed: false,
            held: HashMap::new(),
        })))
    }

    /// Sets the connection identifier reported by `IS_USED_LOCK` for locks
    /// owned by this session.
    pub fn set_owner(&self, owner: u64) {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .owner = owner;
    }

    /// Acquires or reference-increments `name`.
    pub fn acquire(&self, name: &str, timeout: Duration) -> Result<(), AdvisoryLockError> {
        let mut state = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.closed {
            return Err(AdvisoryLockError::Cancelled);
        }
        if let Some(held) = state.held.get_mut(name) {
            held.references = held.references.saturating_add(1);
            return Ok(());
        }
        let lease = state.service.acquire(name, timeout)?;
        let owner = state.owner;
        state.held.insert(
            name.to_owned(),
            HeldLock {
                references: 1,
                owner,
                lease,
            },
        );
        Ok(())
    }

    /// Starts an interruptible backend acquisition using the originating
    /// statement's SQL killer. Ownership requires a later acknowledgement.
    pub fn start_wait(
        &self,
        killer: Arc<tidb_sqlkiller::SqlKiller>,
        name: String,
        timeout: Duration,
    ) -> Result<crate::AdvisoryLockFuture, AdvisoryLockError> {
        crate::advisory_lock_wait::start_advisory_lock(self.clone(), killer, name, timeout)
    }

    /// Waits outside the session state mutex and leaves the grant unpublished.
    pub fn acquire_pending(
        &self,
        name: String,
        timeout: Duration,
        cancellation: &UnaryCancellation,
    ) -> Result<AdvisoryLockPermit, AdvisoryLockError> {
        if cancellation.is_cancelled() {
            return Err(AdvisoryLockError::Cancelled);
        }
        let service = {
            let state = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.closed {
                return Err(AdvisoryLockError::Cancelled);
            }
            (!state.held.contains_key(&name)).then(|| Arc::clone(&state.service))
        };
        let lease = service
            .map(|service| service.acquire_cancellable(&name, timeout, cancellation))
            .transpose()?;
        Ok(AdvisoryLockPermit {
            session: self.clone(),
            name,
            lease,
        })
    }

    /// Returns the source-visible owner: this connection's id, `1` for a
    /// different owner, or `None` when the name is free.
    pub fn owner(&self, name: &str) -> Option<u64> {
        let state = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(held) = state.held.get(name) {
            return Some(held.owner);
        }
        state.service.is_used(name).then_some(1)
    }

    /// Decrements this session's reference count, releasing at zero.
    #[must_use]
    pub fn release(&self, name: &str) -> bool {
        let lease = {
            let mut state = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(held) = state.held.get_mut(name) else {
                return false;
            };
            held.references -= 1;
            if held.references > 0 {
                return true;
            }
            state.held.remove(name).map(|held| held.lease)
        };
        if let Some(lease) = lease {
            lease.release();
        }
        true
    }

    /// Releases every unique lock and returns the total reference count.
    pub fn release_all(&self) -> usize {
        self.drain(false)
    }

    /// Retires the session's lock ownership and rejects any late grant.
    pub fn close(&self) {
        self.drain(true);
    }

    fn drain(&self, close: bool) -> usize {
        let held = {
            let mut state = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.closed |= close;
            std::mem::take(&mut state.held)
        };
        let count = held.values().map(|lock| lock.references).sum();
        for lock in held.into_values() {
            lock.lease.release();
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn references_and_cross_session_contention_share_one_authority() {
        let service: Arc<dyn AdvisoryLockService> = Arc::new(LocalAdvisoryLockService::default());
        let first = AdvisoryLockSession::new(Arc::clone(&service));
        let second = AdvisoryLockSession::new(service);
        first.set_owner(42);
        second.set_owner(7);

        first.acquire("a", Duration::ZERO).unwrap();
        first.acquire("a", Duration::ZERO).unwrap();
        assert_eq!(first.owner("a"), Some(42));
        assert_eq!(second.owner("a"), Some(1));
        assert_eq!(
            second.acquire("a", Duration::ZERO),
            Err(AdvisoryLockError::Timeout)
        );
        assert!(first.release("a"));
        assert_eq!(second.owner("a"), Some(1));
        assert_eq!(first.release_all(), 1);
        second.acquire("a", Duration::ZERO).unwrap();
    }

    #[test]
    fn a_waiting_local_session_wakes_when_the_owner_releases() {
        let service = Arc::new(LocalAdvisoryLockService::default());
        let held = service.acquire("a", Duration::ZERO).unwrap();
        let waiter = {
            let service = Arc::clone(&service);
            std::thread::spawn(move || {
                let acquired = service
                    .acquire("a", Duration::from_secs(1))
                    .expect("the waiter acquires");
                acquired.release();
            })
        };

        std::thread::sleep(Duration::from_millis(20));
        held.release();
        waiter.join().unwrap();
        assert!(!service.is_used("a"));
    }

    #[test]
    fn each_lock_keeps_the_connection_id_captured_at_acquisition() {
        let session = AdvisoryLockSession::default();
        session.set_owner(42);
        session.acquire("first", Duration::ZERO).unwrap();
        session.set_owner(7);
        session.acquire("second", Duration::ZERO).unwrap();

        assert_eq!(session.owner("first"), Some(42));
        assert_eq!(session.owner("second"), Some(7));
    }
}
