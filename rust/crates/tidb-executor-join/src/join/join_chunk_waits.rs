//! Which statements have an IndexHashJoin inner worker waiting for its join
//! chunk back (Go `getNewJoinResult`), for tests that must Close while one
//! waits. Off until a test watches a statement; a watched statement is
//! named by its statement tracker.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use tidb_memory::Tracker;

static WATCHING: AtomicBool = AtomicBool::new(false);

/// `(statement tracker address, inner workers waiting now)`.
static WAITING: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn key(statement: &Arc<Tracker>) -> usize {
    Arc::as_ptr(statement) as usize
}

fn waiting() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
    WAITING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Counts `statement`'s waiting inner workers while it lives.
pub struct Watch(Arc<Tracker>);

impl Watch {
    pub fn new(statement: &Arc<Tracker>) -> Self {
        watch(statement);
        Self(Arc::clone(statement))
    }

    /// The statement's inner workers waiting for a join chunk now.
    pub fn count(&self) -> usize {
        count(&self.0)
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        unwatch(&self.0);
    }
}

fn watch(statement: &Arc<Tracker>) {
    let mut waiting = waiting();
    if !waiting.iter().any(|(k, _)| *k == key(statement)) {
        waiting.push((key(statement), 0));
    }
    WATCHING.store(true, Ordering::SeqCst);
}

fn unwatch(statement: &Arc<Tracker>) {
    let mut waiting = waiting();
    waiting.retain(|(k, _)| *k != key(statement));
    if waiting.is_empty() {
        WATCHING.store(false, Ordering::SeqCst);
    }
}

fn count(statement: &Arc<Tracker>) -> usize {
    waiting()
        .iter()
        .find(|(k, _)| *k == key(statement))
        .map_or(0, |(_, n)| *n)
}

/// Counts one waiting worker of `statement` while it lives.
pub(super) struct Waiting(Option<usize>);

impl Waiting {
    pub(super) fn enter(statement: &Arc<Tracker>) -> Self {
        if !WATCHING.load(Ordering::SeqCst) {
            return Self(None);
        }
        let mut waiting = waiting();
        match waiting.iter_mut().find(|(k, _)| *k == key(statement)) {
            Some((k, n)) => {
                *n += 1;
                Self(Some(*k))
            }
            None => Self(None),
        }
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        if let Some(key) = self.0 {
            if let Some((_, n)) = waiting().iter_mut().find(|(k, _)| *k == key) {
                *n -= 1;
            }
        }
    }
}
