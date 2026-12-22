//! Only invoked in the explicit retain-first oracle mode of a disposable
//! server. The ordinary route never retains a result beyond the Chunk write.
use std::sync::{Arc, Mutex, Weak};

use arrow_array::Int64Array;
use tidb_memory::Tracker;
use tidb_variable::mem_quota::{StatementLifetime, StatementMemory};

use super::ExecError;

struct Held {
    alias: Int64Array,
    old: Arc<Tracker>,
    session: Arc<Tracker>,
    lifetime: Weak<StatementLifetime>,
}

enum Tap {
    Empty,
    Held(Held),
    Done,
}

static TAP: Mutex<Tap> = Mutex::new(Tap::Empty);

pub(super) fn capture(statement: &StatementMemory, counts: &Int64Array) {
    let mut tap = TAP.lock().unwrap();
    if matches!(*tap, Tap::Empty) && counts.len() >= 2 {
        *tap = Tap::Held(Held {
            alias: counts.slice(1, 1),
            old: Arc::clone(statement.stmt_tracker()),
            session: Arc::clone(statement.session_tracker()),
            lifetime: Arc::downgrade(&statement.lifetime),
        });
    }
}

pub(super) fn release_from_next_statement(statement: &StatementMemory) -> Result<(), ExecError> {
    let held = {
        let mut tap = TAP.lock().unwrap();
        let Tap::Held(held) = &*tap else {
            return Ok(());
        };
        if !Arc::ptr_eq(&held.session, statement.session_tracker()) {
            return Ok(());
        }
        let Tap::Held(held) = std::mem::replace(&mut *tap, Tap::Done) else {
            unreachable!()
        };
        held
    };
    if held
        .lifetime
        .upgrade()
        .is_some_and(|old| !old.is_finished())
        || Arc::ptr_eq(&held.old, statement.stmt_tracker())
    {
        return Err(ExecError::internal(
            "previous COUNT statement is still active",
        ));
    }
    let old_before = held.old.bytes_consumed();
    let new_before = statement.stmt_tracker().bytes_consumed();
    let session_before = held.session.bytes_consumed();
    let origin = std::thread::current().id();
    let (value, released_by) = std::thread::spawn(move || {
        let value = held.alias.value(0);
        drop(held.alias);
        (value, std::thread::current().id())
    })
    .join()
    .map_err(|_| ExecError::internal("retained slice drop failed"))?;
    let old_after = held.old.bytes_consumed();
    let new_after = statement.stmt_tracker().bytes_consumed();
    if old_before <= 8
        || old_after != 0
        || new_before != new_after
        || session_before != held.session.bytes_consumed()
    {
        return Err(ExecError::internal(
            "retained COUNT slice refunded the wrong native account",
        ));
    }
    #[cfg(test)]
    crate::host_parity::retained(
        old_before,
        old_after,
        new_before,
        new_after,
        value,
        origin != released_by,
    );

    eprintln!(
        "TiForth retained slice old_before={old_before} old_after={old_after} new_before={new_before} new_after={new_after} value={value}"
    );
    Ok(())
}
