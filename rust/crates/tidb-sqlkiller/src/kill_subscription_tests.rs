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

use super::*;
use crossbeam_channel::{bounded, RecvTimeoutError, TryRecvError};

const TIMEOUT: Duration = Duration::from_secs(5);

#[test]
fn retained_statement_cannot_cancel_or_reset_its_successor() {
    let query = QueryCancellation::default();
    let killer = Arc::new(SqlKiller::default());
    let stale = query.begin(Arc::clone(&killer));
    let current = query.begin(Arc::clone(&killer));
    current.reset();
    let (sent, received) = bounded(2);
    let _subscription =
        killer.subscribe_kill(move |error| sent.send(error.to_sql_error()).unwrap());

    stale.cancel();
    assert!(!query.requested());
    assert!(killer.handle_signal().is_none());
    assert!(matches!(received.try_recv(), Err(TryRecvError::Empty)));

    current.cancel_with(KillSignal::MaxExecTimeExceeded);
    let expected = exeerrors::ERR_MAX_EXEC_TIME_EXCEEDED.to_sql_error();
    assert_eq!(received.try_recv().unwrap(), expected);
    stale.reset();
    drop(stale);
    assert!(query.requested());
    assert_eq!(killer.handle_signal().unwrap().to_sql_error(), expected);
    current.reset();
    assert!(!query.requested());
    assert!(killer.handle_signal().is_none());
}

#[test]
fn statement_callback_can_open_a_new_generation_before_old_delivery_finishes() {
    let query = QueryCancellation::default();
    let killer = Arc::new(SqlKiller::default());
    let stale = query.begin(Arc::clone(&killer));
    let (reopened, current) = bounded(1);
    let (sent, received) = bounded(2);
    let observed_query = query.clone();
    let observed_killer = Arc::clone(&killer);
    let _first = killer.subscribe_kill(move |error| {
        assert_eq!(
            error.to_sql_error(),
            exeerrors::ERR_QUERY_INTERRUPTED.to_sql_error()
        );
        assert!(observed_query.0.try_lock().is_ok());
        assert!(observed_query.requested());
        let statement = observed_query.begin(Arc::clone(&observed_killer));
        statement.reset();
        let sent = sent.clone();
        let subscription =
            observed_killer.subscribe_kill(move |error| sent.send(error.to_sql_error()).unwrap());
        reopened.send((statement, subscription)).unwrap();
    });
    let _old = killer.subscribe_kill(|_| panic!("reset must retire queued callbacks"));

    stale.cancel();
    let (statement, _fresh) = current.try_recv().unwrap();
    assert!(!query.requested());
    assert!(killer.handle_signal().is_none());
    assert!(matches!(received.try_recv(), Err(TryRecvError::Empty)));
    statement.cancel_with(KillSignal::MaxExecTimeExceeded);
    assert_eq!(
        received.try_recv().unwrap(),
        exeerrors::ERR_MAX_EXEC_TIME_EXCEEDED.to_sql_error()
    );
}

#[test]
fn statement_reset_releases_query_state_before_dropping_or_waiting_for_callbacks() {
    struct OnRetire {
        query: QueryCancellation,
        killer: Arc<SqlKiller>,
        retired: Sender<Option<bool>>,
    }
    impl Drop for OnRetire {
        fn drop(&mut self) {
            let unlocked =
                self.query.0.try_lock().is_ok() && self.killer.kill_event.state.try_lock().is_ok();
            self.retired
                .send(unlocked.then(|| self.query.requested()))
                .unwrap();
        }
    }

    let query = QueryCancellation::default();
    let killer = Arc::new(SqlKiller::default());
    let statement = query.begin(Arc::clone(&killer));
    let (entered, running) = bounded(1);
    let (retired, retirement) = bounded(1);
    let observing = query.clone();
    let _running = killer.subscribe_kill(move |_| {
        entered.send(()).unwrap();
        assert_eq!(retirement.recv_timeout(TIMEOUT).unwrap(), Some(false));
        // Reset is fencing this invocation. It must leave the query state accessible.
        assert!(observing.0.try_lock().is_ok());
        assert!(!observing.requested());
    });
    let capture = OnRetire {
        query: query.clone(),
        killer: Arc::clone(&killer),
        retired,
    };
    let _queued = killer.subscribe_kill(move |_| {
        let _ = &capture;
        panic!("the waiting reset must retire this callback");
    });

    thread::scope(|scope| {
        scope.spawn(|| statement.cancel());
        running.recv_timeout(TIMEOUT).unwrap();
        statement.reset();
    });
    assert!(killer.handle_signal().is_none());
}

#[cfg(feature = "failpoints")]
#[test]
fn validated_kill_cannot_land_after_the_next_commands_reset_and_subscription() {
    let query = QueryCancellation::default();
    let killer = Arc::new(SqlKiller::default());
    let stale = query.begin(Arc::clone(&killer));
    let (paused, validated) = bounded(1);
    let (resume, proceed) = bounded(1);
    let (finished, cancelled) = bounded(1);
    let sending_thread = thread::current().id();
    let _pause =
        tidb_failpoint::enable_call_for_test("tidb-sqlkiller/test/beforeInstallKill", move |_| {
            if thread::current().id() == sending_thread {
                paused.send(()).unwrap();
                proceed.recv_timeout(TIMEOUT).unwrap();
            }
        });

    thread::scope(|scope| {
        scope.spawn(|| {
            validated.recv_timeout(TIMEOUT).unwrap();
            // The sender is parked immediately before installing its native signal.
            // If its validation lock was released early, force the entire next
            // command to open before letting that old sender continue.
            let protected = match query.0.try_lock() {
                Ok(state) => {
                    assert!(state.requested);
                    false
                }
                Err(std::sync::TryLockError::WouldBlock) => true,
                Err(error) => panic!("{error}"),
            };
            if protected {
                resume.send(()).unwrap();
            }
            let fresh = query.begin(Arc::clone(&killer));
            fresh.reset();
            let (sent, received) = bounded(2);
            let _fresh =
                killer.subscribe_kill(move |error| sent.send(error.to_sql_error()).unwrap());
            if !protected {
                resume.send(()).unwrap();
            }
            cancelled.recv_timeout(TIMEOUT).unwrap();
            assert!(!query.requested());
            assert_eq!(
                received.try_recv().ok(),
                None,
                "old KILL reached the new subscriber"
            );
            assert!(killer.handle_signal().is_none());
            fresh.cancel_with(KillSignal::MaxExecTimeExceeded);
            assert_eq!(
                received.try_recv().unwrap(),
                exeerrors::ERR_MAX_EXEC_TIME_EXCEEDED.to_sql_error()
            );
        });
        stale.cancel();
        finished.send(()).unwrap();
    });
}

#[test]
fn both_senders_deliver_the_first_native_error_once_including_late_subscribers() {
    for plain_first in [true, false] {
        let killer = SqlKiller::default();
        killer.conn_id.store(41, SeqCst);
        let (errors, received) = bounded(8);
        let first = errors.clone();
        let _subscription =
            killer.subscribe_kill(move |error| first.send(error.to_sql_error()).unwrap());
        assert!(matches!(received.try_recv(), Err(TryRecvError::Empty)));

        if plain_first {
            killer.send_kill_signal(KillSignal::QueryInterrupted);
        } else {
            killer.send_kill_signal_with_reason(KillSignal::KilledByMemArbitrator, "first grant");
        }
        let expected = killer.handle_signal().unwrap().to_sql_error();
        assert_eq!(received.try_recv().unwrap(), expected);
        // The native event's description and connection ID can subsequently change.
        killer.conn_id.store(42, SeqCst);
        killer.send_kill_signal_with_reason(KillSignal::KilledByMemArbitrator, "second grant");
        killer.send_kill_signal(KillSignal::MaxExecTimeExceeded);
        let _late = killer.subscribe_kill(move |error| errors.send(error.to_sql_error()).unwrap());
        assert_eq!(received.try_recv().unwrap(), expected);
        killer.reset();
        killer.send_kill_signal(KillSignal::QueryInterrupted);
        assert!(received.try_recv().is_err());
    }
}

#[test]
fn reset_and_normal_teardown_release_dormant_registrations() {
    let killer = SqlKiller::default();
    for _ in 0..32 {
        drop(killer.subscribe_kill(|_| panic!("dropped callback was notified")));
    }
    assert!(lock_unpoison(&killer.kill_event.state).callbacks.is_empty());
    let capture = Arc::new(());
    let weak = Arc::downgrade(&capture);
    let stale = killer.subscribe_kill(move |_| {
        let _ = &capture;
        panic!("reset is not a kill");
    });
    killer.reset();
    assert!(weak.upgrade().is_none());
    let (sent, received) = bounded(1);
    let _fresh = killer.subscribe_kill(move |error| sent.send(error.to_sql_error().code).unwrap());
    drop(stale);
    killer.send_kill_signal(KillSignal::QueryInterrupted);
    assert_eq!(
        received.try_recv().unwrap(),
        exeerrors::ERR_QUERY_INTERRUPTED.to_sql_error().code
    );
}

#[test]
fn reentrant_callback_can_drop_its_token_and_reset_before_another_callback_starts() {
    let killer = Arc::new(SqlKiller::default());
    let slot = Arc::new(Mutex::new(None::<KillSubscription>));
    let own_token = Arc::clone(&slot);
    let observer = Arc::clone(&killer);
    let (sent, received) = bounded(1);
    *lock_unpoison(&slot) = Some(killer.subscribe_kill(move |error| {
        assert!(observer.kill_event.state.try_lock().is_ok());
        drop(lock_unpoison(&own_token).take());
        let late_sent = sent.clone();
        let _late =
            observer.subscribe_kill(move |late| late_sent.send(late.to_sql_error()).unwrap());
        observer.reset();
        assert_eq!(
            error.to_sql_error().code,
            exeerrors::ERR_QUERY_INTERRUPTED.to_sql_error().code
        );
    }));
    let _retired = killer.subscribe_kill(|_| panic!("reset retired the queued callback"));
    killer.send_kill_signal(KillSignal::QueryInterrupted);
    assert!(lock_unpoison(&slot).is_none());
    assert_eq!(
        received.try_recv().unwrap().code,
        exeerrors::ERR_QUERY_INTERRUPTED.to_sql_error().code
    );
    assert_eq!(killer.get_kill_signal(), KillSignal::UnspecifiedKillSignal);
    killer.send_kill_signal(KillSignal::MaxExecTimeExceeded);
}

#[test]
fn concurrent_drop_and_reset_fence_a_running_callback() {
    for reset in [false, true] {
        let killer = SqlKiller::default();
        let (entered, running) = bounded(1);
        let (release, resume) = bounded(1);
        let token = killer.subscribe_kill(move |_| {
            entered.send(()).unwrap();
            resume.recv_timeout(TIMEOUT).unwrap();
        });
        let (started, retiring) = bounded(1);
        let (finished, retired) = bounded(1);
        thread::scope(|scope| {
            scope.spawn(|| killer.send_kill_signal(KillSignal::QueryInterrupted));
            running.recv_timeout(TIMEOUT).unwrap();
            let target = &killer;
            scope.spawn(move || {
                started.send(()).unwrap();
                if reset {
                    target.reset();
                    finished.send(()).unwrap();
                    drop(token);
                } else {
                    drop(token);
                    finished.send(()).unwrap();
                }
            });
            retiring.recv_timeout(TIMEOUT).unwrap();
            assert_eq!(
                retired.recv_timeout(Duration::from_millis(50)),
                Err(RecvTimeoutError::Timeout)
            );
            release.send(()).unwrap();
            retired.recv_timeout(TIMEOUT).unwrap();
        });
        assert!(lock_unpoison(&killer.kill_event.state).running.is_empty());
    }
}
