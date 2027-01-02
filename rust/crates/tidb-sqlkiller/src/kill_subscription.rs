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

//! A statement's kill as a callback, for a run that no goroutine waits on
//! (TiForth's): [`SqlKiller::get_kill_event_chan`] needs one that receives.

use std::sync::{atomic::Ordering::SeqCst, Arc};

use tidb_goruntime::sync::Mutex;
use tidb_terror::TerrorError;

use crate::{lock_unpoison, KillEventShared, SqlKiller};

type KillCallback = Box<dyn FnOnce(TerrorError) + Send>;

/// One subscriber's callback until it runs or the subscriber leaves. Its
/// lock is held while the callback runs.
pub(crate) type Subscriber = Arc<Mutex<Option<KillCallback>>>;

/// Runs each callback that is still there. The caller holds no killer lock.
pub(crate) fn notify(subscribers: Vec<Subscriber>, error: &TerrorError) {
    for subscriber in subscribers {
        let mut callback = lock_unpoison(&subscriber);
        if let Some(callback) = callback.take() {
            callback(error.clone());
        }
    }
}

/// One statement's kill notification. Dropping it removes the callback and
/// waits for the callback if it is running, so the callback must not drop it.
#[must_use = "dropping the subscription removes the callback"]
pub struct KillSubscription {
    event: Arc<KillEventShared>,
    subscriber: Subscriber,
}

impl Drop for KillSubscription {
    fn drop(&mut self) {
        lock_unpoison(&self.event.state)
            .subscribers
            .retain(|other| !Arc::ptr_eq(other, &self.subscriber));
        drop(lock_unpoison(&self.subscriber).take());
    }
}

impl SqlKiller {
    /// Runs `callback` with the error of this statement's first kill signal,
    /// on the killing goroutine, or before this returns when the statement is
    /// already killed. It should only signal work to stop. A reset forgets it.
    pub fn subscribe_kill(
        &self,
        callback: impl FnOnce(TerrorError) + Send + 'static,
    ) -> KillSubscription {
        let subscriber: Subscriber = Arc::new(Mutex::new(Some(Box::new(callback))));
        let mut state = lock_unpoison(&self.kill_event.state);
        match self.kill_error(self.signal.load(SeqCst), &state.desc, false) {
            None => state.subscribers.push(Arc::clone(&subscriber)),
            Some(error) => {
                drop(state);
                notify(vec![Arc::clone(&subscriber)], &error);
            }
        }
        KillSubscription {
            event: Arc::clone(&self.kill_event),
            subscriber,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KillSignal, QueryCancellation};
    use std::time::Duration;
    use tidb_exeerrors as exeerrors;
    use tidb_goruntime::chan::bounded;

    #[test]
    fn the_first_signal_reaches_each_subscriber_once() {
        for plain_first in [true, false] {
            let killer = SqlKiller::default();
            killer.conn_id.store(41, SeqCst);
            let (errors, received) = bounded(8);
            let late = errors.clone();
            let _first =
                killer.subscribe_kill(move |error| errors.send(error.to_sql_error()).unwrap());
            assert!(received.try_recv().is_err());
            if plain_first {
                killer.send_kill_signal(KillSignal::QueryInterrupted);
            } else {
                killer.send_kill_signal_with_reason(KillSignal::KilledByMemArbitrator, "a grant");
            }
            killer.send_kill_signal(KillSignal::MaxExecTimeExceeded);
            let expected = killer.handle_signal().unwrap().to_sql_error();
            assert_eq!(received.try_recv().unwrap(), expected);
            let _late =
                killer.subscribe_kill(move |error| late.send(error.to_sql_error()).unwrap());
            assert_eq!(received.try_recv().unwrap(), expected);
            killer.reset();
            killer.send_kill_signal(KillSignal::QueryInterrupted);
            assert!(received.try_recv().is_err());
        }
    }

    #[test]
    fn a_dropped_or_reset_subscription_hears_nothing() {
        let killer = SqlKiller::default();
        drop(killer.subscribe_kill(|_| panic!("dropped")));
        assert!(lock_unpoison(&killer.kill_event.state)
            .subscribers
            .is_empty());
        let _reset = killer.subscribe_kill(|_| panic!("reset"));
        killer.reset();
        killer.send_kill_signal(KillSignal::QueryInterrupted);
    }

    #[test]
    fn a_drop_waits_for_the_running_callback() {
        let killer = SqlKiller::default();
        let (entered, running) = bounded(1);
        let (release, resume) = bounded::<()>(1);
        let (finished, dropped) = bounded(1);
        let subscription = killer.subscribe_kill(move |_| {
            entered.send(()).unwrap();
            resume.recv().unwrap();
        });
        tidb_goruntime::thread::scope(|scope| {
            scope.spawn(|| killer.send_kill_signal(KillSignal::QueryInterrupted));
            running.recv().unwrap();
            scope.spawn(move || {
                drop(subscription);
                finished.send(()).unwrap();
            });
            assert!(dropped.recv_timeout(Duration::from_millis(50)).is_err());
            release.send(()).unwrap();
            dropped.recv().unwrap();
        });
    }

    #[test]
    fn an_earlier_commands_handle_reaches_no_subscriber() {
        let query = QueryCancellation::default();
        let killer = Arc::new(SqlKiller::default());
        let stale = query.begin(Arc::clone(&killer), || {});
        let current = query.begin(Arc::clone(&killer), || {});
        let (sent, received) = bounded(2);
        let _subscription =
            killer.subscribe_kill(move |error| sent.send(error.to_sql_error()).unwrap());
        stale.cancel();
        assert!(received.try_recv().is_err());
        current.cancel_with(KillSignal::MaxExecTimeExceeded);
        assert_eq!(
            received.try_recv().unwrap(),
            exeerrors::ERR_MAX_EXEC_TIME_EXCEEDED.to_sql_error()
        );
    }
}
