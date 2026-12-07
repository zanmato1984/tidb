use super::*;
use broken_pipeline::{Resumer, Task, TaskStatus};
use std::future::Future;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc::sync_channel, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::time::Duration;

#[derive(Default)]
struct HostWake(AtomicUsize);

impl Wake for HostWake {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn hash_agg_resumes_when_watch_overtakes_the_awaiter_callback() {
    let signal = Arc::new(SingleThreadResumer::default());
    let (entered, paused) = sync_channel(1);
    let (release, resume) = sync_channel::<()>(0);
    let resume = Mutex::new(resume);
    let deadline = Duration::from_secs(5);
    // Suspend the publisher after it sets resumed but before it invokes
    // SingleThreadAwaiter's readiness callback.
    signal.add_callback(move || {
        entered.send(()).unwrap();
        let _ = resume.lock().unwrap().recv_timeout(deadline);
    });
    let waiter = SingleThreadAwaiter::new(1, vec![signal.clone() as SharedResumer]).unwrap();
    let blocked = waiter.clone() as SharedAwaiter;
    let result_signal = Arc::new(SingleThreadResumer::default());
    let result_wait = SingleThreadAwaiter::new(1, vec![result_signal.clone() as SharedResumer])
        .unwrap() as SharedAwaiter;
    let result_published = Arc::new(AtomicBool::new(false));
    let calls = Arc::new(AtomicUsize::new(0));
    let task_calls = calls.clone();
    let task_result = result_published.clone();
    let group = TaskGroup::new(
        "hash aggregate output",
        Task::new("output task", move |_, _| {
            Ok(match task_calls.fetch_add(1, Ordering::Relaxed) {
                0 => TaskStatus::Blocked(blocked.clone()),
                1 => {
                    // A resumer makes the task eligible to poll. A result
                    // which is still pending must keep the task blocked.
                    assert!(!task_result.load(Ordering::Acquire));
                    TaskStatus::Blocked(result_wait.clone())
                }
                2 => {
                    assert!(task_result.load(Ordering::Acquire));
                    TaskStatus::Finished
                }
                _ => unreachable!(),
            })
        }),
        1,
    );
    let ctx = TaskContext::<Types>::new(
        (),
        Arc::new(|| unreachable!()),
        Arc::new(|_| unreachable!()),
    );
    let host = Arc::new(HostWake::default());
    let waker = Waker::from(host.clone());
    let mut cx = Context::from_waker(&waker);
    let mut running =
        std::pin::pin!(CpuGroupRun::<1>::default().run(&group, &ctx, &Wait, || Ok(())));

    let (first, notified, second, original_callback_pending) = std::thread::scope(|scope| {
        scope.spawn(|| signal.resume());
        paused.recv_timeout(deadline).unwrap();
        let first = running.as_mut().poll(&mut cx);
        let notified = host.0.load(Ordering::Relaxed);
        let second = running.as_mut().poll(&mut cx);
        let original_callback_pending = !waiter.is_ready();
        drop(release);
        (first, notified, second, original_callback_pending)
    });
    assert!(matches!(first, Poll::Pending));
    assert_eq!(notified, 1);
    assert!(original_callback_pending);
    assert!(matches!(second, Poll::Pending));
    assert_eq!(
        calls.load(Ordering::Relaxed),
        2,
        "the registered wake must trigger a poll"
    );

    result_published.store(true, Ordering::Release);
    result_signal.resume();
    assert_eq!(host.0.load(Ordering::Relaxed), 2);
    assert!(matches!(
        running.as_mut().poll(&mut cx),
        Poll::Ready(Ok(()))
    ));
}
