use crate::{Session, StmtResult};
use tidb_datatype::Datum;
use tidb_sessionctx::advisory_lock_state::{AdvisoryLockService, LocalAdvisoryLockService};

fn row(values: impl IntoIterator<Item = Datum>) -> StmtResult {
    StmtResult::Rows(vec![values.into_iter().collect()])
}

#[test]
fn advisory_lock_functions_use_session_owned_state() {
    let mut session = Session::new();
    session.set_connection_id(42);

    assert_eq!(
        session.run("select get_lock('RootLock', 0)").unwrap(),
        row([Datum::Int(1)])
    );
    assert_eq!(
        session.run("select is_used_lock('rootlock')").unwrap(),
        row([Datum::Int(42)])
    );
    assert_eq!(
        session.run("select release_lock('ROOTLOCK')").unwrap(),
        row([Datum::Int(1)])
    );
}

#[test]
fn advisory_lock_functions_match_source_boundaries() {
    let mut session = Session::new();
    session.set_connection_id(42);

    for sql in [
        "select get_lock('missing-timeout')",
        "select release_all_locks(1)",
    ] {
        let error = session.run(sql).unwrap_err().to_mysql_error();
        assert_eq!(error.code, 1582, "{sql}");
    }

    for sql in [
        "select get_lock('', 0)",
        "select get_lock(null, 0)",
        "select release_lock('')",
        "select release_lock(null)",
        "select is_free_lock('')",
        "select is_used_lock(null)",
        "select get_lock(repeat('a', 65), 0)",
        "select release_lock(repeat('a', 65))",
    ] {
        let error = session.run(sql).unwrap_err().to_mysql_error();
        assert_eq!(error.code, 3057, "{sql}");
    }

    assert_eq!(
        session
            .run("select get_lock('timeout-null', null)")
            .unwrap(),
        row([Datum::Int(1)])
    );
    assert_eq!(
        session.run("select release_lock('TIMEOUT-NULL')").unwrap(),
        row([Datum::Int(1)])
    );
    assert_eq!(
        session.run("select get_lock(1234, -10)").unwrap(),
        row([Datum::Int(1)])
    );
    assert_eq!(session.warnings().len(), 1);
    assert_eq!(session.warnings()[0].code(), 1292);
    assert_eq!(
        session.warnings()[0].message(),
        "Truncated incorrect get_lock value: '-10'"
    );
    assert_eq!(
        session
            .run("select get_lock(repeat(unhex('C3A4'), 33), 0)")
            .unwrap(),
        row([Datum::Int(1)])
    );
    assert_eq!(
        session
            .run("select get_lock('float-timeout', 1.2)")
            .unwrap(),
        row([Datum::Int(1)])
    );
    assert_eq!(
        session.run("select get_lock(repeat('a', 64), 0)").unwrap(),
        row([Datum::Int(1)])
    );

    assert_eq!(
        session
            .run("select get_lock('a1', 0), get_lock('a2', 0), get_lock('a1', 0)")
            .unwrap(),
        row([Datum::Int(1), Datum::Int(1), Datum::Int(1)])
    );
    assert_eq!(
        session
            .run("select is_free_lock('A1'), is_used_lock('a1')")
            .unwrap(),
        row([Datum::Int(0), Datum::Int(42)])
    );
    // Six unique names are held, but repeated GET_LOCK calls count too.
    assert_eq!(
        session.run("select release_all_locks()").unwrap(),
        row([Datum::Int(7)])
    );
    assert_eq!(
        session
            .run("select release_lock('a1'), is_free_lock('a1'), is_used_lock('a1')")
            .unwrap(),
        row([Datum::Int(0), Datum::Int(1), Datum::Null])
    );

    // Go's `unFoldableFunctions` holds the advisory lock functions: planning a
    // statement takes no lock.
    let error = session
        .run("select get_lock('not-taken', 0), no_such_fn()")
        .unwrap_err()
        .to_mysql_error();
    assert_eq!(error.code, 1305);
    assert_eq!(
        session
            .run("select is_used_lock('not-taken')")
            .unwrap(),
        row([Datum::Null])
    );
}

#[test]
fn sessions_contend_and_drop_releases_the_physical_lock() {
    let service: std::sync::Arc<dyn AdvisoryLockService> =
        std::sync::Arc::new(LocalAdvisoryLockService::default());
    let mut first = Session::new();
    first.set_connection_id(42);
    first.set_advisory_lock_service(std::sync::Arc::clone(&service));
    let mut second = Session::new();
    second.set_connection_id(7);
    second.set_advisory_lock_service(service);

    assert_eq!(
        first.run("select get_lock('shared', 0)").unwrap(),
        row([Datum::Int(1)])
    );
    assert_eq!(
        second
            .run("select is_free_lock('shared'), is_used_lock('shared')")
            .unwrap(),
        row([Datum::Int(0), Datum::Int(1)])
    );
    assert_eq!(
        second.run("select get_lock('shared', 0)").unwrap(),
        row([Datum::Int(0)])
    );

    drop(first);
    assert_eq!(
        second.run("select get_lock('shared', 0)").unwrap(),
        row([Datum::Int(1)])
    );
}

/// GET_LOCK in an operator that TiForth runs waits as the native one does
/// (#refine:#401). A KILL does not end the wait, as in Go: the statement
/// fails once it has waited, and its session keeps a lock it got meanwhile.
#[test]
fn a_kill_during_a_get_lock_waits_for_the_lock() {
    use std::time::{Duration, Instant};
    for released in [false, true] {
        let service: std::sync::Arc<dyn AdvisoryLockService> =
            std::sync::Arc::new(LocalAdvisoryLockService::default());
        let [mut holder, mut waiter] = [42, 7].map(|id| locking_session(id, &service));
        holder.run("select get_lock('k', 0)").unwrap();
        let started = Instant::now();
        let cancellation = waiter.begin_query_cancellation();
        let killer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            cancellation.cancel();
            if released {
                std::thread::sleep(Duration::from_millis(200));
                drop(holder);
                return None;
            }
            Some(holder)
        });
        let (result, routes) = tidb_executor::driver::capture_routes(|| {
            waiter.run("select get_lock(name, 1) from t where id = 1")
        });
        let waited = started.elapsed();
        let holder = killer.join().unwrap();
        assert_eq!(result.unwrap_err().to_mysql_error().code, 1317);
        crate::tests_support::assert_tiforth_route(&routes, "Projection");
        assert!(waited >= Duration::from_millis(if released { 400 } else { 1000 }));
        assert!(
            !released || waited < Duration::from_millis(1000),
            "{waited:?}"
        );
        let owner = if released { 7 } else { 1 };
        assert_eq!(
            waiter.run("select is_used_lock('k')").unwrap(),
            row([Datum::Int(owner)])
        );
        drop(holder);
    }
}

/// More sessions wait for one lock than the process has threads for
/// goroutines, and each gets it in its turn.
#[test]
fn many_waiting_get_locks_leave_the_holder_a_thread() {
    let service: std::sync::Arc<dyn AdvisoryLockService> =
        std::sync::Arc::new(LocalAdvisoryLockService::default());
    let mut holder = locking_session(42, &service);
    holder.run("select get_lock('k', 0)").unwrap();
    let waiters: Vec<_> = (0..4 * tidb_goruntime::proc::gomaxprocs())
        .map(|id| {
            let mut waiter = locking_session(100 + id as u64, &service);
            tidb_goruntime::goroutine::spawn(move || {
                let got = waiter.run("select get_lock(name, 30) from t where id = 1");
                let left = waiter.run("select release_lock(name) from t where id = 1");
                (got.unwrap(), left.unwrap())
            })
        })
        .collect();
    std::thread::sleep(std::time::Duration::from_millis(200));
    // The holder's own statements go on, and its release lets the first go.
    let release = tidb_goruntime::goroutine::spawn(move || {
        holder
            .run("select release_lock(name) from t where id = 1")
            .unwrap()
    });
    assert_eq!(release.join().unwrap(), row([Datum::Int(1)]));
    for waiter in waiters {
        assert_eq!(
            waiter.join().unwrap(),
            (row([Datum::Int(1)]), row([Datum::Int(1)]))
        );
    }
}

/// A session with a table that holds the lock's name, so that the lock
/// functions run in a Projection over its rows.
fn locking_session(id: u64, service: &std::sync::Arc<dyn AdvisoryLockService>) -> Session {
    let mut session = Session::new();
    session.set_connection_id(id);
    session.set_advisory_lock_service(std::sync::Arc::clone(service));
    session
        .run("create table t (id int, name varchar(8))")
        .unwrap();
    session.run("insert into t values (1, 'k')").unwrap();
    session
}
