//! Native Rust TiDB statement quota for the server's selected allocator.
//! There is no service-wide ledger, reservation envelope or fallback allocator.
use std::alloc::Layout;
#[cfg(not(feature = "jemalloc"))]
use std::alloc::{GlobalAlloc, System};
use std::panic::AssertUnwindSafe;
use std::ptr::NonNull;
use std::sync::Arc;

use tidb_memory::Tracker;
use tidb_variable::mem_quota::{StatementMemory, TiForthStatementAccount};
use tiforth_memory::{HostAllocator, HostBlock, HostRelease, MemoryError, RetainedLayout, SiteId};
#[cfg(feature = "jemalloc")]
use tikv_jemalloc_sys as ffi;

struct StatementAllocator(StatementMemory, Option<Arc<Tracker>>);

// Host parity hooks follow the session that owns the statement, not the
// thread that allocates: a TiForth step can run on any host worker.
fn host_parity_session(statement: &StatementMemory) -> usize {
    Arc::as_ptr(statement.session_tracker()) as usize
}

static LIMIT_NEXT_GRANT: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
// Armed hooks; the allocation path reads only this while none is armed.
static LIMITS_ARMED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Limit the session to fail the next nonempty grant of this statement's session.
pub fn host_parity_limit_next_grant(statement: &StatementMemory) {
    let session = host_parity_session(statement);
    let mut armed = LIMIT_NEXT_GRANT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(!armed.contains(&session));
    armed.push(session);
    LIMITS_ARMED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

fn take_limit_next_grant(statement: &StatementMemory) -> bool {
    if LIMITS_ARMED.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return false;
    }
    let session = host_parity_session(statement);
    let mut armed = LIMIT_NEXT_GRANT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(index) = armed.iter().position(|&armed| armed == session) else {
        return false;
    };
    armed.swap_remove(index);
    LIMITS_ARMED.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    true
}
macro_rules! row_budget_event {
    ($phase:literal, $bytes:expr, $tracker:ident) => {{
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ENABLED.get_or_init(|| std::env::var_os("TIFORTH_ROW_BUDGET_TRACE").is_some()) {
            eprintln!("TIFORTH_ROW_ALLOCATION {} {} {} {} {} {}", $phase, $bytes,
                $tracker.label(), $tracker.bytes_consumed(), $tracker.max_consumed(), $tracker.bytes_released());
        }
    }};
}


static REFUSALS: std::sync::Mutex<Vec<(usize, u64, i64)>> = std::sync::Mutex::new(Vec::new());

/// The refused allocation recorded for this statement's session, if any.
pub fn host_parity_take_refusal(statement: &StatementMemory) -> Option<(u64, i64)> {
    let session = host_parity_session(statement);
    let mut refusals = REFUSALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut sites = Vec::new();
    refusals.retain(|&(owner, site, bytes)| {
        let mine = owner == session;
        if mine {
            sites.push((site, bytes));
        }
        !mine
    });
    assert!(
        sites.len() <= 1,
        "multiple allocation refusals in a statement: {sites:?}"
    );
    sites.pop()
}

/// Bind an unarbitrated grouped COUNT without host spill actions.
pub fn bind(statement: &StatementMemory) -> Result<tiforth_memory::HostMemory, MemoryError> {
    if !statement.allows_tiforth_serial_budget() {
        return Err(MemoryError::Denied);
    }
    bind_page(statement)
}

/// Allocate stateless selection or projection pages under the native budget policy.
pub fn bind_page(statement: &StatementMemory) -> Result<tiforth_memory::HostMemory, MemoryError> {
    bind_with_owner(statement, None)
}

/// Charge a shared grouping table to the native operator controlling spill.
/// The caller attaches the operator tracker before the table can allocate.
pub fn bind_spill_groups(
    statement: &StatementMemory,
    owner: Arc<Tracker>,
) -> Result<tiforth_memory::HostMemory, MemoryError> {
    bind_with_owner(statement, Some(owner))
}

fn bind_with_owner(
    statement: &StatementMemory,
    owner: Option<Arc<Tracker>>,
) -> Result<tiforth_memory::HostMemory, MemoryError> {
    if !statement.allows_tiforth_page_budget() {
        return Err(MemoryError::Denied);
    }
    Ok(tiforth_memory::HostMemory::new(Arc::new(
        StatementAllocator(statement.clone(), owner),
    )))
}

// A release keeps the charged statement, never a lookup in the current
// session. The bound tracker operation is valid during unwind and is
// synchronized with StatementLifetime::finish on the host side.
struct Origin {
    account: AssertUnwindSafe<Arc<TiForthStatementAccount>>,
    owner: AssertUnwindSafe<Option<Arc<Tracker>>>,
    bytes: i64,
}

/// A charge for existing executor-owned objects, released with their owner.
pub struct RetainedBytes {
    _origin: Origin,
}

impl RetainedBytes {
    /// Move accounting for objects shared by two pages on the same statement.
    pub fn transfer_to(&mut self, target: &mut Self, bytes: usize) {
        assert!(Arc::ptr_eq(&self._origin.account, &target._origin.account));
        let bytes = i64::try_from(bytes).expect("retained object bytes fit the tracker");
        assert!(bytes <= self._origin.bytes);
        target._origin.bytes = target._origin.bytes.checked_add(bytes).expect("retained owner bytes");
        self._origin.bytes -= bytes;
    }
}

pub fn retain_bytes(
    statement: &StatementMemory,
    bytes: usize,
    site: SiteId,
) -> Result<RetainedBytes, MemoryError> {
    let bytes = i64::try_from(bytes).map_err(|_| MemoryError::InvalidLayout)?;
    let account = statement.tiforth_account();
    let mut origin = Origin {
        account: AssertUnwindSafe(Arc::clone(&account)),
        owner: AssertUnwindSafe(None),
        bytes: 0,
    };
    account.with_tracker(|tracker| {
        if statement.is_finished() {
            return Err(MemoryError::HostClosing);
        }
        statement.check().map_err(|_| MemoryError::Denied)?;
        for tracker in [tracker, statement.session_tracker()] {
            tracker
                .bytes_consumed()
                .checked_add(bytes)
                .and_then(|total| total.checked_add(tracker.bytes_released()))
                .ok_or(MemoryError::InvalidLayout)?;
        }
        origin.bytes = bytes;
        tracker.consume(bytes);
        row_budget_event!("charge", bytes, tracker);
        let outcome = statement.check().map_err(|_| MemoryError::Denied);
        if outcome.is_err() {
            record_refusal(statement, site, bytes);
        }
        outcome
    })?;
    Ok(RetainedBytes { _origin: origin })
}

impl Drop for Origin {
    fn drop(&mut self) {
        if self.bytes != 0 {
            self.account.with_tracker(|statement_tracker| {
                let tracker = self.owner.as_ref().unwrap_or(statement_tracker);
                tracker.release(self.bytes);
                row_budget_event!("refund", self.bytes, tracker);
            });
        }
    }
}

impl HostRelease for Origin {
    unsafe fn release(&self, ptr: NonNull<u8>, layout: RetainedLayout, _: SiteId) {
        if layout.layout().size() != 0 {
            // SAFETY: the only HostBlock owning this allocation hands it
            // back on its final drop, with the original layout.
            #[cfg(feature = "jemalloc")]
            unsafe {
                ffi::dallocx(ptr.as_ptr().cast(), 0)
            };
            #[cfg(not(feature = "jemalloc"))]
            unsafe {
                System.dealloc(ptr.as_ptr(), layout.layout())
            };
        }
        // HostBlock now drops its sole Arc<Origin>, returning the native charge.
    }
}

fn record_refusal(statement: &StatementMemory, site: SiteId, bytes: i64) {
    let mut refusals = REFUSALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // Only host parity takes these. Bound what a long-lived server keeps.
    if refusals.len() == 1024 {
        refusals.remove(0);
    }
    refusals.push((host_parity_session(statement), u64::from(site.site), bytes));
    drop(refusals);
    eprintln!("TiForth statement allocation refused site={} bytes={bytes}", site.site);
}

impl HostAllocator for StatementAllocator {
    fn allocate(
        self: Arc<Self>,
        layout: RetainedLayout,
        site: SiteId,
    ) -> Result<HostBlock, MemoryError> {
        let physical = layout.layout();
        let class = charge_bytes(physical)?;
        let statement = &self.0;
        let account = statement.tiforth_account();
        // Arm before native Consume: quota actions run after charging the tree
        // and may unwind. Drop runs outside the native account lock.
        let mut charge = Origin {
            account: AssertUnwindSafe(Arc::clone(&account)),
            owner: AssertUnwindSafe(self.1.clone()),
            bytes: 0,
        };
        let charge_here = |statement_tracker: &Arc<Tracker>| {
            let tracker = self.1.as_ref().unwrap_or(statement_tracker);
            if statement.is_finished() {
                return Err(MemoryError::HostClosing);
            }
            statement.check().map_err(|_| MemoryError::Denied)?;
            // The selected non-arbitrated ancestry is operator (when present)
            // -> statement -> session.
            // Avoid overflowing the native signed accounting before Consume.
            for account in [tracker, statement_tracker, statement.session_tracker()] {
                account
                    .bytes_consumed()
                    .checked_add(class)
                    .and_then(|total| total.checked_add(account.bytes_released()))
                    .ok_or(MemoryError::InvalidLayout)?;
            }
            charge.bytes = class;

            if class > 0 && take_limit_next_grant(statement) {
                let session = statement.session_tracker();
                let previous = session.get_bytes_limit();
                session.set_bytes_limit(session.bytes_consumed() + class - 1);
                let result = std::panic::catch_unwind(AssertUnwindSafe(|| tracker.consume(class)));
                session.set_bytes_limit(previous);
                if let Err(payload) = result {
                    std::panic::resume_unwind(payload);
                }
            } else {
                tracker.consume(class);
            }
            row_budget_event!("charge", class, tracker);
            if statement.check().is_err() {
                record_refusal(statement, site, class);
                return Err(MemoryError::Denied);
            }
            Ok(())
        };
        // An armed host-parity limit lowers the session limit around one
        // charge: no other charge of the statement may see it.
        if LIMITS_ARMED.load(std::sync::atomic::Ordering::SeqCst) == 0 {
            account.with_tracker(charge_here)
        } else {
            account.with_tracker_alone(charge_here)
        }?;
        let origin = Arc::new(charge);
        let ptr = if class == 0 {
            NonNull::new(physical.align() as *mut u8).expect("layout alignment is nonzero")
        } else {
            // SAFETY: the statement approved this nonzero layout.
            // Null rolls back by dropping origin.
            #[cfg(feature = "jemalloc")]
            let raw = unsafe {
                ffi::mallocx(physical.size(), ffi::MALLOCX_ALIGN(physical.align())).cast::<u8>()
            };
            #[cfg(not(feature = "jemalloc"))]
            let raw = unsafe { System.alloc(physical) };
            NonNull::new(raw).ok_or(MemoryError::AllocationFailure)?
        };
        // SAFETY: fresh unique storage (or aligned empty pointer) and exactly
        // one per-block origin; preserve the requested public layout/site.
        Ok(unsafe { HostBlock::from_raw_parts(ptr, layout, site, origin) })
    }
}

fn charge_bytes(layout: Layout) -> Result<i64, MemoryError> {
    #[cfg(feature = "jemalloc")]
    let bytes = if layout.size() == 0 {
        0
    } else {
        // SAFETY: nallocx only computes the class for this valid layout.
        unsafe { ffi::nallocx(layout.size(), ffi::MALLOCX_ALIGN(layout.align())) }
    };
    // System has no portable size-class query before allocation. Admit the
    // full retained allocation request, including alignment and padding.
    #[cfg(not(feature = "jemalloc"))]
    let bytes = layout.size();
    if bytes < layout.size() || bytes > isize::MAX as usize {
        return Err(MemoryError::InvalidLayout);
    }
    Ok(bytes as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::SeqCst;
    use std::sync::Barrier;
    use tidb_vardef::OomAction;
    use tidb_variable::mem_quota::SessionMemory;

    const SITE: SiteId = SiteId {
        version: 1,
        site: 7,
    };

    #[test]
    fn native_quota_and_retired_statement() {
        let stmt =
            StatementMemory::new(1 << 20, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let host = bind(&stmt).unwrap();
        let request = RetainedLayout::new(1031, 64, 0).unwrap();
        let block = host.try_allocate(request, SITE).unwrap();
        // SAFETY: this is the live Jemalloc block returned above.
        #[cfg(feature = "jemalloc")]
        let class = unsafe { ffi::sallocx(block.as_ptr().cast_mut().cast(), 0) };
        #[cfg(not(feature = "jemalloc"))]
        let class = request.layout().size();
        assert_eq!(block.as_ptr().addr() % 64, 0);
        assert!(class >= block.layout().size());
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), class as i64);
        assert_eq!(stmt.session_tracker().bytes_consumed(), class as i64);
        let empty = host
            .try_allocate(RetainedLayout::new(0, 256, 0).unwrap(), SITE)
            .unwrap();
        assert_eq!(empty.as_ptr().addr() % 256, 0);
        drop(empty);
        stmt.finish_statement();
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), class as i64);
        assert_eq!(stmt.session_tracker().bytes_consumed(), 0);
        assert!(matches!(
            host.try_allocate(request, SITE),
            Err(MemoryError::HostClosing)
        ));
        drop(block);
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
        assert_eq!(stmt.session_tracker().bytes_consumed(), 0);

        let limited =
            StatementMemory::new(class as i64, OomAction::Cancel, 7).with_tmp_storage_on_oom(false);
        assert!(matches!(
            bind(&limited).unwrap().try_allocate(request, SITE),
            Err(MemoryError::Denied)
        ));
        assert!(limited.check().is_err());
        assert_eq!(limited.stmt_tracker().bytes_consumed(), 0);
        assert_eq!(limited.session_tracker().bytes_consumed(), 0);
    }

    /// Allocates `each` blocks of `request` from each of `threads` threads
    /// at once against `quota`; returns the blocks granted, the refusals,
    /// and the grants that started after a refusal was seen.
    fn charge_at_once(
        stmt: &StatementMemory,
        threads: usize,
        each: usize,
        request: RetainedLayout,
    ) -> (Vec<tiforth_memory::HostAllocation>, usize, usize) {
        let host = bind(stmt).unwrap();
        let barrier = Barrier::new(threads);
        let refused_seen = std::sync::atomic::AtomicBool::new(false);
        let granted = std::sync::Mutex::new(Vec::new());
        let refusals = std::sync::atomic::AtomicUsize::new(0);
        let late = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    barrier.wait();
                    for _ in 0..each {
                        let after_refusal = refused_seen.load(SeqCst);
                        match host.try_allocate(request, SITE) {
                            Ok(block) => {
                                if after_refusal {
                                    late.fetch_add(1, SeqCst);
                                }
                                granted.lock().unwrap().push(block);
                            }
                            Err(MemoryError::Denied) => {
                                refusals.fetch_add(1, SeqCst);
                                refused_seen.store(true, SeqCst);
                            }
                            Err(error) => panic!("unexpected {error:?}"),
                        }
                    }
                });
            }
        });
        (
            granted.into_inner().unwrap(),
            refusals.into_inner(),
            late.into_inner(),
        )
    }

    // B1c: charges hold the statement account's gate shared, so threads
    // charge one statement at once. Near its quota: the blocks granted
    // never reach the quota (a charge whose add reaches it fires the
    // statement's cancel inside the tracker before the charge checks the
    // statement, so that charge is refused); after the first refusal the
    // statement is killed and every later charge is refused, as when the
    // charges ran one at a time, which grants exactly 100 here; with up to
    // 7 other charges added at the same moment, the first refusal can come
    // up to 7 blocks earlier. The book's peak passes the quota only by the
    // charges refused and returned: one when they run one at a time, under
    // one per thread at once. Once the blocks are returned, the statement
    // and the session are at 0.
    #[test]
    fn concurrent_charges_near_the_quota() {
        const THREADS: usize = 8;
        const EACH: usize = 32;
        let request = RetainedLayout::new(4000, 64, 0).unwrap();
        let class = {
            let stmt =
                StatementMemory::new(-1, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
            let block = bind(&stmt).unwrap().try_allocate(request, SITE).unwrap();
            let class = stmt.stmt_tracker().bytes_consumed();
            drop(block);
            class
        };
        let quota = 100 * class + class / 2;
        for threads in [1, THREADS] {
            for _ in 0..if threads == 1 { 1 } else { 50 } {
                let stmt = StatementMemory::new(quota, OomAction::Cancel, 1)
                    .with_tmp_storage_on_oom(false);
                let (granted, refusals, late) =
                    charge_at_once(&stmt, threads, EACH * THREADS / threads, request);
                let held = stmt.stmt_tracker().bytes_consumed();
                assert_eq!(held, granted.len() as i64 * class);
                assert!(held < quota, "{threads} threads hold {held} of {quota}");
                // The book also counts, for a moment, the charges about to
                // be refused: at most one per thread past the last grant.
                let peak = stmt.stmt_tracker().max_consumed();
                if threads == 1 {
                    assert_eq!(peak, held + class);
                } else {
                    assert!(
                        peak < quota + THREADS as i64 * class,
                        "peak {peak} of {quota}"
                    );
                }
                assert_eq!(late, 0, "a charge was granted after a refusal");
                assert!(
                    stmt.check().is_err(),
                    "the quota did not stop the statement"
                );
                assert_eq!(granted.len() + refusals, EACH * THREADS);
                if threads == 1 {
                    assert_eq!(granted.len(), 100);
                } else {
                    assert!(
                        (100 - (THREADS - 1)..=100).contains(&granted.len()),
                        "{} blocks granted",
                        granted.len()
                    );
                }
                drop(granted);
                assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
                assert_eq!(stmt.session_tracker().bytes_consumed(), 0);
            }
        }
    }

    #[test]
    fn final_release_racing_detach_never_debits_the_next_statement() {
        let session = SessionMemory::new(1 << 20, OomAction::Cancel, 1);
        let request = RetainedLayout::new(2048, 64, 0).unwrap();
        for _ in 0..64 {
            let stmt = session.statement().with_tmp_storage_on_oom(false);
            let owner = bind(&stmt).unwrap().try_allocate(request, SITE).unwrap();
            let barrier = Barrier::new(2);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    barrier.wait();
                    drop(owner);
                });
                barrier.wait();
                stmt.finish_statement();
                let next = session.statement();
                next.stmt_tracker().consume(47);
                assert_eq!(next.stmt_tracker().bytes_consumed(), 47);
                assert_eq!(session.bytes_consumed(), 47);
                next.finish_statement();
            });
            assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
            assert_eq!(session.bytes_consumed(), 0);
        }
    }
}
