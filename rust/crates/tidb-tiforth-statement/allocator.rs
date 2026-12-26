//! Native Rust TiDB statement quota for the server's selected allocator.
//! There is no service-wide ledger or fallback allocator. Threads that
//! allocate for one operator at once each keep a small charged reserve
//! ([`Lane`]), so they do not all write the statement's trackers for every
//! block.
#![deny(clippy::disallowed_methods, clippy::disallowed_types)]

use std::alloc::Layout;
#[cfg(not(feature = "jemalloc"))]
use std::alloc::{GlobalAlloc, System};
use std::panic::AssertUnwindSafe;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use tidb_memory::Tracker;
use tidb_variable::mem_quota::{StatementMemory, TiForthStatementAccount};
use tiforth_memory::{HostAllocator, HostBlock, HostRelease, MemoryError, RetainedLayout, SiteId};
#[cfg(feature = "jemalloc")]
use tikv_jemalloc_sys as ffi;

/// The native-to-Arrow conversion sites shared by the allocator and driver.
pub mod input_sites {
    use tiforth_memory::SiteId;

    pub const VALUES: u16 = 0x4904;
    pub const VALIDITY: u16 = 0x4905;
    pub const BYTE_OFFSETS: u16 = 0x4906;
    pub const BYTE_VALUES: u16 = 0x4907;
    pub const PACKED_CIVIL: u16 = 0x4908;
    pub const CIVIL_STATUS: u16 = 0x4909;
    pub const VECTOR_OFFSETS: u16 = 0x490b;
    pub const PROJECTION_OBJECTS: u16 = 0x4910;
    pub const NARROWED_INTEGERS: u16 = 0x4913;

    pub(super) fn contains(site: SiteId) -> bool {
        site.version() == SiteId::host(0).version()
            && matches!(
                site.site(),
                VALUES
                    | VALIDITY
                    | BYTE_OFFSETS
                    | BYTE_VALUES
                    | PACKED_CIVIL
                    | CIVIL_STATUS
                    | VECTOR_OFFSETS
                    | PROJECTION_OBJECTS
                    | NARROWED_INTEGERS
            )
    }
}

/// Newly owned objects in a Projection's output page.
pub const PROJECTION_OUTPUT_OBJECTS: SiteId = SiteId::host(0x4911);

// The row budget trace (`TIFORTH_ROW_BUDGET_TRACE`): each charge and refund
// with its tracker's books, for host parity's diagnostic traces. Like the
// hooks below, only this crate's tests and `test-util` builds have it
// (#216); elsewhere it expands to nothing, and no charge reads the
// environment or logs.
#[cfg(any(test, feature = "test-util"))]
macro_rules! row_budget_event {
    ($phase:literal, $bytes:expr, $tracker:ident, $boundary:expr) => {{
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ENABLED.get_or_init(|| std::env::var_os("TIFORTH_ROW_BUDGET_TRACE").is_some()) {
            eprintln!(
                "TIFORTH_ROW_ALLOCATION {} {} {} {} {} {}",
                $phase,
                $bytes,
                $tracker.label(),
                $tracker.bytes_consumed(),
                $tracker.max_consumed(),
                $tracker.bytes_released()
            );
            // Other replay readers consume the original line positionally.
            let boundary = $boundary;
            if boundary.input != 0 || boundary.output != 0 {
                eprintln!(
                    "TIFORTH_ROW_BOUNDARY_ALLOCATION {} {} input {} output {}",
                    $phase,
                    $tracker.label(),
                    boundary.input,
                    boundary.output,
                );
            }
        }
    }};
}
#[cfg(not(any(test, feature = "test-util")))]
macro_rules! row_budget_event {
    ($phase:literal, $bytes:expr, $tracker:ident, $boundary:expr) => {};
}

/// A statement binding.
struct StatementAllocator {
    statement: StatementMemory,
    /// Where its grants are charged.
    owner: Owner,
    /// For a spill binding, the lock that orders its growth requests.
    growth: Option<GrowthLock>,
    lanes: [OnceLock<Arc<Lane>>; LANES],
}

/// More than the threads that run one statement's steps. Threads that share
/// a lane only wait for each other's atomic writes.
const LANES: usize = 16;

/// The most one lane charges ahead, and the least worth charging ahead.
const MOST_RESERVE: i64 = 32 << 10;
const LEAST_RESERVE: i64 = 1 << 10;

/// The freed bytes a lane with few live ones keeps for its next blocks.
const KEPT_RESERVE: i64 = 4 << 10;

/// The lane of the calling thread.
fn lane_index() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static INDEX: usize = NEXT.fetch_add(1, Ordering::Relaxed) % LANES;
    }
    // A block can be released while its thread's locals are destroyed.
    INDEX.try_with(|index| *index).unwrap_or(0)
}

/// What one thread's grants of a binding charged its tracker: the bytes of
/// its live blocks, and a reserve that later grants take from without
/// touching the shared trackers. The native executor's workers likewise
/// charge once for a batch, not for every group.
///
/// A lane charges ahead at most an eighth of its live bytes,
/// [`MOST_RESERVE`], and 1/4096 of every limit the charge counts toward. It
/// keeps freed bytes up to twice that, or [`KEPT_RESERVE`], so an operator
/// that frees one group and allocates the next charges nothing: a grant
/// charges only what the reserve lacks. So a small operator's own peak is
/// exact, a small quota is charged exactly, and a lane without live blocks
/// holds nothing. A grant that would reach a limit first returns the
/// reserves of all the binding's lanes.
///
/// It is also the release binding of the blocks it granted, on any thread.
#[repr(align(128))]
struct Lane {
    account: AssertUnwindSafe<Arc<TiForthStatementAccount>>,
    owner: AssertUnwindSafe<Owner>,
    /// Charged to the tracker for this lane: live bytes and reserve.
    charged: AtomicI64,
    reserve: AtomicI64,
    /// The limits' bound on the reserve, as of the last charge.
    most: AtomicI64,
}

impl Lane {
    fn new(account: Arc<TiForthStatementAccount>, owner: Owner) -> Self {
        Self {
            account: AssertUnwindSafe(account),
            owner: AssertUnwindSafe(owner),
            charged: AtomicI64::new(0),
            reserve: AtomicI64::new(0),
            most: AtomicI64::new(0),
        }
    }

    /// The reserve to charge ahead beside `live` bytes of blocks.
    fn target(live: i64, most: i64) -> i64 {
        let target = (live / 8).min(most);
        if target < LEAST_RESERVE { 0 } else { target }
    }

    /// Grant `bytes` out of the reserve.
    fn take(&self, bytes: i64) -> bool {
        self.reserve
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |reserve| {
                reserve.checked_sub(bytes).filter(|left| *left >= 0)
            })
            .is_ok()
    }

    /// Take what the reserve has toward a grant of `bytes`.
    fn draw(&self, bytes: i64) -> Drawn<'_> {
        let mut drawn = 0;
        let _ = self
            .reserve
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |reserve| {
                drawn = reserve.clamp(0, bytes);
                (drawn > 0).then_some(reserve - drawn)
            });
        Drawn(self, drawn)
    }

    /// Record a charge the tracker already holds, `reserve` of it unused.
    fn admit(&self, charged: i64, reserve: i64) {
        self.charged.fetch_add(charged, Ordering::SeqCst);
        self.reserve.fetch_add(reserve, Ordering::SeqCst);
    }

    /// Take back a released block's `bytes`.
    fn put(&self, bytes: i64) {
        let reserve = self.reserve.fetch_add(bytes, Ordering::SeqCst) + bytes;
        let live = self.charged.load(Ordering::SeqCst) - reserve;
        if live <= 0 {
            return self.shrink(0);
        }
        let most = self.most.load(Ordering::Relaxed);
        let target = Self::target(live, most);
        let kept = KEPT_RESERVE.min(most);
        if reserve > (2 * target).max(kept) {
            self.shrink(target.max(kept / 2));
        }
    }

    /// Return the reserve beyond `target` to the tracker, and all of it if
    /// the lane's last block came back meanwhile.
    fn shrink(&self, mut target: i64) {
        loop {
            let Ok(reserve) =
                self.reserve
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |reserve| {
                        (reserve > target).then_some(target)
                    })
            else {
                return;
            };
            let excess = reserve - target;
            self.charged.fetch_sub(excess, Ordering::SeqCst);
            self.account.with_tracker(|statement| {
                self.owner
                    .release(statement, excess, BoundaryBytes::default());
                #[cfg(any(test, feature = "test-util"))]
                let tracker = self.owner.tracker(statement);
                row_budget_event!("refund", excess, tracker, BoundaryBytes::default());
            });
            // Between the two writes above, the release of the last block
            // still saw `excess` as live and left the reserve here. All of
            // these are SeqCst: either it sees the second write, or this
            // sees what it put back.
            if self.reserve.load(Ordering::SeqCst) != self.charged.load(Ordering::SeqCst) {
                return;
            }
            target = 0;
        }
    }
}

/// Reserve taken toward a grant, put back unless the grant is made.
struct Drawn<'a>(&'a Lane, i64);

impl Drop for Drawn<'_> {
    fn drop(&mut self) {
        if self.1 != 0 {
            // The lane's last block may have come back since it was taken.
            self.0.put(self.1);
        }
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        // Every block is back; what they and the reserve charged is left.
        self.shrink(0);
    }
}

impl HostRelease for Lane {
    unsafe fn release(&self, ptr: NonNull<u8>, layout: RetainedLayout, _: SiteId) {
        // SAFETY: the only HostBlock owning this allocation hands it back
        // on its final drop, with the original layout.
        unsafe { free(ptr, layout.layout()) };
        self.put(charged_bytes(layout).expect("a granted layout has a charge"));
    }
}

/// One spill binding's growth requests check the session's soft limit and
/// charge under this lock, one at a time.
type GrowthLock = Arc<std::sync::Mutex<()>>;

/// Where a grant is charged: the statement tracker, an operator tracker
/// attached to it, or an operator's [`ChargeFloor`].
#[derive(Clone)]
enum Owner {
    Statement,
    Tracker(Arc<Tracker>),
    Floor(Arc<ChargeFloor>),
}

impl Owner {
    fn tracker<'a>(&'a self, statement: &'a Arc<Tracker>) -> &'a Arc<Tracker> {
        match self {
            Self::Statement => statement,
            Self::Tracker(tracker) => tracker,
            Self::Floor(floor) => &floor.tracker,
        }
    }

    fn boundary_bytes(&self, site: SiteId, bytes: i64) -> BoundaryBytes {
        // The Projection floor owns its import, including that of a linked
        // Selection. Only the root Projection marks its result allocations.
        // Other owners charge the native tracker directly.
        let mut boundary = BoundaryBytes::default();
        if matches!(self, Self::Floor(_)) {
            if input_sites::contains(site) {
                boundary.input = bytes;
            } else if matches!(site, SiteId::DELIVERED_COLUMN | PROJECTION_OUTPUT_OBJECTS) {
                boundary.output = bytes;
            }
        }
        boundary
    }

    /// What the tracker is charged for `bytes` more live bytes: all of them,
    /// or what a floor charges beyond what it charged before.
    fn grow(&self, bytes: i64, boundary: BoundaryBytes) -> i64 {
        match self {
            Self::Floor(floor) => floor.change_live(bytes, boundary.input, boundary.output),
            _ => bytes,
        }
    }

    fn release(&self, statement: &Arc<Tracker>, bytes: i64, boundary: BoundaryBytes) {
        match self {
            Self::Floor(floor) => {
                floor.adjust(floor.change_live(-bytes, -boundary.input, -boundary.output));
            }
            _ => self.tracker(statement).release(bytes),
        }
    }

    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Statement, Self::Statement) => true,
            (Self::Tracker(a), Self::Tracker(b)) => Arc::ptr_eq(a, b),
            (Self::Floor(a), Self::Floor(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// One operator's charge of `max(floor, live)` on its own tracker, attached
/// to the statement tracker: `live` is what the operator holds (its native
/// chunk and the grants and retained bytes bound to this floor), `floor`
/// what the native executor it stands for charges up front (the native
/// ProjectionExec's chunks, `projection.rs`). The charge is one amount,
/// adjusted by the change of the maximum: live bytes under the floor charge
/// nothing more, and the floor is never added to them.
pub struct ChargeFloor {
    tracker: Arc<Tracker>,
    state: std::sync::Mutex<FloorState>,
}

#[derive(Default)]
struct FloorState {
    floor: i64,
    live: i64,
    charged: i64,
    boundary: ProjectionBoundaryUsage,
}

#[derive(Default, Clone, Copy)]
struct BoundaryBytes {
    input: i64,
    output: i64,
}

/// Conversion bytes and adjusted high-water marks under the Projection
/// tracker's existing quota charge. Both adjusted peaks preserve the floor
/// at every sample.
#[derive(Debug, Default, PartialEq, Eq, Clone, Copy)]
pub struct ProjectionBoundaryUsage {
    pub input_live: i64,
    pub input_peak: i64,
    pub output_live: i64,
    pub output_peak: i64,
    pub peak_without_input: i64,
    pub peak_without_boundaries: i64,
}

impl ChargeFloor {
    /// A floor of zero on `tracker` (already attached to the statement).
    #[must_use]
    pub fn new(tracker: Arc<Tracker>) -> Arc<Self> {
        Arc::new(Self {
            tracker,
            state: std::sync::Mutex::default(),
        })
    }

    /// Applies `change` and returns what the tracker must be charged (or,
    /// negative, released) for the charge to become `max(floor, live)`.
    /// The tracker is adjusted outside the lock: a quota action it runs
    /// may take other locks. Adjustments commute.
    fn change(&self, change: impl FnOnce(&mut FloorState)) -> i64 {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        change(&mut state);
        let target = state.floor.max(state.live);
        let delta = target - state.charged;
        state.charged = target;
        let floor = state.floor;
        let live_without_input = state.live - state.boundary.input_live;
        let boundary = &mut state.boundary;
        boundary.input_peak = boundary.input_peak.max(boundary.input_live);
        boundary.output_peak = boundary.output_peak.max(boundary.output_live);
        boundary.peak_without_input = boundary
            .peak_without_input
            .max(floor.max(live_without_input));
        boundary.peak_without_boundaries = boundary
            .peak_without_boundaries
            .max(floor.max(live_without_input - boundary.output_live));
        delta
    }

    fn change_live(&self, bytes: i64, input_bytes: i64, output_bytes: i64) -> i64 {
        self.change(|state| {
            state.live += bytes;
            state.boundary.input_live += input_bytes;
            state.boundary.output_live += output_bytes;
        })
    }

    fn adjust(&self, delta: i64) {
        if delta > 0 {
            self.tracker.consume(delta);
        } else if delta < 0 {
            self.tracker.release(-delta);
        }
    }

    /// `bytes` more (negative: fewer) live bytes.
    pub fn consume_live(&self, bytes: i64) {
        self.adjust(self.change_live(bytes, 0, 0));
    }

    /// Sets the floor: the native executor's up-front charge, or 0 once it
    /// would have released it (Close).
    pub fn set_floor(&self, floor: i64) {
        self.adjust(self.change(|state| state.floor = floor));
    }

    /// As [`set_floor`](Self::set_floor), for the native executor's
    /// up-front charge made while `statement` runs (Open, first Next). The
    /// grants under the floor charge nothing: this is the charge that can
    /// exceed the quota for them, as the native executor's own Consume
    /// does. In a build with host-parity hooks (`test-util`), a limit armed
    /// for the next grant (`host_parity_limit_next_grant`) applies to it
    /// when it grows the statement; the caller checks the statement after
    /// it. Without them it is the native charge alone.
    pub fn charge_floor(&self, statement: &StatementMemory, floor: i64) {
        let delta = self.change(|state| state.floor = floor);
        #[cfg(any(test, feature = "test-util"))]
        if delta > 0 && LIMITS_ARMED.load(std::sync::atomic::Ordering::SeqCst) != 0 {
            // As a grant's charge, alone: the statement's other gated charges
            // come before or after an armed refusal, not during it.
            statement.tiforth_account().with_tracker_alone(|_| {
                if take_limit_next_grant(statement, NATIVE_CHARGE_SITE) {
                    // Recorded before the charge: its limit action stops the
                    // statement, and another task can return that stop to the
                    // writer before this one returns (#216).
                    record_refusal(statement, NATIVE_CHARGE_SITE, delta);
                    consume_limited(statement, &self.tracker, delta);
                    debug_assert!(
                        statement.check().is_err(),
                        "an armed refusal left the statement running"
                    );
                } else {
                    self.adjust(delta);
                }
            });
            return;
        }
        #[cfg(not(any(test, feature = "test-util")))]
        let _ = statement;
        self.adjust(delta);
    }

    /// The floor, the live bytes, and the charge.
    #[must_use]
    pub fn charges(&self) -> (i64, i64, i64) {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (state.floor, state.live, state.charged)
    }

    #[must_use]
    pub fn boundary_usage(&self) -> ProjectionBoundaryUsage {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .boundary
    }

    #[must_use]
    pub fn tracker(&self) -> &Arc<Tracker> {
        &self.tracker
    }
}

impl Drop for ChargeFloor {
    fn drop(&mut self) {
        // Nothing live is left once the last grant that holds this floor
        // is gone: release the floor itself, for a run never closed.
        let charged = self.change(|state| {
            state.floor = 0;
            state.live = 0;
        });
        self.adjust(charged);
    }
}

// Host parity hooks: only this crate's tests and builds with the
// `test-util` feature have them (#216). Without it, no allocation takes a
// global lock, keeps a record or logs for them, and none reads whether a
// limit is armed: each charges as the native executor alone.
//
// Host parity hooks follow the session that owns the statement, not the
// thread that allocates: a TiForth step can run on any host worker. Each
// entry holds its session tracker weakly, not its address: while the entry
// is kept, the weak reference keeps the tracker's allocation, so no later
// session can reuse that address and find the entry as its own. Entries of
// a session already dropped are discarded (a refusal no test takes, a
// limit or a log a test armed and never ended).
#[cfg(any(test, feature = "test-util"))]
type HostParitySession = std::sync::Weak<Tracker>;

#[cfg(any(test, feature = "test-util"))]
fn host_parity_session(statement: &StatementMemory) -> HostParitySession {
    Arc::downgrade(statement.session_tracker())
}

#[cfg(any(test, feature = "test-util"))]
fn is_session(owner: &HostParitySession, statement: &StatementMemory) -> bool {
    std::ptr::eq(owner.as_ptr(), Arc::as_ptr(statement.session_tracker()))
}

/// Drops the entries of sessions already dropped, and as many from `armed`.
#[cfg(any(test, feature = "test-util"))]
fn discard_dropped<T>(
    entries: &mut Vec<(HostParitySession, T)>,
    armed: Option<&std::sync::atomic::AtomicUsize>,
) {
    let before = entries.len();
    entries.retain(|(owner, _)| owner.strong_count() != 0);
    if let Some(armed) = armed {
        armed.fetch_sub(before - entries.len(), std::sync::atomic::Ordering::SeqCst);
    }
}

// Armed sessions, each with the site it limits (`None`: any site).
#[cfg(any(test, feature = "test-util"))]
static LIMIT_NEXT_GRANT: std::sync::Mutex<Vec<(HostParitySession, Option<SiteId>)>> =
    std::sync::Mutex::new(Vec::new());
// Armed hooks; the allocation path reads only this while none is armed.
#[cfg(any(test, feature = "test-util"))]
static LIMITS_ARMED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Limit the session to fail the next nonempty grant of this statement's session.
#[cfg(any(test, feature = "test-util"))]
pub fn host_parity_limit_next_grant(statement: &StatementMemory) {
    arm_limit(statement, None);
}

/// As [`host_parity_limit_next_grant`], for the next nonempty grant at
/// `site` only: the grants at other sites before it charge as without a
/// limit. It stands for a quota between the statement before that grant
/// and after it.
#[cfg(any(test, feature = "test-util"))]
pub fn host_parity_limit_next_grant_at(statement: &StatementMemory, site: SiteId) {
    arm_limit(statement, Some(site));
}

#[cfg(any(test, feature = "test-util"))]
fn arm_limit(statement: &StatementMemory, site: Option<SiteId>) {
    let mut armed = LIMIT_NEXT_GRANT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    discard_dropped(&mut armed, Some(&LIMITS_ARMED));
    assert!(armed.iter().all(|(owner, _)| !is_session(owner, statement)));
    armed.push((host_parity_session(statement), site));
    LIMITS_ARMED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(any(test, feature = "test-util"))]
fn take_limit_next_grant(statement: &StatementMemory, site: SiteId) -> bool {
    if LIMITS_ARMED.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return false;
    }
    let mut armed = LIMIT_NEXT_GRANT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    discard_dropped(&mut armed, Some(&LIMITS_ARMED));
    let limited = |(owner, at): &(HostParitySession, Option<SiteId>)| {
        is_session(owner, statement) && at.is_none_or(|at| at == site)
    };
    let Some(index) = armed.iter().position(limited) else {
        return false;
    };
    armed.swap_remove(index);
    LIMITS_ARMED.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    true
}

// A recording session's grants: site, size class and growth.
#[cfg(any(test, feature = "test-util"))]
type GrantLog = Vec<(SiteId, i64, i64)>;

#[cfg(any(test, feature = "test-util"))]
static GRANT_LOGS: std::sync::Mutex<Vec<(HostParitySession, GrantLog)>> =
    std::sync::Mutex::new(Vec::new());
// Recording sessions; the allocation path reads only this while none records.
#[cfg(any(test, feature = "test-util"))]
static GRANTS_RECORDED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Record each grant of this statement's session from now on: its site, its
/// class and what it charged (0 for a grant a floor absorbs).
#[cfg(any(test, feature = "test-util"))]
pub fn host_parity_record_grants(statement: &StatementMemory) {
    let mut logs = GRANT_LOGS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    discard_dropped(&mut logs, Some(&GRANTS_RECORDED));
    assert!(logs.iter().all(|(owner, _)| !is_session(owner, statement)));
    logs.push((host_parity_session(statement), Vec::new()));
    GRANTS_RECORDED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

/// How many grants this statement's session has recorded so far, if it records.
#[cfg(any(test, feature = "test-util"))]
pub fn host_parity_recorded_grants(statement: &StatementMemory) -> Option<usize> {
    if GRANTS_RECORDED.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return None;
    }
    let logs = GRANT_LOGS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    logs.iter()
        .find(|(owner, _)| is_session(owner, statement))
        .map(|(_, grants)| grants.len())
}

/// Stop recording this statement's session; its grants as `(site, class, charged)`.
#[cfg(any(test, feature = "test-util"))]
pub fn host_parity_take_grants(statement: &StatementMemory) -> Vec<(SiteId, i64, i64)> {
    let mut logs = GRANT_LOGS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let index = logs
        .iter()
        .position(|(owner, _)| is_session(owner, statement))
        .expect("grants not recorded for this session");
    GRANTS_RECORDED.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    logs.swap_remove(index).1
}

#[cfg(any(test, feature = "test-util"))]
fn record_grant(statement: &StatementMemory, site: SiteId, class: i64, grow: i64) {
    if GRANTS_RECORDED.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return;
    }
    let mut logs = GRANT_LOGS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, grants)) = logs
        .iter_mut()
        .find(|(owner, _)| is_session(owner, statement))
    {
        grants.push((site, class, grow));
    }
}

/// The site recorded for a refused [`ChargeFloor::charge_floor`]: the
/// native executor's up-front charge, made at no TiForth allocation site.
#[cfg(any(test, feature = "test-util"))]
pub const NATIVE_CHARGE_SITE: SiteId = SiteId::host(0);

/// Charges `grow` to `tracker` as a charge that reaches the session's
/// quota: the armed host-parity limit refuses this charge. Unless the
/// charge itself reaches a limit, the session's limit actions then run
/// through the entry a reached limit runs them by. The session's limit is
/// never changed, so no other charge of the statement, on any thread, can
/// reach it in this one's place (#tiforth-general:#50).
#[cfg(any(test, feature = "test-util"))]
fn consume_limited(statement: &StatementMemory, tracker: &Arc<Tracker>, grow: i64) {
    if !tracker.consume_and_check_exceed(grow) {
        statement.session_tracker().run_limit_actions();
    }
}

// Each refusal: its session, and its site and bytes.
#[cfg(any(test, feature = "test-util"))]
static REFUSALS: std::sync::Mutex<Vec<(HostParitySession, (SiteId, i64))>> =
    std::sync::Mutex::new(Vec::new());

/// The refused allocation recorded for this statement's session, if any.
#[cfg(any(test, feature = "test-util"))]
pub fn host_parity_take_refusal(statement: &StatementMemory) -> Option<(SiteId, i64)> {
    let mut refusals = REFUSALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    discard_dropped(&mut refusals, None);
    let mut sites = Vec::new();
    refusals.retain(|(owner, refused)| {
        let mine = is_session(owner, statement);
        if mine {
            sites.push(*refused);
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
    bind_with_owner(statement, Owner::Statement)
}

/// As [`bind_page`], charging the pages to an operator's [`ChargeFloor`].
pub fn bind_page_floor(
    statement: &StatementMemory,
    floor: Arc<ChargeFloor>,
) -> Result<tiforth_memory::HostMemory, MemoryError> {
    bind_with_owner(statement, Owner::Floor(floor))
}

/// As [`bind_page`], charging the pages to `owner`, an operator tracker
/// already attached to the statement tracker: they count toward the
/// statement as before, under the operator's id.
pub fn bind_page_on(
    statement: &StatementMemory,
    owner: Arc<Tracker>,
) -> Result<tiforth_memory::HostMemory, MemoryError> {
    bind_with_owner(statement, Owner::Tracker(owner))
}

/// Charge a shared grouping table to the native operator controlling spill.
/// The caller attaches the operator tracker before the table can allocate.
/// Its growth requests (`HostAllocator::allocate_growth`), which the
/// operator replaces by spilling when refused, are refused before they
/// would take the session to its soft limit.
pub fn bind_spill_groups(
    statement: &StatementMemory,
    owner: Arc<Tracker>,
) -> Result<tiforth_memory::HostMemory, MemoryError> {
    bind_allocator(
        statement,
        Owner::Tracker(owner),
        Some(GrowthLock::default()),
    )
}

fn bind_with_owner(
    statement: &StatementMemory,
    owner: Owner,
) -> Result<tiforth_memory::HostMemory, MemoryError> {
    bind_allocator(statement, owner, None)
}

fn bind_allocator(
    statement: &StatementMemory,
    owner: Owner,
    growth: Option<GrowthLock>,
) -> Result<tiforth_memory::HostMemory, MemoryError> {
    if !statement.allows_tiforth_page_budget() {
        return Err(MemoryError::Denied);
    }
    Ok(tiforth_memory::HostMemory::new(Arc::new(
        StatementAllocator {
            statement: statement.clone(),
            owner,
            growth,
            lanes: Default::default(),
        },
    )))
}

// A release keeps the charged statement, never a lookup in the current
// session. The bound tracker operation is valid during unwind and is
// synchronized with StatementLifetime::finish on the host side.
struct Origin {
    account: AssertUnwindSafe<Arc<TiForthStatementAccount>>,
    owner: AssertUnwindSafe<Owner>,
    bytes: i64,
    boundary: BoundaryBytes,
}

/// A charge for existing executor-owned objects, released with their owner.
pub struct RetainedBytes {
    _origin: Origin,
}

impl RetainedBytes {
    /// Move accounting for objects shared by two pages on the same statement.
    /// Projection calls this with the input page as the source, so the
    /// shared objects have one original attribution. The receiving page
    /// can hold both imported objects and the objects it created.
    pub fn transfer_to(&mut self, target: &mut Self, bytes: usize) {
        assert!(Arc::ptr_eq(&self._origin.account, &target._origin.account));
        assert!(self._origin.owner.same(&target._origin.owner));
        let bytes = i64::try_from(bytes).expect("retained object bytes fit the tracker");
        assert!(bytes <= self._origin.bytes);
        assert_eq!(self._origin.boundary.output, 0);
        let input_bytes = if self._origin.boundary.input == 0 {
            0
        } else {
            assert_eq!(self._origin.boundary.input, self._origin.bytes);
            bytes
        };
        target._origin.bytes = target
            ._origin
            .bytes
            .checked_add(bytes)
            .expect("retained owner bytes");
        target._origin.boundary.input += input_bytes;
        self._origin.bytes -= bytes;
        self._origin.boundary.input -= input_bytes;
    }
}

pub fn retain_bytes(
    statement: &StatementMemory,
    bytes: usize,
    site: SiteId,
) -> Result<RetainedBytes, MemoryError> {
    retain_bytes_on(statement, bytes, site, None)
}

/// As [`retain_bytes`], charged to `floor` when given.
pub fn retain_bytes_on(
    statement: &StatementMemory,
    bytes: usize,
    site: SiteId,
    floor: Option<&Arc<ChargeFloor>>,
) -> Result<RetainedBytes, MemoryError> {
    let bytes = i64::try_from(bytes).map_err(|_| MemoryError::InvalidLayout)?;
    let account = statement.tiforth_account();
    let owner = floor.map_or(Owner::Statement, |floor| Owner::Floor(floor.clone()));
    let mut origin = Origin {
        account: AssertUnwindSafe(Arc::clone(&account)),
        owner: AssertUnwindSafe(owner.clone()),
        bytes: 0,
        boundary: BoundaryBytes::default(),
    };
    account.with_tracker(|statement_tracker| {
        let tracker = owner.tracker(statement_tracker);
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
        origin.boundary = owner.boundary_bytes(site, bytes);
        let grow = owner.grow(bytes, origin.boundary);
        if grow != 0 {
            tracker.consume(grow);
        }
        row_budget_event!("charge", grow, tracker, origin.boundary);
        let outcome = statement.check().map_err(|_| MemoryError::Denied);
        #[cfg(any(test, feature = "test-util"))]
        if outcome.is_err() {
            record_refusal(statement, site, bytes);
        }
        outcome
    })?;
    Ok(RetainedBytes { _origin: origin })
}

/// Optional spill storage must leave the current execution able to use
/// its ordinary I/O path. Reject projected soft or hard crossings before
/// any charge, and count only live storage owned by the returned buffer.
pub fn try_spill_buffer(
    statement: &StatementMemory,
    size: usize,
    site: SiteId,
) -> Result<Option<SpillBuffer>, MemoryError> {
    // Host parity records a refusal at `site` (`record_refusal`).
    #[cfg(not(any(test, feature = "test-util")))]
    let _ = site;
    let account = statement.tiforth_account();
    let Some(permit) = account.reserve_spill_buffer(size) else {
        return Ok(None);
    };
    let bytes = i64::try_from(size).map_err(|_| MemoryError::InvalidLayout)?;
    let mut origin = Origin {
        account: AssertUnwindSafe(account.clone()),
        owner: AssertUnwindSafe(Owner::Statement),
        bytes: 0,
        boundary: BoundaryBytes::default(),
    };
    let admitted = account.try_with_tracker_alone(|tracker| {
        if statement.is_finished() {
            return Err(MemoryError::HostClosing);
        }
        statement.check().map_err(|_| MemoryError::Denied)?;
        for tracker in [tracker, statement.session_tracker()] {
            let projected = tracker
                .bytes_consumed()
                .checked_add(tracker.bytes_released())
                .and_then(|total| total.checked_add(bytes))
                .ok_or(MemoryError::InvalidLayout)?;
            if [tracker.get_bytes_soft_limit(), tracker.get_bytes_limit()]
                .into_iter()
                .any(|limit| limit > 0 && projected >= limit)
                && !statement.allows_spill_buffer_past_query_quota(tracker)
            {
                return Ok(false);
            }
        }
        // Keep the ordinary accounting and OOM actions on both paths.
        origin.bytes = bytes;
        tracker.consume(bytes);
        row_budget_event!("charge", bytes, tracker, origin.boundary);
        if statement.check().is_err() {
            #[cfg(any(test, feature = "test-util"))]
            record_refusal(statement, site, bytes);
            return Err(MemoryError::Denied);
        }
        Ok(true)
    });
    if !admitted.transpose()?.unwrap_or(false) {
        return Ok(None);
    }
    let mut buffer = Vec::new();
    if buffer.try_reserve_exact(size).is_err() {
        return Ok(None);
    }
    buffer.resize(size, 0);
    Ok(Some(SpillBuffer {
        buffer: buffer.into_boxed_slice(),
        _charge: RetainedBytes { _origin: origin },
        _permit: permit,
    }))
}

pub struct SpillBuffer {
    pub buffer: Box<[u8]>,
    _charge: RetainedBytes,
    _permit: tidb_variable::mem_quota::SpillBufferPermit,
}

impl Drop for Origin {
    fn drop(&mut self) {
        if self.bytes != 0 {
            self.account.with_tracker(|statement_tracker| {
                self.owner
                    .release(statement_tracker, self.bytes, self.boundary);
                #[cfg(any(test, feature = "test-util"))]
                let tracker = self.owner.tracker(statement_tracker);
                row_budget_event!("refund", self.bytes, tracker, self.boundary);
            });
        }
    }
}

impl HostRelease for Origin {
    unsafe fn release(&self, ptr: NonNull<u8>, layout: RetainedLayout, _: SiteId) {
        // SAFETY: the only HostBlock owning this allocation hands it back
        // on its final drop, with the original layout.
        unsafe { free(ptr, layout.layout()) };
        // HostBlock now drops its sole Arc<Origin>, returning the native charge.
    }
}

#[cfg(any(test, feature = "test-util"))]
fn record_refusal(statement: &StatementMemory, site: SiteId, bytes: i64) {
    let mut refusals = REFUSALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // Only host parity takes these. Bound what a long-lived server keeps.
    discard_dropped(&mut refusals, None);
    if refusals.len() == 1024 {
        refusals.remove(0);
    }
    refusals.push((host_parity_session(statement), (site, bytes)));
    drop(refusals);
    eprintln!("TiForth statement allocation refused site={site} bytes={bytes}");
}

/// Fresh storage, or an aligned dangling pointer for an empty layout.
fn alloc(layout: Layout) -> Result<NonNull<u8>, MemoryError> {
    if layout.size() == 0 {
        return Ok(NonNull::new(layout.align() as *mut u8).expect("layout alignment is nonzero"));
    }
    // SAFETY: the layout is nonzero.
    #[cfg(feature = "jemalloc")]
    let raw =
        unsafe { ffi::mallocx(layout.size(), ffi::MALLOCX_ALIGN(layout.align())).cast::<u8>() };
    #[cfg(not(feature = "jemalloc"))]
    let raw = unsafe { System.alloc(layout) };
    NonNull::new(raw).ok_or(MemoryError::AllocationFailure)
}

/// # Safety
/// `ptr` came from [`alloc`] for this layout and is not used again.
unsafe fn free(ptr: NonNull<u8>, layout: Layout) {
    if layout.size() == 0 {
        return;
    }
    // SAFETY: the caller returns the storage once, with its layout.
    #[cfg(feature = "jemalloc")]
    unsafe {
        ffi::dallocx(ptr.as_ptr().cast(), 0)
    };
    #[cfg(not(feature = "jemalloc"))]
    unsafe {
        System.dealloc(ptr.as_ptr(), layout)
    };
}

/// Whether a host-parity hook watches the grants of this statement's
/// session, which it then sees one by one, each with its own charge.
#[cfg(any(test, feature = "test-util"))]
fn grants_watched(statement: &StatementMemory) -> bool {
    fn watches<T>(
        armed: &AtomicUsize,
        entries: &std::sync::Mutex<Vec<(HostParitySession, T)>>,
        statement: &StatementMemory,
    ) -> bool {
        armed.load(Ordering::SeqCst) != 0
            && entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .any(|(owner, _)| is_session(owner, statement))
    }
    watches(&LIMITS_ARMED, &LIMIT_NEXT_GRANT, statement)
        || watches(&GRANTS_RECORDED, &GRANT_LOGS, statement)
}
#[cfg(not(any(test, feature = "test-util")))]
fn grants_watched(_: &StatementMemory) -> bool {
    false
}

impl StatementAllocator {
    /// The calling thread's lane. A floor charges `max(floor, live)` with
    /// each grant's site, so its grants have none.
    fn lane(&self) -> Option<&Arc<Lane>> {
        if matches!(self.owner, Owner::Floor(_)) {
            return None;
        }
        Some(self.lanes[lane_index()].get_or_init(|| {
            Arc::new(Lane::new(
                self.statement.tiforth_account(),
                self.owner.clone(),
            ))
        }))
    }

    fn running(&self) -> Result<(), MemoryError> {
        if self.statement.is_finished() {
            return Err(MemoryError::HostClosing);
        }
        self.statement.check().map_err(|_| MemoryError::Denied)
    }

    /// Grant `bytes` out of the thread's reserve, if it has them.
    fn take_reserved(&self, bytes: i64) -> Result<Option<&Arc<Lane>>, MemoryError> {
        let Some(lane) = self.lane() else {
            return Ok(None);
        };
        if bytes == 0 || grants_watched(&self.statement) {
            return Ok(None);
        }
        self.running()?;
        Ok(lane.take(bytes).then_some(lane))
    }

    /// Return every lane's reserve.
    fn return_reserves(&self) {
        for lane in self.lanes.iter().filter_map(OnceLock::get) {
            lane.shrink(0);
        }
    }

    /// For the trackers a charge counts toward, the bytes it can add before
    /// one of them reaches its soft or hard limit, and the most a lane may
    /// reserve under the smallest limit.
    fn room(&self, statement: &Arc<Tracker>) -> (i64, i64) {
        let mut room = (i64::MAX, MOST_RESERVE);
        for tracker in [
            self.owner.tracker(statement),
            statement,
            self.statement.session_tracker(),
        ] {
            let used = tracker
                .bytes_consumed()
                .saturating_add(tracker.bytes_released());
            for limit in [tracker.get_bytes_soft_limit(), tracker.get_bytes_limit()] {
                if limit > 0 {
                    room.0 = room.0.min(limit.saturating_sub(used));
                    room.1 = room.1.min(limit / 4096);
                }
            }
        }
        room
    }

    /// Charge the trackers for a block of `class` bytes, and for the lane's
    /// new reserve where the limits leave room for both.
    fn charge(
        &self,
        class: i64,
        site: SiteId,
        lane: Option<&Arc<Lane>>,
    ) -> Result<Origin, MemoryError> {
        let statement = &self.statement;
        let account = statement.tiforth_account();
        let mut drawn = None;
        let mut reserve = 0;
        if let Some(lane) = lane
            && !grants_watched(&self.statement)
        {
            let (left, most) = account.with_tracker(|tracker| self.room(tracker));
            lane.most.store(most, Ordering::Relaxed);
            if class >= left {
                self.return_reserves();
            } else {
                let live =
                    lane.charged.load(Ordering::SeqCst) - lane.reserve.load(Ordering::SeqCst);
                drawn = Some(lane.draw(class));
                let target = Lane::target(live + class, most);
                if target < left - class {
                    reserve = target;
                }
            }
        }
        let missing = class - drawn.as_ref().map_or(0, |drawn| drawn.1);
        // Arm before native Consume: quota actions run after charging the tree
        // and may unwind. Drop runs outside the native account lock.
        let mut charge = Origin {
            account: AssertUnwindSafe(Arc::clone(&account)),
            owner: AssertUnwindSafe(self.owner.clone()),
            bytes: 0,
            boundary: BoundaryBytes::default(),
        };
        let charge_here = |statement_tracker: &Arc<Tracker>| {
            let tracker = self.owner.tracker(statement_tracker);
            self.running()?;
            let bytes = missing + reserve;
            // The selected non-arbitrated ancestry is operator (when present)
            // -> statement -> session.
            // Avoid overflowing the native signed accounting before Consume.
            for account in [tracker, statement_tracker, statement.session_tracker()] {
                account
                    .bytes_consumed()
                    .checked_add(bytes)
                    .and_then(|total| total.checked_add(account.bytes_released()))
                    .ok_or(MemoryError::InvalidLayout)?;
            }
            charge.bytes = bytes;
            charge.boundary = self.owner.boundary_bytes(site, bytes);
            // A floor charges only what the grant adds above it. A grant it
            // absorbs adds nothing to the statement: no limit can refuse it.
            let grow = self.owner.grow(bytes, charge.boundary);

            #[cfg(any(test, feature = "test-util"))]
            let armed = grow > 0 && take_limit_next_grant(statement, site);
            #[cfg(any(test, feature = "test-util"))]
            if armed {
                // Recorded before the charge: its limit action stops the
                // statement, and another task can return that stop to the
                // writer before this one returns (#216).
                record_refusal(statement, site, class);
                consume_limited(statement, tracker, grow);
            } else if grow != 0 {
                tracker.consume(grow);
            }
            #[cfg(not(any(test, feature = "test-util")))]
            if grow != 0 {
                tracker.consume(grow);
            }
            row_budget_event!("charge", grow, tracker, charge.boundary);
            #[cfg(any(test, feature = "test-util"))]
            record_grant(statement, site, class, grow);
            if statement.check().is_err() {
                #[cfg(any(test, feature = "test-util"))]
                if !armed {
                    record_refusal(statement, site, class);
                }
                return Err(MemoryError::Denied);
            }
            #[cfg(any(test, feature = "test-util"))]
            debug_assert!(!armed, "an armed refusal left the statement running");
            Ok(())
        };
        // While a host-parity limit is armed, each charge runs alone: the
        // statement's other gated charges come before or after the refused
        // one, not during it. The refusal itself changes no limit
        // (`consume_limited`).
        #[cfg(any(test, feature = "test-util"))]
        let charged = if LIMITS_ARMED.load(std::sync::atomic::Ordering::SeqCst) == 0 {
            account.with_tracker(charge_here)
        } else {
            account.with_tracker_alone(charge_here)
        };
        #[cfg(not(any(test, feature = "test-util")))]
        let charged = account.with_tracker(charge_here);
        charged?;
        // The lane holds the charge from here on.
        if let Some(lane) = lane {
            lane.admit(missing + reserve, reserve);
            charge.bytes = 0;
            if let Some(drawn) = &mut drawn {
                drawn.1 = 0;
            }
        }
        Ok(charge)
    }

    /// Charge the trackers for a block and allocate it.
    fn grant(
        &self,
        layout: RetainedLayout,
        site: SiteId,
        class: i64,
    ) -> Result<HostBlock, MemoryError> {
        let lane = self.lane();
        let charge = self.charge(class, site, lane)?;
        if let Some(lane) = lane {
            return Self::block(layout, site, class, lane);
        }
        let ptr = alloc(layout.layout())?;
        // SAFETY: fresh unique storage (or aligned empty pointer), whose
        // charge its own origin returns.
        Ok(unsafe { HostBlock::from_raw_parts(ptr, layout, site, Arc::new(charge)) })
    }

    /// Allocate a block whose charge `lane` holds.
    fn block(
        layout: RetainedLayout,
        site: SiteId,
        class: i64,
        lane: &Arc<Lane>,
    ) -> Result<HostBlock, MemoryError> {
        let ptr = alloc(layout.layout()).inspect_err(|_| lane.put(class))?;
        // SAFETY: fresh unique storage (or aligned empty pointer); the lane
        // takes its charge back with it.
        Ok(unsafe { HostBlock::from_raw_parts(ptr, layout, site, Arc::clone(lane) as _) })
    }
}

impl HostAllocator for StatementAllocator {
    fn allocate(
        self: Arc<Self>,
        layout: RetainedLayout,
        site: SiteId,
    ) -> Result<HostBlock, MemoryError> {
        let class = charged_bytes(layout)?;
        match self.take_reserved(class)? {
            Some(lane) => Self::block(layout, site, class, lane),
            None => self.grant(layout, site, class),
        }
    }

    /// A spill binding's growth: check before charge. Under the binding's
    /// growth lock, a request the session would reach its soft limit with
    /// (`consumed + released + class >= soft`, the comparison of
    /// `Tracker::consume`) is refused without touching any tracker: no
    /// charge, no peak, no quota action, no kill. The operator spills
    /// instead. Below it the request is an ordinary grant, charged under
    /// the lock, so two growth requests that fit only one at a time are
    /// not both granted. Without a soft limit, and for other bindings, it
    /// is an ordinary allocation.
    fn allocate_growth(
        self: Arc<Self>,
        layout: RetainedLayout,
        site: SiteId,
    ) -> Result<HostBlock, MemoryError> {
        // What `allocate` charges: the class, all of it on the binding's
        // operator tracker (a spill binding has no floor).
        let class = charged_bytes(layout)?;
        // The reserve is charged already, below the soft limit.
        if let Some(lane) = self.take_reserved(class)? {
            return Self::block(layout, site, class, lane);
        }
        let Some(growth) = &self.growth else {
            return self.grant(layout, site, class);
        };
        let session = self.statement.session_tracker();
        let soft = session.get_bytes_soft_limit();
        if soft <= 0 || self.statement.is_finished() {
            return self.grant(layout, site, class);
        }
        let _growth = growth
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let reached = || {
            session
                .bytes_consumed()
                .checked_add(session.bytes_released())
                .and_then(|bytes| bytes.checked_add(class))
                .map(|bytes| bytes >= soft)
                .ok_or(MemoryError::InvalidLayout)
        };
        if reached()? {
            self.return_reserves();
            if reached()? {
                return Err(MemoryError::Denied);
            }
        }
        self.grant(layout, site, class)
    }
}

/// What a retained allocation charges the statement, and returns on
/// release: its allocator size class, or the layout's declared retained
/// charge when that is larger (TiForth's `RetainedLayout::charge`, which
/// the TiKV and TiFlash adapters charge too).
fn charged_bytes(layout: RetainedLayout) -> Result<i64, MemoryError> {
    let charge = i64::try_from(layout.charge()).map_err(|_| MemoryError::InvalidLayout)?;
    Ok(charge_bytes(layout.layout())?.max(charge))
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
    use std::sync::Barrier;
    use std::sync::atomic::Ordering::SeqCst;
    use tidb_sqlkiller::KillSignal;
    use tidb_vardef::OomAction;
    use tidb_variable::mem_quota::SessionMemory;

    const SITE: SiteId = SiteId::host(7);

    #[test]
    fn optional_spill_buffers_can_cross_only_the_log_query_quota() {
        let log = StatementMemory::new(64, OomAction::Log, 1);
        let buffer = try_spill_buffer(&log, 128, SITE).unwrap().unwrap();
        assert_eq!(buffer.buffer.len(), 128);
        assert_eq!(log.stmt_tracker().bytes_consumed(), 128);
        assert_eq!(log.session_tracker().bytes_consumed(), 128);
        drop(buffer);
        assert_eq!(log.stmt_tracker().bytes_consumed(), 0);
        assert_eq!(log.session_tracker().bytes_consumed(), 0);

        log.stmt_tracker().set_bytes_limit(64);
        assert!(try_spill_buffer(&log, 128, SITE).unwrap().is_none());
        assert_eq!(log.session_tracker().bytes_consumed(), 0);

        let cancel = StatementMemory::new(64, OomAction::Cancel, 2);
        assert!(try_spill_buffer(&cancel, 128, SITE).unwrap().is_none());
        assert_eq!(cancel.session_tracker().bytes_consumed(), 0);
        assert!(cancel.check().is_ok());
    }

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

    /// What a block of `request` charges.
    fn block_class(request: RetainedLayout) -> i64 {
        charged_bytes(request).unwrap()
    }

    // A lane's reserve stays within its bounds while blocks come and go on
    // several threads, and the trackers are at 0 once the blocks are back,
    // whichever thread returned them, with the binding still alive.
    #[test]
    fn reserves_are_bounded_and_returned_with_the_last_block() {
        const THREADS: usize = 5;
        let stmt = StatementMemory::new(-1, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let host = bind(&stmt).unwrap();
        let request = RetainedLayout::new(96, 8, 0).unwrap();
        let class = block_class(request);
        for blocks in [64, 4096, 40960] {
            let mut held: Vec<_> = std::thread::scope(|scope| {
                let threads: Vec<_> = (0..THREADS)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut held = Vec::new();
                            for k in 0..blocks {
                                held.push(host.try_allocate(request, SITE).unwrap());
                                if k % 3 == 0 {
                                    held.swap_remove(k / 3);
                                }
                            }
                            held
                        })
                    })
                    .collect();
                threads
                    .into_iter()
                    .flat_map(|thread| thread.join().unwrap())
                    .collect()
            });
            let live = held.len() as i64 * class;
            let reserve = stmt.stmt_tracker().bytes_consumed() - live;
            let most = THREADS as i64 * 2 * MOST_RESERVE;
            assert!(
                (0..=(live / 4).min(most).max(THREADS as i64 * KEPT_RESERVE)).contains(&reserve),
                "{reserve} bytes in reserve beside {live}"
            );
            if blocks != 64 {
                assert_ne!(reserve, 0);
            }
            held.truncate(1);
            let kept = stmt.stmt_tracker().bytes_consumed() - class;
            assert!((0..=KEPT_RESERVE).contains(&kept), "{kept} bytes kept");
            drop(held);
            assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
            assert_eq!(stmt.session_tracker().bytes_consumed(), 0);
        }
    }

    // Several threads release one lane's blocks at once, each round to the
    // last: whichever comes last, and whoever returns reserve meanwhile,
    // nothing stays charged.
    #[test]
    fn a_lanes_last_block_returns_its_reserve_on_any_thread() {
        const THREADS: usize = 4;
        const ROUNDS: usize = 4000;
        const BLOCKS: usize = 24;
        let stmt = StatementMemory::new(-1, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let host = bind(&stmt).unwrap();
        let request = RetainedLayout::new(1000, 8, 0).unwrap();
        let shares: [std::sync::Mutex<Vec<tiforth_memory::HostAllocation>>; THREADS] =
            Default::default();
        let start = Barrier::new(THREADS + 1);
        let end = Barrier::new(THREADS + 1);
        let kept = std::thread::scope(|scope| {
            for share in &shares {
                let (start, end) = (&start, &end);
                scope.spawn(move || {
                    for _ in 0..ROUNDS {
                        start.wait();
                        drop(std::mem::take(&mut *share.lock().unwrap()));
                        end.wait();
                    }
                });
            }
            // Not asserted here: the other threads would wait for this one.
            let mut kept = Vec::new();
            for round in 0..ROUNDS {
                for k in 0..BLOCKS + round % THREADS {
                    let block = host.try_allocate(request, SITE).unwrap();
                    shares[k % THREADS].lock().unwrap().push(block);
                }
                start.wait();
                end.wait();
                let charged = stmt.stmt_tracker().bytes_consumed();
                if charged != 0 {
                    kept.push((round, charged));
                }
            }
            kept
        });
        assert!(kept.is_empty(), "charged without a block: {kept:?}");
    }

    // A grant that is refused puts back the reserve it had taken after the
    // lane's last block came back: that returns it to the tracker.
    #[test]
    fn a_refused_grant_leaves_no_reserve_behind_the_last_block() {
        let stmt = StatementMemory::new(-1, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let lane = Lane::new(stmt.tiforth_account(), Owner::Statement);
        stmt.stmt_tracker().consume(5000);
        lane.admit(5000, 4000);
        let drawn = lane.draw(3000);
        assert_eq!(drawn.1, 3000);
        lane.put(1000);
        drop(drawn);
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
        assert_eq!(lane.reserve.load(SeqCst), 0);
    }

    // One thread's own peak is what its live blocks reached, however it
    // frees and allocates, while the operator is small.
    #[test]
    fn a_small_operators_peak_is_exact() {
        // Another session's recorded grants change nothing here.
        let watched = StatementMemory::new(-1, OomAction::Cancel, 2);
        host_parity_record_grants(&watched);
        let stmt = StatementMemory::new(-1, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let host = bind(&stmt).unwrap();
        let held = host
            .try_allocate(RetainedLayout::new(64, 8, 0).unwrap(), SITE)
            .unwrap();
        let mut live = stmt.stmt_tracker().bytes_consumed();
        let (base, mut peak) = (live, live);
        let mut blocks = std::collections::VecDeque::new();
        for step in 0..2000usize {
            let request = RetainedLayout::new(16 + step * 37 % 700, 8, 0).unwrap();
            blocks.push_back((
                host.try_allocate(request, SITE).unwrap(),
                block_class(request),
            ));
            live += block_class(request);
            peak = peak.max(live);
            if blocks.len() > step % 11 {
                live -= blocks.pop_front().unwrap().1;
            }
            let charged = stmt.stmt_tracker().bytes_consumed();
            assert!(
                (live..=live + KEPT_RESERVE).contains(&charged),
                "step {step}"
            );
        }
        assert_eq!(stmt.stmt_tracker().max_consumed(), peak);
        assert_eq!(host_parity_take_grants(&watched), []);
        drop(blocks);
        assert!(stmt.stmt_tracker().bytes_consumed() <= base + KEPT_RESERVE);
        drop(held);
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
    }

    // Reserves refuse nothing: next to the quota, and for a growth request
    // next to the soft limit, exactly as many blocks are granted as when
    // each block is charged alone, although other threads hold reserves.
    #[test]
    fn a_limit_takes_the_reserves_before_it_refuses() {
        const BLOCKS: i64 = 8192;
        let request = RetainedLayout::new(4000, 64, 0).unwrap();
        let class = block_class(request);
        for growth in [false, true] {
            let stmt = if growth {
                let stmt = StatementMemory::new(-1, OomAction::Cancel, 1);
                // The soft limit is 80% of the hard one.
                let limit = (BLOCKS * class + class / 2) * 10 / 8;
                stmt.session_tracker().set_bytes_limit(limit);
                let soft = stmt.session_tracker().get_bytes_soft_limit();
                assert_eq!((soft - 1) / class, BLOCKS);
                stmt
            } else {
                StatementMemory::new(BLOCKS * class + class / 2, OomAction::Cancel, 1)
                    .with_tmp_storage_on_oom(false)
            };
            let host = if growth {
                bind_spill_groups(&stmt, stmt.operator_tracker(9))
                    .unwrap()
                    .growth()
            } else {
                bind(&stmt).unwrap()
            };
            let mut granted = Vec::new();
            for _ in 0..3 {
                let more = std::thread::scope(|scope| {
                    let fill = || {
                        (0..BLOCKS / 4)
                            .map(|_| host.try_allocate(request, SITE).unwrap())
                            .collect::<Vec<_>>()
                    };
                    scope.spawn(fill).join().unwrap()
                });
                granted.extend(more);
            }
            assert!(
                stmt.session_tracker().bytes_consumed() > granted.len() as i64 * class,
                "no thread holds a reserve"
            );
            let refused = loop {
                match host.try_allocate(request, SITE) {
                    Ok(block) => granted.push(block),
                    Err(error) => break error,
                }
            };
            assert!(matches!(refused, MemoryError::Denied));
            assert_eq!(granted.len() as i64, BLOCKS, "growth: {growth}");
            assert_eq!(stmt.check().is_ok(), growth);
            assert_eq!(
                stmt.session_tracker().bytes_consumed(),
                granted.len() as i64 * class
            );
            drop(granted);
            assert_eq!(stmt.session_tracker().bytes_consumed(), 0);
        }
    }

    // However a statement ends, no reserve outlives its threads' blocks,
    // although the binding does: all of them finished, one was refused a
    // grant, or a KILL stopped them. A stopped statement gets no grant out of
    // a reserve either.
    #[test]
    fn every_reserve_is_back_when_a_statement_ends() {
        const THREADS: i64 = 4;
        const BLOCKS: i64 = 2048;
        enum End {
            Finished,
            Refused,
            Killed,
        }
        let request = RetainedLayout::new(1000, 8, 0).unwrap();
        let class = block_class(request);
        let live = THREADS * BLOCKS * class;
        for end in [End::Finished, End::Refused, End::Killed] {
            let stmt =
                StatementMemory::new(2 * live, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
            let operator = stmt.operator_tracker(9);
            let host = bind_page_on(&stmt, operator.clone()).unwrap();
            let filled = Barrier::new(THREADS as usize + 1);
            let ended = Barrier::new(THREADS as usize + 1);
            std::thread::scope(|scope| {
                for _ in 0..THREADS {
                    scope.spawn(|| {
                        let held: Vec<_> = (0..BLOCKS)
                            .map(|_| host.try_allocate(request, SITE).unwrap())
                            .collect();
                        filled.wait();
                        ended.wait();
                        if stmt.check().is_err() {
                            assert!(matches!(
                                host.try_allocate(request, SITE),
                                Err(MemoryError::Denied)
                            ));
                        }
                        drop(held);
                    });
                }
                filled.wait();
                assert!(
                    operator.bytes_consumed() > live,
                    "no thread holds a reserve"
                );
                match end {
                    End::Finished => {}
                    End::Refused => {
                        let large =
                            RetainedLayout::new(usize::try_from(2 * live).unwrap(), 8, 0).unwrap();
                        assert!(matches!(
                            host.try_allocate(large, SITE),
                            Err(MemoryError::Denied)
                        ));
                    }
                    End::Killed => stmt
                        .sql_killer()
                        .send_kill_signal(KillSignal::QueryInterrupted),
                }
                assert_eq!(stmt.check().is_err(), !matches!(end, End::Finished));
                ended.wait();
            });
            assert_eq!(operator.bytes_consumed(), 0);
            assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
            assert_eq!(stmt.session_tracker().bytes_consumed(), 0);
        }
    }

    // A floor's grants and retained bytes charge `max(floor, live)`: under
    // the floor nothing more, above it only the excess; a grant it absorbs
    // cannot be refused, the next one that grows the statement is.
    #[test]
    fn floor_charges_the_maximum_of_floor_and_live() {
        let stmt =
            StatementMemory::new(1 << 20, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let floor = ChargeFloor::new(stmt.operator_tracker(9));
        let host = bind_page_floor(&stmt, floor.clone()).unwrap();
        let request = RetainedLayout::new(1024, 8, 0).unwrap();
        let class = charge_bytes(request.layout()).unwrap();
        floor.set_floor(4 * class);
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 4 * class);
        let first = host.try_allocate(request, SITE).unwrap();
        let retained = retain_bytes_on(&stmt, class as usize, SITE, Some(&floor)).unwrap();
        assert_eq!(floor.charges(), (4 * class, 2 * class, 4 * class));
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 4 * class);
        host_parity_limit_next_grant(&stmt);
        let second = host.try_allocate(request, SITE).unwrap();
        let third = host.try_allocate(request, SITE).unwrap();
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 4 * class);
        assert!(matches!(
            host.try_allocate(request, SITE),
            Err(MemoryError::Denied)
        ));
        assert_eq!(host_parity_take_refusal(&stmt), Some((SITE, class)));
        assert_eq!(floor.charges(), (4 * class, 4 * class, 4 * class));
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 4 * class);
        drop(first);
        floor.set_floor(class);
        assert_eq!(
            stmt.stmt_tracker().bytes_consumed(),
            3 * class,
            "not the live bytes above the floor"
        );
        floor.set_floor(0);
        drop((second, third, retained));
        assert_eq!(floor.charges(), (0, 0, 0));
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
        floor.set_floor(class);
        drop(host);
        drop(floor);
        assert_eq!(
            stmt.stmt_tracker().bytes_consumed(),
            0,
            "a dropped floor stays charged"
        );
    }

    #[test]
    fn floor_input_usage_survives_projection_metadata_transfer() {
        let stmt =
            StatementMemory::new(1 << 20, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let floor = ChargeFloor::new(stmt.operator_tracker(9));
        let host = bind_page_floor(&stmt, floor.clone()).unwrap();
        let request = RetainedLayout::new(1024, 8, 0).unwrap();
        let class = charged_bytes(request).unwrap();
        floor.set_floor(2 * class);
        floor.consume_live(class);

        let input = host
            .try_allocate(request, SiteId::host(input_sites::NARROWED_INTEGERS))
            .unwrap();
        let mut input_metadata = retain_bytes_on(
            &stmt,
            128,
            SiteId::host(input_sites::PROJECTION_OBJECTS),
            Some(&floor),
        )
        .unwrap();
        let mut output_metadata =
            retain_bytes_on(&stmt, 64, PROJECTION_OUTPUT_OBJECTS, Some(&floor)).unwrap();
        assert_eq!(
            floor.charges(),
            (2 * class, 2 * class + 192, 2 * class + 192)
        );
        assert_eq!(
            floor.boundary_usage(),
            ProjectionBoundaryUsage {
                input_live: class + 128,
                input_peak: class + 128,
                output_live: 64,
                output_peak: 64,
                peak_without_input: 2 * class,
                peak_without_boundaries: 2 * class,
            }
        );

        input_metadata.transfer_to(&mut output_metadata, 64);
        drop((input, input_metadata));
        assert_eq!(floor.boundary_usage().input_live, 64);
        assert_eq!(floor.charges(), (2 * class, class + 128, 2 * class));

        // The peak includes internal storage and preserves the floor even
        // when the input conversion is the larger concurrent allocation.
        floor.set_floor(0);
        let internal = host.try_allocate(request, SITE).unwrap();
        assert_eq!(floor.boundary_usage().peak_without_input, 2 * class + 64);
        drop((internal, output_metadata));
        floor.consume_live(-class);
        assert_eq!(floor.boundary_usage().input_live, 0);
        assert_eq!(floor.charges(), (0, 0, 0));
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
    }

    #[test]
    fn floor_samples_output_during_allocation_and_refunds_its_original_class() {
        let stmt =
            StatementMemory::new(1 << 20, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let floor = ChargeFloor::new(stmt.operator_tracker(9));
        let host = bind_page_floor(&stmt, floor.clone()).unwrap();
        let request = RetainedLayout::new(1024, 8, 0).unwrap();
        let class = charged_bytes(request).unwrap();
        floor.set_floor(class);
        floor.consume_live(class);
        let input = host
            .try_allocate(request, SiteId::host(input_sites::VALUES))
            .unwrap();
        let internal = host.try_allocate(request, SITE).unwrap();
        let output = host
            .try_allocate(request, SiteId::DELIVERED_COLUMN)
            .unwrap();
        assert_eq!(floor.charges(), (class, 4 * class, 4 * class));
        assert_eq!(
            floor.boundary_usage(),
            ProjectionBoundaryUsage {
                input_live: class,
                input_peak: class,
                output_live: class,
                output_peak: class,
                peak_without_input: 3 * class,
                peak_without_boundaries: 2 * class,
            }
        );
        drop((input, internal, output));
        assert_eq!(floor.boundary_usage().input_live, 0);
        assert_eq!(floor.boundary_usage().output_live, 0);
        floor.consume_live(-class);
        floor.set_floor(0);
        assert_eq!(floor.charges(), (0, 0, 0));
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
    }

    // A recorded grant under a floor charges 0; the one above it, its excess.
    #[test]
    fn recorded_grants_show_what_they_charged() {
        let stmt =
            StatementMemory::new(1 << 20, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let floor = ChargeFloor::new(stmt.operator_tracker(9));
        let host = bind_page_floor(&stmt, floor.clone()).unwrap();
        let request = RetainedLayout::new(1024, 8, 0).unwrap();
        let class = charge_bytes(request.layout()).unwrap();
        floor.set_floor(class + class / 2);
        host_parity_record_grants(&stmt);
        let first = host.try_allocate(request, SITE).unwrap();
        let second = host.try_allocate(request, SITE).unwrap();
        let site = SITE;
        assert_eq!(
            host_parity_take_grants(&stmt),
            [(site, class, 0), (site, class, class / 2)]
        );
        drop((first, second, host));
        floor.set_floor(0);
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
    }

    // A limit armed at a site refuses the next grant there; the grants at
    // other sites before it charge as without a limit.
    #[test]
    fn a_limit_at_a_site_refuses_only_its_grant() {
        let stmt =
            StatementMemory::new(1 << 20, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let host = bind_page(&stmt).unwrap();
        let request = RetainedLayout::new(1024, 8, 0).unwrap();
        let class = charge_bytes(request.layout()).unwrap();
        let other = SiteId::host(8);
        host_parity_limit_next_grant_at(&stmt, other);
        host_parity_record_grants(&stmt);
        let first = host.try_allocate(request, SITE).unwrap();
        assert_eq!(host_parity_recorded_grants(&stmt), Some(1));
        assert!(stmt.check().is_ok());
        assert!(matches!(
            host.try_allocate(request, other),
            Err(MemoryError::Denied)
        ));
        assert_eq!(host_parity_take_refusal(&stmt), Some((other, class)));
        let site = SITE;
        assert_eq!(
            host_parity_take_grants(&stmt),
            [(site, class, class), (other, class, class)]
        );
        assert_eq!(host_parity_recorded_grants(&stmt), None);
        assert_eq!(stmt.session_tracker().get_bytes_limit(), 1 << 20);
        drop((first, host));
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
    }

    // The native up-front charge a floor stands for is the charge the
    // armed limit refuses when the grants under it charge nothing; a
    // lowered floor charges nothing more and refuses nothing.
    #[test]
    fn an_armed_limit_refuses_the_floor_charge() {
        let stmt =
            StatementMemory::new(1 << 20, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let floor = ChargeFloor::new(stmt.operator_tracker(9));
        floor.charge_floor(&stmt, 100);
        host_parity_limit_next_grant(&stmt);
        floor.charge_floor(&stmt, 50);
        assert!(stmt.check().is_ok());
        floor.charge_floor(&stmt, 4000);
        assert!(stmt.check().is_err(), "the raised floor was not refused");
        assert_eq!(
            host_parity_take_refusal(&stmt),
            Some((NATIVE_CHARGE_SITE, 3950))
        );
        assert_eq!(stmt.session_tracker().get_bytes_limit(), 1 << 20);
        floor.set_floor(0);
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
    }

    /// A soft-limit action that records the session's hard limit each time
    /// it runs: the limit any other charge of the session sees while the
    /// limit actions of a refused charge run.
    struct LimitProbe {
        session: Arc<Tracker>,
        seen: std::sync::Mutex<Vec<i64>>,
    }

    impl tidb_memory::ActionOnExceed for LimitProbe {
        fn action(&self, _: &Arc<Tracker>) {
            self.seen
                .lock()
                .unwrap()
                .push(self.session.get_bytes_limit());
        }
        fn set_fallback(&self, _: Option<tidb_memory::ArcAction>) {}
        fn get_fallback(&self) -> Option<tidb_memory::ArcAction> {
            None
        }
        fn get_priority(&self) -> i64 {
            0
        }
        fn set_finished(&self) {}
        fn is_finished(&self) -> bool {
            false
        }
    }

    fn probe_limit(stmt: &StatementMemory) -> Arc<LimitProbe> {
        let probe = Arc::new(LimitProbe {
            session: Arc::clone(stmt.session_tracker()),
            seen: std::sync::Mutex::new(Vec::new()),
        });
        stmt.session_tracker()
            .fallback_old_and_set_new_action_for_soft_limit(probe.clone());
        probe
    }

    // #tiforth-general:#50: an armed limit refuses its charge by running
    // the session's limit actions, as a charge that reaches the quota does,
    // without lowering the session's limit. A charge made on another thread
    // meanwhile (as the soft-limit action here) sees the quota unchanged:
    // with the limit lowered, such a charge could stop the statement while
    // the refused one, after a release elsewhere, was granted unrecorded.
    #[test]
    fn a_refused_charge_lowers_no_limit_other_charges_see() {
        let stmt =
            StatementMemory::new(1 << 20, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let probe = probe_limit(&stmt);
        let host = bind_page(&stmt).unwrap();
        let request = RetainedLayout::new(1024, 8, 0).unwrap();
        let class = charge_bytes(request.layout()).unwrap();
        host_parity_limit_next_grant(&stmt);
        assert!(matches!(
            host.try_allocate(request, SITE),
            Err(MemoryError::Denied)
        ));
        assert_eq!(host_parity_take_refusal(&stmt), Some((SITE, class)));
        assert_eq!(
            *probe.seen.lock().unwrap(),
            [1 << 20],
            "a grant's limit actions saw a lowered limit"
        );
        drop(host);
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);

        let stmt =
            StatementMemory::new(1 << 20, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
        let probe = probe_limit(&stmt);
        let floor = ChargeFloor::new(stmt.operator_tracker(9));
        host_parity_limit_next_grant(&stmt);
        floor.charge_floor(&stmt, 4000);
        assert!(stmt.check().is_err(), "the floor charge was not refused");
        assert_eq!(
            host_parity_take_refusal(&stmt),
            Some((NATIVE_CHARGE_SITE, 4000))
        );
        assert_eq!(
            *probe.seen.lock().unwrap(),
            [1 << 20],
            "a floor's limit actions saw a lowered limit"
        );
        floor.set_floor(0);
        assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
    }

    /// What another thread holding the statement saw: whether it was
    /// stopped, and the refusal host parity took for it then.
    type Seen = (bool, Option<(SiteId, i64)>);

    /// A soft-limit action that, each time it runs, asks another thread to
    /// look at the statement and waits for its answer. It runs among the
    /// limit actions of a refused charge, after the session's cancel: the
    /// other thread looks while that charge has not returned.
    struct StopObserver {
        ask: std::sync::Mutex<std::sync::mpsc::Sender<std::sync::mpsc::Sender<Seen>>>,
        seen: std::sync::Mutex<Vec<Seen>>,
    }

    impl tidb_memory::ActionOnExceed for StopObserver {
        fn action(&self, _: &Arc<Tracker>) {
            let (reply, answer) = std::sync::mpsc::channel();
            self.ask.lock().unwrap().send(reply).unwrap();
            self.seen.lock().unwrap().push(answer.recv().unwrap());
        }
        fn set_fallback(&self, _: Option<tidb_memory::ArcAction>) {}
        fn get_fallback(&self) -> Option<tidb_memory::ArcAction> {
            None
        }
        fn get_priority(&self) -> i64 {
            0
        }
        fn set_finished(&self) {}
        fn is_finished(&self) -> bool {
            false
        }
    }

    // #216: an armed refusal is recorded before its charge stops the
    // statement. Another task of the statement can see that stop and hand
    // it to the writer before the refused charge returns, and host parity
    // takes the refusal as soon as the statement fails. Here a second
    // thread holding the statement looks while the refused charge's limit
    // actions run (`StopObserver`), after the session's cancel stopped the
    // statement and before `consume_limited` returns: it finds the
    // statement stopped and the refusal already there. Recorded after
    // `consume_limited`, it found the stop and no refusal; the refused
    // charge recorded it only after that look. Both armed charges: a page
    // grant and a floor's native charge.
    #[test]
    fn an_armed_refusal_is_recorded_before_its_stop_is_seen() {
        let request = RetainedLayout::new(1024, 8, 0).unwrap();
        let class = charge_bytes(request.layout()).unwrap();
        for floor_charge in [false, true] {
            let stmt =
                StatementMemory::new(1 << 20, OomAction::Cancel, 1).with_tmp_storage_on_oom(false);
            let (ask, asks) = std::sync::mpsc::channel();
            let observer = Arc::new(StopObserver {
                ask: std::sync::Mutex::new(ask),
                seen: std::sync::Mutex::new(Vec::new()),
            });
            stmt.session_tracker()
                .fallback_old_and_set_new_action_for_soft_limit(observer.clone());
            let host = bind_page(&stmt).unwrap();
            let floor = ChargeFloor::new(stmt.operator_tracker(9));
            let other = stmt.clone();
            let looked = std::thread::scope(|scope| {
                let looking = scope.spawn(move || {
                    let reply: std::sync::mpsc::Sender<Seen> = asks
                        .recv_timeout(std::time::Duration::from_secs(10))
                        .expect("the refused charge ran no limit action");
                    let seen = (other.check().is_err(), host_parity_take_refusal(&other));
                    reply.send(seen).unwrap();
                    seen
                });
                host_parity_limit_next_grant(&stmt);
                if floor_charge {
                    floor.charge_floor(&stmt, 4000);
                } else {
                    assert!(matches!(
                        host.try_allocate(request, SITE),
                        Err(MemoryError::Denied)
                    ));
                }
                looking.join().unwrap()
            });
            let refused = if floor_charge {
                (NATIVE_CHARGE_SITE, 4000)
            } else {
                (SITE, class)
            };
            assert_eq!(
                looked,
                (true, Some(refused)),
                "a stopped statement had no refusal recorded (floor charge: {floor_charge})"
            );
            assert_eq!(*observer.seen.lock().unwrap(), [looked]);
            assert!(stmt.check().is_err());
            assert_eq!(
                host_parity_take_refusal(&stmt),
                None,
                "the refusal was recorded twice"
            );
            floor.set_floor(0);
            drop(host);
            assert_eq!(stmt.stmt_tracker().bytes_consumed(), 0);
        }
    }

    // #refine:#49 B2 PR5 (Joe aa9e477b): host-parity entries follow their
    // session, not the address of its tracker.

    /// A statement whose first grant its quota refuses: the refusal is
    /// recorded for its session, and nothing takes it.
    fn refused_statement(id: u64) -> StatementMemory {
        let stmt = StatementMemory::new(64, OomAction::Cancel, id).with_tmp_storage_on_oom(false);
        let request = RetainedLayout::new(1031, 64, 0).unwrap();
        assert!(matches!(
            bind(&stmt).unwrap().try_allocate(request, SITE),
            Err(MemoryError::Denied)
        ));
        stmt
    }

    fn refusal_kept(session: &HostParitySession) -> bool {
        let refusals = REFUSALS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        refusals.iter().any(|(owner, _)| owner.ptr_eq(session))
    }

    /// A refusal nothing takes outlives its session. A session made after it
    /// is dropped, at its tracker's address, takes no refusal: keyed by the
    /// address, it took the dropped one's ("multiple allocation refusals in
    /// a statement" when it had one of its own). Sessions made and dropped
    /// one at a time take back the last addresses freed; the warm-up makes
    /// the dropped one there too, and an older session's take lets its
    /// tracker go first where an entry holds it. A take on another test's
    /// thread can let it go there instead; the scenario then runs again.
    #[test]
    fn a_later_session_takes_no_refusal_of_a_dropped_one() {
        for _ in 0..64 {
            drop(StatementMemory::new(1 << 20, OomAction::Cancel, 12));
        }
        let reused = (0..16).find_map(|attempt| {
            let older = StatementMemory::new(1 << 20, OomAction::Cancel, 13);
            let first = refused_statement(11);
            let address = Arc::as_ptr(first.session_tracker()).addr();
            drop(first);
            assert_eq!(host_parity_take_refusal(&older), None);
            (0..64).find_map(|at| {
                let stmt = StatementMemory::new(1 << 20, OomAction::Cancel, 12)
                    .with_tmp_storage_on_oom(false);
                let refusal = host_parity_take_refusal(&stmt);
                assert_eq!(
                    refusal, None,
                    "session {at} of attempt {attempt} took a refusal"
                );
                (Arc::as_ptr(stmt.session_tracker()).addr() == address).then_some((attempt, at))
            })
        });
        assert!(
            reused.is_some(),
            "no later session got the dropped one's tracker address"
        );
    }

    /// The entries of a dropped session go at the next record or take: a
    /// refusal, an armed limit and a grant log.
    #[test]
    fn entries_of_a_dropped_session_are_discarded() {
        let first = refused_statement(21);
        let session = host_parity_session(&first);
        assert!(refusal_kept(&session));
        host_parity_limit_next_grant(&first);
        host_parity_record_grants(&first);
        drop(first);
        assert_eq!(session.strong_count(), 0);

        let second = refused_statement(22);
        assert!(!refusal_kept(&session));
        assert_eq!(
            host_parity_take_refusal(&second).map(|(site, _)| site),
            Some(SITE)
        );
        host_parity_limit_next_grant(&second);
        host_parity_record_grants(&second);
        let limits = LIMIT_NEXT_GRANT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(!limits.iter().any(|(owner, _)| owner.ptr_eq(&session)));
        drop(limits);
        let logs = GRANT_LOGS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(!logs.iter().any(|(owner, _)| owner.ptr_eq(&session)));
        drop(logs);
        assert_eq!(host_parity_take_grants(&second), vec![]);
    }
}
