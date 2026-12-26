//! The runtime stats of the plan ids a TiForth route covers (#17). Go
//! builds one executor per plan id, and `exec.Open` / `exec.Next` /
//! `exec.Close` record each one's `BasicRuntimeStats`
//! (`RuntimeStatsColl.GetBasicRuntimeStats(id, true)`). A route runs
//! several of those ids as one run, metered as its root: here the others
//! get their basic stats too, and a routed Projection its `Concurrency`.
//!
//! - Rows: the rows each id's segment hands up, as natively.
//! - Loops: the pages its segment hands up, its end counted as one more,
//!   as a native `Next` that returns no row; a mirror (an id whose pages
//!   are the root's, 1:1) counts the root's `Next`s.
//! - Time: the route's total time. TiForth cannot split one run's time
//!   between its fused segments; a native time includes its children's
//!   too, so a parent's time is still not under its child's.
//!
//! Nothing is built while the statement collects no runtime stats: the
//! handles are `None` and the route's executor is not wrapped.
//!
//! The route's root also reports its [`Boundary`]: the time and bytes of
//! its conversions between native Chunks and Arrow pages, and, when a route
//! receipt is recorded, its close record (`tiforth_routes::Closes`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use arrow_array::RecordBatch;
use tidb_chunk::chunk::Chunk;
use tidb_datatype::FieldType;
use tidb_execdetails::runtime_stats::{
    ExecutorRuntimeStats, ExecutorRuntimeStatsSource, RuntimeStatsColl,
};
use tidb_executor_internal_exec::Executor;
use tidb_expr::schema::Schema;

use super::tiforth_routes::Closes;
use super::BuildState;

impl BuildState {
    /// Go `RuntimeStatsColl.GetBasicRuntimeStats(id, true)` for a plan id a
    /// TiForth route covers, as `meter` takes it for a built executor;
    /// `None` when the statement collects no runtime stats.
    pub(super) fn covered_stats(&self, plan_id: i32) -> Option<Arc<dyn ExecutorRuntimeStats>> {
        if plan_id <= 0 || self.untraced {
            return None;
        }
        self.executor_runtime_stats_source
            .as_ref()
            .and_then(|source| source.for_executor(i64::from(plan_id)))
    }

    /// [`Self::covered_stats`] of an id a route runs as a segment.
    pub(super) fn segment_stats(&self, plan_id: i32) -> Option<Arc<SegmentStats>> {
        self.covered_stats(plan_id).map(SegmentStats::of)
    }
}

/// The basic stats of a plan id a route runs as a segment of one run, with
/// no executor of its own: the pages it hands up are its loops and rows;
/// its time is the time of the route's `Next` they were handed up in (or,
/// handed up between two, the next one's).
pub(super) struct SegmentStats {
    stats: OnceLock<Arc<dyn ExecutorRuntimeStats>>,
    /// Where [`Self::built`] counts one more executor of the plan id.
    source: Option<(Arc<dyn ExecutorRuntimeStatsSource>, i32)>,
    pending: Mutex<Pending>,
}

#[derive(Default)]
struct Pending {
    loops: usize,
    rows: i64,
    time: Duration,
}

impl SegmentStats {
    /// The segment recording into `stats`.
    pub(super) fn of(stats: Arc<dyn ExecutorRuntimeStats>) -> Arc<Self> {
        Arc::new(Self {
            stats: OnceLock::from(stats),
            source: None,
            pending: Mutex::default(),
        })
    }

    /// The segment recording into `plan_id`'s stats of `source` once it is
    /// [`Self::built`]: an index join builds one executor per inner task.
    pub(super) fn per_build(
        source: &Arc<dyn ExecutorRuntimeStatsSource>,
        plan_id: i32,
    ) -> Arc<Self> {
        Arc::new(Self {
            stats: OnceLock::new(),
            source: Some((source.clone(), plan_id)),
            pending: Mutex::default(),
        })
    }

    pub(super) fn built(&self) {
        if let Some(stats) = self
            .source
            .as_ref()
            .and_then(|(source, plan_id)| source.for_executor(i64::from(*plan_id)))
        {
            // Every executor of a plan id gets the same stats.
            let _ = self.stats.set(stats);
        }
    }

    /// `pages` pages of `rows` rows in all handed up (a segment's end is a
    /// page of no row).
    pub(super) fn handed_up(&self, pages: usize, rows: usize) {
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending.loops += pages;
        pending.rows += i64::try_from(rows).unwrap_or(i64::MAX);
    }

    /// The route's `Next` took `elapsed`: the pages handed up so far are
    /// recorded with the time not recorded yet.
    fn route_next(&self, elapsed: Duration) {
        let pending = {
            let mut pending = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pending.time += elapsed;
            if pending.loops == 0 {
                return;
            }
            std::mem::take(&mut *pending)
        };
        let Some(stats) = self.stats.get() else {
            return;
        };
        stats.record_next(pending.time, pending.rows);
        for _ in 1..pending.loops {
            stats.record_next(Duration::ZERO, 0);
        }
    }
}

/// A route's boundary: its conversions of a native Chunk into an Arrow page
/// (in: `stamped_input_page`, the COUNT key page, through an [`Inlet`]) and
/// of Arrow rows into the parent's Chunk (out: `write_page`), each timed
/// once at its outermost entry. Counted on every page; the root reports
/// them ([`RouteStats::boundary`]).
#[derive(Default)]
pub(super) struct Boundary {
    // Bit `i`: a page converted in over the route's input edge `i`.
    in_edges: AtomicU64,
    in_pages: AtomicU64,
    in_ns: AtomicU64,
    in_bytes: AtomicU64,
    out_pages: AtomicU64,
    out_ns: AtomicU64,
    out_bytes: AtomicU64,
    peak_bytes: AtomicU64,
}

impl Boundary {
    /// The route's input edge `edge`: its plan child at that index (a
    /// HashJoin's left 0 and right 1; every reader of a one-child route,
    /// split halves included, 0).
    pub(super) fn inlet(&self, edge: u32) -> Inlet<'_> {
        Inlet {
            boundary: self,
            edge: edge.min(u64::BITS - 1),
        }
    }

    /// Times `convert`, a page's rows written into `req`. Its bytes are the
    /// rows' bytes in `req`; what it allocates, `req`'s growth.
    pub(super) fn convert_out<E>(
        &self,
        req: &mut Chunk,
        convert: impl FnOnce(&mut Chunk) -> Result<(), E>,
    ) -> Result<(), E> {
        let (used, held) = (req.used_memory_usage(), req.memory_usage());
        let start = Instant::now();
        let written = convert(req);
        add_elapsed(&self.out_ns, start);
        self.out_pages.fetch_add(1, Ordering::Relaxed);
        let grown = |before: i64, after: i64| u64::try_from(after - before).unwrap_or(0);
        self.out_bytes
            .fetch_add(grown(used, req.used_memory_usage()), Ordering::Relaxed);
        self.peak_bytes
            .fetch_max(grown(held, req.memory_usage()), Ordering::Relaxed);
        written
    }

    /// The counts so far; they start again from zero.
    fn take(&self) -> TiForthBoundary {
        let take = |count: &AtomicU64| count.swap(0, Ordering::Relaxed);
        TiForthBoundary {
            in_edges: take(&self.in_edges),
            in_pages: take(&self.in_pages),
            in_ns: take(&self.in_ns),
            in_bytes: take(&self.in_bytes),
            out_pages: take(&self.out_pages),
            out_ns: take(&self.out_ns),
            out_bytes: take(&self.out_bytes),
            peak_bytes: take(&self.peak_bytes),
        }
    }
}

/// One input edge of a route's [`Boundary`] ([`Boundary::inlet`]): the
/// pages it converts in count there, and on this edge.
#[derive(Clone, Copy)]
pub(super) struct Inlet<'a> {
    boundary: &'a Boundary,
    edge: u32,
}

impl Inlet<'_> {
    /// Times `convert`, a native Chunk's conversion into a page. Its bytes
    /// are the page's buffers, allocated while the Chunk is live: the
    /// overlap of the two.
    pub(super) fn convert_in<E>(
        self,
        convert: impl FnOnce() -> Result<Arc<RecordBatch>, E>,
    ) -> Result<Arc<RecordBatch>, E> {
        let counts = self.boundary;
        let start = Instant::now();
        let page = convert();
        add_elapsed(&counts.in_ns, start);
        if let Ok(page) = &page {
            counts
                .in_edges
                .fetch_or(1u64 << self.edge, Ordering::Relaxed);
            counts.in_pages.fetch_add(1, Ordering::Relaxed);
            let bytes = u64::try_from(page.get_array_memory_size()).unwrap_or(u64::MAX);
            counts.in_bytes.fetch_add(bytes, Ordering::Relaxed);
            counts.peak_bytes.fetch_max(bytes, Ordering::Relaxed);
        }
        page
    }
}

fn add_elapsed(count: &AtomicU64, start: Instant) {
    let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    count.fetch_add(elapsed, Ordering::Relaxed);
}

/// Not a Go `Tp`: the boundary stats are TiForth's own.
const TP_TIFORTH_BOUNDARY: i32 = 100;

/// A TiForth route's boundary conversions, as its root registers them in
/// the statement's runtime stats (`boundary:{in:<time>/<bytes>/<n> pages,
/// out:<time>/<bytes>/<n> pages}` in EXPLAIN ANALYZE).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TiForthBoundary {
    /// The route's input edges a page was converted in over: bit `i` for
    /// its plan child `i` ([`Self::imports`]).
    pub in_edges: u64,
    /// Native Chunks converted into Arrow pages, one per page.
    pub in_pages: u64,
    /// Nanoseconds converting native Chunks into Arrow pages.
    pub in_ns: u64,
    /// Bytes of the Arrow pages converted in.
    pub in_bytes: u64,
    /// Arrow pages written into native Chunks, one per page.
    pub out_pages: u64,
    /// Nanoseconds writing Arrow rows into native Chunks.
    pub out_ns: u64,
    /// Bytes of the rows written out, in the Chunks.
    pub out_bytes: u64,
    /// The most bytes one conversion allocated: an input page, live with
    /// its Chunk, or an output Chunk's growth.
    pub peak_bytes: u64,
}

impl TiForthBoundary {
    /// Input edges over which at least one page was converted in.
    #[must_use]
    pub fn imports(&self) -> u64 {
        u64::from(self.in_edges.count_ones())
    }

    /// Output edges over which at least one page was written out: the
    /// route's one, when it delivered a page.
    #[must_use]
    pub fn exports(&self) -> u64 {
        u64::from(self.out_pages > 0)
    }

    /// The boundary the route rooted at `plan_id` registered in `coll`,
    /// summed over its Closes; `None` when it registered none.
    #[must_use]
    pub fn reported(coll: &RuntimeStatsColl, plan_id: i32) -> Option<Self> {
        let plan_id = i64::from(plan_id);
        if !coll.exists_root_stats(plan_id) {
            return None;
        }
        let stats = coll.get_root_stats(plan_id);
        let stats = stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        stats
            .merge_stats()
            .1
            .iter()
            .find_map(|group| group.as_any().downcast_ref::<Self>().copied())
    }
}

impl tidb_execdetails::RuntimeStats for TiForthBoundary {
    fn string(&self) -> String {
        let time = |ns: u64| tidb_execdetails::format_duration(Duration::from_nanos(ns));
        let bytes =
            |count: u64| tidb_memory::format_bytes(i64::try_from(count).unwrap_or(i64::MAX));
        format!(
            "boundary:{{in:{}/{}/{} pages, out:{}/{}/{} pages}}",
            time(self.in_ns),
            bytes(self.in_bytes),
            self.in_pages,
            time(self.out_ns),
            bytes(self.out_bytes),
            self.out_pages,
        )
    }

    fn merge(&mut self, other: &dyn tidb_execdetails::RuntimeStats) {
        if let Some(other) = other.as_any().downcast_ref::<Self>() {
            self.in_edges |= other.in_edges;
            self.in_pages = self.in_pages.saturating_add(other.in_pages);
            self.out_pages = self.out_pages.saturating_add(other.out_pages);
            self.in_ns = self.in_ns.saturating_add(other.in_ns);
            self.in_bytes = self.in_bytes.saturating_add(other.in_bytes);
            self.out_ns = self.out_ns.saturating_add(other.out_ns);
            self.out_bytes = self.out_bytes.saturating_add(other.out_bytes);
            self.peak_bytes = self.peak_bytes.max(other.peak_bytes);
        }
    }

    fn clone_box(&self) -> Box<dyn tidb_execdetails::RuntimeStats> {
        Box::new(*self)
    }

    fn tp(&self) -> i32 {
        TP_TIFORTH_BOUNDARY
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The ids a route covers besides its root, recorded as the route runs.
#[derive(Default)]
pub(super) struct RouteStats {
    /// Ids whose pages are the route's own, one to one (the HashAgg below
    /// a fused Projection, the partition window's inner Sort).
    mirrors: Vec<Arc<dyn ExecutorRuntimeStats>>,
    segments: Vec<Arc<SegmentStats>>,
    /// Go `ProjectionExec.Close`'s `Concurrency` registration of a routed
    /// Projection: the statement's stats, the plan id and the native
    /// ProjectionExec's workers. One for each Projection of the route.
    concurrency: Vec<(Arc<dyn ExecutorRuntimeStatsSource>, i64, usize)>,
    /// Go `HashAggExec.Close`'s `HashAggRuntimeStats` of the parallel
    /// HashAgg a route replaces: the statement's stats, the plan id and the
    /// native partial and final workers.
    hash_agg: Option<(Arc<dyn ExecutorRuntimeStatsSource>, i64, (usize, usize))>,
    /// The route's [`Boundary`], taken at each Close.
    boundary: Option<RootBoundary>,
}

/// What a route's root does with its [`Boundary`] at each Close.
struct RootBoundary {
    counts: Arc<Boundary>,
    /// The statement's stats and the root's plan id it registers them
    /// under, when the statement collects runtime stats.
    stats: Option<(Arc<dyn ExecutorRuntimeStatsSource>, i64)>,
    /// The root's close record, when a route receipt is recorded.
    closes: Option<Closes>,
}

impl RouteStats {
    pub(super) fn mirror(mut self, stats: Option<Arc<dyn ExecutorRuntimeStats>>) -> Self {
        self.mirrors.extend(stats);
        self
    }

    pub(super) fn segment(mut self, stats: Option<Arc<SegmentStats>>) -> Self {
        self.segments.extend(stats);
        self
    }

    /// Go `ProjectionExec.Close` registers `Concurrency` (`OFF` for the
    /// serial path) as the native Projection at `plan_id` with `workers`
    /// workers would (`native_projection_from_child`).
    pub(super) fn projection_concurrency(
        mut self,
        state: &BuildState,
        plan_id: i32,
        workers: usize,
    ) -> Self {
        if !state.untraced {
            self.concurrency.extend(
                state
                    .executor_runtime_stats_source
                    .clone()
                    .map(|source| (source, i64::from(plan_id), workers)),
            );
        }
        self
    }

    /// Go `HashAggExec.Close` registers its `HashAggRuntimeStats` as the
    /// native HashAgg at `plan_id` would: only on its parallel path
    /// (`workers`: its partial and final workers, `None` when serial).
    ///
    /// The route has no workers of its own to split its time by: each
    /// side's `wall_time` is the route's total time (Open, Next and Close),
    /// and its `concurrency` and worker entries (and so its `max`/`p95`
    /// keys) are the native ones, each with no task and no time.
    pub(super) fn hash_agg_workers(
        mut self,
        state: &BuildState,
        plan_id: i32,
        workers: Option<(usize, usize)>,
    ) -> Self {
        if !state.untraced {
            self.hash_agg = workers.and_then(|workers| {
                state
                    .executor_runtime_stats_source
                    .clone()
                    .map(|source| (source, i64::from(plan_id), workers))
            });
        }
        self
    }

    /// The route rooted at `plan_id` of `memory`'s statement reports
    /// `boundary` there: each Close registers what it converted since the
    /// last, and writes it as the root's close record.
    pub(super) fn boundary(
        self,
        state: &BuildState,
        memory: &crate::StatementMemory,
        plan_id: i32,
        boundary: &Arc<Boundary>,
    ) -> Self {
        let source = (!state.untraced)
            .then(|| state.executor_runtime_stats_source.clone())
            .flatten();
        let closes = state.decisions.closes(memory, plan_id);
        self.boundary_to(source, closes, plan_id, boundary)
    }

    /// [`Self::boundary`] into `source`, the statement's runtime stats when
    /// it collects them, and `closes`, the root's close records when a
    /// receipt is recorded.
    pub(super) fn boundary_to(
        mut self,
        source: Option<Arc<dyn ExecutorRuntimeStatsSource>>,
        closes: Option<Closes>,
        plan_id: i32,
        boundary: &Arc<Boundary>,
    ) -> Self {
        let stats = source
            .filter(|_| plan_id > 0)
            .map(|source| (source, i64::from(plan_id)));
        self.boundary = (stats.is_some() || closes.is_some()).then(|| RootBoundary {
            counts: boundary.clone(),
            stats,
            closes,
        });
        self
    }

    /// `executor` recording these stats, or `executor` itself when there
    /// are none (no runtime stats collected).
    pub(super) fn wrap(self, executor: Box<dyn Executor>) -> Box<dyn Executor> {
        if self.mirrors.is_empty()
            && self.segments.is_empty()
            && self.concurrency.is_empty()
            && self.hash_agg.is_none()
            && self.boundary.is_none()
        {
            return executor;
        }
        Box::new(RouteStatsExec {
            child: executor,
            timed: !(self.mirrors.is_empty()
                && self.segments.is_empty()
                && self.hash_agg.is_none()),
            stats: self,
            total: Duration::ZERO,
        })
    }

    fn open(&self, elapsed: Duration) {
        for stats in &self.mirrors {
            stats.record_open(elapsed);
        }
        for segment in &self.segments {
            if let Some(stats) = segment.stats.get() {
                stats.record_open(elapsed);
            }
        }
    }

    fn next(&self, elapsed: Duration, rows: i64) {
        for stats in &self.mirrors {
            stats.record_next(elapsed, rows);
        }
        for segment in &self.segments {
            segment.route_next(elapsed);
        }
    }

    /// `total`: the route's Open, Next and Close time. Fails when the
    /// root's close record cannot be written.
    fn close(&self, elapsed: Duration, total: Duration) -> Result<(), crate::ExecError> {
        // Pages handed up after the route's last Next (its run joined at
        // Close): recorded with no time of their own.
        for segment in &self.segments {
            segment.route_next(Duration::ZERO);
            if let Some(stats) = segment.stats.get() {
                stats.record_close(elapsed);
            }
        }
        for stats in &self.mirrors {
            stats.record_close(elapsed);
        }
        for (source, plan_id, workers) in &self.concurrency {
            let stats = tidb_execdetails::RuntimeStatsWithConcurrencyInfo::default();
            stats.set_concurrency_info(vec![tidb_execdetails::ConcurrencyInfo::new(
                "Concurrency",
                i64::try_from(*workers).unwrap_or(i64::MAX),
            )]);
            source.register_stats(*plan_id, Box::new(stats));
        }
        if let Some((source, plan_id, (partial, final_))) = &self.hash_agg {
            use tidb_executor_aggregate::stats::HashAggRuntimeStats;
            let stats = HashAggRuntimeStats::new(*partial, *final_);
            for _ in 0..*partial {
                drop(stats.partial_worker());
            }
            for _ in 0..*final_ {
                drop(stats.final_worker());
            }
            // The wall times take an instant: the one `total` before now.
            let since = Instant::now()
                .checked_sub(total)
                .unwrap_or_else(Instant::now);
            stats.add_partial_wall_time(since);
            stats.add_final_wall_time(since);
            source.register_stats(*plan_id, Box::new(stats.snapshot()));
        }
        let Some(root) = &self.boundary else {
            return Ok(());
        };
        let boundary = root.counts.take();
        if let Some((source, plan_id)) = &root.stats {
            source.register_stats(*plan_id, Box::new(boundary));
        }
        root.closes
            .as_ref()
            .map_or(Ok(()), |closes| closes.record(&boundary))
    }
}

/// A route's executor recording [`RouteStats`]: its own Open, Next and
/// Close times stand for the route's.
struct RouteStatsExec {
    child: Box<dyn Executor>,
    stats: RouteStats,
    // Whether any id takes the route's times.
    timed: bool,
    // The route's Open, Next and Close time so far, when timed.
    total: Duration,
}

impl Executor for RouteStatsExec {
    /// Not an executor of Go's: the trace names the route's.
    fn host_parity_type(&self) -> &'static str {
        self.child.host_parity_type()
    }

    fn detach(&mut self) -> bool {
        self.child.detach()
    }

    fn open(&mut self) -> Result<(), crate::ExecError> {
        let start = self.timed.then(Instant::now);
        let result = self.child.open();
        if let Some(start) = start {
            let elapsed = start.elapsed();
            self.total += elapsed;
            self.stats.open(elapsed);
        }
        result
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), crate::ExecError> {
        let start = self.timed.then(Instant::now);
        let result = self.child.next(req);
        if let Some(start) = start {
            let elapsed = start.elapsed();
            self.total += elapsed;
            self.stats
                .next(elapsed, i64::try_from(req.num_rows()).unwrap_or(i64::MAX));
        }
        result
    }

    /// Go's deferred `RegisterStats`, after the executor's own `Close`.
    fn close(&mut self) -> Result<(), crate::ExecError> {
        let start = Instant::now();
        let result = self.child.close();
        let elapsed = if self.timed {
            start.elapsed()
        } else {
            Duration::ZERO
        };
        self.total += elapsed;
        let recorded = self.stats.close(elapsed, std::mem::take(&mut self.total));
        result.and(recorded)
    }

    fn schema(&self) -> &Schema {
        self.child.schema()
    }

    fn ret_field_types(&self) -> &[FieldType] {
        self.child.ret_field_types()
    }

    fn init_cap(&self) -> usize {
        self.child.init_cap()
    }

    fn max_chunk_size(&self) -> usize {
        self.child.max_chunk_size()
    }

    fn new_chunk(&self) -> Chunk {
        self.child.new_chunk()
    }

    fn new_first_chunk(&self) -> Chunk {
        self.child.new_first_chunk()
    }

    fn table_access(
        &mut self,
    ) -> Option<&mut dyn tidb_executor_internal_exec::table_access::TableAccess> {
        self.child.table_access()
    }

    fn union_scan_reader(&mut self) -> Option<&mut dyn std::any::Any> {
        self.child.union_scan_reader()
    }

    fn agg_tree_input_empty(&self) -> bool {
        self.child.agg_tree_input_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tidb_executor_internal_exec::ExecutorMeta;

    /// A route's output: these pages, of so many rows each, then its end.
    struct Pages {
        meta: ExecutorMeta,
        pages: std::collections::VecDeque<usize>,
        // Called before each Next returns: what the segments hand up then.
        handed_up: Box<dyn FnMut(usize) + Send>,
        calls: usize,
    }

    impl Executor for Pages {
        fn open(&mut self) -> Result<(), crate::ExecError> {
            Ok(())
        }
        fn next(&mut self, req: &mut Chunk) -> Result<(), crate::ExecError> {
            req.reset();
            (self.handed_up)(self.calls);
            self.calls += 1;
            if let Some(rows) = self.pages.pop_front() {
                req.set_num_virtual_rows(rows);
            }
            Ok(())
        }
        fn close(&mut self) -> Result<(), crate::ExecError> {
            Ok(())
        }
        fn schema(&self) -> &Schema {
            self.meta.schema()
        }
        fn ret_field_types(&self) -> &[FieldType] {
            self.meta.ret_field_types()
        }
        fn init_cap(&self) -> usize {
            self.meta.init_cap()
        }
        fn max_chunk_size(&self) -> usize {
            self.meta.max_chunk_size()
        }
        fn new_chunk(&self) -> Chunk {
            self.meta.new_chunk()
        }
    }

    fn loops_and_rows(coll: &RuntimeStatsColl, plan_id: i64) -> (u64, i64) {
        let info = coll
            .root_runtime_info(plan_id)
            .expect("the plan recorded stats");
        let loops = info
            .split(", ")
            .find_map(|part| part.strip_prefix("loops:"))
            .unwrap_or_else(|| panic!("no loops in {info}"))
            .parse()
            .unwrap();
        (loops, coll.get_plan_act_rows(plan_id))
    }

    /// A segment records the pages it hands up as its loops and rows, its
    /// end as one more loop, whichever route Next they were handed up in;
    /// a mirror records the route's Nexts; the routed Projection registers
    /// its `Concurrency`, the parallel HashAgg its native worker stats.
    /// Collection off: nothing is recorded.
    #[test]
    fn covered_ids_record_their_pages() {
        let coll = Arc::new(RuntimeStatsColl::new(None));
        let source: Arc<dyn ExecutorRuntimeStatsSource> = coll.clone();
        let state = BuildState {
            executor_runtime_stats_source: Some(source),
            ..BuildState::default()
        };
        let (selection, agg) = (state.segment_stats(5), state.covered_stats(6));
        let segment = selection.clone().unwrap();
        let route = RouteStats::default()
            .segment(selection)
            .mirror(agg)
            .projection_concurrency(&state, 7, 3)
            .hash_agg_workers(&state, 6, Some((2, 3)));
        // The Selection hands up three pages in the route's first Next, none
        // in its second and its end (with no row) in its last.
        let pages = Pages {
            meta: ExecutorMeta::new(Schema::new(vec![]), 7, 32, 32),
            pages: [10, 4].into(),
            handed_up: Box::new(move |call| match call {
                0 => segment.handed_up(3, 11),
                2 => segment.handed_up(1, 0),
                _ => {}
            }),
            calls: 0,
        };
        let mut route = route.wrap(Box::new(pages));
        assert!(route.host_parity_type().ends_with("::Pages"));
        route.open().unwrap();
        let mut req = route.new_chunk();
        let mut rows = vec![];
        loop {
            route.next(&mut req).unwrap();
            rows.push(req.num_rows());
            if req.num_rows() == 0 {
                break;
            }
        }
        route.close().unwrap();
        assert_eq!(rows, [10, 4, 0]);
        assert_eq!(loops_and_rows(&coll, 5), (4, 11));
        assert_eq!(loops_and_rows(&coll, 6), (3, 14));
        assert!(
            coll.root_runtime_info(7).unwrap().contains("Concurrency:3"),
            "{}",
            coll.root_runtime_info(7).unwrap()
        );
        // As the native parallel HashAgg: two partial and three final
        // worker entries, so the max and p95 keys too.
        let agg = coll.root_runtime_info(6).unwrap();
        for part in [
            "partial_worker:{wall_time:",
            "concurrency:2, task_num:0, tot_wait:0s, tot_exec:0s, tot_time:0s, max:0s, p95:0s}",
            "final_worker:{wall_time:",
            "concurrency:3, task_num:0, tot_wait:0s, tot_exec:0s, tot_time:0s, max:0s, p95:0s}",
        ] {
            assert!(agg.contains(part), "{agg}");
        }

        // Collection off: no handle, and nothing to wrap the route with.
        let state = BuildState::default();
        let route = RouteStats::default()
            .segment(state.segment_stats(5))
            .mirror(state.covered_stats(6))
            .projection_concurrency(&state, 7, 3)
            .hash_agg_workers(&state, 6, Some((2, 3)))
            .boundary(
                &state,
                &crate::StatementMemory::default(),
                7,
                &Arc::default(),
            );
        assert!(
            route.mirrors.is_empty()
                && route.segments.is_empty()
                && route.concurrency.is_empty()
                && route.hash_agg.is_none()
                && route.boundary.is_none()
        );
    }

    /// The root registers its route's conversions at each Close: the bytes
    /// of the pages converted in and of the rows written out since the
    /// last, summed over Closes, as one `boundary` item, and the input
    /// edges they came over. Each Close writes its own close record.
    #[test]
    fn the_root_reports_its_boundary() {
        use tidb_datatype::FieldTypeCode;
        let coll = Arc::new(RuntimeStatsColl::new(None));
        let source: Arc<dyn ExecutorRuntimeStatsSource> = coll.clone();
        let state = BuildState {
            executor_runtime_stats_source: Some(source),
            ..BuildState::default()
        };
        let boundary = Arc::<Boundary>::default();
        let types = [FieldType::new(FieldTypeCode::LongLong)];
        // One page of four BIGINTs in over input edge `edge` and its rows
        // out, per Open and Close; out counts the rows' bytes, what the
        // Chunk's use grew by.
        let convert = |edge| {
            let values: arrow_array::ArrayRef =
                Arc::new(arrow_array::Int64Array::from(vec![1, 2, 3, 4]));
            let page = boundary
                .inlet(edge)
                .convert_in(|| RecordBatch::try_from_iter([("a", values)]).map(Arc::new))
                .unwrap();
            let mut req = Chunk::new(&types, 4, 4);
            let empty = req.used_memory_usage();
            boundary
                .convert_out(&mut req, |req| {
                    for value in [1, 2, 3, 4] {
                        req.append_int64(0, value);
                    }
                    Ok::<_, ()>(())
                })
                .unwrap();
            (
                u64::try_from(page.get_array_memory_size()).unwrap(),
                u64::try_from(req.used_memory_usage() - empty).unwrap(),
            )
        };
        assert_eq!(TiForthBoundary::reported(&coll, 7), None);
        let mut sizes = vec![];
        // Built and run with its close records captured.
        let ((), closes) = super::super::tiforth_routes::capture::closes(|| {
            let memory = crate::StatementMemory::default();
            let mut route = RouteStats::default()
                .boundary(&state, &memory, 7, &boundary)
                .wrap(Box::new(Pages {
                    meta: ExecutorMeta::new(Schema::new(vec![]), 7, 32, 32),
                    pages: [].into(),
                    handed_up: Box::new(|_| {}),
                    calls: 0,
                }));
            for edge in 0..2 {
                route.open().unwrap();
                sizes.push(convert(edge));
                route.close().unwrap();
            }
        });
        // One record per Close: one input edge, one output edge each.
        assert_eq!(closes.len(), 2, "{closes:?}");
        for closed in &closes {
            assert_eq!(closed.plan_id, "7");
            assert_eq!((closed.imports, closed.exports), (1, 1), "{closed:?}");
            assert_eq!(
                (closed.import_pages, closed.export_pages),
                (1, 1),
                "{closed:?}"
            );
        }
        let reported = TiForthBoundary::reported(&coll, 7).expect("the root reported its boundary");
        // Merged over Closes: the edges either Close converted over.
        assert_eq!(
            (reported.in_edges, reported.imports(), reported.exports()),
            (0b11, 2, 1)
        );
        assert_eq!(reported.in_bytes, sizes[0].0 + sizes[1].0);
        assert_eq!(reported.out_bytes, sizes[0].1 + sizes[1].1);
        assert!(reported.out_bytes >= 2 * 4 * 8, "{reported:?}");
        assert_eq!((reported.in_pages, reported.out_pages), (2, 2));
        // At least one page in, live with its Chunk.
        assert!(reported.peak_bytes >= sizes[0].0, "{reported:?}");
        let info = coll.root_runtime_info(7).unwrap();
        assert_eq!(info.matches("boundary:{in:").count(), 1, "{info}");
        assert!(info.contains(", out:"), "{info}");
        // Counted from zero again after each Close.
        assert_eq!(boundary.take(), TiForthBoundary::default());
    }
}
