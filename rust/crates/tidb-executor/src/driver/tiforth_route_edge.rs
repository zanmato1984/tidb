//! Which TiForth routes a node of the executor tree may take (#35).
//!
//! Two inputs decide it:
//! - A [`RoutePolicy`], computed once per statement: the statement kind, its
//!   lock, prepared execution and the host switch snapshot. It
//!   is read-only while the tree is built.
//! - A [`RouteEdge`], which each parent hands to each child it builds
//!   ([`child_edge`]). It carries the routes the child may take on that edge.
//!
//! A node may take `route` when `policy.allows(route) && edge.admits(route)`,
//! and the route's own binder accepts it.
//!
//! The edge records how the parent drives the child ([`Open`], [`Pull`]).
//! [`child_edge`] defines the routes allowed on one-time edges and on the
//! reopened Apply edges that support per-open bindings.

use tidb_expr::expression::Expression;
use tidb_planner_core_operator_physicalop::PhysicalPlan;

/// A TiForth route a node may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    /// The COUNT/aggregate route in its mode.
    Count,
    Projection,
    Selection,
    Push,
    HashJoin,
    Window,
    StreamAgg,
}

impl Route {
    const ALL: [Route; 7] = [
        Route::Count,
        Route::Projection,
        Route::Selection,
        Route::Push,
        Route::HashJoin,
        Route::Window,
        Route::StreamAgg,
    ];

    const fn bit(self) -> u8 {
        1 << self as u8
    }

    /// The one-letter code [`RouteSet`]'s `Debug` prints.
    const fn code(self) -> char {
        match self {
            Route::Count => 'C',
            Route::Projection => 'P',
            Route::Selection => 'S',
            Route::Push => 'U',
            Route::HashJoin => 'J',
            Route::Window => 'W',
            Route::StreamAgg => 'A',
        }
    }
}

/// A set of [`Route`]s.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct RouteSet(u8);

impl RouteSet {
    pub(super) const EMPTY: RouteSet = RouteSet(0);
    /// The routes a parent grants a child edge by edge (see [`child_edge`]).
    pub(super) const EDGE_GRANTED: RouteSet = RouteSet::of(&[
        Route::Count,
        Route::Projection,
        Route::Selection,
        Route::Push,
        Route::HashJoin,
    ]);
    /// The routes that reach every node of the statement's tree that is not
    /// below a Shuffle. They do not depend on what the parent decides.
    pub(super) const STATEMENT_WIDE: RouteSet = RouteSet::of(&[Route::Window, Route::StreamAgg]);
    /// The routes that can bind once and reopen with the current outer row.
    const APPLY_INNER: RouteSet = RouteSet::of(&[
        Route::Count,
        Route::Projection,
        Route::Selection,
        Route::HashJoin,
    ]);
    const APPLY_WORKER_WIDE: RouteSet = RouteSet::of(&[Route::StreamAgg]);
    /// The routes an index join's inner side takes: one fragment over each
    /// task's reader, per inner worker (#36).
    const INDEX_JOIN_INNER: RouteSet = RouteSet::of(&[Route::Projection, Route::Selection]);

    pub(super) const fn of(routes: &[Route]) -> RouteSet {
        let mut bits = 0;
        let mut i = 0;
        while i < routes.len() {
            bits |= routes[i].bit();
            i += 1;
        }
        RouteSet(bits)
    }

    pub(super) const fn contains(self, route: Route) -> bool {
        self.0 & route.bit() != 0
    }

    /// `self` with `route` added when `on`.
    #[must_use]
    pub(super) const fn with_if(self, route: Route, on: bool) -> RouteSet {
        if on {
            RouteSet(self.0 | route.bit())
        } else {
            self
        }
    }

    #[must_use]
    pub(super) const fn without(self, route: Route) -> RouteSet {
        RouteSet(self.0 & !route.bit())
    }

    #[must_use]
    pub(super) const fn union(self, other: RouteSet) -> RouteSet {
        RouteSet(self.0 | other.0)
    }

    #[must_use]
    pub(super) const fn intersection(self, other: RouteSet) -> RouteSet {
        RouteSet(self.0 & other.0)
    }

    /// The routes of `self` not in `other`.
    #[cfg(test)]
    #[must_use]
    pub(super) const fn difference(self, other: RouteSet) -> RouteSet {
        RouteSet(self.0 & !other.0)
    }
}

impl std::fmt::Debug for RouteSet {
    /// `CPSUJWA`, one letter per route, `.` for a route not in the set.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for route in Route::ALL {
            let code = if self.contains(route) {
                route.code()
            } else {
                '.'
            };
            std::fmt::Write::write_char(f, code)?;
        }
        Ok(())
    }
}

/// How often the parent opens the child across one execution of the parent.
/// An edge below a [`Open::Reopened`] edge is [`Open::Reopened`] too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Open {
    Once,
    /// Closed and opened again, or rebuilt, while the parent runs. Examples
    /// are an Apply's inner side (once per outer row) and a recursive CTE's
    /// recursive part (once per iteration).
    Reopened,
}

/// The thread that calls the child's `next`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pull {
    /// The thread that runs the parent's own `next`.
    Caller,
    /// A thread of the parent's own (`std::thread`), for example a Union
    /// puller, a HashAgg fetcher or a Shuffle worker.
    Thread,
    /// A lane: TiForth's IO lane, the V2 HashJoin's build lane, or an
    /// index join's outer or inner worker lane.
    Lane,
    /// The shared CPU pool. Example: the V2 HashJoin's probe after the
    /// first chunk.
    Pool,
}

/// The edge from a parent to a child it builds: the routes the child may
/// take there, and descriptive facts about how the parent drives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RouteEdge {
    /// Edge-granted routes ([`RouteSet::EDGE_GRANTED`]) the parent grants
    /// this child, decided by [`child_edge`].
    pub(super) grants: RouteSet,
    /// Statement-wide routes ([`RouteSet::STATEMENT_WIDE`]) that reach the
    /// child through the statement's switch, whatever the parent is.
    pub(super) statement_wide: RouteSet,
    /// The child is built below a Shuffle, which runs one copy per worker on
    /// its own threads. No route is taken there, apart from
    /// [`RouteEdge::shuffle_worker`].
    pub(super) in_shuffle: bool,
    /// The child is a Shuffle worker's root, built once per worker on the
    /// edge from a Shuffle that is not itself below one and is opened once
    /// (not inside a reopened subtree such as an Apply's inner). Only the StreamAgg
    /// route is taken there (#34): each copy binds its own aggregate,
    /// reader and scope, and reads on demand, never at the open the Shuffle
    /// runs before its sources start. A data source (built once, pulled by
    /// the Shuffle's splitter thread) and everything below a worker's root
    /// take none.
    pub(super) shuffle_worker: bool,
    /// An ancestor pulls this subtree from the shared CPU pool. PR-B
    /// leaves the existing grants in place and adds none below that edge,
    /// apart from the pool edge itself when its child reads only leaf
    /// readers (`child_edge`, #34 item 3).
    pub(super) under_pool: bool,
    /// The expression at a recursive entry, or its composed Selection.
    /// Does not propagate into ordinary children.
    pub(super) reopen_cte: bool,
    pub(super) open: Open,
    pub(super) pull: Pull,
}

impl RouteEdge {
    /// The edge into a statement's root: every route, as far as the policy
    /// allows.
    pub(super) const fn root() -> RouteEdge {
        RouteEdge {
            grants: RouteSet::EDGE_GRANTED,
            statement_wide: RouteSet::STATEMENT_WIDE,
            in_shuffle: false,
            shuffle_worker: false,
            under_pool: false,
            reopen_cte: false,
            open: Open::Once,
            pull: Pull::Caller,
        }
    }

    /// The starting edge into a separate sub-build. Its caller decides
    /// which routes and inherited constraints can reach it.
    pub(super) const fn detached(open: Open, pull: Pull) -> RouteEdge {
        RouteEdge {
            grants: RouteSet::EMPTY,
            statement_wide: RouteSet::EMPTY,
            in_shuffle: false,
            shuffle_worker: false,
            under_pool: false,
            reopen_cte: false,
            open,
            pull,
        }
    }

    /// The routes this edge admits (`edge.admits(route)` is
    /// `admitted().contains(route)`): its grants and the statement-wide
    /// routes. Below a Shuffle, only a worker root's statement-wide
    /// StreamAgg.
    pub(super) const fn admitted(&self) -> RouteSet {
        if self.shuffle_worker {
            self.statement_wide
                .intersection(RouteSet::of(&[Route::StreamAgg]))
        } else if self.in_shuffle {
            RouteSet::EMPTY
        } else {
            self.grants.union(self.statement_wide)
        }
    }

    /// This edge after the parent has already offered `route` to the child
    /// itself, so the child's own build does not offer it again. Example:
    /// the V2 HashJoin's `select_aggregate` before it builds the child.
    #[must_use]
    pub(super) const fn without(mut self, route: Route) -> RouteEdge {
        self.grants = self.grants.without(route);
        self
    }
}

/// The role a child has in its parent's build. Together with the parent
/// node, it decides the child's [`RouteEdge`] in [`child_edge`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    /// The native child of a unary node: Lock, Projection (native path),
    /// Selection, Limit, Sort, TopN, StreamAgg, Expand, MaxOneRow,
    /// NominalSort, Window, UnionScan.
    Child,
    /// A HashAgg's native child. `parallel`: the native HashAgg has partial
    /// workers, so its fetcher thread pulls the child.
    HashAggChild { parallel: bool },
    /// The child a Projection builds through `build_projection_child`
    /// because it is not the Selection the Projection composes with.
    ProjectionChild,
    /// The Selection a Projection composes with (directly below it, or below
    /// a pushed LIMIT). `build_selection` builds it without
    /// `build_with_state`.
    ComposedSelection,
    /// A reader that a TiForth route builds and reads itself. Examples: the
    /// window partition route's reader, the push route's second reader, and
    /// the COUNT/aggregate route's reader.
    RouteReader,
    /// Child `index` of a native HashJoin. `v2`: the V2 join.
    HashJoin { index: usize, v2: bool },
    /// Child `index` of the TiForth HashJoin route's bound join.
    HashJoinRoute { index: usize },
    /// Child `index` of a MergeJoin.
    MergeJoin { index: usize },
    /// An IndexJoin or IndexHashJoin's outer side.
    IndexJoinOuter,
    /// An IndexJoin or IndexHashJoin's inner side, built for each lookup
    /// task and pulled by an inner worker on its lane.
    IndexJoinInner,
    /// Child `index` of an Apply (its outer or inner side).
    Apply { index: usize },
    /// The inner tree a parallel Apply builds per worker.
    ApplyWorkerInner,
    /// A child of a UnionAll.
    UnionChild,
    /// A CTE's seed part.
    CteSeed,
    /// A CTE's recursive part.
    CteRecursive { expressions: RouteSet },
    /// A Shuffle's data source.
    ShuffleSource,
    /// A Shuffle's worker subtree, built once per worker.
    ShuffleWorker,
}

/// The edge `parent` hands `child`, the child in `role`. `incoming` is the
/// edge `parent` was built on. `here` is the set of routes `parent` itself
/// may take (`policy ∩ incoming.admitted()`).
///
/// The existing grants along these edges are ANDed with the parent's
/// own `here`:
///
/// | parent → child | grants |
/// |---|---|
/// | direct-column Projection → Selection | SELECTION |
/// | direct-column Projection → Projection | SELECTION, PROJECTION, PUSH, HASHJOIN |
/// | direct-column Projection → HashJoin | HASHJOIN, COUNT |
/// | Projection → `build_projection_child` child that is a Limit | SELECTION if PROJECTION and SELECTION |
/// | Projection → composed Selection | SELECTION if PROJECTION and SELECTION |
/// | Limit → Selection | SELECTION |
/// | native V2 HashJoin → either child | COUNT (the join offers it through `select_aggregate`) |
///
/// A one-time child outside Shuffle and shared-pool subtrees (or, on the
/// V2 probe's pool edge, a child that reads only leaf readers) also
/// receives all edge-granted routes under the statement policy on these
/// edges:
///
/// | parent → child | eligible pull |
/// |---|---|
/// | Sort, TopN, Limit, StreamAgg → child | caller |
/// | Apply → outer | caller or dedicated thread |
/// | IndexJoin / IndexHashJoin → outer | dedicated lane |
/// | Native V1 HashJoin → either child | caller |
/// | Native V2 HashJoin → build input | dedicated lane |
/// | Native V2 HashJoin → probe input reading only leaf readers | shared pool |
///
/// Apply's reopened inner can use Count, Projection, Selection and HashJoin, including
/// through a native MaxOneRow or Limit that retains its child. Shared-pool
/// and Shuffle exclusions apply to these grants too.
///
/// An index join's inner side can use Projection and Selection: its builder
/// runs the Selection/Projection chain directly over each task's reader as
/// one fragment per inner worker (#36). The same exclusions apply.
///
/// A recursive CTE can separately grant Projection and Selection at the
/// entry to its own delta. The producer checks all reader paths before
/// requesting these grants. They end at the first fragment, including a
/// Selection composed by that fragment, even for a column-only Projection.
///
/// Statement-wide routes reach the child as they reach the parent. The
/// exception is a detached sub-build ([`RouteEdge::detached`]). Parallel
/// Apply carries StreamAgg into its workers, where it can reopen.
/// A Shuffle's sources and workers are `in_shuffle`, and so is
/// everything below them; a worker's root edge is also `shuffle_worker` and
/// admits the statement-wide StreamAgg alone.
pub(super) fn child_edge(
    parent: &PhysicalPlan,
    child: &PhysicalPlan,
    role: Role,
    incoming: RouteEdge,
    here: RouteSet,
) -> RouteEdge {
    if role == Role::ApplyWorkerInner {
        let mut worker = RouteEdge::detached(Open::Reopened, Pull::Thread);
        worker.in_shuffle = incoming.in_shuffle;
        worker.under_pool = incoming.under_pool;
        if !worker.in_shuffle && !worker.under_pool {
            worker.grants = RouteSet::APPLY_INNER;
            worker.statement_wide = incoming
                .statement_wide
                .intersection(RouteSet::APPLY_WORKER_WIDE);
        }
        return worker;
    }
    let granted = |route: Route| here.contains(route);
    let mut grants = RouteSet::EMPTY;
    let mut reopen_cte = false;
    match (parent, role) {
        // These grants are local to a worker with a retained delta reader.
        // Even a direct-column Projection cannot pass them to a child.
        (PhysicalPlan::CTE(_), Role::CteRecursive { expressions })
            if !incoming.in_shuffle && !incoming.under_pool =>
        {
            grants = expressions;
            reopen_cte = grants != RouteSet::EMPTY;
        }
        (_, Role::Child) if incoming.reopen_cte => {}
        (PhysicalPlan::Projection(projection), Role::Child) => {
            let direct = projection.exprs.iter().all(
                |expr| matches!(expr, Expression::Column(column) if column.virtual_expr.is_none()),
            );
            let to_selection = matches!(child, PhysicalPlan::Selection(_));
            let to_projection = matches!(child, PhysicalPlan::Projection(_));
            let to_join = matches!(child, PhysicalPlan::HashJoin(_));
            grants = grants
                .with_if(
                    Route::Selection,
                    granted(Route::Selection) && direct && (to_selection || to_projection),
                )
                .with_if(
                    Route::Projection,
                    granted(Route::Projection) && direct && to_projection,
                )
                .with_if(Route::Push, granted(Route::Push) && direct && to_projection)
                .with_if(
                    Route::HashJoin,
                    granted(Route::HashJoin) && direct && (to_projection || to_join),
                )
                .with_if(Route::Count, granted(Route::Count) && direct && to_join);
        }
        (PhysicalPlan::Projection(_), Role::ProjectionChild) => {
            let pull = granted(Route::Projection) && granted(Route::Selection);
            grants = grants.with_if(
                Route::Selection,
                pull && matches!(child, PhysicalPlan::Limit(_)),
            );
        }
        (PhysicalPlan::Projection(_), Role::ComposedSelection) => {
            reopen_cte = incoming.reopen_cte;
            let pull = granted(Route::Projection) && granted(Route::Selection);
            grants = grants.with_if(Route::Selection, pull);
        }
        (PhysicalPlan::Limit(_), Role::Child) => {
            grants = grants.with_if(
                Route::Selection,
                granted(Route::Selection) && matches!(child, PhysicalPlan::Selection(_)),
            );
        }
        (PhysicalPlan::HashJoin(_), Role::HashJoin { v2: true, .. }) => {
            grants = grants.with_if(Route::Count, granted(Route::Count));
        }
        _ => {}
    }
    let (local_open, pull) = drive(parent, role);
    let open = if incoming.open == Open::Reopened {
        Open::Reopened
    } else {
        local_open
    };
    let in_shuffle =
        incoming.in_shuffle || matches!(role, Role::ShuffleSource | Role::ShuffleWorker);
    // A Shuffle inside a reopened subtree (an Apply's inner) keeps its
    // workers native: item 2 opens the worker root of a Shuffle built and
    // opened once.
    let shuffle_worker = !incoming.in_shuffle && role == Role::ShuffleWorker && open == Open::Once;
    let under_pool = incoming.under_pool || pull == Pull::Pool;
    // The V2 HashJoin's probe edge (#34 item 3, PR 2): the shared pool
    // thread that pulls the child may wait for a TiForth run there, whose
    // reads run on its lane (PR 1). The child takes the edge's routes only
    // when every native operator the routes can leave below them is a
    // leaf reader or pulls on its own thread: a lane thread then never
    // waits for pool work while the pool thread waits for the lane.
    // Everything below this edge stays `under_pool`.
    let pool_leaf = !incoming.under_pool
        && pull == Pull::Pool
        && open == Open::Once
        && reads_only_leaf_readers(child);
    let eligible = matches!(
        (parent, role),
        (
            PhysicalPlan::Sort(_)
                | PhysicalPlan::TopN(_)
                | PhysicalPlan::Limit(_)
                | PhysicalPlan::StreamAgg(_),
            Role::Child
        ) | (PhysicalPlan::Apply(_), Role::Apply { .. })
            | (_, Role::IndexJoinOuter)
            | (PhysicalPlan::HashJoin(_), Role::HashJoin { .. })
    );
    if !in_shuffle && (!under_pool || pool_leaf) {
        if eligible && open == Open::Once {
            grants = RouteSet::EDGE_GRANTED;
        } else if matches!(
            (parent, role),
            (PhysicalPlan::Apply(apply), Role::Apply { index }) if index == apply.hash_join.inner_child_idx
        ) {
            grants = RouteSet::APPLY_INNER;
        } else if open == Open::Reopened
            && matches!(
                (parent, role),
                (
                    PhysicalPlan::MaxOneRow(_) | PhysicalPlan::Limit(_),
                    Role::Child
                )
            )
        {
            grants = grants.union(here.intersection(RouteSet::APPLY_INNER));
        } else if open == Open::Reopened
            && matches!((parent, role), (PhysicalPlan::StreamAgg(_), Role::Child))
            && matches!(
                child,
                PhysicalPlan::Projection(_) | PhysicalPlan::Selection(_)
            )
        {
            // Aggregate arguments computed by a child can use the worker's
            // correlated slots as that child reopens.
            let expressions = RouteSet::of(&[Route::Projection, Route::Selection]);
            grants = grants.union(here.intersection(expressions));
        }
    } else if open == Open::Reopened && under_pool {
        grants = RouteSet::EMPTY;
    }
    if role == Role::IndexJoinInner {
        grants = if in_shuffle || under_pool {
            RouteSet::EMPTY
        } else {
            RouteSet::INDEX_JOIN_INNER
        };
    }
    RouteEdge {
        grants,
        statement_wide: incoming.statement_wide,
        in_shuffle,
        shuffle_worker,
        under_pool,
        reopen_cte,
        open,
        pull,
    }
}

/// A reader that pulls its pages from the coprocessor and its own workers,
/// never from the shared CPU pool: TableReader, IndexReader or
/// IndexLookUpReader. The set an index join's inner fragment (#36) and a
/// route below the V2 probe (#34) may read.
pub(super) fn is_leaf_reader(plan: &PhysicalPlan) -> bool {
    matches!(
        plan,
        PhysicalPlan::TableReader(_)
            | PhysicalPlan::IndexReader(_)
            | PhysicalPlan::IndexLookUpReader(_)
    )
}

/// `plan` is a chain of single-child operators over a leaf reader
/// ([`is_leaf_reader`]) in which no operator submits to the shared CPU
/// pool, whatever the routes take: Selection, Limit, HashAgg and StreamAgg
/// (their native forms pull on the caller or on their own threads), and a
/// Projection only at the top, where a route replaces it or it runs
/// natively above every route (a native Projection runs its workers on the
/// pool). Operators that submit to the pool (the V2 HashJoin, TopN, a
/// Projection lower down) and every other operator end the chain.
fn reads_only_leaf_readers(plan: &PhysicalPlan) -> bool {
    let mut node = plan;
    let mut top = true;
    loop {
        match node {
            node if is_leaf_reader(node) => return true,
            PhysicalPlan::Projection(_) if top => {}
            PhysicalPlan::Selection(_)
            | PhysicalPlan::Limit(_)
            | PhysicalPlan::HashAgg(_)
            | PhysicalPlan::StreamAgg(_) => {}
            _ => return false,
        }
        let [child] = node.children() else {
            return false;
        };
        node = child;
        top = false;
    }
}

/// How `parent` opens and pulls a child in `role`. This is a best-effort
/// reading of the executors, from the #35 edge inventory.
pub(super) fn drive(parent: &PhysicalPlan, role: Role) -> (Open, Pull) {
    match role {
        Role::Child | Role::ProjectionChild | Role::ComposedSelection | Role::MergeJoin { .. } => {
            (Open::Once, Pull::Caller)
        }
        Role::HashAggChild { parallel } => (
            Open::Once,
            if parallel { Pull::Thread } else { Pull::Caller },
        ),
        Role::RouteReader | Role::HashJoinRoute { .. } => (Open::Once, Pull::Lane),
        Role::HashJoin { index, v2 } => {
            let PhysicalPlan::HashJoin(join) = parent else {
                return (Open::Once, Pull::Caller);
            };
            let build = if join.use_outer_to_build {
                1usize.saturating_sub(join.inner_child_idx)
            } else {
                join.inner_child_idx
            };
            // V1 builds and probes on the caller. V2 builds on a lane and
            // probes on the pool, apart from the first chunk.
            let pull = match (v2, index == build) {
                (false, _) => Pull::Caller,
                (true, true) => Pull::Lane,
                (true, false) => Pull::Pool,
            };
            (Open::Once, pull)
        }
        Role::UnionChild | Role::ShuffleSource | Role::ShuffleWorker => (Open::Once, Pull::Thread),
        // Both run on the join's own lane sets (`IndexJoinWorkers`).
        Role::IndexJoinOuter => (Open::Once, Pull::Lane),
        Role::IndexJoinInner => (Open::Reopened, Pull::Lane),
        Role::Apply { index } => {
            let PhysicalPlan::Apply(apply) = parent else {
                return (Open::Once, Pull::Caller);
            };
            let inner = index == apply.hash_join.inner_child_idx;
            // A parallel Apply pulls its outer side on an outer worker. Its
            // inner tree built here is the serial fallback's (the workers
            // build their own).
            let pull = if !inner && apply.concurrency > 1 {
                Pull::Thread
            } else {
                Pull::Caller
            };
            (if inner { Open::Reopened } else { Open::Once }, pull)
        }
        Role::ApplyWorkerInner => (Open::Reopened, Pull::Thread),
        // The thread of whichever CTE reader first pulls (the inventory
        // leaves a shared producer's thread open).
        Role::CteSeed => (Open::Once, Pull::Caller),
        Role::CteRecursive { .. } => (Open::Reopened, Pull::Caller),
    }
}

/// The statement's route policy: which routes its build may take at all.
/// It is computed once and never changed during the build.
#[cfg(feature = "tiforth")]
#[derive(Clone, Copy, Default)]
pub(super) struct RoutePolicy {
    pub(super) enabled: bool,
    routes: RouteSet,
    /// The COUNT route's mode, `Some` exactly when `routes` has COUNT.
    count_mode: Option<super::tiforth_sql_count::Mode>,
    /// Why a route is missing from `routes` (`missing`).
    narrowed: Narrowed,
}

/// The statement-level restrictions behind a [`RoutePolicy`], for the
/// executor route receipt (`missing`).
#[cfg(feature = "tiforth")]
#[derive(Clone, Copy, Default)]
struct Narrowed {
    /// A set operation (`QueryStmt::SetOpr`): no route.
    set_operation: bool,
    /// SELECT ... FOR UPDATE / LOCK IN SHARE MODE: no HashJoin, no Window.
    select_lock: bool,
    /// A prepared execution: no HashJoin, no Window.
    prepared: bool,
    /// A DML statement's source: Projection and Selection only.
    dml_source: bool,
    /// A detached parallel Apply worker (`for_apply_worker`).
    apply_worker: bool,
    /// Routes a test removed (`restrict_to`).
    restricted: RouteSet,
}

#[cfg(feature = "tiforth")]
impl RoutePolicy {
    pub(super) fn for_query(
        query: &tidb_ast::QueryStmt,
        ctx: &crate::StmtContext,
        enabled: bool,
    ) -> Self {
        let select = enabled && matches!(query, tidb_ast::QueryStmt::Select(_));
        let select_lock =
            matches!(query, tidb_ast::QueryStmt::Select(select) if select.lock.is_some());
        let prepared = ctx.is_prepared_execution();
        let unlocked = select && !select_lock && !prepared;
        RoutePolicy {
            narrowed: Narrowed {
                set_operation: !matches!(query, tidb_ast::QueryStmt::Select(_)),
                select_lock,
                prepared,
                ..Narrowed::default()
            },
            enabled,
            routes: RouteSet::EMPTY
                .with_if(Route::Count, select)
                .with_if(Route::Projection, select)
                .with_if(Route::Selection, select)
                .with_if(Route::Push, select)
                .with_if(Route::HashJoin, unlocked)
                .with_if(Route::Window, unlocked)
                .with_if(Route::StreamAgg, select),
            count_mode: select.then(super::tiforth_sql_count::mode),
        }
    }

    pub(super) fn for_dml_source(enabled: bool) -> Self {
        RoutePolicy {
            enabled,
            routes: RouteSet::EMPTY
                .with_if(Route::Projection, enabled)
                .with_if(Route::Selection, enabled),
            count_mode: None,
            narrowed: Narrowed {
                dml_source: true,
                ..Narrowed::default()
            },
        }
    }

    /// Exercise individual grants in the edge matrix without exposing additional
    /// routing controls to host applications.
    #[cfg(test)]
    pub(super) fn restrict_to(mut self, eligible: RouteSet) -> Self {
        self.narrowed.restricted = self.routes.difference(eligible);
        self.routes = self.routes.intersection(eligible);
        self.count_mode = self.count_mode.filter(|_| eligible.contains(Route::Count));
        self
    }

    /// Detached parallel Apply workers only inherit routes with per-open binding support.
    pub(super) fn for_apply_worker(self) -> Self {
        Self {
            enabled: self.enabled,
            routes: self
                .routes
                .intersection(RouteSet::APPLY_INNER.union(RouteSet::APPLY_WORKER_WIDE)),
            count_mode: self.count_mode,
            narrowed: Narrowed {
                apply_worker: true,
                ..self.narrowed
            },
        }
    }

    /// The inventory reason and receipt cause for `route` missing from this
    /// policy, the first restriction that removed it.
    pub(super) fn missing(&self, route: Route) -> (&'static str, &'static str) {
        let n = &self.narrowed;
        if n.restricted.contains(route) {
            ("R55", "policy.test_restriction")
        } else if n.dml_source {
            ("R10", "policy.dml_source")
        } else if n.set_operation {
            ("R09", "policy.set_operation")
        } else if n.select_lock && matches!(route, Route::HashJoin | Route::Window) {
            ("R09", "policy.select_lock")
        } else if n.prepared && matches!(route, Route::HashJoin | Route::Window) {
            ("R09", "policy.prepared_execution")
        } else if n.apply_worker {
            ("R13", "policy.apply_worker")
        } else {
            ("R09", "policy.unlisted")
        }
    }

    pub(super) const fn allows(&self, route: Route) -> bool {
        self.routes.contains(route)
    }

    /// The routes a node built on `edge` may take: `allows && admits`.
    pub(super) const fn routes_at(&self, edge: &RouteEdge) -> RouteSet {
        self.routes.intersection(edge.admitted())
    }

    /// The COUNT route's mode, if a node with `here` may take it.
    pub(super) fn count_mode_at(&self, here: RouteSet) -> Option<super::tiforth_sql_count::Mode> {
        self.count_mode.filter(|_| here.contains(Route::Count))
    }

    #[cfg(test)]
    pub(super) const fn routes(&self) -> RouteSet {
        self.routes
    }
}

/// Test recording of each `build_with_state` entry's edge (#35).
#[cfg(test)]
pub(super) mod record {
    use super::*;
    use std::cell::{Cell, RefCell};

    /// One `build_with_state` entry.
    #[derive(Clone, Debug)]
    pub(in super::super) struct Entry {
        pub(in super::super) depth: usize,
        pub(in super::super) plan: String,
        pub(in super::super) edge: RouteEdge,
        /// The statement's policy routes.
        pub(in super::super) policy: RouteSet,
        /// `policy.allows && edge.admits`.
        pub(in super::super) allowed: RouteSet,
    }

    thread_local! {
        static ENTRIES: RefCell<Option<Vec<Entry>>> = const { RefCell::new(None) };
        static DEPTH: Cell<usize> = const { Cell::new(0) };
    }

    /// Leaves the entry when dropped.
    pub(in super::super) struct Entered(bool);

    impl Drop for Entered {
        fn drop(&mut self) {
            if self.0 {
                DEPTH.set(DEPTH.get() - 1);
            }
        }
    }

    /// Records the entry into `plan` on `edge`, if this thread records.
    pub(in super::super) fn enter(
        plan: &PhysicalPlan,
        edge: RouteEdge,
        policy: RouteSet,
        allowed: RouteSet,
    ) -> Entered {
        let recording = ENTRIES.with_borrow_mut(|entries| {
            let Some(entries) = entries else {
                return false;
            };
            entries.push(Entry {
                depth: DEPTH.get(),
                plan: format!("{}_{}", plan.base().base.tp(), plan.id()),
                edge,
                policy,
                allowed,
            });
            true
        });
        if recording {
            DEPTH.set(DEPTH.get() + 1);
        }
        Entered(recording)
    }

    /// The entries `run` records on this thread.
    pub(in super::super) fn entries<T>(run: impl FnOnce() -> T) -> (T, Vec<Entry>) {
        ENTRIES.set(Some(Vec::new()));
        DEPTH.set(0);
        let result = run();
        (result, ENTRIES.take().unwrap_or_default())
    }
}

#[cfg(all(test, feature = "tiforth"))]
mod missing_tests {
    use super::*;

    fn narrowed(n: Narrowed) -> RoutePolicy {
        RoutePolicy {
            enabled: true,
            narrowed: n,
            ..RoutePolicy::default()
        }
    }

    /// Each statement restriction names its own reason and cause; the first
    /// restriction that removed a route wins.
    #[test]
    fn each_restriction_reports_its_reason_and_cause() {
        let all = Narrowed::default();
        let cases = [
            (
                Narrowed {
                    restricted: RouteSet::of(&[Route::Projection]),
                    dml_source: true,
                    ..all
                },
                Route::Projection,
                ("R55", "policy.test_restriction"),
            ),
            (
                Narrowed {
                    dml_source: true,
                    set_operation: true,
                    ..all
                },
                Route::Count,
                ("R10", "policy.dml_source"),
            ),
            (
                Narrowed {
                    set_operation: true,
                    select_lock: true,
                    ..all
                },
                Route::HashJoin,
                ("R09", "policy.set_operation"),
            ),
            (
                Narrowed {
                    select_lock: true,
                    prepared: true,
                    ..all
                },
                Route::Window,
                ("R09", "policy.select_lock"),
            ),
            (
                Narrowed {
                    select_lock: true,
                    apply_worker: true,
                    ..all
                },
                Route::Count,
                ("R13", "policy.apply_worker"),
            ),
            (
                Narrowed {
                    prepared: true,
                    ..all
                },
                Route::HashJoin,
                ("R09", "policy.prepared_execution"),
            ),
            (
                Narrowed {
                    prepared: true,
                    ..all
                },
                Route::Projection,
                ("R09", "policy.unlisted"),
            ),
            (
                Narrowed {
                    apply_worker: true,
                    ..all
                },
                Route::HashJoin,
                ("R13", "policy.apply_worker"),
            ),
            (all, Route::Push, ("R09", "policy.unlisted")),
        ];
        for (n, route, expected) in cases {
            assert_eq!(narrowed(n).missing(route), expected, "{route:?}");
        }
    }

    #[test]
    fn the_constructors_record_their_restriction() {
        assert_eq!(
            RoutePolicy::for_dml_source(true).missing(Route::Count),
            ("R10", "policy.dml_source")
        );
        let worker = narrowed(Narrowed::default()).for_apply_worker();
        assert_eq!(
            worker.missing(Route::HashJoin),
            ("R13", "policy.apply_worker")
        );
        let restricted =
            RoutePolicy::for_dml_source(true).restrict_to(RouteSet::of(&[Route::Selection]));
        assert_eq!(
            restricted.missing(Route::Projection),
            ("R55", "policy.test_restriction")
        );
        assert_eq!(
            restricted.missing(Route::Count),
            ("R10", "policy.dml_source")
        );
    }
}
