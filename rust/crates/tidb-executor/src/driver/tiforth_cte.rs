//! Eligibility for a single reopenable expression fragment over a CTE delta.
//! A CTE reader is a reference to a shared producer. The first reader built
//! chooses the executor, but any reader can be first to demand its rows.

use super::*;

/// Intersect the paths to *all* readers before building any of them. A
/// physical CTE keeps its producer plans outside children(). A recursive
/// CTETable is a leaf reading the previous delta, not another CTE reader.
pub(super) fn caller_paths(root: &PhysicalPlan, ctx: &crate::StmtContext) -> HashMap<i32, bool> {
    let mut readers = HashMap::new();
    let mut pending = vec![(root, true)];
    while let Some((plan, caller)) = pending.pop() {
        if let PhysicalPlan::CTE(cte) = plan {
            let id = cte.cte.read().unwrap().id_for_storage;
            *readers.entry(id).or_insert(true) &= caller;
            pending.push((&cte.seed_plan, caller));
            if let Some(recursive) = &cte.recur_plan {
                pending.push((recursive, caller));
            }
        }
        for (index, child) in plan.children().iter().enumerate() {
            pending.push((child, caller && caller_child(plan, index, ctx)));
        }
    }
    readers
}

fn caller_child(plan: &PhysicalPlan, index: usize, ctx: &crate::StmtContext) -> bool {
    use PhysicalPlan::*;
    let role = match plan {
        Lock(_) | Projection(_) | Selection(_) | Limit(_) | Sort(_) | TopN(_) | StreamAgg(_)
        | Expand(_) | MaxOneRow(_) | NominalSort(_) | Window(_) | UnionScan(_) => Role::Child,
        MergeJoin(_) => Role::MergeJoin { index },
        HashAgg(agg) => Role::HashAggChild {
            parallel: native_hash_agg_workers(&agg.agg_funcs, ctx).is_some(),
        },
        // The native V1 join pulls on its caller. A HashJoin TiForth runs
        // reads on its lanes, threads no pool work waits for, so a reader
        // there may wait for the shared producer too. This pass, before the
        // cut, cannot tell a V2 join's lanes from the pool that probes the
        // native one.
        HashJoin(join) => Role::HashJoin {
            index,
            v2: native_hash_join_uses_v2(join, ctx),
        },
        // Parallel Apply can reuse this producer from a detached inner
        // worker even when its serial fallback was built on the caller.
        Apply(apply) if apply.concurrency <= 1 => Role::Apply { index },
        // Union and index join workers, Shuffle, and unknown sub-builds.
        _ => return false,
    };
    tiforth_route_edge::drive(plan, role).1 == Pull::Caller
}
