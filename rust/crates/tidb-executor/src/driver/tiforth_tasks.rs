//! How many BP tasks a TiForth route runs (#refine:#49 B2): as many as the
//! native executor it replaces uses workers at that plan position, taken
//! from the value the native builder computed there, so the two cannot
//! drift apart. Where TiForth runs fewer, it is narrowed here, with the
//! reason.

use std::num::NonZeroUsize;

/// The workers a native executor uses at a plan position, as the native
/// builder computed them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NativeWorkers {
    /// A serial executor: Window, Sort, Selection, Limit, and StreamAgg
    /// outside a Shuffle have no workers.
    Serial,
    /// `ProjectionExec`'s workers ([`super::native_projection_workers`]):
    /// 0 is the serial path, and 1 the parallel path with one worker.
    Projection(usize),
    /// HashAgg's partial and final workers
    /// ([`super::native_hash_agg_workers`]); `None` is the unparallel path.
    #[allow(dead_code)] // The aggregate routes take it in B2 PR4.
    HashAgg(Option<(usize, usize)>),
    /// HashJoin's workers: the plan's concurrency, fixed when it was
    /// planned, and whether it runs as V2 ([`super::native_hash_join_uses_v2`]).
    #[allow(dead_code)] // The HashJoin route takes it in B2 PR4.
    HashJoin { concurrency: usize, v2: bool },
}

/// What a TiForth route runs at that position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TaskPlan {
    pub(super) tasks: NonZeroUsize,
    /// The native executor keeps its input's order across its workers, so
    /// the route must deliver in input order too.
    pub(super) ordered: bool,
}

pub(super) fn tiforth_tasks(native: NativeWorkers) -> TaskPlan {
    let (workers, ordered) = match native {
        NativeWorkers::Serial => (1, true),
        // Native reorders its workers' outputs by fetch sequence
        // (`ProjectionExec::parallel_next`). A projection that needs
        // TiForth's ordered lane (a session service) cannot run on several
        // tasks: the pull route leaves it native then (`Binding::pull_tasks`),
        // and the push route does not take it (`Binding::can_push`).
        NativeWorkers::Projection(workers) => (workers, true),
        NativeWorkers::HashAgg(None) => (1, false),
        // The partial workers consume the input. TiForth's HashAgg merges
        // in one task: it has no parallel final stage, so the final
        // workers are narrowed to one here (#refine:#50: the merge's task
        // count from the host).
        NativeWorkers::HashAgg(Some((partial, _final))) => (partial, false),
        // V1 releases in probe-input order; V2 takes outputs as they come.
        NativeWorkers::HashJoin { concurrency, v2 } => (concurrency, !v2),
    };
    TaskPlan {
        tasks: NonZeroUsize::new(workers).unwrap_or(NonZeroUsize::MIN),
        ordered: ordered || workers <= 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(tasks: usize, ordered: bool) -> TaskPlan {
        TaskPlan {
            tasks: NonZeroUsize::new(tasks).unwrap(),
            ordered,
        }
    }

    #[test]
    fn a_route_runs_the_native_workers_of_its_position() {
        assert_eq!(tiforth_tasks(NativeWorkers::Serial), plan(1, true));
        // The serial path and one parallel worker are both one task.
        assert_eq!(tiforth_tasks(NativeWorkers::Projection(0)), plan(1, true));
        assert_eq!(tiforth_tasks(NativeWorkers::Projection(1)), plan(1, true));
        assert_eq!(tiforth_tasks(NativeWorkers::Projection(5)), plan(5, true));
        assert_eq!(tiforth_tasks(NativeWorkers::HashAgg(None)), plan(1, true));
        assert_eq!(tiforth_tasks(NativeWorkers::HashAgg(Some((4, 2)))), plan(4, false));
        assert_eq!(tiforth_tasks(NativeWorkers::HashAgg(Some((1, 5)))), plan(1, true));
        assert_eq!(
            tiforth_tasks(NativeWorkers::HashJoin { concurrency: 5, v2: true }),
            plan(5, false)
        );
        assert_eq!(
            tiforth_tasks(NativeWorkers::HashJoin { concurrency: 5, v2: false }),
            plan(5, true)
        );
        assert_eq!(
            tiforth_tasks(NativeWorkers::HashJoin { concurrency: 1, v2: true }),
            plan(1, true)
        );
    }

    /// The native HashAgg's workers, now read through
    /// `native_hash_agg_workers` by both the native builder and the
    /// routes, are Go's: parallel unless an ordered function, both
    /// concurrencies at 1, or either at 0.
    #[test]
    fn the_native_hash_agg_workers_are_unchanged() {
        use tidb_datatype::{FieldType, FieldTypeCode};
        use tidb_expr::{column::Column, expression::Expression};
        use tidb_expression_aggregation::{names, AggFuncDesc, ByItems};
        let column = || Expression::Column(Column::new(1, FieldType::new(FieldTypeCode::LongLong)));
        let count = AggFuncDesc::new(&tidb_exprctx::NoColumns, names::COUNT, vec![column()], false).unwrap();
        let mut ordered = AggFuncDesc::new(&tidb_exprctx::NoColumns, names::GROUP_CONCAT, vec![column()], false)
            .unwrap();
        ordered.order_by_items.push(ByItems::new(column(), false));
        let workers = |descriptors: &[AggFuncDesc], partial, final_| {
            let ctx = crate::StmtContext::for_query().with_hashagg_concurrency_values(partial, final_);
            super::super::native_hash_agg_workers(descriptors, &ctx)
        };
        let unordered = [count.clone()];
        for (partial, final_, expected) in [
            (1, 1, None),
            (0, 4, None),
            (4, 0, None),
            (4, 1, Some((4, 1))),
            (1, 4, Some((1, 4))),
            (5, 5, Some((5, 5))),
        ] {
            assert_eq!(workers(&unordered, partial, final_), expected, "({partial}, {final_})");
        }
        assert_eq!(workers(&[count, ordered], 5, 5), None);
    }
}
