//! How many BP tasks a TiForth route runs (#refine:#49 B2): as many as the
//! native executor it replaces uses workers at that plan position, taken
//! from the value the native builder computed there, so the two cannot
//! drift apart. Where TiForth runs fewer, it is narrowed here, with the
//! reason.

use std::num::NonZeroUsize;

/// The soft-limit spill action the native HashAgg registers at open
/// (`HashAggSpillGates::soft_limit_spill`, read through
/// [`super::NativeHashAgg::spill`]).
pub(super) use tidb_executor_aggregate::agg_hash_executor::SoftLimitSpill as NativeAggSpill;

/// The workers a native executor uses at a plan position, as the native
/// builder computed them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NativeWorkers {
    /// A serial executor: Window, Sort, Selection, Limit and StreamAgg have
    /// no workers. A Shuffle runs several of them.
    Serial,
    /// `ProjectionExec`'s workers ([`super::native_projection_workers`]):
    /// 0 is the serial path, and 1 the parallel path with one worker.
    Projection(usize),
    /// HashAgg ([`super::NativeHashAgg`]): its partial and final workers,
    /// `None` on the unparallel path, and the spill action it registers.
    HashAgg {
        workers: Option<(usize, usize)>,
        spill: NativeAggSpill,
    },
    /// HashJoin's workers: the plan's concurrency, fixed when it was
    /// planned, and whether it runs as V2 ([`super::native_hash_join_uses_v2`]).
    HashJoin { concurrency: usize, v2: bool },
    /// IndexLookUpJoin's inner workers, or those of an
    /// IndexNestedLoopHashJoin that keeps the outer order.
    IndexJoin { concurrency: usize },
}

/// How a TiForth HashAgg route spills: the TiForth counterpart of the
/// native spill action at its position, never chosen from the task count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpillKind {
    /// The native serial `AggSpillDiskAction`: `sink_with_serial_spill`,
    /// one task.
    SerialSpill,
    /// The native `ParallelAggSpillDiskAction`: `sink_with_spill`, at any
    /// task count (also one task, at partial concurrency 1).
    Spilling,
    /// No native spill action: `sink_with_cancel`. Over the quota the
    /// statement's hard-limit action applies, as natively.
    None,
}

/// What a TiForth route runs at that position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TaskPlan {
    /// The tasks over the operator's input (HashJoin: its probe input).
    pub(super) tasks: NonZeroUsize,
    /// HashJoin's build tasks; the same as `tasks` for every other operator.
    pub(super) build_tasks: NonZeroUsize,
    /// HashAgg's merge tasks, which also hand up its result and run the
    /// members above it in its segment; one for every other operator.
    pub(super) merge_tasks: NonZeroUsize,
    /// The route delivers in input order: the native executor keeps its
    /// input's order across its workers. HashJoin's V1 does too, but no
    /// statement can tell: a join's rows have no order.
    pub(super) ordered: bool,
    pub(super) spill: SpillKind,
}

pub(super) fn tiforth_tasks(native: NativeWorkers) -> TaskPlan {
    let mut build = None;
    let mut merge = 1;
    let mut spill = SpillKind::None;
    let (workers, ordered) = match native {
        NativeWorkers::Serial => (1, true),
        // Native reorders its workers' outputs by fetch sequence
        // (`ProjectionExec::parallel_next`). A projection that needs
        // TiForth's ordered lane (a session service) cannot run on several
        // tasks: its fragment runs one (`Binding::pull_tasks`).
        NativeWorkers::Projection(workers) => (workers, true),
        NativeWorkers::HashAgg {
            workers,
            spill: native_spill,
        } => {
            // The spill kind follows the native action at this position,
            // not the task count: at partial concurrency 1 and final
            // concurrency > 1 native runs the parallel path, so the route
            // runs `spilling` at one task.
            spill = match native_spill {
                NativeAggSpill::Serial => SpillKind::SerialSpill,
                NativeAggSpill::Parallel => SpillKind::Spilling,
                NativeAggSpill::None => SpillKind::None,
            };
            // The partial workers consume the input, the final workers merge
            // it and hand up the result.
            let (partial, final_) = workers.unwrap_or((1, 1));
            merge = final_;
            (partial, false)
        }
        // V1 builds on the session thread (`JoinExec::build_table`) and
        // probes on `concurrency` workers. V2 builds and probes on
        // `concurrency` workers each.
        NativeWorkers::HashJoin { concurrency, v2 } => {
            build = Some(if v2 { concurrency } else { 1 });
            (concurrency, false)
        }
        // Native hands up a task's rows once those before it are out.
        NativeWorkers::IndexJoin { concurrency } => (concurrency, true),
    };
    let tasks = NonZeroUsize::new(workers).unwrap_or(NonZeroUsize::MIN);
    TaskPlan {
        tasks,
        build_tasks: build.and_then(NonZeroUsize::new).unwrap_or(tasks),
        merge_tasks: NonZeroUsize::new(merge).unwrap_or(NonZeroUsize::MIN),
        ordered: ordered || workers <= 1,
        spill,
    }
}

impl TaskPlan {
    /// Whether one task runs the whole operator, as a native serial executor
    /// does.
    pub(super) fn is_serial(self) -> bool {
        const ONE: NonZeroUsize = NonZeroUsize::MIN;
        self.spill != SpillKind::Spilling && (self.tasks, self.merge_tasks) == (ONE, ONE)
    }

    /// The plan of an aggregate without grouping keys, which runs resident:
    /// its one group is in memory at the end whatever spills. The native
    /// serial action spills only rows of new groups once one exists, so it
    /// writes nothing here. The parallel one writes the partial workers'
    /// states and reads them back into that group. One native final worker
    /// has the group.
    pub(super) fn ungrouped(self) -> Self {
        Self {
            spill: SpillKind::None,
            merge_tasks: NonZeroUsize::MIN,
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(tasks: usize, ordered: bool) -> TaskPlan {
        let tasks = NonZeroUsize::new(tasks).unwrap();
        TaskPlan {
            tasks,
            build_tasks: tasks,
            merge_tasks: NonZeroUsize::MIN,
            ordered,
            spill: SpillKind::None,
        }
    }

    fn hash_agg(workers: Option<(usize, usize)>, spill: NativeAggSpill) -> NativeWorkers {
        NativeWorkers::HashAgg { workers, spill }
    }

    #[test]
    fn a_route_runs_the_native_workers_of_its_position() {
        assert_eq!(tiforth_tasks(NativeWorkers::Serial), plan(1, true));
        // The serial path and one parallel worker are both one task.
        assert_eq!(tiforth_tasks(NativeWorkers::Projection(0)), plan(1, true));
        assert_eq!(tiforth_tasks(NativeWorkers::Projection(1)), plan(1, true));
        assert_eq!(tiforth_tasks(NativeWorkers::Projection(5)), plan(5, true));
        let none = NativeAggSpill::None;
        assert_eq!(tiforth_tasks(hash_agg(None, none)), plan(1, true));
        for (partial, final_) in [(4, 2), (1, 5), (4, 1)] {
            let expected = TaskPlan {
                merge_tasks: NonZeroUsize::new(final_).unwrap(),
                ..plan(partial, partial == 1)
            };
            let native = hash_agg(Some((partial, final_)), none);
            assert_eq!(tiforth_tasks(native), expected);
        }
    }

    #[test]
    fn an_index_join_matches_on_the_native_inner_workers_in_order() {
        let join = |concurrency| tiforth_tasks(NativeWorkers::IndexJoin { concurrency });
        assert_eq!(join(5), plan(5, true));
        assert_eq!(join(1), plan(1, true));
        assert_eq!(join(0), plan(1, true));
    }

    /// V1 builds serially and probes on `concurrency` workers; V2 builds and
    /// probes on `concurrency` workers.
    #[test]
    fn a_hash_join_builds_and_probes_on_the_native_workers() {
        let join = |concurrency, v2| tiforth_tasks(NativeWorkers::HashJoin { concurrency, v2 });
        let tasks = |n| NonZeroUsize::new(n).unwrap();
        for (concurrency, v2, build, probe, ordered) in [
            (5, true, 5, 5, false),
            (5, false, 1, 5, false),
            (3, false, 1, 3, false),
            (2, true, 2, 2, false),
            (1, true, 1, 1, true),
            (1, false, 1, 1, true),
            (0, true, 1, 1, true),
        ] {
            let plan = join(concurrency, v2);
            assert_eq!(
                (plan.build_tasks, plan.tasks, plan.ordered, plan.spill),
                (tasks(build), tasks(probe), ordered, SpillKind::None),
                "concurrency {concurrency} v2 {v2}"
            );
        }
    }

    /// Native registration (`HashAggSpillGates::soft_limit_spill`, which the
    /// native executor calls at open): the serial path registers its action
    /// under tracking and temporary storage, DISTINCT or not, ignoring the
    /// parallel-spill switch; the parallel path also needs the switch and
    /// no DISTINCT.
    #[test]
    fn the_native_hash_agg_registers_its_spill_action_as_go() {
        use tidb_executor_aggregate::agg_hash_executor::HashAggSpillGates;
        for serial in [true, false] {
            for track in [true, false] {
                for tmp in [true, false] {
                    for parallel_spill in [true, false] {
                        for distinct in [true, false] {
                            let gates = HashAggSpillGates {
                                is_unparallel_exec: serial,
                                has_distinct: distinct,
                                track_aggregate_memory_usage: track,
                                enable_parallel_hashagg_spill: parallel_spill,
                            };
                            let expected = match (serial, track && tmp, parallel_spill && !distinct)
                            {
                                (true, true, _) => NativeAggSpill::Serial,
                                (false, true, true) => NativeAggSpill::Parallel,
                                _ => NativeAggSpill::None,
                            };
                            assert_eq!(
                                gates.soft_limit_spill(tmp),
                                expected,
                                "{gates:?} tmp {tmp}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The HashAgg route's matrix, from the native builder's own value
    /// (`native_hash_agg`): serial or parallel, the native spill action,
    /// and DISTINCT. The spill kind follows the native action, never the
    /// task count; without grouping keys the route runs resident at the same
    /// tasks.
    #[test]
    fn the_hash_agg_route_matrix() {
        use tidb_datatype::{FieldType, FieldTypeCode};
        use tidb_expr::{column::Column, expression::Expression};
        use tidb_expression_aggregation::{names, AggFuncDesc};
        let column = || Expression::Column(Column::new(1, FieldType::new(FieldTypeCode::LongLong)));
        let count = AggFuncDesc::new(
            &tidb_exprctx::NoColumns,
            names::COUNT,
            vec![column()],
            false,
        )
        .unwrap();
        let distinct =
            AggFuncDesc::new(&tidb_exprctx::NoColumns, names::COUNT, vec![column()], true).unwrap();
        use SpillKind::{None as Resident, SerialSpill, Spilling};
        // (partial, final), DISTINCT, temporary storage
        //   -> tasks, spill kind
        for ((partial, final_), has_distinct, tmp, tasks, spill) in [
            // Serial position: `serial_spill` at one task under tmp.
            ((1, 1), false, true, 1, SerialSpill),
            ((1, 1), true, true, 1, SerialSpill),
            ((1, 1), false, false, 1, Resident),
            // Parallel: `spilling` at P tasks under tmp without DISTINCT.
            ((5, 5), false, true, 5, Spilling),
            ((4, 1), false, true, 4, Spilling),
            ((5, 5), false, false, 5, Resident),
            // (1, F>1) is the native parallel path: `spilling` at one task.
            ((1, 5), false, true, 1, Spilling),
            ((1, 5), false, false, 1, Resident),
            // Parallel DISTINCT registers nothing even under tmp: resident
            // at P tasks, the hard limit applies (CANCEL 8175, LOG runs on).
            ((5, 5), true, true, 5, Resident),
            ((1, 5), true, true, 1, Resident),
            ((4, 1), true, false, 4, Resident),
        ] {
            let ctx = crate::StmtContext::for_query()
                .with_hashagg_concurrency_values(partial, final_)
                .with_tmp_storage_on_oom(tmp);
            let descriptors = [if has_distinct {
                distinct.clone()
            } else {
                count.clone()
            }];
            let native = super::super::native_hash_agg(&descriptors, &ctx);
            let plan = tiforth_tasks(NativeWorkers::HashAgg {
                workers: native.workers,
                spill: native.spill(&ctx),
            });
            let at = format!("({partial},{final_}) distinct {has_distinct} tmp {tmp}");
            assert_eq!(
                (plan.tasks.get(), plan.spill, plan.ordered),
                (tasks, spill, tasks == 1),
                "{at}"
            );
            assert_eq!(plan.build_tasks, plan.tasks, "{at}");
            assert_eq!(plan.merge_tasks.get(), final_, "{at}");
            let ungrouped = plan.ungrouped();
            assert_eq!(ungrouped.spill, Resident, "{at}");
            assert_eq!(ungrouped.tasks, plan.tasks, "{at}");
            assert_eq!(ungrouped.merge_tasks.get(), 1, "{at}");
        }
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
        let count = AggFuncDesc::new(
            &tidb_exprctx::NoColumns,
            names::COUNT,
            vec![column()],
            false,
        )
        .unwrap();
        let mut ordered = AggFuncDesc::new(
            &tidb_exprctx::NoColumns,
            names::GROUP_CONCAT,
            vec![column()],
            false,
        )
        .unwrap();
        ordered.order_by_items.push(ByItems::new(column(), false));
        let workers = |descriptors: &[AggFuncDesc], partial, final_| {
            let ctx =
                crate::StmtContext::for_query().with_hashagg_concurrency_values(partial, final_);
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
            assert_eq!(
                workers(&unordered, partial, final_),
                expected,
                "({partial}, {final_})"
            );
        }
        assert_eq!(workers(&[count, ordered], 5, 5), None);
    }
}
