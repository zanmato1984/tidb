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
    /// A serial executor: Window, Sort, Selection, Limit, and StreamAgg
    /// outside a Shuffle have no workers.
    Serial,
    /// `ProjectionExec`'s workers ([`super::native_projection_workers`]):
    /// 0 is the serial path, and 1 the parallel path with one worker.
    Projection(usize),
    /// HashAgg ([`super::NativeHashAgg`]): its partial and final workers,
    /// `None` on the unparallel path, and the spill action it registers.
    /// `global_group_concat`: the route binds TiForth's `GlobalGroupConcat`
    /// (a bounded GROUP_CONCAT(DISTINCT) or GROUP_CONCAT(.. ORDER BY)).
    HashAgg {
        workers: Option<(usize, usize)>,
        spill: NativeAggSpill,
        global_group_concat: bool,
    },
    /// HashJoin's workers: the plan's concurrency, fixed when it was
    /// planned, and whether it runs as V2 ([`super::native_hash_join_uses_v2`]).
    HashJoin { concurrency: usize, v2: bool },
    /// A Shuffle's workers: the plan's concurrency, which the planner
    /// already capped at the partition columns' NDV. Its output takes the
    /// workers' chunks as they come.
    Shuffle { concurrency: usize },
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
    /// The native executor keeps its input's order across its workers, so
    /// the route must deliver in input order too.
    pub(super) ordered: bool,
    pub(super) spill: SpillKind,
}

pub(super) fn tiforth_tasks(native: NativeWorkers) -> TaskPlan {
    let mut build = None;
    let mut spill = SpillKind::None;
    let (workers, ordered) = match native {
        NativeWorkers::Serial => (1, true),
        // Native reorders its workers' outputs by fetch sequence
        // (`ProjectionExec::parallel_next`). A projection that needs
        // TiForth's ordered lane (a session service) cannot run on several
        // tasks: the pull route leaves it native then (`Binding::pull_tasks`),
        // and the push route does not take it (`Binding::can_push`).
        NativeWorkers::Projection(workers) => (workers, true),
        NativeWorkers::HashAgg {
            workers,
            spill: native_spill,
            global_group_concat,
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
            let tasks = match workers {
                // TiForth's GlobalGroupConcat runs one task: it binds its
                // DISTINCT HashAgg and its concatenation at one task
                // (`group_concat.rs`, `let serial = NonZeroUsize::MIN`). Native
                // runs it on its parallel path when the concurrencies allow;
                // the concatenation order is not fixed there either, so one
                // task is one native outcome. It stays on the route.
                Some(_) if global_group_concat => 1,
                // The partial workers consume the input. TiForth's HashAgg
                // merges in one task: it has no parallel final stage, so the
                // final workers are narrowed to one here (#refine:#50: the
                // merge's task count from the host).
                Some((partial, _final)) => partial,
                None => 1,
            };
            (tasks, false)
        }
        // V1 builds on the session thread (`JoinExec::build_table`) and
        // probes on `concurrency` workers, releasing in probe-input order.
        // V2 builds and probes on `concurrency` workers each and takes
        // outputs as they come.
        NativeWorkers::HashJoin { concurrency, v2 } => {
            build = Some(if v2 { concurrency } else { 1 });
            (concurrency, !v2)
        }
        NativeWorkers::Shuffle { concurrency } => (concurrency, false),
    };
    let tasks = NonZeroUsize::new(workers).unwrap_or(NonZeroUsize::MIN);
    TaskPlan {
        tasks,
        build_tasks: build.and_then(NonZeroUsize::new).unwrap_or(tasks),
        ordered: ordered || workers <= 1,
        spill,
    }
}

impl TaskPlan {
    /// A HashAgg route can take its position: TiForth has the spill route
    /// for the native action there. ScalarAgg has none, so a scalar
    /// aggregate with a native spill action stays native.
    pub(super) fn hash_agg_routes(&self, grouped: bool) -> bool {
        self.spill == SpillKind::None || grouped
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
            ordered,
            spill: SpillKind::None,
        }
    }

    fn hash_agg(workers: Option<(usize, usize)>, spill: NativeAggSpill) -> NativeWorkers {
        NativeWorkers::HashAgg {
            workers,
            spill,
            global_group_concat: false,
        }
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
        assert_eq!(tiforth_tasks(hash_agg(Some((4, 2)), none)), plan(4, false));
        assert_eq!(tiforth_tasks(hash_agg(Some((1, 5)), none)), plan(1, true));
    }

    /// A Shuffle runs as many buckets as the plan's concurrency, unordered.
    /// The variant carries only the planned value: the window concurrency
    /// it was capped from is not an input (`shuffle_window_buckets_follow_the_plan`
    /// checks the route against it).
    #[test]
    fn a_shuffle_runs_its_planned_concurrency() {
        for concurrency in [2, 3, 5] {
            assert_eq!(
                tiforth_tasks(NativeWorkers::Shuffle { concurrency }),
                plan(concurrency, false),
                "concurrency {concurrency}"
            );
        }
    }

    /// V1 builds serially and probes on `concurrency` workers in probe
    /// order; V2 builds and probes on `concurrency` workers, unordered.
    #[test]
    fn a_hash_join_builds_and_probes_on_the_native_workers() {
        let join = |concurrency, v2| tiforth_tasks(NativeWorkers::HashJoin { concurrency, v2 });
        let tasks = |n| NonZeroUsize::new(n).unwrap();
        for (concurrency, v2, build, probe, ordered) in [
            (5, true, 5, 5, false),
            (5, false, 1, 5, true),
            (3, false, 1, 3, true),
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
                            let expected = match (serial, track && tmp, parallel_spill && !distinct) {
                                (true, true, _) => NativeAggSpill::Serial,
                                (false, true, true) => NativeAggSpill::Parallel,
                                _ => NativeAggSpill::None,
                            };
                            assert_eq!(gates.soft_limit_spill(tmp), expected, "{gates:?} tmp {tmp}");
                        }
                    }
                }
            }
        }
    }

    /// The HashAgg route's matrix, from the native builder's own value
    /// (`native_hash_agg`): serial or parallel, the native spill action,
    /// DISTINCT, and grouped or scalar. The spill kind follows the native
    /// action, never the task count; a scalar aggregate has no TiForth
    /// spill route, so with a native action it stays native.
    #[test]
    fn the_hash_agg_route_matrix() {
        use tidb_datatype::{FieldType, FieldTypeCode};
        use tidb_expr::{column::Column, expression::Expression};
        use tidb_expression_aggregation::{names, AggFuncDesc};
        let column = || Expression::Column(Column::new(1, FieldType::new(FieldTypeCode::LongLong)));
        let count = AggFuncDesc::new(&tidb_exprctx::NoColumns, names::COUNT, vec![column()], false).unwrap();
        let distinct = AggFuncDesc::new(&tidb_exprctx::NoColumns, names::COUNT, vec![column()], true).unwrap();
        use SpillKind::{None as Resident, SerialSpill, Spilling};
        // (partial, final), DISTINCT, temporary storage
        //   -> tasks, spill kind, grouped routes, scalar routes
        for ((partial, final_), has_distinct, tmp, tasks, spill, grouped, scalar) in [
            // Serial position: `serial_spill` at one task under tmp.
            ((1, 1), false, true, 1, SerialSpill, true, false),
            ((1, 1), true, true, 1, SerialSpill, true, false),
            ((1, 1), false, false, 1, Resident, true, true),
            // Parallel: `spilling` at P tasks under tmp without DISTINCT.
            ((5, 5), false, true, 5, Spilling, true, false),
            ((4, 1), false, true, 4, Spilling, true, false),
            ((5, 5), false, false, 5, Resident, true, true),
            // (1, F>1) is the native parallel path: `spilling` at one task.
            ((1, 5), false, true, 1, Spilling, true, false),
            ((1, 5), false, false, 1, Resident, true, true),
            // Parallel DISTINCT registers nothing even under tmp: resident
            // at P tasks, the hard limit applies (CANCEL 8175, LOG runs on).
            ((5, 5), true, true, 5, Resident, true, true),
            ((1, 5), true, true, 1, Resident, true, true),
            ((4, 1), true, false, 4, Resident, true, true),
        ] {
            let ctx = crate::StmtContext::for_query()
                .with_hashagg_concurrency_values(partial, final_)
                .with_tmp_storage_on_oom(tmp);
            let descriptors = [if has_distinct { distinct.clone() } else { count.clone() }];
            let native = super::super::native_hash_agg(&descriptors, &ctx);
            let plan = tiforth_tasks(NativeWorkers::HashAgg {
                workers: native.workers,
                spill: native.spill(&ctx),
                global_group_concat: false,
            });
            let at = format!("({partial},{final_}) distinct {has_distinct} tmp {tmp}");
            assert_eq!((plan.tasks.get(), plan.spill, plan.ordered), (tasks, spill, tasks == 1), "{at}");
            assert_eq!(plan.build_tasks, plan.tasks, "{at}");
            assert_eq!(
                (plan.hash_agg_routes(true), plan.hash_agg_routes(false)),
                (grouped, scalar),
                "{at}"
            );
        }
    }

    /// TiForth's GlobalGroupConcat runs one task whatever the native
    /// workers; its spill kind still follows the native action.
    #[test]
    fn a_global_group_concat_runs_one_task() {
        for (workers, spill, kind) in [
            (Some((5, 5)), NativeAggSpill::None, SpillKind::None),
            (Some((4, 1)), NativeAggSpill::Parallel, SpillKind::Spilling),
            (Some((1, 5)), NativeAggSpill::None, SpillKind::None),
            (None, NativeAggSpill::Serial, SpillKind::SerialSpill),
        ] {
            let plan = tiforth_tasks(NativeWorkers::HashAgg {
                workers,
                spill,
                global_group_concat: true,
            });
            assert_eq!((plan.tasks.get(), plan.spill), (1, kind), "{workers:?}");
            // The same position without it runs the partial workers.
            let partial = workers.map_or(1, |(partial, _)| partial);
            assert_eq!(tiforth_tasks(hash_agg(workers, spill)).tasks.get(), partial);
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
