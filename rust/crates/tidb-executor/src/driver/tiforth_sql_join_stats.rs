//! What a V2 HashJoin reports to EXPLAIN ANALYZE when it closes, as Go's
//! `HashJoinV2Exec.Close` registers its `hashJoinRuntimeStatsV2`
//! (`build_hash_table:{...}, probe:{...}`). Its tasks stand for Go's workers:
//! `partition` is a build task's time storing its pages, `build` its time in
//! the groups that index them, `probe` a probe task's time in the join. A
//! spill's rounds are not reported: TiForth restores by partition, not by
//! Go's rounds. Nor is `probe_collision`, which counts the misses in
//! the buckets of Go's hash table; TiForth's index has other buckets.
//!
//! Go's V1 join registers another form. The native V1 join here registers
//! none, and neither does TiForth's.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use tidb_execdetails::runtime_stats::ExecutorRuntimeStatsSource;
use tidb_executor_join::hash_join_stats::{HashJoinRuntimeStatsV2, SharedHashJoinRuntimeStatsV2};

use super::{lock, TaskPlan};

/// Where a join registers its stats, and in which form.
pub(super) struct JoinStats {
    pub(super) source: Arc<dyn ExecutorRuntimeStatsSource>,
    pub(super) plan_id: i32,
    /// Go `HashJoinCtxV2.IsGA`.
    pub(super) ga: bool,
}

impl JoinStats {
    /// The times of one open of the join, run by `tasks`.
    pub(super) fn times(&self, tasks: &TaskPlan) -> Arc<JoinTimes> {
        let probe = tasks.tasks.get();
        Arc::new(JoinTimes {
            stats: HashJoinRuntimeStatsV2::shared(probe, 0, self.ga),
            started: OnceLock::new(),
            partition: TaskTimes::new(tasks.build_tasks.get()),
            build: TaskTimes::new(tasks.build_tasks.get()),
            probe: TaskTimes::new(probe),
            built: AtomicBool::new(false),
            probed: AtomicBool::new(false),
        })
    }

    pub(super) fn register(&self, times: &JoinTimes) {
        times.built();
        times.probed();
        let stats = lock(&times.stats).clone();
        self.source
            .register_stats(i64::from(self.plan_id), Box::new(stats));
    }
}

/// The time one open of the join spent, by stage and task.
pub(super) struct JoinTimes {
    stats: SharedHashJoinRuntimeStatsV2,
    started: OnceLock<Instant>,
    pub(super) partition: TaskTimes,
    pub(super) build: TaskTimes,
    pub(super) probe: TaskTimes,
    built: AtomicBool,
    probed: AtomicBool,
}

impl JoinTimes {
    /// The build and the probe start together, as Go starts its workers.
    pub(super) fn start(&self) {
        self.started.get_or_init(Instant::now);
    }

    /// The build ended, or the run did before it. Counted once.
    pub(super) fn built(&self) {
        let Some(start) = self.started.get() else {
            return;
        };
        if self.built.swap(true, Ordering::AcqRel) {
            return;
        }
        let mut stats = lock(&self.stats);
        stats.add_fetch_and_build_hash_table(start.elapsed());
        for task in self.partition.each() {
            stats.update_partition_data(task);
        }
        for task in self.build.each() {
            stats.update_build_hash_table(task);
        }
        stats.reset_current_round();
    }

    /// The probe ended, or the run did before it. Counted once.
    pub(super) fn probed(&self) {
        let Some(start) = self.started.get() else {
            return;
        };
        if self.probed.swap(true, Ordering::AcqRel) {
            return;
        }
        let mut stats = lock(&self.stats);
        for task in self.probe.each() {
            stats.update_probe_statistic(*start, task);
        }
        stats.finish_probe(*start, 0);
        stats.reset_current_round();
    }
}

/// Nanoseconds each task of a stage spent.
pub(super) struct TaskTimes(Box<[AtomicU64]>);

impl TaskTimes {
    fn new(tasks: usize) -> Self {
        Self((0..tasks.max(1)).map(|_| AtomicU64::new(0)).collect())
    }

    /// Runs `step` as `task`'s; without times it is only run.
    pub(super) fn timed<T>(times: Option<&Self>, task: usize, step: impl FnOnce() -> T) -> T {
        let Some(Self(tasks)) = times else {
            return step();
        };
        let start = Instant::now();
        let result = step();
        let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        tasks[task % tasks.len()].fetch_add(nanos, Ordering::AcqRel);
        result
    }

    fn each(&self) -> impl Iterator<Item = Duration> + '_ {
        self.0
            .iter()
            .map(|nanos| Duration::from_nanos(nanos.load(Ordering::Acquire)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(times: &JoinTimes) -> String {
        tidb_execdetails::RuntimeStats::string(&*lock(&times.stats))
    }

    fn times(ga: bool) -> Arc<JoinTimes> {
        Arc::new(JoinTimes {
            stats: HashJoinRuntimeStatsV2::shared(2, 0, ga),
            started: OnceLock::new(),
            partition: TaskTimes::new(2),
            build: TaskTimes::new(2),
            probe: TaskTimes::new(2),
            built: AtomicBool::new(false),
            probed: AtomicBool::new(false),
        })
    }

    /// The keys Go's `hashJoinRuntimeStatsV2.String` prints, in both forms;
    /// nothing for a join no Next started; no probe where none ran.
    #[test]
    fn the_stats_have_gos_keys() {
        let step = || std::thread::sleep(Duration::from_micros(50));
        for (ga, build_keys, probe_keys) in [
            (
                true,
                &[
                    "{concurrency:2, time:",
                    "fetch:",
                    "max_partition:",
                    "total_partition:",
                    "max_build:",
                    "total_build:",
                ][..],
                &[
                    "{concurrency:2, time:",
                    "fetch_and_wait:",
                    "max_worker_time:",
                    "total_worker_time:",
                    "max_probe:",
                    "total_probe:",
                ][..],
            ),
            (
                false,
                &["{total:", "fetch:", "build:"][..],
                &[
                    "{concurrency:2, total:",
                    "max:",
                    "probe:",
                    "fetch_and_wait:",
                ][..],
            ),
        ] {
            let times = times(ga);
            times.built();
            times.probed();
            assert_eq!(text(&times), "", "not started");
            times.start();
            TaskTimes::timed(Some(&times.partition), 0, step);
            TaskTimes::timed(Some(&times.build), 1, step);
            times.built();
            let built = text(&times);
            assert!(built.starts_with("build_hash_table:"), "{built}");
            assert!(!built.contains("}, probe:{"), "{built}");
            for key in build_keys {
                assert!(built.contains(key), "{key} in {built}");
            }
            TaskTimes::timed(Some(&times.probe), 0, step);
            times.probed();
            let probed = text(&times);
            let probe = probed
                .strip_prefix(&built)
                .and_then(|rest| rest.strip_prefix(", probe:"))
                .unwrap_or_else(|| panic!("{probed}"));
            for key in probe_keys {
                assert!(probe.contains(key), "{key} in {probe}");
            }
            // Close counts nothing again.
            times.built();
            times.probed();
            assert_eq!(text(&times), probed);
        }
    }
}
