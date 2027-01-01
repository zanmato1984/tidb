//! Whether the several tasks a plan has for a run pay. One thread reads a
//! page, computes it and lets the writer have it, one after the other. Several
//! tasks do that at the same time, but hand every page from thread to thread.
//! The run starts as one task on the writer's thread, times its pages, and
//! starts the others once they would save more than that costs.

use std::time::{Duration, Instant};

/// What several tasks have to save on a page of the input. To hand one from
/// the writer's thread to another and back takes about 14 us (macOS arm64, a
/// page of 1,024 rows through a pool thread and the outlet; #refine:#371), so
/// below this they only cost. For another machine, that is what to measure.
pub(in crate::driver::physical_builder) const PAYS: Duration = Duration::from_micros(20);

/// How many pages in a row have to save that much: the clock of one also
/// counts what else the machine does.
const PAGES: usize = 2;

/// The pages of a run's one task, on the clock.
pub(in crate::driver::physical_builder) struct Overlap {
    tasks: u32,
    /// The pages computed so far, and how many of the last ones paid.
    pages: usize,
    paying: usize,
    /// Of the page read last: its read, and how long the writer was away with
    /// rows since then.
    read: Duration,
    away: Duration,
    /// When that read returned, and when the writer left.
    since: Option<Instant>,
    left: Option<Instant>,
    /// The one task was told that its input ends, for the others to go on.
    stopped: bool,
    /// Tests: the pages after which the others start, whatever they cost.
    #[cfg(test)]
    after: Option<usize>,
}

impl Overlap {
    /// Of a run that has `tasks` planned.
    pub(in crate::driver::physical_builder) fn new(tasks: usize) -> Self {
        Self {
            tasks: u32::try_from(tasks).unwrap_or(u32::MAX).max(1),
            pages: 0,
            paying: 0,
            read: Duration::ZERO,
            away: Duration::ZERO,
            since: None,
            left: None,
            stopped: false,
            #[cfg(test)]
            after: None,
        }
    }

    /// Of a run whose one task is to run alone first. In tests none does,
    /// except inside [`several_after`].
    pub(in crate::driver::physical_builder) fn alone(tasks: usize) -> Option<Self> {
        #[cfg(test)]
        return AFTER.get().map(|after| Self {
            after: Some(after),
            ..Self::new(tasks)
        });
        #[cfg(not(test))]
        crate::r390::on(crate::r390::Rule::Alone).then(|| Self::new(tasks))
    }

    /// The writer waits for a page.
    pub(in crate::driver::physical_builder) fn entered(&mut self) {
        if let Some(left) = self.left.take() {
            self.away += left.elapsed();
        }
    }

    /// The writer has its rows.
    pub(in crate::driver::physical_builder) fn left(&mut self) {
        self.left = Some(Instant::now());
    }

    /// Asked before each read, when the pages before it are handed up:
    /// whether several tasks are to do it and all after it. Once they are, the
    /// one task reads no more.
    pub(in crate::driver::physical_builder) fn pays(&mut self) -> bool {
        if let Some(since) = self.since.take() {
            let compute = since.elapsed().saturating_sub(self.away);
            self.page(self.read, compute, self.away);
        }
        self.stopped |= self.paying >= PAGES;
        #[cfg(test)]
        if let Some(after) = self.after {
            self.stopped = self.pages >= after;
        }
        self.stopped
    }

    /// Whether the one task ended for the others, and not with the input.
    pub(in crate::driver::physical_builder) fn stopped(&self) -> bool {
        self.stopped
    }

    /// Reads the next page with `read`.
    pub(in crate::driver::physical_builder) fn read<T>(&mut self, read: impl FnOnce() -> T) -> T {
        let begin = Instant::now();
        let page = read();
        let end = Instant::now();
        self.read = end - begin;
        self.away = Duration::ZERO;
        self.since = Some(end);
        page
    }

    /// A page took so long. The first one counts for nothing: the code and
    /// the data it needs are not in the caches yet.
    fn page(&mut self, read: Duration, compute: Duration, away: Duration) {
        self.pages += 1;
        // At the same time they take as long as the longest of them.
        let longest = read.max(compute / self.tasks).max(away);
        let saved = read + compute + away - longest;
        self.paying = match saved >= PAYS && self.pages > 1 {
            true => self.paying + 1,
            false => 0,
        };
    }
}

#[cfg(test)]
thread_local! {
    static AFTER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Tests: runs `test`, whose runs on this thread start their other tasks
/// after `pages` pages. Elsewhere in tests they start at once: what a page
/// takes there says nothing.
#[cfg(test)]
pub(in crate::driver::physical_builder) fn several_after<T>(
    pages: usize,
    test: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            AFTER.set(self.0);
        }
    }
    let _restore = Restore(AFTER.replace(Some(pages)));
    test()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn us(us: u64) -> Duration {
        Duration::from_micros(us)
    }

    /// The pages after which several of 5 tasks start, of `pages`' read,
    /// compute and away times in microseconds.
    fn start(pages: &[(u64, u64, u64)]) -> Option<usize> {
        let mut overlap = Overlap::new(5);
        for (at, &(read, compute, away)) in pages.iter().enumerate() {
            overlap.page(us(read), us(compute), us(away));
            if overlap.pays() {
                return Some(at + 1);
            }
        }
        None
    }

    #[test]
    fn several_tasks_start_for_what_they_do_at_the_same_time() {
        // A cheap expression over a cheap input stays on one thread.
        assert_eq!(start(&[(5, 7, 4); 50]), None);
        // An expensive one is shared out.
        assert_eq!(start(&[(5, 40, 4); 50]), Some(3));
        // So is the time of a slow read and a slow writer, but not one of
        // them alone: nothing runs beside it.
        assert_eq!(start(&[(100, 7, 100); 50]), Some(3));
        assert_eq!(start(&[(1000, 7, 4); 50]), None);
        assert_eq!(start(&[(5, 7, 1000); 50]), None);
    }

    #[test]
    fn a_page_alone_starts_no_other_tasks() {
        let (cheap, dear) = ((5, 7, 4), (5, 400, 4));
        assert_eq!(start(&[dear, cheap, cheap]), None);
        assert_eq!(start(&[dear, dear, cheap, dear, cheap]), None);
        assert_eq!(start(&[cheap, cheap, dear, dear]), Some(4));
    }

    #[test]
    fn the_one_task_stays_stopped() {
        let mut overlap = Overlap::new(5);
        for _ in 0..3 {
            assert!(!overlap.stopped());
            overlap.page(us(5), us(400), us(4));
        }
        assert!(overlap.pays());
        // Whatever it still hands up, and however often it is asked.
        overlap.page(us(5), us(7), us(4));
        assert!(overlap.stopped() && overlap.pays());
    }

    #[test]
    fn the_time_between_two_nexts_is_the_writers() {
        let mut overlap = Overlap::new(5);
        overlap.entered();
        overlap.read(|| ());
        overlap.left();
        std::thread::sleep(us(500));
        overlap.entered();
        assert!(overlap.away >= us(500));
        overlap.read(|| ());
        assert_eq!(overlap.away, Duration::ZERO);
    }
}
