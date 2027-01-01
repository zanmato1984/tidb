//! #refine:#390, never merged: one switch for each rule by which this host hands
//! over fewer pages, or wakes fewer threads, than the native executors would.
//! `R390_<NAME>=n` sets it; a timing program also changes it between two runs.

use std::sync::atomic::{AtomicI64, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::LazyLock;

/// 1 is what `fab3e0a10` does; 0 turns the rule off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// A Projection starts with one task (`tiforth_overlap.rs`).
    Alone,
    /// The probe side of a join starts with one, and goes back to one
    /// (`tiforth_probe_tasks.rs`).
    Probes,
    /// The tasks of a join write their rows only once the writer is slow
    /// (`tiforth_lane_writer.rs`). Off: always.
    Writer,
    /// An input that ends within two pages has one task (`RunTasks`). Off: no
    /// page is read before the tasks start.
    Short,
    /// A sink task goes on for 8 chunks past the writer. Off: for one.
    Lanes,
    /// A task writes more rows to a chunk that the writer has not taken.
    Reopen,
    /// A task runs steps for up to 5 ms. Off: one step, then the driver.
    Slice,
    /// The thread in Next also runs reads of the run.
    HelpReads,
    /// A task asks for its next page before it works on one. 1: only where the
    /// run reads its input to the end first (an aggregation, a build side);
    /// 0: nowhere; 2: everywhere.
    Ahead,
    /// 2: a Projection and a HashJoin run by the simplest connection
    /// (`tiforth_simple.rs`); 3: and its memory is charged as today; 4: and each
    /// thread has its part of the account.
    Simple,
    /// How many pages a task of the simplest connection reads in its turn.
    Pages,
    /// 2: it converts what it read only once the next task reads.
    Apart,
    /// 2: and it converts nothing (`Tape`), nor reads its child; 3: it reads it;
    /// 4: and keeps no page of the result.
    Bare,
    /// 2: one thread of its own reads for all tasks, as in the native executors.
    Reader,
    /// 2: the simplest connection charges for the chunks of the host too; 3: and a run
    /// without conversions charges the pages it reads (for peaks, not for times);
    /// 4: as the native executors do, in a Projection and not in a join.
    Charge,
    /// When a thread adds its part to the statement's account. 1: the one in Next
    /// does for all; 2: once it has 64 KiB; 3: after each page and each step;
    /// 4: and then first the most that it needed since; 5: at once (for peaks).
    Settle,
    /// 2: the thread in Next runs steps while it waits; 3: and gives one back after
    /// a page once it has something to take.
    Help,
    /// 2: half as many pages ahead, and half as many places for results;
    /// 3: and no more pages in the whole run than it has tasks; 4: and a chunk whose
    /// rows were converted, or handed on, gives its memory back.
    Room,
    /// 2: the waits of a run are timed, and what is live at its peak is kept.
    Watch,
    /// 2: a task starts once there is a page for it.
    Start,
    /// To find what a hand-over costs. 2: a task without a page waits for it on its
    /// thread, so that nobody has to start it again.
    Inplace,
    /// To find what a hand-over costs. 2: the pool is never called: the thread in Next
    /// runs all steps.
    Inline,
    /// 2: what ends the wait of a task puts it into the pool itself, not by way of the
    /// driver; and wakes the thread in Next too if that sleeps, for the pool may be busy.
    /// 3: not that thread, so a run hangs while the pool is busy (for times only).
    /// 4: that thread, if it sleeps, or else the pool.
    Direct,
    /// 2: the thread in Next reads and delivers, and computes only the page that it waits
    /// for, the oldest one that is not computed, if nobody has it. Other tasks take the
    /// pages that are left, from the first one; only one that was called is on its way
    /// at a time. No `Reader`, `Start`, `Inplace`, `Inline` or `Direct` with it.
    Lead,
    /// 2: the lanes of an aggregation merge together if they have 32,768 groups, all added
    /// up; else one does it all. Only with the core of #refine:#391's trial.
    Merge,
    /// 2: a join whose probe side is a join goes on in the tasks and the run of that one.
    Joins,
    /// 2: an aggregation that spills asks the statement's account before its groups grow.
    Asks,
}

/// `Rule::Watch`: nanoseconds that tasks waited for a page, and for a place, and that
/// the thread that reads waited for room; and the bytes at each account's peak.
pub static WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub static SITES: std::sync::Mutex<Vec<std::collections::BTreeMap<(u16, u16), i64>>> = std::sync::Mutex::new(Vec::new());

/// The query that a timing program runs, for `Rule::Bare`.
pub static QUERY: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Bytes of pages that a run holds and did not ask the allocator for: what a timing
/// program replays.
pub static HELD: AtomicI64 = AtomicI64::new(0);

pub const NAMES: [&str; 27] = [
    "ALONE", "PROBES", "WRITER", "SHORT", "LANES", "REOPEN", "SLICE", "HELPREADS", "AHEAD", "SIMPLE", "PAGES", "APART", "BARE", "READER", "CHARGE", "SETTLE", "HELP", "ROOM", "WATCH", "START", "INPLACE", "INLINE", "DIRECT", "LEAD", "MERGE", "JOINS", "ASKS",
];

static SET: LazyLock<[AtomicU8; 27]> = LazyLock::new(|| {
    NAMES.map(|name| {
        let value = std::env::var(format!("R390_{name}"));
        AtomicU8::new(value.map_or(1, |n| n.parse().expect("a small number")))
    })
});

pub fn get(rule: Rule) -> u8 {
    SET[rule as usize].load(Relaxed)
}

pub(crate) fn on(rule: Rule) -> bool {
    get(rule) > 0
}

/// For the runs that start from now on.
pub fn set(name: &str, value: u8) {
    let at = NAMES.iter().position(|own| *own == name);
    SET[at.expect("a rule")].store(value, Relaxed);
}

/// A timing program asks when a run gets to each step, and on which thread.
pub static MARKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static MARKS: std::sync::Mutex<Vec<Mark>> = std::sync::Mutex::new(Vec::new());
/// When, what, on which thread, and what the probe says there.
pub type Mark = (std::time::Instant, &'static str, std::thread::ThreadId, [u64; 4]);
/// Of the timing program: the core, and the instructions and the cycles of this thread.
pub static PROBE: std::sync::OnceLock<fn() -> [u64; 4]> = std::sync::OnceLock::new();

pub fn mark(what: &'static str) {
    if MARKED.load(Relaxed) {
        let probe = PROBE.get().map_or([0; 4], |probe| probe());
        let own = (std::time::Instant::now(), what, std::thread::current().id(), probe);
        MARKS.lock().unwrap().push(own);
    }
}

#[cfg(feature = "tiforth")]
pub use tapes::*;
#[cfg(feature = "tiforth")]
mod tapes {
    use arrow_array::{make_array, RecordBatch};
    use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer};
    use arrow_data::ArrayData;
    use std::sync::{Arc, Mutex};

    /// The pages that a run without conversions reads, by query and side.
    pub static TAPES: Mutex<Vec<(String, Arc<Vec<Arc<RecordBatch>>>)>> = Mutex::new(Vec::new());

    /// A timing program calls it before each run: the run reads pages that no run has
    /// read, as a native one does.
    pub fn fresh() {
        for (_, pages) in TAPES.lock().unwrap().iter_mut() {
            *pages = Arc::new(pages.iter().map(|page| Arc::new(copied(page))).collect());
        }
    }

    fn copied(page: &RecordBatch) -> RecordBatch {
        let columns = page.columns().iter().map(|column| make_array(copy(&column.to_data())));
        RecordBatch::try_new(page.schema(), columns.collect()).expect("a copied page")
    }

    fn copy(data: &ArrayData) -> ArrayData {
        let nulls = data.nulls().map(|own| {
            let bits = own.inner();
            NullBuffer::new(BooleanBuffer::new(Buffer::from(bits.values()), bits.offset(), bits.len()))
        });
        let buffers = data.buffers().iter().map(|own| Buffer::from(own.as_slice()));
        let own = ArrayData::builder(data.data_type().clone()).len(data.len()).offset(data.offset()).nulls(nulls);
        let own = own.buffers(buffers.collect()).child_data(data.child_data().iter().map(copy).collect());
        own.build().expect("copied data")
    }
}
