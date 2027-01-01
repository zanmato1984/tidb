//! The SQL adapter of the core joins (#refine:#202): a HashJoin or a
//! MergeJoin bound with its plan ([`binding`]). A HashJoin runs as two
//! pipelines over its two sides; a MergeJoin as one, a channel on each side.
//! The members of its segment on a side are the first pipes there, over the
//! native input of the lowest. Those above it follow the join, on its probe
//! tasks: as its result pipes up to the host ([`SqlHashJoin`]), or into the
//! segment's HashAgg, whose run the join is then part of ([`JoinBelow`]).
//! A segment can start with a UnionAll in the same place ([`union`]), or with
//! an IndexJoin, whose inner side the host looks up ([`lookup`]).

use super::enough::Above;
use super::host_run::{context, HostError, NativeRead, RunHost, RunOptions, StatementRound};
use super::inner::ReopenRounds;
use super::lane_writer::KeptOutput;
use super::members::{
    only_selects, relabelled, InputMembers, JoinMember, JoinPages, KeptSide, MemberFailure,
    OpenInput, OpenResult, ReadCharge, ResultMembers, SideRead, WrittenJoin,
};
use super::probe_tasks::{ProbeStart, ProbeTasks};
use super::*;
use crate::driver::physical_builder::tiforth_route_stats::RouteStats;
use crate::driver::physical_builder::tiforth_routes::{self, OrDecline};
use crate::driver::physical_builder::tiforth_sort::SortSpill;
use crate::driver::physical_builder::tiforth_sql_count::{
    sorted_side::{SideSort, SortedSide},
    spill_io::NativeSpill,
    SegmentStage,
};
use crate::driver::physical_builder::tiforth_tasks::{tiforth_tasks, NativeWorkers, TaskPlan};
use crate::tiforth_hashjoin_tcp_probe::Probe;
use binding::{Algorithm, JoinInput, JoinNode, JoinTemplate, PlannedJoin, Surroundings};
use broken_pipeline::{
    Continuation, PipeOperator, Pipeline, PipelineChannel, SharedResumer, SharedSinkOp,
    SharedSourceOp, SinkOperator, SourceOperator, Task, TaskGroup, TaskStatus,
};
use stats::{JoinStats, JoinTimes, TaskTimes};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tidb_planner_core_operator_physicalop::PhysicalHashJoin;
use tiforth_functions::scalar::Scalar;
use tiforth_operator::hash_join::{
    BuildSide, HashJoin, HashJoinExecution, HashJoinPlan, HashJoinProbe, HashJoinSpill,
    HashJoinTemplate, InputColumn, JoinConditions, JoinKey, JoinMode, JoinPredicate, KeyEquality,
    NullCondition, OutputColumn, PairCondition,
};
use tiforth_operator::merge_join::{MergeJoinSpill, MergeJoinTemplate};
use tiforth_operator::spill::CheckCancel;
use tiforth_types::HostColumns;
use tiforth_types::{RecordBatchLayout, SqlType};

#[path = "tiforth_sql_join_binding.rs"]
pub(in crate::driver::physical_builder) mod binding;
#[path = "tiforth_channel_sink.rs"]
mod channel_sink;
#[path = "tiforth_sql_lookup.rs"]
pub(in crate::driver::physical_builder) mod lookup;
#[path = "tiforth_sql_join_stats.rs"]
mod stats;
#[path = "tiforth_sql_union.rs"]
mod union;
use channel_sink::ChannelSink;
use lookup::{ApplyNative, LookupFeed, SegmentLookup, StartedApply};
pub(in crate::driver::physical_builder) use lookup::{IndexLookups, LoweredInner, LoweredLookup};
use serial::SerialRun;
pub(in crate::driver::physical_builder) use union::LoweredUnion;
use union::{SegmentUnion, UnionFeed};

#[derive(Clone, Copy, Debug)]
enum Stage {
    Build,
    Probe,
}

/// Traces the HashJoin's own task groups: the start of each group, its
/// continuation and its end.
#[derive(Clone)]
struct GroupTrace {
    id: i32,
    stage: Stage,
    // The join's times by task, where the statement reports them.
    times: Option<Arc<JoinTimes>>,
    // The rows the probe handed on while probing. The rows of the partitions
    // it wrote leave later, from its implicit source, which restores them.
    handed_on: Arc<AtomicUsize>,
    // `JoinTest::fail_build`.
    #[cfg(any(test, feature = "tiforth-count-test"))]
    fail_build: Option<crate::StatementMemory>,
}

impl GroupTrace {
    fn groups(&self, groups: Vec<TaskGroup<TiForthTypes>>) -> Vec<TaskGroup<TiForthTypes>> {
        groups.into_iter().map(|group| self.group(group)).collect()
    }

    fn group(&self, group: TaskGroup<TiForthTypes>) -> TaskGroup<TiForthTypes> {
        let (id, stage) = (self.id, self.stage);
        let name: Arc<str> = group.name().into();
        let tasks = group.num_tasks();
        let continued = group.continuation().is_some();
        #[cfg(any(test, feature = "tiforth-count-test"))]
        let fail_build = self
            .fail_build
            .clone()
            .filter(|_| &*name == "hash-join-build-index");
        let started = AtomicBool::new(false);
        let finished = AtomicUsize::new(0);
        let step = group.task().clone();
        let times = self.times.clone();
        let task = {
            let name = name.clone();
            let hint = step.hint();
            Task::with_hint(
                step.name().to_owned(),
                move |ctx, task| {
                    if !started.swap(true, Ordering::AcqRel) {
                        eprintln!("HASHJOIN group id={id} stage={stage:?} name={name}");
                        #[cfg(any(test, feature = "tiforth-count-test"))]
                        if let Some(statement) = &fail_build {
                            tidb_tiforth_statement::host_parity_limit_next_grant(statement);
                        }
                    }
                    let spent = times.as_ref().map(|times| match stage {
                        Stage::Build => &times.build,
                        Stage::Probe => &times.probe,
                    });
                    let result = TaskTimes::timed(spent, task, || step.run(ctx, task));
                    #[cfg(any(test, feature = "tiforth-count-test"))]
                    if let Some((site, bytes)) = fail_build
                        .as_ref()
                        .and_then(tidb_tiforth_statement::host_parity_take_refusal)
                    {
                        eprintln!("HASHJOIN build_refused id={id} site={site} bytes={bytes}");
                    }
                    if !continued
                        && matches!(result, Ok(TaskStatus::Finished))
                        && finished.fetch_add(1, Ordering::AcqRel) + 1 == tasks
                    {
                        eprintln!("HASHJOIN group_done id={id} stage={stage:?} name={name}");
                    }
                    result
                },
                hint,
            )
        };
        let Some(next) = group.continuation().cloned() else {
            return TaskGroup::new(name.to_string(), task, tasks);
        };
        let hint = next.hint();
        let continuation = Continuation::with_hint(
            next.name().to_owned(),
            {
                let name = name.clone();
                move |ctx| {
                    let result = next.run(ctx);
                    if matches!(result, Ok(TaskStatus::Finished)) {
                        eprintln!(
                            "HASHJOIN continued id={id} stage={stage:?} name={}",
                            next.name()
                        );
                        eprintln!("HASHJOIN group_done id={id} stage={stage:?} name={name}");
                    }
                    result
                }
            },
            hint,
        );
        TaskGroup::with_continuation(name.to_string(), task, tasks, continuation)
    }
}

struct TracedBuild {
    join: Arc<HashJoin>,
    trace: GroupTrace,
}

impl SinkOperator<TiForthTypes> for TracedBuild {
    fn name(&self) -> &str {
        SinkOperator::<TiForthTypes>::name(&*self.join)
    }

    fn sink(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        page: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let spent = self.trace.times.as_ref().map(|times| &times.partition);
        TaskTimes::timed(spent, task, || self.join.sink(ctx, task, page))
    }

    fn frontend(&self) -> Vec<TaskGroup<TiForthTypes>> {
        self.trace
            .groups(SinkOperator::<TiForthTypes>::frontend(&*self.join))
    }

    fn backend(&self) -> Option<TaskGroup<TiForthTypes>> {
        SinkOperator::<TiForthTypes>::backend(&*self.join).map(|group| self.trace.group(group))
    }
}

struct TracedProbe {
    probe: HashJoinProbe,
    trace: GroupTrace,
}

impl TracedProbe {
    fn count(&self, output: &Result<OpOutput<Batch>, ArrowError>) {
        if let Ok(
            OpOutput::PipeEven(page)
            | OpOutput::SourcePipeHasMore(page)
            | OpOutput::Finished(Some(page)),
        ) = output
        {
            self.trace
                .handed_on
                .fetch_add(page.len(), Ordering::Relaxed);
        }
    }
}

impl PipeOperator<TiForthTypes> for TracedProbe {
    fn name(&self) -> &str {
        PipeOperator::<TiForthTypes>::name(&self.probe)
    }

    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
        page: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let spent = self.trace.times.as_ref().map(|times| &times.probe);
        let output = TaskTimes::timed(spent, task, || self.probe.pipe(ctx, task, page));
        self.count(&output);
        output
    }

    fn has_drain(&self) -> bool {
        PipeOperator::<TiForthTypes>::has_drain(&self.probe)
    }

    fn drain(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let spent = self.trace.times.as_ref().map(|times| &times.probe);
        let output = TaskTimes::timed(spent, task, || self.probe.drain(ctx, task));
        self.count(&output);
        output
    }

    fn implicit_source(&self) -> Option<SharedSourceOp<TiForthTypes>> {
        PipeOperator::<TiForthTypes>::implicit_source(&self.probe).map(|source| {
            Arc::new(TracedSource {
                source,
                trace: self.trace.clone(),
            }) as SharedSourceOp<TiForthTypes>
        })
    }
}

struct TracedSource {
    source: SharedSourceOp<TiForthTypes>,
    trace: GroupTrace,
}

impl SourceOperator<TiForthTypes> for TracedSource {
    fn name(&self) -> &str {
        self.source.name()
    }

    fn source(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: ThreadId,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let spent = self.trace.times.as_ref().map(|times| &times.probe);
        TaskTimes::timed(spent, task, || self.source.source(ctx, task))
    }

    fn frontend(&self) -> Vec<TaskGroup<TiForthTypes>> {
        self.trace.groups(self.source.frontend())
    }

    fn backend(&self) -> Option<TaskGroup<TiForthTypes>> {
        self.source.backend().map(|group| self.trace.group(group))
    }
}

/// One child of the join, read natively.
struct Reader {
    id: i32,
    pages: SchemaRef,
    native: Source,
    /// The chunks it reads into, a part of the join's memory.
    chunk_tracker: Option<Arc<tidb_memory::Tracker>>,
    max_chunk_size: usize,
    needs_close: bool,
    kept: Option<KeptInput>,
    /// The kept columns of the page it read last.
    host: HostPage,
}

impl Reader {
    /// For the join `join`, whose memory is `tracker`'s.
    fn open(
        &mut self,
        statement: &crate::StatementMemory,
        join: i32,
        tracker: &Arc<tidb_memory::Tracker>,
    ) -> Result<(), ExecError> {
        self.needs_close = true;
        if self.chunk_tracker.is_none() {
            let chunks = statement.operator_tracker(i64::from(join));
            chunks.attach_to(tracker);
            self.chunk_tracker = Some(chunks);
        }
        self.native
            .open_accounted(statement, join, &mut self.chunk_tracker)?;
        eprintln!("HASHJOIN reader_open id={}", self.id);
        Ok(())
    }

    /// The next page; of at most `required` rows, where the join's parent
    /// limits the child's reads (`PlannedJoin::limits_probe`).
    fn read(
        &mut self,
        required: Option<usize>,
        memory: &HostMemory,
        scope: &ReaderScope,
    ) -> Result<Option<Page>, ExecError> {
        if let (Some(rows), Some(input)) = (required, &mut self.native.input) {
            let rows = isize::try_from(rows).unwrap_or(isize::MAX);
            input.chunk.set_required_rows(rows, self.max_chunk_size);
        }
        let kept = self.kept.as_ref();
        let read =
            (self.native).read(&self.pages, memory, &scope.statement, &scope.outlet, kept)?;
        Ok(read.map(|(page, host)| {
            self.host = host;
            page
        }))
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if !std::mem::take(&mut self.needs_close) {
            return Ok(());
        }
        self.native.input.take();
        if let Some(kept) = &self.kept {
            kept.columns.end_lending();
        }
        self.native.reader.close()?;
        eprintln!("HASHJOIN reader_close id={}", self.id);
        Ok(())
    }
}

/// What the join reads on a side.
enum SideInput {
    /// Its child, natively.
    Native(Box<dyn Executor>),
    /// Its segment's members there, which read the lowest one's child.
    Members(InputMembers),
    /// A Sort of its segment there, and the members below that.
    Sorted(Box<SortedSide>),
}

/// A side of the join, for each of its opens.
enum Side {
    Native(Arc<Mutex<Reader>>),
    Members(SideMembers),
    /// Of a MergeJoin in the workers of a Shuffle.
    Sorted(Box<SortedSide>),
}

/// The members of the join's segment on one of its sides.
struct SideMembers {
    /// The top one's plan id.
    id: i32,
    members: InputMembers,
    /// The chunks of the top one's rows the native join takes from the pool
    /// (`side_chunks`), as it does where it reads a child: each one's
    /// capacity, and how many.
    chunks: (usize, usize),
    open: Option<OpenInput>,
    needs_close: bool,
}

impl Side {
    /// The side `input` of a join of `meta`, which reads `child` into
    /// `chunks`, on input edge `edge`.
    fn native(
        input: &JoinInput,
        child: Box<dyn Executor>,
        chunks: ChildChunks,
        meta: &ExecutorMeta,
        boundary: &Arc<Boundary>,
        edge: u32,
        kept: Option<KeptInput>,
    ) -> Self {
        Self::Native(Arc::new(Mutex::new(Reader {
            id: input.id,
            pages: input.pages.clone(),
            native: Source::new(child, chunks, boundary, edge),
            chunk_tracker: None,
            max_chunk_size: meta.max_chunk_size(),
            needs_close: false,
            kept,
            host: HostPage::default(),
        })))
    }

    /// The side `input` over `members`, of whose rows the native join takes
    /// `chunks` ([`chunks_over_members`]).
    fn over(input: &JoinInput, members: InputMembers, chunks: (usize, usize)) -> Self {
        Self::Members(SideMembers {
            id: input.id,
            members,
            chunks,
            open: None,
            needs_close: false,
        })
    }

    /// The run of this open starts: the members charge what their native
    /// executors take at their first Next.
    fn begin(&mut self) {
        match self {
            Self::Members(SideMembers {
                open: Some(open), ..
            }) => open.members.begin_next(InputMeter::uncounted()),
            Self::Sorted(side) => side.begin(),
            Self::Native(_) | Self::Members(_) => {}
        }
    }

    /// The members on it, if any, for this open's run: their pipes, which
    /// hand their rows on as `rows` in pages of `schema`, and their end.
    fn pipes(
        &mut self,
        schema: &SchemaRef,
        statement: &crate::StatementMemory,
        rows: &Arc<SideRows>,
    ) -> Result<Option<SidePipes>, ExecError> {
        let pages = |kept| {
            Arc::new(SidePages {
                kept,
                schema: schema.clone(),
                rows: rows.clone(),
            })
        };
        let members = match self {
            Self::Native(_) => return Ok(None),
            Self::Members(members) => members,
            Self::Sorted(sorted) => {
                let feed = sorted.feed(statement)?;
                return Ok(Some(SidePipes {
                    sort: Some(feed.sort),
                    pipes: feed.pipes,
                    pages: pages(None),
                    failure: feed.failure,
                    meters: Vec::new(),
                }));
            }
        };
        let open = members
            .open
            .as_mut()
            .ok_or_else(|| ExecError::internal("a side of a TiForth join is not open"))?;
        let (widened, kept) = members.members.kept().unzip();
        let pipes = widened.into_iter().chain(open.members.take_pipes());
        Ok(Some(SidePipes {
            sort: None,
            pipes: pipes.collect(),
            pages: pages(kept),
            failure: open.members.failure(),
            meters: open.members.meters().to_vec(),
        }))
    }

    /// What this open's pipeline reads, whose rows count in `rows`.
    fn reader(&self, rows: &Arc<SideRows>) -> Result<SideReader, ExecError> {
        Ok(match self {
            Self::Native(reader) => SideReader::Native(reader.clone(), rows.clone()),
            Self::Members(SideMembers {
                open: Some(open), ..
            }) => SideReader::Members(open.side_read()),
            Self::Sorted(side) => SideReader::Members(side.read()?),
            Self::Members(_) => {
                return Err(ExecError::internal("a side of a TiForth join is not open"))
            }
        })
    }

    /// For the join `join`, whose memory is `tracker`'s; `spill`: a Sort's.
    fn open(
        &mut self,
        statement: &crate::StatementMemory,
        join: i32,
        tracker: &Arc<tidb_memory::Tracker>,
        spill: Option<SortSpill>,
    ) -> Result<(), ExecError> {
        let side = match self {
            Self::Native(reader) => return lock(reader).open(statement, join, tracker),
            Self::Sorted(side) => return side.open(statement, join, spill),
            Self::Members(side) => side,
        };
        side.needs_close = true;
        let (rows, count) = side.chunks;
        let open = side
            .open
            .insert(side.members.open((count, ChunkCap::Rows(rows)))?);
        let chunk = statement.operator_tracker(i64::from(join));
        chunk.attach_to(tracker);
        open.charge_chunk(ChunkCharge::on(&chunk, None));
        eprintln!("HASHJOIN reader_open id={}", side.id);
        Ok(())
    }

    /// Closes it once its run has joined.
    fn close(&mut self) -> Result<(), ExecError> {
        let side = match self {
            Self::Native(reader) => return lock(reader).close(),
            Self::Sorted(side) => return side.close(),
            Self::Members(side) => side,
        };
        side.open = None;
        if !std::mem::take(&mut side.needs_close) {
            return Ok(());
        }
        side.members.close()?;
        eprintln!("HASHJOIN reader_close id={}", side.id);
        Ok(())
    }
}

/// The rows a side hands the join: counted where its child is read or, of
/// the segment's members, where the top one hands them on.
struct SideRows {
    /// The side's plan id.
    id: i32,
    /// The first key's column, whose NULLs the trace counts.
    key: Option<usize>,
    /// The rows this side charges to the join's Next (`SqlHashJoin::next`):
    /// those of its chunks in `charged`.
    charge: Arc<ReadCharge>,
    charged: ChargedRows,
    /// The columns of the side's native executor; 0 where the units of the
    /// native join count rows.
    width: usize,
}

/// The chunks of a side whose rows the native join charges to its Next.
enum ChargedRows {
    All,
    /// The first one (V2's probe side), which is the first page; whether it
    /// was counted.
    FirstPage(AtomicBool),
    /// The first one, of as many rows as a Selection hands up in one: the
    /// rows it still takes.
    FirstChunk(AtomicUsize),
    /// Those read until the join's first Next has returned.
    FirstNext(Arc<ReadCharge>),
    /// None here: the read counts them ([`Source::next_io`]).
    ByRead,
}

impl ChargedRows {
    /// How many of a page's `rows` rows are.
    fn of(&self, rows: usize) -> usize {
        match self {
            Self::All => rows,
            Self::FirstPage(counted) => match counted.swap(true, Ordering::AcqRel) {
                true => 0,
                false => rows,
            },
            Self::FirstChunk(left) => {
                let take = |left: usize| Some(left.saturating_sub(rows));
                let left = left.try_update(Ordering::AcqRel, Ordering::Acquire, take);
                left.unwrap_or_default().min(rows)
            }
            Self::FirstNext(reads) if reads.first_ended() => 0,
            Self::FirstNext(_) => rows,
            Self::ByRead => 0,
        }
    }
}

impl SideRows {
    /// A read of `rows` rows, which are in `page`.
    fn count(&self, rows: usize, page: &RecordBatch) {
        self.charge.add(self.charged.of(rows), self.width);
        let (id, nulls) = (
            self.id,
            self.key.map_or(0, |key| page.column(key).null_count()),
        );
        eprintln!("HASHJOIN reader_page id={id} rows={rows} nulls={nulls}");
    }
}

/// The pipe over the top member of a side: its pages as the pages the join
/// binds over, of the same columns.
struct SidePages {
    kept: Option<KeptSide>,
    schema: SchemaRef,
    rows: Arc<SideRows>,
}

impl PipeOperator<TiForthTypes> for SidePages {
    fn name(&self) -> &str {
        "join side"
    }

    fn pipe(
        &self,
        _: &TaskContext<TiForthTypes>,
        _: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let input = input.ok_or_else(|| ArrowError::host("a join side pipe has no input"))?;
        let input = match &self.kept {
            Some(kept) => kept.page(input)?,
            None => input,
        };
        self.rows.count(input.len(), input.page().whole()?);
        let output = relabelled(&input, &self.schema, "join side")?;
        Ok(OpOutput::PipeEven(output))
    }
}

/// What a side's pipeline reads.
enum SideReader {
    Native(Arc<Mutex<Reader>>, Arc<SideRows>),
    /// Or the Sort's below the join.
    Members(SideRead),
}

impl SideReader {
    /// `Executor::agg_tree_input_empty` of the native executor it reads.
    fn agg_tree_input_empty(&self) -> bool {
        match self {
            Self::Native(reader, _) => lock(reader).native.reader.agg_tree_input_empty(),
            Self::Members(read) => read.agg_tree_input_empty(),
        }
    }
}

/// One side of the join as the run's read service sees it.
struct JoinRead {
    /// The side's plan id.
    id: i32,
    reader: SideReader,
    memory: HostMemory,
    scope: Arc<ReaderScope>,
    // The rows the join's parent asked for last, where they limit a read of
    // this side.
    required: Option<Arc<AtomicUsize>>,
}

impl NativeRead for JoinRead {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        self.read_for(0)
    }

    fn read_for(&mut self, task: usize) -> Result<Option<Page>, ExecError> {
        let required = self
            .required
            .as_ref()
            .map(|rows| rows.load(Ordering::Acquire));
        check(&self.scope.statement)?;
        self.scope.outlet.check_reads()?;
        let page = match &self.reader {
            SideReader::Native(reader, rows) => {
                let page = lock(reader).read(required, &self.memory, &self.scope)?;
                page.inspect(|page| rows.count(page.num_rows(), page))
            }
            SideReader::Members(read) => read.read(task, required)?,
        };
        if page.is_none() {
            eprintln!("HASHJOIN reader_eof id={}", self.id);
        }
        Ok(page)
    }

    fn host(&mut self) -> HostPage {
        match &self.reader {
            SideReader::Native(reader, _) => std::mem::take(&mut lock(reader).host),
            SideReader::Members(read) => read.host(),
        }
    }
}

/// The warnings of the probe side of a join that an empty build settles
/// (`PlannedJoin::settled_by_empty_build`), which its executors give to `held`: the
/// statement's from the moment the build is known to hold a row, and nobody's
/// before.
pub(in crate::driver::physical_builder) struct ProbeWarnings {
    held: crate::StmtContext,
    statement: crate::StmtContext,
    counted: AtomicBool,
}

impl ProbeWarnings {
    /// Of an execution of `statement`; the probe child is built with
    /// [`Self::context`].
    pub(in crate::driver::physical_builder) fn new(statement: &crate::StmtContext) -> Arc<Self> {
        Arc::new(Self {
            held: statement.with_held_warnings(),
            statement: statement.clone(),
            counted: AtomicBool::new(false),
        })
    }

    pub(in crate::driver::physical_builder) fn context(&self) -> &crate::StmtContext {
        &self.held
    }

    /// A new open, whose build is not known yet.
    fn hold(&self) {
        self.counted.store(false, Ordering::Release);
        self.held.drop_held_warnings();
    }

    /// The build holds a row.
    fn count(&self) {
        self.counted.store(true, Ordering::Release);
        self.publish();
    }

    /// Gives the statement what the probe side warned of since.
    fn publish(&self) {
        if self.counted.load(Ordering::Acquire) {
            self.statement.count_held_warnings(&self.held);
        }
    }
}

/// The probe side. Its first page is read while the build runs, as Go's
/// fetcher reads its first chunk (`fetchProbeSideChunks`), and handed on once
/// the build is done; no member of the segment on this side runs before.
/// Where the build settles the result (`PlannedJoin::settled_by_empty_build`)
/// only its RU count, no row, warning or error of it, and no other page is
/// read.
struct ProbeRead {
    read: JoinRead,
    // The first page's read has started, and its result until the probe
    // takes it.
    started: bool,
    first: Option<Result<Option<Page>, ExecError>>,
    published: Arc<AtomicBool>,
    // Of a join that an empty build settles: whether this one did, known
    // once the build is published.
    settled: Option<Arc<AtomicBool>>,
    warnings: Option<Arc<ProbeWarnings>>,
}

impl ProbeRead {
    /// Reads the first page beside the build.
    fn read_first(&mut self) {
        if std::mem::replace(&mut self.started, true) {
            return;
        }
        let read = tidb_driver_error::panic_recovery::recover_worker_panic(|| self.read.read());
        self.first = Some(match read {
            // The run's, whatever the build holds.
            Err(error) if self.settled.is_none() => {
                let scope = &self.read.scope;
                let error = check(&scope.statement).err().unwrap_or(error);
                scope.outlet.fail_producer(&scope.statement, error);
                Ok(None)
            }
            read => read,
        });
    }
}

impl NativeRead for ProbeRead {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        self.read_for(0)
    }

    fn read_for(&mut self, task: usize) -> Result<Option<Page>, ExecError> {
        if !self.published.load(Ordering::Acquire) {
            return Err(ExecError::internal("HashJoin probed before publication"));
        }
        if let Some(settled) = &self.settled {
            if settled.load(Ordering::Acquire) {
                // Go's fetcher takes its first chunk whatever the build
                // holds: a build that ends before that read does not save it.
                self.read_first();
                if self.first.take().is_some() {
                    check(&self.read.scope.statement)?;
                }
                eprintln!("HASHJOIN probe_skipped id={} build_rows=0", self.read.id);
                return Ok(None);
            }
        }
        self.started = true;
        let page = match self.first.take() {
            Some(first) => first,
            None => self.read.read_for(task),
        };
        if let Some(warnings) = &self.warnings {
            warnings.publish();
        }
        page
    }

    fn host(&mut self) -> HostPage {
        self.read.host()
    }
}

/// A join side's chunks of its reader's rows (`ChildChunks`), as the native
/// join takes them. The probe side's are never from the pool (Go
/// `hash_join_base.go` `initializeForProbeBase`, `exec.NewFirstChunk`; V1
/// `JoinExec::build_table`'s `probe.new_first_chunk()`, V2
/// `HashJoinV2Executor::prepare` and `ProbeStage`'s `new_first_chunk`).
/// The build side's are from the pool: the native V1 build takes one for
/// every fetch at growing capacities (`JoinExec::build_table`, Go
/// `fetchBuildSideRows`); the native V2 build takes its `concurrency + 2`
/// recycled chunks once as its build starts (`build_worker.rs`
/// `split_build_chunks`), where Go takes one for every fetch. A MergeJoin's
/// two sides each take one from the pool (Go `MergeJoinTable.init`'s
/// `exec.TryNewCacheChunk`, `next_merged`'s `new_chunk`).
pub(super) fn side_chunks(
    build: bool,
    algorithm: Algorithm,
    build_tasks: usize,
    meta: &ExecutorMeta,
) -> ChildChunks {
    match (algorithm, build) {
        (Algorithm::Merge { .. }, _) => ChildChunks::at_open(ChildChunk::Pooled),
        (Algorithm::Hash { .. }, false) | (Algorithm::Lookup, _) => {
            ChildChunks::at_open(ChildChunk::First)
        }
        (Algorithm::Hash { v2: false }, true) => ChildChunks::per_read_growing(meta),
        (Algorithm::Hash { v2: true }, true) => ChildChunks::at_open(ChildChunk::Pooled).holding(
            meta,
            std::iter::repeat(ChunkCap::Child).take(build_tasks + 1),
        ),
    }
}

/// [`side_chunks`] where the join's segment has members on the side, whose
/// top one hands up chunks of `init_cap` rows at first: the capacity and the
/// number of those the native join takes from the pool.
fn chunks_over_members(
    build: bool,
    algorithm: Algorithm,
    build_tasks: usize,
    init_cap: usize,
) -> (usize, usize) {
    match (algorithm, build) {
        (Algorithm::Hash { .. }, false) | (Algorithm::Lookup, _) => (0, 0),
        (Algorithm::Hash { v2: false }, true) | (Algorithm::Merge { .. }, _) => (init_cap, 1),
        (Algorithm::Hash { v2: true }, true) => (init_cap, build_tasks + 2),
    }
}

/// The conditions of the plan's outer side, compiled for this executor.
struct SideFilter {
    plan: Arc<selection_pipe::SelectionPlan>,
    /// Every row goes on, with a flag column (`JoinInput::filter`).
    flags: bool,
    pages: SchemaRef,
}

impl SideFilter {
    fn of(input: &JoinInput) -> Result<Option<Self>, String> {
        Ok(input.filter()?.map(|(plan, flags)| Self {
            plan,
            flags,
            pages: input.pages.clone(),
        }))
    }

    fn pipe(
        &self,
        memory: &HostMemory,
        tasks: usize,
        config: &ExpressionConfig,
    ) -> Result<Arc<selection_pipe::SelectionPipe>, ProgramError> {
        let pipe =
            selection_pipe::SelectionPipe::from_bound(self.plan.clone(), memory.clone(), tasks)
                .with_config(config.clone())?;
        Ok(Arc::new(if self.flags {
            pipe.with_flag_column(&self.pages)
        } else {
            pipe
        }))
    }
}

/// What the join's conditions read besides its rows, for this execution.
struct ConditionInputs {
    parameters: Vec<Scalar<'static>>,
    /// The outer row's cells, read at each open.
    correlated: Option<tiforth_binding::CorrelatedCells>,
    context: Arc<StatementContext>,
    stmt: crate::StmtContext,
}

/// The statement error a condition reported, which ends the run.
type SqlErrorSlot = Arc<Mutex<Option<tidb_terror::MysqlError>>>;

impl ConditionInputs {
    /// Of `planned` for an execution of `ctx`'s statement, their values from
    /// `lists`, the expression lists they were bound from.
    fn of(
        planned: &PlannedJoin,
        lists: &[&[Expression]],
        ctx: &crate::StmtContext,
    ) -> Result<Self, ExecError> {
        let statement = ctx.statement_memory();
        let slots = &planned.slots;
        let no_cell = || diagnostic(&statement, "a correlated column has no cell in its plan");
        let correlated = slots.correlated.as_ref().map(|slots| {
            let cells = slots.resolve(lists.iter().copied().flatten());
            cells.ok_or_else(no_cell)
        });
        Ok(Self {
            parameters: slots
                .parameters
                .values(lists)
                .map_err(|error| diagnostic(&statement, error))?,
            correlated: correlated.transpose()?,
            context: statement_context(ctx)?,
            stmt: ctx.clone(),
        })
    }

    /// The configuration of one open. A warning goes to the statement as its
    /// row is evaluated; the first error is kept in `failed`.
    fn config(&self, failed: &SqlErrorSlot) -> Result<ExpressionConfig, ExecError> {
        let correlated = self
            .correlated
            .as_ref()
            .map_or_else(|| Ok(Vec::new()), |cells| cells.snapshot())
            .map_err(|error| diagnostic(&self.stmt.statement_memory(), error))?;
        let (stmt, failed) = (self.stmt.clone(), failed.clone());
        let report = move |_: usize, level, condition: RenderedCondition<'_>| {
            let error = mysql_condition(condition).ok_or(KernelError::TypeMismatch)?;
            match level {
                // Of a run in order, its task's (`InputOrderedPipe`).
                ConditionLevel::Warning => {
                    if let Some(error) = host_run::keep_task_warning(error) {
                        stmt.append_mysql_error(tidb_context::WarningLevel::Warning, &error);
                    }
                }
                ConditionLevel::Error => {
                    if let Some(error) = host_run::keep_task_error(error) {
                        lock(&failed).get_or_insert(error);
                    }
                }
            }
            Ok(())
        };
        let config = ExpressionConfig::default()
            .bindings(self.parameters.clone(), correlated)
            .context(self.context.clone());
        Ok(reporting(config, &self.stmt, report))
    }
}

/// A join of a segment as it is lowered: its node, its binding, the
/// segment's members on each side, the top one first, the built native input
/// of each side, and the warnings the probe side's was built with, if any.
pub(in crate::driver::physical_builder) struct LoweredJoin<'a> {
    pub(in crate::driver::physical_builder) plan: &'a PhysicalPlan,
    pub(in crate::driver::physical_builder) join: JoinNode<'a>,
    pub(in crate::driver::physical_builder) planned: &'a PlannedJoin,
    pub(in crate::driver::physical_builder) sides: [Vec<FragmentMember<'a>>; 2],
    /// The Sorts over them, of a MergeJoin in the workers of a Shuffle.
    pub(in crate::driver::physical_builder) sorts: [Option<SegmentStage<'a>>; 2],
    pub(in crate::driver::physical_builder) inputs: [Box<dyn Executor>; 2],
    pub(in crate::driver::physical_builder) warnings: Option<Arc<ProbeWarnings>>,
    /// Of the native join.
    pub(in crate::driver::physical_builder) meta: ExecutorMeta,
    /// The host takes its rows, so its inputs may keep columns
    /// (`PlannedJoin::kept`).
    pub(in crate::driver::physical_builder) keeps: bool,
    /// Its outputs as a Projection above it hands them on, which has no pipe of its
    /// own then ([`Self::hand_on`]).
    pub(in crate::driver::physical_builder) order: Option<Vec<usize>>,
}

impl<'a> LoweredJoin<'a> {
    /// The members on its sides.
    pub(in crate::driver::physical_builder) fn side_plans(&self) -> Vec<&'a PhysicalPlan> {
        let mut plans = Vec::new();
        for (sort, members) in self.sorts.iter().zip(&self.sides) {
            plans.extend(sort.iter().map(|sort| sort.plan));
            plans.extend(members.iter().map(|(plan, _)| *plan));
        }
        plans
    }

    fn surroundings<'b>(&self, order: Option<&'b [usize]>) -> Surroundings<'b> {
        let selects = |side: usize| self.sorts[side].is_none() && only_selects(&self.sides[side]);
        Surroundings {
            order,
            selects: [0, 1].map(selects),
        }
    }

    /// The host takes the rows of the join, or of `above`, a Projection of its
    /// columns alone whose work the writer of the rows does with them, if inputs
    /// of the join then keep columns: they may.
    fn hand_on(&mut self, above: &[FragmentMember<'_>]) -> Result<(), DriverError> {
        self.keeps = above.is_empty();
        let [(PhysicalPlan::Projection(projection), _)] = above else {
            return Ok(());
        };
        let child = &plan_schema(self.plan)?;
        let column = |expression: &Expression| match resolve_expression(expression.clone(), child) {
            Ok(Expression::Column(column)) => usize::try_from(column.index).ok(),
            _ => None,
        };
        let order: Option<Vec<usize>> = projection.exprs.iter().map(column).collect();
        let around = self.surroundings(order.as_deref());
        // The simplest connection keeps no columns: the Projection is a pipe then.
        if order.is_some() && !super::simple::on() && self.planned.kept(around).is_some() {
            (self.keeps, self.order) = (true, order);
        }
        Ok(())
    }

    /// Go meters the join it builds: V2's region when the native join here
    /// would be V2 (#refine:#49 B2 PR4).
    fn region(&self) -> Option<&'static str> {
        self.planned
            .v2()
            .then_some("*join.HashJoinV2Exec.Next")
            .or_else(|| go_executor_next_region(self.plan))
    }

    /// The join for a run of `scoped`, the execution's statement with the
    /// scope of its readers' requests; its conversions count in `boundary`.
    /// With `route`, which reports the runtime stats of its sides' members.
    fn build(
        self,
        scoped: &crate::StmtContext,
        state: &BuildState,
        boundary: &Arc<Boundary>,
        mut route: RouteStats,
    ) -> Result<(SegmentJoin, RouteStats), DriverError> {
        let id = self.plan.id();
        let around = self.surroundings(self.order.as_deref());
        let lists = self.join.condition_lists();
        let mut side = |side: usize, mut child: Box<dyn Executor>| {
            let members = &self.sides[side];
            if members.is_empty() {
                return Ok(SideInput::Native(child));
            }
            scope_reads(&mut child, scoped);
            let tasks = self.planned.side_tasks(side);
            let taken = std::mem::take(&mut route);
            if let Some(sort) = &self.sorts[side] {
                let (join, edge) = (self.plan, side as u32);
                let pages = &self.planned.inputs[side].pages;
                let (sorted, with_sort) = SortedSide::lower(
                    join, sort, members, child, edge, pages, scoped, state, boundary, taken,
                )?;
                route = with_sort;
                return Ok(SideInput::Sorted(Box::new(sorted)));
            }
            let (members, with_members) =
                InputMembers::lower(members, child, tasks, scoped, state, boundary, taken)?;
            route = with_members;
            Ok::<_, DriverError>(SideInput::Members(members.on_edge(side as u32)))
        };
        let [left, right] = self.inputs;
        let inputs = [side(0, left)?, side(1, right)?];
        let mut join = SegmentJoin::new(
            id,
            self.planned,
            &lists,
            inputs,
            &self.meta,
            scoped,
            boundary,
            self.keeps.then_some(around),
        )?;
        join.warnings = self.warnings;
        let reported = self.planned.v2() && !state.untraced;
        let stats = state.executor_runtime_stats_source.clone();
        join.stats = stats
            .filter(|_| reported)
            .zip(self.join.hash_join())
            .map(|(source, join)| JoinStats {
                source,
                plan_id: id,
                ga: is_ga_for_hash_join_v2(join),
            });
        Ok((join, route))
    }
}

/// A plain TableReader's requests stop with the run of `scoped` that reads
/// it. A host that wraps one keeps its own.
fn scope_reads(input: &mut Box<dyn Executor>, scoped: &crate::StmtContext) {
    let scopes = input
        .union_scan_reader()
        .and_then(|reader| reader.downcast_mut::<crate::table_reader::TableReaderExecutor>())
        .is_some_and(|reader| reader.supports_tiforth_input());
    if scopes {
        native_reader(input)
            .scope_tiforth_push_reads(scoped, |client| Arc::new(ScopedClient(client)));
    }
}

/// What a segment over several native inputs starts with, as it is lowered.
pub(in crate::driver::physical_builder) enum LoweredStart<'a> {
    Join(LoweredJoin<'a>),
    Lookup(Box<LoweredLookup<'a>>),
    Union(LoweredUnion<'a>),
}

impl<'a> LoweredStart<'a> {
    fn plan(&self) -> &'a PhysicalPlan {
        match self {
            Self::Join(join) => join.plan,
            Self::Lookup(join) => join.plan,
            Self::Union(union) => union.plan,
        }
    }

    /// Its node, and those of the segment's members below it.
    pub(in crate::driver::physical_builder) fn plans(&self) -> Vec<&'a PhysicalPlan> {
        let below = match self {
            Self::Join(join) => join.side_plans(),
            Self::Lookup(join) => join.members.iter().map(|(plan, _)| *plan).collect(),
            Self::Union(union) => union.branch_plans(),
        };
        std::iter::once(self.plan()).chain(below).collect()
    }

    fn region(&self) -> Option<&'static str> {
        match self {
            Self::Join(join) => join.region(),
            Self::Lookup(join) => go_executor_next_region(join.plan),
            Self::Union(union) => go_executor_next_region(union.plan),
        }
    }

    /// It, for a segment whose lowest stage takes its rows.
    fn below_stage(mut self) -> Self {
        if let Self::Lookup(join) = &mut self {
            join.below_stage = true;
        }
        self
    }

    /// The most tasks that take its rows.
    fn tasks(&self) -> NonZeroUsize {
        match self {
            Self::Join(join) => join.planned.tasks.tasks,
            Self::Lookup(join) => join.tasks(),
            Self::Union(union) => union.tasks,
        }
    }

    /// Of the native executor.
    fn meta(&self) -> &ExecutorMeta {
        match self {
            Self::Join(join) => &join.meta,
            Self::Lookup(join) => &join.meta,
            Self::Union(union) => &union.meta,
        }
    }

    /// Whether the one member above it has no pipe ([`LoweredJoin::hand_on`]).
    fn is_projected(&self) -> bool {
        matches!(self, Self::Join(join) if join.order.is_some())
    }

    /// [`PlannedJoin::host_output`]; a UnionAll always has a member above it.
    fn host_output(&self) -> (SchemaRef, Vec<bool>) {
        match self {
            Self::Join(join) => match &join.order {
                Some(order) => join.planned.host_output_of(order),
                None => join.planned.host_output(),
            },
            Self::Lookup(join) => join.planned.host_output(),
            Self::Union(union) => {
                let columns = union.pages.fields().len();
                (union.pages.clone(), vec![false; columns])
            }
        }
    }

    /// [`LoweredJoin::build`].
    fn build(
        self,
        scoped: &crate::StmtContext,
        state: &BuildState,
        boundary: &Arc<Boundary>,
        route: RouteStats,
    ) -> Result<(SegmentStart, RouteStats), DriverError> {
        Ok(match self {
            Self::Join(join) => {
                let (join, route) = join.build(scoped, state, boundary, route)?;
                (join.into(), route)
            }
            Self::Lookup(join) => {
                let (join, route) = join.build(scoped, state, boundary, route)?;
                (SegmentStart::Lookup(Box::new(join)), route)
            }
            Self::Union(union) => {
                let (union, route) = union.build(scoped, state, boundary, route)?;
                (SegmentStart::Union(union), route)
            }
        })
    }
}

/// The executor of a segment that starts with `join`, with the members on
/// its sides, and the members `above` it, the top one first, for an execution
/// of `ctx`'s statement. `chain_cut`: why the segment did not chain onto the
/// one below, for its receipt. An Apply opens it again for each outer row
/// (`reopen`). Records its route receipt.
pub(in crate::driver::physical_builder) fn lower(
    join: LoweredStart<'_>,
    above: &[FragmentMember<'_>],
    chain_cut: Option<&'static str>,
    reopen: bool,
    ctx: &crate::StmtContext,
    state: &mut BuildState,
) -> Result<Box<dyn Executor>, DriverError> {
    let mut join = join;
    if let LoweredStart::Join(join) = &mut join {
        join.hand_on(above)?;
    }
    if let LoweredStart::Lookup(join) = &mut join {
        let mut above = above.iter().map(|(plan, _)| *plan);
        join.taken_as_asked = above.all(|plan| {
            use PhysicalPlan::{Limit, MaxOneRow, Projection};
            matches!(plan, Projection(_) | Limit(_) | MaxOneRow(_))
        });
    }
    let (plan, region, output) = (join.plan(), join.region(), join.host_output());
    let below = join.plans();
    let root = above.first().map_or(plan, |(root, _)| *root);
    let boundary = Arc::<Boundary>::default();
    let mut route = RouteStats::default();
    let (mut meta, mut members, mut projected) = (join.meta().clone(), None, None);
    if !above.is_empty() {
        let (tasks, meta_below) = (join.tasks(), meta.clone());
        let (member, with_join) =
            JoinMember::lower(plan, meta_below, tasks, region, ctx, state, route);
        if join.is_projected() {
            meta = self::meta(ctx, root, plan_schema(root)?);
            let workers = native_projection_workers(root, meta.max_chunk_size(), ctx, state);
            route = with_join.projection_concurrency(state, root.id(), workers);
            projected = Some(Projected {
                join: member,
                rows: None,
                _memory: ctx
                    .statement_memory()
                    .operator_tracker(i64::from(root.id())),
            });
        } else {
            let (above, with_members) =
                ResultMembers::over_join(above, member, ctx, state, &boundary, with_join)?;
            meta = above.meta().clone();
            members = Some(above);
            route = with_members;
        }
    }
    let scoped = match &join {
        LoweredStart::Lookup(join) => join.scoped(),
        LoweredStart::Join(_) | LoweredStart::Union(_) => None,
    };
    let scoped = scoped.unwrap_or_else(|| ctx.clone().with_coprocessor_worker_scope());
    let (join, route) = join.build(&scoped, state, &boundary, route)?;
    let mut executor = SqlHashJoin::new(join, members, output, meta, reopen, &boundary);
    executor.projected = projected;
    let executor = route
        .boundary(state, &ctx.statement_memory(), root.id(), &boundary)
        .wrap(Box::new(executor));
    let folded: Vec<&PhysicalPlan> = above
        .iter()
        .map(|(plan, _)| *plan)
        .chain(below)
        .skip(1)
        .collect();
    state.decisions.delegated(root, &folded);
    if let Some(cause) = chain_cut {
        state.decisions.segment_cut(root, cause);
    }
    let region = if above.is_empty() {
        region
    } else {
        go_executor_next_region(root)
    };
    Ok(state.meter_as(root, executor, ctx.statement_memory(), region))
}

/// What a segment over several native inputs starts with, lowered for one
/// execution.
enum SegmentStart {
    Join(SegmentJoin),
    Lookup(Box<SegmentLookup>),
    Union(SegmentUnion),
}

impl From<SegmentJoin> for SegmentStart {
    fn from(join: SegmentJoin) -> Self {
        Self::Join(join)
    }
}

impl SegmentStart {
    fn statement(&self) -> &crate::StatementMemory {
        match self {
            Self::Join(join) => &join.statement,
            Self::Lookup(join) => &join.statement,
            Self::Union(union) => &union.statement,
        }
    }

    /// The most tasks that take its rows.
    fn tasks(&self) -> usize {
        match self {
            Self::Join(join) => join.tasks.tasks.get(),
            Self::Lookup(join) => join.tasks.get(),
            Self::Union(union) => union.tasks.get(),
        }
    }

    /// Whether its run starts on demand ([`RunOptions::on_demand`]): a
    /// MergeJoin's and an Apply's, as Go's run in their caller's Next but for the
    /// workers of a parallel Apply, and that of an IndexJoin, which goes on
    /// ahead where its outer side has more than a batch. Go's HashJoins and its
    /// UnionExec have workers: a HashJoin goes on ahead once several tasks work.
    fn on_demand(&self) -> bool {
        match self {
            // In a Shuffle's workers it is not in its caller's Next.
            Self::Join(join) => {
                (matches!(join.template, JoinTemplate::Merge(_)) && !join.is_sorted())
                    || self.probe_start() == Some(ProbeStart::One)
            }
            Self::Lookup(_) => true,
            Self::Union(_) => false,
        }
    }

    /// The tasks that a HashJoin of several starts its probe with, where the host
    /// takes its rows. Below a HashAgg all work: its tasks spill in rounds that
    /// each of them takes part in.
    fn probe_start(&self) -> Option<ProbeStart> {
        match self {
            Self::Join(join) if matches!(join.template, JoinTemplate::Hash(_)) => {
                let several = join.tasks.tasks.get() > 1;
                ProbeStart::of(join.kept.is_some()).filter(|_| several)
            }
            _ => None,
        }
    }

    /// The lookup join whose run is one task over one native input, which the
    /// thread in Next runs and reads ([`SerialRun`]).
    fn serial(&mut self) -> Option<&mut SegmentLookup> {
        match self {
            Self::Lookup(join) if join.is_serial() => Some(join),
            Self::Join(_) | Self::Lookup(_) | Self::Union(_) => None,
        }
    }

    /// The I/O lanes its reads take at once.
    fn read_lanes(&self) -> usize {
        match self {
            Self::Join(_) => 2,
            // One reads the outer side.
            Self::Lookup(_) => 1,
            Self::Union(union) => union.read_lanes(),
        }
    }

    /// For the runs of a segment that opens again: a join's reads share one
    /// lane, but for those of sides that are sorted at once.
    fn reopened(&self) -> ReopenRounds {
        match self {
            Self::Join(join) if join.is_sorted() => ReopenRounds::with_lanes(self.read_lanes()),
            Self::Join(_) | Self::Lookup(_) => ReopenRounds::default(),
            Self::Union(union) => ReopenRounds::with_lanes(union.read_lanes()),
        }
    }

    /// The rows the last Next asked for.
    fn required(&self) -> &Arc<AtomicUsize> {
        match self {
            Self::Join(join) => &join.required,
            Self::Lookup(join) => &join.required,
            Self::Union(union) => &union.required,
        }
    }

    /// Its parent took `rows` rows with a Next.
    fn taken(&self, rows: usize) {
        if let Self::Lookup(join) = self {
            join.taken(rows);
        }
    }

    /// The rows it read and its next `Next` charges as its input.
    fn read_charge(&self) -> &Arc<ReadCharge> {
        match self {
            Self::Join(join) => &join.read_charge,
            Self::Lookup(join) => &join.read_charge,
            Self::Union(union) => &union.read_charge,
        }
    }

    fn open(&mut self) -> Result<(), ExecError> {
        match self {
            Self::Join(join) => join.open(),
            Self::Lookup(join) => join.open(),
            Self::Union(union) => union.open(),
        }
    }

    fn begin(&mut self) {
        match self {
            Self::Join(join) => join.begin(),
            Self::Lookup(join) => join.begin(),
            Self::Union(union) => union.begin(),
        }
    }

    fn feed(&mut self, host: &RunHost) -> Result<StartFeed, ExecError> {
        Ok(match self {
            Self::Join(join) => StartFeed::Join(join.feed(host)?),
            Self::Lookup(join) => StartFeed::Lookup(Box::new(join.feed(host.reader_scope())?)),
            Self::Union(union) => StartFeed::Union(union.feed(host)?),
        })
    }

    fn close(&mut self) -> Result<(), ExecError> {
        match self {
            Self::Join(join) => join.close(),
            Self::Lookup(join) => join.close(),
            Self::Union(union) => union.close(),
        }
    }
}

/// One open of a [`SegmentStart`] as its run takes it.
enum StartFeed {
    Join(JoinFeed),
    Lookup(Box<LookupFeed>),
    Union(UnionFeed),
}

impl StartFeed {
    fn memory(&self) -> &HostMemory {
        match self {
            Self::Join(feed) => &feed.sides.memory,
            Self::Lookup(feed) => &feed.outer.memory,
            Self::Union(feed) => &feed.memory,
        }
    }

    /// Where the members on its sides and its conditions report the error
    /// that ends the run ([`JoinSides::failures`]).
    fn failures(&self) -> &[MemberFailure] {
        match self {
            Self::Join(feed) => &feed.sides.failures,
            Self::Lookup(feed) => &feed.outer.failures,
            Self::Union(feed) => &feed.failures,
        }
    }

    /// Starts it ([`JoinFeed::build`]).
    async fn build(
        self,
        host: &RunHost,
        context: &Arc<TaskContext<TiForthTypes>>,
    ) -> Result<JoinProbe, ArrowError> {
        match self {
            Self::Join(feed) => feed.build(host, context).await,
            Self::Lookup(feed) => feed.build(host).await,
            Self::Union(feed) => Ok(feed.build(host)),
        }
    }
}

/// The join, or the UnionAll, of a segment whose lowest stage takes its rows.
pub(in crate::driver::physical_builder) struct JoinBelow {
    join: SegmentStart,
    member: JoinMember,
}

/// One opening of it, for the producer of the aggregate's run.
pub(in crate::driver::physical_builder) struct OpenJoin {
    feed: StartFeed,
    pages: Arc<JoinPages>,
    /// Where the members above it, below the lowest aggregate, fail.
    pub(in crate::driver::physical_builder) above: Option<MemberFailure>,
}

/// #refine:#390: one opening of a join, for a run by the simplest connection.
pub(in crate::driver::physical_builder) struct SimpleJoin {
    /// From the lowest up; the last is its own.
    pub(in crate::driver::physical_builder) joins: Vec<super::simple::Joined>,
    pub(in crate::driver::physical_builder) probe: super::simple::Side,
    pub(in crate::driver::physical_builder) failures: Vec<MemberFailure>,
    memory: HostMemory,
    pub(in crate::driver::physical_builder) accounts: Vec<Arc<super::simple::Account>>,
}

impl JoinBelow {
    /// #refine:#390: as [`Self::open`] and [`Self::feed`], with its last pipe.
    pub(in crate::driver::physical_builder) fn simple(
        &mut self,
        pages: SchemaRef,
        above: Option<Arc<MemberMeter>>,
    ) -> Result<(SimpleJoin, SharedPipeOp<TiForthTypes>), ExecError> {
        let SegmentStart::Join(join) = &mut self.join else {
            return Err(ExecError::internal("the simple run is for a HashJoin"));
        };
        let open = join.simple()?;
        let reads = join.read_charge.clone();
        Ok((open, self.member.open(pages, above, None, reads, None)))
    }

    /// `join` for a run of `scoped`, as [`LoweredJoin::build`]; with `route`,
    /// which reports its runtime stats.
    pub(in crate::driver::physical_builder) fn lower(
        join: LoweredStart<'_>,
        scoped: &crate::StmtContext,
        state: &BuildState,
        boundary: &Arc<Boundary>,
        route: RouteStats,
    ) -> Result<(Self, RouteStats), DriverError> {
        let join = join.below_stage();
        let (tasks, meta) = (join.tasks(), join.meta().clone());
        let (plan, region) = (join.plan(), join.region());
        let (member, route) = JoinMember::lower(plan, meta, tasks, region, scoped, state, route);
        let (join, route) = join.build(scoped, state, boundary, route)?;
        Ok((Self { join, member }, route))
    }

    pub(in crate::driver::physical_builder) fn member(&self) -> &JoinMember {
        &self.member
    }

    /// As a trace names it.
    pub(in crate::driver::physical_builder) fn ids(&self) -> String {
        match &self.join {
            SegmentStart::Join(join) => format!("join={}", join.id),
            SegmentStart::Lookup(join) => format!("join={}", join.id),
            SegmentStart::Union(union) => format!("union={}", union.id),
        }
    }

    /// The I/O lanes its reads take at once.
    pub(in crate::driver::physical_builder) fn read_lanes(&self) -> usize {
        self.join.read_lanes()
    }

    /// The runs of its segment, where that opens again.
    pub(in crate::driver::physical_builder) fn reopened(&self) -> ReopenRounds {
        self.join.reopened()
    }

    /// Opens the join's children ([`SegmentJoin::open`]).
    pub(in crate::driver::physical_builder) fn open(&mut self) -> Result<(), ExecError> {
        self.join
            .required()
            .store(self.member.full_chunk(), Ordering::Release);
        self.join.open()
    }

    /// What `host`'s run takes of this opening, which hands its rows on as
    /// `pages` to the member whose meter `above` is, or to the aggregate.
    pub(in crate::driver::physical_builder) fn feed(
        &mut self,
        host: &RunHost,
        pages: SchemaRef,
        above: Option<Arc<MemberMeter>>,
    ) -> Result<OpenJoin, ExecError> {
        // An aggregate takes its input in any order. Its run starts here.
        let feed = self.join.feed(host)?;
        self.join.begin();
        let reads = self.join.read_charge().clone();
        let pages = self.member.open(pages, above, None, reads, None);
        Ok(OpenJoin {
            feed,
            pages,
            above: None,
        })
    }

    /// Closes it once the run has joined ([`SegmentJoin::close`]).
    pub(in crate::driver::physical_builder) fn close(&mut self) -> Result<(), ExecError> {
        self.join.close()
    }
}

impl OpenJoin {
    /// The last pipe of the join.
    pub(in crate::driver::physical_builder) fn pages(&self) -> &Arc<JoinPages> {
        &self.pages
    }

    /// Where the members on its sides and its conditions report the error
    /// that ends the run ([`JoinSides::failures`]).
    pub(in crate::driver::physical_builder) fn failures(&self) -> Vec<MemberFailure> {
        self.feed.failures().to_vec()
    }

    /// Starts the join ([`JoinFeed::build`]).
    pub(in crate::driver::physical_builder) async fn build(
        self,
        host: &RunHost,
        context: &Arc<TaskContext<TiForthTypes>>,
    ) -> Result<JoinProbe, ArrowError> {
        let mut probe = self.feed.build(host, context).await?;
        probe.pipes.push(self.pages);
        Ok(probe)
    }
}

impl SegmentJoin {
    /// The join `id` over `inputs`, its conditions' values from `lists`, the
    /// expression lists they were bound from, in place of the native join of
    /// `meta`, for a run of `scoped`, the execution's statement with the scope
    /// of its readers' requests; its conversions count in `boundary`. `keeps`: what
    /// stands around it, if its inputs may keep columns.
    fn new(
        id: i32,
        planned: &PlannedJoin,
        lists: &[&[Expression]],
        inputs: [SideInput; 2],
        meta: &ExecutorMeta,
        scoped: &crate::StmtContext,
        boundary: &Arc<Boundary>,
        keeps: Option<Surroundings<'_>>,
    ) -> Result<Self, DriverError> {
        let statement = scoped.statement_memory();
        let failed = |error: String| diagnostic(&statement, error);
        for (input, child) in planned.inputs.iter().zip(&inputs) {
            let reads = match child {
                SideInput::Native(child) => !input.members && input.reads(child.as_ref()),
                SideInput::Members(_) | SideInput::Sorted(_) => input.members,
            };
            if !reads {
                return Err(ExecError::internal("TiForth HashJoin input schema mismatch").into());
            }
        }
        let output_rows = NonZeroUsize::new(meta.max_chunk_size()).expect("nonempty host chunks");
        let keeps = keeps.filter(|_| !super::simple::on());
        let kept = keeps.and_then(|around| planned.kept(around));
        #[cfg(test)]
        KEEPING.set(KEEPING.get() + usize::from(kept.is_some()));
        // The chunks that stay are a part of the join's memory.
        let tracker = (kept.is_some()).then(|| statement.operator_tracker(i64::from(id)));
        let mut kept_inputs = [None, None];
        if let (Some(kept), Some(tracker)) = (&kept, &tracker) {
            for (side, input) in inputs.iter().enumerate() {
                let types = match input {
                    SideInput::Native(child) => child.ret_field_types().to_vec(),
                    SideInput::Members(members) => members.input_types(),
                    SideInput::Sorted(_) => {
                        return Err(ExecError::internal("a Sort keeps no chunk").into())
                    }
                };
                kept_inputs[side] = planned
                    .keep_input(kept, side, &types, &statement, tracker)
                    .map_err(|error| failed(error.to_string()))?;
            }
        }
        let columns = kept_inputs.each_ref().map(|input| {
            let columns = input.as_ref().map(|input| input.columns.clone());
            columns.map(|columns| columns as Arc<dyn HostColumns>)
        });
        let template = planned
            .template(
                output_rows,
                statement.tmp_storage_on_oom(),
                kept.as_ref().map(|kept| (kept, columns)),
            )
            .map_err(failed)?;
        let [left_filter, right_filter] = planned.inputs.each_ref().map(SideFilter::of);
        let conditions = ConditionInputs::of(planned, lists, scoped)?;
        let (tasks, build) = (planned.tasks, planned.build_index());
        let [left, right] = inputs;
        // Each side's chunks of its child's rows, as the native join takes them
        // (`ChildChunks`, `side_chunks`). Input edge `side`: the plan's left (0)
        // or right (1) child.
        let mut make_side = |side: usize, child| {
            let input = &planned.inputs[side];
            let (builds, build_tasks) = (side == build, tasks.build_tasks.get());
            let mut child = match child {
                SideInput::Native(child) => child,
                SideInput::Sorted(sorted) => {
                    let JoinTemplate::Merge(template) = &template else {
                        return Err(failed("a HashJoin has a sorted side".to_owned()));
                    };
                    let split = template.split([BuildSide::Left, BuildSide::Right][side]);
                    let sorted = sorted.split_for(&split);
                    let sorted = sorted.map_err(|error| failed(error.to_string()))?;
                    return Ok(Side::Sorted(Box::new(sorted)));
                }
                SideInput::Members(mut members) => {
                    if let Some(kept) = kept_inputs[side].take() {
                        members.keep(kept);
                    }
                    let init_cap = members.init_cap();
                    let chunks =
                        chunks_over_members(builds, planned.algorithm, build_tasks, init_cap);
                    return Ok(Side::over(input, members, chunks));
                }
            };
            scope_reads(&mut child, scoped);
            let chunks = side_chunks(builds, planned.algorithm, build_tasks, meta);
            let edge = side as u32;
            let kept = kept_inputs[side].take();
            Ok(Side::native(
                input, child, chunks, meta, boundary, edge, kept,
            ))
        };
        let sides = [make_side(0, left)?, make_side(1, right)?];
        let ids = planned.inputs.each_ref().map(|input| input.id);
        eprintln!(
            "HASHJOIN binding id={id} left={} right={} build={} {}",
            ids[0],
            ids[1],
            ids[build],
            planned.describe()
        );
        // Several tasks only (B2 PR3's convention): one-task traces are unchanged.
        let (build_tasks, probe_tasks) = (tasks.build_tasks.get(), tasks.tasks.get());
        if build_tasks > 1 || probe_tasks > 1 {
            eprintln!("HASHJOIN tasks id={id} build_tasks={build_tasks} probe_tasks={probe_tasks}");
            let probe = (probe_tasks > 1)
                .then(|| format!(" tasks={probe_tasks}"))
                .unwrap_or_default();
            let build = (build_tasks > 1)
                .then(|| format!(" build_tasks={build_tasks}"))
                .unwrap_or_default();
            sql_proof_trace!("TiForth experimental SQL HashJoin tasks id={id}{probe}{build}");
        }
        Ok(Self {
            id,
            sides,
            inputs: [0, 1].map(|side| {
                let input = &planned.inputs[side];
                let place = |key| (kept.as_ref()).map_or(key, |kept| kept.slot(side, key));
                let pages = match (&kept, input.members) {
                    (Some(kept), true) => kept.pages(side, &input.pages),
                    _ => input.pages.clone(),
                };
                (input.id, pages, input.key.map(place))
            }),
            kept: kept.map(|kept| kept.output(build)),
            filters: [left_filter.map_err(failed)?, right_filter.map_err(failed)?],
            conditions,
            build,
            tasks,
            template,
            statement: statement.clone(),
            tracker,
            output_rows,
            v2: planned.v2(),
            settled_by_empty_build: planned.settled_by_empty_build(),
            warnings: None,
            limits_probe: planned.limits_probe(),
            required: Arc::default(),
            read_charge: Arc::default(),
            spill: None,
            handed_on: Arc::default(),
            stats: None,
            times: None,
            opened: false,
        })
    }
}

/// A join of a segment, lowered for one execution over its two built
/// children: what each open of it runs, whichever member roots the segment.
struct SegmentJoin {
    id: i32,
    sides: [Side; 2],
    // Of each side: its plan id, the pages it hands the join and the first
    // key's column.
    inputs: [(i32, SchemaRef, Option<usize>); 2],
    filters: [Option<SideFilter>; 2],
    conditions: ConditionInputs,
    // The build side, or a MergeJoin's inner one; the other one probes.
    build: usize,
    // Build and probe tasks, and the probe-order release.
    tasks: TaskPlan,
    template: JoinTemplate,
    statement: crate::StatementMemory,
    // The join's memory under its plan id, of which EXPLAIN ANALYZE shows
    // the peak, over every open.
    tracker: Option<Arc<tidb_memory::Tracker>>,
    output_rows: NonZeroUsize,
    // The native join is V2.
    v2: bool,
    // `PlannedJoin::settled_by_empty_build` and `limits_probe`.
    settled_by_empty_build: bool,
    warnings: Option<Arc<ProbeWarnings>>,
    limits_probe: bool,
    // The rows the last Next asked for.
    required: Arc<AtomicUsize>,
    // The rows the join read and its next `Next` charges as its input
    // (`SideRows::charge`).
    read_charge: Arc<ReadCharge>,
    spill: Option<Arc<NativeSpill>>,
    // `GroupTrace::handed_on`, this open's.
    handed_on: Arc<AtomicUsize>,
    // What a V2 join registers at Close, and this open's times.
    stats: Option<JoinStats>,
    times: Option<Arc<JoinTimes>>,
    opened: bool,
    /// What its pages do not have (`PlannedJoin::kept`).
    kept: Option<KeptOutput>,
}

impl SegmentJoin {
    /// Whether Sorts split its inputs among its tasks.
    fn is_sorted(&self) -> bool {
        self.sides
            .iter()
            .all(|side| matches!(side, Side::Sorted(_)))
    }

    /// Opens both children, before either is read, as Go's joins open
    /// theirs; after a reopened join's round renewed its readers' scope.
    fn open(&mut self) -> Result<(), ExecError> {
        self.opened = true;
        if let Some(warnings) = &self.warnings {
            warnings.hold();
        }
        let tracker = self
            .tracker
            .get_or_insert_with(|| self.statement.operator_tracker(i64::from(self.id)));
        let spills = match &self.sides {
            [Side::Sorted(left), Side::Sorted(right)] => {
                SortedSide::spills([left, right], &self.statement)
            }
            _ => [None, None],
        };
        let mut below = [false; 2];
        let asks = crate::r390::get(crate::r390::Rule::Joins) > 1 && super::simple::on();
        for (at, (side, spill)) in self.sides.iter_mut().zip(spills).enumerate() {
            super::simple::ASKS.set(asks && at != self.build);
            super::simple::OPENED.set(false);
            let open = side.open(&self.statement, self.id, tracker, spill);
            super::simple::ASKS.set(false);
            open?;
            below[at] = super::simple::OPENED.take();
        }
        super::simple::BELOW.set(below);
        Ok(())
    }

    /// #refine:#390: opens it for the simplest connection.
    fn simple(&mut self) -> Result<SimpleJoin, ExecError> {
        use super::simple;
        let JoinTemplate::Hash(template) = self.template.clone() else {
            return Err(ExecError::internal("the simple run is for a HashJoin"));
        };
        self.open()?;
        let statement = &self.statement.clone();
        let join = &mut *self;
        let tracker = join.tracker.clone().expect("an open join's tracker");
        let charged = tidb_tiforth_statement::bind_page_on(statement, tracker.clone())
            .map_err(|error| diagnostic(statement, error))?;
        let (memory, account) = simple::memory(statement, charged, || tracker);
        let failed = SqlErrorSlot::default();
        let config = join.conditions.config(&failed)?;
        let mut failures = Vec::new();
        let mut below = simple::HANDED.take();
        let mut side = |side: usize, tasks: NonZeroUsize| {
            let (id, pages, _) = &join.inputs[side];
            let rows = Arc::new(SideRows {
                id: *id,
                key: None,
                charge: join.read_charge.clone(),
                charged: ChargedRows::All,
                width: 0,
            });
            let mut pipes: Vec<SharedPipeOp<TiForthTypes>> = Vec::new();
            if let Some(members) = join.sides[side].pipes(pages, statement, &rows)? {
                pipes.extend(members.pipes);
                pipes.push(members.pages);
                failures.push(members.failure);
            }
            let filter = join.filters[side].as_ref();
            let filter = filter.map(|filter| filter.pipe(&memory, tasks.get(), &config));
            let filter = filter.transpose().map_err(|error| diagnostic(statement, error))?;
            pipes.extend(filter.map(|filter| filter as SharedPipeOp<TiForthTypes>));
            let input = match join.sides[side].reader(&rows)? {
                SideReader::Native(_, _) if side != join.build && below.is_some() => {
                    let below = below.as_mut().expect("the join below");
                    let mut before = std::mem::take(&mut below.above);
                    before.push(Arc::new(simple::Relabels(pages.clone())));
                    pipes.splice(0..0, before);
                    std::mem::replace(&mut below.probe.0, simple::Input::Pages(Mutex::new(Box::new(|| Ok(None)))))
                }
                SideReader::Native(reader, _) => {
                    let next = reader.clone();
                    // What a join below hands up is no page to play again.
                    let reads = !simple::BELOW.get()[side];
                    let name = format!("{}{id}", ["build", "probe"][usize::from(side != join.build)]);
                    let input = simple::Input::native(
                        if reads { &name } else { "" },
                        lock(&reader).native.reader.as_ref(),
                        move |chunk| lock(&next).native.reader.next(chunk),
                        pages.clone(),
                        memory.clone(),
                    );
                    input
                }
                SideReader::Members(read) => simple::Input::Pages(Mutex::new(Box::new(move || read.read(0, None)))),
            };
            Ok::<_, ExecError>((input, pipes, tasks.get()))
        };
        let build = side(join.build, join.tasks.build_tasks)?;
        let (input, before, tasks) = side(1 - join.build, join.tasks.tasks)?;
        let (mut joins, mut accounts) = (Vec::new(), Vec::new());
        if let Some(below) = below {
            assert!(below.probe.1.is_empty());
            (joins, accounts) = (below.joins, below.accounts);
            failures.extend(below.failures);
        }
        failures.push(MemberFailure::new(failed));
        join.spill = statement
            .tmp_storage_on_oom()
            .then(|| Arc::new(NativeSpill::new(statement, i64::from(join.id))));
        let spill = join.spill.clone().map(|service| {
            hash_spill(
                service,
                statement,
                join.output_rows,
                #[cfg(any(test, feature = "tiforth-count-test"))]
                JOIN_TEST.get(),
            )
        });
        let instance = template.instance(memory.clone(), config.clone(), spill);
        let instance = instance.map_err(|error| diagnostic(statement, error))?;
        self.begin();
        joins.push((instance, build, before));
        accounts.extend(account);
        Ok(SimpleJoin {
            joins,
            probe: (input, Vec::new(), tasks),
            failures,
            memory,
            accounts,
        })
    }

    /// The run of this open starts ([`Side::begin`]).
    fn begin(&mut self) {
        self.sides.iter_mut().for_each(Side::begin);
    }

    /// What `host`'s run takes of this open: its pipelines up to the join's
    /// probe.
    fn feed(&mut self, host: &RunHost) -> Result<JoinFeed, ExecError> {
        let tracker = self
            .tracker
            .clone()
            .ok_or_else(|| ExecError::internal("a TiForth HashJoin is not open"))?;
        let memory = tidb_tiforth_statement::bind_page_on(&self.statement, tracker)
            .map_err(|error| diagnostic(&self.statement, error))?;
        let (build, probe) = (self.build, 1 - self.build);
        // Use the statement's configured temporary storage. The native join's
        // restore target leaves half the query quota for other working memory.
        self.spill = self
            .statement
            .tmp_storage_on_oom()
            .then(|| NativeSpill::new(&self.statement, i64::from(self.id)))
            .map(Arc::new);
        self.times = self.stats.as_ref().map(|stats| stats.times(&self.tasks));
        self.handed_on = Arc::default();
        let failed = SqlErrorSlot::default();
        let config = self.conditions.config(&failed)?;
        let filter = |side: usize, tasks: NonZeroUsize| {
            self.filters[side]
                .as_ref()
                .map(|filter| filter.pipe(&memory, tasks.get(), &config))
                .transpose()
                .map_err(|error| diagnostic(&self.statement, error))
        };
        let filters = [
            filter(build, self.tasks.build_tasks)?,
            filter(probe, self.tasks.tasks)?,
        ];
        // `Source::read` counts no read toward any Next, but the native join
        // charges its children's rows to its own Next: V1 and a MergeJoin
        // every chunk (`join.rs` fetchers on the session thread), V2 every
        // build chunk (the build coordinator inherits the first Next's
        // context) and the probe's first chunk only (read in the first Next;
        // the probe fetcher's later reads inherit none). Each read adds its
        // page's rows here and the join's next `Next` charges them.
        self.read_charge = Arc::default();
        let rows = [0, 1].map(|side| {
            let (id, _, key) = &self.inputs[side];
            Arc::new(SideRows {
                id: *id,
                key: *key,
                charge: self.read_charge.clone(),
                charged: match &self.sides[side] {
                    _ if !self.v2 || side == build => ChargedRows::All,
                    Side::Members(side) => match side.members.selected_chunk() {
                        Some(rows) => ChargedRows::FirstChunk(rows.into()),
                        None => ChargedRows::FirstPage(AtomicBool::new(false)),
                    },
                    Side::Native(_) => ChargedRows::FirstPage(AtomicBool::new(false)),
                    // A MergeJoin's: not V2.
                    Side::Sorted(_) => ChargedRows::All,
                },
                width: 0,
            })
        });
        let mut pipes = |side: usize| {
            self.sides[side].pipes(&self.inputs[side].1, &self.statement, &rows[side])
        };
        let members = [pipes(build)?, pipes(probe)?];
        // The sides' first, whose rows the join reads.
        let mut failures: Vec<_> = members
            .iter()
            .flatten()
            .map(|members| members.failure.clone())
            .collect();
        failures.push(MemberFailure::new(failed));
        let read = |side: usize| {
            Ok::<_, ExecError>(JoinRead {
                id: self.inputs[side].0,
                reader: self.sides[side].reader(&rows[side])?,
                memory: memory.clone(),
                scope: host.reader_scope().clone(),
                // A Sort reads all of its input.
                required: (self.limits_probe && side == probe && !self.is_sorted())
                    .then(|| self.required.clone()),
            })
        };
        let build_read = Arc::new(Mutex::new(read(build)?));
        let probe_read = read(probe)?;
        let reads = match &self.template {
            JoinTemplate::Merge(template) => JoinReads::Merge(
                template.clone(),
                [build_read, Arc::new(Mutex::new(probe_read))],
            ),
            JoinTemplate::Lookup(_) => {
                return Err(ExecError::internal("a TiForth lookup join reads one side"))
            }
            JoinTemplate::Hash(template) => {
                let settled = Arc::new(AtomicBool::new(false));
                let published = Arc::new(AtomicBool::new(false));
                let probe = ProbeRead {
                    read: probe_read,
                    started: false,
                    first: None,
                    published: published.clone(),
                    settled: self.settled_by_empty_build.then(|| settled.clone()),
                    warnings: self.warnings.clone(),
                };
                JoinReads::Hash(HashReads {
                    template: template.clone(),
                    build: build_read,
                    probe: Arc::new(Mutex::new(probe)),
                    published,
                    settled,
                    warnings: self.warnings.clone(),
                })
            }
        };
        #[cfg(any(test, feature = "tiforth-count-test"))]
        let test = JOIN_TEST.get();
        let sides = JoinSides {
            build,
            members,
            filters,
            memory,
            config,
            failures,
            tasks: self.tasks,
            output_rows: self.output_rows,
            spill: self.spill.clone(),
            trace: GroupTrace {
                id: self.id,
                stage: Stage::Build,
                times: self.times.clone(),
                handed_on: self.handed_on.clone(),
                #[cfg(any(test, feature = "tiforth-count-test"))]
                fail_build: test.fail_build.then(|| self.statement.clone()),
            },
            #[cfg(any(test, feature = "tiforth-count-test"))]
            test,
        };
        Ok(JoinFeed { reads, sides })
    }

    /// Closes the children, the spill and the accounts of an open whose run
    /// has joined.
    fn close(&mut self) -> Result<(), ExecError> {
        if !std::mem::take(&mut self.opened) {
            return Ok(());
        }
        if let (Some(stats), Some(times)) = (&self.stats, self.times.take()) {
            stats.register(&times);
        }
        let [left, right] = self
            .sides
            .each_mut()
            .map(|side| tidb_driver_error::panic_recovery::recover_executor_panic(|| side.close()));
        if let Some(warnings) = &self.warnings {
            warnings.publish();
        }
        if let Some(service) = self.spill.take() {
            service.drain();
            let (writes, reads, peak, live) = service.stats();
            eprintln!(
                "HASHJOIN spill id={} writes={writes} reads={reads} peak={peak} live={live} before_restore={}",
                self.id,
                self.handed_on.load(Ordering::Relaxed)
            );
        }
        let account = self.statement.tiforth_account();
        account.with_tracker(|tracker| {
            eprintln!(
                "HASHJOIN close id={} statement_bytes={} released={} session_bytes={}",
                self.id,
                tracker.bytes_consumed(),
                tracker.bytes_released(),
                self.statement.session_tracker().bytes_consumed(),
            );
        });
        left.and(right)
    }
}

/// One open of a join as its run takes it: a HashJoin's build pipeline, and
/// the channels a pipeline above starts with.
struct JoinFeed {
    reads: JoinReads,
    sides: JoinSides,
}

/// What an open's run takes besides its reads. A pair holds the build (a
/// MergeJoin's inner) side's first.
struct JoinSides {
    /// The build side's child index.
    build: usize,
    /// Below the side's filter.
    members: [Option<SidePipes>; 2],
    filters: [Option<Arc<selection_pipe::SelectionPipe>>; 2],
    memory: HostMemory,
    config: ExpressionConfig,
    /// Where the members on its sides, and last a condition of the join,
    /// report the error that ends the run.
    failures: Vec<MemberFailure>,
    tasks: TaskPlan,
    output_rows: NonZeroUsize,
    spill: Option<Arc<NativeSpill>>,
    trace: GroupTrace,
    #[cfg(any(test, feature = "tiforth-count-test"))]
    test: JoinTest,
}

/// The core join of an open and the reads of its sides, the build (a
/// MergeJoin's inner) side's first.
enum JoinReads {
    Hash(HashReads),
    /// Each when the join asks for that side.
    Merge(Arc<MergeJoinTemplate>, [Arc<Mutex<JoinRead>>; 2]),
}

/// A HashJoin's: the probe side's wait for the build.
struct HashReads {
    template: Arc<HashJoinTemplate>,
    build: Arc<Mutex<JoinRead>>,
    probe: Arc<Mutex<ProbeRead>>,
    published: Arc<AtomicBool>,
    settled: Arc<AtomicBool>,
    warnings: Option<Arc<ProbeWarnings>>,
}

/// The members on a side of a join as its run takes them, for one open.
struct SidePipes {
    /// Of a sorted side: its input goes there first, and `pipes` are above it.
    sort: Option<SideSort>,
    /// From the lowest up.
    pipes: Vec<SharedPipeOp<TiForthTypes>>,
    /// The last pipe.
    pages: Arc<SidePages>,
    failure: MemberFailure,
    meters: Vec<Arc<MemberMeter>>,
}

/// The start of the pipeline that takes a join's rows, on its probe tasks.
pub(in crate::driver::physical_builder) struct JoinProbe {
    /// A HashJoin's probe side; both sides of a MergeJoin.
    pub(in crate::driver::physical_builder) channels: Vec<RunChannel>,
    /// Over the rows of all of them.
    pub(in crate::driver::physical_builder) pipes: Vec<SharedPipeOp<TiForthTypes>>,
    /// At most those the segment was lowered for.
    pub(in crate::driver::physical_builder) tasks: usize,
    /// The last of its tasks start when these are resumed
    /// ([`RunHost::run_parked`]).
    pub(in crate::driver::physical_builder) parked: Vec<SharedResumer>,
    /// Several tasks hand the rows on in the order of the inputs: the pipes
    /// above fail, and warn the statement, in it too.
    pub(in crate::driver::physical_builder) ordered:
        Option<(host_run::InputOrderedFailure, crate::StmtContext)>,
    pub(in crate::driver::physical_builder) end: ProbeEnd,
}

fn spill_requested(
    statement: &crate::StatementMemory,
    #[cfg(any(test, feature = "tiforth-count-test"))] test: JoinTest,
) -> SpillRequested {
    #[cfg(any(test, feature = "tiforth-count-test"))]
    if test.force_spill {
        return Arc::new(|| true);
    }
    let tracker = statement.session_tracker().clone();
    let limit = tracker.get_bytes_limit();
    Arc::new(move || limit > 0 && tracker.bytes_consumed() > limit / 2)
}

fn hash_spill(
    service: Arc<NativeSpill>,
    statement: &crate::StatementMemory,
    output_rows: NonZeroUsize,
    #[cfg(any(test, feature = "tiforth-count-test"))] test: JoinTest,
) -> HashJoinSpill {
    let limit = statement.session_tracker().get_bytes_limit();
    let requested = spill_requested(
        statement,
        #[cfg(any(test, feature = "tiforth-count-test"))]
        test,
    );
    let target = usize::try_from(limit)
        .ok()
        .filter(|&n| n > 0)
        .map_or(usize::MAX, |n| (n / 2).max(1));
    #[cfg(any(test, feature = "tiforth-count-test"))]
    let target = test.spill_target.map_or(target, NonZeroUsize::get);
    HashJoinSpill {
        service,
        target_build_bytes: NonZeroUsize::new(target).unwrap(),
        max_page_rows: output_rows,
        max_restore_rounds: 4,
        // The statement does not say how much it needs back.
        allowed_build_bytes: Arc::new(move |_| if requested() { 0 } else { usize::MAX }),
        check_cancel: check_cancel(statement),
    }
}

/// A channel of a run's pipeline up to the pipes it shares with the others.
pub(in crate::driver::physical_builder) struct RunChannel {
    pub(in crate::driver::physical_builder) source: SharedSourceOp<TiForthTypes>,
    pub(in crate::driver::physical_builder) pipes: Vec<SharedPipeOp<TiForthTypes>>,
}

impl RunChannel {
    /// The pipeline of `channels`, each followed by `shared`, into `sink` on
    /// `tasks` tasks. Their pages are one input to what follows: a
    /// MergeJoin's channels hand on rows of the same join.
    pub(in crate::driver::physical_builder) fn pipeline(
        name: &'static str,
        channels: Vec<Self>,
        shared: &[SharedPipeOp<TiForthTypes>],
        sink: SharedSinkOp<TiForthTypes>,
        tasks: usize,
    ) -> Pipeline<TiForthTypes> {
        let sink = ChannelSink::of(sink, channels.len(), tasks);
        let joined = |Self { source, mut pipes }| {
            pipes.extend_from_slice(shared);
            PipelineChannel::with_input_id(0, source, pipes)
        };
        Pipeline::new(name, channels.into_iter().map(joined).collect(), sink)
    }
}

/// Told when that pipeline has run.
pub(in crate::driver::physical_builder) struct ProbeEnd {
    times: Option<Arc<JoinTimes>>,
    // Of the members on the join's sides, each side's from the lowest up.
    meters: Vec<Arc<MemberMeter>>,
    // A UnionAll's branches no worker has taken, while the pipeline runs.
    _waiting: Option<Arc<union::Waiting>>,
    // Of a pipeline that hands its rows on in order.
    ordered: Option<host_run::InputOrderedFailure>,
}

impl ProbeEnd {
    pub(in crate::driver::physical_builder) fn reached(&self) {
        if let Some(times) = &self.times {
            times.probed();
        }
        for meter in &self.meters {
            meter.handoff_end();
        }
        if let Some(ordered) = &self.ordered {
            ordered.ended();
        }
    }
}

/// Whether the join is to give up memory, asked between its pages.
type SpillRequested = Arc<dyn Fn() -> bool + Send + Sync>;

fn check_cancel(statement: &crate::StatementMemory) -> CheckCancel {
    let statement = statement.clone();
    Arc::new(move || {
        check(&statement).map_err(|error| ArrowError::ComputeError(format!("{error:?}")))
    })
}

impl JoinFeed {
    /// The start of the pipeline that takes the join's rows, on `host`'s run
    /// in `context`; a HashJoin's once its build has run.
    async fn build(
        self,
        host: &RunHost,
        context: &Arc<TaskContext<TiForthTypes>>,
    ) -> Result<JoinProbe, ArrowError> {
        match self.reads {
            JoinReads::Hash(reads) => self.sides.hash(reads, host, context).await,
            JoinReads::Merge(template, reads) => {
                self.sides.merge(&template, reads, host, context).await
            }
        }
    }
}

impl JoinSides {
    /// The statement asks its joins to spill once its session holds more than
    /// half of its limit.
    fn spill_requested(&self, statement: &crate::StatementMemory) -> SpillRequested {
        spill_requested(
            statement,
            #[cfg(any(test, feature = "tiforth-count-test"))]
            self.test,
        )
    }

    fn hash_spill(&self, statement: &crate::StatementMemory) -> Option<HashJoinSpill> {
        Some(hash_spill(
            self.spill.clone()?,
            statement,
            self.output_rows,
            #[cfg(any(test, feature = "tiforth-count-test"))]
            self.test,
        ))
    }

    /// The pipes of each side up to the join: its members, then the
    /// conditions of the plan's outer side; and the members' meters.
    fn pipes(
        members: [Option<SidePipes>; 2],
        filters: [Option<Arc<selection_pipe::SelectionPipe>>; 2],
    ) -> ([Vec<SharedPipeOp<TiForthTypes>>; 2], Vec<Arc<MemberMeter>>) {
        let mut sides = [Vec::new(), Vec::new()];
        let mut meters = Vec::new();
        for (pipes, (members, filter)) in sides.iter_mut().zip(members.into_iter().zip(filters)) {
            if let Some(members) = members {
                pipes.extend(members.pipes);
                pipes.push(members.pages as SharedPipeOp<TiForthTypes>);
                meters.extend(members.meters);
            }
            pipes.extend(filter.map(|filter| filter as SharedPipeOp<TiForthTypes>));
        }
        (sides, meters)
    }

    /// The rows `reads` read of each side of a MergeJoin, sorted by `sorts`
    /// where Sorts split them. Both sides are then read at once, as a Shuffle
    /// reads its data sources.
    async fn merged_sources(
        sorts: [Option<SideSort>; 2],
        reads: [Arc<Mutex<JoinRead>>; 2],
        host: &RunHost,
        context: &Arc<TaskContext<TiForthTypes>>,
    ) -> Result<[SharedSourceOp<TiForthTypes>; 2], ArrowError> {
        let [first, second] =
            reads.map(|read| host.input::<TiForthTypes>("tidb-mergejoin-reader", read));
        Ok(match sorts {
            [Some(first_sort), Some(second_sort)] => {
                host.read_in_parallel();
                first.read_to_end();
                second.read_to_end();
                let sorted = futures::try_join!(
                    first_sort.run(first, host, context),
                    second_sort.run(second, host, context),
                )?;
                sorted.into()
            }
            [None, None] => [first, second],
            _ => {
                return Err(ArrowError::host(
                    "one side of a TiForth MergeJoin is sorted",
                ))
            }
        })
    }

    /// Both channels of a MergeJoin, which reads a side when it needs its
    /// next page, as Go's reads its children in its Next.
    async fn merge(
        mut self,
        template: &MergeJoinTemplate,
        reads: [Arc<Mutex<JoinRead>>; 2],
        host: &RunHost,
        context: &Arc<TaskContext<TiForthTypes>>,
    ) -> Result<JoinProbe, ArrowError> {
        let sorts = (self.members.each_mut()).map(|side| side.as_mut()?.sort.take());
        let sources = Self::merged_sources(sorts, reads, host, context).await?;
        let statement = host.statement();
        let requested = self.spill_requested(statement);
        let spill = self.spill.clone().map(|service| MergeJoinSpill {
            service,
            // The statement asks every task alike.
            requested: Arc::new(move |_| requested()),
            check_cancel: check_cancel(statement),
        });
        let join = template.instance(self.memory, self.config, spill, check_cancel(statement))?;
        let (sides, meters) = Self::pipes(self.members, self.filters);
        let children = [self.build, 1 - self.build];
        let channels = children
            .into_iter()
            .zip(sources.into_iter().zip(sides))
            .map(|(child, (source, mut pipes))| {
                let side = [BuildSide::Left, BuildSide::Right][child];
                pipes.push(join.port(side));
                RunChannel {
                    source: join.gate(side, source),
                    pipes,
                }
            })
            .collect();
        Ok(JoinProbe {
            channels,
            pipes: Vec::new(),
            tasks: self.tasks.tasks.get(),
            parked: Vec::new(),
            ordered: None,
            end: ProbeEnd {
                times: None,
                meters,
                _waiting: None,
                ordered: None,
            },
        })
    }

    /// Runs a HashJoin's build, with the probe side's first page read beside
    /// it, then hands on the start of the probe's pipeline.
    async fn hash(
        self,
        reads: HashReads,
        host: &RunHost,
        context: &Arc<TaskContext<TiForthTypes>>,
    ) -> Result<JoinProbe, ArrowError> {
        if let Some(times) = &self.trace.times {
            times.start();
        }
        let build_source = host.input::<TiForthTypes>("tidb-hashjoin-reader", reads.build);
        build_source.read_to_end();
        // Beside other tasks, whose rows can be all that a LIMIT needs, the
        // run's waiting thread does not read.
        let beside = self.tasks.tasks.get() > 1 && host.has_limit();
        let lanes = beside.then(|| host.own_lanes("HashJoinProbeReader", 1));
        let probe = reads.probe.clone();
        let source = host.input_on::<TiForthTypes>("tidb-hashjoin-reader", probe, lanes);
        let probe_read = reads.probe;
        host.read_ahead(move || lock(&probe_read).read_first())?;
        let spill = self.hash_spill(host.statement());
        let trace = self.trace;
        let ([build_pipes, mut pipes], meters) = Self::pipes(self.members, self.filters);
        let join = reads.template.instance(self.memory, self.config, spill)?;
        let join = Arc::new(join);
        let pipeline = Pipeline::new(
            "join-build",
            vec![PipelineChannel::new(build_source, build_pipes)],
            Arc::new(TracedBuild {
                join: join.clone(),
                trace: trace.clone(),
            }),
        );
        host.run(&pipeline, self.tasks.build_tasks.get(), context)
            .await?;
        let done = join.is_settled()?;
        reads.settled.store(done, Ordering::Release);
        if let (false, Some(warnings)) = (done, &reads.warnings) {
            warnings.count();
        }
        let probe = join.probe()?;
        drop(pipeline);
        drop(join);
        // The probe side goes on past its first page only after the actual
        // publish continuation succeeds.
        reads.published.store(true, Ordering::Release);
        if let Some(times) = &trace.times {
            times.built();
        }
        eprintln!("HASHJOIN published id={}", trace.id);
        let end = ProbeEnd {
            times: trace.times.clone(),
            meters,
            _waiting: None,
            ordered: None,
        };
        pipes.push(Arc::new(TracedProbe {
            probe,
            trace: GroupTrace {
                stage: Stage::Probe,
                ..trace
            },
        }));
        Ok(JoinProbe {
            channels: vec![RunChannel { source, pipes }],
            pipes: Vec::new(),
            tasks: self.tasks.tasks.get(),
            parked: Vec::new(),
            ordered: None,
            end,
        })
    }
}

/// A segment of a join, or of a UnionAll, and the members above it, if any:
/// its result pipes, whose rows the host receives.
struct SqlHashJoin {
    join: SegmentStart,
    above: Option<ResultMembers>,
    open_above: Option<OpenResult>,
    projected: Option<Projected>,
    // A member above failed the run, and not the join or a side of it.
    member_failed: Arc<AtomicBool>,
    output_schema: SchemaRef,
    // `PlannedJoin::host_output`.
    computed_outputs: Vec<bool>,
    reopened: Option<ReopenRounds>,
    meta: ExecutorMeta,
    opened: bool,
    run: Option<SegmentRun>,
    /// #refine:#390.
    simple: Option<super::simple::Run>,
    // The run's producer until the first Next, which starts it, as Go's
    // joins start their workers.
    producer: Option<BoxFuture<'static, Result<(), ExecError>>>,
    tcp_probe: Option<Arc<Probe>>,
    // The join's conversions in and out, which its root reports
    // (`RouteStats::boundary`).
    boundary: Arc<Boundary>,
}

/// The join below a Projection whose work the writer of the rows does: its Nexts
/// count as if the Projection called them.
struct Projected {
    join: JoinMember,
    /// This opening's.
    rows: Option<WrittenJoin>,
    /// The Projection's, of which EXPLAIN ANALYZE shows the peak: it holds nothing.
    _memory: Arc<tidb_memory::Tracker>,
}

/// One open's run.
enum SegmentRun {
    /// Its producer's steps go to the thread in Next, the pool and I/O lanes.
    Round(StatementRound),
    /// It never leaves the thread in Next.
    Serial(Box<SerialJoin>),
}

/// The run of a lookup join of one task over one native input.
struct SerialJoin {
    run: SerialRun,
    native: ApplyNative,
    /// Until the run has ended.
    end: Option<ProbeEnd>,
    begun: bool,
    failures: RunFailures,
    output_check: OutputCheck,
    // A KILL ends the native transport of the reads, and so does the drop of
    // the scope, after that of the subscription.
    _killed: tidb_sqlkiller::KillSubscription,
    scope: Arc<ReaderScope>,
}

/// Where a run reports the error that ends it.
struct RunFailures {
    /// The join and its sides.
    below: Vec<MemberFailure>,
    /// The members above it.
    above: Vec<MemberFailure>,
    /// [`SqlHashJoin::member_failed`].
    member_failed: Arc<AtomicBool>,
}

impl RunFailures {
    /// What the statement reports for `error`, which ended the run.
    fn of(&self, statement: &crate::StatementMemory, error: ArrowError) -> ExecError {
        // The join's and its sides' first, whose rows the members above read.
        let reported = |failures: &[MemberFailure]| failures.iter().any(MemberFailure::reported);
        let member_failed = !reported(&self.below) && reported(&self.above);
        self.member_failed.store(member_failed, Ordering::Release);
        let failures: Vec<_> = self.below.iter().chain(&self.above).cloned().collect();
        MemberFailure::of(&failures, statement, error)
    }
}

impl SerialJoin {
    /// The next rows, at most `rows`, of one page.
    fn take(&mut self, rows: usize) -> Result<Option<(Page, std::ops::Range<usize>)>, ExecError> {
        let (failures, statement) = (&self.failures, &self.scope.statement);
        let failed = |error| {
            let error = failures.of(statement, error);
            check(statement).err().unwrap_or(error)
        };
        // Between two turns: the one or the other.
        let native = RefCell::new(&mut self.native);
        // As if the outer side had ended, once a LIMIT has its rows.
        let read = || match self.scope.outlet.has_enough() {
            true => Ok(None),
            false => native.borrow_mut().read(),
        };
        let work = || native.borrow().work();
        let taken = self.run.take_page_beside(rows, read, work, failed)?;
        if taken.is_none() {
            let end = self.end.take();
            // The join has not ended where a LIMIT has.
            if let Some(end) = end.filter(|_| !self.scope.outlet.has_enough()) {
                end.reached();
            }
        }
        Ok(taken.map(|(page, rows)| (page.columns, rows)))
    }

    /// As [`StatementRound::write_next`]: it fills `req` across the pages. The
    /// rows before an error go first, and the next Next has the error.
    fn write_next(
        &mut self,
        output: PageOutput<'_>,
        types: &[FieldType],
        req: &mut Chunk,
        boundary: &Boundary,
    ) -> Result<(), ExecError> {
        check(&self.scope.statement)?;
        let asked = req.required_rows().max(1);
        let written = (|| {
            while let left @ 1.. = asked.saturating_sub(req.num_rows()) {
                let (page, rows) = match self.take(left) {
                    Ok(Some(taken)) => taken,
                    Ok(None) => break,
                    Err(_) if req.num_rows() > 0 => break,
                    Err(error) => return Err(error),
                };
                write_page(
                    &page,
                    rows,
                    output,
                    types,
                    req,
                    &self.output_check,
                    boundary,
                )?;
            }
            check(&self.scope.statement)
        })();
        if written.is_err() {
            req.reset();
        }
        written
    }
}

impl SegmentRun {
    /// The next rows, at most `rows`, across pages.
    fn take_rows(&mut self, rows: usize) -> Result<Vec<(Page, std::ops::Range<usize>)>, ExecError> {
        match self {
            Self::Round(run) => run.take_rows(rows),
            Self::Serial(run) => Ok(run.take(rows)?.into_iter().collect()),
        }
    }

    fn write_next(
        &mut self,
        output: PageOutput<'_>,
        types: &[FieldType],
        req: &mut Chunk,
        boundary: &Boundary,
    ) -> Result<(), ExecError> {
        match self {
            Self::Round(run) => run.write_next(output, types, req, boundary),
            Self::Serial(run) => run.write_next(output, types, req, boundary),
        }
    }

    /// A Next failed, and native transport ends. A round starts no step after
    /// that. A run on this thread has ended if the error is its own; after one
    /// in writing its rows it could go on, but a statement calls no Next after
    /// an error.
    fn stop(&self, error: ExecError) {
        match self {
            Self::Round(run) => run.stop(Some(error)),
            Self::Serial(run) => run.scope.statement.cancel_coprocessor_workers(),
        }
    }
}

impl SqlHashJoin {
    fn new(
        join: SegmentStart,
        above: Option<ResultMembers>,
        (output_schema, computed_outputs): (SchemaRef, Vec<bool>),
        meta: ExecutorMeta,
        reopen: bool,
        boundary: &Arc<Boundary>,
    ) -> Self {
        Self {
            reopened: reopen.then(|| join.reopened()),
            join,
            above,
            open_above: None,
            projected: None,
            member_failed: Arc::default(),
            output_schema,
            computed_outputs,
            meta,
            opened: false,
            run: None,
            simple: None,
            producer: None,
            tcp_probe: None,
            boundary: boundary.clone(),
        }
    }

    /// Starts the run, once for each open.
    fn start(&mut self) -> Result<(), ExecError> {
        let run = self
            .run
            .as_mut()
            .ok_or_else(|| ExecError::internal("TiForth HashJoin is not open"))?;
        match run {
            SegmentRun::Round(run) => {
                if let Some(producer) = self.producer.take() {
                    self.join.begin();
                    run.spawn(producer);
                }
            }
            SegmentRun::Serial(run) => {
                if !std::mem::replace(&mut run.begun, true) {
                    self.join.begin();
                }
            }
        }
        Ok(())
    }

    /// Opens the members above the join: their pipes behind it.
    fn open_members(&mut self) -> Result<Above, ExecError> {
        self.member_failed = Arc::default();
        if let Some(Projected { join, rows, .. }) = &mut self.projected {
            *rows = Some(join.open_written(self.join.read_charge().clone()));
        }
        let Some(members) = &mut self.above else {
            return Ok(Above::default());
        };
        let mut open = members.open(self.join.read_charge().clone())?;
        let pages = open.join_pages();
        let mut pipes: Vec<_> = pages
            .map(|pages| pages as SharedPipeOp<TiForthTypes>)
            .into_iter()
            .collect();
        let mut counting = open.members.take_counting();
        for pipe in &mut counting {
            pipe.at += pipes.len();
        }
        pipes.extend(open.members.take_pipes());
        let above = Above {
            pipes,
            counting,
            bounding: open.members.bounding().to_vec(),
            failure: Some(open.members.failure()),
        };
        self.open_above = Some(open);
        Ok(above)
    }

    /// #refine:#390: by the simplest connection.
    fn open_simple(&mut self, statement: &crate::StatementMemory) -> Result<(), ExecError> {
        use super::simple;
        let asked = simple::ASKS.replace(false);
        let SegmentStart::Join(join) = &mut self.join else {
            return Err(ExecError::internal("the simple run is for a HashJoin"));
        };
        let SimpleJoin { joins, probe, mut failures, memory, mut accounts } = join.simple()?;
        let above = self.open_members()?;
        failures.extend(above.failure);
        let output = match &self.above {
            Some(members) => members.simple_output(memory),
            None => simple::Output {
                schema: self.output_schema.clone(),
                computed: self.computed_outputs.clone(),
                times: Vec::new(),
                rounded: None,
                meta: self.meta.clone(),
                memory,
            },
        };
        accounts.extend(self.open_above.iter().flat_map(|open| open.members.accounts()));
        if asked {
            let handed = simple::Handed { joins, probe, above: above.pipes, schema: output.schema, failures, accounts };
            simple::HANDED.set(Some(handed));
            return Ok(());
        }
        let statement = statement.clone();
        let error = move |error| MemberFailure::of(&failures, &statement, error);
        simple::OPENED.set(true);
        let run = simple::Run::stack(joins, probe, above.pipes, None, output, accounts, Box::new(error));
        self.simple = Some(run);
        Ok(())
    }

    /// Opens a run on the thread in Next, if the join has one
    /// ([`SegmentStart::serial`]).
    fn open_serial(&mut self, statement: &crate::StatementMemory) -> Result<bool, ExecError> {
        let Some(join) = self.join.serial() else {
            return Ok(false);
        };
        statement.renew_coprocessor_worker_scope();
        // Its reads ask an outlet whether the statement goes on.
        let scope = ReaderScope::new(statement.clone(), Arc::new(Outlet::new()));
        let scope = Arc::new(scope);
        let killed = scope.subscribe();
        join.open()?;
        let feed = join.feed(&scope)?;
        let above = self.open_members()?;
        let enough = above.enough(&scope);
        let (memory, below) = (feed.outer.memory.clone(), feed.outer.failures.clone());
        let started = feed.build_serial();
        let started = started.map_err(|error| diagnostic(statement, error))?;
        let StartedApply {
            native,
            mut pipes,
            end,
        } = started;
        if let Some(enough) = &enough {
            enough.below(&mut pipes, 1);
        }
        let failures = RunFailures {
            below,
            above: above.failure.iter().cloned().collect(),
            member_failed: self.member_failed.clone(),
        };
        pipes.extend(above.on(1, None, enough.as_ref()));
        let mut run = SerialRun::new("statement lookup join", statement);
        run.open(Vec::new(), pipes, memory);
        self.run = Some(SegmentRun::Serial(Box::new(SerialJoin {
            run,
            native,
            end: Some(end),
            begun: false,
            failures,
            output_check: OutputCheck::default(),
            _killed: killed,
            scope,
        })));
        Ok(true)
    }
}

impl Executor for SqlHashJoin {
    fn open(&mut self) -> Result<(), ExecError> {
        self.close()?;
        let statement = self.join.statement().clone();
        check(&statement)?;
        self.opened = true;
        self.tcp_probe = Probe::new(&statement);
        if super::simple::on() {
            return self.open_simple(&statement);
        }
        if self.open_serial(&statement)? {
            return Ok(());
        }
        let probe_tasks = self.join.tasks();
        let options = RunOptions {
            on_demand: self.join.on_demand(),
            step_events: true,
            // The probe tasks each flush a page per probe input; the native
            // join hands its parent chunks it filled (V1's workers fill a
            // chunk each and V2's send full ones), so the writer fills the
            // parent's chunk across the pages, and so do a MergeJoin and a
            // member above.
            fill: self.meta.max_chunk_size(),
        };
        let (run, host) = if let Some(reopened) = &mut self.reopened {
            reopened.begin_scoped(&statement, options)?
        } else {
            let run = StatementRound::open(&statement, options);
            let host = run.host("tidb-tiforth-hashjoin-reader", self.join.read_lanes());
            (run, host)
        };
        self.run = Some(SegmentRun::Round(run));
        self.join.open()?;
        let feed = self.join.feed(&host)?;
        let above = self.open_members()?;
        let accepted = self.tcp_probe.clone().map(|tcp_probe| {
            Arc::new(move |rows| tcp_probe.accepted(rows)) as Arc<dyn Fn(usize) + Send + Sync>
        });
        let result = host.outlet::<TiForthTypes>(probe_tasks, feed.memory(), accepted);
        let failures = RunFailures {
            below: feed.failures().to_vec(),
            above: above.failure.iter().cloned().collect(),
            member_failed: self.member_failed.clone(),
        };
        let enough = above.enough(host.reader_scope());
        let kept = match &self.join {
            SegmentStart::Join(join) => join.kept.clone(),
            _ => None,
        };
        let keeps = kept.is_some();
        // The tasks below a LIMIT end one by one, when it has its rows.
        let start = self.join.probe_start().filter(|_| enough.is_none());
        let probes = start.map(|start| {
            let scope = host.reader_scope();
            ProbeTasks::new(start, probe_tasks, host.step_tasks(), scope)
        });
        // Members above take pages.
        let writer = self.above.is_none().then(|| {
            let writer = LaneWriter::new(
                (&self.output_schema, &self.computed_outputs),
                self.meta.ret_field_types(),
                self.meta.max_chunk_size(),
                &self.boundary,
                &statement,
            );
            match &kept {
                Some(kept) => writer.keeping(kept),
                None => writer,
            }
        });
        let producer = async move {
            let produced = async {
                let context = context::<TiForthTypes>();
                let probe = feed.build(&host, &context).await?;
                let JoinProbe {
                    mut channels,
                    mut pipes,
                    tasks,
                    mut parked,
                    ordered,
                    end,
                } = probe;
                if let Some(enough) = &enough {
                    for channel in &mut channels {
                        channel.source = enough.source(channel.source.clone(), 0);
                        enough.below(&mut channel.pipes, tasks);
                    }
                    enough.below(&mut pipes, tasks);
                    enough.parked(&parked);
                }
                pipes.extend(above.on(tasks, ordered.as_ref(), enough.as_ref()));
                match writer {
                    Some(writer) if tasks > 1 || keeps => host.write_on_lanes(writer),
                    None if keeps => {
                        let error = "a join whose inputs keep columns has no writer";
                        return Err(ArrowError::ComputeError(error.into()));
                    }
                    _ => {}
                }
                if let Some(probes) = &probes {
                    for channel in &mut channels {
                        let source = channel.source.clone();
                        let mut pipes = channel.pipes.iter();
                        let more = pipes.any(|pipe| pipe.implicit_source().is_some());
                        channel.source = probes.source(source, more, host.reader_scope());
                    }
                    parked = probes.unstarted();
                }
                if tasks > 1 && start != Some(ProbeStart::One) {
                    host.run_ahead();
                }
                let pipeline = RunChannel::pipeline("join-probe", channels, &pipes, result, tasks);
                // The restore stage after probing runs at this DOP too.
                host.run_parked(&pipeline, tasks, &context, &parked).await?;
                match &enough {
                    // The join has not ended.
                    Some(enough) if enough.reached() => host.settle(),
                    _ => end.reached(),
                }
                Ok::<(), ArrowError>(())
            }
            .await;
            host.join().await;
            produced.map_err(|error| failures.of(host.statement(), error))
        };
        self.producer = Some(producer.boxed());
        Ok(())
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        if let Some(simple) = &mut self.simple {
            return simple.next(req);
        }
        let asked = match (&self.above, &self.open_above) {
            (Some(above), Some(open)) => above.asks_below(open, req),
            _ => req.required_rows(),
        };
        self.join.required().store(asked, Ordering::Release);
        self.start()?;
        if let Some(tcp_probe) = &self.tcp_probe {
            tcp_probe.before_first_fetch()?;
        }
        let run = self.run.as_mut().expect("a started run");
        if let (Some(above), Some(open)) = (&self.above, &mut self.open_above) {
            let mut pages = VecDeque::new();
            let result = above.next(open, req, |limit, _| {
                if pages.is_empty() {
                    let taken = run.take_rows(limit.get()).map_err(|error| {
                        // Else a read or the join failed.
                        let member_failed = self.member_failed.load(Ordering::Acquire);
                        (error, !member_failed)
                    })?;
                    pages.extend(taken);
                }
                Ok(pages.pop_front().map(|(page, rows)| {
                    if rows == (0..page.num_rows()) {
                        page
                    } else {
                        Arc::new(page.slice(rows.start, rows.len()))
                    }
                }))
            });
            self.join.read_charge().end_first();
            self.join.taken(above.taken_below(open, req.num_rows()));
            if let Err(error) = &result {
                run.stop(error.clone());
            }
            return result;
        }
        req.grow_and_reset(self.meta.max_chunk_size());
        let projected = self.projected.as_ref();
        let projected = projected.and_then(|projected| projected.rows.as_ref());
        if let Some(join) = projected {
            join.begin_next();
        }
        let result = run.write_next(
            PageOutput::passed(&self.output_schema, &self.computed_outputs),
            self.meta.ret_field_types(),
            req,
            &self.boundary,
        );
        self.join.read_charge().end_first();
        self.join.taken(req.num_rows());
        // The join's own reads since the last Next are this Next's input, or that of
        // the join's Next below it.
        if let Some(join) = projected {
            if result.is_ok() {
                join.wrote(req.num_rows());
            }
        } else if let Some(next) = tidb_executor_internal_exec::ruv2::current_next_io_acc() {
            self.join.read_charge().charge(&next);
        }
        if let Err(error) = &result {
            run.stop(error.clone());
        }
        result
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if !std::mem::take(&mut self.opened) {
            return Ok(());
        }
        // A producer no Next started holds the run's host.
        self.producer = None;
        self.simple = None;
        self.run = None;
        let joined = self.reopened.as_ref().map_or(Ok(()), ReopenRounds::wait);
        self.open_above = None;
        let closed = self.join.close();
        if let Some(tcp_probe) = self.tcp_probe.take() {
            tcp_probe.closed();
        }
        joined.and(closed)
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

impl Drop for SqlHashJoin {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// What a test asks of the TiForth joins this thread opens while the value
/// [`Self::begin`] returns lives.
#[cfg(any(test, feature = "tiforth-count-test"))]
#[derive(Clone, Copy, Debug, Default)]
pub struct JoinTest {
    /// A HashJoin's build index is refused its first grant.
    pub fail_build: bool,
    /// Every join that can spill is asked to.
    pub force_spill: bool,
    /// The bytes a spilling HashJoin build keeps, in place of half the quota.
    pub spill_target: Option<NonZeroUsize>,
}

#[cfg(any(test, feature = "tiforth-count-test"))]
thread_local!(static JOIN_TEST: std::cell::Cell<JoinTest> = const {
    std::cell::Cell::new(JoinTest { fail_build: false, force_spill: false, spill_target: None })
});

#[cfg(any(test, feature = "tiforth-count-test"))]
impl JoinTest {
    /// Runs the joins this thread builds as `self` says until the result is
    /// dropped.
    #[must_use]
    pub fn begin(self) -> impl Drop {
        struct End(JoinTest);
        impl Drop for End {
            fn drop(&mut self) {
                JOIN_TEST.set(self.0);
            }
        }
        End(JOIN_TEST.replace(self))
    }
}

#[cfg(test)]
thread_local! {
    /// How many joins that this thread built have inputs that keep columns.
    pub(in crate::driver::physical_builder) static KEEPING: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::super::tests::{native_projection, CopSnapshot, ScriptedCop};
    use super::*;
    use tidb_store_driver_txn::cluster_storage::{ClusterTableStorage, MutationBuffer};

    /// A child of `rows` rows `(n, n)`, which notes what each Next asks for.
    struct Numbers {
        meta: ExecutorMeta,
        rows: i64,
        at: i64,
        asked: Arc<Mutex<Vec<usize>>>,
    }

    impl Executor for Numbers {
        fn open(&mut self) -> Result<(), ExecError> {
            self.at = 0;
            Ok(())
        }

        fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
            lock(&self.asked).push(req.required_rows());
            req.reset();
            while self.at < self.rows && req.num_rows() < req.required_rows() {
                req.append_int64(0, self.at);
                req.append_int64(1, self.at);
                self.at += 1;
            }
            Ok(())
        }

        fn close(&mut self) -> Result<(), ExecError> {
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

    /// The probe side reads what the join's parent asked for where the join
    /// outputs its every row (`PlannedJoin::limits_probe`), and whole chunks
    /// elsewhere and on the build side.
    #[test]
    fn a_limited_probe_reads_what_the_parent_asked_for() {
        let cop = ScriptedCop(Arc::new(Mutex::new(std::sync::mpsc::channel().1)));
        let store =
            ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
                .with_client(Arc::new(cop));
        let ctx = crate::StmtContext::for_query_with_memory(crate::StatementMemory::default())
            .with_txn_store(Box::new(store));
        for (mode, limited) in [(JoinMode::ProbeOuter, true), (JoinMode::Inner, false)] {
            let (_, _, meta) = native_projection(&ctx);
            let asked = [0, 1].map(|_| Arc::<Mutex<Vec<usize>>>::default());
            let [left, right] = [(4, 0), (64, 1)].map(|(rows, side)| {
                Box::new(Numbers {
                    meta: meta.clone(),
                    rows,
                    at: 0,
                    asked: asked[side].clone(),
                }) as Box<dyn Executor>
            });
            let planned = PlannedJoin::inner_for_test(
                [(1, left.as_ref()), (2, right.as_ref())],
                1,
                [InputColumn::left(0), InputColumn::right(0)],
            )
            .with_mode(mode);
            let max = meta.max_chunk_size();
            let boundary = Arc::default();
            let inputs = [left, right].map(SideInput::Native);
            let keeps = Some(Surroundings::default());
            let join =
                SegmentJoin::new(3, &planned, &[], inputs, &meta, &ctx, &boundary, keeps).unwrap();
            let output = planned.host_output();
            let mut join = SqlHashJoin::new(join.into(), None, output, meta, false, &boundary);
            join.open().unwrap();
            let mut req = join.new_chunk();
            req.set_required_rows(3, max);
            join.next(&mut req).unwrap();
            assert_eq!(req.num_rows(), 3, "limited={limited}");
            join.close().unwrap();
            let [build, probe] = asked.map(|asked| std::mem::take(&mut *lock(&asked)));
            assert!(build.iter().all(|&rows| rows == max), "{build:?}");
            let expected = if limited { 3 } else { max };
            assert!(!probe.is_empty());
            assert!(
                probe.iter().all(|&rows| rows == expected),
                "limited={limited}: {probe:?}"
            );
        }
    }
}

#[cfg(test)]
#[path = "tiforth_sql_hashjoin_stale_read_tests.rs"]
mod stale_read_tests;
