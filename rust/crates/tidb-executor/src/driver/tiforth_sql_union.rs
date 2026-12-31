//! A UnionAll of a segment (#refine:#207 step 10). It computes nothing: each
//! branch is a channel of the pipeline that takes its rows, with the
//! segment's members on that branch as its first pipes, over the native
//! input of the lowest. At most as many branches as the native UnionExec has
//! workers are open at once, each read on an I/O lane of its own; the next
//! one starts where an earlier one ends. A branch opens with its first read,
//! as the native worker that takes it opens it.

use super::*;
use arrow_schema::Field;
use std::sync::Weak;
use tiforth_types::DecimalIntermediateLayout;

/// A UnionAll of a segment as it is lowered: its node, and of each branch the
/// segment's members, the top one first, and the built native input.
pub(in crate::driver::physical_builder) struct LoweredUnion<'a> {
    pub(in crate::driver::physical_builder) plan: &'a PhysicalPlan,
    #[allow(clippy::type_complexity)]
    pub(in crate::driver::physical_builder) branches:
        Vec<(Vec<FragmentMember<'a>>, Box<dyn Executor>)>,
    /// The workers of the native UnionExec.
    pub(in crate::driver::physical_builder) concurrency: usize,
    /// The tasks that take its rows.
    pub(in crate::driver::physical_builder) tasks: NonZeroUsize,
    /// The pages it hands on.
    pub(in crate::driver::physical_builder) pages: SchemaRef,
    /// Of the native UnionExec.
    pub(in crate::driver::physical_builder) meta: ExecutorMeta,
}

impl<'a> LoweredUnion<'a> {
    /// The members on its branches.
    pub(super) fn branch_plans(&self) -> Vec<&'a PhysicalPlan> {
        let members = self.branches.iter().flat_map(|(members, _)| members);
        members.map(|(plan, _)| *plan).collect()
    }

    /// As [`LoweredJoin::build`].
    pub(super) fn build(
        self,
        scoped: &crate::StmtContext,
        state: &BuildState,
        boundary: &Arc<Boundary>,
        mut route: RouteStats,
    ) -> Result<(SegmentUnion, RouteStats), DriverError> {
        let mut branches = Vec::with_capacity(self.branches.len());
        for (edge, (members, mut child)) in self.branches.into_iter().enumerate() {
            let edge = u32::try_from(edge).unwrap_or(u32::MAX);
            scope_reads(&mut child, scoped);
            if members.is_empty() {
                // A worker reads each branch into a chunk of its own.
                let chunks = ChildChunks::at_open(ChildChunk::First);
                branches.push(Branch::Native(Arc::new(Mutex::new(BranchReader {
                    native: Source::new(child, chunks, boundary, edge),
                    chunk_tracker: None,
                    opened: false,
                }))));
                continue;
            }
            let (members, with_members) =
                InputMembers::lower(&members, child, self.tasks, scoped, state, boundary, route)?;
            route = with_members;
            branches.push(Branch::Members {
                written: written_columns(members.computed_outputs(), &self.pages),
                members: members.on_edge(edge).opened_by_first_read(),
                open: None,
            });
        }
        let union = SegmentUnion {
            id: self.plan.id(),
            concurrency: self.concurrency.clamp(1, branches.len().max(1)),
            branches,
            tasks: self.tasks,
            pages: self.pages,
            statement: scoped.statement_memory(),
            tracker: None,
            required: Arc::default(),
            read_charge: Arc::default(),
            opened: false,
        };
        Ok((union, route))
    }
}

/// What a branch reads.
enum Branch {
    /// Its child, natively.
    Native(Arc<Mutex<BranchReader>>),
    /// Its segment's members, which read the lowest one's child.
    Members {
        members: InputMembers,
        /// As [`BranchPages::written`].
        written: Arc<[bool]>,
        open: Option<OpenInput>,
    },
}

/// Of each column, whether it is a DECIMAL a member computed.
fn written_columns(computed: &[bool], pages: &SchemaRef) -> Arc<[bool]> {
    let decimal = |field: &Field| {
        DecimalIntermediateLayout::from_arrow_field(field).is_ok_and(|layout| layout.is_some())
    };
    let columns = computed.iter().zip(pages.fields());
    columns
        .map(|(&computed, field)| computed && decimal(field))
        .collect()
}

/// A branch without members of the segment.
struct BranchReader {
    native: Source,
    /// The chunk it reads into.
    chunk_tracker: Option<Arc<tidb_memory::Tracker>>,
    opened: bool,
}

/// A UnionAll of a segment, lowered for one execution over its built
/// branches: what each open of it runs.
pub(super) struct SegmentUnion {
    pub(super) id: i32,
    branches: Vec<Branch>,
    concurrency: usize,
    pub(super) tasks: NonZeroUsize,
    pages: SchemaRef,
    pub(super) statement: crate::StatementMemory,
    /// Of the pages its branches read, over every open.
    tracker: Option<Arc<tidb_memory::Tracker>>,
    /// As `SegmentJoin::required`; a worker fills its own chunk, whatever
    /// the parent asks for.
    pub(super) required: Arc<AtomicUsize>,
    /// The rows read that its next handoff counts as its input.
    pub(super) read_charge: Arc<ReadCharge>,
    opened: bool,
}

impl SegmentUnion {
    /// The I/O lanes its reads take at once.
    pub(super) fn read_lanes(&self) -> usize {
        self.concurrency
    }

    /// Opens the members on its branches; no branch's child yet.
    pub(super) fn open(&mut self) -> Result<(), ExecError> {
        self.opened = true;
        self.tracker
            .get_or_insert_with(|| self.statement.operator_tracker(i64::from(self.id)));
        for branch in &mut self.branches {
            if let Branch::Members { members, open, .. } = branch {
                *open = Some(members.open((0, ChunkCap::Rows(0)))?);
            }
        }
        Ok(())
    }

    /// As `SegmentJoin::begin`.
    pub(super) fn begin(&mut self) {
        for branch in &mut self.branches {
            if let Branch::Members {
                open: Some(open), ..
            } = branch
            {
                open.members.begin_next(InputMeter::uncounted());
            }
        }
    }

    /// What `host`'s run takes of this open.
    pub(super) fn feed(&mut self, host: &RunHost) -> Result<UnionFeed, ExecError> {
        let not_open = || ExecError::internal("a TiForth UnionAll is not open");
        let tracker = self.tracker.clone().ok_or_else(not_open)?;
        let memory = tidb_tiforth_statement::bind_page_on(&self.statement, tracker)
            .map_err(|error| diagnostic(&self.statement, error))?;
        self.read_charge = Arc::default();
        // As `ChargedRows::FirstPage`: the first Next returns with the first
        // chunk, and no other Next has the workers' reads in its input.
        let rows = Arc::new(BranchRows {
            charge: self.read_charge.clone(),
            charged: ChargedRows::FirstPage(AtomicBool::new(false)),
        });
        let mut feed = UnionFeed {
            branches: Vec::with_capacity(self.branches.len()),
            meters: Vec::new(),
            failures: Vec::new(),
            concurrency: self.concurrency,
            tasks: self.tasks,
            memory: memory.clone(),
        };
        for branch in &mut self.branches {
            let (reader, pipes) = match branch {
                Branch::Native(reader) => {
                    let reader = BranchChild::Native {
                        reader: reader.clone(),
                        id: self.id,
                        pages: self.pages.clone(),
                        rows: rows.clone(),
                    };
                    (reader, Vec::new())
                }
                Branch::Members { open, written, .. } => {
                    let open = open.as_mut().ok_or_else(not_open)?;
                    let mut pipes = open.members.take_pipes();
                    pipes.push(Arc::new(BranchPages {
                        schema: self.pages.clone(),
                        written: written.clone(),
                        rows: rows.clone(),
                        memory: memory.clone(),
                    }));
                    feed.failures.push(open.members.failure());
                    feed.meters.extend(open.members.meters().iter().cloned());
                    (BranchChild::Members(open.side_read()), pipes)
                }
            };
            let read = BranchRead {
                child: reader,
                memory: memory.clone(),
                scope: host.reader_scope().clone(),
                waiting: Weak::new(),
            };
            feed.branches.push((read, pipes));
        }
        Ok(feed)
    }

    /// Closes the branches an open read, once its run has joined.
    pub(super) fn close(&mut self) -> Result<(), ExecError> {
        if !std::mem::take(&mut self.opened) {
            return Ok(());
        }
        let mut closed = Ok(());
        for branch in &mut self.branches {
            let result =
                tidb_driver_error::panic_recovery::recover_executor_panic(|| match branch {
                    Branch::Native(reader) => lock(reader).close(),
                    Branch::Members { members, open, .. } => {
                        *open = None;
                        members.close()
                    }
                });
            closed = closed.and(result);
        }
        closed
    }
}

impl BranchReader {
    /// The next page, of `pages`, for the union `id`; the first read opens
    /// the child.
    fn read(
        &mut self,
        id: i32,
        pages: &SchemaRef,
        memory: &HostMemory,
        scope: &ReaderScope,
    ) -> Result<Option<Page>, ExecError> {
        if !std::mem::replace(&mut self.opened, true) {
            self.native
                .open_accounted(&scope.statement, id, &mut self.chunk_tracker)?;
        }
        self.native
            .read(pages, memory, &scope.statement, &scope.outlet, None)
            .map(|read| read.map(|(page, _)| page))
    }

    fn close(&mut self) -> Result<(), ExecError> {
        if !std::mem::take(&mut self.opened) {
            return Ok(());
        }
        self.native.input.take();
        self.native.reader.close()
    }
}

/// The rows the branches hand on, as the union's input.
struct BranchRows {
    charge: Arc<ReadCharge>,
    charged: ChargedRows,
}

impl BranchRows {
    fn count(&self, rows: usize) {
        self.charge.add(self.charged.of(rows), 0);
    }
}

/// The pipe over the top member of a branch: its pages as those of the
/// union, of the same columns. A computed DECIMAL, or one of another layout,
/// becomes the words of the cell its native executor would write.
struct BranchPages {
    schema: SchemaRef,
    /// The columns that are written as such cells.
    written: Arc<[bool]>,
    rows: Arc<BranchRows>,
    memory: HostMemory,
}

impl PipeOperator<TiForthTypes> for BranchPages {
    fn name(&self) -> &str {
        "union branch"
    }

    fn pipe(
        &self,
        _: &TaskContext<TiForthTypes>,
        _: ThreadId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let input = input.ok_or_else(|| ArrowError::host("a union branch pipe has no input"))?;
        self.rows.count(input.len());
        let own = self.schema.fields().iter().map(|field| field.data_type());
        let read = input.page().schema_ref().fields().iter();
        if !self.written.contains(&true) && read.map(|field| field.data_type()).eq(own) {
            return relabelled(&input, &self.schema, "union branch").map(OpOutput::PipeEven);
        }
        let page = input.page().whole()?;
        let mut columns = Vec::with_capacity(page.num_columns());
        for (index, column) in page.columns().iter().enumerate() {
            let write = match self.written[index] {
                true => DecimalWrite::Computed,
                false if column.data_type() == self.schema.field(index).data_type() => {
                    columns.push(column.clone());
                    continue;
                }
                false => DecimalWrite::Original,
            };
            columns.push(tiforth_window_values::decimal_words(
                page.schema_ref().field(index),
                column.as_ref(),
                write,
                &self.memory,
            )?);
        }
        let page = RecordBatch::try_new_with_options(
            self.schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(page.num_rows())),
        )?;
        let output = input
            .with_page(Arc::new(page))
            .map_err(|error| ArrowError::SchemaError(format!("union branch: {error:?}")))?;
        Ok(OpOutput::PipeEven(output))
    }
}

/// What a branch's channel reads.
enum BranchChild {
    Native {
        reader: Arc<Mutex<BranchReader>>,
        /// The union's.
        id: i32,
        pages: SchemaRef,
        rows: Arc<BranchRows>,
    },
    Members(SideRead),
}

/// The branches no worker has taken yet, in their order.
pub(super) type Waiting = Mutex<VecDeque<Weak<host_run::NativeInput<TiForthTypes>>>>;

/// One branch as the run's read service sees it.
struct BranchRead {
    child: BranchChild,
    memory: HostMemory,
    scope: Arc<ReaderScope>,
    waiting: Weak<Waiting>,
}

impl BranchRead {
    /// The branch has ended: its worker takes the next one.
    fn take_next(&self) {
        let Some(waiting) = self.waiting.upgrade() else {
            return;
        };
        let next = lock(&waiting).pop_front().and_then(|next| next.upgrade());
        if let Some(next) = next {
            next.unlimit_reads_beside();
        }
    }
}

impl NativeRead for BranchRead {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        self.read_for(0)
    }

    fn read_for(&mut self, task: usize) -> Result<Option<Page>, ExecError> {
        check(&self.scope.statement)?;
        self.scope.outlet.check_producer()?;
        let page = match &self.child {
            BranchChild::Native {
                reader,
                id,
                pages,
                rows,
            } => {
                let page = lock(reader).read(*id, pages, &self.memory, &self.scope)?;
                page.inspect(|page| rows.count(page.num_rows()))
            }
            BranchChild::Members(read) => read.read(task, None)?,
        };
        if page.is_none() {
            self.take_next();
        }
        Ok(page)
    }
}

/// One open of a UnionAll as its run takes it.
pub(super) struct UnionFeed {
    /// Each branch's reads, and its members' pipes.
    branches: Vec<(BranchRead, Vec<SharedPipeOp<TiForthTypes>>)>,
    /// Of the members on the branches, each branch's from the lowest up.
    meters: Vec<Arc<MemberMeter>>,
    pub(super) failures: Vec<MemberFailure>,
    concurrency: usize,
    tasks: NonZeroUsize,
    pub(super) memory: HostMemory,
}

impl UnionFeed {
    /// The channels of the pipeline that takes the union's rows.
    pub(super) fn build(self, host: &RunHost) -> JoinProbe {
        host.read_in_parallel();
        let waiting: Arc<Waiting> = Arc::default();
        let mut channels = Vec::with_capacity(self.branches.len());
        for (at, (mut read, pipes)) in self.branches.into_iter().enumerate() {
            read.waiting = Arc::downgrade(&waiting);
            let read = Arc::new(Mutex::new(read));
            let source = host.input::<TiForthTypes>("tidb-union-reader", read);
            if at >= self.concurrency {
                source.limit_reads(0);
                lock(&waiting).push_back(Arc::downgrade(&source));
            }
            channels.push(RunChannel { source, pipes });
        }
        JoinProbe {
            channels,
            pipes: Vec::new(),
            tasks: self.tasks.get(),
            parked: Vec::new(),
            ordered: None,
            end: ProbeEnd {
                times: None,
                meters: self.meters,
                _waiting: Some(waiting),
                ordered: None,
            },
        }
    }
}
