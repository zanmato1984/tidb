//! A HashJoin, a MergeJoin, an IndexJoin or an Apply bound for TiForth where its
//! plan is cut (#refine:#202): its mode, keys, conditions and output over its two
//! children's native output, or over what the members of its segment on that
//! side hand it.
//! It holds no statement and no execution state: the outer-row columns and
//! parameters its conditions read are slots each execution supplies the
//! values of.

use super::*;
use std::borrow::Cow;
use tidb_expr::expression::is_eq_cond_from_in;
use tidb_expr::simple_expr::extract_cor_columns;
use tidb_planner_core_operator_physicalop::{PhysicalApply, PhysicalIndexJoin, PhysicalMergeJoin};
use tiforth_functions::scalar::BOOLEAN;
use tiforth_operator::lookup_join::{LookupJoinPlan, LookupJoinTemplate};
use tiforth_operator::merge_join::{MergeJoinExecution, MergeJoinTemplate};
use tiforth_operator::subplan::SubplanLayout;
use tiforth_types::{ErrorCode, HostColumns, SqlKind};

/// Where a parameter's slot was bound from (`ParameterSlots::bind_source`),
/// the order [`JoinNode::condition_lists`] gives the lists in: the outer
/// side's conditions, then each pair condition.
const OUTER_CONDITIONS: usize = 0;
const PAIR_CONDITIONS: usize = 1;

/// `run` over `output` as TiForth declares it.
fn declared<R>(
    output: &MemberOutput,
    run: impl FnOnce(LogicalSchema<'_>) -> R,
) -> Result<R, ErrorCode> {
    let fields = output.logical_fields();
    LogicalSchema::new(&fields)?
        .with_layouts(&output.layouts)
        .map(run)
}

/// Go `OuterFilter`: the conditions of the plan's outer side alone.
struct OuterFilter {
    predicates: Vec<BoundExpression>,
    /// The join outputs a row of this side that fails them, as one with no
    /// match. Otherwise the row leaves the join's input.
    preserved: bool,
}

/// How a join runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::builder::tiforth) enum Algorithm {
    /// `v2`: the native join is V2 (`native_hash_join_uses_v2`).
    Hash { v2: bool },
    /// Over two inputs sorted by the keys, both `descending` or both
    /// ascending.
    Merge { descending: bool },
    /// The host looks up the inner rows of each batch of outer rows, or runs
    /// the inner side for each outer row.
    Lookup,
}

/// A join of the plan as the binder takes it: what Go's builders of a
/// HashJoin, of a MergeJoin, of an IndexJoin and of an Apply read alike.
#[derive(Clone)]
pub(in crate::builder::tiforth) struct JoinNode<'a> {
    source: JoinSource<'a>,
    pub(super) algorithm: Algorithm,
    join_type: JoinType,
    /// The child whose rows are matched, by the plan.
    inner: usize,
    /// The other child builds.
    outer_builds: bool,
    left_keys: &'a [Column],
    right_keys: &'a [Column],
    is_null_eq: &'a [bool],
    left_conditions: &'a [Expression],
    right_conditions: &'a [Expression],
    /// Of an Apply, its equalities too: it has no keys.
    pub(in crate::builder::tiforth) pair_conditions: Cow<'a, [Expression]>,
}

#[derive(Clone, Copy)]
enum JoinSource<'a> {
    Hash(&'a PhysicalHashJoin),
    Merge(&'a PhysicalMergeJoin),
    /// And its inner workers.
    Index(&'a PhysicalIndexJoin, usize),
    Apply(&'a PhysicalApply),
}

/// Whether `plan` is a FULL JOIN, which TiForth does not run.
pub(in crate::builder::tiforth) fn is_full_outer(plan: &PhysicalPlan) -> bool {
    let join_type = match plan {
        PhysicalPlan::HashJoin(join) => join.join_type,
        PhysicalPlan::MergeJoin(join) => join.join_type,
        PhysicalPlan::IndexJoin(join) => join.join_type,
        PhysicalPlan::IndexHashJoin(join) => join.physical_index_join.join_type,
        PhysicalPlan::Apply(apply) => apply.hash_join.join_type,
        _ => return false,
    };
    join_type == JoinType::FullOuter
}

impl<'a> JoinNode<'a> {
    /// `plan` as this execution's native builder would build it; `None` for
    /// any other node, and for a FULL JOIN.
    pub(in crate::builder::tiforth) fn of(
        plan: &'a PhysicalPlan,
        ctx: &crate::StmtContext,
    ) -> Option<Self> {
        let node = match plan {
            PhysicalPlan::HashJoin(join) => Some(Self {
                source: JoinSource::Hash(join),
                algorithm: Algorithm::Hash {
                    v2: uses_hash_join_v2(ctx, join),
                },
                join_type: join.join_type,
                inner: join.inner_child_idx,
                outer_builds: join.use_outer_to_build,
                left_keys: &join.left_join_keys,
                right_keys: &join.right_join_keys,
                is_null_eq: &join.is_null_eq,
                left_conditions: &join.left_conditions,
                right_conditions: &join.right_conditions,
                pair_conditions: Cow::Borrowed(&join.other_conditions),
            }),
            // Go `buildMergeJoin`: only a RIGHT JOIN's inner child is the
            // left one.
            PhysicalPlan::MergeJoin(join) => Some(Self {
                source: JoinSource::Merge(join),
                algorithm: Algorithm::Merge {
                    descending: join.desc,
                },
                join_type: join.join_type,
                inner: usize::from(join.join_type != JoinType::RightOuter),
                outer_builds: false,
                left_keys: &join.left_join_keys,
                right_keys: &join.right_join_keys,
                is_null_eq: &join.is_null_eq,
                left_conditions: &join.left_conditions,
                right_conditions: &join.right_conditions,
                pair_conditions: Cow::Borrowed(&join.other_conditions),
            }),
            PhysicalPlan::IndexJoin(join) => Some(Self::of_index_join(join, ctx)),
            // One that does not keep the order hashes the outer rows of a batch.
            PhysicalPlan::IndexHashJoin(join) => Some(Self {
                outer_builds: !join.keep_outer_order,
                ..Self::of_index_join(&join.physical_index_join, ctx)
            }),
            PhysicalPlan::Apply(apply) => Some(Self::of_apply(apply)),
            _ => None,
        };
        node.filter(|_| !is_full_outer(plan))
    }

    /// Go `buildIndexLookUpJoin`: it matches by its hash keys, where it has
    /// others than those it looks up by.
    fn of_index_join(join: &'a PhysicalIndexJoin, ctx: &crate::StmtContext) -> Self {
        let inner = join.inner_child_idx;
        let (left_keys, right_keys) = match (join.outer_hash_keys.is_empty(), inner) {
            (true, _) => (&join.left_join_keys, &join.right_join_keys),
            (false, 0) => (&join.inner_hash_keys, &join.outer_hash_keys),
            (false, _) => (&join.outer_hash_keys, &join.inner_hash_keys),
        };
        Self {
            source: JoinSource::Index(join, ctx.index_lookup_join_concurrency()),
            algorithm: Algorithm::Lookup,
            join_type: join.join_type,
            inner,
            outer_builds: false,
            left_keys,
            right_keys,
            is_null_eq: &join.is_null_eq,
            left_conditions: &join.left_conditions,
            right_conditions: &join.right_conditions,
            pair_conditions: Cow::Borrowed(&join.other_conditions),
        }
    }

    /// Go `buildApply`.
    fn of_apply(apply: &'a PhysicalApply) -> Self {
        let join = &apply.hash_join;
        let equalities = join
            .equal_conditions
            .iter()
            .chain(&join.na_equal_conditions);
        let equalities = equalities.cloned().map(Expression::ScalarFunction);
        Self {
            source: JoinSource::Apply(apply),
            algorithm: Algorithm::Lookup,
            join_type: join.join_type,
            inner: join.inner_child_idx,
            outer_builds: false,
            left_keys: &[],
            right_keys: &[],
            is_null_eq: &[],
            left_conditions: &join.left_conditions,
            right_conditions: &join.right_conditions,
            pair_conditions: equalities
                .chain(join.other_conditions.iter().cloned())
                .collect(),
        }
    }

    pub(super) fn hash_join(&self) -> Option<&'a PhysicalHashJoin> {
        match self.source {
            JoinSource::Hash(join) => Some(join),
            JoinSource::Merge(_) | JoinSource::Index(..) | JoinSource::Apply(_) => None,
        }
    }

    pub(in crate::builder::tiforth) fn index_join(&self) -> Option<&'a PhysicalIndexJoin> {
        match self.source {
            JoinSource::Index(join, _) => Some(join),
            JoinSource::Hash(_) | JoinSource::Merge(_) | JoinSource::Apply(_) => None,
        }
    }

    pub(in crate::builder::tiforth) fn apply(&self) -> Option<&'a PhysicalApply> {
        match self.source {
            JoinSource::Apply(apply) => Some(apply),
            JoinSource::Hash(_) | JoinSource::Merge(_) | JoinSource::Index(..) => None,
        }
    }

    /// The conditions of the plan's inner side alone.
    pub(in crate::builder::tiforth) fn inner_conditions(&self) -> &'a [Expression] {
        if self.inner == 0 {
            self.left_conditions
        } else {
            self.right_conditions
        }
    }

    /// The conditions of the plan's outer side alone.
    pub(in crate::builder::tiforth) fn outer_conditions(&self) -> &'a [Expression] {
        if self.inner == 0 {
            self.right_conditions
        } else {
            self.left_conditions
        }
    }

    pub(in crate::builder::tiforth) fn inner(&self) -> usize {
        self.inner
    }

    /// The other child, whose rows the plan's join keeps where it is an outer
    /// one.
    pub(in crate::builder::tiforth) fn outer(&self) -> usize {
        usize::from(self.inner == 0)
    }

    /// The collation the keys at `index` compare under, where the plan
    /// derives one: a HashJoin's equality, a MergeJoin's `CompareFuncs`.
    fn key_collation(&self, index: usize) -> Option<tidb_charset::Collation> {
        match self.source {
            JoinSource::Hash(join) => join
                .equal_conditions
                .get(index)
                .map(|equality| equality.derived_collation()),
            JoinSource::Merge(join) => match join.compare_funcs.get(index)? {
                tidb_expr::builtin_compare::CompareFunc::String(collation) => Some(*collation),
                _ => None,
            },
            // Go `buildIndexLookUpJoin`: the inner key's.
            JoinSource::Index(..) => {
                let keys = [self.left_keys, self.right_keys][self.inner];
                let ty = keys.get(index)?.ret_type.as_ref()?;
                (ty.eval_type() == tidb_datatype::EvalType::String).then(|| ty.collation())
            }
            JoinSource::Apply(_) => None,
        }
    }

    /// The tasks it runs on, as the native join its workers. Go's
    /// `MergeJoinExec` and `NestedLoopApplyExec` have none. Those of a parallel
    /// Apply run its inner side only.
    fn tasks(&self) -> TaskPlan {
        match (self.source, self.algorithm) {
            (JoinSource::Hash(join), Algorithm::Hash { v2 }) => {
                tiforth_tasks(NativeWorkers::HashJoin {
                    concurrency: join.concurrency,
                    v2,
                })
            }
            (JoinSource::Index(_, concurrency), _) => {
                let mut tasks = tiforth_tasks(NativeWorkers::IndexJoin { concurrency });
                tasks.ordered &= !self.outer_builds;
                tasks
            }
            _ => tiforth_tasks(NativeWorkers::Serial),
        }
    }

    /// The lists its conditions are bound from.
    pub(in crate::builder::tiforth) fn condition_lists(&self) -> Vec<&[Expression]> {
        std::iter::once(self.outer_conditions())
            .chain(self.pair_conditions.chunks(1))
            .collect()
    }
}

/// The core join of a binding, for one build of the executor.
#[derive(Clone)]
pub(super) enum JoinTemplate {
    Hash(Arc<HashJoinTemplate>),
    Merge(Arc<MergeJoinTemplate>),
    Lookup(Arc<LookupJoinTemplate>),
}

/// One child of the join.
pub(super) struct JoinInput {
    /// The child's plan id.
    pub(super) id: i32,
    /// The child's pages as natively read, or as the member of the segment
    /// on this side hands them on.
    pub(super) pages: SchemaRef,
    /// The pages the join reads: `pages`, with the flag column of a
    /// preserved side's conditions.
    joined: SchemaRef,
    read: MemberOutput,
    /// `joined`, as the join declares it.
    logical: MemberOutput,
    filter: Option<OuterFilter>,
    /// The first key's column.
    pub(super) key: Option<usize>,
    /// The child is a member of the segment.
    pub(super) members: bool,
}

impl JoinInput {
    /// The flag column's slot.
    fn flag(&self) -> Option<usize> {
        self.filter
            .as_ref()
            .filter(|filter| filter.preserved)
            .map(|_| self.pages.fields().len())
    }

    /// Whether TiForth computed `column`, in a member on this side.
    pub(super) fn computed(&self, column: usize) -> bool {
        self.read.computed[column]
    }

    /// Whether `child` produces the columns the cut bound.
    pub(super) fn reads(&self, child: &dyn Executor) -> bool {
        input_fields(child).is_some_and(|fields| {
            fields
                .iter()
                .map(|field| field.sql_type)
                .eq(self.read.fields.iter().map(|(_, ty)| *ty))
        })
    }

    /// The conditions of this side alone, compiled for one build of the
    /// join, and whether its rows stay with a flag.
    pub(super) fn filter(
        &self,
    ) -> Result<Option<(Arc<selection_pipe::SelectionPlan>, bool)>, String> {
        let Some(filter) = &self.filter else {
            return Ok(None);
        };
        declared(&self.read, |input| {
            selection_pipe::SelectionPlan::compile(&filter.predicates, input)
        })
        .map_err(|error| format!("{error:?}"))?
        .map(|plan| Some((plan, filter.preserved)))
        .map_err(|error| error.to_string())
    }
}

/// A condition on a pair of rows, over the columns it reads.
struct BoundPair {
    columns: Box<[InputColumn]>,
    input: MemberOutput,
    root: BoundExpression,
    null: NullCondition,
}

impl BoundPair {
    /// Its columns are where `place` finds them.
    fn condition(
        &self,
        place: impl Fn(InputColumn) -> InputColumn,
    ) -> Result<PairCondition, String> {
        let columns = self.columns.iter().map(|&column| place(column)).collect();
        let predicate = declared(&self.input, |input| {
            JoinPredicate::from_bound(columns, input, self.root.clone())
        })
        .map_err(|error| format!("{error:?}"))?
        .map_err(|error| format!("{error:?}"))?;
        Ok(PairCondition {
            predicate,
            null: self.null,
        })
    }
}

/// A join the cut bound.
pub(in crate::builder::tiforth) struct PlannedJoin {
    mode: JoinMode,
    build: BuildSide,
    /// The inner child of the plan's join: the one that is looked up, if this
    /// is a lookup join.
    pub(super) inner: usize,
    /// It looks up for a batch of outer rows at a time: an IndexJoin.
    batches: bool,
    pub(super) inputs: [JoinInput; 2],
    keys: Box<[JoinKey]>,
    /// In the plan's order.
    pairs: Vec<BoundPair>,
    output: Box<[OutputColumn]>,
    /// The rows the host receives, with the plan's nullability of each
    /// output (docs/requirements.md#declared-not-null-at-host-receipt).
    pub(super) output_schema: SchemaRef,
    pub(super) slots: RuntimeSlots,
    pub(super) tasks: TaskPlan,
    pub(super) algorithm: Algorithm,
    /// A MergeJoin in the workers of a Shuffle: Sorts split its inputs among
    /// its tasks, and it has several.
    pub(super) shuffled: bool,
    /// The outer columns by which an IndexJoin looks its inner rows up, or that an
    /// Apply runs its inner side with.
    pub(super) parameters: Box<[usize]>,
}

/// What the inputs of a join keep in their chunks ([`PlannedJoin::kept`]).
pub(super) struct KeptColumns {
    sides: [KeptSide; 2],
    /// The outputs that are columns the join reads.
    read: Vec<usize>,
    /// All outputs, as the host receives them, and their schema.
    outputs: Vec<OutputColumn>,
    schema: SchemaRef,
}

/// What stands around a join whose inputs may keep columns.
#[derive(Clone, Copy, Default)]
pub(super) struct Surroundings<'a> {
    /// The join's outputs in the order in which a Projection above it, which
    /// computes nothing, hands them on.
    pub(super) order: Option<&'a [usize]>,
    /// Of each side whether its members are Selections only
    /// ([`members::only_selects`]).
    pub(super) selects: [bool; 2],
}

struct KeptSide {
    /// The columns that the join reads: those of its keys and conditions. The
    /// input's pages have only these, unless it keeps nothing.
    read: Vec<usize>,
    /// Each other output of this side, and its column of the input.
    kept: Vec<(usize, usize)>,
}

impl KeptColumns {
    /// `column` in the pages that the join reads.
    fn place(&self, InputColumn { side, slot }: InputColumn) -> InputColumn {
        let slot = self.slot(usize::from(side == BuildSide::Right), slot);
        InputColumn { side, slot }
    }

    /// Where the pages of input `side` have its column `slot`, which the join reads.
    pub(super) fn slot(&self, side: usize, slot: usize) -> usize {
        let KeptSide { read, kept } = &self.sides[side];
        match kept.is_empty() {
            true => slot,
            false => read.binary_search(&slot).expect("a column the join reads"),
        }
    }

    /// The pages of input `side` that the join reads, where the members' have the
    /// schema `pages`.
    pub(super) fn pages(&self, side: usize, pages: &SchemaRef) -> SchemaRef {
        let KeptSide { read, kept } = &self.sides[side];
        match kept.is_empty() {
            true => pages.clone(),
            false => Arc::new(pages.project(read).expect("columns of the input")),
        }
    }

    /// What the join's pages do not have, whose input `build` it builds from. They
    /// name the rows of the probe input first.
    pub(super) fn output(self, build: usize) -> KeptOutput {
        let mut sources = self.sides.map(|side| side.kept);
        sources.rotate_left(1 - build);
        KeptOutput {
            sources: sources
                .into_iter()
                .filter(|kept| !kept.is_empty())
                .collect(),
            read: self.read,
        }
    }
}

/// The core join's mode, and the plan's inner child where the join type
/// fixes it.
fn join_mode(join_type: JoinType, outer_builds: bool) -> (JoinMode, Option<usize>) {
    let mode = |probes, builds| if outer_builds { builds } else { probes };
    match join_type {
        JoinType::Inner => (JoinMode::Inner, None),
        JoinType::LeftOuter => (mode(JoinMode::ProbeOuter, JoinMode::BuildOuter), Some(1)),
        JoinType::RightOuter => (mode(JoinMode::ProbeOuter, JoinMode::BuildOuter), Some(0)),
        JoinType::Semi => (mode(JoinMode::Semi, JoinMode::BuildSemi), Some(1)),
        JoinType::AntiSemi => (mode(JoinMode::Anti, JoinMode::BuildAnti), Some(1)),
        JoinType::LeftOuterSemi => (mode(JoinMode::Mark, JoinMode::BuildMark), Some(1)),
        JoinType::AntiLeftOuterSemi => (mode(JoinMode::AntiMark, JoinMode::BuildAntiMark), Some(1)),
        JoinType::FullOuter => unreachable!("a FULL JOIN is no `JoinNode`"),
    }
}

/// The conditions of a join resolved against what its children produce: the
/// outer side's against that child's schema, the pairs' against both.
pub(in crate::builder::tiforth) struct ResolvedConditions {
    pub(in crate::builder::tiforth) outer: Vec<Expression>,
    pub(in crate::builder::tiforth) pairs: Vec<Expression>,
}

/// The slot of the key `column` in `input`, and the type the join compares
/// it as, as Go's builder types it: the child's column with the key's flags,
/// under `collation`, the equality's own. An ENUM that the planner compares
/// with an integer has the flag that makes it its number.
fn key_side(
    input: &BaseExecutorV2,
    column: &Column,
    collation: Option<tidb_charset::Collation>,
) -> Option<(usize, SqlType)> {
    let slot = crate::builder::position_in_child(column, input.schema())
        .or_impossible("hashjoin.input.key_not_column")?;
    let flags = column
        .ret_type
        .as_ref()
        .or_decline_as("R24", "input.field_type")?
        .flags();
    let ty = tiforth_binding::column_declaration(&input.ret_field_types()[slot]);
    let mut ty = ty.clone().with_flags(flags);
    if let Some(collation) = collation {
        ty = ty.with_collation(collation);
    }
    Some((
        slot,
        tiforth_binding::compared_type(&ty).or_decline_as("R24", "input.field_type")?,
    ))
}

/// The key that compares the columns `[left, right]` of `inputs`.
fn join_key(
    inputs: [&BaseExecutorV2; 2],
    [left, right]: [&Column; 2],
    collation: Option<tidb_charset::Collation>,
    equality: KeyEquality,
) -> Option<JoinKey> {
    let (left, left_type) = key_side(inputs[0], left, collation)?;
    let (right, right_type) = key_side(inputs[1], right, collation)?;
    Some(JoinKey {
        left,
        right,
        equality,
        collation: None,
        types: Some([left_type, right_type]),
    })
}

/// The columns of `output` as `reads` lay them out: the column of `output`
/// at each index is that slot of one of them, or none's.
fn laid_out<'a>(
    output: &mut MemberOutput,
    columns: impl Iterator<Item = Option<(&'a MemberOutput, usize)>>,
) {
    let mut layouts = output.layouts.clone();
    // No layouts at all are the default ones.
    layouts.resize(output.fields.len(), PhysicalLayout::default());
    for (index, column) in columns.enumerate() {
        let Some((read, slot)) = column else { continue };
        layouts[index] = read.layouts.get(slot).copied().unwrap_or_default();
        output.computed[index] = read.computed[slot];
    }
    output.layouts = layouts;
}

/// The join `plan`, seen as `join`, bound over its children's native output,
/// `inputs`, or what the member of its segment on a side, in `sides`, hands
/// it; its conditions read `slots`. `None` where a check declines, which
/// notes why. An error is a malformed plan's, and the statement fails with
/// it.
pub(in crate::builder::tiforth) fn plan_join(
    plan: &PhysicalPlan,
    join: &JoinNode<'_>,
    inputs: [&BaseExecutorV2; 2],
    sides: [Option<MemberOutput>; 2],
    mut conditions: ResolvedConditions,
    ctx: &crate::StmtContext,
    mut slots: RuntimeSlots,
) -> Option<Result<PlannedJoin, DriverError>> {
    let (mode, fixed_inner) = join_mode(join.join_type, join.outer_builds);
    let inner = join.inner;
    if inner > 1 || fixed_inner.is_some_and(|fixed| fixed != inner) {
        return tiforth_routes::impossible("hashjoin.inner_child");
    }
    // Go's builders refuse conditions on the inner side alone, but for an
    // Apply's, by which the host selects the rows of each run.
    if !join.inner_conditions().is_empty() && join.apply().is_none() {
        return tiforth_routes::impossible("hashjoin.inner_conditions");
    }
    let outer = 1 - inner;
    let build = if inner ^ usize::from(join.outer_builds) == 0 {
        BuildSide::Left
    } else {
        BuildSide::Right
    };
    if let Some(apply) = join.apply() {
        // Its conditions are bound once for all outer rows, and those of its
        // inner side keep their cells in every worker. Whatever the planner
        // gives them reads its own outer row as a plain column.
        let own = |column: &tidb_expr::column::CorrelatedColumn| {
            let columns = apply.outer_schema.iter();
            columns
                .map(|own| own.column.unique_id)
                .any(|own| own == column.column.unique_id)
        };
        let mut conditions = (conditions.outer.iter())
            .chain(&conditions.pairs)
            .chain(join.inner_conditions());
        if conditions.any(|condition| extract_cor_columns(condition).iter().any(own)) {
            return tiforth_routes::impossible("hashjoin.correlated_condition");
        }
    }
    let members = sides.each_ref().map(Option::is_some);
    let read = |side: usize, member: Option<MemberOutput>| {
        let input = inputs[side];
        member.or_else(|| MemberOutput::of_input(input))
    };
    let [left, right] = sides;
    let [left, right] = [read(0, left)?, read(1, right)?];

    // The keys, in Go's order: the equalities, then the null-aware ones.
    let mut keys = Vec::new();
    if join.left_keys.len() != join.right_keys.len() {
        return tiforth_routes::impossible("hashjoin.key_count");
    }
    for (index, columns) in join.left_keys.iter().zip(join.right_keys).enumerate() {
        let equality = if join.is_null_eq.get(index).copied().unwrap_or(false) {
            KeyEquality::NullSafe
        } else {
            KeyEquality::Equal
        };
        keys.push(join_key(
            inputs,
            columns.into(),
            join.key_collation(index),
            equality,
        )?);
    }
    let null_aware = join.hash_join().map(|join| &join.na_equal_conditions[..]);
    for equality in null_aware.unwrap_or_default() {
        let [Expression::Column(left), Expression::Column(right)] = equality.get_args() else {
            return tiforth_routes::impossible("hashjoin.null_aware_key");
        };
        let collation = Some(equality.derived_collation());
        keys.push(join_key(inputs, [left, right], collation, KeyEquality::In)?);
    }
    let first_keys = keys
        .first()
        .map_or([None; 2], |key| [Some(key.left), Some(key.right)]);

    let reads = [left, right];
    let mut filter = if conditions.outer.is_empty() {
        None
    } else {
        let preserved = !matches!(join.join_type, JoinType::Inner | JoinType::Semi);
        match bind_outer_filter(&reads[outer], &mut conditions.outer, &mut slots)? {
            Ok(predicates) => Some(OuterFilter {
                predicates,
                preserved,
            }),
            Err(error) => return Some(Err(error)),
        }
    };
    let pairs = conditions
        .pairs
        .iter_mut()
        .enumerate()
        .map(|(index, condition)| bind_pair(join, inputs, &reads, condition, index, &mut slots))
        .collect::<Option<Result<Vec<_>, _>>>()?;
    let pairs = match pairs {
        Ok(pairs) => pairs,
        Err(error) => return Some(Err(error)),
    };

    let mut joined = Vec::with_capacity(2);
    for (side, read) in reads.into_iter().enumerate() {
        let pages = declared(&read, page_schema)
            .ok()
            .or_decline_as("R24", "input.field_type")?;
        let mut logical = read.clone();
        let filter = filter.take_if(|_| side == outer);
        let flagged = filter.as_ref().is_some_and(|filter| filter.preserved);
        if flagged {
            logical.fields.push(("selected".to_owned(), BOOLEAN));
            // No layouts at all are the default ones.
            if !logical.layouts.is_empty() {
                logical.layouts.push(PhysicalLayout::default());
            }
            logical.computed.push(false);
        }
        joined.push(JoinInput {
            id: plan.children().get(side)?.id(),
            joined: if flagged {
                selection_pipe::SelectionPipe::flagged_schema(&pages)
            } else {
                pages.clone()
            },
            pages,
            read,
            logical,
            filter,
            key: first_keys[side],
            members: members[side],
        });
    }
    let inputs_bound: [JoinInput; 2] = joined.try_into().ok()?;
    let (output, output_schema) = bind_output(plan, join, inputs, &inputs_bound)?;
    let mut planned = PlannedJoin {
        mode,
        build,
        inner,
        batches: join.index_join().is_some(),
        inputs: inputs_bound,
        keys: keys.into(),
        pairs,
        output,
        output_schema,
        slots,
        tasks: join.tasks(),
        algorithm: join.algorithm,
        shuffled: false,
        parameters: Box::default(),
    };
    if let Some(index_join) = join.index_join() {
        // The arguments of the bounds past its keys read any outer column.
        let bounds = index_join.compare_filters.as_ref();
        planned.parameters = if bounds.is_some_and(|bounds| !bounds.args.is_empty()) {
            (0..planned.inputs[outer].pages.fields().len()).collect()
        } else {
            let slots = planned.keys.iter().map(|key| [key.left, key.right][outer]);
            let slots: std::collections::BTreeSet<_> = slots.collect();
            slots.into_iter().collect()
        };
    }
    if let Some(apply) = join.apply() {
        let width = planned.inputs[outer].pages.fields().len();
        let slot = |column: &tidb_expr::column::CorrelatedColumn| {
            usize::try_from(column.column.index)
                .ok()
                .filter(|slot| *slot < width)
        };
        let parameters = apply.outer_schema.iter().map(slot).collect::<Option<_>>();
        planned.parameters = parameters.or_impossible("hashjoin.parameter")?;
    }
    // The core join decides here whether it takes the key types, the mode
    // and the conditions, so that no execution finds out.
    let spillable = ctx.statement_memory().tmp_storage_on_oom();
    match planned.template(NonZeroUsize::MIN, spillable, None) {
        Ok(_) => Some(Ok(planned)),
        Err(error) => {
            sql_proof_trace!("TiForth experimental SQL join declined {error}");
            tiforth_routes::impossible("hashjoin.core_plan")
        }
    }
}

/// `conditions` bound over `input`; a refusal is noted, or fails the
/// statement where no plan leads to it.
fn attach(
    conditions: &mut [Expression],
    input: LogicalSchema<'_>,
    source: usize,
    slots: &mut RuntimeSlots,
) -> Option<Result<Vec<BoundExpression>, DriverError>> {
    slots.parameters.bind_source(source);
    let options = tiforth_binding::AttachOptions {
        functions: Some(&tiforth_sql_functions::FUNCTIONS),
        correlated: slots.correlated.as_mut(),
        parameters: Some(&mut slots.parameters),
        ..tiforth_binding::AttachOptions::default()
    };
    match tiforth_binding::attach(conditions, input, options) {
        Ok((bound, _)) => Some(Ok(bound)),
        Err(refusal) => {
            if let Err(error) = tiforth_routes::note_refusal("hashjoin", &refusal) {
                return Some(Err(error.into()));
            }
            tiforth_routes::report_fallback("HashJoin", refusal);
            None
        }
    }
}

/// The conditions of the outer side alone, run on every page of it as a
/// Selection's.
fn bind_outer_filter(
    read: &MemberOutput,
    conditions: &mut [Expression],
    slots: &mut RuntimeSlots,
) -> Option<Result<Vec<BoundExpression>, DriverError>> {
    let bound = declared(read, |input| {
        attach(conditions, input, OUTER_CONDITIONS, slots)
    })
    .or_decline_as("R24", "input.field_type")??;
    match bound {
        Ok(bound) => bound
            .into_iter()
            .map(predicate_truth)
            .collect::<Result<_, _>>()
            .or_impossible("hashjoin.predicate_truth")
            .map(Ok),
        Err(error) => Some(Err(error)),
    }
}

/// The pair `condition`, the plan's `index`th.
///
/// Go evaluates them in order and stops at the first that is FALSE, or NULL
/// but for an equality an IN produced (`EvalBool`, `IsEQCondFromIn`): a NULL
/// of that one makes the pair UNKNOWN once no other rules it out. A join that
/// outputs pairs, and a semi join, take UNKNOWN as FALSE.
fn bind_pair(
    join: &JoinNode<'_>,
    inputs: [&BaseExecutorV2; 2],
    reads: &[MemberOutput; 2],
    condition: &mut Expression,
    index: usize,
    slots: &mut RuntimeSlots,
) -> Option<Result<BoundPair, DriverError>> {
    let marks_unknown = matches!(
        join.join_type,
        JoinType::AntiSemi | JoinType::LeftOuterSemi | JoinType::AntiLeftOuterSemi
    );
    let null = if marks_unknown && is_eq_cond_from_in(condition) {
        NullCondition::Unknown
    } else {
        NullCondition::NoMatch
    };
    // The columns it reads, of the left child's and then the right's; its
    // caller resolved each.
    let condition = std::slice::from_mut(condition);
    let mut used = tidb_expr::simple_expr::extract_columns_from_expressions(condition, None)
        .iter()
        .map(|column| usize::try_from(column.index).expect("a resolved column"))
        .collect::<Vec<_>>();
    used.sort_unstable();
    used.dedup();
    // The core evaluates a pair as a page of one row, which needs a column.
    let width = inputs[0].schema().len();
    if used.is_empty() {
        if width + inputs[1].schema().len() == 0 {
            return tiforth_routes::impossible("hashjoin.core_plan");
        }
        used.push(0);
    }
    let columns: Box<[InputColumn]> = used
        .into_iter()
        .map(|slot| match slot.checked_sub(width) {
            Some(slot) => InputColumn::right(slot),
            None => InputColumn::left(slot),
        })
        .collect();
    let (schema, types): (Vec<_>, Vec<_>) = columns
        .iter()
        .map(|column| {
            let input = inputs[usize::from(column.side == BuildSide::Right)];
            let own = input.schema().columns[column.slot].clone();
            let name = own.orig_name.to_string();
            (
                own,
                (
                    name,
                    FieldType::clone(&input.ret_field_types()[column.slot]),
                ),
            )
        })
        .unzip();
    let schema = Schema::new(schema);
    let mut input = MemberOutput::of_types(&types)?;
    let read = |column: &InputColumn| {
        let side = usize::from(column.side == BuildSide::Right);
        Some((&reads[side], column.slot))
    };
    laid_out(&mut input, columns.iter().map(read));
    if let Err(error) = resolve_by_identity_or_bound_position(&mut condition[0], &schema) {
        return Some(Err(error));
    }
    let bound = declared(&input, |input| {
        attach(condition, input, PAIR_CONDITIONS + index, slots)
    })
    .or_decline_as("R24", "input.field_type")??;
    let [root] = match bound {
        Ok(bound) => <[BoundExpression; 1]>::try_from(bound).ok()?,
        Err(error) => return Some(Err(error)),
    };
    Some(Ok(BoundPair {
        columns,
        input,
        root: predicate_truth(root).or_impossible("hashjoin.predicate_truth")?,
        null,
    }))
}

/// The columns the join outputs, and the schema the host receives them
/// under: the plan's nullability, and nullable on the side an outer join
/// extends with NULL.
fn bind_output(
    plan: &PhysicalPlan,
    join: &JoinNode<'_>,
    metas: [&BaseExecutorV2; 2],
    inputs: &[JoinInput; 2],
) -> Option<(Box<[OutputColumn]>, SchemaRef)> {
    let [left, right] = metas.map(BaseExecutorV2::schema);
    let offsets = physical_join_output_offsets(plan, join.join_type, left, right)
        .or_impossible("hashjoin.output.offsets")?;
    let declared = plan_schema(plan).or_impossible("hashjoin.output.schema")?;
    if declared.columns.len() != offsets.len() {
        return tiforth_routes::impossible("hashjoin.output.schema");
    }
    let marks = matches!(
        join.join_type,
        JoinType::LeftOuterSemi | JoinType::AntiLeftOuterSemi
    );
    let extended = match join.join_type {
        JoinType::LeftOuter => Some(BuildSide::Right),
        JoinType::RightOuter => Some(BuildSide::Left),
        _ => None,
    };
    let mut output = Vec::with_capacity(offsets.len());
    let mut fields = Vec::with_capacity(offsets.len());
    for (offset, column) in offsets.into_iter().zip(&declared.columns) {
        if marks && offset == left.len() {
            output.push(OutputColumn::Match);
            fields.push(Field::new("match", DataType::Int8, true));
            continue;
        }
        let input = match offset.checked_sub(left.len()) {
            Some(slot) => InputColumn::right(slot),
            None => InputColumn::left(offset),
        };
        let pages = &inputs[usize::from(input.side == BuildSide::Right)].pages;
        let field = pages
            .fields()
            .get(input.slot)
            .or_impossible("hashjoin.output.schema")?;
        let nullable =
            extended == Some(input.side) || column.ret_type.as_deref().is_none_or(nullable);
        output.push(OutputColumn::Input(input));
        fields.push(field.as_ref().clone().with_nullable(nullable));
    }
    Some((output.into(), Arc::new(ArrowSchema::new(fields))))
}

impl PlannedJoin {
    pub(in crate::builder::tiforth) fn build_index(&self) -> usize {
        usize::from(self.build == BuildSide::Right)
    }

    /// What its inputs keep in their chunks, if that pays (#refine:#377): the
    /// outputs that the join does not read. It hands them on by their rows, and they
    /// are copied once, into the parent's chunk. A copy from the rows of many chunks
    /// costs more than one of integers through Arrow, but less than a conversion of
    /// any other type, there and back.
    pub(super) fn kept(&self, around: Surroundings<'_>) -> Option<KeptColumns> {
        let inputs = &self.inputs;
        // Only the columns of a TiDB chunk can stay, which Selections hand on, and
        // an outer side's own conditions are bound over all of its columns.
        let whole = |(input, selects): (&JoinInput, bool)| {
            input.members && !selects || input.filter.is_some()
        };
        let pairs = matches!(
            self.mode,
            JoinMode::Inner | JoinMode::ProbeOuter | JoinMode::BuildOuter
        );
        let hashes = matches!(self.algorithm, Algorithm::Hash { .. });
        if !hashes || !pairs || inputs.iter().zip(around.selects).any(whole) {
            return None;
        }
        let (outputs, schema) = match around.order {
            Some(order) => (
                order.iter().map(|&at| self.output[at].clone()).collect(),
                self.host_output_of(order).0,
            ),
            None => (self.output.to_vec(), self.output_schema.clone()),
        };
        let mut sides = [BuildSide::Left, BuildSide::Right].map(|side| {
            let keys = self.keys.iter().map(|key| match side {
                BuildSide::Left => key.left,
                BuildSide::Right => key.right,
            });
            let columns = self.pairs.iter().flat_map(|pair| &pair.columns);
            let columns = columns.filter(|column| column.side == side);
            let slots: std::collections::BTreeSet<_> =
                keys.chain(columns.map(|column| column.slot)).collect();
            KeptSide {
                read: slots.into_iter().collect(),
                kept: Vec::new(),
            }
        });
        let (mut read, mut pays) = (Vec::new(), false);
        for (at, column) in outputs.iter().enumerate() {
            let OutputColumn::Input(InputColumn { side, slot }) = *column else {
                return None;
            };
            let input = usize::from(side == BuildSide::Right);
            if sides[input].read.contains(&slot) {
                read.push(at);
                continue;
            }
            sides[input].kept.push((at, slot));
            pays |= !matches!(
                inputs[input].logical.fields[slot].1.kind,
                SqlKind::Signed { .. }
                    | SqlKind::Unsigned { .. }
                    | SqlKind::Boolean
                    | SqlKind::Year { .. }
                    | SqlKind::Float32
                    | SqlKind::Float64
            );
        }
        pays.then_some(KeptColumns {
            sides,
            read,
            outputs,
            schema,
        })
    }

    /// The reader of input `side`, whose columns have the types `types`, if it
    /// keeps any of them. Its chunks are the join's memory, `tracker`.
    pub(super) fn keep_input(
        &self,
        kept: &KeptColumns,
        side: usize,
        types: &[FieldType],
        statement: &crate::StatementMemory,
        tracker: &Arc<tidb_memory::Tracker>,
    ) -> Result<Option<KeptInput>, ArrowError> {
        let KeptSide { read, kept } = &kept.sides[side];
        if kept.is_empty() {
            return Ok(None);
        }
        let builds = side == self.build_index();
        let nullable = match self.mode {
            JoinMode::ProbeOuter => builds,
            JoinMode::BuildOuter => !builds,
            _ => false,
        };
        let (types, tracker) = (types.to_vec(), tracker.clone());
        Ok(Some(KeptInput {
            slots: read.clone(),
            schema: Arc::new(self.inputs[side].pages.project(read)?),
            native: read.iter().map(|&at| types[at].clone()).collect(),
            columns: ChunkColumns::of_join(types, statement, tracker, nullable, read.clone()),
            lent: !builds,
        }))
    }

    /// The core join for one build of the executor, with output pages of
    /// `output_rows` rows. Its inputs keep what `kept` says, in these columns.
    pub(super) fn template(
        &self,
        output_rows: NonZeroUsize,
        spillable: bool,
        kept: Option<(&KeptColumns, [Option<Arc<dyn HostColumns>>; 2])>,
    ) -> Result<JoinTemplate, String> {
        let (kept, columns) = kept.unzip();
        let place = |column| kept.map_or(column, |kept| kept.place(column));
        // The columns of input `side` that its pages have, unless they have all.
        let read = |side: usize| {
            let side = &kept?.sides[side];
            (!side.kept.is_empty()).then_some(&side.read[..])
        };
        let schema = |side: usize| match read(side) {
            Some(read) => (self.inputs[side].joined.project(read).map(Arc::new))
                .map_err(|error| error.to_string()),
            None => Ok(self.inputs[side].joined.clone()),
        };
        let layout = |side: usize| {
            let logical = &self.inputs[side].logical;
            let logical = match read(side) {
                Some(read) => Cow::Owned(logical.project(read)),
                None => Cow::Borrowed(logical),
            };
            declared(&logical, RecordBatchLayout::new).map_err(|error| format!("{error:?}"))
        };
        // TiForth's output over its nullable inputs: every column is nullable. The
        // host receives it under `output_schema`.
        let output_schema = kept.map_or(&self.output_schema, |kept| &kept.schema);
        let output_schema = with_plan_nullability(output_schema, std::iter::repeat(true));
        let of_input = |&column: &OutputColumn| match column {
            OutputColumn::Input(column) => OutputColumn::Input(place(column)),
            OutputColumn::Match => OutputColumn::Match,
        };
        let (output, output_schema) = match kept {
            Some(KeptColumns { read, outputs, .. }) => (
                read.iter().map(|&at| of_input(&outputs[at])).collect(),
                (output_schema.project(read)).map_err(|error| error.to_string())?,
            ),
            None => (self.output.clone(), output_schema),
        };
        let keys = self.keys.iter().map(|key| JoinKey {
            left: place(InputColumn::left(key.left)).slot,
            right: place(InputColumn::right(key.right)).slot,
            ..*key
        });
        let [left, right] = &self.inputs;
        let plan = HashJoinPlan {
            mode: self.mode,
            build_side: self.build,
            inputs: [schema(0)?, schema(1)?],
            keys: keys.collect(),
            conditions: JoinConditions {
                left_filter: left.flag(),
                right_filter: right.flag(),
                pairs: self
                    .pairs
                    .iter()
                    .map(|pair| pair.condition(place))
                    .collect::<Result<_, _>>()?,
                declared_inputs: [layout(0)?, layout(1)?],
            },
            output,
            output_schema: Arc::new(output_schema),
        };
        let failed = |error: tiforth_operator::hash_join::HashJoinError| format!("{error:?}");
        if let Algorithm::Merge { descending } = self.algorithm {
            let execution = MergeJoinExecution {
                tasks: self.tasks.tasks,
                output_rows,
            };
            return MergeJoinTemplate::bind(plan, descending, execution)
                .map(|template| JoinTemplate::Merge(Arc::new(template)))
                .map_err(failed);
        }
        if self.algorithm == Algorithm::Lookup {
            let subplan = self.subplan().map_err(|error| error.to_string())?;
            return LookupJoinTemplate::bind(LookupJoinPlan {
                batches: self.batches,
                looked_up: match self.inner {
                    0 => BuildSide::Left,
                    _ => BuildSide::Right,
                },
                join: plan,
                parameters: self.parameters.clone(),
                subplan,
                output_rows,
            })
            .map(|template| JoinTemplate::Lookup(Arc::new(template)))
            .map_err(failed);
        }
        let execution = HashJoinExecution {
            build_tasks: self.tasks.build_tasks,
            probe_tasks: self.tasks.tasks,
            probe_channels: Box::new([0]),
            output_rows,
        };
        let columns = columns
            .unwrap_or_default()
            .map(|columns| columns.into_iter().collect());
        HashJoinTemplate::bind(plan, execution, spillable)
            .and_then(|template| template.keeping(columns))
            .map(|template| JoinTemplate::Hash(Arc::new(template)))
            .map_err(failed)
    }

    /// What an IndexJoin or an Apply asks its inner side for.
    fn subplan(&self) -> Result<SubplanLayout, ArrowError> {
        let inner = self.inner;
        Ok(SubplanLayout {
            parameters: Arc::new(self.inputs[1 - inner].pages.project(&self.parameters)?),
            rows: self.inputs[inner].joined.clone(),
        })
    }

    /// The join as its trace line shows it.
    pub(super) fn describe(&self) -> String {
        let column = |column: &OutputColumn| match column {
            OutputColumn::Input(InputColumn {
                side: BuildSide::Left,
                slot,
            }) => format!("l{slot}"),
            OutputColumn::Input(InputColumn { slot, .. }) => format!("r{slot}"),
            OutputColumn::Match => "match".to_owned(),
        };
        let output: Vec<_> = self.output.iter().map(column).collect();
        let keys: Vec<_> = self
            .keys
            .iter()
            .map(|key| format!("{:?}", key.equality))
            .collect();
        let merge = match self.algorithm {
            Algorithm::Hash { .. } => "",
            Algorithm::Merge { descending: false } => " merge=ascending",
            Algorithm::Merge { descending: true } => " merge=descending",
            Algorithm::Lookup => " lookup",
        };
        let pairs: Vec<_> = self
            .pairs
            .iter()
            .map(|pair| format!("{:?}", pair.null))
            .collect();
        format!(
            "mode={:?}{merge} keys=[{}] filter={} pairs=[{}] output=[{}]",
            self.mode,
            keys.join(","),
            u8::from(self.inputs.iter().any(|input| input.filter.is_some())),
            pairs.join(","),
            output.join(",")
        )
    }

    /// Whether an empty build settles the join: then no row of the probe side
    /// is needed, and none of its errors and warnings is the statement's
    /// (docs/requirements.md, "Design decisions at semantic boundaries"). A
    /// MergeJoin, an IndexJoin and an Apply read their outer input first, as Go's
    /// do.
    pub(in crate::builder::tiforth) fn settled_by_empty_build(&self) -> bool {
        matches!(self.algorithm, Algorithm::Hash { .. }) && self.mode.settled_by_empty_build()
    }

    /// Whether the join outputs every row of its probe side, so that a LIMIT
    /// above it bounds the rows it needs from there: a read of the probe side
    /// then takes the rows the join's parent asked for. Exhaustive, without a
    /// wildcard.
    pub(super) fn limits_probe(&self) -> bool {
        match self.mode {
            JoinMode::ProbeOuter | JoinMode::FullOuter | JoinMode::Mark | JoinMode::AntiMark => {
                true
            }
            JoinMode::Inner
            | JoinMode::BuildOuter
            | JoinMode::BuildSemi
            | JoinMode::BuildAnti
            | JoinMode::BuildMark
            | JoinMode::BuildAntiMark
            | JoinMode::Semi
            | JoinMode::Anti => false,
        }
    }

    /// Whether this execution's native join would be another one, or run
    /// other tasks, than the cut bound it for.
    pub(in crate::builder::tiforth) fn stale(&self, join: &JoinNode<'_>) -> bool {
        // The Shuffle's own member tells whether its workers are others.
        self.algorithm != join.algorithm || (!self.shuffled && self.tasks != join.tasks())
    }

    /// The tasks it can run on in the `workers` workers of a Shuffle: one
    /// without keys, where any two rows can match.
    pub(in crate::builder::tiforth) fn shuffle_tasks(&self, workers: NonZeroUsize) -> NonZeroUsize {
        if self.keys.is_empty() {
            NonZeroUsize::MIN
        } else {
            workers
        }
    }

    /// It over Sorts that split its inputs among `tasks` tasks.
    pub(in crate::builder::tiforth) fn shuffled(self, tasks: NonZeroUsize) -> Self {
        Self {
            tasks: TaskPlan {
                tasks,
                build_tasks: tasks,
                ..self.tasks
            },
            shuffled: true,
            ..self
        }
    }

    /// The native join is a V2 HashJoin.
    pub(super) fn v2(&self) -> bool {
        self.algorithm == Algorithm::Hash { v2: true }
    }
}

impl PlannedJoin {
    /// The tasks that probe it, and run the members over it in its segment.
    pub(in crate::builder::tiforth) fn probe_tasks(&self) -> NonZeroUsize {
        self.tasks.tasks
    }

    /// Whether the host looks the rows of its inner side up, or runs that side.
    pub(in crate::builder::tiforth) fn looks_up(&self) -> bool {
        self.algorithm == Algorithm::Lookup
    }

    /// Whether several tasks hand its rows up in the order of its outer side:
    /// what counts them does it one input after the other.
    pub(in crate::builder::tiforth) fn takes_turns(&self) -> bool {
        self.looks_up() && !self.hashes_batch() && self.probe_tasks().get() > 1
    }

    /// Whether it is an IndexHashJoin that hashes the outer rows of a batch.
    pub(super) fn hashes_batch(&self) -> bool {
        self.batches && self.build_index() != self.inner
    }

    /// Whether it reads its child `side` as an input, and not by lookups.
    pub(in crate::builder::tiforth) fn reads(&self, side: usize) -> bool {
        !self.looks_up() || side != self.inner
    }

    /// The tasks that read its child `side`, and run the members of its
    /// segment on that side.
    pub(in crate::builder::tiforth) fn side_tasks(&self, side: usize) -> NonZeroUsize {
        if side == self.build_index() {
            self.tasks.build_tasks
        } else {
            self.tasks.tasks
        }
    }

    /// The side and slot of each output, `None` of the match mark.
    fn output_columns(&self) -> impl Iterator<Item = Option<(&MemberOutput, usize)>> {
        self.output.iter().map(|column| match column {
            OutputColumn::Input(column) => {
                let side = usize::from(column.side == BuildSide::Right);
                Some((&self.inputs[side].read, column.slot))
            }
            OutputColumn::Match => None,
        })
    }

    /// The pages the host receives of the join, and of each column whether
    /// TiForth computed it.
    pub(super) fn host_output(&self) -> (SchemaRef, Vec<bool>) {
        (self.output_schema.clone(), self.computed_outputs())
    }

    /// [`Self::host_output`] of the outputs `order`.
    pub(super) fn host_output_of(&self, order: &[usize]) -> (SchemaRef, Vec<bool>) {
        let (schema, computed) = self.host_output();
        let schema = schema.project(order).expect("outputs");
        (
            Arc::new(schema),
            order.iter().map(|&at| computed[at]).collect(),
        )
    }

    /// Of each output whether TiForth computed it, in a member below the
    /// join, rather than passed a native cell on.
    fn computed_outputs(&self) -> Vec<bool> {
        self.output_columns()
            .map(|column| column.is_some_and(|(read, slot)| read.computed[slot]))
            .collect()
    }

    /// The output it hands a member above it in its segment, whose native
    /// executor's meta is `meta`: what a member over the native join reads,
    /// each column laid out as the join read it. `None` where TiForth cannot
    /// declare it so.
    pub(in crate::builder::tiforth) fn output(
        &self,
        meta: &BaseExecutorV2,
    ) -> Option<MemberOutput> {
        let mut output = MemberOutput::of_input(meta)?;
        if output.fields.len() != self.output.len() {
            return None;
        }
        laid_out(&mut output, self.output_columns());
        let pages = declared(&output, page_schema).ok()?;
        let types = |schema: &SchemaRef| -> Vec<DataType> {
            let fields = schema.fields().iter();
            fields.map(|field| field.data_type().clone()).collect()
        };
        (types(&pages) == types(&self.output_schema)).then_some(output)
    }
}

impl std::fmt::Debug for PlannedJoin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlannedJoin")
            .field("mode", &self.mode)
            .field("build", &self.build)
            .field("keys", &self.keys)
            .field("output", &self.output)
            .field("tasks", &self.tasks)
            .field("algorithm", &self.algorithm)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
impl PlannedJoin {
    /// An inner V1 join of one task over two children, by plan id, its left
    /// one built: each side's column `key` is the key, and `output` the
    /// columns it outputs.
    pub(super) fn inner_for_test(
        children: [(i32, &dyn Executor); 2],
        key: usize,
        output: [InputColumn; 2],
    ) -> Self {
        let inputs = children.map(|(id, child)| {
            let read =
                MemberOutput::of_input(&BaseExecutorV2::new(child.schema().clone(), 0, 0, 0))
                    .unwrap();
            let pages = declared(&read, page_schema).unwrap();
            JoinInput {
                id,
                joined: pages.clone(),
                pages,
                logical: read.clone(),
                read,
                filter: None,
                key: Some(key),
                members: false,
            }
        });
        let field = |column: InputColumn| {
            let side = usize::from(column.side == BuildSide::Right);
            inputs[side].pages.field(column.slot).clone()
        };
        let output_schema = Arc::new(ArrowSchema::new(output.map(field).to_vec()));
        Self {
            mode: JoinMode::Inner,
            build: BuildSide::Left,
            inner: 0,
            batches: false,
            inputs,
            keys: Box::new([JoinKey::equal(key, key)]),
            pairs: Vec::new(),
            output: Box::new(output.map(OutputColumn::Input)),
            output_schema,
            slots: RuntimeSlots::default(),
            tasks: tiforth_tasks(NativeWorkers::HashJoin {
                concurrency: 1,
                v2: false,
            }),
            algorithm: Algorithm::Hash { v2: false },
            shuffled: false,
            parameters: Box::default(),
        }
    }

    /// The same join in another mode.
    pub(super) fn with_mode(mut self, mode: JoinMode) -> Self {
        self.mode = mode;
        self
    }
}
