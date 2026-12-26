//! A HashJoin bound for TiForth where its plan is cut (#refine:#202): its
//! mode, keys, conditions and output over its two children's native output.
//! It holds no statement and no execution state: the outer-row columns and
//! parameters its conditions read are slots each execution supplies the
//! values of.

use super::*;
use tidb_expr::expression::is_eq_cond_from_in;
use tiforth_functions::scalar::{ScalarFunction as Call, BOOLEAN};
use tiforth_types::ErrorCode;

/// Where a parameter's slot was bound from (`ParameterSlots::bind_source`),
/// the order [`PlannedJoin::condition_lists`] gives the lists in.
const OUTER_CONDITIONS: usize = 0;
const PAIR_CONDITIONS: usize = 1;

/// The field id of the column that says whether a preserved row passes its
/// side's conditions: no plan column has it (`input_field_id`).
const FLAG_FIELD: u64 = u64::MAX;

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

/// One child of the join.
pub(super) struct JoinInput {
    /// The child's plan id.
    pub(super) id: i32,
    /// The child's pages as natively read.
    pub(super) pages: SchemaRef,
    /// The pages the join reads: `pages`, with the flag column of a
    /// preserved side's conditions.
    joined: SchemaRef,
    read: MemberOutput,
    /// `joined`, each key column under the type the join compares it as.
    keyed: MemberOutput,
    filter: Option<OuterFilter>,
    /// The first key's column.
    pub(super) key: Option<usize>,
}

impl JoinInput {
    /// The flag column's slot.
    fn flag(&self) -> Option<usize> {
        self.filter
            .as_ref()
            .filter(|filter| filter.preserved)
            .map(|_| self.pages.fields().len())
    }

    /// Whether `child` produces the columns the cut bound.
    pub(super) fn reads(&self, child: &dyn Executor) -> bool {
        input_fields(child).is_some_and(|fields| {
            fields
                .iter()
                .map(|field| (field.id, field.sql_type))
                .eq(self.read.fields.iter().map(|(id, _, ty)| (*id, *ty)))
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

/// Conditions on a pair of rows as one Boolean expression, over the columns
/// they read.
struct PairCondition {
    columns: Box<[InputColumn]>,
    input: MemberOutput,
    root: BoundExpression,
}

impl PairCondition {
    fn predicate(&self) -> Result<JoinPredicate, String> {
        declared(&self.input, |input| {
            JoinPredicate::from_bound(self.columns.clone(), input, self.root.clone())
        })
        .map_err(|error| format!("{error:?}"))?
        .map_err(|error| format!("{error:?}"))
    }
}

/// A HashJoin the cut bound.
pub(in crate::driver::physical_builder) struct PlannedJoin {
    mode: JoinMode,
    build: BuildSide,
    pub(super) inputs: [JoinInput; 2],
    keys: Box<[JoinKey]>,
    residual: Option<PairCondition>,
    in_equality: Option<PairCondition>,
    output: Box<[OutputColumn]>,
    /// The rows the host receives, with the plan's nullability of each
    /// output (docs/requirements.md#declared-not-null-at-host-receipt).
    pub(super) output_schema: SchemaRef,
    pub(super) slots: RuntimeSlots,
    pub(super) tasks: TaskPlan,
    /// The native join is V2 (`native_hash_join_uses_v2`).
    pub(super) v2: bool,
    /// An empty build settles the result ([`settled_by_an_empty_build`]).
    pub(in crate::driver::physical_builder) settled_empty: bool,
    /// A read of the probe side takes the rows the join's parent asked for.
    pub(super) limits_probe: bool,
}

/// Whether a join whose build side holds no row has no row, whatever its
/// probe side holds: then no row of the probe side is needed, and none of its
/// errors and warnings is the statement's (docs/requirements.md, "Design
/// decisions at semantic boundaries"). Go 455ad14a reads on in some of these
/// (V1's outer joins, V2's semi and anti joins that build on the left), and
/// always reads the probe side's first chunk. Exhaustive, without a wildcard.
fn settled_by_an_empty_build(join_type: LogicalJoinType, build: BuildSide) -> bool {
    match join_type {
        LogicalJoinType::Inner | LogicalJoinType::Semi => true,
        LogicalJoinType::RightOuter => build == BuildSide::Right,
        LogicalJoinType::LeftOuter
        | LogicalJoinType::AntiSemi
        | LogicalJoinType::LeftOuterSemi
        | LogicalJoinType::AntiLeftOuterSemi => build == BuildSide::Left,
    }
}

/// Go 455ad14a: whether the probe fetcher asks its child for the rows the
/// join's parent asked it for, so that a LIMIT above the join reaches the
/// child: V1's `IsOuterJoin` (`JoinType.IsOuterJoin`), V2's
/// `shouldLimitProbeFetchSize`. Exhaustive, without a wildcard.
fn limits_probe_reads(join_type: LogicalJoinType, build: BuildSide, v2: bool) -> bool {
    match join_type {
        LogicalJoinType::LeftOuter => !v2 || build == BuildSide::Right,
        LogicalJoinType::RightOuter => !v2 || build == BuildSide::Left,
        LogicalJoinType::LeftOuterSemi | LogicalJoinType::AntiLeftOuterSemi => !v2,
        LogicalJoinType::Inner | LogicalJoinType::Semi | LogicalJoinType::AntiSemi => false,
    }
}

/// The core join's mode, and the plan's inner child where the join type
/// fixes it.
fn join_mode(join_type: LogicalJoinType, outer_builds: bool) -> (JoinMode, Option<usize>) {
    let mode = |probes, builds| if outer_builds { builds } else { probes };
    match join_type {
        LogicalJoinType::Inner => (JoinMode::Inner, None),
        LogicalJoinType::LeftOuter => (mode(JoinMode::ProbeOuter, JoinMode::BuildOuter), Some(1)),
        LogicalJoinType::RightOuter => (mode(JoinMode::ProbeOuter, JoinMode::BuildOuter), Some(0)),
        LogicalJoinType::Semi => (mode(JoinMode::Semi, JoinMode::BuildSemi), Some(1)),
        LogicalJoinType::AntiSemi => (mode(JoinMode::Anti, JoinMode::BuildAnti), Some(1)),
        LogicalJoinType::LeftOuterSemi => (mode(JoinMode::Mark, JoinMode::BuildMark), Some(1)),
        LogicalJoinType::AntiLeftOuterSemi => {
            (mode(JoinMode::AntiMark, JoinMode::BuildAntiMark), Some(1))
        }
    }
}

/// The conditions of a join resolved against what its children produce: the
/// outer side's against that child's schema, the pairs' against both.
pub(in crate::driver::physical_builder) struct ResolvedConditions {
    pub(in crate::driver::physical_builder) outer: Vec<Expression>,
    pub(in crate::driver::physical_builder) pairs: Vec<Expression>,
}

/// A side's keys as they are collected.
struct KeySide<'a> {
    input: &'a ExecutorMeta,
    keyed: MemberOutput,
    /// The key columns so far.
    declared: Vec<usize>,
}

impl KeySide<'_> {
    fn position(&self, column: &Column) -> Option<usize> {
        self.input
            .schema()
            .columns
            .iter()
            .position(|input| input.unique_id == column.unique_id)
    }

    /// The slot of the key `column`, declared as Go's builder types it: the
    /// child's column with the key's flags, compared under `collation`, the
    /// equality's own.
    fn key(
        &mut self,
        column: &Column,
        collation: Option<tidb_charset::Collation>,
    ) -> Option<usize> {
        let slot = self
            .position(column)
            .or_decline_as("R42", "hashjoin.input.key_not_column")?;
        let flags = column
            .ret_type
            .as_ref()
            .or_decline("hashjoin.key_type")?
            .flags();
        let mut ty = self.input.ret_field_types()[slot].clone().with_flags(flags);
        if let Some(collation) = collation {
            ty = ty.with_collation(collation);
        }
        // Such an ENUM or SET compares by number.
        if ty.flags() & tidb_datatype::FieldTypeFlags::ENUM_SET_AS_INT != 0 {
            return tiforth_routes::decline("hashjoin.key_type");
        }
        let ty = field_type(&ty).or_decline("hashjoin.key_type")?;
        let field = &mut self.keyed.fields[slot].2;
        if self.declared.contains(&slot) && *field != ty {
            return tiforth_routes::decline("hashjoin.key_declared_twice");
        }
        self.declared.push(slot);
        *field = ty;
        Some(slot)
    }
}

/// The HashJoin `plan` bound over its children's native output, `inputs`,
/// its conditions reading `slots`; `None` where a check declines, which
/// notes why.
pub(in crate::driver::physical_builder) fn plan_hash_join(
    plan: &PhysicalPlan,
    join: &PhysicalHashJoin,
    inputs: [&ExecutorMeta; 2],
    mut conditions: ResolvedConditions,
    ctx: &crate::StmtContext,
    mut slots: RuntimeSlots,
    v2: bool,
) -> Option<PlannedJoin> {
    if !page_context(ctx) {
        return None;
    }
    // What an unmatched outer row takes for the inner side's columns where an
    // aggregate was pushed below the join (`tidb_opt_agg_push_down`). The
    // core extends a row with NULLs, as V2 does whatever these say.
    let defaults_to_null = |value: &tidb_datatype::Datum| value.is_null();
    if !v2 && !join.default_values.iter().all(defaults_to_null) {
        return tiforth_routes::decline("hashjoin.default_values");
    }
    let (mode, fixed_inner) = join_mode(join.join_type, join.use_outer_to_build);
    let inner = join.inner_child_idx;
    if inner > 1 || fixed_inner.is_some_and(|fixed| fixed != inner) {
        return tiforth_routes::decline("hashjoin.inner_child");
    }
    // Go's builders refuse conditions on the inner side alone.
    if !inner_conditions(join).is_empty() {
        return tiforth_routes::decline("hashjoin.inner_conditions");
    }
    let outer = 1 - inner;
    let build = if inner ^ usize::from(join.use_outer_to_build) == 0 {
        BuildSide::Left
    } else {
        BuildSide::Right
    };
    let read = |side: usize| {
        let input = inputs[side];
        MemberOutput::of_input(input.schema(), input.ret_field_types())
    };
    let [left, right] = [read(0)?, read(1)?];

    // The keys, in Go's order: the equalities, then the null-aware ones.
    let mut sides = [(inputs[0], &left), (inputs[1], &right)].map(|(input, read)| KeySide {
        input,
        keyed: read.clone(),
        declared: Vec::new(),
    });
    let mut keys = Vec::new();
    if join.left_join_keys.len() != join.right_join_keys.len() {
        return tiforth_routes::decline("hashjoin.key_count");
    }
    for (index, (left_key, right_key)) in join
        .left_join_keys
        .iter()
        .zip(&join.right_join_keys)
        .enumerate()
    {
        let collation = join
            .equal_conditions
            .get(index)
            .map(|equality| equality.derived_collation());
        let null_safe = join.is_null_eq.get(index).copied().unwrap_or(false);
        keys.push(JoinKey {
            equality: if null_safe {
                KeyEquality::NullSafe
            } else {
                KeyEquality::Equal
            },
            ..JoinKey::equal(
                sides[0].key(left_key, collation)?,
                sides[1].key(right_key, collation)?,
            )
        });
    }
    for equality in &join.na_equal_conditions {
        let [Expression::Column(first), Expression::Column(second)] = equality.get_args() else {
            return tiforth_routes::decline("hashjoin.null_aware_key");
        };
        let (left_key, right_key) = if sides[0].position(first).is_some() {
            (first, second)
        } else {
            (second, first)
        };
        let collation = Some(equality.derived_collation());
        keys.push(JoinKey {
            equality: KeyEquality::In,
            ..JoinKey::equal(
                sides[0].key(left_key, collation)?,
                sides[1].key(right_key, collation)?,
            )
        });
    }
    let first_keys = keys
        .first()
        .map_or([None; 2], |key| [Some(key.left), Some(key.right)]);

    let mut reads = [left, right];
    let mut filter = if conditions.outer.is_empty() {
        None
    } else {
        let preserved = !matches!(
            join.join_type,
            LogicalJoinType::Inner | LogicalJoinType::Semi
        );
        Some(OuterFilter {
            predicates: bind_outer_filter(&reads[outer], &mut conditions.outer, ctx, &mut slots)?,
            preserved,
        })
    };
    let (residual, in_equality) =
        bind_pair_conditions(join, inputs, &mut conditions.pairs, ctx, &mut slots, v2)?;

    let mut joined = Vec::with_capacity(2);
    for (side, KeySide { mut keyed, .. }) in sides.into_iter().enumerate() {
        let read = std::mem::replace(&mut reads[side], keyed.clone());
        let pages = declared(&read, page_schema)
            .ok()
            .or_decline_as("R24", "input.field_type")?;
        let filter = filter.take_if(|_| side == outer);
        let flagged = filter.as_ref().is_some_and(|filter| filter.preserved);
        if flagged {
            keyed
                .fields
                .push((FLAG_FIELD, "selected".to_owned(), BOOLEAN));
            // No layouts at all are the default ones.
            if !keyed.layouts.is_empty() {
                keyed.layouts.push(PhysicalLayout::default());
            }
            keyed.computed.push(false);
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
            keyed,
            filter,
            key: first_keys[side],
        });
    }
    let inputs_bound: [JoinInput; 2] = joined.try_into().ok()?;
    let (output, output_schema) = bind_output(plan, join, inputs, &inputs_bound)?;
    let planned = PlannedJoin {
        mode,
        build,
        inputs: inputs_bound,
        keys: keys.into(),
        residual,
        in_equality,
        output,
        output_schema,
        slots,
        tasks: tiforth_tasks(NativeWorkers::HashJoin {
            concurrency: join.concurrency,
            v2,
        }),
        v2,
        settled_empty: settled_by_an_empty_build(join.join_type, build),
        limits_probe: limits_probe_reads(join.join_type, build, v2),
    };
    // The core join decides here whether it takes the key types, the mode
    // and the conditions, so that no execution finds out.
    let spillable = ctx.statement_memory().tmp_storage_on_oom();
    match planned.template(NonZeroUsize::MIN, spillable) {
        Ok(_) => Some(planned),
        Err(error) => {
            sql_proof_trace!("TiForth experimental SQL HashJoin declined {error}");
            tiforth_routes::decline("hashjoin.core_plan")
        }
    }
}

/// The conditions of the plan's inner side alone.
fn inner_conditions(join: &PhysicalHashJoin) -> &[Expression] {
    if join.inner_child_idx == 0 {
        &join.left_conditions
    } else {
        &join.right_conditions
    }
}

/// The conditions of the plan's outer side alone.
pub(in crate::driver::physical_builder) fn outer_conditions(
    join: &PhysicalHashJoin,
) -> &[Expression] {
    if join.inner_child_idx == 0 {
        &join.right_conditions
    } else {
        &join.left_conditions
    }
}

/// `conditions` bound over `input`; a refusal is noted.
fn attach(
    conditions: &mut [Expression],
    input: LogicalSchema<'_>,
    source: usize,
    slots: &mut RuntimeSlots,
) -> Option<Vec<BoundExpression>> {
    slots.parameters.bind_source(source);
    match tiforth_binding::attach_planned(
        conditions,
        input,
        &mut false,
        slots.correlated.as_mut(),
        &mut slots.parameters,
    ) {
        Ok(bound) => Some(bound),
        Err(refusal) => {
            tiforth_routes::note_refusal("hashjoin", &refusal);
            record_fallback("HashJoin", refusal, None);
            None
        }
    }
}

/// Go runs them as `VectorizedFilter` on every chunk of the outer side it
/// reads: as a Selection's.
fn bind_outer_filter(
    read: &MemberOutput,
    conditions: &mut [Expression],
    ctx: &crate::StmtContext,
    slots: &mut RuntimeSlots,
) -> Option<Vec<BoundExpression>> {
    let mode = selection_mode(ctx, conditions);
    let bound = declared(read, |input| {
        attach(conditions, input, OUTER_CONDITIONS, slots)
    })
    .ok()
    .or_decline_as("R24", "input.field_type")??;
    bound
        .into_iter()
        .map(|condition| predicate_truth(condition).map(|truth| truth.with_evaluation_mode(mode)))
        .collect::<Result<_, _>>()
        .or_decline("hashjoin.predicate_truth")
}

/// The pair `conditions` as the join's filter and its IN equality.
///
/// Go evaluates them in order and stops at the first that is FALSE, or NULL
/// but for an IN equality (`EvalBool`, `IsEQCondFromIn`): a NULL of that one
/// makes the pair UNKNOWN once no other rules it out. The core evaluates its
/// filter first and then its IN equality. A join that outputs pairs, and a
/// semi join, take UNKNOWN as FALSE, so all of theirs are the filter.
fn bind_pair_conditions(
    join: &PhysicalHashJoin,
    inputs: [&ExecutorMeta; 2],
    conditions: &mut [Expression],
    ctx: &crate::StmtContext,
    slots: &mut RuntimeSlots,
    v2: bool,
) -> Option<(Option<PairCondition>, Option<PairCondition>)> {
    if conditions.is_empty() {
        return Some((None, None));
    }
    // The columns they read, of the left child's and then the right's.
    let width = inputs[0].schema().len();
    let columns = || inputs.iter().flat_map(|input| &input.schema().columns);
    let types = || inputs.iter().flat_map(|input| input.ret_field_types());
    let mut used = tidb_expr::simple_expr::extract_columns_from_expressions(conditions, None)
        .iter()
        .map(|column| usize::try_from(column.index).ok())
        .collect::<Option<Vec<_>>>()
        .or_decline_as("R27", "hashjoin.column_slot:index")?;
    used.sort_unstable();
    used.dedup();
    // The core evaluates a pair as a page of one row, which needs a column.
    if used.is_empty() {
        used.push(0);
    }
    let schema = used
        .iter()
        .map(|&slot| columns().nth(slot).cloned())
        .collect::<Option<Vec<_>>>()
        .map(Schema::new)
        .or_decline("hashjoin.pair_columns")?;
    let types = used
        .iter()
        .map(|&slot| types().nth(slot).cloned())
        .collect::<Option<Vec<_>>>()
        .or_decline("hashjoin.pair_columns")?;
    let columns: Box<[InputColumn]> = used
        .iter()
        .map(|&slot| match slot.checked_sub(width) {
            Some(slot) => InputColumn::right(slot),
            None => InputColumn::left(slot),
        })
        .collect();
    let input = MemberOutput::of_input(&schema, &types)?;

    let marks_unknown = matches!(
        join.join_type,
        LogicalJoinType::AntiSemi
            | LogicalJoinType::LeftOuterSemi
            | LogicalJoinType::AntiLeftOuterSemi
    );
    // Go V1 evaluates a semi join's pairs one by one, the others' and all of
    // V2's as a vector where it can.
    let by_row = !v2 && (marks_unknown || join.join_type == LogicalJoinType::Semi);
    let mode = if by_row {
        EvaluationMode::Row
    } else {
        selection_mode(ctx, conditions)
    };
    let from_in: Vec<bool> = conditions
        .iter()
        .map(|condition| marks_unknown && is_eq_cond_from_in(condition))
        .collect();
    for condition in &mut *conditions {
        resolve_by_identity_or_bound_position(condition, &schema)
            .ok()
            .or_decline_as("R27", "hashjoin.column_slot:index")?;
    }
    let bound = declared(&input, |input| {
        attach(conditions, input, PAIR_CONDITIONS, slots)
    })
    .ok()
    .or_decline_as("R24", "input.field_type")??;
    // A filter after an IN equality runs before it here: neither may then
    // report what the other's result would have kept from running.
    let first_in = from_in.iter().position(|&from_in| from_in);
    if let Some(first) = first_in {
        let reordered = from_in[first..].iter().any(|&from_in| !from_in);
        if reordered && bound[first..].iter().any(BoundExpression::may_report) {
            return tiforth_routes::decline("hashjoin.condition_order");
        }
    }
    let (equalities, filters): (Vec<_>, Vec<_>) = bound
        .into_iter()
        .zip(from_in)
        .partition(|&(_, from_in)| from_in);
    let conjunction = |conditions: Vec<(BoundExpression, bool)>, stops_at_null: bool| {
        let last = conditions.len();
        let mut root: Option<BoundExpression> = None;
        for (index, (condition, _)) in conditions.into_iter().enumerate() {
            let mut truth = predicate_truth(condition)?;
            // AND goes on after a NULL; Go's filter does not.
            if stops_at_null && index + 1 < last {
                truth = BoundExpression::call(Call::IntIsTrue, [truth])?;
            }
            root = Some(match root {
                Some(root) => BoundExpression::call(Call::And, [root, truth])?,
                None => truth,
            });
        }
        Ok::<_, tiforth_expression::ExpressionError>(root.map(|root| PairCondition {
            columns: columns.clone(),
            input: input.clone(),
            root: root.with_evaluation_mode(mode),
        }))
    };
    let residual = conjunction(filters, true).or_decline("hashjoin.predicate_truth")?;
    let in_equality = conjunction(equalities, false).or_decline("hashjoin.predicate_truth")?;
    Some((residual, in_equality))
}

/// The columns the join outputs, and the schema the host receives them
/// under: the plan's nullability, and nullable on the side an outer join
/// extends with NULL.
fn bind_output(
    plan: &PhysicalPlan,
    join: &PhysicalHashJoin,
    metas: [&ExecutorMeta; 2],
    inputs: &[JoinInput; 2],
) -> Option<(Box<[OutputColumn]>, SchemaRef)> {
    let [left, right] = metas.map(ExecutorMeta::schema);
    let offsets = physical_join_output_offsets(plan, join.join_type, left, right)
        .or_decline_as("R42", "hashjoin.output.offsets")?;
    let declared = plan_schema(plan).or_decline_as("R42", "hashjoin.output.schema")?;
    if declared.columns.len() != offsets.len() {
        return tiforth_routes::decline_as("R42", "hashjoin.output.schema");
    }
    let marks = matches!(
        join.join_type,
        LogicalJoinType::LeftOuterSemi | LogicalJoinType::AntiLeftOuterSemi
    );
    let extended = match join.join_type {
        LogicalJoinType::LeftOuter => Some(BuildSide::Right),
        LogicalJoinType::RightOuter => Some(BuildSide::Left),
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
            .or_decline_as("R42", "hashjoin.output.schema")?;
        let nullable =
            extended == Some(input.side) || column.ret_type.as_ref().is_none_or(nullable);
        output.push(OutputColumn::Input(input));
        fields.push(field.as_ref().clone().with_nullable(nullable));
    }
    Some((output.into(), Arc::new(ArrowSchema::new(fields))))
}

impl PlannedJoin {
    pub(in crate::driver::physical_builder) fn build_index(&self) -> usize {
        usize::from(self.build == BuildSide::Right)
    }

    /// The core join for one build of the executor, with output pages of
    /// `output_rows` rows.
    pub(super) fn template(
        &self,
        output_rows: NonZeroUsize,
        spillable: bool,
    ) -> Result<HashJoinTemplate, String> {
        let [left, right] = &self.inputs;
        let layout = |input: &JoinInput| {
            declared(&input.keyed, RecordBatchLayout::new).map_err(|error| format!("{error:?}"))
        };
        let predicate =
            |condition: &Option<PairCondition>| condition.as_ref().map(PairCondition::predicate);
        let plan = HashJoinPlan {
            mode: self.mode,
            build_side: self.build,
            inputs: [left.joined.clone(), right.joined.clone()],
            keys: self.keys.clone(),
            conditions: JoinConditions {
                left_filter: left.flag(),
                right_filter: right.flag(),
                residual: predicate(&self.residual).transpose()?,
                in_equality: predicate(&self.in_equality).transpose()?,
                declared_inputs: [layout(left)?, layout(right)?],
            },
            output: self.output.clone(),
            // TiForth's output over its nullable inputs: every column is
            // nullable. The host receives it under `output_schema`.
            output_schema: Arc::new(with_plan_nullability(
                &self.output_schema,
                std::iter::repeat(true),
            )),
        };
        let execution = HashJoinExecution {
            build_tasks: self.tasks.build_tasks,
            probe_tasks: self.tasks.tasks,
            probe_channels: Box::new([0]),
            output_rows,
        };
        HashJoinTemplate::bind(plan, execution, spillable).map_err(|error| format!("{error:?}"))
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
        format!(
            "mode={:?} keys=[{}] filter={} residual={} in_equality={} output=[{}]",
            self.mode,
            keys.join(","),
            u8::from(self.inputs.iter().any(|input| input.filter.is_some())),
            u8::from(self.residual.is_some()),
            u8::from(self.in_equality.is_some()),
            output.join(",")
        )
    }

    /// The lists its conditions were bound from, as `join`, the plan this
    /// execution runs, holds them.
    pub(in crate::driver::physical_builder) fn condition_lists(
        join: &PhysicalHashJoin,
    ) -> [&[Expression]; 2] {
        let mut lists: [&[Expression]; 2] = [&[]; 2];
        lists[OUTER_CONDITIONS] = outer_conditions(join);
        lists[PAIR_CONDITIONS] = &join.other_conditions;
        lists
    }

    /// Whether this execution's native join would be another one, or run
    /// other tasks, than the cut bound it for.
    pub(in crate::driver::physical_builder) fn stale(
        &self,
        join: &PhysicalHashJoin,
        v2: bool,
    ) -> bool {
        self.v2 != v2
            || self.tasks
                != tiforth_tasks(NativeWorkers::HashJoin {
                    concurrency: join.concurrency,
                    v2,
                })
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
            .field("v2", &self.v2)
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
            let read = MemberOutput::of_input(child.schema(), child.ret_field_types()).unwrap();
            let pages = declared(&read, page_schema).unwrap();
            JoinInput {
                id,
                joined: pages.clone(),
                pages,
                keyed: read.clone(),
                read,
                filter: None,
                key: Some(key),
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
            inputs,
            keys: Box::new([JoinKey::equal(key, key)]),
            residual: None,
            in_equality: None,
            output: Box::new(output.map(OutputColumn::Input)),
            output_schema,
            slots: RuntimeSlots::default(),
            tasks: tiforth_tasks(NativeWorkers::HashJoin {
                concurrency: 1,
                v2: false,
            }),
            v2: false,
            settled_empty: true,
            limits_probe: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUILDS: [BuildSide; 2] = [BuildSide::Left, BuildSide::Right];

    /// The joins without a row where the build side has none, by a left and
    /// a right build: all but those that return rows of the probe side.
    #[test]
    fn an_empty_build_settles_the_joins_that_return_no_probe_row_alone() {
        use LogicalJoinType::*;
        for (join_type, sides) in [
            (Inner, [true; 2]),
            (Semi, [true; 2]),
            (LeftOuter, [true, false]),
            (RightOuter, [false, true]),
            (AntiSemi, [true, false]),
            (LeftOuterSemi, [true, false]),
            (AntiLeftOuterSemi, [true, false]),
        ] {
            let settled = BUILDS.map(|build| settled_by_an_empty_build(join_type, build));
            assert_eq!(settled, sides, "{join_type:?}");
        }
    }

    // Go 455ad14a `JoinType.IsOuterJoin` (V1) and
    // `shouldLimitProbeFetchSize` (V2).
    #[test]
    fn the_parent_limits_the_probe_reads_go_limits() {
        use LogicalJoinType::*;
        for (join_type, versions) in [
            (Inner, [[false; 2]; 2]),
            (LeftOuter, [[true; 2], [false, true]]),
            (RightOuter, [[true; 2], [true, false]]),
            (Semi, [[false; 2]; 2]),
            (AntiSemi, [[false; 2]; 2]),
            (LeftOuterSemi, [[true; 2], [false; 2]]),
            (AntiLeftOuterSemi, [[true; 2], [false; 2]]),
        ] {
            let limited = [false, true]
                .map(|v2| BUILDS.map(|build| limits_probe_reads(join_type, build, v2)));
            assert_eq!(limited, versions, "{join_type:?}");
        }
    }
}
