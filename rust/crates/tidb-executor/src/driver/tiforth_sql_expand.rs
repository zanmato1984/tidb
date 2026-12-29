//! An Expand of a fragment: the rows of its input once per grouping set, as
//! GROUP BY ... WITH ROLLUP needs them.

use super::*;
use tidb_datatype::Datum;
use tiforth_operator::expand::{Expand, LevelColumn};

/// An Expand's levels as its plan binds them: which input column, or which
/// value, each level puts into each output column.
#[derive(Debug)]
pub(super) struct BoundExpand {
    names: Vec<String>,
    levels: Vec<Vec<LevelColumn>>,
}

impl BoundExpand {
    /// The pipe of an opening of `tasks` tasks over pages of `input`.
    pub(super) fn pipe(&self, input: &SchemaRef, tasks: usize) -> Result<Expand, String> {
        Expand::new(input, &self.names, self.levels.clone(), tasks)
            .map_err(|error| error.to_string())
    }
}

/// The Expand `plan` bound for a segment its plan keeps, as
/// [`plan_projection`]: its `levels` are the native ExpandExec's, resolved
/// against its child's `input_schema`, and `output` is its own schema.
/// Each level is an input column, a NULL or a grouping number per output, so
/// it reads no slot; it hands `slots` on to the member above it.
///
/// # Errors
///
/// Levels that the planner does not make are an internal error.
pub(in crate::driver::physical_builder) fn plan_expand(
    plan: &PhysicalPlan,
    input_schema: &Schema,
    input_types: &[FieldType],
    levels: &[Vec<Expression>],
    output: &ExecutorMeta,
    slots: RuntimeSlots,
    declared: Option<&MemberOutput>,
) -> Result<Option<PlannedBinding>, DriverError> {
    let internal =
        |what: &str| DriverError::from(ExecError::internal(format!("TiForth Expand: {what}")));
    let native;
    let read = match declared {
        Some(declared) => declared,
        None => match MemberOutput::of_input(input_schema, input_types) {
            Some(input) => {
                native = input;
                &native
            }
            None => return Ok(None),
        },
    };
    let columns = physical_result_columns(plan, output.schema());
    if levels.iter().any(|level| level.len() != columns.len()) {
        return Err(internal("a level has another width than the output"));
    }
    // The column of its input an output hands on, on the levels that keep it.
    let kept = |at: usize| {
        levels.iter().find_map(|level| match &level[at] {
            Expression::Column(column) => usize::try_from(column.index).ok(),
            _ => None,
        })
    };
    let Some(mut handed) = MemberOutput::of_types(&columns) else {
        return Ok(None);
    };
    handed
        .layouts
        .resize(columns.len(), PhysicalLayout::default());
    for at in 0..columns.len() {
        let Some(slot) = kept(at) else {
            handed.computed[at] = true;
            continue;
        };
        let (Some((_, own)), Some(&computed)) = (read.fields.get(slot), read.computed.get(slot))
        else {
            return Err(internal("a level reads a column its input lacks"));
        };
        if *own != handed.fields[at].1 {
            return Err(internal(
                "an output has another type than the column it keeps",
            ));
        }
        handed.layouts[at] = read.layouts.get(slot).copied().unwrap_or_default();
        handed.computed[at] = computed;
    }
    let (Some(pages), Some(input)) = (handed.page_schema(), read.page_schema()) else {
        return Ok(tiforth_routes::decline_as("R24", "input.field_type"));
    };
    let value = |at: usize, value: &Expression| {
        let ty = pages.field(at).data_type();
        match value {
            Expression::Column(column) => usize::try_from(column.index)
                .map(LevelColumn::Input)
                .map_err(|_| internal("a level reads an unresolved column")),
            Expression::Constant(constant) => match (&constant.value, ty) {
                (Datum::Null, ty) => Ok(LevelColumn::Constant(arrow_array::new_null_array(ty, 1))),
                (Datum::UInt(number), DataType::UInt64) => {
                    Ok(LevelColumn::Constant(Arc::new(UInt64Array::from(vec![
                        *number,
                    ]))))
                }
                _ => Err(internal("a level has a value that is no grouping number")),
            },
            _ => Err(internal("a level computes a value")),
        }
    };
    let levels = levels
        .iter()
        .map(|level| {
            let values = level.iter().enumerate();
            values.map(|(at, expr)| value(at, expr)).collect()
        })
        .collect::<Result<Vec<Vec<_>>, _>>()?;
    let bound = BoundExpand {
        names: columns.iter().map(|(name, _)| name.clone()).collect(),
        levels,
    };
    let output_schema = bound
        .pipe(&input, 1)
        .map_err(|error| internal(&error))?
        .output_schema()
        .clone();
    let plan_nullability = columns.iter().map(|(_, ty)| nullable(ty));
    Ok(Some(PlannedBinding {
        operator: PlannedOperator::Expand(Arc::new(bound)),
        output_schema: Arc::new(with_plan_nullability(&output_schema, plan_nullability)),
        computed_outputs: handed.computed.clone(),
        time_outputs: Vec::new(),
        input_layouts: read.layouts.clone(),
        #[cfg(test)]
        signatures: Vec::new(),
        correlated: slots.correlated,
        parameters: slots.parameters,
        declared_output: Some(handed),
    }))
}
