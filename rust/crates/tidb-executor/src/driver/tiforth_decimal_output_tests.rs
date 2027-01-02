use super::*;
use tidb_datatype::{MyDecimal, RoundMode};
use tidb_exprctx::NoColumns;
use tidb_expression_aggregation::names;
use tiforth_types::DecimalIntermediateLayout;

// Go 455ad14a, pkg/executor/aggfuncs: AppendFinalResult2Chunk rounds
// half up at the return scale (30 when unspecified). A discarded 5
// after a negative value distinguishes this from truncation.
fn check_output(name: &str) {
    for distinct in [false, true] {
        check_distinct_output(name, distinct);
    }
}

fn check_distinct_output(name: &str, distinct: bool) {
    use AggFunctionMode::{Complete, Final, Partial1, Partial2};

    let mut ty = FieldType::new(FieldTypeCode::NewDecimal);
    ty.set_flen(40);
    ty.set_decimal(if name == names::AVG { 26 } else { 30 });
    let mut column = Column::new(1, ty.clone());
    column.index = 0;
    let arg = Expression::Column(column);
    let descriptor = AggFuncDesc::new(&NoColumns, name, vec![arg], false).unwrap();
    let descriptors = [Partial1, Complete, Partial2, Final].map(|mode| {
        let mut call = descriptor.clone();
        call.mode = mode;
        call.has_distinct = distinct;
        call
    });
    let scales = decimal_output_scales(&descriptors);
    let types = descriptors.each_ref().map(|call| call.ret_type().clone());
    let fields = types
        .iter()
        .enumerate()
        .map(|(i, ty)| {
            DecimalIntermediateLayout::Words
                .arrow_field(format!("result{i}"), true, field_type(ty).unwrap())
                .unwrap()
        })
        .collect::<Vec<_>>();
    let schema = Arc::new(ArrowSchema::new(fields));
    let (value, error) = MyDecimal::from_string(b"-1.1234567890123456789012345678905");
    assert_eq!(error, None);
    let mut raw = value.to_raw_bytes();
    assert_eq!(raw[1], 31);
    raw[2] = 30;
    let mut input = Chunk::new(&[ty], 1, 1);
    input.append_my_decimal(0, &MyDecimal::from_raw_bytes(raw).unwrap());
    let statement = crate::StatementMemory::new(1 << 26, tidb_vardef::OomAction::Log, 1);
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    let values = tiforth_window_values::read_words(&input, 0, None, &memory).unwrap();
    let page = RecordBatch::try_new(schema.clone(), vec![values; types.len()]).unwrap();
    let mut result = Chunk::new(&types, 1, 1);
    write_page(
        &page,
        0..1,
        PageOutput::aggregate(&schema, &scales),
        &types,
        &mut result,
        &OutputCheck::default(),
        &Boundary::default(),
    )
    .unwrap();
    // Go rounds to the declared scale.
    let mut expected = value.clone();
    assert_eq!(expected.round_in_place(30, RoundMode::HalfUp), None);
    assert_eq!(
        expected.to_string_bytes(),
        b"-1.123456789012345678901234567891"
    );
    let row = result.get_row(0);
    for (i, call) in descriptors.iter().enumerate() {
        let wanted = match call.mode {
            Partial1 | Partial2 => raw,
            // func_sum.go:430 appends the distinct sum unrounded.
            _ if distinct && name == names::SUM => raw,
            _ => expected.to_raw_bytes(),
        };
        assert_eq!(
            row.get_my_decimal(i).to_raw_bytes(),
            wanted,
            "{name} distinct {distinct} {:?}",
            call.mode
        );
    }
}

#[test]
fn sum() {
    // func_sum.go:216
    check_output(names::SUM);
}

#[test]
fn avg() {
    // func_avg.go:103
    check_output(names::AVG);
}

#[test]
fn max() {
    // func_max_min.go:910
    check_output(names::MAX);
}

#[test]
fn min() {
    // func_max_min.go:910
    check_output(names::MIN);
}
