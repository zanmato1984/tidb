use super::*;
use arrow_array::ArrayRef;
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use tidb_datatype::FieldTypeCode;

fn result_page() -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("count", DataType::Int64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(0..513)) as ArrayRef,
            Arc::new(Int64Array::from_iter_values(1_000..1_513)) as ArrayRef,
        ],
    )
    .unwrap()
}

fn output() -> Chunk {
    let fields = [
        FieldType::new(FieldTypeCode::LongLong),
        FieldType::new(FieldTypeCode::LongLong),
    ];
    Chunk::new(&fields, 32, 32)
}

#[test]
fn native_spill_packs_internal_pages_to_the_callers_demand() {
    let batch = result_page();
    let declared = batch.schema();
    for demand in [32, 7] {
        let mut req = output();
        req.set_required_rows(demand as isize, 32);
        let mut offset = 0;
        let mut requests = Vec::new();
        let mut take = |remaining: NonZeroUsize| {
            requests.push(remaining.get());
            if offset == batch.num_rows() {
                return Ok(None);
            }
            // A BP page is seventeen rows, with a parked suffix if the
            // native caller asks for fewer remaining rows.
            let len = remaining
                .get()
                .min(17 - offset % 17)
                .min(batch.num_rows() - offset);
            let page = batch.slice(offset, len);
            offset += len;
            Ok(Some(Arc::new(page)))
        };
        let mut chunks = Vec::new();
        let mut consumed = 0;
        loop {
            req.reset();
            fill_aggregate_chunk(
                &mut req,
                NonZeroUsize::new(demand).unwrap(),
                &mut take,
                |req, page| append_count_page(req, page, Some([1, 0]), &declared),
            )
            .unwrap();
            if req.num_rows() == 0 {
                break;
            }
            chunks.push(req.num_rows());
            for row in 0..req.num_rows() {
                let row = req.get_row(row);
                assert_eq!(row.get_int64(0), consumed + 1_000);
                assert_eq!(row.get_int64(1), consumed);
                consumed += 1;
            }
        }
        let mut expected = vec![demand; 513 / demand];
        expected.push(513 % demand);
        assert_eq!(chunks, expected);
        assert_eq!(consumed, 513);
        if demand == 32 {
            assert_eq!(&requests[..3], &[32, 15, 32]);
        } else {
            assert_eq!(&requests[..4], &[7, 7, 7, 4]);
        }
    }
}

#[test]
fn native_spill_preserves_later_error_in_the_same_next() {
    let batch = result_page();
    let declared = batch.schema();
    let mut req = output();
    let mut pulls = 0;
    let error = fill_aggregate_chunk(
        &mut req,
        NonZeroUsize::new(32).unwrap(),
        |remaining| {
            pulls += 1;
            match pulls {
                1 => {
                    assert_eq!(remaining.get(), 32);
                    Ok(Some(Arc::new(batch.slice(0, 5))))
                }
                2 => {
                    assert_eq!(remaining.get(), 27);
                    Err(ExecError::SpillFailed("deferred run read failed".into()))
                }
                _ => panic!("a terminal spill error must stop the native request"),
            }
        },
        |req, page| append_count_page(req, page, None, &declared),
    )
    .unwrap_err();
    assert!(
        matches!(error, ExecError::SpillFailed(message) if message == "deferred run read failed")
    );
    assert_eq!(pulls, 2);
    // As with native serial HashAgg, the bytes are still in the caller's
    // Chunk, but the entire native Next returned an error.
    assert_eq!(req.num_rows(), 5);
}

/// The COUNT key route checks its result where the host receives it
/// (docs/requirements.md#declared-not-null-at-host-receipt). The key field
/// carries the NULL group; the declaration decides whether it is delivered.
#[test]
fn a_null_group_is_checked_against_the_declared_result() {
    let carried = Arc::new(ArrowSchema::new(vec![
        Field::new("key", DataType::Int64, true),
        Field::new("count", DataType::Int64, false),
    ]));
    let page = RecordBatch::try_new(
        carried,
        vec![
            Arc::new(Int64Array::from(vec![Some(1), None, Some(2)])) as ArrayRef,
            Arc::new(Int64Array::from(vec![4, 3, 5])) as ArrayRef,
        ],
    )
    .unwrap();
    let declared = |nullable| {
        Arc::new(ArrowSchema::new(vec![
            Field::new("key", DataType::Int64, nullable),
            Field::new("count", DataType::Int64, false),
        ]))
    };
    // A key declared NOT NULL: the page is rejected before any row is written.
    let mut req = output();
    let error = append_count_page(&mut req, &page, Some([1, 0]), &declared(false)).unwrap_err();
    assert!(
        format!("{error:?}").contains("TiForth SQL fragment output: NullabilityViolation"),
        "{error:?}"
    );
    assert_eq!(req.num_rows(), 0);
    // A nullable key delivers the NULL group.
    let mut req = output();
    append_count_page(&mut req, &page, None, &declared(true)).unwrap();
    assert!(req.get_row(1).is_null(0));
    assert_eq!(req.get_row(1).get_int64(1), 3);
    // A CountProjection that drops the key delivers every count, the NULL
    // group's included.
    let projected = page.project(&[1]).unwrap();
    let count_only = Arc::new(declared(false).project(&[1]).unwrap());
    let mut req = Chunk::new(&[FieldType::new(FieldTypeCode::LongLong)], 32, 32);
    append_count_page(&mut req, &projected, None, &count_only).unwrap();
    let counts: Vec<_> = (0..req.num_rows())
        .map(|row| req.get_row(row).get_int64(0))
        .collect();
    assert_eq!(counts, [4, 3, 5]);
}
