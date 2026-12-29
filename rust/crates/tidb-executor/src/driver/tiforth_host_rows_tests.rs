use super::*;
use tidb_vardef::OomAction;
use tiforth_types::NO_ROW;

fn fields() -> Vec<FieldType> {
    [
        FieldTypeCode::LongLong,
        FieldTypeCode::Float,
        FieldTypeCode::VarString,
        FieldTypeCode::NewDecimal,
    ]
    .map(FieldType::new)
    .into()
}

/// Rows `ids`, whose values and NULLs come from the id.
fn chunk(ids: impl IntoIterator<Item = i64>) -> Chunk {
    let mut chunk = Chunk::new_chunk_with_capacity(&fields(), 4);
    for id in ids {
        chunk.append_int64(0, id);
        match id % 3 {
            0 => chunk.append_null(1),
            _ => chunk.append_float32(1, id as f32 / 2.0),
        }
        match id % 4 {
            0 => chunk.append_null(2),
            1 => chunk.append_bytes(2, b""),
            _ => chunk.append_bytes(2, "x".repeat(id as usize).as_bytes()),
        }
        match id % 5 {
            0 => chunk.append_null(3),
            _ => chunk.append_my_decimal(3, &tidb_datatype::MyDecimal::from_int(id)),
        }
    }
    chunk
}

fn texts(chunk: &Chunk) -> Vec<String> {
    (0..chunk.num_rows())
        .map(|row| format!("{:?}", chunk.get_row(row).get_datum_row(&fields())))
        .collect()
}

fn setup(quota: i64) -> (crate::StatementMemory, Arc<Tracker>, Arc<ChunkColumns>) {
    let statement = crate::StatementMemory::new(quota, OomAction::Cancel, 1);
    let tracker = statement.operator_tracker(7);
    let columns = ChunkColumns::new(fields(), &statement, tracker.clone());
    (statement, tracker, columns)
}

fn copied(rows: &HostRows) -> Vec<String> {
    let mut output = Chunk::new_chunk_with_capacity(&fields(), 4);
    append_rows(rows, None, &mut output);
    texts(&output)
}

/// Rows of two chunks, the second read through a selection, in every form a
/// page can name them in: each copies, gathers and restores the same rows.
#[test]
fn every_row_map_copies_gathers_and_restores_the_rows_it_names() {
    let (_statement, tracker, columns) = setup(1 << 30);
    let first = columns.hold(chunk(0..7)).unwrap();
    let mut selected = chunk(7..20);
    selected.set_sel(Some(vec![12, 3, 0, 5]));
    let second = columns.hold(selected).unwrap();
    let list = columns.list(&[first, second]).unwrap();
    assert_eq!(list.rows(), [7, 4]);

    let runs = |runs: &[(u32, u32, u32)]| {
        let run = |&(chunk, first, count): &(u32, u32, u32)| tiforth_types::HostRun {
            chunk: Some(chunk),
            first,
            count,
        };
        RowMap::Runs(runs.iter().map(run).collect::<Vec<_>>().into())
    };
    let cases = [
        (runs(&[(0, 0, 7)]), vec![0, 1, 2, 3, 4, 5, 6]),
        (runs(&[(1, 1, 2), (0, 5, 1), (1, 0, 1)]), vec![10, 7, 5, 19]),
        (
            RowMap::Indexed {
                chunk: None,
                row: vec![6, 6, 1].into(),
            },
            vec![6, 6, 1],
        ),
        (
            RowMap::Indexed {
                chunk: Some(vec![1, 0, 1, 1].into()),
                row: vec![3, 2, 0, 3].into(),
            },
            vec![12, 2, 19, 12],
        ),
        (runs(&[]), vec![]),
    ];
    for (map, ids) in cases {
        let expected = texts(&chunk(ids.iter().copied()));
        let rows = HostRows::new(columns.clone(), list.clone(), map);
        assert_eq!(copied(&rows), expected);

        let gathered = columns.gather(&rows).unwrap();
        let gathered = HostRows::whole(columns.clone(), gathered);
        assert_eq!(copied(&gathered), expected);

        let mut file = Vec::new();
        let write = &mut |bytes: &[u8]| {
            file.extend_from_slice(bytes);
            Ok(())
        };
        columns.encode(&rows, write).unwrap();
        assert_eq!(columns.encoded_len(&rows).unwrap(), file.len());
        let mut input = file.as_slice();
        let restored = columns.decode(ids.len(), &mut input).unwrap();
        assert!(input.is_empty(), "every byte is read");
        let restored = HostRows::whole(columns.clone(), restored);
        assert_eq!(copied(&restored), expected);
    }
    drop(list);
    assert_eq!(tracker.bytes_consumed(), 0);
}

#[test]
fn a_chunk_is_charged_to_the_executor_until_its_last_page_is_gone() {
    let (statement, tracker, columns) = setup(1 << 30);
    let input = chunk(0..64);
    let bytes = input.memory_usage();
    let rows = columns.page(input).unwrap();
    assert_eq!(tracker.bytes_consumed(), bytes);
    assert_eq!(statement.stmt_tracker().bytes_consumed(), bytes);
    let part = rows.slice(3, 1);
    let list = columns.list(&[rows.chunks().clone()]).unwrap();
    drop(rows);
    assert_eq!(tracker.bytes_consumed(), bytes);
    drop((part, list));
    assert_eq!(tracker.bytes_consumed(), 0);
    assert_eq!(statement.stmt_tracker().bytes_consumed(), 0);
}

#[test]
fn a_copy_over_the_quota_is_denied_and_leaves_no_charge() {
    let input = chunk(0..64);
    let bytes = input.memory_usage();
    let (statement, tracker, columns) = setup(bytes + bytes / 2);
    let rows = columns.page(input).unwrap();
    assert!(statement.check().is_ok());
    assert!(matches!(columns.gather(&rows), Err(HostError::Denied)));
    assert_eq!(tracker.bytes_consumed(), bytes);
}

#[test]
#[should_panic]
fn no_row_is_not_a_row_of_the_host() {
    let (_statement, _, columns) = setup(1 << 30);
    let chunks = columns.hold(chunk(0..2)).unwrap();
    let map = RowMap::Indexed {
        chunk: None,
        row: vec![NO_ROW].into(),
    };
    copied(&HostRows::new(columns, chunks, map));
}
