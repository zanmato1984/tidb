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

/// A join copies one column at a time, and has NULL where a row has no partner.
#[test]
fn a_column_is_copied_from_every_row_map_with_null_for_no_row() {
    let statement = crate::StatementMemory::new(1 << 30, OomAction::Cancel, 1);
    let tracker = statement.operator_tracker(7);
    let run = |chunk, first, count| tiforth_types::HostRun {
        chunk,
        first,
        count,
    };
    for nullable in [false, true] {
        let columns =
            ChunkColumns::of_join(fields(), &statement, tracker.clone(), nullable, Vec::new());
        let list = [columns.hold(chunk(0..7)), columns.hold(chunk(7..20))].map(Result::unwrap);
        let list = columns.list(&list).unwrap();
        let indexed = |chunk: Option<Vec<u32>>, row: Vec<u32>| RowMap::Indexed {
            chunk: chunk.map(Into::into),
            row: row.into(),
        };
        let mut cases = vec![
            (
                RowMap::Runs(vec![run(Some(1), 1, 11), run(Some(0), 5, 1)].into()),
                (8..19).chain([5]).map(Some).collect::<Vec<_>>(),
            ),
            (
                indexed(None, vec![6, 6, 1]),
                vec![Some(6), Some(6), Some(1)],
            ),
            (
                indexed(Some(vec![1, 0, 1, 1]), vec![12, 2, 0, 3]),
                vec![Some(19), Some(2), Some(7), Some(10)],
            ),
            (indexed(None, vec![]), vec![]),
        ];
        if nullable {
            cases.push((
                RowMap::Runs(vec![run(None, 0, 2), run(Some(0), 5, 1)].into()),
                vec![None, None, Some(5)],
            ));
            cases.push((
                indexed(Some(vec![0, 1, 0]), vec![NO_ROW, 4, NO_ROW]),
                vec![None, Some(11), None],
            ));
            cases.push((indexed(None, vec![NO_ROW; 9]), vec![None; 9]));
        }
        let nothing = columns.list(&[]).unwrap();
        for (map, ids) in cases {
            let absent = ids.iter().all(Option::is_none);
            let mut sources = vec![list.clone()];
            // The list of an empty build.
            sources.extend(absent.then(|| nothing.clone()));
            for source in sources {
                let rows = HostRows::new(columns.clone(), source, map.clone());
                // In another order, behind a row that is there.
                let to = [2, 0, 3, 1];
                let types: Vec<_> = to.map(|column| fields()[column].clone()).into();
                let mut output = Chunk::new_chunk_with_capacity(&types, 4);
                let mut expected = Chunk::new_chunk_with_capacity(&types, 4);
                let ids = [Some(4)].iter().chain(&ids);
                for id in ids {
                    let source = chunk(*id);
                    for (at, &column) in to.iter().enumerate() {
                        match id {
                            Some(_) => expected.append_column_range_from(at, &source, column, 0, 1),
                            None => expected.append_null(at),
                        }
                    }
                }
                let first = HostRows::whole(columns.clone(), columns.hold(chunk([4])).unwrap());
                for (at, &column) in to.iter().enumerate() {
                    append_column(&first, column, &mut output, at);
                    append_column(&rows, column, &mut output, at);
                }
                let texts = |chunk: &Chunk| -> Vec<_> {
                    (0..chunk.num_rows())
                        .map(|row| format!("{:?}", chunk.get_row(row).get_datum_row(&types)))
                        .collect()
                };
                assert_eq!(texts(&output), texts(&expected));
            }
        }
    }
    assert_eq!(tracker.bytes_consumed(), 0);
}

/// The columns that a join's pages have are not held, gathered or written a second
/// time, also the first one, which has the rows of a chunk otherwise.
#[test]
fn the_columns_that_a_join_reads_are_not_kept_twice() {
    let statement = crate::StatementMemory::new(1 << 30, OomAction::Cancel, 1);
    let tracker = statement.operator_tracker(7);
    let of = |read: &[usize]| {
        ChunkColumns::of_join(fields(), &statement, tracker.clone(), false, read.into())
    };
    let written = |rows: &HostRows| {
        let mut bytes = Vec::new();
        let mut output = |part: &[u8]| {
            bytes.extend_from_slice(part);
            Ok(())
        };
        rows.columns().encode(rows, &mut output).unwrap();
        assert_eq!(bytes.len(), rows.columns().encoded_len(rows).unwrap());
        bytes
    };
    let everything = of(&[]).page(chunk(0..20)).unwrap();
    let all = (tracker.bytes_consumed(), written(&everything).len());
    drop(everything);
    let columns = of(&[0, 3]);
    let whole = columns.page(chunk(0..20)).unwrap();
    assert_eq!(whole.len(), 20);
    assert!(tracker.bytes_consumed() < all.0);
    assert!(written(&whole).len() < all.1);
    let map = RowMap::Indexed {
        chunk: None,
        row: vec![19, 3, 3, 8].into(),
    };
    let some = HostRows::new(columns.clone(), whole.chunks().clone(), map);
    let bytes = written(&some);
    let read = columns.decode(4, &mut &bytes[..]).unwrap();
    let read = HostRows::whole(columns.clone(), read);
    let source = chunk([19, 3, 3, 8]);
    for rows in [&some, &some.gathered().unwrap(), &read] {
        assert_eq!(rows.len(), 4);
        for column in [1, 2] {
            let types = [fields()[column].clone()];
            let [mut output, mut expected] =
                [(); 2].map(|()| Chunk::new_chunk_with_capacity(&types, 4));
            append_column(rows, column, &mut output, 0);
            expected.append_column_range_from(0, &source, column, 0, 4);
            let texts = |chunk: &Chunk| {
                let text = |row| format!("{:?}", chunk.get_row(row).get_datum_row(&types));
                (0..chunk.num_rows()).map(text).collect::<Vec<_>>()
            };
            assert_eq!(texts(&output), texts(&expected));
        }
    }
}

#[test]
fn no_lent_chunk_waits_for_its_reader_while_memory_is_short() {
    let bytes = chunk(0..64).memory_usage();
    // Half of the quota is two chunks, not three.
    let (_statement, tracker, columns) = setup(5 * bytes);
    let [first, second, third] = [(); 3].map(|()| columns.lent(chunk(0..64)).unwrap());
    drop(first);
    assert_eq!(tracker.bytes_consumed(), 2 * bytes, "three are too many");
    drop(second);
    assert_eq!(tracker.bytes_consumed(), 2 * bytes, "one waits");
    let more = [(); 2].map(|()| columns.lent(chunk(0..64)).unwrap());
    drop(third);
    assert_eq!(tracker.bytes_consumed(), 2 * bytes, "nor does that one");
    assert!(columns.returned().is_none());
    drop(more);
    columns.end_lending();
    assert_eq!(tracker.bytes_consumed(), 0);
}

#[test]
fn a_lent_chunk_comes_back_until_its_reader_ends() {
    let (_statement, tracker, columns) = setup(1 << 30);
    let input = chunk(0..64);
    let bytes = input.memory_usage();
    let first = columns.lent(input).unwrap();
    let second = columns.lent(chunk(0..64)).unwrap();
    let third = columns.lent(chunk(0..64)).unwrap();
    assert!(columns.returned().is_none(), "a page still names its rows");
    drop(first);
    drop(second);
    assert_eq!(tracker.bytes_consumed(), 3 * bytes, "charged as they wait");
    let again = columns.returned().unwrap();
    assert_eq!((again.num_rows(), again.memory_usage()), (0, bytes));
    assert_eq!(tracker.bytes_consumed(), 2 * bytes, "its reader charges it");
    columns.end_lending();
    assert_eq!(tracker.bytes_consumed(), bytes);
    drop(third);
    assert_eq!(tracker.bytes_consumed(), 0);
    assert!(columns.returned().is_none());
}
