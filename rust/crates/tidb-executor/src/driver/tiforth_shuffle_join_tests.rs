//! A MergeJoin in the workers of a Shuffle, in TiForth: one segment, whose
//! Sorts split both sides among the join's tasks.
//!
//! The rows expected are those of the MergeJoin without a Shuffle. The native
//! Shuffle, as Go's, loses matches where the keys of the sides are encoded
//! differently (docs/requirements.md of TiForth, "Design decisions at semantic
//! boundaries").
use super::tiforth_segments::SIDE_INPUT;
use super::tiforth_shuffle_tests::{opens, sorted};
use super::tiforth_sort::tests::{memory, spilling, Fixture, Run};
use super::*;
use crate::ExecError;
use std::sync::mpsc;
use std::time::Duration;

const JOINED: usize = 300;

/// A NULL in one of seven rows, but in the column `nn`, and values that repeat
/// and are not all on both sides.
fn row(id: usize, side: usize) -> String {
    let seed = id * [7919, 104_729][side] % [61, 83][side];
    let or_null = |at: usize, value: String| match (id + at).is_multiple_of(7) {
        true => "NULL".to_owned(),
        false => value,
    };
    let hours = format!("'2024-03-{:02} {:02}:30:00'", seed / 24 + 9, seed % 24);
    let word = ["a", "A", "b", "B ", "\u{e4}"][(seed + id) % 5];
    [
        id.to_string(),
        or_null(0, format!("{}", seed as i64 - 20)),
        format!("{}", seed as i64 - 20),
        or_null(1, seed.to_string()),
        or_null(2, format!("{seed}.50")),
        or_null(3, format!("'{word}{}'", ["", " "][id % 2])),
        or_null(4, hours),
        or_null(5, format!("{}", seed as f64 / 4.0)),
        or_null(6, format!("'{}'", ["1", "1.0", "2.5", "\"x\""][seed % 4])),
        or_null(0, format!("'[{}]'", ["0", "-0", "1"][seed % 3])),
    ]
    .join(", ")
}

/// `l` and `r`, whose columns of one name have other types, and `e`, which is
/// `r` without rows.
fn fixture(rows: usize, zone: tidb_datatype::SessionTimeZone) -> Fixture {
    let mut fixture = Fixture::new();
    fixture.zone = zone;
    let columns = [
        "d DECIMAL(20,2), c VARCHAR(20) COLLATE utf8mb4_general_ci, t TIMESTAMP",
        "d DECIMAL(20,5), c VARCHAR(30) COLLATE utf8mb4_general_ci, t DATETIME",
    ];
    for (table, side) in [("l", 0), ("r", 1), ("e", 1)] {
        fixture.create(&format!(
            "CREATE TABLE {table} (id BIGINT, i BIGINT, nn BIGINT NOT NULL, u BIGINT UNSIGNED, \
             {}, f DOUBLE, j JSON, v VECTOR)",
            columns[side]
        ));
        if table != "e" {
            let rows: Vec<_> = (0..rows).map(|id| format!("({})", row(id, side))).collect();
            fixture.insert(&format!("INSERT INTO {table} VALUES {}", rows.join(", ")));
        }
    }
    fixture.merge_join = Some(1);
    fixture
}

fn utc() -> Fixture {
    fixture(JOINED, tidb_datatype::SessionTimeZone::utc())
}

/// `sql` in TiForth with `workers` workers.
fn shuffled(fixture: &mut Fixture, sql: &str, workers: usize) -> Run {
    fixture.merge_join = Some(workers);
    let run = fixture.run(sql, true, memory(1 << 30));
    fixture.merge_join = Some(1);
    for operator in ["Shuffle", "Sort", "MergeJoin"] {
        let native = opens(&run, &format!("{operator} native"));
        assert_eq!(native, 0, "{sql}: {operator}: {:#?}", run.events);
    }
    let shuffles = opens(&run, "Shuffle tiforth");
    assert!(shuffles > 0, "{sql}: no Shuffle: {:#?}", run.events);
    assert_eq!(run.after_close, 0, "{sql}");
    run
}

/// The rows of `sql` in no order: with a Shuffle in TiForth those of the join
/// without one, natively.
fn compare(fixture: &mut Fixture, sql: &str) -> (Vec<String>, Run) {
    let expected = fixture.run(sql, false, memory(1 << 30));
    assert!(opens(&expected, "MergeJoin native") > 0, "{sql}: no join");
    let run = shuffled(fixture, sql, 4);
    assert_eq!(sorted(&run), sorted(&expected), "{sql}");
    (sorted(&run).unwrap(), run)
}

fn joined_on(on: &str) -> String {
    format!("SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id FROM l JOIN r ON {on}")
}

/// Keys of one type, and of types that differ in their sign, scale, length and
/// nullability; NULL keys match nothing.
#[test]
fn keys_of_every_type_match() {
    let mut fixture = utc();
    for on in [
        "l.i = r.i",
        "l.i = r.u",
        "l.u = r.i",
        "l.nn = r.i",
        "l.i = r.nn",
        "l.c = r.c",
        "l.t = r.t",
        "l.f = r.f",
        "l.c = r.c AND l.i = r.i",
    ] {
        let (rows, _) = compare(&mut fixture, &joined_on(on));
        assert!(rows.len() > 20, "{on}: {}", rows.len());
    }
}

/// The native Shuffle loses matches of these: Go TiDB's hash of a DECIMAL
/// holds its declared precision and scale.
#[test]
fn decimal_keys_of_two_scales_match() {
    let (rows, _) = compare(&mut utc(), &joined_on("l.d = r.d"));
    assert!(rows.len() > 100, "{}", rows.len());
}

/// And of these: it takes the hash of a TIMESTAMP in UTC, and of a DATETIME
/// as it is.
#[test]
fn a_timestamp_key_matches_a_datetime_in_the_session_zone() {
    let zone = tidb_datatype::SessionTimeZone::Fixed {
        name: "+08:00".to_owned(),
        offset_secs: 8 * 3600,
    };
    let (rows, _) = compare(&mut fixture(JOINED, zone), &joined_on("l.t = r.t"));
    assert!(rows.len() > 100, "{}", rows.len());
}

/// `1` and `1.0`, and `[0]` and `[-0]`, are equal wherever a chunk ends and on
/// however many tasks, unlike natively.
#[test]
fn json_and_vector_keys_join_by_value() {
    let mut fixture = utc();
    for on in ["l.j = r.j", "l.v = r.v"] {
        let sql = joined_on(on);
        let expected = fixture.run(&sql, true, memory(1 << 30));
        let run = shuffled(&mut fixture, &sql, 4);
        assert_eq!(sorted(&run), sorted(&expected), "{sql}");
        assert!(run.rows.unwrap().len() > 100, "{sql}");
    }
}

/// Every type of join, and members of its segment around it.
const SHAPES: &[&str] = &[
    "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id FROM l LEFT JOIN r ON l.i = r.i",
    "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id, l.c FROM l RIGHT JOIN r ON l.i = r.i",
    "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id FROM l JOIN r ON l.i = r.i AND l.id < r.id",
    "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id FROM l LEFT JOIN r ON l.i = r.i AND l.id < r.id",
    "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id FROM l RIGHT JOIN r ON l.i = r.i AND l.id < r.id",
    "SELECT l.id FROM l WHERE EXISTS (SELECT 1 FROM r WHERE r.i = l.i AND r.id > l.id)",
    "SELECT l.id FROM l WHERE NOT EXISTS (SELECT 1 FROM r WHERE r.i = l.i AND r.id > l.id)",
    "SELECT l.id, EXISTS (SELECT 1 FROM r WHERE r.i = l.i AND r.id > l.id) FROM l",
    "SELECT l.id, NOT EXISTS (SELECT 1 FROM r WHERE r.i = l.i AND r.id > l.id) FROM l",
    // Above it.
    "SELECT /*+ MERGE_JOIN(l, r) */ l.id + r.id, r.c FROM l JOIN r ON l.i = r.i",
    "SELECT /*+ MERGE_JOIN(l, r) */ l.id + 1 FROM l LEFT JOIN r ON l.i = r.i WHERE r.id IS NULL OR r.id > l.id",
    "SELECT /*+ MERGE_JOIN(l, r) HASH_AGG() */ l.u, COUNT(*), SUM(r.d) FROM l JOIN r ON l.i = r.i GROUP BY l.u, l.i",
    "SELECT /*+ MERGE_JOIN(l, r) */ COUNT(*), SUM(l.id * r.id) FROM l JOIN r ON l.i = r.i",
    // On its sides, and keys that are computed there.
    "SELECT /*+ MERGE_JOIN(l, r) */ l.id, r.id FROM l JOIN r ON l.i + 1 = r.i AND l.id > 3 AND r.id < 250",
    "SELECT /*+ MERGE_JOIN(l, x) */ l.id, x.n FROM l JOIN (SELECT /*+ HASH_AGG() */ i, COUNT(*) AS n FROM r GROUP BY i) x ON l.i = x.i",
    // No row on a side.
    "SELECT /*+ MERGE_JOIN(l, e) */ l.id, e.id FROM l LEFT JOIN e ON l.i = e.i",
    "SELECT /*+ MERGE_JOIN(l, e) */ l.id, e.id FROM l RIGHT JOIN e ON l.i = e.i",
    "SELECT /*+ MERGE_JOIN(l, e) */ l.id, e.id FROM l JOIN e ON l.i = e.i",
];

#[test]
fn a_shuffled_join_matches_the_join() {
    let mut fixture = utc();
    for sql in SHAPES {
        for workers in [1, 5] {
            (fixture.workers, fixture.hash_agg) = (workers, workers);
            compare(&mut fixture, sql);
        }
    }
}

/// Its rows come in no order, which a Sort or a TopN above gives them. Bare
/// columns would ask the join itself for their order, which then has no
/// Shuffle.
#[test]
fn an_order_above_a_shuffled_join_holds() {
    let mut fixture = utc();
    for limit in ["", " LIMIT 9, 80"] {
        let sql = format!(
            "{} ORDER BY r.id - l.id * 1000{limit}",
            joined_on("l.i = r.i")
        );
        let expected = fixture.run(&sql, false, memory(1 << 30));
        let run = shuffled(&mut fixture, &sql, 4);
        assert_eq!(run.rows, expected.rows, "{sql}");
    }
}

/// CRC32 is the host's own, and needs no session.
#[test]
fn a_condition_over_both_sides_calls_a_function_of_the_host() {
    let mut fixture = utc();
    for on in [
        "l.i = r.i AND l.id + r.id > CRC32(l.c) % 97",
        "l.i = r.i AND BIT_COUNT(l.id) > BIT_COUNT(r.id)",
    ] {
        let (rows, _) = compare(&mut fixture, &joined_on(on));
        assert!(rows.len() > 20, "{on}: {}", rows.len());
    }
}

#[test]
fn a_limit_above_a_shuffled_join_ends_it() {
    let sql = format!("{} LIMIT 3, 40", joined_on("l.i = r.i"));
    let run = shuffled(&mut utc(), &sql, 4);
    assert_eq!(run.rows.unwrap().len(), 40);
}

/// Once for each outer row, which its condition reads.
#[test]
fn a_shuffled_join_opened_again_matches_the_join() {
    let mut fixture = utc();
    let sql = "SELECT k, (SELECT /*+ NO_DECORRELATE() MERGE_JOIN(l, r) */ SUM(l.id * r.id) \
               FROM l JOIN r ON l.i = r.i WHERE (l.id + r.id) % o.k = 0) FROM o";
    let (rows, run) = compare(&mut fixture, sql);
    assert_eq!(rows.len(), 3);
    assert!(opens(&run, "Shuffle tiforth") > 1, "{:#?}", run.events);
}

/// The rows of either side fail, over an empty side and over one with rows.
#[test]
fn a_side_that_fails_fails_the_join() {
    let mut fixture = utc();
    for kind in ["JOIN", "LEFT JOIN", "RIGHT JOIN"] {
        for other in ["r", "e"] {
            for on_left in [true, false] {
                let failing = "(SELECT i, id + 9223372036854775700 AS w FROM l) x";
                let (left, right) = match on_left {
                    true => (failing, other),
                    false => (other, failing),
                };
                let sql = format!(
                    "SELECT /*+ MERGE_JOIN(x, {other}) */ x.w, {other}.id \
                     FROM {left} {kind} {right} ON x.i = {other}.i"
                );
                let expected = fixture.run(&sql, false, memory(1 << 30));
                assert!(expected.rows.is_err(), "{sql}");
                let run = shuffled(&mut fixture, &sql, 4);
                assert_eq!(run.rows, expected.rows, "{sql}");
            }
        }
    }
}

#[test]
fn a_shuffled_join_that_is_killed_holds_nothing() {
    let mut fixture = utc();
    fixture.merge_join = Some(4);
    let killed = memory(1 << 30);
    killed
        .sql_killer()
        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
    let run = fixture.run(&joined_on("l.i = r.i"), true, killed);
    assert!(run.rows.is_err());
    assert_eq!(run.after_close, 0);
}

/// Both Sorts write the rows of every task to files, also when neither side is
/// ahead of the other: then each Sort holds less than a tenth of the quota when
/// the statement reaches it.
///
/// The peak that the quota is taken from is that of sides read in step. It is
/// within 4 % in every run, and 20 % less in some where one side is ahead. In
/// step, Sorts that each ask for their own rows only need 0.54 of it, and Sorts
/// that ask together 0.48.
#[test]
fn a_shuffled_join_over_its_quota_spills() {
    let mut fixture = fixture(12 * JOINED, tidb_datatype::SessionTimeZone::utc());
    let sql = "SELECT /*+ MERGE_JOIN(l, r) */ l.id, l.c, l.j, r.id, r.c, r.j \
               FROM l JOIN r ON l.i = r.i AND l.id = r.id";
    let (rows, _) = compare(&mut fixture, sql);
    assert!(rows.len() > 20, "{}", rows.len());
    read_in_step();
    let resident = shuffled(&mut fixture, sql, 4);
    SIDE_INPUT.set(None);
    let quota = resident.peak * 13 / 25;
    fixture.merge_join = Some(4);
    for in_step in [false, true] {
        if in_step {
            read_in_step();
        }
        let dir = tempfile::tempdir().unwrap();
        let spilled = fixture.run(sql, true, spilling(quota, dir.path()));
        SIDE_INPUT.set(None);
        assert_eq!(sorted(&spilled).as_ref(), Ok(&rows), "in step: {in_step}");
        let writes = spilled.spill("writes");
        assert_eq!(writes.len(), 2, "{:#?}", spilled.events);
        assert!(writes.iter().sum::<i64>() > 0, "{:#?}", spilled.events);
        assert_eq!(
            (spilled.spill("live"), spilled.after_close),
            (vec![0; 2], 0)
        );
        assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    }
}

/// Has each side of the next join return a chunk only once the other is asked
/// for as many.
fn read_in_step() {
    let ((to_right, from_left), (to_left, from_right)) = (mpsc::channel(), mpsc::channel());
    let sides = [(to_right, from_right), (to_left, from_left)].map(Some);
    let sides = std::cell::RefCell::new(sides);
    SIDE_INPUT.set(Some(Box::new(move |side, child| {
        Box::new(Side {
            child,
            held: None,
            ends: None,
            step: sides.borrow_mut()[side].take(),
        })
    })));
}

/// The native input of a side, which returns no row before `held` ends, and
/// ends `ends` once it has returned all. With `step`, each read tells the other
/// side and waits for its read, until that side has returned all.
struct Side {
    child: Box<dyn Executor>,
    held: Option<mpsc::Receiver<()>>,
    ends: Option<mpsc::Sender<()>>,
    step: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>,
}

impl Executor for Side {
    fn open(&mut self) -> Result<(), ExecError> {
        self.child.open()
    }

    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        if let Some(held) = self.held.take() {
            if held.recv_timeout(Duration::from_secs(30)).is_err() {
                return Err(ExecError::internal("the other side was not read"));
            }
        }
        if let Some((read, other)) = &self.step {
            // The other side can have ended.
            let _ = read.send(());
            if let Err(mpsc::RecvTimeoutError::Timeout) =
                other.recv_timeout(Duration::from_secs(30))
            {
                return Err(ExecError::internal("the other side was not read"));
            }
        }
        self.child.next(req)?;
        if req.num_rows() == 0 {
            self.step = None;
            if let Some(ends) = self.ends.take() {
                ends.send(()).unwrap();
            }
        }
        Ok(())
    }

    fn close(&mut self) -> Result<(), ExecError> {
        self.child.close()
    }

    fn schema(&self) -> &Schema {
        self.child.schema()
    }

    fn ret_field_types(&self) -> &[FieldType] {
        self.child.ret_field_types()
    }

    fn init_cap(&self) -> usize {
        self.child.init_cap()
    }

    fn max_chunk_size(&self) -> usize {
        self.child.max_chunk_size()
    }

    fn new_chunk(&self) -> Chunk {
        self.child.new_chunk()
    }
}

/// One side returns nothing until the other has been read to its end.
#[test]
fn a_side_is_read_while_the_other_waits() {
    let mut fixture = utc();
    let sql = joined_on("l.i = r.i");
    let expected = fixture.run(&sql, false, memory(1 << 30));
    for waiting in [0, 1] {
        let (ends, held) = mpsc::channel();
        let ends = std::cell::Cell::new(Some(ends));
        let held = std::cell::Cell::new(Some(held));
        SIDE_INPUT.set(Some(Box::new(move |side, child| {
            Box::new(Side {
                child,
                held: (side == waiting).then(|| held.take()).flatten(),
                ends: (side != waiting).then(|| ends.take()).flatten(),
                step: None,
            })
        })));
        let run = shuffled(&mut fixture, &sql, 4);
        SIDE_INPUT.set(None);
        assert_eq!(sorted(&run), sorted(&expected), "side {waiting} waits");
    }
}
