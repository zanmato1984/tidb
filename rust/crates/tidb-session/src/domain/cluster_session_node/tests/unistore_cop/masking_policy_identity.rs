// Copyright 2026 PingCAP, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! A masking policy decides who sees a column by the identity functions its
//! plan defers. Each execution evaluates them for the session that runs it,
//! whoever built or last ran the plan it shares, on both routes: this file's
//! answers are the same with TiForth on and off.

use super::sql_kit::login;
use super::table_mode::{run, text};
use super::*;

/// What a session reads of the identity functions outside a policy, where the
/// plan folds them.
const IDENTITY: &str =
    "concat_ws('|', user(), current_user(), session_user(), system_user(), current_role())";

/// `root`, whom the policy lets read `c`, and `u1`, whom it does not.
fn prepare(
    instance: bool,
) -> (
    UnistoreClusterStack,
    Arc<ConfiguredUserStore>,
    Session,
    Session,
) {
    let (stack, users) = cop_backed_stack();
    let mut root = stack.factory.open_session(session_context(2151)).unwrap();
    for sql in [
        "create database if not exists test",
        "use test",
        "create table t(id int primary key, g int, c varchar(100), who varchar(200))",
        "insert into t values (1, 1, 'ant', 'x'), (2, 1, 'bee', 'y'), (3, 2, 'cat', 'z')",
        "create masking policy pc on t(c) as case when current_user() = 'root@%' then c else mask_full(c) end enable",
        "create user 'u1'@'%' identified by 'pw'",
        "create role 'r1'",
        "grant select on test.* to 'u1'@'%'",
        "grant 'r1' to 'u1'@'%'",
    ] {
        run(&mut root, sql);
    }
    run(
        &mut root,
        &format!("create masking policy pw on t(who) as concat({IDENTITY}, ':', who) enable"),
    );
    run(
        &mut root,
        &format!(
            "set global tidb_enable_instance_plan_cache={}",
            u8::from(instance)
        ),
    );
    let user = login(&stack, &users, "u1", 2152);
    (stack, users, root, user)
}

/// Statements over the masked column, each with one parameter that keeps every
/// row, and their rows for a session that reads `c` and for one that reads the
/// mask.
const STATEMENTS: [(&str, &[&str], &[&str]); 5] = [
    (
        "select id, c from t where id > ? order by id",
        &["1 ant", "2 bee", "3 cat"],
        &["1 XXX", "2 XXX", "3 XXX"],
    ),
    (
        "select g, min(c), max(c), count(*) from t where id > ? group by g order by g",
        &["1 ant bee 2", "2 cat cat 1"],
        &["1 XXX XXX 2", "2 XXX XXX 1"],
    ),
    // Groups are of the values, whoever reads them.
    (
        "select c, count(*) from t where id > ? group by c order by c",
        &["ant 1", "bee 1", "cat 1"],
        &["XXX 1", "XXX 1", "XXX 1"],
    ),
    (
        "select id, c, row_number() over (partition by g order by id), sum(id) over (order by id) \
         from t where id > ? order by id",
        &["1 ant 1 1", "2 bee 2 3", "3 cat 1 6"],
        &["1 XXX 1 1", "2 XXX 2 3", "3 XXX 1 6"],
    ),
    (
        "select a.id, max(b.c) from t a join t b on a.g = b.g where a.id > ? group by a.id order by a.id",
        &["1 bee", "2 bee", "3 cat"],
        &["1 XXX", "2 XXX", "3 XXX"],
    ),
];

#[test]
fn a_cached_plan_masks_for_the_user_of_each_execution() {
    for instance in [false, true] {
        for user_first in [false, true] {
            let (_stack, _users, mut root, mut user) = prepare(instance);
            for (at, (sql, _, _)) in STATEMENTS.iter().enumerate() {
                for session in [&mut root, &mut user] {
                    run(session, &format!("prepare s{at} from \"{sql}\""));
                    run(session, "set @low = 0");
                }
            }
            for (at, (sql, seen, masked)) in STATEMENTS.iter().enumerate() {
                for turn in 0..6 {
                    let is_user = (turn % 2 == 0) == user_first;
                    let (session, want) = if is_user {
                        (&mut user, masked)
                    } else {
                        (&mut root, seen)
                    };
                    let case =
                        format!("{sql}, turn {turn}, user first {user_first}, instance {instance}");
                    assert_eq!(
                        text(session, &format!("execute s{at} using @low")),
                        *want,
                        "{case}"
                    );
                    // A cached plan is one user's, in the instance's cache too.
                    let hit = turn > 1;
                    let cached = text(session, "select @@last_plan_from_cache");
                    assert_eq!(cached, [if hit { "1" } else { "0" }], "{case}");
                }
            }
        }
    }
}

#[test]
fn a_policy_reads_the_identity_functions_a_query_reads() {
    let (_stack, _users, mut root, mut user) = prepare(false);
    let who = "select who from t where id > ? order by id";
    for session in [&mut root, &mut user] {
        run(session, &format!("prepare w from '{who}'"));
        run(session, "set @low = 0");
    }
    let mut seen = Vec::new();
    let mut read = |session: &mut Session| {
        let [me] = &text(session, &format!("select {IDENTITY}"))[..] else {
            panic!("one row");
        };
        assert_eq!(me.split('|').count(), 5, "{me}");
        let masked = ["x", "y", "z"].map(|who| format!("{me}:{who}"));
        assert_eq!(text(session, "select who from t order by id"), masked);
        for _ in 0..2 {
            assert_eq!(text(session, "execute w using @low"), masked);
        }
        // The same functions in an expression over a column.
        let plain = ["1", "2", "3"].map(|id| format!("{me}:{id}:test"));
        let sql = format!("select concat({IDENTITY}, ':', id, ':', database()) from t order by id");
        assert_eq!(text(session, &sql), plain);
        seen.push(me.clone());
    };
    read(&mut root);
    read(&mut user);
    // The role changes under the session's cached plan.
    run(&mut user, "set role 'r1'");
    read(&mut user);
    run(&mut user, "set role none");
    read(&mut user);
    assert_eq!(seen[1], seen[3]);
    seen.dedup();
    assert_eq!(seen.len(), 4, "{seen:?}");
}
