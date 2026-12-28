#!/usr/bin/env python3
"""Record Go TiDB's answers for driver/tiforth_join_tests.rs.

Each statement runs with both hash join versions, those of `merge_cases` once,
with hash joins off. The record keeps its rows as a bag (SQL leaves a join's
order open), its error and its warnings.

Usage: hash_join_go.py GO_TIDB_SERVER
GO_TIDB_SERVER is an unmodified Go TiDB 455ad14a, linked with its commit as
its Makefile does (`-X …/versioninfo.TiDBGitHash=`). Needs pymysql.
"""
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pymysql

GO_TIDB = "455ad14a07c916a0bff17a1eaa880d9fc6a71427"
PORT = 42080
# The conditions stay above the readers: the store would evaluate them.
ROOT_ONLY = ("plus", "div", "cast", "count")
SESSION = [
    "SET tidb_max_chunk_size = 32", "SET tidb_init_chunk_size = 32",
    "SET tidb_hash_join_concurrency = 5",
    "SET tidb_enable_null_aware_anti_join = ON",
]


def nullable(i, every, value):
    return "NULL" if i % every == 0 else value


def table(name, shift):
    """Twelve rows, with a repeated key and a NULL in every column."""
    rows = []
    for i in range(1, 13):
        n = (i * 5 + shift) % 11
        rows.append("({},{},{},{},{},{},{},{})".format(
            i, nullable(i + shift, 5, n % 4), nullable(i + shift, 7, n - 3), nullable(i + shift, 6, f"'s{n % 5}'"),
            nullable(i + shift, 9, "'" + ("Ab", "aB", "b ", "B")[n % 4] + "'"), nullable(i + shift, 8, f"{n % 4}.50"),
            nullable(i + shift, 7, 18446744073709551615 - n % 3 if i % 3 else n % 4), nullable(i + shift, 11, n % 5)))
    return f"INSERT INTO {name} VALUES " + ",".join(rows)


def setup():
    columns = ("(id BIGINT PRIMARY KEY, k BIGINT, v BIGINT, s VARCHAR(20) COLLATE utf8mb4_bin, "
               "c VARCHAR(20) COLLATE utf8mb4_general_ci, d DECIMAL(12,2), u BIGINT UNSIGNED, i INT)")
    # a and b have rows, e has none, n has one of NULLs only.
    statements = [f"CREATE TABLE {name} {columns}" for name in "aben"]
    statements += [table("a", 0), table("b", 3), "INSERT INTO n (id) VALUES (1)"]
    # Three chunks each, of which four rows of one fail `v + 1000 > 0` and
    # warn on a cast of s.
    for name, fails in CHUNKS.items():
        statements.append(f"CREATE TABLE {name} (id BIGINT PRIMARY KEY, k BIGINT, v BIGINT, s VARCHAR(20))")
        statements.append(f"INSERT INTO {name} VALUES " + ",".join(
            f"({i},{i},{9223372036854775000 if i in fails else i},'{'x' if i in fails else ''}{i}')" for i in range(1, 69)))
    # Columns that Go joins to each other without a cast.
    for name, first in (("tl", 1), ("tr", 11)):
        statements.append(f"CREATE TABLE {name} (id BIGINT PRIMARY KEY, f FLOAT, d DOUBLE, dt DATE, dtm DATETIME, ts TIMESTAMP NULL, "
                          "y YEAR, i INT, b BIT(8), e ENUM('1','x','2'), s VARCHAR(10), u BIGINT UNSIGNED)")
        statements.append(f"INSERT INTO {name} VALUES " + ",".join(f"({first + i},{row})" for i, row in enumerate(TYPED)))
    return statements


TYPED = [
    "0.5,0.5,'2020-01-01','2020-01-01 00:00:00','2020-01-01 00:00:00',2001,1,1,'1','1',1",
    "0.1,0.1,'2020-01-02','2020-01-02 01:00:00','2020-01-02 00:00:00',2002,2,2,'x','x',2",
    "-0.0,0.0,'2020-01-03','2020-01-03 00:00:00','2020-01-03 01:00:00',2001,2001,3,'2','2',2001",
    "NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL",
    "0.25,0.5,'2020-01-01','2020-01-03 00:00:00','2020-01-02 01:00:00',2003,-1,1,'x','X',18446744073709551615",
    "2.5,2.5,'2020-01-02','2020-01-01 00:00:00','2020-01-01 00:00:00',2001,3,3,'2','1',3",
]
TYPES = {
    "float_double": "l.f = r.d", "double_float": "l.d = r.f", "date_datetime": "l.dt = r.dtm", "timestamp_datetime": "l.ts = r.dtm",
    "date_timestamp": "l.dt = r.ts", "year_int": "l.y = r.i", "bit_int": "l.b = r.i", "bit_unsigned": "l.b = r.u",
    "enum_int": "l.e = r.i", "unsigned_enum": "l.u = r.e", "enum_bit": "l.e = r.b", "enum_year": "l.e = r.y",
    "enum_string": "l.e = r.s", "enum_enum": "l.e = r.e",
    # One column under two types, and an ENUM as its number and as its label.
    "int_twice": "l.i = r.u AND l.i = r.b", "enum_twice": "l.e = r.i AND l.e = r.s",
}
NULL_TYPED = "SELECT /*+ HASH_JOIN(l, z) */ l.id, z.n FROM tl l {join} JOIN (SELECT NULL AS n FROM tr LIMIT 2) z ON l.{column} {equals} z.n"


CHUNKS = {"first": range(1, 5), "second": range(33, 37), "third": range(65, 69)}
FAILS = {"error": "{}.v + 1000 > 0", "warning": "CAST({}.s AS SIGNED) >= 0"}
BUILDS = {"build_left": "/*+ HASH_JOIN_BUILD(l) */", "build_right": "/*+ HASH_JOIN_BUILD(r) */"}
JOINS = {
    "inner": "SELECT {h} l.id, r.id FROM {l} l JOIN {r} r ON {on}",
    "left": "SELECT {h} l.id, r.id FROM {l} l LEFT JOIN {r} r ON {on}",
    "right": "SELECT {h} l.id, r.id FROM {l} l RIGHT JOIN {r} r ON {on}",
}
SEMI = {
    "exists": "SELECT l.id FROM {l} l WHERE EXISTS (SELECT 1 FROM {r} r WHERE {on})",
    "not_exists": "SELECT l.id FROM {l} l WHERE NOT EXISTS (SELECT 1 FROM {r} r WHERE {on})",
    "exists_value": "SELECT l.id, EXISTS (SELECT 1 FROM {r} r WHERE {on}) FROM {l} l",
    "not_exists_value": "SELECT l.id, NOT EXISTS (SELECT 1 FROM {r} r WHERE {on}) FROM {l} l",
}
IN = {
    "in": "SELECT l.id FROM {l} l WHERE l.{k} IN (SELECT {k} FROM {r} r WHERE {on})",
    "not_in": "SELECT l.id FROM {l} l WHERE l.{k} NOT IN (SELECT {k} FROM {r} r WHERE {on})",
    "in_value": "SELECT l.id, l.{k} IN (SELECT {k} FROM {r} r WHERE {on}) FROM {l} l",
    "not_in_value": "SELECT l.id, l.{k} NOT IN (SELECT {k} FROM {r} r WHERE {on}) FROM {l} l",
}
ON = {
    "null_safe": "l.k <=> r.k", "two_keys": "l.k = r.k AND l.i <=> r.i", "bin": "l.s = r.s", "ci": "l.c = r.c",
    "decimal": "l.d = r.d", "unsigned": "l.u = r.u", "signed_unsigned": "l.k = r.u", "int_decimal": "l.k = r.d",
    "bin_ci": "l.s = r.c", "pair": "l.k = r.k AND l.v < r.v", "pair_null": "l.k = r.k AND l.v + r.v",
    "pair_error": "l.k = r.k AND l.v + r.v + 9223372036854775800 > 0",
    # One pair of a row fails, after another one that matches it.
    "pair_error_past": "l.k = r.k AND l.v * 10 + r.v * -1 + 9223372036854775744 > 0",
    "pair_warning": "l.k = r.k AND CAST(r.s AS SIGNED) >= l.v", "no_key": "l.v < r.v", "cross": "1 = 1",
}


V2_ONLY = "exists/build_left/"


def cases():
    kinds = {f"{name}/{build}": sql.replace("{h}", hint) for name, sql in JOINS.items() for build, hint in BUILDS.items()} | SEMI
    # Only V2 builds a semi join's left side (`V2_ONLY`).
    for name in ("exists", "not_exists"):
        kinds[f"{name}/build_left"] = SEMI[name].replace("SELECT", "SELECT " + BUILDS["build_left"], 1)
    for kind, sql in kinds.items():
        for l, r in ("ab", "ae", "ea", "an", "nb"):
            yield f"tables/{kind}/{l}{r}", sql.format(l=l, r=r, on="l.k = r.k")
        for name, on in ON.items():
            # An EXISTS without a condition on both sides is no join.
            if name != "cross" or "exists" not in kind:
                yield f"on/{kind}/{name}", sql.format(l="a", r="b", on=on)
        # One side's own condition fails; the other side has rows, or none.
        for side in "lr":
            for (fails, on), when, (other, name) in (
                    (f, c, o) for f in FAILS.items() for c in CHUNKS for o in (("rows", "b"), ("empty", "e"))):
                l, r = (when, name) if side == "l" else (name, when)
                yield f"side/{kind}/{side}_{fails}_{when}_{other}", sql.format(l=l, r=r, on=f"l.k = r.k AND {on.format(side)}")
    for name, sql in IN.items():
        for key in "kc":
            for l, r in ("ab", "ae", "ea", "an", "nb", "ne"):
                yield f"in/{name}/{key}/{l}{r}", sql.format(k=key, l=l, r=r, on="1 = 1")
        for pair, on in {"key": "l.i = r.i", "pair": "l.v < r.v", "pair_null": "l.v + r.v"}.items():
            yield f"in/{name}/{pair}", sql.format(k="k", l="a", r="b", on=on)
    for name, on in TYPES.items():
        for kind in ("inner/build_left", "inner/build_right", "left/build_right", "exists", "not_exists"):
            yield f"types/{kind}/{name}", kinds[kind].format(l="tl", r="tr", on=on)
    for join in ("", "LEFT"):
        for column in "se":
            for name, equals in (("equal", "="), ("null_safe", "<=>")):
                yield f"types/{join.lower() or 'inner'}/null_{name}/{column}", NULL_TYPED.format(join=join, column=column, equals=equals)
    for l, r in ("ei", "es", "fd"):
        yield f"types/not_in/{l}{r}", f"SELECT l.id, l.{l} NOT IN (SELECT {r} FROM tr r WHERE r.id > l.id + 9) FROM tl l"
    yield "around/over_agg", "SELECT /*+ HASH_JOIN(l, z) */ l.id, z.n FROM a l JOIN (SELECT k, COUNT(*) AS n FROM b GROUP BY k) z ON l.k = z.k"
    yield "around/under_agg", "SELECT /*+ HASH_JOIN(l, r) HASH_AGG() */ l.v, COUNT(*) FROM a l JOIN b r ON l.k = r.k GROUP BY l.v"
    yield "around/over_join", "SELECT /*+ HASH_JOIN(l, r, x) */ l.id, r.id, x.id FROM a l JOIN b r ON l.k = r.k JOIN a x ON r.v = x.v"
    yield "around/count_subquery", "SELECT l.id, (SELECT COUNT(*) FROM b r WHERE r.k = l.k) FROM a l"
    # A side that is no table and of which the statement reads no column.
    empty = "(SELECT * FROM b WHERE 1 = 0)"
    yield "dual/left", f"SELECT l.id FROM a l LEFT JOIN {empty} r ON l.v > 1"
    yield "dual/right", f"SELECT r.id FROM {empty} l RIGHT JOIN a r ON r.v > 1"
    yield "dual/cross", f"SELECT l.id FROM a l LEFT JOIN {empty} r ON 1 = 1"
    yield "dual/no_column", f"SELECT 1 FROM {empty} l JOIN {empty} r ON RAND() < 2"
    # An aggregate below the join: an unmatched row takes COUNT's 0, or NULL.
    yield "pushed_agg/count", "SELECT /*+ HASH_JOIN(l, r) */ l.id, COUNT(r.v), MAX(r.v) FROM a l LEFT JOIN b r ON l.k = r.k GROUP BY l.id"
    yield "pushed_agg/max", "SELECT /*+ HASH_JOIN(l, r) */ l.id, MAX(r.v), SUM(r.v) FROM a l LEFT JOIN b r ON l.k = r.k GROUP BY l.id"
    yield ("around/apply_inner", "SELECT l.id, (SELECT /*+ NO_DECORRELATE() HASH_JOIN(r, x) */ COUNT(x.id) FROM b r LEFT JOIN a x "
           "ON r.k = x.k AND x.v + r.v > l.v AND r.i > l.i) FROM a l")


def merge_cases():
    """Joins that Go merges where it may not hash: each has an `=` to sort by."""
    # Go sorts by no `<=>`.
    conditions = ON | {"two_keys": "l.k = r.k AND l.i = r.i"}
    for kind, sql in (JOINS | SEMI).items():
        for l, r in ("ab", "ae", "ea", "ee", "an", "nb"):
            yield f"tables/{kind}/{l}{r}", sql.format(h="", l=l, r=r, on="l.k = r.k")
        for name, on in conditions.items():
            if name not in ("null_safe", "no_key", "cross"):
                yield f"on/{kind}/{name}", sql.format(h="", l="a", r="b", on=on)
        for side in "lr":
            for (fails, on), when, (other, name) in (
                    (f, c, o) for f in FAILS.items() for c in CHUNKS for o in (("rows", "b"), ("empty", "e"))):
                l, r = (when, name) if side == "l" else (name, when)
                yield f"side/{kind}/{side}_{fails}_{when}_{other}", sql.format(h="", l=l, r=r, on=f"l.k = r.k AND {on.format(side)}")
    for name, sql in IN.items():
        yield f"in/{name}/key", sql.format(k="k", l="a", r="b", on="l.i = r.i")
        yield f"in/{name}/key_pair", sql.format(k="k", l="a", r="b", on="l.i = r.i AND l.v < r.v")
    yield "around/descending", "SELECT l.id, r.id, l.k FROM a l JOIN b r ON l.k = r.k ORDER BY l.k DESC"
    yield "around/descending_left", "SELECT l.id, r.id, l.k FROM a l LEFT JOIN b r ON l.k = r.k ORDER BY l.k DESC"
    yield "around/over_join", "SELECT l.id, r.id, x.id FROM a l JOIN b r ON l.k = r.k JOIN a x ON r.v = x.v"
    yield "around/over_agg", "SELECT l.id, z.n FROM a l JOIN (SELECT k, COUNT(*) AS n FROM b GROUP BY k) z ON l.k = z.k"
    yield ("around/apply_inner", "SELECT l.id, (SELECT /*+ NO_DECORRELATE() */ COUNT(x.id) FROM b r LEFT JOIN a x "
           "ON r.k = x.k AND x.v + r.v > l.v AND r.i > l.i) FROM a l")


def answer(db, sql):
    def fetch(statement):
        with db.cursor() as cursor:
            cursor.execute(statement)
            return cursor.fetchall()
    try:
        rows = sorted(" ".join("<nil>" if cell is None else str(cell) for cell in row) for row in fetch(sql))
        return {"rows": rows, "warnings": sorted([code, text] for _, code, text in fetch("SHOW WARNINGS"))}
    except pymysql.err.MySQLError as error:
        return {"error": list(error.args)}


def main():
    server = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp, open(Path(tmp) / "log", "wb") as log:
        process = subprocess.Popen(
            [server, "-store", "unistore", "-path", "", "-host", "127.0.0.1", "-P", str(PORT), "-report-status=false", "-socket", ""],
            cwd=tmp, stdout=log, stderr=log)
        try:
            for _ in range(240):
                try:
                    db = pymysql.connect(host="127.0.0.1", port=PORT, user="root", autocommit=True, database="test")
                    break
                except pymysql.err.OperationalError:
                    time.sleep(0.25)
            else:
                raise SystemExit("Go TiDB accepted no connection")
            blacklist = ",".join(f"('{name}','tikv','')" for name in ROOT_ONLY)
            with db.cursor() as cursor:
                cursor.execute("SELECT tidb_version()")
                if f"Git Commit Hash: {GO_TIDB}" not in cursor.fetchone()[0]:
                    raise SystemExit(f"{server} is not Go TiDB {GO_TIDB}")
                for sql in setup() + [f"INSERT INTO mysql.expr_pushdown_blacklist VALUES {blacklist}", "ADMIN RELOAD EXPR_PUSHDOWN_BLACKLIST"] + SESSION:
                    cursor.execute(sql)
            lines = [json.dumps({"setup": setup(), "root_only": ROOT_ONLY})]
            for name, sql in cases():
                line = {"id": name, "sql": sql}
                for version in ("optimized",) if re.search(V2_ONLY, name) else ("optimized", "legacy"):
                    with db.cursor() as cursor:
                        cursor.execute(f"SET tidb_hash_join_version = '{version}'")
                        cursor.execute(f"SET tidb_opt_agg_push_down = {int(name.startswith('pushed_agg/'))}")
                        cursor.execute("EXPLAIN " + sql)
                        plan = [row[0] for row in cursor.fetchall()]
                    if not any(re.search(r"HashJoin_\d+", node) for node in plan):
                        raise SystemExit(f"{name}: no HashJoin in {plan}")
                    line[version] = answer(db, sql)
                # One answer where both versions give the same.
                if line["optimized"] == line.get("legacy"):
                    line["go"] = line.pop("optimized")
                    del line["legacy"]
                lines.append(json.dumps(line, ensure_ascii=False))
            with db.cursor() as cursor:
                for sql in ("SET tidb_opt_agg_push_down = 0", "SET tidb_opt_enable_hash_join = OFF"):
                    cursor.execute(sql)
            for name, sql in merge_cases():
                with db.cursor() as cursor:
                    cursor.execute("EXPLAIN " + sql)
                    plan = [row[0] for row in cursor.fetchall()]
                if not any(re.search(r"MergeJoin_\d+", node) for node in plan):
                    raise SystemExit(f"merge/{name}: no MergeJoin in {plan}")
                lines.append(json.dumps({"id": f"merge/{name}", "sql": sql, "go": answer(db, sql)}, ensure_ascii=False))
        finally:
            process.terminate()
            process.wait()
    Path(__file__).with_suffix(".jsonl").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
