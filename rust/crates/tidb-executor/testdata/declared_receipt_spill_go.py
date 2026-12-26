#!/usr/bin/env python3
"""Capture Go TiDB's rows for the declared-receipt spill statements.

host_parity_declared_receipt.rs `grouped_null_key_checks_declared_not_null_after_spill`
compares the rows the route returns at its spill quota with this record.
Go's rows do not depend on the quota, so the capture runs them resident.

Usage: declared_receipt_spill_go.py GO_TIDB_CHECKOUT TIFORTH_CHECKOUT
GO_TIDB_CHECKOUT is Go TiDB 455ad14a; TIFORTH_CHECKOUT provides the Go test
harness tests/host-parity/host-tests/tidb/declared_types_go_test.go.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

GO_TIDB = "455ad14a07c916a0bff17a1eaa880d9fc6a71427"
TABLE = "count_spill_receipt"
# Mirrors SPILL_ROWS, SPILL_KEYS, spill_k and count_v in the test.
ROWS, KEYS = 24_000, 6_000
SQL = [
    f"SELECT /*+ HASH_AGG() */ k AS k, COUNT(*) AS n FROM {TABLE} GROUP BY k",
    f"SELECT /*+ HASH_AGG() */ k AS k, COUNT(k) AS n FROM {TABLE} GROUP BY k",
    f"SELECT /*+ HASH_AGG() */ k, COUNT(*) AS n, MAX(v) AS m FROM {TABLE} GROUP BY k",
    f"SELECT /*+ HASH_AGG() */ COUNT(*) AS n FROM {TABLE} GROUP BY k",
    f"SELECT /*+ HASH_AGG() */ COUNT(*) AS n, MAX(v) AS m FROM {TABLE} GROUP BY k",
]


def cell(value):
    return "NULL" if value is None else str(value)


def setup():
    k = lambda i: None if i % 100 == 0 else (i * 7919) % KEYS
    v = lambda i: None if i % 10 == 0 else i
    values = [f"({cell(k(i))},{cell(v(i))})" for i in range(1, ROWS + 1)]
    return [f"CREATE TABLE {TABLE} (k BIGINT, v BIGINT)"] + [
        f"INSERT INTO {TABLE} VALUES {','.join(values[at:at + 1000])}"
        for at in range(0, len(values), 1000)
    ]


def one_case_a_line(record):
    lines = [f"{json.dumps(key)}:{json.dumps(value)}," for key, value in record.items() if key != "cases"]
    cases = ",\n".join(json.dumps(case, separators=(",", ":")) for case in record["cases"])
    return "\n".join(["{", *lines, '"cases":[', cases, "]}"]) + "\n"


def main():
    go, tiforth = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=go, text=True).strip()
    if revision != GO_TIDB:
        raise SystemExit(f"expected Go TiDB {GO_TIDB}, found {revision}")
    harness = tiforth / "tests/host-parity/host-tests/tidb/declared_types_go_test.go"
    cases = [{"id": f"spill/{i}", "sql": sql, "setup": setup(),
              "declare_not_null": [f"{TABLE}.k"]} for i, sql in enumerate(SQL)]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "input.json").write_text(json.dumps(cases))
        package = go / "pkg/executor/sortexec"
        overlay = {"Replace": {str(package / "tiforth_declared_types_test.go"): str(harness)}}
        (work / "overlay.json").write_text(json.dumps(overlay))
        env = dict(os.environ, TIFORTH_DECLARED_INPUT=str(work / "input.json"),
                   TIFORTH_DECLARED_OUTPUT=str(work / "output.json"))
        subprocess.run(["go", "test", "-tags", "intest", "-vet=off", "-count=1",
                        "-run", "^TestTiForthDeclaredTypes$", "-overlay", str(work / "overlay.json"),
                        "./pkg/executor/sortexec"], cwd=go, env=env, check=True)
        observed = json.loads((work / "output.json").read_bytes())
    record = {
        "go_tidb": revision,
        "capture": "python3 -B testdata/declared_receipt_spill_go.py <go tidb 455ad14a> <tiforth>",
        "cases": [{"sql": case["sql"], **{key: observed[case["id"]][key]
                                          for key in ("rows", "field_names", "error")}}
                  for case in cases],
    }
    out = Path(__file__).with_suffix(".json")
    out.write_text(one_case_a_line(record))
    print(f"wrote {out}: " + ", ".join(str(len(case["rows"])) for case in record["cases"]))


if __name__ == "__main__":
    main()
