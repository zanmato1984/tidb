# TiForth adapter for Rust TiDB

This branch is Rust TiDB `9100a7caf2eda512ea67c0330ef48f5759337752` plus one
commit that holds the whole TiForth host adapter as ordinary source. TiForth
(<https://github.com/zanmato1984/tiforth>) pins this branch's commit in
`tests/host-parity/pins.json` and runs its Rust TiDB host tests against it.

Until TiForth Raft #refine:#33 S4 the same code was produced at prepare time
by TiForth's `experiments/catalog-host/prepare.sh` (with
`experiments/tidb-statement-count`), `experiments/host-parity/host-tests/tidb/install.py`,
the side installs of `tidb-window`, `tidb-window/tcp`, `tidb-partition-window`,
`tidb-hashjoin`, `tidb-hashjoin/tcp`, and `experiments/rust-external-udf/stage.py`.
Those scripts patched separate disposable trees; this commit is their union,
with the fixture observers kept opt-in (see [Switches](#switches)).
The grouped COUNT probe dependency (`grouped-count-probe`) is dropped; the
product HashAgg path is the only COUNT binding.

## Linking TiForth

The adapter resolves TiForth as a sibling checkout at `../tiforth`.
The manifests in `rust/crates/{tidb-executor,tidb-expr,tidb-tiforth-statement}`
depend on TiForth crates by path. The executor uses the Arrow page codec
from `tiforth_operator::spill::page` for native spill storage.

Run the entry script once per checkout:

    tiforth/prepare.sh TIFORTH_DIR

It refuses a modified checkout and links `../tiforth` to `TIFORTH_DIR`.
Cargo resolves the link to its real path, so every TiForth crate comes from
that one tree. `rust/Cargo.lock` covers TiForth's dependencies; a TiForth
change to its dependency graph needs a new commit here and a pin bump.

TiForth's host tests pass an instrumented copy of the caller's TiForth tree
(TiForth `tests/host-parity/host-tests/tidb/fork.py`), which adds
the `tiforth_expression::host_parity_binding` observations that this
adapter's `#[cfg(test)]` fixtures read, and the window TCP fixture's yield
hook in the push driver. Plain builds (for example benchmarks) pass a plain
checkout; the `#[cfg(test)]` fixtures are not built then.

The toolchain is `rust/rust-toolchain.toml` (`nightly-2026-08-22`).

## Switches

The top-level TOML boolean `tiforth-enabled` selects all TiForth routes
together. An explicit configuration takes precedence over the process
default `TIDB_TIFORTH_ENABLED=on|off`. With neither set, TiForth is enabled.
Any process value other than `on` or `off` fails startup.
Use `tiforth-enabled = false` or the process default `off` for native comparisons.
Statements snapshot the session setting. Concurrency and memory limits
remain independent.

Set `TIDB_TIFORTH_ROUTES` to a fresh JSONL file for executor-open receipts.
The replay labels each subject and statement. To observe unlabeled builds
in a standalone test process too, set `TIDB_TIFORTH_TRACE_ALL=on`.
Each executor instance emits its route after its first successful open.
Reopening it adds no record. A new worker or inner instance records its
own open under the same plan ID. Each record lists the node's plan
children. A TiForth route root also writes a close record at every Close:
the input and output edges it converted pages over, and its pages and
time each way. A failed receipt write returns an error.
The shared validator is in TiForth's `tests/host-parity/routes.py`.

The fixture observers only act when their harness enables them.

| Observer | Enabled by |
| --- | --- |
| `tidb-executor/src/tiforth_window_probe.rs` (window fixture) | an active `tiforth_window_probe::begin` scope in the fixture session |
| its partition-window additions: `charged_at_partition_stop`, the sort-input stop, the pipe and reader traces | `TIFORTH_PARTITION_WINDOW_TRACE=on` |
| `tidb-executor/src/tiforth_window_tcp_probe.rs` | `TIFORTH_WINDOW_TCP_TRACE` (cancel arm: `TIFORTH_WINDOW_TCP_CANCEL`) |
| `tidb-executor/src/tiforth_hashjoin_tcp_probe.rs` | `TIFORTH_HASHJOIN_TCP_TRACE` (cancel arm: `TIFORTH_HASHJOIN_TCP_CANCEL`) |
| `TIFORTH_HASHJOIN_PHYSICAL` trace line | inside a traced row-corpus subject |
| the session line after each `... opened ...` route line (`TiForth experimental SQL <label> session <ids> outputs=<n> session=... order=...`) | `TIFORTH_EXPERIMENT_SQL_SESSION_TRACE=on` (external-UDF session fixtures) |
| row executor, budget and wire traces | `TIFORTH_ROW_*`, `TIFORTH_WIRE_*` of TiForth's host-test runners |

## Further reading

- [Planned projection, selection and push binding](docs/sql-binding.md)
- [Statement memory and grouped COUNT](docs/statement-count.md)
- The host-test runners, fixtures and comparators stay in TiForth under
  `tests/host-parity/host-tests/tidb*`.
