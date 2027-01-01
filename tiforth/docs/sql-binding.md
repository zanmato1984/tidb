# Rust TiDB projection and selection binding

At the end of physical planning the adapter cuts the plan into segments
(`tidb-executor/src/driver/tiforth_segments.rs`). A segment is a chain of
Selections, Projections, Limits and at most one HashAgg that TiForth runs as
one fragment. The segment reads the native executor below it. The planner has
decided the pushdown before the cut, and the adapter does not change it.

A node joins a segment only when it binds as a whole. If an expression or one
of its operands cannot bind, Rust TiDB builds the native executor for that
node and records the reason. Result count, order, repeated columns and
repeated operands come from the physical plan. Once TiForth opens a segment,
execution errors follow the ordinary SQL result path.

Before the cut, `plan_tiforth_calls` offers each call of these nodes to the
shared catalog: its resolved tipb signature, its operand types after coercion
and its call options. The expression node
retains the resulting `BoundFunction` across planner clones. A parent reads
its logical result type from that binding.
Once physical slots are known, `tidb_expr::tiforth_binding::attach` walks
the roots together, connects the current operands and rejects incompatible
planner rewrites. A cloned call shares a producer only if its physical
operands still match. The projection passes these handles and the output
names to the operator; it neither selects a function nor infers the result
or its NULL behavior.
A call is bound once for every execution of a cached plan. An overflow names
the parameters of the execution that failed: the statement's reporter renders
the text with its own values (`tiforth_binding::with_parameter_values`).
Native result names, display widths and wire nullability remain TiDB's.
The physical BP channel runs a demand-driven source, the compiled product
pipe, and a result sink. The host retains its reader and MySQL writer, including
the conversion from Arrow Boolean to native signed integer or NULL. Plan IDs,
Chunk conversion, statement allocation and tracing stay in this host adapter.

## Execution statistics for routed queries

An eligible SELECT can use the enabled Projection, Selection, COUNT,
grouped HashAgg and StreamAgg routes while the session collects
execution information. EXPLAIN ANALYZE of the query applies the same route
selection. Plain EXPLAIN still builds an unopened plan. The host switch does
not change the other eligibility checks, including the storage requirements
of window plans.

The host records the root executor through its usual statistics collector.
For a fused route, [the adapter](../../rust/crates/tidb-executor/src/driver/tiforth_route_stats.rs)
also records the plan IDs inside that route. A stage that hands over the
same pages as the root shares its row and loop counts. A Selection or LIMIT
stage that produces its own pages records those deliveries and the end of
the stream. Waiting for a page inside a call does not add a loop.

Consequently, equal row counts can have different loop counts. For example,
a filter that matches isolated rows can hand a fused projection one slice
per row while native Selection fills larger chunks. A reader can also see
fewer calls when the route remembers the first end-of-stream response.
EXPLAIN ANALYZE and the slow log report the observed counts.

Elapsed time for fused stages includes shared work. Do not sum these times
to estimate query time. Projection reports the configured native concurrency.
For parallel HashAgg the partial and final worker groups report the native
worker counts and the elapsed time of the route. Individual worker times and
task counts are zero because the route does not measure them separately.
With collection disabled, the adapter leaves the executor unwrapped.

## Window routes: known differences from the native window

The window routes return result chunks to the session's chunk pool in the
native order, with the same capacities, except in the case below.

- Under a LIMIT that closes after a Next of the pipelined window, the native
  PipelinedWindowExec has already written the rows it could compute from the
  page it fetched ahead into that page's result chunk (`produce` in `next`),
  so that chunk returns to the pool written. The window route writes a result
  chunk only from TiForth's rows at the Next that returns it, so the same
  chunk returns unwritten and the next statement's first 8-byte column has no
  capacity. The test `tests_window_pool` pins this difference
  (`LIMIT_PIPELINED`).
- For a pipelined window over a RANGE frame with both edges bounded, the
  route makes native's fetches by asking native's own RANGE edge code
  (`RangeFrameWindowProcessor`) at the points where native's Next asks it,
  so an edge error such as a 1690 overflow fails the same Next as natively.
  TiForth evaluates the same edges with its own comparator, which can fail
  on an earlier Next than native does; the route then fails no later than
  native, but possibly sooner.
- For a RANGE frame with one unbounded edge, the route fetches by the
  partition rule (the page holding the next partition's first row), which
  makes native's fetches but does not evaluate the bounded edge while
  fetching. An error in that edge is raised only by TiForth's own
  evaluation, not at the Next where native raises it.
- A plain window route that reads without passthrough has a higher tracked
  statement peak than native, so a statement quota between the two peaks
  fails the routed statement with 8175 while native completes. In the
  no-passthrough fixture of `tests_window_pool` native's tracked peak is
  153794 B in both modes (the TableReader's cop response); the route's is
  229618 B for the pipelined window (1.493×) and 265938 B for the whole
  partition window (1.729×). In the pool's default mode a pool thread can
  allocate the next page's ROW_NUMBER output early, up to 237986 B and
  274306 B. So quotas from 153794 B up to just under the routed peak give
  this outcome. The cause is accounting: native holds the reads its window
  keeps (and the pages it fetched ahead) without tracking them, while the
  route charges them and also holds TiForth's own converted input and output
  columns. Counting only the latest read would still leave 1.383×, and before
  the routes returned their chunks to the session pool the ratio was already
  1.278×, so this case is older than the pool return, which only widens the
  quota range. Real heap after open is 1.092× / 0.886×
  of native (jemalloc 1.043× / 0.949×). Known difference J for Projection
  rules out exactly this direction (native succeeds, routed fails); the window
  routes are not covered by J, and this case is reported to Zanmato
  separately.

## HashJoin

The cut binds a HashJoin once for every execution of its plan
([`tiforth_sql_join_binding.rs`](../../rust/crates/tidb-executor/src/driver/tiforth_sql_join_binding.rs)):
every join type, `=`, `<=>` and `IN` keys, no key at all, and the conditions on
one side or on a pair. It answers as Go TiDB 455ad14a, except where noted. Go's
two versions (`tidb_hash_join_version`) differ in which rows they read ahead,
how many pairs they evaluate at once and the order of their output; TiForth has
one rule for both. The version decides the build tasks, the RU units and what
EXPLAIN ANALYZE shows.

The segment it starts takes in its neighbours, so that no row between them
leaves TiForth's format
([`tiforth_segments.rs`](../../rust/crates/tidb-executor/src/driver/tiforth_segments.rs)):

- A chain of Selections and Projections directly below it runs as the first
  pipes of that side, on the tasks that read the side; the join binds over what
  they declare. Any other operator TiForth runs there keeps its own segment.
- The Selections and Projections above it run as its result pipes, on its probe
  tasks, up to the host or to a HashAgg, which then takes the join's rows in the
  same run.
- What cannot join, and why, is the cause `segment.chain_*` in the segment's
  receipt (`CHAIN_CUTS`).

It reads natively what is below its lowest member on each side. Its run:

- Both sides open with the join. The run starts at the first Next.
- The probe side's first page is read beside the build; no member on that side
  sees a row of it before the build is done. Where an empty build
  leaves the join without a row (an inner and a semi join, and every join that
  returns no row of its probe side), that page's error and warnings count only
  once the build is known to hold a row, and nothing more is read if it holds
  none (TiForth `docs/requirements.md`; Go tells of them). The native input
  is built with a context that holds its warnings
  (`StmtContext::with_held_warnings`). A CTE it shares with the rest of the
  statement keeps the statement's. In the other joins an error of that page
  ends the statement at once.
- A condition on the side a join preserves flags its rows
  (`SelectionPipe::with_flag_column`); on any other side it removes them.
- A join that outputs every row of its probe side (an outer join that preserves
  it, and `EXISTS` and `IN` as a value) reads as many of those rows at a time as
  the join's parent asked for, so that a LIMIT above it bounds them.
- A key compares its two columns as Go does without a cast: FLOAT with DOUBLE,
  DATE with DATETIME and TIMESTAMP, integers, YEAR and BIT by value, and an ENUM
  as its number with an integer or as its label with a string. Two keys can read
  one column as two types.
- The conditions on a pair run in the plan's order and end at the first that
  rejects it. A NULL rejects it, except that of an equality an `IN` made, which
  leaves it unknown.
- The rows have no order, also where Go's V1 keeps the probe side's.
- Several probe tasks go on ahead of the writer, as Go's workers do. Each
  queues its pages in room of its own until they have 8 chunks of rows or hold
  128 KiB, the page that crosses the bound included; then it waits until the
  writer takes rows of its own, which wakes no other task. While the statement
  uses more than half of its memory quota, a task queues one chunk only: the
  others just save thread switches, and must not be what a statement fails for.
  The pages are the statement's memory until the writer has taken them or the
  join is closed. The rows a task handed over before another one failed go
  first. One task runs as the writer asks.
- A semi join stops at a row's first match, as Go's V1. Go's V2 evaluates up to
  four pairs at once and can warn more often (TiForth `docs/requirements.md`).
- EXPLAIN ANALYZE shows `hashJoinRuntimeStatsV2` for a V2 join. A spill's rounds
  are not in it: TiForth restores by partition. A V1 join shows none, as the
  native one here.

A join stays native where the cut declines it, with the cause in the route
receipt (`hashjoin.*`, TiForth `tests/host-parity/routes.md`).

## Fallback reasons

Every binder refusal is one `tiforth_binding::Refusal`. It names the reason,
the rule where a reason has several, the node's path and the host's text for
that node. The path starts with the root's index in the Projection outputs
or Selection conditions, followed by an argument index at each call below it.
The external-UDF function registry adds only `Registry`.

| Reason | Rule | Meaning |
| --- | --- | --- |
| `Constant` | | A constant, a parameter or a deferred constant holds no value of its declared type. |
| `FieldType` | | The declared field type has no shared mapping. |
| `ColumnSlot` | `Index`, `Declaration` | The column is not the matching reader slot. |
| `CallNotPlanned` | `Unplanned`, `Unspecified`, `Declaration`, `CallOption`, `Arity`, `Operand`, `OperandContract`, `Result`, `Diagnostic`, `Unsupported`, `Layout`, `Statement` | A host check did not offer the call, or the planned call no longer matches its operands. |
| `CatalogRejected` | | The shared catalog refused the call. The node stays native. |
| `Registry` | | A registered native function did not bind (external-UDF registry). |
| `ExpressionVariant` | | The expression kind has no bound form. |
| `ResultIncompatible` | | The bound result type or nullability differs from the host field. |

When an enabled stage falls back for one of these reasons, the adapter emits
one `tracing::info!` event with the fields `stage`, `reason`, `rule`, `path`
and `node`, and for `CatalogRejected` also the resolved `signature`, the
catalog's `cause` and the `error` text. The host unit suite records the same
refusal as this text (from `declared/projection_catalog_refusal`):

```text
TiForth experimental SQL Projection fallback reason=CatalogRejected path=2.0 node="minus(test.declared_reals.id, 3)" signature=minusint error="TiForth does not support the resolved call minusint"
```

`Constant`, `ColumnSlot`, `ResultIncompatible` and the rules of
`CallNotPlanned` that only a malformed plan breaks are internal errors. They
fail the statement, and no node stays native for them.

Only the attempt that makes the final decision logs. A composed Projection
over Selection does not log a filter refusal when the native Selection
retries the standalone adapter, nor an output refusal when the root
Projection retries the standalone adapter; each retry logs its own refusal.

## Constants, parameters and outer rows

A constant, a parameter, a deferred constant such as `NOW()` and a column of
an outer row have the value that Go's row evaluator reads. The shared rule is
`tiforth_host_binding::Constant` (TiForth docs/host-binding.md). A FLOAT is
the DOUBLE of its value. A DECIMAL is padded to its declared scale and never
rounded. A value with more digits than its declaration keeps them, and its
type is wide enough for them. A Projection output that is declared FLOAT
stores the value as a FLOAT again.

A cast to YEAR returns the BIGINT that Go evaluates: `CAST(d AS YEAR)` over a
DATE is 20240229. A chunk stores the whole number, so an operator that reads
it from a column reads a BIGINT too. The YEAR of a table is UNSIGNED.

A binding that a cached plan keeps holds no value. Each parameter, deferred
constant and outer column is a runtime input. Its values are read once at each
open. An execution that gives an input another type binds the plan again. An
input that is NULL binds as a literal.

A call reads an ENUM column as its number where the planner sets
`EnumSetAsIntFlag`. The flag does not change what the column stores.

## LOCATE and the statement that owns its diagnostics

The binding uses the planner's selected byte/character signature, call
collation and explicit child casts. `FromBinary` takes its storage charset
from the result field, and `ToBinary` takes it from the input field.
Integer, DOUBLE and DATETIME operands become strings through the planner's
casts, and a string position becomes a signed integer. A column
`COLLATE` can re-label existing bytes without padding or transcoding.

`INSERT … SELECT` keeps its real TiDB write executor. Only the eligible
SELECT source uses the projection. A failure on a later page rolls back
the pages before it. The same bad position generates a warning
in strict SELECT, an error in strict INSERT, and a warning in INSERT IGNORE.

## Selection and Projection in one segment

If the optimizer splits a WHERE conjunction into several conditions, the
expression bridge attaches the planned children and keeps the order of the
conditions. A condition that is not Boolean uses the shared SQL truth
conversion. A refused condition leaves the whole Selection native.

The Selection pipe compiles each condition once with `tiforth-expression` and
evaluates it on each new input batch. A later condition runs only over the
rows that passed the one before it. FALSE and NULL never pass. When every row
of a batch is rejected, the pipe asks for another batch. Rust TiDB uses
`with_compacted_survivors`. A single run of passing rows shares the input
buffers. Two or more separate runs on one input page produce one batch in
input order, charged to the host allocator.

A Projection above the Selection evaluates each batch of survivors without a
host Chunk between the two. The native writer produces MySQL fields and rows.
Native RU metrics count the width of the Selection's input even when the
output width differs.

A full parent chunk ends the `Next`: no further batch is read before the next
`Next` asks for rows.

## Running a fragment for the result writer

Fragments and windows run their BP pipelines on the adapter's statement
runner (`tidb-executor/src/driver/tiforth_sql_run.rs`). A text statement and
a prepared one run the same way.

A fragment has as many tasks as the native ProjectionExec it stands for has
workers, but one with a Limit, without a Projection, or with a call that
needs the session in row order. With one task it reads its child only while
the writer waits in `Next`, as a serial native executor does. With several
tasks the workers read ahead of the writer, and the pages leave in input
order, as from the native ProjectionExec's workers.

The rows before a row's compute error reach the writer before the error
does. A failed read or a KILL fails the `Next` that waits. Close waits for
the read that runs, as native does, and releases every charge of the run.

A segment that opens again and again, such as the inner side of a serial
Apply, keeps up to 4 KiB of them charged for its next opening
(`ReopenReserve` in `tidb-tiforth-statement/allocator.rs`): 4 KiB for all of
the segment, however many rows it reads and however often it opens, until the
executor is dropped. Under a limit below 20 MiB it keeps nothing. A TiForth
charge that would reach a limit first takes back what the whole statement
keeps. A native operator's own charge does not, so under a limit of 20 MiB or
more a statement with such a segment can reach it up to 4 KiB per segment
before the native plan does.
