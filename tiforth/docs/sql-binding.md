# Rust TiDB projection, selection and push binding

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
Native result names, display widths and wire nullability remain TiDB's.
The physical BP channel runs a demand-driven source, the compiled product
pipe, and a result sink. The host retains its reader and MySQL writer, including
the conversion from Arrow Boolean to native signed integer or NULL. Plan IDs,
Chunk conversion, statement allocation and tracing stay in this host adapter.

## Execution statistics for routed queries

An eligible SELECT can use the enabled Projection, Selection, push,
COUNT, grouped HashAgg and StreamAgg routes while the session collects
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
  (`LIMIT_PIPELINED`) and measures the next statement's memory against native.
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

## Fallback reasons

Every binder refusal is one `tiforth_binding::Refusal`. It names the reason,
the rule where a reason has several, the node's path and the host's text for
that node. The path starts with the root's index in the Projection outputs
or Selection conditions, followed by an argument index at each call below it.
The external-UDF function registry adds only `Registry`.

| Reason | Rule | Meaning |
| --- | --- | --- |
| `DeferredConstant` | | A parameter marker or a deferred constant, for example a folded `NOW()`, has no value while planning. |
| `LiteralType` | | No literal form for this datum and declared type. |
| `LiteralValue` | `ScaleExceedsDeclared`, `PrecisionOverflow`, `DateTimePacking`, `Unrepresentable` | The value does not fit its declared type. |
| `FieldType` | | The declared field type has no shared mapping. |
| `ColumnSlot` | `Index`, `Virtual`, `Identity`, `Declaration` | The column is not the matching reader slot. |
| `CallNotPlanned` | `Unplanned`, `Unspecified`, `FloatAsString`, `Declaration`, `CallOption`, `Arity`, `Operand`, `OperandContract`, `Result`, `Diagnostic` | A host check did not offer the call, or the planned call no longer matches its operands. |
| `CatalogRejected` | | The shared catalog refused the call. The node stays native. |
| `Registry` | | A registered native function did not bind (external-UDF registry). |
| `ExpressionVariant` | | The expression kind has no bound form. |
| `ResultIncompatible` | | The bound result type or nullability differs from the host field. |

When an enabled stage falls back for one of these
reasons, the adapter logs one line. The `sql_proof_trace!` form, which the
host unit suite records as an event, is (from `declared/catalog_refusal_detail`):

```text
TiForth experimental SQL Projection fallback reason=CatalogRejected path=1 node="eq(cast(test.declared_reals.f, var_string(87)), 12.35)" signature=eqstring cause=TypeMismatch error="TiForth does not support the resolved call eqstring with these types or call options"
```

Only the attempt that makes the final decision logs. A composed Projection
over Selection does not log a filter refusal when the native Selection
retries the standalone adapter, nor an output refusal when the root
Projection retries the standalone adapter; each retry logs its own refusal.
Binding can move a literal's bytes, so the logged node text is rendered from
the plan node's untouched expressions.

The same refusal is a `tracing::info!` event with the fields `stage`,
`reason`, `rule`, `path` and `node`, and for `CatalogRejected` also the
resolved `signature`, the catalog's `cause` and the `error` text.

A DECIMAL constant binds at exactly its declared scale. A stored value with
fewer fractional digits is padded. One with more digits is
`ScaleExceedsDeclared`. A coefficient with more digits than the declared
precision is `PrecisionOverflow`. A DECIMAL NULL is a typed NULL. Native
DECIMAL results of the external-UDF registry use the same rule.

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
`with_compacted_survivors` on both pull and push. A single run of passing rows
shares the input buffers. Two or more separate runs on one input page produce
one batch in input order, charged to the host allocator.

A Projection above the Selection evaluates each batch of survivors without a
host Chunk between the two. The native writer produces MySQL fields and rows.
Native RU metrics count the width of the Selection's input even when the
output width differs.

When a full parent chunk ends at the child batch boundary, the writer
releases the copied page before reading one more batch. For a batched
Selection under Projection, this read stops after Selection. Any survivors
stay with Selection until the next `Next` resumes the pipe and runs
Projection. Closing the run releases a parked batch even when the caller
never asks for more rows.

## A once-started SELECT with bounded result delivery

The native SQL push and window bindings run their BP pipelines on the
adapter's statement runner (`tidb-executor/src/driver/tiforth_sql_run.rs`),
as the pull route does.

The push route handles an ordinary SELECT at BP compute DOP 1 with a
local Selection, optional positive zero-offset Limit, and a computed Projection.
The host attaches its already-bound expressions. Reporting expressions keep
their existing execution paths. The result outlet belongs to the host. It
holds one accepted Arrow batch. A producer with another batch parks on the
ready-task pool until the writer frees that slot. Writer calls consume accepted
rows, including any remainder of a batch. Each open creates a cancellation scope shared by its readers. A KILL on the active statement signals this scope while the
writer is idle. Close cancels a pending read before joining the producer.
An upstream read or compute error follows any batch already accepted by the
outlet. Closing the result or explicitly cancelling a query can discard it.

### Concurrent ranges behind one source

For an unordered full scan of a table with a signed hidden row handle and no
LIMIT, the push adapter can open two native TableReaders on the same statement
snapshot. The experiment splits the handle domain at 256: the lower reader
excludes the pivot and the upper reader includes it. This fixed split makes
the boundary reproducible. Restricted scans and queries with LIMIT keep their
single reader. A plan that requires ordered storage reads stays native.

The BP data task group still runs at DOP 1. The source requests one page from
each active reader on TiDB I/O workers. It hands pages to the single compute
task, retaining at most one additional ready page after delivery. It starts
another refill only after those pages have been consumed. The result writer
continues to drain the same bounded outlet. On close, query cancellation or a
read error, admitted reads retire before the host releases their resources.

The in-process test inspects all 448 physical handles. It runs an unlimited SELECT with two BP tasks over one reader and then over two disjoint physical ranges. For each layout the host trace accounts for delivered pages and both tasks reaching EOF. The next LIMIT on the same catalog and store opens a serial group.
