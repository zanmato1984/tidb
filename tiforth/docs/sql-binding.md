# Planned Rust TiDB projection and selection

_Moved from TiForth `experiments/catalog-host/README.md` at 7a45c7b4, where this adapter was applied by `prepare.sh` at prepare time. The code now lives in this branch's commit; see [the adapter README](../README.md)._

The TiForth adapter binds computed projections in the Rust TiDB physical planner. It handles a root Projection over an
ordinary serial TableReader. Each projected term must be a bound column
or an eligible expression built from supported signatures; at least one
term must be computed. The shared catalog binds integer `<` and `>`
with both operands' signedness, Boolean `AND`, the four LOCATE overloads,
and the conversions described below. Result count,
order, repeated columns and repeated operands come from the physical plan.
For example, both `SELECT b, a < b, b FROM t` and
`SELECT b < a, c, a < b, a FROM t` use the same adapter. The complete
physical projection must bind before TiForth can open it. If a resolved
output or any of its operands cannot bind, Rust TiDB builds the native
projection. Once TiForth opens the projection, execution errors follow the
ordinary SQL result path.

Rust TiDB's scalar-function constructor offers its resolved tipb signature,
post-coercion operand types and call options to the shared catalog. The node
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
Chunk conversion, statement allocation and tracing stay in this host adapter;
the SQL query shapes live in the verification fixture, not the library.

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
| `DeferredConstant` | | A parameter marker or a deferred constant, for example a folded `NOW()`, has no value while planning. |
| `LiteralType` | | No literal form for this datum and declared type. |
| `LiteralValue` | `ScaleExceedsDeclared`, `PrecisionOverflow`, `DateTimePacking`, `Unrepresentable` | The value does not fit its declared type. |
| `FieldType` | | The declared field type has no shared mapping. |
| `ColumnSlot` | `Index`, `Virtual`, `Identity`, `Declaration` | The column is not the matching reader slot. |
| `CallNotPlanned` | `Unplanned`, `Unspecified`, `FloatAsString`, `Declaration`, `CallOption`, `Arity`, `Operand`, `OperandContract`, `Result`, `Diagnostic` | A host check did not offer the call, or the planned call no longer matches its operands. |
| `CatalogRejected` | | The shared catalog refused the call. Selection still returns SQL error 1235. Projection stays native. |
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

## Run the native fixture

The [Rust TiDB host unit suite](https://github.com/zanmato1984/tiforth/blob/7a45c7b44824175acc97393dc811057c7ee71d4d/experiments/host-parity/host-tests/tidb/README.md) creates the catalog and tables in memory, runs each SQL statement through the host physical planner, and drains its record set. The group runner uses jemalloc for the SQL corpus and runs focused statement-memory checks with the system allocator.

## LOCATE and the statement that owns its diagnostics

The SQL host suite exercises the statement diagnostics. The [expression unit tests](https://github.com/zanmato1984/tiforth/blob/7a45c7b44824175acc97393dc811057c7ee71d4d/tests/locate/README.md) cover the underlying functions.

The binding uses the planner's selected byte/character signature, call
collation and explicit child casts. `FromBinary` takes its storage charset
from the result field, and `ToBinary` takes it from the input field.
Mixed operands in the source tests
include signed/unsigned integers, DOUBLE and civil DATETIME converted to
strings, plus a string position converted to signed integer. A column
`COLLATE` can re-label existing bytes without padding or transcoding.
Returning a plausible position is not proof that any of these paths ran:
the verifier matches native rows, MySQL field definitions and ordered
conditions, and checks the executed fragment against the physical plan.

`INSERT … SELECT` keeps its real TiDB write executor. Only the eligible
SELECT source uses the projection. A third-page failure must roll back
the preceding successful pages. The same bad position generates a warning
in strict SELECT, an error in strict INSERT, and a warning in INSERT IGNORE.
For how these typed fixtures were derived, see the
[function-porting guide](https://github.com/zanmato1984/tiforth/blob/7a45c7b44824175acc97393dc811057c7ee71d4d/docs/function-porting.md).

## WHERE consumer of the same planned expression

The host switch also enables a
planned Boolean predicate in a SELECT's local Selection over the same eligible
reader. The Selection may be the root or the immediate child of a root
direct-column Projection. For `SELECT id FROM t WHERE a < b`, Rust TiDB still
opens its ordinary Projection: it maps the filtered reader columns to `id` and
retains native names, order, repeated slots and MySQL metadata. TiForth
owns the predicate, not the outer projection. Its trace reports the Selection
and reader IDs and the Selection's output width, not the wire result width.

Projection and Selection both accept `(a < b) AND (c < d)`. If the
optimizer splits a WHERE conjunction into multiple physical conditions, the
expression bridge attaches the planned children and preserves the physical
predicate list. Non-Boolean roots use the shared SQL truth conversion.
An unsupported child leaves the entire predicate native. The
same TiForth function produces values and validity for both consumers. The
wire fixture projects the result alongside its row ID for all nine SQL
truth-value pairs, filters the same data, and checks the pushed plan with
the ordinary optimizer before forcing a local Selection.

The adapter does not change pushdown. In the normal TiKV-pushed plan there
is no local Selection to replace. A reader with another pushed operator,
an unsupported parent expression, unsupported predicate or operand type,
and a disabled host switch all retain native execution. The INSERT test above
concerns its query source, not replacement of a write operator.

[The Selection pipe](https://github.com/zanmato1984/tiforth/blob/157df6a70bd247e95709b90ea15a33013e7975e6/crates/tiforth-operator/src/selection.rs) compiles
the attached `BoundExpression` once with
`tiforth-expression`. It evaluates the predicate directly on each new input
through the dense RecordBatch view used by Projection; it consumes the
evaluator's Boolean values and validity without projecting a field.
Successive predicates run only over the prior predicate's surviving rows. At DOP 1, the pipe requests another batch when every row
is rejected. For batched filtering, Rust TiDB opts into
`with_compacted_survivors` on both pull and push. A single TRUE run
shares the input buffers. Two or more disjoint runs on one input page
produce one batch in input order, charged to the host allocator.
A rejected tail still defers the next child read when the parent fills.
The row-at-a-time path preserves the order of diagnostics. FALSE and
NULL never pass.

The MySQL verifier runs the exact projected-ID query in four databases that
differ only in their operand declarations. After checking ordinary pushdown,
it uses TiDB's expression pushdown blacklist to obtain the local physical
Selection. It compares ordered IDs and raw column definitions with native SQL,
matches each Selection and reader to EXPLAIN, and checks progress past whole
rejected pages including an all-UNKNOWN result. The serial scan is a fixture
for order preservation, not a SQL ordering guarantee without ORDER BY.

From the TiForth workspace, run the Selection regression through the pinned
BP executor with scripted sources and sinks.

```sh
cargo test --locked -p tiforth-operator --test selection_binding
```

It covers terminal input, source and sink errors, three sink parks on separate
runs of a single input, zero-copy output, exact mask allocations across resume,
and host allocation refusal after a delivered prefix. The product pipe lives in `tiforth-operator`.
The Rust TiDB adapter owns physical plan matching and tracing.

## Local Selection followed by computed Projection

With TiForth enabled, a root computed Projection above an eligible local
Selection can replace the pair. The native builder decides pushdown first;
it builds one unopened reader and keeps that reader on any fallback. Both
operators must bind, and Selection must forward the reader's field identities,
types and order unchanged. A direct-column parent still follows the separate
Selection-only route described above.

At DOP 1, the reader, Selection, Projection and pull sink share one BP
channel. Projection evaluates each batch of survivors without an intermediate
host Chunk. The native writer produces MySQL fields and rows. Native RU
metrics count the selected input width even when the output width differs.

When a full parent chunk ends at the child batch boundary, the writer
releases the copied page before reading one more batch. For a batched
Selection under Projection, this read stops after Selection. Any survivors
stay with Selection until the next `Next` resumes the pipe and runs
Projection. Closing the run releases a parked batch even when the caller
never asks for more rows.

The host tests exercise the 32-row rejected prefix, empty inputs, partial pushdown, repeated output slots and the prepared cursor. They check rows, output metadata, fragment events and statement diagnostics. The platform-allocator build also tests the native fallback. Evidence for TCP flush ordering from the retired server fixture is available in the [original run notes](https://github.com/zanmato1984/tiforth/blob/b10c44336a08316444dbb932781f76528b793ee8/experiments/catalog-host/README.md#local-selection-followed-by-computed-projection).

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

The wire fixture runs this query over 448 rows, with no matches in the first
32 rows. The sparse matches include a NULL projected value and the tenth
qualifying row cuts through a run of matches.

```sql
SELECT b AS kept_b, a < b AS comparison
FROM sparse_rows WHERE a < 0 LIMIT 10;
```

The bounded SQL unit test checks this query, ordered and unordered controls, prepared statements, cursor fetches and the native platform fallback. Rust TiDB’s executor component tests cover full output queues, cancellation, failed reads and partial output. See the [bounded test](../../rust/crates/tidb-executor/src/host_parity_bounded.rs) and the [native component test entry](https://github.com/zanmato1984/tiforth/blob/7a45c7b44824175acc97393dc811057c7ee71d4d/experiments/host-parity/host-tests/tidb-components.sh).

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

The [previous server experiment](https://github.com/zanmato1984/tiforth/blob/b10c44336a08316444dbb932781f76528b793ee8/experiments/catalog-host/README.md#two-compute-tasks-on-the-tidb-ready-pool) recorded the original worker and wire observations.
