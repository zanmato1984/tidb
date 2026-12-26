# Rust TiDB statement memory for grouped COUNT

_Moved from TiForth `experiments/tidb-statement-count/README.md` at 7a45c7b4. The grouped COUNT probe dependency is no longer linked: the product HashAgg (`tiforth-product-hash-agg`) replaces it. See [the adapter README](../README.md)._

This opt-in experiment runs the [grouped COUNT BP pipeline](https://github.com/zanmato1984/tiforth/tree/7a45c7b44824175acc97393dc811057c7ee71d4d/experiments/grouped-count/)
in a pinned Rust TiDB server. Only the HashAgg is replaced. The original native
TableReader supplies one Chunk at a time on BP demand; the original Projection
and MySQL writer consume the key/count pairs in the bound host column order.
The reader's Chunk-to-Arrow conversion allocates the final BIGINT backing from
the statement; conversion back to a native result Chunk is still required.
This is neither a zero-copy wire path nor a production planner.

The [host patch](https://github.com/zanmato1984/tiforth/blob/7a45c7b44824175acc97393dc811057c7ee71d4d/experiments/tidb-statement-count/host.patch) adapts the top-level plan matcher and native
instrumentation from [#59](https://github.com/zanmato1984/tiforth/pull/59)
and [#61](https://github.com/zanmato1984/tiforth/pull/61), without their
budget bridge, root grants, precharged envelope or event ledger. The supported
plan is a root native Projection over complete serial HashAgg over an ordinary
heap-table reader, with one signed NOT NULL BIGINT key and COUNT(1)/FIRSTROW.
The replacement binds only the aggregate: it returns both results in the
HashAgg schema's order. The native Projection still evaluates its SELECT list,
including `COUNT(*) + 1`.
Unsupported plans stay native **before selection**. A selected query cannot
fall back. The server enables the same TiForth plan matcher with either
allocator. Its default `jemalloc` feature selects the Jemalloc backend.
Building the server with `--no-default-features` selects the system backend.
Rust BP at `07d9d34` runs the build sink, merge frontend and result
source; the downstream pull sink parks on each output page. SQL cancellation
and native errors from the child are returned to the host.

The [allocation binding](../../rust/crates/tidb-tiforth-statement/allocator.rs) charges the native statement tracker,
which propagates to the session's `tidb_mem_quota_query` limit. Jemalloc
charges its selected size class, computed by `nallocx` with the same
alignment flags as `mallocx`. The system allocator charges the full
padded layout passed to `System::alloc`. Both charge before allocating.
A native CANCEL signal rolls the charge back before raw allocation. The
route excludes spill and arbitration. Arrow's last owner frees the physical
block and refunds the original native tracker. Release and native detach
share a per-statement lock so a refund cannot walk a half-detached parent
chain. Native finish stops charging the session while its detached statement
tracker can still own bytes; the block retains this account, **not** the query.
Only TiForth input/state/output payloads are charged by this binding; host
Chunks, transport, metadata and executor control objects retain their native
policies. No TiKV, TiFlash or normal TiForth library target is modified.

## Run the native fixture

The [Rust TiDB host unit suite](https://github.com/zanmato1984/tiforth/blob/7a45c7b44824175acc97393dc811057c7ee71d4d/experiments/host-parity/host-tests/tidb/README.md) runs the eligible and fallback SQL shapes, the real statement quota denial, a successful follow-up, the injected writer failure and the last output reference released on another thread. The system allocator tests reuse the typed inputs for admission, recovery and retained ownership. The [original server experiment](https://github.com/zanmato1984/tiforth/blob/b10c44336a08316444dbb932781f76528b793ee8/experiments/tidb-statement-count/README.md#reproduce) documents the earlier MySQL measurements.
