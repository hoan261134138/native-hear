# NativeEar v0.31 engineering checkpoint

## Change

`Graph.report()` accounts NumPy allocations reachable from executed stage outputs through dictionaries, sequences and dataclasses. It resolves ndarray base chains to backing storage, deduplicates shared allocations across views/stages, and reports unique total bytes/allocation count plus per-stage byte counts. It also lists custom object types whose internal storage cannot be inferred safely.

The report is not a memory limit or peak working-set estimate. It does not account for native-library scratch allocations, temporary arrays after stage calls, or buffers hidden inside opaque objects. Per-stage totals may overlap because stages can share buffers. No stage eviction was added, preserving existing lazy dependency reuse semantics.

## Verification

- Focused graph accounting tests cover nested views and cross-stage storage deduplication.
- Cumulative base-only suite: 150 passed, 0 skipped. Full explicit allowlist: 186 tests, 10 Torch import errors, 176 remaining passed, 0 skipped.
- Seven Linux runs, eight 96,000-sample view outputs sharing one 384,000-byte allocation: report p50 0.175 ms / p95 0.256 ms; median Python-traced peak 13,808 bytes. Unique total is 384,000 bytes across one allocation; stage sum is 3,456,000 bytes due to shared buffers. This is not a full-review or Windows measurement.
- This is observability, not evidence of lower memory use.
- No training or artifact changes.
