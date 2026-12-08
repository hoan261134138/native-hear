# NativeEar v0.29 engineering checkpoint

## Change

`TransformCache` previously counted only frozen transform results while each entry also held its input PCM alive. It now requires an immutable bytes-backed NumPy input, rejects reversible read-only flags on owned/writable-base arrays, and includes the source backing allocation plus frozen output arrays in the configured cache budget. Repeated transforms of the same root array count its source buffer once. The report exposes total retained bytes and separate input/output byte counts.

When an entry does not fit, the transform still runs and its result is returned uncached; no analysis quality is reduced. The cache's byte limit is not a bound for `Graph._values`, opaque/nested stage results, or temporary working memory. Full DAG accounting/reclamation remains open (R2-02).

## Verification

- Focused graph/cache regression tests: 8 passed.
- Tests cover exact cache reuse, byte-backed input, mutable base rejection, reversibly read-only owned input, and input+output budget enforcement.
- Cumulative base-only suite: 147 passed, 0 skipped. Full explicit allowlist: 183 tests, 10 Torch import errors, 173 remaining passed, 0 skipped.
- Seven Linux runs on a 2-second mono float32 source (384,000 bytes) and 128,000-byte transform: cache miss p50 0.024 ms / p95 0.133 ms; hit p50 0.508 us / p95 4.593 us. Cache reports 512,000 retained bytes for the one entry. This narrow microbenchmark is not end-to-end latency, process RSS, or Windows performance.
- No training, weights, datasets or model artifacts involved.
