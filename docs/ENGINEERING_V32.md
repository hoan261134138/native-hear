# NativeEar v0.32 engineering checkpoint

## Change

`ChunkedSpectralAttackAnalyzer` provides an opt-in fixed-block consumer for `PCMChunk` streams. Blocks are anchored at the first stream sample and have a fixed duration independent of decoder packet boundaries. Each completed block uses available contiguous left context and waits for configured right context before analysis. The final partial block is processed by `finish()` without inventing post-roll. Stream ID, sample rate, channel count, dtype and sample continuity are checked explicitly.

The analyzer prunes old PCM and exposes buffered/peak queued bytes. The queue is bounded by the fixed target/context windows plus the incoming chunk, though temporary detector allocations and caller-owned input are not included. `feed()` returns reports as blocks complete; `finish()` is required to flush the tail and is single-use.

## Verification and limits

- Tests compare novelty, frame times, candidates and censored-boundary outputs exactly for multiple decoder partitions, including 257-frame fragments.
- Discontinuities and post-finish reuse are rejected; a small-fragment test checks the queue byte bound.
- Partition invariance applies to the fixed-block schedule only. It does not assert equivalence to a whole-record detector call, and the integrated review remains array-based.
- No semantic hearing, broad detector accuracy, or Windows performance claim.
- Cumulative base-only suite: 153 passed, 0 skipped. Full explicit allowlist: 189 tests, 10 Torch import errors, 179 remaining passed, 0 skipped.
- Seven Linux runs on 2 seconds of 16 kHz mono float32 delivered in 257-frame chunks: p50 76.683 ms / p95 81.893 ms; median Python-traced peak 4,656,885 bytes; peak queued PCM 45,332 bytes, final queued PCM 6,400 bytes. These are not process RSS or Windows-target measurements.
