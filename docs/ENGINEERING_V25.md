# NativeEar v0.25 engineering checkpoint

## Change

`assess_packet_pts` previously compared each adjacent packet gap or overlap independently against tolerance. Repeated 15 ms gaps under a 20 ms threshold could accumulate beyond tolerance and still be called continuous when the stream extent ended at the last packet. The gate now accumulates signed packet-boundary offsets, reports the first cumulative threshold crossing and maximum absolute offset, and classifies the sequence as discontinuous once the accumulated deviation exceeds tolerance.

This remains packet timestamp analysis only. It does not prove decoded sample continuity, audible continuity, codec-delay handling or audio/video synchronization.

## Verification

- Focused packet/safety suite: 26 tests run, 25 passed, 1 FFmpeg-dependent skip.
- Cumulative base-only suite: 143 passed, 2 FFmpeg-dependent skips.
- `compileall` and `git diff --check` passed.
- No model weights, training, data downloads, external source code or dependencies.

## Measurement

10,000 synthetic contiguous packet intervals, seven runs on Linux: p50 86.48 ms, p95 98.61 ms, median incremental Python-traced allocation 0.81 MiB. The input list allocation was outside the tracing interval. This is a narrow algorithm-level test, not full render inspection or Windows performance.

## Remaining work

The bounded PCM decoder and packet-level cumulative drift gate are still only R1/R6 foundations. High-level analysis assembles whole arrays, decoded-sample gaps and codec priming remain unverified, and the 20-second cap remains. Real FFmpeg/ffprobe and Windows validation are still unavailable.
