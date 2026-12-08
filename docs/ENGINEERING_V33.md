# NativeEar v0.33 engineering checkpoint

## Change

`iter_spectral_attack_reports(path, ...)` wires the existing bounded `iter_decode_media` generator to `ChunkedSpectralAttackAnalyzer`. It emits fixed-block reports as soon as required post-context is decoded and flushes the final partial block at EOF. The API defaults to the existing 20-second decode cap; an explicit value up to the decoder's existing 60-second maximum is supported for this attack-only path.

The multi-stage `review()` implementation is unchanged and remains capped at 20 seconds because its other consumers still require whole arrays. The new iterator does not provide whole-record spectral parity; its threshold normalization is fixed-block-local.

## Verification

- A local WAV decoded with 257-frame and 4096-frame reads gives exactly matching per-block novelty arrays, frame times, candidates and censored boundaries.
- Focused integration test passed. Cumulative base-only suite: 154 passed, 0 skipped. Full explicit allowlist: 190 tests, 10 Torch import errors, 180 remaining passed, 0 skipped.
- Seven Linux runs on a 2-second 16 kHz mono WAV using 257-frame reads, 0.5-second blocks and 100 ms context: p50 85.687 ms / p95 102.306 ms; median Python-traced peak 4,668,421 bytes. This is not process RSS or Windows-target performance.
- This performs deterministic DSP candidate extraction only; it proves no semantic hearing capability.
- No training or model/data/weight downloads.
