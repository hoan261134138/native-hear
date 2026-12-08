# NativeEar v0.28 engineering checkpoint

## Change

`spectral_attacks_v21` now places the origin of its STFT hop grid on global sample multiples when given a `PCMChunk`. It pads the start of the actual analysis buffer by `grid_origin_sample % hop` zeros, compensates returned local times for that pad, and exposes the global origin and hop in samples. This prevents a chunk beginning at an arbitrary sample index from shifting frame timestamps relative to another chunk.

This is not seam-equivalent event processing. Per-buffer novelty normalization and thresholding can still differ from whole-recording detection; right-context buffering and event ownership across splits remain unimplemented. No duration cap was increased.

## Verification

- Focused safety suite: 20 passed.
- Cumulative base-only no-training suite: 145 passed, 0 skipped, with FFmpeg 6.1.1 installed.
- Full explicit allowlist: 181 tests, 10 errors caused by unavailable Torch imports, 171 passed, 0 skipped.
- `compileall` and `git diff --check` passed.
- No trained parameters, weights, checkpoints, data or source dependencies added.

## Measurement

Synthetic 1-second 48 kHz mono input with 100 ms pre-roll and non-hop-aligned sample start, seven Linux runs: p50 20.29 ms, p95 29.10 ms, median Python-traced peak 19.97 MiB. This is not process RSS or a Windows target measurement.

## Remaining work

Global frame phase is one prerequisite only. Build a chunk-aware stream processor with observed left/right context, global frame state, explicit gap/reset behavior and seam-equivalence tests before relaxing the 20-second review cap.
