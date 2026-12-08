# NativeEar v0.22 engineering checkpoint

## R0 verified changes

- `nativeear.audio` accepts only supported mono/stereo real PCM and finite integral sample rates; bool, fractional and nonfinite rates are rejected.
- `nativeear.features` uses a direct FFT path for fewer than 16 samples and validates its 40 outputs as finite.
- `advanced.spectral_attacks_v21` requires actual `PCMChunk` pre-roll from the same decoder stream with contiguous sample indexes. Caller-provided boundary flags/durations are rejected. Edge-crossing windows are reported as censored candidates with an explicit interval. The legacy RMS detector no longer treats its zero-seeded first envelope as an attack. `spectral_attacks_v20` remains available for regression comparison.
- Neural separation preserves additive residual as `unassigned_native_residual`; `partition_source_candidates` and integrated reports keep it separate from source candidates and polyphony evidence.
- Edit planning invokes a render coverage gate and reanalyzes missing/inconsistent video coverage.
- Legacy `bridge.py` MCP requires explicit `--root` and scopes all file arguments.

## R1 bounded PCM foundation

`pcm_v21.py` defines immutable `PCMChunk`, half-open `CoverageSpan`, exact rational sample-relative time and an f32le stream framer with chunk and frame limits. PCM chunks own their array storage and are read-only. This intentional copy gives a clear immutability contract; it is not a zero-copy optimization.

`nativeear_v5.iter_decode_media` reads WAV data in fixed frame chunks (using SciPy memory mapping where supported) and consumes FFmpeg f32le stdout incrementally. The decoder reads no more than the configured frame limit plus one frame to detect overflow; FFmpeg stderr is discarded to avoid an unbounded error pipe, and nonzero exit is surfaced. Probe stdout is capped at 1 MiB and its deadline is enforced. Generator cancellation closes and terminates the child. `decode_media` remains a compatibility adapter that joins chunks into one bounded array.

`render_coverage_v20.inspect_render` now obtains bounded audio packet timestamp/duration output from ffprobe and checks for internal gaps, overlaps, and stream-extent overruns. Missing or malformed packet timestamps fail closed. This is packet-level continuity only and does not prove decoded sample continuity, audible continuity, or AV synchronization.

The decoder currently offers **decoded sample positions only**. `source_pts` and `source_time_base` are unknown. FFmpeg-decoded output does not establish original packet timestamp continuity, priming, edit-list offsets or synchronization with video. High-level review remains limited to 20 seconds; no long-media capability is claimed.

## Verification and measurement

- Focused safety/PCM/packet-PTS and bridge suite: 24 tests run, 23 passed and 1 optional FFmpeg skip.
- Cumulative base-only no-training suite: 140 tests passed, 2 optional FFmpeg skips.
- Full explicit no-training allowlist: 176 tests discovered, with 10 errors from unavailable optional PyTorch and 2 optional FFmpeg skips; no training or download was attempted.
- WAV chunk adapter compared exactly with the existing `read_wav` normalized samples.
- Synthetic bounded-reader checks covered fragmented pipe reads, incomplete frames, exact-cap EOF, over-cap termination and immutable chunk arrays.
- Synthetic 10-second 48 kHz stereo float32 WAV microbenchmark (Linux, 5 runs): bounded chunk iteration p50 3.86 ms and Python-traced peak 0.39 MiB; legacy whole-array `read_wav` p50 1.29 ms and Python-traced peak 11.9 MiB. This is not process RSS or Windows target performance; chunk iteration is slower in this narrow fixture but uses much less traced Python allocation.
- FFmpeg executable is unavailable, so real codec decode behavior was not verified. Windows target, WASAPI and CapCut tests were not run.
- No training, optimizer updates, model downloads, datasets or paid APIs used.
- A synthetic high-band fixture verifies additive residual conservation and exclusion from source-candidate evidence; it does not demonstrate semantic hearing or separation accuracy.

## Remaining R1/R0 issues

- Render packet continuity does not inspect decoded sample continuity, skip-sample side data, codec priming or audible gaps.
- `PCMChunk` is not yet the input contract of analysis stages; end-to-end chunk processing and long-media reporting are unimplemented.
- WAV mmap behavior is platform/format-dependent; unsupported cases use bounded-duration SciPy decode fallback.
- Neural separation residual and native-rate stopband behavior still need optional Torch forward-only validation.

Next: add packet-level timestamp coverage and connect chunk-aware analysis without dropping output/provenance, then implement the global-frame representation bank.
