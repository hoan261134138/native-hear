# NativeEar v0.23 engineering checkpoint

## Changes

- The RMS event detector no longer compares its first envelope value against an artificial zero. It now applies a median/MAD novelty floor and a trailing 100 ms local RMS-level gate instead of a global-maximum fraction.
- The controlled weak-after-loud fixture (0.9 amplitude at 0.2 s, 0.025 at 0.8 s) reports both events. A steady 440 Hz tone remains event-free. These test cases validate only those constructed conditions, not general auditory accuracy.
- `PCMChunk.samples` is now a NumPy view over an immutable byte buffer. Tests verify that setting `flags.writeable=True` fails and source-array mutation cannot alter stored samples.
- Reviewed the pinned librosa onset implementation and ISC license for algorithmic comparison only. No librosa code, dependency or model artifact was added; see `UPSTREAM_SOURCES.md`.

## Verification

- Focused safety/PCM/packet/bridge tests: 25 run, 24 passed, 1 FFmpeg-dependent skip.
- Cumulative base-only no-training suite: 141 passed, 2 FFmpeg-dependent skips.
- `compileall` and `git diff --check` passed.
- Full PyTorch-dependent allowlist remains unverified in this environment because optional Torch is unavailable; real FFmpeg/ffprobe and Windows/CapCut checks remain blocked by missing tools/hardware.
- No training, optimizer updates, calibration, datasets, model weights, checkpoints or learned parameters were used or added.

## Measurements

Linux container, NumPy 2.5.5/SciPy 1.18.1; synthetic silence only, seven runs per duration:

| `nativeear.analyze` input | p50 | p95 | median Python-traced allocation |
|---|---:|---:|---:|
| 1 s, 16 kHz stereo | 6.43 ms | 7.17 ms | 1.44 MiB |
| 10 s, 16 kHz stereo | 43.39 ms | 47.04 ms | 12.21 MiB |
| 20 s, 16 kHz stereo | 91.91 ms | 127.83 ms | 24.43 MiB |

These are analysis-only timings; allocation is Python-traced, not process RSS. They do not measure decoding, integrated review, Windows, or the Ryzen 5500U.

PCM construction comparison, 8,192-frame stereo float32 chunks, 2,000 iterations over seven runs:

| Implementation | p50 | p95 | median traced peak |
|---|---:|---:|---:|
| v0.22 owned read-only ndarray | 23.28 us | 26.30 us | 64.5 KiB |
| v0.23 immutable bytes backing | 27.56 us | 28.56 us | 64.6 KiB |

The approximately 18% p50 construction cost is accepted to enforce immutability; it does not materially change chunk storage size. Benchmark conditions are narrow and not a production workload.

## Remaining work

The 20-second limit remains. Analysis still consumes complete arrays; the WAV fallback can load a full file when memory mapping is unsupported; decoded sample indexes do not prove presentation-time continuity; and FFmpeg, Torch forward-only, Windows device capture, deployment and disposable CapCut integration checks remain outstanding. Continue R1 with bounded WAV fallback decoding and chunk-aware global-frame processing before raising any duration limit.
