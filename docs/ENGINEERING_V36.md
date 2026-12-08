# NativeEar v0.36 — global spectral statistics

## Change

`ChunkedSpectralAttackAnalyzer` has an opt-in `whole_record_statistics` mode. It keeps the existing fixed-block schedule and real pre/post context, but collects raw low-rate novelty tracks for uniquely owned sample-grid frames. At EOF it applies the detector's per-track global normalization and classification once. The sample-index sequence is validated as frames are assigned, rather than retained. PCM remains pruned to the configured context.

`iter_spectral_attack_reports` exposes this mode as `whole_record_statistics=True`. It emits one globally normalized report only after EOF. The default remains incremental fixed-block reports to preserve latency and existing behavior; those reports still do not guarantee whole-record parity.

## Verification

- Added direct whole-record comparisons at 8, 44.1 and 48 kHz, with non-hop-aligned absolute stream origins and varied decoder read sizes.
- Added short-clip and partial-block comparisons at 8 and 44.1 kHz, including 80 ms, block-edge and post-block durations.
- A separate deterministic sweep covered six rates (8, 16, 22.05, 44.1, 48 and 96 kHz), ten durations (80 ms through 1.27 s), arbitrary decoder partitions and non-hop-aligned stream origins. All 60 reports matched direct detection within absolute tolerance 1e-12 for timestamps, candidate times and novelty; boundary-candidate counts also matched. Maximum observed novelty difference was 5.11e-15. Focused tests compared boundary fields and intervals; feature frame ownership checks found no gaps or duplicates.
- The 2-second loud/quiet fixture retained candidates at 0.36, 0.92 and 1.44 s. This and the other synthetic fixtures verify deterministic DSP behavior only; they do not prove semantic hearing, perceptual accuracy or broad real-recording quality.
- Focused safety suite: 29 passed. Cumulative base-only suite: 157 passed, 0 skipped. The explicit full allowlist discovered 193 tests; 10 could not import absent optional PyTorch, and the other 183 passed with no skips. Training, optimizer updates and data/weight downloads were not run.

## Resource and latency measurement

Seven Linux runs decoded a generated 2-second, 16 kHz mono WAV in 257-frame chunks, using 0.5-second blocks and 100 ms context. Global-statistics mode measured p50 43.355 ms and p95 46.898 ms decode-to-report latency. Median Python-traced peak was 4,666,929 bytes. The analyzer reported 90,664 peak internally queued PCM bytes, 12,800 PCM bytes retained at finish, and 9,624 bytes of retained feature-array payload (401 frames). The payload count excludes Python object overhead, caller-owned input and temporary working memory; traced allocation is not process RSS. These are host measurements, not Windows 11/Ryzen 5500U results.

## Limits and next gates

- Global mode has EOF latency and retains feature arrays proportional to duration, even though PCM retention is bounded. The iterator's existing duration limits are unchanged.
- The default fixed-block mode remains vulnerable to block-seam detection differences; chunk-partition invariance is not seam-equivalence.
- Full integrated review and downstream event/representation stages still join arrays and retain the 20-second cap.
- Synthetic numerical parity is not real-audio quality validation. Do not claim semantic hearing, and do not increase limits or migrate integrated review until independent real-audio, seam, full-pipeline memory, and Windows target-machine gates pass.
- Torch forward-only validation, WASAPI/device timing, deployment, and safe CapCut verification remain blocked on their respective dependencies/hardware. No original editor projects were opened or changed.
