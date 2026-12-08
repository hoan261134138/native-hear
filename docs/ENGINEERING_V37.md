# NativeEar v0.37 — novelty predecessor support

## Finding and change

The v0.36 global-statistics mode was numerically equivalent with 100 ms context. A controlled reduction to the detector's 40 ms half-window support exposed a subtle boundary error: the first owned novelty at a 400 ms block seam compares the frame at the seam with the preceding frame, whose centered window also needs one additional 5 ms hop of real waveform. In an 8 kHz fixture, the novelty at 400 ms differed by 0.00890 when only 40 ms was retained.

The analyzer now derives minimum context as half the longest 80 ms analysis window plus one novelty hop, using the same sample rounding as the detector. The default is this minimum (45 ms at common rates); explicit contexts below it are rejected. This also reduces repeated overlapping STFT work and retained PCM compared with the previous 100 ms default.

## Verification

- Added a regression that rejects half-window-only context and changed whole-record parity coverage to exercise the new default.
- Re-ran the 60-case synthetic sweep across 8, 16, 22.05, 44.1, 48 and 96 kHz; 80 ms–1.27 s clips; decoder partitions; and non-hop-aligned origins. All reports matched the direct detector within 1e-12 tolerance. Maximum novelty difference was 5.11e-15, with no gaps or duplicate frame ownership.
- Focused safety suite: 30 passed. Cumulative base-only suite: 158 passed, 0 skipped. The explicit full allowlist discovered 194 tests; 10 could not import absent optional PyTorch, and the other 184 passed with no skips. No training, optimizer updates or model/data downloads occurred.

## Resource/latency A/B

Seven runs per context decoded the same generated 2-second, 16 kHz mono WAV using 257-frame reads, 0.5-second blocks and global statistics:

| Context | p50 / p95 decode-to-report | Median Python-traced peak | Peak / final queued PCM | Feature payload |
|---|---:|---:|---:|---:|
| 100 ms | 39.801 / 45.140 ms | 4,666,889 bytes | 90,664 / 12,800 bytes | 9,624 bytes |
| 45 ms | 35.430 / 37.718 ms | 3,943,523 bytes | 77,456 / 5,760 bytes | 9,624 bytes |

These are Linux host measurements; traced allocation is not process RSS, and they do not represent Windows 11/Ryzen 5500U performance. Feature-state payload remains duration-proportional and does not change with this context reduction.

## Limits

This fixes a specific support/efficiency defect in deterministic DSP. It does not validate real-recording onset quality, semantic hearing or fixed-block seam behavior. Global mode still delays output until EOF; default fixed-block mode still has local thresholds and can differ at seams. Full integrated review and its 20-second limit are unchanged.
