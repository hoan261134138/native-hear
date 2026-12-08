# NativeEar v0.30 engineering checkpoint

## Change

The boundary-aware spectral attack detector accepts optional `post_roll` as a real `PCMChunk`. It requires a known matching stream ID, sample rate and channel count, and exact adjacency to the analyzed chunk end. Post-roll is bounded to five seconds, like pre-roll. Actual post-roll samples participate in STFT analysis; an otherwise right-edge candidate is no longer censored when its centered-window support is observed in the supplied following chunk.

## Reproduction and limits

At 48 kHz, a synthetic tone beginning at 0.24 s was detected at 0.23 s on the whole waveform. Split at 0.257 s, the left chunk censored the event at its right edge and the next chunk exposed only a left-boundary-censored candidate. Providing 100 ms of contiguous post-roll to the owning left chunk makes it report the candidate at 0.23 s.

This fixes a missing-context case, not seam-equivalent detector behavior. Buffer-local max normalization, median/MAD thresholds and peak selection can still change with chunk boundaries. There is no stream-level chunk owner, event merger, or split-vs-whole equivalence guarantee. Keep the 20-second cap.

## Verification

- Two focused post-roll tests cover observed-support behavior and adjacency validation.
- Cumulative base-only suite: 149 passed, 0 skipped. Full explicit allowlist: 185 tests, 10 Torch import errors, 175 remaining passed, 0 skipped.
- Seven Linux runs on synthetic 48 kHz mono with 100 ms post-roll: detector p50 23.402 ms / p95 31.678 ms; median Python-traced peak 7,043,555 bytes. This is not process RSS or Windows target performance.
- Synthetic data establishes software behavior only, not semantic hearing or broad event-detection quality.
- No training, model/data/weight downloads or generated artifacts.
