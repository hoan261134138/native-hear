# NativeEar v0.35 engineering checkpoint

## Change

Each spectral window previously computed the first novelty difference against literal zero and normalized by the maximum over all frames, including frames whose support contained artificial zero-extension at the context edge. Those edge transients could become the local maximum and suppress quieter real events. The detector now starts differencing from the first observed log magnitude and excludes/zeros half-window edge frames when computing the per-window scale.

## Targeted evidence

The v0.34 failing synthetic case (continuous tones introduced at 0.37 s/.8 amplitude, 0.92 s/.08 and 1.45 s/.2) now yields 0.36, 0.92 and 1.44 s from both whole-record and 0.5-second blocks with 100 ms context. A repeated-onset fixture matches 4/4 candidates. The prior quiet-after-loud regression is added as a focused test.

This only isolates one normalization artifact. Other local statistics or event interactions may still differ by block; reports continue to state whole-record parity is unverified. Synthetic fixtures do not prove semantic hearing or broad real-world accuracy.

## Verification

- Focused edge-censoring, weak-after-loud, and split-invariance tests pass.
- Cumulative base-only suite: 155 passed, 0 skipped. Full explicit allowlist: 191 tests, 10 Torch import errors, 181 remaining passed, 0 skipped.
- Seven Linux runs, 2-second 16 kHz WAV through 257-frame decoder reads, 0.5-second blocks and 100 ms context: decode-to-report p50 43.161 ms / p95 89.132 ms; median Python-traced peak 4,669,363 bytes. Timing varied substantially and is not process RSS or Windows performance.
- No training or model/data/weight downloads.
