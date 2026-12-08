# NativeEar v0.26 engineering checkpoint

## Change

`spectral_attacks_v21` previously marked any nonempty contiguous pre-roll as complete context. Its longest centered STFT window is nominally 80 ms, so the left half-window requires 40 ms of real prior samples. The detector now computes this requirement, reports `insufficient_pre_roll` when applicable, and censors candidate events in the remaining unobserved support. Events outside the uncertain region remain available. No caller-supplied duration or boundary label is accepted as evidence.

The change preserves the full-window zero-extension behavior for computing candidates but prevents those padded edge results from being treated as confirmed. It does not improve the underlying detector's semantic accuracy or guarantee physical-contact timing.

## Verification

- Focused safety suite: 19 passed.
- Cumulative base-only no-training suite: 144 passed, 2 FFmpeg-dependent skips.
- `compileall` and `git diff --check` passed.
- No weights, checkpoints, data, training, or external code integration.

## Measurement

Synthetic 1-second 48 kHz mono input, seven Linux runs:

| Context | p50 | p95 | median Python-traced peak |
|---|---:|---:|---:|
| no pre-roll | 17.80 ms | 25.26 ms | 17.72 MiB |
| contiguous 100 ms pre-roll | 19.48 ms | 22.27 ms | 19.88 MiB |

These are narrow detector timings, not process RSS or Windows Ryzen target measurements. The extra observed context increases temporary allocations as expected.

## Remaining work

Chunk analysis is still not end-to-end, global STFT frame alignment across arbitrary chunk starts is unresolved, and the 20-second review limit remains. This change only avoids treating incomplete centered-window context as verified.
