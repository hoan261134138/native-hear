# NativeEar v0.24 engineering checkpoint

## Change

`iter_decode_media` previously used a full-array `wavfile.read` fallback whenever SciPy could not memory-map a WAV. SciPy's 24-bit packed integer samples use a three-byte container and cannot be memory-mapped. The fallback now uses the standard-library `wave` reader in bounded frame slices for uncompressed 8-, 16-, 24- and 32-bit integer PCM. It validates sample rate, channel count, declared duration and complete frame reads. Unsupported/compressed formats fail explicitly rather than materializing the whole file.

The 24-bit path decodes little-endian packed values with explicit sign extension and divides by 2^23. Tests cover minimum, maximum, zero, signed values, exact chunk boundaries, normalized output and refusal above the duration limit. Float WAV continues through SciPy's memory-mapped path when supported.

## Verification

- Focused safety/PCM/packet/bridge tests: 26 run, 25 passed, 1 FFmpeg-dependent skip.
- Cumulative base-only no-training suite: 142 passed, 2 FFmpeg-dependent skips.
- `compileall` and `git diff --check` passed.
- No training, data/model/checkpoint acquisition or external code integration.

## Measurement

Generated silent 10-second, 48 kHz, stereo, packed 24-bit WAV; 4,096-frame chunks; five runs on Linux: p50 18.95 ms, p95 19.28 ms, median Python-traced peak 0.41 MiB. This measures WAV iteration only, not process RSS, downstream analysis, Windows, or the Ryzen 5500U. A first benchmark fixture failed because the standard-library writer does not support append mode; the fixture was regenerated with one valid streaming writer and the measurement rerun.

## Next

The decoder now avoids whole-file fallback for supported integer WAV. High-level stages still join chunks and review remains capped at 20 seconds. Next R1 work is a global frame grid and seam-equivalent chunk analysis, plus better PTS/sample coverage before considering any duration-limit increase. FFmpeg and Windows validation remain unavailable in this environment.
