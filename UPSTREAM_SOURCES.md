# Upstream sources considered

No external source code or pretrained artifact was downloaded in R0.

## Official/local references already in the handoff

- Microsoft Core Audio WASAPI documentation: planned for R5 native capture implementation.
- ITU-R BS.1770 / EBU R128 references: planned standards oracle work for R4.
- SciPy FFT/STFT and resampling implementation: used as the existing local baseline; no new package adoption.
- NumPy FFT/array implementation: used for R0 finite short-input fallback.

## Licensing/dependency decisions

No new runtime dependency was adopted in R0. The isolated test environment uses NumPy and SciPy already present in the baseline dependency set.

## R1/R0 algorithm review

- Reviewed [`librosa/onset.py`](https://github.com/librosa/librosa/blob/a5e41525b75ca0b22331c6afba6f5392829a0809/librosa/onset.py) at commit `a5e41525b75ca0b22331c6afba6f5392829a0809`; inspected `onset_strength`, `onset_detect` and their separation of novelty construction from peak picking. The source documents positive spectral flux and a local-maximum filter for vibrato suppression, then uses a distinct peak-picking stage with local averaging and a wait interval. Its upstream license at the same revision is ISC (`LICENSE.md`, blob `22233a208b8776abdab2efcfb5ee34af616cb1ef`), which permits commercial use with notice.
- No librosa source was copied or dependency added. The RMS repair is an independent implementation: it removes the artificial zero-seeded first difference, uses a median/MAD noise floor, and compares peak strength with a trailing 100 ms local RMS level. This borrows only the general engineering principle of separating onset strength from locally adaptive peak selection; librosa's spectrogram-specific algorithm and dataset-tuned peak parameters are not treated as an RMS solution.

## Bounded WAV decoder review

- Inspected SciPy `scipy/io/wavfile.py` at release tag `v1.18.1`, source blob `e9f7affcd2fa6ac108581a25853cb52347bea478`, and its `LICENSE.txt` blob `1032aece8a8109d67f238de6865d8b08e750a8c0` (BSD 3-Clause). SciPy documents and implements memory mapping for 1-, 2-, 4- and 8-byte samples; packed 24-bit PCM cannot be mapped. This caused NativeEar's prior fallback to materialize the full decoded WAV.
- NativeEar now uses Python's standard-library `wave` reader in bounded frame slices for uncompressed integer PCM widths 8/16/24/32 when SciPy mapping fails. Packed 24-bit sign extension is independently implemented and checked at minimum, zero and maximum values. Unsupported/compressed WAV fallback formats raise an explicit error; no whole-file retry, source code import, new dependency or third-party binary was added.
- Official SciPy 1.18.0 API documentation confirms the byte-width/mmap limitation and 24-bit representation: https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.wavfile.read.html. Installed validation runtime was SciPy 1.18.1.

## FFmpeg validation environment

- Installed Ubuntu's FFmpeg 6.1.1 package for real decode/render verification. `ffmpeg -version` reported a GPL-enabled build; the executable and libraries remain system test dependencies only and are not included in NativeEar source or releases. No FFmpeg source was copied or integrated. Users must obtain and comply with the license terms of their own FFmpeg distribution.
- Actual tests `test_media_decode_and_limit` and `test_real_render_and_mcp` passed. A generated 10-second stereo FLAC decoded incrementally with exact parity to its int16 PCM reference. This validates the tested local path, not all codecs or Windows behavior.
