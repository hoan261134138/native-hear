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
