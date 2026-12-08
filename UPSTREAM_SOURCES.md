# Upstream sources considered

No external source code or pretrained artifact was downloaded in R0.

## Official/local references already in the handoff

- Microsoft Core Audio WASAPI documentation: planned for R5 native capture implementation.
- ITU-R BS.1770 / EBU R128 references: planned standards oracle work for R4.
- SciPy FFT/STFT and resampling implementation: used as the existing local baseline; no new package adoption.
- NumPy FFT/array implementation: used for R0 finite short-input fallback.

## Licensing/dependency decisions

No new runtime dependency was adopted in R0. The isolated test environment uses NumPy and SciPy already present in the baseline dependency set.
