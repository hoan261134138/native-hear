# NativeEar v0.21 progress

## R0 status

R0 implementation batch: **implemented and base-verified**.

| Item | Result |
|---|---|
| Short/nonfinite PCM | Finite 40-feature output for short mono/stereo inputs; complex PCM and bool/fractional/nonfinite sample rates are rejected. |
| Boundary onset | Added `spectral_attacks_v21` and legacy `spectral_attacks_v20` retains v0.20 behavior for comparison. The default `spectral_attacks` is v0.21. |
| Neural residual | Neural masks no longer redistribute native-rate residual across stems; residual is appended and explicitly labeled `unassigned_native_residual`. |
| Render coverage | Planning now exposes render coverage and blocks reanalysis decisions when video coverage is unavailable or inconsistent. |
| Legacy MCP scope | `bridge.py` MCP mode now requires `--root` and resolves media/model paths inside the supplied `Scope`. |

## Verification

- Baseline v0.20 base suite before changes: 123 tests, 2 skipped.
- Reproduced v0.20 audit: boundary onset, fractional rate and short-input defects confirmed.
- v0.21 base suite: 129 tests, 0 failures, 2 environment skips.
- Reproduced audit after R0:
  - short-input defect: corrected
  - fractional-rate defect: corrected
  - boundary onset: no candidate at sample zero without pre-roll
- Full no-training allowlist: 165 tests, 10 errors caused only by missing optional `torch` in the isolated Linux environment; 2 FFmpeg/ffprobe skips.
- Torchaudio/weights/data: none used or downloaded.
- Training/optimizer updates: none performed.
- 48 kHz 1-second `features` development-container microbenchmark: 2.651 ms p50, 2.809 ms p95 over 100 warm runs. This is not a Windows end-to-end result.
- Source release `NativeEar-v0.21-source.zip` SHA-256: `046fc97e9e3d1b02e1fb98d31fc0626660dbe09b930bc98ed3225d7a6a2ca3da`.

## Environment

- Linux container, Python 3.12.3, NumPy 2.5.5, SciPy available.
- Base verification in `/tmp/nativeear-venv`.
- Windows 11/Ryzen 5 5500U/WASAPI/CapCut validation unavailable in this session.
- FFmpeg/ffprobe unavailable.
- PyTorch CPU wheel could not be downloaded because outbound DNS was unavailable.

## Next executable task

R1: native PCM/timebase/coverage substrate. Keep the 20-second legacy limit until bounded chunk and PTS handling is implemented.
