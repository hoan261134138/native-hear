# NativeEar v0.22 progress

## R0 status

R0 implementation batch: **implemented and base-verified**.

| Item | Result |
|---|---|
| Short/nonfinite PCM | Finite 40-feature output for short mono/stereo inputs; complex PCM and bool/fractional/nonfinite sample rates are rejected. |
| Boundary onset | Added `spectral_attacks_v21`; pre-roll requires actual PCM chunks with matching decoder stream identity and contiguous sample indexes. Edge-crossing events are censored with support intervals. The legacy RMS path no longer emits a seeded sample-zero candidate. |
| Neural residual | Neural masks no longer redistribute native-rate residual across stems; residual is appended and explicitly labeled `unassigned_native_residual`. Integrated reports and stem-evidence graphs keep that residual out of source candidate lists. |
| Render coverage | Planning now exposes render coverage and blocks reanalysis decisions when video coverage is unavailable or inconsistent. |
| Legacy MCP scope | `bridge.py` MCP mode now requires `--root` and resolves media/model paths inside the supplied `Scope`. |

## R1 status

R1 foundation: **partial; end-to-end chunk analysis remains open**.

- Added immutable `PCMChunk` and half-open `CoverageSpan` with exact rational sample-relative time.
- Added a bounded f32le stream framer that handles short reads, malformed frame tails and one-frame-over-limit detection.
- Added `iter_decode_media`; WAV input is iterated in bounded frame slices and FFmpeg output is consumed incrementally. Probe output is capped at 1 MiB and subprocess deadlines/termination are enforced.
- Kept `decode_media` as a compatibility adapter that joins chunks. No 20-second analysis limit was removed.
- The chunk contract states decoded sample coverage only. Original PTS continuity, priming, edit-list offsets and AV synchronization remain unknown.
- Render inspection parses a bounded packet PTS listing and refuses extent-consistent status on internal packet gaps, overlaps, extent overruns or missing timestamps. Packet continuity is not proof of decoded-sample/audio continuity.

## Verification

- Baseline v0.20 base suite before changes: 123 tests, 2 skipped.
- Reproduced v0.20 audit: boundary onset, fractional rate and short-input defects confirmed.
- Initial v0.21 R0 base suite: 129 tests, 0 failures, 2 environment skips.
- Reproduced audit after R0:
  - short-input defect: corrected
  - fractional-rate defect: corrected
  - boundary onset: no candidate at sample zero without pre-roll
- Full no-training allowlist: 176 tests discovered; 10 Torch-dependent errors because optional `torch` is unavailable in this isolated Linux environment; 2 FFmpeg/ffprobe skips. No training or downloads were attempted.
- Torchaudio/weights/data: none used or downloaded.
- Training/optimizer updates: none performed.
- 48 kHz 1-second `features` development-container microbenchmark: 2.651 ms p50, 2.809 ms p95 over 100 warm runs. This is not a Windows end-to-end result.
- Source release SHA-256 values are recorded in `RELEASE_SHA256.txt`.
- Latest focused R0/R1 safety, packet-PTS and bridge suite: 24 tests run, 23 passed and 1 FFmpeg-dependent skip.
- Latest cumulative base-only suite: 140 tests passed, 2 FFmpeg-dependent skips.
- WAV iterator output matched the old `read_wav` array exactly for a float32 fixture. Synthetic stream checks cover partial reads, exact cap, over-cap termination, malformed frames, immutable chunks, probe timeout and output limits.
- Synthetic onset fixtures cover steady boundary tones, actual contiguous pre-roll, censored edge events, and rejection of caller-asserted boundary metadata.
- A high-band preservation fixture confirms that native-rate content outside the modeled source output remains an unassigned residual and reconstructs additively; this synthetic check does not establish semantic separation quality.
- Synthetic 10-second 48 kHz stereo float32 WAV microbenchmark (Linux, 5 runs): bounded chunk iteration p50 3.86 ms and Python-traced peak 0.39 MiB; legacy whole-array `read_wav` p50 1.29 ms and Python-traced peak 11.9 MiB. This is a narrow synthetic measurement, not process RSS or Windows performance; chunking trades throughput for lower traced allocation.

## Environment

- Linux container, Python 3.12.3, NumPy 2.5.5, SciPy available.
- Base verification in `/tmp/nativeear-venv`.
- Windows 11/Ryzen 5 5500U/WASAPI/CapCut validation unavailable in this session.
- FFmpeg/ffprobe unavailable.
- PyTorch CPU wheel could not be obtained because outbound DNS was unavailable; the full allowlist remains blocked on that optional dependency.

## Next executable task

Continue R1: bounded packet-level PTS continuity and explicit unknown/gap spans; then migrate downstream stages to a global chunk/frame grid and verify seam parity. Keep the 20-second legacy analysis limit until end-to-end chunk processing and coverage-aware reporting work.
