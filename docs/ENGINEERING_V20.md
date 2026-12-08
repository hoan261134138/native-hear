# NativeEar v0.20 — N7 deployment gates, part 1

No training, optimizer steps, dataset decisions, downloaded pretrained checkpoints or paid model calls. The complete package has not been installed on the Windows computer. A separate bounded Windows probe and the existing CapCut connector were tested.

## Windows evidence

- Python 3.13.9 x64 with NumPy, SciPy, MCP and psutil; Torch was not available. Installed PyAudioWPatch 0.2.12.9 in a separate dependency target, not in the existing Python environment. D: had 8,713,445,376 free bytes at audit.
- Speaker-loopback probe captured 120,000 PCM16 samples per channel at 48 kHz stereo. Quiet synthetic playback marker correlation: 0.9732848734. The probe saved no raw system audio. This is a hardware-path test, not the full NativeEar streaming engine, native CapCut playback, or semantic hearing.
- Existing CapCut connector rendered an approximate two-second preview of the disposable N3 timing fixture. The existing AudioReview connector failed to connect. Local FFmpeg/ffprobe independently decoded the resulting preview: audio stream start 0 s, duration 1.432993 s, video duration 2 s, 63,488 decoded stereo frames at 44.1 kHz (1.439637 s). Known pulse reference matched at 0.833333 s, similarity 0.965893. Audio beyond 1.432993 s is not verified. Do not equate missing extent with verified silence or approve the entire timeline. The approximate renderer omits some CapCut effects; no native UI playback performed.
- Exact measured fields in `benchmarks/windows_v20_runtime.json`.

## Code change

`render_coverage_v20.py` adds a scoped read-only extent preflight, with CLI and `inspect_render_coverage` MCP tool. Requires explicit audio/video stream timestamps and native decoded frame count; returns `reanalyze` for missing start/tail or material decode-length discrepancy. Does not verify internal PTS continuity, timeline alignment, or semantic completeness. Current timing decision pipeline retains its independent clock coverage gate; this additional preflight is not automatically invoked by all review calls. Six targeted non-training tests, including a real FFmpeg fixture and MCP dispatch.

## Remaining N7 gates

Full archive transfer and Windows installation, package-level MCP host handshake, Windows Job Object checks, actual capture module integration, native CapCut preview capture/clock anchoring, continuous PTS coverage, sustained resource profiling, dependency lock, full training-interface completion. No claim of production readiness or real-world quality parity.

## Verification

Final non-training allowlist: 172 tests passed in 57.451 seconds in the development container (6 new). The two Windows hardware/preview probes are separate from that suite. Full deployment remains pending.
