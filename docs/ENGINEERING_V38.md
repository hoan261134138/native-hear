# NativeEar v0.38 — packet and decoded-sample timing

## Change

Added the scoped, read-only MCP tool `inspect_audio_timing`. It:

- Inspects first-audio-stream packet PTS/durations with FFprobe and reuses the existing bounded PTS gap/overlap/cumulative-offset checks.
- Streams decoded PCM through `iter_decode_media` and counts observed sample frames without joining or retaining the waveform.
- Reports container duration, decoder-output duration difference, and FFprobe `Skip Samples` / discard-padding side data independently.
- Leaves `source_pts_to_sample_mapping` unknown, sets `gap_free_verified=false`, and never applies codec-delay metadata to decoded samples. Missing stream start PTS stays unknown rather than being assumed zero.
- Hashes the scoped source before and after inspection. FFprobe output and runtime use the existing bounded subprocess and decode limits.

The render coverage report also now includes separately reported codec skip/discard metadata. Existing packet-continuity and edit-gate semantics remain conservative.

## Verification

- Tests cover malformed/incomplete skip side data, packet timing, missing WAV start-time metadata, sample counts, unchanged render inspection, and the MCP response contract.
- A locally generated one-second 16 kHz AAC file on this Linux/FFmpeg host reported 1,024 skip samples while the decoder emitted 16,384 frames (1.024 seconds) against a nominal 16,000-sample stream. The inspector reports the 24 ms difference and metadata separately, without trimming or asserting a sample mapping. This is a timing-interface fixture, not evidence about semantic hearing.
- Focused render/timing suite: 11 passed. Cumulative regression totals are recorded in `PROGRESS.md`.
- No model/data downloads, training, calibration, CapCut project access or external API calls.

## Resource measurement

Seven Linux inspections of a generated 2-second, 16 kHz mono AAC file (33 packets) measured p50 170.802 ms, p95 208.997 ms and median Python-traced peak 1,106,884 bytes. The function counts decoded samples incrementally and does not retain the full PCM; the packet metadata is capped by the existing bounded FFprobe subprocess. Traced allocation excludes process/native memory and is not a Windows target measurement.

## Remaining timing work

The tool does not associate packet timestamps or skip side data with decoded PCM frame intervals. A packet marked `Skip Samples` is not itself a validated count of output samples to remove; codec delay, discard padding and demuxer behavior require a timestamp-preserving decoder contract and per-codec tests. Internal packet gaps therefore remain separate evidence, not decoded-sample gap spans. R1-02 remains in progress.
