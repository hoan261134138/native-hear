# NativeEar v0.39 — decoded-frame timeline mapping

## Change

`inspect_audio_timing` now reads FFprobe decoded-frame `best_effort_timestamp` and `nb_samples` together with the audio stream time base and rate. It maps each frame, in decoder output order, to a half-open PCM sample range using the cumulative frame sample counts. The mapping is returned only when metadata is complete, frame counts are positive, the rate agrees with decoded PCM, and the total frame sample count exactly equals the independently counted FFmpeg output.

The report separates contiguous timestamp segments and notes gaps, overlaps and cumulative drift. Missing timestamps/counts, invalid time bases, or aggregate frame/output disagreement yield an `unknown` mapping. Packet timestamps remain unmapped to PCM; codec skip/discard metadata is neither interpreted as a correction nor applied. Reported gaps describe timestamp discontinuities between frames, not proven missing or silent audio. Neither this mapping nor packet continuity proves acoustic continuity or AV synchronization.

## Verification

- Focused render/timing suite: 12 passed. It covers successful WAV/AAC mapping, exact-count mismatch, missing frame metadata, timestamp gaps/overlaps, accumulated sub-tolerance drift, and the independent packet mapping remaining unknown.
- Cumulative platform-independent allowlist: 162 passed, 0 skipped.
- Generated 2-second, 16 kHz mono WAV, AAC, MP3 and FLAC fixtures all had FFprobe frame sample totals matching separately decoded PCM. Totals were 32,000 WAV; 32,768 AAC; 32,000 MP3; and 32,000 FLAC. AAC skip-sample metadata was observed and not applied. These synthetic fixtures validate only this local FFmpeg build/path, not every encoder, container, edit list or decoder version.
- No training, optimizer updates, model/data downloads, paid API calls or CapCut edits.

## Resource measurement

An initial implementation used three FFprobe requests; consolidating stream, packet and frame metadata into one bounded request removed two launches. Seven Linux inspections of a generated 2-second, 16 kHz mono AAC sine file measured p50 131.293 ms and p95 (nearest-rank, maximum of seven) 140.825 ms. Median Python-traced peak allocation was 1,120,430 bytes. The v0.38 seven-run comparison was p50 170.802 ms, p95 208.997 ms and median traced peak 1,106,884 bytes. A 60-second AAC fixture produced 239,523 bytes of combined probe output, below the existing 1 MiB output cap. Small-run timing is noisy and not Windows/Ryzen performance evidence; traced memory excludes child/native memory.

## Remaining work

R1-02 remains in progress: a decoded-frame/PCM order association is not a packet-to-output mapping or a codec-delay correction. Broader media/version validation, timestamp-preserving decoder semantics, conservative sample-gap spans, and Windows/Ryzen profiling remain outstanding. Stream, packet and frame metadata share one bounded FFprobe request, but FFprobe frame decoding remains separate from FFmpeg's PCM decode.
