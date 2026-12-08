# NativeEar v0.27 validation checkpoint

No source code changed from v0.26. This release records real FFmpeg validation after installing system FFmpeg/ffprobe 6.1.1 for testing.

## Verification

- `test_media_decode_and_limit`: passed against an actual FFmpeg FLAC conversion.
- `test_real_render_and_mcp`: passed with a disposable generated MP4 only.
- Cumulative base-only no-training suite: 144 passed, 0 skipped.
- Focused safety/packet/bridge suite: 28 passed, 0 skipped.
- Full explicit no-training allowlist: 180 tests, 10 errors from unavailable optional PyTorch imports, 170 passed, 0 skipped. PyTorch is absent, no cached CPU wheel exists, no configured apt candidate exists, and prior package retrieval failed due outbound DNS.
- No training, model/weight/checkpoint/data downloads, learned parameter updates or model artifacts.

## Streaming decode measurement

Temporary synthetic stereo 48 kHz int16 WAV encoded as FLAC with FFmpeg 6.1.1; decoder consumed each 8,192-frame chunk immediately and compared it to the reference without accumulating the output. Seven Linux runs: p50 97.87 ms, p95 117.44 ms, median Python-traced peak 0.45 MiB, maximum absolute PCM error 0. This is not process RSS, a codec-wide result, or Windows performance.

An earlier benchmark harness accumulated all yielded chunks and reported a larger traced peak; it was not a valid bounded-consumer measurement and is not used as a bounded-memory claim.

## Licensing/environment

The test host installed Ubuntu's FFmpeg 6.1.1 package, built with GPL components. The executable/libraries are test-host tools only and are excluded from NativeEar and all releases. No FFmpeg source was copied or integrated. NativeEar continues to require users to provide their own compatible local FFmpeg distribution for non-WAV paths.

## Remaining work

High-level analysis still assembles complete arrays and remains capped at 20 seconds. This verification does not establish Windows, Ryzen 5500U, WASAPI, CapCut, all-codec, or neural-forward behavior.
