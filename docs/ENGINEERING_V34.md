# NativeEar v0.34 engineering checkpoint

## Change

Streaming attack reports now include `stream_analysis_mode`, `whole_record_parity_verified: false`, and an explicit warning. Deterministic invariance to decoder split points is not evidence that fixed-block analysis preserves whole-record sensitivity.

## Quality probe

On a 2-second synthetic 16 kHz mono signal with persistent tones introduced at 0.37 s (0.8 amplitude), 0.92 s (0.08) and 1.45 s (0.2), whole-record analysis reported candidates at 0.36, 0.92 and 1.44 s. Fixed 0.5-second blocks with 100 ms context reported only 0.36 s. A 1.5-second block with 100 ms context and 0.5-second blocks with 750 ms context recovered the three fixture candidates, at higher buffering/latency.

This is a narrow synthetic sensitivity probe, not proof of semantic hearing or broad accuracy. It demonstrates that local normalization/threshold statistics alter chunked results. Keep the stream interface experimental; do not replace whole-record analysis or raise duration limits based on partition-invariance tests alone.

## Verification

- Focused report-metadata and decoder-partition regression passed.
- Cumulative base-only suite: 154 passed, 0 skipped. Full explicit allowlist: 190 tests, 10 Torch import errors, 180 remaining passed, 0 skipped.
