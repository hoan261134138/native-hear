# Improvement backlog

| ID | Evidence | Impact | Proposed change | Batch | Status |
|---|---|---|---|---|---|
| R0-01 | Single-sample `features` returned NaN | Correctness | Direct finite short-sample FFT and no empty-vector statistics | R0 | done |
| R0-02 | Fractional and bool sample rates accepted | API safety | Reject bool, nonfinite and nonintegral rates | R0 | done |
| R0-03 | Steady tone at sample zero became an onset | Timing accuracy | v0.21 boundary uncertainty and explicit pre-roll contract | R0 | done |
| R0-04 | Neural stems receive native residual | Separation integrity | Append residual as explicit unassigned stem | R0 | done |
| R0-05 | Plan did not consume render coverage | Editor safety | Render-specific gate blocks missing/inconsistent coverage | R0 | done |
| R0-06 | Legacy MCP bridge could use raw paths | Scope security | Require `--root` and resolve paths through `Scope` | R0 | done |
| R0-07 | `spectral_attacks_v21` accepted caller-asserted boundary metadata; centered windows can straddle clips | Timing/evidence integrity | Require contiguous same-stream PCM pre-roll for context; return edge-censored intervals instead of confirmed events | R0 | done |
| R0-08 | Integrated/polyphony reports included additive neural residual as a source stem | Evidence integrity | Report residual separately and exclude it from source-candidate and stem-event lists | R0 | done |
| R0-09 | RMS startup novelty was included in threshold statistics and its global-peak floor hid weaker later events | Onset sensitivity | Exclude artificial first novelty; use robust and locally level-aware peak thresholds; add quiet-after-loud regression | R0 | done |
| R0-10 | Any nonempty pre-roll marked centered spectral windows as fully observed, even when shorter than half the longest window | Boundary timing accuracy | Require sufficient real context and censor candidates within the unobserved support interval | R0 | done |
| R1-01 | v0.37 adds one-hop support beyond the centered window and reduces default context to the smallest tested safe size; global mode matches direct synthetic fixtures, but default fixed-block mode remains seam-local and real-audio quality is unvalidated | Long-media support and resource safety | Validate on independently assessed audio, solve seam ownership for incremental mode, migrate downstream stages, and measure full-review quality/latency/memory before raising 20-second cap | R1 | in_progress |
| R1-04 | NumPy chunk arrays owned their storage, allowing callers to re-enable writes after flag clearing | PCM contract integrity | Back sample views with immutable bytes and test write-flag escalation and source aliasing | R1 | done |
| R1-05 | SciPy memory mapping rejects packed 24-bit WAV; fallback loaded the complete file | Bounded memory | Stream supported integer PCM widths with stdlib WAV reader; fail explicitly for unsupported encodings instead of unbounded fallback | R1 | done |
| R1-06 | Packet PTS checks accepted repeated sub-tolerance gaps whose cumulative offset exceeded tolerance | AV timing safety | Track cumulative signed packet-boundary offset and fail closed once accumulated deviation exceeds tolerance | R1/R6 | done |
| R1-07 | Chunked STFT frame grids were anchored to each pre-roll buffer's local zero | Cross-chunk timing | Align chunk frames to global sample multiples and expose origin/hop metadata; still require seam-equivalence work | R1 | done |
| R1-02 | v0.38 exposes bounded packet PTS, decoded sample counts and skip/discard side data separately, but cannot associate packets with output samples or correct codec delay | AV timing and missing-audio correctness | Add a timestamp-preserving decoder path with explicit priming/padding semantics; validate discontinuities without claiming acoustic continuity | R1/R6 | in_progress |
| R1-03 | `decode_media` compatibility adapter still joins the whole clip and downstream review expects arrays | Long-media support | Migrate event/representation stages to chunk-aware operation with global grid, bounded memory and seam-equivalence tests | R1/R2 | open |
| R2-01 | Empty geometric filter bands and 16 kHz assumptions | Spectral accuracy/performance | Versioned native/full-band frame bank and exact filterbank | R2 | open |
| R2-02 | Transform cache has a hard retained-buffer budget; graph reports unique retained NumPy backing allocations (v0.31), but temporary/native/opaque memory is unaccounted and stage values are not reclaimed | Resource correctness | Add safe last-consumer release or a review-wide budget with peak live-set accounting; cover native/opaque memory limits without double-counting shared buffers | R2 | in_progress |
| R3-01 | Dense anchor and reference boundary behavior | Timing correctness | Uncertainty-aware fitting and boundary-aware pursuit | R3 | open |
| R4-01 | Loudness/perceptual domains have no standards oracle | Perceptual accuracy | BS.1770/EBU conformance and domain-qualified proxies | R4 | open |
| R5-01 | Capture lacks native device position/QPC/gaps | Streaming accuracy | WASAPI native adapter and gap-aware clock segments | R5 | open |
| R7-01 | Torch/Neural suite unavailable | Validation | Forward-only contract run in environment with compatible CPU wheel | R7 | blocked_dependency |
| R8-01 | No Windows target measurement | Performance | Ryzen 5500U cold/warm end-to-end profile | R8 | blocked_hardware |
| R9-01 | No Windows deployment or real CapCut smoke | Tool completion | Windows package, Job Object, disposable editor verification | R9 | blocked_hardware |
