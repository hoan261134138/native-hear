# Improvement backlog

| ID | Evidence | Impact | Proposed change | Batch | Status |
|---|---|---|---|---|---|
| R0-01 | Single-sample `features` returned NaN | Correctness | Direct finite short-sample FFT and no empty-vector statistics | R0 | done |
| R0-02 | Fractional and bool sample rates accepted | API safety | Reject bool, nonfinite and nonintegral rates | R0 | done |
| R0-03 | Steady tone at sample zero became an onset | Timing accuracy | v0.21 boundary uncertainty and explicit pre-roll contract | R0 | done |
| R0-04 | Neural stems receive native residual | Separation integrity | Append residual as explicit unassigned stem | R0 | done |
| R0-05 | Plan did not consume render coverage | Editor safety | Render-specific gate blocks missing/inconsistent coverage | R0 | done |
| R0-06 | Legacy MCP bridge could use raw paths | Scope security | Require `--root` and resolve paths through `Scope` | R0 | done |
| R1-01 | 20-second decode/review ceiling | Long-media support | Chunked immutable PCM, PTS, coverage and rational sample mapping | R1 | open |
| R2-01 | Empty geometric filter bands and 16 kHz assumptions | Spectral accuracy/performance | Versioned native/full-band frame bank and exact filterbank | R2 | open |
| R2-02 | Graph cache budget excludes graph-retained arrays | Resource correctness | DAG-wide owned-buffer/working-set accounting | R2 | open |
| R3-01 | Dense anchor and reference boundary behavior | Timing correctness | Uncertainty-aware fitting and boundary-aware pursuit | R3 | open |
| R4-01 | Loudness/perceptual domains have no standards oracle | Perceptual accuracy | BS.1770/EBU conformance and domain-qualified proxies | R4 | open |
| R5-01 | Capture lacks native device position/QPC/gaps | Streaming accuracy | WASAPI native adapter and gap-aware clock segments | R5 | open |
| R7-01 | Torch/Neural suite unavailable | Validation | Forward-only contract run in environment with compatible CPU wheel | R7 | blocked_dependency |
| R8-01 | No Windows target measurement | Performance | Ryzen 5500U cold/warm end-to-end profile | R8 | blocked_hardware |
| R9-01 | No Windows deployment or real CapCut smoke | Tool completion | Windows package, Job Object, disposable editor verification | R9 | blocked_hardware |
