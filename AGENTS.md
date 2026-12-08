# NativeEar engineering guardrails

- Keep all audio analysis local and offline by default. Never train, fit, calibrate, download pretrained weights, or select datasets without explicit operator authorization.
- Preserve native rate, channels, timebase and input precision. Any derived or resampled view must identify its sample rate, channel policy, coverage and provenance.
- Keep media processing bounded. Do not remove legacy duration limits until every consumer supports chunking, cancellation, explicit coverage and bounded memory.
- WAV fallback paths must stay frame-chunked; never silently retry a whole-file read when memory mapping is unsupported.
- Distinguish decoded-sample coverage from media presentation timestamps and continuity. Unknown coverage is not silence; matching durations do not prove synchronization.
- Packet continuity gates must account for accumulated sub-tolerance timestamp offsets, not just compare adjacent packet pairs independently.
- Boundary-aware onset context must be actual contiguous same-stream PCM chunks; caller-asserted padding, pre-roll duration or boundary labels are not evidence. Events whose support crosses a clip edge remain censored candidates.
- A chunk ending near an event may use only contiguous same-stream PCMChunk post-roll to observe right-side support; local thresholding is still not seam-equivalence.
- A centered detector may call pre-roll complete only when it covers at least half the longest analysis window; detections within any uncovered support stay censored.
- Chunk-based spectral frame times must map to a global sample-grid origin; local chunk origins can create split-dependent timing shifts.
- `PCMChunk.samples` must be immutable at the backing-buffer level, not only have NumPy's writeable flag cleared.
- Transform-cache byte budgets include retained immutable PCM backing storage plus copied outputs; this is not a DAG-wide or working-set memory cap.
- Onset thresholds must not let a loud event erase weak following events or let startup padding create a time-zero onset; test both against steady-tone and quiet-after-loud fixtures.
- Keep additive separation residual separate from source candidates; reconstruction quality does not prove semantic isolation.
- Treat deterministic DSP outputs as measurements/candidates and untrained neural outputs as untrained. Do not claim semantic accuracy, calibrated confidence, source counts or perceptual compliance without suitable validation.
- Preserve existing user projects. CapCut tests use new disposable projects and never alter originals.
- Add non-training tests to `verify_no_training.py` explicitly. Never run unrestricted discovery or historical training scripts during code-only work.
- Keep releases cumulative and source-only. Exclude audio, model weights, caches, secrets and unnecessary generated files; verify ZIP integrity and SHA-256.
