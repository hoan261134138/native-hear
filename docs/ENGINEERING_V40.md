# NativeEar v0.40 development — acoustic evidence, retrieval and CPU paths

This is an unreleased source-tree checkpoint. The latest packaged source archive remains v0.39.

## Baseline and scope

- Repository root: `/tmp/native-hear` (Linux workspace; no Windows repository path is available).
- Baseline commit: `1b6b38fd85016ebaa92d1e4cd96e04522ca52991`; existing uncommitted v0.40 development work was preserved.
- Development branch: `copilot/nativeear-v040-pcm-reuse`.
- No commit, push, merge, or release was created.
- The requested supplemental handoffs were not found in the repository or available upload/worktree paths: `nativeear_research_handoff.json`, `nativeear_handoff_addendum_2.json`, `NativeEar_Architecture_Audit_Handoff (1).md`, `NativeEar-NEXT-AGENT-HANDOFF-UPDATED.md`, `NativeEar-Complete-Agent-Handoff-Updated.zip`, `NativeEar-COMPRESSION-AND-COMMERCIAL-ADDENDUM.md`, and `MASTER_ENGINEERING_HANDOFF.md`. The provided `NativeEar_v0.40_Principal_Engin.txt` was read in full.

## Problem and alternatives

`iter_float32_pcm` creates NumPy views over immutable `bytes`. `PCMChunk.__post_init__` then used `tobytes()` unconditionally, retaining an unnecessary second buffer while the iterator was paused at each yielded chunk. Separately, `mono_base` averaged one-channel input and ran identity resampling for mono 16 kHz PCM, even though neither operation changes its samples. The multi-resolution attack detector also interpolated each novelty track onto the first track's frame grid even when the time arrays were identical. Finally, the magnitude-only detector did not expose a distinct measurement of complex phase trajectory changes, which can complement magnitude novelty for transients.

Three ownership strategies were considered:

1. **Always copy to immutable bytes (previous behavior):** simple and safe for arbitrary arrays, but duplicates data already backed by immutable storage.
2. **Reuse only C-contiguous arrays whose entire base chain is read-only and ends in `bytes` (selected):** zero-copy for the FFmpeg iterator's existing bytes-backed chunks; preserve copying for all other inputs.
3. **Trust NumPy's `writeable=False` flag or any read-only view:** rejected because a view over a `bytearray`, writable owner, or non-contiguous layout may still be mutable or unsuitable for the existing packed representation.

For the mono frontend, the selected optimization bypasses only the single-channel mean and 1:1 resampling operations. Other channel layouts and sample rates keep the prior path. Regression coverage compares exact output to the former operations and checks that result storage remains immutable.

For spectral-track normalization, the selected optimization checks both time-array shape and exact values. If a track grid is identical to the first, the normalized values are used directly; otherwise, the original linear interpolation remains. This preserves the existing low-rate behavior where STFT hop sizes can differ.

For new acoustic evidence, alternatives were (1) leave magnitude-only processing unchanged, (2) replace magnitude candidate decisions with a phase-aware detector, or (3) add phase-aware evidence as an opt-in sidecar. The sidecar was selected: phase cues can be informative, but thresholds and onset claims are not independently validated on real annotated audio. It therefore exposes measured values without changing existing candidates or claiming contacts.

For the separate same-decode timing bottleneck, the three investigated choices were retaining FFprobe `-show_frames` as the exact reference, adding FFmpeg `ashowinfo` to PCM decode, or adopting PyAV's direct frame interface. The latter two were not selected: `ashowinfo` checksums every sample plane and its text lacks the filter-link time base; PyAV adds a native FFmpeg packaging and licensing surface. The timing implementation and its contract remain unchanged.

## Implementation and quality

`pcm_v21.py` now walks ndarray and memoryview backing chains. Reuse requires every ndarray/view to remain read-only, the terminal owner to be immutable `bytes`, and the input to be C-contiguous. Otherwise the previous `tobytes()` + `frombuffer()` defensive copy remains. Input samples are still checked for finite real values and are never downcast or normalized.

Regression coverage verifies direct reuse and non-escalatable writes for bytes/memoryview inputs; an array view over a mutable `bytearray` is copied even while its flag is read-only; non-contiguous arrays are copied into C order; and mutation of the original mutable input cannot change the chunk.

No DSP output, sample timebase, coverage, channel order, or public API changed. The full-quality behavior is the previous copy path for every buffer that is not proven safe to reuse. The mono shortcut is exact for its selected input and does not change processing for other rates or channel counts.

`complex_onset_evidence` predicts each complex STFT bin from the previous phase advance and measures the residual only when magnitude does not decrease. It preserves one feature series per native channel and adds three coarse low/mid/high frequency summaries. Frames whose STFT support reaches zero padding are marked invalid. The API is available directly and through `spectral_attacks(..., include_complex_evidence=True)`; integrated review can opt in with `include_complex_evidence=True`. It does not alter magnitude novelty/candidate arrays, downmix or resample the source, classify semantic events, or verify physical contact.

## Files changed

- `pcm_v21.py`
- `mono_v19.py`
- `advanced.py`
- `integrated_v14.py`
- `tests/test_r0_safety.py`
- `tests/test_v19_no_training.py`
- `benchmarks/pcm_chunk_copy_v40.py`
- `benchmarks/pcm_chunk_copy_v40.json`
- `benchmarks/mono_base_v40.py`
- `benchmarks/mono_base_v40.json`
- `benchmarks/spectral_normalize_v40.py`
- `benchmarks/spectral_normalize_v40.json`
- `benchmarks/complex_onset_v40.py`
- `benchmarks/complex_onset_v40.json`
- `acoustic_similarity_v40.py`
- `tests/test_acoustic_similarity_v40.py`
- `benchmarks/acoustic_similarity_v40.py`
- `benchmarks/acoustic_similarity_v40.json`
- `README.md`
- `PROGRESS.md`
- `IMPROVEMENT_BACKLOG.md`
- `UPSTREAM_SOURCES.md`
- `docs/MASTER_ROADMAP.md`
- `docs/ENGINEERING_V40.md`

## Verification

- Focused acoustic similarity and retrieval integration: **20 passed**.
- Required `.venv/bin/python verify_no_training.py --base-only`: **174 passed, 4 skipped**. The skips are FFmpeg-dependent tests; FFmpeg is unavailable in this environment.
- No unrestricted discovery or training-capable test was run. No fitting, calibration, optimizer update, data/weight download, or external API call occurred.

## Performance benchmark

`benchmarks/pcm_chunk_copy_v40.py` compares the old `tobytes()` path with the new reuse path in seven fresh worker processes per mode. Each worker retains 256 distinct stereo `<f4` arrays of 8,192 frames (65,536 bytes per chunk; 16,777,216 bytes total input). It reports 1,792 constructor observations per mode and reads process RSS from `/proc/self/status`; it does not use `tracemalloc`.

Environment: Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, Linux 6.12.115, Intel Xeon Platinum 8573C.

| Metric | Old copy path | Immutable reuse | Change |
|---|---:|---:|---:|
| Constructor p50 | 0.0402425 ms | 0.011334 ms | 3.55x faster |
| Constructor p95 | 0.046813 ms | 0.013807 ms | 3.39x faster |
| CPU time, 256 chunks (median) | 0.02103 s | 0.00701 s | 3.00x faster |
| RSS increment (median) | 16,969,728 B | 131,072 B | 16,838,656 B lower |

This is a focused retained-chunk ownership benchmark on a server CPU, not an end-to-end audio-review measurement, peak-RSS guarantee, Windows result, or Ryzen 5500U result. The sample values are synthetic repeated constants; quality equivalence is exact because no sample computation or representation changed, and the tests compare exact arrays.

## Mono 16 kHz frontend benchmark

`benchmarks/mono_base_v40.py` compares the former `mean + resample_poly(1,1)` sequence with the new mono 16 kHz path. Each of seven fresh worker processes per mode runs 32 calls on synthetic 20-second, mono float64 input. Outputs are compared exactly in every process. It reports per-call p50/p95, CPU time, and process RSS high-water increment measured from `/proc/self/status`; the full result is recorded in `benchmarks/mono_base_v40.json`.

Environment: Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, Linux 6.12.115, Intel Xeon Platinum 8573C.

| Metric | Former path | Mono 16 kHz shortcut | Change |
|---|---:|---:|---:|
| Call p50 | 2.018434 ms | 0.594193 ms | 3.40x faster |
| Call p95 | 3.533883 ms | 1.579570 ms | 2.24x faster |
| CPU time, 32 calls (median) | 0.071288 s | 0.022521 s | 3.17x faster |
| Process RSS high-water increment (median) | 10,227,712 B | 5,103,616 B | 5,124,096 B lower |

This synthetic microbenchmark compares one isolated frontend path; its high-water metric is process-wide and is not an end-to-end memory guarantee. It is not a Windows or Ryzen 5 5500U result.

## Spectral track normalization benchmark

`benchmarks/spectral_normalize_v40.py` compares the original always-interpolate implementation against the exact-grid shortcut. Each of seven fresh worker processes per mode normalizes three identical 12,000-frame grids for 128 iterations; outputs are compared exactly in each process.

Environment: Python 3.12.3, NumPy 2.5.5, Linux 6.12.115, Intel Xeon Platinum 8370C.

| Metric | Always interpolate | Exact-grid shortcut | Change |
|---|---:|---:|---:|
| Normalization p50 | 0.259737 ms | 0.093334 ms | 2.78x faster |
| Normalization p95 | 0.324889 ms | 0.127482 ms | 2.55x faster |
| CPU time, 128 calls (median) | 0.034486 s | 0.012696 s | 2.72x faster |

This benchmark isolates normalization of already-computed synthetic tracks and does not imply a similar end-to-end detector speedup. It is not a Windows or Ryzen measurement. Mismatched grids continue to use interpolation and are covered by exact-output regression tests.

## Optional complex-phase acoustic evidence

The `complex_onset_v40.py` benchmark compares the standard magnitude-only attack path with the same path plus optional phase evidence. Seven fresh worker processes per mode each perform five complete analyses of synthetic 3-second, 48 kHz, anti-phase stereo audio containing a 220 Hz tone and three weak 5 ms transients at 0.5, 1.5 and 2.5 seconds. The candidate-time, novelty and time-grid outputs were byte-for-byte identical between modes. The feature is an opt-in measurement, not an accuracy-enhancing replacement detector.

Environment: Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, Linux 6.12.115, Intel Xeon Platinum 8370C.

| Metric | Magnitude baseline | With phase evidence | Difference |
|---|---:|---:|---:|
| Analysis p50 | 112.998 ms | 157.885 ms | 1.40x slower |
| Analysis p95 | 124.296 ms | 171.843 ms | +47.547 ms |
| CPU per five calls (median) | 0.584 s | 0.808 s | +0.223 s |
| RTF on 3-second fixture | 26.55x | 19.00x | still faster than real time on this Xeon |
| RSS high-water increment (median) | 138,907,648 B | 112,422,912 B | -26,484,736 B observed |

The benchmark now schedules the largest 80 ms magnitude STFT before the 32 ms STFT reused for phase evidence, so the 32 ms spectrum does not remain live alongside the larger transform. Process RSS high-water increments still depend on allocator/process history; the lower observed increment is not a guaranteed or isolated stage-memory reduction. The optional feature materially increases CPU cost and remains disabled by default. On the synthetic fixture, each weak event's phase-evidence maximum was about 36.1x the largest valid quiet-frame value. A focused 16/48 kHz regression also checks a weak transient against a steady tone, anti-phase channel parity, support censoring and unchanged base candidates. These are synthetic cues only; there are no independently annotated real-audio precision/recall, offset, or contact-verification claims.

## Reference-based temporal acoustic similarity

`acoustic_similarity_v40.py` adds a deterministic descriptor to `retrieve_similar_audio`; no weights, fitting, or new dependency are used. It computes a 32-band log-frequency STFT power view at the comparison sample rate while pooling channel power rather than downmixing waveforms. The descriptor separates (1) a centered log spectral profile, invariant to uniform gain, (2) per-band median/MAD-normalized temporal changes, resampled to a fixed event-duration coordinate, and (3) an optional stereo interchannel band-energy balance. The original v0.40 score used a weighted mean of mapped cosine similarities (0.7 fixed temporal, 0.3 spectral, plus 0.1 stereo when available, renormalized); the v0.41 follow-on below adds locally aligned temporal evidence. All scores are uncalibrated resemblance measurements. Global duration normalization tolerates uniform speed changes; neither version provides pitch invariance.

The retrieval adapter retains the prior `distance` and spectral/auditory component fields for compatibility. It maps the mean prior distance through `1 - exp(-d)`, combines that equally with `1 - temporal_similarity` as a new `combined_distance`, and sorts by the combined value. It decodes each reference under the existing five-second limit; if sample rates differ, the pair is resampled to the lower of the two source rates and both source rates plus the comparison rate are reported. The whole `review_audio` reference matcher and timing decisions are unchanged.

`benchmarks/acoustic_similarity_v40.py` uses eight synthetic eight-pulse event-order patterns, each with the same two pulses in four frequency families, and eight references. It applies four transformations per target: gain, high-pass plus 1.2x playback-speed change, low-pass, and a short synthetic echo plus additive noise. The baseline uses `acoustic_v7.describe` and `auditory_v9.describe`; its global-descriptor ranking scored **28/32 (87.5%)** top-1, versus **32/32 (100%)** for the combined temporal ranking. The eight-reference comparison helper measured **13.9 ms p50 / 14.7 ms p95** on the latest run. This ranking-helper measurement is not a measurement of full retrieval latency or isolated peak memory. This is a small constructed task, not independent real-SFX data, event precision/recall, a general reverb/noise guarantee, or target-hardware evidence.

Focused regression cases check same-source preference over a reordered-pattern decoy after gain/EQ/speed transformation, gain invariance, high-band distinction at 48 kHz, anti-phase stereo without cancellation, bounds, and scoped retrieval across 16/24 kHz sources. The v0.40 retrieval output remains a ranking of supplied references, never a semantic class or confidence estimate.

## v0.41 follow-on: constrained local temporal alignment

The signature retains its 33-by-96 temporal matrix in addition to the v0.40 flattened fixed-alignment vector. For frame vectors \(a_i,b_j\), frame dissimilarity is \(c(i,j)=1-(1+\operatorname{clip}(\cos(a_i,b_j),-1,1))/2\), with explicit equal-silence cost 0 and one-silent cost 1. Dynamic programming finds a monotone end-to-end path through this cost matrix, constrained to \(|i-j|\le12\); horizontal and vertical steps add 0.02 to the accumulated cost. The returned local score is `clip(1 - path_cost / path_length, 0, 1)`. It complements, rather than replaces, fixed temporal matching.

The fusion weights are 0.35 fixed temporal similarity, 0.35 locally aligned temporal similarity, and 0.30 spectral-profile similarity; optional stereo balance adds weight 0.10 before renormalization. If temporal evidence is absent, its components are omitted and remaining available components are renormalized. A silent query with no usable component therefore has no similarity and abstains. The local path can absorb bounded internal timing changes while retaining event order; the fixed score limits excessive path flexibility. It does not claim invariance to arbitrary time warps, identify a physical source, or infer semantic class.

This is an application of established constrained dynamic time warping, not a novelty claim; see Sakoe and Chiba (1978), DOI 10.1109/TASSP.1978.1163055, and `UPSTREAM_SOURCES.md`. With \(F=96\) frames and \(D=33\) channels, local cosine costs require \(O(F^2D)\) work per reference; the band-constrained dynamic program uses \(O(FW)\) states for \(W=12\) (and the current implementation stores the small \(F\)-by-\(F\) cost/accumulation matrices).

`benchmarks/acoustic_similarity_warp_v41.py` creates 12 independent random 10-event orders over four frequency families, then makes three piecewise-monotone timing warps per target and adds a fixed synthetic echo plus seeded noise. Across 36 queries and 12 references, the prior fixed temporal + spectral fusion ranked 23/36 (63.9%) top-1; the fixed + constrained-local + spectral fusion ranked 33/36 (91.7%). The mean top-1 margin was 0.0228 fixed versus 0.0266 fused. The comparison stage took 48.7 ms median / 88.2 ms p95 per query across 12 references on the measured Linux host; decode and signature extraction are excluded. This is a deliberately controlled synthetic ablation, not a held-out real-SFX result, broad transformation guarantee, calibrated confidence or Windows/Ryzen measurement.

## External research and licensing

Exact source revisions, observed licenses, relevant implementation details, and adoption decisions are recorded in `UPSTREAM_SOURCES.md`. No external source code, binary, or dependency was added. NumPy and SciPy were installed only from the repository's existing `requirements.txt` into a local virtual environment after the baseline test command failed because they were missing.

## Remaining gates

- R1-02: same-decode frame timestamp association, validated timebase, codec priming/padding semantics, and Windows/codec matrix.
- R1-01/R1-03: seam-equivalent streaming and chunk-aware integrated review with bounded memory.
- R2-02: live-set and native/temporary memory accounting.
- R8/R9: actual Ryzen 5 5500U measurements, Windows deployment, and disposable CapCut verification.
- Independent real-audio acoustic quality and synchronization evidence remain necessary; this buffer change does not improve or claim acoustic recognition accuracy.
