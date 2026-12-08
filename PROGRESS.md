# NativeEar v0.40 development progress (unreleased)

## NE-BRAIN v1.1 development branch — source-only engineering slice

- Current local branch: `copilot/ne-brain-v1.1`, based on `c08065ce4102a4ffe41c322538228d4fa27112a0`; no commit or remote push. The v0.40/v0.41 work below is preserved.
- Added `prcs_v11.py`: bounded native-rate 8/24/64 ms complex STFT, ERB energy, mathematically signed time/frequency reassignment, complex phase residual, per-frame boundary support, electrical interchannel evidence, and a 705-channel same-grid packing adapter. The report summary is exposed opt-in via `review_integrated(..., include_prcs_evidence=True)` and the corresponding MCP argument; default output and analysis are unchanged. Synthetic tests validate impulse timing, a 1013.3 Hz off-bin sinusoid, silence, antiphase stereo, and JSON-safe compact summary. It is not a semantic classifier.
- Added `ne_brain_v11.py`: configurable untrained dual-rate/slot-graph source, optional raw-waveform branch, causal/offline contracts, predictive/masked/anti-collapse/contrastive/relational objective definitions, uncertainty, corrected `{1,2,4,6}` router, and latent residual recomputation. No learned capability is claimed.
- Added `experience_memory_v11.py`, `rhythm_v12.py`, `cpules_v11.py`, and `learning_contracts_v11.py`: verified-prototype-only reversible per-user memory with actual serialized-size accounting; norm-preserving Hadamard transform (not a QJL estimator); exact von Mises product fusion and explicitly approximate moment-matched process propagation; a constrained deterministic editing dry-run solver; and fail-closed rights/teacher/learning contracts.
- `graph_v19.py` now has opt-in `Graph.run()` last-consumer release. Existing `get()` behavior is retained; root and explicitly retained outputs survive. This releases Python references but is not a process/native-memory cap.
- One-second two-channel frontend smoke on the available Linux host: 0.71 s at 16 kHz, 1.21 s at 48 kHz, 1.80 s at 96 kHz. This is below real-time at the higher rates and not a target Ryzen measurement; optimize only after preserving numerical quality.
- Optional CPU PyTorch forward validation was attempted through the existing `setup.ps1` CPU-wheel index but failed because the package host could not resolve. No alternate source was used. No training, fitting, optimizer steps, checkpoints/data acquisition, CapCut project access/edit, commit, or push.
- Required attachments not found: `NativeEar-ChatGPT-Session-Handoff-2026-12-08.md`, `nativeear_research_handoff.json`, `nativeear_handoff_addendum_2.json`, `capcut edits training.json`, `nativeear_capcut_specialization_data_addendum_v4.json`, `extreme_compression_master_handoff_2026(1).json`, and `START_HERE.md`. The available `NativeEar_Maximum_Intelligence_Architecture.md` was reviewed. Full scope and limitations: `docs/NE_BRAIN_V11_AUDIT.md`.
- Focused tests: 31 passed, 1 skipped because optional PyTorch is unavailable. Cumulative `.venv/bin/python verify_no_training.py --base-only`: 197 passed, 5 skipped (four FFmpeg-dependent plus one PyTorch-only causal test).

## v0.40 verified source-only batch

- `PCMChunk` now reuses a C-contiguous ndarray only when its full backing chain is read-only and ultimately owned by immutable `bytes`. Mutable, non-contiguous, and ambiguous inputs retain the original independent byte-backed copy. No PCM values, dtype, sample coordinates, coverage, or API behavior changed.
- `mono_base` now skips the no-op averaging and 1:1 resampling operations for mono 16 kHz input. A regression compares samples exactly to the former path, verifies `resample_poly` is bypassed, and checks that result samples remain immutable. Other rates and multichannel logic are unchanged.
- `_normalize_spectral_tracks` now avoids `np.interp` only when a track's frame-time array exactly matches the first track's shape and values. Differing grids still use the prior interpolation path. Regression coverage compares exact normalized output for mixed matching/mismatched grids and verifies only the required interpolation occurs.
- Added opt-in complex-STFT onset evidence to `spectral_attacks` and `integrated_v14.review(include_complex_evidence=True)`. It preserves native sample rate and channel separation, returns per-frame residuals plus low/mid/high frequency summaries, and marks frames without fully observed signal support. Evidence is not thresholded into events and does not change magnitude-detector candidates, timing, or ordinary report cost. Synthetic tests cover weak transients under a tone, anti-phase stereo, 16/48 kHz, silence/short clips, boundary validity and integrated JSON serialization.
- `retrieve_similar_audio` now combines its original spectral/auditory global descriptors with `acoustic_similarity_v40.py`: 32 logarithmic-frequency band trajectories, per-band robust temporal normalization, duration-normalized sequence comparison, gain-normalized timbre, and optional stereo-balance similarity. Candidate outputs expose component scores and retain the prior descriptor distance. Comparisons are reference resemblance only, not event labels or calibrated confidence; mixed sample-rate references are compared at the lower source rate and report that rate.
- The standalone synthetic ablation uses eight event-order families (distinct from the unit-test fixtures), eight candidate references, and gain, high-pass plus 1.2x speed, low-pass, and reverb-plus-noise variants. Combined ranking returned the correct reference **32/32**, versus **28/32** for the prior spectral/auditory descriptor ranking, on these controlled fixtures. The eight-reference comparison helper measured **13.9 ms median / 14.7 ms p95** per query on the latest Linux run; this is not full retrieval latency. This small, constructed result is not real-SFX precision/recall, a broad noise/reverb claim, or target-hardware performance. See `benchmarks/acoustic_similarity_v40.py` and its JSON.
- Inspected Kymatio's pinned BSD-3-Clause scattering implementation and Panako-family source/distribution terms; neither was integrated. Kymatio adds dependencies and does not directly solve this task's reference event ranking; Panako is AGPL-3.0 and the inspected deployment adds service/runtime complexity incompatible with NativeEar's proprietary/offline scope. Provenance and exact revisions are in `UPSTREAM_SOURCES.md`.
- Focused acoustic similarity plus retrieval integration: **20 passed**. Required `.venv/bin/python verify_no_training.py --base-only`: **174 passed, 4 skipped** (FFmpeg unavailable). Real-audio event precision/recall and boundary quality remain unmeasured.
- Earlier focused milestone: `test_r0_safety` had 33 passing cases and the base-only suite had 165 passes / 4 FFmpeg-dependent skips before the phase-evidence regressions were completed.
- Seven independent Linux processes, each retaining 256 stereo float32 chunks of 8,192 frames: constructor p50/p95 improved from 0.0402425/0.046813 ms to 0.011334/0.013807 ms (3.55x median); median CPU time per 256 chunks fell from 0.02103 s to 0.00701 s. Current RSS increment fell from 16,969,728 bytes to 131,072 bytes, a 16,838,656-byte reduction, versus 16,777,216 bytes of redundant copies expected. Measurements use `/proc/self/status` on an Intel Xeon Platinum 8573C / Linux host, not peak process memory or the Ryzen 5 5500U target. See `benchmarks/pcm_chunk_copy_v40.py` and its JSON result.
- Seven fresh Linux processes per mode, each running 32 calls on synthetic 20 s mono float64 at 16 kHz: exact outputs matched the former implementation. Median call time fell from 2.018434 to 0.594193 ms (3.40x); p95 from 3.533883 to 1.579570 ms; median CPU time per 32 calls from 0.071288 to 0.022521 s. Process RSS high-water increment fell from 10,227,712 to 5,103,616 bytes (5,124,096 bytes lower). This synthetic Linux benchmark is not an end-to-end or Ryzen result. See `benchmarks/mono_base_v40.py` and its JSON result.
- Seven fresh Linux processes per mode normalized three 12,000-frame tracks per call for 128 iterations: exact outputs matched. Median stage latency fell from 0.259737 to 0.093334 ms (2.78x); p95 from 0.324889 to 0.127482 ms; median CPU time per process fell from 0.034486 to 0.012696 s. This isolates normalization on identical synthetic grids, not full-detector speed or target hardware. See `benchmarks/spectral_normalize_v40.py` and its JSON result.
- Phase-analysis lifetime was tightened by scheduling the largest 80 ms STFT before the 32 ms spectrum reused by the optional feature; the spectrum no longer remains live alongside the larger transform. In seven fresh processes per mode (five analyses each) on synthetic 3 s, 48 kHz anti-phase stereo, the feature preserved candidate times, novelty and grids exactly. Baseline p50/p95 were 112.998/124.296 ms; phase-enabled 157.885/171.843 ms (1.40x baseline latency). Median process CPU per five calls rose from 0.584 to 0.808 s. RSS high-water increments were 138,907,648 B baseline and 112,422,912 B phase-enabled; this process-level measurement varies with allocator/lifetime and is not an isolated or guaranteed memory reduction. All three injected weak transients at 0.5/1.5/2.5 s were magnitude-detector candidates; phase-event peaks were 36.1x the quiet-frame peak in this synthetic fixture. Linux Xeon-only, not target hardware or general acoustic quality. See `benchmarks/complex_onset_v40.py` and its JSON result.
- Research inspected FFmpeg `ashowinfo` and PyAV source as candidate same-decode paths; neither was integrated because of checksum/log timestamp ambiguity and bundled native-library licensing/packaging scope, respectively. Details and exact source revisions are in `UPSTREAM_SOURCES.md`.
- R1-02 timestamp decoding, R1-01 streaming seam quality, full-pipeline memory, Windows/Ryzen profiling, real-audio quality, and CapCut verification remain open. No model/data downloads, training, calibration, CapCut project access, release archive, or GitHub push.

## v0.41 follow-on — constrained local-tempo reference matching

- Extended the v0.40 temporal signature with a band-limited monotone DTW comparison, using normalized per-frame cosine evidence, a ±12-frame path band over 96 normalized frames, and a penalty for horizontal/vertical path steps. The fixed-alignment score remains in the fusion; local alignment is additional evidence, not an unconstrained matcher. This applies established DTW, not a novelty claim.
- On 12 independently generated 10-event patterns with four frequency families, each queried under three deterministic piecewise timing warps plus synthetic echo and noise (36 queries, 12 references each), fixed-alignment ranking selected the correct pattern **23/36 (63.9%)**; fused constrained alignment selected **33/36 (91.7%)**. This constructed result is not real-SFX accuracy, open-set recognition, or semantic evidence.
- The comparison stage took **48.7 ms median / 88.2 ms p95 per query across 12 references** on this Linux host. It excludes media decode/signature extraction and is not a Windows/Ryzen measurement.
- Focused tests cover local-warp discrimination, existing gain/EQ/global-speed and stereo cases, silence abstention, and scoped retrieval. Details and repeatable source are in `benchmarks/acoustic_similarity_warp_v41.py` and its JSON.
- No weights, datasets, fitting, training, optimizer updates, cloud services, or CapCut projects were used. Real reference evaluation and target-hardware profiling remain gates.

# NativeEar v0.39 progress

## v0.39 verified batch

- Extended `inspect_audio_timing` with decoded-frame timestamp-to-PCM sample-range association. It returns `unknown` unless frame timestamps, time base and positive per-frame sample counts are available and the sum of those counts exactly matches separately observed FFmpeg PCM output. It detects timestamp gaps, overlaps and cumulative drift while keeping the source-packet mapping, codec-delay correction and gap-free claims unknown/false.
- Generated local WAV, AAC, MP3 and FLAC fixtures all had decoded-frame sample totals matching FFmpeg PCM output; AAC retained the observed 1,024-sample skip side data without applying it. These are synthetic fixtures on this FFmpeg build, not general codec/version validation or evidence of acoustic continuity.
- Focused render/timing suite: 12 passed. Cumulative platform-independent allowlist: 162 passed, 0 skipped.
- Consolidating stream, packet and frame metadata into one bounded FFprobe request reduced seven-run Linux timing for a generated 2 s, 16 kHz mono AAC sine file to p50 131.293 ms and p95 (nearest-rank, maximum of seven) 140.825 ms; median Python-traced peak was 1,120,430 bytes. The v0.38 comparison was 170.802/208.997 ms and 1,106,884 bytes. A 60 s AAC combined metadata response was 239,523 bytes, below the existing 1 MiB subprocess-output cap. This does not remove FFprobe's frame decode separate from FFmpeg's PCM decode; traced memory excludes process/native allocations and timings are not Windows/Ryzen measurements.
- This partially advances R1-02. Reliable packet-to-output association, priming/padding correction, explicit decoded-sample gap spans, Windows/Ryzen measurements and real-media quality checks remain open. No training, data downloads, semantic-hearing claims or CapCut edits.

# NativeEar v0.38 progress

## v0.38 verified batch

- Added the read-only local `inspect_audio_timing` MCP tool. It streams decoded PCM to count sample indexes, inspects FFprobe packet PTS and skip/discard metadata, and reports those domains separately. It never claims packet-to-sample mapping, gap-free audio or timeline alignment; codec delay side data is reported but not applied.
- A generated 1 s, 16 kHz AAC fixture exposed why this distinction matters: FFprobe reported 1,024 skip samples, while FFmpeg emitted 16,384 decoded frames (1.024 s) for a nominal 16,000-sample stream. The inspector reports the 24 ms duration difference and leaves source PTS-to-sample mapping unknown. A WAV with no explicit stream start time correctly returns unknown packet coverage rather than assuming zero.
- Added fail-closed tests for incomplete skip-sample side data, packet timing, decoded counts, MCP response, and unchanged render coverage behavior. Focused render/timing suite: 11 passed. Cumulative base-only suite: 161 passed, 0 skipped. Full explicit allowlist: 197 tests, 10 import errors because optional Torch is unavailable, 187 remaining passed, 0 skipped.
- Seven Linux inspections of a generated 2 s, 16 kHz mono AAC file (33 packets): p50 170.802 ms, p95 208.997 ms, median Python-traced peak 1,106,884 bytes. The iterator counts PCM without retaining the whole waveform; traced memory is not process RSS or a Windows measurement.
- This partially advances R1-02. A timestamp-preserving decoder with reliable packet-to-output-frame association, priming/padding correction and explicit gap spans remains open. No codec correction, training, data downloads, semantic-hearing claims or CapCut edits.

# NativeEar v0.37 progress

## v0.37 verified batch

- Independent edge analysis found the v0.36 minimum centered-window context (40 ms) did not preserve the first owned novelty difference at an exact block seam: the previous frame itself needed another hop of waveform support. `ChunkedSpectralAttackAnalyzer` now requires half the longest window plus one hop and defaults to that minimum (45 ms at common rates), while explicit shorter context is rejected.
- A 60-case sweep across 8–96 kHz, 80 ms–1.27 s clips, arbitrary decoder partitions and non-hop-aligned origins again matched direct whole-record statistics within 1e-12; maximum novelty difference was 5.11e-15. The default-context regression compares direct reports at several rates.
- Seven runs per context on a 2-second 16 kHz mono WAV, 257-frame decoder reads, 0.5-second blocks and global statistics: reducing context from 100 ms to 45 ms changed p50/p95 from 39.801/45.140 ms to 35.430/37.718 ms, median Python-traced peak from 4,666,889 to 3,943,523 bytes, peak queued PCM from 90,664 to 77,456 bytes, and final PCM from 12,800 to 5,760 bytes. The 9,624-byte feature payload was unchanged. These are Linux/traced measurements, not process RSS or target-Windows results.
- Focused safety suite: 30 passed. Cumulative base-only suite: 158 passed, 0 skipped. Full explicit allowlist: 194 tests, 10 import errors because optional Torch is unavailable, 184 remaining passed, 0 skipped. No training or model/data downloads.
- This is a support/efficiency correction, not real-audio quality validation. Fixed-block output remains seam-local; global mode remains EOF-delayed with duration-proportional feature storage. Full integrated review and its 20-second limit are unchanged.

# NativeEar v0.36 progress

## v0.36 verified batch

- Added opt-in global whole-record statistics to `ChunkedSpectralAttackAnalyzer`: fixed blocks retain only the three low-rate raw novelty tracks, assign each frame to exactly one core interval, and normalize/classify once at EOF. The bounded PCM queue is still pruned to context; retained feature payload grows linearly with duration. A two-second 16 kHz mono run retained 9,624 feature-payload bytes and 12,800 PCM bytes at finish.
- `iter_spectral_attack_reports(..., whole_record_statistics=True)` now emits one EOF-delayed global report; its default remains incremental fixed-block reports for latency/backward compatibility. The fixed-block default still does not establish whole-record parity.
- Whole-record statistics use stream-relative sample indices, check frame ownership and continuity, and match direct `spectral_attacks_v21` within 1e-12 numeric tolerance across 60 synthetic combinations of six sample rates (8–96 kHz), ten clip lengths (80 ms–1.27 s), arbitrary decoder partitions and non-hop-aligned absolute origins. This establishes only deterministic DSP parity on those fixtures, not semantic hearing or broad real-audio accuracy.
- Focused safety suite: 29 passed. Cumulative base-only suite: 157 passed, 0 skipped. Full explicit allowlist: 193 tests, 10 import errors because Torch is unavailable, 183 remaining passed, 0 skipped. Training and model/data downloads were not performed.
- Seven Linux runs, 2-second 16 kHz mono WAV, 257-frame decoder reads, 0.5-second blocks and 100 ms context, global-statistics mode: p50 43.355 ms / p95 46.898 ms; median Python-traced peak 4,666,929 bytes; peak internally queued PCM 90,664 bytes, final PCM queue 12,800 bytes, and retained feature payload 9,624 bytes. Not process RSS or Windows-target performance.
- The 20-second integrated-review cap and full-array downstream review remain unchanged. Global mode delays its single report until EOF; streaming seam quality on real recordings, integrated event stages, Torch checks and Windows/Ryzen validation remain open.

# NativeEar v0.35 progress

## v0.35 verified batch

- Fixed a real source of chunk-dependent novelty scaling: STFT zero-padding at each pre/post context edge contributed artificial startup novelty and could dominate the per-buffer normalization maximum.
- Spectral novelty now starts with a zero first difference and excludes each window's half-support edge frames from normalization; edge frames are zeroed before scale/threshold processing. Existing boundary censoring remains explicit.
- Re-ran the prior loud-then-quiet probe: whole and 0.5-second fixed-block results now match at 0.36, 0.92 and 1.44 s (3/3); repeated-onset fixture also matches 4/4. These synthetic fixtures do not establish broad accuracy or whole-record parity.
- Focused edge, quiet-event, split-invariance and boundary-censoring tests: passed. Cumulative base-only suite: 155 passed, 0 skipped. Full explicit allowlist: 191 tests, 10 import errors because Torch is unavailable, 181 remaining passed, 0 skipped.
- Seven Linux runs, 2-second 16 kHz WAV through 257-frame decoder reads, 0.5-second blocks and 100 ms context: decode-to-report p50 43.161 ms / p95 89.132 ms; median Python-traced peak 4,669,363 bytes. Host timing variance is high; not process RSS or Windows performance.

# NativeEar v0.34 progress

## v0.34 verified batch

- Streaming attack reports now identify `stream_analysis_mode=fixed_block_partition_invariant` and explicitly set `whole_record_parity_verified=false`; warning text carries the same limitation.
- Synthetic quality probe initially found a concrete sensitivity regression: whole-record analysis found three events after a loud onset; 0.5 s blocks with 100 ms context found only one. v0.35 removes the identified artificial edge-normalization cause on these fixtures; broader parity remains open.
- Chunk-partition invariance alone does not establish quality preservation. Keep streaming output experimental and do not migrate integrated review or increase limits until a validated stable-threshold method is established.
- Focused metadata/partition-invariance test: passed. Cumulative base-only suite: 154 passed, 0 skipped. Full explicit allowlist: 190 tests, 10 import errors because Torch is unavailable, 180 remaining passed, 0 skipped.

# NativeEar v0.33 progress

## v0.33 verified batch

- Added `iter_spectral_attack_reports`, connecting the existing bounded native decoder iterator directly to `ChunkedSpectralAttackAnalyzer`; reports are yielded as blocks complete and the trailing block is flushed at EOF.
- Default duration limit is unchanged at 20 seconds; callers may explicitly use the decoder's existing 60-second ceiling for this attack-only iterator. The integrated multi-analysis `review()` path still decodes/join arrays and retains its 20-second limit.
- Decoder read sizes 257 and 4096 frames produce exact matching per-block candidate, boundary, frame-time and novelty outputs in a WAV regression.
- Whole-record comparison reveals block/context-dependent sensitivity; see v0.34 rather than treating decoder partition parity as detector-quality parity.
- Focused decoder integration test: passed. Cumulative base-only suite: 154 passed, 0 skipped. Full explicit allowlist: 190 tests, 10 import errors because Torch is unavailable, 180 remaining passed, 0 skipped.
- Seven Linux runs, 2-second 16 kHz mono WAV, 257-frame decoder reads, 0.5-second blocks and 100 ms context: decode-to-report p50 85.687 ms / p95 102.306 ms; median Python-traced peak 4,668,421 bytes. Not process RSS or Windows-target performance.

# NativeEar v0.32 progress

## v0.32 verified batch

- Added opt-in `ChunkedSpectralAttackAnalyzer`: it accumulates decoder chunks into fixed, stream-origin-anchored analysis blocks, supplies real pre/post context, enforces stream/sample continuity and stable rate/channel/dtype, and emits completed block reports before stream finish.
- Exact per-block novelty arrays, times, candidates and censored boundaries are invariant to decoder split points in regression fixtures, including 257-frame input fragments.
- Internal PCM queue is pruned to the preceding context plus pending block/following context; resource reporting exposes current and peak retained PCM bytes. Test bounds this for a 2-second stream delivered in small fragments.
- This guarantees invariance to *decoder chunk partitioning* for the fixed block schedule, not parity with whole-recording detection. `iter_spectral_attack_reports` uses the decoder iterator, but the integrated multi-analysis review path is not yet migrated; its 20-second cap remains.
- Focused analyzer tests: 3 passed. Cumulative base-only suite: 153 passed, 0 skipped. Full explicit allowlist: 189 tests, 10 import errors because Torch is unavailable, 179 remaining passed, 0 skipped.
- Seven Linux runs, 2 seconds of 16 kHz mono float32 delivered in 257-frame chunks: analyzer p50 76.683 ms / p95 81.893 ms; median Python-traced peak 4,656,885 bytes; peak internally queued PCM 45,332 bytes and final queue 6,400 bytes. These are not process RSS or Windows-target measurements.

# NativeEar v0.31 progress

## v0.31 verified batch

- `Graph.report()` now traverses retained stage outputs through mappings, sequences and dataclasses, deduplicates NumPy backing allocations across views/stages, and reports total bytes, allocation count, per-stage byte estimates and opaque value types.
- The report is observational only: it is not a memory cap, does not account for temporary working arrays, native library allocations or opaque object internals, and stage totals can overlap when buffers are shared.
- Focused graph-accounting test: passed. Cumulative base-only suite: 150 passed, 0 skipped. Full explicit allowlist: 186 tests, 10 import errors because Torch is unavailable, 176 remaining passed, 0 skipped.
- Seven Linux runs, eight 96,000-sample view outputs sharing one 384,000-byte PCM allocation: report p50 0.175 ms / p95 0.256 ms; median Python-traced peak 13,808 bytes. Unique report total was 384,000 bytes across one allocation; summed per-stage figures were 3,456,000 bytes because stages share the same allocation. This is diagnostic overhead, not full-review or Windows performance.

# NativeEar v0.30 progress

## v0.30 verified batch

- `spectral_attacks_v21` accepts optional actual adjacent `PCMChunk` post-roll, validates known matching stream identity/sample rate/channels and exact sample continuity, and uses observed future samples to decide right-edge censoring.
- Reproduced the documented 48 kHz seam case: whole-array detection reported 0.23 s; the 0.257 s split censored it at the left chunk's right edge and at the next chunk's left edge. Supplying 100 ms of contiguous post-roll lets the owning left chunk report the 0.23 s candidate.
- This is not seam-equivalent detection: per-buffer novelty normalization and threshold statistics remain local; no automatic chunk orchestrator/ownership merge exists. The 20-second cap remains.
- Focused post-roll tests: 2 passed. Cumulative base-only suite: 149 passed, 0 skipped. Full explicit allowlist: 185 tests, 10 import errors because Torch is unavailable, 175 remaining passed, 0 skipped.
- Seven Linux runs, synthetic 48 kHz mono with 100 ms post-roll: detector p50 23.402 ms / p95 31.678 ms; median Python-traced peak 7,043,555 bytes. This includes NumPy/SciPy allocations and is not process RSS or a Windows measurement.
- No semantic-hearing or quality generalization claim.

# NativeEar v0.29 progress

## v0.29 verified batch

- `TransformCache` now accepts only arrays backed by immutable `bytes` (or read-only memoryviews directly backed by bytes), rejecting read-only flags on reversibly mutable owned arrays.
- Its configured budget now includes both retained source backing buffers and immutable transform copies; reports split the two categories and total retained bytes.
- Focused graph/cache tests: 8 passed. Cumulative base-only suite: 147 passed, 0 skipped. Full explicit allowlist: 183 tests, 10 import errors because Torch is unavailable, 173 remaining passed, 0 skipped.
- Seven Linux runs on a 2-second mono float32 input (96,000 samples; 384,000-byte source) with a 128,000-byte transform: cache miss p50 0.024 ms / p95 0.133 ms; hit p50 0.508 us / p95 4.593 us. One retained entry accounts for 512,000 bytes total. These are narrow Python timings, not end-to-end/RSS or target-Windows results.
- This does not account for all arrays retained by `Graph._values` or working buffers during stages. R2-02 remains open for DAG-wide accounting and reclamation.
- No model/data/weights or training changes.

# NativeEar v0.28 progress

## v0.28 verified batch

- `spectral_attacks_v21` now pads the combined context by the absolute sample-start modulo the analysis hop, so its frame times map onto global sample multiples for non-hop-aligned PCMChunk starts.
- Reports expose `frame_grid_origin_sample` and `frame_grid_hop_samples`; a deterministic test verifies all returned times for arbitrary pre-roll starts.
- This is only frame-coordinate alignment, not seam-equivalent detection. Candidate normalization remains buffer-local; post-roll ownership and exact split-vs-whole parity remain open. The 20-second cap is unchanged.
- Focused safety tests: 20 passed. Cumulative base-only suite: 145 passed, 0 skipped.
- 1-second 48 kHz mono synthetic detector with 100 ms pre-roll, seven Linux runs: p50 20.29 ms, p95 29.10 ms, median Python-traced peak 19.97 MiB. No Windows/Ryzen or process-RSS claim.
- Full explicit no-training allowlist: 181 tests, 10 Torch import errors, 171 passed, 0 skipped.

## v0.27 real-tool validation

- Installed FFmpeg/ffprobe 6.1.1 from system packages for validation only. The GPL-enabled system build was not copied into the repository or release.
- Real `test_media_decode_and_limit` and `test_real_render_and_mcp` both pass. Cumulative base-only suite: 144 passed, 0 skipped; focused safety/packet/bridge suite: 28 passed, 0 skipped.
- Full explicit no-training allowlist: 180 tests, 10 errors from missing optional PyTorch imports, 170 passed, 0 skipped. The PyTorch wheel is not cached, the configured apt repository has no `python3-torch` candidate, and outbound DNS had already blocked the CPU wheel attempt. No training or artifact download attempted.
- Corrected streaming FLAC measurement: synthetic 10-second, 48 kHz stereo, FFmpeg 6.1.1, immediate per-chunk consumption, 8,192-frame chunks, seven runs: p50 97.87 ms, p95 117.44 ms, median Python-traced peak 0.45 MiB; exact parity to the int16 reference (maximum absolute error 0). This is not process RSS or Windows performance.
- The first measurement harness retained all output chunks and was not a bounded-consumer memory measurement; it was discarded in favor of the immediate-consumption rerun.
- No model weights, training data, learned parameters or third-party executables are present in the repository or release.

## v0.26 verified batch

- The spectral onset detector computes the minimum pre-roll required by its longest centered window. Insufficient but real pre-roll is reported as `insufficient_pre_roll`; no context is `left_context_unobserved`; both set `left_boundary_uncertain`.
- Candidates whose support intersects missing left context are now reported as `boundary_censored_candidate`, while events outside that interval remain detectable. Synthetic checks cover 10 ms pre-roll against a 40 ms required context and a later retained interior event.
- Focused safety suite: 19 passed. Cumulative base-only suite: 144 passed, 2 FFmpeg-dependent skips.
- Linux 1-second 48 kHz mono synthetic detector benchmark (7 runs): no-pre-roll p50/p95 17.80/25.26 ms, 17.72 MiB traced peak; adequate pre-roll 19.48/22.27 ms, 19.88 MiB. This is not process RSS or a Windows measurement.
- No trained parameters, model files or external code added.

## v0.25 verified batch

- Render packet continuity now tracks cumulative signed boundary offset. Repeated 15 ms gaps with a 20 ms pairwise tolerance previously passed when the final extent matched; the same fixture now fails closed after accumulated offset exceeds tolerance.
- Output reports the first cumulative deviation and maximum absolute cumulative offset; packet checks still do not establish decoded-sample continuity or audible coverage.
- Focused packet/safety suite: 26 tests run, 25 passed, 1 FFmpeg-dependent skip. Cumulative base-only suite: 143 passed, 2 FFmpeg-dependent skips.
- Synthetic 10,000-packet contiguous list: p50 86.48 ms, p95 98.61 ms, 0.81 MiB median incremental Python-traced allocation (input list excluded). Linux only; not an FFmpeg or Windows end-to-end benchmark.
- No dependencies or source code were added; no training or model/data acquisition.

## v0.24 verified batch

- Removed the complete-file SciPy retry when WAV memory mapping is unsupported. Bounded fallback decoding uses Python `wave` with integer PCM widths 8/16/24/32 and explicit format/duration validation.
- Packed 24-bit sign extension and normalization pass extrema/zero fixtures; 4-frame stereo data is emitted as two 2-frame chunks exactly matching expected float64 values. The test confirms SciPy is called only with `mmap=True`.
- Focused safety/PCM/packet/bridge suite: 26 tests run, 25 passed, 1 FFmpeg-dependent skip. Cumulative base-only suite: 142 passed, 2 FFmpeg-dependent skips.
- Linux synthetic 10-second 48 kHz stereo 24-bit WAV, 5 runs with 4,096-frame chunks: p50 18.95 ms, p95 19.28 ms, median Python-traced peak 0.41 MiB. This is a generated silent fixture, not process RSS or a Windows measurement. An initial benchmark fixture used an unsupported append mode and failed before decoding; reran successfully with a valid writer.
- Reviewed SciPy `wavfile.py` release v1.18.1 source and BSD-3-Clause license; source provenance and the reason for the fallback are recorded in `UPSTREAM_SOURCES.md`. No external code/dependency was added.
- No weights, checkpoints, training data, optimizer updates or learned parameters were added.

## v0.23 verified batch

- Fixed RMS onset threshold contamination: novelty no longer prepends a synthetic zero; candidates use a median/MAD noise floor and a trailing 100 ms local RMS-level criterion.
- A controlled 2-second fixture with a 0.9-amplitude pulse at 0.2 s and a 0.025-amplitude pulse at 0.8 s now reports both. A steady 440 Hz tone remains event-free; these synthetic checks are not general accuracy evidence.
- Hardened `PCMChunk.samples` by constructing views over immutable `bytes`. A caller cannot turn the NumPy writeable flag back on, and later mutation of the input array does not alter the chunk.
- Reviewed upstream librosa onset code at a pinned source revision; no source code or runtime dependency was added. Research and licensing notes are in `UPSTREAM_SOURCES.md`.
- Focused safety/PCM/packet/bridge tests: 25 run, 24 passed, 1 FFmpeg-dependent skip. Cumulative base-only suite: 141 passed, 2 FFmpeg-dependent skips.
- Linux synthetic silence benchmark of `nativeear.analyze` (7 runs): 1 s p50/p95 6.43/7.17 ms; 10 s 43.39/47.04 ms; 20 s 91.91/127.83 ms. Python-traced allocation medians were 1.44/12.21/24.43 MiB respectively. This is not process RSS or end-to-end media performance and does not represent the Windows target.
- PCM chunk construction (8,192-frame stereo float32; 2,000 iterations × 7): v0.22 p50/p95 23.28/26.30 μs versus byte-backed p50/p95 27.56/28.56 μs; traced peak 64.5/64.6 KiB. This small cost is accepted for an enforceable immutability invariant; not a full pipeline benchmark.
- No model weights, checkpoints, data, optimizer updates or learned parameters were added.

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
- Latest focused R0/R1 safety, packet-PTS and bridge suite at v0.22: 24 tests run, 23 passed and 1 FFmpeg-dependent skip.
- Latest cumulative base-only suite at v0.22: 140 tests passed, 2 FFmpeg-dependent skips.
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
