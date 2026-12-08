# NativeEar v0.40 development — acoustic evidence and measured source-only improvements

`NativeEar-v0.39-source.zip` remains the latest packaged release; v0.40 is an unreleased source-tree checkpoint. NativeEar is cumulative, source-only acoustic analysis of waveform samples, not a pretrained general audio-language model. No model weights or datasets were downloaded, no training or optimizer updates were run, and no CapCut project was opened or changed.

**Current development phase: code only.** `PCMChunk` reuses safe immutable PCM backing, the shared frontend bypasses redundant mono/16 kHz work, and spectral attack normalization skips interpolation on identical grids. Optional complex-STFT onset evidence preserves native rate/channels. The scoped `retrieve_similar_audio` path now combines prior global descriptors with a native-rate, multiband temporal signature for reference-based event discrimination under gain, static EQ and uniform speed changes. These are measurements and reference comparisons—not semantic recognition or calibrated confidence. See `PROGRESS.md`, `docs/ENGINEERING_V40.md`, and `docs/MASTER_ROADMAP.md`.

## v0.39 packaged implementation

The cumulative source is v0.39. The read-only `inspect_audio_timing` tool now associates FFprobe decoded-frame timestamps with sequential PCM sample ranges only when the summed decoded-frame sample counts exactly match the separately observed decoder output. It reports timestamp gaps and overlaps without inserting, removing, or correcting PCM. Source-packet-to-sample mapping remains unknown; codec skip/discard data is not applied; neither frame mapping nor timestamp continuity proves acoustic continuity or AV alignment. Synthetic WAV/AAC/MP3/FLAC fixtures validate this local FFmpeg path, not every encoder, container, or decoder version. The attack iterator keeps incremental fixed-block reports by default; `whole_record_statistics=True` opts into one globally normalized report at EOF. This mode retains bounded PCM context but duration-proportional low-rate features and does not establish semantic hearing.

`iter_spectral_attack_reports(path, ...)` connects bounded local media decoding to the fixed-block analyzer. Default limit remains 20 seconds; the decoder's explicit maximum is 60 seconds. The default fixed-block mode remains decoder-split invariant, not whole-record equivalent, and can delay/censor seam events. The opt-in global mode is EOF-delayed. This API analyzes attack candidates only; full integrated review remains array-based and capped at 20 seconds. Graph array reporting remains diagnostic—not a process memory cap.

`iter_decode_media(path, max_seconds=20, chunk_frames=8192)` yields `PCMChunk` records. The legacy `decode_media` adapter still returns a complete array, and high-level analysis remains duration-limited until downstream analysis, evidence and reporting can consume chunks end-to-end. Chunk coverage means the decoder produced those samples; source presentation timestamps, codec priming, internal timestamp gaps and AV synchronization remain unknown. No gap-free media claim follows from sequential decoded sample indexes.

## v0.8 additions (historical)

`recognition_v8.py` implements an independent CPU-oriented spectrogram neural model, distinct from the temporal event network. Two auditory inputs (log-mel and causal PCEN-style normalization), depthwise-separable 2D convolutions, group normalization, time-attention and max pooling, 96-dimensional learned embeddings, label smoothing, spectrogram masking, and supervised contrastive loss. All weights start randomly; no model hub or pretrained downloads. PyTorch is optional for the legacy tools but required for this model. Clip categories are closed-set and not event boundaries.

`nativeear_v8.py` uses four source-disjoint manifests: training, validation (model selection and temperature scaling), calibration (split conformal prediction sets), and test (independent evaluation). Each manifest uses the same `wav`, `source_id`, `label` schema as v7. Use original recording families, not derivative filenames. Exact decoded duplicate detection does not detect every near-duplicate. The calibration method assumes exchangeability; it does not guarantee per-class coverage, unfamiliar-sound detection, or individual correctness. A singleton set is returned as a label; zero or multiple candidates yield `unknown`. A tiny calibration set may return all labels. Evaluate coverage and abstention as well as top-1 accuracy.

```powershell
& $py nativeear_v8.py --threads 4 train train.json validation.json calibration.json local-v8.npz --epochs 25 --alpha 0.1
& $py nativeear_v8.py --threads 4 evaluate local-v8.npz test.json
& $py nativeear_v8.py --threads 4 classify clip.wav local-v8.npz
```

The local stdio server adds `classify_sound_neural(media, model)` for v8 NPZ files. Existing v7 `classify_sound` and temporal tools remain unchanged. Model files use numeric arrays and JSON metadata, not pickle. Only load trusted model and media files. A separate PyTorch model is not a language model and cannot answer arbitrary audio questions. The 104-test regression suite includes new synthetic classification, calibration, source overlap rejection, and subprocess MCP invocation. Actual v8 training on ESC-50 and Windows performance remain unmeasured. Use fresh held-out recordings rather than repeatedly tuning on the prior v7 test set.

## v0.7 additions (historical)

`acoustic_v7.py` adds 1,392 multi-resolution acoustic features: log-mel spectra, cepstra, first differences, locally normalized band energy, spectral flux, modulation energy and pooled statistics. `nativeear_v7.py` trains a regularized RBF kernel classifier from local clip labels, chooses hyperparameters on validation only, and evaluates on a source-disjoint test set. It rejects silence; non-silent scores are not calibrated and no unfamiliar-sound guarantee is made. The scoped stdio endpoint exposes `classify_sound(media, model)` for a locally trained v7 NPZ model. The older temporal event model and all previous tools remain available. No pretrained weights bundled or downloaded.

```powershell
& $py nativeear_v7.py train train.json validation.json local-v7.npz
& $py nativeear_v7.py evaluate local-v7.npz test.json
& $py nativeear_v7.py classify clip.wav local-v7.npz
```

Each manifest is a JSON list of objects with `wav` (relative file path), `source_id` (original source family) and `label` (single clip category). Use distinct source families across the three splits. The model stores training and validation source IDs and PCM hashes to prevent exact overlap at evaluation. This is clip classification, not event localization, and cannot replace the original event/timeline analysis.

Actual Windows test: a separately staged implementation of this same feature/kernel algorithm was evaluated on 241 public ESC-50 recordings (172 train, 40 validation, 29 test), excluding the 20 previous test source IDs. Top-1 v7 24/29 (82.76%), previous lightweight classifier 23/29 (79.31%) when trained on the same recordings; gated old classifier 18/29 (62.07%). Validation 35/40. The remote version differs only in validation/loading guardrails and an unused redundant intermediate calculation. No Qwen calls this round. The earlier 20/20 Qwen result used a different test subset, so direct comparison is not justified. See `benchmarks/windows_v7_summary.json` and `docs/SOURCE_REVIEW_V7.md`.

The earlier 65% baseline was obtained on 40 training and 20 test recordings; it is not directly comparable to the fresh evaluation. The new model is still closed-set and not human-equivalent hearing. Windows benchmark files and locally trained weights stay on the PC, not in this source-only release.

## Quick start (Windows PowerShell)

Extract the full folder, e.g. `D:\tools\NativeEar-v0.8`. Python 3.11/3.12 64-bit recommended. FFmpeg and ffprobe on PATH for MP4/MP3. Run:

```powershell
cd 'D:\tools\NativeEar-v0.8'
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -Neural -Capture -Verify
$py = '.\.venv\Scripts\python.exe'
& $py doctor.py --root 'D:\your-authorized-audio-project'
```

The installer downloads libraries only, not pretrained model weights. `-Capture` is optional and Windows-only. The SDK-free local MCP endpoint does not need `-Mcp`; add `-Mcp` if using the older FastMCP `bridge.py`. Windows installer and actual device capture have not been tested here. `doctor.py` is read-only and emits a ready-to-copy local stdio config; no plugin is registered automatically. Supply the actual existing directory, not the placeholder.

## Local MCP connection

Use the `mcp_config` generated by `doctor.py` in a compatible local MCP client. The launch command is `python mcp_local.py --root <authorized-directory>`; repeat `--root` for other specific trusted asset directories. Relative paths resolve against the first root. The server validates resolved file paths and nested reference-manifest paths, rejects symlink escapes, and exposes read-only tools. This is path validation, not an OS sandbox; only use trusted local media and local model files in a private project folder. Do not grant the entire drive unnecessarily. No network listener, command execution, automatic capture, file editing, or external upload.

Tools:
- `review_audio(media, assets?, handoff?, model?, music?, fingerprints?)`: integrated v5 blind waveform review and optional timeline comparison. The `assets` argument is the JSON asset manifest path.
- `preflight_project(media, assets, handoff)`: verifies actual file decoding and flags missing reference keys, offsets outside references, negative starts and out-of-bounds contact frames.
- `map_capture_clock(sample, sample_rate, anchor_sample, anchor_timeline_s)`: maps samples to a caller-provided, independently measured timeline anchor. No automatic drift or visual timestamp detection.
- `get_audio_excerpt(media, start_s, duration_s)`: optional, actual audio content in WAV form with native rate and channels, converted to PCM16 (clipping out-of-range values). Up to 5 seconds; opt in with `--allow-audio-content` on the server or doctor. By default the tool is not exposed and rejects calls. **The receiving host may process or forward the audio according to its own configuration; do not enable for private media unless authorized.** MCP audio content support does not prove that GPT-6.2 in your chat can directly perceive it.

The SDK-free stdio server is intentionally a small tools-only implementation of the legacy initialize lifecycle through MCP 2025-11-25 (not the 2026 modern protocol). Its subprocess initialize/list/call and audio-content tests passed. It is not a full SDK replacement, and specific ChatGPT or other host compatibility is unverified. Older FastMCP bridge is still included; it does not have this new endpoint's root validation. See official MCP legacy specs at https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle and https://modelcontextprotocol.io/specification/2025-11-25/server/tools.

## Run your CapCut project

Place the exported video, the handoff JSON and the actual reference effects under authorized roots. Copy `examples/assets.example.json` and replace paths. The original expected handoff is not independent visual/audio ground truth. Review:

```powershell
& $py doctor.py --root 'D:\your-authorized-audio-project' --media 'render.mp4' --assets 'assets.json' --handoff 'capcut_master_handoff.json'
& $py nativeear_v5.py review 'D:\your-authorized-audio-project\render.mp4' --assets 'D:\your-authorized-audio-project\assets.json' --handoff 'D:\your-authorized-audio-project\capcut_master_handoff.json' --out before.json
```

Actual timing recommendations must be confirmed against visual contact frames and playback. The original handoff has a negative first reference start and a terminal contact frame at the exclusive end of the video; check source continuation manually. Full review capped at 20 seconds, max 20 reference assets. See `docs/README_v5.md` for capture, stream, before/after comparison, preference learning, and legacy CLI.

## Train a model locally and benchmark real acoustic perception

Create two independent annotated manifests from your own rights-cleared WAV/MP3/MP4 clips (max 20 s each), with the same sound vocabulary where feasible. **Source family means original recording or effect family, not the edited filename**. Keep derivative clips together, not across the training/test split. Include recordings with no target events (`events: []`), dense music, overlapping effects and unfamiliar sounds. Never use intended CapCut contacts as labels without listening and inspecting the actual recording.

Example manifest (paths relative to manifest file):

```json
[
  {"wav":"clips/edit-1.wav","source_id":"original-recording-family-A","events":[{"label":"punch","start_s":0.6,"end_s":0.82},{"label":"whoosh","start_s":0.7,"end_s":0.95}]},
  {"wav":"clips/background-only.wav","source_id":"music-family-B","events":[]}
]
```

```powershell
& $py training_v6.py check train.json test.json
& $py training_v6.py run train.json test.json local-run --epochs 40 --pretrain-epochs 20
```

The runner checks declared families and exact decoded duplicates (not all near-duplicates), decodes training data, pretrains a masked/contrastive encoder from scratch, trains the temporal classifier, predicts on blinded test audio and scores onset+offset at 16.67, 50 and 100 ms. `local-run/events.npz` is your locally learned model. No accuracy claim follows from a successful training command. Do not tune on test results and then call them held-out; use a new evaluation set. A source-disjoint test is only as independent as your family labeling. This is a closed-label model, not arbitrary audio question answering.

### Fair Qwen Omni Flash comparison

```powershell
& $py blind_eval.py prepare test.json blind-pack
& $py blind_eval.py predict blind-pack/public/manifest.json local-run/events.npz nativeear-predictions.json
& $py blind_eval.py score blind-pack/private/answer_key.json nativeear-predictions.json --tolerance 0.016667
& $py blind_eval.py score blind-pack/private/answer_key.json qwen-predictions.json --tolerance 0.016667
```

Only give a comparison model `blind-pack/public` and the same vocabulary/task instruction (see `examples/BLIND_PROMPT.md`); never provide the private answer key, expected timeline, descriptive filenames or source identities. Its submission format is `[{"id":"opaque-id","events":[{"label":"punch","start_s":0.6,"end_s":0.82}]}]`. Use the same clips, labels, timestamp requirements and threshold for both systems. Report abstentions and coverage; missing submissions count as no events, not as perfect scores. Neither the neural model nor Qwen has been tested on actual project media in this environment. No comparison provider is called by the code. Qwen may require separate provider access and user consent to upload clips.

## Verification

```powershell
& $py verify_no_training.py
```

Current development environment: Linux, Python 3.13, installed NumPy/SciPy/PyTorch/FFmpeg. Tests include legacy regressions, actual stdio subprocess communication, scoped file access, PCM content opt-in, source-family leakage checks, blind scoring, and a synthetic train-from-scratch workflow smoke test. These are engineering tests; there is no real cinematic accuracy or listening-quality benchmark yet. See `verification_v8.log` for current results.

## Remaining external requirements

Actual authorized SFX and rendered CapCut media, independently annotated training/holdout audio, actual Windows audio and MCP client deployment, independently measured playback-to-timeline anchors, and blind comparison against Qwen. No existing CapCut installation has been changed. No open-ended audio-language reasoning or human-equivalent perception is claimed. A real semantic acoustic model requires real training data; no amount of code merging alone supplies that knowledge.

## v0.9 — Master roadmap, auditory fusion and stronger training

Read `docs/MASTER_ROADMAP.md` first for the complete batch ledger, acceptance gates, and remaining work. `docs/ENGINEERING_V9.md` and `docs/SOURCE_REVIEW_V9.md` document actual changes and research. 117 cumulative tests passed, no new real-audio accuracy result.

- `auditory_v9.py`: approximate 32-channel ERB/gammatone spectral weighting, 991 envelope/modulation descriptors; not exact scattering or a biological model.
- `fusion_v9.py`, `nativeear_v9.py`: v7 spectral kernel + auditory kernel + exemplar memory, validation-selected fusion, separate conformal calibration and heuristic distance alarm. `classify_sound_fusion` MCP tool. No PyTorch dependency for fusion.
- `training_v9.py`: optional class-balanced hard-negative training of v8 CNN. CPU torch required. `prepare_esc50_v9.py` prepares source-disjoint manifests from already-downloaded ESC-50 metadata and audio; no download or training by default.

PowerShell, from the extracted directory, using the existing dataset on your PC (if still present):

```powershell
$py = '.\.venv\Scripts\python.exe'
$ds = 'D:\tools\NativeEar-real-bench\easy-sounds-esc50\v7_fresh'
& $py prepare_esc50_v9.py "$ds\manifest.json" "$ds\audio" splits-v9
& $py nativeear_v9.py train splits-v9/train.json splits-v9/validation.json splits-v9/calibration.json fusion-v9.npz
& $py nativeear_v9.py evaluate fusion-v9.npz splits-v9/test.json
& $py nativeear_v8.py --threads 4 train splits-v9/train.json splits-v9/validation.json splits-v9/calibration.json neural-hard-v9.npz --epochs 25 --hard
& $py nativeear_v8.py --threads 4 evaluate neural-hard-v9.npz splits-v9/test.json
```

This existing dataset's test fold was previously viewed; results on it are development regressions only. Reserve new independent source recordings for final blind evaluation. Locally generated `.npz` files are not distributed. No new Windows setup or real-data training was executed by this release. Historical note: as of v0.13 `setup.ps1 -Neural -Verify` runs only the non-training allowlist. The old v9 fusion tests may fit a model; do not run them during the code-only phase.

## v0.10 (code-first; no training)
See [engineering report](docs/ENGINEERING_V10.md) and [master roadmap](docs/MASTER_ROADMAP.md). New trainable auditory filters, acoustic tokenizer, masked-token objective, explicit known/unknown gate, stereo-consistent separation masks and PIT/MixIT objective primitives. New CLI: `python nativeear_v10.py tokens MEDIA MODEL.npz` and `python nativeear_v10.py open MEDIA MODEL.npz GATE.json`. Both require future locally created artifacts; no model is supplied. New local MCP tools: `inspect_acoustic_tokens`, `classify_sound_open`. 14 new tests and 24 existing non-training regressions pass. Full 131-test suite not rerun because earlier tests perform training. No optimizer updates or real-data tests in this release. No weights or recordings bundled.

## v0.11 — Music, perceptual and separation interfaces (no training)

```powershell
python nativeear_v11.py music "clip.wav"
python nativeear_v11.py perception "impact.wav" --background "aligned-music.wav"
python nativeear_v11.py separate "clip.wav" --output-dir "new-stems"
python nativeear_v11.py separate "clip.wav" --model "local-separator.npz"
```

Inputs are bounded to 20 seconds, mono/stereo; non-WAV uses already-installed FFmpeg. Optional model is the v4 `Separator` architecture in bounded NPZ with `metadata` JSON `{ "format": "nativeear-separator-v11", "origin": "local", "sources": 2 }` and `state_`-prefixed state dict tensors. No pretrained model is provided. CLI export requires a new output directory; float WAV output may exceed full scale, preserving additive reconstruction without silent clipping. MCP tools `analyze_music_rhythm`, `measure_perception`, `inspect_source_candidates` are read-only and require authorized roots. Do not treat pulse hypotheses as verified beats or estimated loudness/peak as a certified meter. Masking and impact scores are only measured proxies, and source candidates are not guaranteed correct. See `docs/ENGINEERING_V11.md`, `docs/SOURCE_REVIEW_V11.md` and the master roadmap. 53 non-training checks passed; no real-data benchmark or training performed in this release.

## v0.12 — Evidence questions, retrieval, listening memory and clock mapping

No model training or downloaded weights. `nativeear_v12.py ask MEDIA QUESTION --assets ASSETS.json` answers bounded questions from measured audio and optional reference matches. `retrieve ROOT MEDIA ASSETS.json` ranks descriptor proximity without fitting a model. `stream LEDGER.sqlite SESSION` consumes explicit float32 PCM on stdin and persists observation windows, not raw audio. `search LEDGER.sqlite SESSION` returns events and observed coverage; `import-windows LEDGER.sqlite SESSION WINDOWS.jsonl` imports explicit windows. `clock ANCHORS.json SAMPLE SAMPLE_RATE` maps positions inside independently measured anchors. Four scoped read-only MCP tools: `ask_audio`, `retrieve_similar_audio`, `search_listening_memory`, `map_clock_anchors`. 67 selected non-training checks passed, including 14 new checks. No open-vocabulary semantic model or hardware deployment. See docs/ENGINEERING_V12.md.

The v0.40 development version of `retrieve_similar_audio` adds a 32-band native-rate event signature: robustly normalized band-envelope trajectories are aligned to normalized event duration and fused with a gain-normalized spectral profile and optional stereo-balance evidence. The v0.41 follow-on adds constrained local DTW alongside the fixed temporal comparison, improving rankings on a controlled piecewise-tempo synthetic ablation (33/36 versus 23/36; not real-audio accuracy). It ranks explicit local references; it does not assign sound classes. The 20-second analysis bound, scoped paths and offline runtime remain.

## v0.13 — Read-only timing proposals and production guardrails

`decision_v13.py` derives actual waveform observations without seeing visual intent. Only afterward does it compare high-similarity reference occurrences with independently supplied visual contacts, explicit transient offsets and bracketed clock anchors. Timing changes are suggestions, not edits. It rejects missing references, incomplete capture, conflicting matches, large declared timing uncertainty and unsafe proposed boundaries. `verify_edit_timing` independently reprocesses both render files, freezes visual intent and reference hashes, checks distinct decoded PCM and newly introduced peak/clipping risk. It cannot certify subjective quality, validate caller annotations, or prove that a new render came from CapCut.

Example files in `examples/` illustrate the **schema only**. Replace all placeholder annotations with independently measured evidence, never with expected handoff timestamps. For a 20-second-or-shorter segment at up to 48 kHz, create:
- `assets.json`: mapping of asset keys to local waveform files. Up to 12 references, 30 seconds total decoded reference duration, 10 seconds per reference.
- `visual.json`: `source`, `fps`, `duration_s`, `contacts` (each with `id`, `asset`, `time_s`, `uncertainty_ms`).
- `offsets.json`: each asset key maps to `source`, `offset_s` and `uncertainty_ms`. Independently measure the relevant transient, not merely the asset's strongest peak.
- `clock.json`: `source`, `uncertainty_ms`, and `anchors` (sample/timeline pairs covering the entire decoded capture). Anchors must be independently measured, strictly increasing and continuous.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py nativeear_v13.py --root 'D:\review' plan before.wav --assets assets.json --visual visual.json --offsets offsets.json --clock clock-before.json
& $py nativeear_v13.py --root 'D:\review' verify before.wav after.wav --assets assets.json --visual visual.json --offsets offsets.json --before-clock clock-before.json --after-clock clock-after.json
& $py mcp_local.py --root 'D:\review' --isolated --threads 2 --timeout 90
& $py verify_no_training.py
```

`timing_pass_candidate` is **not final approval**. `propose_shifts` permits only manual examination of specific shift candidates; `manual_review` and `reanalyze` block approval. Before touching an editor, the actual clip/track identity, project revision, collision risk and user authorization must be verified separately. No direct CapCut mutation interface is added. No Jev API/model is used; the local typed decision gate is independently implemented. Optional per-request worker isolates ordinary crashes and timeouts, constrains common BLAS/OpenMP thread settings and bounds parent result reads; it is not an OS security sandbox, a strict RAM cap or a full descendant-process supervisor. Scoped NPZ files undergo size, expansion, entry and NPY header checks; only use trusted local files. Legacy direct CLIs are not all covered by the scoped guard. Windows installation remains untested. `setup.ps1 -Neural -Verify` performs dependency installation plus selected non-training checks (fixed fixtures, forward/gradient checks without optimizer updates); without `-Neural`, it selects a smaller base-only suite. No model checkpoints are fetched.

See `docs/ENGINEERING_V13.md`, `docs/MASTER_ROADMAP.md` and `verification_v13.log` (84 selected checks passed, 17 new). No training, new real-data benchmark or existing project modification occurred in this release.

## v0.14 — unified review and dry-run transactions

Use the same scoped local MCP server. The new tools `review_integrated` and `simulate_edit_transaction` are read-only. The consolidated review keeps measurements, candidate events, clip predictions, token IDs and source candidates separate; no arbitrary probability averaging. With no supplied checkpoints it abstains on semantic classification. The transaction tool requires explicit independent visual/clock/asset evidence and clip bindings and only simulates edits; it never modifies CapCut.

```powershell
& $py nativeear_v14.py --root D:\tools\NativeEar-audio review clip.wav --assets assets.json --include-stems
& $py verify_no_training.py
```

The optional local model arguments are `--event-model`, `--fusion-model`, `--neural-model`, `--token-model`, and `--separator-model`. No training is implied. The engineering decision review used Jev once with explicit operator authorization; the default runtime remains offline. See `docs/JEV_ARCHITECTURE_REVIEW.md` and `docs/ENGINEERING_V14.md` for precise scope and remaining gaps.


## v0.15 — bounded runtime (N2, code only)

`mcp_local.py --isolated` now routes each call through `runtime_v15.py`. It limits request size to 1 MiB and captures no more than 8 MiB of worker stdout (plus a bounded read chunk). It allows one analysis at a time; a second concurrent analysis is rejected instead of queued. A matching MCP `notifications/cancelled` notification sets a cancellation event, terminates the worker, and returns a tool error if work has not completed. EOF waits for the bounded in-flight request because piped clients may close stdin normally. Process groups on POSIX and Job Objects on Windows clean up ordinary descendant processes. A worker is not a security sandbox; use trusted files and dependencies.

Example Windows configuration (not yet verified on the target device):

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py runtime_doctor_v15.py --root 'D:\review' --threads 2 --timeout 90 --memory-mib 4096 --smoke
& $py mcp_local.py --root 'D:\review' --isolated --threads 2 --timeout 90 --memory-mib 4096
```

The memory cap is opt-in (`--memory-mib 0` disables it). On Windows the implementation uses a Job Object aggregate committed-memory limit; on POSIX it uses a per-process virtual-address-space limit inherited by ordinary child processes. Neither is an RSS or total physical-RAM measurement. Numerical thread settings are hints for participating libraries, not a hard CPU-utilization cap. The default 2 threads and 60 s timeout are starting parameters, not hardware benchmark results. Windows Job Object assignment can fail in some managed hosts; the worker fails closed rather than continuing without containment. The Linux smoke/oversized-allocation and process-group tests do not establish Windows behavior.

The new `inspect_model_compatibility` scoped MCP tool identifies eight known legacy NPZ families using bounded metadata and structural markers; wrong families are rejected before the integrated review instantiates a model. This is not a full tensor validation, proof of training, or authenticity check. Existing family-specific loaders still own detailed validation. `review_integrated` adds `model_catalog` while retaining the v0.14 report schema for backward compatibility. `runtime_doctor_v15.py` reports installed package versions, platform capability, a suggested scoped MCP configuration, and an optional isolated clock smoke test. It does not install dependencies, lock a Windows environment or register a connector. `capture_windows.py` now checks its wall-clock deadline even during continuous queue delivery; a blocked DSP call still requires external supervision.

No training, real audio benchmarking, Jev API calls, model downloads, or live editor mutations in this release. See `docs/ENGINEERING_V15.md` and `verification_v15.log`.


## v0.16 additions (code only)

`capcut_v16.py` and `nativeear_v16.py` implement a scoped read-only adapter for the observed CapCut draft schema 360000. Use a disposable closed copy and snapshot its `draft_content.json` to an authorized review folder. The full raw file SHA-256 and exact project ID are required in the explicit confirmation JSON. Material bindings map exact raw material IDs to `{ "path": "exact path as stored in draft", "asset": "reference label" }`; `confirmed_unlocked` is a list of explicitly checked full audio segment IDs, with a `source` provenance string. An empty list permits read-only snapshot inspection but marks all audio clips locked. The adapter does not authenticate these assertions or prove the asset file content matches the waveform. Use exact current draft data, not the rounded MCP timeline summary.

```
python nativeear_v16.py --root REVIEW_FOLDER inspect draft_content.json confirmation.json
python nativeear_v16.py --root REVIEW_FOLDER prepare draft_content.json confirmation.json measured_plan.json bindings.json "NativeEar N3 disposable"
python nativeear_v16.py --root REVIEW_FOLDER verify before.json after.json prepared.json
```

Save the CLI JSON outputs as separate review files when needed. `measured_plan.json` is a saved v0.13 `plan_edit_timing` result; `bindings.json` uses the v0.14 explicit clip binding schema (`snapshot_sha256`, `intent_sha256`, `media_sha256`, `clips`, `source`). The prepare command emits a dry-run CapCut batch request plus exact quantized expected starts and rollback simulation. It does NOT send it. Do not execute against an active project, do not treat the name prefix as proof of a copy, and re-read exact revision immediately before any separately authorized execution. Use external connector batch only on an exclusively controlled disposable copy, read raw draft back, verify structural changes, then independently verify rendered audio/video. Undo must likewise be limited to the disposable copy. The `inspect_capcut_draft`, `prepare_capcut_batch` and `verify_capcut_draft_change` local MCP tools are all read-only.

A live Windows connector smoke test on a disposable timing fixture confirmed an actual 30 FPS frame snap, exact change-only comparison and two byte-exact rollbacks. The original draft was unchanged. This package was not installed on Windows, CapCut 9.9 is not upstream-verified, and rendered A/V quality has not been tested. See `docs/ENGINEERING_V16.md` for measured results and limitations. 124 selected non-training checks pass. No model fitting or weights.

## v0.17 — N4 and Jev-reviewed quality-first performance

`inspect_acoustic_scene` exposes a bounded graph of overlapping acoustic candidates; same-asset nearby detections are associated only as candidates, with ambiguity marked. No physical source counts or semantic verification. `review_integrated` reuses immutable native PCM and identical full-mix attack features. For the fullest available integrated review, use:

```powershell
& $py nativeear_v14.py --root 'D:\review' review clip.wav --profile full --assets assets.json
```

Optional reference assets, aligned background and local checkpoints activate relevant stages. Missing prerequisites are reported. This profile does not download weights, change native input precision, or silently omit available applicable stages. It does not activate unrelated editing/memory tools or guarantee unrestricted understanding. The original model frontends retain their own required resampling. See `docs/ENGINEERING_V17.md` and `docs/JEV_PERFORMANCE_REVIEW.md`. 138 distinct non-training checks passed across split runs. Two synthetic parity cases matched all prior report fields; performance improved in the 48 kHz case but slowed in the reference/stem case because of added analysis. No training, Windows deployment or real-audio benchmark performed.

## v0.18 — Optional local-first decision routing

`advisory_v18.py` and the read-only MCP tool `route_timing_advisory(report, response?)` preserve all local timing decisions and mandatory diagnostic steps. Optional external advice adds only a secondary read-only diagnostic after a local timing-pass candidate. No editing authorization is emitted. Normal MCP calls are offline. The optional CLI `--allow-paid` flag sends a fixed aggregate-only timing summary to Jev, never audio or raw project content. `--prepare` exports the locally bound redacted request for review. See `docs/ENGINEERING_V18.md` for exact usage and limitations. 154 distinct non-training checks passed (16 new); new transport mocked, no new API call. No accuracy or performance claim follows from advisory code. Next batch N6 prioritizes native waveform architecture and quality-preserving optimization.

## v0.19 — Shared native processing

Request-local dependency graph, exact shared mono preprocessing for four frontends, shared channel-preserving impact/masking resample, optional local audio-text candidate interface and frozen-teacher masked objective. 166 selected non-training checks passed, 12 new. See `docs/ENGINEERING_V19.md` and `benchmarks/profile_v19.json`. No model weights included, no training or real semantic validation. Next: final Windows and host integration gates.

### v0.20 — Windows runtime gates
See [N7 part 1 engineering report](docs/ENGINEERING_V20.md). The optional render extent preflight rejects incomplete audio coverage rather than interpreting it as silence. Standalone Windows WASAPI hardware probe passed; the complete package remains undeployed. No training performed.
Final non-training verification: 172/172 selected checks passed.

## NE-BRAIN v1.1 development — source-only, unreleased

The local `copilot/ne-brain-v1.1` branch adds a bounded native-rate, multiscale complex-STFT/reassignment frontend exposed as opt-in compact evidence in integrated review; configurable untrained dual-rate/slot-graph model source and objective contracts; reversible user-verified acoustic prototype memory; circular-phase math; a constrained editing utility dry-run solver; and opt-in graph last-consumer reclamation. These components are experimental source, not a trained acoustic intelligence system. Optional PyTorch forward validation could not run because the CPU wheel host was unreachable. The frontend passed numerical impulse/off-bin-tone fixtures but is CPU-expensive on the available host. No training, weights/data acquisition, CapCut project edits, commits, or remote pushes occurred. Existing review behavior and duration limits remain unchanged. See [the full audit](docs/NE_BRAIN_V11_AUDIT.md) and [upstream research notes](UPSTREAM_SOURCES.md).
