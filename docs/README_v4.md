# NativeEar v0.4 — source-only neural acoustic engine

Preserves v0.1–v0.3 and adds a compact locally trained temporal CNN, masked and contrastive learning, unfamiliar-audio rejection, supervised separation, evaluation and non-pickle local model files. **No pretrained weights included or fetched.** The new neural modules are optional; the original NumPy/SciPy engine still runs without PyTorch.

## Quick start (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

These commands download software dependencies, not model weights. For offline installs, supply local package wheels. Use a Python version supported by the installed PyTorch wheel. Windows installation has not been tested here.

## Training and review workflow

Create local annotated manifests using the v0.3 dataset generator or your own independent annotations. Each row is `{"wav":"local.wav","events":[{"label":"punch","start_s":0.1,"end_s":0.4}]}`. For pretraining, only `wav` is required. Use relative paths to the manifest. Use separate source-family-disjoint training, validation and final test sets; v0.3 can guard against exact shared sources, not all near-duplicates. The v0.4 CLI does not automatically verify split disjointness. Example:

```powershell
.\.venv\Scripts\python.exe nativeear_v3.py dataset sources.json dataset --count 100
.\.venv\Scripts\python.exe nativeear_v4.py pretrain dataset/train.json encoder.npz --epochs 20
.\.venv\Scripts\python.exe nativeear_v4.py train dataset/train.json events.npz --encoder encoder.npz --epochs 30
.\.venv\Scripts\python.exe nativeear_v4.py review render.wav --model events.npz
.\.venv\Scripts\python.exe nativeear_v4.py evaluate dataset/test.json events.npz --tolerance 0.05
```

The generated data has constrained synthetic mixtures; include real manually annotated clips and negative examples. Training results are saved locally as NPZ numerical arrays, never downloaded. NPZ loads disable pickle; still only load trusted local files. No untrained model is used to claim recognition.

## Separation

A stem manifest contains rows like `{"music":"music.wav","sfx":"effects.wav"}` with exactly aligned, equally long isolated stems. Train and separate:

```powershell
.\.venv\Scripts\python.exe nativeear_v4.py train-stems stems.json separator.npz --epochs 30
.\.venv\Scripts\python.exe nativeear_v4.py separate render.wav separator.npz separated
```

Outputs are 16 kHz WAVs, channelwise estimates, not guaranteed clean or original stems. Input is not modified. MixIT loss and preference ranking are available as source-level utilities only. The offline overlapping-window generator is not live listening.

## MCP and benchmark

Existing tools remain; `neural_audio_review(wav, model)` is the added read-only file-based tool. It requires the optional PyTorch package. MCP SDK/transport and Windows capture are not verified. See prior setup below.

Run `python benchmarks/learned_v4.py` for the procedural benchmark (no weights saved), and see `benchmarks/learned_v4.json` for the measured results. 57 automated tests passed in the development container; the synthetic model has 27,138 parameters for two categories. These results are not human-equivalent hearing, real cinematic SFX performance, or a Qwen comparison. See `docs/ENGINEERING_V4.md` for source provenance and failure analysis.

---

## Previous version documentation (v0.3)

# NativeEar v0.3 — source-only acoustic retrieval and local training

An independent upgrade of v0.2. No pretrained weights are bundled or downloaded; no network inference or telemetry. Python + NumPy + SciPy only, optional MCP SDK. This is a task-specific acoustic engine, not a trained audio-language model. No files on your Windows PC or CapCut project have been modified.

## What is new
- `ear_v3.py`: spectral landmark hash retrieval, offset voting, independent pitch/duration variants, phase-vocoder stretch, synthetic stereo mixture generation, source-family split guard, masked local encoder, approximate quality proxies.
- `nativeear_v3.py`: dataset generator, local masked pretraining, advanced review combining separate fingerprint candidates with the existing v2 results, optional embeddings. `bridge.py`: `fingerprint_audio_review` tool (file-based only).
- `tests/test_v3.py`: 14 new tests; 42 total in fresh full run. `verification_v3.log` contains actual output.
- `benchmarks/transformed_v3.py` and `.json`: 18 procedural known-reference cases with EQ, independent stretch, or pitch shift. 17 top-1 identities within 50ms; 1 failure. All transform hypotheses supplied. Not a real CapCut benchmark, not event precision/recall, no Qwen comparison.

## Start on Windows (PowerShell)
From the extracted folder:
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe nativeear_v3.py review 'D:\path\render.wav' --assets assets.json --handoff 'D:\path\capcut_master_handoff.json' --out review.json
```
Dependencies may need installation from the internet; no model checkpoints are fetched. `assets.json` maps label/asset keys to WAV paths, relative to the JSON file or absolute. See `docs/README_v2.md` for previous features, local temporal classification and original MCP tools. WAV inputs only; preserve stereo and source rate when converting other media with existing FFmpeg.

## Generate locally labeled training material
Create a source manifest next to your audio. Split by original recording/family before training; no same sound under different edits across train/test. IDs and rounded decoded PCM duplicates are checked, but near duplicates still require manual curation.
```json
{"train":{"punch":[{"id":"recording-family-A","wav":"sfx/punch_A.wav"}],"ring":[{"id":"recording-family-C","wav":"sfx/ring_C.wav"}]},"test":{"punch":[{"id":"recording-family-B","wav":"sfx/punch_B.wav"}],"ring":[{"id":"recording-family-D","wav":"sfx/ring_D.wav"}]}}
```
Use only audio you are authorized to use. The generator adds one event per class to low-level random noise, with random rate, pitch, high-pass filtering, gain, pan and start time. The `synthesize` Python API additionally accepts a background recording; the CLI does not yet expose music backgrounds. Some generated events may overlap; exact acoustic onset can differ from insertion time. No data are included in the ZIP. Output folder must not exist.
```powershell
.\.venv\Scripts\python.exe nativeear_v3.py dataset sources.json dataset --count 50 --duration 4 --seed 17
.\.venv\Scripts\python.exe nativeear_v3.py pretrain dataset/train.json encoder.json --epochs 40
.\.venv\Scripts\python.exe nativeear_v2.py train dataset/train.json temporal-model.json --epochs 100
.\.venv\Scripts\python.exe nativeear_v3.py review 'D:\path\render.wav' --assets assets.json --encoder encoder.json --temporal-model temporal-model.json --out review.json
```
The masked reconstruction encoder (96 feature inputs, 32 hidden units default) learns embeddings locally. It is not yet fused with the supervised temporal model or a text decoder; no open-vocabulary semantics, contrastive training, generalization or perceptual intelligence claimed. Training files produced by these commands contain locally learned numerical weights, not downloaded checkpoints. Inspect held-out performance separately; loss history is reconstruction loss on training frames under fixed masks, not held-out accuracy.

## Optional MCP
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-mcp.txt
.\.venv\Scripts\python.exe bridge.py
```
Register with the existing local MCP client via stdio. New tool `fingerprint_audio_review(wav,assets,handoff?,temporal_model?,encoder?)` uses authorized local WAV paths. SDK/transport and existing CapCut capture bridge were not live-tested. No automatic desktop recording, playback, editing, shell access or file mutation by the review tool.

## Limits and next steps
- Fingerprints return ranked hypotheses with votes and coverage, not probabilities or verified labels. 10ms landmark grid and broad transform hypotheses; the 50ms stress criterion is three frames at 60 fps, not frame-perfect. Short/noisy/repetitive effects may miss or confuse. Rate/pitch variants do not emulate CapCut's exact processing. Extremely short clips use resampling fallback rather than phase tracking. Stereo power is retained for landmark extraction, but localization does not estimate direction. V2 signed waveform evidence is separate.
- v3 review accepts <=20 seconds, <=20 assets; each fingerprint reference <=10 seconds. A nine-variant default search can be expensive. High-frequency repeated hashes are skipped. Use short windows and benchmark on your laptop.
- Weighted RMS and crest are heuristic proxies, not LUFS or standardized psychoacoustic quality. No subjective preference learning or trained source separation yet.
- Current dataset synthesizer creates artificial mixtures; real diverse examples, music stems, negative examples, source-disjoint holdout and human preference annotations are essential. Masked learning alone cannot turn random initialization into semantic hearing.
- Next: independent real-render benchmark, candidate refinement, mixture background augmentation, source-disjoint evaluation and calibration, compact temporal CNN/contrastive learning, optional live bridge test. No claim of surpassing Qwen Omni Flash.

See `docs/SOURCE_REVIEW_V3.md`, `docs/ENGINEERING_V3.md`, `verification_v3.log` and `benchmarks/transformed_v3.json` for implementation provenance and actual results.
