# NativeEar v0.2 — source-only CapCut acoustic engine

A first working **task-specific audio analyzer**, not a trained general audio-language model. No pretrained weights, bundled weights, network inference, APIs or automatic model downloads. It analyzes WAV samples and can train a small neural classifier from your own labeled WAVs. Generated models are local JSON, not downloaded checkpoints. No CapCut modifications.

## New in v0.2

- `advanced.py`: signed multichannel greedy reference pursuit, six rate hypotheses, residual attacks, a bounded FFT cache (128 MiB for reference spectra only, not total RAM), harmonic/percussive soft separation, multiresolution spectral novelty, periodic beat-grid candidates, aligned-stem masking proxy.
- `temporalnet.py`: 16 kHz canonical acoustic representation, 32 log-spaced bands with temporal context, 32-unit trainable hidden layer, independent sigmoid outputs and interval extraction. No external weights. Unknown classes remain unsupported; abstention heuristic and scores are not calibrated.
- `nativeear_v2.py`: advanced review and locally annotated temporal training CLI. `bridge.py` exposes `advanced_audio_review` alongside original tools.
- `benchmarks/synthetic_edit.py`: 22 inserted known-reference events, 13.53 s synthetic signal. Actual results in `benchmarks/results.json`; synthetic noise bursts and tonal backing only, no actual edit or listening test.

```powershell
.\.venv\Scripts\python.exe nativeear_v2.py review "D:\path\render.wav" --assets assets.json --handoff capcut_master_handoff.json --out advanced-report.json
.\.venv\Scripts\python.exe nativeear_v2.py train train-manifest.json temporal-model.json --epochs 100
.\.venv\Scripts\python.exe nativeear_v2.py review "D:\path\render.wav" --assets assets.json --model temporal-model.json --out advanced-report.json
```

`assets.json` maps your keys to paths, e.g. `{"sfx_punch":"D:/assets/punch.wav"}`. The training manifest is a list of local WAV paths relative to the manifest directory and independently annotated intervals, e.g. `[{"wav":"mix.wav","events":[{"label":"punch","start_s":0.1,"end_s":0.3},{"label":"whoosh","start_s":0.2,"end_s":0.5}]}]`. Supply diverse source-disjoint examples, negative examples, overlapping events and a separate evaluation set. The model can train on one labeled clip mechanically but this does not establish generalization. Training emits locally generated weights only when requested.

Advanced review accepts no more than 60 s and 20 reference assets. Large banks and 48 kHz stereo may be slow and memory-intensive; use shorter clips. Reference rate variants change pitch along with duration and do not support CapCut's pitch-preserving stretch. Rate-adjusted contact offsets are hypotheses, not frame-certified observations. The matching engine estimates channel gains, not arbitrary EQ/reverb/pan transformations. HPSS splits harmonic/percussive content, not music and sound effects. Masking proxy is not a validated perceptual model. No live MCP transport or actual Windows deployment tested. No claim of human hearing or outperforming Qwen Omni Flash.

## Windows usage (PowerShell)

Extract to a separate folder. Python 3.10+ recommended. From the extracted folder:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe nativeear.py analyze "D:\path\render.wav" --refs "D:\path\reference-wavs" --out report.json
```

Dependency installation may require internet; it downloads packages, not model weights. If FFmpeg is already installed, convert MP4 or MP3 to original-rate stereo PCM WAV before analysis, e.g. `ffmpeg -i input.mp4 -vn -c:a pcm_s24le output.wav` (no forced resampling). Use known reference assets from your project, preferably unchanged source waveforms. Reference matches are waveform start times; compare contact timestamps only after adding validated transient offsets.

## Train your own model

Create `training/punch/*.wav`, `training/whoosh/*.wav`, `training/sword/*.wav` etc. Use labeled, rights-cleared examples. Split by source recording/asset family before training, and retain unseen test clips. More examples and varied backgrounds are essential. Six clips is just an API minimum, not a quality recommendation.

```powershell
.\.venv\Scripts\python.exe nativeear.py train training local_model.json
.\.venv\Scripts\python.exe nativeear.py analyze short.wav --model local_model.json
```

The 40-feature, 32-hidden-unit neural network learns locally with Adam. It performs whole-clip classification, not open-vocabulary audio QA. Its output score is uncalibrated; the OOD heuristic cannot guarantee detection of unfamiliar inputs. No trained model is shipped. Do not use synthetic benchmark results to claim real-world performance.

## MCP (optional)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-mcp.txt
.\.venv\Scripts\python.exe bridge.py
```

Register the absolute Python executable and `bridge.py` path in your MCP client's stdio configuration. Tools: `inspect_audio(wav path via path, reference_dir, model_path)` and `review_expected_timeline(wav, handoff, assets)` where `assets` maps asset keys to local WAV paths. This server exposes read-only local file analysis. Use only trusted callers and user-approved paths. The optional MCP SDK was not installed in the test environment; the transport has not been live-tested. The bridge callable is tested independently. The existing capture bridge must supply WAV files; continuous WASAPI capture is not part of this build.

## Source references and design decisions

- SamsungLabs/samsone https://github.com/SamsungLabs/samsone : inspected README and `configs/Samsone134M.yaml`. It initializes from Whisper and SmolLM2; reproducing its ability without pretrained weights requires training. Repository license not established in our lookup. No source copied. Architectural inspiration only: acoustic front end followed by task-specific interpretation.
- EfficientAT https://github.com/fschmid56/EfficientAT (MIT per GitHub metadata): efficient acoustic representations and compact models; distillation needs a trained teacher. No source copied.
- Text-to-Audio Grounding https://github.com/wsntxxn/TextToAudioGrounding (MIT per GitHub metadata): event localization concept. This implementation uses normalized known-waveform matching, not their neural text-conditioned model. No source copied.
- Beat This! https://github.com/CPJKU/beat_this (MIT per GitHub metadata): reference for future learned beat tracking; current implementation only detects periodic attacks. No source copied.
- librosa https://github.com/librosa/librosa (ISC per GitHub metadata): reference for conventional music analysis. Not imported or vendored.
- NumPy and SciPy provide numerical kernels, FFT correlation, Welch PSD and assignment; installed dependencies retain their own licenses.

## v0.1 limitations / historical milestone

No pretrained semantic knowledge, open-ended sound reasoning, masking perceptual score, spatial depth reasoning, robust time-stretched fingerprinting, multi-label source separation, real-time capture, or human-level listening is claimed. Stereo measurements retain channels, but template matching currently downmixes to mono, so anti-phase sounds may fail. Clipping metric is near-full-scale samples, not proof of distortion. Pitch estimator is for tonal/mostly monophonic material. BPM is a periodicity candidate, not a reliable beat grid. Alignment uses expected contact timestamps as targets, not evidence of what was heard or seen. Missing reference files are flagged separately. No superiority over Qwen has been measured. Next: actual project sound library, held-out mixes, time-stretch and EQ-robust matching, multi-label temporal CNN, live MCP verification, and comparison on blind clips against Qwen Omni Flash.

The attached handoff described 22 events at 60 fps. It was used only as the design target; actual video/audio was not available in this build. A final contact at 13.5333s may be at the exclusive end of the stated 812-frame clip; negative first SFX start also needs editor-side validation.
