# NativeEar v0.5 — integrated source-only CapCut audio review toolkit

An independent update to v0.4. This is a **task-specific acoustic analyzer and locally trainable model**, not a trained general audio-language model. No pretrained weights, bundled training audio, automatic model downloads, cloud inference, desktop control or CapCut project changes. The existing neural encoder, fingerprint retrieval, local training and separator remain available. This version integrates review, media decoding, stream input, optional Windows loopback and preference learning.

## Start on Windows

Extract to a new directory, for example `D:\tools\NativeEar-v0.5`. Use Python 3.11 or 3.12 (64-bit) recommended, and installed FFmpeg/ffprobe on PATH for non-WAV media. From that directory in PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -Neural -Mcp -Capture -Verify
```

The installer downloads Python packages only (including optional CPU PyTorch, MCP and PyAudioWPatch); it does not download pretrained model weights, record audio, or change persistent execution policy. Omit optional switches for a smaller install. This PowerShell setup has not been run on Windows here. No installer or Python dependency packages are bundled. The current container verified Python 3.13 with already installed numerical libraries, PyTorch and FFmpeg.

## Review an actual CapCut export

Copy `examples/assets.example.json` to `assets.json`, replacing all placeholder paths with your actual authorized source SFX. The map's keys must match the handoff's `sfx_asset_key` values. WAV, MP3, MP4 and other local FFmpeg-supported media are accepted; non-WAV decoding is capped, first audio stream only, native mono/stereo sample rate 8–192 kHz. For video, audio stream time zero may not equal visual time zero: verify container and editor timestamps first.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py nativeear_v5.py review 'D:\path\before.mp4' --assets assets.json --handoff 'D:\path\capcut_master_handoff.json' --out before-review.json
& $py nativeear_v5.py review 'D:\path\after.mp4' --assets assets.json --handoff 'D:\path\capcut_master_handoff.json' --out after-review.json
& $py nativeear_v5.py compare before-review.json after-review.json --out comparison.json
```

Use `--fingerprints` to add modified-sound hypotheses and `--model local-events.npz` to add locally trained semantic labels. Optional `--music aligned-music.wav` fits a bounded channelwise gain to the caller-supplied aligned music waveform and reports residual and spectral-overlap proxies. It does not prove stem isolation. No input or existing report is overwritten by v5 CLI. The older training scripts retain their historical behavior.

Observations are calculated without the intended event timeline. The audit then assigns same-reference detections to expected contacts one to one within a 250ms search collar; a one-frame discrepancy threshold uses declared FPS. Contact times use supplied transient offsets adjusted for playback rate. `unmatched_expected` is a review flag, not proof of absent audio. `unassigned_hits` are candidate extra events. `boundary_truncated_reference`, `outside_recording`, and `reference_unavailable` are explicit non-confirmation states. Frame index 812 in an 812-frame zero-based video is out of range. The supplied handoff also contains a first reference that would start before time zero. The assistant must verify these visually/editor-side; no automatic changes are performed. `compare` requires identical expected IDs, times, offsets, assets and FPS.

## Continuous audio input

### Existing capture bridge

Send interleaved signed little-endian 16-bit PCM to the stdin of:

```text
python nativeear_v5.py stream --sample-rate 48000 --channels 2 --assets assets.json --block 0.75
```

Use a binary-safe producer (not Windows PowerShell 5.1's text pipeline). Each output line is independent JSON with absolute sample counters, finalized interval and known-reference detections. The rolling window has left context and lookahead to cover reference duration, uses a half-open ownership interval, and retains a bounded amount of PCM. The default stream searches exact playback speed; `--rate-variants` opts into 0.85/1/1.15x. Stream refs are limited to 5s. The original 3.5062s gunshot is supported but introduces at least 3.57s of lookahead; trim it explicitly and adjust its contact offset for lower latency. Streaming analysis is reference/DSP-based, not the full neural/fingerprint review. Finite input EOF flushes remaining windows. PCM must be contiguous; a source with dropped samples must abort/restart with explicit clock metadata. Sample clock is relative to capture start, not the CapCut timeline. Overlap-window estimates can differ from full-clip review.

### Optional native WASAPI loopback

This captures **all audio on the selected Windows speaker endpoint**, not just CapCut. Close unrelated audio apps, use only with explicit permission, and opt in manually. No microphone recording, upload or raw audio output. The adapter uses a bounded callback queue; capture discontinuity/overflow aborts rather than inventing timestamps. Hardware/silence behavior is unverified here. Output is JSONL only; stopping with Ctrl+C discards unfinished windows.

```powershell
& $py capture_windows.py --capture-system-audio --seconds 15 --block 0.75 --assets assets.json
```

Use short, explicitly trimmed references for low-latency streaming, or omit `--assets` to observe unlabeled attacks. Capture is not launched via MCP. See the existing Native Hearing Bridge for application-specific playback and timeline anchors.

## Local learning

No learned weights are shipped. Use owned/authorized audio, labeled event intervals, separate source families and independently annotated test clips. The v3 dataset generator creates procedural mixtures; the v4 training module learns from local files. A complete general-purpose semantic model cannot be obtained by source code alone.

```powershell
& $py nativeear_v3.py dataset sources.json dataset --count 100 --duration 4 --seed 17
& $py nativeear_v4.py pretrain dataset/train.json encoder.npz --epochs 20
& $py nativeear_v4.py train dataset/train.json local-events.npz --encoder encoder.npz --epochs 40
& $py nativeear_v4.py evaluate dataset/test.json local-events.npz --tolerance 0.016667
& $py nativeear_v5.py review 'D:\path\render.mp4' --assets assets.json --model local-events.npz --handoff 'D:\path\capcut_master_handoff.json'
```

Read `docs/README_v3.md` for source manifest format and `docs/README_v4.md` for training, separation, and model persistence. Do not use synthetic results as real-world accuracy or tune on the final test set. The neural component has a closed label vocabulary and a heuristic unfamiliar-audio rejection mechanism. Its scores are not calibrated.

## Learn editing preferences

Create pairs of recordings of the same edit with independently chosen preferred/rejected versions, using `examples/preferences.example.json` as a format. At least 3 pairs mechanically required; use many diverse pairs, including cases where louder is worse, and separate unseen validation pairs. The model learns an eight-feature linear ranking. It does not measure subjective cinematic quality or understand emotion. Identical feature pairs are rejected; compare abstains when feature differences are small or outside its observed range heuristic.

```powershell
& $py preferences.py train pairs.json local-preferences.json
& $py preferences.py compare version-a.wav version-b.wav local-preferences.json
```

## MCP

Install optional MCP SDK (`setup.ps1 -Mcp`), then run `python bridge.py` with your MCP client. An example absolute-path stdio config is in `examples/mcp-config.example.json`; adapt to the actual client and paths. Existing five review tools are preserved. New read-only tools: `integrated_audio_review(media, assets_manifest?, handoff?, model?, aligned_music?, fingerprints?)` and `compare_audio_reviews(before,after)`. The MCP SDK was not present in the development environment, so only Python callables and CLI subprocess transport were verified; actual MCP handshake remains unverified. Tools accept local paths, so expose only to trusted callers and grant access only to authorized files. No edit, shell or automatic capture operation is exposed.

## Validation and limitations

- `python -m unittest discover -s tests -v`: full suite (optional PyTorch needed).
- `python benchmarks/workflow_v5.py`: synthetic before/after and 48 kHz stream test. No test audio or weights saved. Recorded output in `benchmarks/workflow_v5.json`.
- Batch review limited to 20 seconds, <=20 references, individual assets <=10 seconds. Full transformed matching may be slower than realtime. The synthetic stream with short exact references is faster, but runtime changes with reference length, variants, CPU and scene complexity.
- No real CapCut media or Windows device was available in this development environment. No visual contact verification, open-ended audio language model, fully unsupervised MixIT training, or human-equivalent hearing established. No Qwen Omni Flash head-to-head result. Production quality requires authorized real-world audio and independent annotation.
- Original code with upstream concepts/dependencies documented in prior source reviews and `docs/ENGINEERING_V5.md`. No downloaded weights or vendored source in this update.
