# Upstream code inspection, v0.2

The following files were retrieved and inspected through GitHub; this project uses independent implementations of published concepts and calls installed NumPy/SciPy. No external source was vendored; no pretrained weights were downloaded.

| Source file | Relevant finding | Implementation |
|---|---|---|
| https://github.com/librosa/librosa/blob/main/librosa/onset.py | spectral flux and phase-residual onset alternatives | multiresolution positive log-spectral change; no phase-residual algorithm yet |
| https://github.com/librosa/librosa/blob/main/librosa/decompose.py | directional median filtering and soft masks | independent harmonic/percussive STFT split |
| https://github.com/scipy/scipy/blob/main/scipy/signal/_signaltools.py | linear correlation valid window and FFT approach | signed stereo matching with bounded FFT cache using SciPy public functions |
| https://github.com/facebookresearch/demucs/blob/main/demucs/apply.py | overlapping inference chunks and time shifts | design inspiration for future streaming; no Demucs network or weights implemented |
| https://github.com/fschmid56/EfficientAT/blob/main/models/mn/model.py | compact convolutional representations and variable duration concerns | design inspiration for future depthwise temporal CNN; current model is frame-context MLP, NOT EfficientAT |
| https://github.com/SamsungLabs/samsone/blob/main/configs/Samsone134M.yaml | Whisper and SmolLM2 initialization | architecture reference only; no weight or code reuse |

Previously inspected licensing metadata: librosa ISC, EfficientAT MIT, TextToAudioGrounding MIT, Beat This MIT. Samsone LICENSE lookup returned 404; no code copied. Demucs and SciPy source licensing not independently re-audited for this version, no vendoring. Attempted Dejavu fingerprint source path returned 404; no claimed implementation or source inspection of that file.

## Next engineering gates

1. Evaluate known assets in user-authorized actual CapCut exports, different SNR, gain, reverb, EQ, pitch-preserving stretch, clipping, overlapping identical effects and unknown effects. Report precision/recall and alignment error, stratified by modification.
2. Build fingerprint candidate retrieval and fine alignment with independent validation; avoid assuming exact sample matching is general semantic hearing.
3. Add time-frequency reconstruction and optional local stem inputs, track-specific ducking analysis; validate against human judgments.
4. Train from locally labeled and unlabeled audio with augmentation, source-disjoint splits, calibration and OOD evaluation. Compare lightweight temporal CNN to current MLP. Implement open-vocabulary acoustic reasoning only with appropriate learned representation and data.
5. Connect to existing capture bridge and benchmark live Windows latency, CPU and RAM; run MCP handshake tests. Benchmark against Qwen Omni Flash using the same blinded clips, without pretending DSP measurements are direct subjective perception.
