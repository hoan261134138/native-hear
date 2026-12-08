# NativeEar v0.4: neural hearing engineering

## Design and source provenance
Independent implementations; no downloaded weights or vendored upstream code. Prior GitHub inspections documented in SOURCE_REVIEW*.md. The compact depthwise residual temporal CNN is inspired by EfficientAT (MIT), SSAST (BSD-3-Clause), and general temporal convolution techniques. Masked prediction and contrastive learning draw on published concepts in SSAST and AudioMosaic (MIT; repository identified during prior research, not a reproduction). The separation model is an original magnitude-to-soft-mask network, inspired by Asteroid (MIT) and standard STFT masking; it is **not** Conv-TasNet. The small exact MixIT assignment loss is inspired by Google Sound Separation (Apache 2.0); no actual unsupervised separator training pipeline is wired to it. Sound-event boundary metrics use one-to-one assignment with both onset and offset collar. Preference learning uses a simple pairwise logistic ranking objective. No new third-party code copied. PyTorch is an optional library dependency and has its own license.

Links:
- https://github.com/fschmid56/EfficientAT
- https://github.com/YuanGongND/ssast
- https://github.com/HanxunH/AudioMosaic
- https://github.com/asteroid-team/asteroid
- https://github.com/google-research/sound-separation/blob/master/models/train/mixit.py
- https://github.com/fgnt/sed_scores_eval

## Observed results and failure analysis
See benchmarks/learned_v4.json for the final synthetic benchmark, verification_v4.log for the 57-test run. Initial synthetic noise negatives produced 66 spurious intervals in 8 clips before the rejection gate. A strict framewise gate removed them but fragmented real intervals; its 50 ms event F1 fell from 0.871 to 0.787. The final interval-level gate preserved more events while retaining zero false detections on those same 8 development negatives (50 ms F1 0.867). These negative clips informed gate design and therefore are development data, not independent evidence of robustness. Gate uses a nearest-reference frame distance with heuristic radius and allowed rejected-frame fraction, not calibrated uncertainty. Further external tests essential.

The neural model recognizes a fixed set of locally trained labels. It has no natural-language decoder, general semantic knowledge or demonstrated human-equivalent hearing. The tiny procedural task separates low/high tones; it is much easier than mixed music and cinematic effects. Source separation uses local aligned source training; evaluation on simple disjoint-seed tonal mixtures is not evidence of realistic separation. Model inference works on 16 kHz acoustic features; original 48 kHz waveform should be retained for existing precision tools. GroupNorm and symmetric convolution use context on both sides, so this is not a causal streaming network. Window generator is offline, not a WASAPI capture or continuous inference service. Preference ranking and MixIT are tested utility functions, not complete application workflows.

## Next validation required (real inputs)
- Use owned/authorized SFX and music, split original recordings by family before augmentation. Include real backgrounds, no-event clips, unseen effects, strong/weak impacts and multiple overlapping events. Use separate training, calibration and final test sets. Never tune on final test.
- Record CapCut exports and isolated stems with unchanged timing. Compare known-reference and learned event results to independently annotated video frames. The handoff is expected timing only.
- Test perceptual preferences using independently labeled A/B mixes, then calibrate uncertainty and assess precision/recall, false alarms per minute and event-boundary errors at 16.67/50/100 ms.
- Verify MCP handshake with actual client and continuous local capture. Benchmark latency and RAM on Ryzen 5 5500U, not this development environment.
- If comparing against Qwen Omni Flash, use identical blinded audio, scoring rules, and source-disjoint test examples; no superiority claim is justified yet.
