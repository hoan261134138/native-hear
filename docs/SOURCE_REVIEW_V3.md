# Source review and implementation provenance
The previous research inspected these repositories and source files. This version implements original algorithms using installed NumPy/SciPy; no external files vendored, no checkpoints fetched. Licenses are previously retrieved GitHub metadata, not legal advice.

| Upstream | Idea | Current implementation |
|---|---|---|
| https://github.com/dpwe/audfprint/blob/master/audfprint_analyze.py and audfprint_match.py (MIT) | spectral peak constellations, landmark matching and offset voting | independent quantized hash index and candidate voting |
| https://github.com/JorenSix/Panako (AGPL-3.0) | transformation-tolerant matching | independent explicit pitch/rate variant search, not Panako's invariant algorithm |
| https://github.com/librosa/librosa (ISC) | STFT phase-vocoder principles | original SciPy-based independent pitch and stretch transformations |
| https://github.com/justinsalamon/scaper/blob/master/scaper/core.py (BSD-3-Clause) | randomized labeled mixtures | independent simple stereo generator, exact insertion labels, split guard |
| https://github.com/YuanGongND/ssast/blob/main/src/models/ast_models.py (BSD-3-Clause) | masked acoustic reconstruction | original small NumPy denoising autoencoder; no transformer or SSAST weights |
| https://github.com/csteinmetz1/pyloudnorm/blob/master/pyloudnorm/meter.py (MIT) | perceptual weighting and standardized metering | only broad weighted-energy heuristic; BS.1770 not implemented |
| https://github.com/HanxunH/AudioMosaic (MIT) | contrastive masked representation learning | follow-up research only, no contrastive objective in this build |
| https://github.com/asteroid-team/asteroid/blob/master/asteroid/models/conv_tasnet.py (MIT) and https://github.com/google-research/sound-separation/blob/master/models/train/mixit.py (Apache-2.0) | learned source separation and mixture invariant objective | not implemented |

Prior source review remains in `SOURCE_REVIEW.md`. No GPL/AGPL code was copied. Dependency licenses are retained independently. No claim that these algorithms match upstream quality.
