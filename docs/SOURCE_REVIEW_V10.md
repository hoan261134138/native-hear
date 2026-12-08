# Upstream code inspection, v0.10

Source inspected through GitHub in this turn. All new code independently written; no upstream code or pretrained weights copied into this release. Source blob SHA identifies inspected code. Architectural inspiration is not equivalent to implementing the original full models.

| Source | Inspected blob SHA | Engineering use |
|---|---|---|
| [SincNet dnn_models.py](https://github.com/mravanelli/SincNet/blob/master/dnn_models.py) | 83c231536313e10bdb02fcb346727b55de1698f4 | Bounded trainable frequency parameters; implemented Gaussian spectral bank instead of time-domain sinc convolution |
| [LEAF frontend.py](https://github.com/google-research/leaf-audio/blob/master/leaf_audio/frontend.py) | ab60721631ac1fcb6291dac2be6331a931e38edd | Learnable front-end concept; not LEAF replication |
| [Fairseq vector quantizer](https://github.com/facebookresearch/fairseq/blob/main/fairseq/modules/kmeans_vector_quantizer.py) | 1015c389995d16e433d08303e3f37ce6f29653da | Discrete codebook assignments; independent cosine codebook implementation |
| [Fairseq wav2vec2](https://github.com/facebookresearch/fairseq/blob/main/fairseq/models/wav2vec/wav2vec2.py) | 0faba77f8be8e5acfc9358972606714ee2da5da6 | Masked context objective; no pretrained speech network, no wav2vec2 reproduction |

Earlier rounds inspected MAPIE calibration and Asteroid/MixIT source. Batch E uses independent threshold and binomial statistical formulas; Batch F extends the earlier NativeEar separation network and MixIT assignment objective. No code from those sources was newly vendored. No claim that these objectives reproduce published performance.
