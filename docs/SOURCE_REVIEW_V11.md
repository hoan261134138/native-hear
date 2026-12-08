# Upstream source review — v0.11

Actual source excerpts inspected through GitHub in this round; blob SHA identifies the observed content. Independently implemented concepts, no vendored source or pretrained model artifacts. No claim of reproducing full upstream algorithms or performance.

| Source | Blob SHA | Engineering use |
|---|---|---|
| [madmom beat tracking](https://github.com/CPJKU/madmom/blob/main/madmom/features/beats.py) | `c20e73f2859e41593025585ec29a1bd1f8fb0be3` | Local tempo hypotheses; no upstream DBN, neural weights or code copied |
| [librosa beat tracking](https://github.com/librosa/librosa/blob/main/librosa/beat.py) | `d7839ae0bf3f1e8006aa04c5cdf4b884dae62412` | Dynamic-programming beat path concept; independent observed-peak path |
| [pyloudnorm meter](https://github.com/csteinmetz1/pyloudnorm/blob/master/pyloudnorm/meter.py) | `7244b6ca19e00acd9512981aff9accc957a8e57e` | K-weighted absolute/relative gate concept, independent implementation |
| [libebur128](https://github.com/jiixyj/libebur128/blob/master/ebur128/ebur128.c) | `c72b30dbed9828da1ad0d5704045315e4fca2ea5` | Interpolated peak and block state inspection; no C library bundled |
| [SciPy signal tools](https://github.com/scipy/scipy/blob/main/scipy/signal/_signaltools.py) | `d60cabc7a7c00cb6b4284f16af4008c6d7989a7d` | Existing SciPy dependency for correlation and polyphase resampling |

Additional independent code uses general GCC-PHAT, harmonic/percussive median masks, ERB-scale neighbor energy spreading and decay concepts. The latter is not a standards-based masking model. Licensing for further copying must be reviewed separately; no copied upstream code is included in this batch.
