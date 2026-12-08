# v0.9 source review

Actual source retrieved and inspected via GitHub. All added code is independently implemented; upstream source files were not vendored. No checkpoints fetched. Research inspiration is not a claim that the full algorithm/model was reproduced.

| Source | Blob SHA | Engineering use |
|---|---|---|
| https://github.com/detly/gammatone/blob/master/gammatone/fftweight.py | da5cd5a8e95aeb0f37796335d387bdc4479d99ca | FFT-weighted auditory bank concept; upstream header BSD-3-Clause |
| https://github.com/detly/gammatone/blob/master/gammatone/filters.py | 3db723514910d16feff37067366f4846a62b9eb0 | ERB-spaced centers and bandwidth concept; upstream header BSD-3-Clause |
| https://github.com/kymatio/kymatio/blob/main/kymatio/scattering1d/core/scattering1d.py | b10a8e50ae034ae8571637f2d1179301bc055f1e | Cascaded modulation and modulus concept; our descriptor is not exact scattering |
| https://github.com/jakesnell/prototypical-networks/blob/master/protonets/models/few_shot.py | cf1227d8f0db7f37104ef06e5cb08676e321fb1f | Distance-based class memory concept; our method uses top-three exemplars, not episodic ProtoNet training |
| https://github.com/KevinMusgrave/pytorch-metric-learning/blob/master/src/pytorch_metric_learning/miners/batch_hard_miner.py | 7e5d1d582e30d152b0da1be8592d9fd36d55c09a | Hard-positive and hard-negative mining concept |
| https://github.com/KevinMusgrave/pytorch-metric-learning/blob/master/src/pytorch_metric_learning/samplers/m_per_class_sampler.py | 51a22c416bd69becc989b329115a2a80c08a8587 | Class-balanced training concept |
| https://github.com/pytorch/audio/blob/main/src/torchaudio/transforms/_transforms.py | 36f7ecc1ccc5025f073332c3ba735c751a7bbca3 | Acoustic transform research; no new dependency or copied code |

Other source ideas retained from v0.7/v0.8: scikit-learn kernel ridge and temperature scaling, MAPIE conformal sets, PANNs attention, MobileNet depthwise convolution. See earlier source review logs. License details not independently re-audited for all research-only repositories; no code vendored.
