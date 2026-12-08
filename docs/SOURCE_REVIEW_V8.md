# Additional upstream inspection, v0.8

Retrieved source via GitHub API. Implemented independent code based on techniques, not upstream vendoring, pretrained weights or a reproduction of these models.

| Source | Blob SHA | Engineering use |
|---|---|---|
| [Torchvision MobileNetV3](https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv3.py) | e6239d095ba2a0bb4d85a929540de95be4667d67 | Depthwise/pointwise convolution concept. Original small CNN, not MobileNetV3. |
| [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn/blob/master/pytorch/models.py) | e53e4fdf6dc484a4c294f0cb539bc59e328dcc33 | Learned attention pooling and spectral CNN design. No PANNs weights. |
| [Librosa spectrum](https://github.com/librosa/librosa/blob/main/librosa/core/spectrum.py) | 0d91c424306e1b9712bfde0b3bc76e4638aafe6a | Causal one-pole per-channel energy normalization; independent parameters. |
| [Scikit-learn calibration](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/calibration.py) | 3190fd08e0abdf396dbc40db82bca8b24c02a215 | Temperature scaling via held-out negative log likelihood. |
| [MAPIE classification](https://github.com/scikit-learn-contrib/MAPIE/blob/master/mapie/classification.py) | 1461d1b90923becb9c13b20b34ddde356be1b2ad | Separate split-conformal calibration and finite-sample quantile. |
| [Microsoft BEATs](https://github.com/microsoft/unilm/blob/master/beats/BEATs.py) | ca93e4260f6e4316b56e2ce2bf5953109f765cfe | Transformer patch encoder inspected; not integrated. |

Attempted SpecAugment source file lookup returned 404; not counted as inspected. Implemented simple frequency/time masking independently; no external code copied. Supervised contrastive loss is independent implementation of same-label embedding attraction / other-label contrast. Group normalization replaced batch normalization after the first short synthetic training run failed. No actual source-separation or open-vocabulary extension in this release. No external weights downloaded. 
