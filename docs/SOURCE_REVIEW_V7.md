# GitHub source inspection and implementation decisions

Retrieved through GitHub file API in this research round. Independent implementations, no upstream source vendored or pretrained weights fetched.

| Source | Blob SHA | Engineering use |
|---|---|---|
| [YAMNet features](https://github.com/tensorflow/models/blob/master/research/audioset/yamnet/features.py) | 9b1cf7775db8cd29b154a6703da033566284bced | Log-mel analysis at 16 kHz, independent implementation |
| [YAMNet model](https://github.com/tensorflow/models/blob/master/research/audioset/yamnet/yamnet.py) | 06a246b043b09aeaa9cef24838ad386a905ad6c1 | Depthwise separable convolutions for future larger-data model; not added |
| [Librosa spectral](https://github.com/librosa/librosa/blob/main/librosa/feature/spectral.py) | 4e959b528af0354861bc460796a8c6f892bb6aba | MFCC-like cepstra, centroid, flatness, bandwidth |
| [Librosa filters](https://github.com/librosa/librosa/blob/main/librosa/filters.py) | 3bacc4209d4f9162556bf83d6400ab41f1768e2a | Triangular mel filter bank concept |
| [Librosa feature utils](https://github.com/librosa/librosa/blob/main/librosa/feature/utils.py) | 2cdd7aa58279f6e080fb3820169f904daafa960d | Temporal derivative concept; implemented first differences, not Savitzky–Golay |
| [scikit-learn kernel ridge](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/kernel_ridge.py) | e214f69cf12fe6c4cab6830fbb352c82f6c70b6e | Regularized kernel regression with class indicators |
| [scikit-learn pairwise](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/metrics/pairwise.py) | 663acd1ca143492bb5bf4cccba0ece8fd898f6e3 | Gaussian radial basis kernel concept |
| [scikit-learn discriminant analysis](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/discriminant_analysis.py) | 4e883bc45236228eefc383fa7aa4fba3bda8ca7b | Covariance regularization inspected; not integrated |
| [BYOL-A model](https://github.com/nttcslab/byol-a/blob/master/byol_a/models.py) | 31d069379e26b448a086a1fab99e0de51bdf7f39 | Temporal pooling inspiration; no BYOL network or weights used |
| [Audiomentations SNR](https://github.com/iver56/audiomentations/blob/main/audiomentations/augmentations/add_gaussian_snr.py) | b97a2febbe599e283582df74b7b54e109796027b | Future augmentation experiment; not added this round |
| [AST data loader](https://github.com/YuanGongND/ast/blob/master/src/dataloader.py) | e8f29ee5106b9a959a6e1bee55b02562ef0f3829 | Preemphasis and augmentation research; not integrated |
| [Google speech distillation](https://github.com/google-research/google-research/blob/master/non_semantic_speech_benchmark/distillation/models.py) | 547bd70416d0234df76f5e705fffba8697032413 | MobileNet and distillation design inspected; no teacher model or distillation performed |
| [ESC-50 metadata](https://github.com/karolpiczak/ESC-50/blob/master/meta/esc50.csv) | a5e6b65627d6a8a9fe937a112836230bd54b380d | Official folds and source IDs, public data downloaded only to Windows |

New extractor uses a PCEN-inspired local energy normalization and modulation-band summaries; it is not an exact reproduction of PCEN. The algorithm is independently written with NumPy and SciPy. Prefer actual source-disjoint generalization improvements over adding more isolated model architectures. Current test results do not prove superior open-ended hearing, AV synchronization, or perceptual judgment.
