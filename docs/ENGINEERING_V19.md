# NativeEar v0.19 — N6: maximum native processing integration

## Scope
Source-only coding and non-training validation. Preserve native PCM and all requested analytical stages. No pretrained downloads, dataset selection, real-audio comparisons, optimizer updates, paid API calls or CapCut mutations.

## Implemented
- Request-local typed dependency records and demand-driven execution of registered stages, with memoized results, explicit missing/cycle errors and per-stage wall time. The review still runs all previously required base stages. Optional branches are registered when their prerequisites are provided, not automatically skipped to improve benchmark scores.
- Exact immutable array cache with explicit transform key, sample rate and PCM identity, capped at 32 MiB retained transform data by default. This is not a memory cap for the entire graph, input buffers or model intermediates; OS worker limits remain independent. No reuse across different recordings or requests.
- One main PCM decode; bytes-backed read-only native PCM. Channel-preserving 16 kHz resampling shared by impact and masking. One mono selection and 16 kHz resample shared by spectral, ERB auditory, neural and acoustic-token frontends. Preserve original silence gate, model-specific normalization floors, windows, FFT settings and precision. No quantization or reduced-quality profile introduced.
- Optional audio-text dual encoder (bounded vocabulary, temporal convolution, pooled normalized embeddings) and symmetric multi-positive objective, explicit local NPZ loader and candidate ranking. Similarity scores are not calibrated and cannot become verified sound labels. No model artifact shipped; no semantics claimed from initialized parameters. Text tokenization is deliberately simple and bounded; multilingual and open-ended question answering are not established.
- Fixed-teacher masked-waveform prediction objective for acoustic token learning; no optimizer or automatic fitting. The teacher and codebook must be supplied, the teacher must be frozen, and masking occurs before the student encodes the waveform. This is an objective interface, not a complete pretraining pipeline.

## Usage
Existing full review:
```
python nativeear_v14.py --root "D:\review" review clip.wav --profile full
```
Report includes `dependency_graph`, `transform_cache`, and explicit `acoustic_language` availability. The optional CLI uses a scoped JSON array of 1–32 unique text candidates:
```
python nativeear_v19.py --root "D:\review" clip.wav candidates.json
python nativeear_v19.py --root "D:\review" clip.wav candidates.json --model alignment.npz
```
MCP `rank_audio_text_candidates(media, candidates, model?)` behaves the same, stays offline and read-only. No model means `checkpoint_required`; supplied model produces `unverified_candidate_scores` with `label: unknown`. The NPZ format is `nativeear-audio-text-v19`, `origin: local`, `dim`, `bands`, `vocabulary` beginning with `<pad>`, `<unk>`, and exact `state_` tensors. There is no automatic training or model download.

## Verification
`verification_v19_final.log`: 166 tests passed, including 12 new. Tests include fixed, randomly initialized model artifacts for forward-path and shape checks only; no fitting or optimizer updates. Exact original frontend equality at 16, 44.1 and 48 kHz on mono, anti-phase and near-silent inputs, exact impact/masking parity, and combined checkpoint path matching original predictions. Graph/caching failure and bounded retention checks; optional alignment loader rejects missing tensors. Previous check groups rerun in the final suite.

`benchmarks/profile_v19.py` and `.json`: 48 kHz synthetic stereo, alternate execution order, one warmup and five measured runs for each path. 2-second frontend median: 46.73 ms original vs 30.58 ms shared (1.53x). 8-second frontend median: 159.99 ms original vs 95.50 ms shared (1.68x). Exact output equality. Measures four frontend computations only, not full analysis, actual speech/sound recognition accuracy, or Windows laptop performance.

## Remaining gates
Complete end-to-end Windows deployment, actual capture/render and editor host integration; strict real hardware profiling; broader FFT reuse only after proving mathematical equivalence; full tokenizer pretraining driver and later training/calibration/real semantic validation. No training authorized this phase. Full review currently retains stage outputs for the request; total memory is not bounded by the transform cache alone. No claim of human-equivalent hearing or universal speedup.
