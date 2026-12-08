# Jev 1.14 — quality-preserving native audio architecture review

Actual OpenRouter decisions API call from the user's Windows device, authorized by the user. Returned model `typesafe/jev-1.14-20261014`, provider TypeSafe, request `gen-dec-1796687584-h2qdzxTy27CUIZ1PQp5Q`. 3,148 input tokens, 488 output tokens, actual cost USD 0.000132216, elapsed 1,183 ms. Raw request/response are stored on the user's PC at `D:\tools\NativeEar-real-bench\jev-review\performance_request.json` and `performance_response.json`. Credential, media, dataset records, and private code were not included in the advisory payload. The credential was used only to authenticate the API call. NativeEar still runs offline by default. No training/data decisions were requested.

## Decisions returned (options supplied by the assistant)

| Question | Chosen option | Assigned probability |
|---|---|---:|
| Architecture | Typed bounded dependency graph with shared immutable audio and exact transforms | 1.00 |
| First optimization | Decode once, share unchanged native PCM | .97 |
| Second optimization | Reuse identical transforms with exact parameter matching | .91 |
| Quality gate | Profile against reference implementation; compare output parity | 1.00 |
| Polyphonic fusion | Preserve separate observations and provenance in a candidate graph | 1.00 |
| Maximum native quality | Full applicable profile, explicit prerequisites; no silent stage or precision reduction | 1.00 |

## Urgency scores (0–4)

| Work | Score |
|---|---:|
| Evidence provenance and uncertainty | 3.36 |
| Shared decode | 3.34 |
| Profiling and numerical parity | 3.32 |
| Native capability completeness | 3.28 |
| Exact/vectorized CPU kernels | 3.27 |
| Typed capability architecture | 3.20 |
| Demand-driven stages with explicit completeness | 3.17 |
| Exact shared transforms | 3.07 |
| More disconnected models | .24 |
| Unbounded all-core parallelization | .10 |
| Default quantization/downsampling without validation | .05 |

Scores are advisory choices, not empirical probabilities of project success. Candidate options and wording were authored by the assistant, so the review is not an exhaustive independent search. No direct audio hearing by Jev is claimed.

## Engineering policy adopted

Keep native input sample rate and precision unchanged relative to the baseline. Retain model-specific frontend resampling; do not silently substitute one feature representation for another. Use a request-local immutable PCM buffer and reuse identical full-mix novelty computations; independent residual/stem transforms must still be computed. Add explicit full-capability profile and expose missing inputs. Compare older report fields before accepting optimization. No default quantization, no blanket downsampling, no unbounded all-core parallelism. Future optimized kernels require parity and resource measurements on the target PC. Native capabilities first, performance improvements second, and unsupported semantic assertions never treated as success.
