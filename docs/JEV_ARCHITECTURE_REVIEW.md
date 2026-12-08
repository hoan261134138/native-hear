# External advisory review — 2026-12-07

The operator explicitly authorized one paid OpenRouter request using the existing protected Windows credential. The request used `POST https://openrouter.ai/api/alpha/decisions` with model `typesafe/jev-1.14`; the response identified `typesafe/jev-1.14-20261014` from TypeSafe. No training or dataset choices were requested. The state was a textual inventory of NativeEar v0.13, hardware constraints, gaps and authored candidate approaches. No audio files, project source files, private credentials, or training records were transmitted. No credential is bundled. This is a bounded structured-choice review, not a free-form engineering audit or empirical validation.

Actual response: 15 answers, 2,890 input tokens, 472 output tokens, USD 0.00012138 reported cost, 1,633 ms measured request elapsed time. The request and response JSON remain on the authorized Windows PC at `D:\tools\NativeEar-real-bench\jev-review\architecture_request.json` and `architecture_response.json`; the PowerShell runner is `architecture_review.ps1`. The key stays in the existing DPAPI store. The runner is not automatically invoked by NativeEar.

| Candidate workstream | Jev urgency / 4 |
|---|---:|
| Unified evidence orchestration | 3.17 |
| Runtime and resource controls | 3.15 |
| Reversible editor transactions | 3.09 |
| Polyphonic scene analysis | 2.78 |
| Optional decision adapter | 2.05 |
| Tokenizer training-driver source | 1.94 |
| Audio-text alignment source | 1.65 |
| More disconnected features | 0.26 |

First priority: orchestration (0.83 option probability; 0.81 returned confidence). Next after orchestration: transaction (0.92 option probability; 0.90 confidence). For bounded hybrid architecture, typed provenance rather than averaging arbitrary scores, release contract rather than test count, and optional advisory use rather than mandatory remote authority, the model selected each with probability 1.0. It assigned 0.03 to the yes/no proposition that an untrained audio-text encoder could be treated as understanding arbitrary sound-language questions because its architecture compiles. These scores depend on the supplied options and context; they do not prove architecture correctness or project success. Local validation takes precedence.

## Adopted coding order (not a training plan)
1. Unify the existing acoustic review path and dry-run transactions in v0.14.
2. Define checkpoint capability/compatibility contracts, independent input provenance, strict resource budgets, cancellation, process lifecycle and Windows diagnostic smoke tests.
3. Connect the dry-run transaction contract to a real read-only editor snapshot on a disposable project; require revision recheck, explicit clip mapping, verification, rollback and separately authorized mutation. No automatic changes to originals.
4. Integrate temporal event candidates with explicit source identity, overlap, ambiguity and provenance, and retain unknowns.
5. Keep decision advice opt-in, schema-validated and incapable of bypassing local gates. No default external requests.
6. Finish optional tokenizer/audio-text and separation training-driver source contracts without running them. No claim of semantic hearing before later empirical validation.

The actual Jev output was advisory and was not a substitute for source inspection, implementation or testing. This release intentionally does not complete the entire list.
