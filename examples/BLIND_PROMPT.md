# Blind sound event evaluation prompt

Use only the supplied audio. The evaluator supplies the permitted label vocabulary separately, identical for all systems. Identify each audible event of those categories, including overlaps and repeated events. Do not infer events from filenames or presumed visuals. If no target sound is supported, return an empty events list. Times are seconds relative to the beginning of each supplied recording. Give onset and end for each event, not an estimated video contact. No extra labels or prose in the prediction file. Unknown sounds can be omitted from this closed-vocabulary event task; a separate open-set evaluation is necessary.

Return one JSON array with one object per supplied ID, in this schema:

```json
[{"id":"opaque-id","events":[{"label":"punch","start_s":0.6,"end_s":0.82}]}]
```

Do not receive the private key or expected CapCut timeline. Do not use any filename or metadata as sound evidence. Use the same allowed labels, audio and scoring criteria across comparison systems. A benchmark administrator must verify whether the host actually processes supplied audio; a model without audio access should explicitly abstain, not guess. The administrator records that limitation separately.
