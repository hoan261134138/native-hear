# NativeEar v0.16 — N3 CapCut draft binding and disposable editor transaction

Code-only phase. No model fitting, pretrained downloads, dataset preparation, paid API calls or original-project writes. Development baseline v0.15 remains unchanged.

## Implementation
- `capcut_v16.py`: bounded JSON decoder with duplicate-key rejection and exact SHA-256 revision, explicit source provenance and unlocked clip confirmations, full editor IDs, material ID/path bindings, integer microsecond timeline, version-360000 schema guard, simple audio clip eligibility, locked-by-default behavior, and collision checks (including sequential execution order).
- A supplied measured timing plan and explicit event-to-clip binding are passed through `transaction_v14.propose`. The adapter converts requested shifts into a frame-grid candidate, preserves original and achievable shifts in the output, and rejects uncertainty-plus-rounding error beyond a frame, non-restorable original positions, or shifts that vanish after snapping. Revalidates collision and rollback after quantization. It emits a CapCut MCP `batch` request but never executes it. Project-name prefix is a procedural guard, NOT proof of a clone or exclusive access.
- `verify_documents` compares full parsed draft documents after changing only the requested target start fields. Any unexpected difference causes a rejection. `verify_file` binds the before file to the prepared revision and project ID. Structural equality is not proof of rendered audio/visual timing or subjective quality.
- Three new read-only MCP tools: `inspect_capcut_draft`, `prepare_capcut_batch`, `verify_capcut_draft_change`. CLI `nativeear_v16.py`. No new dependencies. `verify_no_training.py` includes the new test module, including `--base-only`.

## Actual Windows CapCut connector smoke test
The existing CapCut MCP server reported version 0.2.0, installed CapCut 9.9.0.4252, saved version 9.9.0, and confirmed compatibility only with CapCut 8.3.0. `get_timeline` returned shortened IDs and rounded seconds; read-only PowerShell inspection of the original closed timing fixture showed draft schema version 360000, full IDs and integer microsecond fields. The original fixture was a two-second 30 FPS video with a single audio pulse clip. A disposable named copy was created with `duplicate_project`; original draft was not mutated. The following two live connector calls were manually constructed using the observed full ID (the first was the discovery move, the second the same target predicted by the adapter). The complete package was NOT deployed to Windows. No active project was edited, no rendering/export/playback performed.

| Observation | Result |
|---|---|
| Original audio start | 833333 us |
| Requested first target | 753333 us (−80 ms) |
| Actual first target | 766666 us |
| Achievable shift | −66.667 ms |
| Residual relative to requested target | +13.333 ms |
| Audio clip duration | 600000 us unchanged |
| Whole parsed document after substituting exact target start | equal; no other root or nested field changes |
| Undo after first move | original copy's SHA-256 restored exactly |
| Second batch target | 766666 us |
| Second edited draft | identical SHA-256 to first edited draft |
| Second undo | original copy's SHA-256 restored exactly |
| Original project's SHA-256 | unchanged across both moves and undos |

Evidence is retained on user's PC under `D:\tools\NativeEar-real-bench\n3-smoke` (before, after, rollback, snapped, rollback2 JSON). The duplicate `NativeEar N3 Transaction Smoke 20261207` remains present and restored. Private draft bytes and identifiers are not bundled. Connector smoke confirms actual editing transport and the observed 30 FPS snap behavior, not independent audio recognition, adapter deployment, or atomic integration. Frame profile (nearest frame, truncate fractional microseconds) observed at 30 FPS only. Other rates and half-frame tie behavior require testing; exact read-back must reject mismatches.

## Verification
13 new non-training tests pass: exact snapshot, explicit lock, stale revision, material identity, duplicate identity, complex clip, frame quantization, FPS mismatch, uncertainty, disposable name, strict after-state, duplicate JSON and actual isolated local MCP invocation. All 111 prior selected non-training checks passed in the cumulative 124-test run (49.267 s). No model training or dataset benchmark. See `verification_v16.log`.

## Remaining safeguards and gates
The host must independently verify a closed disposable copy, exclusive access, full clip and asset identity (including actual file content), current revision immediately before executing, actual lock state, and independent visual contact/offset/clock evidence. User-supplied confirmation and plan JSON are assertions, not proof of authenticity; path matching is not waveform identity. The CapCut connector has no compare-and-swap revision precondition or atomic edit-plus-render transaction, so automatic commit to live projects is intentionally absent. This adapter does not implement a CapCut draft writer; it only creates a proposed external request and verifies separately captured drafts. Undo on a disposable project can restore concurrent changes, hence exclusive access is required. Strict post-edit comparison may reject benign metadata or reordering; that is intentional. Multi-track/complex audio effects and linked clip semantics remain unverified. Next N4 polyphonic evidence fusion; N5 optional Jev; N6 remaining source-only training interfaces; N7 production release gates. Training remains deferred.
