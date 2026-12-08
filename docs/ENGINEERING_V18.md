# NativeEar v0.18 — N5 local-first optional advisory integration

## Decision policy
Actual measured evidence and deterministic verification gates take precedence. The primary engineering agent leads architectural choices using the full project history; Jev is an optional reviewer, not a domain-specific trained NativeEar model. No evidence establishes its superiority for this project. Neither model's confidence establishes correctness. No extra API call was made for this release. No training, model downloads, data selection, or live editor writes occurred.

## Implementation
- `advisory_v18.py`: versioned, deterministic read-only timing diagnostic router. Accepts the v13 timing plan or timing verification report; validates known decision and event status enums, bounded counts and finite numeric evidence; rejects internally contradictory timing-pass and shift reports. A caller-supplied report is not authenticated measurement evidence. It does not execute or approve an edit.
- Mandatory local diagnostic and original local decision are immutable. Optional Jev advice can only add a second read-only check after a local timing-pass candidate. It cannot replace the local check, upgrade a failed gate, or establish semantic hearing. Model confidence >=0.8 and assigned probability >=0.8 are conservative advisory routing criteria, not calibrated sound or engineering accuracy.
- Fixed minimal outbound schema: aggregate event counts, issue count, unassigned count, max absolute error, declared timing uncertainty and frame tolerance; fixed four-choice question. No raw waveforms, file paths, asset labels, event identifiers, report free text, or private-media hashes. Request and full report digests remain local. The private HTTPS worker revalidates the same allowlist; no redirects, retries or arbitrary host/model. Optional CLI paid call uses the caller's `OPENROUTER_API_KEY` environment variable, never prints it, and has a 20s subprocess deadline and 64KiB response bound. No automatic charge on normal MCP calls. Transport failure falls back locally; a failed network response might still incur cost.
- Response parser accepts only the pinned Jev 1.14 alias/date and TypeSafe provider, exact question and allowed choices, finite bounded probability and confidence values, approximate normalization, and top-choice consistency. External response envelopes must match local report/request SHA-256. Those are stale-response checks, not cryptographic proof of origin or authenticity. No network trust is inferred from imported JSON.
- `route_timing_advisory(report, response?)` is scoped, offline and read-only; optional response path is a caller-provided envelope. It cannot call the paid API. CLI preparation and response import support manual use; `--allow-paid` is explicit per call. Live transport against the provider and Windows credential injection remain unverified; the prior architecture consultations were separate scripts, not this implementation.

## Example
`python advisory_v18.py --root D:\review timing.json` (local only)

`python advisory_v18.py --root D:\review timing.json --prepare` (prints the redacted request plus local envelope bindings; transmit only `request` if using a separate client)

`python advisory_v18.py --root D:\review timing.json --response response-envelope.json` (offline imported advice; envelope contains `request_sha256`, `local_report_sha256`, `response`)

`python advisory_v18.py --root D:\review timing.json --allow-paid` (optional; caller must explicitly supply credential via environment, not command line; sends only the bounded summary). The earlier protected Windows key is not automatically read by this toolkit.

## Verification
16 new non-training checks: redaction, offline route, immutable local gates, additive diagnostics, weak confidence, stale response, unknown action, NaN, contradictory gate, explicit paid consent/missing key, mock timeout, mock success, worker-side redaction, fixed request contract, mock HTTP redirect rejection, actual isolated MCP subprocess. No model fitting. Cumulative run interrupted after 96 passing checks; 95 complete earlier checks retained and v15–v18 rerun individually (16+13+14+16). 154 distinct checks passed. See `verification_v18.log`. Network tests mocked; no charge or API success claimed for new transport. No Windows deployment or real acoustic benchmark in this release.

## Next
N6 should prioritize the native hearing dependency graph, request-scoped transform cache with exact parameter matching, model capability contracts, complete source-only tokenizer/audio-text and separation interfaces. N7 final Windows deployment, resource profiling and actual host/AV verification. Training remains deferred. No claim that this advisory layer improves native acoustic accuracy or latency.
