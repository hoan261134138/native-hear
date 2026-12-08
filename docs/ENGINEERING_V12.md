# Engineering v0.12: evidence and memory

Code-only batch I/J, no fitting, optimizer steps, real-data tests or model downloads.

- reasoning_v12.py: explicit bounded query intents and measured evidence; distinguishes reference matches, attack candidates, clip classification and unknowns. Counts and times concern supplied reference assets, not arbitrary semantic categories. Unsupported questions abstain.
- retrieval_v12.py: bounded reference ranking combining v7 and v9 descriptor distances. No learned similarity calibration, no fit, no claim of semantic identity. Equal weights are a design choice.
- memory_v12.py: explicit local SQLite ledger, validated observations, idempotent writes, bounded storage, read-only queries and coverage intervals. GapAwareStream resets context at missing samples and marks uncertain boundaries. Not continuous device capture by itself.
- clock_v12.py: affine mapping within independently measured anchors; rejects discontinuity, excessive drift, inconsistent residuals and extrapolation. Residual is not a guaranteed timing error bound.
- nativeear_v12.py and mcp_local.py: CLI and four scoped read-only MCP tools. MCP version 0.12.0, existing legacy protocol range retained.

Verification: 14 new and 53 earlier selected non-training tests passed (67 total), verification_v12.log. Earlier training tests not run. No Windows deployment or CapCut edits. Raw audio is not stored in ledger; explicit input and authorized roots still required.

Jev 1.14 (optional future decision gate): external structured decision service, not native audio input. Could evaluate textual acoustic evidence or route tools; may not override deterministic checks or invent acoustic observations. Do not require external service for core. No provider calls, integration or performance evaluation in this release.
