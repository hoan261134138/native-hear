# v0.3 implementation and validation record
Plan: preserve v2, test and implement fingerprint retrieval with independent rate/pitch variations; add source-disjoint dataset generation, masked representation learning and quality proxies; expose through existing file-based interface; validate whole suite and benchmark stress fixtures. No downloaded or bundled weights.

- First red run failed on missing module, then 9 initial tests passed.
- Second red run failed on missing v3 integration module; implementation produced 12 passing tests.
- Short transform test exposed STFT overlap error for 12-sample input; fallback implemented. Duplicate split guard tested independently.
- Full fresh suite: 42 tests passed. Logs included. Existing 28 tests unchanged.
- Stress benchmark: 18 procedural transformed-reference cases, 17 top-1 within 50ms (9/9 tonal, 8/9 noise), 1 EQ noise case failed; exact variants included in the search. No real render, no actual Qwen benchmark, no Windows measurements.
- Design decisions: keep new fingerprints separate from waveform-confirmed alignment; no automatic correction; preserve v2 CLI; choose small NumPy masked encoder over large randomly initialized transformer for CPU experimentation. It is not fused into semantic classifier yet. Contrastive learning, learned source separation, calibrated quality perception, live MCP integration remain future work.
