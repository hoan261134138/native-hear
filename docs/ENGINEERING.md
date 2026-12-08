# v0.2 implementation plan
No downloads, no pretrained weights. Original implementation; upstream source reviewed for algorithmic ideas, not vendored.
1. Test signed stereo reference matching, resampled variants, overlapping known effects and silence. Implement bounded greedy residual pursuit with per-channel gain fitting and explicit uncertainty.
2. Test multiresolution spectral novelty and harmonic/percussive reconstruction. Implement frequency-domain analysis using SciPy.
3. Test local multi-label temporal classification including simultaneous tones and untrained abstention. Implement frame-based compact neural model with local data only, independent sigmoid heads, context, and JSON serialization.
4. Integrate file/CLI/MCP interfaces, verify full suite, record gaps. No live capture or actual CapCut render supplied.

## Recorded outcomes
- Initial missing-module red run, then implementation. Anti-phase fixture exposed residual DC from mean-subtracted template; removed that subtraction. Initial 23-test suite passed afterward.
- Integration red run failed on missing three functions; added them and verified 26 tests.
- Cache red run failed on missing cache option; added bounded precomputed FFT spectra. Rate consistency test already passed before canonical resampling; no claim of regression coverage for that change.
- Final fresh verification: 28 tests, 0 failures. Long synthetic benchmark exact reference occurrences 22/22, 0 extras, 0 misses. Before cache 4.0124 s, after cache 2.4893 s in this environment (single run each, not statistically rigorous). Real audio, Windows and MCP transport remain untested.
