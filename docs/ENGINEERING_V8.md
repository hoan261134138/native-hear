# Engineering v0.8

- Eight new unit/integration tests; 104 cumulative tests pass. See verification_v8.log and red_v8.log.
- Trainable 2D log-mel/PCEN-style CNN, frequency preserving projection, temporal attention, 96-dimensional embeddings, supervised contrastive objective, time-frequency masking and noise regularization.
- Validation controls checkpoint selection and temperature scaling; separate calibration split controls prediction set threshold. Test data not used by either stage. Source IDs and decoded PCM hashes checked across splits. Conformal coverage requires exchangeability; no out-of-domain guarantee.
- Synthetic smoke test uses distinct tone-plus-noise recordings. No real-world accuracy or performance claim. The earlier v0.7 real-data result remains the latest measured real-audio result.
- Local MCP subprocess successfully invokes the v8 classifier; Windows hardware and ChatGPT native audio consumption not verified. Windows PyTorch installation and real-data training still required. No package or weights deployed to the user's PC in this round.
- Source-only archive, no model arrays, training audio, credentials or binaries. Installed dependencies are external.
