# NativeEar v0.40 — next-agent handoff

## Workspace and current state

- Repository: `/tmp/native-hear`
- Branch: `copilot/nativeear-v040-pcm-reuse`
- Baseline commit: `1b6b38fd85016ebaa92d1e4cd96e04522ca52991`
- v0.40 changes are **uncommitted**. Preserve them; do not reset, overwrite, commit, or push without authorization.
- The temporary `.venv` and Python cache directories were removed after verification. Recreate dependencies from the existing requirements file only if needed.

## Latest work

Added deterministic, reference-based temporal acoustic similarity in `acoustic_similarity_v40.py` and integrated it into the scoped `retrieve_similar_audio` path in `retrieval_v12.py`. It combines native-rate 32-band temporal structure, global duration normalization, gain-normalized spectral profile, and optional stereo balance. Retrieval preserves the legacy `distance` field and ranks using the additional `combined_distance`. This is acoustic resemblance against supplied references, not semantic recognition or calibrated confidence.

Focused coverage is in `tests/test_acoustic_similarity_v40.py`; retrieval compatibility is also covered by `tests/test_v12_no_training.py`. Benchmark source and latest JSON are `benchmarks/acoustic_similarity_v40.py` and `benchmarks/acoustic_similarity_v40.json`. On the constructed eight-pattern/four-transformation task, combined ranking scored 32/32 versus 28/32 for the prior global descriptors. The latest eight-reference comparison-helper latency was 13.9 ms median / 14.7 ms p95 on Linux; this is not full retrieval latency or a Ryzen measurement.

The cumulative v0.40 work also preserves PCM backing reuse, the mono 16 kHz frontend shortcut, exact spectral-grid reuse, and optional complex-phase onset evidence. No model weights, datasets, training, optimizer updates, commits, or pushes were used.

## Verification

The last run of:

```text
.venv/bin/python verify_no_training.py --base-only
```

passed **174 tests**, with **4 FFmpeg-dependent skips** because FFmpeg was unavailable. The refreshed benchmark JSON was validated, and `git diff --check` passed. The working tree includes all accumulated v0.40 edits; inspect with `git status --short` before further changes.

## Important references

- Full implementation notes, limitations, and remaining gates: `docs/ENGINEERING_V40.md`
- External-source research, licenses, and adoption decisions: `UPSTREAM_SOURCES.md`
- Current project status: `PROGRESS.md`
- Active backlog and roadmap: `IMPROVEMENT_BACKLOG.md`, `docs/MASTER_ROADMAP.md`
- User's original source-only engineering requirements were provided in the prior conversation; do not acquire weights/checkpoints/datasets, train or fit models, add cloud dependencies, or modify original CapCut projects.

## Recommended next work

1. Inspect the complete current diff and preserve all existing uncommitted changes.
2. Continue the open roadmap gates, especially seam-equivalent streaming, same-decode timestamp association, and bounded-memory chunk-aware integrated review.
3. Treat the similarity benchmark as synthetic-only. Before claiming broader quality, add independently designed synthetic families and, when authorized local references are available, real-audio retrieval evaluation.
4. Measure end-to-end workloads on Windows 11 / Ryzen 5 5500U before making target-hardware performance claims.
5. Keep experimental phase evidence optional until controlled event-detection quality demonstrates a benefit.
