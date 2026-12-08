# NE-BRAIN v1.1 — source-only architecture audit

## Status and provenance

This is a local, unreleased engineering slice on `copilot/ne-brain-v1.1`, based on `c08065ce4102a4ffe41c322538228d4fa27112a0`. The `main` baseline remains `1b6b38fd85016ebaa92d1e4cd96e04522ca52991`. No commit, merge, release, or push was made.

The supplied architecture report `NativeEar_Maximum_Intelligence_Architecture.md` was available and reviewed. The requested `NativeEar-ChatGPT-Session-Handoff-2026-12-08.md`, `nativeear_research_handoff.json`, `nativeear_handoff_addendum_2.json`, `capcut edits training.json`, `nativeear_capcut_specialization_data_addendum_v4.json`, `extreme_compression_master_handoff_2026(1).json`, and `START_HERE.md` were not available in the checkout or supplied attachments. No findings are attributed to those missing documents.

Status labels distinguish implementation from learned capability:

- **CODE+SMOKE**: source and deterministic synthetic contract checks pass.
- **SOURCE ONLY**: architecture/objective contracts exist, but required optional forward or external validation is unavailable.
- **OPEN**: substantial functionality or its quality gate is not implemented.

## Implemented source slice

### Native-rate frontend (`prcs_v11.py`)

`analyze_prcs()` accepts finite mono/stereo arrays at native 8–96 kHz, bounded to eight seconds. It computes centered, zero-extended 8/24/64 ms complex STFT views at a common 5 ms sample-grid hop, ERB energy, reassigned ERB energy, a complex phase-prediction residual, per-frame support validity, and electrical interchannel coherence/phase/level evidence. It does not resample or downmix. Reassignment rejects weak denominators and out-of-support time/frequency values; invalid boundary frames are marked and have their band energy zeroed. `pack_model_features()` creates a fixed 705-channel representation on the same exact grid.

The implemented convention is \(X_h(m,\omega)=\sum_n x[mH+n]h[n]e^{-j\omega n}\), with window offsets measured in samples. Under this convention the reassigned coordinates are

\[
\hat{t}=mH+\operatorname{Re}(X_{nh}/X_h),\qquad
\hat{\omega}=\omega-\operatorname{Im}(X_{h'}/X_h).
\]

The window derivative is per sample, so the frequency correction is radians/sample before conversion to hertz. The signs were checked numerically with a centered impulse and an off-bin 1013.3 Hz sinusoid; the synthetic tests recover the impulse near its sample-grid time and the tone within 0.1 Hz. These fixtures verify convention/sign handling, not general reassignment accuracy. Stereo evidence measures electrical channel relationships only; it is not physical localization. High-frequency transient, clipping, reverberation, very weak-under-loud, and discontinuous-stream quality gates remain open.

The frontend is exposed through opt-in `review_integrated(..., include_prcs_evidence=True)` and the matching read-only MCP argument. It returns compact band summaries rather than frame matrices and is absent by default. PRCS accepts at most eight seconds, so longer inputs fail explicitly when requested; this does not change the existing 20-second integrated-review cap. A one-second two-channel smoke took approximately 0.71 s at 16 kHz, 1.21 s at 48 kHz, and 1.80 s at 96 kHz on the available Linux host. This is not a target Ryzen measurement and does not meet the stated real-time target.

### Dual-rate and predictive model source (`ne_brain_v11.py`)

The configurable source defines depthwise gated temporal blocks, a causal or offline mode, an optional raw-waveform branch, 200 Hz input-grid features, pooled 50 Hz and 10 Hz streams, multi-horizon prediction heads, masked-feature prediction, uncertainty, four ERD-labelled latent heads, and a configurable slot count. The corrected adaptive routing function returns only `{1, 2, 4, 6}` and uses uncertainty, residual structure, source ambiguity, and expected benefit as normalized routing evidence. A slot update retains the best non-worsening latent reconstruction and recomputes the returned residual from the selected final state.

The architecture is **untrained**. The report's physical-factor identifiability assumptions are not adopted: excitation/resonance/dynamics/propagation heads are arbitrary learned latent factors, not uniquely recovered physical quantities. Slot residuals are latent-space residuals, not waveform-energy conservation. Fixed slot count is configurable, but persistent identity continuity, robust birth/death, and validated source separation are still open. Masked, predictive, variance/covariance anti-collapse, contrastive, relational, and declared-transformation objective definitions are source-only. The predictive objective requires explicit source/target frame indices and checks the declared horizon; data-pipeline receptive-field/window-overlap leakage still needs separate controls.

The implementation does not model acoustic transformations as a universal invertible group. Some transformations can preserve a selected identity (for example moderate gain change for reference identity), some require equivariant output changes (such as time-scale changes to timing), and others alter perceptual meaning. Clipping, downsampling, lossy coding, masking, and some mixtures are noninvertible or information-destroying; many waveform causes remain ambiguous. The generic transformation-consistency loss applies only to caller-declared valid equivariances. No unique physical factorization is claimed.

PyTorch is not installed in the available virtual environment. The repository's existing CPU-only install command was attempted, but package-host DNS was unavailable. The optional module imports lazily and fails closed if a caller requests execution without PyTorch. Thus no neural forward, causal-perturbation, parameter-count, activation-memory, or numerical-gradient result is claimed. Random initialization would not establish learned sound intelligence in any case.

### Memory and circular rhythm primitives

`experience_memory_v11.py` stores only explicitly user-verified prototypes, partitions SQLite rows by caller-provided user scope, supports reversible upsert/deactivation, and reports serialized payload bytes separately from database pages/indexes. FP32, FP16, and per-vector INT8 storage are implemented without codebook fitting. A four-bit trajectory is packed at two values per byte; a 768-value trajectory therefore occupies 384 bytes, in addition to the 20-byte header, encoded vector, ID/label/provenance, and database/index overhead. Actual byte counts are measured from serialization; the report's 121-byte vector-only estimate is not a complete record size.

The orthogonal sign-Hadamard transform uses \(H D_1 H D_2 z/d\) for unnormalized transforms with \(H^2=dI\), and a numerical norm-preservation regression passes. It is not labelled a QJL estimator. The cited QJL result uses a randomized Gaussian JL transform for its asymmetric unbiased estimator; a structured Hadamard sign sketch does not inherit that claim without a separate proof. Exact-FP32/FP16/INT8 retrieval is implemented, but no accuracy/latency/space ablation on real prototypes, product-quantization codebook workflow, event-triggered query scheduler, or persistence encryption is established.

`rhythm_v12.py` implements exact product fusion of two von Mises likelihoods by adding natural-parameter vectors. Gaussian angular process noise is propagated by exact first-moment attenuation followed by numerical inversion of \(A_1(\kappa)=I_1(\kappa)/I_0(\kappa)\); representing the resulting density as von Mises is explicitly a moment-matching approximation. This is not a beat/downbeat/meter tracker. Beat-grid snapping abstains below a configurable concentration threshold, and downbeats are never asserted.

### Editing, learning firewall, and graph lifetimes

`cpules_v11.py` contains exact rational sample/frame conversion, caller-supplied utility weights and uncertainty scales, restraint candidates, hard dialogue/masking/peak/overlap constraints, and a bounded deterministic beam search. It returns an abstract dry-run plan or a concrete infeasibility reason; it never binds to or mutates a CapCut project. Candidate costs and utility scales are user-supplied rather than universal ducking curves or timing tolerances. It is not a learned policy or subjective quality oracle.

`learning_contracts_v11.py` defines rights manifests, teacher capability/provenance contracts, timestamp-alignment validation, an explicit authorization check, and a two-plane memory/weight-update firewall. Learning entry points intentionally raise `NotImplementedError` even after authorization: this change does not add a training runner. No datasets, teachers, checkpoints, weights, or media were acquired.

`Graph.run()` is an opt-in last-consumer release path; existing `Graph.get()` retains its historical behavior. Root outputs and explicitly retained outputs survive, and shared dependencies are released only after all selected consumers finish. Reports now distinguish executed/released/currently-retained stages. This only reclaims Python references to graph values; it is not a peak RSS, native-allocation, FFT-workspace, or whole-pipeline memory limit.

## Deliverable status

| Area | Status | Remaining evidence or work |
|---|---|---|
| PRCS native waveform frontend | CODE+SMOKE | Broader signal edge cases, window/reassignment ablations, long-run and target-CPU profiling |
| Dual-rate hybrid architecture | SOURCE ONLY | PyTorch forward, causal contract tests, CPU latency and activation peak |
| Predictive world-model objectives | SOURCE ONLY | Leakage-safe data construction, objective ablation, authorized future learning |
| ERD compositional factors | SOURCE ONLY | Explicit invariance/equivariance contracts; no claim of uniquely identifiable physics |
| PEARS-style recursive slots | SOURCE ONLY | Persistent track IDs, births/deaths, contradiction calibration, adaptive-vs-fixed ablation |
| Circular rhythm mathematics | CODE+SMOKE | Full multi-hypothesis tempo/meter/downbeat tracker and licensed annotated evaluation |
| User-scoped experience memory | CODE+SMOKE | Real prototype quality/latency trade-offs, cache/query strategy, data-at-rest decision |
| CPULES dry-run planner | CODE+SMOKE | Real timeline evidence, audiovisual review and user preference studies |
| CapCut execution/integration | OPEN | Existing read-only/dry-run safety remains; no project was modified |
| Learning/teacher infrastructure | SOURCE ONLY | Reviewed model/dataset licenses, authorized training implementation and execution |
| Commercial data manifests | SOURCE ONLY | Rights-aware manifests only; no acquisition or legal conclusion |
| Deployment and hardware gates | OPEN | Windows/Ryzen 5500U, full-process memory and real-audio evaluations |

## Verification and prohibitions

Focused source tests exercise the deterministic frontend, off-bin frequency reassignment, impulse timing, anti-phase stereo, Hadamard norm, actual record byte counts, reversible memory scope, circular math, solver infeasibility, and graph reclamation. The optional PyTorch forward suite is skipped when the dependency is absent. The cumulative non-training allowlist is run separately; see `PROGRESS.md`.

No training, fine-tuning, optimizer update, fitting, quantizer/codebook calibration, checkpoint/data download, cloud inference, CapCut project access, editor mutation, commit, or remote push occurred. Existing CapCut transaction safety, acoustic review behavior, branch history, and integrated-review duration limits remain intact.
