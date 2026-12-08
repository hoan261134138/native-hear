"""Configurable, untrained hybrid acoustic architecture and objective definitions.

Importing this module never imports PyTorch, loads a checkpoint, or runs learning.
Random initialization is only suitable for forward-contract tests.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
VERSION = "ne-brain-v1.1-source"
SEMANTIC_RECOGNITION_AVAILABLE = False


@dataclass(frozen=True)
class BrainConfig:
    input_channels: int = 705
    dimension: int = 96
    slots: int = 6
    recursive_steps: int = 4
    horizons: tuple[int, ...] = (1, 4, 16, 64)
    causal: bool = False
    adaptive_routing: bool = False
    raw_waveform_branch: bool = True
    max_recursive_steps: int = 6

    def __post_init__(self):
        if (
            type(self.input_channels) is not int or not 1 <= self.input_channels <= 1024
            or type(self.dimension) is not int or not 16 <= self.dimension <= 512
            or type(self.slots) is not int or not 1 <= self.slots <= 32
            or type(self.recursive_steps) is not int or not 1 <= self.recursive_steps <= 6
            or type(self.max_recursive_steps) is not int or self.max_recursive_steps not in (1, 2, 4, 6)
            or not self.horizons or len(self.horizons) > 8
            or any(type(h) is not int or h < 1 for h in self.horizons)
            or tuple(sorted(set(self.horizons))) != self.horizons
        ):
            raise ValueError("invalid bounded NE-BRAIN configuration")


def routing_depth(
    uncertainty: float,
    residual_structure: float,
    source_ambiguity: float,
    expected_benefit: float,
    thresholds: tuple[float, float, float] = (0.25, 0.5, 0.75),
) -> int:
    """Map an explicit four-part routing score to exactly {1, 2, 4, 6}."""
    values = (uncertainty, residual_structure, source_ambiguity, expected_benefit)
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError("routing evidence components must be finite values in [0, 1]")
    if (
        len(thresholds) != 3 or any(not math.isfinite(v) for v in thresholds)
        or not 0 <= thresholds[0] <= thresholds[1] <= thresholds[2] <= 1
    ):
        raise ValueError("routing thresholds must be ordered in [0, 1]")
    score = sum(values) / 4
    return (
        1 + int(score > thresholds[0]) + 2 * int(score > thresholds[1])
        + 2 * int(score > thresholds[2])
    )


def parameter_budget(config: BrainConfig) -> dict:
    """Return a shape-based estimate, not the instantiated model's exact count."""
    d = config.dimension
    projection = config.input_channels * d + d
    gated_blocks = 5 * (2 * d * d + 12 * d)
    slots = config.slots * d + 6 * d * d + 5 * d
    erd_heads = 4 * (d * d + d) + d + 1
    predictor_heads = len(config.horizons) * (2 * d * d + 2 * d)
    masked_head = d * config.input_channels + config.input_channels
    raw_branch = 38 * d if config.raw_waveform_branch else 0
    total = projection + gated_blocks + slots + erd_heads + predictor_heads + masked_head + raw_branch
    return {
        "estimated_parameters": total,
        "estimated_fp32_weight_bytes": total * 4,
        "method": "symbolic_shape_estimate_only",
        "includes_optimizer_or_activation_memory": False,
    }


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def build_model(config: BrainConfig = BrainConfig(), *, sample_rate: int = 16000):
    """Construct an untrained CPU-capable model; no checkpoint is loaded."""
    if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
        raise ValueError("sample_rate must be an integer from 8 to 192 kHz")
    try:
        import torch
        from torch import nn
        from torch.nn import functional as F
    except ImportError as exc:
        raise RuntimeError("forward execution requires the optional PyTorch dependency") from exc

    class GatedDepthwiseBlock(nn.Module):
        def __init__(self, channels, dilation, causal):
            super().__init__()
            self.causal = causal
            self.dilation = dilation
            self.depthwise = nn.Conv1d(
                channels, channels, kernel_size=7, groups=channels,
                dilation=dilation, padding=0,
            )
            self.gate = nn.Conv1d(channels, 2 * channels, kernel_size=1)
            self.norm = nn.LayerNorm(channels)

        def forward(self, value):
            extent = self.dilation * 6
            left = extent if self.causal else extent // 2
            right = 0 if self.causal else extent - left
            value = self.depthwise(F.pad(value, (left, right)))
            gate, candidate = self.gate(value).chunk(2, dim=1)
            mixed = value + torch.tanh(candidate) * torch.sigmoid(gate)
            return self.norm(mixed.transpose(1, 2)).transpose(1, 2)

    class AcousticBrain(nn.Module):
        def __init__(self):
            super().__init__()
            d = config.dimension
            self.config = config
            self.sample_rate = sample_rate
            self.input_projection = nn.Conv1d(config.input_channels, d, 1)
            self.raw_frontend = (
                nn.Sequential(
                    nn.Conv1d(1, d, 31, stride=max(1, round(sample_rate / 200))),
                    nn.GELU(),
                    nn.Conv1d(d, d, 5, padding=2, groups=d),
                )
                if config.raw_waveform_branch else None
            )
            self.dorsal = nn.ModuleList(
                GatedDepthwiseBlock(d, dilation, config.causal)
                for dilation in (1, 2, 4)
            )
            self.ventral_50 = nn.ModuleList(
                (GatedDepthwiseBlock(d, 1, config.causal),)
            )
            self.ventral_10 = nn.ModuleList(
                (GatedDepthwiseBlock(d, 2, config.causal),)
            )
            self.slot_seed = nn.Parameter(torch.randn(config.slots, d) * 0.02)
            self.slot_update = nn.Sequential(
                nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
            )
            self.slot_norm = nn.LayerNorm(d)
            self.erd_heads = nn.ModuleDict({
                key: nn.Linear(d, d) for key in
                ("excitation", "resonance", "dynamics", "propagation")
            })
            self.uncertainty_head = nn.Linear(d, 1)
            self.prediction_heads = nn.ModuleDict({
                str(h): nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
                for h in config.horizons
            })
            self.masked_feature_head = nn.Linear(d, config.input_channels)
            self.raw_interpolation = "linear_align_corners_false"

        def _refine_slots(self, dorsal):
            batch, dim, frames = dorsal.shape
            latent = dorsal.transpose(1, 2)
            slots = self.slot_seed.unsqueeze(0).expand(batch, -1, -1)
            best_slots = slots
            best_residual = latent
            best_energy = (latent ** 2).mean(dim=(1, 2))
            if config.adaptive_routing:
                initial_weights = torch.softmax(
                    torch.einsum("btd,bkd->btk", latent, slots) / math.sqrt(dim),
                    dim=-1,
                )
                entropy = -(
                    initial_weights.clamp_min(1e-8).log() * initial_weights
                ).sum(dim=-1).mean(dim=-1)
                ambiguity = entropy / max(math.log(config.slots), 1e-8)
                initial_reconstruction = torch.einsum("btk,bkd->btd", initial_weights, slots)
                initial_residual = latent - initial_reconstruction
                structure = (
                    initial_residual.std(dim=1, unbiased=False).mean(dim=-1)
                    / (latent.std(dim=1, unbiased=False).mean(dim=-1) + 1e-6)
                ).clamp(0, 1)
                benefit = (
                    initial_residual.square().mean(dim=(1, 2))
                    / (latent.square().mean(dim=(1, 2)) + 1e-6)
                ).clamp(0, 1)
                uncertainty = torch.sigmoid(self.uncertainty_head(dorsal.mean(dim=-1))).squeeze(-1)
                route_scores = [
                    routing_depth(
                        float(uncertainty[i].detach().cpu()),
                        float(structure[i].detach().cpu()),
                        float(ambiguity[i].detach().cpu().clamp(0, 1)),
                        float(benefit[i].detach().cpu()),
                    )
                    for i in range(batch)
                ]
                steps = min(config.max_recursive_steps, max(route_scores))
            else:
                steps = config.recursive_steps
            performed = 0
            for _ in range(steps):
                assignments = torch.softmax(
                    torch.einsum("btd,bkd->btk", latent, slots) / math.sqrt(dim),
                    dim=-1,
                )
                mass = assignments.sum(dim=1).clamp_min(1e-6)
                pooled = torch.einsum("btk,btd->bkd", assignments, latent) / mass.unsqueeze(-1)
                updated = self.slot_norm(slots + self.slot_update(torch.cat((slots, pooled), dim=-1)))
                weights = torch.softmax(
                    torch.einsum("btd,bkd->btk", latent, updated) / math.sqrt(dim),
                    dim=-1,
                )
                reconstruction = torch.einsum("btk,bkd->btd", weights, updated)
                residual = latent - reconstruction
                energy = (residual ** 2).mean(dim=(1, 2))
                improve = energy <= best_energy
                best_energy = torch.where(improve, energy, best_energy)
                best_slots = torch.where(improve[:, None, None], updated, best_slots)
                best_residual = torch.where(improve[:, None, None], residual, best_residual)
                slots = best_slots
                performed += 1
                if not config.adaptive_routing and performed >= config.recursive_steps:
                    break
                if config.adaptive_routing and bool(torch.all(~improve)):
                    break
            # Always recompute assignments and residual from the selected final state.
            weights = torch.softmax(
                torch.einsum("btd,bkd->btk", latent, best_slots) / math.sqrt(dim),
                dim=-1,
            )
            reconstruction = torch.einsum("btk,bkd->btd", weights, best_slots)
            residual = latent - reconstruction
            return best_slots, weights, residual, performed

        def forward(self, features, *, waveform=None, frame_times_s=None):
            if features.ndim != 3 or features.shape[1] != config.input_channels:
                raise ValueError("features must have shape (batch, configured channels, frames)")
            if not torch.is_floating_point(features) or not bool(torch.isfinite(features).all()):
                raise ValueError("features must be finite floating point values")
            if features.shape[-1] < 2:
                raise ValueError("at least two feature frames are required")
            dorsal = self.input_projection(features)
            if self.raw_frontend is not None and waveform is not None:
                if waveform.ndim != 2 or waveform.shape[0] != features.shape[0]:
                    raise ValueError("waveform must have shape (batch, samples)")
                raw_input = waveform.unsqueeze(1)
                if config.causal:
                    raw_input = F.pad(raw_input, (30, 0))
                else:
                    raw_input = F.pad(raw_input, (15, 15))
                raw = self.raw_frontend(raw_input)
                raw = F.interpolate(
                    raw, size=dorsal.shape[-1],
                    mode="nearest" if config.causal else "linear",
                    **({"align_corners": False} if not config.causal else {}),
                )
                dorsal = dorsal + raw
            elif waveform is not None:
                raise ValueError("raw waveform branch is disabled")
            for block in self.dorsal:
                dorsal = block(dorsal)
            ventral_50 = F.avg_pool1d(dorsal, kernel_size=4, stride=4, ceil_mode=True)
            for block in self.ventral_50:
                ventral_50 = block(ventral_50)
            ventral_10 = F.avg_pool1d(ventral_50, kernel_size=5, stride=5, ceil_mode=True)
            for block in self.ventral_10:
                ventral_10 = block(ventral_10)
            slots, assignments, residual, steps = self._refine_slots(dorsal)
            pooled = dorsal.mean(dim=-1)
            if frame_times_s is None:
                frame_times_s = torch.arange(
                    features.shape[-1], device=features.device, dtype=features.dtype
                )[None, :] / 200.0
                frame_times_s = frame_times_s.expand(features.shape[0], -1)
            elif (
                frame_times_s.shape != (features.shape[0], features.shape[-1])
                or not bool(torch.isfinite(frame_times_s).all())
            ):
                raise ValueError("frame_times_s must align with feature frames")
            dorsal_times = frame_times_s
            starts50 = torch.arange(0, features.shape[-1], 4, device=features.device)
            ends50 = (starts50 + 3).clamp_max(features.shape[-1] - 1)
            if config.causal:
                times50 = frame_times_s.index_select(1, ends50)
            else:
                times50 = (
                    frame_times_s.index_select(1, starts50)
                    + frame_times_s.index_select(1, ends50)
                ) / 2
            starts10 = torch.arange(0, times50.shape[-1], 5, device=features.device)
            ends10 = (starts10 + 4).clamp_max(times50.shape[-1] - 1)
            if config.causal:
                times10 = times50.index_select(1, ends10)
            else:
                times10 = (
                    times50.index_select(1, starts10)
                    + times50.index_select(1, ends10)
                ) / 2
            if bool(torch.any(torch.diff(frame_times_s, dim=1) <= 0)):
                raise ValueError("frame times must be strictly increasing")
            uncertainty = torch.sigmoid(self.uncertainty_head(pooled)).squeeze(-1)
            return {
                "dorsal": dorsal,
                "ventral_50hz": ventral_50,
                "ventral_10hz": ventral_10,
                "dorsal_times_s": dorsal_times,
                "ventral_50hz_times_s": times50,
                "ventral_10hz_times_s": times10,
                "slots": slots,
                "slot_assignments": assignments,
                "unassigned_latent_residual": residual,
                "latent_residual_energy": (residual ** 2).mean(dim=(1, 2)),
                "recursive_steps": steps,
                "erd_factors": {key: head(pooled) for key, head in self.erd_heads.items()},
                "uncertainty": uncertainty,
                "masked_feature_prediction": self.masked_feature_head(dorsal.transpose(1, 2)),
                "future_latent_predictions": {
                    int(horizon): head(dorsal.transpose(1, 2))
                    for horizon, head in self.prediction_heads.items()
                },
                "semantic_recognition_available": False,
                "warning": "Random/untrained representations are not learned sound knowledge; latent residual is not waveform-energy conservation.",
            }

    return AcousticBrain()


def objective_functions():
    """Return source-only objective callables; invoking them performs no update."""
    try:
        import torch
        from torch.nn import functional as F
    except ImportError as exc:
        raise RuntimeError("objective evaluation requires the optional PyTorch dependency") from exc

    def variance_covariance_loss(embeddings, *, variance_target=1.0, epsilon=1e-4):
        if embeddings.ndim != 2 or embeddings.shape[0] < 2:
            raise ValueError("anti-collapse loss requires at least two vectors")
        centered = embeddings - embeddings.mean(dim=0)
        std = torch.sqrt(centered.var(dim=0, unbiased=False) + epsilon)
        variance = torch.relu(variance_target - std).mean()
        covariance = centered.T @ centered / (embeddings.shape[0] - 1)
        off_diagonal = covariance - torch.diag(torch.diagonal(covariance))
        covariance_penalty = (off_diagonal ** 2).sum() / embeddings.shape[1]
        return variance + covariance_penalty

    def masked_acoustic_loss(prediction, target, mask):
        if prediction.shape != target.shape or mask.shape != target.shape[:-1]:
            raise ValueError("masked acoustic prediction, target and mask shapes differ")
        selected = mask.to(dtype=torch.bool)
        if not bool(selected.any()):
            raise ValueError("masked acoustic objective requires at least one masked frame")
        return F.smooth_l1_loss(prediction[selected], target[selected])

    def predictive_residual_loss(
        predicted, target, valid, source_frame_indices, target_frame_indices,
        *, horizon_frames,
    ):
        if (
            predicted.shape != target.shape or valid.shape != target.shape[:-1]
            or source_frame_indices.shape != valid.shape
            or target_frame_indices.shape != valid.shape
        ):
            raise ValueError("predictive tensors must share a frame grid")
        if type(horizon_frames) is not int or horizon_frames < 1:
            raise ValueError("future horizon must be a positive number of frames")
        if bool(torch.any(
            valid & ((target_frame_indices - source_frame_indices) < horizon_frames)
        )):
            raise ValueError("predictive targets violate the declared future horizon")
        if not bool(valid.any()):
            raise ValueError("predictive objective has no causally valid targets")
        residual = target - predicted
        scale = target.detach().abs().mean().clamp_min(1e-6)
        return F.smooth_l1_loss(residual[valid] / scale, torch.zeros_like(residual[valid]))

    def contrastive_margin_loss(anchor, positive, negative, *, margin=0.2):
        if anchor.shape != positive.shape or anchor.shape != negative.shape or anchor.ndim != 2:
            raise ValueError("contrastive embeddings must be equal-shape matrices")
        if not math.isfinite(margin) or not 0 <= margin <= 2:
            raise ValueError("contrastive margin must be in [0, 2]")
        anchor = F.normalize(anchor, dim=-1)
        positive = F.normalize(positive, dim=-1)
        negative = F.normalize(negative, dim=-1)
        positive_distance = (anchor - positive).square().sum(dim=-1)
        negative_distance = (anchor - negative).square().sum(dim=-1)
        return torch.relu(positive_distance - negative_distance + margin).mean()

    def relational_distillation_loss(student, teacher):
        if (
            student.ndim != 2 or teacher.ndim != 2 or student.shape[0] != teacher.shape[0]
            or student.shape[0] < 2
        ):
            raise ValueError("relational distillation requires matching batches of at least two")
        student_relation = F.normalize(student, dim=-1) @ F.normalize(student, dim=-1).T
        teacher_relation = F.normalize(teacher, dim=-1) @ F.normalize(teacher, dim=-1).T
        return F.mse_loss(student_relation, teacher_relation.detach())

    def declared_transformation_consistency_loss(
        prediction, expected_equivariant_target, valid,
    ):
        if (
            prediction.shape != expected_equivariant_target.shape
            or valid.shape != prediction.shape[:-1]
        ):
            raise ValueError("transformation consistency tensors have incompatible shapes")
        if not bool(valid.any()):
            raise ValueError("no declared identity/equivariant dimensions to compare")
        return F.smooth_l1_loss(
            prediction[valid], expected_equivariant_target[valid]
        )

    return {
        "variance_covariance": variance_covariance_loss,
        "masked_acoustic": masked_acoustic_loss,
        "predictive_residual": predictive_residual_loss,
        "contrastive_margin": contrastive_margin_loss,
        "relational_distillation": relational_distillation_loss,
        "declared_transformation_consistency": declared_transformation_consistency_loss,
    }


def learning_status() -> dict:
    return {
        "architecture_source_available": True,
        "torch_installed": torch_available(),
        "checkpoint_loaded": False,
        "training_performed": False,
        "semantic_recognition_available": False,
        "claims": "No learned acoustic intelligence is established by architecture or random-weight execution.",
    }
