"""Declarative rights, teacher, and future-learning authorization contracts."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Protocol, runtime_checkable


VERSION = 1
TEACHER_CANDIDATES = (
    "WavJEPA", "WavJEPA-Nat", "Dasheng", "CED", "EAT", "EfficientAT",
    "BEATs", "AudioMAE", "CLAP", "FireRedVAD", "beat-specialist",
    "downbeat-specialist", "audiovisual-alignment-specialist",
)


@dataclass(frozen=True)
class LearningAuthorization:
    operator: str
    scope: tuple[str, ...]
    expires_at_unix: int
    authorized: bool = False


def require_learning_authorization(
    authorization: LearningAuthorization | None,
    operation: str,
    *,
    now_unix: int | None = None,
) -> None:
    """Fail closed; this contract does not itself implement or run learning."""
    now = int(time.time()) if now_unix is None else now_unix
    if not isinstance(operation, str) or not operation.strip():
        raise ValueError("explicit operation name required")
    if (
        not isinstance(authorization, LearningAuthorization)
        or authorization.authorized is not True
        or not isinstance(authorization.operator, str) or not authorization.operator.strip()
        or operation not in authorization.scope
        or type(authorization.expires_at_unix) is not int
        or authorization.expires_at_unix <= now
    ):
        raise PermissionError("this learning operation lacks current explicit authorization")


@dataclass(frozen=True)
class DataRightsManifest:
    source_id: str
    source_uri: str
    license_id: str
    license_url: str
    audio_training_allowed: bool
    video_training_allowed: bool
    commercial_use_allowed: bool
    checkpoint_use_allowed: bool
    redistribution_allowed: bool
    attribution_required: bool
    provenance: str

    def validate(self) -> None:
        for key in ("source_id", "source_uri", "license_id", "license_url", "provenance"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip() or len(value) > 2048:
                raise ValueError(f"{key} must have explicit provenance")
        for key in (
            "audio_training_allowed", "video_training_allowed", "commercial_use_allowed",
            "checkpoint_use_allowed", "redistribution_allowed", "attribution_required",
        ):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a verified boolean")


@dataclass(frozen=True)
class TeacherContract:
    name: str
    license_id: str
    license_url: str
    checkpoint_provenance: str
    output_rate_hz: float
    input_sample_rate: int
    capability_scope: tuple[str, ...]

    def validate(self) -> None:
        if self.name not in TEACHER_CANDIDATES:
            raise ValueError("unknown teacher candidate")
        if any(not isinstance(value, str) or not value.strip() for value in (
            self.license_id, self.license_url, self.checkpoint_provenance,
        )):
            raise ValueError("teacher license and checkpoint provenance are required")
        if not math.isfinite(self.output_rate_hz) or self.output_rate_hz <= 0:
            raise ValueError("teacher temporal output rate must be positive")
        if type(self.input_sample_rate) is not int or not 8000 <= self.input_sample_rate <= 192000:
            raise ValueError("teacher sample-rate contract is invalid")
        if not self.capability_scope or any(not isinstance(v, str) or not v.strip() for v in self.capability_scope):
            raise ValueError("teacher capability scope must be explicit")


@runtime_checkable
class TeacherAdapter(Protocol):
    """An already-authorized local teacher adapter; implementations must not download."""

    contract: TeacherContract

    def infer(self, samples, sample_rate: int):
        """Return timestamped features and provenance; do not fit or update parameters."""
        ...


def validate_temporal_alignment(
    student_times_s, teacher_times_s, *, tolerance_s: float,
) -> dict:
    import numpy as np

    student = np.asarray(student_times_s, dtype=np.float64)
    teacher = np.asarray(teacher_times_s, dtype=np.float64)
    if (
        student.ndim != 1 or teacher.ndim != 1 or not len(student) or not len(teacher)
        or not np.isfinite(student).all() or not np.isfinite(teacher).all()
        or np.any(np.diff(student) <= 0) or np.any(np.diff(teacher) <= 0)
        or not math.isfinite(tolerance_s) or tolerance_s < 0
    ):
        raise ValueError("time grids must be finite, ordered, and bounded")
    inside = (student >= teacher[0]) & (student <= teacher[-1])
    positions = np.searchsorted(teacher, student, side="left")
    right = np.clip(positions, 0, len(teacher) - 1)
    left = np.clip(positions - 1, 0, len(teacher) - 1)
    nearest = np.where(
        np.abs(teacher[left] - student) <= np.abs(teacher[right] - student),
        teacher[left], teacher[right],
    )
    max_error = float(np.max(np.abs(nearest[inside] - student[inside]))) if np.any(inside) else None
    return {
        "covered_student_frames": int(inside.sum()),
        "student_frames": len(student),
        "coverage": float(inside.mean()),
        "max_nearest_time_error_s": max_error,
        "within_tolerance": bool(
            max_error is not None and max_error <= tolerance_s
            and bool(inside.all())
        ),
        "warning": "Timestamp alignment is not representation equivalence or valid distillation.",
    }


def learning_entrypoint(*, authorization: LearningAuthorization | None, operation: str) -> dict:
    """Source-only placeholder. Explicit authorization is necessary but not sufficient."""
    require_learning_authorization(authorization, operation)
    raise NotImplementedError(
        "learning execution is intentionally not implemented in the source-only NE-BRAIN batch"
    )


def continual_learning_firewall(action: str, *, authorization=None) -> dict:
    if action == "external_memory_update":
        return {
            "allowed_by_learning_firewall": True,
            "requires_user_verified_prototype": True,
            "model_weights_changed": False,
        }
    if action == "adapter_or_weight_update":
        require_learning_authorization(authorization, action)
        raise NotImplementedError("adapter/weight fitting remains disabled in this source-only build")
    raise ValueError("unknown continual-learning action")
