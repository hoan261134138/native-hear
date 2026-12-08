"""Constrained, deterministic editing utility planner; never edits a project."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Real
from typing import Mapping, Sequence


_UTILITY_KEYS = (
    "visual_sync", "music_sync", "source_match", "style_fit", "restraint",
    "masking_cost", "dialogue_cost", "peak_cost", "fatigue_cost",
)


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def sample_to_frame(sample: int, sample_rate: int, fps_num: int, fps_den: int = 1) -> int:
    """Round exact rational sample time to nearest frame, ties away from zero."""
    sample = _integer(sample, "sample")
    sample_rate = _integer(sample_rate, "sample_rate", 1)
    fps_num = _integer(fps_num, "fps_num", 1)
    fps_den = _integer(fps_den, "fps_den", 1)
    value = Fraction(sample * fps_num, sample_rate * fps_den)
    quotient, remainder = divmod(value.numerator, value.denominator)
    return quotient + int(2 * remainder >= value.denominator)


def frame_to_sample(frame: int, sample_rate: int, fps_num: int, fps_den: int = 1) -> int:
    frame = _integer(frame, "frame")
    sample_rate = _integer(sample_rate, "sample_rate", 1)
    fps_num = _integer(fps_num, "fps_num", 1)
    fps_den = _integer(fps_den, "fps_den", 1)
    value = Fraction(frame * sample_rate * fps_den, fps_num)
    quotient, remainder = divmod(value.numerator, value.denominator)
    return quotient + int(2 * remainder >= value.denominator)


def _scaled_source_offset(offset_samples: int, playback_rate) -> int:
    rate = playback_rate if isinstance(playback_rate, Fraction) else Fraction(str(playback_rate))
    if rate <= 0:
        raise ValueError("playback_rate must be positive")
    value = Fraction(offset_samples, 1) / rate
    quotient, remainder = divmod(value.numerator, value.denominator)
    return quotient + int(2 * remainder >= value.denominator)


@dataclass(frozen=True)
class UtilityWeights:
    values: Mapping[str, float]

    def __post_init__(self):
        if not isinstance(self.values, Mapping) or set(self.values) != set(_UTILITY_KEYS):
            raise ValueError("all utility weights must be explicit")
        if any(
            isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value < 0
            for value in self.values.values()
        ):
            raise ValueError("utility weights must be finite and nonnegative")
        if sum(self.values.values()) <= 0:
            raise ValueError("at least one utility weight must be positive")


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    asset_id: str | None
    start_sample: int | None
    duration_samples: int
    action: str
    acoustic_similarity: float = 0.0
    style_fit: float = 0.0
    visual_contact_sample: int | None = None
    visual_uncertainty_samples: int = 0
    visual_utility_scale_samples: int | None = None
    music_phase_sample: int | None = None
    music_uncertainty_samples: int = 0
    music_utility_scale_samples: int | None = None
    pretransient_offset_samples: int = 0
    playback_rate: float = 1.0
    masking_cost: float = 0.0
    dialogue_cost: float = 0.0
    peak_cost: float = 0.0
    projected_true_peak_dbfs: float | None = None
    edit_fatigue_cost: float = 0.0
    conflict_group: str | None = None

    def __post_init__(self):
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise ValueError("candidate identity required")
        if self.action not in ("place_sfx", "layer", "restrain"):
            raise ValueError("candidate action must be place_sfx, layer, or restrain")
        if self.action == "restrain":
            if self.asset_id is not None or self.start_sample is not None:
                raise ValueError("restraint/null candidate cannot place an asset")
        elif not isinstance(self.asset_id, str) or not self.asset_id or self.start_sample is None:
            raise ValueError("placed candidate requires exact asset and start sample")
        _integer(self.duration_samples, "duration_samples", 1)
        if self.start_sample is not None:
            _integer(self.start_sample, "start_sample")
        if self.visual_contact_sample is not None:
            _integer(self.visual_contact_sample, "visual_contact_sample")
        if self.music_phase_sample is not None:
            _integer(self.music_phase_sample, "music_phase_sample")
        for key in ("visual_uncertainty_samples", "music_uncertainty_samples", "pretransient_offset_samples"):
            _integer(getattr(self, key), key)
        for key in (
            "acoustic_similarity", "style_fit", "masking_cost", "dialogue_cost",
            "peak_cost", "edit_fatigue_cost",
        ):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{key} must be finite and in [0, 1]")
        if (
            isinstance(self.playback_rate, bool)
            or not isinstance(self.playback_rate, (int, float, Fraction))
            or not math.isfinite(self.playback_rate) or self.playback_rate <= 0
        ):
            raise ValueError("playback_rate must be finite and positive")
        for key in ("visual_utility_scale_samples", "music_utility_scale_samples"):
            scale = getattr(self, key)
            if scale is not None:
                _integer(scale, key, 1)
        if self.projected_true_peak_dbfs is not None and (
            isinstance(self.projected_true_peak_dbfs, bool)
            or not isinstance(self.projected_true_peak_dbfs, Real)
            or not math.isfinite(self.projected_true_peak_dbfs)
        ):
            raise ValueError("projected peak must be finite")


@dataclass(frozen=True)
class Constraints:
    timeline_samples: int
    max_true_peak_dbfs: float | None = None
    max_dialogue_cost: float = 1.0
    max_masking_cost: float = 1.0
    min_event_spacing_samples: int = 0
    beam_width: int = 256
    required_events: tuple[str, ...] = ()

    def __post_init__(self):
        _integer(self.timeline_samples, "timeline_samples", 1)
        _integer(self.min_event_spacing_samples, "min_event_spacing_samples")
        if type(self.beam_width) is not int or not 1 <= self.beam_width <= 4096:
            raise ValueError("beam_width must be between 1 and 4096")
        for key in ("max_dialogue_cost", "max_masking_cost"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{key} must be in [0, 1]")
        if self.max_true_peak_dbfs is not None and (
            isinstance(self.max_true_peak_dbfs, bool)
            or not isinstance(self.max_true_peak_dbfs, Real)
            or not math.isfinite(self.max_true_peak_dbfs)
        ):
            raise ValueError("peak constraint must be finite")


def _utility(candidate: Candidate, weights: UtilityWeights, sample_rate: int) -> float:
    terms = {key: 0.0 for key in _UTILITY_KEYS}
    if candidate.action == "restrain":
        terms["restraint"] = 1.0
    else:
        if (
            candidate.visual_contact_sample is not None
            and candidate.visual_utility_scale_samples is not None
        ):
            anchor = candidate.start_sample + _scaled_source_offset(
                candidate.pretransient_offset_samples, candidate.playback_rate
            )
            scale = candidate.visual_utility_scale_samples
            terms["visual_sync"] = math.exp(
                -(abs(anchor - candidate.visual_contact_sample) + candidate.visual_uncertainty_samples) / scale
            )
        if (
            candidate.music_phase_sample is not None
            and candidate.music_utility_scale_samples is not None
        ):
            anchor = candidate.start_sample + _scaled_source_offset(
                candidate.pretransient_offset_samples, candidate.playback_rate
            )
            scale = candidate.music_utility_scale_samples
            terms["music_sync"] = math.exp(
                -(abs(anchor - candidate.music_phase_sample) + candidate.music_uncertainty_samples) / scale
            )
        terms["source_match"] = candidate.acoustic_similarity
        terms["style_fit"] = candidate.style_fit
    terms["masking_cost"] = candidate.masking_cost
    terms["dialogue_cost"] = candidate.dialogue_cost
    terms["peak_cost"] = candidate.peak_cost
    terms["fatigue_cost"] = candidate.edit_fatigue_cost
    positive = ("visual_sync", "music_sync", "source_match", "style_fit", "restraint")
    costs = ("masking_cost", "dialogue_cost", "peak_cost", "fatigue_cost")
    numerator = (
        sum(weights.values[key] * terms[key] for key in positive)
        - sum(weights.values[key] * terms[key] for key in costs)
    )
    denominator = sum(weights.values.values())
    return numerator / denominator


def solve_timeline(
    events: Mapping[str, Sequence[Candidate]],
    *,
    sample_rate: int,
    weights: UtilityWeights,
    constraints: Constraints,
    visual_evidence_provenance: str | None = None,
    music_evidence_provenance: str | None = None,
) -> dict:
    """Choose one action per event with explicit restraint and deterministic limits.

    The bounded beam search is an approximate constrained optimizer, not a
    perceptual-quality oracle or an editor execution API.
    """
    sample_rate = _integer(sample_rate, "sample_rate", 8000)
    if sample_rate > 192000:
        raise ValueError("sample_rate must not exceed 192 kHz")
    if not isinstance(events, Mapping) or not 1 <= len(events) <= 64:
        raise ValueError("events must be a mapping of 1 to 64 event IDs")
    if not isinstance(visual_evidence_provenance, (str, type(None))):
        raise ValueError("visual evidence provenance must be explicit text")
    if not isinstance(music_evidence_provenance, (str, type(None))):
        raise ValueError("music evidence provenance must be explicit text")
    for event_id in constraints.required_events:
        if event_id not in events:
            return {"status": "infeasible", "reason": f"required event has no candidate set: {event_id}"}
    normalized = {}
    for event_id, candidates in events.items():
        if not isinstance(event_id, str) or not event_id or not isinstance(candidates, Sequence):
            raise ValueError("event IDs and candidate sequences are required")
        rows = list(candidates)
        if not rows or len(rows) > 24 or any(not isinstance(row, Candidate) for row in rows):
            raise ValueError("each event needs 1 to 24 valid candidates")
        if not any(row.action == "restrain" for row in rows):
            rows.append(Candidate(
                candidate_id=f"{event_id}:restraint", asset_id=None, start_sample=None,
                duration_samples=1, action="restrain",
            ))
        if len({row.candidate_id for row in rows}) != len(rows):
            raise ValueError("candidate IDs must be unique within an event")
        normalized[event_id] = rows

    ordered = sorted(normalized.items(), key=lambda item: (len(item[1]), item[0]))
    beam = [(0.0, tuple(), tuple())]
    for event_id, candidates in ordered:
        expanded = []
        for score, chosen, intervals in beam:
            for candidate in candidates:
                if event_id in constraints.required_events and candidate.action == "restrain":
                    continue
                start = candidate.start_sample
                stop = start + candidate.duration_samples if start is not None else None
                if candidate.action != "restrain":
                    if start < 0 or stop > constraints.timeline_samples:
                        continue
                    if candidate.dialogue_cost > constraints.max_dialogue_cost:
                        continue
                    if candidate.masking_cost > constraints.max_masking_cost:
                        continue
                    if (
                        constraints.max_true_peak_dbfs is not None
                        and candidate.projected_true_peak_dbfs is not None
                        and candidate.projected_true_peak_dbfs > constraints.max_true_peak_dbfs
                    ):
                        continue
                    if any(
                        (candidate.conflict_group is not None and group == candidate.conflict_group)
                        or max(start, previous_start) < min(stop, previous_stop)
                        or abs(start - previous_start) < constraints.min_event_spacing_samples
                        for previous_start, previous_stop, group in intervals
                    ):
                        continue
                    new_intervals = intervals + ((start, stop, candidate.conflict_group),)
                else:
                    new_intervals = intervals
                expanded.append((
                    score + _utility(candidate, weights, sample_rate),
                    chosen + ((event_id, candidate),),
                    new_intervals,
                ))
        if not expanded:
            return {
                "status": "infeasible",
                "reason": f"hard constraints leave no feasible candidate for event {event_id}",
                "event_id": event_id,
            }
        expanded.sort(key=lambda item: (-item[0], tuple(row[1].candidate_id for row in item[1])))
        beam = expanded[:constraints.beam_width]
    winner = beam[0]
    plan = [
        {
            "event_id": event_id,
            "candidate_id": candidate.candidate_id,
            "action": candidate.action,
            "asset_id": candidate.asset_id,
            "start_sample": candidate.start_sample,
            "utility": _utility(candidate, weights, sample_rate),
        }
        for event_id, candidate in winner[1]
    ]
    return {
        "status": "dry_run_plan",
        "total_utility": winner[0],
        "sample_rate": sample_rate,
        "decisions": plan,
        "visual_provenance": visual_evidence_provenance,
        "music_provenance": music_evidence_provenance,
        "optimizer": "bounded_deterministic_beam_search",
        "project_mutated": False,
        "warning": "Utility weights and acoustic inputs require user validation; no visual evidence is inferred and no editor command is issued.",
    }
