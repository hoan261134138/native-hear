"""Numerically stable circular phase fusion and abstaining rhythm hypotheses."""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, special


_MAX_KAPPA = 1e6


def _validate(phase: float, concentration: float) -> tuple[float, float]:
    if (
        not math.isfinite(phase) or not math.isfinite(concentration)
        or not 0 <= concentration <= _MAX_KAPPA
    ):
        raise ValueError("phase must be finite and concentration must be within its stable range")
    return math.remainder(phase, 2 * math.pi), concentration


def _a1(concentration: float) -> float:
    if concentration == 0:
        return 0.0
    return float(special.i1e(concentration) / special.i0e(concentration))


def _kappa_from_resultant(resultant: float) -> float:
    if not math.isfinite(resultant) or not 0 <= resultant <= 1:
        raise ValueError("resultant length must be in [0, 1]")
    if resultant <= 1e-14:
        return 0.0
    if resultant >= _a1(_MAX_KAPPA):
        return _MAX_KAPPA
    return float(optimize.brentq(
        lambda k: _a1(k) - resultant, 0.0, _MAX_KAPPA,
        xtol=1e-12, rtol=1e-12, maxiter=100,
    ))


def fuse_von_mises(
    phase_a: float, concentration_a: float,
    phase_b: float, concentration_b: float,
) -> dict:
    """Exact product fusion for two independent von Mises likelihoods."""
    phase_a, concentration_a = _validate(phase_a, concentration_a)
    phase_b, concentration_b = _validate(phase_b, concentration_b)
    x = concentration_a * math.cos(phase_a) + concentration_b * math.cos(phase_b)
    y = concentration_a * math.sin(phase_a) + concentration_b * math.sin(phase_b)
    resultant = math.hypot(x, y)
    if resultant <= 1e-14:
        return {"phase_rad": None, "concentration": 0.0, "resultant_parameter_norm": resultant}
    return {
        "phase_rad": math.atan2(y, x),
        "concentration": resultant,
        "resultant_parameter_norm": resultant,
    }


def predict_von_mises(phase: float, concentration: float, process_variance_rad2: float) -> dict:
    """Gaussian angular process noise with first-moment-matched von Mises output.

    The phase remains unchanged; the output distribution is an approximation,
    because a von Mises density is not closed under arbitrary convolution.
    """
    phase, concentration = _validate(phase, concentration)
    if not math.isfinite(process_variance_rad2) or process_variance_rad2 < 0:
        raise ValueError("process variance must be finite and nonnegative")
    input_resultant = _a1(concentration)
    output_resultant = input_resultant * math.exp(-process_variance_rad2 / 2)
    return {
        "phase_rad": phase,
        "concentration": _kappa_from_resultant(output_resultant),
        "first_resultant_length": output_resultant,
        "method": "moment_matched_gaussian_circular_convolution",
    }


def phase_snap_candidate(
    time_s: float,
    phase: float | None,
    period_s: float,
    concentration: float,
    *,
    minimum_concentration: float = 2.0,
) -> dict:
    if (
        not math.isfinite(time_s) or time_s < 0 or phase is None
        or not math.isfinite(phase) or not math.isfinite(period_s) or period_s <= 0
        or not math.isfinite(concentration) or concentration < 0
        or not math.isfinite(minimum_concentration) or minimum_concentration < 0
    ):
        return {"status": "abstain", "candidate_time_s": None}
    if concentration < minimum_concentration:
        return {
            "status": "abstain",
            "candidate_time_s": None,
            "reason": "circular phase concentration below configured threshold",
        }
    phase_cycles = (phase % (2 * math.pi)) / (2 * math.pi)
    grid_phase_s = phase_cycles * period_s
    candidate = grid_phase_s + round((time_s - grid_phase_s) / period_s) * period_s
    return {
        "status": "phase_grid_candidate",
        "candidate_time_s": max(0.0, candidate),
        "warning": "Hypothesis only; no beat snapping without independently adequate rhythm evidence.",
    }


def hypothesis_from_observations(
    times_s,
    *,
    period_s: float,
    phase_rad: float = 0.0,
    concentration: float = 0.0,
    observation_concentration: float = 1.0,
    process_variance_rad2: float = 0.0,
) -> dict:
    """Fuse explicit circular observations after phase propagation; no beat detector."""
    times = np.asarray(times_s, dtype=np.float64)
    if (
        times.ndim != 1 or len(times) > 10000 or not np.isfinite(times).all()
        or np.any(times < 0) or not math.isfinite(period_s) or period_s <= 0
    ):
        raise ValueError("invalid bounded observation times or period")
    phase, concentration = _validate(phase_rad, concentration)
    if not math.isfinite(observation_concentration) or not 0 <= observation_concentration <= _MAX_KAPPA:
        raise ValueError("observation concentration is outside its stable range")
    observations = []
    for time_s in times:
        predicted = predict_von_mises(phase, concentration, process_variance_rad2)
        phase = predicted["phase_rad"]
        concentration = predicted["concentration"]
        observation_phase = (2 * math.pi * (time_s % period_s) / period_s)
        fused = fuse_von_mises(
            phase, concentration, observation_phase, observation_concentration
        )
        if fused["phase_rad"] is None:
            continue
        phase, concentration = fused["phase_rad"], fused["concentration"]
        observations.append({"time_s": float(time_s), **fused})
    return {
        "status": "observed_circular_hypothesis" if observations else "abstain",
        "period_s": period_s,
        "observations": observations,
        "phase_rad": phase if observations else None,
        "concentration": concentration if observations else 0.0,
        "downbeat_verified": False,
        "warning": "No meter, downbeat, or semantic musical interpretation is established.",
    }
