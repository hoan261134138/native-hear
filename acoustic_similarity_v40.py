"""Reference-based acoustic comparison without semantic labels or learned weights."""
from __future__ import annotations

import numpy as np
from scipy import fft, signal

from nativeear import audio


_BANDS = 32
_MAX_SECONDS = 20
_SIGNATURE_FRAMES = 96
_DTW_BAND_FRAMES = 12
_DTW_STEP_PENALTY = 0.02


def _unit(values):
    values = np.asarray(values, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return values / norm


def _signature(x, sample_rate):
    source = np.asarray(x)
    sample_count = source.shape[0] if source.ndim in (1, 2) else 0
    if sample_count > _MAX_SECONDS * sample_rate:
        raise ValueError(f"audio exceeds {_MAX_SECONDS} seconds")
    x = audio(x, sample_rate)

    nperseg = min(len(x), max(16, round(sample_rate * .032)))
    nfft = fft.next_fast_len(max(256, nperseg))
    hop = max(1, round(sample_rate * .01))
    frequencies, _, spectrum = signal.stft(
        x.T,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg - min(hop, nperseg),
        nfft=nfft,
        boundary="zeros",
        padded=True,
        axis=-1,
    )
    power = np.abs(spectrum) ** 2
    nyquist = sample_rate / 2
    edges = np.geomspace(20, nyquist, _BANDS + 1)
    band_power = np.zeros((_BANDS, power.shape[-1], x.shape[1]))
    usable = frequencies >= 20
    for band, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        selected = usable & (frequencies >= low) & (frequencies < high)
        if band == _BANDS - 1:
            selected |= frequencies == nyquist
        if selected.any():
            band_power[band] = power[:, selected, :].mean(axis=1).T

    total_power = band_power.sum(axis=(0, 2))
    if not np.any(total_power > 1e-24):
        return {
            "profile": None,
            "temporal": None,
            "temporal_matrix": None,
            "spatial": None,
            "active_frames": 0,
            "active_duration_s": 0.0,
            "channel_count": x.shape[1],
            "sample_rate": sample_rate,
        }

    active = total_power > max(float(total_power.max()) * 1e-10, 1e-24)
    indices = np.flatnonzero(active)
    first, last = int(indices[0]), int(indices[-1]) + 1
    active_power = band_power[:, first:last, :]
    pooled = active_power.mean(axis=2)
    floor = max(float(pooled.max()) * 1e-12, 1e-24)

    log_profile = np.log(pooled.mean(axis=1) + floor)
    profile = _unit(log_profile - log_profile.mean())
    log_bands = np.log(pooled + floor)
    centered = log_bands - np.median(log_bands, axis=1, keepdims=True)
    scales = 1.4826 * np.median(np.abs(centered), axis=1, keepdims=True)
    scales = np.maximum(scales, np.std(centered, axis=1, keepdims=True))
    dynamic_bands = np.divide(
        centered,
        scales,
        out=np.zeros_like(centered),
        where=scales > 1e-7,
    )
    envelope = np.log(np.maximum(pooled.sum(axis=0), floor))
    envelope -= np.median(envelope)
    envelope_scale = max(float(np.std(envelope)), 1e-7)
    envelope /= envelope_scale
    temporal = np.concatenate((dynamic_bands, envelope[None, :]), axis=0)
    temporal = np.clip(temporal, -4, 4)
    if np.max(np.std(temporal, axis=1)) < 1e-5:
        temporal_signature = None
        temporal_matrix = None
    else:
        source_positions = np.linspace(0.0, 1.0, temporal.shape[1])
        target_positions = np.linspace(0.0, 1.0, _SIGNATURE_FRAMES)
        resampled = np.vstack([
            np.interp(target_positions, source_positions, row)
            for row in temporal
        ])
        temporal_matrix = resampled
        temporal_signature = _unit(resampled.ravel())

    spatial = None
    if x.shape[1] == 2:
        channel_power = active_power.mean(axis=1)
        left = np.log(channel_power[:, 0] + floor)
        right = np.log(channel_power[:, 1] + floor)
        spatial = _unit(left - right)

    return {
        "profile": profile,
        "temporal": temporal_signature,
        "temporal_matrix": temporal_matrix,
        "spatial": spatial,
        "active_frames": last - first,
        "active_duration_s": max(0, last - first - 1) * hop / sample_rate,
        "channel_count": x.shape[1],
        "sample_rate": sample_rate,
    }


def _cosine_similarity(left, right):
    if left is None or right is None:
        return None
    return float(np.clip((np.dot(left, right) + 1) / 2, 0, 1))


def _locally_aligned_similarity(left, right):
    """Compare temporal frames with a band-limited monotone DTW path."""
    if left is None or right is None:
        return None
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("temporal signatures must have matching 2D shapes")

    left_norm = np.linalg.norm(left, axis=0)
    right_norm = np.linalg.norm(right, axis=0)
    left_unit = np.divide(
        left,
        left_norm[None, :],
        out=np.zeros_like(left),
        where=left_norm[None, :] > 1e-10,
    )
    right_unit = np.divide(
        right,
        right_norm[None, :],
        out=np.zeros_like(right),
        where=right_norm[None, :] > 1e-10,
    )
    cosine = np.clip(left_unit.T @ right_unit, -1, 1)
    frame_similarity = (cosine + 1) / 2
    both_silent = (
        (left_norm[:, None] <= 1e-10)
        & (right_norm[None, :] <= 1e-10)
    )
    one_silent = (
        (left_norm[:, None] <= 1e-10)
        ^ (right_norm[None, :] <= 1e-10)
    )
    frame_similarity[both_silent] = 1
    frame_similarity[one_silent] = 0
    local_cost = 1 - frame_similarity

    frame_count = local_cost.shape[0]
    accumulated = np.full(
        (frame_count + 1, frame_count + 1), np.inf, dtype=np.float64
    )
    path_length = np.zeros_like(accumulated, dtype=np.int32)
    accumulated[0, 0] = 0
    for row in range(1, frame_count + 1):
        first_column = max(1, row - _DTW_BAND_FRAMES)
        last_column = min(frame_count, row + _DTW_BAND_FRAMES)
        for column in range(first_column, last_column + 1):
            predecessors = (
                accumulated[row - 1, column - 1],
                accumulated[row - 1, column] + _DTW_STEP_PENALTY,
                accumulated[row, column - 1] + _DTW_STEP_PENALTY,
            )
            choice = min(range(3), key=predecessors.__getitem__)
            if choice == 0:
                previous = (row - 1, column - 1)
            elif choice == 1:
                previous = (row - 1, column)
            else:
                previous = (row, column - 1)
            accumulated[row, column] = (
                predecessors[choice] + local_cost[row - 1, column - 1]
            )
            path_length[row, column] = path_length[previous] + 1

    steps = path_length[frame_count, frame_count]
    if steps == 0:
        return None
    distance = accumulated[frame_count, frame_count] / steps
    return float(np.clip(1 - distance, 0, 1))


def _compare_signatures(left_signature, right_signature, sample_rate):
    components = {
        "temporal_structure": _cosine_similarity(
            left_signature["temporal"], right_signature["temporal"]
        ),
        "locally_aligned_temporal_structure": _locally_aligned_similarity(
            left_signature["temporal_matrix"],
            right_signature["temporal_matrix"],
        ),
        "spectral_profile": _cosine_similarity(
            left_signature["profile"], right_signature["profile"]
        ),
        "stereo_balance": _cosine_similarity(
            left_signature["spatial"], right_signature["spatial"]
        ),
    }

    active = [
        (name, value, weight)
        for name, value, weight in (
            ("temporal_structure", components["temporal_structure"], .35),
            (
                "locally_aligned_temporal_structure",
                components["locally_aligned_temporal_structure"],
                .35,
            ),
            ("spectral_profile", components["spectral_profile"], .3),
            ("stereo_balance", components["stereo_balance"], .1),
        )
        if value is not None
    ]
    denominator = sum(weight for _, _, weight in active)
    score = (
        sum(value * weight for _, value, weight in active) / denominator
        if denominator
        else None
    )
    return {
        "similarity": float(score) if score is not None else None,
        "components": components,
        "left_active_duration_s": left_signature["active_duration_s"],
        "right_active_duration_s": right_signature["active_duration_s"],
        "global_duration_ratio": (
            left_signature["active_duration_s"]
            / right_signature["active_duration_s"]
            if right_signature["active_duration_s"] > 0
            else None
        ),
        "sample_rate": int(sample_rate),
        "channels": [
            left_signature["channel_count"],
            right_signature["channel_count"],
        ],
        "warning": (
            "Reference resemblance only; not semantic identification, calibrated "
            "confidence, local-tempo invariance, or physical source verification."
        ),
    }


def compare_acoustic_events(left, right, sample_rate):
    """Compare two observed events using timbre and normalized temporal structure.

    The temporal view is normalized to event duration and includes both fixed
    alignment and constrained local alignment. It is not a semantic classifier
    or a pitch-invariant matcher.
    """
    if isinstance(sample_rate, (bool, np.bool_)) or not isinstance(
        sample_rate, (int, np.integer)
    ):
        raise ValueError("sample_rate must be an integer")
    if not 8000 <= int(sample_rate) <= 192000:
        raise ValueError("sample_rate must be in [8000, 192000]")

    left_signature = _signature(left, int(sample_rate))
    right_signature = _signature(right, int(sample_rate))
    return _compare_signatures(left_signature, right_signature, int(sample_rate))


def rank_acoustic_references(query, sample_rate, references, *, max_results=20):
    """Rank caller-supplied waveforms by measured resemblance to a query."""
    if isinstance(sample_rate, (bool, np.bool_)) or not isinstance(
        sample_rate, (int, np.integer)
    ):
        raise ValueError("sample_rate must be an integer")
    if not 8000 <= int(sample_rate) <= 192000:
        raise ValueError("sample_rate must be in [8000, 192000]")
    if not isinstance(references, dict) or len(references) > 20:
        raise ValueError("references must be a mapping with at most 20 entries")
    if not 1 <= max_results <= 20:
        raise ValueError("max_results must be in [1, 20]")
    query_signature = _signature(query, int(sample_rate))
    results = []
    for label, reference in references.items():
        if not isinstance(label, str) or not label:
            raise ValueError("reference labels must be nonempty strings")
        reference_signature = _signature(reference, int(sample_rate))
        comparison = _compare_signatures(
            query_signature, reference_signature, int(sample_rate)
        )
        if comparison["similarity"] is not None:
            results.append({
                "reference": label,
                "similarity": comparison["similarity"],
                "components": comparison["components"],
                "global_duration_ratio": comparison["global_duration_ratio"],
                "evidence": "native_rate_multiband_temporal_similarity",
            })
    results.sort(key=lambda result: result["similarity"], reverse=True)
    return results[:max_results]
