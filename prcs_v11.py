"""Bounded native-rate acoustic evidence frontend.

The reassigned values are feature evidence, not semantic labels or physical
source locations. STFT conventions are explicit: centered, zero-extended
frames; Fourier kernel exp(-j*w*n); window derivative in samples.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import signal


VERSION = "prcs-v11"
TIMESCALES_S = (0.008, 0.024, 0.064)
FEATURE_CHANNELS = 705
MAX_SECONDS = 8
MAX_SAMPLE_RATE = 96000
MAX_BANDS = 64


@dataclass(frozen=True)
class _Scale:
    window_samples: int
    hop_samples: int
    window: np.ndarray
    derivative: np.ndarray
    offsets: np.ndarray
    nfft: int
    frequencies_hz: np.ndarray


def _validate_audio(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if type(sample_rate) is not int or not 8000 <= sample_rate <= MAX_SAMPLE_RATE:
        raise ValueError("sample rate must be an integer from 8 to 96 kHz")
    x = np.asarray(samples)
    if x.ndim == 1:
        x = x[:, None]
    if (
        x.ndim != 2 or x.shape[1] not in (1, 2) or not len(x)
        or len(x) > sample_rate * MAX_SECONDS
        or np.iscomplexobj(x) or not np.isfinite(x).all()
    ):
        raise ValueError("expected finite mono/stereo PCM of at most 8 seconds")
    return np.asarray(x, dtype=np.float64)


def _make_scale(sample_rate: int, duration_s: float, hop_s: float) -> _Scale:
    size = max(32, min(8192, int(round(sample_rate * duration_s))))
    if size % 2:
        size += 1
    window = signal.windows.hann(size, sym=False).astype(np.float64)
    derivative = np.gradient(window)
    offsets = np.arange(size, dtype=np.float64) - size // 2
    nfft = 1 << (size - 1).bit_length()
    return _Scale(
        size,
        max(1, int(round(sample_rate * hop_s))),
        window,
        derivative,
        offsets,
        nfft,
        np.fft.rfftfreq(nfft, 1 / sample_rate),
    )


def _erb_weights(frequencies_hz: np.ndarray, sample_rate: int, bands: int) -> np.ndarray:
    if type(bands) is not int or not 4 <= bands <= MAX_BANDS:
        raise ValueError("bands must be an integer from 4 to 64")
    erb = lambda f: 21.4 * np.log10(1 + 0.00437 * f)
    hz = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
    edges = hz(np.linspace(erb(30), erb(sample_rate / 2), bands + 2))
    centers = edges[1:-1]
    left = (
        frequencies_hz[None, :] - edges[:-2, None]
    ) / (centers - edges[:-2])[:, None]
    right = (
        edges[2:, None] - frequencies_hz[None, :]
    ) / (edges[2:] - centers)[:, None]
    weights = np.maximum(
        0.0,
        np.minimum(left, right),
    )
    sums = weights.sum(axis=1, keepdims=True)
    return weights / np.maximum(sums, 1e-20)


def _batched_spectra(
    x: np.ndarray, scale: _Scale, start_frame: int, stop_frame: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return bounded frame batches: base, time-window, derivative-window FFTs."""
    centers = np.arange(start_frame, stop_frame) * scale.hop_samples
    half = scale.window_samples // 2
    frame_indices = centers[:, None] + np.arange(scale.window_samples)[None, :] - half
    valid = (frame_indices[:, 0] >= 0) & (frame_indices[:, -1] < len(x))
    padded = np.pad(x, ((half, half), (0, 0)))
    frames = padded[frame_indices + half]
    frames = np.transpose(frames, (2, 0, 1))
    # Keep only one scale and at most 64 frames live at once.
    base = np.fft.rfft(frames * scale.window, n=scale.nfft, axis=-1)
    time_weighted = np.fft.rfft(
        frames * (scale.window * scale.offsets), n=scale.nfft, axis=-1
    )
    derivative = np.fft.rfft(frames * scale.derivative, n=scale.nfft, axis=-1)
    return base, time_weighted, derivative, valid


def _analyze_scale(
    x: np.ndarray, sample_rate: int, duration_s: float, hop_s: float, bands: int,
) -> dict:
    scale = _make_scale(sample_rate, duration_s, hop_s)
    frame_count = (len(x) + scale.hop_samples - 1) // scale.hop_samples
    band_weights = _erb_weights(scale.frequencies_hz, sample_rate, bands)
    channels = x.shape[1]
    raw_power = np.zeros((frame_count, channels, bands), dtype=np.float64)
    reassigned_power = np.zeros_like(raw_power)
    phase_residual = np.zeros((frame_count, channels, bands), dtype=np.float64)
    valid_frames = np.zeros(frame_count, dtype=bool)
    coherence = np.full((frame_count, bands), np.nan, dtype=np.float64)
    interchannel_phase = np.full_like(coherence, np.nan)
    interchannel_level_db = np.full_like(coherence, np.nan)
    reassigned_time_s = np.full(frame_count, np.nan, dtype=np.float64)
    reassigned_frequency_hz = np.full((frame_count, bands), np.nan, dtype=np.float64)
    frequency_rad = 2 * np.pi * scale.frequencies_hz / sample_rate
    absolute_floor = max(1e-30, np.sqrt(np.mean(x * x)) * scale.window.sum() * 1e-12)
    previous = None

    for batch_start in range(0, frame_count, 64):
        batch_stop = min(frame_count, batch_start + 64)
        z, zt, zd, supported = _batched_spectra(x, scale, batch_start, batch_stop)
        power = np.abs(z) ** 2
        raw_power[batch_start:batch_stop] = np.einsum(
            "cfk,bk->fcb", power, band_weights, optimize=True
        )
        denominator = np.abs(z)
        frame_peak = denominator.max(axis=-1, keepdims=True)
        frame_indices = (
            np.arange(batch_start, batch_stop)[:, None] * scale.hop_samples
            + scale.offsets.astype(np.int64)[None, :]
        )
        frame_samples = x[np.clip(frame_indices, 0, len(x) - 1)]
        frame_rms = np.sqrt(np.mean(np.abs(frame_samples) ** 2, axis=1))
        threshold = np.maximum(
            absolute_floor,
            np.maximum(frame_peak * 1e-7, frame_rms.T[:, :, None] * scale.window.sum() * 1e-8),
        )
        stable = denominator > threshold
        ratio_t = np.divide(zt, z, out=np.zeros_like(zt), where=stable)
        ratio_d = np.divide(zd, z, out=np.zeros_like(zd), where=stable)
        corrected_time = (
            np.arange(batch_start, batch_stop)[None, :, None]
            * scale.hop_samples
            + np.real(ratio_t)
        )
        corrected_omega = frequency_rad[None, None, :] - np.imag(ratio_d)
        corrected_hz = corrected_omega * sample_rate / (2 * np.pi)
        eligible = stable & (power > 0) & (corrected_hz >= 0) & (corrected_hz <= sample_rate / 2)
        valid_frames[batch_start:batch_stop] = supported

        # Reassignment uses linear binning in time and ERB frequency. Energy
        # outside observed time support is deliberately not folded onto edges.
        for local in range(batch_stop - batch_start):
            frame = batch_start + local
            if not supported[local]:
                continue
            for channel in range(channels):
                mask = eligible[channel, local]
                if not np.any(mask):
                    continue
                t_samples = corrected_time[channel, local, mask]
                f_hz = corrected_hz[channel, local, mask]
                weights = power[channel, local, mask]
                t_index = np.rint(t_samples / scale.hop_samples).astype(np.int64)
                in_record = (
                    (t_samples >= 0) & (t_samples <= len(x) - 1)
                    & (t_index >= 0) & (t_index < frame_count)
                )
                if not np.any(in_record):
                    continue
                frequency_centers = band_weights @ scale.frequencies_hz
                f_band = np.argmin(
                    np.abs(f_hz[:, None] - frequency_centers[None, :]),
                    axis=1,
                )
                # The nearest band center is selected; raw energy retains the
                # smoother overlapping ERB-bank representation.
                np.add.at(
                    reassigned_power[:, channel],
                    (t_index[in_record], f_band[in_record]),
                    weights[in_record],
                )
                valid_times = t_samples[in_record] / sample_rate
                reassigned_time_s[frame] = float(np.average(valid_times, weights=weights[in_record]))
                reassigned_frequency_hz[frame] = np.array([
                    np.average(
                        f_hz[in_record][f_band[in_record] == b],
                        weights=weights[in_record][f_band[in_record] == b],
                    )
                    if np.any(f_band[in_record] == b) else np.nan
                    for b in range(bands)
                ])

        preceding = (
            np.concatenate((previous, z[:, :-1, :]), axis=1)
            if previous is not None
            else np.concatenate((np.zeros_like(z[:, :1, :]), z[:, :-1, :]), axis=1)
        )
        predicted = preceding * np.exp(
            1j * frequency_rad[None, None, :] * scale.hop_samples
        )
        residual = np.abs(z - predicted)
        nondecreasing = np.abs(z) >= np.abs(preceding)
        if previous is None:
            nondecreasing[:, 0, :] = False
        residual *= nondecreasing
        phase_residual[batch_start:batch_stop] = np.einsum(
            "cfk,bk->fcb", residual, band_weights, optimize=True
        )
        previous = z[:, -1:, :].copy()

        if channels == 2:
            cross = z[0] * np.conj(z[1])
            p0 = np.abs(z[0]) ** 2
            p1 = np.abs(z[1]) ** 2
            cross_b = np.einsum("fk,bk->fb", cross, band_weights, optimize=True)
            p0_b = np.einsum("fk,bk->fb", p0, band_weights, optimize=True)
            p1_b = np.einsum("fk,bk->fb", p1, band_weights, optimize=True)
            norm = np.sqrt(p0_b * p1_b)
            evidence_floor = np.maximum(
                absolute_floor ** 2, norm.max(axis=1, keepdims=True) * 1e-8
            )
            has_evidence = norm > evidence_floor
            coherence_batch = np.divide(
                np.abs(cross_b), norm, out=np.full_like(norm, np.nan),
                where=has_evidence,
            )
            coherence[batch_start:batch_stop] = np.clip(coherence_batch, 0, 1)
            phase_batch = np.angle(cross_b)
            phase_batch[~has_evidence] = np.nan
            interchannel_phase[batch_start:batch_stop] = phase_batch
            level_batch = 10 * np.log10(
                np.maximum(p0_b, 1e-30) / np.maximum(p1_b, 1e-30)
            )
            level_batch[~has_evidence] = np.nan
            interchannel_level_db[batch_start:batch_stop] = level_batch

    raw_power[~valid_frames] = 0
    reassigned_power[~valid_frames] = 0
    phase_residual[~valid_frames] = 0
    return {
        "window_samples": scale.window_samples,
        "hop_samples": scale.hop_samples,
        "time_s": np.arange(frame_count) * scale.hop_samples / sample_rate,
        "valid_frame": valid_frames,
        "erb_power": raw_power,
        "reassigned_erb_power": reassigned_power,
        "complex_phase_residual": phase_residual,
        "reassigned_time_s": reassigned_time_s,
        "reassigned_frequency_hz_by_band": reassigned_frequency_hz,
        "interchannel_coherence": coherence,
        "interchannel_phase_rad": interchannel_phase,
        "interchannel_level_db": interchannel_level_db,
    }


def analyze_prcs(
    samples: np.ndarray,
    sample_rate: int,
    *,
    bands: int = 32,
    hop_s: float = 0.005,
) -> dict:
    """Extract native-rate, multiscale ERB and complex reassignment evidence."""
    x = _validate_audio(samples, sample_rate)
    if not math.isfinite(hop_s) or not 0.001 <= hop_s <= 0.02:
        raise ValueError("hop_s must be finite and between 1 and 20 ms")
    scales = [
        _analyze_scale(x, sample_rate, duration, hop_s, bands)
        for duration in TIMESCALES_S
    ]
    return {
        "version": VERSION,
        "sample_rate": sample_rate,
        "channels": x.shape[1],
        "sample_count": len(x),
        "coverage": "complete_samples_with_centered_zero_extension",
        "timescales_s": list(TIMESCALES_S),
        "stereo_measurement_domain": "electrical_interchannel_evidence_not_physical_localization",
        "scales": scales,
        "semantic_recognition_available": False,
        "warning": "Reassigned features and salience cues are uncalibrated acoustic measurements, not source identities.",
    }


def pack_model_features(report: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pack the exact 5 ms PRCS grid into a fixed 705-channel neural input."""
    if report.get("version") != VERSION or len(report.get("scales", ())) != 3:
        raise ValueError("compatible three-scale PRCS report required")
    grids = [np.asarray(scale["time_s"], dtype=np.float64) for scale in report["scales"]]
    if any(grid.shape != grids[0].shape or not np.array_equal(grid, grids[0]) for grid in grids[1:]):
        raise ValueError("PRCS scales must share an exact time grid")
    frames = len(grids[0])
    pieces = []
    for scale in report["scales"]:
        for key in ("erb_power", "reassigned_erb_power", "complex_phase_residual"):
            values = np.asarray(scale[key], dtype=np.float64)
            if values.ndim != 3 or values.shape[0] != frames or values.shape[-1] != 32:
                raise ValueError("model packing requires 32-band evidence on the shared grid")
            for channel in range(2):
                feature = values[:, channel, :] if channel < values.shape[1] else np.zeros((frames, 32))
                pieces.append(np.log1p(np.maximum(feature, 0)).T)
    stereo = report["scales"][1]
    for key in (
        "interchannel_coherence", "interchannel_phase_rad", "interchannel_level_db",
    ):
        values = np.asarray(stereo[key], dtype=np.float64)
        if values.shape != (frames, 32):
            raise ValueError("stereo evidence does not share the PRCS feature grid")
        if key == "interchannel_coherence":
            packed = np.nan_to_num(values, nan=0.0).clip(0, 1)
        elif key == "interchannel_phase_rad":
            packed = np.stack((np.nan_to_num(np.cos(values)), np.nan_to_num(np.sin(values))), axis=0)
            pieces.extend(packed.transpose(0, 2, 1))
            continue
        else:
            packed = np.nan_to_num(values, nan=0.0, posinf=120.0, neginf=-120.0).clip(-120, 120) / 120
        pieces.append(packed.T)
    channel_presence = np.full(
        (1, frames), float(report["channels"] == 2), dtype=np.float64
    )
    pieces.append(channel_presence)
    output = np.concatenate(pieces, axis=0)
    if output.shape != (FEATURE_CHANNELS, frames) or not np.isfinite(output).all():
        raise ValueError("packed model feature shape or values are invalid")
    return output.astype(np.float32), grids[0]


def summarize_prcs(report: dict) -> dict:
    """Return bounded JSON-safe descriptors without serializing frame matrices."""
    if report.get("version") != VERSION or len(report.get("scales", ())) != 3:
        raise ValueError("compatible PRCS report required")

    def finite_list(values):
        return [float(value) if np.isfinite(value) else None for value in values]

    summaries = []
    for scale in report["scales"]:
        valid = np.asarray(scale["valid_frame"], dtype=bool)
        if not np.any(valid):
            means = np.zeros(32)
            reassigned_means = np.zeros(32)
            phase_means = np.zeros(32)
            frequency_medians = np.full(32, np.nan)
        else:
            means = np.asarray(scale["erb_power"])[valid].mean(axis=(0, 1))
            reassigned_means = np.asarray(scale["reassigned_erb_power"])[valid].mean(axis=(0, 1))
            phase_means = np.asarray(scale["complex_phase_residual"])[valid].mean(axis=(0, 1))
            frequency = np.asarray(scale["reassigned_frequency_hz_by_band"])[valid]
            frequency_medians = np.array([
                np.median(frequency[np.isfinite(frequency[:, band]), band])
                if np.isfinite(frequency[:, band]).any() else np.nan
                for band in range(frequency.shape[1])
            ])
        spatial = {}
        for key in (
            "interchannel_coherence", "interchannel_phase_rad", "interchannel_level_db",
        ):
            values = np.asarray(scale[key])
            spatial[key] = [
                float(np.nanmean(values[valid, band]))
                if report["channels"] == 2 and np.isfinite(values[valid, band]).any()
                else None
                for band in range(values.shape[1])
            ]
        summaries.append({
            "window_samples": scale["window_samples"],
            "hop_samples": scale["hop_samples"],
            "frame_count": len(valid),
            "valid_frame_count": int(valid.sum()),
            "mean_erb_power": finite_list(means),
            "mean_reassigned_erb_power": finite_list(reassigned_means),
            "mean_complex_phase_residual": finite_list(phase_means),
            "median_reassigned_frequency_hz": finite_list(frequency_medians),
            "electrical_stereo_band_means": spatial,
        })
    return {
        "version": VERSION,
        "sample_rate": report["sample_rate"],
        "sample_count": report["sample_count"],
        "channels": report["channels"],
        "timescales_s": list(report["timescales_s"]),
        "time_grid_start_s": float(report["scales"][0]["time_s"][0]),
        "time_grid_end_s": float(report["scales"][0]["time_s"][-1]),
        "summary_only": True,
        "scales": summaries,
        "semantic_recognition_available": False,
        "warning": report["warning"],
    }
