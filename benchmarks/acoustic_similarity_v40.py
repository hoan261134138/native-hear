"""Compare v0.40 temporal retrieval with v0.12 global descriptors on synthetic motifs."""
import json
import itertools
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acoustic_similarity_v40 import rank_acoustic_references
from acoustic_v7 import describe as spectral
from auditory_v9 import describe as auditory

SAMPLE_RATE = 16000
_ORDER_FAMILY = tuple(sorted(set(
    itertools.permutations((0, 0, 1, 1, 2, 2, 3, 3))
)))
ORDERS = tuple(
    _ORDER_FAMILY[index]
    for index in np.random.default_rng(20261208).choice(
        len(_ORDER_FAMILY), 8, replace=False
    )
)


def _event(order, seed):
    rng = np.random.default_rng(seed)
    samples = np.zeros(round(1.35 * SAMPLE_RATE))
    for index, band in enumerate(order):
        start = round((.04 + index * .13) * SAMPLE_RATE)
        length = round(.05 * SAMPLE_RATE)
        time_s = np.arange(length) / SAMPLE_RATE
        frequency = (110, 430, 1600, 3900)[band]
        if band == 3:
            tone = signal.sosfilt(
                signal.butter(2, [2800, 6500], btype="bandpass",
                              fs=SAMPLE_RATE, output="sos"),
                rng.normal(size=length),
            )
        else:
            tone = np.sin(2 * np.pi * frequency * time_s)
            tone += .25 * np.sin(2 * np.pi * frequency * 2.01 * time_s)
        samples[start:start + length] += (
            tone * np.exp(-time_s * 24) * signal.windows.hann(length)
        )
    return samples + rng.normal(0, .0001, len(samples))


def _legacy_views(waveform):
    return tuple(
        np.arcsinh(view)
        for view in (
            spectral(waveform[:, None], SAMPLE_RATE),
            auditory(waveform[:, None], SAMPLE_RATE),
        )
    )


def _query(reference, mode, rng):
    if mode == "gain":
        return reference * 2.5
    if mode == "highpass_speed":
        sped = signal.resample(reference, round(len(reference) / 1.2))
        filtered = signal.sosfilt(
            signal.butter(2, 350, btype="highpass", fs=SAMPLE_RATE, output="sos"),
            sped,
        )
        return filtered * 1.7 + rng.normal(0, .0005, len(filtered))
    if mode == "lowpass":
        return signal.sosfilt(
            signal.butter(2, 1600, btype="lowpass", fs=SAMPLE_RATE, output="sos"),
            reference,
        ) * .45
    if mode == "reverb_noise":
        impulse = np.zeros(round(.09 * SAMPLE_RATE))
        impulse[0] = 1
        impulse[round(.025 * SAMPLE_RATE)] = .35
        impulse[round(.06 * SAMPLE_RATE)] = .15
        reverberant = signal.fftconvolve(reference, impulse)[:len(reference)]
        return reverberant + rng.normal(0, .00035, len(reverberant))
    raise ValueError(mode)


def _cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="ascii") as cpuinfo:
            for line in cpuinfo:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def main():
    cases = []
    latencies = []
    for target_index, order in enumerate(ORDERS):
        references = {
            f"pattern_{index}": _event(candidate_order, 300 + index)
            for index, candidate_order in enumerate(ORDERS)
        }
        reference_views = {
            label: _legacy_views(reference)
            for label, reference in references.items()
        }
        for mode_index, mode in enumerate((
            "gain", "highpass_speed", "lowpass", "reverb_noise"
        )):
            query = _query(references[f"pattern_{target_index}"], mode,
                           np.random.default_rng(900 + target_index * 3 + mode_index))
            started = time.perf_counter()
            ranked = rank_acoustic_references(query, SAMPLE_RATE, references)
            latencies.append(time.perf_counter() - started)
            query_views = _legacy_views(query)
            baseline = sorted(
                (
                    (
                        float(np.mean([
                            np.sqrt(np.mean((query_view - reference_view) ** 2))
                            for query_view, reference_view in zip(
                                query_views, reference_views[label]
                            )
                        ])),
                        label,
                    )
                    for label in references
                ),
                key=lambda row: (row[0], row[1]),
            )
            temporal = {row["reference"]: row["similarity"] for row in ranked}
            old = {label: distance for distance, label in baseline}
            combined = sorted(
                (
                    .5 * (1 - math.exp(-old[label]))
                    + .5 * (1 - temporal[label]),
                    label,
                )
                for label in references
            )
            cases.append({
                "target": f"pattern_{target_index}",
                "transformation": mode,
                "legacy_top1": baseline[0][1],
                "combined_top1": combined[0][1],
            })
    old_correct = sum(row["legacy_top1"] == row["target"] for row in cases)
    new_correct = sum(row["combined_top1"] == row["target"] for row in cases)
    print(json.dumps({
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_model": _cpu_model(),
            "sample_rate_hz": SAMPLE_RATE,
        },
        "workload": {
            "independent_patterns": len(ORDERS),
            "transformations_per_pattern": 4,
            "reference_count": len(ORDERS),
            "total_queries": len(cases),
        },
        "legacy_global_feature_distance_top1_correct": old_correct,
        "legacy_global_feature_distance_top1_accuracy": old_correct / len(cases),
        "combined_temporal_top1_correct": new_correct,
        "combined_temporal_top1_accuracy": new_correct / len(cases),
        "added_comparison_latency_ms": {
            "median": statistics.median(latencies) * 1000,
            "p95": sorted(latencies)[math.ceil(.95 * len(latencies)) - 1] * 1000,
        },
        "cases": cases,
        "limitations": [
            "Procedural synthetic event families only; no real SFX or semantic labels.",
            "Tests global speed change, static filtering and gain, not local tempo or broad noise/reverb robustness.",
            "Top-1 ranking is not calibrated confidence or precision/recall.",
            "Linux/Python measurements are not Ryzen 5 5500U results.",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
