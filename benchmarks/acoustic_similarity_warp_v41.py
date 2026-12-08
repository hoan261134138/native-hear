"""Ablate constrained local alignment on independently generated event orders."""
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acoustic_similarity_v40 import _compare_signatures, _signature


SAMPLE_RATE = 16000
PATTERN_COUNT = 12
WARP_VARIANTS = 3
EVENT_COUNT = 10
FREQUENCIES = (130, 410, 1250, 3500)


def _event(order, seed):
    rng = np.random.default_rng(seed)
    samples = np.zeros(round(2.2 * SAMPLE_RATE))
    for index, band in enumerate(order):
        start = round((.05 + index * .20) * SAMPLE_RATE)
        length = round(.085 * SAMPLE_RATE)
        time_s = np.arange(length) / SAMPLE_RATE
        frequency = FREQUENCIES[band]
        tone = np.sin(2 * np.pi * frequency * time_s)
        tone += .18 * np.sin(2 * np.pi * frequency * 1.013 * time_s)
        samples[start:start + length] += (
            tone * np.exp(-time_s * 16) * signal.windows.tukey(length, .25)
        )
    return samples + rng.normal(0, .00002, len(samples))


def _warp(samples, seed):
    rng = np.random.default_rng(seed)
    output_knots = np.linspace(0, 1, 7)
    source_knots = np.r_[0, np.cumsum(rng.uniform(.07, .28, 6))]
    source_knots /= source_knots[-1]
    source_positions = np.interp(
        np.linspace(0, 1, len(samples)), output_knots, source_knots
    )
    warped = np.interp(source_positions, np.linspace(0, 1, len(samples)), samples)
    impulse = np.r_[1., np.zeros(300), .25, np.zeros(200), .1]
    reverberant = signal.fftconvolve(warped, impulse)[:len(warped)]
    return reverberant + np.random.default_rng(seed + 1000).normal(
        0, .00008, len(warped)
    )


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
    rng = np.random.default_rng(34972)
    orders = []
    while len(orders) < PATTERN_COUNT:
        order = tuple(rng.integers(0, len(FREQUENCIES), EVENT_COUNT))
        if order not in orders:
            orders.append(order)

    references = {
        f"pattern_{index}": _event(order, index)
        for index, order in enumerate(orders)
    }
    reference_signatures = {
        label: _signature(waveform, SAMPLE_RATE)
        for label, waveform in references.items()
    }
    records = []
    query_latencies = []
    for target_index, order in enumerate(orders):
        for variant in range(WARP_VARIANTS):
            query = _warp(
                references[f"pattern_{target_index}"],
                500 + target_index + variant * 20,
            )
            query_signature = _signature(query, SAMPLE_RATE)
            fixed_scores = {}
            aligned_scores = {}
            started = time.perf_counter_ns()
            for label, reference_signature in reference_signatures.items():
                comparison = _compare_signatures(
                    query_signature, reference_signature, SAMPLE_RATE
                )
                components = comparison["components"]
                fixed_scores[label] = (
                    .7 * components["temporal_structure"]
                    + .3 * components["spectral_profile"]
                )
                aligned_scores[label] = comparison["similarity"]
            query_latencies.append(time.perf_counter_ns() - started)

            fixed_rank = sorted(
                fixed_scores, key=lambda label: (-fixed_scores[label], label)
            )
            aligned_rank = sorted(
                aligned_scores, key=lambda label: (-aligned_scores[label], label)
            )
            records.append({
                "target": f"pattern_{target_index}",
                "warp_variant": variant,
                "fixed_top1": fixed_rank[0],
                "aligned_top1": aligned_rank[0],
                "fixed_margin": (
                    fixed_scores[fixed_rank[0]] - fixed_scores[fixed_rank[1]]
                ),
                "aligned_margin": (
                    aligned_scores[aligned_rank[0]]
                    - aligned_scores[aligned_rank[1]]
                ),
            })

    fixed_correct = sum(row["fixed_top1"] == row["target"] for row in records)
    aligned_correct = sum(row["aligned_top1"] == row["target"] for row in records)
    latencies_ms = [value / 1e6 for value in query_latencies]
    print(json.dumps({
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_model": _cpu_model(),
        },
        "workload": {
            "sample_rate_hz": SAMPLE_RATE,
            "independent_patterns": PATTERN_COUNT,
            "events_per_pattern": EVENT_COUNT,
            "band_families": FREQUENCIES,
            "references_per_query": PATTERN_COUNT,
            "piecewise_warp_variants_per_pattern": WARP_VARIANTS,
            "reverb_and_noise": True,
            "total_queries": len(records),
        },
        "fixed_alignment_top1": {
            "correct": fixed_correct,
            "accuracy": fixed_correct / len(records),
            "mean_top1_margin": statistics.mean(
                row["fixed_margin"] for row in records
            ),
        },
        "constrained_alignment_top1": {
            "correct": aligned_correct,
            "accuracy": aligned_correct / len(records),
            "mean_top1_margin": statistics.mean(
                row["aligned_margin"] for row in records
            ),
        },
        "comparison_latency_ms_per_query": {
            "references": PATTERN_COUNT,
            "median": statistics.median(latencies_ms),
            "p95": sorted(latencies_ms)[
                math.ceil(.95 * len(latencies_ms)) - 1
            ],
        },
        "cases": records,
        "limitations": [
            "Procedural synthetic event families only; no real SFX or semantic labels.",
            "Warp curves, reverb, and noise are controlled simulations, not broad invariance evidence.",
            "Reference ranking is not calibrated confidence or semantic recognition.",
            "Linux comparison-stage timing is not full retrieval or target-hardware performance.",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
