"""Benchmark identical-grid spectral-track normalization against interpolation."""
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from advanced import _normalize_spectral_tracks

FRAME_COUNT = 12000
ITERATIONS = 128
REPETITIONS = 7


def _nearest_rank(values, percentile):
    return sorted(values)[math.ceil(percentile * len(values)) - 1]


def _reference_normalize(tracks):
    grid = tracks[0][0]
    normalized = [
        np.interp(grid, times, values / max(values.max(), 1e-12))
        for times, values in tracks
    ]
    return grid, np.mean(normalized, axis=0)


def _worker(mode):
    grid = np.arange(FRAME_COUNT, dtype=np.float64) * .005
    tracks = [
        (grid.copy(), np.maximum(0, np.sin(np.arange(FRAME_COUNT) * scale)) ** 2)
        for scale in (.031, .047, .073)
    ]
    function = _reference_normalize if mode == "reference" else _normalize_spectral_tracks
    durations = []
    start_cpu = time.process_time()
    result = None
    for _ in range(ITERATIONS):
        start = time.perf_counter_ns()
        result = function(tracks)
        durations.append(time.perf_counter_ns() - start)
    cpu_seconds = time.process_time() - start_cpu
    expected = _reference_normalize(tracks)
    np.testing.assert_array_equal(result[0], expected[0])
    np.testing.assert_array_equal(result[1], expected[1])
    return {
        "mode": mode,
        "iterations": ITERATIONS,
        "durations_ns": durations,
        "cpu_seconds": cpu_seconds,
    }


def _run_worker(mode):
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker", mode],
        capture_output=True,
        check=True,
        text=True,
        timeout=120,
    )
    return json.loads(completed.stdout)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(_worker(sys.argv[2]), sort_keys=True))
        return
    reports = {
        mode: [_run_worker(mode) for _ in range(REPETITIONS)]
        for mode in ("reference", "optimized")
    }
    durations = {
        mode: [value for report in runs for value in report["durations_ns"]]
        for mode, runs in reports.items()
    }
    summaries = {
        mode: {
            "observations": len(values),
            "median_call_ms": statistics.median(values) / 1e6,
            "p95_call_ms": _nearest_rank(values, .95) / 1e6,
            "median_cpu_seconds": statistics.median(
                report["cpu_seconds"] for report in reports[mode]
            ),
        }
        for mode, values in durations.items()
    }
    print(json.dumps({
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_model": _cpu_model(),
        },
        "workload": {
            "frames_per_track": FRAME_COUNT,
            "tracks": 3,
            "iterations_per_process": ITERATIONS,
            "fresh_processes_per_mode": REPETITIONS,
            "all_grids_identical": True,
        },
        "reference_path": summaries["reference"],
        "optimized_path": summaries["optimized"],
        "median_speedup": (
            summaries["reference"]["median_call_ms"]
            / summaries["optimized"]["median_call_ms"]
        ),
    }, indent=2, sort_keys=True))


def _cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="ascii") as cpuinfo:
            for line in cpuinfo:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


if __name__ == "__main__":
    main()
