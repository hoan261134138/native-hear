"""Compare the original and fast mono 16 kHz shared-frontend preparation."""
import json
import math
from math import gcd
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import scipy
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mono_v19 import MonoBase, mono_base
from nativeear import audio

SAMPLE_RATE = 16000
SAMPLES = 20 * SAMPLE_RATE
REPETITIONS = 7
ITERATIONS = 32


def _nearest_rank(values, percentile):
    ordered = sorted(values)
    return ordered[math.ceil(percentile * len(ordered)) - 1]


def _rss_high_water_bytes():
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _reference_mono_base(x, sr):
    a = audio(x, sr)
    y = a.mean(1)
    rms = np.sqrt(np.mean(a * a, axis=0))
    if np.sqrt(np.mean(y * y)) < .25 * max(rms):
        y = a[:, int(rms.argmax())]
    peak = float(np.max(abs(y)))
    g = gcd(sr, 16000)
    z = signal.resample_poly(y, 16000 // g, sr // g)
    return MonoBase(np.frombuffer(z.tobytes(), dtype=z.dtype), peak)


def _worker(mode):
    x = np.linspace(-1.0, 1.0, SAMPLES, dtype=np.float64)
    function = _reference_mono_base if mode == "reference" else mono_base
    before = _rss_high_water_bytes()
    durations = []
    cpu_start = time.process_time()
    result = None
    for _ in range(ITERATIONS):
        start = time.perf_counter_ns()
        result = function(x, SAMPLE_RATE)
        durations.append(time.perf_counter_ns() - start)
    cpu_seconds = time.process_time() - cpu_start
    after = _rss_high_water_bytes()
    expected = _reference_mono_base(x, SAMPLE_RATE)
    np.testing.assert_array_equal(result.samples, expected.samples)
    if result.input_peak != expected.input_peak:
        raise RuntimeError("fast path changed input peak")
    return {
        "mode": mode,
        "iterations": ITERATIONS,
        "median_call_ms": statistics.median(durations) / 1e6,
        "p95_call_ms": _nearest_rank(durations, .95) / 1e6,
        "cpu_seconds": cpu_seconds,
        "durations_ns": durations,
        "rss_hwm_before_bytes": before,
        "rss_hwm_after_bytes": after,
        "rss_hwm_increment_bytes": (
            max(0, after - before)
            if before is not None and after is not None
            else None
        ),
    }


def _run_worker(mode):
    reports = []
    durations = []
    for _ in range(REPETITIONS):
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", mode],
            capture_output=True,
            check=True,
            text=True,
            timeout=120,
        )
        report = json.loads(completed.stdout)
        durations.extend(report.pop("durations_ns"))
        reports.append(report)
    memory = [report["rss_hwm_increment_bytes"] for report in reports]
    return {
        "runs": reports,
        "observations": len(durations),
        "median_call_ms": statistics.median(durations) / 1e6,
        "p95_call_ms": _nearest_rank(durations, .95) / 1e6,
        "median_cpu_seconds": statistics.median(
            report["cpu_seconds"] for report in reports
        ),
        "median_rss_hwm_increment_bytes": (
            statistics.median(memory)
            if all(value is not None for value in memory)
            else None
        ),
    }


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(_worker(sys.argv[2]), sort_keys=True))
        return
    reference = _run_worker("reference")
    optimized = _run_worker("optimized")
    report = {
        "workload": {
            "sample_rate": SAMPLE_RATE,
            "duration_s": SAMPLES / SAMPLE_RATE,
            "channels": 1,
            "dtype": "<f8",
            "repetitions": REPETITIONS,
            "iterations_per_process": ITERATIONS,
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
            "cpu_model": _cpu_model(),
        },
        "reference_path": reference,
        "optimized_path": optimized,
        "median_speedup": (
            reference["median_call_ms"] / optimized["median_call_ms"]
            if optimized["median_call_ms"]
            else None
        ),
        "median_rss_hwm_increment_reduction_bytes": (
            reference["median_rss_hwm_increment_bytes"]
            - optimized["median_rss_hwm_increment_bytes"]
            if reference["median_rss_hwm_increment_bytes"] is not None
            and optimized["median_rss_hwm_increment_bytes"] is not None
            else None
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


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
