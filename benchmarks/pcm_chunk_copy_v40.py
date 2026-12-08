"""Compare PCMChunk construction with its former bytes-copy path."""
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pcm_v21 import PCMChunk

FRAMES = 8192
CHANNELS = 2
RETAINED_CHUNKS = 256
REPETITIONS = 7
SAMPLE_RATE = 48000


def _nearest_rank(values, percentile):
    ordered = sorted(values)
    return ordered[math.ceil(percentile * len(ordered)) - 1]


def _rss_bytes():
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _make_chunk(mode, source):
    if mode == "copy":
        payload = source.tobytes(order="C")
        source = np.frombuffer(payload, dtype=source.dtype).reshape(source.shape)
    return PCMChunk(source, SAMPLE_RATE, 0)


def _worker(mode):
    source_payloads = [
        np.full((FRAMES, CHANNELS), index % 17, dtype="<f4").tobytes()
        for index in range(RETAINED_CHUNKS)
    ]
    sources = [
        np.frombuffer(payload, dtype="<f4").reshape(FRAMES, CHANNELS)
        for payload in source_payloads
    ]
    before_rss = _rss_bytes()
    durations = []
    chunks = []
    cpu_start = time.process_time()
    for source in sources:
        start = time.perf_counter_ns()
        chunk = _make_chunk(mode, source)
        durations.append(time.perf_counter_ns() - start)
        chunks.append(chunk)
    cpu_seconds = time.process_time() - cpu_start
    after_rss = _rss_bytes()
    if mode == "reuse" and any(chunk.samples is not source for chunk, source in zip(chunks, sources)):
        raise RuntimeError("immutable source storage was not reused")
    if mode == "copy" and any(chunk.samples is source for chunk, source in zip(chunks, sources)):
        raise RuntimeError("reference copy path unexpectedly reused source storage")
    return {
        "mode": mode,
        "retained_chunk_count": len(chunks),
        "chunk_bytes": FRAMES * CHANNELS * np.dtype("<f4").itemsize,
        "median_constructor_ms": statistics.median(durations) / 1e6,
        "p95_constructor_ms": _nearest_rank(durations, .95) / 1e6,
        "cpu_seconds": cpu_seconds,
        "rss_before_bytes": before_rss,
        "rss_after_bytes": after_rss,
        "durations_ns": durations,
        "rss_increment_bytes": (
            max(0, after_rss - before_rss)
            if before_rss is not None and after_rss is not None
            else None
        ),
    }


def run_worker(mode):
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
    rss_values = [report["rss_increment_bytes"] for report in reports]
    return {
        "runs": reports,
        "observations": len(durations),
        "median_constructor_ms": statistics.median(durations) / 1e6,
        "p95_constructor_ms": _nearest_rank(durations, .95) / 1e6,
        "median_cpu_seconds": statistics.median(
            report["cpu_seconds"] for report in reports
        ),
        "median_rss_increment_bytes": (
            statistics.median(rss_values)
            if all(value is not None for value in rss_values)
            else None
        ),
    }


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(_worker(sys.argv[2]), sort_keys=True))
        return
    baseline = run_worker("copy")
    optimized = run_worker("reuse")
    report = {
        "workload": {
            "frames_per_chunk": FRAMES,
            "channels": CHANNELS,
            "dtype": "<f4",
            "retained_chunks": RETAINED_CHUNKS,
            "source_bytes": FRAMES * CHANNELS * 4 * RETAINED_CHUNKS,
            "avoidable_copy_bytes": FRAMES * CHANNELS * 4 * RETAINED_CHUNKS,
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
            "processor": platform.processor() or None,
            "cpu_model": _cpu_model(),
        },
        "baseline_copy_path": baseline,
        "immutable_reuse_path": optimized,
        "constructor_speedup": (
            baseline["median_constructor_ms"] / optimized["median_constructor_ms"]
            if optimized["median_constructor_ms"]
            else None
        ),
        "median_rss_increment_reduction_bytes": (
            baseline["median_rss_increment_bytes"]
            - optimized["median_rss_increment_bytes"]
            if baseline["median_rss_increment_bytes"] is not None
            and optimized["median_rss_increment_bytes"] is not None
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
