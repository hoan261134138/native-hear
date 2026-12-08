"""Compare existing magnitude attacks with opt-in native-rate phase evidence."""
import json
import hashlib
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
from advanced import spectral_attacks_v21

SAMPLE_RATE = 48000
DURATION_S = 3
ITERATIONS = 5
REPETITIONS = 7
EVENT_TIMES_S = (0.5, 1.5, 2.5)


def _rss_hwm_bytes():
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _waveform():
    samples = SAMPLE_RATE * DURATION_S
    time_s = np.arange(samples) / SAMPLE_RATE
    mix = .35 * np.sin(2 * np.pi * 220 * time_s)
    for event_time in EVENT_TIMES_S:
        start = round(event_time * SAMPLE_RATE)
        length = SAMPLE_RATE // 200
        mix[start:start + length] += (
            .04 * np.exp(-np.arange(length) / (SAMPLE_RATE * .002))
        )
    return np.column_stack((mix, -mix))


def _worker(mode):
    waveform = _waveform()
    include_phase = mode == "phase"
    durations = []
    start_cpu = time.process_time()
    before_hwm = _rss_hwm_bytes()
    report = None
    for _ in range(ITERATIONS):
        start = time.perf_counter_ns()
        report = spectral_attacks_v21(
            waveform,
            SAMPLE_RATE,
            include_complex_evidence=include_phase,
        )
        durations.append(time.perf_counter_ns() - start)
    cpu_seconds = time.process_time() - start_cpu
    after_hwm = _rss_hwm_bytes()
    if include_phase:
        evidence = report["complex_onset_evidence"]
        event_mask = np.zeros(len(evidence["frame_times_s"]), dtype=bool)
        event_peaks = []
        for event_time in EVENT_TIMES_S:
            near = (
                evidence["valid_frame"]
                & (np.abs(evidence["frame_times_s"] - event_time) <= .02)
            )
            event_mask |= near
            event_peaks.append(
                float(evidence["onset_strength"][near].max())
            )
        quiet = evidence["valid_frame"] & ~event_mask
        quiet_peak = float(evidence["onset_strength"][quiet].max())
        return {
            "mode": mode,
            "iterations": ITERATIONS,
            "durations_ns": durations,
            "cpu_seconds": cpu_seconds,
            "rss_hwm_before_bytes": before_hwm,
            "rss_hwm_after_bytes": after_hwm,
            "rss_hwm_increment_bytes": (
                max(0, after_hwm - before_hwm)
                if after_hwm is not None and before_hwm is not None
                else None
            ),
            "detected_candidates_s": report["candidates_s"],
            "novelty_sha256": hashlib.sha256(
                np.asarray(report["novelty"]).tobytes()
            ).hexdigest(),
            "times_sha256": hashlib.sha256(
                np.asarray(report["times_s"]).tobytes()
            ).hexdigest(),
            "phase_peak_by_synthetic_event": event_peaks,
            "phase_peak_in_quiet_region": quiet_peak,
            "event_to_quiet_phase_peak_ratio": [
                value / max(quiet_peak, 1e-20) for value in event_peaks
            ],
        }
    return {
        "mode": mode,
        "iterations": ITERATIONS,
        "durations_ns": durations,
        "cpu_seconds": cpu_seconds,
        "rss_hwm_before_bytes": before_hwm,
        "rss_hwm_after_bytes": after_hwm,
        "rss_hwm_increment_bytes": (
            max(0, after_hwm - before_hwm)
            if after_hwm is not None and before_hwm is not None
            else None
        ),
        "detected_candidates_s": report["candidates_s"],
        "novelty_sha256": hashlib.sha256(
            np.asarray(report["novelty"]).tobytes()
        ).hexdigest(),
        "times_sha256": hashlib.sha256(
            np.asarray(report["times_s"]).tobytes()
        ).hexdigest(),
    }


def _fresh_worker(mode):
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker", mode],
        capture_output=True,
        check=True,
        text=True,
        timeout=120,
    )
    return json.loads(completed.stdout)


def _summarize(reports):
    durations = [value for report in reports for value in report["durations_ns"]]
    hwm = [report["rss_hwm_increment_bytes"] for report in reports]
    summary = {
        "observations": len(durations),
        "median_call_ms": statistics.median(durations) / 1e6,
        "p95_call_ms": sorted(durations)[math.ceil(.95 * len(durations)) - 1] / 1e6,
        "median_cpu_seconds_per_process": statistics.median(
            report["cpu_seconds"] for report in reports
        ),
        "median_rss_hwm_increment_bytes": (
            statistics.median(hwm) if all(value is not None for value in hwm) else None
        ),
        "candidate_times_s": [report["detected_candidates_s"] for report in reports],
    }
    if "phase_peak_by_synthetic_event" in reports[0]:
        summary["median_phase_peak_by_event"] = [
            statistics.median(
                report["phase_peak_by_synthetic_event"][index]
                for report in reports
            )
            for index in range(len(EVENT_TIMES_S))
        ]
        summary["median_event_to_quiet_phase_peak_ratio"] = [
            statistics.median(
                report["event_to_quiet_phase_peak_ratio"][index]
                for report in reports
            )
            for index in range(len(EVENT_TIMES_S))
        ]
    return summary


def _cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="ascii") as cpuinfo:
            for line in cpuinfo:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(_worker(sys.argv[2]), sort_keys=True))
        return
    reports = {
        mode: [_fresh_worker(mode) for _ in range(REPETITIONS)]
        for mode in ("baseline", "phase")
    }
    baseline = _summarize(reports["baseline"])
    phase = _summarize(reports["phase"])
    if any(
        report["detected_candidates_s"] != reports["baseline"][0]["detected_candidates_s"]
        or report["novelty_sha256"] != reports["baseline"][0]["novelty_sha256"]
        or report["times_sha256"] != reports["baseline"][0]["times_sha256"]
        for report in reports["phase"]
    ):
        raise RuntimeError("optional evidence changed baseline attack outputs")
    print(json.dumps({
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
            "cpu_model": _cpu_model(),
        },
        "workload": {
            "sample_rate": SAMPLE_RATE,
            "duration_s": DURATION_S,
            "channels": 2,
            "dtype": "<f8",
            "synthetic_music_tone_hz": 220,
            "weak_transient_amplitude": .04,
            "event_times_s": EVENT_TIMES_S,
            "iterations_per_process": ITERATIONS,
            "fresh_processes_per_mode": REPETITIONS,
        },
        "baseline_magnitude_detector": baseline,
        "opt_in_complex_phase_evidence": phase,
        "candidate_output_unchanged": True,
        "latency_ratio_baseline_over_phase": (
            baseline["median_call_ms"] / phase["median_call_ms"]
        ),
        "baseline_real_time_factor": (
            DURATION_S * 1000 / baseline["median_call_ms"]
        ),
        "phase_real_time_factor": (
            DURATION_S * 1000 / phase["median_call_ms"]
        ),
        "rss_hwm_increment_delta_bytes": (
            phase["median_rss_hwm_increment_bytes"]
            - baseline["median_rss_hwm_increment_bytes"]
            if baseline["median_rss_hwm_increment_bytes"] is not None
            and phase["median_rss_hwm_increment_bytes"] is not None
            else None
        ),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
