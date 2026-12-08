import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from acoustic_similarity_v40 import (
    compare_acoustic_events,
    rank_acoustic_references,
)


SR = 16000


def _event(order, seed=7):
    rng = np.random.default_rng(seed)
    samples = np.zeros(round(1.2 * SR))
    for index, band in enumerate(order):
        start = round((.08 + index * .15) * SR)
        length = round(.065 * SR)
        time_s = np.arange(length) / SR
        fundamental = (170, 620, 2100)[band]
        tone = (
            np.sin(2 * np.pi * fundamental * time_s)
            + .25 * np.sin(2 * np.pi * fundamental * 2.01 * time_s)
        )
        envelope = np.exp(-time_s * 24) * signal.windows.hann(length)
        samples[start:start + length] += tone * envelope
    return samples + rng.normal(0, .0001, len(samples))


def _tempo_event(order, seed):
    rng = np.random.default_rng(seed)
    samples = np.zeros(round(2.2 * SR))
    for index, band in enumerate(order):
        start = round((.05 + index * .20) * SR)
        length = round(.085 * SR)
        time_s = np.arange(length) / SR
        frequency = (130, 410, 1250, 3500)[band]
        tone = np.sin(2 * np.pi * frequency * time_s)
        tone += .18 * np.sin(2 * np.pi * frequency * 1.013 * time_s)
        samples[start:start + length] += (
            tone * np.exp(-time_s * 16) * signal.windows.tukey(length, .25)
        )
    return samples + rng.normal(0, .00002, len(samples))


def _piecewise_warp(samples, seed):
    rng = np.random.default_rng(seed)
    output_knots = np.linspace(0, 1, 7)
    source_knots = np.r_[0, np.cumsum(rng.uniform(.07, .28, 6))]
    source_knots /= source_knots[-1]
    source_positions = np.interp(
        np.linspace(0, 1, len(samples)), output_knots, source_knots
    )
    return np.interp(source_positions, np.linspace(0, 1, len(samples)), samples)


class AcousticSimilarityV40(unittest.TestCase):
    def test_temporal_order_breaks_global_spectrum_tie(self):
        order = (0, 2, 1, 0, 1, 2)
        query = _event(order, seed=101)
        decoy = _event(tuple(reversed(order)), seed=102)
        comparison = compare_acoustic_events(query, decoy, SR)
        self.assertIsNotNone(comparison["components"]["temporal_structure"])
        self.assertLess(comparison["similarity"], .9)

    def test_gain_eq_and_uniform_speed_keep_correct_reference_ranked_first(self):
        order = (0, 2, 1, 0, 1, 2)
        reference = _event(order, seed=21)
        decoy = _event(tuple(reversed(order)), seed=22)
        sped_up = signal.resample(reference, round(len(reference) / 1.2))
        equalized = signal.sosfilt(
            signal.butter(2, 350, btype="highpass", fs=SR, output="sos"),
            sped_up,
        ) * 2.7
        ranked = rank_acoustic_references(
            equalized,
            SR,
            {"matching_event": reference, "reordered_decoy": decoy},
        )
        self.assertEqual(ranked[0]["reference"], "matching_event")
        self.assertGreater(ranked[0]["similarity"], ranked[1]["similarity"])
        self.assertGreater(ranked[0]["components"]["temporal_structure"], .8)

    def test_constrained_local_alignment_recovers_piecewise_tempo_match(self):
        order = (0, 2, 1, 3, 3, 0, 2, 1, 1, 0)
        matching = _tempo_event(order, seed=1)
        query = _piecewise_warp(matching, seed=500)
        impulse = np.r_[1., np.zeros(300), .25, np.zeros(200), .1]
        query = signal.fftconvolve(query, impulse)[:len(query)]
        query += np.random.default_rng(1).normal(0, .00008, len(query))

        match = compare_acoustic_events(
            query, _tempo_event(order, seed=2), SR
        )
        decoy = compare_acoustic_events(
            query, _tempo_event(tuple(reversed(order)), seed=3), SR
        )

        self.assertGreater(
            match["components"]["locally_aligned_temporal_structure"],
            decoy["components"]["locally_aligned_temporal_structure"],
        )
        self.assertGreater(match["similarity"], decoy["similarity"])

    def test_antiphase_stereo_is_not_lost_by_downmix(self):
        reference = _event((0, 2, 1, 0, 1, 2))
        stereo = np.column_stack((reference, -reference))
        result = compare_acoustic_events(reference, stereo, SR)
        self.assertGreater(result["similarity"], .98)
        self.assertIsNone(result["components"]["stereo_balance"])

    def test_gain_invariance_and_native_high_band_discrimination(self):
        event = _event((0, 2, 1, 0, 1, 2))
        gain_changed = compare_acoustic_events(event, event * 3.5, SR)
        self.assertAlmostEqual(gain_changed["similarity"], 1.0, places=10)

        high_tone = np.sin(2 * np.pi * 12000 * np.arange(SR) / 48000)
        low_tone = np.sin(2 * np.pi * 3000 * np.arange(SR) / 48000)
        spectral = compare_acoustic_events(high_tone, low_tone, 48000)
        self.assertLess(spectral["components"]["spectral_profile"], .92)

    def test_validation_and_reference_limits(self):
        event = _event((0, 2, 1, 0, 1, 2))
        with self.assertRaises(ValueError):
            compare_acoustic_events(event, event, 16000.5)
        with self.assertRaises(ValueError):
            rank_acoustic_references(
                event, SR, {str(index): event for index in range(21)}
            )
        with self.assertRaises(ValueError):
            rank_acoustic_references(event, 16000.5, {})

    def test_silence_abstains_without_local_alignment(self):
        silence = np.zeros(SR)
        event = _event((0, 2, 1, 0, 1, 2))
        comparison = compare_acoustic_events(silence, event, SR)
        self.assertIsNone(comparison["components"]["temporal_structure"])
        self.assertIsNone(
            comparison["components"]["locally_aligned_temporal_structure"]
        )
        self.assertIsNone(comparison["similarity"])

    def test_scoped_retrieval_compares_at_shared_native_rate(self):
        from deployment import Scope
        from retrieval_v12 import retrieve

        reference = _event((0, 2, 1, 0, 1, 2))
        query = signal.resample_poly(reference, 3, 2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wavfile.write(root / "query.wav", 24000, query.astype(np.float32))
            wavfile.write(root / "reference.wav", SR, reference.astype(np.float32))
            (root / "assets.json").write_text(
                json.dumps({"matching_event": "reference.wav"}),
                encoding="utf-8",
            )
            result = retrieve(Scope([root]), "query.wav", "assets.json")

        self.assertEqual(result["candidates"][0]["reference"], "matching_event")
        self.assertEqual(
            result["candidates"][0]["temporal_comparison_sample_rate"], SR
        )


if __name__ == "__main__":
    unittest.main()
