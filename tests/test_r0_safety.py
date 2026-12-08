import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from advanced import spectral_attacks, spectral_attacks_v20, spectral_attacks_v21
from nativeear import audio, features
from render_coverage_v20 import assess_extent, render_edit_gate
from deployment import Scope


class R0Safety(unittest.TestCase):
    def test_short_features_and_invalid_pcm_contracts(self):
        f = features([0.3], 48000)
        self.assertEqual(f.shape, (40,))
        self.assertTrue(np.isfinite(f).all())
        with self.assertRaises(ValueError):
            audio([1.0], True)
        with self.assertRaises(ValueError):
            audio([1.0], 48000.5)
        with self.assertRaises(ValueError):
            audio([1.0], float("inf"))
        with self.assertRaises(ValueError):
            audio(np.array([1j]), 48000)

    def test_integral_float_rate_is_accepted(self):
        a = audio([0.25, -0.25], 48000.0)
        self.assertEqual(a.shape, (2, 1))

    def test_boundary_onset_is_unknown_without_pre_roll(self):
        sr = 48000
        t = np.arange(sr) / sr
        steady = 0.3 * np.sin(2 * np.pi * 440 * t)
        modern = spectral_attacks_v21(steady, sr)
        legacy = spectral_attacks_v20(steady, sr)
        self.assertTrue(modern["boundary_uncertain"])
        self.assertNotIn(0.0, modern["candidates_s"])
        self.assertIn(0.0, legacy["candidates_s"])
        self.assertEqual(modern["detector_version"], "v0.21")
        self.assertEqual(spectral_attacks(steady, sr)["detector_version"], "v0.21")

    def test_true_interior_onset_is_retained(self):
        sr = 16000
        x = np.zeros(sr)
        x[int(.5 * sr):] = .5
        r = spectral_attacks_v21(x, sr)
        self.assertTrue(any(abs(t - .5) <= .03 for t in r["candidates_s"]))

    def test_missing_render_tail_blocks_render_gate(self):
        r = assess_extent(0.0, 2.0, 0.0, 1.432993, 1.439637)
        self.assertEqual(r["status"], "reanalyze")
        self.assertGreater(r["missing_tail_s"], .5)

    def test_bridge_mcp_requires_explicit_root(self):
        p = subprocess.run(
            [sys.executable, "bridge.py"],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--root", p.stderr)


if __name__ == "__main__":
    unittest.main()
