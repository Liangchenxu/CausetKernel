"""Precision and invariance tests for Exp 12 referee-proofing closure."""

from __future__ import annotations

import unittest

import numpy as np

from experiments.exp12_referee_proofing_closure import (
    _bootstrap_j3,
    _continuous_v7_record,
    schwarzschild_binet_bvp_distance,
)
from src.curved_sprinkling import schwarzschild_optical_distance
from src.ppwave_sprinkling import (
    sprinkle_boosted_ppwave_diamond_4d,
    transitivity_violations,
)
from src.weyl_probes import cubic_petrov_invariants


class Exp12RefereeProofingTest(unittest.TestCase):
    def test_binet_bvp_matches_20mode_solver(self) -> None:
        a = np.array([2.8, 0.2, 0.1])
        b = np.array([1.6, 1.0, 0.2])
        got = float(schwarzschild_optical_distance(a, b, M=1.0, device="cuda"))
        ref = float(schwarzschild_binet_bvp_distance(a, b, M=1.0))
        self.assertLess(abs(got - ref) / ref, 1.0e-10)

    def test_j3_extremes_and_kasner_theory(self) -> None:
        self.assertAlmostEqual(cubic_petrov_invariants([2.0, 1.0, 1.0])["J3"], 1.0, places=12)
        self.assertAlmostEqual(cubic_petrov_invariants([1.0, 1.0, 0.0])["J3"], -1.0, places=12)
        for u, expected in ((1.0, -1.0), (2.0, -0.8416), (4.0, -0.53995)):
            val = -3.0 * np.sqrt(3.0) * u * (1.0 + u) / (2.0 * (u * u + u + 1.0) ** 1.5)
            self.assertAlmostEqual(float(val), expected, places=3)

        group = [{"features": {"I2": 0.02, "I3": -0.002}} for _ in range(8)]
        flat = [{"features": {"I2": 0.005, "I3": 0.0}} for _ in range(8)]
        deb = _bootstrap_j3(group, flat, n_boot=20)
        expected = np.sqrt(6.0) * (-0.002) / (0.015 ** 1.5)
        self.assertAlmostEqual(deb["estimate"], expected, places=12)

    def test_boosted_ppwave_is_transitive_and_scales_omega(self) -> None:
        for eta in (-0.4, 0.0, 0.4):
            D, coords = sprinkle_boosted_ppwave_diamond_4d(
                250, omega=0.85, eta_boost=eta, seed=42, device="cuda"
            )
            self.assertEqual(transitivity_violations(D, device="cuda"), 0)
            self.assertAlmostEqual(float(coords["omega_eff"][0]), 0.85 * np.exp(eta), places=12)

    def test_continuous_mink_kernel_is_low_noise(self) -> None:
        rec = _continuous_v7_record(
            "Mink", 121, N_bg=5000, M_w=200
        )
        self.assertTrue(np.isfinite(rec["features"]["dipole_cv"]))
        self.assertLess(rec["features"]["dipole_cv"], 0.10)


if __name__ == "__main__":
    unittest.main()
