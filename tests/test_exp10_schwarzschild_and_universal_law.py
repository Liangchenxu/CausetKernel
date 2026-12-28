"""Unit and audit tests for Exp 10 geometry, V7 fast path, and theory norms."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from experiments.exp10_schwarzschild_and_universal_law import (
    _theory_weyl_invariants,
)
from experiments.exp11_analytic_theory_and_closure import _reference_optical_20x64
from src.curved_sprinkling import (
    _schwarzschild_radius,
    _schwarzschild_tortoise,
    schwarzschild_optical_distance,
    sprinkle_schwarzschild_diamond_4d,
)
from src.ppwave_sprinkling import sprinkle_ppwave_diamond_4d
from src.weyl_probes import extract_exp09_ablation_suite, extract_v7_jac_parity_fast


class Exp10SchwarzschildAndV7Test(unittest.TestCase):
    def test_schwarzschild_collinear_tortoise_and_variational_accuracy(self) -> None:
        x1 = np.array([2.0, 0.0, 0.0])
        x2 = np.array([4.0, 0.0, 0.0])
        r1 = float(_schwarzschild_radius(np.array([2.0]), 1.0)[0])
        r2 = float(_schwarzschild_radius(np.array([4.0]), 1.0)[0])
        expected = abs(float(_schwarzschild_tortoise(r2, 1.0) - _schwarzschild_tortoise(r1, 1.0)))
        got = float(schwarzschild_optical_distance(x1, x2, M=1.0, device="cpu"))
        self.assertLess(abs(got - expected), 1.0e-13)

        a = np.array([[2.4, 0.15, -0.05], [2.2, -0.2, 0.12]])
        b = np.array([[1.8, 0.9, 0.25], [2.9, 0.75, -0.3]])
        vals = np.asarray(schwarzschild_optical_distance(a, b, M=1.0, device="cuda"))
        for i in range(2):
            ref = _reference_optical_20x64(a[i], b[i], 1.0)
            self.assertLess(abs(float(vals[i]) - ref) / ref, 1.0e-10)

        D, coords = sprinkle_schwarzschild_diamond_4d(
            250, M=1.0, r0=4.0, tau_half=2.5, seed=1010, device="cuda", check=True
        )
        self.assertEqual(D.shape, (250, 250))
        self.assertTrue(np.isfinite(coords["dr_local"]).all())

    def test_analytic_electric_weyl_spectra_are_traceless(self) -> None:
        specs = (
            ("ppWave", 1.3), ("KasnerD", 0.0564), ("KasnerI", 0.03125),
            ("Nariai", 1.02), ("Schwarzschild", 4.0),
        )
        for kind, param in specs:
            out = _theory_weyl_invariants(kind, param)
            self.assertLess(abs(sum(out["eigenvalues"])), 1.0e-12)
            self.assertGreater(out["tau_half"], 0.0)
            self.assertGreater(out["W_theory"], 0.0)
            self.assertTrue(math.isfinite(out["W_theory"]))

    def test_fast_v7_matches_exp09_and_is_permutation_invariant(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        D, _ = sprinkle_ppwave_diamond_4d(500, omega=1.3, seed=42, device=device)
        fast = extract_v7_jac_parity_fast(D, device=device)
        old = extract_exp09_ablation_suite(
            D, device=device, selected_variants=["V7_jac_parity"]
        )
        common = [key for key in old["features"] if key in fast["features"]]
        max_error = max(abs(old["features"][key] - fast["features"][key]) for key in common)
        self.assertLess(max_error, 1.0e-6)

        perm = np.random.default_rng(1010).permutation(D.shape[0])
        shuffled = extract_v7_jac_parity_fast(D[np.ix_(perm, perm)], device=device)
        perm_error = max(
            abs(fast["features"][key] - shuffled["features"][key])
            for key in fast["features"]
        )
        self.assertLess(perm_error, 1.0e-5)


if __name__ == "__main__":
    unittest.main()
