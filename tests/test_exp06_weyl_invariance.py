"""Invariance and exact-causality unit tests for the Exp 06 probes."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.ppwave_sprinkling import (
    sprinkle_conformal_ds_ppwave_4d,
    sprinkle_general_ppwave_4d,
    transitivity_violations,
)
from src.weyl_probes import extract_exp06_deep_weyl_features


class Exp06WeylInvarianceTest(unittest.TestCase):
    def test_general_and_conformal_causality(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        D, _ = sprinkle_general_ppwave_4d(
            96, omega_W=1.0, omega_R=0.8, seed=6, device=device
        )
        self.assertEqual(transitivity_violations(D, device=device), 0)
        Dc, coords = sprinkle_conformal_ds_ppwave_4d(
            96, alpha=0.55, omega_W=1.3, seed=7, device=device
        )
        self.assertEqual(transitivity_violations(Dc, device=device), 0)
        self.assertTrue(np.all(np.isfinite(coords["phi"])))
        self.assertTrue(np.all((coords["phi"] > 0.0) & (coords["phi"] <= 1.0)))

    def test_all_exp06_features_are_node_permutation_invariant(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        D, _ = sprinkle_general_ppwave_4d(
            500, omega_W=1.3, omega_R=0.0, seed=42, device=device
        )
        base = extract_exp06_deep_weyl_features(D, device=device)
        perm = np.random.default_rng(2026).permutation(D.shape[0])
        shuffled = extract_exp06_deep_weyl_features(
            D[np.ix_(perm, perm)], device=device
        )
        max_error = max(
            abs(base["features"][key] - shuffled["features"][key])
            for key in base["features"]
        )
        self.assertLess(max_error, 1.0e-5)


if __name__ == "__main__":
    unittest.main()
