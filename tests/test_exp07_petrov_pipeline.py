"""Exact-causality and invariance tests for the Exp 07 pipeline."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from src.curved_sprinkling import sprinkle_nariai_diamond_4d
from src.ppwave_sprinkling import (
    sprinkle_ppwave_diamond_4d,
    transitivity_violations,
)
from src.weyl_probes import extract_exp07_petrov_features


class Exp07PetrovPipelineTest(unittest.TestCase):
    def test_nariai_exact_causality_and_flat_limit(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        D, coords = sprinkle_nariai_diamond_4d(
            500, eta0=0.95, seed=11, device=device
        )
        self.assertEqual(transitivity_violations(D, device=device), 0)
        self.assertEqual(D.dtype, np.dtype(bool))
        self.assertTrue(np.all(np.diff(coords["eta"]) > 0.0))
        Dflat, _ = sprinkle_nariai_diamond_4d(
            500, eta0=1.0e-3, seed=42, device=device
        )
        self.assertEqual(transitivity_violations(Dflat, device=device), 0)
        chain = float(Dflat.sum() / math.comb(500, 2))
        self.assertAlmostEqual(chain, 0.100, delta=0.012)

    def test_exp07_features_finite_and_permutation_invariant(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        D, _ = sprinkle_ppwave_diamond_4d(
            500, omega=1.3, seed=42, device=device
        )
        base = extract_exp07_petrov_features(D, device=device)
        self.assertTrue(all(math.isfinite(float(x)) for x in base["features"].values()))
        perm = np.random.default_rng(2027).permutation(D.shape[0])
        shuffled = extract_exp07_petrov_features(
            D[np.ix_(perm, perm)], device=device
        )
        max_error = max(
            abs(base["features"][key] - shuffled["features"][key])
            for key in base["features"]
        )
        self.assertLess(max_error, 1.0e-5)


if __name__ == "__main__":
    unittest.main()
