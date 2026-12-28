"""Accuracy, causality, flat-limit, and permutation tests for Exp 08."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch
from scipy.integrate import quad

from src.curved_sprinkling import (
    _kasner_support_torch,
    _kasner_type_d_directions,
    _kasner_type_i_directions,
    sprinkle_kasner_typeD_4d,
    sprinkle_kasner_typeI_4d,
)
from src.ppwave_sprinkling import (
    sprinkle_ppwave_diamond_4d,
    transitivity_violations,
)
from src.weyl_probes import extract_exp08_multiscale_petrov


class Exp08KasnerTest(unittest.TestCase):
    def test_gauss_legendre_integral_accuracy(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rho = 0.08
        t = 0.83

        phi = math.pi / (2.0 * 95.0)
        got_d = _kasner_support_torch(
            np.array([t]), rho, np.array([phi]), "D", dev
        )[0, 0].item()
        lo, hi = rho ** (1.0 / 3.0), t ** (1.0 / 3.0)
        ref_d = quad(
            lambda w: 3.0 * math.sqrt(math.cos(phi) ** 2 * w**6 + math.sin(phi) ** 2),
            lo, hi, epsabs=1e-14, epsrel=1e-14, limit=200,
        )[0]
        self.assertLess(abs(got_d - ref_d), 1.0e-10)

        k = _kasner_type_i_directions()[3]
        got_i = _kasner_support_torch(
            np.array([t]), rho, k[None, :], "I", dev
        )[0, 0].item()
        lo, hi = rho ** (1.0 / 7.0), t ** (1.0 / 7.0)
        ref_i = quad(
            lambda w: 7.0 * math.sqrt(
                k[0] ** 2 * w**16 + k[1] ** 2 * w**6 + k[2] ** 2
            ),
            lo, hi, epsabs=1e-14, epsrel=1e-14, limit=200,
        )[0]
        self.assertLess(abs(got_i - ref_i), 1.0e-10)

    def test_transitivity_and_flat_limit(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for rho in (0.98, 0.30, 0.12):
            D, _ = sprinkle_kasner_typeD_4d(
                500, rho=rho, seed=42, device=device
            )
            self.assertEqual(transitivity_violations(D, device=device), 0)
        DI, _ = sprinkle_kasner_typeI_4d(
            500, rho=0.15, seed=42, device=device
        )
        self.assertEqual(transitivity_violations(DI, device=device), 0)

        values = []
        for seed in range(50):
            D, _ = sprinkle_kasner_typeD_4d(
                500, rho=0.98, seed=seed, device=device
            )
            values.append(int(D.sum()) / math.comb(500, 2))
        self.assertLess(abs(float(np.mean(values)) - 0.100), 0.003)

    def test_multiscale_features_permutation_invariant(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        D, _ = sprinkle_ppwave_diamond_4d(
            500, omega=1.3, seed=42, device=device
        )
        base = extract_exp08_multiscale_petrov(
            D, include_sjC=True, device=device
        )
        perm = np.random.default_rng(2028).permutation(D.shape[0])
        shuffled = extract_exp08_multiscale_petrov(
            D[np.ix_(perm, perm)], include_sjC=True, device=device
        )
        max_error = max(
            abs(base["features"][key] - shuffled["features"][key])
            for key in base["features"]
        )
        self.assertLess(max_error, 1.0e-5)


if __name__ == "__main__":
    unittest.main()
