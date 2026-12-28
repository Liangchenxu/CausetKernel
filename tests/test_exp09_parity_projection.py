"""Unit tests for Exp 09 parity projection and permutation invariance."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.ppwave_sprinkling import sprinkle_ppwave_diamond_4d
from src.weyl_probes import extract_exp09_ablation_suite, parity_project_gram


class Exp09ParityProjectionTest(unittest.TestCase):
    def test_projection_is_orthogonal_to_parity_basis(self) -> None:
        rng = np.random.default_rng(9)
        a = rng.normal(size=(32, 32))
        S = a @ a.T
        tau = np.linspace(0.0, 1.0, 32)
        u_rad = rng.random(32)
        G = parity_project_gram(S, tau, u_rad, mode="parity_full")
        basis = torch.tensor(
            np.column_stack([np.ones(32), tau, u_rad, u_rad**2]),
            dtype=torch.float64,
        )
        Q, _ = torch.linalg.qr(basis, mode="reduced")
        Qf = Q.to(device=G.device, dtype=G.dtype)
        self.assertLess(float((Qf.t() @ G).abs().max()), 2.0e-5)
        self.assertLess(float((G @ Qf).abs().max()), 2.0e-5)

        Gc = parity_project_gram(S, tau, u_rad, mode="double_center")
        self.assertLess(float(Gc.mean(dim=0).abs().max()), 2.0e-5)
        self.assertLess(float(Gc.mean(dim=1).abs().max()), 2.0e-5)

    def test_eight_variants_are_permutation_invariant(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        D, _ = sprinkle_ppwave_diamond_4d(
            500, omega=1.3, seed=42, device=device
        )
        base = extract_exp09_ablation_suite(D, device=device)
        perm = np.random.default_rng(2029).permutation(D.shape[0])
        shuffled = extract_exp09_ablation_suite(
            D[np.ix_(perm, perm)], device=device
        )
        max_error = max(
            abs(base["features"][key] - shuffled["features"][key])
            for key in base["features"]
        )
        self.assertLess(max_error, 1.0e-5)
        self.assertEqual(len(base["variants"]), 8)


if __name__ == "__main__":
    unittest.main()
