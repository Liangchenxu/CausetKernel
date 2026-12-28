"""Unit and precision gates for Exp 11 analytic geometry and Kasner circle."""

from __future__ import annotations

import math
import unittest

import numpy as np

from experiments.exp11_analytic_theory_and_closure import (
    _kasner_geometry,
    _kasner_principal_widths_from_p,
    _mc_ellipsoid_covariance,
    _reference_optical_20x64,
    _theory_weyl,
)
from src.curved_sprinkling import (
    _kasner_circle_exponents,
    _kasner_type_i_directions,
    _kasner_u_support_torch,
    schwarzschild_optical_distance,
    schwarzschild_waist_half_widths,
    sprinkle_kasner_u_4d,
)
from src.ppwave_sprinkling import transitivity_violations


class Exp11AnalyticTheoryTest(unittest.TestCase):
    def test_kasner_circle_gl_precision_and_transitivity(self) -> None:
        dirs = _kasner_type_i_directions()
        mins = np.where(dirs[3:] > 1.0e-12, dirs[3:], np.inf).min(axis=1)
        idx = 3 + int(np.argmin(mins))
        k = dirs[idx]
        import torch

        for u in (1.0, 2.0, 4.0):
            p = _kasner_circle_exponents(u)
            self.assertAlmostEqual(float(p.sum()), 1.0, places=12)
            self.assertAlmostEqual(float(np.sum(p * p)), 1.0, places=12)
            got = _kasner_u_support_torch(
                np.ones(1), u, 0.03, dirs, torch.device("cuda")
            )[0, idx].item()
            from scipy.integrate import quad

            ref = quad(
                lambda t: math.sqrt(sum(k[i] ** 2 * t ** (-2.0 * p[i]) for i in range(3))),
                0.03, 1.0, epsabs=1.0e-13, epsrel=1.0e-13, limit=300,
            )[0]
            self.assertLess(abs(float(got) - float(ref)), 1.0e-10)

        D, _ = sprinkle_kasner_u_4d(
            200, u=4.0, rho=0.03, seed=1120, device="cuda", check=True
        )
        self.assertEqual(D.shape, (200, 200))
        self.assertEqual(transitivity_violations(D, device="cuda"), 0)

    def test_schwarzschild_20mode_reference_and_waist(self) -> None:
        a = np.array([2.8, 0.2, 0.1])
        b = np.array([1.6, 1.0, 0.2])
        got = float(schwarzschild_optical_distance(a, b, M=1.0, device="cuda"))
        ref = _reference_optical_20x64(a, b, 1.0)
        self.assertLess(abs(got - ref) / ref, 1.0e-10)
        waist = schwarzschild_waist_half_widths(4.0, 2.5, M=1.0)
        self.assertAlmostEqual(
            waist["radial"], 0.5 * waist["radial_full_diameter"], places=12
        )
        self.assertGreater(waist["cv_geom"], 0.0)
        self.assertTrue(math.isfinite(waist["cv_geom"]))

    def test_rnc_geometry_flat_controls_and_traceless_theory(self) -> None:
        milne = _kasner_principal_widths_from_p((0.0, 0.0, 1.0), 0.08)
        cov = _mc_ellipsoid_covariance(milne, "Milne control")
        self.assertLess(cov["cv_geom"], 1.0e-10)
        for u in (1.0, 2.0, 4.0):
            self.assertLess(_kasner_geometry(u, 0.98)["cv_geom"], 1.0e-4)
        for kind, param, param2 in (
            ("ppWave", 1.3, 0.0), ("Nariai", 1.02, 0.0),
            ("KasnerU", 4.0, 0.06), ("Schwarzschild", 4.0, 3.1),
        ):
            theory = _theory_weyl(kind, param, param2)
            self.assertLess(abs(theory["trace"]), 1.0e-12)
            self.assertGreater(theory["W_theory"], 0.0)


if __name__ == "__main__":
    unittest.main()
