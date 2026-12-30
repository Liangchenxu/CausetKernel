import math
import unittest

import numpy as np
import torch

from scripts.v2_weak_wave_variance import _apply_team, _fit_team, _ppwave_cv_geom
from src.curved_sprinkling import (
    _schwarzschild_isotropic_from_radius,
    schwarzschild_optical_distance,
)
from src.ppwave_sprinkling import transitivity_violations
from src.v2_mixed_curvature import (
    sample_static_spherical_diamond,
    static_spherical_causal_matrix,
)
from src.v2_spherical_metrics import (
    static_spherical_binet_bvp_distance,
    static_spherical_optical_distance,
)
from src.weyl_probes import _petrov_metrics


class V2MixedCurvatureTest(unittest.TestCase):
    def test_general_solver_matches_old_schwarzschild_and_binet(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ang = 0.8
        a = np.array([4.0, 0.0, 0.0], dtype=np.float64)
        b = np.array([3.0 * math.cos(ang), 3.0 * math.sin(ang), 0.0], dtype=np.float64)
        got = float(static_spherical_optical_distance(
            a, b, M=1.0, Q=0.0, Lambda=0.0, device=device
        ))
        rho = _schwarzschild_isotropic_from_radius(np.array([4.0, 3.0]), 1.0)
        a_iso = np.array([rho[0], 0.0, 0.0], dtype=np.float64)
        b_iso = np.array([rho[1] * math.cos(ang), rho[1] * math.sin(ang), 0.0], dtype=np.float64)
        old = float(schwarzschild_optical_distance(a_iso, b_iso, M=1.0, device=device))
        self.assertLess(abs(got - old) / old, 1.0e-12)
        for M, Q, Lam in ((1.0, 0.0, 0.01), (1.0, 0.7, 0.0), (0.0, 0.0, 0.01)):
            got_m = float(static_spherical_optical_distance(
                a, b, M=M, Q=Q, Lambda=Lam, device=device
            ))
            ref_m = float(static_spherical_binet_bvp_distance(
                a, b, M=M, Q=Q, Lambda=Lam
            ))
            self.assertLess(abs(got_m - ref_m) / ref_m, 1.0e-12)

    def test_mixed_curvature_diamond_is_transitive(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for M, Q, Lam, seed in ((1.0, 0.0, 0.02, 3101), (1.0, 0.9, 0.0, 3102)):
            pts, _geom, audit = sample_static_spherical_diamond(
                300, M, Q, Lam, 4.0, 2.5, seed=seed, audit_count=100
            )
            self.assertEqual(int(audit["violations"]), 0)
            D = static_spherical_causal_matrix(pts, M, Q, Lam)
            self.assertEqual(int(transitivity_violations(D, device=device)), 0)


class V2WeakVarianceTest(unittest.TestCase):
    def test_projected_and_gls_calibration_is_unbiased(self) -> None:
        rng = np.random.default_rng(20261230)
        cv_cal = _ppwave_cv_geom(0.9)

        def make_mu(signal: float) -> list[float]:
            shape = np.array([0.08 * signal, -0.04 * signal, -0.04 * signal])
            noise = np.array([
                0.002, -0.0015, 0.001, 0.001, -0.0008, 0.0005
            ]) * rng.standard_normal(6)
            top = np.sort(np.array([1.0, 1.0, 1.0]) + shape + noise[:3])[::-1]
            return [float(x) for x in np.concatenate([top, np.array([0.5, 0.49, 0.48]) + noise[3:]])]

        mink = []
        cal = []
        for _ in range(24):
            mu = make_mu(0.0)
            mink.append({"mu": mu, "features": _petrov_metrics(mu[:3])})
        for _ in range(12):
            mu = make_mu(0.08)
            cal.append({"mu": mu, "features": _petrov_metrics(mu[:3])})
        team = _fit_team(mink, cal, cv_cal)
        mink_values = [_apply_team(rec, team) for rec in mink]
        cal_values = [_apply_team(rec, team) for rec in cal]
        self.assertLess(abs(float(np.mean([x["projected_cv"] for x in mink_values]))), 1.0e-12)
        self.assertLess(abs(float(np.mean([x["gls_cv"] for x in mink_values]))), 1.0e-12)
        self.assertAlmostEqual(
            float(np.mean([x["projected_cv"] for x in cal_values])), cv_cal, places=10
        )
        self.assertAlmostEqual(
            float(np.mean([x["gls_cv"] for x in cal_values])), cv_cal, places=10
        )
        self.assertEqual(_ppwave_cv_geom(0.0), 0.0)
        self.assertGreater(_ppwave_cv_geom(0.2), _ppwave_cv_geom(0.1))


if __name__ == "__main__":
    unittest.main()
