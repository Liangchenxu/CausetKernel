import math
import unittest

import numpy as np
import torch

from scripts.v2_mixed_curvature_audit import (
    HORIZON_SAFETY_FRACTION,
    PRODUCTION_CONFIGS,
    _horizon_margin,
    _fit_rn_v7_theory_scalings,
)
from scripts.v2_weak_wave_variance import (
    _apply_team,
    _fit_team,
    _ppwave_cv_geom,
    _quadrature_budget,
)
from src.curved_sprinkling import (
    _schwarzschild_isotropic_from_radius,
    schwarzschild_optical_distance,
)
from src.ppwave_sprinkling import transitivity_violations
from src.v2_mixed_curvature import (
    sample_static_spherical_diamond,
    static_spherical_causal_matrix,
    static_spherical_waist_geometry,
    static_spherical_waist_geometry_batch,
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

    def test_deterministic_optical_scan_and_horizon_safety(self) -> None:
        specs = [
            (1.0, 0.0, 0.02, 3.2),
            (1.0, 0.95, 0.0, 3.2),
            (0.0, 0.0, 0.01, 3.2),
        ]
        batch = static_spherical_waist_geometry_batch(specs, 2.5)
        self.assertEqual(len(batch), len(specs))
        for spec, value in zip(specs, batch):
            self.assertTrue(math.isfinite(value["cv_geom"]))
            self.assertGreater(value["cv_geom"], 0.0)
            if spec[1] > 0.0:
                r_plus = 1.0 + math.sqrt(1.0 - spec[1] * spec[1])
                self.assertGreater(value["r_min"] - r_plus, 0.2)
        sequential = static_spherical_waist_geometry(3.2, 2.5, 1.0, 0.95, 0.0)
        self.assertLess(
            abs(batch[1]["cv_geom"] - sequential["cv_geom"]), 1.0e-10
        )

    def test_production_preset_and_horizon_gates(self) -> None:
        self.assertTrue(all(cfg["r0"] == 3.2 for cfg in PRODUCTION_CONFIGS))
        massive_flat = {
            float(cfg["Q"]) for cfg in PRODUCTION_CONFIGS
            if cfg["M"] > 0.0 and cfg["Lambda"] == 0.0
        }
        self.assertEqual(massive_flat, {0.0, 0.5, 0.8, 0.95})
        sds_lambdas = {
            float(cfg["Lambda"]) for cfg in PRODUCTION_CONFIGS
            if cfg["group"] == "SdS"
        }
        ds_lambdas = {
            float(cfg["Lambda"]) for cfg in PRODUCTION_CONFIGS
            if cfg["group"] == "dS_control" and cfg["Lambda"] > 0.0
        }
        self.assertEqual(sds_lambdas, ds_lambdas)
        for cfg in PRODUCTION_CONFIGS:
            if cfg["M"] > 0.0:
                margin = _horizon_margin(cfg, 2.5)
                self.assertGreater(
                    float(margin["margin"]),
                    HORIZON_SAFETY_FRACTION * float(cfg["M"]),
                )

    def test_v7_rn_theory_scaling_selects_synthetic_optical_cq(self) -> None:
        cq_true = 1.2961024552244196
        beta = 0.8
        r0 = 3.2
        rows = [
            {
                "M": 1.0, "r0": r0, "Q": q,
                "delta_dipole_cv": beta * (1.0 / r0 ** 3 - cq_true * q * q / r0 ** 4),
            }
            for q in (0.0, 0.5, 0.8, 0.95)
        ]
        fit = _fit_rn_v7_theory_scalings(rows, cq_true)
        self.assertEqual(fit["best_by_origin_r2"], "cQ_optical")
        self.assertAlmostEqual(fit["fits"]["cQ_optical"]["origin_slope"], beta, places=12)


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

    def test_quadrature_corrected_budget_boundaries(self) -> None:
        floor_fit = {"c": 3.2257017741651866, "alpha": 0.49814595798955424}
        sigma_fit = {"c": 1.4895714372383362, "alpha": 0.5533453837438843}
        amplitude = 0.009068501502492722
        result = _quadrature_budget(floor_fit, sigma_fit, amplitude)
        n = float(result["ensemble"]["N_per_diamond"])
        floor = floor_fit["c"] * n ** (-floor_fit["alpha"])
        sigma = sigma_fit["c"] * n ** (-sigma_fit["alpha"])
        delta = math.sqrt(floor * floor + amplitude * amplitude) - floor
        snr = math.sqrt(8.0) * delta / sigma
        self.assertAlmostEqual(snr, 3.0, places=8)
        self.assertAlmostEqual(
            float(result["ensemble"]["total_elements"]), 8.0 * n, places=6
        )
        with self.assertRaises(AssertionError):
            _quadrature_budget(floor_fit, sigma_fit, 0.0)


if __name__ == "__main__":
    unittest.main()
