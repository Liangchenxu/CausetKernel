"""Local theoretical & offline audits for CausetKernel v2.0 Apex upgrade.

1. RN effective charge coefficient c_Q(tau -> 0) continuum limit via deterministic
   20-mode x 64-node optical waist solver + even polynomial extrapolation
   c_Q(tau) = c_Q(0) + a2*(tau/r0)^2 + a4*(tau/r0)^4.
2. Offline high-charge RN Petrov Type-D blind audit from finalized 20k/4k checkpoints
   (Q/M in {0, 0.5, 0.8, 0.95}, 8 seeds each, zero tuning).
3. Parameter-free 4D Alexandrov diamond continuum verification of eta_Jac via
   deterministic QMC integration of infinitesimal traceless ellipsoid deformations.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2_mixed_curvature import static_spherical_waist_geometry_batch
from src.v2_spherical_metrics import (
    static_spherical_binet_bvp_distance,
    static_spherical_diamond_geometry,
    static_spherical_optical_distance,
)
from src.weyl_probes import _petrov_metrics, cubic_petrov_invariants, parity_project_gram

OUT_DIR = ROOT / "v2_outputs" / "continuum_theory"
HIGH_CKPT_DIR = ROOT / "v2_outputs" / "colab_a100" / "mixed_curvature_high" / "checkpoints"


def _fit_cq_from_points(r0: float, qs: np.ndarray, cvs: np.ndarray, force_origin: bool = False) -> Dict[str, float]:
    """Fit CV(Q) = [alpha +] beta * (1/r0^3 - c_Q * Q^2 / r0^4)."""
    a = 1.0 / (r0 ** 3)
    b = (qs ** 2) / (r0 ** 4)
    if force_origin:
        grid = np.linspace(0.5, 2.0, 15001)
        X = a - grid[:, None] * b[None, :]
        betas = (X @ cvs) / np.sum(X * X, axis=1)
        sse = np.sum((cvs[None, :] - betas[:, None] * X) ** 2, axis=1)
        idx = int(np.argmin(sse))
        ss_tot = float(np.sum((cvs - cvs.mean()) ** 2))
        return {
            "cQ": float(grid[idx]),
            "alpha": 0.0,
            "beta": float(betas[idx]),
            "r2": float(1.0 - sse[idx] / max(ss_tot, 1.0e-30)),
            "sse": float(sse[idx]),
        }
    # Linear affine regression in (Q^2 / r0^4) gives exact slope_b = -beta * c_Q,
    # Wait: at fixed r0, alpha + beta*(a - c_Q*b) is degenerate in (alpha, c_Q),
    # so for single-r0 fixed tau we MUST use physically exact through-origin CV(W_eff=0)=0!
    raise ValueError("Single-r0 fit must be through-origin")


def audit_rn_cq_continuum_limit() -> Dict[str, Any]:
    taus = [0.3, 0.5, 0.8, 1.2, 1.6, 2.2, 3.1]
    qs = np.array([0.0, 0.4, 0.6, 0.8, 0.9, 0.95], dtype=np.float64)
    r0_list = [3.2, 4.0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    results_by_r0: Dict[str, Any] = {}
    for r0 in r0_list:
        rows: List[Dict[str, Any]] = []
        for tau in taus:
            # Check horizon safety first
            safe = True
            min_margin = float("inf")
            for q in qs:
                try:
                    g = static_spherical_diamond_geometry(r0, tau, 1.0, float(q), 0.0)
                    r_plus = 1.0 + math.sqrt(max(1.0 - float(q) ** 2, 0.0))
                    margin = float(g["r_min"] - r_plus)
                    min_margin = min(min_margin, margin)
                    if margin <= 1.0e-3:
                        safe = False
                except Exception:
                    safe = False
            if not safe:
                rows.append({"tau": tau, "valid": False, "reason": f"horizon_reached (min_margin={min_margin:.4e})"})
                continue
            specs = [(1.0, float(q), 0.0, r0) for q in qs]
            geoms = static_spherical_waist_geometry_batch(specs, tau)
            cvs = np.array([g["cv_geom"] for g in geoms], dtype=np.float64)
            fit = _fit_cq_from_points(r0, qs, cvs, force_origin=True)
            # Binet residual check at Q=0.95 for this (r0, tau)
            g95 = geoms[-1]
            c_pt = np.array([r0, 0.0, 0.0], dtype=np.float64)
            e_pt = np.array([r0, 0.5 * float(g95["dt"]), 0.0], dtype=np.float64)
            d_opt = float(static_spherical_optical_distance(c_pt, e_pt, M=1.0, Q=0.95, Lambda=0.0, device=dev))
            d_bin = float(static_spherical_binet_bvp_distance(c_pt, e_pt, M=1.0, Q=0.95, Lambda=0.0))
            binet_err = abs(d_opt - d_bin) / max(abs(d_bin), 1.0e-30)
            rows.append({
                "tau": float(tau),
                "tau_over_r0": float(tau / r0),
                "valid": True,
                "min_horizon_margin": float(min_margin),
                "cQ": fit["cQ"],
                "beta": fit["beta"],
                "r2_origin": fit["r2"],
                "cv_q0": float(cvs[0]),
                "cv_q95": float(cvs[-1]),
                "binet_rel_err_q95": float(binet_err),
            })
        valid_rows = [r for r in rows if r["valid"]]
        x2 = np.array([r["tau_over_r0"] ** 2 for r in valid_rows], dtype=np.float64)
        y = np.array([r["cQ"] for r in valid_rows], dtype=np.float64)
        # Even polynomial: c_Q(tau) = c_Q(0) + a2*(tau/r0)^2 + a4*(tau/r0)^4
        A = np.column_stack([np.ones_like(x2), x2, x2 * x2])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        results_by_r0[f"r0={r0:.1f}"] = {
            "rows": rows,
            "even_poly_fit": {
                "cQ_0": float(coef[0]),
                "a2": float(coef[1]),
                "a4": float(coef[2]),
                "r2": float(1.0 - ss_res / max(ss_tot, 1.0e-30)),
                "max_abs_resid": float(np.max(np.abs(y - pred))),
            },
        }
    return results_by_r0


def audit_rn_cq_weak_field_r0_limit() -> Dict[str, Any]:
    """Scan r0 in {3.2, 4.0, 8.0, 16.0, 32.0, 64.0} at small tau/r0 to find exact c_Q(tau->0, r0->inf)."""
    r0_list = [3.2, 4.0, 8.0, 16.0, 32.0, 64.0]
    qs = np.array([0.0, 0.4, 0.6, 0.8, 0.9, 0.95], dtype=np.float64)
    ratio = 0.05  # small tau / r0 = 0.05 -> (tau/r0)^2 = 0.0025 (deep small-diamond limit)
    rows = []
    for r0 in r0_list:
        tau = ratio * r0
        specs = [(1.0, float(q), 0.0, r0) for q in qs]
        geoms = static_spherical_waist_geometry_batch(specs, tau)
        cvs = np.array([g["cv_geom"] for g in geoms], dtype=np.float64)
        fit = _fit_cq_from_points(r0, qs, cvs, force_origin=True)
        rows.append({
            "r0": float(r0),
            "M_over_r0": float(1.0 / r0),
            "tau": float(tau),
            "tau_over_r0": float(ratio),
            "cQ_small_tau": float(fit["cQ"]),
            "r2_origin": float(fit["r2"]),
            "diff_from_4_over_3": float(fit["cQ"] - 4.0 / 3.0),
        })
    # Extrapolate c_Q(tau->0, r0) vs M/r0 using quadratic in M/r0
    x = np.array([r["M_over_r0"] for r in rows], dtype=np.float64)
    y = np.array([r["cQ_small_tau"] for r in rows], dtype=np.float64)
    A = np.column_stack([np.ones_like(x), x, x * x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    r2 = float(1.0 - np.sum((y - pred) ** 2) / max(float(np.sum((y - y.mean()) ** 2)), 1e-30))
    return {
        "tau_over_r0": ratio,
        "rows": rows,
        "weak_field_extrapolation": {
            "cQ_inf": float(coef[0]),
            "b1_M_over_r0": float(coef[1]),
            "b2_M_over_r0_sq": float(coef[2]),
            "r2": r2,
            "diff_from_4_over_3": float(coef[0] - 4.0 / 3.0),
        },
    }


def audit_rn_petrov_offline() -> Dict[str, Any]:
    """Zero-tuning blind Petrov Type-D audit from finalized 20k/4k RN checkpoints."""
    cids = ["Mink", "Schw_ref", "RN_Q0.5", "RN_Q0.8", "RN_Q0.95"]
    data: Dict[str, List[Dict[str, Any]]] = {cid: [] for cid in cids}
    for cid in cids:
        for s in range(8):
            p = HIGH_CKPT_DIR / f"{cid}_seed{s:02d}.json"
            if not p.is_file():
                raise FileNotFoundError(f"Missing Tier High checkpoint: {p}")
            data[cid].append(json.loads(p.read_text(encoding="utf-8"))["record"])

    mink_i2 = np.array([r["features"]["I2"] for r in data["Mink"]], dtype=np.float64)
    mink_i3 = np.array([r["features"]["I3"] for r in data["Mink"]], dtype=np.float64)
    rows = []
    rng = np.random.default_rng(20261231)
    for cid in cids:
        recs = data[cid]
        j3s = np.array([r["features"]["J3"] for r in recs], dtype=np.float64)
        skews = np.array([r["features"]["petrov_skew"] for r in recs], dtype=np.float64)
        i2s = np.array([r["features"]["I2"] for r in recs], dtype=np.float64)
        i3s = np.array([r["features"]["I3"] for r in recs], dtype=np.float64)
        d_i2 = float(i2s.mean() - mink_i2.mean())
        d_i3 = float(i3s.mean() - mink_i3.mean())
        j3_deb = float(math.sqrt(6.0) * d_i3 / max(d_i2 ** 1.5, 1.0e-15)) if d_i2 > 1.0e-15 else None
        # Bootstrap 95% CI for debiased I3 and J3
        boot_i3 = []
        boot_j3 = []
        for _ in range(4000):
            bi2 = i2s[rng.integers(0, 8, 8)].mean() - mink_i2[rng.integers(0, 8, 8)].mean()
            bi3 = i3s[rng.integers(0, 8, 8)].mean() - mink_i3[rng.integers(0, 8, 8)].mean()
            boot_i3.append(bi3)
            if bi2 > 1.0e-15:
                boot_j3.append(math.sqrt(6.0) * bi3 / (bi2 ** 1.5))
        i3_lo, i3_hi = np.percentile(boot_i3, [2.5, 97.5])
        j3_ci = [float(x) for x in np.percentile(boot_j3, [2.5, 97.5])] if boot_j3 else None
        # Zero-tuning Type-D criterion: J3 < -0.5 (theory Type-D = -1.0, Type-N = 0.0)
        frac_typeD_j3 = float(np.mean(j3s < -0.5))
        frac_typeD_skew = float(np.mean(skews < -0.3))
        rows.append({
            "id": cid,
            "Q_over_M": float(recs[0]["Q"]) / max(float(recs[0]["M"]), 1.0) if recs[0]["M"] > 0 else None,
            "J3_raw_mean": float(j3s.mean()),
            "J3_raw_std": float(j3s.std(ddof=1)),
            "skew_raw_mean": float(skews.mean()),
            "skew_raw_std": float(skews.std(ddof=1)),
            "delta_I2": d_i2,
            "delta_I3": d_i3,
            "delta_I3_ci95": [float(i3_lo), float(i3_hi)],
            "J3_debiased": j3_deb,
            "J3_debiased_ci95": j3_ci,
            "typeD_pass_rate_J3_lt_m0p5": frac_typeD_j3,
            "typeD_pass_rate_skew_lt_m0p3": frac_typeD_skew,
        })
    rn_only = [r for r in rows if r["id"] != "Mink"]
    total_correct = sum(int(round(r["typeD_pass_rate_J3_lt_m0p5"] * 8)) for r in rn_only)
    return {
        "available_offline": True,
        "source": "v2_outputs/colab_a100/mixed_curvature_high/checkpoints (N_bg=20000, M_w=4000, 8 seeds)",
        "overall_rn_typeD_accuracy_J3_lt_m0p5": float(total_correct / (len(rn_only) * 8)),
        "rows": rows,
    }


def audit_eta_jac_parameter_free() -> Dict[str, Any]:
    """Deterministic QMC verification of eta_Jac on a pure 4D Alexandrov diamond.

    Deforms the flat 4D diamond |t| + sqrt(sum_a (x_a / L_a)^2) <= 1 with
    infinitesimal traceless ellipsoid axes L_a^2 = 1 + eps * e_a (zero metric
    parameters!), applies the exact V7 union-Jaccard parity operator in FP64,
    and extracts eta_Jac = dipole_cv / CV_geom(L_a^2).
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_bg = 32768
    m_w = 2048
    eps = 0.04  # small linear-regime deformation (CV_geom ~ 0.03-0.06, well above QMC floor)
    sobol = qmc.Sobol(d=4, scramble=True, seed=20260101)
    chunks = []
    have = 0
    while have < n_bg:
        q = sobol.random(65536)
        t = 2.0 * q[:, 0] - 1.0
        xyz = 2.0 * q[:, 1:4] - 1.0
        r = np.linalg.norm(xyz, axis=1)
        ok = (np.abs(t) + r) <= 1.0
        if ok.any():
            chunks.append(np.column_stack([t[ok], xyz[ok]]))
            have += int(ok.sum())
    base_pts = np.concatenate(chunks, axis=0)[:n_bg]

    def eval_ellipsoid(e_vec: Tuple[float, float, float]) -> Dict[str, float]:
        L_sq = 1.0 + eps * np.array(e_vec, dtype=np.float64)
        L = np.sqrt(L_sq)
        cv_geom = float(np.std(L_sq) / np.mean(L_sq))
        # Rescale spatial coordinates by L_a (exact linear deformation of waist ellipsoid)
        pts = base_pts.copy()
        pts[:, 1:4] *= L[None, :]
        t_t = torch.as_tensor(pts[:, 0], dtype=torch.float64, device=dev)
        xyz_t = torch.as_tensor(pts[:, 1:4], dtype=torch.float64, device=dev)
        pool_n = 2 * m_w
        p_t, p_xyz = t_t[:pool_n], xyz_t[:pool_n]
        dt = p_t[:, None] - t_t[None, :]
        dist = torch.cdist(p_xyz, xyz_t)
        causal = torch.abs(dt) >= dist
        P = causal & (dt > 0.0)
        F = causal & (dt < 0.0)
        p_c = P.sum(dim=1).to(torch.float64).cpu().numpy()
        f_c = F.sum(dim=1).to(torch.float64).cpu().numpy()
        p4, f4 = np.power(np.clip(p_c, 1e-15, None), 0.25), np.power(np.clip(f_c, 1e-15, None), 0.25)
        tau = p4 / (p4 + f4)
        sel = np.argsort(np.abs(tau - 0.5), kind="stable")[:m_w]
        sel_t = torch.as_tensor(sel, dtype=torch.int64, device=dev)
        U = (P.index_select(0, sel_t) | F.index_select(0, sel_t)).to(torch.float64)
        del P, F, causal
        sz = U.sum(dim=1)
        inter = U @ U.t()
        S = inter / torch.clamp(sz[:, None] + sz[None, :] - inter, min=1.0)
        S = 0.5 * (S + S.t())
        del U, inter
        tau_s = tau[sel]
        prod = np.power(np.clip(p_c[sel] * f_c[sel], 0.0, None), 0.25)
        u_rad = 1.0 - prod / max(float(prod.max()), 1e-12)
        G = parity_project_gram(S, tau_s, u_rad, mode="parity_full", precision="float64")
        vals = torch.linalg.eigh(G)[0][-6:].flip(0).cpu().numpy()
        m = _petrov_metrics(vals[:3])
        m.update(cubic_petrov_invariants(vals[:3]))
        return {
            "cv_geom": cv_geom,
            "dipole_cv": float(m["dipole_cv"]),
            "J3": float(m["J3"]),
            "eta_raw": float(m["dipole_cv"] / max(cv_geom, 1e-15)) if cv_geom > 0 else 0.0,
        }

    flat = eval_ellipsoid((0.0, 0.0, 0.0))
    typeN = eval_ellipsoid((1.0, -1.0, 0.0))
    typeD = eval_ellipsoid((1.0, 1.0, -2.0))
    eta_N = math.sqrt(max(0.0, typeN["dipole_cv"] ** 2 - flat["dipole_cv"] ** 2)) / typeN["cv_geom"]
    eta_D = math.sqrt(max(0.0, typeD["dipole_cv"] ** 2 - flat["dipole_cv"] ** 2)) / typeD["cv_geom"]
    return {
        "protocol": "Deterministic 4D Sobol QMC Alexandrov diamond (N_bg=32768, M_w=2048, eps=0.04, metric-free)",
        "flat_qmc_floor": flat["dipole_cv"],
        "TypeN_traceless_1_m1_0": {**typeN, "eta_Jac_denoised": float(eta_N)},
        "TypeD_traceless_1_1_m2": {**typeD, "eta_Jac_denoised": float(eta_D)},
        "mean_eta_Jac_continuum": float(0.5 * (eta_N + eta_D)),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Auditing RN c_Q(tau -> 0) continuum limit...", flush=True)
    cq_res = audit_rn_cq_continuum_limit()
    for r0k, val in cq_res.items():
        fp = val["even_poly_fit"]
        print(f"  {r0k}: c_Q(0)={fp['cQ_0']:.6f}, a2={fp['a2']:.4f}, a4={fp['a4']:.4f}, R2={fp['r2']:.6f}, max_resid={fp['max_abs_resid']:.3e}", flush=True)
        for r in val["rows"]:
            if r["valid"]:
                print(f"    tau={r['tau']:.1f} (tau/r0={r['tau_over_r0']:.3f}): cQ={r['cQ']:.6f}, R2={r['r2_origin']:.6f}, binet_err={r['binet_rel_err_q95']:.2e}", flush=True)
            else:
                print(f"    tau={r['tau']:.1f}: SKIP ({r['reason']})", flush=True)

    print("1b. Auditing RN c_Q(tau->0, r0->inf) weak-field limit...", flush=True)
    wf_res = audit_rn_cq_weak_field_r0_limit()
    wfe = wf_res["weak_field_extrapolation"]
    print(f"  c_Q(tau->0, r0->inf) = {wfe['cQ_inf']:.6f} (diff from 4/3: {wfe['diff_from_4_over_3']:+.6f}, R2={wfe['r2']:.6f})", flush=True)
    for r in wf_res["rows"]:
        print(f"    r0={r['r0']:5.1f} (M/r0={r['M_over_r0']:.4f}): c_Q={r['cQ_small_tau']:.6f} (diff_4/3={r['diff_from_4_over_3']:+.6f})", flush=True)

    print("2. Auditing high-charge RN Petrov Type-D offline (20k/4k, 8 seeds)...", flush=True)
    petrov_res = audit_rn_petrov_offline()
    print(f"  Overall RN Type-D accuracy (J3 < -0.5, zero tuning): {petrov_res['overall_rn_typeD_accuracy_J3_lt_m0p5']*100:.2f}%", flush=True)
    for r in petrov_res["rows"]:
        print(f"    {r['id']}: J3_raw={r['J3_raw_mean']:.4f}+/-{r['J3_raw_std']:.4f}, J3_deb={r['J3_debiased']}, skew={r['skew_raw_mean']:.4f}, TypeD_rate={r['typeD_pass_rate_J3_lt_m0p5']*100:.1f}%", flush=True)

    print("3. Auditing parameter-free 4D Alexandrov eta_Jac...", flush=True)
    eta_res = audit_eta_jac_parameter_free()
    print(f"  flat_floor={eta_res['flat_qmc_floor']:.5f} | TypeN eta={eta_res['TypeN_traceless_1_m1_0']['eta_Jac_denoised']:.5f} (J3={eta_res['TypeN_traceless_1_m1_0']['J3']:.4f}) | TypeD eta={eta_res['TypeD_traceless_1_1_m2']['eta_Jac_denoised']:.5f} (J3={eta_res['TypeD_traceless_1_1_m2']['J3']:.4f}) | mean={eta_res['mean_eta_Jac_continuum']:.5f}", flush=True)

    payload = {
        "schema_version": "v2_continuum_theory_audit_v1",
        "elapsed_sec": float(time.perf_counter() - t0),
        "rn_cq_continuum_limit": cq_res,
        "rn_cq_weak_field_r0_limit": wf_res,
        "rn_petrov_offline_20k_4k": petrov_res,
        "eta_jac_parameter_free": eta_res,
    }
    out_path = OUT_DIR / "summary.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path.relative_to(ROOT)} in {payload['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
