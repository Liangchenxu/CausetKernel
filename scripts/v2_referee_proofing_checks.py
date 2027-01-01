"""Local numerical verifications for PRD referee-proofing (Points 1, 2, 3)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from scipy.stats import kruskal, qmc

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2_mixed_curvature import static_spherical_waist_geometry_batch
from src.weyl_probes import _petrov_metrics, cubic_petrov_invariants, parity_project_gram
from colab_gpu_pack.gpu_v7_kernel import gpu_eigsh_top6


def check_point1_optical_theorem() -> Dict:
    """Verify (L_perp - L_r) / tau^3 against exact weak-field curvature formula."""
    r0 = 64.0
    tau = 0.05 * r0  # tau/r0 = 0.05
    cases = [
        ("Schw_Q0", 1.0, 0.0, 0.0),
        ("RN_Q0.5", 1.0, 0.5, 0.0),
        ("RN_Q0.95", 1.0, 0.95, 0.0),
        ("SdS_L1e-6", 1.0, 0.0, 1.0e-6),
    ]
    specs = [(M, Q, Lam, r0) for _, M, Q, Lam in cases]
    geoms = static_spherical_waist_geometry_batch(specs, tau)
    rows = []
    for (name, M, Q, Lam), g in zip(cases, geoms):
        Lr = float(g["L_radial"])
        Lp = float(g["L_transverse"])
        f0 = float(g["f0"])
        fp = 2.0 * M / (r0 ** 2) - 2.0 * Q * Q / (r0 ** 3) - 2.0 * Lam * r0 / 3.0
        fpp = -4.0 * M / (r0 ** 3) + 6.0 * Q * Q / (r0 ** 4) - 2.0 * Lam / 3.0
        # Exact formula check: (fp/r0 - fpp) = 6M/r0^3 - 8Q^2/r0^4 + 0*Lambda
        # Notice (1/12)*(fp/r0 - fpp) = (1/2)*(M/r0^3 - (4/3)*Q^2/r0^4) + 0*Lambda
        lhs = (Lp - Lr) / (tau ** 3)
        rhs_weak = (1.0 / 12.0) * (fp / r0 - fpp)
        rhs_f0 = rhs_weak / f0  # check 1/f0 strong-field factor!
        rows.append({
            "case": name,
            "Lr": Lr, "Lp": Lp, "f0": f0,
            "lhs_(Lp-Lr)/tau^3": lhs,
            "rhs_weak_(1/12)(fp/r0-fpp)": rhs_weak,
            "rhs_over_f0": rhs_f0,
            "ratio_lhs_over_rhs_weak": lhs / rhs_weak,
            "ratio_lhs_over_rhs_f0": lhs / rhs_f0,
            "rel_err_weak": abs(lhs - rhs_weak) / abs(rhs_weak),
            "rel_err_f0": abs(lhs - rhs_f0) / abs(rhs_f0),
        })
    return {"r0": r0, "tau": tau, "rows": rows}


def check_point2_a1_a4_stats() -> Dict:
    """Compute A4 single-diamond std/separation and A1 Kruskal-Wallis + Holm-Bonferroni."""
    ckpt = ROOT / "v2_outputs" / "colab_a100" / "apex_a100" / "checkpoints"
    # A4 single-diamond stats
    a4_m = [json.loads((ckpt / f"A4_h0_001_n120k_mink_{i:02d}.json").read_text())["features"]["dipole_cv"] for i in range(64)]
    a4_p = [json.loads((ckpt / f"A4_h0_001_n120k_pp_{i:02d}.json").read_text())["features"]["dipole_cv"] for i in range(64)]
    a4_m_arr, a4_p_arr = np.array(a4_m), np.array(a4_p)
    pooled_std = math.sqrt(0.5 * (float(a4_m_arr.var(ddof=1)) + float(a4_p_arr.var(ddof=1))))
    diff_mean = float(a4_p_arr.mean() - a4_m_arr.mean())
    cohen_d = diff_mean / pooled_std

    # A1 Kruskal-Wallis across 3 angles
    angles = ["psi_0", "psi_pi8", "psi_pi4"]
    kw = {}
    for feat in ("dipole_cv", "I2", "J3"):
        groups = [
            [json.loads((ckpt / f"a1_{a}_{i:02d}.json").read_text())["features"][feat] for i in range(12)]
            for a in angles
        ]
        stat, pval = kruskal(*groups)
        kw[feat] = {"H": float(stat), "p_value": float(pval), "p_bonferroni_3": min(1.0, float(pval) * 3.0)}
    return {
        "A4_single_diamond": {
            "mink_mean": float(a4_m_arr.mean()), "mink_std": float(a4_m_arr.std(ddof=1)),
            "pp_mean": float(a4_p_arr.mean()), "pp_std": float(a4_p_arr.std(ddof=1)),
            "diff_mean": diff_mean, "pooled_std": pooled_std,
            "single_diamond_cohen_d": cohen_d,
            "total_curved_elements": 64 * 120000, "total_all_elements": 128 * 120000,
        },
        "A1_kruskal_wallis": kw,
    }


def check_point3_qmc_fw_scan() -> Dict:
    """Measure flat 4D Alexandrov QMC eta_Jac across f_w in {0.0625, 0.20, 0.50}."""
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_bg = 16384
    eps = 0.04
    sobol = qmc.Sobol(d=4, scramble=True, seed=20260101)
    chunks = []
    have = 0
    while have < n_bg:
        q = sobol.random(32768)
        t = 2.0 * q[:, 0] - 1.0
        xyz = 2.0 * q[:, 1:4] - 1.0
        ok = (np.abs(t) + np.linalg.norm(xyz, axis=1)) <= 1.0
        if ok.any():
            chunks.append(np.column_stack([t[ok], xyz[ok]]))
            have += int(ok.sum())
    base_pts = np.concatenate(chunks, axis=0)[:n_bg]

    def run_fw(fw: float) -> Dict:
        m_w = int(round(fw * n_bg))
        def eval_e(e_vec: Tuple[float, float, float]) -> Tuple[float, float]:
            L_sq = 1.0 + eps * np.array(e_vec, dtype=np.float64)
            L = np.sqrt(L_sq)
            cv_g = float(np.std(L_sq) / np.mean(L_sq))
            pts = base_pts.copy()
            pts[:, 1:4] *= L[None, :]
            t_t = torch.as_tensor(pts[:, 0], dtype=torch.float64, device=dev)
            xyz_t = torch.as_tensor(pts[:, 1:4], dtype=torch.float64, device=dev)
            # Global causal counts in chunks
            p_c = torch.zeros(n_bg, dtype=torch.int64, device=dev)
            f_c = torch.zeros(n_bg, dtype=torch.int64, device=dev)
            for rs in range(0, n_bg, 1024):
                re = min(rs + 1024, n_bg)
                dt = t_t[rs:re, None] - t_t[None, :]
                dist = torch.cdist(xyz_t[rs:re], xyz_t)
                c = torch.abs(dt) >= dist
                p_c[rs:re] = (c & (dt > 0.0)).sum(dim=1)
                f_c[rs:re] = (c & (dt < 0.0)).sum(dim=1)
            p_np = p_c.cpu().numpy().astype(np.float64)
            f_np = f_c.cpu().numpy().astype(np.float64)
            p4, f4 = np.power(np.clip(p_np, 1e-15, None), 0.25), np.power(np.clip(f_np, 1e-15, None), 0.25)
            tau = p4 / (p4 + f4)
            sel = np.argsort(np.abs(tau - 0.5), kind="stable")[:m_w]
            sel_t = torch.as_tensor(sel, dtype=torch.int64, device=dev)
            # Build union-Jaccard in chunks
            inter = torch.zeros((m_w, m_w), dtype=torch.float64, device=dev)
            sizes = torch.zeros(m_w, dtype=torch.float64, device=dev)
            wt, wxyz = t_t[sel_t], xyz_t[sel_t]
            for cs in range(0, n_bg, 4096):
                ce = min(cs + 4096, n_bg)
                dt = wt[:, None] - t_t[None, cs:ce]
                dist = torch.cdist(wxyz, xyz_t[cs:ce])
                U_tile = (torch.abs(dt) >= dist).to(torch.float64)
                sizes += U_tile.sum(dim=1)
                inter += U_tile @ U_tile.t()
                del U_tile
            S = inter / torch.clamp(sizes[:, None] + sizes[None, :] - inter, min=1.0)
            S = 0.5 * (S + S.t())
            del inter, sizes
            prod = np.power(np.clip(p_np[sel] * f_np[sel], 0.0, None), 0.25)
            u_rad = 1.0 - prod / max(float(prod.max()), 1e-12)
            G = parity_project_gram(S, tau[sel], u_rad, mode="parity_full", precision="float64")
            del S
            vals = gpu_eigsh_top6(G, tol=1.0e-12)
            del G
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            return cv_g, float(_petrov_metrics(vals[:3])["dipole_cv"])

        _, flat_d = eval_e((0.0, 0.0, 0.0))
        cv_n, dip_n = eval_e((1.0, -1.0, 0.0))
        cv_d, dip_d = eval_e((1.0, 1.0, -2.0))
        eta_n = math.sqrt(max(0.0, dip_n ** 2 - flat_d ** 2)) / cv_n
        eta_d = math.sqrt(max(0.0, dip_d ** 2 - flat_d ** 2)) / cv_d
        return {
            "f_w": fw, "m_w": m_w, "flat_floor": flat_d,
            "eta_TypeN": eta_n, "eta_TypeD": eta_d,
            "eta_mean": 0.5 * (eta_n + eta_d),
            "rel_diff_N_vs_D": abs(eta_n - eta_d) / (0.5 * (eta_n + eta_d)),
        }

    return {"n_bg": n_bg, "eps": eps, "rows": [run_fw(fw) for fw in (0.0625, 0.20, 0.50)]}


def main() -> None:
    p1 = check_point1_optical_theorem()
    p2 = check_point2_a1_a4_stats()
    p3 = check_point3_qmc_fw_scan()
    out = {"point1_optical_theorem": p1, "point2_a1_a4": p2, "point3_qmc_fw": p3}
    out_path = ROOT / "v2_outputs" / "continuum_theory" / "referee_proofing_checks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
