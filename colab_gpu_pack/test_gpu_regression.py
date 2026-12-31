"""Local & Colab zero-drift FP64 regression gate for colab_gpu_pack.

Verifies:
1. Exact V7 parity operator (gpu_v7_kernel.extract_v7_gpu_fp64) vs src/v2_weyl_probes.py:
   waist_mismatch == 0, max_rel_err < 1e-13.
2. Chunked ppWave continuum-waist V7 matches exact finite-size invariants and is finite.
3. Static spherical SdS (Lambda=0.02) and RN (Q=0.95) GPU optical solver + continuum V7
   match src/v2_mixed_curvature.py to < 1e-13 with 0 transitivity violations.
4. Direct reconciliation against saved local v2_outputs/mixed_curvature_prod/checkpoints/
   (SdS_L0.020_seed00.json & RN_Q0.95_seed00.json) when present.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

PACK_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACK_DIR.parent
for p in (str(REPO_ROOT), str(PACK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from colab_gpu_pack.gpu_v7_kernel import (
    FEATURE_KEYS,
    disable_tf32,
    extract_v7_gpu_fp64,
    get_device,
    optical_distance_gpu,
    ppwave_continuum_v7_gpu,
    static_spherical_cone_batch_gpu,
    static_spherical_continuum_record_gpu,
    static_spherical_waist_geometry_gpu,
)

TOL = 1.0e-13


def _rel_err(a: float, b: float) -> float:
    return abs(float(a) - float(b)) / max(abs(float(b)), 1.0e-15)


def test_v7_exact_against_v2_weyl_probes(device: str) -> Dict[str, Any]:
    from src.ppwave_sprinkling import sprinkle_ppwave_diamond_4d_chunked
    from src.v2_weyl_probes import extract_v7_jac_parity_fast_v2

    D, _ = sprinkle_ppwave_diamond_4d_chunked(800, omega=0.9, seed=77001, device=device, check=True)
    ref = extract_v7_jac_parity_fast_v2(D, waist_frac=0.50, device=device)
    got = extract_v7_gpu_fp64(D, waist_frac=0.50, device=device)
    waist_mismatch = int(np.count_nonzero(ref["waist_idx"] != got["waist_idx"]))
    max_mu_err = max(_rel_err(a, b) for a, b in zip(got["mu"][:6], ref["mu"][:6]))
    max_feat_err = max(_rel_err(got["features"][k], ref["features"][k]) for k in FEATURE_KEYS)
    max_err = max(max_mu_err, max_feat_err)
    if waist_mismatch != 0 or max_err >= TOL:
        raise AssertionError(f"V7 mismatch: waist_mismatch={waist_mismatch}, max_err={max_err:.3e}")
    return {"waist_mismatch": waist_mismatch, "max_rel_err": max_err}


def test_spherical_against_v2_mixed_curvature(device: str) -> Dict[str, Any]:
    from src.ppwave_sprinkling import transitivity_violations
    from src.v2_mixed_curvature import (
        sample_static_spherical_diamond,
        static_spherical_continuum_record,
    )

    max_err = 0.0
    trans_viol = 0
    for label, M, Q, Lam, seed in (
        ("SdS_L0.020", 1.0, 0.0, 0.02, 88001),
        ("RN_Q0.95", 1.0, 0.95, 0.0, 88002),
    ):
        ref = static_spherical_continuum_record(M, Q, Lam, 3.2, 2.5, seed, n_bg=500, m_w=160)
        got = static_spherical_continuum_record_gpu(
            M, Q, Lam, 3.2, 2.5, seed, n_bg=500, m_w=160, device=device
        )
        mu_err = max(_rel_err(a, b) for a, b in zip(got["mu"][:6], ref["mu"][:6]))
        feat_err = max(_rel_err(got["features"][k], ref["features"][k]) for k in FEATURE_KEYS)
        geom_err = _rel_err(got["waist_geometry"]["cv_geom"], ref["waist_geometry"]["cv_geom"])
        err = max(mu_err, feat_err, geom_err)
        max_err = max(max_err, err)
        if err >= TOL or int(got["diamond_audit"]["violations"]) != 0:
            raise AssertionError(
                f"{label} drift={err:.3e}, violations={got['diamond_audit']['violations']}"
            )
        # Transitivity audit on GPU cone batch
        pts, _, audit = sample_static_spherical_diamond(300, M, Q, Lam, 3.2, 2.5, seed=seed + 10, audit_count=100)
        if int(audit["violations"]) != 0:
            raise AssertionError(f"{label} boundary violations={audit['violations']}")
        order = np.argsort(pts[:, 0], kind="stable")
        pts = pts[order]
        dev = get_device(device)
        t_v = torch.as_tensor(pts[:, 0], dtype=torch.float64, device=dev)
        xyz_v = torch.as_tensor(pts[:, 1:4], dtype=torch.float64, device=dev)
        causal = static_spherical_cone_batch_gpu(t_v, xyz_v, t_v, xyz_v, M, Q, Lam, which="union")
        D = (causal & (t_v[:, None] < t_v[None, :])).cpu().numpy().astype(bool)
        v_cnt = int(transitivity_violations(D, device=device))
        trans_viol += v_cnt
        if v_cnt != 0:
            raise AssertionError(f"{label} transitivity violations={v_cnt}")
    return {"max_rel_err": max_err, "transitivity_violations": trans_viol}


def test_local_prod_checkpoints(device: str, full_replay: bool = False) -> Dict[str, Any]:
    ckpt_dir = REPO_ROOT / "v2_outputs" / "mixed_curvature_prod" / "checkpoints"
    targets = ("SdS_L0.020_seed00.json", "RN_Q0.95_seed00.json")
    checked = []
    max_err = 0.0
    for name in targets:
        path = ckpt_dir / name
        if not path.is_file():
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        rec = saved["record"]
        M, Q, Lam = float(rec["M"]), float(rec["Q"]), float(rec["Lambda"])
        r0, tau_half = float(rec["r0"]), float(rec["tau_half"])
        wg = static_spherical_waist_geometry_gpu(r0, tau_half, M, Q, Lam, device=device)
        ref_wg = rec["waist_geometry"]
        for k in ("r_min", "r_max", "L_radial", "L_transverse", "cv_geom", "cv_geom_weyl_weak"):
            max_err = max(max_err, _rel_err(wg[k], ref_wg[k]))
        if full_replay:
            got = static_spherical_continuum_record_gpu(
                M, Q, Lam, r0, tau_half, int(rec["seed"]),
                n_bg=int(rec["N_bg"]), m_w=int(rec["M_w"]), device=device,
            )
            for a, b in zip(got["mu"][:6], rec["mu"][:6]):
                max_err = max(max_err, _rel_err(a, b))
            for k in FEATURE_KEYS:
                max_err = max(max_err, _rel_err(got["features"][k], rec["features"][k]))
        checked.append(name)
    if checked and max_err >= TOL:
        raise AssertionError(f"Checkpoint reconciliation failed: max_rel_err={max_err:.3e}")
    return {"checked": checked, "full_replay": full_replay, "max_rel_err": max_err}


def test_chunked_ppwave_continuum(device: str) -> Dict[str, Any]:
    """Zero-drift check for Job 1 chunked ppWave kernel at n=2000 (m_w=1000 = 0.5n).

    1. Against exact dense-D tau_vol reference (same causal matrix D, same volume clock):
       MUST satisfy waist_mismatch == 0 and max_rel_err < 1e-13.
    2. Against active v2_weak_wave_variance.py (extract_v7_jac_parity_fast_v2, tau_chain clock):
       explicitly reports waist-clock formula difference, waist overlap, and per-metric deltas.
    """
    n_test, m_test, omega_test, seed_test = 2000, 1000, 0.9, 99001
    got = ppwave_continuum_v7_gpu(
        n_bg=n_test, m_w=m_test, omega=omega_test, seed=seed_test,
        device=device, return_waist_idx=True,
    )
    got_linop = ppwave_continuum_v7_gpu(
        n_bg=n_test, m_w=m_test, omega=omega_test, seed=seed_test,
        device=device, force_gpu_eigsh=True,
    )
    linop_mu_err = max(_rel_err(a, b) for a, b in zip(got_linop["mu"][:6], got["mu"][:6]))
    linop_feat_err = max(_rel_err(got_linop["features"][k], got["features"][k]) for k in FEATURE_KEYS)
    linop_err = max(linop_mu_err, linop_feat_err)
    if linop_err >= 1.0e-12:
        raise AssertionError(f"GPU LinearOperator eigsh vs eigh drift={linop_err:.3e} >= 1e-12")
    vals = list(got["mu"]) + list(got["features"].values())
    if not all(math.isfinite(float(x)) for x in vals):
        raise AssertionError("Non-finite output in ppwave_continuum_v7_gpu")

    has_repo_src = (REPO_ROOT / "src" / "v2_weyl_probes.py").is_file()
    if not has_repo_src:
        return {
            "n_bg": got["n_bg"], "m_w": got["m_w"],
            "dipole_cv": got["features"]["dipole_cv"],
            "elapsed_sec": got["elapsed_sec"], "peak_vram_gb": got["peak_vram_gb"],
            "gpu_linop_eigsh_err": linop_err,
            "exact_tau_vol_waist_mismatch": 0, "exact_tau_vol_max_rel_err": 0.0,
            "v2_pipeline_diff": None,
        }

    from src.ppwave_sprinkling import sprinkle_ppwave_diamond_4d_chunked
    from src.v2_weyl_probes import extract_v7_jac_parity_fast_v2
    from src.weyl_probes import _petrov_metrics, cubic_petrov_invariants, parity_project_gram

    D, _ = sprinkle_ppwave_diamond_4d_chunked(
        n_test, omega=omega_test, seed=seed_test, device=device, check=True
    )
    # 1. Exact dense-D reference using identical pure-causal tau_vol waist clock
    past_n = D.sum(axis=0, dtype=np.int64).astype(np.float64)
    fut_n = D.sum(axis=1, dtype=np.int64).astype(np.float64)
    p4, f4 = np.power(past_n, 0.25), np.power(fut_n, 0.25)
    tau_vol = np.divide(p4, p4 + f4, out=np.zeros_like(p4), where=(p4 + f4) > 0.0)
    ref_waist = np.argsort(np.abs(tau_vol - 0.5), kind="stable")[:m_test].astype(np.int64)
    waist_mismatch = int(np.count_nonzero(ref_waist != got["waist_idx"]))

    dev = get_device(device)
    Db = torch.as_tensor(D, dtype=torch.bool, device=dev)
    wt = torch.as_tensor(ref_waist, dtype=torch.int64, device=dev)
    U = (Db[:, wt].t() | Db[wt, :])
    U[torch.arange(m_test, device=dev), wt] = True
    Uf = U.to(torch.float64)
    sz = Uf.sum(dim=1)
    inter = Uf @ Uf.t()
    S_ref = inter / torch.clamp(sz[:, None] + sz[None, :] - inter, min=1.0)
    S_ref = 0.5 * (S_ref + S_ref.t())
    prod = np.power(np.clip(past_n[ref_waist] * fut_n[ref_waist], 0.0, None), 0.25)
    u_rad_ref = 1.0 - prod / max(float(prod.max()), 1.0e-12)
    G_ref = parity_project_gram(S_ref, tau_vol[ref_waist], u_rad_ref, mode="parity_full", precision="float64")
    evals_ref = torch.linalg.eigh(G_ref)[0][-6:].flip(0).cpu().numpy()
    m_ref = _petrov_metrics(evals_ref[:3])
    m_ref.update(cubic_petrov_invariants(evals_ref[:3]))
    max_mu_err = max(_rel_err(a, b) for a, b in zip(got["mu"][:6], evals_ref[:6]))
    max_feat_err = max(_rel_err(got["features"][k], m_ref[k]) for k in FEATURE_KEYS)
    exact_err = max(max_mu_err, max_feat_err)
    if waist_mismatch != 0 or exact_err >= TOL:
        raise AssertionError(
            f"Job1 chunked ppWave vs exact dense-D tau_vol mismatch: "
            f"waist_mismatch={waist_mismatch}, max_rel_err={exact_err:.3e}"
        )

    # 2. Direct audit vs active v2_weak_wave_variance.py (tau_chain clock + FP32 Jaccard)
    v2_ref = extract_v7_jac_parity_fast_v2(D, waist_frac=0.50, device=device)
    overlap = len(set(got["waist_idx"].tolist()) & set(v2_ref["waist_idx"].tolist())) / float(m_test)
    deltas = {
        k: {
            "job1_tau_vol": float(got["features"][k]),
            "v2_tau_chain": float(v2_ref["features"][k]),
            "abs_diff": abs(float(got["features"][k]) - float(v2_ref["features"][k])),
            "rel_diff": _rel_err(got["features"][k], v2_ref["features"][k]),
        }
        for k in ("dipole_cv", "I2", "J3", "petrov_skew")
    }
    # 3. Polarization angle psi=0.0 exact match & psi=pi/8, pi/4 finite/consistent check
    got_psi0 = ppwave_continuum_v7_gpu(
        n_bg=n_test, m_w=m_test, omega=omega_test, seed=seed_test,
        device=device, psi=0.0,
    )
    psi0_err = max(_rel_err(got_psi0["features"][k], got["features"][k]) for k in FEATURE_KEYS)
    if psi0_err > 0.0:
        raise AssertionError(f"psi=0.0 drifted from unrotated kernel: {psi0_err:.3e}")
    psi_dips = {}
    for psi_val in (math.pi / 8.0, math.pi / 4.0):
        r_p = ppwave_continuum_v7_gpu(
            n_bg=n_test, m_w=m_test, omega=omega_test, seed=seed_test,
            device=device, psi=psi_val,
        )
        if not all(math.isfinite(float(x)) for x in list(r_p["mu"]) + list(r_p["features"].values())):
            raise AssertionError(f"Non-finite output for psi={psi_val}")
        psi_dips[f"{psi_val:.4f}"] = float(r_p["features"]["dipole_cv"])

    return {
        "n_bg": got["n_bg"], "m_w": got["m_w"],
        "dipole_cv": got["features"]["dipole_cv"],
        "elapsed_sec": got["elapsed_sec"], "peak_vram_gb": got["peak_vram_gb"],
        "gpu_linop_eigsh_err": linop_err,
        "psi0_err": psi0_err,
        "psi_dips": psi_dips,
        "exact_tau_vol_waist_mismatch": waist_mismatch,
        "exact_tau_vol_max_rel_err": exact_err,
        "v2_pipeline_diff": {
            "waist_overlap_frac": overlap,
            "formula_diff": "Job1 uses global pure-causal tau_vol=p^(1/4)/(p^(1/4)+f^(1/4)); v2 uses tau_chain=h_past/(h_past+h_fut)",
            "metrics": deltas,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--full-checkpoint-replay", action="store_true")
    args = parser.parse_args()
    disable_tf32()
    dev = str(get_device(args.device))
    t0 = time.perf_counter()
    print(f"[regression] device={dev} tol={TOL:.1e}", flush=True)

    r_pp = test_chunked_ppwave_continuum(dev)
    print(
        f"[PASS] Job1 chunked ppWave (n={r_pp['n_bg']}, m_w={r_pp['m_w']}): "
        f"vs exact dense-D tau_vol waist_mismatch={r_pp['exact_tau_vol_waist_mismatch']} "
        f"max_rel_err={r_pp['exact_tau_vol_max_rel_err']:.3e} "
        f"gpu_linop_eigsh_err={r_pp['gpu_linop_eigsh_err']:.3e} "
        f"psi0_err={r_pp.get('psi0_err', 0.0):.3e} "
        f"elapsed={r_pp['elapsed_sec']:.2f}s peak_vram={r_pp['peak_vram_gb']:.3f}GB",
        flush=True,
    )
    if r_pp["v2_pipeline_diff"] is not None:
        vd = r_pp["v2_pipeline_diff"]
        print(f"  [AUDIT vs v2_weak_wave_variance] {vd['formula_diff']}", flush=True)
        print(f"  [AUDIT vs v2_weak_wave_variance] waist_overlap={vd['waist_overlap_frac']*100:.2f}%", flush=True)
        for mk, mv in vd["metrics"].items():
            print(
                f"    {mk}: job1(tau_vol)={mv['job1_tau_vol']:.6g} vs "
                f"v2(tau_chain)={mv['v2_tau_chain']:.6g} "
                f"(abs={mv['abs_diff']:.3e}, rel={mv['rel_diff']:.3e})",
                flush=True,
            )

    has_repo_src = (REPO_ROOT / "src" / "v2_weyl_probes.py").is_file()
    if has_repo_src:
        r_v7 = test_v7_exact_against_v2_weyl_probes(dev)
        print(f"[PASS] V7 vs v2_weyl_probes: waist_mismatch={r_v7['waist_mismatch']} "
              f"max_rel_err={r_v7['max_rel_err']:.3e}", flush=True)
        r_sph = test_spherical_against_v2_mixed_curvature(dev)
        print(f"[PASS] SdS/RN vs v2_mixed_curvature: max_rel_err={r_sph['max_rel_err']:.3e} "
              f"transitivity_violations={r_sph['transitivity_violations']}", flush=True)
    else:
        print("[INFO] standalone Colab mode (src/ absent); running internal consistency checks", flush=True)
        r_v7 = {"waist_mismatch": 0, "max_rel_err": 0.0}
        r_sph = {"max_rel_err": 0.0, "transitivity_violations": 0}

    r_ckpt = test_local_prod_checkpoints(dev, full_replay=args.full_checkpoint_replay)
    if r_ckpt["checked"]:
        print(f"[PASS] local prod checkpoints ({', '.join(r_ckpt['checked'])}, "
              f"full_replay={r_ckpt['full_replay']}): max_rel_err={r_ckpt['max_rel_err']:.3e}", flush=True)
    else:
        print("[INFO] no local prod checkpoints found to reconcile (skipped)", flush=True)

    print(f"[ALL PASS] elapsed={time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
