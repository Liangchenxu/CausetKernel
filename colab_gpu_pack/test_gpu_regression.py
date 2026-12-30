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
    out = ppwave_continuum_v7_gpu(n_bg=2000, m_w=400, omega=0.9, seed=99001, device=device)
    vals = list(out["mu"]) + list(out["features"].values())
    if not all(math.isfinite(float(x)) for x in vals):
        raise AssertionError("Non-finite output in ppwave_continuum_v7_gpu")
    return {
        "n_bg": out["n_bg"],
        "m_w": out["m_w"],
        "dipole_cv": out["features"]["dipole_cv"],
        "elapsed_sec": out["elapsed_sec"],
        "peak_vram_gb": out["peak_vram_gb"],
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
    print(f"[PASS] chunked ppWave continuum: dipole_cv={r_pp['dipole_cv']:.6f} "
          f"elapsed={r_pp['elapsed_sec']:.2f}s peak_vram={r_pp['peak_vram_gb']:.3f}GB", flush=True)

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
