"""Exp 09 — intruder-mode autopsy, parity projection, variance ablation, and vacuum Petrov proof."""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.stats import ttest_ind

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.curved_sprinkling import (
    _kasner_support_torch,
    _kasner_type_d_directions,
    sprinkle_kasner_typeD_4d,
    sprinkle_nariai_diamond_4d,
)
from src.ppwave_sprinkling import (
    sprinkle_conformal_ds_ppwave_4d,
    sprinkle_ppwave_diamond_4d,
    transitivity_violations,
)
from src.weyl_probes import (
    _deterministic_svd_lowrank,
    _double_centered_top_eigs_batch,
    _exp06_geometry,
    _link_pauli_jordan_chunked,
    _spectral_submatrix,
    extract_exp09_ablation_suite,
    parity_project_gram,
)

OUT_DIR = ROOT / "results" / "exp09_variance_and_parity_projection"
LOG_PATH = ROOT / "RESEARCH_LOG.md"
LOG_MARKER = "<!-- EXP09_RESULTS -->"
VARIANT_NAMES = (
    "V0_baseline", "V1_parity_proj", "V2_vol_waist_parity",
    "V3_gauss_k48_parity", "V4_gauss_k24_parity", "V5_proj_flat_k32_parity",
    "V6_pf_geom_parity", "V7_jac_parity",
)


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sa, sb = float(a.std()), float(b.std())
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    return float(abs(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)))


def _mean_std(values: Sequence[float]) -> List[float]:
    arr = np.asarray(values, dtype=np.float64)
    return [float(arr.mean()), float(arr.std())]


def _cohen_d(a: Sequence[float], b: Sequence[float]) -> float:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    pooled = math.sqrt(0.5 * (float(aa.var()) + float(bb.var())))
    return abs(float(aa.mean()) - float(bb.mean())) / pooled if pooled > 0.0 else 0.0


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    sa, sb = float(a.std()), float(b.std())
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)) if sa > 0 and sb > 0 else 0.0


def _validate_finite(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            _validate_finite(value, f"{path}/{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            _validate_finite(value, f"{path}/{i}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"non-finite at {path}: {obj}")


def _save_checkpoint(path: Path, obj: Any) -> None:
    _validate_finite(obj)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _frac12_modes(
    D: np.ndarray, niter: int = 16
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(D.shape[0])
    k = max(24, int(round(0.012 * n)))
    _tau, _hp, _hf, _slices, wide, canon = _exp06_geometry(D, 0.50)
    Dc = D[np.ix_(canon, canon)]
    Db = torch.as_tensor(Dc, device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.bool)
    AL = _link_pauli_jordan_chunked(Db)
    _u, s, V = _deterministic_svd_lowrank(AL, k + 24, niter=niter)
    del _u, AL
    S = _spectral_submatrix(V, s, wide, rank=k)
    vals, vecs = _double_centered_top_eigs_batch([S], k=6, dtype=torch.float32)
    del V, s, S, Db
    past = Dc.sum(axis=0, dtype=np.float64)
    future = Dc.sum(axis=1, dtype=np.float64)
    product = np.power(past[wide] * future[wide], 0.25)
    u_rad = 1.0 - product / max(float(product.max()), 1e-12)
    return vals[0], vecs[0], u_rad, canon[wide], past, future


def _stage1_metrics(kind: str, coords: Dict[str, np.ndarray], support: np.ndarray,
                    u_rad: np.ndarray) -> Dict[str, np.ndarray]:
    idx = np.asarray(support, dtype=np.int64)
    if kind == "Nariai":
        eta = np.asarray(coords["eta"], dtype=np.float64)[idx]
        chi = np.asarray(coords["chi"], dtype=np.float64)[idx]
        nx = np.asarray(coords["nx"], dtype=np.float64)[idx]
        ny = np.asarray(coords["ny"], dtype=np.float64)[idx]
        nz = np.asarray(coords["nz"], dtype=np.float64)[idx]
        theta = np.arccos(np.clip(nz, -1.0, 1.0))
        return {
            "eta": eta, "r2_true": chi * chi + theta * theta, "u_rad": u_rad,
            "chi": chi, "quad_axial": 2.0 * chi * chi - theta * theta,
            "quad_transverse": nx * nx - ny * ny,
        }
    u = np.asarray(coords["u"], dtype=np.float64)[idx]
    v = np.asarray(coords["v"], dtype=np.float64)[idx]
    x = np.asarray(coords["x_tilde"], dtype=np.float64)[idx]
    y = np.asarray(coords["y_tilde"], dtype=np.float64)[idx]
    z = np.asarray(coords["z"], dtype=np.float64)[idx]
    return {
        "t": 0.5 * (u + v), "r2_true": x * x + y * y + z * z, "u_rad": u_rad,
        "x": x, "y": y, "z": z,
        "quad_transverse": x * x - y * y,
    }


def stage1_intruder_autopsy() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT_DIR / "_checkpoint_stage1.json"
    if checkpoint.exists():
        return json.loads(checkpoint.read_text(encoding="utf-8"))
    print("\n=== Stage 1: Nariai/pp-wave intruder-mode autopsy ===", flush=True)
    t_stage = time.perf_counter()
    result = {}
    for kind in ("Nariai", "ppWave"):
        records = []
        for j in range(10):
            t_record = time.perf_counter()
            seed = 910000 + (0 if kind == "Nariai" else 10000) + j
            if kind == "Nariai":
                D, coords = sprinkle_nariai_diamond_4d(
                    6000, eta0=1.02, seed=seed, device="cuda"
                )
            else:
                D, coords = sprinkle_ppwave_diamond_4d(
                    6000, omega=1.3, seed=seed, device="cuda"
                )
            vals, vecs, u_rad, support, _past, _future = _frac12_modes(D)
            quantities = _stage1_metrics(kind, coords, support, u_rad)
            matrix = {
                name: [_abs_corr(vecs[:, a], values) for a in range(6)]
                for name, values in quantities.items()
            }
            idx = np.asarray(support, dtype=np.int64)
            if kind == "Nariai":
                nx = np.asarray(coords["nx"], dtype=np.float64)[idx]
                ny = np.asarray(coords["ny"], dtype=np.float64)[idx]
                matrix["S2_dipole_xy"] = [
                    math.hypot(_abs_corr(vecs[:, a], nx), _abs_corr(vecs[:, a], ny))
                    for a in range(6)
                ]
            else:
                xt = np.asarray(coords["x_tilde"], dtype=np.float64)[idx]
                yt = np.asarray(coords["y_tilde"], dtype=np.float64)[idx]
                matrix["transverse_dipole"] = [
                    math.hypot(_abs_corr(vecs[:, a], xt), _abs_corr(vecs[:, a], yt))
                    for a in range(6)
                ]
            records.append({
                "seed": seed, "mu": [float(x) for x in vals],
                "corr_matrix": matrix,
                "timing_sec": float(time.perf_counter() - t_record),
            })
            print(f"  [{kind}] {j+1}/10", flush=True)
        summary = {}
        names = list(records[0]["corr_matrix"].keys())
        for name in names:
            arr = np.array([r["corr_matrix"][name] for r in records])
            summary[name] = {
                "mean": [float(x) for x in arr.mean(axis=0)],
                "std": [float(x) for x in arr.std(axis=0)],
            }
        result[kind] = {"records": records, "summary": summary}
    result["elapsed_sec"] = float(time.perf_counter() - t_stage)
    checkpoint.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def _make_universe(kind: str, seed: int, param: float = 0.0):
    with_coords = True
    if kind == "Mink":
        D, coords = sprinkle_ppwave_diamond_4d(6000, omega=0.0, seed=seed, device="cuda")
    elif kind == "ppWave":
        D, coords = sprinkle_ppwave_diamond_4d(6000, omega=param, seed=seed, device="cuda")
    elif kind == "Nariai":
        D, coords = sprinkle_nariai_diamond_4d(6000, eta0=param, seed=seed, device="cuda")
    else:
        raise ValueError(kind)
    return D, coords


def _extract_A_universe(kind: str, seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    param = 1.02 if kind == "Nariai" else (1.3 if kind == "ppWave" else 0.0)
    D, coords = _make_universe(kind, seed, param)
    geometry_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    out = extract_exp09_ablation_suite(D, svd_niter=16, device="cuda")
    feature_sec = time.perf_counter() - t1
    features = dict(out["features"])
    features["chain_chi2"] = float(int(D.sum()) / math.comb(6000, 2))
    axis = {}
    if kind == "Nariai":
        chi_all = np.asarray(coords["chi"], dtype=np.float64)
        for op in VARIANT_NAMES:
            idx = np.asarray(out["variants"][op]["support_idx"], dtype=np.int64)
            vecs = out["variants"][op]["eigvecs"]
            v3 = _abs_corr(vecs[2], chi_all[idx])
            v4 = _abs_corr(vecs[3], chi_all[idx])
            axis[op] = {"v3_chi": v3, "v4_chi": v4, "v4_over_v3": bool(v4 > v3)}
    return {"kind": kind, "seed": int(seed), "features": features, "axis": axis,
            "timing": {"geometry_sec": float(geometry_sec), "feature_sec": float(feature_sec),
                       "sample_sec": float(geometry_sec + feature_sec)}}


def _threshold_accuracy(records: List[Dict[str, Any]], feature: str) -> Dict[str, float]:
    y = np.array([1 if r["kind"] == "Nariai" else 0 for r in records])
    x = np.array([r["features"][feature] for r in records], dtype=np.float64)
    folds = np.array([int(r["j"]) % 5 for r in records])
    pred = np.zeros_like(y)
    for fold in range(5):
        tr, te = folds != fold, folds == fold
        x0, x1 = float(x[tr & (y == 0)].mean()), float(x[tr & (y == 1)].mean())
        threshold = 0.5 * (x0 + x1)
        direction = 1.0 if x1 > x0 else -1.0
        pred[te] = (direction * (x[te] - threshold) > 0.0).astype(np.int64)
    return {
        "accuracy": float(np.mean(pred == y)),
        "correct": int(np.sum(pred == y)),
        "total": int(y.size),
        "cohen_d": _cohen_d(x[y == 1], x[y == 0]),
    }


def run_subexperiment_A() -> Dict[str, Any]:
    print("\n=== Sub-experiment A: 8-variant n=6000 variance ablation ===", flush=True)
    records: List[Dict[str, Any]] = []
    for kind_idx, kind in enumerate(("Mink", "ppWave", "Nariai")):
        partial = OUT_DIR / f"_checkpoint_A_{kind}.json"
        if partial.exists():
            group = json.loads(partial.read_text(encoding="utf-8"))["records"]
            print(f"  [A] resumed {kind}", flush=True)
        else:
            group = []
            for j in range(16):
                rec = _extract_A_universe(kind, 920000 + 10000 * kind_idx + j)
                rec["j"] = j
                group.append(rec)
                print(f"  [A] {kind} {j+1}/16", flush=True)
            _save_checkpoint(partial, {"records": group})
        records.extend(group)

    stats = {}
    for op in VARIANT_NAMES:
        by_kind = {}
        for kind in ("Mink", "ppWave", "Nariai"):
            group = [r for r in records if r["kind"] == kind]
            by_kind[kind] = {
                "dipole_cv": _mean_std([r["features"][f"{op}_dipole_cv"] for r in group]),
                "split13": _mean_std([r["features"][f"{op}_split13"] for r in group]),
                "petrov_skew": _mean_std([r["features"][f"{op}_petrov_skew"] for r in group]),
                "log_gap_ratio": _mean_std([r["features"][f"{op}_log_gap_ratio"] for r in group]),
            }
        mink = [r["features"][f"{op}_dipole_cv"] for r in records if r["kind"] == "Mink"]
        pp = [r["features"][f"{op}_dipole_cv"] for r in records if r["kind"] == "ppWave"]
        nar = [r["features"][f"{op}_dipole_cv"] for r in records if r["kind"] == "Nariai"]
        nar_group = [r for r in records if r["kind"] == "Nariai"]
        axes = [r["axis"][op] for r in nar_group]
        stats[op] = {
            "by_kind": by_kind,
            "std_pp_over_mink": float(np.std(pp) / max(np.std(mink), 1e-12)),
            "snr_pp_vs_mink": _cohen_d(pp, mink),
            "snr_nariai_vs_mink": _cohen_d(nar, mink),
            "nariai_v3_chi": _mean_std([x["v3_chi"] for x in axes]),
            "nariai_v4_chi": _mean_std([x["v4_chi"] for x in axes]),
            "nariai_cross_rate": float(np.mean([x["v4_over_v3"] for x in axes])),
            "nariai_vs_ppwave_petrov": _threshold_accuracy(
                [r for r in records if r["kind"] in ("ppWave", "Nariai")],
                f"{op}_petrov_skew",
            ),
        }
    snrs = np.array([stats[op]["snr_pp_vs_mink"] for op in VARIANT_NAMES])
    crosses = np.array([stats[op]["nariai_cross_rate"] for op in VARIANT_NAMES])
    snr_norm = (snrs - snrs.min()) / max(float(snrs.max() - snrs.min()), 1e-12)
    cross_norm = (crosses.max() - crosses) / max(float(crosses.max() - crosses.min()), 1e-12)
    scores = snr_norm + cross_norm
    for op, score in zip(VARIANT_NAMES, scores):
        stats[op]["selection_score"] = float(score)
    best_op = VARIANT_NAMES[int(np.argmax(scores))]
    ratio_winner = min(VARIANT_NAMES, key=lambda op: stats[op]["std_pp_over_mink"])
    top_ops = [best_op]
    if ratio_winner in ("V5_proj_flat_k32_parity", "V6_pf_geom_parity", "V7_jac_parity") and ratio_winner != best_op:
        top_ops.append(ratio_winner)
    result = {
        "records": records,
        "variant_stats": stats,
        "BEST_OP": best_op,
        "TOP_OPS": top_ops,
        "variance_ratio_winner": ratio_winner,
        "selection_rule": "maximize normalized SNR(ppWave vs Mink) + normalized (1 - Nariai v4>v3 crossing rate)",
    }
    _save_checkpoint(OUT_DIR / "_checkpoint_A.json", result)
    return result


def _ridge_poly2(Xtr, ytr, Xte, lam=1e-2):
    mu, sd = Xtr.mean(axis=0, keepdims=True), np.maximum(Xtr.std(axis=0, keepdims=True), 1e-12)
    def basis(X):
        Z = (X - mu) / sd
        return np.column_stack([np.ones(len(Z)), Z[:, 0], Z[:, 1], Z[:, 0]**2, Z[:, 0]*Z[:, 1], Z[:, 1]**2])
    B = basis(Xtr); reg = lam * np.eye(B.shape[1]); reg[0, 0] = 0.0
    coef = np.linalg.solve(B.T @ B + reg, B.T @ ytr)
    return basis(Xte) @ coef


def _ridge_poly1(xtr, ytr, xte, lam=1e-2):
    mu, sd = float(xtr.mean()), max(float(xtr.std()), 1e-12)
    ztr, zte = (xtr - mu) / sd, (xte - mu) / sd
    B = np.column_stack([np.ones(ztr.size), ztr, ztr**2])
    Bt = np.column_stack([np.ones(zte.size), zte, zte**2])
    reg = lam * np.eye(3); reg[0, 0] = 0.0
    coef = np.linalg.solve(B.T @ B + reg, B.T @ ytr)
    return Bt @ coef


def _prediction_metrics(y, pred):
    sst = np.maximum(np.sum((y - y.mean(axis=0, keepdims=True))**2, axis=0), 1e-12)
    r2 = 1.0 - np.sum((y - pred)**2, axis=0) / sst
    rmse = np.sqrt(np.mean((y - pred)**2, axis=0))
    return {
        "alpha_r2": float(r2[0]), "omega_r2": float(r2[1]),
        "alpha_rmse": float(rmse[0]), "omega_rmse": float(rmse[1]),
        "cross_alpha_pred_omega": _safe_corr(pred[:, 0], y[:, 1]),
        "cross_omega_pred_alpha": _safe_corr(pred[:, 1], y[:, 0]),
    }


def _decode_operator(records: List[Dict[str, Any]], op: str) -> Dict[str, Any]:
    feature = f"{op}_dipole_cv"
    R = np.array([r["features"]["chain_chi2"] for r in records])
    W = np.array([r["features"][feature] for r in records])
    Y = np.array([[r["alpha"], r["omega"] ] for r in records], dtype=np.float64)
    folds = np.array([int(r["j"]) % 5 for r in records])
    coupled_raw, coupled_perp = np.zeros_like(Y), np.zeros_like(Y)
    orth_raw, orth_perp = np.zeros_like(Y), np.zeros_like(Y)
    w_perp_oof = np.zeros_like(W)
    for fold in range(5):
        train = np.flatnonzero(folds != fold); test = np.flatnonzero(folds == fold)
        flat = train[np.array([records[i]["omega"] == 0.0 for i in train])]
        slope, intercept = np.polyfit(R[flat], W[flat], 1)
        Wp = W - (slope * R + intercept); w_perp_oof[test] = Wp[test]
        coupled_raw[test] = _ridge_poly2(np.column_stack([R[train], W[train]]), Y[train], np.column_stack([R[test], W[test]]))
        coupled_perp[test] = _ridge_poly2(np.column_stack([R[train], Wp[train]]), Y[train], np.column_stack([R[test], Wp[test]]))
        ah = _ridge_poly1(R[train], Y[train, 0], R[test])
        orth_raw[test, 0] = ah; orth_perp[test, 0] = ah
        orth_raw[test, 1] = _ridge_poly1(W[train], Y[train, 1], W[test])
        orth_perp[test, 1] = _ridge_poly1(Wp[train], Y[train, 1], Wp[test])
    return {
        "feature": feature, "coupled_raw": _prediction_metrics(Y, coupled_raw),
        "coupled_W_perp": _prediction_metrics(Y, coupled_perp),
        "orthogonal_raw": _prediction_metrics(Y, orth_raw),
        "orthogonal_W_perp": _prediction_metrics(Y, orth_perp),
        "W_perp_oof": w_perp_oof.tolist(),
    }


def _extract_B_record(alpha: float, omega: float, seed: int, ops: Sequence[str]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    D, _ = sprinkle_conformal_ds_ppwave_4d(6000, alpha=alpha, omega_W=omega, seed=seed, device="cuda")
    geometry_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    out = extract_exp09_ablation_suite(
        D, svd_niter=16, device="cuda", selected_variants=list(ops)
    )
    torch.cuda.synchronize()
    feature_sec = time.perf_counter() - t1
    features = dict(out["features"])
    features["chain_chi2"] = float(int(D.sum()) / math.comb(6000, 2))
    return {"alpha": float(alpha), "omega": float(omega), "seed": int(seed), "features": features,
            "timing": {"geometry_sec": float(geometry_sec), "feature_sec": float(feature_sec),
                       "sample_sec": float(geometry_sec + feature_sec)}}


def run_subexperiment_B(top_ops: Sequence[str]) -> Dict[str, Any]:
    print(f"\n=== Sub-experiment B: conformal 3x3 with {list(top_ops)} ===", flush=True)
    records: List[Dict[str, Any]] = []
    for ai, alpha in enumerate((0.0, 0.35, 0.55)):
        for wi, omega in enumerate((0.0, 1.0, 1.3)):
            partial = OUT_DIR / f"_checkpoint_B_{alpha:.2f}_{omega:.1f}.json"
            if partial.exists():
                group = json.loads(partial.read_text(encoding="utf-8"))["records"]
                print(f"  [B] resumed alpha={alpha:.2f} Omega={omega:.1f}", flush=True)
            else:
                group = []
                for j in range(12):
                    rec = _extract_B_record(
                        alpha, omega, 930000 + 10000 * ai + 1000 * wi + j, top_ops
                    )
                    rec["j"] = j
                    group.append(rec)
                _save_checkpoint(partial, {"records": group})
                print(f"  [B] alpha={alpha:.2f} Omega={omega:.1f}: 12 done", flush=True)
            records.extend(group)
    decoders = {op: _decode_operator(records, op) for op in top_ops}
    for op in top_ops:
        for i, rec in enumerate(records):
            rec[f"W_perp_oof_{op}"] = decoders[op]["W_perp_oof"][i]
    cell_stats = {}
    for alpha in (0.0, 0.35, 0.55):
        for omega in (0.0, 1.0, 1.3):
            group = [r for r in records if r["alpha"] == alpha and r["omega"] == omega]
            cell_stats[f"{alpha:.2f}_{omega:.1f}"] = {
                "chain_chi2": _mean_std([r["features"]["chain_chi2"] for r in group]),
            }
            for op in top_ops:
                cell_stats[f"{alpha:.2f}_{omega:.1f}"][op] = _mean_std([
                    r["features"][f"{op}_dipole_cv"] for r in group
                ])
    result = {"records": records, "decoders": decoders, "cell_stats": cell_stats,
              "TOP_OPS": list(top_ops)}
    _save_checkpoint(OUT_DIR / "_checkpoint_B.json", result)
    return result


def _extract_C_record(kind: str, seed: int, best_op: str, omega: float = 0.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if kind == "Mink":
        D, coords = sprinkle_ppwave_diamond_4d(10000, omega=0.0, seed=seed, device="cuda")
    elif kind == "KasnerD":
        D, coords = sprinkle_kasner_typeD_4d(10000, rho=0.04, seed=seed, device="cuda")
    elif kind == "ppWave_matched":
        D, coords = sprinkle_ppwave_diamond_4d(10000, omega=omega, seed=seed, device="cuda")
    elif kind == "Nariai":
        D, coords = sprinkle_nariai_diamond_4d(10000, eta0=1.02, seed=seed, device="cuda")
    else:
        raise ValueError(kind)
    geometry_sec = time.perf_counter() - t0
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    out = extract_exp09_ablation_suite(
        D, svd_niter=16, device="cuda", selected_variants=[best_op]
    )
    torch.cuda.synchronize()
    feature_sec = time.perf_counter() - t1
    variant = out["variants"][best_op]
    features = {"chain_chi2": float(int(D.sum()) / math.comb(10000, 2))}
    features.update({f"{best_op}_{k}": float(v) for k, v in variant["features"].items()})
    axis_corr = None
    if kind in ("KasnerD", "Nariai"):
        axis_name = "x" if kind == "KasnerD" else "chi"
        idx = np.asarray(variant["support_idx"], dtype=np.int64)
        axis = np.asarray(coords[axis_name], dtype=np.float64)[idx]
        axis_corr = [_abs_corr(variant["eigvecs"][i], axis) for i in range(4)]
    return {
        "kind": kind, "seed": int(seed), "omega": float(omega),
        "features": features, "mu": list(variant["mu"][:3]), "axis_corr": axis_corr,
        "timing": {"geometry_sec": float(geometry_sec), "feature_sec": float(feature_sec),
                   "sample_sec": float(geometry_sec + feature_sec)},
    }


def _kasner_gl_error_004() -> float:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dirs = _kasner_type_d_directions()
    rho, t = 0.04, 0.83
    got = _kasner_support_torch(np.array([t]), rho, dirs, "D", dev)[0]
    a, b = rho ** (1.0 / 3.0), t ** (1.0 / 3.0)
    errors = []
    for i, phi in enumerate(dirs):
        ref = quad(
            lambda w: 3.0 * math.sqrt(math.cos(phi) ** 2 * w**6 + math.sin(phi) ** 2),
            a, b, epsabs=1e-14, epsrel=1e-14, limit=200,
        )[0]
        errors.append(abs(float(got[i].item()) - ref))
    return float(max(errors))


def _calibrate_matched_omega(best_op: str) -> Dict[str, Any]:
    path = OUT_DIR / "_checkpoint_C_calibration.json"
    if path.exists():
        print("  [C] resumed calibration", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    print("  [C] Kasner rho=.04 pregate and matched-amplitude calibration", flush=True)
    feature = f"{best_op}_dipole_cv"
    gl_error = _kasner_gl_error_004()
    if gl_error >= 1.0e-10:
        raise AssertionError(f"Kasner rho=.04 GL error={gl_error}")
    Dcheck, _ = sprinkle_kasner_typeD_4d(500, rho=0.04, seed=940099, device="cuda")
    violations = int(transitivity_violations(Dcheck, device="cuda"))
    if violations != 0:
        raise AssertionError(f"Kasner rho=.04 transitivity violations={violations}")

    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    audit_record = _extract_C_record("KasnerD", 940000, best_op)
    audit_peak = torch.cuda.max_memory_allocated() / 1e9
    if audit_peak >= 6.0:
        raise AssertionError(f"n=10000 C memory gate failed: {audit_peak} GB")

    kasner_records = [audit_record]
    for seed in range(940001, 940005):
        kasner_records.append(_extract_C_record("KasnerD", seed, best_op))
    target_mean = float(np.mean([r["features"][feature] for r in kasner_records]))

    anchors = {}
    for oi, omega in enumerate((0.85, 1.25)):
        recs = [_extract_C_record("ppWave_matched", 941000 + 10000 * oi + j, best_op, omega)
                for j in range(5)]
        anchors[f"{omega:.2f}"] = {
            "omega": omega,
            "mean": float(np.mean([r["features"][feature] for r in recs])),
            "records": recs,
        }
    ylo, yhi = anchors["0.85"]["mean"], anchors["1.25"]["mean"]
    slope = (yhi - ylo) / 0.40
    omega_match = 0.85 + (target_mean - ylo) / slope if abs(slope) > 1e-12 else 1.0
    omega_match = float(np.clip(round(omega_match, 3), 0.85, 1.25))

    trials = []
    for trial in range(3):
        recs = [_extract_C_record(
            "ppWave_matched", 942000 + 10000 * trial + j, best_op, omega_match
        ) for j in range(5)]
        mean_val = float(np.mean([r["features"][feature] for r in recs]))
        relative = abs(mean_val - target_mean) / max(abs(target_mean), 1e-12)
        trials.append({"omega": omega_match, "mean": mean_val, "relative_difference": relative,
                       "records": recs})
        if relative <= 0.05 or trial == 2:
            break
        # Secant update from the nearest anchor and this trial.
        if abs(omega_match - 0.85) <= abs(omega_match - 1.25):
            x0, y0 = 0.85, ylo
        else:
            x0, y0 = 1.25, yhi
        if abs(mean_val - y0) > 1e-12:
            new_omega = x0 + (target_mean - y0) * (omega_match - x0) / (mean_val - y0)
            omega_match = float(np.clip(round(new_omega, 3), 0.85, 1.25))

    result = {
        "gl_max_error": gl_error, "transitivity_violations": violations,
        "audit_record": audit_record, "audit_peak_gpu_memory_gb": float(audit_peak),
        "target_mean": target_mean,
        "kasner_records": kasner_records,
        "anchors": anchors, "trials": trials,
        "omega_match": float(trials[-1]["omega"]),
        "matched_mean": float(trials[-1]["mean"]),
        "relative_difference": float(trials[-1]["relative_difference"]),
    }
    _save_checkpoint(path, result)
    print(f"  [C] omega_match={result['omega_match']:.3f}, rel_diff={result['relative_difference']:.3f}", flush=True)
    return result


def _pair_classification(records: List[Dict[str, Any]], feature: str,
                         positive_kind: str, negative_kind: str) -> Dict[str, Any]:
    group = [r for r in records if r["kind"] in (positive_kind, negative_kind)]
    y = np.array([1 if r["kind"] == positive_kind else 0 for r in group])
    x = np.array([r["features"][feature] for r in group], dtype=np.float64)
    folds = np.array([int(r["j"]) % 5 for r in group])
    pred = np.zeros_like(y)
    for fold in range(5):
        tr, te = folds != fold, folds == fold
        x0, x1 = float(x[tr & (y == 0)].mean()), float(x[tr & (y == 1)].mean())
        threshold = 0.5 * (x0 + x1); direction = 1.0 if x1 > x0 else -1.0
        pred[te] = (direction * (x[te] - threshold) > 0.0).astype(np.int64)
    return {
        "accuracy": float(np.mean(pred == y)), "correct": int(np.sum(pred == y)),
        "total": int(y.size), "cohen_d": _cohen_d(x[y == 1], x[y == 0]),
        "welch_p": float(ttest_ind(x[y == 1], x[y == 0], equal_var=False).pvalue),
    }


def _four_class_cv(records: List[Dict[str, Any]], best_op: str) -> Dict[str, Any]:
    classes = ("Mink", "KasnerD", "ppWave_matched", "Nariai")
    labels = [r["kind"] for r in records]
    X = np.array([[
        r["features"]["chain_chi2"], r["features"][f"{best_op}_dipole_cv"],
        r["features"][f"{best_op}_petrov_skew"],
    ] for r in records])
    folds = np.array([int(r["j"]) % 5 for r in records])
    pred = [""] * len(records)
    for fold in range(5):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        mu, sd = X[train].mean(0), np.maximum(X[train].std(0), 1e-12)
        Ztr, Zte = (X[train] - mu) / sd, (X[test] - mu) / sd
        for row, pos in zip(Zte, test):
            dist = np.sum((Ztr - row) ** 2, axis=1)
            nearest = train[np.argsort(dist)[:7]]
            votes = {c: 0 for c in classes}
            for ni in nearest: votes[labels[ni]] += 1
            best = max(votes.values()); tied = [c for c, n in votes.items() if n == best]
            pred[pos] = labels[nearest[0]] if len(tied) > 1 else tied[0]
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((4, 4), dtype=np.int64)
    for t, p in zip(labels, pred): cm[idx[t], idx[p]] += 1
    return {"classes": list(classes), "accuracy": float(np.trace(cm) / cm.sum()),
            "correct": int(np.trace(cm)), "total": int(cm.sum()), "confusion_matrix": cm.tolist()}


def run_subexperiment_C(best_op: str) -> Dict[str, Any]:
    print(f"\n=== Sub-experiment C: n=10000 matched vacuum Petrov with {best_op} ===", flush=True)
    calibration = _calibrate_matched_omega(best_op)
    omega_match = calibration["omega_match"]
    records: List[Dict[str, Any]] = []
    specs = (("Mink", 0.0), ("KasnerD", 0.04), ("ppWave_matched", omega_match), ("Nariai", 1.02))
    for gi, (kind, param) in enumerate(specs):
        partial = OUT_DIR / f"_checkpoint_C_{kind}.json"
        if partial.exists():
            group = json.loads(partial.read_text(encoding="utf-8"))["records"]
            print(f"  [C] resumed {kind}", flush=True)
        else:
            group = []
            for j in range(14):
                rec = _extract_C_record(kind, 950000 + 10000 * gi + j, best_op, param)
                rec["j"] = j
                group.append(rec)
            _save_checkpoint(partial, {"records": group})
            print(f"  [C] {kind}: 14 done", flush=True)
        records.extend(group)
    feature = f"{best_op}_dipole_cv"
    group_stats = {}
    for kind, _param in specs:
        g = [r for r in records if r["kind"] == kind]
        ratios = np.array([np.asarray(r["mu"]) / max(float(np.mean(r["mu"])), 1e-12) for r in g])
        entry = {
            "chain_chi2": _mean_std([r["features"]["chain_chi2"] for r in g]),
            "dipole_cv": _mean_std([r["features"][feature] for r in g]),
            "petrov_skew": _mean_std([r["features"][f"{best_op}_petrov_skew"] for r in g]),
            "log_gap_ratio": _mean_std([r["features"][f"{best_op}_log_gap_ratio"] for r in g]),
            "mu_ratio_mean": [float(x) for x in ratios.mean(0)],
        }
        if kind in ("KasnerD", "Nariai"):
            entry["v3_axis"] = _mean_std([r["axis_corr"][2] for r in g])
            entry["v4_axis"] = _mean_std([r["axis_corr"][3] for r in g])
            entry["v4_over_v3_rate"] = float(np.mean([r["axis_corr"][3] > r["axis_corr"][2] for r in g]))
        group_stats[kind] = entry
    matched = _pair_classification(
        records, f"{best_op}_petrov_skew", "KasnerD", "ppWave_matched"
    )
    four = _four_class_cv(records, best_op)
    result = {
        "n": 10000, "omega_match": omega_match, "BEST_OP": best_op,
        "calibration": calibration, "records": records, "group_stats": group_stats,
        "matched_typeN_vs_typeD": matched, "four_class": four,
        "amplitude_match": {
            "target_mean": calibration["target_mean"],
            "matched_mean": group_stats["ppWave_matched"]["dipole_cv"][0],
            "kasner_mean": group_stats["KasnerD"]["dipole_cv"][0],
            "relative_difference": abs(
                group_stats["ppWave_matched"]["dipole_cv"][0]
                - group_stats["KasnerD"]["dipole_cv"][0]
            ) / max(abs(group_stats["KasnerD"]["dipole_cv"][0]), 1e-12),
        },
    }
    _save_checkpoint(OUT_DIR / "_checkpoint_C.json", result)
    return result


def plot_results(summary: Dict[str, Any], path: Path) -> None:
    stage1 = summary["stage1_intruder_autopsy"]
    A, B, C = (
        summary["subexperiment_A"], summary["subexperiment_B"],
        summary["subexperiment_C"],
    )
    fig, axes = plt.subplots(2, 2, figsize=(20.0, 14.5), dpi=300)

    # Panel 1: Nariai intruder-mode correlations plus V0/V1 crossing rates.
    ax = axes[0, 0]
    rows = ("eta", "r2_true", "u_rad", "chi", "S2_dipole_xy", "quad_axial", "quad_transverse")
    labels = ("eta", "true r2", "combo u_rad", "chi", "S2 dipole", "2chi2-theta2", "nx2-ny2")
    matrix = np.array([stage1["Nariai"]["summary"][row]["mean"] for row in rows])
    im = ax.imshow(matrix, aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(6)); ax.set_xticklabels([f"v{i}" for i in range(1, 7)])
    ax.set_yticks(np.arange(len(rows))); ax.set_yticklabels(labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if matrix[i, j] < 0.55 else "black")
    ax.set_title("1. Nariai intruder-mode autopsy: abs(corr) on v1..v6", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ins = ax.inset_axes([0.63, 0.04, 0.34, 0.22])
    cross = [A["variant_stats"][op]["nariai_cross_rate"] for op in ("V0_baseline", "V1_parity_proj")]
    ins.bar([0, 1], cross, color=["#777777", "#d95f02"])
    ins.set_xticks([0, 1]); ins.set_xticklabels(["V0", "V1"], fontsize=7)
    ins.set_ylim(0, 1); ins.set_title("v4>v3", fontsize=7)
    ins.tick_params(labelsize=6)

    # Panel 2: variance ratio and SNR ablation.
    ax = axes[0, 1]
    names = list(VARIANT_NAMES)
    ratios = [A["variant_stats"][op]["std_pp_over_mink"] for op in names]
    snr_pp = [A["variant_stats"][op]["snr_pp_vs_mink"] for op in names]
    snr_nar = [A["variant_stats"][op]["snr_nariai_vs_mink"] for op in names]
    x = np.arange(len(names))
    bars = ax.bar(x, ratios, color=["#d95f02" if op == A["BEST_OP"] else "#9ecae1" for op in names])
    ax.set_ylabel("std(ppWave)/std(Mink)")
    ax.set_xticks(x); ax.set_xticklabels([op.split("_")[0] for op in names])
    ax.grid(True, axis="y", alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(x, snr_pp, "o-", color="#1b9e77", label="SNR ppWave/Mink")
    ax2.plot(x, snr_nar, "s--", color="#7570b3", label="SNR Nariai/Mink")
    ax2.set_ylabel("SNR vs Mink")
    ax2.legend(fontsize=7, loc="upper right")
    ax.set_title(f"2. V0..V7 variance/SNR ablation; BEST={A['BEST_OP']}", fontsize=10)

    # Panel 3: conformal grid for champion operator.
    ax = axes[1, 0]
    op = A["BEST_OP"]
    color_map = {0.0: "#1b9e77", 0.35: "#d95f02", 0.55: "#7570b3"}
    marker_map = {0.0: "o", 1.0: "s", 1.3: "^"}
    for alpha in (0.0, 0.35, 0.55):
        for omega in (0.0, 1.0, 1.3):
            group = [r for r in B["records"] if r["alpha"] == alpha and r["omega"] == omega]
            xx = np.array([r["features"]["chain_chi2"] for r in group])
            yy = np.array([r[f"W_perp_oof_{op}"] for r in group])
            ax.scatter(xx, yy, s=24, alpha=0.5, color=color_map[alpha], marker=marker_map[omega])
            ax.errorbar(xx.mean(), yy.mean(), xerr=xx.std(), yerr=yy.std(), fmt=marker_map[omega],
                        color=color_map[alpha], ms=8, mec="black", capsize=3)
            ax.annotate(f"({alpha:.2f},{omega:.1f})", (xx.mean(), yy.mean()),
                        xytext=(4, 4), textcoords="offset points", fontsize=6)
    dec = B["decoders"][op]
    ax.set_xlabel("chain_chi2 (Ricci axis)")
    ax.set_ylabel(f"W_perp from {op} (Weyl axis)")
    ax.set_title(
        "3. n=6000 conformal orthogonal inverse\n"
        f"orth raw Omega R2={dec['orthogonal_raw']['omega_r2']:.3f}; "
        f"W_perp Omega R2={dec['orthogonal_W_perp']['omega_r2']:.3f}", fontsize=9.5,
    )
    ax.grid(True, alpha=0.25)

    # Panel 4: matched-amplitude vacuum Type N vs Type D phase diagram.
    ax = axes[1, 1]
    style = {
        "Mink": ("#777777", "v"), "KasnerD": ("#9467bd", "D"),
        "ppWave_matched": ("#d62728", "^"), "Nariai": ("#54278f", "*"),
    }
    for kind, (color, marker) in style.items():
        group = [r for r in C["records"] if r["kind"] == kind]
        xx = np.array([r["features"][f"{op}_dipole_cv"] for r in group])
        yy = np.array([r["features"][f"{op}_petrov_skew"] for r in group])
        ax.scatter(xx, yy, s=42, color=color, marker=marker, alpha=0.7, label=kind)
        ax.errorbar(xx.mean(), yy.mean(), xerr=xx.std(), yerr=yy.std(), fmt=marker,
                    color=color, ms=9, mec="black", capsize=3)
    ax.axhline(0.0, color="black", lw=0.8, ls="--", alpha=0.5)
    ax.set_xlabel(f"{op} dipole_cv (matched Weyl amplitude)")
    ax.set_ylabel("petrov_skew")
    match = C["matched_typeN_vs_typeD"]
    amp = C["amplitude_match"]
    ax.set_title(
        "4. n=10000 matched vacuum Petrov phase diagram\n"
        f"Omega_match={C['omega_match']:.3f}; rel amp diff={amp['relative_difference']:.3f}; "
        f"N/D accuracy={100*match['accuracy']:.1f}%", fontsize=9.5,
    )
    ax.grid(True, alpha=0.25); ax.legend(fontsize=7)
    fig.suptitle("Exp 09 — intruder-mode autopsy, parity projection, variance ablation, and vacuum Petrov proof",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.98])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def update_research_log(summary: Dict[str, Any], elapsed: float, peak_gb: float) -> None:
    text = LOG_PATH.read_text(encoding="utf-8") if LOG_PATH.exists() else "# CausetKernel — Research Log\n"
    if LOG_MARKER in text:
        text = text.split(LOG_MARKER)[0].rstrip() + "\n\n"
    A, B, C = summary["subexperiment_A"], summary["subexperiment_B"], summary["subexperiment_C"]
    best = A["BEST_OP"]
    match = C["matched_typeN_vs_typeD"]
    lines = [
        LOG_MARKER,
        "### Exp 09 — 闯入模尸检、宇称投影、方差消融与最近幅值真空彼得罗夫检验",
        "",
        f"- 完整战报：`reports/exp09_report.md`；原始数据：`results/exp09_variance_and_parity_projection/summary.json`。",
        f"- BEST_OP：`{best}`；Nariai 能级交叉率={A['variant_stats'][best]['nariai_cross_rate']*100:.2f}%，"
        f"SNR(ppWave/Mink)={A['variant_stats'][best]['snr_pp_vs_mink']:.3f}。",
        f"- n=6000 共形正交 W_perp Omega R²={B['decoders'][best]['orthogonal_W_perp']['omega_r2']:.3f}。",
        f"- n=10000 Omega={C['omega_match']:.3f}；幅值相对差={C['amplitude_match']['relative_difference']*100:.2f}%"
        "（严格同幅值未达标）；vacuum Type N/D 盲测准确率="
        f"{match['accuracy']*100:.2f}%，Cohen d={match['cohen_d']:.3f}，Welch p={match['welch_p']:.4g}。",
        f"- 总耗时={elapsed:.1f} s；显存峰值={peak_gb:.3f} GB。",
        "",
    ]
    LOG_PATH.write_text(text.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8")


def _load_or_run(path: Path, runner):
    if path.exists():
        print(f"resuming checkpoint: {path.name}", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    result = runner()
    _save_checkpoint(path, result)
    return result


def run_permutation_audit() -> Dict[str, float]:
    D, _ = sprinkle_ppwave_diamond_4d(500, omega=1.3, seed=990001, device="cuda")
    base = extract_exp09_ablation_suite(D, svd_niter=16, device="cuda")
    perm = np.random.default_rng(990002).permutation(500)
    shuffled = extract_exp09_ablation_suite(
        D[np.ix_(perm, perm)], svd_niter=16, device="cuda"
    )
    errors = {
        key: abs(base["features"][key] - shuffled["features"][key])
        for key in base["features"]
    }
    worst = max(errors, key=errors.get)
    value = float(errors[worst])
    if value >= 1.0e-5:
        raise AssertionError(f"permutation audit failed: {worst}={value}")
    return {"n": 500, "feature_count": len(errors), "max_abs_error": value,
            "worst_feature": worst, "pass": True}


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"device: {device_name} | torch {torch.__version__} | cuda {torch.version.cuda}")
    print("Exp 09: intruder autopsy, parity projection, variance ablation, matched vacuum Petrov")

    stage1 = stage1_intruder_autopsy()
    A = _load_or_run(OUT_DIR / "_checkpoint_A.json", run_subexperiment_A)
    B = _load_or_run(OUT_DIR / "_checkpoint_B.json", lambda: run_subexperiment_B(A["TOP_OPS"]))
    C = _load_or_run(OUT_DIR / "_checkpoint_C.json", lambda: run_subexperiment_C(A["BEST_OP"]))
    permutation = run_permutation_audit()
    elapsed = (
        float(stage1.get("elapsed_sec", 0.0))
        + sum(float(r.get("timing", {}).get("sample_sec", 0.0)) for r in A["records"])
        + sum(float(r.get("timing", {}).get("sample_sec", 0.0)) for r in B["records"])
        + sum(float(r["timing"]["sample_sec"]) for r in C["calibration"]["kasner_records"])
        + sum(float(r["timing"]["sample_sec"])
              for a in C["calibration"]["anchors"].values() for r in a["records"])
        + sum(float(r["timing"]["sample_sec"])
              for trial in C["calibration"]["trials"] for r in trial["records"])
        + sum(float(r["timing"]["sample_sec"]) for r in C["records"])
    )
    peak = max(float(C["calibration"]["audit_peak_gpu_memory_gb"]),
               float(torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0)
    summary = {
        "experiment": "exp09_variance_and_parity_projection",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": device_name, "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "elapsed_sec": float(elapsed), "peak_gpu_memory_gb": float(peak),
        "audit": {"permutation": permutation},
        "stage1_intruder_autopsy": stage1,
        "subexperiment_A": A, "subexperiment_B": B, "subexperiment_C": C,
        "configs": {"n_ablation": 6000, "samples_per_class_A": 16,
                    "conformal_per_cell": 12, "n_matched": 10000, "samples_per_class_C": 14},
    }
    _validate_finite(summary)
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    figure_path = OUT_DIR / "exp09_parity_and_vacuum_petrov.png"
    plot_results(summary, figure_path)
    update_research_log(summary, elapsed, peak)
    from scripts.generate_reports import render_exp09
    report_path = ROOT / "reports" / "exp09_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_exp09(summary), encoding="utf-8")
    for checkpoint in OUT_DIR.glob("_checkpoint_*.json"):
        checkpoint.unlink()
    print(f"saved: {summary_path}\nsaved: {figure_path}\nsaved: {report_path}")
    print(f"elapsed: {elapsed:.1f} s | peak GPU memory: {peak:.3f} GB")


if __name__ == "__main__":
    main()


