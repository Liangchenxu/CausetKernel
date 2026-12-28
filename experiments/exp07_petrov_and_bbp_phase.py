"""Exp 07 — discrete Petrov Type O/N/D, BBP scaling to n=10000, and conformal revisit.

All feature extractors read only a boolean causal matrix ``D``.  Coordinates are
used exclusively after feature extraction for polarization/radial-axis audits.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import linregress, ttest_ind

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.curved_sprinkling import (
    sprinkle_desitter_diamond_4d,
    sprinkle_nariai_diamond_4d,
)
from src.ppwave_sprinkling import (
    sprinkle_conformal_ds_ppwave_4d,
    sprinkle_ppwave_diamond_4d,
)
from src.weyl_probes import extract_exp07_petrov_features

OUT_DIR = ROOT / "results" / "exp07_petrov_and_bbp_phase"
LOG_PATH = ROOT / "RESEARCH_LOG.md"
LOG_MARKER = "<!-- EXP07_RESULTS -->"

SCALES = ((2000, 16), (4000, 16), (6000, 12), (8000, 10), (10000, 8))
OMEGAS = (0.0, 1.0, 1.3)
BBP_FEATURES = (
    "dipole_cv",
    "split13",
    "quad_var",
    "causal_shear_inertia_ratio13",
)
ALPHAS = (0.0, 0.35, 0.55)
MIX_OMEGAS = (0.0, 1.0, 1.3)


def _mean_std(values: Sequence[float]) -> List[float]:
    arr = np.asarray(values, dtype=np.float64)
    return [float(arr.mean()), float(arr.std())]


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sa, sb = float(a.std()), float(b.std())
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    return float(abs(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sa, sb = float(a.std()), float(b.std())
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def cohen_d(a: Sequence[float], b: Sequence[float]) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    pooled = math.sqrt(0.5 * (float(aa.var()) + float(bb.var())))
    if pooled <= 0.0:
        return 0.0
    return abs(float(aa.mean()) - float(bb.mean())) / pooled


def _fmt_stats(mean: float, std: float) -> str:
    return f"{mean:.4g}+/-{std:.3g}"


def _fmt_table(header: Sequence[Any], rows: Sequence[Sequence[Any]]) -> str:
    widths = [max(len(str(h)), *(len(str(r[j])) for r in rows)) for j, h in enumerate(header)]
    lines = [
        " | ".join(str(h).ljust(w) for h, w in zip(header, widths)),
        "-+-".join("-" * w for w in widths),
    ]
    lines += [" | ".join(str(c).ljust(w) for c, w in zip(row, widths)) for row in rows]
    return "\n".join(lines)


def _md_table(header: Sequence[Any], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _validate_finite(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            _validate_finite(value, f"{path}/{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            _validate_finite(value, f"{path}/{i}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"non-finite value at {path}: {obj}")


def _save_checkpoint(path: Path, obj: Any) -> None:
    _validate_finite(obj)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _log_power_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if np.any(xa <= 0.0) or np.any(ya <= 0.0):
        return {"prefactor": 0.0, "exponent": 0.0, "r2": 0.0}
    fit = linregress(np.log(xa), np.log(ya))
    return {
        "prefactor": float(math.exp(fit.intercept)),
        "exponent": float(fit.slope),
        "r2": float(fit.rvalue**2),
    }


def _polarization(deep: Dict[str, Any], coords: Dict[str, np.ndarray]) -> Dict[str, float]:
    idx = np.asarray(deep["waist_idx"], dtype=np.int64)
    v1, v2, v3 = deep["eigvecs"]
    out: Dict[str, float] = {}
    for axis in ("x_tilde", "y_tilde", "z", "x_lab", "y_lab"):
        if axis not in coords:
            continue
        values = np.asarray(coords[axis], dtype=np.float64)[idx]
        out[f"v1_{axis}"] = _abs_corr(v1, values)
        out[f"v2_{axis}"] = _abs_corr(v2, values)
        out[f"v3_{axis}"] = _abs_corr(v3, values)
    return out


def _extract_ppwave(n: int, omega: float, theta: float, seed: int, device: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    D, coords = sprinkle_ppwave_diamond_4d(
        n, omega=omega, seed=seed, device=device, theta=theta
    )
    geometry_sec = time.perf_counter() - t0
    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    deep = extract_exp07_petrov_features(D, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    feature_sec = time.perf_counter() - t1
    features = dict(deep["features"])
    features["chain_chi2"] = float(int(D.sum()) / math.comb(n, 2))
    pol = _polarization(deep, coords)
    return {
        "features": features,
        "pol": pol,
        "mu": [float(x) for x in deep["mu"]],
        "causal_shear_mu": [float(x) for x in deep["causal_shear_mu"]],
        "timing": {
            "geometry_sec": float(geometry_sec),
            "feature_sec": float(feature_sec),
            "sample_sec": float(geometry_sec + feature_sec),
        },
    }


def _analyze_BBP(records: List[Dict[str, Any]], timing: List[Dict[str, Any]]) -> Dict[str, Any]:
    ns = [x["n"] for x in timing]
    metrics: Dict[str, Any] = {}
    for feature in BBP_FEATURES:
        by_n: Dict[str, Any] = {}
        snr_curve = []
        flat_curve = []
        delta_curve = []
        for n in ns:
            flat = np.array([
                r["features"][feature] for r in records
                if r["n"] == n and r["omega"] == 0.0
            ], dtype=np.float64)
            wave13 = np.array([
                r["features"][feature] for r in records
                if r["n"] == n and r["omega"] == 1.3
            ], dtype=np.float64)
            wave10 = np.array([
                r["features"][feature] for r in records
                if r["n"] == n and r["omega"] == 1.0
            ], dtype=np.float64)
            flat_mean = float(flat.mean())
            obs_mean = float(wave13.mean())
            delta = math.sqrt(max(0.0, obs_mean * obs_mean - flat_mean * flat_mean))
            snr13 = cohen_d(wave13, flat)
            snr10 = cohen_d(wave10, flat)
            by_n[str(n)] = {
                "mu_flat": flat_mean,
                "mu_flat_std": float(flat.std()),
                "mu_obs_omega1.3": obs_mean,
                "mu_obs_omega1.3_std": float(wave13.std()),
                "delta_unbiased": float(delta),
                "snr_omega1.3": float(snr13),
                "snr_omega1.0": float(snr10),
            }
            snr_curve.append(0.5 * (snr13 + snr10))
            flat_curve.append(flat_mean)
            delta_curve.append(delta)
        flat_fit = _log_power_fit(ns, [abs(x) for x in flat_curve])
        snr_fit = _log_power_fit(ns, snr_curve)
        delta_fit = _log_power_fit(ns, delta_curve)
        metrics[feature] = {
            "by_n": by_n,
            "flat_fit_c_n_minus_gamma": {
                "c": flat_fit["prefactor"],
                "gamma": -flat_fit["exponent"],
                "r2": flat_fit["r2"],
            },
            "snr_fit": {
                "beta": snr_fit["exponent"],
                "r2": snr_fit["r2"],
            },
            "unbiased_signal_fit": {
                "slope": delta_fit["exponent"],
                "r2": delta_fit["r2"],
            },
        }
    pol_curve = []
    for n in ns:
        wave = [r for r in records if r["n"] == n and r["omega"] == 1.3]
        pol_curve.append({
            "n": int(n),
            "v1_y_tilde": _mean_std([r["pol"]["v1_y_tilde"] for r in wave]),
            "v2_z": _mean_std([r["pol"]["v2_z"] for r in wave]),
            "v3_x_tilde": _mean_std([r["pol"]["v3_x_tilde"] for r in wave]),
        })
    return {
        "features": metrics,
        "polarization_curve": pol_curve,
        "timing_by_n": timing,
        "best_feature": max(
            BBP_FEATURES,
            key=lambda f: np.mean([
                metrics[f]["by_n"][str(n)]["snr_omega1.3"] for n in ns
            ]),
        ),
    }


def run_subexperiment_A(device: str) -> Dict[str, Any]:
    print("\n=== Sub-experiment A: BBP phase transition n=2000..10000 ===")
    timing: List[Dict[str, Any]] = []
    all_records: List[Dict[str, Any]] = []
    for si, (n, count) in enumerate(SCALES):
        partial = OUT_DIR / f"_checkpoint_A_{n}.json"
        if partial.exists():
            records = json.loads(partial.read_text(encoding="utf-8"))["records"]
            tm = json.loads(partial.read_text(encoding="utf-8"))["timing"]
            print(f"  [A] resumed n={n}: {len(records)} samples", flush=True)
        else:
            if device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            records = []
            for oi, omega in enumerate(OMEGAS):
                for j in range(count):
                    seed = 710000 + 100000 * si + 10000 * oi + j
                    rec = _extract_ppwave(n, omega, 0.0, seed, device)
                    rec.update({"n": n, "omega": omega, "seed": seed})
                    records.append(rec)
            elapsed = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
            tm = {
                "n": n, "count_per_omega": count, "samples": 3 * count,
                "elapsed_sec": float(elapsed),
                "sec_per_sample": float(elapsed / (3 * count)),
                "peak_gpu_memory_gb": float(peak),
            }
            _save_checkpoint(partial, {"records": records, "timing": tm})
            print(
                f"  [A] n={n}: {3 * count} samples, {elapsed:.1f}s "
                f"({elapsed/(3*count):.2f}s/sample), peak {peak:.3f} GB",
                flush=True,
            )
        timing.append(tm)
        all_records.extend(records)

    rotation_partial = OUT_DIR / "_checkpoint_A_rotation.json"
    if rotation_partial.exists():
        rotation = json.loads(rotation_partial.read_text(encoding="utf-8"))
        print("  [A] resumed rotation audit", flush=True)
    else:
        print("  [A] n=6000 theta=0/37 rotation audit: 10+10 samples", flush=True)
        rot_records = []
        for ti, deg in enumerate((0.0, 37.0)):
            theta = math.radians(deg)
            for j in range(10):
                seed = 850000 + 10000 * ti + j
                rec = _extract_ppwave(6000, 1.3, theta, seed, device)
                rec.update({"theta_deg": deg, "theta": theta, "seed": seed})
                rot_records.append(rec)
        rotation = {"n": 6000, "omega": 1.3, "records": rot_records}
        _save_checkpoint(rotation_partial, rotation)
    rotation["summary"] = {}
    for ti, deg in enumerate((0.0, 37.0)):
        group = [r for r in rotation["records"] if r["theta_deg"] == deg]
        rotation["summary"][str(deg)] = {
            key: _mean_std([r["pol"][key] for r in group])
            for key in ("v1_y_tilde", "v1_y_lab", "v2_z", "v3_x_tilde", "v3_x_lab")
        }
    zero = [r["features"]["dipole_cv"] for r in rotation["records"] if r["theta_deg"] == 0.0]
    rot = [r["features"]["dipole_cv"] for r in rotation["records"] if r["theta_deg"] == 37.0]
    rotation["dipole_cv_welch_p"] = float(
        ttest_ind(zero, rot, equal_var=False).pvalue
    )
    analysis = _analyze_BBP(all_records, timing)
    result = {
        "records": all_records,
        "analysis": analysis,
        "rotation_audit": rotation,
    }
    _save_checkpoint(OUT_DIR / "_checkpoint_A.json", result)
    return result


def _extract_conformal(n: int, alpha: float, omega: float, seed: int, device: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    D, _coords = sprinkle_conformal_ds_ppwave_4d(
        n, alpha=alpha, omega_W=omega, seed=seed, device=device
    )
    geometry_sec = time.perf_counter() - t0
    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    deep = extract_exp07_petrov_features(D, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    feature_sec = time.perf_counter() - t1
    features = dict(deep["features"])
    features["chain_chi2"] = float(int(D.sum()) / math.comb(n, 2))
    return {
        "features": features,
        "timing": {
            "geometry_sec": float(geometry_sec),
            "feature_sec": float(feature_sec),
            "sample_sec": float(geometry_sec + feature_sec),
        },
    }


def _ridge_poly_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    lam: float = 1e-2,
) -> np.ndarray:
    """Blind 2D inverse using exactly two raw inputs expanded to a quadratic basis."""
    mu = X_train.mean(axis=0, keepdims=True)
    sd = np.maximum(X_train.std(axis=0, keepdims=True), 1e-12)

    def basis(X: np.ndarray) -> np.ndarray:
        Z = (X - mu) / sd
        return np.column_stack([
            np.ones(Z.shape[0]), Z[:, 0], Z[:, 1],
            Z[:, 0] ** 2, Z[:, 0] * Z[:, 1], Z[:, 1] ** 2,
        ])

    B = basis(X_train)
    reg = lam * np.eye(B.shape[1])
    reg[0, 0] = 0.0
    coef = np.linalg.solve(B.T @ B + reg, B.T @ y_train)
    return basis(X_test) @ coef


def _ridge_poly1_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    lam: float = 1e-2,
) -> np.ndarray:
    """Blind one-feature quadratic inverse used by the orthogonal channel decoder."""
    mu = float(x_train.mean())
    sd = max(float(x_train.std()), 1e-12)
    z_train = (x_train - mu) / sd
    z_test = (x_test - mu) / sd
    B = np.column_stack([np.ones(z_train.size), z_train, z_train**2])
    Bt = np.column_stack([np.ones(z_test.size), z_test, z_test**2])
    reg = lam * np.eye(3)
    reg[0, 0] = 0.0
    coef = np.linalg.solve(B.T @ B + reg, B.T @ y_train)
    return Bt @ coef


def _prediction_metrics(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    rmse = np.sqrt(np.mean((y - pred) ** 2, axis=0))
    r2 = 1.0 - np.sum((y - pred) ** 2, axis=0) / np.maximum(
        np.sum((y - y.mean(axis=0, keepdims=True)) ** 2, axis=0), 1e-12
    )
    return {
        "alpha_r2": float(r2[0]), "omega_r2": float(r2[1]),
        "alpha_rmse": float(rmse[0]), "omega_rmse": float(rmse[1]),
        "cross_corr_alpha_pred_vs_true_omega": _safe_corr(pred[:, 0], y[:, 1]),
        "cross_corr_omega_pred_vs_true_alpha": _safe_corr(pred[:, 1], y[:, 0]),
    }


def _decode_cv_analysis(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    wcol = np.array([r["features"]["dipole_cv"] for r in records])
    rcol = np.array([r["features"]["chain_chi2"] for r in records])
    y = np.array([[r["alpha"], r["omega"]] for r in records], dtype=np.float64)
    raw_pred = np.zeros_like(y)
    perp_pred = np.zeros_like(y)
    orth_raw_pred = np.zeros_like(y)
    orth_perp_pred = np.zeros_like(y)
    w_perp_oof = np.zeros_like(wcol)
    fold_indices = np.array([int(r["j"]) % 5 for r in records])
    for fold in range(5):
        train = np.flatnonzero(fold_indices != fold)
        test = np.flatnonzero(fold_indices == fold)
        flat_train = train[np.array([records[i]["omega"] == 0.0 for i in train])]
        slope, intercept = np.polyfit(
            np.array([records[i]["features"]["chain_chi2"] for i in flat_train]),
            np.array([records[i]["features"]["dipole_cv"] for i in flat_train]),
            1,
        )
        w_perp = wcol - (slope * rcol + intercept)
        w_perp_oof[test] = w_perp[test]
        X_raw_train = np.column_stack([rcol[train], wcol[train]])
        X_raw_test = np.column_stack([rcol[test], wcol[test]])
        X_perp_train = np.column_stack([rcol[train], w_perp[train]])
        X_perp_test = np.column_stack([rcol[test], w_perp[test]])
        raw_pred[test] = _ridge_poly_predict(X_raw_train, y[train], X_raw_test)
        perp_pred[test] = _ridge_poly_predict(X_perp_train, y[train], X_perp_test)
        alpha_hat = _ridge_poly1_predict(rcol[train], y[train, 0], rcol[test])
        orth_raw_pred[test, 0] = alpha_hat
        orth_raw_pred[test, 1] = _ridge_poly1_predict(
            wcol[train], y[train, 1], wcol[test]
        )
        orth_perp_pred[test, 0] = alpha_hat
        orth_perp_pred[test, 1] = _ridge_poly1_predict(
            w_perp[train], y[train, 1], w_perp[test]
        )
    for i, rec in enumerate(records):
        rec["W_perp_oof"] = float(w_perp_oof[i])
    return {
        "protocol": "outer 5-fold stratified by per-cell sample index; flat-column baseline and ridge fitted inside each training fold",
        "basis": "two raw inputs -> standardized [1,z1,z2,z1^2,z1*z2,z2^2]",
        "raw": _prediction_metrics(y, raw_pred),
        "W_perp": _prediction_metrics(y, perp_pred),
        "orthogonal_definition": "alpha predicted from chain_chi2 alone; Omega predicted from W or W_perp alone",
        "orthogonal_raw": _prediction_metrics(y, orth_raw_pred),
        "orthogonal_W_perp": _prediction_metrics(y, orth_perp_pred),
        "W_perp_oof": w_perp_oof.tolist(),
    }


def run_subexperiment_B(device: str) -> Dict[str, Any]:
    print("\n=== Sub-experiment B: n=6000 conformal 3x3 orthogonal revisit ===")
    records: List[Dict[str, Any]] = []
    for ai, alpha in enumerate(ALPHAS):
        for wi, omega in enumerate(MIX_OMEGAS):
            partial = OUT_DIR / f"_checkpoint_B_{alpha:.2f}_{omega:.1f}.json"
            if partial.exists():
                group = json.loads(partial.read_text(encoding="utf-8"))["records"]
                print(f"  [B] resumed alpha={alpha:.2f} Omega={omega:.1f}", flush=True)
            else:
                group = []
                for j in range(10):
                    seed = 760000 + 10000 * ai + 1000 * wi + j
                    rec = _extract_conformal(6000, alpha, omega, seed, device)
                    rec.update({"alpha": alpha, "omega": omega, "j": j, "seed": seed})
                    group.append(rec)
                _save_checkpoint(partial, {"records": group})
                print(f"  [B] alpha={alpha:.2f} Omega={omega:.1f}: 10 done", flush=True)
            records.extend(group)

    cell_stats: Dict[str, Any] = {}
    for alpha in ALPHAS:
        for omega in MIX_OMEGAS:
            group = [r for r in records if r["alpha"] == alpha and r["omega"] == omega]
            cell_stats[f"{alpha:.2f}_{omega:.1f}"] = {
                "chain_chi2": _mean_std([r["features"]["chain_chi2"] for r in group]),
                "dipole_cv": _mean_std([r["features"]["dipole_cv"] for r in group]),
            }
    raw_drift: Dict[str, Any] = {}
    separation: Dict[str, Any] = {}
    for omega in MIX_OMEGAS:
        means = [cell_stats[f"{a:.2f}_{omega:.1f}"]["dipole_cv"][0] for a in ALPHAS]
        scale = max(abs(float(np.mean(means))), 1e-12)
        raw_drift[str(omega)] = {
            "means_over_alpha": means,
            "absolute_drift": float(max(means) - min(means)),
            "relative_drift": float((max(means) - min(means)) / scale),
        }
    flat = [r["features"]["dipole_cv"] for r in records if r["omega"] == 0.0]
    for omega in (1.0, 1.3):
        wave = [r["features"]["dipole_cv"] for r in records if r["omega"] == omega]
        separation[f"{omega:.1f}_vs_flat"] = {
            "cohen_d": cohen_d(wave, flat),
            "mean_std": _mean_std(wave),
        }
    decoder = _decode_cv_analysis(records)
    perp_oof = np.asarray(decoder["W_perp_oof"], dtype=np.float64)
    corrected_drift: Dict[str, Any] = {}
    for omega in MIX_OMEGAS:
        means = []
        for alpha in ALPHAS:
            idx = [
                i for i, r in enumerate(records)
                if r["alpha"] == alpha and r["omega"] == omega
            ]
            means.append(float(perp_oof[idx].mean()))
        scale = max(abs(float(np.mean(means))), 1e-12)
        corrected_drift[str(omega)] = {
            "means_over_alpha": means,
            "absolute_drift": float(max(means) - min(means)),
            "relative_drift": float((max(means) - min(means)) / scale),
        }
    result = {
        "n": 6000,
        "records": records,
        "cell_stats": cell_stats,
        "raw_conformal_drift": raw_drift,
        "corrected_conformal_drift": corrected_drift,
        "omega_separation": separation,
        "decoder": decoder,
    }
    _save_checkpoint(OUT_DIR / "_checkpoint_B.json", result)
    return result


UNIVERSE_SPECS = (
    ("Mink", "Mink", "TypeO"),
    ("dS4_Ricci", "dS4_Ricci", "TypeO"),
    ("ppWave_1.3", "ppWave_TypeN", "TypeN"),
    ("Nariai_0.95", "Nariai_TypeD", "TypeD"),
    ("Nariai_1.02", "Nariai_TypeD", "TypeD"),
)
FOUR_CLASSES = ("Mink", "dS4_Ricci", "ppWave_TypeN", "Nariai_TypeD")


def _extract_universe(
    subtype: str, label: str, petrov_type: str, seed: int, device: str
) -> Dict[str, Any]:
    n = 6000
    t0 = time.perf_counter()
    if subtype == "Mink":
        D, coords = sprinkle_ppwave_diamond_4d(n, omega=0.0, seed=seed, device=device)
    elif subtype == "dS4_Ricci":
        D, _r_tau = sprinkle_desitter_diamond_4d(
            n, alpha=0.50, seed=seed, device=device
        )
        coords = {}
    elif subtype == "ppWave_1.3":
        D, coords = sprinkle_ppwave_diamond_4d(n, omega=1.3, seed=seed, device=device)
    elif subtype == "Nariai_0.95":
        D, coords = sprinkle_nariai_diamond_4d(n, eta0=0.95, seed=seed, device=device)
    elif subtype == "Nariai_1.02":
        D, coords = sprinkle_nariai_diamond_4d(n, eta0=1.02, seed=seed, device=device)
    else:
        raise ValueError(subtype)
    geometry_sec = time.perf_counter() - t0
    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    deep = extract_exp07_petrov_features(D, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    feature_sec = time.perf_counter() - t1
    features = dict(deep["features"])
    features["chain_chi2"] = float(int(D.sum()) / math.comb(n, 2))

    idx = np.asarray(deep["waist_idx"], dtype=np.int64)
    v1, v2, v3 = deep["eigvecs"]
    pol: Dict[str, float] = {}
    if coords:
        pol.update(_polarization(deep, coords))
    if subtype.startswith("Nariai"):
        chi = np.asarray(coords["chi"], dtype=np.float64)[idx]
        pol["v1_chi"] = _abs_corr(v1, chi)
        pol["v2_chi"] = _abs_corr(v2, chi)
        pol["v3_chi"] = _abs_corr(v3, chi)
    return {
        "subtype": subtype, "label": label, "petrov_type": petrov_type,
        "seed": seed,
        "features": features, "pol": pol,
        "mu": [float(x) for x in deep["mu"]],
        "causal_shear_mu": [float(x) for x in deep["causal_shear_mu"]],
        "timing": {
            "geometry_sec": float(geometry_sec),
            "feature_sec": float(feature_sec),
            "sample_sec": float(geometry_sec + feature_sec),
        },
    }


def _classification_summary(
    true_labels: Sequence[str], pred_labels: Sequence[str], classes: Sequence[str]
) -> Dict[str, Any]:
    index = {name: i for i, name in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for truth, pred in zip(true_labels, pred_labels):
        cm[index[truth], index[pred]] += 1
    correct = int(np.trace(cm))
    total = int(cm.sum())
    return {
        "classes": list(classes),
        "accuracy": float(correct / total),
        "correct": correct,
        "total": total,
        "confusion_matrix": cm.tolist(),
    }


def _blind_threshold_cv(
    records: List[Dict[str, Any]], feature: str
) -> Dict[str, Any]:
    is_d = np.array([r["petrov_type"] == "TypeD" for r in records], dtype=np.int64)
    x = np.array([r["features"][feature] for r in records], dtype=np.float64)
    fold = np.array([int(r["j"]) % 5 for r in records])
    pred = np.zeros_like(is_d)
    thresholds = []
    for k in range(5):
        train = fold != k
        test = fold == k
        x0 = float(x[train & (is_d == 0)].mean())
        x1 = float(x[train & (is_d == 1)].mean())
        threshold = 0.5 * (x0 + x1)
        direction = 1 if x1 > x0 else -1
        pred[test] = (direction * (x[test] - threshold) > 0.0).astype(np.int64)
        thresholds.append(float(threshold))
    summary = _classification_summary(
        ["TypeN" if y == 0 else "TypeD" for y in is_d],
        ["TypeN" if y == 0 else "TypeD" for y in pred],
        ("TypeN", "TypeD"),
    )
    summary.update({
        "feature": feature,
        "cohen_d_typeD_vs_typeN": cohen_d(
            x[is_d == 1], x[is_d == 0]
        ),
        "fold_thresholds": thresholds,
    })
    return summary


def _blind_centroid_cv(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    is_d = np.array([r["petrov_type"] == "TypeD" for r in records], dtype=np.int64)
    X = np.array([
        [r["features"]["petrov_skew"], r["features"]["log_gap_ratio"]]
        for r in records
    ], dtype=np.float64)
    fold = np.array([int(r["j"]) % 5 for r in records])
    pred = np.zeros_like(is_d)
    for k in range(5):
        train = fold != k
        test = fold == k
        mu = X[train].mean(axis=0)
        sd = np.maximum(X[train].std(axis=0), 1e-12)
        Z_train = (X[train] - mu) / sd
        Z_test = (X[test] - mu) / sd
        c0 = Z_train[is_d[train] == 0].mean(axis=0)
        c1 = Z_train[is_d[train] == 1].mean(axis=0)
        d0 = np.sum((Z_test - c0) ** 2, axis=1)
        d1 = np.sum((Z_test - c1) ** 2, axis=1)
        pred[test] = (d1 < d0).astype(np.int64)
    summary = _classification_summary(
        ["TypeN" if y == 0 else "TypeD" for y in is_d],
        ["TypeN" if y == 0 else "TypeD" for y in pred],
        ("TypeN", "TypeD"),
    )
    summary["features"] = ["petrov_skew", "log_gap_ratio"]
    return summary


def _four_class_knn_cv(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    labels = [r["label"] for r in records]
    X = np.array([
        [
            r["features"]["chain_chi2"],
            r["features"]["dipole_cv"],
            r["features"]["petrov_skew"],
        ]
        for r in records
    ], dtype=np.float64)
    fold = np.array([int(r["j"]) % 5 for r in records])
    pred = [""] * len(records)
    for k in range(5):
        train = np.flatnonzero(fold != k)
        test = np.flatnonzero(fold == k)
        mu = X[train].mean(axis=0)
        sd = np.maximum(X[train].std(axis=0), 1e-12)
        Ztr = (X[train] - mu) / sd
        Zte = (X[test] - mu) / sd
        for row, idx in zip(Zte, test):
            dist = np.sum((Ztr - row) ** 2, axis=1)
            nearest = train[np.argsort(dist)[:7]]
            votes = {name: 0 for name in FOUR_CLASSES}
            for pos in nearest:
                votes[labels[pos]] += 1
            best_count = max(votes.values())
            tied = [name for name, count in votes.items() if count == best_count]
            pred[idx] = labels[nearest[0]] if len(tied) > 1 else tied[0]
    summary = _classification_summary(labels, pred, FOUR_CLASSES)
    summary["features"] = ["chain_chi2", "dipole_cv", "petrov_skew"]
    summary["classifier"] = "kNN k=7, standardized inside each training fold"
    return summary


def run_subexperiment_C(device: str) -> Dict[str, Any]:
    print("\n=== Sub-experiment C: Type O/N/D Petrov showdown at n=6000 ===")
    records: List[Dict[str, Any]] = []
    for si, (subtype, label, petrov_type) in enumerate(UNIVERSE_SPECS):
        partial = OUT_DIR / f"_checkpoint_C_{subtype}.json"
        if partial.exists():
            group = json.loads(partial.read_text(encoding="utf-8"))["records"]
            print(f"  [C] resumed {subtype}", flush=True)
        else:
            group = []
            for j in range(12):
                seed = 800000 + 10000 * si + j
                rec = _extract_universe(subtype, label, petrov_type, seed, device)
                rec["j"] = j
                group.append(rec)
            _save_checkpoint(partial, {"records": group})
            print(f"  [C] {subtype}: 12 done", flush=True)
        records.extend(group)

    group_stats: Dict[str, Any] = {}
    for subtype, label, petrov_type in UNIVERSE_SPECS:
        group = [r for r in records if r["subtype"] == subtype]
        ratios = []
        for rec in group:
            mu = np.asarray(rec["mu"], dtype=np.float64)
            ratios.append(mu / max(float(mu.mean()), 1e-12))
        ratios_arr = np.asarray(ratios)
        entry = {
            "label": label, "petrov_type": petrov_type,
            "mu_ratio_mean": [
                float(ratios_arr[:, i].mean()) for i in range(3)
            ],
            "mu_ratio_std": [
                float(ratios_arr[:, i].std()) for i in range(3)
            ],
            "dipole_cv": _mean_std([r["features"]["dipole_cv"] for r in group]),
            "petrov_skew": _mean_std([r["features"]["petrov_skew"] for r in group]),
            "gap_ratio_12_23": _mean_std([r["features"]["gap_ratio_12_23"] for r in group]),
            "log_gap_ratio": _mean_std([r["features"]["log_gap_ratio"] for r in group]),
            "chain_chi2": _mean_std([r["features"]["chain_chi2"] for r in group]),
        }
        if petrov_type == "TypeD":
            entry["radial_axis_v1_chi"] = _mean_std([r["pol"]["v1_chi"] for r in group])
            entry["radial_axis_v3_chi"] = _mean_std([r["pol"]["v3_chi"] for r in group])
        group_stats[subtype] = entry

    type_records = [
        r for r in records if r["petrov_type"] in ("TypeN", "TypeD")
    ]
    classification = {
        "petrov_skew": _blind_threshold_cv(type_records, "petrov_skew"),
        "log_gap_ratio": _blind_threshold_cv(type_records, "log_gap_ratio"),
        "combined_2d_centroid": _blind_centroid_cv(type_records),
    }
    nariai = [r for r in records if r["petrov_type"] == "TypeD"]
    radial_axis = {
        "combined_v3_chi": _mean_std([r["pol"]["v3_chi"] for r in nariai]),
        "combined_v1_chi": _mean_std([r["pol"]["v1_chi"] for r in nariai]),
        "Nariai_0.95_v3_chi": group_stats["Nariai_0.95"]["radial_axis_v3_chi"],
        "Nariai_0.95_v1_chi": group_stats["Nariai_0.95"]["radial_axis_v1_chi"],
        "Nariai_1.02_v3_chi": group_stats["Nariai_1.02"]["radial_axis_v3_chi"],
        "Nariai_1.02_v1_chi": group_stats["Nariai_1.02"]["radial_axis_v1_chi"],
    }
    four_class = _four_class_knn_cv(records)
    result = {
        "n": 6000,
        "records": records,
        "group_stats": group_stats,
        "type_n_vs_type_d": classification,
        "radial_axis": radial_axis,
        "four_class": four_class,
    }
    _save_checkpoint(OUT_DIR / "_checkpoint_C.json", result)
    return result


def plot_results(summary: Dict[str, Any], path: Path) -> None:
    resA = summary["subexperiment_A"]
    resB = summary["subexperiment_B"]
    resC = summary["subexperiment_C"]
    fig, axes = plt.subplots(2, 2, figsize=(20.0, 14.5), dpi=300)

    # Panel 1: stacked SNR, unbiased signal, and polarization convergence.
    ax_box = axes[0, 0]
    sub = ax_box.get_subplotspec().subgridspec(3, 1, hspace=0.42)
    ax_box.remove()
    ax_snr = fig.add_subplot(sub[0, 0])
    ax_delta = fig.add_subplot(sub[1, 0], sharex=ax_snr)
    ax_pol = fig.add_subplot(sub[2, 0], sharex=ax_snr)
    ns = np.array([x["n"] for x in resA["analysis"]["timing_by_n"]], dtype=np.float64)
    colors = ("#1b9e77", "#d95f02", "#7570b3", "#e7298a")
    best = resA["analysis"]["best_feature"]
    for color, feature in zip(colors, BBP_FEATURES):
        data = resA["analysis"]["features"][feature]["by_n"]
        snr = np.array([
            0.5 * (data[str(int(n))]["snr_omega1.3"] + data[str(int(n))]["snr_omega1.0"])
            for n in ns
        ])
        delta = np.array([data[str(int(n))]["delta_unbiased"] for n in ns])
        width = 2.2 if feature == best else 1.2
        ax_snr.semilogy(ns, snr, "o-", color=color, lw=width, ms=5, label=feature)
        ax_delta.plot(ns, delta, "o-", color=color, lw=width, ms=5, label=feature)
    fit = resA["analysis"]["features"][best]["snr_fit"]
    flat_fit = resA["analysis"]["features"][best]["flat_fit_c_n_minus_gamma"]
    ax_snr.set_ylabel("blind SNR")
    ax_snr.set_title(
        "A. BBP transition to n=10000\n"
        f"best={best}; SNR~n^{fit['beta']:.3f}, flat noise~n^{-flat_fit['gamma']:.3f}",
        fontsize=9.5,
    )
    ax_snr.grid(True, which="both", alpha=0.3)
    ax_snr.set_xticks(ns)
    ax_snr.set_xticklabels([f"{n // 1000}k" for n in ns])
    ax_snr.legend(fontsize=6.5, ncol=2)
    ax_delta.set_ylabel("unbiased signal")
    ax_delta.set_yscale("log")
    ax_delta.grid(True, which="both", alpha=0.3)
    ax_delta.set_title("de-biased net signal convergence", fontsize=8.5)
    pcurve = resA["analysis"]["polarization_curve"]
    for key, color, marker in (
        ("v1_y_tilde", "#d62728", "o"),
        ("v2_z", "#1f77b4", "^"),
        ("v3_x_tilde", "#2ca02c", "s"),
    ):
        means = np.array([x[key][0] for x in pcurve])
        stds = np.array([x[key][1] for x in pcurve])
        ax_pol.errorbar(ns, means, yerr=stds, fmt=marker + "-", color=color, capsize=3, label=key)
    ax_pol.set_xticks(ns)
    ax_pol.set_xticklabels([f"{n // 1000}k" for n in ns])
    ax_pol.set_xlabel("diamond size n")
    ax_pol.set_ylabel("|corr|")
    ax_pol.set_ylim(0.0, 1.0)
    ax_pol.grid(True, which="both", alpha=0.3)
    ax_pol.legend(fontsize=6.5, ncol=3)
    ax_pol.set_title("coordinate-free polarization-axis lock", fontsize=8.5)

    # Panel 2: n=6000 conformal phase space using out-of-fold W_perp.
    ax = axes[0, 1]
    color_map = {0.0: "#1b9e77", 0.35: "#d95f02", 0.55: "#7570b3"}
    marker_map = {0.0: "o", 1.0: "s", 1.3: "^"}
    records = resB["records"]
    for alpha in ALPHAS:
        for omega in MIX_OMEGAS:
            group = [r for r in records if r["alpha"] == alpha and r["omega"] == omega]
            xx = np.array([r["features"]["chain_chi2"] for r in group])
            yy = np.array([r["W_perp_oof"] for r in group])
            ax.scatter(xx, yy, s=26, alpha=0.5, color=color_map[alpha],
                       marker=marker_map[omega], edgecolors="none")
            ax.errorbar(xx.mean(), yy.mean(), xerr=xx.std(), yerr=yy.std(),
                        fmt=marker_map[omega], color=color_map[alpha], ms=8,
                        mec="black", capsize=3)
            ax.annotate(f"({alpha:.2f},{omega:.1f})", (xx.mean(), yy.mean()),
                        xytext=(4, 4), textcoords="offset points", fontsize=6)
    dec = resB["decoder"]
    ax.set_xlabel("chain_chi2 (Ricci axis)")
    ax.set_ylabel("W_perp, out-of-fold (Weyl axis)")
    ax.set_title(
        "B. n=6000 conformal 3x3 blind 2D phase space\n"
        f"orthogonal raw R2=({dec['orthogonal_raw']['alpha_r2']:.3f},"
        f"{dec['orthogonal_raw']['omega_r2']:.3f}); "
        f"W_perp R2=({dec['orthogonal_W_perp']['alpha_r2']:.3f},"
        f"{dec['orthogonal_W_perp']['omega_r2']:.3f})",
        fontsize=9.5,
    )
    ax.grid(True, alpha=0.25)

    # Panel 3: discrete Petrov phase diagram.
    ax = axes[1, 0]
    style = {
        "Mink": ("#777777", "o", "Type O: Mink"),
        "dS4_Ricci": ("#17becf", "s", "Type O: dS4 Ricci"),
        "ppWave_1.3": ("#d62728", "^", "Type N: pp-wave"),
        "Nariai_0.95": ("#9467bd", "D", "Type D: Nariai 0.95"),
        "Nariai_1.02": ("#54278f", "P", "Type D: Nariai 1.02"),
    }
    for subtype, (color, marker, label) in style.items():
        group = [r for r in resC["records"] if r["subtype"] == subtype]
        xx = np.array([r["features"]["dipole_cv"] for r in group])
        yy = np.array([r["features"]["petrov_skew"] for r in group])
        ax.scatter(xx, yy, s=42, color=color, marker=marker, alpha=0.65,
                   label=label, edgecolors="none")
        ax.errorbar(xx.mean(), yy.mean(), xerr=xx.std(), yerr=yy.std(),
                    fmt=marker, color=color, ms=9, mec="black", capsize=3)
    ax.axhline(0.0, color="black", lw=0.8, ls="--", alpha=0.5)
    ax.set_xlabel("IR48_wide dipole_cv (Weyl amplitude)")
    ax.set_ylabel("Petrov spectral skew")
    ax.set_title("C. Discrete Petrov classification phase diagram", fontsize=9.5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6.5, ncol=2)

    # Panel 4: Nariai radial-axis and pp-wave rotation-axis bars.
    ax = axes[1, 1]
    radial = resC["radial_axis"]
    rot = resA["rotation_audit"]["summary"]["37.0"]
    labels = [
        "N95 v3χ", "N95 v1χ", "N102 v3χ", "N102 v1χ",
        "pp37 v1y~", "pp37 v1ylab", "pp37 v3x~", "pp37 v3xlab",
    ]
    vals = [
        radial["Nariai_0.95_v3_chi"][0], radial["Nariai_0.95_v1_chi"][0],
        radial["Nariai_1.02_v3_chi"][0], radial["Nariai_1.02_v1_chi"][0],
        rot["v1_y_tilde"][0], rot["v1_y_lab"][0],
        rot["v3_x_tilde"][0], rot["v3_x_lab"][0],
    ]
    errs = [
        radial["Nariai_0.95_v3_chi"][1], radial["Nariai_0.95_v1_chi"][1],
        radial["Nariai_1.02_v3_chi"][1], radial["Nariai_1.02_v1_chi"][1],
        rot["v1_y_tilde"][1], rot["v1_y_lab"][1],
        rot["v3_x_tilde"][1], rot["v3_x_lab"][1],
    ]
    x = np.arange(len(labels))
    bar_colors = ["#54278f", "#9e9ac8", "#54278f", "#9e9ac8",
                  "#d62728", "#fb9a99", "#2ca02c", "#98df8a"]
    ax.bar(x, vals, yerr=errs, color=bar_colors, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("absolute correlation")
    ax.set_title("D. Nariai radial-axis recovery vs pp-wave 37° dual axes", fontsize=9.5)
    ax.grid(True, axis="y", alpha=0.25)
    ax.axvline(3.5, color="black", lw=0.8, alpha=0.5)

    fig.suptitle("Exp 07 — Discrete Petrov Type O/N/D, BBP scaling, and conformal geometry",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.98])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def update_research_log(summary: Dict[str, Any], elapsed: float, peak_gb: float) -> None:
    resA = summary["subexperiment_A"]
    resB = summary["subexperiment_B"]
    resC = summary["subexperiment_C"]
    pre = summary["pregate"]
    text = LOG_PATH.read_text(encoding="utf-8") if LOG_PATH.exists() else "# CausetKernel — Research Log\n"
    if LOG_MARKER in text:
        text = text.split(LOG_MARKER)[0].rstrip() + "\n\n"

    best = resA["analysis"]["best_feature"]
    bdata = resA["analysis"]["features"][best]
    a_rows = []
    pol_map = {x["n"]: x for x in resA["analysis"]["polarization_curve"]}
    for n in [x[0] for x in SCALES]:
        d = bdata["by_n"][str(n)]
        p = pol_map[n]
        a_rows.append([
            n, f"{d['mu_flat']:.6g}", f"{d['mu_obs_omega1.3']:.6g}",
            f"{d['delta_unbiased']:.6g}", f"{d['snr_omega1.3']:.3f}",
            f"{d['snr_omega1.0']:.3f}", _fmt_stats(*p["v1_y_tilde"]),
            _fmt_stats(*p["v2_z"]), _fmt_stats(*p["v3_x_tilde"]),
        ])
    fit_rows = []
    for feature in BBP_FEATURES:
        m = resA["analysis"]["features"][feature]
        flat = m["flat_fit_c_n_minus_gamma"]
        fit_rows.append([
            feature, f"{flat['c']:.4g}", f"{flat['gamma']:.3f}",
            f"{flat['r2']:.3f}", f"{m['snr_fit']['beta']:.3f}",
            f"{m['snr_fit']['r2']:.3f}",
            f"{m['by_n']['2000']['delta_unbiased']:.4g} -> "
            f"{m['by_n']['10000']['delta_unbiased']:.4g}",
        ])
    rot_s = resA["rotation_audit"]["summary"]
    r0 = rot_s["0.0"]
    r37 = rot_s["37.0"]
    rot_rows = [
        ["v1 / y", _fmt_stats(*r0["v1_y_tilde"]), _fmt_stats(*r37["v1_y_tilde"]),
         _fmt_stats(*r37["v1_y_lab"]),
         f"true-lab={r37['v1_y_tilde'][0]-r37['v1_y_lab'][0]:+.3f}"],
        ["v3 / x", _fmt_stats(*r0["v3_x_tilde"]), _fmt_stats(*r37["v3_x_tilde"]),
         _fmt_stats(*r37["v3_x_lab"]),
         f"true-lab={r37['v3_x_tilde'][0]-r37['v3_x_lab'][0]:+.3f}"],
        ["v2 / z", _fmt_stats(*r0["v2_z"]), _fmt_stats(*r37["v2_z"]),
         _fmt_stats(*r37["v2_z"]), "axial"],
    ]

    b_rows = []
    for alpha in ALPHAS:
        row = [f"{alpha:.2f}"]
        for omega in MIX_OMEGAS:
            cell = resB["cell_stats"][f"{alpha:.2f}_{omega:.1f}"]
            row.append(
                f"R {cell['chain_chi2'][0]:.5g}±{cell['chain_chi2'][1]:.2g}; "
                f"W {cell['dipole_cv'][0]:.5g}±{cell['dipole_cv'][1]:.2g}"
            )
        b_rows.append(row)
    drift_rows = []
    for omega in MIX_OMEGAS:
        raw = resB["raw_conformal_drift"][str(omega)]
        cor = resB["corrected_conformal_drift"][str(omega)]
        drift_rows.append([
            f"{omega:.1f}", f"{raw['absolute_drift']:.4g}",
            f"{raw['relative_drift']*100:.2f}%",
            f"{cor['absolute_drift']:.4g}", f"{cor['relative_drift']*100:.2f}%",
        ])
    dec_rows = []
    for name, d in (("raw coupled", resB["decoder"]["raw"]),
                    ("W_perp coupled", resB["decoder"]["W_perp"]),
                    ("raw orthogonal", resB["decoder"]["orthogonal_raw"]),
                    ("W_perp orthogonal", resB["decoder"]["orthogonal_W_perp"])):
        dec_rows.append([
            name, f"{d['alpha_r2']:.3f}", f"{d['omega_r2']:.3f}",
            f"{d['alpha_rmse']:.3f}", f"{d['omega_rmse']:.3f}",
            f"{d['cross_corr_alpha_pred_vs_true_omega']:+.3f}",
            f"{d['cross_corr_omega_pred_vs_true_alpha']:+.3f}",
        ])

    c_rows = []
    for subtype, _label, _ptype in UNIVERSE_SPECS:
        g = resC["group_stats"][subtype]
        ratios = ", ".join(f"{x:.3f}" for x in g["mu_ratio_mean"])
        c_rows.append([
            subtype, ratios, _fmt_stats(*g["dipole_cv"]),
            _fmt_stats(*g["petrov_skew"]), _fmt_stats(*g["log_gap_ratio"]),
        ])
    cls_rows = []
    for name, c in resC["type_n_vs_type_d"].items():
        cls_rows.append([
            name, f"{c['accuracy']*100:.1f}% ({c['correct']}/{c['total']})",
            (f"{c['cohen_d_typeD_vs_typeN']:.3f}" if "cohen_d_typeD_vs_typeN" in c else "-"),
        ])
    rad = resC["radial_axis"]
    rad_rows = [
        ["Nariai 0.95", _fmt_stats(*rad["Nariai_0.95_v3_chi"]),
         _fmt_stats(*rad["Nariai_0.95_v1_chi"])],
        ["Nariai 1.02", _fmt_stats(*rad["Nariai_1.02_v3_chi"]),
         _fmt_stats(*rad["Nariai_1.02_v1_chi"])],
    ]
    cm = resC["four_class"]["confusion_matrix"]
    cm_rows = [[FOUR_CLASSES[i]] + list(cm[i]) for i in range(4)]

    lines = [
        LOG_MARKER,
        "### Exp 07 — 离散彼得罗夫分类 Type O/N/D、BBP 谱相变至 n=10000 与共形正交复盘",
        "",
        "> 状态：已完成",
        "",
        "**目的**：在精确 Nariai $dS_2\\times S^2$ 近视界 Type D 潮汐几何中检验纯组合彼得罗夫分类；将"
        "50% 宽腰围 IR48 量子核推进至 n=10000，检验去偏净信号与偏振轴收敛；在过相变 n=6000 复测强"
        "里奇共形混合曲率与盲测 2D 反演。所有特征入口只接收布尔因果矩阵 `D`。",
        "",
        "- 原始数据：`results/exp07_petrov_and_bbp_phase/summary.json`",
        "- 图片：`results/exp07_petrov_and_bbp_phase/exp07_petrov_bbp_breakthrough.png`",
        f"- 运行耗时：{elapsed:.1f} s；显存峰值：{peak_gb:.3f} GB",
        f"- n=10000 前置闸门：几何 {pre['geometry_sec']:.2f} s，特征 {pre['feature_sec']:.2f} s，"
        f"整样本 {pre['sample_sec']:.2f} s（<25 s）；峰值 {pre['peak_gpu_memory_gb']:.3f} GB（<6 GB）；"
        f"随机置换最大误差 {pre['permutation_max_abs_error']:.3e}（<1e-5）。",
        "",
        f"**表 1A — BBP 冲刺（最优 `{best}`），n=2000→10000**",
        "",
        _md_table(
            ["n", "mu_flat", "mu_obs(1.3)", "Delta_unbiased", "SNR(1.3)",
             "SNR(1.0)", "|corr(v1,y~)|", "|corr(v2,z)|", "|corr(v3,x~)|"],
            a_rows,
        ),
        "",
        _md_table(
            ["feature", "c", "gamma", "R2_flat", "beta", "R2_SNR", "Delta 2k->10k"],
            fit_rows,
        ),
        "",
        "**表 1B — n=6000、Omega=1.3 大角度旋转审计（各 10 样本）**",
        "",
        _md_table(["axis", "theta=0 true", "theta=37 true", "theta=37 lab", "gain/note"], rot_rows),
        f"\n- `dipole_cv` 的 0° vs 37° Welch p = {resA['rotation_audit']['dipole_cv_welch_p']:.4f}。",
        "",
        "**表 2A — n=6000 共形 3×3 混合曲率（每格 10）**",
        "",
        _md_table(["alpha", "Omega=0.0", "Omega=1.0", "Omega=1.3"], b_rows),
        "",
        _md_table(["Omega", "raw |drift|", "raw relative", "W_perp |drift|", "W_perp relative"], drift_rows),
        "",
        "**表 2B — 5-fold 盲测 2D 反演**",
        "",
        _md_table(
            ["model", "R2(alpha)", "R2(Omega)", "RMSE(alpha)", "RMSE(Omega)",
             "cross(a<-O)", "cross(O<-a)"],
            dec_rows,
        ),
        "",
        "**表 3A — Type O/N/D 彼得罗夫谱统计（n=6000，每宇宙 12）**",
        "",
        _md_table(
            ["universe", "mu ratio (1/2/3)", "dipole_cv", "petrov_skew", "log_gap_ratio"],
            c_rows,
        ),
        "",
        "**表 3B — Type N vs Type D 盲测分类**",
        "",
        _md_table(["classifier", "accuracy", "Cohen d"], cls_rows),
        "",
        "**表 3C — Nariai 黑洞径向轴盲测还原**",
        "",
        _md_table(["universe", "|corr(v3,chi)|", "|corr(v1,chi)|"], rad_rows),
        "",
        f"**表 4 — 四分类 kNN 混淆矩阵（准确率 {resC['four_class']['accuracy']*100:.1f}%）**",
        "",
        _md_table(["true\\pred"] + list(FOUR_CLASSES), cm_rows),
        "",
        "**核心结论**",
        "",
        f"- BBP 规模化：`{best}` 的 SNR 在 n=2000→6000 从 "
        f"{bdata['by_n']['2000']['snr_omega1.3']:.3f} 升至 {bdata['by_n']['6000']['snr_omega1.3']:.3f}，"
        f"但在 n=10000 回落至 {bdata['by_n']['10000']['snr_omega1.3']:.3f}；整体幂律仍为 β={bdata['snr_fit']['beta']:.3f} "
        f"（R2={bdata['snr_fit']['r2']:.3f}），说明 n=6000 之后存在有限尺度回落而非单调相变。平直噪声底衰减 "
        f"γ={bdata['flat_fit_c_n_minus_gamma']['gamma']:.3f}（R2={bdata['flat_fit_c_n_minus_gamma']['r2']:.3f}），与 1/2 顺序统计预期接近。",
        f"- 去偏净信号并非四种观测量共同收敛到常数：`dipole_cv` 在 n=2000–6000 约为 "
        f"{bdata['by_n']['2000']['delta_unbiased']:.3f}→{bdata['by_n']['6000']['delta_unbiased']:.3f}，到 n=10000 降至 "
        f"{bdata['by_n']['10000']['delta_unbiased']:.3f}；`quad_var` 的拟合斜率为 "
        f"{resA['analysis']['features']['quad_var']['unbiased_signal_fit']['slope']:.3f}，仍随尺度衰减。",
        f"- 过相变区旋转审计：v1 真/实验轴增益 "
        f"{r37['v1_y_tilde'][0]-r37['v1_y_lab'][0]:+.3f}，v3 增益 "
        f"{r37['v3_x_tilde'][0]-r37['v3_x_lab'][0]:+.3f}；双轴均高于实验室轴，说明 n=6000 后 Exp 06 的 v1 锁定遗留得到改善。",
        f"- 共形正交盲测由 raw R2(Omega)={resB['decoder']['orthogonal_raw']['omega_r2']:.3f} 变为 "
        f"W_perp R2(Omega)={resB['decoder']['orthogonal_W_perp']['omega_r2']:.3f}；串扰 corr(Omega<-alpha) 由 "
        f"{resB['decoder']['orthogonal_raw']['cross_corr_omega_pred_vs_true_alpha']:+.3f} 变为 "
        f"{resB['decoder']['orthogonal_W_perp']['cross_corr_omega_pred_vs_true_alpha']:+.3f}，即去偏显著消除了 alpha 串扰，"
        "但未提高 Omega 的绝对解码 R2，因而只实现部分正交化，未完成翻盘。",
        f"- 离散彼得罗夫：`petrov_skew` 单特征 Type N/D 盲测准确率 "
        f"{resC['type_n_vs_type_d']['petrov_skew']['accuracy']*100:.1f}%，"
        f"`log_gap_ratio` 为 {resC['type_n_vs_type_d']['log_gap_ratio']['accuracy']*100:.1f}%；"
        f"Nariai 径向轴 v3 相关为 {rad['combined_v3_chi'][0]:.3f}±{rad['combined_v3_chi'][1]:.3f}，"
        f"v1 仅 {rad['combined_v1_chi'][0]:.3f}±{rad['combined_v1_chi'][1]:.3f}。",
        "",
    ]
    LOG_PATH.write_text(text.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8")


def run_pregate(device: str) -> Dict[str, Any]:
    path = OUT_DIR / "_checkpoint_pregate.json"
    if path.exists():
        out = json.loads(path.read_text(encoding="utf-8"))
        print(
            f"  [gate] resumed: feature {out['feature_sec']:.2f}s, "
            f"peak {out['peak_gpu_memory_gb']:.3f}GB, perm {out['permutation_max_abs_error']:.2e}",
            flush=True,
        )
        return out
    print("\n=== Pregate: n=10000 Omega=1.3 speed/memory/permutation ===", flush=True)
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    D, _coords = sprinkle_ppwave_diamond_4d(
        10000, omega=1.3, seed=710001, device=device
    )
    geometry_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    base = extract_exp07_petrov_features(D, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    feature_sec = time.perf_counter() - t1
    sample_sec = geometry_sec + feature_sec
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    perm = np.random.default_rng(710002).permutation(10000)
    shuffled = extract_exp07_petrov_features(D[np.ix_(perm, perm)], device=device)
    errors = {
        key: abs(base["features"][key] - shuffled["features"][key])
        for key in base["features"]
    }
    worst = max(errors, key=errors.get)
    max_error = float(errors[worst])
    finite = all(math.isfinite(float(x)) for x in base["features"].values())
    if not finite:
        raise AssertionError("n=10000 pregate produced non-finite feature")
    if sample_sec >= 25.0:
        raise AssertionError(f"n=10000 sample speed gate failed: {sample_sec:.3f}s")
    if peak >= 6.0:
        raise AssertionError(f"n=10000 memory gate failed: {peak:.3f} GB")
    if max_error >= 1.0e-5:
        raise AssertionError(f"permutation gate failed: {worst}={max_error:.3e}")
    out = {
        "n": 10000, "omega": 1.3, "seed": 710001,
        "geometry_sec": float(geometry_sec),
        "feature_sec": float(feature_sec),
        "sample_sec": float(sample_sec),
        "peak_gpu_memory_gb": float(peak),
        "permutation_max_abs_error": max_error,
        "permutation_worst_feature": worst,
        "finite": True,
        "mu": [float(x) for x in base["mu"]],
        "petrov_skew": float(base["features"]["petrov_skew"]),
        "log_gap_ratio": float(base["features"]["log_gap_ratio"]),
    }
    _save_checkpoint(path, out)
    print(
        _fmt_table(
            ["gate", "result"],
            [
                ["geometry", f"{geometry_sec:.2f} s"],
                ["features", f"{feature_sec:.2f} s"],
                ["complete sample", f"{sample_sec:.2f} s (<25 s)"],
                ["peak GPU", f"{peak:.3f} GB (<6 GB)"],
                ["permutation", f"{max_error:.3e} (<1e-5)"],
            ],
        ),
        flush=True,
    )
    return out


def _load_or_run(path: Path, runner) -> Any:
    if path.exists():
        print(f"resuming completed checkpoint: {path.name}", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    result = runner()
    _save_checkpoint(path, result)
    return result


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"device: {device_name} | torch {torch.__version__} | cuda {torch.version.cuda}")
    print("Exp 07: discrete Petrov Type O/N/D and BBP scaling to n=10000")

    pregate = run_pregate(device)
    resA = _load_or_run(
        OUT_DIR / "_checkpoint_A.json", lambda: run_subexperiment_A(device)
    )
    resB = _load_or_run(
        OUT_DIR / "_checkpoint_B.json", lambda: run_subexperiment_B(device)
    )
    resC = _load_or_run(
        OUT_DIR / "_checkpoint_C.json", lambda: run_subexperiment_C(device)
    )
    elapsed = time.perf_counter() - t_start
    peak = float(pregate["peak_gpu_memory_gb"])
    for item in resA["analysis"]["timing_by_n"]:
        peak = max(peak, float(item["peak_gpu_memory_gb"]))
    if device == "cuda":
        peak = max(peak, float(torch.cuda.max_memory_allocated() / 1e9))

    summary = {
        "experiment": "exp07_petrov_and_bbp_phase",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": device_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "elapsed_sec": float(elapsed),
        "peak_gpu_memory_gb": float(peak),
        "pregate": pregate,
        "configs": {
            "scales": SCALES, "omegas": OMEGAS,
            "alphas": ALPHAS, "mixed_omegas": MIX_OMEGAS,
            "classification_n": 6000, "classification_per_universe": 12,
        },
        "subexperiment_A": resA,
        "subexperiment_B": resB,
        "subexperiment_C": resC,
    }
    _validate_finite(summary)
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    figure_path = OUT_DIR / "exp07_petrov_bbp_breakthrough.png"
    plot_results(summary, figure_path)
    update_research_log(summary, elapsed, peak)
    for checkpoint in OUT_DIR.glob("_checkpoint_*.json"):
        checkpoint.unlink()

    print("\n=== Exp 07 terminal summary ===")
    print(_fmt_table(
        ["item", "result"],
        [
            ["pregate n=10000", f"{pregate['sample_sec']:.2f}s, {pregate['peak_gpu_memory_gb']:.3f}GB, perm {pregate['permutation_max_abs_error']:.2e}"],
            ["BBP best", resA["analysis"]["best_feature"]],
            ["raw orthogonal R2", f"alpha={resB['decoder']['orthogonal_raw']['alpha_r2']:.3f}, Omega={resB['decoder']['orthogonal_raw']['omega_r2']:.3f}"],
            ["W_perp orthogonal R2", f"alpha={resB['decoder']['orthogonal_W_perp']['alpha_r2']:.3f}, Omega={resB['decoder']['orthogonal_W_perp']['omega_r2']:.3f}"],
            ["TypeN/D petrov_skew", f"{resC['type_n_vs_type_d']['petrov_skew']['accuracy']*100:.1f}%"],
            ["radial v3 chi", f"{resC['radial_axis']['combined_v3_chi'][0]:.3f}"],
            ["4-class accuracy", f"{resC['four_class']['accuracy']*100:.1f}%"],
        ],
    ))
    print(f"saved: {summary_path}\nsaved: {figure_path}")
    print(f"elapsed: {elapsed:.1f} s | peak GPU memory: {peak:.3f} GB")


if __name__ == "__main__":
    main()
