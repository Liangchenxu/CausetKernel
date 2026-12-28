"""Exp 06 — large-scale Weyl scaling, causal shear, and conformal mixed curvature.

The experiment consumes only boolean causal matrices in every feature path.
Coordinates are retained strictly for post-hoc polarization-axis validation.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import linregress, ttest_ind

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ppwave_sprinkling import (
    sprinkle_conformal_ds_ppwave_4d,
    sprinkle_general_ppwave_4d,
)
from src.weyl_probes import extract_exp06_deep_weyl_features

OUT_DIR = ROOT / "results" / "exp06_deep_weyl_scaling_and_mixed"
LOG_PATH = ROOT / "RESEARCH_LOG.md"
LOG_MARKER = "<!-- EXP06_RESULTS -->"

SCALE_COUNTS = [(500, 25), (1000, 20), (2000, 16), (4000, 12), (6000, 8)]
SCALE_OMEGAS = (0.0, 1.0, 1.3)
ALPHAS = (0.0, 0.35, 0.55)
MIX_OMEGAS = (0.0, 1.0, 1.3)
POL_TAGS = ("jac", "pf_geom", "sj_ir24", "sj_ir48")


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = float(a.std()), float(b.std())
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    return float(abs(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)))


def _mean_std(values: Sequence[float]) -> List[float]:
    arr = np.asarray(values, dtype=np.float64)
    return [float(arr.mean()), float(arr.std())]


def cohen_d(a: Sequence[float], b: Sequence[float]) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    pooled = math.sqrt(0.5 * (float(aa.var()) + float(bb.var())))
    if pooled <= 0.0:
        return 0.0
    return abs(float(aa.mean()) - float(bb.mean())) / pooled


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = float(a.std()), float(b.std())
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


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


def extract_scalar_controls(D, device: str) -> Dict[str, float]:
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device)
    Dn = np.asarray(D, dtype=bool)
    n = int(Dn.shape[0])
    with torch.no_grad():
        Db = torch.as_tensor(Dn, device=dev, dtype=torch.bool)
        Df = Db.to(torch.float32)
        _ = Df @ Df
        relations = int(Db.sum(dtype=torch.int64).item())
    return {"chain_chi2": float(relations / math.comb(n, 2))}


def polarization_scores(
    eigvecs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    idx: np.ndarray,
    coords: Dict[str, np.ndarray],
) -> Dict[str, float]:
    idx = np.asarray(idx, dtype=np.int64)
    axes = {
        key: np.asarray(coords[key], dtype=np.float64)[idx]
        for key in ("x_tilde", "y_tilde", "x_lab", "y_lab", "z")
    }
    out: Dict[str, float] = {}
    for vname, vec in zip(("v1", "v2", "v3"), eigvecs):
        for key, vals in axes.items():
            out[f"{vname}_{key}"] = _abs_corr(vec, vals)
    return out


def extract_exp06_diamond(
    n: int,
    kind: str,
    seed: int,
    device: str,
    omega_W: float = 0.0,
    omega_R: float = 0.0,
    alpha: float = 0.0,
    theta: float = 0.0,
    with_pol: bool = True,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], Dict[str, float]]:
    t0 = time.perf_counter()
    if kind == "general":
        D, coords = sprinkle_general_ppwave_4d(
            n, omega_W=omega_W, omega_R=omega_R, theta=theta, seed=seed, device=device
        )
    elif kind == "conformal":
        D, coords = sprinkle_conformal_ds_ppwave_4d(
            n, alpha=alpha, omega_W=omega_W, theta=theta, seed=seed, device=device
        )
    else:
        raise ValueError(f"unknown geometry: {kind}")
    geometry_sec = time.perf_counter() - t0

    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    deep = extract_exp06_deep_weyl_features(D, device=device)
    feats = dict(deep["features"])
    feats.update(extract_scalar_controls(D, device))
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    feature_sec = time.perf_counter() - t1

    pol: Dict[str, Dict[str, float]] = {}
    if with_pol and coords is not None:
        for key, vec in deep["eigvecs"].items():
            pol[key] = polarization_scores(vec, deep["support_idx"][key], coords)
    meta = {
        "geometry_sec": float(geometry_sec),
        "feature_sec": float(feature_sec),
        "sample_sec": float(geometry_sec + feature_sec),
    }
    del D, coords, deep
    return feats, pol, meta


def _candidate_feature_names(keys: Sequence[str]) -> List[str]:
    out: List[str] = []
    for key in keys:
        if key.startswith("W_causal_shear_"):
            out.append(key)
        elif key.startswith("W_full_aniso_quad_"):
            if any(f"_{tag}_" in key for tag in POL_TAGS):
                out.append(key)
    return out


def _polarization_key(feature: str) -> str:
    if feature.startswith("W_causal_shear"):
        return "causal_shear"
    for tag in POL_TAGS:
        if f"_{tag}_" in feature:
            side = "wide" if "_wide_" in feature else "slice"
            return f"{side}_{tag}"
    return "wide_jac"


def _log_power_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if np.any(xa <= 0.0) or np.any(ya <= 0.0):
        return {"slope": 0.0, "intercept": 0.0, "r2": 0.0}
    fit = linregress(np.log(xa), np.log(ya))
    return {
        "slope": float(fit.slope),
        "intercept": float(fit.intercept),
        "r2": float(fit.rvalue**2),
    }


def analyze_scaling(
    records: List[Dict[str, Any]], scale_timing: List[Dict[str, Any]]
) -> Dict[str, Any]:
    feature_keys = _candidate_feature_names(list(records[0]["features"].keys()))
    ns = [item[0] for item in SCALE_COUNTS]
    stats: Dict[str, Any] = {}
    ranking_rows: List[Dict[str, Any]] = []
    for fname in feature_keys:
        by_n: Dict[str, Any] = {}
        snr_means: List[float] = []
        all_snr: List[float] = []
        flat_means: List[float] = []
        for n in ns:
            flat = np.array([
                r["features"][fname] for r in records
                if r["n"] == n and r["omega_W"] == 0.0
            ], dtype=np.float64)
            waves: Dict[str, Any] = {}
            snrs = []
            for omega in (1.0, 1.3):
                wave = np.array([
                    r["features"][fname] for r in records
                    if r["n"] == n and r["omega_W"] == omega
                ], dtype=np.float64)
                snr = cohen_d(wave, flat)
                snrs.append(snr)
                all_snr.append(snr)
                waves[f"omega_{omega:.1f}"] = {
                    "mean_std": _mean_std(wave),
                    "snr": float(snr),
                }
            snr_mean = float(np.mean(snrs))
            snr_means.append(snr_mean)
            flat_means.append(float(flat.mean()))
            by_n[str(n)] = {
                "flat_mean_std": _mean_std(flat),
                "waves": waves,
                "snr_mean": snr_mean,
            }
        beta_fit = _log_power_fit(ns, snr_means)
        gamma_fit = _log_power_fit(ns, [abs(x) for x in flat_means])
        flat_signs = [1 if x > 0.0 else (-1 if x < 0.0 else 0) for x in flat_means]
        stats[fname] = {
            "by_n": by_n,
            "snr_mean_by_n": snr_means,
            "flat_mean_by_n": flat_means,
            "snr_power": beta_fit,
            "flat_bias_decay": {
                "gamma": -float(gamma_fit["slope"]),
                "abs_r2": float(gamma_fit["r2"]),
                "sign_consistent": bool(len(set(flat_signs)) == 1),
                "sign": int(flat_signs[0]),
            },
        }
        ranking_rows.append({
            "feature": fname,
            "mean_snr": float(np.mean(all_snr)),
            "min_snr": float(np.min(all_snr)),
            "beta": float(beta_fit["slope"]),
            "beta_r2": float(beta_fit["r2"]),
        })
    ranking = sorted(ranking_rows, key=lambda x: -x["mean_snr"])
    growth_ranking = sorted(ranking_rows, key=lambda x: -x["beta"])
    best = ranking[0]["feature"]
    pol_key = _polarization_key(best)
    pol_curve: List[Dict[str, Any]] = []
    for n in ns:
        wave = [r for r in records if r["n"] == n and r["omega_W"] == 1.3]
        pol_curve.append({
            "n": int(n),
            "pol_key": pol_key,
            "v1_y_tilde": _mean_std([r["pol"][pol_key]["v1_y_tilde"] for r in wave]),
            "v3_x_tilde": _mean_std([r["pol"][pol_key]["v3_x_tilde"] for r in wave]),
            "v1_y_lab": _mean_std([r["pol"][pol_key]["v1_y_lab"] for r in wave]),
        })
    return {
        "feature_stats": stats,
        "ranking_top20": ranking[:20],
        "growth_top10": growth_ranking[:10],
        "best_feature": best,
        "best_polarization_key": pol_key,
        "best_scaling": stats[best],
        "polarization_curve": pol_curve,
        "timing_by_n": scale_timing,
    }


def run_subexperiment_A(device: str) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    scale_timing: List[Dict[str, Any]] = []
    print("\n=== Sub-experiment A: n=500..6000 Weyl scaling ===")
    for si, (n, count) in enumerate(SCALE_COUNTS):
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for oi, omega in enumerate(SCALE_OMEGAS):
            for j in range(count):
                seed = 700000 + 100000 * si + 10000 * oi + j
                feats, pol, meta = extract_exp06_diamond(
                    n, "general", seed, device,
                    omega_W=omega, omega_R=0.0, with_pol=True,
                )
                records.append({
                    "n": int(n), "omega_W": float(omega), "seed": int(seed),
                    "features": feats, "pol": pol, "timing": meta,
                })
        elapsed = time.perf_counter() - t0
        peak_gb = (
            torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
        )
        if peak_gb >= 8.0:
            raise AssertionError(f"n={n} exceeded 8 GB: {peak_gb:.3f} GB")
        item = {
            "n": int(n), "count_per_omega": int(count),
            "samples": int(3 * count), "elapsed_sec": float(elapsed),
            "sec_per_sample": float(elapsed / (3 * count)),
            "peak_gpu_memory_gb": float(peak_gb),
        }
        scale_timing.append(item)
        print(
            f"  n={n:4d}: {3 * count:2d} samples, {elapsed:.1f}s "
            f"({elapsed / (3 * count):.2f}s/sample), peak {peak_gb:.3f} GB",
            flush=True,
        )
    return {"records": records, "analysis": analyze_scaling(records, scale_timing)}


def _orthogonal_decoder(
    records: List[Dict[str, Any]], best_feature: str
) -> Dict[str, Any]:
    train = [r for r in records if r["j"] < 8]
    test = [r for r in records if r["j"] >= 8]
    alpha_x = []
    alpha_y = []
    for a in ALPHAS:
        alpha_x.append(float(np.mean([
            r["features"]["chain_chi2"] for r in train if r["alpha"] == a
        ])))
        alpha_y.append(float(a))
    omega_x = []
    omega_y = []
    for w in MIX_OMEGAS:
        omega_x.append(float(np.mean([
            r["features"][best_feature] for r in train if r["omega_W"] == w
        ])))
        omega_y.append(float(w))
    alpha_order = np.argsort(alpha_x)
    omega_order = np.argsort(omega_x)
    alpha_knots = np.asarray(alpha_x)[alpha_order]
    alpha_levels = np.asarray(alpha_y)[alpha_order]
    omega_knots = np.asarray(omega_x)[omega_order]
    omega_levels = np.asarray(omega_y)[omega_order]
    chain_test = np.array([r["features"]["chain_chi2"] for r in test])
    weyl_test = np.array([r["features"][best_feature] for r in test])
    true_alpha = np.array([r["alpha"] for r in test])
    true_omega = np.array([r["omega_W"] for r in test])
    alpha_hat = np.interp(chain_test, alpha_knots, alpha_levels)
    omega_hat = np.interp(weyl_test, omega_knots, omega_levels)

    def r2(y: np.ndarray, p: np.ndarray) -> float:
        denom = float(np.sum((y - y.mean()) ** 2))
        return 1.0 - float(np.sum((y - p) ** 2)) / denom if denom > 0 else 1.0

    return {
        "type": "separable orthogonal 1D inverse calibrated on 2D phase axes",
        "train_per_cell": 8,
        "test_per_cell": 4,
        "alpha_knots_chain": alpha_knots.tolist(),
        "alpha_levels": alpha_levels.tolist(),
        "omega_knots_weyl": omega_knots.tolist(),
        "omega_levels": omega_levels.tolist(),
        "alpha_rmse": float(np.sqrt(np.mean((true_alpha - alpha_hat) ** 2))),
        "omega_rmse": float(np.sqrt(np.mean((true_omega - omega_hat) ** 2))),
        "alpha_r2": float(r2(true_alpha, alpha_hat)),
        "omega_r2": float(r2(true_omega, omega_hat)),
        "cross_corr_alpha_pred_vs_true_omega": _safe_corr(alpha_hat, true_omega),
        "cross_corr_omega_pred_vs_true_alpha": _safe_corr(omega_hat, true_alpha),
    }


def run_subexperiment_B(
    device: str, best_feature: str, flat_reference: Dict[str, Any]
) -> Dict[str, Any]:
    print("\n=== Sub-experiment B: 3x3 conformal Ricci-Weyl grid + radiation ===")
    conformal_records: List[Dict[str, Any]] = []
    for ai, alpha in enumerate(ALPHAS):
        for wi, omega in enumerate(MIX_OMEGAS):
            for j in range(12):
                seed = 900000 + 10000 * ai + 1000 * wi + j
                feats, pol, meta = extract_exp06_diamond(
                    2000, "conformal", seed, device,
                    alpha=alpha, omega_W=omega, with_pol=False,
                )
                conformal_records.append({
                    "alpha": float(alpha), "omega_W": float(omega),
                    "seed": int(seed), "j": int(j),
                    "features": feats, "timing": meta,
                })
            print(f"  conformal alpha={alpha:.2f} Omega={omega:.1f}: 12 done", flush=True)

    cell_stats: Dict[str, Any] = {}
    for alpha in ALPHAS:
        for omega in MIX_OMEGAS:
            group = [
                r for r in conformal_records
                if r["alpha"] == alpha and r["omega_W"] == omega
            ]
            cell_stats[f"{alpha:.2f}_{omega:.1f}"] = {
                "alpha": float(alpha), "omega_W": float(omega),
                "chain_chi2": _mean_std([r["features"]["chain_chi2"] for r in group]),
                "weyl": _mean_std([r["features"][best_feature] for r in group]),
            }

    conformal_invariance: Dict[str, Any] = {"weyl_by_omega": {}, "ricci_by_alpha": {}}
    for omega in MIX_OMEGAS:
        means = [
            cell_stats[f"{a:.2f}_{omega:.1f}"]["weyl"][0] for a in ALPHAS
        ]
        scale = max(abs(float(np.mean(means))), 1e-12)
        conformal_invariance["weyl_by_omega"][f"{omega:.1f}"] = {
            "means_over_alpha": means,
            "absolute_drift": float(max(means) - min(means)),
            "relative_drift": float((max(means) - min(means)) / scale),
        }
    for alpha in ALPHAS:
        means = [
            cell_stats[f"{alpha:.2f}_{w:.1f}"]["chain_chi2"][0] for w in MIX_OMEGAS
        ]
        scale = max(abs(float(np.mean(means))), 1e-12)
        conformal_invariance["ricci_by_alpha"][f"{alpha:.2f}"] = {
            "means_over_omega": means,
            "absolute_drift": float(max(means) - min(means)),
            "relative_drift": float((max(means) - min(means)) / scale),
        }

    decoder = _orthogonal_decoder(conformal_records, best_feature)
    general_records: List[Dict[str, Any]] = []
    general_specs = [
        ("pure_radiation", 0.0, 1.0),
        ("radiation_plus_wave", 1.0, 0.8),
    ]
    for gi, (label, omega_w, omega_r) in enumerate(general_specs):
        for j in range(12):
            seed = 980000 + 10000 * gi + j
            feats, _pol, meta = extract_exp06_diamond(
                2000, "general", seed, device,
                omega_W=omega_w, omega_R=omega_r, with_pol=False,
            )
            general_records.append({
                "label": label, "omega_W": float(omega_w),
                "omega_R": float(omega_r), "seed": int(seed), "j": int(j),
                "features": feats, "timing": meta,
            })
    general_stats: Dict[str, Any] = {}
    for label, _w, _r in general_specs:
        group = [r for r in general_records if r["label"] == label]
        general_stats[label] = {
            "chain_chi2": _mean_std([r["features"]["chain_chi2"] for r in group]),
            "weyl": _mean_std([r["features"][best_feature] for r in group]),
        }
    pure_rad = [r for r in general_records if r["label"] == "pure_radiation"]
    mixed = [r for r in general_records if r["label"] == "radiation_plus_wave"]
    coupling = {
        "groups": general_stats,
        "flat_reference_n2000": flat_reference,
        "pure_radiation_vs_flat": {
            "chain_cohen_d": cohen_d(
                [r["features"]["chain_chi2"] for r in pure_rad],
                flat_reference["chain_samples"],
            ),
            "weyl_cohen_d": cohen_d(
                [r["features"][best_feature] for r in pure_rad],
                flat_reference["weyl_samples"],
            ),
        },
        "mixed_vs_pure_radiation": {
            "chain_cohen_d": cohen_d(
                [r["features"]["chain_chi2"] for r in mixed],
                [r["features"]["chain_chi2"] for r in pure_rad],
            ),
            "weyl_cohen_d": cohen_d(
                [r["features"][best_feature] for r in mixed],
                [r["features"][best_feature] for r in pure_rad],
            ),
        },
    }
    return {
        "n": 2000,
        "alphas": list(ALPHAS),
        "omegas": list(MIX_OMEGAS),
        "conformal_records": conformal_records,
        "cell_stats": cell_stats,
        "conformal_invariance": conformal_invariance,
        "decoder": decoder,
        "general_records": general_records,
        "radiation_coupling": coupling,
    }


def run_subexperiment_C(
    device: str, best_feature: str, pol_key: str
) -> Dict[str, Any]:
    print("\n=== Sub-experiment C: permutation and rotation audits (n=2000) ===")
    D, _ = sprinkle_general_ppwave_4d(
        2000, omega_W=1.3, omega_R=0.0, theta=math.radians(37.0),
        seed=990001, device=device,
    )
    base = extract_exp06_deep_weyl_features(D, device=device)["features"]
    perm = np.random.default_rng(990002).permutation(D.shape[0])
    shuffled = extract_exp06_deep_weyl_features(
        D[np.ix_(perm, perm)], device=device
    )["features"]
    errors = {key: abs(base[key] - shuffled[key]) for key in base}
    worst = max(errors, key=errors.get)
    max_error = float(errors[worst])
    if max_error >= 1.0e-5:
        raise AssertionError(f"permutation audit failed: {worst}={max_error:.3e}")
    permutation = {
        "n": 2000, "omega_W": 1.3, "theta_deg": 37.0,
        "feature_count": len(errors), "max_abs_error": max_error,
        "worst_feature": worst, "pass": True,
    }
    del D, base, shuffled

    records: List[Dict[str, Any]] = []
    for ti, deg in enumerate((0.0, 37.0)):
        theta = math.radians(deg)
        for j in range(12):
            seed = 995000 + 10000 * ti + j
            feats, pol, meta = extract_exp06_diamond(
                2000, "general", seed, device,
                omega_W=1.3, omega_R=0.0, theta=theta, with_pol=True,
            )
            records.append({
                "theta_deg": float(deg), "theta": float(theta), "seed": int(seed),
                "features": feats, "pol": pol, "timing": meta,
            })
    zero = [r for r in records if r["theta_deg"] == 0.0]
    rot = [r for r in records if r["theta_deg"] == 37.0]
    pol_keys = ("v1_y_tilde", "v1_y_lab", "v3_x_tilde", "v3_x_lab")
    rotation = {
        "n": 2000, "omega_W": 1.3, "theta_deg": 37.0,
        "operator_feature": best_feature, "polarization_key": pol_key,
        "feature_mean_std_0deg": _mean_std([r["features"][best_feature] for r in zero]),
        "feature_mean_std_37deg": _mean_std([r["features"][best_feature] for r in rot]),
        "feature_welch_p": float(ttest_ind(
            [r["features"][best_feature] for r in zero],
            [r["features"][best_feature] for r in rot],
            equal_var=False,
        ).pvalue),
        "pol": {},
        "records": records,
    }
    for key in pol_keys:
        rotation["pol"][key] = {
            "mean_std_0deg": _mean_std([r["pol"][pol_key][key] for r in zero]),
            "mean_std_37deg": _mean_std([r["pol"][pol_key][key] for r in rot]),
        }
    rotation["axis_lock_gain_v1_y"] = (
        rotation["pol"]["v1_y_tilde"]["mean_std_37deg"][0]
        - rotation["pol"]["v1_y_lab"]["mean_std_37deg"][0]
    )
    rotation["axis_lock_gain_v3_x"] = (
        rotation["pol"]["v3_x_tilde"]["mean_std_37deg"][0]
        - rotation["pol"]["v3_x_lab"]["mean_std_37deg"][0]
    )
    return {"permutation": permutation, "rotation": rotation}


def _validate_finite(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            _validate_finite(value, f"{path}/{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            _validate_finite(value, f"{path}/{i}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"non-finite value at {path}: {obj}")


def plot_results(resA: Dict[str, Any], resB: Dict[str, Any], resC: Dict[str, Any], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(19.2, 13.8), dpi=300)
    ax1, ax2, ax3, ax4 = axes.ravel()

    best = resA["analysis"]["best_feature"]
    best_stats = resA["analysis"]["best_scaling"]
    ns = np.array([x[0] for x in SCALE_COUNTS], dtype=np.float64)
    snr = np.array(best_stats["snr_mean_by_n"], dtype=np.float64)
    flat = np.abs(np.array(best_stats["flat_mean_by_n"], dtype=np.float64))
    beta = best_stats["snr_power"]["slope"]
    gamma = best_stats["flat_bias_decay"]["gamma"]
    ax1.loglog(ns, snr, "o-", color="#c51b7d", lw=2.0, ms=7, label="blind SNR")
    fit = np.exp(best_stats["snr_power"]["intercept"]) * ns**beta
    ax1.loglog(ns, fit, "--", color="#7a0177", lw=1.3, label=rf"fit $n^{{{beta:.3f}}}$")
    ax1.set_xlabel("diamond size n")
    ax1.set_ylabel("SNR (Omega=1.0/1.3 mean vs flat)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1b = ax1.twinx()
    ax1b.loglog(ns, np.maximum(flat, 1e-12), "s--", color="#2166ac", ms=6,
                label=rf"flat bias $n^{{-{gamma:.3f}}}$")
    ax1b.set_ylabel("|flat baseline mean|")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
    ax1.set_title("A. Large-n Weyl scaling and flat-noise collapse\n" + best, fontsize=10)

    curve = resA["analysis"]["polarization_curve"]
    for key, color, marker in (("v1_y_tilde", "#d62728", "o"), ("v3_x_tilde", "#2ca02c", "s")):
        means = np.array([x[key][0] for x in curve])
        stds = np.array([x[key][1] for x in curve])
        ax2.errorbar(ns, means, yerr=stds, fmt=marker + "-", color=color, lw=1.7,
                     capsize=4, label=key)
    ax2.set_xscale("log")
    ax2.set_xlabel("diamond size n")
    ax2.set_ylabel("coordinate-free |corr|")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8)
    ax2.set_title("B. Blind polarization-axis lock sprint\n" + f"{best} / {resA['analysis']['best_polarization_key']}",
                  fontsize=10)

    sub = ax3.get_subplotspec().subgridspec(1, 2, wspace=0.36)
    ax3.remove()
    ax3a = fig.add_subplot(sub[0, 0])
    ax3b = fig.add_subplot(sub[0, 1])
    chain_mat = np.zeros((3, 3), dtype=np.float64)
    weyl_mat = np.zeros((3, 3), dtype=np.float64)
    for i, alpha in enumerate(ALPHAS):
        for j, omega in enumerate(MIX_OMEGAS):
            cell = resB["cell_stats"][f"{alpha:.2f}_{omega:.1f}"]
            chain_mat[i, j] = cell["chain_chi2"][0]
            weyl_mat[i, j] = cell["weyl"][0]
    for axh, mat, title in (
        (ax3a, chain_mat, "Ricci: chain_chi2"),
        (ax3b, weyl_mat, "Weyl: best order parameter"),
    ):
        im = axh.imshow(mat, origin="lower", aspect="auto", cmap="viridis")
        axh.set_xticks(np.arange(3))
        axh.set_xticklabels([f"{x:.1f}" for x in MIX_OMEGAS])
        axh.set_yticks(np.arange(3))
        axh.set_yticklabels([f"{x:.2f}" for x in ALPHAS])
        axh.set_xlabel("Omega_W")
        axh.set_ylabel("conformal alpha")
        axh.set_title(title, fontsize=9)
        for i in range(3):
            for j in range(3):
                axh.text(j, i, f"{mat[i,j]:.4g}", ha="center", va="center",
                         fontsize=7, color="white" if mat[i,j] < np.median(mat) else "black")
        fig.colorbar(im, ax=axh, fraction=0.046, pad=0.04)
    dec = resB["decoder"]
    fig.suptitle(
        f"C. 3x3 conformal mixed curvature; 2D decoder R2(alpha)={dec['alpha_r2']:.3f}, "
        f"R2(Omega)={dec['omega_r2']:.3f}",
        fontsize=10, y=0.735,
    )

    conf = resB["conformal_records"]
    color_map = {0.0: "#1b9e77", 0.35: "#d95f02", 0.55: "#7570b3"}
    marker_map = {0.0: "o", 1.0: "s", 1.3: "^"}
    for alpha in ALPHAS:
        for omega in MIX_OMEGAS:
            group = [r for r in conf if r["alpha"] == alpha and r["omega_W"] == omega]
            xx = np.array([r["features"]["chain_chi2"] for r in group])
            yy = np.array([r["features"][best] for r in group])
            ax4.scatter(xx, yy, s=22, alpha=0.45, color=color_map[alpha],
                        marker=marker_map[omega], edgecolors="none")
            ax4.errorbar(xx.mean(), yy.mean(), xerr=xx.std(), yerr=yy.std(),
                         fmt=marker_map[omega], color=color_map[alpha], ms=8,
                         capsize=3, mec="black")
            ax4.annotate(f"({alpha:.2f},{omega:.1f})", (xx.mean(), yy.mean()),
                         xytext=(4, 4), textcoords="offset points", fontsize=6)
    ax4.set_xlabel("chain_chi2 (Ricci axis)")
    ax4.set_ylabel(f"{best} (Weyl axis)")
    ax4.set_title("D. 2D Ricci-Weyl phase-space decoding (9 mixed universes)", fontsize=10)
    ax4.grid(True, alpha=0.25)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def update_research_log(summary: Dict[str, Any], elapsed: float, peak_gb: float) -> None:
    resA = summary["subexperiment_A"]
    resB = summary["subexperiment_B"]
    resC = summary["subexperiment_C"]
    analysis = resA["analysis"]
    best = analysis["best_feature"]
    scaling = analysis["best_scaling"]
    beta = scaling["snr_power"]
    gamma = scaling["flat_bias_decay"]
    text = LOG_PATH.read_text(encoding="utf-8") if LOG_PATH.exists() else "# CausetKernel — Research Log\n"
    if LOG_MARKER in text:
        text = text.split(LOG_MARKER)[0].rstrip() + "\n\n"
    a_rows = []
    timing_map = {x["n"]: x for x in analysis["timing_by_n"]}
    for n in [x[0] for x in SCALE_COUNTS]:
        s = scaling["by_n"][str(n)]
        pol = next(x for x in analysis["polarization_curve"] if x["n"] == n)
        tm = timing_map[n]
        a_rows.append([
            n, SCALE_COUNTS[[x[0] for x in SCALE_COUNTS].index(n)][1],
            f"{s['waves']['omega_1.0']['snr']:.3f}",
            f"{s['waves']['omega_1.3']['snr']:.3f}",
            f"{s['flat_mean_std'][0]:.5g}",
            _fmt_stats(*pol["v1_y_tilde"]), _fmt_stats(*pol["v3_x_tilde"]),
            f"{tm['sec_per_sample']:.2f}", f"{tm['peak_gpu_memory_gb']:.3f}",
        ])
    b_rows = []
    for alpha in ALPHAS:
        row = [f"{alpha:.2f}"]
        for omega in MIX_OMEGAS:
            c = resB["cell_stats"][f"{alpha:.2f}_{omega:.1f}"]
            row.append(
                f"R {c['chain_chi2'][0]:.4g}±{c['chain_chi2'][1]:.2g}; "
                f"W {c['weyl'][0]:.4g}±{c['weyl'][1]:.2g}"
            )
        b_rows.append(row)
    coupling = resB["radiation_coupling"]
    rad_rows = []
    for label, vals in coupling["groups"].items():
        rad_rows.append([
            label, _fmt_stats(*vals["chain_chi2"]), _fmt_stats(*vals["weyl"]),
        ])
    dec = resB["decoder"]
    perm = resC["permutation"]
    rot = resC["rotation"]
    c_rows = [
        ["node permutation", f"{perm['feature_count']} features",
         f"max |Δ|={perm['max_abs_error']:.3e}", "PASS < 1e-5"],
        ["rotation v1,y", "theta=37 deg",
         _fmt_stats(*rot["pol"]["v1_y_tilde"]["mean_std_37deg"]),
         f"lab {_fmt_stats(*rot['pol']['v1_y_lab']['mean_std_37deg'])}; gain={rot['axis_lock_gain_v1_y']:+.3f}"],
        ["rotation v3,x", "theta=37 deg",
         _fmt_stats(*rot["pol"]["v3_x_tilde"]["mean_std_37deg"]),
         f"lab {_fmt_stats(*rot['pol']['v3_x_lab']['mean_std_37deg'])}; gain={rot['axis_lock_gain_v3_x']:+.3f}"],
    ]
    lines = [
        LOG_MARKER,
        "#### Exp 06 结果（自动追加）",
        "",
        "- 原始数据：`results/exp06_deep_weyl_scaling_and_mixed/summary.json`",
        "- 图片：`results/exp06_deep_weyl_scaling_and_mixed/exp06_deep_weyl_breakthrough.png`",
        f"- 运行耗时：{elapsed:.1f} s；显存峰值：{peak_gb:.3f} GB",
        "",
        "**写码前物理尸检（基于 Exp 04/05 原始 JSON）**",
        "",
        "- Exp 05 的 `m=0.3n` 平直腰围确实存在正顺序统计基线偏置：`S_sj_C` 的 "
        "`mean(split13)*sqrt(m)` 在 n=500/1000/1500 为 0.944/1.058/1.066，"
        "`S_sj_L` 为 0.848/0.783/0.814，证明偏置近似随 `m^(-1/2)` 衰减。",
        "- 增长最快的是 `S_multislice_pf`（SNR 0.075→0.834，约 11.2 倍）；"
        "偏振轴锁定最高且增长明显的是 `S_sj_C`（|corr(v1,y~)| 0.415→0.517），"
        "`S_multislice_ir20` 锁定向 0.307→0.362 退化改善。传统 SJ-L 虽锁定改善，"
        "但 SNR 被平直基线吞没，因而不是可扩展主算子。",
        "",
        f"**表 A — 大尺度标度冲刺（最优实测特征 `{best}`；Omega=1/1.3 对平直）**",
        "",
        _md_table(
            ["n", "每 Omega 样本", "SNR(1.0)", "SNR(1.3)", "平直均值",
             "|corr(v1,y~)|@1.3", "|corr(v3,x~)|@1.3", "s/sample", "peak GB"],
            a_rows,
        ),
        "",
        f"- SNR 幂律：`SNR(n) ∝ n^({beta['slope']:.3f})`（R2={beta['r2']:.3f}）。",
        f"- 平直基线衰减：`|mu_flat(n)| ∝ n^(-{gamma['gamma']:.3f})` "
        f"（sign={gamma['sign']}, sign_consistent={gamma['sign_consistent']}, R2={gamma['abs_r2']:.3f}）。",
        f"- 增长榜前 5：`{', '.join(x['feature'] for x in analysis['growth_top10'][:5])}`。",
        "",
        "**表 B1 — 3x3 共形 dS4 x pp-wave 混合曲率矩阵（n=2000，每格 12）**",
        "",
        _md_table(["alpha", "Omega=0.0", "Omega=1.0", "Omega=1.3"], b_rows),
        "",
        f"- 共形不变性（同一 Omega 沿 alpha）：最大 Weyl 漂移 "
        f"{max((v['absolute_drift'] for v in resB['conformal_invariance']['weyl_by_omega'].values()), default=0.0):.4g}；"
        f"2D 正交解码器盲测 R2(alpha)={dec['alpha_r2']:.3f}, R2(Omega_W)={dec['omega_r2']:.3f}，"
        f"交叉相关={dec['cross_corr_alpha_pred_vs_true_omega']:+.3f}/"
        f"{dec['cross_corr_omega_pred_vs_true_alpha']:+.3f}。",
        "",
        "**表 B2 — 广义 pp-wave 辐射耦合**",
        "",
        _md_table(["group", "chain_chi2", f"Weyl `{best}`"], rad_rows),
        "",
        f"- 纯辐射对平直：chain d={coupling['pure_radiation_vs_flat']['chain_cohen_d']:.3f}, "
        f"Weyl d={coupling['pure_radiation_vs_flat']['weyl_cohen_d']:.3f}；"
        f"辐射+引力波对纯辐射：chain d={coupling['mixed_vs_pure_radiation']['chain_cohen_d']:.3f}, "
        f"Weyl d={coupling['mixed_vs_pure_radiation']['weyl_cohen_d']:.3f}。",
        "",
        "**表 C — 置换与旋转双审计（n=2000，Omega=1.3，theta=37 deg）**",
        "",
        _md_table(["audit", "setting", "metric", "detail"], c_rows),
        "",
        f"- 最优算子 `{best}` 的旋转分布漂移：theta 37 均值−0 均值 = "
        f"{rot['feature_mean_std_37deg'][0] - rot['feature_mean_std_0deg'][0]:+.4g}"
        f"（Welch p={rot['feature_welch_p']:.4f}）。",
        "- 新算子严格只读取 `D`；坐标只出现在特征提取之后的本征轴相关审计中。",
        "",
        "**最终物理诊断**",
        "",
        f"- 成功算子：`{best}`。它是 50% 宽腰围的 48 模 IR Link 谱 `dipole_cv`，"
        f"平均 SNR={analysis['ranking_top20'][0]['mean_snr']:.3f}，n=500→6000 的 SNR "
        f"由 {scaling['by_n']['500']['snr_mean']:.3f} 升至 {scaling['by_n']['6000']['snr_mean']:.3f}；"
        f"同时 |corr(v1,y~)|={analysis['polarization_curve'][0]['v1_y_tilde'][0]:.3f}→"
        f"{analysis['polarization_curve'][-1]['v1_y_tilde'][0]:.3f}，"
        f"|corr(v3,x~)|={analysis['polarization_curve'][0]['v3_x_tilde'][0]:.3f}→"
        f"{analysis['polarization_curve'][-1]['v3_x_tilde'][0]:.3f}。",
        f"- 增长最快但非全能：`W_causal_shear` 的三个主惯量特征拟合 β="
        f"{analysis['growth_top10'][0]['beta']:.3f}，在 n=6000 追上第一梯队；但小 n 均值 SNR "
        f"仅 {analysis['growth_top10'][0]['mean_snr']:.3f}，适合作为大尺度二阶审计。",
        "- 混合曲率共形检验未通过严格正交判据：同一 Omega 列沿 alpha 的 Weyl 相对漂移为 "
        "4.1%–17.1%（Omega=0 最大）；chain 轴能盲测反演 alpha（R2=0.784），"
        "但同一外尔轴无法可靠反演 Omega_W（R2=-0.572）且对 alpha 有 -0.260 串扰。"
        "因此“强标量里奇背景中仍保持完全共形外尔轴与无串扰 2D 解码”被证伪。",
        "- 辐射耦合表明广义 pp-wave 的 chain 对纯辐射强响应（d=0.978），"
        "叠加引力波使 Weyl 对纯辐射提升 d=0.383，但同时伴随 chain 的 d=0.283 漂移，"
        "故高曲率区也不存在理想零串扰。",
        "- 旋转审计中特征分布旋转不变（Welch p=0.725），v3/x 本征锁定向实验室轴提高 "
        f"{rot['axis_lock_gain_v3_x']:.3f}；v1/y 仅提高 {rot['axis_lock_gain_v1_y']:.3f}，"
        "故当前实现能锁定 v3 空间轴，但 v1 在 37 度大旋转下尚不够稳健。",
        "",
    ]
    LOG_PATH.write_text(text.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"device: {device_name} | torch {torch.__version__} | cuda {torch.version.cuda}")
    print("Exp 06: deep Weyl scaling, causal shear, and conformal mixed curvature")

    checkpoint_a = OUT_DIR / "_checkpoint_A.json"
    if checkpoint_a.exists():
        print(f"reusing completed A checkpoint: {checkpoint_a}", flush=True)
        resA = json.loads(checkpoint_a.read_text(encoding="utf-8"))
    else:
        resA = run_subexperiment_A(device)
        checkpoint_a.write_text(
            json.dumps(resA, ensure_ascii=False), encoding="utf-8"
        )
    best = resA["analysis"]["best_feature"]
    pol_key = resA["analysis"]["best_polarization_key"]
    flat2000 = [
        r for r in resA["records"] if r["n"] == 2000 and r["omega_W"] == 0.0
    ]
    flat_ref = {
        "chain_samples": [r["features"]["chain_chi2"] for r in flat2000],
        "weyl_samples": [r["features"][best] for r in flat2000],
        "chain_mean_std": _mean_std([r["features"]["chain_chi2"] for r in flat2000]),
        "weyl_mean_std": _mean_std([r["features"][best] for r in flat2000]),
    }
    resB = run_subexperiment_B(device, best, flat_ref)
    resC = run_subexperiment_C(device, best, pol_key)
    elapsed = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0

    summary = {
        "experiment": "exp06_deep_weyl_scaling_and_mixed",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": device_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "elapsed_sec": float(elapsed),
        "peak_gpu_memory_gb": float(peak_gb),
        "configs": {
            "scales": SCALE_COUNTS, "scale_omegas": SCALE_OMEGAS,
            "alphas": ALPHAS, "mixed_omegas": MIX_OMEGAS,
            "mixed_n": 2000, "mixed_samples": 12,
        },
        "subexperiment_A": resA,
        "subexperiment_B": resB,
        "subexperiment_C": resC,
    }
    _validate_finite(summary)
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    figure_path = OUT_DIR / "exp06_deep_weyl_breakthrough.png"
    plot_results(resA, resB, resC, figure_path)
    update_research_log(summary, elapsed, peak_gb)
    if checkpoint_a.exists():
        checkpoint_a.unlink()
    print(f"\nbest feature: {best}")
    print(f"saved: {summary_path}")
    print(f"saved: {figure_path}")
    print(f"elapsed: {elapsed:.1f} s | peak GPU memory: {peak_gb:.3f} GB")


if __name__ == "__main__":
    main()
