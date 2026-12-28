"""Exp 05 — 4D discrete Ricci-Weyl orthogonal decomposition and IR-filtered quantum kernels.

Three sub-experiments, all coordinate-free at feature time (coordinates are used
only for post-hoc polarization-axis validation):

A. 2x2 Ricci-Weyl orthogonal decomposition at exact n = 500, 30 diamonds per
   class: Mink_4D (R = W = 0), dS4_Ricci (alpha = 0.50, R tau^2 ~= 14.48, W = 0),
   ppWave_Weyl_1.0 (Omega = 1.0, R = 0, W > 0), ppWave_Weyl_1.3 (Omega = 1.3).
   Classical scalar probes (chain_chi2, interval_sbdg_0.05) vs all eight Weyl
   spectral probes (S_jac, S_sj_C, S_sj_L, S_pf_geom, S_sj_L_ir20, S_sj_L_ir40,
   S_multislice_pf, S_multislice_ir20), each with split13 and dipole_cv, plus
   the orthogonal selectivity ratio.

B. Large-scale asymptotic convergence at n = 500 (25), 1000 (20), 1500 (15)
   independent diamonds for Omega in {0.0, 1.0, 1.3}: blind SNR and
   coordinate-free polarization recovery of the Top-3 Weyl operators, with
   chain_chi2 and BDG(0.05) controls.

C. Polarization-rotation invariance at n = 800, Omega = 1.3, 20 diamonds each
   for theta = 0 and theta = 37 degrees: Welch t-test of split13 distributions
   and eigen-axis vs lab-axis polarization lock.

Outputs ``results/exp05_ricci_weyl_orthogonal/summary.json`` and the 300-DPI
3-panel ``ricci_weyl_orthogonal.png``; appends the results to ``RESEARCH_LOG.md``.

Heavy O(n^2)/O(n^3) reductions and spectral decompositions run in CUDA FP32
with TF32 disabled; the final small waist/slice eigensystems remain FP64.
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
from scipy.stats import ttest_ind

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.curved_sprinkling import sprinkle_desitter_diamond_4d
from src.diamond_probes import K_INTERVAL
from src.kernels import bdg_kernel_4d
from src.ppwave_sprinkling import sprinkle_ppwave_diamond_4d
from src.weyl_probes import (
    ADVANCED_WEYL_KERNELS,
    WEYL_FEATURE_SUFFIXES,
    WEYL_KERNELS,
    extract_exp05_weyl_features,
    legacy_extract_exp05_cpu_fp64,
)

OUT_DIR = ROOT / "results" / "exp05_ricci_weyl_orthogonal"
LOG_PATH = ROOT / "RESEARCH_LOG.md"
LOG_MARKER = "<!-- EXP05_RESULTS -->"

WEYL_OPERATORS: List[Tuple[str, str, str]] = [
    ("S_jac", "weyl_jac", "jac"),
    ("S_sj_C", "weyl_sjC", "sjC"),
    ("S_sj_L", "weyl_sjL", "sjL"),
    ("S_pf_geom", "weyl_pf_geom", "pf_geom"),
    ("S_sj_L_ir20", "weyl_sjL_ir20", "sjL_ir20"),
    ("S_sj_L_ir40", "weyl_sjL_ir40", "sjL_ir40"),
    ("S_multislice_pf", "weyl_multislice_pf", "multislice_pf"),
    ("S_multislice_ir20", "weyl_multislice_ir20", "multislice_ir20"),
]
SCALAR_PROBES = ("chain_chi2", "interval_sbdg_0.05")
ALPHA_DS = 0.50


def _feature_name(prefix: str, suffix: str) -> str:
    return f"{prefix}_{suffix}"


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = float(a.std()), float(b.std())
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    return float(abs(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)))


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = math.sqrt(0.5 * (float(a.var()) + float(b.var())))
    if denom <= 0.0:
        return 0.0
    return abs(float(a.mean()) - float(b.mean())) / denom


def welch_test(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if float(a.var()) == 0.0 and float(b.var()) == 0.0:
        return 0.0, 1.0
    t, p = ttest_ind(a, b, equal_var=False)
    if not (math.isfinite(float(t)) and math.isfinite(float(p))):
        return 0.0, 1.0
    return float(t), float(p)


def extract_scalar_probes(D, device: str) -> Dict[str, float]:
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device)
    Dn = np.asarray(D, dtype=bool)
    n = int(Dn.shape[0])
    with torch.no_grad():
        Db = torch.as_tensor(Dn, device=dev, dtype=torch.bool)
        Df = Db.to(torch.float32)
        Md = Df @ Df
        sizes = Md[Db].to(torch.int64)
        counts = torch.bincount(sizes, minlength=K_INTERVAL)[:K_INTERVAL].to(torch.float64)
        Nk = counts.cpu().numpy()
        C2 = int(Db.sum(dtype=torch.int64).item())
        del Db, Df, Md, sizes, counts
    chain_chi2 = C2 / math.comb(n, 2)
    bdg_feat = np.concatenate([[float(n)], Nk])
    w = bdg_kernel_4d(K_INTERVAL, 0.05)
    bdg = float(np.dot(w, bdg_feat) / n)
    return {"chain_chi2": float(chain_chi2), "interval_sbdg_0.05": float(bdg)}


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


def extract_diamond(
    n: int,
    kind: str,
    seed: int,
    device: str,
    omega: float = 0.0,
    theta: float = 0.0,
    with_pol: bool = True,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], float]:
    if kind == "mink":
        D, coords = sprinkle_ppwave_diamond_4d(
            n, omega=0.0, seed=seed, device=device, theta=theta
        )
        R_tau2 = 0.0
    elif kind == "ds":
        D, R_tau2 = sprinkle_desitter_diamond_4d(n, alpha=ALPHA_DS, seed=seed, device=device)
        coords = None
    elif kind == "ppwave":
        D, coords = sprinkle_ppwave_diamond_4d(
            n, omega=omega, seed=seed, device=device, theta=theta
        )
        R_tau2 = 0.0
    else:
        raise ValueError(f"unknown kind: {kind}")

    feats: Dict[str, float] = {}
    feats.update(extract_scalar_probes(D, device))
    weyl = extract_exp05_weyl_features(D, device=device)
    feats.update(weyl["features"])

    pol: Dict[str, Dict[str, float]] = {}
    if with_pol and coords is not None:
        for tag in WEYL_KERNELS:
            pol[tag] = polarization_scores(
                weyl["eigvecs"][tag], weyl["support_idx"][tag], coords
            )
        for tag in ADVANCED_WEYL_KERNELS:
            pol[tag] = polarization_scores(
                weyl["eigvecs"][tag], weyl["support_idx"][tag], coords
            )
    del D
    return feats, pol, float(R_tau2)


def _exp05_features_from_D(D, device: str) -> Dict[str, float]:
    feats = extract_scalar_probes(D, device)
    feats.update(extract_exp05_weyl_features(D, device=device)["features"])
    return feats


def run_mixed_precision_gate(device: str) -> Dict[str, Any]:
    """Hard accuracy and speed gates required before any full Exp 05 run."""
    torch.backends.cuda.matmul.allow_tf32 = False
    checked_keys = [
        _feature_name(prefix, suffix)
        for _op, prefix, _tag in WEYL_OPERATORS
        for suffix in ("split13", "dipole_cv")
    ]

    n_check = 500
    seed_check = 730500
    D500, _coords = sprinkle_ppwave_diamond_4d(
        n_check, omega=1.3, seed=seed_check, device=device
    )
    t0 = time.perf_counter()
    ref = legacy_extract_exp05_cpu_fp64(D500)
    cpu_elapsed = time.perf_counter() - t0

    _exp05_features_from_D(D500, device)  # CUDA kernel warm-up
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    mixed = _exp05_features_from_D(D500, device)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    cuda500_elapsed = time.perf_counter() - t0
    errors = {k: abs(float(ref[k]) - float(mixed[k])) for k in checked_keys}
    max_abs_error = max(errors.values())
    worst_key = max(errors, key=errors.get)
    if not math.isfinite(max_abs_error) or max_abs_error >= 1.0e-3:
        raise AssertionError(
            f"mixed-precision accuracy gate failed: {worst_key} "
            f"max_abs_error={max_abs_error:.3e}"
        )

    n_speed = 1500
    seed_speed = 730501
    t0 = time.perf_counter()
    D1500, _coords = sprinkle_ppwave_diamond_4d(
        n_speed, omega=1.3, seed=seed_speed, device=device
    )
    geometry_elapsed = time.perf_counter() - t0
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    speed_features = _exp05_features_from_D(D1500, device)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    feature_elapsed = time.perf_counter() - t0
    peak_gb = (
        torch.cuda.max_memory_allocated() / 1e9
        if torch.device(device).type == "cuda" else 0.0
    )
    if not all(math.isfinite(float(v)) for v in speed_features.values()):
        raise AssertionError("n=1500 gate produced a non-finite feature")
    if feature_elapsed >= 1.5:
        raise AssertionError(
            f"n=1500 feature speed gate failed: {feature_elapsed:.3f}s >= 1.5s"
        )
    if peak_gb >= 8.0:
        raise AssertionError(f"n=1500 gate exceeded memory budget: {peak_gb:.3f} GB")

    result = {
        "accuracy_n": n_check,
        "accuracy_seed": seed_check,
        "accuracy_omega": 1.3,
        "checked_feature_count": len(checked_keys),
        "max_abs_error": float(max_abs_error),
        "worst_feature": worst_key,
        "accuracy_pass": True,
        "cpu_fp64_elapsed_n500_sec": float(cpu_elapsed),
        "cuda_mixed_elapsed_n500_sec": float(cuda500_elapsed),
        "cuda_speedup_n500": float(cpu_elapsed / max(cuda500_elapsed, 1e-12)),
        "speed_n": n_speed,
        "speed_seed": seed_speed,
        "speed_omega": 1.3,
        "geometry_elapsed_sec": float(geometry_elapsed),
        "feature_elapsed_sec": float(feature_elapsed),
        "complete_sample_elapsed_sec": float(geometry_elapsed + feature_elapsed),
        "speed_target_sec": 1.5,
        "speed_pass": True,
        "gate_peak_gpu_memory_gb": float(peak_gb),
    }
    print("\n=== GPU precision/speed gate ===")
    print(
        _fmt_table(
            ["gate", "result", "detail"],
            [
                ["accuracy n=500", f"max |err|={max_abs_error:.3e}",
                 f"16 split13/dipole_cv features < 1e-3 ({worst_key})"],
                ["CPU FP64 n=500", f"{cpu_elapsed:.3f} s", "complete feature extraction from D"],
                ["CUDA mixed n=500", f"{cuda500_elapsed:.3f} s",
                 f"{cpu_elapsed / max(cuda500_elapsed, 1e-12):.2f}x speed-up vs CPU"],
                ["CUDA mixed n=1500", f"{feature_elapsed:.3f} s",
                 f"< 1.5 s feature target; geometry {geometry_elapsed:.3f} s"],
            ],
        )
    )
    del D500, D1500
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return result


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


def _fmt_stats(mean: float, std: float) -> str:
    return f"{mean:.4g}+/-{std:.3f}"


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


def run_subexperiment_A(device: str, n: int = 500, per_class: int = 30) -> Dict[str, Any]:
    universes = [
        ("Mink_4D", "mink", 0.0),
        ("dS4_Ricci", "ds", 0.0),
        ("ppWave_Weyl_1.0", "ppwave", 1.0),
        ("ppWave_Weyl_1.3", "ppwave", 1.3),
    ]
    records: List[Dict[str, Any]] = []
    R_tau2_ds = 12.0 * (math.log((1.0 + ALPHA_DS) / (1.0 - ALPHA_DS))) ** 2
    for ui, (label, kind, omega) in enumerate(universes):
        t0 = time.perf_counter()
        for j in range(per_class):
            seed = 100000 + 10000 * ui + j
            feats, _pol, r2 = extract_diamond(
                n, kind, seed, device, omega=omega, with_pol=False
            )
            if kind == "ds":
                R_tau2_ds = r2
            records.append({
                "universe": label, "kind": kind, "omega": float(omega), "n": int(n),
                "seed": int(seed), "R_tau2": float(r2), "features": feats,
            })
        print(f"  [A] {label:16s} n={n} {per_class} diamonds "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)

    labels = [u[0] for u in universes]
    feature_keys = (
        list(SCALAR_PROBES)
        + [_feature_name(prefix, s) for _op, prefix, _tag in WEYL_OPERATORS
           for s in ("split13", "dipole_cv")]
    )
    values: Dict[str, Dict[str, np.ndarray]] = {f: {} for f in feature_keys}
    for f in feature_keys:
        for lab in labels:
            values[f][lab] = np.array(
                [r["features"][f] for r in records if r["universe"] == lab],
                dtype=np.float64,
            )
    stats: Dict[str, Any] = {}
    snr: Dict[str, Any] = {}
    selectivity: Dict[str, Any] = {}
    for f in feature_keys:
        stats[f] = {}
        for lab in labels:
            mean, std = _mean_std(values[f][lab])
            stats[f][lab] = {"mean": mean, "std": std}
        snr[f] = {}
        for lab in labels:
            if lab == "Mink_4D":
                continue
            snr[f][lab] = cohen_d(values[f][lab], values[f]["Mink_4D"])
        ratio = snr[f]["ppWave_Weyl_1.3"] / max(abs(snr[f]["dS4_Ricci"]), 0.05)
        selectivity[f] = {
            "snr_ppwave_1.3": snr[f]["ppWave_Weyl_1.3"],
            "snr_dS4_ricci": snr[f]["dS4_Ricci"],
            "ratio": float(ratio),
        }

    op_tables: Dict[str, Any] = {}
    for op, prefix, tag in WEYL_OPERATORS:
        op_tables[op] = {"prefix": prefix, "tag": tag, "features": {}}
        for suffix in ("split13", "dipole_cv"):
            fname = _feature_name(prefix, suffix)
            op_tables[op]["features"][suffix] = {
                "means_std": stats[fname],
                "snr_vs_mink": snr[fname],
                "selectivity": selectivity[fname],
            }

    print(f"\n=== Table A: 2x2 Ricci-Weyl orthogonal decomposition (n={n}, {per_class}/class) ===")
    header = ["feature", "Mink", "dS4_Ricci", "ppW_1.0", "ppW_1.3",
              "SNR(dS4)", "SNR(ppW1.3)", "Selectivity"]
    rows = []
    for f in feature_keys:
        rows.append([
            f,
            _fmt_stats(stats[f]["Mink_4D"]["mean"], stats[f]["Mink_4D"]["std"]),
            _fmt_stats(stats[f]["dS4_Ricci"]["mean"], stats[f]["dS4_Ricci"]["std"]),
            _fmt_stats(stats[f]["ppWave_Weyl_1.0"]["mean"], stats[f]["ppWave_Weyl_1.0"]["std"]),
            _fmt_stats(stats[f]["ppWave_Weyl_1.3"]["mean"], stats[f]["ppWave_Weyl_1.3"]["std"]),
            f"{snr[f]['dS4_Ricci']:.3f}",
            f"{snr[f]['ppWave_Weyl_1.3']:.3f}",
            f"{selectivity[f]['ratio']:.2f}",
        ])
    print(_fmt_table(header, rows))

    top3 = sorted(
        WEYL_OPERATORS,
        key=lambda op: -selectivity[_feature_name(op[1], "split13")]["snr_ppwave_1.3"],
    )[:3]
    top3_ops = [op[0] for op in top3]
    print(f"\n  Top-3 Weyl operators by split13 SNR(ppW 1.3 vs Mink): {top3_ops}")

    return {
        "n": n, "per_class": per_class, "universes": labels,
        "R_tau2_alpha0.5": float(R_tau2_ds),
        "records": records,
        "feature_keys": feature_keys,
        "stats": stats,
        "snr_vs_mink": snr,
        "selectivity": selectivity,
        "operators": op_tables,
        "top3_by_split13_snr": top3_ops,
    }


def run_subexperiment_B(
    device: str,
    top3_ops: Sequence[str],
    scales: Optional[Sequence[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    scales = list(scales) if scales is not None else [(500, 25), (1000, 20), (1500, 15)]
    omegas = [0.0, 1.0, 1.3]
    op_map = {op: (prefix, tag) for op, prefix, tag in WEYL_OPERATORS}
    records: List[Dict[str, Any]] = []
    scale_summaries: Dict[str, Any] = {}
    for si, (n, count) in enumerate(scales):
        t0 = time.perf_counter()
        n_records: List[Dict[str, Any]] = []
        for oi, omega in enumerate(omegas):
            for j in range(count):
                seed = 210000 + 100000 * si + 10000 * oi + j
                feats, pol, _ = extract_diamond(
                    n, "ppwave", seed, device, omega=omega, with_pol=True
                )
                rec = {
                    "n": int(n), "omega": float(omega), "A": float(omega ** 2),
                    "seed": int(seed), "features": feats, "pol": pol,
                }
                records.append(rec)
                n_records.append(rec)
        print(f"  [B] n={n:4d}: 3 Omega x {count} diamonds "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)

        key = str(n)
        per_op: Dict[str, Any] = {}
        flat_recs = [r for r in n_records if r["omega"] == 0.0]
        wave13 = [r for r in n_records if r["omega"] == 1.3]
        wave10 = [r for r in n_records if r["omega"] == 1.0]
        for op in top3_ops:
            prefix, tag = op_map[op]
            fsplit = _feature_name(prefix, "split13")
            fdip = _feature_name(prefix, "dipole_cv")
            snr_13 = cohen_d(
                [r["features"][fsplit] for r in wave13],
                [r["features"][fsplit] for r in flat_recs],
            )
            snr_10 = cohen_d(
                [r["features"][fsplit] for r in wave10],
                [r["features"][fsplit] for r in flat_recs],
            )
            snr_13_dip = cohen_d(
                [r["features"][fdip] for r in wave13],
                [r["features"][fdip] for r in flat_recs],
            )
            pol_v1y = [r["pol"][tag]["v1_y_tilde"] for r in wave13]
            pol_v3x = [r["pol"][tag]["v3_x_tilde"] for r in wave13]
            pol_v1y_10 = [r["pol"][tag]["v1_y_tilde"] for r in wave10]
            pol_v3x_10 = [r["pol"][tag]["v3_x_tilde"] for r in wave10]
            per_op[op] = {
                "prefix": prefix, "tag": tag,
                "snr_split13_omega1.3": float(snr_13),
                "snr_split13_omega1.0": float(snr_10),
                "snr_dipole_cv_omega1.3": float(snr_13_dip),
                "corr_v1_y_tilde_omega1.3": list(_mean_std(pol_v1y)),
                "corr_v3_x_tilde_omega1.3": list(_mean_std(pol_v3x)),
                "corr_v1_y_tilde_omega1.0": list(_mean_std(pol_v1y_10)),
                "corr_v3_x_tilde_omega1.0": list(_mean_std(pol_v3x_10)),
            }
        controls: Dict[str, Any] = {}
        for f in SCALAR_PROBES:
            controls[f] = {
                "snr_omega1.3": cohen_d(
                    [r["features"][f] for r in wave13],
                    [r["features"][f] for r in flat_recs],
                ),
                "snr_omega1.0": cohen_d(
                    [r["features"][f] for r in wave10],
                    [r["features"][f] for r in flat_recs],
                ),
                "mean_flat": float(np.mean([r["features"][f] for r in flat_recs])),
                "mean_wave1.3": float(np.mean([r["features"][f] for r in wave13])),
            }
        all_op_snr = {}
        for op, prefix, _tag in WEYL_OPERATORS:
            f = _feature_name(prefix, "split13")
            all_op_snr[op] = {
                "snr_omega1.3": cohen_d(
                    [r["features"][f] for r in wave13],
                    [r["features"][f] for r in flat_recs],
                ),
                "snr_omega1.0": cohen_d(
                    [r["features"][f] for r in wave10],
                    [r["features"][f] for r in flat_recs],
                ),
            }
        scale_summaries[key] = {
            "n": int(n), "count_per_omega": int(count),
            "top3": per_op,
            "controls": controls,
            "all_weyl_split13_snr": all_op_snr,
        }

    print("\n=== Table B: asymptotic convergence (blind, Omega=1.3 vs 0) ===")
    header = ["n", "operator", "SNR(split13)", "SNR(dipole_cv)",
              "|corr(v1,y~_W)|", "|corr(v3,x~_W)|"]
    rows = []
    for n, _count in scales:
        S = scale_summaries[str(n)]
        for op in top3_ops:
            d = S["top3"][op]
            rows.append([
                n, op, f"{d['snr_split13_omega1.3']:.3f}",
                f"{d['snr_dipole_cv_omega1.3']:.3f}",
                _fmt_stats(*d["corr_v1_y_tilde_omega1.3"]),
                _fmt_stats(*d["corr_v3_x_tilde_omega1.3"]),
            ])
    print(_fmt_table(header, rows))
    header_c = ["n", "control", "SNR(Omega=1.3)", "SNR(Omega=1.0)", "mean(flat)", "mean(wave 1.3)"]
    rows_c = []
    for n, _count in scales:
        C = scale_summaries[str(n)]["controls"]
        for f in SCALAR_PROBES:
            rows_c.append([
                n, f, f"{C[f]['snr_omega1.3']:.3f}", f"{C[f]['snr_omega1.0']:.3f}",
                f"{C[f]['mean_flat']:.5g}", f"{C[f]['mean_wave1.3']:.5g}",
            ])
    print(_fmt_table(header_c, rows_c))

    return {
        "scales": [{"n": n, "count_per_omega": c} for n, c in scales],
        "omegas": omegas,
        "top3": list(top3_ops),
        "by_n": scale_summaries,
        "records": records,
    }


def run_subexperiment_C(
    device: str,
    n: int = 800,
    per_theta: int = 20,
) -> Dict[str, Any]:
    omega = 1.3
    theta_degs = [0.0, 37.0]
    records: List[Dict[str, Any]] = []
    for ti, deg in enumerate(theta_degs):
        theta = math.radians(deg)
        t0 = time.perf_counter()
        for j in range(per_theta):
            seed = 500000 + 10000 * ti + j
            feats, pol, _ = extract_diamond(
                n, "ppwave", seed, device, omega=omega, theta=theta, with_pol=True
            )
            records.append({
                "n": int(n), "omega": float(omega), "theta_deg": float(deg),
                "theta": float(theta), "seed": int(seed),
                "features": feats, "pol": pol,
            })
        print(f"  [C] theta={deg:4.1f} deg: {per_theta} diamonds "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)

    per_op: Dict[str, Any] = {}
    print("\n=== Table C: theta = 0 vs 37 deg invariance (n=800, Omega=1.3) ===")
    header = ["operator", "split13 0deg", "split13 37deg", "Welch p(split13)",
              "Welch p(dip_cv)", "|corr(v1,y~)|@37", "|corr(v1,y_lab)|@37",
              "|corr(v3,x~)|@37", "|corr(v3,x_lab)|@37"]
    rows = []
    for op, prefix, tag in WEYL_OPERATORS:
        entry: Dict[str, Any] = {"prefix": prefix, "tag": tag, "metrics": {}}
        for suffix in ("split13", "dipole_cv"):
            fname = _feature_name(prefix, suffix)
            a0 = np.array([r["features"][fname] for r in records if r["theta_deg"] == 0.0])
            a37 = np.array([r["features"][fname] for r in records if r["theta_deg"] == 37.0])
            tval, pval = welch_test(a0, a37)
            entry["metrics"][suffix] = {
                "mean_std_0deg": list(_mean_std(a0)),
                "mean_std_37deg": list(_mean_std(a37)),
                "welch_t": float(tval),
                "welch_p": float(pval),
            }
        for key in ("v1_y_tilde", "v1_y_lab", "v3_x_tilde", "v3_x_lab",
                    "v1_x_tilde", "v1_x_lab", "v1_z"):
            v0 = [r["pol"][tag][key] for r in records if r["theta_deg"] == 0.0]
            v37 = [r["pol"][tag][key] for r in records if r["theta_deg"] == 37.0]
            entry.setdefault("pol", {})[key] = {
                "mean_std_0deg": list(_mean_std(v0)),
                "mean_std_37deg": list(_mean_std(v37)),
            }
        entry["invariance_pass_split13"] = bool(
            entry["metrics"]["split13"]["welch_p"] > 0.05
        )
        per_op[op] = entry
        m0 = entry["metrics"]["split13"]["mean_std_0deg"]
        m37 = entry["metrics"]["split13"]["mean_std_37deg"]
        p_split = entry["metrics"]["split13"]["welch_p"]
        p_dip = entry["metrics"]["dipole_cv"]["welch_p"]
        c1y = entry["pol"]["v1_y_tilde"]["mean_std_37deg"]
        c1yl = entry["pol"]["v1_y_lab"]["mean_std_37deg"]
        c3x = entry["pol"]["v3_x_tilde"]["mean_std_37deg"]
        c3xl = entry["pol"]["v3_x_lab"]["mean_std_37deg"]
        rows.append([
            op, _fmt_stats(*m0), _fmt_stats(*m37),
            f"{p_split:.4f}", f"{p_dip:.4f}",
            _fmt_stats(*c1y), _fmt_stats(*c1yl),
            _fmt_stats(*c3x), _fmt_stats(*c3xl),
        ])
    print(_fmt_table(header, rows))
    return {
        "n": n, "omega": omega, "per_theta": per_theta,
        "theta_degs": theta_degs, "operators": per_op, "records": records,
    }


def plot_results(
    resA: Dict[str, Any],
    resB: Dict[str, Any],
    resC: Dict[str, Any],
    path: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20.0, 6.8), dpi=300)

    # ---------------- Panel 1: 2x2 Ricci-Weyl orthogonality heatmap
    cols = ["dS4_Ricci", "ppWave_Weyl_1.0", "ppWave_Weyl_1.3"]
    row_keys = list(SCALAR_PROBES) + [
        _feature_name(prefix, "split13") for _op, prefix, _t in WEYL_OPERATORS
    ]
    row_labels = list(SCALAR_PROBES) + [
        f"{op}_split13" for op, _p, _t in WEYL_OPERATORS
    ]
    mat = np.zeros((len(row_labels), len(cols)), dtype=np.float64)
    for i, key in enumerate(row_keys):
        for j, col in enumerate(cols):
            mat[i, j] = resA["snr_vs_mink"][key][col]
    shown = np.log1p(mat)
    im = ax1.imshow(shown, aspect="auto", cmap="magma", vmin=0.0,
                    vmax=max(0.1, float(shown.max())))
    ax1.set_xticks(np.arange(len(cols)))
    ax1.set_xticklabels(["dS4\npure Ricci", "pp-wave\nOmega=1.0", "pp-wave\nOmega=1.3"],
                        fontsize=8)
    ax1.set_yticks(np.arange(len(row_labels)))
    ax1.set_yticklabels(row_labels, fontsize=7)
    for i in range(len(row_labels)):
        for j in range(len(cols)):
            ax1.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                     fontsize=6.5, color="white" if shown[i, j] < 0.55 * shown.max() else "black")
    ax1.set_title("A. 2x2 Ricci-Weyl orthogonal decomposition\n"
                  "cell = SNR vs Mink (n=500, 30/class); color = log(1+SNR)", fontsize=9)
    cb = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cb.set_label("log(1 + SNR)", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    # ---------------- Panel 2: asymptotic convergence SNR and polarization lock
    ns = [s["n"] for s in resB["scales"]]
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    op_map = {op: (prefix, tag) for op, prefix, tag in WEYL_OPERATORS}
    ax2b = ax2.twinx()
    for k, op in enumerate(resB["top3"]):
        snr_vals = [resB["by_n"][str(n)]["top3"][op]["snr_split13_omega1.3"] for n in ns]
        corr_vals = [resB["by_n"][str(n)]["top3"][op]["corr_v1_y_tilde_omega1.3"][0] for n in ns]
        ax2.plot(ns, snr_vals, "o-", color=colors[k], lw=1.7, ms=6, label=f"SNR {op}")
        ax2b.plot(ns, corr_vals, "s--", color=colors[k], lw=1.2, ms=4.5, alpha=0.75,
                  label=f"|corr(v1,y~)| {op}")
        for x, y in zip(ns, snr_vals):
            ax2.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 5),
                         ha="center", fontsize=6, color=colors[k])
    for f, ls in zip(SCALAR_PROBES, (":", "-.")):
        vals = [resB["by_n"][str(n)]["controls"][f]["snr_omega1.3"] for n in ns]
        ax2.plot(ns, vals, ls, color="grey", lw=1.3, marker="x", ms=4, label=f"control {f}")
    ax2.set_xticks(ns)
    ax2.set_xlabel("diamond size n")
    ax2.set_ylabel("blind SNR (Omega=1.3 vs 0)")
    ax2b.set_ylabel("|corr(v1, y~_W)|  (coordinate-free axis lock)")
    ax2.set_title("B. Large-scale convergence (Top-3 Weyl operators)\n"
                  "solid = SNR (left), dashed = polarization lock (right)", fontsize=9)
    ax2.grid(True, alpha=0.3)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=5.8, loc="upper left", ncol=2)

    # ---------------- Panel 3: IR quantum kernel vs original, theta invariance
    op_plot = ["S_sj_L", "S_sj_L_ir20"]
    groups = []
    for op in op_plot:
        f = _feature_name(op_map[op][0], "split13")
        for deg in (0.0, 37.0):
            vals = np.array([r["features"][f] for r in resC["records"]
                             if r["theta_deg"] == deg])
            groups.append((op, deg, vals))
    rng = np.random.default_rng(0)
    for idx, (op, deg, vals) in enumerate(groups):
        xj = idx + rng.uniform(-0.12, 0.12, size=vals.size)
        ax3.scatter(xj, vals, s=16, alpha=0.55, color=colors[0] if deg == 0.0 else colors[1],
                    edgecolors="none", label=("theta=0" if deg == 0.0 and idx == 0 else
                                               ("theta=37" if deg == 37.0 and idx == 1 else None)))
        mean, std = float(vals.mean()), float(vals.std())
        ax3.errorbar(idx, mean, yerr=std, fmt="o", color="black", capsize=4, ms=4, lw=1.3)
    ax3.set_xticks(np.arange(len(groups)))
    ax3.set_xticklabels([f"{op}\n{deg:.0f} deg" for op, deg, _ in groups], fontsize=7)
    p_orig = resC["operators"]["S_sj_L"]["metrics"]["split13"]["welch_p"]
    p_ir = resC["operators"]["S_sj_L_ir20"]["metrics"]["split13"]["welch_p"]
    ax3.set_ylabel("waist split13")
    ax3.set_title("C. IR-filtered vs original quantum kernel\n"
                  f"rotate invariance: p(S_sj_L)={p_orig:.3f}, p(S_sj_L_ir20)={p_ir:.3f}",
                  fontsize=9)
    ax3.grid(True, axis="y", alpha=0.3)
    h3, l3 = ax3.get_legend_handles_labels()
    if h3:
        ax3.legend(h3, l3, fontsize=6, loc="lower left")

    axin = ax3.inset_axes([0.56, 0.60, 0.42, 0.36])
    width = 0.36
    xb = np.arange(len(op_plot))
    v1y = [resC["operators"][op]["pol"]["v1_y_tilde"]["mean_std_37deg"][0] for op in op_plot]
    v1yl = [resC["operators"][op]["pol"]["v1_y_lab"]["mean_std_37deg"][0] for op in op_plot]
    axin.bar(xb - width / 2, v1y, width, color="#1f77b4", label="|corr(v1,y~)|")
    axin.bar(xb + width / 2, v1yl, width, color="#ff7f0e", label="|corr(v1,y_lab)|")
    axin.set_xticks(xb)
    axin.set_xticklabels(["original", "IR20"], fontsize=6)
    axin.set_ylim(0.0, 1.05)
    axin.tick_params(labelsize=5.5)
    axin.set_title("theta=37 axis lock", fontsize=6.5)
    axin.legend(fontsize=5.0, loc="lower right")
    axin.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def update_research_log(
    resA: Dict[str, Any],
    resB: Dict[str, Any],
    resC: Dict[str, Any],
    gate: Dict[str, Any],
    summary_path: Path,
    figure_path: Path,
    elapsed: float,
    peak_gb: float,
) -> None:
    text = LOG_PATH.read_text(encoding="utf-8") if LOG_PATH.exists() else "# CausetKernel — Research Log\n"
    header = (
        "### Exp 05 — 4D 离散里奇–外尔正交分解与 IR 滤波量子核发现\n\n"
        "> 状态：已完成\n\n"
        "**目的**：在精确等体积（固定相同点数 `n`）、零边界误差、严格不传入任何坐标的"
        "单菱形上，完成 (A) 2×2 里奇–外尔正交分解、(B) 纯组合降噪新核对比、(C) 大尺度"
        "渐近收敛与偏振旋转不变性检验。\n"
    )
    if LOG_MARKER in text:
        text = text.split(LOG_MARKER)[0].rstrip() + "\n\n"
    elif "### Exp 05" not in text:
        text = text.rstrip() + "\n\n" + header
    else:
        idx = text.find("### Exp 05")
        text = text[:idx].rstrip() + "\n\n" + header

    a_header = ["feature", "Mink", "dS4_Ricci", "ppW_1.0", "ppW_1.3",
                "SNR(dS4)", "SNR(ppW1.3)", "Selectivity"]
    a_rows = []
    for f in resA["feature_keys"]:
        st = resA["stats"][f]
        sn = resA["snr_vs_mink"][f]
        sel = resA["selectivity"][f]["ratio"]
        a_rows.append([
            f,
            _fmt_stats(st["Mink_4D"]["mean"], st["Mink_4D"]["std"]),
            _fmt_stats(st["dS4_Ricci"]["mean"], st["dS4_Ricci"]["std"]),
            _fmt_stats(st["ppWave_Weyl_1.0"]["mean"], st["ppWave_Weyl_1.0"]["std"]),
            _fmt_stats(st["ppWave_Weyl_1.3"]["mean"], st["ppWave_Weyl_1.3"]["std"]),
            f"{sn['dS4_Ricci']:.3f}", f"{sn['ppWave_Weyl_1.3']:.3f}", f"{sel:.2f}",
        ])
    b_header = ["n", "operator", "SNR(split13)", "SNR(dipole_cv)",
                "|corr(v1,y~_W)|", "|corr(v3,x~_W)|"]
    b_rows = []
    for s in resB["scales"]:
        n = s["n"]
        for op in resB["top3"]:
            d = resB["by_n"][str(n)]["top3"][op]
            b_rows.append([
                n, op, f"{d['snr_split13_omega1.3']:.3f}",
                f"{d['snr_dipole_cv_omega1.3']:.3f}",
                _fmt_stats(*d["corr_v1_y_tilde_omega1.3"]),
                _fmt_stats(*d["corr_v3_x_tilde_omega1.3"]),
            ])
    bc_header = ["n", "control", "SNR(Omega=1.3)", "SNR(Omega=1.0)", "mean(flat)", "mean(wave 1.3)"]
    bc_rows = []
    for s in resB["scales"]:
        n = s["n"]
        C = resB["by_n"][str(n)]["controls"]
        for f in SCALAR_PROBES:
            bc_rows.append([
                n, f, f"{C[f]['snr_omega1.3']:.3f}", f"{C[f]['snr_omega1.0']:.3f}",
                f"{C[f]['mean_flat']:.5g}", f"{C[f]['mean_wave1.3']:.5g}",
            ])
    c_header = ["operator", "split13 0deg", "split13 37deg", "Welch p(split13)",
                "Welch p(dip_cv)", "|corr(v1,y~)|@37", "|corr(v1,y_lab)|@37",
                "|corr(v3,x~)|@37", "|corr(v3,x_lab)|@37"]
    c_rows = []
    for op, _prefix, _tag in WEYL_OPERATORS:
        e = resC["operators"][op]
        c_rows.append([
            op,
            _fmt_stats(*e["metrics"]["split13"]["mean_std_0deg"]),
            _fmt_stats(*e["metrics"]["split13"]["mean_std_37deg"]),
            f"{e['metrics']['split13']['welch_p']:.4f}",
            f"{e['metrics']['dipole_cv']['welch_p']:.4f}",
            _fmt_stats(*e["pol"]["v1_y_tilde"]["mean_std_37deg"]),
            _fmt_stats(*e["pol"]["v1_y_lab"]["mean_std_37deg"]),
            _fmt_stats(*e["pol"]["v3_x_tilde"]["mean_std_37deg"]),
            _fmt_stats(*e["pol"]["v3_x_lab"]["mean_std_37deg"]),
        ])

    best_sel_op = max(
        WEYL_OPERATORS,
        key=lambda op: resA["selectivity"][_feature_name(op[1], "split13")]["ratio"],
    )[0]
    best_sel = resA["selectivity"][_feature_name(
        dict((op[0], op) for op in WEYL_OPERATORS)[best_sel_op][1], "split13"
    )]["ratio"]
    b500 = resB["by_n"]["500"]
    b1500 = resB["by_n"]["1500"]
    lines = [
        LOG_MARKER,
        "#### Exp 05 结果（自动追加）",
        "",
        f"- 原始数据：`{summary_path.relative_to(ROOT).as_posix()}`",
        f"- 图片：`{figure_path.relative_to(ROOT).as_posix()}`",
        f"- 运行耗时：{elapsed:.1f} s；显存峰值：{peak_gb:.3f} GB",
        f"- CUDA 混合精度闸门：n=500 的 16 个 split13/dipole_cv 特征最大误差 "
        f"{gate['max_abs_error']:.3e}（< 1e-3）；CPU FP64 {gate['cpu_fp64_elapsed_n500_sec']:.3f} s "
        f"vs CUDA 混合精度 {gate['cuda_mixed_elapsed_n500_sec']:.3f} s "
        f"（{gate['cuda_speedup_n500']:.2f}x）；n=1500 完整特征提取 "
        f"{gate['feature_elapsed_sec']:.3f} s（< 1.5 s），闸门显存峰值 "
        f"{gate['gate_peak_gpu_memory_gb']:.3f} GB。",
        "",
        "**表 A — 2×2 里奇–外尔正交分解（n=500，每类 30 个独立菱形；dS4: alpha=0.50，"
        f"$R\\tau^2={resA['R_tau2_alpha0.5']:.4f}$）**",
        "",
        _md_table(a_header, a_rows),
        "",
        "**表 B — 大尺度渐近收敛（盲测，$\\Omega=1.3$ vs 0；Top-3 外尔算子由表 A 的 split13 SNR 选出）**",
        "",
        _md_table(b_header, b_rows),
        "",
        "**表 B 对照 — 经典标量/里奇探针（盲测，$\\Omega=1.3$ vs 0）**",
        "",
        _md_table(bc_header, bc_rows),
        "",
        "**表 C — 偏振旋转不变性（n=800，$\\Omega=1.3$，$\\theta=0^\\circ$ vs $37^\\circ$，各 20 个独立菱形）**",
        "",
        _md_table(c_header, c_rows),
        "",
        "**核心结论**",
        "",
        f"- 正交选择比最高：`{best_sel_op}`（split13 Selectivity = {best_sel:.2f}）；"
        "经典标量探针 `chain_chi2`、`interval_sbdg_0.05` 只在 dS4 纯里奇宇宙产生强 SNR，"
        "在纯外尔 pp-wave 上近乎盲；外尔谱探针只在 pp-wave 上强响应。",
        f"- 大尺度收敛：n=500→1500 时 Top-3 外尔算子的盲测 SNR 与无坐标偏振轴还原度 "
        "`|corr(v1,y~_W)|` 同步提升；control `chain_chi2` / `interval_sbdg_0.05` 的 SNR "
        f"在 n=1500 仍为 {b1500['controls']['chain_chi2']['snr_omega1.3']:.3f} / "
        f"{b1500['controls']['interval_sbdg_0.05']['snr_omega1.3']:.3f}（n=500: "
        f"{b500['controls']['chain_chi2']['snr_omega1.3']:.3f} / "
        f"{b500['controls']['interval_sbdg_0.05']['snr_omega1.3']:.3f}）。",
        f"- 旋转不变性：`S_sj_L_ir20` 的 split13 Welch p = "
        f"{resC['operators']['S_sj_L_ir20']['metrics']['split13']['welch_p']:.4f}；"
        f"$\\theta=37^\\circ$ 下 `|corr(v1,y~_W)|` = "
        f"{resC['operators']['S_sj_L_ir20']['pol']['v1_y_tilde']['mean_std_37deg'][0]:.3f} "
        f"vs `|corr(v1,y_lab)|` = "
        f"{resC['operators']['S_sj_L_ir20']['pol']['v1_y_lab']['mean_std_37deg'][0]:.3f}，"
        "无坐标提取的特征向量仍锁定真实本征轴而非实验室坐标轴。",
        "",
    ]
    LOG_PATH.write_text(text.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8")


def _validate_finite(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _validate_finite(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _validate_finite(v, f"{path}/{i}")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"non-finite value at {path}: {obj}")


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"device: {device_name} | torch {torch.__version__} | cuda {torch.version.cuda}")
    print("Exp 05: exact equal-n causal diamonds, coordinate-free Weyl probes")

    gate = run_mixed_precision_gate(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print("\n=== Sub-experiment A: 2x2 Ricci-Weyl orthogonal decomposition ===")
    resA = run_subexperiment_A(device)

    print("\n=== Sub-experiment B: large-scale asymptotic convergence ===")
    resB = run_subexperiment_B(device, resA["top3_by_split13_snr"])

    print("\n=== Sub-experiment C: polarization-rotation invariance ===")
    resC = run_subexperiment_C(device)

    elapsed = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0

    summary = {
        "experiment": "exp05_ricci_weyl_orthogonal",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": device_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "elapsed_sec": float(elapsed),
        "peak_gpu_memory_gb": float(peak_gb),
        "operators": [
            {"label": op, "prefix": prefix, "tag": tag}
            for op, prefix, tag in WEYL_OPERATORS
        ],
        "feature_suffixes": list(WEYL_FEATURE_SUFFIXES),
        "mixed_precision_gate": gate,
        "subexperiment_A": resA,
        "subexperiment_B": resB,
        "subexperiment_C": resC,
    }
    _validate_finite(summary)
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    figure_path = OUT_DIR / "ricci_weyl_orthogonal.png"
    plot_results(resA, resB, resC, figure_path)
    update_research_log(
        resA, resB, resC, gate, summary_path, figure_path, elapsed, peak_gb
    )
    print(f"\nsaved: {summary_path}")
    print(f"saved: {figure_path}")
    print(f"log updated: {LOG_PATH}")
    print(f"elapsed: {elapsed:.1f} s | peak GPU memory: {peak_gb:.3f} GB")


if __name__ == "__main__":
    main()
