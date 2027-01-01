"""Task 2.2 mixed-curvature Ricci-Weyl audit with per-record checkpoints."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ppwave_sprinkling import transitivity_violations
from src.v2_mixed_curvature import (
    sample_static_spherical_diamond,
    static_spherical_causal_matrix,
    static_spherical_continuum_record,
    static_spherical_waist_geometry,
    static_spherical_waist_geometry_batch,
)
from src.v2_spherical_metrics import (
    _general_binet_full,
    static_spherical_diamond_geometry,
    static_spherical_binet_bvp_distance,
    static_spherical_optical_distance,
)


OUT_DIR = ROOT / "v2_outputs" / "mixed_curvature"
CHECKPOINT_DIR = OUT_DIR / "checkpoints"
PROD_DIR = ROOT / "v2_outputs" / "mixed_curvature_prod"
TAU_HALF = 2.5
R0 = 4.0

CONFIGS: List[Dict[str, Any]] = [
    {"id": "Mink", "group": "control", "M": 0.0, "Q": 0.0, "Lambda": 0.0, "r0": 4.0},
    {"id": "dS_L0.005", "group": "dS_control", "M": 0.0, "Q": 0.0, "Lambda": 0.005, "r0": 4.0},
    {"id": "dS_L0.010", "group": "dS_control", "M": 0.0, "Q": 0.0, "Lambda": 0.010, "r0": 4.0},
    {"id": "dS_L0.020", "group": "dS_control", "M": 0.0, "Q": 0.0, "Lambda": 0.020, "r0": 4.0},
    {"id": "Schw_ref", "group": "reference", "M": 1.0, "Q": 0.0, "Lambda": 0.0, "r0": 4.0},
    {"id": "SdS_L0.005", "group": "SdS", "M": 1.0, "Q": 0.0, "Lambda": 0.005, "r0": 4.0},
    {"id": "SdS_L0.010", "group": "SdS", "M": 1.0, "Q": 0.0, "Lambda": 0.010, "r0": 4.0},
    {"id": "SdS_L0.020", "group": "SdS", "M": 1.0, "Q": 0.0, "Lambda": 0.020, "r0": 4.0},
    {"id": "RN_Q0.4", "group": "RN", "M": 1.0, "Q": 0.4, "Lambda": 0.0, "r0": 4.0},
    {"id": "RN_Q0.7", "group": "RN", "M": 1.0, "Q": 0.7, "Lambda": 0.0, "r0": 4.0},
    {"id": "RN_Q0.9", "group": "RN", "M": 1.0, "Q": 0.9, "Lambda": 0.0, "r0": 4.0},
]

PRODUCTION_CONFIGS: List[Dict[str, Any]] = [
    {"id": "Mink", "group": "control", "M": 0.0, "Q": 0.0, "Lambda": 0.0, "r0": 3.2},
    {"id": "dS_L0.005", "group": "dS_control", "M": 0.0, "Q": 0.0, "Lambda": 0.005, "r0": 3.2},
    {"id": "dS_L0.010", "group": "dS_control", "M": 0.0, "Q": 0.0, "Lambda": 0.010, "r0": 3.2},
    {"id": "dS_L0.020", "group": "dS_control", "M": 0.0, "Q": 0.0, "Lambda": 0.020, "r0": 3.2},
    {"id": "Schw_ref", "group": "reference", "M": 1.0, "Q": 0.0, "Lambda": 0.0, "r0": 3.2},
    {"id": "SdS_L0.005", "group": "SdS", "M": 1.0, "Q": 0.0, "Lambda": 0.005, "r0": 3.2},
    {"id": "SdS_L0.010", "group": "SdS", "M": 1.0, "Q": 0.0, "Lambda": 0.010, "r0": 3.2},
    {"id": "SdS_L0.020", "group": "SdS", "M": 1.0, "Q": 0.0, "Lambda": 0.020, "r0": 3.2},
    {"id": "RN_Q0.5", "group": "RN", "M": 1.0, "Q": 0.5, "Lambda": 0.0, "r0": 3.2},
    {"id": "RN_Q0.8", "group": "RN", "M": 1.0, "Q": 0.8, "Lambda": 0.0, "r0": 3.2},
    {"id": "RN_Q0.95", "group": "RN", "M": 1.0, "Q": 0.95, "Lambda": 0.0, "r0": 3.2},
]
HORIZON_SAFETY_FRACTION = 0.05


def _finite(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            _finite(value, f"{path}/{key}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            _finite(value, f"{path}/{index}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"non-finite value at {path}: {obj}")


def _write_atomic(path: Path, payload: Dict[str, Any]) -> None:
    _finite(payload)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False


def _compute_and_save_record(task: Dict[str, Any]) -> Tuple[str, int, Dict[str, Any]]:
    cfg = task["cfg"]
    cid = str(cfg["id"])
    seed_index = int(task["seed_index"])
    seed = int(task["seed"])
    n_bg = int(task["n_bg"])
    m_w = int(task["m_w"])
    preset = str(task["preset"])
    margin = float(task["margin"])
    path = Path(task["path"])
    rec = static_spherical_continuum_record(
        cfg["M"], cfg["Q"], cfg["Lambda"], cfg["r0"], TAU_HALF, seed,
        n_bg=n_bg, m_w=m_w,
    )
    rec["horizon_margin"] = margin
    rec["horizon_gate_pass"] = bool(margin > 0.0)
    payload = {
        "schema_version": "v2_mixed_curvature_record_v2",
        "config_id": cid,
        "group": cfg["group"],
        "seed_index": seed_index,
        "preset": preset,
        "n_bg": n_bg,
        "m_w": m_w,
        "record": rec,
    }
    _write_atomic(path, payload)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cid, seed_index, rec


def _record_seed(config_index: int, seed_index: int) -> int:
    return 240000 + 1000 * int(seed_index) + 10 * int(config_index)


def _rn_outer_horizon(M: float, Q: float) -> float:
    disc = float(M * M - Q * Q)
    if disc < 0.0:
        raise ValueError("RN charge exceeds M; no regular outer horizon")
    return float(M + math.sqrt(max(disc, 0.0)))


def _horizon_margin(cfg: Dict[str, Any], tau_half: float) -> Dict[str, float]:
    geom = static_spherical_diamond_geometry(
        cfg["r0"], tau_half, cfg["M"], cfg["Q"], cfg["Lambda"]
    )
    if cfg["Q"] > 0.0:
        horizon = _rn_outer_horizon(float(cfg["M"]), float(cfg["Q"]))
        kind = "RN outer horizon"
    elif cfg["M"] > 0.0:
        horizon = float(geom["r_black_horizon"])
        kind = "black-hole horizon"
    else:
        horizon = None
        kind = "none"
    margin = None if horizon is None else float(geom["r_min"] - horizon)
    return {
        "horizon_kind": kind,
        "horizon_radius": horizon,
        "r_min": float(geom["r_min"]),
        "margin": margin,
    }


def _validate_checkpoint(
    obj: Dict[str, Any], cfg: Dict[str, Any], seed_index: int,
    n_bg: int, m_w: int,
) -> bool:
    rec = obj.get("record", {})
    audit = rec.get("diamond_audit", {})
    return bool(
        obj.get("config_id") == cfg["id"]
        and int(obj.get("seed_index", -1)) == int(seed_index)
        and abs(float(rec.get("M", -1.0)) - float(cfg["M"])) < 1.0e-15
        and abs(float(rec.get("Q", -1.0)) - float(cfg["Q"])) < 1.0e-15
        and abs(float(rec.get("Lambda", -1.0)) - float(cfg["Lambda"])) < 1.0e-15
        and abs(float(rec.get("r0", -1.0)) - float(cfg["r0"])) < 1.0e-15
        and int(rec.get("N_bg", -1)) == int(n_bg)
        and int(rec.get("M_w", -1)) == int(m_w)
        and int(audit.get("checked", 0)) >= 200
        and int(audit.get("violations", 1)) == 0
        and all(math.isfinite(float(v)) for v in rec.get("features", {}).values())
    )


def _audit_binet(
    config_id: str, M: float, Q: float, Lambda: float, r0: float,
) -> Dict[str, Any]:
    geom = static_spherical_diamond_geometry(r0, TAU_HALF, M, Q, Lambda)
    r_lo = float(max(geom["r_min"] + 0.08, r0 - 0.7))
    r_hi = float(min(geom["r_max"] - 0.08, r0 + 0.8))
    radius_pairs = ((r0, r_lo), (r0, r_hi), (r_lo, r_hi), (r0, r0))
    angles = np.linspace(0.25, 1.15, 5)
    pairs = [
        (r1, r2, float(ang))
        for r1, r2 in radius_pairs for ang in angles
    ]
    a = np.asarray([[r1, 0.0, 0.0] for r1, _r2, _ang in pairs], dtype=np.float64)
    b = np.asarray([
        [r2 * math.cos(ang), r2 * math.sin(ang), 0.0]
        for _r1, r2, ang in pairs
    ], dtype=np.float64)
    solver = np.asarray(
        static_spherical_optical_distance(
            a, b, M=M, Q=Q, Lambda=Lambda,
            device="cuda" if torch.cuda.is_available() else "cpu",
        ),
        dtype=np.float64,
    )
    ref = np.asarray(
        static_spherical_binet_bvp_distance(a, b, M=M, Q=Q, Lambda=Lambda),
        dtype=np.float64,
    )
    rel = np.abs(solver - ref) / np.maximum(np.abs(ref), 1.0e-15)
    flucts = [
        _general_binet_full(a[i], b[i], M, Q, Lambda)[1]
        for i in range(len(pairs))
    ]
    return {
        "config_id": config_id,
        "M": float(M), "Q": float(Q), "Lambda": float(Lambda), "r0": float(r0),
        "pairs": len(pairs),
        "max_relative_error": float(np.max(rel)),
        "median_relative_error": float(np.median(rel)),
        "max_first_integral_fluctuation": float(np.max(flucts)),
        "gate_threshold": 1.0e-12,
        "pass": bool(float(np.max(rel)) < 1.0e-12),
    }


def _audit_transitivity(
    label: str, M: float, Q: float, Lambda: float, r0: float, seed: int,
) -> Dict[str, Any]:
    pts, _geom, audit = sample_static_spherical_diamond(
        600, M, Q, Lambda, r0, TAU_HALF, seed=seed, audit_count=200
    )
    D = static_spherical_causal_matrix(pts, M, Q, Lambda)
    violations = int(transitivity_violations(D, device="cuda" if torch.cuda.is_available() else "cpu"))
    return {
        "label": label,
        "M": float(M), "Q": float(Q), "Lambda": float(Lambda), "r0": float(r0),
        "n": 600,
        "seed": int(seed),
        "diamond_audit": audit,
        "transitivity_violations": violations,
        "pass": bool(violations == 0 and int(audit["violations"]) == 0),
    }


def _fit_rn_effective_cq(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    from scipy.optimize import minimize_scalar

    r0s = np.asarray([row["r0"] for row in rows], dtype=np.float64)
    qs = np.asarray([row["Q"] for row in rows], dtype=np.float64)
    ms = np.ones_like(r0s)
    cv = np.asarray([row["cv_geom_opt"] for row in rows], dtype=np.float64)

    def solve(cq: float) -> Dict[str, Any]:
        weff = ms / (r0s ** 3) - cq * (qs ** 2) / (r0s ** 4)
        design = np.column_stack([np.ones_like(weff), weff])
        coef, _res, _rank, _sv = np.linalg.lstsq(design, cv, rcond=None)
        pred = design @ coef
        sse = float(np.sum((cv - pred) ** 2))
        sst = float(np.sum((cv - cv.mean()) ** 2))
        r2 = 1.0 - sse / max(sst, 1.0e-30)
        return {
            "cQ": float(cq),
            "alpha": float(coef[0]),
            "beta": float(coef[1]),
            "sse": sse,
            "r2": float(r2),
        }

    opt = minimize_scalar(
        lambda cq: solve(float(cq))["sse"],
        bounds=(-2.0, 4.0), method="bounded",
        options={"xatol": 1.0e-10},
    )
    best = solve(float(opt.x))
    return {
        "best": best,
        "cQ_1": solve(1.0),
        "cQ_4_over_3": solve(4.0 / 3.0),
        "definition": "cv_geom_opt = alpha + beta*(M/r0^3 - cQ*Q^2/r0^4), joint least squares over r0 and Q",
    }


def _fit_rn_v7_theory_scalings(
    rows: Sequence[Dict[str, Any]], cq_optical: float,
) -> Dict[str, Any]:
    """Fit discrete V7 Delta_Weyl against c_Q=1, optical c_Q, and 4/3."""
    cq_keys = (
        ("cQ_1.0", 1.0),
        ("cQ_optical", float(cq_optical)),
        ("cQ_4_over_3", 4.0 / 3.0),
    )
    y = np.asarray([row["delta_dipole_cv"] for row in rows], dtype=np.float64)
    sst = float(np.sum((y - y.mean()) ** 2))
    fits: Dict[str, Any] = {}
    for key, cq in cq_keys:
        x = np.asarray([
            float(row.get("M", 1.0)) / (float(row.get("r0", R0)) ** 3)
            - cq * (float(row["Q"]) ** 2) / (float(row.get("r0", R0)) ** 4)
            for row in rows
        ], dtype=np.float64)
        slope = float(np.dot(x, y) / max(float(np.dot(x, x)), 1.0e-30))
        pred = slope * x
        sse = float(np.sum((y - pred) ** 2))
        origin_r2 = 1.0 - sse / max(sst, 1.0e-30)
        corr = (
            float(np.corrcoef(x, y)[0, 1])
            if x.std() > 0.0 and y.std() > 0.0 else 0.0
        )
        fits[key] = {
            "cQ": float(cq),
            "origin_slope": slope,
            "origin_r2": float(origin_r2),
            "pearson_r": corr,
            "normalized_rmse": float(math.sqrt(sse / max(float(np.sum(y * y)), 1.0e-30))),
        }
    best = max(fits, key=lambda key: float(fits[key]["origin_r2"]))
    return {
        "definition": "Delta_Weyl = beta * (M/r0^3 - c_Q*Q^2/r0^4), origin-forced fit",
        "cq_optical": float(cq_optical),
        "fits": fits,
        "best_by_origin_r2": best,
    }


def _run_optical_only() -> Dict[str, Any]:
    t0 = time.perf_counter()
    lambdas = (0.0, 0.005, 0.010, 0.020)
    r0_values = (3.2, 4.0)
    rn_q = (0.0, 0.4, 0.6, 0.8, 0.9, 0.95)
    sds_specs = [(1.0, 0.0, lam, r0) for r0 in r0_values for lam in lambdas]
    ds_specs = [(0.0, 0.0, lam, r0) for r0 in r0_values for lam in lambdas]
    rn_specs = [(1.0, q, 0.0, r0) for r0 in r0_values for q in rn_q]
    all_geoms = static_spherical_waist_geometry_batch(
        sds_specs + ds_specs + rn_specs, TAU_HALF
    )
    offset = 0
    sds_geoms = all_geoms[offset:offset + len(sds_specs)]
    offset += len(sds_specs)
    ds_geoms = all_geoms[offset:offset + len(ds_specs)]
    offset += len(ds_specs)
    rn_geoms = all_geoms[offset:offset + len(rn_specs)]
    sds_rows: List[Dict[str, Any]] = []
    ds_zero_rows: List[Dict[str, Any]] = []
    sds_drift = {}
    sds_index = 0
    ds_index = 0
    for r0 in r0_values:
        base = None
        rels = []
        for lam in lambdas:
            wg = sds_geoms[sds_index]
            sds_index += 1
            if base is None:
                base = float(wg["cv_geom"])
            rel = float((wg["cv_geom"] - base) / max(base, 1.0e-15))
            rels.append(rel)
            dg = ds_geoms[ds_index]
            ds_index += 1
            ds_zero_rows.append({
                "r0": r0, "Lambda": lam,
                "cv_geom_opt": float(dg["cv_geom"]),
                "weyl_amplitude": float(dg["weyl_amplitude"]),
            })
            sds_rows.append({
                "r0": r0, "Lambda": lam, "M": 1.0,
                "f0": float(wg["f0"]),
                "r_min": float(wg["r_min"]),
                "r_max": float(wg["r_max"]),
                "cv_geom_opt": float(wg["cv_geom"]),
                "cv_geom_weyl_weak": float(wg["cv_geom_weyl_weak"]),
                "weyl_amplitude": float(wg["weyl_amplitude"]),
                "relative_to_Lambda0": rel,
                "dS_zero_weyl_cv_geom_opt": float(dg["cv_geom"]),
            })
        slope = float(np.polyfit(np.asarray(lambdas), np.asarray(rels), 1)[0])
        sds_drift[f"r0={r0:.1f}"] = {
            "relative_drift_by_lambda": [float(x) for x in rels],
            "max_abs_relative_drift": float(max(abs(x) for x in rels)),
            "relative_spread": float(max(rels) - min(rels)),
            "linear_drift_slope_per_Lambda": slope,
        }

    rn_rows: List[Dict[str, Any]] = []
    for (r0, q), wg in zip(
        [(r0, q) for r0 in r0_values for q in rn_q], rn_geoms
    ):
        r_plus = 1.0 + math.sqrt(max(1.0 - q * q, 0.0))
        margin = float(wg["r_min"] - r_plus)
        if margin <= 0.0:
            raise AssertionError(f"r_min does not clear outer horizon: r0={r0}, Q={q}")
        rn_rows.append({
            "r0": r0, "Q": q, "Q_over_M": q, "M": 1.0,
            "f0": float(wg["f0"]),
            "r_min": float(wg["r_min"]),
            "r_max": float(wg["r_max"]),
            "r_plus": float(r_plus),
            "horizon_margin": margin,
            "cv_geom_opt": float(wg["cv_geom"]),
            "cv_geom_weyl_weak": float(wg["cv_geom_weyl_weak"]),
            "weyl_amplitude": float(wg["weyl_amplitude"]),
            "traceless_ricci_scale": float(wg["traceless_ricci_scale"]),
        })
    payload = {
        "schema_version": "v2_optical_only_check_v1",
        "config": {
            "tau_half": TAU_HALF, "sds_r0_values": list(r0_values),
            "sds_Lambda_values": list(lambdas),
            "rn_r0_values": list(r0_values), "rn_Q_over_M_values": list(rn_q),
        },
        "sds_rows": sds_rows,
        "dS_zero_weyl_rows": ds_zero_rows,
        "sds_drift": sds_drift,
        "rn_rows": rn_rows,
        "rn_effective_cQ": _fit_rn_effective_cq(rn_rows),
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    _finite(payload)
    PROD_DIR.mkdir(parents=True, exist_ok=True)
    path = PROD_DIR / "optical_check.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"optical_check: {path.relative_to(ROOT)}", flush=True)
    print(f"sds_drift: {payload['sds_drift']}", flush=True)
    print(f"rn_effective_cQ: {payload['rn_effective_cQ']}", flush=True)
    return payload


def _mean_std(values: Sequence[float]) -> List[float]:
    arr = np.asarray(values, dtype=np.float64)
    return [float(arr.mean()), float(arr.std(ddof=0))]


def _bootstrap_mean_diff(
    observed: Sequence[float], flat: Sequence[float], seed: int, n_boot: int = 2000,
) -> Dict[str, Any]:
    obs = np.asarray(observed, dtype=np.float64)
    base = np.asarray(flat, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    boots = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        ob = obs[rng.integers(0, obs.size, obs.size)]
        fb = base[rng.integers(0, base.size, base.size)]
        boots[i] = float(ob.mean() - fb.mean())
    estimate = float(obs.mean() - base.mean())
    return {
        "estimate": estimate,
        "ci95": [
            float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)),
        ],
        "n_boot": int(n_boot),
    }


def _linear_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    slope, intercept = np.polyfit(xa, ya, 1)
    pred = slope * xa + intercept
    denom = float(np.sum((ya - ya.mean()) ** 2))
    r2 = 1.0 - float(np.sum((ya - pred) ** 2)) / max(denom, 1.0e-30)
    corr = float(np.corrcoef(xa, ya)[0, 1]) if xa.std() > 0 and ya.std() > 0 else 0.0
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "pearson_r": corr,
    }


def _power_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if np.any(xa <= 0.0) or np.any(ya <= 0.0):
        return {"power": None, "prefactor": None, "r2": None}
    lx, ly = np.log(xa), np.log(ya)
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    r2 = 1.0 - float(np.sum((ly - pred) ** 2)) / max(float(np.sum((ly - ly.mean()) ** 2)), 1.0e-30)
    return {
        "power": float(slope),
        "prefactor": float(math.exp(intercept)),
        "r2": float(r2),
    }


def _aggregate(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"samples": len(records)}
    for key in ("dipole_cv", "petrov_skew", "I2", "I3", "J3", "split13", "log_gap_ratio"):
        out[key] = _mean_std([rec["features"][key] for rec in records])
    for idx in range(3):
        out[f"mu{idx+1}"] = _mean_std([rec["mu"][idx] for rec in records])
    out["diamond_checked"] = int(sum(rec["diamond_audit"]["checked"] for rec in records))
    out["diamond_violations"] = int(sum(rec["diamond_audit"]["violations"] for rec in records))
    out["waist_geometry"] = records[0]["waist_geometry"]
    return out


def _control_id(config: Dict[str, Any]) -> str:
    if config["group"] == "SdS" or (config["group"] == "reference" and float(config["Lambda"]) == 0.0):
        if float(config["Lambda"]) > 0.0:
            return f"dS_L{float(config['Lambda']):.3f}"
        return "Mink"
    if config["group"] == "RN":
        return "Mink"
    return "Mink"


def _summarize(
    records_by_config: Dict[str, List[Dict[str, Any]]],
    audits: Dict[str, Any],
    configs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    aggregates = {
        cfg["id"]: _aggregate(records_by_config[cfg["id"]])
        for cfg in configs
    }
    derived: Dict[str, Dict[str, Any]] = {}
    for ci, cfg in enumerate(configs):
        cid = cfg["id"]
        ctrl_id = _control_id(cfg)
        obs_recs = records_by_config[cid]
        flat_recs = records_by_config[ctrl_id]
        obs = aggregates[cid]
        flat = aggregates[ctrl_id]
        dip_obs = float(obs["dipole_cv"][0])
        dip_flat = float(flat["dipole_cv"][0])
        delta_dip = math.sqrt(max(0.0, dip_obs * dip_obs - dip_flat * dip_flat))
        i2_obs = [rec["features"]["I2"] for rec in obs_recs]
        i2_flat = [rec["features"]["I2"] for rec in flat_recs]
        i3_obs = [rec["features"]["I3"] for rec in obs_recs]
        i3_flat = [rec["features"]["I3"] for rec in flat_recs]
        i2_diff = _bootstrap_mean_diff(i2_obs, i2_flat, 250000 + ci, 2000)
        i3_diff = _bootstrap_mean_diff(i3_obs, i3_flat, 251000 + ci, 2000)
        delta_i2 = float(i2_diff["estimate"])
        delta_i3 = float(i3_diff["estimate"])
        j3_deb = (
            float(math.sqrt(6.0) * delta_i3 / max(delta_i2 ** 1.5, 1.0e-15))
            if delta_i2 > 1.0e-15 else None
        )
        geom = obs["waist_geometry"]
        cv_geom = float(geom["cv_geom"])
        cv_weyl = float(geom["cv_geom_weyl_weak"])
        eta_raw = float(dip_obs / max(cv_geom, 1.0e-15))
        eta_weyl = float(delta_dip / cv_weyl) if cv_weyl > 1.0e-15 else None
        derived[cid] = {
            "config": cfg,
            "control_id": ctrl_id,
            "aggregate": obs,
            "control_aggregate": flat,
            "delta_dipole_cv": float(delta_dip),
            "eta_jac_raw": eta_raw,
            "eta_jac_weyl": eta_weyl,
            "delta_petrov_skew": float(obs["petrov_skew"][0] - flat["petrov_skew"][0]),
            "I2_debiased": i2_diff,
            "I3_debiased": i3_diff,
            "J3_debiased_from_means": j3_deb,
        }

    sds_rows = []
    sds_ids = ["Schw_ref"] + [
        cfg["id"] for cfg in sorted(
            [c for c in configs if c["group"] == "SdS"],
            key=lambda c: float(c["Lambda"]),
        )
    ]
    for cid in sds_ids:
        row = derived[cid]
        lam = float(row["config"]["Lambda"])
        sds_rows.append({
            "id": cid,
            "Lambda": lam,
            "R_scalar": 4.0 * lam,
            "Weyl_amplitude": float(row["aggregate"]["waist_geometry"]["weyl_amplitude"]),
            "delta_dipole_cv": row["delta_dipole_cv"],
            "eta_jac_raw": row["eta_jac_raw"],
            "eta_jac_weyl": row["eta_jac_weyl"],
            "petrov_skew_raw": row["aggregate"]["petrov_skew"][0],
            "delta_petrov_skew": row["delta_petrov_skew"],
            "I3_debiased": row["I3_debiased"],
            "J3_debiased_from_means": row["J3_debiased_from_means"],
        })
    sds_delta = [row["delta_dipole_cv"] for row in sds_rows]
    sds_eta = [row["eta_jac_weyl"] for row in sds_rows if row["eta_jac_weyl"] is not None]
    sds_analysis = {
        "rows": sds_rows,
        "delta_vs_lambda": _linear_fit([row["Lambda"] for row in sds_rows], sds_delta),
        "eta_weyl_vs_lambda": _linear_fit(
            [row["Lambda"] for row in sds_rows if row["eta_jac_weyl"] is not None],
            sds_eta,
        ),
        "delta_relative_spread": float(
            (max(sds_delta) - min(sds_delta)) / max(float(np.mean(sds_delta)), 1.0e-30)
        ),
        "eta_weyl_relative_spread": float(
            (max(sds_eta) - min(sds_eta)) / max(float(np.mean(sds_eta)), 1.0e-30)
        ),
    }

    rn_rows = []
    rn_ids = ["Schw_ref"] + [
        cfg["id"] for cfg in sorted(
            [c for c in configs if c["group"] == "RN"],
            key=lambda c: float(c["Q"]),
        )
    ]
    for cid in rn_ids:
        row = derived[cid]
        q = float(row["config"]["Q"])
        geom = row["aggregate"]["waist_geometry"]
        rn_rows.append({
            "id": cid,
            "M": float(row["config"]["M"]),
            "r0": float(row["config"]["r0"]),
            "Q": q,
            "Q_over_M": q / float(row["config"]["M"]),
            "Weyl_amplitude": float(geom["weyl_amplitude"]),
            "traceless_ricci_scale": float(geom["traceless_ricci_scale"]),
            "delta_dipole_cv": row["delta_dipole_cv"],
            "eta_jac_raw": row["eta_jac_raw"],
            "eta_jac_weyl": row["eta_jac_weyl"],
            "petrov_skew_raw": row["aggregate"]["petrov_skew"][0],
            "delta_petrov_skew": row["delta_petrov_skew"],
            "I3_debiased": row["I3_debiased"],
            "J3_debiased_from_means": row["J3_debiased_from_means"],
        })
    rn_w = [row["Weyl_amplitude"] for row in rn_rows]
    rn_delta = [row["delta_dipole_cv"] for row in rn_rows]
    rn_ricci = [row["traceless_ricci_scale"] for row in rn_rows]
    rn_analysis = {
        "rows": rn_rows,
        "delta_vs_weyl_linear": _linear_fit(rn_w, rn_delta),
        "delta_vs_weyl_power": _power_fit(rn_w, rn_delta),
        "delta_vs_traceless_ricci_linear": _linear_fit(rn_ricci, rn_delta),
    }
    optical_check = PROD_DIR / "optical_check.json"
    if optical_check.is_file():
        optical_payload = json.loads(
            optical_check.read_text(encoding="utf-8")
        )
    else:
        optical_payload = _run_optical_only()
    cq_optical = float(optical_payload["rn_effective_cQ"]["best"]["cQ"])
    rn_analysis["v7_theory_scalings"] = _fit_rn_v7_theory_scalings(
        rn_rows, cq_optical
    )

    return {
        "configs": {cfg["id"]: cfg for cfg in configs},
        "aggregates": aggregates,
        "derived": derived,
        "sds_analysis": sds_analysis,
        "rn_analysis": rn_analysis,
        "audits": audits,
        "overall": {
            "diamond_checked": int(sum(v["diamond_checked"] for v in aggregates.values())),
            "diamond_violations": int(sum(v["diamond_violations"] for v in aggregates.values())),
            "binet_all_pass": all(
                audits[key]["pass"] for key in ("binet_sds", "binet_rn")
            ),
            "transitivity_violations": int(
                audits["transitivity_sds"]["transitivity_violations"]
                + audits["transitivity_rn"]["transitivity_violations"]
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "production"), default="pilot")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-seeds", type=int, default=None)
    parser.add_argument("--n-bg", type=int, default=None)
    parser.add_argument("--m-w", type=int, default=None)
    parser.add_argument("--limit-records", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--optical-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.optical_only:
        _run_optical_only()
        return

    if args.preset == "production":
        out_dir = PROD_DIR
        base_configs = list(PRODUCTION_CONFIGS)
        default_seeds, default_nbg, default_mw = 8, 10000, 2000
    else:
        out_dir = OUT_DIR
        base_configs = list(CONFIGS)
        default_seeds, default_nbg, default_mw = 3, 1500, 500
    if args.smoke:
        sds_target = max(
            [cfg for cfg in base_configs if cfg["group"] == "SdS"],
            key=lambda cfg: float(cfg["Lambda"]),
        )
        rn_target = max(
            [cfg for cfg in base_configs if cfg["group"] == "RN"],
            key=lambda cfg: float(cfg["Q"]),
        )
        configs = [sds_target, rn_target]
        n_seeds = 1
        n_bg = int(args.n_bg if args.n_bg is not None else 1500)
        m_w = int(args.m_w if args.m_w is not None else 500)
        checkpoint_dir = out_dir / "smoke_checkpoints"
        summary_path = out_dir / "smoke_summary.json"
    else:
        configs = base_configs
        n_seeds = int(args.n_seeds if args.n_seeds is not None else default_seeds)
        n_bg = int(args.n_bg if args.n_bg is not None else default_nbg)
        m_w = int(args.m_w if args.m_w is not None else default_mw)
        checkpoint_dir = out_dir / "checkpoints"
        summary_path = out_dir / "summary.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False

    horizon_audits = {}
    for cfg in base_configs:
        margin = _horizon_margin(cfg, TAU_HALF)
        if cfg["M"] > 0.0 and cfg["Q"] >= 0.0:
            required = HORIZON_SAFETY_FRACTION * float(cfg["M"])
            if margin["margin"] is None or float(margin["margin"]) <= required:
                raise AssertionError(
                    f"horizon safety gate failed for {cfg['id']}: {margin}, required>{required}"
                )
            margin["required_margin"] = required
            margin["pass"] = True
        horizon_audits[cfg["id"]] = margin

    sds_audit_cfg = max(
        [cfg for cfg in configs if cfg["group"] == "SdS"],
        key=lambda cfg: float(cfg["Lambda"]),
    )
    rn_audit_cfg = max(
        [cfg for cfg in configs if cfg["group"] == "RN"],
        key=lambda cfg: float(cfg["Q"]),
    )
    audits = {
        "binet_sds": _audit_binet(
            sds_audit_cfg["id"], sds_audit_cfg["M"], sds_audit_cfg["Q"],
            sds_audit_cfg["Lambda"], sds_audit_cfg["r0"],
        ),
        "binet_rn": _audit_binet(
            rn_audit_cfg["id"], rn_audit_cfg["M"], rn_audit_cfg["Q"],
            rn_audit_cfg["Lambda"], rn_audit_cfg["r0"],
        ),
        "transitivity_sds": _audit_transitivity(
            sds_audit_cfg["id"], sds_audit_cfg["M"], sds_audit_cfg["Q"],
            sds_audit_cfg["Lambda"], sds_audit_cfg["r0"], 245001,
        ),
        "transitivity_rn": _audit_transitivity(
            rn_audit_cfg["id"], rn_audit_cfg["M"], rn_audit_cfg["Q"],
            rn_audit_cfg["Lambda"], rn_audit_cfg["r0"], 245002,
        ),
        "horizon_margins": horizon_audits,
    }
    if not audits["binet_sds"]["pass"] or not audits["binet_rn"]["pass"]:
        raise AssertionError(f"Binet audit failed: {audits}")
    if not audits["transitivity_sds"]["pass"] or not audits["transitivity_rn"]["pass"]:
        raise AssertionError(f"transitivity audit failed: {audits}")

    margin_by_id = {cfg["id"]: float(horizon_audits[cfg["id"]]["margin"] or 0.0) for cfg in configs}
    records_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    pending_tasks: List[Dict[str, Any]] = []
    for seed_index in range(n_seeds):
        for cfg_index, cfg in enumerate(configs):
            cid = cfg["id"]
            path = checkpoint_dir / f"{cid}_seed{seed_index:02d}.json"
            seed = _record_seed(cfg_index, seed_index)
            if path.is_file():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if not _validate_checkpoint(saved, cfg, seed_index, n_bg, m_w):
                    raise AssertionError(f"invalid checkpoint: {path}")
                records_map[(cid, seed_index)] = saved["record"]
            else:
                if args.limit_records is not None and len(pending_tasks) >= args.limit_records:
                    continue
                pending_tasks.append({
                    "cfg": cfg,
                    "seed_index": int(seed_index),
                    "seed": int(seed),
                    "n_bg": int(n_bg),
                    "m_w": int(m_w),
                    "preset": str(args.preset),
                    "margin": float(margin_by_id[cid]),
                    "path": str(path),
                })

    if args.workers == 1 or len(pending_tasks) <= 1:
        for task in pending_tasks:
            cfg = task["cfg"]
            cid = cfg["id"]
            seed_index = task["seed_index"]
            print(
                f"[mixed {args.preset} {seed_index + 1}/{n_seeds}] {cid} "
                f"r0={cfg['r0']:.1f} M={cfg['M']:.1f} Q={cfg['Q']:.2f} "
                f"Lambda={cfg['Lambda']:.3f} seed={task['seed']}",
                flush=True,
            )
            _cid, _sidx, rec = _compute_and_save_record(task)
            records_map[(_cid, _sidx)] = rec
            print(
                f"  saved elapsed={rec['elapsed_sec']:.1f}s dip={rec['features']['dipole_cv']:.4f} "
                f"violations={rec['diamond_audit']['violations']}",
                flush=True,
            )
    else:
        print(
            f"[mixed {args.preset}] running {len(pending_tasks)} pending records "
            f"with workers={args.workers} (OMP/OPENBLAS/MKL=1)",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        thread_vars = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        prev_env = {k: os.environ.get(k) for k in thread_vars}
        for k in thread_vars:
            os.environ[k] = "1"
        try:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=int(args.workers),
                mp_context=ctx,
                initializer=_worker_init,
            ) as executor:
                future_to_task = {
                    executor.submit(_compute_and_save_record, task): task
                    for task in pending_tasks
                }
                done_count = 0
                for future in as_completed(future_to_task):
                    cid, seed_index, rec = future.result()
                    records_map[(cid, seed_index)] = rec
                    done_count += 1
                    print(
                        f"  [{done_count}/{len(pending_tasks)}] {cid} seed={seed_index + 1}/{n_seeds} "
                        f"elapsed={rec['elapsed_sec']:.1f}s dip={rec['features']['dipole_cv']:.4f} "
                        f"violations={rec['diamond_audit']['violations']}",
                        flush=True,
                    )
        finally:
            for k, val in prev_env.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val

    records_by_config: Dict[str, List[Dict[str, Any]]] = {
        cfg["id"]: [
            records_map[(cfg["id"], s)]
            for s in range(n_seeds)
            if (cfg["id"], s) in records_map
        ]
        for cfg in configs
    }

    complete = all(len(records_by_config[cfg["id"]]) == n_seeds for cfg in configs)
    if not complete:
        print(
            "Partial mixed-curvature run: completed "
            + ", ".join(f"{cid}={len(records_by_config[cid])}" for cid in records_by_config),
            flush=True,
        )
        return
    if args.smoke:
        smoke_summary = {
            "schema_version": "v2_mixed_curvature_smoke_v1",
            "preset": args.preset,
            "n_seeds": n_seeds,
            "n_bg": n_bg,
            "m_w": m_w,
            "configs": configs,
            "audits": audits,
            "records": records_by_config,
        }
        _finite(smoke_summary)
        summary_path.write_text(json.dumps(smoke_summary, indent=2), encoding="utf-8")
        print(f"mixed-curvature smoke: {summary_path.relative_to(ROOT)}", flush=True)
        print(
            f"smoke audits: Binet SdS={audits['binet_sds']['max_relative_error']:.3e}, "
            f"RN={audits['binet_rn']['max_relative_error']:.3e}, "
            f"transitivity={audits['transitivity_sds']['transitivity_violations'] + audits['transitivity_rn']['transitivity_violations']}",
            flush=True,
        )
        return
    summary = _summarize(records_by_config, audits, configs)
    summary["config_run"] = {
        "preset": args.preset,
        "n_seeds": int(n_seeds),
        "n_bg": int(n_bg),
        "m_w": int(m_w),
        "r0_values": sorted({float(cfg["r0"]) for cfg in configs}),
        "tau_half": TAU_HALF,
        "record_count": int(n_seeds * len(configs)),
    }
    _finite(summary)
    out_path = summary_path
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"mixed-curvature summary: {out_path.relative_to(ROOT)}", flush=True)
    print(
        f"audits: Binet SdS={audits['binet_sds']['max_relative_error']:.3e}, "
        f"RN={audits['binet_rn']['max_relative_error']:.3e}, "
        f"transitivity={summary['overall']['transitivity_violations']}, "
        f"diamond_violations={summary['overall']['diamond_violations']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
