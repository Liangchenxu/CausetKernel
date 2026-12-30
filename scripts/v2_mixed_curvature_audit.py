"""Task 2.2 mixed-curvature Ricci-Weyl audit with per-record checkpoints."""

from __future__ import annotations

import argparse
import json
import math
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
)
from src.v2_spherical_metrics import (
    _general_binet_full,
    static_spherical_binet_bvp_distance,
    static_spherical_optical_distance,
)


OUT_DIR = ROOT / "v2_outputs" / "mixed_curvature"
CHECKPOINT_DIR = OUT_DIR / "checkpoints"
TAU_HALF = 2.5
R0 = 4.0

CONFIGS: List[Dict[str, Any]] = [
    {"id": "Mink", "group": "control", "M": 0.0, "Q": 0.0, "Lambda": 0.0},
    {"id": "dS_L0.005", "group": "dS_control", "M": 0.0, "Q": 0.0, "Lambda": 0.005},
    {"id": "dS_L0.010", "group": "dS_control", "M": 0.0, "Q": 0.0, "Lambda": 0.010},
    {"id": "dS_L0.020", "group": "dS_control", "M": 0.0, "Q": 0.0, "Lambda": 0.020},
    {"id": "Schw_ref", "group": "reference", "M": 1.0, "Q": 0.0, "Lambda": 0.0},
    {"id": "SdS_L0.005", "group": "SdS", "M": 1.0, "Q": 0.0, "Lambda": 0.005},
    {"id": "SdS_L0.010", "group": "SdS", "M": 1.0, "Q": 0.0, "Lambda": 0.010},
    {"id": "SdS_L0.020", "group": "SdS", "M": 1.0, "Q": 0.0, "Lambda": 0.020},
    {"id": "RN_Q0.4", "group": "RN", "M": 1.0, "Q": 0.4, "Lambda": 0.0},
    {"id": "RN_Q0.7", "group": "RN", "M": 1.0, "Q": 0.7, "Lambda": 0.0},
    {"id": "RN_Q0.9", "group": "RN", "M": 1.0, "Q": 0.9, "Lambda": 0.0},
]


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
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _record_seed(config_index: int, seed_index: int) -> int:
    return 240000 + 1000 * int(seed_index) + 10 * int(config_index)


def _validate_checkpoint(
    obj: Dict[str, Any], cfg: Dict[str, Any], seed_index: int,
) -> bool:
    rec = obj.get("record", {})
    audit = rec.get("diamond_audit", {})
    return bool(
        obj.get("config_id") == cfg["id"]
        and int(obj.get("seed_index", -1)) == int(seed_index)
        and abs(float(rec.get("M", -1.0)) - float(cfg["M"])) < 1.0e-15
        and abs(float(rec.get("Q", -1.0)) - float(cfg["Q"])) < 1.0e-15
        and abs(float(rec.get("Lambda", -1.0)) - float(cfg["Lambda"])) < 1.0e-15
        and int(audit.get("checked", 0)) >= 200
        and int(audit.get("violations", 1)) == 0
        and all(math.isfinite(float(v)) for v in rec.get("features", {}).values())
    )


def _audit_binet(
    config_id: str, M: float, Q: float, Lambda: float,
) -> Dict[str, Any]:
    radius_pairs = ((3.7, 3.2), (4.2, 3.0), (4.5, 2.9), (3.5, 4.8))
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
        "M": float(M), "Q": float(Q), "Lambda": float(Lambda),
        "pairs": len(pairs),
        "max_relative_error": float(np.max(rel)),
        "median_relative_error": float(np.median(rel)),
        "max_first_integral_fluctuation": float(np.max(flucts)),
        "gate_threshold": 1.0e-12,
        "pass": bool(float(np.max(rel)) < 1.0e-12),
    }


def _audit_transitivity(
    label: str, M: float, Q: float, Lambda: float, seed: int,
) -> Dict[str, Any]:
    pts, _geom, audit = sample_static_spherical_diamond(
        600, M, Q, Lambda, R0, TAU_HALF, seed=seed, audit_count=200
    )
    D = static_spherical_causal_matrix(pts, M, Q, Lambda)
    violations = int(transitivity_violations(D, device="cuda" if torch.cuda.is_available() else "cpu"))
    return {
        "label": label,
        "M": float(M), "Q": float(Q), "Lambda": float(Lambda),
        "n": 600,
        "seed": int(seed),
        "diamond_audit": audit,
        "transitivity_violations": violations,
        "pass": bool(violations == 0 and int(audit["violations"]) == 0),
    }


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
) -> Dict[str, Any]:
    aggregates = {
        cfg["id"]: _aggregate(records_by_config[cfg["id"]])
        for cfg in CONFIGS
    }
    derived: Dict[str, Dict[str, Any]] = {}
    for ci, cfg in enumerate(CONFIGS):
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
    for cid in ("Schw_ref", "SdS_L0.005", "SdS_L0.010", "SdS_L0.020"):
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
    for cid in ("Schw_ref", "RN_Q0.4", "RN_Q0.7", "RN_Q0.9"):
        row = derived[cid]
        q = float(row["config"]["Q"])
        geom = row["aggregate"]["waist_geometry"]
        rn_rows.append({
            "id": cid,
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

    return {
        "configs": {cfg["id"]: cfg for cfg in CONFIGS},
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
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--n-bg", type=int, default=1500)
    parser.add_argument("--m-w", type=int, default=500)
    parser.add_argument("--limit-records", type=int, default=None)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False

    audits = {
        "binet_sds": _audit_binet("SdS_L0.020", 1.0, 0.0, 0.020),
        "binet_rn": _audit_binet("RN_Q0.9", 1.0, 0.9, 0.0),
        "transitivity_sds": _audit_transitivity("SdS_L0.020", 1.0, 0.0, 0.020, 245001),
        "transitivity_rn": _audit_transitivity("RN_Q0.9", 1.0, 0.9, 0.0, 245002),
    }
    if not audits["binet_sds"]["pass"] or not audits["binet_rn"]["pass"]:
        raise AssertionError(f"Binet audit failed: {audits}")
    if not audits["transitivity_sds"]["pass"] or not audits["transitivity_rn"]["pass"]:
        raise AssertionError(f"transitivity audit failed: {audits}")

    records_by_config: Dict[str, List[Dict[str, Any]]] = {cfg["id"]: [] for cfg in CONFIGS}
    new_done = 0
    for seed_index in range(args.n_seeds):
        for cfg_index, cfg in enumerate(CONFIGS):
            cid = cfg["id"]
            path = CHECKPOINT_DIR / f"{cid}_seed{seed_index:02d}.json"
            seed = _record_seed(cfg_index, seed_index)
            if path.is_file():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if not _validate_checkpoint(saved, cfg, seed_index):
                    raise AssertionError(f"invalid checkpoint: {path}")
                rec = saved["record"]
            else:
                if args.limit_records is not None and new_done >= args.limit_records:
                    continue
                print(
                    f"[mixed {seed_index + 1}/{args.n_seeds}] {cid} "
                    f"M={cfg['M']:.1f} Q={cfg['Q']:.2f} Lambda={cfg['Lambda']:.3f} seed={seed}",
                    flush=True,
                )
                rec = static_spherical_continuum_record(
                    cfg["M"], cfg["Q"], cfg["Lambda"], R0, TAU_HALF, seed,
                    n_bg=args.n_bg, m_w=args.m_w,
                )
                payload = {
                    "schema_version": "v2_mixed_curvature_record_v1",
                    "config_id": cid,
                    "group": cfg["group"],
                    "seed_index": int(seed_index),
                    "record": rec,
                }
                _write_atomic(path, payload)
                new_done += 1
                print(
                    f"  saved elapsed={rec['elapsed_sec']:.1f}s dip={rec['features']['dipole_cv']:.4f} "
                    f"violations={rec['diamond_audit']['violations']}",
                    flush=True,
                )
            records_by_config[cid].append(rec)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    complete = all(len(records_by_config[cfg["id"]]) == args.n_seeds for cfg in CONFIGS)
    if not complete:
        print(
            "Partial mixed-curvature run: completed "
            + ", ".join(f"{cid}={len(records_by_config[cid])}" for cid in records_by_config),
            flush=True,
        )
        return
    summary = _summarize(records_by_config, audits)
    summary["config_run"] = {
        "n_seeds": int(args.n_seeds),
        "n_bg": int(args.n_bg),
        "m_w": int(args.m_w),
        "r0": R0,
        "tau_half": TAU_HALF,
        "record_count": int(args.n_seeds * len(CONFIGS)),
    }
    _finite(summary)
    out_path = OUT_DIR / "summary.json"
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
