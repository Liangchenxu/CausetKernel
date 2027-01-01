"""Summarize checkpointed Strong Schwarzschild continuum seed bundles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp12b_closure_audit import (
    _annotate_task2a_flat,
    _mean_std,
    _schwarzschild_geometry,
    _schwarzschild_rho_bounds,
)
from scripts.exp12b_referee_extensions import _fit_referee_group
from scripts.v2_schwarzschild_continuum import (
    OUT_DIR,
    TAU_HALF,
    V1_SUMMARY,
    _bundle_valid,
    _choose_strong_r0,
)


def _ci_width(item: Dict[str, Any]) -> float:
    lo, hi = item["p_ci95"]
    return float(float(hi) - float(lo))


def _covers_cubic(item: Dict[str, Any]) -> bool:
    lo, hi = item["p_ci95"]
    return bool(float(lo) <= 3.0 <= float(hi))


def _load_bundles(
    n_seeds: int, r0_values: Sequence[float],
) -> Tuple[List[Dict[str, Any]], List[int]]:
    bundles: List[Dict[str, Any]] = []
    missing: List[int] = []
    for j in range(n_seeds):
        path = OUT_DIR / f"seed_{j:03d}.json"
        if not path.is_file():
            missing.append(j)
            continue
        bundle = json.loads(path.read_text(encoding="utf-8"))
        if int(bundle.get("seed_index", -1)) != j or not _bundle_valid(bundle, r0_values):
            raise AssertionError(f"invalid seed checkpoint: {path}")
        bundles.append(bundle)
    return bundles, missing


def _build_flat_controls(bundles: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    records = [bundle["flat_record"] for bundle in bundles]
    first = records[0]
    return {
        "M": 0.0,
        "r0": float(first["r0"]),
        "tau_half": TAU_HALF,
        "N_bg": int(first["N_bg"]),
        "M_w": int(first["M_w"]),
        "samples": len(records),
        "dipole_cv_flat_cont": _mean_std([
            rec["features"]["dipole_cv"] for rec in records
        ]),
        "I2_flat_cont": _mean_std([rec["features"]["I2"] for rec in records]),
        "J3_flat_cont": _mean_std([rec["features"]["J3"] for rec in records]),
        "records": records,
    }


def _build_strong_group(
    bundles: Sequence[Dict[str, Any]], r0_values: Sequence[float],
) -> Dict[str, Any]:
    points: List[Dict[str, Any]] = []
    for ri, r0 in enumerate(r0_values):
        recs = [bundle["strong_records"][ri] for bundle in bundles]
        geom = _schwarzschild_geometry(float(r0), TAU_HALF)
        dip = [float(rec["features"]["dipole_cv"]) for rec in recs]
        skew = [float(rec["features"]["petrov_skew"]) for rec in recs]
        j3 = [float(rec["features"]["J3"]) for rec in recs]
        i2 = [float(rec["features"]["I2"]) for rec in recs]
        eta = [value / geom["cv_geom"] for value in dip] if geom["cv_geom"] > 0 else [0.0]
        r_min = float(_schwarzschild_rho_bounds(1.0, float(r0), TAU_HALF)["r_min"])
        points.append({
            "r0": float(r0),
            "r_min": r_min,
            "r_min_gate_pass": bool(r_min > 2.2),
            "cv_geom": float(geom["cv_geom"]),
            "dipole_cv_cont": _mean_std(dip),
            "petrov_skew_cont": _mean_std(skew),
            "J3_cont": _mean_std(j3),
            "eta_jac_cont": _mean_std(eta),
            "mean_I2": float(np.mean(i2)),
            "std_I2": float(np.std(i2)),
            "records": recs,
        })
    return {
        "tau_half": TAU_HALF,
        "r0_values": [float(x) for x in r0_values],
        "samples_per_r0": len(bundles),
        "points": points,
    }


def _ci_comparison(v1: Dict[str, Any], v2: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for method in ("raw", "delta_amp", "delta_I2"):
        a = v1["methods"][method]["power"]
        b = v2["methods"][method]["power"]
        wa = _ci_width(a)
        wb = _ci_width(b)
        rows.append({
            "method": method,
            "v1_p": float(a["p"]),
            "v1_ci95": [float(x) for x in a["p_ci95"]],
            "v1_ci_width": wa,
            "v1_r2": a["r2"],
            "v1_covers_cubic": _covers_cubic(a),
            "v2_p": float(b["p"]),
            "v2_ci95": [float(x) for x in b["p_ci95"]],
            "v2_ci_width": wb,
            "v2_r2": b["r2"],
            "v2_covers_cubic": _covers_cubic(b),
            "width_ratio_v2_over_v1": float(wb / max(wa, 1.0e-30)),
            "narrowed": bool(wb < wa),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=16)
    args = parser.parse_args()
    r0_values, selection = _choose_strong_r0()
    bundles, missing = _load_bundles(args.n_seeds, r0_values)
    if len(bundles) < 2:
        raise SystemExit(
            f"need at least 2 completed seed bundles; found {len(bundles)}"
        )
    flat = _build_flat_controls(bundles)
    strong = _build_strong_group(bundles, r0_values)
    _annotate_task2a_flat({"strong": strong}, flat)
    fits = _fit_referee_group(strong, flat, 130100)

    v1_summary = json.loads(V1_SUMMARY.read_text(encoding="utf-8"))
    v1_fit = v1_summary["task2A_fits"]["strong"]
    comparison = _ci_comparison(v1_fit, fits)
    provenance_counts: Dict[str, int] = {}
    for bundle in bundles:
        key = str(bundle.get("provenance", "unknown"))
        provenance_counts[key] = provenance_counts.get(key, 0) + 1

    payload = {
        "schema_version": "v2_schwarzschild_summary_v1",
        "target_seeds": int(args.n_seeds),
        "completed_seeds": len(bundles),
        "seed_indices": [int(bundle["seed_index"]) for bundle in bundles],
        "missing_seed_indices": missing,
        "complete_for_target": bool(not missing),
        "provenance_counts": provenance_counts,
        "config": {
            "N_bg": int(flat["N_bg"]),
            "M_w": int(flat["M_w"]),
            "tau_half": TAU_HALF,
            "strong_r0_values": [float(x) for x in r0_values],
            "strong_selection": selection,
        },
        "flat_controls": flat,
        "strong_group": strong,
        "strong_fits": fits,
        "v1_baseline": {
            "samples_per_r0": 4,
            "flat_samples": 4,
            "strong_fits": v1_fit,
        },
        "ci_comparison": comparison,
        "theory_cubic_p": 3.0,
        "all_methods_cover_cubic": bool(all(row["v2_covers_cubic"] for row in comparison)),
    }
    out_path = OUT_DIR / "summary.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"summary: completed={len(bundles)}/{args.n_seeds} "
        f"complete={payload['complete_for_target']}"
    )
    for row in comparison:
        print(
            f"{row['method']}: v1={row['v1_p']:.4f} {row['v1_ci95']} "
            f"width={row['v1_ci_width']:.4f}; "
            f"v2={row['v2_p']:.4f} {row['v2_ci95']} "
            f"width={row['v2_ci_width']:.4f}; ratio={row['width_ratio_v2_over_v1']:.4f}"
        )
    print(f"summary_path: {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
