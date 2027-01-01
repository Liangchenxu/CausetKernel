"""Numerical regression and lightweight speed audit for V7 v1 vs v2."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.curved_sprinkling import (
    sprinkle_kasner_u_4d,
    sprinkle_nariai_diamond_4d,
    sprinkle_schwarzschild_diamond_4d,
)
from src.ppwave_sprinkling import (
    sprinkle_ppwave_diamond_4d_chunked,
    transitivity_violations,
)
from src.v2_weyl_probes import extract_v7_jac_parity_fast_v2
from src.weyl_probes import extract_v7_jac_parity_fast


OUT_DIR = ROOT / "v2_outputs" / "v7_regression"
N = 10000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _relative_error(a: float, b: float) -> float:
    return float(abs(float(a) - float(b)) / max(abs(float(a)), 1.0e-15))


def _generate(family: str, seed: int) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    if family == "Mink":
        D, _ = sprinkle_ppwave_diamond_4d_chunked(
            N, omega=0.0, seed=seed, device=DEVICE, check=True
        )
    elif family == "ppWave":
        D, _ = sprinkle_ppwave_diamond_4d_chunked(
            N, omega=1.215, seed=seed, device=DEVICE, check=True
        )
    elif family == "KasnerD":
        D, _ = sprinkle_kasner_u_4d(
            N, u=1.0, rho=0.08625, seed=seed, device=DEVICE, check=True
        )
    elif family == "Nariai":
        D, _ = sprinkle_nariai_diamond_4d(
            N, eta0=1.02, seed=seed, device=DEVICE, check=True
        )
    elif family == "Schwarzschild":
        D, _ = sprinkle_schwarzschild_diamond_4d(
            N, M=1.0, r0=4.0, tau_half=3.1, seed=seed,
            device=DEVICE, check=True,
        )
    else:
        raise ValueError(family)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return D, float(time.perf_counter() - t0)


def _compare_outputs(v1: Dict[str, Any], v2: Dict[str, Any]) -> Dict[str, Any]:
    waist_equal = bool(np.array_equal(v1["waist_idx"], v2["waist_idx"]))
    mu1 = np.asarray(v1["mu"], dtype=np.float64)
    mu2 = np.asarray(v2["mu"], dtype=np.float64)
    mu_rel = np.abs(mu1 - mu2) / np.maximum(np.abs(mu1), 1.0e-15)
    feature_errors = {}
    for key in ("dipole_cv", "petrov_skew", "I2", "I3", "J3"):
        feature_errors[key] = _relative_error(
            v1["features"][key], v2["features"][key]
        )
    return {
        "waist_equal": waist_equal,
        "top3_mu_rel_err": [float(x) for x in mu_rel[:3]],
        "feature_rel_err": feature_errors,
        "max_rel_err": float(max(
            [float(x) for x in mu_rel[:3]] + list(feature_errors.values())
        )),
    }


def _ensemble_invariants(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    return {
        "mean_I2": float(np.mean([r["I2"] for r in records])),
        "mean_I3": float(np.mean([r["I3"] for r in records])),
    }


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    specs: List[Tuple[str, Tuple[int, int]]] = [
        ("Mink", (128000, 128001)),
        ("ppWave", (128200, 128201)),
        ("KasnerD", (128300, 128301)),
        ("Nariai", (128400, 128401)),
        ("Schwarzschild", (128500, 128501)),
    ]
    rows: List[Dict[str, Any]] = []
    by_family: Dict[str, List[Dict[str, Any]]] = {family: [] for family, _ in specs}

    for family, seeds in specs:
        for seed in seeds:
            D, gen_sec = _generate(family, seed)
            trans = int(transitivity_violations(D, device=DEVICE))
            torch.cuda.synchronize() if DEVICE == "cuda" else None
            t0 = time.perf_counter()
            v1 = extract_v7_jac_parity_fast(D, waist_frac=0.50, device=DEVICE)
            torch.cuda.synchronize() if DEVICE == "cuda" else None
            t1 = time.perf_counter()
            t2 = time.perf_counter()
            v2 = extract_v7_jac_parity_fast_v2(D, waist_frac=0.50, device=DEVICE)
            torch.cuda.synchronize() if DEVICE == "cuda" else None
            t3 = time.perf_counter()
            comp = _compare_outputs(v1, v2)
            row = {
                "family": family,
                "seed": int(seed),
                "generation_sec": gen_sec,
                "transitivity_violations": trans,
                "v1_sec": float(t1 - t0),
                "v2_sec": float(t3 - t2),
                "comparison": comp,
                "v1": {
                    "features": {k: float(v1["features"][k]) for k in ("dipole_cv", "petrov_skew", "I2", "I3", "J3")},
                    "mu_top3": [float(x) for x in v1["mu"][:3]],
                },
                "v2": {
                    "features": {k: float(v2["features"][k]) for k in ("dipole_cv", "petrov_skew", "I2", "I3", "J3")},
                    "mu_top3": [float(x) for x in v2["mu"][:3]],
                },
            }
            rows.append(row)
            by_family[family].append({"features": v1["features"], "v2_features": v2["features"]})
            print(
                f"{family} seed={seed} waist={comp['waist_equal']} "
                f"max_rel={comp['max_rel_err']:.3e} trans={trans}",
                flush=True,
            )
            del D, v1, v2
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

    # Ensemble-subtracted second/third invariants relative to the Mink controls.
    flat_v1 = _ensemble_invariants([r["features"] for r in by_family["Mink"]])
    flat_v2 = _ensemble_invariants([r["v2_features"] for r in by_family["Mink"]])
    denoised_rows = []
    for family, _ in specs[1:]:
        cur_v1 = _ensemble_invariants([r["features"] for r in by_family[family]])
        cur_v2 = _ensemble_invariants([r["v2_features"] for r in by_family[family]])
        d_i2_v1 = cur_v1["mean_I2"] - flat_v1["mean_I2"]
        d_i3_v1 = cur_v1["mean_I3"] - flat_v1["mean_I3"]
        d_i2_v2 = cur_v2["mean_I2"] - flat_v2["mean_I2"]
        d_i3_v2 = cur_v2["mean_I3"] - flat_v2["mean_I3"]
        j3_v1 = (
            float(np.sqrt(6.0) * d_i3_v1 / max(d_i2_v1 ** 1.5, 1.0e-15))
            if d_i2_v1 > 1.0e-15 else 0.0
        )
        j3_v2 = (
            float(np.sqrt(6.0) * d_i3_v2 / max(d_i2_v2 ** 1.5, 1.0e-15))
            if d_i2_v2 > 1.0e-15 else 0.0
        )
        denoised_rows.append({
            "family": family,
            "v1": {"Delta_I2": d_i2_v1, "Delta_I3": d_i3_v1, "J3_debiased": j3_v1},
            "v2": {"Delta_I2": d_i2_v2, "Delta_I3": d_i3_v2, "J3_debiased": j3_v2},
            "Delta_I2_rel_err": _relative_error(d_i2_v1, d_i2_v2),
            "Delta_I3_rel_err": _relative_error(d_i3_v1, d_i3_v2),
            "J3_debiased_rel_err": _relative_error(j3_v1, j3_v2),
        })

    # Fair timing on one fixed ppWave matrix, alternating v1/v2 for three rounds.
    D_bench, gen_bench = _generate("ppWave", 128200)
    for fn in (extract_v7_jac_parity_fast, extract_v7_jac_parity_fast_v2):
        fn(D_bench, waist_frac=0.50, device=DEVICE)
    v1_times: List[float] = []
    v2_times: List[float] = []
    for round_idx in range(3):
        order = (("v1", extract_v7_jac_parity_fast), ("v2", extract_v7_jac_parity_fast_v2))
        if round_idx % 2:
            order = tuple(reversed(order))
        for label, fn in order:
            torch.cuda.synchronize() if DEVICE == "cuda" else None
            t0 = time.perf_counter()
            fn(D_bench, waist_frac=0.50, device=DEVICE)
            torch.cuda.synchronize() if DEVICE == "cuda" else None
            elapsed = float(time.perf_counter() - t0)
            (v1_times if label == "v1" else v2_times).append(elapsed)
    v1_med = float(statistics.median(v1_times))
    v2_med = float(statistics.median(v2_times))

    # Small CPU fallback check.
    D_cpu, _ = sprinkle_ppwave_diamond_4d_chunked(
        600, omega=0.0, seed=128999, device="cpu", check=True
    )
    cpu_v1 = extract_v7_jac_parity_fast(D_cpu, waist_frac=0.50, device="cpu")
    cpu_v2 = extract_v7_jac_parity_fast_v2(D_cpu, waist_frac=0.50, device="cpu")
    cpu_comp = _compare_outputs(cpu_v1, cpu_v2)

    max_sample_rel = max(row["comparison"]["max_rel_err"] for row in rows)
    waist_mismatches = sum(not row["comparison"]["waist_equal"] for row in rows)
    max_denoised_rel = max(
        max(
            row["Delta_I2_rel_err"],
            row["Delta_I3_rel_err"],
            row["J3_debiased_rel_err"],
        )
        for row in denoised_rows
    )
    max_all_rel = max(
        max_sample_rel, max_denoised_rel, cpu_comp["max_rel_err"]
    )
    trans_violations = sum(row["transitivity_violations"] for row in rows if row["family"] != "Mink")

    payload = {
        "config": {
            "n": N,
            "device": DEVICE,
            "families": {family: list(seeds) for family, seeds in specs},
            "cpu_fallback_n": 600,
        },
        "gate": {
            "threshold": 1.0e-13,
            "max_relative_error": float(max_all_rel),
            "waist_mismatches": int(waist_mismatches),
            "curved_transitivity_violations": int(trans_violations),
            "pass": bool(
                max_all_rel < 1.0e-13
                and waist_mismatches == 0
                and trans_violations == 0
            ),
        },
        "records": rows,
        "denoised": denoised_rows,
        "cpu_fallback": cpu_comp,
        "benchmark": {
            "sprinkling_sec": gen_bench,
            "v1_times_sec": v1_times,
            "v2_times_sec": v2_times,
            "v1_median_sec": v1_med,
            "v2_median_sec": v2_med,
            "v7_speedup": float(v1_med / v2_med),
            "pipeline_v1_sec": float(gen_bench + v1_med),
            "pipeline_v2_sec": float(gen_bench + v2_med),
            "pipeline_speedup": float((gen_bench + v1_med) / (gen_bench + v2_med)),
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "regression.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["gate"], indent=2))
    print(json.dumps(payload["benchmark"], indent=2))
    print(f"regression: {out_path.relative_to(ROOT)}")
    if not payload["gate"]["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
