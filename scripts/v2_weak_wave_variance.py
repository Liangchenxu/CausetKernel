"""Task 2.2 weak-wave variance reduction on Minkowski and low-amplitude pp-waves."""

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
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ppwave_sprinkling import sprinkle_ppwave_diamond_4d_chunked
from src.v2_weyl_probes import extract_v7_jac_parity_fast_v2


OUT_DIR = ROOT / "v2_outputs" / "weak_wave_v2"
CHECKPOINT_DIR = OUT_DIR / "checkpoints"
V1_SUMMARY = ROOT / "results" / "exp12b_closure_audit" / "summary.json"

N_LEVELS = (2000, 5000, 10000, 15000)
N_MINK = 24
N_CAL = 12
CAL_OMEGA = 0.9
WEAK_N = 15000
N_WEAK = 16
WEAK_OMEGAS = (0.35, 0.50)
K_ENSEMBLE = 8
H0 = 0.01
TARGET_SNR = 3.0


def _finite(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            _finite(value, f"{path}/{key}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            _finite(value, f"{path}/{index}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"non-finite value at {path}: {obj}")


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    _finite(payload)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _ppwave_cv_geom(omega: float) -> float:
    if abs(omega) < 1.0e-10:
        return 0.0
    half = 0.5 * float(omega)
    axes_sq = np.array([
        math.tan(half) / half,
        1.0,
        math.tanh(half) / half,
    ], dtype=np.float64)
    return float(np.std(axes_sq) / np.mean(axes_sq))


def _spectral_feature(mu: Sequence[float]) -> np.ndarray:
    top = np.asarray(mu[:3], dtype=np.float64)
    mean3 = max(float(top.mean()), 1.0e-15)
    delta = (top - mean3) / mean3
    return np.array([delta[0], delta[1]], dtype=np.float64)


def _record_valid(rec: Dict[str, Any]) -> bool:
    try:
        return bool(
            len(rec.get("mu", [])) >= 6
            and all(math.isfinite(float(x)) for x in rec["mu"][:6])
            and all(math.isfinite(float(v)) for v in rec["features"].values())
        )
    except (TypeError, ValueError):
        return False


def _generate_record(
    checkpoint_path: Path, n: int, omega: float, seed: int, kind: str, sample_index: int,
) -> Dict[str, Any]:
    if checkpoint_path.is_file():
        rec = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if not _record_valid(rec) or int(rec.get("n", -1)) != int(n) or float(rec.get("omega", -1.0)) != float(omega):
            raise AssertionError(f"invalid checkpoint: {checkpoint_path}")
        return rec
    t0 = time.perf_counter()
    D, _ = sprinkle_ppwave_diamond_4d_chunked(
        int(n), omega=float(omega), seed=int(seed), device="cuda", check=True
    )
    torch.cuda.synchronize()
    t_gen = time.perf_counter() - t0
    out = extract_v7_jac_parity_fast_v2(D, waist_frac=0.50, device="cuda")
    torch.cuda.synchronize()
    rec = {
        "schema_version": "v2_weak_wave_sample_v1",
        "kind": kind,
        "n": int(n),
        "omega": float(omega),
        "seed": int(seed),
        "sample_index": int(sample_index),
        "mu": [float(x) for x in out["mu"][:6]],
        "features": {str(k): float(v) for k, v in out["features"].items()},
        "generation_sec": float(t_gen),
        "extract_sec": float(time.perf_counter() - t0 - t_gen),
    }
    _atomic_json(checkpoint_path, rec)
    return rec


def _fit_team(
    mink: Sequence[Dict[str, Any]],
    cal: Sequence[Dict[str, Any]],
    cv_cal: float,
) -> Dict[str, Any]:
    Xm = np.vstack([_spectral_feature(rec["mu"]) for rec in mink])
    Xc = np.vstack([_spectral_feature(rec["mu"]) for rec in cal])
    dip_m = np.asarray([rec["features"]["dipole_cv"] for rec in mink], dtype=np.float64)
    dip_c = np.asarray([rec["features"]["dipole_cv"] for rec in cal], dtype=np.float64)
    mu_x = Xm.mean(axis=0)
    cov = np.cov(Xm, rowvar=False, ddof=0)
    cov = cov + (0.10 * max(float(np.trace(cov)) / 2.0, 1.0e-12) + 1.0e-12) * np.eye(2)
    inv = np.linalg.inv(cov)
    direction = Xc.mean(axis=0) - mu_x
    denom = float(direction @ inv @ direction)
    if denom <= 1.0e-15:
        raise AssertionError("degenerate calibration direction")
    w_proj = (inv @ direction) / denom
    mu_dip = float(dip_m.mean())
    raw_cal_delta = float(dip_c.mean() - mu_dip)
    if abs(raw_cal_delta) <= 1.0e-12:
        raise AssertionError("zero raw calibration response")
    raw_scale = float(cv_cal / raw_cal_delta)

    raw_m = raw_scale * (dip_m - mu_dip)
    proj_m = cv_cal * ((Xm - mu_x) @ w_proj)
    cov2 = np.cov(np.column_stack([raw_m, proj_m]), rowvar=False, ddof=0)
    cov2 = cov2 + (0.10 * max(float(np.trace(cov2)) / 2.0, 1.0e-12) + 1.0e-12) * np.eye(2)
    inv2 = np.linalg.inv(cov2)
    raw_cal = raw_scale * (dip_c - mu_dip)
    proj_cal = cv_cal * ((Xc - mu_x) @ w_proj)
    signal = np.array([float(raw_cal.mean()), float(proj_cal.mean())], dtype=np.float64)
    denom2 = float(signal @ inv2 @ signal)
    w_gls = (inv2 @ signal) * (float(cv_cal) / denom2)
    return {
        "mu_x": mu_x,
        "mu_dip": mu_dip,
        "w_proj": w_proj,
        "raw_scale": raw_scale,
        "w_gls": w_gls,
        "cv_cal": float(cv_cal),
        "calibration_direction": direction,
    }


def _apply_team(rec: Dict[str, Any], team: Dict[str, Any]) -> Dict[str, float]:
    x = _spectral_feature(rec["mu"])
    dip = float(rec["features"]["dipole_cv"])
    raw_dipole_delta = float(dip - team["mu_dip"])
    raw_cv = float(team["raw_scale"] * raw_dipole_delta)
    proj = float(team["cv_cal"] * ((x - team["mu_x"]) @ team["w_proj"]))
    gls = float(team["w_gls"][0] * raw_cv + team["w_gls"][1] * proj)
    return {
        "raw_dipole_delta": raw_dipole_delta,
        "raw_cv": raw_cv,
        "projected_cv": proj,
        "gls_cv": gls,
    }


def _crossfit_mink(
    mink: Sequence[Dict[str, Any]],
    cal: Sequence[Dict[str, Any]],
    cv_cal: float,
) -> Dict[str, np.ndarray]:
    n = len(mink)
    keys = ("raw_dipole_delta", "raw_cv", "projected_cv", "gls_cv")
    out = {key: np.empty(n, dtype=np.float64) for key in keys}
    for fold in range(3):
        test_idx = [i for i in range(n) if i % 3 == fold]
        train_idx = [i for i in range(n) if i % 3 != fold]
        cal_test_idx = [i for i in range(len(cal)) if i % 3 == fold]
        del cal_test_idx
        cal_train_idx = [i for i in range(len(cal)) if i % 3 != fold]
        team = _fit_team(
            [mink[i] for i in train_idx],
            [cal[i] for i in cal_train_idx],
            cv_cal,
        )
        for i in test_idx:
            values = _apply_team(mink[i], team)
            for key in keys:
                out[key][i] = values[key]
    return out


def _bootstrap_mean_ci(values: Sequence[float], seed: int = 0, n_boot: int = 2000) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    boots = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        boots[i] = float(arr[rng.integers(0, arr.size, arr.size)].mean())
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "rms": float(np.sqrt(np.mean(arr * arr))),
        "ci95": ci,
        "contains_zero": bool(ci[0] <= 0.0 <= ci[1]),
    }


def _fit_power(ns: Sequence[float], values: Sequence[float], seed: int = 0) -> Dict[str, Any]:
    x = np.asarray(ns, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if np.any(x <= 0.0) or np.any(y <= 0.0):
        raise AssertionError("power fit requires positive arrays")
    lx, ly = np.log(x), np.log(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    r2 = 1.0 - float(np.sum((ly - pred) ** 2)) / max(float(np.sum((ly - ly.mean()) ** 2)), 1.0e-30)
    rng = np.random.default_rng(int(seed))
    alphas = []
    for _ in range(2000):
        idx = rng.integers(0, x.size, x.size)
        if np.unique(idx).size < 2:
            continue
        s, _b = np.polyfit(lx[idx], ly[idx], 1)
        alphas.append(float(-s))
    return {
        "c": float(math.exp(intercept)),
        "alpha": float(-slope),
        "alpha_ci95": [
            float(np.percentile(alphas, 2.5)),
            float(np.percentile(alphas, 97.5)),
        ],
        "r2": float(r2),
    }


def _budget(fit: Dict[str, Any], response: float) -> Dict[str, float]:
    target_noise = float(response) / TARGET_SNR
    n_single = (float(fit["c"]) / target_noise) ** (1.0 / float(fit["alpha"]))
    n_per = (float(fit["c"]) / (target_noise * math.sqrt(K_ENSEMBLE))) ** (
        1.0 / float(fit["alpha"])
    )
    return {
        "target_noise": target_noise,
        "single_diamond_N_req": float(n_single),
        "ensemble_N_per_diamond": float(n_per),
        "ensemble_total_elements": float(K_ENSEMBLE * n_per),
    }


def _quadrature_budget(
    floor_fit: Dict[str, Any],
    sigma_fit: Dict[str, Any],
    linear_amplitude: float,
) -> Dict[str, Any]:
    """Solve sqrt(K)*(sqrt(f(n)^2+a^2)-f(n))/sigma(n)=3."""
    def snr(log_n: float, k: int) -> float:
        n = math.exp(log_n)
        floor = floor_fit["c"] * n ** (-floor_fit["alpha"])
        sigma = sigma_fit["c"] * n ** (-sigma_fit["alpha"])
        delta = math.sqrt(floor * floor + linear_amplitude * linear_amplitude) - floor
        return math.sqrt(k) * delta / max(sigma, 1.0e-30)

    out: Dict[str, Any] = {
        "linear_amplitude": float(linear_amplitude),
        "target_snr": TARGET_SNR,
        "single_diamond": {},
        "ensemble": {"K": K_ENSEMBLE},
    }
    for label, k in (("single_diamond", 1), ("ensemble", K_ENSEMBLE)):
        lo = math.log(1.0e2)
        hi = math.log(1.0e12)
        if snr(lo, k) >= TARGET_SNR or snr(hi, k) <= TARGET_SNR:
            raise AssertionError("quadrature budget root is not bracketed")
        root = math.exp(brentq(
            lambda log_n: snr(log_n, k) - TARGET_SNR, lo, hi,
            xtol=1.0e-12, rtol=1.0e-12,
        ))
        out[label].update({
            "N_per_diamond": float(root),
            "total_elements": float(k * root),
        })
    return out


def _centered_i2_oof(mink: Sequence[Dict[str, Any]]) -> np.ndarray:
    vals = np.asarray([rec["features"]["I2"] for rec in mink], dtype=np.float64)
    out = np.empty_like(vals)
    for fold in range(3):
        test = np.arange(vals.size) % 3 == fold
        train = ~test
        out[test] = vals[test] - vals[train].mean()
    return out


def _measure_i2_response(
    mink: Sequence[Dict[str, Any]],
    cal: Sequence[Dict[str, Any]],
    weak_by_omega: Dict[float, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    flat_values = np.asarray([rec["features"]["I2"] for rec in mink], dtype=np.float64)
    flat_mean = float(flat_values.mean())
    datasets = [(CAL_OMEGA, cal)] + [
        (omega, weak_by_omega[omega]) for omega in sorted(weak_by_omega)
    ]
    points = []
    xs, ys, weights = [], [], []
    for omega, records in datasets:
        vals = np.asarray([rec["features"]["I2"] for rec in records], dtype=np.float64)
        cv2 = _ppwave_cv_geom(omega) ** 2
        delta = float(vals.mean() - flat_mean)
        se = float(vals.std(ddof=0) / math.sqrt(vals.size))
        points.append({
            "omega": float(omega), "cv_geom": float(_ppwave_cv_geom(omega)),
            "cv_geom_sq": float(cv2), "n_samples": int(vals.size),
            "delta_I2": delta, "se": se,
            "slope_at_point": float(delta / max(cv2, 1.0e-30)),
        })
        xs.append(cv2)
        ys.append(delta)
        weights.append(vals.size / max(float(vals.var(ddof=0)), 1.0e-30))
    xa, ya, wa = np.asarray(xs), np.asarray(ys), np.asarray(weights)
    slope = float(np.sum(wa * xa * ya) / np.sum(wa * xa * xa))
    chi2 = float(np.sum(wa * (ya - slope * xa) ** 2))
    dof = max(len(points) - 1, 1)
    slope_se = float(math.sqrt(max(chi2 / dof, 0.0) / np.sum(wa * xa * xa)))
    for point in points:
        point["predicted_delta_I2"] = float(slope * point["cv_geom_sq"])
        point["ratio_measured_over_predicted"] = float(
            point["delta_I2"] / max(point["predicted_delta_I2"], 1.0e-30)
        )
    return {
        "definition": "Delta_I2 = b * cv_geom^2; inverse-variance weighted origin fit",
        "measured_slope_b": slope,
        "measured_slope_se": slope_se,
        "points": points,
    }


def _weak_bootstrap(
    mink: Sequence[Dict[str, Any]],
    cal: Sequence[Dict[str, Any]],
    weak: Sequence[Dict[str, Any]],
    omega: float,
    seed: int,
) -> Dict[str, Any]:
    cv_cal = _ppwave_cv_geom(CAL_OMEGA)
    team = _fit_team(mink, cal, cv_cal)
    direct = [_apply_team(rec, team) for rec in weak]
    raw_direct = np.asarray([rec["features"]["dipole_cv"] for rec in weak], dtype=np.float64)
    mink_dip = np.asarray([rec["features"]["dipole_cv"] for rec in mink], dtype=np.float64)
    direct_raw_mean_diff = float(raw_direct.mean() - mink_dip.mean())
    rng = np.random.default_rng(int(seed))
    keys = ("raw_dipole_delta", "raw_cv", "projected_cv", "gls_cv", "raw_mean_diff")
    boots = {key: [] for key in keys}
    for _ in range(2000):
        m_idx = rng.integers(0, len(mink), len(mink))
        c_idx = rng.integers(0, len(cal), len(cal))
        w_idx = rng.integers(0, len(weak), len(weak))
        team_b = _fit_team(
            [mink[i] for i in m_idx], [cal[i] for i in c_idx], cv_cal
        )
        applied = [_apply_team(weak[i], team_b) for i in w_idx]
        for key in ("raw_dipole_delta", "raw_cv", "projected_cv", "gls_cv"):
            boots[key].append(float(np.mean([x[key] for x in applied])))
        boots["raw_mean_diff"].append(
            float(np.mean([weak[i]["features"]["dipole_cv"] for i in w_idx])
                  - np.mean([mink[i]["features"]["dipole_cv"] for i in m_idx]))
        )
    result: Dict[str, Any] = {
        "omega": float(omega),
        "analytic_cv_geom": float(_ppwave_cv_geom(omega)),
        "raw_dipole_mean_obs": float(raw_direct.mean()),
        "raw_dipole_mean_flat": float(mink_dip.mean()),
    }
    for key in keys:
        direct_key = key
        if key == "raw_mean_diff":
            estimate = direct_raw_mean_diff
        else:
            estimate = float(np.mean([x[direct_key] for x in direct]))
        b = np.asarray(boots[key], dtype=np.float64)
        ci = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        se = float(b.std(ddof=0))
        result[key] = {
            "estimate": float(estimate),
            "se": se,
            "ci95": ci,
            "snr": float(abs(estimate) / max(se, 1.0e-15)),
            "positive_at_95": bool(ci[0] > 0.0),
        }
    for key in ("projected_cv", "gls_cv"):
        result[f"{key}_over_analytic"] = float(
            result[key]["estimate"] / max(result["analytic_cv_geom"], 1.0e-15)
        )
    return result


def _run_detection(
    omega: float,
    n_diamonds: int,
    output_dir: str,
) -> None:
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    mink_paths = sorted(CHECKPOINT_DIR.glob(f"mink_n{WEAK_N}_*.json"))
    cal_paths = sorted(CHECKPOINT_DIR.glob(f"cal_n{WEAK_N}_*.json"))
    if len(mink_paths) < 2 or len(cal_paths) < 2:
        raise FileNotFoundError(
            "existing n=15000 Mink/ppWave calibration checkpoints are required"
        )
    mink = [json.loads(path.read_text(encoding="utf-8")) for path in mink_paths]
    cal = [json.loads(path.read_text(encoding="utf-8")) for path in cal_paths]
    for rec in mink + cal:
        if not _record_valid(rec):
            raise AssertionError("invalid n=15000 calibration checkpoint")
    records: List[Dict[str, Any]] = []
    for i in range(int(n_diamonds)):
        path = out_dir / f"detect_omega{omega:.2f}_n{WEAK_N}_{i:02d}.json"
        if path.is_file():
            rec = json.loads(path.read_text(encoding="utf-8"))
            if not _record_valid(rec) or int(rec.get("n", -1)) != WEAK_N or abs(float(rec.get("omega", -1.0)) - omega) > 1.0e-12:
                raise AssertionError(f"invalid detection checkpoint: {path}")
            print(f"resume detection {i+1}/{n_diamonds}: {path.name}", flush=True)
        else:
            seed = 300000 + int(round(omega * 1000.0)) * 100 + i
            print(f"run detection {i+1}/{n_diamonds}: omega={omega:.2f} seed={seed}", flush=True)
            rec = _generate_record(
                path, WEAK_N, float(omega), seed, "ppWave_detect", i
            )
            print(
                f"  saved dipole={rec['features']['dipole_cv']:.5f} "
                f"I2={rec['features']['I2']:.6f}",
                flush=True,
            )
        records.append(rec)
    result = _weak_bootstrap(
        mink, cal, records, float(omega),
        seed=310000 + int(round(omega * 1000.0)),
    )
    payload = {
        "schema_version": "v2_weak_wave_detection_v1",
        "omega": float(omega),
        "n": WEAK_N,
        "requested_diamonds": int(n_diamonds),
        "completed_diamonds": len(records),
        "complete": bool(len(records) == int(n_diamonds)),
        "checkpoint_dir": str(out_dir.relative_to(ROOT)),
        "mink_controls_used": len(mink),
        "calibration_controls_used": len(cal),
        "result": result,
    }
    _finite(payload)
    summary_path = out_dir / "detect_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"detection summary: {summary_path.relative_to(ROOT)} "
        f"SNR(raw/proj/gls)="
        f"{result['raw_mean_diff']['snr']:.2f}/"
        f"{result['projected_cv']['snr']:.2f}/{result['gls_cv']['snr']:.2f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument("--detect-omega", type=float, default=None)
    parser.add_argument("--n-diamonds", type=int, default=24)
    parser.add_argument(
        "--output-dir", type=str,
        default=str(OUT_DIR / "detect"),
    )
    args = parser.parse_args()
    if args.detect_omega is not None:
        _run_detection(args.detect_omega, args.n_diamonds, args.output_dir)
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    cv_cal = _ppwave_cv_geom(CAL_OMEGA)
    records_by_n: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
    for n in N_LEVELS:
        mink = []
        cal = []
        limit_m = N_MINK if args.limit_per_group is None else min(N_MINK, args.limit_per_group)
        limit_c = N_CAL if args.limit_per_group is None else min(N_CAL, args.limit_per_group)
        for i in range(limit_m):
            path = CHECKPOINT_DIR / f"mink_n{n}_{i:02d}.json"
            rec = _generate_record(
                path, n, 0.0, 260000 + N_LEVELS.index(n) * 1000 + i,
                "Mink", i,
            )
            mink.append(rec)
        for i in range(limit_c):
            path = CHECKPOINT_DIR / f"cal_n{n}_{i:02d}.json"
            rec = _generate_record(
                path, n, CAL_OMEGA, 270000 + N_LEVELS.index(n) * 1000 + i,
                "ppWave_cal", i,
            )
            cal.append(rec)
        records_by_n[n] = {"Mink": mink, "cal": cal}
        print(f"Mink/calibration complete for n={n}: {len(mink)}/{len(cal)}", flush=True)

    if args.limit_per_group is not None:
        print("Partial run only; skipping aggregate summary.", flush=True)
        return

    level_rows = []
    for level_index, n in enumerate(N_LEVELS):
        mink = records_by_n[n]["Mink"]
        cal = records_by_n[n]["cal"]
        oof = _crossfit_mink(mink, cal, cv_cal)
        raw_mean_floor = float(np.mean([r["features"]["dipole_cv"] for r in mink]))
        zeros = {}
        for key in ("raw_dipole_delta", "raw_cv", "projected_cv", "gls_cv"):
            stat = _bootstrap_mean_ci(oof[key], seed=271000 + level_index * 10 + len(key))
            zeros[key] = stat
        i2_oof = _centered_i2_oof(mink)
        i2_stat = _bootstrap_mean_ci(i2_oof, seed=272000 + level_index)
        level_rows.append({
            "n": int(n),
            "v1_raw_mean_dipole": raw_mean_floor,
            "raw_centered_std_dipole": zeros["raw_dipole_delta"]["std"],
            "raw_centered_mean_dipole": zeros["raw_dipole_delta"]["mean"],
            "raw_cv_rms": zeros["raw_cv"]["rms"],
            "projected_rms_cv": zeros["projected_cv"]["rms"],
            "gls_rms_cv": zeros["gls_cv"]["rms"],
            "i2_centered_rms": i2_stat["rms"],
            "zero_false_positive": {
                "raw_dipole_delta": zeros["raw_dipole_delta"],
                "projected_cv": zeros["projected_cv"],
                "gls_cv": zeros["gls_cv"],
                "I2_centered": i2_stat,
            },
        })
        print(
            f"n={n} floor={raw_mean_floor:.5f} raw_std={zeros['raw_dipole_delta']['std']:.5f} "
            f"proj_rms={zeros['projected_cv']['rms']:.5f} gls_rms={zeros['gls_cv']['rms']:.5f}",
            flush=True,
        )

    v1_summary = json.loads(V1_SUMMARY.read_text(encoding="utf-8"))
    bombelli = v1_summary["bombelli_scaling"]
    eta_jac = float(bombelli["eta_jac_linear"])
    ns = [row["n"] for row in level_rows]
    fits = {
        "v1_raw_mean_floor_current": _fit_power(ns, [r["v1_raw_mean_dipole"] for r in level_rows], 272001),
        "raw_centered_dipole": _fit_power(ns, [r["raw_centered_std_dipole"] for r in level_rows], 272002),
        "projected_linear_unbiased": _fit_power(ns, [r["projected_rms_cv"] for r in level_rows], 272003),
        "gls_multidiamond": _fit_power(ns, [r["gls_rms_cv"] for r in level_rows], 272004),
        "I2_centered": _fit_power(ns, [r["i2_centered_rms"] for r in level_rows], 272005),
    }
    responses = {
        "v1_raw_mean_floor_current": eta_jac * H0,
        "raw_centered_dipole": eta_jac * H0,
        "projected_linear_unbiased": H0,
        "gls_multidiamond": H0,
    }
    deprecated_linear_budgets = {
        key: _budget(fits[key], responses[key]) for key in responses
    }

    weak_results = []
    weak_by_omega: Dict[float, List[Dict[str, Any]]] = {}
    mink_15 = records_by_n[WEAK_N]["Mink"]
    cal_15 = records_by_n[WEAK_N]["cal"]
    for omega_index, omega in enumerate(WEAK_OMEGAS):
        weak_records = []
        for i in range(N_WEAK):
            path = CHECKPOINT_DIR / f"weak_omega{omega:.2f}_n{WEAK_N}_{i:02d}.json"
            rec = _generate_record(
                path, WEAK_N, omega, 280000 + omega_index * 1000 + i,
                "ppWave_weak", i,
            )
            weak_records.append(rec)
        result = _weak_bootstrap(
            mink_15, cal_15, weak_records, omega,
            seed=281000 + omega_index,
        )
        weak_by_omega[omega] = weak_records
        weak_results.append(result)
        print(
            f"weak omega={omega:.2f} raw_diff={result['raw_mean_diff']['estimate']:.5f} "
            f"proj={result['projected_cv']['estimate']:.5f} gls={result['gls_cv']['estimate']:.5f} "
            f"SNR(raw/proj/gls)="
            f"{result['raw_mean_diff']['snr']:.2f}/"
            f"{result['projected_cv']['snr']:.2f}/{result['gls_cv']['snr']:.2f}",
            flush=True,
        )

    floor_fit = fits["v1_raw_mean_floor_current"]
    sigma_fit = fits["raw_centered_dipole"]
    linear_amplitude = eta_jac * H0
    quadrature_budget = _quadrature_budget(
        floor_fit, sigma_fit, linear_amplitude
    )
    floor_15000 = floor_fit["c"] * WEAK_N ** (-floor_fit["alpha"])
    quadrature_validation = []
    for result in weak_results:
        omega = float(result["omega"])
        predicted = float(
            math.sqrt(floor_15000 ** 2 + (eta_jac * result["analytic_cv_geom"]) ** 2)
            - floor_15000
        )
        measured = result["raw_mean_diff"]
        z_score = float((measured["estimate"] - predicted) / max(measured["se"], 1.0e-15))
        quadrature_validation.append({
            "omega": omega,
            "predicted_raw_diff": predicted,
            "measured_raw_diff": float(measured["estimate"]),
            "measured_se": float(measured["se"]),
            "z_score_measured_minus_predicted": z_score,
            "consistent_within_2sigma": bool(abs(z_score) <= 2.0),
        })

    i2_response = _measure_i2_response(mink_15, cal_15, weak_by_omega)
    slope_b = float(i2_response["measured_slope_b"])
    slope_se = float(i2_response["measured_slope_se"])
    target_i2 = float(slope_b * H0 * H0)
    i2_budget = _budget(fits["I2_centered"], target_i2)
    b_lo = max(slope_b - slope_se, 1.0e-15)
    b_hi = slope_b + slope_se
    budget_lo = _budget(fits["I2_centered"], b_lo * H0 * H0)
    budget_hi = _budget(fits["I2_centered"], b_hi * H0 * H0)

    v1_published = {
        "fit_c": float(bombelli["fit_c"]),
        "fit_alpha": float(bombelli["fit_alpha"]),
        "fit_r2": float(bombelli["fit_r2"]),
        "single_diamond_N_req": float(bombelli["single_diamond_N_req"]),
        "ensemble_total_elements": float(bombelli["ensemble_total_elements"]),
    }
    honest_budgets = {
        "A_v1_raw_floor": {
            "v1_published": v1_published,
            "recomputed_current": {
                "fit": fits["v1_raw_mean_floor_current"],
                "budget": deprecated_linear_budgets["v1_raw_mean_floor_current"],
            },
        },
        "B_quadrature_corrected_centered_dipole": {
            **quadrature_budget,
            "floor_fit": floor_fit,
            "sigma_fit": sigma_fit,
            "validation_vs_measured": quadrature_validation,
        },
        "C_unbiased_delta_I2": {
            "noise_fit": fits["I2_centered"],
            "measured_response": i2_response,
            "target_delta_I2_at_h0": target_i2,
            "budget": i2_budget,
            "slope_se_budget_range": {
                "single_diamond_N_req": [
                    float(budget_hi["single_diamond_N_req"]),
                    float(budget_lo["single_diamond_N_req"]),
                ],
                "ensemble_total_elements": [
                    float(budget_hi["ensemble_total_elements"]),
                    float(budget_lo["ensemble_total_elements"]),
                ],
            },
        },
    }
    linear_unbiased_auxiliary = {
        "projected_linear_unbiased": {
            "fit": fits["projected_linear_unbiased"],
            "budget": deprecated_linear_budgets["projected_linear_unbiased"],
            "calibration": "measured ppWave(omega=0.9) response via _fit_team",
        },
        "gls_multidiamond": {
            "fit": fits["gls_multidiamond"],
            "budget": deprecated_linear_budgets["gls_multidiamond"],
            "calibration": "measured ppWave(omega=0.9) response via _fit_team",
        },
    }

    zero_ok = all(
        row["zero_false_positive"][key]["contains_zero"]
        for row in level_rows
        for key in ("raw_dipole_delta", "projected_cv", "gls_cv", "I2_centered")
    )
    payload = {
        "schema_version": "v2_weak_wave_variance_v2",
        "config": {
            "n_levels": list(N_LEVELS), "n_mink": N_MINK, "n_cal": N_CAL,
            "cal_omega": CAL_OMEGA, "weak_n": WEAK_N,
            "n_weak": N_WEAK, "weak_omegas": list(WEAK_OMEGAS),
            "eta_jac_linear": eta_jac, "h0": H0,
            "target_snr": TARGET_SNR, "K_ensemble": K_ENSEMBLE,
            "cal_cv_geom": cv_cal,
        },
        "v1_bombelli_baseline": {
            "fit_c": float(bombelli["fit_c"]),
            "fit_alpha": float(bombelli["fit_alpha"]),
            "fit_r2": float(bombelli["fit_r2"]),
            "single_diamond_N_req": float(bombelli["single_diamond_N_req"]),
            "ensemble_total_elements": float(bombelli["ensemble_total_elements"]),
        },
        "level_rows": level_rows,
        "fits": fits,
        "deprecated_linear_budgets": {
            "status": "DEPRECATED_OVER_OPTIMISTIC",
            "reason": "linear response ignores sqrt(f(n)^2+(eta*s)^2)-f(n) quadrature floor",
            "budgets": deprecated_linear_budgets,
        },
        "honest_budgets": honest_budgets,
        "linear_unbiased_auxiliary": linear_unbiased_auxiliary,
        "quadrature_prediction": quadrature_validation,
        "delta_I2_response": i2_response,
        "weak_points": weak_results,
        "zero_false_positive_all_levels": bool(zero_ok),
    }
    _finite(payload)
    out_path = OUT_DIR / "summary.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"weak-wave summary: {out_path.relative_to(ROOT)}", flush=True)
    print(f"zero false positive all levels: {zero_ok}", flush=True)


if __name__ == "__main__":
    main()
