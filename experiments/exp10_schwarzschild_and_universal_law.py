"""Exp 10 - matched vacuum Petrov ladder, Schwarzschild r^-3 tide, and n=20000 scaling."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import spearmanr, ttest_ind

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.curved_sprinkling import (
    _kasner_support_torch,
    _kasner_type_i_directions,
    schwarzschild_optical_distance,
    sprinkle_kasner_typeD_4d,
    sprinkle_kasner_typeI_4d,
    sprinkle_nariai_diamond_4d,
    sprinkle_schwarzschild_diamond_4d,
)
from src.ppwave_sprinkling import (
    sprinkle_ppwave_diamond_4d_chunked,
    transitivity_violations,
)
from src.weyl_probes import (
    extract_exp09_ablation_suite,
    extract_v7_jac_parity_fast,
)

OUT_DIR = ROOT / "results" / "exp10_schwarzschild_and_universal_law"
LOG_PATH = ROOT / "RESEARCH_LOG.md"
LOG_MARKER = "<!-- EXP10_RESULTS -->"
FEATURE_NAMES = ("dipole_cv", "split13", "quad_var", "petrov_skew", "log_gap_ratio")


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
    if pooled <= 0.0:
        return 0.0
    return abs(float(aa.mean()) - float(bb.mean())) / pooled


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


def _power_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = (xa > 0.0) & (ya > 0.0) & np.isfinite(xa) & np.isfinite(ya)
    if int(mask.sum()) < 2:
        return {"prefactor": 0.0, "exponent": 0.0, "r2": 0.0, "n_positive": int(mask.sum())}
    lx, ly = np.log(xa[mask]), np.log(ya[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    sst = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - float(np.sum((ly - pred) ** 2)) / max(sst, 1e-15)
    return {
        "prefactor": float(math.exp(intercept)),
        "exponent": float(slope),
        "r2": float(r2),
        "n_positive": int(mask.sum()),
    }


def _linear_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    slope, intercept = np.polyfit(xa, ya, 1)
    pred = slope * xa + intercept
    sst = float(np.sum((ya - ya.mean()) ** 2))
    r2 = 1.0 - float(np.sum((ya - pred) ** 2)) / max(sst, 1e-15)
    return {"slope": float(slope), "intercept": float(intercept), "r2": float(r2)}


def _origin_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    denom = max(float(np.sum(xa * xa)), 1e-15)
    slope = float(np.sum(xa * ya) / denom)
    pred = slope * xa
    sst = max(float(np.sum((ya - ya.mean()) ** 2)), 1e-15)
    r2 = 1.0 - float(np.sum((ya - pred) ** 2)) / sst
    return {"slope": slope, "r2": float(r2)}


def _optical_reference_5mode(xa: np.ndarray, xb: np.ndarray, M: float = 1.0) -> float:
    """Independent SciPy solver for the prescribed 5-mode / 16-node action."""
    nodes, weights = np.polynomial.legendre.leggauss(16)
    s = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    k = np.arange(1, 6, dtype=np.float64)
    ks = math.pi * k
    sinm = np.sin(math.pi * s[:, None] * k[None, :])
    cosm = np.cos(math.pi * s[:, None] * k[None, :])
    delta = xb - xa
    L = float(np.linalg.norm(delta))
    e1 = delta / L
    normal = np.cross(xa, xb)
    e2 = np.cross(normal / np.linalg.norm(normal), e1)
    e2 /= np.linalg.norm(e2)
    base = xa[None, :] + s[:, None] * delta[None, :]
    qe0 = base @ e2
    de = float(delta @ e2)

    def fg(c: np.ndarray) -> Tuple[float, np.ndarray]:
        E = sinm @ c
        Ep = cosm @ (c * ks)
        q = base + (L * E)[:, None] * e2[None, :]
        rho = np.linalg.norm(q, axis=1)
        qpe = de + L * Ep
        qp = delta[None, :] + (L * Ep)[:, None] * e2[None, :]
        speed = np.linalg.norm(qp, axis=1)
        A = 1.0 + M / (2.0 * rho)
        B = 1.0 - M / (2.0 * rho)
        nidx = A**3 / B
        value = float(np.sum(w * nidx * speed))
        dA = -M / (2.0 * rho * rho)
        dB = M / (2.0 * rho * rho)
        dn = nidx * (3.0 * dA / A - dB / B)
        qe = qe0 + L * E
        grad = np.sum(
            w[:, None]
            * (
                (dn / rho * L * speed)[:, None] * sinm * qe[:, None]
                + (nidx * L * qpe / speed)[:, None] * ks[None, :] * cosm
            ),
            axis=0,
        )
        return value, grad

    res = minimize(
        fg, np.zeros(5, dtype=np.float64), jac=True, method="BFGS",
        options={"gtol": 1.0e-12, "maxiter": 1000},
    )
    return float(res.fun)


def _theory_weyl_invariants(kind: str, param: float) -> Dict[str, Any]:
    """Analytic center electric-Weyl spectrum and half proper time per generator."""
    if kind == "ppWave":
        omega = float(param)
        tau = 1.0 / math.sqrt(2.0)
        E = [-0.5 * omega * omega, 0.5 * omega * omega, 0.0]
    elif kind in ("KasnerD", "KasnerI"):
        rho = float(param)
        t_center = 0.5 * (1.0 + rho)
        tau = 0.5 * (1.0 - rho)
        if kind == "KasnerD":
            E = [
                -4.0 / (9.0 * t_center**2),
                2.0 / (9.0 * t_center**2),
                2.0 / (9.0 * t_center**2),
            ]
        else:
            E = [
                -18.0 / (49.0 * t_center**2),
                12.0 / (49.0 * t_center**2),
                6.0 / (49.0 * t_center**2),
            ]
    elif kind == "Nariai":
        eta0 = float(param)
        tau = math.log(1.0 / math.cos(eta0) + math.tan(eta0))
        E = [-2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    elif kind == "Schwarzschild":
        r0 = float(param)
        tau = 2.5
        E = [-2.0 / r0**3, 1.0 / r0**3, 1.0 / r0**3]
    else:
        raise ValueError(kind)
    trace = float(sum(E))
    if abs(trace) > 1.0e-12:
        raise AssertionError(f"non-traceless analytic Weyl spectrum for {kind}: {trace}")
    rms = math.sqrt(sum(x * x for x in E) / 3.0)
    return {
        "eigenvalues": [float(x) for x in E],
        "trace": trace,
        "tau_half": float(tau),
        "weyl_rms": float(rms),
        "W_theory": float(tau * tau * rms),
    }


def _generate_universe(
    kind: str, n: int, seed: int, param: float = 0.0, theta: float = 0.0
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if kind in ("Mink", "ppWave"):
        omega = 0.0 if kind == "Mink" else float(param)
        return sprinkle_ppwave_diamond_4d_chunked(
            n, omega=omega, seed=seed, device=device, theta=theta
        )
    if kind == "KasnerD":
        return sprinkle_kasner_typeD_4d(n, rho=float(param), seed=seed, device=device)
    if kind == "KasnerI":
        return sprinkle_kasner_typeI_4d(n, rho=float(param), seed=seed, device=device)
    if kind == "Nariai":
        return sprinkle_nariai_diamond_4d(n, eta0=float(param), seed=seed, device=device)
    if kind == "Schwarzschild":
        return sprinkle_schwarzschild_diamond_4d(
            n, M=1.0, r0=float(param), tau_half=2.5, seed=seed, device=device
        )
    raise ValueError(kind)


def _axis_metrics(
    kind: str, coords: Dict[str, np.ndarray], idx: np.ndarray,
    vecs: Sequence[np.ndarray], theta: float
) -> Dict[str, Any]:
    if kind in ("Mink", "ppWave"):
        x = np.asarray(coords["x_tilde"], dtype=np.float64)[idx]
        y = np.asarray(coords["y_tilde"], dtype=np.float64)[idx]
        z = np.asarray(coords["z"], dtype=np.float64)[idx]
        return {
            "v1_y": _abs_corr(vecs[0], y),
            "v2_z": _abs_corr(vecs[1], z),
            "v3_x": _abs_corr(vecs[2], x),
            "v1_y_lab": _abs_corr(vecs[0], np.asarray(coords["y_lab"])[idx]),
            "v2_z_lab": _abs_corr(vecs[1], z),
            "v3_x_lab": _abs_corr(vecs[2], np.asarray(coords["x_lab"])[idx]),
            "theta": float(theta),
        }
    if kind == "KasnerD":
        axis = np.asarray(coords["x"], dtype=np.float64)[idx]
        return {"unique_axis": "x", "v1_to_v6": [_abs_corr(v, axis) for v in vecs]}
    if kind == "Nariai":
        axis = np.asarray(coords["chi"], dtype=np.float64)[idx]
        return {"unique_axis": "chi", "v1_to_v6": [_abs_corr(v, axis) for v in vecs]}
    if kind == "Schwarzschild":
        axis = np.asarray(coords["dr_local"], dtype=np.float64)[idx]
        return {"unique_axis": "dr_local", "v1_to_v6": [_abs_corr(v, axis) for v in vecs]}
    return {}


def _extract_universe(
    kind: str, n: int, seed: int, param: float = 0.0, theta: float = 0.0
) -> Dict[str, Any]:
    synchronize = torch.cuda.is_available()
    t0 = time.perf_counter()
    D, coords = _generate_universe(kind, n, seed, param, theta)
    if synchronize:
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    out = extract_v7_jac_parity_fast(D, waist_frac=0.50, device="cuda")
    if synchronize:
        torch.cuda.synchronize()
    t2 = time.perf_counter()
    features = {
        key: float(out["features"][key])
        for key in FEATURE_NAMES
    }
    features["chain_chi2"] = float(int(D.sum()) / math.comb(n, 2))
    mu = np.asarray(out["mu"][:6], dtype=np.float64)
    mu_bar = max(float(mu[:3].mean()), 1e-12)
    idx = np.asarray(out["waist_idx"], dtype=np.int64)
    return {
        "kind": kind,
        "n": int(n),
        "seed": int(seed),
        "param": float(param),
        "theta": float(theta),
        "features": features,
        "mu": [float(x) for x in mu],
        "mu_ratio": [float(x / mu_bar) for x in mu[:3]],
        "axis": _axis_metrics(kind, coords, idx, out["eigvecs"], theta),
        "timing": {
            "geometry_sec": float(t1 - t0),
            "feature_sec": float(t2 - t1),
            "sample_sec": float(t2 - t0),
        },
    }


def _optical_audit() -> Dict[str, Any]:
    print("  [audit] 50 optical geodesic pairs", flush=True)
    D, coords = sprinkle_schwarzschild_diamond_4d(
        1500, M=1.0, r0=4.0, tau_half=2.5, seed=1000, device="cuda"
    )
    pts = np.column_stack([coords["x"], coords["y"], coords["z"]])
    rho = np.linalg.norm(pts, axis=1)
    ii, jj = np.triu_indices(len(pts), k=1)
    cosang = (pts[ii] * pts[jj]).sum(axis=1) / (rho[ii] * rho[jj])
    angle = np.arccos(np.clip(cosang, -1.0, 1.0))
    score = angle / np.maximum(np.minimum(rho[ii], rho[jj]), 0.501)
    cand = np.flatnonzero(angle > 0.8)
    if cand.size < 50:
        cand = np.arange(angle.size)
    cand = cand[np.argsort(score[cand])[::-1]]
    sel = cand[np.linspace(0, min(cand.size - 1, 499), 50, dtype=int)]
    a, b = pts[ii[sel]], pts[jj[sel]]
    got = np.asarray(schwarzschild_optical_distance(a, b, M=1.0, device="cuda"))
    refs = np.array([_optical_reference_5mode(x, y) for x, y in zip(a, b)])
    rel = np.abs(got - refs) / refs
    return {
        "pair_count": 50,
        "min_isotropic_radius": float(np.minimum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)).min()),
        "min_angle_rad": float(angle[sel].min()),
        "max_angle_rad": float(angle[sel].max()),
        "max_relative_error": float(rel.max()),
        "median_relative_error": float(np.median(rel)),
        "threshold": 1.0e-10,
        "reference": "independent SciPy BFGS on the prescribed 5-mode x 16-point GL variational action",
        "pass": bool(rel.max() < 1.0e-10),
    }


def run_audits() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "_checkpoint_audit.json"
    if path.exists():
        print("=== Audits: resumed ===", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    print("=== Audits: Schwarzschild, transitivity, flat limit, and V7 gates ===", flush=True)
    result: Dict[str, Any] = {}
    result["optical_geodesic"] = _optical_audit()
    if not result["optical_geodesic"]["pass"]:
        raise AssertionError(f"optical geodesic gate failed: {result['optical_geodesic']}")

    trans = {}
    for r0, seed in ((4.0, 1010), (4.8, 1011), (6.0, 1012)):
        D, _ = sprinkle_schwarzschild_diamond_4d(
            1000, M=1.0, r0=r0, tau_half=2.5, seed=seed, device="cuda"
        )
        trans[f"r0={r0:.1f}_n1000"] = int(transitivity_violations(D, device="cuda"))
    D2, _ = sprinkle_schwarzschild_diamond_4d(
        2000, M=1.0, r0=4.0, tau_half=2.5, seed=1020, device="cuda"
    )
    trans["r0=4.0_n2000"] = int(transitivity_violations(D2, device="cuda"))
    if any(v != 0 for v in trans.values()):
        raise AssertionError(f"Schwarzschild transitivity failed: {trans}")
    result["schwarzschild_transitivity"] = trans
    result["schwarzschild_inner_r0"] = 4.0

    flat = []
    for j in range(30):
        D, _ = sprinkle_schwarzschild_diamond_4d(
            500, M=1.0e-5, r0=5.0, tau_half=2.5,
            seed=104000 + j, device="cuda",
        )
        flat.append(float(int(D.sum()) / math.comb(500, 2)))
    flat_stats = _mean_std(flat)
    result["flat_limit"] = {
        "M": 1.0e-5,
        "r0": 5.0,
        "samples": 30,
        "chain_chi2": flat_stats,
        "pass": bool(abs(flat_stats[0] - 0.100) <= 0.004),
    }
    if not result["flat_limit"]["pass"]:
        raise AssertionError(f"flat limit gate failed: {flat_stats}")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    Dperf, _ = sprinkle_schwarzschild_diamond_4d(
        6000, M=1.0, r0=4.0, tau_half=2.5, seed=1035, device="cuda"
    )
    torch.cuda.synchronize()
    gen_sec = time.perf_counter() - t0
    perf_peak = torch.cuda.max_memory_allocated() / (1024.0**3)
    result["n6000_generation"] = {
        "time_sec": float(gen_sec),
        "peak_gpu_memory_gb": float(perf_peak),
        "transitivity_violations": int(transitivity_violations(Dperf, device="cuda")),
        "pass": bool(gen_sec < 8.0 and perf_peak < 4.0),
    }
    if not result["n6000_generation"]["pass"]:
        raise AssertionError(f"n=6000 Schwarzschild gate failed: {result['n6000_generation']}")
    del Dperf
    torch.cuda.empty_cache()

    D6, _ = sprinkle_ppwave_diamond_4d_chunked(6000, omega=1.3, seed=1100, device="cuda")
    fast6 = extract_v7_jac_parity_fast(D6, device="cuda")
    old6 = extract_exp09_ablation_suite(
        D6, device="cuda", selected_variants=["V7_jac_parity"]
    )
    common6 = [k for k in old6["features"] if k in fast6["features"]]
    err6 = max(abs(old6["features"][k] - fast6["features"][k]) for k in common6)
    result["v7_n6000_vs_exp09"] = {
        "feature_count": len(common6), "max_abs_error": float(err6),
        "threshold": 1.0e-6, "pass": bool(err6 < 1.0e-6),
    }
    if err6 >= 1.0e-6:
        raise AssertionError(f"V7 n=6000 comparison failed: {err6}")
    del D6, fast6, old6
    torch.cuda.empty_cache()

    D10, _ = sprinkle_ppwave_diamond_4d_chunked(10000, omega=1.3, seed=1101, device="cuda")
    fast10 = extract_v7_jac_parity_fast(D10, device="cuda")
    full10 = extract_v7_jac_parity_fast(D10, device="cuda", force_full_eigh=True)
    err10 = max(
        abs(fast10["features"][k] - full10["features"][k])
        for k in full10["features"]
    )
    result["v7_n10000_eigsh_vs_full"] = {
        "max_abs_error": float(err10), "threshold": 1.0e-6,
        "pass": bool(err10 < 1.0e-6),
    }
    if err10 >= 1.0e-6:
        raise AssertionError(f"V7 eigsh accuracy failed: {err10}")
    del D10, fast10, full10
    torch.cuda.empty_cache()

    D20, _ = sprinkle_ppwave_diamond_4d_chunked(20000, omega=1.3, seed=1102, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    fast20 = extract_v7_jac_parity_fast(D20, device="cuda")
    torch.cuda.synchronize()
    feature_sec20 = time.perf_counter() - t0
    peak20 = torch.cuda.max_memory_allocated() / (1024.0**3)
    perm = np.random.default_rng(10102).permutation(20000)
    t0 = time.perf_counter()
    shuffled = extract_v7_jac_parity_fast(D20[np.ix_(perm, perm)], device="cuda")
    torch.cuda.synchronize()
    perm_sec = time.perf_counter() - t0
    perm_err = max(
        abs(fast20["features"][k] - shuffled["features"][k])
        for k in fast20["features"]
    )
    result["v7_n20000"] = {
        "feature_sec": float(feature_sec20),
        "peak_gpu_memory_gb": float(peak20),
        "time_pass": bool(feature_sec20 < 15.0),
        "memory_pass": bool(peak20 < 5.0),
        "permutation_sec": float(perm_sec),
        "permutation_max_abs_error": float(perm_err),
        "permutation_pass": bool(perm_err < 1.0e-5),
    }
    if not (feature_sec20 < 15.0 and peak20 < 5.0 and perm_err < 1.0e-5):
        raise AssertionError(f"V7 n=20000 gate failed: {result['v7_n20000']}")
    del D20, fast20, shuffled
    torch.cuda.empty_cache()
    _save_checkpoint(path, result)
    print(
        f"  audits passed: optical={result['optical_geodesic']['max_relative_error']:.3e}, "
        f"V7_20k={feature_sec20:.3f}s/{peak20:.3f}GB",
        flush=True,
    )
    return result


def _calibrate_bisection(
    kind: str,
    low: float,
    high: float,
    target: float,
    seeds: Sequence[int],
    n: int = 10000,
    max_iter: int = 7,
) -> Dict[str, Any]:
    lo, hi = float(low), float(high)
    trials: List[Dict[str, Any]] = []
    best = None
    for it in range(max_iter):
        rho = 0.5 * (lo + hi)
        recs = [_extract_universe(kind, n, seed, rho) for seed in seeds]
        vals = [r["features"]["dipole_cv"] for r in recs]
        mean_val = float(np.mean(vals))
        rel = abs(mean_val - target) / max(abs(target), 1e-12)
        trial = {
            "iteration": it, "rho": float(rho), "mean": mean_val,
            "relative_difference": float(rel), "records": recs,
        }
        trials.append(trial)
        if best is None or rel < best["relative_difference"]:
            best = trial
        print(
            f"  [A calib] {kind} iter {it+1}: rho={rho:.5f} mean={mean_val:.5f} rel={rel:.4f}",
            flush=True,
        )
        if rel < 0.012:
            break
        if mean_val > target:
            lo = rho
        else:
            hi = rho
    assert best is not None
    return {"rho": float(best["rho"]), "mean": float(best["mean"]),
            "relative_difference": float(best["relative_difference"]), "trials": trials}


def _run_group(
    checkpoint: Path, kind: str, n: int, param: float, count: int, seed0: int
) -> List[Dict[str, Any]]:
    if checkpoint.exists():
        obj = json.loads(checkpoint.read_text(encoding="utf-8"))
        print(f"  resumed {checkpoint.name} ({len(obj['records'])} records)", flush=True)
        return obj["records"]
    records = []
    for j in range(count):
        rec = _extract_universe(kind, n, seed0 + j, param)
        rec["j"] = j
        records.append(rec)
        print(f"  {kind} {j+1}/{count}", flush=True)
    _save_checkpoint(checkpoint, {"records": records})
    return records


def _pair_test(
    records: Sequence[Dict[str, Any]], positive: str, negative: str
) -> Dict[str, Any]:
    group = [r for r in records if r["kind"] in (positive, negative)]
    y = np.array([1 if r["kind"] == positive else 0 for r in group], dtype=np.int64)
    x = np.array([r["features"]["petrov_skew"] for r in group], dtype=np.float64)
    folds = np.array([int(r["j"]) % 5 for r in group], dtype=np.int64)
    pred = np.zeros_like(y)
    for fold in range(5):
        tr, te = folds != fold, folds == fold
        x0, x1 = float(x[tr & (y == 0)].mean()), float(x[tr & (y == 1)].mean())
        threshold = 0.5 * (x0 + x1)
        direction = 1.0 if x1 > x0 else -1.0
        pred[te] = (direction * (x[te] - threshold) > 0.0).astype(np.int64)
    pval = float(ttest_ind(x[y == 1], x[y == 0], equal_var=False).pvalue)
    return {
        "positive": positive, "negative": negative,
        "accuracy": float(np.mean(pred == y)),
        "correct": int(np.sum(pred == y)), "total": int(y.size),
        "cohen_d": _cohen_d(x[y == 1], x[y == 0]), "welch_p": pval,
    }


def _four_class_knn(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    classes = ("Mink", "ppWave_N", "KasnerI", "KasnerD")
    label_map = {"Mink": "Mink", "ppWave": "ppWave_N", "KasnerI": "KasnerI", "KasnerD": "KasnerD"}
    labels = [label_map[r["kind"]] for r in records]
    X = np.array([[
        r["features"]["chain_chi2"], r["features"]["dipole_cv"],
        r["features"]["petrov_skew"],
    ] for r in records], dtype=np.float64)
    folds = np.array([int(r["j"]) % 5 for r in records])
    pred = [""] * len(records)
    for fold in range(5):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        mu, sd = X[train].mean(axis=0), np.maximum(X[train].std(axis=0), 1e-12)
        Ztr, Zte = (X[train] - mu) / sd, (X[test] - mu) / sd
        for row, pos in zip(Zte, test):
            dist = np.sum((Ztr - row) ** 2, axis=1)
            nearest = train[np.argsort(dist)[:7]]
            votes = {c: 0 for c in classes}
            for ni in nearest:
                votes[labels[ni]] += 1
            best = max(votes.values())
            tied = [c for c, count in votes.items() if count == best]
            pred[pos] = labels[nearest[0]] if len(tied) > 1 else tied[0]
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((4, 4), dtype=np.int64)
    for true, got in zip(labels, pred):
        cm[idx[true], idx[got]] += 1
    return {
        "classes": list(classes), "accuracy": float(np.trace(cm) / cm.sum()),
        "correct": int(np.trace(cm)), "total": int(cm.sum()),
        "confusion_matrix": cm.tolist(),
    }


def run_subexperiment_A() -> Dict[str, Any]:
    print("\n=== Sub-experiment A: n=10000 matched vacuum O/N/I/D ladder ===", flush=True)
    cal_path = OUT_DIR / "_checkpoint_A_calibration.json"
    if cal_path.exists():
        calibration = json.loads(cal_path.read_text(encoding="utf-8"))
        print("  resumed A calibration", flush=True)
    else:
        target_recs = [
            _extract_universe("ppWave", 10000, 110000 + j, 1.3)
            for j in range(8)
        ]
        target_mean = float(np.mean([r["features"]["dipole_cv"] for r in target_recs]))
        print(f"  D target A*={target_mean:.5f}", flush=True)
        d_cal = _calibrate_bisection(
            "KasnerD", 0.04, 0.25, target_mean,
            [120000 + j for j in range(6)], max_iter=7,
        )
        i_cal = _calibrate_bisection(
            "KasnerI", 0.02, 0.20, target_mean,
            [121000 + j for j in range(6)], max_iter=7,
        )
        calibration = {
            "target_records": target_recs, "target_mean": target_mean,
            "kasnerD": d_cal, "kasnerI": i_cal, "fallback_used": False,
        }
        _save_checkpoint(cal_path, calibration)

    rho_d = float(calibration["kasnerD"]["rho"])
    rho_i = float(calibration["kasnerI"]["rho"])
    specs = (
        ("Mink", 0.0, 130000),
        ("ppWave", 1.3, 131000),
        ("KasnerI", rho_i, 132000),
        ("KasnerD", rho_d, 133000),
    )
    records: List[Dict[str, Any]] = []
    for kind, param, seed0 in specs:
        tag = f"N" if kind == "ppWave" else kind
        records.extend(_run_group(
            OUT_DIR / f"_checkpoint_A_{tag}.json", kind, 10000, param, 14, seed0
        ))

    group_stats: Dict[str, Any] = {}
    for kind, param, _seed0 in specs:
        group = [r for r in records if r["kind"] == kind]
        ratios = np.array([r["mu_ratio"] for r in group], dtype=np.float64)
        entry: Dict[str, Any] = {
            "param": float(param),
            "chain_chi2": _mean_std([r["features"]["chain_chi2"] for r in group]),
            "dipole_cv": _mean_std([r["features"]["dipole_cv"] for r in group]),
            "petrov_skew": _mean_std([r["features"]["petrov_skew"] for r in group]),
            "log_gap_ratio": _mean_std([r["features"]["log_gap_ratio"] for r in group]),
            "mu_ratio_mean": [float(x) for x in ratios.mean(axis=0)],
        }
        if kind == "KasnerD":
            ent = [r["axis"]["v1_to_v6"] for r in group]
            entry["v3_axis"] = _mean_std([x[2] for x in ent])
            entry["v4_axis"] = _mean_std([x[3] for x in ent])
            entry["v4_over_v3_rate"] = float(np.mean([x[3] > x[2] for x in ent]))
        group_stats[kind] = entry

    final_means = {kind: group_stats[kind]["dipole_cv"][0] for kind, _, _ in specs}
    vacuum_means = {k: final_means[k] for k in ("ppWave", "KasnerI", "KasnerD")}
    pair_keys = (("ppWave", "KasnerI"), ("ppWave", "KasnerD"), ("KasnerI", "KasnerD"))
    pair_diffs = {
        f"{a}_vs_{b}": abs(vacuum_means[a] - vacuum_means[b]) / max(abs(vacuum_means[b]), 1e-12)
        for a, b in pair_keys
    }
    max_pair_diff = float(max(pair_diffs.values()))
    vs_target = {
        k: abs(vacuum_means[k] - calibration["target_mean"]) / max(abs(calibration["target_mean"]), 1e-12)
        for k in vacuum_means
    }
    amplitude = {
        "pairwise_relative_differences": pair_diffs,
        "vs_target_relative_differences": vs_target,
        "max_pairwise_relative_difference": max_pair_diff,
        "pass_5pct": bool(max_pair_diff < 0.05),
    }
    pairwise = {
        f"{a}_vs_{b}": _pair_test(records, a, b)
        for a, b in pair_keys
    }
    four = _four_class_knn(records)
    result = {
        "n": 10000, "samples_per_class": 14,
        "calibration": calibration, "records": records,
        "group_stats": group_stats, "amplitude_match": amplitude,
        "pairwise_tests": pairwise, "four_class": four,
    }
    _save_checkpoint(OUT_DIR / "_checkpoint_A.json", result)
    print(f"  amplitude max relative difference={max_pair_diff:.4f}", flush=True)
    if max_pair_diff >= 0.05:
        raise AssertionError(f"matched-amplitude gate failed: {amplitude}")
    return result


def run_subexperiment_B(inner_r0: float) -> Dict[str, Any]:
    print("\n=== Sub-experiment B: Schwarzschild n=8000 exterior r^-3 tide scan ===", flush=True)
    r0_values = (float(inner_r0), 4.8 if inner_r0 < 4.5 else 5.2, 6.0 if inner_r0 < 4.5 else 6.4, 8.0)
    specs = [("Mink", 0.0, 140000)]
    specs.extend(
        ("Schwarzschild", r0, 141000 + 1000 * i)
        for i, r0 in enumerate(r0_values)
    )
    records: List[Dict[str, Any]] = []
    for kind, param, seed0 in specs:
        tag = "Mink" if kind == "Mink" else f"r{param:.1f}"
        records.extend(_run_group(
            OUT_DIR / f"_checkpoint_B_{tag}.json", kind, 8000, param, 12, seed0
        ))

    group_stats: Dict[str, Any] = {}
    for kind, param, _seed0 in specs:
        tag = "Mink" if kind == "Mink" else f"r{param:.1f}"
        group = [r for r in records if r["kind"] == kind and abs(r["param"] - param) < 1e-12]
        ratios = np.array([r["mu_ratio"] for r in group], dtype=np.float64)
        entry: Dict[str, Any] = {
            "kind": kind, "param": float(param),
            "chain_chi2": _mean_std([r["features"]["chain_chi2"] for r in group]),
            "dipole_cv": _mean_std([r["features"]["dipole_cv"] for r in group]),
            "petrov_skew": _mean_std([r["features"]["petrov_skew"] for r in group]),
            "log_gap_ratio": _mean_std([r["features"]["log_gap_ratio"] for r in group]),
            "mu_ratio_mean": [float(x) for x in ratios.mean(axis=0)],
        }
        if kind == "Schwarzschild":
            axes = [r["axis"]["v1_to_v6"] for r in group]
            entry["v3_axis"] = _mean_std([x[2] for x in axes])
            entry["v4_axis"] = _mean_std([x[3] for x in axes])
            entry["v4_over_v3_rate"] = float(np.mean([x[3] > x[2] for x in axes]))
        group_stats[tag] = entry

    mu_flat = group_stats["Mink"]["dipole_cv"][0]
    deltas = []
    schwarz_tags = [f"r{r0:.1f}" for r0 in r0_values]
    for r0 in r0_values:
        tag = f"r{r0:.1f}"
        mu_obs = group_stats[tag]["dipole_cv"][0]
        delta = math.sqrt(max(0.0, mu_obs * mu_obs - mu_flat * mu_flat))
        group_stats[tag]["delta_weyl"] = float(delta)
        group_stats[tag]["mu_flat"] = float(mu_flat)
        group_stats[tag]["theory"] = _theory_weyl_invariants("Schwarzschild", r0)
        deltas.append(float(delta))

    power = _power_fit(r0_values, deltas)
    x_theory = [1.0 * 2.5**2 / (r0**3) for r0 in r0_values]
    linear = _linear_fit(x_theory, deltas)
    origin = _origin_fit(x_theory, deltas)
    tide_law = {
        "r0_values": list(r0_values),
        "delta_weyl": deltas,
        "power_fit": {
            "p": float(-power["exponent"]),
            "prefactor": float(power["prefactor"]),
            "r2": float(power["r2"]),
            "n_positive": int(power["n_positive"]),
        },
        "M_tau2_over_r3": x_theory,
        "linear_fit": linear,
        "origin_fit": origin,
        "theoretical_p": 3.0,
    }
    result = {
        "n": 8000, "samples_per_group": 12, "r0_values": list(r0_values),
        "records": records, "group_stats": group_stats, "tide_law": tide_law,
    }
    _save_checkpoint(OUT_DIR / "_checkpoint_B.json", result)
    print(
        f"  Schwarzschild p={tide_law['power_fit']['p']:.3f}, "
        f"R2={tide_law['power_fit']['r2']:.3f}, linear R2={linear['r2']:.3f}",
        flush=True,
    )
    return result


def _scaling_stats(flat_recs: Sequence[Dict[str, Any]], wave_recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    flat = np.array([r["features"]["dipole_cv"] for r in flat_recs], dtype=np.float64)
    wave = np.array([r["features"]["dipole_cv"] for r in wave_recs], dtype=np.float64)
    flat_mean = float(flat.mean())
    wave_mean = float(wave.mean())
    delta = math.sqrt(max(0.0, wave_mean * wave_mean - flat_mean * flat_mean))
    return {
        "flat_dipole_cv": [flat_mean, float(flat.std())],
        "wave_dipole_cv": [wave_mean, float(wave.std())],
        "snr": _cohen_d(wave, flat),
        "delta_unbiased": float(delta),
        "flat_chain_chi2": _mean_std([r["features"]["chain_chi2"] for r in flat_recs]),
        "wave_chain_chi2": _mean_std([r["features"]["chain_chi2"] for r in wave_recs]),
    }


def run_subexperiment_C(
    A: Dict[str, Any], B: Dict[str, Any], audit: Dict[str, Any]
) -> Dict[str, Any]:
    print("\n=== Sub-experiment C: V7 scaling to n=20000 and universal Weyl law ===", flush=True)
    configs = ((2000, 16), (5000, 14), (10000, 12), (15000, 10), (20000, 8))
    records: List[Dict[str, Any]] = []
    for ni, (n, count) in enumerate(configs):
        flat_recs = _run_group(
            OUT_DIR / f"_checkpoint_C_scale_{n}_Mink.json",
            "Mink", n, 0.0, count, 150000 + 10000 * ni,
        )
        wave_recs = _run_group(
            OUT_DIR / f"_checkpoint_C_scale_{n}_ppWave.json",
            "ppWave", n, 1.3, count, 155000 + 10000 * ni,
        )
        records.extend(flat_recs)
        records.extend(wave_recs)

    by_n: Dict[str, Any] = {}
    ns, flat_means, snrs, deltas = [], [], [], []
    for n, count in configs:
        flat_recs = [r for r in records if r["n"] == n and r["kind"] == "Mink"]
        wave_recs = [r for r in records if r["n"] == n and r["kind"] == "ppWave"]
        stats = _scaling_stats(flat_recs, wave_recs)
        stats["samples_per_universe"] = count
        by_n[str(n)] = stats
        ns.append(float(n))
        flat_means.append(stats["flat_dipole_cv"][0])
        snrs.append(stats["snr"])
        deltas.append(stats["delta_unbiased"])

    flat_fit = _power_fit(ns, flat_means)
    snr_fit = _power_fit(ns, snrs)
    delta_arr = np.asarray(deltas, dtype=np.float64)
    logn = np.log(np.asarray(ns, dtype=np.float64))
    delta_log_slope = float(np.polyfit(logn, delta_arr, 1)[0])
    delta_spearman = float(spearmanr(ns, deltas).statistic)
    fit_summary = {
        "flat_fit": {
            "prefactor": float(flat_fit["prefactor"]),
            "gamma": float(-flat_fit["exponent"]),
            "r2": float(flat_fit["r2"]),
        },
        "snr_fit": {
            "prefactor": float(snr_fit["prefactor"]),
            "beta": float(snr_fit["exponent"]),
            "r2": float(snr_fit["r2"]),
        },
        "delta_unbiased": {
            "values": [float(x) for x in deltas],
            "mean": float(delta_arr.mean()), "std": float(delta_arr.std()),
            "cv": float(delta_arr.std() / max(float(delta_arr.mean()), 1e-15)),
            "log_n_slope": delta_log_slope,
            "spearman_n": delta_spearman,
            "first_last_change": float(deltas[-1] - deltas[0]),
        },
    }

    rec20 = [r for r in records if r["n"] == 20000 and r["kind"] == "ppWave"]
    axis20 = {
        key: _mean_std([r["axis"][key] for r in rec20])
        for key in ("v1_y", "v2_z", "v3_x")
    }
    timing20 = {
        "geometry_sec": _mean_std([r["timing"]["geometry_sec"] for r in rec20]),
        "feature_sec": _mean_std([r["timing"]["feature_sec"] for r in rec20]),
        "sample_sec": _mean_std([r["timing"]["sample_sec"] for r in rec20]),
    }

    mu_flat = float(B["group_stats"]["Mink"]["dipole_cv"][0])
    extra_specs = (
        ("ppWave", 0.7, 160000, "ppWave_0.7"),
        ("ppWave", 1.0, 161000, "ppWave_1.0"),
        ("ppWave", 1.3, 162000, "ppWave_1.3"),
        ("KasnerD", float(A["calibration"]["kasnerD"]["rho"]), 163000, "KasnerD_matched"),
        ("KasnerI", float(A["calibration"]["kasnerI"]["rho"]), 164000, "KasnerI_matched"),
        ("Nariai", 0.95, 165000, "Nariai_0.95"),
        ("Nariai", 1.02, 166000, "Nariai_1.02"),
    )
    universal_points: List[Dict[str, Any]] = []
    for kind, param, seed0, label in extra_specs:
        group = _run_group(
            OUT_DIR / f"_checkpoint_C_univ_{label}.json",
            kind, 8000, param, 8, seed0,
        )
        mu_obs = float(np.mean([r["features"]["dipole_cv"] for r in group]))
        delta = math.sqrt(max(0.0, mu_obs * mu_obs - mu_flat * mu_flat))
        theory = _theory_weyl_invariants(kind, param)
        universal_points.append({
            "family": "ppWave" if kind == "ppWave" else kind,
            "label": label, "kind": kind, "param": float(param),
            "n": 8000, "samples": 8, "mu_obs": mu_obs,
            "delta_weyl": float(delta), "theory": theory,
            "slope_delta_over_W": float(delta / theory["W_theory"]),
        })
    for r0 in B["r0_values"]:
        tag = f"r{r0:.1f}"
        group = B["group_stats"][tag]
        mu_obs = float(group["dipole_cv"][0])
        delta = float(group["delta_weyl"])
        theory = group["theory"]
        universal_points.append({
            "family": "Schwarzschild", "label": f"Schwarzschild_{r0:.1f}",
            "kind": "Schwarzschild", "param": float(r0),
            "n": 8000, "samples": 12, "mu_obs": mu_obs,
            "delta_weyl": delta, "theory": theory,
            "slope_delta_over_W": float(delta / theory["W_theory"]),
        })

    W_vals = [p["theory"]["W_theory"] for p in universal_points]
    d_vals = [p["delta_weyl"] for p in universal_points]
    pow_fit = _power_fit(W_vals, d_vals)
    lin_fit = _linear_fit(W_vals, d_vals)
    org_fit = _origin_fit(W_vals, d_vals)
    rho_s = float(spearmanr(W_vals, d_vals).statistic) if np.std(d_vals) > 0 else 0.0
    family_slopes: Dict[str, Any] = {}
    for family in ("ppWave", "KasnerD", "KasnerI", "Nariai", "Schwarzschild"):
        families = [p for p in universal_points if p["family"] == family]
        family_slopes[family] = _mean_std([p["slope_delta_over_W"] for p in families])

    universal = {
        "points": universal_points, "flat_baseline_dipole_cv": mu_flat,
        "power_fit": {
            "alpha": float(pow_fit["exponent"]),
            "kappa_univ": float(pow_fit["prefactor"]),
            "log_r2": float(pow_fit["r2"]),
            "n_positive": int(pow_fit["n_positive"]),
            "n_total": len(universal_points),
        },
        "linear_fit": lin_fit, "origin_fit": org_fit,
        "spearman": rho_s, "family_slopes": family_slopes,
    }
    result = {
        "scaling": {
            "configs": [{"n": n, "samples_per_universe": count} for n, count in configs],
            "records": records, "by_n": by_n, "fits": fit_summary,
            "n20000_axis_locking": axis20, "n20000_timing": timing20,
            "n20000_memory_audit": audit["v7_n20000"],
        },
        "universal_law": universal,
    }
    _save_checkpoint(OUT_DIR / "_checkpoint_C.json", result)
    print(
        f"  scaling beta={fit_summary['snr_fit']['beta']:.3f}, "
        f"gamma={fit_summary['flat_fit']['gamma']:.3f}; "
        f"universal alpha={universal['power_fit']['alpha']:.3f}, "
        f"linear R2={lin_fit['r2']:.3f}",
        flush=True,
    )
    return result


def plot_results(summary: Dict[str, Any], path: Path) -> None:
    A, B, C = summary["subexperiment_A"], summary["subexperiment_B"], summary["subexperiment_C"]
    fig, axes = plt.subplots(2, 2, figsize=(20.0, 14.5), dpi=300)

    # 1. Matched vacuum Petrov ladder.
    ax = axes[0, 0]
    order = (("Mink", "Type O / Mink", "#777777", "o"),
             ("ppWave", "Type N / ppWave", "#d62728", "^"),
             ("KasnerI", "Type I / Kasner I", "#ff7f0e", "P"),
             ("KasnerD", "Type D / Kasner D", "#9467bd", "D"))
    for key, label, color, marker in order:
        group = [r for r in A["records"] if r["kind"] == key]
        x = [r["features"]["dipole_cv"] for r in group]
        y = [r["features"]["petrov_skew"] for r in group]
        ax.scatter(x, y, s=34, alpha=0.78, color=color, marker=marker, label=label)
    ax.axvline(A["calibration"]["target_mean"], color="black", ls="--", lw=1.3, label="target A*")
    ax.set_xlabel("V7_jac_parity dipole_cv")
    ax.set_ylabel("V7_jac_parity petrov_skew")
    ax.set_title("1. Matched-amplitude vacuum Petrov O/N/I/D ladder", fontsize=11)
    ax.grid(True, alpha=0.25); ax.legend(fontsize=7, ncol=2)
    ins = ax.inset_axes([0.04, 0.04, 0.43, 0.35])
    box_data = [[r["features"]["petrov_skew"] for r in A["records"] if r["kind"] == key]
                for key, *_ in order]
    boxes = ins.boxplot(
        box_data, patch_artist=True, tick_labels=["O", "N", "I", "D"], widths=0.6
    )
    for patch, color in zip(boxes["boxes"], ["#777777", "#d62728", "#ff7f0e", "#9467bd"]):
        patch.set_facecolor(color); patch.set_alpha(0.55)
    ins.tick_params(labelsize=7); ins.set_title("skew distribution", fontsize=7)

    # 2. Schwarzschild r^-3 tide and v3 radial locking.
    ax = axes[0, 1]
    r0s = np.asarray(B["tide_law"]["r0_values"], dtype=np.float64)
    deltas = np.asarray(B["tide_law"]["delta_weyl"], dtype=np.float64)
    pos = (r0s > 0) & (deltas > 0)
    ax.loglog(r0s[pos], deltas[pos], "o-", color="#1f77b4", lw=1.8, label="V7 de-biased Delta_Weyl")
    fit = B["tide_law"]["power_fit"]
    ref = fit["prefactor"] * r0s ** (-fit["p"])
    ax.loglog(r0s, ref, "--", color="#111111", lw=1.4,
              label=f"fit p={fit['p']:.3f}")
    scale = float(np.median(deltas[pos] / (r0s[pos] ** -3.0))) if pos.any() else 1.0
    ax.loglog(r0s, scale * r0s ** (-3.0), ":", color="#d62728", lw=1.8,
              label="theory r^-3 reference")
    ax.set_xlabel("Schwarzschild areal center radius r0 (M=1)")
    ax.set_ylabel("Delta_Weyl = sqrt(max(0, mu_obs^2 - mu_flat^2))")
    ax.grid(True, alpha=0.25); ax.legend(fontsize=7, loc="lower left")
    ax2 = ax.twinx()
    v3 = [B["group_stats"][f"r{r0:.1f}"]["v3_axis"][0] for r0 in r0s]
    ax2.semilogx(r0s, v3, "s--", color="#2ca02c", lw=1.5, label="abs(corr(v3, dr_local))")
    ax2.set_ylabel("abs(corr(v3, dr_local))", color="#2ca02c")
    ax2.tick_params(axis="y", colors="#2ca02c"); ax2.set_ylim(0, 1)
    if not pos[-1]:
        ax.annotate(
            "r0=8 below flat baseline\nDelta_Weyl censored at 0",
            xy=(r0s[-1], max(deltas[pos]) * 0.18), xytext=(r0s[-2] * 0.72, max(deltas[pos]) * 0.42),
            fontsize=7, arrowprops={"arrowstyle": "->", "lw": 0.9},
        )
    ax.set_title("2. Schwarzschild exterior tidal law and blind radial lock", fontsize=11)

    # 3. n=2000 -> 20000 scaling.
    ax = axes[1, 0]
    ns = np.asarray([cfg["n"] for cfg in C["scaling"]["configs"]], dtype=np.float64)
    by_n = C["scaling"]["by_n"]
    flat = np.asarray([by_n[str(int(n))]["flat_dipole_cv"][0] for n in ns])
    snr = np.asarray([by_n[str(int(n))]["snr"] for n in ns])
    delta = np.asarray([by_n[str(int(n))]["delta_unbiased"] for n in ns])
    ax.semilogx(ns, flat, "o-", color="#555555", lw=1.6, label="flat baseline mu_flat")
    ax.semilogx(ns, delta, "D-", color="#2ca02c", lw=1.7, label="unbiased signal Delta")
    ax.set_xlabel("number of nodes n"); ax.set_ylabel("dipole_cv baseline / Delta")
    ax.grid(True, alpha=0.25)
    ax_snr = ax.twinx()
    ax_snr.semilogx(ns, snr, "^-", color="#d62728", lw=1.7, label="SNR")
    ax_snr.set_ylabel("blind SNR (Cohen d)", color="#d62728")
    ax_snr.tick_params(axis="y", colors="#d62728")
    ff = C["scaling"]["fits"]["flat_fit"]
    sf = C["scaling"]["fits"]["snr_fit"]
    ax.set_title(
        f"3. V7 scaling: flat ~ n^-{ff['gamma']:.3f}, SNR ~ n^{sf['beta']:.3f}",
        fontsize=11,
    )
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax_snr.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, fontsize=7, loc="best")

    # 4. Universal Weyl collapse across five Einstein spacetimes.
    ax = axes[1, 1]
    points = C["universal_law"]["points"]
    styles = {
        "ppWave": ("#d62728", "^"), "KasnerD": ("#9467bd", "D"),
        "KasnerI": ("#ff7f0e", "P"), "Nariai": ("#1f77b4", "s"),
        "Schwarzschild": ("#2ca02c", "o"),
    }
    for family, (color, marker) in styles.items():
        gp = [p for p in points if p["family"] == family]
        if gp:
            positive = [p for p in gp if p["delta_weyl"] > 0.0]
            ax.loglog(
                [p["theory"]["W_theory"] for p in positive],
                [p["delta_weyl"] for p in positive],
                marker=marker, ls="none", color=color, ms=8, label=family,
            )
            for p in gp:
                if p["delta_weyl"] <= 0.0:
                    floor = 0.55 * min(q["delta_weyl"] for q in points if q["delta_weyl"] > 0.0)
                    ax.loglog(
                        [p["theory"]["W_theory"]], [floor], marker="v", mfc="none",
                        mec=color, ls="none", ms=9,
                    )
                    ax.annotate(
                        "Delta=0 (detection-floor censored)",
                        xy=(p["theory"]["W_theory"], floor),
                        xytext=(p["theory"]["W_theory"] * 1.35, floor * 1.10),
                        fontsize=7,
                    )
    W = np.asarray([p["theory"]["W_theory"] for p in points], dtype=np.float64)
    D = np.asarray([p["delta_weyl"] for p in points], dtype=np.float64)
    ufit = C["universal_law"]["power_fit"]
    ww = np.geomspace(max(W.min(), 1e-8), W.max(), 100)
    ax.loglog(ww, ufit["kappa_univ"] * ww ** ufit["alpha"], "--", color="black", lw=1.5,
              label=f"power alpha={ufit['alpha']:.3f}")
    ax.set_xlabel("W_theory = tau^2 * rms(E_1,E_2,E_3)")
    ax.set_ylabel("de-biased V7 Delta_Weyl")
    ax.set_title(
        "4. Five-spacetime universal Weyl scaling "
        f"(lin R2={C['universal_law']['linear_fit']['r2']:.3f})",
        fontsize=11,
    )
    ax.grid(True, alpha=0.25); ax.legend(fontsize=7)

    fig.suptitle(
        "Exp 10: exact Schwarzschild r^-3 tide, matched vacuum Petrov ladder, "
        "n=20000 scaling, and universal Weyl law",
        fontsize=14, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def update_research_log(summary: Dict[str, Any]) -> None:
    A, B, C = summary["subexperiment_A"], summary["subexperiment_B"], summary["subexperiment_C"]
    amp = A["amplitude_match"]
    tide = B["tide_law"]
    sc = C["scaling"]["fits"]
    uni = C["universal_law"]
    section = "\n".join([
        LOG_MARKER,
        "### Exp 10 — 严格等幅值真空 Type O/N/I/D、史瓦西 M/r^3 潮汐律与 n=20000 普适外尔标度",
        "",
        "- 完整战报：`reports/exp10_report.md`；原始数据：`results/exp10_schwarzschild_and_universal_law/summary.json`。",
        f"- 前置审计：光学测地线 50 对最大相对误差 {summary['audits']['optical_geodesic']['max_relative_error']:.3e}；"
        f"史瓦西传递性违例 0；平直极限 chain_chi2={summary['audits']['flat_limit']['chain_chi2'][0]:.4f}"
        f"+/-{summary['audits']['flat_limit']['chain_chi2'][1]:.4f}。",
        f"- V7_jac_parity：n=20000 单样本特征 {summary['audits']['v7_n20000']['feature_sec']:.3f} s，"
        f"峰值显存 {summary['audits']['v7_n20000']['peak_gpu_memory_gb']:.3f} GB，"
        f"置换最大误差 {summary['audits']['v7_n20000']['permutation_max_abs_error']:.3e}。",
        f"- 真空四级天梯：三类真空幅值最大相对差 {100.0 * amp['max_pairwise_relative_difference']:.3f}%；"
        f"Kasner D rho={A['group_stats']['KasnerD']['param']:.5f}，"
        f"Kasner I rho={A['group_stats']['KasnerI']['param']:.5f}；"
        f"四类盲测准确率 {100.0 * A['four_class']['accuracy']:.3f}%。",
        f"- 史瓦西反立方律：Delta_Weyl ~ r0^-({tide['power_fit']['p']:.3f})，"
        f"R2={tide['power_fit']['r2']:.4f}；对 M*tau^2/r0^3 的线性 R2={tide['linear_fit']['r2']:.4f}。",
        f"- n=2000->20000：平直底噪 gamma={sc['flat_fit']['gamma']:.4f}，"
        f"SNR 幂律 beta={sc['snr_fit']['beta']:.4f}（R2={sc['snr_fit']['r2']:.4f}），"
        f"去偏信号平台均值 {sc['delta_unbiased']['mean']:.5f}（CV={sc['delta_unbiased']['cv']:.4f}）。",
        f"- 五宇宙普适律：全局线性 R2={uni['linear_fit']['r2']:.4f}，过原点 R2={uni['origin_fit']['r2']:.4f}，"
        f"幂指数 alpha={uni['power_fit']['alpha']:.4f}，log-R2={uni['power_fit']['log_r2']:.4f}，"
        f"Spearman={uni['spearman']:.4f}。",
        f"- 总耗时 {summary['elapsed_sec']:.1f} s；显存峰值 {summary['peak_gpu_memory_gb']:.3f} GB。",
        "",
    ])
    text = LOG_PATH.read_text(encoding="utf-8")
    if LOG_MARKER in text:
        head, tail = text.split(LOG_MARKER, 1)
        marker_line_end = tail.find("\n")
        # Replace the old complete Exp 10 block when rerunning the logger.
        next_marker = tail.find("<!-- EXP", marker_line_end + 1)
        tail_rest = tail[next_marker:] if next_marker >= 0 else ""
        new_text = head.rstrip() + "\n" + section + tail_rest
    else:
        new_text = text.rstrip() + "\n\n" + section
    LOG_PATH.write_text(new_text, encoding="utf-8")


def _print_summary(summary: Dict[str, Any]) -> None:
    A, B, C = summary["subexperiment_A"], summary["subexperiment_B"], summary["subexperiment_C"]
    print("\n=== EXP 10 SUMMARY ===", flush=True)
    print(f"audit optical max error: {summary['audits']['optical_geodesic']['max_relative_error']:.3e}")
    print(f"matched O/N/I/D max amplitude diff: {100*A['amplitude_match']['max_pairwise_relative_difference']:.3f}%")
    print(f"O/N/I/D 5-fold accuracy: {100*A['four_class']['accuracy']:.3f}%")
    print(f"Schwarzschild p={B['tide_law']['power_fit']['p']:.4f}, R2={B['tide_law']['power_fit']['r2']:.4f}")
    print(
        f"scaling gamma={C['scaling']['fits']['flat_fit']['gamma']:.4f}, "
        f"beta={C['scaling']['fits']['snr_fit']['beta']:.4f}"
    )
    print(
        f"universal linear R2={C['universal_law']['linear_fit']['r2']:.4f}, "
        f"alpha={C['universal_law']['power_fit']['alpha']:.4f}, "
        f"log R2={C['universal_law']['power_fit']['log_r2']:.4f}"
    )
    print(f"elapsed={summary['elapsed_sec']:.1f}s peak={summary['peak_gpu_memory_gb']:.3f}GB", flush=True)


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    audits = run_audits()
    A = run_subexperiment_A()
    B = run_subexperiment_B(float(audits["schwarzschild_inner_r0"]))
    C = run_subexperiment_C(A, B, audits)
    peak = torch.cuda.max_memory_allocated() / (1024.0**3) if torch.cuda.is_available() else 0.0
    summary = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "configs": {
            "A_n": 10000, "A_samples": 14, "B_n": 8000, "B_samples": 12,
            "C_scales": [2000, 5000, 10000, 15000, 20000],
        },
        "audits": audits, "subexperiment_A": A,
        "subexperiment_B": B, "subexperiment_C": C,
        "elapsed_sec": float(time.perf_counter() - t_start),
        "peak_gpu_memory_gb": float(peak),
    }
    _validate_finite(summary)
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(summary, OUT_DIR / "exp10_schwarzschild_universal_law.png")
    update_research_log(summary)
    for checkpoint in OUT_DIR.glob("_checkpoint_*.json"):
        checkpoint.unlink()
    _print_summary(summary)


if __name__ == "__main__":
    main()
