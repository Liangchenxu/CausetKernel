"""Exp 11 - RNC waist-ellipsoid law, high-SNR Schwarzschild, and Kasner circle."""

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
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh as generalized_eigh
from scipy.optimize import minimize
from scipy.stats import spearmanr, ttest_ind

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.curved_sprinkling import (
    _kasner_circle_exponents,
    _kasner_type_i_directions,
    _kasner_u_support_torch,
    schwarzschild_optical_distance,
    schwarzschild_waist_half_widths,
    sprinkle_kasner_u_4d,
    sprinkle_nariai_diamond_4d,
    sprinkle_schwarzschild_diamond_4d,
)
from src.ppwave_sprinkling import (
    sprinkle_ppwave_diamond_4d_chunked,
    transitivity_violations,
)
from src.weyl_probes import extract_v7_jac_parity_fast

OUT_DIR = ROOT / "results" / "exp11_analytic_theory_and_closure"
EXP10_SUMMARY = ROOT / "results" / "exp10_schwarzschild_and_universal_law" / "summary.json"
LOG_PATH = ROOT / "RESEARCH_LOG.md"
LOG_MARKER = "<!-- EXP11_RESULTS -->"
FEATURE_NAMES = ("dipole_cv", "split13", "quad_var", "petrov_skew", "log_gap_ratio")
N_MC = 200000
_MC_SEED = 110007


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
        for index, value in enumerate(obj):
            _validate_finite(value, f"{path}/{index}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"non-finite at {path}: {obj}")


def _save_checkpoint(path: Path, obj: Any) -> None:
    _validate_finite(obj)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _power_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mask = (xa > 0.0) & (ya > 0.0)
    if int(mask.sum()) < 2:
        return {"prefactor": 0.0, "exponent": 0.0, "r2": 0.0, "n_positive": int(mask.sum())}
    lx, ly = np.log(xa[mask]), np.log(ya[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    sst = max(float(np.sum((ly - ly.mean()) ** 2)), 1e-15)
    return {
        "prefactor": float(math.exp(intercept)), "exponent": float(slope),
        "r2": 1.0 - float(np.sum((ly - pred) ** 2)) / sst,
        "n_positive": int(mask.sum()),
    }


def _origin_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    slope = float(np.sum(xa * ya) / max(float(np.sum(xa * xa)), 1e-15))
    pred = slope * xa
    sst = max(float(np.sum((ya - ya.mean()) ** 2)), 1e-15)
    return {"slope": slope, "r2": 1.0 - float(np.sum((ya - pred) ** 2)) / sst}


def _linear_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    slope, intercept = np.polyfit(xa, ya, 1)
    pred = slope * xa + intercept
    sst = max(float(np.sum((ya - ya.mean()) ** 2)), 1e-15)
    return {
        "slope": float(slope), "intercept": float(intercept),
        "r2": 1.0 - float(np.sum((ya - pred) ** 2)) / sst,
    }


def _axes_skew(axes_sq: Sequence[float]) -> float:
    vals = np.sort(np.asarray(axes_sq, dtype=np.float64))[::-1]
    if float(vals[0] - vals[2]) <= 1.0e-12 * max(float(vals.mean()), 1.0):
        return 0.0
    denom = max(float(vals[0] - vals[2]), 1e-15)
    return float((vals[0] - 2.0 * vals[1] + vals[2]) / denom)


def _cv_axes(axes_sq: Sequence[float]) -> float:
    vals = np.asarray(axes_sq, dtype=np.float64)
    return float(np.std(vals) / max(float(vals.mean()), 1e-15))


def _theory_weyl(kind: str, param: float, param2: float = 0.0) -> Dict[str, Any]:
    if kind == "ppWave":
        omega = float(param)
        tau = 1.0 / math.sqrt(2.0)
        E = np.array([-0.5 * omega**2, 0.5 * omega**2, 0.0])
    elif kind == "Nariai":
        eta0 = float(param)
        tau = math.log(1.0 / math.cos(eta0) + math.tan(eta0))
        E = np.array([-2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    elif kind == "KasnerU":
        u, rho = float(param), float(param2)
        p = _kasner_circle_exponents(u)
        t_center = 0.5 * (1.0 + rho)
        tau = 0.5 * (1.0 - rho)
        E = p * (1.0 - p) / (t_center * t_center)
    elif kind == "Schwarzschild":
        r0, tau = float(param), float(param2)
        E = np.array([-2.0 / r0**3, 1.0 / r0**3, 1.0 / r0**3])
    else:
        raise ValueError(kind)
    trace = float(E.sum())
    if abs(trace) > 1.0e-12:
        raise AssertionError(f"non-traceless electric Weyl spectrum for {kind}: {trace}")
    rms = float(math.sqrt(float(np.mean(E * E))))
    return {
        "eigenvalues": [float(x) for x in E], "trace": trace,
        "tau_half": float(tau), "weyl_rms": float(rms),
        "W_theory": float(tau * tau * rms),
    }


def _ppwave_geometry(omega: float) -> Dict[str, Any]:
    omega = float(omega)
    if abs(omega) < 1e-10:
        axes = np.ones(3, dtype=np.float64)
    else:
        half = 0.5 * omega
        axes = np.array([
            math.tan(half) / half,
            1.0,
            math.tanh(half) / half,
        ], dtype=np.float64)
    return {
        "lengths": [float(math.sqrt(max(x, 0.0))) for x in axes],
        "axes_squared": [float(x) for x in axes],
        "cv_geom": _cv_axes(axes), "skew_geom": _axes_skew(axes),
        "method": "analytic pp-wave waist axes",
    }


def _nariai_geometry(eta0: float) -> Dict[str, Any]:
    eta0 = float(eta0)
    transverse = math.acosh(1.0 / math.cos(eta0))
    axes = np.array([transverse**2, transverse**2, eta0**2], dtype=np.float64)
    return {
        "lengths": [float(transverse), float(transverse), float(eta0)],
        "axes_squared": [float(x) for x in axes],
        "cv_geom": _cv_axes(axes), "skew_geom": _axes_skew(axes),
        "method": "analytic Nariai S2/dS2 waist axes",
    }


def _kasner_principal_widths_from_p(ps: Sequence[float], rho: float) -> List[float]:
    rho = float(rho)
    tc = 0.5 * (1.0 + rho)
    widths = []
    for pi in ps:
        pi = float(pi)
        if abs(pi) < 1e-14:
            widths.append(0.5 * (1.0 - rho))
            continue
        kp = tc ** pi

        def interval(a: float, b: float) -> float:
            if abs(pi - 1.0) < 1e-12:
                return math.log(b / a)
            return (b ** (1.0 - pi) - a ** (1.0 - pi)) / (1.0 - pi)

        def ode(_lam: float, y: np.ndarray) -> List[float]:
            t, _x, v = y
            return [v, kp * t ** (-2.0 * pi), -pi * kp * kp * t ** (-2.0 * pi - 1.0)]

        def event_past(_lam: float, y: np.ndarray) -> float:
            return float(y[1] - interval(rho, y[0]))

        def event_future(_lam: float, y: np.ndarray) -> float:
            return float(y[1] - interval(y[0], 1.0))

        for event in (event_past, event_future):
            event.terminal = True  # type: ignore[attr-defined]
            event.direction = 1  # type: ignore[attr-defined]
        sol = solve_ivp(
            ode, [0.0, 25.0], [tc, 0.0, 0.0], events=[event_past, event_future],
            rtol=1.0e-12, atol=1.0e-13, max_step=0.005,
        )
        hits = [float(ts[0]) for ts in sol.t_events if len(ts)]
        if not hits:
            raise AssertionError(f"Kasner RNC geodesic did not hit waist wall: p={pi}, rho={rho}")
        widths.append(min(hits))
    return widths


_MC_DIRECTIONS = None
_MC_CONTROL_COV = None


def _mc_ellipsoid_covariance(lengths: Sequence[float], label: str = "") -> Dict[str, Any]:
    global _MC_DIRECTIONS, _MC_CONTROL_COV
    if _MC_DIRECTIONS is None:
        rng = np.random.default_rng(_MC_SEED)
        directions = rng.standard_normal((N_MC, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        _MC_DIRECTIONS = directions
        _MC_CONTROL_COV = directions.T @ directions / N_MC
    L = np.asarray(lengths, dtype=np.float64)
    scaled = _MC_DIRECTIONS * L[None, :]
    cov = scaled.T @ scaled / N_MC
    eigvals = generalized_eigh(cov, _MC_CONTROL_COV, eigvals_only=True)
    eigvals = np.sort(np.clip(eigvals, 0.0, None))
    return {
        "label": label, "N_mc": N_MC,
        "principal_lengths": [float(x) for x in L],
        "principal_axes_squared": [float(x * x) for x in L],
        "mc_covariance_eigenvalues": [float(x) for x in eigvals],
        "mc_max_axis_error": float(np.max(np.abs(eigvals - L * L))),
        "cv_geom": float(np.std(eigvals) / max(float(eigvals.mean()), 1e-15)),
        "skew_geom": _axes_skew(eigvals),
        "control_cv": float(np.std(np.diag(_MC_CONTROL_COV)) / np.mean(np.diag(_MC_CONTROL_COV))),
    }


def _kasner_geometry(u: float, rho: float) -> Dict[str, Any]:
    p = _kasner_circle_exponents(float(u))
    widths = _kasner_principal_widths_from_p(p, float(rho))
    geom = _mc_ellipsoid_covariance(widths, label=f"Kasner_u={u:.3f}_rho={rho:.4f}")
    geom["method"] = "intrinsic Kasner spatial geodesics + 200000-sample generalized-eigenvalue RNC covariance"
    geom["theoretical_skew"] = float(-3.0 / (2.0 * float(u) + 1.0))
    return geom


def _schwarzschild_geometry(r0: float, tau_half: float) -> Dict[str, Any]:
    out = schwarzschild_waist_half_widths(
        r0=float(r0), tau_half=float(tau_half), M=1.0, device="cuda"
    )
    axes = sorted(out["axes_squared"], reverse=True)
    out["cv_geom"] = _cv_axes(axes)
    out["skew_geom"] = _axes_skew(axes)
    out["method"] = "20-mode optical geodesic waist endpoints + exact physical spatial lengths"
    return out


def _reference_optical_20x64(xa: np.ndarray, xb: np.ndarray, M: float = 1.0) -> float:
    nodes, weights = np.polynomial.legendre.leggauss(64)
    s = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    K = 20
    cheb_x = 2.0 * s - 1.0
    T = np.zeros((len(s), K), dtype=np.float64)
    dT = np.zeros_like(T)
    for k in range(K):
        coef = np.zeros(k + 1, dtype=np.float64)
        coef[-1] = 1.0
        T[:, k] = np.polynomial.chebyshev.chebval(cheb_x, coef)
        dT[:, k] = 2.0 * np.polynomial.chebyshev.chebval(
            cheb_x, np.polynomial.chebyshev.chebder(coef)
        )
    sinm = s[:, None] * (1.0 - s[:, None]) * T
    cosm = (
        (1.0 - 2.0 * s[:, None]) * T
        + s[:, None] * (1.0 - s[:, None]) * dT
    )
    ks = np.ones(K, dtype=np.float64)
    delta = xb - xa
    L = float(np.linalg.norm(delta))
    e1 = delta / L
    normal = np.cross(xa, xb)
    e2 = np.cross(normal / np.linalg.norm(normal), e1)
    e2 /= np.linalg.norm(e2)
    base = xa[None, :] + s[:, None] * delta[None, :]
    qe0, de = base @ e2, float(delta @ e2)

    def fg(cc: np.ndarray) -> Tuple[float, np.ndarray]:
        E = sinm @ cc
        Ep = cosm @ (cc * ks)
        q = base + (L * E)[:, None] * e2[None, :]
        rho = np.linalg.norm(q, axis=1)
        qpe = de + L * Ep
        qp = delta[None, :] + (L * Ep)[:, None] * e2[None, :]
        speed = np.linalg.norm(qp, axis=1)
        A = 1.0 + M / (2.0 * rho)
        B = 1.0 - M / (2.0 * rho)
        nidx = A**3 / B
        value = float(np.sum(w * nidx * speed))
        dA, dB = -M / (2.0 * rho**2), M / (2.0 * rho**2)
        dn = nidx * (3.0 * dA / A - dB / B)
        qe = qe0 + L * E
        grad = np.sum(
            w[:, None] * (
                (dn / rho * L * speed)[:, None] * sinm * qe[:, None]
                + (nidx * L * qpe / speed)[:, None] * ks[None, :] * cosm
            ), axis=0,
        )
        return value, grad

    res = minimize(
        fg, np.zeros(K, dtype=np.float64), jac=True, method="BFGS",
        options={"gtol": 1.0e-11, "maxiter": 1500},
    )
    return float(res.fun)


def _optical_audit() -> Dict[str, Any]:
    print("  [audit] 50 independent 20-mode x 64-node optical references", flush=True)
    D, coords = sprinkle_schwarzschild_diamond_4d(
        1500, M=1.0, r0=4.0, tau_half=3.1, seed=1100, device="cuda"
    )
    pts = np.column_stack([coords["x"], coords["y"], coords["z"]])
    rho = np.linalg.norm(pts, axis=1)
    ii, jj = np.triu_indices(len(pts), k=1)
    cosang = (pts[ii] * pts[jj]).sum(axis=1) / (rho[ii] * rho[jj])
    angle = np.arccos(np.clip(cosang, -1.0, 1.0))
    score = angle / np.maximum(np.minimum(rho[ii], rho[jj]), 0.501)
    cand = np.flatnonzero(angle > 0.5)
    if cand.size < 50:
        cand = np.arange(angle.size)
    cand = cand[np.argsort(score[cand])[::-1]]
    sel = cand[np.linspace(0, min(cand.size - 1, 499), 50, dtype=int)]
    a, b = pts[ii[sel]], pts[jj[sel]]
    got = np.asarray(schwarzschild_optical_distance(a, b, M=1.0, device="cuda"))
    refs = np.array([_reference_optical_20x64(x, y, 1.0) for x, y in zip(a, b)])
    rel = np.abs(got - refs) / refs
    return {
        "pair_count": 50, "min_isotropic_radius": float(np.minimum(rho[ii[sel]], rho[jj[sel]]).min()),
        "min_angle_rad": float(angle[sel].min()), "max_angle_rad": float(angle[sel].max()),
        "max_relative_error": float(rel.max()), "median_relative_error": float(np.median(rel)),
        "threshold": 1.0e-10, "pass": bool(rel.max() < 1.0e-10),
        "reference": "independent SciPy BFGS on 20-mode x 64-point Gauss-Legendre action",
    }


def run_audits() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "_checkpoint_audit.json"
    if path.exists():
        print("=== Audits: resumed ===", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    print("=== Audits: optical, Kasner-circle GL, transitivity, and flat controls ===", flush=True)
    result: Dict[str, Any] = {}
    result["optical_geodesic"] = _optical_audit()
    if not result["optical_geodesic"]["pass"]:
        raise AssertionError(result["optical_geodesic"])

    chosen_tau = 3.1
    trans_sch = {}
    for tau in (3.1, 2.9, 2.8):
        D, _ = sprinkle_schwarzschild_diamond_4d(
            2000, M=1.0, r0=4.0, tau_half=tau, seed=1101, device="cuda"
        )
        bad = int(transitivity_violations(D, device="cuda"))
        trans_sch[f"tau={tau:.1f}"] = bad
        if bad == 0:
            chosen_tau = tau
            break
        if tau == 2.8:
            raise AssertionError(f"Schwarzschild n=2000 transitivity failed: {trans_sch}")
    result["schwarzschild_transitivity"] = {
        "n": 2000, "tests": trans_sch, "selected_tau_half": chosen_tau,
    }

    dirs = _kasner_type_i_directions()
    mins = np.where(dirs[3:] > 1.0e-12, dirs[3:], np.inf).min(axis=1)
    idx = 3 + int(np.argmin(mins))
    direction = dirs[idx]
    gl_errors = {}
    trans_kasner = {}
    for u in (1.0, 2.0, 4.0):
        p = _kasner_circle_exponents(u)
        got = _kasner_u_support_torch(
            np.ones(1), u, 0.03, dirs, torch.device("cuda")
        )[0, idx].item()
        ref = quad(
            lambda t: math.sqrt(sum(direction[i] ** 2 * t ** (-2.0 * p[i]) for i in range(3))),
            0.03, 1.0, epsabs=1.0e-13, epsrel=1.0e-13, limit=300,
        )[0]
        gl_errors[f"u={u:.1f}"] = abs(float(got) - float(ref))
        D, _ = sprinkle_kasner_u_4d(
            1000, u=u, rho=0.03, seed=1110 + int(u), device="cuda"
        )
        trans_kasner[f"u={u:.1f}"] = int(transitivity_violations(D, device="cuda"))
    result["kasner_circle_gl"] = {
        "rho": 0.03, "direction": [float(x) for x in direction],
        "min_nonzero_component": float(mins.min()), "max_abs_error": float(max(gl_errors.values())),
        "errors": gl_errors, "threshold": 1.0e-10,
        "pass": bool(max(gl_errors.values()) < 1.0e-10),
    }
    result["kasner_circle_transitivity"] = trans_kasner
    if result["kasner_circle_gl"]["max_abs_error"] >= 1.0e-10 or any(trans_kasner.values()):
        raise AssertionError("Kasner-circle audit failed")

    mink_widths = _kasner_principal_widths_from_p((0.0, 0.0, 0.0), 0.08)
    milne_widths = _kasner_principal_widths_from_p((0.0, 0.0, 1.0), 0.08)
    milne = _mc_ellipsoid_covariance(milne_widths, "flat Milne p=(0,0,1)")
    flat_limits = {
        f"Kasner_u={u:.1f}_rho=0.98": _kasner_geometry(u, 0.98)["cv_geom"]
        for u in (1.0, 2.0, 4.0)
    }
    result["geometry_controls"] = {
        "mink_rho=0.08": _mc_ellipsoid_covariance(mink_widths, "Mink p=(0,0,0)"),
        "milne_rho=0.08": milne,
        "kasner_rho=0.98_cv_geom": flat_limits,
        "milne_pass": bool(milne["cv_geom"] < 1.0e-10),
        "flat_limit_pass": bool(max(flat_limits.values()) < 1.0e-4),
    }
    if not (result["geometry_controls"]["milne_pass"] and result["geometry_controls"]["flat_limit_pass"]):
        raise AssertionError(f"geometry flat controls failed: {result['geometry_controls']}")

    torch.cuda.reset_peak_memory_stats()
    D, _ = sprinkle_ppwave_diamond_4d_chunked(2000, omega=1.3, seed=1102, device="cuda")
    base = extract_v7_jac_parity_fast(D, device="cuda")
    perm = np.random.default_rng(1102).permutation(2000)
    shuffled = extract_v7_jac_parity_fast(D[np.ix_(perm, perm)], device="cuda")
    perm_error = max(abs(base["features"][k] - shuffled["features"][k]) for k in base["features"])
    result["v7_permutation"] = {
        "n": 2000, "max_abs_error": float(perm_error),
        "threshold": 1.0e-5, "pass": bool(perm_error < 1.0e-5),
    }
    if perm_error >= 1.0e-5:
        raise AssertionError(f"V7 permutation failed: {perm_error}")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    D15, _ = sprinkle_ppwave_diamond_4d_chunked(
        15000, omega=1.3, seed=1103, device="cuda"
    )
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    extract_v7_jac_parity_fast(D15, device="cuda")
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    result["v7_n15000_runtime"] = {
        "geometry_sec": float(t1 - t0), "feature_sec": float(t2 - t1),
        "sample_sec": float(t2 - t0),
        "peak_gpu_memory_gb": float(torch.cuda.max_memory_allocated() / (1024.0**3)),
    }
    del D15
    torch.cuda.empty_cache()
    _save_checkpoint(path, result)
    print(
        f"  audits passed: optical={result['optical_geodesic']['max_relative_error']:.3e}, "
        f"Kasner GL={result['kasner_circle_gl']['max_abs_error']:.3e}, Milne CV={milne['cv_geom']:.3e}",
        flush=True,
    )
    return result


def _subspace_energy(
    v1: np.ndarray, v2: np.ndarray, columns: Sequence[np.ndarray]
) -> Tuple[float, float, float]:
    basis = np.column_stack([np.asarray(c, dtype=np.float64) for c in columns])
    basis = basis - basis.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(basis, mode="reduced")
    a = np.asarray(v1, dtype=np.float64) - float(np.mean(v1))
    b = np.asarray(v2, dtype=np.float64) - float(np.mean(v2))
    denom = max(float(a @ a + b @ b), 1e-15)
    e1 = float(np.sum((Q.T @ a) ** 2) / max(float(a @ a), 1e-15))
    e2 = float(np.sum((Q.T @ b) ** 2) / max(float(b @ b), 1e-15))
    return float((np.sum((Q.T @ a) ** 2) + np.sum((Q.T @ b) ** 2)) / denom), e1, e2


def _generate_universe(
    kind: str, n: int, seed: int, param: float = 0.0, param2: float = 0.0
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if kind in ("Mink", "ppWave"):
        omega = 0.0 if kind == "Mink" else float(param)
        return sprinkle_ppwave_diamond_4d_chunked(
            n, omega=omega, seed=seed, device=device
        )
    if kind == "Nariai":
        return sprinkle_nariai_diamond_4d(n, eta0=float(param), seed=seed, device=device)
    if kind == "KasnerU":
        return sprinkle_kasner_u_4d(
            n, u=float(param), rho=float(param2), seed=seed, device=device
        )
    if kind == "Schwarzschild":
        return sprinkle_schwarzschild_diamond_4d(
            n, M=1.0, r0=float(param), tau_half=float(param2), seed=seed, device=device
        )
    raise ValueError(kind)


def _axis_metrics(
    kind: str, coords: Dict[str, np.ndarray], idx: np.ndarray,
    vecs: Sequence[np.ndarray]
) -> Dict[str, Any]:
    if kind in ("Mink", "ppWave"):
        x = np.asarray(coords["x_tilde"], dtype=np.float64)[idx]
        y = np.asarray(coords["y_tilde"], dtype=np.float64)[idx]
        z = np.asarray(coords["z"], dtype=np.float64)[idx]
        return {
            "v1_y": _abs_corr(vecs[0], y), "v2_z": _abs_corr(vecs[1], z),
            "v3_x": _abs_corr(vecs[2], x),
        }
    if kind == "KasnerU":
        axis = np.asarray(coords["x"], dtype=np.float64)[idx]
        return {"unique_axis": "x", "v1_to_v6": [_abs_corr(v, axis) for v in vecs]}
    if kind == "Nariai":
        axis = np.asarray(coords["chi"], dtype=np.float64)[idx]
        return {"unique_axis": "chi", "v1_to_v6": [_abs_corr(v, axis) for v in vecs]}
    if kind == "Schwarzschild":
        dr = np.asarray(coords["dr_local"], dtype=np.float64)[idx]
        t = np.asarray(coords["t"], dtype=np.float64)[idx]
        xyz = np.column_stack([
            np.asarray(coords["x"])[idx], np.asarray(coords["y"])[idx],
            np.asarray(coords["z"])[idx],
        ])
        rho = np.linalg.norm(xyz, axis=1)
        theta = np.arccos(np.clip(xyz[:, 2] / np.clip(rho, 1e-15, None), -1.0, 1.0))
        phi = np.arctan2(xyz[:, 1], xyz[:, 0])
        corr = {
            "theta": [_abs_corr(v, theta) for v in vecs],
            "phi": [_abs_corr(v, phi) for v in vecs],
            "dr": [_abs_corr(v, dr) for v in vecs],
            "dr2": [_abs_corr(v, dr * dr) for v in vecs],
            "t": [_abs_corr(v, t) for v in vecs],
        }
        s2_energy, s2_v1, s2_v2 = _subspace_energy(vecs[0], vecs[1], [theta, phi])
        rad_energy, rad_v1, rad_v2 = _subspace_energy(vecs[0], vecs[1], [dr, dr * dr, t])
        return {
            "unique_axis": "dr_local", "v1_to_v6": corr["dr"],
            "corr": corr,
            "v1_v2_s2_plane_energy": s2_energy,
            "v1_v2_radial_gradient_energy": rad_energy,
            "v1_s2_energy": s2_v1, "v2_s2_energy": s2_v2,
            "v1_radial_energy": rad_v1, "v2_radial_energy": rad_v2,
        }
    return {}


def _extract_universe(
    kind: str, n: int, seed: int, param: float = 0.0, param2: float = 0.0
) -> Dict[str, Any]:
    synchronize = torch.cuda.is_available()
    t0 = time.perf_counter()
    D, coords = _generate_universe(kind, n, seed, param, param2)
    if synchronize:
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    out = extract_v7_jac_parity_fast(D, waist_frac=0.50, device="cuda")
    if synchronize:
        torch.cuda.synchronize()
    t2 = time.perf_counter()
    features = {key: float(out["features"][key]) for key in FEATURE_NAMES}
    features["chain_chi2"] = float(int(D.sum()) / math.comb(n, 2))
    mu = np.asarray(out["mu"][:6], dtype=np.float64)
    mu_bar = max(float(mu[:3].mean()), 1e-12)
    idx = np.asarray(out["waist_idx"], dtype=np.int64)
    return {
        "kind": kind, "n": int(n), "seed": int(seed),
        "param": float(param), "param2": float(param2),
        "features": features, "mu": [float(x) for x in mu],
        "mu_ratio": [float(x / mu_bar) for x in mu[:3]],
        "axis": _axis_metrics(kind, coords, idx, out["eigvecs"]),
        "timing": {
            "geometry_sec": float(t1 - t0), "feature_sec": float(t2 - t1),
            "sample_sec": float(t2 - t0),
        },
    }


def _run_group(
    checkpoint: Path, kind: str, n: int, param: float, param2: float,
    count: int, seed0: int
) -> List[Dict[str, Any]]:
    if checkpoint.exists():
        obj = json.loads(checkpoint.read_text(encoding="utf-8"))
        records = obj["records"]
        if len(records) >= count:
            print(f"  resumed {checkpoint.name} ({len(records)} records)", flush=True)
            return records
        print(f"  resuming {checkpoint.name} ({len(records)}/{count})", flush=True)
    else:
        records = []
    for j in range(len(records), count):
        rec = _extract_universe(kind, n, seed0 + j, param, param2)
        rec["j"] = j
        records.append(rec)
        print(f"  {kind} {j + 1}/{count}", flush=True)
        _save_checkpoint(checkpoint, {"records": records})
    return records


def _tag(records: Sequence[Dict[str, Any]], label: str) -> List[Dict[str, Any]]:
    out = []
    for rec in records:
        item = dict(rec)
        item["label"] = label
        out.append(item)
    return out


def _pair_test(
    records: Sequence[Dict[str, Any]], feature: str, positive: str, negative: str
) -> Dict[str, Any]:
    group = [r for r in records if r["label"] in (positive, negative)]
    y = np.array([1 if r["label"] == positive else 0 for r in group], dtype=np.int64)
    x = np.array([r["features"][feature] for r in group], dtype=np.float64)
    folds = np.array([int(r["j"]) % 5 for r in group], dtype=np.int64)
    pred = np.zeros_like(y)
    for fold in range(5):
        train, test = folds != fold, folds == fold
        x0 = float(x[train & (y == 0)].mean())
        x1 = float(x[train & (y == 1)].mean())
        threshold = 0.5 * (x0 + x1)
        direction = 1.0 if x1 > x0 else -1.0
        pred[test] = (direction * (x[test] - threshold) > 0.0).astype(np.int64)
    return {
        "positive": positive, "negative": negative,
        "accuracy": float(np.mean(pred == y)),
        "correct": int(np.sum(pred == y)), "total": int(y.size),
        "cohen_d": _cohen_d(x[y == 1], x[y == 0]),
        "welch_p": float(ttest_ind(x[y == 1], x[y == 0], equal_var=False).pvalue),
    }


def _four_class_knn(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    classes = ("Mink", "TypeN", "TypeI", "TypeD")
    mapping = {
        "Mink": "Mink", "ppWave_C": "TypeN",
        "KasnerI_u4": "TypeI", "KasnerD_u1": "TypeD",
    }
    group = [r for r in records if r["label"] in mapping]
    labels = [mapping[r["label"]] for r in group]
    X = np.array([[
        r["features"]["chain_chi2"], r["features"]["dipole_cv"],
        r["features"]["petrov_skew"],
    ] for r in group], dtype=np.float64)
    folds = np.array([int(r["j"]) % 5 for r in group], dtype=np.int64)
    pred = [""] * len(group)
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
    index = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((4, 4), dtype=np.int64)
    for true, got in zip(labels, pred):
        cm[index[true], index[got]] += 1
    return {
        "classes": list(classes), "accuracy": float(np.trace(cm) / cm.sum()),
        "correct": int(np.trace(cm)), "total": int(cm.sum()),
        "confusion_matrix": cm.tolist(),
    }


def _calibrate_variable(
    path: Path,
    kind: str,
    variable: str,
    fixed: float,
    target: float,
    low: float,
    high: float,
    seeds: Sequence[int],
    increasing: bool,
    max_iter: int = 5,
) -> Dict[str, Any]:
    if path.exists():
        print(f"  resumed calibration {path.name}", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    lo, hi = float(low), float(high)
    trials: List[Dict[str, Any]] = []
    best = None
    partial_path = path.with_suffix(".partial.json")
    if partial_path.exists():
        trials = json.loads(partial_path.read_text(encoding="utf-8"))["trials"]
        print(f"  resumed partial calibration {path.name} ({len(trials)} trials)", flush=True)
        for prior in trials:
            if best is None or prior["relative_difference"] < best["relative_difference"]:
                best = prior
            if prior["relative_difference"] < 0.018:
                break
            value, mean_value = prior["value"], prior["mean"]
            if increasing:
                if mean_value < target:
                    lo = value
                else:
                    hi = value
            else:
                if mean_value > target:
                    lo = value
                else:
                    hi = value
        if best is not None and best["relative_difference"] < 0.018:
            max_iter = len(trials)
    for iteration in range(len(trials), max_iter):
        value = 0.5 * (lo + hi)
        records = []
        for seed in seeds:
            if variable == "omega":
                rec = _extract_universe(kind, 15000, seed, value, 0.0)
            else:
                rec = _extract_universe(kind, 15000, seed, fixed, value)
            records.append(rec)
        mean_value = float(np.mean([r["features"]["dipole_cv"] for r in records]))
        rel = abs(mean_value - target) / max(abs(target), 1e-12)
        trial = {
            "iteration": iteration, "value": float(value),
            "mean": mean_value, "relative_difference": float(rel),
            "records": records,
        }
        trials.append(trial)
        _save_checkpoint(partial_path, {"trials": trials})
        if best is None or rel < best["relative_difference"]:
            best = trial
        print(
            f"  [calib {kind}/{variable}] {iteration + 1}: {value:.5f} "
            f"mean={mean_value:.5f} rel={rel:.4f}",
            flush=True,
        )
        if rel < 0.018:
            break
        if increasing:
            if mean_value < target:
                lo = value
            else:
                hi = value
        else:
            if mean_value > target:
                lo = value
            else:
                hi = value
    assert best is not None
    result = {
        "variable": variable, "value": float(best["value"]),
        "mean": float(best["mean"]),
        "relative_difference": float(best["relative_difference"]),
        "trials": trials,
    }
    _save_checkpoint(path, result)
    return result


def _group_summary(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ratios = np.array([r["mu_ratio"] for r in records], dtype=np.float64)
    out: Dict[str, Any] = {
        "samples": len(records),
        "chain_chi2": _mean_std([r["features"]["chain_chi2"] for r in records]),
        "dipole_cv": _mean_std([r["features"]["dipole_cv"] for r in records]),
        "petrov_skew": _mean_std([r["features"]["petrov_skew"] for r in records]),
        "log_gap_ratio": _mean_std([r["features"]["log_gap_ratio"] for r in records]),
        "mu_ratio_mean": [float(x) for x in ratios.mean(axis=0)],
        "geometry_sec": _mean_std([r["timing"]["geometry_sec"] for r in records]),
        "feature_sec": _mean_std([r["timing"]["feature_sec"] for r in records]),
    }
    if records and "v1_to_v6" in records[0].get("axis", {}):
        axes = [r["axis"]["v1_to_v6"] for r in records]
        axis_arr = np.asarray(axes, dtype=np.float64)
        out["axis_v1_to_v6_mean"] = [float(x) for x in axis_arr.mean(axis=0)]
        out["axis_v1_to_v6_std"] = [float(x) for x in axis_arr.std(axis=0)]
        out["v1_to_v6"] = _mean_std([x[0] for x in axes])
        out["v2_to_v6"] = _mean_std([x[1] for x in axes])
        out["v3_to_v6"] = _mean_std([x[2] for x in axes])
        out["v4_to_v6"] = _mean_std([x[3] for x in axes])
        out["v4_over_v3_rate"] = float(np.mean([x[3] > x[2] for x in axes]))
    return out


def _delta_from_mean(obs: float, flat: float) -> float:
    return float(math.sqrt(max(0.0, obs * obs - flat * flat)))


def run_subexperiment_A(
    common_mink: Sequence[Dict[str, Any]],
    strong_all: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    print("\n=== Sub-experiment A: RNC waist ellipsoid and five-spacetime collapse ===", flush=True)
    path = OUT_DIR / "_checkpoint_A.json"
    if path.exists():
        print("  resumed sub-experiment A", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))

    pp09 = _run_group(
        OUT_DIR / "_checkpoint_A_pp09.json", "ppWave", 15000, 0.9, 0.0, 10, 112000
    )
    nar065 = _run_group(
        OUT_DIR / "_checkpoint_A_nar065.json", "Nariai", 15000, 0.65, 0.0, 10, 112100
    )
    kas_u1 = _run_group(
        OUT_DIR / "_checkpoint_A_kas_u1_22.json", "KasnerU", 15000, 1.0, 0.22, 10, 112200
    )
    kas_u4 = _run_group(
        OUT_DIR / "_checkpoint_A_kas_u4_06.json", "KasnerU", 15000, 4.0, 0.06, 10, 112300
    )
    pp13 = _run_group(
        OUT_DIR / "_checkpoint_A_pp13.json", "ppWave", 15000, 1.3, 0.0, 10, 112400
    )
    nar102 = _run_group(
        OUT_DIR / "_checkpoint_A_nar102.json", "Nariai", 15000, 1.02, 0.0, 10, 112500
    )

    mink_tagged = _tag(common_mink, "Mink")
    pp09_tagged = _tag(pp09, "ppWave_0.9")
    nar065_tagged = _tag(nar065, "Nariai_0.65")
    ku1_tagged = _tag(kas_u1, "KasnerD_0.22")
    ku4_tagged = _tag(kas_u4, "KasnerI_u4_0.06")
    schw_weak = _tag(list(strong_all)[:10], "Schwarzschild_strong_3.1")
    pp13_tagged = _tag(pp13, "ppWave_1.3")
    nar102_tagged = _tag(nar102, "Nariai_1.02")
    tau_strong = float(strong_all[0]["param2"])

    mink_mean = float(np.mean([r["features"]["dipole_cv"] for r in common_mink]))
    geometry_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    def geometry(kind: str, param: float, param2: float = 0.0) -> Dict[str, Any]:
        key = (kind, float(param), float(param2))
        if key not in geometry_cache:
            if kind == "ppWave":
                geometry_cache[key] = _ppwave_geometry(param)
            elif kind == "Nariai":
                geometry_cache[key] = _nariai_geometry(param)
            elif kind == "KasnerU":
                geometry_cache[key] = _kasner_geometry(param, param2)
            elif kind == "Schwarzschild":
                geometry_cache[key] = _schwarzschild_geometry(param, param2)
            else:
                raise ValueError(kind)
        return geometry_cache[key]

    weak_specs = (
        ("ppWave_0.9", pp09_tagged, "ppWave", "ppWave", 0.9, 0.0),
        ("Nariai_0.65", nar065_tagged, "Nariai", "Nariai", 0.65, 0.0),
        ("KasnerD_0.22", ku1_tagged, "KasnerD", "KasnerU", 1.0, 0.22),
        ("KasnerI_u4_0.06", ku4_tagged, "KasnerI", "KasnerU", 4.0, 0.06),
        ("Schwarzschild_strong", schw_weak, "Schwarzschild", "Schwarzschild", 4.0, tau_strong),
    )
    weak_points: List[Dict[str, Any]] = []
    for label, records, family, kind, param, param2 in weak_specs:
        stats = _group_summary(records)
        delta = _delta_from_mean(stats["dipole_cv"][0], mink_mean)
        theory = _theory_weyl(kind, param, param2)
        geom = geometry(kind, param, param2)
        weak_points.append({
            "label": label, "family": family, "kind": kind,
            "param": float(param), "param2": float(param2),
            "n": 15000, "samples": len(records),
            "mu_obs": float(stats["dipole_cv"][0]), "mu_flat": float(mink_mean),
            "delta_weyl": float(delta), "W_theory": float(theory["W_theory"]),
            "cv_geom": float(geom["cv_geom"]),
            "delta_over_W": float(delta / theory["W_theory"]),
            "delta_over_cv": float(delta / geom["cv_geom"]),
            "stats": stats, "theory": theory, "geometry": geom,
        })

    collapse_points = list(weak_points)
    for label, records, family, kind, param, param2 in (
        ("ppWave_1.3", pp13_tagged, "ppWave", "ppWave", 1.3, 0.0),
        ("Nariai_1.02", nar102_tagged, "Nariai", "Nariai", 1.02, 0.0),
    ):
        stats = _group_summary(records)
        delta = _delta_from_mean(stats["dipole_cv"][0], mink_mean)
        theory = _theory_weyl(kind, param, param2)
        geom = geometry(kind, param, param2)
        collapse_points.append({
            "label": label, "family": family, "kind": kind,
            "param": float(param), "param2": float(param2),
            "n": 15000, "samples": len(records),
            "mu_obs": float(stats["dipole_cv"][0]), "mu_flat": float(mink_mean),
            "delta_weyl": float(delta), "W_theory": float(theory["W_theory"]),
            "cv_geom": float(geom["cv_geom"]),
            "delta_over_W": float(delta / theory["W_theory"]),
            "delta_over_cv": float(delta / geom["cv_geom"]),
            "stats": stats,
        })

    exp10 = json.loads(EXP10_SUMMARY.read_text(encoding="utf-8"))
    exp10_points = {p["label"]: p for p in exp10["subexperiment_C"]["universal_law"]["points"]}
    exp10_flat = float(exp10["subexperiment_C"]["universal_law"]["flat_baseline_dipole_cv"])
    kasner_d_rho = float(exp10["subexperiment_A"]["group_stats"]["KasnerD"]["param"])
    old_specs = (
        ("Nariai_0.95", "Nariai", "Nariai", 0.95, 0.0, "Nariai_0.95"),
        ("KasnerD_matched", "KasnerD", "KasnerU", 1.0, kasner_d_rho, "KasnerD_matched"),
        ("Schwarzschild_4.0_tau2.5", "Schwarzschild", "Schwarzschild", 4.0, 2.5, "Schwarzschild_4.0"),
        ("Schwarzschild_4.8_tau2.5", "Schwarzschild", "Schwarzschild", 4.8, 2.5, "Schwarzschild_4.8"),
    )
    for label, family, kind, param, param2, key in old_specs:
        p = exp10_points[key]
        theory = _theory_weyl(kind, param, param2)
        geom = geometry(kind, param, param2)
        collapse_points.append({
            "label": label, "family": family, "kind": kind,
            "param": float(param), "param2": float(param2),
            "n": int(p["n"]), "samples": int(p["samples"]),
            "mu_obs": float(p["mu_obs"]),
            "mu_flat": float(p.get("mu_flat", exp10_flat)),
            "delta_weyl": float(p["delta_weyl"]), "W_theory": float(theory["W_theory"]),
            "cv_geom": float(geom["cv_geom"]),
            "delta_over_W": float(p["delta_weyl"] / theory["W_theory"]),
            "delta_over_cv": float(p["delta_weyl"] / geom["cv_geom"]),
            "stats": p.get("stats"), "source": "Exp 10 finalized summary.json",
        })

    w_vals = [p["W_theory"] for p in collapse_points]
    cv_vals = [p["cv_geom"] for p in collapse_points]
    d_vals = [p["delta_weyl"] for p in collapse_points]
    old_collapse_fit = _origin_fit(w_vals, d_vals)
    new_collapse_fit = _origin_fit(cv_vals, d_vals)
    family_rows: Dict[str, Any] = {}
    for family in ("ppWave", "Nariai", "KasnerD", "KasnerI", "Schwarzschild"):
        group = [p for p in collapse_points if p["family"] == family]
        eta = [p["delta_over_cv"] for p in group]
        old_ratio = [p["delta_over_W"] for p in group]
        family_rows[family] = {
            "count": len(group), "eta_jac": _mean_std(eta),
            "delta_over_W": _mean_std(old_ratio),
        }
    family_means = np.array([x["eta_jac"][0] for x in family_rows.values()], dtype=np.float64)
    all_eta = np.array([p["delta_over_cv"] for p in collapse_points], dtype=np.float64)
    eta_jac = float(new_collapse_fit["slope"])
    c_cont = eta_jac / 3.0

    skew_checks = []
    exp10_pp13_skew = float(
        exp10["subexperiment_A"]["group_stats"]["ppWave"]["petrov_skew"][0]
    )
    for label, records, kind, param, param2 in (
        ("ppWave_0.9", pp09_tagged, "ppWave", 0.9, 0.0),
        ("ppWave_1.3", pp13_tagged, "ppWave", 1.3, 0.0),
        ("Nariai_0.65", nar065_tagged, "Nariai", 0.65, 0.0),
        ("Nariai_1.02", nar102_tagged, "Nariai", 1.02, 0.0),
    ):
        fresh_measured = float(np.mean([r["features"]["petrov_skew"] for r in records]))
        measured = exp10_pp13_skew if label == "ppWave_1.3" else fresh_measured
        geom = geometry(kind, param, param2)
        skew_checks.append({
            "label": label, "measured": measured,
            "fresh_n15000_measured": fresh_measured,
            "theory_linear_ellipsoid": float(geom["skew_geom"]),
            "abs_error": float(abs(measured - geom["skew_geom"])),
            "sign_match": bool((measured >= 0.0) == (geom["skew_geom"] >= 0.0)),
        })

    result = {
        "n": 15000, "samples_weak": 10, "mink_baseline": float(mink_mean),
        "records": (
            mink_tagged + pp09_tagged + nar065_tagged + ku1_tagged + ku4_tagged
            + schw_weak + pp13_tagged + nar102_tagged
        ),
        "weak_points": weak_points, "collapse_points": collapse_points,
        "old_axis_fit": old_collapse_fit, "new_cv_axis_fit": new_collapse_fit,
        "eta_jac": eta_jac, "c_cont": c_cont,
        "all_point_eta_cv": float(np.std(all_eta) / np.mean(all_eta)),
        "family_eta_summary": family_rows,
        "cross_spacetime_eta_cv": float(np.std(family_means) / np.mean(family_means)),
        "nonlinear_skew_checks": skew_checks,
    }
    _save_checkpoint(path, result)
    print(f"  A: eta_J={eta_jac:.4f}, c_cont={c_cont:.4f}, global CV-axis R2={new_collapse_fit['r2']:.4f}", flush=True)
    return result


def run_subexperiment_B(
    common_mink: Sequence[Dict[str, Any]],
    strong_all: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    print("\n=== Sub-experiment B: high-SNR Schwarzschild Type D skew ===", flush=True)
    path = OUT_DIR / "_checkpoint_B.json"
    if path.exists():
        print("  resumed sub-experiment B", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))

    schw_base = _run_group(
        OUT_DIR / "_checkpoint_B_SchwBase.json", "Schwarzschild", 15000,
        4.0, 2.5, 14, 114000,
    )
    strong_mean = float(np.mean([r["features"]["dipole_cv"] for r in strong_all]))
    calib = _calibrate_variable(
        OUT_DIR / "_checkpoint_B_pp_calibration.json", "ppWave", "omega", 0.0,
        strong_mean, 0.65, 1.30, [115100 + j for j in range(6)],
        increasing=True, max_iter=5,
    )
    pp_records = _run_group(
        OUT_DIR / "_checkpoint_B_pp_matched.json", "ppWave", 15000,
        float(calib["value"]), 0.0, 14, 115000,
    )

    mink = _tag(common_mink, "Mink")
    base = _tag(schw_base, "Schwarzschild_base")
    strong = _tag(list(strong_all), "Schwarzschild_strong")
    pp_matched = _tag(pp_records, "ppWave_schw_matched")
    all_records = mink + base + strong + pp_matched
    mink_dip = np.array([r["features"]["dipole_cv"] for r in mink], dtype=np.float64)
    mink_mean = float(mink_dip.mean())

    groups: Dict[str, Any] = {}
    for label, group in (
        ("Mink", mink), ("Schwarzschild_base", base),
        ("Schwarzschild_strong", strong), ("ppWave_schw_matched", pp_matched),
    ):
        stats = _group_summary(group)
        dips = np.array([r["features"]["dipole_cv"] for r in group], dtype=np.float64)
        delta = _delta_from_mean(float(dips.mean()), mink_mean)
        stats.update({
            "mu_flat": float(mink_mean), "delta_weyl": float(delta),
            "snr_vs_mink": _cohen_d(dips, mink_dip),
            "delta_over_mu_flat": float(delta / max(mink_mean, 1e-15)),
        })
        if label.startswith("Schwarzschild"):
            axes = [r["axis"]["v1_to_v6"] for r in group]
            stats["v3_dr"] = _mean_std([x[2] for x in axes])
            stats["v4_dr"] = _mean_std([x[3] for x in axes])
            stats["v4_over_v3_rate"] = float(np.mean([x[3] > x[2] for x in axes]))
        groups[label] = stats

    matched_test = _pair_test(
        all_records, "petrov_skew", "Schwarzschild_strong", "ppWave_schw_matched"
    )
    transverse_corr: Dict[str, Any] = {}
    for variable in ("theta", "phi", "dr", "dr2", "t"):
        matrix = np.asarray([r["axis"]["corr"][variable] for r in strong], dtype=np.float64)
        transverse_corr[variable] = {
            "mean": [float(x) for x in matrix.mean(axis=0)],
            "std": [float(x) for x in matrix.std(axis=0)],
        }
    plane_audit = {}
    for key in (
        "v1_v2_s2_plane_energy", "v1_v2_radial_gradient_energy",
        "v1_s2_energy", "v2_s2_energy", "v1_radial_energy", "v2_radial_energy",
    ):
        plane_audit[key] = _mean_std([r["axis"][key] for r in strong])

    result = {
        "n": 15000, "samples_per_group": 14,
        "pp_matched_omega": float(calib["value"]),
        "amplitude_calibration": calib,
        "records": all_records, "group_stats": groups,
        "strong_vs_pp_matched": matched_test,
        "transverse_s2_audit": transverse_corr,
        "plane_projection_audit": plane_audit,
        "strong_ratio_gate": {
            "delta_over_mu_flat": groups["Schwarzschild_strong"]["delta_over_mu_flat"],
            "threshold": 2.2,
            "pass": bool(groups["Schwarzschild_strong"]["delta_over_mu_flat"] > 2.2),
        },
    }
    _save_checkpoint(path, result)
    print(
        f"  B: strong skew={groups['Schwarzschild_strong']['petrov_skew'][0]:.4f}, "
        f"Delta/flat={groups['Schwarzschild_strong']['delta_over_mu_flat']:.3f}, "
        f"N-vs-D acc={matched_test['accuracy']:.3f}",
        flush=True,
    )
    return result


def run_subexperiment_C(common_mink: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n=== Sub-experiment C: Kasner circle continuous Petrov curve ===", flush=True)
    path = OUT_DIR / "_checkpoint_C.json"
    if path.exists():
        print("  resumed sub-experiment C", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))

    cal_path = OUT_DIR / "_checkpoint_C_calibration.json"
    if cal_path.exists():
        calibration = json.loads(cal_path.read_text(encoding="utf-8"))
        print("  resumed C calibration", flush=True)
    else:
        low_records = [
            _extract_universe("KasnerU", 15000, 116100 + j, 4.0, 0.02)
            for j in range(6)
        ]
        low_mean = float(np.mean([r["features"]["dipole_cv"] for r in low_records]))
        if low_mean > 0.110:
            u4_fit = _calibrate_variable(
                OUT_DIR / "_checkpoint_C_u4_fit.json", "KasnerU", "rho", 4.0,
                0.100, 0.02, 0.15, [116100 + j for j in range(6)],
                increasing=False, max_iter=5,
            )
            rho4 = float(u4_fit["value"])
            target = 0.100
            u4_low = {"rho": rho4, "mean": float(u4_fit["mean"]), "records": low_records}
            unreachable = False
        else:
            rho4 = 0.02
            target = low_mean
            u4_low = {"rho": rho4, "mean": low_mean, "records": low_records}
            unreachable = bool(low_mean < 0.085)
        rho2_fit = _calibrate_variable(
            OUT_DIR / "_checkpoint_C_u2_fit.json", "KasnerU", "rho", 2.0,
            target, 0.015, 0.30, [117100 + j for j in range(6)],
            increasing=False, max_iter=5,
        )
        rho1_fit = _calibrate_variable(
            OUT_DIR / "_checkpoint_C_u1_fit.json", "KasnerU", "rho", 1.0,
            target, 0.015, 0.30, [118100 + j for j in range(6)],
            increasing=False, max_iter=5,
        )
        pp_fit = _calibrate_variable(
            OUT_DIR / "_checkpoint_C_pp_fit.json", "ppWave", "omega", 0.0,
            target, 0.55, 1.30, [119100 + j for j in range(6)],
            increasing=True, max_iter=5,
        )
        calibration = {
            "target_A_I": float(target), "rho_u4": float(rho4),
            "u4_safe_low": u4_low, "typeI_unreachable_low": unreachable,
            "u2": rho2_fit, "u1": rho1_fit, "ppWave": pp_fit,
        }
        _save_checkpoint(cal_path, calibration)

    u4_records = _run_group(
        OUT_DIR / "_checkpoint_C_u4.json", "KasnerU", 15000,
        4.0, float(calibration["rho_u4"]), 14, 116000,
    )
    u2_records = _run_group(
        OUT_DIR / "_checkpoint_C_u2.json", "KasnerU", 15000,
        2.0, float(calibration["u2"]["value"]), 14, 117000,
    )
    u1_records = _run_group(
        OUT_DIR / "_checkpoint_C_u1.json", "KasnerU", 15000,
        1.0, float(calibration["u1"]["value"]), 14, 118000,
    )
    pp_records = _run_group(
        OUT_DIR / "_checkpoint_C_pp.json", "ppWave", 15000,
        float(calibration["ppWave"]["value"]), 0.0, 14, 119000,
    )

    mink = _tag(common_mink, "Mink")
    pp = _tag(pp_records, "ppWave_C")
    ku4 = _tag(u4_records, "KasnerI_u4")
    ku2 = _tag(u2_records, "KasnerI_u2")
    ku1 = _tag(u1_records, "KasnerD_u1")
    all_records = mink + pp + ku4 + ku2 + ku1
    groups = {
        "Mink": _group_summary(mink), "ppWave_C": _group_summary(pp),
        "KasnerI_u4": _group_summary(ku4), "KasnerI_u2": _group_summary(ku2),
        "KasnerD_u1": _group_summary(ku1),
    }
    calibration_target = float(calibration["target_A_I"])
    target = float(groups["KasnerI_u4"]["dipole_cv"][0])
    matched_labels = ("ppWave_C", "KasnerI_u4", "KasnerI_u2", "KasnerD_u1")
    rels = {
        label: abs(groups[label]["dipole_cv"][0] - target) / max(abs(target), 1e-12)
        for label in matched_labels
    }
    amplitude = {
        "calibration_target_A_I": calibration_target,
        "target_A_I": target, "relative_differences": rels,
        "max_relative_difference": float(max(rels.values())),
        "pass_5pct": bool(max(rels.values()) < 0.05),
    }
    pair_n_i = _pair_test(all_records, "petrov_skew", "ppWave_C", "KasnerI_u4")
    pair_i_d = _pair_test(all_records, "petrov_skew", "KasnerI_u4", "KasnerD_u1")
    pair_n_d = _pair_test(all_records, "petrov_skew", "ppWave_C", "KasnerD_u1")
    four = _four_class_knn(all_records)
    u_values = [1.0, 2.0, 4.0]
    theory_curve = [float(-3.0 / (2.0 * u + 1.0)) for u in u_values]
    measured_curve = [groups[key]["petrov_skew"][0] for key in ("KasnerD_u1", "KasnerI_u2", "KasnerI_u4")]
    result = {
        "n": 15000, "samples_per_group": 14,
        "calibration": calibration, "amplitude_match": amplitude,
        "records": all_records, "group_stats": groups,
        "kasner_circle": {
            "u": u_values, "theory_skew": theory_curve,
            "measured_skew": measured_curve,
            "ppWave_skew": groups["ppWave_C"]["petrov_skew"][0],
            "ppWave_analytic_skew": _ppwave_geometry(
                float(calibration["ppWave"]["value"])
            )["skew_geom"],
        },
        "pairwise_tests": {
            "TypeN_vs_TypeI_u4": pair_n_i,
            "TypeI_u4_vs_TypeD_u1": pair_i_d,
            "TypeN_vs_TypeD_u1": pair_n_d,
        },
        "four_class": four,
    }
    _save_checkpoint(path, result)
    print(
        f"  C: amplitude max rel={amplitude['max_relative_difference']:.4f}, "
        f"u4-vs-u1 acc={pair_i_d['accuracy']:.3f}, four-class={four['accuracy']:.3f}",
        flush=True,
    )
    if not amplitude["pass_5pct"]:
        raise AssertionError(f"Kasner-circle amplitude gate failed: {amplitude}")
    return result


def plot_results(summary: Dict[str, Any], path: Path) -> None:
    A, B, C = summary["subexperiment_A"], summary["subexperiment_B"], summary["subexperiment_C"]
    fig = plt.figure(figsize=(22.0, 15.0), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.33, wspace=0.27)
    family_style = {
        "ppWave": ("#d62728", "^"), "Nariai": ("#1f77b4", "s"),
        "KasnerD": ("#9467bd", "D"), "KasnerI": ("#ff7f0e", "P"),
        "Schwarzschild": ("#2ca02c", "o"),
    }

    # 1. First-principles waist-ellipsoid collapse: old W vs new CV_geom.
    sub1 = gs[0, 0].subgridspec(1, 2, wspace=0.34)
    ax_old = fig.add_subplot(sub1[0, 0])
    ax_new = fig.add_subplot(sub1[0, 1])
    points = A["collapse_points"]
    for family, (color, marker) in family_style.items():
        gp = [p for p in points if p["family"] == family]
        if gp:
            ax_old.scatter(
                [p["W_theory"] for p in gp], [p["delta_weyl"] for p in gp],
                color=color, marker=marker, s=65, label=family,
            )
            ax_new.scatter(
                [p["cv_geom"] for p in gp], [p["delta_weyl"] for p in gp],
                color=color, marker=marker, s=65, label=family,
            )
    xw = np.linspace(0.0, max(p["W_theory"] for p in points) * 1.08, 100)
    xc = np.linspace(0.0, max(p["cv_geom"] for p in points) * 1.08, 100)
    of, nf = A["old_axis_fit"], A["new_cv_axis_fit"]
    ax_old.plot(xw, of["slope"] * xw, "--", color="black", lw=1.4)
    ax_new.plot(xc, nf["slope"] * xc, "--", color="black", lw=1.4,
                label=f"eta_J={nf['slope']:.3f}")
    ax_old.set_xlabel("old W_theory = tau^2 * rms(E_a)")
    ax_old.set_ylabel("de-biased Delta_Weyl")
    ax_old.set_title(f"1a. Old tidal axis (origin R2={of['r2']:.3f})", fontsize=10)
    ax_new.set_xlabel("new CV_geom(L_a^2)")
    ax_new.set_ylabel("de-biased Delta_Weyl")
    ax_new.set_title(f"1b. RNC waist axis (origin R2={nf['r2']:.3f})", fontsize=10)
    for ax in (ax_old, ax_new):
        ax.grid(True, alpha=0.25); ax.legend(fontsize=6.5)

    # 2. Weak-field ratio convergence and nonlinear skew comparison.
    sub2 = gs[0, 1].subgridspec(2, 1, hspace=0.58)
    ax_ratio = fig.add_subplot(sub2[0, 0])
    ax_skew = fig.add_subplot(sub2[1, 0])
    weak = A["weak_points"]
    names = [p["label"].replace("Schwarzschild_strong", "Schwarz_strong") for p in weak]
    ratios = [p["delta_over_W"] for p in weak]
    ax_ratio.bar(np.arange(len(weak)), ratios, color=["#d62728", "#1f77b4", "#9467bd", "#ff7f0e", "#2ca02c"], alpha=0.78)
    ax_ratio.axhline(A["c_cont"], color="black", ls="--", lw=1.4,
                     label=f"c_cont=eta_J/3={A['c_cont']:.3f}")
    ax_ratio.set_xticks(np.arange(len(weak)))
    ax_ratio.set_xticklabels(names, rotation=18, ha="right", fontsize=7)
    ax_ratio.set_ylabel("Delta_Weyl / W_theory")
    ax_ratio.set_title("2a. Weak-field convergence toward c_cont", fontsize=10)
    ax_ratio.grid(True, axis="y", alpha=0.25); ax_ratio.legend(fontsize=7)
    skews = A["nonlinear_skew_checks"]
    ax_skew.scatter(
        [x["theory_linear_ellipsoid"] for x in skews],
        [x["measured"] for x in skews], s=70, color="#1f77b4",
    )
    offsets = {
        "ppWave_0.9": (8, -12), "ppWave_1.3": (-70, 11),
        "Nariai_0.65": (6, 7), "Nariai_1.02": (6, -10),
    }
    for x in skews:
        ax_skew.annotate(x["label"], (x["theory_linear_ellipsoid"], x["measured"]),
                         xytext=offsets.get(x["label"], (4, 3)),
                         textcoords="offset points", fontsize=7)
    lim = [min(-1.1, min(x["measured"] for x in skews) - 0.1),
           max(0.25, max(x["measured"] for x in skews) + 0.1)]
    ax_skew.plot(lim, lim, "--", color="black", lw=1.2)
    ax_skew.set_xlabel("analytic skew(L_a^2)"); ax_skew.set_ylabel("measured V7 petrov_skew")
    ax_skew.set_title("2b. Nonlinear Petrov skew: measurement vs ellipsoid theory", fontsize=10)
    ax_skew.grid(True, alpha=0.25)

    # 3. High-SNR Schwarzschild Type D vs matched pp-wave and axis audit.
    ax3 = fig.add_subplot(gs[1, 0])
    style_b = {
        "Mink": ("#777777", "o"), "Schwarzschild_base": ("#2ca02c", "v"),
        "Schwarzschild_strong": ("#1b7837", "D"), "ppWave_schw_matched": ("#d62728", "^"),
    }
    for label, (color, marker) in style_b.items():
        rec = [r for r in B["records"] if r["label"] == label]
        ax3.scatter(
            [r["features"]["dipole_cv"] for r in rec],
            [r["features"]["petrov_skew"] for r in rec],
            color=color, marker=marker, alpha=0.72, s=45, label=label,
        )
    ax3.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax3.set_xlabel("V7 dipole_cv"); ax3.set_ylabel("V7 petrov_skew")
    ax3.set_title("3. High-SNR Schwarzschild Type D vs matched pp-wave", fontsize=10)
    ax3.grid(True, alpha=0.25); ax3.legend(fontsize=6.5)
    inset = ax3.inset_axes([0.58, 0.08, 0.38, 0.34])
    radial = B["group_stats"]["Schwarzschild_strong"]["axis_v1_to_v6_mean"][:4]
    inset.bar(np.arange(1, 5), radial, color="#2ca02c", alpha=0.8)
    inset.set_xticks([1, 2, 3, 4]); inset.set_ylim(0.0, 1.0)
    inset.set_title("abs(corr(v_k, dr))", fontsize=7); inset.tick_params(labelsize=7)
    plane = B["plane_projection_audit"]
    ax3.text(
        0.02, 0.04,
        f"S2 energy(v1,v2)={plane['v1_v2_s2_plane_energy'][0]:.3f}\n"
        f"radial-gradient energy={plane['v1_v2_radial_gradient_energy'][0]:.3f}",
        transform=ax3.transAxes, fontsize=7,
        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none"},
    )

    # 4. Kasner-circle Petrov skew law.
    ax4 = fig.add_subplot(gs[1, 1])
    kc = C["kasner_circle"]
    ugrid = np.linspace(1.0, 4.6, 200)
    ax4.plot(ugrid, -3.0 / (2.0 * ugrid + 1.0), "-", color="black", lw=1.8,
             label="analytic -3/(2u+1)")
    ax4.errorbar(
        kc["u"], kc["measured_skew"],
        yerr=[C["group_stats"][k]["petrov_skew"][1] for k in ("KasnerD_u1", "KasnerI_u2", "KasnerI_u4")],
        fmt="o", color="#9467bd", capsize=3, ms=7, label="measured Kasner circle",
    )
    ax4.axhline(0.0, color="#555555", ls=":", lw=1.0, label="u -> infinity (Type N) theory limit")
    ax4.scatter([5.25], [kc["ppWave_skew"]], marker="^", s=85, color="#d62728",
                label=f"Type N measured ({kc['ppWave_skew']:.3f})")
    ax4.axvline(4.85, color="#999999", ls="--", lw=0.8)
    ax4.set_xlim(0.8, 5.6); ax4.set_ylim(-1.15, 0.35)
    ax4.set_xticks([1, 2, 4, 5.25]); ax4.set_xticklabels(["1", "2", "4", "Type N"])
    ax4.set_xlabel("Kasner-circle u / Type N limit")
    ax4.set_ylabel("petrov_skew")
    ax4.set_title("4. Kasner-circle continuous Petrov skew law", fontsize=10)
    ax4.grid(True, alpha=0.25); ax4.legend(fontsize=7)

    fig.suptitle(
        "Exp 11: RNC waist-ellipsoid theorem, high-SNR Schwarzschild Type D, "
        "and continuous Kasner-circle Petrov curve",
        fontsize=14, fontweight="bold",
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.94, bottom=0.065,
                        hspace=0.30, wspace=0.24)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def update_research_log(summary: Dict[str, Any]) -> None:
    A, B, C = summary["subexperiment_A"], summary["subexperiment_B"], summary["subexperiment_C"]
    audits = summary["audits"]
    strong = B["group_stats"]["Schwarzschild_strong"]
    pair_id = C["pairwise_tests"]["TypeI_u4_vs_TypeD_u1"]
    section = "\n".join([
        LOG_MARKER,
        "### Exp 11 — RNC 腰围椭球定理、高信噪比史瓦西 Type D 与 Kasner 圆连续彼得罗夫律",
        "",
        "- 完整战报：`reports/exp11_report.md`；原始数据：`results/exp11_analytic_theory_and_closure/summary.json`。",
        f"- 前置审计：独立 20×64 光学测地线最大相对误差 {audits['optical_geodesic']['max_relative_error']:.3e}；"
        f"Kasner 4×32 复合 GL 最大误差 {audits['kasner_circle_gl']['max_abs_error']:.3e}；"
        "Schwarzschild/Kasner 传递性违例均为 0。",
        f"- 几何控制：Milne CV={audits['geometry_controls']['milne_rho=0.08']['cv_geom']:.3e}；"
        f"Kasner rho=0.98 最大 CV={max(audits['geometry_controls']['kasner_rho=0.98_cv_geom'].values()):.3e}。",
        f"- 新 CV_geom 普适坍缩：eta_J={A['eta_jac']:.4f}，c_cont={A['c_cont']:.4f}，"
        f"过原点 R2={A['new_cv_axis_fit']['r2']:.4f}；各时空族 eta 的跨时空 CV={A['cross_spacetime_eta_cv']:.4f}。",
        f"- 史瓦西 n=15000 强场：petrov_skew={strong['petrov_skew'][0]:.4f}+/-{strong['petrov_skew'][1]:.4f}，"
        f"Delta/mu_flat={strong['delta_over_mu_flat']:.3f}；对同幅值 ppWave 盲测准确率="
        f"{100.0 * B['strong_vs_pp_matched']['accuracy']:.3f}%。",
        f"- Kasner 圆：u=4 vs u=1 盲测准确率 {100.0 * pair_id['accuracy']:.3f}%，"
        f"Cohen d={pair_id['cohen_d']:.4f}，Welch p={pair_id['welch_p']:.4g}；"
        f"四类真空混淆矩阵准确率 {100.0 * C['four_class']['accuracy']:.3f}%。",
        f"- 总耗时 {summary['elapsed_sec']:.1f} s；显存峰值 {summary['peak_gpu_memory_gb']:.3f} GB。",
        "",
    ])
    text = LOG_PATH.read_text(encoding="utf-8")
    if LOG_MARKER in text:
        head, tail = text.split(LOG_MARKER, 1)
        line_end = tail.find("\n")
        next_marker = tail.find("<!-- EXP", line_end + 1)
        rest = tail[next_marker:] if next_marker >= 0 else ""
        text = head.rstrip() + "\n" + section + rest
    else:
        text = text.rstrip() + "\n\n" + section
    LOG_PATH.write_text(text, encoding="utf-8")


def _print_summary(summary: Dict[str, Any]) -> None:
    A, B, C = summary["subexperiment_A"], summary["subexperiment_B"], summary["subexperiment_C"]
    print("\n=== EXP 11 SUMMARY ===", flush=True)
    print(f"optical max rel: {summary['audits']['optical_geodesic']['max_relative_error']:.3e}")
    print(
        f"eta_J={A['eta_jac']:.4f}, c_cont={A['c_cont']:.4f}, "
        f"old R2={A['old_axis_fit']['r2']:.4f}, new R2={A['new_cv_axis_fit']['r2']:.4f}"
    )
    print(
        f"Schwarz strong skew={B['group_stats']['Schwarzschild_strong']['petrov_skew'][0]:.4f}, "
        f"N-vs-D acc={B['strong_vs_pp_matched']['accuracy']:.4f}"
    )
    print(
        f"Kasner u4-vs-u1 acc={C['pairwise_tests']['TypeI_u4_vs_TypeD_u1']['accuracy']:.4f}, "
        f"four-class={C['four_class']['accuracy']:.4f}"
    )
    print(
        f"elapsed={summary['elapsed_sec']:.1f}s peak={summary['peak_gpu_memory_gb']:.3f}GB",
        flush=True,
    )


def _recorded_compute_sec(summary: Dict[str, Any]) -> float:
    """Deduplicated sample geometry+feature time covered by all checkpoints."""
    records: List[Dict[str, Any]] = []
    A, B, C = (
        summary["subexperiment_A"], summary["subexperiment_B"],
        summary["subexperiment_C"],
    )
    records.extend(A.get("records", []))
    records.extend(B.get("records", []))
    records.extend(C.get("records", []))
    a_cal = A.get("calibration", {})
    records.extend(a_cal.get("target_records", []))
    for side in ("kasnerD", "kasnerI"):
        for trial in a_cal.get(side, {}).get("trials", []):
            records.extend(trial.get("records", []))
    for trial in B.get("amplitude_calibration", {}).get("trials", []):
        records.extend(trial.get("records", []))
    records.extend(C["calibration"].get("u4_safe_low", {}).get("records", []))
    for side in ("u2", "u1", "ppWave"):
        for trial in C["calibration"].get(side, {}).get("trials", []):
            records.extend(trial.get("records", []))
    unique: Dict[Tuple[Any, ...], float] = {}
    for rec in records:
        if not isinstance(rec, dict) or "timing" not in rec:
            continue
        key = (
            rec.get("kind"), rec.get("n"), rec.get("seed"),
            rec.get("param"), rec.get("param2"),
        )
        unique[key] = max(unique.get(key, 0.0), float(rec["timing"]["sample_sec"]))
    audit_runtime = summary.get("audits", {}).get("v7_n15000_runtime", {})
    return float(sum(unique.values()) + audit_runtime.get("sample_sec", 0.0))


def main() -> None:
    t_start = time.perf_counter()
    resumed = any(OUT_DIR.glob("_checkpoint_*.json")) if OUT_DIR.exists() else False
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    audits = run_audits()
    common_mink = _run_group(
        OUT_DIR / "_checkpoint_common_Mink.json", "Mink", 15000,
        0.0, 0.0, 14, 111000,
    )
    tau_strong = float(audits["schwarzschild_transitivity"]["selected_tau_half"])
    strong_all = _run_group(
        OUT_DIR / "_checkpoint_common_SchwStrong.json", "Schwarzschild", 15000,
        4.0, tau_strong, 14, 113000,
    )
    A = run_subexperiment_A(common_mink, strong_all)
    B = run_subexperiment_B(common_mink, strong_all)
    C = run_subexperiment_C(common_mink)
    peak = torch.cuda.max_memory_allocated() / (1024.0**3) if torch.cuda.is_available() else 0.0
    wall_sec = float(time.perf_counter() - t_start)
    if peak <= 0.0 and "v7_n15000_runtime" in audits:
        peak = float(audits["v7_n15000_runtime"]["peak_gpu_memory_gb"])
    summary: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "configs": {
            "n_main": 15000, "A_weak_samples": 10, "B_samples": 14,
            "C_samples": 14, "N_mc": N_MC,
        },
        "audits": audits,
        "subexperiment_A": A, "subexperiment_B": B, "subexperiment_C": C,
        "elapsed_sec": float(wall_sec),
        "peak_gpu_memory_gb": float(peak),
    }
    if resumed:
        summary["elapsed_sec"] = _recorded_compute_sec(summary)
        summary["elapsed_scope"] = "deduplicated sum of sample geometry+feature timings"
    _validate_finite(summary)
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(summary, OUT_DIR / "exp11_analytic_theory_closure.png")
    update_research_log(summary)
    for checkpoint in OUT_DIR.glob("_checkpoint_*.json"):
        checkpoint.unlink()
    _print_summary(summary)


if __name__ == "__main__":
    main()
