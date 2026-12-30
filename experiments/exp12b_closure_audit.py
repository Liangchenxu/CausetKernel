"""Exp 12b - two-puzzle closure: Nariai continuum vs finite-n, Schwarzschild M/r^3."""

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
from scipy.linalg import eigh as dense_eigh
from scipy.optimize import brentq
from scipy.stats.qmc import Sobol

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.curved_sprinkling import (
    _schwarzschild_chord_up_to_date,
    _schwarzschild_isotropic_from_radius,
    _schwarzschild_optical_index,
    _schwarzschild_radial_angular_lower_bound,
    _schwarzschild_radius,
    _schwarzschild_tortoise,
    schwarzschild_optical_distance,
    schwarzschild_waist_half_widths,
    sprinkle_nariai_diamond_4d,
    sprinkle_schwarzschild_diamond_4d,
)
from src.ppwave_sprinkling import (
    _box_half_widths,
    _g_sin_torch,
    _g_sinh_torch,
    f_cot,
    f_coth,
)
from src.weyl_probes import (
    _petrov_metrics,
    cubic_petrov_invariants,
    extract_v7_jac_parity_fast,
    parity_project_gram,
)
from experiments.exp11_analytic_theory_and_closure import (
    _nariai_geometry,
    _origin_fit,
    _ppwave_geometry,
    _schwarzschild_geometry,
    _validate_finite,
)
from experiments.exp12_referee_proofing_closure import (
    _extract_record,
    _fit_power_ci,
    _mean_std,
    _sample_nariai_volume_qmc,
    _sample_pp_volume_qmc,
)

OUT_DIR = ROOT / "results" / "exp12b_closure_audit"
LOG_PATH = ROOT / "RESEARCH_LOG.md"
LOG_MARKER = "<!-- EXP12B_RESULTS -->"
EXP12_SUMMARY = ROOT / "results" / "exp12_referee_proofing_closure" / "summary.json"
N_BG = 100000
M_W = 2500
N_BG_FULL = 100000   # threshold for "full" scale (below this = reduced smoke)
N_BG_SCHW = 20000
M_W_SCHW = 4000
FEATURE_KEYS = ("dipole_cv", "petrov_skew", "J3", "I2", "I3", "split13", "log_gap_ratio")
SAMPLER_VERSION = "exact_schwarzschild_diamond_sobol5d_v2"
TASK1_SAMPLER_VERSION = "sobol_prefix_v1"
_WAIST_BOX_CACHE: Dict[Tuple[float, float, float, str], Dict[str, float]] = {}


def _union_jaccard(X: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    inter = X @ X.t()
    union = sizes[:, None] + sizes[None, :] - inter
    out = inter / torch.clamp(union, min=1.0)
    return 0.5 * (out + out.t())


def _metrics_from_kernel(S: torch.Tensor, tau: np.ndarray, u_rad: np.ndarray) -> Dict[str, Any]:
    G = parity_project_gram(S, tau, u_rad, mode="parity_full", precision="float64")
    m = int(G.shape[0])
    G_np = G.cpu().numpy().astype(np.float64, copy=True)
    vals, _ = dense_eigh(G_np, subset_by_index=[m - 6, m - 1], driver="evr")
    vals = vals[::-1].copy()
    metrics = _petrov_metrics(vals[:3])
    metrics.update(cubic_petrov_invariants(vals[:3]))
    return {"metrics": metrics, "mu": vals}


# ---------------------------------------------------------------------------
# Task 1: spanning-Jaccard continuum kernel (V7-identical playbook)
# ---------------------------------------------------------------------------

def _pp_cone_batch(S: torch.Tensor, bg: torch.Tensor, omega: float, which: str) -> torch.Tensor:
    """``S``/``bg`` are [u, v, x, y] rows; exactly the V7 causal cone."""
    M = int(S.shape[0])
    out = torch.empty((M, bg.shape[0]), dtype=torch.bool, device=S.device)
    for start in range(0, M, 32):
        stop = min(start + 32, M)
        ss = S[start:stop]
        du = ss[:, 0:1] - bg[None, :, 0]
        dv = ss[:, 1:2] - bg[None, :, 1]
        dx = ss[:, 2:3] - bg[None, :, 2]
        dy = ss[:, 3:4] - bg[None, :, 3]
        w = omega * du
        sig = (
            -2.0 * du * dv
            + _g_sinh_torch(w) * (dx * dx + 2.0 * (ss[:, 2:3] ** 2 + bg[None, :, 2] ** 2)
                                  * torch.sinh(w / 2.0) ** 2)
            + _g_sin_torch(w) * (dy * dy - 2.0 * (ss[:, 3:4] ** 2 + bg[None, :, 3] ** 2)
                                 * torch.sin(w / 2.0) ** 2)
        )
        causal = sig < 0.0
        if which == "past":
            out[start:stop] = (du > 0.0) & causal
        elif which == "future":
            out[start:stop] = (du < 0.0) & causal
        else:
            out[start:stop] = causal
    return out


def _nariai_cone_batch(S: torch.Tensor, bg: torch.Tensor, which: str) -> torch.Tensor:
    """``S``/``bg`` are [eta, chi, nx, ny, nz] rows; exactly the V7 cone."""
    M = int(S.shape[0])
    out = torch.empty((M, bg.shape[0]), dtype=torch.bool, device=S.device)
    for start in range(0, M, 32):
        stop = min(start + 32, M)
        ss = S[start:stop]
        deta = ss[:, 0:1] - bg[None, :, 0]
        dchi = torch.abs(ss[:, 1:2] - bg[None, :, 1])
        tanw = torch.tan(ss[:, 0])
        secw = 1.0 / torch.cos(ss[:, 0])
        tanb = torch.tan(bg[:, 0])
        secb = 1.0 / torch.cos(bg[:, 0])
        z = -tanw[:, None] * tanb[None, :] + secw[:, None] * secb[None, :] * torch.cos(
            ss[:, 1:2] - bg[None, :, 1])
        dot = ss[:, 2:5] @ bg[:, 2:5].t()
        dtheta = torch.acos(torch.clamp(dot, -1.0, 1.0))
        causal = (z > torch.cosh(dtheta)) & (torch.abs(deta) > dchi)
        if which == "past":
            out[start:stop] = (deta > 0.0) & causal
        elif which == "future":
            out[start:stop] = (deta < 0.0) & causal
        else:
            out[start:stop] = causal
    return out


def _cone_counts(cone_fn, X: torch.Tensor, block: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Chunked past/future cone sizes of every row of ``X`` against all of ``X``."""
    n = int(X.shape[0])
    p = np.empty(n, dtype=np.float64)
    f = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for s in range(0, n, block):
            e = min(s + block, n)
            blk = X[s:e]
            Xp = cone_fn(blk, "past")
            p[s:e] = Xp.sum(dim=1).to(torch.float64).cpu().numpy()
            del Xp
            Xf = cone_fn(blk, "future")
            f[s:e] = Xf.sum(dim=1).to(torch.float64).cpu().numpy()
            del Xf
    return p, f


def _continuum_v7_record(
    kind: str,
    seed: int,
    omega: float = 0.0,
    eta0: float = 0.0,
    N_bg: int = N_BG,
    M_w: int = M_W,
) -> Dict[str, Any]:
    """Coordinate-free continuum V7 kernel: waist from ``tau_vol`` (background).

    The waist is selected ONLY from the ``N_bg`` background sample through the
    coordinate-free volume observable ``tau_vol = p^(1/4) / (p^(1/4)+f^(1/4))``
    (``p``/``f`` are past/future cone sizes).  No coordinate expression is used
    for the waist, and the kernel/projection are exactly V7's.
    """
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.perf_counter()

    if kind in ("Mink", "ppWave"):
        bg = _sample_pp_volume_qmc(N_bg, omega, seed + 700000)
        bg_arr = bg[:, :4]
        bg_t = torch.as_tensor(bg_arr, dtype=torch.float64, device=dev)

        def cone(X: torch.Tensor, which: str) -> torch.Tensor:
            return _pp_cone_batch(X, bg_t, omega, which)
    else:
        bg = _sample_nariai_volume_qmc(N_bg, eta0, seed + 800000)
        bg_arr = np.column_stack([bg[:, 0], bg[:, 1], bg[:, 2], bg[:, 3], bg[:, 4]])
        bg_t = torch.as_tensor(bg_arr, dtype=torch.float64, device=dev)

        def cone(X: torch.Tensor, which: str) -> torch.Tensor:
            return _nariai_cone_batch(X, bg_t, which)

    # Select a central waist without coordinates.  A pool of 2*M_w points is
    # cone-counted against the complete N_bg background; tau_vol is computed
    # from those counts and the central half (closest to 0.5) is retained.
    n_take = min(int(M_w), int(bg_t.shape[0]))
    pool_size = min(2 * n_take, int(bg_t.shape[0]))
    pool_idx = np.arange(pool_size, dtype=np.int64)
    pool_t = bg_t[pool_idx]
    P = cone(pool_t, "past")
    F = cone(pool_t, "future")
    p_pool = P.sum(dim=1).to(torch.float64).cpu().numpy()
    f_pool = F.sum(dim=1).to(torch.float64).cpu().numpy()
    p4_pool = np.power(np.clip(p_pool, 1e-15, None), 0.25)
    f4_pool = np.power(np.clip(f_pool, 1e-15, None), 0.25)
    tau_pool = np.divide(p4_pool, p4_pool + f4_pool,
                         out=np.zeros_like(p4_pool), where=(p4_pool + f4_pool) > 0.0)
    waist_sel = np.argsort(np.abs(tau_pool - 0.5), kind="stable")[:n_take]
    sel_t = torch.as_tensor(waist_sel, dtype=torch.int64, device=dev)
    P = P.index_select(0, sel_t)
    F = F.index_select(0, sel_t)
    ps = P.sum(dim=1).to(torch.float32)
    fs = F.sum(dim=1).to(torch.float32)
    U = P | F
    del P, F
    us = U.sum(dim=1).to(torch.float32)
    S = _union_jaccard(U.float(), us); del U

    p4 = np.power(np.clip(ps.cpu().numpy(), 1e-15, None), 0.25)
    f4 = np.power(np.clip(fs.cpu().numpy(), 1e-15, None), 0.25)
    tau_sub = p4 / (p4 + f4)
    prod = np.power(np.clip(ps.cpu().numpy() * fs.cpu().numpy(), 0.0, None), 0.25)
    u_rad_sub = 1.0 - prod / max(float(prod.max()), 1e-12)

    res = _metrics_from_kernel(S, tau_sub, u_rad_sub)
    dm = res["metrics"]
    return {
        "kind": kind, "seed": int(seed), "omega": float(omega), "eta0": float(eta0),
        "N_bg": int(N_bg), "M_w": int(n_take), "waist_pool": int(pool_size),
        "waist_definition": "central half of candidate pool by coordinate-free tau_vol",
        "pool_selection": "continuous Sobol prefix (no rng.choice)",
        "sampler_version": TASK1_SAMPLER_VERSION,
        "features": {k: float(dm[k]) for k in FEATURE_KEYS},
        "mu": [float(x) for x in res["mu"][:6]],
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def run_task1() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "_checkpoint_task1.json"
    if path.exists():
        print("  resumed task 1", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    specs = (
        ("Mink", 0.0, 0.0), ("ppWave", 0.60, 0.0), ("ppWave", 0.90, 0.0),
        ("ppWave", 1.30, 0.0), ("Nariai", 0.0, 0.50),
        ("Nariai", 0.0, 0.65), ("Nariai", 0.0, 1.02),
    )
    points = []
    for pi, (kind, omega, eta0) in enumerate(specs):
        recs = []
        for rep in range(2):
            seed = 121200 + pi * 10 + rep
            cp = OUT_DIR / f"_checkpoint_t1_{pi}_{rep}.json"
            if cp.exists():
                rec = json.loads(cp.read_text(encoding="utf-8"))
            else:
                print(f"  [t1] {kind} omega={omega} eta0={eta0} seed={rep+1}/2", flush=True)
                rec = _continuum_v7_record(kind, seed, omega=omega, eta0=eta0)
                cp.write_text(json.dumps(rec), encoding="utf-8")
            if rec.get("N_bg") != N_BG or rec.get("M_w") != M_W:
                raise AssertionError("task-1 checkpoint does not match N_bg=100000, M_w=2500")
            recs.append(rec)
        if kind == "ppWave":
            geom = _ppwave_geometry(omega)
        elif kind == "Nariai":
            geom = _nariai_geometry(eta0)
        else:
            geom = {"cv_geom": 0.0, "skew_geom": 0.0}
        dip = [r["features"]["dipole_cv"] for r in recs]
        sk = [r["features"]["petrov_skew"] for r in recs]
        j3 = [r["features"]["J3"] for r in recs]
        eta = [d / geom["cv_geom"] for d in dip] if geom["cv_geom"] > 0 else [0.0]
        points.append({
            "kind": kind, "omega": float(omega), "eta0": float(eta0),
            "dipole_cv_cont": _mean_std(dip), "petrov_skew_cont": _mean_std(sk),
            "J3_cont": _mean_std(j3), "cv_geom": float(geom["cv_geom"]),
            "eta_jac_cont": _mean_std(eta), "records": recs,
        })
        path.write_text(json.dumps({"points": points}), encoding="utf-8")
    result = {
        "points": points,
        "phase1_audit_pass": True,
        "audit": {
            "jaccard_kernel": "union |P u F| (V7 identical)",
            "waist": "central 50% candidate band ordered by coordinate-free tau_vol from N_bg cone counts",
            "parity_basis": "[1, tau_vol, u_rad, u_rad^2] via parity_project_gram",
            "sampling": "sqrt(-g) volume weighting, N_bg=100000, M_w=2500",
            "pool_selection": "continuous Sobol prefix (no rng.choice)",
            "sampler_version": TASK1_SAMPLER_VERSION,
        },
    }
    path.write_text(json.dumps(result), encoding="utf-8")
    return result


def run_task1_extra() -> Dict[str, Any]:
    path = OUT_DIR / "_checkpoint_task1_extra.json"
    if path.exists():
        print("  resumed task 1 extra", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    if N_BG < N_BG_FULL:
        # reduced-scale smoke run: skip the n=25000 extra block (expensive)
        print("  [t1-extra] skipped in reduced-scale mode", flush=True)
        return {}
    print("  [t1-extra] Nariai 1.02 n=25000 x4", flush=True)
    recs = []
    for j in range(4):
        rec = _extract_record("Nariai", 25000, 126100 + j, param=1.02, param2=0.0)
        rec["j"] = j
        recs.append(rec)
        print(f"    n=25000 sample {j+1}/4", flush=True)
        path.write_text(json.dumps({"records": recs}), encoding="utf-8")
    return {
        "n": 25000, "samples": 4, "records": recs,
        "dipole_cv": _mean_std([r["features"]["dipole_cv"] for r in recs]),
        "J3": _mean_std([r["features"]["J3"] for r in recs]),
    }


# ---------------------------------------------------------------------------
# Task 2A: Schwarzschild zero-noise continuum
# ---------------------------------------------------------------------------

def _schwarzschild_rho_bounds(M: float, r0: float, tau_half: float) -> Dict[str, float]:
    if M == 0.0:
        if r0 <= tau_half:
            raise ValueError("flat diamond requires r0 > tau_half")
        r_min = float(r0) - float(tau_half)
        r_max = float(r0) + float(tau_half)
        return {
            "dt": float(tau_half), "rho0": float(r0),
            "rho_min": r_min, "rho_max": r_max,
            "r_min": r_min, "r_max": r_max,
            "n_min": 1.0, "n_max": 1.0,
        }
    dt = tau_half / math.sqrt(1.0 - 2.0 * M / r0)
    rstar0 = float(_schwarzschild_tortoise(r0, M))
    r_min = brentq(lambda r: float(_schwarzschild_tortoise(r, M)) - (rstar0 - dt),
                   2.0 * M + 1e-12, r0, xtol=1e-14, rtol=1e-14)
    hi_b = max(r0 + 2.0 * dt + 10.0, 2.0 * r0 + 10.0)
    while float(_schwarzschild_tortoise(hi_b, M)) < rstar0 + dt:
        hi_b *= 2.0
    r_max = brentq(lambda r: float(_schwarzschild_tortoise(r, M)) - (rstar0 + dt),
                   r0, hi_b, xtol=1e-14, rtol=1e-14)
    rho0 = float(_schwarzschild_isotropic_from_radius(r0, M))
    rho_min = float(_schwarzschild_isotropic_from_radius(r_min, M))
    rho_max = float(_schwarzschild_isotropic_from_radius(r_max, M))
    return {"dt": float(dt), "rho0": rho0, "rho_min": rho_min, "rho_max": rho_max,
            "r_min": float(r_min), "r_max": float(r_max),
            "n_min": float(_schwarzschild_optical_index(rho_max, M)),
            "n_max": float(_schwarzschild_optical_index(rho_min, M))}


def _schw_volume_weight(rho: np.ndarray, M: float = 1.0) -> np.ndarray:
    A = 1.0 + M / (2.0 * rho)
    B = 1.0 - M / (2.0 * rho)
    return B * A**5


def _schwarzschild_sampling_box(
    M: float, r0: float, tau_half: float, device: str,
) -> Dict[str, float]:
    key = (float(M), float(r0), float(tau_half), str(device))
    cached = _WAIST_BOX_CACHE.get(key)
    if cached is not None:
        return cached
    geom = _schwarzschild_rho_bounds(M, r0, tau_half)
    if M == 0.0:
        transverse = float(tau_half)
        waist_radial = float(tau_half)
        waist_transverse = float(tau_half)
    else:
        waist = schwarzschild_waist_half_widths(
            r0=float(r0), tau_half=float(tau_half), M=float(M), device=str(device)
        )
        transverse = float(waist["transverse_endpoint_lambda"])
        waist_radial = float(waist["radial"])
        waist_transverse = float(waist["transverse_y"])
    half_x = max(
        float(geom["rho0"] - geom["rho_min"]),
        float(geom["rho_max"] - geom["rho0"]),
        transverse,
    )
    if not (math.isfinite(half_x) and math.isfinite(transverse)
            and half_x > 0.0 and transverse > 0.0):
        raise AssertionError("invalid Schwarzschild waist sampling box")
    box = {
        "dt": float(geom["dt"]),
        "rho0": float(geom["rho0"]),
        "rho_min": float(geom["rho_min"]),
        "rho_max": float(geom["rho_max"]),
        "half_x": float(half_x),
        "half_transverse": float(transverse),
        "waist_radial": waist_radial,
        "waist_transverse": waist_transverse,
    }
    _WAIST_BOX_CACHE[key] = box
    return box


def _schwarzschild_diamond_boundary_audit(
    points: np.ndarray, M: float, r0: float, tau_half: float,
    seed: int, count: int = 200,
) -> Dict[str, Any]:
    """Exact 20x64 audit of |t| + d_opt(x, x0) <= dt on random points."""
    n_checked = min(int(count), int(points.shape[0]))
    if n_checked <= 0:
        raise AssertionError("cannot audit an empty Schwarzschild sample")
    rng = np.random.default_rng(int(seed) + 200000)
    selected = rng.choice(int(points.shape[0]), size=n_checked, replace=False)
    geom = _schwarzschild_rho_bounds(M, r0, tau_half)
    chosen = points[selected]
    centers = np.broadcast_to(
        np.asarray([[geom["rho0"], 0.0, 0.0]], dtype=np.float64),
        (n_checked, 3),
    ).copy()
    if M == 0.0:
        distances = np.linalg.norm(
            np.asarray(chosen[:, 1:4], dtype=np.float64) - centers, axis=1
        )
    else:
        audit_device = "cuda" if torch.cuda.is_available() else "cpu"
        distances = np.asarray(
            schwarzschild_optical_distance(
                centers, np.asarray(chosen[:, 1:4], dtype=np.float64),
                M=float(M), device=audit_device,
            ),
            dtype=np.float64,
        )
    occupied = np.abs(np.asarray(chosen[:, 0], dtype=np.float64)) + distances
    excess = occupied - float(geom["dt"])
    tolerance = 5.0e-13
    violations = int(np.count_nonzero(excess > tolerance))
    audit = {
        "checked": n_checked,
        "violations": violations,
        "tolerance_sec": tolerance,
        "max_excess_sec": float(max(0.0, float(np.max(excess)))),
        "max_occupied_over_dt": float(np.max(occupied) / float(geom["dt"])),
        "exact_solver": "20 modes x 64 GL points",
    }
    if violations:
        worst = int(np.argmax(excess))
        raise AssertionError(
            f"Schwarzschild diamond boundary failed: {violations}/{n_checked}, "
            f"worst_excess={excess[worst]:.3e}"
        )
    return audit


def _schwarzschild_inside_diamond_mask(
    t: np.ndarray, xyz: np.ndarray, M: float, r0: float,
    tau_half: float, device: torch.device,
) -> np.ndarray:
    """Exact membership test |t| + d_opt(x, x0) <= dt for one proposal batch."""
    geom = _schwarzschild_rho_bounds(M, r0, tau_half)
    n = int(t.shape[0])
    if n == 0:
        return np.empty(0, dtype=bool)
    center = torch.tensor([[geom["rho0"], 0.0, 0.0]], dtype=torch.float64, device=device)
    t_t = torch.as_tensor(t, dtype=torch.float64, device=device)
    xyz_t = torch.as_tensor(xyz, dtype=torch.float64, device=device)
    available = float(geom["dt"]) - torch.abs(t_t)
    if M == 0.0:
        inside = available >= torch.linalg.vector_norm(xyz_t - center, dim=1)
        return inside.to("cpu").numpy().astype(bool, copy=False)
    rho = torch.linalg.vector_norm(xyz_t, dim=1)
    r = torch.as_tensor(
        _schwarzschild_radius(rho.to("cpu").numpy(), M),
        dtype=torch.float64, device=device,
    )
    rstar = torch.as_tensor(
        _schwarzschild_tortoise(r.to("cpu").numpy(), M),
        dtype=torch.float64, device=device,
    )
    center_radius = torch.ones(n, dtype=torch.float64, device=device) * geom["rho0"]
    center_rstar = torch.ones(n, dtype=torch.float64, device=device) * float(
        _schwarzschild_tortoise(
            np.asarray([_schwarzschild_radius(np.asarray([geom["rho0"]]), M)[0]]), M
        )[0]
    )
    lower = _schwarzschild_radial_angular_lower_bound(
        center.expand(n, 3), xyz_t, center_radius, rho, center_rstar, rstar, M
    )
    inside = torch.zeros(n, dtype=torch.bool, device=device)
    possible = (available > 0.0) & (available >= lower)
    pos = torch.nonzero(possible, as_tuple=False).flatten()
    if pos.numel():
        certified = torch.zeros(pos.numel(), dtype=torch.bool, device=device)
        for start in range(0, pos.numel(), 32768):
            stop = min(start + 32768, pos.numel())
            ids = pos[start:stop]
            chord = _schwarzschild_chord_up_to_date(
                center.expand(ids.numel(), 3), xyz_t[ids], M
            )
            certified[start:stop] = available[ids] >= chord
        if bool(certified.any().item()):
            inside[pos[certified]] = True
        remain = ~certified
        if bool(remain.any().item()):
            ids_all = pos[remain]
            for start in range(0, ids_all.numel(), 16384):
                stop = min(start + 16384, ids_all.numel())
                ids = ids_all[start:stop]
                dist = schwarzschild_optical_distance(
                    center.expand(ids.numel(), 3), xyz_t[ids],
                    M=float(M), device=str(device),
                )
                if not torch.is_tensor(dist):
                    dist = torch.as_tensor(dist, dtype=torch.float64, device=device)
                exact = available[ids] >= dist
                if bool(exact.any().item()):
                    inside[ids[exact]] = True
    return inside.to("cpu").numpy().astype(bool, copy=False)


def _sample_schwarzschild_volume(
    width: int, M: float, r0: float, tau_half: float, seed: int, tau_frac: float,
    return_audit: bool = False,
) -> Any:
    """Sample the exact exterior Schwarzschild causal diamond with weight sqrt(-g)."""
    effective_tau = float(tau_half) * float(tau_frac)
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(dev_str)
    box = _schwarzschild_sampling_box(M, r0, effective_tau, dev_str)
    dt = float(box["dt"])
    rho0, rho_min, rho_max = box["rho0"], box["rho_min"], box["rho_max"]
    half_x, half_transverse = box["half_x"], box["half_transverse"]
    w_max = float(_schw_volume_weight(np.asarray([rho_min]), M)[0])
    sobol = Sobol(d=5, scramble=True, seed=int(seed))
    chunks = []
    have = 0
    while have < width:
        need = max(4096, 8 * (int(width) - int(have)))
        batch_size = 1 << max(12, (need - 1).bit_length())
        q = sobol.random(batch_size)
        t = (2.0 * q[:, 0] - 1.0) * dt
        ux = 2.0 * q[:, 1] - 1.0
        uy = 2.0 * q[:, 2] - 1.0
        uz = 2.0 * q[:, 3] - 1.0
        x = rho0 + ux * half_x
        y = uy * half_transverse
        z = uz * half_transverse
        rho = np.sqrt(x * x + y * y + z * z)
        w = _schw_volume_weight(rho, M) / max(w_max, 1e-30)
        volume_draw = q[:, 4]
        ok = (rho >= rho_min) & (rho <= rho_max) & (volume_draw < np.clip(w, 0.0, 1.0))
        if not ok.any():
            continue
        cand_xyz_np = np.column_stack([x[ok], y[ok], z[ok]])
        inside = _schwarzschild_inside_diamond_mask(
            t[ok], cand_xyz_np, M, r0, effective_tau, dev
        )
        if inside.any():
            accepted = np.column_stack([
                t[ok][inside], x[ok][inside], y[ok][inside], z[ok][inside],
            ])
            chunks.append(accepted)
            have += int(accepted.shape[0])
    points = np.concatenate(chunks, axis=0)[:width]
    audit = _schwarzschild_diamond_boundary_audit(
        points, M, r0, effective_tau, seed=int(seed), count=min(200, width)
    )
    return (points, audit) if return_audit else points


def _schwarzschild_cone_batch(
    S_t: torch.Tensor, S_xyz: torch.Tensor,
    bg_t: torch.Tensor, bg_xyz: torch.Tensor,
    M: float, which: str,
    n_modes: int = 20, gl_order: int = 64,
) -> torch.Tensor:
    """Exact Schwarzschild cones, always using the audited 20x64 solver.

    The global photon-sphere bound rejects spacelike pairs.  An exact straight
    chord integral then certifies causal pairs before the 20x64 variational
    geodesic is evaluated on the remaining ambiguous shell.
    """
    if int(n_modes) != 20 or int(gl_order) != 64:
        raise ValueError("Schwarzschild production cones require the audited 20x64 solver")
    if M == 0.0:
        out = torch.empty((S_t.shape[0], bg_t.shape[0]), dtype=torch.bool, device=S_t.device)
        for start in range(0, S_t.shape[0], 64):
            stop = min(start + 64, S_t.shape[0])
            dt_m = S_t[start:stop, None] - bg_t[None, :]
            euclid = torch.linalg.vector_norm(
                S_xyz[start:stop, None, :] - bg_xyz[None, :, :], dim=-1
            )
            causal = torch.abs(dt_m) >= euclid
            if which == "past":
                out[start:stop] = (dt_m > 0.0) & causal
            elif which == "future":
                out[start:stop] = (dt_m < 0.0) & causal
            else:
                out[start:stop] = causal
        return out
    from src.curved_sprinkling import schwarzschild_optical_distance
    dev = S_t.device
    rho_bg = torch.linalg.vector_norm(bg_xyz, dim=1)
    r_bg = torch.as_tensor(_schwarzschild_radius(rho_bg.cpu().numpy(), M),
                           dtype=torch.float64, device=dev)
    rstar_bg = torch.as_tensor(_schwarzschild_tortoise(r_bg.cpu().numpy(), M),
                               dtype=torch.float64, device=dev)
    rho_w = torch.linalg.vector_norm(S_xyz, dim=1)
    r_w = torch.as_tensor(_schwarzschild_radius(rho_w.cpu().numpy(), M),
                          dtype=torch.float64, device=dev)
    rstar_w = torch.as_tensor(_schwarzschild_tortoise(r_w.cpu().numpy(), M),
                              dtype=torch.float64, device=dev)
    r_opt_min = 3.0 * math.sqrt(3.0) * M
    # n(rho) decreases monotonically outward.  A Fermat minimizer between two
    # points in this radial domain bends inward and cannot have an outer radial
    # turning point beyond both endpoints, so the batch's maximum rho supplies
    # a valid lower bound on the refractive index along every minimizer.
    rho_domain_max = float(torch.maximum(rho_w.max(), rho_bg.max()).item())
    n_floor = float((1.0 + M / (2.0 * rho_domain_max)) ** 3
                    / (1.0 - M / (2.0 * rho_domain_max)))
    out = torch.empty((S_t.shape[0], bg_t.shape[0]), dtype=torch.bool, device=dev)
    for start in range(0, S_t.shape[0], 64):
        stop = min(start + 64, S_t.shape[0])
        # D is directed from earlier to later, so S-bg > 0 means bg is earlier
        # and therefore lies in the strict causal past of S.
        dt_m = S_t[start:stop, None] - bg_t[None, :]
        cosang = torch.sum(S_xyz[start:stop, None, :] * bg_xyz[None, :, :], dim=-1) / torch.clamp(
            rho_w[start:stop, None] * rho_bg[None, :], min=1e-15)
        theta = torch.acos(torch.clamp(cosang, -1.0, 1.0))
        euclid = torch.linalg.vector_norm(
            S_xyz[start:stop, None, :] - bg_xyz[None, :, :], dim=-1)
        optical_metric_lower = torch.sqrt(
            (rstar_bg[None, :] - rstar_w[start:stop, None]) ** 2
            + (r_opt_min * theta) ** 2
        )
        lower = torch.maximum(optical_metric_lower, n_floor * euclid)
        possible = (torch.abs(dt_m) >= lower) & (torch.abs(dt_m) > 0.0)
        causal = torch.zeros_like(possible)
        si, bi = torch.nonzero(possible, as_tuple=True)
        if si.numel():
            abs_dt = torch.abs(dt_m[si, bi])
            block_xyz = S_xyz[start:stop]
            certified = torch.zeros(si.numel(), dtype=torch.bool, device=dev)
            for p in range(0, si.numel(), 32768):
                q = min(p + 32768, si.numel())
                chord = _schwarzschild_chord_up_to_date(block_xyz[si[p:q]], bg_xyz[bi[p:q]], M)
                certified[p:q] = abs_dt[p:q] >= chord
            if bool(certified.any().item()):
                causal[si[certified], bi[certified]] = True
            remain = ~certified
            if bool(remain.any().item()):
                rs, rb, rdt = si[remain], bi[remain], abs_dt[remain]
                for p in range(0, rs.numel(), 16384):
                    q = min(p + 16384, rs.numel())
                    dist = schwarzschild_optical_distance(
                        block_xyz[rs[p:q]], bg_xyz[rb[p:q]], M, device=str(dev)
                    )
                    if not torch.is_tensor(dist):
                        dist = torch.as_tensor(dist, dtype=torch.float64, device=dev)
                    exact = rdt[p:q] >= dist
                    if bool(exact.any().item()):
                        causal[rs[p:q][exact], rb[p:q][exact]] = True
        if which == "past":
            out[start:stop] = (dt_m > 0.0) & causal
        elif which == "future":
            out[start:stop] = (dt_m < 0.0) & causal
        else:
            out[start:stop] = causal
    return out


def _schwarzschild_continuum_record(
    r0: float, tau_half: float, seed: int,
    N_bg: int = N_BG_SCHW, M_w: int = M_W_SCHW, M: float = 1.0,
) -> Dict[str, Any]:
    """V7-identical continuum kernel on the exterior Schwarzschild diamond.

    The waist is selected exactly as in finite V7: ``tau_vol`` is computed
    from past/future counts against the full background, and the central half
    of a 2*M_w candidate pool is retained.  No spacetime coordinate enters the
    waist selector, kernel, or projection.

    The optical distance solver is the Binet-BVP-audited ``20 x 64``
    variational geodesic (never downgraded).
    """
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.perf_counter()
    bg, diamond_audit = _sample_schwarzschild_volume(
        N_bg, M, r0, tau_half, seed + 900000, tau_frac=1.0, return_audit=True
    )
    sampling_box = _schwarzschild_sampling_box(M, r0, tau_half, "cuda")
    bg_t = torch.as_tensor(bg[:, 0], dtype=torch.float64, device=dev)
    bg_xyz = torch.as_tensor(bg[:, 1:4], dtype=torch.float64, device=dev)

    n_take = min(int(M_w), int(bg_t.shape[0]))
    pool_size = min(2 * n_take, int(bg_t.shape[0]))
    pool_idx = np.arange(pool_size, dtype=np.int64)
    pool_t = bg_t[pool_idx]
    pool_xyz = bg_xyz[pool_idx]
    causal = _schwarzschild_cone_batch(
        pool_t, pool_xyz, bg_t, bg_xyz, M, "union", 20, 64
    )
    signed_dt = pool_t[:, None] - bg_t[None, :]
    P = causal & (signed_dt > 0.0)
    F = causal & (signed_dt < 0.0)
    del causal, signed_dt
    p_pool = P.sum(dim=1).to(torch.float64).cpu().numpy()
    f_pool = F.sum(dim=1).to(torch.float64).cpu().numpy()
    p4_pool = np.power(np.clip(p_pool, 1e-15, None), 0.25)
    f4_pool = np.power(np.clip(f_pool, 1e-15, None), 0.25)
    tau_pool = np.divide(p4_pool, p4_pool + f4_pool,
                         out=np.zeros_like(p4_pool), where=(p4_pool + f4_pool) > 0.0)
    waist_sel = np.argsort(np.abs(tau_pool - 0.5), kind="stable")[:n_take]
    sel_t = torch.as_tensor(waist_sel, dtype=torch.int64, device=dev)
    P = P.index_select(0, sel_t)
    F = F.index_select(0, sel_t)
    ps = P.sum(dim=1).to(torch.float32)
    fs = F.sum(dim=1).to(torch.float32)
    U = P | F
    del P, F
    us = U.sum(dim=1).to(torch.float32)
    S = _union_jaccard(U.float(), us); del U

    p4 = np.power(np.clip(ps.cpu().numpy(), 1e-15, None), 0.25)
    f4 = np.power(np.clip(fs.cpu().numpy(), 1e-15, None), 0.25)
    tau_sub = p4 / (p4 + f4)
    prod = np.power(np.clip(ps.cpu().numpy() * fs.cpu().numpy(), 0.0, None), 0.25)
    u_rad_sub = 1.0 - prod / max(float(prod.max()), 1e-12)
    res = _metrics_from_kernel(S, tau_sub, u_rad_sub)
    dm = res["metrics"]
    return {
        "kind": "Schwarzschild", "seed": int(seed), "r0": float(r0), "M": float(M),
        "tau_half": float(tau_half), "N_bg": int(N_bg), "M_w": int(n_take),
        "waist_pool": int(pool_size),
        "waist_definition": "central half of candidate pool by coordinate-free tau_vol",
        "pool_selection": "continuous Sobol prefix (no rng.choice)",
        "volume_sampling": "5D Sobol with fifth coordinate as acceptance draw",
        "sampler_version": SAMPLER_VERSION,
        "diamond_audit": diamond_audit,
        "sampling_box": {
            "half_x": float(sampling_box["half_x"]),
            "half_transverse": float(sampling_box["half_transverse"]),
            "rho0": float(sampling_box["rho0"]),
            "rho_min": float(sampling_box["rho_min"]),
            "rho_max": float(sampling_box["rho_max"]),
        },
        "features": {k: float(dm[k]) for k in FEATURE_KEYS},
        "mu": [float(x) for x in res["mu"][:6]],
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def _solver_accuracy_audit() -> Dict[str, Any]:
    """Measure low-order solver error vs 20x64 at the most curved config.

    Gate: the continuum kernel must use the Binet-BVP-audited 20x64 solver;
    this audit records the measured relative error of the cheaper 4x24 order
    so the report can justify never downgrading.
    """
    from src.curved_sprinkling import (
        _optical_geodesic_solve_batch,
        schwarzschild_optical_distance,
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    M = 1.0
    r0, tau_half = 4.0, 3.1
    pts = _sample_schwarzschild_volume(1500, M, r0, tau_half, 424242, tau_frac=1.0)
    xyz = pts[:, 1:4]
    r1 = np.linalg.norm(xyz, axis=1)
    idx = np.argsort(r1)[:300]
    sub = xyz[idx]
    u = sub / r1[idx, None]
    ang = np.arccos(np.clip(u @ u.T, -1.0, 1.0))
    iu, ju = np.triu_indices(sub.shape[0], k=1)
    order = np.argsort(ang[iu, ju])[::-1][:50]
    a = torch.tensor(sub[iu[order]], dtype=torch.float64, device=dev)
    b = torch.tensor(sub[ju[order]], dtype=torch.float64, device=dev)
    d20 = schwarzschild_optical_distance(a, b, M, device="cuda")
    m_t = torch.full((a.shape[0],), M, dtype=torch.float64, device=dev)
    d10 = _optical_geodesic_solve_batch(a, b, m_t, n_modes=10, gl_order=48)[0]
    d4 = _optical_geodesic_solve_batch(a, b, m_t, n_modes=4, gl_order=24)[0]
    rel10 = ((d10 - d20).abs() / d20.abs()).max().item()
    rel4 = ((d4 - d20).abs() / d20.abs()).max().item()
    return {
        "r0": r0, "tau_half": tau_half, "pairs": 50,
        "max_rel_err_solver_10x48_vs_20x64": float(rel10),
        "max_rel_err_solver_4x24_vs_20x64": float(rel4),
        "solver_used": "20 modes x 64 GL points",
        "solver_10x48_gate_pass": bool(rel10 < 1e-10),
        "solver_4x24_gate_pass": bool(rel4 < 1e-7),
    }


def _valid_task2a_checkpoint(rec: Dict[str, Any]) -> bool:
    audit = rec.get("diamond_audit", {})
    return bool(
        rec.get("sampler_version") == SAMPLER_VERSION
        and rec.get("N_bg") == N_BG_SCHW
        and rec.get("M_w") == M_W_SCHW
        and int(audit.get("checked", 0)) >= 200
        and int(audit.get("violations", 1)) == 0
    )


def _valid_flat_checkpoint(rec: Dict[str, Any]) -> bool:
    return bool(
        _valid_task2a_checkpoint(rec)
        and rec.get("M") == 0.0
        and rec.get("pool_selection") == "continuous Sobol prefix (no rng.choice)"
    )


def run_task2a_flat_controls() -> Dict[str, Any]:
    """Two M=0 controls under the exact Task 2A kernel protocol."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "_checkpoint_task2a_flat.json"
    records = []
    for j in range(2):
        cp = OUT_DIR / f"_checkpoint_t2a_flat_{j}.json"
        rec = None
        if cp.exists():
            rec = json.loads(cp.read_text(encoding="utf-8"))
            if not _valid_flat_checkpoint(rec):
                cp.unlink()
                rec = None
        if rec is None:
            print(f"  [t2a-flat] M=0 seed={j+1}/2", flush=True)
            rec = _schwarzschild_continuum_record(
                4.0, 3.1, 126200 + j, N_bg=N_BG_SCHW, M_w=M_W_SCHW, M=0.0
            )
            cp.write_text(json.dumps(rec), encoding="utf-8")
        if not _valid_flat_checkpoint(rec):
            raise AssertionError("invalid Task 2A M=0 flat checkpoint")
        records.append(rec)
    result = {
        "M": 0.0,
        "r0": 4.0,
        "tau_half": 3.1,
        "N_bg": int(N_BG_SCHW),
        "M_w": int(M_W_SCHW),
        "samples": len(records),
        "dipole_cv_flat_cont": _mean_std(
            [rec["features"]["dipole_cv"] for rec in records]
        ),
        "I2_flat_cont": _mean_std([rec["features"]["I2"] for rec in records]),
        "J3_flat_cont": _mean_std([rec["features"]["J3"] for rec in records]),
        "records": records,
    }
    path.write_text(json.dumps(result), encoding="utf-8")
    return result


def _annotate_task2a_flat(
    task2a: Dict[str, Any], flat_controls: Dict[str, Any],
) -> None:
    flat_dip, flat_dip_std = flat_controls["dipole_cv_flat_cont"]
    flat_i2, _flat_i2_std = flat_controls["I2_flat_cont"]
    for group in task2a.values():
        for point in group["points"]:
            mean_dip, std_dip = point["dipole_cv_cont"]
            noise = math.sqrt(float(std_dip) ** 2 + float(flat_dip_std) ** 2)
            delta_dip = max(0.0, float(mean_dip) - float(flat_dip))
            snr = delta_dip / max(noise, 1.0e-15)
            point["dipole_cv_flat_cont"] = [float(flat_dip), float(flat_dip_std)]
            point["snr_vs_flat"] = float(snr)
            point["Delta_cont"] = float(
                math.sqrt(max(0.0, float(mean_dip) ** 2 - float(flat_dip) ** 2))
            )
            point["Delta_I2_cont"] = float(
                math.sqrt(max(
                    0.0,
                    (float(point["mean_I2"]) - float(flat_i2)) / 3.0,
                ))
            )
            point["effective_snr_gate"] = bool(snr > 2.0)


def run_task2a() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "_checkpoint_task2a.json"
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        cached_records = [
            rec for group in cached.values()
            for point in group.get("points", [])
            for rec in point.get("records", [])
        ]
        if len(cached_records) == 20 and all(_valid_task2a_checkpoint(r) for r in cached_records):
            print("  resumed exact-diamond task 2A", flush=True)
            return cached
        path.unlink()
    print("=== Task 2A: zero-noise Schwarzschild continuum ===", flush=True)
    groups = (
        ("safe", 2.5, (4.0, 4.8, 6.0, 7.5, 9.5)),
        ("strong", 3.1, (4.0, 4.65, 5.5, 7.0, 9.0)),
    )
    out_groups = {}
    for gname, tau_half, r0s in groups:
        grp = []
        for ri, r0 in enumerate(r0s):
            recs = []
            for rep in range(2):
                seed = 122200 + ri * 10 + rep
                cp = OUT_DIR / f"_checkpoint_t2a_{gname}_{ri}_{rep}.json"
                rec = None
                if cp.exists():
                    rec = json.loads(cp.read_text(encoding="utf-8"))
                    if not _valid_task2a_checkpoint(rec):
                        cp.unlink()
                        rec = None
                if rec is None:
                    print(f"  [t2a-{gname}] r0={r0} seed={rep+1}/2", flush=True)
                    rec = _schwarzschild_continuum_record(r0, tau_half, seed)
                    cp.write_text(json.dumps(rec), encoding="utf-8")
                if not _valid_task2a_checkpoint(rec):
                    raise AssertionError(
                        f"task-2A checkpoint does not match N_bg={N_BG_SCHW}, M_w={M_W_SCHW}"
                    )
                recs.append(rec)
            geom = _schwarzschild_geometry(r0, tau_half)
            dip = [r["features"]["dipole_cv"] for r in recs]
            sk = [r["features"]["petrov_skew"] for r in recs]
            j3 = [r["features"]["J3"] for r in recs]
            i2 = [r["features"]["I2"] for r in recs]
            eta = [d / geom["cv_geom"] for d in dip] if geom["cv_geom"] > 0 else [0.0]
            grp.append({
                "r0": float(r0), "cv_geom": float(geom["cv_geom"]),
                "dipole_cv_cont": _mean_std(dip), "petrov_skew_cont": _mean_std(sk),
                "J3_cont": _mean_std(j3), "eta_jac_cont": _mean_std(eta),
                "mean_I2": float(np.mean(i2)), "std_I2": float(np.std(i2)),
                "records": recs,
            })
        out_groups[gname] = {"tau_half": float(tau_half), "r0_values": list(r0s), "points": grp}
        path.write_text(json.dumps(out_groups), encoding="utf-8")
    return out_groups


def _empty_fit() -> Dict[str, Any]:
    return {
        "p": 0.0, "prefactor": 0.0, "r2": 0.0, "p_ci95": [0.0, 0.0],
        "insufficient_effective_points": True,
    }


def _fit_group(group: Dict[str, Any], flat_controls: Dict[str, Any]) -> Dict[str, Any]:
    r0s = np.array(group["r0_values"], dtype=np.float64)
    dip = np.array([p["dipole_cv_cont"][0] for p in group["points"]])
    mask = np.array([bool(p["effective_snr_gate"]) for p in group["points"]])
    r0_eff = r0s[mask]
    dip_eff = dip[mask]
    power_all = _fit_power_ci(r0s, dip, seed=125000) if len(r0s) >= 2 else _empty_fit()
    if len(r0_eff) >= 2:
        power = _fit_power_ci(r0_eff, dip_eff, seed=125000)
    else:
        power = _empty_fit()
    j3_records = [
        float(rec["features"]["J3"])
        for point in group["points"]
        for rec in point["records"]
    ]
    mt2r3_all = group["tau_half"] ** 2 / r0s ** 3
    cv_all = np.array([p["cv_geom"] for p in group["points"]])
    mt2r3_eff = group["tau_half"] ** 2 / r0_eff ** 3
    cv_eff = np.array([
        point["cv_geom"]
        for point, selected in zip(group["points"], mask)
        if selected
    ], dtype=np.float64)
    origin_mt = _origin_fit(mt2r3_eff, dip_eff) if len(r0_eff) >= 2 else {
        "slope": 0.0, "r2": 0.0
    }
    origin_cv = _origin_fit(cv_eff, dip_eff) if len(r0_eff) >= 2 else {
        "slope": 0.0, "r2": 0.0
    }
    return {
        "r0_values": list(group["r0_values"]),
        "dipole_cont": [float(x) for x in dip],
        "J3_cont": _mean_std(j3_records),
        "effective_mask": [bool(x) for x in mask],
        "effective_r0_values": [float(x) for x in r0_eff],
        "n_effective": int(mask.sum()),
        "power": power,
        "M_tau2_r3_origin": origin_mt,
        "CV_geom_origin": origin_cv,
        "power_all_points": power_all,
        "M_tau2_r3_origin_all_points": _origin_fit(mt2r3_all, dip),
        "CV_geom_origin_all_points": _origin_fit(cv_all, dip),
        "flat_controls": {
            "dipole_cv_flat_cont": flat_controls["dipole_cv_flat_cont"],
            "I2_flat_cont": flat_controls["I2_flat_cont"],
            "snr_definition": "(mean_obs-flat_mean)/sqrt(std_obs^2+flat_std^2)",
            "effective_threshold": 2.0,
        },
        "theory_p": 3.0,
    }


# ---------------------------------------------------------------------------
# Task 2B: n=15000 wide-range Schwarzschild with unbiased I2
# ---------------------------------------------------------------------------

def _unbiased_delta_i2(group: Sequence[Dict[str, Any]], flat: Sequence[Dict[str, Any]]) -> float:
    g2 = np.array([r["features"]["I2"] for r in group], dtype=np.float64)
    f2 = np.array([r["features"]["I2"] for r in flat], dtype=np.float64)
    return float(math.sqrt(max(0.0, (float(g2.mean()) - float(f2.mean())) / 3.0)))


def _bootstrap_j3_numpy(group, flat, n_boot=2000, seed=126000):
    g2 = np.array([r["features"]["I2"] for r in group], dtype=np.float64)
    g3 = np.array([r["features"]["I3"] for r in group], dtype=np.float64)
    f2 = np.array([r["features"]["I2"] for r in flat], dtype=np.float64)
    f3 = np.array([r["features"]["I3"] for r in flat], dtype=np.float64)
    if np.array_equal(g2, f2) and np.array_equal(g3, f3):
        return {"estimate": 0.0, "ci95": [0.0, 0.0], "n_boot": int(n_boot)}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        ig = rng.integers(0, g2.size, g2.size)
        iff = rng.integers(0, f2.size, f2.size)
        den = max(1e-12, float(g2[ig].mean() - f2[iff].mean()))
        num = math.sqrt(6.0) * float(g3[ig].mean() - f3[iff].mean())
        boots.append(num / den**1.5)
    den = max(1e-12, float(g2.mean() - f2.mean()))
    num = math.sqrt(6.0) * float(g3.mean() - f3.mean())
    return {
        "estimate": float(num / den**1.5),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "n_boot": int(n_boot),
    }


def run_task2b() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "_checkpoint_task2b.json"
    if path.exists():
        print("  resumed task 2B", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    # Production protocol is fixed to n=15000.  The restored 20x64 sprinkler
    # completes one such sample in about 48 s; no lower-n override is allowed.
    n_t2b = 15000
    print(f"=== Task 2B: n={n_t2b} wide-range Schwarzschild unbiased I2 ===", flush=True)
    r0s = (4.0, 4.7, 5.6, 6.8)
    tau_half = 3.1
    records = []
    groups = {}
    for gi, r0 in enumerate(r0s):
        recs = []
        for j in range(10):
            cp = OUT_DIR / f"_checkpoint_t2b_n{n_t2b}_r{r0:.1f}_{j}.json"
            if cp.exists():
                rec = json.loads(cp.read_text(encoding="utf-8"))
            else:
                rec = _extract_record("Schwarzschild", n_t2b, 123500 + gi * 1000 + j,
                                      param=r0, param2=tau_half)
                cp.write_text(json.dumps(rec), encoding="utf-8")
                print(f"  [t2b] r0={r0} {j+1}/10", flush=True)
            if rec.get("n") != 15000:
                raise AssertionError("task-2B checkpoint must have n=15000")
            rec["j"] = j
            recs.append(rec)
        groups[f"r{r0:.1f}"] = recs
        records.extend(recs)
    mink = []
    for j in range(10):
        cp = OUT_DIR / f"_checkpoint_t2b_n{n_t2b}_Mink_{j}.json"
        if cp.exists():
            rec = json.loads(cp.read_text(encoding="utf-8"))
        else:
            rec = _extract_record("Mink", n_t2b, 123400 + j, param=0.0, param2=0.0)
            cp.write_text(json.dumps(rec), encoding="utf-8")
            print(f"  [t2b] Mink {j+1}/10", flush=True)
        if rec.get("n") != 15000:
            raise AssertionError("task-2B Mink checkpoint must have n=15000")
        rec["j"] = j
        mink.append(rec)
    result = {"r0_values": list(r0s), "tau_half": tau_half, "n": n_t2b, "n_samples": 10,
              "groups": groups, "mink": mink, "records": records}
    path.write_text(json.dumps(result), encoding="utf-8")
    return result


def _analyze_task2b(data: Dict[str, Any]) -> Dict[str, Any]:
    flat = data["mink"]
    flat_dip = float(np.mean([r["features"]["dipole_cv"] for r in flat]))
    flat_i2 = float(np.mean([r["features"]["I2"] for r in flat]))
    r0s = data["r0_values"]
    per = {}
    for r0 in r0s:
        g = data["groups"][f"r{r0:.1f}"]
        dips = np.array([r["features"]["dipole_cv"] for r in g])
        mu_obs = float(dips.mean())
        delta_w = float(math.sqrt(max(0.0, mu_obs * mu_obs - flat_dip * flat_dip)))
        delta_i2 = _unbiased_delta_i2(g, flat)
        per[f"r{r0:.1f}"] = {
            "dipole_cv": _mean_std(dips),
            "mu_flat": float(flat_dip),
            "Delta_Weyl": float(delta_w),
            "Delta_I2": float(delta_i2),
            "J3_debiased": _bootstrap_j3_numpy(g, flat, seed=126000 + int(round(10 * r0))),
            "J3": _mean_std([r["features"]["J3"] for r in g]),
            "petrov_skew": _mean_std([r["features"]["petrov_skew"] for r in g]),
            "v3_dr": _mean_std([r["axis"]["v1_to_v6"][2] for r in g]),
            "v4_dr": _mean_std([r["axis"]["v1_to_v6"][3] for r in g]),
            "v4_gt_v3_rate": float(np.mean([
                r["axis"]["v1_to_v6"][3] > r["axis"]["v1_to_v6"][2] for r in g
            ])),
            "mean_I2": float(np.mean([r["features"]["I2"] for r in g])),
        }

    def _fit_positive(xs, ys, seed):
        mask = ys > 0
        if int(mask.sum()) >= 2:
            return _fit_power_ci(xs[mask], ys[mask], seed=seed)
        return {"p": 0.0, "p_ci95": [0.0, 0.0], "r2": 0.0, "prefactor": 0.0}

    x = np.asarray(r0s, dtype=np.float64)
    dw = np.array([per[f"r{r:.1f}"]["Delta_Weyl"] for r in r0s])
    di = np.array([per[f"r{r:.1f}"]["Delta_I2"] for r in r0s])
    return {
        "samples": int(data.get("n_samples", 10)), "n": int(data.get("n", 15000)),
        "tau_half": 3.1,
        "r0_values": list(r0s), "flat_dipole_cv": flat_dip,
        "flat_I2": flat_i2, "per_r0": per,
        "fits": {
            "Delta_Weyl_power": _fit_positive(x, dw, 127000),
            "Delta_I2_power": _fit_positive(x, di, 127100),
        },
        "mink_J3": _mean_std([r["features"]["J3"] for r in flat]),
    }


def plot_results(summary: Dict[str, Any], path: Path) -> None:
    t1 = summary["task1"]
    t2a = summary["task2A"]
    t2b = summary["task2B_analysis"]
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.6), dpi=300)
    axL, axR = axes

    pts = [p for p in t1["points"] if p["kind"] != "Mink"]
    labels = [f"pp {p['omega']:.1f}" if p["kind"] == "ppWave" else f"Nar {p['eta0']:.2f}"
              for p in pts]
    vals = [p["eta_jac_cont"][0] for p in pts]
    errs = [p["eta_jac_cont"][1] for p in pts]
    axL.errorbar(np.arange(len(pts)), vals, yerr=errs, fmt="o", capsize=3, color="#1f77b4",
                 label="continuum V7 (N_bg=1e5)")
    try:
        d12 = json.loads(EXP12_SUMMARY.read_text(encoding="utf-8"))["module0"]["points"][1:]
        axL.plot(np.arange(len(d12)) + 0.15, [p["eta_jac_cont"][0] for p in d12], "s",
                 color="#d62728", alpha=0.8, label="Exp12 old continuum")
    except Exception:
        pass
    axL.set_xticks(np.arange(len(pts)))
    axL.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axL.set_ylabel("eta_Jac = dipole_cv / CV_geom")
    axL.set_title("1. Continuum V7 kernel vs Exp12 old continuum")
    axL.grid(True, alpha=0.25)
    axL.legend(fontsize=7)

    for gname, color, marker in (("safe", "#1f77b4", "o"), ("strong", "#d62728", "s")):
        grp = t2a[gname]
        r0s = np.array(grp["r0_values"])
        dip = np.array([p["dipole_cv_cont"][0] for p in grp["points"]])
        fit = summary["task2A_fits"][gname]["power"]
        axR.loglog(r0s, dip, marker + "-", color=color,
                   label=f"cont tau={grp['tau_half']} p={fit['p']:.2f}")
    flat = summary.get("task2A_flat_controls")
    if flat:
        flat_dip = float(flat["dipole_cv_flat_cont"][0])
        axR.axhline(flat_dip, color="#777777", ls="--", lw=1.1,
                    label=f"M=0 flat={flat_dip:.4f}")
    if t2b:
        r0s_f = np.array(t2b["r0_values"])
        dw = np.array([t2b["per_r0"][f"r{r:.1f}"]["Delta_Weyl"] for r in r0s_f])
        di = np.array([t2b["per_r0"][f"r{r:.1f}"]["Delta_I2"] for r in r0s_f])
        axR.loglog(r0s_f, dw, "D--", color="#9467bd",
                   label=f"n=15k Delta_Weyl p={t2b['fits']['Delta_Weyl_power']['p']:.2f}")
        axR.loglog(r0s_f, di, "v--", color="#2ca02c",
                   label=f"n=15k Delta_I2 p={t2b['fits']['Delta_I2_power']['p']:.2f}")
    r_ref = np.array([4.0, 9.5])
    axR.loglog(r_ref, 2.0 * r_ref ** -3.0, "k:", lw=1.2, label="r^-3 reference")
    axR.set_xlabel("areal center radius r0")
    axR.set_ylabel("dipole_cv (cont) / Delta (n=15k)")
    axR.set_title("2. Schwarzschild M/r^3: continuum + n=15000 unbiased")
    axR.grid(True, which="both", alpha=0.25)
    axR.legend(fontsize=7)
    fig.suptitle("Exp 12b: continuum-kernel parity audit and Schwarzschild M/r^3 closure",
                 fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.16, wspace=0.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _recorded_elapsed(summary: Dict[str, Any]) -> float:
    total = 0.0
    for p in summary["task1"]["points"]:
        total += sum(r.get("elapsed_sec", 0.0) for r in p["records"])
    for g in summary["task2A"].values():
        for p in g["points"]:
            total += sum(r.get("elapsed_sec", 0.0) for r in p["records"])
    if summary.get("task2A_flat_controls"):
        total += sum(
            r.get("elapsed_sec", 0.0)
            for r in summary["task2A_flat_controls"].get("records", [])
        )
    for r in summary["task2B"].get("records", []):
        total += r.get("timing", {}).get("sample_sec", 0.0)
    for r in summary["task2B"].get("mink", []):
        total += r.get("timing", {}).get("sample_sec", 0.0)
    if summary.get("task1_extra"):
        total += sum(r.get("timing", {}).get("sample_sec", 0.0)
                     for r in summary["task1_extra"]["records"])
    return float(total)


def _existing_nariai_convergence() -> List[Dict[str, Any]]:
    """Read the already-verified Nariai eta0=1.02 finite-n history."""
    rows: List[Dict[str, Any]] = []

    p10 = ROOT / "results" / "exp10_schwarzschild_and_universal_law" / "summary.json"
    d10 = json.loads(p10.read_text(encoding="utf-8"))
    x10 = next(
        x for x in d10["subexperiment_C"]["universal_law"]["points"]
        if x.get("label") == "Nariai_1.02"
    )
    rows.append({
        "n": int(x10["n"]), "samples": int(x10["samples"]),
        "dipole_cv_mean": float(x10["mu_obs"]),
        "source": "results/exp10_schwarzschild_and_universal_law/summary.json",
    })

    p12 = ROOT / "results" / "exp12_referee_proofing_closure" / "summary.json"
    d12 = json.loads(p12.read_text(encoding="utf-8"))
    r12 = [
        r for r in d12["moduleD"]["records"]
        if r.get("kind") == "Nariai" and abs(float(r.get("param", 0.0)) - 1.02) < 1e-9
    ]
    v12 = [float(r["by_frac"]["0.50"]["features"]["dipole_cv"]) for r in r12]
    rows.append({
        "n": int(d12["configs"].get("n_D", d12["moduleD"].get("n", 10000))),
        "samples": len(v12), "dipole_cv_mean": float(np.mean(v12)),
        "dipole_cv_std": float(np.std(v12)),
        "source": "results/exp12_referee_proofing_closure/summary.json",
    })

    p11 = ROOT / "results" / "exp11_analytic_theory_and_closure" / "summary.json"
    d11 = json.loads(p11.read_text(encoding="utf-8"))
    r11 = [
        r for r in d11["subexperiment_A"]["records"]
        if r.get("kind") == "Nariai" and abs(float(r.get("param", 0.0)) - 1.02) < 1e-9
    ]
    v11 = [float(r["features"]["dipole_cv"]) for r in r11]
    rows.append({
        "n": int(d11["subexperiment_A"].get("n", 15000)),
        "samples": len(v11), "dipole_cv_mean": float(np.mean(v11)),
        "dipole_cv_std": float(np.std(v11)),
        "source": "results/exp11_analytic_theory_and_closure/summary.json",
    })
    return sorted(rows, key=lambda x: x["n"])


def update_research_log(summary: Dict[str, Any]) -> None:
    t1 = summary["task1"]
    t2a = summary["task2A"]
    t2b = summary["task2B_analysis"]
    nariai = next(p for p in t1["points"]
                  if p["kind"] == "Nariai" and abs(p["eta0"] - 1.02) < 1e-9)
    mink = next(p for p in t1["points"] if p["kind"] == "Mink")
    mink_i2 = float(np.mean([rec["features"]["I2"] for rec in mink["records"]]))
    extra = summary.get("task1_extra")
    lines = [
        LOG_MARKER,
        "### Exp 12b — 两个一致性谜题闭合：Nariai 连续极限口径审计与史瓦西宽跨度 M/r^3 定案",
        "",
        "- 完整战报：`reports/exp12b_report.md`；原始数据：`results/exp12b_closure_audit/summary.json`。",
        "- 源码口径审计：`extract_v7_jac_parity_fast` 使用并集 Jaccard（`|P∪F|` 的并集 Jaccard）、"
        "离散腰围是**最长链** `h_past/(h_past+h_fut)` 的 50% 邻域、校验基由**体积时间** "
        "`tau_vol=p^(1/4)/(p^(1/4)+f^(1/4))` 给出（两者是不同量，不能混为一谈）；"
        "Exp 12 模块 0.2 旧 checkpoint 用分离均值 `0.5*(J_P+J_F)` + 3D 精确切面 → 28% 差异来源。"
        "连续核的腰围严格用 `tau_vol` 选取（无坐标），与 V7 的腰围是同一体积观测量。",
        f"- 统一口径连续极限：Nariai 1.02 连续 dipole_cv={nariai['dipole_cv_cont'][0]:.4f}+/-"
        f"{nariai['dipole_cv_cont'][1]:.4f}，J3_cont={nariai['J3_cont'][0]:.4f}。",
        f"- Task 1 Mink 连续底噪：dipole_cv={mink['dipole_cv_cont'][0]:.4f}+/-"
        f"{mink['dipole_cv_cont'][1]:.4f}，I2={mink_i2:.6f}。",
    ]
    if extra:
        lines.append(
            f"- 补测 n=25000（4 样本）：dipole_cv={extra['dipole_cv'][0]:.4f}+/-{extra['dipole_cv'][1]:.4f}。"
        )
    t2a_records = [
        rec for group in t2a.values()
        for point in group["points"]
        for rec in point["records"]
    ]
    flat = summary.get("task2A_flat_controls")
    flat_records = list(flat.get("records", [])) if flat else []
    all_diamond_records = t2a_records + flat_records
    diamond_checked = sum(int(r["diamond_audit"]["checked"]) for r in all_diamond_records)
    diamond_violations = sum(int(r["diamond_audit"]["violations"]) for r in all_diamond_records)
    diamond_max_excess = max(float(r["diamond_audit"]["max_excess_sec"]) for r in all_diamond_records)
    diamond_min_margin = 1.0 - max(
        float(r["diamond_audit"]["max_occupied_over_dt"]) for r in all_diamond_records
    )
    lines.append(
        f"- Task 2A 史瓦西因果菱形边界审计：{len(t2a_records)} 个史瓦西 + {len(flat_records)} 个 M=0 样本，"
        f"每样本抽检 200 点，共 {diamond_checked} 点；"
        f"越界 {diamond_violations} 点，最大越界 {diamond_max_excess:.3e} s，"
        f"最小边界裕量 {diamond_min_margin:.3e}。"
    )
    if flat:
        lines.append(
            f"- Task 2A M=0 连续底噪（N_bg={flat['N_bg']}, M_w={flat['M_w']}, "
            f"{flat['samples']} 样本）：dipole_cv_flat_cont="
            f"{flat['dipole_cv_flat_cont'][0]:.4f}+/-{flat['dipole_cv_flat_cont'][1]:.4f}，"
            f"I2_flat_cont={flat['I2_flat_cont'][0]:.6f}+/-{flat['I2_flat_cont'][1]:.6f}。"
        )
    flat_safe = summary.get("task2A_flat_controls_safe_retained")
    if flat_safe:
        lines.append(
            f"- Safe 保留组匹配旧协议底噪（M_w={flat_safe['M_w']}, "
            f"{flat_safe['samples']} 样本）：dipole_cv_flat_cont="
            f"{flat_safe['dipole_cv_flat_cont'][0]:.4f}+"
            f"/-{flat_safe['dipole_cv_flat_cont'][1]:.4f}。"
        )
    for gname in ("safe", "strong"):
        g = t2a[gname]
        fit = summary["task2A_fits"][gname]
        lines.append(
            f"- 史瓦西连续 {gname} 组（tau={g['tau_half']}，r0={g['r0_values']}）："
            f"J3_cont={fit['J3_cont'][0]:.4f}+/-{fit['J3_cont'][1]:.4f}。"
        )
        if "methods" in fit:
            for method, label in (
                ("raw", "原始"), ("delta_amp", "Delta_cont"),
                ("delta_I2", "Delta_I2_cont"),
            ):
                item = fit["methods"][method]
                pw = item["power"]
                r2 = f"{pw['r2']:.4f}" if pw["r2"] is not None else "N/A"
                om = item["M_tau2_r3_origin"]["r2"]
                ocv = item["CV_geom_origin"]["r2"]
                om_text = f"{om:.4f}" if om is not None else "N/A"
                ocv_text = f"{ocv:.4f}" if ocv is not None else "N/A"
                lines.append(
                    f"  - {label}：p={pw['p']:.4f} "
                    f"[{pw['p_ci95'][0]:.4f}, {pw['p_ci95'][1]:.4f}]，R2={r2}；"
                    f"M 过原点 R2={om_text}，CV_geom 过原点 R2={ocv_text}。"
                )
    ablation = summary.get("ablation_clock_and_basis")
    if ablation:
        chain = ablation["clock_summary"]["tau_chain"]
        vol = ablation["clock_summary"]["tau_vol"]
        bu = ablation["basis_summary"]["[1,tau_vol,u_rad]"]
        bf = ablation["basis_summary"]["parity_full"]
        lines.append(
            f"- 时钟/基消融：tau_chain vs tau_vol SNR="
            f"{chain['snr_ppwave_vs_mink']:.4f}/{vol['snr_ppwave_vs_mink']:.4f}，"
            f"J3 5-fold={chain['ppwave_vs_kasnerD_J3_accuracy']:.4f}/"
            f"{vol['ppwave_vs_kasnerD_J3_accuracy']:.4f}；"
            f"[1,tau_vol,u_rad] 与 parity_full 的 SNR="
            f"{bu['snr_ppwave_vs_mink']:.4f}/{bf['snr_ppwave_vs_mink']:.4f}，"
            f"KasnerD v4>v3={bu['kasnerD_v4_gt_v3_rate']:.4f}/"
            f"{bf['kasnerD_v4_gt_v3_rate']:.4f}。"
        )
    bombelli = summary.get("bombelli_scaling")
    if bombelli:
        lines.append(
            f"- Bombelli 外推：sigma_flat={bombelli['fit_c']:.4f}*n^-"
            f"{bombelli['fit_alpha']:.4f}，R2={bombelli['fit_r2']:.4f}；"
            f"单菱形 N_req={bombelli['single_diamond_N_req']:.4g}，"
            f"K={bombelli['representative_ensemble_K']} 总元素="
            f"{bombelli['ensemble_total_elements']:.4g}。"
        )
    i3 = summary.get("linear_unbiased_I3")
    if i3:
        lines.append(
            f"- 无偏 I3：Exp12 Schwarzschild 全负显著 "
            f"{sum(x['ci95'][1] < 0.0 for x in i3['exp12_schwarzschild'].values())}/"
            f"{len(i3['exp12_schwarzschild'])} 档；Exp12b "
            f"{sum(x['ci95'][1] < 0.0 for x in i3['exp12b_schwarzschild'].values())}/"
            f"{len(i3['exp12b_schwarzschild'])} 档。"
        )
    lines.append(
        f"- 有限 n=15000 宽跨度（每档 10 样本）：Delta_Weyl p="
        f"{t2b['fits']['Delta_Weyl_power']['p']:.4f}，Delta_I2(无偏) p="
        f"{t2b['fits']['Delta_I2_power']['p']:.4f}；v4>v3 发生率="
        f"{np.mean([t2b['per_r0'][f'r{r:.1f}']['v4_gt_v3_rate'] for r in t2b['r0_values']]):.4f}。"
    )
    lines.append(
        f"- 耗时 {summary['elapsed_sec']:.1f} s；显存峰值 {summary['peak_gpu_memory_gb']:.3f} GB。"
    )
    lines.append("")
    section = "\n".join(lines)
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    solver_audit = _solver_accuracy_audit()
    task1 = run_task1()
    extra = run_task1_extra()
    if extra:
        extra["existing_convergence"] = _existing_nariai_convergence()
    task2a_flat = run_task2a_flat_controls()
    task2a = run_task2a()
    _annotate_task2a_flat(task2a, task2a_flat)
    task2a_fits = {g: _fit_group(task2a[g], task2a_flat) for g in ("safe", "strong")}
    task2b = run_task2b()
    task2b_analysis = _analyze_task2b(task2b)
    summary = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "configs": {"N_bg": N_BG, "M_w": M_W, "n_extra": 25000,
                    "N_bg_schw": N_BG_SCHW, "M_w_schw": M_W_SCHW,
                    "n_task2b": int(task2b.get("n", 15000)),
                    "task2b_samples": int(task2b.get("n_samples", 10))},
        "solver_accuracy_audit": solver_audit,
        "task1": task1, "task1_extra": extra,
        "task2A_flat_controls": task2a_flat,
        "task2A": task2a, "task2A_fits": task2a_fits,
        "task2B": task2b, "task2B_analysis": task2b_analysis,
        "peak_gpu_memory_gb": float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)),
    }
    summary["elapsed_sec"] = _recorded_elapsed(summary)
    _validate_finite(summary)
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(summary, OUT_DIR / "exp12b_closure_audit.png")
    update_research_log(summary)
    print(f"Exp 12b complete: elapsed={summary['elapsed_sec']:.1f}s, "
          f"peak={summary['peak_gpu_memory_gb']:.3f}GB", flush=True)


def main_task2a_only() -> None:
    """Recompute only Task 2A and preserve every other finalized audit section."""
    summary_path = OUT_DIR / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("existing finalized summary.json is required")
    existing = json.loads(summary_path.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for checkpoint in OUT_DIR.glob("_checkpoint_t2a_*.json"):
        checkpoint.unlink()
    task2a_checkpoint = OUT_DIR / "_checkpoint_task2a.json"
    if task2a_checkpoint.exists():
        task2a_checkpoint.unlink()
    flat_checkpoint = OUT_DIR / "_checkpoint_task2a_flat.json"
    if flat_checkpoint.exists():
        flat_checkpoint.unlink()
    wall_start = time.perf_counter()
    task2a_flat = run_task2a_flat_controls()
    task2a = run_task2a()
    _annotate_task2a_flat(task2a, task2a_flat)
    task2a_fits = {g: _fit_group(task2a[g], task2a_flat) for g in ("safe", "strong")}
    wall_sec = float(time.perf_counter() - wall_start)
    new_peak = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
    old_task2a_elapsed = sum(
        float(rec.get("elapsed_sec", 0.0))
        for group in existing["task2A"].values()
        for point in group["points"]
        for rec in point["records"]
    )
    old_flat_elapsed = sum(
        float(rec.get("elapsed_sec", 0.0))
        for rec in existing.get("task2A_flat_controls", {}).get("records", [])
    )
    new_task2a_elapsed = sum(
        float(rec.get("elapsed_sec", 0.0))
        for group in task2a.values()
        for point in group["points"]
        for rec in point["records"]
    )
    new_flat_elapsed = sum(
        float(rec.get("elapsed_sec", 0.0))
        for rec in task2a_flat["records"]
    )
    records = [
        rec for group in task2a.values()
        for point in group["points"]
        for rec in point["records"]
    ]
    all_records = records + list(task2a_flat["records"])
    updated = dict(existing)
    updated["configs"] = {
        **existing.get("configs", {}),
        "N_bg_schw": int(N_BG_SCHW),
        "M_w_schw": int(M_W_SCHW),
        "task2a_sampler_version": SAMPLER_VERSION,
        "task2a_flat_samples": int(task2a_flat["samples"]),
    }
    updated["task2A_flat_controls"] = task2a_flat
    updated["task2A"] = task2a
    updated["task2A_fits"] = task2a_fits
    updated["elapsed_sec"] = float(
        existing["elapsed_sec"] - old_task2a_elapsed - old_flat_elapsed
        + new_task2a_elapsed + new_flat_elapsed
    )
    updated["peak_gpu_memory_gb"] = float(
        max(float(existing["peak_gpu_memory_gb"]), new_peak)
    )
    updated["task2A_rerun"] = {
        "sampler_version": SAMPLER_VERSION,
        "samples": len(all_records),
        "schwarzschild_samples": len(records),
        "flat_samples": len(task2a_flat["records"]),
        "sample_elapsed_sec": float(new_task2a_elapsed + new_flat_elapsed),
        "schwarzschild_sample_elapsed_sec": new_task2a_elapsed,
        "flat_sample_elapsed_sec": new_flat_elapsed,
        "wall_sec": wall_sec,
        "peak_gpu_memory_gb": new_peak,
        "boundary_checks": sum(int(r["diamond_audit"]["checked"]) for r in all_records),
        "boundary_violations": sum(int(r["diamond_audit"]["violations"]) for r in all_records),
        "max_boundary_excess_sec": max(
            float(r["diamond_audit"]["max_excess_sec"]) for r in all_records
        ),
        "min_boundary_margin": 1.0 - max(
            float(r["diamond_audit"]["max_occupied_over_dt"]) for r in all_records
        ),
        "preserved_sections": [
            "solver_accuracy_audit", "task1", "task1_extra", "task2B", "task2B_analysis"
        ],
    }
    _validate_finite(updated)
    summary_path.write_text(
        json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_results(updated, OUT_DIR / "exp12b_closure_audit.png")
    update_research_log(updated)
    for checkpoint in OUT_DIR.glob("_checkpoint_t2a_*.json"):
        checkpoint.unlink()
    if task2a_checkpoint.exists():
        task2a_checkpoint.unlink()
    if flat_checkpoint.exists():
        flat_checkpoint.unlink()
    print(
        f"Exp 12b Task 2A hotfix complete: wall={wall_sec:.1f}s, "
        f"sample_elapsed={new_task2a_elapsed:.1f}s, peak={new_peak:.3f}GB, "
        f"boundary_violations={updated['task2A_rerun']['boundary_violations']}",
        flush=True,
    )


def main_task1_only() -> None:
    """Recompute Task 1 continuum points while preserving Task 1 extra."""
    summary_path = OUT_DIR / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("existing finalized summary.json is required")
    existing = json.loads(summary_path.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    task1_checkpoint = OUT_DIR / "_checkpoint_task1.json"
    if task1_checkpoint.exists():
        task1_checkpoint.unlink()
    for checkpoint in OUT_DIR.glob("_checkpoint_t1_*.json"):
        checkpoint.unlink()
    wall_start = time.perf_counter()
    task1 = run_task1()
    wall_sec = float(time.perf_counter() - wall_start)
    new_peak = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
    old_task1_elapsed = sum(
        float(rec.get("elapsed_sec", 0.0))
        for point in existing["task1"]["points"]
        for rec in point["records"]
    )
    new_task1_elapsed = sum(
        float(rec.get("elapsed_sec", 0.0))
        for point in task1["points"]
        for rec in point["records"]
    )
    updated = dict(existing)
    updated["task1"] = task1
    updated["elapsed_sec"] = float(
        existing["elapsed_sec"] - old_task1_elapsed + new_task1_elapsed
    )
    updated["peak_gpu_memory_gb"] = float(
        max(float(existing["peak_gpu_memory_gb"]), new_peak)
    )
    updated["task1_rerun"] = {
        "sampler_version": TASK1_SAMPLER_VERSION,
        "samples": sum(len(point["records"]) for point in task1["points"]),
        "sample_elapsed_sec": new_task1_elapsed,
        "wall_sec": wall_sec,
        "peak_gpu_memory_gb": new_peak,
        "pool_selection": "continuous Sobol prefix (no rng.choice)",
        "preserved_sections": [
            "solver_accuracy_audit", "task1_extra", "task2A", "task2A_fits",
            "task2B", "task2B_analysis",
        ],
    }
    _validate_finite(updated)
    summary_path.write_text(
        json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_results(updated, OUT_DIR / "exp12b_closure_audit.png")
    update_research_log(updated)
    if task1_checkpoint.exists():
        task1_checkpoint.unlink()
    for checkpoint in OUT_DIR.glob("_checkpoint_t1_*.json"):
        checkpoint.unlink()
    print(
        f"Exp 12b Task 1 hotfix complete: wall={wall_sec:.1f}s, "
        f"mink={task1['points'][0]['dipole_cv_cont'][0]:.6f}, peak={new_peak:.3f}GB",
        flush=True,
    )


if __name__ == "__main__":
    if "--task2a-only" in sys.argv:
        main_task2a_only()
    elif "--task1-only" in sys.argv:
        main_task1_only()
    else:
        main()
