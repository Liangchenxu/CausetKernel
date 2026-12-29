"""Exp 12 - referee-proofing audits, J3, 5-point Schwarzschild, boost, CST baselines, and conformal closure."""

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
from scipy.integrate import solve_bvp
from scipy.linalg import eigh as dense_eigh
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.stats import f_oneway, spearmanr, ttest_ind
from scipy.stats.qmc import Sobol

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.curved_sprinkling import (
    _kasner_circle_exponents,
    _schwarzschild_radius,
    _schwarzschild_tortoise,
    schwarzschild_optical_distance,
    schwarzschild_waist_half_widths,
    sprinkle_kasner_u_4d,
    sprinkle_nariai_diamond_4d,
    sprinkle_schwarzschild_diamond_4d,
)
from src.diamond_probes import K_INTERVAL
from src.kernels import bdg_kernel_4d
from src.observables import myrheim_meyer_dimension, ordered_fraction
from src.ppwave_sprinkling import (
    _box_half_widths,
    _g_sin_torch,
    _g_sinh_torch,
    _rejection_sample,
    sprinkle_boosted_ppwave_diamond_4d,
    sprinkle_conformal_ds_ppwave_4d_chunked,
    sprinkle_ppwave_diamond_4d_chunked,
    transitivity_violations,
)
from src.weyl_probes import (
    _petrov_metrics,
    cubic_petrov_invariants,
    extract_v7_jac_parity_fast,
    parity_project_gram,
)
from experiments.exp11_analytic_theory_and_closure import (
    _cohen_d,
    _cv_axes,
    _kasner_geometry,
    _linear_fit,
    _mean_std,
    _nariai_geometry,
    _origin_fit,
    _power_fit,
    _ppwave_geometry,
    _schwarzschild_geometry,
    _theory_weyl,
    _validate_finite,
)

OUT_DIR = ROOT / "results" / "exp12_referee_proofing_closure"
LOG_PATH = ROOT / "RESEARCH_LOG.md"
LOG_MARKER = "<!-- EXP12_RESULTS -->"
FEATURE_KEYS = (
    "dipole_cv", "split13", "quad_var", "petrov_skew", "log_gap_ratio",
    "I2", "I3", "J3", "mu1", "mu2", "mu3",
)


def _save_checkpoint(path: Path, obj: Any) -> None:
    _validate_finite(obj)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sa, sb = float(a.std()), float(b.std())
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    return float(abs(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)))


def _binet_full(x1: np.ndarray, x2: np.ndarray, M: float = 1.0) -> Tuple[float, float]:
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    rho1, rho2 = float(np.linalg.norm(x1)), float(np.linalg.norm(x2))
    r1 = float(_schwarzschild_radius(np.array([rho1]), M)[0])
    r2 = float(_schwarzschild_radius(np.array([rho2]), M)[0])
    cosang = float(np.clip(np.dot(x1, x2) / max(rho1 * rho2, 1e-30), -1.0, 1.0))
    if abs(cosang) >= 1.0 - 1e-14:
        return abs(float(_schwarzschild_tortoise(r2, M) - _schwarzschild_tortoise(r1, M))), 0.0
    dphi = math.acos(cosang)
    phi = np.linspace(0.0, dphi, 96)
    u0 = 1.0 / r1 + (1.0 / r2 - 1.0 / r1) * phi / dphi
    y0 = np.vstack([u0, np.full_like(phi, (1.0 / r2 - 1.0 / r1) / dphi)])

    def fun(_ph: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.vstack([y[1], 3.0 * M * y[0] ** 2 - y[0]])

    def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([ya[0] - 1.0 / r1, yb[0] - 1.0 / r2])

    sol = solve_bvp(fun, bc, phi, y0, tol=1.0e-12, max_nodes=20000)
    if not sol.success:
        raise RuntimeError(f"Binet solve_bvp failed: {sol.message}")
    pd = np.linspace(0.0, dphi, 500)
    ud, upd = sol.sol(pd)
    first_integral = upd * upd + ud * ud * (1.0 - 2.0 * M * ud)
    fluct = float((first_integral.max() - first_integral.min()) / np.mean(first_integral))
    nodes, weights = np.polynomial.legendre.leggauss(32)
    xs, ws = [], []
    for panel in range(8):
        xs.append((panel + 0.5 * (nodes + 1.0)) / 8.0)
        ws.append(weights / 16.0)
    x = np.concatenate(xs)
    w = np.concatenate(ws)
    ph = x * dphi
    u, up = sol.sol(ph)
    q = up * up + u * u * (1.0 - 2.0 * M * u)
    if np.any(q <= 0.0) or np.any(u <= 0.0):
        raise RuntimeError("Binet path reached an invalid radius")
    integrand = np.sqrt(q) / (u * u * (1.0 - 2.0 * M * u))
    distance = float(dphi * np.sum(w * integrand))
    return distance, fluct


def schwarzschild_binet_bvp_distance(
    x1: np.ndarray, x2: np.ndarray, M: float = 1.0
) -> Any:
    """Independent equatorial Binet BVP optical distance in isotropic inputs."""
    a = np.asarray(x1, dtype=np.float64)
    b = np.asarray(x2, dtype=np.float64)
    if a.ndim == 1:
        return _binet_full(a, b, M)[0]
    return np.asarray([_binet_full(x, y, M)[0] for x, y in zip(a, b)], dtype=np.float64)


def _run_module0_audit() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "_checkpoint_module0_audit.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    print("=== Module 0: independent Binet BVP audit ===", flush=True)
    D, coords = sprinkle_schwarzschild_diamond_4d(
        1500, M=1.0, r0=4.0, tau_half=3.1, seed=1201, device="cuda"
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
    refs, flucts = [], []
    for x, y in zip(a, b):
        val, fluct = _binet_full(x, y, 1.0)
        refs.append(val)
        flucts.append(fluct)
    refs = np.asarray(refs)
    rel = np.abs(got - refs) / refs
    result = {
        "pair_count": 50,
        "min_isotropic_radius": float(np.minimum(rho[ii[sel]], rho[jj[sel]]).min()),
        "min_angle_rad": float(angle[sel].min()), "max_angle_rad": float(angle[sel].max()),
        "max_relative_error": float(rel.max()), "median_relative_error": float(np.median(rel)),
        "max_first_integral_fluctuation": float(max(flucts)),
        "solver_threshold": 1.0e-10, "first_integral_threshold": 1.0e-11,
        "pass": bool(rel.max() < 1.0e-10 and max(flucts) < 1.0e-11),
        "reference": "scipy.integrate.solve_bvp equatorial Schwarzschild Binet ODE",
    }
    if not result["pass"]:
        raise AssertionError(f"Binet audit failed: {result}")
    _save_checkpoint(path, result)
    print(
        f"  Binet: max relative error={rel.max():.3e}, "
        f"first-integral fluct={max(flucts):.3e}",
        flush=True,
    )
    return result


def _sample_nariai_volume(
    n: int, eta0: float, rng: np.random.Generator
) -> np.ndarray:
    tan0 = math.tan(eta0)
    cos_eta0, sin_eta0 = math.cos(eta0), math.sin(eta0)
    chunks = []
    have = 0
    while have < n:
        m = max(4 * (n - have), 4096)
        ut = rng.uniform(-tan0, tan0, m)
        eta = np.arctan(ut)
        chi = rng.uniform(-eta0, eta0, m)
        nz = rng.uniform(cos_eta0, 1.0, m)
        phi = rng.uniform(0.0, 2.0 * math.pi, m)
        rperp = np.sqrt(np.maximum(1.0 - nz * nz, 0.0))
        nx, ny = rperp * np.cos(phi), rperp * np.sin(phi)
        theta = np.arccos(np.clip(nz, -1.0, 1.0))
        secprod = cos_eta0 * np.cos(eta)
        coschi = np.cos(chi)
        zbot = (coschi + sin_eta0 * np.sin(eta)) / secprod
        ztop = (coschi - sin_eta0 * np.sin(eta)) / secprod
        ok = (
            (eta + eta0 > np.abs(chi)) & (eta0 - eta > np.abs(chi))
            & (zbot > np.cosh(theta)) & (ztop > np.cosh(theta))
        )
        if ok.any():
            chunks.append(np.column_stack([
                eta[ok], chi[ok], nx[ok], ny[ok], nz[ok],
            ]))
            have += int(ok.sum())
    return np.concatenate(chunks, axis=0)[:n]


def _sample_pp_volume_qmc(
    n: int, omega: float, seed: int
) -> np.ndarray:
    from src.ppwave_sprinkling import f_cot, f_coth
    x_max, y_max = _box_half_widths(omega)
    seq = Sobol(d=4, scramble=True, seed=seed)
    chunks = []
    have = 0
    offset = 0
    while have < n:
        q = seq.random(131072) if offset == 0 else Sobol(d=4, scramble=True, seed=seed + offset).random(131072)
        offset += 1
        u, v = q[:, 0], q[:, 1]
        x = (2.0 * q[:, 2] - 1.0) * x_max
        y = (2.0 * q[:, 3] - 1.0) * y_max
        ok = (
            2.0 * u * v > f_coth(omega * u) * x * x + f_cot(omega * u) * y * y
        ) & (
            2.0 * (1.0 - u) * (1.0 - v)
            > f_coth(omega * (1.0 - u)) * x * x
            + f_cot(omega * (1.0 - u)) * y * y
        )
        if ok.any():
            chunks.append(np.column_stack([u[ok], v[ok], x[ok], y[ok]]))
            have += int(ok.sum())
    return np.concatenate(chunks, axis=0)[:n]


def _sample_nariai_volume_qmc(n: int, eta0: float, seed: int) -> np.ndarray:
    tan0, cos0, sin0 = math.tan(eta0), math.cos(eta0), math.sin(eta0)
    seq = Sobol(d=4, scramble=True, seed=seed)
    chunks = []
    have = 0
    offset = 0
    while have < n:
        q = seq.random(131072) if offset == 0 else Sobol(d=4, scramble=True, seed=seed + offset).random(131072)
        offset += 1
        eta = np.arctan((2.0 * q[:, 0] - 1.0) * tan0)
        chi = (2.0 * q[:, 1] - 1.0) * eta0
        nz = cos0 + (1.0 - cos0) * q[:, 2]
        phi = 2.0 * math.pi * q[:, 3]
        rp = np.sqrt(np.maximum(1.0 - nz * nz, 0.0))
        nx, ny = rp * np.cos(phi), rp * np.sin(phi)
        theta = np.arccos(np.clip(nz, -1.0, 1.0))
        secprod = cos0 * np.cos(eta)
        coschi = np.cos(chi)
        zbot = (coschi + sin0 * np.sin(eta)) / secprod
        ztop = (coschi - sin0 * np.sin(eta)) / secprod
        ok = (
            (eta + eta0 > np.abs(chi)) & (eta0 - eta > np.abs(chi))
            & (zbot > np.cosh(theta)) & (ztop > np.cosh(theta))
        )
        if ok.any():
            chunks.append(np.column_stack([eta[ok], chi[ok], nx[ok], ny[ok], nz[ok]]))
            have += int(ok.sum())
    return np.concatenate(chunks, axis=0)[:n]


def _jaccard_from_bool(X: torch.Tensor, sizes: torch.Tensor, N_bg: int) -> torch.Tensor:
    M = int(X.shape[0])
    inter = torch.zeros((M, M), dtype=torch.float32, device=X.device)
    with torch.no_grad():
        for c0 in range(0, N_bg, 4096):
            c1 = min(c0 + 4096, N_bg)
            Xc = X[:, c0:c1].to(torch.float32)
            inter.addmm_(Xc, Xc.t())
        union = sizes[:, None] + sizes[None, :] - inter
        out = inter / torch.clamp(union, min=1.0)
    return 0.5 * (out + out.t())


def _continuous_v7_record(
    kind: str,
    seed: int,
    omega: float = 0.0,
    eta0: float = 0.0,
    N_bg: int = 100000,
    M_w: int = 2500,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.perf_counter()
    if kind in ("Mink", "ppWave"):
        pts = _sample_pp_volume_qmc(N_bg, omega, seed + 700000)
        u, v, x, y = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
        # Exact 3D waist slice u + v = 1, sampled independently of the
        # 100000-point volume background to avoid finite-background order bias.
        from src.ppwave_sprinkling import f_cot, f_coth
        x_max, y_max = _box_half_widths(omega)
        sobol = Sobol(d=3, scramble=True, seed=int(seed) + 500000)
        q = sobol.random(8192)
        for _ in range(4):
            cand_u = q[:, 0]
            cand_x = (2.0 * q[:, 1] - 1.0) * x_max
            cand_y = (2.0 * q[:, 2] - 1.0) * y_max
            ok = 2.0 * cand_u * (1.0 - cand_u) > (
                f_coth(omega * cand_u) * cand_x**2
                + f_cot(omega * cand_u) * cand_y**2
            )
            if int(ok.sum()) >= M_w:
                break
            q = Sobol(d=3, scramble=True, seed=int(seed) + 500001).random(16384)
        uw_np = cand_u[ok][:M_w]
        xw_np = cand_x[ok][:M_w]
        yw_np = cand_y[ok][:M_w]
        vw_np = 1.0 - uw_np
        ub = torch.as_tensor(u, dtype=torch.float64, device=dev)
        vb = torch.as_tensor(v, dtype=torch.float64, device=dev)
        xb = torch.as_tensor(x, dtype=torch.float64, device=dev)
        yb = torch.as_tensor(y, dtype=torch.float64, device=dev)
        uw = torch.as_tensor(uw_np, dtype=torch.float64, device=dev)
        vw = torch.as_tensor(vw_np, dtype=torch.float64, device=dev)
        xw = torch.as_tensor(xw_np, dtype=torch.float64, device=dev)
        yw = torch.as_tensor(yw_np, dtype=torch.float64, device=dev)
        def build_cone(which: str) -> torch.Tensor:
            X = torch.empty((M_w, N_bg), dtype=torch.bool, device=dev)
            for start in range(0, M_w, 32):
                stop = min(start + 32, M_w)
                du = uw[start:stop, None] - ub[None, :]
                dv = vw[start:stop, None] - vb[None, :]
                dx = xw[start:stop, None] - xb[None, :]
                dy = yw[start:stop, None] - yb[None, :]
                w = omega * du
                sig = (
                    -2.0 * du * dv
                    + _g_sinh_torch(w) * (
                        dx * dx + 2.0 * (xw[start:stop, None] ** 2 + xb[None, :] ** 2) * torch.sinh(w / 2.0) ** 2
                    )
                    + _g_sin_torch(w) * (
                        dy * dy - 2.0 * (yw[start:stop, None] ** 2 + yb[None, :] ** 2) * torch.sin(w / 2.0) ** 2
                    )
                )
                causal = sig < 0.0
                if which == "past":
                    X[start:stop] = (du > 0.0) & causal
                elif which == "future":
                    X[start:stop] = (du < 0.0) & causal
                else:
                    X[start:stop] = causal
            return X
    elif kind == "Nariai":
        pts = _sample_nariai_volume_qmc(N_bg, eta0, seed + 800000)
        eta, chi, nx, ny, nz = (pts[:, i] for i in range(5))
        # Exact eta=0 waist slice, sampled independently by rejection.
        sobol = Sobol(d=3, scramble=True, seed=int(seed) + 600000)
        q = sobol.random(8192)
        for _ in range(4):
            cand_chi = (2.0 * q[:, 0] - 1.0) * eta0
            cand_nz = math.cos(eta0) + (1.0 - math.cos(eta0)) * q[:, 1]
            cand_phi = 2.0 * math.pi * q[:, 2]
            cand_rp = np.sqrt(np.maximum(1.0 - cand_nz * cand_nz, 0.0))
            cand_n = np.column_stack([
                cand_rp * np.cos(cand_phi), cand_rp * np.sin(cand_phi), cand_nz,
            ])
            ok = np.cos(cand_chi) > math.cos(eta0) * np.cosh(np.arccos(np.clip(cand_nz, -1.0, 1.0)))
            if int(ok.sum()) >= M_w:
                break
            q = Sobol(d=3, scramble=True, seed=int(seed) + 600001).random(16384)
        cw_np = cand_chi[ok][:M_w]
        sw_np = cand_n[ok][:M_w]
        et = torch.as_tensor(eta, dtype=torch.float64, device=dev)
        ct = torch.as_tensor(chi, dtype=torch.float64, device=dev)
        sph = torch.as_tensor(np.column_stack([nx, ny, nz]), dtype=torch.float64, device=dev)
        ew = torch.zeros(M_w, dtype=torch.float64, device=dev)
        cw = torch.as_tensor(cw_np, dtype=torch.float64, device=dev)
        sw = torch.as_tensor(sw_np, dtype=torch.float64, device=dev)
        tanb, secb = torch.tan(et), 1.0 / torch.cos(et)
        tanw, secw = torch.tan(ew), 1.0 / torch.cos(ew)
        def build_cone(which: str) -> torch.Tensor:
            X = torch.empty((M_w, N_bg), dtype=torch.bool, device=dev)
            for start in range(0, M_w, 32):
                stop = min(start + 32, M_w)
                dchi = torch.abs(cw[start:stop, None] - ct[None, :])
                deta = ew[start:stop, None] - et[None, :]
                z = -tanw[start:stop, None] * tanb[None, :] + (
                    secw[start:stop, None] * secb[None, :] * torch.cos(cw[start:stop, None] - ct[None, :])
                )
                dot = sw[start:stop] @ sph.t()
                dtheta = torch.acos(torch.clamp(dot, -1.0, 1.0))
                causal = (z > torch.cosh(dtheta)) & (torch.abs(deta) > dchi)
                if which == "past":
                    X[start:stop] = (deta > 0.0) & causal
                elif which == "future":
                    X[start:stop] = (deta < 0.0) & causal
                else:
                    X[start:stop] = causal
            return X
    else:
        raise ValueError(kind)
    P = build_cone("past")
    p_sizes = P.sum(dim=1).to(torch.float32)
    Jp = _jaccard_from_bool(P, p_sizes, N_bg)
    pvol = (p_sizes / N_bg).cpu().numpy()
    jp_mean = float(Jp.mean().item())
    del P
    F = build_cone("future")
    f_sizes = F.sum(dim=1).to(torch.float32)
    Jf = _jaccard_from_bool(F, f_sizes, N_bg)
    fvol = (f_sizes / N_bg).cpu().numpy()
    jf_mean = float(Jf.mean().item())
    del F
    U = build_cone("union")
    u_sizes = U.sum(dim=1).to(torch.float32)
    S = _jaccard_from_bool(U, u_sizes, N_bg)
    del U
    p4, f4 = np.power(np.clip(pvol, 1e-15, None), 0.25), np.power(np.clip(fvol, 1e-15, None), 0.25)
    tau = p4 / (p4 + f4)
    prod = np.power(np.clip(pvol * fvol, 0.0, None), 0.25)
    urad = 1.0 - prod / max(float(prod.max()), 1e-12)
    S_pf = torch.sqrt(torch.clamp(Jp * Jf, min=0.0))
    S_pf = 0.5 * (S_pf + S_pf.t())
    def top_metrics(kernel: torch.Tensor) -> Dict[str, float]:
        Gk = parity_project_gram(kernel, tau, urad, mode="parity_full", precision="float64")
        vals_k, _ = dense_eigh(
            Gk.cpu().numpy(), subset_by_index=[M_w - 6, M_w - 1], driver="evr"
        )
        vals_k = vals_k[::-1].copy()
        mk = _petrov_metrics(vals_k[:3])
        mk.update(cubic_petrov_invariants(vals_k[:3]))
        return {"metrics": mk, "mu": vals_k}
    union_result = top_metrics(S)
    pf_result = top_metrics(S_pf)
    G = None
    del S, S_pf, Jp, Jf
    torch.cuda.empty_cache()
    metrics = union_result["metrics"]
    vals = union_result["mu"]
    return {
        "kind": kind, "seed": int(seed), "omega": float(omega), "eta0": float(eta0),
        "N_bg": int(N_bg), "M_w": int(M_w),
        "features": {key: float(metrics[key]) for key in (
            "dipole_cv", "petrov_skew", "J3", "I2", "I3", "split13", "log_gap_ratio"
        )},
        "mu": [float(x) for x in vals[:6]],
        "past_future_jaccard_means": [jp_mean, jf_mean],
        "features_pf": {key: float(pf_result["metrics"][key]) for key in (
            "dipole_cv", "petrov_skew", "J3", "I2", "I3", "split13", "log_gap_ratio"
        )},
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def run_module0() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "_checkpoint_module0.json"
    if path.exists():
        print("  resumed module 0", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    audit = _run_module0_audit()
    specs = (
        ("Mink", 0.0, 0.0), ("ppWave", 0.60, 0.0), ("ppWave", 0.90, 0.0),
        ("ppWave", 1.30, 0.0), ("Nariai", 0.0, 0.50),
        ("Nariai", 0.0, 0.65), ("Nariai", 0.0, 1.02),
    )
    points = []
    for pi, (kind, omega, eta0) in enumerate(specs):
        records = []
        for rep in range(3):
            seed = 120200 + pi * 10 + rep
            cp = OUT_DIR / f"_checkpoint_m0_{pi}_{rep}.json"
            if cp.exists():
                rec = json.loads(cp.read_text(encoding="utf-8"))
            else:
                print(f"  [module0] {kind} omega={omega} eta0={eta0} seed={rep+1}/3", flush=True)
                rec = _continuous_v7_record(kind, seed, omega=omega, eta0=eta0)
                _save_checkpoint(cp, rec)
            records.append(rec)
        if kind == "ppWave":
            geom = _ppwave_geometry(omega)
        elif kind == "Nariai":
            geom = _nariai_geometry(eta0)
        else:
            geom = {"cv_geom": 0.0, "skew_geom": 0.0}
        dips = [r["features"]["dipole_cv"] for r in records]
        sk = [r["features"]["petrov_skew"] for r in records]
        j3 = [r["features"]["J3"] for r in records]
        eta_vals = [d / geom["cv_geom"] for d in dips] if geom["cv_geom"] > 0 else [0.0]
        points.append({
            "kind": kind, "omega": float(omega), "eta0": float(eta0),
            "dipole_cv_cont": _mean_std(dips), "petrov_skew_cont": _mean_std(sk),
            "J3_cont": _mean_std(j3), "cv_geom": float(geom["cv_geom"]),
            "eta_jac_cont": _mean_std(eta_vals), "records": records,
        })
        _save_checkpoint(path, {"audit": audit, "points": points})
    eta_values = [p["eta_jac_cont"][0] for p in points if p["kind"] != "Mink"]
    result = {
        "audit": audit, "points": points,
        "eta_jac_cont_summary": _mean_std(eta_values),
        "mink_noise_pass": bool(points[0]["dipole_cv_cont"][0] < 0.005),
    }
    _save_checkpoint(path, result)
    print(
        f"  module0: eta_cont={result['eta_jac_cont_summary'][0]:.4f}, "
        f"Mink CV={points[0]['dipole_cv_cont'][0]:.4f}",
        flush=True,
    )
    return result


def _extract_record(
    kind: str,
    n: int,
    seed: int,
    param: float = 0.0,
    param2: float = 0.0,
    waist_frac: float = 0.50,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if kind == "Mink":
        D, coords = sprinkle_boosted_ppwave_diamond_4d(
            n, omega=0.0, eta_boost=float(param), seed=seed, device="cuda"
        )
    elif kind == "ppWave":
        D, coords = sprinkle_boosted_ppwave_diamond_4d(
            n, omega=float(param), eta_boost=float(param2), seed=seed, device="cuda"
        )
    elif kind == "KasnerU":
        D, coords = sprinkle_kasner_u_4d(
            n, u=float(param), rho=float(param2), seed=seed, device="cuda"
        )
    elif kind == "Nariai":
        D, coords = sprinkle_nariai_diamond_4d(
            n, eta0=float(param), seed=seed, device="cuda"
        )
    elif kind == "Schwarzschild":
        D, coords = sprinkle_schwarzschild_diamond_4d(
            n, M=1.0, r0=float(param), tau_half=float(param2), seed=seed, device="cuda"
        )
    elif kind == "dS4":
        D, coords = sprinkle_conformal_ds_ppwave_4d_chunked(
            n, alpha=float(param), omega_W=0.0, seed=seed, device="cuda"
        )
    else:
        raise ValueError(kind)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    out = extract_v7_jac_parity_fast(
        D, waist_frac=float(waist_frac), device="cuda"
    )
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    features = {key: float(out["features"][key]) for key in FEATURE_KEYS}
    features["chain_chi2"] = float(int(D.sum()) / math.comb(n, 2))
    mu = np.asarray(out["mu"][:6], dtype=np.float64)
    mu_bar = max(float(mu[:3].mean()), 1e-12)
    idx = np.asarray(out["waist_idx"], dtype=np.int64)
    vecs = out["eigvecs"]
    axis: Dict[str, Any] = {}
    if kind in ("Mink", "ppWave"):
        axis = {
            "v1_y": _abs_corr(vecs[0], np.asarray(coords["y_tilde"])[idx]),
            "v2_z": _abs_corr(vecs[1], np.asarray(coords["z"])[idx]),
            "v3_x": _abs_corr(vecs[2], np.asarray(coords["x_tilde"])[idx]),
        }
    elif kind == "KasnerU":
        axis = {"v1_to_v6": [
            _abs_corr(v, np.asarray(coords["x"])[idx]) for v in vecs
        ]}
    elif kind == "Nariai":
        axis = {"v1_to_v6": [
            _abs_corr(v, np.asarray(coords["chi"])[idx]) for v in vecs
        ]}
    elif kind == "Schwarzschild":
        axis = {"v1_to_v6": [
            _abs_corr(v, np.asarray(coords["dr_local"])[idx]) for v in vecs
        ]}
    return {
        "kind": kind, "n": int(n), "seed": int(seed),
        "param": float(param), "param2": float(param2),
        "features": features,
        "mu": [float(x) for x in mu], "mu_ratio": [float(x / mu_bar) for x in mu[:3]],
        "axis": axis, "waist_frac": float(waist_frac),
        "timing": {
            "geometry_sec": float(t1 - t0), "feature_sec": float(t2 - t1),
            "sample_sec": float(t2 - t0),
        },
    }


def _run_group(
    checkpoint: Path, kind: str, n: int, param: float, param2: float,
    count: int, seed0: int,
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
        rec = _extract_record(kind, n, seed0 + j, param, param2)
        rec["j"] = j
        records.append(rec)
        print(f"  {kind} {j+1}/{count}", flush=True)
        _save_checkpoint(checkpoint, {"records": records})
    return records


def _tag(records: Sequence[Dict[str, Any]], label: str) -> List[Dict[str, Any]]:
    return [{**r, "label": label} for r in records]


def _bootstrap_j3(
    group: Sequence[Dict[str, Any]], flat: Sequence[Dict[str, Any]],
    n_boot: int = 2000, seed: int = 121212,
) -> Dict[str, Any]:
    g2 = np.array([r["features"]["I2"] for r in group], dtype=np.float64)
    g3 = np.array([r["features"]["I3"] for r in group], dtype=np.float64)
    f2 = np.array([r["features"]["I2"] for r in flat], dtype=np.float64)
    f3 = np.array([r["features"]["I3"] for r in flat], dtype=np.float64)

    def stat(i2: np.ndarray, i3: np.ndarray) -> float:
        den = max(1e-12, float(i2.mean() - f2.mean()))
        num = math.sqrt(6.0) * float(i3.mean() - f3.mean())
        return float(num / den**1.5)

    def stat_from(i2g: np.ndarray, i3g: np.ndarray, f2b: np.ndarray, f3b: np.ndarray) -> float:
        den = max(1e-12, float(i2g.mean() - f2b.mean()))
        num = math.sqrt(6.0) * float(i3g.mean() - f3b.mean())
        return float(num / den**1.5)

    if np.array_equal(g2, f2) and np.array_equal(g3, f3):
        return {
            "estimate": 0.0, "ci95": [0.0, 0.0], "n_boot": int(n_boot),
            "mean_I2": float(g2.mean()), "mean_I3": float(g3.mean()),
            "flat_mean_I2": float(f2.mean()), "flat_mean_I3": float(f3.mean()),
        }

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        ig = rng.integers(0, g2.size, g2.size)
        iff = rng.integers(0, f2.size, f2.size)
        boots.append(stat_from(g2[ig], g3[ig], f2[iff], f3[iff]))
    return {
        "estimate": stat(g2, g3),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "n_boot": int(n_boot),
        "mean_I2": float(g2.mean()), "mean_I3": float(g3.mean()),
        "flat_mean_I2": float(f2.mean()), "flat_mean_I3": float(f3.mean()),
    }


def _threshold_test(
    records: Sequence[Dict[str, Any]], feature: str, positive: str, negative: str
) -> Dict[str, Any]:
    group = [r for r in records if r["label"] in (positive, negative)]
    y = np.array([1 if r["label"] == positive else 0 for r in group], dtype=np.int64)
    x = np.array([r["features"][feature] for r in group], dtype=np.float64)
    folds = np.array([int(r["j"]) % 5 for r in group], dtype=np.int64)
    pred = np.zeros_like(y)
    for fold in range(5):
        tr, te = folds != fold, folds == fold
        x0, x1 = float(x[tr & (y == 0)].mean()), float(x[tr & (y == 1)].mean())
        threshold = 0.5 * (x0 + x1)
        direction = 1.0 if x1 > x0 else -1.0
        pred[te] = (direction * (x[te] - threshold) > 0.0).astype(np.int64)
    return {
        "accuracy": float(np.mean(pred == y)), "correct": int(np.sum(pred == y)),
        "total": int(y.size), "cohen_d": _cohen_d(x[y == 1], x[y == 0]),
        "welch_p": float(ttest_ind(x[y == 1], x[y == 0], equal_var=False).pvalue),
    }


def run_module_A() -> Dict[str, Any]:
    path = OUT_DIR / "_checkpoint_moduleA.json"
    if path.exists():
        print("  resumed module A", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    print("=== Module A: cubic Petrov J3 and Kasner circle ===", flush=True)
    configs = (
        ("Mink", "Mink", 0.0, 0.0, 121000),
        ("ppWave", "ppWave_C", 1.215, 0.0, 121100),
        ("KasnerU", "KasnerI_u4", 4.0, 0.02, 121200),
        ("KasnerU", "KasnerI_u2", 2.0, 0.06844, 121300),
        ("KasnerU", "KasnerD_u1", 1.0, 0.08625, 121400),
    )
    records = []
    for kind, label, p1, p2, seed0 in configs:
        group = _run_group(
            OUT_DIR / f"_checkpoint_A_{label}.json", kind, 15000, p1, p2, 16, seed0
        )
        records.extend(_tag(group, label))
    flat = [r for r in records if r["label"] == "Mink"]
    group_stats = {}
    theory_j3 = {
        "Mink": 0.0, "ppWave_C": cubic_petrov_invariants([
            max(_ppwave_geometry(1.215)["axes_squared"]),
            sorted(_ppwave_geometry(1.215)["axes_squared"])[1],
            min(_ppwave_geometry(1.215)["axes_squared"]),
        ])["J3"],
        "KasnerI_u4": -3.0 * math.sqrt(3.0) * 4.0 * 5.0 / (2.0 * (16.0 + 4.0 + 1.0) ** 1.5),
        "KasnerI_u2": -3.0 * math.sqrt(3.0) * 2.0 * 3.0 / (2.0 * (4.0 + 2.0 + 1.0) ** 1.5),
        "KasnerD_u1": -1.0,
    }
    for _kind, label, _p1, _p2, _s in configs:
        g = [r for r in records if r["label"] == label]
        deb = _bootstrap_j3(g, flat, seed=122000 + len(group_stats))
        group_stats[label] = {
            "samples": len(g),
            "dipole_cv": _mean_std([r["features"]["dipole_cv"] for r in g]),
            "petrov_skew": _mean_std([r["features"]["petrov_skew"] for r in g]),
            "J3": _mean_std([r["features"]["J3"] for r in g]),
            "I2": _mean_std([r["features"]["I2"] for r in g]),
            "I3": _mean_std([r["features"]["I3"] for r in g]),
            "J3_theory": float(theory_j3[label]), "J3_debiased": deb,
        }
    pairs = (
        ("TypeN_vs_TypeI", "ppWave_C", "KasnerI_u4"),
        ("TypeI_vs_TypeD", "KasnerI_u4", "KasnerD_u1"),
        ("TypeN_vs_TypeD", "ppWave_C", "KasnerD_u1"),
    )
    pair_tests = {}
    for key, pos, neg in pairs:
        pair_tests[key] = {
            "J3": _threshold_test(records, "J3", pos, neg),
            "petrov_skew": _threshold_test(records, "petrov_skew", pos, neg),
        }
    result = {
        "n": 15000, "samples_per_class": 16, "records": records,
        "group_stats": group_stats, "pairwise_tests": pair_tests,
    }
    _save_checkpoint(path, result)
    print(
        f"  A: u4 J3_deb={group_stats['KasnerI_u4']['J3_debiased']['estimate']:.4f}, "
        f"u2={group_stats['KasnerI_u2']['J3_debiased']['estimate']:.4f}, "
        f"u1={group_stats['KasnerD_u1']['J3_debiased']['estimate']:.4f}",
        flush=True,
    )
    return result


def _fit_power_ci(
    x: Sequence[float], y: Sequence[float], n_boot: int = 2000, seed: int = 123123
) -> Dict[str, Any]:
    xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    lx, ly = np.log(xa), np.log(ya)
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    r2 = 1.0 - float(np.sum((ly - pred) ** 2)) / max(float(np.sum((ly - ly.mean()) ** 2)), 1e-15)
    rng = np.random.default_rng(seed)
    slopes = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(xa), len(xa))
        if np.unique(idx).size >= 2:
            slopes.append(float(np.polyfit(lx[idx], ly[idx], 1)[0]))
    return {
        "p": float(-slope), "prefactor": float(math.exp(intercept)), "r2": float(r2),
        "p_ci95": [float(-np.percentile(slopes, 97.5)), float(-np.percentile(slopes, 2.5))],
    }


def run_module_B(A: Dict[str, Any]) -> Dict[str, Any]:
    path = OUT_DIR / "_checkpoint_moduleB.json"
    if path.exists():
        print("  resumed module B", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    print("=== Module B: 5-point positive Schwarzschild M/r^3 law ===", flush=True)
    r0_values = (4.0, 4.3, 4.65, 5.05, 5.5)
    trans = {}
    for i, r0 in enumerate(r0_values):
        cp = OUT_DIR / f"_checkpoint_B_trans_{r0:.2f}.json"
        if cp.exists():
            trans[f"r0={r0:.2f}"] = int(json.loads(cp.read_text(encoding="utf-8"))["violations"])
        else:
            D, _ = sprinkle_schwarzschild_diamond_4d(
                2000, M=1.0, r0=r0, tau_half=3.1, seed=122500 + i, device="cuda"
            )
            bad = int(transitivity_violations(D, device="cuda"))
            _save_checkpoint(cp, {"violations": bad})
            trans[f"r0={r0:.2f}"] = bad
    if any(trans.values()):
        raise AssertionError(f"5-point Schwarzschild transitivity failed: {trans}")

    groups = {}
    all_records = []
    for i, r0 in enumerate(r0_values):
        records = _run_group(
            OUT_DIR / f"_checkpoint_B_r{r0:.2f}.json", "Schwarzschild", 15000,
            r0, 3.1, 16, 123000 + i * 1000,
        )
        tag = f"r{r0:.2f}"
        groups[tag] = _tag(records, tag)
        all_records.extend(groups[tag])
    flat = [rec for rec in A["records"] if rec["label"] == "Mink"]
    mu_flat = float(np.mean([r["features"]["dipole_cv"] for r in flat]))
    stats = {}
    for r0 in r0_values:
        tag = f"r{r0:.2f}"
        g = groups[tag]
        dip = np.array([r["features"]["dipole_cv"] for r in g], dtype=np.float64)
        mu_obs = float(dip.mean())
        delta = math.sqrt(max(0.0, mu_obs * mu_obs - mu_flat * mu_flat))
        theory = _theory_weyl("Schwarzschild", r0, 3.1)
        geom = _schwarzschild_geometry(r0, 3.1)
        axes = [r["axis"]["v1_to_v6"] for r in g]
        stats[tag] = {
            "r0": float(r0), "samples": 16,
            "chain_chi2": _mean_std([r["features"]["chain_chi2"] for r in g]),
            "dipole_cv": _mean_std(dip),
            "Delta_Weyl": float(delta), "W_theory": float(theory["W_theory"]),
            "CV_geom": float(geom["cv_geom"]),
            "eta_jac": float(delta / geom["cv_geom"]),
            "J3": _mean_std([r["features"]["J3"] for r in g]),
            "J3_debiased": _bootstrap_j3(g, flat, seed=124000 + int(round(100 * r0))),
            "petrov_skew": _mean_std([r["features"]["petrov_skew"] for r in g]),
            "v3_dr": _mean_std([x[2] for x in axes]),
            "v4_over_v3_rate": float(np.mean([x[3] > x[2] for x in axes])),
            "theory_J3": -1.0,
        }
    rvals = np.array(r0_values, dtype=np.float64)
    deltas = np.array([stats[f"r{r:.2f}"]["Delta_Weyl"] for r in r0_values])
    if np.any(deltas <= 0.0):
        raise AssertionError(f"not all five Schwarzschild points positive: {deltas}")
    power = _fit_power_ci(rvals, deltas, seed=125000)
    mt2r3 = 3.1**2 / rvals**3
    cv_vals = np.array([stats[f"r{r:.2f}"]["CV_geom"] for r in r0_values])
    fits = {
        "power": power,
        "M_tau2_r3_origin": _origin_fit(mt2r3, deltas),
        "CV_geom_origin": _origin_fit(cv_vals, deltas),
    }
    result = {
        "n": 15000, "tau_half": 3.1, "r0_values": list(r0_values),
        "transitivity_n2000": trans, "records": all_records,
        "mink_baseline": mu_flat, "group_stats": stats, "fits": fits,
    }
    _save_checkpoint(path, result)
    print(
        f"  B: p={power['p']:.4f} CI={power['p_ci95']} R2={power['r2']:.4f}",
        flush=True,
    )
    return result


def run_module_C(module0: Dict[str, Any]) -> Dict[str, Any]:
    path = OUT_DIR / "_checkpoint_moduleC.json"
    if path.exists():
        print("  resumed module C", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    print("=== Module C: Lorentz boost invariance and Doppler scaling ===", flush=True)
    mink_etas = (-0.4, 0.0, 0.4)
    mink = {}
    for i, eta in enumerate(mink_etas):
        recs = _run_group(
            OUT_DIR / f"_checkpoint_C_mink_{eta:+.1f}.json", "Mink", 10000,
            eta, 0.0, 12, 126000 + i * 100,
        )
        mink[f"{eta:+.1f}"] = _tag(recs, f"Mink_{eta:+.1f}")
    mink_all = mink["-0.4"] + mink["+0.0"] + mink["+0.4"]
    mink_anova = {}
    for feat in ("chain_chi2", "dipole_cv", "J3"):
        vals = [
            [r["features"][feat] for r in mink[f"{e:+.1f}"]]
            for e in mink_etas
        ]
        mink_anova[feat] = {
            "f_stat": float(f_oneway(*vals).statistic),
            "p_value": float(f_oneway(*vals).pvalue),
            "by_eta": {f"{e:+.1f}": _mean_std(v) for e, v in zip(mink_etas, vals)},
        }

    pp_etas = (-0.4, -0.2, 0.0, 0.2, 0.4)
    omega0 = 0.85
    pp_groups = {}
    for i, eta in enumerate(pp_etas):
        recs = _run_group(
            OUT_DIR / f"_checkpoint_C_pp_{eta:+.1f}.json", "ppWave", 10000,
            omega0, eta, 12, 127000 + i * 100,
        )
        pp_groups[f"{eta:+.1f}"] = _tag(recs, f"pp_{eta:+.1f}")
    flat_mean = float(np.mean([
        r["features"]["dipole_cv"] for r in mink["+0.0"]
    ]))
    eta_cont = float(module0["eta_jac_cont_summary"][0])
    doppler_rows = []
    for eta in pp_etas:
        g = pp_groups[f"{eta:+.1f}"]
        dip = float(np.mean([r["features"]["dipole_cv"] for r in g]))
        delta = math.sqrt(max(0.0, dip * dip - flat_mean * flat_mean))
        omega_eff = omega0 * math.exp(eta)
        cv = float(_ppwave_geometry(omega_eff)["cv_geom"])
        doppler_rows.append({
            "eta_boost": float(eta), "omega_eff": float(omega_eff),
            "dipole_cv": _mean_std([r["features"]["dipole_cv"] for r in g]),
            "Delta_Weyl": float(delta), "CV_geom": cv,
            "prediction": float(eta_cont * cv),
            "ratio_obs_pred": float(delta / (eta_cont * cv)),
            "J3": _mean_std([r["features"]["J3"] for r in g]),
            "petrov_skew": _mean_std([r["features"]["petrov_skew"] for r in g]),
        })
    etas = np.array([r["eta_boost"] for r in doppler_rows])
    deltas = np.array([r["Delta_Weyl"] for r in doppler_rows])
    if np.all(deltas > 0.0):
        log_slope, log_intercept = np.polyfit(etas, np.log(deltas), 1)
        log_pred = log_slope * etas + log_intercept
        log_r2 = 1.0 - float(np.sum((np.log(deltas) - log_pred) ** 2)) / max(
            float(np.sum((np.log(deltas) - np.log(deltas).mean()) ** 2)), 1e-15
        )
    else:
        log_slope, log_r2, log_intercept = 0.0, 0.0, 0.0
    result = {
        "n": 10000, "samples_per_point": 12,
        "mink_groups": mink_all, "mink_anova": mink_anova,
        "pp_records": [r for g in pp_groups.values() for r in g],
        "pp_doppler": doppler_rows,
        "eta_jac_cont": eta_cont,
        "log_delta_vs_eta": {
            "slope": float(log_slope), "expected": 2.0, "r2": float(log_r2),
            "prefactor": float(math.exp(log_intercept)) if log_slope else 0.0,
        },
    }
    _save_checkpoint(path, result)
    print(
        f"  C: Mink invariance p(dip)={mink_anova['dipole_cv']['p_value']:.4f}, "
        f"Doppler slope={log_slope:.4f}",
        flush=True,
    )
    return result


def _classical_baselines(D: np.ndarray) -> Tuple[Dict[str, float], torch.Tensor]:
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    n = int(D.shape[0])
    chi = ordered_fraction(D)
    d_mm, ok = myrheim_meyer_dimension(chi)
    if not ok:
        raise AssertionError(f"Myrheim-Meyer inversion failed at chi={chi}")
    Db = torch.as_tensor(D, dtype=torch.bool, device=dev)
    Df = Db.to(torch.float32)
    M = torch.round(Df @ Df)
    sizes = M[Db].to(torch.int64)
    counts = torch.bincount(sizes, minlength=K_INTERVAL)[:K_INTERVAL].to(torch.float64)
    Nk = counts.cpu().numpy()
    bdg_feat = np.concatenate([[float(n)], Nk])
    sbdg = {}
    for eps in (0.05, 0.10):
        w = bdg_kernel_4d(K_INTERVAL, eps)
        sbdg[f"interval_sbdg_{eps:g}"] = float(np.dot(w, bdg_feat) / n)
    Lb = Db & (M == 0)
    del Df, M, sizes, Db
    return {
        "chain_chi2": float(chi), "d_mm": float(d_mm), **sbdg,
    }, Lb


def _hasse_features(Lb: torch.Tensor) -> Dict[str, float]:
    n = int(Lb.shape[0])
    dev = Lb.device
    A = Lb | Lb.t()
    deg = A.sum(dim=1).to(torch.float64)
    deg_np = deg.cpu().numpy()
    mean_deg = float(deg_np.mean())
    cv_deg = float(deg_np.std() / max(mean_deg, 1e-15))
    idx = torch.nonzero(Lb, as_tuple=False).cpu().numpy()
    rows, cols = idx[:, 0], idx[:, 1]
    data = np.ones(rows.size, dtype=np.float64)
    edges = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    A_sp = (edges + edges.T).tocsr()
    ncomp, labels = connected_components(A_sp, directed=False)
    counts = np.bincount(labels)
    main_label = int(np.argmax(counts))
    nodes = np.flatnonzero(labels == main_label)
    sub = A_sp[nodes][:, nodes].tocoo()
    deg_sub = np.asarray(A_sp[nodes].sum(axis=1)).ravel()
    inv = 1.0 / np.sqrt(np.maximum(deg_sub, 1.0))
    scaled = sub.data * inv[sub.row] * inv[sub.col]
    Lnorm = coo_matrix((scaled, (sub.row, sub.col)), shape=sub.shape).tocsr()
    eye = coo_matrix(
        (np.ones(sub.shape[0]), (np.arange(sub.shape[0]), np.arange(sub.shape[0]))),
        shape=sub.shape,
    ).tocsr()
    Lap = (-Lnorm + eye).tocsr()
    v0 = np.linspace(1.0, 2.0, sub.shape[0], dtype=np.float64)
    low = eigsh(
        Lap, k=min(7, sub.shape[0] - 1), which="SM", tol=1e-7,
        maxiter=5000, ncv=min(60, sub.shape[0] - 1), v0=v0,
        return_eigenvectors=False,
    )
    low = np.sort(low)
    low = low[low > 1e-9][:6]
    top = eigsh(Lap, k=6, which="LA", tol=1e-8, return_eigenvectors=False)
    return {
        "hasse_deg_mean": mean_deg, "hasse_deg_cv": cv_deg,
        "hasse_lap_low5": float(low.mean()),
        "hasse_lap_top5": float(top.mean()),
        "hasse_main_component_frac": float(nodes.size / n),
        "hasse_components": int(ncomp),
    }


def _generate_D_for_family(kind: str, seed: int, param: float, param2: float):
    if kind == "Mink":
        return sprinkle_ppwave_diamond_4d_chunked(10000, omega=0.0, seed=seed, device="cuda")
    if kind == "dS4":
        return sprinkle_conformal_ds_ppwave_4d_chunked(10000, alpha=param, omega_W=0.0, seed=seed, device="cuda")
    if kind == "ppWave":
        return sprinkle_ppwave_diamond_4d_chunked(10000, omega=param, seed=seed, device="cuda")
    if kind == "KasnerU":
        return sprinkle_kasner_u_4d(10000, u=param, rho=param2, seed=seed, device="cuda")
    if kind == "Nariai":
        return sprinkle_nariai_diamond_4d(10000, eta0=param, seed=seed, device="cuda")
    if kind == "Schwarzschild":
        return sprinkle_schwarzschild_diamond_4d(10000, M=1.0, r0=param, tau_half=param2, seed=seed, device="cuda")
    raise ValueError(kind)


def _extract_D_sample(kind: str, seed: int, param: float = 0.0, param2: float = 0.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    D, coords = _generate_D_for_family(kind, seed, param, param2)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    base, Lb = _classical_baselines(D)
    hasse = _hasse_features(Lb)
    del Lb
    torch.cuda.empty_cache()
    by_frac = {}
    fracs = (0.35, 0.45, 0.50, 0.55, 0.65)
    for frac in fracs:
        out = extract_v7_jac_parity_fast(D, waist_frac=frac, device="cuda")
        f = {key: float(out["features"][key]) for key in FEATURE_KEYS}
        f["chain_chi2"] = base["chain_chi2"]
        idx = np.asarray(out["waist_idx"], dtype=np.int64)
        vecs = out["eigvecs"]
        axis = {}
        if kind == "Nariai":
            chi = np.asarray(coords["chi"])[idx]
            axis = {"v1_to_v6": [_abs_corr(v, chi) for v in vecs]}
        elif kind == "Schwarzschild":
            dr = np.asarray(coords["dr_local"])[idx]
            axis = {"v1_to_v6": [_abs_corr(v, dr) for v in vecs]}
        by_frac[f"{frac:.2f}"] = {"features": f, "axis": axis}
    torch.cuda.synchronize()
    return {
        "kind": kind, "seed": int(seed), "param": float(param), "param2": float(param2),
        "baselines": {**base, **hasse}, "by_frac": by_frac,
        "timing": {"geometry_sec": float(t1 - t0), "total_sec": float(time.perf_counter() - t0)},
    }


def _run_D_group(checkpoint: Path, kind: str, param: float, param2: float, seed0: int):
    if checkpoint.exists():
        obj = json.loads(checkpoint.read_text(encoding="utf-8"))
        if len(obj["records"]) >= 12:
            print(f"  resumed {checkpoint.name} ({len(obj['records'])} records)", flush=True)
            return obj["records"]
        records = obj["records"]
    else:
        records = []
    for j in range(len(records), 12):
        rec = _extract_D_sample(kind, seed0 + j, param, param2)
        rec["j"] = j
        records.append(rec)
        print(f"  D:{kind} {j+1}/12", flush=True)
        _save_checkpoint(checkpoint, {"records": records})
    return records


def _knn_pair_audit(
    group_a: Sequence[Dict[str, Any]], group_b: Sequence[Dict[str, Any]], features: Sequence[str]
) -> Dict[str, Any]:
    Xa = np.array([[r["vector"][f] for f in features] for r in group_a], dtype=np.float64)
    Xb = np.array([[r["vector"][f] for f in features] for r in group_b], dtype=np.float64)
    X = np.vstack([Xa, Xb])
    y = np.r_[np.ones(len(Xa), dtype=np.int64), np.zeros(len(Xb), dtype=np.int64)]
    folds = np.r_[np.arange(len(Xa)) % 5, np.arange(len(Xb)) % 5]
    pred = np.zeros_like(y)
    scores = np.zeros(len(y), dtype=np.float64)
    for fold in range(5):
        tr, te = folds != fold, folds == fold
        mu, sd = X[tr].mean(axis=0), np.maximum(X[tr].std(axis=0), 1e-12)
        Ztr, Zte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        nearest = np.argsort(np.sum((Zte[:, None, :] - Ztr[None, :, :]) ** 2, axis=2), axis=1)[:, :7]
        votes = y[tr][nearest].mean(axis=1)
        pred[te] = (votes >= 0.5).astype(np.int64)
        direction = Ztr[y[tr] == 1].mean(axis=0) - Ztr[y[tr] == 0].mean(axis=0)
        scores[te] = Zte @ direction
    return {
        "accuracy": float(np.mean(pred == y)), "correct": int(np.sum(pred == y)),
        "total": int(y.size), "cohen_d": _cohen_d(scores[y == 1], scores[y == 0]),
    }


def _threshold_from_values(a: np.ndarray, b: np.ndarray) -> float:
    aa, bb = np.asarray(a), np.asarray(b)
    thresh = 0.5 * (aa.mean() + bb.mean())
    direction = 1.0 if aa.mean() > bb.mean() else -1.0
    pred = (direction * (np.r_[aa, bb] - thresh) > 0.0).astype(np.int64)
    y = np.r_[np.ones(aa.size), np.zeros(bb.size)]
    return float(np.mean(pred == y))


def run_module_D() -> Dict[str, Any]:
    path = OUT_DIR / "_checkpoint_moduleD.json"
    if path.exists():
        print("  resumed module D", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    print("=== Module D: CST/Eichhorn baselines and waist_frac ablation ===", flush=True)
    specs = (
        ("Mink", 0.0, 0.0, 128000),
        ("dS4", 0.50, 0.0, 128100),
        ("ppWave", 1.215, 0.0, 128200),
        ("KasnerU", 1.0, 0.08625, 128300),
        ("Nariai", 1.02, 0.0, 128400),
        ("Schwarzschild", 4.0, 3.1, 128500),
    )
    records = {}
    for kind, p1, p2, s0 in specs:
        label = "KasnerD" if kind == "KasnerU" else kind
        records[label] = _run_D_group(
            OUT_DIR / f"_checkpoint_D_{label}.json", kind, p1, p2, s0
        )
    baseline_stats = {label: {} for label in records}
    for label, recs in records.items():
        for key in recs[0]["baselines"]:
            baseline_stats[label][key] = _mean_std([r["baselines"][key] for r in recs])
        f50 = [r["by_frac"]["0.50"]["features"] for r in recs]
        baseline_stats[label]["v7_050_dipole_cv"] = _mean_std([f["dipole_cv"] for f in f50])
        baseline_stats[label]["v7_050_J3"] = _mean_std([f["J3"] for f in f50])
        baseline_stats[label]["v7_050_petrov_skew"] = _mean_std([f["petrov_skew"] for f in f50])

    def vector_records(label: str, source: str) -> List[Dict[str, Any]]:
        out = []
        for r in records[label]:
            if source == "baseline":
                vec = dict(r["baselines"])
            else:
                vec = dict(r["by_frac"][source]["features"])
            out.append({"vector": vec})
        return out

    feature_sets = {
        "Eichhorn4": ("hasse_deg_mean", "hasse_deg_cv", "hasse_lap_low5", "hasse_lap_top5"),
        "dMM_SBD": ("d_mm", "interval_sbdg_0.05", "interval_sbdg_0.1"),
        "V7_parity": ("dipole_cv", "J3", "petrov_skew"),
    }
    blind = {}
    for pair_name, pos, neg in (("ppWave_vs_KasnerD", "ppWave", "KasnerD"), ("Mink_vs_Schwarzschild", "Mink", "Schwarzschild")):
        blind[pair_name] = {}
        for set_name, feats in feature_sets.items():
            source = "0.50" if set_name == "V7_parity" else "baseline"
            blind[pair_name][set_name] = _knn_pair_audit(
                vector_records(pos, source), vector_records(neg, source), feats
            )

    ablations = []
    for frac in (0.35, 0.45, 0.50, 0.55, 0.65):
        key = f"{frac:.2f}"
        bg = {label: [r["by_frac"][key] for r in recs] for label, recs in records.items()}
        pp_dip = np.array([r["features"]["dipole_cv"] for r in bg["ppWave"]])
        mink_dip = np.array([r["features"]["dipole_cv"] for r in bg["Mink"]])
        schw_dip = np.array([r["features"]["dipole_cv"] for r in bg["Schwarzschild"]])
        kas_dip = np.array([r["features"]["petrov_skew"] for r in bg["KasnerD"]])
        pp_sk = np.array([r["features"]["petrov_skew"] for r in bg["ppWave"]])
        pp_j3 = np.array([r["features"]["J3"] for r in bg["ppWave"]])
        kas_j3 = np.array([r["features"]["J3"] for r in bg["KasnerD"]])
        nariai_axes = [r["axis"]["v1_to_v6"] for r in bg["Nariai"]]
        schw_axes = [r["axis"]["v1_to_v6"] for r in bg["Schwarzschild"]]
        ablations.append({
            "waist_frac": frac,
            "SNR_pp_vs_Mink": _cohen_d(pp_dip, mink_dip),
            "SNR_Schw_vs_Mink": _cohen_d(schw_dip, mink_dip),
            "pp_vs_KasnerD_J3_acc": _threshold_from_values(pp_j3, kas_j3),
            "pp_vs_KasnerD_petrov_acc": _threshold_from_values(pp_sk, kas_dip),
            "Nariai_v4_gt_v3_rate": float(np.mean([x[3] > x[2] for x in nariai_axes])),
            "Nariai_v3_chi": _mean_std([x[2] for x in nariai_axes]),
            "Schwarz_v3_dr": _mean_std([x[2] for x in schw_axes]),
        })
    result = {
        "n": 10000, "samples_per_group": 12,
        "records": [{"label": label, **r} for label, recs in records.items() for r in recs],
        "baseline_stats": baseline_stats, "blind_comparisons": blind,
        "waist_frac_ablation": ablations,
        "mink_mm_gate": {
            "mean": baseline_stats["Mink"]["d_mm"][0],
            "std": baseline_stats["Mink"]["d_mm"][1],
            "pass": abs(baseline_stats["Mink"]["d_mm"][0] - 4.0) <= 0.02,
        },
    }
    _save_checkpoint(path, result)
    print(
        f"  D: Mink dMM={baseline_stats['Mink']['d_mm'][0]:.4f}, "
        f"pp/Kas V7 acc={blind['ppWave_vs_KasnerD']['V7_parity']['accuracy']:.3f}",
        flush=True,
    )
    return result


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (a.std() * b.std())) if a.std() > 0 and b.std() > 0 else 0.0


def _ridge_poly2(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, lam: float = 1e-2) -> np.ndarray:
    mu, sd = Xtr.mean(axis=0, keepdims=True), np.maximum(Xtr.std(axis=0, keepdims=True), 1e-12)
    def basis(X: np.ndarray) -> np.ndarray:
        Z = (X - mu) / sd
        return np.column_stack([
            np.ones(len(Z)), Z[:, 0], Z[:, 1], Z[:, 0] ** 2,
            Z[:, 0] * Z[:, 1], Z[:, 1] ** 2,
        ])
    B = basis(Xtr)
    reg = lam * np.eye(B.shape[1]); reg[0, 0] = 0.0
    coef = np.linalg.solve(B.T @ B + reg, B.T @ ytr)
    return basis(Xte) @ coef


def _ridge_poly1(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, lam: float = 1e-2) -> np.ndarray:
    mu, sd = float(xtr.mean()), max(float(xtr.std()), 1e-12)
    ztr, zte = (xtr - mu) / sd, (xte - mu) / sd
    B = np.column_stack([np.ones(len(ztr)), ztr, ztr**2])
    Bt = np.column_stack([np.ones(len(zte)), zte, zte**2])
    reg = lam * np.eye(3); reg[0, 0] = 0.0
    return Bt @ np.linalg.solve(B.T @ B + reg, B.T @ ytr)


def _prediction_metrics(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    sst = np.maximum(np.sum((y - y.mean(axis=0, keepdims=True)) ** 2, axis=0), 1e-12)
    r2 = 1.0 - np.sum((y - pred) ** 2, axis=0) / sst
    rmse = np.sqrt(np.mean((y - pred) ** 2, axis=0))
    return {
        "alpha_r2": float(r2[0]), "omega_r2": float(r2[1]),
        "alpha_rmse": float(rmse[0]), "omega_rmse": float(rmse[1]),
        "cross_alpha_pred_omega": _safe_corr(pred[:, 0], y[:, 1]),
        "cross_omega_pred_alpha": _safe_corr(pred[:, 1], y[:, 0]),
    }


def _extract_conformal_record(alpha: float, omega: float, seed: int, j: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    D, _coords = sprinkle_conformal_ds_ppwave_4d_chunked(
        15000, alpha=alpha, omega_W=omega, seed=seed, device="cuda"
    )
    t1 = time.perf_counter()
    out = extract_v7_jac_parity_fast(D, waist_frac=0.50, device="cuda")
    t2 = time.perf_counter()
    return {
        "alpha": float(alpha), "omega": float(omega), "seed": int(seed), "j": int(j),
        "features": {key: float(out["features"][key]) for key in FEATURE_KEYS},
        "chain_chi2": float(int(D.sum()) / math.comb(15000, 2)),
        "timing": {"geometry_sec": float(t1 - t0), "feature_sec": float(t2 - t1), "sample_sec": float(t2 - t0)},
    }


def run_module_E() -> Dict[str, Any]:
    path = OUT_DIR / "_checkpoint_moduleE.json"
    if path.exists():
        print("  resumed module E", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    print("=== Module E: n=15000 conformal 3x3 orthogonal decoding ===", flush=True)
    alphas = (0.0, 0.35, 0.55)
    omegas = (0.0, 1.0, 1.3)
    records = []
    for ai, alpha in enumerate(alphas):
        for wi, omega in enumerate(omegas):
            cp = OUT_DIR / f"_checkpoint_E_{alpha:.2f}_{omega:.1f}.json"
            if cp.exists():
                group = json.loads(cp.read_text(encoding="utf-8"))["records"]
                print(f"  resumed E cell {alpha}/{omega} ({len(group)}) ", flush=True)
            else:
                group = []
                for j in range(10):
                    rec = _extract_conformal_record(
                        alpha, omega, 130000 + ai * 1000 + wi * 100 + j, j
                    )
                    group.append(rec)
                    print(f"  E [{alpha}/{omega}] {j+1}/10", flush=True)
                    _save_checkpoint(cp, {"records": group})
            records.extend(group)
    cell_stats = {}
    for alpha in alphas:
        for omega in omegas:
            g = [r for r in records if abs(r["alpha"] - alpha) < 1e-12 and abs(r["omega"] - omega) < 1e-12]
            key = f"a{alpha:.2f}_O{omega:.1f}"
            cell_stats[key] = {
                "alpha": alpha, "omega": omega,
                "chain_chi2": _mean_std([r["chain_chi2"] for r in g]),
                "dipole_cv": _mean_std([r["features"]["dipole_cv"] for r in g]),
                "J3": _mean_std([r["features"]["J3"] for r in g]),
                "petrov_skew": _mean_std([r["features"]["petrov_skew"] for r in g]),
            }
    column_drift = {}
    for omega in omegas:
        means = [cell_stats[f"a{a:.2f}_O{omega:.1f}"]["dipole_cv"][0] for a in alphas]
        column_drift[f"Omega={omega:.1f}"] = {
            "means": means, "relative_drift": float((max(means) - min(means)) / max(np.mean(means), 1e-15)),
        }
    R = np.array([r["chain_chi2"] for r in records])
    W = np.array([r["features"]["dipole_cv"] for r in records])
    Y = np.array([[r["alpha"], r["omega"]] for r in records], dtype=np.float64)
    folds = np.array([int(r["j"]) % 5 for r in records])
    coupled_raw, coupled_perp = np.zeros_like(Y), np.zeros_like(Y)
    orth_raw, orth_perp = np.zeros_like(Y), np.zeros_like(Y)
    for fold in range(5):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        flat = train[np.array([records[i]["omega"] == 0.0 for i in train])]
        slope, intercept = np.polyfit(R[flat], W[flat], 1)
        Wp = W - (slope * R + intercept)
        coupled_raw[test] = _ridge_poly2(np.column_stack([R[train], W[train]]), Y[train], np.column_stack([R[test], W[test]]))
        coupled_perp[test] = _ridge_poly2(np.column_stack([R[train], Wp[train]]), Y[train], np.column_stack([R[test], Wp[test]]))
        ah = _ridge_poly1(R[train], Y[train, 0], R[test])
        orth_raw[test, 0] = ah; orth_perp[test, 0] = ah
        orth_raw[test, 1] = _ridge_poly1(W[train], Y[train, 1], W[test])
        orth_perp[test, 1] = _ridge_poly1(Wp[train], Y[train, 1], Wp[test])
    decoders = {
        "coupled_raw": _prediction_metrics(Y, coupled_raw),
        "orthogonal_raw": _prediction_metrics(Y, orth_raw),
        "orthogonal_W_perp": _prediction_metrics(Y, orth_perp),
    }
    exp09_ref = float(json.loads(
        (ROOT / "results" / "exp09_variance_and_parity_projection" / "summary.json").read_text(encoding="utf-8")
    )["subexperiment_B"]["decoders"]["V7_jac_parity"]["orthogonal_W_perp"]["omega_r2"])
    result = {
        "n": 15000, "samples_per_cell": 10, "records": records,
        "cell_stats": cell_stats, "column_drift": column_drift,
        "decoders": decoders, "exp09_reference_omega_r2": exp09_ref,
    }
    _save_checkpoint(path, result)
    print(
        f"  E: orthogonal_W_perp Omega R2={decoders['orthogonal_W_perp']['omega_r2']:.4f} "
        f"(Exp09={exp09_ref:.4f})",
        flush=True,
    )
    return result


def plot_results(summary: Dict[str, Any], path: Path) -> None:
    m0, A, B = summary["module0"], summary["moduleA"], summary["moduleB"]
    C, D, E = summary["moduleC"], summary["moduleD"], summary["moduleE"]
    fig = plt.figure(figsize=(23.0, 18.5), dpi=300)
    gs = fig.add_gridspec(3, 2, hspace=0.38, wspace=0.25)

    # 1. Continuum eta_Jac versus finite-n family estimates.
    ax1 = fig.add_subplot(gs[0, 0])
    pts = [p for p in m0["points"] if p["kind"] != "Mink"]
    labels = [
        f"pp {p['omega']:.1f}" if p["kind"] == "ppWave" else f"Nar {p['eta0']:.2f}"
        for p in pts
    ]
    vals = [p["eta_jac_cont"][0] for p in pts]
    errs = [p["eta_jac_cont"][1] for p in pts]
    ax1.errorbar(np.arange(len(pts)), vals, yerr=errs, fmt="o", capsize=3, color="#1f77b4", label="N_bg=1e5 continuum")
    ax1.axhline(m0["eta_jac_cont_summary"][0], color="black", ls="--", lw=1.3,
                label=f"continuum mean={m0['eta_jac_cont_summary'][0]:.3f}")
    finite = summary["references"]["exp11_family_eta"]
    ax1.axhline(finite["Nariai"][0], color="#ff7f0e", ls=":", lw=1.4,
                label=f"Exp11 Nariai finite={finite['Nariai'][0]:.3f}")
    ax1.axhline(finite["ppWave"][0], color="#d62728", ls=":", lw=1.4,
                label=f"Exp11 ppWave finite={finite['ppWave'][0]:.3f}")
    ax1.set_xticks(np.arange(len(pts))); ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=7)
    ax1.set_ylabel("eta_Jac = dipole_cv / CV_geom")
    ax1.set_title("1. Zero-noise continuum eta_Jac calibration", fontsize=11)
    ax1.grid(True, alpha=0.25); ax1.legend(fontsize=7)

    # 2. Debiased cubic Petrov J3 with bootstrap CI and exact Kasner curve.
    ax2 = fig.add_subplot(gs[0, 1])
    order = ("Mink", "ppWave_C", "KasnerI_u4", "KasnerI_u2", "KasnerD_u1")
    names = ("Mink", "Type N", "u=4", "u=2", "u=1")
    est = [A["group_stats"][k]["J3_debiased"]["estimate"] for k in order]
    theory = [A["group_stats"][k]["J3_theory"] for k in order]
    loerr = [max(0.0, est[i] - A["group_stats"][k]["J3_debiased"]["ci95"][0]) for i, k in enumerate(order)]
    hierr = [max(0.0, A["group_stats"][k]["J3_debiased"]["ci95"][1] - est[i]) for i, k in enumerate(order)]
    ax2.errorbar(np.arange(len(order)) - 0.08, est, yerr=[loerr, hierr], fmt="o", capsize=4,
                 color="#9467bd", label="J3_debiased (95% CI)")
    ax2.scatter(np.arange(len(order)) + 0.08, theory, marker="D", s=55, color="black", label="exact theory")
    ax2.axhline(0.0, color="gray", lw=0.8)
    ax2.set_xticks(np.arange(len(order))); ax2.set_xticklabels(names)
    ax2.set_ylim(-1.12, 0.25); ax2.set_ylabel("cubic Petrov invariant J3")
    ax2.set_title("2. Debiased cubic Petrov invariant J3 and Kasner circle", fontsize=11)
    ax2.grid(True, alpha=0.25); ax2.legend(fontsize=7, loc="lower right")
    inset2 = ax2.inset_axes([0.58, 0.18, 0.38, 0.38])
    ugrid = np.linspace(1.0, 5.0, 160)
    inset2.plot(ugrid, -3.0 * math.sqrt(3.0) * ugrid * (1.0 + ugrid) / (
        2.0 * (ugrid * ugrid + ugrid + 1.0) ** 1.5
    ), color="black", lw=1.2)
    inset2.scatter([1, 2, 4], A["group_stats"]["KasnerD_u1"]["J3"][0:1] +
                   A["group_stats"]["KasnerI_u2"]["J3"][0:1] +
                   A["group_stats"]["KasnerI_u4"]["J3"][0:1], s=18, color="#9467bd")
    inset2.set_title("Kasner curve", fontsize=7); inset2.tick_params(labelsize=6)

    # 3. Five-point Schwarzschild law and Type-D diagnostics.
    sub3 = gs[1, 0].subgridspec(2, 1, hspace=0.35)
    ax3a = fig.add_subplot(sub3[0, 0])
    ax3b = fig.add_subplot(sub3[1, 0])
    r0s = np.array(B["r0_values"])
    deltas = np.array([B["group_stats"][f"r{r:.2f}"]["Delta_Weyl"] for r in r0s])
    ax3a.loglog(r0s, deltas, "o-", color="#1f77b4", label="observed Delta_Weyl")
    fit = B["fits"]["power"]
    ax3a.loglog(r0s, fit["prefactor"] * r0s ** (-fit["p"]), "--", color="black",
                label=f"fit p={fit['p']:.3f}")
    ref_scale = deltas[0] / r0s[0] ** -3.0
    ax3a.loglog(r0s, ref_scale * r0s ** -3.0, ":", color="#d62728", lw=1.5, label="theory r^-3")
    ax3a.set_ylabel("Delta_Weyl"); ax3a.grid(True, alpha=0.25); ax3a.legend(fontsize=7)
    ax3a.set_title("3. 5-point positive Schwarzschild M/r^3 law", fontsize=11)
    j3 = np.array([B["group_stats"][f"r{r:.2f}"]["J3_debiased"]["estimate"] for r in r0s])
    ax3b.plot(r0s, j3, "s-", color="#9467bd", label="J3_debiased (CI in report)")
    ax3b.set_ylabel("J3_debiased", color="#9467bd"); ax3b.set_ylim(-2.5, 0.2)
    ax3b2 = ax3b.twinx()
    v3 = [B["group_stats"][f"r{r:.2f}"]["v3_dr"][0] for r in r0s]
    ax3b2.plot(r0s, v3, "o--", color="#2ca02c", label="v3 radial lock")
    ax3b2.set_ylabel("abs(corr(v3, dr))", color="#2ca02c"); ax3b2.set_ylim(0.0, 1.0)
    ax3b.set_xlabel("areal center radius r0"); ax3b.grid(True, alpha=0.25)

    # 4. Lorentz boost invariance and Doppler scaling.
    ax4 = fig.add_subplot(gs[1, 1])
    dr = C["pp_doppler"]
    etas = np.array([x["eta_boost"] for x in dr])
    dobs = np.array([x["Delta_Weyl"] for x in dr])
    dpred = np.array([x["prediction"] for x in dr])
    ax4.semilogy(etas, dobs, "o-", color="#d62728", label="boosted ppWave observed")
    ax4.semilogy(etas, dpred, "s--", color="black", label="eta_cont * CV_geom(Omega_eff)")
    ref = dobs[2]
    ax4.semilogy(etas, ref * np.exp(2.0 * etas), ":", color="#1f77b4", label="exp(2 eta) reference")
    slope = C["log_delta_vs_eta"]["slope"]
    ax4.set_xlabel("boost rapidity eta_b"); ax4.set_ylabel("Delta_Weyl")
    ax4.set_title(f"4. Lorentz-boost Doppler law (log slope={slope:.3f})", fontsize=11)
    ax4.grid(True, alpha=0.25); ax4.legend(fontsize=7)
    p_text = "\n".join(
        f"Mink ANOVA p({k})={C['mink_anova'][k]['p_value']:.3g}"
        for k in ("chain_chi2", "dipole_cv", "J3")
    )
    ax4.text(0.03, 0.05, p_text, transform=ax4.transAxes, fontsize=7,
             bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})

    # 5. Waist-fraction ablation and baseline sensitivity.
    sub5 = gs[2, 0].subgridspec(2, 1, hspace=0.48)
    ax5a = fig.add_subplot(sub5[0, 0])
    ax5b = fig.add_subplot(sub5[1, 0])
    ab = D["waist_frac_ablation"]
    fracs = [x["waist_frac"] for x in ab]
    ax5a.plot(fracs, [x["SNR_pp_vs_Mink"] for x in ab], "o-", label="SNR ppWave/Mink")
    ax5a.plot(fracs, [x["SNR_Schw_vs_Mink"] for x in ab], "s-", label="SNR Schwarz/Mink")
    ax5a.plot(fracs, [x["pp_vs_KasnerD_J3_acc"] for x in ab], "^--", label="pp/Kas J3 acc")
    ax5a.plot(fracs, [x["pp_vs_KasnerD_petrov_acc"] for x in ab], "D--", label="pp/Kas petrov acc")
    ax5a.set_xlabel("waist_frac"); ax5a.set_ylabel("SNR / accuracy"); ax5a.set_ylim(0.0, None)
    ax5a.grid(True, alpha=0.25); ax5a.legend(fontsize=6.5, ncol=2)
    ax5a.set_title("5. waist_frac ablation and CST baselines", fontsize=11)
    set_order = ("Eichhorn4", "dMM_SBD", "V7_parity")
    xp = np.arange(len(set_order))
    width = 0.35
    b1 = [D["blind_comparisons"]["ppWave_vs_KasnerD"][s]["accuracy"] for s in set_order]
    b2 = [D["blind_comparisons"]["Mink_vs_Schwarzschild"][s]["accuracy"] for s in set_order]
    ax5b.bar(xp - width / 2, b1, width, label="ppWave vs KasnerD")
    ax5b.bar(xp + width / 2, b2, width, label="Mink vs Schwarzschild")
    ax5b.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax5b.set_xticks(xp); ax5b.set_xticklabels(set_order); ax5b.set_ylabel("5-fold accuracy"); ax5b.set_ylim(0, 1)
    ax5b.legend(fontsize=7); ax5b.grid(True, axis="y", alpha=0.25)

    # 6. n=15000 conformal 3x3 orthogonal phase-space grid.
    ax6 = fig.add_subplot(gs[2, 1])
    alphas = (0.0, 0.35, 0.55); omegas = (0.0, 1.0, 1.3)
    mat = np.array([[
        E["cell_stats"][f"a{a:.2f}_O{o:.1f}"]["dipole_cv"][0] for o in omegas
    ] for a in alphas])
    im = ax6.imshow(mat, origin="lower", aspect="auto", cmap="viridis")
    ax6.set_xticks(np.arange(3)); ax6.set_xticklabels([str(x) for x in omegas])
    ax6.set_yticks(np.arange(3)); ax6.set_yticklabels([str(x) for x in alphas])
    ax6.set_xlabel("Omega_W"); ax6.set_ylabel("conformal alpha")
    for i in range(3):
        for j in range(3):
            ax6.text(j, i, f"{mat[i, j]:.4f}", ha="center", va="center", fontsize=8,
                     color="white" if mat[i, j] < mat.mean() else "black")
    dec = E["decoders"]["orthogonal_W_perp"]
    ax6.set_title(
        f"6. n=15000 conformal decode: R2(O)={dec['omega_r2']:.3f}, "
        f"Exp09={E['exp09_reference_omega_r2']:.3f}",
        fontsize=10,
    )
    fig.colorbar(im, ax=ax6, fraction=0.046, pad=0.04, label="V7 dipole_cv")

    fig.suptitle(
        "Exp 12: Binet BVP, continuum eta_Jac, cubic Petrov J3, 5-point Schwarzschild law, "
        "boost Doppler, CST/Eichhorn baselines, and conformal closure",
        fontsize=14, fontweight="bold",
    )
    fig.subplots_adjust(left=0.055, right=0.975, top=0.94, bottom=0.06)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _recorded_elapsed(summary: Dict[str, Any]) -> float:
    total = 0.0
    total += sum(r.get("elapsed_sec", 0.0) for p in summary["module0"]["points"] for r in p["records"])
    for key in ("moduleA", "moduleB", "moduleE"):
        total += sum(r.get("timing", {}).get("sample_sec", 0.0) for r in summary[key].get("records", []))
    total += sum(r.get("timing", {}).get("sample_sec", 0.0) for r in summary["moduleC"].get("mink_groups", []))
    total += sum(r.get("timing", {}).get("sample_sec", 0.0) for r in summary["moduleC"].get("pp_records", []))
    total += sum(r.get("timing", {}).get("total_sec", 0.0) for r in summary["moduleD"].get("records", []))
    return float(total + summary["module0"]["audit"].get("elapsed_sec", 0.0))


def update_research_log(summary: Dict[str, Any]) -> None:
    m0, A, B = summary["module0"], summary["moduleA"], summary["moduleB"]
    C, D, E = summary["moduleC"], summary["moduleD"], summary["moduleE"]
    section = "\n".join([
        LOG_MARKER,
        "### Exp 12 — 投稿前审稿人防弹实验：Binet BVP、连续 eta、J3、5 点史瓦西、Boost 与 CST/Eichhorn 基线",
        "",
        "- 完整战报：`reports/exp12_report.md`；原始数据：`results/exp12_referee_proofing_closure/summary.json`。",
        f"- Binet 独立审计：50 对最大相对误差 {m0['audit']['max_relative_error']:.3e}；首次积分涨落 "
        f"{m0['audit']['max_first_integral_fluctuation']:.3e}。",
        f"- 连续极限：eta_Jac^cont={m0['eta_jac_cont_summary'][0]:.4f}+/-{m0['eta_jac_cont_summary'][1]:.4f}；"
        f"Mink CV={m0['points'][0]['dipole_cv_cont'][0]:.4f}。",
        f"- J3 去偏：u=4={A['group_stats']['KasnerI_u4']['J3_debiased']['estimate']:.4f}，"
        f"u=2={A['group_stats']['KasnerI_u2']['J3_debiased']['estimate']:.4f}，"
        f"u=1={A['group_stats']['KasnerD_u1']['J3_debiased']['estimate']:.4f}。",
        f"- 史瓦西 5 点：p={B['fits']['power']['p']:.4f}，R2={B['fits']['power']['r2']:.4f}；"
        f"对 CV_geom 过原点 R2={B['fits']['CV_geom_origin']['r2']:.4f}。",
        f"- Boost：Mink ANOVA p(dip)={C['mink_anova']['dipole_cv']['p_value']:.4g}；"
        f"ppWave Doppler 对数斜率={C['log_delta_vs_eta']['slope']:.4f}（理论 2）。",
        f"- CST/Eichhorn：Mink d_MM={D['baseline_stats']['Mink']['d_mm'][0]:.4f}；"
        f"ppWave/KasnerD V7 盲测={100*D['blind_comparisons']['ppWave_vs_KasnerD']['V7_parity']['accuracy']:.3f}%。",
        f"- 共形 3×3：n=15000 orthogonal_W_perp Omega R2={E['decoders']['orthogonal_W_perp']['omega_r2']:.4f}"
        f"（Exp09={E['exp09_reference_omega_r2']:.4f}）。",
        f"- 累计样本计算耗时 {summary['elapsed_sec']:.1f} s；显存峰值 {summary['peak_gpu_memory_gb']:.3f} GB。",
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    module0 = run_module0()
    moduleA = run_module_A()
    moduleB = run_module_B(moduleA)
    moduleC = run_module_C(module0)
    moduleD = run_module_D()
    moduleE = run_module_E()
    exp11 = json.loads((ROOT / "results" / "exp11_analytic_theory_and_closure" / "summary.json").read_text(encoding="utf-8"))
    references = {
        "exp11_family_eta": {
            k: v["eta_jac"] for k, v in exp11["subexperiment_A"]["family_eta_summary"].items()
        },
        "exp09_conformal_omega_r2": moduleE["exp09_reference_omega_r2"],
    }
    summary: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "configs": {
            "N_bg": 100000, "M_w": 2500, "n_A": 15000, "n_B": 15000,
            "n_C": 10000, "n_D": 10000, "n_E": 15000,
        },
        "module0": module0, "moduleA": moduleA, "moduleB": moduleB,
        "moduleC": moduleC, "moduleD": moduleD, "moduleE": moduleE,
        "references": references,
        "peak_gpu_memory_gb": float(torch.cuda.max_memory_allocated() / (1024.0**3)),
    }
    summary["elapsed_sec"] = _recorded_elapsed(summary)
    _validate_finite(summary)
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(summary, OUT_DIR / "exp12_referee_proofing_master.png")
    update_research_log(summary)
    for checkpoint in OUT_DIR.glob("_checkpoint_*.json"):
        checkpoint.unlink()
    print(
        f"Exp 12 complete: elapsed={summary['elapsed_sec']:.1f}s, "
        f"peak={summary['peak_gpu_memory_gb']:.3f}GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
