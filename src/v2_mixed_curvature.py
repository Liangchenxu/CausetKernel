"""Sampling and V7 shell observables for static spherical mixed-curvature metrics."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from scipy.linalg import eigh as dense_eigh
from scipy.optimize import brentq
from scipy.stats import qmc

from src.v2_spherical_metrics import (
    _horizon_brackets,
    _static_spherical_optical_solve_batch,
    metric_f_numpy,
    metric_f_torch,
    static_spherical_diamond_geometry,
    static_spherical_optical_distance,
)
from src.weyl_probes import (
    _petrov_metrics,
    cubic_petrov_invariants,
    parity_project_gram,
)


FEATURE_KEYS = ("dipole_cv", "petrov_skew", "J3", "I2", "I3", "split13", "log_gap_ratio")


def _mean_std(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    return [float(arr.mean()), float(arr.std(ddof=0))]


def _union_jaccard(X: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    inter = X @ X.t()
    union = sizes[:, None] + sizes[None, :] - inter
    out = inter / torch.clamp(union, min=1.0)
    return 0.5 * (out + out.t())


def _metrics_from_kernel(
    S: torch.Tensor, tau: np.ndarray, u_rad: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray]:
    G = parity_project_gram(S, tau, u_rad, mode="parity_full", precision="float64")
    m = int(G.shape[0])
    G_np = G.cpu().numpy().astype(np.float64, copy=True)
    vals, _ = dense_eigh(G_np, subset_by_index=[m - 6, m - 1], driver="evr")
    vals = vals[::-1].copy()
    metrics = _petrov_metrics(vals[:3])
    metrics.update(cubic_petrov_invariants(vals[:3]))
    return {k: float(v) for k, v in metrics.items()}, vals


def _chord_optical_length(
    x1: torch.Tensor,
    x2: torch.Tensor,
    M: float,
    Q: float,
    Lambda: float,
    gl_order: int = 32,
) -> torch.Tensor:
    nodes, weights = np.polynomial.legendre.leggauss(int(gl_order))
    s = torch.as_tensor(0.5 * (nodes + 1.0), dtype=torch.float64, device=x1.device)
    w = torch.as_tensor(0.5 * weights, dtype=torch.float64, device=x1.device)
    dx = x2 - x1
    q = x1[:, None, :] + s[None, :, None] * dx[:, None, :]
    p = dx[:, None, :].expand_as(q)
    r = torch.linalg.vector_norm(q, dim=-1)
    safe_r = torch.clamp_min(r, 1.0e-14)
    u = torch.sum(q * p, dim=-1) / safe_r
    p2 = torch.sum(p * p, dim=-1)
    v2 = torch.clamp_min(p2 - u * u, 0.0)
    f = 1.0 - 2.0 * M / safe_r + Q * Q / (safe_r * safe_r) - Lambda * safe_r * safe_r / 3.0
    safe_f = torch.clamp_min(f, 1.0e-14)
    integrand = torch.sqrt(torch.clamp_min(
        v2 / safe_f + (u * u) / (safe_f * safe_f), 0.0
    ))
    energy = torch.sum(w[None, :] * integrand, dim=1)
    valid = torch.all(f > 1.0e-12, dim=1) & torch.all(r > 1.0e-12, dim=1)
    return torch.where(valid, energy, torch.full_like(energy, float("inf")))


def static_spherical_cone_batch(
    S_t: torch.Tensor,
    S_xyz: torch.Tensor,
    bg_t: torch.Tensor,
    bg_xyz: torch.Tensor,
    M: float,
    Q: float,
    Lambda: float,
    which: str = "union",
) -> torch.Tensor:
    """Exact 20x64 causal cones in areal coordinates with safe pruning."""
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = S_t.device
    n_s = int(S_t.shape[0])
    out = torch.empty((n_s, int(bg_t.shape[0])), dtype=torch.bool, device=dev)
    if M == 0.0 and Q == 0.0 and Lambda == 0.0:
        for start in range(0, n_s, 64):
            stop = min(start + 64, n_s)
            dt = S_t[start:stop, None] - bg_t[None, :]
            euclid = torch.linalg.vector_norm(
                S_xyz[start:stop, None, :] - bg_xyz[None, :, :], dim=-1
            )
            causal = torch.abs(dt) >= euclid
            if which == "past":
                out[start:stop] = (dt > 0.0) & causal
            elif which == "future":
                out[start:stop] = (dt < 0.0) & causal
            else:
                out[start:stop] = causal
        return out

    # All experiment regimes satisfy 0 < f(r) <= 1 in the sampled domain.
    r_s = torch.linalg.vector_norm(S_xyz, dim=1)
    r_b = torch.linalg.vector_norm(bg_xyz, dim=1)
    f_s = 1.0 - 2.0 * M / r_s + Q * Q / (r_s * r_s) - Lambda * r_s * r_s / 3.0
    f_b = 1.0 - 2.0 * M / r_b + Q * Q / (r_b * r_b) - Lambda * r_b * r_b / 3.0
    f_max = float(torch.maximum(f_s.max(), f_b.max()).item())
    euclid_prune = bool(f_max <= 1.0 + 1.0e-10)

    for start in range(0, n_s, 32):
        stop = min(start + 32, n_s)
        dt = S_t[start:stop, None] - bg_t[None, :]
        absdt = torch.abs(dt)
        euclid = torch.linalg.vector_norm(
            S_xyz[start:stop, None, :] - bg_xyz[None, :, :], dim=-1
        )
        possible = absdt > 0.0
        if euclid_prune:
            possible &= absdt >= euclid
        causal = torch.zeros_like(possible)
        si, bi = torch.nonzero(possible, as_tuple=True)
        if si.numel():
            block_s = S_xyz[start:stop]
            certified = torch.zeros(si.numel(), dtype=torch.bool, device=dev)
            for p in range(0, si.numel(), 32768):
                q = min(p + 32768, si.numel())
                chord = _chord_optical_length(
                    block_s[si[p:q]], bg_xyz[bi[p:q]], M, Q, Lambda
                )
                # Conservative quadrature margin: any borderline pair goes to exact solve.
                certified[p:q] = absdt[si[p:q], bi[p:q]] >= chord * (1.0 + 1.0e-8)
            if bool(certified.any().item()):
                causal[si[certified], bi[certified]] = True
            remain = ~certified
            if bool(remain.any().item()):
                rs, rb, rdt = si[remain], bi[remain], absdt[si[remain], bi[remain]]
                for p in range(0, rs.numel(), 16384):
                    q = min(p + 16384, rs.numel())
                    count = q - p
                    dist = _static_spherical_optical_solve_batch(
                        block_s[rs[p:q]], bg_xyz[rb[p:q]],
                        torch.full((count,), M, dtype=torch.float64, device=dev),
                        torch.full((count,), Q, dtype=torch.float64, device=dev),
                        torch.full((count,), Lambda, dtype=torch.float64, device=dev),
                    )[0]
                    exact = rdt[p:q] >= dist
                    if bool(exact.any().item()):
                        causal[rs[p:q][exact], rb[p:q][exact]] = True
        if which == "past":
            out[start:stop] = (dt > 0.0) & causal
        elif which == "future":
            out[start:stop] = (dt < 0.0) & causal
        else:
            out[start:stop] = causal
    return out


def sample_static_spherical_diamond(
    n_bg: int,
    M: float,
    Q: float,
    Lambda: float,
    r0: float,
    tau_half: float,
    seed: int,
    audit_count: int = 200,
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Volume-uniform causal-diamond sample in areal coordinates via 4D Sobol."""
    geom = static_spherical_diamond_geometry(r0, tau_half, M, Q, Lambda)
    dt = float(geom["dt"])
    half_x = float(geom["half_x"])
    half_t = float(geom["half_transverse"])
    r_black = geom["r_black_horizon"]
    r_cosmo = geom["r_cosmological_horizon"]
    lo_r = (float(r_black) + 1.0e-8) if r_black is not None else 1.0e-8
    hi_r = (float(r_cosmo) - 1.0e-8) if r_cosmo is not None else float("inf")
    sobol = qmc.Sobol(d=4, scramble=True, seed=int(seed))
    center = np.asarray([[r0, 0.0, 0.0]], dtype=np.float64)
    chunks: list[np.ndarray] = []
    have = 0
    while have < int(n_bg):
        need = max(4096, 4 * (int(n_bg) - int(have)))
        batch_size = 1 << max(12, (need - 1).bit_length())
        q = sobol.random(batch_size)
        t = (2.0 * q[:, 0] - 1.0) * dt
        x = r0 + (2.0 * q[:, 1] - 1.0) * half_x
        y = (2.0 * q[:, 2] - 1.0) * half_t
        z = (2.0 * q[:, 3] - 1.0) * half_t
        r = np.sqrt(x * x + y * y + z * z)
        domain = (r > lo_r) & (r < hi_r)
        if not bool(domain.any()):
            continue
        t_d, x_d, y_d, z_d = t[domain], x[domain], y[domain], z[domain]
        xyz_d = np.column_stack([x_d, y_d, z_d])
        euclid = np.linalg.norm(xyz_d - center, axis=1)
        pre = np.abs(t_d) + euclid <= dt
        if not bool(pre.any()):
            continue
        t_p, xyz_p = t_d[pre], xyz_d[pre]
        if M == 0.0 and Q == 0.0 and Lambda == 0.0:
            dist = np.linalg.norm(xyz_p - center, axis=1)
        else:
            centers = np.broadcast_to(center, (t_p.size, 3)).copy()
            dist = np.asarray(
                static_spherical_optical_distance(
                    centers, xyz_p, M=M, Q=Q, Lambda=Lambda,
                    device="cuda" if torch.cuda.is_available() else "cpu",
                ),
                dtype=np.float64,
            )
        accept = np.isfinite(dist) & (np.abs(t_p) + dist <= dt)
        if bool(accept.any()):
            pts = np.column_stack([t_p[accept], xyz_p[accept]])
            chunks.append(pts)
            have += int(pts.shape[0])
    points = np.concatenate(chunks, axis=0)[: int(n_bg)]

    rng = np.random.default_rng(int(seed) + 200000)
    n_checked = min(int(audit_count), int(points.shape[0]))
    take = rng.choice(int(points.shape[0]), size=n_checked, replace=False)
    chosen = points[take]
    if M == 0.0 and Q == 0.0 and Lambda == 0.0:
        dist = np.linalg.norm(chosen[:, 1:4] - center, axis=1)
    else:
        centers = np.broadcast_to(center, (n_checked, 3)).copy()
        dist = np.asarray(
            static_spherical_optical_distance(
                centers, chosen[:, 1:4], M=M, Q=Q, Lambda=Lambda,
                device="cuda" if torch.cuda.is_available() else "cpu",
            ),
            dtype=np.float64,
        )
    occupied = np.abs(chosen[:, 0]) + dist
    excess = occupied - dt
    violations = int(np.count_nonzero(excess > 5.0e-13))
    audit = {
        "checked": int(n_checked),
        "violations": violations,
        "tolerance_sec": 5.0e-13,
        "max_excess_sec": float(max(0.0, excess.max())) if n_checked else 0.0,
        "max_occupied_over_dt": float(occupied.max() / dt) if n_checked else 0.0,
        "exact_solver": "20 modes x 64 GL points (general static spherical)",
    }
    return points, geom, audit


def _proper_radial_distance(
    r_a: float, r_b: float, M: float, Q: float, Lambda: float,
) -> float:
    from scipy.integrate import quad
    a, b = sorted((float(r_a), float(r_b)))
    val, _ = quad(
        lambda r: 1.0 / math.sqrt(max(float(metric_f_numpy(r, M, Q, Lambda)), 1.0e-14)),
        a, b, epsabs=2.0e-13, epsrel=2.0e-13, limit=200,
    )
    return float(val)


def _transverse_proper_length(
    geom: Dict[str, Any], M: float, Q: float, Lambda: float,
) -> float:
    r0 = float(geom["r0"])
    dt = float(geom["dt"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    center = torch.tensor([[r0, 0.0, 0.0]], dtype=torch.float64, device=dev)

    def opt_at(lam: float) -> float:
        endpoint = torch.tensor([[r0, float(lam), 0.0]], dtype=torch.float64, device=dev)
        return float(static_spherical_optical_distance(
            center, endpoint, M=M, Q=Q, Lambda=Lambda, device=str(dev)
        ).item())

    hi = max(dt, 1.0)
    while opt_at(hi) < dt:
        hi *= 2.0
    lam = brentq(lambda x: opt_at(x) - dt, 1.0e-12, hi, xtol=1.0e-13, rtol=1.0e-13)
    endpoint = torch.tensor([[r0, float(lam), 0.0]], dtype=torch.float64, device=dev)
    _energy, c, e2, L_chord, s_nodes, weights, sin_mat, cos_mat, mode_k = (
        _static_spherical_optical_solve_batch(
            center, endpoint,
            torch.tensor([M], dtype=torch.float64, device=dev),
            torch.tensor([Q], dtype=torch.float64, device=dev),
            torch.tensor([Lambda], dtype=torch.float64, device=dev),
        )
    )
    dx = endpoint - center
    E = c @ sin_mat.t()
    Ep = (c * mode_k[None, :]) @ cos_mat.t()
    q = center[:, None, :] + s_nodes[None, :, None] * dx[:, None, :] + (L_chord[:, None] * E)[:, :, None] * e2[:, None, :]
    p = dx[:, None, :] + (L_chord[:, None] * Ep)[:, :, None] * e2[:, None, :]
    r = torch.linalg.vector_norm(q, dim=-1)
    rdot = torch.sum(q * p, dim=-1) / r
    p2 = torch.sum(p * p, dim=-1)
    f = metric_f_torch(
        r,
        torch.tensor([[M]], dtype=torch.float64, device=dev),
        torch.tensor([[Q]], dtype=torch.float64, device=dev),
        torch.tensor([[Lambda]], dtype=torch.float64, device=dev),
    )
    proper_speed = torch.sqrt(torch.clamp_min(rdot * rdot / f + (p2 - rdot * rdot), 0.0))
    return float(torch.sum(weights * proper_speed).item())


def static_spherical_waist_geometry(
    r0: float, tau_half: float, M: float, Q: float, Lambda: float,
) -> Dict[str, Any]:
    geom = static_spherical_diamond_geometry(r0, tau_half, M, Q, Lambda)
    radial = 0.5 * (
        _proper_radial_distance(geom["r_min"], r0, M, Q, Lambda)
        + _proper_radial_distance(r0, geom["r_max"], M, Q, Lambda)
    )
    transverse = _transverse_proper_length(geom, M, Q, Lambda)
    axes = np.array([radial, transverse, transverse], dtype=np.float64)
    axes_sq = axes * axes
    cv_geom = float(np.std(axes_sq) / np.mean(axes_sq))
    weyl_amp = float(M / (r0 ** 3) - (Q * Q) / (r0 ** 4))
    weak_axes_sq = 1.0 + (float(tau_half) ** 2 / 3.0) * np.array(
        [-2.0 * weyl_amp, weyl_amp, weyl_amp], dtype=np.float64
    )
    cv_geom_weyl_weak = float(np.std(weak_axes_sq) / max(np.mean(weak_axes_sq), 1.0e-15))
    return {
        **geom,
        "L_radial": float(radial),
        "L_transverse": float(transverse),
        "cv_geom": cv_geom,
        "cv_geom_weyl_weak": cv_geom_weyl_weak,
        "weyl_amplitude": weyl_amp,
        "ricci_scalar": float(4.0 * Lambda),
        "traceless_ricci_scale": float(Q * Q / (r0 ** 4)),
    }


def static_spherical_waist_geometry_batch(
    specs: list[Tuple[float, float, float, float]],
    tau_half: float,
) -> list[Dict[str, Any]]:
    """Vectorized deterministic optical-waist geometry for many (M,Q,Lambda,r0)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    geoms = [
        static_spherical_diamond_geometry(r0, tau_half, M, Q, Lambda)
        for M, Q, Lambda, r0 in specs
    ]
    batch = len(specs)
    Mv = torch.tensor([x[0] for x in specs], dtype=torch.float64, device=dev)
    Qv = torch.tensor([x[1] for x in specs], dtype=torch.float64, device=dev)
    Lv = torch.tensor([x[2] for x in specs], dtype=torch.float64, device=dev)
    r0v = torch.tensor([x[3] for x in specs], dtype=torch.float64, device=dev)
    dtv = torch.tensor([g["dt"] for g in geoms], dtype=torch.float64, device=dev)
    zeros = torch.zeros(batch, dtype=torch.float64, device=dev)
    centers = torch.stack([r0v, zeros, zeros], dim=1)

    def endpoints(lam: torch.Tensor) -> torch.Tensor:
        return torch.stack([r0v, lam, zeros], dim=1)

    def distances(lam: torch.Tensor) -> torch.Tensor:
        return _static_spherical_optical_solve_batch(
            centers, endpoints(lam), Mv, Qv, Lv
        )[0]

    lam_lo = torch.full((batch,), 1.0e-10, dtype=torch.float64, device=dev)
    lam_hi = 2.0 * dtv
    f_lo = distances(lam_lo) - dtv
    f_hi = distances(lam_hi) - dtv
    if bool((f_lo >= 0.0).any().item()) or bool((f_hi <= 0.0).any().item()):
        raise RuntimeError("failed to bracket transverse optical waist root")
    lam = dtv * torch.sqrt(torch.tensor(
        [g["f0"] for g in geoms], dtype=torch.float64, device=dev
    ))
    for _ in range(24):
        lam = lam_lo - f_lo * (lam_hi - lam_lo) / (f_hi - f_lo)
        lam = torch.maximum(
            torch.full_like(lam, 1.0e-10), torch.minimum(lam, 2.0 * dtv)
        )
        f_mid = distances(lam) - dtv
        update_lo = f_mid < 0.0
        lam_lo = torch.where(update_lo, lam, lam_lo)
        f_lo = torch.where(update_lo, f_mid, f_lo)
        lam_hi = torch.where(~update_lo, lam, lam_hi)
        f_hi = torch.where(~update_lo, f_mid, f_hi)
        if bool((torch.abs(f_mid) < 1.0e-12).all().item()):
            break
    endpoint = endpoints(lam)
    _energy, c, e2, L_chord, s_nodes, weights, sin_mat, cos_mat, mode_k = (
        _static_spherical_optical_solve_batch(centers, endpoint, Mv, Qv, Lv)
    )
    dx = endpoint - centers
    E = c @ sin_mat.t()
    Ep = (c * mode_k[None, :]) @ cos_mat.t()
    q = centers[:, None, :] + s_nodes[None, :, None] * dx[:, None, :] + (L_chord[:, None] * E)[:, :, None] * e2[:, None, :]
    p = dx[:, None, :] + (L_chord[:, None] * Ep)[:, :, None] * e2[:, None, :]
    r = torch.linalg.vector_norm(q, dim=-1)
    rdot = torch.sum(q * p, dim=-1) / r
    p2 = torch.sum(p * p, dim=-1)
    f = metric_f_torch(r, Mv[:, None], Qv[:, None], Lv[:, None])
    proper_speed = torch.sqrt(torch.clamp_min(rdot * rdot / f + (p2 - rdot * rdot), 0.0))
    transverse = torch.sum(weights[None, :] * proper_speed, dim=1).cpu().numpy()
    out: list[Dict[str, Any]] = []
    for index, ((M, Q, Lambda, r0), geom) in enumerate(zip(specs, geoms)):
        radial = 0.5 * (
            _proper_radial_distance(geom["r_min"], r0, M, Q, Lambda)
            + _proper_radial_distance(r0, geom["r_max"], M, Q, Lambda)
        )
        trans = float(transverse[index])
        axes = np.array([radial, trans, trans], dtype=np.float64)
        axes_sq = axes * axes
        cv_geom = float(np.std(axes_sq) / np.mean(axes_sq))
        weyl_amp = float(M / (r0 ** 3) - (Q * Q) / (r0 ** 4))
        weak_axes_sq = 1.0 + (float(tau_half) ** 2 / 3.0) * np.array(
            [-2.0 * weyl_amp, weyl_amp, weyl_amp], dtype=np.float64
        )
        cv_geom_weyl_weak = float(np.std(weak_axes_sq) / max(np.mean(weak_axes_sq), 1.0e-15))
        out.append({
            **geom,
            "L_radial": float(radial),
            "L_transverse": trans,
            "cv_geom": cv_geom,
            "cv_geom_weyl_weak": cv_geom_weyl_weak,
            "weyl_amplitude": weyl_amp,
            "ricci_scalar": float(4.0 * Lambda),
            "traceless_ricci_scale": float(Q * Q / (r0 ** 4)),
        })
    return out


def static_spherical_continuum_record(
    M: float,
    Q: float,
    Lambda: float,
    r0: float,
    tau_half: float,
    seed: int,
    n_bg: int = 6000,
    m_w: int = 1500,
) -> Dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.perf_counter()
    bg, geom, audit = sample_static_spherical_diamond(
        n_bg, M, Q, Lambda, r0, tau_half, seed
    )
    waist_geom = static_spherical_waist_geometry(r0, tau_half, M, Q, Lambda)
    bg_t = torch.as_tensor(bg[:, 0], dtype=torch.float64, device=dev)
    bg_xyz = torch.as_tensor(bg[:, 1:4], dtype=torch.float64, device=dev)
    n_take = min(int(m_w), int(bg.shape[0]))
    pool_size = min(2 * n_take, int(bg.shape[0]))
    pool_t = bg_t[:pool_size]
    pool_xyz = bg_xyz[:pool_size]
    causal = static_spherical_cone_batch(
        pool_t, pool_xyz, bg_t, bg_xyz, M, Q, Lambda, which="union"
    )
    signed_dt = pool_t[:, None] - bg_t[None, :]
    P = causal & (signed_dt > 0.0)
    F = causal & (signed_dt < 0.0)
    del causal, signed_dt
    p_pool = P.sum(dim=1).to(torch.float64).cpu().numpy()
    f_pool = F.sum(dim=1).to(torch.float64).cpu().numpy()
    p4_pool = np.power(np.clip(p_pool, 1.0e-15, None), 0.25)
    f4_pool = np.power(np.clip(f_pool, 1.0e-15, None), 0.25)
    tau_pool = np.divide(
        p4_pool, p4_pool + f4_pool,
        out=np.zeros_like(p4_pool), where=(p4_pool + f4_pool) > 0.0,
    )
    waist_sel = np.argsort(np.abs(tau_pool - 0.5), kind="stable")[:n_take]
    sel_t = torch.as_tensor(waist_sel, dtype=torch.int64, device=dev)
    P = P.index_select(0, sel_t)
    F = F.index_select(0, sel_t)
    ps = P.sum(dim=1).to(torch.float32)
    fs = F.sum(dim=1).to(torch.float32)
    U = P | F
    del P, F
    us = U.sum(dim=1).to(torch.float32)
    S = _union_jaccard(U.float(), us)
    del U
    p4 = np.power(np.clip(ps.cpu().numpy(), 1.0e-15, None), 0.25)
    f4 = np.power(np.clip(fs.cpu().numpy(), 1.0e-15, None), 0.25)
    tau_sub = p4 / (p4 + f4)
    prod = np.power(np.clip(ps.cpu().numpy() * fs.cpu().numpy(), 0.0, None), 0.25)
    u_rad_sub = 1.0 - prod / max(float(prod.max()), 1.0e-12)
    dm, mu = _metrics_from_kernel(S, tau_sub, u_rad_sub)
    return {
        "kind": "StaticSpherical",
        "M": float(M),
        "Q": float(Q),
        "Lambda": float(Lambda),
        "r0": float(r0),
        "tau_half": float(tau_half),
        "seed": int(seed),
        "N_bg": int(n_bg),
        "M_w": int(n_take),
        "diamond_audit": audit,
        "sampling_box": geom,
        "waist_geometry": waist_geom,
        "features": {k: float(dm[k]) for k in FEATURE_KEYS},
        "mu": [float(x) for x in mu[:6]],
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def static_spherical_causal_matrix(
    points: np.ndarray,
    M: float,
    Q: float,
    Lambda: float,
) -> np.ndarray:
    order = np.argsort(points[:, 0], kind="stable")
    pts = points[order]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = torch.as_tensor(pts[:, 0], dtype=torch.float64, device=dev)
    xyz = torch.as_tensor(pts[:, 1:4], dtype=torch.float64, device=dev)
    causal = static_spherical_cone_batch(t, xyz, t, xyz, M, Q, Lambda, which="union")
    oriented = causal & (t[:, None] < t[None, :])
    return oriented.cpu().numpy().astype(bool, copy=True)
