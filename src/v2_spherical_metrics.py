"""General static spherical optical geometry for v2 non-vacuum audits.

The metric is expressed in areal coordinates as

    ds^2 = -f(r) dt^2 + f(r)^(-1) dr^2 + r^2 dOmega^2,
    f(r) = 1 - 2M/r + Q^2/r^2 - Lambda*r^2/3.

The existing Schwarzschild functions in ``src.curved_sprinkling`` are left
unchanged.  This module provides a separate vectorized 20-mode x 64-point
FP64 variational optical solver and an independent equatorial Binet solver
for Schwarzschild-de Sitter and Reissner-Nordstrom geometries.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from scipy.integrate import quad
from scipy.integrate import solve_bvp
from scipy.optimize import brentq


def metric_f_numpy(
    r: Any, M: float = 1.0, Q: float = 0.0, Lambda: float = 0.0,
) -> np.ndarray:
    ra = np.asarray(r, dtype=np.float64)
    return 1.0 - 2.0 * M / ra + Q * Q / (ra * ra) - Lambda * ra * ra / 3.0


def metric_f_torch(
    r: torch.Tensor, M: torch.Tensor, Q: torch.Tensor, Lambda: torch.Tensor,
) -> torch.Tensor:
    return 1.0 - 2.0 * M / r + Q * Q / (r * r) - Lambda * r * r / 3.0


def _f_derivatives_torch(
    r: torch.Tensor, M: torch.Tensor, Q: torch.Tensor, Lambda: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inv = 1.0 / r
    inv2 = inv * inv
    inv3 = inv2 * inv
    inv4 = inv2 * inv2
    f = 1.0 - 2.0 * M * inv + Q * Q * inv2 - Lambda * r * r / 3.0
    fp = 2.0 * M * inv2 - 2.0 * Q * Q * inv3 - 2.0 * Lambda * r / 3.0
    fpp = -4.0 * M * inv3 + 6.0 * Q * Q * inv4 - 2.0 * Lambda / 3.0
    return f, fp, fpp


def _optical_index_terms(
    r: torch.Tensor,
    u: torch.Tensor,
    V: torch.Tensor,
    M: torch.Tensor,
    Q: torch.Tensor,
    Lambda: torch.Tensor,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    """Return L and its first/second partials in (r, u, V)."""
    f, fp, fpp = _f_derivatives_torch(r, M, Q, Lambda)
    safe_f = torch.clamp(f, min=1.0e-14)
    B = 1.0 / safe_f
    Br = -fp / (safe_f * safe_f)
    Brr = 2.0 * fp * fp / (safe_f ** 3) - fpp / (safe_f * safe_f)
    A = B * B
    Ar = 2.0 * B * Br
    Arr = 2.0 * (Br * Br + B * Brr)
    D = A - B
    Dr = Ar - Br
    Drr = Arr - Brr

    phi = B * V + D * u * u
    safe_phi = torch.clamp_min(phi, 1.0e-30)
    L = torch.sqrt(safe_phi)
    phir = Br * V + Dr * u * u
    phiu = 2.0 * D * u
    phiV = B
    phirr = Brr * V + Drr * u * u
    phiru = 2.0 * Dr * u
    phirV = Br
    phiuu = 2.0 * D
    phiuV = torch.zeros_like(L)
    phiVV = torch.zeros_like(L)

    def second(ab: torch.Tensor, aa: torch.Tensor, bb: torch.Tensor) -> torch.Tensor:
        return ab / (2.0 * L) - aa * bb / (4.0 * L ** 3)

    Lr = phir / (2.0 * L)
    Lu = phiu / (2.0 * L)
    LV = phiV / (2.0 * L)
    Lrr = second(phirr, phir, phir)
    Lru = second(phiru, phir, phiu)
    LrV = second(phirV, phir, phiV)
    Luu = second(phiuu, phiu, phiu)
    LuV = second(phiuV, phiu, phiV)
    LVV = second(phiVV, phiV, phiV)
    return L, Lr, Lu, LV, Lrr, Lru, LrV, Luu, LuV, LVV


def _static_spherical_action_plain(
    c: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    e2: torch.Tensor,
    L_chord: torch.Tensor,
    M: torch.Tensor,
    Q: torch.Tensor,
    Lambda: torch.Tensor,
    s_nodes: torch.Tensor,
    weights: torch.Tensor,
    sin_mat: torch.Tensor,
    cos_mat: torch.Tensor,
    mode_k: torch.Tensor,
) -> torch.Tensor:
    dx = x2 - x1
    E = torch.matmul(sin_mat, c.t()).t()
    Ep = torch.matmul(cos_mat, (c * mode_k[None, :]).t()).t()
    base = x1[:, None, :] + s_nodes[None, :, None] * dx[:, None, :]
    q = base + (L_chord[:, None] * E)[:, :, None] * e2[:, None, :]
    p = dx[:, None, :] + (L_chord[:, None] * Ep)[:, :, None] * e2[:, None, :]
    r = torch.linalg.vector_norm(q, dim=-1)
    safe_r = torch.clamp_min(r, 1.0e-14)
    u = torch.sum(q * p, dim=-1) / safe_r
    p2 = torch.sum(p * p, dim=-1)
    v2 = torch.clamp_min(p2 - u * u, 0.0)
    f = metric_f_torch(
        safe_r, M[:, None], Q[:, None], Lambda[:, None]
    )
    valid = torch.all(f > 1.0e-12, dim=1) & torch.all(r > 1.0e-12, dim=1)
    safe_f = torch.clamp_min(f, 1.0e-12)
    Lopt = torch.sqrt(torch.clamp_min(v2 / safe_f + (u * u) / (safe_f * safe_f), 0.0))
    energy = torch.sum(weights[None, :] * Lopt, dim=1)
    return torch.where(valid, energy, torch.full_like(energy, float("inf")))


def _static_spherical_grad_hess_batch(
    c: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    e2: torch.Tensor,
    L_chord: torch.Tensor,
    M: torch.Tensor,
    Q: torch.Tensor,
    Lambda: torch.Tensor,
    s_nodes: torch.Tensor,
    weights: torch.Tensor,
    sin_mat: torch.Tensor,
    cos_mat: torch.Tensor,
    mode_k: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dx = x2 - x1
    E = c @ sin_mat.t()
    Ep = (c * mode_k[None, :]) @ cos_mat.t()
    C_mat = cos_mat * mode_k[None, :]
    base = x1[:, None, :] + s_nodes[None, :, None] * dx[:, None, :]
    q = base + (L_chord[:, None] * E)[:, :, None] * e2[:, None, :]
    p = dx[:, None, :] + (L_chord[:, None] * Ep)[:, :, None] * e2[:, None, :]
    r = torch.linalg.vector_norm(q, dim=-1)
    safe_r = torch.clamp_min(r, 1.0e-14)
    u = torch.sum(q * p, dim=-1) / safe_r
    V = torch.sum(p * p, dim=-1)
    a = torch.sum(q * e2[:, None, :], dim=-1) / safe_r
    pe = torch.sum(p * e2[:, None, :], dim=-1)
    Mv = M[:, None]
    Qv = Q[:, None]
    Lv = Lambda[:, None]
    Lopt, Lr, Lu, LV, Lrr, Lru, LrV, Luu, LuV, LVV = _optical_index_terms(
        safe_r, u, V, Mv, Qv, Lv
    )

    r_lam = a
    r_lamlam = (1.0 - a * a) / safe_r
    u_lam = (pe - u * a) / safe_r
    u_mu = a
    u_lam_mu = r_lamlam
    u_lamlam = -(2.0 * pe * a + u * (1.0 - 3.0 * a * a)) / (safe_r * safe_r)
    V_mu = 2.0 * pe

    L_lam = Lr * r_lam + Lu * u_lam
    L_mu = Lu * u_mu + LV * V_mu
    L_lamlam = (
        Lrr * r_lam * r_lam
        + 2.0 * Lru * r_lam * u_lam
        + Luu * u_lam * u_lam
        + Lr * r_lamlam
        + Lu * u_lamlam
    )
    L_lam_mu = (
        Lru * a * a
        + 2.0 * LrV * pe * a
        + Luu * a * u_lam
        + 2.0 * LuV * pe * u_lam
        + Lu * u_lam_mu
    )
    L_mu_mu = (
        Luu * a * a
        + 4.0 * LuV * a * pe
        + 4.0 * LVV * pe * pe
        + 2.0 * LV
    )

    w = weights[None, :]
    grad = L_chord[:, None] * (
        torch.einsum("bn,ni->bi", w * L_lam, sin_mat)
        + torch.einsum("bn,ni->bi", w * L_mu, C_mat)
    )
    Hss = torch.einsum("bn,ni,nj->bij", w * L_lamlam, sin_mat, sin_mat)
    Hsc = torch.einsum("bn,ni,nj->bij", w * L_lam_mu, sin_mat, C_mat)
    Hcc = torch.einsum("bn,ni,nj->bij", w * L_mu_mu, C_mat, C_mat)
    hess = (L_chord * L_chord)[:, None, None] * (
        Hss + Hsc + Hsc.transpose(1, 2) + Hcc
    )
    f_nodes = metric_f_torch(safe_r, Mv, Qv, Lv)
    valid = torch.all(f_nodes > 1.0e-12, dim=1) & torch.all(r > 1.0e-12, dim=1)
    grad = torch.where(valid[:, None], grad, torch.full_like(grad, float("nan")))
    hess = torch.where(valid[:, None, None], hess, torch.full_like(hess, float("nan")))
    return grad, hess


def _static_spherical_optical_solve_batch(
    x1: torch.Tensor,
    x2: torch.Tensor,
    M: torch.Tensor,
    Q: torch.Tensor,
    Lambda: torch.Tensor,
    n_modes: int = 20,
    gl_order: int = 64,
) -> Tuple[torch.Tensor, ...]:
    """Solve the FP64 20x64 areal-coordinate variational optical problem."""
    batch = int(x1.shape[0])
    if batch == 0:
        empty = torch.empty(0, dtype=torch.float64, device=x1.device)
        c0 = torch.empty((0, n_modes), dtype=torch.float64, device=x1.device)
        return empty, c0, empty, empty, empty, empty, empty, empty, empty
    dx = x2 - x1
    L_chord = torch.linalg.vector_norm(dx, dim=1)
    normal = torch.cross(x1, x2, dim=1)
    nlen = torch.linalg.vector_norm(normal, dim=1)
    e1 = dx / torch.clamp_min(L_chord, 1.0e-15)[:, None]
    e2 = torch.cross(
        normal / torch.clamp_min(nlen, 1.0e-15)[:, None], e1, dim=1
    )
    e2 = e2 / torch.clamp_min(torch.linalg.vector_norm(e2, dim=1), 1.0e-15)[:, None]

    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(gl_order))
    s_np = 0.5 * (nodes_np + 1.0)
    w_np = 0.5 * weights_np
    cheb_x = 2.0 * s_np - 1.0
    T = np.zeros((int(gl_order), int(n_modes)), dtype=np.float64)
    dT = np.zeros_like(T)
    for k in range(int(n_modes)):
        coef = np.zeros(k + 1, dtype=np.float64)
        coef[-1] = 1.0
        T[:, k] = np.polynomial.chebyshev.chebval(cheb_x, coef)
        dT[:, k] = 2.0 * np.polynomial.chebyshev.chebval(
            cheb_x, np.polynomial.chebyshev.chebder(coef)
        )
    sin_np = s_np[:, None] * (1.0 - s_np[:, None]) * T
    cos_np = (
        (1.0 - 2.0 * s_np[:, None]) * T
        + s_np[:, None] * (1.0 - s_np[:, None]) * dT
    )
    s_nodes = torch.as_tensor(s_np, dtype=torch.float64, device=x1.device)
    weights = torch.as_tensor(w_np, dtype=torch.float64, device=x1.device)
    sin_mat = torch.as_tensor(sin_np, dtype=torch.float64, device=x1.device)
    cos_mat = torch.as_tensor(cos_np, dtype=torch.float64, device=x1.device)
    mode_k = torch.ones(int(n_modes), dtype=torch.float64, device=x1.device)

    c = torch.zeros((batch, int(n_modes)), dtype=torch.float64, device=x1.device)
    alphas = torch.pow(0.5, torch.arange(8, dtype=torch.float64, device=x1.device))
    eye = torch.eye(int(n_modes), dtype=torch.float64, device=x1.device)[None, :, :]
    active = torch.arange(batch, device=x1.device)
    for _ in range(30):
        if active.numel() == 0:
            break
        ax1, ax2 = x1[active], x2[active]
        ae2, aL = e2[active], L_chord[active]
        aM, aQ, aLam = M[active], Q[active], Lambda[active]
        grad_all, hess_all = _static_spherical_grad_hess_batch(
            c[active], ax1, ax2, ae2, aL, aM, aQ, aLam,
            s_nodes, weights, sin_mat, cos_mat, mode_k,
        )
        gnorm = torch.max(torch.abs(grad_all), dim=1).values
        not_converged = (~torch.isfinite(gnorm)) | (gnorm >= 1.0e-13)
        active = active[not_converged]
        if active.numel() == 0:
            break
        ax1, ax2 = x1[active], x2[active]
        ae2, aL = e2[active], L_chord[active]
        aM, aQ, aLam = M[active], Q[active], Lambda[active]
        grad = grad_all[not_converged]
        hess = hess_all[not_converged]
        finite_hess = torch.isfinite(hess).all(dim=(1, 2))
        hess = torch.where(finite_hess[:, None, None], hess, eye)
        grad = torch.where(torch.isfinite(grad), grad, torch.full_like(grad, 0.75))
        hess = 0.5 * (hess + hess.transpose(1, 2))
        scale = torch.clamp(hess.diagonal(dim1=1, dim2=2).abs().amax(dim=1), min=1.0)
        regularized = hess + (1.0e-10 * scale)[:, None, None] * eye
        chol, info = torch.linalg.cholesky_ex(regularized)
        if bool((info != 0).any().item()):
            evals, evecs = torch.linalg.eigh(regularized)
            evals = torch.clamp_min(evals, 1.0e-10)
            direction = -torch.matmul(
                evecs,
                torch.matmul(evecs.transpose(1, 2), grad[:, :, None]) / evals[:, :, None],
            ).squeeze(-1)
        else:
            direction = -torch.cholesky_solve(grad[:, :, None], chol).squeeze(-1)
        direction = direction / torch.clamp(
            torch.linalg.vector_norm(direction, dim=1) / 0.75, min=1.0
        )[:, None]
        energy = _static_spherical_action_plain(
            c[active], ax1, ax2, ae2, aL, aM, aQ, aLam,
            s_nodes, weights, sin_mat, cos_mat, mode_k,
        )
        trial = c[active, None, :] + alphas[None, :, None] * direction[:, None, :]
        count = int(active.numel())
        flat = trial.reshape(count * alphas.numel(), int(n_modes))
        trial_e = _static_spherical_action_plain(
            flat,
            ax1.repeat_interleave(alphas.numel(), dim=0),
            ax2.repeat_interleave(alphas.numel(), dim=0),
            ae2.repeat_interleave(alphas.numel(), dim=0),
            aL.repeat_interleave(alphas.numel(), dim=0),
            aM.repeat_interleave(alphas.numel(), dim=0),
            aQ.repeat_interleave(alphas.numel(), dim=0),
            aLam.repeat_interleave(alphas.numel(), dim=0),
            s_nodes, weights, sin_mat, cos_mat, mode_k,
        ).reshape(count, alphas.numel())
        chosen_idx = torch.argmin(trial_e, dim=1)
        chosen_e = trial_e[torch.arange(count, device=x1.device), chosen_idx]
        accept = torch.isfinite(chosen_e) & (chosen_e < energy - 1.0e-15)
        updating = active[accept]
        if updating.numel() == 0:
            break
        c_new = trial[torch.arange(count, device=x1.device), chosen_idx]
        c[updating] = c_new[accept]
        active = updating
    energy = _static_spherical_action_plain(
        c, x1, x2, e2, L_chord, M, Q, Lambda,
        s_nodes, weights, sin_mat, cos_mat, mode_k,
    )
    return energy, c, e2, L_chord, s_nodes, weights, sin_mat, cos_mat, mode_k


def _positive_real_roots(M: float, Q: float, Lambda: float) -> list[float]:
    coeffs = [-Lambda / 3.0, 0.0, 1.0, -2.0 * M, Q * Q]
    roots = np.roots(coeffs)
    out = []
    for root in roots:
        if abs(root.imag) < 1.0e-8 and root.real > 1.0e-10:
            out.append(float(root.real))
    out.sort()
    dedup: list[float] = []
    for value in out:
        if not dedup or abs(value - dedup[-1]) > 1.0e-7 * max(1.0, value):
            dedup.append(value)
    return dedup


def _horizon_brackets(
    r0: float, M: float, Q: float, Lambda: float,
) -> Tuple[Optional[float], Optional[float]]:
    f0 = float(metric_f_numpy(r0, M, Q, Lambda))
    if f0 <= 0.0:
        raise ValueError(f"f(r0) must be positive; got {f0}")
    roots = _positive_real_roots(M, Q, Lambda)
    inner = [x for x in roots if x < r0 - 1.0e-8]
    outer = [x for x in roots if x > r0 + 1.0e-8]
    r_black = max(inner) if inner else None
    r_cosmo = min(outer) if outer else None
    return r_black, r_cosmo


def _tortoise_integral(
    r_lo: float, r_hi: float, M: float, Q: float, Lambda: float,
) -> float:
    if abs(r_hi - r_lo) < 1.0e-15:
        return 0.0
    a, b = sorted((float(r_lo), float(r_hi)))
    r_black, r_cosmo = _horizon_brackets(0.5 * (a + b), M, Q, Lambda)
    if r_black is not None and a <= r_black + 1.0e-10:
        return float("inf")
    if r_cosmo is not None and b >= r_cosmo - 1.0e-10:
        return float("inf")
    if r_black is not None:
        a = max(a, r_black + 1.0e-9)
    if r_cosmo is not None:
        b = min(b, r_cosmo - 1.0e-9)
    value, _err = quad(
        lambda r: 1.0 / float(metric_f_numpy(r, M, Q, Lambda)),
        a, b, epsabs=1.0e-11, epsrel=1.0e-12, limit=200,
    )
    return float(value if r_hi >= r_lo else -value)


def static_spherical_diamond_geometry(
    r0: float, tau_half: float, M: float, Q: float, Lambda: float,
) -> Dict[str, Any]:
    r0 = float(r0)
    f0 = float(metric_f_numpy(r0, M, Q, Lambda))
    if f0 <= 0.0:
        raise ValueError("center is outside the static f>0 region")
    dt = float(tau_half) / math.sqrt(f0)
    r_black, r_cosmo = _horizon_brackets(r0, M, Q, Lambda)
    lo_limit = (
        r_black + min(0.05, max(1.0e-5, 0.05 * (r0 - r_black)))
        if r_black is not None else 1.0e-8
    )
    hi_limit = (r_cosmo - 1.0e-8) if r_cosmo is not None else max(2.0 * r0 + 50.0, r0 + 10.0 * dt)

    def target_minus(r: float) -> float:
        return _tortoise_integral(r0, r, M, Q, Lambda) + dt

    def target_plus(r: float) -> float:
        return _tortoise_integral(r0, r, M, Q, Lambda) - dt

    while target_minus(lo_limit) > 0.0 and r_black is not None:
        lo_limit = r_black + max(1.0e-12, 0.5 * (lo_limit - r_black))
        if lo_limit - r_black < 5.0e-12:
            break
    r_min = brentq(target_minus, lo_limit, r0, xtol=1.0e-13, rtol=1.0e-13)
    hi_probe = hi_limit
    if r_cosmo is not None:
        hi_probe = r_cosmo - 0.25 * (r_cosmo - r0)
    while target_plus(hi_probe) < 0.0:
        if r_cosmo is not None:
            gap = r_cosmo - hi_probe
            if gap <= 1.0e-11:
                raise RuntimeError("could not bracket the outward null wall")
            hi_probe = r_cosmo - 0.5 * gap
        else:
            hi_probe *= 2.0
    r_max = brentq(target_plus, r0, hi_probe, xtol=1.0e-13, rtol=1.0e-13)
    return {
        "r0": r0,
        "tau_half": float(tau_half),
        "dt": dt,
        "r_min": float(r_min),
        "r_max": float(r_max),
        "r_black_horizon": r_black,
        "r_cosmological_horizon": r_cosmo,
        "f0": f0,
        "half_x": float(max(r0 - r_min, r_max - r0) * 1.02 + 1.0e-6),
        "half_transverse": float(dt * 1.02 + 1.0e-6),
    }


def _collinear_optical_distance(
    r_a: float, r_b: float, M: float, Q: float, Lambda: float,
) -> float:
    return abs(_tortoise_integral(r_a, r_b, M, Q, Lambda))


def static_spherical_optical_distance(
    x1,
    x2,
    M: float = 1.0,
    Q: float = 0.0,
    Lambda: float = 0.0,
    device: Optional[str] = None,
):
    """FP64 optical distance in areal coordinates."""
    numpy_input = not torch.is_tensor(x1)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    a = torch.as_tensor(x1, dtype=torch.float64, device=dev)
    b = torch.as_tensor(x2, dtype=torch.float64, device=dev)
    single = a.ndim == 1
    if single:
        a, b = a[None, :], b[None, :]
    cross = torch.linalg.vector_norm(torch.cross(a, b, dim=1), dim=1)
    norms = torch.linalg.vector_norm(a, dim=1) * torch.linalg.vector_norm(b, dim=1)
    collinear = cross < 1.0e-12 * torch.clamp_min(norms, 1.0e-30)
    out = torch.empty(a.shape[0], dtype=torch.float64, device=dev)
    if bool(collinear.any().item()):
        idx = torch.nonzero(collinear, as_tuple=True)[0].cpu().numpy()
        a_np = a.cpu().numpy()
        b_np = b.cpu().numpy()
        vals = [
            _collinear_optical_distance(
                float(np.linalg.norm(a_np[i])), float(np.linalg.norm(b_np[i])),
                float(M), float(Q), float(Lambda),
            )
            for i in idx
        ]
        out[torch.as_tensor(idx, dtype=torch.int64, device=dev)] = torch.as_tensor(
            vals, dtype=torch.float64, device=dev
        )
    non = ~collinear
    if bool(non.any().item()):
        idx = torch.nonzero(non, as_tuple=True)[0]
        n = int(idx.numel())
        Mv = torch.full((n,), float(M), dtype=torch.float64, device=dev)
        Qv = torch.full((n,), float(Q), dtype=torch.float64, device=dev)
        Lv = torch.full((n,), float(Lambda), dtype=torch.float64, device=dev)
        dist = _static_spherical_optical_solve_batch(
            a[idx], b[idx], Mv, Qv, Lv
        )[0]
        out[idx] = dist
    if single:
        out = out[0]
    return out.cpu().numpy() if numpy_input else out


def _general_binet_full(
    x1: np.ndarray, x2: np.ndarray, M: float, Q: float, Lambda: float,
) -> Tuple[float, float]:
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    r1 = float(np.linalg.norm(x1))
    r2 = float(np.linalg.norm(x2))
    cosang = float(np.clip(np.dot(x1, x2) / max(r1 * r2, 1.0e-30), -1.0, 1.0))
    if abs(cosang) >= 1.0 - 1.0e-14:
        return _collinear_optical_distance(r1, r2, M, Q, Lambda), 0.0
    dphi = math.acos(cosang)
    phi = np.linspace(0.0, dphi, 96)
    u0 = 1.0 / r1 + (1.0 / r2 - 1.0 / r1) * phi / dphi
    y0 = np.vstack([
        u0, np.full_like(phi, (1.0 / r2 - 1.0 / r1) / dphi),
    ])

    def fun(_ph: np.ndarray, y: np.ndarray) -> np.ndarray:
        u, up = y
        return np.vstack([
            up,
            -u + 3.0 * M * u * u - 2.0 * Q * Q * u * u * u,
        ])

    def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([ya[0] - 1.0 / r1, yb[0] - 1.0 / r2])

    sol = solve_bvp(fun, bc, phi, y0, tol=1.0e-12, max_nodes=20000)
    if not sol.success:
        raise RuntimeError(f"general Binet solve_bvp failed: {sol.message}")
    pd = np.linspace(0.0, dphi, 500)
    ud, upd = sol.sol(pd)
    rd = 1.0 / ud
    fd = metric_f_numpy(rd, M, Q, Lambda)
    first_integral = upd * upd + ud * ud * fd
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
    r = 1.0 / u
    f = metric_f_numpy(r, M, Q, Lambda)
    q = up * up + u * u * f
    if np.any(q <= 0.0) or np.any(f <= 0.0) or np.any(u <= 0.0):
        raise RuntimeError("general Binet path reached an invalid region")
    integrand = np.sqrt(q) / (u * u * f)
    distance = float(dphi * np.sum(w * integrand))
    return distance, fluct


def static_spherical_binet_bvp_distance(
    x1, x2, M: float = 1.0, Q: float = 0.0, Lambda: float = 0.0,
) -> Any:
    a = np.asarray(x1, dtype=np.float64)
    b = np.asarray(x2, dtype=np.float64)
    if a.ndim == 1:
        return _general_binet_full(a, b, M, Q, Lambda)[0]
    return np.asarray([
        _general_binet_full(x, y, M, Q, Lambda)[0] for x, y in zip(a, b)
    ], dtype=np.float64)
