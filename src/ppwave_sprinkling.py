"""Exact vacuum plane gravitational wave (pp-wave) causal diamonds (Exp 04).

Brinkmann coordinates, pure "+" polarization, *exact* vacuum solution
(``R_{mu nu} = 0``, ``R = 0``, ``sqrt(-g) = 1``)::

    ds^2 = -2 du dv + A (x^2 - y^2) du^2 + dx^2 + dy^2,   A = Omega^2 >= 0,  L = 1.

Because ``R = 0`` identically every scalar curvature operator (BDG / interval /
chain / SJ / graph-convolution) is blind to this wave at leading order: only a
*Weyl* (tidal) operator can respond at ``O(Omega^2)``.

Geometry
--------
The transverse geodesic equations are ``x'' = A x`` and ``y'' = -A y``
(``' = d/du``), so the null geodesics are hyperbolic along ``x`` and harmonic
along ``y``.  The exact Synge world function between two points is::

    2 sigma_ij = -2 du dv
                 + g_sinh(w) [ (dx)^2 + 2 (x_i^2 + x_j^2) sinh^2(w/2) ]
                 + g_sin(w)  [ (dy)^2 - 2 (y_i^2 + y_j^2) sin^2(w/2) ],
    w = Omega du,  g_sinh(w) = w / sinh(w),  g_sin(w) = w / sin(w).

The causal diamond with bottom ``p = (0, 0, 0, 0)`` and top ``q = (1, 1, 0, 0)``
is the intersection of the future of ``p`` and the past of ``q``; with
``w1 = Omega u`` and ``w2 = Omega (1 - u)``::

    2 u v       > f_coth(w1) x^2 + f_cot(w1) y^2,
    2 (1-u)(1-v) > f_coth(w2) x^2 + f_cot(w2) y^2,
    f_coth(w) = w coth(w),  f_cot(w) = w cot(w).

``0 <= Omega <= 1.45`` keeps ``w < pi/2`` (no conjugate point, no caustic), so
the relation is globally causal-convex and strictly transitive.

Everything is evaluated in FP64 and fully vectorised (no Python pair loops).
The coordinates are returned only for post-hoc polarization-axis validation and
must never be fed to a feature extractor.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

__all__ = [
    "f_coth",
    "f_cot",
    "g_sinh",
    "g_sin",
    "synge_2sigma",
    "transitivity_violations",
    "sprinkle_ppwave_diamond_4d",
]

DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_SMALL = 1e-4
OMEGA_MAX = 1.45


def _as_f64(w) -> np.ndarray:
    return np.asarray(w, dtype=np.float64)


def f_coth(w) -> np.ndarray:
    """``w / tanh(w)`` (Taylor ``1 + w^2/3 - w^4/45`` for ``|w| < 1e-4``)."""
    w = _as_f64(w)
    small = np.abs(w) < _SMALL
    ws = np.where(small, 1.0, w)
    main = ws / np.tanh(ws)
    series = 1.0 + w**2 / 3.0 - w**4 / 45.0
    return np.where(small, series, main)


def f_cot(w) -> np.ndarray:
    """``w / tan(w)`` (Taylor ``1 - w^2/3 - w^4/45`` for ``|w| < 1e-4``)."""
    w = _as_f64(w)
    small = np.abs(w) < _SMALL
    ws = np.where(small, 1.0, w)
    main = ws / np.tan(ws)
    series = 1.0 - w**2 / 3.0 - w**4 / 45.0
    return np.where(small, series, main)


def g_sinh(w) -> np.ndarray:
    """``w / sinh(w)`` (Taylor ``1 - w^2/6 + 7 w^4/360`` for ``|w| < 1e-4``)."""
    w = _as_f64(w)
    small = np.abs(w) < _SMALL
    ws = np.where(small, 1.0, w)
    main = ws / np.sinh(ws)
    series = 1.0 - w**2 / 6.0 + 7.0 * w**4 / 360.0
    return np.where(small, series, main)


def g_sin(w) -> np.ndarray:
    """``w / sin(w)`` (Taylor ``1 + w^2/6 + 7 w^4/360`` for ``|w| < 1e-4``)."""
    w = _as_f64(w)
    small = np.abs(w) < 1e-4
    ws = np.where(small, 1.0, w)
    main = ws / np.sin(ws)
    series = 1.0 + w**2 / 6.0 + 7.0 * w**4 / 360.0
    return np.where(small, series, main)


def _box_half_widths(omega: float) -> Tuple[float, float]:
    """Half widths of the tight bounding box of the pp-wave diamond."""
    if omega == 0.0:
        return 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)
    return (
        math.sqrt(math.tanh(omega / 2.0) / omega),
        math.sqrt(math.tan(omega / 2.0) / omega),
    )


def _rejection_sample(
    n: int,
    omega: float,
    rng: np.random.Generator,
    theta: float = 0.0,
) -> np.ndarray:
    """Exact uniform rejection sampling of ``n`` points inside the pp-wave diamond.

    For ``theta == 0`` proposals are uniform on the tight enclosing box
    ``(0,1) x (0,1) x [-x_max, x_max] x [-y_max, y_max]`` in the wave eigen
    coordinates.  For ``theta != 0`` proposals are uniform on the lab
    transverse square of half width ``R_box = sqrt(x_max^2 + y_max^2)`` and
    rotated back into the wave eigen frame via
    ``x~ = x_lab cos(theta) + y_lab sin(theta)``,
    ``y~ = -x_lab sin(theta) + y_lab cos(theta)``.
    In both cases a proposal is accepted iff the two exact null inequalities
    hold in the eigen frame, so the accepted set is *exactly* uniform over the
    diamond volume (zero volume bias).  Columns returned are
    ``[u, v, x_tilde, y_tilde, x_lab, y_lab]``.
    """
    x_max, y_max = _box_half_widths(omega)
    use_rot = (float(theta) != 0.0)
    if use_rot:
        cos_t, sin_t = math.cos(float(theta)), math.sin(float(theta))
        r_box = math.sqrt(x_max * x_max + y_max * y_max)
    chunks = []
    have = 0
    while have < n:
        m = max(4 * (n - have), 1024)
        u = rng.random(m)
        v = rng.random(m)
        if not use_rot:
            x = rng.uniform(-x_max, x_max, m)
            y = rng.uniform(-y_max, y_max, m)
            x_lab, y_lab = x, y
        else:
            x_lab = rng.uniform(-r_box, r_box, m)
            y_lab = rng.uniform(-r_box, r_box, m)
            x = x_lab * cos_t + y_lab * sin_t
            y = -x_lab * sin_t + y_lab * cos_t
        w1 = omega * u
        w2 = omega * (1.0 - u)
        ok = (2.0 * u * v > f_coth(w1) * x**2 + f_cot(w1) * y**2) & (
            2.0 * (1.0 - u) * (1.0 - v) > f_coth(w2) * x**2 + f_cot(w2) * y**2
        )
        if ok.any():
            chunks.append(np.column_stack([
                u[ok], v[ok], x[ok], y[ok], x_lab[ok], y_lab[ok],
            ]))
            have += int(ok.sum())
    pts = np.concatenate(chunks, axis=0)[:n]
    order = np.argsort(pts[:, 0], kind="stable")          # strictly ascending u
    return pts[order]


def synge_2sigma(u, v, x, y, omega: float) -> np.ndarray:
    """Exact closed-form ``2 sigma_ij`` matrix (FP64) of the pp-wave.

    ``2sigma = -2 du dv + g_sinh(w)[dx^2 + 2(x_i^2 + x_j^2) sinh^2(w/2)]
               + g_sin(w)[dy^2 - 2(y_i^2 + y_j^2) sin^2(w/2)]``,
    with ``w = omega * du``; ``du = u_j - u_i`` etc.
    """
    u = _as_f64(u)
    v = _as_f64(v)
    x = _as_f64(x)
    y = _as_f64(y)
    du = u[None, :] - u[:, None]
    dv = v[None, :] - v[:, None]
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    w = omega * du
    x2 = x[:, None] ** 2 + x[None, :] ** 2
    y2 = y[:, None] ** 2 + y[None, :] ** 2
    return (
        -2.0 * du * dv
        + g_sinh(w) * (dx**2 + 2.0 * x2 * np.sinh(w / 2.0) ** 2)
        + g_sin(w) * (dy**2 - 2.0 * y2 * np.sin(w / 2.0) ** 2)
    )


def transitivity_violations(D, device: Optional[str] = None) -> int:
    """Number of violations of ``((D @ D) > 0) => D`` (must be exactly 0)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Db = torch.as_tensor(np.asarray(D, dtype=bool), device=dev)
    Df = Db.to(torch.float32)
    with torch.no_grad():
        bad = ((Df @ Df) > 0) & (~Db)
        return int(bad.sum().item())


def sprinkle_ppwave_diamond_4d(
    n: int,
    omega: float = 0.0,
    seed: int = 42,
    device: Optional[str] = None,
    check: bool = True,
    theta: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Exact vacuum pp-wave causal diamond with ``n`` sprinkled points.

    ``theta`` (radians, default ``0.0``) rotates the lab transverse axes
    relative to the wave eigen axes; proposals are drawn uniformly in the lab
    square of half width ``R_box = sqrt(x_max^2 + y_max^2)`` and rotated back
    into the wave eigen frame before applying the exact diamond and Synge
    geodesic causality criteria.  The combinatorial causal matrix and all
    feature extractors depend only on the eigen-frame causality.

    Returns ``(D, coords)`` where ``D`` is the strictly upper-triangular boolean
    causal matrix ``[n, n]`` ordered by ascending ``u`` and ``coords`` holds
    ``u, v, x_tilde, y_tilde, x_lab, y_lab, z = (v - u) / sqrt(2)`` (the
    legacy keys ``x, y`` equal ``x_tilde, y_tilde``).  ``coords`` is for
    post-hoc polarization-axis validation only and must never be passed to a
    feature extractor.

    ``check=True`` asserts strict transitivity of ``D`` (zero violations), the
    physical self-test of the closed-form Synge construction.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    omega = float(omega)
    if not (0.0 <= omega <= OMEGA_MAX):
        raise ValueError(f"omega must satisfy 0 <= omega <= {OMEGA_MAX} (no caustic)")

    rng = np.random.default_rng(seed)
    pts = _rejection_sample(n, omega, rng, theta=theta)
    u, v, x, y = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
    x_lab, y_lab = pts[:, 4], pts[:, 5]

    two_sigma = synge_2sigma(u, v, x, y, omega)
    du = u[None, :] - u[:, None]
    D = np.triu((du > 0.0) & (two_sigma < 0.0), k=1)
    if check:
        n_bad = transitivity_violations(D, device=device)
        if n_bad != 0:
            raise AssertionError(f"causal matrix is not transitive: {n_bad} violations")

    coords = {
        "u": u, "v": v, "x": x, "y": y,
        "x_tilde": x, "y_tilde": y,
        "x_lab": x_lab, "y_lab": y_lab,
        "z": (v - u) / math.sqrt(2.0),
    }
    return D, coords
