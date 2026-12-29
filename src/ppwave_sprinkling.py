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
    "synge_general_2sigma",
    "sprinkle_general_ppwave_4d",
    "sprinkle_conformal_ds_ppwave_4d",
    "sprinkle_conformal_ds_ppwave_4d_chunked",
    "sprinkle_ppwave_diamond_4d_chunked",
    "sprinkle_boosted_ppwave_diamond_4d",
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


def _synge_2sigma_rows(
    u, v, x, y, omega: float, start: int, stop: int
) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    du = u[None, :] - u[start:stop, None]
    dv = v[None, :] - v[start:stop, None]
    dx = x[None, :] - x[start:stop, None]
    dy = y[None, :] - y[start:stop, None]
    w = omega * du
    x2 = x[start:stop, None] ** 2 + x[None, :] ** 2
    y2 = y[start:stop, None] ** 2 + y[None, :] ** 2
    return (
        -2.0 * du * dv
        + g_sinh(w) * (dx * dx + 2.0 * x2 * np.sinh(w / 2.0) ** 2)
        + g_sin(w) * (dy * dy - 2.0 * y2 * np.sin(w / 2.0) ** 2)
    )


def _g_sinh_torch(w: torch.Tensor) -> torch.Tensor:
    small = torch.abs(w) < 1e-4
    safe = torch.where(small, torch.ones_like(w), w)
    return torch.where(small, 1.0 - w**2 / 6.0 + 7.0 * w**4 / 360.0, safe / torch.sinh(safe))


def _g_sin_torch(w: torch.Tensor) -> torch.Tensor:
    small = torch.abs(w) < 1e-4
    safe = torch.where(small, torch.ones_like(w), w)
    return torch.where(small, 1.0 + w**2 / 6.0 + 7.0 * w**4 / 360.0, safe / torch.sin(safe))


def _synge_2sigma_rows_torch(
    u: torch.Tensor, v: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
    omega: float, start: int, stop: int,
) -> torch.Tensor:
    du = u[None, :] - u[start:stop, None]
    dv = v[None, :] - v[start:stop, None]
    dx = x[None, :] - x[start:stop, None]
    dy = y[None, :] - y[start:stop, None]
    w = omega * du
    x2 = x[start:stop, None] ** 2 + x[None, :] ** 2
    y2 = y[start:stop, None] ** 2 + y[None, :] ** 2
    return (
        -2.0 * du * dv
        + _g_sinh_torch(w) * (dx * dx + 2.0 * x2 * torch.sinh(w / 2.0) ** 2)
        + _g_sin_torch(w) * (dy * dy - 2.0 * y2 * torch.sin(w / 2.0) ** 2)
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


def _general_axis_f(k: float, u: np.ndarray) -> np.ndarray:
    """Exact ``w coth(w)`` / ``w cot(w)`` / flat limit for one axis."""
    if abs(k) < 1e-14:
        return np.ones_like(u, dtype=np.float64)
    if k > 0.0:
        return f_coth(math.sqrt(k) * u)
    return f_cot(math.sqrt(-k) * u)


def _general_axis_half_width(k: float) -> float:
    if abs(k) < 1e-14:
        return 1.0 / math.sqrt(2.0)
    w = math.sqrt(abs(k))
    if k > 0.0:
        return math.sqrt(math.tanh(w / 2.0) / w)
    return math.sqrt(math.tan(w / 2.0) / w)


def _general_axis_synge(k: float, du: np.ndarray, zi: np.ndarray, zj: np.ndarray) -> np.ndarray:
    dz = zj[None, :] - zi[:, None]
    if abs(k) < 1e-14:
        return dz * dz
    w = math.sqrt(abs(k)) * du
    z2 = zi[:, None] ** 2 + zj[None, :] ** 2
    if k > 0.0:
        return g_sinh(w) * (dz * dz + 2.0 * z2 * np.sinh(w / 2.0) ** 2)
    return g_sin(w) * (dz * dz - 2.0 * z2 * np.sin(w / 2.0) ** 2)


def synge_general_2sigma(
    u, v, x, y, omega_W: float, omega_R: float
) -> np.ndarray:
    """Exact closed-form ``2 sigma_ij`` for the mixed Ricci-Weyl pp-wave."""
    u = _as_f64(u)
    v = _as_f64(v)
    x = _as_f64(x)
    y = _as_f64(y)
    du = u[None, :] - u[:, None]
    dv = v[None, :] - v[:, None]
    kx = float(omega_W) ** 2 - float(omega_R) ** 2
    ky = -float(omega_W) ** 2 - float(omega_R) ** 2
    return (
        -2.0 * du * dv
        + _general_axis_synge(kx, du, x, x)
        + _general_axis_synge(ky, du, y, y)
    )


def _general_rejection_sample(
    n: int,
    omega_W: float,
    omega_R: float,
    rng: np.random.Generator,
    theta: float = 0.0,
) -> np.ndarray:
    kx = float(omega_W) ** 2 - float(omega_R) ** 2
    ky = -float(omega_W) ** 2 - float(omega_R) ** 2
    x_max = _general_axis_half_width(kx)
    y_max = _general_axis_half_width(ky)
    use_rot = float(theta) != 0.0
    if use_rot:
        cos_t, sin_t = math.cos(float(theta)), math.sin(float(theta))
        r_box = math.sqrt(x_max * x_max + y_max * y_max)
    chunks = []
    have = 0
    while have < n:
        m = max(4 * (n - have), 1024)
        u = rng.random(m)
        v = rng.random(m)
        if use_rot:
            x_lab = rng.uniform(-r_box, r_box, m)
            y_lab = rng.uniform(-r_box, r_box, m)
            x = x_lab * cos_t + y_lab * sin_t
            y = -x_lab * sin_t + y_lab * cos_t
        else:
            x = rng.uniform(-x_max, x_max, m)
            y = rng.uniform(-y_max, y_max, m)
            x_lab, y_lab = x, y
        q1 = _general_axis_f(kx, u) * x * x + _general_axis_f(ky, u) * y * y
        q2 = (
            _general_axis_f(kx, 1.0 - u) * x * x
            + _general_axis_f(ky, 1.0 - u) * y * y
        )
        ok = (2.0 * u * v > q1) & (2.0 * (1.0 - u) * (1.0 - v) > q2)
        if ok.any():
            chunks.append(
                np.column_stack([u[ok], v[ok], x[ok], y[ok], x_lab[ok], y_lab[ok]])
            )
            have += int(ok.sum())
    pts = np.concatenate(chunks, axis=0)[:n]
    return pts[np.argsort(pts[:, 0], kind="stable")]


def sprinkle_general_ppwave_4d(
    n: int,
    omega_W: float = 0.0,
    omega_R: float = 0.0,
    theta: float = 0.0,
    seed: int = 42,
    device: Optional[str] = None,
    check: bool = True,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Exact general pp-wave diamond with independent Weyl and Ricci fields.

    Metric::

        ds^2 = -2 du dv + (k_x x^2 + k_y y^2) du^2 + dx^2 + dy^2,
        k_x = omega_W^2 - omega_R^2,   k_y = -omega_W^2 - omega_R^2.

    This metric satisfies ``sqrt(-g) = 1``, ``R_uu = 2 omega_R^2`` and has
    Weyl tidal strength controlled independently by ``omega_W^2``.  For
    ``k > 0`` the geodesic generator uses ``coth/sinh``; for ``k < 0`` it uses
    ``cot/sin``; ``k = 0`` is evaluated in the exact flat limit.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    omega_W = float(omega_W)
    omega_R = float(omega_R)
    if omega_W < 0.0 or omega_R < 0.0:
        raise ValueError("omega_W and omega_R must be non-negative")
    if math.hypot(omega_W, omega_R) > OMEGA_MAX + 1e-12:
        raise ValueError(f"sqrt(omega_W^2 + omega_R^2) must be <= {OMEGA_MAX}")
    rng = np.random.default_rng(seed)
    pts = _general_rejection_sample(n, omega_W, omega_R, rng, theta=theta)
    u, v, x, y, x_lab, y_lab = (pts[:, i] for i in range(6))
    two_sigma = synge_general_2sigma(u, v, x, y, omega_W, omega_R)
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
        "kx": np.full(n, omega_W * omega_W - omega_R * omega_R),
        "ky": np.full(n, -omega_W * omega_W - omega_R * omega_R),
    }
    return D, coords


def _conformal_rejection_sample(
    n: int,
    alpha: float,
    omega_W: float,
    rng: np.random.Generator,
    theta: float = 0.0,
) -> np.ndarray:
    x_max, y_max = _box_half_widths(omega_W)
    use_rot = float(theta) != 0.0
    if use_rot:
        cos_t, sin_t = math.cos(float(theta)), math.sin(float(theta))
        r_box = math.sqrt(x_max * x_max + y_max * y_max)
    chunks = []
    have = 0
    while have < n:
        m = max(4 * (n - have), 1024)
        u = rng.random(m)
        v = rng.random(m)
        if use_rot:
            x_lab = rng.uniform(-r_box, r_box, m)
            y_lab = rng.uniform(-r_box, r_box, m)
            x = x_lab * cos_t + y_lab * sin_t
            y = -x_lab * sin_t + y_lab * cos_t
        else:
            x = rng.uniform(-x_max, x_max, m)
            y = rng.uniform(-y_max, y_max, m)
            x_lab, y_lab = x, y
        w1 = omega_W * u
        w2 = omega_W * (1.0 - u)
        causal = (2.0 * u * v > f_coth(w1) * x * x + f_cot(w1) * y * y) & (
            2.0 * (1.0 - u) * (1.0 - v)
            > f_coth(w2) * x * x + f_cot(w2) * y * y
        )
        eta = -1.0 - alpha + alpha * (u + v)
        phi = (1.0 - alpha) / np.abs(eta)
        volume = rng.random(m) < phi**4
        ok = causal & volume
        if ok.any():
            chunks.append(
                np.column_stack([u[ok], v[ok], x[ok], y[ok], x_lab[ok], y_lab[ok]])
            )
            have += int(ok.sum())
    pts = np.concatenate(chunks, axis=0)[:n]
    return pts[np.argsort(pts[:, 0], kind="stable")]


def sprinkle_conformal_ds_ppwave_4d(
    n: int,
    alpha: float = 0.0,
    omega_W: float = 0.0,
    theta: float = 0.0,
    seed: int = 42,
    device: Optional[str] = None,
    check: bool = True,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Conformal ``dS4 x pp-wave`` diamond with exact causal-set sampling.

    The conformal time and factor are::

        eta(u, v) = -1 - alpha + alpha (u + v),
        Phi(u, v) = (1 - alpha) / |eta(u, v)|.

    Exact pp-wave diamond proposals are retained by the additional volume
    criterion ``w < Phi^4``.  Because a conformal transformation preserves
    null geodesics and the Weyl tensor while changing the volume density and
    adding positive Ricci curvature, the causal matrix is still generated by
    the exact pp-wave Synge world function.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    alpha = float(alpha)
    omega_W = float(omega_W)
    if not (0.0 <= alpha <= 0.65):
        raise ValueError("alpha must satisfy 0 <= alpha <= 0.65")
    if not (0.0 <= omega_W <= OMEGA_MAX):
        raise ValueError(f"omega_W must satisfy 0 <= omega_W <= {OMEGA_MAX}")
    rng = np.random.default_rng(seed)
    pts = _conformal_rejection_sample(n, alpha, omega_W, rng, theta=theta)
    u, v, x, y, x_lab, y_lab = (pts[:, i] for i in range(6))
    two_sigma = synge_2sigma(u, v, x, y, omega_W)
    du = u[None, :] - u[:, None]
    D = np.triu((du > 0.0) & (two_sigma < 0.0), k=1)
    if check:
        n_bad = transitivity_violations(D, device=device)
        if n_bad != 0:
            raise AssertionError(f"causal matrix is not transitive: {n_bad} violations")
    eta = -1.0 - alpha + alpha * (u + v)
    phi = (1.0 - alpha) / np.abs(eta)
    coords = {
        "u": u, "v": v, "x": x, "y": y,
        "x_tilde": x, "y_tilde": y,
        "x_lab": x_lab, "y_lab": y_lab,
        "z": (v - u) / math.sqrt(2.0),
        "eta": eta, "phi": phi,
    }
    return D, coords


def sprinkle_ppwave_diamond_4d_chunked(
    n: int,
    omega: float = 0.0,
    seed: int = 42,
    device: Optional[str] = None,
    theta: float = 0.0,
    chunk: int = 512,
    check: bool = True,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Memory-safe chunked equivalent of the exact pp-wave diamond."""
    if n < 2:
        raise ValueError("n must be >= 2")
    omega = float(omega)
    if not (0.0 <= omega <= OMEGA_MAX):
        raise ValueError(f"omega must satisfy 0 <= omega <= {OMEGA_MAX}")
    rng = np.random.default_rng(seed)
    pts = _rejection_sample(n, omega, rng, theta=theta)
    u, v, x, y = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
    x_lab, y_lab = pts[:, 4], pts[:, 5]
    use_gpu = torch.cuda.is_available() and (device is None or str(device) != "cpu")
    dev = torch.device("cuda" if use_gpu else "cpu")
    D = torch.zeros((n, n), dtype=torch.bool, device=dev)
    u_t = torch.as_tensor(u, dtype=torch.float64, device=dev)
    v_t = torch.as_tensor(v, dtype=torch.float64, device=dev)
    x_t = torch.as_tensor(x, dtype=torch.float64, device=dev)
    y_t = torch.as_tensor(y, dtype=torch.float64, device=dev)
    for start in range(0, n, int(chunk)):
        stop = min(start + int(chunk), n)
        block = _synge_2sigma_rows_torch(u_t, v_t, x_t, y_t, omega, start, stop)
        du = u_t[None, :] - u_t[start:stop, None]
        D[start:stop] = (du > 0.0) & (block < 0.0)
    D = torch.triu(D, diagonal=1)
    D_np = D.cpu().numpy().astype(bool, copy=False)
    if check:
        Db = torch.as_tensor(D_np, device=dev, dtype=torch.bool)
        Df = Db.to(torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = False
        for start in range(0, n, int(chunk)):
            stop = min(start + int(chunk), n)
            bad = ((Df[start:stop] @ Df) > 0) & (~Db[start:stop])
            if bool(bad.any().item()):
                raise AssertionError("causal matrix is not transitive")
    coords = {
        "u": u, "v": v, "x": x, "y": y,
        "x_tilde": x, "y_tilde": y,
        "x_lab": x_lab, "y_lab": y_lab,
        "z": (v - u) / math.sqrt(2.0),
    }
    return D_np, coords


def sprinkle_conformal_ds_ppwave_4d_chunked(
    n: int,
    alpha: float = 0.0,
    omega_W: float = 0.0,
    theta: float = 0.0,
    seed: int = 42,
    device: Optional[str] = None,
    check: bool = True,
    chunk: int = 512,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Chunked exact conformal ``dS4 x pp-wave`` causal diamond."""
    if n < 2:
        raise ValueError("n must be >= 2")
    alpha, omega_W = float(alpha), float(omega_W)
    if not (0.0 <= alpha <= 0.65):
        raise ValueError("alpha must satisfy 0 <= alpha <= 0.65")
    if not (0.0 <= omega_W <= OMEGA_MAX):
        raise ValueError(f"omega_W must satisfy 0 <= omega_W <= {OMEGA_MAX}")
    rng = np.random.default_rng(seed)
    pts = _conformal_rejection_sample(n, alpha, omega_W, rng, theta=theta)
    u, v, x, y, x_lab, y_lab = (pts[:, i] for i in range(6))
    use_gpu = torch.cuda.is_available() and (device is None or str(device) != "cpu")
    dev = torch.device("cuda" if use_gpu else "cpu")
    D = torch.zeros((n, n), dtype=torch.bool, device=dev)
    u_t = torch.as_tensor(u, dtype=torch.float64, device=dev)
    v_t = torch.as_tensor(v, dtype=torch.float64, device=dev)
    x_t = torch.as_tensor(x, dtype=torch.float64, device=dev)
    y_t = torch.as_tensor(y, dtype=torch.float64, device=dev)
    for start in range(0, n, int(chunk)):
        stop = min(start + int(chunk), n)
        block = _synge_2sigma_rows_torch(u_t, v_t, x_t, y_t, omega_W, start, stop)
        du = u_t[None, :] - u_t[start:stop, None]
        D[start:stop] = (du > 0.0) & (block < 0.0)
    D = torch.triu(D, diagonal=1)
    D_np = D.cpu().numpy().astype(bool, copy=False)
    if check:
        Db = torch.as_tensor(D_np, device=dev, dtype=torch.bool)
        Df = Db.to(torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = False
        for start in range(0, n, int(chunk)):
            stop = min(start + int(chunk), n)
            bad = ((Df[start:stop] @ Df) > 0) & (~Db[start:stop])
            if bool(bad.any().item()):
                raise AssertionError("conformal causal matrix is not transitive")
    eta = -1.0 - alpha + alpha * (u + v)
    phi = (1.0 - alpha) / np.abs(eta)
    coords = {
        "u": u, "v": v, "x": x, "y": y,
        "x_tilde": x, "y_tilde": y,
        "x_lab": x_lab, "y_lab": y_lab,
        "z": (v - u) / math.sqrt(2.0), "eta": eta, "phi": phi,
    }
    return D_np, coords


def sprinkle_boosted_ppwave_diamond_4d(
    n: int,
    omega: float = 0.85,
    eta_boost: float = 0.0,
    seed: int = 42,
    device: Optional[str] = None,
    check: bool = True,
    chunk: int = 512,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Exact Lorentz-boosted pp-wave diamond in original Brinkmann coords.

    The unboosted diamond is sampled exactly, then null coordinates are mapped
    by ``u -> exp(eta) u`` and ``v -> exp(-eta) v``.  The metric frequency in
    the original Brinkmann frame stays ``omega``, while the boosted diamond
    samples the effective frequency ``omega * exp(eta)``.  Causality is
    evaluated row-wise with the exact Synge world function.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    omega = float(omega)
    eta_boost = float(eta_boost)
    if not (0.0 <= omega <= OMEGA_MAX):
        raise ValueError(f"omega must satisfy 0 <= omega <= {OMEGA_MAX}")
    rng = np.random.default_rng(seed)
    pts0 = _rejection_sample(n, omega, rng, theta=0.0)
    scale_u = math.exp(eta_boost)
    scale_v = math.exp(-eta_boost)
    u = pts0[:, 0] * scale_u
    v = pts0[:, 1] * scale_v
    x, y = pts0[:, 2], pts0[:, 3]
    use_gpu = torch.cuda.is_available() and (device is None or str(device) != "cpu")
    dev = torch.device("cuda" if use_gpu else "cpu")
    D = torch.zeros((n, n), dtype=torch.bool, device=dev)
    u_t = torch.as_tensor(u, dtype=torch.float64, device=dev)
    v_t = torch.as_tensor(v, dtype=torch.float64, device=dev)
    x_t = torch.as_tensor(x, dtype=torch.float64, device=dev)
    y_t = torch.as_tensor(y, dtype=torch.float64, device=dev)
    for start in range(0, n, int(chunk)):
        stop = min(start + int(chunk), n)
        block = _synge_2sigma_rows_torch(u_t, v_t, x_t, y_t, omega, start, stop)
        du = u_t[None, :] - u_t[start:stop, None]
        D[start:stop] = (du > 0.0) & (block < 0.0)
    D = torch.triu(D, diagonal=1)
    D_np = D.cpu().numpy().astype(bool, copy=False)
    if check:
        Db = torch.as_tensor(D_np, device=dev, dtype=torch.bool)
        Df = Db.to(torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = False
        for start in range(0, n, int(chunk)):
            stop = min(start + int(chunk), n)
            bad = ((Df[start:stop] @ Df) > 0) & (~Db[start:stop])
            if bool(bad.any().item()):
                raise AssertionError("boosted causal matrix is not transitive")
    coords = {
        "u": u, "v": v, "x": x, "y": y,
        "x_tilde": x, "y_tilde": y,
        "x_lab": pts0[:, 4], "y_lab": pts0[:, 5],
        "z": (v - u) / math.sqrt(2.0),
        "eta_boost": np.full(n, eta_boost, dtype=np.float64),
        "omega_eff": np.full(n, omega * scale_u, dtype=np.float64),
    }
    return D_np, coords
