"""Exact 4D curved-spacetime universe generators (Exp 02).

Every generator returns ``(C, t_coords, R_tilde)``:

- ``C``: strictly upper-triangular boolean causal matrix ``[N, N]`` ordered by
  ascending time, ``C[i, j] = True`` iff ``i ≺ j`` (hence ``i < j``);
- ``t_coords``: node time coordinate array ``[N]`` (ascending);
- ``R_tilde = R * l^2``: exact dimensionless curvature scalar, with
  ``l = (V / N)^(1/4)`` the mean spacing of the discrete universe.

Generators
----------
- ``sprinkle_minkowski_torus_4d``: flat 4D slab ``t in [0, h]`` (``h < 0.5`` so
  that no light cone wraps around the torus) with periodic spatial slices
  ``x in [0, 1)^3``; ``R_tilde = 0``.
- ``sprinkle_desitter_4d``: global 4D de Sitter ``dS_4`` in closed slicing,

      ds^2 = (H^2 cos^2 T)^{-1} (-dT^2 + dOmega_3^2),   T in [-T_max, T_max],

  with ``T_max < 1.4`` (the exact no-wrap-around condition on ``S^3`` is
  ``2 T_max < pi``, i.e. ``T_max < pi/2 ~= 1.5708``; the code keeps a safety
  margin and asserts ``T_max < 1.4``).  ``T`` is sampled by exact inverse CDF
  of the 4-volume element ``dT / cos^4 T`` (no rejection, no approximation);
  ``x`` is uniform on the unit 3-sphere.

All geometry runs on the GPU in FP64, row-chunked and fully vectorised (no
Python pair loops); TF32 is explicitly disabled.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
from scipy.optimize import brentq

__all__ = [
    "sprinkle_minkowski_torus_4d",
    "sprinkle_desitter_4d",
    "sprinkle_desitter_diamond_4d",
    "sprinkle_nariai_diamond_4d",
    "sprinkle_kasner_typeD_4d",
    "sprinkle_kasner_typeI_4d",
    "sprinkle_kasner_u_4d",
    "schwarzschild_optical_distance",
    "schwarzschild_waist_half_widths",
    "sprinkle_schwarzschild_diamond_4d",
]

DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROW_CHUNK = 512


def _resolve_device(device: Optional[str]) -> torch.device:
    """Return the compute device after switching TF32 off (project rule)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device(device or DEFAULT_DEVICE)


def _torus_distance_matrix(x: torch.Tensor, chunk: int = ROW_CHUNK) -> torch.Tensor:
    """Periodic Euclidean distance matrix on the 3-torus ``[0, 1)^3``.

    ``Delta x_a = min(|x_ia - x_ja|, 1 - |x_ia - x_ja|)`` and
    ``r_ij = sqrt(sum_a Delta x_a^2)``.  Evaluated in row blocks of ``chunk``
    rows to keep the peak GPU memory bounded.
    """
    N = int(x.shape[0])
    out = torch.empty((N, N), dtype=x.dtype, device=x.device)
    for start in range(0, N, chunk):
        stop = min(start + chunk, N)
        d = torch.abs(x[start:stop, None, :] - x[None, :, :])   # [c, N, 3]
        d = torch.minimum(d, 1.0 - d)                           # periodic wrap
        out[start:stop] = torch.sqrt((d * d).sum(dim=-1))
    return out


def _sphere_distance_matrix(u: torch.Tensor, chunk: int = ROW_CHUNK) -> torch.Tensor:
    """Geodesic angle matrix on the unit 3-sphere.

    ``psi_ij = arccos(clip(u_i . u_j, -1, 1))`` with the dot product evaluated
    in FP64, so that ``arccos`` stays accurate for small angles.
    """
    N = int(u.shape[0])
    out = torch.empty((N, N), dtype=u.dtype, device=u.device)
    for start in range(0, N, chunk):
        stop = min(start + chunk, N)
        dot = u[start:stop] @ u.t()                              # [c, N] FP64
        out[start:stop] = torch.arccos(torch.clamp(dot, -1.0, 1.0))
    return out


def sprinkle_minkowski_torus_4d(
    N: int,
    h: float = 0.46,
    seed: int = 42,
    device: Optional[str] = None,
    chunk: int = ROW_CHUNK,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Flat 4D slab on a periodic 3-torus (``R_tilde = 0``).

    ``N`` points are uniform in ``t in [0, h]`` and ``x in [0, 1)^3``, sorted by
    ascending ``t``.  Causality::

        i ≺ j  <=>  (t_j - t_i) > r_ij,   r_ij the periodic 3-torus distance

    ``h < 0.5`` guarantees that no past light cone can wrap around the torus,
    so the induced causal order is exactly that of 4D Minkowski space.
    """
    if N < 1:
        raise ValueError("N must be >= 1")
    if not (0.0 < h < 0.5):
        raise ValueError("h must satisfy 0 < h < 0.5 (no light-cone wrap-around)")

    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, h, N)
    x = rng.random((N, 3))
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]

    dev = _resolve_device(device)
    with torch.no_grad():
        t_t = torch.as_tensor(t, dtype=torch.float64, device=dev)
        x_t = torch.as_tensor(x, dtype=torch.float64, device=dev)
        r = _torus_distance_matrix(x_t, chunk)
        dt = t_t[None, :] - t_t[:, None]                        # dt[i, j] = t_j - t_i
        C = torch.triu(dt > r, diagonal=1)
        C_np = C.cpu().numpy().astype(bool, copy=False)
        del r, dt, C
    return C_np, np.asarray(t, dtype=np.float64), 0.0


def _inverse_cdf_ds4_time(
    N: int, T_max: float, rng: np.random.Generator
) -> Tuple[np.ndarray, float, float]:
    """Exact inverse-CDF sampling of the dS4 conformal time ``T``.

    The closed-slicing 4-volume element is ``dT / cos^4 T``, hence the CDF in
    ``y = tan T`` is ``U(y) = y + y^3 / 3``.  Sampling ``u ~ U(-U_max, U_max)``
    is inverted by the stable Cardano root of ``y^3 + 3 y = 3 u``.
    """
    y_max = math.tan(T_max)
    U_max = y_max + y_max**3 / 3.0
    u = rng.uniform(-U_max, U_max, N)
    half = 1.5 * np.abs(u)
    a = np.cbrt(half + np.sqrt(half**2 + 1.0))
    y = np.sign(u) * (a - 1.0 / a)
    if np.max(np.abs(y + y**3 / 3.0 - u)) > 1e-12 * max(1.0, U_max):
        raise AssertionError("inverse-CDF solve for dS4 time lost precision")
    return np.arctan(y), y_max, U_max


def sprinkle_desitter_4d(
    N: int,
    T_max: float = 0.6,
    seed: int = 42,
    device: Optional[str] = None,
    chunk: int = ROW_CHUNK,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Global 4D de Sitter universe ``dS_4`` in closed slicing.

    ``ds^2 = (H^2 cos^2 T)^{-1} (-dT^2 + dOmega_3^2)`` with ``T`` sampled
    exactly from the 4-volume measure (inverse CDF) and ``x`` uniform on the
    unit ``S^3``.  Points are sorted by ascending ``T``.  Causality::

        i ≺ j  <=>  (T_j - T_i) > psi_ij,   psi_ij the S^3 geodesic angle

    ``T_max < 1.4`` excludes wrap-around of the light cones on ``S^3``: the
    exact condition is ``2 T_max < pi`` (no antipodal wrap-around), and the
    assertion keeps a margin at ``T_max < 1.4 < pi / 2``.
    The exact dimensionless curvature is

        R_tilde = 24 pi / sqrt(N) * sqrt(y_max + y_max^3 / 3),  y_max = tan T_max.
    """
    if N < 1:
        raise ValueError("N must be >= 1")
    if not (0.0 < T_max < 1.4):
        raise ValueError("T_max must satisfy 0 < T_max < 1.4 (no S^3 wrap-around)")

    rng = np.random.default_rng(seed)
    T, y_max, _U_max = _inverse_cdf_ds4_time(N, T_max, rng)
    z = rng.standard_normal((N, 4))
    u = z / np.linalg.norm(z, axis=1, keepdims=True)
    order = np.argsort(T, kind="stable")
    T, u = T[order], u[order]

    dev = _resolve_device(device)
    with torch.no_grad():
        T_t = torch.as_tensor(T, dtype=torch.float64, device=dev)
        u_t = torch.as_tensor(u, dtype=torch.float64, device=dev)
        psi = _sphere_distance_matrix(u_t, chunk)
        dT = T_t[None, :] - T_t[:, None]                        # dT[i, j] = T_j - T_i
        C = torch.triu(dT > psi, diagonal=1)
        C_np = C.cpu().numpy().astype(bool, copy=False)
        del psi, dT, C

    R_tilde = 24.0 * math.pi / math.sqrt(N) * math.sqrt(y_max + y_max**3 / 3.0)
    return C_np, np.asarray(T, dtype=np.float64), float(R_tilde)


def sprinkle_desitter_diamond_4d(
    n: int,
    alpha: float = 0.5,
    seed: int = 42,
    device: Optional[str] = None,
    check: bool = True,
) -> Tuple[np.ndarray, float]:
    """Exact single causal diamond in 4D de Sitter (Poincare conformal coords).

    Metric::

        ds^2 = (H eta)^{-2} (-d eta^2 + dx^2 + dy^2 + dz^2),

    diamond ``|eta + 1| + ||x||_2 < alpha`` with ``0 < alpha <= 0.75``
    (``eta in [-1 - alpha, -1 + alpha]``, hence ``eta < 0``).  The metric is
    conformally flat with constant positive Ricci curvature and strictly zero
    Weyl curvature; the exact dimensionless curvature scalar is::

        R tau^2 = 12 [ln((1 + alpha) / (1 - alpha))]^2.

    Sampling is exact vectorised rejection sampling on the enclosing box
    ``[-1 - alpha, -1 + alpha] x [-alpha, alpha]^3``: points are kept iff the
    geometric diamond criterion and the exact volume-element weight
    ``w < ((1 - alpha) / |eta|)^4`` both hold (``sqrt(-g) ~ |eta|^{-4}``), so
    exactly ``n`` points are returned with zero volume bias.  Causality in
    conformal coordinates is exactly ``eta_j - eta_i > ||x_j - x_i||_2`` and
    the returned matrix is strictly upper triangular; strict transitivity is
    asserted (zero violations).

    Returns ``(D, R_tau2)`` with ``D`` boolean ``[n, n]`` and ``R_tau2`` the
    exact dimensionless curvature scalar.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    alpha = float(alpha)
    if not (0.0 < alpha <= 0.75):
        raise ValueError("alpha must satisfy 0 < alpha <= 0.75")

    rng = np.random.default_rng(seed)
    eta_lo, eta_hi = -1.0 - alpha, -1.0 + alpha
    chunks = []
    have = 0
    while have < n:
        m = max(4 * (n - have), 1024)
        eta = rng.uniform(eta_lo, eta_hi, m)
        x = rng.uniform(-alpha, alpha, (m, 3))
        geom = (np.abs(eta + 1.0) + np.linalg.norm(x, axis=1)) < alpha
        w = rng.random(m)
        accept = geom & (w < ((1.0 - alpha) / np.abs(eta)) ** 4)
        if accept.any():
            chunks.append(np.column_stack([eta[accept], x[accept]]))
            have += int(accept.sum())
    pts = np.concatenate(chunks, axis=0)[:n]
    order = np.argsort(pts[:, 0], kind="stable")
    pts = pts[order]
    eta = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
    x = np.ascontiguousarray(pts[:, 1:], dtype=np.float64)

    dev = _resolve_device(device)
    with torch.no_grad():
        eta_t = torch.as_tensor(eta, dtype=torch.float64, device=dev)
        x_t = torch.as_tensor(x, dtype=torch.float64, device=dev)
        out = torch.empty((n, n), dtype=torch.bool, device=dev)
        for start in range(0, n, ROW_CHUNK):
            stop = min(start + ROW_CHUNK, n)
            diff = x_t[start:stop, None, :] - x_t[None, :, :]
            dist = torch.sqrt((diff * diff).sum(dim=-1))
            deta = eta_t[None, :] - eta_t[start:stop, None]
            out[start:stop] = deta > dist
        D = torch.triu(out, diagonal=1)
        D_np = D.cpu().numpy().astype(bool, copy=False)
        if check:
            Df = torch.as_tensor(D_np, device=dev).to(torch.float32)
            bad = ((Df @ Df) > 0) & (~torch.as_tensor(D_np, device=dev))
            n_bad = int(bad.sum().item())
            if n_bad != 0:
                raise AssertionError(f"causal matrix is not transitive: {n_bad} violations")
        del eta_t, x_t, out, D

    R_tau2 = 12.0 * (math.log((1.0 + alpha) / (1.0 - alpha))) ** 2
    return D_np, float(R_tau2)


def sprinkle_nariai_diamond_4d(
    n: int,
    eta0: float = 0.95,
    seed: int = 42,
    device: Optional[str] = None,
    check: bool = True,
) -> Tuple[np.ndarray, dict]:
    """Exact causal diamond in Nariai ``dS_2 x S^2`` (Petrov Type D).

    Metric::

        ds^2 = (-d eta^2 + d chi^2) / cos^2(eta)
               + d theta^2 + sin^2(theta) d phi^2,

    with ``0 < eta0 <= 1.05``.  The volume element is
    ``sec^2(eta) sin(theta)``.  Sampling ``tan(eta)`` uniformly, ``chi``
    uniformly, and ``(nx, ny, nz)`` uniformly on the spherical cap
    ``theta <= acosh(sec(eta0))`` is therefore exactly volume-weighted.

    The diamond has bottom ``(-eta0, 0, e_z)`` and top
    ``(+eta0, 0, e_z)``.  Causality is evaluated from the exact ``dS2``
    embedding Lorentz product and the exact ``S2`` geodesic distance, in
    row-chunked FP64 CUDA matmuls.  The matrix is strictly upper triangular
    and its transitive closure is asserted to agree with itself exactly.

    Returns ``(D, coords)`` where ``coords`` contains ``eta, chi, nx, ny,
    nz``.  Coordinates are only for post-hoc Type-D radial-axis validation.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    eta0 = float(eta0)
    if not (0.0 < eta0 <= 1.05):
        raise ValueError("eta0 must satisfy 0 < eta0 <= 1.05")

    rng = np.random.default_rng(seed)
    tan0 = math.tan(eta0)
    cos_eta0 = math.cos(eta0)
    sin_eta0 = math.sin(eta0)
    chunks = []
    have = 0
    while have < n:
        m = max(4 * (n - have), 1024)
        ut = rng.uniform(-tan0, tan0, m)
        eta = np.arctan(ut)
        chi = rng.uniform(-eta0, eta0, m)
        nz = rng.uniform(cos_eta0, 1.0, m)
        phi = rng.uniform(0.0, 2.0 * math.pi, m)
        r_perp = np.sqrt(np.maximum(1.0 - nz * nz, 0.0))
        nx = r_perp * np.cos(phi)
        ny = r_perp * np.sin(phi)
        theta = np.arccos(np.clip(nz, -1.0, 1.0))
        cosh_theta = np.cosh(theta)
        sec_product = cos_eta0 * np.cos(eta)
        cos_chi = np.cos(chi)
        z_bot = (cos_chi + sin_eta0 * np.sin(eta)) / sec_product
        z_top = (cos_chi - sin_eta0 * np.sin(eta)) / sec_product
        ok = (
            (eta + eta0 > np.abs(chi))
            & (eta0 - eta > np.abs(chi))
            & (z_bot > cosh_theta)
            & (z_top > cosh_theta)
        )
        if ok.any():
            chunks.append(
                np.column_stack([eta[ok], chi[ok], nx[ok], ny[ok], nz[ok]])
            )
            have += int(ok.sum())
    pts = np.concatenate(chunks, axis=0)[:n]
    pts = pts[np.argsort(pts[:, 0], kind="stable")]
    eta = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
    chi = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
    nx = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
    ny = np.ascontiguousarray(pts[:, 3], dtype=np.float64)
    nz = np.ascontiguousarray(pts[:, 4], dtype=np.float64)

    dev = _resolve_device(device)
    with torch.no_grad():
        eta_t = torch.as_tensor(eta, dtype=torch.float64, device=dev)
        chi_t = torch.as_tensor(chi, dtype=torch.float64, device=dev)
        sphere = torch.as_tensor(np.column_stack([nx, ny, nz]), dtype=torch.float64, device=dev)
        tan_t = torch.tan(eta_t)
        sec_t = 1.0 / torch.cos(eta_t)
        out = torch.empty((n, n), dtype=torch.bool, device=dev)
        for start in range(0, n, ROW_CHUNK):
            stop = min(start + ROW_CHUNK, n)
            et = eta_t[start:stop]
            ct = chi_t[start:stop]
            dst = torch.abs(chi_t[None, :] - ct[:, None])
            deta = eta_t[None, :] - et[:, None]
            z = (
                -tan_t[start:stop, None] * tan_t[None, :]
                + (sec_t[start:stop, None] * sec_t[None, :])
                * torch.cos(chi_t[None, :] - ct[:, None])
            )
            dot = sphere[start:stop] @ sphere.t()
            dtheta = torch.acos(torch.clamp(dot, -1.0, 1.0))
            out[start:stop] = (deta > dst) & (z > torch.cosh(dtheta))
        D = torch.triu(out, diagonal=1)
        D_np = D.cpu().numpy().astype(bool, copy=False)
        if check:
            Db = torch.as_tensor(D_np, device=dev, dtype=torch.bool)
            Df = Db.to(torch.float32)
            bad = ((Df @ Df) > 0) & (~Db)
            n_bad = int(bad.sum().item())
            if n_bad != 0:
                raise AssertionError(f"causal matrix is not transitive: {n_bad} violations")
        del eta_t, chi_t, sphere, tan_t, sec_t, out, D

    coords = {"eta": eta, "chi": chi, "nx": nx, "ny": ny, "nz": nz}
    return D_np, coords


_KASNER_GL_ORDER = 24


def _kasner_type_d_directions() -> np.ndarray:
    return np.linspace(0.0, 0.5 * math.pi, 96, dtype=np.float64)


def _kasner_type_i_directions() -> np.ndarray:
    axes = np.eye(3, dtype=np.float64)
    rng = np.random.default_rng(2028)
    points = np.abs(rng.standard_normal((253, 3)))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    return np.vstack([axes, points])


def _kasner_support_torch(
    t_np: np.ndarray,
    rho: float,
    directions: np.ndarray,
    kind: str,
    dev: torch.device,
    gl_order: int = _KASNER_GL_ORDER,
    chunk: int = 256,
) -> torch.Tensor:
    """Evaluate Gauss-Legendre cumulative support functions in FP64."""
    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(gl_order))
    nodes = torch.as_tensor(nodes_np, dtype=torch.float64, device=dev)
    weights = torch.as_tensor(weights_np, dtype=torch.float64, device=dev)
    t = torch.as_tensor(np.asarray(t_np, dtype=np.float64), dtype=torch.float64, device=dev)
    t = torch.clamp(t, min=rho, max=1.0)
    if kind == "D":
        a = rho ** (1.0 / 3.0)
        power = 1.0 / 3.0
        phi = torch.as_tensor(directions, dtype=torch.float64, device=dev)
        cos2 = torch.cos(phi) ** 2
        sin2 = torch.sin(phi) ** 2
    else:
        a = rho ** (1.0 / 7.0)
        power = 1.0 / 7.0
        k = torch.as_tensor(directions, dtype=torch.float64, device=dev)
        k12 = (k[:, 0] ** 2)[None, :, None]
        k22 = (k[:, 1] ** 2)[None, :, None]
        k32 = (k[:, 2] ** 2)[None, :, None]
    b = torch.pow(t, power)
    out = torch.empty((t.numel(), len(directions)), dtype=torch.float64, device=dev)
    for start in range(0, t.numel(), chunk):
        stop = min(start + chunk, t.numel())
        half = 0.5 * (b[start:stop] - a)
        mid = 0.5 * (b[start:stop] + a)
        w = mid[:, None, None] + half[:, None, None] * nodes[None, None, :]
        w2 = w * w
        if kind == "D":
            w6 = w2 * w2 * w2
            integrand = 3.0 * torch.sqrt(
                cos2[None, :, None] * w6 + sin2[None, :, None]
            )
        else:
            w6 = w2 * w2 * w2
            w16 = (w2 * w2) ** 4
            integrand = 7.0 * torch.sqrt(
                k12 * w16 + k22 * w6 + k32
            )
        out[start:stop] = half[:, None] * torch.sum(
            integrand * weights[None, None, :], dim=2
        )
    return out


def _sample_kasner_points(
    n: int,
    rho: float,
    kind: str,
    rng: np.random.Generator,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.device]:
    dev = _resolve_device(device)
    if kind == "D":
        x_max = (3.0 / 8.0) * (1.0 - rho ** (4.0 / 3.0))
        r_max = (3.0 / 2.0) * (1.0 - rho ** (1.0 / 3.0))
        directions = _kasner_type_d_directions()
    else:
        x_max = (7.0 / 18.0) * (1.0 - rho ** (9.0 / 7.0))
        y_max = (7.0 / 8.0) * (1.0 - rho ** (4.0 / 7.0))
        z_max = (7.0 / 2.0) * (1.0 - rho ** (1.0 / 7.0))
        directions = _kasner_type_i_directions()

    f_end = _kasner_support_torch(
        np.ones(1, dtype=np.float64), rho, directions, kind, dev, chunk=1
    )[0]
    chunks = []
    accepted = 0
    while accepted < n:
        m = max(4 * (n - accepted), 4096)
        u_t = rng.random(m)
        t = np.sqrt(rho * rho + u_t * (1.0 - rho * rho))
        x = rng.uniform(-x_max, x_max, m)
        if kind == "D":
            radius = r_max * np.sqrt(rng.random(m))
            angle = rng.uniform(0.0, 2.0 * math.pi, m)
            y = radius * np.cos(angle)
            z = radius * np.sin(angle)
        else:
            y = rng.uniform(-y_max, y_max, m)
            z = rng.uniform(-z_max, z_max, m)
        f = _kasner_support_torch(t, rho, directions, kind, dev)
        margin = torch.minimum(f, f_end[None, :] - f)
        if kind == "D":
            xt = torch.as_tensor(np.abs(x), dtype=torch.float64, device=dev)[:, None]
            rt = torch.as_tensor(
                np.sqrt(y * y + z * z), dtype=torch.float64, device=dev
            )[:, None]
            phi = torch.as_tensor(directions, dtype=torch.float64, device=dev)
            content = xt * torch.cos(phi)[None, :] + rt * torch.sin(phi)[None, :]
        else:
            xt = torch.as_tensor(np.abs(x), dtype=torch.float64, device=dev)[:, None]
            yt = torch.as_tensor(np.abs(y), dtype=torch.float64, device=dev)[:, None]
            zt = torch.as_tensor(np.abs(z), dtype=torch.float64, device=dev)[:, None]
            k = torch.as_tensor(directions, dtype=torch.float64, device=dev)
            content = (
                xt * k[None, :, 0] + yt * k[None, :, 1] + zt * k[None, :, 2]
            )
        ok = torch.all(content <= margin, dim=1).cpu().numpy()
        if ok.any():
            chunks.append(np.column_stack([t[ok], x[ok], y[ok], z[ok]]))
            accepted += int(ok.sum())
    pts = np.concatenate(chunks, axis=0)[:n]
    order = np.argsort(pts[:, 0], kind="stable")
    pts = pts[order]
    t = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
    x = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
    y = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
    z = np.ascontiguousarray(pts[:, 3], dtype=np.float64)
    f_final = _kasner_support_torch(t, rho, directions, kind, dev)
    return pts, f_final, directions, dev


def _kasner_causal_matrix(
    pts: np.ndarray,
    support: torch.Tensor,
    directions: np.ndarray,
    kind: str,
    dev: torch.device,
    check: bool,
) -> np.ndarray:
    n = int(pts.shape[0])
    t = torch.as_tensor(pts[:, 0], dtype=torch.float64, device=dev)
    x = torch.as_tensor(pts[:, 1], dtype=torch.float64, device=dev)
    y = torch.as_tensor(pts[:, 2], dtype=torch.float64, device=dev)
    z = torch.as_tensor(pts[:, 3], dtype=torch.float64, device=dev)
    cand_i = []
    cand_j = []
    if kind == "D":
        f0 = support[:, 0]
        f90 = support[:, -1]
    else:
        f0, f1, f2 = support[:, 0], support[:, 1], support[:, 2]
    for start in range(0, n, ROW_CHUNK):
        stop = min(start + ROW_CHUNK, n)
        dt = t[None, :] - t[start:stop, None]
        dx = torch.abs(x[None, :] - x[start:stop, None])
        dy = y[None, :] - y[start:stop, None]
        dz = z[None, :] - z[start:stop, None]
        if kind == "D":
            dr = torch.sqrt(dy * dy + dz * dz)
            mask = (
                (dt > 0.0)
                & (dx <= f0[None, :] - f0[start:stop, None])
                & (dr <= f90[None, :] - f90[start:stop, None])
            )
        else:
            mask = (
                (dt > 0.0)
                & (dx <= f0[None, :] - f0[start:stop, None])
                & (torch.abs(dy) <= f1[None, :] - f1[start:stop, None])
                & (torch.abs(dz) <= f2[None, :] - f2[start:stop, None])
            )
        pos = torch.nonzero(mask, as_tuple=False)
        if pos.numel():
            cand_i.append(pos[:, 0] + start)
            cand_j.append(pos[:, 1])
    if not cand_i:
        return np.zeros((n, n), dtype=bool)
    ci = torch.cat(cand_i)
    cj = torch.cat(cand_j)
    dx_abs = torch.abs(x[cj] - x[ci])
    dy_abs = torch.abs(y[cj] - y[ci])
    dz_abs = torch.abs(z[cj] - z[ci])
    if kind == "D":
        dr = torch.sqrt(dy_abs * dy_abs + dz_abs * dz_abs)
        k = torch.as_tensor(directions, dtype=torch.float64, device=dev)
        cos_phi = torch.cos(k)
        sin_phi = torch.sin(k)
        ok = torch.ones(ci.numel(), dtype=torch.bool, device=dev)
        for m in range(1, len(directions) - 1):
            delta = support[cj, m] - support[ci, m]
            ok &= dx_abs * cos_phi[m] + dr * sin_phi[m] <= delta
            if (m - 1) % 8 == 7 and ci.numel() and not bool(ok.all().item()):
                keep = ok
                ci, cj, dx_abs, dy_abs, dz_abs, dr = (
                    ci[keep], cj[keep], dx_abs[keep], dy_abs[keep],
                    dz_abs[keep], dr[keep],
                )
                ok = torch.ones(ci.numel(), dtype=torch.bool, device=dev)
    else:
        k = torch.as_tensor(directions, dtype=torch.float64, device=dev)
        ok = torch.ones(ci.numel(), dtype=torch.bool, device=dev)
        for m in range(3, len(directions)):
            delta = support[cj, m] - support[ci, m]
            content = dx_abs * k[m, 0] + dy_abs * k[m, 1] + dz_abs * k[m, 2]
            ok &= content <= delta
            if (m - 3) % 8 == 7 and ci.numel() and not bool(ok.all().item()):
                keep = ok
                ci, cj, dx_abs, dy_abs, dz_abs = (
                    ci[keep], cj[keep], dx_abs[keep], dy_abs[keep], dz_abs[keep]
                )
                ok = torch.ones(ci.numel(), dtype=torch.bool, device=dev)
    D = torch.zeros((n, n), dtype=torch.bool, device=dev)
    if ci.numel():
        D[ci[ok], cj[ok]] = True
    D = torch.triu(D, diagonal=1)
    D_np = D.cpu().numpy().astype(bool, copy=False)
    if check:
        Df = D.to(torch.float32)
        bad = ((Df @ Df) > 0) & (~D)
        n_bad = int(bad.sum().item())
        if n_bad != 0:
            raise AssertionError(f"causal matrix is not transitive: {n_bad} violations")
    return D_np


def sprinkle_kasner_typeD_4d(
    n: int,
    rho: float = 0.12,
    seed: int = 42,
    device: Optional[str] = None,
    check: bool = True,
) -> Tuple[np.ndarray, dict]:
    """Exact vacuum Kasner Type D diamond with zero Ricci curvature."""
    if n < 2:
        raise ValueError("n must be >= 2")
    rho = float(rho)
    if not (0.04 <= rho < 1.0):
        raise ValueError("rho must satisfy 0.04 <= rho < 1")
    rng = np.random.default_rng(seed)
    pts, support, directions, dev = _sample_kasner_points(
        n, rho, "D", rng, device=device
    )
    D = _kasner_causal_matrix(pts, support, directions, "D", dev, check)
    coords = {
        "t": pts[:, 0].copy(), "x": pts[:, 1].copy(),
        "y": pts[:, 2].copy(), "z": pts[:, 3].copy(),
    }
    return D, coords


def sprinkle_kasner_typeI_4d(
    n: int,
    rho: float = 0.15,
    seed: int = 42,
    device: Optional[str] = None,
    check: bool = True,
) -> Tuple[np.ndarray, dict]:
    """Exact vacuum Kasner Type I diamond with zero Ricci curvature."""
    if n < 2:
        raise ValueError("n must be >= 2")
    rho = float(rho)
    if not (0.02 <= rho < 1.0):
        raise ValueError("rho must satisfy 0.02 <= rho < 1")
    rng = np.random.default_rng(seed)
    pts, support, directions, dev = _sample_kasner_points(
        n, rho, "I", rng, device=device
    )
    D = _kasner_causal_matrix(pts, support, directions, "I", dev, check)
    coords = {
        "t": pts[:, 0].copy(), "x": pts[:, 1].copy(),
        "y": pts[:, 2].copy(), "z": pts[:, 3].copy(),
    }
    return D, coords


def _kasner_circle_exponents(u: float) -> np.ndarray:
    """Lifshitz-Khalatnikov Kasner-circle exponents for ``u >= 1``."""
    u = float(u)
    if u < 1.0:
        raise ValueError("Kasner-circle parameter u must satisfy u >= 1")
    denom = 1.0 + u + u * u
    return np.array([
        -u / denom,
        (1.0 + u) / denom,
        u * (1.0 + u) / denom,
    ], dtype=np.float64)


def _composite_gl_4x32() -> Tuple[np.ndarray, np.ndarray]:
    """Four equal panels of 32-point Gauss-Legendre on [0, 1]."""
    nodes, weights = np.polynomial.legendre.leggauss(32)
    base_x = 0.5 * (nodes + 1.0)
    base_w = 0.5 * weights
    xs, ws = [], []
    for panel in range(4):
        xs.append((panel + base_x) / 4.0)
        ws.append(base_w / 4.0)
    return np.concatenate(xs), np.concatenate(ws)


_KASNER_U_X128, _KASNER_U_W128 = _composite_gl_4x32()


def _kasner_u_support_torch(
    t_np: np.ndarray,
    u: float,
    rho: float,
    directions: np.ndarray,
    dev: torch.device,
    chunk: int = 128,
) -> torch.Tensor:
    """Exact Kasner-circle lightcone support with 4x32 composite GL in time."""
    p = _kasner_circle_exponents(u)
    times = torch.as_tensor(
        np.asarray(t_np, dtype=np.float64), dtype=torch.float64, device=dev
    )
    xnodes = torch.as_tensor(_KASNER_U_X128, dtype=torch.float64, device=dev)
    weights = torch.as_tensor(_KASNER_U_W128, dtype=torch.float64, device=dev)
    k = torch.as_tensor(directions, dtype=torch.float64, device=dev)
    out = torch.empty((times.numel(), len(directions)), dtype=torch.float64, device=dev)
    for start in range(0, times.numel(), int(chunk)):
        stop = min(start + int(chunk), times.numel())
        upper = times[start:stop]
        width = torch.clamp(upper - rho, min=0.0)
        tt = rho + width[:, None] * xnodes[None, :]
        speed2 = torch.zeros(
            (stop - start, xnodes.numel(), len(directions)),
            dtype=torch.float64, device=dev,
        )
        for axis in range(3):
            speed2 += (tt ** (-2.0 * p[axis]))[:, :, None] * (k[:, axis] ** 2)[None, None, :]
        speed = torch.sqrt(torch.clamp_min(speed2, 0.0))
        out[start:stop] = width[:, None] * torch.sum(
            weights[None, :, None] * speed, dim=1
        )
    return out


def _sample_kasner_u_points(
    n: int,
    u: float,
    rho: float,
    rng: np.random.Generator,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, torch.Tensor, np.ndarray, torch.device]:
    p = _kasner_circle_exponents(u)
    directions = _kasner_type_i_directions()
    axes = p
    half_widths = np.array([
        0.5 * (1.0 - rho ** (1.0 - pi)) / (1.0 - pi) for pi in axes
    ], dtype=np.float64)
    dev = _resolve_device(device)
    f_end = _kasner_u_support_torch(
        np.ones(1, dtype=np.float64), u, rho, directions, dev, chunk=1
    )[0]
    chunks = []
    accepted = 0
    while accepted < n:
        m = max(4 * (n - accepted), 4096)
        draw = rng.random(m)
        t = np.sqrt(rho * rho + draw * (1.0 - rho * rho))
        x = rng.uniform(-half_widths[0], half_widths[0], m)
        y = rng.uniform(-half_widths[1], half_widths[1], m)
        z = rng.uniform(-half_widths[2], half_widths[2], m)
        support = _kasner_u_support_torch(t, u, rho, directions, dev)
        margin = torch.minimum(support, f_end[None, :] - support)
        k = torch.as_tensor(directions, dtype=torch.float64, device=dev)
        coords_t = torch.as_tensor(
            np.column_stack([np.abs(x), np.abs(y), np.abs(z)]),
            dtype=torch.float64, device=dev,
        )
        content = coords_t @ k.t()
        ok = torch.all(content <= margin, dim=1).cpu().numpy()
        if ok.any():
            chunks.append(np.column_stack([t[ok], x[ok], y[ok], z[ok]]))
            accepted += int(ok.sum())
    pts = np.concatenate(chunks, axis=0)[:n]
    pts = pts[np.argsort(pts[:, 0], kind="stable")]
    t = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
    f_final = _kasner_u_support_torch(t, u, rho, directions, dev)
    return pts, f_final, directions, dev


def sprinkle_kasner_u_4d(
    n: int,
    u: float = 1.0,
    rho: float = 0.08,
    seed: int = 42,
    device: Optional[str] = None,
    check: bool = True,
) -> Tuple[np.ndarray, dict]:
    """Exact vacuum Kasner-circle causal diamond for the full family ``u >= 1``."""
    if n < 2:
        raise ValueError("n must be >= 2")
    u = float(u)
    rho = float(rho)
    if u < 1.0:
        raise ValueError("u must satisfy u >= 1")
    if not (0.005 < rho < 1.0):
        raise ValueError("rho must satisfy 0.005 < rho < 1")
    rng = np.random.default_rng(seed)
    pts, support, directions, dev = _sample_kasner_u_points(
        n, u, rho, rng, device=device
    )
    D = _kasner_causal_matrix(pts, support, directions, "I", dev, check)
    coords = {
        "t": pts[:, 0].copy(), "x": pts[:, 1].copy(),
        "y": pts[:, 2].copy(), "z": pts[:, 3].copy(),
    }
    return D, coords


def _schwarzschild_radius(rho, M: float = 1.0):
    rho = np.asarray(rho, dtype=np.float64)
    return rho * (1.0 + M / (2.0 * rho)) ** 2


def _schwarzschild_isotropic_from_radius(r, M: float = 1.0):
    r = np.asarray(r, dtype=np.float64)
    disc = np.maximum(r * r - 2.0 * M * r, 0.0)
    return 0.5 * (r - M + np.sqrt(disc))


def _schwarzschild_tortoise(r, M: float = 1.0):
    r = np.asarray(r, dtype=np.float64)
    return r + 2.0 * M * np.log(r / (2.0 * M) - 1.0)


def _schwarzschild_optical_index(rho, M: float = 1.0):
    A = 1.0 + M / (2.0 * rho)
    B = 1.0 - M / (2.0 * rho)
    return A**3 / B


def _schwarzschild_volume_weight(rho, M: float = 1.0):
    A = 1.0 + M / (2.0 * rho)
    B = 1.0 - M / (2.0 * rho)
    return B * A**5


def _optical_action_plain(
    c: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    e2: torch.Tensor,
    L: torch.Tensor,
    M: torch.Tensor,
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
    q = base + (L[:, None] * E)[:, :, None] * e2[:, None, :]
    qp = dx[:, None, :] + (L[:, None] * Ep)[:, :, None] * e2[:, None, :]
    rho = torch.linalg.vector_norm(q, dim=-1)
    valid = torch.all(rho > 0.500001, dim=1)
    safe_rho = torch.clamp(rho, min=0.500001)
    A = 1.0 + M[:, None] / (2.0 * safe_rho)
    B = 1.0 - M[:, None] / (2.0 * safe_rho)
    n = A**3 / B
    speed = torch.linalg.vector_norm(qp, dim=-1)
    energy = torch.sum(weights[None, :] * n * speed, dim=1)
    return torch.where(valid, energy, torch.full_like(energy, float("inf")))


def _optical_grad_hess_batch(
    c: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    e2: torch.Tensor,
    L: torch.Tensor,
    M: torch.Tensor,
    s_nodes: torch.Tensor,
    weights: torch.Tensor,
    sin_mat: torch.Tensor,
    cos_mat: torch.Tensor,
    mode_k: torch.Tensor,
):
    """Analytic FP64 gradient and Hessian of the five-mode optical action."""
    dx = x2 - x1
    E = c @ sin_mat.t()
    Ep = (c * mode_k[None, :]) @ cos_mat.t()
    C_mat = cos_mat * mode_k[None, :]
    base = x1[:, None, :] + s_nodes[None, :, None] * dx[:, None, :]
    q = base + (L[:, None] * E)[:, :, None] * e2[:, None, :]
    rho = torch.linalg.vector_norm(q, dim=-1)
    safe_rho = torch.clamp(rho, min=0.500001)
    qe = torch.sum(q * e2[:, None, :], dim=-1)
    a = qe / safe_rho

    Mv = M[:, None]
    x = Mv / (2.0 * safe_rho)
    A = 1.0 + x
    B = 1.0 - x
    n = A**3 / B
    log1 = 3.0 / A + 1.0 / B
    nx = n * log1
    nxx = n * (log1 * log1 - 3.0 / (A * A) + 1.0 / (B * B))
    x1d = -x / safe_rho
    x2d = 2.0 * x / (safe_rho * safe_rho)
    n1 = nx * x1d
    n2 = nxx * x1d * x1d + nx * x2d

    p = dx[:, None, :] + (L[:, None] * Ep)[:, :, None] * e2[:, None, :]
    speed = torch.linalg.vector_norm(p, dim=-1)
    h = speed / torch.clamp(L[:, None], min=1.0e-15)
    h1 = Ep / h
    h2 = 1.0 / (h * h * h)

    a_ss = (n2 * a * a + n1 * (1.0 - a * a) / safe_rho) * h
    b_sc = n1 * a * h1
    c_cc = n * h2
    Hss = torch.einsum(
        "bn,ni,nj->bij", weights[None, :] * a_ss, sin_mat, sin_mat
    )
    Hsc = torch.einsum(
        "bn,ni,nj->bij", weights[None, :] * b_sc, sin_mat, C_mat
    )
    Hcc = torch.einsum(
        "bn,ni,nj->bij", weights[None, :] * c_cc, C_mat, C_mat
    )
    hess = (
        L.pow(3)[:, None, None] * Hss
        + L.pow(2)[:, None, None] * (Hsc + Hsc.transpose(1, 2))
        + L[:, None, None] * Hcc
    )

    g_rho = torch.einsum(
        "bn,ni->bi", weights[None, :] * n1 * a * h, sin_mat
    )
    g_ep = torch.einsum(
        "bn,ni->bi", weights[None, :] * n * h1, C_mat
    )
    grad = (L * L)[:, None] * g_rho + L[:, None] * g_ep
    hess = torch.where(
        torch.all(rho > 0.500001, dim=1)[:, None, None],
        hess,
        torch.full_like(hess, float("nan")),
    )
    return grad, hess


def _optical_geodesic_batch(
    x1: torch.Tensor, x2: torch.Tensor, M: torch.Tensor
) -> torch.Tensor:
    """High-precision FP64 variational optical geodesics for non-collinear pairs."""
    return _optical_geodesic_solve_batch(x1, x2, M)[0]


def _optical_geodesic_solve_batch(
    x1: torch.Tensor,
    x2: torch.Tensor,
    M: torch.Tensor,
    n_modes: int = 20,
    gl_order: int = 64,
):
    """Solve the 20-mode Chebyshev x 64-point optical master equation."""
    batch = int(x1.shape[0])
    if batch == 0:
        empty = torch.empty(0, dtype=torch.float64, device=x1.device)
        c0 = torch.empty((0, n_modes), dtype=torch.float64, device=x1.device)
        return empty, c0, empty, empty, empty, empty, empty, empty, empty
    dx = x2 - x1
    L = torch.linalg.vector_norm(dx, dim=1)
    normal = torch.cross(x1, x2, dim=1)
    nlen = torch.linalg.vector_norm(normal, dim=1)
    e1 = dx / torch.clamp(L, min=1e-15)[:, None]
    e2 = torch.cross(normal / torch.clamp(nlen, min=1e-15)[:, None], e1, dim=1)
    e2 = e2 / torch.clamp(torch.linalg.vector_norm(e2, dim=1), min=1e-15)[:, None]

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
    # phi_k(s) = s(1-s) T_k(2s-1) vanishes at both geodesic endpoints.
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
        ae2, aL, aM = e2[active], L[active], M[active]
        grad_all, hess_all = _optical_grad_hess_batch(
            c[active], ax1, ax2, ae2, aL, aM,
            s_nodes, weights, sin_mat, cos_mat, mode_k,
        )
        gnorm = torch.max(torch.abs(grad_all), dim=1).values
        not_converged = (~torch.isfinite(gnorm)) | (gnorm >= 1.0e-13)
        active = active[not_converged]
        if active.numel() == 0:
            break
        ax1, ax2 = x1[active], x2[active]
        ae2, aL, aM = e2[active], L[active], M[active]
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
        energy = _optical_action_plain(
            c[active], ax1, ax2, ae2, aL, aM, s_nodes, weights, sin_mat, cos_mat, mode_k
        )
        trial = c[active, None, :] + alphas[None, :, None] * direction[:, None, :]
        active_count = int(active.numel())
        flat = trial.reshape(active_count * alphas.numel(), int(n_modes))
        trial_e = _optical_action_plain(
            flat,
            ax1.repeat_interleave(alphas.numel(), dim=0),
            ax2.repeat_interleave(alphas.numel(), dim=0),
            ae2.repeat_interleave(alphas.numel(), dim=0),
            aL.repeat_interleave(alphas.numel(), dim=0),
            aM.repeat_interleave(alphas.numel(), dim=0),
            s_nodes, weights, sin_mat, cos_mat, mode_k,
        ).reshape(active_count, alphas.numel())
        chosen_idx = torch.argmin(trial_e, dim=1)
        chosen_e = trial_e[torch.arange(active_count, device=x1.device), chosen_idx]
        accept = torch.isfinite(chosen_e) & (chosen_e < energy - 1.0e-15)
        updating = active[accept]
        if updating.numel() == 0:
            break
        c_new = trial[torch.arange(active_count, device=x1.device), chosen_idx]
        c[updating] = c_new[accept]
        active = updating
    energy = _optical_action_plain(
        c, x1, x2, e2, L, M, s_nodes, weights, sin_mat, cos_mat, mode_k
    )
    return energy, c, e2, L, s_nodes, weights, sin_mat, cos_mat, mode_k


def schwarzschild_optical_distance(x1, x2, M: float = 1.0, device: Optional[str] = None):
    """Exact exterior optical distance between isotropic points.

    Collinear pairs use the closed-form tortoise difference.  Other pairs use
    the high-precision 20-mode Chebyshev variational geodesic with 64-point
    Gauss-Legendre quadrature, solved in batched FP64 damped-Newton iterations
    to gradient < 1e-13.  This is the Exp 11 refinement of the Exp 10 five-mode
    gate and is independently audited against a SciPy reference.
    """
    numpy_input = not torch.is_tensor(x1)
    dev = _resolve_device(device)
    a = torch.as_tensor(x1, dtype=torch.float64, device=dev)
    b = torch.as_tensor(x2, dtype=torch.float64, device=dev)
    single = a.ndim == 1
    if single:
        a, b = a[None, :], b[None, :]
    Mv = float(M)
    cross = torch.linalg.vector_norm(torch.cross(a, b, dim=1), dim=1)
    norms = torch.linalg.vector_norm(a, dim=1) * torch.linalg.vector_norm(b, dim=1)
    collinear = cross < 1.0e-12 * norms
    out = torch.empty(a.shape[0], dtype=torch.float64, device=dev)
    if bool(collinear.any().item()):
        rho_a = torch.linalg.vector_norm(a[collinear], dim=1)
        rho_b = torch.linalg.vector_norm(b[collinear], dim=1)
        ra = _schwarzschild_radius(rho_a.cpu().numpy(), Mv)
        rb = _schwarzschild_radius(rho_b.cpu().numpy(), Mv)
        ta = torch.as_tensor(_schwarzschild_tortoise(ra, Mv), dtype=torch.float64, device=dev)
        tb = torch.as_tensor(_schwarzschild_tortoise(rb, Mv), dtype=torch.float64, device=dev)
        out[collinear] = torch.abs(tb - ta)
    non = ~collinear
    if bool(non.any().item()) and Mv > 0.0:
        out[non] = _optical_geodesic_batch(
            a[non], b[non], torch.full((int(non.sum().item()),), Mv, dtype=torch.float64, device=dev)
        )
    elif bool(non.any().item()):
        out[non] = torch.linalg.vector_norm(b[non] - a[non], dim=1)
    if single:
        out = out[0]
    return out.cpu().numpy() if numpy_input else out


def schwarzschild_waist_half_widths(
    r0: float = 4.0,
    tau_half: float = 2.5,
    M: float = 1.0,
    device: Optional[str] = None,
) -> dict:
    """Physical radial/transverse half-widths of the Schwarzschild waist.

    The radial geodesic uses the exact proper-length integrals to both
    optical-radius-bounded walls and retains half of the full radial chord as
    the semi-axis.  The transverse geodesic endpoint is located by the 20-mode optical distance,
    and the physical proper length is integrated along that same variational
    geodesic using ``g_spatial = (1 + M / (2 rho))^4 dx^2``.
    """
    geom = _schwarzschild_rho_bounds(float(M), float(r0), float(tau_half))
    dt = geom["dt"]
    rho0 = geom["rho0"]
    r_lo, r_hi = geom["r_min"], geom["r_max"]

    def radial_antiderivative(r: float) -> float:
        f = max(r - 2.0 * M, 0.0)
        return math.sqrt(r * f) + 2.0 * M * math.log(
            (math.sqrt(r) + math.sqrt(f)) / math.sqrt(2.0 * M)
        )

    radial_in = radial_antiderivative(r0) - radial_antiderivative(r_lo)
    radial_out = radial_antiderivative(r_hi) - radial_antiderivative(r0)
    # The ellipsoid center is the midpoint of the radial chord, so its radial
    # semi-axis is half the full proper diameter between opposite walls.
    L_radial = 0.5 * (radial_in + radial_out)

    dev = _resolve_device(device)
    center = torch.tensor([[rho0, 0.0, 0.0]], dtype=torch.float64, device=dev)
    M_t = torch.full((1,), float(M), dtype=torch.float64, device=dev)

    def transverse_distance(lam: float) -> float:
        endpoint = torch.tensor(
            [[rho0, float(lam), 0.0]], dtype=torch.float64, device=dev
        )
        return float(_optical_geodesic_batch(center, endpoint, M_t)[0].item())

    hi = max(2.0 * dt, 1.0)
    while transverse_distance(hi) < dt:
        hi *= 2.0
    lam = brentq(
        lambda value: transverse_distance(value) - dt,
        1.0e-10, hi, xtol=1.0e-13, rtol=1.0e-13,
    )
    endpoint = torch.tensor(
        [[rho0, float(lam), 0.0]], dtype=torch.float64, device=dev
    )
    solution = _optical_geodesic_solve_batch(center, endpoint, M_t)
    _energy, c, e2, L, nodes, weights, sin_mat, cos_mat, mode_k = solution
    dx = endpoint - center
    E = c @ sin_mat.t()
    Ep = (c * mode_k[None, :]) @ cos_mat.t()
    q = center[:, None, :] + nodes[None, :, None] * dx[:, None, :]
    q = q + (L[:, None] * E)[:, :, None] * e2[:, None, :]
    qp = dx[:, None, :] + (L[:, None] * Ep)[:, :, None] * e2[:, None, :]
    rho = torch.linalg.vector_norm(q, dim=-1)
    A = 1.0 + float(M) / (2.0 * rho)
    speed = torch.linalg.vector_norm(qp, dim=-1)
    L_transverse = float(torch.sum(weights[None, :] * A**2 * speed).item())

    lengths = np.array([L_radial, L_transverse, L_transverse], dtype=np.float64)
    axes_sq = lengths * lengths
    cv_geom = float(np.std(axes_sq) / np.mean(axes_sq))
    tau2 = float(tau_half) ** 2
    E_weyl = np.array([-2.0 / float(r0) ** 3, 1.0 / float(r0) ** 3, 1.0 / float(r0) ** 3])
    weak_axes_sq = 1.0 + (tau2 / 3.0) * E_weyl
    weak_cv = float(np.std(weak_axes_sq) / np.mean(weak_axes_sq))
    return {
        "radial_inward": float(radial_in),
        "radial_outward": float(radial_out),
        "radial_full_diameter": float(radial_in + radial_out),
        "radial": float(L_radial),
        "transverse_y": float(L_transverse),
        "transverse_z": float(L_transverse),
        "lengths": [float(x) for x in lengths],
        "axes_squared": [float(x) for x in axes_sq],
        "cv_geom": cv_geom,
        "weak_field_cv": weak_cv,
        "transverse_endpoint_lambda": float(lam),
    }


def _schwarzschild_chord_up_to_date(
    xa: torch.Tensor, xb: torch.Tensor, M: float
) -> torch.Tensor:
    nodes_np, weights_np = np.polynomial.legendre.leggauss(8)
    s = torch.as_tensor(0.5 * (nodes_np + 1.0), dtype=torch.float64, device=xa.device)
    weights = torch.as_tensor(0.5 * weights_np, dtype=torch.float64, device=xa.device)
    dx = xb - xa
    L = torch.linalg.vector_norm(dx, dim=1)
    q = xa[:, None, :] + s[None, :, None] * dx[:, None, :]
    rho = torch.linalg.vector_norm(q, dim=-1)
    A = 1.0 + M / (2.0 * rho)
    B = 1.0 - M / (2.0 * rho)
    n = A**3 / B
    return L * torch.sum(weights[None, :] * n, dim=1)


def _schwarzschild_radial_angular_lower_bound(
    xa: torch.Tensor,
    xb: torch.Tensor,
    rho_a: torch.Tensor,
    rho_b: torch.Tensor,
    rstar_a: torch.Tensor,
    rstar_b: torch.Tensor,
    M: float,
) -> torch.Tensor:
    """Rigorous lower bound from the global photon-sphere optical radius."""
    cos_theta = torch.sum(xa * xb, dim=1) / torch.clamp(rho_a * rho_b, min=1e-15)
    theta = torch.acos(torch.clamp(cos_theta, -1.0, 1.0))
    r_opt_min = 3.0 * math.sqrt(3.0) * M
    angular_chord = 2.0 * r_opt_min * torch.sin(0.5 * theta)
    return torch.sqrt((rstar_b - rstar_a) ** 2 + angular_chord**2)


def _schwarzschild_rho_bounds(M: float, r0: float, tau_half: float):
    if M <= 0.0 or r0 <= 2.0 * M:
        raise ValueError("require M > 0 and r0 > 2M")
    dt = tau_half / math.sqrt(1.0 - 2.0 * M / r0)
    rstar0 = float(_schwarzschild_tortoise(r0, M))
    target_lo = rstar0 - dt
    target_hi = rstar0 + dt
    lo_a, lo_b = 2.0 * M + 1.0e-12, r0
    r_min = brentq(
        lambda r: float(_schwarzschild_tortoise(r, M)) - target_lo,
        lo_a, lo_b, xtol=1e-14, rtol=1e-14,
    )
    hi_a, hi_b = r0, max(r0 + 2.0 * dt + 10.0, 2.0 * r0 + 10.0)
    while float(_schwarzschild_tortoise(hi_b, M)) < target_hi:
        hi_b *= 2.0
    r_max = brentq(
        lambda r: float(_schwarzschild_tortoise(r, M)) - target_hi,
        hi_a, hi_b, xtol=1e-14, rtol=1e-14,
    )
    rho0 = float(_schwarzschild_isotropic_from_radius(r0, M))
    rho_min = float(_schwarzschild_isotropic_from_radius(r_min, M))
    rho_max = float(_schwarzschild_isotropic_from_radius(r_max, M))
    return {
        "dt": float(dt), "rho0": rho0, "rho_min": rho_min, "rho_max": rho_max,
        "r_min": float(r_min), "r_max": float(r_max),
        "n_min": float(_schwarzschild_optical_index(rho_max, M)),
        "n_max": float(_schwarzschild_optical_index(rho_min, M)),
        "w_max": float(_schwarzschild_volume_weight(rho_min, M)),
    }


def _schwarzschild_proposal_points(
    n: int, M: float, r0: float, tau_half: float,
    rng: np.random.Generator, device: Optional[str]
):
    dev = _resolve_device(device)
    geom = _schwarzschild_rho_bounds(M, r0, tau_half)
    dt = geom["dt"]
    rho0, rho_min, rho_max = geom["rho0"], geom["rho_min"], geom["rho_max"]
    n_min, n_max, w_max = geom["n_min"], geom["n_max"], geom["w_max"]
    center = torch.tensor([rho0, 0.0, 0.0], dtype=torch.float64, device=dev)
    r0_geom = float(_schwarzschild_radius(np.array([rho0]), M)[0])
    rstar_center = torch.tensor(
        _schwarzschild_tortoise(np.array([r0_geom]), M)[0],
        dtype=torch.float64, device=dev,
    )
    r_box = dt / n_min
    chunks = []
    have = 0
    while have < n:
        m = max(8 * (n - have), 4096)
        t_np = rng.uniform(-dt, dt, m)
        direction = rng.standard_normal((m, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        radius = r_box * np.cbrt(rng.random(m))
        xyz_np = np.array([rho0, 0.0, 0.0])[None, :] + radius[:, None] * direction
        t = torch.as_tensor(t_np, dtype=torch.float64, device=dev)
        xyz = torch.as_tensor(xyz_np, dtype=torch.float64, device=dev)
        rho = torch.linalg.vector_norm(xyz, dim=1)
        valid = (rho >= rho_min) & (rho <= rho_max) & (rho > 0.500001 * M)
        safe_rho = torch.where(valid, rho, torch.full_like(rho, rho_min))
        A = 1.0 + M / (2.0 * safe_rho)
        B = 1.0 - M / (2.0 * safe_rho)
        weight = B * A**5
        w_draw = torch.as_tensor(rng.random(m), dtype=torch.float64, device=dev)
        valid &= w_draw < weight / w_max
        indices = torch.nonzero(valid, as_tuple=False).flatten()
        if indices.numel() == 0:
            continue
        t = t[indices]; xyz = xyz[indices]
        available = dt - torch.abs(t)
        L = torch.linalg.vector_norm(xyz - center[None, :], dim=1)
        sure = available >= n_max * L
        rho_sel = rho[indices]
        r_sel = torch.as_tensor(
            _schwarzschild_radius(rho_sel.cpu().numpy(), M),
            dtype=torch.float64, device=dev,
        )
        rstar_sel = torch.as_tensor(
            _schwarzschild_tortoise(r_sel.cpu().numpy(), M),
            dtype=torch.float64, device=dev,
        )
        lower = _schwarzschild_radial_angular_lower_bound(
            center[None, :].expand(indices.numel(), 3), xyz,
            torch.full_like(rho_sel, rho0), rho_sel,
            rstar_center.expand(indices.numel()), rstar_sel, M,
        )
        possible = available > torch.maximum(n_min * L, lower)
        shell = possible & (~sure)
        accepted = sure.clone()
        pos = torch.nonzero(shell, as_tuple=False).flatten()
        if pos.numel():
            chord = _schwarzschild_chord_up_to_date(
                torch.stack([center.expand(pos.numel(), 3)], dim=1)[:, 0, :],
                xyz[pos], M,
            )
            chord_true = available[pos] >= chord
            accepted[pos[chord_true]] = True
            remain = pos[~chord_true]
            if remain.numel():
                distances = schwarzschild_optical_distance(
                    center.expand(remain.numel(), 3), xyz[remain], M, device=str(dev)
                )
                if not torch.is_tensor(distances):
                    distances = torch.as_tensor(distances, dtype=torch.float64, device=dev)
                accepted[remain] = available[remain] >= distances
        if bool(accepted.any().item()):
            chosen_t = t[accepted].cpu().numpy()
            chosen_xyz = xyz[accepted].cpu().numpy()
            chunks.append(np.column_stack([chosen_t, chosen_xyz]))
            have += int(accepted.sum().item())
    pts = np.concatenate(chunks, axis=0)[:n]
    pts = pts[np.argsort(pts[:, 0], kind="stable")]
    t_np = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
    xyz_np = np.ascontiguousarray(pts[:, 1:], dtype=np.float64)
    t_t = torch.as_tensor(t_np, dtype=torch.float64, device=dev)
    xyz_t = torch.as_tensor(xyz_np, dtype=torch.float64, device=dev)
    D = _schwarzschild_distance_matrix(
        t_t, xyz_t, M, n_min, n_max, check=True
    )
    rho_np = np.linalg.norm(xyz_np, axis=1)
    r_np = _schwarzschild_radius(rho_np, M)
    coords = {
        "t": t_np, "x": xyz_np[:, 0], "y": xyz_np[:, 1], "z": xyz_np[:, 2],
        "r": r_np, "rho": rho_np, "dr_local": r_np - r0,
        "x_local": xyz_np[:, 0] - rho0, "y_local": xyz_np[:, 1],
        "z_local": xyz_np[:, 2],
    }
    return D, coords, geom


def sprinkle_schwarzschild_diamond_4d(
    n: int,
    M: float = 1.0,
    r0: float = 4.8,
    tau_half: float = 2.5,
    seed: int = 42,
    device: Optional[str] = None,
    check: bool = True,
) -> Tuple[np.ndarray, dict]:
    """Exact exterior-Schwarzschild causal diamond in isotropic coordinates.

    Sampling is uniform in time and the enclosing optical-distance ball, then
    weighted by the exact Schwarzschild volume element and filtered by the
    exact five-mode optical Fermat distance.  Causality is evaluated by the
    three-level global-index, chord-upper-bound and exact-geodesic filter.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    if M <= 0.0 or r0 <= 2.0 * M or tau_half <= 0.0:
        raise ValueError("require M > 0, r0 > 2M, tau_half > 0")
    rng = np.random.default_rng(seed)
    D, coords, _geom = _schwarzschild_proposal_points(
        n, float(M), float(r0), float(tau_half), rng, device
    )
    _ = check
    return D, coords


def _schwarzschild_distance_matrix(
    t: torch.Tensor, xyz: torch.Tensor, M: float, nmin: float, nmax: float, check: bool
) -> np.ndarray:
    n = int(t.numel())
    dev = t.device
    rho_all = torch.linalg.vector_norm(xyz, dim=1)
    r_all = torch.as_tensor(
        _schwarzschild_radius(rho_all.cpu().numpy(), M), dtype=torch.float64, device=dev
    )
    rstar_all = torch.as_tensor(
        _schwarzschild_tortoise(r_all.cpu().numpy(), M), dtype=torch.float64, device=dev
    )
    D = torch.zeros((n, n), dtype=torch.bool, device=dev)
    unknown_i, unknown_j, unknown_dt = [], [], []
    for start in range(0, n, ROW_CHUNK):
        stop = min(start + ROW_CHUNK, n)
        dt = t[None, :] - t[start:stop, None]
        diff = xyz[None, :, :] - xyz[start:stop, None, :]
        L = torch.linalg.vector_norm(diff, dim=-1)
        cos_theta = torch.sum(
            xyz[start:stop, None, :] * xyz[None, :, :], dim=-1
        ) / torch.clamp(rho_all[start:stop, None] * rho_all[None, :], min=1e-15)
        theta = torch.acos(torch.clamp(cos_theta, -1.0, 1.0))
        r_opt_min = 3.0 * math.sqrt(3.0) * M
        angular_chord = 2.0 * r_opt_min * torch.sin(0.5 * theta)
        lower = torch.sqrt(
            (rstar_all[None, :] - rstar_all[start:stop, None]) ** 2
            + angular_chord**2
        )
        lower = torch.maximum(nmin * L, lower)
        positive = (dt > 0.0) & (torch.arange(n, device=dev)[None, :] > torch.arange(start, stop, device=dev)[:, None])
        sure = positive & (dt >= nmax * L)
        impossible = (dt <= lower) | (~positive)
        D[start:stop] = sure
        shell = positive & (~sure) & (~impossible)
        pos = torch.nonzero(shell, as_tuple=False)
        if pos.numel() == 0:
            continue
        ii = pos[:, 0] + start
        jj = pos[:, 1]
        shell_dt = t[jj] - t[ii]
        shell_points_i = xyz[ii]
        shell_points_j = xyz[jj]
        chord_parts = []
        for p in range(0, ii.numel(), 16384):
            chord_parts.append(
                _schwarzschild_chord_up_to_date(
                    shell_points_i[p:p + 16384], shell_points_j[p:p + 16384], M
                )
            )
        chord = torch.cat(chord_parts)
        chord_true = shell_dt >= chord
        if bool(chord_true.any().item()):
            D[ii[chord_true], jj[chord_true]] = True
        remain = ~chord_true
        if bool(remain.any().item()):
            unknown_i.append(ii[remain])
            unknown_j.append(jj[remain])
            unknown_dt.append(shell_dt[remain])
    if unknown_i:
        ui = torch.cat(unknown_i); uj = torch.cat(unknown_j); udt = torch.cat(unknown_dt)
        for p in range(0, ui.numel(), 16384):
            pi, pj = ui[p:p + 16384], uj[p:p + 16384]
            distances = schwarzschild_optical_distance(
                xyz[pi], xyz[pj], M, device=str(dev)
            )
            if not torch.is_tensor(distances):
                distances = torch.as_tensor(distances, dtype=torch.float64, device=dev)
            causal = udt[p:p + 16384] >= distances
            if bool(causal.any().item()):
                D[pi[causal], pj[causal]] = True
    D = torch.triu(D, diagonal=1)
    D_np = D.cpu().numpy().astype(bool, copy=False)
    if check:
        Df = D.to(torch.float32)
        bad = ((Df @ Df) > 0) & (~D)
        n_bad = int(bad.sum().item())
        if n_bad != 0:
            raise AssertionError(f"causal matrix is not transitive: {n_bad} violations")
    return D_np
