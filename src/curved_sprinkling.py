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

__all__ = [
    "sprinkle_minkowski_torus_4d",
    "sprinkle_desitter_4d",
    "sprinkle_desitter_diamond_4d",
    "sprinkle_nariai_diamond_4d",
    "sprinkle_kasner_typeD_4d",
    "sprinkle_kasner_typeI_4d",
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
    if not (0.05 <= rho < 1.0):
        raise ValueError("rho must satisfy 0.05 <= rho < 1")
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
