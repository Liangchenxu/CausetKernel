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

__all__ = ["sprinkle_minkowski_torus_4d", "sprinkle_desitter_4d"]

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
