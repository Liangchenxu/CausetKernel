"""Bulk causal-interval features, BDG kernels and optimal curvature kernels (Exp 02).

A linear curvature kernel predicts the dimensionless curvature of a node ``x``
from its past-interval abundance vector

    n(x) = [1, N_0(x), N_1(x), ..., N_{K-1}(x)],
    N_k(x) = |{y : y ≺ x and |I(y, x)| = k}|,

as ``R_hat(x) = w . n(x)``.

All integer interval counts come from an FP32 matrix product on the GPU with
TF32 explicitly disabled (``torch.backends.cuda.matmul.allow_tf32 = False``),
so every entry of ``C @ C`` is an exact integer.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

__all__ = [
    "DEFAULT_DEVICE",
    "bulk_node_indices",
    "extract_bulk_interval_features",
    "bdg_kernel_4d",
    "bdg_self_check",
    "second_difference_matrix",
    "fit_optimal_min_var_kernel",
    "fit_unbiased_mv_kernel",
]

DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 4D Benincasa-Dowker coefficients (c_0, c_1, c_2, c_3): raw BD at eps = 1.
_BDG_C4 = (-1.0, 9.0, -16.0, 8.0)
_BDG_SCALE = 4.0 / math.sqrt(6.0)


def _as_bool_tensor(C, dev: torch.device) -> torch.Tensor:
    """Move a causal matrix (numpy array or torch tensor) to ``dev`` as bool."""
    if isinstance(C, torch.Tensor):
        return C.to(device=dev, dtype=torch.bool)
    return torch.as_tensor(np.asarray(C, dtype=bool), device=dev)


def bulk_node_indices(t_coords, top_frac: float = 0.25) -> np.ndarray:
    """Indices of the bulk nodes: the ``top_frac`` fraction of largest times.

    The time-sorted causal matrix is ordered by ascending ``t``; keeping only
    the nodes with the largest time guarantees that their past light cones are
    deep inside the universe (far from the past boundary).
    """
    t = np.asarray(t_coords, dtype=np.float64)
    N = int(t.shape[0])
    if N < 1:
        raise ValueError("t_coords must be non-empty")
    if not (0.0 < top_frac <= 1.0):
        raise ValueError("top_frac must satisfy 0 < top_frac <= 1")
    n_bulk = max(1, int(N * top_frac))
    order = np.argsort(t, kind="stable")
    return np.sort(order[N - n_bulk :]).astype(np.int64)


def extract_bulk_interval_features(
    C,
    t_coords,
    K: int = 32,
    top_frac: float = 0.25,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, float]:
    """Bulk past-interval abundance features ``X_bulk`` of shape ``[N_bulk, K+1]``.

    One GPU interval matmul ``M = C_f32 @ C_f32`` gives the exclusive interval
    size ``M[y, x] = |{z : y ≺ z ≺ x}|``.  For every bulk node ``x`` the row

        n(x) = [1, N_0(x), ..., N_{K-1}(x)],   N_k(x) = #{y ≺ x : M[y, x] = k}

    is returned as a float64 numpy array.  The second return value is the mean
    number of past nodes of the bulk nodes,
    ``mean_past_count = mean_x #{y : y ≺ x}``.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    if K < 1:
        raise ValueError("K must be >= 1")
    dev = torch.device(device or DEFAULT_DEVICE)
    with torch.no_grad():
        Cb = _as_bool_tensor(C, dev)
        N = int(Cb.shape[0])
        Cf = Cb.to(torch.float32)
        M = Cf @ Cf                                   # exact integer sizes
        del Cf
        past_count = Cb.sum(dim=0)                    # #{y : y ≺ x}
        idx = bulk_node_indices(t_coords, top_frac)
        bulk = torch.as_tensor(idx, device=dev)
        sizes = torch.round(M[:, bulk]).to(torch.int64)       # [N, n_bulk]
        C_bulk = Cb[:, bulk]                                  # [N, n_bulk]
        del M
        n_bulk = int(idx.shape[0])
        counts = torch.zeros((K, n_bulk), dtype=torch.float64, device=dev)
        for k in range(K):
            counts[k] = (C_bulk & (sizes == k)).sum(dim=0).to(torch.float64)
        ones = torch.ones((1, n_bulk), dtype=torch.float64, device=dev)
        X = torch.cat([ones, counts], dim=0).t().contiguous()  # [n_bulk, K+1]
        mean_past_count = float(past_count[bulk].to(torch.float64).mean().item())
        X_np = X.cpu().numpy()
        del counts, C_bulk, sizes, X
    return X_np, mean_past_count


def bdg_kernel_4d(K: int, eps: float) -> np.ndarray:
    """Smoothed 4D Benincasa-Dowker kernel weights, length ``K + 1``.

    The weights apply to the features ``[1, N_0, N_1, ..., N_{K-1}]``:

        w_const = (4 / sqrt(6)) * sqrt(eps)
        w_n     = (4 / sqrt(6)) * eps^{3/2} * F_4(n, eps),
        F_4(n, eps) = sum_{m=0}^{min(n, 3)} c_m C(n, m) eps^m (1 - eps)^{n - m},
        (c_0, c_1, c_2, c_3) = (-1, +9, -16, +8).

    The Bernstein form of ``F_4`` is a polynomial in ``(eps, 1 - eps)``: it has
    no removable singularity and therefore also evaluates safely at ``eps = 1``,
    where it reduces to the raw BD coefficients ``(-1, 9, -16, 8)`` for
    ``n = 0..3`` and vanishes for ``n >= 4``.
    """
    if K < 1:
        raise ValueError("K must be >= 1")
    eps = float(eps)
    if not (0.0 < eps <= 1.0):
        raise ValueError("eps must satisfy 0 < eps <= 1")
    one_m = 1.0 - eps
    w = np.zeros(K + 1, dtype=np.float64)
    w[0] = _BDG_SCALE * math.sqrt(eps)
    pref = _BDG_SCALE * eps**1.5
    for n in range(K):
        F = 0.0
        for m in range(min(n, 3) + 1):
            F += _BDG_C4[m] * math.comb(n, m) * (eps**m) * (one_m ** (n - m))
        w[n + 1] = pref * F
    if eps == 1.0:
        expected = _BDG_SCALE * np.array([1.0, -1.0, 9.0, -16.0, 8.0])
        if not np.allclose(w[:5], expected, rtol=1e-14, atol=1e-14):
            raise AssertionError("raw BD weights (eps = 1) mismatch")
        if K >= 5 and not np.all(w[5:] == 0.0):
            raise AssertionError("smoothed BDG weights must vanish for n >= 4 at eps = 1")
    return w


def bdg_self_check(K: int = 32) -> Dict[str, Any]:
    """Verify ``bdg_kernel_4d(K, 1.0) == (4/sqrt(6)) * [1, -1, 9, -16, 8, 0, ...]``."""
    w = bdg_kernel_4d(K, 1.0)
    expected = _BDG_SCALE * np.array([1.0, -1.0, 9.0, -16.0, 8.0])
    max_err = float(np.max(np.abs(w[:5] - expected)))
    tail_zero = bool(np.all(w[5:] == 0.0))
    if max_err > 1e-12 or not tail_zero:
        raise AssertionError("BDG eps = 1 self-check failed")
    return {
        "passed": True,
        "max_abs_err": max_err,
        "tail_exact_zero": tail_zero,
        "w_const_and_n0_to_n3": [float(x) for x in w[:5]],
        "exact_ratios_over_4_over_sqrt6": [float(x / _BDG_SCALE) for x in w[:5]],
    }


def second_difference_matrix(K: int) -> np.ndarray:
    """``(K - 2) x K`` second-difference matrix on the interval weights ``w_0..w_{K-1}``.

    ``(D2 w)_i = w_i - 2 w_{i+1} + w_{i+2}``; the constant weight ``w_const`` is
    never penalised.  Empty (shape ``[0, K]``) for ``K < 3``.
    """
    if K < 1:
        raise ValueError("K must be >= 1")
    D = np.zeros((max(K - 2, 0), K), dtype=np.float64)
    for i in range(K - 2):
        D[i, i] = 1.0
        D[i, i + 1] = -2.0
        D[i, i + 2] = 1.0
    return D


def _validate_groups(
    X_list: Sequence[np.ndarray], R_list: Sequence[float]
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Coerce per-universe bulk feature matrices and curvatures into arrays."""
    if len(X_list) == 0 or len(X_list) != len(R_list):
        raise ValueError("X_list and R_list must be non-empty and of equal length")
    Xs = [np.asarray(X, dtype=np.float64) for X in X_list]
    P = Xs[0].shape[1]
    for X in Xs:
        if X.ndim != 2 or X.shape[1] != P:
            raise ValueError("all feature matrices must be 2D with the same width")
    Rs = np.asarray(R_list, dtype=np.float64).reshape(-1)
    return Xs, Rs


def _column_scales(Xs: Sequence[np.ndarray]) -> np.ndarray:
    """Per-feature RMS over all training nodes (for an algebraically exact rescaling)."""
    P = Xs[0].shape[1]
    sq = np.zeros(P, dtype=np.float64)
    cnt = 0
    for X in Xs:
        sq += (X**2).sum(axis=0)
        cnt += X.shape[0]
    scales = np.sqrt(sq / max(cnt, 1))
    scales[scales <= 0.0] = 1.0
    return scales


def _group_weights(group_weights: Optional[Sequence[float]], G: int) -> np.ndarray:
    """Normalised per-group weights (uniform ``1/G`` by default)."""
    if group_weights is None:
        return np.full(G, 1.0 / G, dtype=np.float64)
    gw = np.asarray(group_weights, dtype=np.float64).reshape(-1)
    if gw.shape[0] != G or np.any(gw < 0.0) or not np.isfinite(gw).all() or gw.sum() <= 0.0:
        raise ValueError("group_weights must be finite, non-negative and match X_list")
    return gw / gw.sum()


def _solve_or_lstsq(M: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve ``M x = b``, falling back to least squares when ``M`` is singular."""
    try:
        x = np.linalg.solve(M, b)
        if np.all(np.isfinite(x)):
            return x
    except np.linalg.LinAlgError:
        pass
    return np.linalg.lstsq(M, b, rcond=None)[0]


def fit_optimal_min_var_kernel(
    X_list: Sequence[np.ndarray],
    R_list: Sequence[float],
    lam_smooth: float = 1e-2,
    lam_l2: float = 1e-4,
    group_weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """``Opt-CK`` (ridge-smooth version): convex minimum-variance curvature kernel.

    Solves::

        min_w  sum_g gw_g (1/n_g) sum_{i in g} (w . n_i - R_g)^2
               + lam_smooth * || D2 w_{1:} ||_2^2 + lam_l2 * || w_{1:} ||_2^2

    Every universe group ``g`` contributes its node-level MSE against the exact
    curvature ``R_g`` with weight ``gw_g`` (uniform ``1/G`` by default, so a
    group never counts more just because it has more nodes); ``D2`` is the
    second-difference operator on the interval weights ``w_0..w_{K-1}`` (the
    constant weight ``w_const`` is never penalised) and ``w_{1:}`` are the
    interval weights.  For a flat universe ``R_g = 0``, so the mean level is
    driven to zero by the data rather than by a hard constraint.

    The normal equations are solved in a column-rescaled basis (``w = S w'``,
    ``S`` the per-feature RMS), an exact change of variables that leaves the
    minimiser unchanged while improving the conditioning.
    """
    Xs, Rs = _validate_groups(X_list, R_list)
    P = Xs[0].shape[1]
    K = P - 1
    gw = _group_weights(group_weights, len(Xs))

    A = np.zeros((P, P), dtype=np.float64)
    b = np.zeros(P, dtype=np.float64)
    for X, R, g in zip(Xs, Rs, gw):
        n = X.shape[0]
        A += g * (X.T @ X) / n
        b += g * R * X.mean(axis=0)

    reg = np.zeros((P, P), dtype=np.float64)
    if K >= 3:
        D2 = second_difference_matrix(K)
        reg[1:, 1:] += lam_smooth * (D2.T @ D2)
    reg[1:, 1:] += lam_l2 * np.eye(K)

    scales = _column_scales(Xs)
    M = scales[:, None] * (A + reg) * scales[None, :]
    bs = b * scales
    return _solve_or_lstsq(M, bs) * scales


def fit_unbiased_mv_kernel(
    X_list: Sequence[np.ndarray],
    R_list: Sequence[float],
    lam_smooth: float = 1e-2,
    lam_l2: float = 0.0,
    group_weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """``Opt-CK`` (unbiased minimum-variance version), solved by one KKT system.

    Hard unbiasedness constraints, imposed for every training group ``g``::

        w . mu_g = R_g          (mu_g = mean bulk feature vector of group g)

    which forces ``w . mu_flat = 0`` on every flat trainer (``R_tilde = 0``, at
    both slab heights, so the kernel cannot cheat through the total number of
    past nodes) and unit slope in ``R_tilde``.  Subject to these constraints the
    kernel minimises the within-group node covariance plus smoothness::

        min_w  w^T Sigma_within w + lam_smooth || D2 w_{1:} ||_2^2
        Sigma_within = sum_g gw_g Cov(X_g)

    KKT system::

        [ Q   A^T ] [ w ]   [ 0 ]
        [ A   0   ] [ v ] = [ R ]      A = mu,  Q = Sigma_within + lam P_smooth

    The same exact column rescaling ``w = S w'`` as in
    :func:`fit_optimal_min_var_kernel` is applied to the KKT matrix.
    """
    Xs, Rs = _validate_groups(X_list, R_list)
    P = Xs[0].shape[1]
    K = P - 1
    G = len(Xs)
    gw = _group_weights(group_weights, G)

    mu = np.stack([X.mean(axis=0) for X in Xs], axis=0)              # [G, P]
    cov = np.zeros((P, P), dtype=np.float64)
    for X, g in zip(Xs, gw):
        n = X.shape[0]
        Xc = X - X.mean(axis=0, keepdims=True)
        cov += g * (Xc.T @ Xc) / n

    Q = cov.copy()
    if K >= 3:
        D2 = second_difference_matrix(K)
        Q[1:, 1:] += lam_smooth * (D2.T @ D2)
    if lam_l2 > 0.0:
        Q[1:, 1:] += lam_l2 * np.eye(K)

    scales = _column_scales(Xs)
    Qs = scales[:, None] * Q * scales[None, :]
    As = mu * scales[None, :]

    KKT = np.zeros((P + G, P + G), dtype=np.float64)
    KKT[:P, :P] = Qs
    KKT[:P, P:] = As.T
    KKT[P:, :P] = As
    rhs = np.zeros(P + G, dtype=np.float64)
    rhs[P:] = Rs

    sol = _solve_or_lstsq(KKT, rhs)
    w = sol[:P] * scales
    residual = float(np.max(np.abs(mu @ w - Rs)))
    if residual > 1e-8 * max(1.0, float(np.max(np.abs(Rs)))):
        raise AssertionError(f"unbiased MV kernel violates its constraints ({residual:.3e})")
    return w
