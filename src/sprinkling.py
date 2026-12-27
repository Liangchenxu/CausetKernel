"""Discrete causal-universe generators.

Every generator returns a strict upper-triangular boolean causal matrix ``C``
of shape ``[N, N]``, ordered by time, where ``C[i, j] = True`` iff ``i ≺ j``
(hence ``i < j``); the diagonal is always ``False``.

Generators
----------
- ``sprinkle_minkowski_2d``: uniform sprinkling in the 2D causal diamond
  ``(u, v) in [0, 1]^2``, sorted by ``t = u + v``.
- ``sprinkle_minkowski_4d``: uniform sprinkling in the 4D causal diamond
  ``|t| + ||x||_2 <= 1`` (exact vectorized rejection sampling), sorted by ``t``.
- ``generate_kr_poset``: 3-layer Kleitman-Rothschild poset.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "sprinkle_minkowski_2d",
    "sprinkle_minkowski_4d",
    "generate_kr_poset",
]


def _strict_upper_triangular(C: np.ndarray) -> np.ndarray:
    """Return a boolean, strictly upper-triangular copy of ``C`` (diagonal False)."""
    return np.triu(np.asarray(C, dtype=bool), k=1)


def sprinkle_minkowski_2d(N: int, seed: int) -> np.ndarray:
    """Uniform sprinkling of ``N`` points into the 2D causal diamond.

    Points are uniform in null coordinates ``(u, v) in [0, 1]^2`` and sorted by
    ``t = u + v`` (ascending).  Causality::

        i ≺ j  <=>  u_i < u_j  and  v_i < v_j
    """
    if N < 1:
        raise ValueError("N must be >= 1")
    rng = np.random.default_rng(seed)
    u = rng.random(N)
    v = rng.random(N)
    order = np.argsort(u + v, kind="stable")
    u, v = u[order], v[order]
    C = (u[:, None] < u[None, :]) & (v[:, None] < v[None, :])
    return _strict_upper_triangular(C)


def _sample_diamond_4d(N: int, rng: np.random.Generator) -> np.ndarray:
    """Exact uniform rejection sampling in ``[-1, 1]^4`` for ``|t| + ||x||_2 <= 1``.

    The 4D diamond has volume ``2*pi/3`` inside the box of volume 16, so the
    acceptance ratio is ``pi / 24 ~= 0.131``.  Sampling is unbiased because the
    proposal is uniform on the enclosing box and the accept region is the exact
    diamond.  Returns ``N`` points of shape ``[N, 4]`` with columns ``(t, x1, x2, x3)``.
    """
    accept_ratio = np.pi / 24.0
    batch = max(int(np.ceil(N / accept_ratio * 1.15)), 1024)
    chunks = []
    have = 0
    while have < N:
        cand = rng.uniform(-1.0, 1.0, size=(batch, 4))
        inside = np.abs(cand[:, 0]) + np.linalg.norm(cand[:, 1:], axis=1) <= 1.0
        good = cand[inside]
        chunks.append(good)
        have += good.shape[0]
        batch = max(int(np.ceil(max(N - have, 1) / accept_ratio * 1.15)), 1024)
    return np.concatenate(chunks, axis=0)[:N]


def sprinkle_minkowski_4d(N: int, seed: int, chunk: int = 512) -> np.ndarray:
    """Uniform sprinkling of ``N`` points into the 4D causal diamond.

    Points ``(t, x)`` are uniform in ``|t| + ||x||_2 <= 1`` and sorted by ``t``
    (ascending).  Causality::

        i ≺ j  <=>  (t_j - t_i) > ||x_j - x_i||_2

    The causal matrix is evaluated in row chunks (vectorized, no Python pair loops).
    """
    if N < 1:
        raise ValueError("N must be >= 1")
    rng = np.random.default_rng(seed)
    pts = _sample_diamond_4d(N, rng)
    order = np.argsort(pts[:, 0], kind="stable")
    pts = pts[order]
    t = pts[:, 0]
    x = pts[:, 1:]
    C = np.zeros((N, N), dtype=bool)
    for start in range(0, N, chunk):
        stop = min(start + chunk, N)
        dt = t[None, :] - t[start:stop, None]              # [chunk, N]
        dx = x[None, :, :] - x[start:stop, None, :]        # [chunk, N, 3]
        dist = np.sqrt(np.einsum("ijk,ijk->ij", dx, dx))   # [chunk, N]
        C[start:stop] = dt > dist
    return _strict_upper_triangular(C)


def generate_kr_poset(N: int, seed: int) -> np.ndarray:
    """3-layer Kleitman-Rothschild "monster" poset.

    Layer sizes: ``N_1 = N // 4``, ``N_2 = N // 2``, ``N_3 = N - N_1 - N_2``.
    Edges (ordered layer 1 -> layer 2 -> layer 3 in time):

    - layer 1 -> layer 2: every pair independently with probability 0.5;
    - layer 2 -> layer 3: every pair independently with probability 0.5;
    - layer 1 -> layer 3: all pairs (transitive closure).

    No relations exist within a layer.
    """
    if N < 3:
        raise ValueError("N must be >= 3")
    rng = np.random.default_rng(seed)
    n1 = N // 4
    n2 = N // 2
    n3 = N - n1 - n2
    idx1 = np.arange(0, n1)
    idx2 = np.arange(n1, n1 + n2)
    idx3 = np.arange(n1 + n2, N)
    C = np.zeros((N, N), dtype=bool)
    C[np.ix_(idx1, idx2)] = rng.random((n1, n2)) < 0.5   # layer 1 -> layer 2
    C[np.ix_(idx2, idx3)] = rng.random((n2, n3)) < 0.5   # layer 2 -> layer 3
    C[np.ix_(idx1, idx3)] = True                         # layer 1 -> layer 3 (transitive)
    return _strict_upper_triangular(C)
