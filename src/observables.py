"""GPU causal observables and Benincasa-Dowker (BD) discrete curvature kernels.

All integer interval counts are obtained with FP32 matrix products on the GPU
with TF32 explicitly disabled (``torch.backends.cuda.matmul.allow_tf32 = False``),
so every entry of ``C @ C`` is an exact integer (counts are far below ``2**24``).

Definitions (``C`` is the strict upper-triangular causal matrix, ``i ≺ j <=> C[i, j]``):

- Ordered fraction: ``chi = sum(C) / (N (N - 1) / 2)``.
- Myrheim-Meyer dimension: the ``d`` with ``f(d) = chi``, where
  ``f(d) = Gamma(d + 1) Gamma(d / 2) / (2 Gamma(3 d / 2))`` (``f(2) = 0.5``, ``f(4) = 0.1``).
- Causal-interval abundance spectrum: ``N_k = #{(i, j) : C[i, j], |I(i, j)| = k}``
  with ``|I(i, j)| = (C @ C)[i, j]``; ``N_0`` is the number of links (direct cover edges).
- 2D BD kernel: ``K_2D = N - 2 N_0 + 4 N_1 - 2 N_2``,
  local ``r_2D(x) = 1 - 2 N_0(x) + 4 N_1(x) - 2 N_2(x)``.
- 4D BD kernel: ``K_4D = N - N_0 + 9 N_1 - 16 N_2 + 8 N_3``,
  local ``r_4D(x) = 1 - N_0(x) + 9 N_1(x) - 16 N_2(x) + 8 N_3(x)``.

Here ``N_k(x) = #{z : z ≺ x and |I(z, x)| = k}`` is the number of points in the
past of ``x`` whose causal interval to ``x`` has size ``k``; note
``sum_x N_k(x) = N_k`` and therefore ``sum_x r(x) = K``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import brentq

__all__ = [
    "DEFAULT_DEVICE",
    "MAX_K",
    "ordered_fraction",
    "myrheim_meyer_f",
    "myrheim_meyer_dimension",
    "interval_matrix",
    "interval_abundance_spectrum",
    "bd_kernel_2d",
    "bd_kernel_4d",
    "analyze_universe",
]

DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_K = 20


def _causal_bool(C, device: torch.device) -> torch.Tensor:
    """Move a causal matrix (numpy array or torch tensor) to ``device`` as bool."""
    if isinstance(C, torch.Tensor):
        return C.to(device=device, dtype=torch.bool)
    return torch.as_tensor(np.asarray(C, dtype=bool), device=device)


def ordered_fraction(C) -> float:
    """Ordered fraction ``chi = (# causal relations) / (N (N - 1) / 2)``."""
    N = int(C.shape[0])
    if isinstance(C, torch.Tensor):
        n_relations = int(torch.count_nonzero(C).item())
    else:
        n_relations = int(np.count_nonzero(np.asarray(C, dtype=bool)))
    return float(n_relations) / (N * (N - 1) / 2.0)


def myrheim_meyer_f(d: float) -> float:
    """``f(d) = Gamma(d + 1) Gamma(d / 2) / (2 Gamma(3 d / 2))``."""
    return math.gamma(d + 1.0) * math.gamma(d / 2.0) / (2.0 * math.gamma(1.5 * d))


def myrheim_meyer_dimension(
    chi: float, lo: float = 0.1, hi: float = 20.0
) -> Tuple[float, bool]:
    """Numerically invert ``chi = f(d)`` on ``[lo, hi]`` with Brent's method.

    Returns ``(d_MM, ok)``; ``ok = False`` and ``d_MM = nan`` when ``chi`` is not
    bracketed by ``f`` on the search interval (anomalous universe).
    """
    try:
        root = brentq(lambda d: myrheim_meyer_f(d) - chi, lo, hi, xtol=1e-10, maxiter=200)
    except ValueError:
        return float("nan"), False
    return float(root), True


def interval_matrix(C, device: Optional[str] = None) -> torch.Tensor:
    """Exclusive causal-interval matrix ``M = C_f32 @ C_f32`` on the GPU.

    For every causal pair ``i ≺ j``, ``M[i, j] = |{z : i ≺ z ≺ j}|`` exactly.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Cb = _causal_bool(C, dev)
    Cf = Cb.to(torch.float32)
    return Cf @ Cf


def interval_abundance_spectrum(
    C,
    M: Optional[torch.Tensor] = None,
    max_k: int = MAX_K,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Global causal-interval abundance spectrum ``N_k`` for ``k = 0..max_k``.

    ``N_0`` is the number of links (direct cover edges).  Returns a dict with
    ``N_k`` (int64 numpy array of length ``max_k + 1``), ``overflow`` (number of
    causal pairs with ``|I| > max_k``) and ``n_pairs`` (total causal pairs).
    """
    dev = torch.device(device or DEFAULT_DEVICE)
    Cb = _causal_bool(C, dev)
    if M is None:
        M = interval_matrix(Cb, device=str(dev))
    sizes = torch.round(M[Cb]).to(torch.int64).clamp_(min=0)
    counts = torch.bincount(sizes, minlength=max_k + 1)
    N_k = counts[: max_k + 1].to(torch.int64).cpu().numpy()
    overflow = int(counts[max_k + 1 :].sum().item())
    return {"N_k": N_k, "overflow": overflow, "n_pairs": int(sizes.numel())}


def _past_interval_counts(Cb: torch.Tensor, M: torch.Tensor, max_k: int) -> torch.Tensor:
    """Per-node past interval counts ``n[k, x] = #{z : z ≺ x and |I(z, x)| = k}``."""
    sizes = torch.round(M).to(torch.int64)
    rows = [(Cb & (sizes == k)).sum(dim=0) for k in range(max_k + 1)]
    return torch.stack(rows, dim=0)  # [max_k + 1, N] int64 on device


def bd_kernel_2d(
    C, M: Optional[torch.Tensor] = None, device: Optional[str] = None
) -> Dict[str, Any]:
    """2D Benincasa-Dowker kernel (global and per-node local response).

    ``K_2D = N - 2 N_0 + 4 N_1 - 2 N_2``
    ``r_2D(x) = 1 - 2 N_0(x) + 4 N_1(x) - 2 N_2(x)``

    Local mean/std are taken over all ``N`` nodes (population std, ``unbiased=False``).
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Cb = _causal_bool(C, dev)
    if M is None:
        M = interval_matrix(Cb, device=str(dev))
    n = _past_interval_counts(Cb, M, 2).to(torch.float64)  # [3, N]
    N = int(Cb.shape[0])
    K = N - 2.0 * n[0].sum() + 4.0 * n[1].sum() - 2.0 * n[2].sum()
    r = 1.0 - 2.0 * n[0] + 4.0 * n[1] - 2.0 * n[2]
    return {
        "K_2D": float(K.item()),
        "r2d_mean": float(r.mean().item()),
        "r2d_std": float(r.std(unbiased=False).item()),
    }


def bd_kernel_4d(
    C, M: Optional[torch.Tensor] = None, device: Optional[str] = None
) -> Dict[str, Any]:
    """4D Benincasa-Dowker kernel (global and per-node local response).

    ``K_4D = N - N_0 + 9 N_1 - 16 N_2 + 8 N_3``
    ``r_4D(x) = 1 - N_0(x) + 9 N_1(x) - 16 N_2(x) + 8 N_3(x)``

    Local mean/std are taken over all ``N`` nodes (population std, ``unbiased=False``).
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Cb = _causal_bool(C, dev)
    if M is None:
        M = interval_matrix(Cb, device=str(dev))
    n = _past_interval_counts(Cb, M, 3).to(torch.float64)  # [4, N]
    N = int(Cb.shape[0])
    K = N - n[0].sum() + 9.0 * n[1].sum() - 16.0 * n[2].sum() + 8.0 * n[3].sum()
    r = 1.0 - n[0] + 9.0 * n[1] - 16.0 * n[2] + 8.0 * n[3]
    return {
        "K_4D": float(K.item()),
        "r4d_mean": float(r.mean().item()),
        "r4d_std": float(r.std(unbiased=False).item()),
    }


def analyze_universe(
    C, device: Optional[str] = None, max_k: int = MAX_K
) -> Dict[str, Any]:
    """All Exp-01 observables for one causal matrix (single GPU interval matmul)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Cb = _causal_bool(C, dev)
    N = int(Cb.shape[0])
    M = interval_matrix(Cb, device=str(dev))
    chi = ordered_fraction(Cb)
    d_mm, ok = myrheim_meyer_dimension(chi)
    spec = interval_abundance_spectrum(Cb, M=M, max_k=max_k, device=str(dev))
    bd2 = bd_kernel_2d(Cb, M=M, device=str(dev))
    bd4 = bd_kernel_4d(Cb, M=M, device=str(dev))
    out: Dict[str, Any] = {
        "N": N,
        "n_relations": int(spec["n_pairs"]),
        "chi": chi,
        "d_mm": d_mm,
        "d_mm_ok": ok,
        "max_k": max_k,
        "N_k": [int(x) for x in spec["N_k"]],
        "spectrum_overflow": int(spec["overflow"]),
    }
    out.update(bd2)
    out.update(bd4)
    return out
