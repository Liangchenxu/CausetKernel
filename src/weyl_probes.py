"""WeylSpec: a purely combinatorial waist-spectrum splitting operator (Exp 04).

``F5_weyl_spec`` reads **only** the 0/1 causal matrix ``D`` (no coordinates, no
metric) and looks for a *Weyl* (tidal) response: a genuine vacuum plane
gravitational wave has ``R = 0`` identically, so every scalar-curvature operator
(BDG, interval abundance, chains) is blind to it at ``O(A)``; only a quadrupolar
(traceless) probe can react linearly in the wave amplitude ``A = Omega^2``.

Construction
------------
1. *Combinatorial waist*: from the exact longest-chain DP the discrete proper
   time of a node is ``tau_x = h_past(x) / (h_past(x) + h_fut(x))``; the waist
   ``W`` is the ``m = round(waist_frac * n)`` nodes closest to ``tau_x = 0.5``.
2. *Three purely combinatorial symmetric kernels on W*:

   - ``S_jac``  : light-cone overlap Jaccard kernel,
     ``F_i = {k : D_ki or D_ik}`` (the node itself included),
     ``S_ij = |F_i cap F_j| / max(|F_i cup F_j|, 1)``;
   - ``S_sj_C`` : causal Sorkin-Johnston kernel,
     ``Re W_SJ(A_C) = 1/2 sqrt(A_C^T A_C) = 1/2 V Sigma V^T`` with
     ``A_C = D - D^T``;
   - ``S_sj_L`` : Link-propagator Sorkin-Johnston kernel, same identity with
     ``A_L = L - L^T`` and ``L = (D > 0) & (M_D == 0)``.

3. *Dipole spectrum splitting*: each kernel is double-centred,
   ``S~ = H S H`` with ``H = I_m - 11^T / m`` (the ``l = 0`` monopole is
   projected out), and the top six eigenvalues ``mu_1 >= ... >= mu_6`` and the
   leading three eigenvectors are extracted.  The five dimensionless
   observables per kernel are::

     split13    = (mu_1 - mu_3) / (mu_1 + mu_2 + mu_3 + 1e-12)
     split13_m2 = (mu_1 - mu_3) / (|mu_2| + 1e-12)
     ratio13    = mu_1 / (|mu_3| + 1e-12)
     dipole_cv  = std([mu_1, mu_2, mu_3]) / (mean([mu_1, mu_2, mu_3]) + 1e-12)
     gap34      = mu_3 / (|mu_4| + 1e-12)

The eigenvectors ``v_1, v_2, v_3`` and the waist indices are returned only for
the post-hoc, coordinate-based *polarization-axis recovery* check performed in
the experiment script.  All linear algebra is done in FP64 with TF32 disabled.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from src.diamond_probes import _longest_chain_lengths

__all__ = [
    "WEYL_KERNELS",
    "WEYL_FEATURE_SUFFIXES",
    "extract_weyl_spec_features",
]

DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEYL_KERNELS = ("jac", "sjC", "sjL")
WEYL_FEATURE_SUFFIXES = ("split13", "split13_m2", "ratio13", "dipole_cv", "gap34")


def _jaccard_kernel(Dn: np.ndarray, waist_idx: np.ndarray) -> np.ndarray:
    """Light-cone overlap Jaccard kernel on the waist (FP64, exact counts)."""
    B = (Dn[:, waist_idx].T | Dn[waist_idx, :]).astype(np.float64)   # [m, n]
    B[np.arange(waist_idx.size), waist_idx] = 1.0                    # include self
    inter = B @ B.T
    size = B.sum(axis=1, keepdims=True)
    union = size + size.T - inter
    return inter / np.maximum(union, 1.0)


def _sj_gram(A: torch.Tensor) -> torch.Tensor:
    """``Re W_SJ(A) = 1/2 sqrt(A^T A) = 1/2 V Sigma V^T`` for antisymmetric ``A``."""
    _u, s, vh = torch.linalg.svd(A, full_matrices=False)
    M = (vh.t() * s) @ vh
    return 0.5 * (M + M.t())


def _centered_top_eigs(S: np.ndarray, k: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Double-centre ``S`` (project out the ``l=0`` mode) and take the top-k pair."""
    m = int(S.shape[0])
    H = np.eye(m) - np.ones((m, m)) / m
    St = H @ S @ H
    St = 0.5 * (St + St.T)
    vals, vecs = np.linalg.eigh(St)
    order = np.argsort(-vals)
    return vals[order][:k], vecs[:, order][:, :k]


def _finite(x: float) -> float:
    """Guard against a degenerate ``+1e-12`` denominator."""
    return float(x) if np.isfinite(x) else 0.0


def extract_weyl_spec_features(
    D,
    waist_frac: float = 0.30,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """``F5_weyl_spec`` features of one causal diamond (0/1 matrix only).

    Returns ``{"features": {...}, "waist_idx": ndarray, "eigvecs": {...}}``:

    - ``features``: 15 dimensionless scalars ``weyl_<kernel>_<suffix>``
      (``kernel`` in ``jac / sjC / sjL``);
    - ``waist_idx``: the waist node indices (for the polarization check);
    - ``eigvecs``: ``{kernel: (v1, v2, v3)}`` restricted to the waist.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Dn = np.asarray(D, dtype=bool)
    if Dn.ndim != 2 or Dn.shape[0] != Dn.shape[1]:
        raise ValueError("D must be a square causal matrix")
    n = int(Dn.shape[0])
    if n < 20:
        raise ValueError("diamond must contain at least 20 nodes")

    h_past, h_fut = _longest_chain_lengths(Dn)
    tau = h_past / (h_past + h_fut).astype(np.float64)
    m = max(3, int(round(waist_frac * n)))
    waist_idx = np.sort(np.argsort(np.abs(tau - 0.5), kind="stable")[:m]).astype(np.int64)

    with torch.no_grad():
        Db = torch.as_tensor(Dn, device=dev)
        Df = Db.to(torch.float64)
        Md = torch.round(Df @ Df)
        Lb = Db & (Md == 0)
        AC = Df - Df.t()
        AL_t = Lb.to(torch.float64)
        AL = AL_t - AL_t.t()
        W = torch.as_tensor(waist_idx, device=dev)
        S_sjC = _sj_gram(AC)[W][:, W].cpu().numpy()
        S_sjL = _sj_gram(AL)[W][:, W].cpu().numpy()
        del Db, Df, Md, Lb, AC, AL, AL_t

    S_jac = _jaccard_kernel(Dn, waist_idx)
    kernels = {"jac": S_jac, "sjC": S_sjC, "sjL": S_sjL}

    features: Dict[str, float] = {}
    eigvecs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for tag in WEYL_KERNELS:
        vals, vecs = _centered_top_eigs(kernels[tag], k=6)
        mu1, mu2, mu3, mu4 = (
            float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])
        )
        top3 = [mu1, mu2, mu3]
        features[f"weyl_{tag}_split13"] = _finite(
            (mu1 - mu3) / (mu1 + mu2 + mu3 + 1e-12)
        )
        features[f"weyl_{tag}_split13_m2"] = _finite((mu1 - mu3) / (abs(mu2) + 1e-12))
        features[f"weyl_{tag}_ratio13"] = _finite(mu1 / (abs(mu3) + 1e-12))
        features[f"weyl_{tag}_dipole_cv"] = _finite(
            float(np.std(top3)) / (float(np.mean(top3)) + 1e-12)
        )
        features[f"weyl_{tag}_gap34"] = _finite(mu3 / (abs(mu4) + 1e-12))
        eigvecs[tag] = (vecs[:, 0].copy(), vecs[:, 1].copy(), vecs[:, 2].copy())

    return {"features": features, "waist_idx": waist_idx, "eigvecs": eigvecs}
