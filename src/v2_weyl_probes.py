"""V2 acceleration of the V7 union-Jaccard parity operator.

The mathematical estimator is unchanged.  V2 replaces the dense O(n^2)
geometry scans in ``_exp06_geometry`` with exact sparse integer reductions,
while retaining the v1 union-Jaccard division, FP64 parity projection, and
spectral solver order so the installed V7 outputs are recovered without drift.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

from src.weyl_probes import (
    DEFAULT_DEVICE,
    _petrov_metrics,
    _validate_D,
    cubic_petrov_invariants,
    parity_project_gram,
)

__all__ = ["extract_v7_jac_parity_fast_v2"]


def _exp06_geometry_v2(
    Dn: np.ndarray, waist_frac: float = 0.50,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
]:
    """Exact sparse counterpart of ``src.weyl_probes._exp06_geometry``.

    The longest-chain dynamic program and the six-round integer WL colour
    refinement use SciPy CSR/CSC adjacency and exact int64 sums.  The returned
    ordering, chain lengths, waist indices, and counts agree with the dense v1
    implementation element-for-element.
    """
    n = int(Dn.shape[0])
    csr = csr_matrix(Dn, dtype=np.int64)
    future_n = np.diff(csr.indptr).astype(np.int64, copy=False)
    past_n = np.bincount(csr.indices, minlength=n).astype(np.int64, copy=False)
    topo = np.argsort(past_n, kind="stable").astype(np.int64)

    # Equivalent to the dense strict-lower-triangle check after topo ordering.
    rank = np.empty(n, dtype=np.int64)
    rank[topo] = np.arange(n, dtype=np.int64)
    indptr = csr.indptr
    indices = csr.indices
    for start in range(0, n, 1024):
        stop = min(start + 1024, n)
        lo = int(indptr[start])
        hi = int(indptr[stop])
        if hi == lo:
            continue
        rows = np.repeat(
            np.arange(start, stop, dtype=np.int64), future_n[start:stop]
        )
        if np.any(rank[rows] >= rank[indices[lo:hi]]):
            raise ValueError(
                "D must be a strict transitive DAG with increasing past counts"
            )

    csc = csr.tocsc()
    c_indptr = csc.indptr
    c_indices = csc.indices
    h_past = np.ones(n, dtype=np.int64)
    h_fut = np.ones(n, dtype=np.int64)
    for node in topo:
        lo = int(c_indptr[node])
        hi = int(c_indptr[node + 1])
        if hi > lo:
            h_past[node] = int(h_past[c_indices[lo:hi]].max()) + 1
    for node in topo[::-1]:
        lo = int(indptr[node])
        hi = int(indptr[node + 1])
        if hi > lo:
            h_fut[node] = int(h_fut[indices[lo:hi]].max()) + 1
    del csc

    _, color = np.unique(
        np.column_stack([h_past, h_fut, past_n, future_n]),
        axis=0, return_inverse=True,
    )
    for _ in range(6):
        c = color.astype(np.int64)
        feat = np.column_stack([c, c * c, c * c * c])
        sig = np.column_stack([
            color,
            csr.T.dot(feat),
            csr.dot(feat),
        ]).astype(np.int64, copy=False)
        _, new_color = np.unique(sig, axis=0, return_inverse=True)
        if np.array_equal(new_color, color):
            break
        color = new_color
    canon = np.argsort(color, kind="stable").astype(np.int64)

    tau = h_past / (h_past + h_fut).astype(np.float64)
    tau_c = tau[canon]
    tau_order = np.argsort(tau_c, kind="stable")
    start = int(round(0.15 * n))
    stop = int(round(0.85 * n))
    cuts = np.rint(np.linspace(start, stop, 6)).astype(np.int64)
    slices = [
        tau_order[cuts[i]:cuts[i + 1]].astype(np.int64, copy=True)
        for i in range(5)
    ]
    m = max(4, int(round(float(waist_frac) * n)))
    waist_order = np.argsort(np.abs(tau_c - 0.5), kind="stable")
    wide_idx = waist_order[:m].astype(np.int64, copy=True)
    if any(s.size < 4 for s in slices) or wide_idx.size < 4:
        raise ValueError("diamond is too small for the Exp 06 deep probes")
    return (
        tau_c, h_past[canon], h_fut[canon], slices, wide_idx, canon,
        past_n, future_n,
    )


def extract_v7_jac_parity_fast_v2(
    D,
    waist_frac: float = 0.50,
    device: Optional[str] = None,
    force_full_eigh: bool = False,
) -> Dict[str, Any]:
    """Exact accelerated V7 extractor with automatic CPU/GPU fallback.

    Geometry and causal-order preprocessing use exact sparse integer
    arithmetic.  The union-Jaccard kernel, FP64 parity projection, and spectral
    solve follow the v1 operation order so outputs agree to roundoff.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Dn = _validate_D(D)
    n = int(Dn.shape[0])
    (
        _tau, _hp, _hf, _slices, idx_c, canon,
        past_all_i, future_all_i,
    ) = _exp06_geometry_v2(Dn, waist_frac=float(waist_frac))
    support = canon[idx_c]
    m = int(support.size)

    past_all = past_all_i.astype(np.float64)
    future_all = future_all_i.astype(np.float64)
    p4 = np.power(past_all, 0.25)
    f4 = np.power(future_all, 0.25)
    denom = p4 + f4
    tau_all = np.divide(p4, denom, out=np.zeros_like(p4), where=denom > 0.0)
    tau_sub = tau_all[support]
    product = np.power(past_all[support] * future_all[support], 0.25)
    u_rad_sub = 1.0 - product / max(float(product.max()), 1e-12)

    with torch.no_grad():
        Db = torch.as_tensor(Dn, device=dev, dtype=torch.bool)
        support_t = torch.as_tensor(support, dtype=torch.int64, device=dev)
        B = torch.empty((m, n), dtype=torch.bool, device=dev)
        for start in range(0, m, 1024):
            stop = min(start + 1024, m)
            cols = support_t[start:stop]
            Bp = Db[:, cols].t()
            Bf = Db[cols, :]
            block = Bp | Bf
            local = torch.arange(stop - start, device=dev)
            block[local, cols] = True
            B[start:stop] = block
            del Bp, Bf, block
        del Db
        F = B.to(torch.float32)
        del B
        sizes = F.sum(dim=1, keepdim=True).to(torch.float32)
        S = torch.empty((m, m), dtype=torch.float32, device=dev)
        for start in range(0, m, 4096):
            stop = min(start + 4096, m)
            inter = F[start:stop] @ F.t()
            union = sizes[start:stop] + sizes.t() - inter
            S[start:stop] = inter / torch.clamp(union, min=1.0)
        del F, sizes
        G = parity_project_gram(
            S, tau_sub, u_rad_sub, mode="parity_full", precision="float64"
        )
        del S
        if m <= 4000 or force_full_eigh:
            vals_all, vecs_all = torch.linalg.eigh(G)
            vals = vals_all[-6:].flip(0)
            vecs = vecs_all[:, -6:].flip(1)
            del vals_all, vecs_all
            eigvals = vals.cpu().to(torch.float64).numpy()
            eigvecs = vecs.cpu().to(torch.float64).numpy()
            solver = "eigh"
        else:
            G_np = G.cpu().numpy().astype(np.float64, copy=True)
            v0 = np.linspace(1.0, 2.0, m, dtype=np.float64)
            v0 /= np.linalg.norm(v0)
            vals_np, vecs_np = eigsh(
                G_np, k=6, which="LA", tol=1.0e-12,
                maxiter=3000, ncv=48, v0=v0,
            )
            order = np.argsort(vals_np)[::-1]
            eigvals = vals_np[order].astype(np.float64)
            eigvecs = vecs_np[:, order].astype(np.float64)
            solver = "eigsh"
            del G_np, vals_np, vecs_np
        del G

    metrics = _petrov_metrics(eigvals[:3])
    metrics.update(cubic_petrov_invariants(eigvals[:3]))
    features = {f"V7_jac_parity_{key}": float(value) for key, value in metrics.items()}
    features.update({key: float(value) for key, value in metrics.items()})
    if n >= 6000 and dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "features": features,
        "mu": [float(x) for x in eigvals],
        "eigvecs": tuple(eigvecs[:, i].copy() for i in range(6)),
        "waist_idx": support,
        "waist_frac": float(waist_frac),
        "solver": solver,
    }
