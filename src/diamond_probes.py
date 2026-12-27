"""Zero-boundary, volume-matched causal diamonds and four physics feature families (Exp 03).

A causal diamond of a sprinkled universe is the exclusive causal interval
``I(p, q) = {z : p ≺ z ≺ q}`` for a causal pair ``p ≺ q``.  Inside ``I(p, q)``
no boundary of the sprinkling is visible (for a full ``p, q`` pair), so the
diamond is the natural "zero-boundary" probe volume.

The module provides

- ``extract_matched_diamonds``: greedy, Jaccard-separated selection of causal
  diamonds whose interior size ``n = |I(p, q)| = (C @ C)[p, q]`` lies in a
  matched bin ``[n_min, n_max]``;
- ``extract_all_diamond_features``: the four physics feature families

  1. ``interval``   - 1-hop interval abundance spectrum ``N_k / n`` (k = 0..23)
                      and the global BDG response ``s_BDG(eps)`` (reuses
                      ``src.kernels.bdg_kernel_4d``);
  2. ``chain``      - nonlinear ``m``-chain abundances ``chi_m = C_m / C(n, m)``
                      (m = 2..5), their log-ratios and the exact longest-chain
                      discrete proper time ``L_max``;
  3. ``quantum_sj`` - Pauli-Jordan (``A_L = L - L^T``) and causal
                      (``A_C = D - D^T``) antisymmetric spectra: spectral norm,
                      Frobenius norm, quantum entropies ``S_1, S_2``, SJ
                      participation ratio, leading spectral weights and the
                      log-log decay slope fitted on the first
                      ``min(16, m)`` positive eigenvalues (identical operator
                      definition for both matched diamond bins);
  4. ``conv2``      - two-layer causal interval graph convolution
                      ``H^(2) = 1/2 (Lhat_past + Lhat_fut) H^(1)`` with
                      heterogeneity / assortativity / link-product statistics.

All integer interval counts come from FP64 (``float64``) matrix products on
the GPU with TF32 explicitly disabled, so every entry of ``D @ D`` is an exact
integer.  The diamond size ``n`` is kept as a control scalar: a volume-matched
design must give ``SNR(n) ~ 0``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.kernels import bdg_kernel_4d

__all__ = [
    "DEFAULT_DEVICE",
    "K_INTERVAL",
    "FEATURE_FAMILIES",
    "feature_family",
    "extract_matched_diamonds",
    "extract_all_diamond_features",
]

DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
K_INTERVAL = 24          # interval spectrum k = 0 .. 23
_BDG_EPS = (1.0, 0.2, 0.1, 0.05)
FEATURE_FAMILIES = ("volume", "interval", "chain", "quantum_sj", "conv2")


def _resolve_device(device: Optional[str]) -> torch.device:
    """Return the compute device after switching TF32 off (project rule)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device(device or DEFAULT_DEVICE)


def feature_family(name: str) -> str:
    """Map a feature name to its physics family."""
    if name == "n":
        return "volume"
    if name.startswith("interval_"):
        return "interval"
    if name.startswith("chain_"):
        return "chain"
    if name.startswith("qAL_") or name.startswith("qAC_"):
        return "quantum_sj"
    if name.startswith("conv2_"):
        return "conv2"
    raise KeyError(f"unknown feature name: {name}")


def _candidate_pairs(
    Cb: torch.Tensor, n_min: int, n_max: int, block: int
) -> Tuple[np.ndarray, np.ndarray]:
    """All causal pairs ``(p, q)`` with ``n_min <= (C @ C)[p, q] <= n_max``.

    ``C @ C`` is evaluated in ``block x block`` tiles in FP32 with TF32 off (so
    every entry is an exact integer) and is never materialised in full, which
    keeps the peak GPU memory at roughly ``3 * block * N * 4`` bytes.
    """
    N = int(Cb.shape[0])
    ps: List[torch.Tensor] = []
    qs: List[torch.Tensor] = []
    with torch.no_grad():
        for r0 in range(0, N, block):
            r1 = min(r0 + block, N)
            A = Cb[r0:r1].to(torch.float32)                     # [b1, N]
            for c0 in range(r0, N, block):
                c1 = min(c0 + block, N)
                B = Cb[:, c0:c1].to(torch.float32)              # [N, b2]
                Mb = torch.round(A @ B)                         # exact ints
                mask = Cb[r0:r1, c0:c1] & (Mb >= n_min) & (Mb <= n_max)
                idx = mask.nonzero(as_tuple=False)
                if idx.numel():
                    ps.append((idx[:, 0] + r0).to("cpu", torch.int64))
                    qs.append((idx[:, 1] + c0).to("cpu", torch.int64))
                    del mask, idx
                del Mb, B
            del A
    if not ps:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return torch.cat(ps).numpy(), torch.cat(qs).numpy()


def extract_matched_diamonds(
    C,
    n_min: int,
    n_max: int,
    max_diamonds: int = 30,
    max_jaccard: float = 0.25,
    seed: int = 42,
    device: Optional[str] = None,
    block: int = 2048,
    max_candidates: int = 200_000,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Greedy selection of volume-matched, Jaccard-separated causal diamonds.

    ``C`` is the strict upper-triangular boolean causal matrix ``[N, N]`` of a
    whole universe, ordered by ascending time.  Candidates are all causal pairs
    ``p ≺ q`` whose exclusive interval size ``n = (C @ C)[p, q]`` lies in
    ``[n_min, n_max]``.  The candidate order is shuffled with a fixed ``seed``
    and a pair is accepted when its interior point set
    ``I(p, q) = {z : C[p, z] and C[z, q]}`` has Jaccard overlap
    ``< max_jaccard`` with every already accepted set.

    Returns ``(D_list, n_array)``: the strictly upper-triangular boolean
    sub-matrices ``D = C[I, I]`` (rows/columns ordered by the original time
    index) and their sizes ``n = |I|``.
    """
    if n_min < 1 or n_max < n_min:
        raise ValueError("require 1 <= n_min <= n_max")
    if not (0.0 < max_jaccard <= 1.0):
        raise ValueError("max_jaccard must satisfy 0 < max_jaccard <= 1")
    dev = _resolve_device(device)
    Cn = np.asarray(C, dtype=bool)
    if Cn.ndim != 2 or Cn.shape[0] != Cn.shape[1]:
        raise ValueError("C must be a square causal matrix")

    with torch.no_grad():
        Cb = torch.as_tensor(Cn, device=dev)
        p, q = _candidate_pairs(Cb, int(n_min), int(n_max), int(block))
        del Cb

    if p.size == 0:
        return [], np.zeros(0, dtype=np.int64)
    if p.size > max_candidates:                    # bound the greedy scan
        rng0 = np.random.default_rng(seed)
        keep = rng0.choice(p.size, size=max_candidates, replace=False)
        p, q = p[keep], q[keep]
    rng = np.random.default_rng(seed)
    order = rng.permutation(p.size)

    selected_idx: List[np.ndarray] = []
    for pos in order:
        i, j = int(p[pos]), int(q[pos])
        idx = np.flatnonzero(Cn[i] & Cn[:, j])
        if idx.size == 0:
            continue
        ok = True
        for s in selected_idx:
            inter = int(np.intersect1d(idx, s, assume_unique=True).size)
            jaccard = inter / float(idx.size + s.size - inter)
            if jaccard >= max_jaccard:
                ok = False
                break
        if not ok:
            continue
        selected_idx.append(idx)
        if len(selected_idx) >= max_diamonds:
            break

    diamonds = [np.ascontiguousarray(Cn[np.ix_(idx, idx)]) for idx in selected_idx]
    sizes = np.array([int(idx.size) for idx in selected_idx], dtype=np.int64)
    return diamonds, sizes


def _longest_chain_lengths(Dn: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact longest-chain DP on the time-ordered DAG ``Dn``.

    ``h_past[x]`` is the number of nodes of the longest chain ending at ``x``
    (``x`` included, so it is ``>= 1``); ``h_fut[x]`` is the longest chain
    starting at ``x``.  Each DP step is one vectorised ``max`` over the
    predecessor / successor slice, hence ``O(n^2)`` with no pair loops.
    """
    n = int(Dn.shape[0])
    h_past = np.ones(n, dtype=np.int64)
    for x in range(1, n):
        pred = np.flatnonzero(Dn[:, x])
        if pred.size:
            h_past[x] = int(h_past[pred].max()) + 1
    h_fut = np.ones(n, dtype=np.int64)
    for x in range(n - 2, -1, -1):
        succ = np.flatnonzero(Dn[x, :])
        if succ.size:
            h_fut[x] = int(h_fut[succ].max()) + 1
    return h_past, h_fut


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation that returns 0.0 for a degenerate (zero-variance) column."""
    sa, sb = float(a.std()), float(b.std())
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def extract_all_diamond_features(
    D,
    device: Optional[str] = None,
    check_sj_pairs: bool = False,
) -> Dict[str, float]:
    """All four physics feature families of one causal diamond ``D``.

    ``D`` is the strictly upper-triangular boolean causal matrix of the diamond
    interior (rows/columns in time order), of size ``n x n``.  The returned
    dict contains the control scalar ``n`` plus the ``interval``, ``chain``,
    ``quantum_sj`` and ``conv2`` features; see :func:`feature_family`.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = _resolve_device(device)
    Dn = np.asarray(D, dtype=bool)
    if Dn.ndim != 2 or Dn.shape[0] != Dn.shape[1]:
        raise ValueError("D must be a square causal matrix")
    n = int(Dn.shape[0])
    if n < 4:
        raise ValueError("diamond must contain at least 4 nodes")
    out: Dict[str, float] = {"n": float(n)}

    with torch.no_grad():
        Db = torch.as_tensor(Dn, device=dev)
        Df = Db.to(torch.float64)
        Md_raw = Df @ Df                                  # exclusive interval sizes
        if float((Md_raw - torch.round(Md_raw)).abs().max().item()) != 0.0:
            raise AssertionError("diamond interval matrix is not integer exact")
        Md = torch.round(Md_raw)
        del Md_raw
        Lb = Db & (Md == 0)                               # direct links

        # ---------------- Family 1: classical 1-hop interval abundance + BDG
        sizes = Md[Db].to(torch.int64)
        counts = torch.bincount(sizes, minlength=K_INTERVAL)[:K_INTERVAL].to(torch.float64)
        Nk = counts.cpu().numpy()
        for k in range(K_INTERVAL):
            out[f"interval_Nk_{k:02d}"] = float(Nk[k] / n)
        bdg_feat = np.concatenate([[float(n)], Nk])
        for eps in _BDG_EPS:
            w = bdg_kernel_4d(K_INTERVAL, eps)
            out[f"interval_sbdg_{eps:g}"] = float(np.dot(w, bdg_feat) / n)
        del sizes, counts

        # ---------------- Family 2: nonlinear chains + discrete proper time
        D3 = Md @ Df
        D4 = D3 @ Df
        C2 = float(Df.sum().item())
        C3 = float(Md.sum().item())
        C4 = float(D3.sum().item())
        C5 = float(D4.sum().item())
        del D3, D4
        chi2 = C2 / math.comb(n, 2)
        chi3 = C3 / math.comb(n, 3)
        chi4 = C4 / math.comb(n, 4)
        chi5 = C5 / math.comb(n, 5)
        out["chain_chi2"] = float(chi2)
        out["chain_chi3"] = float(chi3)
        out["chain_chi4"] = float(chi4)
        out["chain_chi5"] = float(chi5)
        out["chain_log_chi3_chi2sq"] = (
            float(math.log(chi3 / chi2**2)) if chi2 > 0 and chi3 > 0 else 0.0
        )
        out["chain_log_chi4_chi2cub"] = (
            float(math.log(chi4 / chi2**3)) if chi2 > 0 and chi4 > 0 else 0.0
        )

        h_past, h_fut = _longest_chain_lengths(Dn)
        L_max = int(h_past.max())
        out["chain_Lmax"] = float(L_max)
        out["chain_Lmax_over_n14"] = float(L_max / n**0.25)
        out["chain_hpast_mean_over_Lmax"] = float(h_past.mean() / L_max)
        out["chain_hpast_std_over_Lmax"] = float(h_past.std() / L_max)
        out["chain_hfut_mean_over_Lmax"] = float(h_fut.mean() / L_max)
        out["chain_hfut_std_over_Lmax"] = float(h_fut.std() / L_max)
        out["chain_geodesic_frac"] = float(np.mean(h_past + h_fut - 1 == L_max))
        out["chain_middle_frac"] = float(
            np.mean((h_past >= L_max / 3.0) & (h_past <= 2.0 * L_max / 3.0))
        )

        # ---------------- Family 3: quantum Pauli-Jordan / Sorkin-Johnston spectrum
        Lf_t = Lb.to(torch.float64)
        AL = Lf_t - Lf_t.t()                              # Pauli-Jordan operator
        AC = Df - Df.t()                                  # causal operator
        for tag, A in (("qAL", AL), ("qAC", AC)):
            sv = torch.linalg.svdvals(A)                  # descending, FP64
            m2 = (int(sv.numel()) // 2) * 2
            hi = sv[:m2:2]
            lo = sv[1:m2:2]
            if check_sj_pairs:
                sel = lo > 1e-10
                diff = float((hi[sel] - lo[sel]).abs().max().item()) if bool(sel.any()) else 0.0
                if diff >= 1e-10:
                    raise AssertionError(
                        f"{tag}: antisymmetric singular values do not pair ({diff:.3e})"
                    )
            lam = hi[hi > 1e-10].cpu().numpy()            # positive eigenvalues of iA
            m = int(lam.size)
            l2 = lam**2
            sum1 = float(lam.sum())
            sum2 = float(l2.sum())
            out[f"{tag}_lam1_over_sqrtn"] = float(lam[0] / math.sqrt(n)) if m else 0.0
            out[f"{tag}_frob_over_n"] = float(math.sqrt(sum2) / n)
            if m and sum1 > 0.0:
                q = lam / sum1
                p = l2 / sum2
                out[f"{tag}_S1"] = float(-np.sum(q * np.log(q)) / math.log(n / 2.0))
                out[f"{tag}_S2"] = float(-np.sum(p * np.log(p)) / math.log(n / 2.0))
                out[f"{tag}_PR"] = float(sum2**2 / (n * float((lam**4).sum())))
            else:
                out[f"{tag}_S1"] = 0.0
                out[f"{tag}_S2"] = 0.0
                out[f"{tag}_PR"] = 0.0
            for r in range(5):
                out[f"{tag}_w{r + 1}"] = (
                    float(lam[r] / math.sqrt(sum2)) if m > r and sum2 > 0 else 0.0
                )
            rk = min(16, m)
            if rk >= 2:
                x = np.log(np.arange(1, rk + 1, dtype=np.float64))
                y = np.log(lam[:rk])
                slope = float(np.polyfit(x, y, 1)[0])
            else:
                slope = 0.0
            out[f"{tag}_slope16"] = slope
        del AL, AC, Lf_t

        # ---------------- Family 4: two-layer causal interval graph convolution
        cols_past = [(Db & (Md == k)).sum(dim=0).to(torch.float64) for k in range(4)]
        cols_fut = [(Db & (Md == k)).sum(dim=1).to(torch.float64) for k in range(4)]
        H1 = torch.stack(cols_past + cols_fut, dim=1)     # [n, 8]
        Lf = Lb.to(torch.float64)
        rf = Lf.sum(dim=1, keepdim=True)
        Lf_hat = torch.where(rf > 0, Lf / rf.clamp(min=1.0), torch.zeros_like(Lf))
        Lp = Lf.t()
        rp = Lp.sum(dim=1, keepdim=True)
        Lp_hat = torch.where(rp > 0, Lp / rp.clamp(min=1.0), torch.zeros_like(Lp))
        H2 = 0.5 * (Lp_hat + Lf_hat) @ H1                 # [n, 8]
        H1n = H1.cpu().numpy()
        H2n = H2.cpu().numpy()
        for j in range(8):
            a1, a2 = H1n[:, j], H2n[:, j]
            out[f"conv2_h1_mean_{j}"] = float(a1.mean())
            out[f"conv2_h1_cv_{j}"] = float(a1.std() / a1.mean()) if a1.mean() != 0 else 0.0
            out[f"conv2_h2_mean_{j}"] = float(a2.mean())
            out[f"conv2_h2_cv_{j}"] = float(a2.std() / a2.mean()) if a2.mean() != 0 else 0.0
            out[f"conv2_corr_{j}"] = _safe_corr(a1, a2)
        npast = H1n[:, 0]
        nfut = H1n[:, 4]
        n0bar = 0.5 * float(npast.mean() + nfut.mean())
        out["conv2_past_fut_link_corr"] = _safe_corr(npast, nfut)
        out["conv2_past_fut_link_product"] = (
            float(np.mean(npast * nfut) / n0bar**2) if n0bar > 0 else 0.0
        )
        del Df, Md, Db, Lb, H1, H2, Lf, Lf_hat, Lp, Lp_hat, cols_past, cols_fut

    return out
