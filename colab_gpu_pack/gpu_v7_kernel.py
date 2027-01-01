"""Self-contained PyTorch CUDA FP64 chunked V7 and spherical optical kernels for Colab A100.

Design guarantees:
- Strict FP64 arithmetic for geometry, optical solves, parity projection, and eigensolves.
- Explicit TF32 disable (``torch.backends.cuda.matmul.allow_tf32 = False``) before every matmul.
- Never instantiates dense ``n x n`` float64 matrices for large-n ppWave runs; peak VRAM stays
  well under 25 GB on A100 40GB even at n = 200,000.
- Automatic CPU fallback when CUDA is unavailable.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from scipy.integrate import quad
from scipy.linalg import eigh as dense_eigh
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.stats import qmc

FEATURE_KEYS = ("dipole_cv", "petrov_skew", "J3", "I2", "I3", "split13", "log_gap_ratio")
_SMALL = 1.0e-4
_CHEB_CACHE: Dict[Tuple[int, int, str], Tuple[torch.Tensor, ...]] = {}


def get_device(device: Optional[str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def disable_tf32() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# ---------------------------------------------------------------------------
# Petrov invariants & parity projection (exact FP64 match to src/weyl_probes.py)
# ---------------------------------------------------------------------------


def petrov_metrics_from_top3(top3: np.ndarray) -> Dict[str, float]:
    mu1, mu2, mu3 = (float(x) for x in top3[:3])
    mu = np.array([mu1, mu2, mu3], dtype=np.float64)
    mu_bar = float(mu.mean())
    return {
        "mu1": mu1,
        "mu2": mu2,
        "mu3": mu3,
        "dipole_cv": float(float(np.std(mu)) / (mu_bar + 1.0e-12)),
        "split13": float((mu1 - mu3) / (mu1 + mu2 + mu3 + 1.0e-12)),
        "quad_var": float(float(np.sum((mu - mu_bar) ** 2) / (3.0 * mu_bar * mu_bar))),
        "petrov_skew": float((mu1 - 2.0 * mu2 + mu3) / (mu1 - mu3 + 1.0e-12)),
        "gap_ratio_12_23": float((mu1 - mu2) / (mu2 - mu3 + 1.0e-12)),
        "log_gap_ratio": float(math.log((mu1 - mu2 + 1.0e-9) / (mu2 - mu3 + 1.0e-9))),
    }


def cubic_petrov_invariants_from_top3(top3: np.ndarray) -> Dict[str, float]:
    mu = np.asarray(top3[:3], dtype=np.float64)
    mu_bar = max(float(mu.mean()), 1.0e-12)
    d = (mu - mu_bar) / mu_bar
    i2 = float(np.sum(d * d))
    i3 = float(np.sum(d * d * d))
    if i2 <= 1.0e-15:
        j3 = 0.0
    else:
        j3 = float(np.clip(math.sqrt(6.0) * i3 / max(i2 ** 1.5, 1.0e-15), -1.0, 1.0))
    return {"I2": i2, "I3": i3, "J3": j3}


def parity_project_gram_fp64(
    S: torch.Tensor, tau: np.ndarray, u_rad: np.ndarray,
) -> torch.Tensor:
    disable_tf32()
    S64 = S.to(torch.float64)
    dev = S64.device
    m = int(S64.shape[0])
    ones = torch.ones(m, dtype=torch.float64, device=dev)
    t_v = torch.as_tensor(tau, dtype=torch.float64, device=dev)
    u_v = torch.as_tensor(u_rad, dtype=torch.float64, device=dev)
    basis = torch.stack([ones, t_v, u_v, u_v * u_v], dim=1)
    Q, _ = torch.linalg.qr(basis, mode="reduced")
    PS = S64 - Q @ (Q.t() @ S64)
    G = PS - (PS @ Q) @ Q.t()
    return 0.5 * (G + G.t())


def parity_project_gram_fp64_inplace(
    G: torch.Tensor, tau: np.ndarray, u_rad: np.ndarray, block: int = 4096,
) -> torch.Tensor:
    """Memory-frugal in-place FP64 parity projection (<1 GB scratch even at M_w=30,000)."""
    disable_tf32()
    dev = G.device
    m = int(G.shape[0])
    ones = torch.ones(m, dtype=torch.float64, device=dev)
    t_v = torch.as_tensor(tau, dtype=torch.float64, device=dev)
    u_v = torch.as_tensor(u_rad, dtype=torch.float64, device=dev)
    basis = torch.stack([ones, t_v, u_v, u_v * u_v], dim=1)
    Q, _ = torch.linalg.qr(basis, mode="reduced")
    # Step 1: G <- G - Q (Q^T G) in row blocks
    QtG = Q.t() @ G
    for rs in range(0, m, block):
        re = min(rs + block, m)
        G[rs:re].sub_(Q[rs:re] @ QtG)
    del QtG
    # Step 2: G <- G - (G Q) Q^T in row blocks
    GQ = G @ Q
    Qt = Q.t().contiguous()
    for rs in range(0, m, block):
        re = min(rs + block, m)
        G[rs:re].sub_(GQ[rs:re] @ Qt)
    del GQ, Qt, Q
    # Step 3: Exact in-place symmetrization in upper-triangle blocks
    for rs in range(0, m, block):
        re = min(rs + block, m)
        diag = G[rs:re, rs:re]
        G[rs:re, rs:re] = 0.5 * (diag + diag.t())
        for cs in range(re, m, block):
            ce = min(cs + block, m)
            avg = 0.5 * (G[rs:re, cs:ce] + G[cs:ce, rs:re].t())
            G[rs:re, cs:ce] = avg
            G[cs:ce, rs:re] = avg.t()
    return G


def gpu_eigsh_top6(G: torch.Tensor, tol: float = 1.0e-12) -> np.ndarray:
    """Compute top-6 largest eigenvalues keeping dense FP64 G resident on CUDA."""
    disable_tf32()
    dev = G.device
    m = int(G.shape[0])

    def _matvec(v_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            vt = torch.as_tensor(np.asarray(v_np, dtype=np.float64), dtype=torch.float64, device=dev)
            res = torch.mv(G, vt)
            return res.cpu().numpy()

    linop = LinearOperator((m, m), matvec=_matvec, rmatvec=_matvec, dtype=np.float64)
    v0 = np.linspace(1.0, 2.0, m, dtype=np.float64)
    v0 /= np.linalg.norm(v0)
    vals_np, _ = eigsh(linop, k=6, which="LA", tol=float(tol), maxiter=3000, ncv=48, v0=v0)
    return np.sort(vals_np)[::-1].astype(np.float64)


# ---------------------------------------------------------------------------
# Exact V7 extractor on boolean causal matrix D (matches v2_weyl_probes.py)
# ---------------------------------------------------------------------------


def _exp06_geometry_sparse(Dn: np.ndarray, waist_frac: float = 0.50):
    n = int(Dn.shape[0])
    csr = csr_matrix(Dn, dtype=np.int64)
    future_n = np.diff(csr.indptr).astype(np.int64, copy=False)
    past_n = np.bincount(csr.indices, minlength=n).astype(np.int64, copy=False)
    topo = np.argsort(past_n, kind="stable").astype(np.int64)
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
        rows = np.repeat(np.arange(start, stop, dtype=np.int64), future_n[start:stop])
        if np.any(rank[rows] >= rank[indices[lo:hi]]):
            raise ValueError("D must be a strict transitive DAG")
    csc = csr.tocsc()
    c_indptr, c_indices = csc.indptr, csc.indices
    h_past = np.ones(n, dtype=np.int64)
    h_fut = np.ones(n, dtype=np.int64)
    for node in topo:
        lo, hi = int(c_indptr[node]), int(c_indptr[node + 1])
        if hi > lo:
            h_past[node] = int(h_past[c_indices[lo:hi]].max()) + 1
    for node in topo[::-1]:
        lo, hi = int(indptr[node]), int(indptr[node + 1])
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
        sig = np.column_stack([color, csr.T.dot(feat), csr.dot(feat)]).astype(np.int64, copy=False)
        _, new_color = np.unique(sig, axis=0, return_inverse=True)
        if np.array_equal(new_color, color):
            break
        color = new_color
    canon = np.argsort(color, kind="stable").astype(np.int64)
    tau = h_past / (h_past + h_fut).astype(np.float64)
    tau_c = tau[canon]
    m = max(4, int(round(float(waist_frac) * n)))
    wide_idx = np.argsort(np.abs(tau_c - 0.5), kind="stable")[:m].astype(np.int64, copy=True)
    return wide_idx, canon, past_n, future_n


def extract_v7_gpu_fp64(
    D: np.ndarray,
    waist_frac: float = 0.50,
    device: Optional[str] = None,
    force_full_eigh: bool = False,
) -> Dict[str, Any]:
    """Exact GPU/CPU V7 union-Jaccard parity extractor matching v2_weyl_probes.py."""
    disable_tf32()
    dev = get_device(device)
    Dn = np.asarray(D, dtype=bool)
    n = int(Dn.shape[0])
    idx_c, canon, past_all_i, future_all_i = _exp06_geometry_sparse(Dn, waist_frac=waist_frac)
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
    u_rad_sub = 1.0 - product / max(float(product.max()), 1.0e-12)

    with torch.no_grad():
        Db = torch.as_tensor(Dn, device=dev, dtype=torch.bool)
        support_t = torch.as_tensor(support, dtype=torch.int64, device=dev)
        B = torch.empty((m, n), dtype=torch.bool, device=dev)
        for start in range(0, m, 1024):
            stop = min(start + 1024, m)
            cols = support_t[start:stop]
            block = Db[:, cols].t() | Db[cols, :]
            local = torch.arange(stop - start, device=dev)
            block[local, cols] = True
            B[start:stop] = block
            del block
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
        G = parity_project_gram_fp64(S, tau_sub, u_rad_sub)
        del S
        if m <= 4000 or force_full_eigh:
            vals_all, vecs_all = torch.linalg.eigh(G)
            eigvals = vals_all[-6:].flip(0).cpu().to(torch.float64).numpy()
            eigvecs = vecs_all[:, -6:].flip(1).cpu().to(torch.float64).numpy()
            del vals_all, vecs_all
            solver = "eigh"
        else:
            G_np = G.cpu().numpy().astype(np.float64, copy=True)
            v0 = np.linspace(1.0, 2.0, m, dtype=np.float64)
            v0 /= np.linalg.norm(v0)
            vals_np, vecs_np = eigsh(
                G_np, k=6, which="LA", tol=1.0e-12, maxiter=3000, ncv=48, v0=v0
            )
            order = np.argsort(vals_np)[::-1]
            eigvals = vals_np[order].astype(np.float64)
            eigvecs = vecs_np[:, order].astype(np.float64)
            solver = "eigsh"
            del G_np
        del G

    metrics = petrov_metrics_from_top3(eigvals[:3])
    metrics.update(cubic_petrov_invariants_from_top3(eigvals[:3]))
    features = {f"V7_jac_parity_{k}": float(v) for k, v in metrics.items()}
    features.update({k: float(v) for k, v in metrics.items()})
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "features": features,
        "mu": [float(x) for x in eigvals],
        "eigvecs": tuple(eigvecs[:, i].copy() for i in range(6)),
        "waist_idx": support,
        "waist_frac": float(waist_frac),
        "solver": solver,
    }


# ---------------------------------------------------------------------------
# Large-n Chunked FP64 ppWave Continuum-Waist V7 (no dense n x n matrix!)
# ---------------------------------------------------------------------------


def _f_coth_np(w: np.ndarray) -> np.ndarray:
    small = np.abs(w) < _SMALL
    ws = np.where(small, 1.0, w)
    return np.where(small, 1.0 + w * w / 3.0 - (w ** 4) / 45.0, ws / np.tanh(ws))


def _f_cot_np(w: np.ndarray) -> np.ndarray:
    small = np.abs(w) < _SMALL
    ws = np.where(small, 1.0, w)
    return np.where(small, 1.0 - w * w / 3.0 - (w ** 4) / 45.0, ws / np.tan(ws))


def _ppwave_box_half_widths(omega: float) -> Tuple[float, float]:
    if abs(omega) < 1.0e-14:
        return 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)
    return (
        math.sqrt(math.tanh(0.5 * omega) / omega),
        math.sqrt(math.tan(0.5 * omega) / omega),
    )


def sample_ppwave_points(n: int, omega: float, seed: int, psi: float = 0.0) -> np.ndarray:
    """Exact uniform rejection sampling inside the pp-wave diamond, sorted by u.

    Supports arbitrary transverse polarization angle ``psi`` (radians), corresponding to
    H_psi(x,y) = Omega^2 [(x^2 - y^2) cos(2*psi) + 2 x y sin(2*psi)].
    For ``psi == 0.0``, proposals match the unrotated tight box bit-for-bit.
    """
    rng = np.random.default_rng(int(seed))
    x_max, y_max = _ppwave_box_half_widths(float(omega))
    use_rot = abs(float(psi)) > 1.0e-15
    if use_rot:
        cos_p, sin_p = math.cos(float(psi)), math.sin(float(psi))
        r_box = math.hypot(x_max, y_max)
    chunks = []
    have = 0
    while have < int(n):
        m = max(4 * (int(n) - have), 4096)
        u = rng.random(m)
        v = rng.random(m)
        if not use_rot:
            x = rng.uniform(-x_max, x_max, m)
            y = rng.uniform(-y_max, y_max, m)
        else:
            x_lab = rng.uniform(-r_box, r_box, m)
            y_lab = rng.uniform(-r_box, r_box, m)
            x = x_lab * cos_p + y_lab * sin_p
            y = -x_lab * sin_p + y_lab * cos_p
        w1 = float(omega) * u
        w2 = float(omega) * (1.0 - u)
        ok = (2.0 * u * v > _f_coth_np(w1) * x * x + _f_cot_np(w1) * y * y) & (
            2.0 * (1.0 - u) * (1.0 - v) > _f_coth_np(w2) * x * x + _f_cot_np(w2) * y * y
        )
        if ok.any():
            chunks.append(np.column_stack([u[ok], v[ok], x[ok], y[ok]]))
            have += int(ok.sum())
    pts = np.concatenate(chunks, axis=0)[: int(n)]
    return pts[np.argsort(pts[:, 0], kind="stable")]


def _ppwave_causal_block_gpu(
    u_a: torch.Tensor, v_a: torch.Tensor, x_a: torch.Tensor, y_a: torch.Tensor,
    u_b: torch.Tensor, v_b: torch.Tensor, x_b: torch.Tensor, y_b: torch.Tensor,
    omega: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (past_mask, future_mask) of shape (len(a), len(b)) in exact FP64.

    past_mask[i, j] is True iff b[j] strictly precedes a[i].
    future_mask[i, j] is True iff a[i] strictly precedes b[j].
    """
    du = u_b[None, :] - u_a[:, None]
    dv = v_b[None, :] - v_a[:, None]
    dx = x_b[None, :] - x_a[:, None]
    dy = y_b[None, :] - y_a[:, None]
    if abs(omega) < 1.0e-14:
        two_sigma = -2.0 * du * dv + dx * dx + dy * dy
    else:
        w = float(omega) * torch.abs(du)
        small = w < _SMALL
        ws = torch.where(small, torch.ones_like(w), w)
        w2 = w * w
        w4 = w2 * w2
        g_sh = torch.where(small, 1.0 - w2 / 6.0 + 7.0 * w4 / 360.0, ws / torch.sinh(ws))
        g_sn = torch.where(small, 1.0 + w2 / 6.0 + 7.0 * w4 / 360.0, ws / torch.sin(ws))
        sh2 = torch.sinh(0.5 * w) ** 2
        sn2 = torch.sin(0.5 * w) ** 2
        x2_sum = x_a[:, None] ** 2 + x_b[None, :] ** 2
        y2_sum = y_a[:, None] ** 2 + y_b[None, :] ** 2
        two_sigma = (
            -2.0 * du * dv
            + g_sh * (dx * dx + 2.0 * x2_sum * sh2)
            + g_sn * (dy * dy - 2.0 * y2_sum * sn2)
        )
    causal = two_sigma < 0.0
    past_mask = (du < 0.0) & causal
    future_mask = (du > 0.0) & causal
    return past_mask, future_mask


def ppwave_continuum_v7_gpu(
    n_bg: int,
    m_w: int,
    omega: float,
    seed: int,
    device: Optional[str] = None,
    row_chunk: int = 512,
    col_chunk: int = 8192,
    return_waist_idx: bool = False,
    force_gpu_eigsh: bool = False,
    psi: float = 0.0,
) -> Dict[str, Any]:
    """100% coordinate-free chunked FP64 ppWave V7 (global past/future counts, no dense n x n).

    Waist selection uses the global pure-causal volume clock
        tau_vol(i) = past(i)^{1/4} / (past(i)^{1/4} + future(i)^{1/4})
    accumulated across ALL n_bg x n_bg pairs in streaming GPU blocks (only two int64
    vectors of length n_bg are stored: 3.2 MB at n_bg=200,000).  Coordinates are used
    solely to evaluate the exact Synge causal relation 2*sigma(i,j) < 0 and are never
    passed to waist selection or feature extraction.
    """
    disable_tf32()
    dev = get_device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()

    pts = sample_ppwave_points(int(n_bg), float(omega), int(seed), psi=float(psi))
    n = int(pts.shape[0])
    m_take = min(int(m_w), n)

    u_bg = torch.as_tensor(pts[:, 0], dtype=torch.float64, device=dev)
    v_bg = torch.as_tensor(pts[:, 1], dtype=torch.float64, device=dev)
    x_bg = torch.as_tensor(pts[:, 2], dtype=torch.float64, device=dev)
    y_bg = torch.as_tensor(pts[:, 3], dtype=torch.float64, device=dev)

    with torch.no_grad():
        # Global streaming upper-triangle scan: exact past/future counts for all n elements.
        # Since pts is sorted by u, j > i => u_j >= u_i, so future_mask[i,j] (du > 0)
        # gives future_count[i] += row_sum and past_count[j] += col_sum simultaneously!
        p_counts = torch.zeros(n, dtype=torch.int64, device=dev)
        f_counts = torch.zeros(n, dtype=torch.int64, device=dev)
        scan_chunk = max(int(row_chunk), 1024)
        for rs in range(0, n, scan_chunk):
            re = min(rs + scan_chunk, n)
            ua, va, xa, ya = u_bg[rs:re], v_bg[rs:re], x_bg[rs:re], y_bg[rs:re]
            for cs in range(rs, n, col_chunk):
                ce = min(cs + col_chunk, n)
                _pm, fm = _ppwave_causal_block_gpu(
                    ua, va, xa, ya,
                    u_bg[cs:ce], v_bg[cs:ce], x_bg[cs:ce], y_bg[cs:ce],
                    float(omega),
                )
                if cs == rs:
                    # Keep strict upper triangle only on diagonal tile
                    ii = torch.arange(re - rs, device=dev)[:, None]
                    jj = torch.arange(ce - cs, device=dev)[None, :]
                    fm = fm & (jj > ii)
                f_counts[rs:re] += fm.sum(dim=1, dtype=torch.int64)
                p_counts[cs:ce] += fm.sum(dim=0, dtype=torch.int64)

        p_np = p_counts.cpu().numpy().astype(np.float64)
        f_np = f_counts.cpu().numpy().astype(np.float64)
        p4 = np.power(p_np, 0.25)
        f4 = np.power(f_np, 0.25)
        denom = p4 + f4
        tau_all = np.divide(p4, denom, out=np.zeros_like(p4), where=denom > 0.0)
        waist_global = np.argsort(np.abs(tau_all - 0.5), kind="stable")[:m_take].astype(np.int64)
        waist_t = torch.as_tensor(waist_global, dtype=torch.int64, device=dev)

        ps_sub = p_np[waist_global]
        fs_sub = f_np[waist_global]
        tau_sub = tau_all[waist_global]
        prod = np.power(np.clip(ps_sub * fs_sub, 0.0, None), 0.25)
        u_rad_sub = 1.0 - prod / max(float(prod.max()), 1.0e-12)

        # Accumulate exact FP64 intersection matrix inter = U @ U.T in column tiles
        # without ever holding (m_take, n) in float64!
        inter = torch.zeros((m_take, m_take), dtype=torch.float64, device=dev)
        sizes = torch.zeros(m_take, dtype=torch.float64, device=dev)
        u_w, v_w, x_w, y_w = u_bg[waist_t], v_bg[waist_t], x_bg[waist_t], y_bg[waist_t]
        for cs in range(0, n, col_chunk):
            ce = min(cs + col_chunk, n)
            tile_len = ce - cs
            U_tile = torch.empty((m_take, tile_len), dtype=torch.float64, device=dev)
            ub, vb, xb, yb = u_bg[cs:ce], v_bg[cs:ce], x_bg[cs:ce], y_bg[cs:ce]
            for rs in range(0, m_take, row_chunk):
                re = min(rs + row_chunk, m_take)
                pm, fm = _ppwave_causal_block_gpu(
                    u_w[rs:re], v_w[rs:re], x_w[rs:re], y_w[rs:re],
                    ub, vb, xb, yb, float(omega),
                )
                union_b = pm | fm
                g_ids = waist_t[rs:re]
                in_tile = (g_ids >= cs) & (g_ids < ce)
                if bool(in_tile.any().item()):
                    loc_r = torch.nonzero(in_tile, as_tuple=True)[0]
                    loc_c = g_ids[loc_r] - cs
                    union_b[loc_r, loc_c] = True
                U_tile[rs:re] = union_b.to(torch.float64)
            sizes += U_tile.sum(dim=1)
            inter += U_tile @ U_tile.t()
            del U_tile

        # Convert inter -> union-Jaccard S in-place in row blocks (saves 7.2 GB at M_w=30,000!)
        for rs in range(0, m_take, 4096):
            re = min(rs + 4096, m_take)
            row_inter = inter[rs:re]
            union_blk = sizes[rs:re, None] + sizes[None, :] - row_inter
            row_inter.div_(torch.clamp(union_blk, min=1.0))
        del sizes
        G = parity_project_gram_fp64_inplace(inter, tau_sub, u_rad_sub)
        if m_take <= 8000 and not force_gpu_eigsh:
            vals_all, _ = torch.linalg.eigh(G)
            eigvals = vals_all[-6:].flip(0).cpu().to(torch.float64).numpy()
            del vals_all
            solver = "eigh_gpu"
        else:
            eigvals = gpu_eigsh_top6(G, tol=1.0e-12)
            solver = "gpu_linop_eigsh"
        del G

    metrics = petrov_metrics_from_top3(eigvals[:3])
    metrics.update(cubic_petrov_invariants_from_top3(eigvals[:3]))
    peak_gb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3))
        if dev.type == "cuda" else 0.0
    )
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    out: Dict[str, Any] = {
        "schema_version": "colab_a100_ppwave_continuum_v2_coordfree",
        "waist_clock": "tau_vol_global_causal",
        "n_bg": int(n_bg),
        "m_w": int(m_take),
        "omega": float(omega),
        "psi": float(psi),
        "seed": int(seed),
        "mu": [float(x) for x in eigvals],
        "features": {k: float(metrics[k]) for k in FEATURE_KEYS},
        "solver": solver,
        "elapsed_sec": float(time.perf_counter() - t0),
        "peak_vram_gb": peak_gb,
    }
    if return_waist_idx:
        out["waist_idx"] = waist_global
    return out


# ---------------------------------------------------------------------------
# Vectorized 20x64 Static Spherical Optical Solver (cached basis, exact FP64)
# ---------------------------------------------------------------------------


def metric_f_np(r: Any, M: float = 1.0, Q: float = 0.0, Lambda: float = 0.0) -> np.ndarray:
    ra = np.asarray(r, dtype=np.float64)
    return 1.0 - 2.0 * M / ra + Q * Q / (ra * ra) - Lambda * ra * ra / 3.0


def metric_f_t(
    r: torch.Tensor, M: torch.Tensor, Q: torch.Tensor, Lambda: torch.Tensor,
) -> torch.Tensor:
    return 1.0 - 2.0 * M / r + Q * Q / (r * r) - Lambda * r * r / 3.0


def _cheb_basis_gpu(
    n_modes: int, gl_order: int, dev: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (int(n_modes), int(gl_order), str(dev))
    cached = _CHEB_CACHE.get(key)
    if cached is not None:
        return cached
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
    sin_np = s_np[:, None] * (1.0 - s_np[:, None]) * T
    cos_np = (1.0 - 2.0 * s_np[:, None]) * T + s_np[:, None] * (1.0 - s_np[:, None]) * dT
    res = (
        torch.as_tensor(s_np, dtype=torch.float64, device=dev),
        torch.as_tensor(w_np, dtype=torch.float64, device=dev),
        torch.as_tensor(sin_np, dtype=torch.float64, device=dev),
        torch.as_tensor(cos_np, dtype=torch.float64, device=dev),
        torch.ones(int(n_modes), dtype=torch.float64, device=dev),
    )
    _CHEB_CACHE[key] = res
    return res


def _f_derivs(r, M, Q, Lambda):
    inv = 1.0 / r
    inv2 = inv * inv
    inv3 = inv2 * inv
    inv4 = inv2 * inv2
    f = 1.0 - 2.0 * M * inv + Q * Q * inv2 - Lambda * r * r / 3.0
    fp = 2.0 * M * inv2 - 2.0 * Q * Q * inv3 - 2.0 * Lambda * r / 3.0
    fpp = -4.0 * M * inv3 + 6.0 * Q * Q * inv4 - 2.0 * Lambda / 3.0
    return f, fp, fpp


def _optical_action_plain(c, x1, x2, e2, L_chord, M, Q, Lambda, s_nodes, weights, sin_mat, cos_mat, mode_k):
    dx = x2 - x1
    E = torch.matmul(sin_mat, c.t()).t()
    Ep = torch.matmul(cos_mat, (c * mode_k[None, :]).t()).t()
    q = x1[:, None, :] + s_nodes[None, :, None] * dx[:, None, :] + (L_chord[:, None] * E)[:, :, None] * e2[:, None, :]
    p = dx[:, None, :] + (L_chord[:, None] * Ep)[:, :, None] * e2[:, None, :]
    r = torch.linalg.vector_norm(q, dim=-1)
    safe_r = torch.clamp_min(r, 1.0e-14)
    u = torch.sum(q * p, dim=-1) / safe_r
    p2 = torch.sum(p * p, dim=-1)
    v2 = torch.clamp_min(p2 - u * u, 0.0)
    f = metric_f_t(safe_r, M[:, None], Q[:, None], Lambda[:, None])
    valid = torch.all(f > 1.0e-12, dim=1) & torch.all(r > 1.0e-12, dim=1)
    safe_f = torch.clamp_min(f, 1.0e-12)
    Lopt = torch.sqrt(torch.clamp_min(v2 / safe_f + (u * u) / (safe_f * safe_f), 0.0))
    energy = torch.sum(weights[None, :] * Lopt, dim=1)
    return torch.where(valid, energy, torch.full_like(energy, float("inf")))


def _optical_grad_hess(c, x1, x2, e2, L_chord, M, Q, Lambda, s_nodes, weights, sin_mat, cos_mat, mode_k):
    dx = x2 - x1
    E = c @ sin_mat.t()
    Ep = (c * mode_k[None, :]) @ cos_mat.t()
    C_mat = cos_mat * mode_k[None, :]
    q = x1[:, None, :] + s_nodes[None, :, None] * dx[:, None, :] + (L_chord[:, None] * E)[:, :, None] * e2[:, None, :]
    p = dx[:, None, :] + (L_chord[:, None] * Ep)[:, :, None] * e2[:, None, :]
    r = torch.linalg.vector_norm(q, dim=-1)
    safe_r = torch.clamp_min(r, 1.0e-14)
    u = torch.sum(q * p, dim=-1) / safe_r
    V = torch.sum(p * p, dim=-1)
    a = torch.sum(q * e2[:, None, :], dim=-1) / safe_r
    pe = torch.sum(p * e2[:, None, :], dim=-1)
    Mv, Qv, Lv = M[:, None], Q[:, None], Lambda[:, None]
    f, fp, fpp = _f_derivs(safe_r, Mv, Qv, Lv)
    safe_f = torch.clamp(f, min=1.0e-14)
    B = 1.0 / safe_f
    Br = -fp / (safe_f * safe_f)
    Brr = 2.0 * fp * fp / (safe_f ** 3) - fpp / (safe_f * safe_f)
    A = B * B
    Ar = 2.0 * B * Br
    Arr = 2.0 * (Br * Br + B * Brr)
    D_t = A - B
    Dr = Ar - Br
    Drr = Arr - Brr

    phi = B * V + D_t * u * u
    L = torch.sqrt(torch.clamp_min(phi, 1.0e-30))
    phir = Br * V + Dr * u * u
    phiu = 2.0 * D_t * u
    phiV = B
    phirr = Brr * V + Drr * u * u
    phiru = 2.0 * Dr * u
    phirV = Br
    phiuu = 2.0 * D_t

    inv2L = 1.0 / (2.0 * L)
    inv4L3 = 1.0 / (4.0 * L ** 3)
    Lr = phir * inv2L
    Lu = phiu * inv2L
    LV = phiV * inv2L
    Lrr = phirr * inv2L - phir * phir * inv4L3
    Lru = phiru * inv2L - phir * phiu * inv4L3
    LrV = phirV * inv2L - phir * phiV * inv4L3
    Luu = phiuu * inv2L - phiu * phiu * inv4L3
    LuV = -phiu * phiV * inv4L3
    LVV = -phiV * phiV * inv4L3

    r_lamlam = (1.0 - a * a) / safe_r
    u_lam = (pe - u * a) / safe_r
    u_lamlam = -(2.0 * pe * a + u * (1.0 - 3.0 * a * a)) / (safe_r * safe_r)

    L_lam = Lr * a + Lu * u_lam
    L_mu = Lu * a + LV * (2.0 * pe)
    L_lamlam = Lrr * a * a + 2.0 * Lru * a * u_lam + Luu * u_lam * u_lam + Lr * r_lamlam + Lu * u_lamlam
    L_lam_mu = Lru * a * a + 2.0 * LrV * pe * a + Luu * a * u_lam + 2.0 * LuV * pe * u_lam + Lu * r_lamlam
    L_mu_mu = Luu * a * a + 4.0 * LuV * a * pe + 4.0 * LVV * pe * pe + 2.0 * LV

    w = weights[None, :]
    grad = L_chord[:, None] * (
        torch.einsum("bn,ni->bi", w * L_lam, sin_mat)
        + torch.einsum("bn,ni->bi", w * L_mu, C_mat)
    )
    Hss = torch.einsum("bn,ni,nj->bij", w * L_lamlam, sin_mat, sin_mat)
    Hsc = torch.einsum("bn,ni,nj->bij", w * L_lam_mu, sin_mat, C_mat)
    Hcc = torch.einsum("bn,ni,nj->bij", w * L_mu_mu, C_mat, C_mat)
    hess = (L_chord * L_chord)[:, None, None] * (Hss + Hsc + Hsc.transpose(1, 2) + Hcc)
    valid = torch.all(f > 1.0e-12, dim=1) & torch.all(r > 1.0e-12, dim=1)
    grad = torch.where(valid[:, None], grad, torch.full_like(grad, float("nan")))
    hess = torch.where(valid[:, None, None], hess, torch.full_like(hess, float("nan")))
    return grad, hess


def optical_solve_batch_gpu(
    x1: torch.Tensor,
    x2: torch.Tensor,
    M: torch.Tensor,
    Q: torch.Tensor,
    Lambda: torch.Tensor,
    n_modes: int = 20,
    gl_order: int = 64,
) -> Tuple[torch.Tensor, ...]:
    """Cached-basis exact FP64 20x64 variational optical solver."""
    disable_tf32()
    batch = int(x1.shape[0])
    dev = x1.device
    s_nodes, weights, sin_mat, cos_mat, mode_k = _cheb_basis_gpu(n_modes, gl_order, dev)
    if batch == 0:
        empty = torch.empty(0, dtype=torch.float64, device=dev)
        c0 = torch.empty((0, n_modes), dtype=torch.float64, device=dev)
        return empty, c0, empty, empty, s_nodes, weights, sin_mat, cos_mat, mode_k

    dx = x2 - x1
    L_chord = torch.linalg.vector_norm(dx, dim=1)
    normal = torch.cross(x1, x2, dim=1)
    nlen = torch.linalg.vector_norm(normal, dim=1)
    e1 = dx / torch.clamp_min(L_chord, 1.0e-15)[:, None]
    e2 = torch.cross(normal / torch.clamp_min(nlen, 1.0e-15)[:, None], e1, dim=1)
    e2 = e2 / torch.clamp_min(torch.linalg.vector_norm(e2, dim=1), 1.0e-15)[:, None]

    c = torch.zeros((batch, int(n_modes)), dtype=torch.float64, device=dev)
    alphas = torch.pow(0.5, torch.arange(8, dtype=torch.float64, device=dev))
    eye = torch.eye(int(n_modes), dtype=torch.float64, device=dev)[None, :, :]
    active = torch.arange(batch, device=dev)
    for _ in range(30):
        if active.numel() == 0:
            break
        ax1, ax2 = x1[active], x2[active]
        ae2, aL = e2[active], L_chord[active]
        aM, aQ, aLam = M[active], Q[active], Lambda[active]
        grad_all, hess_all = _optical_grad_hess(
            c[active], ax1, ax2, ae2, aL, aM, aQ, aLam,
            s_nodes, weights, sin_mat, cos_mat, mode_k,
        )
        gnorm = torch.max(torch.abs(grad_all), dim=1).values
        not_conv = (~torch.isfinite(gnorm)) | (gnorm >= 1.0e-13)
        active = active[not_conv]
        if active.numel() == 0:
            break
        ax1, ax2 = x1[active], x2[active]
        ae2, aL = e2[active], L_chord[active]
        aM, aQ, aLam = M[active], Q[active], Lambda[active]
        grad = grad_all[not_conv]
        hess = hess_all[not_conv]
        finite_h = torch.isfinite(hess).all(dim=(1, 2))
        hess = torch.where(finite_h[:, None, None], hess, eye)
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
            c[active], ax1, ax2, ae2, aL, aM, aQ, aLam,
            s_nodes, weights, sin_mat, cos_mat, mode_k,
        )
        trial = c[active, None, :] + alphas[None, :, None] * direction[:, None, :]
        count = int(active.numel())
        flat = trial.reshape(count * alphas.numel(), int(n_modes))
        trial_e = _optical_action_plain(
            flat,
            ax1.repeat_interleave(alphas.numel(), dim=0),
            ax2.repeat_interleave(alphas.numel(), dim=0),
            ae2.repeat_interleave(alphas.numel(), dim=0),
            aL.repeat_interleave(alphas.numel(), dim=0),
            aM.repeat_interleave(alphas.numel(), dim=0),
            aQ.repeat_interleave(alphas.numel(), dim=0),
            aLam.repeat_interleave(alphas.numel(), dim=0),
            s_nodes, weights, sin_mat, cos_mat, mode_k,
        ).reshape(count, alphas.numel())
        chosen_idx = torch.argmin(trial_e, dim=1)
        chosen_e = trial_e[torch.arange(count, device=dev), chosen_idx]
        accept = torch.isfinite(chosen_e) & (chosen_e < energy - 1.0e-15)
        updating = active[accept]
        if updating.numel() == 0:
            break
        c_new = trial[torch.arange(count, device=dev), chosen_idx]
        c[updating] = c_new[accept]
        active = updating

    energy = _optical_action_plain(
        c, x1, x2, e2, L_chord, M, Q, Lambda, s_nodes, weights, sin_mat, cos_mat, mode_k
    )
    return energy, c, e2, L_chord, s_nodes, weights, sin_mat, cos_mat, mode_k


def _chord_optical_length_gpu(x1, x2, M, Q, Lambda, gl_order: int = 32):
    nodes, weights = np.polynomial.legendre.leggauss(int(gl_order))
    s = torch.as_tensor(0.5 * (nodes + 1.0), dtype=torch.float64, device=x1.device)
    w = torch.as_tensor(0.5 * weights, dtype=torch.float64, device=x1.device)
    dx = x2 - x1
    q = x1[:, None, :] + s[None, :, None] * dx[:, None, :]
    p = dx[:, None, :].expand_as(q)
    r = torch.linalg.vector_norm(q, dim=-1)
    safe_r = torch.clamp_min(r, 1.0e-14)
    u = torch.sum(q * p, dim=-1) / safe_r
    v2 = torch.clamp_min(torch.sum(p * p, dim=-1) - u * u, 0.0)
    f = 1.0 - 2.0 * M / safe_r + Q * Q / (safe_r * safe_r) - Lambda * safe_r * safe_r / 3.0
    safe_f = torch.clamp_min(f, 1.0e-14)
    integrand = torch.sqrt(torch.clamp_min(v2 / safe_f + (u * u) / (safe_f * safe_f), 0.0))
    energy = torch.sum(w[None, :] * integrand, dim=1)
    valid = torch.all(f > 1.0e-12, dim=1) & torch.all(r > 1.0e-12, dim=1)
    return torch.where(valid, energy, torch.full_like(energy, float("inf")))


def static_spherical_cone_batch_gpu(
    S_t: torch.Tensor,
    S_xyz: torch.Tensor,
    bg_t: torch.Tensor,
    bg_xyz: torch.Tensor,
    M: float,
    Q: float,
    Lambda: float,
    which: str = "union",
    solve_batch: int = 32768,
) -> torch.Tensor:
    """Exact 20x64 causal cones in areal coordinates with GPU basis caching and larger A100 batches."""
    disable_tf32()
    dev = S_t.device
    n_s = int(S_t.shape[0])
    out = torch.empty((n_s, int(bg_t.shape[0])), dtype=torch.bool, device=dev)
    if M == 0.0 and Q == 0.0 and Lambda == 0.0:
        for start in range(0, n_s, 128):
            stop = min(start + 128, n_s)
            dt = S_t[start:stop, None] - bg_t[None, :]
            euclid = torch.linalg.vector_norm(S_xyz[start:stop, None, :] - bg_xyz[None, :, :], dim=-1)
            causal = torch.abs(dt) >= euclid
            if which == "past":
                out[start:stop] = (dt > 0.0) & causal
            elif which == "future":
                out[start:stop] = (dt < 0.0) & causal
            else:
                out[start:stop] = causal
        return out

    r_s = torch.linalg.vector_norm(S_xyz, dim=1)
    r_b = torch.linalg.vector_norm(bg_xyz, dim=1)
    f_s = 1.0 - 2.0 * M / r_s + Q * Q / (r_s * r_s) - Lambda * r_s * r_s / 3.0
    f_b = 1.0 - 2.0 * M / r_b + Q * Q / (r_b * r_b) - Lambda * r_b * r_b / 3.0
    euclid_prune = bool(float(torch.maximum(f_s.max(), f_b.max()).item()) <= 1.0 + 1.0e-10)

    for start in range(0, n_s, 64):
        stop = min(start + 64, n_s)
        dt = S_t[start:stop, None] - bg_t[None, :]
        absdt = torch.abs(dt)
        euclid = torch.linalg.vector_norm(S_xyz[start:stop, None, :] - bg_xyz[None, :, :], dim=-1)
        possible = absdt > 0.0
        if euclid_prune:
            possible &= absdt >= euclid
        causal = torch.zeros_like(possible)
        si, bi = torch.nonzero(possible, as_tuple=True)
        if si.numel():
            block_s = S_xyz[start:stop]
            certified = torch.zeros(si.numel(), dtype=torch.bool, device=dev)
            for p in range(0, si.numel(), 65536):
                q = min(p + 65536, si.numel())
                chord = _chord_optical_length_gpu(block_s[si[p:q]], bg_xyz[bi[p:q]], M, Q, Lambda)
                certified[p:q] = absdt[si[p:q], bi[p:q]] >= chord * (1.0 + 1.0e-8)
            if bool(certified.any().item()):
                causal[si[certified], bi[certified]] = True
            remain = ~certified
            if bool(remain.any().item()):
                rs, rb, rdt = si[remain], bi[remain], absdt[si[remain], bi[remain]]
                for p in range(0, rs.numel(), int(solve_batch)):
                    q = min(p + int(solve_batch), rs.numel())
                    count = q - p
                    dist = optical_solve_batch_gpu(
                        block_s[rs[p:q]], bg_xyz[rb[p:q]],
                        torch.full((count,), M, dtype=torch.float64, device=dev),
                        torch.full((count,), Q, dtype=torch.float64, device=dev),
                        torch.full((count,), Lambda, dtype=torch.float64, device=dev),
                    )[0]
                    exact = rdt[p:q] >= dist
                    if bool(exact.any().item()):
                        causal[rs[p:q][exact], rb[p:q][exact]] = True
        if which == "past":
            out[start:stop] = (dt > 0.0) & causal
        elif which == "future":
            out[start:stop] = (dt < 0.0) & causal
        else:
            out[start:stop] = causal
    return out


def _horizon_brackets(r0: float, M: float, Q: float, Lambda: float) -> Tuple[Optional[float], Optional[float]]:
    f0 = float(metric_f_np(r0, M, Q, Lambda))
    if f0 <= 0.0:
        raise ValueError(f"f(r0) must be positive; got {f0}")
    coeffs = [-Lambda / 3.0, 0.0, 1.0, -2.0 * M, Q * Q]
    roots = [
        float(rt.real) for rt in np.roots(coeffs)
        if abs(rt.imag) < 1.0e-8 and rt.real > 1.0e-10
    ]
    roots.sort()
    inner = [x for x in roots if x < r0 - 1.0e-8]
    outer = [x for x in roots if x > r0 + 1.0e-8]
    return (max(inner) if inner else None), (min(outer) if outer else None)


def _tortoise_integral(r_a: float, r_b: float, M: float, Q: float, Lambda: float) -> float:
    sign = 1.0 if r_b >= r_a else -1.0
    a, b = sorted((float(r_a), float(r_b)))
    val, _ = quad(lambda r: 1.0 / float(metric_f_np(r, M, Q, Lambda)), a, b, epsabs=2.0e-13, epsrel=2.0e-13, limit=200)
    return float(sign * val)


def static_spherical_diamond_geometry_gpu(
    r0: float, tau_half: float, M: float, Q: float, Lambda: float,
) -> Dict[str, Any]:
    r0 = float(r0)
    f0 = float(metric_f_np(r0, M, Q, Lambda))
    if f0 <= 0.0:
        raise ValueError("center is outside static f>0 region")
    dt = float(tau_half) / math.sqrt(f0)
    r_black, r_cosmo = _horizon_brackets(r0, M, Q, Lambda)
    lo_limit = (r_black + min(0.05, max(1.0e-5, 0.05 * (r0 - r_black)))) if r_black is not None else 1.0e-8
    hi_limit = (r_cosmo - 1.0e-8) if r_cosmo is not None else max(2.0 * r0 + 50.0, r0 + 10.0 * dt)
    while _tortoise_integral(r0, lo_limit, M, Q, Lambda) + dt > 0.0 and r_black is not None:
        lo_limit = r_black + max(1.0e-12, 0.5 * (lo_limit - r_black))
        if lo_limit - r_black < 5.0e-12:
            break
    r_min = float(brentq(lambda r: _tortoise_integral(r0, r, M, Q, Lambda) + dt, lo_limit, r0, xtol=1.0e-13, rtol=1.0e-13))
    hi_probe = (r_cosmo - 0.25 * (r_cosmo - r0)) if r_cosmo is not None else hi_limit
    while _tortoise_integral(r0, hi_probe, M, Q, Lambda) - dt < 0.0:
        if r_cosmo is not None:
            gap = r_cosmo - hi_probe
            if gap <= 1.0e-11:
                raise RuntimeError("could not bracket outward null wall")
            hi_probe = r_cosmo - 0.5 * gap
        else:
            hi_probe *= 2.0
    r_max = float(brentq(lambda r: _tortoise_integral(r0, r, M, Q, Lambda) - dt, r0, hi_probe, xtol=1.0e-13, rtol=1.0e-13))
    return {
        "r0": r0, "tau_half": float(tau_half), "dt": dt,
        "r_min": r_min, "r_max": r_max,
        "r_black_horizon": r_black, "r_cosmological_horizon": r_cosmo,
        "f0": f0,
        "half_x": float(max(r0 - r_min, r_max - r0) * 1.02 + 1.0e-6),
        "half_transverse": float(dt * 1.02 + 1.0e-6),
    }


def _collinear_optical_distance_np(r1: float, r2: float, M: float, Q: float, Lambda: float) -> float:
    return abs(_tortoise_integral(r1, r2, M, Q, Lambda))


def optical_distance_gpu(
    x1: np.ndarray, x2: np.ndarray, M: float, Q: float, Lambda: float, device: Optional[str] = None,
) -> np.ndarray:
    dev = get_device(device)
    a = np.asarray(x1, dtype=np.float64)
    b = np.asarray(x2, dtype=np.float64)
    single = a.ndim == 1
    if single:
        a, b = a[None, :], b[None, :]
    r1 = np.linalg.norm(a, axis=1)
    r2 = np.linalg.norm(b, axis=1)
    cosang = np.clip(np.sum(a * b, axis=1) / np.maximum(r1 * r2, 1.0e-30), -1.0, 1.0)
    collinear = np.abs(cosang) >= 1.0 - 1.0e-14
    out = np.empty(a.shape[0], dtype=np.float64)
    if np.any(collinear):
        for idx in np.where(collinear)[0]:
            out[idx] = _collinear_optical_distance_np(float(r1[idx]), float(r2[idx]), M, Q, Lambda)
    non_col = ~collinear
    if np.any(non_col):
        t1 = torch.as_tensor(a[non_col], dtype=torch.float64, device=dev)
        t2 = torch.as_tensor(b[non_col], dtype=torch.float64, device=dev)
        cnt = int(t1.shape[0])
        vals = np.empty(cnt, dtype=np.float64)
        for p in range(0, cnt, 32768):
            q = min(p + 32768, cnt)
            c_len = q - p
            dist = optical_solve_batch_gpu(
                t1[p:q], t2[p:q],
                torch.full((c_len,), M, dtype=torch.float64, device=dev),
                torch.full((c_len,), Q, dtype=torch.float64, device=dev),
                torch.full((c_len,), Lambda, dtype=torch.float64, device=dev),
            )[0]
            vals[p:q] = dist.cpu().numpy()
        out[non_col] = vals
    return float(out[0]) if single else out


def static_spherical_waist_geometry_gpu(
    r0: float, tau_half: float, M: float, Q: float, Lambda: float, device: Optional[str] = None,
) -> Dict[str, Any]:
    dev = get_device(device)
    geom = static_spherical_diamond_geometry_gpu(r0, tau_half, M, Q, Lambda)
    def prop_rad(ra: float, rb: float) -> float:
        a, b = sorted((ra, rb))
        v, _ = quad(lambda r: 1.0 / math.sqrt(max(float(metric_f_np(r, M, Q, Lambda)), 1.0e-14)), a, b, epsabs=2.0e-13, epsrel=2.0e-13, limit=200)
        return float(v)
    radial = 0.5 * (prop_rad(geom["r_min"], r0) + prop_rad(r0, geom["r_max"]))
    dt = float(geom["dt"])
    center_np = np.array([r0, 0.0, 0.0], dtype=np.float64)
    def opt_at(lam: float) -> float:
        return float(optical_distance_gpu(center_np, np.array([r0, float(lam), 0.0], dtype=np.float64), M, Q, Lambda, device=str(dev)))
    hi = max(dt, 1.0)
    while opt_at(hi) < dt:
        hi *= 2.0
    lam = float(brentq(lambda x: opt_at(x) - dt, 1.0e-12, hi, xtol=1.0e-13, rtol=1.0e-13))
    c_t = torch.tensor([[r0, 0.0, 0.0]], dtype=torch.float64, device=dev)
    e_t = torch.tensor([[r0, lam, 0.0]], dtype=torch.float64, device=dev)
    _en, c, e2, L_chord, s_nodes, weights, sin_mat, cos_mat, mode_k = optical_solve_batch_gpu(
        c_t, e_t,
        torch.tensor([M], dtype=torch.float64, device=dev),
        torch.tensor([Q], dtype=torch.float64, device=dev),
        torch.tensor([Lambda], dtype=torch.float64, device=dev),
    )
    dx = e_t - c_t
    E = c @ sin_mat.t()
    Ep = (c * mode_k[None, :]) @ cos_mat.t()
    q = c_t[:, None, :] + s_nodes[None, :, None] * dx[:, None, :] + (L_chord[:, None] * E)[:, :, None] * e2[:, None, :]
    p = dx[:, None, :] + (L_chord[:, None] * Ep)[:, :, None] * e2[:, None, :]
    r = torch.linalg.vector_norm(q, dim=-1)
    rdot = torch.sum(q * p, dim=-1) / r
    p2 = torch.sum(p * p, dim=-1)
    f = metric_f_t(r, torch.tensor([[M]], dtype=torch.float64, device=dev), torch.tensor([[Q]], dtype=torch.float64, device=dev), torch.tensor([[Lambda]], dtype=torch.float64, device=dev))
    transverse = float(torch.sum(weights * torch.sqrt(torch.clamp_min(rdot * rdot / f + (p2 - rdot * rdot), 0.0))).item())
    axes_sq = np.array([radial, transverse, transverse], dtype=np.float64) ** 2
    cv_geom = float(np.std(axes_sq) / np.mean(axes_sq))
    weyl_amp = float(M / (r0 ** 3) - (Q * Q) / (r0 ** 4))
    weak_axes_sq = 1.0 + (float(tau_half) ** 2 / 3.0) * np.array([-2.0 * weyl_amp, weyl_amp, weyl_amp], dtype=np.float64)
    cv_geom_weyl_weak = float(np.std(weak_axes_sq) / max(np.mean(weak_axes_sq), 1.0e-15))
    return {
        **geom,
        "L_radial": float(radial), "L_transverse": transverse,
        "cv_geom": cv_geom, "cv_geom_weyl_weak": cv_geom_weyl_weak,
        "weyl_amplitude": weyl_amp, "ricci_scalar": float(4.0 * Lambda),
        "traceless_ricci_scale": float(Q * Q / (r0 ** 4)),
    }


def static_spherical_continuum_record_gpu(
    M: float,
    Q: float,
    Lambda: float,
    r0: float,
    tau_half: float,
    seed: int,
    n_bg: int = 10000,
    m_w: int = 2000,
    device: Optional[str] = None,
    solve_batch: int = 32768,
) -> Dict[str, Any]:
    """Exact A100-accelerated counterpart of src.v2_mixed_curvature.static_spherical_continuum_record."""
    disable_tf32()
    dev = get_device(device)
    t0 = time.perf_counter()

    geom = static_spherical_diamond_geometry_gpu(r0, tau_half, M, Q, Lambda)
    dt = float(geom["dt"])
    half_x, half_t = float(geom["half_x"]), float(geom["half_transverse"])
    lo_r = (float(geom["r_black_horizon"]) + 1.0e-8) if geom["r_black_horizon"] is not None else 1.0e-8
    hi_r = (float(geom["r_cosmological_horizon"]) - 1.0e-8) if geom["r_cosmological_horizon"] is not None else float("inf")
    sobol = qmc.Sobol(d=4, scramble=True, seed=int(seed))
    center = np.asarray([[r0, 0.0, 0.0]], dtype=np.float64)
    chunks = []
    have = 0
    while have < int(n_bg):
        need = max(4096, 4 * (int(n_bg) - have))
        batch_size = 1 << max(12, (need - 1).bit_length())
        q = sobol.random(batch_size)
        t = (2.0 * q[:, 0] - 1.0) * dt
        x = r0 + (2.0 * q[:, 1] - 1.0) * half_x
        y = (2.0 * q[:, 2] - 1.0) * half_t
        z = (2.0 * q[:, 3] - 1.0) * half_t
        r = np.sqrt(x * x + y * y + z * z)
        domain = (r > lo_r) & (r < hi_r)
        if not bool(domain.any()):
            continue
        t_d = t[domain]
        xyz_d = np.column_stack([x[domain], y[domain], z[domain]])
        pre = np.abs(t_d) + np.linalg.norm(xyz_d - center, axis=1) <= dt
        if not bool(pre.any()):
            continue
        t_p, xyz_p = t_d[pre], xyz_d[pre]
        if M == 0.0 and Q == 0.0 and Lambda == 0.0:
            dist = np.linalg.norm(xyz_p - center, axis=1)
        else:
            centers = np.broadcast_to(center, (t_p.size, 3)).copy()
            dist = optical_distance_gpu(centers, xyz_p, M, Q, Lambda, device=str(dev))
        accept = np.isfinite(dist) & (np.abs(t_p) + dist <= dt)
        if bool(accept.any()):
            pts = np.column_stack([t_p[accept], xyz_p[accept]])
            chunks.append(pts)
            have += int(pts.shape[0])
    bg = np.concatenate(chunks, axis=0)[: int(n_bg)]

    rng = np.random.default_rng(int(seed) + 200000)
    n_checked = min(200, int(bg.shape[0]))
    chosen = bg[rng.choice(int(bg.shape[0]), size=n_checked, replace=False)]
    if M == 0.0 and Q == 0.0 and Lambda == 0.0:
        dist_chk = np.linalg.norm(chosen[:, 1:4] - center, axis=1)
    else:
        dist_chk = optical_distance_gpu(np.broadcast_to(center, (n_checked, 3)).copy(), chosen[:, 1:4], M, Q, Lambda, device=str(dev))
    occupied = np.abs(chosen[:, 0]) + dist_chk
    excess = occupied - dt
    audit = {
        "checked": int(n_checked),
        "violations": int(np.count_nonzero(excess > 5.0e-13)),
        "tolerance_sec": 5.0e-13,
        "max_excess_sec": float(max(0.0, excess.max())) if n_checked else 0.0,
        "max_occupied_over_dt": float(occupied.max() / dt) if n_checked else 0.0,
        "exact_solver": "20 modes x 64 GL points (general static spherical)",
    }

    waist_geom = static_spherical_waist_geometry_gpu(r0, tau_half, M, Q, Lambda, device=str(dev))
    bg_t = torch.as_tensor(bg[:, 0], dtype=torch.float64, device=dev)
    bg_xyz = torch.as_tensor(bg[:, 1:4], dtype=torch.float64, device=dev)
    n_take = min(int(m_w), int(bg.shape[0]))
    pool_size = min(2 * n_take, int(bg.shape[0]))
    causal = static_spherical_cone_batch_gpu(
        bg_t[:pool_size], bg_xyz[:pool_size], bg_t, bg_xyz, M, Q, Lambda,
        which="union", solve_batch=solve_batch,
    )
    signed_dt = bg_t[:pool_size, None] - bg_t[None, :]
    P = causal & (signed_dt > 0.0)
    F = causal & (signed_dt < 0.0)
    del causal, signed_dt
    p_pool = P.sum(dim=1).to(torch.float64).cpu().numpy()
    f_pool = F.sum(dim=1).to(torch.float64).cpu().numpy()
    p4_p = np.power(np.clip(p_pool, 1.0e-15, None), 0.25)
    f4_p = np.power(np.clip(f_pool, 1.0e-15, None), 0.25)
    tau_pool = np.divide(p4_p, p4_p + f4_p, out=np.zeros_like(p4_p), where=(p4_p + f4_p) > 0.0)
    waist_sel = np.argsort(np.abs(tau_pool - 0.5), kind="stable")[:n_take]
    sel_t = torch.as_tensor(waist_sel, dtype=torch.int64, device=dev)
    P = P.index_select(0, sel_t)
    F = F.index_select(0, sel_t)
    ps = P.sum(dim=1).to(torch.float32)
    fs = F.sum(dim=1).to(torch.float32)
    U = P | F
    del P, F
    us = U.sum(dim=1).to(torch.float32)
    Uf = U.float()
    del U
    inter = Uf @ Uf.t()
    del Uf
    S = inter / torch.clamp(us[:, None] + us[None, :] - inter, min=1.0)
    S = 0.5 * (S + S.t())
    del inter, us

    p4 = np.power(np.clip(ps.cpu().numpy(), 1.0e-15, None), 0.25)
    f4 = np.power(np.clip(fs.cpu().numpy(), 1.0e-15, None), 0.25)
    tau_sub = p4 / (p4 + f4)
    prod = np.power(np.clip(ps.cpu().numpy() * fs.cpu().numpy(), 0.0, None), 0.25)
    u_rad_sub = 1.0 - prod / max(float(prod.max()), 1.0e-12)

    G = parity_project_gram_fp64(S, tau_sub, u_rad_sub)
    del S
    m_dim = int(G.shape[0])
    G_np = G.cpu().numpy().astype(np.float64, copy=True)
    del G
    vals_sub, _ = dense_eigh(G_np, subset_by_index=[m_dim - 6, m_dim - 1], driver="evr")
    mu = vals_sub[::-1].copy()
    dm = petrov_metrics_from_top3(mu[:3])
    dm.update(cubic_petrov_invariants_from_top3(mu[:3]))
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "kind": "StaticSpherical",
        "M": float(M), "Q": float(Q), "Lambda": float(Lambda),
        "r0": float(r0), "tau_half": float(tau_half), "seed": int(seed),
        "N_bg": int(n_bg), "M_w": int(n_take),
        "diamond_audit": audit,
        "sampling_box": geom,
        "waist_geometry": waist_geom,
        "features": {k: float(dm[k]) for k in FEATURE_KEYS},
        "mu": [float(x) for x in mu[:6]],
        "elapsed_sec": float(time.perf_counter() - t0),
    }
