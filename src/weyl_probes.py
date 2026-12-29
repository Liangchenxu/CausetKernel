"""Coordinate-free Weyl spectral probes with CUDA FP32 heavy kernels.

All public extractors receive only the boolean causal matrix ``D``.  The
``O(n^2)`` / ``O(n^3)`` reductions (Link ``D @ D``, light-cone overlaps and
the spectral decompositions of ``A_C`` and ``A_L``) run in CUDA FP32 with TF32
disabled.  Only the small waist/slice matrices are promoted to FP64 for the
final double-centred ``eigh``.  Coordinates never enter this module.

The five dipole observables per kernel are unchanged from Exp 04/05::

    split13    = (mu_1 - mu_3) / (mu_1 + mu_2 + mu_3 + 1e-12)
    split13_m2 = (mu_1 - mu_3) / (|mu_2| + 1e-12)
    ratio13    = mu_1 / (|mu_3| + 1e-12)
    dipole_cv  = std([mu_1, mu_2, mu_3]) / (mean([mu_1, mu_2, mu_3]) + 1e-12)
    gap34      = mu_3 / (|mu_4| + 1e-12)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.sparse.linalg import eigsh

from src.diamond_probes import _longest_chain_lengths

__all__ = [
    "WEYL_KERNELS",
    "WEYL_FEATURE_SUFFIXES",
    "ADVANCED_WEYL_KERNELS",
    "ADVANCED_WEYL_PREFIX",
    "extract_exp05_weyl_features",
    "extract_weyl_spec_features",
    "extract_advanced_weyl_features",
    "extract_exp06_deep_weyl_features",
    "extract_exp07_petrov_features",
    "extract_exp08_multiscale_petrov",
    "parity_project_gram",
    "extract_exp09_ablation_suite",
    "extract_v7_jac_parity_fast",
    "cubic_petrov_invariants",
    "legacy_extract_exp05_cpu_fp64",
]

DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEYL_KERNELS = ("jac", "sjC", "sjL")
WEYL_FEATURE_SUFFIXES = ("split13", "split13_m2", "ratio13", "dipole_cv", "gap34")
ADVANCED_WEYL_KERNELS = (
    "pf_geom",
    "sjL_ir20",
    "sjL_ir40",
    "multislice_pf",
    "multislice_ir20",
)
ADVANCED_WEYL_PREFIX = {
    "pf_geom": "weyl_pf_geom",
    "sjL_ir20": "weyl_sjL_ir20",
    "sjL_ir40": "weyl_sjL_ir40",
    "multislice_pf": "weyl_multislice_pf",
    "multislice_ir20": "weyl_multislice_ir20",
}
_BASE_PREFIX = {"jac": "weyl_jac", "sjC": "weyl_sjC", "sjL": "weyl_sjL"}


def _finite(x: float) -> float:
    return float(x) if np.isfinite(x) else 0.0


def _validate_D(D) -> np.ndarray:
    Dn = np.asarray(D, dtype=bool)
    if Dn.ndim != 2 or Dn.shape[0] != Dn.shape[1]:
        raise ValueError("D must be a square causal matrix")
    if Dn.shape[0] < 20:
        raise ValueError("diamond must contain at least 20 nodes")
    return Dn


def _dipole_observables(vals: np.ndarray) -> Dict[str, float]:
    mu1, mu2, mu3, mu4 = (float(x) for x in vals[:4])
    top3 = np.array([mu1, mu2, mu3], dtype=np.float64)
    return {
        "split13": _finite((mu1 - mu3) / (mu1 + mu2 + mu3 + 1e-12)),
        "split13_m2": _finite((mu1 - mu3) / (abs(mu2) + 1e-12)),
        "ratio13": _finite(mu1 / (abs(mu3) + 1e-12)),
        "dipole_cv": _finite(float(np.std(top3)) / (float(np.mean(top3)) + 1e-12)),
        "gap34": _finite(mu3 / (abs(mu4) + 1e-12)),
    }


def _store_features(features: Dict[str, float], prefix: str, obs: Dict[str, float]) -> None:
    for suffix in WEYL_FEATURE_SUFFIXES:
        features[f"{prefix}_{suffix}"] = float(obs[suffix])


def _geometry(
    Dn: np.ndarray, waist_frac: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    h_past, h_fut = _longest_chain_lengths(Dn)
    tau = h_past / (h_past + h_fut).astype(np.float64)
    n = int(Dn.shape[0])
    m = max(3, int(round(waist_frac * n)))
    waist_idx = np.sort(
        np.argsort(np.abs(tau - 0.5), kind="stable")[:m]
    ).astype(np.int64)
    order = np.argsort(tau, kind="stable")
    cuts = [int(round(f * n)) for f in (0.20, 0.40, 0.60, 0.80)]
    slices = [
        np.sort(order[cuts[k]:cuts[k + 1]]).astype(np.int64) for k in range(3)
    ]
    if any(s.size < 4 for s in slices) or waist_idx.size < 4:
        raise ValueError("diamond is too small for four dipole modes")
    return tau, waist_idx, np.asarray(cuts, dtype=np.int64), slices


def _row_jaccard(B: torch.Tensor) -> torch.Tensor:
    inter = B @ B.t()
    size = B.sum(dim=1, keepdim=True)
    union = size + size.t() - inter
    return inter / torch.clamp(union, min=1.0)


def _lightcone_kernels(
    Db: torch.Tensor, idx: np.ndarray
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CUDA FP32 union-Jaccard and past/future geometric-Jaccard kernels."""
    dev = Db.device
    idx_t = torch.as_tensor(np.asarray(idx, dtype=np.int64), device=dev)
    rows = torch.arange(idx_t.numel(), device=dev)
    Bp = Db[:, idx_t].t().to(torch.float32).contiguous()
    Bf = Db[idx_t, :].to(torch.float32).contiguous()
    Bp[rows, idx_t] = 1.0
    Bf[rows, idx_t] = 1.0
    Jp = _row_jaccard(Bp)
    Jf = _row_jaccard(Bf)
    B_union = (Bp + Bf).clamp(max=1.0)
    S_jac = _row_jaccard(B_union)
    S_pf = torch.sqrt(torch.clamp(Jp * Jf, min=0.0))
    S_pf = 0.5 * (S_pf + S_pf.t())
    del Bp, Bf, B_union, Jp, Jf
    return S_jac, S_pf


def _ir_rank(n_singular: int, keep_frac: float) -> int:
    return min(
        int(n_singular),
        max(12, 2 * int(math.floor(float(keep_frac) * n_singular / 2.0))),
    )


def _spectral_modes(
    A: torch.Tensor, use_eigh_gram: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return descending singular values and right singular vectors on CUDA."""
    if use_eigh_gram:
        gram = A.t() @ A
        eigvals, V = torch.linalg.eigh(gram)
        s = torch.sqrt(torch.clamp_min(eigvals, 0.0)).flip(0)
        V = V.flip(1)
        del gram, eigvals
        return s, V
    _u, s, vh = torch.linalg.svd(A, full_matrices=False)
    del _u
    return s, vh.t()


def _spectral_submatrix(
    V: torch.Tensor,
    s: torch.Tensor,
    idx: np.ndarray,
    rank: Optional[int] = None,
    scale: float = 1.0,
) -> torch.Tensor:
    """Build ``scale * V_idx diag(s) V_idx.T`` without a full n-by-n kernel."""
    k = min(int(s.numel()), int(rank)) if rank is not None else int(s.numel())
    idx_t = torch.as_tensor(np.asarray(idx, dtype=np.int64), device=V.device)
    Vs = V[idx_t, :k].to(torch.float32)
    S = (Vs * s[:k].to(torch.float32)) @ Vs.t()
    S = 0.5 * (S + S.t())
    if scale != 1.0:
        S = S * float(scale)
    return S


def _double_centered_top_eigs_batch(
    matrices: Sequence[torch.Tensor], k: int = 6,
    dtype: torch.dtype = torch.float64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Double-centre a batch; default/small-matrix path is FP64."""
    S = torch.stack([M.to(dtype) for M in matrices], dim=0)
    row_mean = S.mean(dim=-1, keepdim=True)
    col_mean = S.mean(dim=-2, keepdim=True)
    grand_mean = S.mean(dim=(-2, -1), keepdim=True)
    St = S - row_mean - col_mean + grand_mean
    St = 0.5 * (St + St.transpose(-1, -2))
    vals, vecs = torch.linalg.eigh(St)
    k_eff = min(int(k), int(St.shape[-1]))
    vals = vals[:, -k_eff:].flip(1)
    vecs = vecs[:, :, -k_eff:].flip(2)
    return vals.cpu().numpy(), vecs.cpu().numpy()


def _consume_measurements(
    vals: np.ndarray, vecs: np.ndarray
) -> Tuple[List[Dict[str, float]], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    obs: List[Dict[str, float]] = []
    vectors: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(vals.shape[0]):
        obs.append(_dipole_observables(vals[i]))
        vectors.append(
            (vecs[i, :, 0].copy(), vecs[i, :, 1].copy(), vecs[i, :, 2].copy())
        )
    return obs, vectors


def extract_weyl_spec_features(
    D,
    waist_frac: float = 0.30,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Exp 04 F5 features (``jac``, ``sjC``, ``sjL``), optimized on CUDA."""
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Dn = _validate_D(D)
    n = int(Dn.shape[0])
    _tau, waist_idx, _cuts, _slices = _geometry(Dn, waist_frac)
    with torch.no_grad():
        Db = torch.as_tensor(Dn, device=dev, dtype=torch.bool)
        Df = Db.to(torch.float32)
        Md = Df @ Df
        Lf = (Db & (Md == 0)).to(torch.float32)
        AC = Df - Df.t()
        AL = Lf - Lf.t()
        use_eigh = n >= 1500
        S_jac, _ = _lightcone_kernels(Db, waist_idx)
        sC, VC = _spectral_modes(AC, use_eigh)
        S_sjC = _spectral_submatrix(VC, sC, waist_idx, scale=0.5)
        del AC, VC, sC
        sL, VL = _spectral_modes(AL, use_eigh)
        S_sjL = _spectral_submatrix(VL, sL, waist_idx, scale=0.5)
        vals, vecs = _double_centered_top_eigs_batch([S_jac, S_sjC, S_sjL])
        del Db, Df, Md, Lf, AL, VL, sL, S_jac, S_sjC, S_sjL
    obs, vectors = _consume_measurements(vals, vecs)
    features: Dict[str, float] = {}
    eigvecs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for tag, ob, vec in zip(WEYL_KERNELS, obs, vectors):
        _store_features(features, _BASE_PREFIX[tag], ob)
        eigvecs[tag] = vec
    if n >= 1500 and dev.type == "cuda":
        torch.cuda.empty_cache()
    return {"features": features, "waist_idx": waist_idx, "eigvecs": eigvecs}


def extract_exp05_weyl_features(
    D,
    waist_frac: float = 0.30,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """All eight Exp 05 Weyl kernels with one shared ``A_L`` decomposition."""
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Dn = _validate_D(D)
    n = int(Dn.shape[0])
    tau, waist_idx, _cuts, slices = _geometry(Dn, waist_frac)
    mid_idx = slices[1]

    with torch.no_grad():
        Db = torch.as_tensor(Dn, device=dev, dtype=torch.bool)
        Df = Db.to(torch.float32)
        Md = Df @ Df
        Lf = (Db & (Md == 0)).to(torch.float32)
        AC = Df - Df.t()
        AL = Lf - Lf.t()
        del Md, Lf

        S_jac, S_pf = _lightcone_kernels(Db, waist_idx)
        use_eigh = n >= 1500
        sC, VC = _spectral_modes(AC, use_eigh)
        S_sjC = _spectral_submatrix(VC, sC, waist_idx, scale=0.5)
        del AC, VC, sC

        k20 = _ir_rank(n, 0.20)
        k40 = _ir_rank(n, 0.40)
        sL, VL = _spectral_modes(AL, use_eigh)
        S_sjL = _spectral_submatrix(VL, sL, waist_idx, scale=0.5)
        S_ir20 = _spectral_submatrix(VL, sL, waist_idx, rank=k20)
        S_ir40 = _spectral_submatrix(VL, sL, waist_idx, rank=k40)

        slice_pf: List[torch.Tensor] = []
        slice_ir: List[torch.Tensor] = []
        for idx in slices:
            _slice_jac, slice_geom = _lightcone_kernels(Db, idx)
            slice_pf.append(slice_geom)
            slice_ir.append(_spectral_submatrix(VL, sL, idx, rank=k20))

        waist_mats = [S_jac, S_pf, S_sjC, S_sjL, S_ir20, S_ir40]
        vals_w, vecs_w = _double_centered_top_eigs_batch(waist_mats)
        slice_mats = slice_pf + slice_ir
        vals_s, vecs_s = _double_centered_top_eigs_batch(slice_mats)
        del (
            Db, Df, AL, VL, sL, S_jac, S_pf, S_sjC, S_sjL, S_ir20, S_ir40,
            slice_pf, slice_ir,
        )

    obs_w, vec_w = _consume_measurements(vals_w, vecs_w)
    obs_s, vec_s = _consume_measurements(vals_s, vecs_s)
    waist_tags = ("jac", "pf_geom", "sjC", "sjL", "sjL_ir20", "sjL_ir40")
    prefix = {**_BASE_PREFIX, **ADVANCED_WEYL_PREFIX}
    features: Dict[str, float] = {}
    eigvecs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    support_idx: Dict[str, np.ndarray] = {}
    for tag, ob, vec in zip(waist_tags, obs_w, vec_w):
        _store_features(features, prefix[tag], ob)
        eigvecs[tag] = vec
        support_idx[tag] = waist_idx

    for tag, offset in (("multislice_pf", 0), ("multislice_ir20", 3)):
        obs3 = obs_s[offset:offset + 3]
        avg = {
            suffix: float(np.mean([ob[suffix] for ob in obs3]))
            for suffix in WEYL_FEATURE_SUFFIXES
        }
        _store_features(features, prefix[tag], avg)
        eigvecs[tag] = vec_s[offset + 1]
        support_idx[tag] = mid_idx

    if n >= 1500 and dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "features": features,
        "waist_idx": waist_idx,
        "eigvecs": eigvecs,
        "support_idx": support_idx,
        "tau": tau,
        "slices": slices,
    }


def extract_advanced_weyl_features(
    D,
    waist_frac: float = 0.30,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Exp 05 advanced features; exposed as a filtered view of the unified pass."""
    out = extract_exp05_weyl_features(D, waist_frac=waist_frac, device=device)
    keep = set(ADVANCED_WEYL_KERNELS)
    prefixes = tuple(ADVANCED_WEYL_PREFIX[k] + "_" for k in ADVANCED_WEYL_KERNELS)
    return {
        "features": {
            key: value for key, value in out["features"].items()
            if key.startswith(prefixes)
        },
        "waist_idx": out["waist_idx"],
        "eigvecs": {k: v for k, v in out["eigvecs"].items() if k in keep},
        "support_idx": {k: v for k, v in out["support_idx"].items() if k in keep},
    }


def _legacy_measure(S: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    m = int(S.shape[0])
    H = np.eye(m, dtype=np.float64) - np.ones((m, m), dtype=np.float64) / m
    St = H @ S.astype(np.float64) @ H
    St = 0.5 * (St + St.T)
    vals, vecs = np.linalg.eigh(St)
    order = np.argsort(-vals)
    vals = vals[order]
    vecs = vecs[:, order]
    return _dipole_observables(vals), vecs[:, :3]


def _legacy_jaccard(Df: np.ndarray, idx: np.ndarray) -> np.ndarray:
    rows = np.arange(idx.size)
    B = (Df[:, idx].T > 0.5) | (Df[idx, :] > 0.5)
    B[rows, idx] = True
    B = B.astype(np.float64)
    inter = B @ B.T
    size = B.sum(axis=1, keepdims=True)
    return inter / np.maximum(size + size.T - inter, 1.0)


def _legacy_pf(Df: np.ndarray, idx: np.ndarray) -> np.ndarray:
    rows = np.arange(idx.size)
    Bp = (Df[:, idx].T > 0.5).astype(np.float64)
    Bf = (Df[idx, :] > 0.5).astype(np.float64)
    Bp[rows, idx] = 1.0
    Bf[rows, idx] = 1.0
    ip = Bp @ Bp.T
    i_f = Bf @ Bf.T
    sp = Bp.sum(axis=1, keepdims=True)
    sf = Bf.sum(axis=1, keepdims=True)
    Jp = ip / np.maximum(sp + sp.T - ip, 1.0)
    Jf = i_f / np.maximum(sf + sf.T - i_f, 1.0)
    S = np.sqrt(np.maximum(Jp * Jf, 0.0))
    return 0.5 * (S + S.T)


def legacy_extract_exp05_cpu_fp64(
    D, waist_frac: float = 0.30
) -> Dict[str, float]:
    """Unoptimized CPU FP64 reference used only by the Exp 05 precision gate."""
    Dn = _validate_D(D)
    Df = Dn.astype(np.float64)
    n = int(Dn.shape[0])
    _tau, waist_idx, _cuts, slices = _geometry(Dn, waist_frac)
    Md = np.rint(Df @ Df)
    Lb = Dn & (Md == 0)
    AC = Df - Df.T
    AL = Lb.astype(np.float64) - Lb.astype(np.float64).T
    _u, sC, vhC = np.linalg.svd(AC, full_matrices=False)
    VC = vhC.T
    AC_re = 0.5 * ((VC * sC) @ VC.T)
    AC_re = 0.5 * (AC_re + AC_re.T)
    _u, sL, vhL = np.linalg.svd(AL, full_matrices=False)
    VL = vhL.T

    def sub(idx: np.ndarray, rank: Optional[int], scale: float = 1.0) -> np.ndarray:
        k = int(sL.size) if rank is None else min(int(rank), int(sL.size))
        Vs = VL[idx, :k]
        M = (Vs * sL[:k]) @ Vs.T
        return float(scale) * 0.5 * (M + M.T)

    mats: Dict[str, np.ndarray] = {
        "jac": _legacy_jaccard(Df, waist_idx),
        "sjC": AC_re[np.ix_(waist_idx, waist_idx)],
        "sjL": sub(waist_idx, None, 0.5),
        "pf_geom": _legacy_pf(Df, waist_idx),
        "sjL_ir20": sub(waist_idx, _ir_rank(n, 0.20)),
        "sjL_ir40": sub(waist_idx, _ir_rank(n, 0.40)),
    }
    prefix = {**_BASE_PREFIX, **ADVANCED_WEYL_PREFIX}
    features: Dict[str, float] = {}
    for tag, M in mats.items():
        ob, _v = _legacy_measure(M)
        _store_features(features, prefix[tag], ob)

    ml_pf = [_legacy_measure(_legacy_pf(Df, idx))[0] for idx in slices]
    ml_ir = [
        _legacy_measure(sub(idx, _ir_rank(n, 0.20)))[0] for idx in slices
    ]
    for tag, obs3 in (("multislice_pf", ml_pf), ("multislice_ir20", ml_ir)):
        avg = {
            suffix: float(np.mean([ob[suffix] for ob in obs3]))
            for suffix in WEYL_FEATURE_SUFFIXES
        }
        _store_features(features, prefix[tag], avg)
    return features


_EXP06_SLICE_TAGS = ("jac", "pf_geom", "sj_ir24", "sj_ir48")


def _deterministic_svd_lowrank(
    A: torch.Tensor, q: int, niter: int = 4
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = A.device
    devices = [dev.index or torch.cuda.current_device()] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(202606)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(202606)
        u, s, v = torch.svd_lowrank(A, q=min(int(q), int(A.shape[0])), niter=niter)
    order = torch.argsort(s, descending=True)
    return u[:, order], s[order], v[:, order]


def _canonical_causal_order(Dn: np.ndarray, h_past: np.ndarray, h_fut: np.ndarray) -> np.ndarray:
    """Label-independent WL colour refinement for an exact canonical order."""
    n = int(Dn.shape[0])
    past_n = Dn.sum(axis=0, dtype=np.int64)
    future_n = Dn.sum(axis=1, dtype=np.int64)
    base = np.column_stack([h_past, h_fut, past_n, future_n])
    _u, color = np.unique(base, axis=0, return_inverse=True)
    Df = Dn.astype(np.float64)
    for _ in range(6):
        c = color.astype(np.float64)
        feat = np.column_stack([c, c * c, c * c * c])
        sig = np.rint(
            np.column_stack([color, Df.T @ feat, Df @ feat])
        ).astype(np.int64)
        _u, new_color = np.unique(sig, axis=0, return_inverse=True)
        if np.array_equal(new_color, color):
            break
        color = new_color
    return np.argsort(color, kind="stable").astype(np.int64)


def _exp06_geometry(
    Dn: np.ndarray, waist_frac: float = 0.50,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], np.ndarray, np.ndarray
]:
    """Permutation-invariant proper-time slices and a 50% wide waist."""
    n = int(Dn.shape[0])
    past_n = Dn.sum(axis=0, dtype=np.int64)
    future_n = Dn.sum(axis=1, dtype=np.int64)
    topo = np.argsort(past_n, kind="stable")
    Dtopo = Dn[np.ix_(topo, topo)]
    if np.any(np.tril(Dtopo, k=-1)):
        raise ValueError("D must be a strict transitive DAG with increasing past counts")
    hp_t, hf_t = _longest_chain_lengths(Dtopo)
    h_past = np.empty(n, dtype=np.int64)
    h_fut = np.empty(n, dtype=np.int64)
    h_past[topo] = hp_t
    h_fut[topo] = hf_t
    tau = h_past / (h_past + h_fut).astype(np.float64)

    canon = _canonical_causal_order(Dn, h_past, h_fut)
    tau_c = tau[canon]
    tau_order = np.argsort(tau_c, kind="stable")
    start = int(round(0.15 * n))
    stop = int(round(0.85 * n))
    cuts = np.rint(np.linspace(start, stop, 6)).astype(np.int64)
    slices = [
        tau_order[cuts[i]:cuts[i + 1]].astype(np.int64, copy=True) for i in range(5)
    ]
    m = max(4, int(round(float(waist_frac) * n)))
    waist_order = np.argsort(np.abs(tau_c - 0.5), kind="stable")
    wide_idx = waist_order[:m].astype(np.int64, copy=True)
    if any(s.size < 4 for s in slices) or wide_idx.size < 4:
        raise ValueError("diamond is too small for the Exp 06 deep probes")
    return tau_c, h_past[canon], h_fut[canon], slices, wide_idx, canon


def _quad_skew(vals: np.ndarray) -> Tuple[float, float]:
    mu = np.asarray(vals[:3], dtype=np.float64)
    mu_bar = float(mu.mean())
    quad_var = _finite(
        float(np.sum((mu - mu_bar) ** 2) / (3.0 * mu_bar * mu_bar))
    )
    skew123 = _finite(
        (float(mu[0]) - 2.0 * float(mu[1]) + float(mu[2])) / (mu_bar + 1e-12)
    )
    return quad_var, skew123


def extract_exp06_deep_weyl_features(
    D,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Exp 06 deep coordinate-free Weyl families ``W_full_aniso_quad`` and
    ``W_causal_shear``.

    Heavy Link, light-cone and spectral work is CUDA FP32.  Slice eigenvalues
    use FP64 up to dimension 512 and FP32 above that to keep ``n=6000`` within
    the 8 GB budget; the 50% wide-waist inertia Gram follows the same rule.
    The input is only the boolean causal matrix ``D``.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Dn = _validate_D(D)
    n = int(Dn.shape[0])
    _tau, _hp, _hf, slices, wide_idx, canon = _exp06_geometry(Dn)
    Dn = Dn[np.ix_(canon, canon)]
    features: Dict[str, float] = {}
    eigvecs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    support_idx: Dict[str, np.ndarray] = {}

    with torch.no_grad():
        Db = torch.as_tensor(Dn, device=dev, dtype=torch.bool)
        Df = Db.to(torch.float32)
        Md = Df @ Df
        Lf = (Db & (Md == 0)).to(torch.float32)
        AL = Lf - Lf.t()
        del Df, Md, Lf

        _u, s_lr, V_lr = _deterministic_svd_lowrank(AL, 48, niter=4)
        del _u, AL

        slice_vals: Dict[str, List[np.ndarray]] = {
            tag: [] for tag in _EXP06_SLICE_TAGS
        }
        for si, idx in enumerate(slices):
            S_jac, S_pf = _lightcone_kernels(Db, idx)
            mats = [
                S_jac,
                S_pf,
                _spectral_submatrix(V_lr, s_lr, idx, rank=24),
                _spectral_submatrix(V_lr, s_lr, idx, rank=48),
            ]
            dtype = torch.float64 if idx.size <= 512 else torch.float32
            vals, vecs = _double_centered_top_eigs_batch(mats, dtype=dtype)
            for ti, tag in enumerate(_EXP06_SLICE_TAGS):
                slice_vals[tag].append(vals[ti])
                if si == 2:
                    eigvecs[f"slice_{tag}"] = (
                        vecs[ti, :, 0].copy(),
                        vecs[ti, :, 1].copy(),
                        vecs[ti, :, 2].copy(),
                    )
                    support_idx[f"slice_{tag}"] = canon[idx]
            del S_jac, S_pf, mats, vals, vecs

        S_w_jac, S_w_pf = _lightcone_kernels(Db, wide_idx)
        wide_mats = [
            S_w_jac,
            S_w_pf,
            _spectral_submatrix(V_lr, s_lr, wide_idx, rank=24),
            _spectral_submatrix(V_lr, s_lr, wide_idx, rank=48),
        ]
        wide_dtype = torch.float64 if wide_idx.size <= 512 else torch.float32
        wide_vals, wide_vecs = _double_centered_top_eigs_batch(
            wide_mats, dtype=wide_dtype
        )
        for ti, tag in enumerate(_EXP06_SLICE_TAGS):
            eigvecs[f"wide_{tag}"] = (
                wide_vecs[ti, :, 0].copy(),
                wide_vecs[ti, :, 1].copy(),
                wide_vecs[ti, :, 2].copy(),
            )
            support_idx[f"wide_{tag}"] = canon[wide_idx]
        del S_w_jac, S_w_pf, wide_mats, wide_vecs, V_lr, s_lr

        slice_quads: List[float] = []
        slice_spec_vars: List[float] = []
        wide_quads: List[float] = []
        wide_skews: List[float] = []
        for ti, tag in enumerate(_EXP06_SLICE_TAGS):
            arr = np.stack(slice_vals[tag], axis=0)
            per_quad = np.array([_quad_skew(row)[0] for row in arr])
            per_skew = np.array([_quad_skew(row)[1] for row in arr])
            aligned = arr.mean(axis=0)
            aligned_quad, aligned_skew = _quad_skew(aligned)
            eig_mean = arr[:, :3].mean(axis=0)
            spec_var = float(
                np.mean(
                    np.var(arr[:, :3], axis=0, ddof=1)
                    / (eig_mean * eig_mean + 1e-12)
                )
            )
            prefix = f"W_full_aniso_quad_{tag}"
            features[f"{prefix}_slice_quad_mean"] = float(per_quad.mean())
            features[f"{prefix}_slice_quad_std"] = float(per_quad.std(ddof=0))
            features[f"{prefix}_slice_skew_mean"] = float(per_skew.mean())
            features[f"{prefix}_slice_spec_var_unbiased"] = spec_var
            features[f"{prefix}_agg_quad"] = float(aligned_quad)
            features[f"{prefix}_agg_skew"] = float(aligned_skew)

            w_quad, w_skew = _quad_skew(wide_vals[ti])
            w_obs = _dipole_observables(wide_vals[ti])
            features[f"{prefix}_wide_quad"] = float(w_quad)
            features[f"{prefix}_wide_skew"] = float(w_skew)
            features[f"{prefix}_wide_split13"] = float(w_obs["split13"])
            features[f"{prefix}_wide_dipole_cv"] = float(w_obs["dipole_cv"])
            slice_quads.append(float(per_quad.mean()))
            slice_spec_vars.append(spec_var)
            wide_quads.append(float(w_quad))
            wide_skews.append(float(w_skew))

        features["W_full_aniso_quad"] = float(np.mean(wide_quads))
        features["W_full_aniso_quad_unbiased_spec_var"] = float(
            np.mean(slice_spec_vars)
        )
        features["W_full_aniso_quad_slice_quad"] = float(np.mean(slice_quads))
        features["W_full_aniso_quad_wide_skew"] = float(np.mean(wide_skews))

        # W_causal_shear: common past/future intersections and spatial inertia.
        idx_t = torch.as_tensor(wide_idx, dtype=torch.int64, device=dev)
        rows = torch.arange(idx_t.numel(), device=dev)
        Bp = Db[:, idx_t].t().to(torch.float32).contiguous()
        Bf = Db[idx_t, :].to(torch.float32).contiguous()
        Bp[rows, idx_t] = 1.0
        Bf[rows, idx_t] = 1.0
        Cp = Bp @ Bp.t()
        Cf = Bf @ Bf.t()
        sizes_p = Bp.sum(dim=1, keepdim=True)
        sizes_f = Bf.sum(dim=1, keepdim=True)
        S_p = Cp / torch.clamp(sizes_p + sizes_p.t() - Cp, min=1.0)
        S_f = Cf / torch.clamp(sizes_f + sizes_f.t() - Cf, min=1.0)
        S_lc = 0.5 * (S_p + S_f)
        S_lc = 0.5 * (S_lc + S_lc.t())
        asym = (Cf - Cp) / torch.clamp(Cf + Cp, min=1.0)
        asym = 0.5 * (asym + asym.t())

        asym_fro = torch.sqrt(torch.mean(asym * asym))
        asym_fourth = torch.mean(asym**4)
        _au, asym_sv, _av = _deterministic_svd_lowrank(asym, 6, niter=2)
        del _au, _av
        if asym_sv.numel() < 3:
            top_sv = torch.cat([asym_sv, torch.zeros(3 - asym_sv.numel(), device=dev)])
        else:
            top_sv = asym_sv[:3]

        dist2 = (1.0 - S_lc).clamp(min=0.0) ** 2
        rm = dist2.mean(dim=1, keepdim=True)
        cm = dist2.mean(dim=0, keepdim=True)
        gm = dist2.mean()
        gram = -0.5 * (dist2 - rm - cm + gm)
        gram = 0.5 * (gram + gram.t())
        gram_dtype = torch.float64 if wide_idx.size <= 512 else torch.float32
        evals, evecs = torch.linalg.eigh(gram.to(gram_dtype))
        top_evals = evals[-3:].flip(0)
        top_vecs = evecs[:, -3:].flip(1)
        inert = torch.clamp_min(top_evals, 0.0).to(torch.float64)
        s123 = inert.sum()
        inertia_split = float((inert[0] - inert[2]) / (s123 + 1e-12))
        inertia_ratio = float(inert[0] / (inert[2].abs() + 1e-12))
        inertia_cv = float(
            torch.std(inert, correction=0) / (inert.mean() + 1e-12)
        )

        # Local 2-hop neighborhood anisotropy in the top-3 inertia frame.
        Dw = Db[idx_t][:, idx_t]
        adj = (Dw | Dw.t()).to(torch.float32)
        row_deg = adj.sum(dim=1, keepdim=True)
        walk = adj / torch.clamp(row_deg, min=1.0)
        two_hop = walk @ walk
        two_hop = 0.5 * (two_hop + two_hop.t())
        two_hop = two_hop / torch.clamp(two_hop.sum(dim=1, keepdim=True), min=1.0)
        proj = two_hop.to(top_vecs.dtype) @ top_vecs
        energy = proj * proj * torch.clamp_min(top_evals, 0.0).unsqueeze(0)
        local_aniso = torch.std(energy, dim=1, correction=0) / (
            energy.mean(dim=1) + 1e-12
        )

        sv3 = top_sv.to(torch.float64)
        features["W_causal_shear_asym_fro"] = float(asym_fro)
        features["W_causal_shear_asym_fourth"] = float(asym_fourth)
        features["W_causal_shear_asym_sv_split13"] = _finite(
            float((sv3[0] - sv3[2]) / (sv3.sum() + 1e-12))
        )
        features["W_causal_shear_asym_sv_cv"] = _finite(
            float(torch.std(sv3, correction=0) / (sv3.mean() + 1e-12))
        )
        features["W_causal_shear_inertia_split13"] = _finite(inertia_split)
        features["W_causal_shear_inertia_ratio13"] = _finite(inertia_ratio)
        features["W_causal_shear_inertia_cv"] = _finite(inertia_cv)
        features["W_causal_shear_local2hop_aniso_mean"] = float(local_aniso.mean())
        features["W_causal_shear_local2hop_aniso_std"] = float(local_aniso.std(correction=0))
        features["W_causal_shear_local2hop_aniso_p90"] = float(
            torch.quantile(local_aniso, 0.90)
        )
        features["W_causal_shear"] = features["W_causal_shear_inertia_split13"]
        eigvecs["causal_shear"] = (
            top_vecs[:, 0].cpu().numpy().copy(),
            top_vecs[:, 1].cpu().numpy().copy(),
            top_vecs[:, 2].cpu().numpy().copy(),
        )
        support_idx["causal_shear"] = canon[wide_idx]

        del (
            Db, Bp, Bf, Cp, Cf, S_p, S_f, S_lc, asym, dist2, gram,
            Dw, adj, walk, two_hop, proj, energy, local_aniso,
        )

    for key, value in list(features.items()):
        features[key] = _finite(float(value))
    if n >= 2000 and dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "features": features,
        "eigvecs": eigvecs,
        "support_idx": support_idx,
        "wide_waist_idx": canon[wide_idx],
        "slices": slices,
    }


def _link_pauli_jordan_chunked(Db: torch.Tensor, rows: int = 1024) -> torch.Tensor:
    """Link ``A_L=L-L^T`` from chunked FP32 CUDA interval counts."""
    n = int(Db.shape[0])
    Df = Db.to(torch.float32)
    Lb = torch.empty((n, n), dtype=torch.bool, device=Db.device)
    for start in range(0, n, rows):
        stop = min(start + rows, n)
        intersection = Df[start:stop] @ Df
        Lb[start:stop] = Db[start:stop] & (intersection == 0)
    del Df
    AL = torch.zeros((n, n), dtype=torch.float32, device=Db.device)
    AL.masked_fill_(Lb, 1.0)
    AL.masked_fill_(Lb.t(), -1.0)
    del Lb
    return AL


def _double_center_square_(S: torch.Tensor) -> torch.Tensor:
    """In-place ``H S H`` double-centring and symmetrisation."""
    row_mean = S.mean(dim=1, keepdim=True)
    col_mean = S.mean(dim=0, keepdim=True)
    grand_mean = S.mean()
    S.sub_(row_mean).sub_(col_mean).add_(grand_mean)
    return 0.5 * (S + S.t())


def _petrov_metrics(vals: Sequence[float], prefix: str = "") -> Dict[str, float]:
    """Exp 07 Petrov invariants from three descending positive weights."""
    mu1, mu2, mu3 = (float(x) for x in vals[:3])
    mu = np.array([mu1, mu2, mu3], dtype=np.float64)
    mu_bar = float(mu.mean())
    out = {
        "mu1": mu1,
        "mu2": mu2,
        "mu3": mu3,
        "dipole_cv": _finite(float(np.std(mu)) / (mu_bar + 1e-12)),
        "split13": _finite((mu1 - mu3) / (mu1 + mu2 + mu3 + 1e-12)),
        "quad_var": _finite(
            float(np.sum((mu - mu_bar) ** 2) / (3.0 * mu_bar * mu_bar))
        ),
        "petrov_skew": _finite(
            (mu1 - 2.0 * mu2 + mu3) / (mu1 - mu3 + 1e-12)
        ),
        "gap_ratio_12_23": _finite(
            (mu1 - mu2) / (mu2 - mu3 + 1e-12)
        ),
        "log_gap_ratio": _finite(
            math.log((mu1 - mu2 + 1e-9) / (mu2 - mu3 + 1e-9))
        ),
    }
    return {f"{prefix}{key}": float(value) for key, value in out.items()}


def cubic_petrov_invariants(vals: Sequence[float]) -> Dict[str, float]:
    """Second and signed third traceless Petrov invariants, plus J3."""
    mu = np.asarray(vals[:3], dtype=np.float64)
    mu_bar = max(float(mu.mean()), 1e-12)
    delta = (mu - mu_bar) / mu_bar
    I2 = float(np.sum(delta * delta))
    I3 = float(np.sum(delta * delta * delta))
    if I2 <= 1e-15:
        J3 = 0.0
    else:
        J3 = float(math.sqrt(6.0) * I3 / max(I2 ** 1.5, 1e-15))
        J3 = float(np.clip(J3, -1.0, 1.0))
    return {"I2": float(I2), "I3": float(I3), "J3": J3}


def extract_exp07_petrov_features(
    D,
    k_ir: int = 48,
    waist_frac: float = 0.50,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Exp 07 coordinate-free Weyl/Petrov observables from two strongest families.

    Reads only the boolean causal matrix ``D``.  ``IR48_wide`` is reconstructed
    from one ``A_L`` low-rank decomposition, while ``W_causal_shear`` uses the
    common past/future overlap distance Gram on the same wide waist.  Heavy
    n-by-n work is CUDA FP32 and row-chunked where it would otherwise create a
    full intermediate interval matrix.
    """
    if int(k_ir) < 3:
        raise ValueError("k_ir must be >= 3")
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Dn = _validate_D(D)
    n = int(Dn.shape[0])
    _tau, _hp, _hf, _slices, wide_idx, canon = _exp06_geometry(
        Dn, waist_frac=waist_frac
    )
    Dn = Dn[np.ix_(canon, canon)]
    features: Dict[str, float] = {}

    with torch.no_grad():
        Db = torch.as_tensor(Dn, device=dev, dtype=torch.bool)
        AL = _link_pauli_jordan_chunked(Db)
        q_low = min(int(k_ir) + 16, n)
        _u, s_lr, V_lr = _deterministic_svd_lowrank(AL, q_low, niter=4)
        del _u, AL

        S_ir = _spectral_submatrix(V_lr, s_lr, wide_idx, rank=int(k_ir))
        del V_lr, s_lr
        eigh_dtype = torch.float64 if wide_idx.size <= 512 else torch.float32
        if S_ir.dtype != eigh_dtype:
            S_ir = S_ir.to(eigh_dtype)
        S_ir = _double_center_square_(S_ir)
        vals_ir, vecs_ir = torch.linalg.eigh(S_ir)
        top_ir = vals_ir[-3:].flip(0)
        vec_ir = vecs_ir[:, -3:].flip(1)
        ir_eigs = top_ir.cpu().to(torch.float64).numpy()
        eigvecs = tuple(
            vec_ir[:, i].cpu().to(torch.float64).numpy().copy() for i in range(3)
        )
        del S_ir, vals_ir, vecs_ir, top_ir, vec_ir

        # W_causal_shear inertia ratio on the same 50% wide waist.
        idx_t = torch.as_tensor(wide_idx, dtype=torch.int64, device=dev)
        rows_t = torch.arange(idx_t.numel(), device=dev)
        Bp = Db[:, idx_t].t().to(torch.float32).contiguous()
        Bp[rows_t, idx_t] = 1.0
        sizes_p = Bp.sum(dim=1, keepdim=True)
        Cp = Bp @ Bp.t()
        del Bp

        Bf = Db[idx_t, :].to(torch.float32).contiguous()
        Bf[rows_t, idx_t] = 1.0
        sizes_f = Bf.sum(dim=1, keepdim=True)
        Cf = Bf @ Bf.t()
        del Bf

        Cp.div_(torch.clamp(sizes_p + sizes_p.t() - Cp, min=1.0))
        Cf.div_(torch.clamp(sizes_f + sizes_f.t() - Cf, min=1.0))
        S_lc = Cp.add_(Cf).mul_(0.5)
        S_lc = 0.5 * (S_lc + S_lc.t())
        del Cp, Cf

        d2 = S_lc.neg_().add_(1.0).clamp_min_(0.0).square_()
        rm = d2.mean(dim=1, keepdim=True)
        cm = d2.mean(dim=0, keepdim=True)
        gm = d2.mean()
        d2.sub_(rm).sub_(cm).add_(gm).mul_(-0.5)
        gram = 0.5 * (d2 + d2.t())
        del d2
        if gram.dtype != eigh_dtype:
            gram = gram.to(eigh_dtype)
        vals_sh = torch.linalg.eigvalsh(gram)
        top_sh = torch.clamp_min(vals_sh[-3:].flip(0), 0.0)
        shear_eigs = top_sh.cpu().to(torch.float64).numpy()
        inertia_ratio = float(
            shear_eigs[0] / (abs(float(shear_eigs[2])) + 1e-12)
        )
        del gram, vals_sh, top_sh, S_lc, Db

    ir_metrics = _petrov_metrics(ir_eigs)
    features.update(ir_metrics)
    features["IR48_wide_dipole_cv"] = ir_metrics["dipole_cv"]
    features["IR48_wide_split13"] = ir_metrics["split13"]
    features["IR48_wide_quad_var"] = ir_metrics["quad_var"]

    sh_metrics = _petrov_metrics(shear_eigs, prefix="causal_shear_")
    features.update(sh_metrics)
    features["causal_shear_inertia_ratio13"] = _finite(inertia_ratio)

    for key, value in list(features.items()):
        features[key] = _finite(float(value))
    if n >= 6000 and dev.type == "cuda":
        torch.cuda.empty_cache()
    support = canon[wide_idx]
    return {
        "features": features,
        "mu": np.asarray(ir_eigs, dtype=np.float64),
        "causal_shear_mu": np.asarray(shear_eigs, dtype=np.float64),
        "eigvecs": eigvecs,
        "waist_idx": support,
    }


def _exp08_default_rules(n: int) -> Dict[str, int]:
    return {
        "fixed_k48": 48,
        "sqrt_k": max(3, int(round(0.8 * math.sqrt(n)))),
        "frac_12": max(24, int(round(0.012 * n))),
        "frac_20": max(32, int(round(0.020 * n))),
    }


def extract_exp08_multiscale_petrov(
    D,
    k_list: Optional[Sequence[int]] = None,
    waist_frac: float = 0.50,
    svd_niter: int = 8,
    include_sjC: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Exp 08 multiscale IR engine sharing one high-order ``A_L`` SVD.

    The first requested cutoff (or fixed k=48 by default) is the fusion target.
    Each cutoff is evaluated on the canonical wide waist and returns its first
    six dipole eigenvectors.  Fusion takes the robust median over 3 IR windows
    (0.75x, 1.0x, 1.5x) and 3 thick nested waists (0.40, 0.50, 0.60).
    """
    if int(svd_niter) < 1:
        raise ValueError("svd_niter must be >= 1")
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Dn = _validate_D(D)
    n = int(Dn.shape[0])
    _tau, _hp, _hf, _slices, wide_idx, canon = _exp06_geometry(
        Dn, waist_frac=float(waist_frac)
    )
    tau_c = _tau
    Dn = Dn[np.ix_(canon, canon)]

    if k_list is None:
        rules = _exp08_default_rules(n)
    else:
        values = [int(x) for x in k_list]
        if not values:
            raise ValueError("k_list must be non-empty")
        rules = {f"k_{k}": k for k in values}
    base_label = next(iter(rules))
    base_k = int(rules[base_label])
    max_k = max(rules.values())

    waist_order = np.argsort(np.abs(tau_c - 0.5), kind="stable")
    waist_indices: Dict[float, np.ndarray] = {}
    for frac in (0.40, 0.50, 0.60):
        m = max(4, int(round(frac * n)))
        waist_indices[frac] = waist_order[:m].astype(np.int64)
    waist_indices[float(waist_frac)] = wide_idx

    cache: Dict[Tuple[int, int, float], Tuple[np.ndarray, np.ndarray]] = {}
    features: Dict[str, float] = {}
    scales: Dict[str, Any] = {}

    with torch.no_grad():
        Db = torch.as_tensor(Dn, device=dev, dtype=torch.bool)
        AL = _link_pauli_jordan_chunked(Db)
        q_low = min(n, max_k + 24)
        _u, s_lr, V_lr = _deterministic_svd_lowrank(AL, q_low, niter=int(svd_niter))
        del _u, AL

        def spectrum_from_modes(
            V: torch.Tensor,
            s: torch.Tensor,
            k: int,
            frac: float,
        ) -> Tuple[np.ndarray, np.ndarray]:
            key = (int(V.data_ptr()), int(k), float(frac))
            if key in cache:
                return cache[key]
            idx = waist_indices[float(frac)]
            S = _spectral_submatrix(V, s, idx, rank=int(k))
            dtype = torch.float64 if idx.size <= 512 else torch.float32
            vals, vecs = _double_centered_top_eigs_batch([S], k=6, dtype=dtype)
            del S
            out = (vals[0].copy(), vecs[0].copy())
            cache[key] = out
            return out

        for label, k in rules.items():
            vals, vecs = spectrum_from_modes(V_lr, s_lr, k, float(waist_frac))
            metrics = _petrov_metrics(vals[:3])
            for suffix in (
                "dipole_cv", "split13", "quad_var", "petrov_skew", "log_gap_ratio"
            ):
                features[f"{label}_{suffix}"] = float(metrics[suffix])
            scales[label] = {
                "k": int(k),
                "mu": [float(x) for x in vals[:6]],
                "features": {key: float(metrics[key]) for key in metrics},
                "eigvecs": tuple(vecs[:, i].copy() for i in range(6)),
                "support_frac": float(waist_frac),
            }

        # 3 IR windows x 3 nested thick waists around the target cutoff.
        fusion_ks = sorted(set(max(3, int(round(base_k * mult))) for mult in (0.75, 1.0, 1.5)))
        fusion_rows: List[Dict[str, float]] = []
        for frac in (0.40, 0.50, 0.60):
            for k in fusion_ks:
                vals, _vecs = spectrum_from_modes(V_lr, s_lr, k, frac)
                fusion_rows.append(_petrov_metrics(vals[:3]))
        fusion_features = {}
        for suffix in ("dipole_cv", "quad_var", "petrov_skew"):
            fusion_features[suffix] = float(
                np.median([row[suffix] for row in fusion_rows])
            )
        features["W_ms_dipole_cv"] = fusion_features["dipole_cv"]
        features["W_ms_quad_var"] = fusion_features["quad_var"]
        features["W_ms_petrov_skew"] = fusion_features["petrov_skew"]

        if include_sjC:
            AC = Db.to(torch.float32) - Db.to(torch.float32).t()
            _au, s_c, V_c = _deterministic_svd_lowrank(
                AC, min(n, 48 + 24), niter=int(svd_niter)
            )
            del _au, AC
            vals_c, vecs_c = spectrum_from_modes(V_c, s_c, 48, 0.50)
            metrics_c = _petrov_metrics(vals_c[:3])
            for suffix in (
                "dipole_cv", "split13", "quad_var", "petrov_skew", "log_gap_ratio"
            ):
                features[f"IR48_wide_sjC_{suffix}"] = float(metrics_c[suffix])
            scales["IR48_wide_sjC"] = {
                "k": 48,
                "mu": [float(x) for x in vals_c[:6]],
                "features": {key: float(metrics_c[key]) for key in metrics_c},
                "eigvecs": tuple(vecs_c[:, i].copy() for i in range(6)),
                "support_frac": 0.50,
            }
            del s_c, V_c

        del Db, V_lr, s_lr

    for key, value in list(features.items()):
        features[key] = _finite(float(value))
    if n >= 6000 and dev.type == "cuda":
        torch.cuda.empty_cache()
    support = canon[waist_indices[float(waist_frac)]]
    return {
        "features": features,
        "scales": scales,
        "rules": rules,
        "waist_idx": support,
        "fusion": {
            "base_label": base_label,
            "base_k": int(base_k),
            "k_windows": fusion_ks,
            "waist_fracs": [0.40, 0.50, 0.60],
            "rows": fusion_rows,
            "median": fusion_features,
        },
    }


def parity_project_gram(
    S_sub,
    tau_vol_sub,
    u_rad_sub,
    mode: str = "parity_full",
    precision: str = "auto",
):
    """Project a kernel orthogonally to combinatorial time/radius parity modes.

    The basis is built and QR-orthonormalised in FP64.  The two-sided
    projection is applied to the kernel afterward.  ``precision='auto'``
    preserves the Exp 06-09 FP32 CUDA behaviour; ``precision='float64'``
    keeps the projected Gram matrix in FP64 for high-accuracy eigensolvers.
    ``mode='double_center'`` uses only the constant column;
    ``mode='parity_full'`` uses ``[1, tau_vol, u_rad, u_rad**2]``.
    """
    if mode not in ("double_center", "parity_full"):
        raise ValueError("mode must be 'double_center' or 'parity_full'")
    if precision not in ("auto", "float32", "float64"):
        raise ValueError("precision must be 'auto', 'float32' or 'float64'")
    if torch.is_tensor(S_sub):
        dev = S_sub.device
        input_dtype = S_sub.dtype
        S_work = S_sub
    else:
        dev = torch.device(DEFAULT_DEVICE)
        input_dtype = torch.float32
        S_work = torch.as_tensor(S_sub, dtype=torch.float32, device=dev)
    m = int(S_work.shape[0])
    tau = torch.as_tensor(tau_vol_sub, dtype=torch.float64, device=dev).reshape(m, 1)
    urad = torch.as_tensor(u_rad_sub, dtype=torch.float64, device=dev).reshape(m, 1)
    ones = torch.ones((m, 1), dtype=torch.float64, device=dev)
    if mode == "double_center":
        basis = ones
    else:
        basis = torch.cat([ones, tau, urad, urad * urad], dim=1)
    Q64, _ = torch.linalg.qr(basis, mode="reduced")
    if precision == "float64":
        work_dtype = torch.float64
    elif precision == "float32":
        work_dtype = torch.float32
    else:
        work_dtype = torch.float64 if m <= 512 and dev.type == "cpu" else torch.float32
    Q = Q64.to(work_dtype)
    S = S_work.to(work_dtype)
    PS = S - Q @ (Q.t() @ S)
    G = PS - (PS @ Q) @ Q.t()
    G = 0.5 * (G + G.t())
    if precision == "float64":
        return G
    if input_dtype == torch.float64 and work_dtype == torch.float32:
        return G
    return G.to(input_dtype)


def _exp09_combinatorial_coordinates(
    Dc: np.ndarray, idx: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    past = Dc.sum(axis=0, dtype=np.int64).astype(np.float64)
    future = Dc.sum(axis=1, dtype=np.int64).astype(np.float64)
    p4 = np.power(past, 0.25)
    f4 = np.power(future, 0.25)
    denom = p4 + f4
    tau = np.divide(p4, denom, out=np.zeros_like(p4), where=denom > 0.0)
    product = np.power(past[idx] * future[idx], 0.25)
    u_rad = 1.0 - product / max(float(product.max()), 1e-12)
    return tau, tau[idx], u_rad.astype(np.float64)


def _weighted_spectral_submatrix(
    V: torch.Tensor, weights: torch.Tensor, idx: np.ndarray, rank: int
) -> torch.Tensor:
    k = min(int(rank), int(weights.numel()))
    idx_t = torch.as_tensor(np.asarray(idx, dtype=np.int64), device=V.device)
    Vs = V[idx_t, :k].to(torch.float32) * weights[:k].to(torch.float32)[None, :]
    S = Vs @ V[idx_t, :k].to(torch.float32).t()
    return 0.5 * (S + S.t())


def _raw_pf_overlap_kernel(Db: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
    dev = Db.device
    idx_t = torch.as_tensor(np.asarray(idx, dtype=np.int64), device=dev)
    rows = torch.arange(idx_t.numel(), device=dev)
    P = Db[:, idx_t].t().to(torch.float32).contiguous()
    F = Db[idx_t, :].to(torch.float32).contiguous()
    P[rows, idx_t] = 1.0
    F[rows, idx_t] = 1.0
    Cp = P @ P.t()
    Cf = F @ F.t()
    del P, F
    S = torch.sqrt(torch.clamp(Cp * Cf, min=0.0))
    return 0.5 * (S + S.t())


def _top_eigs_from_projected(G: torch.Tensor, k: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    vals, vecs = torch.linalg.eigh(G)
    top_vals = vals[-k:].flip(0)
    top_vecs = vecs[:, -k:].flip(1)
    return (
        top_vals.cpu().to(torch.float64).numpy(),
        top_vecs.cpu().to(torch.float64).numpy(),
    )


def extract_exp09_ablation_suite(
    D,
    svd_niter: int = 16,
    device: Optional[str] = None,
    selected_variants: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Eight pure-combinatorial variance/parity variants from one A_L SVD.

    V0 is the Exp 08 exact frac_12 baseline.  V1-V5 reuse the same high-order
    low-rank decomposition; V6 and V7 are zero-SVD light-cone geometric and
    Jaccard controls.  Every variant on the chain-time waist receives the
    FP64-QR parity projection except V0, which retains double centring.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    all_variants = (
        "V0_baseline", "V1_parity_proj", "V2_vol_waist_parity",
        "V3_gauss_k48_parity", "V4_gauss_k24_parity", "V5_proj_flat_k32_parity",
        "V6_pf_geom_parity", "V7_jac_parity",
    )
    selected = set(all_variants if selected_variants is None else selected_variants)
    unknown = selected.difference(all_variants)
    if unknown:
        raise ValueError(f"unknown Exp 09 variants: {sorted(unknown)}")
    Dn = _validate_D(D)
    n = int(Dn.shape[0])
    _tau, _hp, _hf, _slices, chain_idx, canon = _exp06_geometry(Dn, 0.50)
    Dc = Dn[np.ix_(canon, canon)]
    tau_all, tau_chain, u_chain = _exp09_combinatorial_coordinates(Dc, chain_idx)
    m = int(chain_idx.size)
    vol_idx = np.argsort(np.abs(tau_all - 0.5), kind="stable")[:m].astype(np.int64)
    _tau2, tau_vol, u_vol = _exp09_combinatorial_coordinates(Dc, vol_idx)

    k_base = max(24, int(round(0.012 * n)))
    q_svd = min(n, max(128, k_base + 24))
    features: Dict[str, float] = {}
    variants: Dict[str, Any] = {}

    with torch.no_grad():
        Db = torch.as_tensor(Dc, device=dev, dtype=torch.bool)
        spectral_needed = any(name in selected for name in all_variants[:6])
        s = V = None
        if spectral_needed:
            AL = _link_pauli_jordan_chunked(Db)
            _u, s, V = _deterministic_svd_lowrank(AL, q_svd, niter=int(svd_niter))
            del _u, AL

        def record(
            name: str,
            S: torch.Tensor,
            idx: np.ndarray,
            tau_sub: np.ndarray,
            u_sub: np.ndarray,
            mode: str,
        ) -> None:
            precision = "float64" if name == "V7_jac_parity" else "auto"
            G = parity_project_gram(
                S, tau_sub, u_sub, mode=mode, precision=precision
            )
            del S
            vals, vecs = _top_eigs_from_projected(G, k=4)
            del G
            metrics = _petrov_metrics(vals[:3])
            fdict = {
                key: float(metrics[key])
                for key in ("dipole_cv", "split13", "quad_var", "petrov_skew", "log_gap_ratio")
            }
            for key, value in fdict.items():
                features[f"{name}_{key}"] = value
            variants[name] = {
                "mu": [float(x) for x in vals[:4]],
                "features": fdict,
                "eigvecs": tuple(vecs[:, i].copy() for i in range(4)),
                "support_idx": canon[idx],
            }

        if "V0_baseline" in selected or "V1_parity_proj" in selected:
            S_hard = _spectral_submatrix(V, s, chain_idx, rank=k_base)
            if "V0_baseline" in selected:
                record("V0_baseline", S_hard.clone(), chain_idx, tau_chain, u_chain, "double_center")
            if "V1_parity_proj" in selected:
                record("V1_parity_proj", S_hard.clone(), chain_idx, tau_chain, u_chain, "parity_full")
            del S_hard

        if "V2_vol_waist_parity" in selected:
            S_vol = _spectral_submatrix(V, s, vol_idx, rank=k_base)
            record("V2_vol_waist_parity", S_vol, vol_idx, tau_vol, u_vol, "parity_full")
            del S_vol

        if spectral_needed:
            modes = torch.arange(1, min(128, q_svd) + 1, dtype=torch.float32, device=dev)
            if "V3_gauss_k48_parity" in selected:
                g48 = s[:modes.numel()].to(torch.float32) * torch.exp(-(modes / 48.0) ** 2)
                S_g48 = _weighted_spectral_submatrix(V, g48, chain_idx, modes.numel())
                record("V3_gauss_k48_parity", S_g48, chain_idx, tau_chain, u_chain, "parity_full")
                del S_g48, g48
            if "V4_gauss_k24_parity" in selected:
                g24 = s[:modes.numel()].to(torch.float32) * torch.exp(-(modes / 24.0) ** 2)
                S_g24 = _weighted_spectral_submatrix(V, g24, chain_idx, modes.numel())
                record("V4_gauss_k24_parity", S_g24, chain_idx, tau_chain, u_chain, "parity_full")
                del S_g24, g24
            if "V5_proj_flat_k32_parity" in selected:
                flat32 = torch.exp(-(modes / 32.0) ** 2)
                S_flat = _weighted_spectral_submatrix(V, flat32, chain_idx, modes.numel())
                record("V5_proj_flat_k32_parity", S_flat, chain_idx, tau_chain, u_chain, "parity_full")
                del S_flat, flat32
            del modes, V, s

        if "V6_pf_geom_parity" in selected:
            S_pf = _raw_pf_overlap_kernel(Db, chain_idx)
            record("V6_pf_geom_parity", S_pf, chain_idx, tau_chain, u_chain, "parity_full")
            del S_pf
        if "V7_jac_parity" in selected:
            S_jac, _S_pf_unused = _lightcone_kernels(Db, chain_idx)
            del _S_pf_unused
            record("V7_jac_parity", S_jac, chain_idx, tau_chain, u_chain, "parity_full")
            del S_jac
        del Db

    for key, value in list(features.items()):
        features[key] = _finite(float(value))
    if n >= 6000 and dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "features": features,
        "variants": variants,
        "svd_rank": int(q_svd),
        "base_k": int(k_base),
        "chain_waist_idx": canon[chain_idx],
        "vol_waist_idx": canon[vol_idx],
        "tau_vol_chain": tau_chain,
        "u_rad_chain": u_chain,
        "tau_vol_vol": tau_vol,
        "u_rad_vol": u_vol,
    }


def extract_v7_jac_parity_fast(
    D,
    waist_frac: float = 0.50,
    device: Optional[str] = None,
    force_full_eigh: bool = False,
) -> Dict[str, Any]:
    """High-throughput zero-SVD ``V7_jac_parity`` for n up to 20000.

    The same chain-proper-time waist as the Exp 09 V7 implementation is kept
    for strict numerical continuity.  Only the selected waist rows are
    materialised and contracted; no full n-by-n kernel is formed.  The
    projected Gram matrix is FP64.  For ``m > 4000`` the top six eigenpairs
    use deterministic SciPy Lanczos (``eigsh``) with an FP64 tol of 1e-12.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device or DEFAULT_DEVICE)
    Dn = _validate_D(D)
    n = int(Dn.shape[0])
    _tau, _hp, _hf, _slices, idx_c, canon = _exp06_geometry(
        Dn, waist_frac=float(waist_frac)
    )
    support = canon[idx_c]
    m = int(support.size)

    past_all = Dn.sum(axis=0, dtype=np.int64).astype(np.float64)
    future_all = Dn.sum(axis=1, dtype=np.int64).astype(np.float64)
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
        row_chunk = 1024
        for start in range(0, m, row_chunk):
            stop = min(start + row_chunk, m)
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
        # A single GEMM up to m=4096 preserves the exact Exp 09 FP32 summation
        # order at n=6000 while still bounding scratch memory at < 0.5 GB.
        mat_chunk = 4096
        for start in range(0, m, mat_chunk):
            stop = min(start + mat_chunk, m)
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
            del G_np, vals_np, vecs_np
        if m <= 4000 or force_full_eigh:
            eigvals = vals.cpu().to(torch.float64).numpy()
            eigvecs = vecs.cpu().to(torch.float64).numpy()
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
        "solver": "eigh" if (m <= 4000 or force_full_eigh) else "eigsh",
    }
