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

from src.diamond_probes import _longest_chain_lengths

__all__ = [
    "WEYL_KERNELS",
    "WEYL_FEATURE_SUFFIXES",
    "ADVANCED_WEYL_KERNELS",
    "ADVANCED_WEYL_PREFIX",
    "extract_exp05_weyl_features",
    "extract_weyl_spec_features",
    "extract_advanced_weyl_features",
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
    matrices: Sequence[torch.Tensor], k: int = 6
) -> Tuple[np.ndarray, np.ndarray]:
    """Final small-matrix double-centring and eigendecomposition in FP64."""
    S = torch.stack([M.to(torch.float64) for M in matrices], dim=0)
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
