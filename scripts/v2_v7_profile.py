"""Lightweight fixed-seed profiler for the v1 V7 operator pipeline."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import scipy
import torch
from scipy.sparse.linalg import eigsh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ppwave_sprinkling import sprinkle_ppwave_diamond_4d_chunked
from src.weyl_probes import (
    _exp06_geometry,
    _petrov_metrics,
    cubic_petrov_invariants,
    parity_project_gram,
)


OUT_DIR = ROOT / "v2_outputs" / "v7_profile"


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _timed(
    label: str,
    timings: Dict[str, float],
    dev: torch.device,
    fn,
):
    _sync(dev)
    t0 = time.perf_counter()
    value = fn()
    _sync(dev)
    timings[label] = float(time.perf_counter() - t0)
    return value


def _hardware(dev: torch.device) -> Dict[str, Any]:
    blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    out: Dict[str, Any] = {
        "platform": platform.platform(),
        "cpu_count": int(os.cpu_count() or 0),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "numba_available": False,
        "blas_name": blas.get("name"),
        "blas_version": blas.get("version"),
        "device_type": dev.type,
    }
    try:
        import importlib.util
        out["numba_available"] = bool(importlib.util.find_spec("numba"))
    except Exception:
        pass
    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(dev)
        out.update({
            "device_name": props.name,
            "compute_capability": [int(props.major), int(props.minor)],
            "device_memory_gb": float(props.total_memory / (1024.0 ** 3)),
            "multiprocessors": int(props.multi_processor_count),
        })
    return out


def _profile_v7(D: np.ndarray, device: str) -> Tuple[Dict[str, float], Dict[str, Any]]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(device)
    timings: Dict[str, float] = {}

    _tau, _hp, _hf, _slices, idx_c, canon = _timed(
        "geometry_sec", timings, dev,
        lambda: _exp06_geometry(D, waist_frac=0.50),
    )
    support = canon[idx_c]
    m = int(support.size)
    n = int(D.shape[0])

    def coordinates() -> Tuple[np.ndarray, np.ndarray]:
        past_all = D.sum(axis=0, dtype=np.int64).astype(np.float64)
        future_all = D.sum(axis=1, dtype=np.int64).astype(np.float64)
        p4 = np.power(past_all, 0.25)
        f4 = np.power(future_all, 0.25)
        denom = p4 + f4
        tau_all = np.divide(
            p4, denom, out=np.zeros_like(p4), where=denom > 0.0
        )
        tau_sub = tau_all[support]
        product = np.power(past_all[support] * future_all[support], 0.25)
        u_rad_sub = 1.0 - product / max(float(product.max()), 1e-12)
        return tau_sub, u_rad_sub

    tau_sub, u_rad_sub = _timed(
        "coordinates_sec", timings, dev, coordinates
    )

    def build_union() -> torch.Tensor:
        with torch.no_grad():
            Db = torch.as_tensor(D, device=dev, dtype=torch.bool)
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
            return B

    B = _timed("union_matrix_sec", timings, dev, build_union)

    def jaccard_kernel() -> torch.Tensor:
        with torch.no_grad():
            F = B.to(torch.float32)
            sizes = F.sum(dim=1, keepdim=True).to(torch.float32)
            S = torch.empty((m, m), dtype=torch.float32, device=dev)
            for start in range(0, m, 4096):
                stop = min(start + 4096, m)
                inter = F[start:stop] @ F.t()
                union = sizes[start:stop] + sizes.t() - inter
                S[start:stop] = inter / torch.clamp(union, min=1.0)
            return S

    S = _timed("union_jaccard_sec", timings, dev, jaccard_kernel)
    # B is retained by closure only until this point.
    B = None

    G = _timed(
        "parity_projection_sec", timings, dev,
        lambda: parity_project_gram(
            S, tau_sub, u_rad_sub, mode="parity_full", precision="float64"
        ),
    )
    S = None

    def solve_top6() -> Tuple[np.ndarray, np.ndarray, str]:
        if m <= 4000:
            vals_all, vecs_all = torch.linalg.eigh(G)
            vals = vals_all[-6:].flip(0).cpu().to(torch.float64).numpy()
            vecs = vecs_all[:, -6:].flip(1).cpu().to(torch.float64).numpy()
            return vals, vecs, "eigh"
        G_np = G.cpu().numpy().astype(np.float64, copy=True)
        v0 = np.linspace(1.0, 2.0, m, dtype=np.float64)
        v0 /= np.linalg.norm(v0)
        vals_np, vecs_np = eigsh(
            G_np, k=6, which="LA", tol=1.0e-12,
            maxiter=3000, ncv=48, v0=v0,
        )
        order = np.argsort(vals_np)[::-1]
        return vals_np[order], vecs_np[:, order], "eigsh"

    eigvals, eigvecs, solver = _timed(
        "eigensolver_sec", timings, dev, solve_top6
    )
    G = None

    def metrics() -> Dict[str, float]:
        vals = _petrov_metrics(eigvals[:3])
        vals.update(cubic_petrov_invariants(eigvals[:3]))
        return {k: float(v) for k, v in vals.items()}

    metric_values = _timed("metrics_sec", timings, dev, metrics)
    timings["v7_total_sec"] = float(sum(
        value for key, value in timings.items() if key.endswith("_sec") and key != "v7_total_sec"
    ))
    result = {
        "n": n,
        "m": m,
        "solver": solver,
        "waist_idx": [int(x) for x in support],
        "mu_top6": [float(x) for x in eigvals],
        "metrics": metric_values,
        "eigvecs_shape": list(eigvecs.shape),
    }
    return timings, result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=128200)
    parser.add_argument("--omega", type=float, default=1.215)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    dev = torch.device(args.device)

    t0 = time.perf_counter()
    D, _coords = sprinkle_ppwave_diamond_4d_chunked(
        args.n, omega=args.omega, seed=args.seed,
        device=str(dev), check=True,
    )
    _sync(dev)
    sprinkle_sec = float(time.perf_counter() - t0)

    timings, result = _profile_v7(D, str(dev))
    total = float(sprinkle_sec + timings["v7_total_sec"])
    shares = {
        "sprinkling": sprinkle_sec / total,
        **{k: v / total for k, v in timings.items() if k.endswith("_sec")},
    }
    payload = {
        "config": {"n": args.n, "seed": args.seed, "omega": args.omega, "device": str(dev)},
        "hardware": _hardware(dev),
        "timings_sec": {"sprinkling_sec": sprinkle_sec, **timings, "pipeline_total_sec": total},
        "shares": shares,
        "result": result,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "profile.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["timings_sec"], indent=2))
    print(f"profile: {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
