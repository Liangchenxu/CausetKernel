"""Job 1 (A100): Large-n weak gravitational wave scaling & low-amplitude detection.

Uses chunked FP64 continuum-waist V7 (no dense n x n matrix) so n_bg = 40k..200k
runs comfortably within <10 GB VRAM on A100 40GB with per-sample atomic JSON
checkpoints on Google Drive.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

PACK_DIR = Path(__file__).resolve().parent
if str(PACK_DIR) not in sys.path:
    sys.path.insert(0, str(PACK_DIR))

from gpu_v7_kernel import disable_tf32, get_device, ppwave_continuum_v7_gpu

A100_UNITS_PER_HOUR = 13.0
DEFAULT_MW = 12000
SCALING_N_LEVELS = (40000, 80000, 120000, 200000)
# omega where analytic pp-wave CV_geom == 0.010000 (h0 = 1e-2 target)
OMEGA_H0_001 = 0.383405


def _ppwave_cv_geom(omega: float) -> float:
    if abs(omega) < 1.0e-12:
        return 0.0
    half = 0.5 * float(omega)
    axes_sq = np.array([math.tan(half) / half, 1.0, math.tanh(half) / half], dtype=np.float64)
    return float(np.std(axes_sq) / np.mean(axes_sq))


def _finite(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _finite(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _finite(v, f"{path}/{i}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"non-finite value at {path}: {obj}")


def _write_atomic(path: Path, payload: Dict[str, Any]) -> None:
    _finite(payload)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _bootstrap_diff(obs: Sequence[float], flat: Sequence[float], seed: int, n_boot: int = 4000) -> Dict[str, Any]:
    a = np.asarray(obs, dtype=np.float64)
    b = np.asarray(flat, dtype=np.float64)
    est = float(a.mean() - b.mean())
    rng = np.random.default_rng(int(seed))
    ia = rng.integers(0, a.size, size=(n_boot, a.size))
    ib = rng.integers(0, b.size, size=(n_boot, b.size))
    diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    se = float(diffs.std(ddof=1))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "estimate": est,
        "se": se,
        "ci95": [float(lo), float(hi)],
        "snr": float(est / max(se, 1.0e-15)),
        "positive_at_95": bool(lo > 0.0),
        "exceeds_3sigma": bool(est / max(se, 1.0e-15) >= 3.0),
        "exceeds_5sigma": bool(est / max(se, 1.0e-15) >= 5.0),
    }


def _run_or_load(
    ckpt_path: Path, n_bg: int, m_w: int, omega: float, seed: int,
    label: str, device: str, wall0: float,
) -> Dict[str, Any]:
    if ckpt_path.is_file():
        rec = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if int(rec.get("n_bg", -1)) == int(n_bg) and int(rec.get("m_w", -1)) == int(m_w):
            return rec
        raise AssertionError(f"Incompatible checkpoint: {ckpt_path}")
    rec = ppwave_continuum_v7_gpu(
        n_bg=n_bg, m_w=m_w, omega=omega, seed=seed, device=device
    )
    rec["label"] = label
    _write_atomic(ckpt_path, rec)
    elapsed_total = time.perf_counter() - wall0
    est_units = (elapsed_total / 3600.0) * A100_UNITS_PER_HOUR
    print(
        f"  [{label}] n={n_bg} m_w={m_w} omega={omega:.4f} seed={seed} "
        f"dt={rec['elapsed_sec']:.1f}s dip={rec['features']['dipole_cv']:.5f} "
        f"I2={rec['features']['I2']:.6e} vram={rec['peak_vram_gb']:.2f}GB "
        f"est_units={est_units:.2f}",
        flush=True,
    )
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("all", "scaling", "detect", "h0_direct", "sprint30k"),
        default="all",
    )
    parser.add_argument("--m-w", type=int, default=DEFAULT_MW)
    parser.add_argument("--n-scaling", type=int, default=12)
    parser.add_argument("--n-detect", type=int, default=16)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    disable_tf32()
    dev = str(get_device(args.device))
    if args.stage == "sprint30k":
        out_root = Path(args.output_dir) / "weak_wave_a100_sprint30k"
        effective_mw = 30000
    else:
        out_root = Path(args.output_dir) / "weak_wave_a100"
        effective_mw = int(args.m_w)
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wall0 = time.perf_counter()
    print(f"[job1 stage={args.stage}] device={dev} m_w={effective_mw} out={out_root}", flush=True)

    summary: Dict[str, Any] = {
        "schema_version": "colab_a100_job1_summary_v2",
        "stage": args.stage,
        "m_w": int(effective_mw),
        "scaling": [],
        "detections": [],
    }

    mink_cache: Dict[int, List[Dict[str, Any]]] = {}

    def ensure_mink(n_bg: int, count: int) -> List[Dict[str, Any]]:
        recs = []
        for i in range(count):
            p = ckpt_dir / f"mink_n{n_bg}_mw{effective_mw}_{i:02d}.json"
            recs.append(_run_or_load(p, n_bg, effective_mw, 0.0, 500000 + n_bg + i, f"Mink_{n_bg}_{i:02d}", dev, wall0))
        mink_cache[n_bg] = recs
        return recs

    if args.stage in ("all", "scaling"):
        print("=== Stage 1: Large-n Mink noise floor scaling (global coord-free tau_vol) ===", flush=True)
        for n_bg in SCALING_N_LEVELS:
            mink_recs = ensure_mink(n_bg, args.n_scaling)
            dips = np.asarray([r["features"]["dipole_cv"] for r in mink_recs], dtype=np.float64)
            i2s = np.asarray([r["features"]["I2"] for r in mink_recs], dtype=np.float64)
            summary["scaling"].append({
                "n_bg": int(n_bg),
                "m_w": int(args.m_w),
                "samples": len(mink_recs),
                "dipole_mean": float(dips.mean()),
                "dipole_std": float(dips.std(ddof=1)),
                "I2_mean": float(i2s.mean()),
                "I2_std": float(i2s.std(ddof=1)),
            })
        # Explicit M_w plateau/overlap check at n_bg=40,000 against full waist_frac=0.50 (M_w=20,000)
        if args.m_w < 20000:
            print("=== Stage 1b: n=40,000 M_w=20,000 (exact 0.5n) overlap calibration ===", flush=True)
            ov_recs = []
            for i in range(min(6, args.n_scaling)):
                p = ckpt_dir / f"mink_n40000_mw20000_{i:02d}.json"
                ov_recs.append(_run_or_load(p, 40000, 20000, 0.0, 500000 + 40000 + i, f"Mink_40k_mw20k_{i:02d}", dev, wall0))
            ov_dips = np.asarray([r["features"]["dipole_cv"] for r in ov_recs], dtype=np.float64)
            ov_i2s = np.asarray([r["features"]["I2"] for r in ov_recs], dtype=np.float64)
            summary["mw_overlap_n40k"] = {
                "n_bg": 40000,
                "m_w_full": 20000,
                "samples": len(ov_recs),
                "dipole_mean": float(ov_dips.mean()),
                "dipole_std": float(ov_dips.std(ddof=1)),
                "I2_mean": float(ov_i2s.mean()),
                "I2_std": float(ov_i2s.std(ddof=1)),
            }

    detect_specs = []
    if args.stage in ("all", "detect"):
        detect_specs.extend([
            ("omega0.50_n80k", 80000, 0.50, args.n_detect, 610000),
            ("omega0.35_n120k", 120000, 0.35, args.n_detect, 620000),
        ])
    if args.stage in ("all", "h0_direct"):
        detect_specs.append(("h0_0.01_n200k", 200000, OMEGA_H0_001, args.n_detect, 630000))
    if args.stage == "sprint30k":
        # Optimal <=10-unit A100 sprint breaking the M_w=12k plateau:
        # 1) omega=0.50 at n=60k, M_w=30k (exact 0.5n), 16 diamonds (~5.8-8.6 sigma)
        # 2) h0=0.01 (omega=0.383405) at n=120k, M_w=30k, 20 diamonds (~3.5-4.4 sigma)
        detect_specs.extend([
            ("sprint30k_omega0.50_n60k", 60000, 0.50, 16, 710000),
            ("sprint30k_h0_0.01_n120k", 120000, OMEGA_H0_001, 20, 720000),
        ])

    for tag, n_bg, omega, count, seed_base in detect_specs:
        print(f"=== Detection: {tag} (n={n_bg}, m_w={effective_mw}, omega={omega:.4f}, CV={_ppwave_cv_geom(omega):.5f}) ===", flush=True)
        mink_recs = ensure_mink(n_bg, count)
        obs_recs = []
        for i in range(count):
            p = ckpt_dir / f"det_{tag}_mw{effective_mw}_{i:02d}.json"
            obs_recs.append(_run_or_load(p, n_bg, effective_mw, omega, seed_base + i, f"{tag}_{i:02d}", dev, wall0))
        dip_res = _bootstrap_diff(
            [r["features"]["dipole_cv"] for r in obs_recs],
            [r["features"]["dipole_cv"] for r in mink_recs],
            seed=seed_base + 5000,
        )
        i2_res = _bootstrap_diff(
            [r["features"]["I2"] for r in obs_recs],
            [r["features"]["I2"] for r in mink_recs],
            seed=seed_base + 6000,
        )
        row = {
            "tag": tag,
            "n_bg": int(n_bg),
            "m_w": int(effective_mw),
            "omega": float(omega),
            "analytic_cv_geom": _ppwave_cv_geom(omega),
            "n_diamonds": int(count),
            "raw_dipole_diff": dip_res,
            "delta_I2": i2_res,
        }
        summary["detections"].append(row)
        print(
            f"  [RESULT {tag}] raw_dipole SNR={dip_res['snr']:.2f} CI95={dip_res['ci95']} | "
            f"Delta_I2 SNR={i2_res['snr']:.2f} CI95={i2_res['ci95']}",
            flush=True,
        )

    elapsed_total = time.perf_counter() - wall0
    summary["elapsed_sec"] = float(elapsed_total)
    summary["estimated_colab_units"] = float((elapsed_total / 3600.0) * A100_UNITS_PER_HOUR)
    _write_atomic(out_root / "summary.json", summary)
    print(
        f"[job1 DONE] wall={elapsed_total/60.0:.1f}min "
        f"est_units={summary['estimated_colab_units']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
