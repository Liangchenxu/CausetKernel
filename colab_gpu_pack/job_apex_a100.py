"""Unified Colab A100 Apex confirmation runner (A1 + A2 + A3 + A4).

All subtasks use strictly pre-registered, non-overlapping seed ranges (>= 500000)
to prevent any p-hacking or sample overlap with Round 1 / Round 2 data:
  - A1 (SO(2) polarization invariance): n=40k, M_w=20k, omega=0.90, psi in {0, pi/8, pi/4}
        12 ppWave each + 12 shared Mink (48 samples, seeds 500000+)
  - A2 (Proportional waist M_w=0.5n scaling & eta_Jac stability):
        (20k,10k), (40k,20k), (60k,30k), 12 Mink + 12 ppWave(omega=0.90) each (72 samples, seeds 510000+)
  - A3 (Pre-registered 5-sigma confirmation of omega=0.50):
        n=60k, M_w=30k (0.5n), 32 Mink + 32 ppWave (64 samples, seeds 520000+)
  - A4 (Pre-registered h0=0.01 direct weak-wave assault):
        n=120k, M_w=30k, 64 Mink + 64 ppWave (128 samples, seeds 530000+)

Subtask A5 (high-charge RN Petrov Type D) is automatically skipped because offline
20k/4k checkpoints already contain complete J3/skew/I2/I3 data (100% Type-D accuracy).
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
from scipy.stats import f_oneway

PACK_DIR = Path(__file__).resolve().parent
if str(PACK_DIR) not in sys.path:
    sys.path.insert(0, str(PACK_DIR))

from gpu_v7_kernel import disable_tf32, get_device, ppwave_continuum_v7_gpu

A100_UNITS_PER_HOUR = 13.0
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
        raise AssertionError(f"Non-finite value at {path}: {obj}")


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
    snr = float(est / max(se, 1.0e-15))
    return {
        "estimate": est, "se": se, "ci95": [float(lo), float(hi)],
        "snr": snr, "positive_at_95": bool(lo > 0.0),
        "exceeds_3sigma": bool(snr >= 3.0), "exceeds_5sigma": bool(snr >= 5.0),
    }


def _run_or_load(
    ckpt_path: Path, n_bg: int, m_w: int, omega: float, seed: int,
    label: str, device: str, wall0: float, psi: float = 0.0,
) -> Dict[str, Any]:
    if ckpt_path.is_file():
        rec = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if int(rec.get("n_bg", -1)) == int(n_bg) and int(rec.get("m_w", -1)) == int(m_w):
            return rec
        raise AssertionError(f"Incompatible checkpoint: {ckpt_path}")
    rec = ppwave_continuum_v7_gpu(
        n_bg=n_bg, m_w=m_w, omega=omega, seed=seed, device=device, psi=psi
    )
    rec["label"] = label
    _write_atomic(ckpt_path, rec)
    elapsed_total = time.perf_counter() - wall0
    est_units = (elapsed_total / 3600.0) * A100_UNITS_PER_HOUR
    print(
        f"  [{label}] n={n_bg} m_w={m_w} omega={omega:.4f} psi={psi:.4f} seed={seed} "
        f"dt={rec['elapsed_sec']:.1f}s dip={rec['features']['dipole_cv']:.5f} "
        f"I2={rec['features']['I2']:.5e} vram={rec['peak_vram_gb']:.2f}GB "
        f"est_units={est_units:.2f}",
        flush=True,
    )
    return rec


def run_a1_polarization(ckpt_dir: Path, dev: str, wall0: float) -> Dict[str, Any]:
    print("=== A1: SO(2) Polarization Invariance (n=40k, M_w=20k, omega=0.90) ===", flush=True)
    n_bg, m_w, omega, count = 40000, 20000, 0.90, 12
    mink = [
        _run_or_load(ckpt_dir / f"a1_mink_{i:02d}.json", n_bg, m_w, 0.0, 500000 + i, f"A1_Mink_{i:02d}", dev, wall0)
        for i in range(count)
    ]
    flat_dip = float(np.mean([r["features"]["dipole_cv"] for r in mink]))
    angles = [("psi_0", 0.0, 501000), ("psi_pi8", math.pi / 8.0, 502000), ("psi_pi4", math.pi / 4.0, 503000)]
    groups_dip = []
    groups_i2 = []
    groups_j3 = []
    rows = []
    for tag, psi, sbase in angles:
        recs = [
            _run_or_load(ckpt_dir / f"a1_{tag}_{i:02d}.json", n_bg, m_w, omega, sbase + i, f"A1_{tag}_{i:02d}", dev, wall0, psi=psi)
            for i in range(count)
        ]
        dips = np.array([r["features"]["dipole_cv"] for r in recs], dtype=np.float64)
        i2s = np.array([r["features"]["I2"] for r in recs], dtype=np.float64)
        j3s = np.array([r["features"]["J3"] for r in recs], dtype=np.float64)
        groups_dip.append(dips)
        groups_i2.append(i2s)
        groups_j3.append(j3s)
        delta_w = math.sqrt(max(0.0, float(dips.mean()) ** 2 - flat_dip ** 2))
        rows.append({
            "tag": tag, "psi_rad": float(psi), "samples": count,
            "dipole_mean": float(dips.mean()), "dipole_std": float(dips.std(ddof=1)),
            "delta_weyl": float(delta_w),
            "I2_mean": float(i2s.mean()), "I2_std": float(i2s.std(ddof=1)),
            "J3_mean": float(j3s.mean()), "J3_std": float(j3s.std(ddof=1)),
        })
    f_dip, p_dip = f_oneway(*groups_dip)
    f_i2, p_i2 = f_oneway(*groups_i2)
    f_j3, p_j3 = f_oneway(*groups_j3)
    means = [r["dipole_mean"] for r in rows]
    rel_spread = float((max(means) - min(means)) / max(float(np.mean(means)), 1e-15))
    res = {
        "n_bg": n_bg, "m_w": m_w, "omega": omega, "flat_dipole_mean": flat_dip,
        "rows": rows,
        "relative_dipole_spread": rel_spread,
        "anova_dipole": {"F": float(f_dip), "p_value": float(p_dip)},
        "anova_I2": {"F": float(f_i2), "p_value": float(p_i2)},
        "anova_J3": {"F": float(f_j3), "p_value": float(p_j3)},
    }
    print(f"  [A1 RESULT] spread={rel_spread*100:.2f}%, ANOVA p(dip)={p_dip:.4f}, p(I2)={p_i2:.4f}, p(J3)={p_j3:.4f}", flush=True)
    return res


def run_a2_proportional_scaling(ckpt_dir: Path, dev: str, wall0: float) -> Dict[str, Any]:
    print("=== A2: Proportional Waist M_w=0.5n Scaling & eta_Jac Stability ===", flush=True)
    levels = [(20000, 10000, 511000), (40000, 20000, 512000), (60000, 30000, 513000)]
    omega, count = 0.90, 12
    cv_geom = _ppwave_cv_geom(omega)
    rows = []
    for n_bg, m_w, sbase in levels:
        mink = [
            _run_or_load(ckpt_dir / f"a2_mink_n{n_bg}_{i:02d}.json", n_bg, m_w, 0.0, sbase + i, f"A2_Mink_{n_bg}_{i:02d}", dev, wall0)
            for i in range(count)
        ]
        obs = [
            _run_or_load(ckpt_dir / f"a2_pp_n{n_bg}_{i:02d}.json", n_bg, m_w, omega, sbase + 500 + i, f"A2_pp_{n_bg}_{i:02d}", dev, wall0)
            for i in range(count)
        ]
        md = np.array([r["features"]["dipole_cv"] for r in mink], dtype=np.float64)
        od = np.array([r["features"]["dipole_cv"] for r in obs], dtype=np.float64)
        mi2 = np.array([r["features"]["I2"] for r in mink], dtype=np.float64)
        oi2 = np.array([r["features"]["I2"] for r in obs], dtype=np.float64)
        delta_w = math.sqrt(max(0.0, float(od.mean()) ** 2 - float(md.mean()) ** 2))
        eta = delta_w / cv_geom
        rows.append({
            "n_bg": n_bg, "m_w": m_w, "samples": count,
            "mink_dipole_mean": float(md.mean()), "mink_dipole_std": float(md.std(ddof=1)),
            "mink_I2_mean": float(mi2.mean()), "mink_I2_std": float(mi2.std(ddof=1)),
            "pp_dipole_mean": float(od.mean()), "pp_dipole_std": float(od.std(ddof=1)),
            "delta_weyl": float(delta_w), "eta_jac": float(eta),
            "delta_I2": float(oi2.mean() - mi2.mean()),
        })
    xs = np.log(np.array([r["n_bg"] for r in rows], dtype=np.float64))
    ys = np.log(np.array([r["mink_dipole_mean"] for r in rows], dtype=np.float64))
    slope, intercept = np.polyfit(xs, ys, 1)
    pred = slope * xs + intercept
    r2 = float(1.0 - np.sum((ys - pred) ** 2) / max(float(np.sum((ys - ys.mean()) ** 2)), 1e-30))
    etas = [r["eta_jac"] for r in rows]
    eta_spread = float((max(etas) - min(etas)) / max(float(np.mean(etas)), 1e-15))
    res = {
        "omega": omega, "analytic_cv_geom": cv_geom, "rows": rows,
        "noise_floor_power_fit": {"c": float(math.exp(intercept)), "alpha": float(-slope), "r2": r2},
        "eta_jac_relative_spread": eta_spread,
    }
    print(f"  [A2 RESULT] alpha={-slope:.4f} (R2={r2:.4f}), eta_Jac={[round(e,4) for e in etas]} (spread={eta_spread*100:.2f}%)", flush=True)
    return res


def run_detection_task(
    ckpt_dir: Path, dev: str, wall0: float, tag: str,
    n_bg: int, m_w: int, omega: float, n_diamonds: int, seed_base: int,
) -> Dict[str, Any]:
    print(f"=== {tag}: n={n_bg}, M_w={m_w}, omega={omega:.4f}, N={n_diamonds}+{n_diamonds} (seeds {seed_base}+) ===", flush=True)
    mink = [
        _run_or_load(ckpt_dir / f"{tag}_mink_{i:02d}.json", n_bg, m_w, 0.0, seed_base + i, f"{tag}_Mink_{i:02d}", dev, wall0)
        for i in range(n_diamonds)
    ]
    obs = [
        _run_or_load(ckpt_dir / f"{tag}_pp_{i:02d}.json", n_bg, m_w, omega, seed_base + 500 + i, f"{tag}_pp_{i:02d}", dev, wall0)
        for i in range(n_diamonds)
    ]
    rd = _bootstrap_diff([r["features"]["dipole_cv"] for r in obs], [r["features"]["dipole_cv"] for r in mink], seed=seed_base + 9000)
    di2 = _bootstrap_diff([r["features"]["I2"] for r in obs], [r["features"]["I2"] for r in mink], seed=seed_base + 9500)
    res = {
        "tag": tag, "n_bg": n_bg, "m_w": m_w, "omega": float(omega),
        "analytic_cv_geom": _ppwave_cv_geom(omega), "n_diamonds": n_diamonds,
        "seed_base": seed_base, "raw_dipole_diff": rd, "delta_I2": di2,
    }
    print(
        f"  [{tag} RESULT] raw_dipole SNR={rd['snr']:.4f} CI95={rd['ci95']} | "
        f"Delta_I2 SNR={di2['snr']:.4f} CI95={di2['ci95']}",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=str, default="A1,A2,A3,A4", help="Comma-separated subset of A1,A2,A3,A4")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    disable_tf32()
    dev = str(get_device(args.device))
    out_root = Path(args.output_dir) / "apex_a100"
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip().upper() for t in args.tasks.split(",") if t.strip()]
    wall0 = time.perf_counter()
    print(f"[job_apex_a100] device={dev} tasks={tasks} out={out_root}", flush=True)

    summary: Dict[str, Any] = {
        "schema_version": "colab_a100_apex_v1",
        "tasks_requested": tasks,
        "preregistered_seed_policy": "Strictly disjoint fresh seeds >= 500000; zero overlap with Round 1/2",
    }
    if "A1" in tasks:
        summary["A1_polarization_so2"] = run_a1_polarization(ckpt_dir, dev, wall0)
    if "A2" in tasks:
        summary["A2_proportional_scaling"] = run_a2_proportional_scaling(ckpt_dir, dev, wall0)
    if "A3" in tasks:
        summary["A3_omega050_5sigma"] = run_detection_task(
            ckpt_dir, dev, wall0, "A3_omega050_n60k", 60000, 30000, 0.50, 32, 520000
        )
    if "A4" in tasks:
        summary["A4_h0_001_n120k"] = run_detection_task(
            ckpt_dir, dev, wall0, "A4_h0_001_n120k", 120000, 30000, OMEGA_H0_001, 64, 530000
        )

    elapsed = time.perf_counter() - wall0
    summary["elapsed_sec"] = float(elapsed)
    summary["estimated_colab_units"] = float((elapsed / 3600.0) * A100_UNITS_PER_HOUR)
    _write_atomic(out_root / "summary.json", summary)
    print(
        f"[job_apex_a100 DONE] wall={elapsed/60.0:.1f}min est_units={summary['estimated_colab_units']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
