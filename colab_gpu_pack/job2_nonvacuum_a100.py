"""Job 2 (A100): Static spherical SdS/RN non-vacuum production runner.

Produces checkpoints 100% schema-compatible with local
``v2_outputs/mixed_curvature_prod/checkpoints/`` so the 54 locally completed
checkpoints can be uploaded and resumed seamlessly.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

PACK_DIR = Path(__file__).resolve().parent
if str(PACK_DIR) not in sys.path:
    sys.path.insert(0, str(PACK_DIR))

from gpu_v7_kernel import (
    disable_tf32,
    get_device,
    static_spherical_continuum_record_gpu,
    static_spherical_diamond_geometry_gpu,
)

TAU_HALF = 2.5
HORIZON_SAFETY_FRACTION = 0.05
A100_UNITS_PER_HOUR = 13.0

PRODUCTION_CONFIGS: List[Dict[str, Any]] = [
    {"id": "Mink", "group": "control", "M": 0.0, "Q": 0.0, "Lambda": 0.0, "r0": 3.2},
    {"id": "dS_L0.005", "group": "dS_control", "M": 0.0, "Q": 0.0, "Lambda": 0.005, "r0": 3.2},
    {"id": "dS_L0.010", "group": "dS_control", "M": 0.0, "Q": 0.0, "Lambda": 0.010, "r0": 3.2},
    {"id": "dS_L0.020", "group": "dS_control", "M": 0.0, "Q": 0.0, "Lambda": 0.020, "r0": 3.2},
    {"id": "Schw_ref", "group": "reference", "M": 1.0, "Q": 0.0, "Lambda": 0.0, "r0": 3.2},
    {"id": "SdS_L0.005", "group": "SdS", "M": 1.0, "Q": 0.0, "Lambda": 0.005, "r0": 3.2},
    {"id": "SdS_L0.010", "group": "SdS", "M": 1.0, "Q": 0.0, "Lambda": 0.010, "r0": 3.2},
    {"id": "SdS_L0.020", "group": "SdS", "M": 1.0, "Q": 0.0, "Lambda": 0.020, "r0": 3.2},
    {"id": "RN_Q0.5", "group": "RN", "M": 1.0, "Q": 0.5, "Lambda": 0.0, "r0": 3.2},
    {"id": "RN_Q0.8", "group": "RN", "M": 1.0, "Q": 0.8, "Lambda": 0.0, "r0": 3.2},
    {"id": "RN_Q0.95", "group": "RN", "M": 1.0, "Q": 0.95, "Lambda": 0.0, "r0": 3.2},
]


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


def _record_seed(cfg_index: int, seed_index: int) -> int:
    return 240000 + 1000 * int(seed_index) + 10 * int(cfg_index)


def _horizon_margin(cfg: Dict[str, Any]) -> float:
    geom = static_spherical_diamond_geometry_gpu(
        cfg["r0"], TAU_HALF, cfg["M"], cfg["Q"], cfg["Lambda"]
    )
    if cfg["Q"] > 0.0:
        r_plus = float(cfg["M"]) + math.sqrt(max(cfg["M"] ** 2 - cfg["Q"] ** 2, 0.0))
        return float(geom["r_min"] - r_plus)
    if cfg["M"] > 0.0:
        return float(geom["r_min"] - float(geom["r_black_horizon"]))
    return 0.0


def _checkpoint_valid(
    saved: Dict[str, Any], cfg: Dict[str, Any], seed_index: int, n_bg: int, m_w: int,
) -> bool:
    try:
        rec = saved["record"]
        return bool(
            saved.get("config_id") == cfg["id"]
            and int(saved.get("seed_index", -1)) == int(seed_index)
            and int(saved.get("n_bg", -1)) == int(n_bg)
            and int(saved.get("m_w", -1)) == int(m_w)
            and int(rec["diamond_audit"]["violations"]) == 0
            and all(math.isfinite(float(v)) for v in rec["features"].values())
        )
    except (KeyError, TypeError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=("standard", "high"), default="standard")
    parser.add_argument("--n-seeds", type=int, default=8)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--solve-batch", type=int, default=32768)
    args = parser.parse_args()

    disable_tf32()
    dev = str(get_device(args.device))
    if args.tier == "standard":
        n_bg, m_w = 10000, 2000
        ckpt_dir = Path(args.output_dir) / "mixed_curvature_prod" / "checkpoints"
    else:
        n_bg, m_w = 20000, 4000
        ckpt_dir = Path(args.output_dir) / "mixed_curvature_high" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    margins: Dict[str, float] = {}
    for cfg in PRODUCTION_CONFIGS:
        margin = _horizon_margin(cfg)
        if cfg["M"] > 0.0 and margin <= HORIZON_SAFETY_FRACTION * float(cfg["M"]):
            raise AssertionError(f"Horizon safety gate failed for {cfg['id']}: margin={margin}")
        margins[cfg["id"]] = margin

    total = args.n_seeds * len(PRODUCTION_CONFIGS)
    done = 0
    computed = 0
    wall0 = time.perf_counter()

    print(
        f"[job2 tier={args.tier}] device={dev} n_seeds={args.n_seeds} "
        f"N_bg={n_bg} M_w={m_w} total={total} ckpt_dir={ckpt_dir}",
        flush=True,
    )
    for seed_index in range(args.n_seeds):
        for cfg_index, cfg in enumerate(PRODUCTION_CONFIGS):
            cid = cfg["id"]
            path = ckpt_dir / f"{cid}_seed{seed_index:02d}.json"
            if path.is_file():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if not _checkpoint_valid(saved, cfg, seed_index, n_bg, m_w):
                    raise AssertionError(f"Invalid existing checkpoint: {path}")
                done += 1
                continue
            seed = _record_seed(cfg_index, seed_index)
            rec = static_spherical_continuum_record_gpu(
                cfg["M"], cfg["Q"], cfg["Lambda"], cfg["r0"], TAU_HALF, seed,
                n_bg=n_bg, m_w=m_w, device=dev, solve_batch=args.solve_batch,
            )
            rec["horizon_margin"] = margins[cid]
            rec["horizon_gate_pass"] = bool(margins[cid] > 0.0)
            payload = {
                "schema_version": "v2_mixed_curvature_record_v2",
                "config_id": cid,
                "group": cfg["group"],
                "seed_index": int(seed_index),
                "preset": "production" if args.tier == "standard" else "production_high",
                "n_bg": int(n_bg),
                "m_w": int(m_w),
                "record": rec,
            }
            _write_atomic(path, payload)
            done += 1
            computed += 1
            elapsed_total = time.perf_counter() - wall0
            est_units = (elapsed_total / 3600.0) * A100_UNITS_PER_HOUR
            print(
                f"[{done}/{total}] {cid} seed={seed_index+1}/{args.n_seeds} "
                f"dt={rec['elapsed_sec']:.1f}s dip={rec['features']['dipole_cv']:.4f} "
                f"viol={rec['diamond_audit']['violations']} est_units={est_units:.2f}",
                flush=True,
            )

    elapsed_total = time.perf_counter() - wall0
    manifest = {
        "schema_version": "colab_a100_job2_manifest_v1",
        "tier": args.tier,
        "n_seeds": int(args.n_seeds),
        "n_bg": int(n_bg),
        "m_w": int(m_w),
        "completed_records": int(done),
        "newly_computed_records": int(computed),
        "elapsed_sec": float(elapsed_total),
        "estimated_colab_units": float((elapsed_total / 3600.0) * A100_UNITS_PER_HOUR),
        "checkpoint_dir": str(ckpt_dir),
    }
    _write_atomic(ckpt_dir.parent / "colab_manifest.json", manifest)
    print(
        f"[job2 DONE] tier={args.tier} completed={done}/{total} "
        f"new={computed} wall={elapsed_total/60.0:.1f}min "
        f"est_units={manifest['estimated_colab_units']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
