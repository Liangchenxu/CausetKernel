"""Checkpointed Strong Schwarzschild continuum sweep for v2.

Each checkpoint is one independent replicate containing one M=0 control and
the five verified Strong radii.  The first four replicates are imported
read-only from the frozen v1 summary so the larger campaign is a strict
superset of the published 4-seed baseline.  New replicates use fresh,
non-overlapping deterministic seeds and are written atomically per seed.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp12b_closure_audit import (
    _schwarzschild_continuum_record,
    _schwarzschild_rho_bounds,
)
from scripts.exp12b_referee_extensions import (
    _choose_strong_r0,
)


OUT_DIR = ROOT / "v2_outputs" / "schwarzschild_continuum"
V1_SUMMARY = ROOT / "results" / "exp12b_closure_audit" / "summary.json"
N_BG = 20000
M_W = 4000
TAU_HALF = 3.1
FLAT_R0 = 4.0


def _finite(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            _finite(value, f"{path}/{key}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            _finite(value, f"{path}/{index}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"non-finite value at {path}: {obj}")


def _flat_seed(seed_index: int) -> int:
    if seed_index < 4:
        return 128000 + seed_index
    return 228000 + (seed_index - 4)


def _strong_seed(radius_index: int, seed_index: int) -> int:
    if seed_index < 4:
        return 128200 + radius_index * 10 + seed_index
    return 228200 + radius_index * 100 + (seed_index - 4)


def _record_valid(
    rec: Dict[str, Any], *, M: float, r0: float, seed: int,
) -> bool:
    audit = rec.get("diamond_audit", {})
    return bool(
        abs(float(rec.get("M", -1.0)) - float(M)) < 1.0e-15
        and abs(float(rec.get("r0", -1.0)) - float(r0)) < 1.0e-15
        and int(rec.get("seed", -1)) == int(seed)
        and abs(float(rec.get("tau_half", -1.0)) - TAU_HALF) < 1.0e-15
        and int(rec.get("N_bg", -1)) == N_BG
        and int(rec.get("M_w", -1)) == M_W
        and int(audit.get("checked", 0)) >= 200
        and int(audit.get("violations", 1)) == 0
        and all(math.isfinite(float(value)) for value in rec.get("features", {}).values())
    )


def _bundle_valid(bundle: Dict[str, Any], r0_values: Sequence[float]) -> bool:
    try:
        j = int(bundle["seed_index"])
        flat = bundle["flat_record"]
        strong = bundle["strong_records"]
        if not _record_valid(flat, M=0.0, r0=FLAT_R0, seed=_flat_seed(j)):
            return False
        if len(strong) != len(r0_values):
            return False
        for ri, (rec, r0) in enumerate(zip(strong, r0_values)):
            r_min = float(_schwarzschild_rho_bounds(1.0, float(r0), TAU_HALF)["r_min"])
            if r_min <= 2.2:
                return False
            if not _record_valid(
                rec, M=1.0, r0=float(r0), seed=_strong_seed(ri, j)
            ):
                return False
            if float(rec.get("r_min", 0.0)) <= 2.2:
                return False
        _finite(bundle)
        return True
    except (KeyError, TypeError, ValueError):
        return False


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    _finite(payload)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _import_v1_baselines(r0_values: Sequence[float], n_seeds: int) -> None:
    if n_seeds < 4 or not V1_SUMMARY.is_file():
        return
    summary = json.loads(V1_SUMMARY.read_text(encoding="utf-8"))
    flat_records = [
        copy.deepcopy(rec)
        for rec in summary["task2A_flat_controls"].get("records", [])
    ]
    flat_by_seed = {int(rec["seed"]): rec for rec in flat_records}
    strong_points = summary["task2A"]["strong"]["points"]
    for j in range(4):
        path = OUT_DIR / f"seed_{j:03d}.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if not _bundle_valid(existing, r0_values):
                raise AssertionError(f"invalid existing checkpoint: {path}")
            continue
        flat_seed = _flat_seed(j)
        flat = flat_by_seed.get(flat_seed)
        if flat is None:
            raise AssertionError(f"v1 flat seed missing: {flat_seed}")
        strong_records: List[Dict[str, Any]] = []
        for ri, r0 in enumerate(r0_values):
            point = next(
                p for p in strong_points
                if abs(float(p["r0"]) - float(r0)) < 1.0e-12
            )
            rec = next(
                copy.deepcopy(item) for item in point["records"]
                if int(item["seed"]) == _strong_seed(ri, j)
            )
            r_min = float(_schwarzschild_rho_bounds(1.0, float(r0), TAU_HALF)["r_min"])
            rec["r_min"] = r_min
            rec["r_min_gate_pass"] = bool(r_min > 2.2)
            strong_records.append(rec)
        bundle = {
            "schema_version": "v2_schwarzschild_seed_v1",
            "seed_index": int(j),
            "provenance": "v1_frozen_import",
            "seed_schedule": {
                "flat": flat_seed,
                "strong": [_strong_seed(ri, j) for ri in range(len(r0_values))],
            },
            "config": {
                "N_bg": N_BG, "M_w": M_W, "tau_half": TAU_HALF,
                "flat_r0": FLAT_R0, "strong_r0_values": list(r0_values),
            },
            "flat_record": flat,
            "strong_records": strong_records,
            "elapsed_sec": float(sum(
                [float(flat.get("elapsed_sec", 0.0))]
                + [float(rec.get("elapsed_sec", 0.0)) for rec in strong_records]
            )),
        }
        if not _bundle_valid(bundle, r0_values):
            raise AssertionError(f"invalid v1-imported bundle: {path}")
        _write_json_atomic(path, bundle)
        print(f"imported v1 baseline seed_index={j} -> {path.name}", flush=True)


def _compute_bundle(
    seed_index: int, r0_values: Sequence[float], r_min_values: Sequence[float],
) -> Dict[str, Any]:
    wall0 = time.perf_counter()
    flat_seed = _flat_seed(seed_index)
    print(
        f"[seed {seed_index}] M=0 floor seed={flat_seed} (N_bg={N_BG}, M_w={M_W})",
        flush=True,
    )
    flat = _schwarzschild_continuum_record(
        FLAT_R0, TAU_HALF, flat_seed, N_bg=N_BG, M_w=M_W, M=0.0
    )
    print(f"[seed {seed_index}] M=0 complete elapsed={flat['elapsed_sec']:.1f}s", flush=True)
    strong_records: List[Dict[str, Any]] = []
    for ri, (r0, r_min) in enumerate(zip(r0_values, r_min_values)):
        if r_min <= 2.2:
            raise AssertionError(f"r_min gate failed for r0={r0}: {r_min}")
        seed = _strong_seed(ri, seed_index)
        print(
            f"[seed {seed_index}] Strong {ri+1}/{len(r0_values)} "
            f"r0={r0:.2f} seed={seed} r_min={r_min:.4f}",
            flush=True,
        )
        rec = _schwarzschild_continuum_record(
            float(r0), TAU_HALF, seed, N_bg=N_BG, M_w=M_W, M=1.0
        )
        rec["r_min"] = float(r_min)
        rec["r_min_gate_pass"] = bool(r_min > 2.2)
        strong_records.append(rec)
        print(
            f"[seed {seed_index}] r0={r0:.2f} complete "
            f"elapsed={rec['elapsed_sec']:.1f}s violations="
            f"{rec['diamond_audit']['violations']}",
            flush=True,
        )
    bundle = {
        "schema_version": "v2_schwarzschild_seed_v1",
        "seed_index": int(seed_index),
        "provenance": "v2_computed",
        "seed_schedule": {
            "flat": flat_seed,
            "strong": [_strong_seed(ri, seed_index) for ri in range(len(r0_values))],
        },
        "config": {
            "N_bg": N_BG, "M_w": M_W, "tau_half": TAU_HALF,
            "flat_r0": FLAT_R0, "strong_r0_values": list(r0_values),
        },
        "flat_record": flat,
        "strong_records": strong_records,
        "elapsed_sec": float(time.perf_counter() - wall0),
    }
    if not _bundle_valid(bundle, r0_values):
        raise AssertionError(f"new bundle failed validation: seed_index={seed_index}")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=16)
    parser.add_argument(
        "--limit-new", type=int, default=None,
        help="Stop after computing this many new (non-checkpointed) seed bundles",
    )
    args = parser.parse_args()
    if args.n_seeds < 4:
        raise ValueError("--n-seeds must be at least 4")
    if not torch.cuda.is_available():
        raise RuntimeError("Strong Schwarzschild continuum requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    r0_values, selection = _choose_strong_r0()
    r_min_values = [
        float(_schwarzschild_rho_bounds(1.0, float(r0), TAU_HALF)["r_min"])
        for r0 in r0_values
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _import_v1_baselines(r0_values, args.n_seeds)

    new_done = 0
    for j in range(args.n_seeds):
        path = OUT_DIR / f"seed_{j:03d}.json"
        if path.exists():
            bundle = json.loads(path.read_text(encoding="utf-8"))
            if not _bundle_valid(bundle, r0_values):
                raise AssertionError(f"invalid checkpoint: {path}")
            print(
                f"resume seed_index={j} provenance={bundle['provenance']} "
                f"elapsed={bundle['elapsed_sec']:.1f}s",
                flush=True,
            )
            continue
        if args.limit_new is not None and new_done >= args.limit_new:
            break
        bundle = _compute_bundle(j, r0_values, r_min_values)
        _write_json_atomic(path, bundle)
        new_done += 1
        print(
            f"checkpoint saved: {path.relative_to(ROOT)} "
            f"elapsed={bundle['elapsed_sec']:.1f}s",
            flush=True,
        )
    completed = sum(
        (OUT_DIR / f"seed_{j:03d}.json").is_file()
        for j in range(args.n_seeds)
    )
    print(
        f"Strong continuum status: {completed}/{args.n_seeds} seed bundles complete; "
        f"selection_fallback={selection['used_fallback']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
