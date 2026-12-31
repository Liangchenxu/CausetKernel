"""Validate and merge Colab A100 outputs into local v2_outputs/ cleanly.

Checks every imported JSON for:
- strict finiteness (no NaN/Inf)
- 0 diamond boundary violations on every mixed_curvature_prod checkpoint
- schema compatibility before copying into v2_outputs/mixed_curvature_prod/
  and v2_outputs/colab_a100/

Optional ``--run-stage-b`` triggers local summary aggregation, report rendering,
and figure/table generation immediately after merge.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

PACK_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACK_DIR.parent
LOCAL_MIXED_PROD = REPO_ROOT / "v2_outputs" / "mixed_curvature_prod"
LOCAL_COLAB_OUT = REPO_ROOT / "v2_outputs" / "colab_a100"
PYTHON_EXE = Path(r"D:\miniconda\envs\causet\python.exe")


def _finite(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _finite(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _finite(v, f"{path}/{i}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"Non-finite value at {path}: {obj}")


def _validate_mixed_checkpoint(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    _finite(data, str(path.name))
    rec = data["record"]
    viol = int(rec["diamond_audit"]["violations"])
    if viol != 0:
        raise AssertionError(f"Diamond boundary violations={viol} in {path}")
    if data.get("schema_version") != "v2_mixed_curvature_record_v2":
        raise AssertionError(f"Unexpected schema_version in {path}: {data.get('schema_version')}")


def _import_tree(src_root: Path) -> None:
    # 1. Import Tier Standard mixed_curvature_prod checkpoints
    src_mixed = src_root / "mixed_curvature_prod" / "checkpoints"
    if src_mixed.is_dir():
        dst_mixed = LOCAL_MIXED_PROD / "checkpoints"
        dst_mixed.mkdir(parents=True, exist_ok=True)
        imported = 0
        skipped = 0
        for f in sorted(src_mixed.glob("*.json")):
            _validate_mixed_checkpoint(f)
            dst = dst_mixed / f.name
            if dst.is_file():
                skipped += 1
                continue
            shutil.copy2(f, dst)
            imported += 1
        total_now = len(list(dst_mixed.glob("*.json")))
        print(
            f"[import mixed_curvature_prod] imported={imported} existing_kept={skipped} "
            f"total_checkpoints={total_now}/88",
            flush=True,
        )

    # 2. Import Tier High mixed_curvature_high (if present)
    src_high = src_root / "mixed_curvature_high"
    if src_high.is_dir():
        for f in sorted((src_high / "checkpoints").glob("*.json")):
            _validate_mixed_checkpoint(f)
        dst_high = LOCAL_COLAB_OUT / "mixed_curvature_high"
        shutil.copytree(src_high, dst_high, dirs_exist_ok=True)
        cnt = len(list((dst_high / "checkpoints").glob("*.json")))
        print(f"[import mixed_curvature_high] merged checkpoints={cnt} -> {dst_high}", flush=True)

    # 3. Import Job 1 weak_wave_a100 (Round 1), sprint30k (Round 2), and apex_a100 (Apex)
    for sub in ("weak_wave_a100", "weak_wave_a100_sprint30k", "apex_a100"):
        src_ww = src_root / sub
        if src_ww.is_dir():
            for f in sorted(src_ww.rglob("*.json")):
                _finite(json.loads(f.read_text(encoding="utf-8")), str(f.name))
            dst_ww = LOCAL_COLAB_OUT / sub
            shutil.copytree(src_ww, dst_ww, dirs_exist_ok=True)
            cnt = len(list((dst_ww / "checkpoints").glob("*.json"))) if (dst_ww / "checkpoints").is_dir() else 0
            print(f"[import {sub}] verified & merged (checkpoints={cnt}) -> {dst_ww}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=str, help="Path to colab_a100_results.zip or extracted directory")
    parser.add_argument("--run-stage-b", action="store_true", help="Rebuild local summary, reports, figures, and tables")
    args = parser.parse_args()

    src = Path(args.source).resolve()
    if src.is_file() and src.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(src, "r") as zf:
                zf.extractall(tmp)
            _import_tree(Path(tmp))
    elif src.is_dir():
        _import_tree(src)
    else:
        raise FileNotFoundError(f"Invalid source path: {src}")

    if args.run_stage_b:
        py = str(PYTHON_EXE) if PYTHON_EXE.is_file() else sys.executable
        env = dict(**__import__("os").environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        cmds = [
            [py, "-u", "scripts/v2_mixed_curvature_audit.py", "--preset", "production", "--n-seeds", "8", "--n-bg", "10000", "--m-w", "2000"],
            [py, "-u", "scripts/v2_render_step2_report.py"],
            [py, "-u", "scripts/v2_make_figures_and_tables.py"],
        ]
        for cmd in cmds:
            print("[stage-b]", " ".join(cmd), flush=True)
            subprocess.check_call(cmd, cwd=str(REPO_ROOT), env=env)
        print("[stage-b DONE] All local summaries, reports, figures, and tables updated.", flush=True)


if __name__ == "__main__":
    main()
