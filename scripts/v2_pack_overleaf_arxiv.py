"""Build and programmatically verify the self-contained Overleaf/arXiv v2.0 zip bundle."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT_ZIP = ROOT / "v2_outputs" / "CausetKernel_v2_Overleaf_arXiv.zip"
RELEASE_BBL = ROOT / "v2_outputs" / "release_v2" / "main.bbl"


def main() -> None:
    main_tex = PAPER / "main.tex"
    text = main_tex.read_text(encoding="ascii")
    # Collect exact referenced inputs and figures
    rel_files: List[str] = ["main.tex", "references.bib"]
    for m in re.finditer(r"\\input\{([^}]+)\}", text):
        rel = m.group(1)
        if not rel.endswith(".tex"):
            rel += ".tex"
        rel_files.append(rel)
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        rel_files.append(m.group(1))

    # Deduplicate preserving order and verify existence
    seen = set()
    ordered: List[str] = []
    for rel in rel_files:
        norm = rel.replace("\\", "/")
        if norm not in seen:
            seen.add(norm)
            full = PAPER / norm
            if not full.is_file():
                raise FileNotFoundError(f"Referenced paper asset missing: {norm}")
            ordered.append(norm)

    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    include_bbl = RELEASE_BBL.is_file()
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ordered:
            zf.write(PAPER / rel, arcname=rel)
        if include_bbl:
            zf.write(RELEASE_BBL, arcname="main.bbl")

    # Programmatic verification of zip contents
    expected = list(ordered) + (["main.bbl"] if include_bbl else [])
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        names = set(zf.namelist())
        missing = [rel for rel in expected if rel not in names]
        if missing:
            raise AssertionError(f"Missing files in zip: {missing}")
    print(f"Packed & verified: {OUT_ZIP.relative_to(ROOT)} ({len(expected)} files, {OUT_ZIP.stat().st_size} bytes)")
    for rel in expected:
        print(f"  - {rel}")


if __name__ == "__main__":
    main()
