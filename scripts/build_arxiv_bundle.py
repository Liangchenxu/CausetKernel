"""Build a deterministic arXiv/Overleaf source bundle after paper verification."""

from __future__ import annotations

import gzip
import hashlib
import io
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUTPUT = PAPER / "arxiv_submission.tar.gz"
VERIFY = ROOT / "scripts" / "verify_paper_numbers.py"

FIGURE_NAMES = (
    "fig1_waist_ellipsoid_collapse.pdf",
    "fig2_petrov_kasner_j3.pdf",
    "fig3_schwarzschild_tidal_law.pdf",
    "fig4_boost_and_conformal_decoding.pdf",
    "fig5_baselines_and_ablation.pdf",
)


def _sources() -> List[Tuple[Path, str]]:
    items: List[Tuple[Path, str]] = [
        (PAPER / "main.tex", "main.tex"),
        (PAPER / "references.bib", "references.bib"),
        (PAPER / "verified_values.tex", "verified_values.tex"),
    ]
    items.extend((PAPER / "figures" / name, f"figures/{name}") for name in FIGURE_NAMES)
    for path, arcname in items:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"missing or empty bundle input: {path}")
    return items


def _deterministic_tar(items: List[Tuple[Path, str]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for path, arcname in items:
            data = path.read_bytes()
            info = tarfile.TarInfo(arcname)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _write_gzip(payload: bytes, target: Path) -> None:
    with target.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            gz.write(payload)


def _audit_archive(target: Path, expected: List[str]) -> None:
    with tarfile.open(target, mode="r:gz") as archive:
        names = archive.getnames()
    if names != expected:
        raise AssertionError(f"unexpected archive members: {names}")
    for name in names:
        if name.startswith("/") or ".." in Path(name).parts:
            raise AssertionError(f"unsafe archive path: {name}")


def main() -> None:
    subprocess.run([sys.executable, "-u", str(VERIFY)], cwd=ROOT, check=True)
    items = _sources()
    payload = _deterministic_tar(items)
    _write_gzip(payload, OUTPUT)
    expected_names = [arcname for _, arcname in items]
    _audit_archive(OUTPUT, expected_names)
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    print(f"bundle: {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size} bytes)")
    print(f"sha256: {digest}")
    for path, arcname in items:
        print(f"  {arcname} <- {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
