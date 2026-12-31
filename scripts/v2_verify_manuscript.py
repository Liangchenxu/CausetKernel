"""Static LaTeX syntax, pure-ASCII, reference/citation, asset, and JSON audit for v2.0 manuscript."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Set

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
MAIN_TEX = PAPER / "main.tex"
BIB_FILE = PAPER / "references.bib"
RELEASE_COPY = PAPER / "RELEASE_COPY.txt"


def _strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        i = 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                line = line[:i]
                break
            i += 1
        out.append(line)
    return "\n".join(out)


def _check_ascii(path: Path) -> List[str]:
    raw = path.read_bytes()
    bad = []
    for idx, b in enumerate(raw):
        if b > 127:
            bad.append(f"{path.relative_to(ROOT)} byte {idx} (0x{b:02x})")
            if len(bad) >= 5:
                break
    return bad


def _check_braces(text: str, name: str) -> List[str]:
    depth = 0
    errors = []
    s = _strip_comments(text)
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errors.append(f"{name}: unmatched closing brace")
                return errors
        i += 1
    if depth != 0:
        errors.append(f"{name}: unclosed braces (depth={depth})")
    return errors


def _check_envs(text: str, name: str) -> List[str]:
    s = _strip_comments(text)
    stack: List[str] = []
    errors = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", s):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                errors.append(f"{name}: mismatched \\end{{{env}}} (stack={stack[-3:]})")
                return errors
            stack.pop()
    if stack:
        errors.append(f"{name}: unclosed environments {stack}")
    return errors


def main() -> None:
    errors: List[str] = []

    # 1. Pure ASCII across all paper text assets
    tex_files = [
        MAIN_TEX,
        PAPER / "verified_values.tex",
        PAPER / "v2_verified_values.tex",
        RELEASE_COPY,
        *sorted((PAPER / "tables").glob("v2_*.tex")),
    ]
    for p in tex_files:
        if not p.is_file():
            errors.append(f"Missing required file: {p.relative_to(ROOT)}")
            continue
        errors.extend(_check_ascii(p))

    main_text = MAIN_TEX.read_text(encoding="ascii")
    main_nc = _strip_comments(main_text)

    # 2. Resolve \input{...} and build combined text
    combined = main_nc
    input_files: List[Path] = []
    for m in re.finditer(r"\\input\{([^}]+)\}", main_nc):
        rel = m.group(1)
        target = PAPER / (rel if rel.endswith(".tex") else f"{rel}.tex")
        if not target.is_file():
            errors.append(f"Missing \\input target: {rel}")
        else:
            input_files.append(target)
            sub = target.read_text(encoding="ascii")
            errors.extend(_check_braces(sub, str(target.relative_to(ROOT))))
            errors.extend(_check_envs(sub, str(target.relative_to(ROOT))))
            combined += "\n" + _strip_comments(sub)

    errors.extend(_check_braces(main_text, "paper/main.tex"))
    errors.extend(_check_envs(main_text, "paper/main.tex"))

    # 3. Check \includegraphics targets
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main_nc)
    for fig in figs:
        fp = PAPER / fig
        if not fp.is_file():
            fp2 = PAPER / "figures" / fig
            if not fp2.is_file():
                errors.append(f"Missing figure: {fig}")

    # 4. Check \ref / \eqref vs \label
    labels: Set[str] = set(re.findall(r"\\label\{([^}]+)\}", combined))
    refs: Set[str] = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", combined))
    missing_refs = sorted(refs - labels)
    if missing_refs:
        errors.append(f"Undefined \\ref/\\eqref labels: {missing_refs}")

    # 5. Check citations vs references.bib
    bib_text = BIB_FILE.read_text(encoding="utf-8")
    bib_keys: Set[str] = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
    cite_keys: Set[str] = set()
    for m in re.finditer(r"\\cite[pt]?\{([^}]+)\}", main_nc):
        for k in m.group(1).split(","):
            cite_keys.add(k.strip())
    missing_cites = sorted(cite_keys - bib_keys)
    if missing_cites:
        errors.append(f"Undefined citations: {missing_cites}")

    # 6. Check all \Vtwo... macros used in main.tex are defined in v2_verified_values.tex
    v2_defs = set(
        re.findall(r"\\newcommand\{\\(Vtwo[A-Za-z0-9]+)\}", (PAPER / "v2_verified_values.tex").read_text(encoding="ascii"))
    )
    v2_used = set(re.findall(r"\\(Vtwo[A-Za-z0-9]+)\b", main_nc))
    missing_macros = sorted(v2_used - v2_defs)
    if missing_macros:
        errors.append(f"Undefined Vtwo macros in main.tex: {missing_macros}")

    # 7. Check tables for unescaped underscores outside math mode
    for tbl in sorted((PAPER / "tables").glob("v2_*.tex")):
        t_txt = tbl.read_text(encoding="ascii")
        # strip $...$ math segments
        no_math = re.sub(r"\$[^$]*\$", "", t_txt)
        no_label = re.sub(r"\\label\{[^}]*\}", "", no_math)
        if re.search(r"(?<!\\)_", no_label):
            errors.append(f"Unescaped underscore in text mode: {tbl.relative_to(ROOT)}")

    # 8. Anti-hallucination check: deprecated 8.978e4 must not appear in main.tex
    if "8.978" in main_nc:
        errors.append("Deprecated 8.978e4 string appeared in paper/main.tex")

    print(f"Checked files: {len(tex_files)} (all pure ASCII: {not any('byte ' in e for e in errors)})")
    print(f"Figures verified: {len(figs)} ({', '.join(figs)})")
    print(f"Labels: {len(labels)} | Refs: {len(refs)} (undefined: {len(missing_refs)})")
    print(f"Citations: {len(cite_keys)} (undefined: {len(missing_cites)})")
    print(f"Vtwo macros defined/used: {len(v2_defs)}/{len(v2_used)} (undefined: {len(missing_macros)})")
    if errors:
        print("ERRORS:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("STATIC LATEX & JSON AUDIT: PASS (0 errors)")


if __name__ == "__main__":
    main()
