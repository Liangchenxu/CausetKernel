"""Exp 01 — Baseline signatures of discrete causal universes.

Runs three universe generators (2D Minkowski, 4D Minkowski, 3-layer
Kleitman-Rothschild monster) at N = 2000 and N = 4000 over five seeds,
computes the GPU causal observables (ordered fraction, Myrheim-Meyer
dimension, causal-interval abundance spectrum, Benincasa-Dowker kernels),
writes ``results/exp01_baseline/summary.json`` and the 300-DPI two-panel
figure ``results/exp01_baseline/interval_spectrum_and_bd.png``, prints a
summary table, and appends the core numbers to ``RESEARCH_LOG.md``.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.observables import MAX_K, analyze_universe
from src.sprinkling import (
    generate_kr_poset,
    sprinkle_minkowski_2d,
    sprinkle_minkowski_4d,
)

SEEDS = [42, 43, 44, 45, 46]
SIZES = [2000, 4000]
UNIVERSES = ["minkowski_2d", "minkowski_4d", "kr_monster"]
OUT_DIR = ROOT / "results" / "exp01_baseline"
LOG_PATH = ROOT / "RESEARCH_LOG.md"
LOG_MARKER = "<!-- EXP01_RESULTS -->"

LABELS = {
    "minkowski_2d": "Minkowski 2D",
    "minkowski_4d": "Minkowski 4D",
    "kr_monster": "KR monster",
}
COLORS = {
    "minkowski_2d": "#1f77b4",
    "minkowski_4d": "#2ca02c",
    "kr_monster": "#d62728",
}

SCALAR_METRICS = [
    "gen_time_s",
    "gpu_time_s",
    "chi",
    "d_mm",
    "K_2D",
    "K_2D_over_N",
    "r2d_mean",
    "r2d_std",
    "K_4D",
    "K_4D_over_N",
    "r4d_mean",
    "r4d_std",
]


def generate(universe: str, N: int, seed: int) -> np.ndarray:
    if universe == "minkowski_2d":
        return sprinkle_minkowski_2d(N, seed)
    if universe == "minkowski_4d":
        return sprinkle_minkowski_4d(N, seed)
    if universe == "kr_monster":
        return generate_kr_poset(N, seed)
    raise ValueError(f"unknown universe: {universe}")


def aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Group records by (universe, N) and compute mean/std over seeds."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault(f"{rec['universe']}|N={rec['N']}", []).append(rec)
    out: Dict[str, Any] = {}
    for key, recs in groups.items():
        agg: Dict[str, Any] = {
            "universe": recs[0]["universe"],
            "N": recs[0]["N"],
            "n_runs": len(recs),
        }
        for metric in SCALAR_METRICS:
            vals = np.array([r[metric] for r in recs], dtype=np.float64)
            agg[metric] = {
                "mean": float(np.nanmean(vals)),
                "std": float(np.nanstd(vals)),
            }
        spec = np.array([r["N_k_over_N"] for r in recs], dtype=np.float64)
        agg["N_k_over_N"] = {
            "mean": [float(x) for x in np.nanmean(spec, axis=0)],
            "std": [float(x) for x in np.nanstd(spec, axis=0)],
        }
        out[key] = agg
    return out


def _ms(agg: Dict[str, Any], key: str, nd: int = 4) -> str:
    return f"{agg[key]['mean']:.{nd}f}±{agg[key]['std']:.{nd}f}"


def _ms_nk(agg: Dict[str, Any], k: int, nd: int = 4) -> str:
    return (
        f"{agg['N_k_over_N']['mean'][k]:.{nd}f}"
        f"±{agg['N_k_over_N']['std'][k]:.{nd}f}"
    )


def table_rows(aggregates: Dict[str, Any]) -> List[List[str]]:
    rows = []
    for N in SIZES:
        for universe in UNIVERSES:
            agg = aggregates[f"{universe}|N={N}"]
            rows.append(
                [
                    universe,
                    str(N),
                    _ms(agg, "gpu_time_s", 3),
                    _ms(agg, "chi", 4),
                    _ms(agg, "d_mm", 4),
                    _ms_nk(agg, 0, 4),
                    _ms_nk(agg, 1, 4),
                    _ms_nk(agg, 2, 4),
                    _ms_nk(agg, 3, 4),
                    _ms(agg, "K_2D_over_N", 4),
                    _ms(agg, "K_4D_over_N", 4),
                    _ms(agg, "r2d_std", 4),
                    _ms(agg, "r4d_std", 4),
                ]
            )
    return rows


def print_table(aggregates: Dict[str, Any]) -> str:
    header = [
        "universe",
        "N",
        "GPU(s)",
        "chi",
        "d_MM",
        "N0/N",
        "N1/N",
        "N2/N",
        "N3/N",
        "K2D/N",
        "K4D/N",
        "std r2D",
        "std r4D",
    ]
    rows = table_rows(aggregates)
    widths = [max(len(header[j]), *(len(r[j]) for r in rows)) for j in range(len(header))]
    line = " | ".join(h.ljust(w) for h, w in zip(header, widths))
    sep = "-+-".join("-" * w for w in widths)
    lines = [line, sep]
    lines += [" | ".join(c.ljust(w) for c, w in zip(row, widths)) for row in rows]
    text = "\n".join(lines)
    print("\n=== Exp 01 summary (mean±std over seeds) ===")
    print(text)
    return text


def _annotate_bars(ax, bars, fmt: str = "{:.3f}") -> None:
    for rect in bars:
        h = rect.get_height()
        ax.annotate(
            fmt.format(h),
            (rect.get_x() + rect.get_width() / 2.0, h),
            textcoords="offset points",
            xytext=(0, 4 if h >= 0 else -10),
            ha="center",
            fontsize=7.0,
        )


def plot_results(aggregates: Dict[str, Any], path: Path) -> None:
    """Two-panel 300-DPI figure at N = 4000."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=300)
    k = np.arange(MAX_K + 1)

    # Left: normalized interval abundance spectrum, log-y, mean +/- std over seeds.
    for universe in UNIVERSES:
        agg = aggregates[f"{universe}|N=4000"]
        mean = np.asarray(agg["N_k_over_N"]["mean"])
        std = np.asarray(agg["N_k_over_N"]["std"])
        pos = mean > 0
        color = COLORS[universe]
        ax1.plot(
            k[pos], mean[pos], "-o", ms=3.5, lw=1.4, color=color, label=LABELS[universe]
        )
        lo = np.clip(mean - std, 1e-12, None)
        hi = mean + std
        ax1.fill_between(k[pos], lo[pos], hi[pos], color=color, alpha=0.18, lw=0)
    ax1.set_yscale("log")
    ax1.set_xlabel("causal interval size  k")
    ax1.set_ylabel(r"$N_k / N$")
    ax1.set_title("Causal-interval abundance spectrum (N = 4000)")
    ax1.set_xlim(0, MAX_K)
    ax1.grid(True, which="major", alpha=0.3)
    ax1.legend(fontsize=9)

    # Right: Myrheim-Meyer dimension vs BD kernel response per node.
    x = np.arange(len(UNIVERSES))
    width = 0.26
    dmm_mean = np.array([aggregates[f"{u}|N=4000"]["d_mm"]["mean"] for u in UNIVERSES])
    dmm_std = np.array([aggregates[f"{u}|N=4000"]["d_mm"]["std"] for u in UNIVERSES])
    k2_mean = np.array([aggregates[f"{u}|N=4000"]["K_2D_over_N"]["mean"] for u in UNIVERSES])
    k2_std = np.array([aggregates[f"{u}|N=4000"]["K_2D_over_N"]["std"] for u in UNIVERSES])
    k4_mean = np.array([aggregates[f"{u}|N=4000"]["K_4D_over_N"]["mean"] for u in UNIVERSES])
    k4_std = np.array([aggregates[f"{u}|N=4000"]["K_4D_over_N"]["std"] for u in UNIVERSES])

    b_dmm = ax2.bar(
        x - width, dmm_mean, width, yerr=dmm_std, capsize=3,
        color="#4c72b0", label=r"$d_{\mathrm{MM}}$ (left axis)",
    )
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([LABELS[u] for u in UNIVERSES])
    ax2.set_ylabel(r"$d_{\mathrm{MM}}$", color="#4c72b0")
    ax2.set_title("Myrheim-Meyer dimension vs BD kernel per node (N = 4000)")
    _annotate_bars(ax2, b_dmm, "{:.3f}")

    ax2b = ax2.twinx()
    b_k2 = ax2b.bar(
        x, k2_mean, width, yerr=k2_std, capsize=3,
        color="#dd8452", label=r"$K_{2D}/N$ (right axis)",
    )
    b_k4 = ax2b.bar(
        x + width, k4_mean, width, yerr=k4_std, capsize=3,
        color="#55a868", label=r"$K_{4D}/N$ (right axis)",
    )
    ax2b.set_ylabel(r"$K/N$  (BD kernel per node)")
    _annotate_bars(ax2b, b_k2, "{:.3f}")
    _annotate_bars(ax2b, b_k4, "{:.3f}")

    handles = [b_dmm, b_k2, b_k4]
    ax2.legend(handles, [h.get_label() for h in handles], loc="best", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def markdown_table(aggregates: Dict[str, Any]) -> str:
    header = [
        "Universe", "N", "GPU (s)", "χ", "d_MM",
        "N0/N", "N1/N", "N2/N", "N3/N",
        "K2D/N", "K4D/N", "std r2D", "std r4D",
    ]
    rows = table_rows(aggregates)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def observation_text(aggregates: Dict[str, Any]) -> str:
    parts = []
    for universe in UNIVERSES:
        a = aggregates[f"{universe}|N=4000"]
        parts.append(
            f"- {LABELS[universe]} (N=4000): χ={a['chi']['mean']:.4f}, "
            f"d_MM={a['d_mm']['mean']:.3f}, K_2D/N={a['K_2D_over_N']['mean']:.4f}, "
            f"K_4D/N={a['K_4D_over_N']['mean']:.4f}, "
            f"std(r_2D)={a['r2d_std']['mean']:.3f}, std(r_4D)={a['r4d_std']['mean']:.3f}"
        )
    return "\n".join(parts)


def update_research_log(
    aggregates: Dict[str, Any], summary_path: Path, figure_path: Path
) -> None:
    text = (
        LOG_PATH.read_text(encoding="utf-8")
        if LOG_PATH.exists()
        else "# CausetKernel — Research Log\n"
    )
    text = text.replace(
        "> 状态：进行中（占位记录，运行结束后自动追加结果）", "> 状态：已完成"
    )
    if LOG_MARKER in text:
        text = text.split(LOG_MARKER)[0].rstrip() + "\n\n"
    section = "\n".join(
        [
            LOG_MARKER,
            "#### Exp 01 结果（自动追加）",
            "",
            f"- 原始数据：`{summary_path.relative_to(ROOT).as_posix()}`",
            f"- 图片：`{figure_path.relative_to(ROOT).as_posix()}`",
            "",
            markdown_table(aggregates),
            "",
            "**核心数据（N=4000，5 种子均值）**",
            "",
            observation_text(aggregates),
            "",
        ]
    )
    LOG_PATH.write_text(text.rstrip() + "\n\n" + section, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"device: {device_name} | torch {torch.__version__} | cuda {torch.version.cuda}")

    records: List[Dict[str, Any]] = []
    for universe in UNIVERSES:
        for N in SIZES:
            for seed in SEEDS:
                t0 = time.perf_counter()
                C = generate(universe, N, seed)
                gen_s = time.perf_counter() - t0
                if device == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                res = analyze_universe(C, device=device)
                if device == "cuda":
                    torch.cuda.synchronize()
                gpu_s = time.perf_counter() - t1

                rec = {
                    "universe": universe,
                    "N": N,
                    "seed": seed,
                    "gen_time_s": float(gen_s),
                    "gpu_time_s": float(gpu_s),
                    "chi": res["chi"],
                    "d_mm": res["d_mm"],
                    "d_mm_ok": res["d_mm_ok"],
                    "n_relations": res["n_relations"],
                    "N_k": res["N_k"],
                    "N_k_over_N": [x / N for x in res["N_k"]],
                    "spectrum_overflow": res["spectrum_overflow"],
                    "K_2D": res["K_2D"],
                    "K_2D_over_N": res["K_2D"] / N,
                    "r2d_mean": res["r2d_mean"],
                    "r2d_std": res["r2d_std"],
                    "K_4D": res["K_4D"],
                    "K_4D_over_N": res["K_4D"] / N,
                    "r4d_mean": res["r4d_mean"],
                    "r4d_std": res["r4d_std"],
                }
                records.append(rec)
                print(
                    f"  done {universe:13s} N={N:5d} seed={seed} "
                    f"gen={gen_s:6.3f}s gpu={gpu_s:6.3f}s "
                    f"chi={res['chi']:.4f} d_MM={res['d_mm']:.3f}"
                )
                del C

    aggregates = aggregate(records)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0

    summary_path = OUT_DIR / "summary.json"
    payload = {
        "experiment": "exp01_baseline",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": device_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "seeds": SEEDS,
        "sizes": SIZES,
        "universes": UNIVERSES,
        "max_k": MAX_K,
        "peak_gpu_memory_gb": float(peak_gb),
        "records": records,
        "aggregates": aggregates,
    }
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    figure_path = OUT_DIR / "interval_spectrum_and_bd.png"
    plot_results(aggregates, figure_path)
    print_table(aggregates)
    update_research_log(aggregates, summary_path, figure_path)
    print(f"\nsaved: {summary_path}")
    print(f"saved: {figure_path}")
    print(f"log updated: {LOG_PATH}")


if __name__ == "__main__":
    main()
