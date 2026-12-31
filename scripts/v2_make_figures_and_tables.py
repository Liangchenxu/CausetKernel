"""Generate v2 publication figures and embeddable LaTeX tables from finalized JSON."""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "v2_outputs"
FIG_DIR = ROOT / "v2_reports" / "figures"
TABLE_DIR = ROOT / "v2_reports" / "tables"
OPTICAL_PATH = OUTPUTS / "mixed_curvature_prod" / "optical_check.json"
WEAK_PATH = OUTPUTS / "weak_wave_v2" / "summary.json"
SCHW_PATH = OUTPUTS / "schwarzschild_continuum" / "summary.json"


FIG_METADATA_COMMON = {
    "Author": "Chenxu Liang",
    "Subject": "CausetKernel v2 publication figure generated from finalized JSON",
    "Creator": "CausetKernel scripts/v2_make_figures_and_tables.py",
}
FIG_METADATA_PDF = {
    **FIG_METADATA_COMMON,
    "CreationDate": datetime.datetime(2026, 12, 30, 0, 0, 0, tzinfo=datetime.timezone.utc),
    "ModDate": datetime.datetime(2026, 12, 30, 0, 0, 0, tzinfo=datetime.timezone.utc),
}


def _load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _save(fig: plt.Figure, stem: str, title: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf = FIG_DIR / f"{stem}.pdf"
    png = FIG_DIR / f"{stem}.png"
    metadata = {**FIG_METADATA_COMMON, "Title": title}
    fig.savefig(pdf, format="pdf", bbox_inches="tight", metadata={
        **FIG_METADATA_PDF, "Title": title,
    })
    fig.savefig(png, format="png", dpi=300, bbox_inches="tight", metadata=metadata)
    plt.close(fig)


def _pending_figure(stem: str, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12,
            bbox={"boxstyle": "round,pad=0.6", "fc": "#f3f3f3", "ec": "#777777"})
    ax.set_title(title)
    _save(fig, stem, title)


def _style(ax: plt.Axes) -> None:
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _ppwave_cv(omega: float) -> float:
    if abs(omega) < 1.0e-12:
        return 0.0
    half = 0.5 * omega
    axes = np.array([math.tan(half) / half, 1.0, math.tanh(half) / half])
    return float(np.std(axes) / np.mean(axes))


def _num(value: Any, digits: int = 4) -> str:
    return f"{float(value):.{digits}g}"


def make_optical_figure(optical: Optional[Dict[str, Any]]) -> None:
    stem = "fig_v2_optical_nonvacuum"
    title = "Deterministic optical waist geometry for non-vacuum spherical metrics"
    if optical is None:
        _pending_figure(stem, title, "PENDING: optical_check.json not available")
        return
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.2})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ax0, ax1 = axes

    for r0, color, marker in ((3.2, "#1f77b4", "o"), (4.0, "#d62728", "s")):
        rows = sorted(
            [r for r in optical["sds_rows"] if abs(float(r["r0"]) - r0) < 1e-9],
            key=lambda r: float(r["Lambda"]),
        )
        xs = np.asarray([r["Lambda"] for r in rows], dtype=float)
        ys = 100.0 * np.asarray([r["relative_to_Lambda0"] for r in rows], dtype=float)
        ax0.plot(xs, ys, marker=marker, color=color, lw=1.5, ms=5.5,
                 label=rf"SdS $r_0={r0:.1f}$")
    ax0.axhline(0.0, color="#444444", ls="--", lw=0.9)
    ax0.set_xlabel(r"$\Lambda$")
    ax0.set_ylabel("Relative drift of $\\mathrm{CV}_{\\mathrm{geom}}^{\\mathrm{opt}}$ (%)")
    ax0.set_title("(a) SdS: fixed $M=1$, scan $\\Lambda$")
    ax0.legend(frameon=False, fontsize=8.2)
    _style(ax0)

    rn = optical["rn_rows"]
    colors = {"1.0": "#2ca02c", "optical": "#ff7f0e", "4_over_3": "#9467bd"}
    cq = {
        "1.0": 1.0,
        "optical": float(optical["rn_effective_cQ"]["best"]["cQ"]),
        "4_over_3": 4.0 / 3.0,
    }
    alpha = float(optical["rn_effective_cQ"]["best"]["alpha"])
    beta = float(optical["rn_effective_cQ"]["best"]["beta"])
    q_grid = np.linspace(0.0, 0.95, 160)
    for r0, ls in ((3.2, "-"), (4.0, "--")):
        for key, value in cq.items():
            y_ref = alpha + beta * (1.0 / r0 ** 3 - value * q_grid ** 2 / r0 ** 4)
            ax1.plot(q_grid, y_ref, color=colors[key], ls=ls, lw=1.2, alpha=0.9)
        rows = sorted(
            [r for r in rn if abs(float(r["r0"]) - r0) < 1e-9],
            key=lambda r: float(r["Q_over_M"]),
        )
        ax1.scatter(
            [r["Q_over_M"] for r in rows], [r["cv_geom_opt"] for r in rows],
            s=46 if r0 == 3.2 else 38,
            marker="o" if r0 == 3.2 else "s",
            facecolors="black" if r0 == 3.2 else "white",
            edgecolors="black", zorder=5,
        )
    ax1.set_xlabel(r"$Q/M$")
    ax1.set_ylabel(r"$\mathrm{CV}_{\mathrm{geom}}^{\mathrm{opt}}$")
    ax1.set_title("(b) RN: $r_0=3.2$ solid, $r_0=4.0$ dashed")
    handles = [
        Line2D([], [], marker="o", ls="", color="black", label=r"data $r_0=3.2$"),
        Line2D([], [], marker="s", ls="", mfc="white", mec="black", color="black", label=r"data $r_0=4.0$"),
        Line2D([], [], color=colors["1.0"], lw=1.3, label=r"$c_Q=1.0$"),
        Line2D([], [], color=colors["optical"], lw=1.3, label=rf"$c_Q={cq['optical']:.3f}$"),
        Line2D([], [], color=colors["4_over_3"], lw=1.3, label=r"$c_Q=4/3$"),
    ]
    ax1.legend(handles=handles, frameon=False, fontsize=7.7, loc="lower left")
    _style(ax1)
    fig.suptitle(title, fontsize=12.3, fontweight="bold")
    fig.tight_layout()
    _save(fig, stem, title)


def make_weak_figure(weak: Optional[Dict[str, Any]]) -> None:
    stem = "fig_v2_weak_wave_closure"
    title = "Weak-wave quadrature closure and sample-budget scaling"
    if weak is None:
        _pending_figure(stem, title, "PENDING: weak_wave_v2/summary.json not available")
        return
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.2})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ax0, ax1 = axes

    floor_fit = weak["honest_budgets"]["B_quadrature_corrected_centered_dipole"]["floor_fit"]
    if isinstance(floor_fit, dict):
        n_eval = int(weak["config"]["weak_n"])
        floor = float(floor_fit["c"]) * n_eval ** (-float(floor_fit["alpha"]))
    else:
        floor = float(floor_fit)
    eta = float(weak["config"]["eta_jac_linear"])
    omega_grid = np.linspace(0.0, 0.62, 240)
    pred = np.asarray([
        math.sqrt(floor * floor + (eta * _ppwave_cv(float(w))) ** 2) - floor
        for w in omega_grid
    ])
    ax0.plot(omega_grid, pred, color="#1f77b4", lw=1.6, label="quadrature prediction")
    measured = weak.get("weak_points", [])
    xs = np.asarray([row["omega"] for row in measured], dtype=float)
    ys = np.asarray([row["raw_mean_diff"]["estimate"] for row in measured], dtype=float)
    cis = np.asarray([row["raw_mean_diff"]["ci95"] for row in measured], dtype=float)
    yerr = np.vstack([ys - cis[:, 0], cis[:, 1] - ys])
    ax0.errorbar(xs, ys, yerr=yerr, fmt="o", capsize=3.0, color="#d62728",
                 ms=5.5, label="measured raw Diff (95% CI)")
    ax0.axhline(0.0, color="#444444", ls=":", lw=0.8)
    ax0.set_xlabel(r"$\omega$")
    ax0.set_ylabel(r"$\mathbb{E}[d_{\mathrm{dipole}}]-f(n)$")
    ax0.set_title(r"(a) Orthogonal floor closure at $n=15000$")
    ax0.legend(frameon=False, fontsize=8.0)
    _style(ax0)

    hb = weak["honest_budgets"]
    categories = ["v1 published", "B quadrature", "C Delta_I2", "old naive\n(DEPRECATED)"]
    single = [
        hb["A_v1_raw_floor"]["v1_published"]["single_diamond_N_req"],
        hb["B_quadrature_corrected_centered_dipole"]["single_diamond"]["N_per_diamond"],
        hb["C_unbiased_delta_I2"]["budget"]["single_diamond_N_req"],
        weak["deprecated_linear_budgets"]["budgets"]["raw_centered_dipole"]["single_diamond_N_req"],
    ]
    total = [
        hb["A_v1_raw_floor"]["v1_published"]["ensemble_total_elements"],
        hb["B_quadrature_corrected_centered_dipole"]["ensemble"]["total_elements"],
        hb["C_unbiased_delta_I2"]["budget"]["ensemble_total_elements"],
        weak["deprecated_linear_budgets"]["budgets"]["raw_centered_dipole"]["ensemble_total_elements"],
    ]
    x = np.arange(len(categories))
    width = 0.34
    bars_s = ax1.bar(x - width / 2, single, width, color="#4c78a8", label="single large diamond")
    bars_k = ax1.bar(x + width / 2, total, width, color="#f58518", label=r"$K=8$ total")
    bars_k[-1].set_hatch("///")
    bars_k[-1].set_color("#9e9e9e")
    bars_s[-1].set_hatch("///")
    bars_s[-1].set_color("#bdbdbd")
    v1_total = float(
        hb["A_v1_raw_floor"]["v1_published"]["ensemble_total_elements"]
    )
    ax1.axhline(
        v1_total, color="#4c78a8", ls="-.", lw=1.0, alpha=0.85,
        label=rf"v1 published $K=8$: {v1_total:.3g}",
    )
    ax1.axhline(1.0e8, color="#d62728", ls="--", lw=1.2, label=r"Ibrahim--Bombelli $\mathcal{O}(10^8)$")
    ax1.text(
        0.015, 0.98,
        r"Scaling reversal ($\gamma>0.5$):" + "\n" + r"one large diamond is cheaper than $K=8$",
        transform=ax1.transAxes, ha="left", va="top", fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#bbbbbb", "alpha": 0.92},
    )
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=8.0)
    ax1.set_ylabel("Required elements")
    ax1.set_title(r"(b) Budgets at $h_0=0.01$, SNR=3")
    ax1.legend(
        frameon=True, facecolor="white", edgecolor="#d0d0d0", framealpha=0.95,
        fontsize=7.1, loc="upper right", bbox_to_anchor=(0.995, 0.86),
    )
    _style(ax1)
    fig.suptitle(title, fontsize=12.3, fontweight="bold")
    fig.tight_layout()
    _save(fig, stem, title)


def make_schwarzschild_figure(summary: Optional[Dict[str, Any]]) -> None:
    stem = "fig_v2_schwarzschild_16seed"
    title = "Schwarzschild continuum exponent: v1 4-seed vs v2 checkpointed campaign"
    if summary is None or not summary.get("ci_comparison"):
        _pending_figure(
            stem, title,
            "PENDING: v2_outputs/schwarzschild_continuum/summary.json unavailable or incomplete",
        )
        return
    rows = summary["ci_comparison"]
    completed = int(summary.get("completed_seeds", 0))
    target = int(summary.get("target_seeds", 16))
    status = "FINAL" if summary.get("complete_for_target") else f"PRELIMINARY ({completed}/{target} seeds)"
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.2})
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    labels = {"raw": "raw", "delta_amp": "amplitude-denoised", "delta_I2": "$\\Delta I_2$"}
    x = np.arange(len(rows))
    v1_y, v1_lo, v1_hi = [], [], []
    v2_y, v2_lo, v2_hi = [], [], []
    for row in rows:
        v1_y.append(row["v1_p"])
        v1_lo.append(row["v1_p"] - row["v1_ci95"][0])
        v1_hi.append(row["v1_ci95"][1] - row["v1_p"])
        v2_y.append(row["v2_p"])
        v2_lo.append(row["v2_p"] - row["v2_ci95"][0])
        v2_hi.append(row["v2_ci95"][1] - row["v2_p"])
    ax.errorbar(x - 0.12, v1_y, yerr=[v1_lo, v1_hi], fmt="o", capsize=3,
                color="#7f7f7f", label="v1 4 seeds")
    ax.errorbar(x + 0.12, v2_y, yerr=[v2_lo, v2_hi], fmt="s", capsize=3,
                color="#1f77b4", label=f"v2 {completed} seeds")
    ax.axhline(3.0, color="#d62728", ls="--", lw=1.0, label=r"$p=3$ cubic")
    ax.axhline(2.0, color="#ff7f0e", ls=":", lw=1.0, label=r"$p=2$ reference")
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(row["method"], row["method"]) for row in rows])
    ax.set_ylabel(r"$p_{\mathrm{cont}}$ (95% CI)")
    ax.set_title(f"{title}\n{status}", fontsize=10.2)
    ax.legend(frameon=False, fontsize=8.0)
    _style(ax)
    fig.tight_layout()
    _save(fig, stem, title)


def _latex_table(caption: str, label: str, colspec: str, header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    out.extend(" & ".join(row) + r" \\" for row in rows)
    out.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(out)


def write_tables(
    optical: Optional[Dict[str, Any]],
    weak: Optional[Dict[str, Any]],
    schw: Optional[Dict[str, Any]],
) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    if optical is None:
        (TABLE_DIR / "v2_optical_nonvacuum.tex").write_text(
            "% PENDING: v2_outputs/mixed_curvature_prod/optical_check.json not available\n",
            encoding="ascii",
        )
    else:
        sds_rows = []
        for r0 in sorted({float(r["r0"]) for r in optical["sds_rows"]}):
            rows = sorted(
                [r for r in optical["sds_rows"] if abs(float(r["r0"]) - r0) < 1e-9],
                key=lambda r: float(r["Lambda"]),
            )
            for r in rows:
                sds_rows.append([
                    f"{r0:.1f}", _num(r["Lambda"]), _num(r["cv_geom_opt"]),
                    _num(r["cv_geom_weyl_weak"]), _num(r["relative_to_Lambda0"]),
                ])
        rn_rows = []
        for r in optical["rn_rows"]:
            rn_rows.append([
                f"{float(r['r0']):.1f}", _num(r["Q_over_M"]), _num(r["cv_geom_opt"]),
                _num(r["weyl_amplitude"]), _num(r["r_min"] - r["r_plus"]),
            ])
        textual = _latex_table(
            "Deterministic optical waist geometry in SdS and RN.",
            "tab:v2-optical-sds", "ccccc",
            [r"$r_0$", r"$\Lambda$", r"$\mathrm{CV}_{\rm geom}^{\rm opt}$",
             r"$\mathrm{CV}_{\rm geom}^{W}$", r"$\Delta_{\rm rel}(\Lambda)$"],
            sds_rows,
        ) + _latex_table(
            "Reissner--Nordstrom optical waist and horizon margin.",
            "tab:v2-optical-rn", "ccccc",
            [r"$r_0$", r"$Q/M$", r"$\mathrm{CV}_{\rm geom}^{\rm opt}$",
             r"$W=M/r_0^3-Q^2/r_0^4$", r"$r_{\min}-r_+$"],
            rn_rows,
        )
        (TABLE_DIR / "v2_optical_nonvacuum.tex").write_text(textual, encoding="ascii")

    if weak is None:
        (TABLE_DIR / "v2_weak_wave_budget.tex").write_text(
            "% PENDING: v2_outputs/weak_wave_v2/summary.json not available\n",
            encoding="ascii",
        )
    else:
        hb = weak["honest_budgets"]
        rows = [
            ["A (v1 published)", _num(hb["A_v1_raw_floor"]["v1_published"]["single_diamond_N_req"]),
             _num(hb["A_v1_raw_floor"]["v1_published"]["ensemble_total_elements"])],
            ["A (current recomputation)", _num(hb["A_v1_raw_floor"]["recomputed_current"]["budget"]["single_diamond_N_req"]),
             _num(hb["A_v1_raw_floor"]["recomputed_current"]["budget"]["ensemble_total_elements"])],
            ["B (quadrature corrected)", _num(hb["B_quadrature_corrected_centered_dipole"]["single_diamond"]["N_per_diamond"]),
             _num(hb["B_quadrature_corrected_centered_dipole"]["ensemble"]["total_elements"])],
            ["C (unbiased $\\Delta I_2$)", _num(hb["C_unbiased_delta_I2"]["budget"]["single_diamond_N_req"]),
             _num(hb["C_unbiased_delta_I2"]["budget"]["ensemble_total_elements"])],
        ]
        textual = _latex_table(
            "Honest weak-wave sample budgets for $h_0=0.01$, SNR three. The old linear $8.978\\times 10^4$ value is deprecated.",
            "tab:v2-weak-budget", "lcc",
            ["Budget convention", "Single-diamond $N_{\\rm req}$", "$K=8$ total elements"],
            rows,
        )
        (TABLE_DIR / "v2_weak_wave_budget.tex").write_text(textual, encoding="ascii")

    if schw is None or not schw.get("ci_comparison"):
        (TABLE_DIR / "v2_schwarzschild_seed_comparison.tex").write_text(
            "% PENDING: v2_outputs/schwarzschild_continuum/summary.json unavailable or incomplete\n",
            encoding="ascii",
        )
    else:
        method_tex = {
            "raw": "raw",
            "delta_amp": r"$\Delta_{\mathrm{amp}}$",
            "delta_I2": r"$\Delta I_2$",
        }
        rows = []
        for row in schw["ci_comparison"]:
            rows.append([
                method_tex.get(row["method"], row["method"].replace("_", r"\_")),
                f"{_num(row['v1_p'])} [{_num(row['v1_ci95'][0])}, {_num(row['v1_ci95'][1])}]",
                f"{_num(row['v2_p'])} [{_num(row['v2_ci95'][0])}, {_num(row['v2_ci95'][1])}]",
                _num(row["width_ratio_v2_over_v1"]),
            ])
        textual = _latex_table(
            f"Schwarzschild continuum exponents ({int(schw.get('completed_seeds', 0))}/{int(schw.get('target_seeds', 16))} seeds).",
            "tab:v2-schw-seeds", "lccc",
            ["Estimator", "v1 4-seed $p$ [95\\% CI]", "v2 $p$ [95\\% CI]", "Width ratio"],
            rows,
        )
        (TABLE_DIR / "v2_schwarzschild_seed_comparison.tex").write_text(textual, encoding="ascii")


def main() -> None:
    optical = _load(OPTICAL_PATH)
    weak = _load(WEAK_PATH)
    schw = _load(SCHW_PATH)
    make_optical_figure(optical)
    make_weak_figure(weak)
    make_schwarzschild_figure(schw)
    write_tables(optical, weak, schw)
    print("figures:")
    for path in sorted(FIG_DIR.glob("fig_v2_*")):
        print(f"  {path.relative_to(ROOT)}")
    print("tables:")
    for path in sorted(TABLE_DIR.glob("v2_*.tex")):
        print(f"  {path.relative_to(ROOT)}")
    if schw is None:
        print("schwarzschild_16seed: PENDING (summary unavailable)")
    else:
        print(
            f"schwarzschild_16seed: {schw.get('completed_seeds', 0)}/"
            f"{schw.get('target_seeds', 16)} seeds"
        )


if __name__ == "__main__":
    main()
