"""Generate v2.0 publication figures and embeddable LaTeX tables from finalized JSON.

Includes:
- fig_v2_schwarzschild_16seed.{pdf,png}: 16-seed vs v1 4-seed Schwarzschild exponents.
- fig_v2_optical_nonvacuum.{pdf,png}: 3-panel SdS drift + RN Tier High (20k/4k) discrete
  overlay + c_Q(tau -> 0, r0 -> inf) continuum limit convergence to 4/3.
- fig_v2_weak_wave_closure.{pdf,png}: 2-panel honest budgets + strictly clock/waist-isolated
  weak-wave SNR across local 24-diamond, 12k plateau, Round-2 sprint30k, and Apex A3/A4.
- fig_v2_apex_validation.{pdf,png}: 3-panel A1 SO(2) polarization invariance + A2 strict
  M_w=0.5n power law vs 12k plateau + high-charge RN 100% Petrov Type-D robustness.
"""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "v2_outputs"
FIG_DIR = ROOT / "v2_reports" / "figures"
TABLE_DIR = ROOT / "v2_reports" / "tables"

OPTICAL_PATH = OUTPUTS / "mixed_curvature_prod" / "optical_check.json"
MIXED_HIGH_PATH = OUTPUTS / "colab_a100" / "mixed_curvature_high" / "summary.json"
THEORY_PATH = OUTPUTS / "continuum_theory" / "summary.json"
WEAK_PATH = OUTPUTS / "weak_wave_v2" / "summary.json"
DETECT24_PATH = OUTPUTS / "weak_wave_detect" / "detect_summary.json"
A100_12K_PATH = OUTPUTS / "colab_a100" / "weak_wave_a100" / "summary.json"
A100_30K_PATH = OUTPUTS / "colab_a100" / "weak_wave_a100_sprint30k" / "summary.json"
APEX_PATH = OUTPUTS / "colab_a100" / "apex_a100" / "summary.json"
SCHW_PATH = OUTPUTS / "schwarzschild_continuum" / "summary.json"

FIG_METADATA_COMMON = {
    "Author": "Chenxu Liang",
    "Subject": "CausetKernel v2.0 publication figure generated from finalized JSON",
    "Creator": "CausetKernel scripts/v2_make_figures_and_tables.py",
}
FIG_METADATA_PDF = {
    **FIG_METADATA_COMMON,
    "CreationDate": datetime.datetime(2027, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc),
    "ModDate": datetime.datetime(2027, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc),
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
    fig.savefig(pdf, format="pdf", bbox_inches="tight", metadata={**FIG_METADATA_PDF, "Title": title})
    fig.savefig(png, format="png", dpi=300, bbox_inches="tight", metadata={**FIG_METADATA_COMMON, "Title": title})
    plt.close(fig)


def _style(ax: plt.Axes) -> None:
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _num(value: Any, digits: int = 4) -> str:
    return f"{float(value):.{digits}g}"


def make_optical_figure(
    optical: Optional[Dict[str, Any]],
    mixed_high: Optional[Dict[str, Any]],
    theory: Optional[Dict[str, Any]],
) -> None:
    stem = "fig_v2_optical_nonvacuum"
    title = "Non-vacuum optical waist mechanism, 8-seed Tier High V7 tracking, and c_Q continuum limit"
    if optical is None:
        return
    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.6})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    ax0, ax1, ax2 = axes

    # (a) SdS deterministic Lambda drift
    for r0, color, marker in ((3.2, "#1f77b4", "o"), (4.0, "#d62728", "s")):
        rows = sorted(
            [r for r in optical["sds_rows"] if abs(float(r["r0"]) - r0) < 1e-9],
            key=lambda r: float(r["Lambda"]),
        )
        xs = np.asarray([r["Lambda"] for r in rows], dtype=float)
        ys = 100.0 * np.asarray([r["relative_to_Lambda0"] for r in rows], dtype=float)
        ax0.plot(xs, ys, marker=marker, color=color, lw=1.6, ms=5.2, label=rf"Optical $r_0={r0:.1f}$")
    if mixed_high is not None:
        srows = mixed_high["sds_analysis"]["rows"]
        s0 = float(srows[0]["delta_dipole_cv"])
        lams = np.asarray([r["Lambda"] for r in srows], dtype=float)
        drifts = 100.0 * (np.asarray([r["delta_dipole_cv"] for r in srows], dtype=float) - s0) / s0
        ax0.plot(lams, drifts, marker="^", ls="--", color="#2ca02c", lw=1.3, ms=5.5,
                 label=r"Discrete 20k/4k ($r_0=3.2$)")
    ax0.axhline(0.0, color="#444444", ls=":", lw=0.9)
    ax0.set_xlabel(r"$\Lambda$")
    ax0.set_ylabel(r"Relative change vs $\Lambda=0$ (%)")
    ax0.set_title(r"(a) SdS: fixed $M=1$, $\Lambda$-drift")
    ax0.legend(frameon=False, fontsize=7.6)
    _style(ax0)

    # (b) RN discrete Tier High (20k/4k) vs 3 theoretical scalings
    if mixed_high is not None:
        rn_rows = mixed_high["rn_analysis"]["rows"]
        qs = np.asarray([r["Q_over_M"] for r in rn_rows], dtype=float)
        ys = np.asarray([r["delta_dipole_cv"] for r in rn_rows], dtype=float)
        # Per-point SE from 8 seeds
        yerr = []
        for r in rn_rows:
            cid = r["id"]
            std_d = float(mixed_high["derived"][cid]["aggregate"]["dipole_cv"][1])
            yerr.append(std_d / math.sqrt(8.0))
        ax1.errorbar(qs, ys, yerr=yerr, fmt="o", color="#111111", ms=5.5, capsize=3,
                     lw=1.3, label=r"V7 20k/4k (8 seeds)")
        q_grid = np.linspace(0.0, 0.96, 100)
        r0 = 3.2
        fits = mixed_high["rn_analysis"]["v7_theory_scalings"]["fits"]
        for key, col, ls, lbl in (
            ("cQ_1.0", "#2ca02c", "--", rf"$c_Q=1.0$ ($R^2={fits['cQ_1.0']['origin_r2']:.3f}$)"),
            ("cQ_optical", "#ff7f0e", "-", rf"$c_Q=1.296$ ($R^2={fits['cQ_optical']['origin_r2']:.3f}$)"),
            ("cQ_4_over_3", "#9467bd", ":", rf"$c_Q=4/3$ ($R^2={fits['cQ_4_over_3']['origin_r2']:.3f}$)"),
        ):
            cq_v = float(fits[key]["cQ"])
            sl = float(fits[key]["origin_slope"])
            ax1.plot(q_grid, sl * (1.0 / r0 ** 3 - cq_v * q_grid ** 2 / r0 ** 4),
                     color=col, ls=ls, lw=1.6, label=lbl)
        ax1.set_xlabel(r"$Q/M$")
        ax1.set_ylabel(r"Discrete $\Delta_{\mathrm{Weyl}}$ ($r_0=3.2$)")
        ax1.set_title(r"(b) RN 8-seed tracking ($r=0.9804$)")
        ax1.legend(frameon=False, fontsize=7.3, loc="lower left")
    _style(ax1)

    # (c) c_Q(tau -> 0, r0 -> inf) continuum limit mechanism
    if theory is not None and "rn_cq_weak_field_r0_limit" in theory:
        wf = theory["rn_cq_weak_field_r0_limit"]["rows"]
        x_mr = np.asarray([r["M_over_r0"] for r in wf], dtype=float)
        y_cq = np.asarray([r["cQ_small_tau"] for r in wf], dtype=float)
        ax2.plot(x_mr, y_cq, marker="o", color="#1f77b4", lw=1.6, ms=5.2,
                 label=r"$c_Q(\tau/r_0=0.05)$")
        ax2.axhline(4.0 / 3.0, color="#9467bd", ls="--", lw=1.2, label=r"Full Riemann $4/3$")
        ax2.axhline(1.2961, color="#ff7f0e", ls=":", lw=1.2, label=r"Finite-$\tau$ prod. $1.296$")
        ax2.axhline(1.0, color="#2ca02c", ls="-.", lw=1.0, label=r"Pure Weyl $1.0$")
        ax2.set_xlabel(r"Strong-field compactness $M/r_0$")
        ax2.set_ylabel(r"Effective charge coefficient $c_Q$")
        ax2.set_title(r"(c) Continuum limit $c_Q(\tau\to 0, r_0\to\infty)\to 4/3$")
        ax2.set_ylim(0.95, 1.54)
        ax2.legend(frameon=False, fontsize=7.3, loc="lower right")
    _style(ax2)

    fig.tight_layout()
    _save(fig, stem, title)


def make_weak_figure(
    weak: Optional[Dict[str, Any]],
    det24: Optional[Dict[str, Any]],
    a12: Optional[Dict[str, Any]],
    a30: Optional[Dict[str, Any]],
    apex: Optional[Dict[str, Any]],
) -> None:
    stem = "fig_v2_weak_wave_closure"
    title = "Weak-wave honest budgets and clock/waist-isolated detection SNR"
    if weak is None:
        return
    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.6})
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ax0, ax1 = axes

    # (a) Honest sample budgets (SNR=3, h0=0.01)
    hb = weak["honest_budgets"]
    labels = ["v1 raw\n(published)", "Quad. dipole\n(Budget B)", r"Unbiased $\Delta I_2$" + "\n(Budget C)"]
    single_vals = [
        float(hb["A_v1_raw_floor"]["v1_published"]["single_diamond_N_req"]),
        float(hb["B_quadrature_corrected_centered_dipole"]["single_diamond"]["N_per_diamond"]),
        float(hb["C_unbiased_delta_I2"]["budget"]["single_diamond_N_req"]),
    ]
    ens_vals = [
        float(hb["A_v1_raw_floor"]["v1_published"]["ensemble_total_elements"]),
        float(hb["B_quadrature_corrected_centered_dipole"]["ensemble"]["total_elements"]),
        float(hb["C_unbiased_delta_I2"]["budget"]["ensemble_total_elements"]),
    ]
    x = np.arange(len(labels))
    w = 0.34
    ax0.bar(x - w / 2, single_vals, width=w, color="#1f77b4", label=r"Single diamond $N_{\rm req}$")
    ax0.bar(x + w / 2, ens_vals, width=w, color="#ff7f0e", label=r"$K=8$ total elements")
    ax0.set_yscale("log")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=8.0)
    ax0.set_ylabel(r"Required causal-set elements (SNR=3, $h_0=10^{-2}$)")
    ax0.set_title("(a) Honest weak-wave sample budgets")
    ax0.legend(frameon=False, fontsize=7.8)
    _style(ax0)

    # (b) Strictly clock/waist-isolated detection SNR summary
    bar_labels: List[str] = []
    raw_snrs: List[float] = []
    i2_snrs: List[float] = []
    if det24 is not None:
        bar_labels.append("15k (24)\n$\\tau_{\\rm ch}$, 0.5n\n$\\Omega=0.50$")
        raw_snrs.append(float(det24["result"]["raw_mean_diff"]["snr"]))
        i2_snrs.append(float(det24["result"]["projected_cv"]["snr"]))
    if a12 is not None:
        d80 = next(d for d in a12["detections"] if d["tag"] == "omega0.50_n80k")
        bar_labels.append("80k (16)\n$\\tau_{\\rm vol}$, 12k\n$\\Omega=0.50$")
        raw_snrs.append(float(d80["raw_dipole_diff"]["snr"]))
        i2_snrs.append(float(d80["delta_I2"]["snr"]))
    if a30 is not None:
        d60 = next(d for d in a30["detections"] if d["tag"] == "sprint30k_omega0.50_n60k")
        bar_labels.append("60k (16)\n$\\tau_{\\rm vol}$, 30k\n$\\Omega=0.50$")
        raw_snrs.append(float(d60["raw_dipole_diff"]["snr"]))
        i2_snrs.append(float(d60["delta_I2"]["snr"]))
    if apex is not None:
        a3 = apex["A3_omega050_5sigma"]
        a4 = apex["A4_h0_001_n120k"]
        bar_labels.append("A3 60k (32)\n$\\tau_{\\rm vol}$, 30k\n$\\Omega=0.50$")
        raw_snrs.append(float(a3["raw_dipole_diff"]["snr"]))
        i2_snrs.append(float(a3["delta_I2"]["snr"]))
        bar_labels.append("A4 120k (64)\n$\\tau_{\\rm vol}$, 30k\n$h_0=0.01$")
        raw_snrs.append(float(a4["raw_dipole_diff"]["snr"]))
        i2_snrs.append(float(a4["delta_I2"]["snr"]))

    xb = np.arange(len(bar_labels))
    wb = 0.35
    ax1.bar(xb - wb / 2, raw_snrs, width=wb, color="#1f77b4", label="Raw dipole diff SNR")
    ax1.bar(xb + wb / 2, i2_snrs, width=wb, color="#2ca02c", label=r"Unbiased $\Delta I_2$ (or proj. at 15k)")
    ax1.axhline(3.0, color="#d62728", ls="--", lw=1.1, label=r"$3\sigma$ threshold")
    ax1.axhline(5.0, color="#9467bd", ls=":", lw=1.1, label=r"$5\sigma$ reference")
    ax1.set_xticks(xb)
    ax1.set_xticklabels(bar_labels, fontsize=7.4)
    ax1.set_ylabel("Detection SNR")
    ax1.set_title("(b) Clock/waist-isolated weak-wave detections")
    ax1.set_ylim(0.0, 5.7)
    ax1.legend(frameon=False, fontsize=7.4, loc="upper left")
    _style(ax1)

    fig.tight_layout()
    _save(fig, stem, title)


def make_apex_validation_figure(
    apex: Optional[Dict[str, Any]],
    a12: Optional[Dict[str, Any]],
    theory: Optional[Dict[str, Any]],
) -> None:
    stem = "fig_v2_apex_validation"
    title = "Apex validation: SO(2) invariance, proportional-waist scaling, and RN Petrov Type-D robustness"
    if apex is None or theory is None:
        return
    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.6})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    ax0, ax1, ax2 = axes

    # (a) A1 SO(2) polarization invariance
    a1 = apex["A1_polarization_so2"]
    ang_labels = [r"$\psi=0$", r"$\psi=\pi/8$", r"$\psi=\pi/4$"]
    d_means = [r["dipole_mean"] for r in a1["rows"]]
    d_ses = [r["dipole_std"] / math.sqrt(r["samples"]) for r in a1["rows"]]
    x0 = np.arange(3)
    ax0.errorbar(x0, d_means, yerr=d_ses, fmt="o", color="#1f77b4", ms=6.0, capsize=4, lw=1.5,
                 label=rf"pp-wave ($\Omega=0.90$, $p={a1['anova_dipole']['p_value']:.3f}$)")
    ax0.axhline(float(np.mean(d_means)), color="#1f77b4", ls="--", lw=1.0, alpha=0.7)
    ax0.axhline(float(a1["flat_dipole_mean"]), color="#7f7f7f", ls=":", lw=1.1, label="Minkowski floor")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(ang_labels)
    ax0.set_ylabel("Mean dipole CV (mean $\\pm$ SE)")
    ax0.set_title(r"(a) A1: SO(2) polarization invariance ($40\mathrm{k}$)")
    ax0.set_ylim(0.015, 0.065)
    ax0.legend(frameon=False, fontsize=7.5, loc="lower right")
    _style(ax0)

    # (b) A2 proportional M_w = 0.5n scaling vs fixed M_w = 12k plateau
    a2 = apex["A2_proportional_scaling"]
    n_prop = np.asarray([r["n_bg"] for r in a2["rows"]], dtype=float)
    f_prop = np.asarray([r["mink_dipole_mean"] for r in a2["rows"]], dtype=float)
    s_prop = np.asarray([r["mink_dipole_std"] / math.sqrt(r["samples"]) for r in a2["rows"]], dtype=float)
    ax1.errorbar(n_prop, f_prop, yerr=s_prop, fmt="o-", color="#1f77b4", lw=1.6, ms=5.5, capsize=3,
                 label=rf"Proportional $M_w=0.5n$ ($\alpha={a2['noise_floor_power_fit']['alpha']:.2f}$)")
    if a12 is not None:
        n_fix = np.asarray([r["n_bg"] for r in a12["scaling"]], dtype=float)
        f_fix = np.asarray([r["dipole_mean"] for r in a12["scaling"]], dtype=float)
        s_fix = np.asarray([r["dipole_std"] / math.sqrt(r["samples"]) for r in a12["scaling"]], dtype=float)
        ax1.errorbar(n_fix, f_fix, yerr=s_fix, fmt="s--", color="#d62728", lw=1.4, ms=5.0, capsize=3,
                     label=r"Fixed $M_w=12\mathrm{k}$ plateau")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Background causal-set size $n$")
    ax1.set_ylabel("Minkowski dipole floor")
    ax1.set_title(r"(b) A2: $M_w=0.5n$ scaling vs fixed-$M_w$ plateau")
    ax1.legend(frameon=False, fontsize=7.4, loc="lower left")
    _style(ax1)

    # (c) High-charge RN Petrov Type-D robustness (20k/4k, 8 seeds, 100% 32/32)
    pet = theory["rn_petrov_offline_20k_4k"]["rows"]
    rn_rows = [r for r in pet if r["id"] != "Mink"]
    q_vals = np.asarray([r["Q_over_M"] for r in rn_rows], dtype=float)
    j3_raw = np.asarray([r["J3_raw_mean"] for r in rn_rows], dtype=float)
    j3_se = np.asarray([r["J3_raw_std"] / math.sqrt(8.0) for r in rn_rows], dtype=float)
    j3_deb = np.asarray([r["J3_debiased"] for r in rn_rows], dtype=float)
    ax2.errorbar(q_vals, j3_raw, yerr=j3_se, fmt="o-", color="#1f77b4", lw=1.4, ms=5.2, capsize=3,
                 label=r"Raw $J_3$ (mean $\pm$ SE)")
    ax2.plot(q_vals, j3_deb, "s--", color="#2ca02c", lw=1.5, ms=5.5, label=r"Debiased $J_{3,\mathrm{deb}}$")
    ax2.axhline(-1.0, color="#d62728", ls=":", lw=1.2, label="Exact Type D ($-1.0$)")
    ax2.axhline(-0.5, color="#7f7f7f", ls="-.", lw=1.0, label="Blind gate ($-0.5$, 32/32)")
    ax2.set_xlabel(r"RN charge ratio $Q/M$")
    ax2.set_ylabel(r"Cubic Petrov invariant $J_3$")
    ax2.set_title(r"(c) RN Type-D blind robustness (100\%, 32/32)")
    ax2.set_ylim(-1.25, -0.35)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper right")
    _style(ax2)

    fig.tight_layout()
    _save(fig, stem, title)


def make_schwarzschild_figure(summary: Optional[Dict[str, Any]]) -> None:
    stem = "fig_v2_schwarzschild_16seed"
    title = "Schwarzschild continuum exponent: v1 4-seed vs v2 16-seed campaign"
    if summary is None or not summary.get("ci_comparison"):
        return
    rows = summary["ci_comparison"]
    completed = int(summary.get("completed_seeds", 0))
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.2})
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    labels = {"raw": "raw", "delta_amp": r"$\Delta_{\mathrm{amp}}$", "delta_I2": r"$\Delta I_2$"}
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
    ax.errorbar(x - 0.12, v1_y, yerr=[v1_lo, v1_hi], fmt="o", capsize=3, color="#7f7f7f", label="v1 4 seeds")
    ax.errorbar(x + 0.12, v2_y, yerr=[v2_lo, v2_hi], fmt="s", capsize=3, color="#1f77b4", label=f"v2 {completed} seeds")
    ax.axhline(3.0, color="#d62728", ls="--", lw=1.0, label=r"$p=3$ cubic")
    ax.axhline(2.0, color="#ff7f0e", ls=":", lw=1.0, label=r"$p=2$ reference")
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(row["method"], row["method"]) for row in rows])
    ax.set_ylabel(r"$p_{\mathrm{cont}}$ (95% CI)")
    ax.set_title(title, fontsize=10.2)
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
    if optical is not None:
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
            ["$r_0$", "$\\Lambda$", "$\\mathrm{CV}_{\\rm geom}^{\\rm opt}$",
             "$\\mathrm{CV}_{\\rm geom}^{W}$", "$\\Delta_{\\rm rel}(\\Lambda)$"],
            sds_rows,
        ) + _latex_table(
            "Reissner--Nordstrom optical waist and horizon margin.",
            "tab:v2-optical-rn", "ccccc",
            ["$r_0$", "$Q/M$", "$\\mathrm{CV}_{\\rm geom}^{\\rm opt}$",
             "$W=M/r_0^3-Q^2/r_0^4$", "$r_{\\min}-r_+$"],
            rn_rows,
        )
        (TABLE_DIR / "v2_optical_nonvacuum.tex").write_text(textual, encoding="ascii")

    if weak is not None:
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
            "Honest weak-wave sample budgets for $h_0=0.01$, SNR three. Naive linear budgets omitting the quadrature floor are deprecated.",
            "tab:v2-weak-budget", "lcc",
            ["Budget convention", "Single-diamond $N_{\\rm req}$", "$K=8$ total elements"],
            rows,
        )
        (TABLE_DIR / "v2_weak_wave_budget.tex").write_text(textual, encoding="ascii")

    if schw is not None and schw.get("ci_comparison"):
        method_tex = {"raw": "raw", "delta_amp": r"$\Delta_{\mathrm{amp}}$", "delta_I2": r"$\Delta I_2$"}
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
    mixed_high = _load(MIXED_HIGH_PATH)
    theory = _load(THEORY_PATH)
    weak = _load(WEAK_PATH)
    det24 = _load(DETECT24_PATH)
    a12 = _load(A100_12K_PATH)
    a30 = _load(A100_30K_PATH)
    apex = _load(APEX_PATH)
    schw = _load(SCHW_PATH)

    make_optical_figure(optical, mixed_high, theory)
    make_weak_figure(weak, det24, a12, a30, apex)
    make_apex_validation_figure(apex, a12, theory)
    make_schwarzschild_figure(schw)
    write_tables(optical, weak, schw)

    print("figures:")
    for path in sorted(FIG_DIR.glob("fig_v2_*")):
        print(f"  {path.relative_to(ROOT)}")
    print("tables:")
    for path in sorted(TABLE_DIR.glob("v2_*.tex")):
        print(f"  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
