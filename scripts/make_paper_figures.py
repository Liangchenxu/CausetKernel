"""Build the five publication figures strictly from finalized summary.json files."""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "paper" / "figures"

SUMMARY_PATHS = {
    "exp11": RESULTS / "exp11_analytic_theory_and_closure" / "summary.json",
    "exp12": RESULTS / "exp12_referee_proofing_closure" / "summary.json",
    "exp12b": RESULTS / "exp12b_closure_audit" / "summary.json",
}

COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "pink": "#CC79A7",
    "yellow": "#E69F00",
    "sky": "#56B4E9",
    "black": "#222222",
    "gray": "#777777",
}

FAMILY_COLORS = {
    "ppWave": COLORS["blue"],
    "Nariai": COLORS["orange"],
    "KasnerD": COLORS["green"],
    "KasnerI": COLORS["pink"],
    "Schwarzschild": COLORS["yellow"],
}


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    _assert_finite(data)
    return data


def _assert_finite(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            _assert_finite(value, f"{path}/{key}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            _assert_finite(value, f"{path}/{index}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"Non-finite value at {path}: {obj}")


def _style_axes(ax: plt.Axes, grid: bool = True) -> None:
    ax.tick_params(direction="out", length=3.0, width=0.7, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    if grid:
        ax.grid(True, alpha=0.22, linewidth=0.6)


def _panel_label(ax: plt.Axes, label: str, x: float = -0.11, y: float = 1.035) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=12, fontweight="bold",
            ha="left", va="bottom")


def _save(fig: plt.Figure, stem: str, title: str) -> Tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUT_DIR / f"{stem}.pdf"
    png = OUT_DIR / f"{stem}.png"
    common_metadata = {
        "Title": title,
        "Author": "Chenxu Liang",
        "Subject": "CausetKernel publication figure generated from finalized JSON",
        "Creator": "CausetKernel scripts/make_paper_figures.py",
    }
    pdf_metadata = {
        **common_metadata,
        "CreationDate": datetime.datetime(
            2026, 12, 30, 0, 0, 0, tzinfo=datetime.timezone.utc
        ),
        "ModDate": datetime.datetime(
            2026, 12, 30, 0, 0, 0, tzinfo=datetime.timezone.utc
        ),
    }
    fig.savefig(pdf, format="pdf", bbox_inches="tight", metadata=pdf_metadata)
    fig.savefig(png, format="png", dpi=300, bbox_inches="tight", metadata=common_metadata)
    plt.close(fig)
    if pdf.stat().st_size == 0 or png.stat().st_size == 0:
        raise AssertionError(f"Empty figure output for {stem}")
    return pdf, png


def _short_family(name: str) -> str:
    return {
        "Schwarzschild": "Schwarzschild",
        "KasnerD": "Kasner D",
        "KasnerI": "Kasner I",
        "ppWave": "pp-wave",
        "Nariai": "Nariai",
    }.get(name, name)


def make_fig1(e11: Dict[str, Any], e12b: Dict[str, Any]) -> Tuple[Path, Path]:
    a11 = e11["subexperiment_A"]
    points = a11["collapse_points"]
    if len(points) != 11:
        raise AssertionError(f"Expected 11 waists, found {len(points)}")
    old_fit = a11["old_axis_fit"]
    new_fit = a11["new_cv_axis_fit"]
    eta = float(a11["eta_jac"])

    fig = plt.figure(figsize=(12.0, 4.8), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.08])
    ax_old = fig.add_subplot(gs[0, 0])
    ax_new = fig.add_subplot(gs[0, 1])
    right = gs[0, 2].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.38)
    ax_cont = fig.add_subplot(right[0, 0])
    ax_conv = fig.add_subplot(right[1, 0])

    for ax, xkey, fit, title in (
        (ax_old, "W_theory", old_fit, r"Old scalar axis $W_{\rm theory}$"),
        (ax_new, "cv_geom", new_fit, r"Geometric axis $\mathrm{CV}_{\rm geom}(L_a^2)$"),
    ):
        seen = set()
        for point in points:
            family = point["family"]
            label = _short_family(family) if family not in seen else None
            seen.add(family)
            ax.scatter(point[xkey], point["delta_weyl"], s=38,
                       color=FAMILY_COLORS.get(family, COLORS["gray"]),
                       edgecolor="white", linewidth=0.5, label=label, zorder=3)
        xmax = max(float(p[xkey]) for p in points) * 1.08
        ymax = max(float(p["delta_weyl"]) for p in points) * 1.10
        ax.plot([0.0, xmax], [0.0, fit["slope"] * xmax], color=COLORS["black"],
                lw=1.25, ls="--", label="origin fit")
        ax.set_xlim(0.0, xmax)
        ax.set_ylim(0.0, ymax)
        ax.set_xlabel(r"Geometry-axis amplitude")
        ax.set_ylabel(r"$\Delta_{\rm Weyl}$")
        ax.set_title(title, pad=8)
        ax.text(0.04, 0.94, f"$R^2={fit['r2']:.4f}$", transform=ax.transAxes,
                ha="left", va="top", fontsize=9.5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82})
        _style_axes(ax)
    ax_old.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)
    ax_new.text(0.04, 0.84, rf"$\eta_{{\rm Jac}}={eta:.4f}$", transform=ax_new.transAxes,
                ha="left", va="top", fontsize=9.5)
    _panel_label(ax_old, "(a)")
    _panel_label(ax_new, "(b)")

    t1 = e12b["task1"]
    for point in t1["points"]:
        color = FAMILY_COLORS["ppWave"] if point["kind"] == "ppWave" else (
            FAMILY_COLORS["Nariai"] if point["kind"] == "Nariai" else COLORS["black"]
        )
        marker = "o" if point["kind"] == "ppWave" else ("s" if point["kind"] == "Nariai" else "D")
        ax_cont.errorbar(point["cv_geom"], point["dipole_cv_cont"][0],
                         yerr=point["dipole_cv_cont"][1], fmt=marker, ms=5.3,
                         capsize=2.5, color=color, ecolor=color, lw=0.9, zorder=3)
    lim = max(float(p["cv_geom"]) for p in t1["points"]) * 1.08
    ax_cont.plot([0.0, lim], [0.0, lim], color=COLORS["black"], ls="--", lw=1.0,
                 label=r"$y=\mathrm{CV}_{\rm geom}$")
    ax_cont.set_xlim(-0.008, lim)
    ax_cont.set_xlabel(r"$\mathrm{CV}_{\rm geom}$")
    ax_cont.set_ylabel(r"Continuum dipole CV")
    ax_cont.set_title("Exp 12b unified continuum kernel", pad=8)
    ax_cont.legend(frameon=False, fontsize=7.5, loc="upper left")
    _style_axes(ax_cont)
    _panel_label(ax_cont, "(c)")

    extra = e12b["task1_extra"]
    conv = extra["existing_convergence"]
    ns = np.array([row["n"] for row in conv], dtype=float)
    means = np.array([row["dipole_cv_mean"] for row in conv], dtype=float)
    stds = np.array([row.get("dipole_cv_std", np.nan) for row in conv], dtype=float)
    valid = np.isfinite(stds)
    ax_conv.semilogx(ns[valid], means[valid], "o", color=COLORS["blue"], ms=5.5,
                     label="finite n")
    ax_conv.errorbar(ns[valid], means[valid], yerr=stds[valid], fmt="none",
                     ecolor=COLORS["blue"], capsize=3, lw=1.0)
    ax_conv.semilogx(ns[~valid], means[~valid], "o", color=COLORS["blue"], ms=5.5)
    n102 = next(p for p in t1["points"]
                if p["kind"] == "Nariai" and abs(p["eta0"] - 1.02) < 1e-9)
    n_cont = float(e12b["configs"]["N_bg"])
    mean_c, std_c = n102["dipole_cv_cont"]
    ax_conv.errorbar([n_cont], [mean_c], yerr=[std_c], fmt="D", color=COLORS["orange"],
                     capsize=3, ms=6.0, label="continuum")
    ax_conv.axhline(mean_c, color=COLORS["orange"], lw=0.9, ls=":", alpha=0.8)
    ax_conv.set_xlabel(r"$n$")
    ax_conv.set_ylabel(r"$\mathrm{dipole\ CV}$")
    ax_conv.set_title(r"Nariai $\eta_0=1.02$ finite-scale convergence", pad=6)
    ax_conv.legend(frameon=False, fontsize=7.3, loc="upper left")
    _style_axes(ax_conv)

    fig.suptitle("Waist-ellipsoid collapse and the unified continuum audit", fontsize=13,
                 fontweight="bold")
    return _save(fig, "fig1_waist_ellipsoid_collapse",
                 "Waist-ellipsoid collapse and unified continuum audit")


def _kasner_j3(u: np.ndarray) -> np.ndarray:
    return -3.0 * math.sqrt(3.0) * u * (1.0 + u) / (
        2.0 * (u * u + u + 1.0) ** 1.5
    )


def make_fig2(e12: Dict[str, Any]) -> Tuple[Path, Path]:
    stats = e12["moduleA"]["group_stats"]
    tests = e12["moduleA"]["pairwise_tests"]
    fig = plt.figure(figsize=(10.8, 5.2), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 0.95])
    ax_l = fig.add_subplot(gs[0, 0])
    right = gs[0, 1].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.32)
    ax_acc = fig.add_subplot(right[0, 0])
    ax_d = fig.add_subplot(right[1, 0])

    u_curve = np.geomspace(1.0, 64.0, 500)
    ax_l.semilogx(u_curve, _kasner_j3(u_curve), color=COLORS["black"], lw=1.6,
                  label="exact analytic curve")
    specifications = (
        ("KasnerD_u1", 1.0, r"D ($u=1$)", COLORS["orange"]),
        ("KasnerI_u2", 2.0, r"I ($u=2$)", COLORS["yellow"]),
        ("KasnerI_u4", 4.0, r"I ($u=4$)", COLORS["green"]),
        ("ppWave_C", 64.0, r"N ($u\to\infty$)", COLORS["blue"]),
    )
    for key, u_x, label, color in specifications:
        item = stats[key]["J3_debiased"]
        est = float(item["estimate"])
        lo, hi = item["ci95"]
        yerr = [[est - lo], [hi - est]]
        y_plot = est
        ax_l.errorbar(u_x, y_plot, yerr=yerr, fmt="o", ms=6.0, capsize=3.0,
                      color=color, ecolor=color, label=label, zorder=4)
    ax_l.axhline(0.0, color=COLORS["gray"], lw=0.8, ls=":", alpha=0.8)
    ax_l.set_xticks([1.0, 2.0, 4.0, 10.0, 20.0, 64.0])
    ax_l.set_xticklabels(["1", "2", "4", "10", "20", r"$\infty$"])
    ax_l.set_xlim(0.85, 85.0)
    ax_l.set_ylim(-1.28, 0.78)
    ax_l.set_xlabel(r"Kasner parameter $u$")
    ax_l.set_ylabel(r"$J_{3,\rm debiased}$ with bootstrap 95% CI")
    ax_l.set_title("Discrete Petrov ladder on the Kasner circle", pad=8)
    ax_l.legend(frameon=False, fontsize=7.8, loc="upper left")
    _style_axes(ax_l)
    _panel_label(ax_l, "(a)")

    comparisons = [
        ("TypeN_vs_TypeI", r"$N$ vs $I(u=4)$"),
        ("TypeI_vs_TypeD", r"$I(u=4)$ vs $D(u=1)$"),
        ("TypeN_vs_TypeD", r"$N$ vs $D(u=1)$"),
    ]
    x = np.arange(len(comparisons), dtype=float)
    width = 0.34
    acc_j3 = [tests[key]["J3"]["accuracy"] for key, _ in comparisons]
    acc_sk = [tests[key]["petrov_skew"]["accuracy"] for key, _ in comparisons]
    d_j3 = [tests[key]["J3"]["cohen_d"] for key, _ in comparisons]
    d_sk = [tests[key]["petrov_skew"]["cohen_d"] for key, _ in comparisons]
    bars1 = ax_acc.bar(x - width / 2, acc_j3, width, color=COLORS["blue"], label="$J_3$")
    bars2 = ax_acc.bar(x + width / 2, acc_sk, width, color=COLORS["orange"],
                       label="$\\mathrm{petrov\\_skew}$")
    for bars in (bars1, bars2):
        for bar in bars:
            value = bar.get_height()
            ax_acc.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{100*value:.1f}%",
                        ha="center", va="bottom", fontsize=7.3)
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels([])
    ax_acc.set_ylim(0.0, 1.18)
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_title("Pairwise blind classification", pad=7)
    ax_acc.text(0.015, 0.965, r"$J_3$", transform=ax_acc.transAxes,
                color=COLORS["blue"], ha="left", va="top", fontsize=7.8)
    ax_acc.text(0.105, 0.965, r"$\mathrm{petrov\_skew}$", transform=ax_acc.transAxes,
                color=COLORS["orange"], ha="left", va="top", fontsize=7.8)
    _style_axes(ax_acc)
    _panel_label(ax_acc, "(b)")

    bars_d1 = ax_d.bar(x - width / 2, d_j3, width, color=COLORS["blue"], label="$J_3$")
    bars_d2 = ax_d.bar(x + width / 2, d_sk, width, color=COLORS["orange"],
                       label="$\\mathrm{petrov\\_skew}$")
    for bars in (bars_d1, bars_d2):
        for bar in bars:
            value = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2, value + 0.08, f"{value:.2f}",
                      ha="center", va="bottom", fontsize=7.3)
    ax_d.set_xticks(x, [label for _, label in comparisons])
    ax_d.set_ylim(0.0, 3.85)
    ax_d.set_ylabel("Cohen's $d$")
    ax_d.set_title("Effect size", pad=5)
    ax_d.legend(frameon=False, fontsize=7.3, loc="upper left")
    _style_axes(ax_d)

    fig.suptitle("Debiased cubic invariant and discrete Petrov classification",
                 fontsize=13, fontweight="bold")
    return _save(fig, "fig2_petrov_kasner_j3",
                 "Debiased cubic invariant and discrete Petrov classification")


def make_fig3(e11: Dict[str, Any], e12: Dict[str, Any],
              e12b: Dict[str, Any]) -> Tuple[Path, Path]:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, 5.5), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.0, 1.02]})

    t2a = e12b["task2A"]
    for name, color, marker in (("safe", COLORS["blue"], "o"),
                                ("strong", COLORS["orange"], "s")):
        grp = t2a[name]
        xs = np.array(grp["r0_values"], dtype=float)
        ys = np.array([p["dipole_cv_cont"][0] for p in grp["points"]], dtype=float)
        es = np.array([p["dipole_cv_cont"][1] for p in grp["points"]], dtype=float)
        ax_l.errorbar(xs, ys, yerr=es, fmt=marker + "-", ms=5.5, lw=1.0, capsize=2.5,
                      color=color, ecolor=color,
                      label=rf"continuum, $\tau_{{\rm half}}={grp['tau_half']:.1f}$")
        ys_den = np.array([p["Delta_I2_cont"] for p in grp["points"]], dtype=float)
        positive = ys_den > 0.0
        if positive.any():
            ax_l.loglog(xs[positive], ys_den[positive], ls="--", marker=".",
                        ms=5.0, lw=1.0, color=color, alpha=0.78,
                        label=rf"denoised $\Delta_{{I_2}}$, $\tau={grp['tau_half']:.1f}$")
    flat = e12b["task2A_flat_controls"]
    flat_dip = float(flat["dipole_cv_flat_cont"][0])
    ax_l.axhline(flat_dip, color=COLORS["gray"], ls="--", lw=1.0,
                 label=rf"$M=0$ flat ({flat_dip:.4f})")
    t2b = e12b["task2B_analysis"]
    xs_f = np.array(t2b["r0_values"], dtype=float)
    ys_f = np.array([t2b["per_r0"][f"r{r0:.1f}"]["Delta_I2"] for r0 in xs_f], dtype=float)
    ax_l.loglog(xs_f, ys_f, "D-", color=COLORS["green"], ms=6.0, lw=1.1,
                label=r"finite $n=15000$: $\Delta_{I_2}$")
    ref = ys_f[0] * (xs_f / xs_f[0]) ** (-3.0)
    ax_l.loglog(xs_f, ref, "--", color=COLORS["black"], lw=1.2,
                label=r"$r_0^{-3}$ reference")
    solver = e12b["solver_accuracy_audit"]["max_rel_err_solver_4x24_vs_20x64"]
    binet = e12["module0"]["audit"]["max_relative_error"]
    ax_l.text(0.04, 0.05,
              f"Binet BVP audit: {binet:.2e}\n"
              f"20x64 production; 4x24 audit error {solver:.2e}",
              transform=ax_l.transAxes, ha="left", va="bottom", fontsize=8.2,
              bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9})
    ax_l.set_xlabel(r"Areal center radius $r_0$")
    ax_l.set_ylabel(r"Tidal amplitude diagnostic")
    ax_l.set_title(r"Schwarzschild tidal law: continuum and finite $n$", pad=8)
    ax_l.legend(frameon=False, fontsize=7.5, loc="upper right")
    _style_axes(ax_l)
    _panel_label(ax_l, "(a)")

    strong_records = [
        r for r in e11["subexperiment_A"]["records"]
        if r.get("kind") == "Schwarzschild" and r.get("label") == "Schwarzschild_strong_3.1"
    ]
    if not strong_records:
        raise AssertionError("No Schwarzschild strong records for the correlation matrix")
    axes_keys = ("t", "dr", "theta", "phi")
    axes_labels = (r"$t$", r"$dr$", r"$\theta$", r"$\phi$")
    matrix = np.zeros((len(axes_keys), 6), dtype=float)
    for i, key in enumerate(axes_keys):
        matrix[i] = np.abs(np.mean([r["axis"]["corr"][key] for r in strong_records], axis=0))
    image = ax_r.imshow(matrix, aspect="auto", cmap="cividis", vmin=0.0, vmax=1.0)
    ax_r.set_xticks(range(6), [rf"$v_{{{i+1}}}$" for i in range(6)])
    ax_r.set_yticks(range(len(axes_keys)), axes_labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax_r.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.2,
                      color="white" if value > 0.58 else "black")
    cbar = fig.colorbar(image, ax=ax_r, fraction=0.046, pad=0.035)
    cbar.set_label(r"Mean $|\mathrm{corr}|$", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5, width=0.6, length=2.5)
    radial = e12["moduleB"]["group_stats"]["r4.00"]
    plane = e11["subexperiment_B"]["plane_projection_audit"]
    v3 = float(radial["v3_dr"][0])
    v4_rate = float(radial["v4_over_v3_rate"])
    s2 = float(plane["v1_v2_s2_plane_energy"][0])
    radial_leak = float(plane["v1_v2_radial_gradient_energy"][0])
    ax_r.set_title(
        "Eigenvector-coordinate correlations\n"
        f"abs(corr($v_3$, dr)) = {v3:.3f};  $v_4>v_3$ rate = {100*v4_rate:.0f}%\n"
        f"$S^2$ projection = {s2:.3f};  radial leakage = {radial_leak:.3f}",
        pad=8, fontsize=9.5,
    )
    ax_r.set_xlabel("Waist eigenvector")
    _panel_label(ax_r, "(b)", x=-0.11, y=1.04)

    fig.suptitle("Schwarzschild tidal spectroscopy and coordinate-free axis locking",
                 fontsize=13, fontweight="bold")
    return _save(fig, "fig3_schwarzschild_tidal_law",
                 "Schwarzschild tidal spectroscopy and coordinate-free axis locking")


def make_fig4(e12: Dict[str, Any]) -> Tuple[Path, Path]:
    fig = plt.figure(figsize=(11.2, 5.5), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05])
    left = gs[0, 0].subgridspec(2, 1, height_ratios=[0.82, 1.18], hspace=0.38)
    ax_anova = fig.add_subplot(left[0, 0])
    ax_doppler = fig.add_subplot(left[1, 0])
    ax_grid = fig.add_subplot(gs[0, 1])

    anova = e12["moduleC"]["mink_anova"]
    names = ["chain_chi2", "dipole_cv", "J3"]
    display = [r"chain $\chi^2$", r"dipole CV", r"$J_3$"]
    pvals = [anova[name]["p_value"] for name in names]
    y = np.arange(len(names))
    ax_anova.barh(y, pvals, color=[COLORS["blue"], COLORS["orange"], COLORS["green"]],
                  height=0.58)
    for yi, p in zip(y, pvals):
        ax_anova.text(p + 0.018, yi, f"{p:.4f}", va="center", ha="left", fontsize=8.0)
    ax_anova.axvline(0.26, color=COLORS["gray"], ls="--", lw=0.9)
    ax_anova.set_yticks(y, display)
    ax_anova.set_xlim(0.0, 1.08)
    ax_anova.set_xlabel(r"ANOVA $p$ value (Minkowski boost null)")
    ax_anova.set_title("Minkowski boost invariance", pad=7)
    _style_axes(ax_anova)
    _panel_label(ax_anova, "(a)")

    boost = e12["moduleC"]["pp_doppler"]
    eta = np.array([row["eta_boost"] for row in boost], dtype=float)
    delta = np.array([row["Delta_Weyl"] for row in boost], dtype=float)
    err = np.array([row["dipole_cv"][1] for row in boost], dtype=float)
    fit = e12["moduleC"]["log_delta_vs_eta"]
    xline = np.linspace(eta.min(), eta.max(), 200)
    yline = fit["prefactor"] * np.exp(fit["slope"] * xline)
    ax_doppler.errorbar(eta, delta, yerr=err, fmt="o", ms=5.5, capsize=2.5,
                        color=COLORS["blue"], ecolor=COLORS["blue"], label="observed")
    ax_doppler.semilogy(xline, yline, "-", color=COLORS["orange"], lw=1.4,
                        label="exponential fit")
    ax_doppler.semilogy(xline, fit["prefactor"] * np.exp(fit["expected"] * xline), "--",
                        color=COLORS["black"], lw=1.0,
                        label=rf"slope $={fit['expected']:.1f}$ reference")
    ax_doppler.text(0.04, 0.94,
                    f"log slope = {fit['slope']:.4f}\n$R^2={fit['r2']:.4f}$",
                    transform=ax_doppler.transAxes, ha="left", va="top", fontsize=8.5)
    ax_doppler.set_xlabel(r"Lorentz rapidity $\eta_b$")
    ax_doppler.set_ylabel(r"$\Delta_{\rm Weyl}$")
    ax_doppler.set_title("pp-wave Lorentz boost Doppler scaling", pad=7)
    ax_doppler.legend(frameon=False, fontsize=7.3, loc="lower right")
    _style_axes(ax_doppler)

    module_e = e12["moduleE"]
    cells = module_e["cell_stats"]
    alphas = sorted({float(v["alpha"]) for v in cells.values()})
    omegas = sorted({float(v["omega"]) for v in cells.values()})
    grid = np.zeros((len(alphas), len(omegas)), dtype=float)
    spread = np.zeros_like(grid)
    for i, alpha in enumerate(alphas):
        for j, omega in enumerate(omegas):
            key = f"a{alpha:.2f}_O{omega:.1f}"
            grid[i, j], spread[i, j] = cells[key]["dipole_cv"]
    image = ax_grid.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
    ax_grid.set_xticks(range(len(omegas)), [f"{v:.1f}" for v in omegas])
    ax_grid.set_yticks(range(len(alphas)), [f"{v:.2f}" for v in alphas])
    ax_grid.set_xlabel(r"Weyl amplitude $\Omega_W$")
    ax_grid.set_ylabel(r"Ricci coupling $\alpha$")
    for i in range(len(alphas)):
        for j in range(len(omegas)):
            ax_grid.text(j, i, rf"{grid[i,j]:.3f}" + "\n" + rf"$\pm${spread[i,j]:.3f}",
                         ha="center", va="center", fontsize=7.3,
                         color="white" if grid[i, j] < 0.070 else "black")
    cbar = fig.colorbar(image, ax=ax_grid, fraction=0.046, pad=0.035)
    cbar.set_label("dipole CV", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5, width=0.6, length=2.5)
    dec = module_e["decoders"]["orthogonal_raw"]
    ax_grid.set_title(
        f"Conformal $dS_4\\times$ pp-wave phase space ($n={module_e['n']}$)\n"
        f"$R^2(\\alpha)={dec['alpha_r2']:.3f}$;  $R^2(\\Omega_W)={dec['omega_r2']:.3f}$",
        pad=8, fontsize=10.2,
    )
    _panel_label(ax_grid, "(b)", x=-0.13, y=1.04)

    fig.suptitle("Lorentz covariance and Ricci-Weyl orthogonal decoding",
                 fontsize=13, fontweight="bold")
    return _save(fig, "fig4_boost_and_conformal_decoding",
                 "Lorentz covariance and Ricci-Weyl orthogonal decoding")


def make_fig5(e12: Dict[str, Any]) -> Tuple[Path, Path]:
    fig = plt.figure(figsize=(12.0, 6.4), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0])
    left = gs[0, 0].subgridspec(2, 1, height_ratios=[1.08, 1.0], hspace=0.42)
    right = gs[0, 1].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.42)
    ax_heat = fig.add_subplot(left[0, 0])
    ax_blind = fig.add_subplot(left[1, 0])
    ax_snr = fig.add_subplot(right[0, 0])
    ax_ablate = fig.add_subplot(right[1, 0])

    baseline = e12["moduleD"]["baseline_stats"]
    spacetimes = ["Mink", "dS4", "ppWave", "KasnerD", "Nariai", "Schwarzschild"]
    columns = [
        ("d_mm", r"$d_{\rm MM}$"),
        ("interval_sbdg_0.05", r"$S_{\rm BD}^{0.05}$"),
        ("interval_sbdg_0.1", r"$S_{\rm BD}^{0.10}$"),
        ("chain_chi2", r"chain $\chi^2$"),
        ("v7_050_dipole_cv", "V7 dipole"),
        ("v7_050_J3", r"V7 $J_3$"),
        ("v7_050_petrov_skew", "V7 skew"),
    ]
    raw = np.array([[baseline[sp][key][0] for key, _ in columns] for sp in spacetimes])
    zscore = np.zeros_like(raw)
    for j in range(raw.shape[1]):
        scale = max(float(raw[:, j].std()), 1e-12)
        zscore[:, j] = (raw[:, j] - float(raw[:, j].mean())) / scale
    zlim = max(1e-6, float(np.max(np.abs(zscore))))
    norm = TwoSlopeNorm(vmin=-zlim, vcenter=0.0, vmax=zlim)
    image = ax_heat.imshow(zscore, aspect="auto", cmap="RdBu_r", norm=norm)
    ax_heat.set_xticks(range(len(columns)), [label for _, label in columns], rotation=18, ha="right")
    ax_heat.set_yticks(range(len(spacetimes)), spacetimes)
    for i in range(raw.shape[0]):
        for j in range(raw.shape[1]):
            ax_heat.text(j, i, f"{raw[i,j]:.4g}", ha="center", va="center", fontsize=7.1,
                         color="white" if abs(zscore[i, j]) > 0.72 else "black")
    cbar = fig.colorbar(image, ax=ax_heat, fraction=0.040, pad=0.025)
    cbar.set_label("Column z-score", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.2, width=0.6, length=2.5)
    ax_heat.set_title("Six-spacetime baseline profiles (cell text: raw mean)", pad=7)
    _panel_label(ax_heat, "(a)")

    comparisons = ["ppWave_vs_KasnerD", "Mink_vs_Schwarzschild"]
    models = ["Eichhorn4", "dMM_SBD", "V7_parity"]
    model_labels = ["Eichhorn 4-feature", r"$d_{\rm MM}+S_{\rm BD}$", r"V7$_\mathrm{parity}$"]
    model_colors = [COLORS["gray"], COLORS["sky"], COLORS["orange"]]
    blind = e12["moduleD"]["blind_comparisons"]
    x = np.arange(len(comparisons), dtype=float)
    width = 0.24
    for idx, (model, label, color) in enumerate(zip(models, model_labels, model_colors)):
        vals = [blind[comp][model]["accuracy"] for comp in comparisons]
        ds = [blind[comp][model]["cohen_d"] for comp in comparisons]
        pos = x + (idx - 1) * width
        bars = ax_blind.bar(pos, vals, width, color=color, label=label)
        for bar, acc, d_value in zip(bars, vals, ds):
            ax_blind.text(bar.get_x() + bar.get_width() / 2, acc + 0.025,
                          f"{100*acc:.1f}%\n$d={d_value:.2f}$", ha="center", va="bottom",
                          fontsize=6.9)
    ax_blind.set_xticks(x, [r"pp-wave vs Kasner D", r"Mink vs Schwarzschild"])
    ax_blind.set_ylim(0.0, 1.24)
    ax_blind.set_ylabel("Blind accuracy")
    ax_blind.set_title("Frontier baselines versus V7 parity probes", pad=7)
    ax_blind.legend(frameon=False, fontsize=7.3, loc="upper left", ncol=1)
    _style_axes(ax_blind)

    ablation = e12["moduleD"]["waist_frac_ablation"]
    waist = np.array([row["waist_frac"] for row in ablation], dtype=float)
    snr_pp = np.array([row["SNR_pp_vs_Mink"] for row in ablation], dtype=float)
    snr_sch = np.array([row["SNR_Schw_vs_Mink"] for row in ablation], dtype=float)
    acc_j3 = np.array([row["pp_vs_KasnerD_J3_acc"] for row in ablation], dtype=float)
    acc_sk = np.array([row["pp_vs_KasnerD_petrov_acc"] for row in ablation], dtype=float)
    v3 = np.array([row["Schwarz_v3_dr"][0] for row in ablation], dtype=float)
    v3_err = np.array([row["Schwarz_v3_dr"][1] for row in ablation], dtype=float)

    ax_snr.plot(waist, snr_pp, "o-", color=COLORS["blue"], ms=5.5, lw=1.3,
                label="pp-wave / Mink SNR")
    ax_snr.plot(waist, snr_sch, "s-", color=COLORS["orange"], ms=5.5, lw=1.3,
                label="Schwarzschild / Mink SNR")
    ax_snr.set_xlabel(r"Waist fraction $f_w$")
    ax_snr.set_ylabel("Matched-amplitude SNR")
    ax_snr.set_title("Waist-neighborhood robustness: signal strength", pad=7)
    ax_snr.legend(frameon=False, fontsize=7.3, loc="upper left")
    _style_axes(ax_snr)
    _panel_label(ax_snr, "(b)")

    ax_ablate.plot(waist, acc_j3, "o-", color=COLORS["blue"], ms=5.2, lw=1.2,
                   label=r"$J_3$ accuracy")
    ax_ablate.plot(waist, acc_sk, "s-", color=COLORS["orange"], ms=5.2, lw=1.2,
                   label=r"$\mathrm{petrov\_skew}$ accuracy")
    ax_ablate.set_ylim(0.88, 1.015)
    ax_ablate.set_xlabel(r"Waist fraction $f_w$")
    ax_ablate.set_ylabel("Blind classification accuracy")
    ax_v3 = ax_ablate.twinx()
    ax_v3.errorbar(waist, v3, yerr=v3_err, fmt="D--", color=COLORS["green"], ms=5.0,
                   capsize=2.5, lw=1.1, label=r"Schwarzschild $v_3$-dr")
    ax_v3.set_ylabel(r"$v_3$-$dr$ correlation")
    ax_v3.tick_params(direction="out", length=3.0, width=0.7, labelsize=8.5)
    ax_ablate.legend(frameon=False, fontsize=7.2, loc="lower left")
    ax_v3.legend(frameon=False, fontsize=7.2, loc="lower right")
    max_nariai_cross = max(row["Nariai_v4_gt_v3_rate"] for row in ablation)
    ax_ablate.set_title(
        "Waist-neighborhood robustness: classification\n"
        f"Nariai $v_4>v_3$ rate = {100*max_nariai_cross:.0f}% at every $f_w$",
        pad=5, fontsize=9.8,
    )
    _style_axes(ax_ablate)

    fig.suptitle("Classical and 2026 baselines, blind head-to-head tests, and waist ablation",
                 fontsize=13, fontweight="bold")
    return _save(fig, "fig5_baselines_and_ablation",
                 "Classical and 2026 baselines, blind tests, and waist ablation")


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    data = {key: _load_json(path) for key, path in SUMMARY_PATHS.items()}
    outputs = [
        make_fig1(data["exp11"], data["exp12b"]),
        make_fig2(data["exp12"]),
        make_fig3(data["exp11"], data["exp12"], data["exp12b"]),
        make_fig4(data["exp12"]),
        make_fig5(data["exp12"]),
    ]
    for pdf, png in outputs:
        print(f"{pdf.relative_to(ROOT)} ({pdf.stat().st_size} bytes)")
        print(f"{png.relative_to(ROOT)} ({png.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
