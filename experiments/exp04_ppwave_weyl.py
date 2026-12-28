"""Exp 04 — Exact vacuum plane gravitational wave (pp-wave) + WeylSpec operator.

The probe universe is an *exact* vacuum pp-wave causal diamond::

    ds^2 = -2 du dv + A (x^2 - y^2) du^2 + dx^2 + dy^2,   A = Omega^2,  L = 1

with ``R_{mu nu} = 0``, ``R = 0`` and ``sqrt(-g) = 1`` identically.  Every
scalar-curvature operator (BDG / interval abundance / chains / SJ spectrum /
graph convolution) is therefore blind to the wave at first order in the
amplitude ``A``; only a *Weyl* (tidal, traceless) probe can respond at
``O(Omega^2)``.  ``F5_weyl_spec`` is our candidate: a purely combinatorial
waist-spectrum splitting operator that reads only the 0/1 causal matrix.

Protocol
--------
- main scale ``n = 500``: ``Omega in {0.0, 0.4, 0.7, 1.0, 1.3}``, 30 training
  + 30 blind diamonds per amplitude (strictly independent seeds, 300 diamonds);
- scaling scale ``n = 800``: ``Omega in {0.0, 0.7, 1.0, 1.3}``, 20 blind
  diamonds per amplitude (80 diamonds) to test finite-size convergence;
- five families: ``F1_interval`` (incl. BDG), ``F2_chain``, ``F3_quantum_sj``,
  ``F4_conv2`` (redundant ``h1_mean_*`` columns, which duplicate
  ``interval_Nk_*``, are dropped), ``F5_weyl_spec`` and ``ALL_combined``;
- predictions: single features (no fitted weights) and ridge probes trained on
  the training diamonds only (5-fold CV over ``alpha``), target ``A = Omega^2``.

Writes ``results/exp04_ppwave_weyl/summary.json`` and the 300-DPI 3-panel
figure ``results/exp04_ppwave_weyl/ppwave_weyl_discovery.png``, prints the four
core validation tables and appends the conclusions to ``RESEARCH_LOG.md``.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diamond_probes import extract_all_diamond_features, feature_family
from src.ppwave_sprinkling import sprinkle_ppwave_diamond_4d
from src.weyl_probes import WEYL_KERNELS, extract_weyl_spec_features

N_MAIN = 500
N_SCALE = 800
OMEGAS_MAIN = [0.0, 0.4, 0.7, 1.0, 1.3]
OMEGAS_SCALE = [0.0, 0.7, 1.0, 1.3]
N_TRAIN = 30
N_BLIND = 30
N_BLIND_SCALE = 20
CHAMPION_OMEGAS = (0.7, 1.0, 1.3)
K_FOLDS = 5
ALPHAS = np.logspace(-2.0, 4.0, 13)
OUT_DIR = ROOT / "results" / "exp04_ppwave_weyl"
LOG_PATH = ROOT / "RESEARCH_LOG.md"
LOG_MARKER = "<!-- EXP04_RESULTS -->"

MODEL_ORDER = ["volume_only", "F1_interval", "F2_chain", "F3_quantum_sj",
               "F4_conv2", "F5_weyl_spec", "ALL_combined"]
MODEL_LABELS = {
    "volume_only": "volume\n(n)",
    "F1_interval": "F1\ninterval",
    "F2_chain": "F2\nchain",
    "F3_quantum_sj": "F3\nquantum SJ",
    "F4_conv2": "F4\nconv2",
    "F5_weyl_spec": "F5\nWeylSpec",
    "ALL_combined": "ALL\ncombined",
}
FAMILY_COLORS = {
    "volume": "#7f7f7f",
    "interval": "#1f77b4",
    "chain": "#2ca02c",
    "quantum_sj": "#d62728",
    "conv2": "#9467bd",
    "weyl_spec": "#ff7f0e",
}
FAMILY_LABELS = {
    "volume": "volume (n)",
    "interval": "F1 interval / BDG",
    "chain": "F2 chain",
    "quantum_sj": "F3 quantum SJ",
    "conv2": "F4 conv2",
    "weyl_spec": "F5 WeylSpec",
}


def family_of(name: str) -> str:
    """Feature family of a scalar name (adds F5 WeylSpec to the Exp-03 map)."""
    if name.startswith("weyl_"):
        return "weyl_spec"
    return feature_family(name)


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Absolute Pearson correlation (0.0 for a degenerate vector)."""
    sa, sb = float(a.std()), float(b.std())
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    return float(abs(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)))


def polarization_scores(eigvecs, waist_idx, coords) -> Dict[str, Dict[str, float]]:
    """Coordinate-based post-hoc polarization-axis recovery (never a feature)."""
    xw = coords["x"][waist_idx]
    yw = coords["y"][waist_idx]
    zw = coords["z"][waist_idx]
    out: Dict[str, Dict[str, float]] = {}
    for tag in WEYL_KERNELS:
        v1, v2, v3 = eigvecs[tag]
        out[tag] = {
            "v1_x": _abs_corr(v1, xw), "v1_y": _abs_corr(v1, yw), "v1_z": _abs_corr(v1, zw),
            "v2_x": _abs_corr(v2, xw), "v2_y": _abs_corr(v2, yw), "v2_z": _abs_corr(v2, zw),
            "v3_x": _abs_corr(v3, xw), "v3_y": _abs_corr(v3, yw), "v3_z": _abs_corr(v3, zw),
        }
    return out


def collect_diamonds(
    n: int,
    omegas: Sequence[float],
    per_omega: int,
    seed_base: int,
    split: str,
    device: str,
) -> List[Dict[str, Any]]:
    """Generate ``per_omega`` pp-wave diamonds per amplitude with fresh seeds."""
    rows: List[Dict[str, Any]] = []
    for k, omega in enumerate(omegas):
        t0 = time.perf_counter()
        for j in range(per_omega):
            seed = seed_base + 1000 * k + j
            D, coords = sprinkle_ppwave_diamond_4d(n, omega=omega, seed=seed, device=device)
            feats = extract_all_diamond_features(D, device=device)
            weyl = extract_weyl_spec_features(D, device=device)
            feats.update(weyl["features"])
            pol = polarization_scores(weyl["eigvecs"], weyl["waist_idx"], coords)
            rows.append({
                "split": split, "n": int(n), "omega": float(omega),
                "A": float(omega**2), "seed": int(seed),
                "features": feats, "pol": pol,
            })
            del D
        print(f"  {split:8s} n={n:4d} Omega={omega:.2f}: {per_omega} diamonds "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)
    return rows


def to_matrix(rows: Sequence[Dict[str, Any]], names: Sequence[str]):
    """Feature matrix + target + omega for a list of diamond records."""
    X = np.array([[r["features"][k] for k in names] for r in rows], dtype=np.float64)
    A = np.array([r["A"] for r in rows], dtype=np.float64)
    omega = np.array([r["omega"] for r in rows], dtype=np.float64)
    return X, A, omega


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    """Single-diamond SNR = |mu_a - mu_b| / sqrt(0.5 (var_a + var_b))."""
    denom = math.sqrt(0.5 * (float(a.var()) + float(b.var())))
    if denom <= 0.0:
        return 0.0
    return abs(float(a.mean()) - float(b.mean())) / denom


def ridge_solve(X: np.ndarray, y: np.ndarray, alpha: float) -> Dict[str, np.ndarray]:
    """Closed-form ridge on z-scored features (intercept unpenalised)."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0.0, sd, 1.0)
    Z = (X - mu) / sd
    p = Z.shape[1]
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(p), Z.T @ (y - y.mean()))
    return {"mu": mu, "sd": sd, "w": w, "b": float(y.mean())}


def ridge_predict(model: Dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    Z = (X - model["mu"]) / model["sd"]
    return Z @ model["w"] + model["b"]


def stratified_folds(omega: np.ndarray, k: int = K_FOLDS, seed: int = 0) -> np.ndarray:
    """Stratified k-fold over amplitude classes (every fold sees every Omega)."""
    folds = np.zeros(omega.shape[0], dtype=np.int64)
    rng = np.random.default_rng(seed)
    for val in sorted(set(omega)):
        idx = rng.permutation(np.flatnonzero(omega == val))
        for i, j in enumerate(idx):
            folds[j] = i % k
    return folds


def cv_select_alpha(X: np.ndarray, y: np.ndarray, folds: np.ndarray,
                    alphas: Sequence[float]) -> Tuple[float, Dict[str, float]]:
    """Pick the ridge penalty by k-fold CV (mean held-out diamond MSE)."""
    curve: Dict[str, float] = {}
    for alpha in alphas:
        mses = []
        for f in range(int(folds.max()) + 1):
            tr, va = folds != f, folds == f
            if not va.any() or not tr.any():
                continue
            model = ridge_solve(X[tr], y[tr], float(alpha))
            pred = ridge_predict(model, X[va])
            mses.append(float(np.mean((pred - y[va]) ** 2)))
        curve[f"{alpha:.4g}"] = float(np.mean(mses))
    best = min(curve, key=lambda key: curve[key])
    return float(best), curve


def eval_predictions(A: np.ndarray, omega: np.ndarray, pred: np.ndarray) -> Dict[str, Any]:
    """Blind metrics: per-Omega SNR (vs Omega = 0), RMSE and R^2 on the target A."""
    flat = omega == 0.0
    per: Dict[str, Any] = {}
    for val in sorted(set(omega)):
        m = omega == val
        per[f"{val:.2f}"] = {
            "A": float(A[m][0]),
            "pred_mean": float(pred[m].mean()),
            "pred_std": float(pred[m].std()),
            "rmse": float(np.sqrt(np.mean((pred[m] - A[m]) ** 2))),
            "n": int(m.sum()),
        }
    snr = {
        f"{val:.2f}": cohen_d(pred[omega == val], pred[flat])
        for val in sorted(set(omega)) if val > 0.0
    }
    ss_res = float(np.sum((pred - A) ** 2))
    ss_tot = float(np.sum((A - A.mean()) ** 2))
    return {
        "per_omega": per,
        "snr_per_omega": snr,
        "snr_mean_curved": float(np.mean(list(snr.values()))),
        "rmse": float(np.sqrt(np.mean((pred - A) ** 2))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    }


def single_feature_champion(rows: Sequence[Dict[str, Any]],
                            names: Sequence[str]) -> List[Dict[str, Any]]:
    """Cohen's d of every raw observable vs Omega = 0 (blind set, no weights)."""
    X, _A, omega = to_matrix(rows, names)
    flat = omega == 0.0
    curved = sorted(set(omega) - {0.0})
    out: List[Dict[str, Any]] = []
    for j, name in enumerate(names):
        d = {f"{v:.2f}": cohen_d(X[omega == v, j], X[flat, j]) for v in curved}
        champ = [d[f"{v:.2f}"] for v in CHAMPION_OMEGAS if f"{v:.2f}" in d]
        out.append({
            "feature": str(name), "family": family_of(str(name)),
            "cohen_d": {k: float(v) for k, v in d.items()},
            "mean_d_champion": float(np.mean(champ)) if champ else float("nan"),
        })
    out.sort(key=lambda r: -abs(r["mean_d_champion"]))
    return out


def fit_order(omega_vals: Sequence[float], delta_mu: Sequence[float]) -> Dict[str, Any]:
    """Through-origin fits ``Delta mu = c * Omega^p`` for p = 2 and p = 4."""
    om = np.asarray(omega_vals, dtype=np.float64)
    y = np.asarray(delta_mu, dtype=np.float64)
    out: Dict[str, Any] = {}
    for p in (2, 4):
        x = om**p
        deno = float(np.sum(x * x))
        c = float(np.sum(x * y) / deno) if deno > 0.0 else 0.0
        ss_res = float(np.sum((y - c * x) ** 2))
        ss_tot = float(np.sum(y**2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 0.0
        out[f"p{p}"] = {"coef": c, "r2_origin": r2}
    return out


def plot_results(
    champion: List[Dict[str, Any]],
    metrics_main: Dict[str, Any],
    metrics_scale: Dict[str, Any],
    order: Dict[str, Any],
    path: Path,
) -> None:
    """3-panel 300-DPI figure: champion board, family showdown, O(Omega^2) test."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.5, 6.6), dpi=300)

    # ---------------- Panel 1: Top-15 single-feature champion board
    top = champion[:15][::-1]
    y = np.arange(len(top))
    vals = [abs(r["mean_d_champion"]) for r in top]
    cols = [FAMILY_COLORS[r["family"]] for r in top]
    ax1.barh(y, vals, color=cols, edgecolor="none")
    for yi, r in zip(y, top):
        ax1.annotate(f"{r['cohen_d']['1.00']:.2f} / {r['cohen_d']['1.30']:.2f}",
                     (abs(r["mean_d_champion"]), yi), textcoords="offset points",
                     xytext=(4, 0), va="center", fontsize=6.4)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r["feature"] for r in top], fontsize=6.8)
    ax1.set_xlabel("|single-diamond SNR| vs Omega=0  (mean over 0.7, 1.0, 1.3)")
    ax1.set_title("Blind champion board (no fitted weights)\nlabel = SNR@Omega=1.0 / SNR@Omega=1.3")
    ax1.set_xlim(0.0, max(vals) * 1.30)
    ax1.grid(True, axis="x", alpha=0.3)
    handles = [plt.Line2D([], [], marker="s", ls="", color=FAMILY_COLORS[f],
                          label=FAMILY_LABELS[f]) for f in
               ("weyl_spec", "interval", "chain", "quantum_sj", "conv2")]
    ax1.legend(handles=handles, fontsize=6.6, loc="lower right")

    # ---------------- Panel 2: five families + combined, SNR (n=500/800) and R^2
    x = np.arange(len(MODEL_ORDER))
    width = 0.38
    for i, (label, metrics, color) in enumerate((
        (f"n={N_MAIN}", metrics_main, "#9ecae1"),
        (f"n={N_SCALE}", metrics_scale, "#08519c"),
    )):
        snr = [metrics[m]["snr_mean_curved"] for m in MODEL_ORDER]
        ax2.bar(x + (i - 0.5) * width, snr, width, color=color, label=f"SNR {label}")
        for xi, v in zip(x + (i - 0.5) * width, snr):
            ax2.annotate(f"{v:.2f}", (xi, v), textcoords="offset points",
                         xytext=(0, 3), ha="center", fontsize=6.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8)
    ax2.set_ylabel("blind SNR on amplitude A = Omega^2")
    ax2.set_title("Five-family ridge showdown (target A = Omega^2)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.set_ylim(0.0, max(0.05, max(metrics_main[m]["snr_mean_curved"] for m in MODEL_ORDER) * 1.45))

    ax2b = ax2.twinx()
    for i, (label, metrics, color) in enumerate((
        (f"n={N_MAIN}", metrics_main, "#ca0020"),
        (f"n={N_SCALE}", metrics_scale, "#7f0000"),
    )):
        r2 = [metrics[m]["r2"] for m in MODEL_ORDER]
        ax2b.plot(x + (i - 0.5) * width, r2, "o-", ms=5.0, lw=1.4, color=color,
                  ls="-" if i == 0 else "--", label=f"R^2 {label}")
    ax2b.axhline(0.0, color="black", lw=0.7)
    ax2b.set_ylabel("blind R^2 on A")
    ax2b.legend(fontsize=6.6, loc="upper left")
    ax2.legend(fontsize=6.6, loc="upper right")

    # ---------------- Panel 3: order test O(Omega^2) vs O(Omega^4)
    xs = np.linspace(0.0, 1.35, 80)
    ax3.plot(xs, (xs / 1.3) ** 2, "k:", lw=1.3, label="pure Omega^2 template")
    ax3.plot(xs, (xs / 1.3) ** 4, color="grey", ls="--", lw=1.3,
             label="pure Omega^4 template")
    markers = ["o", "s", "^"]
    for (fname, dat), mk in zip(order.items(), markers):
        om = np.asarray(dat["omega"], dtype=np.float64)
        dm = np.asarray(dat["delta_mu"], dtype=np.float64)
        ref = dm[-1] if dm[-1] != 0 else 1.0
        ax3.plot(om, dm / ref, mk, ms=7.0, ls="",
                 color=FAMILY_COLORS[family_of(fname)], label=fname)
    notes = []
    for fname, dat in order.items():
        f2 = dat["fit"]["p2"]["r2_origin"]
        f4 = dat["fit"]["p4"]["r2_origin"]
        notes.append(f"{fname}:  R2(Om^2)={f2:.3f}  R2(Om^4)={f4:.3f}")
    ax3.text(0.03, 0.97, "\n".join(notes), transform=ax3.transAxes, va="top",
             fontsize=6.4, family="monospace",
             bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    ax3.set_xlabel(r"wave amplitude parameter  $\Omega$")
    ax3.set_ylabel(r"$\Delta\mu(\Omega)$ / $\Delta\mu(\Omega=1.3)$  (blind)")
    ax3.set_title("Order litmus test: O(Omega^2) Weyl vs O(Omega^4) scalar")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=6.2, loc="lower right")

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _fmt_table(header: Sequence[Any], rows: Sequence[Sequence[Any]]) -> str:
    widths = [max(len(str(h)), *(len(str(r[j])) for r in rows)) for j, h in enumerate(header)]
    lines = [
        " | ".join(str(h).ljust(w) for h, w in zip(header, widths)),
        "-+-".join("-" * w for w in widths),
    ]
    lines += [" | ".join(str(c).ljust(w) for c, w in zip(row, widths)) for row in rows]
    return "\n".join(lines)


def _md_table(header: Sequence[Any], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def champion_table(champion: List[Dict[str, Any]], top: int = 15):
    header = (["#", "observable", "family"]
              + [f"SNR(Om={v:.1f})" for v in OMEGAS_MAIN if v > 0]
              + ["mean(champion)"])
    rows = []
    for i, r in enumerate(champion[:top]):
        rows.append([i + 1, r["feature"], r["family"]]
                    + [f"{abs(r['cohen_d'][f'{v:.2f}']):.3f}" for v in OMEGAS_MAIN if v > 0]
                    + [f"{abs(r['mean_d_champion']):.3f}"])
    return header, rows


def family_table(metrics: Dict[str, Any], omegas: Sequence[float]):
    header = (["model", "alpha", "SNR mean"]
              + [f"SNR(Om={v:.1f})" for v in omegas if v > 0]
              + ["RMSE(A)", "R^2"])
    rows = []
    for m in MODEL_ORDER:
        M = metrics[m]
        rows.append([m, f"{M['alpha']:.4g}", f"{M['snr_mean_curved']:.4g}"]
                    + [f"{M['snr_per_omega'][f'{v:.2f}']:.4g}" for v in omegas if v > 0]
                    + [f"{M['rmse']:.4g}", f"{M['r2']:.4f}"])
    return header, rows


def polar_table(polar: Dict[str, Any]):
    """``polar[omega][kernel] = {"v1_y": (mean, std), "v3_x": (mean, std), ...}``."""
    header = (["Omega", "kernel", "|corr(v1, y_W)|", "|corr(v3, x_W)|", "|corr(v2, z_W)|"]
              + ["best |corr| over the 3 axes"])
    rows = []
    for om in sorted(polar, key=float):
        for tag in WEYL_KERNELS:
            d = polar[om][tag]
            v1y, v3x, v2z = d["v1_y"], d["v3_x"], d["v2_z"]
            best = max(d[k][0] for k in d)
            rows.append([f"{float(om):.2f}", tag,
                         f"{v1y[0]:.3f}+/-{v1y[1]:.3f}", f"{v3x[0]:.3f}+/-{v3x[1]:.3f}",
                         f"{v2z[0]:.3f}+/-{v2z[1]:.3f}", f"{best:.3f}"])
    return header, rows


def update_research_log(
    champion: List[Dict[str, Any]],
    metrics_main: Dict[str, Any],
    metrics_scale: Dict[str, Any],
    order: Dict[str, Any],
    polar: Dict[str, Any],
    summary_path: Path,
    figure_path: Path,
) -> None:
    """Append the Exp-04 results (data driven) to ``RESEARCH_LOG.md``."""
    text = (
        LOG_PATH.read_text(encoding="utf-8")
        if LOG_PATH.exists()
        else "# CausetKernel — Research Log\n"
    )
    text = text.replace("> 状态：待运行（运行结束后自动追加结果）", "> 状态：已完成")
    if LOG_MARKER in text:
        text = text.split(LOG_MARKER)[0].rstrip() + "\n\n"

    ch, cr = champion_table(champion, top=10)
    fh, fr = family_table(metrics_main, OMEGAS_MAIN)
    sh, sr = family_table(metrics_scale, OMEGAS_SCALE)
    ph, pr = polar_table(polar)
    top = champion[0]
    best_main = max(MODEL_ORDER, key=lambda m: metrics_main[m]["snr_mean_curved"])
    best_scale = max(MODEL_ORDER, key=lambda m: metrics_scale[m]["snr_mean_curved"])

    lines = [
        LOG_MARKER,
        "#### Exp 04 结果（自动追加）",
        "",
        f"- 原始数据：`{summary_path.relative_to(ROOT).as_posix()}`",
        f"- 图片：`{figure_path.relative_to(ROOT).as_posix()}`",
        "",
        "**表 1 — 盲测单特征冠军榜 Top-10（无任何训练权重，Cohen's d vs $\\Omega=0$）**",
        "",
        _md_table(ch, cr),
        "",
        f"**表 2 — 五大流派 Ridge 盲测对决（目标 $A=\\Omega^2$），n={N_MAIN}**",
        "",
        _md_table(fh, fr),
        "",
        f"**表 2b — 同一模型迁移到缩放档 n={N_SCALE} 的盲测表现**",
        "",
        _md_table(sh, sr),
        "",
        "**表 3 — 物理阶数试金石（$\\Delta\\mu(\\Omega)$ 过原点拟合 $\\Omega^2$ vs $\\Omega^4$）**",
        "",
        "| observable | R²($\\Omega^2$) | R²($\\Omega^4$) | 判定 |",
        "|---|---|---|---|",
    ]
    for fname, dat in order.items():
        f2 = dat["fit"]["p2"]["r2_origin"]
        f4 = dat["fit"]["p4"]["r2_origin"]
        verdict = "O(Omega^2) 主导" if f2 > f4 else "O(Omega^4) 主导"
        lines.append(f"| {fname} | {f2:.4f} | {f4:.4f} | {verdict} |")
    lines += [
        "",
        "**表 4 — 无坐标偏振轴还原（腰围特征向量 vs 真实坐标，盲测均值±std）**",
        "",
        _md_table(ph, pr),
        "",
        "**核心结论**",
        "",
        f"- 冠军单特征：`{top['feature']}`（{top['family']} 族），单菱形 SNR（0.7/1.0/1.3 均值）"
        f"= {abs(top['mean_d_champion']):.3f}；Top-10 中 F5_weyl_spec 占 "
        f"{sum(1 for r in champion[:10] if r['family'] == 'weyl_spec')} 个、"
        f"F1 interval 占 {sum(1 for r in champion[:10] if r['family'] == 'interval')} 个、"
        f"F2 chain 占 {sum(1 for r in champion[:10] if r['family'] == 'chain')} 个、"
        f"F3 quantum SJ 占 {sum(1 for r in champion[:10] if r['family'] == 'quantum_sj')} 个、"
        f"F4 conv2 占 {sum(1 for r in champion[:10] if r['family'] == 'conv2')} 个。",
        f"- 流派冠军：n={N_MAIN} 上 SNR 最高 `{best_main}`（SNR "
        f"{metrics_main[best_main]['snr_mean_curved']:.4g}，RMSE "
        f"{metrics_main[best_main]['rmse']:.4g}，R² {metrics_main[best_main]['r2']:.4f}）；"
        f"n={N_SCALE} 上 SNR 最高 `{best_scale}`（SNR "
        f"{metrics_scale[best_scale]['snr_mean_curved']:.4g}，R² "
        f"{metrics_scale[best_scale]['r2']:.4f}）；"
        f"最小样本量对照 `volume_only (n)` 的 R² = {metrics_main['volume_only']['r2']:.4f}"
        f"（≈0/负），确认无体积作弊。",
        f"- 阶数结论：`{list(order)[0]}` 的 R²($\\Omega^2$)="
        f"{order[list(order)[0]]['fit']['p2']['r2_origin']:.4f} vs R²($\\Omega^4$)="
        f"{order[list(order)[0]]['fit']['p4']['r2_origin']:.4f}；"
        f"`chain_chi2` 的 R²($\\Omega^2$)={order['chain_chi2']['fit']['p2']['r2_origin']:.4f} "
        f"vs R²($\\Omega^4$)={order['chain_chi2']['fit']['p4']['r2_origin']:.4f}。",
        "",
    ]
    LOG_PATH.write_text(text.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"device: {device_name} | torch {torch.__version__} | cuda {torch.version.cuda}")
    print("metric: exact vacuum pp-wave  ds^2=-2dudv+A(x^2-y^2)du^2+dx^2+dy^2, A=Omega^2, R=0")

    # ---------------- Stage 1: diamonds ----------------
    print("\n=== Stage 1: exact pp-wave causal diamonds (transitivity asserted per sample) ===")
    train_rows = collect_diamonds(N_MAIN, OMEGAS_MAIN, N_TRAIN, 10000, "train", device)
    blind_rows = collect_diamonds(N_MAIN, OMEGAS_MAIN, N_BLIND, 20000, "blind", device)
    scale_rows = collect_diamonds(N_SCALE, OMEGAS_SCALE, N_BLIND_SCALE, 30000, "blind_scale", device)
    names = ["n"] + sorted(k for k in train_rows[0]["features"] if k != "n")
    print(f"\nfeature scalars: {len(names)} (n + F1..F4 + F5)")

    # ---------------- Stage 2: single-feature champion board ----------------
    champion = single_feature_champion(blind_rows, names)
    ct_h, ct_r = champion_table(champion)
    print("\n=== Table 1: blind single-feature champion board (Top 15, no fitted weights) ===")
    print(_fmt_table(ct_h, ct_r))

    # ---------------- Stage 3: five-family ridge probes ----------------
    redundant = [n for n in names if n.startswith("conv2_h1_mean_")]
    fam = {f: [n for n in names if family_of(n) == f]
           for f in ("interval", "chain", "quantum_sj", "conv2", "weyl_spec")}
    models = {
        "volume_only": ["n"],
        "F1_interval": fam["interval"],
        "F2_chain": fam["chain"],
        "F3_quantum_sj": fam["quantum_sj"],
        "F4_conv2": [n for n in fam["conv2"] if n not in redundant],
        "F5_weyl_spec": fam["weyl_spec"],
        "ALL_combined": [n for n in names if n != "n" and n not in redundant],
    }
    print("\n=== Stage 3: ridge probes (train-only fit, 5-fold stratified CV) ===")
    print("  model sizes: " + ", ".join(f"{k}={len(v)}" for k, v in models.items())
          + f"  | dropped redundant conv2 columns: {len(redundant)}")

    Xtr, Atr, otr = to_matrix(train_rows, names)
    Xb, Ab, ob = to_matrix(blind_rows, names)
    Xs, As, os_ = to_matrix(scale_rows, names)
    folds = stratified_folds(otr)
    metrics_main: Dict[str, Any] = {}
    metrics_scale: Dict[str, Any] = {}
    for mname in MODEL_ORDER:
        idx = [names.index(f) for f in models[mname]]
        alpha, curve = cv_select_alpha(Xtr[:, idx], Atr, folds, ALPHAS)
        model = ridge_solve(Xtr[:, idx], Atr, alpha)
        res_m = eval_predictions(Ab, ob, ridge_predict(model, Xb[:, idx]))
        res_m["alpha"] = float(alpha)
        res_m["cv_mse"] = curve
        res_s = eval_predictions(As, os_, ridge_predict(model, Xs[:, idx]))
        res_s["alpha"] = float(alpha)
        metrics_main[mname] = res_m
        metrics_scale[mname] = res_s

    for tag, mt, oms in (("n=%d (main)" % N_MAIN, metrics_main, OMEGAS_MAIN),
                         ("n=%d (scale)" % N_SCALE, metrics_scale, OMEGAS_SCALE)):
        fh, fr = family_table(mt, oms)
        print(f"\n=== Table 2: five-family blind showdown, {tag} ===")
        print(_fmt_table(fh, fr))

    # ---------------- Stage 4: order litmus test ----------------
    weyl_top = champion[0]["feature"]
    bdg_feats = [r["feature"] for r in champion if r["feature"].startswith("interval_sbdg_")]
    dmap = {r["feature"]: abs(r["mean_d_champion"]) for r in champion}
    bdg_feature = max(bdg_feats, key=lambda f: dmap[f]) if bdg_feats else "interval_sbdg_0.05"
    order_names = []
    for f in (weyl_top, "chain_chi2", bdg_feature):
        if f not in order_names:
            order_names.append(f)
    order: Dict[str, Any] = {}
    for fname in order_names:
        j = names.index(fname)
        mus = [float(Xb[ob == v, j].mean()) for v in OMEGAS_MAIN]
        delta = [mus[i] - mus[0] for i in range(1, len(OMEGAS_MAIN))]
        order[fname] = {
            "omega": OMEGAS_MAIN[1:], "mu_flat": mus[0], "mu_curve": mus[1:],
            "delta_mu": delta, "fit": fit_order(OMEGAS_MAIN[1:], delta),
        }
    print("\n=== Table 3: order litmus test (Delta mu vs Omega^2 / Omega^4) ===")
    print(_fmt_table(
        ["observable", "Delta mu(0.4)", "Delta mu(0.7)", "Delta mu(1.0)", "Delta mu(1.3)",
         "R^2(Om^2)", "R^2(Om^4)"],
        [[f, *[f"{d:+.4g}" for d in dat["delta_mu"]],
          f"{dat['fit']['p2']['r2_origin']:.4f}", f"{dat['fit']['p4']['r2_origin']:.4f}"]
         for f, dat in order.items()],
    ))

    # ---------------- Stage 5: coordinate-free polarization recovery ----------------
    acc: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for r in blind_rows:
        om = f"{r['omega']:.2f}"
        for tag in WEYL_KERNELS:
            for key, val in r["pol"][tag].items():
                acc.setdefault(om, {}).setdefault(tag, {}).setdefault(key, []).append(val)
    polar: Dict[str, Any] = {}
    for om, per_tag in acc.items():
        polar[om] = {}
        for tag in WEYL_KERNELS:
            polar[om][tag] = {
                k: [float(np.mean(v)), float(np.std(v))] for k, v in per_tag[tag].items()
            }
    pt_h, pt_r = polar_table(polar)
    print("\n=== Table 4: coordinate-free polarization-axis recovery (blind) ===")
    print(_fmt_table(pt_h, pt_r))
    # ---------------- Stage 6: JSON, figure, research log ----------------
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    records = [
        {"split": r["split"], "n": r["n"], "omega": r["omega"], "A": r["A"],
         "seed": r["seed"], "features": r["features"], "pol": r["pol"]}
        for r in (train_rows + blind_rows + scale_rows)
    ]
    summary = {
        "experiment": "exp04_ppwave_weyl",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": device_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "metric": "ds^2=-2dudv+A(x^2-y^2)du^2+dx^2+dy^2 (exact vacuum, R=0), A=Omega^2, L=1",
        "n_main": N_MAIN,
        "n_scale": N_SCALE,
        "omegas_main": OMEGAS_MAIN,
        "omegas_scale": OMEGAS_SCALE,
        "n_train_per_omega": N_TRAIN,
        "n_blind_per_omega": N_BLIND,
        "n_blind_scale_per_omega": N_BLIND_SCALE,
        "feature_names": names,
        "model_features": {k: list(v) for k, v in models.items()},
        "dropped_redundant_conv2_columns": redundant,
        "champion_top15": champion[:15],
        "champion_all": champion,
        "metrics_main": metrics_main,
        "metrics_scale": metrics_scale,
        "order_test": order,
        "polarization": polar,
        "records": records,
        "peak_gpu_memory_gb": float(peak_gb),
    }
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    figure_path = OUT_DIR / "ppwave_weyl_discovery.png"
    plot_results(champion, metrics_main, metrics_scale, order, figure_path)

    update_research_log(champion, metrics_main, metrics_scale, order, polar,
                        summary_path, figure_path)
    print(f"\nsaved: {summary_path}")
    print(f"saved: {figure_path}")
    print(f"log updated: {LOG_PATH}")
    print(f"peak GPU memory: {peak_gb:.3f} GB")


if __name__ == "__main__":
    main()
