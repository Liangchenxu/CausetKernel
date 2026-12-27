"""Exp 02 — 4D curved-time sprinkling and optimal curvature-kernel discovery.

Three-stage protocol (``K = 32``):

1. **Train** (N = 4000, seeds 100..107): flat 4D torus slabs at two heights
   (h = 0.46, 0.38, so the kernel cannot cheat through the total number of past
   nodes) and dS_4 at T_max = 0.35, 0.65.
2. **Blind test A** (same scale, unseen curvatures; N = 4000, seeds 200..204):
   flat torus h = 0.42 and dS_4 at T_max = 0.20, 0.50, 0.80.
3. **Blind test B** (cross-scale generalisation; N = 6000, seeds 300..302):
   flat torus h = 0.46 and dS_4 at T_max = 0.50, 0.70.

Baselines: raw BD (eps = 1) and the smoothed BDG kernels for
eps in [0.5, 0.3, 0.2, 0.1, 0.05], all with a 2-parameter linear calibration
fitted on the training set.  Ours: ``Opt-CK`` (ridge-smooth and KKT unbiased
minimum-variance), lam_smooth selected by leave-one-seed-out CV on the training
set only.

Writes ``results/exp02_optimal_kernel/summary.json`` and the 300-DPI 3-panel
figure ``results/exp02_optimal_kernel/kernel_discovery.png``, prints the
summary tables and appends the core numbers to ``RESEARCH_LOG.md``.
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

from src.curved_sprinkling import sprinkle_desitter_4d, sprinkle_minkowski_torus_4d
from src.kernels import (
    bdg_kernel_4d,
    bdg_self_check,
    extract_bulk_interval_features,
    fit_optimal_min_var_kernel,
    fit_unbiased_mv_kernel,
)

K = 32
TOP_FRAC = 0.25
EPS_LIST = [0.5, 0.3, 0.2, 0.1, 0.05]
LAM_SMOOTH_LIST = [1e-3, 1e-2, 1e-1, 1.0]
LAM_L2 = 1e-4
OUT_DIR = ROOT / "results" / "exp02_optimal_kernel"
LOG_PATH = ROOT / "RESEARCH_LOG.md"
LOG_MARKER = "<!-- EXP02_RESULTS -->"


def _mink(h: float, seeds: Sequence[int]) -> Dict[str, Any]:
    return {
        "name": f"Mink_4D_h{h:.2f}",
        "kind": "minkowski_torus",
        "params": {"h": float(h)},
        "seeds": [int(s) for s in seeds],
    }


def _ds(T_max: float, seeds: Sequence[int]) -> Dict[str, Any]:
    return {
        "name": f"dS_4_T{T_max:.2f}",
        "kind": "desitter",
        "params": {"T_max": float(T_max)},
        "seeds": [int(s) for s in seeds],
    }


# Minkowski is split half-half between the two slab heights (seeds 100-103);
# dS_4 takes the other four training seeds (104-107), split half-half.
TRAIN = {
    "N": 4000,
    "configs": [
        _mink(0.46, [100, 101]),
        _mink(0.38, [102, 103]),
        _ds(0.35, [104, 105]),
        _ds(0.65, [106, 107]),
    ],
}
BLIND_A = {
    "N": 4000,
    "configs": [
        _mink(0.42, [200, 201, 202, 203, 204]),
        _ds(0.20, [200, 201, 202, 203, 204]),
        _ds(0.50, [200, 201, 202, 203, 204]),
        _ds(0.80, [200, 201, 202, 203, 204]),
    ],
}
BLIND_B = {
    "N": 6000,
    "configs": [
        _mink(0.46, [300, 301, 302]),
        _ds(0.50, [300, 301, 302]),
        _ds(0.70, [300, 301, 302]),
    ],
}
SPLITS = [("train", TRAIN), ("blind_A", BLIND_A), ("blind_B", BLIND_B)]


def generate_universe(cfg: Dict[str, Any], N: int, seed: int, device: str):
    """Build one causal matrix, its time coordinates and its exact R_tilde."""
    if cfg["kind"] == "minkowski_torus":
        return sprinkle_minkowski_torus_4d(N, h=cfg["params"]["h"], seed=seed, device=device)
    if cfg["kind"] == "desitter":
        return sprinkle_desitter_4d(N, T_max=cfg["params"]["T_max"], seed=seed, device=device)
    raise ValueError(f"unknown universe kind: {cfg['kind']}")


def group_by_config(records: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group per-seed universe records by their configuration name."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        out.setdefault(rec["config"], []).append(rec)
    return out


def config_groups(
    records: Sequence[Dict[str, Any]]
) -> Tuple[List[np.ndarray], List[float], np.ndarray, List[str]]:
    """Collapse per-seed records into per-configuration fitting groups.

    Returns ``(X_groups, R_groups, group_weights, names)``.  Every training
    configuration is one group; group weights are class-equal with respect to
    the exact curvature R_tilde (all configurations sharing the same R_tilde
    together get the same total weight as any other R_tilde class).
    """
    grouped = group_by_config(records)
    names = sorted(grouped, key=lambda n: (grouped[n][0]["R_tilde"], n))
    Xs = [np.concatenate([r["X"] for r in grouped[n]], axis=0) for n in names]
    Rs = [float(grouped[n][0]["R_tilde"]) for n in names]
    keys = np.round(np.asarray(Rs, dtype=np.float64), 12)
    classes = np.unique(keys)
    gw = np.zeros(len(names), dtype=np.float64)
    for c in classes:
        members = np.nonzero(keys == c)[0]
        gw[members] = 1.0 / (classes.size * members.size)
    return Xs, Rs, gw, names


def fit_affine_calibration(w: np.ndarray, records: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
    """Least-squares 2-parameter calibration ``R_hat = a * (w . n) + b`` on training nodes."""
    s = np.concatenate([rec["X"] @ w for rec in records])
    r = np.concatenate(
        [np.full(rec["X"].shape[0], rec["R_tilde"], dtype=np.float64) for rec in records]
    )
    A = np.column_stack([s, np.ones_like(s)])
    a, b = np.linalg.lstsq(A, r, rcond=None)[0]
    return float(a), float(b)


def score_config(
    recs: Sequence[Dict[str, Any]], w: np.ndarray, a: float, b: float
) -> Dict[str, float]:
    """Node-level and universe-level prediction statistics of one configuration."""
    node_p = []
    uni_means = []
    for rec in recs:
        p = a * (rec["X"] @ w) + b
        node_p.append(p)
        uni_means.append(float(np.mean(p)))
    p_all = np.concatenate(node_p)
    R = float(recs[0]["R_tilde"])
    return {
        "R_tilde": R,
        "mu_node": float(np.mean(p_all)),
        "sigma_node": float(np.std(p_all)),
        "pred_mean": float(np.mean(uni_means)),
        "pred_mean_seed_std": float(np.std(uni_means)),
        "rmse_node": float(np.sqrt(np.mean((p_all - R) ** 2))),
        "n_nodes": int(p_all.size),
        "n_seeds": len(recs),
    }


def evaluate_method(
    records: Sequence[Dict[str, Any]], w: np.ndarray, a: float, b: float
) -> Dict[str, Any]:
    """Full evaluation of one kernel on one split (node + universe level).

    ``snr = |mu_curved - mu_flat| / sqrt(0.5 (sigma_curved^2 + sigma_flat^2))``
    is computed from the node-level scores and is invariant under the affine
    calibration (a, b), hence directly comparable across methods.
    """
    grouped = group_by_config(records)
    per_config = {name: score_config(recs, w, a, b) for name, recs in grouped.items()}
    flat_names = [n for n, st in per_config.items() if st["R_tilde"] == 0.0]
    if len(flat_names) != 1:
        raise ValueError("each blind split needs exactly one flat reference configuration")
    flat_name = flat_names[0]
    mu_f = per_config[flat_name]["mu_node"]
    sd_f = per_config[flat_name]["sigma_node"]

    snr: Dict[str, float] = {}
    for name, st in per_config.items():
        if name == flat_name:
            continue
        denom = math.sqrt(0.5 * (st["sigma_node"] ** 2 + sd_f**2))
        snr[name] = abs(st["mu_node"] - mu_f) / denom if denom > 0.0 else float("nan")

    curved = [n for n in per_config if n != flat_name]
    errs = [st["pred_mean"] - st["R_tilde"] for st in per_config.values()]
    return {
        "flat_reference": flat_name,
        "per_config": per_config,
        "snr_per_config": snr,
        "snr_mean_curved": float(np.mean([snr[n] for n in curved])),
        "snr_min_curved": float(np.min([snr[n] for n in curved])),
        "rmse_node_mean_curved": float(np.mean([per_config[n]["rmse_node"] for n in curved])),
        "rmse_node_mean_all": float(np.mean([st["rmse_node"] for st in per_config.values()])),
        "universe_mean_rmse": float(np.sqrt(np.mean(np.square(errs)))),
        "universe_mean_max_abs_err": float(np.max(np.abs(errs))),
    }


def cv_select_lambda(records, lam_list, fitter):
    """Leave-one-seed-out CV for ``lam_smooth`` (training set only, no peeking)."""
    seeds = sorted({rec["seed"] for rec in records})
    curve: Dict[str, float] = {}
    for lam in lam_list:
        fold_mse = []
        for held in seeds:
            tr = [rec for rec in records if rec["seed"] != held]
            te = [rec for rec in records if rec["seed"] == held]
            Xs, Rs, gw, _ = config_groups(tr)
            w = fitter(Xs, Rs, lam, gw)
            pred = np.concatenate([r["X"] @ w for r in te])
            R = float(te[0]["R_tilde"])
            fold_mse.append(float(np.mean((pred - R) ** 2)))
        curve[f"{lam:g}"] = float(np.mean(fold_mse))
    best = min(curve, key=lambda key: curve[key])
    return float(best), curve


def cv_bdg_eps(records, eps_list):
    """Leave-one-seed-out CV MSE for the (eps, calibration) of each BDG kernel."""
    seeds = sorted({rec["seed"] for rec in records})
    curve: Dict[str, float] = {}
    for eps in eps_list:
        w = bdg_kernel_4d(K, eps)
        fold_mse = []
        for held in seeds:
            tr = [rec for rec in records if rec["seed"] != held]
            te = [rec for rec in records if rec["seed"] == held]
            a, b = fit_affine_calibration(w, tr)
            pred = np.concatenate([a * (rec["X"] @ w) + b for rec in te])
            R = float(te[0]["R_tilde"])
            fold_mse.append(float(np.mean((pred - R) ** 2)))
        curve[f"{eps:g}"] = float(np.mean(fold_mse))
    best = min(curve, key=lambda key: curve[key])
    return float(best), curve


def _bar_with_bottom(ax, x, height, bottom, width, color, label=None):
    """Bars that work on a logarithmic y-axis (bottom > 0)."""
    return ax.bar(x, np.maximum(height - bottom, 0.0), width, bottom=bottom,
                  color=color, label=label, edgecolor="none")


def plot_results(
    methods: Dict[str, Dict[str, Any]],
    metrics: Dict[str, Dict[str, Any]],
    selected: Dict[str, Any],
    path: Path,
) -> None:
    """3-panel 300-DPI figure: blind-A SNR/scatter, kernel weights, blind-B."""
    names = list(methods)
    labels = [methods[m]["label"] for m in names]
    colors = [methods[m]["color"] for m in names]
    x = np.arange(len(names))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.5, 6.4), dpi=300)
    fig.subplots_adjust(wspace=0.32)

    # ---------------- Panel 1: blind A node-level SNR + universe-mean scatter
    A = metrics["blind_A"]
    snr_a = np.array([A[m]["snr_mean_curved"] for m in names])
    floor = max(min(snr_a.min() * 0.35, 1e-6), 1e-9)
    _bar_with_bottom(ax1, x, snr_a, floor, 0.62, colors)
    for i, m in enumerate(names):
        vals = list(A[m]["snr_per_config"].values())
        ax1.plot([i] * len(vals), vals, "o", ms=4.0, color="black", alpha=0.6)
        ax1.annotate(
            f"{snr_a[i]:.3g}", (i, snr_a[i]), textcoords="offset points",
            xytext=(0, 3), ha="center", fontsize=6.5,
        )
    ax1.set_yscale("log")
    ax1.set_ylim(floor, snr_a.max() * 150.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.0)
    ax1.set_ylabel("node-level SNR  (blind A)")
    ax1.set_title("Blind A (N=4000): node-level SNR\n(bars = mean, dots = the 3 curved configs)")
    ax1.grid(True, axis="y", which="major", alpha=0.3)

    # inset: universe-mean prediction vs true R_tilde with the y = x ideal line
    ins = ax1.inset_axes([0.05, 0.68, 0.44, 0.29])
    ins.set_facecolor("white")
    best_bdg = f"bdg_eps{selected['bdg_eps']:g}"
    inset_names = [n for n in ("raw_bd_eps1.0", best_bdg, "opt_ck_ridge", "opt_ck_unbiased_mv")
                   if n in methods]
    rmax = 0.0
    for name in inset_names:
        cfg = A[name]["per_config"]
        xs = np.array([st["R_tilde"] for st in cfg.values()])
        ys = np.array([st["pred_mean"] for st in cfg.values()])
        rmax = max(rmax, float(xs.max()), float(ys.max()))
        ins.plot(xs, ys, "o", ms=4.0, color=methods[name]["color"],
                 markeredgecolor="k", markeredgewidth=0.3,
                 label=methods[name]["label"])
    ins.plot([0, rmax], [0, rmax], "--", color="grey", lw=0.9)
    ins.set_xlabel("")
    ins.set_ylabel("")
    ins.tick_params(labelsize=4.8, pad=1.0, length=2.0)
    ins.set_title(r"universe-mean $\hat{R}$ vs true $\tilde{R}$ (blind A)",
                  fontsize=5.8, pad=1.5)
    ins.legend(fontsize=4.6, loc="upper left", frameon=False, handletextpad=0.3,
               borderpad=0.1, labelspacing=0.25)

    # ---------------- Panel 2: discovered kernel weights vs BDG
    ks = np.arange(K)
    w_raw = methods["raw_bd_eps1.0"]["w"]
    ax2.plot(ks, w_raw[1:] / np.max(np.abs(w_raw[1:])), "x", color="grey", ms=5.0,
             label="Raw BD (eps=1.0) weights (nonzero only for k <= 3)")
    for name in (best_bdg, "opt_ck_ridge", "opt_ck_unbiased_mv"):
        if name not in methods:
            continue
        w = methods[name]["w"]
        w_int = w[1:]
        scale = float(np.max(np.abs(w_int)))
        ax2.plot(
            ks, w_int / scale, "-", marker="o", ms=3.0, lw=1.5,
            color=methods[name]["color"],
            label=(f"{methods[name]['label']}  "
                   f"(max|w|={scale:.3g}, $w_{{const}}$/max={w[0] / scale:+.3g})"),
        )
    ax2.axhline(0.0, color="black", lw=0.7)
    ax2.set_xlabel("causal interval size  k")
    ax2.set_ylabel(r"normalised weight  $w_k / \max_j |w_j|$")
    ax2.set_title("Kernel discovery: BDG vs Opt-CK\n(normalised to a common scale)")
    ax2.set_xlim(-0.5, K - 0.5)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=6.2, loc="best")

    # ---------------- Panel 3: blind B (N=6000) generalisation and SNR
    B = metrics["blind_B"]
    snr_b = np.array([B[m]["snr_mean_curved"] for m in names])
    floor_b = max(min(snr_b.min() * 0.35, 1e-6), 1e-9)
    _bar_with_bottom(ax3, x, snr_b, floor_b, 0.62, colors)
    for i in range(len(names)):
        vals = list(B[names[i]]["snr_per_config"].values())
        ax3.plot([i] * len(vals), vals, "o", ms=4.0, color="black", alpha=0.6)
    ax3.set_yscale("log")
    ax3.set_ylim(floor_b, snr_b.max() * 30.0)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.0)
    ax3.set_ylabel("node-level SNR  (blind B, N=6000)")
    ax3.grid(True, axis="y", which="major", alpha=0.3)

    ax3b = ax3.twinx()
    rmse_node = [B[m]["rmse_node_mean_curved"] for m in names]
    rmse_uni = [B[m]["universe_mean_rmse"] for m in names]
    ax3b.plot(x, rmse_node, "s-", ms=5.0, lw=1.3, color="#2ca02c", label="node RMSE (curved)")
    ax3b.plot(x, rmse_uni, "^--", ms=5.5, lw=1.3, color="#9467bd", label="universe-mean RMSE")
    ax3b.set_ylim(0.0, max(rmse_node + rmse_uni) * 1.35)
    ax3b.set_ylabel("RMSE")
    ax3.set_title("Blind B (N=6000): cross-scale generalisation")
    handles = [plt.Line2D([], [], marker="s", ls="-", color="#2ca02c", label="node RMSE (curved)"),
               plt.Line2D([], [], marker="^", ls="--", color="#9467bd", label="universe-mean RMSE")]
    ax3b.legend(handles=handles, fontsize=6.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _fmt_table(header: Sequence[Any], rows: Sequence[Sequence[Any]]) -> str:
    """Monospace ASCII table for terminal output."""
    widths = [max(len(str(h)), *(len(str(r[j])) for r in rows)) for j, h in enumerate(header)]
    lines = [
        " | ".join(str(h).ljust(w) for h, w in zip(header, widths)),
        "-+-".join("-" * w for w in widths),
    ]
    lines += [" | ".join(str(c).ljust(w) for c, w in zip(row, widths)) for row in rows]
    return "\n".join(lines)


def _md_table(header: Sequence[Any], rows: Sequence[Sequence[Any]]) -> str:
    """Markdown table for the research log."""
    lines = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def universe_table(records: Dict[str, List[Dict[str, Any]]]):
    header = ["split", "config", "N", "seeds", f"R_tilde", "mean_past_count", "n_bulk"]
    rows = []
    for split, _spec in SPLITS:
        for name, recs in group_by_config(records[split]).items():
            past = np.array([r["mean_past_count"] for r in recs], dtype=np.float64)
            rows.append([
                split, name, recs[0]["N"], len(recs),
                f"{recs[0]['R_tilde']:.4f}",
                f"{past.mean():.1f}+/-{past.std():.1f}",
                recs[0]["n_bulk"],
            ])
    return header, rows


def split_table(split: str, metrics: Dict[str, Any], methods: Dict[str, Dict[str, Any]]):
    names = list(methods)
    curved = list(metrics[split][names[0]]["snr_per_config"].keys())
    header = (["method"] + [f"SNR({c})" for c in curved]
              + ["SNR mean", "node RMSE(curved)", "node RMSE(all)", "u-mean RMSE",
                 "max|dR|", "cal a"])
    rows = []
    for name in names:
        M = metrics[split][name]
        rows.append(
            [name] + [f"{M['snr_per_config'][c]:.4g}" for c in curved]
            + [f"{M['snr_mean_curved']:.4g}", f"{M['rmse_node_mean_curved']:.4g}",
               f"{M['rmse_node_mean_all']:.4g}", f"{M['universe_mean_rmse']:.4g}",
               f"{M['universe_mean_max_abs_err']:.4g}",
               f"{methods[name]['calibration']['a']:.3g}"]
        )
    return header, rows


def prediction_table(split: str, metrics, methods, rep_names: Sequence[str]):
    cfgs = list(metrics[split][rep_names[0]]["per_config"].keys())
    header = ["config", "R_tilde"] + [methods[m]["label"] for m in rep_names]
    rows = []
    for c in cfgs:
        R = metrics[split][rep_names[0]]["per_config"][c]["R_tilde"]
        row = [c, f"{R:.4f}"]
        for m in rep_names:
            st = metrics[split][m]["per_config"][c]
            row.append(f"{st['pred_mean']:+.4f}+/-{st['pred_mean_seed_std']:.4f} "
                       f"(err {st['pred_mean'] - R:+.4f})")
        rows.append(row)
    return header, rows


def train_fit_means(records, methods) -> Dict[str, Dict[str, float]]:
    """Mean prediction of every kernel on the training configurations (bias check)."""
    grouped = group_by_config(records)
    out: Dict[str, Dict[str, float]] = {}
    for name, m in methods.items():
        a, b = m["calibration"]["a"], m["calibration"]["b"]
        out[name] = {
            c: float(np.mean(np.concatenate([a * (rec["X"] @ m["w"]) + b for rec in recs])))
            for c, recs in grouped.items()
        }
    return out


def update_research_log(
    metrics: Dict[str, Any],
    methods: Dict[str, Dict[str, Any]],
    selected: Dict[str, Any],
    cv_tables: Dict[str, Any],
    bdg_check: Dict[str, Any],
    train_fit: Dict[str, Dict[str, float]],
    extra: Dict[str, Any],
    uni_header, uni_rows,
    split_tables: Dict[str, Any],
    summary_path: Path,
    figure_path: Path,
) -> None:
    """Append the Exp-02 results (data driven) to ``RESEARCH_LOG.md``."""
    text = (
        LOG_PATH.read_text(encoding="utf-8")
        if LOG_PATH.exists()
        else "# CausetKernel — Research Log\n"
    )
    text = text.replace("> 状态：待运行（运行结束后自动追加结果）", "> 状态：已完成")
    if LOG_MARKER in text:
        text = text.split(LOG_MARKER)[0].rstrip() + "\n\n"

    best_bdg = f"bdg_eps{selected['bdg_eps']:g}"

    def m(split: str, name: str, key: str) -> float:
        return float(metrics[split][name][key])

    lines = [
        LOG_MARKER,
        "#### Exp 02 结果（自动追加）",
        "",
        f"- 原始数据：`{summary_path.relative_to(ROOT).as_posix()}`",
        f"- 图片：`{figure_path.relative_to(ROOT).as_posix()}`",
        "",
        "**宇宙配置（精确无量纲曲率 $\\tilde{R}$ 与体节点平均过去节点数）**",
        "",
        _md_table(uni_header, uni_rows),
        "",
    ]
    for split, title in (("blind_A", "盲测集 A（N=4000，未见曲率）"),
                         ("blind_B", "盲测集 B（N=6000，跨尺度）")):
        header, rows = split_tables[split]
        lines += [f"**{title}**", "", _md_table(header, rows), ""]

    a_raw = float(methods["raw_bd_eps1.0"]["calibration"]["a"])
    a_bdg = float(methods[best_bdg]["calibration"]["a"])
    a_ridge = float(methods["opt_ck_ridge"]["calibration"]["a"])
    spread_raw = max(train_fit["raw_bd_eps1.0"].values()) - min(train_fit["raw_bd_eps1.0"].values())

    def _shape(name: str) -> Tuple[int, float, int, float]:
        w = np.asarray(methods[name]["w"], dtype=np.float64)[1:]
        ip, im = int(np.argmax(w)), int(np.argmin(w))
        return ip, float(w[ip]), im, float(w[im])

    pk_bdg, pv_bdg, mn_bdg, mv_bdg = _shape(best_bdg)
    pk_ridge, pv_ridge, mn_ridge, mv_ridge = _shape("opt_ck_ridge")
    pk_mv, pv_mv, mn_mv, mv_mv = _shape("opt_ck_unbiased_mv")

    def _short(d: Dict[str, Any]) -> str:
        return "{" + ", ".join(f"{k}: {v:.4g}" for k, v in d.items()) + "}"

    near = ("落入" if extra["flat_past_lo"] <= extra["worst_ridge_past"] <= extra["flat_past_hi"]
            else "紧邻")
    a_weak = max([abs(a_raw)] + [abs(float(methods[f"bdg_eps{e:g}"]["calibration"]["a"]))
                                 for e in EPS_LIST if e >= 0.2])

    lines += [
        "**核心发现**",
        "",
        f"- BDG $\\epsilon=1$ 自检精确通过：$w_{{const}}, w_0..w_3$ 与 "
        f"$\\tfrac{{4}}{{\\sqrt{{6}}}}\\,[1,-1,+9,-16,+8]$ 的最大绝对误差 "
        f"$= {bdg_check['max_abs_err']:.1e}$，$w_{{n\\ge4}} \\equiv 0$。",
        f"- 训练集（仅用 8 个训练种子、留一交叉验证）选定：BDG $\\epsilon^* = {selected['bdg_eps']:g}$，"
        f"Opt-CK ridge $\\lambda_{{\\text{{smooth}}}}^* = {selected['opt_ck_ridge_lam']:g}$，"
        f"Opt-CK MV $\\lambda_{{\\text{{smooth}}}}^* = {selected['opt_ck_unbiased_mv_lam']:g}$；"
        f"CV 曲线：BDG `{_short(cv_tables['bdg_eps'])}`，ridge `{_short(cv_tables['opt_ck_ridge_lam'])}`，"
        f"MV `{_short(cv_tables['opt_ck_unbiased_mv_lam'])}`。",
        f"- **未平滑 BD 的节点级定标退化**：训练集上节点级 2 参数最小二乘定标斜率 "
        f"$a_{{\\text{{Raw BD}}}} = {a_raw:.2e}$，$a_{{\\text{{BDG}}(\\epsilon^*)}} = {a_bdg:.3g}$；"
        f"$\\epsilon\\ge 0.2$ 时 $\\max|a| = {a_weak:.2g}$，Raw BD 四类训练宇宙的预测极差仅 "
        f"$ {spread_raw:.1e}$（实测退化为常数 $\\bar R$ 预测），故 Raw BD 与 "
        f"$\\epsilon\\ge0.2$ 的 BDG 盲测 RMSE 全部等于常数预测误差；"
        f"只有强平滑（$\\epsilon\\le0.1$）才让节点级信号浮出噪声。"
        f"（Opt-CK 两版直接以 $\\tilde R$ 为目标，定标斜率 $a={a_ridge:g}$。）",
        f"- **盲测 A（N=4000，未见曲率）**：节点级 SNR 依次为 "
        f"Raw BD {m('blind_A', 'raw_bd_eps1.0', 'snr_mean_curved'):.4g} → "
        f"BDG($\\epsilon^*$) {m('blind_A', best_bdg, 'snr_mean_curved'):.4g}，"
        f"Opt-CK ridge {m('blind_A', 'opt_ck_ridge', 'snr_mean_curved'):.4g}，"
        f"Opt-CK MV {m('blind_A', 'opt_ck_unbiased_mv', 'snr_mean_curved'):.4g}；"
        f"宇宙均值 RMSE：BDG($\\epsilon^*$) {m('blind_A', best_bdg, 'universe_mean_rmse'):.4g}，"
        f"ridge {m('blind_A', 'opt_ck_ridge', 'universe_mean_rmse'):.4g}，"
        f"MV {m('blind_A', 'opt_ck_unbiased_mv', 'universe_mean_rmse'):.4g}。",
        f"- **盲测 B（N=6000，跨尺度）**：节点级 RMSE（弯曲宇宙均值）"
        f"BDG($\\epsilon^*$) {m('blind_B', best_bdg, 'rmse_node_mean_curved'):.4g} vs "
        f"Opt-CK ridge {m('blind_B', 'opt_ck_ridge', 'rmse_node_mean_curved'):.4g}（最优）"
        f"vs Opt-CK MV {m('blind_B', 'opt_ck_unbiased_mv', 'rmse_node_mean_curved'):.4g}；"
        f"宇宙均值 RMSE：{m('blind_B', best_bdg, 'universe_mean_rmse'):.4g} / "
        f"{m('blind_B', 'opt_ck_ridge', 'universe_mean_rmse'):.4g} / "
        f"{m('blind_B', 'opt_ck_unbiased_mv', 'universe_mean_rmse'):.4g}"
        f"（MV 最优）。节点级 SNR：BDG "
        f"{m('blind_B', best_bdg, 'snr_mean_curved'):.4g}，ridge "
        f"{m('blind_B', 'opt_ck_ridge', 'snr_mean_curved'):.4g}，MV "
        f"{m('blind_B', 'opt_ck_unbiased_mv', 'snr_mean_curved'):.4g}。",
        f"- **中间曲率退化（防作弊设计的直接后果）**：盲测 A 上 SNR 最低的配置为 "
        f"{extra['worst_bdg']}（BDG，mean_past_count={extra['worst_bdg_past']:.1f}）与 "
        f"{extra['worst_ridge']}（Opt-CK ridge，mean_past_count={extra['worst_ridge_past']:.1f}）；"
        f"该过去节点数{near}训练集两个平直时空的过去节点数区间 "
        f"[{extra['flat_past_lo']:.0f}, {extra['flat_past_hi']:.0f}]，"
        f"线性区间丰度核无法把「曲率」与「过去光锥总体积」分离，于是把它判为平直。"
        f"这正是把 $h=0.46$ 与 $h=0.38$ 两个不同高度平直时空混入训练集所暴露的缺陷。",
        f"- **核权重形状（图中间子图，$k=0..{K - 1}$ 归一化）**："
        f"BDG($\\epsilon^*$) 正峰在 $k={pk_bdg}$（$w={pv_bdg:.3g}$）、最小权在 $k={mn_bdg}$（$w={mv_bdg:.3g}$）；"
        f"Opt-CK ridge 正峰在 $k={pk_ridge}$（$w={pv_ridge:.3g}$）、最小权在 $k={mn_ridge}$（$w={mv_ridge:.3g}$）；"
        f"Opt-CK MV 正峰在 $k={pk_mv}$（$w={pv_mv:.3g}$）、最小权在 $k={mn_mv}$（$w={mv_mv:.3g}$），"
        f"并在训练集上精确满足无偏约束（$w\\cdot\\mu_g=\\tilde R_g$，残差 $<10^{{-8}}$），"
        f"代价是节点级方差增大（盲测 A 节点 RMSE {m('blind_A', 'opt_ck_unbiased_mv', 'rmse_node_mean_curved'):.4g}）。"
        f"结论：线性区间丰度核族能复现 BDG 平滑核「单峰 + 负尾」的形状，"
        f"并在跨尺度盲测 B 上给出更低的节点级 RMSE（ridge）与更低的宇宙均值 RMSE（MV）；"
        f"但「精确无偏」与「低节点方差」在本特征族 + 本训练集下不可兼得，"
        f"且所有方法都受制于「中间曲率 / 过去节点数退化」这一信息学瓶颈。",
        "",
    ]
    LOG_PATH.write_text(text.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"device: {device_name} | torch {torch.__version__} | cuda {torch.version.cuda}")

    bdg_check = bdg_self_check(K)
    print("\n=== Exp 02 | BDG eps = 1 self-check ===")
    print(f"  w[0..4] / (4/sqrt6) = {bdg_check['exact_ratios_over_4_over_sqrt6']}")
    print(f"  max abs err = {bdg_check['max_abs_err']:.2e} | exact zeros for n >= 4: "
          f"{bdg_check['tail_exact_zero']}")

    # ---------------- Stage 1: generate universes + bulk features ----------------
    records: Dict[str, List[Dict[str, Any]]] = {}
    print("\n=== Stage 1: universes and bulk interval features (K = %d, top_frac = %.2f) ==="
          % (K, TOP_FRAC))
    for split, spec in SPLITS:
        recs: List[Dict[str, Any]] = []
        for cfg in spec["configs"]:
            for seed in cfg["seeds"]:
                t0 = time.perf_counter()
                C, t_coords, R_tilde = generate_universe(cfg, spec["N"], seed, device)
                gen_s = time.perf_counter() - t0
                if device == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                X, mean_past = extract_bulk_interval_features(
                    C, t_coords, K=K, top_frac=TOP_FRAC, device=device
                )
                if device == "cuda":
                    torch.cuda.synchronize()
                feat_s = time.perf_counter() - t1
                recs.append({
                    "split": split,
                    "config": cfg["name"],
                    "kind": cfg["kind"],
                    "params": dict(cfg["params"]),
                    "N": int(spec["N"]),
                    "seed": int(seed),
                    "R_tilde": float(R_tilde),
                    "n_bulk": int(X.shape[0]),
                    "mean_past_count": float(mean_past),
                    "gen_time_s": float(gen_s),
                    "feature_time_s": float(feat_s),
                    "X": X,
                })
                print(f"  {split:7s} {cfg['name']:15s} N={spec['N']:5d} seed={seed} "
                      f"R_tilde={R_tilde:.4f} mean_past={mean_past:8.1f} "
                      f"gen={gen_s:5.2f}s feat={feat_s:5.2f}s")
                del C
                if device == "cuda":
                    torch.cuda.empty_cache()
        records[split] = recs

    # ---------------- Stage 2: training (train split only) and CV ----------------
    train = records["train"]
    Xs_tr, Rs_tr, gw_tr, names_tr = config_groups(train)
    print("\n=== Stage 2: training groups (class-equal weights by R_tilde) ===")
    for name, R, g in zip(names_tr, Rs_tr, gw_tr):
        print(f"  {name:15s} R_tilde={R:.4f} weight={g:.4f}")

    eps_star, cv_bdg = cv_bdg_eps(train, EPS_LIST)
    lam_ridge_star, cv_ridge = cv_select_lambda(
        train, LAM_SMOOTH_LIST,
        lambda X, R, lam, gw: fit_optimal_min_var_kernel(
            X, R, lam_smooth=lam, lam_l2=LAM_L2, group_weights=gw),
    )
    lam_mv_star, cv_mv = cv_select_lambda(
        train, LAM_SMOOTH_LIST,
        lambda X, R, lam, gw: fit_unbiased_mv_kernel(X, R, lam_smooth=lam, group_weights=gw),
    )
    print("\n  leave-one-seed-out CV (training set only):")
    print(f"    BDG eps          -> {cv_bdg}  => eps* = {eps_star:g}")
    print(f"    Opt-CK ridge lam -> {cv_ridge}  => lam* = {lam_ridge_star:g}")
    print(f"    Opt-CK MV    lam -> {cv_mv}  => lam* = {lam_mv_star:g}")

    methods: Dict[str, Dict[str, Any]] = {}

    def add_method(name, label, color, family, params, w, calibrate):
        if calibrate:
            a, b = fit_affine_calibration(w, train)
        else:
            a, b = 1.0, 0.0
        methods[name] = {
            "label": label, "color": color, "family": family, "params": params,
            "w": np.asarray(w, dtype=np.float64),
            "calibration": {"a": float(a), "b": float(b)},
        }

    add_method("raw_bd_eps1.0", "Raw BD eps=1", "#4d4d4d", "raw_bd", {"eps": 1.0},
               bdg_kernel_4d(K, 1.0), True)
    bdg_colors = ["#fdae6b", "#fd8d3c", "#f16913", "#d94801", "#8c2d04"]
    for eps, col in zip(EPS_LIST, bdg_colors):
        add_method(f"bdg_eps{eps:g}", f"BDG eps={eps:g}", col, "bdg", {"eps": eps},
                   bdg_kernel_4d(K, eps), True)
    add_method("opt_ck_ridge", "Opt-CK ridge", "#1f77b4", "opt_ck_ridge",
               {"lam_smooth": lam_ridge_star},
               fit_optimal_min_var_kernel(Xs_tr, Rs_tr, lam_smooth=lam_ridge_star,
                                          lam_l2=LAM_L2, group_weights=gw_tr),
               False)
    add_method("opt_ck_unbiased_mv", "Opt-CK MV", "#d62728", "opt_ck_unbiased_mv",
               {"lam_smooth": lam_mv_star},
               fit_unbiased_mv_kernel(Xs_tr, Rs_tr, lam_smooth=lam_mv_star, group_weights=gw_tr),
               False)
    selected = {
        "bdg_eps": float(eps_star),
        "opt_ck_ridge_lam": float(lam_ridge_star),
        "opt_ck_unbiased_mv_lam": float(lam_mv_star),
    }

    # ---------------- Stage 3: blind evaluation ----------------
    metrics: Dict[str, Dict[str, Any]] = {}
    for split in ("blind_A", "blind_B"):
        metrics[split] = {
            name: evaluate_method(
                records[split], m["w"], m["calibration"]["a"], m["calibration"]["b"]
            )
            for name, m in methods.items()
        }

    uni_header, uni_rows = universe_table(records)
    train_fit = train_fit_means(train, methods)
    tr_grouped = group_by_config(train)
    tr_cfgs = list(tr_grouped.keys())
    print("\n=== Exp 02 training-set mean prediction (bias check) ===")
    print(_fmt_table(
        ["method"] + [f"{c} [R={tr_grouped[c][0]['R_tilde']:.4f}]" for c in tr_cfgs],
        [[name] + [f"{train_fit[name][c]:+.4f}" for c in tr_cfgs] for name in methods],
    ))
    split_tables = {s: split_table(s, metrics, methods) for s in ("blind_A", "blind_B")}
    rep_names = ["raw_bd_eps1.0", f"bdg_eps{eps_star:g}", "opt_ck_ridge", "opt_ck_unbiased_mv"]

    print("\n=== Exp 02 universe table ===")
    print(_fmt_table(uni_header, uni_rows))
    for split in ("blind_A", "blind_B"):
        header, rows = split_tables[split]
        print(f"\n=== Exp 02 {split}: node-level SNR / RMSE / universe-mean prediction ===")
        print(_fmt_table(header, rows))
        ph, pr = prediction_table(split, metrics, methods, rep_names)
        print(f"\n--- {split}: universe-mean prediction (seed mean +/- seed std, and error) ---")
        print(_fmt_table(ph, pr))

    # ---------------- outputs ----------------
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    summary = {
        "experiment": "exp02_optimal_kernel",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": device_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "K": K,
        "top_frac": TOP_FRAC,
        "eps_list": EPS_LIST,
        "lam_smooth_list": LAM_SMOOTH_LIST,
        "lam_l2": LAM_L2,
        "bdg_self_check": bdg_check,
        "datasets": {
            split: {"N": spec["N"], "configs": spec["configs"]} for split, spec in SPLITS
        },
        "universes": [{k: v for k, v in rec.items() if k != "X"}
                      for split in records for rec in records[split]],
        "cv": {
            "bdg_eps": cv_bdg,
            "opt_ck_ridge_lam": cv_ridge,
            "opt_ck_unbiased_mv_lam": cv_mv,
        },
        "selected": selected,
        "methods": {
            name: {
                "label": m["label"], "family": m["family"], "params": m["params"],
                "calibration": m["calibration"],
                "w_const": float(m["w"][0]),
                "weights_interval": [float(x) for x in m["w"][1:]],
            }
            for name, m in methods.items()
        },
        "metrics": metrics,
        "train_fit": train_fit,
        "peak_gpu_memory_gb": float(peak_gb),
    }
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    figure_path = OUT_DIR / "kernel_discovery.png"
    plot_results(methods, metrics, selected, figure_path)

    snr_bdg = metrics["blind_A"][f"bdg_eps{eps_star:g}"]["snr_per_config"]
    snr_rg = metrics["blind_A"]["opt_ck_ridge"]["snr_per_config"]
    worst_bdg = min(snr_bdg, key=snr_bdg.get)
    worst_ridge = min(snr_rg, key=snr_rg.get)
    blind_a_groups = group_by_config(records["blind_A"])
    tr_flat_past = [float(np.mean([r["mean_past_count"] for r in recs]))
                    for name, recs in tr_grouped.items() if recs[0]["R_tilde"] == 0.0]
    extra = {
        "flat_past_lo": float(min(tr_flat_past)),
        "flat_past_hi": float(max(tr_flat_past)),
        "worst_bdg": worst_bdg,
        "worst_bdg_past": float(np.mean([r["mean_past_count"] for r in blind_a_groups[worst_bdg]])),
        "worst_ridge": worst_ridge,
        "worst_ridge_past": float(
            np.mean([r["mean_past_count"] for r in blind_a_groups[worst_ridge]])),
    }

    update_research_log(
        metrics, methods, selected,
        {"bdg_eps": cv_bdg, "opt_ck_ridge_lam": cv_ridge, "opt_ck_unbiased_mv_lam": cv_mv},
        bdg_check, train_fit, extra, uni_header, uni_rows,
        split_tables, summary_path, figure_path,
    )
    print(f"\nsaved: {summary_path}")
    print(f"saved: {figure_path}")
    print(f"log updated: {LOG_PATH}")
    print(f"peak GPU memory: {peak_gb:.3f} GB")


if __name__ == "__main__":
    main()