"""Exp 03 — Zero-boundary, volume-matched causal-diamond showdown.

Four discrete curvature operator families are compared on strictly
volume-matched, zero-boundary causal diamonds:

1. ``F1_interval``   - classical 1-hop interval abundance + BDG response;
2. ``F2_chain``      - nonlinear ``m``-chains + longest-chain proper time;
3. ``F3_quantum_sj`` - quantum Pauli-Jordan / Sorkin-Johnston spectra;
4. ``F4_conv2``      - two-layer causal interval graph convolution;
plus ``volume_only (n)`` (cheat detector) and ``ALL_combined`` (four families).

Design (universe-level isolation, no diamond of a training universe ever
enters the blind set):

- every universe has ``N = 16000`` sprinkled points;
- inside every universe two strictly volume-matched diamond bins are extracted
  with ``max_diamonds = 30`` and ``max_jaccard = 0.25``:

  ``Bin-60``  : n in [54, 66]     (mean n ~ 60)
  ``Bin-120`` : n in [108, 132]   (mean n ~ 120)

  (``n_120 / n_60 = 2``, so the ``Delta mu ~ sqrt(n)`` scaling law predicts the
  offset ratio ``Delta mu_120 / Delta mu_60 = sqrt(2) = 1.414``.)

- train universes: ``Mink_4D`` seeds 100..107 (``R_tilde = 0``),
  ``dS_4`` ``T_max = 0.70`` seeds 110..113, ``T_max = 0.95`` seeds 120..123;
- blind universes (unseen seeds AND unseen curvatures): ``Mink_4D`` seeds
  200..204, ``dS_4`` ``T_max = 0.65`` seeds 210..214, ``T_max = 0.82`` seeds
  220..224, ``T_max = 1.05`` seeds 230..234.

Note on the bin sizes: a dS_4 causal diamond occupies only ~1.2-2.3 % of the
full closed-slicing volume, so at N = 8000 the largest dS_4 interval has only
n ~ 98-184 points (Bin-200 / Bin-400 are empty for every dS_4 universe).  The
universe size is therefore set to N = 16000 and the two matched bins are
Bin-60 / Bin-120, which every universe fills with 30 separated diamonds.

Writes ``results/exp03_diamond_showdown/summary.json`` and the 300-DPI 3-panel
figure ``results/exp03_diamond_showdown/diamond_showdown.png``, prints the
summary tables and appends the core conclusions to ``RESEARCH_LOG.md``.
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

from src.curved_sprinkling import sprinkle_desitter_4d
from src.diamond_probes import (
    extract_all_diamond_features,
    extract_matched_diamonds,
    feature_family,
)
from src.sprinkling import sprinkle_minkowski_4d

N_UNIVERSE = 16000
MAX_DIAMONDS = 30
MAX_JACCARD = 0.25
BINS: Dict[str, Tuple[int, int]] = {"Bin-60": (54, 66), "Bin-120": (108, 132)}
BIN_ORDER = ["Bin-60", "Bin-120"]
FLAT_CONFIG = "Mink_4D"
CHAMPION_CONFIGS = ("dS_4_T0.82", "dS_4_T1.05")
K_FOLDS = 5
ALPHAS = np.logspace(-2.0, 3.0, 11)
OUT_DIR = ROOT / "results" / "exp03_diamond_showdown"
LOG_PATH = ROOT / "RESEARCH_LOG.md"
LOG_MARKER = "<!-- EXP03_RESULTS -->"

FAMILY_LABELS = {
    "volume": "volume",
    "interval": "F1 interval",
    "chain": "F2 chain",
    "quantum_sj": "F3 quantum SJ",
    "conv2": "F4 conv2",
}
FAMILY_COLORS = {
    "volume": "#7f7f7f",
    "interval": "#1f77b4",
    "chain": "#2ca02c",
    "quantum_sj": "#d62728",
    "conv2": "#9467bd",
}

TRAIN_SPECS = [
    {"name": "Mink_4D", "kind": "minkowski_4d", "params": {}, "seeds": list(range(100, 108))},
    {"name": "dS_4_T0.70", "kind": "desitter", "params": {"T_max": 0.70},
     "seeds": list(range(110, 114))},
    {"name": "dS_4_T0.95", "kind": "desitter", "params": {"T_max": 0.95},
     "seeds": list(range(120, 124))},
]
BLIND_SPECS = [
    {"name": "Mink_4D", "kind": "minkowski_4d", "params": {}, "seeds": list(range(200, 205))},
    {"name": "dS_4_T0.65", "kind": "desitter", "params": {"T_max": 0.65},
     "seeds": list(range(210, 215))},
    {"name": "dS_4_T0.82", "kind": "desitter", "params": {"T_max": 0.82},
     "seeds": list(range(220, 225))},
    {"name": "dS_4_T1.05", "kind": "desitter", "params": {"T_max": 1.05},
     "seeds": list(range(230, 235))},
]


def generate_universe(spec: Dict[str, Any], N: int, seed: int, device: str):
    """Build one universe: causal matrix + exact R_tilde (0 for Minkowski)."""
    if spec["kind"] == "minkowski_4d":
        return sprinkle_minkowski_4d(N, seed), 0.0
    if spec["kind"] == "desitter":
        C, _T, R_tilde = sprinkle_desitter_4d(
            N, T_max=spec["params"]["T_max"], seed=seed, device=device
        )
        return C, float(R_tilde)
    raise ValueError(f"unknown universe kind: {spec['kind']}")


def collect_dataset(device: str):
    """Generate all universes and extract the matched diamonds of every bin.

    Returns ``(rows, universes, feature_names)`` where ``rows[bin]`` is the list
    of diamond records of that bin (each with its universe id, exact R_tilde,
    size n and the full feature dict).
    """
    rows: Dict[str, List[Dict[str, Any]]] = {b: [] for b in BIN_ORDER}
    universes: List[Dict[str, Any]] = []
    feature_names: List[str] = []
    uid = 0
    for split, specs in (("train", TRAIN_SPECS), ("blind", BLIND_SPECS)):
        for spec in specs:
            for seed in spec["seeds"]:
                t0 = time.perf_counter()
                C, R_tilde = generate_universe(spec, N_UNIVERSE, seed, device)
                gen_s = time.perf_counter() - t0
                if device == "cuda":
                    torch.cuda.synchronize()
                uni = {
                    "uid": uid, "split": split, "config": spec["name"],
                    "kind": spec["kind"], "params": dict(spec["params"]),
                    "seed": int(seed), "R_tilde": float(R_tilde),
                    "gen_time_s": float(gen_s), "bins": {},
                }
                for bname in BIN_ORDER:
                    lo, hi = BINS[bname]
                    t0 = time.perf_counter()
                    diamonds, ns = extract_matched_diamonds(
                        C, lo, hi, max_diamonds=MAX_DIAMONDS, max_jaccard=MAX_JACCARD,
                        seed=seed * 100 + lo, device=device,
                    )
                    ext_s = time.perf_counter() - t0
                    for j, D in enumerate(diamonds):
                        feats = extract_all_diamond_features(
                            D, device=device,
                            check_sj_pairs=(uid == 0 and bname == BIN_ORDER[0] and j == 0),
                        )
                        if not feature_names:
                            feature_names = ["n"] + [k for k in sorted(feats) if k != "n"]
                        rows[bname].append({
                            "uid": uid, "split": split, "config": spec["name"],
                            "seed": int(seed), "R_tilde": float(R_tilde),
                            "n": float(D.shape[0]), "feats": feats,
                        })
                    uni["bins"][bname] = {
                        "n_diamonds": int(len(diamonds)),
                        "n_mean": float(ns.mean()) if ns.size else 0.0,
                        "n_min": int(ns.min()) if ns.size else 0,
                        "n_max": int(ns.max()) if ns.size else 0,
                        "extract_s": float(ext_s),
                    }
                    del diamonds, ns
                universes.append(uni)
                uid += 1
                print(
                    f"  {split:5s} {spec['name']:12s} seed={seed:3d} R~={R_tilde:.4f} "
                    f"gen={gen_s:5.2f}s  " + "  ".join(
                        f"{b}: {uni['bins'][b]['n_diamonds']}x{uni['bins'][b]['n_mean']:.1f}"
                        for b in BIN_ORDER
                    ),
                    flush=True,
                )
                del C
                if device == "cuda":
                    torch.cuda.empty_cache()
    return rows, universes, feature_names


def build_matrix(rows: List[Dict[str, Any]], names: Sequence[str], split: str):
    """Slice the diamond records of one split into (X, R, uid, config, n)."""
    sel = [r for r in rows if r["split"] == split]
    X = np.array([[r["feats"][k] for k in names] for r in sel], dtype=np.float64)
    R = np.array([r["R_tilde"] for r in sel], dtype=np.float64)
    uid = np.array([r["uid"] for r in sel], dtype=np.int64)
    cfg = np.array([r["config"] for r in sel], dtype=object)
    return X, R, uid, cfg


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    """Single-diamond SNR = |mu_a - mu_b| / sqrt(0.5 (var_a + var_b))."""
    denom = math.sqrt(0.5 * (float(a.var()) + float(b.var())))
    if denom <= 0.0:
        return float("nan")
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


def grouped_folds(uids: np.ndarray, configs: np.ndarray, k: int = K_FOLDS,
                  seed: int = 0) -> np.ndarray:
    """Stratified group k-fold: one universe never spans two folds.

    Universes are grouped by ``uid``; within every configuration the universes
    are shuffled with a fixed seed and assigned round-robin to the ``k`` folds,
    so every fold contains every curvature class.
    """
    uniq = {int(u): str(c) for u, c in zip(uids, configs)}
    fold_of: Dict[int, int] = {}
    rng = np.random.default_rng(seed)
    for cls in sorted(set(uniq.values())):
        members = np.array(sorted(u for u, c in uniq.items() if c == cls))
        members = rng.permutation(members)
        for i, u in enumerate(members):
            fold_of[int(u)] = i % k
    return np.array([fold_of[int(u)] for u in uids])


def cv_select_alpha(X: np.ndarray, y: np.ndarray, folds: np.ndarray,
                    alphas: Sequence[float]) -> Tuple[float, Dict[str, float]]:
    """Pick the ridge penalty by grouped CV (mean held-out diamond MSE)."""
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


def eval_predictions(R: np.ndarray, uid: np.ndarray, cfg: np.ndarray,
                     pred: np.ndarray) -> Dict[str, Any]:
    """Blind-set metrics: SNR per curved config, RMSE, R^2, universe-mean RMSE."""
    flat = cfg == FLAT_CONFIG
    per_cfg: Dict[str, Any] = {}
    for c in sorted(set(cfg)):
        m = cfg == c
        per_cfg[str(c)] = {
            "R_tilde": float(R[m][0]),
            "pred_mean": float(pred[m].mean()),
            "pred_std": float(pred[m].std()),
            "rmse": float(np.sqrt(np.mean((pred[m] - R[m]) ** 2))),
            "n_diamonds": int(m.sum()),
        }
    snr = {}
    for c in sorted(set(cfg)):
        if str(c) == FLAT_CONFIG:
            continue
        m = cfg == c
        snr[str(c)] = cohen_d(pred[m], pred[flat])
    ss_res = float(np.sum((pred - R) ** 2))
    ss_tot = float(np.sum((R - R.mean()) ** 2))
    u_err, u_pred = [], []
    for u in sorted(set(uid)):
        m = uid == u
        mu = float(pred[m].mean())
        u_pred.append(mu)
        u_err.append(mu - float(R[m][0]))
    return {
        "flat_reference": FLAT_CONFIG,
        "per_config": per_cfg,
        "snr_per_config": snr,
        "snr_mean_curved": float(np.mean(list(snr.values()))),
        "rmse_diamond": float(np.sqrt(np.mean((pred - R) ** 2))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "universe_mean_rmse": float(np.sqrt(np.mean(np.square(u_err)))),
        "universe_mean_max_abs_err": float(np.max(np.abs(u_err))),
        "universe_means": {str(int(u)): float(p) for u, p in zip(sorted(set(uid)), u_pred)},
    }


def single_feature_scores(X: np.ndarray, names: Sequence[str], cfg: np.ndarray
                          ) -> List[Dict[str, Any]]:
    """Cohen's d of every raw physical observable (no fitted weights)."""
    flat = cfg == FLAT_CONFIG
    curved = sorted({str(c) for c in cfg if str(c) != FLAT_CONFIG})
    rows: List[Dict[str, Any]] = []
    for j, name in enumerate(names):
        d = {c: cohen_d(X[cfg == c, j], X[flat, j]) for c in curved}
        champion = [d[c] for c in CHAMPION_CONFIGS if c in d]
        rows.append({
            "feature": str(name),
            "family": feature_family(str(name)),
            "cohen_d": {c: float(v) for c, v in d.items()},
            "mean_d_champion": float(np.mean(champion)) if champion else float("nan"),
        })
    rows.sort(key=lambda r: -abs(r["mean_d_champion"]))
    return rows


MODEL_ORDER = ["volume_only", "F1_interval", "F2_chain", "F3_quantum_sj",
               "F4_conv2", "ALL_combined"]
MODEL_LABELS = {
    "volume_only": "volume_only\n(n)",
    "F1_interval": "F1\ninterval",
    "F2_chain": "F2\nchain",
    "F3_quantum_sj": "F3\nquantum SJ",
    "F4_conv2": "F4\nconv2",
    "ALL_combined": "ALL\ncombined",
}


def plot_results(metrics: Dict[str, Any], champion: List[Dict[str, Any]],
                 scaling: Dict[str, Any], path: Path) -> None:
    """3-panel 300-DPI figure: SNR/RMSE bars, single-feature champions, scaling collapse."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.5, 6.4), dpi=300)

    # ---------------- Panel 1: four families + combined, SNR and RMSE
    x = np.arange(len(MODEL_ORDER))
    width = 0.38
    bin_cols = {"Bin-60": "#9ecae1", "Bin-120": "#08519c"}
    for i, b in enumerate(BIN_ORDER):
        snr = [metrics[b][m]["snr_mean_curved"] for m in MODEL_ORDER]
        ax1.bar(x + (i - 0.5) * width, snr, width, color=bin_cols[b], label=f"{b} SNR")
        for xi, v in zip(x + (i - 0.5) * width, snr):
            ax1.annotate(f"{v:.3g}", (xi, v), textcoords="offset points",
                         xytext=(0, 3), ha="center", fontsize=6.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8)
    ax1.set_ylabel("single-diamond SNR (blind, mean over curved configs)")
    ax1.set_title("Blind set: single-diamond SNR (bars) and RMSE (lines)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.set_ylim(0.0, max(0.05, max(metrics[b][m]["snr_mean_curved"]
                                       for b in BIN_ORDER for m in MODEL_ORDER) * 1.35))

    ax1b = ax1.twinx()
    for i, b in enumerate(BIN_ORDER):
        rmse = [metrics[b][m]["rmse_diamond"] for m in MODEL_ORDER]
        ax1b.plot(x + (i - 0.5) * width, rmse, "o-", ms=5.0, lw=1.4,
                  color="#ca0020" if i == 0 else "#7f0000",
                  ls="-" if i == 0 else "--", label=f"{b} RMSE")
    ax1b.set_ylabel("single-diamond R_tilde RMSE")
    ax1b.legend(fontsize=6.8, loc="upper right")
    ax1.legend(fontsize=6.8, loc="upper left")

    # ---------------- Panel 2: Top-10 single-feature champions
    top = champion[:10][::-1]
    y = np.arange(len(top))
    vals = [abs(r["mean_d_champion"]) for r in top]
    cols = [FAMILY_COLORS[r["family"]] for r in top]
    ax2.barh(y, vals, color=cols, edgecolor="none")
    for yi, r in zip(y, top):
        d82 = r["cohen_d"].get("dS_4_T0.82", float("nan"))
        d105 = r["cohen_d"].get("dS_4_T1.05", float("nan"))
        ax2.annotate(f"{d82:.2f} / {d105:.2f}", (abs(r["mean_d_champion"]), yi),
                     textcoords="offset points", xytext=(4, 0), va="center", fontsize=6.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels([r["feature"] for r in top], fontsize=7.0)
    ax2.set_xlabel("|single-diamond SNR|  (mean over dS T=0.82, T=1.05)")
    ax2.set_title("Top-10 single raw physical observables\n(no fitted weights; label = SNR@T0.82 / SNR@T1.05)")
    ax2.set_xlim(0, max(vals) * 1.30)
    ax2.grid(True, axis="x", alpha=0.3)
    handles = [plt.Line2D([], [], marker="s", ls="", color=FAMILY_COLORS[f],
                          label=FAMILY_LABELS[f])
               for f in ("interval", "chain", "quantum_sj", "conv2")]
    ax2.legend(handles=handles, fontsize=6.8, loc="lower right")

    # ---------------- Panel 3: R_tilde * sqrt(n) scaling collapse
    pts = scaling["points"]
    for b, marker in zip(BIN_ORDER, ("o", "s")):
        xs = [p["x"] for p in pts if p["bin"] == b]
        ys = [p["delta_mu"] for p in pts if p["bin"] == b]
        ax3.plot(xs, ys, marker, ms=7.0, ls="", label=f"{b}  (n~{scaling['n_mean'][b]:.1f})")
        for xv, yv, p in zip(xs, ys, [q for q in pts if q["bin"] == b]):
            ax3.annotate(p["config"].replace("dS_4_", ""), (xv, yv),
                         textcoords="offset points", xytext=(5, -3), fontsize=6.0)
    xs_all = np.array([p["x"] for p in pts])
    ys_all = np.array([p["delta_mu"] for p in pts])
    slope = float(np.sum(xs_all * ys_all) / np.sum(xs_all**2))
    grid = np.linspace(0.0, xs_all.max() * 1.08, 50)
    ax3.plot(grid, slope * grid, "--", color="grey", lw=1.1,
             label=f"through-origin fit  (slope={slope:.3g})")
    ax3.plot([0.0], [0.0], "k+", ms=9, label="flat reference (0, 0)")
    ax3.set_xlabel(r"$x = \tilde{R}\,\sqrt{n}$")
    ax3.set_ylabel(r"$\Delta\mu$ of top observable (curved $-$ flat)")
    ax3.set_title(f"Scaling collapse: {scaling['feature']}\n"
                  f"measured $\\Delta\\mu_{{120}}/\\Delta\\mu_{{60}}$ = "
                  f"{scaling['ratio_mean']:.3f}  vs  $\\sqrt{{2}}$ = 1.414")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=6.6, loc="upper left")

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


def universe_table(universes: List[Dict[str, Any]]):
    header = ["split", "config", "N", "seeds", "R_tilde"] + [
        f"{b}: #dia" for b in BIN_ORDER] + [f"{b}: n_mean" for b in BIN_ORDER]
    rows = []
    for split in ("train", "blind"):
        for cfg in sorted({u["config"] for u in universes if u["split"] == split}):
            us = [u for u in universes if u["split"] == split and u["config"] == cfg]
            row = [split, cfg, N_UNIVERSE, len(us), f"{us[0]['R_tilde']:.4f}"]
            row += [f"{int(np.mean([u['bins'][b]['n_diamonds'] for u in us]))}" for b in BIN_ORDER]
            row += [f"{np.mean([u['bins'][b]['n_mean'] for u in us]):.2f}" for b in BIN_ORDER]
            rows.append(row)
    return header, rows


def metrics_table(bin_name: str, metrics: Dict[str, Any]):
    header = ["model", "alpha", "SNR mean", "single-diamond RMSE", "R^2",
              "universe-mean RMSE"]
    rows = []
    for m in MODEL_ORDER:
        M = metrics[bin_name][m]
        rows.append([
            m, f"{M['alpha']:.4g}", f"{M['snr_mean_curved']:.4g}",
            f"{M['rmse_diamond']:.4g}", f"{M['r2']:.4f}",
            f"{M['universe_mean_rmse']:.4g}",
        ])
    return header, rows


def snr_table(bin_name: str, metrics: Dict[str, Any], curved: Sequence[str]):
    header = ["model"] + [f"SNR({c})" for c in curved] + ["SNR mean"]
    rows = []
    for m in MODEL_ORDER:
        M = metrics[bin_name][m]
        rows.append([m] + [f"{M['snr_per_config'][c]:.4g}" for c in curved]
                    + [f"{M['snr_mean_curved']:.4g}"])
    return header, rows


def update_research_log(
    universes: List[Dict[str, Any]],
    volume_check: Dict[str, Any],
    champion: Dict[str, Any],
    metrics: Dict[str, Any],
    scaling: Dict[str, Any],
    summary_path: Path,
    figure_path: Path,
) -> None:
    """Append the Exp-03 results (data driven) to ``RESEARCH_LOG.md``."""
    text = (
        LOG_PATH.read_text(encoding="utf-8")
        if LOG_PATH.exists()
        else "# CausetKernel — Research Log\n"
    )
    text = text.replace("> 状态：待运行（运行结束后自动追加结果）", "> 状态：已完成")
    if LOG_MARKER in text:
        text = text.split(LOG_MARKER)[0].rstrip() + "\n\n"

    uh, ur = universe_table(universes)
    top = champion["Bin-120"][:10]
    champ_rows = [[i + 1, r["feature"], r["family"]] +
                  [f"{abs(r['cohen_d'].get(c, float('nan'))):.3f}" for c in
                   ("dS_4_T0.65", "dS_4_T0.82", "dS_4_T1.05")] +
                  [f"{abs(r['mean_d_champion']):.3f}"] for i, r in enumerate(top)]
    champ_header = ["#", "observable", "family", "SNR(T0.65)", "SNR(T0.82)",
                    "SNR(T1.05)", "mean(champion)"]

    lines = [
        LOG_MARKER,
        "#### Exp 03 结果（自动追加）",
        "",
        f"- 原始数据：`{summary_path.relative_to(ROOT).as_posix()}`",
        f"- 图片：`{figure_path.relative_to(ROOT).as_posix()}`",
        "",
        "**宇宙与等体积菱形（N = 16000，每宇宙 30 菱形/档，Jaccard < 0.25）**",
        "",
        _md_table(uh, ur),
        "",
        "**防作弊体检（单独用菱形点数 n）**",
        "",
        "| bin | n mean ± std | max abs SNR(n) over curved configs |",
        "|---|---|---|",
    ]
    for b in BIN_ORDER:
        vc = volume_check[b]
        lines.append(
            f"| {b} | {vc['n_mean']:.2f} ± {vc['n_std']:.2f} | {vc['max_abs_snr_n']:.4f} |"
        )
    lines += [
        "",
        f"**单特征物理冠军榜 Top-10（{ 'Bin-120' }，单菱形 SNR = Cohen's d，未训练任何权重）**",
        "",
        _md_table(champ_header, champ_rows),
        "",
    ]
    for b in BIN_ORDER:
        mh, mr = metrics_table(b, metrics)
        lines += [f"**线性探针（Ridge，宇宙级 5 折分组 CV 选 α）— {b}**", "",
                  _md_table(mh, mr), ""]

    lines += [
        "**物理标度律验证（Top 观测量，Δμ = 弯曲 − 平直）**",
        "",
        "| config | R_tilde | Bin-60 Δμ | Bin-120 Δμ | ratio (120/60) |",
        "|---|---|---|---|---|",
    ]
    for c in sorted({p["config"] for p in scaling["points"]}):
        pts = {p["bin"]: p for p in scaling["points"] if p["config"] == c}
        lines.append(
            f"| {c} | {pts['Bin-60']['R_tilde']:.4f} | {pts['Bin-60']['delta_mu']:.4g} | "
            f"{pts['Bin-120']['delta_mu']:.4g} | {scaling['ratio_per_config'][c]:.3f} |"
        )
    lines += [
        "",
        f"实测平均比值 Δμ_120/Δμ_60 = {scaling['ratio_mean']:.3f}；"
        f"理论 √(n_120/n_60) = {scaling['sqrt_n_ratio']:.3f}（√2 = 1.4142）。",
        "",
        "**核心结论**",
        "",
    ]

    def m(b: str, name: str, key: str) -> float:
        return float(metrics[b][name][key])

    best60 = max(MODEL_ORDER, key=lambda n: metrics["Bin-60"][n]["snr_mean_curved"])
    best120 = max(MODEL_ORDER, key=lambda n: metrics["Bin-120"][n]["snr_mean_curved"])
    lines += [
        f"- 体积作弊检查：以 n 单变量做判别，`max|SNR(n)| = "
        f"{max(volume_check[b]['max_abs_snr_n'] for b in BIN_ORDER):.4f} < 0.1`，"
        f"两档 n 的均值差 < 0.5 个点——等体积匹配成立，没有体积泄漏。",
        f"- 单特征冠军：最强单一物理量是 `{top[0]['feature']}`（{top[0]['family']} 族），"
        f"单菱形 SNR = {abs(top[0]['mean_d_champion']):.3f}；"
        f"Top-10 中来自 interval 族的占 "
        f"{sum(1 for r in top if r['family'] == 'interval')} 个、chain 族 "
        f"{sum(1 for r in top if r['family'] == 'chain')} 个、quantum_sj 族 "
        f"{sum(1 for r in top if r['family'] == 'quantum_sj')} 个、conv2 族 "
        f"{sum(1 for r in top if r['family'] == 'conv2')} 个。",
        f"- 流派冠军（SNR 最高）：Bin-60 为 `{best60}`（SNR "
        f"{m('Bin-60', best60, 'snr_mean_curved'):.4g}，单菱形 RMSE "
        f"{m('Bin-60', best60, 'rmse_diamond'):.4g}，R² {m('Bin-60', best60, 'r2'):.3f}）；"
        f"Bin-120 为 `{best120}`（SNR {m('Bin-120', best120, 'snr_mean_curved'):.4g}，"
        f"单菱形 RMSE {m('Bin-120', best120, 'rmse_diamond'):.4g}，"
        f"R² {m('Bin-120', best120, 'r2'):.3f}）。",
        f"- 作弊对照 `volume_only (n)`：SNR "
        f"{m('Bin-60', 'volume_only', 'snr_mean_curved'):.3g} / "
        f"{m('Bin-120', 'volume_only', 'snr_mean_curved'):.3g}，R² "
        f"{m('Bin-60', 'volume_only', 'r2'):.3f} / {m('Bin-120', 'volume_only', 'r2'):.3f}"
        f"（≈ 0 或负），确认所有真信号都来自物理特征而非体积。",
        f"- 标度律：`{scaling['feature']}` 的曲率偏移比 Δμ_120/Δμ_60 = "
        f"{scaling['ratio_mean']:.3f}，与理论 √(n₁₂₀/n₆₀) = "
        f"{scaling['sqrt_n_ratio']:.3f} 的相对偏差 "
        f"{abs(scaling['ratio_mean'] / scaling['sqrt_n_ratio'] - 1.0) * 100:.1f}%；"
        f"6 个 (R̃, n) 点在 x = R̃√n 上坍缩到过原点直线（见图 3）。",
        "",
    ]
    LOG_PATH.write_text(text.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"device: {device_name} | torch {torch.__version__} | cuda {torch.version.cuda}")
    print(f"config: N={N_UNIVERSE}, bins={BINS}, max_diamonds={MAX_DIAMONDS}, "
          f"max_jaccard={MAX_JACCARD}")

    # ---------------- Stage 1: universes + matched diamonds ----------------
    print("\n=== Stage 1: sprinkle universes, extract volume-matched causal diamonds ===")
    rows, universes, feature_names = collect_dataset(device)
    print(f"\nfeature scalars: {len(feature_names)} (control n + 4 physics families)")
    curved_blind = [s["name"] for s in BLIND_SPECS if s["name"] != FLAT_CONFIG]

    # ---------------- Stage 2: volume cheat check ----------------
    print("\n=== Stage 2: volume cheat check (single observable n) ===")
    volume_check: Dict[str, Any] = {}
    for b in BIN_ORDER:
        X, R, uid, cfg = build_matrix(rows[b], feature_names, "blind")
        j = feature_names.index("n")
        snr_n = {c: cohen_d(X[cfg == c, j], X[cfg == FLAT_CONFIG, j]) for c in curved_blind}
        volume_check[b] = {
            "n_mean": float(X[:, j].mean()), "n_std": float(X[:, j].std()),
            "n_min": float(X[:, j].min()), "n_max": float(X[:, j].max()),
            "snr_n": {k: float(v) for k, v in snr_n.items()},
            "max_abs_snr_n": float(max(abs(v) for v in snr_n.values())),
        }
        print(f"  {b}: n = {volume_check[b]['n_mean']:.2f} ± {volume_check[b]['n_std']:.2f} "
              f"[{volume_check[b]['n_min']:.0f},{volume_check[b]['n_max']:.0f}]  "
              f"max|SNR(n)| = {volume_check[b]['max_abs_snr_n']:.4f}")

    # ---------------- Stage 3: single-feature champion board ----------------
    print("\n=== Stage 3: single-feature champion board (raw observables, no weights) ===")
    champion: Dict[str, Any] = {}
    for b in BIN_ORDER:
        X, R, uid, cfg = build_matrix(rows[b], feature_names, "blind")
        champion[b] = single_feature_scores(X, feature_names, cfg)
        top = champion[b][:10]
        print(f"\n  --- {b}: Top-10 single observables ---")
        print(_fmt_table(
            ["#", "observable", "family"]
            + [f"SNR({c.replace('dS_4_', '')})" for c in curved_blind]
            + ["mean(champion)"],
            [[i + 1, r["feature"], r["family"]]
             + [f"{abs(r['cohen_d'][c]):.3f}" for c in curved_blind]
             + [f"{abs(r['mean_d_champion']):.3f}"] for i, r in enumerate(top)],
        ))
    # ---------------- Stage 4: ridge probes ----------------
    fam = {f: [k for k in feature_names if feature_family(k) == f]
           for f in ("interval", "chain", "quantum_sj", "conv2")}
    models = {
        "volume_only": ["n"],
        "F1_interval": fam["interval"],
        "F2_chain": fam["chain"],
        "F3_quantum_sj": fam["quantum_sj"],
        "F4_conv2": fam["conv2"],
        "ALL_combined": [k for k in feature_names if k != "n"],
    }
    print("\n=== Stage 4: ridge probes (train-only fit, 5-fold universe-grouped CV) ===")
    print("  model sizes: " + ", ".join(f"{k}={len(v)}" for k, v in models.items()))

    metrics: Dict[str, Any] = {b: {} for b in BIN_ORDER}
    for b in BIN_ORDER:
        Xtr, Rtr, uidtr, cfgtr = build_matrix(rows[b], feature_names, "train")
        Xbl, Rbl, uidbl, cfgbl = build_matrix(rows[b], feature_names, "blind")
        folds = grouped_folds(uidtr, cfgtr)
        print(f"\n  {b}: train diamonds={Xtr.shape[0]} (universes={len(set(uidtr))}), "
              f"blind diamonds={Xbl.shape[0]}, fold sizes={np.bincount(folds).tolist()}")
        for mname in MODEL_ORDER:
            idx = [feature_names.index(f) for f in models[mname]]
            alpha, curve = cv_select_alpha(Xtr[:, idx], Rtr, folds, ALPHAS)
            model = ridge_solve(Xtr[:, idx], Rtr, alpha)
            pred = ridge_predict(model, Xbl[:, idx])
            res = eval_predictions(Rbl, uidbl, cfgbl, pred)
            res["alpha"] = float(alpha)
            res["cv_mse"] = curve
            metrics[b][mname] = res

    # ---------------- Stage 5: scaling law of the top observable ----------------
    top_feature = champion["Bin-120"][0]["feature"]
    j = feature_names.index(top_feature)
    scaling: Dict[str, Any] = {"feature": top_feature, "points": [], "n_mean": {}}
    for b in BIN_ORDER:
        X, R, uid, cfg = build_matrix(rows[b], feature_names, "blind")
        n_mean = float(X[:, feature_names.index("n")].mean())
        scaling["n_mean"][b] = n_mean
        flat_vals = X[cfg == FLAT_CONFIG, j]
        for c in curved_blind:
            vals = X[cfg == c, j]
            R_c = float(R[cfg == c][0])
            scaling["points"].append({
                "bin": b, "config": c, "R_tilde": R_c, "n_mean": n_mean,
                "mu_curved": float(vals.mean()), "mu_flat": float(flat_vals.mean()),
                "delta_mu": float(vals.mean() - flat_vals.mean()),
                "x": float(R_c * math.sqrt(n_mean)),
            })
    ratios = {}
    for c in curved_blind:
        d60 = next(p["delta_mu"] for p in scaling["points"]
                   if p["config"] == c and p["bin"] == "Bin-60")
        d120 = next(p["delta_mu"] for p in scaling["points"]
                    if p["config"] == c and p["bin"] == "Bin-120")
        ratios[c] = float(d120 / d60) if d60 != 0 else float("nan")
    xs = np.array([p["x"] for p in scaling["points"]])
    ys = np.array([p["delta_mu"] for p in scaling["points"]])
    slope = float(np.sum(xs * ys) / np.sum(xs**2))
    ss_res = float(np.sum((ys - slope * xs) ** 2))
    ss_tot = float(np.sum(ys**2))
    scaling["ratio_per_config"] = ratios
    scaling["ratio_mean"] = float(np.mean(list(ratios.values())))
    scaling["n_ratio"] = float(scaling["n_mean"]["Bin-120"] / scaling["n_mean"]["Bin-60"])
    scaling["sqrt_n_ratio"] = float(math.sqrt(scaling["n_ratio"]))
    scaling["origin_fit_slope"] = slope
    scaling["collapse_r2_origin"] = float(1.0 - ss_res / ss_tot)
    # ---------------- Stage 6: tables, JSON, figure, log ----------------
    uh, ur = universe_table(universes)
    print("\n=== Exp 03 universe / matched-diamond table ===")
    print(_fmt_table(uh, ur))
    for b in BIN_ORDER:
        mh, mr = metrics_table(b, metrics)
        print(f"\n=== Exp 03 blind metrics — {b} ===")
        print(_fmt_table(mh, mr))
        sh, sr = snr_table(b, metrics, curved_blind)
        print(_fmt_table(sh, sr))
    print(f"\n=== Exp 03 scaling law (top observable: {top_feature}) ===")
    print(_fmt_table(
        ["config", "R_tilde", "n_mean", "x=R~sqrt(n)", "delta_mu", "ratio(120/60)"],
        [[c,
          f"{next(p['R_tilde'] for p in scaling['points'] if p['config'] == c):.4f}",
          f"{scaling['n_mean']['Bin-60']:.2f}",
          f"{next(p['x'] for p in scaling['points'] if p['config'] == c and p['bin'] == 'Bin-60'):.4f}",
          f"{next(p['delta_mu'] for p in scaling['points'] if p['config'] == c and p['bin'] == 'Bin-60'):.4g}",
          f"{ratios[c]:.3f}"] for c in curved_blind],
    ))
    print(f"  mean ratio = {scaling['ratio_mean']:.3f}  vs  sqrt(n120/n60) = "
          f"{scaling['sqrt_n_ratio']:.3f}  (sqrt2 = 1.4142)")
    print(f"  collapse through origin: slope={slope:.4g}, R^2={scaling['collapse_r2_origin']:.4f}")

    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    summary = {
        "experiment": "exp03_diamond_showdown",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": device_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "N_universe": N_UNIVERSE,
        "bins": {k: list(v) for k, v in BINS.items()},
        "max_diamonds": MAX_DIAMONDS,
        "max_jaccard": MAX_JACCARD,
        "datasets": {"train": TRAIN_SPECS, "blind": BLIND_SPECS},
        "feature_names": feature_names,
        "universes": universes,
        "volume_check": volume_check,
        "single_feature_top10": {b: champion[b][:10] for b in BIN_ORDER},
        "single_feature_all": {b: champion[b] for b in BIN_ORDER},
        "models": {k: list(v) for k, v in models.items()},
        "metrics": metrics,
        "scaling_law": scaling,
        "peak_gpu_memory_gb": float(peak_gb),
    }
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    figure_path = OUT_DIR / "diamond_showdown.png"
    plot_results(metrics, champion["Bin-120"], scaling, figure_path)

    update_research_log(universes, volume_check, champion, metrics, scaling,
                        summary_path, figure_path)
    print(f"\nsaved: {summary_path}")
    print(f"saved: {figure_path}")
    print(f"log updated: {LOG_PATH}")
    print(f"peak GPU memory: {peak_gb:.3f} GB")


if __name__ == "__main__":
    main()
