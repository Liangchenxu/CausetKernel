"""Referee-level extensions for Exp 12b without rerunning preserved tasks."""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy.sparse.linalg import eigsh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp11_analytic_theory_and_closure import _cohen_d
from experiments.exp12_referee_proofing_closure import _fit_power_ci
from experiments.exp12b_closure_audit import (
    _annotate_task2a_flat,
    _fit_group,
    _mean_std,
    _schwarzschild_continuum_record,
    _schwarzschild_geometry,
    _schwarzschild_rho_bounds,
)
from src.curved_sprinkling import sprinkle_kasner_typeD_4d
from src.ppwave_sprinkling import sprinkle_boosted_ppwave_diamond_4d
from src.weyl_probes import (
    _exp06_geometry,
    _petrov_metrics,
    cubic_petrov_invariants,
)


SUMMARY = ROOT / "results" / "exp12b_closure_audit" / "summary.json"
OUT_DIR = SUMMARY.parent
REF_NBG = 20000
REF_MW = 4000
REQUESTED_STRONG_R0 = (3.6, 4.0, 4.65, 5.5, 6.5)
FALLBACK_STRONG_R0 = (3.8, 4.2, 4.75, 5.4, 6.2)
STRONG_TAU = 3.1
ABLATION_N = 10000
ABLATION_CLASSES = ("Mink", "ppWave", "KasnerD")
ABLATION_SEEDS = {
    "Mink": 127000,
    "ppWave": 127100,
    "KasnerD": 127200,
}


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _finite(obj: Any) -> None:
    if isinstance(obj, dict):
        for value in obj.values():
            _finite(value)
    elif isinstance(obj, list):
        for value in obj:
            _finite(value)
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"non-finite value: {obj}")


def _run_flat_controls(
    summary: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    records = []
    for j in range(4):
        path = OUT_DIR / f"_checkpoint_referee_flat_{j}.json"
        if path.exists():
            rec = _load(path)
        else:
            print(f"  [ref-flat] M=0 seed={j+1}/4", flush=True)
            rec = _schwarzschild_continuum_record(
                4.0, 3.1, 128000 + j,
                N_bg=REF_NBG, M_w=REF_MW, M=0.0,
            )
            path.write_text(json.dumps(rec), encoding="utf-8")
        records.append(rec)
    result = {
        "M": 0.0,
        "r0": 4.0,
        "tau_half": 3.1,
        "N_bg": REF_NBG,
        "M_w": REF_MW,
        "samples": len(records),
        "pool_selection": "continuous Sobol prefix (no rng.choice)",
        "volume_sampling": "5D Sobol with fifth coordinate as acceptance draw",
        "dipole_cv_flat_cont": _mean_std(
            [rec["features"]["dipole_cv"] for rec in records]
        ),
        "I2_flat_cont": _mean_std([rec["features"]["I2"] for rec in records]),
        "J3_flat_cont": _mean_std([rec["features"]["J3"] for rec in records]),
        "records": records,
    }
    return result, records


def _choose_strong_r0() -> Tuple[Tuple[float, ...], Dict[str, Any]]:
    probe = {}
    for r0 in REQUESTED_STRONG_R0:
        rmin = float(_schwarzschild_rho_bounds(1.0, r0, STRONG_TAU)["r_min"])
        probe[f"{r0:.2f}"] = rmin
    use_fallback = any(rmin <= 2.3 for rmin in probe.values())
    chosen = FALLBACK_STRONG_R0 if use_fallback else REQUESTED_STRONG_R0
    for r0 in chosen:
        if float(_schwarzschild_rho_bounds(1.0, r0, STRONG_TAU)["r_min"]) <= 2.2:
            raise AssertionError(f"r0={r0} violates r_min > 2.2M")
    return chosen, {
        "requested_r0_values": list(REQUESTED_STRONG_R0),
        "requested_r_min": probe,
        "fallback_rule": "use fallback if any requested r_min <= 2.3M",
        "used_fallback": bool(use_fallback),
        "chosen_r0_values": list(chosen),
    }


def _run_strong_group(
    flat: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    r0s, selection = _choose_strong_r0()
    points = []
    records = []
    for ri, r0 in enumerate(r0s):
        rmin = float(_schwarzschild_rho_bounds(1.0, r0, STRONG_TAU)["r_min"])
        if rmin <= 2.2:
            raise AssertionError(f"unsafe strong radius r0={r0}: r_min={rmin}")
        recs = []
        for rep in range(4):
            path = OUT_DIR / f"_checkpoint_referee_strong_{ri}_{rep}.json"
            if path.exists():
                rec = _load(path)
            else:
                print(
                    f"  [ref-strong] r0={r0:.2f} seed={rep+1}/4 r_min={rmin:.4f}",
                    flush=True,
                )
                rec = _schwarzschild_continuum_record(
                    r0, STRONG_TAU, 128200 + ri * 10 + rep,
                    N_bg=REF_NBG, M_w=REF_MW,
                )
                rec["r_min"] = rmin
                rec["r_min_gate_pass"] = bool(rmin > 2.2)
                path.write_text(json.dumps(rec), encoding="utf-8")
            if float(rec.get("r_min", 0.0)) <= 2.2:
                raise AssertionError(f"checkpoint r_min gate failed at r0={r0}")
            if int(rec["diamond_audit"]["violations"]) != 0:
                raise AssertionError(f"diamond checkpoint violations at r0={r0}")
            recs.append(rec)
        geom = _schwarzschild_geometry(r0, STRONG_TAU)
        dip = [r["features"]["dipole_cv"] for r in recs]
        sk = [r["features"]["petrov_skew"] for r in recs]
        j3 = [r["features"]["J3"] for r in recs]
        i2 = [r["features"]["I2"] for r in recs]
        eta = [d / geom["cv_geom"] for d in dip]
        points.append({
            "r0": float(r0),
            "r_min": rmin,
            "r_min_gate_pass": bool(rmin > 2.2),
            "cv_geom": float(geom["cv_geom"]),
            "dipole_cv_cont": _mean_std(dip),
            "petrov_skew_cont": _mean_std(sk),
            "J3_cont": _mean_std(j3),
            "eta_jac_cont": _mean_std(eta),
            "mean_I2": float(np.mean(i2)),
            "std_I2": float(np.std(i2)),
            "records": recs,
        })
        records.extend(recs)
    group = {
        "tau_half": STRONG_TAU,
        "r0_values": list(r0s),
        "samples_per_r0": 4,
        "selection": selection,
        "points": points,
    }
    _annotate_task2a_flat({"strong": group}, flat)
    return group, records, selection


def _fit_series(xs: Sequence[float], ys: Sequence[float], seed: int) -> Dict[str, Any]:
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    mask = ya > 0.0
    n_fit = int(mask.sum())
    if n_fit >= 2:
        result = _fit_power_ci(xa[mask], ya[mask], seed=seed)
    else:
        result = {"p": 0.0, "prefactor": 0.0, "r2": None, "p_ci95": [0.0, 0.0]}
    result["n_valid"] = n_fit
    result["r2"] = float(result["r2"]) if n_fit >= 3 else None
    result["r2_valid"] = bool(n_fit >= 3)
    return result


def _origin_fit_referee(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Any]:
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    slope = float(np.dot(xa, ya) / max(float(np.dot(xa, xa)), 1e-30))
    pred = slope * xa
    if len(xa) >= 3:
        denom = max(float(np.sum((ya - ya.mean()) ** 2)), 1e-30)
        r2 = 1.0 - float(np.sum((ya - pred) ** 2)) / denom
        return {"slope": slope, "r2": float(r2), "r2_valid": True, "n_points": len(xa)}
    return {"slope": slope, "r2": None, "r2_valid": False, "n_points": len(xa)}


def _fit_referee_group(
    group: Dict[str, Any], flat: Dict[str, Any], seed: int,
) -> Dict[str, Any]:
    r0s = np.asarray(group["r0_values"], dtype=np.float64)
    cv = np.asarray([p["cv_geom"] for p in group["points"]], dtype=np.float64)
    tau_half = float(group["tau_half"])
    mt = tau_half ** 2 / r0s ** 3
    methods = {
        "raw": np.asarray([p["dipole_cv_cont"][0] for p in group["points"]]),
        "delta_amp": np.asarray([p["Delta_cont"] for p in group["points"]]),
        "delta_I2": np.asarray([p["Delta_I2_cont"] for p in group["points"]]),
    }
    fits = {}
    for index, (name, values) in enumerate(methods.items()):
        fits[name] = {
            "signal": [float(x) for x in values],
            "power": _fit_series(r0s, values, seed + index * 100),
            "M_tau2_r3_origin": _origin_fit_referee(mt, values),
            "CV_geom_origin": _origin_fit_referee(cv, values),
        }
    j3_records = [
        float(rec["features"]["J3"])
        for point in group["points"]
        for rec in point["records"]
    ]
    raw = fits["raw"]
    return {
        "r0_values": list(group["r0_values"]),
        "n_points": len(group["r0_values"]),
        "J3_cont": _mean_std(j3_records),
        "methods": fits,
        "power": raw["power"],
        "M_tau2_r3_origin": raw["M_tau2_r3_origin"],
        "CV_geom_origin": raw["CV_geom_origin"],
        "flat_controls": {
            "dipole_cv_flat_cont": flat["dipole_cv_flat_cont"],
            "I2_flat_cont": flat["I2_flat_cont"],
            "N_bg": flat["N_bg"],
            "M_w": flat["M_w"],
            "samples": flat["samples"],
        },
        "R2_rule": "null when fewer than three valid regression points",
    }


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if float(aa.std()) <= 0.0 or float(bb.std()) <= 0.0:
        return 0.0
    return float(abs(np.corrcoef(aa, bb)[0, 1]))


def _project_basis(
    S: torch.Tensor, tau: np.ndarray, u_rad: np.ndarray, basis_name: str,
) -> torch.Tensor:
    S64 = S.to(torch.float64)
    if basis_name == "none":
        return 0.5 * (S64 + S64.t())
    columns = [torch.ones(S.shape[0], dtype=torch.float64, device=S.device)]
    if basis_name in ("[1,tau_vol]", "[1,tau_vol,u_rad]", "parity_full"):
        columns.append(torch.as_tensor(tau, dtype=torch.float64, device=S.device))
    if basis_name in ("[1,tau_vol,u_rad]", "parity_full"):
        columns.append(torch.as_tensor(u_rad, dtype=torch.float64, device=S.device))
    if basis_name == "parity_full":
        columns.append(torch.as_tensor(u_rad, dtype=torch.float64, device=S.device) ** 2)
    Q, _ = torch.linalg.qr(torch.stack(columns, dim=1), mode="reduced")
    PS = S64 - Q @ (Q.t() @ S64)
    G = PS - (PS @ Q) @ Q.t()
    return 0.5 * (G + G.t())


def _top_six(G: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    m = int(G.shape[0])
    if m <= 1200:
        vals, vecs = torch.linalg.eigh(G)
        return vals[-6:].flip(0).cpu().numpy(), vecs[:, -6:].flip(1).cpu().numpy()
    g_np = G.cpu().numpy().astype(np.float64, copy=True)
    v0 = np.linspace(1.0, 2.0, m, dtype=np.float64)
    v0 /= np.linalg.norm(v0)
    vals, vecs = eigsh(g_np, k=6, which="LA", tol=1e-12, maxiter=3000, ncv=48, v0=v0)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


def _kernel_for_clock(D: np.ndarray, clock: str) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    n = int(D.shape[0])
    past = D.sum(axis=0, dtype=np.int64).astype(np.float64)
    future = D.sum(axis=1, dtype=np.int64).astype(np.float64)
    p4, f4 = np.power(past, 0.25), np.power(future, 0.25)
    tau_all = np.divide(p4, p4 + f4, out=np.zeros_like(p4), where=(p4 + f4) > 0.0)
    product = np.power(np.clip(past * future, 0.0, None), 0.25)
    u_all = 1.0 - product / max(float(product.max()), 1e-12)
    m = max(4, int(round(0.5 * n)))
    if clock == "tau_chain":
        _, _, _, _, wide_idx, canon = _exp06_geometry(D, waist_frac=0.5)
        support = canon[wide_idx].astype(np.int64)
    elif clock == "tau_vol":
        support = np.argsort(np.abs(tau_all - 0.5), kind="stable")[:m].astype(np.int64)
    else:
        raise ValueError(clock)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Db = torch.as_tensor(D, dtype=torch.bool, device=dev)
    sup = torch.as_tensor(support, dtype=torch.int64, device=dev)
    Bp = Db[:, sup].t()
    Bf = Db[sup, :]
    B = Bp | Bf
    local = torch.arange(support.size, device=dev)
    B[local, sup] = True
    F = B.to(torch.float32)
    del Bp, Bf, B, Db
    sizes = F.sum(dim=1, keepdim=True)
    S = F @ F.t()
    sizes_np = sizes.squeeze(1)
    union = sizes_np[:, None] + sizes_np[None, :] - S
    S = S / torch.clamp(union, min=1.0)
    S = 0.5 * (S + S.t())
    del F, sizes, union
    return S, support, tau_all[support], u_all[support]


def _variant_metrics(
    S: torch.Tensor, tau: np.ndarray, u: np.ndarray, basis: str,
) -> Tuple[Dict[str, float], np.ndarray]:
    G = _project_basis(S, tau, u, basis)
    vals, vecs = _top_six(G)
    metrics = _petrov_metrics(vals[:3])
    metrics.update(cubic_petrov_invariants(vals[:3]))
    del G
    return {key: float(metrics[key]) for key in ("dipole_cv", "petrov_skew", "J3")}, vecs


def _generate_ablation_diamond(
    kind: str, seed: int,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], float]:
    t0 = time.perf_counter()
    if kind == "Mink":
        D, coords = sprinkle_boosted_ppwave_diamond_4d(
            ABLATION_N, omega=0.0, eta_boost=0.0, seed=seed, device="cuda"
        )
    elif kind == "ppWave":
        D, coords = sprinkle_boosted_ppwave_diamond_4d(
            ABLATION_N, omega=1.215, eta_boost=0.0, seed=seed, device="cuda"
        )
    else:
        D, coords = sprinkle_kasner_typeD_4d(
            ABLATION_N, rho=0.08625, seed=seed, device="cuda"
        )
    return np.asarray(D, dtype=bool), coords, float(time.perf_counter() - t0)


def _fivefold_accuracy(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
    folds_pos = np.arange(len(x_pos)) % 5
    folds_neg = np.arange(len(x_neg)) % 5
    correct = 0
    for fold in range(5):
        train_pos = x_pos[folds_pos != fold]
        train_neg = x_neg[folds_neg != fold]
        test_pos = x_pos[folds_pos == fold]
        test_neg = x_neg[folds_neg == fold]
        mean_pos, mean_neg = float(train_pos.mean()), float(train_neg.mean())
        threshold = 0.5 * (mean_pos + mean_neg)
        direction = 1.0 if mean_pos >= mean_neg else -1.0
        correct += int(np.sum((test_pos - threshold) * direction > 0.0))
        correct += int(np.sum((test_neg - threshold) * direction < 0.0))
    return float(correct / (len(x_pos) + len(x_neg)))


def _run_ablation() -> Dict[str, Any]:
    clock_records = []
    basis_records = []
    basis_names = (
        "none", "[1]", "[1,tau_vol]", "[1,tau_vol,u_rad]", "parity_full"
    )
    index = 0
    for kind in ABLATION_CLASSES:
        for j in range(8):
            index += 1
            seed = ABLATION_SEEDS[kind] + j
            path = OUT_DIR / f"_checkpoint_referee_ablation_{kind}_{j}.json"
            if path.exists():
                row = _load(path)
                clock_records.append(row)
                if kind == "KasnerD":
                    for basis in basis_names:
                        basis_records.append({"basis": basis, **row["axis"][basis]})
                continue
            print(f"  [ablation-features] {index}/24 {kind} {j+1}/8", flush=True)
            D, coords, geometry_sec = _generate_ablation_diamond(kind, seed)
            feature_t0 = time.perf_counter()
            row = {
                "kind": kind, "seed": int(seed), "n": ABLATION_N,
                "geometry_sec": geometry_sec, "clocks": {}, "bases": {}, "axis": {},
            }
            for clock in ("tau_chain", "tau_vol"):
                S, support, tau, u_rad = _kernel_for_clock(D, clock)
                bases = basis_names if clock == "tau_chain" else ("parity_full",)
                for basis in bases:
                    metrics, vecs = _variant_metrics(S, tau, u_rad, basis)
                    row["clocks"].setdefault(clock, {})[basis] = metrics
                    if clock == "tau_chain":
                        row["bases"][basis] = metrics
                        if kind == "KasnerD":
                            axis = np.asarray(coords["x"], dtype=np.float64)[support]
                            corr = [_abs_corr(vecs[:, i], axis) for i in range(6)]
                            row["axis"][basis] = {
                                "v3_axis": corr[2],
                                "v4_axis": corr[3],
                                "v4_gt_v3": bool(corr[3] > corr[2]),
                            }
                del S, tau, u_rad
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            row["feature_sec"] = float(time.perf_counter() - feature_t0)
            path.write_text(json.dumps(row), encoding="utf-8")
            clock_records.append(row)
            if kind == "KasnerD":
                for basis in basis_names:
                    basis_records.append({"basis": basis, **row["axis"][basis]})

    def _values(clock: str, basis: str, kind: str, feature: str) -> np.ndarray:
        return np.asarray([
            row["clocks"][clock][basis][feature]
            for row in clock_records if row["kind"] == kind
        ], dtype=np.float64)

    clock_summary = {}
    for clock in ("tau_chain", "tau_vol"):
        mink_d = _values(clock, "parity_full", "Mink", "dipole_cv")
        pp_d = _values(clock, "parity_full", "ppWave", "dipole_cv")
        pp_j3 = _values(clock, "parity_full", "ppWave", "J3")
        kas_j3 = _values(clock, "parity_full", "KasnerD", "J3")
        clock_summary[clock] = {
            "mink_dipole_cv": _mean_std(mink_d),
            "ppwave_dipole_cv": _mean_std(pp_d),
            "snr_ppwave_vs_mink": float(_cohen_d(pp_d, mink_d)),
            "ppwave_vs_kasnerD_J3_accuracy": _fivefold_accuracy(pp_j3, kas_j3),
            "ppwave_vs_kasnerD_J3_cohen_d": float(_cohen_d(pp_j3, kas_j3)),
        }

    basis_summary = {}
    for basis in basis_names:
        mink_d = _values("tau_chain", basis, "Mink", "dipole_cv")
        pp_d = _values("tau_chain", basis, "ppWave", "dipole_cv")
        axis = [row for row in basis_records if row["basis"] == basis]
        basis_summary[basis] = {
            "mink_dipole_cv": _mean_std(mink_d),
            "ppwave_dipole_cv": _mean_std(pp_d),
            "snr_ppwave_vs_mink": float(_cohen_d(pp_d, mink_d)),
            "kasnerD_v3_axis": _mean_std([row["v3_axis"] for row in axis]),
            "kasnerD_v4_axis": _mean_std([row["v4_axis"] for row in axis]),
            "kasnerD_v4_gt_v3_rate": float(np.mean([row["v4_gt_v3"] for row in axis])),
        }

    return {
        "n": ABLATION_N,
        "samples_per_class": 8,
        "classes": list(ABLATION_CLASSES),
        "ppwave_omega": 1.215,
        "kasnerD_rho": 0.08625,
        "clock_summary": clock_summary,
        "basis_summary": basis_summary,
        "clock_definition": "tau_chain vs tau_vol waist at 50%; both use parity_full",
        "basis_definition": "five nested projections on the production tau_chain waist",
        "records": clock_records,
    }


def _collect_bombelli_scaling() -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    e09 = _load(ROOT / "results" / "exp09_variance_and_parity_projection" / "summary.json")
    c09 = e09["subexperiment_C"]
    rows.append({
        "experiment": "Exp 09", "n": int(c09["n"]),
        "flat_dipole_cv": float(c09["group_stats"]["Mink"]["dipole_cv"][0]),
        "field": "subexperiment_C/group_stats/Mink/dipole_cv",
    })
    e10 = _load(ROOT / "results" / "exp10_schwarzschild_and_universal_law" / "summary.json")
    for n_text, values in e10["subexperiment_C"]["scaling"]["by_n"].items():
        rows.append({
            "experiment": "Exp 10", "n": int(n_text),
            "flat_dipole_cv": float(values["flat_dipole_cv"][0]),
            "field": "subexperiment_C/scaling/by_n/flat_dipole_cv",
        })
    e11 = _load(ROOT / "results" / "exp11_analytic_theory_and_closure" / "summary.json")
    rows.append({
        "experiment": "Exp 11", "n": int(e11["subexperiment_C"]["n"]),
        "flat_dipole_cv": float(e11["subexperiment_C"]["group_stats"]["Mink"]["dipole_cv"][0]),
        "field": "subexperiment_C/group_stats/Mink/dipole_cv",
    })
    e12 = _load(ROOT / "results" / "exp12_referee_proofing_closure" / "summary.json")
    rows.append({
        "experiment": "Exp 12A", "n": int(e12["moduleA"]["n"]),
        "flat_dipole_cv": float(e12["moduleA"]["group_stats"]["Mink"]["dipole_cv"][0]),
        "field": "moduleA/group_stats/Mink/dipole_cv",
    })
    rows.append({
        "experiment": "Exp 12D", "n": int(e12["moduleD"]["n"]),
        "flat_dipole_cv": float(e12["moduleD"]["baseline_stats"]["Mink"]["v7_050_dipole_cv"][0]),
        "field": "moduleD/baseline_stats/Mink/v7_050_dipole_cv",
    })
    e12b = _load(SUMMARY)
    mink_b = e12b["task2B"]["mink"]
    rows.append({
        "experiment": "Exp 12b", "n": int(e12b["task2B"]["n"]),
        "flat_dipole_cv": float(np.mean([r["features"]["dipole_cv"] for r in mink_b])),
        "field": "task2B/mink/features/dipole_cv",
    })
    ns = np.asarray([row["n"] for row in rows], dtype=np.float64)
    sig = np.asarray([row["flat_dipole_cv"] for row in rows], dtype=np.float64)
    fit = _fit_power_ci(ns, sig, seed=129000)
    alpha = float(fit["p"])
    c = float(fit["prefactor"])
    eta = float(e11["subexperiment_A"]["eta_jac"])
    h0, target_snr = 1.0e-2, 3.0
    response = eta * h0
    target_noise = response / target_snr
    n_single = (c / target_noise) ** (1.0 / alpha) if alpha > 0.0 else float("inf")
    k_rep = 8
    n_ensemble = (
        (c / (target_noise * math.sqrt(k_rep))) ** (1.0 / alpha)
        if alpha > 0.0 else float("inf")
    )
    return {
        "source_scope": "verified V7_jac_parity Mink flat dipole_cv from Exp 09-12b; non-V7 Exp 06-08 families audited but excluded from this V7 fit",
        "rows": rows,
        "fit": fit,
        "fit_alpha": alpha,
        "fit_c": c,
        "fit_r2": float(fit["r2"]),
        "eta_jac_linear": eta,
        "h0": h0,
        "target_snr": target_snr,
        "signal_response": float(response),
        "target_noise": float(target_noise),
        "single_diamond_N_req": float(n_single),
        "representative_ensemble_K": k_rep,
        "ensemble_N_per_diamond": float(n_ensemble),
        "ensemble_total_elements": float(k_rep * n_ensemble),
        "ensemble_formula": "N_required(K)=K*[3*c/(eta*h0*sqrt(K))]^(1/alpha)",
        "bombelli_thickness_benchmark": 1.0e8,
    }


def _bootstrap_mean_difference(
    group_values: np.ndarray, flat_values: np.ndarray,
    seed: int, n_boot: int = 2000,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        ig = rng.integers(0, len(group_values), len(group_values))
        iff = rng.integers(0, len(flat_values), len(flat_values))
        boots[i] = float(group_values[ig].mean() - flat_values[iff].mean())
    return {
        "estimate": float(group_values.mean() - flat_values.mean()),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "group_mean": float(group_values.mean()),
        "flat_mean": float(flat_values.mean()),
        "n_boot": n_boot,
    }


def _linear_unbiased_i3() -> Dict[str, Any]:
    e12 = _load(ROOT / "results" / "exp12_referee_proofing_closure" / "summary.json")
    a_records = e12["moduleA"]["records"]
    flat12 = np.asarray([
        r["features"]["I3"] for r in a_records if r.get("label") == "Mink"
    ], dtype=np.float64)
    kasner = {}
    for label in ("ppWave_C", "KasnerI_u4", "KasnerI_u2", "KasnerD_u1"):
        vals = np.asarray([
            r["features"]["I3"] for r in a_records if r.get("label") == label
        ], dtype=np.float64)
        kasner[label] = _bootstrap_mean_difference(vals, flat12, 129100 + len(kasner))
    schw12 = {}
    for label in ("r4.00", "r4.30", "r4.65", "r5.05", "r5.50"):
        vals = np.asarray([
            r["features"]["I3"] for r in e12["moduleB"]["records"]
            if r.get("label") == label
        ], dtype=np.float64)
        schw12[label] = _bootstrap_mean_difference(
            vals, flat12, 129200 + len(schw12)
        )
    e12b = _load(SUMMARY)
    flat_b = np.asarray([
        r["features"]["I3"] for r in e12b["task2B"]["mink"]
    ], dtype=np.float64)
    schw12b = {}
    for key, records in e12b["task2B"]["groups"].items():
        vals = np.asarray([r["features"]["I3"] for r in records], dtype=np.float64)
        schw12b[key] = _bootstrap_mean_difference(
            vals, flat_b, 129300 + len(schw12b)
        )
    return {
        "definition": "E[I3]-E[I3]_flat; linear numerator with no denominator",
        "exp12_kasner": kasner,
        "exp12_schwarzschild": schw12,
        "exp12b_schwarzschild": schw12b,
        "n_boot": 2000,
    }


def _remove_checkpoints() -> None:
    for pattern in (
        "_checkpoint_referee_flat_*.json",
        "_checkpoint_referee_strong_*.json",
        "_checkpoint_referee_ablation_*.json",
    ):
        for path in OUT_DIR.glob(pattern):
            path.unlink()


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    summary = _load(SUMMARY)
    safe_flat = summary.get("task2A_flat_controls_safe_retained")
    if safe_flat is None:
        candidate = summary.get("task2A_flat_controls", {})
        if int(candidate.get("M_w", -1)) != 5000:
            raise AssertionError("matched M_w=5000 safe-retained controls are missing")
        safe_flat = copy.deepcopy(candidate)
    safe = copy.deepcopy(summary["task2A"]["safe"])
    _annotate_task2a_flat({"safe": safe}, safe_flat)

    wall0 = time.perf_counter()
    flat, flat_records = _run_flat_controls(summary)
    strong, strong_records, selection = _run_strong_group(flat)
    task2a = {"safe": safe, "strong": strong}
    fits = {
        "safe": _fit_referee_group(safe, safe_flat, 130000),
        "strong": _fit_referee_group(strong, flat, 130100),
    }
    ablation = _run_ablation()
    bombelli = _collect_bombelli_scaling()
    i3_linear = _linear_unbiased_i3()
    wall_sec = float(time.perf_counter() - wall0)
    peak = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
    flat_sec = sum(float(rec.get("elapsed_sec", 0.0)) for rec in flat_records)
    strong_sec = sum(float(rec.get("elapsed_sec", 0.0)) for rec in strong_records)
    ablation_sec = sum(
        float(row.get("geometry_sec", 0.0)) + float(row.get("feature_sec", 0.0))
        for row in ablation["records"]
    )
    recorded_extension_sec = float(flat_sec + strong_sec + ablation_sec)
    previous_extension = summary.get("referee_extension", {})
    base_elapsed = float(
        previous_extension.get(
            "base_elapsed_sec",
            float(summary.get("elapsed_sec", 0.0))
            - float(previous_extension.get("wall_sec", 0.0)),
        )
    )

    updated = dict(summary)
    updated["configs"] = {
        **summary.get("configs", {}),
        "N_bg_schw": REF_NBG,
        "M_w_schw": REF_MW,
        "task2a_flat_samples": 4,
        "task2a_strong_r0_values": list(strong["r0_values"]),
        "task2a_strong_samples_per_r0": 4,
        "safe_retained_N_bg": safe_flat["N_bg"],
        "safe_retained_M_w": safe_flat["M_w"],
    }
    updated["task2A"] = task2a
    updated["task2A_fits"] = fits
    updated["task2A_flat_controls"] = flat
    updated["task2A_flat_controls_safe_retained"] = safe_flat
    updated["task2A_strong_selection"] = selection
    updated["ablation_clock_and_basis"] = ablation
    updated["bombelli_scaling"] = bombelli
    updated["linear_unbiased_I3"] = i3_linear
    updated["elapsed_sec"] = float(base_elapsed + recorded_extension_sec)
    updated["peak_gpu_memory_gb"] = float(
        max(float(summary.get("peak_gpu_memory_gb", 0.0)), peak)
    )
    updated["referee_extension"] = {
        "base_elapsed_sec": base_elapsed,
        "wall_sec_current_run": wall_sec,
        "recorded_extension_sec": recorded_extension_sec,
        "flat_sample_elapsed_sec": flat_sec,
        "strong_sample_elapsed_sec": strong_sec,
        "ablation_elapsed_sec": ablation_sec,
        "peak_gpu_memory_gb": peak,
        "flat_records": len(flat_records),
        "strong_records": len(strong_records),
        "preserved_tasks": ["task1", "task1_extra", "task2B", "task2B_analysis"],
        "statistical_rule": "R2 is null for fewer than three valid regression points",
    }
    _finite(updated)
    SUMMARY.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
    _remove_checkpoints()
    print(
        f"Referee extensions complete: wall={wall_sec:.1f}s peak={peak:.3f}GB "
        f"flat={flat['dipole_cv_flat_cont'][0]:.6f} "
        f"strong_r0={strong['r0_values']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
