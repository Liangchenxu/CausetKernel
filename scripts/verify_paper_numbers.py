"""Generate and verify every quantitative macro used by paper/main.tex."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
MAIN = PAPER / "main.tex"
MACROS = PAPER / "verified_values.tex"
BIB = PAPER / "references.bib"
REPORT = ROOT / "reports" / "paper_verification_report.md"
REPORT_DIR = ROOT / "reports"
README_MD = ROOT / "README.md"
CITATION_CFF = ROOT / "CITATION.cff"
ZENODO_JSON = ROOT / ".zenodo.json"

SUMMARY_PATHS = {
    "exp10": ROOT / "results" / "exp10_schwarzschild_and_universal_law" / "summary.json",
    "exp11": ROOT / "results" / "exp11_analytic_theory_and_closure" / "summary.json",
    "exp12": ROOT / "results" / "exp12_referee_proofing_closure" / "summary.json",
    "exp12b": ROOT / "results" / "exp12b_closure_audit" / "summary.json",
}


def _assert_finite(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            _assert_finite(value, f"{path}/{key}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            _assert_finite(value, f"{path}/{index}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"Non-finite JSON value at {path}: {obj}")


def _load_summaries() -> Dict[str, Dict[str, Any]]:
    data = {}
    for name, path in SUMMARY_PATHS.items():
        obj = json.loads(path.read_text(encoding="utf-8"))
        _assert_finite(obj)
        data[name] = obj
    return data


def _num(value: float, digits: int = 4) -> str:
    value = float(value)
    if value == 0.0:
        return "0"
    if abs(value) < 1.0e-3 or abs(value) >= 1.0e4:
        mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
        return f"{mantissa}\\times10^{{{int(exponent)}}}"
    return f"{value:.{digits}g}"


def _math(value: float) -> str:
    return "$" + _num(value) + "$"


def _stat(values: Sequence[float], digits: int = 4) -> str:
    return "$" + _num(values[0], digits) + "\\pm" + _num(values[1], digits) + "$"


def _pct(value: float, digits: int = 4) -> str:
    return f"{100.0 * float(value):.{digits}g}\\%"


def _ci(item: Dict[str, Any]) -> str:
    lo, hi = item["ci95"]
    return f"$[{_num(lo)}, {_num(hi)}]$"


_ASCII_REPLACEMENTS = {
    "\u00b1": r"\pm ",
    "\u00b2": "^2",
    "\u00b3": "^3",
    "\u2014": "---",
    "\u2013": "--",
    "\u2212": "-",
    "\u03bc": r"\mu ",
    "\u03b7": r"\eta ",
    "\u03c4": r"\tau ",
    "\u03b1": r"\alpha ",
    "\u03a9": r"\Omega ",
    "\u2264": r"\le ",
    "\u2265": r"\ge ",
    "\u00d7": r"\times ",
    "\u2018": "`",
    "\u2019": "'",
    "\u201c": "``",
    "\u201d": "''",
}


def _normalize_latex_ascii(text: str, path: Path) -> str:
    repaired = text
    for source, target in _ASCII_REPLACEMENTS.items():
        repaired = repaired.replace(source, target)
    remaining = sorted({char for char in repaired if ord(char) > 127})
    if remaining:
        rendered = ", ".join(f"U+{ord(char):04X}" for char in remaining)
        raise AssertionError(
            f"Unmapped non-ASCII character(s) in {path.relative_to(ROOT)}: {rendered}"
        )
    return repaired


def _table_macro(name: str, rows: Iterable[str]) -> Tuple[str, str]:
    cleaned = [row.rstrip("%") for row in rows]
    return name, "%\n" + "%\n".join(cleaned) + "\n"


def _build_macros(data: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    e11, e12, e12b = data["exp11"], data["exp12"], data["exp12b"]
    a11 = e11["subexperiment_A"]
    m0 = e12["module0"]
    a12, b12, c12, d12, e12e = (
        e12["moduleA"], e12["moduleB"], e12["moduleC"],
        e12["moduleD"], e12["moduleE"],
    )
    t1, t1x = e12b["task1"], e12b["task1_extra"]
    t2a, t2af = e12b["task2A"], e12b["task2A_fits"]
    flat = e12b["task2A_flat_controls"]
    flat_safe = e12b["task2A_flat_controls_safe_retained"]
    ablation = e12b["ablation_clock_and_basis"]
    bombelli = e12b["bombelli_scaling"]
    i3 = e12b["linear_unbiased_I3"]
    t2b = e12b["task2B_analysis"]
    nar = next(p for p in t1["points"]
               if p["kind"] == "Nariai" and abs(p["eta0"] - 1.02) < 1e-9)
    pp = [p for p in t1["points"] if p["kind"] == "ppWave"]
    nn = [p for p in t1["points"] if p["kind"] == "Nariai"]
    t2a_records = [
        rec for group in t2a.values()
        for point in group["points"]
        for rec in point["records"]
    ]
    flat_records = list(flat["records"])
    diamond_records = t2a_records + flat_records
    diamond_checks = sum(int(rec["diamond_audit"]["checked"]) for rec in diamond_records)
    diamond_violations = sum(
        int(rec["diamond_audit"]["violations"]) for rec in diamond_records
    )
    diamond_max_ratio = max(
        float(rec["diamond_audit"]["max_occupied_over_dt"]) for rec in diamond_records
    )

    macros: Dict[str, str] = {
        "BinetMaxErr": _num(m0["audit"]["max_relative_error"]),
        "BinetFluct": _num(m0["audit"]["max_first_integral_fluctuation"]),
        "BinetPairs": str(m0["audit"]["pair_count"]),
        "BinetThreshold": _num(m0["audit"]["solver_threshold"]),
        "BinetFluctThreshold": _num(m0["audit"]["first_integral_threshold"]),
        "TransViolations": str(max(e12["moduleB"]["transitivity_n2000"].values())),
        "MilneCV": _num(e11["audits"]["geometry_controls"]["milne_rho=0.08"]["cv_geom"]),
        "MassDimMink": _num(d12["mink_mm_gate"]["mean"]),
        "MassDimMinkStd": _num(d12["mink_mm_gate"]["std"]),
        "CollapseCount": str(len(a11["collapse_points"])),
        "OldAxisRtwo": _num(a11["old_axis_fit"]["r2"]),
        "NewAxisRtwo": _num(a11["new_cv_axis_fit"]["r2"]),
        "EtaJac": _num(a11["eta_jac"]),
        "Ccont": _num(a11["c_cont"]),
        "CrossEtaCV": _num(a11["cross_spacetime_eta_cv"]),
        "ContNbg": str(e12b["configs"]["N_bg"]),
        "ContMw": str(e12b["configs"]["M_w"]),
        "ContMinkDip": _num(t1["points"][0]["dipole_cv_cont"][0]),
        "ContMinkDipStd": _num(t1["points"][0]["dipole_cv_cont"][1]),
        "PpEtaLow": _num(pp[0]["eta_jac_cont"][0]),
        "PpEtaMid": _num(pp[1]["eta_jac_cont"][0]),
        "PpEtaHigh": _num(pp[2]["eta_jac_cont"][0]),
        "NarEtaLow": _num(nn[0]["eta_jac_cont"][0]),
        "NarEtaMid": _num(nn[1]["eta_jac_cont"][0]),
        "NarEtaHigh": _num(nn[2]["eta_jac_cont"][0]),
        "NarContDip": _num(nar["dipole_cv_cont"][0]),
        "NarContDipStd": _num(nar["dipole_cv_cont"][1]),
        "NarContJthree": _num(nar["J3_cont"][0]),
        "NarContJthreeStd": _num(nar["J3_cont"][1]),
        "CoordSliceDip": _num(m0["points"][6]["dipole_cv_cont"][0]),
        "SolverErrTen": _num(e12b["solver_accuracy_audit"]["max_rel_err_solver_10x48_vs_20x64"]),
        "SolverErrFour": _num(e12b["solver_accuracy_audit"]["max_rel_err_solver_4x24_vs_20x64"]),
        "SchwContNbg": str(e12b["configs"]["N_bg_schw"]),
        "SchwContMw": str(e12b["configs"]["M_w_schw"]),
        "SchwSafeP": _num(t2af["safe"]["methods"]["raw"]["power"]["p"]),
        "SchwSafePlow": _num(t2af["safe"]["methods"]["raw"]["power"]["p_ci95"][0]),
        "SchwSafePhigh": _num(t2af["safe"]["methods"]["raw"]["power"]["p_ci95"][1]),
        "SchwSafeRtwo": _num(t2af["safe"]["methods"]["raw"]["power"]["r2"]),
        "SchwSafeMOriginRtwo": _num(t2af["safe"]["methods"]["raw"]["M_tau2_r3_origin"]["r2"]),
        "SchwStrongP": _num(t2af["strong"]["methods"]["raw"]["power"]["p"]),
        "SchwStrongPlow": _num(t2af["strong"]["methods"]["raw"]["power"]["p_ci95"][0]),
        "SchwStrongPhigh": _num(t2af["strong"]["methods"]["raw"]["power"]["p_ci95"][1]),
        "SchwStrongRtwo": _num(t2af["strong"]["methods"]["raw"]["power"]["r2"]),
        "SchwStrongMOriginRtwo": _num(t2af["strong"]["methods"]["raw"]["M_tau2_r3_origin"]["r2"]),
        "SchwSafeDeltaP": _num(t2af["safe"]["methods"]["delta_amp"]["power"]["p"]),
        "SchwSafeDeltaPlow": _num(t2af["safe"]["methods"]["delta_amp"]["power"]["p_ci95"][0]),
        "SchwSafeDeltaPhigh": _num(t2af["safe"]["methods"]["delta_amp"]["power"]["p_ci95"][1]),
        "SchwSafeDeltaRtwo": _num(t2af["safe"]["methods"]["delta_amp"]["power"]["r2"]),
        "SchwSafeDeltaMOrigin": _num(t2af["safe"]["methods"]["delta_amp"]["M_tau2_r3_origin"]["r2"]),
        "SchwSafeDeltaITwoP": _num(t2af["safe"]["methods"]["delta_I2"]["power"]["p"]),
        "SchwSafeDeltaITwoPlow": _num(t2af["safe"]["methods"]["delta_I2"]["power"]["p_ci95"][0]),
        "SchwSafeDeltaITwoPhigh": _num(t2af["safe"]["methods"]["delta_I2"]["power"]["p_ci95"][1]),
        "SchwSafeDeltaITwoRtwo": _num(t2af["safe"]["methods"]["delta_I2"]["power"]["r2"]),
        "SchwSafeDeltaITwoMOrigin": _num(t2af["safe"]["methods"]["delta_I2"]["M_tau2_r3_origin"]["r2"]),
        "SchwSafeDeltaITwoCvOrigin": _num(t2af["safe"]["methods"]["delta_I2"]["CV_geom_origin"]["r2"]),
        "SchwStrongDeltaP": _num(t2af["strong"]["methods"]["delta_amp"]["power"]["p"]),
        "SchwStrongDeltaPlow": _num(t2af["strong"]["methods"]["delta_amp"]["power"]["p_ci95"][0]),
        "SchwStrongDeltaPhigh": _num(t2af["strong"]["methods"]["delta_amp"]["power"]["p_ci95"][1]),
        "SchwStrongDeltaRtwo": _num(t2af["strong"]["methods"]["delta_amp"]["power"]["r2"]),
        "SchwStrongDeltaMOrigin": _num(t2af["strong"]["methods"]["delta_amp"]["M_tau2_r3_origin"]["r2"]),
        "SchwStrongDeltaITwoP": _num(t2af["strong"]["methods"]["delta_I2"]["power"]["p"]),
        "SchwStrongDeltaITwoPlow": _num(t2af["strong"]["methods"]["delta_I2"]["power"]["p_ci95"][0]),
        "SchwStrongDeltaITwoPhigh": _num(t2af["strong"]["methods"]["delta_I2"]["power"]["p_ci95"][1]),
        "SchwStrongDeltaITwoRtwo": _num(t2af["strong"]["methods"]["delta_I2"]["power"]["r2"]),
        "SchwStrongDeltaITwoMOrigin": _num(t2af["strong"]["methods"]["delta_I2"]["M_tau2_r3_origin"]["r2"]),
        "SchwStrongDeltaITwoCvOrigin": _num(t2af["strong"]["methods"]["delta_I2"]["CV_geom_origin"]["r2"]),
        "SchwSafeJthree": _num(t2af["safe"]["J3_cont"][0]),
        "SchwSafeJthreeStd": _num(t2af["safe"]["J3_cont"][1]),
        "SchwStrongJthree": _num(t2af["strong"]["J3_cont"][0]),
        "SchwStrongJthreeStd": _num(t2af["strong"]["J3_cont"][1]),
        "SchwFlatDip": _num(flat["dipole_cv_flat_cont"][0]),
        "SchwFlatDipStd": _num(flat["dipole_cv_flat_cont"][1]),
        "SchwFlatITwo": _num(flat["I2_flat_cont"][0]),
        "SchwFlatITwoStd": _num(flat["I2_flat_cont"][1]),
        "SchwFlatJthree": _num(flat["J3_flat_cont"][0]),
        "SchwFlatJthreeStd": _num(flat["J3_flat_cont"][1]),
        "SchwFlatSamples": str(flat["samples"]),
        "SchwSafeFlatDip": _num(flat_safe["dipole_cv_flat_cont"][0]),
        "SchwSafeFlatDipStd": _num(flat_safe["dipole_cv_flat_cont"][1]),
        "SchwSafeFlatMw": str(flat_safe["M_w"]),
        "SchwSafeNPoints": str(t2af["safe"]["n_points"]),
        "SchwStrongNPoints": str(t2af["strong"]["n_points"]),
        "SchwSafeRzero": ", ".join(_num(x) for x in t2af["safe"]["r0_values"]),
        "SchwStrongRzero": ", ".join(_num(x) for x in t2af["strong"]["r0_values"]),
        "DiamondChecks": str(diamond_checks),
        "DiamondViolations": str(diamond_violations),
        "DiamondRatioDeficit": _num(1.0 - diamond_max_ratio),
        "AblChainMink": _num(ablation["clock_summary"]["tau_chain"]["mink_dipole_cv"][0]),
        "AblVolMink": _num(ablation["clock_summary"]["tau_vol"]["mink_dipole_cv"][0]),
        "AblChainSnr": _num(ablation["clock_summary"]["tau_chain"]["snr_ppwave_vs_mink"]),
        "AblVolSnr": _num(ablation["clock_summary"]["tau_vol"]["snr_ppwave_vs_mink"]),
        "AblChainAcc": _pct(ablation["clock_summary"]["tau_chain"]["ppwave_vs_kasnerD_J3_accuracy"]),
        "AblVolAcc": _pct(ablation["clock_summary"]["tau_vol"]["ppwave_vs_kasnerD_J3_accuracy"]),
        "AblChainD": _num(ablation["clock_summary"]["tau_chain"]["ppwave_vs_kasnerD_J3_cohen_d"]),
        "AblVolD": _num(ablation["clock_summary"]["tau_vol"]["ppwave_vs_kasnerD_J3_cohen_d"]),
        "AblNoneSnr": _num(ablation["basis_summary"]["none"]["snr_ppwave_vs_mink"]),
        "AblOneSnr": _num(ablation["basis_summary"]["[1]"]["snr_ppwave_vs_mink"]),
        "AblTauSnr": _num(ablation["basis_summary"]["[1,tau_vol]"]["snr_ppwave_vs_mink"]),
        "AblURadSnr": _num(ablation["basis_summary"]["[1,tau_vol,u_rad]"]["snr_ppwave_vs_mink"]),
        "AblFullSnr": _num(ablation["basis_summary"]["parity_full"]["snr_ppwave_vs_mink"]),
        "AblTauVfour": _pct(ablation["basis_summary"]["[1,tau_vol]"]["kasnerD_v4_gt_v3_rate"]),
        "AblURadvfour": _pct(ablation["basis_summary"]["[1,tau_vol,u_rad]"]["kasnerD_v4_gt_v3_rate"]),
        "AblFullVfour": _pct(ablation["basis_summary"]["parity_full"]["kasnerD_v4_gt_v3_rate"]),
        "AblURadMink": _num(ablation["basis_summary"]["[1,tau_vol,u_rad]"]["mink_dipole_cv"][0]),
        "AblFullMink": _num(ablation["basis_summary"]["parity_full"]["mink_dipole_cv"][0]),
        "BombelliC": _num(bombelli["fit_c"]),
        "BombelliAlpha": _num(bombelli["fit_alpha"]),
        "BombelliRtwo": _num(bombelli["fit_r2"]),
        "BombelliAlphaLow": _num(bombelli["fit"]["p_ci95"][0]),
        "BombelliAlphaHigh": _num(bombelli["fit"]["p_ci95"][1]),
        "BombelliSingleN": _num(bombelli["single_diamond_N_req"]),
        "BombelliK": str(bombelli["representative_ensemble_K"]),
        "BombelliEnsemblePer": _num(bombelli["ensemble_N_per_diamond"]),
        "BombelliEnsembleTotal": _num(bombelli["ensemble_total_elements"]),
        "BombelliBenchmark": _num(bombelli["bombelli_thickness_benchmark"]),
        "IthreeKasN": _num(i3["exp12_kasner"]["ppWave_C"]["estimate"]),
        "IthreeKasNlow": _num(i3["exp12_kasner"]["ppWave_C"]["ci95"][0]),
        "IthreeKasNhigh": _num(i3["exp12_kasner"]["ppWave_C"]["ci95"][1]),
        "IthreeKasUfour": _num(i3["exp12_kasner"]["KasnerI_u4"]["estimate"]),
        "IthreeKasUfourlow": _num(i3["exp12_kasner"]["KasnerI_u4"]["ci95"][0]),
        "IthreeKasUfourhigh": _num(i3["exp12_kasner"]["KasnerI_u4"]["ci95"][1]),
        "IthreeKasUtwo": _num(i3["exp12_kasner"]["KasnerI_u2"]["estimate"]),
        "IthreeKasUtwolow": _num(i3["exp12_kasner"]["KasnerI_u2"]["ci95"][0]),
        "IthreeKasUtwohigh": _num(i3["exp12_kasner"]["KasnerI_u2"]["ci95"][1]),
        "IthreeKasUone": _num(i3["exp12_kasner"]["KasnerD_u1"]["estimate"]),
        "IthreeKasUonelow": _num(i3["exp12_kasner"]["KasnerD_u1"]["ci95"][0]),
        "IthreeKasUonehigh": _num(i3["exp12_kasner"]["KasnerD_u1"]["ci95"][1]),
        "IthreeSchwFour": _num(i3["exp12_schwarzschild"]["r4.00"]["estimate"]),
        "IthreeSchwFourlow": _num(i3["exp12_schwarzschild"]["r4.00"]["ci95"][0]),
        "IthreeSchwFourhigh": _num(i3["exp12_schwarzschild"]["r4.00"]["ci95"][1]),
        "IthreeSchwFiveFive": _num(i3["exp12_schwarzschild"]["r5.50"]["estimate"]),
        "IthreeSchwFiveFivelow": _num(i3["exp12_schwarzschild"]["r5.50"]["ci95"][0]),
        "IthreeSchwFiveFivehigh": _num(i3["exp12_schwarzschild"]["r5.50"]["ci95"][1]),
        "IthreeSchwNegCount": str(sum(
            item["ci95"][1] < 0.0 for item in i3["exp12_schwarzschild"].values()
        )),
        "IthreeWideNegCount": str(sum(
            item["ci95"][1] < 0.0 for item in i3["exp12b_schwarzschild"].values()
        )),
        "WideN": str(t2b["n"]),
        "WideSamples": str(t2b["samples"]),
        "WideTotal": str(t2b["samples"] * (len(t2b["r0_values"]) + 1)),
        "WideMinkDip": _num(t2b["flat_dipole_cv"]),
        "WideMinkITwo": _num(t2b["flat_I2"]),
        "WideDeltaWeylP": _num(t2b["fits"]["Delta_Weyl_power"]["p"]),
        "WideDeltaWeylPlow": _num(t2b["fits"]["Delta_Weyl_power"]["p_ci95"][0]),
        "WideDeltaWeylPhigh": _num(t2b["fits"]["Delta_Weyl_power"]["p_ci95"][1]),
        "WideDeltaWeylRtwo": _num(t2b["fits"]["Delta_Weyl_power"]["r2"]),
        "WideDeltaITwoP": _num(t2b["fits"]["Delta_I2_power"]["p"]),
        "WideDeltaITwoPlow": _num(t2b["fits"]["Delta_I2_power"]["p_ci95"][0]),
        "WideDeltaITwoPhigh": _num(t2b["fits"]["Delta_I2_power"]["p_ci95"][1]),
        "WideDeltaITwoRtwo": _num(t2b["fits"]["Delta_I2_power"]["r2"]),
        "WideVthreeStrong": _num(t2b["per_r0"]["r4.0"]["v3_dr"][0]),
        "WideVthreeWeak": _num(t2b["per_r0"]["r6.8"]["v3_dr"][0]),
        "WideVfourRate": _num(max(v["v4_gt_v3_rate"] for v in t2b["per_r0"].values())),
        "JthreeN": _num(a12["group_stats"]["ppWave_C"]["J3_debiased"]["estimate"]),
        "JthreeUfour": _num(a12["group_stats"]["KasnerI_u4"]["J3_debiased"]["estimate"]),
        "JthreeUtwo": _num(a12["group_stats"]["KasnerI_u2"]["J3_debiased"]["estimate"]),
        "JthreeUone": _num(a12["group_stats"]["KasnerD_u1"]["J3_debiased"]["estimate"]),
        "TheoryN": _num(a12["group_stats"]["ppWave_C"]["J3_theory"]),
        "TheoryUfour": _num(a12["group_stats"]["KasnerI_u4"]["J3_theory"]),
        "TheoryUtwo": _num(a12["group_stats"]["KasnerI_u2"]["J3_theory"]),
        "TheoryUone": _num(a12["group_stats"]["KasnerD_u1"]["J3_theory"]),
        "AccNIJthree": _pct(a12["pairwise_tests"]["TypeN_vs_TypeI"]["J3"]["accuracy"]),
        "AccNIskew": _pct(a12["pairwise_tests"]["TypeN_vs_TypeI"]["petrov_skew"]["accuracy"]),
        "AccIDJthree": _pct(a12["pairwise_tests"]["TypeI_vs_TypeD"]["J3"]["accuracy"]),
        "AccIDskew": _pct(a12["pairwise_tests"]["TypeI_vs_TypeD"]["petrov_skew"]["accuracy"]),
        "AccNDJthree": _pct(a12["pairwise_tests"]["TypeN_vs_TypeD"]["J3"]["accuracy"]),
        "AccNDskew": _pct(a12["pairwise_tests"]["TypeN_vs_TypeD"]["petrov_skew"]["accuracy"]),
        "DNIJthree": _num(a12["pairwise_tests"]["TypeN_vs_TypeI"]["J3"]["cohen_d"]),
        "DIDJthree": _num(a12["pairwise_tests"]["TypeI_vs_TypeD"]["J3"]["cohen_d"]),
        "DNDJthree": _num(a12["pairwise_tests"]["TypeN_vs_TypeD"]["J3"]["cohen_d"]),
        "FivePointP": _num(b12["fits"]["power"]["p"]),
        "FivePointPlow": _num(b12["fits"]["power"]["p_ci95"][0]),
        "FivePointPhigh": _num(b12["fits"]["power"]["p_ci95"][1]),
        "FivePointRtwo": _num(b12["fits"]["power"]["r2"]),
        "MinkAnovaPChain": _num(c12["mink_anova"]["chain_chi2"]["p_value"]),
        "MinkAnovaPDip": _num(c12["mink_anova"]["dipole_cv"]["p_value"]),
        "MinkAnovaPJthree": _num(c12["mink_anova"]["J3"]["p_value"]),
        "DopplerSlope": _num(c12["log_delta_vs_eta"]["slope"]),
        "DopplerRtwo": _num(c12["log_delta_vs_eta"]["r2"]),
        "ConfN": str(e12e["n"]),
        "ConfAlphaRtwo": _num(e12e["decoders"]["orthogonal_raw"]["alpha_r2"]),
        "ConfOmegaRtwo": _num(e12e["decoders"]["orthogonal_raw"]["omega_r2"]),
        "ConfOmegaWperpRtwo": _num(e12e["decoders"]["orthogonal_W_perp"]["omega_r2"]),
        "BlindPpEich": _pct(d12["blind_comparisons"]["ppWave_vs_KasnerD"]["Eichhorn4"]["accuracy"]),
        "BlindPpDmm": _pct(d12["blind_comparisons"]["ppWave_vs_KasnerD"]["dMM_SBD"]["accuracy"]),
        "BlindPpVseven": _pct(d12["blind_comparisons"]["ppWave_vs_KasnerD"]["V7_parity"]["accuracy"]),
        "BlindMinkEich": _pct(d12["blind_comparisons"]["Mink_vs_Schwarzschild"]["Eichhorn4"]["accuracy"]),
        "BlindMinkDmm": _pct(d12["blind_comparisons"]["Mink_vs_Schwarzschild"]["dMM_SBD"]["accuracy"]),
        "BlindMinkVseven": _pct(d12["blind_comparisons"]["Mink_vs_Schwarzschild"]["V7_parity"]["accuracy"]),
        "SchwAxisStwo": _num(e11["subexperiment_B"]["plane_projection_audit"]["v1_v2_s2_plane_energy"][0]),
        "SchwAxisRadial": _num(e11["subexperiment_B"]["plane_projection_audit"]["v1_v2_radial_gradient_energy"][0]),
        "SchwVthree": _num(b12["group_stats"]["r4.00"]["v3_dr"][0]),
        "SchwVfourRate": _num(b12["group_stats"]["r4.00"]["v4_over_v3_rate"]),
        "WaistLow": _num(d12["waist_frac_ablation"][0]["waist_frac"]),
        "WaistHigh": _num(d12["waist_frac_ablation"][-1]["waist_frac"]),
        "WaistSePpLow": _num(d12["waist_frac_ablation"][0]["SNR_pp_vs_Mink"]),
        "WaistSePpHigh": _num(d12["waist_frac_ablation"][-1]["SNR_pp_vs_Mink"]),
        "WaistSeSchLow": _num(d12["waist_frac_ablation"][0]["SNR_Schw_vs_Mink"]),
        "WaistSeSchHigh": _num(d12["waist_frac_ablation"][-1]["SNR_Schw_vs_Mink"]),
        "WaistVfourRate": _pct(max(
            row["Nariai_v4_gt_v3_rate"] for row in d12["waist_frac_ablation"]
        )),
        "ExpTwelvebElapsed": _num(e12b["elapsed_sec"]),
        "ExpTwelvebPeak": _num(e12b["peak_gpu_memory_gb"]),
    }

    conv_rows = []
    for row in t1x["existing_convergence"]:
        dip = _num(row["dipole_cv_mean"])
        if "dipole_cv_std" in row:
            dip += "\\pm" + _num(row["dipole_cv_std"])
        if row["n"] == 8000:
            origin = "Exp 10"
        elif row["n"] == 10000:
            origin = "Exp 12"
        elif row["n"] == 15000:
            origin = "Exp 11"
        else:
            origin = "Finalized JSON"
        conv_rows.append(
            f"{row['n']} & {row['samples']} & $" + dip + "$ & -- & " +
            origin + " \\tabularnewline%"
        )
    conv_rows.extend([
        f"{t1x['n']} & {t1x['samples']} & {_stat(t1x['dipole_cv'])} & "
        f"{_stat(t1x['J3'])} & Exp 12b \\tabularnewline%",
        f"continuum & {len(nar['records'])} & {_stat(nar['dipole_cv_cont'])} & "
        f"{_stat(nar['J3_cont'])} & Exp 12b \\tabularnewline%",
    ])
    macros.update(dict([_table_macro("TableConvergenceRows", conv_rows)]))

    cont_rows = []
    for p in t1["points"]:
        cont_rows.append(
            f"{p['kind']} & {_num(p['omega'])} & {_num(p['eta0'])} & "
            f"{_stat(p['dipole_cv_cont'])} & {_math(p['cv_geom'])} & "
            f"{_stat(p['eta_jac_cont'])} & {_stat(p['petrov_skew_cont'])} & "
            f"{_stat(p['J3_cont'])} \\tabularnewline%"
        )
    macros.update(dict([_table_macro("TableContinuumRows", cont_rows)]))

    schw_rows = []
    for group_name in ("safe", "strong"):
        group = t2a[group_name]
        for i, r0 in enumerate(group["r0_values"]):
            p = group["points"][i]
            schw_rows.append(
                f"{group_name} & {_num(group['tau_half'])} & {_num(r0)} & "
                f"{_math(p['cv_geom'])} & {_stat(p['dipole_cv_cont'])} & "
                f"{_math(p['Delta_cont'])} & {_math(p['Delta_I2_cont'])} & "
                f"{_math(p['snr_vs_flat'])} & "
                f"{'yes' if p['effective_snr_gate'] else 'no'} & "
                f"{_stat(p['eta_jac_cont'])} & {_stat(p['petrov_skew_cont'])} & "
                f"{_stat(p['J3_cont'])} \\tabularnewline%"
            )
    macros.update(dict([_table_macro("TableSchwContRows", schw_rows)]))

    ablation_clock_rows = []
    for key, label in (
        ("tau_chain", "$\\tau^{\\mathrm{chain}}$"),
        ("tau_vol", "$\\tau^{\\mathrm{vol}}$"),
    ):
        item = ablation["clock_summary"][key]
        ablation_clock_rows.append(
            f"{label} & {_stat(item['mink_dipole_cv'])} & "
            f"{_stat(item['ppwave_dipole_cv'])} & "
            f"{_math(item['snr_ppwave_vs_mink'])} & "
            f"{_pct(item['ppwave_vs_kasnerD_J3_accuracy'])} & "
            f"{_math(item['ppwave_vs_kasnerD_J3_cohen_d'])} \\tabularnewline%"
        )
    macros.update(dict([_table_macro("TableAblationClockRows", ablation_clock_rows)]))

    ablation_basis_rows = []
    for key, label in (
        ("none", "none"),
        ("[1]", "$[1]$"),
        ("[1,tau_vol]", "$[1,\\tau^{\\mathrm{vol}}]$"),
        ("[1,tau_vol,u_rad]", "$[1,\\tau^{\\mathrm{vol}},u_{\\mathrm{rad}}]$"),
        ("parity_full", "full"),
    ):
        item = ablation["basis_summary"][key]
        ablation_basis_rows.append(
            f"{label} & {_stat(item['mink_dipole_cv'])} & "
            f"{_stat(item['ppwave_dipole_cv'])} & "
            f"{_math(item['snr_ppwave_vs_mink'])} & "
            f"{_pct(item['kasnerD_v4_gt_v3_rate'])} \\tabularnewline%"
        )
    macros.update(dict([_table_macro("TableAblationBasisRows", ablation_basis_rows)]))

    finite_rows = []
    for r0 in t2b["r0_values"]:
        x = t2b["per_r0"][f"r{r0:.1f}"]
        finite_rows.append(
            f"{_num(r0)} & {_stat(x['dipole_cv'])} & {_math(x['Delta_Weyl'])} & "
            f"{_math(x['Delta_I2'])} & {_ci(x['J3_debiased'])} & "
            f"{_stat(x['v3_dr'])} & {_pct(x['v4_gt_v3_rate'])} \\tabularnewline%"
        )
    macros.update(dict([_table_macro("TableWideFiniteRows", finite_rows)]))

    petrov_rows = []
    for key, label in (
        ("ppWave_C", "N"), ("KasnerI_u4", "I ($u=4$)"),
        ("KasnerI_u2", "I ($u=2$)"), ("KasnerD_u1", "D ($u=1$)"),
    ):
        g = a12["group_stats"][key]
        petrov_rows.append(
            f"{label} & {_num(g['J3_debiased']['estimate'])} & "
            f"{_ci(g['J3_debiased'])} & {_math(g['J3_theory'])} \\tabularnewline%"
        )
    macros.update(dict([_table_macro("TablePetrovRows", petrov_rows)]))

    base_rows = []
    for name in ("Mink", "dS4", "ppWave", "KasnerD", "Nariai", "Schwarzschild"):
        x = d12["baseline_stats"][name]
        base_rows.append(
            f"{name} & {_stat(x['d_mm'])} & {_stat(x['interval_sbdg_0.05'])} & "
            f"{_stat(x['chain_chi2'])} & {_stat(x['v7_050_dipole_cv'])} & "
            f"{_stat(x['v7_050_J3'])} & {_stat(x['v7_050_petrov_skew'])} \\tabularnewline%"
        )
    macros.update(dict([_table_macro("TableBaselineRows", base_rows)]))
    return macros


def _render_macros(macros: Dict[str, str]) -> str:
    lines = [
        "% Auto-generated from results/**/summary.json.",
        "% Refresh with: python -u scripts/verify_paper_numbers.py --refresh",
        "% Do not edit numeric values by hand.",
        "",
    ]
    for name, value in macros.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    return "\n".join(lines) + "\n"


def _parse_macro_file(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    cursor = 0
    marker = "\\newcommand{\\"
    while True:
        start = text.find(marker, cursor)
        if start < 0:
            break
        name_start = start + len(marker)
        name_end = text.find("}", name_start)
        body_open = name_end + 1
        if name_end < 0 or body_open >= len(text) or text[body_open] != "{":
            raise AssertionError("Malformed newcommand in verified_values.tex")
        depth = 0
        body_end = body_open
        while body_end < len(text):
            char = text[body_end]
            if char == "{" and (body_end == 0 or text[body_end - 1] != "\\"):
                depth += 1
            elif char == "}" and (body_end == 0 or text[body_end - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    break
            body_end += 1
        out[text[name_start:name_end]] = text[body_open + 1:body_end]
        cursor = body_end + 1
    return out


def _strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        cut = len(line)
        for index, char in enumerate(line):
            if char != "%":
                continue
            backslashes = 0
            cursor = index - 1
            while cursor >= 0 and line[cursor] == "\\":
                backslashes += 1
                cursor -= 1
            if backslashes % 2 == 0:
                cut = index
                break
        out.append(line[:cut])
    return "\n".join(out)


def _brace_balance(text: str) -> int:
    balance = 0
    for index, char in enumerate(text):
        if char not in "{}":
            continue
        backslashes = 0
        cursor = index - 1
        while cursor >= 0 and text[cursor] == "\\":
            backslashes += 1
            cursor -= 1
        if backslashes % 2:
            continue
        balance += 1 if char == "{" else -1
        if balance < 0:
            return balance
    return balance


def _environment_balance(text: str) -> Tuple[bool, str]:
    clean = _strip_comments(text)
    stack: List[str] = []
    for match in re.finditer(r"\\(begin|end)\{([^{}]+)\}", clean):
        kind, name = match.group(1), match.group(2)
        if kind == "begin":
            stack.append(name)
        elif not stack or stack.pop() != name:
            return False, f"mismatched end{{{name}}}"
    return (not stack), ("balanced" if not stack else f"unclosed {stack[-1]}")


def _audit_structure(tex: str) -> List[Tuple[str, bool, str]]:
    clean = _strip_comments(tex)
    balance = _brace_balance(clean)
    env_ok, env_detail = _environment_balance(tex)
    placeholders = [token for token in ("TODO", "TBD", "FIXME", "??", "TOKEN") if token in tex]
    left_count = len(re.findall(r"\\left\b", clean))
    right_count = len(re.findall(r"\\right\b", clean))
    return [
        ("Braces", balance == 0, f"balance={balance}"),
        ("LaTeX environments", env_ok, env_detail),
        ("Placeholders", not placeholders,
         "none" if not placeholders else ", ".join(placeholders)),
        ("left/right pairing", left_count == right_count,
         f"left={left_count}, right={right_count}"),
    ]


def _audit_citations(tex: str, bib: str) -> List[Tuple[str, bool, str]]:
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
    cited: set[str] = set()
    for group in re.findall(r"\\cite[a-z]*\{([^}]*)\}", tex):
        cited.update(key.strip() for key in group.split(",") if key.strip())
    missing = sorted(cited - bib_keys)
    unused = sorted(bib_keys - cited)
    return [
        ("Citation keys", not missing,
         "all cited keys defined" if not missing else f"missing={missing}"),
        ("Bibliography coverage", not unused,
         "all entries cited" if not unused else f"unused={unused}"),
    ]


def _audit_figures(tex: str) -> List[Tuple[str, bool, str]]:
    paths = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    missing = [path for path in paths if not (PAPER / path).is_file()]
    return [("Figure files", bool(paths) and not missing,
             f"{len(paths)} paths, all present" if paths and not missing else f"missing={missing}")]


def _audit_cross_references(tex: str) -> List[Tuple[str, bool, str]]:
    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    refs = set(
        re.findall(r"\\(?:ref|eqref|autoref)\{([^}]+)\}", tex)
    )
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    missing = sorted(refs - set(labels))
    return [
        ("Label definitions", not duplicates,
         f"{len(labels)} labels, no duplicates" if not duplicates else f"duplicates={duplicates}"),
        ("Cross references", not missing,
         f"{len(refs)} references resolved" if not missing else f"missing={missing}"),
    ]


def _audit_ascii() -> List[Tuple[str, bool, str]]:
    bad = {}
    for path in (MAIN, MACROS, BIB):
        data = path.read_bytes()
        count = sum(byte > 127 for byte in data)
        if count:
            bad[str(path.relative_to(ROOT))] = count
    return [(
        "Pure ASCII sources",
        not bad,
        "0 non-ASCII bytes in main.tex/verified_values.tex/references.bib"
        if not bad else f"non_ascii={bad}",
    )]


_STANDARD_UPPERCASE_MACROS = frozenset({
    "Big", "Bigg", "Biggl", "Biggr", "Bigl", "Bigr", "Bigm",
    "Delta", "Gamma", "Lambda", "LaTeX", "Leftarrow", "Leftrightarrow",
    "Longrightarrow", "Longleftarrow", "Longleftrightarrow", "Omega", "Phi",
    "Pi", "Psi", "Rightarrow", "Sigma", "TeX", "Theta", "Upsilon", "Xi",
})


def _audit_uppercase_macros(
    tex: str, defined: Dict[str, str],
) -> List[Tuple[str, bool, str]]:
    clean = _strip_comments(tex)
    referenced = set(re.findall(r"(?<!\\)\\([A-Z][A-Za-z0-9]*)", clean))
    custom = referenced - _STANDARD_UPPERCASE_MACROS
    missing = sorted(custom - set(defined))
    return [(
        "Uppercase custom macro definitions",
        not missing,
        f"{len(custom)} uppercase custom macros resolved"
        if not missing else f"undefined={missing}",
    )]


def _count_columns(row: str) -> int:
    return len(re.findall(r"(?<!\\)&", row)) + 1


def _audit_wide_tables(tex: str) -> List[Tuple[str, bool, str]]:
    failures = []
    checked = 0
    for match in re.finditer(
        r"\\begin\{(table\*?)\}(.*?)\\end\{\1\}", tex, re.DOTALL
    ):
        env, body = match.group(1), match.group(2)
        if "\\begin{tabular}" not in body:
            continue
        top = body.split("\\toprule", 1)
        if len(top) < 2:
            continue
        header = top[1].split("\\midrule", 1)[0]
        columns = max(_count_columns(line) for line in header.splitlines() if "&" in line)
        if columns < 6:
            continue
        checked += 1
        compact = re.search(r"\\setlength\{\\tabcolsep\}\{([0-9.]+)pt\}", body)
        colsep_ok = bool(compact and float(compact.group(1)) <= 3.5)
        size_ok = any(token in body for token in (
            "\\footnotesize", "\\scriptsize", "\\resizebox"
        ))
        if env != "table*" or not colsep_ok or not size_ok:
            failures.append(
                f"cols={columns}, env={env}, colsep={compact.group(1) if compact else None}, "
                f"size={size_ok}"
            )
    return [(
        "Wide-table overflow guard",
        not failures,
        f"{checked} wide tables compliant" if not failures
        else "; ".join(failures),
    )]


def _audit_bibtex_quality(bib: str) -> List[Tuple[str, bool, str]]:
    entries = re.findall(r"@\w+\{([^,]+),(.*?)(?=\n@|\Z)", bib, re.DOTALL)
    failures = []
    for key, body in entries:
        fields = dict(re.findall(
            r"([A-Za-z]+)\s*=\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",
            body, re.DOTALL,
        ))
        required = {"author", "title", "year"}
        missing = sorted(required - set(fields))
        locator = any(name in fields for name in ("journal", "eprint", "doi", "howpublished"))
        if missing or not locator:
            failures.append(f"{key}: missing={missing}, locator={locator}")
        if "number" in fields and "volume" not in fields:
            failures.append(f"{key}: number without volume")
        for name, value in fields.items():
            if name in ("doi", "eprint"):
                continue
            if re.search(r"(?<!\\)[%_&]", value):
                failures.append(f"{key}.{name}: unescaped special character")
    return [(
        "BibTeX field and escape audit",
        not failures,
        f"{len(entries)} entries compliant" if not failures else "; ".join(failures),
    )]


def _audit_forbidden_paths() -> List[Tuple[str, bool, str]]:
    files = {
        MAIN, MACROS, BIB, README_MD, CITATION_CFF, ZENODO_JSON,
        *PAPER.glob("*.tex"), *PAPER.glob("*.md"),
        *PAPER.glob("**/*.tex"), *PAPER.glob("**/*.md"),
        *REPORT_DIR.glob("*.md"),
    }
    files = sorted(path for path in files if path.is_file())
    path_tokens = ("D:\\", "C:\\Users", "Lucifer", "/Users/", "/home/")
    unrelated_names = re.compile(
        r"\b(OpenAI|ChatGPT|Anthropic|Claude|Microsoft|Google|Meta|Amazon|Apple)\b",
        re.IGNORECASE,
    )
    hits: List[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for token in path_tokens:
            if token in text:
                hits.append(f"{path.relative_to(ROOT)}:{token}")
        for match in unrelated_names.finditer(text):
            hits.append(f"{path.relative_to(ROOT)}:{match.group(0)}")
    return [(
        "Hard-coded path scan",
        not hits,
        f"0 local-path/unrelated-name leaks across {len(files)} files"
        if not hits else f"hits={hits}",
    )]


def _audit_metadata_compliance(tex: str) -> List[Tuple[str, bool, str]]:
    orcid = "0009-0001-6645-8829"
    cff = CITATION_CFF.read_text(encoding="utf-8")
    zenodo = ZENODO_JSON.read_text(encoding="utf-8")
    readme = README_MD.read_text(encoding="utf-8")
    orcid_ok = all(orcid in text for text in (tex, cff, zenodo, readme))
    attribution_ok = (
        "Chenxu Liang" in tex
        and "Independent Researcher" in tex
        and "family-names: Liang" in cff
        and "given-names: Chenxu" in cff
        and '"name": "Liang, Chenxu"' in zenodo
        and "Independent Researcher" in zenodo
    )
    license_ok = "license: MIT" in cff and '"license": "mit"' in zenodo
    return [(
        "ORCID, attribution, and license metadata",
        orcid_ok and attribution_ok and license_ok,
        f"orcid={orcid_ok}, attribution={attribution_ok}, license={license_ok}",
    )]


def _audit_2026_references(bib: str) -> List[Tuple[str, bool, str]]:
    required = (
        "2611.09056", "10.48550/arXiv.2611.09056",
        "10.5281/zenodo.19364212",
        "2610.36695", "10.48550/arXiv.2610.36695",
        "2605.27514", "10.48550/arXiv.2605.27514",
        "2610.26221", "10.48550/arXiv.2610.26221",
        "Ibrahim, Nauman and Bombelli, Luca",
        "Alfyorov, David and Shnyukov, Igor",
        "Madsen, Nathan",
        "Eichhorn, Astrid and Mack, Harald and Le, Kim-Hang T. and Wagner, Fabian",
        "Kastrati, Arsim",
    )
    missing = [token for token in required if token not in bib]
    return [(
        "2026 neighbor-reference identifiers and authors",
        not missing,
        "five entries verified" if not missing else f"missing={missing}",
    )]


def _write_report(checks: List[Tuple[str, bool, str]], macros: Dict[str, str],
                  main_hash: str, macro_hash: str, compiler: str | None) -> None:
    lines = [
        "# Paper 数值与静态语法核验报告",
        "",
        f"- 手稿：paper/main.tex（SHA-256 {main_hash}）",
        f"- 数值宏文件：paper/verified_values.tex（SHA-256 {macro_hash}）",
        f"- 核验宏数量：{len(macros)}",
        f"- TeX 编译器：{compiler if compiler else '本机未安装'}",
        "",
        "## 核验闸门",
        "",
        "| 核验项 | 结果 | 证据 |",
        "|---|---|---|",
    ]
    for name, passed, detail in checks:
        escaped_detail = detail.replace("|", "\\\\|")
        lines.append(f"| {name} | {'通过' if passed else '失败'} | {escaped_detail} |")
    lines.extend([
        "",
        "## 核心数值来源",
        "",
        "| 宏 | finalized JSON 派生值 |",
        "|---|---|",
    ])
    for name, value in macros.items():
        if not name.startswith("Table"):
            lines.append(f"| \\{name} | {value} |")
    lines.extend([
        "",
        "## 结构与编译说明",
        "",
        "- 所有标量宏及数据表的完整行宏均由 scripts/verify_paper_numbers.py "
        "重新读取 results/**/summary.json 后逐字比对。",
        "- 脚本同时检查花括号、left/right、LaTeX 环境配对、占位符、图文件路径、"
        "references.bib 引用键完整性与所有文献条目覆盖。",
    ])
    if compiler:
        lines.append(f"- 检测到编译器 {compiler}；本报告不替代实际编译日志。")
    else:
        lines.append("- 本机没有 pdflatex/xelatex/latexmk/bibtex/tectonic，因此无法产出 "
                     "paper/main.pdf；已按任务预案改做静态语法与引用审计，并生成 arXiv 源包。")
    lines.append("")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true",
                        help="Regenerate paper/verified_values.tex from finalized summaries")
    args = parser.parse_args()
    data = _load_summaries()
    expected = _build_macros(data)
    rendered = _render_macros(expected)
    if args.refresh:
        for path in (MAIN, BIB):
            source = path.read_text(encoding="utf-8")
            normalized = _normalize_latex_ascii(source, path)
            if normalized != source:
                path.write_text(normalized, encoding="ascii")
        MACROS.write_text(_normalize_latex_ascii(rendered, MACROS), encoding="ascii")
    if not MACROS.is_file():
        raise FileNotFoundError(MACROS)
    actual = _parse_macro_file(MACROS.read_text(encoding="utf-8"))
    missing = sorted(set(expected) - set(actual))
    mismatched = sorted(name for name in expected if actual.get(name) != expected[name])
    if missing or mismatched:
        raise AssertionError(f"Macro mismatch: missing={missing}, mismatched={mismatched}")

    tex = MAIN.read_text(encoding="utf-8")
    bib = BIB.read_text(encoding="utf-8")
    unused_macros = sorted(name for name in expected if f"\\{name}" not in tex)
    checks: List[Tuple[str, bool, str]] = [
        ("Summary JSON finite scan", True, "0 NaN/Inf in exp10/11/12/12b"),
        ("Numeric macro refresh", True, f"{len(expected)} macros match finalized JSON"),
        ("Macro usage", not unused_macros,
         "all generated macros used" if not unused_macros else f"unused={unused_macros}"),
    ]
    checks.extend(_audit_structure(tex))
    checks.extend(_audit_citations(tex, bib))
    checks.extend(_audit_figures(tex))
    checks.extend(_audit_cross_references(tex))
    checks.extend(_audit_uppercase_macros(tex, actual))
    checks.extend(_audit_ascii())
    checks.extend(_audit_wide_tables(tex))
    checks.extend(_audit_bibtex_quality(bib))
    checks.extend(_audit_forbidden_paths())
    checks.extend(_audit_metadata_compliance(tex))
    checks.extend(_audit_2026_references(bib))
    failures = [name for name, ok, _ in checks if not ok]
    if failures:
        raise AssertionError(f"Paper verification failed: {failures}")
    compiler = next((name for name in
                     ("pdflatex", "xelatex", "lualatex", "tectonic")
                     if shutil.which(name)), None)
    main_hash = hashlib.sha256(tex.encode("utf-8")).hexdigest()[:16]
    macro_hash = hashlib.sha256(MACROS.read_bytes()).hexdigest()[:16]
    _write_report(checks, expected, main_hash, macro_hash, compiler)
    print(f"PASS: {len(expected)} macros, {len(checks)} checks")
    print(f"report: {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
