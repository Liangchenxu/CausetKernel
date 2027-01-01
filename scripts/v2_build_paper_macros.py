"""Generate paper/v2_verified_values.tex directly from finalized v2 JSON files.

Every numeric macro in the v2.0 manuscript is produced programmatically from
finalized JSON summaries (4 significant digits, pure ASCII) so no number is
ever transcribed by hand.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHW_16 = ROOT / "v2_outputs" / "schwarzschild_continuum" / "summary.json"
OPTICAL = ROOT / "v2_outputs" / "mixed_curvature_prod" / "optical_check.json"
MIXED_STD = ROOT / "v2_outputs" / "mixed_curvature_prod" / "summary.json"
MIXED_HIGH = ROOT / "v2_outputs" / "colab_a100" / "mixed_curvature_high" / "summary.json"
WEAK_V2 = ROOT / "v2_outputs" / "weak_wave_v2" / "summary.json"
WEAK_DET24 = ROOT / "v2_outputs" / "weak_wave_detect" / "detect_summary.json"
WEAK_A100_12K = ROOT / "v2_outputs" / "colab_a100" / "weak_wave_a100" / "summary.json"
WEAK_A100_30K = ROOT / "v2_outputs" / "colab_a100" / "weak_wave_a100_sprint30k" / "summary.json"
APEX_JSON = ROOT / "v2_outputs" / "colab_a100" / "apex_a100" / "summary.json"
THEORY_JSON = ROOT / "v2_outputs" / "continuum_theory" / "summary.json"
REF_CHECKS_JSON = ROOT / "v2_outputs" / "continuum_theory" / "referee_proofing_checks.json"
OUT_TEX = ROOT / "paper" / "v2_verified_values.tex"


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _tex_num(value: float, digits: int = 4) -> str:
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"Non-finite value: {value}")
    if x == 0.0:
        return "0"
    if abs(x) < 1.0e-3 or abs(x) >= 1.0e4:
        m, e = f"{x:.{digits - 1}e}".split("e")
        return f"{m}\\times 10^{{{int(e)}}}"
    return f"{x:.{digits}g}"


def _pct(value: float, digits: int = 4) -> str:
    return f"{float(value) * 100.0:.{digits}g}\\%"


def _bootstrap_free_cq(ckpt_dir: Path, seed: int = 42, n_boot: int = 4000) -> Tuple[float, float, float]:
    rn_ids = ["Schw_ref", "RN_Q0.5", "RN_Q0.8", "RN_Q0.95"]
    r0 = 3.2
    qs = np.array([0.0, 0.5, 0.8, 0.95], dtype=np.float64)
    obs_mat = np.array([
        [
            json.loads((ckpt_dir / f"{cid}_seed{s:02d}.json").read_text(encoding="utf-8"))["record"]["features"]["dipole_cv"]
            for s in range(8)
        ]
        for cid in rn_ids
    ], dtype=np.float64)
    flat_arr = np.array([
        json.loads((ckpt_dir / f"Mink_seed{s:02d}.json").read_text(encoding="utf-8"))["record"]["features"]["dipole_cv"]
        for s in range(8)
    ], dtype=np.float64)
    grid = np.linspace(0.0, 2.5, 2501)
    X = (1.0 / (r0 ** 3)) - grid[:, None] * ((qs ** 2) / (r0 ** 4))[None, :]
    xx = np.sum(X * X, axis=1)

    def best_cq(y: np.ndarray) -> float:
        betas = (X @ y) / xx
        sse = np.sum((y[None, :] - betas[:, None] * X) ** 2, axis=1)
        return float(grid[int(np.argmin(sse))])

    y_pt = np.sqrt(np.maximum(0.0, obs_mat.mean(axis=1) ** 2 - flat_arr.mean() ** 2))
    cq_pt = best_cq(y_pt)
    rng = np.random.default_rng(seed)
    cqs = []
    for _ in range(n_boot):
        f_m = flat_arr[rng.integers(0, flat_arr.size, size=flat_arr.size)].mean()
        y_b = np.empty(4, dtype=np.float64)
        for k in range(4):
            o_m = obs_mat[k, rng.integers(0, obs_mat.shape[1], size=obs_mat.shape[1])].mean()
            y_b[k] = math.sqrt(max(0.0, o_m * o_m - f_m * f_m))
        cqs.append(best_cq(y_b))
    lo, hi = np.percentile(cqs, [2.5, 97.5])
    return cq_pt, float(lo), float(hi)


def main() -> None:
    schw = _load(SCHW_16)
    opt = _load(OPTICAL)
    std = _load(MIXED_STD)
    high = _load(MIXED_HIGH)
    weak = _load(WEAK_V2)
    det24 = _load(WEAK_DET24)
    a12 = _load(WEAK_A100_12K)
    a30 = _load(WEAK_A100_30K)
    apex = _load(APEX_JSON)
    theory = _load(THEORY_JSON)

    a1 = apex["A1_polarization_so2"]
    a2 = apex["A2_proportional_scaling"]
    a3 = apex["A3_omega050_5sigma"]
    a4 = apex["A4_h0_001_n120k"]
    th_r32 = theory["rn_cq_continuum_limit"]["r0=3.2"]["even_poly_fit"]
    th_r40 = theory["rn_cq_continuum_limit"]["r0=4.0"]["even_poly_fit"]
    th_wf = theory["rn_cq_weak_field_r0_limit"]
    th_r64 = next(r for r in th_wf["rows"] if abs(r["r0"] - 64.0) < 1e-6)
    th_pet = theory["rn_petrov_offline_20k_4k"]
    th_pet95 = next(r for r in th_pet["rows"] if r["id"] == "RN_Q0.95")
    ref_chk = _load(REF_CHECKS_JSON)
    kw_j3 = ref_chk["point2_a1_a4"]["A1_kruskal_wallis"]["J3"]
    kw_dip = ref_chk["point2_a1_a4"]["A1_kruskal_wallis"]["dipole_cv"]
    a4_sd = ref_chk["point2_a1_a4"]["A4_single_diamond"]
    qmc_rows = {r["f_w"]: r for r in ref_chk["point3_qmc_fw"]["rows"]}

    ci_by_m = {r["method"]: r for r in schw["ci_comparison"]}
    std_cq, std_lo, std_hi = _bootstrap_free_cq(MIXED_STD.parent / "checkpoints")
    high_cq, high_lo, high_hi = _bootstrap_free_cq(MIXED_HIGH.parent / "checkpoints")

    hb = weak["honest_budgets"]
    qv = weak["quadrature_prediction"]
    d24 = det24["result"]
    s60 = next(d for d in a30["detections"] if d["tag"] == "sprint30k_omega0.50_n60k")
    s120 = next(d for d in a30["detections"] if d["tag"] == "sprint30k_h0_0.01_n120k")
    s40_12k = next(r for r in a12["scaling"] if int(r["n_bg"]) == 40000)
    s200_12k = next(r for r in a12["scaling"] if int(r["n_bg"]) == 200000)
    ov40 = a12["mw_overlap_n40k"]

    std_fits = std["rn_analysis"]["v7_theory_scalings"]["fits"]
    high_fits = high["rn_analysis"]["v7_theory_scalings"]["fits"]

    macros: List[Tuple[str, str]] = [
        # 16-seed Schwarzschild
        ("VtwoSchwSeeds", str(int(schw["completed_seeds"]))),
        ("VtwoSchwRawP", _tex_num(ci_by_m["raw"]["v2_p"])),
        ("VtwoSchwRawLow", _tex_num(ci_by_m["raw"]["v2_ci95"][0])),
        ("VtwoSchwRawHigh", _tex_num(ci_by_m["raw"]["v2_ci95"][1])),
        ("VtwoSchwRawRatio", _tex_num(ci_by_m["raw"]["width_ratio_v2_over_v1"])),
        ("VtwoSchwAmpP", _tex_num(ci_by_m["delta_amp"]["v2_p"])),
        ("VtwoSchwAmpLow", _tex_num(ci_by_m["delta_amp"]["v2_ci95"][0])),
        ("VtwoSchwAmpHigh", _tex_num(ci_by_m["delta_amp"]["v2_ci95"][1])),
        ("VtwoSchwAmpRatio", _tex_num(ci_by_m["delta_amp"]["width_ratio_v2_over_v1"])),
        ("VtwoSchwITwoP", _tex_num(ci_by_m["delta_I2"]["v2_p"])),
        ("VtwoSchwITwoLow", _tex_num(ci_by_m["delta_I2"]["v2_ci95"][0])),
        ("VtwoSchwITwoHigh", _tex_num(ci_by_m["delta_I2"]["v2_ci95"][1])),
        ("VtwoSchwITwoRatio", _tex_num(ci_by_m["delta_I2"]["width_ratio_v2_over_v1"])),
        # Non-vacuum deterministic optical
        ("VtwoSdsDriftSmall", _pct(opt["sds_drift"]["r0=4.0"]["max_abs_relative_drift"], 3)),
        ("VtwoSdsDriftLarge", _pct(opt["sds_drift"]["r0=3.2"]["max_abs_relative_drift"], 3)),
        ("VtwoRnOptCq", _tex_num(opt["rn_effective_cQ"]["best"]["cQ"])),
        ("VtwoRnOptRtwo", _tex_num(opt["rn_effective_cQ"]["best"]["r2"])),
        ("VtwoRnOptWeylRtwo", _tex_num(opt["rn_effective_cQ"]["cQ_1"]["r2"])),
        ("VtwoRnOptRiemRtwo", _tex_num(opt["rn_effective_cQ"]["cQ_4_over_3"]["r2"])),
        ("VtwoNonvacBinetSds", _tex_num(std["audits"]["binet_sds"]["max_relative_error"])),
        ("VtwoNonvacBinetRn", _tex_num(std["audits"]["binet_rn"]["max_relative_error"])),
        # Non-vacuum 8-seed Standard (10k/2k) & Tier High (20k/4k)
        ("VtwoSdsStdSpread", _pct(std["sds_analysis"]["delta_relative_spread"])),
        ("VtwoSdsHighSpread", _pct(high["sds_analysis"]["delta_relative_spread"])),
        ("VtwoRnStdR", _tex_num(std["rn_analysis"]["delta_vs_weyl_linear"]["pearson_r"])),
        ("VtwoRnStdRtwo", _tex_num(std["rn_analysis"]["delta_vs_weyl_linear"]["r2"])),
        ("VtwoRnStdOptRtwo", _tex_num(std_fits["cQ_optical"]["origin_r2"])),
        ("VtwoRnStdWeylRtwo", _tex_num(std_fits["cQ_1.0"]["origin_r2"])),
        ("VtwoRnStdRiemRtwo", _tex_num(std_fits["cQ_4_over_3"]["origin_r2"])),
        ("VtwoRnStdCqFree", _tex_num(std_cq)),
        ("VtwoRnStdCqLow", _tex_num(std_lo)),
        ("VtwoRnStdCqHigh", _tex_num(std_hi)),
        ("VtwoRnHighR", _tex_num(high["rn_analysis"]["delta_vs_weyl_linear"]["pearson_r"])),
        ("VtwoRnHighRtwo", _tex_num(high["rn_analysis"]["delta_vs_weyl_linear"]["r2"])),
        ("VtwoRnHighOptRtwo", _tex_num(high_fits["cQ_optical"]["origin_r2"])),
        ("VtwoRnHighOptNrmse", _tex_num(high_fits["cQ_optical"]["normalized_rmse"])),
        ("VtwoRnHighWeylRtwo", _tex_num(high_fits["cQ_1.0"]["origin_r2"])),
        ("VtwoRnHighRiemRtwo", _tex_num(high_fits["cQ_4_over_3"]["origin_r2"])),
        ("VtwoRnHighCqFree", _tex_num(high_cq)),
        ("VtwoRnHighCqLow", _tex_num(high_lo)),
        ("VtwoRnHighCqHigh", _tex_num(high_hi)),
        # Weak-wave honest budgets B & C (SNR=3, h0=0.01)
        ("VtwoBudgetBSingle", _tex_num(hb["B_quadrature_corrected_centered_dipole"]["single_diamond"]["N_per_diamond"])),
        ("VtwoBudgetBTotal", _tex_num(hb["B_quadrature_corrected_centered_dipole"]["ensemble"]["total_elements"])),
        ("VtwoBudgetCSingle", _tex_num(hb["C_unbiased_delta_I2"]["budget"]["single_diamond_N_req"])),
        ("VtwoBudgetCTotal", _tex_num(hb["C_unbiased_delta_I2"]["budget"]["ensemble_total_elements"])),
        ("VtwoBudgetARecompSingle", _tex_num(hb["A_v1_raw_floor"]["recomputed_current"]["budget"]["single_diamond_N_req"])),
        ("VtwoBudgetARecompTotal", _tex_num(hb["A_v1_raw_floor"]["recomputed_current"]["budget"]["ensemble_total_elements"])),
        ("VtwoQuadZLow", _tex_num(qv[0]["z_score_measured_minus_predicted"])),
        ("VtwoQuadZHigh", _tex_num(qv[1]["z_score_measured_minus_predicted"])),
        ("VtwoDeltaITwoSlope", _tex_num(weak["delta_I2_response"]["measured_slope_b"])),
        ("VtwoDeltaITwoSlopeSe", _tex_num(weak["delta_I2_response"]["measured_slope_se"])),
        # Local 24-diamond n=15k (tau_chain, 0.5n)
        ("VtwoDetRawSnr", _tex_num(d24["raw_mean_diff"]["snr"])),
        ("VtwoDetProjSnr", _tex_num(d24["projected_cv"]["snr"])),
        ("VtwoDetGlsSnr", _tex_num(d24["gls_cv"]["snr"])),
        # A100 Round-1 12k plateau diagnostic
        ("VtwoPlatFortyDip", _tex_num(s40_12k["dipole_mean"])),
        ("VtwoPlatTwoHundredDip", _tex_num(s200_12k["dipole_mean"])),
        ("VtwoPlatFortyFullDip", _tex_num(ov40["dipole_mean"])),
        ("VtwoPlatFortyITwo", _tex_num(s40_12k["I2_mean"])),
        ("VtwoPlatFortyFullITwo", _tex_num(ov40["I2_mean"])),
        # A100 Round-2 sprint30k (tau_vol, M_w=30000)
        ("VtwoSprintOmegaRawSnr", _tex_num(s60["raw_dipole_diff"]["snr"])),
        ("VtwoSprintOmegaRawEst", _tex_num(s60["raw_dipole_diff"]["estimate"])),
        ("VtwoSprintOmegaRawSe", _tex_num(s60["raw_dipole_diff"]["se"])),
        ("VtwoSprintOmegaRawLow", _tex_num(s60["raw_dipole_diff"]["ci95"][0])),
        ("VtwoSprintOmegaRawHigh", _tex_num(s60["raw_dipole_diff"]["ci95"][1])),
        ("VtwoSprintOmegaITwoSnr", _tex_num(s60["delta_I2"]["snr"])),
        ("VtwoSprintOmegaITwoEst", _tex_num(s60["delta_I2"]["estimate"])),
        ("VtwoSprintOmegaITwoLow", _tex_num(s60["delta_I2"]["ci95"][0])),
        ("VtwoSprintOmegaITwoHigh", _tex_num(s60["delta_I2"]["ci95"][1])),
        ("VtwoSprintHzRawSnr", _tex_num(s120["raw_dipole_diff"]["snr"])),
        ("VtwoSprintHzRawEst", _tex_num(s120["raw_dipole_diff"]["estimate"])),
        ("VtwoSprintHzRawLow", _tex_num(s120["raw_dipole_diff"]["ci95"][0])),
        ("VtwoSprintHzRawHigh", _tex_num(s120["raw_dipole_diff"]["ci95"][1])),
        ("VtwoSprintHzITwoSnr", _tex_num(s120["delta_I2"]["snr"])),
        ("VtwoSprintHzITwoEst", _tex_num(s120["delta_I2"]["estimate"])),
        ("VtwoSprintHzITwoLow", _tex_num(s120["delta_I2"]["ci95"][0])),
        ("VtwoSprintHzITwoHigh", _tex_num(s120["delta_I2"]["ci95"][1])),
        # Apex A1: SO(2) polarization invariance (n=40k, M_w=20k, omega=0.90)
        ("VtwoApexAOneSpread", _pct(a1["relative_dipole_spread"])),
        ("VtwoApexAOnePDip", _tex_num(a1["anova_dipole"]["p_value"])),
        ("VtwoApexAOnePItwo", _tex_num(a1["anova_I2"]["p_value"])),
        ("VtwoApexAOnePJthree", _tex_num(a1["anova_J3"]["p_value"])),
        # Apex A2: proportional waist M_w=0.5n scaling (20k/40k/60k)
        ("VtwoApexATwoAlpha", _tex_num(a2["noise_floor_power_fit"]["alpha"])),
        ("VtwoApexATwoRtwo", _tex_num(a2["noise_floor_power_fit"]["r2"])),
        ("VtwoApexATwoEtaLow", _tex_num(a2["rows"][0]["eta_jac"])),
        ("VtwoApexATwoEtaMid", _tex_num(a2["rows"][1]["eta_jac"])),
        ("VtwoApexATwoEtaHigh", _tex_num(a2["rows"][2]["eta_jac"])),
        # Apex A3: pre-registered 32+32 omega=0.50 @ 60k, M_w=30k
        ("VtwoApexAThreeRawSnr", _tex_num(a3["raw_dipole_diff"]["snr"])),
        ("VtwoApexAThreeRawEst", _tex_num(a3["raw_dipole_diff"]["estimate"])),
        ("VtwoApexAThreeRawSe", _tex_num(a3["raw_dipole_diff"]["se"])),
        ("VtwoApexAThreeRawLow", _tex_num(a3["raw_dipole_diff"]["ci95"][0])),
        ("VtwoApexAThreeRawHigh", _tex_num(a3["raw_dipole_diff"]["ci95"][1])),
        ("VtwoApexAThreeITwoSnr", _tex_num(a3["delta_I2"]["snr"])),
        ("VtwoApexAThreeITwoEst", _tex_num(a3["delta_I2"]["estimate"])),
        ("VtwoApexAThreeITwoLow", _tex_num(a3["delta_I2"]["ci95"][0])),
        ("VtwoApexAThreeITwoHigh", _tex_num(a3["delta_I2"]["ci95"][1])),
        # Apex A4: pre-registered 64+64 h0=0.01 @ 120k, M_w=30k
        ("VtwoApexAFourRawSnr", _tex_num(a4["raw_dipole_diff"]["snr"])),
        ("VtwoApexAFourRawEst", _tex_num(a4["raw_dipole_diff"]["estimate"])),
        ("VtwoApexAFourRawSe", _tex_num(a4["raw_dipole_diff"]["se"])),
        ("VtwoApexAFourRawLow", _tex_num(a4["raw_dipole_diff"]["ci95"][0])),
        ("VtwoApexAFourRawHigh", _tex_num(a4["raw_dipole_diff"]["ci95"][1])),
        ("VtwoApexAFourITwoSnr", _tex_num(a4["delta_I2"]["snr"])),
        ("VtwoApexAFourITwoEst", _tex_num(a4["delta_I2"]["estimate"])),
        ("VtwoApexAFourITwoLow", _tex_num(a4["delta_I2"]["ci95"][0])),
        ("VtwoApexAFourITwoHigh", _tex_num(a4["delta_I2"]["ci95"][1])),
        # Continuum theory breakthroughs (c_Q(0, r0->inf)->4/3, RN Petrov 100%, eta_Jac QMC)
        ("VtwoTheoryCqZeroRThree", _tex_num(th_r32["cQ_0"])),
        ("VtwoTheoryCqZeroRFour", _tex_num(th_r40["cQ_0"])),
        ("VtwoTheoryCqRSixtyFour", _tex_num(th_r64["cQ_small_tau"])),
        ("VtwoTheoryRnPetrovAcc", _pct(th_pet["overall_rn_typeD_accuracy_J3_lt_m0p5"])),
        ("VtwoTheoryRnPetrovJthreeNinetyFive", _tex_num(th_pet95["J3_debiased"])),
        ("VtwoAOneKwDipP", _tex_num(kw_dip["p_value"])),
        ("VtwoAOneKwJthreeP", _tex_num(kw_j3["p_value"])),
        ("VtwoAOneKwJthreeBonf", _tex_num(kw_j3["p_bonferroni_3"])),
        ("VtwoAFourMinkStd", _tex_num(a4_sd["mink_std"])),
        ("VtwoAFourCohenD", _tex_num(a4_sd["single_diamond_cohen_d"])),
        ("VtwoQmcFwSmallMean", _tex_num(qmc_rows[0.0625]["eta_mean"])),
        ("VtwoQmcFwHalfMean", _tex_num(qmc_rows[0.5]["eta_mean"])),
        ("VtwoQmcFwHalfN", _tex_num(qmc_rows[0.5]["eta_TypeN"])),
        ("VtwoQmcFwHalfD", _tex_num(qmc_rows[0.5]["eta_TypeD"])),
    ]

    lines = [
        "% Auto-generated from finalized v2_outputs JSON summaries.",
        "% Refresh with: python -u scripts/v2_build_paper_macros.py",
        "% Pure ASCII; do not edit numeric values by hand.",
        "",
    ]
    for name, val in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    lines.append("")
    text = "\n".join(lines)
    text.encode("ascii")  # enforce pure ASCII
    OUT_TEX.write_text(text, encoding="ascii")
    print(f"Wrote {OUT_TEX.relative_to(ROOT)} ({len(macros)} macros, pure ASCII)")


if __name__ == "__main__":
    main()
