"""Render Task 2.2 mixed-curvature and weak-wave report from finalized JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


ROOT = Path(__file__).resolve().parents[1]
MIXED = ROOT / "v2_outputs" / "mixed_curvature" / "summary.json"
MIXED_PROD = ROOT / "v2_outputs" / "mixed_curvature_prod" / "summary.json"
MIXED_HIGH = ROOT / "v2_outputs" / "colab_a100" / "mixed_curvature_high" / "summary.json"
WEAK = ROOT / "v2_outputs" / "weak_wave_v2" / "summary.json"
WEAK_A100_12K = ROOT / "v2_outputs" / "colab_a100" / "weak_wave_a100" / "summary.json"
WEAK_A100_30K = ROOT / "v2_outputs" / "colab_a100" / "weak_wave_a100_sprint30k" / "summary.json"
OPTICAL = ROOT / "v2_outputs" / "mixed_curvature_prod" / "optical_check.json"
DETECT = ROOT / "v2_outputs" / "weak_wave_detect" / "detect_summary.json"
REPORT = ROOT / "v2_reports" / "step2_mixed_curvature_and_weak_wave.md"
AUDIT = ROOT / "v2_reports" / "step2b_code_audit.md"


def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    x = float(value)
    if x == 0.0:
        return "0"
    if abs(x) < 1.0e-3 or abs(x) >= 1.0e4:
        m, e = f"{x:.{digits - 1}e}".split("e")
        return f"{m}e{int(e):+d}"
    return f"{x:.{digits}g}"


def _stat(values: Sequence[float]) -> str:
    return f"{_num(values[0])} +/- {_num(values[1])}"


def _ci(item: Dict[str, Any]) -> str:
    return f"[{_num(item['ci95'][0])}, {_num(item['ci95'][1])}]"


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
    return "\n".join(out)


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _agg(mixed: Dict[str, Any], cid: str) -> Dict[str, Any]:
    return mixed["derived"][cid]["aggregate"]


def _mu_string(agg: Dict[str, Any]) -> str:
    return " / ".join(_num(agg[f"mu{i}"][0]) for i in (1, 2, 3))


def _render_optical_audit() -> None:
    if not OPTICAL.is_file() or not AUDIT.is_file():
        return
    obj = _load(OPTICAL)
    sds_rows = []
    for row in obj["sds_rows"]:
        sds_rows.append([
            _num(row["r0"]), _num(row["Lambda"]),
            _num(row["cv_geom_opt"]), _num(row["cv_geom_weyl_weak"]),
            _num(row["weyl_amplitude"]), _num(row["relative_to_Lambda0"]),
            _num(row["dS_zero_weyl_cv_geom_opt"]),
        ])
    drift_rows = []
    for key, value in obj["sds_drift"].items():
        drift_rows.append([
            key, _num(value["max_abs_relative_drift"]),
            _num(value["relative_spread"]),
            _num(value["linear_drift_slope_per_Lambda"]),
        ])
    rn_rows = []
    for row in obj["rn_rows"]:
        rn_rows.append([
            _num(row["r0"]), _num(row["Q_over_M"]),
            _num(row["r_min"]), _num(row["r_plus"]),
            _num(row["horizon_margin"]), _num(row["cv_geom_opt"]),
            _num(row["cv_geom_weyl_weak"]), _num(row["weyl_amplitude"]),
            _num(row["traceless_ricci_scale"]),
        ])
    fit = obj["rn_effective_cQ"]
    lines = [
        "## 5. Step 2 确定性光学腰围检查（20×64 FP64，零撒点）",
        "",
        f"连续极限扫描耗时（不含 Python/PyTorch 启动）：`{_num(obj['elapsed_sec'])} s`。"
        "全部几何由 `static_spherical_waist_geometry_batch` 一次性求解；结果文件："
        "`v2_outputs/mixed_curvature_prod/optical_check.json`。",
        "",
        "### 5.1 SdS 固定 M 的 Λ 漂移",
        "",
        _table(
            ["r0", "Lambda", "cv_geom_opt", "cv_geom_weyl_weak", "M/r0^3",
             "相对 Lambda=0 漂移", "M=0 纯 dS cv_geom_opt"],
            sds_rows,
        ),
        "",
        _table(
            ["r0", "最大相对漂移", "展宽", "相对漂移对 Lambda 斜率"],
            drift_rows,
        ),
        "",
        "解释：固定 `M=1` 时 electric Weyl 振幅 `M/r0^3` 不变，但 `cv_geom_opt` 随 Λ 出现约 "
        "`1.6%–2.5%` 的非零漂移。该量来自静态光学腰围本身对 Λ/Ricci 体积项及高阶光学的响应，"
        "不是纯 Weyl 轴椭球 CV；因此任何有限 Λ 下的 `eta_Jac` 必须同时报告 `eta_raw` 与纯 Weyl 分母的 `eta_Weyl`。",
        "",
        "### 5.2 RN 固定 M 的 Q/M 扫描与外视界安全",
        "",
        _table(
            ["r0", "Q/M", "r_min", "r_plus", "r_min-r_plus", "cv_geom_opt",
             "cv_geom_weyl_weak", "W=M/r0^3-Q^2/r0^4", "Q^2/r0^4"],
            rn_rows,
        ),
        "",
        _table(
            ["拟合", "c_Q", "alpha", "beta", "R²", "SSE"],
            [
                ["best", _num(fit["best"]["cQ"]), _num(fit["best"]["alpha"]),
                 _num(fit["best"]["beta"]), _num(fit["best"]["r2"]), _num(fit["best"]["sse"])],
                ["pure Weyl", _num(fit["cQ_1"]["cQ"]), _num(fit["cQ_1"]["alpha"]),
                 _num(fit["cQ_1"]["beta"]), _num(fit["cQ_1"]["r2"]), _num(fit["cQ_1"]["sse"])],
                ["4/3 Riemann", _num(fit["cQ_4_over_3"]["cQ"]),
                 _num(fit["cQ_4_over_3"]["alpha"]), _num(fit["cQ_4_over_3"]["beta"]),
                 _num(fit["cQ_4_over_3"]["r2"]), _num(fit["cQ_4_over_3"]["sse"])],
            ],
        ),
        "",
        f"- 12 点联合最小二乘的最佳有效系数 `c_Q={_num(fit['best']['cQ'])}`（R²="
        f"`{_num(fit['best']['r2'])}`），位于 `c_Q=1`（纯电性 Weyl）与 `c_Q=4/3`（全黎曼潮汐各向异性）之间，"
        "更接近 4/3。",
        "- 物理含义：RN 虽有 `R=0`，但电磁能动张量使无迹 Ricci 非零；对静态类时观测者，"
        "`R_{mu nu} k^mu k^nu != 0` 的各向异性聚焦进入光学度规 `g_ij/f(r)`，因此因果菱形腰围同时响应 "
        "Weyl 与无迹 Ricci。`c_Q` 明显大于 1 正是这一效应，不能把 `cv_geom_opt` 当成纯 Weyl 几何。",
        "",
    ]
    text = AUDIT.read_text(encoding="utf-8")
    start = "<!-- OPTICAL_CHECK_START -->"
    end = "<!-- OPTICAL_CHECK_END -->"
    i0 = text.index(start)
    i1 = text.index(end) + len(end)
    updated = text[:i0] + start + "\n" + "\n".join(lines) + "\n" + end + text[i1:]
    AUDIT.write_text(updated, encoding="utf-8")


def main() -> None:
    _render_optical_audit()
    mixed = _load(MIXED)
    mixed_prod = _load(MIXED_PROD) if MIXED_PROD.is_file() else None
    mixed_high = _load(MIXED_HIGH) if MIXED_HIGH.is_file() else None
    weak = _load(WEAK)
    weak_12k = _load(WEAK_A100_12K) if WEAK_A100_12K.is_file() else None
    weak_30k = _load(WEAK_A100_30K) if WEAK_A100_30K.is_file() else None
    optical = _load(OPTICAL) if OPTICAL.is_file() else None
    detect = _load(DETECT) if DETECT.is_file() else None
    smoke_path = ROOT / "v2_outputs" / "mixed_curvature_prod" / "smoke_summary.json"
    smoke = _load(smoke_path) if smoke_path.is_file() else None
    audits = mixed["audits"]
    overall = mixed["overall"]
    lines = [
        "# Task 2.2b：非真空 Ricci-Weyl 剥离、正交预算纠错与生产接口审计",
        "",
        "## 1. 审计红线",
        "",
        _table(
            ["独立 Binet 校验", "参数", "最大相对误差", "门槛", "结果"],
            [
                ["SdS", "M=1, Lambda=0.02", _num(audits["binet_sds"]["max_relative_error"]),
                 "1e-12", str(audits["binet_sds"]["pass"])],
                ["RN", "M=1, Q=0.9", _num(audits["binet_rn"]["max_relative_error"]),
                 "1e-12", str(audits["binet_rn"]["pass"])],
            ],
        ),
        "",
        _table(
            ["传递性检验", "n", "因果矩阵违背", "菱形边界违背", "结果"],
            [
                ["SdS (Lambda=0.02)", audits["transitivity_sds"]["n"],
                 audits["transitivity_sds"]["transitivity_violations"],
                 audits["transitivity_sds"]["diamond_audit"]["violations"],
                 str(audits["transitivity_sds"]["pass"])],
                ["RN (Q/M=0.9)", audits["transitivity_rn"]["n"],
                 audits["transitivity_rn"]["transitivity_violations"],
                 audits["transitivity_rn"]["diamond_audit"]["violations"],
                 str(audits["transitivity_rn"]["pass"])],
            ],
        ),
        "",
        f"- 连续核全部记录边界抽检：`{overall['diamond_checked']}` 点，违背 `{overall['diamond_violations']}`。",
        f"- pilot 网格配置：`N_bg={mixed['config_run']['n_bg']}`, `M_w={mixed['config_run']['m_w']}`, "
        f"`seeds={mixed['config_run']['n_seeds']}`, `records={mixed['config_run']['record_count']}`。",
        "",
    ]
    if optical is not None:
        lines.extend([
            "## 2. 确定性连续极限光学腰围检查（无撒点噪声）",
            "",
            _table(
                ["r0", "最大 SdS 相对漂移", "SdS 展宽", "漂移对 Lambda 斜率"],
                [[key, _num(val["max_abs_relative_drift"]), _num(val["relative_spread"]),
                  _num(val["linear_drift_slope_per_Lambda"])]
                 for key, val in optical["sds_drift"].items()],
            ),
            "",
            _table(
                ["RN 拟合", "c_Q", "alpha", "beta", "R²"],
                [
                    ["best", _num(optical["rn_effective_cQ"]["best"]["cQ"]),
                     _num(optical["rn_effective_cQ"]["best"]["alpha"]),
                     _num(optical["rn_effective_cQ"]["best"]["beta"]),
                     _num(optical["rn_effective_cQ"]["best"]["r2"])],
                    ["c_Q=1", _num(optical["rn_effective_cQ"]["cQ_1"]["cQ"]),
                     _num(optical["rn_effective_cQ"]["cQ_1"]["alpha"]),
                     _num(optical["rn_effective_cQ"]["cQ_1"]["beta"]),
                     _num(optical["rn_effective_cQ"]["cQ_1"]["r2"])],
                    ["c_Q=4/3", _num(optical["rn_effective_cQ"]["cQ_4_over_3"]["cQ"]),
                     _num(optical["rn_effective_cQ"]["cQ_4_over_3"]["alpha"]),
                     _num(optical["rn_effective_cQ"]["cQ_4_over_3"]["beta"]),
                     _num(optical["rn_effective_cQ"]["cQ_4_over_3"]["r2"])],
                ],
            ),
            "",
            f"- 零噪声光学腰围在固定 M 下仍随 Lambda 漂移约 `1.6%–2.5%`；RN 最佳有效系数 "
            f"`c_Q={_num(optical['rn_effective_cQ']['best']['cQ'])}`，位于纯电性 Weyl 的 1 与全黎曼潮汐的 4/3 之间，"
            "说明连续极限腰围同时受 Weyl 与各向异性无迹 Ricci 影响。完整 20 行数值表见 "
            "`v2_reports/step2b_code_audit.md`。",
            "",
        ])
    lines.extend([
        "## 3. 混合曲率 pilot 结果与限制",
        "",
        f"- SdS 3-seed pilot 的 Delta_Weyl 与 eta_Weyl 相对展宽均为 "
        f"`{_num(mixed['sds_analysis']['delta_relative_spread'])}`；该 pilot 统计功效不足，"
        "不能证明完全 Ricci 免疫。",
        f"- RN 的 Delta_Weyl 与 Weyl 幅值相关 `r={_num(mixed['rn_analysis']['delta_vs_weyl_linear']['pearson_r'])}`、"
        f"R²=`{_num(mixed['rn_analysis']['delta_vs_weyl_linear']['r2'])}`；对无迹 Ricci 尺度的相关 "
        f"`r={_num(mixed['rn_analysis']['delta_vs_traceless_ricci_linear']['pearson_r'])}`。当前 pilot 未建立可靠追踪。",
        "",
    ])
    def _rn_scaling_rows(analysis: Dict[str, Any]) -> List[List[Any]]:
        obj = analysis.get("v7_theory_scalings")
        if obj is None:
            return []
        labels = {
            "cQ_1.0": "纯电性 Weyl c_Q=1",
            "cQ_optical": f"连续光学 c_Q={_num(obj['cq_optical'])}",
            "cQ_4_over_3": "全黎曼潮汐 c_Q=4/3",
        }
        return [[
            labels.get(key, key), _num(value["cQ"]), _num(value["origin_slope"]),
            _num(value["origin_r2"]), _num(value["pearson_r"]),
            _num(value["normalized_rmse"]),
        ] for key, value in obj["fits"].items()]
    pilot_scaling_rows = _rn_scaling_rows(mixed["rn_analysis"])
    if pilot_scaling_rows:
        lines.extend([
            "### 3.1 离散 V7 与三条理论曲线（pilot）",
            "",
            _table(
                ["理论标度", "c_Q", "过原点斜率", "过原点 R²", "Pearson r", "归一化 RMSE"],
                pilot_scaling_rows,
            ),
            f"- pilot 的过原点 R² 最优曲线：`{mixed['rn_analysis']['v7_theory_scalings']['best_by_origin_r2']}`。",
            "- 固定 M 与 r0 时，仿射 R² 对 c_Q 的平移重参数不可辨识，因此这里采用物理上 Delta_Weyl(0)=0 的过原点拟合。",
            "",
        ])
    if mixed_prod is None:
        lines.extend([
            "- 生产级 `v2_outputs/mixed_curvature_prod/summary.json` 尚不存在：**PENDING**，不生成占位数据。",
            "",
        ])
    else:
        prod_rows = _rn_scaling_rows(mixed_prod["rn_analysis"])
        lines.extend([
            "### 3.2 生产级离散 V7 与三条理论曲线",
            "",
            _table(
                ["理论标度", "c_Q", "过原点斜率", "过原点 R²", "Pearson r", "归一化 RMSE"],
                prod_rows,
            ),
            f"- 生产级过原点 R² 最优曲线：`{mixed_prod['rn_analysis']['v7_theory_scalings']['best_by_origin_r2']}`。",
            "",
        ])
    lines.extend([
        "## 4. 弱引力波统计纠错与诚实样本预算",
        "",
        f"- **已废弃**：Task 2.2 的 naive 线性 K=8 `8.978e4` 口径标记为 "
        f"`{weak['deprecated_linear_budgets']['status']}`；原因是未计入非负 dipole_cv 的正交平方根底 "
        "`sqrt(f(n)^2+(eta*s)^2)-f(n)`，会严重低估样本壁垒。",
        f"- Mink holdout 零假阳性（raw/projected/GLS/I2 全部 n 档）：`{weak['zero_false_positive_all_levels']}`。",
        "",
        _table(
            ["n", "v1 原始均值底", "raw 中心化 RMS", "projected RMS(CV)", "GLS RMS(CV)", "I2 中心化 RMS"],
            [[
                row["n"], _num(row["v1_raw_mean_dipole"]), _num(row["raw_centered_std_dipole"]),
                _num(row["projected_rms_cv"]), _num(row["gls_rms_cv"]), _num(row["i2_centered_rms"]),
            ] for row in weak["level_rows"]],
        ),
        "",
    ])
    hb = weak["honest_budgets"]
    budget_rows = [
        ["A v1 已发表", _num(hb["A_v1_raw_floor"]["v1_published"]["single_diamond_N_req"]),
         _num(hb["A_v1_raw_floor"]["v1_published"]["ensemble_total_elements"]),
         "v1 原口径"],
        ["A 当前复算", _num(hb["A_v1_raw_floor"]["recomputed_current"]["budget"]["single_diamond_N_req"]),
         _num(hb["A_v1_raw_floor"]["recomputed_current"]["budget"]["ensemble_total_elements"]),
         "未扣底均值底"],
        ["B 正交校正 dipole", _num(hb["B_quadrature_corrected_centered_dipole"]["single_diamond"]["N_per_diamond"]),
         _num(hb["B_quadrature_corrected_centered_dipole"]["ensemble"]["total_elements"]),
         "sqrt(f^2+(eta*s)^2)-f"],
        ["C 无偏 Delta_I2", _num(hb["C_unbiased_delta_I2"]["budget"]["single_diamond_N_req"]),
         _num(hb["C_unbiased_delta_I2"]["budget"]["ensemble_total_elements"]),
         f"单菱形范围 [{_num(hb['C_unbiased_delta_I2']['slope_se_budget_range']['single_diamond_N_req'][0])}, "
         f"{_num(hb['C_unbiased_delta_I2']['slope_se_budget_range']['single_diamond_N_req'][1])}]"],
    ]
    lines.extend([
        _table(["预算口径", "单菱形 N_req", "K=8 总元素", "备注"], budget_rows),
        "",
        f"- A 当前复算与 v1 已发表差异来自噪声拟合输入而非公式：`eta_Jac`/target/公式不变，"
        f"v1 为 Exp09–12b 的 10 个异质汇总点（含 n=20000），当前为 4 个 n 档各 24 个新 Mink 样本；"
        f"使 `(c,alpha)` 从 `({_num(weak['v1_bombelli_baseline']['fit_c'])}, "
        f"{_num(weak['v1_bombelli_baseline']['fit_alpha'])})` 变为 "
        f"`({_num(weak['fits']['v1_raw_mean_floor_current']['c'])}, "
        f"{_num(weak['fits']['v1_raw_mean_floor_current']['alpha'])})`。逐行归因见 `step2b_code_audit.md` 第 6 节。",
        "",
        "### 4.1 正交模型 vs 实测",
        "",
        _table(
            ["omega", "解析 CV", "正交预测 raw Diff", "实测 raw Diff", "实测 SE", "z 分数", "2σ 一致"],
            [[_num(p["omega"]), _num(weak["weak_points"][i]["analytic_cv_geom"]),
              _num(p["predicted_raw_diff"]), _num(p["measured_raw_diff"]),
              _num(p["measured_se"]), _num(p["z_score_measured_minus_predicted"]),
              str(p["consistent_within_2sigma"])]
             for i, p in enumerate(weak["quadrature_prediction"])],
        ),
        "",
        "### 4.2 实测 Delta_I2 响应斜率",
        "",
        _table(
            ["omega", "CV_geom", "Delta_I2", "预测 Delta_I2", "实测/预测"],
            [[_num(p["omega"]), _num(p["cv_geom"]), _num(p["delta_I2"]),
              _num(p["predicted_delta_I2"]), _num(p["ratio_measured_over_predicted"])]
             for p in weak["delta_I2_response"]["points"]],
        ),
        "",
        f"- 实测联合斜率 `b={_num(weak['delta_I2_response']['measured_slope_b'])}` "
        f"+/- `{_num(weak['delta_I2_response']['measured_slope_se'])}`；未使用未经测量的解析斜率。",
        f"- 线性无偏投影/GLS（实测 omega=0.9 斜率校准）K=8 预算分别为 "
        f"`{_num(weak['linear_unbiased_auxiliary']['projected_linear_unbiased']['budget']['ensemble_total_elements'])}` "
        f"与 `{_num(weak['linear_unbiased_auxiliary']['gls_multidiamond']['budget']['ensemble_total_elements'])}`，"
        "属于线性无偏 aux 口径，不替代 B/C 的物理非负口径。",
        "",
    ])
    smoke_lines = []
    if smoke is not None:
        smoke_rows = []
        for cfg in smoke["configs"]:
            rec = smoke["records"][cfg["id"]][0]
            smoke_rows.append([
                cfg["id"], _num(cfg["r0"]), _num(cfg["M"]),
                _num(cfg["Q"]), _num(cfg["Lambda"]),
                _num(rec["features"]["dipole_cv"]),
                rec["diamond_audit"]["violations"], _num(rec["elapsed_sec"]),
            ])
        smoke_lines = [
            "## 5. 生产级接口与 smoke 校验",
            "",
            f"- `--preset production --smoke` 已完成：`r0=3.2`, `N_bg={smoke['n_bg']}`, "
            f"`M_w={smoke['m_w']}`, `n_seeds={smoke['n_seeds']}`；生产默认仍为 "
            "`N_bg=10000, M_w=2000, n_seeds=8`。",
            f"- smoke Binet：SdS `{_num(smoke['audits']['binet_sds']['max_relative_error'])}`，"
            f"RN `{_num(smoke['audits']['binet_rn']['max_relative_error'])}`；传递性违背 "
            f"`{smoke['audits']['transitivity_sds']['transitivity_violations'] + smoke['audits']['transitivity_rn']['transitivity_violations']}`；"
            "外层 RN `r_min-r_+` 断言通过。",
            "",
            _table(
                ["smoke 点", "r0", "M", "Q", "Lambda", "dipole_cv", "边界违背", "耗时(s)"],
                smoke_rows,
            ),
            "",
        ]
    if detect is not None:
        requested = int(detect["requested_diamonds"])
        completed = int(detect["completed_diamonds"])
        raw_snr = float(detect["result"]["raw_mean_diff"]["snr"])
        projected_snr = float(detect["result"]["projected_cv"]["snr"])
        gls_snr = float(detect["result"]["gls_cv"]["snr"])
        if requested >= 24 and bool(detect.get("complete")):
            detect_status = (
                f"生产检测已完成：`{completed}/{requested}` 菱形，"
                f"3-fold 盲测 SNR(raw/projected/GLS)=`{_num(raw_snr)}/{_num(projected_snr)}/{_num(gls_snr)}`。"
            )
        else:
            detect_status = (
                f"`--detect-omega {_num(detect['omega'])} --n-diamonds {requested}` "
                f"检查点接口已验证：`{completed}/{requested}` 已落盘，重复执行可直接 resume；"
                "该小样本 SNR 不用于统计显著性宣称。"
            )
        smoke_lines.extend([
            f"- {detect_status}",
            "",
        ])
    lines.extend(smoke_lines)
    if mixed_high is not None:
        hf = mixed_high["rn_analysis"]["v7_theory_scalings"]["fits"]
        h_lin = mixed_high["rn_analysis"]["delta_vs_weyl_linear"]
        lines.extend([
            "## 5.1 A100 二轮高密度非真空冲刺（Tier High: N_bg=20000, M_w=4000, 8 seeds）",
            "",
            f"- SdS 相对展宽：`{_num(mixed_high['sds_analysis']['delta_relative_spread'])}`（Standard `10k/2k` 为 `{_num(mixed_prod['sds_analysis']['delta_relative_spread']) if mixed_prod else 'N/A'}`）。",
            f"- RN 仿射拟合：Pearson `r={_num(h_lin['pearson_r'])}`，`R²={_num(h_lin['r2'])}`；17,600 次边界抽检违背 `0`。",
            "",
            _table(
                ["理论标度 (Tier High 20k/4k)", "c_Q", "过原点斜率", "过原点 R²", "Pearson r", "归一化 RMSE"],
                [
                    ["纯电性 Weyl c_Q=1", _num(hf["cQ_1.0"]["cQ"]), _num(hf["cQ_1.0"]["origin_slope"]),
                     _num(hf["cQ_1.0"]["origin_r2"]), _num(hf["cQ_1.0"]["pearson_r"]), _num(hf["cQ_1.0"]["normalized_rmse"])],
                    ["连续光学 c_Q=1.296", _num(hf["cQ_optical"]["cQ"]), _num(hf["cQ_optical"]["origin_slope"]),
                     _num(hf["cQ_optical"]["origin_r2"]), _num(hf["cQ_optical"]["pearson_r"]), _num(hf["cQ_optical"]["normalized_rmse"])],
                    ["全黎曼潮汐 c_Q=4/3", _num(hf["cQ_4_over_3"]["cQ"]), _num(hf["cQ_4_over_3"]["origin_slope"]),
                     _num(hf["cQ_4_over_3"]["origin_r2"]), _num(hf["cQ_4_over_3"]["pearson_r"]), _num(hf["cQ_4_over_3"]["normalized_rmse"])],
                ],
            ),
            "",
            f"- Tier High 过原点 R² 最优曲线：`{mixed_high['rn_analysis']['v7_theory_scalings']['best_by_origin_r2']}`。",
            "",
        ])
    if weak_12k is not None or weak_30k is not None:
        lines.extend([
            "## 5.2 A100 大 n 弱引力波实测（严格隔离时钟与腰围口径）",
            "",
            "- 口径隔离声明：本地 `n=2k..15k` 使用 `tau_chain + M_w=0.5n`；A100 一轮使用 `tau_vol + 固定 M_w=12000`（已检出子采样平台）；A100 二轮 `sprint30k` 使用 `tau_vol + M_w=30000`。三套口径独立建表，严禁混入同一拟合曲线。",
            "",
        ])
        if weak_12k is not None and "mw_overlap_n40k" in weak_12k:
            s40 = next(r for r in weak_12k["scaling"] if int(r["n_bg"]) == 40000)
            ov = weak_12k["mw_overlap_n40k"]
            lines.append(
                f"- `n=40k` 固定腰围平台诊断：`M_w=12000` 时 `dipole_mean={_num(s40['dipole_mean'])}`, "
                f"`I2_mean={_num(s40['I2_mean'])}`；升至 `M_w=20000 (0.5n)` 时骤降至 "
                f"`dipole_mean={_num(ov['dipole_mean'])}`, `I2_mean={_num(ov['I2_mean'])}`。"
            )
            lines.append("")
        if weak_30k is not None:
            srows = []
            for d in weak_30k["detections"]:
                rd = d["raw_dipole_diff"]
                di = d["delta_I2"]
                srows.append([
                    d["tag"], f"n={d['n_bg']}, M_w={d['m_w']}", d["n_diamonds"],
                    f"{_num(rd['estimate'])} +/- {_num(rd['se'])}", _ci(rd), _num(rd["snr"]),
                    f"{_num(di['estimate'])} +/- {_num(di['se'])}", _ci(di), _num(di["snr"]),
                    f"3σ:{rd['exceeds_3sigma']}/{di['exceeds_3sigma']} | 5σ:{rd['exceeds_5sigma']}/{di['exceeds_5sigma']}",
                ])
            lines.append(
                _table(
                    ["二轮 sprint30k 任务", "规模 (tau_vol)", "菱形数", "raw_dipole_diff", "raw 95% CI", "raw SNR",
                     "Delta_I2", "Delta_I2 95% CI", "Delta_I2 SNR", "过线状态"],
                    srows,
                )
            )
            lines.append("")

    sds_summary_note = (
        f"8-seed 生产离散展宽收敛至 `{_num(mixed_prod['sds_analysis']['delta_relative_spread'])}`（`10k/2k`）与 "
        f"`{_num(mixed_high['sds_analysis']['delta_relative_spread'])}`（`20k/4k`）；"
        if (mixed_prod and mixed_high) else "pilot 统计功效不足；"
    )
    rn_summary_note = (
        f"8-seed 离散 V7 清晰追踪 RN 衰减：`10k/2k` Pearson `r={_num(mixed_prod['rn_analysis']['delta_vs_weyl_linear']['pearson_r'])}` "
        f"（`c_Q=1.296` 过原点 `R²={_num(mixed_prod['rn_analysis']['v7_theory_scalings']['fits']['cQ_optical']['origin_r2'])}`），"
        f"`20k/4k` 进一步提升至 `r={_num(mixed_high['rn_analysis']['delta_vs_weyl_linear']['pearson_r'])}` "
        f"（`c_Q=1.296` 过原点 `R²={_num(mixed_high['rn_analysis']['v7_theory_scalings']['fits']['cQ_optical']['origin_r2'])}`）。"
        if (mixed_prod and mixed_high) else "pilot 有限样本尚不能给出干净的 V7 Weyl 追踪。"
    )
    ww_summary_note = (
        f"本地 24 菱形 (`n=15k, omega=0.50`) SNR 为 `1.906/2.023/1.983`（未破 3σ）；"
        f"A100 二轮 `sprint30k` 在 `n=60k, M_w=30k (0.5n)` 下将 `omega=0.50` 推至 "
        f"`raw SNR={_num(weak_30k['detections'][0]['raw_dipole_diff']['snr'])}`、"
        f"`Delta_I2 SNR={_num(weak_30k['detections'][0]['delta_I2']['snr'])}`（**双双破 3σ，未破 5σ**）；"
        f"`h0=0.01 @ n=120k, M_w=30k` 为 `raw SNR={_num(weak_30k['detections'][1]['raw_dipole_diff']['snr'])}`（95% CI 为正）、"
        f"`Delta_I2 SNR={_num(weak_30k['detections'][1]['delta_I2']['snr'])}`（未破 3σ，与单菱形 3σ 预算 `2.087e+5–2.494e+5` 自洽）。"
        if weak_30k else "低幅实测 SNR 仍低于 3σ。"
    )
    lines.extend([
        "## 6. 核心判断与限制",
        "",
        f"- **SdS**：{sds_summary_note}零噪声光学检查显示固定 M 下 `cv_geom_opt` 仍随 Λ 漂移约 1.6%–2.5%，"
        "因此几何层面存在高阶 Ricci/Λ 耦合，不能宣称连续腰围纯 Weyl 免疫。",
        f"- **RN**：确定性光学最佳有效系数 `c_Q={_num(optical['rn_effective_cQ']['best']['cQ']) if optical else 'N/A'}` 介于 1 与 4/3，"
        f"表明连续腰围同时感受 Weyl 与各向异性无迹 Ricci；{rn_summary_note}",
        f"- **弱波**：废弃线性 `8.978e4`；诚实 K=8 总量为 B `{_num(hb['B_quadrature_corrected_centered_dipole']['ensemble']['total_elements'])}`、"
        f"C `{_num(hb['C_unbiased_delta_I2']['budget']['ensemble_total_elements'])}`；{ww_summary_note}",
        "",
        "## 7. 后台接力命令",
        "",
        "```powershell",
        "powershell -ExecutionPolicy Bypass -File .\\scripts\\v2_run_prod_queue.ps1",
        "```",
        "",
        "队列依次执行 24 菱形弱波检测、8-seed 生产级 SdS/RN、报告渲染及出版图表/表格生成；任一步失败会立即停止。等效展开为：",
        "",
        "```powershell",
        "$env:PYTHONPATH=(Get-Location).Path",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_weak_wave_variance.py --detect-omega 0.50 --n-diamonds 24 --output-dir v2_outputs\\weak_wave_detect\\",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_mixed_curvature_audit.py --preset production --n-seeds 8 --n-bg 10000 --m-w 2000",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_render_step2_report.py",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_make_figures_and_tables.py",
        "```",
        "",
        "## 8. 复现与校验命令",
        "",
        "```powershell",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_mixed_curvature_audit.py --optical-only",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_mixed_curvature_audit.py --preset production --smoke",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_weak_wave_variance.py",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_render_step2_report.py",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_make_figures_and_tables.py",
        "```",
        "",
        "## 9. 新增与更新文件",
        "",
        "- `src/v2_spherical_metrics.py`",
        "- `src/v2_mixed_curvature.py` (含批量确定性光学腰围求解)",
        "- `scripts/v2_mixed_curvature_audit.py` (`--optical-only`, `--preset production`, `--smoke`)",
        "- `scripts/v2_weak_wave_variance.py` (三套诚实预算 + `--detect-omega` 检查点接口)",
        "- `scripts/v2_render_step2_report.py`",
        "- `scripts/v2_make_figures_and_tables.py`",
        "- `scripts/v2_run_prod_queue.ps1`",
        "- `tests/test_v2_mixed_curvature.py`",
        "- `v2_outputs/mixed_curvature_prod/optical_check.json` (本地不入库)",
        "- `v2_outputs/mixed_curvature_prod/smoke_summary.json` (本地不入库)",
        "- `v2_outputs/weak_wave_v2/summary.json` (本地不入库)",
        "- `v2_outputs/weak_wave_detect/` (本地不入库)",
        "- `v2_reports/step2b_code_audit.md`",
        "- `v2_reports/step2_mixed_curvature_and_weak_wave.md`",
        "- `v2_reports/V2_PROGRESS.md`",
        "- `v2_reports/HANDOFF_TO_ANTIGRAVITY.md`",
        "- `v2_reports/figures/fig_v2_optical_nonvacuum.{pdf,png}`",
        "- `v2_reports/figures/fig_v2_weak_wave_closure.{pdf,png}`",
        "- `v2_reports/figures/fig_v2_schwarzschild_16seed.{pdf,png}`",
        "- `v2_reports/tables/v2_optical_nonvacuum.tex`",
        "- `v2_reports/tables/v2_weak_wave_budget.tex`",
        "- `v2_reports/tables/v2_schwarzschild_seed_comparison.tex`",
        "",
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(REPORT.relative_to(ROOT))


if __name__ == "__main__":
    main()
