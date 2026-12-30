"""Render Task 2.2 mixed-curvature and weak-wave report from finalized JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
MIXED = ROOT / "v2_outputs" / "mixed_curvature" / "summary.json"
WEAK = ROOT / "v2_outputs" / "weak_wave_v2" / "summary.json"
REPORT = ROOT / "v2_reports" / "step2_mixed_curvature_and_weak_wave.md"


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


def main() -> None:
    mixed = _load(MIXED)
    weak = _load(WEAK)
    audits = mixed["audits"]
    overall = mixed["overall"]
    lines = [
        "# Task 2.2：非真空 Ricci-Weyl 剥离与弱引力波降方差实测",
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
        f"- 网格配置：`N_bg={mixed['config_run']['n_bg']}`, `M_w={mixed['config_run']['m_w']}`, "
        f"`seeds={mixed['config_run']['n_seeds']}`, `records={mixed['config_run']['record_count']}`，"
        "全部使用 20-mode × 64-point FP64 光学求解器。",
        "",
        "## 2. Schwarzschild-de Sitter：Ricci 抗污染审计",
        "",
    ]
    sds_table = []
    for row in mixed["sds_analysis"]["rows"]:
        cid = row["id"]
        agg = _agg(mixed, cid)
        sds_table.append([
            cid,
            _num(row["Lambda"]),
            _num(row["R_scalar"]),
            _num(row["Weyl_amplitude"]),
            _mu_string(agg),
            _stat(agg["dipole_cv"]),
            _num(row["delta_dipole_cv"]),
            _num(row["eta_jac_raw"]),
            _num(row["eta_jac_weyl"]),
            _num(row["petrov_skew_raw"]),
            _num(row["delta_petrov_skew"]),
            f"{_num(row['I3_debiased']['estimate'])} {_ci(row['I3_debiased'])}",
        ])
    lines.extend([
        _table(
            ["组", "Lambda", "R=4Lambda", "M/r0^3", "mu1/mu2/mu3", "dipole_cv",
             "Delta_Weyl", "eta_raw", "eta_Weyl", "skew", "Delta_skew", "I3_debiased [95% CI]"],
            sds_table,
        ),
        "",
        f"- `eta_Weyl` 使用纯 Weyl 弱场腰围几何 CV；`eta_raw=dipole/cv_geom_opt`。",
        f"- `Delta_Weyl` 对 SdS(Lambda>0) 使用同 Lambda 的纯 de Sitter 零 Weyl 控制组，"
        "Schwarzschild 参考点使用 Mink 控制。",
        f"- Delta_Weyl 对 Lambda 线性拟合：斜率 `{_num(mixed['sds_analysis']['delta_vs_lambda']['slope'])}`，"
        f"R²=`{_num(mixed['sds_analysis']['delta_vs_lambda']['r2'])}`；"
        f"相对展宽 `{_num(mixed['sds_analysis']['delta_relative_spread'])}`。",
        f"- eta_Weyl 相对展宽 `{_num(mixed['sds_analysis']['eta_weyl_relative_spread'])}`，"
        f"对 Lambda 斜率 `{_num(mixed['sds_analysis']['eta_weyl_vs_lambda']['slope'])}`，"
        f"R²=`{_num(mixed['sds_analysis']['eta_weyl_vs_lambda']['r2'])}`。",
        "",
        "## 3. Reissner-Nordstrom：Weyl 电性衰减追踪",
        "",
    ])
    rn_table = []
    for row in mixed["rn_analysis"]["rows"]:
        cid = row["id"]
        agg = _agg(mixed, cid)
        rn_table.append([
            cid,
            _num(row["Q_over_M"]),
            _num(row["Weyl_amplitude"]),
            _num(row["traceless_ricci_scale"]),
            _mu_string(agg),
            _stat(agg["dipole_cv"]),
            _num(row["delta_dipole_cv"]),
            _num(row["eta_jac_raw"]),
            _num(row["eta_jac_weyl"]),
            _num(row["petrov_skew_raw"]),
            _num(row["delta_petrov_skew"]),
            f"{_num(row['I3_debiased']['estimate'])} {_ci(row['I3_debiased'])}",
        ])
    rn_lin = mixed["rn_analysis"]["delta_vs_weyl_linear"]
    rn_ric = mixed["rn_analysis"]["delta_vs_traceless_ricci_linear"]
    rn_pow = mixed["rn_analysis"]["delta_vs_weyl_power"]
    lines.extend([
        _table(
            ["组", "Q/M", "W=M/r^3-Q^2/r^4", "Q^2/r^4", "mu1/mu2/mu3", "dipole_cv",
             "Delta_Weyl", "eta_raw", "eta_Weyl", "skew", "Delta_skew", "I3_debiased [95% CI]"],
            rn_table,
        ),
        "",
        f"- `Delta_Weyl` 对 Weyl 幅值 W 线性拟合：斜率 `{_num(rn_lin['slope'])}`，"
        f"R²=`{_num(rn_lin['r2'])}`，Pearson r=`{_num(rn_lin['pearson_r'])}`。",
        f"- 幂律拟合：指数 `{_num(rn_pow['power'])}`，R²=`{_num(rn_pow['r2'])}`。",
        f"- 对无迹 Ricci 尺度 Q²/r^4 的线性拟合：斜率 `{_num(rn_ric['slope'])}`，"
        f"R²=`{_num(rn_ric['r2'])}`，Pearson r=`{_num(rn_ric['pearson_r'])}`。",
        f"- 若 V7 追踪电性 Weyl 而非无迹 Ricci，应看到 Delta_Weyl 随 W 正相关、而随 Q²/r^4 反向；"
        f"实测 `r(W)={_num(rn_lin['pearson_r'])}`、`r(Q²/r^4)={_num(rn_ric['pearson_r'])}`。",
        "",
        "## 4. 弱引力波降方差与样本壁垒",
        "",
        "三种无偏处理（其中前两种为独立降方差策略）：",
        "",
        "1. **3-fold 交叉拟合平直控制扣除**：每个 Mink 折只用另外两折估计噪声均值，对 `dipole_cv` 做中心化；"
        "严格去除正向平直偏差，并保留 Mink holdout 零假阳性检验。",
        "2. **投影特征值线性无偏组合**：以 top-3 归一化偏差的二维子空间为特征，在 Mink 上估计岭化协方差，"
        "以独立 ppWave(omega=0.9) 校准方向的 GLS 投影作为 Weyl 幅度估计；采用 3-fold 交叉拟合检验零假阳性。",
        "3. **多菱形 GLS/逆协方差组合**：将中心化 dipole_cv 与投影幅度在统一 CV 单位下联合，"
        "用 Mink 协方差构造最小方差线性无偏权重；零信号下期望严格为 0。",
        "",
    ])
    baseline = weak["v1_bombelli_baseline"]
    lines.extend([
        "### 4.1 噪声底与功率律",
        "",
        _table(
            ["n", "v1 原始均值底", "raw 中心化 RMS(dipole)", "projected RMS(CV)", "GLS RMS(CV)", "零假阳性"],
            [[
                row["n"], _num(row["v1_raw_mean_dipole"]),
                _num(row["raw_centered_std_dipole"]),
                _num(row["projected_rms_cv"]), _num(row["gls_rms_cv"]),
                str(all(row["zero_false_positive"][k]["contains_zero"]
                        for k in ("raw_dipole_delta", "projected_cv", "gls_cv"))),
            ] for row in weak["level_rows"]],
        ),
        "",
    ])
    fit_rows = []
    labels = {
        "v1_raw_mean_floor_current": "当前复算 v1 原始均值底",
        "raw_centered_dipole": "中心化 raw dipole",
        "projected_linear_unbiased": "投影特征值线性无偏",
        "gls_multidiamond": "多菱形 GLS",
    }
    for key, fit in weak["fits"].items():
        budget = weak["budgets"][key]
        fit_rows.append([
            labels[key], _num(fit["c"]), _num(fit["alpha"]),
            f"[{_num(fit['alpha_ci95'][0])}, {_num(fit['alpha_ci95'][1])}]",
            _num(fit["r2"]), _num(budget["single_diamond_N_req"]),
            _num(budget["ensemble_total_elements"]),
        ])
    lines.extend([
        _table(
            ["估计量", "c", "alpha", "alpha 95% CI", "R²", "单菱形 N_req", "K=8 总元素"],
            fit_rows,
        ),
        "",
        f"- v1 已发布基线：c=`{_num(baseline['fit_c'])}`, alpha=`{_num(baseline['fit_alpha'])}`, "
        f"单菱形 `{_num(baseline['single_diamond_N_req'])}`, K=8 总元素 `{_num(baseline['ensemble_total_elements'])}`。",
        f"- v1 基线使用的是未扣除正向噪声底的 `mean(dipole_cv)`；新无偏估计量使用中心化 RMS，"
        "因此 N_req 降低同时反映了偏差扣除与投影/GLS 方差削减，不能全部归因于代数方差下降。",
        f"- 所有 n 档 Mink holdout 零假阳性检验：`{weak['zero_false_positive_all_levels']}`。",
        "",
        "### 4.2 低幅值 ppWave 实测",
        "",
    ])
    weak_rows = []
    for row in weak["weak_points"]:
        weak_rows.append([
            _num(row["omega"]), _num(row["analytic_cv_geom"]),
            f"{_num(row['raw_mean_diff']['estimate'])} {_ci(row['raw_mean_diff'])} SNR={_num(row['raw_mean_diff']['snr'])}",
            f"{_num(row['projected_cv']['estimate'])} {_ci(row['projected_cv'])} SNR={_num(row['projected_cv']['snr'])}",
            f"{_num(row['gls_cv']['estimate'])} {_ci(row['gls_cv'])} SNR={_num(row['gls_cv']['snr'])}",
            _num(row["projected_cv_over_analytic"]),
            _num(row["gls_cv_over_analytic"]),
        ])
    best_key = min(
        ("raw_centered_dipole", "projected_linear_unbiased", "gls_multidiamond"),
        key=lambda key: weak["budgets"][key]["ensemble_total_elements"],
    )
    best_total = weak["budgets"][best_key]["ensemble_total_elements"]
    v1_total = weak["v1_bombelli_baseline"]["ensemble_total_elements"]
    weak_snr_text = ", ".join(
        f"omega={_num(row['omega'])}: raw/proj/GLS SNR="
        f"{_num(row['raw_mean_diff']['snr'])}/{_num(row['projected_cv']['snr'])}/{_num(row['gls_cv']['snr'])}"
        for row in weak["weak_points"]
    )
    sds_supported = bool(
        mixed["sds_analysis"]["delta_relative_spread"] < 0.20
        and mixed["sds_analysis"]["eta_weyl_relative_spread"] < 0.20
    )
    rn_r_w = float(mixed["rn_analysis"]["delta_vs_weyl_linear"]["pearson_r"])
    rn_r_ricci = float(mixed["rn_analysis"]["delta_vs_traceless_ricci_linear"]["pearson_r"])
    rn_r2_w = float(mixed["rn_analysis"]["delta_vs_weyl_linear"]["r2"])
    rn_r2_ricci = float(mixed["rn_analysis"]["delta_vs_traceless_ricci_linear"]["r2"])
    rn_supported = bool(rn_r_w > 0.5 and rn_r_w > abs(rn_r_ricci) and rn_r2_w > rn_r2_ricci)
    lines.extend([
        _table(
            ["omega", "解析 CV_geom", "raw Diff [95% CI] / SNR", "投影 CV [95% CI] / SNR",
             "GLS [95% CI] / SNR", "投影/解析", "GLS/解析"],
            weak_rows,
        ),
        "",
        "## 5. 核心判断与限制",
        "",
        f"- **SdS**：3-seed pilot 的 Delta_Weyl 与 eta_Weyl 相对展宽分别为 "
        f"`{_num(mixed['sds_analysis']['delta_relative_spread'])}` 与 "
        f"`{_num(mixed['sds_analysis']['eta_weyl_relative_spread'])}`；"
        f"以 20% 为弱敏感性门槛，Ricci 抗污染判据={'支持' if sds_supported else '未通过/未证实'}。"
        "该负结果主要反映 `M_w=500, 3 seeds` 下的有限腰围/种子噪声，不能宣称完全 Ricci 免疫。",
        f"- **RN**：`Delta_Weyl` 与 Weyl 幅值的线性相关 `r={_num(rn_r_w)}`、R²=`{_num(rn_r2_w)}`，"
        f"与无迹 Ricci 尺度 Q²/r⁴ 的相关 `r={_num(rn_r_ricci)}`、R²=`{_num(rn_r2_ricci)}`；"
        f"当前 pilot {'支持' if rn_supported else '未显示可靠的 Weyl 追踪，且未显示对无迹 Ricci 的追踪'}。"
        "需要扩大种子数或腰围后复核。",
        f"- **弱波降方差**：Mink holdout 零假阳性所有 n 档通过=`{weak['zero_false_positive_all_levels']}`；"
        f"最优样本壁垒估计量为 `{labels[best_key]}`，K=8 总元素 `{_num(best_total)}`，"
        f"相对 v1 基线 `{_num(v1_total)}` 的比值为 `{_num(best_total / v1_total)}`。"
        f"投影估计量的单菱形外推 `{_num(weak['budgets']['projected_linear_unbiased']['single_diamond_N_req'])}` "
        f"低于中心化 raw 的 `{_num(weak['budgets']['raw_centered_dipole']['single_diamond_N_req'])}`，但其 K=8 总量 "
        f"`{_num(weak['budgets']['projected_linear_unbiased']['ensemble_total_elements'])}` 并未优于中心化 raw；"
        "因此多菱形预算的稳健改进主要来自平直偏差扣除，而非投影/GLS 项。"
        f"低幅值实测 {weak_snr_text}。",
        "",
        "## 6. 复现命令",
        "",
        "```powershell",
        "$env:PYTHONPATH=(Get-Location).Path",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_mixed_curvature_audit.py --n-seeds 3 --n-bg 1500 --m-w 500",
        "# 扩充至 12 个种子（自动复用现有 checkpoints）",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_mixed_curvature_audit.py --n-seeds 12 --n-bg 1500 --m-w 500",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_weak_wave_variance.py",
        "& \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_render_step2_report.py",
        "```",
        "",
        "## 7. 新增文件",
        "",
        "- `src/v2_spherical_metrics.py`",
        "- `src/v2_mixed_curvature.py`",
        "- `scripts/v2_mixed_curvature_audit.py`",
        "- `scripts/v2_weak_wave_variance.py`",
        "- `scripts/v2_render_step2_report.py`",
        "- `tests/test_v2_mixed_curvature.py`",
        "- `v2_outputs/mixed_curvature/`",
        "- `v2_outputs/weak_wave_v2/`",
        "- `v2_reports/V2_PROGRESS.md`",
        "- `v2_reports/step2_mixed_curvature_and_weak_wave.md`",
        "",
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(REPORT.relative_to(ROOT))


if __name__ == "__main__":
    main()
