"""Generate deterministic Markdown experiment reports from summary.json files.

Every table cell is escaped centrally so raw ``|`` characters can never break a
Markdown table.  The script never imports experiment code or reruns an
experiment; it only reads finalized JSON artifacts.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"


def _num(value: Any, digits: int = 6) -> str:
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _stat(pair: Sequence[float], digits: int = 5) -> str:
    if isinstance(pair, dict) and "mean" in pair and "std" in pair:
        pair = [pair["mean"], pair["std"]]
    return f"{_num(pair[0], digits)}+/-{_num(pair[1], digits)}"


def _pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _cell(value: Any) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ")
    return text.replace("|", r"\|")


def _table(headers: Sequence[Any], rows: Iterable[Sequence[Any]]) -> str:
    body = [[_cell(cell) for cell in row] for row in rows]
    lines = [
        "| " + " | ".join(_cell(header) for header in headers) + " |",
        "|" + "---|" * len(headers),
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


def _finite_scan(obj: Any, path: str = "") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            bad.extend(_finite_scan(value, f"{path}/{key}"))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            bad.extend(_finite_scan(value, f"{path}/{i}"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        bad.append(path)
    return bad


def _artifacts(experiment_dir: str) -> List[str]:
    directory = RESULTS / experiment_dir
    code = {
        "exp04_ppwave_weyl": "experiments/exp04_ppwave_weyl.py",
        "exp05_ricci_weyl_orthogonal": "experiments/exp05_ricci_weyl_orthogonal.py",
        "exp06_deep_weyl_scaling_and_mixed": "experiments/exp06_deep_weyl_scaling_and_mixed.py",
        "exp07_petrov_and_bbp_phase": "experiments/exp07_petrov_and_bbp_phase.py",
        "exp08_vacuum_kasner_and_scaling_law": "experiments/exp08_vacuum_kasner_and_scaling_law.py",
    }[experiment_dir]
    paths = [code, "RESEARCH_LOG.md", f"results/{experiment_dir}/summary.json"]
    paths.extend(
        str(p.relative_to(ROOT)).replace("\\", "/")
        for p in sorted(directory.glob("*.png"))
    )
    return paths


def _timing(data: Dict[str, Any]) -> str:
    elapsed = data.get("elapsed_sec")
    peak = data.get("peak_gpu_memory_gb")
    lines = [
        "- 总耗时（JSON 字段 `elapsed_sec`）："
        + (f"{elapsed:.3f} s" if isinstance(elapsed, (int, float)) else "JSON 未记录"),
        "- 显存峰值（JSON 字段 `peak_gpu_memory_gb`）："
        + (f"{peak:.3f} GB" if isinstance(peak, (int, float)) else "JSON 未记录"),
        f"- TF32：{'开启' if data.get('tf32_matmul') else '关闭'}",
        f"- 设备：{data.get('device', 'JSON 未记录')}",
    ]
    if "last_process_wall_sec" in data:
        lines.append(
            f"- 检查点恢复后的末次进程墙钟：{data['last_process_wall_sec']:.3f} s"
        )
    return "\n".join(lines)


def _shell(title: str, summary: str, gates: str, tables: str, diagnosis: str,
           timing: str, artifacts: Sequence[str], json_bad: Sequence[str]) -> str:
    return "\n\n".join([
        f"# {title}",
        "## 实验摘要与审计闸门\n\n" + summary + "\n\n" + gates
        + f"\n\n- 全 JSON 有限性扫描：{'通过（0 NaN/Inf）' if not json_bad else '失败'}",
        "## 全部核心数据表\n\n" + tables,
        "## 实事求是的物理诊断\n\n" + diagnosis,
        "## 耗时与显存峰值\n\n" + timing,
        "## 产物文件路径\n\n" + "\n".join(f"- `{path}`" for path in artifacts),
    ]) + "\n"


def render_exp04(data: Dict[str, Any]) -> str:
    top_rows = []
    for rank, item in enumerate(data["champion_top15"], 1):
        d = item["cohen_d"]
        top_rows.append([
            rank, item["feature"], item["family"],
            _num(d["0.40"], 5), _num(d["0.70"], 5),
            _num(d["1.00"], 5), _num(d["1.30"], 5),
            _num(item["mean_d_champion"], 5),
        ])
    main_rows = []
    for model, item in data["metrics_main"].items():
        snr = item["snr_per_omega"]
        main_rows.append([
            model, _num(item["alpha"], 5),
            *(_num(snr[key], 5) for key in ("0.40", "0.70", "1.00", "1.30")),
            _num(item["snr_mean_curved"], 5), _num(item["rmse"], 5),
            _num(item["r2"], 5),
        ])
    scale_rows = []
    for model, item in data["metrics_scale"].items():
        snr = item["snr_per_omega"]
        scale_rows.append([
            model, _num(item["alpha"], 5),
            *(_num(snr[key], 5) for key in ("0.70", "1.00", "1.30")),
            _num(item["snr_mean_curved"], 5), _num(item["rmse"], 5),
            _num(item["r2"], 5),
        ])
    order_rows = []
    for feature, item in data["order_test"].items():
        p2, p4 = item["fit"]["p2"], item["fit"]["p4"]
        order_rows.append([
            feature, _num(p2["coef"], 6), _num(p2["r2_origin"], 5),
            _num(p4["coef"], 6), _num(p4["r2_origin"], 5),
            "O(Omega^2)" if p2["r2_origin"] > p4["r2_origin"] else "O(Omega^4)",
        ])
    pol_rows = []
    for omega, kernels in data["polarization"].items():
        for kernel, values in kernels.items():
            best = max(x[0] for x in values.values())
            pol_rows.append([
                omega, kernel, _stat(values["v1_y"]), _stat(values["v3_x"]),
                _stat(values["v2_z"]), _num(best, 5),
            ])
    best_main = max(data["metrics_main"], key=lambda k: data["metrics_main"][k]["snr_mean_curved"])
    best_scale = max(data["metrics_scale"], key=lambda k: data["metrics_scale"][k]["snr_mean_curved"])
    champion = data["champion_top15"][0]
    order_lines = []
    for feature, item in data["order_test"].items():
        r2 = item["fit"]["p2"]["r2_origin"]
        r4 = item["fit"]["p4"]["r2_origin"]
        order_lines.append(
            f"- `{feature}`：R²(Omega^2)={r2:.4f}，R²(Omega^4)={r4:.4f}。"
        )
    tables = "\n\n".join([
        "### 表 1：盲测单特征 Top 15\n\n" + _table(
            ["Rank", "Observable", "Family", "SNR(0.4)", "SNR(0.7)",
             "SNR(1.0)", "SNR(1.3)", "Mean SNR"], top_rows),
        "### 表 2：五大流派主尺度 n=500\n\n" + _table(
            ["Model", "Alpha", "SNR(0.4)", "SNR(0.7)", "SNR(1.0)", "SNR(1.3)",
             "SNR mean", "RMSE", "R2"], main_rows),
        "### 表 2b：缩放档 n=800\n\n" + _table(
            ["Model", "Alpha", "SNR(0.7)", "SNR(1.0)", "SNR(1.3)",
             "SNR mean", "RMSE", "R2"], scale_rows),
        "### 表 3：物理阶数试金石\n\n" + _table(
            ["Observable", "coef Omega^2", "R2(Omega^2)", "coef Omega^4",
             "R2(Omega^4)", "Order winner"], order_rows),
        "### 表 4：无坐标偏振轴还原\n\n" + _table(
            ["Omega", "Kernel", "abs(corr(v1,y_W))", "abs(corr(v3,x_W))",
             "abs(corr(v2,z_W))", "Best abs(corr)"], pol_rows),
    ])
    diagnosis = "\n".join([
        f"- 单特征冠军由 JSON 字段 `champion_top15[0]` 给出：`{champion['feature']}`，"
        f"平均 Cohen's d={champion['mean_d_champion']:.4f}。",
        f"- n=500 实现平均 SNR 最高的流派是 `{best_main}`（{data['metrics_main'][best_main]['snr_mean_curved']:.4f}）；"
        f"n=800 最高的是 `{best_scale}`（{data['metrics_scale'][best_scale]['snr_mean_curved']:.4f}）。",
        "- 单特征与流派表现不是同一结论；本报告按 JSON 中原字段分别保留，不将单特征排名等同于整个流派的盲测优劣。",
        *order_lines,
        "- 偏振轴统计存在大标准差，且低幅值区接近随机相关水平；外尔谱响应应结合强度与轴稳定性共同判断。",
    ])
    return _shell(
        "Exp 04 战报：精确真空 pp-wave 与 WeylSpec",
        f"- 主尺度 n={data['n_main']}，缩放尺度 n={data['n_scale']}；Omega={data['omegas_main']}。\n"
        f"- 目标：{data['metric']}；JSON 共记录 {len(data['feature_names'])} 个特征。",
        f"- 因果与有限性审计由实验脚本完成；本归档复核有限性扫描与 TF32={data['tf32_matmul']}。",
        tables, diagnosis, _timing(data), _artifacts("exp04_ppwave_weyl"), _finite_scan(data),
    )


def render_exp05(data: Dict[str, Any]) -> str:
    gate = data["mixed_precision_gate"]
    gate_rows = [[key, value] for key, value in gate.items()]
    A = data["subexperiment_A"]
    a_rows = []
    for feature in A["feature_keys"]:
        st, snr, sel = A["stats"][feature], A["snr_vs_mink"][feature], A["selectivity"][feature]
        a_rows.append([
            feature, _stat(st["Mink_4D"]), _stat(st["dS4_Ricci"]),
            _stat(st["ppWave_Weyl_1.0"]), _stat(st["ppWave_Weyl_1.3"]),
            _num(snr["dS4_Ricci"], 5), _num(snr["ppWave_Weyl_1.3"], 5),
            _num(sel["ratio"], 5),
        ])
    B = data["subexperiment_B"]
    b_rows, all_rows, control_rows = [], [], []
    for scale in B["scales"]:
        n = scale["n"]
        item = B["by_n"][str(n)]
        for op in B["top3"]:
            x = item["top3"][op]
            b_rows.append([
                n, op, _num(x["snr_split13_omega1.3"], 5),
                _num(x["snr_dipole_cv_omega1.3"], 5),
                _stat(x["corr_v1_y_tilde_omega1.3"]),
                _stat(x["corr_v3_x_tilde_omega1.3"]),
            ])
        for op, x in item["all_weyl_split13_snr"].items():
            all_rows.append([
                n, op, _num(x["snr_omega1.3"], 5), _num(x["snr_omega1.0"], 5),
            ])
        for name, x in item["controls"].items():
            control_rows.append([
                n, name, _num(x["snr_omega1.3"], 5), _num(x["snr_omega1.0"], 5),
                _num(x["mean_flat"], 6), _num(x["mean_wave1.3"], 6),
            ])
    C = data["subexperiment_C"]
    c_rows = []
    for op, entry in C["operators"].items():
        m = entry["metrics"]
        c_rows.append([
            op, _stat(m["split13"]["mean_std_0deg"]),
            _stat(m["split13"]["mean_std_37deg"]),
            _num(m["split13"]["welch_p"], 5), _num(m["dipole_cv"]["welch_p"], 5),
            _stat(entry["pol"]["v1_y_tilde"]["mean_std_37deg"]),
            _stat(entry["pol"]["v1_y_lab"]["mean_std_37deg"]),
            _stat(entry["pol"]["v3_x_tilde"]["mean_std_37deg"]),
            _stat(entry["pol"]["v3_x_lab"]["mean_std_37deg"]),
        ])
    tables = "\n\n".join([
        "### GPU 混合精度闸门\n\n" + _table(["Gate item", "Value"], gate_rows),
        "### 表 A：2x2 里奇–外尔正交分解\n\n" + _table(
            ["Feature", "Mink", "dS4 Ricci", "ppW 1.0", "ppW 1.3",
             "SNR dS4", "SNR ppW 1.3", "Selectivity"], a_rows),
        "### 表 B：Top-3 外尔算子大尺度收敛\n\n" + _table(
            ["n", "Operator", "SNR split13", "SNR dipole_cv",
             "abs(corr(v1,y_W))", "abs(corr(v3,x_W))"], b_rows),
        "### 表 B 全算子 split13 SNR\n\n" + _table(
            ["n", "Operator", "SNR Omega=1.3", "SNR Omega=1.0"], all_rows),
        "### 表 B 标量/里奇对照\n\n" + _table(
            ["n", "Control", "SNR Omega=1.3", "SNR Omega=1.0",
             "Mean flat", "Mean wave 1.3"], control_rows),
        "### 表 C：偏振旋转审计\n\n" + _table(
            ["Operator", "split13 0deg", "split13 37deg", "Welch p split13",
             "Welch p dipole_cv", "abs(corr(v1,y_W)) 37", "abs(corr(v1,y_lab)) 37",
             "abs(corr(v3,x_W)) 37", "abs(corr(v3,x_lab)) 37"], c_rows),
    ])
    best_sel_feature = max(A["selectivity"], key=lambda key: A["selectivity"][key]["ratio"])
    diagnosis = "\n".join([
        f"- 最大正交选择比来自 `{best_sel_feature}`：{A['selectivity'][best_sel_feature]['ratio']:.4f}。",
        f"- 精度闸门最大绝对误差为 {gate['max_abs_error']:.3e}；n=1500 特征提取耗时 "
        f"{gate['feature_elapsed_sec']:.3f} s。",
        "- 正交选择比由 pp-wave 1.3 对 Mink 的 SNR 除以纯里奇 SNR 得到；小分母采用 0.05 下限，解读时需同时看原始两个 SNR。",
        "- 表 C 中 Welch 检验只判断两列分布是否显著偏移；轴辨识能力应结合真实轴与实验室轴的两组相关。",
    ])
    return _shell(
        "Exp 05 战报：里奇–外尔正交分解与 CUDA 混合精度构造",
        f"- n={A['n']}，每类 {A['per_class']} 个菱形；R_tau2(alpha=0.50)={A['R_tau2_alpha0.5']:.5g}。\n"
        f"- B 尺度={B['scales']}；C n={C['n']}、Omega={C['omega']}、theta={C['theta_degs']}。",
        f"- GPU 精度/速度闸门通过标记：accuracy={gate['accuracy_pass']}，speed={gate['speed_pass']}。",
        tables, diagnosis, _timing(data), _artifacts("exp05_ricci_weyl_orthogonal"), _finite_scan(data),
    )


def render_exp06(data: Dict[str, Any]) -> str:
    A, B, C = data["subexperiment_A"], data["subexperiment_B"], data["subexperiment_C"]
    analysis = A["analysis"]
    best = analysis["best_feature"]
    best_stats = analysis["best_scaling"]
    a_rows = []
    pol_map = {x["n"]: x for x in analysis["polarization_curve"]}
    for n in [x["n"] for x in analysis["timing_by_n"]]:
        x = best_stats["by_n"][str(n)]
        p = pol_map[n]
        a_rows.append([
            n, _num(x["flat_mean_std"][0], 5), _num(x["waves"]["omega_1.0"]["mean_std"][0], 5),
            _num(x["waves"]["omega_1.3"]["mean_std"][0], 5),
            _num(x["waves"]["omega_1.0"]["snr"], 5), _num(x["waves"]["omega_1.3"]["snr"], 5),
            _stat(p["v1_y_tilde"]), _stat(p["v3_x_tilde"]),
        ])
    fit_rows = []
    for feature, x in analysis["feature_stats"].items():
        fit_rows.append([
            feature, _num(x["flat_bias_decay"]["gamma"], 5),
            _num(x["flat_bias_decay"]["abs_r2"], 5),
            _num(x["snr_power"]["slope"], 5), _num(x["snr_power"]["r2"], 5),
            _num(x["flat_mean_by_n"][0], 5), _num(x["flat_mean_by_n"][-1], 5),
        ])
    b_rows = []
    for alpha in B["alphas"]:
        for omega in B["omegas"]:
            cell = B["cell_stats"][f"{alpha:.2f}_{omega:.1f}"]
            b_rows.append([
                _num(alpha, 5), _num(omega, 5), _stat(cell["chain_chi2"]),
                _stat(cell["weyl"]),
            ])
    dec = B["decoder"]
    dec_rows = [[
        "separable 1D inverse", _num(dec["alpha_r2"], 5), _num(dec["omega_r2"], 5),
        _num(dec["alpha_rmse"], 5), _num(dec["omega_rmse"], 5),
        _num(dec["cross_corr_alpha_pred_vs_true_omega"], 5),
        _num(dec["cross_corr_omega_pred_vs_true_alpha"], 5),
    ]]
    rot = C["rotation"]
    perm = C["permutation"]
    pol_keys = rot["pol"]
    rot_rows = [[
        key, _stat(pol_keys[key]["mean_std_0deg"]),
        _stat(pol_keys[key]["mean_std_37deg"]),
    ] for key in pol_keys]
    perf_rows = [[
        x["n"], x["count_per_omega"], _num(x["elapsed_sec"], 5),
        _num(x["sec_per_sample"], 5), _num(x["peak_gpu_memory_gb"], 5),
    ] for x in analysis["timing_by_n"]]
    tables = "\n\n".join([
        "### 表 A：BBP/大尺度标度（最优特征）\n\n" + _table(
            ["n", "Flat mean", "Wave 1.0 mean", "Wave 1.3 mean", "SNR 1.0", "SNR 1.3",
             "abs(corr(v1,y_W))", "abs(corr(v3,x_W))"], a_rows),
        "### 表 A 全特征拟合\n\n" + _table(
            ["Feature", "Flat gamma", "R2 flat", "SNR beta", "R2 SNR",
             "Flat mean n=min", "Flat mean n=max"], fit_rows),
        "### 表 B：共形 3x3 矩阵\n\n" + _table(
            ["Alpha", "Omega_W", "chain_chi2", "dipole_cv"], b_rows),
        "### 表 B：盲测二维解码\n\n" + _table(
            ["Decoder", "R2 alpha", "R2 Omega", "RMSE alpha", "RMSE Omega",
             "cross alpha-Omega", "cross Omega-alpha"], dec_rows),
        "### 表 C：置换审计\n\n" + _table(
            ["Feature count", "Max abs error", "Worst feature", "Pass"],
            [[perm["feature_count"], _num(perm["max_abs_error"], 5),
              perm["worst_feature"], perm["pass"]]]),
        "### 表 C：37 度旋转轴审计\n\n" + _table(
            ["Axis metric", "Theta 0deg", "Theta 37deg"], rot_rows),
        "### 各尺度耗时与显存\n\n" + _table(
            ["n", "Count per Omega", "Elapsed s", "Seconds/sample", "Peak GB"], perf_rows),
    ])
    diagnosis = "\n".join([
        f"- JSON 自动选出的最优特征为 `{best}`；SNR 幂律 beta={best_stats['snr_power']['slope']:.4f}，"
        f"R²={best_stats['snr_power']['r2']:.4f}。",
        f"- 最优特征平直偏置衰减 gamma={best_stats['flat_bias_decay']['gamma']:.4f}，"
        f"符号一致={best_stats['flat_bias_decay']['sign_consistent']}。",
        f"- n=6000 旋转分布 Welch p={rot['feature_welch_p']:.5f}；"
        f"真实轴上 v1 均值={rot['pol']['v1_y_tilde']['mean_std_37deg'][0]:.4f}，"
        f"实验室轴={rot['pol']['v1_y_lab']['mean_std_37deg'][0]:.4f}。",
        "- 共形解码的 R² 是拓扑特征可线性/可分离恢复程度的描述，不等同于标量曲率本身；"
        "高 R² 与低 R² 均按 JSON 原值报告。",
    ])
    return _shell(
        "Exp 06 战报：大尺度 Weyl 算子与共形混合曲率",
        f"- 尺度配置：{data['configs']['scales']}；Omega={data['configs']['scale_omegas']}。\n"
        f"- 最优特征：`{best}`；共形网格 alpha={data['configs']['alphas']}，Omega={data['configs']['mixed_omegas']}。",
        "- 本报告仅归档 finalized summary.json；置换通过标记与有限性扫描均来自 JSON/本脚本复核。",
        tables, diagnosis, _timing(data), _artifacts("exp06_deep_weyl_scaling_and_mixed"), _finite_scan(data),
    )


def render_exp07(data: Dict[str, Any]) -> str:
    pre = data["pregate"]
    A, B, C = data["subexperiment_A"], data["subexperiment_B"], data["subexperiment_C"]
    analysis = A["analysis"]
    best = analysis["best_feature"]
    best_scaling = analysis["features"][best]
    a_rows, fit_rows = [], []
    for feature in ("dipole_cv", "split13", "quad_var", "causal_shear_inertia_ratio13"):
        x = analysis["features"][feature]
        fit_rows.append([
            feature, _num(x["flat_fit_c_n_minus_gamma"]["gamma"], 5),
            _num(x["flat_fit_c_n_minus_gamma"]["r2"], 5),
            _num(x["snr_fit"]["beta"], 5), _num(x["snr_fit"]["r2"], 5),
            _num(x["by_n"]["2000"]["delta_unbiased"], 5),
            _num(x["by_n"]["10000"]["delta_unbiased"], 5),
        ])
    for nkey, x in best_scaling["by_n"].items():
        a_rows.append([
            nkey, _num(x["mu_flat"], 6), _num(x["mu_obs_omega1.3"], 6),
            _num(x["delta_unbiased"], 6), _num(x["snr_omega1.3"], 5),
            _num(x["snr_omega1.0"], 5),
        ])
    pol_rows = [[
        x["n"], _stat(x["v1_y_tilde"]), _stat(x["v2_z"]), _stat(x["v3_x_tilde"]),
    ] for x in analysis["polarization_curve"]]
    rot = A["rotation_audit"]
    rot_rows = []
    for key in ("v1_y_tilde", "v1_y_lab", "v2_z", "v3_x_tilde", "v3_x_lab"):
        rot_rows.append([key, _stat(rot["summary"]["0.0"][key]), _stat(rot["summary"]["37.0"][key])])
    b_rows, drift_rows = [], []
    for key, cell in B["cell_stats"].items():
        alpha_text, omega_text = key.split("_", 1)
        b_rows.append([
            key, alpha_text, omega_text,
            _stat(cell["chain_chi2"]), _stat(cell["dipole_cv"]),
        ])
    for omega, raw in B["raw_conformal_drift"].items():
        cor = B["corrected_conformal_drift"][omega]
        drift_rows.append([
            omega, _num(raw["absolute_drift"], 6), _pct(raw["relative_drift"]),
            _num(cor["absolute_drift"], 6), _pct(cor["relative_drift"]),
        ])
    decoder = B["decoder"]
    dec_rows = []
    for name, key in (("raw", "raw"), ("W_perp", "W_perp"),
                      ("orthogonal raw", "orthogonal_raw"),
                      ("orthogonal W_perp", "orthogonal_W_perp")):
        x = decoder[key]
        dec_rows.append([
            name, _num(x["alpha_r2"], 5), _num(x["omega_r2"], 5),
            _num(x["alpha_rmse"], 5), _num(x["omega_rmse"], 5),
            _num(x["cross_corr_alpha_pred_vs_true_omega"], 5),
            _num(x["cross_corr_omega_pred_vs_true_alpha"], 5),
        ])
    group_rows = []
    for name, g in C["group_stats"].items():
        group_rows.append([
            name, _num(g["mu_ratio_mean"][0], 5), _num(g["mu_ratio_mean"][1], 5),
            _num(g["mu_ratio_mean"][2], 5), _stat(g["dipole_cv"]),
            _stat(g["petrov_skew"]), _stat(g["gap_ratio_12_23"]),
            _stat(g["log_gap_ratio"]), _stat(g["chain_chi2"]),
        ])
    cls_rows = []
    for name, x in C["type_n_vs_type_d"].items():
        cls_rows.append([name, _pct(x["accuracy"]), f"{x['correct']}/{x['total']}",
                         _num(x.get("cohen_d_typeD_vs_typeN"), 5) if "cohen_d_typeD_vs_typeN" in x else "-"])
    rad_rows = []
    for dtype, g in C["group_stats"].items():
        if "radial_axis_v3_chi" in g:
            rad_rows.append([dtype, _stat(g["radial_axis_v3_chi"]), _stat(g["radial_axis_v1_chi"])])
    cm = C["four_class"]
    cm_rows = [[label] + list(row) for label, row in zip(cm["classes"], cm["confusion_matrix"])]
    tables = "\n\n".join([
        "### 前置 n=10000 闸门\n\n" + _table(
            ["Item", "Value"], [[key, value] for key, value in pre.items()
             if key not in ("mu",)]),
        "### 表 1：BBP 标度与无坐标轴锁定\n\n" + _table(
            ["n", "mu_flat", "mu_obs(1.3)", "Delta_unbiased", "SNR(1.3)", "SNR(1.0)"], a_rows)
        + "\n\n" + _table(
            ["Feature", "gamma", "R2 flat", "beta", "R2 SNR", "Delta 2k", "Delta 10k"], fit_rows)
        + "\n\n" + _table(
            ["n", "abs(corr(v1,y_W))", "abs(corr(v2,z))", "abs(corr(v3,x_W))"], pol_rows),
        "### 表 1b：n=6000 旋转审计\n\n" + _table(
            ["Metric", "Theta 0deg", "Theta 37deg"], rot_rows)
        + f"\n\n- JSON 中 dipole_cv Welch p={rot['dipole_cv_welch_p']:.6f}。",
        "### 表 2：共形 3x3 矩阵与漂移\n\n" + _table(
            ["Cell", "Alpha", "Omega_W", "chain_chi2", "W"], b_rows)
        + "\n\n" + _table(
            ["Omega", "Raw abs drift", "Raw relative", "W_perp abs drift", "W_perp relative"], drift_rows),
        "### 表 2b：5-fold 盲测反演\n\n" + _table(
            ["Decoder", "R2 alpha", "R2 Omega", "RMSE alpha", "RMSE Omega",
             "cross alpha-Omega", "cross Omega-alpha"], dec_rows),
        "### 表 3：彼得罗夫谱统计\n\n" + _table(
            ["Universe", "mu1 ratio", "mu2 ratio", "mu3 ratio", "dipole_cv",
             "petrov_skew", "gap_ratio", "log_gap_ratio", "chain_chi2"], group_rows),
        "### 表 3b：Type N vs Type D 盲测\n\n" + _table(
            ["Classifier", "Accuracy", "Correct", "Cohen d"], cls_rows),
        "### 表 3c：Nariai 径向轴\n\n" + _table(
            ["Universe", "abs(corr(v3,chi))", "abs(corr(v1,chi))"], rad_rows),
        "### 表 4：四分类混淆矩阵\n\n" + _table(
            ["True/Pred"] + cm["classes"], cm_rows)
        + f"\n\n- JSON 准确率={100*cm['accuracy']:.1f}%（{cm['correct']}/{cm['total']}）。",
    ])
    nd = C["type_n_vs_type_d"]["petrov_skew"]
    diagnosis = "\n".join([
        f"- JSON 最优 BBP 特征：`{best}`；四特征 R²(SNR) 与去偏净信号见上表，"
        "未将所有特征统一解释为同一幂律。",
        f"- Type N/D 的 `petrov_skew` 盲测准确率 {100*nd['accuracy']:.1f}%，"
        f"Cohen d={nd['cohen_d_typeD_vs_typeN']:.4f}。",
        f"- 四分类准确率 {100*cm['accuracy']:.1f}%；混淆矩阵逐项保留，避免只看总准确率。",
        "- 正交通道与耦合通道 R² 均按 JSON 字段报告；不能将 W_perp 的耦合等价误读为独立通道提升。",
    ])
    return _shell(
        "Exp 07 战报：离散彼得罗夫 Type O/N/D 与 BBP 至 n=10000",
        f"- A 固定尺度={data['configs']['scales']}，Omega={data['configs']['omegas']}。\n"
        f"- B/C 固定 n={data['configs']['classification_n']}；每宇宙 {data['configs']['classification_per_universe']} 个菱形。",
        f"- 前置闸门：n=10000 样本耗时={pre['sample_sec']:.3f} s，峰值={pre['peak_gpu_memory_gb']:.3f} GB，"
        f"置换误差={pre['permutation_max_abs_error']:.3e}。",
        tables, diagnosis, _timing(data), _artifacts("exp07_petrov_and_bbp_phase"), _finite_scan(data),
    )


def render_exp08(data: Dict[str, Any]) -> str:
    pre = data["pregate"]
    A, B, C = data["subexperiment_A"], data["subexperiment_B"], data["subexperiment_C"]
    gate_rows = [
        ["GL max error Type D", _num(pre["gl_24_max_error"]["typeD"], 6)],
        ["GL max error Type I", _num(pre["gl_24_max_error"]["typeI"], 6)],
        ["Transitivity violations", pre["transitivity_violations"]],
        ["Flat rho=.98 50-sample mean", _num(pre["flat_50mean_chain_chi2"], 8)],
        ["Flat rho=.98 50-sample std", _num(pre["flat_50std"], 8)],
        ["n=2000 chain rho=.30", _num(pre["n2000_chain_chi2"]["0.30"], 8)],
        ["n=2000 chain rho=.12", _num(pre["n2000_chain_chi2"]["0.12"], 8)],
        ["n=6000 Type D time / peak",
         f"{_num(pre['performance_n6000']['D']['elapsed_sec'], 5)} s / "
         f"{_num(pre['performance_n6000']['D']['peak_gpu_memory_gb'], 5)} GB"],
        ["n=6000 Type I time / peak",
         f"{_num(pre['performance_n6000']['I']['elapsed_sec'], 5)} s / "
         f"{_num(pre['performance_n6000']['I']['peak_gpu_memory_gb'], 5)} GB"],
        ["Selected SVD niter", pre["svd_audit"]["selected_niter"]],
    ]
    svd_rows = []
    for nit, item in pre["svd_audit"]["by_niter"].items():
        svd_rows.append([
            nit,
            _num(item["mean"]["dipole_cv_abs_error"], 5),
            _num(item["max"]["dipole_cv_abs_error"], 5),
            _num(item["max"]["v1_corr_error"], 5),
            _num(item["max"]["v2_corr_error"], 5),
            _num(item["max"]["v3_corr_error"], 5),
        ])
    route_fit_rows = []
    for route, r in A["analysis"]["routes"].items():
        route_fit_rows.append([
            route,
            " / ".join(_num(r["by_n"][key]["snr"], 5) for key in
                       ("2000", "4000", "6000", "8000", "10000")),
            _num(r["snr_fit"]["beta"], 5), _num(r["snr_fit"]["r2"], 5),
            _num(r["flat_fit"]["gamma"], 5), _num(r["flat_fit"]["r2"], 5),
            _num(r["unbiased_fit"]["slope"], 5), _num(r["delta_cv"], 5),
            _num(r["spearman"], 5), _pct(r["monotonic_fraction"]),
        ])
    route_curve_rows = []
    for route, r in A["analysis"]["routes"].items():
        for nkey in ("2000", "4000", "6000", "8000", "10000"):
            x = r["by_n"][nkey]
            route_curve_rows.append([
                route, nkey, _num(x["mu_flat"], 6), _num(x["mu_obs"], 6),
                _num(x["delta_unbiased"], 6), _num(x["snr"], 5),
            ])
    pol_rows = [[
        x["n"], _stat(x["v1_y_tilde"]), _stat(x["v2_z"]), _stat(x["v3_x_tilde"]),
    ] for x in A["analysis"]["polarization_curve"]]
    universe_rows = []
    for name, g in B["group_stats"].items():
        universe_rows.append([
            name, g["label"], g["petrov_type"],
            _num(g["mu_ratio_mean"][0], 5), _num(g["mu_ratio_mean"][1], 5),
            _num(g["mu_ratio_mean"][2], 5), _stat(g["dipole_cv"]),
            _stat(g["petrov_skew"]), _stat(g["log_gap_ratio"]), _stat(g["chain_chi2"]),
        ])
    nd_rows = [[name, _pct(x["accuracy"]), f"{x['correct']}/{x['total']}",
                _num(x["cohen_d"], 5)] for name, x in B["vacuum_typeN_vs_typeD"].items()]
    cross_rows = []
    for name, item in B["level_crossing"].items():
        cross_rows.append([
            name, *(_num(x, 5) for x in item["v1_to_v6"]),
            _num(item["max_v3_v4"], 5), _pct(item["v4_over_v3_rate"]),
        ])
    five = B["five_class"]
    five_rows = [[label] + list(row) for label, row in zip(five["classes"], five["confusion_matrix"])]
    c_rows = []
    for name, key in (("selected rule", "selected_rule_decode"),
                      ("multiscale fused", "ms_fused_decode")):
        for mode in ("coupled_raw", "coupled_W_perp", "orthogonal_raw", "orthogonal_W_perp"):
            x = C[key][mode]
            c_rows.append([
                name, mode, _num(x["alpha_r2"], 5), _num(x["omega_r2"], 5),
                _num(x["alpha_rmse"], 5), _num(x["omega_rmse"], 5),
                _num(x["cross_alpha_pred_omega"], 5),
                _num(x["cross_omega_pred_alpha"], 5),
            ])
    ref = C["exp07_reference"]
    tables = "\n\n".join([
        "### 前置审计闸门\n\n" + _table(["Audit", "Value"], gate_rows),
        "### 表 0：full-eigh 对 svd_lowrank\n\n" + _table(
            ["niter", "dipole mean error", "dipole max error", "v1 max", "v2 max", "v3 max"],
            svd_rows),
        "### 表 1：五路线标度拟合\n\n" + _table(
            ["Route", "SNR 2k/4k/6k/8k/10k", "beta", "R2 SNR", "gamma", "R2 flat",
             "Delta slope", "Delta CV", "Spearman", "Monotone fraction"], route_fit_rows),
        "### 表 1b：五路线逐尺度完整曲线\n\n" + _table(
            ["Route", "n", "mu_flat", "mu_obs", "Delta_unbiased", "SNR"], route_curve_rows),
        "### 表 1c：最优路线偏振轴\n\n" + _table(
            ["n", "abs(corr(v1,y_W))", "abs(corr(v2,z))", "abs(corr(v3,x_W))"], pol_rows),
        "### 表 2：七宇宙完整谱统计\n\n" + _table(
            ["Universe", "Label", "Petrov type", "mu1 ratio", "mu2 ratio", "mu3 ratio",
             "dipole_cv", "petrov_skew", "log_gap_ratio", "chain_chi2"], universe_rows),
        "### 表 2b：Vacuum Type N vs Type D 盲测\n\n" + _table(
            ["Feature", "Accuracy", "Correct", "Cohen d"], nd_rows),
        "### 表 3：v1..v6 径向轴与能级交叉\n\n" + _table(
            ["Universe", "v1", "v2", "v3", "v4", "v5", "v6",
             "max(v3,v4)", "v4>v3 rate"], cross_rows),
        "### 表 3b：五分类混淆矩阵\n\n" + _table(
            ["True/Pred"] + five["classes"], five_rows),
        "### 表 4：多尺度共形 5-fold 盲测\n\n" + _table(
            ["Feature set", "Mode", "R2 alpha", "R2 Omega", "RMSE alpha", "RMSE Omega",
             "cross alpha-Omega", "cross Omega-alpha"], c_rows)
        + f"\n\n- Exp 07 参照值（JSON `exp07_reference`）：orthogonal W_perp Omega R²="
        f"{ref['orthogonal_W_perp_omega_r2']:.5f}，cross Omega-alpha="
        f"{ref['orthogonal_W_perp_cross_omega_pred_alpha']:+.5f}。",
    ])
    best_rule = A["analysis"]["BEST_K_RULE"]
    best_route = A["analysis"]["routes"][best_rule]
    nd = B["vacuum_typeN_vs_typeD"]["petrov_skew"]
    diagnosis = "\n".join([
        f"- 自动选择的 K 规则为 `{best_rule}`：SNR beta={best_route['snr_fit']['beta']:.4f}，"
        f"R²={best_route['snr_fit']['r2']:.4f}，Spearman={best_route['spearman']:.4f}。",
        f"- 前置 SVD 审计最低通过迭代数为 {pre['svd_audit']['selected_niter']}；"
        "所有误差与未通过迭代均保留在表 0，而不是只报最终选定值。",
        f"- 真空 Type N/D 的 `petrov_skew` 盲测准确率 {100*nd['accuracy']:.1f}%，"
        f"Cohen d={nd['cohen_d']:.4f}；该分离能力按 JSON 原值报告，不因理论预期而拔高。",
        f"- 五分类准确率 {100*five['accuracy']:.1f}%（{five['correct']}/{five['total']}）；"
        "四类误分方向完整保留在混淆矩阵。",
        "- 多尺度融合的严格正交 Omega R²="
        f"{C['ms_fused_decode']['orthogonal_W_perp']['omega_r2']:.5f}；"
        "与 Exp 07 参照值及 selected rule 的差异见上表。",
    ])
    return _shell(
        "Exp 08 战报：真空 Kasner Type D/I、SVD/标度破案与共形正交复测",
        f"- A：{data['configs']['scales_A']}，Omega={data['configs']['omegas_A']}。\n"
        f"- B/C：n={data['configs']['classification_n']}，B 每类 {data['configs']['classification_per_universe']}，"
        f"C 每格 {data['configs']['conformal_per_cell']}；alpha={data['configs']['conformal_alphas']}，"
        f"Omega={data['configs']['conformal_omegas']}。",
        f"- GL 最大误差：D={pre['gl_24_max_error']['typeD']:.3e}，I={pre['gl_24_max_error']['typeI']:.3e}；"
        f"传递性违例={pre['transitivity_violations']}；selected niter={pre['svd_audit']['selected_niter']}。",
        tables, diagnosis, _timing(data), _artifacts("exp08_vacuum_kasner_and_scaling_law"), _finite_scan(data),
    )


RENDERERS = {
    "exp04": ("exp04_ppwave_weyl", "exp04_report.md", render_exp04),
    "exp05": ("exp05_ricci_weyl_orthogonal", "exp05_report.md", render_exp05),
    "exp06": ("exp06_deep_weyl_scaling_and_mixed", "exp06_report.md", render_exp06),
    "exp07": ("exp07_petrov_and_bbp_phase", "exp07_report.md", render_exp07),
    "exp08": ("exp08_vacuum_kasner_and_scaling_law", "exp08_report.md", render_exp08),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=sorted(RENDERERS), action="append")
    args = parser.parse_args()
    selected = args.experiment or sorted(RENDERERS)
    REPORTS.mkdir(parents=True, exist_ok=True)
    for exp_id in selected:
        result_dir, filename, renderer = RENDERERS[exp_id]
        summary_path = RESULTS / result_dir / "summary.json"
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        text = renderer(data)
        target = REPORTS / filename
        target.write_text(text, encoding="utf-8")
        print(f"wrote {target.relative_to(ROOT)}")
        if exp_id == "exp08":
            canonical = REPORTS / "exp08_einstein_petrov_report.md"
            canonical.write_text(text, encoding="utf-8")
            print(f"wrote {canonical.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
