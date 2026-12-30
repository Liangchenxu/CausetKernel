"""Render v2 Task 2.1 benchmark and Schwarzschild handoff reports from JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "v2_outputs" / "v7_profile" / "profile.json"
REGRESSION = ROOT / "v2_outputs" / "v7_regression" / "regression.json"
CONTINUUM_DIR = ROOT / "v2_outputs" / "schwarzschild_continuum"
CONTINUUM_SUMMARY = CONTINUUM_DIR / "summary.json"
V1_EXP12_SUMMARY = ROOT / "results" / "exp12_referee_proofing_closure" / "summary.json"
REPORT_DIR = ROOT / "v2_reports"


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


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [str(cell).replace("|", "\\|") for cell in row]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _hardware_table(profile: Dict[str, Any]) -> str:
    hw = profile["hardware"]
    cc = hw.get("compute_capability", "N/A")
    cc_text = ".".join(str(x) for x in cc) if isinstance(cc, list) else str(cc)
    rows = [
        ["CPU", f"{hw['cpu_count']} logical threads on {hw['platform']}"],
        ["GPU", f"{hw.get('device_name', 'none')} (CC {cc_text})"],
        ["GPU memory", f"{_num(hw.get('device_memory_gb', 0.0))} GB"],
        ["Python stack", f"NumPy {hw['numpy']}, SciPy {hw['scipy']}, PyTorch {hw['torch']}"],
        ["CUDA", str(hw.get("torch_cuda"))],
        ["BLAS", f"{hw.get('blas_name')} {hw.get('blas_version')}"],
        ["Numba", str(hw.get("numba_available"))],
    ]
    return _table(["项目", "实测值"], rows)


def _profile_table(profile: Dict[str, Any]) -> str:
    names = {
        "sprinkling_sec": "固定种子撒点 (ppWave, n=10000)",
        "geometry_sec": "V1 密集几何/腰围 (`_exp06_geometry`)",
        "coordinates_sec": "体积时间与半径坐标",
        "union_matrix_sec": "并集布尔矩阵构造",
        "union_jaccard_sec": "union-Jaccard 核构造",
        "parity_projection_sec": "FP64 宇称投影 (QR)",
        "eigensolver_sec": "top-6 特征分解 (`eigsh`)",
        "metrics_sec": "Petrov 度量与不变量",
        "v7_total_sec": "V7 总计（分阶段求和）",
        "pipeline_total_sec": "撒点 + V7 总计",
    }
    timings = profile["timings_sec"]
    shares = profile["shares"]
    rows = []
    for key, label in names.items():
        share_key = key
        if key == "v7_total_sec":
            share = timings[key] / timings["pipeline_total_sec"]
        elif key == "pipeline_total_sec":
            share = 1.0
        elif key == "sprinkling_sec":
            share = shares.get("sprinkling", timings[key] / timings["pipeline_total_sec"])
        else:
            share = shares.get(share_key, 0.0)
        rows.append([label, _num(timings[key], 4), f"{100.0 * share:.2f}%"])
    return _table(["阶段", "耗时 (s)", "占总流水线"], rows)


def _family_regression_rows(regression: Dict[str, Any]) -> List[List[Any]]:
    families: Dict[str, List[Dict[str, Any]]] = {}
    for row in regression["records"]:
        families.setdefault(row["family"], []).append(row)
    out = []
    for family in ("Mink", "ppWave", "KasnerD", "Nariai", "Schwarzschild"):
        rows = families.get(family, [])
        if not rows:
            continue
        max_mu = max(max(r["comparison"]["top3_mu_rel_err"]) for r in rows)
        max_skew = max(r["comparison"]["feature_rel_err"]["petrov_skew"] for r in rows)
        max_i2 = max(r["comparison"]["feature_rel_err"]["I2"] for r in rows)
        max_i3 = max(r["comparison"]["feature_rel_err"]["I3"] for r in rows)
        waist_bad = sum(not r["comparison"]["waist_equal"] for r in rows)
        trans = sum(int(r["transitivity_violations"]) for r in rows)
        out.append([
            family, len(rows), waist_bad, _num(max_mu), _num(max_skew),
            _num(max_i2), _num(max_i3), trans,
        ])
    return out


def write_step1_bench(profile: Dict[str, Any], regression: Dict[str, Any]) -> None:
    bench = regression["benchmark"]
    gate = regression["gate"]
    rows = [
        ["v1 原版 (direct extractor)", _num(bench["v1_median_sec"]), _num(bench["pipeline_v1_sec"])],
        ["v2 exact-sparse geometry", _num(bench["v2_median_sec"]), _num(bench["pipeline_v2_sec"])],
        ["加速比", f"{_num(bench['v7_speedup'])}x", f"{_num(bench['pipeline_speedup'])}x"],
    ]
    denoised_rows = [[
        row["family"], _num(row["v1"]["Delta_I2"]), _num(row["v2"]["Delta_I2"]),
        _num(row["Delta_I2_rel_err"]), _num(row["v1"]["Delta_I3"]),
        _num(row["v2"]["Delta_I3"]), _num(row["Delta_I3_rel_err"]),
        _num(row["J3_debiased_rel_err"]),
    ] for row in regression["denoised"]]
    exp12 = _load(V1_EXP12_SUMMARY)
    binet = exp12["module0"]["audit"]["max_relative_error"]
    lines = [
        "# Task 2.1 Step 1: V7 加速与零漂移回归审计",
        "",
        "## 硬件环境",
        "",
        _hardware_table(profile),
        "",
        "## 固定种子 profiling",
        "",
        f"种子配置：n={profile['config']['n']}, seed={profile['config']['seed']}, "
        f"ppWave omega={profile['config']['omega']}, device={profile['config']['device']}。",
        "",
        _profile_table(profile),
        "",
        "热点结论：V1 的首要热点是密集几何/腰围阶段（最长链 DP、WL 规范化排序与拓扑重排），而非 union-Jaccard GEMM 或 FP64 投影。",
        "",
        "## v1/v2 加速比",
        "",
        "同一 ppWave 因果矩阵，预热后交替运行 3 轮取中位数；pipeline 包含该矩阵撒点与完整 V7 提取。",
        "",
        _table(["实现", "V7 中位耗时 (s)", "撒点 + V7 (s)"], rows),
        "",
        "V2 保持 union-Jaccard 除法、FP64 QR 投影与特征分解的运算次序不变，仅把密集几何阶段替换为精确稀疏整数实现。",
        "",
        "## 零漂移回归",
        "",
        _table(
            ["时空", "种子数", "腰围不一致", "max rel mu", "max rel skew", "max rel I2", "max rel I3", "传递性违背"],
            _family_regression_rows(regression),
        ),
        "",
        _table(
            ["时空", "v1 Delta_I2", "v2 Delta_I2", "rel err", "v1 Delta_I3", "v2 Delta_I3", "rel err", "J3 rel err"],
            denoised_rows,
        ),
        "",
        f"- 最大相对误差：`{_num(gate['max_relative_error'], 4)}`，门槛 `< 1e-13`；通过={gate['pass']}。",
        f"- 腰围索引不一致数：`{gate['waist_mismatches']}`；弯曲时空传递性违背总数：`{gate['curved_transitivity_violations']}`。",
        f"- CPU 自动回退（n={regression['config']['cpu_fallback_n']}）：最大相对误差 `{_num(regression['cpu_fallback']['max_rel_err'])}`。",
        f"- 独立 Binet BVP 审计（冻结 Exp 12 读数）：最大相对误差 `{_num(binet)}`。",
        "",
        "## 新增实现",
        "",
        "- `src/v2_weyl_probes.py`: exact sparse geometry + unchanged FP64 spectral core。",
        "- `scripts/v2_v7_profile.py`: 固定种子阶段 profiling。",
        "- `scripts/v2_v7_regression.py`: v1/v2 数值回归与加速比审计。",
        "- `tests/test_v2_weyl_probes.py`: 稀疏几何与 CPU 回退回归测试。",
        "",
    ]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "step1_bench.md").write_text("\n".join(lines), encoding="utf-8")


def _continuum_bundle_times() -> List[float]:
    times = []
    for path in sorted(CONTINUUM_DIR.glob("seed_*.json")):
        obj = _load(path)
        if obj.get("provenance") == "v2_computed":
            times.append(float(obj["elapsed_sec"]))
    if not times:
        for path in sorted(CONTINUUM_DIR.glob("seed_*.json")):
            times.append(float(_load(path)["elapsed_sec"]))
    return times


def write_final_reports(profile: Dict[str, Any], regression: Dict[str, Any]) -> None:
    bench = regression["benchmark"]
    lines = [
        "# Task 2.1: V7 加速与 Strong Schwarzschild 连续极限交接",
        "",
        "## 1. 加速与回归结论",
        "",
        f"- V7 中位耗时：`{_num(bench['v1_median_sec'])} s -> {_num(bench['v2_median_sec'])} s`，"
        f"加速 `{_num(bench['v7_speedup'])}x`；撒点+V7 pipeline `{_num(bench['pipeline_speedup'])}x`。",
        f"- 回归门槛 `<1e-13`：最大相对误差 `{_num(regression['gate']['max_relative_error'])}`，"
        f"腰围不一致 `{regression['gate']['waist_mismatches']}`，弯曲时空传递性违背 "
        f"`{regression['gate']['curved_transitivity_violations']}`。",
        "- 完整 profiling、分时空误差表与 CPU 回退见 `v2_reports/step1_bench.md`。",
        "",
        "## 2. Strong Schwarzschild 断点与统计",
    ]
    completed = 0
    target = 0
    if not CONTINUUM_SUMMARY.is_file():
        lines.append("- 尚无 `v2_outputs/schwarzschild_continuum/summary.json`。")
    else:
        summary = _load(CONTINUUM_SUMMARY)
        completed = int(summary["completed_seeds"])
        target = int(summary["target_seeds"])
        lines.extend([
            f"- 状态：`{completed}/{target}` seed bundles 已完成；"
            f"完整目标={summary['complete_for_target']}。最终 16/32-seed 拟合前请继续断点续跑。",
            f"- 配置：`N_bg={summary['config']['N_bg']}`, `M_w={summary['config']['M_w']}`, "
            f"`tau_half={summary['config']['tau_half']}`, "
            f"`r0={summary['config']['strong_r0_values']}`。",
            "",
        ])
        ci_rows = []
        for row in summary["ci_comparison"]:
            ci_rows.append([
                row["method"],
                f"{_num(row['v1_p'])} [{_num(row['v1_ci95'][0])}, {_num(row['v1_ci95'][1])}]",
                _num(row["v1_ci_width"]),
                f"{_num(row['v2_p'])} [{_num(row['v2_ci95'][0])}, {_num(row['v2_ci95'][1])}]",
                _num(row["v2_ci_width"]),
                _num(row["width_ratio_v2_over_v1"]),
                str(row["v2_covers_cubic"]),
            ])
        lines.extend([
            _table(
                ["估计量", "v1 4-seed p [95% CI]", "v1 宽度", f"当前 {completed}-seed p [95% CI]", "当前宽度", "宽度比", "覆盖 3.0"],
                ci_rows,
            ),
            "",
        ])
        if not summary["complete_for_target"]:
            v2_computed = int(summary["provenance_counts"].get("v2_computed", 0))
            lines.append(
                f"注意：上表当前列为 `{completed}` 个本地可用种子（含 v1 冻结前 4 个与 `{v2_computed}` 个 v2 新验证种子），"
                f"属于阶段性对比，不是最终 `{target}` 种子结果。"
            )
            lines.append("")

    v2_times = _continuum_bundle_times()
    if v2_times:
        mean_bundle = sum(v2_times) / len(v2_times)
        est16 = mean_bundle * 16.0 / 60.0
        est32 = mean_bundle * 32.0 / 60.0
        lines.extend([
            "## 3. 耗时估算与续跑",
            "",
            f"- 单个新 seed bundle（1 个 M=0 + 5 个 Strong r0）实测均值：`{_num(mean_bundle)} s`。",
            f"- 16 个 bundle 预计约 `{_num(est16)} min`，32 个约 `{_num(est32)} min`；"
            "由于显著超过 15 分钟，本轮只验证前 2 个新种子，未在对话中死等完整扫描。",
            f"- 当前 `{completed}/{target}`，尚余 `{max(target - completed, 0)}` 个 bundle，"
            f"预计还需约 `{_num(mean_bundle * max(target - completed, 0) / 60.0)} min`。",
            "- 完整续跑命令（PowerShell 单行）：",
            "",
            "```powershell",
            "$env:PYTHONPATH=(Get-Location).Path; & \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_schwarzschild_continuum.py --n-seeds 16; & \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_schwarzschild_summary.py --n-seeds 16; & \"D:\\miniconda\\envs\\causet\\python.exe\" -u scripts\\v2_render_reports.py",
            "```",
            "",
        ])

    last_seed = "NNN"
    if CONTINUUM_SUMMARY.is_file():
        summary_seed_indices = _load(CONTINUUM_SUMMARY)["seed_indices"]
        last_seed = f"{max((int(x) for x in summary_seed_indices), default=0):03d}"
    lines.extend([
        "## 4. 新增文件",
        "",
        "- `src/v2_weyl_probes.py`",
        "- `scripts/v2_v7_profile.py`",
        "- `scripts/v2_v7_regression.py`",
        "- `scripts/v2_schwarzschild_continuum.py`",
        "- `scripts/v2_schwarzschild_summary.py`",
        "- `scripts/v2_render_reports.py`",
        "- `tests/test_v2_weyl_probes.py`",
        "- `v2_outputs/v7_profile/profile.json`",
        "- `v2_outputs/v7_regression/regression.json`",
        f"- `v2_outputs/schwarzschild_continuum/seed_000.json` ... `seed_{last_seed}.json`",
        "- `v2_outputs/schwarzschild_continuum/summary.json`",
        "- `v2_reports/step1_bench.md`",
        "- `v2_reports/step1_accel_and_schwarzschild.md`",
        "",
    ])
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "step1_accel_and_schwarzschild.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    profile = _load(PROFILE)
    regression = _load(REGRESSION)
    write_step1_bench(profile, regression)
    write_final_reports(profile, regression)
    print(REPORT_DIR.relative_to(ROOT) / "step1_bench.md")
    print(REPORT_DIR.relative_to(ROOT) / "step1_accel_and_schwarzschild.md")


if __name__ == "__main__":
    main()
