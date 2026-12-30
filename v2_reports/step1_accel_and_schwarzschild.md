# Task 2.1: V7 加速与 Strong Schwarzschild 连续极限交接

## 1. 加速与回归结论

- V7 中位耗时：`2.288 s -> 1.26 s`，加速 `1.815x`；撒点+V7 pipeline `1.493x`。
- 回归门槛 `<1e-13`：最大相对误差 `0`，腰围不一致 `0`，弯曲时空传递性违背 `0`。
- 完整 profiling、分时空误差表与 CPU 回退见 `v2_reports/step1_bench.md`。

## 2. Strong Schwarzschild 断点与统计
- 状态：`6/16` seed bundles 已完成；完整目标=False。最终 16/32-seed 拟合前请继续断点续跑。
- 配置：`N_bg=20000`, `M_w=4000`, `tau_half=3.1`, `r0=[3.8, 4.2, 4.75, 5.4, 6.2]`。

| 估计量 | v1 4-seed p [95% CI] | v1 宽度 | 当前 6-seed p [95% CI] | 当前宽度 | 宽度比 | 覆盖 3.0 |
| --- | --- | --- | --- | --- | --- | --- |
| raw | 2.543 [1.531, 3.297] | 1.765 | 2.545 [1.76, 3.133] | 1.373 | 0.7777 | True |
| delta_amp | 2.825 [1.584, 3.756] | 2.172 | 3.052 [2.001, 3.959] | 1.958 | 0.9014 | True |
| delta_I2 | 2.715 [1.468, 3.566] | 2.098 | 3.027 [1.967, 3.925] | 1.959 | 0.9336 | True |

注意：上表当前列为 `6` 个本地可用种子（含 v1 冻结前 4 个与 `2` 个 v2 新验证种子），属于阶段性对比，不是最终 `16` 种子结果。

## 3. 耗时估算与续跑

- 单个新 seed bundle（1 个 M=0 + 5 个 Strong r0）实测均值：`343.2 s`。
- 16 个 bundle 预计约 `91.52 min`，32 个约 `183 min`；由于显著超过 15 分钟，本轮只验证前 2 个新种子，未在对话中死等完整扫描。
- 当前 `6/16`，尚余 `10` 个 bundle，预计还需约 `57.2 min`。
- 完整续跑命令（PowerShell 单行）：

```powershell
$env:PYTHONPATH=(Get-Location).Path; & "D:\miniconda\envs\causet\python.exe" -u scripts\v2_schwarzschild_continuum.py --n-seeds 16; & "D:\miniconda\envs\causet\python.exe" -u scripts\v2_schwarzschild_summary.py --n-seeds 16; & "D:\miniconda\envs\causet\python.exe" -u scripts\v2_render_reports.py
```

## 4. 新增文件

- `src/v2_weyl_probes.py`
- `scripts/v2_v7_profile.py`
- `scripts/v2_v7_regression.py`
- `scripts/v2_schwarzschild_continuum.py`
- `scripts/v2_schwarzschild_summary.py`
- `scripts/v2_render_reports.py`
- `tests/test_v2_weyl_probes.py`
- `v2_outputs/v7_profile/profile.json`
- `v2_outputs/v7_regression/regression.json`
- `v2_outputs/schwarzschild_continuum/seed_000.json` ... `seed_005.json`
- `v2_outputs/schwarzschild_continuum/summary.json`
- `v2_reports/step1_bench.md`
- `v2_reports/step1_accel_and_schwarzschild.md`
