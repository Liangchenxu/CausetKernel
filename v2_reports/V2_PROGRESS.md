# CausetKernel v2.0 / Phase 2 总控台账

最近更新：2026-12-30
工作分支：`v2-upgrade`
基线 `main`: `ab28873e58f9999bf385e05f6af87c503f8b55a5`
Task 2.1 commit: `3b286eb44524d27fa5199f7770a56ad8dfc0d108`

## Phase 2 总进度

`Task 2.1 [##########] 100% | Task 2.2 [##########] 100% (local pilot) | Task 2.3 [----------] 0% | Task 2.4 [----------] 0%`

| 任务 | 状态 | 当前结论 | 下一步 |
|---|---|---|---|
| Task 2.1 V7 加速 + Strong 连续极限 | 验收通过 | V7 1.815x，pipeline 1.493x，零漂移；6/16 seed bundles，16/32 续跑命令已交接 | 用户后台续跑 16/32 seeds |
| Task 2.2 非真空 Ricci-Weyl 剥离 + 弱波降方差 | 本地 pilot 已完成 | 求解器/Binet/传递性红线全过；3-seed mixed-curvature 统计功效不足，未证明完全 Ricci 免疫；弱波零假阳性全部通过，平直偏差扣除显著压低样本预算 | 可扩充 mixed-curvature seed；随后 Task 2.3 |
| Task 2.3 Kerr 磁性 Weyl | 待启动 | 尚未实现旋转时空磁外尔通道 | Task 2.2 交接后启动 |
| Task 2.4 论文图表重编与终审 | 待启动 | 等待 Task 2.2/2.3 数据闭合 | Phase 2 收口 |

## 已验证核心数值总表

| 指标 | v1 基线 | v2 当前 | 状态/解释 |
|---|---:|---:|---|
| V7 单样本中位耗时 | 2.288 s | 1.260 s | 1.815x |
| 撒点 + V7 pipeline | 3.111 s | 2.083 s | 1.493x |
| v1/v2 最大相对误差 | -- | 0 | `<1e-13` 通过 |
| v1/v2 腰围索引不一致 | -- | 0 | 通过 |
| 弯曲时空传递性违背 (Task 2.1) | 0 | 0 | 通过 |
| Schwarzschild Binet BVP 最大相对误差 | 4.103e-16 | 4.103e-16 | 求解器未改动 |
| SdS Binet 最大相对误差 | -- | 1.821e-15 | `<1e-12` 通过 |
| RN Binet 最大相对误差 | -- | 1.318e-15 | `<1e-12` 通过 |
| SdS/RN 因果矩阵传递性违背 | -- | 0/0 | 通过 |
| SdS `Delta_Weyl` 相对展宽 (3 seeds) | -- | 1.577 | 统计功效不足，未证明 Ricci 免疫 |
| RN corr(`Delta_Weyl`, `W`) | -- | -0.0334 | 未建立可靠 Weyl 追踪 |
| 弱波 Mink 零假阳性 (所有 n 档) | -- | True | 通过 |
| 弱波 K=8 总元素预算 | 1.883e6 | 8.978e4 (平直扣除) | 0.0477x |
| 弱波 K=8 投影线性估计 | -- | 1.449e5 | 未优于平直扣除的多菱形预算 |
| 弱波低幅点 SNR (`omega=0.35/0.50`) | -- | 0.250/1.82 (raw) | 均未达到 3σ |

## Task 2.1 产物索引

### 代码

- `src/v2_weyl_probes.py`
- `tests/test_v2_weyl_probes.py`
- `scripts/v2_v7_profile.py`
- `scripts/v2_v7_regression.py`
- `scripts/v2_schwarzschild_continuum.py`
- `scripts/v2_schwarzschild_summary.py`
- `scripts/v2_render_reports.py`

### 报告与本地数据

- `v2_reports/step1_bench.md`
- `v2_reports/step1_accel_and_schwarzschild.md`
- `v2_outputs/v7_profile/profile.json`
- `v2_outputs/v7_regression/regression.json`
- `v2_outputs/schwarzschild_continuum/`（本地数据，禁止本轮触碰）

## Task 2.2 产物索引

### 代码与测试

- `src/v2_spherical_metrics.py`
- `src/v2_mixed_curvature.py`
- `scripts/v2_mixed_curvature_audit.py`
- `scripts/v2_weak_wave_variance.py`
- `scripts/v2_render_step2_report.py`
- `tests/test_v2_mixed_curvature.py`

### 报告与本地数据

- `v2_reports/step2_mixed_curvature_and_weak_wave.md`
- `v2_outputs/mixed_curvature/`
- `v2_outputs/weak_wave_v2/`

`v2_outputs/` 保留为本地 JSON 数据，不进入 Git；代码、测试与 `v2_reports/` 进入提交。

## 复现命令

### Task 2.1 profiling / 回归

```powershell
$env:PYTHONPATH=(Get-Location).Path
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_v7_profile.py
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_v7_regression.py
```

### Task 2.2 混合曲率与弱波

```powershell
$env:PYTHONPATH=(Get-Location).Path
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_mixed_curvature_audit.py --n-seeds 3 --n-bg 1500 --m-w 500
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_mixed_curvature_audit.py --n-seeds 12 --n-bg 1500 --m-w 500  # 断点扩充
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_weak_wave_variance.py
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_render_step2_report.py
```

## 跨 Agent 交接状态

- 当前分支：`v2-upgrade`
- `main` 未改动：`ab28873e58f9999bf385e05f6af87c503f8b55a5`
- Task 2.1 已完成；Task 2.2 本地 pilot 与全部审计已落盘，mixed-curvature 的 3-seed 结果因 `M_w=500` 噪声较大，报告已明确不作为“完全 Ricci 免疫”正向结论。
- `v2_outputs/` 不入库；Task 2.2 commit 为提交后的当前 HEAD。
