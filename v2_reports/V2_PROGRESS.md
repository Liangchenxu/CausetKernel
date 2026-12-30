# CausetKernel v2.0 / Phase 2 总控台账

最近更新：2026-12-30
工作分支：`v2-upgrade`
基线 `main`: `ab28873e58f9999bf385e05f6af87c503f8b55a5`
Task 2.1 commit: `3b286eb44524d27fa5199f7770a56ad8dfc0d108`
Task 2.2 commit: `903b25e1fb746af1e0fb8874d66edc62ed439f9a`

## Phase 2 总进度

`Task 2.1 [##########] 100% | Task 2.2b [######----] 60% (代码/审计/pilot/smoke 就绪；生产数据未跑) | Task 2.4 [----------] 0%`

| 任务 | 状态 | 当前结论 | 下一步 |
|---|---|---|---|
| Task 2.1 V7 加速 + Strong 连续极限 | 验收通过 | V7 1.815x，pipeline 1.493x，零漂移；6/16 seed bundles | 用户后台续跑 16/32 seeds |
| Task 2.2b 非真空审计 + 弱波纠错 + 生产接口 | 代码/审计/pilot/smoke 就绪；生产未闭环 | 确定性光学审计、外视界断言、诚实弱波预算、生产 smoke 均通过；3-seed mixed pilot 统计功效不足；8-seed 生产未启动 | 用户后台运行两条接力命令 |
| Task 2.4 论文图表重编与终审 | 待启动 | 等待生产级 mixed-curvature 与弱波 24 菱形数据 | Phase 2 收口 |

Task 2.3（Kerr 磁性 Weyl）**已移出 v2.0 范围**，调整为独立 Paper 2 远期课题；不计入当前 v2.0 完成度。

## 已验证核心数值总表

| 指标 | v1 / 旧口径 | 当前结果 | 状态/解释 |
|---|---:|---:|---|
| V7 单样本中位耗时 | 2.288 s | 1.260 s | 1.815x |
| 撒点 + V7 pipeline | 3.111 s | 2.083 s | 1.493x |
| v1/v2 最大相对误差 | -- | 0 | `<1e-13` |
| SdS Binet 最大相对误差 | -- | 1.821e-15 (pilot) / 9.808e-16 (prod smoke) | 通过 |
| RN Binet 最大相对误差 | -- | 1.318e-15 (pilot) / 1.330e-15 (prod smoke) | 通过 |
| SdS/RN 因果矩阵传递性违背 | -- | 0/0 | 通过 |
| SdS 零噪声光学 `cv_geom_opt` 漂移 (r0=3.2) | -- | 最大 2.46% | 非零高阶 Ricci/Λ 耦合 |
| SdS 零噪声光学 `cv_geom_opt` 漂移 (r0=4.0) | -- | 最大 1.61% | 非零高阶 Ricci/Λ 耦合 |
| RN 精确有效系数 `c_Q` | -- | 1.296 (R²=0.9999) | 位于纯 Weyl 1 与全黎曼 4/3 之间 |
| SdS 3-seed pilot `Delta_Weyl` 展宽 | -- | 1.577 | 功效不足，未证实 Ricci 免疫 |
| RN 3-seed pilot corr(`Delta_Weyl`, W) | -- | -0.0334 (R²=0.00111) | 未建立可靠 Weyl 追踪 |
| 弱波 Mink 零假阳性 (raw/projected/GLS/I2) | -- | True | 所有 n 档通过 |
| 弱波 naive 线性 K=8 预算 | 8.978e4 | **DEPRECATED_OVER_OPTIMISTIC** | 忽略平方根正交底 |
| 弱波诚实预算 A (v1 已发表) | 单 2.235e6 / K=8 1.883e6 | 当前复算 1.199e6 / 1.190e6 | 原口径 |
| 弱波诚实预算 B (正交校正 dipole) | -- | 单 2.494e5 / K=8 6.279e5 | 20×64 无撒点检查 + 实测吻合 |
| 弱波诚实预算 C (无偏 Delta_I2) | -- | 单 2.087e5 / K=8 5.669e5 | 斜率 3.099+/-0.05167 |
| 弱波低幅 SNR (`omega=0.35/0.50`) | -- | raw 0.250/1.82 | 均低于 3σ |
| 弱波 `--detect-omega 0.50` smoke | -- | 2/2 checkpoints 落盘并成功 resume | 仅接口验证，不宣称 3σ |

## 文件索引

### 代码与测试

- `src/v2_weyl_probes.py`
- `src/v2_spherical_metrics.py`
- `src/v2_mixed_curvature.py`
- `scripts/v2_v7_profile.py`
- `scripts/v2_v7_regression.py`
- `scripts/v2_schwarzschild_continuum.py`
- `scripts/v2_schwarzschild_summary.py`
- `scripts/v2_mixed_curvature_audit.py`
- `scripts/v2_weak_wave_variance.py`
- `scripts/v2_render_step2_report.py`
- `tests/test_v2_weyl_probes.py`
- `tests/test_v2_mixed_curvature.py`

### 报告与本地数据

- `v2_reports/step1_bench.md`
- `v2_reports/step1_accel_and_schwarzschild.md`
- `v2_reports/step2_mixed_curvature_and_weak_wave.md`
- `v2_reports/step2b_code_audit.md`
- `v2_reports/V2_PROGRESS.md`
- `v2_outputs/v7_profile/`
- `v2_outputs/v7_regression/`
- `v2_outputs/mixed_curvature/`（pilot）
- `v2_outputs/mixed_curvature_prod/`（optical check + smoke）
- `v2_outputs/weak_wave_v2/`
- `v2_outputs/weak_wave_detect/`（2 菱形接口 smoke）

`v2_outputs/` 保持本地不入库。

## 后台接力命令

```powershell
$env:PYTHONPATH=(Get-Location).Path
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_mixed_curvature_audit.py --preset production --n-seeds 8 --n-bg 10000 --m-w 2000
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_weak_wave_variance.py --detect-omega 0.50 --n-diamonds 24 --output-dir v2_outputs\weak_wave_detect\
```

## 复现与校验命令

```powershell
$env:PYTHONPATH=(Get-Location).Path
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_mixed_curvature_audit.py --optical-only
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_mixed_curvature_audit.py --preset production --smoke
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_weak_wave_variance.py
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_render_step2_report.py
```

## 跨 Agent 交接状态

- 当前分支：`v2-upgrade`
- `main` 未改动：`ab28873e58f9999bf385e05f6af87c503f8b55a5`
- Task 2.1 已完成；Task 2.2b 的代码、确定性光学审计、弱波统计纠错、生产 smoke 与 2 菱形检测接口已完成，但 **8-seed 生产级 mixed-curvature 与 24 菱形弱波检测数据尚未闭环**，不得标为生产完成。
- Task 2.2b commit 为提交后当前 HEAD。
