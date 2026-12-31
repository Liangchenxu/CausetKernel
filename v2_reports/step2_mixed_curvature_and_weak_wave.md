# Task 2.2b：非真空 Ricci-Weyl 剥离、正交预算纠错与生产接口审计

## 1. 审计红线

| 独立 Binet 校验 | 参数 | 最大相对误差 | 门槛 | 结果 |
| --- | --- | --- | --- | --- |
| SdS | M=1, Lambda=0.02 | 1.821e-15 | 1e-12 | True |
| RN | M=1, Q=0.9 | 1.318e-15 | 1e-12 | True |

| 传递性检验 | n | 因果矩阵违背 | 菱形边界违背 | 结果 |
| --- | --- | --- | --- | --- |
| SdS (Lambda=0.02) | 600 | 0 | 0 | True |
| RN (Q/M=0.9) | 600 | 0 | 0 | True |

- 连续核全部记录边界抽检：`6600` 点，违背 `0`。
- pilot 网格配置：`N_bg=1500`, `M_w=500`, `seeds=3`, `records=33`。

## 2. 确定性连续极限光学腰围检查（无撒点噪声）

| r0 | 最大 SdS 相对漂移 | SdS 展宽 | 漂移对 Lambda 斜率 |
| --- | --- | --- | --- |
| r0=3.2 | 0.02463 | 0.02463 | 1.205 |
| r0=4.0 | 0.01609 | 0.02178 | -0.8936 |

| RN 拟合 | c_Q | alpha | beta | R² |
| --- | --- | --- | --- | --- |
| best | 1.296 | 0.002156 | 3.226 | 0.9999 |
| c_Q=1 | 1 | 1.291e-4 | 3.174 | 0.9843 |
| c_Q=4/3 | 1.333 | 0.002552 | 3.226 | 0.9996 |

- 零噪声光学腰围在固定 M 下仍随 Lambda 漂移约 `1.6%–2.5%`；RN 最佳有效系数 `c_Q=1.296`，位于纯电性 Weyl 的 1 与全黎曼潮汐的 4/3 之间，说明连续极限腰围同时受 Weyl 与各向异性无迹 Ricci 影响。完整 20 行数值表见 `v2_reports/step2b_code_audit.md`。

## 3. 混合曲率 pilot 结果与限制

- SdS 3-seed pilot 的 Delta_Weyl 与 eta_Weyl 相对展宽均为 `1.577`；该 pilot 统计功效不足，不能证明完全 Ricci 免疫。
- RN 的 Delta_Weyl 与 Weyl 幅值相关 `r=-0.03338`、R²=`0.001114`；对无迹 Ricci 尺度的相关 `r=0.03338`。当前 pilot 未建立可靠追踪。

### 3.1 离散 V7 与三条理论曲线（pilot）

| 理论标度 | c_Q | 过原点斜率 | 过原点 R² | Pearson r | 归一化 RMSE |
| --- | --- | --- | --- | --- | --- |
| 纯电性 Weyl c_Q=1 | 1 | 3.78 | -0.07534 | -0.03338 | 0.3437 |
| 连续光学 c_Q=1.296 | 1.296 | 3.872 | -0.1265 | -0.03338 | 0.3518 |
| 全黎曼潮汐 c_Q=4/3 | 1.333 | 3.884 | -0.134 | -0.03338 | 0.353 |
- pilot 的过原点 R² 最优曲线：`cQ_1.0`。
- 固定 M 与 r0 时，仿射 R² 对 c_Q 的平移重参数不可辨识，因此这里采用物理上 Delta_Weyl(0)=0 的过原点拟合。

### 3.2 生产级离散 V7 与三条理论曲线

| 理论标度 | c_Q | 过原点斜率 | 过原点 R² | Pearson r | 归一化 RMSE |
| --- | --- | --- | --- | --- | --- |
| 纯电性 Weyl c_Q=1 | 1 | 1.955 | 0.8721 | 0.9572 | 0.05975 |
| 连续光学 c_Q=1.296 | 1.296 | 2.042 | 0.913 | 0.9572 | 0.04928 |
| 全黎曼潮汐 c_Q=4/3 | 1.333 | 2.053 | 0.9077 | 0.9572 | 0.05075 |
- 生产级过原点 R² 最优曲线：`cQ_optical`。

## 4. 弱引力波统计纠错与诚实样本预算

- **已废弃**：Task 2.2 的 naive 线性 K=8 `8.978e4` 口径标记为 `DEPRECATED_OVER_OPTIMISTIC`；原因是未计入非负 dipole_cv 的正交平方根底 `sqrt(f(n)^2+(eta*s)^2)-f(n)`，会严重低估样本壁垒。
- Mink holdout 零假阳性（raw/projected/GLS/I2 全部 n 档）：`True`。

| n | v1 原始均值底 | raw 中心化 RMS | projected RMS(CV) | GLS RMS(CV) | I2 中心化 RMS |
| --- | --- | --- | --- | --- | --- |
| 2000 | 0.07008 | 0.02315 | 0.06985 | 0.06771 | 0.009446 |
| 5000 | 0.05158 | 0.01295 | 0.03115 | 0.03233 | 0.003768 |
| 10000 | 0.0304 | 0.008076 | 0.01381 | 0.01392 | 0.001546 |
| 15000 | 0.02714 | 0.008137 | 0.01246 | 0.01267 | 0.001548 |

| 预算口径 | 单菱形 N_req | K=8 总元素 | 备注 |
| --- | --- | --- | --- |
| A v1 已发表 | 2.235e+6 | 1.883e+6 | v1 原口径 |
| A 当前复算 | 1.199e+6 | 1.190e+6 | 未扣底均值底 |
| B 正交校正 dipole | 2.494e+5 | 6.279e+5 | sqrt(f^2+(eta*s)^2)-f |
| C 无偏 Delta_I2 | 2.087e+5 | 5.669e+5 | 单菱形范围 [2.052e+5, 2.124e+5] |

- A 当前复算与 v1 已发表差异来自噪声拟合输入而非公式：`eta_Jac`/target/公式不变，v1 为 Exp09–12b 的 10 个异质汇总点（含 n=20000），当前为 4 个 n 档各 24 个新 Mink 样本；使 `(c,alpha)` 从 `(2.589, 0.4619)` 变为 `(3.226, 0.4981)`。逐行归因见 `step2b_code_audit.md` 第 6 节。

### 4.1 正交模型 vs 实测

| omega | 解析 CV | 正交预测 raw Diff | 实测 raw Diff | 实测 SE | z 分数 | 2σ 一致 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.35 | 0.008336 | 0.001045 | 6.918e-4 | 0.002772 | -0.1275 | True |
| 0.5 | 0.01702 | 0.004124 | 0.004866 | 0.002672 | 0.2776 | True |

### 4.2 实测 Delta_I2 响应斜率

| omega | CV_geom | Delta_I2 | 预测 Delta_I2 | 实测/预测 |
| --- | --- | --- | --- | --- |
| 0.9 | 0.05534 | 0.009522 | 0.009492 | 1.003 |
| 0.35 | 0.008336 | 1.425e-4 | 2.154e-4 | 0.6618 |
| 0.5 | 0.01702 | 8.727e-4 | 8.975e-4 | 0.9723 |

- 实测联合斜率 `b=3.099` +/- `0.05167`；未使用未经测量的解析斜率。
- 线性无偏投影/GLS（实测 omega=0.9 斜率校准）K=8 预算分别为 `1.449e+5` 与 `1.497e+5`，属于线性无偏 aux 口径，不替代 B/C 的物理非负口径。

## 5. 生产级接口与 smoke 校验

- `--preset production --smoke` 已完成：`r0=3.2`, `N_bg=1500`, `M_w=500`, `n_seeds=1`；生产默认仍为 `N_bg=10000, M_w=2000, n_seeds=8`。
- smoke Binet：SdS `9.808e-16`，RN `1.330e-15`；传递性违背 `0`；外层 RN `r_min-r_+` 断言通过。

| smoke 点 | r0 | M | Q | Lambda | dipole_cv | 边界违背 | 耗时(s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SdS_L0.020 | 3.2 | 1 | 0 | 0.02 | 0.1256 | 0 | 27.32 |
| RN_Q0.95 | 3.2 | 1 | 0.95 | 0 | 0.03917 | 0 | 17.17 |

- 生产检测已完成：`24/24` 菱形，3-fold 盲测 SNR(raw/projected/GLS)=`1.906/2.023/1.983`。

## 5.1 A100 二轮高密度非真空冲刺（Tier High: N_bg=20000, M_w=4000, 8 seeds）

- SdS 相对展宽：`0.06204`（Standard `10k/2k` 为 `0.06889`）。
- RN 仿射拟合：Pearson `r=0.9804`，`R²=0.9613`；17,600 次边界抽检违背 `0`。

| 理论标度 (Tier High 20k/4k) | c_Q | 过原点斜率 | 过原点 R² | Pearson r | 归一化 RMSE |
| --- | --- | --- | --- | --- | --- |
| 纯电性 Weyl c_Q=1 | 1 | 1.944 | 0.9155 | 0.9804 | 0.04738 |
| 连续光学 c_Q=1.296 | 1.296 | 2.03 | 0.9577 | 0.9804 | 0.03353 |
| 全黎曼潮汐 c_Q=4/3 | 1.333 | 2.041 | 0.952 | 0.9804 | 0.0357 |

- Tier High 过原点 R² 最优曲线：`cQ_optical`。

## 5.2 A100 大 n 弱引力波实测（严格隔离时钟与腰围口径）

- 口径隔离声明：本地 `n=2k..15k` 使用 `tau_chain + M_w=0.5n`；A100 一轮使用 `tau_vol + 固定 M_w=12000`（已检出子采样平台）；A100 二轮 `sprint30k` 使用 `tau_vol + M_w=30000`。三套口径独立建表，严禁混入同一拟合曲线。

- `n=40k` 固定腰围平台诊断：`M_w=12000` 时 `dipole_mean=0.02034`, `I2_mean=0.001339`；升至 `M_w=20000 (0.5n)` 时骤降至 `dipole_mean=0.01337`, `I2_mean=5.919e-4`。

| 二轮 sprint30k 任务 | 规模 (tau_vol) | 菱形数 | raw_dipole_diff | raw 95% CI | raw SNR | Delta_I2 | Delta_I2 95% CI | Delta_I2 SNR | 过线状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sprint30k_omega0.50_n60k | n=60000, M_w=30000 | 16 | 0.008073 +/- 0.001813 | [0.004523, 0.01162] | 4.454 | 8.812e-4 +/- 2.103e-4 | [4.542e-4, 0.001293] | 4.19 | 3σ:True/True \| 5σ:False/False |
| sprint30k_h0_0.01_n120k | n=120000, M_w=30000 | 20 | 0.002788 +/- 0.00136 | [1.804e-4, 0.005564] | 2.05 | 2.427e-4 +/- 1.250e-4 | [-1.064e-7, 4.935e-4] | 1.941 | 3σ:False/False \| 5σ:False/False |

## 6. 核心判断与限制

- **SdS**：8-seed 生产离散展宽收敛至 `0.06889`（`10k/2k`）与 `0.06204`（`20k/4k`）；零噪声光学检查显示固定 M 下 `cv_geom_opt` 仍随 Λ 漂移约 1.6%–2.5%，因此几何层面存在高阶 Ricci/Λ 耦合，不能宣称连续腰围纯 Weyl 免疫。
- **RN**：确定性光学最佳有效系数 `c_Q=1.296` 介于 1 与 4/3，表明连续腰围同时感受 Weyl 与各向异性无迹 Ricci；8-seed 离散 V7 清晰追踪 RN 衰减：`10k/2k` Pearson `r=0.9572` （`c_Q=1.296` 过原点 `R²=0.913`），`20k/4k` 进一步提升至 `r=0.9804` （`c_Q=1.296` 过原点 `R²=0.9577`）。
- **弱波**：废弃线性 `8.978e4`；诚实 K=8 总量为 B `6.279e+5`、C `5.669e+5`；本地 24 菱形 (`n=15k, omega=0.50`) SNR 为 `1.906/2.023/1.983`（未破 3σ）；A100 二轮 `sprint30k` 在 `n=60k, M_w=30k (0.5n)` 下将 `omega=0.50` 推至 `raw SNR=4.454`、`Delta_I2 SNR=4.19`（**双双破 3σ，未破 5σ**）；`h0=0.01 @ n=120k, M_w=30k` 为 `raw SNR=2.05`（95% CI 为正）、`Delta_I2 SNR=1.941`（未破 3σ，与单菱形 3σ 预算 `2.087e+5–2.494e+5` 自洽）。

## 7. 后台接力命令

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\v2_run_prod_queue.ps1
```

队列依次执行 24 菱形弱波检测、8-seed 生产级 SdS/RN、报告渲染及出版图表/表格生成；任一步失败会立即停止。等效展开为：

```powershell
$env:PYTHONPATH=(Get-Location).Path
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_weak_wave_variance.py --detect-omega 0.50 --n-diamonds 24 --output-dir v2_outputs\weak_wave_detect\
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_mixed_curvature_audit.py --preset production --n-seeds 8 --n-bg 10000 --m-w 2000
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_render_step2_report.py
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_make_figures_and_tables.py
```

## 8. 复现与校验命令

```powershell
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_mixed_curvature_audit.py --optical-only
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_mixed_curvature_audit.py --preset production --smoke
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_weak_wave_variance.py
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_render_step2_report.py
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_make_figures_and_tables.py
```

## 9. 新增与更新文件

- `src/v2_spherical_metrics.py`
- `src/v2_mixed_curvature.py` (含批量确定性光学腰围求解)
- `scripts/v2_mixed_curvature_audit.py` (`--optical-only`, `--preset production`, `--smoke`)
- `scripts/v2_weak_wave_variance.py` (三套诚实预算 + `--detect-omega` 检查点接口)
- `scripts/v2_render_step2_report.py`
- `scripts/v2_make_figures_and_tables.py`
- `scripts/v2_run_prod_queue.ps1`
- `tests/test_v2_mixed_curvature.py`
- `v2_outputs/mixed_curvature_prod/optical_check.json` (本地不入库)
- `v2_outputs/mixed_curvature_prod/smoke_summary.json` (本地不入库)
- `v2_outputs/weak_wave_v2/summary.json` (本地不入库)
- `v2_outputs/weak_wave_detect/` (本地不入库)
- `v2_reports/step2b_code_audit.md`
- `v2_reports/step2_mixed_curvature_and_weak_wave.md`
- `v2_reports/V2_PROGRESS.md`
- `v2_reports/HANDOFF_TO_ANTIGRAVITY.md`
- `v2_reports/figures/fig_v2_optical_nonvacuum.{pdf,png}`
- `v2_reports/figures/fig_v2_weak_wave_closure.{pdf,png}`
- `v2_reports/figures/fig_v2_schwarzschild_16seed.{pdf,png}`
- `v2_reports/tables/v2_optical_nonvacuum.tex`
- `v2_reports/tables/v2_weak_wave_budget.tex`
- `v2_reports/tables/v2_schwarzschild_seed_comparison.tex`
