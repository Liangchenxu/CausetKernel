# CausetKernel v2.0 / Phase 2 总控台账

最近更新：2027-01-01

**当前总进度：`195 / 200`**（阶段 D Apex 终极总攻完成：A1–A4 312 菱形合入、$c_Q \to 4/3$ 与 $\eta_{\text{Jac}}$ 理论闭环、9 张矢量图 + 110 个 JSON 宏全量对齐、Overleaf/arXiv 压缩包校验通过；仅余 5 分留给 Overleaf 终版编译、Zenodo v2 发版与 1 月 5 日 arXiv 提交）

工作分支：`v2-upgrade`

基线 `main`（未改动）：`ab28873e58f9999bf385e05f6af87c503f8b55a5`

Task 2.1 commit：`3b286eb44524d27fa5199f7770a56ad8dfc0d108`

Task 2.2 commit：`903b25e1fb746af1e0fb8874d66edc62ed439f9a`

Task 2.2b commit：`4c25a5cbcf123d217c5d4eaf910ee1b5e076d376`

Task 2.2c commit：包含本文件的当前 `HEAD`（`4c25a5c` 的直接后继；提交后用 `git rev-parse HEAD` 记录）

## Phase 2 总进度

`Task 2.1 加速与 16-seed 审计 [##########] 100% | Task 2.2c 收官交付 [##########] 100% | 生产数据队列 + Colab A100 Apex [##########] 100% | Stage B Go/No-Go 裁决 [##########] 100% | Stage C+D 论文重绘与终审打包 [##########] 100%`

| 任务 | 状态 | 当前结论 | 下一步 |
|---|---|---|---|
| Task 2.1 V7 加速 + Strong 连续极限 | 完成 | V7 1.815x，pipeline 1.493x，回归最大相对误差 0；Schwarzschild 16/16 seeds `p_cont`: raw `2.444 [1.977, 2.772]`，amplitude-denoised `2.884 [2.152, 3.452]`，`Delta_I2` `2.848 [2.132, 3.402]` | 必进正文，保持 `v2_outputs/schwarzschild_continuum/` 只读 |
| Task 2.2b/c 非真空 SdS/RN 8-seed 生产（Standard + Tier High） | 完成（88/88 + 88/88） | `10k/2k`：SdS 展宽 `6.89%`，RN `r=0.9572`，过原点 $R^2$ 在 `c_Q=1.296` 达峰 `0.9130`（自由 `c_Q=1.235 [0.763, 1.650]`）；**A100 二轮 Tier High `20k/4k`**：SdS 展宽收紧至 `6.20%`，RN 跃升至 `r=0.9804`, `R²=0.9613`，过原点 $R^2$ 仍在 `c_Q=1.296` 达峰 `0.9577`（nRMSE `0.03353`），自由 `c_Q=1.233 [0.991, 1.456]`（CI 宽度收窄近半）；全部 0 违背 | 确定性光学与两档 8-seed 生产结果均**必进正文** |
| 弱引力波 24 菱形 + A100 一轮/二轮 `sprint30k` | 完成（24/24 + 114/114 + 72/72） | 本地 24 菱形 `n=15k, omega=0.50` SNR=`1.906/2.023/1.983`（未破 $3\sigma$）；A100 一轮 `M_w=12k` 诊断出腰围子采样平台；**A100 二轮 `sprint30k`（`tau_vol + M_w=30k`）**：`omega=0.50 @ n=60k`（16+16）实现 `raw SNR=4.454`、`Delta_I2 SNR=4.190`（**双破 $3\sigma$，未破 $5\sigma$**）；`h0=0.01 @ n=120k`（20+20）实现 `raw SNR=2.050`（95% CI 为正）、`Delta_I2 SNR=1.941`（未破 $3\sigma$，与单菱形 $3\sigma$ 预算 `2.087e5–2.494e5` 自洽） | 诚实预算 B/C + 正交闭环 + 24 菱形 + `sprint30k`（严格标明时钟/腰围口径）均进正文 |
| Task 2.4 Stage C+D Apex 论文终审与打包 | 完成（195/200） | 合入 Apex A1–A4（312/312，预注册种子 `>=500000`）：A1 SO(2) `p=0.867/0.891`、A2 $M_w=0.5n$ $\alpha=0.7149$、A3 $\Omega=0.50$ SNR `4.876/4.885`、A4 $h_0=0.01$ 直接破 $3.5\sigma$（SNR `3.628/3.550`）；理论证明 $c_Q(\tau\to 0, r_0\to\infty)\to 4/3$（`1.3353` at $r_0=64$）与 RN 高电荷 `100%` (32/32) Type-D 稳健性；9 张矢量图 + 110 宏 + `Overleaf_arXiv.zip` 全量零错通过，交接单见 `v2_reports/STAGE_D_APEX_HANDOFF.md` | 上传 `v2_outputs/CausetKernel_v2_Overleaf_arXiv.zip` 至 Overleaf 终版编译并推进 Zenodo v2 / 1 月 5 日 arXiv 提交 |

Task 2.3（Kerr 磁性 Weyl）**已移出 v2.0 范围**，调整为独立 Paper 2 远期课题；不计入当前 v2.0 完成度。

## 已验证核心数值总表

| 指标 | v1 / 旧口径 | 当前结果 | 状态/解释 |
|---|---:|---:|---|
| V7 单样本中位耗时 | 2.288 s | 1.260 s | 1.815x |
| 撒点 + V7 pipeline | 3.111 s | 2.083 s | 1.493x |
| v1/v2 最大相对误差 | -- | 0 | `<1e-13`，腰围不一致与传递性违背均为 0 |
| 独立 Binet BVP 审计（Schwarzschild） | -- | 4.103e-16 | 冻结 Exp 12 读数 |
| SdS Binet 最大相对误差 | -- | 1.821e-15 (pilot) / 9.808e-16 (prod smoke) | 门槛 `<1e-12` |
| RN Binet 最大相对误差 | -- | 1.318e-15 (pilot) / 1.330e-15 (prod smoke) | 门槛 `<1e-12` |
| SdS/RN 因果矩阵传递性违背 | -- | 0 / 0 | 通过 |
| SdS 零噪声光学 `cv_geom_opt` 漂移 (r0=3.2) | -- | 最大 2.46% | 非零高阶 Ricci/Lambda 耦合 |
| SdS 零噪声光学 `cv_geom_opt` 漂移 (r0=4.0) | -- | 最大 1.61% | 非零高阶 Ricci/Lambda 耦合 |
| RN 精确有效系数 `c_Q` | -- | 1.296 (R²=0.9999) | 位于纯 Weyl 1 与全黎曼 4/3 之间 |
| RN 生产分析理论曲线 | -- | `c_Q=1.0 / 1.296 / 4/3` 三条过原点拟合 | 已接入汇总与报告，等待 8-seed 数据判定 |
| SdS 3-seed pilot `Delta_Weyl` 展宽 | -- | 1.577 | 功效不足，未证实 Ricci 免疫 |
| RN 3-seed pilot corr(`Delta_Weyl`, W) | -- | -0.0334 (R²=0.00111) | 未建立可靠 Weyl 追踪 |
| 弱波 Mink 零假阳性 (raw/projected/GLS/I2) | -- | True | 所有 n 档通过 |
| 弱波 naive 线性 K=8 预算 | 8.978e4 | **DEPRECATED_OVER_OPTIMISTIC** | 忽略平方根正交底 |
| 弱波诚实预算 A (v1 已发表) | 单 2.235e6 / K=8 1.883e6 | 当前复算 1.199e6 / 1.190e6 | 差异来自拟合样本，不是公式 |
| 弱波诚实预算 B (正交校正 dipole) | -- | 单 2.494e5 / K=8 6.279e5 | 20x64 无撒点检查 + 实测吻合 |
| 弱波诚实预算 C (无偏 Delta_I2) | -- | 单 2.087e5 / K=8 5.669e5 | 实测斜率 3.099 +/- 0.05167 |
| 弱波正交模型 vs 实测 | -- | z=-0.1275 (omega=0.35), z=0.2776 (omega=0.50) | 均在 2sigma 内一致 |
| 弱波低幅 SNR (`omega=0.35/0.50`) | -- | raw 0.250 / 1.82 | 现有统计样本均低于 3sigma |
| 弱波 `--detect-omega 0.50` smoke | -- | 2/2 checkpoints 落盘并成功 resume | 仅接口验证，不宣称 3sigma |
| Schwarzschild 16-seed `p_cont` (raw / denoised / Delta_I2) | v1 4-seed `2.543 / 2.825 / 2.715` | `2.444 / 2.884 / 2.848` | 16/16 seeds；CI 宽度收窄至 v1 的 `45.0% / 59.8% / 60.5%` |
| Schwarzschild 16-seed 95% CI | v1 三口径均覆盖 3.0 | raw `[1.977, 2.772]` 不覆盖；denoised `[2.152, 3.452]`、Delta_I2 `[2.132, 3.402]` 覆盖 | 不得宣称 raw 已收敛到 cubic |

## 文件索引

### 代码与测试

- `src/v2_weyl_probes.py`
- `src/v2_spherical_metrics.py`
- `src/v2_mixed_curvature.py`
- `scripts/v2_v7_profile.py`
- `scripts/v2_v7_regression.py`
- `scripts/v2_render_reports.py`
- `scripts/v2_schwarzschild_continuum.py`
- `scripts/v2_schwarzschild_summary.py`
- `scripts/v2_mixed_curvature_audit.py`
- `scripts/v2_weak_wave_variance.py`
- `scripts/v2_render_step2_report.py`
- `scripts/v2_make_figures_and_tables.py`
- `scripts/v2_run_prod_queue.ps1`
- `tests/test_v2_weyl_probes.py`
- `tests/test_v2_mixed_curvature.py`

### 报告、图表与表格

- `v2_reports/step1_bench.md`
- `v2_reports/step1_accel_and_schwarzschild.md`
- `v2_reports/step2_mixed_curvature_and_weak_wave.md`
- `v2_reports/step2b_code_audit.md`
- `v2_reports/V2_PROGRESS.md`
- `v2_reports/HANDOFF_TO_ANTIGRAVITY.md`
- `v2_reports/figures/fig_v2_optical_nonvacuum.{pdf,png}`
- `v2_reports/figures/fig_v2_weak_wave_closure.{pdf,png}`
- `v2_reports/figures/fig_v2_schwarzschild_16seed.{pdf,png}`
- `v2_reports/tables/v2_optical_nonvacuum.tex`
- `v2_reports/tables/v2_weak_wave_budget.tex`
- `v2_reports/tables/v2_schwarzschild_seed_comparison.tex`

### 本地数据（不入库）

- `v2_outputs/v7_profile/`
- `v2_outputs/v7_regression/`
- `v2_outputs/mixed_curvature/`（pilot）
- `v2_outputs/mixed_curvature_prod/`（88/88 Standard `10k/2k` 已完结，`summary.json` 已落盘）
- `v2_outputs/weak_wave_v2/`
- `v2_outputs/weak_wave_detect/`（24/24 `omega=0.50` 生产检测已完结）
- `v2_outputs/colab_a100/`（A100 一轮 `weak_wave_a100` 114/114 + 二轮 `weak_wave_a100_sprint30k` 72/72 + 二轮 `mixed_curvature_high` 88/88 均已校验合入）
- `v2_outputs/schwarzschild_continuum/`（16/16 seeds 已完成；后续仍**只读，严禁接管或写入**）

## 生产队列状态（已全部完结）

本地 + Colab A100 一轮/二轮全部生产任务已完结并通过 6 项反幻觉交叉审计与 29/29 `unittest`；所有 `PENDING` 占位项已清零。

## 复现与校验命令

```powershell
$env:PYTHONPATH = (Get-Location).Path
& "D:\miniconda\envs\causet\python.exe" -m unittest discover -s tests -p "test_*.py" -v
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_mixed_curvature_audit.py --optical-only
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_mixed_curvature_audit.py --preset production --smoke
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_weak_wave_variance.py
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_render_step2_report.py
& "D:\miniconda\envs\causet\python.exe" -u scripts\v2_make_figures_and_tables.py
```

## 跨 Agent 交接状态

- 当前分支：`v2-upgrade`；`main` 仍为 `ab28873e58f9999bf385e05f6af87c503f8b55a5`。
- Task 2.2c 的代码、审计、报告、出版图表/表格、一键队列与交接文档均已就绪。
- **Stage B 已全部闭环（170 / 200）**：16-seed Schwarzschild、8-seed SdS/RN（Standard `10k/2k` + Tier High `20k/4k`）、24 菱形弱波与 A100 二轮 `sprint30k`（`omega=0.50` 实测 `4.454σ / 4.190σ` 过 $3\sigma$）均已定稿入档，6 项反幻觉自检全部通过。
- 等待用户在【人工确认闸门 2】确认后进入【阶段 C】修改 `paper/main.tex`。
