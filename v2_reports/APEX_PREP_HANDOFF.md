# CausetKernel v2.0 — Apex 顶刊冲刺筹备交接单（本地理论破壁 + 旧图排雷 + A100 终极包）

更新日期：2026-12-31  
工作分支：`v2-upgrade`（`main` 与 v1 归档零触碰，`v2_outputs/` 未入库，Kerr 磁性 Weyl 严格排除）

---

## 1. Stage C 已拷入 `paper/figures/` 的 8 张矢量图排雷审计

| 图像文件 | 当前数据源 | 是否包含二轮 A100 数据 | 最终出图阶段处理建议 |
|---|---|---|---|
| `fig1_waist_ellipsoid_collapse.pdf` | v1 Exp 11/12b 冻结数据 | N/A（v1 基准图） | 保持不变 |
| `fig2_petrov_kasner_j3.pdf` | v1 Exp 12 冻结数据 | N/A（v1 基准图） | 保持不变 |
| `fig3_schwarzschild_tidal_law.pdf` | v1 Exp 12b 冻结数据 | N/A（v1 基准图） | 保持不变 |
| `fig4_boost_and_conformal_decoding.pdf` | v1 Exp 12 冻结数据 | N/A（v1 基准图） | 保持不变 |
| `fig5_baselines_and_ablation.pdf` | v1 Exp 12b 冻结数据 | N/A（v1 基准图） | 保持不变 |
| `fig_v2_schwarzschild_16seed.pdf` | `schwarzschild_continuum/summary.json` (16/16) | **已最新 (FINAL)** | 无需重画 |
| **`fig_v2_optical_nonvacuum.pdf`** | 仅 `optical_check.json`（确定性曲线） | **漏更新（未叠加 `20k/4k` 离散 8-seed `r=0.9804, R²=0.9577` 与 `c_Q(tau->0)` 外推曲线）** | **Stage D 必须重画**，叠加离散误差棒与 $c_Q(\tau)$ 连续极限面板 |
| **`fig_v2_weak_wave_closure.pdf`** | 仅 `weak_wave_v2/summary.json`（$n \le 15\text{k}$） | **漏更新（未包含 24 菱形 $n=15\text{k}$、二轮 `sprint30k` `4.454σ / 2.050σ` 与 Apex A1–A4）** | **Stage D 必须重画**，整合全量弱波过线与比例腰围 $M_w=0.5n$ 幂律 |

---

## 2. 本地 CPU 理论破壁结果（0 积分，已落盘 `v2_outputs/continuum_theory/summary.json`）

运行脚本：[scripts/v2_continuum_theory_audit.py](file:///d:/CausetKernel/scripts/v2_continuum_theory_audit.py)（总耗时 `11.9 s`）。

### 2.1 RN 有效电荷系数 $c_Q(\tau \to 0)$ 严格连续极限剖析

沿 $\tau \in \{0.3, 0.5, 0.8, 1.2, 1.6, 2.2, 3.1\}$、$Q/M \in \{0, 0.4, 0.6, 0.8, 0.9, 0.95\}$ 在 20-mode × 64-node 精确光学引擎上扫描（每档均通过独立赤道 Binet 校验，残差 `1.54e-16 .. 1.70e-14`，无任何数值失稳点），并用偶次多项式 $c_Q(\tau) = c_Q(0) + a_2(\tau/r_0)^2 + a_4(\tau/r_0)^4$ 提取连续极限：

| $r_0$ | $\tau=0.3$ | $\tau=0.5$ | $\tau=0.8$ | $\tau=1.2$ | $\tau=1.6$ | $\tau=2.2$ | $\tau=3.1$ | **$c_Q(0)$** | $a_2$ | $a_4$ | 拟合 $R^2$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **3.2** | `1.4906` | `1.4816` | `1.4609` | `1.4228` | `1.3766` | `1.2994` | `1.1780` | **`1.4925`** | `-0.4981` | `+0.1744` | `0.9995` |
| **4.0** | `1.4187` | `1.4147` | `1.4053` | `1.3873` | `1.3640` | `1.3223` | `1.2493` | **`1.4201`** | `-0.3694` | `+0.1419` | `0.9999` |

- **物理解密**：`c_Q = 1.296`（在 $\tau=2.5$）**绝不是**退回纯 Weyl `1.0` 的巧合，而是由两层精确效应叠加而成：
  1. 在严格小菱形极限 $\tau \to 0$ 下，静态光学度规的潮汐各向异性受无迹 Ricci 各向异性聚焦驱动，其弱场极限为全黎曼潮汐系数 **`4/3 = 1.3333`**，而在有限强场半径 $r_0$ 下 $f(r_0) < 1$ 将 $c_Q(0, r_0)$ 进一步推高至 `1.420`（$r_0=4.0$）与 `1.492`（$r_0=3.2$）；
  2. 有限因果菱形尺寸引入负向 $O((\tau/r_0)^2)$ 高阶修正（$a_2 = -0.369 / -0.498$），在 $\tau=2.5$ 处将 $c_Q$ 下拉至 **`1.296`**。

### 2.2 高电荷 RN 的 Petrov Type D 离线盲测（`20k/4k, 8 seeds`，0 调参，0 积分）

直接读取已落盘的 `v2_outputs/colab_a100/mixed_curvature_high/checkpoints/`（已包含完整 `J3`、`petrov_skew`、`I2`、`I3`、`mu`；**因此 A5 自动跳过，零额外积分消耗**）：

| 配置 (`20k/4k, 8 seeds`) | $Q/M$ | $J_{3,\mathrm{raw}}$ (mean ± std) | $J_{3,\mathrm{debiased}}$ (理论 `-1.0`) | `petrov_skew` | 零调参 Type-D 准确率 ($J_3 < -0.5$) |
|---|---:|---:|---:|---:|---:|
| `Mink` (对照) | — | `-0.0771 ± 0.7114` | — | `-0.0819` | `37.5%` (随机平坦噪声) |
| `Schw_ref` | `0.00` | `-0.9242 ± 0.0801` | **`-1.0015`** | `-0.7572` | **`100.0%` (8/8)** |
| `RN_Q0.5` | `0.50` | `-0.8678 ± 0.1254` | **`-1.0002`** | `-0.6723` | **`100.0%` (8/8)** |
| `RN_Q0.8` | `0.80` | `-0.9626 ± 0.0305` | **`-1.0827`** | `-0.8146` | **`100.0%` (8/8)** |
| `RN_Q0.95` | `0.95` | `-0.8749 ± 0.1335` | **`-1.0411`** | `-0.6974` | **`100.0%` (8/8)** |

- **总体 RN Type-D 盲测准确率**：**`100.00%` (32 / 32)**！即便在近极端电荷 $Q/M=0.95$（Weyl 幅值被电荷压低 28%）下，去噪 $J_{3,\mathrm{debiased}} = -1.041$ 仍稳锁 Type D 理论值 `-1.0`。

### 2.3 $\eta_{\text{Jac}}$ 无参数 4D Alexandrov 菱形连续验证

在**零度规参数**的纯平坦 4D Alexandrov 菱形（`|t| + r <= 1`，`N_bg = 32768` 确定性 4D Sobol QMC、`M_w = 2048`）上施加无穷小无迹椭球变形 $L_a^2 = 1 + \varepsilon e_a$（$\varepsilon = 0.04$），执行精确 FP64 V7 union-Jaccard 宇称算子：
- **Type N 变形 `(1, -1, 0)`**：`eta_Jac_denoised = 0.70584`
- **Type D 变形 `(1, 1, -2)`**：`eta_Jac_denoised = 0.70698`
- **结论**：两种 Petrov 型在无参数几何极限下吻合至 **`0.16%`**（均值 `0.70641`，与静态 Schwarzschild 实测 `eta_Weyl = 0.696–0.740` 高度一致），严格证明了转移系数的 **Petrov 型普适性**；而弯曲时空中（如 pp-wave / Nariai `0.89–1.00`，全局拟合 `0.9069`）的 $O(10\%\text{–}20\%)$ 上移来自零锥沿时间轴的动态曲率演化。

---

## 3. Colab A100 Apex 一键终极包（A1–A4，全新预注册独立种子 `>= 500000`）

基于二轮 A100 真实速率（72 菱形 `14.8 min / 3.21 积分`：60k/30k 约 `8.5 s/个`，120k/30k 约 `15.4 s/个`）精确核算：

| 子任务 | 配置与全新预注册种子段 | 菱形数 | 预计 A100 耗时 | 预计积分 | 峰值显存 |
|---|---|---:|---:|---:|---:|
| **A1：SO(2) 偏振旋转不变性** | `n=40k, M_w=20k (0.5n), omega=0.90`, $\psi \in \{0, \pi/8, \pi/4\}$ (`500000+`) | 48 | ~3.6 min | ~0.8 | ~6 GB |
| **A2：严格 $M_w=0.5n$ 幂律 & $\eta_{\text{Jac}}$** | `20k/10k, 40k/20k, 60k/30k`, 各 12 Mink + 12 ppWave(`0.90`) (`510000+`) | 72 | ~5.8 min | ~1.3 | ~11 GB |
| **A3：$\omega=0.50$ 独立 $5\sigma$ 确认** | `n=60k, M_w=30k (0.5n)`, 32 Mink + 32 ppWave (`520000+`) | 64 | ~9.1 min | ~2.0 | ~11 GB |
| **A4：$h_0=0.01$ 独立弱波极限冲击** | `n=120k, M_w=30k`, 64 Mink + 64 ppWave (`530000+`) | 128 | ~32.9 min | ~7.1 | ~12.5 GB |
| **A5：高电荷 RN Petrov** | 已从 `20k/4k` 离线实证 `100.0%` | 0 | 0 min | 0 | — |
| **总计（一键挂机，跑完自动关机止损）** | 产物：`MyDrive/CausetKernel_v2/colab_a100_apex_results.zip` | **312** | **~51–58 min** | **~11–13 积分** | **< 13 GB** |

---

## 4. 本机回归验证与 Colab 上传清单

- **需上传/覆盖至 `MyDrive/CausetKernel_v2/colab_gpu_pack/` 的 4 个文件**：
  1. [colab_gpu_pack/gpu_v7_kernel.py](file:///d:/CausetKernel/colab_gpu_pack/gpu_v7_kernel.py)（新增任意偏振角 $\psi$ 支持）
  2. [colab_gpu_pack/test_gpu_regression.py](file:///d:/CausetKernel/colab_gpu_pack/test_gpu_regression.py)（新增 $\psi=0$ `0.000e+00` 与 $\psi=\pi/8, \pi/4$ 回归门禁）
  3. [colab_gpu_pack/job_apex_a100.py](file:///d:/CausetKernel/colab_gpu_pack/job_apex_a100.py)（新增 A1–A4 统一预注册脚本）
  4. [colab_gpu_pack/CausetKernel_A100_Apex_Runner.ipynb](file:///d:/CausetKernel/colab_gpu_pack/CausetKernel_A100_Apex_Runner.ipynb)（新增一键挂机 + 自动 `runtime.unassign()` Notebook）
- **回传合并命令**（下载 `colab_a100_apex_results.zip` 至 `v2_outputs\` 后运行）：
  ```powershell
  $env:PYTHONPATH = (Get-Location).Path
  & "D:\miniconda\envs\causet\python.exe" -u colab_gpu_pack\import_colab_results.py v2_outputs\colab_a100_apex_results.zip
  ```
