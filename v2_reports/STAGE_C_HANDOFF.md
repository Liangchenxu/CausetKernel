# CausetKernel v2.0 — Stage C 论文改写与全量对账交接单（供外部顾问审阅）

更新日期：2026-12-31  
工作分支：`v2-upgrade`（`main` 分支 `ab28873` 与 v1 归档数据零触碰；`v2_outputs/` 未入库）  
当前总进度：**`185 / 200`**（Stage C 完成，停在【人工确认闸门 3】，待审阅确认后进入 Stage D 终审与 arXiv/Overleaf 投稿打包）

---

## 1. 论文改写总览与章节映射

所有 v2.0 新增与更新数值均由 [v2_build_paper_macros.py](file:///d:/CausetKernel/scripts/v2_build_paper_macros.py) 直接从 Stage B 封口 JSON 程序化生成至纯 ASCII 宏文件 [paper/v2_verified_values.tex](file:///d:/CausetKernel/paper/v2_verified_values.tex)（共 **75 个 `\Vtwo...` 宏，75/75 全部在 `paper/main.tex` 中被引用，0 手工抄写**），同时完整保留 v1 [paper/verified_values.tex](file:///d:/CausetKernel/paper/verified_values.tex) 以保障 v1 既有历史实验零漂移。

| 论文位置 | 改动内容 | 核心依据 / 新增图表 |
|---|---|---|
| Preamble (`paper/main.tex`) | 新增 `\input{v2_verified_values}`，日期更新至 `December 31, 2026` | 75 个 JSON 驱动纯 ASCII 宏 |
| **Abstract** | 全面升级至 v2.0：16-seed Schwarzschild（raw 排除 3.0，两去噪排除 2.0 且覆盖 3.0）、SdS/RN 光学与 8-seed `20k/4k` 离散验证、弱引力波诚实预算 B/C（SNR=3）及三组实测（24 菱形 $n=15\text{k}$、$n=60\text{k}/M_w=30\text{k}$ 双破 $3\sigma$、$h_0=0.01 @ 120\text{k}$ 过 95% CI 未破 $3\sigma$） | 全部 4-seed 与旧单口径表述清零 |
| **Sec. 1 Introduction** | 更新弱波/Bombelli 比较段落（并列 v1 原口径与 v2 正交/$\Delta I_2$ 诚实预算 B/C），贡献列表补入 16-seed Schwarzschild、非真空 SdS/RN 耦合（$c_Q=1.296$）及明确将 Kerr $B_{ab}$ 留给 Paper 2 | 严格遵循学术诚信边界 |
| **Sec. 4.2 Optical Solver & Binet Audit** | 补入通用静态球对称度规 $f(r)=1-2M/r+Q^2/r^2-\Lambda r^2/3$、外视界安全边际 $r_{\min}-r_+>0.05M$、独立赤道 Binet 误差（SdS `9.808e-16`、RN `1.330e-15`）及每档 17,600 次边界抽检 0 违背 | `v2_outputs/mixed_curvature_prod/summary.json` |
| **Sec. 5.3 Schwarzschild Continuum** | 在保留 v1 4-seed 冻结对照的基础上，正式引入 **16-seed** 连续极限闭环，突出 raw 漏出 3.0 而两去噪同步排除 2.0 并覆盖 3.0 的物理必要性 | 新增 `fig_v2_schwarzschild_16seed.pdf` (`\ref{fig:schw-v2}`) 与 `tables/v2_schwarzschild_seed_comparison.tex` (`\ref{tab:v2-schw-seeds}`) |
| **Sec. 5.4 Non-Vacuum SdS & RN**（新增独立小节） | 完整呈现确定性光学机制（SdS 漂移 `1.61%–2.46%`，RN $c_Q=1.296, R^2=0.9999$，各向异性无迹 Ricci $R_{\mu\nu}k^\mu k^\nu\ne 0$ 聚焦）与 8-seed 离散验证（主报 Tier High `20k/4k` 并对照 Standard `10k/2k` 收敛趋势；如实说明自由 $c_Q$ 95% CI 紧贴 `1.0` 但仍覆盖 `1.296` 与 `4/3`） | 新增 `fig_v2_optical_nonvacuum.pdf` (`\ref{fig:nonvacuum}`) 与 `tables/v2_optical_nonvacuum.tex` (`\ref{tab:v2-optical-sds}`, `\ref{tab:v2-optical-rn}`) |
| **Sec. 5.5 Weak-Wave Quadrature & Large-$n$ Detection**（新增独立小节） | 给出正交底公式 Eq.~\eqref{eq:quadrature}、诚实预算 B/C（SNR=3, $h_0=0.01$）、$\gamma>0.5$ 单大菱形优势、v1 异质基线归因；严格隔离三套时钟/腰围实测（本地 24 菱形 $\tau^{\mathrm{chain}}$；A100 二轮 `sprint30k` $\tau^{\mathrm{vol}}, M_w=30\text{k}$；A100 一轮 `M_w=12k` 平台诊断 + $\tau^{\mathrm{vol}}$ vs $\tau^{\mathrm{chain}}$ `0.632%` 差异） | 新增 `fig_v2_weak_wave_closure.pdf` (`\ref{fig:weakwave}`) 与 `tables/v2_weak_wave_budget.tex` (`\ref{tab:v2-weak-budget}`) |
| **Sec. 6 Discussion & Limitations** | 同步更新弱波、非真空 Ricci 耦合、16-seed Schwarzschild、比例腰围 $M_w\propto n$ 要求、$\tau^{\mathrm{vol}}$ vs $\tau^{\mathrm{chain}}$ 隔离，以及明确将 Kerr 磁性 Weyl $B_{ab}$ 列入 Paper 2 展望 | 零过时 pilot/4-seed 话术 |
| **Sec. 7 Conclusion** & **RELEASE_COPY.txt** | 全量同步至 v2.0.0 终稿口径（纯英文、纯 ASCII，8 张矢量图） | [paper/RELEASE_COPY.txt](file:///d:/CausetKernel/paper/RELEASE_COPY.txt) |

---

## 2. 论文正文 vs 原始 JSON 逐项数值对账表（0 误差）

| 模块 / 指标 | LaTeX 宏名 | 论文渲染值 | 原始 JSON 实测值 | 核对状态 |
|---|---|---|---|---|
| Schwarzschild 16-seed raw $p_{\mathrm{cont}}$ | `\VtwoSchwRawP` / `[Low,High]` | `2.444 [1.977, 2.772]` (比 `0.4502`) | `2.444 [1.977, 2.772]` (排除 3.0) | 一致 |
| Schwarzschild 16-seed $\Delta_{\mathrm{amp}}$ | `\VtwoSchwAmpP` / `[Low,High]` | `2.884 [2.152, 3.452]` (比 `0.5984`) | `2.884 [2.152, 3.452]` (排除 2.0 覆盖 3.0) | 一致 |
| Schwarzschild 16-seed $\Delta_{I_2,\mathrm{cont}}$ | `\VtwoSchwITwoP` / `[Low,High]` | `2.848 [2.132, 3.402]` (比 `0.6052`) | `2.848 [2.132, 3.402]` (排除 2.0 覆盖 3.0) | 一致 |
| SdS 确定性光学最大 $\Lambda$ 漂移 | `\VtwoSdsDriftSmall` / `Large` | `1.61%` (`r0=4.0`) / `2.46%` (`r0=3.2`) | `0.01609` / `0.02463` | 一致 |
| RN 确定性光学有效系数 $c_Q$ | `\VtwoRnOptCq` / `Rtwo` | `1.296` (`R²=0.9999`, vs `0.9843` / `0.9996`) | `1.2961` (`R²=0.999885`) | 一致 |
| 非真空 Binet BVP 最大相对误差 | `\VtwoNonvacBinetSds` / `Rn` | `9.808e-16` / `1.330e-15` | `9.808e-16` / `1.330e-15` | 一致 |
| SdS 8-seed 离散展宽（Standard / High） | `\VtwoSdsStdSpread` / `HighSpread` | `6.889%` / `6.204%` | `0.06889` / `0.06204` | 一致 |
| RN 8-seed Tier High (`20k/4k`) 拟合 | `\VtwoRnHighR` / `OptRtwo` / `CqFree` | `r=0.9804`, 过原点 `R²=0.9577` (`1.296` 最优, nRMSE `0.03353`), 自由 `c_Q=1.233 [0.991, 1.456]` | 同左（vs `1.0`: `0.9155`; `4/3`: `0.9520`） | 一致 |
| RN 8-seed Standard (`10k/2k`) 对照 | `\VtwoRnStdR` / `OptRtwo` / `CqFree` | `r=0.9572`, 过原点 `R²=0.913` (`1.296` 最优), 自由 `c_Q=1.235 [0.763, 1.65]` | 同左（vs `1.0`: `0.8721`; `4/3`: `0.9077`） | 一致 |
| 弱波诚实预算 B（正交校正, SNR=3, $h_0=0.01$） | `\VtwoBudgetBSingle` / `Total` | 单 `2.494e5` / $K=8$ `6.279e5` | `2.494e5` / `6.279e5` | 一致 |
| 弱波诚实预算 C（无偏 $\Delta I_2$, SNR=3, $h_0=0.01$） | `\VtwoBudgetCSingle` / `Total` | 单 `2.087e5` / $K=8$ `5.669e5` (斜率 `3.099 ± 0.05167`) | `2.087e5` / `5.669e5` | 一致 |
| 正交模型验证 $z$ 分数（$\Omega=0.35 / 0.50$） | `\VtwoQuadZLow` / `High` | `-0.1275` / `0.2776` | `-0.1275` / `0.2776` | 一致 |
| 本地 24 菱形 $n=15\text{k}, \Omega=0.50$ ($\tau^{\mathrm{chain}}$) | `\VtwoDetRawSnr` / `Proj` / `Gls` | `1.906` / `2.023` / `1.983`（均未破 $3\sigma$） | `1.906` / `2.023` / `1.983` | 一致 |
| A100 二轮 $\Omega=0.50 @ 60\text{k}, M_w=30\text{k}$ ($\tau^{\mathrm{vol}}$) | `\VtwoSprintOmegaRawSnr` / `ITwoSnr` | raw `4.454` (`[0.004523, 0.01162]`) / $\Delta I_2$ `4.19` (`[4.542e-4, 1.293e-3]`)（双破 $3\sigma$，未破 $5\sigma$） | `4.4538` / `4.1905` | 一致 |
| A100 二轮 $h_0=0.01 @ 120\text{k}, M_w=30\text{k}$ ($\tau^{\mathrm{vol}}$) | `\VtwoSprintHzRawSnr` / `ITwoSnr` | raw `2.05` (`[1.804e-4, 0.005564]`, 过 95% CI) / $\Delta I_2$ `1.941` (`[-1.064e-7, 4.935e-4]`, 未破 $3\sigma$) | `2.0496` / `1.9410` | 一致 |
| A100 一轮 `M_w=12k` 平台诊断 | `\VtwoPlatFortyDip` / `FortyFullDip` | `40k..200k` `0.02034 -> 0.01659`；`40k/20k` 骤降至 `0.01337`（`I2`: `0.001339 -> 5.919e-4`） | 同左 | 一致 |

---

## 3. 图表与 LaTeX 文件路径映射

- **矢量图（共 8 张，全部位于 `paper/figures/`）**：
  - 原有 5 张：`fig1_waist_ellipsoid_collapse.pdf`、`fig2_petrov_kasner_j3.pdf`、`fig3_schwarzschild_tidal_law.pdf`、`fig4_boost_and_conformal_decoding.pdf`、`fig5_baselines_and_ablation.pdf`
  - 新增 3 张 v2 矢量图：`fig_v2_schwarzschild_16seed.pdf`、`fig_v2_optical_nonvacuum.pdf`、`fig_v2_weak_wave_closure.pdf`（含对应 300 DPI `.png`）
- **嵌入式 LaTeX 表格（`paper/tables/`）**：
  - `paper/tables/v2_schwarzschild_seed_comparison.tex`（已修复 `$\Delta_{\mathrm{amp}}$` / `$\Delta I_2$` 转义）
  - `paper/tables/v2_optical_nonvacuum.tex`
  - `paper/tables/v2_weak_wave_budget.tex`
- **新增自动化校验脚本**：
  - [scripts/v2_build_paper_macros.py](file:///d:/CausetKernel/scripts/v2_build_paper_macros.py)：由 JSON 生成 `paper/v2_verified_values.tex`
  - [scripts/v2_verify_manuscript.py](file:///d:/CausetKernel/scripts/v2_verify_manuscript.py)：静态 LaTeX 语法、括号/环境匹配、引用/交叉引用、纯 ASCII 与防幻觉门禁

---

## 4. 编译与静态自检摘要

- **本地 TeX 工具链检查**：本机未安装 `pdflatex` / `latexmk` / `bibtex` / `tectonic`，因此按约定执行全量静态 LaTeX 编译前门禁（[scripts/v2_verify_manuscript.py](file:///d:/CausetKernel/scripts/v2_verify_manuscript.py)），确保上传 Overleaf 一次编过：
  - **纯 ASCII 校验**：7 个核心文本/表格文件（`main.tex`、`verified_values.tex`、`v2_verified_values.tex`、`RELEASE_COPY.txt`、`tables/v2_*.tex`）**0 非 ASCII 字节**；
  - **语法与环境匹配**：大括号 `{}` 与所有 `\begin{...}...\end{...}` 严格配平（0 错误）；
  - **交叉引用与文献**：`53` 个 `\label`、`29` 个 `\ref/\eqref`（**0 未定义 `??`**）、`11` 条 `\cite`（**0 未定义引用**）；
  - **资产与宏完整性**：`8/8` 张矢量图全部存在；`75/75` 个 `\Vtwo...` 宏全部定义且无未定义宏；`paper/tables/v2_*.tex` 文本模式 **0 未转义下划线**；`paper/main.tex` 中 **0 处**出现废弃预算 `8.978e4`；
  - **全量单元测试**：`D:\miniconda\envs\causet\python.exe -m unittest discover -s tests -p "test_*.py"` **29/29 通过（0 跳过）**。

---

## 5. 待外部顾问确认与阶段 D 预告

请审阅本交接单与 [paper/main.tex](file:///d:/CausetKernel/paper/main.tex) 后确认：
1. 是否同意以上全部正文口径与 8 图 3 表的布局安排；
2. 确认后即可进入【阶段 D】：执行毒舌审稿人级全量数字对账审计（输出 `v2_reports/step4_v2_manuscript_audit.md`）、重打包纯 ASCII `paper/arxiv_submission.tar.gz` 与 `paper/overleaf_upload.zip`，推进至 `190 / 200` 并交付 Overleaf 终版编译。
