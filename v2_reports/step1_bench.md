# Task 2.1 Step 1: V7 加速与零漂移回归审计

## 硬件环境

| 项目 | 实测值 |
| --- | --- |
| CPU | 12 logical threads on Windows-10-10.0.19045-SP0 |
| GPU | NVIDIA GeForce RTX 3060 (CC 8.6) |
| GPU memory | 12 GB |
| Python stack | NumPy 2.2.6, SciPy 1.15.3, PyTorch 2.14.1+cu126 |
| CUDA | 12.6 |
| BLAS | scipy-openblas 0.3.29 |
| Numba | False |

## 固定种子 profiling

种子配置：n=10000, seed=128200, ppWave omega=1.215, device=cuda。

| 阶段 | 耗时 (s) | 占总流水线 |
| --- | --- | --- |
| 固定种子撒点 (ppWave, n=10000) | 1.117 | 31.33% |
| V1 密集几何/腰围 (`_exp06_geometry`) | 1.601 | 44.91% |
| 体积时间与半径坐标 | 0.147 | 4.12% |
| 并集布尔矩阵构造 | 0.03104 | 0.87% |
| union-Jaccard 核构造 | 0.09929 | 2.79% |
| FP64 宇称投影 (QR) | 0.07548 | 2.12% |
| top-6 特征分解 (`eigsh`) | 0.4937 | 13.85% |
| Petrov 度量与不变量 | 3.359e-4 | 0.01% |
| V7 总计（分阶段求和） | 2.448 | 68.67% |
| 撒点 + V7 总计 | 3.565 | 100.00% |

热点结论：V1 的首要热点是密集几何/腰围阶段（最长链 DP、WL 规范化排序与拓扑重排），而非 union-Jaccard GEMM 或 FP64 投影。

## v1/v2 加速比

同一 ppWave 因果矩阵，预热后交替运行 3 轮取中位数；pipeline 包含该矩阵撒点与完整 V7 提取。

| 实现 | V7 中位耗时 (s) | 撒点 + V7 (s) |
| --- | --- | --- |
| v1 原版 (direct extractor) | 2.288 | 3.111 |
| v2 exact-sparse geometry | 1.26 | 2.083 |
| 加速比 | 1.815x | 1.493x |

V2 保持 union-Jaccard 除法、FP64 QR 投影与特征分解的运算次序不变，仅把密集几何阶段替换为精确稀疏整数实现。

## 零漂移回归

| 时空 | 种子数 | 腰围不一致 | max rel mu | max rel skew | max rel I2 | max rel I3 | 传递性违背 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mink | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| ppWave | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| KasnerD | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| Nariai | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| Schwarzschild | 2 | 0 | 0 | 0 | 0 | 0 | 0 |

| 时空 | v1 Delta_I2 | v2 Delta_I2 | rel err | v1 Delta_I3 | v2 Delta_I3 | rel err | J3 rel err |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ppWave | 0.03083 | 0.03083 | 0 | 1.656e-4 | 1.656e-4 | 0 | 0 |
| KasnerD | 0.0106 | 0.0106 | 0 | -5.403e-4 | -5.403e-4 | 0 | 0 |
| Nariai | 0.08617 | 0.08617 | 0 | -0.01004 | -0.01004 | 0 | 0 |
| Schwarzschild | 0.004783 | 0.004783 | 0 | -2.406e-4 | -2.406e-4 | 0 | 0 |

- 最大相对误差：`0`，门槛 `< 1e-13`；通过=True。
- 腰围索引不一致数：`0`；弯曲时空传递性违背总数：`0`。
- CPU 自动回退（n=600）：最大相对误差 `0`。
- 独立 Binet BVP 审计（冻结 Exp 12 读数）：最大相对误差 `4.103e-16`。

## 新增实现

- `src/v2_weyl_probes.py`: exact sparse geometry + unchanged FP64 spectral core。
- `scripts/v2_v7_profile.py`: 固定种子阶段 profiling。
- `scripts/v2_v7_regression.py`: v1/v2 数值回归与加速比审计。
- `tests/test_v2_weyl_probes.py`: 稀疏几何与 CPU 回退回归测试。
