# CausetKernel v2.0 — Google Colab A100 傻瓜式操作指南

本包 (`colab_gpu_pack/`) 为完全自包含的 PyTorch CUDA FP64 加速包（显式关闭 TF32，显存峰值稳控在 25 GB 以内），用于在 Google Colab A100 40GB 上以极低积分消耗完成：
1. **Job 2（几分钟收尾本地队列）**：承接本地已落盘的 54 条 `mixed_curvature_prod` 检查点，补跑剩余 34 条完成 8-seed SdS/RN 正式生产表（可选一键升级 Tier High `20k/4k`）；
2. **Job 1（论文 v2.0 核心王牌）**：弱引力波超大 $n$（$40\text{k}\text{–}200\text{k}$）噪声底标度律、$\omega=0.50/0.35$ 过线与 $h_0=0.01$ 直测。

---

## 第一步：上传文件到 Google Drive

在你的 Google Drive 根目录新建文件夹 `CausetKernel_v2/`，按以下结构上传：

```text
MyDrive/CausetKernel_v2/
├── colab_gpu_pack/                                   <-- 直接上传整个本地 colab_gpu_pack/ 文件夹
└── colab_outputs/
    └── mixed_curvature_prod/
        └── checkpoints/                              <-- 把本地 v2_outputs/mixed_curvature_prod/checkpoints/*.json (54个文件) 拷进来
```

> **提示**：上传本地 54 个检查点只需几秒钟（每个仅 ~2 KB，总共 ~120 KB），可立刻省掉 60% 的 Job 2 积分！

---

## 第二步：在 Colab 打开 Notebook 并切到 A100

1. 在 Google Drive 中右键 `CausetKernel_v2/colab_gpu_pack/CausetKernel_A100_Runner.ipynb` → **使用 Google Colaboratory 打开**。
2. 菜单栏点击 **代码执行程序 (Runtime) → 更改运行时类型 (Change runtime type)**：
   - 硬件加速器选择 **A100 GPU**（40GB 显存，原生 FP64 算力是 RTX 3060 的 ~48 倍）。

---

## 第三步：按顺序运行 Cell 1 → Cell 5

| Cell | 内容 | 预计耗时 (A100) | 预计扣分 (Compute Units) |
|---|---|---:|---:|
| **Cell 1** | 挂载 Google Drive + 确认 GPU 为 A100 | < 15 秒 | ~0 |
| **Cell 2** | 零漂移 FP64 回归门禁（`< 1e-13` 不通过立刻报错中止） | < 30 秒 | ~0.1 |
| **Cell 3** | **Job 2 Tier Standard**（补跑 34 条 SdS/RN；默认 `RUN_TIER_HIGH = False`） | **5–10 分钟** | **1–2 积分** |
| **Cell 4** | **Job 1**（`40k–200k` 弱引力波标度律 + $\omega=0.50/0.35$ + $h_0=0.01$） | **35–55 分钟** | **8–12 积分** |
| **Cell 5** | 自动打包 `MyDrive/CausetKernel_v2/colab_a100_results.zip` | < 10 秒 | ~0 |

- 若想冲刺高密度 RN 曲线（`N_bg=20000, M_w=4000, 8 seeds`），在 Cell 3 把 `RUN_TIER_HIGH = True`（额外约 30–50 分钟 / 7–11 积分）。
- **断连续跑**：所有样本均为逐条原子落盘到 Google Drive。如果 Colab 意外断连，重新连接 A100 后直接重新运行对应 Cell，会自动跳过已完成检查点无缝续跑，绝不重复算。

---

## 第四步：拖回本地并一键合入触发【阶段 B】

1. 从 Google Drive 下载 `MyDrive/CausetKernel_v2/colab_a100_results.zip` 到本机（例如 `D:\CausetKernel\v2_outputs\colab_a100_results.zip`）。
2. 在本地 PowerShell（`D:\CausetKernel`）运行一键校验与合入脚本：

```powershell
$env:PYTHONPATH = (Get-Location).Path
& "D:\miniconda\envs\causet\python.exe" -u colab_gpu_pack\import_colab_results.py v2_outputs\colab_a100_results.zip --run-stage-b
```

脚本会自动校验全部 JSON 无 NaN/Inf 且 0 边界违背，合入 `v2_outputs/mixed_curvature_prod/` 和 `v2_outputs/colab_a100/`，并自动重算 8-seed `summary.json`、渲染报告与出版级图表/表格。完成后告诉我“Colab 数据已合入”，我立刻完成【阶段 B】Go/No-Go 裁决！
