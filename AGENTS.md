# CausetKernel — Agent Instructions

1. **数学保真**：严禁擅自修改指令或已有代码中的数学公式、系数、正负号或物理定义。
2. **计算执行**：默认在 PyTorch CUDA 上使用向量化/矩阵运算执行；严禁对节点对写纯 Python 双重循环；显存峰值严格控制在 10GB 以内。
3. **数值精度**：用矩阵乘法计算整数区间计数时必须显式关闭 TF32（`torch.backends.cuda.matmul.allow_tf32 = False`）；几何、谱与量子核计算统一使用 FP64。
4. **可复现与输出**：所有实验固定随机种子；原始 JSON 数据与 300 DPI 图片输出到 `results/<experiment_name>/`，同时在终端打印汇总表，并保证所有指标有限（无 NaN/Inf）。
5. **纯组合探针**：特征提取器只允许接收布尔因果矩阵 `D`；坐标仅用于事后偏振轴还原校验，绝不传入任何特征提取器。
6. **代码风格**：保持代码极简扁平，不写任何 Web/UI 样板代码。
7. **战报归档（从 Exp 08 起强制）**：每次实验完成后，必须由脚本直接读取对应 `results/.../summary.json`，自动生成完整、结构化的 Markdown 战报 `reports/expXX_<slug>_report.md`；战报必须与代码、JSON、300 DPI 图片、`RESEARCH_LOG.md` 一起 `git add`、`git commit`，并按授权同步 `git push`。Exp 08 同时保留兼容文件名 `reports/exp08_report.md` 与规范文件名 `reports/exp08_einstein_petrov_report.md`。
8. **战报表格防错硬红线**：战报中的所有数据表必须由脚本从 finalized `summary.json` 程序化生成，严禁人工抄写或编造字段；表格单元格禁止用未转义 `|` 表示绝对值，必须写成 `abs(corr(v1, y_W))`，或由统一表格函数转义为 `\|`。每份战报固定包含：实验摘要与审计闸门、全部核心数据表（完整列与明确精度）、实事求是的物理诊断、耗时/显存峰值、产物文件路径。统一生成入口为 `scripts/generate_reports.py`。
