# PTB-XL ECG 多标签分类

基于 PTB-XL v1.0.3（100 Hz）12 导联心电图的五类诊断超类多标签分类。
标签顺序在全项目固定为：

```text
NORM, MI, STTC, CD, HYP
```

> 本 README 是提交代码的唯一入口。所有最终数字以 `outputs/final/` 为准，数据产物在
> `outputs/data/`，对比实验产物在 `outputs/experiments/`，图表在 `outputs/figures/`。

## 项目结构

```text
.
├── src/                          # 核心代码
│   ├── label_mapping.py          # 周硕：SCP 代码 -> 五类超类标签（唯一标签定义）
│   ├── normalization.py          # 周硕：波形读取与训练集归一化
│   ├── stats.py                  # 周硕：划分、患者泄漏检查、标签统计与共现
│   ├── dataset.py                # 周硕：PyTorch Dataset / DataLoader / 波形缓存
│   ├── plots.py                  # 周硕：标签分布图与共现热力图
│   ├── models/                   # 王恒：CNN1D / ECGResNet1D / InceptionTime / MoE
│   ├── pipeline/                 # 王恒：训练侧数据适配层（复用周硕的标签/划分/归一化）
│   └── utils.py                  # 王恒：EMA、多标签指标、日志与曲线
├── scripts/                      # 全部入口脚本（均在仓库根目录运行）
│   ├── prepare_data.py           # 周硕：生成标签、划分、统计、抽查与归一化
│   ├── selfcheck.py              # 周硕：数据产物自检
│   ├── build_cache.py            # 周硕：可选，构建波形缓存
│   ├── train.py                  # 王恒：训练入口
│   ├── verify_checkpoint.py      # 王恒：checkpoint 复现自检
│   ├── make_figures.py / collect_results.py / make_summary.py
│   ├── ensemble.py / greedy_ensemble.py / tta.py / accuracy_eval.py / finetune_ecgfounder.py
│   ├── evaluate.py               # 万晶宇：最终评估、阈值选择、混淆矩阵、错误案例
│   ├── build_report.py / build_ppt.py   # 万晶宇：生成 Word 报告与汇报 PPT
│   └── package_submission.py     # 万晶宇：生成提交压缩包
├── configs/                      # exp1–exp13 实验配置
├── outputs/
│   ├── data/                     # 周硕：labels.csv、split.csv、normalization.json、统计图等
│   ├── experiments/              # 王恒：各实验 <exp>/ 预测、指标、训练日志与汇总
│   ├── figures/                  # 训练曲线、对比图与模型结构图
│   └── final/                    # 万晶宇：metrics_*、predictions_*、confusion_matrices/、error_cases/
├── docs/                         # 文档（数据章节、错误分析、模型设计、方法章节、分工）
├── report/                       # 最终交付：01_实验报告.docx、02_汇报PPT.pptx
├── deliverables/                 # 提交压缩包
├── datasets/ 或 data/            # PTB-XL 原始数据（.gitignore，不提交）
├── checkpoints/                  # 模型权重（.gitignore，不提交）
├── requirements.txt
└── .gitignore
```

## 最终结果（摘要）

最终模型：**`exp13_ecg_resnet1d_wide`**（ECGResNet1D wide，9.65 M 参数），按**验证集 macro-AUROC**
最高选出（0.9344）。测试集 fold 10（2,198 条 / 1,904 名患者）用于最终评估；开发期测试集使用
情况见下文“测试集使用说明”。阈值在验证集 fold 9 上按每类 F1 最大选择，固定后用于测试集（默认 0.5 作为对照）：

| 指标 | 最终阈值 | 默认 0.5 对照 |
|---|---:|---:|
| 测试 macro-AUROC | **0.9288** | 0.9288 |
| 测试 macro-AUPRC | **0.8201** | 0.8201 |
| 测试 macro-F1 | **0.7473** | 0.7259 |
| 测试 micro-F1 | **0.7782** | 0.7768 |
| 验证 macro-AUROC | 0.9344 | 0.9344 |

- 最终阈值：NORM 0.5401、MI 0.3622、STTC 0.3991、CD 0.4321、HYP 0.1503
- 每类测试 AUROC：NORM 0.9499 / MI 0.9300 / STTC 0.9405 / CD 0.9207 / HYP 0.9030
- 阈值选择仅在验证集进行；测试集不参与模型选择与阈值选择
- 完整表格见 `outputs/final/metrics_test.csv`、`outputs/final/metrics_summary.json`、
  `outputs/final/threshold_analysis.json`

## 环境

开发环境：Python 3.13 / 3.14（`requirements.txt` 中版本为开发验证版本；Python 3.10+ 原则上可用）。
推荐使用 Python 3.11–3.14 的 64 位环境；`torch` 不在 `requirements.txt` 内，需按 CPU/CUDA 环境单独安装。

```bash
python -m venv .venv

# Linux/macOS
.venv/bin/python -m pip install -r requirements.txt
# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`torch` 需要按运行环境单独安装（不固定 CPU/CUDA 版本）：

```bash
# CPU
pip install torch

# CUDA 12.8（王恒 的训练环境）
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

`requirements.txt` 已包含数据读取、训练与评估依赖；`python-docx` / `python-pptx` 用于重新生成报告与 PPT（可选）。

## 数据

从 PhysioNet 下载 PTB-XL v1.0.3：
https://physionet.org/content/ptb-xl/1.0.3/

解压后目录至少包含 `ptbxl_database.csv`、`scp_statements.csv` 和 `records100/`。
原始数据不提交仓库。路径约定：

- 数据脚本默认搜索 `data/ptb-xl-*/` 与 `datasets/*/ptbxl_database.csv`，其他位置用 `--data-root` 指定；
- 训练配置 `db_dir: auto` 同样搜索 `data/*`、`datasets/*`，也可设置环境变量 `PTBXL_DB_DIR`；
- `scripts/evaluate.py` 自动搜索 `datasets/*/`、`data/*/`，也可用 `PTBXL_DB_DIR` 或 `--data-root` 指定。

## 标签构建

标签由成员 A 的 [src/label_mapping.py](src/label_mapping.py) 生成，规则固定如下：

1. 读取 `ptbxl_database.csv` 的 `scp_codes`（SCP 代码 → likelihood 字典）和 `scp_statements.csv`。
2. 只保留 `scp_statements.csv` 中 `diagnostic == 1` 的代码（共 44 个），按 `diagnostic_class`
   映射到五个诊断超类；节律、形态等非 diagnostic 代码全部丢弃。
3. 一条记录中只要出现某个超类的任一诊断代码，该超类即记为 1；默认忽略 likelihood（出现即阳性，
   与 PTB-XL 官方示例一致）。
4. 没有任何诊断代码的记录保留，五维标签全为 0（作为负样本参与训练，属于标签噪声来源之一）。
5. 标签顺序全项目唯一：`NORM, MI, STTC, CD, HYP`；`outputs/data/labels.csv` 的列固定为
   `y_NORM, y_MI, y_STTC, y_CD, y_HYP`，`src/pipeline/label_mapping.py`、`scripts/evaluate.py`
   等所有下游代码均从 `src.label_mapping.LABELS` 读取该顺序。
6. 数据划分采用 PTB-XL 官方 `strat_fold`：1–8 训练、9 验证、10 测试；患者集合三集合交集为 0，
   归一化参数只用训练集 17,418 条拟合（`normalization.json`），统计与抽查见 `outputs/data/`。

## 快速开始

> 所有命令均在仓库根目录执行；`torch` 需按 `requirements.txt` 注释单独安装。
> 原始 PTB-XL 数据放在 `datasets/<任意目录>/` 或 `data/ptb-xl-*/` 即可自动识别；
> 其他位置可设置环境变量 `PTBXL_DB_DIR`（训练/推理/评估均支持）或使用脚本的 `--data-root`。

### 1. 数据准备（周硕）

```bash
# 生成 labels.csv、split.csv、统计、抽查与归一化参数（默认输出到 outputs/data/）
python scripts/prepare_data.py --fit-normalization --normalization-workers 8

# 数据位于 datasets/ 时无需额外参数；其他位置可显式指定
python scripts/prepare_data.py --data-root datasets/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 --fit-normalization --normalization-workers 8

# 自检：划分、患者无泄漏、归一化来源、Dataset 形状
python scripts/selfcheck.py
```

### 2. 训练（王恒）

```bash
# 最终模型（主实验）
python scripts/train.py --config configs/exp13_ecg_resnet1d_wide.yaml

# 对比实验示例
python scripts/train.py --config configs/exp2_ecg_resnet1d.yaml            # ECGResNet1D 基线
python scripts/train.py --config configs/exp1_cnn1d_baseline.yaml          # CNN1D 基线
python scripts/train.py --config configs/exp4_ecg_resnet1d_augment.yaml    # 数据增强
python scripts/train.py --config configs/exp3_ecg_resnet1d_posweight.yaml  # 类别权重

# 快速试跑（2 epoch，不碰测试集）
python scripts/train.py --config configs/exp2_ecg_resnet1d.yaml --epochs 2 --tag smoke --no-test
```

每次实验输出到 `outputs/experiments/<experiment>/`，训练曲线输出到 `outputs/figures/`。

### 3. 模型权重

权重通过 GitHub Releases 发布（tag `models-exp13`）：

https://github.com/hhh0164/ECG-Multi-Label-Classification-Based-on-the-PTB-XL-Dataset/releases/tag/models-exp13

当前包含 exp1 / exp2 / exp3 / exp10–exp15 以及 `12_lead_ECGFounder.pth`；
exp4–exp9 未上传，需要时按对应配置重训。

最终模型 exp13 的直接下载地址：

https://github.com/hhh0164/ECG-Multi-Label-Classification-Based-on-the-PTB-XL-Dataset/releases/download/models-exp13/exp13_ecg_resnet1d_wide_best.pt

下载后放到 `checkpoints/`，文件名与配置 `output.checkpoint` 一致。校验（与仓库已有预测对比）：

```bash
python scripts/verify_checkpoint.py --config configs/exp13_ecg_resnet1d_wide.yaml --split test
```

用最终权重从头推理验证集/测试集并输出每类与总体指标（接收方复现流程）：

```bash
# 1) 验证集推理（保存 predictions_val.csv 与 metrics_val.csv/json）
python scripts/verify_checkpoint.py --config configs/exp13_ecg_resnet1d_wide.yaml --split val --save-dir outputs/model_check/exp13_ecg_resnet1d_wide --skip-compare
# 2) 测试集推理（保存 predictions_test.csv 与 metrics_test.csv/json）
python scripts/verify_checkpoint.py --config configs/exp13_ecg_resnet1d_wide.yaml --split test --save-dir outputs/model_check/exp13_ecg_resnet1d_wide --skip-compare
# 3) 在验证集选阈值后复算测试集指标（输出到 outputs/model_check/final/）
python scripts/evaluate.py --experiments-dir outputs/model_check --out-dir outputs/model_check/final --skip-error-cases --skip-figures
```

如果数据不在 `datasets/` / `data/`，先设置 `PTBXL_DB_DIR` 指向包含 `ptbxl_database.csv` 与
`records100/` 的目录；例如 PowerShell：`$env:PTBXL_DB_DIR='D:\path\to\ptb-xl-1.0.3'`。

### 3.1 重新训练最终模型（可选）

```bash
# 严格干净重训：--no-test 训练期间不读取、不预测测试集（推荐复现）
python scripts/train.py --config configs/exp13_ecg_resnet1d_wide.yaml --tag clean --no-test

# 模型确定后只用验证集/测试集推理一次（生成 clean 权重预测）
python scripts/verify_checkpoint.py --config configs/exp13_ecg_resnet1d_wide.yaml --checkpoint checkpoints/exp13_ecg_resnet1d_wide_best_clean.pt --split val --save-dir outputs/experiments/exp13_ecg_resnet1d_wide_clean --skip-compare
python scripts/verify_checkpoint.py --config configs/exp13_ecg_resnet1d_wide.yaml --checkpoint checkpoints/exp13_ecg_resnet1d_wide_best_clean.pt --split test --save-dir outputs/experiments/exp13_ecg_resnet1d_wide_clean --skip-compare
python scripts/evaluate.py --experiment exp13_ecg_resnet1d_wide_clean --experiments-dir outputs/experiments --out-dir outputs/final_clean --skip-error-cases --skip-figures
```

训练默认（不加 `--no-test`）会在每个实验结束后用最优权重预测测试集并写出
`outputs/experiments/<experiment>/predictions_test.csv` 与 `metrics_test.csv/json`；单独运行 `--tag clean --no-test`
则不会构建测试集数据加载器，适合严格复现最终测试纪律。

### 4. 最终评估（万晶宇）

王恒已导出各实验的 `outputs/experiments/<exp>/predictions_val.csv` 与 `predictions_test.csv`
（格式 `ecg_id, patient_id, fold, y_true_*, prob_*, pred_*`）。万晶宇的评估脚本独立复算并生成最终产物：

```bash
# 默认：验证集逐类 F1 最优阈值 + 混淆矩阵 + 8 个错误案例
python scripts/evaluate.py

# 复现默认 0.5 阈值的对照口径
python scripts/evaluate.py --threshold-strategy fixed --threshold 0.5

# 不生成错误案例 / 不要图表（快速复算）
python scripts/evaluate.py --skip-error-cases --skip-figures
```

`scripts/evaluate.py` 的输入与输出：

- 读取：`outputs/data/labels.csv`（真值唯一来源）、`outputs/data/split.csv`（fold 9/10）、
  `outputs/experiments/exp13_ecg_resnet1d_wide/predictions_*.csv`
- 校验：ecg_id 集合、y_true 与 labels.csv 一致、fold 与 strat_fold 一致、概率范围 [0,1]
- 输出（`outputs/final/`）：
  - `metrics_test.csv` / `metrics_val.csv`：每类 + macro/micro 指标（`label,auroc,auprc,precision,recall,f1,support`）
  - `metrics_summary.json`：最终模型、阈值策略、完整指标、混淆矩阵计数、0.5 对照
  - `threshold_analysis.json`：验证集每类阈值搜索结果
  - `predictions_test.csv` / `predictions_val.csv`：`pred_*` 按最终阈值重算
  - `model_comparison.csv`：全部单模型按验证集 AUROC 排序（统一 0.5 阈值，开发对比用）
  - `confusion_matrices/`：每类 2×2 图 + `confusion_test.csv` / `confusion_val.csv`
  - `error_cases/`：`error_cases.csv`、`error_cases.md` 与 8 张 `ecg_*.png`
  - `threshold_selection_val.png`、`metrics_per_class_test.png`

阈值说明：最终指标采用验证集逐类 F1 最优阈值（固定后用于测试集）；默认 0.5 的结果保存在
`metrics_summary.json` 的 `reference_threshold_0.5` 字段。模型选择只看验证集 macro-AUROC，
阈值选择只在验证集 fold 9 上进行。

**测试集使用说明（如实记录）**：训练参数、归一化、早停、checkpoint 选择和阈值选择均未使用
测试集；但开发阶段 `outputs/experiments/*/predictions_test.csv` 显示 19 个过程实验都生成了测试集
预测（`scripts/train.py` 默认行为），部分配置注释（如 exp9 / exp11 / exp12）以测试集指标作为
后续实验设计参考。因此测试集并非严格盲测集，存在开发期选择偏差风险；正式最终模型 exp13 仍是
验证集 macro-AUROC 最高者，`outputs/final/metrics_test.csv` 为实际测试结果。若需要严格盲测，请用
上面的 `--tag clean --no-test` 在 GPU 上干净重训，模型确定后只在测试集评估一次（或使用新的外部
测试集）。

## 文档与交付物

- [最终 Word 实验报告](report/01_实验报告.docx)
- [汇报 PPT（11 页）](report/02_汇报PPT.pptx)
- [错误分析与局限性初稿](docs/错误分析.md)
- [数据模块使用说明](docs/数据模块使用说明.md)
- [报告数据章节初稿](docs/报告_数据章节初稿.md)
- [标签映射抽查记录](docs/标签映射抽查记录.md)
- [周硕汇报要点](docs/A汇报要点.md)
- [王恒：模型与训练说明](docs/model_training_reference.md)
- [王恒：模型设计说明](docs/model_design.md)
- [王恒：报告方法章节初稿](docs/report_method_section.md)
- [三人分工方案](docs/分工.md)
- [课程作业任务书](docs/任务书.md)（原始 Word 版：`docs/PTB-XL_ECG多标签分类课程作业任务书.docx`）

重新生成报告/PPT（需要 `python-docx`、`python-pptx`）：

```bash
python scripts/build_report.py
python scripts/build_ppt.py
```

最终提交包由 `scripts/package_submission.py` 生成：

```bash
python scripts/package_submission.py
# 输出：deliverables/班级_学号_姓名_PTBXL_ECG多标签分类.zip
# 提交前请用 --name 替换为实际“班级_学号_姓名”命名，并补充报告封面信息
```

## 当前状态

- 周硕：数据、标签、划分、归一化、Dataset 与数据章节初稿已完成 ✅
- 王恒：模型、训练、15 组实验、预测与指标文件、方法章节初稿已完成；最终模型为 exp13 ✅
- 万晶宇：最终评估脚本、阈值选择、混淆矩阵、8 个错误案例、Word 报告、PPT、README 与 requirements 已完成 ✅
- 模型权重不纳入仓库，见 GitHub Releases；原始 ECG 数据、波形缓存不提交
- 提交压缩包结构：`班级_学号_姓名_PTBXL_ECG多标签分类.zip` 内含
  `01_实验报告.docx`、`02_汇报PPT.pptx`、`03_项目代码/`（含 README、requirements、`src/`、`scripts/`、
  `configs/`、`outputs/`、`docs/`；不含原始数据、权重、缓存与 `.venv`）

## 说明

本项目仅用于课程教学与研究，不构成医疗诊断工具。数据来源与引用：
PTB-XL v1.0.3（Wagner et al., Scientific Data, 2020, doi:10.1038/s41597-020-0495-6）；
预训练模型 ECGFounder 通过王恒 的 GitHub Releases 提供，仅用于对比实验。
