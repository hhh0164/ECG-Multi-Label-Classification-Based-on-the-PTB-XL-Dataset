# PTB-XL ECG 多标签分类

基于 PTB-XL v1.0.3（100 Hz）12 导联心电图的五类诊断超类多标签分类。

标签顺序固定为：

```text
NORM, MI, STTC, CD, HYP
```

> 本 README 为项目入口草稿，最终提交版由成员 C 统一整理。

## 项目结构

```text
.
├── src/                 # 成员 A：标签映射、划分、归一化、Dataset
├── scripts/             # 成员 A：数据准备、缓存、自检
├── outputs/             # 成员 A：labels.csv、split.csv、统计与图表
├── docs/                # 数据章节初稿、抽查记录、汇报要点、分工文档
├── project/             # 成员 B：模型、训练、实验配置与结果
│   ├── models/          # CNN1D / ECGResNet1D / InceptionTime
│   ├── configs/         # exp1–exp13 实验配置
│   ├── data_pipeline/   # 训练侧数据适配层（复用 A 的标签/划分/归一化）
│   ├── outputs/         # 预测 CSV、指标、训练日志
│   └── train.py         # 训练入口
├── data/                # 原始 PTB-XL 数据（.gitignore，不提交）
└── requirements.txt     # 依赖草稿（C 定稿）
```

## 快速开始

### 1. 环境

```bash
python -m venv .venv

# Linux/macOS
.venv/bin/python -m pip install -r requirements.txt
# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`torch` 需要按环境单独安装，二选一：

```bash
# CPU
pip install torch==2.15.0

# CUDA 12.8（成员 B 的训练环境）
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

### 2. 数据

从 PhysioNet 下载 PTB-XL v1.0.3：
https://physionet.org/content/ptb-xl/1.0.3/

解压到 `data/ptb-xl-.../`，至少包含 `ptbxl_database.csv`、`scp_statements.csv` 和
`records100/`。原始数据不提交仓库。

### 3. 数据准备（成员 A）

```bash
# 生成 labels.csv、split.csv、统计、抽查与归一化参数
python scripts/prepare_data.py --fit-normalization --normalization-workers 8

# 自检
python scripts/selfcheck.py
```

### 4. 训练（成员 B）

```bash
cd project

# 主实验示例；配置中的 db_dir 默认 auto，会自动搜索 data/*/ptbxl_database.csv
python train.py --config configs/exp13_ecg_resnet1d_wide.yaml

# 快速试跑（不碰测试集）
python train.py --config configs/exp2_ecg_resnet1d.yaml --epochs 2 --tag smoke --no-test
```

数据集放在其他位置时，可设置环境变量 `PTBXL_DB_DIR=/path/to/ptb-xl`，
或在 `configs/*.yaml` 中填写绝对路径。

### 模型权重

预训练权重通过 GitHub Releases 发布（tag `models-exp13`）：

https://github.com/hhh0164/ECG-Multi-Label-Classification-Based-on-the-PTB-XL-Dataset/releases/tag/models-exp13

当前包含 exp1 / exp2 / exp3 / exp10–exp15 的权重以及 `12_lead_ECGFounder.pth`；
exp4–exp9 未上传，需要时按对应配置重训。

最终模型 exp13 的直接下载地址：

https://github.com/hhh0164/ECG-Multi-Label-Classification-Based-on-the-PTB-XL-Dataset/releases/download/models-exp13/exp13_ecg_resnet1d_wide_best.pt

下载后放到 `project/checkpoints/`，文件名与配置中的 `output.checkpoint` 一致。
校验命令：

```bash
cd project
python scripts/verify_checkpoint.py --config configs/exp13_ecg_resnet1d_wide.yaml
```

### 5. 评估（成员 C）

最终评估脚本 `evaluate.py` 由成员 C 提供；B 已导出各实验的：

```text
project/outputs/<exp>/predictions_val.csv
project/outputs/<exp>/predictions_test.csv
```

格式为 `ecg_id, patient_id, fold, y_true_*, prob_*, pred_*`，
测试集划分与标签以 `outputs/labels.csv`、`outputs/split.csv` 为唯一来源。

## 6. 最终模型与指标（已固定）

最终模型：**exp13_ecg_resnet1d_wide**，按验证集 macro-AUROC 选出（0.9344），
测试集 macro-AUROC 0.9288、macro-AUPRC 0.8201、macro-F1 0.7259。

根目录 `outputs/` 下的最终文件：

- `metrics_test.csv` / `metrics_val.csv`：每类 + macro/micro 指标
- `metrics_summary.json`：最终模型、阈值、测试集规模与完整指标
- `predictions_test.csv` / `predictions_val.csv`：exp13 预测
- `model_comparison.csv`：全部单模型按验证集排序（含 `is_final` 标记）

这些文件由 `scripts/finalize_results.py` 生成。C 的 `evaluate.py` 应在此基础上
独立复算；过程实验的测试记录仅作开发对比，不作为选型依据。

## 文档索引

- [数据模块使用说明](docs/A数据模块使用说明.md)
- [报告数据章节初稿](docs/报告_数据章节初稿.md)
- [标签映射抽查记录](docs/标签映射抽查记录.md)
- [成员 A 汇报要点](docs/A汇报要点.md)
- [B：模型与训练说明](project/README.md)
- [B：模型设计说明](project/docs/model_design.md)
- [B：报告方法章节初稿](project/docs/report_method_section.md)
- [三人分工方案](docs/分工.md)

## 当前状态

- 成员 A：数据、标签、划分、归一化、Dataset 与数据章节初稿已完成
- 成员 B：模型、训练、15 组实验、预测与指标文件、方法章节初稿已完成；最终模型定为 exp13
- 成员 C：最终评估、错误分析、报告/PPT 整合、README 与提交包待完成
- 模型权重不纳入仓库，见 GitHub Releases；下载与校验方式见上文
- 原始 ECG 数据与波形缓存不提交

## 说明

本项目仅用于课程教学与研究，不构成医疗诊断工具。
