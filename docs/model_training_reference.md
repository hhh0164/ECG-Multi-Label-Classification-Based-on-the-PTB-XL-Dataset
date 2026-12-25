# PTB-XL ECG 多标签分类（成员 B：模型与训练）

12 导联 ECG 五类诊断超类多标签分类，标签顺序固定为
`NORM / MI / STTC / CD / HYP`。

> 本文件记录**成员 B 的模型与训练部分**（已整合进 `src/` 与 `scripts/`）。`src/pipeline/` 是训练侧适配层：
> 标签、划分与 100 Hz 归一化直接复用成员 A 的 `outputs/data/` 产物，不再重复实现标签映射与划分。
> 以下命令均在仓库根目录执行。

---

## 1. 环境

```bash
python -m venv .venv
.venv\Scripts\activate

# torch 的 CUDA 轮子需要单独索引
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy pandas scipy scikit-learn matplotlib pyyaml tqdm
```

本机实测：Python 3.14.0 / torch 2.11.0+cu128 / CUDA 12.8 / RTX 4060 Laptop 8 GB。

## 2. 数据准备

数据集（PTB-XL v1.0.3，100 Hz）解压到任意目录，目录内应包含：

```
ptb-xl-1.0.3/
├── records100/00000/00001_lr.dat, .hea
├── ptbxl_database.csv
└── scp_statements.csv
```

配置中的 `data.db_dir` 默认是 `auto`：会自动搜索仓库 `data/*/ptbxl_database.csv` 与 `datasets/*/ptbxl_database.csv`。
如果数据集放在别处，可设置环境变量 `PTBXL_DB_DIR=/path/to/ptb-xl`，
或在 `configs/*.yaml` 中填写绝对路径。

标签与划分**直接使用成员 A 生成的产物**，B 侧不再重建：

- `outputs/data/labels.csv`：五维标签（`y_*` 列）
- `outputs/data/split.csv`：官方 `strat_fold` 1–8 训练 / 9 验证 / 10 测试

如果这两个文件不存在，请在仓库根目录运行 `scripts/prepare_data.py`。
`src/pipeline/dataset.py` 会在加载时校验标签列顺序和 ecg_id 完整性。

## 3. 模型自检（不依赖数据）

```bash
python -m src.models.smoke_test
```

检查前向形状、梯度、batch=1 eval、显存与吞吐。实测 `ecg_resnet1d`：
4,297,477 参数，batch=128 fp16 吞吐约 2,328 样本/s，训练峰值显存 568 MiB。

## 4. 训练

```bash
# 最终模型：exp13（宽主干 + 强正则）
python scripts/train.py --config configs/exp13_ecg_resnet1d_wide.yaml

# 对比实验
python scripts/train.py --config configs/exp2_ecg_resnet1d.yaml            # ECGResNet1D 基线
python scripts/train.py --config configs/exp1_cnn1d_baseline.yaml          # 结构对比：轻量 CNN 基线
python scripts/train.py --config configs/exp3_ecg_resnet1d_posweight.yaml  # 类别权重开/关
python scripts/train.py --config configs/exp4_ecg_resnet1d_augment.yaml    # 数据增强开/关

# 快速试跑（2 epoch，不碰测试集）
python scripts/train.py --config configs/exp2_ecg_resnet1d.yaml --epochs 2 --tag smoke --no-test
```

`--tag` 给输出目录加后缀，`--no-test` 跳过测试集预测（调试时用，避免无谓地消耗测试集）。

## 5. 输出

每次实验在 `outputs/experiments/<experiment>/` 下产出：

| 文件 | 内容 |
|---|---|
| `history.csv` | 每 epoch 的 lr / train_loss / val_loss / val 指标 / 耗时 |
| `predictions_val.csv` | 验证集预测（`ecg_id,patient_id,fold,y_true_*,prob_*,pred_*`） |
| `predictions_test.csv` | 测试集预测（同上；**训练全程不碰，仅最后预测一次**） |
| `metrics_val.csv/.json` | 验证集每类与 macro/micro 指标 |
| `metrics_test.csv/.json` | 测试集指标（最终数字以它为准） |

模型权重：通过 GitHub Releases 发布（tag `models-exp13`）
https://github.com/hhh0164/ECG-Multi-Label-Classification-Based-on-the-PTB-XL-Dataset/releases/tag/models-exp13
当前包含 exp1/2/3/10–15 与 `12_lead_ECGFounder.pth`；exp4–9 未上传，需要时按配置重训。
下载后放到 `checkpoints/`，文件名与配置的 `output.checkpoint` 一致（exp13 为
`exp13_ecg_resnet1d_wide_best.pt`）。checkpoint 含模型权重、EMA 权重、配置、
归一化统计量与标签顺序，可用 `python scripts/verify_checkpoint.py --config configs/exp13_ecg_resnet1d_wide.yaml` 验证。
曲线图：`outputs/figures/<experiment>_curves.png`。
归一化统计量：100 Hz 直接使用 `outputs/data/normalization.json`；
500 Hz 由训练集拟合并缓存到 `outputs/experiments/norm_stats_hr.json`。

## 6. 实验结果（已实跑，非占位数字）

主模型按**验证集 macro-AUROC 最高**选出（exp13），测试集只评估一次：

| 实验 | 变量 | 参数 | 验证 macro-AUROC | 测试 macro-AUROC | 测试 macro-AUPRC |
|---|---|---|---|---|---|
| exp1 | CNN1D 基线 | 38 K | 0.9221 | 0.9163 | 0.7988 |
| exp2 | ECGResNet1D | 4.30 M | 0.9215 | 0.9156 | 0.7960 |
| exp3 | + 类别权重 | 4.30 M | 0.9234 | 0.9178 | 0.7977 |
| exp4 | + 数据增强 | 4.30 M | 0.9321 | 0.9264 | 0.8176 |
| exp5 | 收缩容量 + 强正则 | 2.47 M | 0.9289 | 0.9259 | 0.8172 |
| exp8 | + pos_weight + label smoothing | 4.30 M | 0.9321 | 0.9262 | 0.8175 |
| exp9 | seed 43 | 4.30 M | 0.9299 | 0.9252 | 0.8117 |
| exp10 | seed 44 | 4.30 M | 0.9310 | 0.9260 | 0.8175 |
| exp11 | 500 Hz 输入 | 4.30 M | 0.9290 | 0.9253 | 0.8146 |
| exp12 | mixup | 4.30 M | 0.9319 | 0.9240 | 0.8139 |
| **exp13** | **加宽主干 + 强正则（最终）** | **9.65 M** | **0.9344** | **0.9288** | **0.8201** |

主模型（exp13）每类测试 AUROC：
NORM 0.9499 / MI 0.9300 / STTC 0.9405 / CD 0.9207 / HYP 0.9030。

**核心结论**：4.3 M 参数的 exp2 反而不如 38 K 的 exp1（过拟合），
数据增强带来 +1.08 个百分点是最大单一增益；在此基础上加宽主干并加强正则的 exp13
把验证 macro-AUROC 提升到 0.9344，最终选为提交模型。
完整数字见 `outputs/experiments/metrics_summary.json` 与 `outputs/experiments/comparison_test.csv`。

## 7. 实验规范

- 测试集全程不参与训练、早停与调参；早停只看**验证集 macro-AUROC**；
- 归一化统计量与 `pos_weight` 都只由训练集拟合/计算；
- 固定随机种子（默认 42），可复现；
- 阈值默认 0.5（仅用于 `pred_*` 列展示），阈值调优属成员 C 的职责且在验证集上进行。

## 8. 最终评估（成员 C）

成员 C 的最终评估脚本为 `scripts/evaluate.py`。它从
`outputs/experiments/exp13_ecg_resnet1d_wide/predictions_{val,test}.csv` 与
`outputs/data/labels.csv`、`outputs/data/split.csv` 独立复算：

```bash
python scripts/evaluate.py
```

- 阈值策略：默认 `--threshold-strategy val-f1`，仅在验证集 fold 9 上按每类 F1 最大搜索阈值，
  固定后用于测试集 fold 10；`--threshold-strategy fixed --threshold 0.5` 可复现本 README
  表 6 中的 0.5 阈值口径。
- 最终测试指标（验证集逐类 F1 最优阈值）：macro-AUROC 0.9288、macro-AUPRC 0.8201、
  macro-F1 0.7473、micro-F1 0.7782；0.5 阈值对照 macro-F1 0.7259。
- 输出（`outputs/final/`）：`metrics_test.csv`、`metrics_val.csv`、`metrics_summary.json`、
  `threshold_analysis.json`、`predictions_*.csv`、`model_comparison.csv`、`confusion_matrices/` 与 `error_cases/`。
- 过程实验的测试列（表 6）仍为统一 0.5 阈值的开发对比记录，最终报告以
  `outputs/final/metrics_test.csv` 与 `outputs/final/metrics_summary.json` 为准。

## 9. 目录结构

```text
.
├── src/
│   ├── models/         models.py / moe_ffn.py / smoke_test.py
│   ├── pipeline/       dataset.py / label_mapping.py（训练侧适配层）
│   ├── utils.py        EMA / 指标 / 日志 / 曲线
│   └── *.py            A 数据模块（label_mapping / normalization / stats / dataset / plots）
├── scripts/            train.py、evaluate.py、数据/分析/文档/打包入口脚本
├── configs/            exp1..exp13 实验配置
├── outputs/
│   ├── data/           数据产物（labels.csv、split.csv、normalization.json 等）
│   ├── experiments/    各实验预测、指标、训练日志与汇总
│   ├── figures/        损失曲线、对比图、模型结构图
│   └── final/          最终评估产物（指标、混淆矩阵、错误案例）
├── docs/               模型设计、方法章节、错误分析等文档
├── report/             最终 Word 报告与汇报 PPT
├── deliverables/       提交压缩包
└── checkpoints/        模型权重（.gitignore）
```
