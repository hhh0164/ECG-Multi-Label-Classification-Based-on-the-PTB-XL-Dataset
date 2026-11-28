# 成员 A 数据模块使用说明

> 面向 B / C 的接口文档。所有统计数字以 `outputs/` 下脚本产物为准，报告与 PPT 不得手抄。

## 1. 目录结构

```text
project/
├── src/
│   ├── __init__.py
│   ├── label_mapping.py    # SCP 代码 -> 五类超类标签
│   ├── stats.py            # 划分、患者泄漏检查、标签统计与共现
│   ├── normalization.py    # 波形读取、训练集归一化
│   ├── dataset.py          # PyTorch Dataset / DataLoader、波形缓存
│   └── plots.py            # 标签分布图、共现热力图
├── scripts/
│   ├── prepare_data.py     # 一键生成 A 的全部交付物
│   └── build_cache.py      # 可选：把波形预读为 .npy 加速训练
├── outputs/                # 生成产物（labels.csv、split.csv 等）
└── data/                   # 原始数据（.gitignore，不提交）
```

> 分工文档建议的 `data/label_mapping.py` 在本仓库改为 `src/`：`data/` 已被原始数据占用且被忽略，
> 代码放进 `data/` 会被 git 忽略，也无法与原始数据分离打包。

## 2. 环境

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install pandas numpy wfdb matplotlib torch
```

A 本机验证版本（Python 3.13.13，2026-11-28），交 C 写入 `requirements.txt`：

```text
pandas==3.1.1
numpy==2.5.5
wfdb==5.5.1
torch==2.15.0+cpu
matplotlib==3.11.2
```

## 3. 一键生成

```bash
# 仅标签、划分、统计、抽查与图（快速）
.venv/Scripts/python.exe scripts/prepare_data.py

# 额外在训练集上拟合归一化参数（正式产物必须跑这一条，多进程约 1-2 分钟）
.venv/Scripts/python.exe scripts/prepare_data.py --fit-normalization --normalization-workers 8

# 自检：产物一致性、Dataset 形状与 batch
.venv/Scripts/python.exe scripts/selfcheck.py
```

数据目录默认自动查找 `data/ptb-xl-*`；也可显式指定：

```bash
.venv/Scripts/python.exe scripts/prepare_data.py \
  --data-root data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 \
  --fit-normalization
```

## 4. 产物说明

| 文件 | 内容 |
|---|---|
| `labels.csv` | 全部记录：`ecg_id, patient_id, strat_fold, filename_lr, label_names, n_labels, y_NORM, y_MI, y_STTC, y_CD, y_HYP, split` |
| `split.csv` | `ecg_id, patient_id, strat_fold, split`（三方共用） |
| `data_stats.csv` | `label, positives, ratio, positives_train, positives_val, positives_test` |
| `label_cooccurrence.csv` | 5×5 共现计数，行列顺序固定为 `NORM, MI, STTC, CD, HYP` |
| `dataset_summary.json` | 记录/患者数、各 split 规模、标签数分布、代码覆盖率等 |
| `leakage_check.json` | 患者集合交集、跨 split 患者数；`ok=true` 才允许继续 |
| `pos_weight.json` | 训练集逐类正/负样本数与 `pos_weight`，供 `BCEWithLogitsLoss` 使用 |
| `spot_check.csv` | 至少 10 条人工核对样本，含原始 `scp_codes` |
| `label_distribution.png` / `label_cooccurrence.png` | 报告用图 |
| `normalization.json` | 逐导联 mean/std、导联顺序、训练集记录数 |

## 5. 对 B / C 的接口约定

### 5.1 标签

```python
from src.label_mapping import LABELS  # ("NORM", "MI", "STTC", "CD", "HYP")
```

任何文件不得自行重定义标签顺序。`labels.csv` 中 `y_*` 列与 `LABELS` 一一对应。

### 5.2 Dataset

```python
from src.dataset import PTBXLDataset, make_dataloader

train_ds = PTBXLDataset(
    data_root="data/ptb-xl-...",
    index_csv="outputs/labels.csv",
    split="train",
    normalization="outputs/normalization.json",
    cache_dir="outputs/cache",   # 可选，需先跑 build_cache.py
)
loader = make_dataloader(train_ds, batch_size=64, shuffle=True, num_workers=4)

x, y = train_ds[0]
# x: torch.float32 [12, 1000]，导联顺序 I, II, III, AVR, AVL, AVF, V1-V6
# y: torch.float32 [5]，顺序 NORM, MI, STTC, CD, HYP
```

* Conv1d 模型把 `x` 当作 `[batch, 12, 1000]`；Conv2d 模型自行 `x.unsqueeze(1)`。
* 训练集 shuffle，验证/测试集不得 shuffle。
* 阈值、早停只能用验证集。

### 5.3 类别权重（可选）

`outputs/pos_weight.json` 由训练集统计得到，可直接用于 `BCEWithLogitsLoss`：

```python
import json, torch

spec = json.load(open("outputs/pos_weight.json", encoding="utf-8"))
pos_weight = torch.tensor(
    [spec["pos_weight"][label] for label in spec["labels"]], dtype=torch.float32
)
criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
```

文件中同时给出 `positive_counts`、`negative_counts` 和 `n_records`，便于报告说明。
禁止用全量或验证/测试集重新计算权重。

### 5.4 波形缓存（可选，推荐）

```bash
.venv/Scripts/python.exe scripts/build_cache.py --splits train val test --workers 8
```

生成 `outputs/cache/signals_{split}.npy`（原始 mV，未归一化）与 `ecg_ids_{split}.npy`。
Dataset 会自动校验缓存与 `labels.csv` 的 ecg_id 顺序，不一致直接报错。
缓存约 1 GB，已在 `.gitignore` 中排除，不随仓库提交。

本机已生成 train / val / test 三份缓存（train 17,418 条、val 2,183 条、test 2,198 条），
并已逐 split 验证缓存读取与直接读取结果一致（归一化后 max diff = 0）。

## 6. 规则与决策记录（写进报告的数据章节）

1. **只用 `diagnostic == 1` 的 SCP 代码**映射到 `diagnostic_class`；节律/形态等非诊断代码丢弃，代码覆盖率见 `dataset_summary.json` 的 `code_coverage`。
2. **默认忽略 likelihood**（代码出现即置 1），与 PTB-XL 官方示例一致。diagnostic 代码的 likelihood 绝大多数为 100，仅少数为 0 或中间值；如需过滤，用 `--min-likelihood`，但全队必须统一。
3. **无诊断代码的记录保留，标签全 0**，在 BCE 中作为负样本；数量与占比见 `dataset_summary.json`。
4. **标签顺序固定** `NORM, MI, STTC, CD, HYP`，共现矩阵行列同序。
5. **划分用官方 strat_fold**：1–8 训练、9 验证、10 测试。脚本会断言患者不跨集合，结果写入 `leakage_check.json`。
6. **归一化只由训练集拟合**：逐导联 z-score，`fit_normalization` 遇 `split != "train"` 直接报错。
7. **输入形状 `[12, 1000]`**：100 Hz × 10 s，导联顺序读取时逐条校验。

## 7. 复核清单

- [ ] `leakage_check.json` 中 `ok` 为 `true`
- [ ] `normalization.json` 的 `source_split` 为 `train`，`n_records` 等于训练集记录数
- [ ] `pos_weight.json` 的 `split` 为 `train`，`n_records` 等于训练集记录数
- [ ] `dataset_summary.json` 中各类阳性数与 `data_stats.csv` 一致
- [ ] `spot_check.csv` 至少 10 条，且已人工核对原始 `scp_codes`
- [ ] 报告/PPT 的数字只引用 `outputs/` 产物

**验证记录**：2026-11-28 在全新 venv（仅 pandas/numpy/wfdb/matplotlib，未装 torch）中重跑
`prepare_data.py`，8 个产物（labels、split、data_stats、共现、summary、leakage、pos_weight、spot_check）
与主环境 SHA256 完全一致。
