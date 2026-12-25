# 成员 A 数据模块使用说明

> 面向 B / C 的接口文档。数据统计数字以 `outputs/data/` 下脚本产物为准，最终评估数字以 `outputs/final/` 为准；报告与 PPT 不得手抄。

## 1. 目录结构

```text
.
├── src/
│   ├── __init__.py
│   ├── label_mapping.py    # SCP 代码 -> 五类超类标签
│   ├── stats.py            # 划分、患者泄漏检查、标签统计与共现
│   ├── normalization.py    # 波形读取、训练集归一化
│   ├── dataset.py          # PyTorch Dataset / DataLoader、波形缓存
│   └── plots.py            # 标签分布图、共现热力图
├── scripts/
│   ├── prepare_data.py     # 一键生成 A 的全部交付物
│   ├── build_cache.py      # 可选：把波形预读为 .npy 加速训练
│   └── selfcheck.py        # 产物一致性、Dataset 形状与 batch 自检
├── outputs/
│   ├── data/               # 数据产物（labels.csv、split.csv、归一化、统计与图）
│   └── final/              # 最终评估产物（由 scripts/evaluate.py 生成）
├── docs/                   # 接口说明、数据章节初稿、抽查记录、汇报要点
└── data/ 或 datasets/      # 原始数据（.gitignore，不提交）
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

数据需自行从 PhysioNet 下载 PTB-XL v1.0.3 到 `data/ptb-xl-.../` 或 `datasets/<name>/`，至少包含
`ptbxl_database.csv`、`scp_statements.csv` 和 `records100/`；数据页：
https://physionet.org/content/ptb-xl/1.0.3/ 。原始数据不提交仓库。

Linux/macOS 下把命令中的 `.venv/Scripts/python.exe` 换成 `.venv/bin/python`。

## 3. 一键生成

```bash
# 仅标签、划分、统计、抽查与图（快速）
.venv/Scripts/python.exe scripts/prepare_data.py

# 额外在训练集上拟合归一化参数（正式产物必须跑这一条，多进程约 1-2 分钟）
.venv/Scripts/python.exe scripts/prepare_data.py --fit-normalization --normalization-workers 8

# 自检：产物一致性、Dataset 形状与 batch
.venv/Scripts/python.exe scripts/selfcheck.py
```

数据目录默认自动查找 `data/ptb-xl-*` 与 `datasets/*`；也可显式指定：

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

这是**多标签**任务，不是互斥多分类：每个 `y_*` 独立取 0/1，一条记录可以同时有多个 1，也可以全为 0。
模型最后一层输出 5 个 logits，配 `sigmoid` + `BCEWithLogitsLoss`，**不要用 softmax**。
`labels.csv` 中 411 条全 0 记录同样会由 Dataset 返回；如需在训练中排除，必须自行过滤并在报告中说明，
且三个 split 的过滤规则要一致。

### 5.2 Dataset

```python
from src.dataset import PTBXLDataset, make_dataloader

train_ds = PTBXLDataset(
    data_root="data/ptb-xl-...",
    index_csv="outputs/data/labels.csv",
    split="train",
    normalization="outputs/data/normalization.json",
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
* `transform` 在归一化之后执行，接收并返回 `numpy float32 [12, 1000]`；用于数据增强时保持形状不变。
* `num_workers > 0` 在 Windows 下已验证可用；建议与波形缓存一起使用。
* 需要单条样本的 `ecg_id` 或元数据时，用 `ds.ecg_ids[i]` 和 `ds.frame.iloc[i]`（样本本身只返回 `(x, y)`）。

### 5.3 类别权重（可选）

`outputs/data/pos_weight.json` 由训练集统计得到，可直接用于 `BCEWithLogitsLoss`：

```python
import json, torch

spec = json.load(open("outputs/data/pos_weight.json", encoding="utf-8"))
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

### 5.5 预测结果 CSV（B → C）

B 必须在验证集和测试集上保存预测概率，文件名固定为：

- `outputs/final/predictions_val.csv`
- `outputs/final/predictions_test.csv`

至少包含以下列（与 `docs/分工.md` §3.3 一致）：

```text
ecg_id,patient_id,fold,
y_true_NORM,y_true_MI,y_true_STTC,y_true_CD,y_true_HYP,
prob_NORM,prob_MI,prob_STTC,prob_CD,prob_HYP
```

要求：

1. `prob_*` 必须是 **sigmoid 后的概率**（0–1），不能保存 logits，否则阈值化、Precision/Recall/F1 全部失效。
2. 行数分别等于验证集 / 测试集记录数；`ecg_id` 唯一且完整，顺序不限；`fold` 填真实 `strat_fold`（验证集为 9，测试集为 10）。
3. 列名与标签顺序固定为 `LABELS`；同一 split 必须使用同一模型和同一份 `normalization.json`。
4. `y_true_*` 只是冗余副本；C 以 `labels.csv` 为准复核，若两者不一致，以 `labels.csv` 为准并退回 B 修正。
5. 若已在验证集确定阈值，可增加 `pred_*` 列；阈值选择过程必须在报告中说明。
6. B 不得用测试集做早停、调参或阈值选择；`predictions_test.csv` 只能在模型完全确定后生成一次。

### 5.6 C 的评估与错误分析

C 的 `evaluate.py` 应只读取测试集预测，并以 `labels.csv` 的 `split == "test"` 为唯一真值来源：

```python
import pandas as pd
from src.label_mapping import LABELS

labels = pd.read_csv("outputs/data/labels.csv")
pred = pd.read_csv("outputs/final/predictions_test.csv")

prob_cols = [f"prob_{label}" for label in LABELS]
test_count = int((labels["split"] == "test").sum())
assert len(pred) == test_count, "预测文件行数应等于测试集记录数"

truth = labels.loc[
    labels["split"] == "test",
    ["ecg_id", *[f"y_{label}" for label in LABELS]],
]
frame = truth.merge(pred[["ecg_id", *prob_cols]], on="ecg_id", how="left",
                    validate="one_to_one")

assert len(frame) == test_count
assert frame[prob_cols].notna().all().all(), "测试集存在缺失预测"

y_true = frame[[f"y_{label}" for label in LABELS]].to_numpy()
y_prob = frame[prob_cols].to_numpy()
```

约定：

* 测试集 = fold 10 = `split == "test"`，只评估一次；阈值只能在验证集上选择。
* 指标表采用 `docs/分工.md` §3.4 的格式：每类一行，另有 `macro` 和 `micro` 行，列为
  `label, auroc, auprc, precision, recall, f1, support`。
* `support` 可直接取 `data_stats.csv` 的 `positives_test`，或从 `y_true` 重算并交叉核对。
* 每类混淆矩阵：先按验证集确定的阈值把概率转为 0/1，再按 2×2 统计，并在报告中说明阈值化规则。
* 至少 5 个错误案例，覆盖假阳性/假阴性、不同类别和多标签共现。

错误分析需要原始波形时，用 `labels.csv` 的 `filename_lr` 直接读取（返回未归一化的 mV 波形）：

```python
from src.normalization import read_signal

data_root = "data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
row = labels[labels["ecg_id"] == 123].iloc[0]
signal = read_signal(data_root, row["filename_lr"])  # float32 [12, 1000]，未归一化
```

画图使用原始 mV 更符合临床阅读习惯；若要展示模型实际输入，再按 `normalization.json` 做逐导联归一化。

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
- [ ] 报告/PPT 的数字只引用 `outputs/data/` 与 `outputs/final/` 产物

**验证记录**：2026-11-28 在全新 venv（仅 pandas/numpy/wfdb/matplotlib，未装 torch）中重跑
`prepare_data.py`，8 个产物（labels、split、data_stats、共现、summary、leakage、pos_weight、spot_check）
与主环境 SHA256 完全一致。

## 8. B / C 最小上手清单

### B 开训前

- [ ] 能实例化 train/val Dataset，单样本 `x` 为 `[12, 1000]`、`y` 为 `[5]`
- [ ] 模型输出 5 个 logits，使用 sigmoid + `BCEWithLogitsLoss`；可选 `outputs/data/pos_weight.json`
- [ ] 归一化只来自 `outputs/data/normalization.json`，不自行重算
- [ ] 只用训练集训练、验证集早停；测试集不参与任何选择
- [ ] 能按 5.5 生成 `predictions_val.csv` 与 `predictions_test.csv`，`prob_*` 为概率

### C 评估前

- [ ] 以 `labels.csv` + `split.csv` 为真值；测试集 = fold 10 = `split == "test"`
- [ ] 阈值只在验证集上选，测试集只评估一次
- [ ] `metrics_test.csv` 含每类与 macro/micro，字段按 `docs/分工.md` §3.4
- [ ] 错误案例能按 `ecg_id` 取到原始波形（见 5.6）
- [ ] 报告数据数字只引用 `outputs/data/` 与 `outputs/final/` 产物
