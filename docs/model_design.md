# ECG 多标签分类模型设计说明（成员 B）

> 目标数据集：PTB-XL v1.0.3，100 Hz，12 导联，10 s（T=1000）
> 任务：五类诊断超类多标签分类，标签顺序固定 `NORM / MI / STTC / CD / HYP`
> 本文对应 Word 报告「模型结构、损失函数、训练设置、对比实验」章节初稿

---

## 1. 任务与接口契约

| 项目 | 约定 |
|---|---|
| 输入 | `float32` 张量 `(B, 12, 1000)`，已完成**导联级 z-score**（统计量只用训练集拟合） |
| 输出 | `(B, 5)` **logits**（未过 sigmoid），配 `BCEWithLogitsLoss` |
| 标签顺序 | `("NORM", "MI", "STTC", "CD", "HYP")`，全项目唯一，不得改 |
| 前向调用 | `model(x)` 即可；另有 `forward_features(x)` 返回 1024 维池化特征，便于做特征分析/可视化 |

模型不关心数据来源，只要求张量形状与归一化约定正确 —— 因此数据模块（A 交付）可与模型并行开发。

---

## 2. 设计出发点：ECG 的四个特性 → 四个结构决策

| ECG 的客观特性 | 结构上的应对 | 落地模块 |
|---|---|---|
| **多时间尺度**：QRS 波群 ~80 ms，P/T 波 ~200–300 ms，束支阻滞的宽 QRS 与 ST 段改变跨度更长 | 第一层就用**并联多尺度卷积**同时覆盖三种感受野，而不是靠逐层堆叠慢慢扩大 | `MultiScaleStem`（k=15/7/3 三路） |
| **诊断信息高度非均匀**：同一段波形里，部分通道/片段决定诊断，其余是噪声与基线漂移 | 通道维**自适应重标定** + 双层池化（均值抓整体形态，最大值抓尖峰异常） | `SEBlock1D` + `GAP/GMP` |
| **类别极度不平衡**：NORM 约占 44%，HYP 仅约 12% | 损失端可开启 `pos_weight`（由训练集阳性率反推）；结构端用较强正则化避免少数类被淹没 | `pos_weight` 开关 + `DropPath`/`Dropout` |
| **多标签共现**：一条 ECG 可同时是 MI + STTC，且 NORM 与病理类互斥 | 输出 5 个**独立** sigmoid，不做 softmax；损失为逐类二元交叉熵 | 5 头线性层 + `BCEWithLogitsLoss` |

一个常被忽略的点：ECG 只有 12 个"通道"但信号极长（1000 点），
**适合 CNN 而不适合直接把 12 个导联当 12 个 token 喂 Transformer** ——
token 太少而序列太长，自注意力的收益远不如卷积的局部感受野先验。
因此主模型走残差 CNN 路线，把"多尺度"和"注意力"以卷积友好的方式引入。

---

## 3. 主模型 ECGResNet1D

### 3.1 整体结构

```
输入 (B, 12, 1000)
   │
   ├─ MultiScaleStem
   │    ├─ Conv1d(k=15, c=32) ┐
   │    ├─ Conv1d(k=7,  c=32) ├─ concat(96) ─ Conv1d(k=1)→64 ─ BN ─ ReLU ─ MaxPool(2)
   │    └─ Conv1d(k=3,  c=32) ┘
   ▼ (B, 64, 500)
   ├─ Stage1: 2 × SEResBlock(64→64,  s=1)      ▼ (B, 64, 500)
   ├─ Stage2: 2 × SEResBlock(64→128, s=2)      ▼ (B, 128, 250)
   ├─ Stage3: 2 × SEResBlock(128→256, s=2)     ▼ (B, 256, 125)
   ├─ Stage4: 2 × SEResBlock(256→512, s=2)     ▼ (B, 512, 63)
   ▼
   GAP ‖ GMP  →  concat (B, 1024)
   ▼
   Dropout(0.3) → Linear(1024→256) → BN → ReLU → Dropout(0.3) → Linear(256→5)
   ▼
   logits (B, 5)
```

### 3.2 每个模块"为什么在这"

**① 多尺度 stem（k=15/7/3）**
三条并行分支各 32 通道，第一层就同时看到 ~150 ms、~70 ms、~30 ms 三种窗口
（100 Hz 下 k=15 相当于 150 ms）。诊断依据跨越这些尺度：ST 段抬高是慢变化，
QRS 增宽是中等变化，碎裂 QRS 是快变化。拼接后用 1×1 卷积压回 64 通道，
参数量只增加约 1.6 万，但省掉了"用 3 层卷积才凑出大感受野"的代价。

**② SE 通道注意力（reduction=8）**
对每个样本自适应地给 64/128/256/512 个特征通道加权。
ECG 里"该看 ST 段还是看 QRS"是**逐样本变化**的，静态卷积核难以同时兼顾；
SE 用全局池化拿到通道统计量，再经两层小 MLP 生成权重，代价约 1% 参数。

**③ Stochastic Depth（最大 0.1，逐块线性递增）**
训练时随机丢弃残差支路（保留恒等映射）。PTB-XL 只有约 1.8 万条训练样本，
而模型有 4.3 M 参数，这是抑制过拟合最便宜的手段，且推理时零额外开销。

**④ GAP + GMP 双池化**
只用全局平均池化会稀释掉局部异常（早搏、室性事件只出现在很短的片段里）；
补一路全局最大池化专门抓"最尖的那个响应"，两路拼接成 1024 维。

**⑤ 带 BN 的两层 MLP 头**
`Linear→BN→ReLU→Linear` 而不是单层线性，给 5 个标签之间留一个共享的非线性变换空间
（有助表达"MI 与 STTC 常共现"这类相关性），BN 稳定多标签训练。

### 3.3 参数量实测

| 模型 | 参数量 | 说明 |
|---|---|---|
| `cnn1d`（基线） | 38,597 | 三层卷积，对照用 |
| `inceptiontime1d`（对照） | 152,517 | 多尺度 Inception 块 |
| `ecg_resnet1d`（默认宽度） | 4,297,477 | exp2/exp4 等主实验 |
| **`ecg_resnet1d` wide（最终）** | **9,653,381** | exp13，widths 96/192/384/768 |

---

## 4. 训练策略（"效果好"的另一半）

结构决定上限，训练策略决定能否摸到上限。以下全部写进 `scripts/train.py`，可用配置开关：

| 组件 | 设置 | 理由 |
|---|---|---|
| 损失 | `BCEWithLogitsLoss` | 多标签标准做法；`BCEWithLogits` 比 `Sigmoid+BCE` 数值更稳 |
| 类别权重 | `pos_weight = N_neg/N_pos`（仅训练集统计） | 缓解 HYP(12%) 与 NORM(44%) 的不平衡；作为对比实验单独检验 |
| 优化器 | AdamW，`lr=1e-3`，`wd=0.01` | 解耦权重衰减，比 Adam 泛化更好 |
| 调度 | 3 epoch 线性 warmup + 余弦退火到 0 | warmup 避免早期 BN 统计量不稳时的大步长破坏 |
| 精度 | AMP (fp16 autocast + GradScaler) | 实测吞吐翻倍，显存减半 |
| 梯度裁剪 | `max_norm=5.0` | 防个别批次梯度爆炸 |
| EMA | 参数指数滑动平均，decay=0.999 | 权重平均通常能稳定提升 AUROC 1–2 个千分点 |
| 早停 | 监控**验证集 macro-AUROC**，patience=12，取最优 | 任务指标与早停指标一致；**测试集绝不参与** |
| 随机种子 | 42（模型初始化 / 数据顺序 / 增强） | 可复现 |

**数据增强**（仅训练集，batch 级张量操作，不侵入 Dataset）：
高斯噪声 σ=0.05、随机幅值缩放 ×[0.9,1.1]、随机时移 ±1 s、
随机置零 1 个导联（模拟导联脱落）、随机遮挡 10% 时间片段（TimeMasking）。

**推理端**：
- 用 EMA 权重预测；
- 可选 TTA：对 `{-0.2 s, 0, +0.2 s}` 三个平移版本取概率平均（对时移不变性做平滑）。
- 阈值默认 0.5，若调阈值只用**验证集**（这是 C 的职责边界）。

---

## 5. 实测性能与资源

在 RTX 4060 Laptop (8 GB) + i9-14900HX 上实测（`python -m src.models.smoke_test`）：

| 指标 | 数值 |
|---|---|
| batch=128 训练吞吐 | **≈ 2,328 样本/s**（55 ms/batch，fp16） |
| 训练峰值显存 | ≈ 568 MiB（batch=128） |
| 单 epoch 计算时间（17.5k 训练样本） | **≈ 8 s** |
| 60 epoch 主实验总耗时（含验证） | 约 10–15 分钟 |

显存余量极大，因此可以放心开多组对比实验和多 seed 集成。

### 5.1 实测结果（15 组实验中的节选，全部为真实训练产物）

模型选择只看验证集；最终报告只引用 exp13 的测试结果（fold 10，2,198 条，仅评估一次）：

| 实验 | 变量 | 验证 macro-AUROC | **测试 macro-AUROC** | 测试 macro-AUPRC | 测试 macro-F1 |
|---|---|---|---|---|---|
| exp1 | CNN1D 基线（38K） | 0.9221 | 0.9163 | 0.7988 | 0.7177 |
| exp2 | ECGResNet1D（4.3M） | 0.9215 | 0.9156 | 0.7960 | 0.6957 |
| exp3 | + pos_weight | 0.9234 | 0.9178 | 0.7977 | 0.7195 |
| exp4 | + 数据增强 | 0.9321 | 0.9264 | 0.8176 | 0.7299 |
| exp5 | 收缩容量 + 强正则 + 软标签 | 0.9289 | 0.9259 | 0.8172 | 0.7258 |
| **exp13** | **加宽主干（9.65M）+ 强正则** | **0.9344** | **0.9288** | **0.8201** | **0.7259** |

每类测试 AUROC（exp13，最终模型）：

| NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|
| 0.9499 | 0.9300 | 0.9405 | 0.9207 | 0.9030 |

### 5.2 结果分析（关键发现）

1. **单纯堆容量无效，容量与正则需要匹配**。exp2 参数量是 exp1 的 113 倍，
   测试 AUROC 反而低 0.0007（0.9156 vs 0.9163）。训练末 `train_loss=0.036`
   而验证损失仍在 0.41 徘徊，说明 1.7 万条训练样本撑不起 4.3 M 参数的模型，
   **过拟合是主要瓶颈**。exp13 在加宽到 9.65 M 的同时加强正则，验证
   macro-AUROC 才提升到 0.9344。
2. **数据增强是最大单一增益**。exp4 相对 exp2 提升 **+1.08 个百分点**
   （0.9156 → 0.9264），训练/验证损失差从 0.377 降到 0.261（见
   `outputs/figures/overfitting_diagnosis.png`）。这说明瓶颈在泛化而非容量。
3. **类别权重主要改善阈值化指标**。exp3 的 macro-F1 从 0.696 升到 0.720，
   召回从 0.660 升到 0.751，但 AUROC 只涨 0.002 —— 加权改变的是决策边界，
   不改变排序能力，与理论预期一致。
4. **收缩容量可换取效率**。exp5 用少 43% 的参数（2.47 M）达到与 exp4 相当的
   测试 AUROC（0.9259 vs 0.9264，差异在噪声范围内）。
5. **最难的类别是 HYP**（exp13 AUROC 0.9030），与其样本最少（262 条阳性）一致；
   NORM 最容易（0.9499）。

**主模型选择**：按验证集 macro-AUROC 最高者选取 exp13（0.9344），
随后在测试集上评估一次，得到 **macro-AUROC 0.9288 / macro-AUPRC 0.8201 /
macro-F1 0.7259**，落在 PTB-XL 文献报告的 ResNet 类基准区间（约 0.90–0.93）内。

---

## 6. 对比实验矩阵

通过"只改一个变量"保证因果清晰：

| 编号 | 配置 | 模型 | 变量 | 回答什么问题 |
|---|---|---|---|---|
| exp1 | `exp1_cnn1d_baseline` | CNN1D | — | 最低基线 |
| **exp2** | `exp2_ecg_resnet1d` | ECGResNet1D | 主实验 | 改进结构带来多少提升 |
| exp3 | `exp3_ecg_resnet1d_posweight` | ECGResNet1D | `pos_weight` 开/关 | 类别不平衡处理是否有效 |
| exp4 | `exp4_ecg_resnet1d_augment` | ECGResNet1D | 数据增强 开/关 | 正则化对过拟合的作用 |

（可选补充）exp5：`inceptiontime1d`，比较不同多尺度设计；
exp6：多 seed（42/43/44）集成，报告均值±标准差，用于说明结果稳定性。

所有实验固定同一份 `split.csv`、同一套早停规则，指标由 C 的评估脚本从预测 CSV 重算。

---

## 7. 模型侧需要的数据接口（给成员 A）

为保证并行开发，B 侧只需要 Dataset 满足：

```python
class PTBXLDataset(torch.utils.data.Dataset):
    def __len__(self) -> int: ...
    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        """返回 (signal, label, ecg_id)

        signal: float32, shape (12, 1000), 已按训练集统计量做导联级 z-score
        label : float32, shape (5,),   顺序 NORM/MI/STTC/CD/HYP
        ecg_id: int
        """
```

另外需要 `outputs/data/split.csv`（列 `ecg_id,patient_id,strat_fold,split`）。
若 A 的实现与上述签名不同，只需在 `scripts/train.py` 顶部加一层适配函数即可，模型代码无需改动。

---

## 8. 复现

```bash
# 0) 环境
python -m venv .venv && .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy pandas scipy scikit-learn matplotlib pyyaml tqdm

# 1) 模型自检（不依赖数据，验证结构/梯度/显存）
python -m src.models.smoke_test

# 2) 训练（数据就绪后）
python scripts/train.py --config configs/exp2_ecg_resnet1d.yaml
```

## 9. 参考文献

- Wagner et al. PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 2020. doi:10.1038/s41597-020-0495-6
- He et al. Deep Residual Learning for Image Recognition. CVPR 2016.（残差结构）
- Hu et al. Squeeze-and-Excitation Networks. CVPR 2018.（SE 通道注意力）
- Huang et al. InceptionTime: Finding AlexNet for Time Series Classification. *DMKD*, 2020.（多尺度并联）
- Huang et al. Deep Networks with Stochastic Depth. ECCV 2016.（DropPath）
