# DeepSeekMoE 复现与设计说明

按论文 **DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts
Language Models**（Dai et al., arXiv:2401.06066）实现的稀疏 MoE 语言模型，
含结构实现、负载均衡、自检、性能基准与可训练性验证。

所有数字均为本机实测（RTX 4060 Laptop 8 GB + torch 2.11 + CUDA 12.8），
可用文末命令复现。

---

## 1. 论文要解决什么

标准 MoE（如 GShard）从 N 个专家中激活 top-K 个。问题是：**专家不够专精**。
当专家数量有限时，一个专家会被分配风格差异很大的 token，不得不在同一组参数里
塞进彼此冲突的知识，最终每个专家都变成"什么都懂一点"。

论文用两个策略提升专业化程度，且**不增加总参数与计算量**。

### 1.1 细粒度专家分割（Eq.6–8）

把每个专家的 FFN 中间维切成 `m` 份，得到 `mN` 个小专家；同时把激活数从 `K` 提到 `mK`。

```
h_t = Σ_{i=1..mN} g_{i,t} · FFN_i(u_t) + u_t          (Eq.6)
g_{i,t} = s_{i,t}  if s_{i,t} ∈ TopK({s_{j,t}}, mK) else 0   (Eq.7)
s_{i,t} = Softmax_i( u_t^T e_i )                       (Eq.8)
```

**关键不变量**：总专家参数 `mN × (d_ff/m) = N × d_ff`，激活参数 `mK × (d_ff/m) = K × d_ff`。
参数预算与计算预算都不变，变的是**组合灵活度**：

| 配置 | 可选激活组合数 |
|---|---|
| N=16, top-2 | C(16,2) = **120** |
| m=4 分割后：64 专家, top-8 | C(64,8) = **4,426,165,368** |

组合空间提升约 3700 万倍 —— 这才是"专精"的来源：模型可以组合出高度特化的专家子集，
而不必让某个专家独自应付所有情况。

### 1.2 共享专家隔离（Eq.9–10）

不同 token 总有一些共通知识，若不隔离，多个路由专家会各自重复学一遍，造成参数冗余。
因此固定 `K_s` 个共享专家对所有 token 恒激活，同时把路由专家激活数减为 `mK - K_s`：

```
h_t = Σ_{i=1..K_s} FFN_i(u_t) + Σ_{i=K_s+1..mN} g_{i,t}·FFN_i(u_t) + u_t   (Eq.9)
```

于是路由专家可以把参数全部用于"差异化"知识。

### 1.3 代价：必须做负载均衡（§3.3）

路由是学出来的，天然倾向于少数专家（路由坍缩）。论文给了两级损失：

```
L_ExpBal = α₁ Σ_{i=1..N'} f_i · P_i
    f_i = N'/(K'T) · Σ_t 1(token t 选专家 i)      # 实际负载频率
    P_i = (1/T) · Σ_t s_{i,t}                     # 平均门控概率
    N' = mN - K_s,  K' = mK - K_s

L_DevBal = α₂ Σ_{i=1..D} f'_i · P'_i
    f'_i = (1/|E_i|) Σ_{j∈E_i} f_j                # 组内**平均**
    P'_i = Σ_{j∈E_i} P_j                          # 组内**求和**
```

设备级损失里 `f'` 取平均、`P'` 取求和，这个不对称是原文写法，容易被抄错：
它约束的是"设备间计算量均衡"，而不是"每个专家都必须等负载"。

---

## 2. 本实现的架构

```
input_ids
   └─ Embedding (tie with LM head)
   └─ N × TransformerBlock
        ├─ RMSNorm → GQA + RoPE → 残差
        └─ RMSNorm → DeepseekMoELayer → 残差
             ├─ K_s 个共享专家（SwiGLU，恒激活）
             └─ N' 个路由专家（SwiGLU，top-K' 加权）
                  └─ TopKRouter: softmax over N' → topK
   └─ RMSNorm → LM Head
```

参考配置（`scripts/benchmark.py`）：

| 项 | 值 |
|---|---|
| d_model / layers | 384 / 10 |
| heads | 6 Q heads × 64，2 KV heads（GQA） |
| dense 等价 FFN 中间维 | 1024 |
| 分割系数 m | 4 → 每个专家隐藏维 **256** |
| 路由专家 N' | **64** |
| 共享专家 K_s | **2** |
| top-K' | **6** |
| **总参数** | **211,115,904** |
| **每 token 激活** | **40,066,944（19%）** |
| **稀疏度** | **81%** |

注意 `N'` 与 `K'` 的定义差：config 里的 `n_routed_experts` 是**路由专家数**（= mN − K_s），
`top_k_routed` 是**路由激活数**（= mK − K_s），这样与论文的 N'、K' 直接对应。

---

## 3. 关键实现决策

### 3.1 性能：从"比 dense 慢 2 倍"到"快 1.88 倍"

第一版把每个专家实现成独立的 `nn.Linear` 并循环调用。实测**同等总参数下比 dense 慢 2.08 倍**
（1.381 s/step vs 0.712 s/step）：64 专家 × 10 层 ≈ 每步 640 次 kernel 启动，
Python 与 launch 开销把稀疏计算的优势完全吃掉。

改为把路由专家权重堆叠成 `(N', d, h)` 三维张量后：

1. 把 `T×K'` 个 (token, expert) 对按专家排序；
2. scatter 成 `(N', capacity, d)` 的 padded 张量；
3. 一次 **batched matmul**（按 capacity 分块）算完所有专家；
4. gather 回原顺序、乘门控权重、`index_add` 累加。

kernel 调用从 O(专家数) 降到 O(分块数)，单步降到 0.685 s，**反超 dense 1.88 倍**。
正确性由 `batched dispatch == naive loop` 测试守住（实测最大误差 7.45e-09）。

| | 总参数 | 每 token 激活 | 单步耗时 | 相对速度 |
|---|---|---|---|---|
| MoE（堆叠 bmm） | 211.1 M | 40.1 M | **0.685 s** | **1.88×** |
| MoE（逐专家循环） | 211.1 M | 40.1 M | 1.381 s | 0.52× |
| Dense（同容量） | 210.9 M | 210.9 M | 1.290 s | 1.00× |

### 3.2 门控不重归一化

论文 Eq.7 的 `g` 直接取**全局 softmax** 的值，不做 top-k 后重归一化。
本实现默认 `norm_topk_prob=False` 与之对齐（可开关）。这点与某些 GShard 实现不同。

### 3.3 路由打分用 fp32

bf16 下 softmax 后的排序容易翻转，导致同一 token 在不同 step 被分到不同专家、训练不稳。
`TopKRouter` 内部把 hidden 与 gate 转 fp32 再打分（`router_dtype="float32"`）。

### 3.4 不做 token dropping

论文训练时不丢弃超容量 token。本实现同样全部保留，仅用辅助损失约束均衡。

### 3.5 与论文的差异（有意为之）

| 论文 | 本实现 | 原因 |
|---|---|---|
| 原始注意力 | GQA + RoPE | 更现代、KV cache 更省，与 MoE 正交 |
| 未指定激活函数 | SwiGLU | 与 Llama/DeepSeek 系一致 |
| LayerNorm | RMSNorm | 更省算 |
| 多机专家并行 | 单卡 | 复现范围限于单卡可验证部分 |

---

## 4. 验证结果

### 4.1 结构自检：17 项全部通过

```
[PASS] forward logits shape          [PASS] all params receive grad
[PASS] causal mask: prefix unaffected by future token
[PASS] Eq.12-14: uniform routing gives L=alpha   (L=0.500000 vs alpha=0.5)
[PASS] Eq.12-14: collapse increases loss         (L=4.0000 expected=4.0)
[PASS] Eq.15-16: device loss matches manual calc (L=1.000000 expected=1.0)
[PASS] N'=1,K'=1 degenerates to dense FFN        (max err=0.00e+00)
[PASS] batched dispatch == naive loop            (max err=7.45e-09)
[PASS] total params matches config estimate      (actual=156,992 est=156,992)
...
17 passed, 0 failed
```

其中三项是配方正确性的硬证据：
- 完全均衡时 `L = α`、路由坍缩时 `L = N'α`，说明 Eq.12–14 归一化写对了；
- 设备级损失与手算的 `f'·P'` 一致，说明那个"平均/求和不对称"没抄错；
- 单专家配置退化为 plain FFN（误差 0），说明门控与残差路径无多余缩放。

### 4.2 可训练性与专家分化（合成任务）

任务：4 种模式，各自独占 32 个 token 且使用不同转移规则（+1 / +2 / −1 / ×2+1），
模型必须识别模式才能预测下一个 token。训练 400 步（15.4 秒，模型 3.56 M 参数）：

| 指标 | 结果 |
|---|---|
| 验证 CE（随机基线 ln128 = 4.85） | 4.106 → **0.0013** |
| 死亡专家数（4 层 × 16 专家） | **0** |
| 专家负载 CV（层 0→3） | 0.512 / 0.317 / 0.282 / 0.153 |
| 最忙专家份额（均匀应 6.25%） | 8.5% – 13.0% |

不同模式确实偏好不同专家（最后一层 top-1）：

```
mode 0 -> experts 1 (12.1%), 11 (11.0%), 14 (9.4%)
mode 1 -> experts 10 (12.5%), 3 (10.4%),  7 (9.4%)
mode 2 -> experts 15 (15.8%), 1 (12.5%),  8 (11.2%)
mode 3 -> experts 0 (20.1%),  4 (18.5%),  3 (9.9%)
```

需要诚实说明：这里是**部分专业化**而非完全分离（expert 1 同时服务 mode 0/2）。
原因是负载均衡损失本身鼓励均匀、且该任务用低层特征就能区分，不需要强分化。
这符合论文的定位——均衡损失是在"专精"与"不坍缩"之间取平衡，而非强制正交。

### 4.3 吞吐

| 配置 | 单步 | 吞吐 | 峰值显存 |
|---|---|---|---|
| bs=4, seq=512 | 0.341 s | 6,008 tok/s | 6,045 MiB |
| bs=8, seq=512 | 2.230 s | 1,836 tok/s | 8,764 MiB ⚠ 超出物理显存，计时不可信 |

结论：该 211 M 配置在 8 GB 卡上 **bs=4 是可用上限**，bs=8 会溢出到共享内存并严重掉速。

---

## 5. 使用

```python
from deepseek_moe import MoEConfig, DeepseekMoEForCausalLM

cfg = MoEConfig(
    vocab_size=32000, d_model=384, n_layers=10,
    n_heads=6, n_kv_heads=2, head_dim=64,
    inter_dim=1024, m_split=4,          # 专家隐藏维 = 1024/4 = 256
    n_routed_experts=64, n_shared_experts=2, top_k_routed=6,
    n_device_groups=8,
)
model = DeepseekMoEForCausalLM(cfg)
print(model.num_parameters())   # total / active_per_token / sparsity
```

```python
# 前向 + 损失（CE 与负载均衡损失已自动相加）
out = model(input_ids, labels=labels)
out.loss.backward()
print(out.ce_loss.item(), out.aux_loss.item())   # 两者的分项值
```

复现命令：

```bash
python tests/test_moe.py                    # 17 项结构自检
python scripts/benchmark.py --batch 4 --seq 512   # 规模/显存/吞吐
python scripts/compare_dense.py             # 同容量 MoE vs Dense
python scripts/train_demo.py                # 可训练性 + 专家分化分析
```

---

## 6. 局限与后续方向

1. **单卡、无专家并行**。论文的完整形态依赖多机专家并行（device-limited routing），
   本实现只有 device-level 平衡损失，没有跨设备通信逻辑。
2. **未引入 DeepSeek-V2 的改进**：sigmoid 门控 + 可学习偏置做无辅助损失的均衡、
   device-limited routing、MLA 注意力，都不在此范围内（`score_function="sigmoid"` 已预留）。
3. **capacity 按最忙专家动态决定**，负载极端不均时 padding 会浪费计算；
   生产实现通常配合 capacity factor 或 fused MoE kernel（Megablocks/Tutel）。
4. **未在真实语料上评测**。这里验证的是"结构正确、可训练、稀疏计算确实更快"，
   而非下游能力，不具备与论文数值可比性。

## 7. 文件结构

```
moe/
├── deepseek_moe/
│   ├── config.py       MoEConfig（含参数预算自估算）
│   ├── experts.py      SwiGLUExpert / GroupedExperts（堆叠 bmm）
│   ├── router.py       TopKRouter + ExpBal/DevBal（Eq.12-16）
│   ├── moe_layer.py    DeepseekMoELayer（共享专家 + 路由专家）
│   ├── attention.py    GQA + RoPE
│   ├── norm.py         RMSNorm
│   ├── block.py        TransformerBlock
│   └── model.py        DeepseekMoEForCausalLM（含 generate）
├── tests/test_moe.py           17 项自检
├── scripts/
│   ├── benchmark.py            规模/显存/吞吐
│   ├── compare_dense.py        同容量 MoE vs Dense
│   └── train_demo.py           合成任务训练 + 专家分化
└── README.md
```

## 参考

- Dai et al. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts
  Language Models.* arXiv:2401.06066, 2024.
- 相关：Shazeer et al. *Outrageously Large Neural Networks*（MoE 与路由坍缩问题）,
  Fedus et al. *Switch Transformers*（容量因子与 token dropping）,
  DeepSeek-AI *DeepSeek-V2*（sigmoid 门控、device-limited routing、MLA）。
