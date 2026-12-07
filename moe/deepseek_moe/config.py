"""DeepSeekMoE 模型配置。

设计依据（arXiv:2401.06066）：

- §3.1 Fine-Grained Expert Segmentation (Eq. 6-8)
  把标准 FFN 的中间维度切成 ``m`` 份，得到 ``mN`` 个细粒度专家，
  同时把激活数从 ``K`` 提升到 ``mK``，保持总参数与计算量不变。
- §3.2 Shared Expert Isolation (Eq. 9-10)
  隔离 ``K_s`` 个共享专家对所有 token 恒激活，路由专家只激活 ``mK - K_s`` 个。
- §3.3 Load Balance (Eq. 12-16)
  专家级平衡损失 + 设备级平衡损失。

参数关系（论文口径）：
    n_routed_experts  = m * N
    expert_inter_dim  = d_ff_dense / m
    top_k_routed      = m * K - K_s
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class MoEConfig:
    """DeepSeekMoE 语言模型配置。"""

    # ---- 词表与位置 ----
    vocab_size: int = 32000
    max_seq_len: int = 2048

    # ---- 主干 ----
    d_model: int = 384
    n_layers: int = 10
    n_heads: int = 6                  # 查询头数
    n_kv_heads: int = 2               # KV 头数（GQA）
    head_dim: int = 64
    inter_dim: int = 1024             # 等价的 **dense** FFN 中间维，用于推导专家大小
    rope_theta: float = 10000.0

    # ---- MoE 结构 ----
    use_moe: bool = True
    moe_start_layer: int = 0          # 前若干层可用 dense FFN（DeepSeek-V2 常见做法）
    n_routed_experts: int = 64        # = m * N
    n_shared_experts: int = 2         # = K_s
    top_k_routed: int = 6             # = m * K - K_s
    expert_inter_dim: int | None = None   # None 时按 inter_dim / m 推导，见 m_split
    m_split: int = 4                  # 细粒度分割系数 m
    norm_topk_prob: bool = False      # 论文 Eq.7 用 softmax 原值，不做 top-k 重归一化
    routed_scaling_factor: float = 1.0
    score_function: str = "softmax"   # softmax（论文）| sigmoid（V2  вариант）

    # ---- 负载均衡（§3.3）----
    aux_loss_alpha: float = 0.01      # α1，专家级平衡损失系数
    seq_aux: bool = True              # 按序列而非全局 batch 统计 f_i / P_i
    n_device_groups: int = 8          # 设备组数 D（用于设备级平衡损失）
    dev_aux_loss_alpha: float = 0.001 # α2，设备级平衡损失系数

    # ---- 正则 ----
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True

    # ---- 训练/混合精度 ----
    router_dtype: str = "float32"     # 路由计算保持 fp32，避免 bf16 下 top-k 翻转

    # 记录用
    notes: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError(
                f"d_model({self.d_model}) must equal n_heads({self.n_heads}) * head_dim({self.head_dim})"
            )
        if self.n_kv_heads > self.n_heads or self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_kv_heads must divide n_heads")
        if self.expert_inter_dim is None:
            if self.inter_dim % self.m_split != 0:
                raise ValueError(
                    f"inter_dim({self.inter_dim}) must be divisible by m_split({self.m_split})"
                )
            self.expert_inter_dim = self.inter_dim // self.m_split

        if self.use_moe:
            if self.n_routed_experts < self.top_k_routed:
                raise ValueError("n_routed_experts must be >= top_k_routed")
            if self.n_device_groups > 0 and self.n_routed_experts % self.n_device_groups != 0:
                raise ValueError(
                    f"n_routed_experts({self.n_routed_experts}) must be divisible by "
                    f"n_device_groups({self.n_device_groups})"
                )

    # ---- 便捷属性 ----
    @property
    def expert_layer_mask(self) -> list[bool]:
        """每一层是否使用 MoE（其余层用 dense FFN）。"""
        return [self.use_moe and i >= self.moe_start_layer for i in range(self.n_layers)]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MoEConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_yaml(cls, path: str) -> "MoEConfig":
        """从 YAML 文件加载配置（未知字段会被忽略）。"""
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    # ---- 规模估算 ----
    def estimate_params(self) -> dict:
        """估算总参数与每 token 激活参数（用于与 ``model.num_parameters()`` 交叉校验）。"""
        d, inter = self.d_model, self.inter_dim
        # attention（GQA）：q / k / v / o
        q = d * self.n_heads * self.head_dim
        kv = 2 * d * self.n_kv_heads * self.head_dim
        o = self.n_heads * self.head_dim * d
        attn = q + kv + o
        # dense FFN（SwiGLU，3 个矩阵）
        dense_ffn = 3 * d * inter
        # MoE FFN
        e_inter = self.expert_inter_dim
        per_expert = 3 * d * e_inter
        moe_ffn_total = (self.n_routed_experts + self.n_shared_experts) * per_expert
        moe_ffn_active = (self.top_k_routed + self.n_shared_experts) * per_expert
        # 路由门控矩阵：每个 MoE 层 n_routed × d，且每个 token 都要用它打分 -> 计入 active
        router_gate = self.n_routed_experts * d

        mask = self.expert_layer_mask
        n_moe = sum(mask)
        n_dense = self.n_layers - n_moe

        # 归一化：每个 block 两个 RMSNorm，再加最后的输出 RMSNorm
        norms = self.n_layers * 2 * d + d

        total = (
            self.vocab_size * d
            + self.n_layers * attn
            + n_dense * dense_ffn
            + n_moe * moe_ffn_total
            + n_moe * router_gate
            + norms
        )
        active = (
            self.vocab_size * d
            + self.n_layers * attn
            + n_dense * dense_ffn
            + n_moe * moe_ffn_active
            + n_moe * router_gate
            + norms
        )
        return {
            "total_params": int(total),
            "active_params_per_token": int(active),
            "sparsity": round(1.0 - active / total, 3),
            "n_moe_layers": n_moe,
            "per_expert_params": int(per_expert),
        }
