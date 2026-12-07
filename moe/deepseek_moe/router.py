"""路由门控与负载均衡损失（Paper §3.1 Eq.8, §3.3 Eq.12-16）。

门控（论文 Eq.8）::

    s_{i,t} = Softmax_i( u_t^T e_i )          # 在**全部**路由专家上做 softmax
    g_{i,t} = s_{i,t}  if s_{i,t} ∈ TopK({s_{j,t}}, K') else 0

注意两个易错点：
1. 论文的 g 直接取全局 softmax 的值，**不做 top-k 后重归一化**
   （``norm_topk_prob=False`` 时如此，这一默认与其公式一致）；
2. TopK 只在**路由专家**上做，共享专家不参与路由（见 ``moe_layer``）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MoEConfig


class TopKRouter(nn.Module):
    """Top-K 路由门控。"""

    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        self.n_routed = config.n_routed_experts
        self.top_k = config.top_k_routed
        self.score_function = config.score_function
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.router_dtype = (
            torch.float32 if config.router_dtype == "float32" else None
        )

        self.gate = nn.Parameter(torch.empty(self.n_routed, config.d_model))
        nn.init.normal_(self.gate, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor):
        """x: ``(B, S, d_model)``。

        Returns
        -------
        topk_weight : (B, S, top_k)
        topk_index  : (B, S, top_k)
        scores      : (B, S, n_routed)  全专家分数（用于负载均衡损失）
        """
        dtype = x.dtype
        h = x
        if self.router_dtype is not None:
            # 路由打分在 fp32 下进行：bf16 下 softmax 排序容易翻转，导致训练不稳定
            h = h.float()
        logits = F.linear(h, self.gate.to(h.dtype))          # (B, S, N')

        if self.score_function == "softmax":
            scores = logits.softmax(dim=-1)
        elif self.score_function == "sigmoid":
            scores = logits.sigmoid()
        else:
            raise ValueError(f"unknown score_function: {self.score_function}")

        topk_weight, topk_index = torch.topk(scores, self.top_k, dim=-1)

        if self.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weight = topk_weight * self.routed_scaling_factor
        return topk_weight.to(dtype), topk_index, scores.to(dtype)


# ----------------------------------------------------------------------------
# 负载均衡损失
# ----------------------------------------------------------------------------
def expert_balance_loss(
    scores: torch.Tensor,
    topk_index: torch.Tensor,
    alpha: float,
    seq_aux: bool = True,
) -> torch.Tensor:
    """专家级平衡损失（Eq.12-14）。

    ``L = α1 * Σ_i f_i * P_i``，其中

    - ``f_i = N' / (K' * T) * Σ_t 1(token t 选择专家 i)``  —— 实际负载频率
    - ``P_i = 1/T * Σ_t s_{i,t}``                       —— 平均门控概率

    ``seq_aux=True`` 时按序列独立统计再平均（DeepSeek-V2 做法，降低 batch 组成
    对统计量的影响）；否则在整个 batch 上统计。
    """
    n_routed = scores.shape[-1]
    top_k = topk_index.shape[-1]

    if seq_aux and scores.dim() == 3:
        b, s, _ = scores.shape
        hits = F.one_hot(topk_index, num_classes=n_routed).float().sum(dim=2)  # (B, S, N)
        f = hits.mean(dim=1) * (n_routed / top_k)                              # (B, N)
        p = scores.mean(dim=1)                                                 # (B, N)
        return alpha * (f * p).sum(dim=-1).mean()

    # 对 (..., top_k, N) 沿除最后一维外的所有维度求和 -> (N,)
    reduce_dims = tuple(range(topk_index.dim()))
    hits = F.one_hot(topk_index, num_classes=n_routed).float().sum(dim=reduce_dims)
    total_tokens = topk_index.numel() // top_k
    f = hits * (n_routed / (top_k * total_tokens))
    p = scores.reshape(-1, n_routed).mean(dim=0)
    return alpha * (f * p).sum()


def device_balance_loss(
    scores: torch.Tensor,
    topk_index: torch.Tensor,
    n_groups: int,
    alpha: float,
    seq_aux: bool = True,
) -> torch.Tensor:
    """设备级平衡损失（Eq.15-16）。

    ``L = α2 * Σ_i f'_i * P'_i``，其中

    - ``f'_i = 1/|E_i| * Σ_{j∈E_i} f_j`` （组内**平均**）
    - ``P'_i = Σ_{j∈E_i} P_j``            （组内**求和**）

    这种不对称是论文原文的写法：约束的是「设备间的计算量均衡」，而不是
    每个专家都必须等负载。
    """
    n_routed = scores.shape[-1]
    if n_groups <= 1 or n_routed % n_groups != 0:
        return scores.new_zeros(())

    top_k = topk_index.shape[-1]
    group_size = n_routed // n_groups

    if seq_aux and scores.dim() == 3:
        hits = F.one_hot(topk_index, num_classes=n_routed).float().sum(dim=2)  # (B,S,N)
        f = hits.mean(dim=1) * (n_routed / top_k)                              # (B,N)
        p = scores.mean(dim=1)                                                 # (B,N)
        f_g = f.view(f.shape[0], n_groups, group_size).mean(dim=-1)            # (B,D)
        p_g = p.view(p.shape[0], n_groups, group_size).sum(dim=-1)             # (B,D)
        return alpha * (f_g * p_g).sum(dim=-1).mean()

    hits = F.one_hot(topk_index, num_classes=n_routed).float().sum(
        dim=tuple(range(topk_index.dim()))
    )
    total_tokens = topk_index.numel() // top_k
    f = hits * (n_routed / (top_k * total_tokens))
    p = scores.reshape(-1, n_routed).mean(dim=0)
    f_g = f.view(n_groups, group_size).mean(dim=-1)
    p_g = p.view(n_groups, group_size).sum(dim=-1)
    return alpha * (f_g * p_g).sum()
