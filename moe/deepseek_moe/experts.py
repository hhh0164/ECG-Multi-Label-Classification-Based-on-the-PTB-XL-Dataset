"""专家 FFN。

MoE 中的「专家」本质上就是一个更小的 FFN。DeepSeekMoE 的细粒度分割
把标准 FFN 的中间维从 ``inter_dim`` 切成 ``m`` 份，所以单个专家的
隐藏维是 ``inter_dim / m``，而专家数变成 ``mN``。

采用 SwiGLU 结构（与 Llama/DeepSeek 一致）：
    FFN(x) = W_down( SiLU(W_gate x) ⊙ W_up x )
每个专家有 3 个权重矩阵，无 bias。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUExpert(nn.Module):
    """单个 SwiGLU 专家（也用作 dense FFN 与共享专家）。"""

    def __init__(self, d_model: int, d_hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, d_hidden, bias=False)
        self.up = nn.Linear(d_model, d_hidden, bias=False)
        self.down = nn.Linear(d_hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self._init_weights(d_model)

    def _init_weights(self, d_model: int) -> None:
        # 与 Llama 一致的截断正态初始化
        std = (2.0 / (5.0 * d_model)) ** 0.5
        for w in (self.gate.weight, self.up.weight, self.down.weight):
            nn.init.normal_(w, mean=0.0, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class GroupedExperts(nn.Module):
    """把所有路由专家的权重堆叠成三维张量，用 batched matmul 计算。

    为什么这样做：若把每个专家实现为独立的 ``nn.Linear`` 并逐个循环，
    在 64 专家 × 10 层的配置下每步要发起约 640 次 kernel 调用，
    Python 与 kernel 启动开销会把稀疏计算的优势完全吃掉
    （实测：比同等参数的 dense 慢 2 倍）。

    堆叠后同一批专家的 FFN 只需 ``3 × ceil(max_capacity/chunk)`` 次 ``bmm``，
    kernel 调用数从 O(专家数) 降到 O(分块数)。

    参数布局::

        gate_w : (n_experts, d_model, d_hidden)
        up_w   : (n_experts, d_model, d_hidden)
        down_w : (n_experts, d_hidden, d_model)
    """

    def __init__(self, n_experts: int, d_model: int, d_hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.dropout = nn.Dropout(dropout)

        self.gate_w = nn.Parameter(torch.empty(n_experts, d_model, d_hidden))
        self.up_w = nn.Parameter(torch.empty(n_experts, d_model, d_hidden))
        self.down_w = nn.Parameter(torch.empty(n_experts, d_hidden, d_model))
        std = (2.0 / (5.0 * d_model)) ** 0.5
        for w in (self.gate_w, self.up_w, self.down_w):
            nn.init.normal_(w, mean=0.0, std=std)

    def forward_padded(self, padded: torch.Tensor, chunk: int = 256) -> torch.Tensor:
        """padded: ``(n_experts, capacity, d_model)`` -> 同形状输出。

        按 ``capacity`` 分块做 bmm，避免负载不均时 padding 过大撑爆显存。
        """
        capacity = padded.shape[1]
        outs = []
        for start in range(0, capacity, chunk):
            p = padded[:, start : start + chunk]
            g = torch.bmm(p, self.gate_w)
            u = torch.bmm(p, self.up_w)
            outs.append(torch.bmm(F.silu(g) * u, self.down_w))
        if len(outs) == 1:
            y = outs[0]
        else:
            y = torch.cat(outs, dim=1)
        return self.dropout(y)

    def expert_weights(self, expert_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """取出单个专家的 (gate, up, down) 权重，便于逐专家分析或对照实现。"""
        return self.gate_w[expert_idx], self.up_w[expert_idx], self.down_w[expert_idx]

