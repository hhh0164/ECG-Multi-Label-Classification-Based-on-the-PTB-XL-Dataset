"""RMSNorm 与基础归一化。"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """均方根归一化（Llama 系）。

    在 float32 下计算统计量，避免 bf16/fp16 下方差溢出。
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (h * self.weight.float()).to(dtype)

    def extra_repr(self) -> str:
        return f"dim={self.weight.numel()}, eps={self.eps}"
