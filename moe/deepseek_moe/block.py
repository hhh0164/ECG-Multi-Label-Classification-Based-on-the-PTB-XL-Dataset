"""Transformer 块：pre-norm + GQA + (MoE | Dense) FFN。"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import GroupedQueryAttention
from .config import MoEConfig
from .experts import SwiGLUExpert
from .moe_layer import DeepseekMoELayer
from .norm import RMSNorm


class TransformerBlock(nn.Module):
    """标准 decoder 块；``use_moe`` 决定 FFN 用稀疏 MoE 还是 dense。"""

    def __init__(self, config: MoEConfig, layer_idx: int, use_moe: bool) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.use_moe = use_moe
        self.norm1 = RMSNorm(config.d_model, config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.norm2 = RMSNorm(config.d_model, config.rms_norm_eps)

        if use_moe:
            self.ffn: nn.Module = DeepseekMoELayer(config)
        else:
            self.ffn = SwiGLUExpert(config.d_model, config.inter_dim, config.dropout)

        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        h, new_kv = self.attn(
            self.norm1(x), cos, sin,
            attention_mask=attention_mask, past_kv=past_kv, use_cache=use_cache,
        )
        x = x + self.dropout(h)

        if self.use_moe:
            ffn_out, aux = self.ffn(self.norm2(x))
            x = x + ffn_out
        else:
            aux = None
            x = x + self.ffn(self.norm2(x))
        return x, aux, new_kv
