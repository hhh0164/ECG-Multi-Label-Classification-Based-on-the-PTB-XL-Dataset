"""DeepSeekMoE 因果语言模型。

整体流程::

    tokens → Embedding → N × TransformerBlock(MoE 或 Dense)
           → RMSNorm → LM Head → logits

损失::

    L = CrossEntropy(logits, labels) + Σ_layers (L_ExpBal + L_DevBal)

辅助损失按论文 §3.3 由各 MoE 层返回后求和，系数已在层内乘上 α1/α2。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import precompute_rope_tables
from .block import TransformerBlock
from .config import MoEConfig
from .moe_layer import DeepseekMoELayer
from .norm import RMSNorm


@dataclass
class MoEOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    ce_loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    past_kv: list | None = None


class DeepseekMoEForCausalLM(nn.Module):
    """按论文架构组装的语言模型。"""

    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        mask = config.expert_layer_mask
        self.layers = nn.ModuleList(
            [TransformerBlock(config, i, use_moe=mask[i]) for i in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        cos, sin = precompute_rope_tables(
            config.head_dim, config.max_seq_len, config.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.post_init()

    # ------------------------------------------------------------------
    def post_init(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, mean=0.0, std=0.02)
        # 残差缩放：深层模型输出投影缩小，缓解深层梯度爆炸
        std = 0.02 / (2 * self.config.n_layers) ** 0.5
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=std)
        # 路由门控重新初始化（post_init 的 0.02 已足够，这里保持显式）
        for m in self.modules():
            if hasattr(m, "gate") and isinstance(getattr(m, "gate"), nn.Parameter):
                nn.init.normal_(m.gate, mean=0.0, std=0.02)

    # ------------------------------------------------------------------
    def _build_causal_mask(
        self, batch: int, seq: int, attention_mask: torch.Tensor | None, device
    ) -> torch.Tensor | None:
        if attention_mask is None:
            return None
        # attention_mask: (B, S) 中 1=保留, 0=padding
        pad = attention_mask[:, None, None, :].to(torch.bool)
        causal = torch.tril(torch.ones(seq, seq, device=device, dtype=torch.bool))
        allowed = pad & causal[None, None, :, :]
        mask = torch.zeros(batch, 1, seq, seq, device=device, dtype=torch.float32)
        mask.masked_fill_(~allowed, float("-inf"))
        return mask

    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
        past_kv: list | None = None,
    ) -> MoEOutput:
        b, s = input_ids.shape
        x = self.embed_tokens(input_ids)

        attn_mask = self._build_causal_mask(b, s, attention_mask, input_ids.device)

        aux_total = x.new_zeros(())
        new_kvs = [] if use_cache else None
        for i, block in enumerate(self.layers):
            pk = past_kv[i] if past_kv is not None else None
            x, aux, kv = block(
                x, self.rope_cos, self.rope_sin,
                attention_mask=attn_mask, past_kv=pk, use_cache=use_cache,
            )
            if aux is not None:
                aux_total = aux_total + aux
            if use_cache:
                new_kvs.append(kv)

        x = self.norm(x)
        logits = self.lm_head(x)

        ce = None
        loss = None
        if labels is not None:
            ce = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                labels.reshape(-1),
                ignore_index=-100,
            )
            loss = ce + aux_total

        return MoEOutput(
            logits=logits, loss=loss, ce_loss=ce, aux_loss=aux_total, past_kv=new_kvs
        )

    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """极简自回归生成（带 KV cache），用于验证模型可推理。"""
        self.eval()
        out = input_ids
        past = None
        for _ in range(max_new_tokens):
            cur = out[:, -1:] if past is not None else out
            res = self.forward(cur, use_cache=True, past_kv=past)
            past = res.past_kv
            logits = res.logits[:, -1, :].float()
            if temperature <= 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = logits.softmax(dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            out = torch.cat([out, next_id], dim=-1)
            if eos_token_id is not None and (next_id == eos_token_id).all():
                break
        return out

    # ------------------------------------------------------------------
    def moe_layers(self) -> list[DeepseekMoELayer]:
        return [m for m in self.modules() if isinstance(m, DeepseekMoELayer)]

    def set_stats_collection(self, enabled: bool) -> None:
        for m in self.moe_layers():
            m.collect_stats = enabled

    def num_parameters(self, exclude_embeddings: bool = False) -> dict:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed_tokens.weight.numel()
        if not self.config.tie_embeddings:
            emb += self.lm_head.weight.numel()
        total_no_emb = total - emb

        estimated = self.config.estimate_params()
        active = estimated["active_params_per_token"]
        if exclude_embeddings:
            active -= emb
        return {
            "total": total,
            "total_excluding_embeddings": total_no_emb,
            "active_per_token": active,
            "active_excluding_embeddings": active - emb,
            "sparsity": round(1.0 - active / total, 3),
        }
