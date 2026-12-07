"""ECG 用的 MoE 前馈层（按 DeepSeekMoE 论文实现，适配 1D CNN 的 (B, C, T) 张量）。

与 LLM 版（``D:\\医学人工智能\\moe``）的唯一区别是张量布局：
这里把 ``(B, C, T)`` 的**每个时间位置**当作一个 token（B*T 个，每个 C 维），
走 MoE 后再转回 ``(B, C, T)``。公式与论文一致：

    h_t = Σ_shared FFN_i(u_t) + Σ_routed g_{i,t} FFN_i(u_t) + u_t
    L_ExpBal = α1 Σ f_i P_i,  L_DevBal = α2 Σ f'_i P'_i

为便于与 dense 对照做「每 token 激活参数量相等」的对齐，专家使用两矩阵 FFN
（``d → h → d``）而不是 SwiGLU 三矩阵。
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# 专家
# ----------------------------------------------------------------------------
class Expert(nn.Module):
    """两矩阵 FFN 专家：d → h → d。"""

    def __init__(self, d_model: int, d_hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_hidden, bias=False)
        self.fc2 = nn.Linear(d_hidden, d_model, bias=False)
        for w in (self.fc1.weight, self.fc2.weight):
            nn.init.normal_(w, mean=0.0, std=(2.0 / d_model) ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)))

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class DenseFFN1D(nn.Module):
    """dense 对照：每个时间位置过同一个 FFN。

    与 MoE 版对齐「每 token 激活参数量」：
        dense: 2 * d * hidden
        MoE  : (top_k + n_shared) * 2 * d * expert_hidden
    """

    def __init__(self, d_model: int, d_hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_hidden, bias=False)
        self.fc2 = nn.Linear(d_hidden, d_model, bias=False)
        for w in (self.fc1.weight, self.fc2.weight):
            nn.init.normal_(w, mean=0.0, std=(2.0 / d_model) ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T) -> (B, C, T)，沿通道维做前馈。"""
        h = x.transpose(1, 2)                 # (B, T, C)
        h = self.fc2(F.silu(self.fc1(h)))
        return h.transpose(1, 2)

    @property
    def active_params_per_token(self) -> int:
        return self.fc1.weight.numel() + self.fc2.weight.numel()


class GroupedExperts(nn.Module):
    """把路由专家权重堆叠成三维张量，用 batched matmul 计算（避免逐专家循环）。"""

    def __init__(self, n_experts: int, d_model: int, d_hidden: int) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.w1 = nn.Parameter(torch.empty(n_experts, d_model, d_hidden))
        self.w2 = nn.Parameter(torch.empty(n_experts, d_hidden, d_model))
        std = (2.0 / d_model) ** 0.5
        nn.init.normal_(self.w1, mean=0.0, std=std)
        nn.init.normal_(self.w2, mean=0.0, std=std)

    def forward_padded(self, padded: torch.Tensor, chunk: int = 512) -> torch.Tensor:
        """padded: (n_experts, capacity, d_model) -> 同形状。"""
        capacity = padded.shape[1]
        outs = []
        for start in range(0, capacity, chunk):
            p = padded[:, start : start + chunk]
            outs.append(torch.bmm(F.silu(torch.bmm(p, self.w1)), self.w2))
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)


# ----------------------------------------------------------------------------
# 路由与负载均衡
# ----------------------------------------------------------------------------
class TopKRouter(nn.Module):
    """门控：全局 softmax 后取 top-k（论文 Eq.7，不做重归一化）。"""

    def __init__(self, d_model: int, n_experts: int, top_k: int) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Parameter(torch.empty(n_experts, d_model))
        nn.init.normal_(self.gate, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor):
        # 路由打分保持 fp32：AMP 下 fp16/bf16 的 softmax 排序易翻转
        logits = F.linear(x.float(), self.gate.float())
        scores = logits.softmax(dim=-1)
        w, idx = torch.topk(scores, self.top_k, dim=-1)
        return w.to(x.dtype), idx, scores.to(x.dtype)


def expert_balance_loss(scores: torch.Tensor, topk_index: torch.Tensor, alpha: float) -> torch.Tensor:
    """专家级平衡损失（Eq.12-14），按序列统计以避免 batch 组成波动。"""
    n_routed = scores.shape[-1]
    top_k = topk_index.shape[-1]
    hits = F.one_hot(topk_index, num_classes=n_routed).float().sum(dim=2)   # (B,S,N)
    f = hits.mean(dim=1) * (n_routed / top_k)                               # (B,N)
    p = scores.mean(dim=1)                                                  # (B,N)
    return alpha * (f * p).sum(dim=-1).mean()


def device_balance_loss(
    scores: torch.Tensor, topk_index: torch.Tensor, n_groups: int, alpha: float
) -> torch.Tensor:
    """设备级平衡损失（Eq.15-16）：f' 组内平均、P' 组内求和。"""
    n_routed = scores.shape[-1]
    if n_groups <= 1 or n_routed % n_groups != 0:
        return scores.new_zeros(())
    top_k = topk_index.shape[-1]
    g = n_routed // n_groups
    hits = F.one_hot(topk_index, num_classes=n_routed).float().sum(dim=2)   # (B,S,N)
    f = hits.mean(dim=1) * (n_routed / top_k)                               # (B,N)
    p = scores.mean(dim=1)                                                  # (B,N)
    b = f.shape[0]
    f_g = f.view(b, n_groups, g).mean(dim=-1)                               # (B,D)
    p_g = p.view(b, n_groups, g).sum(dim=-1)                                # (B,D)
    return alpha * (f_g * p_g).sum(dim=-1).mean()


# ----------------------------------------------------------------------------
# MoE 层（时间维 token）
# ----------------------------------------------------------------------------
class MoELayer1D(nn.Module):
    """把 (B, C, T) 的每个时间位置作为 token 送入 MoE。"""

    def __init__(
        self,
        d_model: int,
        n_routed: int = 64,
        top_k: int = 3,
        n_shared: int = 1,
        expert_hidden: int = 128,
        aux_alpha: float = 0.01,
        dev_aux_alpha: float = 0.001,
        n_device_groups: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_routed = n_routed
        self.top_k = top_k
        self.n_shared = n_shared
        self.aux_alpha = aux_alpha
        self.dev_aux_alpha = dev_aux_alpha
        self.n_device_groups = n_device_groups

        self.shared_experts = nn.ModuleList(
            [Expert(d_model, expert_hidden) for _ in range(n_shared)]
        )
        self.routed_experts = GroupedExperts(n_routed, d_model, expert_hidden)
        self.router = TopKRouter(d_model, n_routed, top_k)

    # -- 分发 --------------------------------------------------------------
    def _dispatch(
        self, flat: torch.Tensor, topk_weight: torch.Tensor, topk_index: torch.Tensor
    ) -> torch.Tensor:
        t, k = topk_index.shape
        d = flat.shape[-1]
        device = flat.device
        total = t * k

        flat_idx = topk_index.reshape(-1)
        order = torch.argsort(flat_idx, stable=True)
        sorted_experts = flat_idx[order]
        token_of_pair = torch.arange(t, device=device).repeat_interleave(k)[order]
        sorted_w = topk_weight.reshape(-1).to(flat.dtype)[order]

        counts = torch.bincount(sorted_experts, minlength=self.n_routed)
        capacity = int(counts.max().item())
        if capacity == 0:
            return torch.zeros_like(flat)

        starts = torch.zeros(self.n_routed + 1, dtype=torch.long, device=device)
        starts[1:] = counts.cumsum(0)
        pos = torch.arange(total, device=device) - starts[sorted_experts]

        padded = flat.new_zeros(self.n_routed, capacity, d)
        padded = padded.index_put(
            (sorted_experts, pos), flat.index_select(0, token_of_pair)
        )
        y = self.routed_experts.forward_padded(padded)
        y_sel = y[sorted_experts, pos] * sorted_w.unsqueeze(-1)

        out = flat.new_zeros(t, d)
        return out.index_add(0, token_of_pair, y_sel)

    # -- 前向 --------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (B, C, T) -> (增量输出 (B,C,T), 辅助损失标量)。"""
        b, c, t = x.shape
        tok = x.transpose(1, 2).reshape(b * t, c)        # (B*T, C)

        # 共享专家：恒激活
        shared = torch.zeros_like(tok)
        for e in self.shared_experts:
            shared = shared + e(tok)

        # 路由专家：top-k
        w, idx, scores = self.router(tok)                # (B*T, k)
        routed = self._dispatch(tok, w, idx)

        out = (shared + routed).view(b, t, c).transpose(1, 2)

        # 辅助损失（按序列维度 = 时间维统计）
        sc = scores.view(b, t, -1)
        ix = idx.view(b, t, -1)
        aux = expert_balance_loss(sc, ix, self.aux_alpha)
        if self.dev_aux_alpha > 0 and self.n_device_groups > 1:
            aux = aux + device_balance_loss(sc, ix, self.n_device_groups, self.dev_aux_alpha)
        return out, aux

    # -- 统计 --------------------------------------------------------------
    @property
    def stats(self) -> dict:
        return {"routed": self.routed_experts, "router": self.router}

    def active_params_per_token(self) -> int:
        per_expert = self.routed_experts.w1[0].numel() + self.routed_experts.w2[0].numel()
        return (self.top_k + self.n_shared) * per_expert

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
