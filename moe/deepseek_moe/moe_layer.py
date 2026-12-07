"""DeepSeekMoE 层（Paper §3.1–3.3, Eq.9-16）。

结构::

    h_t = Σ_{i=1..K_s} SharedExpert_i(u_t)                    # 恒激活，捕获公共知识
        + Σ_{j=1..N'} g_{j,t} RoutedExpert_j(u_t)             # top-K' 细粒度路由
        (+ u_t)                                                # 残差（由 block 承担）

其中 ``N' = mN - K_s``、``K' = mK - K_s``。

实现说明（性能取舍）
-------------------
分组计算采用「按专家排序 + 逐专家子批推理」的方式：把 ``T*K'`` 个
(token, expert) 对按专家 id 排序，每个专家只处理分配给自己的那段连续切片。
这是主流开源实现的通用写法，正确性优先。

生产环境若需极致吞吐，应替换为 grouped GEMM（如 Megablocks / Tutel 的
fused MoE kernel）；此处保留清晰的参考实现以便教学与调试。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import MoEConfig
from .experts import GroupedExperts, SwiGLUExpert
from .router import TopKRouter, device_balance_loss, expert_balance_loss


class DeepseekMoELayer(nn.Module):
    """一个 DeepSeekMoE 前馈层。"""

    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        self.config = config
        self.n_routed = config.n_routed_experts
        self.n_shared = config.n_shared_experts
        self.top_k = config.top_k_routed
        assert (
            self.top_k <= self.n_routed
        ), f"top_k_routed({self.top_k}) must be <= n_routed_experts({self.n_routed})"

        e_inter = config.expert_inter_dim
        self.shared_experts = nn.ModuleList(
            [SwiGLUExpert(config.d_model, e_inter, config.dropout) for _ in range(self.n_shared)]
        )
        # 路由专家：权重堆叠为三维张量，用 batched matmul 计算（见 experts.GroupedExperts）
        self.routed_experts = GroupedExperts(
            self.n_routed, config.d_model, e_inter, config.dropout
        )
        self.router = TopKRouter(config)

        # 统计收集开关（训练/推理时关闭，分析脚本里打开）
        self.collect_stats = False
        self.stats: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------
    def _dispatch(
        self, flat: torch.Tensor, topk_weight: torch.Tensor, topk_index: torch.Tensor
    ) -> torch.Tensor:
        """把 token 分发给路由专家并加权汇总（batched matmul 版）。

        Parameters
        ----------
        flat : (T, d) 所有 token
        topk_weight : (T, K')
        topk_index : (T, K')

        步骤：
        1. 把 T×K' 个 (token, expert) 对按专家排序；
        2. scatter 成 ``(N', capacity, d)`` 的 padded 张量（capacity = 最忙专家收到的对数）；
        3. 一次 batched matmul 算完所有专家；
        4. 按原顺序 gather 回来，乘门控权重，累加。
        """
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
        pos_in_bucket = torch.arange(total, device=device) - starts[sorted_experts]

        padded = flat.new_zeros(self.n_routed, capacity, d)
        padded = padded.index_put(
            (sorted_experts, pos_in_bucket), flat.index_select(0, token_of_pair)
        )

        y = self.routed_experts.forward_padded(padded)          # (N', cap, d)

        y_sel = y[sorted_experts, pos_in_bucket]                # (T*K', d)
        y_sel = y_sel * sorted_w.unsqueeze(-1)

        out = flat.new_zeros(t, d)
        out = out.index_add(0, token_of_pair, y_sel)
        return out

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: ``(B, S, d_model)`` -> (增量输出, 辅助损失标量)。"""
        b, s, d = x.shape
        flat = x.reshape(-1, d)

        # ---- 共享专家：对所有 token 确定性激活 ----
        if self.n_shared > 0:
            shared_out = self.shared_experts[0](flat)
            for e in self.shared_experts[1:]:
                shared_out = shared_out + e(flat)
        else:
            shared_out = torch.zeros_like(flat)

        # ---- 路由专家：top-K' 细粒度加权 ----
        topk_weight, topk_index, scores = self.router(x)
        routed_out = self._dispatch(flat, topk_weight.reshape(-1, self.top_k),
                                    topk_index.reshape(-1, self.top_k))
        routed_out = routed_out.view(b, s, d)

        out = shared_out.view(b, s, d) + routed_out

        # ---- 负载均衡损失（§3.3）----
        cfg = self.config
        aux = expert_balance_loss(scores, topk_index, cfg.aux_loss_alpha, cfg.seq_aux)
        if cfg.dev_aux_loss_alpha > 0 and cfg.n_device_groups > 1:
            aux = aux + device_balance_loss(
                scores, topk_index, cfg.n_device_groups, cfg.dev_aux_loss_alpha, cfg.seq_aux
            )

        if self.collect_stats:
            self.stats = {
                "topk_index": topk_index.detach(),
                "scores": scores.detach(),
                "topk_weight": topk_weight.detach(),
            }
        return out, aux

    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return (
            f"n_routed={self.n_routed}, n_shared={self.n_shared}, top_k={self.top_k}, "
            f"expert_inter_dim={self.config.expert_inter_dim}"
        )

    @property
    def num_expert_params(self) -> int:
        return sum(p.numel() for p in self.routed_experts.parameters()) + sum(
            p.numel() for p in self.shared_experts.parameters()
        )
