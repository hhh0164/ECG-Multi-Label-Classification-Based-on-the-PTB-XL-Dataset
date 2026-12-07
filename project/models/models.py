"""ECG 多标签分类模型定义（成员 B 交付物）。

统一接口
--------
- 输入:  ``x``，形状 ``(B, 12, T)`` 的 float32 张量；12 导联，T=1000（100 Hz × 10 s）。
         假定调用方已完成导联级 z-score 归一化（统计量只用训练集拟合）。
- 输出:  ``(B, 5)`` 的 **logits**（未过 sigmoid），配合 ``BCEWithLogitsLoss`` 使用。
- 标签顺序固定: ``("NORM", "MI", "STTC", "CD", "HYP")``，不得改动。

本文件提供三个模型，用于「主实验 + 对比实验」：

============ ==================================================== ==============
名称          结构                                                   参数量(约)
============ ==================================================== ==============
`cnn1d`       三层 1D 卷积 + 全局平均池化（轻量基线）                      0.06 M
`inceptiontime1d` 多尺度 Inception 块（k=9/19/39）                      0.10 M
`ecg_resnet1d` **主模型**：多尺度 stem + SE 残差块 + GAP/GMP 双池化       3.2 M
============ ==================================================== ==============
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .moe_ffn import DenseFFN1D, MoELayer1D

LABELS: Tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
NUM_LEADS = 12
DEFAULT_SEGMENT = 1000


# ============================================================================
# 通用组件
# ============================================================================
class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation 通道注意力。

    ECG 的不同特征通道对应不同形态成分（QRS 陡峭度、T 波低频、基线漂移等），
    SE 让网络按样本自适应地重新加权这些通道，几乎不增加参数。
    """

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        w = self.fc(self.pool(x).view(b, c)).view(b, c, 1)
        return x * w


class DropPath(nn.Module):
    """Stochastic depth：训练时以概率随机丢弃整个残差分支（正则化，缓解过拟合）。"""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep) / keep
        return x * mask

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob}"


# ============================================================================
# 主模型：ECGResNet1D
# ============================================================================
class MultiScaleStem(nn.Module):
    """多尺度前置特征提取。

    ECG 的诊断信息分布在很不同的时间尺度上：
    - QRS 波群（~80 ms）需要小核；
    - P/T 波（~200-300 ms）与 ST 段抬高需要中核；
    - 束支传导阻滞、基线漂移需要大核。

    因此用 k=15/7/3 三条并行卷积分支各取一半通道后拼接，
    让第一层就同时看到多个感受野，而不是靠后面逐层堆叠去凑。
    """

    def __init__(self, in_leads: int, out_channels: int = 64, branch_ratio: float = 0.5) -> None:
        super().__init__()
        c = max(int(out_channels * branch_ratio), 8)
        self.branch_big = nn.Conv1d(in_leads, c, kernel_size=15, padding=7, bias=False)
        self.branch_mid = nn.Conv1d(in_leads, c, kernel_size=7, padding=3, bias=False)
        self.branch_small = nn.Conv1d(in_leads, c, kernel_size=3, padding=1, bias=False)
        # 三个分支拼接后为 3c，用 1x1 卷积投影回目标通道数，保证与后续 stage 宽度对齐
        self.proj = nn.Conv1d(c * 3, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(kernel_size=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat(
            [self.branch_big(x), self.branch_mid(x), self.branch_small(x)], dim=1
        )
        h = self.proj(h)
        return self.pool(self.act(self.bn(h)))


class SEResBlock1D(nn.Module):
    """SE 残差基本块：Conv-BN-ReLU-Conv-BN-SE (+ 短接) - ReLU，带 stochastic depth。"""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        se_reduction: int = 8,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch, reduction=se_reduction)
        self.act = nn.ReLU(inplace=True)
        self.drop_path = DropPath(drop_path)

        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        # stochastic depth 只丢残差支路，恒等/投影短接始终保留
        out = self.drop_path(out)
        return self.act(out + self.shortcut(x))


class ChannelRMSNorm(nn.Module):
    """在通道维（dim=1）上做 RMSNorm，用于 (B, C, T) 张量。"""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.float()
        z = z * torch.rsqrt(z.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return (z * self.weight.float().view(1, -1, 1)).to(x.dtype)


class ECGResNet1D(nn.Module):
    """主模型：多尺度 stem + 4 个 SE 残差 stage + [可选 FFN] + GAP/GMP 双池化 + MLP 头。

    网络宽度 [64, 128, 256, 512]，每个 stage 2 个残差块；
    时间维 1000 → stem 池化 500 → 4 次下采样 250/125/63/32。

    ``ffn_type`` 控制是否在 stage4 之后插入一个前馈层（这是对比实验的接入点）：

    - ``"none"``：原始结构（exp4 基线）
    - ``"dense"``：插入一个 dense FFN，每个时间位置过同一个 FFN
    - ``"moe"``：插入 DeepSeekMoE 层，每个时间位置作为一个 token 参与路由

    其中 dense 与 moe 配置成**每 token 激活参数量相等**，
    因此二者的对比严格隔离了「稀疏容量」这一个变量。
    """

    def __init__(
        self,
        num_classes: int = 5,
        in_leads: int = NUM_LEADS,
        widths: Sequence[int] = (64, 128, 256, 512),
        blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
        strides: Sequence[int] = (1, 2, 2, 2),
        se_reduction: int = 8,
        drop_path_rate: float = 0.1,
        dropout: float = 0.3,
        head_hidden: int = 256,
        # ---- 插入式 FFN（对比实验用）----
        ffn_type: str = "none",
        ffn_dense_hidden: int = 512,
        moe_n_routed: int = 64,
        moe_top_k: int = 3,
        moe_n_shared: int = 1,
        moe_expert_hidden: int = 128,
        moe_aux_alpha: float = 0.01,
        moe_dev_aux_alpha: float = 0.001,
        moe_n_device_groups: int = 8,
        # ---- 样本维（池化后）FFN，另一种 MoE 用法 ----
        pool_ffn_type: str = "none",
        pool_dense_hidden: int = 384,
        pool_moe_n_routed: int = 8,
        pool_moe_top_k: int = 2,
        pool_moe_n_shared: int = 1,
        pool_moe_expert_hidden: int = 128,
    ) -> None:
        super().__init__()
        if not (len(widths) == len(blocks_per_stage) == len(strides)):
            raise ValueError("widths / blocks_per_stage / strides must have equal length")

        self.stem = MultiScaleStem(in_leads, out_channels=widths[0])
        self.stages = nn.ModuleList()
        in_ch = widths[0]
        total_blocks = sum(blocks_per_stage)
        block_idx = 0
        for width, n_blocks, stride in zip(widths, blocks_per_stage, strides):
            stage: List[nn.Module] = []
            for i in range(n_blocks):
                # 线性递增的 stochastic depth：越深越强
                dp = drop_path_rate * block_idx / max(total_blocks - 1, 1)
                stage.append(
                    SEResBlock1D(
                        in_ch,
                        width,
                        stride=stride if i == 0 else 1,
                        se_reduction=se_reduction,
                        drop_path=dp,
                    )
                )
                in_ch = width
                block_idx += 1
            self.stages.append(nn.Sequential(*stage))

        self.feature_dim = in_ch * 2  # GAP + GMP 拼接

        # ---- 插入式 FFN（stage4 之后，作用于 (B, C, T)）----
        self.ffn_type = ffn_type
        self.ffn: nn.Module | None = None
        self.ffn_norm: nn.Module | None = None
        self.last_aux_loss: torch.Tensor | None = None
        if ffn_type != "none":
            self.ffn_norm = ChannelRMSNorm(in_ch)
            if ffn_type == "dense":
                self.ffn = DenseFFN1D(in_ch, ffn_dense_hidden)
            elif ffn_type == "moe":
                self.ffn = MoELayer1D(
                    in_ch,
                    n_routed=moe_n_routed,
                    top_k=moe_top_k,
                    n_shared=moe_n_shared,
                    expert_hidden=moe_expert_hidden,
                    aux_alpha=moe_aux_alpha,
                    dev_aux_alpha=moe_dev_aux_alpha,
                    n_device_groups=moe_n_device_groups,
                )
            else:
                raise ValueError(f"unknown ffn_type: {ffn_type}")

        # ---- 样本维 FFN（池化特征之后，每个样本一个 token）----
        self.pool_ffn_type = pool_ffn_type
        self.pool_ffn: nn.Module | None = None
        self.pool_norm: nn.Module | None = None
        if pool_ffn_type != "none":
            d_feat = self.feature_dim
            self.pool_norm = nn.LayerNorm(d_feat)
            if pool_ffn_type == "dense":
                self.pool_ffn = DenseFFN1D(d_feat, pool_dense_hidden)
            elif pool_ffn_type == "moe":
                self.pool_ffn = MoELayer1D(
                    d_feat,
                    n_routed=pool_moe_n_routed,
                    top_k=pool_moe_top_k,
                    n_shared=pool_moe_n_shared,
                    expert_hidden=pool_moe_expert_hidden,
                    aux_alpha=moe_aux_alpha,
                    dev_aux_alpha=moe_dev_aux_alpha,
                    n_device_groups=1,   # 专家太少，设备级均衡无意义
                )
            else:
                raise ValueError(f"unknown pool_ffn_type: {pool_ffn_type}")

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, head_hidden),
            nn.BatchNorm1d(head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for stage in self.stages:
            h = stage(h)

        # 可选的插入式 FFN（dense 或 MoE），带预归一化残差
        if self.ffn is not None:
            z = self.ffn_norm(h)
            if self.ffn_type == "dense":
                h = h + self.ffn(z)
            else:
                moe_out, aux = self.ffn(z)
                h = h + moe_out
                self.last_aux_loss = aux

        gap = h.mean(dim=-1)
        gmp = h.amax(dim=-1)
        return torch.cat([gap, gmp], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.last_aux_loss = None
        feats = self.forward_features(x)

        # 样本维 FFN：每个样本（而非每个时间位置）作为一个 token
        if self.pool_ffn is not None:
            z = self.pool_norm(feats)                       # (B, D)
            if self.pool_ffn_type == "dense":
                feats = feats + self.pool_ffn(z.unsqueeze(-1)).squeeze(-1)
            else:
                out, aux = self.pool_ffn(z.unsqueeze(-1))   # (B, D, 1)
                feats = feats + out.squeeze(-1)
                self.last_aux_loss = aux

        return self.head(feats)


# ============================================================================
# 对照模型 1：轻量 1D CNN 基线
# ============================================================================
class CNN1D(nn.Module):
    """三层 1D 卷积 + 全局平均池化的朴素基线（用于证明改进结构确实有效）。"""

    def __init__(
        self,
        num_classes: int = 5,
        in_leads: int = NUM_LEADS,
        channels: Sequence[int] = (32, 64, 128),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            nn.Conv1d(in_leads, c1, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(c1, c2, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(c2, c3, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool(self.features(x)).squeeze(-1)
        return self.fc(self.dropout(h))


# ============================================================================
# 对照模型 2：InceptionTime（多尺度并联卷积）
# ============================================================================
class InceptionBlock1D(nn.Module):
    """瓶颈 + 多尺度卷积(k=9/19/39) + 最大池分支，带残差短接。"""

    def __init__(self, in_ch: int, out_ch: int = 32, bottleneck: int = 32) -> None:
        super().__init__()
        self.bottleneck = nn.Conv1d(in_ch, bottleneck, 1, bias=False)
        self.bn_b = nn.BatchNorm1d(bottleneck)
        self.conv9 = nn.Conv1d(bottleneck, out_ch, 9, padding=4, bias=False)
        self.conv19 = nn.Conv1d(bottleneck, out_ch, 19, padding=9, bias=False)
        self.conv39 = nn.Conv1d(bottleneck, out_ch, 39, padding=19, bias=False)
        self.maxpool = nn.MaxPool1d(3, stride=1, padding=1)
        self.conv_pool = nn.Conv1d(bottleneck, out_ch, 1, bias=False)
        self.bn_out = nn.BatchNorm1d(out_ch * 4)
        self.act = nn.ReLU(inplace=True)
        self.shortcut: nn.Module = (
            nn.Conv1d(in_ch, out_ch * 4, 1, bias=False)
            if in_ch != out_ch * 4
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.act(self.bn_b(self.bottleneck(x)))
        outs = torch.cat(
            [self.conv9(b), self.conv19(b), self.conv39(b), self.conv_pool(self.maxpool(b))],
            dim=1,
        )
        return self.act(self.bn_out(outs) + self.shortcut(x))


class InceptionTime1D(nn.Module):
    """轻量 InceptionTime：stem 降采样 + 2 个 Inception 块。"""

    def __init__(
        self,
        num_classes: int = 5,
        in_leads: int = NUM_LEADS,
        out_ch: int = 32,
        depth: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        blocks: List[nn.Module] = []
        ch = 32
        for _ in range(depth):
            blocks.append(InceptionBlock1D(ch, out_ch))
            ch = out_ch * 4
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool(self.blocks(self.stem(x))).squeeze(-1)
        return self.fc(self.dropout(h))


# ============================================================================
# 工厂
# ============================================================================
MODEL_REGISTRY: Dict[str, type] = {
    "cnn1d": CNN1D,
    "inceptiontime1d": InceptionTime1D,
    "ecg_resnet1d": ECGResNet1D,
}
DEFAULT_MODEL = "ecg_resnet1d"


def build_model(name: str = DEFAULT_MODEL, num_classes: int = 5, **kwargs) -> nn.Module:
    """按名字构建模型；``kwargs`` 透传给对应构造函数。"""
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"unknown model '{name}', available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[key](num_classes=num_classes, **kwargs)


def count_parameters(model: nn.Module) -> int:
    """可训练参数总量（报告中做模型复杂度对比）。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
