"""训练侧标签顺序（成员 B 兼容层）。

标签顺序与标签映射的唯一来源是 ``src.label_mapping``；本模块只保留训练侧
需要的 ``LABELS``（list，兼容 pandas 索引/列拼接）与 ``NUM_CLASSES``。
"""

from __future__ import annotations

from src.label_mapping import LABELS as _LABELS

LABELS: list[str] = list(_LABELS)
NUM_CLASSES: int = len(LABELS)
