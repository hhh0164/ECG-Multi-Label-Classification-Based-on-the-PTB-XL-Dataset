"""标签顺序常量（成员 A 主责；B 侧只保留这一处定义）。

B 的 data_pipeline 不再自行从 ``scp_codes`` 重建标签：``dataset.load_split_table``
直接读取 A 生成的 ``outputs/labels.csv`` 与 ``outputs/split.csv``，并在加载时校验
``labels.csv`` 的 ``y_*`` 列顺序与本常量一致。因此本项目只有一套标签映射实现
（A 的 ``src/label_mapping.py``），B 侧只保留标签顺序。
"""

from __future__ import annotations

# 与 A 的 src/label_mapping.LABELS 数值和顺序一致；B 侧用 list 以兼容 pandas 索引/列拼接。
LABELS: list[str] = ["NORM", "MI", "STTC", "CD", "HYP"]
NUM_CLASSES: int = len(LABELS)
