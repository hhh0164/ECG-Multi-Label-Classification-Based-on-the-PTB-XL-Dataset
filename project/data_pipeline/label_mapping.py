"""标签映射与元数据（成员 A 主责；此处为保证 B 的训练可跑通而提供的最小可用实现）。

约定（与《分工》3.1 一致，不得改动）::

    LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

映射规则：只保留 ``scp_statements.csv`` 中 ``diagnostic == 1`` 的 SCP 代码，
再用其 ``diagnostic_class`` 落到五个诊断超类上；其余代码（形态/节律类、
或未收录代码）不产生标签。

> 说明：A 交付 ``label_mapping.py`` 后，请以 A 的版本为准并核对本文件的输出。
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

LABELS: List[str] = ["NORM", "MI", "STTC", "CD", "HYP"]
NUM_CLASSES = len(LABELS)


def load_scp_statements(db_dir: str | Path) -> pd.DataFrame:
    """读取 SCP 语句字典，并保留诊断类代码（diagnostic == 1）。"""
    scp = pd.read_csv(Path(db_dir) / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1].copy()
    scp["diagnostic_class"] = scp["diagnostic_class"].astype(str)
    return scp


def _parse_scp_codes(value: str) -> Dict[str, float]:
    """``scp_codes`` 字段是 Python dict 字符串，例如 ``{'NORM': 100.0, 'SR': 0.0}``。"""
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def aggregate_diagnostic(
    scp_codes: Dict[str, float], diagnostic_map: Dict[str, str]
) -> List[str]:
    """把一条记录的 SCP 代码聚合成诊断超类列表（去重保序）。"""
    out: List[str] = []
    for code in scp_codes:
        cls = diagnostic_map.get(code)
        if cls is not None and cls not in out:
            out.append(cls)
    return out


def load_metadata(db_dir: str | Path) -> pd.DataFrame:
    """读取 ``ptbxl_database.csv`` 并构建五维 0/1 标签。

    Returns
    -------
    DataFrame
        含 ``ecg_id``、``patient_id``、``strat_fold``、``filename_lr``、
        ``filename_hr``、``diagnostic_superclass`` 以及 ``NORM``..``HYP`` 五列标签。
    """
    db_dir = Path(db_dir)
    df = pd.read_csv(db_dir / "ptbxl_database.csv", index_col="ecg_id")
    scp = load_scp_statements(db_dir)

    diagnostic_map = scp["diagnostic_class"].to_dict()
    df["scp_codes_dict"] = df["scp_codes"].apply(_parse_scp_codes)
    df["diagnostic_superclass"] = df["scp_codes_dict"].apply(
        lambda d: aggregate_diagnostic(d, diagnostic_map)
    )

    for label in LABELS:
        df[label] = df["diagnostic_superclass"].apply(lambda s: int(label in s))

    df["num_labels"] = df[LABELS].sum(axis=1)
    return df


def label_statistics(df: pd.DataFrame) -> Dict[str, object]:
    """标签统计：记录数、患者数、每类阳性数与比例、多标签分布、共现矩阵。"""
    n = len(df)
    per_class = {
        label: {
            "positive": int(df[label].sum()),
            "ratio": float(df[label].mean()),
        }
        for label in LABELS
    }
    cooc = pd.DataFrame(
        np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int), index=LABELS, columns=LABELS
    )
    for _, row in df.iterrows():
        active = [label for label in LABELS if row[label] == 1]
        for a in active:
            for b in active:
                cooc.loc[a, b] += 1

    return {
        "num_records": int(n),
        "num_patients": int(df["patient_id"].nunique()),
        "per_class": per_class,
        "no_label": int((df["num_labels"] == 0).sum()),
        "num_labels_hist": df["num_labels"].value_counts().sort_index().to_dict(),
        "cooccurrence": cooc,
    }


def get_diagnostic_map(db_dir: str | Path) -> Dict[str, str]:
    """返回 ``{scp_code: diagnostic_class}``，仅含 diagnostic == 1 的代码。"""
    scp = load_scp_statements(db_dir)
    return scp["diagnostic_class"].to_dict()


def labels_to_matrix(rows: Sequence[Sequence[str]]) -> np.ndarray:
    """把超类列表批量转为 ``(N, 5)`` 的 float32 0/1 矩阵。"""
    out = np.zeros((len(rows), NUM_CLASSES), dtype=np.float32)
    index = {label: i for i, label in enumerate(LABELS)}
    for i, row in enumerate(rows):
        for label in row:
            if label in index:
                out[i, index[label]] = 1.0
    return out
