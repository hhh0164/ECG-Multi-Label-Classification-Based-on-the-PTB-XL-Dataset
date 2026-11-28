"""数据划分、患者泄漏检查与标签统计（成员 A）。

划分规则（对应任务书「优先官方 fold」）：
* fold 1-8 -> train
* fold 9   -> val
* fold 10  -> test

所有统计函数只读取 ``build_label_frame`` 产出的 DataFrame，保证报告数字与代码一致。
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .label_mapping import LABELS

SPLITS: tuple[str, ...] = ("train", "val", "test")


def assign_split(strat_fold: pd.Series) -> pd.Series:
    """按官方 strat_fold 生成 split 标签（train/val/test）。"""
    fold = pd.to_numeric(pd.Series(strat_fold), errors="coerce")
    if fold.isna().any():
        raise ValueError("strat_fold 含缺失或非数值")
    if not fold.between(1, 10).all():
        raise ValueError("strat_fold 取值必须在 1-10 之间")
    fold = fold.astype(int)
    split = pd.Series("train", index=fold.index, dtype="object")
    split[fold == 9] = "val"
    split[fold == 10] = "test"
    return split


def ensure_split(labels: pd.DataFrame) -> pd.DataFrame:
    """确保 DataFrame 有 split 列，并校验取值合法。"""
    if "split" in labels.columns:
        unknown = set(labels["split"].dropna().unique()) - set(SPLITS)
        if unknown:
            raise ValueError(f"split 列含非法取值: {sorted(unknown)}")
        return labels
    out = labels.copy()
    out["split"] = assign_split(out["strat_fold"])
    return out


def build_split_table(labels: pd.DataFrame) -> pd.DataFrame:
    """生成 split.csv 的内容。"""
    labels = ensure_split(labels)
    table = labels[["ecg_id", "patient_id", "strat_fold", "split"]].copy()
    return table.sort_values("ecg_id").reset_index(drop=True)


def check_patient_leakage(split_table: pd.DataFrame) -> dict:
    """检查同一 patient_id 是否跨 train/val/test，返回可写入 JSON 的报告。"""
    split_table = ensure_split(split_table)
    patient_sets = {
        split: set(split_table.loc[split_table["split"] == split, "patient_id"].astype(int))
        for split in SPLITS
    }
    intersections = {
        f"{left}&{right}": len(patient_sets[left] & patient_sets[right])
        for left, right in combinations(SPLITS, 2)
    }
    splits_per_patient = split_table.groupby("patient_id")["split"].nunique()
    records_per_patient = split_table.groupby("patient_id").size()

    report = {
        "n_records": {
            split: int((split_table["split"] == split).sum()) for split in SPLITS
        },
        "n_patients": {split: len(patient_sets[split]) for split in SPLITS},
        "pairwise_patient_intersections": intersections,
        "patients_spanning_multiple_splits": int((splits_per_patient > 1).sum()),
        "max_records_per_patient": int(records_per_patient.max()),
    }
    report["ok"] = report["patients_spanning_multiple_splits"] == 0 and all(
        value == 0 for value in intersections.values()
    )
    return report


def label_stats(labels: pd.DataFrame) -> pd.DataFrame:
    """每类阳性数/比例及三个 split 中的阳性数，写入 data_stats.csv。"""
    labels = ensure_split(labels)
    rows = []
    for label in LABELS:
        positive = labels[f"y_{label}"].astype(bool)
        row = {
            "label": label,
            "positives": int(positive.sum()),
            "ratio": round(float(positive.mean()), 4),
        }
        for split in SPLITS:
            row[f"positives_{split}"] = int((positive & (labels["split"] == split)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def compute_pos_weight(labels: pd.DataFrame, split: str = "train") -> dict:
    """计算 BCEWithLogitsLoss 的逐类 pos_weight，只使用指定 split（默认训练集）。

    pos_weight[c] = 负样本数 / 正样本数。调用方应只把训练集的权重用于训练，
    绝不能用全量数据或验证/测试集统计，否则构成统计泄漏。
    """
    if split not in SPLITS:
        raise ValueError(f"非法 split: {split}")
    labels = ensure_split(labels)
    subset = labels[labels["split"] == split]
    if subset.empty:
        raise ValueError(f"split={split} 没有记录")

    n_records = int(len(subset))
    positive = {label: int(subset[f"y_{label}"].sum()) for label in LABELS}
    negative = {label: n_records - positive[label] for label in LABELS}
    pos_weight = {
        label: (round(negative[label] / positive[label], 6) if positive[label] else None)
        for label in LABELS
    }

    return {
        "split": split,
        "n_records": n_records,
        "labels": list(LABELS),
        "positive_counts": positive,
        "negative_counts": negative,
        "pos_weight": pos_weight,
        "formula": "pos_weight[c] = negative_count[c] / positive_count[c]",
        "note": "仅由训练集统计；用于 BCEWithLogitsLoss(pos_weight=...)，禁止使用全量或验证/测试集",
    }


def label_count_distribution(labels: pd.DataFrame) -> dict[int, int]:
    """每条记录携带的标签数量分布。"""
    counts = labels["n_labels"].value_counts().sort_index()
    return {int(k): int(v) for k, v in counts.items()}


def cooccurrence(labels: pd.DataFrame) -> pd.DataFrame:
    """5x5 标签共现矩阵（计数，含对角线）。"""
    matrix = labels[list(f"y_{label}" for label in LABELS)].to_numpy(dtype=np.int64)
    counts = matrix.T @ matrix
    return pd.DataFrame(counts, index=list(LABELS), columns=list(LABELS))


def build_dataset_summary(
    labels: pd.DataFrame,
    split_table: pd.DataFrame,
    leakage: dict,
    coverage: dict | None = None,
) -> dict:
    """汇总数据集整体信息，写入 dataset_summary.json，供报告/PPT 统一取数。"""
    labels = ensure_split(labels)
    distribution = label_count_distribution(labels)
    n_records = int(len(labels))
    zero_label = int(distribution.get(0, 0))
    one_label = int(distribution.get(1, 0))

    return {
        "n_records": n_records,
        "n_patients": int(labels["patient_id"].nunique()),
        "labels": list(LABELS),
        "label_positive_counts": {
            label: int(labels[f"y_{label}"].sum()) for label in LABELS
        },
        "label_positive_ratios": {
            label: round(float(labels[f"y_{label}"].mean()), 4) for label in LABELS
        },
        "labels_per_record": {str(k): v for k, v in distribution.items()},
        "zero_label_records": zero_label,
        "multi_label_records": int(n_records - zero_label - one_label),
        "multi_label_ratio": round((n_records - zero_label - one_label) / n_records, 4),
        "max_labels_per_record": int(labels["n_labels"].max()),
        "split_sizes": {
            split: {
                "records": int((split_table["split"] == split).sum()),
                "patients": int(
                    split_table.loc[split_table["split"] == split, "patient_id"].nunique()
                ),
            }
            for split in SPLITS
        },
        "leakage_check": leakage,
        "code_coverage": coverage or {},
    }


def select_spot_check(labels: pd.DataFrame, n: int = 10, seed: int = 42) -> pd.DataFrame:
    """抽取用于人工核对的记录：覆盖每类、多标签与全 0 记录，其余随机补齐。"""
    if n < 1:
        raise ValueError("n 必须 >= 1")

    chosen: list[int] = []

    def add(indexes) -> None:
        for index in indexes:
            index = int(index)
            if index not in chosen:
                chosen.append(index)

    # 每类至少一条
    for label in LABELS:
        add(labels.index[labels[f"y_{label}"] == 1][:1])
    # 全 0 记录与明显多标签记录
    add(labels.index[labels["n_labels"] == 0][:1])
    add(labels.index[labels["n_labels"] >= 3][:2])

    if len(chosen) < n:
        rng = np.random.default_rng(seed)
        remaining = np.setdiff1d(labels.index.to_numpy(), np.asarray(chosen, dtype=int))
        rng.shuffle(remaining)
        add(remaining)

    return labels.loc[chosen[:n]].reset_index(drop=True)
