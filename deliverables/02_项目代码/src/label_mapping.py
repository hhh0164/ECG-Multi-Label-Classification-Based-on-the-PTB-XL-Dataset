"""PTB-XL 诊断代码到五类诊断超类的映射（成员 A）。

设计约定
--------
* 标签顺序固定为 ``NORM, MI, STTC, CD, HYP``，全项目只从本模块导入 ``LABELS``。
* 只使用 ``scp_statements.csv`` 中 ``diagnostic == 1`` 的代码；节律（rhythm）、
  形态（form）等非 diagnostic 代码不参与标签构建。
* 默认忽略 ``scp_codes`` 中的 likelihood：代码出现即置 1，与 PTB-XL 官方示例一致。
  如需按置信度过滤，设置 ``min_likelihood``（例如 50），并在报告中说明规则。
* 没有任何 diagnostic 代码的记录保留，标签为全 0，在 BCE 下作为负样本。

对外接口
--------
``LABELS`` / ``LABEL_COLUMNS``
``load_metadata(data_root)``
``load_scp_statements(data_root)``
``build_code_to_class(scp_df)``
``parse_scp_codes(raw)``
``record_labels(codes, code_to_class, min_likelihood=0.0)``
``build_label_frame(meta_df, code_to_class, min_likelihood=0.0)``
``code_coverage(meta_df, code_to_class)``
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

# 全项目唯一的标签定义，顺序不可更改。
LABELS: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
LABEL_COLUMNS: tuple[str, ...] = tuple(f"y_{label}" for label in LABELS)

REQUIRED_META_COLUMNS = ("ecg_id", "patient_id", "strat_fold", "filename_lr", "scp_codes")


def load_scp_statements(data_root: str | Path) -> pd.DataFrame:
    """读取 scp_statements.csv，返回以 SCP 代码为索引的 DataFrame。"""
    path = Path(data_root) / "scp_statements.csv"
    if not path.is_file():
        raise FileNotFoundError(f"找不到 scp_statements.csv: {path}")
    scp = pd.read_csv(path, index_col=0)
    missing = {"diagnostic", "diagnostic_class"} - set(scp.columns)
    if missing:
        raise ValueError(f"scp_statements.csv 缺少列: {sorted(missing)}")
    return scp


def load_metadata(data_root: str | Path) -> pd.DataFrame:
    """读取 ptbxl_database.csv，返回原始元数据（scp_codes 保持字符串）。"""
    path = Path(data_root) / "ptbxl_database.csv"
    if not path.is_file():
        raise FileNotFoundError(f"找不到 ptbxl_database.csv: {path}")
    meta = pd.read_csv(path)
    missing = [column for column in REQUIRED_META_COLUMNS if column not in meta.columns]
    if missing:
        raise ValueError(f"ptbxl_database.csv 缺少列: {missing}")
    return meta


def build_code_to_class(scp: pd.DataFrame) -> dict[str, str]:
    """构建 SCP 代码 -> 诊断超类映射，仅保留 diagnostic == 1 的代码。"""
    diagnostic = scp[scp["diagnostic"] == 1]
    mapping: dict[str, str] = {}
    for code, row in diagnostic.iterrows():
        diagnostic_class = row["diagnostic_class"]
        if isinstance(diagnostic_class, str) and diagnostic_class.strip() in LABELS:
            mapping[str(code)] = diagnostic_class.strip()
    if not mapping:
        raise ValueError("scp_statements.csv 中没有可用的 diagnostic 代码")
    return mapping


def parse_scp_codes(raw: Any) -> dict[str, float]:
    """把 ``scp_codes`` 字段解析为 {代码: likelihood}；空值返回空字典。"""
    if isinstance(raw, Mapping):
        return {str(code): float(value) for code, value in raw.items()}
    if raw is None:
        return {}
    text = str(raw).strip()
    if not text or text.lower() == "nan":
        return {}
    parsed = ast.literal_eval(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"scp_codes 不是字典: {raw!r}")
    return {str(code): float(value) for code, value in parsed.items()}


def record_labels(
    codes: Mapping[str, float],
    code_to_class: Mapping[str, str],
    min_likelihood: float = 0.0,
) -> list[str]:
    """把一条记录的 SCP 代码映射为按 LABELS 顺序排列的诊断超类列表。"""
    hit = {
        code_to_class[code]
        for code, likelihood in codes.items()
        if code in code_to_class and likelihood >= min_likelihood
    }
    return [label for label in LABELS if label in hit]


def build_label_frame(
    meta: pd.DataFrame,
    code_to_class: Mapping[str, str],
    min_likelihood: float = 0.0,
) -> pd.DataFrame:
    """为每条记录构建五维 0/1 标签。

    返回列：ecg_id, patient_id, strat_fold, filename_lr, label_names,
    n_labels, y_NORM, y_MI, y_STTC, y_CD, y_HYP（按 ecg_id 升序）。
    """
    frame = meta.copy()
    codes = frame["scp_codes"].map(parse_scp_codes)
    labels = codes.map(lambda record: record_labels(record, code_to_class, min_likelihood))

    out = pd.DataFrame(
        {
            "ecg_id": frame["ecg_id"].astype(int),
            "patient_id": frame["patient_id"].astype(int),
            "strat_fold": frame["strat_fold"].astype(int),
            "filename_lr": frame["filename_lr"].astype(str),
            "label_names": labels.map(",".join),
            "n_labels": labels.map(len).astype(int),
        },
        index=frame.index,
    )
    for label in LABELS:
        out[f"y_{label}"] = labels.map(lambda names, name=label: int(name in names)).astype(int)

    return out.sort_values("ecg_id").reset_index(drop=True)


def code_coverage(meta: pd.DataFrame, code_to_class: Mapping[str, str]) -> dict:
    """统计代码覆盖情况，供报告说明「非 diagnostic / 无法映射代码」的处理规则。"""
    counts: Counter[str] = Counter()
    for codes in meta["scp_codes"].map(parse_scp_codes):
        counts.update(codes.keys())

    total = sum(counts.values())
    mapped = sum(value for code, value in counts.items() if code in code_to_class)
    other = {code: value for code, value in counts.items() if code not in code_to_class}

    return {
        "total_code_instances": int(total),
        "mapped_diagnostic_instances": int(mapped),
        "other_or_unknown_instances": int(total - mapped),
        "n_distinct_codes": int(len(counts)),
        "n_mapped_codes": int(sum(1 for code in counts if code in code_to_class)),
        "top_other_codes": dict(Counter(other).most_common(10)),
    }
