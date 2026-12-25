#!/usr/bin/env python
"""数据模块自检：校验产物一致性、Dataset 形状与归一化统计。

用法（在仓库根目录）::

    .venv/Scripts/python.exe scripts/selfcheck.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import PTBXLDataset  # noqa: E402
from src.label_mapping import LABELS, LABEL_COLUMNS  # noqa: E402
from src.stats import assign_split  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="数据模块自检")
    parser.add_argument("--data-root", default=None, help="PTB-XL 根目录")
    parser.add_argument(
        "--out-dir", default=str(REPO_ROOT / "outputs" / "data"), help="prepare_data.py 输出目录"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def resolve_data_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    candidates = [
        p
        for base in (REPO_ROOT / "data", REPO_ROOT / "datasets")
        if base.is_dir()
        for p in sorted(base.glob("*"))
        if (p / "ptbxl_database.csv").is_file()
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise SystemExit("未在 data/ 或 datasets/ 下找到 PTB-XL 目录，请用 --data-root 指定")
    names = ", ".join(candidate.name for candidate in candidates)
    raise SystemExit(f"找到多个候选数据目录（{names}），请用 --data-root 指定")


def main() -> None:
    args = parse_args()
    data_root = resolve_data_root(args.data_root)
    out_dir = Path(args.out_dir)

    print("[1/5] 校验 labels.csv / split.csv")
    labels = pd.read_csv(out_dir / "labels.csv")
    split = pd.read_csv(out_dir / "split.csv")
    expected_columns = list(LABEL_COLUMNS)
    assert all(column in labels.columns for column in expected_columns), "缺少标签列"
    assert labels[expected_columns].isin([0, 1]).all().all(), "标签列必须为 0/1"
    assert set(labels["split"]) <= {"train", "val", "test"}, "split 取值非法"
    recomputed = assign_split(labels["strat_fold"])
    assert (recomputed == labels["split"]).all(), "split 与 strat_fold 不一致"
    assert len(split) == len(labels), "split.csv 与 labels.csv 记录数不一致"
    assert set(split.columns) >= {"ecg_id", "patient_id", "strat_fold", "split"}
    print(f"      records={len(labels):,} labels={list(LABELS)}")

    print("[2/5] 校验患者不跨集合")
    patients = {
        name: set(split.loc[split["split"] == name, "patient_id"].astype(int))
        for name in ("train", "val", "test")
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = patients[left] & patients[right]
        assert not overlap, f"{left}/{right} 存在 {len(overlap)} 名共同患者"
    print("      patient overlap = 0")

    print("[3/5] 校验 normalization.json 与 pos_weight.json")
    normalization = out_dir / "normalization.json"
    if normalization.is_file():
        spec = json.loads(normalization.read_text(encoding="utf-8"))
        assert spec["source_split"] == "train", "归一化参数不是由训练集拟合"
        assert len(spec["mean"]) == 12 and len(spec["std"]) == 12
        assert spec["n_records"] == int((labels["split"] == "train").sum())
        print(
            f"      normalization: n_records={spec['n_records']:,} "
            f"mean[0]={spec['mean'][0]:.4f} std[0]={spec['std'][0]:.4f}"
        )
    else:
        print("      [warn] 尚未生成 normalization.json，跳过")

    pos_path = out_dir / "pos_weight.json"
    if pos_path.is_file():
        spec = json.loads(pos_path.read_text(encoding="utf-8"))
        train = labels[labels["split"] == "train"]
        assert spec["split"] == "train", "pos_weight 不是由训练集拟合"
        assert spec["n_records"] == len(train), "pos_weight 的训练集记录数不一致"
        for label in spec["labels"]:
            positive = int(train[f"y_{label}"].sum())
            negative = len(train) - positive
            assert spec["positive_counts"][label] == positive
            assert spec["negative_counts"][label] == negative
            assert abs(spec["pos_weight"][label] - negative / positive) < 1e-6
        print(f"      pos_weight: {spec['pos_weight']}")
    else:
        print("      [warn] 尚未生成 pos_weight.json，跳过")

    print("[4/5] 校验 Dataset 单样本")
    dataset = PTBXLDataset(
        data_root=data_root,
        index_csv=out_dir / "labels.csv",
        split="val",
        normalization=normalization if normalization.is_file() else None,
    )
    x, y = dataset[0]
    assert tuple(x.shape) == (12, 1000), f"x 形状错误: {tuple(x.shape)}"
    assert tuple(y.shape) == (5,), f"y 形状错误: {tuple(y.shape)}"
    assert x.dtype.is_floating_point and y.dtype.is_floating_point
    print(f"      x={tuple(x.shape)} {x.dtype}, y={tuple(y.shape)} {y.dtype}")

    print("[5/5] 校验 batch")
    from src.dataset import make_dataloader

    loader = make_dataloader(dataset, batch_size=args.batch_size, shuffle=False)
    batch_x, batch_y = next(iter(loader))
    assert tuple(batch_x.shape) == (min(args.batch_size, len(dataset)), 12, 1000)
    assert tuple(batch_y.shape) == (min(args.batch_size, len(dataset)), 5)
    assert np.isfinite(batch_x.numpy()).all(), "batch 含 NaN/Inf"
    print(f"      batch_x={tuple(batch_x.shape)} batch_y={tuple(batch_y.shape)}")

    print("\n自检通过。")


if __name__ == "__main__":
    main()
