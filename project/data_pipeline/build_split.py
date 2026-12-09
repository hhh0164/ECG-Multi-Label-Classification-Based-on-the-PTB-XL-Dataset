"""数据划分：官方 fold 1-8 训练 / 9 验证 / 10 测试，并检查患者不跨集合。

输出 ``data_pipeline/split.csv``，列：``ecg_id,patient_id,strat_fold,split``。
（A 主责；此处为 B 训练所需的最小实现，A 交付后以其为准并核对）
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

TRAIN_FOLDS = tuple(range(1, 9))
VAL_FOLD = 9
TEST_FOLD = 10


def build_split(df: pd.DataFrame) -> pd.DataFrame:
    """按官方 ``strat_fold`` 生成 split 列。"""
    split = pd.Series("train", index=df.index, dtype=object)
    split[df["strat_fold"] == VAL_FOLD] = "val"
    split[df["strat_fold"] == TEST_FOLD] = "test"
    out = df[["patient_id", "strat_fold"]].copy()
    out.index.name = "ecg_id"
    out["split"] = split
    return out.reset_index()[["ecg_id", "patient_id", "strat_fold", "split"]]


def check_patient_leakage(split_df: pd.DataFrame) -> dict:
    """检查同一 patient_id 是否跨 train/val/test，返回统计结果。"""
    sets = {
        name: set(split_df.loc[split_df["split"] == name, "patient_id"].astype(int))
        for name in ("train", "val", "test")
    }
    overlaps = {
        "train∩val": len(sets["train"] & sets["val"]),
        "train∩test": len(sets["train"] & sets["test"]),
        "val∩test": len(sets["val"] & sets["test"]),
    }
    return {
        "patients": {k: len(v) for k, v in sets.items()},
        "overlaps": overlaps,
        "no_leakage": all(v == 0 for v in overlaps.values()),
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="build split.csv from official strat_fold")
    parser.add_argument(
        "--db-dir",
        default=str(repo_root / "data" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"),
    )
    parser.add_argument(
        "--out", default=str(Path(__file__).resolve().parent / "split.csv")
    )
    args = parser.parse_args()

    db_dir = Path(args.db_dir)
    df = pd.read_csv(db_dir / "ptbxl_database.csv", index_col="ecg_id")
    split_df = build_split(df)
    split_df.to_csv(args.out, index=False)

    info = check_patient_leakage(split_df)
    print(f"[split] written to {args.out}")
    print(f"[split] records: {split_df['split'].value_counts().to_dict()}")
    print(f"[split] patients per split: {info['patients']}")
    print(f"[split] overlaps: {info['overlaps']}")
    print(f"[split] no patient leakage: {info['no_leakage']}")
    if not info["no_leakage"]:
        raise SystemExit("[split] ERROR: patient leakage detected across splits!")


if __name__ == "__main__":
    main()
