#!/usr/bin/env python
"""把 records100 波形预读为 .npy 缓存，加速训练。

用法（在仓库根目录）::

    .venv/Scripts/python.exe scripts/build_cache.py --splits val
    .venv/Scripts/python.exe scripts/build_cache.py --workers 8

缓存写入 outputs/cache/signals_{split}.npy 与 ecg_ids_{split}.npy，
保存原始 mV 值（未归一化）。缓存占用约 1 GB，已加入 .gitignore。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import build_signal_cache  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 PTB-XL 波形缓存")
    parser.add_argument("--data-root", default=None, help="PTB-XL 根目录")
    parser.add_argument(
        "--index",
        default=str(REPO_ROOT / "outputs" / "data" / "labels.csv"),
        help="prepare_data.py 生成的 labels.csv",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(REPO_ROOT / "outputs" / "cache"),
        help="缓存输出目录",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
    )
    parser.add_argument("--workers", type=int, default=4, help="并行进程数")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有缓存")
    return parser.parse_args()


def resolve_data_root(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_dir():
            raise SystemExit(f"数据目录不存在: {path}")
        return path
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
        raise SystemExit("未找到 data/ 或 datasets/ 下的 PTB-XL 目录，请用 --data-root 指定")
    names = ", ".join(candidate.name for candidate in candidates)
    raise SystemExit(f"找到多个候选数据目录（{names}），请用 --data-root 指定")


def main() -> None:
    args = parse_args()
    data_root = resolve_data_root(args.data_root)
    build_signal_cache(
        data_root=data_root,
        index_csv=args.index,
        cache_dir=args.cache_dir,
        splits=args.splits,
        workers=args.workers,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
