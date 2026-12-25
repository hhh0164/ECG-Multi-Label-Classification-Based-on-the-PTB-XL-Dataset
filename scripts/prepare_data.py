#!/usr/bin/env python
"""一键生成成员 A 的交付物。

用法（在仓库根目录）::

    .venv/Scripts/python.exe scripts/prepare_data.py
    .venv/Scripts/python.exe scripts/prepare_data.py --fit-normalization

输出（默认 outputs/data/）::

    labels.csv             全部记录的五维标签 + split
    split.csv              ecg_id, patient_id, strat_fold, split
    data_stats.csv         每类阳性数与各 split 分布
    label_cooccurrence.csv 5x5 共现矩阵（计数）
    dataset_summary.json   数据集整体信息（报告/PPT 取数来源）
    leakage_check.json     患者泄漏检查结果
    pos_weight.json        训练集逐类 pos_weight（供 BCEWithLogitsLoss 使用）
    spot_check.csv         人工核对抽查样本（含原始 scp_codes）
    label_distribution.png
    label_cooccurrence.png
    normalization.json     仅在 --fit-normalization 时生成
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.label_mapping import (  # noqa: E402
    LABELS,
    build_code_to_class,
    build_label_frame,
    code_coverage,
    load_metadata,
    load_scp_statements,
)
from src.normalization import fit_normalization  # noqa: E402
from src.stats import (  # noqa: E402
    build_dataset_summary,
    build_split_table,
    check_patient_leakage,
    cooccurrence,
    compute_pos_weight,
    ensure_split,
    label_count_distribution,
    label_stats,
    select_spot_check,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 PTB-XL 标签、划分与统计产物")
    parser.add_argument(
        "--data-root",
        default=None,
        help="PTB-XL 根目录；默认自动查找 data/ptb-xl-*",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "outputs" / "data"),
        help="输出目录（默认 outputs/data/）",
    )
    parser.add_argument(
        "--min-likelihood",
        type=float,
        default=0.0,
        help="诊断代码的 likelihood 阈值，默认 0 表示忽略 likelihood",
    )
    parser.add_argument("--seed", type=int, default=42, help="抽查抽样随机种子")
    parser.add_argument("--spot-check", type=int, default=10, help="抽查记录数（至少 10）")
    parser.add_argument("--no-plots", action="store_true", help="跳过绘图")
    parser.add_argument(
        "--fit-normalization",
        action="store_true",
        help="额外在训练集上拟合 normalization.json",
    )
    parser.add_argument(
        "--max-normalization-records",
        type=int,
        default=None,
        help="仅用于快速联调：归一化只使用前 N 条训练记录",
    )
    parser.add_argument(
        "--normalization-workers",
        type=int,
        default=4,
        help="归一化拟合的并行进程数（默认 4）",
    )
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
        raise SystemExit(
            "未在 data/ 或 datasets/ 下找到 PTB-XL 目录，请用 --data-root 指定"
        )
    names = ", ".join(candidate.name for candidate in candidates)
    raise SystemExit(f"找到多个候选数据目录（{names}），请用 --data-root 指定")


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_root = resolve_data_root(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.spot_check < 10:
        print("[warn] 任务书要求抽查至少 10 条记录，已按 10 条执行", flush=True)
        args.spot_check = 10

    print(f"[1/6] 读取数据元信息: {data_root}")
    scp = load_scp_statements(data_root)
    meta = load_metadata(data_root)
    code_to_class = build_code_to_class(scp)
    diagnostic_classes = sorted(set(code_to_class.values()))
    print(
        f"      records={len(meta):,} patients={meta['patient_id'].nunique():,} "
        f"diagnostic_codes={len(code_to_class)} classes={diagnostic_classes}",
        flush=True,
    )

    print("[2/6] 构建五维标签并划分 train/val/test")
    labels = build_label_frame(meta, code_to_class, args.min_likelihood)
    labels = ensure_split(labels)
    split_table = build_split_table(labels)
    leakage = check_patient_leakage(split_table)
    if not leakage["ok"]:
        raise SystemExit(f"患者泄漏检查未通过: {leakage}")
    print(
        f"      split: train={leakage['n_records']['train']:,} "
        f"val={leakage['n_records']['val']:,} test={leakage['n_records']['test']:,} "
        f"| patients spanning splits={leakage['patients_spanning_multiple_splits']}",
        flush=True,
    )

    labels.to_csv(out_dir / "labels.csv", index=False)
    split_table.to_csv(out_dir / "split.csv", index=False)

    print("[3/6] 标签统计与共现")
    stats = label_stats(labels)
    matrix = cooccurrence(labels)
    coverage = code_coverage(meta, code_to_class)
    summary = build_dataset_summary(labels, split_table, leakage, coverage)
    # 记录实验配置，保证报告数字可追溯
    summary["min_likelihood"] = args.min_likelihood
    summary["n_diagnostic_codes"] = len(code_to_class)
    try:
        summary["data_root"] = str(data_root.relative_to(REPO_ROOT))
    except ValueError:
        summary["data_root"] = str(data_root)

    pos_weight = compute_pos_weight(labels, split="train")
    stats.to_csv(out_dir / "data_stats.csv", index=False)
    matrix.to_csv(out_dir / "label_cooccurrence.csv")
    write_json(out_dir / "dataset_summary.json", summary)
    write_json(out_dir / "leakage_check.json", leakage)
    write_json(out_dir / "pos_weight.json", pos_weight)

    distribution = label_count_distribution(labels)
    print(
        f"      labels/record={distribution} "
        f"zero_label={summary['zero_label_records']} "
        f"multi_label={summary['multi_label_records']}",
        flush=True,
    )
    print(f"      pos_weight(train)={pos_weight['pos_weight']}", flush=True)

    print("[4/6] 生成抽查样本")
    spot = select_spot_check(labels, n=args.spot_check, seed=args.seed)
    raw_codes = meta.set_index("ecg_id")["scp_codes"]
    spot.insert(1, "scp_codes_raw", spot["ecg_id"].map(raw_codes))
    spot.to_csv(out_dir / "spot_check.csv", index=False)

    if not args.no_plots:
        print("[5/6] 绘制标签分布与共现图")
        try:
            from src.plots import plot_cooccurrence, plot_label_distribution

            plot_label_distribution(labels, out_dir / "label_distribution.png")
            plot_cooccurrence(matrix, out_dir / "label_cooccurrence.png")
        except ImportError:
            print("      [warn] 未安装 matplotlib，跳过绘图", flush=True)
    else:
        print("[5/6] 跳过绘图（--no-plots）")

    if args.fit_normalization:
        print("[6/6] 在训练集上拟合归一化参数")
        spec = fit_normalization(
            data_root,
            out_dir / "labels.csv",
            out_dir / "normalization.json",
            split="train",
            max_records=args.max_normalization_records,
            workers=args.normalization_workers,
        )
        print(
            f"      n_records={spec['n_records']} "
            f"mean[0]={spec['mean'][0]:.4f} std[0]={spec['std'][0]:.4f}",
            flush=True,
        )
    else:
        print("[6/6] 跳过归一化（需要时加 --fit-normalization）")

    print("\n完成。输出目录:", out_dir)
    print("标签顺序:", list(LABELS))
    print("各类阳性数:", summary["label_positive_counts"])


if __name__ == "__main__":
    main()
