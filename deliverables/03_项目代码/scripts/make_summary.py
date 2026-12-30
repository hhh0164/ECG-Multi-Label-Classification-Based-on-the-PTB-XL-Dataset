"""生成 outputs/experiments/metrics_summary.json —— 对比实验汇总（成员 B）。

用法::

    python scripts/make_summary.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from src.pipeline.label_mapping import LABELS

PRIMARY = "exp13_ecg_resnet1d_wide"
SPLIT_SIZES = {"train": 17418, "val": 2183, "test": 2198}


def main() -> None:
    comp = pd.read_csv(REPO_ROOT / "outputs" / "experiments" / "comparison_test.csv")
    per_class = pd.read_csv(REPO_ROOT / "outputs" / "experiments" / "comparison_per_class.csv")

    with open(REPO_ROOT / "outputs" / "experiments" / PRIMARY / "metrics_test.json", "r", encoding="utf-8") as f:
        primary_test = json.load(f)
    with open(REPO_ROOT / "outputs" / "experiments" / PRIMARY / "metrics_val.json", "r", encoding="utf-8") as f:
        primary_val = json.load(f)

    experiments = []
    for _, row in comp.iterrows():
        experiments.append({
            "experiment": row["experiment"],
            "description": row["description"],
            "val_macro_auroc": float(row["val_macro_auroc"]),
            "test_macro_auroc": float(row["test_macro_auroc"]),
            "test_macro_auprc": float(row["test_macro_auprc"]),
            "test_macro_f1": float(row["test_macro_f1"]),
            "test_micro_auroc": float(row["test_micro_auroc"]),
            "test_per_class_auroc": {n: float(row[f"auroc_{n}"]) for n in LABELS},
        })

    summary = {
        "project": "PTB-XL v1.0.3 ECG 五类诊断超类多标签分类（成员 B 交付）",
        "labels": list(LABELS),
        "label_order_note": "全项目唯一顺序，报告/PPT/代码必须一致",
        "data": {
            "sampling_hz": 100,
            "segment_len": 1000,
            "records_dir": "records100",
            "split_sizes": SPLIT_SIZES,
            "split_rule": "official strat_fold: 1-8 train / 9 val / 10 test; patient-disjoint verified",
        },
        "primary_model": {
            "experiment": PRIMARY,
            "structure": "ECGResNet1D wide: widths 96/192/384/768, multi-scale stem + 4 SE-ResBlock stages + GAP||GMP + MLP head",
            "num_parameters": 9653381,
            "selection_criterion": "highest validation macro-AUROC (0.9344); test evaluated once",
            "training": {
                "loss": "BCEWithLogitsLoss (pos_weight=none, label_smoothing=0.03)",
                "optimizer": "AdamW lr=7e-4 wd=0.03",
                "schedule": "4-epoch warmup + cosine annealing",
                "batch_size": 128,
                "amp": "fp16",
                "ema_decay": 0.999,
                "augmentation": "noise 0.06 / amp 0.85-1.15 / shift ±120 samples / lead dropout 0.12 / time mask 12%",
                "early_stopping": "val macro-AUROC, patience=15",
                "seed": 42,
                "best_epoch": primary_test.get("best_epoch"),
            },
            "val_metrics": {
                "macro_auroc": round(float(primary_val["macro"]["auroc"]), 4),
                "macro_auprc": round(float(primary_val["macro"]["auprc"]), 4),
                "macro_f1": round(float(primary_val["macro"]["f1"]), 4),
            },
            "test_metrics": {
                "macro": {k: round(float(primary_test["macro"][k]), 4)
                          for k in ("auroc", "auprc", "precision", "recall", "f1")},
                "micro": {k: round(float(primary_test["micro"][k]), 4)
                          for k in ("auroc", "auprc", "precision", "recall", "f1")},
                "per_class": {
                    n: {k: round(float(primary_test["per_class"][n][k]), 4)
                        for k in ("auroc", "auprc", "precision", "recall", "f1", "support")}
                    for n in LABELS
                },
            },
        },
        "experiments": experiments,
        "environment": {
            "gpu": "NVIDIA GeForce RTX 4060 Laptop 8GB",
            "cpu": "Intel Core i9-14900HX",
            "ram_gb": 16,
            "torch": "2.11.0+cu128",
            "cuda": "12.8",
            "python": "3.14.0",
        },
        "artifacts": {
            "predictions_val": "outputs/experiments/exp13_ecg_resnet1d_wide/predictions_val.csv",
            "predictions_test": "outputs/experiments/exp13_ecg_resnet1d_wide/predictions_test.csv",
            "metrics_test": "outputs/experiments/exp13_ecg_resnet1d_wide/metrics_test.csv",
            "comparison": "outputs/experiments/comparison_test.csv",
            "checkpoints": "checkpoints/exp13_ecg_resnet1d_wide_best.pt",
            "figures": [
                "outputs/figures/comparison_val_curves.png",
                "outputs/figures/comparison_per_class_auroc.png",
                "outputs/figures/overfitting_diagnosis.png",
                "outputs/figures/exp13_ecg_resnet1d_wide_curves.png",
            ],
        },
    }

    out = REPO_ROOT / "outputs" / "experiments" / "metrics_summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"written: {out}")
    print(f"primary test macro-AUROC = {summary['primary_model']['test_metrics']['macro']['auroc']}")


if __name__ == "__main__":
    main()
