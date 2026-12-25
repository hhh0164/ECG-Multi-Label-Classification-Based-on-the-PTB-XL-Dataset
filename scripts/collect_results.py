"""汇总所有实验的测试集指标，生成对比表（成员 B）。

用法::

    python scripts/collect_results.py

输出
----
- ``outputs/comparison_test.csv``  每个实验一行（macro/micro + 每类 AUROC）
- ``outputs/comparison_per_class.csv`` 每实验 × 每类的 AUROC/AUPRC/F1
- 控制台打印对比表
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from src.pipeline.label_mapping import LABELS

DESCRIPTIONS = {
    "exp1_cnn1d_baseline": "CNN1D baseline",
    "exp2_ecg_resnet1d": "ECGResNet1D (main)",
    "exp3_ecg_resnet1d_posweight": "ECGResNet1D + pos_weight",
    "exp4_ecg_resnet1d_augment": "ECGResNet1D + augmentation",
    "exp5_ecg_resnet1d_regularized": "ECGResNet1D + regularization (shrunk)",
    "exp6_ecg_resnet1d_moe": "ECGResNet1D + MoE (time tokens)",
    "exp6d_ecg_resnet1d_dense_ffn": "ECGResNet1D + dense FFN (control)",
    "exp7_ecg_resnet1d_moe_sample": "ECGResNet1D + MoE (sample tokens)",
    "exp7d_ecg_resnet1d_dense_head": "ECGResNet1D + dense head (control)",
    "exp8_ecg_resnet1d_posweight_smooth": "ECGResNet1D + pos_weight + label smoothing",
    "exp9_ecg_resnet1d_seed43": "ECGResNet1D + seed 43",
    "exp10_ecg_resnet1d_seed44": "ECGResNet1D + seed 44",
    "exp11_ecg_resnet1d_500hz": "ECGResNet1D + 500 Hz input",
    "exp12_ecg_resnet1d_mixup": "ECGResNet1D + mixup",
    "exp13_ecg_resnet1d_wide": "ECGResNet1D wide + strong regularization (final)",
}


def main() -> None:
    rows, per_class_rows = [], []
    for metrics_json in sorted((REPO_ROOT / "outputs" / "experiments").glob("exp*/metrics_test.json")):
        exp = Path(metrics_json).parent.name
        with open(metrics_json, "r", encoding="utf-8") as f:
            m = json.load(f)
        row = {
            "experiment": exp,
            "description": DESCRIPTIONS.get(exp, exp),
            "best_epoch": m.get("best_epoch"),
            "val_macro_auroc": round(float(m.get("best_val_macro_auroc", float("nan"))), 4),
            "test_macro_auroc": round(float(m["macro"]["auroc"]), 4),
            "test_macro_auprc": round(float(m["macro"]["auprc"]), 4),
            "test_macro_f1": round(float(m["macro"]["f1"]), 4),
            "test_micro_auroc": round(float(m["micro"]["auroc"]), 4),
            "test_micro_auprc": round(float(m["micro"]["auprc"]), 4),
            "test_micro_f1": round(float(m["micro"]["f1"]), 4),
        }
        for name in LABELS:
            row[f"auroc_{name}"] = round(float(m["per_class"][name]["auroc"]), 4)
        rows.append(row)

        for name in LABELS:
            pc = m["per_class"][name]
            per_class_rows.append({
                "experiment": exp,
                "label": name,
                "auroc": round(float(pc["auroc"]), 4),
                "auprc": round(float(pc["auprc"]), 4),
                "precision": round(float(pc["precision"]), 4),
                "recall": round(float(pc["recall"]), 4),
                "f1": round(float(pc["f1"]), 4),
                "support": pc["support"],
            })

    if not rows:
        print("no metrics_test.json found under outputs/experiments/exp*/")
        return

    # 按验证集排序，避免用测试集做模型选择
    df = pd.DataFrame(rows).sort_values("val_macro_auroc", ascending=False)
    out = REPO_ROOT / "outputs" / "experiments" / "comparison_test.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.DataFrame(per_class_rows).to_csv(REPO_ROOT / "outputs" / "experiments" / "comparison_per_class.csv", index=False)

    show = ["description", "val_macro_auroc", "test_macro_auroc", "test_macro_auprc",
            "test_macro_f1", "test_micro_auroc"] + [f"auroc_{n}" for n in LABELS]
    print("\n=== test-set comparison (sorted by macro AUROC) ===")
    print(df[show].to_string(index=False))
    print(f"\nwritten: {out} and {REPO_ROOT / 'outputs' / 'experiments' / 'comparison_per_class.csv'}")


if __name__ == "__main__":
    main()
