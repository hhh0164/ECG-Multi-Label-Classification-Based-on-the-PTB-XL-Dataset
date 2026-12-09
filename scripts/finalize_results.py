#!/usr/bin/env python
"""按最终模型 exp13 生成根目录的最终指标包与对比表。

用法（仓库根目录）::

    python scripts/finalize_results.py

输出到 ``outputs/``::

    predictions_val.csv / predictions_test.csv   最终模型预测
    metrics_val.csv / metrics_test.csv           每类 + macro/micro 指标
    metrics_summary.json                          最终口径汇总
    model_comparison.csv                          全部实验按验证集 AUROC 排序

说明：本脚本用于在 C 的 evaluate.py 完成前固定最终口径；
C 仍应独立复算并以其评估脚本为最终交付物。
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]
PROB_COLUMNS = [f"prob_{label}" for label in LABELS]
TRUE_COLUMNS = [f"y_true_{label}" for label in LABELS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成最终模型指标包")
    parser.add_argument("--experiment", default="exp13_ecg_resnet1d_wide")
    parser.add_argument("--project-dir", default=str(REPO_ROOT / "project"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "outputs"))
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    per_class = {}
    aurocs, auprcs, supports = [], [], []
    for index, label in enumerate(LABELS):
        truth, prob = y_true[:, index], y_prob[:, index]
        support = int(truth.sum())
        auroc = float(roc_auc_score(truth, prob))
        auprc = float(average_precision_score(truth, prob))
        pred = (prob >= threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, pred, average="binary", zero_division=0
        )
        per_class[label] = {
            "auroc": auroc,
            "auprc": auprc,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": support,
        }
        aurocs.append(auroc)
        auprcs.append(auprc)
        supports.append(support)

    pred_all = (y_prob >= threshold).astype(int)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, pred_all, average="macro", zero_division=0
    )
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true, pred_all, average="micro", zero_division=0
    )
    return {
        "per_class": per_class,
        "macro": {
            "auroc": float(np.mean(aurocs)),
            "auprc": float(np.mean(auprcs)),
            "precision": float(p_macro),
            "recall": float(r_macro),
            "f1": float(f1_macro),
            "support": int(np.sum(supports)),
        },
        "micro": {
            "auroc": float(roc_auc_score(y_true.ravel(), y_prob.ravel())),
            "auprc": float(average_precision_score(y_true.ravel(), y_prob.ravel())),
            "precision": float(p_micro),
            "recall": float(r_micro),
            "f1": float(f1_micro),
            "support": int(np.sum(supports)),
        },
        "threshold": float(threshold),
        "n_samples": int(len(y_true)),
    }


def metrics_rows(metrics: dict) -> pd.DataFrame:
    rows = []
    for label in LABELS:
        row = {"label": label, **metrics["per_class"][label]}
        rows.append(row)
    rows.append({"label": "macro", **metrics["macro"]})
    rows.append({"label": "micro", **metrics["micro"]})
    return pd.DataFrame(rows)


def load_split(labels: pd.DataFrame, split: str) -> pd.DataFrame:
    frame = labels.loc[labels["split"] == split].sort_values("ecg_id").reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"split={split} 没有记录")
    return frame


def validate_predictions(pred: pd.DataFrame, truth: pd.DataFrame, split: str) -> None:
    if len(pred) != len(truth):
        raise ValueError(f"{split} 预测行数 {len(pred)} != split 记录数 {len(truth)}")
    if set(pred["ecg_id"]) != set(truth["ecg_id"]):
        raise ValueError(f"{split} 预测的 ecg_id 与 split.csv 不一致")
    merged = pred.merge(truth[["ecg_id", *[f"y_{label}" for label in LABELS]]], on="ecg_id")
    for label in LABELS:
        if not (merged[f"y_true_{label}"].astype(int) == merged[f"y_{label}"].astype(int)).all():
            raise ValueError(f"{split} 的 y_true_{label} 与 labels.csv 不一致")
    probs = pred[PROB_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(probs).all():
        raise ValueError(f"{split} 预测概率含 NaN/Inf")
    if probs.min() < 0 or probs.max() > 1:
        raise ValueError(f"{split} 预测概率超出 [0,1]")


def metrics_for(path: Path, truth: pd.DataFrame, threshold: float) -> dict:
    pred = pd.read_csv(path)
    validate_predictions(pred, truth, path.parent.name)
    return compute_metrics(
        truth[[f"y_{label}" for label in LABELS]].to_numpy(dtype=float),
        pred[PROB_COLUMNS].to_numpy(dtype=float),
        threshold,
    )


def build_comparison(project_dir: Path, labels: pd.DataFrame, threshold: float, final: str) -> pd.DataFrame:
    val_truth = load_split(labels, "val")
    test_truth = load_split(labels, "test")
    rows = []
    for val_path in sorted(project_dir.glob("outputs/*/predictions_val.csv")):
        test_path = val_path.parent / "predictions_test.csv"
        if not test_path.is_file():
            continue
        experiment = val_path.parent.name
        if experiment.endswith("_tta"):
            # TTA 是同一权重的推理变体，不参与“单模型”对比
            continue
        try:
            val_metrics = metrics_for(val_path, val_truth, threshold)
            test_metrics = metrics_for(test_path, test_truth, threshold)
        except ValueError as error:
            print(f"[skip] {experiment}: {error}")
            continue
        rows.append(
            {
                "experiment": experiment,
                "is_final": experiment == final,
                "n_val": val_metrics["n_samples"],
                "n_test": test_metrics["n_samples"],
                "val_macro_auroc": val_metrics["macro"]["auroc"],
                "val_macro_auprc": val_metrics["macro"]["auprc"],
                "val_macro_f1": val_metrics["macro"]["f1"],
                "test_macro_auroc": test_metrics["macro"]["auroc"],
                "test_macro_auprc": test_metrics["macro"]["auprc"],
                "test_macro_f1": test_metrics["macro"]["f1"],
            }
        )
    frame = pd.DataFrame(rows).sort_values("val_macro_auroc", ascending=False)
    return frame.reset_index(drop=True)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    project_dir = Path(args.project_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(out_dir / "labels.csv")
    split = pd.read_csv(out_dir / "split.csv")
    if len(labels) != len(split):
        raise ValueError("labels.csv 与 split.csv 行数不一致")

    exp_dir = project_dir / "outputs" / args.experiment
    val_pred_path = exp_dir / "predictions_val.csv"
    test_pred_path = exp_dir / "predictions_test.csv"
    if not (val_pred_path.is_file() and test_pred_path.is_file()):
        raise FileNotFoundError(f"缺少 {exp_dir} 下的 predictions_val/test.csv")

    val_truth = load_split(labels, "val")
    test_truth = load_split(labels, "test")

    val_pred = pd.read_csv(val_pred_path)
    test_pred = pd.read_csv(test_pred_path)
    validate_predictions(val_pred, val_truth, "val")
    validate_predictions(test_pred, test_truth, "test")
    if not (test_pred["fold"].astype(int) == 10).all():
        raise ValueError("测试集预测的 fold 不全是 10")

    val_metrics = compute_metrics(
        val_truth[[f"y_{label}" for label in LABELS]].to_numpy(dtype=float),
        val_pred[PROB_COLUMNS].to_numpy(dtype=float),
        args.threshold,
    )
    test_metrics = compute_metrics(
        test_truth[[f"y_{label}" for label in LABELS]].to_numpy(dtype=float),
        test_pred[PROB_COLUMNS].to_numpy(dtype=float),
        args.threshold,
    )

    shutil.copyfile(val_pred_path, out_dir / "predictions_val.csv")
    shutil.copyfile(test_pred_path, out_dir / "predictions_test.csv")
    metrics_rows(val_metrics).to_csv(out_dir / "metrics_val.csv", index=False)
    metrics_rows(test_metrics).to_csv(out_dir / "metrics_test.csv", index=False)

    comparison = build_comparison(project_dir, labels, args.threshold, args.experiment)
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)

    summary = {
        "final_model": args.experiment,
        "selection_criterion": "highest validation macro-AUROC",
        "labels": LABELS,
        "threshold": float(args.threshold),
        "test_set": {
            "split": "test",
            "fold": 10,
            "n_records": int(len(test_truth)),
            "n_patients": int(test_truth["patient_id"].nunique()),
        },
        "metrics": {"val": val_metrics, "test": test_metrics},
        "predictions": {
            "val": "outputs/predictions_val.csv",
            "test": "outputs/predictions_test.csv",
        },
        "data_sources": {
            "labels": "outputs/labels.csv",
            "split": "outputs/split.csv",
        },
        "comparison": "outputs/model_comparison.csv",
        "provenance": {
            "source_predictions": str(exp_dir.relative_to(REPO_ROOT) / "predictions_*.csv"),
            "generated_by": "scripts/finalize_results.py",
        },
        "notes": [
            "测试集只用于最终评估一次；其余实验仅作开发对比",
            "C 的 evaluate.py 应独立复算，并以最终交付脚本为准",
        ],
    }
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"final model : {args.experiment}")
    print(f"val  macro AUROC/AUPRC/F1: "
          f"{val_metrics['macro']['auroc']:.4f} / {val_metrics['macro']['auprc']:.4f} / "
          f"{val_metrics['macro']['f1']:.4f}")
    print(f"test macro AUROC/AUPRC/F1: "
          f"{test_metrics['macro']['auroc']:.4f} / {test_metrics['macro']['auprc']:.4f} / "
          f"{test_metrics['macro']['f1']:.4f}")
    print(f"written: {out_dir}/metrics_test.csv, metrics_summary.json, model_comparison.csv")


if __name__ == "__main__":
    main()
