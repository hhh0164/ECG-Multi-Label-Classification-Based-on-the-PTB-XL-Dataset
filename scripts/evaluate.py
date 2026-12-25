#!/usr/bin/env python
"""最终评估脚本（成员 C）。

从成员 B 导出的预测 CSV 独立复算最终模型 ``exp13_ecg_resnet1d_wide`` 的
每类与 macro/micro 指标、每类 2×2 混淆矩阵，并生成错误案例材料。

设计要点
--------
1. 标签顺序固定为 ``NORM, MI, STTC, CD, HYP``，标签与划分以根目录
   ``outputs/data/labels.csv`` / ``outputs/data/split.csv`` 为唯一来源；
2. 模型选择只看验证集 macro-AUROC（exp13 已由 B 选定），测试集只做最终评估；
3. 阈值策略：

   * ``val-f1``（默认）：对每个标签在 **验证集 fold 9** 上搜索使 F1 最大的
     阈值（基于 ``precision_recall_curve``），固定后原样用于测试集 fold 10；
   * ``fixed``：使用固定阈值（默认 0.5）。

   同时把默认 0.5 的指标写入 ``metrics_summary.json`` 的
   ``reference_threshold_0.5`` 字段作为对照，不参与阈值选择；
4. 输出到 ``outputs/final/``：

   - ``metrics_val.csv`` / ``metrics_test.csv``
   - ``metrics_summary.json``
   - ``predictions_val.csv`` / ``predictions_test.csv``（``pred_*`` 按最终阈值重算）
   - ``model_comparison.csv``（全部单模型，统一 0.5 阈值开发对比）
   - ``threshold_analysis.json``（验证集阈值搜索结果）
   - ``confusion_matrices/``（每类 2×2 混淆矩阵图与计数 CSV）
   - ``error_cases/``（至少 5 个错误案例：波形、真实/预测标签、概率）

用法（任选工作目录）::

    python scripts/evaluate.py
    python scripts/evaluate.py --threshold-strategy fixed --threshold 0.5
    python scripts/evaluate.py --skip-error-cases
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.label_mapping import LABELS as _SOURCE_LABELS  # noqa: E402

EXPERIMENTS_DIR = REPO_ROOT / "outputs" / "experiments"

LABELS = list(_SOURCE_LABELS)
TRUE_COLUMNS = [f"y_true_{label}" for label in LABELS]
PROB_COLUMNS = [f"prob_{label}" for label in LABELS]
PRED_COLUMNS = [f"pred_{label}" for label in LABELS]
LABEL_COLUMNS = [f"y_{label}" for label in LABELS]

LEAD_ORDER = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
SAMPLING_RATE = 100
SIGNAL_LENGTH = 1000

# 人工挑选的 8 个错误案例，覆盖假阳性/假阴性、多标签漏诊、无诊断代码记录、
# likelihood 噪声与阈值边界等不同类型。所有案例在最终阈值下均为错误预测。
DEFAULT_ERROR_CASES: list[tuple[int, str, str]] = [
    (1186, "NORM 被误判为多类病理（假阳性，报告与标签不一致）",
     "NORM predicted as multiple pathologies (false positives; report inconsistent with label)"),
    (10766, "多标签 STTC+CD+HYP 全部漏诊，误判为 NORM",
     "All three labels STTC+CD+HYP missed; predicted NORM"),
    (8872, "无诊断代码记录（全 0 标签）被预测为 MI/STTC/HYP",
     "Zero-label record (no diagnostic code) predicted as MI/STTC/HYP"),
    (1447, "ASMI likelihood=15 的 MI+HYP 被预测为 NORM",
     "MI+HYP with ASMI likelihood=15 predicted as NORM"),
    (10563, "STTC+CD+HYP 漏诊 STTC/HYP，误增 MI",
     "STTC+CD+HYP: missed STTC/HYP, extra MI false positive"),
    (4979, "NORM+NST_（likelihood=0）被预测为 MI+CD",
     "NORM+NST_ (likelihood=0) predicted as MI+CD"),
    (3486, "NORM+CD+HYP 部分命中 CD，漏诊 NORM/HYP 并误增 MI",
     "NORM+CD+HYP: CD hit, but NORM/HYP missed and extra MI"),
    (4656, "MI+STTC+HYP 漏诊 MI，误增 CD",
     "MI+STTC+HYP: missed MI, extra CD false positive"),
]


# ---------------------------------------------------------------------------
# 路径与数据读取
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="最终评估与错误分析（成员 C）")
    parser.add_argument("--experiment", default="exp13_ecg_resnet1d_wide")
    parser.add_argument("--labels-dir", default=str(REPO_ROOT / "outputs" / "data"))
    parser.add_argument("--experiments-dir", default=str(EXPERIMENTS_DIR))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / "final"))
    parser.add_argument(
        "--threshold-strategy",
        choices=("val-f1", "fixed"),
        default="val-f1",
        help="val-f1：验证集逐类 F1 最优阈值；fixed：固定 --threshold",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--comparison-threshold",
        type=float,
        default=0.5,
        help="过程实验对比表统一使用的阈值",
    )
    parser.add_argument("--data-root", default="auto")
    parser.add_argument("--skip-error-cases", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    return parser.parse_args()


def resolve_data_root(explicit: str | Path | None = None) -> Path | None:
    """定位 PTB-XL 根目录（含 ptbxl_database.csv 与 records100/）。"""
    candidates: list[Path] = []
    env = os.environ.get("PTBXL_DB_DIR")
    if env:
        candidates.append(Path(env))

    text = "" if explicit is None else str(explicit).strip()
    if text and text.lower() not in {"auto", "none", "."}:
        p = Path(text)
        candidates.append(p if p.is_absolute() else (REPO_ROOT / p))

    for pattern in ("datasets/*/ptbxl_database.csv", "data/*/ptbxl_database.csv"):
        for db_file in sorted(REPO_ROOT.glob(pattern)):
            candidates.append(db_file.parent)

    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "ptbxl_database.csv").is_file():
            return candidate
    return None


def load_truth(labels_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取并校验 labels.csv 与 split.csv，返回按 ecg_id 排序的表。"""
    labels = pd.read_csv(labels_dir / "labels.csv")
    split = pd.read_csv(labels_dir / "split.csv")
    required_labels = {"ecg_id", "patient_id", "strat_fold", "split", "filename_lr", *LABEL_COLUMNS}
    missing = required_labels - set(labels.columns)
    if missing:
        raise ValueError(f"labels.csv 缺少列: {sorted(missing)}")
    if len(labels) != len(split):
        raise ValueError("labels.csv 与 split.csv 行数不一致")
    if set(labels["ecg_id"]) != set(split["ecg_id"]):
        raise ValueError("labels.csv 与 split.csv 的 ecg_id 集合不一致")

    merged = labels.merge(
        split[["ecg_id", "patient_id", "strat_fold", "split"]],
        on="ecg_id",
        how="inner",
        suffixes=("", "_split"),
    )
    if len(merged) != len(labels):
        raise ValueError("labels.csv 与 split.csv 合并后行数变化")
    if not (merged["split"] == merged["split_split"]).all():
        raise ValueError("labels.csv 与 split.csv 的 split 列不一致")
    merged = merged.drop(columns=["patient_id_split", "strat_fold_split", "split_split"])
    if not set(merged["split"].unique()).issubset({"train", "val", "test"}):
        raise ValueError(f"split 列含非法取值: {set(merged['split'].unique())}")
    return merged.sort_values("ecg_id").reset_index(drop=True), split


def _split_truth(truth: pd.DataFrame, split: str) -> pd.DataFrame:
    frame = truth.loc[truth["split"] == split].sort_values("ecg_id").reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"split={split} 没有记录")
    return frame


def load_predictions(
    path: Path,
    truth_split: pd.DataFrame,
    require_meta: bool = True,
) -> pd.DataFrame:
    """读取预测 CSV 并按 split 真值对齐、校验。"""
    pred = pd.read_csv(path)
    needed = {"ecg_id", *TRUE_COLUMNS, *PROB_COLUMNS}
    missing = needed - set(pred.columns)
    if missing:
        raise ValueError(f"{path} 缺少列: {sorted(missing)}")
    if len(pred) != len(truth_split):
        raise ValueError(f"{path}: 行数 {len(pred)} != split 记录数 {len(truth_split)}")
    if pred["ecg_id"].duplicated().any():
        raise ValueError(f"{path}: ecg_id 重复")
    if set(pred["ecg_id"]) != set(truth_split["ecg_id"]):
        raise ValueError(f"{path}: ecg_id 与 labels.csv/split.csv 不一致")

    pred = pred.set_index("ecg_id").reindex(truth_split["ecg_id"]).reset_index()
    for label, col in zip(LABELS, TRUE_COLUMNS):
        truth_vals = truth_split[f"y_{label}"].astype(int).to_numpy()
        pred_vals = pred[col].astype(int).to_numpy()
        if not np.array_equal(truth_vals, pred_vals):
            raise ValueError(f"{path}: {col} 与 labels.csv 不一致")

    probs = pred[PROB_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(probs).all():
        raise ValueError(f"{path}: 预测概率含 NaN/Inf")
    if probs.min() < 0 or probs.max() > 1:
        raise ValueError(f"{path}: 预测概率超出 [0,1]")

    if require_meta:
        if "fold" in pred.columns:
            if not np.array_equal(pred["fold"].astype(int).to_numpy(),
                                  truth_split["strat_fold"].astype(int).to_numpy()):
                raise ValueError(f"{path}: fold 与 split.csv 的 strat_fold 不一致")
        if "patient_id" in pred.columns:
            a = pd.to_numeric(pred["patient_id"], errors="coerce").to_numpy()
            b = pd.to_numeric(truth_split["patient_id"], errors="coerce").to_numpy()
            if not np.allclose(a, b, equal_nan=True):
                raise ValueError(f"{path}: patient_id 与 labels.csv 不一致")
    return pred


# ---------------------------------------------------------------------------
# 指标与阈值
# ---------------------------------------------------------------------------
def select_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """在验证集上搜索使 F1 最大的阈值。

    候选阈值来自 ``precision_recall_curve``；若多个阈值并列最优，取最接近
    0.5 的一个，避免无依据地偏向极端阈值。返回 ``(threshold, best_f1)``。
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0
    p, r = precision[:-1], recall[:-1]
    f1 = 2.0 * p * r / np.maximum(p + r, 1e-12)
    valid = (thresholds > 0) & (thresholds < 1) & np.isfinite(f1)
    if not valid.any():
        return 0.5, float(f1.max(initial=0.0))
    masked = np.where(valid, f1, -np.inf)
    best = masked.max()
    candidates = np.flatnonzero(valid & (masked >= best - 1e-12))
    chosen = candidates[np.argmin(np.abs(thresholds[candidates] - 0.5))]
    return round(float(thresholds[chosen]), 6), float(best)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: dict[str, float] | np.ndarray,
) -> dict[str, Any]:
    """计算每类、macro、micro 指标与阈值化后的集合级指标。"""
    if isinstance(thresholds, dict):
        threshold_array = np.array([thresholds[label] for label in LABELS], dtype=float)
    elif np.isscalar(thresholds):
        threshold_array = np.full(len(LABELS), float(thresholds), dtype=float)
    else:
        threshold_array = np.asarray(thresholds, dtype=float)

    per_class: dict[str, dict[str, Any]] = {}
    aurocs, auprcs, supports = [], [], []
    y_pred = np.zeros_like(y_true, dtype=int)
    for index, label in enumerate(LABELS):
        truth = y_true[:, index]
        prob = y_prob[:, index]
        support = int(truth.sum())
        pred = (prob >= threshold_array[index]).astype(int)
        y_pred[:, index] = pred
        auroc = float(roc_auc_score(truth, prob))
        auprc = float(average_precision_score(truth, prob))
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
            "threshold": float(threshold_array[index]),
        }
        aurocs.append(auroc)
        auprcs.append(auprc)
        supports.append(support)

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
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
        "thresholds": {label: float(threshold_array[i]) for i, label in enumerate(LABELS)},
        "n_samples": int(len(y_true)),
        "exact_match_ratio": float((y_pred == y_true).all(axis=1).mean()),
        "hamming_accuracy": float((y_pred == y_true).mean()),
        "avg_true_labels": float(y_true.sum(axis=1).mean()),
        "avg_pred_labels": float(y_pred.sum(axis=1).mean()),
    }


def metrics_rows(metrics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for label in LABELS:
        row = {"label": label, **{k: v for k, v in metrics["per_class"][label].items() if k != "threshold"}}
        rows.append(row)
    rows.append({"label": "macro", **metrics["macro"]})
    rows.append({"label": "micro", **metrics["micro"]})
    columns = ["label", "auroc", "auprc", "precision", "recall", "f1", "support"]
    return pd.DataFrame(rows)[columns]


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for index, label in enumerate(LABELS):
        tn, fp, fn, tp = confusion_matrix(
            y_true[:, index], y_pred[:, index], labels=[0, 1]
        ).ravel()
        out[label] = {"tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn)}
    return out


def confusion_rows(counts: dict[str, dict[str, int]]) -> pd.DataFrame:
    rows = []
    for label in LABELS:
        c = counts[label]
        support = c["tp"] + c["fn"]
        predicted_positive = c["tp"] + c["fp"]
        rows.append(
            {
                "label": label,
                "tp": c["tp"],
                "fn": c["fn"],
                "fp": c["fp"],
                "tn": c["tn"],
                "support": support,
                "predicted_positive": predicted_positive,
                "sensitivity_tpr": c["tp"] / support if support else 0.0,
                "specificity_tnr": c["tn"] / (c["tn"] + c["fp"]) if (c["tn"] + c["fp"]) else 0.0,
                "precision_ppv": c["tp"] / predicted_positive if predicted_positive else 0.0,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 图表
# ---------------------------------------------------------------------------
def _save(fig: plt.Figure, path: Path, dpi: int = 160) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_all(
    counts: dict[str, dict[str, int]],
    title: str,
    path: Path,
    thresholds: dict[str, float] | None = None,
) -> None:
    fig, axes = plt.subplots(1, len(LABELS), figsize=(3.0 * len(LABELS), 3.0))
    for ax, label in zip(axes, LABELS):
        c = counts[label]
        matrix = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=int)
        row_sums = matrix.sum(axis=1, keepdims=True)
        norm = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float),
                         where=row_sums != 0)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                value = matrix[i, j]
                pct = norm[i, j] * 100
                color = "white" if norm[i, j] > 0.6 else "black"
                ax.text(j, i, f"{value}\n({pct:.1f}%)", ha="center", va="center",
                        fontsize=10, color=color)
        subtitle = label if thresholds is None else f"{label} (t={thresholds[label]:.3f})"
        ax.set_title(subtitle, fontsize=11)
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])
        ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    _save(fig, path)


def plot_confusion_one(
    label: str,
    c: dict[str, int],
    threshold: float,
    path: Path,
    dpi: int = 160,
) -> None:
    matrix = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=int)
    row_sums = matrix.sum(axis=1, keepdims=True)
    norm = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float),
                     where=row_sums != 0)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            value = matrix[i, j]
            pct = norm[i, j] * 100
            color = "white" if norm[i, j] > 0.6 else "black"
            ax.text(j, i, f"{value}\n({pct:.1f}%)", ha="center", va="center",
                    fontsize=12, color=color)
    ax.set_title(f"{label} confusion matrix (threshold={threshold:.3f})")
    ax.set_xticks([0, 1], ["Predicted 0", "Predicted 1"])
    ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
    fig.tight_layout()
    _save(fig, path, dpi=dpi)


def plot_per_class_metrics(metrics: dict[str, Any], path: Path) -> None:
    labels = LABELS
    auroc = [metrics["per_class"][l]["auroc"] for l in labels]
    auprc = [metrics["per_class"][l]["auprc"] for l in labels]
    f1 = [metrics["per_class"][l]["f1"] for l in labels]
    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.bar(x - width, auroc, width, label="AUROC", color="#1f77b4")
    ax.bar(x, auprc, width, label="AUPRC", color="#2ca02c")
    ax.bar(x + width, f1, width, label="F1", color="#ff7f0e")
    for i in range(len(labels)):
        ax.text(x[i] - width, auroc[i] + 0.008, f"{auroc[i]:.3f}", ha="center", fontsize=7)
        ax.text(x[i], auprc[i] + 0.008, f"{auprc[i]:.3f}", ha="center", fontsize=7)
        ax.text(x[i] + width, f1[i] + 0.008, f"{f1[i]:.3f}", ha="center", fontsize=7)
    ax.axhline(metrics["macro"]["auroc"], color="#1f77b4", linestyle="--", linewidth=1,
               alpha=0.7, label=f"macro AUROC {metrics['macro']['auroc']:.3f}")
    ax.axhline(metrics["macro"]["f1"], color="#ff7f0e", linestyle=":", linewidth=1,
               alpha=0.8, label=f"macro F1 {metrics['macro']['f1']:.3f}")
    ax.set_xticks(x, labels)
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("score")
    ax.set_title("Test per-class metrics (exp13, validation-tuned thresholds)")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    fig.tight_layout()
    _save(fig, path)


def plot_threshold_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    selected: dict[str, float],
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, len(LABELS), figsize=(3.0 * len(LABELS), 2.8), sharey=True)
    for index, (ax, label) in enumerate(zip(axes, LABELS)):
        precision, recall, thresholds = precision_recall_curve(y_true[:, index], y_prob[:, index])
        p, r = precision[:-1], recall[:-1]
        f1 = 2.0 * p * r / np.maximum(p + r, 1e-12)
        ax.plot(thresholds, f1, color="#1f77b4", linewidth=1.4)
        ax.axvline(0.5, color="#999999", linestyle="--", linewidth=1, label="0.5")
        ax.axvline(selected[label], color="#d62728", linestyle="-", linewidth=1.2,
                   label=f"best={selected[label]:.3f}")
        best_f1 = float(f1[np.argmin(np.abs(thresholds - selected[label]))])
        ax.axhline(best_f1, color="#d62728", linestyle=":", linewidth=0.9)
        ax.set_title(label, fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.set_xlabel("threshold")
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc="lower left")
    axes[0].set_ylabel("validation F1")
    fig.suptitle("Per-class F1 vs threshold on validation set (threshold selection)", fontsize=12)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# 波形读取与错误案例
# ---------------------------------------------------------------------------
def _read_header(hea_path: Path) -> tuple[int, float, int, np.ndarray, np.ndarray]:
    with open(hea_path, "r", encoding="latin-1") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    head = lines[0].split()
    n_sig, fs, n_samples = int(head[1]), float(head[2]), int(head[3])
    gains = np.zeros(n_sig, dtype=np.float64)
    baselines = np.zeros(n_sig, dtype=np.float64)
    for i in range(n_sig):
        parts = lines[1 + i].split()
        gain_field = parts[2]
        if "(" in gain_field:
            gain_str, rest = gain_field.split("(", 1)
            baseline = float(rest.split(")")[0])
        else:
            gain_str, baseline = gain_field.split("/")[0], 0.0
        gains[i] = float(gain_str)
        baselines[i] = baseline
    return n_sig, fs, n_samples, gains, baselines


def read_record_16bit(record_path_without_ext: Path) -> np.ndarray:
    """读取 WFDB format-16 记录，返回物理值 (12, 1000)（mV, float32）。"""
    hea_path = record_path_without_ext.with_suffix(".hea")
    dat_path = record_path_without_ext.with_suffix(".dat")
    n_sig, fs, n_samples, gains, baselines = _read_header(hea_path)
    if n_sig != len(LEAD_ORDER) or abs(fs - SAMPLING_RATE) > 1e-6 or n_samples != SIGNAL_LENGTH:
        raise ValueError(
            f"{record_path_without_ext}: 非预期头信息 n_sig={n_sig} fs={fs} n_samples={n_samples}"
        )
    raw = np.fromfile(dat_path, dtype="<i2")
    if raw.size != n_sig * n_samples:
        raise ValueError(f"{dat_path}: 期望 {n_sig * n_samples} 个 int16，实际 {raw.size}")
    sig = raw.reshape(n_samples, n_sig).T.astype(np.float32)
    return (sig - baselines[:, None].astype(np.float32)) / gains[:, None].astype(np.float32)


def _format_labels(binary: np.ndarray) -> str:
    names = [label for label, flag in zip(LABELS, binary) if int(flag) == 1]
    return ",".join(names) if names else "-"


def _fmt_scp(scp_text: str) -> str:
    try:
        mapping = json.loads(str(scp_text).replace("'", '"'))
        return ", ".join(f"{k}={v:g}" for k, v in mapping.items())
    except Exception:
        return str(scp_text)


def plot_error_case(
    ecg_id: int,
    waveform: np.ndarray,
    probabilities: dict[str, float],
    thresholds: dict[str, float],
    true_binary: np.ndarray,
    pred_binary: np.ndarray,
    true_text: str,
    pred_text: str,
    category: str,
    meta_text: str,
    path: Path,
) -> None:
    fig = plt.figure(figsize=(16, 11))
    outer = GridSpec(2, 1, height_ratios=[2.35, 1.0], hspace=0.28, figure=fig)
    lead_grid = GridSpecFromSubplotSpec(4, 3, subplot_spec=outer[0], hspace=0.55, wspace=0.28)
    bottom = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.15, 1.0],
                                     wspace=0.18)

    time = np.arange(waveform.shape[1]) / SAMPLING_RATE
    lead_axes = []
    for index, lead in enumerate(LEAD_ORDER):
        ax = fig.add_subplot(lead_grid[index // 3, index % 3])
        ax.plot(time, waveform[index], color="#1f4e79", linewidth=0.9)
        ax.set_title(lead, loc="left", fontsize=9, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.set_xlim(0, time[-1])
        ax.tick_params(labelsize=7)
        if index // 3 == 3:
            ax.set_xlabel("time (s)", fontsize=8)
        if index % 3 == 0:
            ax.set_ylabel("mV", fontsize=8)
        lead_axes.append(ax)

    ax_prob = fig.add_subplot(bottom[0])
    y_pos = np.arange(len(LABELS))[::-1]
    probs = [probabilities[label] for label in LABELS]
    colors = []
    for i, label in enumerate(LABELS):
        t = int(true_binary[i]) == 1
        p = int(pred_binary[i]) == 1
        if t and p:
            colors.append("#2ca02c")   # TP
        elif t and not p:
            colors.append("#ff7f0e")   # FN
        elif (not t) and p:
            colors.append("#d62728")   # FP
        else:
            colors.append("#bdbdbd")   # TN
    ax_prob.barh(y_pos, probs, color=colors, height=0.55)
    for i, label in enumerate(LABELS):
        p = probabilities[label]
        ax_prob.plot([thresholds[label], thresholds[label]], [y_pos[i] - 0.32, y_pos[i] + 0.32],
                     color="black", linewidth=1.8)
        ax_prob.text(min(p + 0.015, 0.90), y_pos[i], f"{p:.3f}", va="center", fontsize=8)
    ax_prob.set_yticks(y_pos, LABELS)
    ax_prob.set_xlim(0, 1.0)
    ax_prob.set_xlabel("predicted probability (black tick = threshold)")
    ax_prob.set_title("Class probabilities: TP / FN / FP / TN", fontsize=10)
    ax_prob.grid(alpha=0.25, axis="x")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#2ca02c", label="TP (true=1, pred=1)"),
        plt.Rectangle((0, 0), 1, 1, color="#ff7f0e", label="FN (true=1, pred=0)"),
        plt.Rectangle((0, 0), 1, 1, color="#d62728", label="FP (true=0, pred=1)"),
        plt.Rectangle((0, 0), 1, 1, color="#bdbdbd", label="TN (true=0, pred=0)"),
    ]
    ax_prob.legend(handles=handles, fontsize=7, loc="lower right")

    ax_text = fig.add_subplot(bottom[1])
    ax_text.axis("off")
    lines = [
        f"ECG ID: {ecg_id}",
        f"True labels : {true_text}",
        f"Pred labels : {pred_text}",
        f"Category    : {category}",
        "",
        meta_text,
    ]
    ax_text.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=9,
                 family="DejaVu Sans", linespacing=1.45,
                 bbox=dict(boxstyle="round,pad=0.6", facecolor="#f5f6f8", edgecolor="#bbbbbb"))

    fig.suptitle(f"Error case ECG {ecg_id}: true [{true_text}] vs predicted [{pred_text}]",
                 fontsize=14, y=0.995)
    _save(fig, path, dpi=150)


def generate_error_cases(
    test_pred: pd.DataFrame,
    test_truth: pd.DataFrame,
    thresholds: dict[str, float],
    data_root: Path | None,
    out_dir: Path,
) -> None:
    """生成 8 个错误案例的 CSV、说明与波形图。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    db = None
    if data_root is not None and (data_root / "ptbxl_database.csv").is_file():
        db = pd.read_csv(data_root / "ptbxl_database.csv", index_col="ecg_id")

    truth_lookup = test_truth.set_index("ecg_id")
    pred_lookup = test_pred.set_index("ecg_id")

    rows: list[dict[str, Any]] = []
    for rank, (ecg_id, category, category_en) in enumerate(DEFAULT_ERROR_CASES, start=1):
        if ecg_id not in pred_lookup.index or ecg_id not in truth_lookup.index:
            print(f"[warn] 错误案例 ecg_id={ecg_id} 不在测试集预测中，跳过")
            continue
        t_row = truth_lookup.loc[ecg_id]
        p_row = pred_lookup.loc[ecg_id]
        y_true = np.array([int(t_row[f"y_{label}"]) for label in LABELS])
        probs = np.array([float(p_row[f"prob_{label}"]) for label in LABELS])
        y_pred = np.array([int(probs[i] >= thresholds[LABELS[i]]) for i in range(len(LABELS))])
        if np.array_equal(y_true, y_pred):
            print(f"[warn] ecg_id={ecg_id} 在当前阈值下不是错误预测")
        fn_labels = [l for l in LABELS if y_true[LABELS.index(l)] == 1 and y_pred[LABELS.index(l)] == 0]
        fp_labels = [l for l in LABELS if y_true[LABELS.index(l)] == 0 and y_pred[LABELS.index(l)] == 1]
        true_text = _format_labels(y_true)
        pred_text = _format_labels(y_pred)

        meta_parts = []
        scp_text = ""
        report_text = ""
        age = sex = None
        filename_lr = str(t_row["filename_lr"])
        if db is not None and ecg_id in db.index:
            r = db.loc[ecg_id]
            scp_text = _fmt_scp(r.get("scp_codes", ""))
            report_text = str(r.get("report", "")).strip()
            age = r.get("age")
            sex = r.get("sex")
            age_display = "unknown (raw 300)" if pd.isna(age) or float(age) == 300 else str(int(age))
            sex_display = "unknown" if pd.isna(sex) else f"{int(sex)} ({'male' if int(sex) == 1 else 'female'})"
            meta_parts.append(f"SCP codes: {scp_text}")
            meta_parts.append(f"Age: {age_display}   Sex: {sex_display}")
            if report_text:
                snippet = report_text if len(report_text) <= 260 else report_text[:257] + "..."
                meta_parts.append(f"Report: {snippet}")
        meta_parts.append("Probs: " + ", ".join(f"{l}={probs[i]:.3f}" for i, l in enumerate(LABELS)))
        meta_parts.append("Thresholds: " + ", ".join(f"{l}={thresholds[l]:.3f}" for l in LABELS))
        meta_text = "\n".join(meta_parts)

        figure_name = f"ecg_{ecg_id:05d}.png"
        waveform = None
        if data_root is not None:
            record_path = data_root / filename_lr.replace("/", os.sep)
            if record_path.with_suffix(".hea").is_file() and record_path.with_suffix(".dat").is_file():
                try:
                    waveform = read_record_16bit(record_path)
                except Exception as exc:  # pragma: no cover - 数据缺失时降级
                    print(f"[warn] 读取 {record_path} 失败: {exc}")
            else:
                print(f"[warn] 缺少波形文件: {record_path}")
        if waveform is not None:
            plot_error_case(
                ecg_id=ecg_id,
                waveform=waveform,
                probabilities={l: float(probs[i]) for i, l in enumerate(LABELS)},
                thresholds=thresholds,
                true_binary=y_true,
                pred_binary=y_pred,
                true_text=true_text,
                pred_text=pred_text,
                category=category_en,
                meta_text=meta_text,
                path=out_dir / figure_name,
            )
        else:
            # 没有原始数据时仍保存概率图，保证材料可追溯
            fig, ax = plt.subplots(figsize=(6, 3))
            y_pos = np.arange(len(LABELS))[::-1]
            ax.barh(y_pos, probs, color=["#2ca02c" if y_true[i] == y_pred[i] == 1 else
                                         "#ff7f0e" if y_true[i] == 1 else
                                         "#d62728" if y_pred[i] == 1 else "#bdbdbd"
                                         for i in range(len(LABELS))])
            ax.set_yticks(y_pos, LABELS)
            ax.set_xlim(0, 1)
            ax.set_title(f"ECG {ecg_id}: true [{true_text}] vs pred [{pred_text}]")
            fig.tight_layout()
            _save(fig, out_dir / figure_name)

        row = {
            "rank": rank,
            "category": category,
            "ecg_id": ecg_id,
            "patient_id": int(t_row["patient_id"]) if pd.notna(t_row["patient_id"]) else None,
            "fold": int(t_row["strat_fold"]),
            "filename_lr": filename_lr,
            "age": None if pd.isna(age) or age == 300 else (int(age) if age is not None else None),
            "sex": None if pd.isna(sex) else int(sex),
            "scp_codes": scp_text,
            "report": report_text,
            "true_labels": true_text,
            "pred_labels": pred_text,
            "fn_labels": ",".join(fn_labels) if fn_labels else "-",
            "fp_labels": ",".join(fp_labels) if fp_labels else "-",
            "n_errors": int((y_true != y_pred).sum()),
            "figure": figure_name,
        }
        for i, label in enumerate(LABELS):
            row[f"y_true_{label}"] = int(y_true[i])
            row[f"prob_{label}"] = float(probs[i])
            row[f"pred_{label}"] = int(y_pred[i])
            row[f"threshold_{label}"] = float(thresholds[label])
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "error_cases.csv", index=False)

    md_lines = [
        "# 错误预测案例清单（由 `scripts/evaluate.py` 生成）",
        "",
        "| # | ECG ID | 类型 | 真实标签 | 预测标签 | 漏诊 (FN) | 误报 (FP) | 图 |",
        "|---:|---:|---|---|---|---|---|---|",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['rank']} | {row['ecg_id']} | {row['category']} | {row['true_labels']} | "
            f"{row['pred_labels']} | {row['fn_labels']} | {row['fp_labels']} | "
            f"[{row['figure']}]({row['figure']}) |"
        )
    md_lines.extend(["", "> 说明：年龄 300 为 PTB-XL 原始数据中的缺失/无效记录，展示为缺失。", ""])
    (out_dir / "error_cases.md").write_text("\n".join(md_lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 过程实验对比（统一阈值 0.5）
# ---------------------------------------------------------------------------
def build_model_comparison(
    experiments_dir: Path,
    truth: pd.DataFrame,
    threshold: float,
    final_experiment: str,
) -> pd.DataFrame:
    val_truth = _split_truth(truth, "val")
    test_truth = _split_truth(truth, "test")
    rows = []
    for val_path in sorted(experiments_dir.glob("*/predictions_val.csv")):
        test_path = val_path.parent / "predictions_test.csv"
        if not test_path.is_file():
            continue
        experiment = val_path.parent.name
        if experiment.endswith("_tta"):
            continue
        try:
            val_pred = load_predictions(val_path, val_truth, require_meta=False)
            test_pred = load_predictions(test_path, test_truth, require_meta=False)
        except ValueError as error:
            print(f"[skip] {experiment}: {error}")
            continue
        val_metrics = compute_metrics(
            val_truth[LABEL_COLUMNS].to_numpy(dtype=int),
            val_pred[PROB_COLUMNS].to_numpy(dtype=float),
            threshold,
        )
        test_metrics = compute_metrics(
            test_truth[LABEL_COLUMNS].to_numpy(dtype=int),
            test_pred[PROB_COLUMNS].to_numpy(dtype=float),
            threshold,
        )
        rows.append(
            {
                "experiment": experiment,
                "is_final": experiment == final_experiment,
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
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values("val_macro_auroc", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _abs(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def main() -> None:
    args = parse_args()
    labels_dir = _abs(args.labels_dir)
    experiments_dir = _abs(args.experiments_dir)
    out_dir = _abs(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    truth, _split_raw = load_truth(labels_dir)
    val_truth = _split_truth(truth, "val")
    test_truth = _split_truth(truth, "test")

    exp_dir = experiments_dir / args.experiment
    val_pred_path = exp_dir / "predictions_val.csv"
    test_pred_path = exp_dir / "predictions_test.csv"
    if not (val_pred_path.is_file() and test_pred_path.is_file()):
        raise FileNotFoundError(f"缺少 {exp_dir} 下的 predictions_val/test.csv")

    val_pred = load_predictions(val_pred_path, val_truth, require_meta=True)
    test_pred = load_predictions(test_pred_path, test_truth, require_meta=True)
    if not (test_pred["fold"].astype(int) == 10).all():
        raise ValueError("测试集预测的 fold 不全是 10")

    y_val = val_truth[LABEL_COLUMNS].to_numpy(dtype=int)
    p_val = val_pred[PROB_COLUMNS].to_numpy(dtype=float)
    y_test = test_truth[LABEL_COLUMNS].to_numpy(dtype=int)
    p_test = test_pred[PROB_COLUMNS].to_numpy(dtype=float)

    # ---- 阈值选择（只能使用验证集） ----
    selected_thresholds: dict[str, float] = {}
    threshold_search: list[dict[str, float]] = []
    if args.threshold_strategy == "val-f1":
        for index, label in enumerate(LABELS):
            best_t, best_f1 = select_f1_threshold(y_val[:, index], p_val[:, index])
            selected_thresholds[label] = best_t
            f1_at_05 = precision_recall_fscore_support(
                y_val[:, index], (p_val[:, index] >= 0.5).astype(int),
                average="binary", zero_division=0
            )[2]
            threshold_search.append(
                {
                    "label": label,
                    "val_best_threshold": best_t,
                    "val_f1_at_best": float(best_f1),
                    "val_f1_at_0_5": float(f1_at_05),
                }
            )
    else:
        selected_thresholds = {label: float(args.threshold) for label in LABELS}

    val_metrics = compute_metrics(y_val, p_val, selected_thresholds)
    test_metrics = compute_metrics(y_test, p_test, selected_thresholds)

    # 默认 0.5 对照（不参与阈值选择）
    ref_val_metrics = compute_metrics(y_val, p_val, 0.5)
    ref_test_metrics = compute_metrics(y_test, p_test, 0.5)

    # ---- 写输出 ----
    for split_name, pred_frame, thresholds in (
        ("val", val_pred, selected_thresholds),
        ("test", test_pred, selected_thresholds),
    ):
        frame = pred_frame.copy()
        for label in LABELS:
            frame[f"pred_{label}"] = (
                frame[f"prob_{label}"].to_numpy(dtype=float) >= thresholds[label]
            ).astype(int)
        # 保持 B 导出的列顺序
        source_cols = pd.read_csv(val_pred_path if split_name == "val" else test_pred_path,
                                  nrows=0).columns.tolist()
        frame = frame[[c for c in source_cols if c in frame.columns]]
        frame.to_csv(out_dir / f"predictions_{split_name}.csv", index=False)

    metrics_rows(val_metrics).to_csv(out_dir / "metrics_val.csv", index=False)
    metrics_rows(test_metrics).to_csv(out_dir / "metrics_test.csv", index=False)

    # 混淆矩阵
    val_counts = confusion_counts(y_val, (p_val >= np.array([selected_thresholds[l] for l in LABELS])).astype(int))
    test_counts = confusion_counts(y_test, (p_test >= np.array([selected_thresholds[l] for l in LABELS])).astype(int))
    conf_dir = out_dir / "confusion_matrices"
    conf_dir.mkdir(parents=True, exist_ok=True)
    confusion_rows(test_counts).to_csv(conf_dir / "confusion_test.csv", index=False)
    confusion_rows(val_counts).to_csv(conf_dir / "confusion_val.csv", index=False)
    if not args.skip_figures:
        plot_confusion_all(test_counts, "Test confusion matrices (exp13, final thresholds)",
                           conf_dir / "confusion_test_all.png", selected_thresholds)
        plot_confusion_all(val_counts, "Validation confusion matrices (exp13, final thresholds)",
                           conf_dir / "confusion_val_all.png", selected_thresholds)
        for label in LABELS:
            plot_confusion_one(label, test_counts[label], selected_thresholds[label],
                               conf_dir / f"confusion_test_{label}.png")
        plot_per_class_metrics(test_metrics, out_dir / "metrics_per_class_test.png")
        if args.threshold_strategy == "val-f1":
            plot_threshold_curves(y_val, p_val, selected_thresholds,
                                  out_dir / "threshold_selection_val.png")

    # 过程实验对比（统一 0.5 阈值）
    comparison = build_model_comparison(experiments_dir, truth, args.comparison_threshold, args.experiment)
    if not comparison.empty:
        comparison.to_csv(out_dir / "model_comparison.csv", index=False)

    # 阈值分析文件
    threshold_analysis = {
        "strategy": args.threshold_strategy,
        "default_threshold": 0.5,
        "selected_thresholds": selected_thresholds,
        "selection_split": "val (fold 9)",
        "selection_metric": "per-class F1",
        "per_class": threshold_search if threshold_search else [
            {"label": label, "threshold": selected_thresholds[label]} for label in LABELS
        ],
        "validation_macro_f1_at_0_5": ref_val_metrics["macro"]["f1"],
        "validation_macro_f1_final": val_metrics["macro"]["f1"],
        "validation_macro_f1_gain": val_metrics["macro"]["f1"] - ref_val_metrics["macro"]["f1"],
    }
    (out_dir / "threshold_analysis.json").write_text(
        json.dumps(threshold_analysis, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 错误案例
    data_root = None
    if not args.skip_error_cases:
        data_root = resolve_data_root(args.data_root)
        if data_root is None:
            print("[warn] 未找到 PTB-XL 原始数据目录，错误案例仅生成概率图（无 12 导联波形）")
        generate_error_cases(test_pred, test_truth, selected_thresholds, data_root,
                             out_dir / "error_cases")

    # 汇总 JSON
    summary = {
        "final_model": args.experiment,
        "selection_criterion": "highest validation macro-AUROC",
        "labels": LABELS,
        "threshold_strategy": args.threshold_strategy,
        "threshold_method": (
            "per-class F1 maximized on validation fold 9 via precision_recall_curve; "
            "thresholds fixed and applied unchanged to test fold 10"
            if args.threshold_strategy == "val-f1"
            else f"fixed threshold {args.threshold} (default 0.5)"
        ),
        "thresholds": selected_thresholds,
        "default_threshold": 0.5,
        "test_set": {
            "split": "test",
            "fold": 10,
            "n_records": int(len(test_truth)),
            "n_patients": int(test_truth["patient_id"].nunique()),
        },
        "metrics": {"val": val_metrics, "test": test_metrics},
        "reference_threshold_0.5": {"val": ref_val_metrics, "test": ref_test_metrics},
        "confusion_matrices": {"val": val_counts, "test": test_counts},
        "predictions": {
            "val": "outputs/final/predictions_val.csv",
            "test": "outputs/final/predictions_test.csv",
        },
        "data_sources": {
            "labels": "outputs/data/labels.csv",
            "split": "outputs/data/split.csv",
        },
        "comparison": "outputs/final/model_comparison.csv",
        "confusion_matrices_dir": "outputs/final/confusion_matrices/",
        "error_cases_dir": None if args.skip_error_cases else "outputs/final/error_cases/",
        "threshold_analysis": "outputs/final/threshold_analysis.json",
        "provenance": {
            "source_predictions": (exp_dir.relative_to(REPO_ROOT).as_posix() + "/predictions_*.csv"),
            "generated_by": "scripts/evaluate.py",
            "evaluator": "成员 C",
        },
        "notes": [
            "测试集只用于最终评估；模型选择依据验证集 macro-AUROC",
            "阈值仅在验证集上选择，固定后用于测试集；0.5 阈值指标作为对照",
            "过程实验对比表统一使用 0.5 阈值，仅用于开发期间横向比较",
        ],
    }
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )

    print(f"final model : {args.experiment}")
    print(f"thresholds  : " + ", ".join(f"{l}={selected_thresholds[l]:.4f}" for l in LABELS))
    print(
        "val  macro AUROC/AUPRC/F1: "
        f"{val_metrics['macro']['auroc']:.4f} / {val_metrics['macro']['auprc']:.4f} / "
        f"{val_metrics['macro']['f1']:.4f}"
    )
    print(
        "test macro AUROC/AUPRC/F1: "
        f"{test_metrics['macro']['auroc']:.4f} / {test_metrics['macro']['auprc']:.4f} / "
        f"{test_metrics['macro']['f1']:.4f}"
    )
    print(
        "test micro AUROC/AUPRC/F1: "
        f"{test_metrics['micro']['auroc']:.4f} / {test_metrics['micro']['auprc']:.4f} / "
        f"{test_metrics['micro']['f1']:.4f}"
    )
    print(f"written: {out_dir}")


if __name__ == "__main__":
    main()
