"""生成对比图表（成员 B）：验证曲线、每类 AUROC、过拟合诊断。

用法::

    python scripts/make_figures.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.pipeline.label_mapping import LABELS

FIG_DIR = REPO_ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

STYLE = {
    "exp1_cnn1d_baseline": ("CNN1D baseline", "#8c8c8c", "-"),
    "exp2_ecg_resnet1d": ("ECGResNet1D (main)", "#d62728", "-"),
    "exp3_ecg_resnet1d_posweight": ("ECGResNet1D + pos_weight", "#ff7f0e", "--"),
    "exp4_ecg_resnet1d_augment": ("ECGResNet1D + augmentation", "#1f77b4", "-"),
    "exp5_ecg_resnet1d_regularized": ("ECGResNet1D + regularization", "#2ca02c", "-"),
    "exp6_ecg_resnet1d_moe": ("ECGResNet1D + MoE", "#9467bd", "-"),
    "exp6d_ecg_resnet1d_dense_ffn": ("ECGResNet1D + dense FFN", "#17becf", "--"),
    "exp13_ecg_resnet1d_wide": ("ECGResNet1D wide (final)", "#000000", "-"),
}


def fig_validation_curves() -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    for exp, (label, color, ls) in STYLE.items():
        path = REPO_ROOT / "outputs" / "experiments" / exp / "history.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        ax.plot(df["epoch"], df["val_macro_auroc"], label=label, color=color,
                linestyle=ls, linewidth=1.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation macro-AUROC")
    ax.set_title("Validation macro-AUROC across experiments")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = FIG_DIR / "comparison_val_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_per_class_auroc() -> Path:
    df = pd.read_csv(REPO_ROOT / "outputs" / "experiments" / "comparison_per_class.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    exps = [e for e in STYLE if e in set(df["experiment"])]
    width = 0.8 / max(len(exps), 1)
    xs = range(len(LABELS))
    for i, exp in enumerate(exps):
        sub = df[df["experiment"] == exp].set_index("label").loc[list(LABELS)]
        label, color, _ = STYLE[exp]
        offsets = [x + i * width - 0.4 + width / 2 for x in xs]
        ax.bar(offsets, sub["auroc"].values, width=width, label=label, color=color)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(list(LABELS))
    ax.set_ylim(0.85, 0.97)
    ax.set_ylabel("test AUROC")
    ax.set_title("Per-class test AUROC by experiment")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    out = FIG_DIR / "comparison_per_class_auroc.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_overfitting() -> Path:
    """exp2 vs exp4：证明"增强抑制过拟合"这一诊断。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, exp, title in (
        (axes[0], "exp2_ecg_resnet1d", "exp2: no augmentation (overfits)"),
        (axes[1], "exp4_ecg_resnet1d_augment", "exp4: with augmentation"),
    ):
        path = REPO_ROOT / "outputs" / "experiments" / exp / "history.csv"
        df = pd.read_csv(path)
        ax.plot(df["epoch"], df["train_loss"], label="train", color="#1f77b4")
        ax.plot(df["epoch"], df["val_loss"], label="val", color="#d62728")
        ax.set_xlabel("epoch")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
        gap = float(df["val_loss"].iloc[-1] - df["train_loss"].iloc[-1])
        ax.text(0.97, 0.95, f"final gap = {gap:.3f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    axes[0].set_ylabel("BCE loss")
    fig.suptitle("Overfitting diagnosis: train vs validation loss")
    fig.tight_layout()
    out = FIG_DIR / "overfitting_diagnosis.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    for fn in (fig_validation_curves, fig_per_class_auroc, fig_overfitting):
        p = fn()
        print(f"written: {p}  ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
