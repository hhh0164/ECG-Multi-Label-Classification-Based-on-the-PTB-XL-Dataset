"""报告用图：标签分布与共现热力图（成员 A）。图中文字使用英文，避免字体缺失。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .label_mapping import LABELS
from .stats import ensure_split


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_label_distribution(labels: pd.DataFrame, out_path: str | Path) -> None:
    """各诊断超类阳性记录数与比例。"""
    plt = _pyplot()
    labels = ensure_split(labels)

    counts = [int(labels[f"y_{label}"].sum()) for label in LABELS]
    ratios = [count / len(labels) for count in counts]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(list(LABELS), counts, color="#4C78A8", width=0.62)
    ax.set_ylabel("Number of positive records")
    ax.set_title("PTB-XL diagnostic superclass distribution")
    ax.set_ylim(0, max(counts) * 1.2)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    for bar, ratio in zip(bars, ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(bar.get_height()):,}\n({ratio:.1%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_cooccurrence(matrix: pd.DataFrame, out_path: str | Path) -> None:
    """5x5 共现矩阵热力图（含对角线，即各类自身阳性数）。"""
    plt = _pyplot()
    values = matrix.to_numpy()

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(values, cmap="Blues")
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(list(LABELS))
    ax.set_yticklabels(list(LABELS))
    ax.set_xlabel("Label")
    ax.set_ylabel("Label")
    ax.set_title("Label co-occurrence (number of records)")

    threshold = values.max() * 0.6
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            ax.text(
                column,
                row,
                f"{int(values[row, column]):,}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if values[row, column] > threshold else "#1f1f1f",
            )

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
