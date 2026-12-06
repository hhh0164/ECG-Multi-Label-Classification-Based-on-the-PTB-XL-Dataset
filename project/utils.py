"""训练工具：可复现性、EMA、多标签指标、日志与曲线绘制（成员 B）。"""

from __future__ import annotations

import copy
import csv
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

LABELS: Tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")


# ----------------------------------------------------------------------------
# 可复现性
# ----------------------------------------------------------------------------
def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """固定所有相关随机源。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    """DataLoader worker 的种子（保证增强可复现）。"""
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


# ----------------------------------------------------------------------------
# 指数滑动平均
# ----------------------------------------------------------------------------
class ModelEMA:
    """参数 EMA。通常在验证集 AUROC 上带来稳定的小幅提升。"""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        ema_params = dict(self.ema.named_parameters())
        for name, param in model.named_parameters():
            if name in ema_params:
                ema_params[name].mul_(d).add_(param.detach(), alpha=1.0 - d)
        ema_buffers = dict(self.ema.named_buffers())
        for name, buf in model.named_buffers():
            # BN 的 running stats 直接复制更稳（EMA 会滞后于当前分布）
            if name in ema_buffers:
                ema_buffers[name].copy_(buf)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.ema.state_dict()


# ----------------------------------------------------------------------------
# 多标签指标
# ----------------------------------------------------------------------------
def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    labels: Sequence[str] = LABELS,
) -> Dict[str, object]:
    """计算每类 AUROC / AUPRC / Precision / Recall / F1，以及 macro/micro 汇总。

    Parameters
    ----------
    y_true : (N, C) 0/1
    y_prob : (N, C) 概率
    """
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n_classes = y_true.shape[1]

    per_class: Dict[str, Dict[str, float]] = {}
    aurocs, auprcs, supports = [], [], []

    for i, name in enumerate(labels):
        yt, yp = y_true[:, i], y_prob[:, i]
        support = int(yt.sum())
        supports.append(support)

        # 单类全正或全负时 AUROC/AUPRC 无定义，记 nan
        if 0 < support < len(yt):
            auroc = float(roc_auc_score(yt, yp))
            auprc = float(average_precision_score(yt, yp))
        else:
            auroc, auprc = float("nan"), float("nan")
        aurocs.append(auroc)
        auprcs.append(auprc)

        pred = (yp >= threshold).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            yt, pred, average="binary", zero_division=0
        )
        per_class[name] = {
            "auroc": auroc,
            "auprc": auprc,
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "support": support,
        }

    # macro / micro
    pred_all = (y_prob >= threshold).astype(int)
    p_mi, r_mi, f1_mi, _ = precision_recall_fscore_support(
        y_true, pred_all, average="micro", zero_division=0
    )
    p_ma, r_ma, f1_ma, _ = precision_recall_fscore_support(
        y_true, pred_all, average="macro", zero_division=0
    )

    # micro AUROC / AUPRC：把标签矩阵摊平后计算（多标签常用做法）
    try:
        micro_auroc = float(roc_auc_score(y_true.ravel(), y_prob.ravel()))
        micro_auprc = float(average_precision_score(y_true.ravel(), y_prob.ravel()))
    except ValueError:
        micro_auroc, micro_auprc = float("nan"), float("nan")

    macro_auroc = float(np.nanmean(aurocs)) if np.any(~np.isnan(aurocs)) else float("nan")
    macro_auprc = float(np.nanmean(auprcs)) if np.any(~np.isnan(auprcs)) else float("nan")

    return {
        "per_class": per_class,
        "macro": {
            "auroc": macro_auroc,
            "auprc": macro_auprc,
            "precision": float(p_ma),
            "recall": float(r_ma),
            "f1": float(f1_ma),
            "support": int(np.sum(supports)),
        },
        "micro": {
            "auroc": micro_auroc,
            "auprc": micro_auprc,
            "precision": float(p_mi),
            "recall": float(r_mi),
            "f1": float(f1_mi),
            "support": int(np.sum(supports)),
        },
        "threshold": float(threshold),
        "n_samples": int(len(y_true)),
    }


def metrics_to_rows(metrics: Dict[str, object], labels: Sequence[str] = LABELS) -> List[Dict]:
    """把指标字典摊平成便于写 CSV 的行列表。"""
    rows: List[Dict] = []
    for name in labels:
        m = metrics["per_class"][name]
        rows.append({"label": name, **{k: m[k] for k in ("auroc", "auprc", "precision", "recall", "f1", "support")}})
    for agg in ("macro", "micro"):
        m = metrics[agg]
        rows.append({"label": agg, **{k: m[k] for k in ("auroc", "auprc", "precision", "recall", "f1", "support")}})
    return rows


# ----------------------------------------------------------------------------
# 日志
# ----------------------------------------------------------------------------
class CSVLogger:
    """把每个 epoch 的记录追加写入 CSV，同时打印到控制台。"""

    def __init__(self, path: str | Path, fieldnames: Sequence[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writeheader()

    def log(self, row: Dict) -> None:
        cleaned = {k: ("" if v is None else v) for k, v in row.items()}
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(
                {k: cleaned.get(k, "") for k in self.fieldnames}
            )
        parts = [f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()]
        print("  ".join(parts), flush=True)


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def read_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# 曲线
# ----------------------------------------------------------------------------
def plot_training_curves(history_csv: str | Path, out_png: str | Path, title: str = "") -> Optional[Path]:
    """从 history CSV 画 loss 与指标曲线（左 loss，右指标）。"""
    # matplotlib 默认往用户目录写字体缓存，沙箱下会被拒绝；改到工作区内
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(history_csv)
    if df.empty:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    for col, label in (("train_loss", "train"), ("val_loss", "val")):
        if col in df:
            ax.plot(df["epoch"], df[col], marker="o", ms=3, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("BCE loss")
    ax.set_title("Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    cols = [(c, c.replace("val_", "").replace("_", " ")) for c in df.columns if c.startswith("val_") and c != "val_loss"]
    for col, label in cols:
        ax.plot(df["epoch"], df[col], marker="o", ms=3, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("score")
    ax.set_title("Validation metrics")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png
