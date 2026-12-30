"""统一评估 exp4 在不同 "accuracy" 定义下的取值，并做验证集阈值搜索。

多标签任务的 accuracy 有多种口径，必须先固定：

1. per-label accuracy (micro)：把所有 (样本,类别) 对拉平后算正确率
2. per-label accuracy (macro)：逐类 accuracy 再平均
3. exact match ratio：5 个标签全部预测正确才算对（最严格）
4. argmax 单标签 accuracy：只取概率最高的那一类作为唯一预测，
   仅在"真实只有一个正类"的样本上评估（更接近常规单标签分类）

同时做阈值搜索：对每一类在**验证集**上寻找使 accuracy 最大的阈值，
再原样应用到测试集（测试集不参与任何决策）。

用法::

    python scripts/accuracy_eval.py
    python scripts/accuracy_eval.py --exp exp4_ecg_resnet1d_augment
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from src.pipeline.label_mapping import LABELS


def load_pred(exp: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(REPO_ROOT / "outputs" / "experiments" / exp / f"predictions_{split}.csv")
    y = df[[f"y_true_{n}" for n in LABELS]].to_numpy().astype(int)
    p = df[[f"prob_{n}" for n in LABELS]].to_numpy()
    return y, p


def per_label_acc(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    """返回 (micro, macro) per-label accuracy。"""
    correct = (pred == y)
    micro = float(correct.mean())
    macro = float(np.mean([correct[:, i].mean() for i in range(y.shape[1])]))
    return micro, macro


def exact_match(y: np.ndarray, pred: np.ndarray) -> float:
    return float((pred == y).all(axis=1).mean())


def single_label_argmax_acc(y: np.ndarray, p: np.ndarray) -> tuple[float, int]:
    """仅取概率最大的一类；只在真实恰好一个正类的样本上评估。"""
    single = y.sum(axis=1) == 1
    if single.sum() == 0:
        return float("nan"), 0
    pred_cls = p[single].argmax(axis=1)
    true_cls = y[single].argmax(axis=1)
    return float((pred_cls == true_cls).mean()), int(single.sum())


def best_threshold_for_accuracy(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    """在给定 (验证) 数据上搜索使该类 accuracy 最大的阈值。

    返回 (best_threshold, best_acc, acc_at_0.5)。
    """
    grid = np.unique(np.round(np.concatenate([np.linspace(0.02, 0.98, 97), p]), 6))
    best_t, best_acc = 0.5, -1.0
    for t in grid:
        acc = float(((p >= t).astype(int) == y).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    acc_05 = float(((p >= 0.5).astype(int) == y).mean())
    return best_t, best_acc, acc_05


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="exp4_ecg_resnet1d_augment")
    args = ap.parse_args()
    exp = args.exp

    yv, pv = load_pred(exp, "val")
    yt, pt = load_pred(exp, "test")
    print("=" * 78)
    print(f"experiment: {exp}   val={len(yv)}  test={len(yt)}")
    print("=" * 78)

    print("\n[1] accuracy under different definitions (threshold = 0.5)")
    for name, y, p in (("val", yv, pv), ("test", yt, pt)):
        pred = (p >= 0.5).astype(int)
        micro, macro = per_label_acc(y, pred)
        em = exact_match(y, pred)
        arg, n_single = single_label_argmax_acc(y, p)
        print(f"  {name}: per-label micro={micro:.4f}  macro={macro:.4f}  "
              f"exact_match={em:.4f}  argmax_single={arg:.4f} (n={n_single})")

    print("\n[2] per-class threshold search ON VALIDATION, applied to test")
    print(f"  {'label':<6}{'val_best_t':>11}{'val_acc@best':>14}{'val_acc@0.5':>13}"
          f"{'test_acc@t':>12}{'test_acc@0.5':>14}")
    thresholds, rows = {}, []
    for i, name in enumerate(LABELS):
        t, vbest, v05 = best_threshold_for_accuracy(yv[:, i], pv[:, i])
        thresholds[name] = t
        tacc = float((((pt[:, i] >= t).astype(int)) == yt[:, i]).mean())
        tacc05 = float((((pt[:, i] >= 0.5).astype(int)) == yt[:, i]).mean())
        rows.append(dict(label=name, val_best_t=round(t, 3), val_acc_best=round(vbest, 4),
                         val_acc_05=round(v05, 4), test_acc_t=round(tacc, 4),
                         test_acc_05=round(tacc05, 4)))
        print(f"  {name:<6}{t:>11.3f}{vbest:>14.4f}{v05:>13.4f}{tacc:>12.4f}{tacc05:>14.4f}")

    # 应用逐类阈值后的整体 accuracy
    predv = np.stack([(pv[:, i] >= thresholds[LABELS[i]]).astype(int) for i in range(5)], axis=1)
    predt = np.stack([(pt[:, i] >= thresholds[LABELS[i]]).astype(int) for i in range(5)], axis=1)
    v_micro, v_macro = per_label_acc(yv, predv)
    t_micro, t_macro = per_label_acc(yt, predt)
    print(f"\n  overall with per-class thresholds:")
    print(f"    val : micro={v_micro:.4f}  macro={v_macro:.4f}  exact_match={exact_match(yv, predv):.4f}")
    print(f"    test: micro={t_micro:.4f}  macro={t_macro:.4f}  exact_match={exact_match(yt, predt):.4f}")

    # 参考上界：全 0 预测能拿到多少（说明 accuracy 口径为何重要）
    allzero_micro = float((np.zeros_like(yt) == yt).mean())
    print(f"\n[3] reference: all-zero prediction gives per-label micro accuracy = {allzero_micro:.4f}")

    out = {
        "experiment": exp,
        "thresholds": thresholds,
        "per_class": rows,
        "with_per_class_thresholds": {
            "val_micro": round(v_micro, 4), "val_macro": round(v_macro, 4),
            "test_micro": round(t_micro, 4), "test_macro": round(t_macro, 4),
        },
        "all_zero_reference": round(allzero_micro, 4),
    }
    (REPO_ROOT / "outputs" / "experiments" / "accuracy_eval.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nwritten: {REPO_ROOT / 'outputs' / 'experiments' / 'accuracy_eval.json'}")


if __name__ == "__main__":
    main()
