"""多模型集成（第 2 轮迭代）。

所有选择都只在**验证集**上做，测试集只用于最终报告：

- equal_avg      ：所有实验的概率等权平均
- topk_avg       ：按验证集 macro-AUROC 选前 k 个再平均
- per_class_best ：每一类单独选验证集 accuracy 最高的模型
- weighted       ：按验证集 macro-AUROC 加权平均

阈值同样在验证集上按类搜索，再原样用于测试集。

用法::

    python scripts/ensemble.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from src.pipeline.label_mapping import LABELS
EXPS = [
    "exp1_cnn1d_baseline",
    "exp2_ecg_resnet1d",
    "exp3_ecg_resnet1d_posweight",
    "exp4_ecg_resnet1d_augment",
    "exp5_ecg_resnet1d_regularized",
    "exp6_ecg_resnet1d_moe",
    "exp6d_ecg_resnet1d_dense_ffn",
    "exp7_ecg_resnet1d_moe_sample",
    "exp7d_ecg_resnet1d_dense_head",
    "exp8_ecg_resnet1d_posweight_smooth",
    "exp9_ecg_resnet1d_seed43",
    "exp10_ecg_resnet1d_seed44",
    "exp11_ecg_resnet1d_500hz",
    "exp4_tta",
    "exp12_ecg_resnet1d_mixup",
    "exp13_ecg_resnet1d_wide",
    "exp13_tta",
]

# 同架构多种子组（第 4 轮重点）
SEED_GROUP = [
    "exp4_ecg_resnet1d_augment",
    "exp9_ecg_resnet1d_seed43",
    "exp10_ecg_resnet1d_seed44",
]


def load(exp: str, split: str):
    df = pd.read_csv(REPO_ROOT / "outputs" / "experiments" / exp / f"predictions_{split}.csv").sort_values("ecg_id")
    return (df["ecg_id"].to_numpy(),
            df[[f"y_true_{n}" for n in LABELS]].to_numpy().astype(int),
            df[[f"prob_{n}" for n in LABELS]].to_numpy())


def per_label_acc(y, pred):
    c = (pred == y)
    return float(c.mean()), float(np.mean([c[:, i].mean() for i in range(y.shape[1])]))


def best_thresholds(y, p):
    """逐类在验证集上最大化 accuracy。"""
    ts = []
    for i in range(len(LABELS)):
        grid = np.unique(np.round(np.concatenate([np.linspace(0.05, 0.95, 91), p[:, i]]), 6))
        best_t, best_acc = 0.5, -1.0
        for t in grid:
            acc = float(((p[:, i] >= t).astype(int) == y[:, i]).mean())
            if acc > best_acc:
                best_t, best_acc = float(t), acc
        ts.append(best_t)
    return np.array(ts)


def apply_thresholds(p, ts):
    return np.stack([(p[:, i] >= ts[i]).astype(int) for i in range(len(LABELS))], axis=1)


def main() -> None:
    # 对齐 ecg_id
    ids_ref, yv_ref, _ = load(EXPS[0], "val")
    ids_test, yt_ref, _ = load(EXPS[0], "test")

    pv_all, pt_all, val_auroc = [], [], {}
    from sklearn.metrics import roc_auc_score

    for e in EXPS:
        iv, yv, pv = load(e, "val")
        it, yt, pt = load(e, "test")
        assert np.array_equal(iv, ids_ref) and np.array_equal(it, ids_test), f"{e} id mismatch"
        pv_all.append(pv)
        pt_all.append(pt)
        val_auroc[e] = float(np.mean([roc_auc_score(yv[:, i], pv[:, i]) for i in range(5)]))

    order = sorted(EXPS, key=lambda e: -val_auroc[e])
    print("validation macro-AUROC per model:")
    for e in order:
        print(f"  {e:<38} {val_auroc[e]:.4f}")

    Pv = np.stack(pv_all)   # (M, N, C)
    Pt = np.stack(pt_all)
    init = {e: i for i, e in enumerate(EXPS)}

    results = {}

    def evaluate(name: str, pv: np.ndarray, pt: np.ndarray, note: str = ""):
        ts = best_thresholds(yv_ref, pv)
        vpred = apply_thresholds(pv, ts)
        tpred = apply_thresholds(pt, ts)
        v_micro, _ = per_label_acc(yv_ref, vpred)
        t_micro, _ = per_label_acc(yt_ref, tpred)
        results[name] = {
            "val_micro_acc": round(v_micro, 4),
            "test_micro_acc": round(t_micro, 4),
            "thresholds": {LABELS[i]: round(float(ts[i]), 3) for i in range(5)},
            "note": note,
        }
        print(f"  {name:<22} val={v_micro:.4f}  test={t_micro:.4f}  {note}")
        return t_micro

    print("\nensembles:")
    # 1) 等权平均全部
    evaluate("equal_all", Pv.mean(0), Pt.mean(0), f"all {len(EXPS)} models")

    # 2) top-k by val AUROC
    for k in (3, 5, 7):
        idx = [init[e] for e in order[:k]]
        evaluate(f"top{k}_avg", Pv[idx].mean(0), Pt[idx].mean(0), " ".join(order[:k]))

    # 3) AUROC 加权
    w = np.array([val_auroc[e] for e in EXPS])
    w = w / w.sum()
    evaluate("auroc_weighted", np.tensordot(w, Pv, axes=1), np.tensordot(w, Pt, axes=1))

    # 4) 每类选验证集 accuracy 最高的模型
    pc_prob_v = np.zeros_like(Pv[0]); pc_prob_t = np.zeros_like(Pt[0])
    chosen = {}
    for i, lab in enumerate(LABELS):
        best_e, best_a = None, -1.0
        for j, e in enumerate(EXPS):
            acc = float(((Pv[j][:, i] >= 0.5).astype(int) == yv_ref[:, i]).mean())
            if acc > best_a:
                best_a, best_e = acc, e
        chosen[lab] = {"model": best_e, "val_acc": round(best_a, 4)}
        pc_prob_v[:, i] = Pv[init[best_e]][:, i]
        pc_prob_t[:, i] = Pt[init[best_e]][:, i]
    evaluate("per_class_best", pc_prob_v, pc_prob_t, str({k: v['model'] for k, v in chosen.items()}))

    # 5) 同架构多种子集成（第 4 轮核心改动）
    idx_seed = [init[e] for e in SEED_GROUP]
    evaluate("seed3_avg", Pv[idx_seed].mean(0), Pt[idx_seed].mean(0),
             "exp4+seed43+seed44 (same arch)")
    # 多种子 + 最佳异构模型
    extra = ["exp5_ecg_resnet1d_regularized", "exp6_ecg_resnet1d_moe"]
    idx_mix = idx_seed + [init[e] for e in extra]
    evaluate("seed3_plus_best2", Pv[idx_mix].mean(0), Pt[idx_mix].mean(0),
             "seed3 + exp5 + exp6")

    best_name = max(results, key=lambda k: results[k]["val_micro_acc"])
    print(f"\nselected by validation: {best_name} "
          f"(val={results[best_name]['val_micro_acc']:.4f}, test={results[best_name]['test_micro_acc']:.4f})")

    out = {"per_model_val_auroc": {k: round(v, 4) for k, v in val_auroc.items()},
           "ensembles": results, "selected": best_name,
           "per_class_choice": chosen}
    (REPO_ROOT / "outputs" / "experiments" / "ensemble_result.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"written: {REPO_ROOT / 'outputs' / 'experiments' / 'ensemble_result.json'}")


if __name__ == "__main__":
    main()
