"""第 7 轮：在验证集上贪心选择集成子集。

固定 top-k 是拍脑袋的规则；本脚本改为**前向贪心**：从空集开始，
每步加入"使验证集 accuracy 提升最多"的模型，直到不再提升。

所有选择（成员、每类阈值）都只用验证集；测试集仅在最后评估一次。

用法::

    python scripts/greedy_ensemble.py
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
    "exp1_cnn1d_baseline", "exp2_ecg_resnet1d", "exp3_ecg_resnet1d_posweight",
    "exp4_ecg_resnet1d_augment", "exp4_tta", "exp5_ecg_resnet1d_regularized",
    "exp6_ecg_resnet1d_moe", "exp6d_ecg_resnet1d_dense_ffn",
    "exp7_ecg_resnet1d_moe_sample", "exp7d_ecg_resnet1d_dense_head",
    "exp8_ecg_resnet1d_posweight_smooth", "exp9_ecg_resnet1d_seed43",
    "exp10_ecg_resnet1d_seed44", "exp11_ecg_resnet1d_500hz",
    "exp12_ecg_resnet1d_mixup",
    "exp13_ecg_resnet1d_wide",
    "exp13_tta",
]


def load(exp, split):
    df = pd.read_csv(REPO_ROOT / "outputs" / "experiments" / exp / f"predictions_{split}.csv").sort_values("ecg_id")
    return (df["ecg_id"].to_numpy(),
            df[[f"y_true_{n}" for n in LABELS]].to_numpy().astype(int),
            df[[f"prob_{n}" for n in LABELS]].to_numpy())


def best_thresholds(y, p):
    ts = []
    for i in range(len(LABELS)):
        grid = np.unique(np.round(np.concatenate([np.linspace(0.05, 0.95, 181), p[:, i]]), 6))
        bt, ba = 0.5, -1.0
        for t in grid:
            a = float(((p[:, i] >= t).astype(int) == y[:, i]).mean())
            if a > ba:
                bt, ba = float(t), a
        ts.append(bt)
    return np.array(ts)


def acc_opt(y, p):
    ts = best_thresholds(y, p)
    pred = np.stack([(p[:, i] >= ts[i]).astype(int) for i in range(len(LABELS))], axis=1)
    return float((pred == y).mean()), ts


def main() -> None:
    ids_v, yv, _ = load(EXPS[0], "val")
    ids_t, yt, _ = load(EXPS[0], "test")
    Pv, Pt = {}, {}
    for e in EXPS:
        iv, _, pv = load(e, "val")
        it, _, pt = load(e, "test")
        assert np.array_equal(iv, ids_v) and np.array_equal(it, ids_t), e
        Pv[e], Pt[e] = pv, pt

    print("greedy forward selection (criterion: validation accuracy with per-class thresholds)")
    selected, best = [], -1.0
    history = []
    while True:
        cand, cand_acc = None, best
        for e in EXPS:
            if e in selected:
                continue
            pv = np.mean([Pv[s] for s in selected + [e]], axis=0)
            a, _ = acc_opt(yv, pv)
            if a > cand_acc + 1e-9:
                cand, cand_acc = e, a
        if cand is None:
            break
        selected.append(cand)
        best = cand_acc
        history.append({"step": len(selected), "added": cand, "val_acc": round(best, 4)})
        print(f"  + {cand:<38} val_acc={best:.4f}")

    pv = np.mean([Pv[s] for s in selected], axis=0)
    pt = np.mean([Pt[s] for s in selected], axis=0)
    v_acc, ts = acc_opt(yv, pv)
    tpred = np.stack([(pt[:, i] >= ts[i]).astype(int) for i in range(len(LABELS))], axis=1)
    t_acc = float((tpred == yt).mean())
    print(f"\nselected {len(selected)} models: {selected}")
    print(f"  validation accuracy = {v_acc:.4f}")
    print(f"  TEST accuracy       = {t_acc:.4f}")
    print(f"  thresholds          = {dict(zip(LABELS, np.round(ts, 3).tolist()))}")

    out = {"selected": selected, "history": history, "val_acc": round(v_acc, 4),
           "test_acc": round(t_acc, 4),
           "thresholds": {LABELS[i]: round(float(ts[i]), 3) for i in range(5)}}
    (REPO_ROOT / "outputs" / "experiments" / "greedy_ensemble_result.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"written: {REPO_ROOT / 'outputs' / 'experiments' / 'greedy_ensemble_result.json'}")


if __name__ == "__main__":
    main()
