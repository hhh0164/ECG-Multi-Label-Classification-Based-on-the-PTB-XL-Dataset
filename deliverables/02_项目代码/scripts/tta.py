"""测试时增强（TTA，第 6 轮迭代）。

思路：模型对同一 ECG 的轻微扰动（时间平移、幅值缩放）应给出相近预测。
在推理时生成 K 个扰动版本、对概率取平均，等价于对该扰动族的边缘化，
通常能稳定提升 AUROC 与 accuracy，且**不需要重训**。

严格性：选哪几种增强、要不要加权，全部在**验证集**上决定；
测试集只做一次最终评估。

用法::

    python scripts/tta.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.pipeline.dataset import PTBXLDataset
from src.pipeline.label_mapping import LABELS
from src.models.models import build_model
from src.utils import sigmoid_np


def build(exp: str):
    """从实验名反查配置并加载 EMA 权重。"""
    import glob
    cand = [str(p) for p in (REPO_ROOT / "configs").glob(f"{exp}.yaml")]
    if not cand:
        # 配置名与实验名不完全一致时，按 experiment 字段匹配
        for f in (REPO_ROOT / "configs").glob("*.yaml"):
            d = yaml.safe_load(open(f, encoding="utf-8"))
            if d.get("experiment") == exp:
                cand = [f]
                break
    cfg = yaml.safe_load(open(cand[0], encoding="utf-8"))
    ckpt = Path(cfg["output"]["checkpoint"])
    ckpt = ckpt if ckpt.is_absolute() else REPO_ROOT / ckpt
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    kw = {k: v for k, v in cfg["model"].items() if k not in ("name", "num_classes")}
    model = build_model(cfg["model"]["name"], num_classes=5, **kw)
    model.load_state_dict(ck["ema"] if ck.get("ema") is not None else ck["model"])
    return cfg, ck, model.cuda().eval()


def variants(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """在归一化后的张量上做确定性扰动（不含随机噪声，保证可复现）。"""
    out = {"identity": x}
    for shift in (25, 50, -50):
        out[f"shift{shift:+d}"] = torch.roll(x, shifts=shift, dims=-1)
    out["amp1.05"] = x * 1.05
    out["amp0.95"] = x * 0.95
    return out


@torch.no_grad()
def predict(cfg, ck, model, split: str, which: list[str] | None = None):
    ds = PTBXLDataset(
        cfg["data"]["db_dir"], cfg["data"]["split_csv"], split=split,
        norm_stats=ck["norm_stats"], augment=None,
        cache_in_memory=cfg["data"].get("cache_in_memory", True),
        filename_col=cfg["data"].get("filename_col", "filename_lr"),
    )
    dl = DataLoader(ds, batch_size=cfg["data"]["batch_size"], shuffle=False, num_workers=0)
    acc: dict[str, list] = {}
    ys = []
    for x, y, _ in dl:
        x = x.cuda()
        for name, xv in variants(x).items():
            if which is not None and name not in which:
                continue
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(xv)
            acc.setdefault(name, []).append(sigmoid_np(logits.float().cpu().numpy()))
        ys.append(y.numpy())
    return {k: np.concatenate(v) for k, v in acc.items()}, np.concatenate(ys)


def acc_at(y, p, t=0.5):
    pred = (p >= t).astype(int)
    return float((pred == y).mean())


def best_thresholds(y, p):
    ts = []
    for i in range(y.shape[1]):
        grid = np.unique(np.round(np.concatenate([np.linspace(0.05, 0.95, 91), p[:, i]]), 6))
        bt, ba = 0.5, -1.0
        for t in grid:
            a = float(((p[:, i] >= t).astype(int) == y[:, i]).mean())
            if a > ba:
                bt, ba = float(t), a
        ts.append(bt)
    return np.array(ts)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="exp4_ecg_resnet1d_augment")
    ap.add_argument("--out", default="exp4_tta", help="virtual-experiment output dir name")
    args = ap.parse_args()
    exp = args.exp
    cfg, ck, model = build(exp)
    print(f"model: {exp}")

    pv, yv = predict(cfg, ck, model, "val")
    pt, yt = predict(cfg, ck, model, "test")
    names = list(pv.keys())

    print("\n[1] per-variant validation accuracy (threshold 0.5)")
    for n in names:
        print(f"  {n:<12} val={acc_at(yv, pv[n]):.4f}")

    # 选增强组合：在验证集上尝试不同子集
    combos = {
        "identity_only": ["identity"],
        "id+shift50": ["identity", "shift+50"],
        "id+shift+-50": ["identity", "shift+50", "shift-50"],
        "id+shift+amp": ["identity", "shift+50", "shift-50", "amp1.05", "amp0.95"],
        "all6": names,
        "id+shift25+50-50": ["identity", "shift+25", "shift+50", "shift-50"],
    }
    print("\n[2] TTA combinations (selection on VALIDATION)")
    best = (None, -1.0)
    rows = []
    for cname, subset in combos.items():
        pv_avg = np.mean([pv[n] for n in subset], axis=0)
        pt_avg = np.mean([pt[n] for n in subset], axis=0)
        v05 = acc_at(yv, pv_avg)
        ts = best_thresholds(yv, pv_avg)
        vpred = np.stack([(pv_avg[:, i] >= ts[i]).astype(int) for i in range(5)], 1)
        tpred = np.stack([(pt_avg[:, i] >= ts[i]).astype(int) for i in range(5)], 1)
        v_opt = float((vpred == yv).mean())
        t_opt = float((tpred == yt).mean())
        rows.append({"combo": cname, "val@0.5": round(v05, 4),
                     "val_opt": round(v_opt, 4), "test_opt": round(t_opt, 4)})
        print(f"  {cname:<18} val@0.5={v05:.4f}  val_opt={v_opt:.4f}  test_opt={t_opt:.4f}")
        if v_opt > best[1]:
            best = (cname, v_opt)

    print(f"\nselected by validation: {best[0]} (val_opt={best[1]:.4f})")
    sel = [r for r in rows if r["combo"] == best[0]][0]
    print(f"  -> test accuracy = {sel['test_opt']:.4f}   (baseline exp4 test = 0.8850)")

    # 把 TTA 概率落盘成一个「虚拟模型」，供后续集成复用
    import pandas as pd

    subset = combos[best[0]]
    out_dir = REPO_ROOT / "outputs" / "experiments" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, p_dict in (("val", pv), ("test", pt)):
        p_avg = np.mean([p_dict[n] for n in subset], axis=0)
        src = pd.read_csv(REPO_ROOT / "outputs" / "experiments" / exp / f"predictions_{split}.csv")
        for i, lab in enumerate(LABELS):
            src[f"prob_{lab}"] = np.round(p_avg[:, i], 6)
            src[f"pred_{lab}"] = (p_avg[:, i] >= 0.5).astype(int)
        src.to_csv(out_dir / f"predictions_{split}.csv", index=False)
    print(f"  saved TTA predictions -> {out_dir}/predictions_{{val,test}}.csv")

    out = {"experiment": exp, "per_variant_val_acc": {n: round(acc_at(yv, pv[n]), 4) for n in names},
           "combos": rows, "selected": best[0], "selected_test_acc": sel["test_opt"]}
    (REPO_ROOT / "outputs" / "experiments" / "tta_result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written: {REPO_ROOT / 'outputs' / 'experiments' / 'tta_result.json'}")


if __name__ == "__main__":
    main()
