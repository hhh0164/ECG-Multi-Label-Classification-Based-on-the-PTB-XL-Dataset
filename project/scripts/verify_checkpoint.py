"""验证 checkpoint 可独立复现预测（成员 B 的自检）。

从 ``checkpoints/*.pt`` 恢复模型与归一化统计量，重新预测测试集，
与已导出的 ``predictions_test.csv`` 逐元素比对，确认交付物自洽、可复现。

用法::

    python scripts/verify_checkpoint.py --config configs/exp4_ecg_resnet1d_augment.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from data_pipeline.dataset import PTBXLDataset
from data_pipeline.label_mapping import LABELS
from models.models import build_model
from utils import compute_multilabel_metrics, sigmoid_np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ckpt_path = Path(cfg["output"]["checkpoint"])
    print(f"checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    stats = ckpt["norm_stats"]
    assert list(ckpt["labels"]) == list(LABELS), "label order in checkpoint differs from code!"

    model = build_model(cfg["model"]["name"], num_classes=len(LABELS), **{
        k: v for k, v in cfg["model"].items() if k not in ("name", "num_classes")
    })
    state = ckpt["ema"] if ckpt.get("ema") is not None else ckpt["model"]
    model.load_state_dict(state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    print(f"weights: {'EMA' if ckpt.get('ema') is not None else 'raw'} | epoch={ckpt['epoch']}")

    ds = PTBXLDataset(
        db_dir=cfg["data"]["db_dir"],
        split_csv=cfg["data"]["split_csv"],
        split=args.split,
        norm_stats=stats,
        augment=None,
        cache_in_memory=cfg["data"].get("cache_in_memory", True),
    )
    dl = DataLoader(ds, batch_size=cfg["data"]["batch_size"], shuffle=False, num_workers=0)

    ids, ys, ps = [], [], []
    with torch.no_grad():
        for x, y, ecg_id in dl:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
                logits = model(x.to(device))
            ps.append(sigmoid_np(logits.float().cpu().numpy()))
            ys.append(y.numpy())
            ids.append(np.asarray(ecg_id))
    ids, y_true, y_prob = np.concatenate(ids), np.concatenate(ys), np.concatenate(ps)

    metrics = compute_multilabel_metrics(y_true, y_prob, labels=LABELS)
    print(f"\n[recomputed] split={args.split} n={len(ids)}")
    print(f"  macro AUROC = {metrics['macro']['auroc']:.6f}")
    print(f"  macro AUPRC = {metrics['macro']['auprc']:.6f}")

    ref_path = Path(cfg["output"]["dir"]) / f"predictions_{args.split}.csv"
    if not ref_path.exists():
        print(f"[skip] reference not found: {ref_path}")
        return
    ref = pd.read_csv(ref_path).set_index("ecg_id").loc[ids]
    ref_prob = ref[[f"prob_{n}" for n in LABELS]].to_numpy()
    max_diff = float(np.abs(ref_prob - y_prob).max())
    print(f"\n[vs saved CSV] {ref_path}")
    print(f"  max |prob diff| = {max_diff:.2e}  ->  {'MATCH' if max_diff < 1e-4 else 'MISMATCH'}")
    assert max_diff < 1e-4, "recomputed probabilities differ from the saved predictions CSV!"
    print("\ncheckpoint reproduces saved predictions. OK")


if __name__ == "__main__":
    main()
