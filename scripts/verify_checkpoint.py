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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.pipeline.dataset import PTBXLDataset
from src.pipeline.label_mapping import LABELS
from src.models.models import build_model
from src.utils import (
    compute_multilabel_metrics,
    metrics_to_rows,
    sigmoid_np,
    write_json,
)


def export_predictions(
    ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    meta: pd.DataFrame,
    out_path: Path,
    threshold: float = 0.5,
) -> None:
    """按项目统一格式保存模型推理结果。"""
    meta = meta.set_index("ecg_id").loc[ids].reset_index()
    out = pd.DataFrame({"ecg_id": ids, "patient_id": meta["patient_id"].to_numpy()})
    out["fold"] = meta["strat_fold"].to_numpy()
    for i, name in enumerate(LABELS):
        out[f"y_true_{name}"] = y_true[:, i].astype(int)
    for i, name in enumerate(LABELS):
        out[f"prob_{name}"] = np.round(y_prob[:, i], 6)
    for i, name in enumerate(LABELS):
        out[f"pred_{name}"] = (y_prob[:, i] >= threshold).astype(int)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--save-dir", default=None,
                    help="将本次模型推理的 predictions_<split>.csv 保存到该目录")
    ap.add_argument("--tolerance", type=float, default=2e-3,
                    help="与已保存预测的最大概率差容差（CPU fp32 与 GPU AMP 存在数值差异）")
    ap.add_argument("--checkpoint", default=None,
                    help="覆盖配置中的 checkpoint 路径（例如干净重训的 *_clean.pt）")
    ap.add_argument("--skip-compare", action="store_true",
                    help="只做推理/指标计算，不与已有 predictions CSV 比对（干净重训首次测试用）")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_file() and not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else Path(cfg["output"]["checkpoint"])
    if not ckpt_path.is_absolute():
        ckpt_path = REPO_ROOT / ckpt_path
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
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                logits = model(x.to(device))
            ps.append(sigmoid_np(logits.float().cpu().numpy()))
            ys.append(y.numpy())
            ids.append(np.asarray(ecg_id))
    ids, y_true, y_prob = np.concatenate(ids), np.concatenate(ys), np.concatenate(ps)

    metrics = compute_multilabel_metrics(y_true, y_prob, labels=LABELS)
    print(f"\n[recomputed] split={args.split} n={len(ids)} device={device.type}")
    print(f"{'label':<8}{'AUROC':>9}{'AUPRC':>9}{'Precision':>11}{'Recall':>9}{'F1':>9}{'Support':>9}")
    for name in LABELS:
        m = metrics["per_class"][name]
        print(
            f"{name:<8}{m['auroc']:>9.4f}{m['auprc']:>9.4f}{m['precision']:>11.4f}"
            f"{m['recall']:>9.4f}{m['f1']:>9.4f}{int(m['support']):>9d}"
        )
    for agg in ("macro", "micro"):
        m = metrics[agg]
        print(
            f"{agg:<8}{m['auroc']:>9.4f}{m['auprc']:>9.4f}{m['precision']:>11.4f}"
            f"{m['recall']:>9.4f}{m['f1']:>9.4f}{int(m['support']):>9d}"
        )

    if args.save_dir:
        save_dir = Path(args.save_dir)
        if not save_dir.is_absolute():
            save_dir = REPO_ROOT / save_dir
        out_path = save_dir / f"predictions_{args.split}.csv"
        export_predictions(ids, y_true, y_prob, ds.meta_frame(), out_path)
        metrics_csv = save_dir / f"metrics_{args.split}.csv"
        pd.DataFrame(metrics_to_rows(metrics, labels=LABELS)).to_csv(metrics_csv, index=False)
        metrics_json = save_dir / f"metrics_{args.split}.json"
        write_json(
            metrics_json,
            {
                "experiment": cfg.get("experiment"),
                "split": args.split,
                "checkpoint": str(ckpt_path),
                "threshold": 0.5,
                **metrics,
            },
        )
        print(f"[saved] {out_path}")
        print(f"[saved] {metrics_csv}")
        print(f"[saved] {metrics_json}")

    if args.skip_compare:
        print("[skip-compare] 不与已有 predictions CSV 比对")
        return
    ref_dir = Path(cfg["output"]["dir"])
    if not ref_dir.is_absolute():
        ref_dir = REPO_ROOT / ref_dir
    ref_path = ref_dir / f"predictions_{args.split}.csv"
    if not ref_path.exists():
        print(f"[skip] reference not found: {ref_path}")
        return
    ref = pd.read_csv(ref_path).set_index("ecg_id").loc[ids]
    ref_prob = ref[[f"prob_{n}" for n in LABELS]].to_numpy()
    diffs = np.abs(ref_prob - y_prob)
    max_diff = float(diffs.max())
    mean_diff = float(diffs.mean())
    print(f"\n[vs saved CSV] {ref_path}")
    print(f"  max |prob diff| = {max_diff:.2e} | mean = {mean_diff:.2e} "
          f"(tolerance {args.tolerance:.0e}) -> "
          f"{'MATCH' if max_diff < args.tolerance else 'MISMATCH'}")
    assert max_diff < args.tolerance, "recomputed probabilities differ from the saved predictions CSV!"
    print("\ncheckpoint reproduces saved predictions. OK")


if __name__ == "__main__":
    main()
