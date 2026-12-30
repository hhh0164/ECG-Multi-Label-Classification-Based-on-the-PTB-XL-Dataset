"""在 PTB-XL 上微调 ECGFounder（预训练 ECG 基础模型）。

背景
----
十轮从头训练的迭代卡在测试 accuracy ≈ 89%，瓶颈是数据量（1.7 万样本）
与标签噪声。ECGFounder 在 1000 多万条 ECG 上自监督/监督预训练，
理论上能提供更强的表征，是唯一有望实质突破的路径。

关键对齐（必须与预训练一致，否则特征会错配）
- 输入 12 导联 × 5000 点 @ 500 Hz -> 使用 records500 / filename_hr
- 归一化：**逐记录 z-score**（不是逐导联统计量）
- 网络结构：Net1D，use_bn=False, use_do=False（与官方 ptbxl_eval.py 一致）
- 只替换最后的 dense 分类头（150 类 -> 5 类）

用法::

    python scripts/finetune_ecgfounder.py --epochs 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
_ecgfounder = REPO_ROOT / "pretrained" / "ECGFounder"
if _ecgfounder.is_dir():
    sys.path.insert(0, str(_ecgfounder))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.pipeline.dataset import PTBXLDataset
from src.pipeline.label_mapping import LABELS
from net1d import Net1D

DB = "auto"
SPLIT = str(REPO_ROOT / "outputs" / "data" / "split.csv")
CKPT = str(REPO_ROOT / "pretrained" / "12_lead_ECGFounder.pth")


def build_net1d(n_classes: int = 5) -> Net1D:
    return Net1D(
        in_channels=12, base_filters=64, ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16, stride=2, groups_width=16,
        verbose=False, use_bn=False, use_do=False, n_classes=n_classes,
    )


class ECGFounderPTBXL(nn.Module):
    """ECGFounder backbone + 逐记录 z-score 归一化。"""

    def __init__(self, ckpt_path: str = CKPT, n_classes: int = 5) -> None:
        super().__init__()
        self.net = build_net1d(n_classes)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith("dense.")}
        res = self.net.load_state_dict(sd, strict=False)
        assert set(res.missing_keys) <= {"dense.weight", "dense.bias"}, res.missing_keys

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 逐记录 z-score：与官方 ptbxl_eval.py 的 z_score_normalization 一致
        mu = x.mean(dim=(1, 2), keepdim=True)
        sd = x.std(dim=(1, 2), keepdim=True) + 1e-8
        return self.net((x - mu) / sd)


def make_loader(split: str, batch_size: int, shuffle: bool) -> DataLoader:
    ds = PTBXLDataset(
        DB, SPLIT, split=split, norm_stats=None,      # 不做逐导联归一化，模型内 z-score
        augment=None, cache_in_memory=True, filename_col="filename_hr",
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, drop_last=shuffle)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(x.to(device, non_blocking=True))
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    auroc = float(np.mean([roc_auc_score(y[:, i], p[:, i]) for i in range(y.shape[1])]))
    acc = float(((p >= 0.5).astype(int) == y).mean())
    return y, p, auroc, acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--freeze-backbone", action="store_true",
                    help="冻结 ECGFounder 主干，只训练 5 类分类头（linear probe）")
    ap.add_argument("--out", default="exp14_ecgfounder_finetune")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    out_dir = REPO_ROOT / "outputs" / "experiments" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[data] building datasets (500Hz, z-score in model) ...")
    t0 = time.time()
    dl_train = make_loader("train", args.batch, True)
    dl_val = make_loader("val", 64, False)
    dl_test = make_loader("test", 64, False)
    print(f"[data] ready in {time.time()-t0:.0f}s  train={len(dl_train.dataset)} "
          f"val={len(dl_val.dataset)} test={len(dl_test.dataset)}")

    model = ECGFounderPTBXL().to(device)
    print(f"[model] ECGFounder params = {sum(p.numel() for p in model.parameters()):,}")

    crit = nn.BCEWithLogitsLoss()
    if args.freeze_backbone:
        # linear probe：冻结预训练主干，只学 5 类分类头
        for p in model.net.parameters():
            p.requires_grad = False
        for p in model.net.dense.parameters():
            p.requires_grad = True
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(f"[probe] frozen backbone, trainable params = "
              f"{sum(p.numel() for p in trainable):,}")
        opt = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_auroc, best_epoch, bad = -1.0, 0, 0
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        te = time.time()
        for x, y, _ in dl_train:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = crit(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach()) * x.size(0)
            n += x.size(0)
        sched.step()

        _, _, v_auroc, v_acc = evaluate(model, dl_val, device)
        hist.append({"epoch": ep, "train_loss": round(tot / max(n, 1), 5),
                     "val_auroc": round(v_auroc, 5), "val_acc": round(v_acc, 5),
                     "time_s": round(time.time() - te, 1)})
        print(f"  epoch {ep:>3}  loss={tot/max(n,1):.4f}  val_auroc={v_auroc:.4f}  "
              f"val_acc={v_acc:.4f}  ({time.time()-te:.0f}s)")

        if v_auroc > best_auroc:
            best_auroc, best_epoch, bad = v_auroc, ep, 0
            torch.save({"model": model.state_dict(), "epoch": ep, "val_auroc": v_auroc},
                       out_dir / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[early-stop] no improvement for {args.patience} epochs at {ep}")
                break

    ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"[best] epoch {ck['epoch']} val_auroc={ck['val_auroc']:.4f}")

    import pandas as pd
    for split, dl in (("train", None), ("val", dl_val), ("test", dl_test)):
        if split == "train":
            dl = make_loader("train", 64, False)
        y, p, auroc, acc = evaluate(model, dl, device)
        df = pd.DataFrame({"ecg_id": dl.dataset.ecg_ids})
        for i, L in enumerate(LABELS):
            df[f"y_true_{L}"] = y[:, i].astype(int)
        for i, L in enumerate(LABELS):
            df[f"prob_{L}"] = np.round(p[:, i], 6)
        for i, L in enumerate(LABELS):
            df[f"pred_{L}"] = (p[:, i] >= 0.5).astype(int)
        df.to_csv(out_dir / f"predictions_{split}.csv", index=False)
        print(f"  [{split:<5}] auroc={auroc:.4f}  acc={acc:.4f}  -> predictions_{split}.csv")

    (out_dir / "history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print(f"written: {out_dir}")


if __name__ == "__main__":
    main()
