"""PTB-XL 多标签分类训练脚本（成员 B 交付物）。

用法::

    python scripts/train.py --config configs/exp2_ecg_resnet1d.yaml
    python scripts/train.py --config configs/exp1_cnn1d_baseline.yaml --epochs 5   # 冒烟

设计要点
--------
- **测试集纪律**：训练全程只用 train/val。test 仅在本脚本最后、用最优权重预测一次并落盘
  （供 C 做最终评估），train 过程中绝不参与早停/调参。
- **归一化不泄漏**：100 Hz 直接复用 A 的 ``outputs/data/normalization.json``；
  500 Hz 的统计量由训练集拟合并缓存到 ``outputs/experiments/norm_stats_hr.json``；
  两者都随 checkpoint 保存，保证推理可复现。
- **类别权重不泄漏**：``pos_weight`` 只由训练集阳性率计算。
- 指标与 C 的评估脚本口径一致（阈值 0.5 仅用于日志展示）。
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline.dataset import Augmenter, PTBXLDataset, compute_norm_stats  # noqa: E402
from src.pipeline.label_mapping import LABELS  # noqa: E402
from src.models.models import build_model, count_parameters  # noqa: E402
from src.utils import (  # noqa: E402
    CSVLogger,
    ModelEMA,
    compute_multilabel_metrics,
    metrics_to_rows,
    plot_training_curves,
    set_seed,
    sigmoid_np,
    worker_init_fn,
    write_json,
)


# ----------------------------------------------------------------------------
# 配置
# ----------------------------------------------------------------------------
def load_config(path: str | Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _abs_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def get_norm_stats(cfg: Dict) -> Dict:
    """取归一化统计量。

    100 Hz 直接复用 A 的 ``outputs/data/normalization.json``（唯一来源）；
    500 Hz 由训练集拟合后缓存到 ``outputs/experiments/norm_stats_hr.json``。
    两条路径都**只使用训练集**，不泄漏验证/测试集。
    """
    fcol = cfg["data"].get("filename_col", "filename_lr")
    tag = "" if fcol == "filename_lr" else "_" + fcol.replace("filename_", "")
    cache = REPO_ROOT / "outputs" / "experiments" / f"norm_stats{tag}.json"

    if fcol == "filename_lr":
        a_norm = REPO_ROOT / "outputs" / "data" / "normalization.json"
        if a_norm.is_file():
            from src.utils import read_json

            spec = read_json(a_norm)
            stats = {
                "mean": spec["mean"],
                "std": spec["std"],
                "n_records": [int(spec["n_records"])],
            }
            write_json(cache, stats)
            print("[norm] 100 Hz stats loaded from outputs/data/normalization.json")
            return stats
        print("[norm] A's normalization.json 不存在，回退到训练集现算")

    if cache.exists():
        from src.utils import read_json

        return read_json(cache)
    print("[norm] computing per-lead mean/std from TRAIN split only ...")
    stats = compute_norm_stats(
        cfg["data"]["db_dir"],
        cfg["data"]["split_csv"],
        filename_col=fcol,
    )
    write_json(cache, stats)
    print(f"[norm] mean={np.round(stats['mean'], 4).tolist()}")
    print(f"[norm] std ={np.round(stats['std'], 4).tolist()}")
    return stats


def build_dataloaders(
    cfg: Dict,
    norm_stats: Dict,
    include_test: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader | None]:
    dcfg = cfg["data"]
    nw = dcfg.get("num_workers", 0)
    # 内存缓存模式下必须单进程，否则每个 worker 会复制一份完整波形缓存
    if dcfg.get("cache_in_memory", True) and nw != 0:
        print(f"[data] cache_in_memory=True -> forcing num_workers=0 (was {nw})")
        nw = 0

    aug_cfg = cfg.get("augment") or {}
    augmenter = None
    if dcfg.get("augment", False) and aug_cfg:
        augmenter = Augmenter(
            noise_std=aug_cfg.get("noise_std", 0.05),
            amp_scale=tuple(aug_cfg.get("amp_scale", (0.9, 1.1))),
            time_shift=aug_cfg.get("time_shift", 100),
            lead_dropout_prob=aug_cfg.get("lead_dropout_prob", 0.1),
            time_mask_ratio=aug_cfg.get("time_mask_ratio", 0.1),
            rng=np.random.default_rng(cfg["train"].get("seed", 42)),
        )

    common = dict(
        db_dir=dcfg["db_dir"],
        split_csv=dcfg["split_csv"],
        norm_stats=norm_stats,
        cache_in_memory=dcfg.get("cache_in_memory", True),
        filename_col=dcfg.get("filename_col", "filename_lr"),
    )
    ds_train = PTBXLDataset(split="train", augment=augmenter, **common)
    ds_val = PTBXLDataset(split="val", **common)

    bs = dcfg["batch_size"]
    dl_train = DataLoader(
        ds_train, batch_size=bs, shuffle=True, num_workers=nw, drop_last=True,
        pin_memory=True, worker_init_fn=worker_init_fn,
    )
    dl_val = DataLoader(
        ds_val, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True
    )
    dl_test: DataLoader | None = None
    if include_test:
        ds_test = PTBXLDataset(split="test", **common)
        dl_test = DataLoader(
            ds_test, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True
        )
        print(f"[data] train={len(ds_train)} val={len(ds_val)} test={len(ds_test)}")
    else:
        print(f"[data] train={len(ds_train)} val={len(ds_val)} test=not loaded (--no-test)")
    return dl_train, dl_val, dl_test


# ----------------------------------------------------------------------------
# 训练 / 推理
# ----------------------------------------------------------------------------
def make_scheduler(optimizer: AdamW, epochs: int, warmup: int) -> LambdaLR:
    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = (epoch - warmup) / max(epochs - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW,
    scheduler: LambdaLR,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    ema: ModelEMA | None,
    grad_clip: float,
    amp: bool,
    epoch_desc: str,
    label_smoothing: float = 0.0,
    mixup_alpha: float = 0.0,
) -> Tuple[float, float]:
    """返回 (平均 BCE loss, 平均 MoE 辅助损失)。

    ``mixup_alpha > 0`` 时对 batch 做 mixup：波形与标签按同一 λ 线性混合。
    对 ECG 而言这是合理的，因为两个真实心电样本的线性插值仍落在生理上
    可能的信号空间内，而标签的混合恰好对应"两种诊断同时存在"的软标注。
    """
    model.train()
    total_loss, n_seen = 0.0, 0
    aux_sum, aux_count = 0.0, 0
    pbar = tqdm(loader, desc=epoch_desc, leave=False, ncols=100)
    for x, y, _ in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if label_smoothing > 0:
            # 多标签软标签：0→eps/2, 1→1-eps/2，缓解标签噪声与过置信
            y = y * (1.0 - label_smoothing) + 0.5 * label_smoothing

        if mixup_alpha > 0:
            # mixup：波形与标签用同一 λ 线性混合（λ 取 >=0.5 让主样本占优）
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            lam = max(lam, 1.0 - lam)
            perm = torch.randperm(x.size(0), device=x.device)
            x = lam * x + (1.0 - lam) * x[perm]
            y = lam * y + (1.0 - lam) * y[perm]

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
            loss = criterion(logits.float(), y)

        # DeepSeekMoE 的负载均衡辅助损失（若有）
        aux = getattr(model, "last_aux_loss", None)
        if aux is not None:
            loss = loss + aux
            aux_sum += float(aux.detach())
            aux_count += 1

        if amp:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        total_loss += float(loss.detach()) * x.size(0)
        n_seen += x.size(0)
        pbar.set_postfix(loss=f"{total_loss / n_seen:.4f}")

    scheduler.step()
    return total_loss / max(n_seen, 1), aux_sum / max(aux_count, 1)


@torch.no_grad()
def predict_probabilities(
    model: nn.Module, loader: DataLoader, device: torch.device, amp: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (ecg_ids, y_true, y_prob)。"""
    model.eval()
    ids, ys, ps = [], [], []
    for x, y, ecg_id in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        ps.append(sigmoid_np(logits.float().cpu().numpy()))
        ys.append(y.numpy())
        ids.append(np.asarray(ecg_id))
    return np.concatenate(ids), np.concatenate(ys), np.concatenate(ps)


def evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, amp: bool
) -> Tuple[float, Dict]:
    model.eval()
    total_loss, n_seen = 0.0, 0
    ys, ps = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device, non_blocking=True)
            y_dev = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = criterion(logits.float(), y_dev)
            total_loss += float(loss) * x.size(0)
            n_seen += x.size(0)
            ys.append(y.numpy())
            ps.append(sigmoid_np(logits.float().cpu().numpy()))
    y_true = np.concatenate(ys)
    y_prob = np.concatenate(ps)
    metrics = compute_multilabel_metrics(y_true, y_prob, threshold=0.5, labels=LABELS)
    return total_loss / max(n_seen, 1), metrics


# ----------------------------------------------------------------------------
# 导出
# ----------------------------------------------------------------------------
def export_predictions(
    ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    meta: pd.DataFrame,
    out_path: str | Path,
    threshold: float = 0.5,
) -> Path:
    """按《分工》3.3 的格式导出预测 CSV。"""
    meta = meta.set_index("ecg_id").loc[ids].reset_index()
    out = pd.DataFrame({"ecg_id": ids, "patient_id": meta["patient_id"].to_numpy()})
    out["fold"] = meta["strat_fold"].to_numpy()
    for i, name in enumerate(LABELS):
        out[f"y_true_{name}"] = y_true[:, i].astype(int)
    for i, name in enumerate(LABELS):
        out[f"prob_{name}"] = np.round(y_prob[:, i], 6)
    for i, name in enumerate(LABELS):
        out[f"pred_{name}"] = (y_prob[:, i] >= threshold).astype(int)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out_path


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="train PTB-XL multi-label ECG model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, default=None, help="覆盖配置中的 epoch 数")
    parser.add_argument("--tag", type=str, default=None, help="输出子目录后缀，便于区分试跑")
    parser.add_argument("--no-test", action="store_true",
                        help="训练期间完全不读取、不预测测试集（用于干净重训）")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_file() and not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg = load_config(cfg_path)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs

    exp_name = cfg["experiment"] + (f"_{args.tag}" if args.tag else "")
    out_dir = _abs_path(cfg["output"]["dir"])
    fig_dir = REPO_ROOT / "outputs" / "figures"
    if args.tag:
        out_dir = out_dir.parent / f"{out_dir.name}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["train"].get("seed", 42))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"

    print("=" * 78)
    print(f"experiment : {exp_name}")
    print(f"device     : {device} | amp={amp} | seed={seed}")
    print("=" * 78)

    norm_stats = get_norm_stats(cfg)
    dl_train, dl_val, dl_test = build_dataloaders(cfg, norm_stats, include_test=not args.no_test)
    ds_train = dl_train.dataset

    # ---- 模型 ----
    model = build_model(cfg["model"]["name"], num_classes=len(LABELS), **{
        k: v for k, v in cfg["model"].items() if k not in ("name", "num_classes")
    }).to(device)
    print(f"[model] {cfg['model']['name']} params={count_parameters(model):,}")

    # ---- 类别权重（只用训练集）----
    pos_weight = None
    if cfg["train"].get("pos_weight") == "train_stats":
        pw = ds_train.pos_weight().to(device)
        pos_weight = pw
        print(f"[loss] pos_weight (train only) = {np.round(pw.cpu().numpy(), 3).tolist()}")
    else:
        print("[loss] pos_weight = none")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    criterion_eval = nn.BCEWithLogitsLoss()  # 验证 loss 不加权，便于跨实验对比

    optimizer = AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"].get("weight_decay", 0.01)),
    )
    epochs = int(cfg["train"]["epochs"])
    scheduler = make_scheduler(optimizer, epochs, int(cfg["train"].get("warmup_epochs", 0)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    ema = None
    if cfg["train"].get("ema", True):
        ema = ModelEMA(model, decay=float(cfg["train"].get("ema_decay", 0.999)))
        print(f"[ema] enabled (decay={ema.decay})")

    es_cfg = cfg["train"]["early_stopping"]
    patience = int(es_cfg.get("patience", 12))
    monitor = es_cfg.get("monitor", "val_macro_auroc")
    best_score = -float("inf")
    best_epoch = -1
    bad_epochs = 0

    logger = CSVLogger(
        out_dir / "history.csv",
        ["epoch", "lr", "train_loss", "train_aux", "val_loss", "val_macro_auroc",
         "val_macro_auprc", "val_macro_f1", "val_micro_auroc", "time_s"],
    )

    ckpt_path = _abs_path(cfg["output"]["checkpoint"])
    if args.tag:
        ckpt_path = ckpt_path.with_name(f"{ckpt_path.stem}_{args.tag}{ckpt_path.suffix}")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        lr_now = optimizer.param_groups[0]["lr"]
        train_loss, train_aux = train_one_epoch(
            model, dl_train, criterion, optimizer, scheduler, scaler, device,
            ema, float(cfg["train"].get("grad_clip", 0.0)), amp,
            epoch_desc=f"epoch {epoch}/{epochs}",
            label_smoothing=float(cfg["train"].get("label_smoothing", 0.0)),
            mixup_alpha=float(cfg["train"].get("mixup_alpha", 0.0)),
        )

        # 验证用 EMA 权重（若开启），更稳
        eval_model = ema.ema if ema is not None else model
        val_loss, val_metrics = evaluate(eval_model, dl_val, criterion_eval, device, amp)

        score = val_metrics["macro"]["auroc"]
        if not np.isfinite(score):
            score = -float("inf")

        logger.log({
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": round(train_loss, 5),
            "train_aux": round(float(train_aux), 5),
            "val_loss": round(val_loss, 5),
            "val_macro_auroc": round(float(val_metrics["macro"]["auroc"]), 5),
            "val_macro_auprc": round(float(val_metrics["macro"]["auprc"]), 5),
            "val_macro_f1": round(float(val_metrics["macro"]["f1"]), 5),
            "val_micro_auroc": round(float(val_metrics["micro"]["auroc"]), 5),
            "time_s": round(time.time() - t0, 1),
        })

        if score > best_score:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "ema": ema.state_dict() if ema is not None else None,
                    "config": cfg,
                    "norm_stats": norm_stats,
                    "labels": list(LABELS),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "best_macro_auroc": best_score,
                },
                ckpt_path,
            )
            print(f"    -> new best (macro AUROC={best_score:.4f}), saved {ckpt_path.name}")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[early-stop] no improvement for {patience} epochs, stop at epoch {epoch}")
                break

    train_time = time.time() - t_start
    print(f"[train] done in {train_time/60:.1f} min | best epoch={best_epoch} macro AUROC={best_score:.4f}")

    # ---- 用最优权重预测 val / test（test 只此一次）----
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    use_ema = ckpt.get("ema") is not None
    state = ckpt["ema"] if use_ema else ckpt["model"]
    model.load_state_dict(state)
    print(f"[predict] using {'EMA' if use_ema else 'raw'} weights from epoch {ckpt['epoch']}")

    val_meta = dl_val.dataset.meta_frame()
    v_ids, v_true, v_prob = predict_probabilities(model, dl_val, device, amp)
    val_metrics = compute_multilabel_metrics(v_true, v_prob, labels=LABELS)
    export_predictions(v_ids, v_true, v_prob, val_meta, out_dir / "predictions_val.csv")
    pd.DataFrame(metrics_to_rows(val_metrics)).to_csv(out_dir / "metrics_val.csv", index=False)
    write_json(out_dir / "metrics_val.json", {"experiment": exp_name, **val_metrics,
                                              "best_epoch": best_epoch, "best_val_macro_auroc": best_score})
    print(f"[val ] macro AUROC={val_metrics['macro']['auroc']:.4f}  macro AUPRC={val_metrics['macro']['auprc']:.4f}")

    if not args.no_test:
        test_meta = dl_test.dataset.meta_frame()
        t_ids, t_true, t_prob = predict_probabilities(model, dl_test, device, amp)
        test_metrics = compute_multilabel_metrics(t_true, t_prob, labels=LABELS)
        export_predictions(t_ids, t_true, t_prob, test_meta, out_dir / "predictions_test.csv")
        pd.DataFrame(metrics_to_rows(test_metrics)).to_csv(out_dir / "metrics_test.csv", index=False)
        write_json(out_dir / "metrics_test.json", {"experiment": exp_name, **test_metrics,
                                                   "best_epoch": best_epoch, "best_val_macro_auroc": best_score})
        print(f"[test] macro AUROC={test_metrics['macro']['auroc']:.4f}  macro AUPRC={test_metrics['macro']['auprc']:.4f}")
        print(f"[test] per-class AUROC: "
              + ", ".join(f"{k}={v:.4f}" for k, v in
                          ((n, test_metrics['per_class'][n]['auroc']) for n in LABELS)))

    png = plot_training_curves(
        out_dir / "history.csv", fig_dir / f"{exp_name}_curves.png", title=exp_name
    )
    if png:
        print(f"[figure] {png}")
    print(f"[output] {out_dir}")


if __name__ == "__main__":
    main()
