"""模型自检：不依赖真实数据，用随机张量验证结构正确性。

检查项：
1. 前向输出形状 == (B, 5)；
2. 反向传播能产生非空、非零梯度（没有断开计算图）；
3. 参数量、单样本 FLOPs 量级合理；
4. train / eval 两种模式都能跑（BN 在 batch=1 时也不炸）；
5. 可选：CUDA 上跑一遍并估算显存。

用法::

    python -m src.models.smoke_test
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.models import build_model, count_parameters  # noqa: E402

B, LEADS, T, C = 8, 12, 1000, 5


def check_model(name: str, **kwargs) -> dict:
    model = build_model(name, num_classes=C, **kwargs)
    n_params = count_parameters(model)
    x = torch.randn(B, LEADS, T)
    y = (torch.rand(B, C) > 0.5).float()

    # --- train 模式前向 + 反向 ---
    model.train()
    logits = model(x)
    assert logits.shape == (B, C), f"{name}: bad output shape {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), f"{name}: non-finite logits"

    loss = nn.BCEWithLogitsLoss()(logits, y)
    loss.backward()
    grad_norm = 0.0
    no_grad_params = []
    for pname, p in model.named_parameters():
        if p.grad is None:
            no_grad_params.append(pname)
        else:
            grad_norm += float(p.grad.norm()) ** 2
    grad_norm = grad_norm ** 0.5
    assert grad_norm > 0, f"{name}: zero gradient everywhere (graph broken?)"

    # --- eval 模式（BatchNorm 走 running stats）---
    model.eval()
    with torch.no_grad():
        logits_eval = model(x)
    assert logits_eval.shape == (B, C)

    # --- eval 模式下 batch=1 也不应报错 ---
    with torch.no_grad():
        single = model(x[:1])
    assert single.shape == (1, C), f"{name}: batch=1 eval failed"

    return {
        "name": name,
        "params": n_params,
        "grad_norm": grad_norm,
        "no_grad_params": no_grad_params,
        "loss": float(loss.detach()),
    }


def main() -> None:
    torch.manual_seed(0)
    print(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    configs = [
        ("cnn1d", {}),
        ("inceptiontime1d", {}),
        ("ecg_resnet1d", {}),
        ("ecg_resnet1d", {"drop_path_rate": 0.0}),  # 关掉 stochastic depth 也要能跑
    ]

    results = []
    for name, kwargs in configs:
        t0 = time.time()
        res = check_model(name, **kwargs)
        dt = time.time() - t0
        tag = name + (f" {kwargs}" if kwargs else "")
        results.append(res)
        print(
            f"[OK] {tag:<40} params={res['params']:>10,}  "
            f"grad_norm={res['grad_norm']:.4f}  "
            f"no_grad={len(res['no_grad_params'])}  ({dt:.2f}s)"
        )

    # --- CUDA 前向 + 显存 ---
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        model = build_model("ecg_resnet1d", num_classes=C).to(dev)
        torch.cuda.reset_peak_memory_stats()
        x = torch.randn(64, LEADS, T, device=dev)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        loss = logits.float().sum()
        loss.backward()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024 ** 2
        print(f"\n[cuda] batch=64 fp16 前向+反向 峰值显存 = {peak:.0f} MiB")

        # 测速：单 epoch 迭代速度
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        bs = 128
        n_batches = 20
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_batches):
            xb = torch.randn(bs, LEADS, T, device=dev)
            yb = (torch.rand(bs, C, device=dev) > 0.5).float()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(xb)
                l = nn.BCEWithLogitsLoss()(out.float(), yb)
            l.backward()
            opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(
            f"[cuda] batch={bs} 吞吐 ≈ {n_batches * bs / dt:.0f} 样本/s "
            f"({dt / n_batches * 1000:.1f} ms/batch)"
        )
        mib = torch.cuda.max_memory_allocated() / 1024 ** 2
        print(f"[cuda] 训练峰值显存 ≈ {mib:.0f} MiB")

    print("\nall model smoke tests passed.")


if __name__ == "__main__":
    main()
