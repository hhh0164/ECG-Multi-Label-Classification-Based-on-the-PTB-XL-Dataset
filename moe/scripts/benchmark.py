"""规模、显存与吞吐实测，用于验证设计的可行性。

用法::

    python scripts/benchmark.py            # 默认 medium 配置
    python scripts/benchmark.py --tiny
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from deepseek_moe import DeepseekMoEForCausalLM, MoEConfig


def medium_config() -> MoEConfig:
    """约 2 亿总参数 / 4000 万激活参数的参考配置。"""
    return MoEConfig(
        vocab_size=32000,
        max_seq_len=2048,
        d_model=384,
        n_layers=10,
        n_heads=6,
        n_kv_heads=2,
        head_dim=64,
        inter_dim=1024,          # dense 等价中间维
        m_split=4,               # 细粒度分割 m=4 -> 每专家隐藏维 256
        n_routed_experts=64,     # = mN - K_s 的路由专家数
        n_shared_experts=2,      # K_s
        top_k_routed=6,          # = mK - K_s
        n_device_groups=8,
        aux_loss_alpha=0.01,
        dev_aux_loss_alpha=0.001,
    )


def dense_reference_config() -> MoEConfig:
    """总参数相近的 dense 对照（用于计算稀疏带来的等效加速比）。"""
    cfg = medium_config()
    cfg.use_moe = False
    # 把 MoE 的总参数近似塞进 dense FFN：inter_dim 放大到接近 MoE FFN 总参数
    # MoE FFN 总参数 per layer = (64+2)*3*d*256；dense 需 3*d*inter_dim
    cfg.inter_dim = 66 * 256
    return cfg


def bench(model: DeepseekMoEForCausalLM, batch: int, seq: int, steps: int = 8, device="cuda"):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    ids = torch.randint(0, model.config.vocab_size, (batch, seq), device=device)

    # warmup
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids, labels=ids)
        scaler.scale(out.loss).backward()
        scaler.step(opt)
        scaler.update()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids, labels=ids)
        scaler.scale(out.loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / steps

    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    tokens = batch * seq
    return {
        "batch": batch,
        "seq": seq,
        "sec_per_step": round(dt, 4),
        "tokens_per_sec": int(tokens / dt),
        "peak_mem_mib": int(peak),
        "loss": round(float(out.loss.detach()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=512)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available; aborting benchmark")
        return

    cfg = medium_config() if not args.tiny else MoEConfig(
        vocab_size=32000, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, head_dim=32,
        inter_dim=256, m_split=4, n_routed_experts=16, n_shared_experts=2,
        top_k_routed=4, n_device_groups=4, max_seq_len=1024,
    )

    print("=" * 74)
    print("DeepSeekMoE configuration")
    print("=" * 74)
    est = cfg.estimate_params()
    for k, v in cfg.to_dict().items():
        if k in ("vocab_size", "d_model", "n_layers", "inter_dim", "m_split",
                 "n_routed_experts", "n_shared_experts", "top_k_routed",
                 "expert_inter_dim", "n_device_groups"):
            print(f"  {k:<20} = {v}")
    model = DeepseekMoEForCausalLM(cfg).cuda()
    params = model.num_parameters()
    print(f"\n  total params        = {params['total']:,}")
    print(f"  active per token    = {params['active_per_token']:,}")
    print(f"  sparsity            = {params['sparsity']:.1%}")
    print(f"  expert hidden dim   = {cfg.expert_inter_dim}")
    print(f"  activation ratio    = {params['active_per_token'] / params['total']:.2f}x")

    # 组合数对比（论文 §3.1 的论证）
    from math import comb
    n_total = cfg.n_routed_experts
    print(f"\n  routing combinations: C({n_total}, {cfg.top_k_routed}) = "
          f"{comb(n_total, cfg.top_k_routed):,}")

    print("\n" + "-" * 74)
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 2
    print(f"training step benchmark (bf16, AdamW) | GPU total memory {total_mem:.0f} MiB")
    print("-" * 74)
    results = []
    for bs in (args.batch, args.batch * 2):
        try:
            r = bench(model, bs, args.seq)
            r["exceeds_physical_memory"] = r["peak_mem_mib"] > total_mem * 0.95
            results.append(r)
            warn = "  <-- EXCEEDS PHYSICAL MEMORY, timing unreliable" if r["exceeds_physical_memory"] else ""
            print(f"  bs={r['batch']:<3} seq={r['seq']:<4} "
                  f"{r['sec_per_step']:>7.3f}s/step  "
                  f"{r['tokens_per_sec']:>7,} tok/s  "
                  f"peak={r['peak_mem_mib']:>5} MiB  loss={r['loss']}{warn}")
        except torch.cuda.OutOfMemoryError:
            print(f"  bs={bs}: OOM (skip)")
            torch.cuda.empty_cache()

    out = Path("benchmark_result.json")
    out.write_text(json.dumps({
        "config": cfg.to_dict(),
        "params": params,
        "estimate": est,
        "results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
