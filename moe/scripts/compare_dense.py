"""同等总参数下 MoE 与 Dense 的训练开销对比。

这是 DeepSeekMoE 设计价值的直接证据：在**总参数相同**（即容量相同）时，
MoE 每个 token 只激活一小部分专家，因此单步计算量显著更低。

用法::

    python scripts/compare_dense.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from deepseek_moe import DeepseekMoEForCausalLM, MoEConfig

BASE = dict(
    vocab_size=32000, max_seq_len=2048,
    d_model=384, n_layers=10, n_heads=6, n_kv_heads=2, head_dim=64,
    m_split=4, n_routed_experts=64, n_shared_experts=2, top_k_routed=6,
    n_device_groups=8, aux_loss_alpha=0.01, dev_aux_loss_alpha=0.001,
)


def step_time(model, ids, steps=6):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    for _ in range(2):  # warmup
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
    return dt, int(torch.cuda.max_memory_allocated() / 1024 ** 2), float(out.loss.detach())


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA not available")
        return

    torch.manual_seed(0)
    device = "cuda"
    bs, seq = 4, 512

    # 1) MoE：总参数 ~211M，激活 40M
    moe_cfg = MoEConfig(inter_dim=1024, **BASE)
    moe = DeepseekMoEForCausalLM(moe_cfg).to(device)
    moe_params = moe.num_parameters()

    # 2) Dense：把 FFN 中间维调大，使总参数与 MoE 接近
    est = moe_cfg.estimate_params()
    non_ffn = est["total_params"] - moe_cfg.n_layers * (
        (moe_cfg.n_routed_experts + moe_cfg.n_shared_experts)
        * 3 * moe_cfg.d_model * moe_cfg.expert_inter_dim
    )
    target_ffn = est["total_params"] - non_ffn
    dense_inter = max(int(target_ffn / (moe_cfg.n_layers * 3 * moe_cfg.d_model)) // 128 * 128, 128)
    dense_cfg = MoEConfig(inter_dim=dense_inter, use_moe=False, **BASE)
    dense = DeepseekMoEForCausalLM(dense_cfg).to(device)
    dense_params = dense.num_parameters()

    print("=" * 78)
    print(f"{'model':<10} {'inter_dim':>10} {'total params':>15} {'active/token':>15} {'sparsity':>9}")
    print("-" * 78)
    print(f"{'MoE':<10} {moe_cfg.inter_dim:>10} {moe_params['total']:>15,} "
          f"{moe_params['active_per_token']:>15,} {moe_params['sparsity']:>8.1%}")
    print(f"{'Dense':<10} {dense_inter:>10} {dense_params['total']:>15,} "
          f"{dense_params['total']:>15,} {0.0:>8.1%}")

    ids = torch.randint(0, moe_cfg.vocab_size, (bs, seq), device=device)

    t_moe, mem_moe, loss_moe = step_time(moe, ids)
    del moe
    torch.cuda.empty_cache()

    t_dense, mem_dense, loss_dense = step_time(dense, ids)

    print("\n" + "-" * 78)
    print(f"training step @ batch={bs}, seq={seq}, bf16")
    print("-" * 78)
    print(f"  MoE   : {t_moe:6.3f} s/step   {bs*seq/t_moe:>8,.0f} tok/s   peak {mem_moe:>5} MiB")
    print(f"  Dense : {t_dense:6.3f} s/step   {bs*seq/t_dense:>8,.0f} tok/s   peak {mem_dense:>5} MiB")
    print(f"\n  MoE speedup over equal-capacity dense : {t_dense / t_moe:.2f}x")

    out = {
        "moe": {"config_inter_dim": moe_cfg.inter_dim, **moe_params,
                "sec_per_step": round(t_moe, 4), "peak_mem_mib": mem_moe},
        "dense": {"config_inter_dim": dense_inter, **dense_params,
                  "sec_per_step": round(t_dense, 4), "peak_mem_mib": mem_dense},
        "speedup_moe_vs_dense": round(t_dense / t_moe, 2),
    }
    Path("compare_dense_result.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("written: compare_dense_result.json")


if __name__ == "__main__":
    main()
