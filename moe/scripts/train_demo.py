"""可训练性演示：合成多模式序列任务。

任务设计
--------
构造 4 种「模式」，每种模式有自己的 token 子空间和**不同的转移规则**
（+1 / +2 / -1 / ×2+1）。要让 next-token 预测准确，模型必须先识别模式、
再施加对应规则——这正是适合观察「专家是否发生分化」的场景。

预期观察
--------
1. loss 显著下降（证明可训练、路由与负载均衡损失不打架）；
2. 专家利用率保持均衡（证明 ExpBal/DevBal 起作用，没有路由坍缩）；
3. 不同模式被路由到不同专家组合（证明专家专业化，论文的核心主张）。

用法::

    python scripts/train_demo.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from deepseek_moe import DeepseekMoEForCausalLM, MoEConfig

VOCAB = 128
N_MODES = 4
PER_MODE = VOCAB // N_MODES   # 每个模式独占 32 个 token


def make_batch(batch: int, seq: int, device: str, generator: torch.Generator):
    """生成 (input_ids, labels, modes)。"""
    modes = torch.randint(0, N_MODES, (batch,), generator=generator, device="cpu")
    rows = []
    for b in range(batch):
        m = int(modes[b])
        base = m * PER_MODE
        x = int(torch.randint(0, PER_MODE, (1,), generator=generator).item())
        seq_tokens = [base + x]
        for _ in range(seq - 1):
            cur = seq_tokens[-1] - base
            if m == 0:
                nxt = (cur + 1) % PER_MODE
            elif m == 1:
                nxt = (cur + 2) % PER_MODE
            elif m == 2:
                nxt = (cur - 1) % PER_MODE
            else:
                nxt = (cur * 2 + 1) % PER_MODE
            seq_tokens.append(base + nxt)
        rows.append(seq_tokens)

    ids = torch.tensor(rows, dtype=torch.long, device=device)
    labels = torch.cat([ids[:, 1:], ids[:, :1]], dim=1)   # 循环预测下一位
    return ids, labels, modes.to(device)


def build_model(device: str) -> tuple[DeepseekMoEForCausalLM, MoEConfig]:
    cfg = MoEConfig(
        vocab_size=VOCAB,
        max_seq_len=128,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        inter_dim=512,
        m_split=4,               # 专家隐藏维 128
        n_routed_experts=16,
        n_shared_experts=1,
        top_k_routed=3,
        n_device_groups=4,
        aux_loss_alpha=0.01,
        dev_aux_loss_alpha=0.001,
    )
    model = DeepseekMoEForCausalLM(cfg).to(device)
    return model, cfg


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA not available")
        return
    device = "cuda"
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)

    model, cfg = build_model(device)
    params = model.num_parameters()
    print("=" * 74)
    print(f"demo model: total={params['total']:,}  active={params['active_per_token']:,} "
          f"sparsity={params['sparsity']:.1%}")
    print(f"task: {N_MODES} modes x {PER_MODE} tokens, vocab={VOCAB}")
    print("=" * 74)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    steps, batch, seq = 400, 64, 64
    log = []
    t0 = time.time()

    for step in range(1, steps + 1):
        ids, labels, _ = make_batch(batch, seq, device, gen)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids, labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 40 == 0 or step == 1:
            with torch.no_grad():
                model.eval()
                vids, vlabels, _ = make_batch(256, seq, device, gen)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vout = model(vids, labels=vlabels)
                pred = vout.logits.argmax(dim=-1)
                val_acc = float((pred == vlabels).float().mean())
                model.train()
            row = {
                "step": step,
                "train_loss": round(float(out.loss.detach()), 4),
                "val_ce": round(float(vout.ce_loss.detach()), 4),
                "val_token_acc": round(val_acc, 4),
                "aux_loss": round(float(vout.aux_loss.detach()), 4),
            }
            log.append(row)
            print(f"  step {step:>4}  train_loss={row['train_loss']:.4f}  "
                  f"val_ce={row['val_ce']:.4f}  acc={row['val_token_acc']:.3f}  "
                  f"aux={row['aux_loss']:.4f}")

    print(f"\ntrained {steps} steps in {time.time()-t0:.1f}s")

    # ---- 最终准确率（held-out 新批次）----
    with torch.no_grad():
        model.eval()
        tids, tlabels, _ = make_batch(512, seq, device, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tout = model(tids, labels=tlabels)
        tpred = tout.logits.argmax(dim=-1)
        test_acc = float((tpred == tlabels).float().mean())
        test_ce = float(tout.ce_loss.detach())
    print(f"  held-out token accuracy = {test_acc:.4f}  (CE={test_ce:.4f})")
    print(f"  random baseline accuracy = {1.0/VOCAB:.4f}")

    # ---- 分析 1：每层专家负载是否均衡 ----
    model.eval()
    model.set_stats_collection(True)
    ids, labels, modes = make_batch(512, seq, device, gen)
    with torch.no_grad():
        model(ids, labels=labels)

    layer_stats = []
    for li, layer in enumerate(model.moe_layers()):
        idx = layer.stats["topk_index"]              # (B, S, K)
        n = cfg.n_routed_experts
        counts = torch.bincount(idx.reshape(-1), minlength=n).float()
        share = counts / counts.sum()
        cv = float(share.std() / share.mean())
        dead = int((counts == 0).sum())
        layer_stats.append({
            "layer": li,
            "imbalance_cv": round(cv, 3),
            "dead_experts": dead,
            "max_share": round(float(share.max()), 3),
            "min_share": round(float(share.min()), 4),
        })
        print(f"  layer {li}: expert share CV={cv:.3f}  dead={dead}  "
              f"max={float(share.max()):.3f} min={float(share.min()):.4f}")

    # ---- 分析 2：模式与专家的对应关系（top-1 路由） ----
    print("\n  mode -> top-3 routed experts (last MoE layer, top-1 choice per token)")
    last = model.moe_layers()[-1]
    top1 = last.stats["topk_index"][..., 0]          # (B, S)
    flat_modes = modes.repeat_interleave(seq)
    flat_top1 = top1.reshape(-1)
    mode_expert = {}
    for m in range(N_MODES):
        sel = flat_top1[flat_modes == m]
        counts = torch.bincount(sel, minlength=cfg.n_routed_experts).float()
        top = torch.topk(counts, 3)
        pairs = [(int(i), round(float(v / counts.sum()), 3))
                 for i, v in zip(top.indices.tolist(), top.values.tolist())]
        mode_expert[m] = pairs
        print(f"    mode {m}: {pairs}")

    out = {
        "params": params,
        "log": log,
        "layer_expert_balance": layer_stats,
        "mode_to_expert_top3_last_layer": mode_expert,
        "final_val_ce": log[-1]["val_ce"] if log else None,
        "heldout_token_accuracy": round(test_acc, 4),
        "heldout_ce": round(test_ce, 4),
        "random_baseline_accuracy": round(1.0 / VOCAB, 4),
        "random_baseline_ce": round(float(torch.log(torch.tensor(float(VOCAB)))), 4),
    }
    Path("train_demo_result.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nwritten: train_demo_result.json")


if __name__ == "__main__":
    main()
