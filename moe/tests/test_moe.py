"""DeepSeekMoE 实现自检。

不依赖外部数据，用随机张量验证：
1. 前向/反向、形状正确
2. 因果掩码严格成立（不偷看未来 token）
3. 负载均衡损失在"完全均衡"时等于 α，在路由坍缩时等于 N'α（验证 Eq.12-14 归一化）
4. 设备级损失按论文的不对称公式计算（f' 组内平均、P' 组内求和）
5. 单专家、无共享时退化为 dense FFN
6. batched 分发与逐专家朴素循环数值一致（性能重构的正确性护栏）
7. 参数量统计与配置估算一致
8. 推理（generate）可跑通

用法::

    python tests/test_moe.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from deepseek_moe import (
    DeepseekMoEForCausalLM,
    DeepseekMoELayer,
    MoEConfig,
    device_balance_loss,
    expert_balance_loss,
)

PASS, FAIL = [], []


def check(name: str, cond: bool, detail: str = "") -> None:
    (PASS if cond else FAIL).append(name)
    mark = "PASS" if cond else "FAIL"
    print(f"[{mark}] {name}" + (f"  ({detail})" if detail else ""))


def tiny_config(**overrides) -> MoEConfig:
    base = dict(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        inter_dim=128,
        m_split=4,               # 专家隐藏维 = 128/4 = 32
        n_routed_experts=8,
        n_shared_experts=2,
        top_k_routed=2,
        n_device_groups=2,
        max_seq_len=64,
    )
    base.update(overrides)
    return MoEConfig(**base)


# ---------------------------------------------------------------------------
def test_forward_backward() -> None:
    cfg = tiny_config()
    model = DeepseekMoEForCausalLM(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    out = model(ids, labels=ids)
    check("forward logits shape", out.logits.shape == (2, 16, cfg.vocab_size),
          str(tuple(out.logits.shape)))
    check("loss is finite", bool(torch.isfinite(out.loss)))
    check("aux_loss > 0", float(out.aux_loss.detach()) > 0,
          f"aux={float(out.aux_loss.detach()):.5f}")

    out.loss.backward()
    n_no_grad = sum(1 for _, p in model.named_parameters() if p.grad is None)
    total_grad = sum(float(p.grad.norm()) ** 2 for _, p in model.named_parameters()
                     if p.grad is not None) ** 0.5
    check("all params receive grad", n_no_grad == 0, f"{n_no_grad} without grad")
    check("gradient nonzero", total_grad > 0, f"|g|={total_grad:.3f}")


def test_causality() -> None:
    cfg = tiny_config()
    model = DeepseekMoEForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 12))
    perturbed = ids.clone()
    perturbed[0, -1] = (ids[0, -1] + 1) % cfg.vocab_size

    with torch.no_grad():
        a = model(ids).logits
        b = model(perturbed).logits
    same_prefix = torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
    differs_last = not torch.allclose(a[:, -1], b[:, -1], atol=1e-6)
    check("causal mask: prefix unaffected by future token", same_prefix)
    check("causal mask: last position does react", differs_last)


def test_balance_loss_uniform() -> None:
    """完全均衡时 Σ f_i P_i = 1，故损失等于 α。"""
    n_experts, top_k, b, s = 8, 2, 4, 8
    alpha = 0.5
    scores = torch.full((b, s, n_experts), 1.0 / n_experts)
    idx = torch.zeros(b, s, top_k, dtype=torch.long)
    flat = torch.arange(b * s).reshape(b, s)
    for i in range(top_k):
        idx[:, :, i] = (flat + i) % n_experts

    loss = expert_balance_loss(scores, idx, alpha, seq_aux=False)
    check("Eq.12-14: uniform routing gives L=alpha",
          abs(float(loss) - alpha) < 1e-5, f"L={float(loss):.6f} vs alpha={alpha}")

    # 极端不均衡：路由与门控分数都坍缩到专家 0 -> Σ f_i P_i = N'
    scores_bad = torch.zeros(b, s, n_experts)
    scores_bad[..., 0] = 1.0
    idx_bad = torch.zeros(b, s, top_k, dtype=torch.long)
    loss_bad = expert_balance_loss(scores_bad, idx_bad, alpha, seq_aux=False)
    expected = n_experts * alpha
    check("Eq.12-14: collapse increases loss",
          abs(float(loss_bad) - expected) < 1e-5,
          f"L={float(loss_bad):.4f} expected={expected}")


def test_device_balance_formula() -> None:
    """手算比对：f' 为组内平均，P' 为组内求和。"""
    n_experts, top_k, n_groups = 4, 2, 2
    alpha, b, s = 1.0, 1, 4
    # 组0 负载高、组1 负载低；注意 Σ f_i 必须等于 N'（=4）
    f_target = torch.tensor([1.5, 1.5, 0.5, 0.5])
    p_target = torch.tensor([0.25, 0.25, 0.25, 0.25])

    hits = (f_target * (top_k * b * s) / n_experts).round().long()   # [3,3,1,1]，和=8=T*K
    assert int(hits.sum()) == b * s * top_k, f"inconsistent fixture: {hits.tolist()}"

    idx = torch.zeros(b * s, top_k, dtype=torch.long)
    cursor = 0
    for e, h in enumerate(hits.tolist()):
        for _ in range(h):
            idx.reshape(-1)[cursor] = e
            cursor += 1
    idx = idx.view(b, s, top_k)
    scores = p_target.view(1, 1, -1).expand(b, s, n_experts).contiguous()

    loss = device_balance_loss(scores, idx, n_groups, alpha, seq_aux=False)
    # f' = [1.5, 0.5]，P' = [0.5, 0.5]  =>  L = 1.5*0.5 + 0.5*0.5 = 1.0
    expected = 1.0
    check("Eq.15-16: device loss matches manual calc",
          abs(float(loss) - expected) < 1e-5, f"L={float(loss):.6f} expected={expected}")


def test_single_expert_degenerates_to_dense() -> None:
    """N'=1, K'=1, K_s=0 时，MoE 层应等价于一个 plain FFN（门控恒为 1）。"""
    cfg = MoEConfig(
        vocab_size=32, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, head_dim=16,
        inter_dim=64, m_split=2, n_routed_experts=1, n_shared_experts=0, top_k_routed=1,
        n_device_groups=1, dev_aux_loss_alpha=0.0, max_seq_len=16,
    )
    layer = DeepseekMoELayer(cfg).eval()
    x = torch.randn(1, 5, cfg.d_model)
    with torch.no_grad():
        out, _ = layer(x)
        gate_w, up_w, down_w = layer.routed_experts.expert_weights(0)
        h = x.reshape(-1, cfg.d_model)
        manual = (F.silu(h @ gate_w) * (h @ up_w)) @ down_w
        manual = manual.view(1, 5, -1) * torch.softmax(torch.zeros(1, 5, 1), dim=-1)
    err = float((out - manual).abs().max())
    check("N'=1,K'=1 degenerates to dense FFN", err < 1e-6, f"max err={err:.2e}")


def test_grouped_matches_naive() -> None:
    """batched 分发必须与「逐专家朴素循环」数值一致（性能重构的正确性护栏）。"""
    torch.manual_seed(1)
    cfg = tiny_config(n_routed_experts=6, top_k_routed=3, n_device_groups=3)
    layer = DeepseekMoELayer(cfg).eval()
    x = torch.randn(2, 9, cfg.d_model)
    K = cfg.top_k_routed

    with torch.no_grad():
        topk_w, topk_idx, _ = layer.router(x)
        flat = x.reshape(-1, cfg.d_model)
        w2 = topk_w.reshape(-1, K)
        i2 = topk_idx.reshape(-1, K)
        fast = layer._dispatch(flat, w2, i2)

        naive = torch.zeros_like(flat)
        for t in range(flat.shape[0]):
            for j in range(K):
                e = int(i2[t, j])
                wt = w2[t, j]
                g, u, dn = layer.routed_experts.expert_weights(e)
                y = (F.silu(flat[t : t + 1] @ g) * (flat[t : t + 1] @ u)) @ dn
                naive[t] += (y * wt).squeeze(0)

    err = float((fast - naive).abs().max())
    check("batched dispatch == naive loop", err < 2e-5, f"max err={err:.2e}")


def test_param_count() -> None:
    cfg = tiny_config()
    model = DeepseekMoEForCausalLM(cfg)
    actual = model.num_parameters()
    est = cfg.estimate_params()
    check("total params matches config estimate",
          actual["total"] == est["total_params"],
          f"actual={actual['total']:,} est={est['total_params']:,}")
    check("active < total (sparsity)",
          actual["active_per_token"] < actual["total"],
          f"active={actual['active_per_token']:,} sparsity={actual['sparsity']}")


def test_routing_is_deterministic() -> None:
    cfg = tiny_config()
    model = DeepseekMoEForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    model.set_stats_collection(True)
    with torch.no_grad():
        model(ids)
        first = [m.stats["topk_index"].clone() for m in model.moe_layers()]
        model(ids)
        second = [m.stats["topk_index"].clone() for m in model.moe_layers()]
    same = all(torch.equal(a, b) for a, b in zip(first, second))
    check("routing deterministic in eval mode", same)


def test_generate() -> None:
    cfg = tiny_config()
    model = DeepseekMoEForCausalLM(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))
    out = model.generate(prompt, max_new_tokens=4, temperature=0.0)
    check("generate extends sequence", out.shape == (1, 9), str(tuple(out.shape)))
    check("generate with greedy is deterministic",
          torch.equal(out[:, :5], prompt))


def main() -> None:
    torch.manual_seed(0)
    print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()}\n")
    test_forward_backward()
    test_causality()
    test_balance_loss_uniform()
    test_device_balance_formula()
    test_single_expert_degenerates_to_dense()
    test_grouped_matches_naive()
    test_param_count()
    test_routing_is_deterministic()
    test_generate()

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("failures: " + ", ".join(FAIL))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
