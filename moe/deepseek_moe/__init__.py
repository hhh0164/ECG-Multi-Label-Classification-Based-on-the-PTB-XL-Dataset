"""DeepSeekMoE 参考实现（arXiv:2401.06066）。

对外入口::

    from deepseek_moe import MoEConfig, DeepseekMoEForCausalLM
    cfg = MoEConfig()
    model = DeepseekMoEForCausalLM(cfg)
"""

from .config import MoEConfig
from .experts import SwiGLUExpert
from .moe_layer import DeepseekMoELayer
from .model import DeepseekMoEForCausalLM, MoEOutput
from .router import TopKRouter, device_balance_loss, expert_balance_loss

__all__ = [
    "MoEConfig",
    "DeepseekMoEForCausalLM",
    "MoEOutput",
    "DeepseekMoELayer",
    "TopKRouter",
    "SwiGLUExpert",
    "expert_balance_loss",
    "device_balance_loss",
]

__version__ = "0.1.0"
