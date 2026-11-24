"""最小的 LoRA 实现（不依赖 peft，避免改动固定版本的推理环境）。

只给语言模型部分的线性层加低秩旁路；视觉编码器保持冻结。lora_disabled() 上下文内旁路关闭，
得到的就是基座模型的输出（用于向基座蒸馏的锚定项，不需要第二份模型权重）。
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + (self.drop(x) @ self.A.to(x.dtype).t() @ self.B.to(x.dtype).t()) * self.scale
        return y


def add_lora(model: nn.Module, r: int = 16, alpha: float = 32.0, dropout: float = 0.05,
             scope: str = "language_model", targets=TARGETS) -> list[str]:
    for p in model.parameters():
        p.requires_grad_(False)
    names = []
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and child_name in targets and scope in full:
                setattr(mod, child_name, LoRALinear(child, r, alpha, dropout))
                names.append(full)
    return names


def lora_modules(model):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def lora_parameters(model):
    return [p for m in lora_modules(model) for p in (m.A, m.B)]


@contextmanager
def lora_disabled(model):
    mods = lora_modules(model)
    for m in mods:
        m.enabled = False
    try:
        yield
    finally:
        for m in mods:
            m.enabled = True


def lora_state_dict(model) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.endswith(".A") or k.endswith(".B")}


def save_lora(model, path: Path, meta: dict) -> None:
    torch.save({"state": lora_state_dict(model), "meta": meta}, path)


def load_lora(model, path: Path) -> dict:
    ck = torch.load(path, map_location="cpu")
    meta = ck["meta"]
    add_lora(model, r=meta["r"], alpha=meta["alpha"], dropout=0.0)
    missing = model.load_state_dict(ck["state"], strict=False)
    assert not [k for k in missing.unexpected_keys], missing.unexpected_keys
    loaded = {k for k in ck["state"]}
    assert all(k in dict(model.named_parameters()) or k in model.state_dict() for k in loaded)
    return meta
