import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

import torch
import torch.nn as nn


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "y", "on"):
            return True
        if lowered in ("0", "false", "no", "n", "off"):
            return False
    return bool(value)


def normalize_lora_target_modules(target_modules: Any) -> List[str]:
    if target_modules is None:
        return ["in_proj_x", "in_proj_z", "out_proj"]
    raw_items: List[str] = []
    if isinstance(target_modules, str):
        raw_items = [target_modules]
    elif isinstance(target_modules, Iterable):
        raw_items = [str(item) for item in target_modules]
    else:
        raw_items = [str(target_modules)]

    out: List[str] = []
    for item in raw_items:
        for token in item.split(","):
            token = token.strip()
            if token:
                out.append(token)
    return out


@dataclass
class LinearLoRAConfig:
    use_lora: bool = False
    lora_rank: int = 8
    lora_alpha: float = 8.0
    lora_dropout: float = 0.1
    lora_bias: str = "none"
    lora_target_modules: Any = "in_proj_x,in_proj_z,out_proj"

    @classmethod
    def from_dict(cls, cfg: Optional[Dict[str, Any]]) -> "LinearLoRAConfig":
        cfg = dict(cfg or {})
        if isinstance(cfg.get("lora"), dict):
            nested = dict(cfg["lora"])
            nested.update({key: value for key, value in cfg.items() if key != "lora"})
            cfg = nested

        if "r" in cfg and "lora_rank" not in cfg:
            cfg["lora_rank"] = cfg["r"]
        if "target_modules" in cfg and "lora_target_modules" not in cfg:
            cfg["lora_target_modules"] = cfg["target_modules"]
        if "bias" in cfg and "lora_bias" not in cfg:
            cfg["lora_bias"] = cfg["bias"]

        allowed = set(cls.__dataclass_fields__.keys())
        values = {key: cfg[key] for key in allowed if key in cfg}
        out = cls(**values)
        out.use_lora = _as_bool(out.use_lora)
        out.lora_rank = int(out.lora_rank)
        out.lora_alpha = float(out.lora_alpha)
        out.lora_dropout = float(out.lora_dropout)
        out.lora_bias = str(out.lora_bias).lower()
        out.lora_target_modules = normalize_lora_target_modules(out.lora_target_modules)

        if out.lora_rank <= 0:
            raise ValueError("lora_rank must be positive.")
        if not 0 <= out.lora_dropout <= 1:
            raise ValueError("lora_dropout must be in [0, 1].")
        if out.lora_bias != "none":
            raise ValueError("Only lora_bias='none' is supported for LoRA(inoutproj).")
        return out

    def to_dict(self) -> Dict[str, Any]:
        values = dict(self.__dict__)
        values["lora_target_modules"] = list(normalize_lora_target_modules(values.get("lora_target_modules")))
        return values


class LoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 8.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"LoRALinear can only wrap nn.Linear, got {type(base_layer)}")
        self.base_layer = base_layer
        self.rank = int(rank)
        self.lora_alpha = float(alpha)
        self.scaling = self.lora_alpha / self.rank
        self.lora_dropout = nn.Dropout(float(dropout))
        self.lora_A = nn.Linear(base_layer.in_features, self.rank, bias=False, device=base_layer.weight.device, dtype=base_layer.weight.dtype)
        self.lora_B = nn.Linear(self.rank, base_layer.out_features, bias=False, device=base_layer.weight.device, dtype=base_layer.weight.dtype)
        self.reset_lora_parameters()
        self.base_layer.requires_grad_(False)

    def reset_lora_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    @property
    def in_features(self) -> int:
        return self.base_layer.in_features

    @property
    def out_features(self) -> int:
        return self.base_layer.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_layer(x)
        update = self.lora_B(self.lora_A(self.lora_dropout(x)))
        return base + update.to(dtype=base.dtype) * self.scaling



PROJECTOR_TARGETS = ("in_proj_x", "in_proj_z", "out_proj")


def inject_lora_linear_adapters(model: nn.Module, config: LinearLoRAConfig) -> List[str]:
    """Add the original X/Z/Out LoRA only to PSCA-WR Mamba-1 models."""
    if not config.use_lora:
        return []
    from modules.mamba_peft import MambaPeft, MultiLinearLayer
    from modules.psca_wr import PSCAWRAdapter

    targets = normalize_lora_target_modules(config.lora_target_modules)
    if len(targets) != 3 or set(targets) != set(PROJECTOR_TARGETS):
        raise ValueError("Joint Projector LoRA requires exactly in_proj_x, in_proj_z, out_proj.")
    blocks = list(model.get_mamba_blocks()) if hasattr(model, "get_mamba_blocks") else []
    if not blocks or not all(isinstance(block, MambaPeft) for block in blocks):
        raise ValueError("Projector LoRA is supported only for Mamba-1 (MambaPeft).")
    if not any(isinstance(getattr(block, "psca_wr", None), PSCAWRAdapter) for block in blocks):
        raise ValueError("Projector LoRA requires PSCA-WR to be injected first.")
    for block in blocks:
        if block.use_fast_path:
            raise ValueError("Projector LoRA requires use_fast_path=False.")
        # Preserve the original joint experiment's split-layer/checkpoint layout.
        block.split_layers()
        if not isinstance(block.in_proj, MultiLinearLayer):
            raise RuntimeError("Mamba-1 input projection was not split.")
    resolved = []
    # Preserve original target-major initialization order.
    names = {id(module): name for name, module in model.named_modules()}
    for target in targets:
        for block in blocks:
            parent = block if target == "out_proj" else block.in_proj
            module = getattr(parent, target)
            if not isinstance(module, LoRALinear):
                setattr(parent, target, LoRALinear(module, rank=config.lora_rank,
                    alpha=config.lora_alpha, dropout=config.lora_dropout))
            resolved.append(f"{names[id(parent)]}.{target}".lstrip("."))
    model.use_lora = True
    model.lora_config = config.to_dict()
    model.lora_target_modules_resolved = resolved
    return resolved


def is_lora_param_name(name: str) -> bool:
    return name.endswith((".lora_A.weight", ".lora_B.weight"))


def print_lora_summary(model, config, targets):
    lora_params = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and is_lora_param_name(n))
    if not lora_params:
        raise RuntimeError("No trainable Projector LoRA parameters.")
    print(f"[Projector LoRA] {config.to_dict()}")
    print(f"[Projector LoRA] target_modules_resolved: {targets}")
    print(f"[Projector LoRA] trainable_params: {lora_params:,}")
