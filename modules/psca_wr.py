import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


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


@dataclass
class PSCAWRConfig:
    use_psca_wr: bool = False
    psca_rank: int = 8
    psca_alpha: float = 1.0
    psca_dropout: float = 0.0
    psca_target_modules: Any = "all"
    psca_init_zero: bool = True
    psca_projector_scale: float = 0.01
    psca_mamba2_condition_source: str = "x"
    psca_mamba2_bc_head_type: str = "lowrank"
    psca_mamba2_bc_rank: int = 8

    @classmethod
    def from_dict(cls, cfg: Optional[Dict[str, Any]]) -> "PSCAWRConfig":
        cfg = dict(cfg or {})
        if isinstance(cfg.get("psca"), dict):
            nested = dict(cfg["psca"])
            nested.update({key: value for key, value in cfg.items() if key != "psca"})
            cfg = nested

        method = str(cfg.get("method", "")).lower()
        if method in ("psca_wr", "psca-wr"):
            cfg["use_psca_wr"] = True

        allowed = set(cls.__dataclass_fields__.keys())
        values = {key: cfg[key] for key in allowed if key in cfg}
        out = cls(**values)
        out.use_psca_wr = _as_bool(out.use_psca_wr)
        out.psca_rank = int(out.psca_rank)
        out.psca_alpha = float(out.psca_alpha)
        out.psca_dropout = float(out.psca_dropout)
        out.psca_init_zero = _as_bool(out.psca_init_zero)
        out.psca_projector_scale = float(out.psca_projector_scale)
        out.psca_mamba2_condition_source = str(out.psca_mamba2_condition_source).strip().lower()
        out.psca_mamba2_bc_head_type = str(out.psca_mamba2_bc_head_type).strip().lower()
        out.psca_mamba2_bc_rank = int(out.psca_mamba2_bc_rank)

        if out.psca_rank <= 0:
            raise ValueError("psca_rank must be positive.")
        if out.psca_dropout < 0:
            raise ValueError("psca_dropout must be non-negative.")
        if not math.isfinite(out.psca_projector_scale) or out.psca_projector_scale <= 0:
            raise ValueError("psca_projector_scale must be finite and positive.")
        if out.psca_mamba2_condition_source not in ("x", "r"):
            raise ValueError("psca_mamba2_condition_source must be either 'x' or 'r'.")
        if out.psca_mamba2_bc_head_type not in ("dense", "lowrank"):
            raise ValueError("psca_mamba2_bc_head_type must be either 'dense' or 'lowrank'.")
        if out.psca_mamba2_bc_rank <= 0:
            raise ValueError("psca_mamba2_bc_rank must be positive.")
        return out

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


_SOT_KEYS = (
    "bias_type",
    "bias_init",
)


def is_psca_wr_config_dict(cfg: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(cfg, dict):
        return False
    if isinstance(cfg.get("psca"), dict) and is_psca_wr_config_dict(cfg.get("psca")):
        return True
    method = str(cfg.get("method", "")).lower()
    return bool(cfg.get("use_psca_wr", False)) or method in ("psca_wr", "psca-wr")


def validate_psca_wr_config_dict(cfg: Optional[Dict[str, Any]]) -> None:
    if not is_psca_wr_config_dict(cfg):
        return
    if str((cfg or {}).get("peft_type", "")).upper() == "SUFFIX_TUNING":
        raise ValueError("PSCA-WR must not use the SUFFIX_TUNING/SOT PEFT path.")
    forbidden = [key for key in _SOT_KEYS if cfg.get(key) not in (None, False)]
    if forbidden:
        raise ValueError(f"PSCA-WR config must not enable SOT/suffix fields: {forbidden}")


def merge_psca_wr_config(peft_cfg: Optional[Dict[str, Any]], overrides: Optional[Any] = None) -> PSCAWRConfig:
    cfg = dict(peft_cfg or {})
    if overrides is not None:
        for key in PSCAWRConfig.__dataclass_fields__:
            if hasattr(overrides, key):
                value = getattr(overrides, key)
                if value is not None:
                    cfg[key] = value
        method = str(getattr(overrides, "method", "")).lower()
        if method in ("psca_wr", "psca-wr"):
            cfg["use_psca_wr"] = True
    validate_psca_wr_config_dict(cfg)
    return PSCAWRConfig.from_dict(cfg)


class PSCAWRAdapter(nn.Module):
    def __init__(
        self,
        d_inner: int,
        d_state: int,
        rank: int = 8,
        alpha_scale: float = 1.0,
        dropout: float = 0.0,
        projector_scale: float = 1e-3,

        init_zero: bool = True,

        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.d_inner = int(d_inner)
        self.d_state = int(d_state)
        self.rank = int(rank)
        self.alpha_scale = float(alpha_scale)
        self.projector_scale = float(projector_scale)
        if not math.isfinite(self.projector_scale) or self.projector_scale <= 0:
            raise ValueError("projector_scale must be finite and positive.")


        self.psca_proj_down = nn.Linear(self.d_inner, self.rank, bias=False, device=device, dtype=dtype)
        self.psca_proj_up = nn.Linear(self.rank, self.d_inner, bias=False, device=device, dtype=dtype)
        self.psca_down = nn.Linear(self.d_inner, self.rank, bias=False, device=device, dtype=dtype)
        self.psca_up = nn.Linear(self.rank, self.d_inner, bias=False, device=device, dtype=dtype)
        self.psca_B = nn.Linear(self.d_inner, self.d_state, bias=False, device=device, dtype=dtype)
        self.psca_C = nn.Linear(self.d_inner, self.d_state, bias=False, device=device, dtype=dtype)
        self.psca_alpha = nn.Parameter(torch.ones(1, device=device, dtype=dtype) * 1e-3)

        self.dropout = nn.Dropout(float(dropout))


        self.reset_parameters(init_zero=bool(init_zero))


    def reset_parameters(self, init_zero: bool = True) -> None:
        nn.init.kaiming_uniform_(self.psca_proj_down.weight, a=math.sqrt(5))
        if self.psca_proj_down.bias is not None:
            nn.init.zeros_(self.psca_proj_down.bias)
        nn.init.kaiming_uniform_(self.psca_proj_up.weight, a=math.sqrt(5))
        if self.psca_proj_up.bias is not None:
            nn.init.zeros_(self.psca_proj_up.bias)
        nn.init.kaiming_uniform_(self.psca_down.weight, a=math.sqrt(5))
        if self.psca_down.bias is not None:
            nn.init.zeros_(self.psca_down.bias)
        nn.init.kaiming_uniform_(self.psca_up.weight, a=math.sqrt(5))
        if self.psca_up.bias is not None:
            nn.init.zeros_(self.psca_up.bias)
        if init_zero:
            nn.init.zeros_(self.psca_B.weight)
            if self.psca_B.bias is not None:
                nn.init.zeros_(self.psca_B.bias)
            nn.init.zeros_(self.psca_C.weight)
            if self.psca_C.bias is not None:
                nn.init.zeros_(self.psca_C.bias)

            self.psca_alpha.data.fill_(1e-3)
        else:
            nn.init.xavier_uniform_(self.psca_B.weight)
            nn.init.xavier_uniform_(self.psca_C.weight)

            self.psca_alpha.data.fill_(1.0)

    def compute_delta_u(self, v_bld: torch.Tensor) -> torch.Tensor:
        if v_bld.ndim != 3 or v_bld.shape[-1] != self.d_inner:
            raise RuntimeError(f"PSCA-WR expected projector input [B,L,{self.d_inner}], got {tuple(v_bld.shape)}")


        proj = self.psca_proj_down(v_bld)
        proj = self.dropout(F.silu(proj))
        return self.psca_proj_up(proj)

    def compute_gate(self, delta_u: torch.Tensor) -> torch.Tensor:
        if delta_u.ndim != 3 or delta_u.shape[-1] != self.d_inner:
            raise RuntimeError(f"PSCA-WR expected delta_u [B,L,{self.d_inner}], got {tuple(delta_u.shape)}")


        hidden = self.psca_down(delta_u)
        hidden = self.dropout(F.silu(hidden))
        return torch.sigmoid(self.psca_up(hidden))

    def _layout_update(self, update_bld: torch.Tensor, target: torch.Tensor, layout: str) -> torch.Tensor:
        layout = layout.lower()
        update_bld = update_bld.to(dtype=target.dtype, device=target.device)
        if layout == "bdl":
            update = update_bld.transpose(1, 2)
        elif layout == "bd":
            update = update_bld[:, -1, :]
        elif layout == "bld":
            update = update_bld
        else:
            raise RuntimeError(f"Unknown PSCA layout: {layout}")
        if update.shape != target.shape:
            raise RuntimeError(
                f"PSCA projector residual shape mismatch: update {tuple(update.shape)}, target {tuple(target.shape)}"
            )
        return update.contiguous()

    def apply_projector_residual(self, x: torch.Tensor, delta_u: torch.Tensor, layout: str) -> torch.Tensor:
        update = self._layout_update(delta_u, x, layout)
        return (x + self.projector_scale * update).contiguous()

    def _match_update_to_bc(self, update_bln: torch.Tensor, target: torch.Tensor, name: str) -> torch.Tensor:
        update_bln = update_bln.to(dtype=target.dtype, device=target.device)
        if target.ndim == 2:
            if update_bln.shape[1] != 1:
                update_bln = update_bln[:, -1:, :]
            if update_bln.shape[-1] != target.shape[-1]:
                raise RuntimeError(
                    f"PSCA-WR {name} step update dim mismatch: got {tuple(update_bln.shape)}, "
                    f"target {tuple(target.shape)}"
                )
            return update_bln.squeeze(1).contiguous()

        if target.ndim == 3:
            if target.shape[1] == self.d_state:
                update = update_bln.transpose(1, 2)
                if update.shape[-1] != target.shape[-1]:
                    if update.shape[-1] == 1:
                        update = update.expand(-1, -1, target.shape[-1])
                    else:
                        raise RuntimeError(
                            f"PSCA-WR {name} sequence length mismatch: got {tuple(update.shape)}, "
                            f"target {tuple(target.shape)}"
                        )
                return update.contiguous()

            if target.shape[-1] == self.d_state:
                if update_bln.shape[1] != 1:
                    update_bln = update_bln[:, -1:, :]
                update = update_bln.squeeze(1).unsqueeze(1)
                return update.expand(-1, target.shape[1], -1).contiguous()

        if target.ndim == 4:
            update = update_bln.transpose(1, 2).unsqueeze(1)
            if update.shape[-1] != target.shape[-1]:
                if update.shape[-1] == 1:
                    update = update.expand(-1, -1, -1, target.shape[-1])
                else:
                    raise RuntimeError(
                        f"PSCA-WR {name} 4D sequence length mismatch: got {tuple(update.shape)}, "
                        f"target {tuple(target.shape)}"
                    )
            if update.shape[1] != target.shape[1]:
                update = update.expand(-1, target.shape[1], -1, -1)
            return update.contiguous()

        raise RuntimeError(f"PSCA-WR cannot adapt {name} with shape {tuple(target.shape)}")

    def _alpha_for(self, target: torch.Tensor) -> torch.Tensor:
        return (self.psca_alpha * self.alpha_scale).to(dtype=target.dtype, device=target.device)

    def adapt_bc(
        self,
        B: torch.Tensor,
        C: torch.Tensor,
        v_bld: torch.Tensor,
        delta_u: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if delta_u is None:
            delta_u = self.compute_delta_u(v_bld)
        if gate is None:
            gate = self.compute_gate(delta_u)

        delta_B = self.psca_B(gate)
        delta_C = self.psca_C(gate)
        B = B + self._alpha_for(B) * self._match_update_to_bc(delta_B, B, "B")
        C = C + self._alpha_for(C) * self._match_update_to_bc(delta_C, C, "C")

        return B.contiguous(), C.contiguous()

class PSCAWRForMamba2(nn.Module):
    def __init__(
        self,
        d_inner: int,
        d_state: int,
        ngroups: int = 1,
        rank: int = 8,
        alpha_scale: float = 1.0,
        dropout: float = 0.0,
        projector_scale: float = 1e-3,

        init_zero: bool = True,

        device=None,
        dtype=None,
        d_model: Optional[int] = None,
        condition_source: str = "x",
        bc_head_type: str = "lowrank",
        bc_rank: int = 8,
    ) -> None:
        super().__init__()
        self.d_inner = int(d_inner)
        self.d_state = int(d_state)
        self.d_model = None if d_model is None else int(d_model)
        self.ngroups = int(ngroups)
        self.d_state_eff = self.ngroups * self.d_state
        self.rank = int(rank)
        self.alpha_scale = float(alpha_scale)
        self.projector_scale = float(projector_scale)
        if not math.isfinite(self.projector_scale) or self.projector_scale <= 0:
            raise ValueError("projector_scale must be finite and positive.")


        self.condition_source = str(condition_source).strip().lower()
        if self.condition_source not in ("x", "r"):
            raise ValueError("condition_source must be either 'x' or 'r'.")
        if self.condition_source == "r" and self.d_model is None:
            raise ValueError("d_model is required for r-conditioned Mamba-2 PSCA-WR.")
        self.bc_head_type = str(bc_head_type).strip().lower()
        if self.bc_head_type not in ("dense", "lowrank"):
            raise ValueError("bc_head_type must be either 'dense' or 'lowrank'.")
        self.bc_rank = int(bc_rank)
        if self.bc_rank <= 0:
            raise ValueError("bc_rank must be positive.")

        condition_dim = self.d_inner if self.condition_source == "x" else self.d_model
        self.condition_dim = int(condition_dim)
        self.psca_proj_down = nn.Linear(self.condition_dim, self.rank, bias=False, device=device, dtype=dtype)
        self.psca_proj_up = nn.Linear(self.rank, self.d_inner, bias=False, device=device, dtype=dtype)
        self.psca_down = nn.Linear(self.d_inner, self.rank, bias=False, device=device, dtype=dtype)
        self.psca_up = nn.Linear(self.rank, self.d_inner, bias=False, device=device, dtype=dtype)
        if self.bc_head_type == "dense":
            self.psca_B = nn.Linear(self.d_inner, self.d_state_eff, bias=False, device=device, dtype=dtype)
            self.psca_C = nn.Linear(self.d_inner, self.d_state_eff, bias=False, device=device, dtype=dtype)
            self.psca_B_down = None
            self.psca_B_up = None
            self.psca_C_down = None
            self.psca_C_up = None
        else:
            self.psca_B_down = nn.Linear(self.d_inner, self.bc_rank, bias=False, device=device, dtype=dtype)
            self.psca_B_up = nn.Linear(self.bc_rank, self.d_state_eff, bias=False, device=device, dtype=dtype)
            self.psca_C_down = nn.Linear(self.d_inner, self.bc_rank, bias=False, device=device, dtype=dtype)
            self.psca_C_up = nn.Linear(self.bc_rank, self.d_state_eff, bias=False, device=device, dtype=dtype)
        self.psca_alpha = nn.Parameter(torch.ones(1, device=device, dtype=dtype) * 1e-3)

        self.dropout = nn.Dropout(float(dropout))


        self.reset_parameters(init_zero=bool(init_zero))


    def _bc_modules(self, branch: str) -> tuple[nn.Module, ...]:
        branch = branch.lower()
        if branch not in ("b", "c"):
            raise ValueError("branch must be 'b' or 'c'.")
        prefix = "psca_B" if branch == "b" else "psca_C"
        if self.bc_head_type == "dense":
            return (getattr(self, prefix),)
        return (getattr(self, f"{prefix}_down"), getattr(self, f"{prefix}_up"))

    def bc_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for branch in ("b", "c")
            for module in self._bc_modules(branch)
            for parameter in module.parameters()
        )

    def _compute_bc_update(self, gate: torch.Tensor, branch: str) -> torch.Tensor:
        modules = self._bc_modules(branch)
        if self.bc_head_type == "dense":
            return modules[0](gate)
        down, up = modules
        hidden = F.silu(down(gate))
        return up(hidden)
    def reset_parameters(self, init_zero: bool = True) -> None:
        nn.init.kaiming_uniform_(self.psca_proj_down.weight, a=math.sqrt(5))
        if self.psca_proj_down.bias is not None:
            nn.init.zeros_(self.psca_proj_down.bias)
        nn.init.kaiming_uniform_(self.psca_proj_up.weight, a=math.sqrt(5))
        if self.psca_proj_up.bias is not None:
            nn.init.zeros_(self.psca_proj_up.bias)
        nn.init.kaiming_uniform_(self.psca_down.weight, a=math.sqrt(5))
        if self.psca_down.bias is not None:
            nn.init.zeros_(self.psca_down.bias)
        nn.init.kaiming_uniform_(self.psca_up.weight, a=math.sqrt(5))
        if self.psca_up.bias is not None:
            nn.init.zeros_(self.psca_up.bias)
        if self.bc_head_type == "dense":
            if init_zero:
                nn.init.zeros_(self.psca_B.weight)
                nn.init.zeros_(self.psca_C.weight)
            else:
                nn.init.xavier_uniform_(self.psca_B.weight)
                nn.init.xavier_uniform_(self.psca_C.weight)
        else:
            nn.init.kaiming_uniform_(self.psca_B_down.weight, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.psca_C_down.weight, a=math.sqrt(5))
            if init_zero:
                nn.init.zeros_(self.psca_B_up.weight)
                nn.init.zeros_(self.psca_C_up.weight)
            else:
                nn.init.xavier_uniform_(self.psca_B_up.weight)
                nn.init.xavier_uniform_(self.psca_C_up.weight)
        if init_zero:

            self.psca_alpha.data.fill_(1e-3)
        else:

            self.psca_alpha.data.fill_(1.0)

    def forward(
        self,
        x: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        *,
        r: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_shape = x.shape
        B_shape = B.shape
        C_shape = C.shape

        if x.ndim == 4:
            x_flat = x.reshape(x_shape[0], x_shape[1], -1)
        elif x.ndim == 3:
            x_flat = x
        else:
            raise RuntimeError(f"Mamba-2 PSCA-WR expected x as 3D or 4D, got {tuple(x.shape)}")
        if x_flat.shape[-1] != self.d_inner:
            raise RuntimeError(
                f"Mamba-2 PSCA-WR expected flattened x dim {self.d_inner}, got {tuple(x_flat.shape)}"
            )

        if self.condition_source == "r":
            if r is None:
                raise RuntimeError("r-conditioned Mamba-2 PSCA-WR requires the original block input r.")
            if r.ndim != 3 or r.shape[-1] != self.condition_dim:
                raise RuntimeError(
                    f"r-conditioned Mamba-2 PSCA-WR expected r [B,L,{self.condition_dim}], got {tuple(r.shape)}"
                )
            if r.shape[:2] != x_flat.shape[:2]:
                raise RuntimeError(
                    f"r-conditioned Mamba-2 PSCA-WR batch/sequence mismatch: "
                    f"r={tuple(r.shape)}, x={tuple(x_flat.shape)}"
                )
            condition = r
        else:
            condition = x_flat

        proj = self.psca_proj_down(condition)
        proj = self.dropout(F.silu(proj))
        delta_u = self.psca_proj_up(proj)
        x_flat_new = x_flat + self.projector_scale * delta_u

        if x.ndim == 4:
            x_new = x_flat_new.reshape(x_shape)
        else:
            x_new = x_flat_new

        hidden = self.psca_down(delta_u)
        hidden = self.dropout(F.silu(hidden))
        gate = torch.sigmoid(self.psca_up(hidden))

        alpha = (self.psca_alpha * self.alpha_scale).to(dtype=x.dtype, device=x.device)
        if B.ndim == 4:
            B_flat = B.reshape(B_shape[0], B_shape[1], -1)
        elif B.ndim == 3:
            B_flat = B
        else:
            raise RuntimeError(f"Mamba-2 PSCA-WR expected B as 3D or 4D, got {tuple(B.shape)}")

        if C.ndim == 4:
            C_flat = C.reshape(C_shape[0], C_shape[1], -1)
        elif C.ndim == 3:
            C_flat = C
        else:
            raise RuntimeError(f"Mamba-2 PSCA-WR expected C as 3D or 4D, got {tuple(C.shape)}")

        if B_flat.shape != (*x_flat.shape[:2], self.d_state_eff):
            raise RuntimeError(
                f"Mamba-2 PSCA-WR expected flattened B [B,L,{self.d_state_eff}], got {tuple(B_flat.shape)}"
            )
        if C_flat.shape != (*x_flat.shape[:2], self.d_state_eff):
            raise RuntimeError(
                f"Mamba-2 PSCA-WR expected flattened C [B,L,{self.d_state_eff}], got {tuple(C_flat.shape)}"
            )

        delta_B = self._compute_bc_update(gate, "b")
        B_flat_new = B_flat + alpha * delta_B
        delta_C = self._compute_bc_update(gate, "c")
        C_flat_new = C_flat + alpha * delta_C

        if B.ndim == 4:
            B_new = B_flat_new.reshape(B_shape)
        else:
            B_new = B_flat_new

        if C.ndim == 4:
            C_new = C_flat_new.reshape(C_shape)
        else:
            C_new = C_flat_new

        return x_new.contiguous(), B_new.contiguous(), C_new.contiguous()


class PSCAWRMamba2Wrapper:
    def __init__(self, original_forward, block):
        self.original_forward = original_forward
        self.block = block

    def __call__(self, u, *args, **kwargs):
        import sys
        r = u
        kwargs.pop("attention_mask", None)
        psca_wr = getattr(self.block, "psca_wr", None)
        if psca_wr is None or not getattr(self.block, "use_psca_wr", True):

            return self.original_forward(u, *args, **kwargs)

        target_mods = []
        if 'mamba_ssm.modules.mamba2' in sys.modules:
            target_mods.append(sys.modules['mamba_ssm.modules.mamba2'])
        if 'mamba_ssm.modules.mamba2_simple' in sys.modules:
            target_mods.append(sys.modules['mamba_ssm.modules.mamba2_simple'])

        orig_chunk_scans = {}
        orig_state_updates = {}
        adapter_calls = 0

        def make_wrapped_chunk_scan(orig_fn):
            def wrapped_chunk_scan(x, dt, A, B, C, *scan_args, **scan_kwargs):
                nonlocal adapter_calls
                adapter_calls += 1
                if getattr(psca_wr, "condition_source", "x") == "r":
                    x, B, C = psca_wr(x, B, C, r=r)
                else:
                    x, B, C = psca_wr(x, B, C)
                return orig_fn(x, dt, A, B, C, *scan_args, **scan_kwargs)

            return wrapped_chunk_scan

        def make_wrapped_state_update(orig_fn):
            def wrapped_state_update(ssm_state, x, dt, A, B, C, D, *state_args, **state_kwargs):
                nonlocal adapter_calls
                adapter_calls += 1
                if x.ndim != 3 or B.ndim != 3 or C.ndim != 3:
                    raise RuntimeError(
                        "PSCA-WR Mamba-2 recurrent path expected x=(B,H,P), B/C=(B,G,N), "
                        f"got x={tuple(x.shape)} B={tuple(B.shape)} C={tuple(C.shape)}"
                    )

                x_seq = x.unsqueeze(1)
                B_seq = B.unsqueeze(1)
                C_seq = C.unsqueeze(1)
                if getattr(psca_wr, "condition_source", "x") == "r":
                    x_seq, B_seq, C_seq = psca_wr(x_seq, B_seq, C_seq, r=r)
                else:
                    x_seq, B_seq, C_seq = psca_wr(x_seq, B_seq, C_seq)

                return orig_fn(
                    ssm_state,
                    x_seq.squeeze(1),
                    dt,
                    A,
                    B_seq.squeeze(1),
                    C_seq.squeeze(1),
                    D,
                    *state_args,
                    **state_kwargs,
                )

            return wrapped_state_update

        # Force disable fused/mem-efficient path to enter the explicit chunk scan path
        orig_mem_eff = getattr(self.block, "use_mem_eff_path", True)
        self.block.use_mem_eff_path = False

        try:
            for mod in target_mods:
                if hasattr(mod, "mamba_chunk_scan_combined"):
                    orig_chunk_scans[mod] = mod.mamba_chunk_scan_combined
                    mod.mamba_chunk_scan_combined = make_wrapped_chunk_scan(orig_chunk_scans[mod])
                if getattr(mod, "selective_state_update", None) is not None:
                    orig_state_updates[mod] = mod.selective_state_update
                    mod.selective_state_update = make_wrapped_state_update(orig_state_updates[mod])

            output = self.original_forward(u, *args, **kwargs)
            if adapter_calls != 1:
                raise RuntimeError(f"Mamba-2 PSCA-WR must be applied exactly once per mixer forward; got {adapter_calls}.")
            return output
        finally:
            # Restore parameter and function states
            self.block.use_mem_eff_path = orig_mem_eff
            for mod, fn in orig_chunk_scans.items():
                mod.mamba_chunk_scan_combined = fn
            for mod, fn in orig_state_updates.items():
                mod.selective_state_update = fn


def _find_mamba_blocks(model: nn.Module) -> List[nn.Module]:
    candidate = model
    while hasattr(candidate, "module"):
        candidate = candidate.module

    for obj in (candidate, getattr(candidate, "model", None), getattr(candidate, "base_model", None)):
        if obj is not None and hasattr(obj, "get_mamba_blocks"):
            return list(obj.get_mamba_blocks())

    blocks = []
    for module in candidate.modules():
        class_name = module.__class__.__name__
        if all(hasattr(module, attr) for attr in ("d_inner", "d_state", "conv1d", "x_proj", "dt_proj")):
            blocks.append(module)
        elif "Mamba2" in class_name or class_name == "MambaMixer2" or (
            all(hasattr(module, attr) for attr in ("d_inner", "d_state", "conv1d", "in_proj", "nheads", "headdim"))
        ):
            blocks.append(module)
    return blocks


def _resolve_target_modules(target_modules: Any, num_layers: int) -> List[int]:
    if target_modules is None or target_modules == "all":
        return list(range(num_layers))
    if isinstance(target_modules, str):
        value = target_modules.strip().lower()
        if value in ("all", "mamba2_ssd"):
            return list(range(num_layers))
        raw = [item.strip() for item in value.split(",") if item.strip()]
        layers = [int(item) for item in raw]
    elif isinstance(target_modules, Iterable):
        values = list(target_modules)
        if len(values) == 1 and str(values[0]).strip().lower() in ("all", "mamba2_ssd"):
            return list(range(num_layers))
        layers = [int(item) for item in values]
    else:
        layers = [int(target_modules)]

    invalid = [layer for layer in layers if layer < 0 or layer >= num_layers]
    if invalid:
        raise ValueError(f"Invalid PSCA-WR target layer(s) {invalid}; model has {num_layers} layers.")
    return sorted(set(layers))


def inject_psca_wr_adapters(model: nn.Module, config: PSCAWRConfig | Dict[str, Any] | SimpleNamespace) -> List[int]:
    if not isinstance(config, PSCAWRConfig):
        if isinstance(config, SimpleNamespace):
            config = merge_psca_wr_config(None, config)
        else:
            config = PSCAWRConfig.from_dict(dict(config))
    if not config.use_psca_wr:
        return []

    blocks = _find_mamba_blocks(model)
    if not blocks:
        raise RuntimeError("Could not find Mamba blocks for PSCA-WR injection.")

    target_layers = _resolve_target_modules(config.psca_target_modules, len(blocks))
    for layer_idx in target_layers:
        block = blocks[layer_idx]
        ref = block.conv1d.weight if hasattr(block, "conv1d") else next(block.parameters())

        is_mamba2 = not hasattr(block, "x_proj")
        if is_mamba2:
            ngroups = getattr(block, "ngroups", getattr(block, "n_groups", 1))
            d_model = getattr(block, "d_model", None)
            if d_model is None and hasattr(block, "in_proj"):
                d_model = getattr(block.in_proj, "in_features", None)
            if config.psca_mamba2_condition_source == "r" and d_model is None:
                raise RuntimeError(
                    f"Could not resolve d_model for r-conditioned Mamba-2 block at layer {layer_idx}."
                )
            block.psca_wr = PSCAWRForMamba2(
                d_inner=block.d_inner,
                d_state=block.d_state,
                d_model=d_model,
                ngroups=ngroups,
                rank=config.psca_rank,
                alpha_scale=config.psca_alpha,
                dropout=config.psca_dropout,
                projector_scale=config.psca_projector_scale,

                init_zero=config.psca_init_zero,

                condition_source=config.psca_mamba2_condition_source,
                bc_head_type=config.psca_mamba2_bc_head_type,
                bc_rank=config.psca_mamba2_bc_rank,
                device=ref.device,
                dtype=ref.dtype,
            )
            if not hasattr(block, "_original_forward"):
                block._original_forward = block.forward
                block.forward = PSCAWRMamba2Wrapper(block._original_forward, block)
        else:
            block.psca_wr = PSCAWRAdapter(
                d_inner=block.d_inner,
                d_state=block.d_state,
                rank=config.psca_rank,
                alpha_scale=config.psca_alpha,
                dropout=config.psca_dropout,
                projector_scale=config.psca_projector_scale,

                init_zero=config.psca_init_zero,

                device=ref.device,
                dtype=ref.dtype,
            )

    setattr(model, "use_psca_wr", True)
    setattr(model, "psca_wr_config", config.to_dict())
    setattr(model, "psca_wr_target_layers", target_layers)
    return target_layers


def iter_psca_wr_adapters(model: nn.Module):
    for module in model.modules():
        if isinstance(module, (PSCAWRAdapter, PSCAWRForMamba2)):
            yield module


def has_psca_wr_adapters(model: nn.Module) -> bool:
    return any(True for _ in iter_psca_wr_adapters(model))


def _is_small_classifier_param(name: str) -> bool:
    lowered = name.lower()
    if "lm_head" in lowered or "embedding" in lowered:
        return False
    return any(token in lowered for token in ("classifier", "classification_head", "score", "predictor"))


def mark_only_psca_wr_as_trainable(
    model: nn.Module,
    train_classifier: bool = True,
    train_lora: bool = False,
) -> None:
    for _, param in model.named_parameters():
        param.requires_grad = False

    for name, param in model.named_parameters():
        lowered = name.lower()
        if ".psca_wr." in lowered or "psca_" in lowered:
            param.requires_grad = True
        elif train_lora and name.endswith((".lora_A.weight", ".lora_B.weight")):
            param.requires_grad = True
        elif train_classifier and _is_small_classifier_param(name):
            param.requires_grad = True

    freeze_lm_head_weight_for_psca_wr(model)


def freeze_lm_head_weight_for_psca_wr(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if name.endswith("lm_head.weight") and param.requires_grad:
            print("[PSCA-WR][warning] lm_head.weight was trainable; freezing it to avoid full LM-head tuning.")
            param.requires_grad = False


def print_psca_wr_summary(model: nn.Module, config: PSCAWRConfig, target_layers: List[int]) -> None:
    adapters = list(iter_psca_wr_adapters(model))
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio = trainable_params / total_params if total_params > 0 else 0.0

    mamba1_count = sum(1 for a in adapters if isinstance(a, PSCAWRAdapter))
    mamba2_count = sum(1 for a in adapters if isinstance(a, PSCAWRForMamba2))


    print("==== PSCA-WR Config ====")
    print(f"use_psca_wr: {config.use_psca_wr}")
    print(f"psca_rank: {config.psca_rank}")
    print(f"psca_alpha: {config.psca_alpha}")
    print(f"projector_scale: {config.psca_projector_scale}")
    print(f"mamba2_condition_source: {config.psca_mamba2_condition_source}")
    print(f"mamba2_bc_head_type: {config.psca_mamba2_bc_head_type}")
    print(f"mamba2_bc_rank: {config.psca_mamba2_bc_rank}")
    if mamba2_count > 0:
        active_bc_params = sum(
            adapter.bc_parameter_count()
            for adapter in adapters
            if isinstance(adapter, PSCAWRForMamba2)
        )
        print(f"Mamba-2 B/C params: {active_bc_params:,}")
    print(f"target_layers_resolved: {target_layers}")
    print(f"adapter_count: {len(adapters)}")
    print(f"Mamba-1 blocks injected: {mamba1_count}")
    print(f"Mamba-2 blocks injected: {mamba2_count}")
    print(f"trainable_params: {trainable_params:,}")
    print(f"trainable_ratio: {ratio:.6%}")
    print("========================")
    print("PSCA-WR trainable parameter names: (skipped for speed)")
    #     for name, param in model.named_parameters():
    #         if param.requires_grad:
    #             print(f"  {name}: shape={tuple(param.shape)}, params={param.numel():,}")
