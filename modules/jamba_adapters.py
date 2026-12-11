from types import MethodType, SimpleNamespace
from typing import List

import torch
import torch.nn as nn

from modules.psca_wr import PSCAWRAdapter, PSCAWRConfig, merge_psca_wr_config


def _is_jamba_mamba_mixer(module: nn.Module) -> bool:
    return (
        module.__class__.__name__ == "JambaMambaMixer"
        and hasattr(module, "x_proj")
        and hasattr(module, "dt_proj")
        and hasattr(module, "A_log")
        and hasattr(module, "D")
        and hasattr(module, "out_proj")
        and hasattr(module, "conv1d")
    )


def iter_jamba_mamba_mixers(model: nn.Module):
    for module in model.modules():
        if _is_jamba_mamba_mixer(module):
            yield module


def _adapter_device_dtype(ref: torch.Tensor):
    device = ref.device
    if device.type == "meta":
        device = torch.device("cpu")
    dtype = ref.dtype
    if not (dtype.is_floating_point or dtype.is_complex):
        # bitsandbytes Params4bit exposes its packed storage as uint8.  New
        # trainable adapter tensors must use the model's compute precision,
        # never that packed storage dtype.  All formal quantized Jamba runs in
        # this project use BF16 computation.
        dtype = getattr(ref, "compute_dtype", None)
        if dtype is None or not (dtype.is_floating_point or dtype.is_complex):
            dtype = torch.bfloat16
    return device, dtype


def _move_adapter_to_tensor(module: nn.Module, tensor: torch.Tensor) -> None:
    for param in module.parameters():
        if param.device != tensor.device or param.dtype != tensor.dtype:
            module.to(device=tensor.device, dtype=tensor.dtype)
            return


def _patch_jamba_mixer_slow_forward(mixer: nn.Module) -> None:
    if getattr(mixer, "_jamba_adapters_slow_forward_patched", False):
        return
    mixer._jamba_adapters_original_slow_forward = mixer.slow_forward
    mixer._jamba_adapters_original_cuda_kernels_forward = mixer.cuda_kernels_forward

    def slow_forward_with_jamba_adapters(self, input_states, cache_params=None, attention_mask=None):
        batch_size, seq_len, _ = input_states.shape
        dtype = input_states.dtype

        projected_states = self.in_proj(input_states).transpose(1, 2)
        hidden_states, gate = projected_states.chunk(2, dim=1)

        if attention_mask is not None:
            hidden_states = hidden_states * attention_mask.unsqueeze(1)

        use_cache = cache_params is not None
        if use_cache and cache_params.ssm_states[self.layer_idx].shape[0] == batch_size:
            if self.training:
                ssm_state = cache_params.ssm_states[self.layer_idx].clone()
            else:
                ssm_state = cache_params.ssm_states[self.layer_idx]
            ssm_state = ssm_state.to(hidden_states.device)

            if (
                cache_params.has_previous_state
                and seq_len == 1
                and cache_params.conv_states[self.layer_idx].shape[0] == batch_size
            ):
                conv_state = cache_params.conv_states[self.layer_idx]
                conv_state = torch.roll(conv_state, shifts=-1, dims=-1)
                conv_state[:, :, -1] = hidden_states[:, :, 0]
                cache_params.conv_states[self.layer_idx] = conv_state
                hidden_states = torch.sum(conv_state * self.conv1d.weight[:, 0, :], dim=-1)
                if self.use_conv_bias:
                    hidden_states += self.conv1d.bias
                hidden_states = self.act(hidden_states).to(dtype).unsqueeze(-1)
            else:
                conv_state = nn.functional.pad(hidden_states, (self.conv_kernel_size - hidden_states.shape[-1], 0))
                cache_params.conv_states[self.layer_idx] = conv_state
                hidden_states = self.act(self.conv1d(hidden_states)[..., :seq_len])
        else:
            expanded_state_size = self.ssm_state_size
            ssm_state = torch.zeros(
                (batch_size, self.intermediate_size, expanded_state_size),
                device=hidden_states.device,
                dtype=dtype,
            )
            hidden_states = self.act(self.conv1d(hidden_states)[..., :seq_len])

        if attention_mask is not None:
            hidden_states = hidden_states * attention_mask.unsqueeze(1)

        ssm_parameters = self.x_proj(hidden_states.transpose(1, 2))
        time_step, B, C = torch.split(
            ssm_parameters,
            [self.time_step_rank, self.ssm_state_size, self.ssm_state_size],
            dim=-1,
        )

        time_step = self.dt_layernorm(time_step)
        B = self.b_layernorm(B)
        C = self.c_layernorm(C)

        psca_wr = getattr(self, "psca_wr", None)
        if psca_wr is not None and getattr(self, "use_psca_wr", True):
            _move_adapter_to_tensor(psca_wr, hidden_states)
            psca_source = hidden_states.transpose(1, 2).contiguous()
            psca_delta_u = psca_wr.compute_delta_u(psca_source)
            psca_gate = psca_wr.compute_gate(psca_delta_u)
            hidden_states = psca_wr.apply_projector_residual(hidden_states, psca_delta_u, layout="bdl")
            b_bnl = B.transpose(1, 2).contiguous()
            c_bnl = C.transpose(1, 2).contiguous()
            b_bnl, c_bnl = psca_wr.adapt_bc(b_bnl, c_bnl, psca_source, delta_u=psca_delta_u, gate=psca_gate)
            B = b_bnl.transpose(1, 2).contiguous()
            C = c_bnl.transpose(1, 2).contiguous()

        discrete_time_step = self.dt_proj(time_step)
        discrete_time_step = nn.functional.softplus(discrete_time_step).transpose(1, 2)

        A_log = self.A_log
        A = -torch.exp(A_log.float())
        discrete_A = torch.exp(A[None, :, None, :] * discrete_time_step[:, :, :, None])
        discrete_B = discrete_time_step[:, :, :, None] * B[:, None, :, :].float()
        deltaB_u = discrete_B * hidden_states[:, :, :, None].float()

        scan_outputs = []
        for i in range(seq_len):
            ssm_state = discrete_A[:, :, i, :] * ssm_state + deltaB_u[:, :, i, :]
            scan_output = torch.matmul(ssm_state.to(dtype), C[:, i, :].unsqueeze(-1))
            scan_outputs.append(scan_output[:, :, 0])
        scan_output = torch.stack(scan_outputs, dim=-1)
        scan_output = scan_output + (hidden_states * self.D[None, :, None])
        scan_output = scan_output * self.act(gate)


        if use_cache:
            cache_params.ssm_states[self.layer_idx] = ssm_state

        output = self.out_proj(scan_output.transpose(1, 2))
        return output

    mixer.slow_forward = MethodType(slow_forward_with_jamba_adapters, mixer)

    def cuda_kernels_forward_with_jamba_adapters(self, hidden_states, cache_params=None, attention_mask=None):
        from transformers.models.jamba import modeling_jamba as jamba_mod

        batch_size, seq_len, _ = hidden_states.shape
        use_precomputed_states = (
            cache_params is not None
            and cache_params.has_previous_state
            and seq_len == 1
            and cache_params.conv_states[self.layer_idx].shape[0]
            == cache_params.ssm_states[self.layer_idx].shape[0]
            == batch_size
        )

        projected_states = self.in_proj(hidden_states).transpose(1, 2)
        hidden_states, gate = projected_states.chunk(2, dim=1)


        if attention_mask is not None:
            hidden_states = hidden_states * attention_mask.unsqueeze(1)

        conv_weights = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
        if use_precomputed_states:
            hidden_states = jamba_mod.causal_conv1d_update(
                hidden_states.squeeze(-1),
                cache_params.conv_states[self.layer_idx],
                conv_weights,
                self.conv1d.bias,
                self.activation,
            )
            hidden_states = hidden_states.unsqueeze(-1)
        else:
            if cache_params is not None:
                conv_states = nn.functional.pad(hidden_states, (self.conv_kernel_size - hidden_states.shape[-1], 0))
                cache_params.conv_states[self.layer_idx].copy_(conv_states)
            hidden_states = jamba_mod.causal_conv1d_fn(
                hidden_states,
                conv_weights,
                self.conv1d.bias,
                activation=self.activation,
            )

        if attention_mask is not None:
            hidden_states = hidden_states * attention_mask.unsqueeze(1)

        ssm_parameters = self.x_proj(hidden_states.transpose(1, 2))
        time_step, B, C = torch.split(
            ssm_parameters,
            [self.time_step_rank, self.ssm_state_size, self.ssm_state_size],
            dim=-1,
        )

        time_step = self.dt_layernorm(time_step)
        B = self.b_layernorm(B)
        C = self.c_layernorm(C)

        psca_wr = getattr(self, "psca_wr", None)
        if psca_wr is not None and getattr(self, "use_psca_wr", True):
            _move_adapter_to_tensor(psca_wr, hidden_states)
            psca_source = hidden_states.transpose(1, 2).contiguous()
            psca_delta_u = psca_wr.compute_delta_u(psca_source)
            psca_gate = psca_wr.compute_gate(psca_delta_u)
            hidden_states = psca_wr.apply_projector_residual(hidden_states, psca_delta_u, layout="bdl")
            b_bnl = B.transpose(1, 2).contiguous()
            c_bnl = C.transpose(1, 2).contiguous()
            b_bnl, c_bnl = psca_wr.adapt_bc(b_bnl, c_bnl, psca_source, delta_u=psca_delta_u, gate=psca_gate)
            B = b_bnl.transpose(1, 2).contiguous()
            C = c_bnl.transpose(1, 2).contiguous()

        time_proj_bias = self.dt_proj.bias.data
        with torch.no_grad():
            self.dt_proj.bias.data = torch.zeros_like(self.dt_proj.bias.data)
        discrete_time_step = self.dt_proj(time_step).transpose(1, 2)
        with torch.no_grad():
            self.dt_proj.bias.data = time_proj_bias

        A_log = self.A_log
        A = -torch.exp(A_log.float())
        time_proj_bias = time_proj_bias.float() if time_proj_bias is not None else None
        if use_precomputed_states:
            scan_outputs = jamba_mod.selective_state_update(
                cache_params.ssm_states[self.layer_idx],
                hidden_states[..., 0],
                discrete_time_step[..., 0],
                A,
                B[:, 0],
                C[:, 0],
                self.D,
                gate[..., 0],
                time_proj_bias,
                dt_softplus=True,
            ).unsqueeze(-1)
        else:
            scan_outputs, ssm_state = jamba_mod.selective_scan_fn(
                hidden_states,
                discrete_time_step,
                A,
                B.transpose(1, 2),
                C.transpose(1, 2),
                self.D.float(),
                gate,
                time_proj_bias,
                delta_softplus=True,
                return_last_state=True,
            )
            if ssm_state is not None and cache_params is not None:
                cache_params.ssm_states[self.layer_idx].copy_(ssm_state)

        output = self.out_proj(scan_outputs.transpose(1, 2))
        return output

    mixer.cuda_kernels_forward = MethodType(cuda_kernels_forward_with_jamba_adapters, mixer)
    mixer._jamba_adapters_slow_forward_patched = True


def inject_jamba_psca_wr_adapters(model: nn.Module, config: PSCAWRConfig | dict | SimpleNamespace) -> List[int]:
    if not isinstance(config, PSCAWRConfig):
        if isinstance(config, SimpleNamespace):
            config = merge_psca_wr_config(None, config)
        else:
            config = PSCAWRConfig.from_dict(dict(config))
    if not config.use_psca_wr:
        return []

    mixers = list(iter_jamba_mamba_mixers(model))
    if not mixers:
        raise RuntimeError("Could not find JambaMambaMixer modules for PSCA-WR injection.")

    target_layers = list(range(len(mixers)))
    for layer_idx, mixer in enumerate(mixers):
        ref = mixer.conv1d.weight
        device, dtype = _adapter_device_dtype(ref)
        mixer.psca_wr = PSCAWRAdapter(
            d_inner=mixer.intermediate_size,
            d_state=mixer.ssm_state_size,
            rank=config.psca_rank,
            alpha_scale=config.psca_alpha,
            dropout=config.psca_dropout,
            projector_scale=config.psca_projector_scale,

            init_zero=config.psca_init_zero,

            device=device,
            dtype=dtype,
        )
        mixer.use_psca_wr = True
        _patch_jamba_mixer_slow_forward(mixer)

    model.jamba_psca_wr_target_layers = target_layers
    return target_layers


def mark_only_jamba_adapters_trainable(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False
    for module in model.modules():
        if isinstance(module, PSCAWRAdapter):
            for param in module.parameters():
                param.requires_grad = True


def count_parameters(model: nn.Module) -> dict[str, int]:
    return {
        "total": int(sum(p.numel() for p in model.parameters())),
        "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }
