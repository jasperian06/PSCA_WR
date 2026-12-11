"""Small CPU regression tests for the optional Mamba-1 joint mode."""
import copy

import pytest
import torch
from torch import nn

import modules
from modules.linear_lora import LinearLoRAConfig, LoRALinear, inject_lora_linear_adapters, is_lora_param_name
from modules.mamba_peft import MambaPeft
from modules.psca_wr import PSCAWRConfig, inject_psca_wr_adapters, mark_only_psca_wr_as_trainable


class TinyMamba(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = MambaPeft(d_model=8, d_state=4, d_conv=3, backend="ref", layer_idx=0)
        self.model_args = {}

    def get_mamba_blocks(self):
        return [self.block]

    def forward(self, x):
        return self.block(x)


def setup(model, enabled):
    psca = PSCAWRConfig(use_psca_wr=True, psca_rank=2)
    inject_psca_wr_adapters(model, psca)
    lora = LinearLoRAConfig(use_lora=enabled, lora_rank=2, lora_alpha=2, lora_dropout=0)
    targets = inject_lora_linear_adapters(model, lora)
    mark_only_psca_wr_as_trainable(model, train_lora=enabled)
    payload = {"method": "psca_wr", **psca.to_dict()}
    if enabled:
        payload.update(lora.to_dict())
        payload["method"] = "psca_wr_lora_inoutproj"
    model.peft_args = {"peft": payload}
    return targets


def test_joint_gradients_and_zero_initialization(monkeypatch):
    # Use the CPU recurrent path even when a Triton installation is present.
    monkeypatch.setattr("modules.mamba_peft.selective_state_update", None, raising=False)
    torch.manual_seed(13)
    base = TinyMamba()
    standalone, joint = copy.deepcopy(base), copy.deepcopy(base)
    torch.manual_seed(17)
    assert setup(standalone, False) == []
    torch.manual_seed(17)
    targets = setup(joint, True)
    assert len(targets) == 3
    assert not any(isinstance(m, LoRALinear) for m in standalone.modules())
    x = torch.randn(2, 6, 8)
    standalone.eval(); joint.eval()
    torch.testing.assert_close(joint(x), standalone(x), rtol=1e-5, atol=1e-6)
    wrapped = [m for m in joint.modules() if isinstance(m, LoRALinear)]
    assert len(wrapped) == 3
    assert all(not m.base_layer.weight.requires_grad for m in wrapped)
    trainable = {n for n, p in joint.named_parameters() if p.requires_grad}
    assert len([n for n in trainable if is_lora_param_name(n)]) == 6
    assert all(".psca_wr." in n or is_lora_param_name(n) for n in trainable)
    joint.train()
    optimizer = torch.optim.AdamW([p for p in joint.parameters() if p.requires_grad], lr=0.01)
    joint(x).square().sum().backward()
    assert all(m.lora_B.weight.grad.abs().sum() > 0 for m in wrapped)
    optimizer.step(); optimizer.zero_grad()
    joint(x).square().sum().backward()
    assert all(m.lora_A.weight.grad.abs().sum() > 0 for m in wrapped)
    joint.eval()
    with torch.no_grad():
        assert not torch.allclose(joint(x), standalone(x))
        conv, state = joint.block.allocate_inference_cache(x.shape[0], x.shape[1])
        sequential = torch.cat([joint.block.step(x[:, i:i+1], conv, state)[0] for i in range(x.shape[1])], dim=1)
        torch.testing.assert_close(sequential, joint(x), rtol=1e-4, atol=1e-6)
    with pytest.raises(ValueError, match="Cannot combine"):
        joint.block.combine_layers()


@pytest.mark.parametrize("enabled", [False, True])
def test_checkpoint_round_trip(tmp_path, monkeypatch, enabled):
    torch.manual_seed(23)
    base = TinyMamba()
    model = copy.deepcopy(base)
    setup(model, enabled)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.01 * torch.randn_like(p))
    modules.save_mamba_peft(model, tmp_path)
    monkeypatch.setattr(modules, "load_mamba_full", lambda **kw: {"model": copy.deepcopy(base), "tokenizer": None})
    restored = modules.load_mamba_peft(tmp_path)["model"]
    assert set(model.state_dict()) == set(restored.state_dict())
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    assert bool(restored.peft_args["peft"].get("use_lora", False)) == enabled
    assert {n for n,p in model.named_parameters() if p.requires_grad} == {n for n,p in restored.named_parameters() if p.requires_grad}
    x = torch.randn(2, 6, 8)
    torch.testing.assert_close(model.eval()(x), restored.eval()(x), rtol=0, atol=0)


def test_reject_non_mamba1():
    with pytest.raises(ValueError, match="only for Mamba-1"):
        inject_lora_linear_adapters(nn.Linear(8, 8), LinearLoRAConfig(use_lora=True))
