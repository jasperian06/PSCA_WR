import os
from pathlib import Path


from .mamba_peft import MambaPeft
from .mixer_seq_simple import MambaLMHeadModelPeft

import torch
import json

from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from transformers import AutoTokenizer


def get_checkpoints(path, return_dict=False, local_only=False):
    def _get_it(file):
        try:
            return int(Path(file).stem.split("-")[1])
        except ValueError:
            return 0

    if not Path(path).exists():
        checkpoints = [path]
    else:
        path = Path(path)
        checkpoints = list(path.glob("checkpoint-*"))

        if len(checkpoints) > 0:
            checkpoints = sorted(checkpoints, key=_get_it)
        else:
            checkpoints = [path]

    if local_only:
        assert all(((c / "model.pt").is_file() or (c / "peft.pt").is_file()) for c in checkpoints)

    if return_dict:
        checkpoints = {_get_it(c): str(c) for c in checkpoints}

    return checkpoints


def ensure_requested_mamba_cls(model, target_cls=None, backend="cuda"):
    if target_cls is None or getattr(target_cls, "__name__", None) != "MambaPeft":
        return model
    if not hasattr(model, "get_mamba_blocks") or not hasattr(model, "backbone"):
        return model

    converted = 0
    for layer in getattr(model.backbone, "layers", []):
        old_mixer = getattr(layer, "mixer", None)
        if old_mixer is None or isinstance(old_mixer, MambaPeft):
            continue
        if old_mixer.__class__.__name__ != "Mamba":
            continue
        if not all(hasattr(old_mixer, attr) for attr in ("d_model", "d_state", "d_conv", "expand", "dt_rank")):
            continue

        weight = old_mixer.in_proj.weight
        new_mixer = MambaPeft(
            d_model=old_mixer.d_model,
            d_state=old_mixer.d_state,
            d_conv=old_mixer.d_conv,
            expand=old_mixer.expand,
            dt_rank=old_mixer.dt_rank,
            conv_bias=old_mixer.conv1d.bias is not None,
            bias=old_mixer.in_proj.bias is not None,
            use_fast_path=False,
            layer_idx=getattr(old_mixer, "layer_idx", None),
            device=weight.device,
            dtype=weight.dtype,
            backend=backend,
        )
        missing, unexpected = new_mixer.load_state_dict(old_mixer.state_dict(), strict=False)
        if missing or unexpected:
            raise RuntimeError(
                "Could not convert installed Mamba mixer to MambaPeft: "
                f"missing={missing}, unexpected={unexpected}"
            )
        layer.mixer = new_mixer
        converted += 1

    if converted:
        print(f"[MAMBA_PEFT] converted {converted} installed Mamba mixers to MambaPeft")
    return model


def load_mamba_full(pretrained, fuse_peft=False, cls=MambaLMHeadModel, **kwargs):
    pretrained = get_checkpoints(pretrained)[-1]

    model_kwargs = kwargs

    trainable_params = 1

    if (Path(pretrained) / "model.pt").exists():
        model = torch.load(Path(pretrained) / "model.pt")

        if isinstance(model, dict):
            model = model["model"]

        dtype = next(iter(model.parameters())).dtype

        if dtype != model_kwargs.get("dtype", dtype):
            print(f'Moving model to {model_kwargs["dtype"]}')
            model = model.to(model_kwargs["dtype"])
            assert next(iter(model.parameters())).dtype == model_kwargs["dtype"]

        if hasattr(model, "get_nb_trainable_parameters"):
            trainable, all_params = model.get_nb_trainable_parameters()
            trainable_params = trainable / all_params
        else:
            trainable_params = 1

        if fuse_peft:
            if isinstance(model, MambaLMHeadModelPeft):
                try:
                    model.combine_layers()
                except AttributeError:
                    print("no method combine_layers")

        model = ensure_requested_mamba_cls(
            model,
            target_cls=model_kwargs.get("mamba_cls"),
            backend=model_kwargs.get("backend", "cuda"),
        )

        tokenizer = _load_mamba_tokenizer()
    else:
        # if (pretrained / "pytorch_model.bin").exists():
        model = cls.from_pretrained(str(pretrained), **model_kwargs)
        model = ensure_requested_mamba_cls(
            model,
            target_cls=model_kwargs.get("mamba_cls"),
            backend=model_kwargs.get("backend", "cuda"),
        )
        tokenizer = _load_mamba_tokenizer()

        model.model_args = {
            "pretrained": pretrained,
            "cls": cls,
            **kwargs,
        }

    info = {
        "trainable_params": trainable_params
    }

    return {
        "model": model,
        "tokenizer": tokenizer,
        "info": info
    }


def load_mamba_peft(path):
    path = Path(path)

    ckpt = torch.load(path / "peft.pt")
    train_state_dict = ckpt["state_dict"]
    model_args = ckpt["model_args"]
    peft_args = {**ckpt["peft_args"]}
    model_tokenizer = load_mamba_full(**model_args)
    model = model_tokenizer["model"]
    tokenizer = model_tokenizer["tokenizer"]
    peft_cfg = peft_args.get("peft")
    from modules.psca_wr import (
        inject_psca_wr_adapters,
        is_psca_wr_config_dict,
        mark_only_psca_wr_as_trainable,
        merge_psca_wr_config,
        print_psca_wr_summary,
    )
    if not is_psca_wr_config_dict(peft_cfg):
        raise ValueError("This package only supports PSCA-WR adapter checkpoints.")
    psca_config = merge_psca_wr_config(peft_cfg)
    target_layers = inject_psca_wr_adapters(model, psca_config)
    from modules.linear_lora import LinearLoRAConfig, inject_lora_linear_adapters, print_lora_summary
    lora_config = LinearLoRAConfig.from_dict(peft_cfg)
    method = "psca_wr"
    payload = {"method": method, **psca_config.to_dict()}
    if lora_config.use_lora:
        lora_targets = inject_lora_linear_adapters(model, lora_config)
        method += "_lora_inoutproj"
        payload.update(lora_config.to_dict())
        payload["method"] = method
    mark_only_psca_wr_as_trainable(model, train_classifier=True, train_lora=lora_config.use_lora)
    model.peft_args = {"peft": payload}
    if lora_config.use_lora:
        print_lora_summary(model, lora_config, lora_targets)
    print_psca_wr_summary(model, psca_config, target_layers)
    _resize_loaded_buffers(model, train_state_dict)
    missing_keys, unexpected_keys = model.load_state_dict(train_state_dict, strict=False)

    buffers = set(n for n, _ in model.named_buffers())

    assert len(unexpected_keys) == 0
    missing_keys = set(missing_keys)
    for n, p in model.named_parameters():
        if p.requires_grad or n in buffers:
            assert n not in missing_keys
        else:
            assert n in missing_keys

    return {
        "model": model,
        "tokenizer": tokenizer,
    }


def _resize_loaded_buffers(model, state_dict):
    buffers = dict(model.named_buffers())
    for name, saved in state_dict.items():
        current = buffers.get(name)
        if current is None or tuple(current.shape) == tuple(saved.shape):
            continue
        module_name, _, buffer_name = name.rpartition(".")
        if not module_name:
            continue
        module = model.get_submodule(module_name)
        if buffer_name in module._buffers:
            module._buffers[buffer_name] = torch.empty_like(saved, device=current.device)


def save_mamba_peft(model, path):
    trainable_param_names = set(n for n, p in model.named_parameters() if p.requires_grad)
    buffers = set(n for n, _ in model.named_buffers())

    def _is_save_param(name, param):
        if name in trainable_param_names or name in buffers:
            return True

        return False

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    state_dict = model.state_dict()
    state_dict_peft = {n: p for n, p in state_dict.items() if _is_save_param(n, p)}
    torch.save({
        "model_args": model.model_args,
        "peft_args": model.peft_args,
        "state_dict": state_dict_peft,
    }, path / "peft.pt.temp")
    os.rename(path / "peft.pt.temp", path / "peft.pt")


def save_mamba(model, path):
    if hasattr(model, "peft_args"):
        save_mamba_peft(model, path)
    else:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(model, path / "model.pt")

def load_mamba(path, **kwargs):
    if (Path(path) / "peft.pt").exists():
        return load_mamba_peft(path)
    else:
        return load_mamba_full(path, **kwargs)


def load_tokenizer(pretrained):
    tokenizer = _load_mamba_tokenizer()
    return tokenizer


def _load_mamba_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")
    tokenizer.eos_token = "<|endoftext|>"
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.sep_token = "###"
    try:
        tokenizer.chat_template = AutoTokenizer.from_pretrained("HuggingFaceH4/zephyr-7b-beta").chat_template
    except Exception:
        pass
    return tokenizer


def get_trainable_parameters_ratio(model):
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable, all_params = model.get_nb_trainable_parameters()
        trainable_params = trainable / all_params
    else:
        all_params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        trainable_params = trainable / all_params if all_params > 0 else 0

    return trainable_params
