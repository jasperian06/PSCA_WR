"""Jamba experiment dispatch, classification and generation training.

The public entry point remains train.py. GLUE and generation retain their
original task-specific tokenizers, loaders and training settings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import torch
import yaml
import transformers
import transformers.trainer
from accelerate.utils import operations as accelerate_operations
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers import Trainer, TrainerCallback, TrainerState
from transformers.training_args import TrainingArguments

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset import base as dataset_base
from dataset import load_dataset
from modules.jamba_adapters import (
    count_parameters, inject_jamba_psca_wr_adapters, mark_only_jamba_adapters_trainable,
)
from trainer.mamba_trainer import MambaEvalPrediction, MambaTrainer, MambaTrainingArguments
from utils.paths import clear_release_output_dir, public_record_path


# Configuration and task dispatch
GLUE_BACKEND = "glue"
GENERATION_BACKEND = "generation"


@dataclass(frozen=True)
class JambaDispatch:
    backend: str
    argv: tuple[str, ...]
    config: dict[str, Any]


def _first(mapping: Mapping[str, Any], *keys: str, default=None):
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return default


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def normalize_jamba_config(
    cfg: Mapping[str, Any],
    cli: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one canonical view of YAML fields and supported CLI overrides."""

    out = dict(cfg)
    cli = dict(cli or {})

    model_override = _first(cli, "model_name_or_path", "model")
    task_override = _first(cli, "task_name")
    precision_override = _first(cli, "prec")
    epochs_override = _first(cli, "num_train_epochs", "num_epochs")

    out["model"] = model_override or _first(out, "model", "model_name_or_path", "model_id")
    out["model_id"] = out["model"]
    out["data"] = task_override or _first(out, "data", "task_name", "task")
    out["task"] = out["data"]
    out["prec"] = precision_override or _first(out, "prec", "precision", default="bf16")
    out["precision"] = out["prec"]
    out["num_epochs"] = epochs_override or _first(
        out, "num_epochs", "num_train_epochs", "epochs", default=10
    )
    out["epochs"] = out["num_epochs"]

    for key in (
        "method",
        "output_dir",
        "batch_size",
        "eval_batch_size",
        "learning_rate",
        "seed",
        "num_data_workers",
        "val_data_split",
    ):
        value = cli.get(key)
        if value is not None:
            out[key] = value

    load_in_4bit = cli.get("load_in_4bit")
    load_in_8bit = cli.get("load_in_8bit")
    if load_in_4bit is True and load_in_8bit is True:
        raise ValueError("Choose only one of --load_in_4bit or --load_in_8bit.")
    if load_in_4bit is not None:
        out["load_in_4bit"] = load_in_4bit
        if load_in_4bit:
            out["load_in_8bit"] = False
    if load_in_8bit is not None:
        out["load_in_8bit"] = load_in_8bit
        if load_in_8bit:
            out["load_in_4bit"] = False

    if cli.get("output_dir") is not None:
        out["output_dir"] = cli["output_dir"]
    if cli.get("overwrite"):
        out["overwrite_output_dir"] = True
    if cli.get("resume"):
        out["resume"] = True

    method = str(out.get("method") or "").strip().lower()
    out["method"] = method
    return out


def _add(argv: list[str], name: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, (list, tuple)):
        argv.append(name)
        argv.extend(str(item) for item in value)
        return
    argv.extend((name, str(value)))


def build_jamba_dispatch(
    cfg_path: str | Path,
    cfg: Mapping[str, Any],
    cli: Mapping[str, Any] | None = None,
) -> JambaDispatch:
    normalized = normalize_jamba_config(cfg, cli)
    cfg_path = str(cfg_path)

    required = ("model", "data", "method", "output_dir", "num_epochs")
    missing = [key for key in required if normalized.get(key) in (None, "")]
    if missing:
        raise ValueError(f"Jamba config is missing required fields: {', '.join(missing)}")

    data = str(normalized["data"]).strip().lower()
    if data in {"rte", "mrpc", "cola", "sst2", "qnli", "qqp", "mnli"}:
        data = f"glue_{data}"
        normalized["data"] = data
        normalized["task"] = data

    if normalized.get("overwrite_output_dir") and normalized.get("resume"):
        raise ValueError("--overwrite and --resume cannot be used together.")
    output_dir = Path(str(normalized["output_dir"]))
    has_existing_run = output_dir.is_dir() and any(output_dir.iterdir())
    if normalized.get("overwrite_output_dir"):
        clear_release_output_dir(output_dir)
        has_existing_run = False
    if has_existing_run and not normalized.get("overwrite_output_dir") and not normalized.get("resume"):
        raise FileExistsError(
            f"{output_dir} already contains a run; use --overwrite or choose another output directory."
        )

    common = ["--cfg", cfg_path]
    _add(common, "--output_dir", normalized["output_dir"])
    _add(common, "--model_id", normalized["model"])
    _add(common, "--method", normalized["method"])
    _add(common, "--precision", normalized["prec"])
    _add(common, "--epochs", normalized["num_epochs"])
    for key in ("batch_size", "eval_batch_size", "learning_rate", "num_data_workers"):
        _add(common, f"--{key}", normalized.get(key))

    if data.startswith("glue_"):
        if normalized.get("resume"):
            raise ValueError("Jamba GLUE runs do not write intermediate checkpoints; use --overwrite.")
        backend = GLUE_BACKEND
        _add(common, "--task", data)
        _add(common, "--seed", normalized.get("seed"))
        if normalized.get("use_mamba_kernels") is not None:
            _add(common, "--use_mamba_kernels", str(_as_bool(normalized["use_mamba_kernels"])).lower())
        if normalized.get("overwrite_output_dir"):
            _add(common, "--overwrite_output_dir", "true")
    elif data == "spider":
        backend = GENERATION_BACKEND
        if normalized.get("resume"):
            checkpoints = sorted(
                (
                    path
                    for path in output_dir.glob("checkpoint-*")
                    if path.is_dir() and (path / "jamba_adapter.pt").is_file()
                ),
                key=lambda path: int(path.name.removeprefix("checkpoint-")),
            )
            if not checkpoints:
                raise FileNotFoundError(f"No Jamba checkpoint found in {output_dir}.")
            normalized["resume_checkpoint"] = str(checkpoints[-1])
        for key in (
            "device_map",
            "max_memory_gpu",
            "max_memory_cpu",
            "offload_folder",
            "val_data_split",
            "eval_max_length",
            "attn_implementation",
            "resume_checkpoint",
        ):
            _add(common, f"--{key}", normalized.get(key))
        for key in (
            "load_in_4bit",
            "load_in_8bit",
            "use_mamba_kernels",
            "gradient_checkpointing",
        ):
            if normalized.get(key) is not None:
                _add(common, f"--{key}", str(_as_bool(normalized[key])).lower())
    else:
        raise ValueError(f"Unsupported Jamba dataset for formal dispatch: {data!r}")

    return JambaDispatch(backend=backend, argv=tuple(common), config=normalized)


def run_jamba_config(
    cfg_path: str | Path,
    cfg: Mapping[str, Any],
    cli: Mapping[str, Any] | None = None,
):
    dispatch = build_jamba_dispatch(cfg_path, cfg, cli)
    print(
        f"[JAMBA] dispatching model={dispatch.config['model']} "
        f"data={dispatch.config['data']} method={dispatch.config['method']} "
        f"backend={dispatch.backend}"
    )
    if dispatch.backend == GLUE_BACKEND:
        return train_glue(list(dispatch.argv))
    return train_generation(list(dispatch.argv))


# Shared configuration and adapter helpers

def make_training_args(**kwargs):
    fields = TrainingArguments.__dataclass_fields__
    if "eval_strategy" in fields and "evaluation_strategy" in kwargs:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    elif "evaluation_strategy" in fields and "eval_strategy" in kwargs:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return MambaTrainingArguments(**kwargs)


def load_yaml(path: str | None) -> dict:
    if path is None:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def cfg_pick(cfg: dict, *keys: str, default=None):
    for key in keys:
        if key in cfg and cfg[key] is not None:
            return cfg[key]
    return default


def require_config_value(parser: argparse.ArgumentParser, name: str, value):
    if value is None:
        parser.error(f"missing {name}; pass --{name} or set `{name}` in --cfg yaml")
    return value


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in ("1", "true", "yes", "y", "on"):
        return True
    if lowered in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value}")


def inject_adapter(model, method: str, cfg: dict, *, default_rank: int):
    if method != "psca_wr":
        raise ValueError(f"Unsupported method: {method}")
    target_layers = inject_jamba_psca_wr_adapters(
        model,
        SimpleNamespace(
            method="psca_wr",
            use_psca_wr=True,
            psca_rank=int(cfg.get("psca_rank", default_rank)),
            psca_alpha=float(cfg.get("psca_alpha", 1.0)),
            psca_dropout=float(cfg.get("psca_dropout", 0.0)),
            psca_target_modules=cfg.get("psca_target_modules", "all"),
            psca_init_zero=bool(cfg.get("psca_init_zero", True)),
            psca_projector_scale=float(cfg.get("psca_projector_scale", 0.01)),
        ),
    )
    mark_only_jamba_adapters_trainable(model)
    return target_layers


# GLUE classification

class JambaTrainer(MambaTrainer):
    def _maybe_log_save_evaluate(self, *args, **kwargs):
        if self.train_loss_early_stop.should_stop:
            self.control.should_evaluate = False
        return Trainer._maybe_log_save_evaluate(self, *args, **kwargs)


def prepare_glue_tokenizer(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.sep_token is None:
        tokenizer.sep_token = tokenizer.eos_token
    return tokenizer


def load_glue_model(model_id: str, dtype: torch.dtype, use_mamba_kernels: bool):
    config = AutoConfig.from_pretrained(model_id)
    config.use_mamba_kernels = bool(use_mamba_kernels)
    config.use_cache = False
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        config=config,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    return model


def train_glue(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["psca_wr"], default=None)
    parser.add_argument("--task", default=None, help="GLUE task name, e.g. glue_mrpc or mrpc.")
    parser.add_argument("--cfg", default=None, help="PSCA-WR experiment YAML.")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--model_id", default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default=None)
    parser.add_argument("--num_data_workers", type=int, default=None)
    parser.add_argument("--use_mamba_kernels", type=str_to_bool, default=None)
    parser.add_argument("--overwrite_output_dir", type=lambda x: str(x).lower() in ("1", "true", "yes"), default=False)
    args = parser.parse_args(argv)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    cfg = load_yaml(args.cfg)
    method = args.method or cfg_pick(cfg, "method")
    method = require_config_value(parser, "method", method)
    if method != "psca_wr":
        parser.error(f"invalid method in config: {method}")
    raw_task = args.task or cfg_pick(cfg, "data", "task_name", "task")
    raw_task = require_config_value(parser, "task", raw_task)
    task = raw_task if str(raw_task).startswith("glue_") else f"glue_{raw_task}"
    output_dir_value = args.output_dir or cfg_pick(cfg, "output_dir")
    output_dir_value = require_config_value(parser, "output_dir", output_dir_value)
    model_id = args.model_id or cfg_pick(
        cfg, "model", "model_name_or_path", "model_id", default="ai21labs/Jamba-tiny-dev"
    )


    batch_size = int(args.batch_size if args.batch_size is not None else cfg_pick(cfg, "batch_size", default=16))
    eval_batch_size = int(
        args.eval_batch_size if args.eval_batch_size is not None else cfg_pick(cfg, "eval_batch_size", default=batch_size)
    )
    learning_rate = float(
        args.learning_rate if args.learning_rate is not None else cfg_pick(cfg, "learning_rate", "lr", default=5e-5)
    )
    epochs = float(args.epochs if args.epochs is not None else cfg_pick(cfg, "epochs", "num_epochs", default=10))
    seed = int(args.seed if args.seed is not None else cfg_pick(cfg, "seed", default=88))
    precision = str(
        args.precision if args.precision is not None else cfg_pick(cfg, "prec", "precision", default="bf16")
    ).lower()
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[precision]
    num_data_workers = int(
        args.num_data_workers if args.num_data_workers is not None else cfg_pick(cfg, "num_data_workers", default=0)
    )
    use_mamba_kernels = bool(
        args.use_mamba_kernels
        if args.use_mamba_kernels is not None
        else str_to_bool(cfg_pick(cfg, "use_mamba_kernels", default=True))
    )

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = prepare_glue_tokenizer(model_id)
    model = load_glue_model(model_id, dtype=dtype, use_mamba_kernels=use_mamba_kernels)
    target_layers = inject_adapter(model, method=method, cfg=cfg, default_rank=8)
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    train_data_module = load_dataset(
        task,
        tokenizer=tokenizer,
        split="train",
        num_parallel_workers=num_data_workers,
        use_cache=True,
        return_module=True,
    )
    val_data_module = load_dataset(
        task,
        tokenizer=tokenizer,
        split="val",
        num_parallel_workers=num_data_workers,
        use_cache=True,
        return_module=True,
    )

    params = count_parameters(model)
    output_dir = Path(output_dir_value)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = make_training_args(
        output_dir=str(output_dir),
        overwrite_output_dir=bool(args.overwrite_output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=1,
        learning_rate=learning_rate,
        bf16=precision == "bf16",
        fp16=False,
        logging_steps=20,
        save_strategy="no",
        evaluation_strategy="epoch",
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=num_data_workers,
        seed=seed,
        run_name=f"jamba_{task}_{method}",
        label_names=["label_ids"],
        info={
            "method": method,
            "task": task,
            "cfg": args.cfg,
            "model_id": model_id,
            "target_layers": target_layers,
            "parameter_count": params,
        },
    )

    trainer = JambaTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data_module.dataset,
        eval_dataset=val_data_module.dataset,
        tokenizer=tokenizer,
        compute_metrics=val_data_module.dataset.compute_metrics,
        data_collator=train_data_module.data_collator,
        skip_metrics=False,
    )
    trainer.preprocess_logits_for_metrics = val_data_module.dataset.preprocess_logits_for_metrics

    run_config = {
        "method": method,
        "task": task,
        "cfg": public_record_path(args.cfg),
        "model_id": public_record_path(model_id),
        "output_dir": public_record_path(output_dir),
        "target_layers": target_layers,
        "parameters": params,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "seed": seed,
        "precision": precision,
        "use_mamba_kernels": bool(use_mamba_kernels),
    }
    print("RUN_CONFIG " + json.dumps(run_config, ensure_ascii=False, sort_keys=True))

    trainer.train()
    metrics = trainer.evaluate()
    result = {**run_config, "metrics": metrics}
    with open(output_dir / "jamba_glue_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print("FINAL_RESULT " + json.dumps(result, ensure_ascii=False, sort_keys=True))


# Generation-only compatibility patches

def _load_trainer_state_compat(cls, json_path):
    """Load newer TrainerState JSON files with an older Transformers build."""
    with open(json_path, "r", encoding="utf-8") as f:
        state = json.load(f)
    supported_keys = {field.name for field in fields(cls)}
    dropped_keys = sorted(set(state) - supported_keys)
    if dropped_keys:
        print(
            "TRAINER_STATE_COMPAT "
            + json.dumps(
                {
                    "dropped_keys": dropped_keys,
                    "path": public_record_path(json_path),
                },
                sort_keys=True,
            ),
            flush=True,
        )
    return cls(**{key: value for key, value in state.items() if key in supported_keys})


def _convert_tensor_outputs_to_fp32(data):
    return accelerate_operations.recursively_apply(
        lambda tensor: tensor.float(),
        data,
        test_type=lambda value: torch.is_tensor(value)
        and value.dtype in (torch.float16, torch.bfloat16),
    )


def make_safe_patch(original_method):
    def safe_method(self, *args, **kwargs):
        try:
            return original_method(self, *args, **kwargs)
        except ValueError as e:
            if "not supported for" in str(e):
                return self
            raise e
    return safe_method


@contextmanager
def _generation_compatibility():
    """Apply the original generation workarounds only during that task.

    Restore the previous attributes even if training or evaluation raises, so
    GLUE and other model families never inherit generation-only patches.
    """
    patches = [
        (TrainerState, "load_from_json", classmethod(_load_trainer_state_compat)),
        (accelerate_operations, "convert_to_fp32", _convert_tensor_outputs_to_fp32),
        (transformers.PreTrainedModel, "to", make_safe_patch(transformers.PreTrainedModel.to)),
        (transformers.trainer, "_is_peft_model", lambda model: True),
    ]
    if hasattr(transformers.PreTrainedModel, "cuda"):
        patches.append((transformers.PreTrainedModel, "cuda", make_safe_patch(transformers.PreTrainedModel.cuda)))
    if not hasattr(transformers.PreTrainedModel, "get_base_model"):
        patches.append((transformers.PreTrainedModel, "get_base_model", lambda self: self))
    missing = object()
    originals = []
    try:
        for target, name, replacement in patches:
            originals.append((target, name, vars(target).get(name, missing)))
            setattr(target, name, replacement)
        yield
    finally:
        for target, name, previous in reversed(originals):
            if previous is missing:
                delattr(target, name)
            else:
                setattr(target, name, previous)


# Generation tasks (Spider, SAMSum and DART)

class JsonlMetricCallback(TrainerCallback):
    """Persist Trainer metrics even when tqdm does not render log dictionaries."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return control

        record = {
            "event": "trainer_log",
            "step": int(state.global_step),
            **dict(logs),
        }
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "trainer_metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        print("TRAIN_METRICS " + json.dumps(record, ensure_ascii=False, sort_keys=True, default=str), flush=True)
        return control


class HFGenerateGenerator:
    def __init__(
        self,
        tokenizer,
        max_length=1024,
        min_length=5,
        num_beams=5,
        seed=42,
        use_cache=True,
        no_repeat_ngram_size=0,
        repetition_penalty=1.0,
        length_penalty=1.0,
        early_stopping=False,
    ):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.min_length = int(min_length)
        self.num_beams = int(num_beams)
        self.seed = int(seed)
        self.use_cache = bool(use_cache)
        self.no_repeat_ngram_size = int(no_repeat_ngram_size or 0)
        self.repetition_penalty = float(repetition_penalty or 1.0)
        self.length_penalty = float(length_penalty or 1.0)
        self.early_stopping = bool(early_stopping)

    def __call__(self, model, input_ids):
        attention_mask = input_ids.ne(self.tokenizer.pad_token_id)
        generation_input_ids = input_ids
        generation_inputs = {}
        generation_config = getattr(model, "generation_config", None)
        eos_token_id = getattr(generation_config, "eos_token_id", None)
        if eos_token_id is None:
            eos_token_id = getattr(model.config, "eos_token_id", None)
        if eos_token_id is None:
            eos_token_id = self.tokenizer.eos_token_id
        was_training = model.training
        previous_use_cache = getattr(model.config, "use_cache", None)
        previous_num_logits_to_keep = getattr(model.config, "num_logits_to_keep", None)
        try:
            model.eval()
            model.config.use_cache = self.use_cache
            if previous_num_logits_to_keep is not None:
                model.config.num_logits_to_keep = 1
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=generation_input_ids,
                    attention_mask=attention_mask,
                    **generation_inputs,
                    max_new_tokens=self.max_length,
                    min_new_tokens=self.min_length,
                    num_beams=self.num_beams,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=eos_token_id,
                    use_cache=self.use_cache,
                    no_repeat_ngram_size=self.no_repeat_ngram_size,
                    repetition_penalty=self.repetition_penalty,
                    length_penalty=self.length_penalty,
                    early_stopping=self.early_stopping,
                )
        finally:
            if previous_use_cache is not None:
                model.config.use_cache = previous_use_cache
            if previous_num_logits_to_keep is not None:
                model.config.num_logits_to_keep = previous_num_logits_to_keep
            if was_training:
                model.train()

        return generated[:, generation_input_ids.shape[1] :]


class JambaSpiderTrainer(MambaTrainer):
    def _move_model_to_device(self, model, device):
        if getattr(model, "hf_device_map", None):
            return model
        return super()._move_model_to_device(model, device)

    def generation_step(self, generator, model, inputs):
        input_ids, label_ids = inputs["input_ids"], inputs["label_ids"]
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None and input_ids.shape[0] > 1:
            lengths = attention_mask.long().sum(dim=1)
            max_len = int(lengths.max().item())
            pad_token_id = generator.tokenizer.pad_token_id
            batch_input_ids = input_ids.new_full((input_ids.shape[0], max_len), pad_token_id)
            for row_idx, length in enumerate(lengths.tolist()):
                if length > 0:
                    batch_input_ids[row_idx, max_len - length :] = input_ids[row_idx, :length]
            input_ids = batch_input_ids
        return generator(model, input_ids), label_ids

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        load_adapter_checkpoint(model or self.model, resume_from_checkpoint)

    def _maybe_log_save_evaluate(self, *args, **kwargs):
        if self.train_loss_early_stop.should_stop:
            self.control.should_evaluate = False
        if self.control.should_evaluate and self.control.should_save:
            self.control.should_evaluate = False
            Trainer._maybe_log_save_evaluate(self, *args, **kwargs)
            self.control.should_evaluate = True
            self.control.should_save = False

            tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval = args
            metrics = self.evaluate(ignore_keys=ignore_keys_for_eval)
            self._report_to_hp_search(trial, self.state.global_step, metrics)
            if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                metric_to_check = self.args.metric_for_best_model
                if not metric_to_check.startswith("eval_"):
                    metric_to_check = f"eval_{metric_to_check}"
                self.lr_scheduler.step(metrics[metric_to_check])
            return
        return Trainer._maybe_log_save_evaluate(self, *args, **kwargs)

    def save_model(self, output_dir=None, _internal_call=False):
        output_dir = Path(output_dir or self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        adapter_state = collect_jamba_trainable_state(self.model)
        if not adapter_state:
            raise RuntimeError("Refusing to save an empty Jamba adapter checkpoint.")
        torch.save(
            {
                "adapter_state": adapter_state,
                "info": self.args.info,
            },
            output_dir / "jamba_adapter.pt",
        )
        with (output_dir / "adapter_keys.json").open("w", encoding="utf-8") as f:
            json.dump(sorted(adapter_state), f, indent=2)


def collect_jamba_trainable_state(model):
    """Collect every trainable Jamba parameter and required adapter buffer."""
    trainable_names = {
        name for name, param in model.named_parameters() if param.requires_grad
    }
    adapter_tokens = (".psca_wr.",)
    state = {}
    for name, value in model.state_dict().items():
        if name in trainable_names or any(token in name for token in adapter_tokens):
            state[name] = value.detach().cpu()
    return state


def prepare_generation_tokenizer(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if hasattr(tokenizer, "add_bos_token"):
        tokenizer.add_bos_token = False
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.sep_token is None:
        tokenizer.sep_token = "###"
    tokenizer.spider_use_chat_template = True
    return tokenizer


def configure_dataset_cache_namespace(tokenizer) -> str:
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    if backend_tokenizer is not None:
        backend_identity = backend_tokenizer.to_str()
    else:
        backend_identity = json.dumps(tokenizer.get_vocab(), sort_keys=True)
    identity = json.dumps(
        {
            "backend": backend_identity,
            "special_tokens_map": getattr(tokenizer, "special_tokens_map", {}),
            "sep_token": getattr(tokenizer, "sep_token", None),
            "sep_token_id": getattr(tokenizer, "sep_token_id", None),
            "eos_token": getattr(tokenizer, "eos_token", None),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "add_bos_token": getattr(tokenizer, "add_bos_token", None),
            # Legacy hash fields kept constant to reuse existing Spider caches.
            "jamba_use_chat_template": True,
            "jamba_samsum_prompt_version": "chat_summary_v1",
            "spider_use_chat_template": getattr(
                tokenizer, "spider_use_chat_template", False
            ),
        },
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    prefix = f"tokenizer_{digest}_"
    dataset_base.get_tokenizer_cache_prefix = lambda _tokenizer: prefix
    return prefix


def _stop_token_ids(tokenizer) -> set[int]:
    stop_ids = set()
    if tokenizer.eos_token_id is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    eom_token_id = tokenizer.convert_tokens_to_ids("<|eom|>")
    if eom_token_id is not None and eom_token_id >= 0:
        stop_ids.add(int(eom_token_id))
    return stop_ids


def validate_generation_labels(data_module, tokenizer, data_name: str, sample_count=3) -> None:
    dataset = data_module.dataset
    decoded_labels = []
    for index in range(min(int(sample_count), len(dataset))):
        label_ids = dataset[index]["label_ids"]
        label_ids = label_ids[label_ids >= 0]
        if label_ids.numel() == 0:
            raise RuntimeError(
                f"{data_name} generation labels are empty; check tokenizer cache."
            )
        if tokenizer.bos_token_id is not None and int(label_ids[0]) == tokenizer.bos_token_id:
            raise RuntimeError(
                f"{data_name} labels contain an automatic BOS token; Jamba must use "
                "Mamba-compatible add_bos_token=False encoding."
            )
        stop_ids = _stop_token_ids(tokenizer)
        last_label_id = int(label_ids[-1])
        if last_label_id not in stop_ids:
            raise RuntimeError(
                f"{data_name} labels do not end with a Jamba stop token: "
                f"last_id={last_label_id} stop_ids={sorted(stop_ids)}"
            )
        label = tokenizer.decode(label_ids, skip_special_tokens=True).strip()
        decoded_labels.append(label)
        if not label:
            raise RuntimeError(
                f"{data_name} eval labels decode to an empty string: "
                f"index={index} decoded_label={label!r}"
            )
        if data_name.startswith("spider"):
            lower_label = label.lower()
            if "select" not in lower_label or "from" not in lower_label:
                raise RuntimeError(
                    "Spider eval labels do not match the active tokenizer cache: "
                    f"index={index} decoded_label={label!r}"
                )
    print(
        "DATA_CACHE_OK "
        + json.dumps(
            {
                "data": data_name,
                "dataset_size": len(dataset),
                "decoded_labels": decoded_labels,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def make_generation_compute_metrics(dataset, tokenizer):
    def compute_metrics(eval_pred):
        eval_pred.preds = [
            tokenizer.decode(token_ids[token_ids >= 0], skip_special_tokens=True)
            for token_ids in eval_pred.pred_ids
        ]
        eval_pred.labels = [
            tokenizer.decode(token_ids[token_ids >= 0], skip_special_tokens=True)
            for token_ids in eval_pred.label_ids
        ]
        return dataset.compute_metrics(eval_pred)

    return compute_metrics


def dtype_from_name(name: str):
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def load_generation_model(args):
    config = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
    config.use_cache = False
    config.use_mamba_kernels = bool(args.use_mamba_kernels)
    if hasattr(config, "num_logits_to_keep"):
        config.num_logits_to_keep = 0

    compute_dtype = dtype_from_name(args.precision)
    kwargs = {
        "config": config,
        "torch_dtype": compute_dtype,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    if getattr(args, "attn_implementation", None):
        kwargs["attn_implementation"] = args.attn_implementation
    if getattr(args, "load_in_4bit", False) and getattr(args, "load_in_8bit", False):
        raise ValueError("Choose only one of --load_in_4bit or --load_in_8bit.")
    if getattr(args, "load_in_4bit", False):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    elif getattr(args, "load_in_8bit", False):
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    if args.device_map != "none":
        kwargs["device_map"] = args.device_map
        max_memory = {
            device: limit
            for device, limit in ((0, args.max_memory_gpu), ("cpu", args.max_memory_cpu))
            if limit is not None
        }
        if max_memory:
            kwargs["max_memory"] = max_memory
        kwargs["offload_folder"] = args.offload_folder
        kwargs["offload_state_dict"] = True

    model = AutoModelForCausalLM.from_pretrained(args.model_id, **kwargs)
    model.config.use_cache = False
    if hasattr(model.config, "num_logits_to_keep"):
        model.config.num_logits_to_keep = 0

    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if args.device_map == "none":
        model.to("cuda" if torch.cuda.is_available() else "cpu")

    return model


def load_adapter_checkpoint(model, checkpoint: str) -> Path:
    checkpoint_path = Path(checkpoint)
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "jamba_adapter.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Jamba adapter checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location="cpu")
    adapter_state = payload.get("adapter_state", payload)
    # Generation runs under torch.inference_mode().  A mutable adapter buffer
    # can consequently become an inference tensor after the first checkpoint,
    # and the next load_state_dict() then fails on its in-place copy.  Clone
    # only destination buffers represented in this adapter checkpoint back to
    # ordinary tensors before loading; model weights/checkpoints are untouched.
    adapter_keys = set(adapter_state)
    normalized_buffers = []
    for module_name, module in model.named_modules():
        for buffer_name, buffer in module._buffers.items():
            state_name = f"{module_name}.{buffer_name}" if module_name else buffer_name
            if (
                state_name not in adapter_keys
                or buffer is None
                or not torch.is_tensor(buffer)
                or not torch.is_inference(buffer)
            ):
                continue
            with torch.inference_mode(False):
                module._buffers[buffer_name] = buffer.detach().clone()
            normalized_buffers.append(state_name)
    if normalized_buffers:
        print(
            "ADAPTER_INFERENCE_BUFFERS_NORMALIZED "
            + json.dumps(sorted(normalized_buffers), ensure_ascii=False),
            flush=True,
        )
    incompatible = model.load_state_dict(adapter_state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            "Unexpected keys while loading Jamba adapter checkpoint: "
            f"{incompatible.unexpected_keys}"
        )
    print(
        "ADAPTER_CHECKPOINT_LOADED "
        + json.dumps(
            {
                "path": public_record_path(checkpoint_path),
                "num_adapter_tensors": len(adapter_state),
            },
            sort_keys=True,
        )
    )
    return checkpoint_path


def _train_generation(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["psca_wr"], required=True)
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_id", default="ai21labs/AI21-Jamba-Mini-1.5")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--max_memory_gpu", default=None)
    parser.add_argument("--max_memory_cpu", default=None)
    parser.add_argument("--offload_folder", default="tmp/jamba_spider_offload")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--load_in_4bit", type=lambda x: str(x).lower() in ("1", "true", "yes"), default=False)
    parser.add_argument("--load_in_8bit", type=lambda x: str(x).lower() in ("1", "true", "yes"), default=False)
    parser.add_argument("--use_mamba_kernels", type=lambda x: str(x).lower() in ("1", "true", "yes"), default=False)
    parser.add_argument("--gradient_checkpointing", type=lambda x: str(x).lower() in ("1", "true", "yes"), default=True)
    parser.add_argument(
        "--attn_implementation",
        choices=("eager", "sdpa", "flash_attention_2"),
        default=None,
    )
    parser.add_argument("--num_data_workers", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--eval_steps", type=int, default=None)
    parser.add_argument("--val_data_split", default=None)
    parser.add_argument("--eval_max_length", type=int, default=None)
    parser.add_argument("--adapter_checkpoint", default=None)
    parser.add_argument("--resume_checkpoint", default=None)
    parser.add_argument("--eval_only", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    cfg = load_yaml(args.cfg)
    cfg_eval_gen = cfg.get("eval_gen") or {"max_length": 1024, "min_length": 5, "num_beams": 5}
    cfg_eval_gen = dict(cfg_eval_gen)
    if args.eval_max_length is not None:
        cfg_eval_gen["max_length"] = max(1, int(args.eval_max_length))
    seed = int(cfg.get("seed", 42))
    batch_size = int(args.batch_size if args.batch_size is not None else cfg.get("batch_size", 4))
    eval_batch_size = int(args.eval_batch_size if args.eval_batch_size is not None else cfg.get("eval_batch_size", 1))
    learning_rate = float(args.learning_rate if args.learning_rate is not None else cfg.get("learning_rate", 5e-5))
    epochs = float(args.epochs if args.epochs is not None else cfg.get("num_epochs", 10))
    num_data_workers = int(args.num_data_workers if args.num_data_workers is not None else cfg.get("num_data_workers", 8))
    val_data_split = args.val_data_split or cfg.get("val_data_split", "val")
    data = cfg.get("data", "spider")
    if data != "spider":
        raise ValueError("Jamba generation supports only the released Spider task.")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    Path(args.offload_folder).mkdir(parents=True, exist_ok=True)
    tokenizer = prepare_generation_tokenizer(args.model_id)
    dataset_cache_prefix = configure_dataset_cache_namespace(tokenizer)
    model = load_generation_model(args)
    target_layers = inject_adapter(model, method=args.method, cfg=cfg, default_rank=16)
    adapter_checkpoint = args.adapter_checkpoint or args.resume_checkpoint
    loaded_checkpoint = None
    if adapter_checkpoint is not None:
        loaded_checkpoint = load_adapter_checkpoint(model, adapter_checkpoint)
    if args.eval_only and loaded_checkpoint is None:
        raise ValueError("--eval_only requires --adapter_checkpoint")
    params = count_parameters(model)

    run_config = {
        "method": args.method,
        "cfg": public_record_path(args.cfg),
        "model_id": public_record_path(args.model_id),
        "target_layers": target_layers,
        "parameters": params,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "eval_only": args.eval_only,
        "adapter_checkpoint": public_record_path(loaded_checkpoint),
        "resume_checkpoint": public_record_path(args.resume_checkpoint),
        "attn_implementation": args.attn_implementation,
        "seed": seed,
        "data": data,
        "val_data_split": val_data_split,
        "eval_gen": cfg_eval_gen,
        "generation_use_cache": True,
        "generation_num_logits_to_keep": 1,
        "generation_eos_token_id": getattr(model.generation_config, "eos_token_id", None),
        "tokenizer_sep_token": tokenizer.sep_token,
        "generation_prompt_format": (
            "jamba_chat_v1"
            if getattr(tokenizer, "spider_use_chat_template", False)
            else "mamba_separator"
        ),
        "dataset_cache_prefix": dataset_cache_prefix,
    }
    print("RUN_CONFIG " + json.dumps(run_config, ensure_ascii=False, sort_keys=True, default=str))

    train_data_module = None
    if not args.eval_only:
        train_data_module = load_dataset(
            data,
            tokenizer,
            "train",
            return_module=True,
            num_parallel_workers=num_data_workers,
            use_cache=True,
        )

    val_data_module = None
    val_data_module = load_dataset(
        data,
        tokenizer,
        val_data_split,
        mode="gen",
        return_module=True,
        num_parallel_workers=num_data_workers,
        use_cache=True,
    )
    validate_generation_labels(val_data_module, tokenizer, data)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_stem = data.split("_", 1)[0].replace("-", "_")
    run_config_file = output_dir / f"jamba_{data_stem}_run_config.json"
    with run_config_file.open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, sort_keys=True, default=str)
    with (output_dir / "jamba_run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, sort_keys=True, default=str)

    effective_batch_size = batch_size
    if train_data_module is None:
        its_per_epoch = 1
    else:
        its_per_epoch = max(1, int((len(train_data_module.dataset) + effective_batch_size - 1) // effective_batch_size))
    max_steps = int(epochs * its_per_epoch)
    eval_steps = (
        max(1, int(args.eval_steps))
        if args.eval_steps is not None
        else max(1, int(float(cfg.get("eval_epochs", 1)) * its_per_epoch))
    )

    generator = None if val_data_module is None else HFGenerateGenerator(tokenizer=tokenizer, seed=seed, use_cache=True, **cfg_eval_gen)
    trainer = JambaSpiderTrainer(
        model=model,
        train_dataset=train_data_module.dataset if train_data_module is not None else None,
        tokenizer=tokenizer,
        args=make_training_args(
            output_dir=str(output_dir),
            overwrite_output_dir=True,
            max_steps=max_steps,
            do_train=not args.eval_only,
            do_eval=True,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=eval_batch_size,
            gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 1)),
            learning_rate=learning_rate,
            optim=cfg.get("optim", "adamw_torch"),
            bf16=args.precision == "bf16",
            fp16=args.precision == "fp16",
            logging_steps=min(50, its_per_epoch),
            save_strategy="steps",
            evaluation_strategy="steps",
            save_steps=eval_steps,
            eval_steps=eval_steps,
            save_total_limit=None,
            report_to=[],
            remove_unused_columns=False,
            dataloader_num_workers=num_data_workers,
            dataloader_prefetch_factor=2 if num_data_workers > 0 else None,
            eval_accumulation_steps=128,
            seed=seed,
            data_seed=seed,
            run_name=f"jamba_{data_stem}_{args.method}",
            label_names=["label_ids"],
            info=run_config,
        ),
        data_collator=(train_data_module or val_data_module).data_collator,
        eval_dataset=val_data_module.dataset if val_data_module is not None else None,
        compute_metrics=make_generation_compute_metrics(val_data_module.dataset, tokenizer) if val_data_module is not None else None,
        eval_generator=generator,
        skip_metrics=False,
        callbacks=[JsonlMetricCallback()],
    )
    if val_data_module is not None:
        trainer.preprocess_logits_for_metrics = val_data_module.dataset.preprocess_logits_for_metrics
    if args.eval_only:
        checkpoint_dir = loaded_checkpoint.parent
        if checkpoint_dir.name.startswith("checkpoint-"):
            trainer.state.global_step = int(checkpoint_dir.name.removeprefix("checkpoint-"))
        trainer.evaluate()
    else:
        trainer.train(resume_from_checkpoint=args.resume_checkpoint)

    result = {
        **run_config,
        "log_history": trainer.state.log_history,
        "global_step": trainer.state.global_step,
    }
    result_file = output_dir / f"jamba_{data_stem}_result.json"
    with result_file.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True, default=str)
    with (output_dir / "jamba_result.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True, default=str)
    with (output_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True, default=str)
    print("FINAL_RESULT " + json.dumps(result, ensure_ascii=False, sort_keys=True, default=str))


def train_generation(argv=None):
    with _generation_compatibility():
        return _train_generation(argv)


def main(argv=None):
    """Direct invocation for the original task-specific CLI options."""
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--cfg")
    selector.add_argument("--task")
    selected, _ = selector.parse_known_args(argv)
    cfg = load_yaml(selected.cfg)
    task = str(selected.task or cfg_pick(cfg, "data", "task_name", "task", default="spider")).lower()
    if task.startswith("glue_") or task in {"rte", "mrpc", "cola", "sst2", "qnli", "qqp", "mnli"}:
        return train_glue(argv)
    return train_generation(argv)


if __name__ == "__main__":
    main()
