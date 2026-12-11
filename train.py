"""Unified training entry point for the released experiments."""

import argparse
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from transformers import TrainingArguments

from dataset import load_dataset
from modules import (
    MambaLMHeadModelPeft,
    MambaPeft,
    get_trainable_parameters_ratio,
    load_mamba,
)
from modules.generation import create_generator
from modules.linear_lora import LinearLoRAConfig, inject_lora_linear_adapters, print_lora_summary, is_lora_param_name
from modules.psca_wr import (
    PSCAWRConfig,
    freeze_lm_head_weight_for_psca_wr,
    inject_psca_wr_adapters,
    is_psca_wr_config_dict,
    mark_only_psca_wr_as_trainable,
    merge_psca_wr_config,
    print_psca_wr_summary,
)
from trainer.mamba_trainer import MambaTrainer, MambaTrainingArguments
from utils.paths import clear_release_output_dir, public_record_path


def make_mamba_training_args(**kwargs):
    """Bridge the evaluation-strategy rename across Transformers versions."""
    fields = TrainingArguments.__dataclass_fields__
    if "eval_strategy" in fields and "evaluation_strategy" in kwargs:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    if kwargs.get("data_seed") is not None:
        try:
            from accelerate import __version__ as accelerate_version
            from packaging.version import Version

            if Version(accelerate_version) < Version("1.1.0"):
                kwargs.pop("data_seed")
        except (ImportError, ValueError):
            pass
    return MambaTrainingArguments(**kwargs)


def set_global_seed(seed):
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def normalize_data_name(task_name):
    task_name = str(task_name).removeprefix("glue_")
    return f"glue_{task_name}"


def load_peft_config_dict(peft_path):
    if peft_path is None:
        return None
    with open(peft_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_default_best_metric(data):
    task = str(data).removeprefix("glue_")
    if task == "cola":
        return "matthews_correlation"
    if task in ("mnli", "qnli", "rte", "sst2"):
        return "accuracy"
    if task == "mrpc":
        return "eval_accuracy"
    if task == "qqp":
        return "accuracy"
    if task == "dart":
        return "meteor"
    return None


def get_peft_attr(config, name, default=None):
    return getattr(config, name, default) if config is not None else default


def get_parameter_counts(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable, trainable / total if total else 0.0


def list_checkpoint_dirs(output_dir):
    checkpoints = []
    for child in Path(output_dir).glob("checkpoint-*"):
        if not child.is_dir():
            continue
        try:
            step = int(child.name.removeprefix("checkpoint-"))
        except ValueError:
            step = -1
        checkpoints.append((step, child))
    return [path for _, path in sorted(checkpoints)]


def resolve_resume_checkpoint(args):
    output_dir = Path(args.output_dir)
    checkpoints = list_checkpoint_dirs(output_dir)
    if args.overwrite and args.resume:
        raise ValueError("--overwrite and --resume cannot be used together.")
    existing_cfg = output_dir / "cfg.yaml"
    if existing_cfg.is_file():
        with existing_cfg.open(encoding="utf-8") as f:
            saved = yaml.safe_load(f) or {}
        previous_mode = LinearLoRAConfig.from_dict(saved).use_lora
        if previous_mode != bool(args.use_lora):
            raise ValueError("Output directory belongs to a different LoRA mode; choose another --output_dir.")
    if args.overwrite:
        clear_release_output_dir(output_dir)
        return None
    if not (output_dir / "cfg.yaml").exists():
        return None
    if not args.resume:
        raise FileExistsError(
            f"{output_dir / 'cfg.yaml'} already exists; use --resume or choose another output directory."
        )
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint-* directory found in {output_dir}.")
    return str(checkpoints[-1])


def save_results_json(args, method_name, peft_config, trainer):
    _, trainable_params, trainable_ratio = get_parameter_counts(trainer.model)
    from modules.psca_wr import _is_small_classifier_param
    psca_count = sum(p.numel() for n, p in trainer.model.named_parameters() if p.requires_grad and (".psca_wr." in n.lower() or "psca_" in n.lower()))
    classifier_count = sum(p.numel() for n, p in trainer.model.named_parameters() if p.requires_grad and _is_small_classifier_param(n))
    eval_logs = [
        log
        for log in trainer.state.log_history
        if isinstance(log, dict) and any(str(key).startswith("eval_") for key in log)
    ]
    eval_metrics_by_step = [
        {
            "step": log.get("step"),
            "epoch": log.get("epoch"),
            **{key: value for key, value in log.items() if str(key).startswith("eval_")},
        }
        for log in eval_logs
    ]
    best_log = eval_logs[-1] if eval_logs else {}
    metric_key = getattr(args, "metric_for_best_model", None)
    if metric_key and not str(metric_key).startswith("eval_"):
        metric_key = f"eval_{metric_key}"
    if metric_key and trainer.state.best_metric is not None:
        candidates = [log for log in eval_logs if metric_key in log]
        if candidates:
            best_log = min(
                candidates,
                key=lambda log: abs(float(log[metric_key]) - float(trainer.state.best_metric)),
            )

    payload = {
        "task": args.data,
        "method": method_name,
        "seed": args.seed,
        "model": public_record_path(args.model),
        "config": public_record_path(args.cfg_path),
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "num_train_epochs": args.num_epochs,
        "best_checkpoint": public_record_path(trainer.state.best_model_checkpoint),
        "best_metric_name": args.metric_for_best_model,
        "best_metric": trainer.state.best_metric,
        "eval_metrics": {
            key.removeprefix("eval_"): value
            for key, value in best_log.items()
            if str(key).startswith("eval_")
        },
        "eval_metrics_by_step": eval_metrics_by_step,
        "trainable_params": trainable_params,
        "trainable_ratio": trainable_ratio,
        "psca_rank": get_peft_attr(peft_config, "psca_rank"),
        "psca_alpha": get_peft_attr(peft_config, "psca_alpha"),
        "psca_mamba2_bc_head_type": get_peft_attr(peft_config, "psca_mamba2_bc_head_type"),
        "use_lora": args.use_lora,
        "lora_rank": get_peft_attr(peft_config, "lora_rank"),
        "lora_alpha": get_peft_attr(peft_config, "lora_alpha"),
        "lora_dropout": get_peft_attr(peft_config, "lora_dropout"),
        "lora_target_modules": get_peft_attr(peft_config, "lora_target_modules"),
        "lora_trainable_params": sum(p.numel() for n, p in trainer.model.named_parameters() if p.requires_grad and is_lora_param_name(n)),
        "psca_wr_trainable_params": psca_count,
        "classifier_trainable_params": classifier_count,
    }

    def json_default(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.generic):
            return value.item()
        if torch.is_tensor(value):
            return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
        return str(value)

    with open(Path(args.output_dir) / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=json_default)


def configure_adapters(model, args, peft_config_dict):
    explicit_keys = set(args._explicit_keys)
    psca_overrides = {
        key: getattr(args, key)
        for key in PSCAWRConfig.__dataclass_fields__
        if key in explicit_keys and hasattr(args, key)
    }
    if str(args.method).lower() in ("psca_wr", "psca-wr"):
        psca_overrides["method"] = args.method
    psca_config = merge_psca_wr_config(peft_config_dict, SimpleNamespace(**psca_overrides))
    if not psca_config.use_psca_wr:
        raise ValueError("This package only supports PSCA-WR.")
    if args.peft and not is_psca_wr_config_dict(peft_config_dict):
        raise ValueError("Expected a PSCA-WR configuration.")
    target_layers = inject_psca_wr_adapters(model, psca_config)
    method = "psca_wr"
    payload = {"method": method, **psca_config.to_dict()}
    lora_config = LinearLoRAConfig.from_dict(vars(args))
    if lora_config.use_lora:
        lora_targets = inject_lora_linear_adapters(model, lora_config)
        method += "_lora_inoutproj"
        payload.update(lora_config.to_dict())
        payload["method"] = method
    model.peft_args = {"peft": payload}
    mark_only_psca_wr_as_trainable(model, train_classifier=True, train_lora=lora_config.use_lora)
    if lora_config.use_lora:
        print_lora_summary(model, lora_config, lora_targets)
    freeze_lm_head_weight_for_psca_wr(model)
    print_psca_wr_summary(model, psca_config, target_layers)
    return model, SimpleNamespace(**payload), method


def run_train(args):
    set_global_seed(args.seed)
    resume_checkpoint = resolve_resume_checkpoint(args)

    if str(args.method).lower() not in {"psca_wr", "psca-wr"}:
        raise ValueError("This package only supports PSCA-WR.")
    peft_config_dict = load_peft_config_dict(args.peft)
    model_kwargs = {
        "dtype": {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.prec],
        "device": "cuda",
        "use_fast_path": False,
        "mamba_cls": MambaPeft,
        "backend": args.backend,
    }
    model_family = "mamba2" if "mamba2" in str(args.model).lower().replace("-", "").replace("_", "") else "mamba1"
    if model_family == "mamba2":
        if args.backend != "cuda":
            raise ValueError("Mamba-2 requires its native SSD CUDA/Triton backend.")
        try:
            from mamba_ssm.modules.mamba2 import Mamba2
            from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
        except ImportError as exc:
            raise RuntimeError("Mamba-2 requires the separate Mamba-2 environment: bash scripts/setup_environment.sh mamba2") from exc
        model_kwargs.pop("mamba_cls")
        model_kwargs.pop("use_fast_path")
        model_kwargs.pop("backend")
    else:
        import mamba_ssm
        if str(mamba_ssm.__version__) != "1.1.3.post1":
            raise RuntimeError("Mamba-1 requires the bundled SOT-aligned Mamba-1 environment: bash scripts/setup_environment.sh mamba1")
    loaded = load_mamba(args.model, cls=MambaLMHeadModelPeft, **model_kwargs)
    model, tokenizer = loaded["model"], loaded["tokenizer"]
    expected_cls = Mamba2 if model_family == "mamba2" else MambaPeft
    blocks = model.get_mamba_blocks()
    if not blocks or not all(isinstance(block, expected_cls) for block in blocks):
        raise RuntimeError(f"Loaded backbone does not match requested {model_family} architecture.")

    model, peft_config, method_name = configure_adapters(model, args, peft_config_dict)

    print(f"Task: {args.data}")
    print(f"Method: {method_name}")
    print(f"Seed: {args.seed}")

    dataset_kwargs = dict(getattr(args, "train_kwargs", {}) or {})
    if "max_length" in dataset_kwargs:
        if "max_seqlen" in dataset_kwargs:
            raise ValueError("train_kwargs cannot contain both max_length and max_seqlen.")
        dataset_kwargs["max_seqlen"] = dataset_kwargs.pop("max_length")
    train_data_module = load_dataset(
        args.data,
        tokenizer,
        "train",
        return_module=True,
        num_parallel_workers=args.num_data_workers,
        **dataset_kwargs,
    )
    val_data_module = load_dataset(
        args.val_data or args.data,
        tokenizer,
        args.val_data_split,
        mode="lm" if args.eval_gen is None else "gen",
        return_module=True,
        num_parallel_workers=args.num_data_workers,
        **dataset_kwargs,
    )

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    saved_config = {key: value for key, value in vars(args).items() if not key.startswith("_")}
    saved_config["cfg_path"] = public_record_path(saved_config.get("cfg_path"))
    saved_config["output_dir"] = public_record_path(saved_config.get("output_dir"))
    saved_config["model"] = public_record_path(saved_config.get("model"))
    saved_config["peft"] = public_record_path(saved_config.get("peft"))
    with open(Path(args.output_dir) / "cfg.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(saved_config, f, sort_keys=False)

    eval_generator = create_generator(tokenizer, **args.eval_gen) if args.eval_gen else None
    effective_batch_size = args.batch_size * args.gradient_accumulation_steps
    steps_per_epoch = max(1, int(np.ceil(len(train_data_module.dataset) / effective_batch_size)))
    logging_steps = min(50, steps_per_epoch)
    workers = int(args.num_data_workers)
    run_name = args.run_name or f"{args.data}-{method_name}-seed{args.seed}"

    trainer = MambaTrainer(
        model=model,
        train_dataset=train_data_module.dataset,
        tokenizer=tokenizer,
        args=make_mamba_training_args(
            learning_rate=args.learning_rate,
            max_steps=int(args.num_epochs * steps_per_epoch),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            optim=args.optim,
            output_dir=args.output_dir,
            overwrite_output_dir=args.overwrite,
            remove_unused_columns=False,
            logging_steps=logging_steps,
            dataloader_num_workers=workers,
            dataloader_prefetch_factor=2 if workers > 0 else None,
            eval_accumulation_steps=128,
            info={
                "trainable_params": get_trainable_parameters_ratio(model),
                "task": args.data,
                "method": method_name,
                "seed": args.seed,
                "config": public_record_path(args.cfg_path),
            },
            save_strategy="steps" if not args.no_save else "no",
            evaluation_strategy="steps",
            save_steps=int(args.eval_epochs * steps_per_epoch),
            eval_steps=int(args.eval_epochs * steps_per_epoch),
            load_best_model_at_end=False,
            metric_for_best_model=args.metric_for_best_model,
            greater_is_better=True,
            dataloader_drop_last=(
                args.eval_gen is None
            ),
            seed=args.seed,
            data_seed=args.data_seed,
            run_name=run_name,
            report_to=[],
        ),
        compute_metrics=val_data_module.dataset.compute_metrics,
        data_collator=train_data_module.data_collator,
        eval_dataset=val_data_module.dataset,
        eval_generator=eval_generator,
        min_eval_metric_after_epoch=args.min_eval_metric_after_epoch,
        skip_metrics=False,
    )
    trainer.preprocess_logits_for_metrics = val_data_module.dataset.preprocess_logits_for_metrics
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Best validation score: {trainer.state.best_metric}")
    save_results_json(args, method_name, peft_config, trainer)


def get_output_path_for_cfg(cfg_path):
    path = Path(cfg_path)
    return Path("outputs") / path.parent.name / path.stem


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", required=True, help="Experiment YAML file.")
    parser.add_argument("--overwrite", action="store_true", help="Start a fresh run in output_dir.")
    parser.add_argument("--resume", action="store_true", help="Resume the newest checkpoint in output_dir.")
    parser.add_argument("--device", help="CUDA device index exposed to this process.")
    parser.add_argument("--model")
    parser.add_argument("--model_name_or_path")
    parser.add_argument("--task_name")
    parser.add_argument("--method")
    parser.add_argument("--peft")
    parser.add_argument("--prec", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--backend", choices=("cuda", "ref"))
    parser.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--load_in_8bit", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--data_seed", type=int)
    parser.add_argument("--output_dir")
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--eval_batch_size", type=int)
    parser.add_argument("--num_data_workers", type=int)
    parser.add_argument("--num_train_epochs", type=int)
    parser.add_argument("--num_epochs", type=int)
    parser.add_argument("--metric_for_best_model")
    parser.add_argument("--val_data")
    parser.add_argument("--val_data_split")
    parser.add_argument("--use_psca_wr", action="store_true", default=None)
    parser.add_argument("--use_lora", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable/disable Mamba-1 Projector LoRA on top of PSCA-WR.")
    parser.add_argument("--lora_rank", type=int)
    parser.add_argument("--lora_alpha", type=float)
    parser.add_argument("--lora_dropout", type=float)
    parser.add_argument("--psca_rank", type=int)
    parser.add_argument("--psca_alpha", type=float)
    parser.add_argument("--psca_dropout", type=float)
    parser.add_argument("--psca_target_modules", nargs="*")
    parser.add_argument("--psca_projector_scale", type=float)
    parser.add_argument("--psca_mamba2_condition_source", choices=("x", "r"))
    parser.add_argument("--psca_mamba2_bc_head_type", choices=("dense", "lowrank"))
    parser.add_argument("--psca_mamba2_bc_rank", type=int)
    return parser


DEFAULTS = {
    "tokenizer": "EleutherAI/gpt-neox-20b",
    "learning_rate": 5e-5,
    "batch_size": 4,
    "eval_batch_size": 1,
    "gradient_accumulation_steps": 1,
    "optim": "adamw_torch",
    "peft": None,
    "eval_epochs": 1,
    "val_data": None,
    "val_data_split": "val",
    "no_save": False,
    "backend": "cuda",
    "prec": "bf16",
    "num_data_workers": 8,
    "eval_gen": None,
    "train_kwargs": {},
    "min_eval_metric_after_epoch": None,
    "seed": 42,
    "data_seed": None,
    "metric_for_best_model": None,
    "method": None,
    "use_psca_wr": False,
    "use_lora": False,
    "lora_rank": 8,
    "lora_alpha": 8.0,
    "lora_dropout": 0.1,
    "lora_target_modules": ["in_proj_x", "in_proj_z", "out_proj"],
    "psca_rank": 8,
    "psca_alpha": 1.0,
    "psca_dropout": 0.0,
    "psca_target_modules": "all",
    "psca_projector_scale": 0.01,
    "psca_mamba2_condition_source": "x",
    "psca_mamba2_bc_head_type": "lowrank",
    "psca_mamba2_bc_rank": 8,
    "run_name": None,
}


def main():
    parser = build_parser()
    cli = parser.parse_args()
    if cli.device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = cli.device

    with open(cli.cfg, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    # Match the dispatcher's model-override precedence without importing the
    # Jamba backend for native Mamba runs.
    model_override = next((v for v in (cli.model_name_or_path, cli.model) if v is not None), None)
    model_id = model_override or next(
        (config[k] for k in ("model", "model_name_or_path", "model_id") if config.get(k) is not None), None
    )
    if "jamba" in str(model_id or "").lower():
        lora_enabled = cli.use_lora if cli.use_lora is not None else config.get("use_lora", False)
        if LinearLoRAConfig.from_dict({"use_lora": lora_enabled}).use_lora:
            raise ValueError("Projector LoRA is supported only for Mamba-1, not Jamba.")
        from scripts.train_jamba import run_jamba_config

        return run_jamba_config(cli.cfg, config, vars(cli))

    cli_values = {
        key: value
        for key, value in vars(cli).items()
        if value is not None and key not in ("cfg", "device")
    }
    explicit_keys = set(config) | set(cli_values)
    output_dir = cli_values.get("output_dir") or config.get("output_dir") or get_output_path_for_cfg(cli.cfg)
    values = {
        **DEFAULTS,
        **config,
        **cli_values,
        "output_dir": str(output_dir),
        "cfg_path": cli.cfg,
        "_explicit_keys": explicit_keys,
        "overwrite": bool(cli.overwrite),
        "resume": bool(cli.resume),
    }
    if values.get("model_name_or_path"):
        values["model"] = values["model_name_or_path"]
    values["use_lora"] = LinearLoRAConfig.from_dict(values).use_lora
    if values["use_lora"]:
        if "mamba2" in str(values.get("model", "")).lower().replace("-", "").replace("_", ""):
            raise ValueError("Projector LoRA is supported only for Mamba-1, not Mamba-2.")
        if cli.output_dir is None:
            path = Path(values["output_dir"])
            parts = path.parts
            values["output_dir"] = str(Path(*["psca_wr_lora" if part == "psca_wr" else part for part in parts]) if "psca_wr" in parts else path / "psca_wr_lora")
    if values.get("task_name"):
        values["data"] = normalize_data_name(values["task_name"])
    if values.get("num_train_epochs") is not None:
        values["num_epochs"] = values["num_train_epochs"]
    values["data_seed"] = values.get("data_seed") or values["seed"]
    if values["metric_for_best_model"] is None:
        values["metric_for_best_model"] = get_default_best_metric(values["data"])

    run_train(SimpleNamespace(**values))


if __name__ == "__main__":
    main()
