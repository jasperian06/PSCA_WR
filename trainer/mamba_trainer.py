"""Trainer extensions required by Mamba language-model fine-tuning."""

import csv
import json
import os
import pickle
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn.modules import Module
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.optimizer import Optimizer
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import Trainer
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer import logger
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_utils import EvalPrediction
from transformers.training_args import TrainingArguments

from modules import load_mamba, save_mamba
from trainer.loss import Accuracy, CrossEntropy


class MambaEvalPrediction:
    def __init__(
        self,
        tokenizer=None,
        input_ids=None,
        pred_ids=None,
        label_ids=None,
        save_file=None,
        remove_eos=False,
    ):
        self.tokenizer = tokenizer
        self.inputs = (
            tokenizer.batch_decode(self._trim_batch(input_ids, tokenizer.pad_token_id))
            if input_ids is not None and remove_eos
            else tokenizer.batch_decode(input_ids) if input_ids is not None else None
        )
        self.preds = (
            tokenizer.batch_decode(self._trim_batch(pred_ids, tokenizer.eos_token_id))
            if pred_ids is not None and remove_eos
            else tokenizer.batch_decode(pred_ids) if pred_ids is not None else None
        )
        self.labels = (
            tokenizer.batch_decode(self._trim_batch(label_ids, tokenizer.eos_token_id))
            if label_ids is not None and remove_eos
            else tokenizer.batch_decode(label_ids) if label_ids is not None else None
        )
        self.input_ids = [tensor.cpu().numpy() for tensor in input_ids] if input_ids is not None else None
        self.pred_ids = [tensor.cpu().numpy() for tensor in pred_ids] if pred_ids is not None else None
        self.label_ids = [tensor.cpu().numpy() for tensor in label_ids] if label_ids is not None else None
        self.save_file = save_file

    @staticmethod
    def _trim_batch(batch, token_id):
        trimmed = []
        for item in batch:
            item = item[item >= 0]
            while len(item) > 0 and token_id is not None and item[-1] == token_id:
                item = item[:-1]
            trimmed.append(item)
        return trimmed

    @classmethod
    def from_file(cls, path):
        prediction = cls()
        with open(path, "r", encoding="utf-8") as f:
            state = yaml.safe_load(f)
        prediction.inputs = state["inputs"]
        prediction.preds = state["preds"]
        prediction.labels = state["labels"]
        prediction.input_ids = [np.array(item) for item in state["input_ids"]]
        prediction.pred_ids = [np.array(item) for item in state["pred_ids"]]
        prediction.label_ids = [np.array(item) for item in state["label_ids"]]
        prediction.save_file = path
        return prediction

    def save(self, path=None):
        path = Path(path or self.save_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "inputs": self.inputs,
            "preds": self.preds,
            "labels": self.labels,
            "input_ids": [item.astype(int).tolist() for item in self.input_ids],
            "pred_ids": [item.astype(int).tolist() for item in self.pred_ids],
            "label_ids": [item.astype(int).tolist() for item in self.label_ids],
        }
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(state, f, sort_keys=False)


class TrainLossEarlyStop:
    def __init__(self, nan_limit=10):
        self.nan_limit = nan_limit
        self.consecutive_invalid = 0
        self.should_stop = False

    def __call__(self, control, train_loss):
        value = float(train_loss.detach().cpu())
        if np.isnan(value) or value <= 1e-6:
            self.consecutive_invalid += 1
            if self.consecutive_invalid >= self.nan_limit:
                self.should_stop = True
                control.should_training_stop = True
        else:
            self.consecutive_invalid = 0


class BadEvalEarlyStop:
    def __init__(self, eval_after_epochs, metric=None):
        self.eval_after_epochs = eval_after_epochs
        self.metric = metric

    def __call__(self, control, metrics):
        epoch = int(metrics["epoch"])
        if epoch not in self.eval_after_epochs:
            return
        metric = self.metric or next(iter(metrics))
        if metrics[metric] < self.eval_after_epochs[epoch]:
            control.should_training_stop = True


@dataclass
class MambaTrainingArguments(TrainingArguments):
    info: Dict[str, Any] = field(default=None)


class MambaTrainer(Trainer):
    def __init__(
        self,
        model: Union[PreTrainedModel, Module] = None,
        args: TrainingArguments = None,
        data_collator: Any = None,
        train_dataset: Dataset = None,
        eval_dataset: Union[Dataset, Dict[str, Dataset]] = None,
        tokenizer: PreTrainedTokenizerBase = None,
        model_init: Callable[[], PreTrainedModel] = None,
        compute_metrics: Callable[[EvalPrediction], Dict] = None,
        callbacks: List[TrainerCallback] = None,
        optimizers: Tuple[Optimizer, LambdaLR] = (None, None),
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = None,
        eval_generator=None,
        min_eval_metric_after_epoch=None,
        skip_metrics=False,
    ):
        callbacks = [] if callbacks is None else callbacks
        if eval_dataset is not None:
            args.eval_do_concat_batches = eval_dataset.eval_do_concat_batches

        processing_argument = {}
        if "processing_class" in Trainer.__init__.__code__.co_names:
            processing_argument["processing_class"] = tokenizer
        else:
            processing_argument["tokenizer"] = tokenizer
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            model_init=model_init,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            **processing_argument,
        )
        self.train_crit = CrossEntropy()
        self.val_crits = [Accuracy()]
        self.train_loss_early_stop = TrainLossEarlyStop()
        self.eval_generator = eval_generator
        self.skip_metrics = skip_metrics
        self.min_eval_metric_after_epoch_early_stop = (
            BadEvalEarlyStop(min_eval_metric_after_epoch)
            if min_eval_metric_after_epoch is not None
            else None
        )


    def _forward(self, model, inputs):
        input_ids = inputs["input_ids"]
        label_ids = inputs["label_ids"]
        additional_inputs = {}
        if "attention_mask" in inputs:
            additional_inputs["attention_mask"] = inputs["attention_mask"]
        outputs = model(input_ids, **additional_inputs)
        lm_logits = outputs.logits
        if lm_logits.ndim != 3 or label_ids.ndim != 2 or lm_logits.shape[:2] != label_ids.shape:
            raise ValueError(
                f"Logits/labels length mismatch: logits={tuple(lm_logits.shape)}, "
                f"labels={tuple(label_ids.shape)}."
            )
        return input_ids, label_ids, lm_logits, outputs

    def compute_loss(self, model, inputs, return_outputs=False, *args, **kwargs):
        _, label_ids, lm_logits, outputs = self._forward(model, inputs)
        loss = self.train_crit(lm_logits, label_ids)

        if getattr(model, "should_training_stop", False):
            if hasattr(model, "save_config"):
                model.save_config(self.args.output_dir)
                self.control.should_training_stop = True
        self.train_loss_early_stop(self.control, loss)
        return (loss, outputs) if return_outputs else loss

    @torch.no_grad()
    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        model.eval()
        _, label_ids, lm_logits, _ = self._forward(model, inputs)
        loss = self.train_crit(lm_logits, label_ids)
        logits_valid, labels_valid = [], []
        for sample_logits, sample_labels in zip(lm_logits, label_ids):
            valid = sample_labels != self.train_crit.ignore_index
            logits_valid.append(sample_logits[valid])
            labels_valid.append(sample_labels[valid])
        if getattr(self.eval_dataset, "eval_all_logits", None) is not None:
            if any(item.numel() != 1 for item in labels_valid):
                raise ValueError("GLUE requires exactly one supervised label token per example.")
            return loss, torch.cat(logits_valid, dim=0), torch.cat(labels_valid, dim=0)
        return loss, logits_valid, labels_valid

    def generation_step(self, generator, model, inputs):
        input_ids, label_ids = inputs["input_ids"], inputs["label_ids"]
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None or input_ids.shape[0] == 1:
            return generator(model, input_ids), label_ids

        lengths = attention_mask.long().sum(dim=1)
        if torch.all(lengths == input_ids.shape[1]).item():
            return generator(model, input_ids), label_ids

        output_ids = [None] * input_ids.shape[0]
        for length in torch.unique(lengths, sorted=True):
            length_value = int(length.item())
            if length_value <= 0:
                continue
            indices = torch.nonzero(lengths == length, as_tuple=False).flatten()
            group_input_ids = input_ids.index_select(0, indices)[:, :length_value]
            group_outputs = generator(model, group_input_ids)
            for original_index, prediction in zip(indices.tolist(), group_outputs):
                output_ids[original_index] = prediction
        if any(prediction is None for prediction in output_ids):
            raise RuntimeError("Generation failed for at least one evaluation sample.")
        return output_ids, label_ids

    def save_model(self, output_dir, _internal_call=False):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        save_mamba(self.model, output_dir)

    def _maybe_log_save_evaluate(self, *args, **kwargs):
        if self.train_loss_early_stop.should_stop:
            self.control.should_evaluate = False
        return super()._maybe_log_save_evaluate(*args, **kwargs)

    def load_model(self, path):
        self.model = load_mamba(path)["model"]

    def _resolve_mamba_checkpoint(self, checkpoint):
        if checkpoint is not True:
            return str(checkpoint)
        checkpoints = []
        for child in Path(self.args.output_dir).glob("checkpoint-*"):
            if not child.is_dir():
                continue
            try:
                step = int(child.name.removeprefix("checkpoint-"))
            except ValueError:
                step = -1
            checkpoints.append((step, child))
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoint found in {self.args.output_dir}.")
        return str(sorted(checkpoints)[-1][1])

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        if model is not None:
            raise ValueError("Loading into a separate model instance is not supported.")
        checkpoint = self._resolve_mamba_checkpoint(resume_from_checkpoint)
        state = load_mamba(checkpoint)["model"].state_dict()
        self.model.load_state_dict(state)
        logger.info(f"Loading model from {checkpoint}.")

    def _load_rng_state(self, checkpoint):
        try:
            return super()._load_rng_state(checkpoint)
        except pickle.UnpicklingError as exc:
            if "Weights only load failed" not in str(exc):
                raise
            load_error = exc

        checkpoint_path = Path(checkpoint).resolve()
        output_path = Path(self.args.output_dir).resolve()
        if checkpoint_path.parent != output_path or not checkpoint_path.name.startswith("checkpoint-"):
            raise RuntimeError(f"Refusing legacy RNG-state loading from {checkpoint_path}.") from load_error
        rng_name = f"rng_state_{self.args.process_index}.pth" if self.args.world_size > 1 else "rng_state.pth"
        rng_file = checkpoint_path / rng_name
        if not rng_file.is_file():
            logger.warning(f"RNG state file not found: {rng_file}")
            return
        state = torch.load(rng_file, map_location="cpu", weights_only=False)
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.random.set_rng_state(state["cpu"])
        if torch.cuda.is_available() and "cuda" in state:
            if self.args.world_size > 1:
                torch.cuda.random.set_rng_state_all(state["cuda"])
            else:
                torch.cuda.random.set_rng_state(state["cuda"])

    def _get_collator_with_removed_columns(self, data_collator, description=None):
        return data_collator


    @staticmethod
    def _jsonable(value):
        if isinstance(value, np.generic):
            return value.item()
        if torch.is_tensor(value):
            return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
        return value

    def _write_eval_metrics_history(self, latest_metrics=None):
        rows = {}
        for log in self.state.log_history:
            if not isinstance(log, dict):
                continue
            eval_items = {key: self._jsonable(value) for key, value in log.items() if str(key).startswith("eval_")}
            if not eval_items:
                continue
            step = int(log.get("step", self.state.global_step) or 0)
            rows.setdefault(step, {"step": step, "epoch": self._jsonable(log.get("epoch"))}).update(eval_items)
        if latest_metrics:
            step = int(self.state.global_step or 0)
            rows.setdefault(step, {"step": step, "epoch": self._jsonable(self.state.epoch)}).update(
                {key: self._jsonable(value) for key, value in latest_metrics.items() if str(key).startswith("eval_")}
            )
        ordered = [rows[step] for step in sorted(rows)]
        if not ordered:
            return
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "eval_metrics_by_step.json", "w", encoding="utf-8") as f:
            json.dump(ordered, f, indent=2, sort_keys=True)
        fieldnames = ["step", "epoch"] + sorted(
            {key for row in ordered for key in row if key not in ("step", "epoch")}
        )
        with open(output_dir / "eval_metrics_by_step.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows({key: row.get(key) for key in fieldnames} for row in ordered)

    def _evaluate_default(self, eval_dataset, ignore_keys, metric_key_prefix):
        data = self.eval_dataset if eval_dataset is None else eval_dataset
        if data is not None:
            data.save_pred_file = str(Path(self.args.output_dir) / f"predictions-{self.state.global_step}.dat")
        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        if data is not None:
            data.save_pred_file = None
        return metrics

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        if self.eval_generator is not None:
            metrics = self.evaluate_generation(self.eval_generator, metric_key_prefix=metric_key_prefix)
        else:
            metrics = self._evaluate_default(eval_dataset, ignore_keys, metric_key_prefix)
        if self.min_eval_metric_after_epoch_early_stop is not None:
            self.min_eval_metric_after_epoch_early_stop(self.control, metrics)
        self._write_eval_metrics_history(metrics)
        return metrics


    @torch.no_grad()
    def evaluate_generation(
        self,
        generator,
        use_cache=True,
        skip_metrics=None,
        metric_key_prefix="eval",
        pred_out_file=None,
    ):
        skip_metrics = self.skip_metrics if skip_metrics is None else skip_metrics
        prediction_file = Path(pred_out_file) if pred_out_file else Path(self.args.output_dir) / f"predictions-{self.state.global_step}.yaml"
        if not use_cache or not prediction_file.is_file():
            self.model.eval()
            input_ids_all, pred_ids_all, label_ids_all = [], [], []
            for inputs in tqdm(self.get_eval_dataloader(), desc="Evaluate"):
                pred_ids, label_ids = self.generation_step(generator, self.model, inputs)
                input_ids_all.extend(inputs["input_ids"])
                pred_ids_all.extend(pred_ids)
                label_ids_all.extend(label_ids)
            prediction = MambaEvalPrediction(
                generator.tokenizer,
                input_ids_all,
                pred_ids_all,
                label_ids_all,
                save_file=prediction_file,
                remove_eos=True,
            )
            prediction.save()
        if skip_metrics:
            return None
        prediction = MambaEvalPrediction.from_file(prediction_file)
        metrics = self.compute_metrics(prediction)
        if metric_key_prefix:
            metrics = {f"{metric_key_prefix}_{key}": value for key, value in metrics.items()}
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        return metrics
