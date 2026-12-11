import evaluate
import numpy as np
import transformers
from datasets import concatenate_datasets, load_dataset, load_from_disk
from transformers.models.auto import AutoTokenizer

from dataset.collator import DataCollator
from utils.paths import get_glue_root
from .base import NluDatasetBase


prompts = {
    'rte':
        "Determine if the given pair of sentences displays entailment or not_entailment. Respond with '0' if entailment or '1' if not_entailment: ",
    'cola':
        "Review the sentence below and identify whether its grammar is Unacceptable or Acceptable. Respond with '0' if Unacceptable or '1' if Acceptable: ",
    'mrpc':
        "Can the given sentences be considered semantically identical? Respond with '0' if not_equivalent or '1' if equivalent: ",
    'sst2':
        "Read the provided excerpt and choose between negative and positive to describe its sentiment. Respond with '0' if negative or '1' if positive: ",
    'qnli':
        "Consider the context and question, and indicate if the answer can be logically deduced from the context. Respond with '0' if entailment or '1' if not_entailment: ",
    'qqp':
        "Can these two statements be considered equal in meaning? Respond with '0' if not_equivalent or '1' if equivalent: ",
    'mnli':
        "Assess the connection between the following sentences and classify it as entailment, neutral, or contradiction. Respond with '0' if entailment, '1' if neutral or '2' if contradiction: ",
    'wnli':
        "Identify whether the given pair of sentences demonstrates entailment or not_entailment. Respond with '0' if not_entailment or '1' if entailment: ",
}


task_to_keys = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "wnli": ("sentence1", "sentence2"),
}

num_labels = {
    "cola": 2,
    "mnli": 3,
    "mrpc": 2,
    "qnli": 2,
    "qqp": 2,
    "rte": 2,
    "sst2": 2,
    "wnli": 2,
}


class GlueDataset(NluDatasetBase):
    def __init__(self, tokenizer: AutoTokenizer, name, split="train", use_cache=True, eval_all_logits=True, **kwargs):
        path = "nyu-mll/glue"
        self.name = name
        self.hf_dataset = None
        self.eval_all_logits = eval_all_logits

        instruct_prompt = prompts[name]
        prompt_prefix = None

        super().__init__(tokenizer, path, split, instruct_prompt=instruct_prompt, prompt_prefix=prompt_prefix,
                         use_cache=use_cache, **kwargs)

        emb_size = 100000
        self.id_to_int_label = np.full(emb_size, self.ignore_index, dtype=int)

        # SOT uses direct vocabulary lookup with the GPT-NeoX tokenizer.
        # Jamba has its own tokenizer, so retain its single-token encoding.
        tokenizer_identity = f"{getattr(tokenizer, 'name_or_path', '')} {type(tokenizer).__name__}".lower()
        is_jamba = "jamba" in tokenizer_identity
        self.choice_ids = []
        for i in range(num_labels[name]):
            label = str(i)
            encoded = tokenizer.encode(label, add_special_tokens=False)
            if len(encoded) != 1:
                raise ValueError(f"GLUE label {label!r} must encode to exactly one token: {encoded}")
            if is_jamba:
                label_token_id = encoded[0]
            else:
                label_token_id = tokenizer.vocab[label]
                if encoded != [label_token_id] or tokenizer.encode(label) != [label_token_id]:
                    raise ValueError(
                        f"GLUE label {label!r} encoding differs from SOT vocabulary mapping: "
                        f"encoded={encoded}, vocabulary_id={label_token_id}"
                    )
            if not 0 <= label_token_id < len(self.id_to_int_label):
                raise ValueError(f"GLUE label token ID outside mapping range: {label_token_id}")
            if label_token_id in self.choice_ids:
                raise ValueError(f"Duplicate GLUE label token ID: {label_token_id}")
            self.id_to_int_label[label_token_id] = i
            self.choice_ids.append(label_token_id)
        # Load the official metric only when evaluation is needed, not when building data caches.
        self.metric = None

    def __len__(self):
        return len(self.data) if self.data is not None else len(self.get_hf_dataset())

    def get_cache_name(self):
        name = self.name


        tokenizer_name = str(getattr(self.tokenizer, "name_or_path", "") or "")
        tokenizer_class = self.tokenizer.__class__.__name__
        if "jamba" in f"{tokenizer_name} {tokenizer_class}".lower():
            name = f"jamba_{name}"

        return f"cache_{name}_{self.split}"

    def preproc(self, idx):
        input, label = self.get_input_label(idx)
        input_preproc, label_preproc = self.preproc_input_label(input, label)
        input_ids = self.encode(input_preproc)
        try:
            label_token_ids = self.tokenizer.encode(label_preproc, add_special_tokens=False)
        except TypeError:
            label_token_ids = self.tokenizer.encode(label_preproc)

        import torch

        label_ids = torch.LongTensor(label_token_ids)

        if self.max_seqlen is not None and (input_ids.shape[0] + label_ids.shape[0]) > self.max_seqlen:
            return None

        return input_ids, label_ids

    def _load_dataset(self, split):
        local_root = get_glue_root(self.name)
        dataset = (
            load_from_disk(str(local_root))
            if (local_root / "dataset_dict.json").is_file()
            else load_dataset(self.path, self.name)
        )
        if self.name == "mnli" and split == "val":
            hf_dataset = concatenate_datasets(
                [dataset["validation_matched"], dataset["validation_mismatched"]]
            )
        else:
            split_name = {"train": "train", "val": "validation", "test": "test"}[split]
            if self.name == "mnli" and split == "test":
                split_name = "test_matched"
            hf_dataset = dataset[split_name]

        return hf_dataset

    def get_hf_dataset(self):
        if self.hf_dataset is None:
            self.hf_dataset = self._load_dataset(self.split)

        return self.hf_dataset

    def get_input_label(self, idx):
        self.get_hf_dataset()

        key1, key2 = task_to_keys[self.name]

        sample = self.hf_dataset[idx]

        input = sample[key1]

        if key2 is not None:
            input = input + (self.tokenizer.sep_token if self.tokenizer.sep_token is not None else "\n") + sample[key2]

        label = sample["label"]

        return input, label

    def compute_metrics(self, eval_preds):
        if self.metric is None:
            self.metric = evaluate.load("glue", self.name)
        references = np.asarray(eval_preds.label_ids).reshape(-1)
        predictions = np.asarray(eval_preds.predictions)
        if len(predictions) != len(references):
            raise ValueError("GLUE predictions/label_ids length mismatch.")
        if np.any(references < 0) or np.any(references >= len(self.id_to_int_label)):
            raise ValueError("GLUE reference token outside label mapping.")
        references_int = self.id_to_int_label[references]
        if np.any(references_int == self.ignore_index):
            raise ValueError("GLUE reference is not a legal class token.")
        if self.eval_all_logits:
            predictions = predictions.reshape(-1)
            if predictions.shape != references.shape:
                raise ValueError("GLUE must return one predicted token per reference.")
            in_range = (predictions >= 0) & (predictions < len(self.id_to_int_label))
            predictions_int = np.full(references.shape, self.ignore_index, dtype=int)
            predictions_int[in_range] = self.id_to_int_label[predictions[in_range]]
            # Preserve the public SOT out-of-class filtering protocol.
            valid = predictions_int != self.ignore_index
            result = self.metric.compute(predictions=predictions_int[valid], references=references_int[valid])
            return {**result, "out_of_cls": int(np.sum(~valid))}
        if predictions.ndim != 2:
            raise ValueError("GLUE restricted-class scoring expects a logits matrix.")
        predictions_int = predictions[:, self.choice_ids].argmax(1)
        result = self.metric.compute(predictions=predictions_int, references=references_int)
        return {**result, "out_of_cls": 0}

    def preprocess_logits_for_metrics(self, logits, labels):
        if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.shape[0]:
            raise ValueError("GLUE expects [batch,vocab] logits and [batch] independent labels.")
        return logits.argmax(-1) if self.eval_all_logits else logits


class GlueDataModule:
    def __init__(self, tokenizer: transformers.PreTrainedTokenizer, **kwargs):
        self.dataset = GlueDataset(tokenizer=tokenizer, **kwargs)
        self.data_collator = DataCollator(tokenizer=tokenizer)
