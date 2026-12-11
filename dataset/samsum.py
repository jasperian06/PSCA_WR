import evaluate
import transformers
from datasets import load_from_disk
from transformers.models.auto import AutoTokenizer

from dataset.collator import DataCollator
from utils.paths import get_samsum_root
from .base import NlgDatasetBase


class SamSumDataset(NlgDatasetBase):
    def __init__(self, tokenizer: AutoTokenizer, split="train", use_cache=True, **kwargs):
        path = "samsum"
        self.hf_dataset = None

        instruct_prompt = None
        prompt_prefix = None

        super().__init__(tokenizer, path, split,
                         use_cache=use_cache, instruct_prompt=instruct_prompt, prompt_prefix=prompt_prefix, **kwargs)
    def __len__(self):
        return len(self.data) if self.data is not None else len(self.get_hf_dataset())

    def get_hf_dataset(self):
        if self.hf_dataset is None:
            split = {"train": "train", "val": "validation", "test": "test"}[self.split]
            local_path = get_samsum_root()
            if not (local_path / "dataset_dict.json").is_file():
                raise FileNotFoundError(
                    "SAMSum is missing. Run "
                    "`python scripts/prepare_data.py --datasets samsum` first."
                )
            self.hf_dataset = load_from_disk(str(local_path))[split]

        return self.hf_dataset

    def get_input_label(self, idx):
        self.get_hf_dataset()

        input = self.hf_dataset["dialogue"][idx]
        label = self.hf_dataset["summary"][idx]
        return input, label

    def compute_metrics(self, eval_preds, eval_mask=None):
        if self.mode == "gen":
            if eval_mask is None:
                predictions = eval_preds.preds
                references = eval_preds.labels
            else:
                predictions = [eval_preds.preds[i] for i in eval_mask]
                references = [eval_preds.labels[i] for i in eval_mask]
            if len(predictions) != len(references):
                raise ValueError(
                    f"SAMSum prediction/reference length mismatch: "
                    f"predictions={len(predictions)}, references={len(references)}"
                )
            rouge = evaluate.load("rouge")
            results = rouge.compute(
                predictions=predictions,
                references=references,
                use_stemmer=False,
                use_aggregator=True,
            )
        else:
            results = {}

        return {k: float(v) for k, v in results.items()}


class SamSumDataModule:
    def __init__(self, tokenizer: transformers.PreTrainedTokenizer, **kwargs):
        self.dataset = SamSumDataset(tokenizer=tokenizer, **kwargs)
        self.data_collator = DataCollator(tokenizer=tokenizer)
