import evaluate
import pandas as pd
import transformers
from datasets import load_dataset
from transformers.models.auto import AutoTokenizer

from dataset.collator import DataCollator
from utils.paths import get_dart_root
from .base import NlgDatasetBase

_DART_BASE_URL = "https://raw.githubusercontent.com/Yale-LILY/dart/master/data/v1.1.1"
_DART_FILES = {
    "train": "dart-v1.1.1-full-train.json",
    "validation": "dart-v1.1.1-full-dev.json",
    "test": "dart-v1.1.1-full-test.json",
}


def _load_dart_json(split):
    filename = _DART_FILES[split]
    local_path = get_dart_root() / filename
    source = str(local_path) if local_path.exists() else f"{_DART_BASE_URL}/{filename}"
    return load_dataset("json", data_files={split: source}, split=split)


def _normalize_annotations(annotations):
    if isinstance(annotations, list):
        return {
            "source": [annotation["source"] for annotation in annotations],
            "text": [annotation["text"] for annotation in annotations],
        }
    return annotations


class DartDataset(NlgDatasetBase):
    def __init__(self, tokenizer: AutoTokenizer, split="train", use_cache=True, **kwargs):
        path = "dart"
        self.df = None

        self.sep_token = tokenizer.sep_token if tokenizer.sep_token is not None else "<tool_calls>"
        prompt_prefix = "Generate text for the following RDF triples:\n"
        instruct_prompt = None

        super().__init__(tokenizer, path, split, prompt_prefix=prompt_prefix,
                         use_cache=use_cache, instruct_prompt=instruct_prompt, **kwargs)

        assert not (self.mode == "lm" and split == "test")

    def get_cache_name(self):
        name = super().get_cache_name()
        if self.mode == "gen":
            name = name + "_gen"
        return name

    def __len__(self):
        return len(self.data) if self.data is not None else len(self.load_df())

    def load_df(self):
        if self.df is None:
            split = {"train": "train", "val": "validation", "test": "test"}[self.split]
            data = _load_dart_json(split)
            df = pd.DataFrame(data)
            annotations = df["annotations"].apply(_normalize_annotations)
            df = pd.concat([df["tripleset"], annotations.apply(pd.Series)], axis=1)

            if self.mode == "lm":
                # make separate entries for multiple annotations during training
                df = df.explode(["source", "text"])

            self.df = df

        return self.df

    def linearize_triples(self, triples):
        return " | ".join([" : ".join(t) for t in triples])

    # https://github.com/microsoft/AdaMix/blob/d361e9d6a24cb44d6d6169337128a0cf6feb6e1d/NLG/src/format_converting_webnlg.py
    def get_input_label(self, idx):
        self.load_df()

        triples = self.df.iloc[idx]["tripleset"]
        source = self.df.iloc[idx]["source"]
        text = self.df.iloc[idx]["text"]

        input = self.linearize_triples(triples)

        if self.mode == "lm":
            assert isinstance(source, str) and isinstance(text, str)
            label = text
        else:
            # need to handle multiple references
            assert isinstance(source, list) and isinstance(text, list)
            assert not any(self.sep_token in t for t in text)
            label = self.sep_token.join(text)

        return input, label

    def compute_metrics(self, eval_preds):
        if self.mode == "gen":
            predictions = eval_preds.preds
            references = eval_preds.labels
            references = [r.split(self.sep_token) for r in references]  # split to get all refs

            meteor = evaluate.load("meteor")
            bleu = evaluate.load("bleu")

            meteor_score = meteor.compute(predictions=predictions, references=references)["meteor"]
            bleu_score = bleu.compute(predictions=predictions, references=references)["bleu"]

            results = {
                "meteor": meteor_score,
                "bleu": bleu_score,
            }
        else:
            results = {}
        results = {k: float(v) for k, v in results.items()}

        return results


class DartDataModule:
    def __init__(self, tokenizer: transformers.PreTrainedTokenizer, **kwargs):
        self.dataset = DartDataset(tokenizer=tokenizer, **kwargs)
        self.data_collator = DataCollator(tokenizer=tokenizer)
