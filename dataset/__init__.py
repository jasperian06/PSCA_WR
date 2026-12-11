"""Dataset factory for the four released benchmarks."""

from dataset.dart import DartDataModule
from dataset.glue import GlueDataModule
from dataset.samsum import SamSumDataModule
from dataset.spider import SpiderDataModule


def load_dataset(data, tokenizer, split, return_module=False, **kwargs):
    """Load a released task by its config name."""
    if data.startswith("glue_") and data.count("_") == 1:
        _, task = data.split("_")
        module = GlueDataModule(
            tokenizer=tokenizer,
            name=task,
            split=split,
            **kwargs,
        )
    elif data == "dart":
        module = DartDataModule(tokenizer=tokenizer, split=split, **kwargs)
    elif data == "samsum":
        module = SamSumDataModule(tokenizer=tokenizer, split=split, **kwargs)
    elif data == "spider":
        module = SpiderDataModule(
            tokenizer=tokenizer,
            split=split,
            **kwargs,
        )
    else:
        raise ValueError(f"Unsupported dataset: {data}")
    return module if return_module else module.dataset
