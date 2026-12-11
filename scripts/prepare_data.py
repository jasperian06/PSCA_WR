"""Prepare released datasets and build tokenizer caches."""

import argparse
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path


DART_BASE_URL = "https://raw.githubusercontent.com/Yale-LILY/dart/master/data/v1.1.1"
DART_FILES = (
    "dart-v1.1.1-full-train.json",
    "dart-v1.1.1-full-dev.json",
    "dart-v1.1.1-full-test.json",
)
SAMSUM_ARCHIVE_URL = "https://arxiv.org/src/1911.12237v2/anc/corpus.7z"
SAMSUM_FILES = {
    "train": "train.json",
    "validation": "val.json",
    "test": "test.json",
}
GLUE_TASKS = ("rte", "mrpc", "cola", "sst2", "qnli", "qqp", "mnli")
GLUE_COUNTS = {
    "rte": (2490, 277),
    "mrpc": (3668, 408),
    "cola": (8551, 1043),
    "sst2": (67349, 872),
    "qnli": (104743, 5463),
    "qqp": (363846, 40430),
    "mnli": (392702, 19647),
}
SAMSUM_COUNTS = {"train": 14732, "validation": 818, "test": 819}
SPIDER_RAW_COUNTS = {"train": 7000, "validation": 1034}
SPIDER_CACHE_COUNTS = {"train": 6918, "validation": 1034}


def download(url, destination):
    destination = Path(destination)
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request) as response, open(temporary, "wb") as output:
            shutil.copyfileobj(response, output)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def prepare_dart(data_root):
    target = Path(data_root) / "dart" / "raw" / "v1.1.1"
    split_sizes = {}
    for filename in DART_FILES:
        path = download(f"{DART_BASE_URL}/{filename}", target / filename)
        with open(path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        split_sizes[filename] = len(rows)
        if filename.endswith("train.json"):
            split_sizes[filename] = sum(len(row["annotations"]) for row in rows)
    expected = {
        "dart-v1.1.1-full-train.json": 62659,
        "dart-v1.1.1-full-dev.json": 2768,
    }
    for filename, count in expected.items():
        if split_sizes[filename] != count:
            raise ValueError(
                f"Unexpected DART size for {filename}: {split_sizes[filename]} (expected {count})"
            )
    return target


def materialize_huggingface_dataset(repository, target, config=None):
    """Download a DatasetDict into the release data directory atomically."""
    target = Path(target)
    if (target / "dataset_dict.json").is_file():
        return target
    if target.exists():
        raise FileExistsError(f"Incomplete dataset directory already exists: {target}")

    from datasets import load_dataset

    target.parent.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(repository, config) if config is not None else load_dataset(repository)
    with tempfile.TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as temporary:
        payload = Path(temporary) / "dataset"
        dataset.save_to_disk(str(payload))
        payload.replace(target)
    return target


def prepare_glue(data_root, tasks):
    from datasets import load_from_disk

    root = Path(data_root) / "glue"
    for task in tasks:
        target = materialize_huggingface_dataset("nyu-mll/glue", root / task, config=task)
        dataset = load_from_disk(str(target))
        validation_size = (
            len(dataset["validation_matched"]) + len(dataset["validation_mismatched"])
            if task == "mnli"
            else len(dataset["validation"])
        )
        actual = (len(dataset["train"]), validation_size)
        if actual != GLUE_COUNTS[task]:
            raise ValueError(
                f"Unexpected GLUE/{task} sizes: {actual} (expected {GLUE_COUNTS[task]})"
            )
    return root


def prepare_samsum(data_root):
    target = Path(data_root) / "samsum"
    if (target / "dataset_dict.json").is_file():
        return target
    if target.exists():
        raise FileExistsError(f"Incomplete dataset directory already exists: {target}")

    archive_path = download(
        SAMSUM_ARCHIVE_URL,
        Path(data_root) / ".downloads" / "samsum-corpus.7z",
    )
    from datasets import Dataset, DatasetDict
    import py7zr

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="samsum-extract-") as temporary:
        temporary_root = Path(temporary)
        with py7zr.SevenZipFile(archive_path, mode="r") as archive:
            members = set(archive.getnames())
            expected = set(SAMSUM_FILES.values())
            if not expected <= members:
                raise FileNotFoundError(
                    f"SAMSum archive is missing files: {sorted(expected - members)}"
                )
            for member in members:
                member_path = Path(member)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(f"Unsafe path in SAMSum archive: {member}")
            archive.extract(path=temporary_root, targets=sorted(expected))

        splits = {}
        for split, filename in SAMSUM_FILES.items():
            with open(temporary_root / filename, "r", encoding="utf-8") as f:
                rows = json.load(f)
            if not isinstance(rows, list):
                raise ValueError(f"Invalid SAMSum split: {filename}")
            if len(rows) != SAMSUM_COUNTS[split]:
                raise ValueError(
                    f"Unexpected SAMSum {split} size: {len(rows)} "
                    f"(expected {SAMSUM_COUNTS[split]})"
                )
            splits[split] = Dataset.from_list(rows)

        payload = temporary_root / "dataset"
        DatasetDict(splits).save_to_disk(str(payload))
        payload.replace(target)
    return target


def find_spider_payload(extracted_root):
    for tables_file in Path(extracted_root).rglob("tables.json"):
        candidate = tables_file.parent
        if (candidate / "database").is_dir() and (candidate / "train_spider.json").is_file():
            return candidate
    raise FileNotFoundError(
        "The Spider source directory does not contain tables.json, database/, "
        "and train_spider.json."
    )


def validate_spider_payload(target):
    target = Path(target)
    required = (target / "tables.json", target / "database")
    if not all(path.exists() for path in required):
        raise FileNotFoundError("Spider tables or databases are missing.")
    for split, filename in (("train", "train_spider.json"), ("validation", "dev.json")):
        path = target / filename
        if not path.is_file():
            raise FileNotFoundError(f"Spider split is missing: {filename}")
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or len(rows) != SPIDER_RAW_COUNTS[split]:
            raise ValueError(
                f"Unexpected Spider {split} size: {len(rows) if isinstance(rows, list) else 'invalid'} "
                f"(expected {SPIDER_RAW_COUNTS[split]})"
            )
    return target


def prepare_spider(data_root):
    target = Path(data_root) / "xlangai_spider" / "spider"
    required = (target / "tables.json", target / "database", target / "train_spider.json", target / "dev.json")
    if all(path.exists() for path in required):
        return validate_spider_payload(target)
    if target.exists():
        raise FileExistsError(f"Incomplete Spider directory already exists: {target}")

    raw_root = Path(data_root) / "raw" / "spider"
    if not raw_root.is_dir():
        raise FileNotFoundError(
            "Spider 1.0 source files are missing. Download Spider 1.0 manually "
            "from the official Spider project page, then extract the archive to "
            f"{raw_root}."
        )
    payload = validate_spider_payload(find_spider_payload(raw_root))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(payload, target)
    return validate_spider_payload(target)


def build_caches(datasets, data_root, workers, glue_tasks):
    os.environ["SSM_DATA_ROOT"] = str(Path(data_root).resolve())
    from modules import _load_mamba_tokenizer
    from dataset.dart import DartDataset
    from dataset.glue import GlueDataset
    from dataset.samsum import SamSumDataset
    from dataset.spider import SpiderDataset

    tokenizer = _load_mamba_tokenizer()
    common = {"num_parallel_workers": workers, "use_cache": True}
    if "glue" in datasets:
        for task in glue_tasks:
            for split in ("train", "val"):
                GlueDataset(tokenizer, task, split=split, **common)
    if "dart" in datasets:
        for split in ("train", "val", "test"):
            DartDataset(tokenizer, split=split, mode="lm" if split == "train" else "gen", **common)
    if "samsum" in datasets:
        for split in ("train", "val", "test"):
            SamSumDataset(tokenizer, split=split, mode="lm" if split == "train" else "gen", **common)
    if "spider" in datasets:
        train_dataset = SpiderDataset(
            tokenizer, split="train", mode="lm", **common
        )
        validation_dataset = SpiderDataset(
            tokenizer, split="val", mode="gen", **common
        )
        actual = {"train": len(train_dataset), "validation": len(validation_dataset)}
        if actual != SPIDER_CACHE_COUNTS:
            raise ValueError(
                f"Unexpected tokenized Spider sizes: {actual} "
                f"(expected {SPIDER_CACHE_COUNTS})"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("glue", "dart", "samsum", "spider"),
        default=("glue", "dart", "samsum", "spider"),
    )
    parser.add_argument("--data-dir", default="data", help="Destination and cache root.")
    parser.add_argument("--workers", type=int, default=0, help="Parallel cache workers.")
    parser.add_argument("--glue-tasks", nargs="+", choices=GLUE_TASKS, default=GLUE_TASKS)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    if args.download_only and args.cache_only:
        parser.error("--download-only and --cache-only are mutually exclusive.")

    data_root = Path(args.data_dir)
    if not args.cache_only:
        if "glue" in args.datasets:
            prepare_glue(data_root, args.glue_tasks)
        if "dart" in args.datasets:
            prepare_dart(data_root)
        if "samsum" in args.datasets:
            prepare_samsum(data_root)
        if "spider" in args.datasets:
            prepare_spider(data_root)
    if not args.download_only:
        build_caches(args.datasets, data_root, args.workers, args.glue_tasks)


if __name__ == "__main__":
    main()
