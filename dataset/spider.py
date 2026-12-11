import json

import transformers
from datasets import Dataset, load_dataset
from transformers.models.auto import AutoTokenizer

from dataset.collator import DataCollator
from metrics.spider.spider import SpiderMetric
from utils.paths import get_spider_root
from .base import NlgDatasetBase


class SpiderDataset(NlgDatasetBase):
    def __init__(self, tokenizer: AutoTokenizer, split="train", max_seqlen=1536, use_cache=True, **kwargs):
        path = "xlangai/spider"
        self.hf_dataset = None

        assert max_seqlen is not None
        prompt_prefix = "Create a sql request for the following question and schema:\n"

        instruct_prompt = None
        if getattr(tokenizer, "spider_use_chat_template", False):
            prompt_prefix = None
        else:
            prompt_prefix += tokenizer.sep_token

        super().__init__(tokenizer, path, split, prompt_prefix=prompt_prefix,
                         use_cache=use_cache, max_seqlen=max_seqlen, instruct_prompt=instruct_prompt, **kwargs)

    def preproc_input_label(self, input, label):
        if not getattr(self.tokenizer, "spider_use_chat_template", False):
            return super().preproc_input_label(input, label)

        content = (
            "Create a sql request for the following question and schema:\n"
            + input
        )
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return prompt, label + "<|eom|>"


    def get_cache_name(self):
        name = self.path.replace('/', '_')


        name = f"cache_{name}_{self.split}_seqlen{self.max_seqlen}"


        return name

    def __len__(self):
        return len(self.data) if self.data is not None else len(self.get_hf_dataset()[0])

    def table_to_str(self, table_name, column_names, column_types, primary_keys, foreign_keys):
        return table_name + ": " + " ,  ".join([
            *[f"{n} {t}" for n, t in zip(column_names, column_types)],
            "foreign: " + " , ".join([f"{n} from {t}" for n, t in foreign_keys]),
            "primary: " + " , ".join(primary_keys)
        ]).lower()

    # https://github.com/AnMol12499/Text-to-SQL-using-T5-Model/blob/main/T5_finetuning%26inferencing%20.ipynb
    def get_schema(self, schema_data):
        tables_str = []

        for table_idx, table_name in enumerate(schema_data["table_names_original"]):
            column_names, column_types  = zip(*[(name, col_type) for (i, name), col_type in zip(
                schema_data["column_names_original"], schema_data["column_types"]) if i == table_idx])
            primary_keys = [schema_data["column_names_original"][k][1] for k in schema_data["primary_keys"]
                            if schema_data["column_names_original"][k][0] == table_idx]
            foreign_keys = [(schema_data["column_names_original"][k2][1], schema_data["table_names_original"][schema_data["column_names_original"][k2][0]])
                            for k1, k2 in schema_data["foreign_keys"] if schema_data["column_names_original"][k1][0] == table_idx]

            tables_str.append(self.table_to_str(table_name, column_names, column_types, primary_keys, foreign_keys))

        out = " | ".join(tables_str)
        return out

    def load_table_dataset(self):
        table_file = get_spider_root() / "tables.json"

        with open(table_file, "r", encoding="utf-8") as f:
            dbs = json.load(f)

        out = {db["db_id"]: self.get_schema(db) for db in dbs}

        return out

    def load_hf_dataset_split(self):
        local_root = get_spider_root()
        train_file = local_root / "train_spider.json"
        dev_file = local_root / "dev.json"
        if train_file.is_file() and dev_file.is_file():
            def select_columns(rows):
                required = ("question", "query", "db_id")
                return [{key: row[key] for key in required} for row in rows]

            if self.split in ("val", "test"):
                return Dataset.from_list(select_columns(json.loads(dev_file.read_text(encoding="utf-8"))))
            train_rows = json.loads(train_file.read_text(encoding="utf-8"))
            return Dataset.from_list(select_columns(train_rows))
        return load_dataset(self.path)[{"train": "train", "val": "validation"}[self.split]]

    def get_hf_dataset(self):
        if self.hf_dataset is None:
            if not (get_spider_root() / "tables.json").is_file():
                raise FileNotFoundError(
                    "Spider tables and databases are missing. Run "
                    "`python scripts/prepare_data.py --datasets spider` first."
                )
            self.hf_dataset = [
                self.load_hf_dataset_split(),
                self.load_table_dataset(),
            ]


        return self.hf_dataset

    def get_input_label(self, idx):
        self.get_hf_dataset()

        sample = self.hf_dataset[0][idx]

        question = sample["question"]
        db_id = sample["db_id"]
        query = sample["query"]

        table = self.hf_dataset[1][db_id]

        # Preserve the prompt used by the public SOT implementation while
        # spelling the literal backslash explicitly.
        input = f"Question: {question}\\Schema: {table}\n"
        label = query.lower().strip()

        return input, label

    def preproc(self, idx):
        inputs_labels = super().preproc(idx)

        if inputs_labels is None:
            return None

        return inputs_labels, {"db_id": self.hf_dataset[0]["db_id"][idx]}

    def get_ids(self, idx):
        return self.data[idx][0]

    def get_db_id(self, idx):
        return self.data[idx][1]["db_id"]

    def compute_metrics(self, eval_preds, eval_mask=None):
        if self.mode == "gen":
            metric = SpiderMetric()

            db_ids = [self.get_db_id(i) for i in range(len(self))]
            assert len(db_ids) == len(eval_preds.preds)
            assert len(db_ids) == len(eval_preds.labels)

            predictions = list(zip(eval_preds.preds, db_ids))
            references = list(zip(eval_preds.labels, db_ids))

            if eval_mask is not None:
                predictions = [predictions[i] for i in eval_mask]
                references = [references[i] for i in eval_mask]

            metrics = metric.compute(predictions, references)

            metrics = {k: float(v) for k, v in metrics.items()}

            return {
                "all/exec": None,
                **metrics
            }
        else:
            return {}


class SpiderDataModule:
    def __init__(self, tokenizer: transformers.PreTrainedTokenizer, **kwargs):
        self.dataset = SpiderDataset(tokenizer=tokenizer, **kwargs)
        self.data_collator = DataCollator(tokenizer=tokenizer)
