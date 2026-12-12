from metrics.spider.lib.evaluation import build_foreign_key_map_from_json, evaluate
from utils.paths import get_spider_root
from utils.utils import flatten_dict


class SpiderMetric:
    def __init__(self) -> None:
        root = get_spider_root()
        self.db_dir = str(root / "database")
        self.etype = "all"
        self.table = str(root / "tables.json")
        self.kmaps = build_foreign_key_map_from_json(self.table)

    def compute(self, predictions, references):
        if len(predictions) != len(references):
            raise ValueError(
                f"Prediction/reference length mismatch: predictions={len(predictions)}, references={len(references)}"
            )
        out = evaluate(references, predictions, self.db_dir, self.etype, self.kmaps)
        out = flatten_dict(out, sep="/")
        out = {k: v for k, v in out.items() if "/partial" not in k}
        return out
