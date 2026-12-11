import unittest
from unittest.mock import patch

from metrics.spider.lib import evaluation
from metrics.spider.lib.process_sql import Schema, get_sql, tokenize
from metrics.spider.spider import SpiderMetric


class SpiderEvalSafetyTest(unittest.TestCase):
    def test_qualified_column_stays_one_token_and_parses(self):
        query = "select pets.petid from pets"
        self.assertEqual(tokenize(query), ["select", "pets.petid", "from", "pets"])
        get_sql(Schema({"pets": ["petid"]}), query)

    def test_gold_parse_failure_is_fail_fast_with_context(self):
        def fail_gold_parse(_, sql):
            if sql == "bad gold":
                raise AssertionError("bad gold")
            return {}

        with (
            patch.object(evaluation, "get_schema", return_value={}),
            patch.object(evaluation, "Schema", side_effect=lambda _: object()),
            patch.object(evaluation, "get_sql", side_effect=fail_gold_parse),
            self.assertRaisesRegex(RuntimeError, r"idx=0, db_name=test_db, gold_sql='bad gold'"),
        ):
            evaluation.evaluate(
                [("bad gold", "test_db")],
                [("select 1", "test_db")],
                "/tmp",
                "all",
                {"test_db": {}},
            )

    def test_spider_metric_preserves_bucket_counts(self):
        levels = ["easy", "medium", "hard", "extra", "all"]
        raw = {
            level: {"count": count, "exec": 0.0, "exact": 0.0, "partial": {}}
            for level, count in zip(levels, [248, 446, 174, 166, 1034])
        }
        with patch("metrics.spider.spider.evaluate", return_value=raw):
            metric = SpiderMetric.__new__(SpiderMetric)
            metric.db_dir = "/tmp"
            metric.etype = "all"
            metric.kmaps = {}
            result = metric.compute([("pred", "db")], [("gold", "db")])

        for level in levels:
            self.assertEqual(result[f"{level}/count"], raw[level]["count"])


if __name__ == "__main__":
    unittest.main()
