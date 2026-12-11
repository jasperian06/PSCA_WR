import tempfile
import unittest
import sqlite3
from pathlib import Path

import torch

from scripts.train_jamba import (
    load_adapter_checkpoint,
)
from metrics.spider.lib.evaluation import eval_exec_match


class JambaSpiderCheckpointTest(unittest.TestCase):

    def test_matching_sql_above_old_row_limit_is_correct(self):
        # Finite SQL, not a runaway query: the old 10,000-row cap rejected this.
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "test.sqlite"
            connection = sqlite3.connect(db)
            try:
                connection.execute("CREATE TABLE numbers (value INTEGER)")
                connection.executemany("INSERT INTO numbers VALUES (?)", ((i,) for i in range(10001)))
                connection.commit()
            finally:
                connection.close()
            sql = "SELECT value FROM numbers ORDER BY value"
            parsed = {"select": (False, [(0, (0, (0, "__numbers.value__", False), None))])}
            self.assertTrue(eval_exec_match(str(db), sql, sql, parsed, parsed))

    def test_reloads_checkpoint_after_buffer_became_inference_tensor(self):
        model = torch.nn.Module()
        model.adapter = torch.nn.Module()
        with torch.inference_mode():
            model.adapter.register_buffer("it_counter", torch.tensor(99, dtype=torch.long))
        self.assertTrue(torch.is_inference(model.adapter.it_counter))

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "jamba_adapter.pt"
            torch.save(
                {"adapter_state": {"adapter.it_counter": torch.tensor(7, dtype=torch.long)}},
                checkpoint,
            )
            load_adapter_checkpoint(model, str(checkpoint))

        self.assertFalse(torch.is_inference(model.adapter.it_counter))
        self.assertEqual(model.adapter.it_counter.item(), 7)


if __name__ == "__main__":
    unittest.main()
