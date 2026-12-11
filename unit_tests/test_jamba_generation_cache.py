import unittest
from types import SimpleNamespace

import torch
from accelerate.utils import operations as accelerate_operations
from transformers import Trainer

from scripts.train_jamba import (
    HFGenerateGenerator,
    JambaSpiderTrainer,
    _convert_tensor_outputs_to_fp32,
    configure_dataset_cache_namespace,
    make_generation_compute_metrics,
)
from dataset.samsum import SamSumDataset


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2


class FakeGenerateModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(use_cache=False, num_logits_to_keep=0)
        self.generation_config = SimpleNamespace(eos_token_id=[2, 518])
        self.generate_kwargs = None
        self.config_during_generate = None

    def generate(self, input_ids, **kwargs):
        self.generate_kwargs = kwargs
        self.config_during_generate = (
            self.config.use_cache,
            self.config.num_logits_to_keep,
            self.training,
        )
        suffix = torch.ones((input_ids.shape[0], 2), dtype=input_ids.dtype)
        return torch.cat([input_ids, suffix], dim=1)


class FakeCheckpointTrainer:
    def __init__(self):
        self.train_loss_early_stop = SimpleNamespace(should_stop=False)
        self.control = SimpleNamespace(should_evaluate=True, should_save=True)
        self.state = SimpleNamespace(global_step=10)
        self.args = SimpleNamespace(metric_for_best_model=None)
        self.lr_scheduler = object()
        self.events = []

    def evaluate(self, ignore_keys=None):
        self.events.append("evaluate")
        return {}

    def _report_to_hp_search(self, trial, global_step, metrics):
        self.events.append("report")


class FakeHybridCache:
    dtype = torch.bfloat16


class FakeMetricDataset:
    def compute_metrics(self, eval_pred):
        return {
            "pred": eval_pred.preds[0],
            "label": eval_pred.labels[0],
        }


class HFGenerateGeneratorTest(unittest.TestCase):
    def test_spider_metrics_strip_tokenizer_special_tokens(self):
        tokenizer = SimpleNamespace(
            decode=lambda ids, skip_special_tokens: "select count(*) from singer"
            if skip_special_tokens
            else "<|startoftext|>select count(*) from singer"
        )
        eval_pred = SimpleNamespace(
            pred_ids=[torch.tensor([1, 2, 3]).numpy()],
            label_ids=[torch.tensor([1, 4, 5]).numpy()],
            preds=["bad"],
            labels=["bad"],
        )

        metrics = make_generation_compute_metrics(FakeMetricDataset(), tokenizer)(eval_pred)

        self.assertEqual(metrics["pred"], "select count(*) from singer")
        self.assertEqual(metrics["label"], "select count(*) from singer")

    def test_dataset_cache_namespace_tracks_tokenizer_content(self):
        tokenizer_a = SimpleNamespace(
            backend_tokenizer=SimpleNamespace(to_str=lambda: '{"vocab":{"a":1}}'),
            special_tokens_map={},
            sep_token="###",
            sep_token_id=7,
            eos_token="<eos>",
            eos_token_id=2,
            add_bos_token=False,
        )
        tokenizer_b = SimpleNamespace(
            backend_tokenizer=SimpleNamespace(to_str=lambda: '{"vocab":{"b":1}}'),
            special_tokens_map={},
            sep_token="###",
            sep_token_id=7,
            eos_token="<eos>",
            eos_token_id=2,
            add_bos_token=False,
        )

        prefix_a = configure_dataset_cache_namespace(tokenizer_a)
        prefix_b = configure_dataset_cache_namespace(tokenizer_b)

        self.assertNotEqual(prefix_a, prefix_b)
        self.assertTrue(prefix_a.startswith("tokenizer_"))

    def test_dataset_cache_namespace_tracks_encoding_settings(self):
        common = {
            "backend_tokenizer": SimpleNamespace(to_str=lambda: '{"vocab":{"a":1}}'),
            "special_tokens_map": {},
            "eos_token": "<eos>",
            "eos_token_id": 2,
        }
        tokenizer_a = SimpleNamespace(
            **common,
            sep_token="###",
            sep_token_id=7,
            add_bos_token=False,
        )
        tokenizer_b = SimpleNamespace(
            **common,
            sep_token="<eos>",
            sep_token_id=2,
            add_bos_token=True,
        )

        self.assertNotEqual(
            configure_dataset_cache_namespace(tokenizer_a),
            configure_dataset_cache_namespace(tokenizer_b),
        )


    def test_samsum_keeps_plain_completion_format_for_mamba(self):
        dataset = SamSumDataset.__new__(SamSumDataset)
        dataset.tokenizer = SimpleNamespace(
            sep_token="###",
            eos_token="<eos>",
        )

        prompt, label = dataset.preproc_input_label("A: hello", "A greeted someone.")

        self.assertEqual(prompt, "A: hello###")
        self.assertEqual(label, "A greeted someone.<eos>")


    def test_fp32_conversion_ignores_jamba_cache_objects(self):
        cache = FakeHybridCache()
        output = {
            "logits": torch.ones(1, dtype=torch.bfloat16),
            "past_key_values": cache,
        }

        converted = _convert_tensor_outputs_to_fp32(output)

        self.assertEqual(converted["logits"].dtype, torch.float32)
        self.assertIs(converted["past_key_values"], cache)

    def test_enables_cache_only_during_generation_and_restores_training_state(self):
        model = FakeGenerateModel()
        model.train()
        model.forward = accelerate_operations.convert_outputs_to_fp32(model.forward)
        generator = HFGenerateGenerator(FakeTokenizer(), max_length=8, use_cache=True)
        input_ids = torch.tensor([[3, 4, 0]])

        generated = generator(model, input_ids)

        self.assertEqual(generated.tolist(), [[1, 1]])
        self.assertTrue(model.generate_kwargs["use_cache"])
        self.assertEqual(model.generate_kwargs["eos_token_id"], [2, 518])
        self.assertEqual(model.config_during_generate, (True, 1, False))
        self.assertFalse(model.config.use_cache)
        self.assertEqual(model.config.num_logits_to_keep, 0)
        self.assertTrue(model.training)

    def test_checkpoint_is_saved_before_evaluation(self):
        trainer = FakeCheckpointTrainer()
        original = Trainer._maybe_log_save_evaluate

        def fake_parent(self, *args, **kwargs):
            if self.control.should_save:
                self.events.append("save")

        Trainer._maybe_log_save_evaluate = fake_parent
        try:
            JambaSpiderTrainer._maybe_log_save_evaluate(
                trainer,
                torch.tensor(0.0),
                None,
                object(),
                None,
                1.0,
                None,
            )
        finally:
            Trainer._maybe_log_save_evaluate = original

        self.assertEqual(trainer.events, ["save", "evaluate", "report"])


if __name__ == "__main__":
    unittest.main()
