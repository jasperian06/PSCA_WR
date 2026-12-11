from types import SimpleNamespace
import unittest

import torch

from modules.generation import MambaBeamSearchGenerator, MambaSimpleGenerator, create_generator


class _Tokenizer:
    eos_token_id = 2
    pad_token_id = 0


class _RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.generate_kwargs = None

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        input_ids = kwargs["input_ids"]
        generated = torch.full(
            (input_ids.shape[0], 2),
            fill_value=7,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        return SimpleNamespace(sequences=torch.cat([input_ids, generated], dim=1))


class GenerationNumBeamsTest(unittest.TestCase):
    def test_num_beams_one_uses_native_greedy_generation(self):
        generator = create_generator(
            _Tokenizer(),
            num_beams=1,
            min_length=5,
            max_length=8,
        )

        self.assertIsInstance(generator, MambaSimpleGenerator)
        self.assertEqual(generator.top_k, 1)
        self.assertEqual(generator.top_p, 0.0)

        model = _RecordingModel()
        input_ids = torch.tensor([[3, 4, 5], [6, 7, 8]])
        output_ids = generator(model, input_ids)

        self.assertEqual(output_ids.tolist(), [[7, 7], [7, 7]])
        self.assertEqual(model.generate_kwargs["top_k"], 1)
        self.assertEqual(model.generate_kwargs["max_length"], 11)
        self.assertNotIn("generator", model.generate_kwargs)

    def test_multiple_beams_still_use_beam_search(self):
        generator = create_generator(_Tokenizer(), num_beams=5, min_length=5, max_length=8)
        self.assertIsInstance(generator, MambaBeamSearchGenerator)
        self.assertEqual(generator.num_beams, 5)

    def test_zero_beams_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "num_beams must be at least 1"):
            create_generator(_Tokenizer(), num_beams=0, max_length=8)


if __name__ == "__main__":
    unittest.main()
