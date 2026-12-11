

from abc import ABC, abstractmethod
import torch
from typing import Any

from transformers import BeamSearchScorer, LogitsProcessorList, MinLengthLogitsProcessor, MaxLengthCriteria, StoppingCriteriaList
from modules.beam_search import mamba_beam_search


class MambaGeneratorBase(ABC):
    def __init__(self, tokenizer, prepend_input_ids=False, return_logits=False, seed=0):
        self.tokenizer = tokenizer
        self.eos_token_id = tokenizer.eos_token_id
        self.prepend_input_ids = prepend_input_ids
        self.return_logits = return_logits
        self.seed = seed
        self.random_generator = None

    def get_random_generator(self, model):
        if self.random_generator is None:
            if self.seed is not None:
                device = next(iter(model.parameters())).device
                self.random_generator = torch.Generator(device).manual_seed(self.seed)

        return self.random_generator

    @abstractmethod
    def forward(self, model, input_ids):
        pass

    def __call__(self, model, input_ids) -> Any:
        return self.forward(model, input_ids)


class MambaSimpleGenerator(MambaGeneratorBase):
    def __init__(self, tokenizer, top_k=0, top_p=0.0, temperature=1.0, max_length=1024):
        super().__init__(tokenizer=tokenizer)

        assert (top_k > 0 or top_p > 0) and not (top_k > 0 and top_p > 0)

        self.max_length = max_length
        self.top_k = top_k
        self.top_p = top_p
        self.temperature = temperature

    def forward(self, model, input_ids):
        generate_kwargs = dict(
            input_ids=input_ids,
            max_length=input_ids.shape[1] + self.max_length,
            top_k=self.top_k,
            return_dict_in_generate=True,
            output_scores=self.return_logits,
            eos_token_id=self.eos_token_id,
        )
        # top_k=1 is deterministic and old mamba_ssm releases do not accept a
        # ``generator`` keyword.  Sampling modes still receive it when needed.
        if self.top_k != 1:
            generate_kwargs["generator"] = self.get_random_generator(model)
        out_seq = model.generate(**generate_kwargs)

        if not self.prepend_input_ids:
            out_seq.sequences = out_seq.sequences[:, input_ids.shape[1]:]

        if not self.return_logits:
            return out_seq.sequences
        else:
            return out_seq


class MambaBeamSearchGenerator(MambaGeneratorBase):
    def __init__(self, tokenizer, prepend_input_ids=False, return_logits=False, seed=0, min_length=5, max_length=1024, num_beams=3, **kwargs):
        super().__init__(tokenizer, prepend_input_ids, return_logits, seed)

        self.num_beams = num_beams
        self.min_length = min_length
        self.max_length = max_length
        self.kwargs = kwargs

    def forward(self, model, input_ids):
        return self.forward_mamba(model, input_ids)

    def forward_mamba(self, model, input_ids):
        device = input_ids.device
        batch_size = input_ids.shape[0]

        # instantiate beam scorer
        beam_scorer = BeamSearchScorer(
            batch_size=batch_size,
            num_beams=self.num_beams,
            device=device,
        )
        # instantiate logits processors
        min_length_processor = MinLengthLogitsProcessor(
            self.min_length,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        # Transformers stores eos_token_id as a CPU tensor in some versions,
        # while vocab_tensor/scores are already on CUDA during generation.
        if isinstance(min_length_processor.eos_token_id, torch.Tensor):
            min_length_processor.eos_token_id = min_length_processor.eos_token_id.to(device)
        logits_processor = LogitsProcessorList([min_length_processor])

        stopping_criteria = StoppingCriteriaList([MaxLengthCriteria(max_length=input_ids.shape[1] + self.max_length)])

        input_ids = input_ids.repeat_interleave(self.num_beams, dim=0)

        outputs = mamba_beam_search(
            model,
            input_ids,
            beam_scorer,
            logits_processor=logits_processor,
            stopping_criteria=stopping_criteria,
            sequential=False,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            output_scores=False,
            output_logits=self.return_logits,
            output_attentions=False,
            output_hidden_states=False,
            return_dict_in_generate=True,
            verbose=False,
            tokenizer=self.tokenizer,
            **self.kwargs)

        if not self.prepend_input_ids:
            outputs.sequences = outputs.sequences[:, input_ids.shape[1]:]

        if not self.return_logits:
            outputs = outputs.sequences

        return outputs


def create_generator(tokenizer, **kwargs):
    num_beams = kwargs.get("num_beams")
    if num_beams is not None:
        num_beams = int(num_beams)
        if num_beams < 1:
            raise ValueError(f"num_beams must be at least 1, got {num_beams}")
        if num_beams > 1:
            beam_kwargs = dict(kwargs)
            beam_kwargs["num_beams"] = num_beams
            return MambaBeamSearchGenerator(tokenizer=tokenizer, **beam_kwargs)

        # Hugging Face treats num_beams=1 as greedy decoding.  Do not create a
        # BeamSearchScorer here: it explicitly rejects a single beam.  Mamba's
        # native GenerationMixin uses top_k=1 for the equivalent greedy path.
        greedy_kwargs = dict(kwargs)
        greedy_kwargs.pop("num_beams", None)
        greedy_kwargs.pop("min_length", None)
        greedy_kwargs["top_k"] = 1
        greedy_kwargs["top_p"] = 0.0
        return MambaSimpleGenerator(tokenizer=tokenizer, **greedy_kwargs)

    simple_kwargs = dict(kwargs)
    simple_kwargs.pop("min_length", None)
    return MambaSimpleGenerator(tokenizer=tokenizer, **simple_kwargs)
