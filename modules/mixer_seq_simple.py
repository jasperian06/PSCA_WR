from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def _mamba_config_get(config, key, default=None):
    aliases = {
        "hidden_size": "d_model",
        "num_hidden_layers": "n_layer",
        "vocab_size": "vocab_size",
    }
    return getattr(config, aliases.get(key, key), default)


if not hasattr(MambaConfig, "__contains__"):
    MambaConfig.__contains__ = lambda self, key: _mamba_config_get(self, key, None) is not None
    MambaConfig.__getitem__ = lambda self, key: _mamba_config_get(self, key)
    MambaConfig.get = _mamba_config_get
if not hasattr(MambaConfig, "model_type"):
    MambaConfig.model_type = "mamba"


def _drop_transformer_only_kwargs(kwargs):
    for key in (
        "attention_mask",
        "labels",
        "output_attentions",
        "past_key_values",
        "return_dict",
        "use_cache",
    ):
        kwargs.pop(key, None)
    return kwargs


class MambaLMHeadModelPeft(MambaLMHeadModel):
    def __init__(self, config: MambaConfig, initializer_cfg=None, device=None, dtype=None, **kwargs) -> None:
        import inspect
        sig = inspect.signature(super().__init__)
        has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_keyword:
            filtered_kwargs = kwargs
        else:
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
        super().__init__(config, initializer_cfg, device, dtype, **filtered_kwargs)


    @classmethod
    def from_pretrained(cls, pretrained_model_name, device=None, dtype=None, **kwargs):
        import inspect
        from mamba_ssm.models.mixer_seq_simple import load_config_hf, load_state_dict_hf
        config_data = load_config_hf(pretrained_model_name)
        sig = inspect.signature(MambaConfig.__init__)
        valid_keys = set(sig.parameters.keys()) - {'self'}
        if config_data.get("ssm_cfg", {}).get("layer") == "Mamba2":
            try:
                from mamba_ssm.modules.mamba2 import Mamba2
            except ImportError as exc:
                raise RuntimeError("This Mamba-2 checkpoint requires the separate Mamba-2 environment.") from exc
        filtered_config_data = {k: v for k, v in config_data.items() if k in valid_keys}
        config = MambaConfig(**filtered_config_data)
        model = cls(config, device=device, dtype=dtype, **kwargs)
        model.load_state_dict(load_state_dict_hf(pretrained_model_name, device=device, dtype=dtype))
        return model


    def get_mamba_blocks(self):
        blocks = self.backbone.layers
        mamba_blocks = [b.mixer for b in blocks]
        return mamba_blocks

    def split_layers(self):
        for m in self.get_mamba_blocks():
            if hasattr(m, "split_layers"):
                m.split_layers()

    def combine_layers(self):
        for m in self.get_mamba_blocks():
            if hasattr(m, "combine_layers"):
                m.combine_layers()

    @property
    def word_embeddings(self):
        return self.backbone.embedding

    def get_input_embeddings(self):
        return self.backbone.embedding

    def set_input_embeddings(self, value):
        self.backbone.embedding = value

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        _drop_transformer_only_kwargs(kwargs)
        return {"input_ids": input_ids, **kwargs}

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        position_ids=None,
        inference_params=None,
        num_last_tokens=0,
        output_hidden_states=False,
        **mixer_kwargs,
    ):
        _drop_transformer_only_kwargs(mixer_kwargs)
        if inputs_embeds is not None or output_hidden_states:
            raise ValueError("The main-experiment release supports input_ids and logits only.")
        return super().forward(
            input_ids,
            position_ids=position_ids,
            inference_params=inference_params,
            num_last_tokens=num_last_tokens,
            **mixer_kwargs,
        )

    @property
    def device(self):
        return self.backbone.embedding.weight.device
