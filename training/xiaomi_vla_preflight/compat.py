"""Explicit same-image compatibility shims for legacy custom Qwen code."""

import torch


def default_rope(config, device=None, seq_len=None):
    del seq_len
    head_dim = getattr(
        config, "head_dim", config.hidden_size // config.num_attention_heads
    )
    partial = getattr(config, "partial_rotary_factor", 1.0)
    dimension = int(head_dim * partial)
    indices = torch.arange(0, dimension, 2, device=device, dtype=torch.int64).float()
    frequencies = 1.0 / (config.rope_theta ** (indices / dimension))
    return frequencies, 1.0


def install(model_class):
    import importlib

    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLForConditionalGeneration,
    )

    module = importlib.import_module(model_class.__module__)
    changes = []
    if "default" not in module.ROPE_INIT_FUNCTIONS:
        module.ROPE_INIT_FUNCTIONS["default"] = default_rope
        changes.append("restore analytic default RoPE initializer")
    legacy = module.Qwen3VLForConditionalGeneration
    if isinstance(legacy._tied_weights_keys, list):
        legacy._tied_weights_keys = dict(
            Qwen3VLForConditionalGeneration._tied_weights_keys
        )
        changes.append("use current native Qwen tied-weight mapping")
    return changes
