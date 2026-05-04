"""KV cache initialization and management."""

import torch
from transformers import StaticCache


def init_cache(model, batch_size, prompt_len, max_new_tokens, device):
    """Initialize StaticCache for efficient inference."""
    cache = StaticCache(
        model.config,
        max_batch_size=batch_size,
        max_cache_len=prompt_len + max_new_tokens,
        dtype=model.dtype,
        device=device,
    )
    return cache
