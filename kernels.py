"""CUDA kernels and torch.compile optimization."""

import torch

_decode_compiled = None


def setup_decode_kernel(model, device):
    """Compile the decode function for single-token generation."""
    global _decode_compiled
    
    model.config._attn_implementation = "eager"
    for layer in model.model.layers:
        layer.self_attn.config._attn_implementation = "eager"

    @torch.compile(mode="max-autotune", fullgraph=True)
    def decode(token, cache_position, past_kv):
        out = model(
            token,
            cache_position=cache_position,
            past_key_values=past_kv,
            use_cache=True,
            return_dict=False,
        )
        return out[0][:, -1, :].argmax(dim=-1), out[1]

    _decode_compiled = decode
    return _decode_compiled


def get_compiled_decode():
    """Get the compiled decode function."""
    return _decode_compiled
