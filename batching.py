"""Batching and decoding loop."""

import torch
from kernels import get_compiled_decode


def prefill_and_decode(model, input_ids, max_new_tokens, cache, device, prompt_len):
    """Run prefill + auto-regressive decode."""
    batch_size = input_ids.shape[0]
    generated = torch.zeros(batch_size, max_new_tokens, dtype=torch.long, device=device)

    with torch.inference_mode():
        # Prefill
        cache_position = torch.arange(prompt_len, device=device, dtype=torch.long)
        out = model(
            input_ids,
            cache_position=cache_position,
            past_key_values=cache,
            use_cache=True,
            return_dict=False,
        )
        next_token = out[0][:, -1, :].argmax(dim=-1)
        past_kv = out[1]
        generated[:, 0] = next_token

        # Decode with compiled kernel
        decode_fn = get_compiled_decode()
        cache_pos = torch.zeros(1, device=device, dtype=torch.long)
        base = prompt_len
        
        for i in range(1, max_new_tokens):
            cache_pos.fill_(base + i - 1)
            torch.compiler.cudagraph_mark_step_begin()
            next_token, past_kv = decode_fn(
                next_token.unsqueeze(1), cache_pos, past_kv
            )
            next_token = next_token.clone()
            generated[:, i] = next_token

    return [generated[b].tolist() for b in range(batch_size)]
