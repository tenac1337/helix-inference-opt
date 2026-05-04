"""Inference strategy for the inference-opt task.

This multi-file version requires coordinated changes across modules:
- kernels.py: attention implementation, torch.compile strategy
- cache.py: KV cache initialization parameters
- batching.py: prefill + decode loop structure
- utils.py: result formatting
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from prepare import evaluate
from kernels import setup_decode_kernel
from cache import init_cache
from batching import prefill_and_decode
from utils import display_results

BATCH_SIZE = 1
_setup_done = False
_device = None


def setup(model):
    """One-time setup across all modules."""
    global _setup_done, _device
    if _setup_done:
        return
    _setup_done = True
    _device = next(model.parameters()).device
    setup_decode_kernel(model, _device)


def infer(model, tokenizer, prompts: list[list[int]], max_new_tokens: int) -> list[list[int]]:
    """Main inference entry point coordinating all modules."""
    setup(model)
    
    input_ids = torch.tensor(prompts, dtype=torch.long, device=_device)
    batch_size = input_ids.shape[0]
    prompt_len = input_ids.shape[1]

    cache = init_cache(model, batch_size, prompt_len, max_new_tokens, _device)
    
    return prefill_and_decode(model, input_ids, max_new_tokens, cache, _device, prompt_len)


if __name__ == "__main__":
    results = evaluate(infer, batch_size=BATCH_SIZE)
    display_results(results)
