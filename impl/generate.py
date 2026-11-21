"""Generation loops. Stage 1: greedy decoding, no KV cache (each step reruns the full sequence)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import nn


@torch.inference_mode()
def greedy_generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_ids: Sequence[int] = (),
    on_token: Callable[[int], None] | None = None,
) -> list[int]:
    """input_ids: (1, prompt_len). Returns the new token ids.

    Like Hugging Face generate(), the EOS token is included in the output when
    it is produced, and generation stops there.

    on_token, if given, is called with each new token id as soon as it is known.
    The benchmark uses it to timestamp tokens. int() already syncs the GPU, so
    the timestamps reflect finished work.
    """
    if input_ids.shape[0] != 1:
        raise ValueError("greedy_generate supports batch size 1 in stage 1")

    ids = input_ids
    new_ids: list[int] = []
    for _ in range(max_new_tokens):
        logits = model(ids, logits_to_keep=1)  # (1, 1, vocab): only the last position
        next_id = int(logits[0, -1].argmax())
        new_ids.append(next_id)
        if on_token is not None:
            on_token(next_id)
        if next_id in eos_token_ids:
            break
        next_tensor = torch.tensor([[next_id]], dtype=ids.dtype, device=ids.device)
        ids = torch.cat([ids, next_tensor], dim=1)
    return new_ids
