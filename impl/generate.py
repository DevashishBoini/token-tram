"""Generation loops. Stage 1: decoding with no KV cache (each step reruns the full sequence).

generate() covers greedy (temperature=0) and sampling. greedy_generate() is the greedy case.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence

import torch
from torch import nn

from impl.sampling import sample_token


@torch.inference_mode()
def generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 0,
    eos_token_ids: Sequence[int] = (),
    on_token: Callable[[int], None] | None = None,
    cancel: threading.Event | None = None,
) -> list[int]:
    """input_ids: (1, prompt_len). Returns the new token ids.

    temperature=0 is greedy decoding. Otherwise each token is sampled with the given
    temperature, top_k and top_p. seed fixes the random draws, so the same call
    gives the same tokens.

    Like Hugging Face generate(), the EOS token is included in the output when
    it is produced, and generation stops there.

    on_token, if given, is called with each new token id as soon as it is known.
    The benchmark uses it to timestamp tokens. int() already syncs the GPU, so
    the timestamps reflect finished work.

    cancel, if given, is checked before each step. Once set, generation stops
    and the tokens so far are returned (the server sets it when a client leaves).
    """
    if input_ids.shape[0] != 1:
        raise ValueError("generate supports batch size 1 in stage 2")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if top_k < 0:
        raise ValueError("top_k must be >= 0 (0 disables it)")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")

    generator = torch.Generator(device=input_ids.device).manual_seed(seed)
    ids = input_ids
    new_ids: list[int] = []
    for _ in range(max_new_tokens):
        if cancel is not None and cancel.is_set():
            break
        logits = model(ids, logits_to_keep=1)  # (1, 1, vocab): only the last position
        next_id = sample_token(
            logits[0, -1],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
        )
        new_ids.append(next_id)
        if on_token is not None:
            on_token(next_id)
        if next_id in eos_token_ids:
            break
        next_tensor = torch.tensor([[next_id]], dtype=ids.dtype, device=ids.device)
        ids = torch.cat([ids, next_tensor], dim=1)
    return new_ids


def greedy_generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_ids: Sequence[int] = (),
    on_token: Callable[[int], None] | None = None,
) -> list[int]:
    """Greedy decoding. Same as generate(temperature=0)."""
    return generate(
        model,
        input_ids,
        max_new_tokens,
        temperature=0.0,
        eos_token_ids=eos_token_ids,
        on_token=on_token,
    )
