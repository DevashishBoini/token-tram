"""Next-token selection from a logits vector: greedy, or sampled with temperature, top-k and top-p.

Order: divide by the temperature, keep the top k, keep the smallest set reaching probability p,
softmax what is left, draw one token.
"""

from __future__ import annotations

import torch

GREEDY_BELOW = 1e-6  # a temperature this small is greedy: dividing by it would overflow into NaN


def sample_token(logits: torch.Tensor, *, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0,
                 generator: torch.Generator | None = None) -> int:
    """logits: (vocab,). Returns one token id. top_k=0 and top_p=1 are off."""
    return int(sample_on_device(logits, temperature=temperature, top_k=top_k, top_p=top_p, generator=generator))


def sample_on_device(logits: torch.Tensor, *, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0,
                     generator: torch.Generator | None = None) -> torch.Tensor:
    """sample_token, but the token stays where the logits are (a tensor of no dimensions), so nothing
    has to wait for the GPU."""
    if temperature < GREEDY_BELOW:
        return logits.argmax()
    logits = logits.float() / temperature
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.shape[-1])).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        ordered, index = torch.sort(logits, descending=True)
        probs = torch.softmax(ordered, dim=-1)
        # drop a token when those before it already reach top_p; the first is never dropped
        ordered = ordered.masked_fill(probs.cumsum(dim=-1) - probs >= top_p, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(0, index, ordered)
    return torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator)[0]
