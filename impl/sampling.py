"""Next-token selection from a logits vector: greedy, or sampled with temperature, top-k and top-p.

Order of operations (same as most engines):
  1. temperature: divide logits by T (T = 0 means greedy argmax, nothing else applies)
  2. top-k: keep the k largest logits, mask the rest to -inf
  3. top-p: keep the smallest set of tokens whose probability sums to at least p
  4. softmax over what is left, then draw one token with torch.multinomial
"""

from __future__ import annotations

import torch

GREEDY_BELOW = 1e-6  # a temperature this small is greedy: dividing by it would overflow into NaN


def sample_token(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> int:
    """logits: (vocab,). Returns one token id. Reads the token to the host (a GPU sync)."""
    return int(sample_token_tensor(logits, temperature=temperature, top_k=top_k,
                                   top_p=top_p, generator=generator))


def sample_token_tensor(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Same as sample_token, but the token stays a 0-dim tensor on the logits' device.

    No host sync happens here, so the engine can launch the next step before reading it.
    """
    if temperature < GREEDY_BELOW:
        return logits.argmax()

    logits = logits.float() / temperature

    if top_k > 0:
        kth_value = torch.topk(logits, min(top_k, logits.shape[-1])).values[-1]
        logits = logits.masked_fill(logits < kth_value, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        # Drop a token when the tokens before it already reach top_p. The top token is
        # never dropped, because nothing comes before it.
        cumulative_before = sorted_probs.cumsum(dim=-1) - sorted_probs
        sorted_logits = sorted_logits.masked_fill(cumulative_before >= top_p, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(0, sorted_idx, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=generator)[0]
