"""Seeded synthetic workloads: random token ids, so no dataset download is needed."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    prompt_ids: list[int]
    max_new_tokens: int


def make_requests(
    *, vocab_size: int, prompt_len: int, output_len: int, count: int, seed: int
) -> list[Request]:
    """`count` requests with random prompts of `prompt_len` tokens.

    The same seed always gives the same requests, so runs at different commits
    measure the same work. Ids are drawn below the top 1024 of the vocabulary,
    which holds the special tokens (EOS and similar).
    """
    rng = random.Random(seed)
    high = vocab_size - 1024
    return [
        Request([rng.randrange(high) for _ in range(prompt_len)], output_len)
        for _ in range(count)
    ]
