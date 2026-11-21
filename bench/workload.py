"""Seeded synthetic workloads: random token ids, so no dataset download is needed."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    prompt_ids: list[int]
    max_new_tokens: int


def make_requests(
    *,
    vocab_size: int,
    prompt_len: int,
    output_len: int,
    count: int,
    seed: int,
    pool: list[int] | None = None,
) -> list[Request]:
    """`count` requests with random prompts of `prompt_len` tokens.

    The same seed always gives the same requests, so runs at different commits
    measure the same work. By default ids are drawn below the top 1024 of the
    vocabulary, which holds the special tokens (EOS and similar). If `pool` is
    given, ids are drawn from it instead (stage 3 uses ascii_token_pool).
    """
    rng = random.Random(seed)
    if pool is None:
        high = vocab_size - 1024
        draw = lambda: rng.randrange(high)  # noqa: E731
    else:
        draw = lambda: rng.choice(pool)  # noqa: E731
    return [
        Request([draw() for _ in range(prompt_len)], output_len)
        for _ in range(count)
    ]


def ascii_token_pool(tokenizer, vocab_size: int) -> list[int]:
    """Ids whose text is a plain ASCII piece that encodes back to that same single id.

    Prompts drawn from this pool survive a text round trip (decode, then encode),
    so the text API and the token API see the same model input. The benchmark
    still counts mismatches, in case a merge changes the length.
    """
    pool = []
    for token_id in range(vocab_size - 1024):
        piece = tokenizer.decode([token_id])
        if piece and piece.isascii() and piece.strip() and tokenizer.encode(piece) == [token_id]:
            pool.append(token_id)
    return pool
