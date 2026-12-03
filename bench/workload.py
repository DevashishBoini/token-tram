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
    output_range: tuple[int, int] | None = None,
    shared_prefix_len: int = 0,
) -> list[Request]:
    """`count` requests with random prompts of `prompt_len` tokens.

    The same seed always gives the same requests, so runs at different commits
    measure the same work. By default ids are drawn below the top 1024 of the
    vocabulary, which holds the special tokens (EOS and similar). If `pool` is
    given, ids are drawn from it instead (stage 3 uses ascii_token_pool).

    output_range=(lo, hi) gives each request its own output length, drawn uniformly
    from [lo, hi] (stage 5 uses 16 to 512). It uses a separate random stream, so the
    prompts are the same with or without it.

    shared_prefix_len=n makes the first n tokens of every prompt the same (a system prompt, say),
    drawn from its own random stream; the rest of each prompt is its own. 0 gives the prompts
    above unchanged. n must be below prompt_len.
    """
    if not 0 <= shared_prefix_len < prompt_len:
        raise ValueError("shared_prefix_len must be at least 0 and below prompt_len")
    rng = random.Random(seed)
    if pool is None:
        high = vocab_size - 1024
        draw = lambda: rng.randrange(high)  # noqa: E731
    else:
        draw = lambda: rng.choice(pool)  # noqa: E731
    length_rng = random.Random(seed + 1)
    prefix_rng = random.Random(seed + 2)
    shared = [prefix_rng.randrange(vocab_size - 1024) if pool is None else prefix_rng.choice(pool)
              for _ in range(shared_prefix_len)]
    requests = []
    for _ in range(count):
        prompt = shared + [draw() for _ in range(prompt_len - shared_prefix_len)]
        new_tokens = length_rng.randint(*output_range) if output_range else output_len
        requests.append(Request(prompt, new_tokens))
    return requests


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
