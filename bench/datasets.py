"""Seeded synthetic workloads: random token ids, so nothing needs to be downloaded."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import astuple, replace

from bench.types import Request

SPECIAL_IDS = 1024  # the top of the vocabulary holds EOS and the other special tokens


def random_dataset(num_requests: int, input_len: int, output_len: int, range_ratio: float,
                   seed: int, vocab_size: int) -> list[Request]:
    """Random token ids, with lengths drawn uniformly from len * [1 - r, 1 + r]."""
    rng = random.Random(seed)

    def length(n: int) -> int:
        return rng.randint(max(1, int(n * (1 - range_ratio))), max(1, int(n * (1 + range_ratio))))

    return [
        Request(i, [rng.randrange(vocab_size - SPECIAL_IDS) for _ in range(length(input_len))],
                length(output_len))
        for i in range(num_requests)
    ]


def shared_prefix_dataset(num_requests: int, prefix_len: int, input_len: int, output_len: int,
                          range_ratio: float, seed: int, vocab_size: int,
                          suffix_seed: int | None = None) -> list[Request]:
    """Every prompt starts with the same prefix_len tokens (a system prompt, say), chosen by seed,
    followed by its own suffix, chosen by suffix_seed (seed + 1 if not given)."""
    rng = random.Random(seed)
    prefix = [rng.randrange(vocab_size - SPECIAL_IDS) for _ in range(prefix_len)]
    rest = random_dataset(num_requests, input_len, output_len, range_ratio,
                          seed + 1 if suffix_seed is None else suffix_seed, vocab_size)
    return [replace(r, prompt_ids=prefix + r.prompt_ids) for r in rest]


def with_cancellations(requests: list[Request], ratio: float, seed: int) -> list[Request]:
    """A share `ratio` of the clients leave after a random number of tokens."""
    rng = random.Random(seed + 7)
    return [
        replace(r, cancel_after=rng.randint(1, r.max_tokens - 1))
        if r.max_tokens > 1 and rng.random() < ratio else r
        for r in requests
    ]


def workload_hash(requests: list[Request]) -> str:
    """Runs are only comparable when this matches."""
    data = json.dumps([astuple(r) for r in requests]).encode()
    return hashlib.sha256(data).hexdigest()[:12]


def add_args(parser: argparse.ArgumentParser, num_prompts: int, input_len: int, output_len: int) -> None:
    group = parser.add_argument_group("workload")
    group.add_argument("--dataset", choices=["random", "shared-prefix"], default="random")
    group.add_argument("--num-prompts", type=int, default=num_prompts)
    group.add_argument("--input-len", type=int, default=input_len, help="for shared-prefix: after the prefix")
    group.add_argument("--output-len", type=int, default=output_len)
    group.add_argument("--range-ratio", type=float, default=0.0, help="vary lengths by this fraction")
    group.add_argument("--prefix-len", type=int, default=384, help="shared-prefix only")


def from_args(args: argparse.Namespace, vocab_size: int, seed: int) -> list[Request]:
    """The measured requests."""
    if args.dataset == "shared-prefix":
        return shared_prefix_dataset(args.num_prompts, args.prefix_len, args.input_len, args.output_len,
                                     args.range_ratio, seed, vocab_size)
    return random_dataset(args.num_prompts, args.input_len, args.output_len, args.range_ratio,
                          seed, vocab_size)


def warmup_from_args(args: argparse.Namespace, vocab_size: int, seed: int, count: int) -> list[Request]:
    """Requests to run before measuring. None repeats a measured prompt. With a shared prefix they
    carry the measured prefix and their own suffixes, so they can fill a prefix cache with exactly
    what the measured requests have in common."""
    own = seed + 1000
    if args.dataset == "shared-prefix":
        return shared_prefix_dataset(count, args.prefix_len, args.input_len, args.output_len,
                                     args.range_ratio, seed, vocab_size, suffix_seed=own)
    return random_dataset(count, args.input_len, args.output_len, args.range_ratio, own, vocab_size)
