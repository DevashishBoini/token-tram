"""Seeded synthetic workloads: random token ids, so nothing needs to be downloaded."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import astuple, replace

from bench.types import Request

SPECIAL_IDS = 1024  # the top of the vocabulary holds EOS and the other special tokens


def random_tokens(rng: random.Random, n: int, vocab_size: int) -> list[int]:
    return [rng.randrange(vocab_size - SPECIAL_IDS) for _ in range(n)]


def random_dataset(num_requests: int, input_len: int, output_len: int, range_ratio: float,
                   seed: int, vocab_size: int, output_range: tuple[int, int] | None = None) -> list[Request]:
    """Random token ids, with lengths drawn uniformly from len * [1 - r, 1 + r]. output_range
    (low, high) draws output lengths from that range instead."""
    rng = random.Random(seed)

    def length(n: int) -> int:
        return rng.randint(max(1, int(n * (1 - range_ratio))), max(1, int(n * (1 + range_ratio))))

    return [
        Request(i, random_tokens(rng, length(input_len), vocab_size),
                rng.randint(*output_range) if output_range else length(output_len))
        for i in range(num_requests)
    ]


def shared_prefix_dataset(num_requests: int, prefix_len: int, input_len: int, output_len: int,
                          range_ratio: float, seed: int, vocab_size: int,
                          suffix_seed: int | None = None, groups: int = 1, in_turn: bool = False,
                          output_range: tuple[int, int] | None = None) -> list[Request]:
    """Every prompt starts with one of `groups` shared prefixes of prefix_len tokens (system prompts,
    say), chosen by seed, followed by its own suffix, chosen by suffix_seed (seed + 1 if not given).
    A request's group is random, or with in_turn the groups take turns, so all of them appear."""
    rng = random.Random(seed)
    prefixes = [random_tokens(rng, prefix_len, vocab_size) for _ in range(groups)]
    pick = random.Random(seed + 13)
    rest = random_dataset(num_requests, input_len, output_len, range_ratio,
                          seed + 1 if suffix_seed is None else suffix_seed, vocab_size, output_range)
    return [replace(r, prompt_ids=prefixes[i % groups if in_turn else pick.randrange(groups)] + r.prompt_ids)
            for i, r in enumerate(rest)]


def with_long_prompts(requests: list[Request], ratio: float, long_len: int, seed: int,
                      vocab_size: int) -> list[Request]:
    """A share `ratio` of the requests, picked at random, get a prompt of long_len tokens instead."""
    rng = random.Random(seed + 11)
    chosen = set(rng.sample(range(len(requests)), round(len(requests) * ratio)))
    return [replace(r, prompt_ids=random_tokens(rng, long_len, vocab_size)) if i in chosen else r
            for i, r in enumerate(requests)]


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
    group.add_argument("--output-range", type=int, nargs=2, metavar=("LOW", "HIGH"),
                       help="draw output lengths from this range instead of around --output-len")
    group.add_argument("--long-fraction", type=float, default=0.0,
                       help="random only: share of requests with a long prompt, reported separately")
    group.add_argument("--long-input-len", type=int, default=3072)
    group.add_argument("--prefix-len", type=int, default=384, help="shared-prefix only")
    group.add_argument("--prefix-groups", type=int, default=1, help="shared-prefix only: different prefixes")


def from_args(args: argparse.Namespace, vocab_size: int, seed: int) -> list[Request]:
    """The measured requests."""
    if args.dataset == "shared-prefix":
        if args.long_fraction:
            raise ValueError("--long-fraction applies to --dataset random")
        return shared_prefix_dataset(args.num_prompts, args.prefix_len, args.input_len, args.output_len,
                                     args.range_ratio, seed, vocab_size, groups=args.prefix_groups,
                                     output_range=args.output_range)
    requests = random_dataset(args.num_prompts, args.input_len, args.output_len, args.range_ratio,
                              seed, vocab_size, args.output_range)
    return with_long_prompts(requests, args.long_fraction, args.long_input_len, seed, vocab_size)


def warmup_from_args(args: argparse.Namespace, vocab_size: int, seed: int, count: int) -> list[Request]:
    """Requests to run before measuring. None repeats a measured prompt. With shared prefixes they
    carry the measured prefixes, taken in turn, and their own suffixes, so they can fill a prefix
    cache with exactly what the measured requests have in common."""
    own = seed + 1000
    if args.dataset == "shared-prefix":
        return shared_prefix_dataset(count, args.prefix_len, args.input_len, args.output_len,
                                     args.range_ratio, seed, vocab_size, suffix_seed=own,
                                     groups=args.prefix_groups, in_turn=True, output_range=args.output_range)
    return random_dataset(count, args.input_len, args.output_len, args.range_ratio, own, vocab_size,
                          args.output_range)
