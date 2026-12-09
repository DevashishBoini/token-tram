"""Online serving: requests arrive over time. The main benchmark."""

from __future__ import annotations

import argparse

from bench import datasets
from bench.driver import at_rate
from bench.load import add_run_args, run_load


def parse_slo(text: str) -> tuple[str, float]:
    name, _, limit = text.partition(":")
    if name not in ("ttft", "tpot", "e2el") or not limit:
        raise argparse.ArgumentTypeError(f"expected ttft:MS, tpot:MS or e2el:MS, got {text!r}")
    return name, float(limit)


def add_args(parser: argparse.ArgumentParser) -> None:
    datasets.add_args(parser, num_prompts=200, input_len=256, output_len=128)
    parser.add_argument("--request-rate", type=float, default=2.0, help="mean arrivals per second")
    parser.add_argument("--burstiness", type=float, default=1.0, help="1 = Poisson, below 1 = burstier")
    parser.add_argument("--cancel-ratio", type=float, default=0.0, help="share of clients that leave early")
    parser.add_argument("--goodput", type=parse_slo, nargs="+", metavar="METRIC:MS")
    add_run_args(parser, repeats=3)


def run(args: argparse.Namespace) -> dict:
    def prepare(requests):
        requests = datasets.with_cancellations(requests, args.cancel_ratio, args.seed)
        return at_rate(requests, args.request_rate, args.burstiness, args.seed)

    return run_load(args, "serve", prepare, dict(args.goodput or []))
