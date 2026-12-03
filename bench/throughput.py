"""Offline throughput: every request is there at t=0. Measures peak capacity."""

from __future__ import annotations

import argparse

from bench import datasets
from bench.load import add_run_args, run_load


def add_args(parser: argparse.ArgumentParser) -> None:
    datasets.add_args(parser, num_prompts=128, input_len=256, output_len=128)
    add_run_args(parser, repeats=3)


def run(args: argparse.Namespace) -> dict:
    return run_load(args, "throughput", lambda requests: requests, {})
