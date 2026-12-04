"""One fixed batch with nothing else running: the cost of prefill and of a decode step.

Timed by token arrival, not by step() call: with overlapped execution the first step returns no
tokens, so step boundaries don't say when prefill ended.
"""

from __future__ import annotations

import argparse
import logging

from bench import datasets, engine, metrics
from bench.driver import drive

logger = logging.getLogger("bench")


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--num-warmups", type=int, default=3)
    engine.add_args(parser)


def run(args: argparse.Namespace) -> dict:
    eng = engine.from_args(args)
    batch = datasets.random_dataset(args.batch_size, args.input_len, args.output_len, 0.0,
                                    args.seed, eng.vocab_size)
    prefill, step, total = [], [], []
    gpu_before = metrics.gpu_state()
    for i in range(args.num_warmups + args.iterations):
        eng.reset()  # also empties the prefix cache, so every iteration computes its prompts
        records, duration = drive(eng, batch, "latency", show_progress=False)
        metrics.verify(records)
        if i < args.num_warmups:
            continue
        prefill.append(max(r.ttft for r in records))  # until every request has its first token
        step.extend(records[0].itls)
        total.append(duration)
        logger.info("%s latency %d/%d: batch %.0f ms", args.label, i - args.num_warmups + 1,
                    args.iterations, duration * 1000)
    return {
        "mode": "latency",
        "workload": datasets.workload_hash(batch),
        "summary": {
            "prefill_ms": metrics.distribution_ms(prefill),
            "decode_step_ms": metrics.distribution_ms(step),
            "batch_ms": metrics.distribution_ms(total),
        },
        "engine": eng.stats(),
        "gpu": {"before": gpu_before, "after": metrics.gpu_state()},
    }
