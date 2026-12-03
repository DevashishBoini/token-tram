"""What serve and throughput share: build the workload, warm up, run it a few times, summarize."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable

from bench import datasets, engine, metrics
from bench.driver import drive
from bench.types import Request

logger = logging.getLogger("bench")


def add_run_args(parser: argparse.ArgumentParser, repeats: int) -> None:
    parser.add_argument("--repeats", type=int, default=repeats, help="measured runs; the median is reported")
    parser.add_argument("--num-warmups", type=int, default=4, help="untimed requests before each run")
    engine.add_args(parser)


def run_load(args: argparse.Namespace, mode: str, prepare: Callable[[list[Request]], list[Request]],
             slos_ms: dict[str, float]) -> dict:
    logger.info("loading %s", args.model)
    eng = engine.from_args(args)
    logger.info("model loaded in %.1f s, engine ready after another %.1f s", eng.load_s, eng.init_s)
    requests = prepare(datasets.from_args(args, eng.vocab_size, args.seed))
    # warmup uses its own seed: reusing measured prompts would pre-fill a prefix cache with them
    warmup = datasets.from_args(args, eng.vocab_size, args.seed + 1000, count=args.num_warmups)
    runs, engine_stats = [], []
    gpu_before = metrics.gpu_state()
    for i in range(args.repeats):
        label = f"{args.label} {mode} {i + 1}/{args.repeats}"
        eng.reset()
        if warmup:
            drive(eng, warmup, f"{label} warmup", show_progress=False)
        eng.reset()
        records, duration = drive(eng, requests, label)
        stats = eng.stats()
        metrics.verify(records)
        if stats.get("leaked_pages"):
            raise metrics.InvalidRun(f"{stats['leaked_pages']} KV pages are still held after the run")
        summary = metrics.summarize(records, duration, slos_ms)
        logger.info("%s: %.1f s, %.0f output tok/s, %d preemptions", label, duration,
                    summary["output_throughput"], stats["preemptions"])
        runs.append(summary)
        engine_stats.append(stats)
    return {
        "mode": mode,
        "workload": datasets.workload_hash(requests),
        "summary": metrics.median_of(runs),
        "engine": metrics.median_of(engine_stats),
        "runs": runs,
        "gpu": {"before": gpu_before, "after": metrics.gpu_state()},
    }
