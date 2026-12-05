"""What serve and throughput share: build the workload, warm up, run it a few times, summarize.

Prefix cache. Each repeat starts with an empty cache and runs the warmup requests. With a shared
prefix the cache is then kept ("warm": the prefix is already there when measuring starts) unless
--cold empties it ("cold": the measured requests have to fill it, so how early an engine shares
pages matters). Any other workload is measured on an empty cache. Warm and cold runs get different
workload names, so a report never compares one with the other.
"""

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
    parser.add_argument("--cold", action="store_true",
                        help="shared-prefix only: empty the prefix cache after warming up")
    engine.add_args(parser)


def run_load(args: argparse.Namespace, mode: str, prepare: Callable[[list[Request]], list[Request]],
             slos_ms: dict[str, float]) -> dict:
    shared = args.dataset == "shared-prefix"
    if args.cold and not shared:
        raise ValueError("--cold applies to --dataset shared-prefix; other workloads always start empty")
    keep_cache = shared and not args.cold
    if keep_cache and args.num_warmups < args.prefix_groups:
        raise ValueError("a warm run needs a warmup request per prefix group; use --cold for none")
    logger.info("loading %s", args.model)
    eng = engine.from_args(args)
    logger.info("model loaded in %.1f s, engine ready after another %.1f s", eng.load_s, eng.init_s)
    requests = prepare(datasets.from_args(args, eng.vocab_size, args.seed))
    warmup = datasets.warmup_from_args(args, eng.vocab_size, args.seed, args.num_warmups)
    workload = datasets.workload_hash(requests)
    if shared:
        workload += "-warm" if keep_cache else "-cold"
    runs, engine_stats = [], []
    gpu_before = metrics.gpu_state()
    for i in range(args.repeats):
        label = f"{args.label} {mode} {i + 1}/{args.repeats}"
        eng.reset()
        if warmup:
            drive(eng, warmup, f"{label} warmup", show_progress=False)
        eng.reset(keep_cache=keep_cache)
        records, duration = drive(eng, requests, label)
        stats = eng.stats()
        metrics.verify(records)
        if stats.get("leaked_pages"):
            raise metrics.InvalidRun(f"{stats['leaked_pages']} KV pages are still held after the run")
        summary = metrics.summarize(records, duration, slos_ms,
                                    long_from=args.long_input_len if args.long_fraction else None)
        if shared:  # the shared part of all prompt tokens is the most a warm cache can supply
            prompt_tokens = sum(len(r.prompt_ids) for r in requests)
            summary["shared_percent"] = 100 * args.prefix_len * len(requests) / prompt_tokens
            summary["prefix_hit_percent"] = 100 * stats.get("prefix_hit_rate", 0.0)
        logger.info("%s: %.1f s, %.0f output tok/s, %d preemptions", label, duration,
                    summary["output_throughput"], stats.get("preemptions", 0))
        runs.append(summary)
        engine_stats.append(stats)
    return {
        "mode": mode,
        "workload": workload,
        "summary": metrics.median_of(runs),
        "engine": metrics.median_of(engine_stats),
        "runs": runs,
        "gpu": {"before": gpu_before, "after": metrics.gpu_state()},
    }
