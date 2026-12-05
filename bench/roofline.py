"""Roofline: what a decode step could take at the GPU's own limits, against what it does take.

For fixed shapes (batch, context length) the step's floating-point work and the bytes it must read
are counted from the model's dimensions. The ceilings, peak bfloat16 matrix multiply and memory copy
bandwidth, are measured on the same GPU just before. A step cannot be faster than the larger of
work / peak and bytes / bandwidth. The count covers the matrix multiplies, attention, and reading the
weights and the KV cache once, so it is a lower bound on both. GPU busy time (all kernels and copies,
from torch.profiler) shows how much of a step the GPU spends idle, waiting for the CPU.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import statistics
import time

from bench import datasets, engine, metrics
from bench.types import Request

logger = logging.getLogger("bench")


def step_cost(cfg, batch: int, context: int, cached: bool, itemsize: int = 2) -> tuple[float, float]:
    """(FLOPs, bytes read) of one step giving each of `batch` requests one token, with `context`
    tokens before it. Without a KV cache the whole sequence goes through the model again."""
    queries = cfg.num_heads * cfg.head_dim
    keys = cfg.num_kv_heads * cfg.head_dim
    # multiply-adds per token through the weights: q, k, v and o projections, then the gated MLP
    layers = cfg.num_layers * cfg.hidden_size * (2 * queries + 2 * keys + 3 * cfg.intermediate_size)
    head = cfg.hidden_size * cfg.vocab_size  # scoring the vocabulary, for the last token only
    pair = cfg.num_layers * cfg.num_heads * 2 * cfg.head_dim  # one query attending to one key: q.k and a.v
    weights = (layers + head) * itemsize  # one weight per multiply-add of a single token
    if cached:
        work = layers + head + pair * context
        kv = context * cfg.num_layers * 2 * keys * itemsize
    else:
        work = layers * context + head + pair * context * (context + 1) / 2
        kv = 0
    return 2.0 * batch * work, float(weights + batch * kv)


def bound(flops: float, read: float, peak_flops: float, bandwidth: float) -> tuple[str, float]:
    """Which ceiling limits the step, and the least time it allows, in seconds."""
    compute, memory = flops / peak_flops, read / bandwidth
    return ("compute", compute) if compute >= memory else ("memory", memory)


def busy_time(spans: list[tuple[float, float]]) -> float:
    """Total length covered by (start, end) spans, overlaps counted once."""
    total, covered = 0.0, float("-inf")
    for start, end in sorted(spans):
        if end > covered:
            total += end - max(start, covered)
            covered = end
    return total


def measure_ceilings(torch, size: int = 4096, copy_mib: int = 256, trials: int = 20) -> dict:
    """Best of several trials: peak bfloat16 matmul FLOP/s, and bytes/s moved (read plus written)
    by a large copy within GPU memory."""

    def best(operation) -> float:
        times = []
        for i in range(trials + 2):  # the first two warm up
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(4):
                operation()
            torch.cuda.synchronize()
            if i >= 2:
                times.append((time.perf_counter() - start) / 4)
        return min(times)

    a = torch.randn(size, size, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(size, size, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(a)
    flops = 2 * size**3 / best(lambda: torch.mm(a, b, out=out))
    source = torch.ones(copy_mib * 2**20, device="cuda", dtype=torch.uint8)
    target = torch.empty_like(source)
    bandwidth = 2 * source.numel() / best(lambda: target.copy_(source))
    del a, b, out, source, target
    torch.cuda.empty_cache()
    return {"peak_gflops": flops / 1e9, "bandwidth_gb_s": bandwidth / 1e9}


def window(eng, requests: list[Request], skip: int, measure: int, around=None) -> tuple[float, float]:
    """Run the batch; time the stretch in which every request goes from `skip` tokens to
    `skip + measure`. Returns (seconds, steps in the stretch)."""
    eng.reset()
    for request in requests:
        eng.add_request(request)
    count = {r.req_id: 0 for r in requests}

    def advance(target: int) -> None:
        while min(count.values()) < target:
            if not eng.has_unfinished():
                raise metrics.InvalidRun("the engine finished before the measured stretch ended")
            for event in eng.step():
                if not event.finished:
                    count[event.req_id] += 1
                elif event.finished != "length":
                    raise metrics.InvalidRun(f"request {event.req_id} finished {event.finished}: {event.error}")

    advance(skip)
    before = sum(count.values())
    with around or contextlib.nullcontext():
        start = time.perf_counter()
        advance(skip + measure)
        seconds = time.perf_counter() - start
    steps = (sum(count.values()) - before) / len(count)  # one token per request per step
    while eng.has_unfinished():
        eng.step()
    return seconds, steps


def gpu_busy_per_step(torch, eng, requests: list[Request], skip: int, measure: int) -> float | None:
    """Seconds of GPU work per step, or None if the profiler reports no GPU events."""
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    profile = torch.profiler.profile(activities=activities)
    _, steps = window(eng, requests, skip, measure, around=profile)
    spans = [(e.time_range.start, e.time_range.end) for e in profile.events()
             if e.device_type == torch.autograd.DeviceType.CUDA]
    return busy_time(spans) / 1e6 / steps if spans else None  # the profiler counts in microseconds


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 1024, 2048, 4096])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    parser.add_argument("--skip", type=int, default=4, help="tokens per request before timing starts")
    parser.add_argument("--measure", type=int, default=16, help="steps timed")
    parser.add_argument("--windows", type=int, default=3, help="timed stretches per shape; the median counts")
    engine.add_args(parser)


def run(args: argparse.Namespace) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("the roofline needs a CUDA GPU")
    ceilings = measure_ceilings(torch)  # before the model is loaded
    logger.info("ceilings: %.0f GFLOP/s, %.0f GB/s", ceilings["peak_gflops"], ceilings["bandwidth_gb_s"])
    gpu_before = metrics.gpu_state()
    eng = engine.from_args(args)
    points, shapes = [], []
    for batch in args.batch_sizes:
        for length in args.lengths:
            requests = datasets.random_dataset(batch, length, args.skip + args.measure + 2, 0.0,
                                               args.seed, eng.vocab_size)
            shapes += requests
            window(eng, requests, args.skip, args.measure)  # warms up kernels and memory
            times = [window(eng, requests, args.skip, args.measure) for _ in range(args.windows)]
            step = statistics.median(seconds / steps for seconds, steps in times)
            busy = gpu_busy_per_step(torch, eng, requests, args.skip, args.measure)
            context = length + args.skip + args.measure // 2  # in the middle of the stretch
            flops, read = step_cost(eng.model_config, batch, context, eng.kv_cache)
            limit, floor = bound(flops, read, ceilings["peak_gflops"] * 1e9, ceilings["bandwidth_gb_s"] * 1e9)
            points.append({"batch": batch, "length": length, "gflop": flops / 1e9, "gb": read / 1e9,
                           "intensity": flops / read, "limit": limit, "floor_ms": floor * 1000,
                           "step_ms": step * 1000, "busy_ms": None if busy is None else busy * 1000,
                           "of_ceiling_percent": 100 * floor / step,
                           "achieved_gflops": flops / step / 1e9})
            logger.info("%s roofline batch %d length %d: step %.1f ms, %s floor %.1f ms", args.label,
                        batch, length, step * 1000, limit, floor * 1000)
    return {
        "mode": "roofline",
        "workload": datasets.workload_hash(shapes),
        "summary": {**ceilings, "points": points},
        "engine": eng.stats(),
        "gpu": {"before": gpu_before, "after": metrics.gpu_state()},
    }
