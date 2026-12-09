"""Cold start: a fresh process each time, from launch to the first and second request's first token."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from bench import datasets, engine, metrics
from bench.driver import drive

MARK = "COLDSTART "


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=16)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    engine.add_args(parser)


def _child(args: argparse.Namespace) -> None:
    eng = engine.from_args(args)
    ready = time.time()
    first, second = datasets.random_dataset(2, args.input_len, args.output_len, 0.0, args.seed, eng.vocab_size)
    times = {}
    for name, request in (("first", first), ("second", second)):
        records, _ = drive(eng, [request], name, show_progress=False)
        metrics.verify(records)
        times[f"{name}_request_ttft"] = records[0].ttft
    print(MARK + json.dumps({"ready_at": ready, "weights_load": eng.load_s, "engine_init": eng.init_s, **times}),
          flush=True)


def run(args: argparse.Namespace) -> dict | None:
    if args.child:
        _child(args)
        return None
    samples: dict[str, list[float]] = {}
    for i in range(args.iterations):
        launched = time.time()
        command = [sys.executable, "-m", "bench", *sys.argv[1:], "--child"]
        done = subprocess.run(command, capture_output=True, text=True)
        line = next((l for l in done.stdout.splitlines() if l.startswith(MARK)), None)
        if done.returncode != 0 or line is None:
            raise metrics.InvalidRun(f"cold start process failed:\n{done.stderr[-2000:]}")
        result = json.loads(line[len(MARK):])
        result["process_start_to_ready"] = result.pop("ready_at") - launched
        for name, value in result.items():
            samples.setdefault(name, []).append(value)
        print(f"cold start {i + 1}/{args.iterations}: ready after {result['process_start_to_ready']:.1f} s",
              file=sys.stderr)
    key = f"{args.input_len}-{args.output_len}-{args.seed}"
    return {
        "mode": "coldstart",
        "workload": key,
        "summary": {f"{name}_ms": metrics.distribution_ms(values) for name, values in samples.items()},
    }
