"""Stage 3 benchmark: HTTP serving with streaming, at several concurrency levels.

Run from the repo root, for example on the GPU VM. Run it once per API and compare:

    poetry run python -m bench.run_http --api token --stage 03
    poetry run python -m bench.run_http --api completions --stage 03

  --api token        POST /generate with token ids. No tokenizer in the path.
  --api completions  POST /v1/completions with text. The server tokenizes the prompt
                     and detokenizes each output token.

Same prompts, same seed, same concurrency levels, so the difference between the two
runs at concurrency 1 is the text-handling overhead (see README, "Text overhead").

The pipeline runs as separate processes (frontend, tokenizer, engine, detokenizer, see
impl/pipeline/). The engine process loads the model; this process runs the HTTP frontend
in a background thread on 127.0.0.1. Peak memory is read from the engine process.
Each (prompt length, concurrency) configuration gets unmeasured warmup requests (sent one
at a time), then measured requests with `concurrency` in flight.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import threading
import time
from dataclasses import asdict
from pathlib import Path

import torch
import uvicorn

from bench.client import Item, run_load
from bench.metrics import percentile, summarize
from bench.run import environment
from bench.workload import ascii_token_pool, make_requests
from impl.config import ModelConfig
from impl.pipeline.launch import Pipeline, setup_logging
from impl.server import MODEL_NAME, create_app
from impl.tokenizer import StreamDetokenizer, Tokenizer

GREEDY = {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "seed": 0}


def start_server(app, port: int) -> tuple[uvicorn.Server, threading.Thread]:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    return server, thread


def make_item(api: str, req, tokenizer: Tokenizer) -> Item:
    if api == "token":
        payload = {
            "input_ids": req.prompt_ids,
            "max_new_tokens": req.max_new_tokens,
            "ignore_eos": True,  # every request makes exactly max_new_tokens tokens
            **GREEDY,
        }
        return Item(len(req.prompt_ids), "/generate", payload)
    payload = {
        "model": MODEL_NAME,
        "prompt": tokenizer.decode(req.prompt_ids),  # decoded outside the timed request
        "max_tokens": req.max_new_tokens,
        "stream": True,
        "ignore_eos": True,  # extension field: every request makes max_tokens tokens
        "temperature": GREEDY["temperature"],
        "top_p": GREEDY["top_p"],
        "top_k": GREEDY["top_k"],
        "seed": GREEDY["seed"],
    }
    return Item(len(req.prompt_ids), "/v1/completions", payload)


def direct_token_ids(api: str, item: Item, tokenizer: Tokenizer, pipeline: Pipeline, output_len: int) -> list[int]:
    """Greedy output ids for this item, from direct generation in the engine (no server involved)."""
    # The completions server encodes the text itself; mirror that before generating.
    prompt_ids = item.payload["input_ids"] if api == "token" else tokenizer.encode(item.payload["prompt"])
    return pipeline.call("direct", prompt_ids, output_len)


def measure_tokenizer(tokenizer: Tokenizer, texts: dict[int, str], output_ids: list[int],
                      repeats: int = 20) -> dict:
    """Median cost of the text steps, measured in isolation (no server, no model)."""

    def median_ms(fn) -> float:
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            times.append(time.perf_counter() - start)
        return statistics.median(times) * 1000

    def stream_detokenize() -> None:
        detok = StreamDetokenizer(tokenizer)
        for token in output_ids:
            detok.push(token)
        detok.finish()

    stream_ms = median_ms(stream_detokenize)
    return {
        "repeats": repeats,
        "encode_ms_by_prompt_len": {
            str(prompt_len): median_ms(lambda text=text: tokenizer.encode(text))
            for prompt_len, text in texts.items()
        },
        "stream_detokenize_ms_per_request": stream_ms,
        "stream_detokenize_us_per_token": stream_ms * 1000 / len(output_ids),
        "full_decode_ms": median_ms(lambda: tokenizer.decode(output_ids)),
        "output_len": len(output_ids),
    }


def format_row(summary: dict) -> str:
    mem = summary["peak_memory_bytes"]
    mem_text = f"{mem / 2**30:.2f} GiB" if mem is not None else "n/a"
    return (
        f"prompt {summary['prompt_len']:>4} | conc {summary['concurrency']:>3} | "
        f"E2E p50 {summary['e2e_p50_s']:7.2f} s | p95 {summary['e2e_p95_s']:7.2f} s | "
        f"TTFT p50 {summary['ttft_p50_s'] * 1000:8.1f} ms | "
        f"{summary['request_per_s']:6.3f} req/s | {summary['output_tok_per_s']:7.1f} tok/s | "
        f"decode batch {summary['engine']['avg_decode_batch']:5.2f} (max {summary['engine']['max_decode_batch']}) | "
        f"prefill steps {summary['engine']['prefill_steps']:5d} | chunks {summary['engine']['chunked_pieces']} | "
        f"preempt {summary['engine']['preemptions']} | prefix hit {summary['engine']['prefix_hit_rate']:.0%} | "
        f"peak {mem_text}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--api", choices=["token", "completions"], default="completions")
    parser.add_argument("--stage", default="03", help="stage number used in the file name")
    parser.add_argument("--model", default="weights/Qwen3-0.6B")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prompt-lens", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--output-len", type=int, default=128, help="fixed output length per request")
    parser.add_argument("--output-min", type=int, default=None,
                        help="with --output-max: each request's output length is drawn from [min, max]")
    parser.add_argument("--output-max", type=int, default=None)
    parser.add_argument("--max-batch", type=int, default=16,
                        help="most requests decoded together in one step (continuous batching)")
    parser.add_argument("--kv-budget-gib", type=float, default=1.0,
                        help="KV cache memory the engine may reserve across running requests")
    parser.add_argument("--prefill-token-budget", type=int, default=1024,
                        help="prompt tokens one prefill step may process; longer prompts are chunked")
    parser.add_argument("--reserve-admission", action="store_true",
                        help="paged layout with worst-case reservations at admission (no preemption)")
    parser.add_argument("--contiguous-kv", action="store_true",
                        help="baseline: one contiguous buffer per request instead of pages")
    parser.add_argument("--page-size", type=int, default=16, help="token positions per KV page")
    parser.add_argument("--prefix-cache", action="store_true",
                        help="keep full pages in a prefix tree and reuse them (paged, optimistic admission)")
    parser.add_argument("--shared-prefix-len", type=int, default=0,
                        help="tokens every prompt starts with in common (a system prompt); must be below each prompt length")
    parser.add_argument("--no-overlap", action="store_true",
                        help="read each decode step's tokens before launching the next (the baseline)")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--requests", type=int, default=64, help="measured requests per configuration")
    parser.add_argument("--warmup", type=int, default=2, help="unmeasured requests per configuration")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-queue", type=int, default=256,
                        help="requests that may wait for the engine; more get 503")
    parser.add_argument("--buffer-tokens", type=int, default=64,
                        help="unread tokens a request may hold before generation waits for its reader")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    setup_logging()
    if (args.output_min is None) != (args.output_max is None):
        parser.error("--output-min and --output-max must be given together")
    if args.output_min is not None and args.output_min > args.output_max:
        parser.error("--output-min must not exceed --output-max")

    if args.prefix_cache and (args.contiguous_kv or args.reserve_admission):
        parser.error("--prefix-cache needs the paged layout with optimistic admission")
    if args.shared_prefix_len >= min(args.prompt_lens):
        parser.error("--shared-prefix-len must be below every prompt length")

    cuda = args.device == "cuda"
    cfg = ModelConfig.from_pretrained(args.model)
    tokenizer = Tokenizer(args.model)  # for the workload and the text measurements, in this process

    # Same ids for both APIs: single-token ASCII pieces, so the text round-trips.
    pool = ascii_token_pool(tokenizer, cfg.vocab_size)
    output_range = (args.output_min, args.output_max) if args.output_min is not None else None
    output_label = f"{args.output_min}-{args.output_max}" if output_range else args.output_len
    workloads = {
        prompt_len: make_requests(
            vocab_size=cfg.vocab_size, prompt_len=prompt_len, output_len=args.output_len,
            count=args.warmup + args.requests, seed=args.seed, pool=pool, output_range=output_range,
            shared_prefix_len=args.shared_prefix_len,
        )
        for prompt_len in args.prompt_lens
    }

    # The engine, tokenizer and detokenizer run as separate processes; the frontend (HTTP) runs here.
    pipeline = Pipeline(args.model, args.device, cfg.eos_token_ids, args.max_queue,
                        args.buffer_tokens, stall_timeout_s=30.0, max_batch=args.max_batch,
                        kv_budget_bytes=int(args.kv_budget_gib * 2**30),
                        prefill_token_budget=args.prefill_token_budget, overlap=not args.no_overlap,
                        paged_kv=not args.contiguous_kv, page_size=args.page_size,
                        optimistic_admission=not args.reserve_admission, prefix_cache=args.prefix_cache)
    load_s = pipeline.start()
    server, thread = start_server(create_app(pipeline.addrs), args.port)
    base_url = f"http://127.0.0.1:{args.port}"
    try:
        # Cold start: the first HTTP request after loading, reported separately.
        first_item = make_item(args.api, workloads[args.prompt_lens[0]][0], tokenizer)
        (cold,), _ = asyncio.run(run_load(base_url, [first_item], 1))
        cold_start = {
            "model_load_s": load_s,
            "first_request_ttft_s": cold.timing.ttft,
            "first_request_e2e_s": cold.timing.e2e,
            "prompt_len": args.prompt_lens[0],
        }
        print(f"cold start: load {load_s:.2f} s | first request TTFT {cold.timing.ttft * 1000:.1f} ms "
              f"| E2E {cold.timing.e2e:.2f} s")

        # Correctness: the served output must equal direct generation for the same prompt.
        first_req = workloads[args.prompt_lens[0]][0]
        direct_ids = direct_token_ids(args.api, first_item, tokenizer, pipeline, first_req.max_new_tokens)
        expected = direct_ids if args.api == "token" else tokenizer.decode(direct_ids)
        served_matches_direct = cold.output == expected
        print(f"served output matches direct generate(): {served_matches_direct}")

        tokenizer_overhead = None
        if args.api == "completions":
            texts = {pl: tokenizer.decode(reqs[0].prompt_ids) for pl, reqs in workloads.items()}
            tokenizer_overhead = measure_tokenizer(tokenizer, texts, direct_ids)
            print(f"tokenizer: encode {tokenizer_overhead['encode_ms_by_prompt_len']} ms | "
                  f"stream detokenize {tokenizer_overhead['stream_detokenize_ms_per_request']:.2f} ms per request")

        configs = []
        for prompt_len in args.prompt_lens:
            if cuda:
                pipeline.call("empty_cache")
            items = [make_item(args.api, req, tokenizer) for req in workloads[prompt_len]]
            for concurrency in args.concurrency:
                pipeline.call("clear_prefix")  # every configuration starts with an empty prefix cache
                asyncio.run(run_load(base_url, items[: args.warmup], 1))  # warmup, not measured
                if cuda:
                    pipeline.call("reset_peak")
                pipeline.call("reset_stats")  # step statistics cover the measured requests only
                replies, wall = asyncio.run(run_load(base_url, items[args.warmup :], concurrency))
                engine_stats = pipeline.call("stats")
                timings = [r.timing for r in replies]
                summary = summarize(timings, wall)
                summary["prompt_len"] = prompt_len
                summary["output_len"] = output_label
                summary["concurrency"] = concurrency
                summary["warmup_requests"] = args.warmup
                summary["peak_memory_bytes"] = pipeline.call("peak") if cuda else None  # engine process
                # Completions only: the server's own prompt count vs the workload's. Non-zero
                # means the text round trip changed the input, so the two APIs got different prompts.
                summary["prompt_token_mismatches"] = (
                    sum(r.prompt_tokens != prompt_len for r in replies) if args.api == "completions" else None
                )
                # Server-side queue wait: time from enqueue to the engine starting the request.
                waits = [r.queue_wait_ms for r in replies]
                summary["queue_wait_p50_ms"] = percentile(waits, 50)
                summary["queue_wait_p95_ms"] = percentile(waits, 95)
                # Engine step statistics: what each step was, and the batch sizes it reached.
                summary["engine"] = engine_stats["summary"]
                configs.append({"summary": summary, "engine_steps": engine_stats["steps"], "requests": [
                    {**asdict(r.timing), "request_id": r.request_id, "queue_wait_ms": r.queue_wait_ms}
                    for r in replies
                ]})
                print(format_row(summary))
    finally:
        server.should_exit = True
        thread.join()
        pipeline.stop()

    protocol = {
        "api": args.api,
        "greedy": True,
        "eos_disabled": True,  # every request generates exactly its output length (ignore_eos)
        "output_len": output_label,  # a fixed number, or "min-max" when each request's length is drawn
        "kv_cache": True,
        "step_tracing": "per configuration: step counts and batch sizes in summary.engine; every step in engine_steps",
        "max_batch": args.max_batch,
        "kv_budget_gib": args.kv_budget_gib,
        "prefill_token_budget": args.prefill_token_budget,
        "overlap_schedule": not args.no_overlap,
        "kv_layout": "contiguous" if args.contiguous_kv else f"paged (page size {args.page_size})",
        "admission": "reserve" if (args.contiguous_kv or args.reserve_admission) else "optimistic",
        "prefix_cache": args.prefix_cache,
        "shared_prefix_len": args.shared_prefix_len,
        "dtype": "bfloat16 (impl.loader default)",
        "transport": "HTTP/1.1 on 127.0.0.1 (uvicorn + FastAPI); "
                     + ("NDJSON token stream" if args.api == "token" else "SSE, OpenAI completions shape"),
        "processes": "frontend (HTTP), tokenizer, engine (FIFO, one request at a time), detokenizer; ZMQ PUSH/PULL over ipc",
        "engine": "continuous batching: each step is a prefill step (FIFO admission in token positions, token budget, chunked long prompts, packed) or a decode step over all decoding requests, never both; prefill goes first; steps overlap with the host reading the previous step (see overlap_schedule)",
        "max_queue": args.max_queue,
        "buffer_tokens": args.buffer_tokens,
        "workload": "seeded random single-token ASCII ids; completions send them decoded to text",
        "tokenizer": "model's own tokenizer, add_special_tokens=False" if args.api == "completions" else "not used",
        "detokenization": "incremental: decode all ids each token, send the new suffix" if args.api == "completions" else "not used",
        "concurrency_levels": args.concurrency,
        "prompt_lens": args.prompt_lens,
        "cold_start_requests": 1,
        "warmup_requests_per_config": args.warmup,
        "measured_requests_per_config": args.requests,
        "total_requests_run": 1 + len(args.prompt_lens) * len(args.concurrency) * (args.warmup + args.requests),
    }
    result = {
        "environment": environment(args.device, args.model),
        "protocol": protocol,
        "args": vars(args),
        "cold_start": cold_start,
        "served_matches_direct": served_matches_direct,
        "tokenizer_overhead": tokenizer_overhead,
        "configs": configs,
    }
    run_dir = args.out / f"stage-{args.stage}-{args.api}-{result['environment']['git_commit']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "result.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
