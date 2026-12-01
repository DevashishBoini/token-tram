"""Stage benchmark: one request at a time through the engine. Writes results as JSON.

Run from the repo root, for example on the GPU VM:

    poetry run python -m bench.run --stage 01 --prompt-lens 128 512 --output-len 128

Stage 4 (KV cache) sweeps output lengths too, and --no-kv-cache gives the stage 1 baseline:

    poetry run python -m bench.run --stage 04 --prompt-lens 128 512 --output-len 64 256 1024
    poetry run python -m bench.run --stage 04-nocache --no-kv-cache --prompt-lens 128 512 --output-len 64 256 1024

Each (output length, prompt length) config gets unmeasured warmup requests, then measured requests.
Peak memory includes the model weights, since they are allocated before the
peak counter is reset.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from bench.metrics import RequestTiming, summarize
from bench.workload import Request, make_requests
from impl.config import ModelConfig
from impl.generate import generate
from impl.loader import load_model


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_one(
    model: torch.nn.Module,
    req: Request,
    device: str,
    sampling: dict,
    use_cache: bool = True,
) -> RequestTiming:
    timing = RequestTiming(prompt_len=len(req.prompt_ids), start=time.perf_counter())
    ids = torch.tensor([req.prompt_ids], device=device)
    # eos_token_ids=() so every request produces exactly max_new_tokens tokens.
    generate(
        model,
        ids,
        req.max_new_tokens,
        eos_token_ids=(),
        on_token=lambda _tok: timing.token_times.append(time.perf_counter()),
        use_cache=use_cache,
        **sampling,
    )
    timing.finish()
    return timing


def environment(device: str, model_path: str) -> dict:
    env = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": device,
        "model_path": model_path,
    }
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        env["gpu_name"] = props.name
        env["gpu_total_memory_bytes"] = props.total_memory  # card capacity, to read peak_memory_bytes against
    return env


def format_row(summary: dict) -> str:
    mem = summary["peak_memory_bytes"]
    mem_text = f"{mem / 2**30:.2f} GiB" if mem is not None else "n/a"
    return (
        f"prompt {summary['prompt_len']:>4} | "
        f"output {summary['output_len']:>4} | "
        f"TTFT p50 {summary['ttft_p50_s'] * 1000:8.1f} ms | "
        f"ITL mean {summary.get('itl_mean_s', 0) * 1000:7.2f} ms | "
        f"E2E p50 {summary['e2e_p50_s']:7.2f} s | "
        f"{summary['output_tok_per_s']:7.1f} tok/s | peak {mem_text}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", default="01", help="stage number used in the file name")
    parser.add_argument("--model", default="weights/Qwen3-0.6B")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prompt-lens", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--output-len", type=int, nargs="+", default=[128],
                        help="generated tokens per request; one or more values")
    parser.add_argument("--no-kv-cache", action="store_true",
                        help="rerun the whole sequence each step (stage 1 behaviour)")
    parser.add_argument("--requests", type=int, default=10, help="measured requests per prompt length")
    parser.add_argument("--warmup", type=int, default=2, help="unmeasured requests per prompt length")
    parser.add_argument("--seed", type=int, default=0, help="workload seed and sampling seed")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=0, help="0 = disabled")
    parser.add_argument("--top-p", type=float, default=1.0, help="1.0 = disabled")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    sampling = {
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "seed": args.seed,
    }

    cuda = args.device == "cuda"
    cfg = ModelConfig.from_pretrained(args.model)
    load_start = time.perf_counter()
    model = load_model(args.model, device=args.device)
    load_s = time.perf_counter() - load_start
    cold_start = None  # recorded once, from the first request after loading

    use_cache = not args.no_kv_cache
    print(f"KV cache {'on' if use_cache else 'off'} | output lengths {args.output_len} | "
          f"prompt lengths {args.prompt_lens} | {args.requests} measured, {args.warmup} warmup per config")
    configs = []
    for output_len in args.output_len:
        for prompt_len in args.prompt_lens:
            if cuda:
                torch.cuda.empty_cache()  # release the previous configuration's cached blocks
            reqs = make_requests(
                vocab_size=cfg.vocab_size,
                prompt_len=prompt_len,
                output_len=output_len,
                count=args.warmup + args.requests,
                seed=args.seed,
            )
            if cold_start is None:
                # First request after loading: includes first-call costs (kernel setup,
                # allocator growth). It is reported separately and is not a measured request.
                first = run_one(model, reqs[0], args.device, sampling, use_cache)
                cold_start = {
                    "model_load_s": load_s,
                    "first_request_ttft_s": first.ttft,
                    "first_request_e2e_s": first.e2e,
                    "prompt_len": prompt_len,
                }
                print(
                    f"cold start: load {load_s:.2f} s | first request TTFT "
                    f"{first.ttft * 1000:.1f} ms | E2E {first.e2e:.2f} s"
                )
            for req in reqs[: args.warmup]:
                run_one(model, req, args.device, sampling, use_cache)  # warms up kernels; not measured

            if cuda:
                torch.cuda.reset_peak_memory_stats()
            wall_start = time.perf_counter()
            timings = [run_one(model, req, args.device, sampling, use_cache) for req in reqs[args.warmup :]]
            wall = time.perf_counter() - wall_start

            summary = summarize(timings, wall)
            summary["prompt_len"] = prompt_len
            summary["output_len"] = output_len
            summary["warmup_requests"] = args.warmup  # unmeasured, run before this configuration's timed requests
            summary["peak_memory_bytes"] = torch.cuda.max_memory_allocated() if cuda else None
            configs.append({"summary": summary, "requests": [asdict(t) for t in timings]})
            print(format_row(summary))

    # Fixed settings and derived counts, so a result file says exactly what was run.
    protocol = {
        "concurrency": 1,  # requests run one at a time
        "greedy": args.temperature == 0.0,
        "sampling": sampling,  # temperature, top_k, top_p, seed; temperature 0 means greedy
        "eos_disabled": True,  # every request generates exactly output_len tokens
        "kv_cache": use_cache,
        "dtype": str(next(model.parameters()).dtype),
        "workload": "random token ids, seeded",
        "cold_start_requests": 1,
        "warmup_requests_per_config": args.warmup,
        "measured_requests_per_config": args.requests,
        "prompt_lens": args.prompt_lens,
        "output_lens": args.output_len,
        "total_requests_run": 1 + len(args.prompt_lens) * len(args.output_len)
        * (args.warmup + args.requests),
    }
    result = {
        "environment": environment(args.device, args.model),
        "protocol": protocol,
        "args": vars(args),
        "cold_start": cold_start,
        "configs": configs,
    }
    # One folder per run: the JSON and the plots generated from it sit together.
    run_dir = args.out / f"stage-{args.stage}-{result['environment']['git_commit']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "result.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
