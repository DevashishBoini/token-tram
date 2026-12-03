"""Run the server: python -m impl.serve --model weights/Qwen3-0.6B

Starts the engine, tokenizer and detokenizer processes and serves HTTP from this one.
"""

from __future__ import annotations

import argparse

import uvicorn

from impl.config import ModelConfig
from impl.engine import SCHEDULES
from impl.pipeline.launch import Pipeline, setup_logging
from impl.server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", default="weights/Qwen3-0.6B")
    parser.add_argument("--device", default=None, help="cuda if available, else cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--max-queue", type=int, default=1024, help="requests that may wait; more get 503")
    parser.add_argument("--kv-budget-gib", type=float, default=1.0)
    parser.add_argument("--prefill-token-budget", type=int, default=1024)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--prefix-cache", action="store_true")
    parser.add_argument("--schedule", choices=SCHEDULES, default="prefill-first")
    parser.add_argument("--buffer-tokens", type=int, default=64, help="unread tokens before a request waits")
    parser.add_argument("--stall-timeout", type=float, default=30.0)
    args = parser.parse_args()

    setup_logging()
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig.from_pretrained(args.model)
    pipeline = Pipeline(args.model, device, cfg.eos_token_ids, args.max_queue, args.buffer_tokens,
                        args.stall_timeout, args.max_batch, int(args.kv_budget_gib * 2**30),
                        prefill_token_budget=args.prefill_token_budget, page_size=args.page_size,
                        prefix_cache=args.prefix_cache, schedule=args.schedule)
    pipeline.start()
    try:
        uvicorn.run(create_app(pipeline.addrs, alive=pipeline.alive, model_name=args.model),
                    host=args.host, port=args.port, log_level="warning")
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
