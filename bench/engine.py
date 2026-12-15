"""The engine as the benchmark sees it. This file is what changes from stage to stage."""

from __future__ import annotations

import argparse
import time
from typing import Protocol

from bench.types import Request, TokenEvent


class Engine(Protocol):
    vocab_size: int
    model_config: object  # the model's dimensions
    kv_cache: bool  # whether a step reuses earlier tokens' keys and values

    def add_request(self, request: Request) -> None: ...

    def step(self) -> list[TokenEvent]: ...

    def abort(self, req_id: int) -> None: ...

    def has_unfinished(self) -> bool: ...

    def reset(self, keep_cache: bool = False) -> None:
        """Between runs: clear statistics, and any cache of earlier prompts unless keep_cache."""

    def stats(self) -> dict: ...


def add_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("engine")
    group.add_argument("--backend", choices=("tram", "http", "hf"), default="tram",
                       help="token-tram called directly, an OpenAI-compatible server at --url, or Hugging Face "
                            "in static batches of --max-batch")
    group.add_argument("--url", default="http://127.0.0.1:8000", help="the server, with --backend http")
    group.add_argument("--model", default="weights/Qwen3-0.6B")
    group.add_argument("--device", default=None, help="cuda if available, else cpu")
    group.add_argument("--max-batch", type=int, default=256, help="most requests running together")
    group.add_argument("--kv-gib", type=float, default=8.0, help="GPU memory for the KV cache")
    group.add_argument("--page-size", type=int, default=16, help="tokens per KV cache page")
    group.add_argument("--no-overlap", action="store_true", help="read each step's tokens before launching the next")
    group.add_argument("--no-prefix-cache", action="store_true", help="do not reuse the pages of earlier prompts")
    group.add_argument("--no-graphs", action="store_true", help="launch every kernel of every step")
    group.add_argument("--max-seq-len", type=int, default=16384, help="longest prompt plus output accepted")
    group.add_argument("--prefill-budget", type=int, default=512, help="prompt tokens prefilled per step")
    group.add_argument("--schedule", choices=("prefill-first", "alternate", "mixed"), default="mixed",
                       help="mixed: decode tokens and prompt pieces in one step; prefill-first, alternate: "
                            "separate steps")


class TokenTram:
    def __init__(self, args: argparse.Namespace):
        # imported here so that `python -m bench --help` and `report` need no torch
        import torch

        from impl.engine import engine_for_memory
        from impl.loader import load_model

        self.torch = torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = device.startswith("cuda")
        start = time.perf_counter()
        model = load_model(args.model, device=device)
        loaded = time.perf_counter()
        self.core = engine_for_memory(model, device, max_batch=args.max_batch, kv_gib=args.kv_gib,
                                      page_size=args.page_size, max_seq_len=args.max_seq_len,
                                      prefill_budget=args.prefill_budget, schedule=args.schedule,
                                      prefix_cache=not args.no_prefix_cache, overlap=not args.no_overlap,
                                      graphs=not args.no_graphs)
        self.load_s = loaded - start
        self.init_s = time.perf_counter() - loaded
        self.vocab_size = model.config.vocab_size
        self.model_config, self.kv_cache = model.config, True  # for the roofline's counts
        self._uids: dict[str, int] = {}
        self._next = 0

    def add_request(self, request: Request) -> None:
        from impl.engine import Request as CoreRequest

        uid = f"bench-{self._next}"  # new every time: a request id is reused across runs
        self._next += 1
        self._uids[uid] = request.req_id
        self.core.add_request(CoreRequest(uid, request.prompt_ids, request.max_tokens, ignore_eos=True))

    def step(self) -> list[TokenEvent]:
        out = []
        for ev in self.core.step():
            if ev.kind == "token":
                out.append(TokenEvent(self._uids[ev.uid], ev.token))
            else:
                out.append(TokenEvent(self._uids[ev.uid], finished=ev.reason, error=ev.error))
        return out

    def abort(self, req_id: int) -> None:
        for uid, known in reversed(self._uids.items()):  # the newest use of this request id
            if known == req_id:
                self.core.abort(uid)
                return

    def has_unfinished(self) -> bool:
        return self.core.has_unfinished()

    def reset(self, keep_cache: bool = False) -> None:
        assert not self.has_unfinished(), "reset only between runs"
        self._uids.clear()
        self.core.reset_stats()
        if not keep_cache:
            self.core.flush_prefix_cache()
        if self.cuda:
            self.torch.cuda.reset_peak_memory_stats()

    def stats(self) -> dict:
        return {"peak_memory_bytes": self.torch.cuda.max_memory_allocated() if self.cuda else None,
                **self.core.stats()}


def from_args(args: argparse.Namespace) -> Engine:
    if args.backend == "tram":
        return TokenTram(args)
    if args.backend == "hf":
        from bench.hf import HFEngine

        return HFEngine(args)
    from bench.http import HTTPEngine

    return HTTPEngine(args)
