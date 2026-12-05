"""The engine as the benchmark sees it. This file is what changes when the engine's interface does."""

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
        """Between runs: clear statistics, and the prefix cache unless keep_cache. Only valid with
        nothing unfinished."""

    def stats(self) -> dict: ...


def add_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("engine")
    group.add_argument("--model", default="weights/Qwen3-0.6B")
    group.add_argument("--device", default=None, help="cuda if available, else cpu")
    group.add_argument("--max-batch", type=int, default=16, help="most requests running at once")
    group.add_argument("--kv-budget-gib", type=float, default=1.0, help="memory for the KV cache")
    group.add_argument("--prefill-token-budget", type=int, default=1024, help="prompt tokens per prefill step")
    group.add_argument("--page-size", type=int, default=16, help="token positions per KV page")
    group.add_argument("--prefix-cache", action="store_true", help="reuse cached prompt prefixes")
    group.add_argument("--schedule", choices=["prefill-first", "alternate"], default="prefill-first",
                       help="what goes next when prompts and running requests both have work")
    group.add_argument("--contiguous-kv", action="store_true", help="one buffer per request instead of pages")
    group.add_argument("--reserve-admission", action="store_true", help="reserve the worst case at admission")
    group.add_argument("--no-overlap", action="store_true", help="read each step before launching the next")


class TokenTram:
    def __init__(self, args: argparse.Namespace):
        # imported here so that `python -m bench --help` and `report` need no torch
        import torch

        from impl.config import ModelConfig
        from impl.engine import Engine as Core
        from impl.engine import kv_bytes_per_token
        from impl.loader import load_model

        self.torch = torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = device.startswith("cuda")
        start = time.perf_counter()
        model = load_model(args.model, device=device)
        loaded = time.perf_counter()
        cfg = ModelConfig.from_pretrained(args.model)
        self.core = Core(
            model, device, cfg.eos_token_ids,
            max_batch=args.max_batch,
            kv_budget_bytes=int(args.kv_budget_gib * 2**30),
            kv_bytes_per_token=kv_bytes_per_token(model),
            max_queue=10**9,  # the load generator decides what waits
            buffer_tokens=None,  # every token is read as soon as it is produced
            prefill_token_budget=args.prefill_token_budget,
            overlap=not args.no_overlap,
            max_seq_len=cfg.max_position_embeddings,
            paged_kv=not args.contiguous_kv,
            page_size=args.page_size,
            optimistic_admission=not (args.reserve_admission or args.contiguous_kv),
            prefix_cache=args.prefix_cache,
            schedule=args.schedule,
        )
        self.load_s = loaded - start
        self.init_s = time.perf_counter() - loaded  # mostly the KV pool allocation
        self.vocab_size = cfg.vocab_size
        self.model_config, self.kv_cache = cfg, True  # for the roofline's counts
        self._uids: dict[str, int] = {}
        self._next = 0

    def add_request(self, request: Request) -> None:
        from impl.pipeline.messages import Request as CoreRequest

        uid = f"bench-{self._next}"  # new every time: a request id is reused across runs
        self._next += 1
        self._uids[uid] = request.req_id
        self.core.add_request(CoreRequest(
            uid=uid, input_ids=request.prompt_ids, max_new_tokens=request.max_tokens,
            sampling={"temperature": 0.0, "top_k": 0, "top_p": 1.0, "seed": 0},
            ignore_eos=True, text_mode=False))

    def step(self) -> list[TokenEvent]:
        out = []
        for ev in self.core.step():
            if ev.kind == "token":
                out.append(TokenEvent(self._uids[ev.uid], ev.token))
            elif ev.kind == "finish":
                out.append(TokenEvent(self._uids[ev.uid], finished=ev.reason, error=ev.error))
            elif ev.kind == "rejected":
                out.append(TokenEvent(self._uids[ev.uid], finished="rejected", error="queue full"))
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
        if not keep_cache:
            self.core.clear_prefix()
        self.core.stats.reset()
        self._uids.clear()
        if self.cuda:
            self.torch.cuda.reset_peak_memory_stats()

    def stats(self) -> dict:
        """The engine's step statistics, peak memory, and pages still held once caches are emptied."""
        summary = self.core.stats.summary()
        summary["peak_memory_bytes"] = self.torch.cuda.max_memory_allocated() if self.cuda else None
        if self.core.pool is not None and not self.has_unfinished():
            self.core.clear_prefix()
            summary["leaked_pages"] = self.core.pool.used_pages
        return summary


def from_args(args: argparse.Namespace) -> TokenTram:
    return TokenTram(args)
