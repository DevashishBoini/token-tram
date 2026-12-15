"""Hugging Face transformers as a baseline, behind the benchmark's engine interface: a batch is formed
from the waiting requests, padded on the left, and decoded until its longest reply is done. Nobody joins
a running batch. --max-batch 1 answers one request at a time.

The loop is the one generate() runs, written out so that each token can be timed.
"""

from __future__ import annotations

import argparse
import time
from collections import deque

from bench.types import Request, TokenEvent


class HFEngine:
    kv_cache = True
    model_config = None  # the roofline load counts token-tram's own work

    def __init__(self, args: argparse.Namespace):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.batch_size = args.max_batch
        self.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        start = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(self.device).eval()
        self.load_s, self.init_s = time.perf_counter() - start, 0.0
        self.vocab_size = self.model.config.vocab_size
        self._waiting: deque[Request] = deque()
        self._batch: list[Request] = []

    def add_request(self, request: Request) -> None:
        self._waiting.append(request)

    def _start(self) -> dict:
        torch = self.torch
        self._batch = [self._waiting.popleft() for _ in range(min(self.batch_size, len(self._waiting)))]
        self._done = [0] * len(self._batch)
        width = max(len(r.prompt_ids) for r in self._batch)
        ids = torch.tensor([[0] * (width - len(r.prompt_ids)) + r.prompt_ids for r in self._batch], device=self.device)
        self._mask = torch.tensor([[0] * (width - len(r.prompt_ids)) + [1] * len(r.prompt_ids) for r in self._batch],
                                  device=self.device)
        self._past = None
        return {"input_ids": ids, "position_ids": (self._mask.cumsum(1) - 1).clamp(min=0)}

    def step(self) -> list[TokenEvent]:
        torch = self.torch
        with torch.inference_mode():
            if not self._batch:
                if not self._waiting:
                    return []
                inputs = self._start()
            else:
                self._mask = torch.nn.functional.pad(self._mask, (0, 1), value=1)
                inputs = {"input_ids": self._next[:, None], "position_ids": self._mask.sum(1, keepdim=True) - 1}
            out = self.model(attention_mask=self._mask, past_key_values=self._past, use_cache=True,
                             logits_to_keep=1, **inputs)
            self._past = out.past_key_values
            self._next = out.logits[:, -1].argmax(dim=-1)
        events = []
        for row, (request, token) in enumerate(zip(self._batch, self._next.tolist())):
            if self._done[row] >= request.max_tokens:
                continue  # its reply is over; it stays in the batch until the longest one is
            self._done[row] += 1
            events.append(TokenEvent(request.req_id, token))
            if self._done[row] == request.max_tokens:
                events.append(TokenEvent(request.req_id, finished="length"))
        if all(done >= r.max_tokens for done, r in zip(self._done, self._batch)):
            self._batch, self._past = [], None
        return events

    def abort(self, req_id: int) -> None:
        self._waiting = deque(r for r in self._waiting if r.req_id != req_id)

    def has_unfinished(self) -> bool:
        return bool(self._waiting or self._batch)

    def reset(self, keep_cache: bool = False) -> None:
        assert not self.has_unfinished(), "reset only between runs"

    def stats(self) -> dict:
        return {"peak_memory_bytes": self.torch.cuda.max_memory_allocated() if self.device.startswith("cuda") else None}
