"""Scheduler for continuous batching. Every engine step is either a prefill step or a decode step.

Admission: a request is taken from the FIFO queue when two limits allow it:
  max_batch          the most requests running at once (request slots)
  kv_budget_tokens   the KV capacity, in token positions, that may be reserved at once

Admission reserves prompt + max_new_tokens positions (the most the request can use). When a
request finishes, its reservation is returned and the next waiting request is admitted.
Admission is strictly FIFO: a large request at the head of the queue waits for room rather
than being skipped, so nothing starves.

Prefill: next_prefill() plans one prefill step under a token budget. Prompts already partly
prefilled go first (they hold their reservation), then new requests are admitted in order. A
prompt longer than the remaining budget is split: the step takes a chunk, and the rest is
prefilled in later steps. A request joins the decode set once its whole prompt is in the cache.

Ordering: running requests keep admission order (`Job.seq`), and each decode step lists them in
that order. Uids are random, so admission order is the stable choice.

Stage 6 (paged KV) replaces the fixed reservation with pages allocated as tokens arrive.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Optional

import torch

from impl.kv_cache import KVCache
from impl.pipeline.messages import Request


@dataclass(eq=False)  # identity comparison: two jobs are never equal, even with the same fields
class Job:
    request: Request
    enqueued_at: float
    credits: int
    cancel_event: threading.Event
    generator: torch.Generator | None = None  # the request's own sampling RNG, seeded
    cache: KVCache | None = None  # set when the first prefill chunk runs
    reserved: int = 0  # token positions reserved for this request while it runs
    seq: int = 0  # admission order
    prefilled: int = 0  # prompt tokens already in the cache (or launched into it)
    count: int = 0  # tokens generated and read by the engine so far
    inflight: int = 0  # steps that include this request, launched but not read (0, 1 or 2)
    last: Optional[int] = None  # the most recent token read: the input to the next launch
    error: str = ""
    blocked_since: Optional[float] = None  # when credits last ran out (stall timer)

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    @property
    def prompt_len(self) -> int:
        return len(self.request.input_ids)

    @property
    def decoding(self) -> bool:
        """True once the whole prompt is in the cache: the request takes part in decode steps."""
        return self.prefilled >= self.prompt_len


class Scheduler:
    def __init__(self, max_batch: int, kv_budget_tokens: int, max_queue: int, page_size: int = 1):
        self.max_batch = max_batch
        self.kv_budget_tokens = kv_budget_tokens
        self.max_queue = max_queue
        self.page_size = page_size  # reservations are whole pages
        self.waiting: deque[Job] = deque()  # FIFO: arrival order
        self.running: list[Job] = []  # admitted (prefilling or decoding), in admission order
        self.reserved_tokens = 0
        self._admitted = 0

    def tokens_needed(self, job: Job) -> int:
        """Token positions the request can use at most: its prompt plus every token it may generate."""
        req = job.request
        tokens = len(req.input_ids) + req.max_new_tokens
        return -(-tokens // self.page_size) * self.page_size  # round up to whole pages

    def submit(self, job: Job) -> str:
        """Queue a request. Returns "queued", "full" (queue at max_queue) or "too_large" (never fits)."""
        if self.tokens_needed(job) > self.kv_budget_tokens:
            return "too_large"
        if len(self.waiting) >= self.max_queue:
            return "full"
        self.waiting.append(job)
        return "queued"

    def admit_next(self) -> Optional[Job]:
        """Move the head of the queue to running if it fits. Returns the admitted job, or None."""
        if not self.waiting or len(self.running) >= self.max_batch:
            return None
        head = self.waiting[0]
        need = self.tokens_needed(head)
        if self.reserved_tokens + need > self.kv_budget_tokens:
            return None  # wait for a running request to finish; do not skip ahead
        self.waiting.popleft()
        head.reserved = need
        head.seq = self._admitted
        self._admitted += 1
        self.reserved_tokens += need
        self.running.append(head)
        return head

    def next_prefill(self, token_budget: int) -> list[tuple[Job, int]]:
        """Plan one prefill step: (job, tokens) pairs whose total is at most token_budget.

        Unfinished prompts come first, in admission order. Then waiting requests are admitted
        while budget remains. A request that gets only part of its prompt this step is
        continued by a later step.
        """
        plan: list[tuple[Job, int]] = []
        left = token_budget
        for job in self.running:
            remaining = job.prompt_len - job.prefilled
            if remaining > 0 and left > 0:
                take = min(remaining, left)
                plan.append((job, take))
                left -= take
        while left > 0:
            job = self.admit_next()
            if job is None:
                break
            take = min(job.prompt_len, left)
            plan.append((job, take))
            left -= take
        return plan

    def release(self, job: Job) -> None:
        """A running request has finished (or been stopped): return its reservation."""
        self.running.remove(job)
        self.reserved_tokens -= job.reserved
        job.reserved = 0
        if job.cache is not None and hasattr(job.cache, "free"):
            job.cache.free()  # paged: return the pages to the pool
        job.cache = None

    def remove_waiting(self, job: Job) -> None:
        self.waiting.remove(job)
