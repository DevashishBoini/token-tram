"""Scheduler for continuous batching. Every engine step is either a prefill step or a decode step.

Admission: a request is taken from the FIFO queue when two limits allow it:
  max_batch          the most requests running at once (request slots)
  kv capacity        in token positions: the reservation (contiguous layout), or free pages (paged)

Reserve admission (contiguous layout): a request reserves prompt + max_new_tokens positions when
it is admitted, and the reservation is returned when it finishes. Nothing can run out of memory
later, but a request that stops early still holds the rest of its reservation.

Optimistic admission (paged layout): a request is admitted when the pages for its prompt are free.
Pages are then taken as the sequence grows. If the pool runs out, the engine preempts the most
recently admitted request: its pages are freed, and it goes back to the front of the queue. When
it is admitted again it recomputes its sequence (prompt plus the output it already produced), then
continues. Nothing is lost: the output so far is kept, and sampling continues from the same state.

Admission is strictly FIFO in both modes: the head of the queue is never skipped, so nothing starves.

Prefill: next_prefill() plans one prefill step under a token budget. Prompts already partly
prefilled go first, then new requests are admitted in order. A prompt longer than the remaining
budget is split: the step takes a chunk, and the rest is prefilled in later steps. A request joins
the decode set once its whole sequence is in the cache.

Ordering: running requests keep admission order (`Job.seq`), and each decode step lists them in
that order. Uids are random, so admission order is the stable choice.

Prefix reuse (optimistic admission, paged layout): with a prefix cache (impl/radix_cache.py), a
request first looks up its sequence in the tree. The whole pages it finds are taken as its first
pages, and only the rest is prefilled. The request locks what it matched for as long as it runs, so
those pages cannot be evicted under it. At least one token is always left to prefill, because the
step that finishes the prompt produces the logits of the first output token. Pages in the tree that no
request holds count as free for admission: the engine evicts them when the pool needs the room.
Full pages are given to the tree after every prefill piece, and again when the request ends. Output
produced while a request runs is not shared until it ends.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Optional

import torch

from impl.pipeline.messages import Request
from impl.radix_cache import Node, RadixCache


@dataclass(eq=False)  # identity comparison: two jobs are never equal, even with the same fields
class Job:
    request: Request
    enqueued_at: float
    credits: int
    cancel_event: threading.Event
    generator: torch.Generator | None = None  # the request's own sampling RNG, seeded
    cache: object | None = None  # KVCache or PagedCache, set when the first prefill chunk runs
    reserved: int = 0  # token positions reserved for this request while it runs (reserve admission)
    seq: int = 0  # admission order
    prefilled: int = 0  # positions of the sequence already in the cache (or launched into it)
    count: int = 0  # tokens generated and read by the engine so far
    generated: list[int] = field(default_factory=list)  # every token read so far, in order
    inflight: int = 0  # steps that include this request, launched but not read (0, 1 or 2)
    last: Optional[int] = None  # the most recent token read: the input to the next launch
    replay: Optional[list[int]] = None  # after a preemption: prompt + output so far, to recompute
    preemptions: int = 0
    started: bool = False  # the "started" event has been sent (once, even after a preemption)
    prefix_node: Optional[Node] = None  # the prefix tree node this request holds a lock on
    shared: list[int] = field(default_factory=list)  # pages it takes from the tree, in order
    error: str = ""
    blocked_since: Optional[float] = None  # when credits last ran out (stall timer)

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    @property
    def prompt_len(self) -> int:
        return len(self.request.input_ids)

    @property
    def sequence(self) -> list[int]:
        """The token ids to prefill: the prompt, or after a preemption the prompt plus the output so far."""
        return self.replay if self.replay is not None else self.request.input_ids

    @property
    def target_len(self) -> int:
        return len(self.sequence)

    @property
    def decoding(self) -> bool:
        """True once the whole sequence is in the cache: the request takes part in decode steps."""
        return self.prefilled >= self.target_len


class Scheduler:
    def __init__(self, max_batch: int, kv_budget_tokens: int, max_queue: int, page_size: int = 1,
                 optimistic: bool = False, free_pages: Callable[[], int] | None = None,
                 prefix: RadixCache | None = None):
        if optimistic and free_pages is None:
            raise ValueError("optimistic admission needs the pool's free page count")
        if prefix is not None and not optimistic:
            raise ValueError("the prefix cache needs optimistic admission")
        self.max_batch = max_batch
        self.kv_budget_tokens = kv_budget_tokens
        self.max_queue = max_queue
        self.page_size = page_size  # reservations and pages are whole pages
        self.optimistic = optimistic
        self.free_pages = free_pages  # pages the pool can give: free ones, plus evictable cached ones
        self.prefix = prefix
        self.waiting: deque[Job] = deque()  # FIFO: arrival order
        self.running: list[Job] = []  # admitted (prefilling or decoding), in admission order
        self.reserved_tokens = 0
        self._admitted = 0
        self._blocked: tuple | None = None  # what the last refused admission saw

    def pages_for(self, positions: int) -> int:
        return -(-positions // self.page_size)

    def tokens_needed(self, job: Job) -> int:
        """Token positions the request can use at most: its prompt plus every token it may generate."""
        req = job.request
        return self.pages_for(len(req.input_ids) + req.max_new_tokens) * self.page_size

    def submit(self, job: Job) -> str:
        """Queue a request. Returns "queued", "full" (queue at max_queue) or "too_large" (never fits)."""
        if self.tokens_needed(job) > self.kv_budget_tokens:
            return "too_large"
        if len(self.waiting) >= self.max_queue:
            return "full"
        self.waiting.append(job)
        return "queued"

    def admit_next(self, pending_pages: int = 0) -> Optional[Job]:
        """Move the head of the queue to running if it fits. Returns the admitted job, or None.

        pending_pages: pages already promised to the step being planned (optimistic admission).
        """
        if not self.waiting or len(self.running) >= self.max_batch:
            return None
        head = self.waiting[0]
        if self.optimistic:
            # nothing it depends on has changed since it was refused: don't match its prefix again
            cached = self.prefix.cached_pages() if self.prefix else 0  # more cached: it may need less
            # the job itself, not its id(): a new job could be given a departed one's id
            seen = (head, self.free_pages() - pending_pages, len(self.running), cached)
            if seen == self._blocked:
                return None
            self._take_prefix(head)  # lock first: what it matched must not count as evictable below
            # one page of headroom per running request, so an admission does not push the pool
            # straight into preemption on the next step
            headroom = len(self.running)
            need = self.pages_for(len(head.sequence)) - len(head.shared)
            if need + headroom > self.free_pages() - pending_pages:
                self._drop_prefix(head)
                self._blocked = seen
                return None  # not enough free pages for the head of the queue; do not skip ahead
            self._blocked = None
            self.waiting.popleft()
            head.reserved = 0
        else:
            need = self.tokens_needed(head)
            if self.reserved_tokens + need > self.kv_budget_tokens:
                return None  # wait for a running request to finish; do not skip ahead
            self.waiting.popleft()
            head.reserved = need
            self.reserved_tokens += need
        head.seq = self._admitted
        self._admitted += 1
        self.running.append(head)
        return head

    def _take_prefix(self, job: Job) -> None:
        """Match the job's sequence in the tree and lock what matched. The job then starts after it."""
        if self.prefix is None:
            return
        ps = self.page_size
        limit = (len(job.sequence) - 1) // ps * ps  # leave at least one token to prefill
        if limit <= 0:
            return
        node, pages = self.prefix.match(job.sequence[:limit])
        if pages:
            self.prefix.lock(node)
            job.prefix_node, job.shared, job.prefilled = node, pages, len(pages) * ps

    def _drop_prefix(self, job: Job) -> None:
        if job.prefix_node is not None:
            self.prefix.unlock(job.prefix_node)
        job.prefix_node, job.shared, job.prefilled = None, [], 0

    def publish(self, job: Job) -> None:
        """Give the job's full pages to the tree, so later requests with the same tokens can use them.

        Only positions whose keys and values are stored and whose tokens are known are given: the
        stored length can run ahead of the tokens read, by a step in flight. The job locks the new end
        of its prefix and drops the old one, and its cache continues from the tree's pages.
        """
        if self.prefix is None or job.cache is None:
            return
        ps = self.page_size
        known = list(job.request.input_ids) + job.generated
        n = min(job.cache.length, len(known)) // ps
        if n <= 0:
            return
        final, unused, node = self.prefix.insert(known[:n * ps], job.cache.pages[:n])
        job.cache.share(final, unused)
        self.prefix.lock(node)
        if job.prefix_node is not None:
            self.prefix.unlock(job.prefix_node)
        job.prefix_node, job.shared = node, final

    def plan_pages(self, job: Job, take: int) -> int:
        """Pages a prefill piece of `take` positions needs beyond what the job already holds.
        Only optimistic admission counts pages; reserve admission has already set the room aside."""
        if not self.optimistic:
            return 0
        have = len(job.cache.pages) if job.cache is not None else len(job.shared)  # shared pages cost nothing
        return max(0, self.pages_for(job.prefilled + take) - have)

    def next_prefill(self, token_budget: int) -> list[tuple[Job, int]]:
        """Plan one prefill step: (job, tokens) pairs whose total is at most token_budget.

        Unfinished sequences come first, in admission order. Then waiting requests are admitted
        while budget remains. A request that gets only part of its sequence this step is continued
        by a later step.
        """
        plan: list[tuple[Job, int]] = []
        left = token_budget
        pending = 0  # pages the plan needs so far (optimistic admission)
        for job in self.running:
            remaining = job.target_len - job.prefilled
            if remaining > 0 and left > 0:
                take = min(remaining, left)
                plan.append((job, take))
                pending += self.plan_pages(job, take)
                left -= take
        while left > 0:
            job = self.admit_next(pending)
            if job is None:
                break
            take = min(job.target_len - job.prefilled, left)  # a prefix hit starts after the cached part
            plan.append((job, take))
            pending += self.plan_pages(job, take)
            left -= take
        return plan

    def victim(self, exclude: set[int] = frozenset()) -> Optional[Job]:
        """The request to preempt when pages run out: the most recently admitted one that holds pages,
        leaving out those whose id() is in exclude."""
        for job in reversed(self.running):
            if id(job) not in exclude and job.cache is not None and job.cache.pages:
                return job
        return None

    def preempt(self, job: Job) -> None:
        """Take a running request out: free its pages, keep its output, and requeue it at the front.

        Only valid when no step includes the request (job.inflight == 0), so its cache is settled.
        After a preemption the cache holds the prompt plus all output except the last token, which
        is the input to the next decode step; that is exactly the sequence to recompute.
        """
        assert job.inflight == 0, "preempt only when no step includes the request"
        self.running.remove(job)
        self._give_back(job)
        job.replay = list(job.request.input_ids) + job.generated[:-1] if job.generated else None
        job.prefilled = 0
        job.blocked_since = None
        job.preemptions += 1
        self.waiting.appendleft(job)

    def unadmit(self, job: Job) -> None:
        """Take back an admission that did not run this step (no pages were taken for it yet)."""
        assert job.cache is None
        self.running.remove(job)
        self._give_back(job)
        job.prefilled = 0
        self.waiting.appendleft(job)

    def _give_back(self, job: Job) -> None:
        self.reserved_tokens -= job.reserved
        job.reserved = 0
        if job.cache is not None and hasattr(job.cache, "free"):
            job.cache.free()  # paged: return the pages to the pool
        job.cache = None
        if job.prefix_node is not None:  # the cached pages stay in the tree, and can be evicted now
            self.prefix.unlock(job.prefix_node)
        job.prefix_node, job.shared = None, []

    def release(self, job: Job) -> None:
        """A running request has finished (or been stopped): return its reservation and pages."""
        self.running.remove(job)
        self._give_back(job)

    def remove_waiting(self, job: Job) -> None:
        self.waiting.remove(job)
