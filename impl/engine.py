"""Stage 05, paged KV cache: the cache is a pool of fixed-size pages, and a request holds only the pages
its tokens fill. There are no rows to reserve, so a request needs memory for the tokens it has, not for
the longest it might reach, and a request that ends hands its pages back with no data to move. If the
pool runs dry, the newest running request is preempted: its pages are freed, and it goes back to the front
of the queue to be prefilled again, its generated tokens included, when memory allows.

A request is admitted only if, after taking the pages its first piece needs, the pool still has a free
page for each running request: they grow by a page every `page_size` tokens, and a pool with none left
would send the newest of them back to be prefilled again.

A step is either a prefill step or a decode step, never both (as in stage 04):
  prefill step  takes up to `prefill_budget` prompt tokens: first the unfinished prompts, in the order
                they were admitted, then waiting requests while there is room. A prompt longer than
                what is left of the budget gets a piece now and the rest in later steps.
  decode step   one token for each request whose prompt is complete.
Which comes next is the schedule: `prefill-first` (a prefill step whenever there is prefill work) or
`alternate` (after a prefill step, a decode step if any request can decode).

A caller adds requests, calls step() until nothing is left, and handles the events each step
returns. This interface stays the same at every later stage.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import nn

from impl.kv_cache import Paged
from impl.sampling import GREEDY_BELOW, sample_token


@dataclass(frozen=True)
class Request:
    uid: str
    input_ids: list[int]
    max_new_tokens: int
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int = 0
    ignore_eos: bool = False


@dataclass(frozen=True)
class Event:
    kind: str  # "token" or "finish"
    uid: str
    token: int = -1
    reason: str = ""  # of a finish: stop | length | cancelled | error
    error: str = ""


SCHEDULES = ("prefill-first", "alternate")


@dataclass
class _Running:
    request: Request
    generator: torch.Generator
    tokens: list[int]  # the prompt, then every token generated so far
    generated: list[int] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)  # the pages that hold its cached tokens
    cached: int = 0  # tokens whose keys and values are in the cache
    preempted: bool = False  # sent back to the queue during this step
    done: bool = False  # finished: its pages are freed before the step returns

    @property
    def pending(self) -> int:
        """Tokens not yet fed to the model: the rest of the prompt, or the last token generated."""
        return len(self.tokens) - self.cached

    @property
    def decoding(self) -> bool:
        return bool(self.generated) and self.pending == 1


class Engine:
    def __init__(self, model: nn.Module, device: str, eos_token_ids: Sequence[int] = (),
                 max_batch: int = 8, max_seq_len: int = 1024, prefill_budget: int = 512,
                 schedule: str = "prefill-first", num_pages: int | None = None, page_size: int = 16):
        if schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
        if prefill_budget < 1:
            raise ValueError("prefill_budget must be at least 1")
        self.prefill_budget = prefill_budget
        self.schedule = schedule
        self._prefilled_last = False  # the last step was a prefill step
        self.model = model
        self.device = device
        self.eos = tuple(eos_token_ids)
        self.max_batch = max_batch
        self.max_seq_len = min(max_seq_len, model.config.max_position_embeddings)
        if num_pages is None:  # as much as max_batch rows of max_seq_len tokens would take
            num_pages = max_batch * -(-self.max_seq_len // page_size) + 1
        if (num_pages - 1) * page_size < self.max_seq_len:
            raise ValueError("the pool cannot hold even one request of max_seq_len tokens")
        self.page_size = page_size
        with torch.inference_mode():  # the steps write it in inference mode
            self.cache = model.new_cache(num_pages, page_size)
        self.preemptions = 0
        self._waiting: deque[_Running] = deque()
        self._running: list[_Running] = []  # in the order they were admitted
        self._outbox: list[Event] = []

    def add_request(self, request: Request) -> None:
        """Queue a request. One that cannot be taken is reported by the next step()."""
        try:
            generator = self._check(request)
        except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
            self._outbox.append(Event("finish", request.uid, reason="error", error=str(exc)))
            return
        self._waiting.append(_Running(request, generator, list(request.input_ids)))

    @torch.inference_mode()
    def abort(self, uid: str) -> None:
        job = next((j for j in self._running if j.request.uid == uid), None)
        if job is not None:
            self._running.remove(job)
            self.cache.give(job.pages)
        else:
            job = next((j for j in self._waiting if j.request.uid == uid), None)
            if job is None:
                return
            self._waiting.remove(job)
        self._outbox.append(Event("finish", uid, reason="cancelled"))

    @torch.inference_mode()
    def step(self) -> list[Event]:
        """One prefill step or one decode step, as the schedule says."""
        decoding = [job for job in self._running if job.decoding]
        plan = []
        if not (self.schedule == "alternate" and self._prefilled_last and decoding):
            plan = self._plan_prefill()
        prefill = bool(plan)
        if not prefill:
            plan = [(job, 1) for job in decoding]
        plan = self._reserve(plan)
        if plan:
            self._forward(plan)
            self._prefilled_last = prefill
        self._free_done()
        events, self._outbox = self._outbox, []
        return events

    def has_unfinished(self) -> bool:
        return bool(self._waiting or self._running or self._outbox)

    def stats(self) -> dict:
        return {"preemptions": self.preemptions, "leaked_pages": self._leaked_pages()}

    def _leaked_pages(self) -> int:
        """Pages out of the pool that no request holds: nonzero only after a bug, once all is idle."""
        held = sum(len(job.pages) for job in self._running)
        return self.cache.num_pages - 1 - self.cache.free_count() - held

    def _free_done(self) -> None:
        for job in [job for job in self._running if job.done]:
            self._running.remove(job)
            self.cache.give(job.pages)

    def _pages_for(self, job: _Running, count: int) -> int:
        """Pages job still needs to hold `count` more tokens."""
        return -(-(job.cached + count) // self.page_size) - len(job.pages)

    def _check(self, request: Request) -> torch.Generator:
        """Raises ValueError for a request the engine cannot serve."""
        vocab = self.model.config.vocab_size
        if not request.input_ids or not all(0 <= t < vocab for t in request.input_ids):
            raise ValueError(f"the prompt needs token ids within the vocabulary of {vocab}")
        if request.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if len(request.input_ids) + request.max_new_tokens > self.max_seq_len:
            raise ValueError(f"prompt plus output exceed the {self.max_seq_len} positions of a request")
        if request.temperature < 0 or request.top_k < 0 or not 0.0 < request.top_p <= 1.0:
            raise ValueError("temperature and top_k must be >= 0, and top_p in (0, 1]")
        return torch.Generator(device=self.device).manual_seed(request.seed)

    def _plan_prefill(self) -> list[tuple[_Running, int]]:
        """Spend the token budget: on unfinished prompts first, then on waiting requests that fit.
        A piece is cut to the pages that are free, and never takes pages from a running request:
        a prompt that does not fit waits for requests to finish."""
        left, spare, plan = self.prefill_budget, self.cache.free_count(), []
        size = self.page_size
        for job in self._running:
            if job.decoding or left <= 0:
                continue
            take = min(job.pending, left, len(job.pages) * size - job.cached + spare * size)
            if take > 0:
                plan.append((job, take))
                left -= take
                spare -= max(self._pages_for(job, take), 0)
        while left > 0 and self._waiting and len(self._running) < self.max_batch:
            job = self._waiting[0]
            take = min(job.pending, left, (spare - len(self._running)) * size)  # keep a page free per running request
            if take <= 0:
                break
            self._waiting.popleft()
            job.preempted = False
            self._running.append(job)
            plan.append((job, take))
            left -= take
            spare -= self._pages_for(job, take)
        return plan

    def _reserve(self, plan: list[tuple[_Running, int]]) -> list[tuple[_Running, int]]:
        """Give each request in the plan the pages its new tokens need. Only a decode step can find the
        pool short: the newest running request is then preempted, which may be one in this plan, and
        it is dropped from it."""
        for job, count in plan:
            if job.preempted:
                continue
            need = self._pages_for(job, count)
            while need > self.cache.free_count():
                self._preempt(self._running[-1])
                if job.preempted:
                    break
            if not job.preempted:
                job.pages += self.cache.take(max(need, 0))
        return [(job, count) for job, count in plan if not job.preempted]

    def _preempt(self, job: _Running) -> None:
        self._running.remove(job)
        self.cache.give(job.pages)
        job.pages, job.cached, job.preempted = [], 0, True
        self._waiting.appendleft(job)
        self.preemptions += 1

    def _forward(self, plan: list[tuple[_Running, int]]) -> None:
        """One forward pass over the planned pieces, padded to one width. A request that has now been
        fed everything it knows gets its next token."""
        width = max(count for _, count in plan)
        ids = torch.tensor([job.tokens[job.cached:job.cached + count] + [0] * (width - count)
                            for job, count in plan], device=self.device)
        view = Paged(self.cache, [job.pages for job, _ in plan], [job.cached for job, _ in plan],
                     [count for _, count in plan], self.device)
        last = torch.tensor([count - 1 for _, count in plan], device=self.device)
        logits = self.model(ids, cache=view, last=last)[:, 0]
        for job, count in plan:
            job.cached += count
        ready = [row for row, (job, _) in enumerate(plan) if job.pending == 0]
        if ready:
            self._emit([plan[row][0] for row in ready], logits[ready])

    def _emit(self, jobs: list[_Running], logits: torch.Tensor) -> None:
        """Pick one token per row, (rows, vocab) in, and report those of unfinished requests."""
        greedy = logits.argmax(dim=-1).tolist()  # one read from the GPU for the whole batch
        for row, job in enumerate(jobs):
            request = job.request
            token = greedy[row]
            if request.temperature >= GREEDY_BELOW:
                token = sample_token(logits[row], temperature=request.temperature, top_k=request.top_k,
                                     top_p=request.top_p, generator=job.generator)
            job.generated.append(token)
            job.tokens.append(token)
            self._outbox.append(Event("token", request.uid, token=token))
            reason = None
            if not request.ignore_eos and token in self.eos:
                reason = "stop"
            elif len(job.generated) >= request.max_new_tokens:
                reason = "length"
            if reason:
                job.done = True
                self._outbox.append(Event("finish", request.uid, reason=reason))
