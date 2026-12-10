"""Stage 04, chunked prefill: a prompt is prefilled in pieces, so a long prompt no longer holds up
the requests that are decoding. Requests join and leave the batch between any two steps, and when a
request leaves, the last row moves into its place, so the rows in use stay packed at the front of the
cache.

A step is either a prefill step or a decode step, never both:
  prefill step  takes up to `prefill_budget` prompt tokens: first the unfinished prompts, in the order
                they were admitted, then waiting requests while a row is free. A prompt longer than
                what is left of the budget gets a piece now and the rest in later steps. A request
                whose prompt is complete gets its first token from the step.
  decode step   one token for each request whose prompt is complete. A row still being prefilled is
                carried along with a dummy input, so the rows stay packed.
Which comes next is the schedule:
  prefill-first  a prefill step whenever there is prefill work. Decoding waits until every prompt is
                 in, so the budget bounds a step's size but not how long decoding waits. This is the
                 policy of the original engine (prefill priority), and of stage 03 without a budget.
  alternate      after a prefill step, a decode step if any request can decode. A running request
                 waits for at most one prefill step between its tokens.

A caller adds requests, calls step() until nothing is left, and handles the events each step
returns. This interface stays the same at every later stage.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import nn

from impl.kv_cache import Chunk, Decode, Prefill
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
    generated: list[int] = field(default_factory=list)
    prefilled: int = 0  # prompt tokens already in the cache
    done: bool = False  # finished: its row is freed before the step returns

    @property
    def prefilling(self) -> bool:
        return self.prefilled < len(self.request.input_ids)

    @property
    def cached(self) -> int:
        """Tokens in the cache before the next step: the prompt so far, and once it is complete
        all but the last token generated."""
        if self.prefilling:
            return self.prefilled
        return len(self.request.input_ids) + len(self.generated) - 1


class Engine:
    def __init__(self, model: nn.Module, device: str, eos_token_ids: Sequence[int] = (),
                 max_batch: int = 8, max_seq_len: int = 1024, prefill_budget: int = 512,
                 schedule: str = "prefill-first"):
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
        with torch.inference_mode():  # the steps write it in inference mode
            self.cache = model.new_cache(max_batch, self.max_seq_len)
        self._waiting: deque[_Running] = deque()
        self._running: list[_Running] = []  # row i of the cache belongs to _running[i]
        self._outbox: list[Event] = []

    def add_request(self, request: Request) -> None:
        """Queue a request. One that cannot be taken is reported by the next step()."""
        try:
            generator = self._check(request)
        except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
            self._outbox.append(Event("finish", request.uid, reason="error", error=str(exc)))
            return
        self._waiting.append(_Running(request, generator))

    @torch.inference_mode()
    def abort(self, uid: str) -> None:
        job = next((j for j in self._running if j.request.uid == uid), None)
        if job is not None:
            job.done = True
            self._free_done_rows()
        else:
            job = next((j for j in self._waiting if j.request.uid == uid), None)
            if job is None:
                return
            self._waiting.remove(job)
        self._outbox.append(Event("finish", uid, reason="cancelled"))

    @torch.inference_mode()
    def step(self) -> list[Event]:
        """One prefill step or one decode step, as the schedule says."""
        decoding = any(not job.prefilling for job in self._running)
        prefill_work = (any(job.prefilling for job in self._running)
                        or (self._waiting and len(self._running) < self.max_batch))
        if prefill_work and not (self.schedule == "alternate" and self._prefilled_last and decoding):
            self._prefill()
            self._prefilled_last = True
        elif decoding:
            self._decode()
            self._prefilled_last = False
        self._free_done_rows()
        events, self._outbox = self._outbox, []
        return events

    def has_unfinished(self) -> bool:
        return bool(self._waiting or self._running or self._outbox)

    def _free_done_rows(self) -> None:
        for row in reversed(range(len(self._running))):  # from the end, so a moved row is never done
            if not self._running[row].done:
                continue
            last = self._running.pop()
            if row < len(self._running):
                self.cache.move(len(self._running), row, last.cached)
                self._running[row] = last

    def _check(self, request: Request) -> torch.Generator:
        """Raises ValueError for a request the engine cannot serve."""
        vocab = self.model.config.vocab_size
        if not request.input_ids or not all(0 <= t < vocab for t in request.input_ids):
            raise ValueError(f"the prompt needs token ids within the vocabulary of {vocab}")
        if request.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if len(request.input_ids) + request.max_new_tokens > self.max_seq_len:
            raise ValueError(f"prompt plus output exceed the {self.max_seq_len} positions of a cache row")
        if request.temperature < 0 or request.top_k < 0 or not 0.0 < request.top_p <= 1.0:
            raise ValueError("temperature and top_k must be >= 0, and top_p in (0, 1]")
        return torch.Generator(device=self.device).manual_seed(request.seed)

    def _prefill(self) -> None:
        """Spend the token budget: on unfinished prompts first, then on waiting requests that fit."""
        left = self.prefill_budget
        pieces = []  # (row, job, tokens) for the prompts already started: they continue after their cached part
        for row, job in enumerate(self._running):
            if job.prefilling and left > 0:
                take = min(len(job.request.input_ids) - job.prefilled, left)
                pieces.append((row, job, take))
                left -= take
        first, fresh = len(self._running), []  # new requests take the rows after the running ones
        while left > 0 and self._waiting and len(self._running) < self.max_batch:
            job = self._waiting.popleft()
            self._running.append(job)
            take = min(len(job.request.input_ids), left)
            fresh.append((job, take))
            left -= take
        finished, logits = [], []  # the requests whose prompt is now complete, and their logits
        for row, job, take in pieces:  # one forward each: the rows are not next to each other
            ids = torch.tensor([job.request.input_ids[job.prefilled:job.prefilled + take]], device=self.device)
            view = Chunk(self.cache, row, job.prefilled, take, self.device)
            out = self.model(ids, cache=view, last=torch.tensor([take - 1], device=self.device))[:, 0]
            job.prefilled += take
            if not job.prefilling:
                finished.append(job)
                logits.append(out)
        if fresh:  # the first piece of each, together and padded to one width
            takes = [take for _, take in fresh]
            width = max(takes)
            ids = torch.tensor([job.request.input_ids[:take] + [0] * (width - take) for job, take in fresh],
                               device=self.device)
            view = Prefill(self.cache, first, len(fresh), width, self.device)
            out = self.model(ids, cache=view, last=torch.tensor(takes, device=self.device) - 1)[:, 0]
            for row, (job, take) in enumerate(fresh):
                job.prefilled = take
                if not job.prefilling:
                    finished.append(job)
                    logits.append(out[row:row + 1])
        if finished:
            self._emit(finished, torch.cat(logits))

    def _decode(self) -> None:
        ids = torch.tensor([[0 if job.prefilling else job.generated[-1]] for job in self._running],
                           device=self.device)  # a row still being prefilled gets a dummy input
        view = Decode(self.cache, [job.cached for job in self._running], self.device)
        logits = self.model(ids, cache=view)[:, -1]
        rows = [row for row, job in enumerate(self._running) if not job.prefilling]
        if len(rows) < len(self._running):
            logits = logits[rows]
        self._emit([self._running[row] for row in rows], logits)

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
            self._outbox.append(Event("token", request.uid, token=token))
            reason = None
            if not request.ignore_eos and token in self.eos:
                reason = "stop"
            elif len(job.generated) >= request.max_new_tokens:
                reason = "length"
            if reason:
                job.done = True
                self._outbox.append(Event("finish", request.uid, reason=reason))
