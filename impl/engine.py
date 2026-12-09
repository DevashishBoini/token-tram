"""Stage 03, continuous batching: requests join and leave the batch between any two steps. A step
is either a prefill of every waiting request there is a free row for, or one decode token for each
running request. When a request leaves, the last row moves into its place, so the rows in use stay
packed at the front of the cache.

A caller adds requests, calls step() until nothing is left, and handles the events each step
returns. This interface stays the same at every later stage.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import nn

from impl.kv_cache import Decode, Prefill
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


@dataclass
class _Running:
    request: Request
    generator: torch.Generator
    generated: list[int] = field(default_factory=list)
    done: bool = False  # finished: its row is freed before the step returns

    @property
    def cached(self) -> int:
        """Tokens in the cache before the next step: all but the last one generated."""
        return len(self.request.input_ids) + len(self.generated) - 1


class Engine:
    def __init__(self, model: nn.Module, device: str, eos_token_ids: Sequence[int] = (),
                 max_batch: int = 8, max_seq_len: int = 1024):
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
        """Prefill the requests that can join, or else give each running request one token."""
        if self._waiting and len(self._running) < self.max_batch:
            count = min(self.max_batch - len(self._running), len(self._waiting))
            self._prefill([self._waiting.popleft() for _ in range(count)])
        elif self._running:
            self._decode()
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

    def _prefill(self, jobs: list[_Running]) -> None:
        lengths = [len(job.request.input_ids) for job in jobs]
        width = max(lengths)
        ids = torch.tensor([job.request.input_ids + [0] * (width - n) for job, n in zip(jobs, lengths)],
                           device=self.device)
        view = Prefill(self.cache, len(self._running), len(jobs), width, self.device)
        self._running += jobs
        last = torch.tensor(lengths, device=self.device) - 1
        self._emit(jobs, self.model(ids, cache=view, last=last)[:, 0])

    def _decode(self) -> None:
        ids = torch.tensor([job.generated[-1:] for job in self._running], device=self.device)
        view = Decode(self.cache, [job.cached for job in self._running], self.device)
        self._emit(self._running, self.model(ids, cache=view)[:, -1])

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
