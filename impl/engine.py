"""Stage 02, static batching: up to max_batch waiting requests are taken as one batch. Their prompts
are prefilled in one pass, then every step gives each of them one token. Nobody joins until the whole
batch has finished, and a request that finishes early keeps its row, which is computed and thrown away.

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
    done: bool = False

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
        self._batch: list[_Running] = []  # row i of the cache belongs to _batch[i]
        self._outbox: list[Event] = []

    def add_request(self, request: Request) -> None:
        """Queue a request. One that cannot be taken is reported by the next step()."""
        try:
            generator = self._check(request)
        except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
            self._outbox.append(Event("finish", request.uid, reason="error", error=str(exc)))
            return
        self._waiting.append(_Running(request, generator))

    def abort(self, uid: str) -> None:
        job = next((j for j in self._batch if j.request.uid == uid and not j.done), None)
        if job is not None:
            job.done = True
        else:
            job = next((j for j in self._waiting if j.request.uid == uid), None)
            if job is None:
                return
            self._waiting.remove(job)
        self._outbox.append(Event("finish", uid, reason="cancelled"))

    @torch.inference_mode()
    def step(self) -> list[Event]:
        """Start a batch (prefill) or give each running request one token (decode)."""
        if all(job.done for job in self._batch):
            self._batch = []
            if self._waiting:
                count = min(self.max_batch, len(self._waiting))
                self._batch = [self._waiting.popleft() for _ in range(count)]
                self._prefill(self._batch)
        else:
            self._decode()
        events, self._outbox = self._outbox, []
        return events

    def has_unfinished(self) -> bool:
        return bool(self._waiting or self._outbox or any(not job.done for job in self._batch))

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
        view = Prefill(self.cache, len(jobs), width, self.device)
        last = torch.tensor(lengths, device=self.device) - 1
        self._emit(jobs, self.model(ids, cache=view, last=last)[:, 0])

    def _decode(self) -> None:
        # a finished row stays in the batch: it gets a dummy input and its length stops growing
        ids = torch.tensor([job.generated[-1:] or [0] for job in self._batch], device=self.device)
        view = Decode(self.cache, [max(job.cached, 0) for job in self._batch], self.device)
        self._emit(self._batch, self.model(ids, cache=view)[:, -1])

    def _emit(self, jobs: list[_Running], logits: torch.Tensor) -> None:
        """Pick one token per row, (rows, vocab) in, and report those of unfinished requests."""
        greedy = logits.argmax(dim=-1).tolist()  # one read from the GPU for the whole batch
        for row, job in enumerate(jobs):
            if job.done:
                continue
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
