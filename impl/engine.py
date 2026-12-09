"""Stage 01, KV cache: one request at a time, first come first served. The first step runs the model
over the prompt and each later step over the one new token, with the earlier keys and values cached.

A caller adds requests, calls step() until nothing is left, and handles the events each step
returns. This interface stays the same at every later stage.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import nn

from impl.kv_cache import KVCache
from impl.sampling import sample_token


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
    cache: KVCache | None = None  # made when the request starts
    generated: list[int] = field(default_factory=list)


class Engine:
    def __init__(self, model: nn.Module, device: str, eos_token_ids: Sequence[int] = ()):
        self.model = model
        self.device = device
        self.eos = tuple(eos_token_ids)
        self._waiting: deque[_Running] = deque()
        self._running: _Running | None = None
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
        if self._running is not None and self._running.request.uid == uid:
            self._running = None
        else:
            found = next((job for job in self._waiting if job.request.uid == uid), None)
            if found is None:
                return
            self._waiting.remove(found)
        self._outbox.append(Event("finish", uid, reason="cancelled"))

    @torch.inference_mode()
    def step(self) -> list[Event]:
        """Generate one token for the request being served. Returns the events produced."""
        if self._running is None and self._waiting:
            self._running = self._waiting.popleft()
        if self._running is not None:
            self._generate_one(self._running)
        events, self._outbox = self._outbox, []
        return events

    def has_unfinished(self) -> bool:
        return bool(self._waiting or self._running or self._outbox)

    def _check(self, request: Request) -> torch.Generator:
        """Raises ValueError for a request the engine cannot serve."""
        cfg = self.model.config
        if not request.input_ids or not all(0 <= t < cfg.vocab_size for t in request.input_ids):
            raise ValueError(f"the prompt needs token ids within the vocabulary of {cfg.vocab_size}")
        if request.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if len(request.input_ids) + request.max_new_tokens > cfg.max_position_embeddings:
            raise ValueError(f"prompt plus output exceed the model's {cfg.max_position_embeddings} positions")
        if request.temperature < 0 or request.top_k < 0 or not 0.0 < request.top_p <= 1.0:
            raise ValueError("temperature and top_k must be >= 0, and top_p in (0, 1]")
        return torch.Generator(device=self.device).manual_seed(request.seed)

    def _generate_one(self, job: _Running) -> None:
        request = job.request
        if job.cache is None:  # reserved for the longest the sequence can get
            job.cache = self.model.new_cache(len(request.input_ids) + request.max_new_tokens)
        new = job.generated[-1:] or request.input_ids  # what the cache doesn't hold yet
        ids = torch.tensor([new], device=self.device)
        logits = self.model(ids, logits_to_keep=1, cache=job.cache)[0, -1]
        token = sample_token(logits, temperature=request.temperature, top_k=request.top_k,
                             top_p=request.top_p, generator=job.generator)
        job.generated.append(token)
        self._outbox.append(Event("token", request.uid, token=token))
        reason = None
        if not request.ignore_eos and token in self.eos:
            reason = "stop"
        elif len(job.generated) >= request.max_new_tokens:
            reason = "length"
        if reason:
            self._outbox.append(Event("finish", request.uid, reason=reason))
            self._running = None
