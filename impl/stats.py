"""Step-level tracing for the engine: what each step was, and totals over a run.

Every step the engine launches is recorded once, at launch: its kind (prefill or decode), how
many requests and tokens it carried, how many prefill pieces were partial prompts (chunks), and
how many requests were running and waiting at that moment. The engine keeps the records in
memory; the benchmark reads them through the control channel (see run_engine's "stats" command).
"""

from __future__ import annotations

import enum
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass


class StepKind(str, enum.Enum):
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass(frozen=True)
class StepRecord:
    kind: str  # "prefill" or "decode"
    t: float  # seconds since the last reset, at launch
    requests: int  # requests in the step: prompt pieces (prefill) or decoding requests (decode)
    tokens: int  # input tokens the step processed: prompt tokens (prefill) or one per request (decode)
    chunked: int  # prefill pieces that are only part of their prompt (0 for decode)
    running: int  # requests admitted when the step was launched
    waiting: int  # requests still queued when the step was launched
    reserved: int  # token positions reserved for the running requests
    used: int  # token positions actually stored for the running requests
    pages_used: int  # pages in use in the paged pool (0 for the contiguous cache)
    allocated: int  # token positions the layout holds in memory: pages in use x page size, or the
    #                 contiguous reservation


class EngineStats:
    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self._clock = clock
        self.reset()

    def reset(self) -> None:
        self._t0 = self._clock()
        self.steps: list[StepRecord] = []
        self.max_running = 0
        self.peak_reserved = 0
        self.peak_used = 0
        self.peak_pages_used = 0
        self.preemptions = 0
        self.prefix_hit_tokens = 0  # prompt positions taken from the prefix cache instead of computed
        self.prefix_prompt_tokens = 0  # prompt positions of the requests that were looked up

    def note_prefix(self, hit_tokens: int, prompt_tokens: int) -> None:
        self.prefix_hit_tokens += hit_tokens
        self.prefix_prompt_tokens += prompt_tokens

    def note_preemption(self) -> None:
        self.preemptions += 1

    def record(self, kind: StepKind, *, requests: int, tokens: int, chunked: int,
               running: int, waiting: int, reserved: int = 0, used: int = 0, pages_used: int = 0,
               allocated: int = 0) -> None:
        self.steps.append(StepRecord(kind.value, self._clock() - self._t0, requests, tokens,
                                     chunked, running, waiting, reserved, used, pages_used, allocated))
        self.peak_reserved = max(self.peak_reserved, reserved)
        self.peak_used = max(self.peak_used, used)
        self.peak_pages_used = max(self.peak_pages_used, pages_used)
        self.max_running = max(self.max_running, running)

    def summary(self) -> dict:
        """Totals and averages over the steps recorded since the last reset."""
        prefill = [s for s in self.steps if s.kind == StepKind.PREFILL.value]
        decode = [s for s in self.steps if s.kind == StepKind.DECODE.value]
        pieces = sum(s.requests for s in prefill)
        chunked = sum(s.chunked for s in prefill)
        return {
            "prefill_steps": len(prefill),
            "decode_steps": len(decode),
            "prefill_tokens": sum(s.tokens for s in prefill),
            "decode_tokens": sum(s.tokens for s in decode),
            "prefill_pieces": pieces,
            "chunked_pieces": chunked,
            "chunked_share": chunked / pieces if pieces else 0.0,
            "avg_prefill_requests_per_step": pieces / len(prefill) if prefill else 0.0,
            "avg_decode_batch": sum(s.requests for s in decode) / len(decode) if decode else 0.0,
            "max_decode_batch": max((s.requests for s in decode), default=0),
            "max_running": self.max_running,
            "peak_reserved_positions": self.peak_reserved,
            "peak_used_positions": self.peak_used,
            "peak_pages_used": self.peak_pages_used,
            "preemptions": self.preemptions,
            "prefix_hit_tokens": self.prefix_hit_tokens,
            "prefix_hit_rate": (self.prefix_hit_tokens / self.prefix_prompt_tokens
                                if self.prefix_prompt_tokens else 0.0),
            "utilization": self.utilization(),
        }

    def utilization(self) -> float:
        """Average over the steps that hold memory of: positions stored / positions allocated.

        Contiguous: allocated is the reservation, so this is stored / reserved. Paged: allocated is
        the pages in use x page size, so the last, partly filled page of each request counts as waste.
        """
        held = [s for s in self.steps if s.allocated > 0]
        return sum(s.used / s.allocated for s in held) / len(held) if held else 0.0

    def snapshot(self) -> dict:
        """Everything recorded since the last reset: the summary and each step, as plain data."""
        return {"summary": self.summary(), "steps": [asdict(s) for s in self.steps]}
