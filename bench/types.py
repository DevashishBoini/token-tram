"""What goes into the engine, what comes out, and what is recorded about each request."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Request:
    req_id: int
    prompt_ids: list[int]
    max_tokens: int  # forced output length: benchmarks ignore EOS
    arrival_time: float = 0.0  # seconds after the run starts
    cancel_after: int | None = None  # the client leaves after reading this many tokens


@dataclass(frozen=True)
class TokenEvent:
    req_id: int
    token_id: int | None = None  # None for a finish event
    finished: str = ""  # "" for a token; else length | stop | cancelled | error | rejected
    error: str = ""


@dataclass
class RequestRecord:
    """Timestamps in seconds since the run started."""

    req_id: int
    prompt_len: int
    max_tokens: int
    arrival_time: float
    cancel_after: int | None = None
    token_times: list[float] = field(default_factory=list)
    finished: str = ""
    error: str = ""
    wasted: int = 0  # tokens that arrived after the client had left

    @property
    def cancelled(self) -> bool:
        return self.cancel_after is not None and len(self.token_times) >= self.cancel_after

    @property
    def output_len(self) -> int:
        return len(self.token_times)

    @property
    def ttft(self) -> float:
        return self.token_times[0] - self.arrival_time

    @property
    def e2el(self) -> float:
        return self.token_times[-1] - self.arrival_time

    @property
    def tpot(self) -> float | None:
        """Average time per output token after the first; undefined for one token."""
        if self.output_len < 2:
            return None
        return (self.e2el - self.ttft) / (self.output_len - 1)

    @property
    def itls(self) -> list[float]:
        return [b - a for a, b in zip(self.token_times, self.token_times[1:])]
