"""Latency and throughput numbers from per-token timestamps. Pure Python, no torch.

Definitions (see the benchmark plan):
  TTFT: request sent -> first output token.
  ITL:  gap between consecutive output tokens (pooled over all requests for mean and p95).
  E2E:  request sent -> last output token.
  output tok/s: total output tokens / wall time of the whole run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class RequestTiming:
    prompt_len: int
    start: float  # perf_counter when the request was sent
    token_times: list[float] = field(default_factory=list)  # perf_counter, one per output token
    output_tokens: int = 0  # set by finish(), once the request is done

    def finish(self) -> None:
        """Called once the request is done: freeze values that readers need."""
        self.output_tokens = len(self.token_times)

    @property
    def ttft(self) -> float:
        return self.token_times[0] - self.start

    @property
    def e2e(self) -> float:
        return self.token_times[-1] - self.start

    @property
    def itl(self) -> list[float]:
        return [b - a for a, b in zip(self.token_times, self.token_times[1:])]


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile, 0 < p <= 100."""
    if not values:
        raise ValueError("percentile of an empty list")
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize(timings: list[RequestTiming], wall_time: float) -> dict:
    """Aggregate one benchmark configuration. wall_time is in seconds."""
    if not timings:
        raise ValueError("no requests to summarize")
    ttfts = [t.ttft for t in timings]
    e2es = [t.e2e for t in timings]
    itls = [gap for t in timings for gap in t.itl]
    output_tokens = sum(t.output_tokens for t in timings)

    summary = {
        "requests": len(timings),
        "output_tokens": output_tokens,
        "wall_time_s": wall_time,
        "output_tok_per_s": output_tokens / wall_time,
        "request_per_s": len(timings) / wall_time,
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "e2e_p50_s": percentile(e2es, 50),
        "e2e_p95_s": percentile(e2es, 95),
        "e2e_p99_s": percentile(e2es, 99),
    }
    if itls:  # a 1-token output has no gaps
        summary["itl_mean_s"] = sum(itls) / len(itls)
        summary["itl_p95_s"] = percentile(itls, 95)
    return summary
