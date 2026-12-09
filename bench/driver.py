"""Feeds requests to an engine at their arrival times, steps it, and timestamps every token."""

from __future__ import annotations

import logging
import random
import sys
import time
from collections import deque
from dataclasses import replace
from itertools import accumulate

from bench.engine import Engine
from bench.types import Request, RequestRecord

logger = logging.getLogger("bench")

STALL_WARN_S = 30.0
STALL_FAIL_S = 180.0


def arrival_times(n: int, rate: float, burstiness: float, rng: random.Random) -> list[float]:
    """Arrival time of each of n requests at `rate` per second on average. Gaps are gamma
    distributed: burstiness 1 is a Poisson process, below 1 is burstier. rate=inf: all at 0."""
    if rate == float("inf"):
        return [0.0] * n
    return list(accumulate(rng.gammavariate(burstiness, 1 / (burstiness * rate)) for _ in range(n)))


def at_rate(requests: list[Request], rate: float, burstiness: float, seed: int) -> list[Request]:
    times = arrival_times(len(requests), rate, burstiness, random.Random(seed))
    return [replace(r, arrival_time=t) for r, t in zip(requests, times)]


class Progress:
    """One line that redraws on a terminal; an occasional log line otherwise."""

    def __init__(self, label: str, total: int, enabled: bool = True):
        self.label, self.total, self.enabled = label, total, enabled
        self.tty = sys.stderr.isatty()
        self.every = 0.5 if self.tty else 10.0
        self.last = 0.0

    def update(self, now: float, done: int, tokens: int, active: int, force: bool = False) -> None:
        if not self.enabled or (not force and now - self.last < self.every):
            return
        self.last = now
        share = done / self.total if self.total else 1.0
        filled = int(share * 20)
        rate = tokens / now if now > 0 else 0.0
        eta = now * (1 - share) / share if share > 0 else float("nan")
        eta_text = "--:--" if eta != eta else f"{int(eta) // 60:02d}:{int(eta) % 60:02d}"
        line = (f"[{self.label}] {'#' * filled}{'.' * (20 - filled)} {done}/{self.total} req  "
                f"{rate:7.0f} tok/s  in engine {active:3d}  ETA {eta_text}")
        if self.tty:
            print(f"\r{line}", end="\n" if force else "", file=sys.stderr, flush=True)
        else:
            logger.info(line)


def drive(engine: Engine, requests: list[Request], label: str = "run",
          show_progress: bool = True) -> tuple[list[RequestRecord], float]:
    """Returns one record per request, in request order, and the run's duration in seconds."""
    pending = deque(sorted(requests, key=lambda r: r.arrival_time))
    records = {r.req_id: RequestRecord(r.req_id, len(r.prompt_ids), r.max_tokens, r.arrival_time,
                                       r.cancel_after) for r in requests}
    progress = Progress(label, len(requests), show_progress)
    sent = done = tokens = 0
    warned = False
    start = time.perf_counter()
    last_token = 0.0
    while True:
        now = time.perf_counter() - start
        while pending and pending[0].arrival_time <= now:
            engine.add_request(pending.popleft())
            sent += 1
        if engine.has_unfinished():
            events = engine.step()
            now = time.perf_counter() - start
            for event in events:
                record = records[event.req_id]
                if event.finished:
                    record.finished, record.error = event.finished, event.error
                    done += 1
                    continue
                if record.cancelled:  # already left: the token was computed for nothing
                    record.wasted += 1
                    continue
                record.token_times.append(now)
                tokens += 1
                last_token, warned = now, False
                if record.cancelled:
                    engine.abort(record.req_id)
            progress.update(now, done, tokens, sent - done)
            quiet = now - last_token
            if quiet > STALL_FAIL_S:
                raise RuntimeError(f"{label}: no token for {STALL_FAIL_S:.0f} s with requests unfinished")
            if quiet > STALL_WARN_S and not warned:
                logger.warning("%s: no token for %.0f s", label, quiet)
                warned = True
        elif pending:
            time.sleep(max(0.0, pending[0].arrival_time - (time.perf_counter() - start)))
            last_token = time.perf_counter() - start  # an idle engine is not stalled
        else:
            break
    duration = time.perf_counter() - start
    progress.update(duration, len(requests), tokens, 0, force=True)
    return [records[r.req_id] for r in requests], duration
