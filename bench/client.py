"""Closed-loop HTTP load: `concurrency` workers, each sends its next request when the
previous one has finished. Every token event is timestamped on arrival.

Two wire formats:
  /generate            NDJSON, one {"token": id} line per output token
  /v1/completions      SSE, one "data:" event per output token; the last event has
                       finish_reason set and carries the usage; then "data: [DONE]"
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any

import httpx

from bench.metrics import RequestTiming


@dataclass(frozen=True)
class Item:
    prompt_len: int  # prompt length in tokens from the workload, used to group results
    path: str  # "/generate" or "/v1/completions"
    payload: dict  # JSON body for that path


@dataclass
class Reply:
    timing: RequestTiming
    output: Any  # token ids (/generate) or generated text (/v1/completions)
    prompt_tokens: int | None  # reported by the server (completions); None for /generate
    request_id: str | None = None  # X-Request-Id from the server
    queue_wait_ms: float | None = None  # X-Queue-Wait-Ms from the server: enqueue -> engine start


async def _send(client: httpx.AsyncClient, base_url: str, item: Item) -> Reply:
    timing = RequestTiming(prompt_len=item.prompt_len, start=time.perf_counter())
    if item.path == "/generate":
        tokens: list[int] = []
        async with client.stream("POST", base_url + item.path, json=item.payload) as resp:
            resp.raise_for_status()
            request_id, queue_wait = _server_headers(resp)
            async for line in resp.aiter_lines():
                if not line:
                    continue
                timing.token_times.append(time.perf_counter())
                tokens.append(json.loads(line)["token"])
        timing.finish()
        return Reply(timing, tokens, None, request_id, queue_wait)

    pieces: list[str] = []
    prompt_tokens = None
    async with client.stream("POST", base_url + item.path, json=item.payload) as resp:
        resp.raise_for_status()
        request_id, queue_wait = _server_headers(resp)
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[len("data: "):]
            if data == "[DONE]":
                break
            event = json.loads(data)
            choice = event["choices"][0]
            pieces.append(choice["text"])
            if choice.get("finish_reason") is None:
                timing.token_times.append(time.perf_counter())  # one timestamp per token event
            else:
                prompt_tokens = event["usage"]["prompt_tokens"]  # final event: no token, carries usage
    timing.finish()
    return Reply(timing, "".join(pieces), prompt_tokens, request_id, queue_wait)


def _server_headers(resp: httpx.Response) -> tuple[str | None, float | None]:
    wait = resp.headers.get("X-Queue-Wait-Ms")
    return resp.headers.get("X-Request-Id"), float(wait) if wait is not None else None


async def run_load(base_url: str, items: list[Item], concurrency: int) -> tuple[list[Reply], float]:
    """Send all items with `concurrency` in flight. Returns replies in item order
    and the wall time of the whole run in seconds."""
    pending: asyncio.Queue = asyncio.Queue()
    for index, item in enumerate(items):
        pending.put_nowait((index, item))
    replies: list[Reply | None] = [None] * len(items)

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:

        async def worker() -> None:
            while not pending.empty():
                index, item = pending.get_nowait()
                replies[index] = await _send(client, base_url, item)

        wall_start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - wall_start

    return replies, wall  # type: ignore[return-value]  # every slot is filled above
