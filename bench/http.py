"""A running server behind the benchmark's engine interface, so token-tram, vLLM and SGLang get the
same requests from the same driver over the same protocol and are timed by the same code.

The server must speak OpenAI's /v1/completions and, as all three do, send the token ids of each
streamed piece when asked (return_token_ids). The engine's own settings are those the server was
started with; the benchmark's engine flags do not reach it.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import json
import time
from pathlib import Path

import aiohttp

from bench.types import Request, TokenEvent

POLL_S = 0.001  # how long step() waits for a token before letting the driver add requests
# how each server is told to forget cached prefixes: token-tram and vLLM, then SGLang
FLUSH_PATHS = ("/reset_prefix_cache", "/flush_cache")


class HTTPEngine:
    """An event loop that only runs inside the driver's calls, one task per request that puts its
    tokens on a queue, and step() handing out what has arrived."""

    kv_cache = True
    model_config = None  # the roofline load counts token-tram's own work, so it is not run over HTTP

    def __init__(self, args: argparse.Namespace):
        self.url = args.url.rstrip("/")
        self.model = args.model
        self.vocab_size = json.loads((Path(args.model) / "config.json").read_text())["vocab_size"]
        self.loop = asyncio.new_event_loop()
        start = time.perf_counter()
        self.session = self.loop.run_until_complete(self._connect())
        atexit.register(lambda: self.loop.run_until_complete(self.session.close()))
        self.load_s, self.init_s = time.perf_counter() - start, 0.0
        self._events: asyncio.Queue = asyncio.Queue()
        self._tasks: dict[int, asyncio.Task] = {}
        self._cached = self._prompt = 0

    async def _connect(self) -> aiohttp.ClientSession:
        # A new connection for each request. This loop only runs inside step(), so it does not notice that
        # a server has closed an idle connection (uvicorn does after 5 s), and would send on it.
        session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, force_close=True),
                                        timeout=aiohttp.ClientTimeout(total=None))
        async with session.get(f"{self.url}/health") as response:
            response.raise_for_status()
        return session

    def add_request(self, request: Request) -> None:
        self._tasks[request.req_id] = self.loop.create_task(self._run(request))

    async def _run(self, request: Request) -> None:
        body = {"model": self.model, "prompt": request.prompt_ids, "max_tokens": request.max_tokens,
                "temperature": 0.0, "ignore_eos": True, "stream": True, "return_token_ids": True,
                "stream_options": {"include_usage": True}}
        try:
            reason, cached = "", 0
            async with self.session.post(f"{self.url}/v1/completions", json=body) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:200]}")
                async for line in response.content:
                    if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                        continue
                    piece = json.loads(line[6:])
                    for choice in piece.get("choices") or []:
                        for token in choice.get("token_ids") or []:
                            self._events.put_nowait(TokenEvent(request.req_id, token))
                        reason = choice.get("finish_reason") or reason
                    details = (piece.get("usage") or {}).get("prompt_tokens_details") or {}
                    cached = details.get("cached_tokens") or cached
            self._cached += cached
            self._prompt += len(request.prompt_ids)
            self._events.put_nowait(TokenEvent(request.req_id, finished=reason or "error"))
        except asyncio.CancelledError:
            self._events.put_nowait(TokenEvent(request.req_id, finished="cancelled"))
        except Exception as exc:  # reported as a failed request, which fails the run
            self._events.put_nowait(TokenEvent(request.req_id, finished="error", error=repr(exc)))

    def step(self) -> list[TokenEvent]:
        return self.loop.run_until_complete(self._arrived())

    async def _arrived(self) -> list[TokenEvent]:
        try:
            out = [await asyncio.wait_for(self._events.get(), POLL_S)]
        except TimeoutError:
            return []
        while not self._events.empty():
            out.append(self._events.get_nowait())
        for event in out:
            if event.finished:
                self._tasks.pop(event.req_id, None)
        return out

    def abort(self, req_id: int) -> None:
        if req_id in self._tasks:
            self._tasks[req_id].cancel()

    def has_unfinished(self) -> bool:
        return bool(self._tasks) or not self._events.empty()

    def reset(self, keep_cache: bool = False) -> None:
        assert not self.has_unfinished(), "reset only between runs"
        self._cached = self._prompt = 0
        if not keep_cache:
            self.loop.run_until_complete(self._flush())

    async def _flush(self) -> None:
        for path in FLUSH_PATHS:
            async with self.session.post(self.url + path) as response:
                if response.status != 404:
                    response.raise_for_status()
                    return
        raise RuntimeError("the server has no way to empty its prefix cache")

    def stats(self) -> dict:
        return {"prefix_hit_rate": self._cached / self._prompt if self._prompt else 0.0,
                **self.loop.run_until_complete(self._server_stats())}

    async def _server_stats(self) -> dict:
        """token-tram's server also counts preemptions and held pages; the others have no /stats."""
        async with self.session.get(f"{self.url}/stats") as response:
            if response.status != 200:
                return {}
            stats = await response.json()
            return {key: stats[key] for key in ("preemptions", "leaked_pages") if key in stats}
