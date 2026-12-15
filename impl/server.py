"""An OpenAI-style HTTP server for the engine.

  python -m impl.server --model weights/Qwen3-0.6B --port 8000

  POST /v1/completions        prompt as a string or token ids; streaming or not
  GET  /v1/models, /health
  GET  /stats                 the engine's preemptions, held pages and prefix hit rate
  POST /reset_prefix_cache    forget cached prefixes

The engine runs in its own process (impl/worker.py). This process parses requests, tokenizes, hands
each request's events from the engine to its connection, and turns token ids into text. A client that
goes away has its request aborted.

Beyond OpenAI's fields: top_k, ignore_eos, and return_token_ids, which adds the token ids to each
reply. Refused: n other than 1, logprobs, stop, echo, suffix.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import multiprocessing as mp
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request as HttpRequest
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from impl.engine import SCHEDULES, Event, Request
from impl.tokenizer import Tokenizer
from impl.worker import run_engine

logger = logging.getLogger("token_tram.server")


class EngineProcess:
    """The engine process, and the events of each request on a queue of its own."""

    def __init__(self, options: dict):
        context = mp.get_context("spawn")  # CUDA cannot be used in a forked process
        self._conn, theirs = context.Pipe()
        self.process = context.Process(target=run_engine, args=(theirs, options), daemon=True)
        self.process.start()
        theirs.close()
        try:
            _, (self.max_seq_len, self.vocab_size) = self._conn.recv()
        except EOFError:
            raise RuntimeError("the engine process failed to start") from None
        self.alive = True
        self.queues: dict[str, asyncio.Queue] = {}
        self._replies: list[asyncio.Future] = []

    def listen(self, loop: asyncio.AbstractEventLoop) -> None:
        """Read the pipe on a thread of its own and hand what arrives to the event loop."""
        def read() -> None:
            while True:
                try:
                    message = self._conn.recv()
                except (EOFError, OSError):
                    break
                loop.call_soon_threadsafe(self._deliver, *message)
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._died)

        threading.Thread(target=read, daemon=True).start()

    def _deliver(self, kind: str, value) -> None:
        if kind == "reply":
            self._replies.pop(0).set_result(value)
            return
        for event in value:
            queue = self.queues.get(event.uid)
            if queue is not None:  # the client may have left
                queue.put_nowait(event)

    def _died(self) -> None:
        self.alive = False
        logger.error("the engine process has stopped")
        for uid, queue in self.queues.items():
            queue.put_nowait(Event("finish", uid, reason="error", error="the engine stopped"))
        for reply in self._replies:
            reply.set_exception(RuntimeError("the engine stopped"))
        self._replies.clear()

    def add(self, request: Request) -> asyncio.Queue:
        queue = self.queues[request.uid] = asyncio.Queue()
        self._conn.send(("add", request))
        return queue

    def end(self, uid: str, finished: bool) -> None:
        if self.queues.pop(uid, None) is not None and not finished and self.alive:
            self._conn.send(("abort", uid))

    async def ask(self, kind: str):
        reply = asyncio.get_running_loop().create_future()
        self._replies.append(reply)
        self._conn.send((kind, None))
        return await reply

    def stop(self) -> None:
        if self.process.is_alive():
            self._conn.send(("stop", None))
        self.process.join(timeout=10)
        if self.process.is_alive():
            self.process.terminate()


class StreamOptions(BaseModel):
    include_usage: bool = False


class CompletionRequest(BaseModel):
    """OpenAI's field names and defaults."""

    model: str = "token-tram"
    prompt: str | list[int]
    max_tokens: int = Field(default=16, ge=1)
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    seed: int = Field(default=0, ge=0, lt=2**63)
    stream: bool = False
    stream_options: StreamOptions | None = None
    ignore_eos: bool = False
    return_token_ids: bool = False
    n: int = 1
    logprobs: int | None = None
    stop: str | list[str] | None = None
    echo: bool = False
    suffix: str | None = None


def error(status: int, message: str) -> JSONResponse:
    kind = "invalid_request_error" if status < 500 else "server_error"
    return JSONResponse({"error": {"message": message, "type": kind, "param": None, "code": None}}, status)


async def replies(queue: asyncio.Queue) -> AsyncIterator[tuple[list[int], Event | None]]:
    """A request's tokens as they arrive, all that are waiting at once, and at the end its finish."""
    while True:
        events = [await queue.get()]
        while not queue.empty():
            events.append(queue.get_nowait())
        finish = events[-1] if events[-1].kind == "finish" else None
        yield [e.token for e in events if e.kind == "token"], finish
        if finish:
            return


def usage(prompt: int, completion: int, finish: Event) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": finish.cached}}


def create_app(engine: EngineProcess, tokenizer: Tokenizer) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        engine.listen(asyncio.get_running_loop())
        yield

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: HttpRequest, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0]
        return error(400, f"{'.'.join(str(x) for x in first['loc'][1:])}: {first['msg']}")

    @app.get("/health")
    async def health() -> Response:
        return Response(status_code=200 if engine.alive else 503)

    @app.get("/v1/models")
    async def models() -> dict:
        return {"object": "list", "data": [{"id": "token-tram", "object": "model", "owned_by": "token-tram"}]}

    @app.get("/stats")
    async def stats() -> dict:
        return await engine.ask("stats")

    @app.post("/reset_prefix_cache")
    async def reset_prefix_cache() -> Response:
        await engine.ask("flush")
        return Response(status_code=200)

    @app.post("/v1/completions", response_model=None)
    async def completions(http: HttpRequest, body: CompletionRequest):
        refused = [name for name, used in [("n", body.n != 1), ("logprobs", body.logprobs is not None),
                                           ("stop", bool(body.stop)), ("echo", body.echo),
                                           ("suffix", bool(body.suffix))] if used]
        if refused:
            return error(400, f"{refused[0]} is not supported")
        if not engine.alive:
            return error(503, "the engine stopped")
        ids = tokenizer.encode(body.prompt) if isinstance(body.prompt, str) else body.prompt
        uid = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        queue = engine.add(Request(uid, ids, body.max_tokens, body.temperature, body.top_k, body.top_p,
                                   body.seed, body.ignore_eos))
        stream = replies(queue)
        try:
            first = await anext(stream)  # a request the engine refuses is answered with an error status
        except asyncio.CancelledError:
            engine.end(uid, finished=False)
            raise
        if first[1] is not None and first[1].reason == "error":
            engine.end(uid, finished=True)
            return error(400 if engine.alive else 503, first[1].error)
        text = tokenizer.stream()

        def choice(tokens: list[int], finish: Event | None) -> dict:
            piece = text.push(tokens) + (text.finish() if finish else "")
            out = {"index": 0, "text": piece, "logprobs": None,
                   "finish_reason": finish.reason if finish else None}
            if body.return_token_ids:
                out["token_ids"] = tokens
            return out

        def reply(choices: list[dict], **extra) -> dict:
            return {"id": uid, "object": "text_completion", "created": created, "model": body.model,
                    "choices": choices, **extra}

        async def chunks() -> AsyncIterator[tuple[list[int], Event | None]]:
            yield first
            async for item in stream:
                yield item

        if body.stream:
            async def events() -> AsyncIterator[str]:
                count, finished = 0, False
                try:
                    async for tokens, finish in chunks():
                        count += len(tokens)
                        if finish is not None:
                            finished = True
                            if finish.reason == "error":
                                raise RuntimeError(finish.error)  # the status is sent: cut the stream
                        yield f"data: {json.dumps(reply([choice(tokens, finish)]))}\n\n"
                        if finish and body.stream_options and body.stream_options.include_usage:
                            yield f"data: {json.dumps(reply([], usage=usage(len(ids), count, finish)))}\n\n"
                    yield "data: [DONE]\n\n"
                finally:  # also reached when the client goes away
                    engine.end(uid, finished)

            return StreamingResponse(events(), media_type="text/event-stream")

        tokens, finish = list(first[0]), first[1]
        try:
            while finish is None:
                try:
                    more, finish = await asyncio.wait_for(anext(stream), 0.5)
                except TimeoutError:
                    if await http.is_disconnected():
                        return Response(status_code=499)
                    stream = replies(queue)  # the timeout closed the generator
                    continue
                tokens += more
        finally:
            engine.end(uid, finished=finish is not None)
        if finish.reason == "error":
            return error(500, finish.error)
        return reply([choice(tokens, finish)], usage=usage(len(ids), len(tokens), finish))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m impl.server", description=__doc__.splitlines()[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", default="weights/Qwen3-0.6B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None, help="cuda if available, else cpu")
    parser.add_argument("--max-batch", type=int, default=256, help="most requests running together")
    parser.add_argument("--kv-gib", type=float, default=8.0, help="GPU memory for the KV cache")
    parser.add_argument("--page-size", type=int, default=16, help="tokens per KV cache page")
    parser.add_argument("--max-seq-len", type=int, default=16384, help="longest prompt plus output accepted")
    parser.add_argument("--prefill-budget", type=int, default=512, help="prompt tokens prefilled per step")
    parser.add_argument("--schedule", choices=SCHEDULES, default="mixed")
    parser.add_argument("--no-overlap", action="store_true")
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--no-graphs", action="store_true", help="launch every kernel of every step")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import torch

    engine = EngineProcess({
        "model": args.model, "device": args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        "max_batch": args.max_batch, "kv_gib": args.kv_gib, "page_size": args.page_size,
        "max_seq_len": args.max_seq_len, "prefill_budget": args.prefill_budget, "schedule": args.schedule,
        "prefix_cache": not args.no_prefix_cache, "overlap": not args.no_overlap, "graphs": not args.no_graphs})
    try:
        uvicorn.run(create_app(engine, Tokenizer(args.model)), host=args.host, port=args.port,
                    log_level="warning", access_log=False)
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
