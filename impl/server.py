"""HTTP frontend: the main process. Routes, OpenAI-style shapes, and the reply dispatcher.

  POST /v1/completions        OpenAI text completions (prompt string or token list -> text)
  POST /v1/chat/completions   OpenAI chat completions (messages -> assistant text)
  POST /generate              token ids in, token ids out
  GET  /v1/models             the served model's name
  GET  /health                200 while every pipeline process is alive, else 503

OpenAI compatibility: request and response shapes, object names, finish_reason,
usage, SSE streaming ("data: {...}" lines ending with "data: [DONE]"), and
OpenAI-style 400 errors. Defaults follow OpenAI (temperature 1.0, max_tokens 16).
Not supported (400): n != 1, logprobs. Other OpenAI fields are accepted and ignored.
Extensions: top_k and ignore_eos.

Pipeline (see impl/pipeline/):
  frontend -> tokenizer -> engine -> detokenizer -> frontend

Replies are dispatched through one shared listener:
  - one shared listener takes every reply from the detokenizer (ZMQ) and appends it
    to ack_map[uid], then sets event_map[uid];
  - each request waits on its event, clears it, swaps its list for an empty one, and
    yields what it took;
  - after the client reads a token, the frontend sends Ack(uid) to the engine, which
    returns one credit. This bounds how many unread tokens exist end to end.
If the client leaves before the request ends, queued or running, Abort(uid) goes to the engine.
If a pipeline process exits, waiting requests end with an error instead of hanging.

Streams: the last token's chunk carries finish_reason. With stream_options.include_usage, usage
follows in a chunk of its own with empty choices, as in the OpenAI API.

Response headers: X-Request-Id (the uid, also in the response id) and X-Queue-Wait-Ms.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import zmq
import zmq.asyncio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from impl.pipeline.messages import Abort, Ack, Event, Tokenize

logger = logging.getLogger("token_tram.frontend")

MODEL_NAME = "token-tram"
SEED_RANGE = {"ge": -(2**63), "le": 2**63 - 1}  # what a torch generator accepts
POLL_S = 0.5  # how often a waiting request checks for a dead pipeline or a departed client


class TokenRequest(BaseModel):
    """/generate: token ids in, token ids out. Sampling defaults to greedy."""

    input_ids: list[int] = Field(min_length=1)
    max_new_tokens: int = Field(ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_k: int = Field(default=0, ge=0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int = Field(default=0, **SEED_RANGE)
    ignore_eos: bool = False


class StreamOptions(BaseModel):
    include_usage: bool = False


class CompletionRequest(BaseModel):
    """/v1/completions with OpenAI field names and defaults."""

    model: str = MODEL_NAME
    prompt: str | list[int]
    max_tokens: int = Field(default=16, ge=1)
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    n: int = 1
    stream: bool = False
    logprobs: int | None = None
    stream_options: StreamOptions | None = None
    seed: int = Field(default=0, **SEED_RANGE)
    top_k: int = Field(default=0, ge=0)  # extension
    ignore_eos: bool = False  # extension


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    """/v1/chat/completions with OpenAI field names and defaults."""

    model: str = MODEL_NAME
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int = Field(default=16, ge=1)
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    n: int = 1
    stream: bool = False
    stream_options: StreamOptions | None = None
    seed: int = Field(default=0, **SEED_RANGE)
    top_k: int = Field(default=0, ge=0)  # extension
    ignore_eos: bool = False  # extension


class Frontend:
    """Owns the ZMQ sockets to the other processes, and the reply buffers (ack_map, event_map)."""

    def __init__(self, addrs: dict[str, str], alive: Callable[[], bool] | None = None):
        self.addrs = addrs
        self.alive = alive or (lambda: True)  # are the other pipeline processes still there
        self.ack_map: dict[str, list[Event]] = {}  # uid -> replies not yet taken
        self.event_map: dict[str, asyncio.Event] = {}  # uid -> "new replies arrived"
        self.ctx: zmq.asyncio.Context | None = None
        self.inbound = None  # PULL: replies from the detokenizer
        self.to_tokenizer = None  # PUSH: Tokenize
        self.to_engine = None  # PUSH: Ack, Abort
        self._listener: asyncio.Task | None = None

    async def start(self) -> None:
        self.ctx = zmq.asyncio.Context()
        self.inbound = self.ctx.socket(zmq.PULL)
        self.inbound.bind(self.addrs["frontend"])
        self.to_tokenizer = self.ctx.socket(zmq.PUSH)
        self.to_tokenizer.connect(self.addrs["tokenize"])
        self.to_engine = self.ctx.socket(zmq.PUSH)
        self.to_engine.connect(self.addrs["control"])
        self._listener = asyncio.create_task(self._listen())

    async def stop(self) -> None:
        self._listener.cancel()
        try:
            await self._listener
        except asyncio.CancelledError:
            pass
        for sock in (self.inbound, self.to_tokenizer, self.to_engine):
            sock.close(linger=0)
        self.ctx.term()

    async def _listen(self) -> None:
        """The one shared listener: every reply from the detokenizer goes through here."""
        while True:
            ev: Event = await self.inbound.recv_pyobj()
            buffer = self.ack_map.get(ev.uid)
            if buffer is None:
                continue  # the client already left; drop the reply
            buffer.append(ev)
            self.event_map[ev.uid].set()

    def new_user(self, uid: str) -> None:
        self.ack_map[uid] = []
        self.event_map[uid] = asyncio.Event()

    def end_user(self, uid: str) -> None:
        self.ack_map.pop(uid, None)
        self.event_map.pop(uid, None)

    async def _take_batch(self, uid: str) -> list[Event]:
        """Wait until replies arrive, then take them all: wait, clear, swap."""
        event = self.event_map[uid]
        while not event.is_set():
            try:
                await asyncio.wait_for(event.wait(), POLL_S)
            except asyncio.TimeoutError:
                if not self.alive():
                    return [Event("finish", uid, reason="unavailable", error="a pipeline process has exited")]
        event.clear()
        batch = self.ack_map[uid]
        self.ack_map[uid] = []
        return batch

    async def replies(self, uid: str) -> AsyncIterator[Event]:
        """Yield the request's replies in order. A token is acked to the engine once the
        reader has taken it. Ends after the finish event."""
        while True:
            for ev in await self._take_batch(uid):
                if ev.kind == "rejected":
                    logger.warning("request %s rejected: the engine queue is full", uid)
                elif ev.kind == "finish" and ev.error:
                    logger.error("request %s ended with an error: %s (reason %s)", uid, ev.error, ev.reason)
                yield ev
                if ev.kind == "token":
                    await self.to_engine.send_pyobj(Ack(uid, 1))
                if ev.kind == "finish":
                    return

    async def open(self, msg: Tokenize,
                   request: Request | None = None) -> tuple[Event, AsyncIterator[Event]] | None:
        """Send a request and wait for its first reply: started (queue wait known), rejected, or
        a finish with an error. Returns None if the client left while the request was queued."""
        self.new_user(msg.uid)
        await self.to_tokenizer.send_pyobj(msg)
        gen = self.replies(msg.uid)
        first = asyncio.ensure_future(gen.__anext__())
        answered = False
        try:
            while True:
                done, _ = await asyncio.wait({first}, timeout=POLL_S)
                if done:
                    answered = True
                    return first.result(), gen
                if request is not None and await request.is_disconnected():
                    return None
        finally:
            if not answered:
                first.cancel()
                logger.info("request %s: the client left while it was queued; aborting it", msg.uid)
                await self.to_engine.send_pyobj(Abort(msg.uid))
                self.end_user(msg.uid)

    async def guarded(self, uid: str, first: Event, gen: AsyncIterator[Event],
                      request: Request | None) -> AsyncIterator[Event]:
        """All replies of a request. If the reader leaves before the finish, abort in the engine."""
        finished = first.kind == "finish"
        try:
            yield first
            if not finished:
                async for ev in gen:
                    yield ev
                    if ev.kind == "finish":
                        finished = True
                    elif request is not None and await request.is_disconnected():
                        return
        finally:
            if not finished:
                logger.info("request %s: the client left before the end; aborting it", uid)
                await self.to_engine.send_pyobj(Abort(uid))
            self.end_user(uid)


def _busy() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"error": {"message": "server busy: request queue is full", "type": "server_error",
                           "param": None, "code": None}},
        headers={"Retry-After": "1"},
    )


def _error(message: str, param: str | None = None) -> dict:
    return {"error": {"message": message, "type": "invalid_request_error", "param": param, "code": None}}


def _bad_request(message: str, param: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=400, content=_error(message, param))


def _usage(finish: Event) -> dict:
    return {
        "prompt_tokens": finish.prompt_tokens,
        "completion_tokens": finish.completion_tokens,
        "total_tokens": finish.prompt_tokens + finish.completion_tokens,
    }


def _gone() -> JSONResponse:
    """For a client that already left: nobody reads this."""
    return JSONResponse(status_code=499, content=_error("client closed the request"))


async def _with_last_token_merged(events: AsyncIterator[Event]) -> AsyncIterator[Event]:
    """The engine marks the token that ends a request. Fold the finish event that follows into it,
    so a stream's last chunk carries both the token and finish_reason."""
    last: Event | None = None
    async for ev in events:
        if ev.kind == "token" and ev.reason:
            last = ev
        elif ev.kind == "finish" and last is not None:
            ev.text, ev.token = last.text + ev.text, last.token
            yield ev
        elif ev.kind != "started":
            yield ev


def _headers(uid: str, started: Event) -> dict[str, str]:
    return {"X-Request-Id": uid, "X-Queue-Wait-Ms": f"{started.queue_wait_ms:.3f}"}


def _sse(obj: dict) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode()


def _sampling(body: Any) -> dict:
    return {"temperature": body.temperature, "top_k": body.top_k, "top_p": body.top_p, "seed": body.seed}


async def _first_failure(frontend: Frontend, uid: str, first: Event) -> JSONResponse | None:
    """The 503 or 400 response for a request that ended before it started, else None."""
    if first.kind == "rejected":
        frontend.end_user(uid)
        return _busy()
    if first.kind == "finish":  # refused by the tokenizer or the engine, or the pipeline is gone
        frontend.end_user(uid)
        if first.reason == "unavailable":
            return JSONResponse(status_code=503, content=_error(first.error))
        return _bad_request(first.error or "request failed")
    return None


def create_app(addrs: dict[str, str], alive: Callable[[], bool] | None = None,
               model_name: str = MODEL_NAME) -> FastAPI:
    frontend = Frontend(addrs, alive)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await frontend.start()
        try:
            yield
        finally:
            await frontend.stop()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def _invalid(_request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0]
        param = str(first["loc"][-1]) if first.get("loc") else None
        return _bad_request(f"{param}: {first['msg']}" if param else first["msg"], param)

    @app.get("/health")
    async def health():
        if not frontend.alive():
            return JSONResponse(status_code=503, content=_error("a pipeline process has exited"))
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "root": model_name}]}

    # ----- token-id API -----

    @app.post("/generate")
    async def generate_tokens(request: Request, body: TokenRequest):
        uid = uuid.uuid4().hex
        msg = Tokenize(uid, body.input_ids, None, body.max_new_tokens, _sampling(body),
                       body.ignore_eos, text_mode=False)
        opened = await frontend.open(msg, request)
        if opened is None:
            return _gone()
        first, gen = opened
        failed = await _first_failure(frontend, uid, first)
        if failed is not None:
            return failed

        async def lines() -> AsyncIterator[bytes]:
            async for ev in frontend.guarded(uid, first, gen, request):
                if ev.kind == "token":
                    yield (json.dumps({"token": ev.token}) + "\n").encode()
                elif ev.kind == "finish" and ev.error:
                    raise RuntimeError(ev.error)  # the 200 status is already sent; cut the stream

        return StreamingResponse(lines(), media_type="application/x-ndjson", headers=_headers(uid, first))

    # ----- OpenAI text completions -----

    @app.post("/v1/completions", response_model=None)
    async def completions(request: Request, body: CompletionRequest):
        if body.n != 1:
            return _bad_request("only n=1 is supported", "n")
        if body.logprobs is not None:
            return _bad_request("logprobs is not supported", "logprobs")
        uid = uuid.uuid4().hex
        msg = Tokenize(uid, body.prompt, None, body.max_tokens, _sampling(body), body.ignore_eos,
                       text_mode=True)
        opened = await frontend.open(msg, request)
        if opened is None:
            return _gone()
        first, gen = opened
        failed = await _first_failure(frontend, uid, first)
        if failed is not None:
            return failed
        headers = _headers(uid, first)
        rid, created = f"cmpl-{uid}", int(time.time())

        def chunk(text: str, finish: str | None, usage: dict | None = None) -> dict:
            out = {
                "id": rid, "object": "text_completion", "created": created, "model": body.model,
                "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish}],
            }
            if usage is not None:
                out["usage"] = usage
            return out

        if body.stream:
            separate_usage = bool(body.stream_options and body.stream_options.include_usage)

            async def events() -> AsyncIterator[bytes]:
                async for ev in _with_last_token_merged(frontend.guarded(uid, first, gen, request)):
                    if ev.kind == "token":
                        yield _sse(chunk(ev.text, None))
                    elif ev.kind == "finish":
                        if ev.error:
                            raise RuntimeError(ev.error)
                        yield _sse(chunk(ev.text, ev.reason, None if separate_usage else _usage(ev)))
                        if separate_usage:
                            yield _sse({**chunk("", None, _usage(ev)), "choices": []})
                yield b"data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream", headers=headers)

        text, finish = await _collect(frontend, uid, first, gen, request)
        if isinstance(finish, str):  # an error message
            return JSONResponse(status_code=500, content=_error(finish))
        return JSONResponse(chunk(text, finish.reason, _usage(finish)), headers=headers)

    # ----- OpenAI chat completions -----

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: Request, body: ChatCompletionRequest):
        if body.n != 1:
            return _bad_request("only n=1 is supported", "n")
        uid = uuid.uuid4().hex
        msg = Tokenize(uid, None, [m.model_dump() for m in body.messages], body.max_tokens,
                       _sampling(body), body.ignore_eos, text_mode=True)
        opened = await frontend.open(msg, request)
        if opened is None:
            return _gone()
        first, gen = opened
        failed = await _first_failure(frontend, uid, first)
        if failed is not None:
            return failed
        headers = _headers(uid, first)
        rid, created = f"chatcmpl-{uid}", int(time.time())

        def chunk(delta: dict, finish: str | None, usage: dict | None = None) -> dict:
            out = {
                "id": rid, "object": "chat.completion.chunk", "created": created, "model": body.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            if usage is not None:
                out["usage"] = usage
            return out

        if body.stream:
            separate_usage = bool(body.stream_options and body.stream_options.include_usage)

            async def events() -> AsyncIterator[bytes]:
                yield _sse(chunk({"role": "assistant", "content": ""}, None))
                async for ev in _with_last_token_merged(frontend.guarded(uid, first, gen, request)):
                    if ev.kind == "token":
                        yield _sse(chunk({"content": ev.text}, None))
                    elif ev.kind == "finish":
                        if ev.error:
                            raise RuntimeError(ev.error)
                        yield _sse(chunk({"content": ev.text}, ev.reason, None if separate_usage else _usage(ev)))
                        if separate_usage:
                            yield _sse({**chunk({}, None, _usage(ev)), "choices": []})
                yield b"data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream", headers=headers)

        text, finish = await _collect(frontend, uid, first, gen, request)
        if isinstance(finish, str):
            return JSONResponse(status_code=500, content=_error(finish))
        return JSONResponse({
            "id": rid, "object": "chat.completion", "created": created, "model": body.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": finish.reason}],
            "usage": _usage(finish),
        }, headers=headers)

    return app


async def _collect(frontend: Frontend, uid: str, first: Event, gen, request: Request):
    """Read a whole request. Returns (text, finish event), or (text, error message)."""
    parts: list[str] = []
    finish: Event | None = None
    async for ev in frontend.guarded(uid, first, gen, request):
        parts.append(ev.text)
        if ev.kind == "finish":
            finish = ev
    if finish is None:
        return "".join(parts), "request ended without a finish event"
    if finish.error:
        return "".join(parts), finish.error
    return "".join(parts), finish
