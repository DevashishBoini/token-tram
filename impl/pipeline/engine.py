"""Engine process: owns the model. FIFO queue, one request at a time, no scheduler.

Sockets (ZMQ):
  requests  PULL, bind     <- tokenizer (Request)
  control   PULL, bind     <- frontend (Ack, Abort)
  events    PUSH, connect  -> detokenizer (Event)

Credits: a request gets buffer_tokens credits. Each token it sends costs one credit,
and each Ack from the frontend (the client read a token) returns one. With no credits
the engine waits, so the frontend's unread tokens stay bounded. If no Ack arrives for
stall_timeout_s, the request is cancelled.

control_conn (a multiprocessing connection) is for the benchmark: peak memory, and
direct generation for correctness checks. It is served only while the engine is idle.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Sequence
from multiprocessing.connection import Connection

import torch
import zmq
from torch import nn

from impl.generate import generate
from impl.pipeline.messages import Abort, Ack, Event, Request


class _Stop(Exception):
    """Raised inside generation to end it early (cancelled or stalled)."""


class _Job:
    def __init__(self, request: Request, enqueued_at: float, credits: int):
        self.request = request
        self.enqueued_at = enqueued_at
        self.credits = credits
        self.cancel_event = threading.Event()  # generate() checks it before each step
        self.error = ""
        self.count = 0
        self.last: int | None = None

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()


def run_engine(
    model: nn.Module,
    device: str,
    eos_token_ids: Sequence[int],
    addrs: dict[str, str],
    max_queue: int,
    buffer_tokens: int,
    stall_timeout_s: float,
    control_conn: Connection | None = None,
) -> None:
    ctx = zmq.Context()
    requests = ctx.socket(zmq.PULL)
    requests.bind(addrs["requests"])
    control = ctx.socket(zmq.PULL)
    control.bind(addrs["control"])
    events = ctx.socket(zmq.PUSH)
    events.connect(addrs["events"])
    poller = zmq.Poller()
    poller.register(requests, zmq.POLLIN)
    poller.register(control, zmq.POLLIN)

    eos = tuple(eos_token_ids)
    waiting: deque[_Job] = deque()  # FIFO: arrival order
    jobs: dict[str, _Job] = {}  # live requests by uid
    aborted: set[str] = set()  # aborts that arrived before their request did

    def handle(msg) -> None:
        if isinstance(msg, Request):
            if msg.uid in aborted:
                aborted.discard(msg.uid)
                return
            if len(waiting) >= max_queue:
                events.send_pyobj(Event("rejected", msg.uid))
                return
            job = _Job(msg, time.perf_counter(), buffer_tokens)
            waiting.append(job)
            jobs[msg.uid] = job
        elif isinstance(msg, Ack):
            job = jobs.get(msg.uid)
            if job is not None:
                job.credits += msg.n
        elif isinstance(msg, Abort):
            job = jobs.get(msg.uid)
            if job is None:
                aborted.add(msg.uid)
            else:
                job.cancel_event.set()
                if job in waiting:
                    waiting.remove(job)
                    jobs.pop(msg.uid, None)

    def drain(timeout_ms: int) -> None:
        """Handle all messages that are waiting. Blocks up to timeout_ms if none are."""
        ready = dict(poller.poll(timeout_ms))
        for sock in (requests, control):
            if sock in ready:
                while True:
                    try:
                        handle(sock.recv_pyobj(zmq.NOBLOCK))
                    except zmq.Again:
                        break

    def run_job(job: _Job) -> None:
        req = job.request
        started = time.perf_counter()
        events.send_pyobj(Event("started", req.uid, text_mode=req.text_mode,
                                queue_wait_ms=(started - job.enqueued_at) * 1000))

        def on_token(token: int) -> None:
            drain(0)
            waited = 0.0
            while job.credits <= 0 and not job.cancelled:
                drain(100)
                waited += 0.1
                if waited >= stall_timeout_s:
                    job.error = f"client read nothing for {stall_timeout_s:g} s"
                    job.cancel_event.set()
            if job.cancelled:
                raise _Stop()
            job.credits -= 1
            job.count += 1
            job.last = token
            events.send_pyobj(Event("token", req.uid, token=token))

        try:
            generate(
                model,
                torch.tensor([req.input_ids], device=device),
                req.max_new_tokens,
                temperature=req.sampling["temperature"],
                top_k=req.sampling["top_k"],
                top_p=req.sampling["top_p"],
                seed=req.sampling["seed"],
                eos_token_ids=() if req.ignore_eos else eos,
                on_token=on_token,
                cancel=job.cancel_event,
            )
        except _Stop:
            pass
        except Exception as exc:
            job.error = str(exc)

        if job.error:
            reason = "error"
        elif job.cancelled:
            reason = "cancelled"
        elif not req.ignore_eos and job.last is not None and job.last in eos:
            reason = "stop"
        else:
            reason = "length"
        events.send_pyobj(Event("finish", req.uid, reason=reason, error=job.error,
                                prompt_tokens=len(req.input_ids), completion_tokens=job.count))
        jobs.pop(req.uid, None)

    def handle_control() -> None:
        cmd = control_conn.recv()
        name = cmd[0]
        cuda = device == "cuda"
        if name == "peak":
            reply = torch.cuda.max_memory_allocated() if cuda else None
        elif name == "reset_peak":
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            reply = None
        elif name == "empty_cache":
            if cuda:
                torch.cuda.empty_cache()
            reply = None
        elif name == "direct":  # cmd = ("direct", token_ids, n): greedy, no server involved
            reply = generate(model, torch.tensor([cmd[1]], device=device), cmd[2], eos_token_ids=())
        else:
            reply = ValueError(f"unknown control command {name!r}")
        control_conn.send(reply)

    try:
        while True:
            drain(0)
            if control_conn is not None and control_conn.poll():
                handle_control()
            elif waiting:
                run_job(waiting.popleft())
            else:
                drain(50)
    finally:
        for sock in (requests, control, events):
            sock.close(linger=0)
        ctx.term()
