"""Engine process: owns the model and connects the engine core (impl/engine.py) to the sockets.

Sockets (ZMQ):
  requests  PULL, bind     <- tokenizer (Request)
  control   PULL, bind     <- frontend (Ack, Abort)
  events    PUSH, connect  -> detokenizer (Event)

control_conn (a multiprocessing connection) lets the parent ask for peak memory, direct generation
for correctness checks, step statistics ("stats" returns them, "reset_stats" clears them), and
"clear_prefix", which empties the prefix cache. It is served only when nothing is running.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from multiprocessing.connection import Connection

import torch
import zmq
from torch import nn

from impl.engine import Engine
from impl.pipeline.messages import Abort, Ack, Request

logger = logging.getLogger("token_tram.engine")


def run_engine(
    model: nn.Module,
    device: str,
    eos_token_ids: Sequence[int],
    addrs: dict[str, str],
    max_queue: int,
    buffer_tokens: int,
    stall_timeout_s: float,
    max_batch: int,
    kv_budget_bytes: int,
    kv_bytes_per_token: int,
    prefill_token_budget: int = 1024,
    overlap: bool = True,
    max_seq_len: int | None = None,
    paged_kv: bool = True,
    page_size: int = 16,
    optimistic_admission: bool = True,
    prefix_cache: bool = False,
    control_conn: Connection | None = None,
    on_ready: Callable[[], None] | None = None,
    schedule: str = "prefill-first",
) -> None:
    engine = Engine(
        model, device, eos_token_ids, max_batch=max_batch, kv_budget_bytes=kv_budget_bytes,
        kv_bytes_per_token=kv_bytes_per_token, max_queue=max_queue, buffer_tokens=buffer_tokens,
        stall_timeout_s=stall_timeout_s, prefill_token_budget=prefill_token_budget, overlap=overlap,
        max_seq_len=max_seq_len, paged_kv=paged_kv, page_size=page_size,
        optimistic_admission=optimistic_admission, prefix_cache=prefix_cache, schedule=schedule,
    )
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

    if on_ready is not None:
        on_ready()

    def handle(msg) -> None:
        if isinstance(msg, Request):
            engine.add_request(msg)
        elif isinstance(msg, Ack):
            engine.ack(msg.uid, msg.n)
        elif isinstance(msg, Abort):
            engine.abort(msg.uid)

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

    def handle_control() -> None:
        name, *args = control_conn.recv()
        cuda = device == "cuda"
        reply = None
        if name == "peak":
            reply = torch.cuda.max_memory_allocated() if cuda else None
        elif name == "reset_peak":
            if cuda:
                torch.cuda.reset_peak_memory_stats()
        elif name == "empty_cache":
            if cuda:
                torch.cuda.empty_cache()
        elif name == "direct":  # ("direct", token_ids, n): greedy, no scheduler involved
            reply = engine.direct(*args)
        elif name == "stats":
            reply = engine.stats.snapshot()
        elif name == "clear_prefix":
            engine.clear_prefix()
        elif name == "reset_stats":
            engine.stats.reset()
        else:
            reply = ValueError(f"unknown control command {name!r}")
        control_conn.send(reply)

    try:
        while True:
            drain(0)
            if control_conn is not None and engine.idle and control_conn.poll():
                try:
                    handle_control()
                except EOFError:  # the other end closed: keep serving without it
                    control_conn = None
                continue
            for event in engine.step():
                events.send_pyobj(event)
            if not engine.progressed:
                drain(50)  # nothing ran: wait for an ack, a request or an abort
    except BaseException:
        logger.exception("engine loop stopped")  # the reason for a dead engine
        raise
    finally:
        for sock in (requests, control, events):
            sock.close(linger=0)
        ctx.term()
