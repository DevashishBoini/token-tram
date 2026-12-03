"""Detokenizer process: token ids -> text deltas, per request.

Sockets (ZMQ):
  events    PULL, bind     <- engine and tokenizer (Event)
  frontend  PUSH, connect  -> frontend (Event, with text filled in)

Each text-mode request gets its own StreamDetokenizer, created at "started" and
dropped at "finish". Non-text requests pass token ids through unchanged.
"""

from __future__ import annotations

from collections.abc import Callable

import zmq

from impl.pipeline.messages import Event
from impl.tokenizer import StreamDetokenizer


def run_detokenizer(tokenizer, addrs: dict[str, str], on_ready: Callable[[], None] | None = None) -> None:
    ctx = zmq.Context()
    inbound = ctx.socket(zmq.PULL)
    inbound.bind(addrs["events"])
    to_frontend = ctx.socket(zmq.PUSH)
    to_frontend.connect(addrs["frontend"])
    if on_ready is not None:
        on_ready()
    states: dict[str, StreamDetokenizer | None] = {}
    try:
        while True:
            ev: Event = inbound.recv_pyobj()
            if ev.kind == "started":
                states[ev.uid] = StreamDetokenizer(tokenizer) if ev.text_mode else None
            elif ev.kind == "token":
                detok = states.get(ev.uid)
                if detok is not None:
                    ev.text = detok.push(ev.token)
            elif ev.kind == "finish":
                detok = states.pop(ev.uid, None)
                if detok is not None:
                    ev.text = detok.finish()
            to_frontend.send_pyobj(ev)  # started, rejected and token events are forwarded as they are
    finally:
        for sock in (inbound, to_frontend):
            sock.close(linger=0)
        ctx.term()
