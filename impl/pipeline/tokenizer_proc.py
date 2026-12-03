"""Tokenizer process: text (or chat messages) -> token ids, then on to the engine.

Sockets (ZMQ):
  tokenize  PULL, bind     <- frontend (Tokenize)
  requests  PUSH, connect  -> engine (Request)
  events    PUSH, connect  -> detokenizer (Event, used only for tokenizer errors)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import zmq

from impl.pipeline.messages import Event, Request, Tokenize


def run_tokenizer(tokenizer, addrs: dict[str, str], on_ready: Callable[[], None] | None = None) -> None:
    ctx = zmq.Context()
    inbound = ctx.socket(zmq.PULL)
    inbound.bind(addrs["tokenize"])
    to_engine = ctx.socket(zmq.PUSH)
    to_engine.connect(addrs["requests"])
    to_detok = ctx.socket(zmq.PUSH)
    to_detok.connect(addrs["events"])
    if on_ready is not None:
        on_ready()
    try:
        while True:
            msg: Tokenize = inbound.recv_pyobj()
            try:
                ids = _encode(tokenizer, msg)
                if not ids:
                    raise ValueError("prompt encodes to zero tokens")
            except Exception as exc:
                to_detok.send_pyobj(Event("finish", msg.uid, reason="error", error=str(exc)))
                continue
            to_engine.send_pyobj(Request(msg.uid, ids, msg.max_new_tokens, msg.sampling,
                                         msg.ignore_eos, msg.text_mode))
    finally:
        for sock in (inbound, to_engine, to_detok):
            sock.close(linger=0)
        ctx.term()


def _encode(tokenizer, msg: Tokenize) -> Sequence[int]:
    if msg.chat is not None:
        return tokenizer.encode_chat(msg.chat)
    if isinstance(msg.prompt, str):
        return tokenizer.encode(msg.prompt)
    return list(msg.prompt)
