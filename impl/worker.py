"""The engine in its own process: it takes requests and aborts from a pipe, steps the engine while
there is work, and sends back the events of each step.

The server (impl/server.py) keeps the HTTP side, tokenizing and detokenizing in its process, so none
of that holds the interpreter while the engine launches a step.
"""

from __future__ import annotations

import logging
from multiprocessing.connection import Connection

from impl.engine import engine_for_memory
from impl.loader import load_model


def run_engine(conn: Connection, options: dict) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    model = load_model(options.pop("model"), device=options["device"])
    engine = engine_for_memory(model, **options)
    conn.send(("ready", (engine.max_seq_len, model.config.vocab_size)))
    while True:
        # take everything that has arrived; with nothing to do, wait for something
        while conn.poll() or not engine.has_unfinished():
            kind, value = conn.recv()
            if kind == "add":
                engine.add_request(value)
            elif kind == "abort":
                engine.abort(value)
            elif kind == "flush":
                engine.flush_prefix_cache()
                conn.send(("reply", None))
            elif kind == "stats":
                conn.send(("reply", engine.stats()))
            else:  # stop
                return
        events = engine.step()
        if events:
            conn.send(("events", events))
