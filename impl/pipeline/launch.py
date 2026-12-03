"""Starting the pipeline: addresses, and the engine, tokenizer and detokenizer processes.

The frontend (HTTP) runs in the caller's process. Processes use the "spawn" start method,
so CUDA is initialized only in the engine process.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import shutil
import tempfile
import time
from typing import Any

from impl.engine import kv_bytes_per_token
from impl.pipeline.detokenizer import run_detokenizer
from impl.pipeline.engine import run_engine
from impl.pipeline.tokenizer_proc import run_tokenizer

ADDRESS_NAMES = ("tokenize", "requests", "control", "events", "frontend")


def setup_logging() -> None:
    """Log to stderr with timestamps. Each process calls this, since spawned children start fresh."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def make_addresses() -> dict[str, str]:
    # ipc sockets are files; keep the directory short (macOS limits socket paths to ~104 bytes).
    base = tempfile.mkdtemp(prefix="tt-", dir="/tmp")
    return {name: f"ipc://{base}/{name}" for name in ADDRESS_NAMES}


def _engine_main(model_path, device, eos, addrs, max_queue, buffer_tokens, stall_timeout_s,
                 max_batch, kv_budget_bytes, prefill_token_budget, overlap, paged_kv, page_size,
                 optimistic_admission, prefix_cache, schedule, conn):
    setup_logging()
    from impl.loader import load_model

    start = time.perf_counter()
    model = load_model(model_path, device=device)
    load_s = time.perf_counter() - start
    run_engine(model, device, eos, addrs, max_queue, buffer_tokens, stall_timeout_s,
               max_batch, kv_budget_bytes, kv_bytes_per_token(model),
               prefill_token_budget=prefill_token_budget, overlap=overlap, paged_kv=paged_kv, page_size=page_size,
               optimistic_admission=optimistic_admission, prefix_cache=prefix_cache,
               max_seq_len=model.config.max_position_embeddings, control_conn=conn, schedule=schedule,
               on_ready=lambda: conn.send(("ready", load_s)))  # after the KV pool exists


def _tokenizer_main(model_path, addrs, ready):
    from impl.tokenizer import Tokenizer

    run_tokenizer(Tokenizer(model_path), addrs, on_ready=ready.set)


def _detokenizer_main(model_path, addrs, ready):
    from impl.tokenizer import Tokenizer

    run_detokenizer(Tokenizer(model_path), addrs, on_ready=ready.set)


class Pipeline:
    """The three child processes, plus a control channel to the engine."""

    def __init__(self, model_path: str, device: str, eos_token_ids, max_queue: int,
                 buffer_tokens: int, stall_timeout_s: float, max_batch: int, kv_budget_bytes: int,
                 prefill_token_budget: int = 1024, overlap: bool = True,
                 paged_kv: bool = True, page_size: int = 16, optimistic_admission: bool = True,
                 prefix_cache: bool = False, schedule: str = "prefill-first"):
        self.addrs = make_addresses()
        ctx = mp.get_context("spawn")
        self._control, self._child_conn = ctx.Pipe()
        self._ready = [ctx.Event(), ctx.Event()]  # tokenizer, detokenizer
        self._procs = [
            ctx.Process(target=_engine_main, daemon=True, args=(
                model_path, device, tuple(eos_token_ids), self.addrs, max_queue,
                buffer_tokens, stall_timeout_s, max_batch, kv_budget_bytes,
                prefill_token_budget, overlap, paged_kv, page_size, optimistic_admission, prefix_cache, schedule, self._child_conn)),
            ctx.Process(target=_tokenizer_main, args=(model_path, self.addrs, self._ready[0]), daemon=True),
            ctx.Process(target=_detokenizer_main, args=(model_path, self.addrs, self._ready[1]), daemon=True),
        ]

    def start(self) -> float:
        """Start the processes and wait until all three can take work. Returns the engine's model
        load time in seconds. Raises if one of them exits first."""
        for proc in self._procs:
            proc.start()
        self._wait_for(lambda: self._control.poll(0.2))
        tag, load_s = self._control.recv()
        assert tag == "ready", tag
        for ready in self._ready:
            self._wait_for(lambda: ready.wait(0.2))
        return load_s

    def _wait_for(self, happened) -> None:
        while not happened():
            if not self.alive():
                self.stop()
                raise RuntimeError("a pipeline process exited during start-up; see its log above")

    def alive(self) -> bool:
        return all(proc.is_alive() for proc in self._procs)

    def call(self, *cmd: Any):
        """Run one control command in the engine (only while the engine is idle)."""
        self._control.send(cmd)
        reply = self._control.recv()
        if isinstance(reply, Exception):
            raise reply
        return reply

    def stop(self) -> None:
        for proc in self._procs:
            proc.terminate()
        for proc in self._procs:
            proc.join(timeout=5)
        shutil.rmtree(self.addrs["frontend"].removeprefix("ipc://").rsplit("/", 1)[0], ignore_errors=True)
