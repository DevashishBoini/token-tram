"""Starting the pipeline: addresses, and the engine, tokenizer and detokenizer processes.

The frontend (HTTP) runs in the caller's process. Processes use the "spawn" start method,
so CUDA is initialized only in the engine process.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import tempfile
import time
from typing import Any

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
                 optimistic_admission, prefix_cache, conn):
    setup_logging()
    from impl.loader import load_model

    start = time.perf_counter()
    model = load_model(model_path, device=device)
    conn.send(("ready", time.perf_counter() - start))
    cfg = model.config
    elem = next(model.parameters()).element_size()
    # K and V, for every layer and every stored KV head: what one token costs in the cache.
    kv_bytes_per_token = 2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * elem
    run_engine(model, device, eos, addrs, max_queue, buffer_tokens, stall_timeout_s,
               max_batch, kv_budget_bytes, kv_bytes_per_token,
               prefill_token_budget=prefill_token_budget, overlap=overlap, paged_kv=paged_kv, page_size=page_size,
               optimistic_admission=optimistic_admission, prefix_cache=prefix_cache,
               max_seq_len=cfg.max_position_embeddings, control_conn=conn)


def _tokenizer_main(model_path, addrs):
    from impl.tokenizer import Tokenizer

    run_tokenizer(Tokenizer(model_path), addrs)


def _detokenizer_main(model_path, addrs):
    from impl.tokenizer import Tokenizer

    run_detokenizer(Tokenizer(model_path), addrs)


class Pipeline:
    """The three child processes, plus a control channel to the engine (benchmark only)."""

    def __init__(self, model_path: str, device: str, eos_token_ids, max_queue: int,
                 buffer_tokens: int, stall_timeout_s: float, max_batch: int, kv_budget_bytes: int,
                 prefill_token_budget: int = 1024, overlap: bool = True,
                 paged_kv: bool = True, page_size: int = 16, optimistic_admission: bool = True,
                 prefix_cache: bool = False):
        self.addrs = make_addresses()
        ctx = mp.get_context("spawn")
        self._control, child_conn = ctx.Pipe()
        self._procs = [
            ctx.Process(target=_engine_main, daemon=True, args=(
                model_path, device, tuple(eos_token_ids), self.addrs, max_queue,
                buffer_tokens, stall_timeout_s, max_batch, kv_budget_bytes,
                prefill_token_budget, overlap, paged_kv, page_size, optimistic_admission, prefix_cache, child_conn)),
            ctx.Process(target=_tokenizer_main, args=(model_path, self.addrs), daemon=True),
            ctx.Process(target=_detokenizer_main, args=(model_path, self.addrs), daemon=True),
        ]

    def start(self) -> float:
        """Start the processes. Returns the engine's model load time in seconds."""
        for proc in self._procs:
            proc.start()
        tag, load_s = self._control.recv()
        assert tag == "ready", tag
        return load_s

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
