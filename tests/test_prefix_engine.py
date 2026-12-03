"""The engine with the prefix cache on a tiny real model: same tokens as direct generation, and the
second request that shares a prefix reuses its pages. Threads in this process, as in test_server."""

import json
import multiprocessing
import threading

import pytest
import torch
from fastapi.testclient import TestClient

from impl.config import ModelConfig
from impl.generate import generate
from impl.models.qwen3 import Qwen3ForCausalLM
from impl.pipeline.detokenizer import run_detokenizer
from impl.pipeline.engine import run_engine
from impl.pipeline.launch import make_addresses
from impl.pipeline.tokenizer_proc import run_tokenizer
from impl.server import create_app

CFG = ModelConfig(architecture="Qwen3ForCausalLM", vocab_size=16, hidden_size=32, intermediate_size=64,
                  num_layers=2, num_heads=4, num_kv_heads=2, head_dim=8, max_position_embeddings=64,
                  rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=True)
PAGE = 4


class FakeTokenizer:
    """The token API never calls it; the pipeline still needs one to start."""

    def encode(self, text):
        return [ord(c) % CFG.vocab_size for c in text]

    def encode_chat(self, messages):
        return self.encode(messages[-1]["content"])

    def decode(self, ids):
        return "".join(chr(97 + i) for i in ids)


def start(model, kv_budget_pages=64):
    addrs = make_addresses()
    tok = FakeTokenizer()
    parent, child = multiprocessing.Pipe()
    threading.Thread(target=run_engine, daemon=True, args=(
        model, "cpu", (), addrs, 64, 64, 30.0, 8, kv_budget_pages * PAGE, 1),
        kwargs={"page_size": PAGE, "prefix_cache": True, "control_conn": child}).start()
    threading.Thread(target=run_tokenizer, args=(tok, addrs), daemon=True).start()
    threading.Thread(target=run_detokenizer, args=(tok, addrs), daemon=True).start()
    return TestClient(create_app(addrs)), parent


def tokens_of(client, ids, n):
    resp = client.post("/generate", json={"input_ids": ids, "max_new_tokens": n, "ignore_eos": True})
    assert resp.status_code == 200
    return [json.loads(line)["token"] for line in resp.text.splitlines() if line]


@torch.inference_mode()
def test_shared_prefix_is_reused_and_tokens_match_direct_generation():
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(CFG).eval()
    first = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]            # two full pages, then a partial one
    second = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13]       # the same two pages, a different ending
    client, control = start(model)
    with client:
        got_first = tokens_of(client, first, 6)
        got_second = tokens_of(client, second, 6)
        got_again = tokens_of(client, first, 6)
    control.send(("stats",))
    summary = control.recv()["summary"]
    assert got_first == generate(model, torch.tensor([first]), 6)
    assert got_second == generate(model, torch.tensor([second]), 6)
    assert got_again == got_first
    # second: two pages hit; again: first's prompt and output are cached, so its prompt hits two pages
    assert summary["prefix_hit_tokens"] >= 2 * PAGE * 2


def test_prefix_cache_needs_paged_optimistic_admission():
    with pytest.raises(ValueError):
        run_engine(None, "cpu", (), {}, 1, 1, 1.0, 1, 1, 1, paged_kv=False, prefix_cache=True)
