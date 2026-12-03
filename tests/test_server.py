"""Pipeline tests: the frontend plus the engine, tokenizer and detokenizer, all running as threads
in this process over ipc sockets. A stand-in model and tokenizer; no weights needed.

Same code as the real processes, just started with threads. TestClient must be a context
manager so the frontend's lifespan (its reply listener) runs.
"""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient
from torch import nn

from impl.generate import generate
from impl.pipeline.detokenizer import run_detokenizer
from impl.pipeline.engine import run_engine
from impl.pipeline.launch import make_addresses
from impl.pipeline.messages import Tokenize
from impl.pipeline.tokenizer_proc import run_tokenizer
from impl.server import Frontend, create_app

VOCAB = 16


class NextTokenModel(nn.Module):
    """Always predicts (last token + 1) mod VOCAB. Deterministic, no weights."""

    def forward(self, input_ids, logits_to_keep=0, cache=None):
        last = input_ids[:, -logits_to_keep:] if logits_to_keep else input_ids
        return F.one_hot((last + 1) % VOCAB, VOCAB).float()

    def new_cache(self, max_len):
        return None  # stand-in has no real cache: generate() runs the no-cache path

    def decode_batch(self, tokens, caches):
        return F.one_hot((tokens + 1) % VOCAB, VOCAB).float()  # (B, vocab), one row per request

    def prefill_batch(self, token_lists, caches, need_logits=None):
        # next-token logits from each piece's last token, one row per piece that needs them
        rows = [t for i, t in enumerate(token_lists) if need_logits is None or need_logits[i]]
        if not rows:
            return torch.zeros(0, VOCAB)
        return torch.stack([F.one_hot((t[-1:] + 1) % VOCAB, VOCAB).float()[0] for t in rows])


class FakeTokenizer:
    """Characters to ids and back, ids kept below VOCAB. 'h'->8, 'i'->9, id 10 -> 'k'."""

    def encode(self, text):
        return [ord(c) % VOCAB for c in text]

    def encode_chat(self, messages):
        return self.encode(messages[-1]["content"])

    def decode(self, ids):
        return "".join(chr(97 + i) for i in ids)


def serve(eos_token_ids=(), max_queue=256, buffer_tokens=64, stall_timeout_s=30.0,
          max_batch=16, kv_budget_bytes=10**9, overlap=True, max_seq_len=None) -> TestClient:
    """A running pipeline (threads) behind a TestClient. Use with `with serve(...) as client:`."""
    addrs = make_addresses()
    model, tok = NextTokenModel(), FakeTokenizer()
    threading.Thread(target=run_engine, daemon=True, args=(
        model, "cpu", eos_token_ids, addrs, max_queue, buffer_tokens, stall_timeout_s,
        max_batch, kv_budget_bytes, 1), kwargs={"overlap": overlap, "max_seq_len": max_seq_len, "paged_kv": False}).start()
    # kv_bytes_per_token=1: the stand-in has no cache
    threading.Thread(target=run_tokenizer, args=(tok, addrs), daemon=True).start()
    threading.Thread(target=run_detokenizer, args=(tok, addrs), daemon=True).start()
    return TestClient(create_app(addrs))


def sse_events(text: str) -> list:
    """Parse an SSE body into its JSON events; the [DONE] marker is returned as the string."""
    events = []
    for line in text.splitlines():
        if line.startswith("data: "):
            data = line[len("data: "):]
            events.append(data if data == "[DONE]" else json.loads(data))
    return events


# ----- /generate (token ids) -----

def test_token_stream_matches_direct_generate_greedy():
    with serve() as c:
        resp = c.post("/generate", json={"input_ids": [1, 2, 3], "max_new_tokens": 4, "ignore_eos": True})
    assert resp.status_code == 200
    tokens = [json.loads(line)["token"] for line in resp.text.splitlines() if line]
    assert tokens == generate(NextTokenModel(), torch.tensor([[1, 2, 3]]), 4) == [4, 5, 6, 7]


def test_token_stream_matches_direct_generate_sampled():
    body = {"input_ids": [5], "max_new_tokens": 6, "ignore_eos": True,
            "temperature": 0.9, "top_k": 4, "top_p": 0.9, "seed": 3}
    with serve() as c:
        resp = c.post("/generate", json=body)
    tokens = [json.loads(line)["token"] for line in resp.text.splitlines() if line]
    direct = generate(NextTokenModel(), torch.tensor([[5]]), 6, temperature=0.9, top_k=4, top_p=0.9, seed=3)
    assert tokens == direct


def test_response_carries_request_id_and_queue_wait_headers():
    with serve() as c:
        resp = c.post("/generate", json={"input_ids": [1], "max_new_tokens": 2, "ignore_eos": True})
    assert len(resp.headers["X-Request-Id"]) == 32  # uuid4 hex
    assert float(resp.headers["X-Queue-Wait-Ms"]) >= 0


def test_eos_stops_stream_when_not_ignored():
    with serve(eos_token_ids=(7,)) as c:
        resp = c.post("/generate", json={"input_ids": [1], "max_new_tokens": 20})
    assert [json.loads(line)["token"] for line in resp.text.splitlines()] == [2, 3, 4, 5, 6, 7]


@pytest.mark.parametrize("overlap", [True, False])
def test_eos_in_one_request_does_not_disturb_another_in_the_same_batch(overlap):
    # Both requests may share a decode batch. "a" ends on EOS (7) early; with overlap, the engine
    # may already have computed an extra token for it, and that token must be dropped. "b" must
    # still get all of its tokens. (Batching depends on timing, so this is a check, not a proof.)
    with serve(eos_token_ids=(7,), max_batch=2, overlap=overlap) as c:
        with ThreadPoolExecutor(2) as pool:
            fa = pool.submit(c.post, "/generate", json={"input_ids": [1], "max_new_tokens": 20})
            fb = pool.submit(c.post, "/generate",
                             json={"input_ids": [1], "max_new_tokens": 12, "ignore_eos": True})
            ra, rb = fa.result(), fb.result()
    tokens_a = [json.loads(line)["token"] for line in ra.text.splitlines()]
    tokens_b = [json.loads(line)["token"] for line in rb.text.splitlines()]
    assert tokens_a == [2, 3, 4, 5, 6, 7]
    assert tokens_b == [(i + 1) % VOCAB for i in range(1, 13)]


def test_output_is_clamped_to_the_context_limit():
    # a 6-token context and a 4-token prompt leave room for 2 generated tokens, however many are asked for
    with serve(max_seq_len=6) as c:
        resp = c.post("/generate", json={"input_ids": [1, 2, 3, 4], "max_new_tokens": 50, "ignore_eos": True})
    assert [json.loads(line)["token"] for line in resp.text.splitlines() if line] == [5, 6]


def test_prompt_that_fills_the_context_is_rejected():
    with serve(max_seq_len=4) as c:
        resp = c.post("/generate", json={"input_ids": [1, 2, 3, 4], "max_new_tokens": 2})
    assert resp.status_code == 400


def test_stream_completes_with_a_one_token_buffer():
    # Every token needs an ack back from the frontend; a missed ack would stall the engine forever.
    with serve(buffer_tokens=1) as c:
        resp = c.post("/generate", json={"input_ids": [1], "max_new_tokens": 20, "ignore_eos": True})
    tokens = [json.loads(line)["token"] for line in resp.text.splitlines()]
    assert tokens == [(i + 1) % VOCAB for i in range(1, 21)]


def test_full_queue_answers_503():
    with serve(max_queue=0) as c:  # no room at all: every request is rejected by the engine
        resp = c.post("/generate", json={"input_ids": [1], "max_new_tokens": 2})
    assert resp.status_code == 503
    assert resp.headers["Retry-After"] == "1"


# ----- /v1/completions -----

def test_completion_non_stream_matches_direct_generate():
    with serve() as c:
        resp = c.post("/v1/completions", json={"prompt": "hi", "max_tokens": 3,
                                               "temperature": 0, "ignore_eos": True})
    body = resp.json()
    # 'hi' -> [8, 9]; greedy continues 10, 11, 12 -> 'k', 'l', 'm'
    assert body["object"] == "text_completion"
    assert body["id"] == "cmpl-" + resp.headers["X-Request-Id"]
    choice = body["choices"][0]
    assert choice["text"] == "klm"
    assert choice["finish_reason"] == "length"
    assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}


def test_completion_accepts_token_list_prompt():
    with serve() as c:
        body = c.post("/v1/completions", json={"prompt": [8, 9], "max_tokens": 3,
                                               "temperature": 0, "ignore_eos": True}).json()
    assert body["choices"][0]["text"] == "klm"


def test_completion_stream_events_and_done_marker():
    with serve() as c:
        resp = c.post("/v1/completions", json={"prompt": "hi", "max_tokens": 3, "temperature": 0,
                                               "ignore_eos": True, "stream": True})
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = sse_events(resp.text)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert len(chunks) == 3  # one event per token; the last one carries finish_reason
    assert all(c["object"] == "text_completion" for c in chunks)
    assert all(c["choices"][0]["finish_reason"] is None for c in chunks[:-1])
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    assert "".join(c["choices"][0]["text"] for c in chunks) == "klm"


def test_completion_stops_at_eos_with_stop_reason():
    with serve(eos_token_ids=(12,)) as c:
        body = c.post("/v1/completions", json={"prompt": "hi", "max_tokens": 10, "temperature": 0}).json()
    assert body["choices"][0]["text"] == "klm"  # EOS token (12) is included, as in generate()
    assert body["choices"][0]["finish_reason"] == "stop"


def test_empty_prompt_is_a_400_from_the_tokenizer_process():
    with serve() as c:
        resp = c.post("/v1/completions", json={"prompt": "", "max_tokens": 3})
    assert resp.status_code == 400
    assert "zero tokens" in resp.json()["error"]["message"]


def test_completion_rejects_unsupported_fields_with_openai_error():
    with serve() as c:
        resp = c.post("/v1/completions", json={"prompt": "hi", "n": 2})
        assert resp.status_code == 400
        assert resp.json()["error"]["param"] == "n"
        resp = c.post("/v1/completions", json={"prompt": "hi", "logprobs": 5})
        assert resp.status_code == 400
        assert resp.json()["error"]["param"] == "logprobs"


def test_missing_prompt_is_a_400_with_error_body():
    with serve() as c:
        resp = c.post("/v1/completions", json={"max_tokens": 3})
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request_error"


# ----- /v1/chat/completions -----

def test_chat_non_stream_shape():
    with serve() as c:
        body = c.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3,
            "temperature": 0, "ignore_eos": True}).json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "klm"}
    assert body["choices"][0]["finish_reason"] == "length"


def test_chat_stream_starts_with_role_and_ends_with_done():
    with serve() as c:
        resp = c.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3,
            "temperature": 0, "ignore_eos": True, "stream": True})
    events = sse_events(resp.text)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert chunks[0]["object"] == "chat.completion.chunk"
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "klm"
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"


# ----- usage chunk, health, bad input, departures -----

def test_stream_with_include_usage_sends_usage_in_its_own_chunk():
    with serve() as c:
        resp = c.post("/v1/completions", json={"prompt": "hi", "max_tokens": 3, "temperature": 0,
                                               "ignore_eos": True, "stream": True,
                                               "stream_options": {"include_usage": True}})
    chunks = sse_events(resp.text)[:-1]
    assert [bool(ch["choices"]) for ch in chunks] == [True, True, True, False]
    assert chunks[2]["choices"][0]["finish_reason"] == "length" and "usage" not in chunks[2]
    assert chunks[3]["usage"] == {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}


def test_models_and_health():
    with serve() as c:
        assert c.get("/health").status_code == 200
        assert c.get("/v1/models").json()["data"][0]["id"] == "token-tram"


@pytest.mark.parametrize("seed", [2**64, -(2**64)])
def test_seed_out_of_range_is_a_400(seed):
    with serve() as c:
        assert c.post("/generate", json={"input_ids": [1], "max_new_tokens": 2, "seed": seed}).status_code == 400


def test_dead_pipeline_answers_503_instead_of_hanging():
    app = create_app(make_addresses(), alive=lambda: False)  # nothing is listening
    with TestClient(app) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/generate", json={"input_ids": [1], "max_new_tokens": 2}).status_code == 503


def test_client_that_leaves_while_queued_is_aborted():
    class Departed:
        async def is_disconnected(self):
            return True

    async def scenario():
        frontend = Frontend(make_addresses())  # no engine: the request never starts
        await frontend.start()
        sent = []

        async def record(msg):
            sent.append(msg)

        frontend.to_engine.send_pyobj = record
        try:
            opened = await frontend.open(Tokenize("u1", [1], None, 2, {}, True, False), Departed())
        finally:
            await frontend.stop()
        return opened, sent, frontend.ack_map

    opened, sent, waiting = asyncio.run(scenario())
    assert opened is None and [m.uid for m in sent] == ["u1"] and waiting == {}
