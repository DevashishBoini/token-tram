"""The HTTP server, with the real model: a server process is started once for these tests."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from impl.loader import load_model
from impl.tokenizer import Tokenizer
from reference.hf_reference import MODEL_DIR
from tests.test_golden import DEVICE, assert_same_or_near_tie

pytestmark = pytest.mark.skipif(not MODEL_DIR.exists(), reason="needs the model weights")


@pytest.fixture(scope="module")
def client():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-m", "impl.server", "--port", str(port), "--kv-gib", "0.25"])
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120) as http:
        for _ in range(600):
            try:
                http.get("/health").raise_for_status()
                break
            except httpx.HTTPError:
                assert server.poll() is None, "the server stopped while starting"
                time.sleep(0.5)
        yield http
    server.terminate()
    server.wait(timeout=30)


@pytest.fixture(scope="module")
def model():
    return load_model(MODEL_DIR, device=DEVICE)


def body(**kwargs):
    return {"prompt": "The capital of France is", "max_tokens": 12, "temperature": 0.0, "ignore_eos": True,
            "return_token_ids": True, **kwargs}


def streamed(client, **kwargs):
    pieces = []
    with client.stream("POST", "/v1/completions", json=body(stream=True, **kwargs)) as response:
        response.raise_for_status()
        lines = [line for line in response.iter_lines() if line]
    assert lines[-1] == "data: [DONE]"
    pieces = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    choices = [c for p in pieces for c in p["choices"]]
    return ("".join(c["text"] for c in choices), [t for c in choices for t in c["token_ids"]],
            choices[-1]["finish_reason"], pieces[-1].get("usage"))


def test_streaming_and_not_give_the_same_reply(client):
    whole = client.post("/v1/completions", json=body()).raise_for_status().json()
    choice = whole["choices"][0]
    text, ids, reason, usage = streamed(client, stream_options={"include_usage": True})
    assert (text, ids, reason) == (choice["text"], choice["token_ids"], "length")
    assert len(ids) == 12 == usage["completion_tokens"] == whole["usage"]["completion_tokens"]
    assert text == Tokenizer(MODEL_DIR).decode(ids) and "Paris" in text


def test_token_ids_as_the_prompt_and_multibyte_text(client):
    tokenizer = Tokenizer(MODEL_DIR)
    ids = tokenizer.encode("Repeat exactly: 🚋🚊 ¿Qué? 東京 🚋🚊")
    text, out, _, _ = streamed(client, prompt=ids, max_tokens=40)
    assert text == tokenizer.decode(out)


@pytest.mark.parametrize("change", [{"n": 2}, {"logprobs": 1}, {"stop": "x"}, {"prompt": [10**9]},
                                    {"prompt": []}, {"max_tokens": 10**6}, {"temperature": -1}])
def test_bad_requests_get_400(client, change):
    assert client.post("/v1/completions", json=body(**change)).status_code == 400


def test_requests_at_once_each_get_their_own_reply(client, model):
    prompts = [f"Count from {i}:" for i in range(16)]
    alone = [streamed(client, prompt=p)[1] for p in prompts]
    with ThreadPoolExecutor(16) as pool:
        together = list(pool.map(lambda p: streamed(client, prompt=p)[1], prompts))
    tokenizer = Tokenizer(MODEL_DIR)
    for prompt, one, many in zip(prompts, alone, together):
        assert_same_or_near_tie(model, tokenizer.encode(prompt), many, one)


def test_a_client_that_leaves_is_aborted_and_holds_no_pages(client):
    with client.stream("POST", "/v1/completions", json=body(max_tokens=2000, stream=True)) as response:
        next(response.iter_lines())
    client.post("/reset_prefix_cache").raise_for_status()
    time.sleep(1)
    assert client.get("/stats").json()["leaked_pages"] == 0
    assert len(streamed(client)[1]) == 12
