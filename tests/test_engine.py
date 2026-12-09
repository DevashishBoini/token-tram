"""The engine: right tokens, in arrival order, and bad requests refused. Tiny random model on CPU."""

import pytest
import torch

from impl.config import ModelConfig
from impl.engine import Engine, Request
from impl.models.qwen3 import Qwen3ForCausalLM
from impl.sampling import sample_token

CFG = ModelConfig(architecture="Qwen3ForCausalLM", vocab_size=50, hidden_size=32, intermediate_size=64,
                  num_layers=2, num_heads=4, num_kv_heads=2, head_dim=8, max_position_embeddings=256,
                  rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=True)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(CFG).eval()


def prompts():
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(0, CFG.vocab_size, (n,), generator=generator).tolist() for n in (6, 13, 9)]


@torch.inference_mode()
def reference(model, r):
    """The definition of the right answer: score the whole sequence, take one token, repeat."""
    generator = torch.Generator().manual_seed(r.seed)
    ids = list(r.input_ids)
    for _ in range(r.max_new_tokens):
        logits = model(torch.tensor([ids]))[0, -1]
        ids.append(sample_token(logits, temperature=r.temperature, top_k=r.top_k, top_p=r.top_p,
                                generator=generator))
    return ids[len(r.input_ids):]


def run(engine, requests, every=1):
    """Add one request every `every` steps and step until all are done."""
    waiting, events = list(requests), []
    for step in range(1000):
        if waiting and step % every == 0:
            engine.add_request(waiting.pop(0))
        events += engine.step()
        if not waiting and not engine.has_unfinished():
            return events
    raise AssertionError("the engine never finished")


def tokens(events, uid):
    return [e.token for e in events if e.uid == uid and e.kind == "token"]


def finish(events, uid):
    (found,) = [e for e in events if e.uid == uid and e.kind == "finish"]
    return found


def test_requests_arriving_while_others_run_get_the_right_tokens_in_order(model):
    requests = [Request(f"r{i}", p, 6) for i, p in enumerate(prompts())]
    requests[1] = Request("r1", prompts()[1], 6, temperature=0.9, top_k=20, top_p=0.9, seed=3)
    events = run(Engine(model, "cpu"), requests, every=2)
    for r in requests:
        assert tokens(events, r.uid) == reference(model, r)
        assert finish(events, r.uid).reason == "length"
    assert len([e for e in events if e.kind == "finish"]) == 3


def test_eos_stops_a_request_unless_ignored(model):
    prompt = prompts()[0]
    first = reference(model, Request("x", prompt, 1))[0]
    engine = Engine(model, "cpu", (first,))
    events = run(engine, [Request("a", prompt, 5), Request("b", prompt, 5, ignore_eos=True)])
    assert finish(events, "a").reason == "stop" and tokens(events, "a") == [first]
    assert finish(events, "b").reason == "length" and len(tokens(events, "b")) == 5


@pytest.mark.parametrize("bad", [
    Request("x", [], 4), Request("x", [1, CFG.vocab_size], 4), Request("x", [1], 0),
    Request("x", [1], 4, seed=2**70), Request("x", [1], 4, top_p=0.0), Request("x", [1] * 200, 100),
])
def test_bad_requests_are_refused_without_disturbing_others(model, bad):
    good = Request("good", prompts()[0], 4)
    events = run(Engine(model, "cpu"), [good, bad])
    assert finish(events, "x").reason == "error" and tokens(events, "x") == []
    assert tokens(events, "good") == reference(model, good)


def test_a_waiting_request_takes_a_row_as_soon_as_one_is_free(model):
    engine = Engine(model, "cpu", max_batch=2)
    engine.add_request(Request("a", prompts()[0], 2))
    engine.add_request(Request("b", prompts()[1], 6))
    events = engine.step()  # a and b prefill together
    engine.add_request(Request("c", prompts()[2], 4))
    events += engine.step()  # both rows are taken, so this decodes; a finishes
    assert finish(events, "a").reason == "length"
    assert len(tokens(engine.step(), "c")) == 1  # c prefills into the freed row, b still running


@pytest.mark.parametrize("max_batch", [1, 2, 3])
def test_rows_moving_and_refilling_keep_every_output_right(model, max_batch):
    generator = torch.Generator().manual_seed(5)
    requests = [Request(f"r{i}", torch.randint(0, CFG.vocab_size, (3 + 4 * i % 11,), generator=generator).tolist(),
                        1 + 5 * i % 9) for i in range(8)]
    events = run(Engine(model, "cpu", max_batch=max_batch), requests, every=2)
    for r in requests:
        assert tokens(events, r.uid) == reference(model, r)


def test_a_request_longer_than_a_cache_row_is_refused(model):
    events = run(Engine(model, "cpu", max_seq_len=16), [Request("a", [1] * 13, 4)])
    assert finish(events, "a").reason == "error"


@pytest.mark.parametrize("uid", ["a", "b"])  # the running request, and a waiting one
def test_abort_finishes_a_request_once(model, uid):
    engine = Engine(model, "cpu")
    engine.add_request(Request("a", prompts()[0], 8))
    engine.add_request(Request("b", prompts()[1], 8))
    events = engine.step()
    engine.abort(uid)
    while engine.has_unfinished():
        events += engine.step()
    assert finish(events, uid).reason == "cancelled"
    other = "b" if uid == "a" else "a"
    assert len(tokens(events, other)) == 8
