"""The engine core under load: same tokens as one request at a time, with requests arriving while
others run, prompts chunked, pages scarce and requests preempted. Tiny random float32 model on CPU."""

import pytest
import torch

from impl.config import ModelConfig
from impl.engine import Engine
from impl.generate import generate
from impl.models.qwen3 import Qwen3ForCausalLM
from impl.pipeline.messages import Request

CFG = ModelConfig(architecture="Qwen3ForCausalLM", vocab_size=50, hidden_size=32, intermediate_size=64,
                  num_layers=2, num_heads=4, num_kv_heads=2, head_dim=8, max_position_embeddings=256,
                  rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=True)
PAGE = 4
BYTES_PER_TOKEN = 2 * CFG.num_layers * CFG.num_kv_heads * CFG.head_dim * 4


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(CFG).eval()


def make(model, pages=64, **kwargs):
    kwargs.setdefault("max_batch", 4)
    return Engine(model, "cpu", (), kv_budget_bytes=pages * PAGE * BYTES_PER_TOKEN,
                  kv_bytes_per_token=BYTES_PER_TOKEN, page_size=PAGE, **kwargs)


def request(uid, prompt, max_new, **sampling):
    settings = {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "seed": 0, **sampling}
    return Request(uid, list(prompt), max_new, settings, True, False)


def run(engine, requests, every=1):
    """Add one request every `every` steps and step until all are done. -> tokens and finishes by uid."""
    waiting, tokens, finishes = list(requests), {r.uid: [] for r in requests}, {}
    for step in range(5000):
        if waiting and step % every == 0:
            engine.add_request(waiting.pop(0))
        for ev in engine.step():
            if ev.kind == "token":
                tokens[ev.uid].append(ev.token)
            elif ev.kind == "finish":
                finishes[ev.uid] = ev
        if not waiting and not engine.has_unfinished():
            return tokens, finishes
    raise AssertionError("the engine never finished")


def alone(model, r):
    s = r.sampling
    return generate(model, torch.tensor([r.input_ids]), r.max_new_tokens, temperature=s["temperature"],
                    top_k=s["top_k"], top_p=s["top_p"], seed=s["seed"])


def prompts():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(0, CFG.vocab_size, (n,), generator=g).tolist() for n in (6, 13, 9, 17, 5, 11)]


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("layout", [{}, {"paged_kv": False}, {"prefix_cache": True},
                                    {"schedule": "alternate"}, {"schedule": "alternate", "prefix_cache": True}])
def test_outputs_match_single_request_generation_under_load(model, overlap, layout):
    requests = [request(f"r{i}", p, 10) for i, p in enumerate(prompts())]
    engine = make(model, prefill_token_budget=7, overlap=overlap, **layout)  # most prompts are chunked
    tokens, finishes = run(engine, requests, every=2)
    for r in requests:
        assert finishes[r.uid].reason == "length", finishes[r.uid].error
        assert tokens[r.uid] == alone(model, r)


def test_scarce_pages_preempt_and_still_give_the_same_tokens(model):
    requests = [request(f"r{i}", p[:6], 10) for i, p in enumerate(prompts()[:3])]  # 4 pages each at most
    engine = make(model, pages=7)
    tokens, finishes = run(engine, requests)
    assert engine.stats.preemptions > 0
    assert engine.pool.used_pages == 0
    for r in requests:
        assert finishes[r.uid].reason == "length", finishes[r.uid].error
        assert tokens[r.uid] == alone(model, r)


def test_prefix_hit_followed_by_a_second_prefill_chunk(model):
    """A request that starts from cached pages and needs two more prefill pieces."""
    shared = prompts()[3][:8]
    first, second = request("a", shared + [1, 2], 4), request("b", shared + list(range(3, 15)), 4)
    engine = make(model, prefill_token_budget=5, prefix_cache=True)
    got_first, _ = run(engine, [first])
    engine.stats.reset()
    got_second, finishes = run(engine, [second])
    assert finishes["b"].reason == "length", finishes["b"].error
    assert got_first["a"] == alone(model, first) and got_second["b"] == alone(model, second)
    assert engine.stats.prefix_hit_tokens == 8
    assert engine.stats.prefix_prompt_tokens == len(second.input_ids)  # counted once, not per chunk


def test_pages_of_a_half_prefilled_prompt_serve_the_next_request(model):
    """A long prompt is published chunk by chunk: a request arriving before its last chunk reuses the
    chunks already computed."""
    long = (prompts()[3] + prompts()[1])[:22]
    first, second = request("a", long, 4), request("b", long[:20] + [1, 2, 3], 4)
    engine = make(model, prefill_token_budget=8, prefix_cache=True)
    engine.add_request(first)
    events = engine.step() + engine.step()  # 16 of a's 22 tokens are in; a is still prefilling
    engine.add_request(second)  # admitted beside a's last chunk, which leaves room in the budget
    for _ in range(100):
        if not engine.has_unfinished():
            break
        events += engine.step()
    tokens = {uid: [ev.token for ev in events if ev.uid == uid and ev.kind == "token"] for uid in "ab"}
    assert engine.stats.prefix_hit_tokens == 16
    assert tokens["a"] == alone(model, first) and tokens["b"] == alone(model, second)


@pytest.mark.parametrize("schedule, kinds", [
    ("prefill-first", ["prefill"] * 5 + ["decode"]),
    ("alternate", ["prefill", "decode"] * 3),
])
def test_schedule_decides_whether_a_long_prompt_stalls_decoding(model, schedule, kinds):
    engine = make(model, prefill_token_budget=4, schedule=schedule)
    engine.add_request(request("a", prompts()[0][:3], 30))
    engine.step()
    engine.step()  # a is decoding
    engine.stats.reset()
    engine.add_request(request("b", prompts()[3], 4))  # 17 tokens: five pieces
    for _ in range(6):
        engine.step()
    assert [s.kind for s in engine.stats.steps] == kinds


def test_alternate_with_scarce_pages_gives_the_same_tokens(model):
    requests = [request(f"r{i}", p[:6], 10) for i, p in enumerate(prompts()[:3])]
    engine = make(model, pages=7, schedule="alternate", prefill_token_budget=4)
    tokens, finishes = run(engine, requests)
    assert engine.pool.used_pages == 0
    for r in requests:
        assert finishes[r.uid].reason == "length", finishes[r.uid].error
        assert tokens[r.uid] == alone(model, r)


def test_unknown_schedule_is_refused(model):
    with pytest.raises(ValueError):
        make(model, schedule="decode-first")


def test_a_chunk_only_step_counts_as_progress(model):
    engine = make(model, prefill_token_budget=4)
    engine.add_request(request("a", prompts()[1], 2))
    assert engine.step() and engine.progressed  # "started", and no token yet


def test_sampled_requests_match_single_request_generation(model):
    requests = [request(f"r{i}", p, 8, temperature=0.9, top_k=1000, top_p=0.9, seed=i)
                for i, p in enumerate(prompts()[:3])] + [request("greedy", prompts()[3], 8)]
    tokens, _ = run(make(model), requests, every=1)
    for r in requests:
        assert tokens[r.uid] == alone(model, r)


@pytest.mark.parametrize("bad", [
    request("x", [1, CFG.vocab_size], 4),
    request("x", [-1], 4),
    request("x", [1], 4, seed=2**70),
])
def test_bad_input_is_refused_without_disturbing_other_requests(model, bad):
    good = request("good", prompts()[0], 6)
    tokens, finishes = run(make(model), [good, bad])
    assert finishes["x"].reason == "error" and tokens["x"] == []
    assert tokens["good"] == alone(model, good)


@pytest.mark.parametrize("steps", [0, 1, 4])
def test_abort_finishes_the_request_once_and_frees_its_pages(model, steps):
    engine = make(model, prefill_token_budget=4)
    engine.add_request(request("a", prompts()[1], 20))
    events = [ev for _ in range(steps) for ev in engine.step()]
    engine.abort("a")
    for _ in range(10):
        events += engine.step()
    assert [ev.reason for ev in events if ev.kind == "finish"] == ["cancelled"]
    assert not engine.has_unfinished() and engine.pool.used_pages == 0
