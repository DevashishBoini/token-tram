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
    engine = Engine(model, "cpu", max_batch=2, overlap=False)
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


@pytest.mark.parametrize("schedule", ["prefill-first", "alternate", "mixed"])
@pytest.mark.parametrize("budget", [1, 4, 7, 1000])
@pytest.mark.parametrize("max_batch", [2, 4])
def test_pieces_of_a_prompt_give_the_right_tokens_under_both_schedules(model, schedule, budget, max_batch):
    generator = torch.Generator().manual_seed(6)
    requests = [Request(f"r{i}", torch.randint(0, CFG.vocab_size, (3 + 5 * i % 17,), generator=generator).tolist(),
                        2 + 3 * i % 7) for i in range(7)]
    requests[2] = Request("r2", requests[2].input_ids, 5, temperature=0.8, top_k=15, seed=9)
    engine = Engine(model, "cpu", max_batch=max_batch, prefill_budget=budget, schedule=schedule)
    events = run(engine, requests, every=3)
    for r in requests:
        assert tokens(events, r.uid) == reference(model, r)


def test_a_prompt_longer_than_the_budget_takes_several_steps_to_its_first_token(model):
    engine = Engine(model, "cpu", prefill_budget=4, overlap=False)
    engine.add_request(Request("a", prompts()[1], 3))  # 13 tokens: pieces of 4, 4, 4, 1
    steps = 0
    while not tokens(engine.step(), "a"):
        steps += 1
    assert steps == 3


def run_a_long_prompt_beside_a_decoding_request(model, schedule):
    engine = Engine(model, "cpu", max_batch=2, prefill_budget=3, schedule=schedule, overlap=False)
    engine.add_request(Request("a", prompts()[0], 40, ignore_eos=True))
    while not tokens(engine.step(), "a"):
        pass
    engine.add_request(Request("b", [1] * 24, 2))  # eight pieces of 3
    a_tokens_before_b = 0
    while True:
        events = engine.step()
        if tokens(events, "b"):
            return a_tokens_before_b
        a_tokens_before_b += len(tokens(events, "a"))


def test_alternate_lets_a_running_request_decode_between_pieces_and_prefill_first_does_not(model):
    assert run_a_long_prompt_beside_a_decoding_request(model, "prefill-first") == 0
    assert run_a_long_prompt_beside_a_decoding_request(model, "alternate") >= 6


def test_a_request_aborted_while_its_prompt_is_in_pieces_frees_its_row(model):
    engine = Engine(model, "cpu", max_batch=1, prefill_budget=3)
    engine.add_request(Request("a", [1] * 20, 4))
    engine.add_request(Request("b", prompts()[0], 3))
    events = engine.step()
    engine.abort("a")
    while engine.has_unfinished():
        events += engine.step()
    assert finish(events, "a").reason == "cancelled"
    assert tokens(events, "b") == reference(model, Request("b", prompts()[0], 3))


def test_an_unknown_schedule_or_budget_is_refused(model):
    with pytest.raises(ValueError):
        Engine(model, "cpu", schedule="sometimes")
    with pytest.raises(ValueError):
        Engine(model, "cpu", prefill_budget=0)


def varied_requests(count=8, seed=7):
    generator = torch.Generator().manual_seed(seed)
    return [Request(f"r{i}", torch.randint(0, CFG.vocab_size, (3 + 7 * i % 19,), generator=generator).tolist(),
                    3 + 4 * i % 9) for i in range(count)]


@pytest.mark.parametrize("page_size", [1, 3, 16])
def test_any_page_size_gives_the_right_tokens_and_returns_every_page(model, page_size):
    requests = varied_requests()
    engine = Engine(model, "cpu", max_batch=4, prefill_budget=6, page_size=page_size)
    events = run(engine, requests, every=2)
    for r in requests:
        assert tokens(events, r.uid) == reference(model, r)
    assert engine.stats()["preemptions"] == 0 and engine.stats()["leaked_pages"] == 0
    assert engine.cache.free_count() + engine.tree.cached_pages() == engine.cache.num_pages - 1


@pytest.mark.parametrize("schedule", ["prefill-first", "alternate", "mixed"])
def test_a_pool_too_small_for_the_batch_preempts_and_still_gives_the_right_tokens(model, schedule):
    requests = varied_requests()
    # room for about two requests at a time, though four are allowed to run
    engine = Engine(model, "cpu", max_batch=4, max_seq_len=32, page_size=4, num_pages=14, schedule=schedule,
                    prefill_budget=8)
    events = run(engine, requests, every=1)
    for r in requests:
        assert tokens(events, r.uid) == reference(model, r)
        assert finish(events, r.uid).reason == "length"
    assert engine.preemptions > 0
    assert engine.stats()["leaked_pages"] == 0 and engine.cache.free_count() + engine.tree.cached_pages() == 13


def test_a_request_is_preempted_after_it_started_decoding_and_continues_where_it_was(model):
    r = Request("a", prompts()[0], 12, temperature=0.9, top_k=20, seed=4)
    engine = Engine(model, "cpu", max_batch=2, max_seq_len=24, page_size=4, num_pages=7)
    engine.add_request(r)
    events = []
    for _ in range(4):
        events += engine.step()
    assert len(tokens(events, "a")) == 3  # the fourth is still on the way: preempting reads it first
    engine._preempt(engine._running[0])  # as if the pool had run dry just now
    while engine.has_unfinished():
        events += engine.step()
    assert tokens(events, "a") == reference(model, r)


@pytest.mark.parametrize("uid", ["a", "b"])
def test_aborting_a_request_returns_its_pages(model, uid):
    engine = Engine(model, "cpu", max_batch=1, prefill_budget=3, page_size=4)
    engine.add_request(Request("a", [1] * 20, 4))
    engine.add_request(Request("b", prompts()[0], 3))
    engine.step()
    engine.abort(uid)
    while engine.has_unfinished():
        engine.step()
    assert engine.stats()["leaked_pages"] == 0
    assert engine.cache.free_count() + engine.tree.cached_pages() == engine.cache.num_pages - 1


def test_a_pool_that_cannot_hold_one_full_request_is_refused(model):
    with pytest.raises(ValueError, match="pool"):
        Engine(model, "cpu", max_seq_len=64, page_size=4, num_pages=10)


def shared_prompts(prefix_len=17, count=5, seed=8):
    generator = torch.Generator().manual_seed(seed)
    prefix = torch.randint(0, CFG.vocab_size, (prefix_len,), generator=generator).tolist()
    return [prefix + torch.randint(0, CFG.vocab_size, (3 + i,), generator=generator).tolist() for i in range(count)]


@pytest.mark.parametrize("schedule", ["prefill-first", "alternate", "mixed"])
@pytest.mark.parametrize("budget", [5, 512])
def test_requests_sharing_a_prefix_get_the_right_tokens_and_hit_the_cache(model, schedule, budget):
    requests = [Request(f"r{i}", p, 5) for i, p in enumerate(shared_prompts())]
    engine = Engine(model, "cpu", max_batch=3, page_size=4, prefill_budget=budget, schedule=schedule)
    events = run(engine, requests, every=4)  # each starts after the one before has filled the prefix
    for r in requests:
        assert tokens(events, r.uid) == reference(model, r)
    stats = engine.stats()
    assert stats["leaked_pages"] == 0 and stats["prefix_hit_rate"] > 0.4


def test_a_repeated_prompt_computes_only_its_last_page(model):
    prompt = shared_prompts(prefix_len=16, count=1)[0]  # 19 tokens: four full pages of 4, then 3
    engine = Engine(model, "cpu", page_size=4)
    first = run(engine, [Request("a", prompt, 3)])
    engine.add_request(Request("b", prompt, 3))
    fed = []
    real = engine.model.forward
    engine.model.forward = lambda ids, *args, **kw: (fed.append(len(ids)), real(ids, *args, **kw))[1]
    try:
        events = []
        while engine.has_unfinished():
            events += engine.step()
    finally:
        del engine.model.forward
    assert fed[0] == 3 and tokens(events, "b") == tokens(first, "a")  # 16 of 19 tokens were cached


def test_the_prefix_cache_can_be_switched_off_and_flushed(model):
    prompt = shared_prompts()[0]
    off = Engine(model, "cpu", page_size=4, prefix_cache=False)
    run(off, [Request("a", prompt, 3), Request("b", prompt, 3)], every=6)
    assert off.stats()["prefix_hit_rate"] == 0.0
    on = Engine(model, "cpu", page_size=4)
    run(on, [Request("a", prompt, 3)])
    assert on.tree.cached_pages() > 0  # the finished request's full pages are kept
    on.flush_prefix_cache()
    assert on.tree.cached_pages() == 0 and on.cache.free_count() == on.cache.num_pages - 1


def test_cached_pages_are_evicted_only_when_the_free_list_is_empty(model):
    engine = Engine(model, "cpu", max_batch=1, max_seq_len=32, page_size=4, num_pages=11)  # ten pages
    run(engine, [Request("a", shared_prompts()[0], 3)])
    cached = engine.tree.cached_pages()
    assert cached > 0 and engine.cache.free_count() == 10 - cached
    engine._take(engine.cache.free_count())  # the free list is used first
    assert engine.tree.cached_pages() == cached
    engine._take(1)  # then the end of a cached branch
    assert engine.tree.cached_pages() == cached - 1


def test_a_pool_squeezed_into_preemptions_still_gives_the_right_tokens_with_the_prefix_cache(model):
    requests = [Request(f"r{i}", p, 6) for i, p in enumerate(shared_prompts(count=6))]
    engine = Engine(model, "cpu", max_batch=4, max_seq_len=32, page_size=4, num_pages=14, prefill_budget=8)
    events = run(engine, requests, every=1)
    for r in requests:
        assert tokens(events, r.uid) == reference(model, r)
    assert engine.stats()["leaked_pages"] == 0


def test_with_overlap_a_token_is_reported_one_step_after_it_is_computed(model):
    for overlap, empty_steps in ((False, 0), (True, 1)):
        engine = Engine(model, "cpu", overlap=overlap)
        engine.add_request(Request("a", prompts()[0], 3))
        steps = 0
        while not tokens(engine.step(), "a"):
            steps += 1
        assert steps == empty_steps


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("budget", [5, 512])
def test_overlap_changes_when_tokens_arrive_but_not_what_they_are(model, overlap, budget):
    requests = varied_requests()
    requests[3] = Request("r3", requests[3].input_ids, 9, temperature=0.8, top_k=15, seed=11)
    engine = Engine(model, "cpu", max_batch=4, page_size=4, prefill_budget=budget, overlap=overlap)
    events = run(engine, requests, every=2)
    for r in requests:
        assert tokens(events, r.uid) == reference(model, r)
        assert finish(events, r.uid).reason == "length"
    assert engine.stats()["leaked_pages"] == 0


def test_the_extra_token_after_end_of_sequence_is_dropped(model):
    r = Request("a", prompts()[0], 10, temperature=8.0, seed=3)  # sampled hot, so the tokens vary
    out = reference(model, r)
    at = next(i for i in range(1, len(out) - 1) if out[i] not in out[:i])  # serves as end-of-sequence
    engine = Engine(model, "cpu", (out[at],))
    events = run(engine, [r])
    assert tokens(events, r.uid) == out[:at + 1] and finish(events, r.uid).reason == "stop"
    assert engine.stats()["leaked_pages"] == 0 and not engine.has_unfinished()


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_a_request_aborted_with_a_token_on_the_way_reports_nothing_more(model, steps):
    engine = Engine(model, "cpu")
    engine.add_request(Request("a", prompts()[0], 8))
    engine.add_request(Request("b", prompts()[1], 8))
    events = []
    for _ in range(steps):
        events += engine.step()
    engine.abort("a")
    after = []
    while engine.has_unfinished():
        after += engine.step()
    assert tokens(after, "a") == [] and finish(after, "a").reason == "cancelled"
    assert tokens(events + after, "b") == reference(model, Request("b", prompts()[1], 8))
    assert engine.stats()["leaked_pages"] == 0
