"""Benchmark helpers: metrics math and workload determinism. Pure Python, no model needed."""

import pytest

from bench.metrics import RequestTiming, percentile, summarize
from bench.workload import make_requests


def test_percentile_nearest_rank():
    values = list(range(1, 11))  # 1..10
    assert percentile(values, 50) == 5
    assert percentile(values, 95) == 10
    assert percentile(values, 100) == 10


def test_request_timing_fields():
    t = RequestTiming(prompt_len=4, start=10.0, token_times=[10.5, 10.7, 11.0])
    assert t.ttft == pytest.approx(0.5)
    assert t.e2e == pytest.approx(1.0)
    assert t.itl == pytest.approx([0.2, 0.3])


def test_summarize_throughput_counts_all_output_tokens():
    timings = [
        RequestTiming(prompt_len=4, start=0.0, token_times=[1.0, 2.0]),
        RequestTiming(prompt_len=4, start=0.0, token_times=[1.0, 2.0, 3.0]),
    ]
    for t in timings:
        t.finish()  # summarize reads output_tokens, which finish() sets
    s = summarize(timings, wall_time=3.0)
    assert s["requests"] == 2
    assert s["output_tokens"] == 5
    assert s["output_tok_per_s"] == pytest.approx(5 / 3)
    assert s["itl_mean_s"] == pytest.approx(1.0)


def test_single_token_output_has_no_itl():
    s = summarize([RequestTiming(prompt_len=4, start=0.0, token_times=[1.0])], wall_time=1.0)
    assert "itl_mean_s" not in s


def test_workload_is_seeded_and_sized():
    kwargs = dict(vocab_size=5000, prompt_len=8, output_len=4, count=3, seed=1)
    a = make_requests(**kwargs)
    assert a == make_requests(**kwargs)
    assert all(len(r.prompt_ids) == 8 and r.max_new_tokens == 4 for r in a)
    assert all(0 <= i < 5000 - 1024 for r in a for i in r.prompt_ids)


def test_shared_prefix_is_the_same_in_every_prompt_and_the_rest_differs():
    reqs = make_requests(vocab_size=5000, prompt_len=40, output_len=4, count=6, seed=3, shared_prefix_len=24)
    assert all(len(r.prompt_ids) == 40 for r in reqs)
    assert all(r.prompt_ids[:24] == reqs[0].prompt_ids[:24] for r in reqs)
    assert len({tuple(r.prompt_ids[24:]) for r in reqs}) == len(reqs)


def test_no_shared_prefix_leaves_the_prompts_unchanged():
    kwargs = dict(vocab_size=5000, prompt_len=40, output_len=4, count=6, seed=3)
    assert make_requests(**kwargs) == make_requests(**kwargs, shared_prefix_len=0)


def test_shared_prefix_must_leave_room_for_a_suffix():
    with pytest.raises(ValueError):
        make_requests(vocab_size=5000, prompt_len=40, output_len=4, count=2, seed=3, shared_prefix_len=40)
