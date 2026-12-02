"""Engine step tracing: records, totals, reset and the snapshot. No model or GPU needed."""

import pytest

from impl.stats import EngineStats, StepKind


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def stats():
    clock = FakeClock()
    s = EngineStats(clock=clock)
    s.clock = clock
    return s


def test_each_step_is_recorded_with_its_kind_and_time(stats):
    stats.clock.now = 1.0
    stats.record(StepKind.PREFILL, requests=2, tokens=300, chunked=1, running=2, waiting=0)
    stats.clock.now = 1.5
    stats.record(StepKind.DECODE, requests=2, tokens=2, chunked=0, running=2, waiting=3)

    first, second = stats.steps
    assert (first.kind, first.t, first.requests, first.tokens, first.chunked) == ("prefill", 1.0, 2, 300, 1)
    assert (second.kind, second.t, second.requests, second.waiting) == ("decode", 1.5, 2, 3)


def test_summary_totals_and_averages(stats):
    # two prefill steps (3 pieces, one chunked), two decode steps (batches of 4 and 2)
    stats.record(StepKind.PREFILL, requests=2, tokens=120, chunked=0, running=2, waiting=0)
    stats.record(StepKind.DECODE, requests=4, tokens=4, chunked=0, running=4, waiting=0)
    stats.record(StepKind.PREFILL, requests=1, tokens=64, chunked=1, running=4, waiting=0)
    stats.record(StepKind.DECODE, requests=2, tokens=2, chunked=0, running=2, waiting=0)

    s = stats.summary()
    assert s["prefill_steps"] == 2 and s["decode_steps"] == 2
    assert s["prefill_tokens"] == 184 and s["decode_tokens"] == 6
    assert s["prefill_pieces"] == 3 and s["chunked_pieces"] == 1
    assert s["chunked_share"] == pytest.approx(1 / 3)
    assert s["avg_prefill_requests_per_step"] == pytest.approx(1.5)
    assert s["avg_decode_batch"] == pytest.approx(3.0)
    assert s["max_decode_batch"] == 4
    assert s["max_running"] == 4


def test_empty_run_has_zero_averages(stats):
    s = stats.summary()
    assert s["prefill_steps"] == 0 and s["decode_steps"] == 0
    assert s["avg_decode_batch"] == 0.0 and s["chunked_share"] == 0.0


def test_reset_clears_steps_and_restarts_the_clock(stats):
    stats.clock.now = 5.0
    stats.record(StepKind.DECODE, requests=1, tokens=1, chunked=0, running=1, waiting=0)
    stats.reset()
    assert stats.steps == [] and stats.max_running == 0
    stats.clock.now = 6.0
    stats.record(StepKind.DECODE, requests=1, tokens=1, chunked=0, running=1, waiting=0)
    assert stats.steps[0].t == pytest.approx(1.0)  # measured from the reset, not from the start


def test_snapshot_is_plain_data(stats):
    stats.record(StepKind.DECODE, requests=1, tokens=1, chunked=0, running=1, waiting=0)
    snap = stats.snapshot()
    assert snap["summary"]["decode_steps"] == 1
    assert snap["steps"] == [{"kind": "decode", "t": 0.0, "requests": 1, "tokens": 1,
                              "chunked": 0, "running": 1, "waiting": 0,
                              "reserved": 0, "used": 0, "pages_used": 0, "allocated": 0}]


def test_utilization_is_stored_over_allocated_averaged_over_steps(stats):
    # step 1 holds 100 positions with 50 stored, step 2 holds 40 with 40 stored, step 3 holds nothing
    stats.record(StepKind.DECODE, requests=1, tokens=1, chunked=0, running=1, waiting=0,
                 reserved=100, used=50, allocated=100)
    stats.record(StepKind.DECODE, requests=1, tokens=1, chunked=0, running=1, waiting=0,
                 reserved=40, used=40, allocated=40)
    stats.record(StepKind.DECODE, requests=0, tokens=0, chunked=0, running=0, waiting=0)
    assert stats.summary()["utilization"] == pytest.approx((0.5 + 1.0) / 2)
