"""The benchmark harness: numbers, workloads, the load loop and the report. No model needed."""

import argparse
import json
import random

import pytest

from bench import datasets, load, metrics, report
from bench.driver import arrival_times, drive
from bench.types import Request, RequestRecord, TokenEvent


def record(times, max_tokens=None, finished="length", **kwargs):
    n = len(times) if max_tokens is None else max_tokens
    return RequestRecord(0, 4, n, kwargs.pop("arrival", 0.0), token_times=times, finished=finished, **kwargs)


def test_latencies_are_measured_from_the_planned_arrival():
    r = record([10.5, 10.7, 11.1], arrival=10.0)
    assert r.ttft == pytest.approx(0.5) and r.e2el == pytest.approx(1.1)
    assert r.tpot == pytest.approx(0.3) and r.itls == pytest.approx([0.2, 0.4])


def test_percentile_interpolates():
    assert metrics.percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)


def test_p99_is_left_out_of_small_samples():
    assert metrics.distribution_ms([0.001] * 99)["p99"] is None
    assert metrics.distribution_ms([0.001] * 100)["p99"] == pytest.approx(1.0)


def test_short_or_failed_output_invalidates_a_run_but_a_departure_does_not():
    metrics.verify([record([1.0, 2.0]), record([1.0], max_tokens=5, finished="cancelled", cancel_after=1)])
    with pytest.raises(metrics.InvalidRun):
        metrics.verify([record([1.0], max_tokens=2)])
    with pytest.raises(metrics.InvalidRun):
        metrics.verify([record([], max_tokens=2, finished="error")])


def test_workloads_are_seeded_and_hashed():
    a = datasets.random_dataset(5, 32, 8, 0.5, seed=1, vocab_size=5000)
    assert a == datasets.random_dataset(5, 32, 8, 0.5, seed=1, vocab_size=5000)
    other = datasets.random_dataset(5, 32, 8, 0.5, seed=2, vocab_size=5000)
    assert datasets.workload_hash(a) != datasets.workload_hash(other)
    shared = datasets.shared_prefix_dataset(4, 16, 8, 4, 0.0, seed=1, vocab_size=5000)
    assert len({tuple(r.prompt_ids[:16]) for r in shared}) == 1


def shared_args(**overrides):
    values = dict(dataset="shared-prefix", num_prompts=6, prefix_len=32, input_len=8, output_len=3,
                  range_ratio=0.0, seed=0, cold=False, num_warmups=2, repeats=1, label="t", model="m")
    return argparse.Namespace(**{**values, **overrides})


def test_warmup_shares_the_measured_prefix_but_no_suffix():
    args = shared_args()
    measured = datasets.from_args(args, 5000, seed=0)
    warmup = datasets.warmup_from_args(args, 5000, seed=0, count=2)
    assert {tuple(r.prompt_ids[:32]) for r in warmup} == {tuple(measured[0].prompt_ids[:32])}
    assert not {tuple(r.prompt_ids[32:]) for r in warmup} & {tuple(r.prompt_ids[32:]) for r in measured}


@pytest.mark.parametrize("cold, kept, suffix", [(False, True, "-warm"), (True, False, "-cold")])
def test_warm_runs_keep_the_cache_and_cold_runs_empty_it(monkeypatch, cold, kept, suffix):
    class Recording(FakeEngine):
        vocab_size, load_s, init_s = 5000, 0.0, 0.0
        resets: list = []

        def reset(self, keep_cache=False):
            self.resets.append(keep_cache)

        def stats(self):
            return {"preemptions": 0, "prefix_hit_rate": 0.5}

    Recording.resets = []
    monkeypatch.setattr(load.engine, "from_args", lambda args: Recording())
    monkeypatch.setattr(load.metrics, "gpu_state", lambda: None)
    result = load.run_load(shared_args(cold=cold), "throughput", lambda requests: requests, {})
    assert Recording.resets == [False, kept]  # empty before warmup; then kept or emptied
    assert result["workload"].endswith(suffix) and result["summary"]["prefix_hit_percent"] == 50.0


def test_arrivals_average_the_rate():
    times = arrival_times(4000, rate=10.0, burstiness=1.0, rng=random.Random(0))
    assert times == sorted(times) and times[-1] == pytest.approx(400, rel=0.1)
    assert arrival_times(3, float("inf"), 1.0, random.Random(0)) == [0.0] * 3


class FakeEngine:
    """One token per active request per step; finishes at max_tokens or when aborted."""

    def __init__(self):
        self.active, self.events = {}, []

    def add_request(self, r):
        self.active[r.req_id] = [r, 0]

    def abort(self, req_id):
        if self.active.pop(req_id, None):
            self.events.append(TokenEvent(req_id, finished="cancelled"))

    def step(self):
        out, self.events = self.events, []
        for req_id, state in list(self.active.items()):
            state[1] += 1
            out.append(TokenEvent(req_id, 7))
            if state[1] == state[0].max_tokens:
                out.append(TokenEvent(req_id, finished="length"))
                del self.active[req_id]
        return out

    def has_unfinished(self):
        return bool(self.active or self.events)


def test_drive_collects_tokens_and_lets_clients_leave():
    requests = [Request(0, [1], 5), Request(1, [1], 5, arrival_time=0.01, cancel_after=2)]
    records, duration = drive(FakeEngine(), requests, show_progress=False)
    assert [r.output_len for r in records] == [5, 2]
    assert records[1].finished == "cancelled" and records[1].token_times[0] >= 0.01
    metrics.verify(records)
    assert metrics.summarize(records, duration)["cancelled"] == 1


def write(root, label, workload, tok_per_s):
    metrics.save_json(root / label / "throughput.json", {
        "label": label, "name": "throughput", "mode": "throughput", "workload": workload,
        "summary": {"output_throughput": tok_per_s, "request_throughput": 1.0,
                    "total_token_throughput": 2.0, "e2el_ms": {"p50": 3.0}}})


def test_report_shows_change_and_never_mixes_workloads(tmp_path):
    write(tmp_path, "rung-00", "abc", 100.0)
    write(tmp_path, "rung-01", "abc", 150.0)
    write(tmp_path, "rung-02", "zzz", 900.0)
    text = report.build(tmp_path, charts=False)
    assert "150.0 (+50%)" in text
    assert text.count("## throughput") == 2 and "900.0 (" not in text
    json.loads((tmp_path / "rung-00" / "throughput.json").read_text())


def test_report_lines_up_decode_step_by_prompt_length(tmp_path):
    for label, ms in (("stage-00", 80.0), ("stage-01", 40.0)):
        metrics.save_json(tmp_path / label / "ctx-512.json", {
            "label": label, "name": "ctx-512", "mode": "latency", "workload": "w", "config": {"input_len": 512},
            "summary": {"decode_step_ms": {"p50": ms}}})
    text = report.build(tmp_path, charts=False)
    assert "## Decode step by sequence length" in text and "| 512 | 80.0 | 40.0 (-50%) |" in text
