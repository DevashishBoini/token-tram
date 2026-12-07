"""The benchmark harness: numbers, workloads, the load loop and the report. No model needed."""

import argparse
import json
import random

import pytest

from bench import datasets, load, metrics, report, roofline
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


def test_rate_kept_is_reported_only_when_requests_arrive_over_time():
    at_once = metrics.summarize([record([1.0, 2.0])], duration=2.0)
    assert "rate_kept_percent" not in at_once
    spread = [record([1.0, 2.0]), record([9.0, 10.0], arrival=8.0)]
    assert metrics.summarize(spread, duration=10.0)["rate_kept_percent"] == pytest.approx(80.0)


def test_workloads_are_seeded_and_hashed():
    a = datasets.random_dataset(5, 32, 8, 0.5, seed=1, vocab_size=5000)
    assert a == datasets.random_dataset(5, 32, 8, 0.5, seed=1, vocab_size=5000)
    other = datasets.random_dataset(5, 32, 8, 0.5, seed=2, vocab_size=5000)
    assert datasets.workload_hash(a) != datasets.workload_hash(other)
    shared = datasets.shared_prefix_dataset(4, 16, 8, 4, 0.0, seed=1, vocab_size=5000)
    assert len({tuple(r.prompt_ids[:16]) for r in shared}) == 1


def shared_args(**overrides):
    values = dict(dataset="shared-prefix", num_prompts=6, prefix_len=32, input_len=8, output_len=3,
                  range_ratio=0.0, seed=0, cold=False, num_warmups=2, repeats=1, label="t", model="m",
                  output_range=None, long_fraction=0.0, long_input_len=64, prefix_groups=1)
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


def test_one_group_and_no_long_prompts_leave_a_workload_unchanged():
    plain = datasets.from_args(shared_args(dataset="random"), 5000, seed=0)
    assert plain == datasets.random_dataset(6, 8, 3, 0.0, seed=0, vocab_size=5000)
    assert datasets.from_args(shared_args(), 5000, seed=0) == \
        datasets.shared_prefix_dataset(6, 32, 8, 3, 0.0, seed=0, vocab_size=5000)


def test_long_prompts_and_output_range():
    args = shared_args(dataset="random", num_prompts=40, long_fraction=0.1, output_range=[2, 9])
    requests = datasets.from_args(args, 5000, seed=0)
    assert sorted(len(r.prompt_ids) for r in requests) == [8] * 36 + [64] * 4
    assert {r.max_tokens for r in requests} <= set(range(2, 10)) and len({r.max_tokens for r in requests}) > 3


def test_prefix_groups_are_shared_and_warmup_covers_each():
    args = shared_args(num_prompts=60, prefix_groups=4)
    measured = {tuple(r.prompt_ids[:32]) for r in datasets.from_args(args, 5000, seed=0)}
    warmup = {tuple(r.prompt_ids[:32]) for r in datasets.warmup_from_args(args, 5000, seed=0, count=4)}
    assert len(measured) == 4 and warmup == measured
    with pytest.raises(ValueError):
        load.run_load(shared_args(prefix_groups=8), "throughput", lambda requests: requests, {})


def test_long_and_short_requests_are_also_summarized_apart():
    long = RequestRecord(1, 100, 2, 0.0, token_times=[5.0, 6.0], finished="length")
    summary = metrics.summarize([record([1.0, 1.5]), long], 6.0, long_from=100)
    assert summary["short"]["ttft_ms"]["p50"] == pytest.approx(1000) and summary["long"]["ttft_ms"]["p50"] == pytest.approx(5000)


def test_report_draws_the_shared_prefix_table(tmp_path):
    metrics.save_json(tmp_path / "stage-06" / "prefix-75.json", {
        "label": "stage-06", "name": "prefix-75", "mode": "serve", "workload": "w-warm",
        "summary": {"ttft_ms": {"p50": 40.0}, "prefix_hit_percent": 74.0}})
    assert "| 75 | 40.0 (74.0) |" in report.build(tmp_path, charts=False)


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
    write(tmp_path, "stage-00", "abc", 100.0)
    write(tmp_path, "stage-01", "abc", 150.0)
    write(tmp_path, "stage-02", "zzz", 900.0)
    text = report.build(tmp_path, charts=False)
    assert "150.0 (+50%)" in text
    assert text.count("## throughput") == 2 and "900.0 (" not in text
    json.loads((tmp_path / "stage-00" / "throughput.json").read_text())


def test_report_shows_percentiles_and_marks_a_saturated_run(tmp_path):
    for label, p50, kept in (("stage-00", 200.0, 50.0), ("stage-01", 100.0, 98.0)):
        metrics.save_json(tmp_path / label / "serve.json", {
            "label": label, "name": "serve", "mode": "serve", "workload": "w",
            "summary": {"ttft_ms": {"p50": p50, "p90": 300.0, "p99": None}, "rate_kept_percent": kept}})
    text = report.build(tmp_path, charts=False)
    assert "| stage-00 | 200.0 / 300.0 / - | 50 **saturated** |" in text
    assert "| stage-01 | 100.0 / 300.0 / - (-50%) | 98 |" in text
    assert "prefix hit" not in text  # no run has it


def test_report_lines_up_decode_step_by_prompt_length(tmp_path):
    for label, ms in (("stage-00", 80.0), ("stage-01", 40.0)):
        metrics.save_json(tmp_path / label / "ctx-512.json", {
            "label": label, "name": "ctx-512", "mode": "latency", "workload": "w", "config": {"input_len": 512},
            "summary": {"decode_step_ms": {"p50": ms}}})
    text = report.build(tmp_path, charts=False)
    assert "## Decode step by sequence length" in text and "| 512 | 80.0 | 40.0 (-50%) |" in text


CFG = argparse.Namespace(num_layers=2, hidden_size=8, intermediate_size=16, num_heads=2, num_kv_heads=1,
                         head_dim=4, vocab_size=100)


def test_step_cost_counts_weights_once_and_kv_per_request():
    layers, head, pair = 2 * 8 * (16 + 8 + 48), 800, 2 * 2 * 8
    flops, read = roofline.step_cost(CFG, batch=3, context=10, cached=True)
    assert flops == 2 * 3 * (layers + head + pair * 10)
    assert read == (layers + head) * 2 + 3 * 10 * 2 * 2 * 4 * 2
    flops, read = roofline.step_cost(CFG, batch=1, context=10, cached=False)
    assert flops == 2 * (layers * 10 + head + pair * 55) and read == (layers + head) * 2


def test_bound_and_busy_time():
    assert roofline.bound(100.0, 10.0, peak_flops=100.0, bandwidth=100.0) == ("compute", 1.0)
    assert roofline.bound(10.0, 200.0, peak_flops=100.0, bandwidth=100.0) == ("memory", 2.0)
    assert roofline.busy_time([(0, 2), (1, 3), (5, 6)]) == 4


def test_window_times_the_stretch_after_the_first_tokens():
    class Counting(FakeEngine):
        def reset(self, keep_cache=False):
            self.stepped = 0

        def step(self):
            self.stepped += 1
            return super().step()

    eng = Counting()
    seconds, steps = roofline.window(eng, [Request(0, [1], 10), Request(1, [1], 10)], skip=2, measure=5)
    assert steps == 5 and seconds >= 0 and eng.stepped == 10 and not eng.has_unfinished()


def test_report_puts_roofline_points_in_a_table(tmp_path):
    point = dict(batch=1, length=128, gflop=1.2, gb=1.2, intensity=1.0, limit="memory", floor_ms=6.0,
                 step_ms=40.0, busy_ms=None, of_ceiling_percent=15.0, achieved_gflops=30.0)
    metrics.save_json(tmp_path / "stage-01" / "roofline.json", {
        "label": "stage-01", "name": "roofline", "mode": "roofline", "workload": "w",
        "summary": {"peak_gflops": 5000.0, "bandwidth_gb_s": 200.0, "points": [point]}})
    text = report.build(tmp_path, charts=False)
    assert "| stage-01 | 1 | 128 | 1.20 | 1.20 | 1.0 | memory | 6.0 | 40.0 | 15 | - |" in text
    assert "5000 GFLOP/s and 200 GB/s" in text
    assert "AI (FLOP/byte)" in text and "Ridge point: 25 FLOP/byte" in text
    assert report.number(0.131) == "0.131" and report.number(0.0) == "0.0"
