"""HTTP benchmark charts, including the step charts. Synthetic results, no model needed."""

from bench.plot_http import plot_batching, plot_latency, plot_throughput, plot_timeline

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def config(prompt_len, concurrency, steps=None):
    summary = {
        "prompt_len": prompt_len, "concurrency": concurrency,
        "e2e_p50_s": 1.0, "e2e_p95_s": 1.5, "ttft_p50_s": 0.1,
        "output_tok_per_s": 20.0, "request_per_s": 0.5,
    }
    cfg = {"summary": summary}
    if steps is not None:
        summary["engine"] = {
            "prefill_steps": sum(s["kind"] == "prefill" for s in steps),
            "decode_steps": sum(s["kind"] == "decode" for s in steps),
            "avg_decode_batch": 2.0, "max_decode_batch": 3, "max_running": 3,
            "chunked_pieces": sum(s["chunked"] for s in steps),
        }
        cfg["engine_steps"] = steps
    return cfg


STEPS = [
    {"kind": "prefill", "t": 0.0, "requests": 2, "tokens": 300, "chunked": 1, "running": 2, "waiting": 3},
    {"kind": "decode", "t": 0.1, "requests": 2, "tokens": 2, "chunked": 0, "running": 2, "waiting": 3},
    {"kind": "prefill", "t": 0.2, "requests": 1, "tokens": 40, "chunked": 0, "running": 3, "waiting": 2},
    {"kind": "decode", "t": 0.3, "requests": 3, "tokens": 3, "chunked": 0, "running": 3, "waiting": 2},
]


def test_latency_and_throughput_draw_without_step_statistics(tmp_path):
    configs = [config(128, 1), config(128, 16)]
    plot_latency(configs, tmp_path / "lat.png")
    plot_throughput(configs, tmp_path / "thr.png")
    assert (tmp_path / "lat.png").read_bytes().startswith(PNG_MAGIC)
    assert (tmp_path / "thr.png").read_bytes().startswith(PNG_MAGIC)


def test_batching_chart_draws_from_step_statistics(tmp_path):
    configs = [config(128, 1, STEPS), config(128, 16, STEPS)]
    path = tmp_path / "batching.png"
    assert plot_batching(configs, path) is True
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_batching_chart_is_skipped_without_step_statistics(tmp_path):
    path = tmp_path / "batching.png"
    assert plot_batching([config(128, 1)], path) is False
    assert not path.exists()


def test_timeline_uses_the_highest_concurrency_run(tmp_path):
    low = config(128, 1, STEPS[:1])
    high = config(128, 16, STEPS)
    path = tmp_path / "timeline.png"
    assert plot_timeline([low, high], path) is True
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_timeline_is_skipped_without_a_step_timeline(tmp_path):
    path = tmp_path / "timeline.png"
    assert plot_timeline([config(128, 16)], path) is False
    assert not path.exists()
