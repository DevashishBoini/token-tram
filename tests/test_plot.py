"""Chart helpers: ITL-by-position math and chart files. No model needed."""

import pytest

from bench.plot import itl_by_position, plot_itl, plot_itl_vs_output, plot_latency

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

CONFIGS = [
    {
        "summary": {"prompt_len": 128, "output_len": 64, "ttft_p50_s": 0.1, "e2e_p50_s": 2.0, "itl_mean_s": 0.02},
        "requests": [{"token_times": [0.0, 0.01, 0.03, 0.06]}],
    },
    {
        "summary": {"prompt_len": 512, "output_len": 64, "ttft_p50_s": 0.4, "e2e_p50_s": 5.0, "itl_mean_s": 0.03},
        "requests": [{"token_times": [0.0, 0.02, 0.05, 0.09]}],
    },
    {  # a second output length for the same prompt: one more pair of latency lines
        "summary": {"prompt_len": 128, "output_len": 256, "ttft_p50_s": 0.1, "e2e_p50_s": 6.0, "itl_mean_s": 0.021},
        "requests": [{"token_times": [0.0, 0.01, 0.03, 0.06]}],
    },
]


def test_itl_by_position_pools_requests_by_token_number():
    requests = [
        {"token_times": [0.0, 1.0, 3.0]},  # gaps 1.0 (to token 2), 2.0 (to token 3)
        {"token_times": [0.0, 3.0, 4.0]},  # gaps 3.0 (to token 2), 1.0 (to token 3)
    ]
    result = dict(itl_by_position(requests))
    assert result[2] == pytest.approx(2.0)
    assert result[3] == pytest.approx(1.5)


def test_itl_by_position_empty_for_single_token():
    assert itl_by_position([{"token_times": [0.0]}]) == []


def test_plot_itl_writes_png(tmp_path):
    path = tmp_path / "itl.png"
    plot_itl(CONFIGS, path)
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_plot_latency_writes_png(tmp_path):
    path = tmp_path / "latency.png"
    plot_latency(CONFIGS, path)
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_plot_itl_vs_output_writes_png(tmp_path):
    path = tmp_path / "itl_vs_output.png"
    plot_itl_vs_output(CONFIGS, path)
    assert path.read_bytes().startswith(PNG_MAGIC)
