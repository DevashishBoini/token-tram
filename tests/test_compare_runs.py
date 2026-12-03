"""Comparing benchmark runs: label parsing, rows, the table and the charts. Synthetic results only."""

import argparse
from pathlib import Path

import pytest

from bench.compare_runs import parse_runs, plot, rows_of, table

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def config(prompt_len, concurrency, e2e, engine=None):
    s = {"prompt_len": prompt_len, "concurrency": concurrency, "e2e_p50_s": e2e,
         "ttft_p50_s": 0.1, "output_tok_per_s": 100.0 / e2e}
    if engine is not None:
        s["engine"] = engine
    return {"summary": s}


def test_parse_runs_splits_label_and_path():
    assert parse_runs(["overlap=results/a.json"]) == [("overlap", Path("results/a.json"))]


@pytest.mark.parametrize("bad", ["no-equals", "=path", "label="])
def test_parse_runs_rejects_missing_parts(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_runs([bad])


def test_rows_carry_engine_figures_when_present():
    rows = rows_of("overlap", [
        config(128, 1, 2.0, engine={"avg_decode_batch": 1.0, "chunked_pieces": 0}),
        config(128, 16, 8.0),
    ])
    assert rows[0]["avg_decode_batch"] == 1.0 and rows[0]["chunked_pieces"] == 0
    assert rows[1]["avg_decode_batch"] is None and rows[1]["chunked_pieces"] is None


def test_table_has_one_line_per_row_and_marks_missing_engine_figures():
    rows = rows_of("overlap", [config(128, 1, 2.0), config(512, 16, 9.0, {"avg_decode_batch": 7.5,
                                                                          "chunked_pieces": 16})])
    text = table(rows)
    assert len(text.splitlines()) == 2 + 2  # header, rule, two rows
    assert "n/a" in text and "7.50" in text


def test_plot_writes_a_png_per_chart(tmp_path):
    rows = rows_of("overlap", [config(128, 1, 2.0), config(128, 16, 8.0)])
    rows += rows_of("no-overlap", [config(128, 1, 2.5), config(128, 16, 12.0)])
    path = tmp_path / "latency.png"
    plot(rows, [("e2e_p50_s", "E2E p50"), ("ttft_p50_s", "TTFT p50")], "Latency", "seconds", path)
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_table_shows_preemptions_and_prefix_hits():
    rows = rows_of("prefix", [config(128, 16, 4.0, {"avg_decode_batch": 9.0, "chunked_pieces": 0,
                                                    "preemptions": 3, "prefix_hit_rate": 0.75})])
    line = table(rows).splitlines()[-1]
    assert line.split()[-2:] == ["3", "75%"]
    assert table(rows_of("old", [config(128, 1, 2.0)])).splitlines()[-1].split()[-2:] == ["n/a", "n/a"]
