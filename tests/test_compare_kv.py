"""Cache vs no-cache comparison: pairing, table, charts, and reading result files. No model needed."""

import json

import pytest

from bench.compare_kv import format_table, load_run, pair_runs, plot_itl, plot_memory

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
GIB = 2**30


def summary(prompt_len, output_len, itl_ms, e2e_s, peak_bytes=None):
    return {
        "prompt_len": prompt_len,
        "output_len": output_len,
        "itl_mean_s": itl_ms / 1000,
        "e2e_p50_s": e2e_s,
        "peak_memory_bytes": peak_bytes,
    }


CACHE = {
    (128, 64): summary(128, 64, 20.0, 1.3, 2 * GIB),
    (128, 256): summary(128, 256, 20.5, 5.3, 2 * GIB),
    (512, 64): summary(512, 64, 21.0, 1.4, 2 * GIB),
}
NOCACHE = {
    (128, 64): summary(128, 64, 22.0, 1.5, 2 * GIB),
    (128, 256): summary(128, 256, 45.0, 11.5, 2 * GIB),
    (512, 256): summary(512, 256, 60.0, 15.4, 2 * GIB),  # not in the cache run: must be dropped
}


def write_result(path, use_cache, configs):
    payload = {
        "protocol": {"kv_cache": use_cache},
        "configs": [{"summary": s} for s in configs.values()],
    }
    path.write_text(json.dumps(payload))
    return path


def test_pair_runs_keeps_only_shared_configs_and_computes_speedup():
    rows = pair_runs(CACHE, NOCACHE)
    assert [(r["prompt_len"], r["output_len"]) for r in rows] == [(128, 64), (128, 256)]
    long_row = rows[1]
    assert long_row["speedup"] == pytest.approx(11.5 / 5.3)
    assert long_row["itl_nocache_ms"] == pytest.approx(45.0)
    assert long_row["peak_cache_gib"] == pytest.approx(2.0)


def test_pair_runs_handles_missing_memory_and_itl():
    cache = {(128, 1): {"prompt_len": 128, "output_len": 1, "e2e_p50_s": 0.1}}
    nocache = {(128, 1): {"prompt_len": 128, "output_len": 1, "e2e_p50_s": 0.2}}
    row = pair_runs(cache, nocache)[0]
    assert row["peak_cache_gib"] is None
    assert row["itl_cache_ms"] != row["itl_cache_ms"]  # NaN: no gaps in a 1-token output


def test_format_table_has_one_line_per_pair():
    table = format_table(pair_runs(CACHE, NOCACHE))
    lines = table.splitlines()
    assert len(lines) == 2 + 2  # header, rule, two rows
    assert "2.17x" in lines[-1]  # 11.5 / 5.3 for the 256-token row


def test_load_run_reads_the_kv_flag_from_protocol(tmp_path):
    on = write_result(tmp_path / "on.json", True, CACHE)
    off = write_result(tmp_path / "off.json", False, NOCACHE)
    assert load_run(on)[0] is True
    assert load_run(off)[0] is False
    assert (128, 256) in load_run(off)[1]


def test_plot_itl_writes_png(tmp_path):
    path = tmp_path / "kv_itl.png"
    plot_itl(pair_runs(CACHE, NOCACHE), path)
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_plot_memory_writes_png(tmp_path):
    path = tmp_path / "kv_memory.png"
    assert plot_memory(pair_runs(CACHE, NOCACHE), path) is True
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_plot_memory_skips_runs_without_peak_memory(tmp_path):
    cpu_cache = {k: {**v, "peak_memory_bytes": None} for k, v in CACHE.items()}
    cpu_nocache = {k: {**v, "peak_memory_bytes": None} for k, v in NOCACHE.items()}
    path = tmp_path / "kv_memory.png"
    assert plot_memory(pair_runs(cpu_cache, cpu_nocache), path) is False
    assert not path.exists()
