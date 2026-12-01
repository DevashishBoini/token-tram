"""Stage 4 comparison: KV cache on against off, from two bench.run result files.

    poetry run python -m bench.compare_kv \
        results/stage-04-<commit>/result.json \
        results/stage-04-nocache-<commit>/result.json

The two files can be given in either order: each run says whether it used the cache
(protocol.kv_cache), so the script does not depend on folder names.

Prints one row per (prompt length, output length) and writes two charts into --out
(default results/stage-04-compare):
  kv_itl.png     mean ITL against output length. Cache: solid line. No cache: dashed.
                 With the cache it should stay flat as output grows.
  kv_memory.png  peak allocated memory against output length, same line styles.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed on the GPU VM
import matplotlib.pyplot as plt  # noqa: E402

GIB = 2**30


def load_run(path: Path) -> tuple[bool, dict[tuple[int, int], dict]]:
    """Returns (whether the run used the KV cache, summaries keyed by (prompt_len, output_len))."""
    result = json.loads(path.read_text())
    use_cache = bool(result["protocol"]["kv_cache"])
    rows = {
        (cfg["summary"]["prompt_len"], cfg["summary"]["output_len"]): cfg["summary"]
        for cfg in result["configs"]
    }
    return use_cache, rows


def pair_runs(cache: dict, nocache: dict) -> list[dict]:
    """One row per configuration that both runs measured, sorted by prompt then output length."""
    rows = []
    for key in sorted(set(cache) & set(nocache)):
        c, n = cache[key], nocache[key]
        rows.append({
            "prompt_len": key[0],
            "output_len": key[1],
            "itl_cache_ms": c.get("itl_mean_s", float("nan")) * 1000,
            "itl_nocache_ms": n.get("itl_mean_s", float("nan")) * 1000,
            "e2e_cache_s": c["e2e_p50_s"],
            "e2e_nocache_s": n["e2e_p50_s"],
            "speedup": n["e2e_p50_s"] / c["e2e_p50_s"],
            "peak_cache_gib": _to_gib(c.get("peak_memory_bytes")),
            "peak_nocache_gib": _to_gib(n.get("peak_memory_bytes")),
        })
    return rows


def format_table(rows: list[dict]) -> str:
    header = (f"{'prompt':>6} {'output':>6} | {'ITL cache':>10} {'ITL no-cache':>13} | "
              f"{'E2E p50 cache':>14} {'no-cache':>10} {'speedup':>8} | "
              f"{'peak cache':>11} {'no-cache':>9}")
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['prompt_len']:>6} {r['output_len']:>6} | "
            f"{r['itl_cache_ms']:>7.2f} ms {r['itl_nocache_ms']:>8.2f} ms | "
            f"{r['e2e_cache_s']:>11.2f} s {r['e2e_nocache_s']:>7.2f} s {r['speedup']:>7.2f}x | "
            f"{_fmt_gib(r['peak_cache_gib']):>11} {_fmt_gib(r['peak_nocache_gib']):>9}"
        )
    return "\n".join(lines)


def _to_gib(num_bytes: int | None) -> float | None:
    return num_bytes / GIB if num_bytes is not None else None


def _fmt_gib(gib: float | None) -> str:
    return f"{gib:.2f} GiB" if gib is not None else "n/a"


def _plot_pair(rows: list[dict], cache_key: str, nocache_key: str, scale: float,
               title: str, ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for prompt_len in sorted({r["prompt_len"] for r in rows}):
        pts = sorted((r for r in rows if r["prompt_len"] == prompt_len), key=lambda r: r["output_len"])
        xs = [r["output_len"] for r in pts]
        cache_vals = [r[cache_key] * scale for r in pts]
        nocache_vals = [r[nocache_key] * scale for r in pts]
        if all(v != v for v in cache_vals + nocache_vals):  # every value is NaN: nothing to draw
            continue
        line, = ax.plot(xs, cache_vals, marker="o", label=f"prompt {prompt_len}, cache")
        ax.plot(xs, nocache_vals, marker="s", linestyle="--", color=line.get_color(),
                label=f"prompt {prompt_len}, no cache")
    ax.set_title(title)
    ax.set_xlabel("output length (tokens)")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({r["output_len"] for r in rows}))
    ax.set_xticklabels([str(o) for o in sorted({r["output_len"] for r in rows})])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_itl(rows: list[dict], path: Path) -> None:
    _plot_pair(rows, "itl_cache_ms", "itl_nocache_ms", 1.0,
               "Mean inter-token latency: KV cache vs none", "mean ITL (ms)", path)


def plot_memory(rows: list[dict], path: Path) -> bool:
    """Returns False, and writes nothing, when the runs recorded no peak memory (CPU runs)."""
    with_mem = [r for r in rows if r["peak_cache_gib"] is not None and r["peak_nocache_gib"] is not None]
    if not with_mem:
        return False
    _plot_pair(with_mem, "peak_cache_gib", "peak_nocache_gib", 1.0,
               "Peak memory: KV cache vs none", "peak allocated (GiB)", path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs=2, type=Path, help="two stage-04 result.json files, cache and no-cache")
    parser.add_argument("--out", type=Path, default=Path("results/stage-04-compare"))
    args = parser.parse_args()

    (first_cache, first), (second_cache, second) = load_run(args.results[0]), load_run(args.results[1])
    if first_cache == second_cache:
        parser.error("need one run with the KV cache and one without (check protocol.kv_cache)")
    cache, nocache = (first, second) if first_cache else (second, first)

    rows = pair_runs(cache, nocache)
    if not rows:
        parser.error("the two runs share no (prompt length, output length) configuration")
    print(format_table(rows))

    args.out.mkdir(parents=True, exist_ok=True)
    itl_path = args.out / "kv_itl.png"
    memory_path = args.out / "kv_memory.png"
    plot_itl(rows, itl_path)
    print(f"\nwrote {itl_path}")
    if plot_memory(rows, memory_path):
        print(f"wrote {memory_path}")


if __name__ == "__main__":
    main()
