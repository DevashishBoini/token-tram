"""Compare several HTTP benchmark runs on the same charts.

    poetry run python -m bench.compare_runs \
        overlap=results/stage-05-completions-<commit>/result.json \
        no-overlap=results/stage-05-nooverlap-completions-<commit>/result.json \
        chunked=results/stage-05-chunk-completions-<commit>/result.json

Each argument is label=path. Writes into --out (default results/stage-05-compare):
  compare_latency.png     E2E p50 and TTFT p50 against concurrency.
  compare_throughput.png  output tok/s against concurrency.
and prints one table row per (run, prompt length, concurrency), with the engine's average decode
batch and chunked prefill pieces when the run has step statistics.
Lines are per run and prompt length, so runs with different prompts can share a chart.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed on the GPU VM
import matplotlib.pyplot as plt  # noqa: E402


def parse_runs(items: list[str]) -> list[tuple[str, Path]]:
    runs = []
    for item in items:
        label, sep, path = item.partition("=")
        if not sep or not label or not path:
            raise argparse.ArgumentTypeError(f"expected label=path, got {item!r}")
        runs.append((label, Path(path)))
    return runs


def rows_of(label: str, configs: list[dict]) -> list[dict]:
    """One flat row per configuration, with the engine's step figures when present."""
    rows = []
    for cfg in configs:
        s = cfg["summary"]
        engine = s.get("engine", {})
        rows.append({
            "run": label,
            "prompt_len": s["prompt_len"],
            "concurrency": s["concurrency"],
            "e2e_p50_s": s["e2e_p50_s"],
            "ttft_p50_s": s["ttft_p50_s"],
            "output_tok_per_s": s["output_tok_per_s"],
            "avg_decode_batch": engine.get("avg_decode_batch"),
            "chunked_pieces": engine.get("chunked_pieces"),
            "utilization": engine.get("utilization"),
            "preemptions": engine.get("preemptions"),
            "prefix_hit_rate": engine.get("prefix_hit_rate"),
        })
    return rows


def table(rows: list[dict]) -> str:
    header = (f"{'run':<12} {'prompt':>6} {'conc':>4} | {'E2E p50':>9} {'TTFT p50':>9} "
              f"{'tok/s':>8} | {'decode batch':>12} {'chunks':>6} {'KV used/alloc':>13} "
              f"{'preempt':>7} {'prefix hit':>10}")
    lines = [header, "-" * len(header)]
    for r in rows:
        batch = "n/a" if r["avg_decode_batch"] is None else f"{r['avg_decode_batch']:.2f}"
        chunks = "n/a" if r["chunked_pieces"] is None else str(r["chunked_pieces"])
        util = "n/a" if r["utilization"] is None else f"{r['utilization']:.2f}"
        preempt = "n/a" if r["preemptions"] is None else str(r["preemptions"])
        hit = "n/a" if r["prefix_hit_rate"] is None else f"{r['prefix_hit_rate']:.0%}"
        lines.append(
            f"{r['run']:<12} {r['prompt_len']:>6} {r['concurrency']:>4} | "
            f"{r['e2e_p50_s']:>8.2f}s {r['ttft_p50_s']:>8.3f}s {r['output_tok_per_s']:>8.1f} | "
            f"{batch:>12} {chunks:>6} {util:>13} {preempt:>7} {hit:>10}"
        )
    return "\n".join(lines)


def plot(rows: list[dict], series: list[tuple[str, str]], title: str, ylabel: str, path: Path) -> None:
    """Draws one line per (run, prompt length) for each (key, marker-style) in series."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    groups: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["run"], r["prompt_len"]), []).append(r)
    for (run, prompt_len), group in sorted(groups.items()):
        group.sort(key=lambda r: r["concurrency"])
        xs = [r["concurrency"] for r in group]
        for key, label in series:
            ax.plot(xs, [r[key] for r in group], marker="o",
                    linestyle="-" if key == series[0][0] else "--",
                    label=f"{label}: {run}, prompt {prompt_len}")
    levels = sorted({r["concurrency"] for r in rows})
    ax.set_title(title)
    ax.set_xlabel("concurrency (requests in flight)")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log", base=2)
    ax.set_xticks(levels)
    ax.set_xticklabels([str(c) for c in levels])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=lambda s: parse_runs([s])[0], help="label=path, one per run")
    parser.add_argument("--out", type=Path, default=Path("results/stage-05-compare"))
    args = parser.parse_args()

    rows: list[dict] = []
    for label, path in args.runs:
        configs = json.loads(path.read_text())["configs"]
        rows.extend(rows_of(label, configs))

    args.out.mkdir(parents=True, exist_ok=True)
    latency = args.out / "compare_latency.png"
    throughput = args.out / "compare_throughput.png"
    plot(rows, [("e2e_p50_s", "E2E p50"), ("ttft_p50_s", "TTFT p50")],
         "Latency vs concurrency", "seconds", latency)
    plot(rows, [("output_tok_per_s", "output tok/s")],
         "Throughput vs concurrency", "tokens per second", throughput)
    print(table(sorted(rows, key=lambda r: (r["prompt_len"], r["concurrency"], r["run"]))))
    print(f"\nwrote {latency}\nwrote {throughput}")


if __name__ == "__main__":
    main()
