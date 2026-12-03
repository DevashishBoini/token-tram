"""Result files -> RESULTS.md tables and charts.

Rows are labels (rungs), in name order. Only runs of the same workload share a table, so a number is
never compared with one measured under a different load. The change column is against the row above.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

# (column title, path into "summary", True if higher is better)
COLUMNS = {
    "serve": [("TTFT p50", "ttft_ms.p50", False), ("TTFT p99", "ttft_ms.p99", False),
              ("TPOT p50", "tpot_ms.p50", False), ("ITL p99", "itl_ms.p99", False),
              ("E2E p50", "e2el_ms.p50", False), ("out tok/s", "output_throughput", True),
              ("prefix hit %", "prefix_hit_percent", True)],
    "throughput": [("req/s", "request_throughput", True), ("out tok/s", "output_throughput", True),
                   ("total tok/s", "total_token_throughput", True), ("E2E p50", "e2el_ms.p50", False),
                   ("prefix hit %", "prefix_hit_percent", True)],
    "latency": [("prefill p50", "prefill_ms.p50", False), ("decode step p50", "decode_step_ms.p50", False),
                ("batch p50", "batch_ms.p50", False)],
    "coldstart": [("to ready", "process_start_to_ready_ms.p50", False),
                  ("weights", "weights_load_ms.p50", False), ("engine init", "engine_init_ms.p50", False),
                  ("1st TTFT", "first_request_ttft_ms.p50", False),
                  ("2nd TTFT", "second_request_ttft_ms.p50", False)],
}


def lookup(summary: dict, path: str) -> float | None:
    value = summary
    for part in path.split("."):
        if not isinstance(value, dict) or value.get(part) is None:
            return None
        value = value[part]
    return value


def load_results(root: Path) -> dict[tuple[str, str, str], dict[str, dict]]:
    """{(mode, run name, workload): {label: result}}"""
    groups: dict[tuple[str, str, str], dict[str, dict]] = defaultdict(dict)
    for path in sorted(root.glob("*/*.json")):
        result = json.loads(path.read_text())
        groups[(result["mode"], result["name"], result["workload"])][result["label"]] = result
    return groups


def cell(value: float | None, previous: float | None) -> str:
    if value is None:
        return "-"
    text = f"{value:.1f}"
    if previous:
        text += f" ({(value - previous) / previous:+.0%})"
    return text


def table(mode: str, by_label: dict[str, dict]) -> str:
    columns = COLUMNS[mode]
    lines = ["| run | " + " | ".join(c[0] for c in columns) + " |",
             "|---" * (len(columns) + 1) + "|"]
    previous: dict = {}
    for label in sorted(by_label):
        summary = by_label[label]["summary"]
        values = [cell(lookup(summary, p), lookup(previous, p)) for _, p, _ in columns]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
        previous = summary
    return "\n".join(lines)


def chart(path: Path, title: str, ylabel: str, labels: list[str], series: dict[str, list[float | None]]) -> None:
    import matplotlib

    matplotlib.use("Agg")  # render to files: the GPU machine has no display
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.1), 4.5))
    width = 0.8 / len(series)
    for i, (name, values) in enumerate(series.items()):
        ax.bar([x + i * width for x in range(len(labels))], [v or 0 for v in values], width, label=name)
    ax.set_xticks([x + width * (len(series) - 1) / 2 for x in range(len(labels))])
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build(root: Path, charts: bool = True) -> str:
    sections = ["# Benchmark results", "",
                "Times are in milliseconds. Brackets show the change against the row above."]
    for (mode, name, workload), by_label in sorted(load_results(root).items()):
        sections += ["", f"## {name}", "", f"Mode `{mode}`, workload `{workload}`.", "", table(mode, by_label)]
        if not charts:
            continue
        labels = sorted(by_label)
        summaries = [by_label[l]["summary"] for l in labels]
        if mode in ("serve", "throughput"):
            file = f"{name}-{workload}-throughput.png"
            chart(root / file, f"{name}: output throughput", "tokens per second", labels,
                  {"output tok/s": [lookup(s, "output_throughput") for s in summaries]})
            sections += ["", f"![throughput]({file})"]
        if mode == "serve":
            file = f"{name}-{workload}-latency.png"
            chart(root / file, f"{name}: latency", "milliseconds", labels,
                  {"TTFT p50": [lookup(s, "ttft_ms.p50") for s in summaries],
                   "TPOT p50": [lookup(s, "tpot_ms.p50") for s in summaries]})
            sections += ["", f"![latency]({file})"]
    return "\n".join(sections) + "\n"


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--no-charts", action="store_true")


def run(args: argparse.Namespace) -> None:
    path = args.out / "RESULTS.md"
    args.out.mkdir(parents=True, exist_ok=True)
    path.write_text(build(args.out, charts=not args.no_charts))
    print(f"wrote {path}")
