"""Result files -> RESULTS.md tables and charts.

Rows are labels (stages), in name order. Only runs of the same workload share a table, so a number is
never compared with one measured under a different load. The change column is against the row above.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from bench.metrics import PERCENTILES, SATURATED_BELOW_PERCENT

# (column title, path into "summary"). A path to a distribution is shown as p50 / p90 / p99.
COLUMNS = {
    "serve": [("TTFT ms", "ttft_ms"), ("TPOT ms", "tpot_ms"), ("ITL ms", "itl_ms"), ("E2E ms", "e2el_ms"),
              ("short ITL ms", "short.itl_ms"), ("long TTFT ms", "long.ttft_ms"),
              ("out tok/s", "output_throughput"), ("rate kept %", "rate_kept_percent"),
              ("shared %", "shared_percent"), ("prefix hit %", "prefix_hit_percent"),
              ("preemptions", "engine.preemptions"), ("decode batch", "engine.avg_decode_batch"),
              ("wasted tok", "wasted_tokens")],
    "throughput": [("req/s", "request_throughput"), ("out tok/s", "output_throughput"),
                   ("total tok/s", "total_token_throughput"), ("TTFT ms", "ttft_ms"), ("E2E ms", "e2el_ms"),
                   ("short ITL ms", "short.itl_ms"), ("long TTFT ms", "long.ttft_ms"),
                   ("shared %", "shared_percent"), ("prefix hit %", "prefix_hit_percent"),
                   ("preemptions", "engine.preemptions"), ("decode batch", "engine.avg_decode_batch")],
    "latency": [("prefill p50", "prefill_ms.p50"), ("decode step p50", "decode_step_ms.p50"),
                ("batch p50", "batch_ms.p50")],
    "coldstart": [("to ready", "process_start_to_ready_ms.p50"), ("weights", "weights_load_ms.p50"),
                  ("engine init", "engine_init_ms.p50"), ("1st TTFT", "first_request_ttft_ms.p50"),
                  ("2nd TTFT", "second_request_ttft_ms.p50")],
}


def lookup(summary: dict, path: str) -> float | dict | None:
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


def number(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if 0 < abs(value) < 1 else f"{value:.1f}"


def cell(value: float | dict | None, previous: float | dict | None) -> str:
    if isinstance(value, dict):
        text = " / ".join(number(value.get(f"p{p}")) for p in PERCENTILES)
        value, previous = value.get("p50"), (previous or {}).get("p50")
    else:
        text = number(value)
    if value is not None and previous:
        text += f" ({(value - previous) / previous:+.0%})"
    return text


def table(mode: str, by_label: dict[str, dict]) -> str:
    """One row per label. A column no run has a value for is left out."""
    rows = {label: {**r["summary"], "engine": r.get("engine", {})} for label, r in by_label.items()}
    columns = [(title, path) for title, path in COLUMNS[mode]
               if any(lookup(row, path) is not None for row in rows.values())]
    lines = ["| run | " + " | ".join(title for title, _ in columns) + " |",
             "|---" * (len(columns) + 1) + "|"]
    previous: dict = {}
    for label in sorted(rows):
        summary = rows[label]
        cells = []
        for _, path in columns:
            value = lookup(summary, path)
            if path == "rate_kept_percent" and value is not None:
                saturated = value < SATURATED_BELOW_PERCENT
                cells.append(f"{value:.0f}" + (" **saturated**" if saturated else ""))
            else:
                cells.append(cell(value, lookup(previous, path)))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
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


def context_sweep(groups: dict, root: Path, charts: bool) -> list[str]:
    """Decode step time against sequence length, from the latency runs named ctx-<length>."""
    steps: dict[str, dict[int, float]] = defaultdict(dict)  # label -> length -> ms
    for (mode, name, _), by_label in groups.items():
        if mode != "latency" or not name.startswith("ctx-"):
            continue
        for label, result in by_label.items():
            value = lookup(result["summary"], "decode_step_ms.p50")
            if value is not None:
                steps[label][int(result["config"]["input_len"])] = value
    if not steps:
        return []
    labels = sorted(steps)
    lengths = sorted({n for by_length in steps.values() for n in by_length})
    lines = ["| prompt tokens | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    for n in lengths:
        previous, cells = None, []
        for label in labels:
            value = steps[label].get(n)
            cells.append(cell(value, previous))
            previous = value
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    section = ["", "## Decode step by sequence length", "", "\n".join(lines)]
    if charts:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for label in labels:
            xs = sorted(steps[label])
            ax.plot(xs, [steps[label][n] for n in xs], marker="o", label=label)
        ax.set_title("Decode step p50 against prompt length")
        ax.set_xlabel("prompt tokens")
        ax.set_ylabel("milliseconds")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(root / "decode-step-by-length.png", dpi=150)
        plt.close(fig)
        section += ["", "![decode step by length](decode-step-by-length.png)"]
    return section


def prefix_sweep(groups: dict, root: Path, charts: bool) -> list[str]:
    """TTFT and hit rate against the shared part of the prompt, from the serving runs named
    prefix-<percent shared>, warm cache only."""
    points: dict[str, dict[int, tuple]] = defaultdict(dict)  # label -> percent -> (TTFT p50, hit %)
    for (mode, name, workload), by_label in groups.items():
        found = re.fullmatch(r"prefix-(\d+)", name)
        if mode != "serve" or not found or not workload.endswith("-warm"):
            continue
        for label, result in by_label.items():
            summary = result["summary"]
            points[label][int(found[1])] = (lookup(summary, "ttft_ms.p50"), lookup(summary, "prefix_hit_percent"))
    if not points:
        return []
    labels = sorted(points)
    shares = sorted({n for by_share in points.values() for n in by_share})
    lines = ["| shared % | " + " | ".join(f"{l}: TTFT p50 ms (hit %)" for l in labels) + " |",
             "|---" * (len(labels) + 1) + "|"]
    for n in shares:
        cells = []
        for label in labels:
            ttft, hit = points[label].get(n, (None, None))
            cells.append(f"{number(ttft)} ({number(hit)})")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    section = ["", "## Shared prefix: TTFT by shared share", "", "\n".join(lines)]
    if charts:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for label in labels:
            xs = sorted(points[label])
            ax.plot(xs, [points[label][n][0] for n in xs], marker="o", label=label)
        ax.set_title("TTFT p50 against the shared part of the prompt")
        ax.set_xlabel("shared %")
        ax.set_ylabel("milliseconds")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(root / "ttft-by-shared-prefix.png", dpi=150)
        plt.close(fig)
        section += ["", "![TTFT by shared prefix](ttft-by-shared-prefix.png)"]
    return section


def roofline_section(groups: dict, root: Path, charts: bool) -> list[str]:
    """Each stage's decode steps against the ceilings measured in the same run."""
    section = []
    for (mode, name, workload), by_label in sorted(groups.items()):
        if mode != "roofline":
            continue
        lines = ["| run | batch | length | GFLOP | GB read | AI (FLOP/byte) | limit | floor ms | step ms "
                 "| % of ceiling | GPU busy ms |", "|---" * 11 + "|"]
        for label in sorted(by_label):
            for p in by_label[label]["summary"]["points"]:
                lines.append(
                    f"| {label} | {p['batch']} | {p['length']} | {p['gflop']:.2f} | {p['gb']:.2f} "
                    f"| {p['intensity']:.1f} | {p['limit']} | {p['floor_ms']:.1f} | {p['step_ms']:.1f} "
                    f"| {p['of_ceiling_percent']:.0f} | {number(p['busy_ms'])} |")
        ceilings = ", ".join(f"{label} {r['summary']['peak_gflops']:.0f} GFLOP/s and "
                             f"{r['summary']['bandwidth_gb_s']:.0f} GB/s" for label, r in sorted(by_label.items()))
        peak, bandwidth = median_ceilings(by_label)
        ridge = (f"Ridge point: {peak / bandwidth:.0f} FLOP/byte. A step with lower arithmetic intensity (AI) "
                 "is limited by memory, one with higher by compute.")
        section += ["", f"## {name}", "", f"Measured ceilings: {ceilings}. {ridge}", "", "\n".join(lines)]
        if charts:
            file = f"{name}-{workload}.png"
            roofline_chart(root / file, name, by_label)
            section += ["", f"![roofline]({file})"]
    return section


def median_ceilings(by_label: dict[str, dict]) -> tuple[float, float]:
    """Peak GFLOP/s and bandwidth in GB/s over the stages in one table."""
    return tuple(statistics.median(r["summary"][key] for r in by_label.values())
                 for key in ("peak_gflops", "bandwidth_gb_s"))


def roofline_chart(path: Path, title: str, by_label: dict[str, dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = [p for r in by_label.values() for p in r["summary"]["points"]]
    peak, bandwidth = median_ceilings(by_label)
    low = min(p["intensity"] for p in points) / 2
    high = max(max(p["intensity"] for p in points), peak / bandwidth) * 2
    xs = [low * (high / low) ** (i / 200) for i in range(201)]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, [min(peak, x * bandwidth) for x in xs], color="black", label="ceiling")
    for label in sorted(by_label):
        own = by_label[label]["summary"]["points"]
        ax.scatter([p["intensity"] for p in own], [p["achieved_gflops"] for p in own], label=label)
        for p in own:
            ax.annotate(f"b{p['batch']}/{p['length']}", (p["intensity"], p["achieved_gflops"]), fontsize=7)
    ax.axvline(peak / bandwidth, color="gray", linestyle="--", label=f"ridge, AI {peak / bandwidth:.0f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"{title}: decode steps under the GPU's ceilings")
    ax.set_xlabel("arithmetic intensity (FLOPs per byte read)")
    ax.set_ylabel("achieved GFLOP/s")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build(root: Path, charts: bool = True) -> str:
    sections = ["# Benchmark results", "",
                "Times are in milliseconds; three values are p50 / p90 / p99. Brackets show the change "
                "(of p50) against the row above."]
    groups = load_results(root)
    sections += context_sweep(groups, root, charts)
    sections += prefix_sweep(groups, root, charts)
    sections += roofline_section(groups, root, charts)
    for (mode, name, workload), by_label in sorted(groups.items()):
        if mode == "roofline":
            continue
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
