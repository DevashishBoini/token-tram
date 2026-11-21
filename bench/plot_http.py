"""Charts for a stage 3 (HTTP) result file, written as PNG with Matplotlib.

    poetry run python -m bench.plot_http results/stage-03-<commit>/result.json

Writes two PNG files into the same run folder:
  http_latency.png     E2E p50 and p95, and TTFT p50, against concurrency.
  http_throughput.png  output tok/s and request/s against concurrency.
One line per prompt length.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed on the GPU VM
import matplotlib.pyplot as plt  # noqa: E402


def by_prompt_len(configs: list[dict]) -> dict[int, list[dict]]:
    """Summaries grouped by prompt length, sorted by concurrency."""
    groups: dict[int, list[dict]] = defaultdict(list)
    for cfg in configs:
        groups[cfg["summary"]["prompt_len"]].append(cfg["summary"])
    for summaries in groups.values():
        summaries.sort(key=lambda s: s["concurrency"])
    return dict(groups)


def _finish(ax, title: str, ylabel: str, levels: list[int]) -> None:
    ax.set_title(title)
    ax.set_xlabel("concurrency (requests in flight)")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log", base=2)
    ax.set_xticks(levels)
    ax.set_xticklabels([str(c) for c in levels])
    ax.grid(alpha=0.3)
    ax.legend()


def plot_latency(configs: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    levels = sorted({c["summary"]["concurrency"] for c in configs})
    for prompt_len, summaries in by_prompt_len(configs).items():
        xs = [s["concurrency"] for s in summaries]
        ax.plot(xs, [s["e2e_p50_s"] for s in summaries], marker="o",
                label=f"E2E p50, prompt {prompt_len}")
        ax.plot(xs, [s["e2e_p95_s"] for s in summaries], marker="s", linestyle="--",
                label=f"E2E p95, prompt {prompt_len}")
        ax.plot(xs, [s["ttft_p50_s"] for s in summaries], marker="^", linestyle=":",
                label=f"TTFT p50, prompt {prompt_len}")
    _finish(ax, "Latency vs concurrency", "seconds", levels)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_throughput(configs: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    levels = sorted({c["summary"]["concurrency"] for c in configs})
    for prompt_len, summaries in by_prompt_len(configs).items():
        xs = [s["concurrency"] for s in summaries]
        ax.plot(xs, [s["output_tok_per_s"] for s in summaries], marker="o",
                label=f"output tok/s, prompt {prompt_len}")
        ax.plot(xs, [s["request_per_s"] for s in summaries], marker="s", linestyle="--",
                label=f"req/s, prompt {prompt_len}")
    _finish(ax, "Throughput vs concurrency", "per second", levels)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result", type=Path, help="results/stage-03-<commit>/result.json")
    args = parser.parse_args()

    configs = json.loads(args.result.read_text())["configs"]
    run_dir = args.result.parent
    latency_path = run_dir / "http_latency.png"
    throughput_path = run_dir / "http_throughput.png"
    plot_latency(configs, latency_path)
    plot_throughput(configs, throughput_path)
    print(f"wrote {latency_path}\nwrote {throughput_path}")


if __name__ == "__main__":
    main()
