"""Charts for an HTTP benchmark result file, written as PNG with Matplotlib.

    poetry run python -m bench.plot_http results/stage-05-<commit>/result.json

Writes these PNG files into the same run folder:
  http_latency.png     E2E p50 and p95, and TTFT p50, against concurrency.
  http_throughput.png  output tok/s and request/s against concurrency.
  http_batching.png    average decode batch and max running requests (left), and prefill and decode
                       step counts (right), against concurrency. Needs engine step statistics.
  http_timeline.png    every engine step of the highest-concurrency run, in order: prefill steps
                       (chunked prefill marked separately) and decode steps, by number of requests.
                       Needs engine step statistics.
Results without step statistics get only the first two charts.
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


def plot_batching(configs: list[dict], path: Path) -> bool:
    """Returns False, and writes nothing, when the results carry no engine step statistics."""
    groups = {p: [s for s in summaries if "engine" in s] for p, summaries in by_prompt_len(configs).items()}
    groups = {p: rows for p, rows in groups.items() if rows}
    if not groups:
        return False
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    levels = sorted({s["concurrency"] for rows in groups.values() for s in rows})
    for prompt_len, rows in groups.items():
        xs = [s["concurrency"] for s in rows]
        left.plot(xs, [s["engine"]["avg_decode_batch"] for s in rows], marker="o",
                  label=f"avg decode batch, prompt {prompt_len}")
        left.plot(xs, [s["engine"]["max_running"] for s in rows], marker="s", linestyle="--",
                  label=f"max running, prompt {prompt_len}")
        right.plot(xs, [s["engine"]["prefill_steps"] for s in rows], marker="o",
                   label=f"prefill steps, prompt {prompt_len}")
        right.plot(xs, [s["engine"]["decode_steps"] for s in rows], marker="s", linestyle="--",
                   label=f"decode steps, prompt {prompt_len}")
    _finish(left, "Batch size vs concurrency", "requests", levels)
    _finish(right, "Steps by kind vs concurrency", "steps per run", levels)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_timeline(configs: list[dict], path: Path) -> bool:
    """One panel per prompt length: every step of its highest-concurrency run, in launch order.
    Returns False, and writes nothing, when the results carry no step timeline."""
    latest: dict[int, dict] = {}
    for cfg in configs:
        if "engine_steps" not in cfg:
            continue
        prompt_len = cfg["summary"]["prompt_len"]
        if prompt_len not in latest or cfg["summary"]["concurrency"] > latest[prompt_len]["summary"]["concurrency"]:
            latest[prompt_len] = cfg
    if not latest:
        return False
    order = sorted(latest)
    fig, axes = plt.subplots(len(order), 1, figsize=(10, 3.2 * len(order)), squeeze=False)
    for ax, prompt_len in zip(axes[:, 0], order):
        cfg = latest[prompt_len]
        steps = cfg["engine_steps"]
        decode = [(i, st["requests"]) for i, st in enumerate(steps) if st["kind"] == "decode"]
        whole = [(i, st["requests"]) for i, st in enumerate(steps)
                 if st["kind"] == "prefill" and st["chunked"] == 0]
        chunked = [(i, st["requests"]) for i, st in enumerate(steps)
                   if st["kind"] == "prefill" and st["chunked"] > 0]
        ax.scatter(*zip(*decode) if decode else ([], []), s=8, color="tab:blue", label="decode step")
        ax.scatter(*zip(*whole) if whole else ([], []), marker="x", color="tab:orange",
                   label="prefill step")
        ax.scatter(*zip(*chunked) if chunked else ([], []), marker="^", color="tab:red",
                   label="prefill step with a chunk")
        ax.set_title(f"Engine steps, prompt {prompt_len}, concurrency {cfg['summary']['concurrency']}")
        ax.set_xlabel("step (launch order)")
        ax.set_ylabel("requests in step")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result", type=Path, help="results/stage-<NN>-<api>-<commit>/result.json")
    args = parser.parse_args()

    configs = json.loads(args.result.read_text())["configs"]
    run_dir = args.result.parent
    written = []
    for name, draw in [
        ("http_latency.png", plot_latency),
        ("http_throughput.png", plot_throughput),
        ("http_batching.png", plot_batching),
        ("http_timeline.png", plot_timeline),
    ]:
        path = run_dir / name
        if draw(configs, path) is not False:  # the first two always draw; the step charts may not
            written.append(path)
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
