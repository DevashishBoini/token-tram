"""Charts for stage 3: the token-API run against the completions-API run, and queue wait against TTFT.

    poetry run python -m bench.plot_compare \
        results/stage-03-token-<commit>/result.json \
        results/stage-03-completions-<commit>/result.json

Writes two PNG files into --out (default results/stage-03-compare):
  compare_e2e.png    E2E p50 for each API against concurrency, one line per prompt length.
                     The gap between the two lines at concurrency 1 is the text overhead.
  ttft_vs_queue.png  TTFT p50 against server-side queue wait p50. Points near the diagonal
                     mean TTFT is mostly queue wait, not prefill.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed on the GPU VM
import matplotlib.pyplot as plt  # noqa: E402


def load_run(path: Path) -> tuple[str, list[dict]]:
    """Returns (api name, list of config summaries) for one result file."""
    result = json.loads(path.read_text())
    summaries = [cfg["summary"] for cfg in result["configs"]]
    return result["args"]["api"], summaries


def plot_compare(runs: dict[str, list[dict]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    styles = {"token": "-", "completions": "--"}
    prompt_lens = sorted({s["prompt_len"] for summaries in runs.values() for s in summaries})
    for api, summaries in runs.items():
        for prompt_len in prompt_lens:
            rows = sorted((s for s in summaries if s["prompt_len"] == prompt_len),
                          key=lambda s: s["concurrency"])
            if not rows:
                continue
            ax.plot([r["concurrency"] for r in rows], [r["e2e_p50_s"] for r in rows],
                    styles.get(api, "-"), marker="o",
                    label=f"{api}, prompt {prompt_len}")
    levels = sorted({s["concurrency"] for summaries in runs.values() for s in summaries})
    ax.set_xscale("log", base=2)
    ax.set_xticks(levels)
    ax.set_xticklabels([str(c) for c in levels])
    ax.set_title("E2E p50 by API")
    ax.set_xlabel("concurrency (requests in flight)")
    ax.set_ylabel("seconds")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ttft_vs_queue(runs: dict[str, list[dict]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    markers = {"token": "o", "completions": "s"}
    for api, summaries in runs.items():
        xs = [s["queue_wait_p50_ms"] for s in summaries if "queue_wait_p50_ms" in s]
        ys = [s["ttft_p50_s"] * 1000 for s in summaries if "queue_wait_p50_ms" in s]
        ax.scatter(xs, ys, marker=markers.get(api, "o"), label=api)
        for s in summaries:
            if "queue_wait_p50_ms" in s:
                ax.annotate(f"c{s['concurrency']}/p{s['prompt_len']}",
                            (s["queue_wait_p50_ms"], s["ttft_p50_s"] * 1000),
                            fontsize=7, xytext=(3, 3), textcoords="offset points")
    limit = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, limit], [0, limit], color="grey", linewidth=0.8, linestyle=":",
            label="TTFT = queue wait")
    ax.set_title("TTFT p50 against queue wait p50")
    ax.set_xlabel("queue wait p50 (ms, server side)")
    ax.set_ylabel("TTFT p50 (ms, client side)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", type=Path, help="one or more stage-03 result.json files")
    parser.add_argument("--out", type=Path, default=Path("results/stage-03-compare"))
    args = parser.parse_args()

    runs: dict[str, list[dict]] = {}
    for path in args.results:
        api, summaries = load_run(path)
        runs[api] = summaries

    args.out.mkdir(parents=True, exist_ok=True)
    e2e_path = args.out / "compare_e2e.png"
    ttft_path = args.out / "ttft_vs_queue.png"
    plot_compare(runs, e2e_path)
    plot_ttft_vs_queue(runs, ttft_path)
    print(f"wrote {e2e_path}\nwrote {ttft_path}")


if __name__ == "__main__":
    main()
