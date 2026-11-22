"""Charts for a benchmark result file, written as PNG with Matplotlib.

    poetry run python -m bench.plot results/stage-01-<commit>/result.json

Writes two PNG files into the same run folder:
  itl.png      mean ITL against output token number, one line per prompt length.
               Without a KV cache this should rise with position.
  latency.png  TTFT p50 and E2E p50 against prompt length.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed on the GPU VM
import matplotlib.pyplot as plt  # noqa: E402


def itl_by_position(requests: list[dict]) -> list[tuple[int, float]]:
    """Mean gap (seconds) to each output token, pooled over requests.

    Returns (n, mean) pairs, where n is the 1-based number of the output token the gap
    leads to: n = 2 is the gap between the first and second tokens.
    """
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for req in requests:
        times = req["token_times"]
        for i in range(len(times) - 1):
            sums[i] = sums.get(i, 0.0) + (times[i + 1] - times[i])
            counts[i] = counts.get(i, 0) + 1
    return [(i + 2, sums[i] / counts[i]) for i in sorted(sums)]


def plot_itl(configs: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cfg in configs:
        pts = itl_by_position(cfg["requests"])
        if not pts:  # a 1-token output has no gaps
            continue
        ax.plot(
            [n for n, _ in pts],
            [gap * 1000 for _, gap in pts],
            marker="o", markersize=3,
            label=f"prompt {cfg['summary']['prompt_len']}, output {cfg['summary']['output_len']}",
        )
    ax.set_title("Inter-token latency vs output position")
    ax.set_xlabel("output token number")
    ax.set_ylabel("ITL (ms)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_latency(configs: list[dict], path: Path) -> None:
    """TTFT and E2E p50 against prompt length, one pair of lines per output length."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    prompt_lens = sorted({cfg["summary"]["prompt_len"] for cfg in configs})
    for out_len in sorted({cfg["summary"]["output_len"] for cfg in configs}):
        rows = sorted((cfg["summary"] for cfg in configs if cfg["summary"]["output_len"] == out_len),
                      key=lambda s: s["prompt_len"])
        xs = [r["prompt_len"] for r in rows]
        ax.plot(xs, [r["ttft_p50_s"] for r in rows], marker="o", label=f"TTFT p50, output {out_len}")
        ax.plot(xs, [r["e2e_p50_s"] for r in rows], marker="o", label=f"E2E p50, output {out_len}")
    ax.set_title("Latency vs prompt length")
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("seconds")
    ax.set_xticks(prompt_lens)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_itl_vs_output(configs: list[dict], path: Path) -> None:
    """Mean ITL against output length, one line per prompt length.

    Stage 4's main check: with a KV cache this should stay flat as output grows.
    Without one, the per-step cost rises with the sequence length.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for prompt_len in sorted({cfg["summary"]["prompt_len"] for cfg in configs}):
        rows = sorted((cfg["summary"] for cfg in configs if cfg["summary"]["prompt_len"] == prompt_len),
                      key=lambda s: s["output_len"])
        rows = [r for r in rows if "itl_mean_s" in r]  # a 1-token output has no gaps
        ax.plot([r["output_len"] for r in rows], [r["itl_mean_s"] * 1000 for r in rows],
                marker="o", label=f"prompt {prompt_len}")
    ax.set_title("Mean inter-token latency vs output length")
    ax.set_xlabel("output length (tokens)")
    ax.set_ylabel("mean ITL (ms)")
    ax.set_xscale("log", base=2)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result", type=Path, help="results/stage-NN-<commit>/result.json")
    args = parser.parse_args()

    configs = json.loads(args.result.read_text())["configs"]
    run_dir = args.result.parent
    itl_path = run_dir / "itl.png"
    latency_path = run_dir / "latency.png"
    itl_vs_output_path = run_dir / "itl_vs_output.png"
    plot_itl(configs, itl_path)
    plot_latency(configs, latency_path)
    plot_itl_vs_output(configs, itl_vs_output_path)
    print(f"wrote {itl_path}\nwrote {latency_path}\nwrote {itl_vs_output_path}")


if __name__ == "__main__":
    main()
