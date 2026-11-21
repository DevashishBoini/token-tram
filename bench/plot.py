"""Charts for a benchmark result file, written as PNG with Matplotlib.

    poetry run python -m bench.plot results/stage-01-<commit>.json

Writes two PNG files next to the JSON:
  <name>-itl.png      mean ITL against output token number, one line per prompt length.
                      Without a KV cache this should rise with position.
  <name>-latency.png  TTFT p50 and E2E p50 against prompt length.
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
            label=f"prompt {cfg['summary']['prompt_len']} tokens",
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
    prompt_lens = [cfg["summary"]["prompt_len"] for cfg in configs]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(prompt_lens, [cfg["summary"]["ttft_p50_s"] for cfg in configs],
            marker="o", label="TTFT p50")
    ax.plot(prompt_lens, [cfg["summary"]["e2e_p50_s"] for cfg in configs],
            marker="o", label="E2E p50")
    ax.set_title("Latency vs prompt length")
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("seconds")
    ax.set_xticks(prompt_lens)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result", type=Path, help="results/stage-NN-<commit>.json")
    args = parser.parse_args()

    configs = json.loads(args.result.read_text())["configs"]
    stem = args.result.with_suffix("")
    itl_path = Path(f"{stem}-itl.png")
    latency_path = Path(f"{stem}-latency.png")
    plot_itl(configs, itl_path)
    plot_latency(configs, latency_path)
    print(f"wrote {itl_path}\nwrote {latency_path}")


if __name__ == "__main__":
    main()
