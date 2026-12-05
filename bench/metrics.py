"""Numbers from request records, the validity check, and the result files. Pure Python."""

from __future__ import annotations

import json
import logging
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from bench.types import RequestRecord

logger = logging.getLogger("bench")

PERCENTILES = (50, 90, 99)
MIN_SAMPLES_P99 = 100  # below this, p99 is just the largest value or two
SATURATED_BELOW_PERCENT = 90  # a serving run that keeps up with less of the offered rate than this


class InvalidRun(RuntimeError):
    """The engine did not produce what was asked for, so its timings mean nothing."""


def percentile(values: list[float], p: float) -> float:
    """Linear interpolation between the closest ranks."""
    ordered = sorted(values)
    k = (len(ordered) - 1) * p / 100
    low = int(k)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (k - low)


def distribution_ms(values: list[float]) -> dict | None:
    if not values:
        return None
    ms = [v * 1000 for v in values]
    out = {"n": len(ms), "mean": statistics.fmean(ms)}
    for p in PERCENTILES:
        out[f"p{p}"] = None if p == 99 and len(ms) < MIN_SAMPLES_P99 else percentile(ms, p)
    return out


def verify(records: list[RequestRecord]) -> None:
    """Every request must have produced exactly its output length, unless its client left."""
    bad = [r for r in records if not r.cancelled and (r.finished != "length" or r.output_len != r.max_tokens)]
    if bad:
        first = bad[0]
        raise InvalidRun(f"{len(bad)} of {len(records)} requests are wrong; first: request {first.req_id} "
                         f"finished {first.finished or 'never'!r} with {first.output_len} of "
                         f"{first.max_tokens} tokens {first.error}")


def summarize(records: list[RequestRecord], duration: float,
              slos_ms: dict[str, float] | None = None, long_from: int | None = None) -> dict:
    """long_from: prompts of at least this many tokens are "long", and both kinds are also summarized
    on their own."""
    complete = [r for r in records if not r.cancelled]
    timed = [r for r in records if r.token_times]
    input_tokens = sum(r.prompt_len for r in records)
    output_tokens = sum(r.output_len for r in records)
    summary = {
        "completed": len(complete),
        "cancelled": len(records) - len(complete),
        "wasted_tokens": sum(r.wasted for r in records),
        "duration_s": duration,
        "output_tokens": output_tokens,
        "request_throughput": len(complete) / duration,
        "output_throughput": output_tokens / duration,
        "total_token_throughput": (input_tokens + output_tokens) / duration,
        "ttft_ms": distribution_ms([r.ttft for r in timed]),
        "tpot_ms": distribution_ms([r.tpot for r in complete if r.tpot is not None]),
        "itl_ms": distribution_ms([gap for r in timed for gap in r.itls]),
        "e2el_ms": distribution_ms([r.e2el for r in complete]),
    }
    last_arrival = max(r.arrival_time for r in records)
    if last_arrival > 0:  # requests arrived over time: the share of that rate the engine kept up with
        summary["rate_kept_percent"] = 100 * last_arrival / duration
    if long_from:
        for kind, group in (("short", [r for r in timed if r.prompt_len < long_from]),
                            ("long", [r for r in timed if r.prompt_len >= long_from])):
            summary[kind] = {"ttft_ms": distribution_ms([r.ttft for r in group]),
                             "itl_ms": distribution_ms([gap for r in group for gap in r.itls])}
    if slos_ms:
        def good(r: RequestRecord) -> bool:
            measured = {"ttft": r.ttft, "tpot": r.tpot or 0.0, "e2el": r.e2el}
            return all(measured[name] * 1000 <= limit for name, limit in slos_ms.items())

        summary["goodput"] = sum(good(r) for r in complete) / duration
    return summary


def median_of(runs: list[dict]) -> dict:
    """Median of each number over repeated runs, keeping the nesting."""
    out = {}
    for key, first in runs[0].items():
        values = [run[key] for run in runs]
        if isinstance(first, dict):
            out[key] = median_of(values)
        elif isinstance(first, (int, float)) and all(v is not None for v in values):
            out[key] = statistics.median(values)
        else:
            out[key] = first
    return out


def _output(command: list[str]) -> str | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def gpu_state() -> str | None:
    """Name, memory in use, temperature, clock and power: a throttled or shared GPU shows here."""
    return _output(["nvidia-smi", "--query-gpu=name,memory.used,temperature.gpu,clocks.sm,power.draw",
                    "--format=csv,noheader"])


def environment() -> dict:
    env = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": _output(["git", "rev-parse", "--short", "HEAD"]) or "unknown",
        "dirty": bool(_output(["git", "status", "--porcelain", "--untracked-files=no"])),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    if "torch" in sys.modules:
        env["torch"] = sys.modules["torch"].__version__
    return env


def save_json(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(path)  # never leaves half a file
    logger.info("wrote %s", path)


def format_summary(summary: dict) -> str:
    lines = []
    for key, value in summary.items():
        if isinstance(value, list):
            lines.append(f"  {key:<28}{len(value)} entries, see the JSON")
        elif isinstance(value, dict):
            parts = "  ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v if v is not None else '-'}"
                              for k, v in value.items())
            lines.append(f"  {key:<28}{parts}")
        else:
            lines.append(f"  {key:<28}{value:.2f}" if isinstance(value, float) else f"  {key:<28}{value}")
    return "\n".join(lines)
