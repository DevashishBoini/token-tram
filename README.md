# token-tram

An LLM inference engine built one stage at a time. Each stage adds one technique and is measured
against the one before. Model: `Qwen/Qwen3-0.6B`.

## Stage 00: naive

**What it does.** Serves one request at a time, first come first served. Every step runs the model
over the whole sequence so far and takes one token.

**Why start here.** It is the simplest correct engine, so it is the reference for output and the
baseline for speed.

**Decisions.**

- The engine interface is fixed now and kept by later stages: `add_request`, `step`, `abort`, `has_unfinished`.
- The caller drives the loop. There is no server yet.
- A request that cannot be served (bad token ids or sampling settings, too long) is refused with an error event, so it never fails inside a step.
- Attention is PyTorch's `scaled_dot_product_attention` with grouped-query heads.

**Limits.** The work per token grows with the sequence length. A request waits for every request ahead of it.

## Setup

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
```

## Tests

```bash
poetry run pytest tests/
```

`tests/test_golden.py` compares the engine with Hugging Face run on the same machine: bfloat16 near-ties come out differently on different GPUs, so the reference is computed at test time, not stored.

## Benchmarks

```bash
./run_ladder.sh stage-00-naive          # this stage's loads, then results/RESULTS.md and charts
poetry run python -m bench latency      # or one mode: latency, throughput, serve, coldstart, roofline
```

- TTFT is planned arrival to first token; TPOT, inter-token and end-to-end latency, and throughput follow from per-token timestamps.
- A run in which any request produces the wrong number of tokens is rejected.
- Results go to `results/<label>/`; the report only compares runs of the same workload.

### Traffic

Prompts are seeded random token ids, decoding is greedy, and every request generates a fixed number of tokens (end-of-sequence is ignored). The engine is called directly, without HTTP. Random ids are fine for measuring speed; the tests check correctness.

| Load | Arrivals | Requests | Tokens in / out | Measured runs | Question it answers |
|---|---|---|---|---|---|
| `latency` | One fixed batch | 8 | 128 / 64 | 10, after 3 warmups | How long does a step take? |
| `ladder-throughput` | All at once | 64 | 256 / 128, each ±50% | 1 | Capacity on the common traffic |
| `ladder-serve-light` | Random (Poisson), 0.1 per second | 100 | 256 / 128, each ±50% | 1 | How long do users wait under light traffic? |
| `coldstart` | A fresh process | 2 | 128 / 16 | 5 | How slow is start-up? |
| `roofline` | One request alone | 1 | 128 to 4096 / 22 | 3 timed stretches of 16 steps | How close is a step to the GPU's limits? |
| `ctx-128` to `ctx-4096` | One request alone | 1 | 128 to 4096 / 64 | 5, after 1 warmup | Does a step slow down as the text grows? |
| `long-throughput` | All at once | 8 | 1024 / 128 | 1 | Capacity on long prompts |
| `long-serve-low` | Poisson, 0.03 per second | 20 | 1024 / 128 | 1 | Waiting time under light traffic |
| `long-serve` | Poisson, 0.07 per second | 20 | 1024 / 128 | 1 | What happens when traffic is too heavy? |

Throughput and serving loads send 4 untimed warmup requests before each measured run. With three runs, the median is reported.

### Metrics

| Metric | Meaning |
|---|---|
| TTFT | Planned arrival to first token, so it includes waiting in the queue |
| TPOT | (end to end − TTFT) / (output tokens − 1), per request |
| ITL | Each gap between consecutive tokens, pooled over requests |
| E2E | Planned arrival to last token |
| Throughput | Completed requests, output tokens and total tokens per second |
| Rate kept (serving) | Time of the last arrival / run duration; below 90% the run is marked saturated: requests came in faster than they were served |
| Prefill, decode step, batch (`latency` mode) | Until every request has its first token; the gap between the first request's tokens; the whole batch |
| Roofline (`roofline` mode) | A step's FLOPs and bytes read, counted from the model's dimensions, against peak bfloat16 matmul and memory bandwidth measured on the same GPU; and the share of the step the GPU is busy |
| Cold start | Process start to ready, weight load, engine set-up, and the first and second request's TTFT |

Latencies are summarized as p50, p90 and p99; p99 is left empty below 100 samples. Result files also record peak GPU memory and the GPU's state.

## Results: stage 00 (naive)

Measured on 5 December 2026 on an RTX 3050 Laptop GPU (4 GB) under WSL2, with 4 CPUs, 4.8 GiB RAM, PyTorch 2.14.1 (CUDA 13.0) and Qwen3-0.6B in bfloat16.

Full tables, charts and raw result files are in [docs/results](docs/results/RESULTS.md). The result files name the commits they were measured at (`b8f7c87`, `928a39a`); the published commits differ from those only in the report code and documentation.

**One request, by prompt length (p50 of 5 runs, 64 output tokens)**

| Prompt tokens | First token | Each later token | Whole request |
|---|---|---|---|
| 128 | 34 ms | 35 ms | 2.4 s |
| 512 | 67 ms | 80 ms | 5.6 s |
| 1,024 | 132 ms | 146 ms | 9.3 s |
| 2,048 | 274 ms | 291 ms | 18.6 s |
| 4,096 | 631 ms | 657 ms | 42.0 s |

**All requests at once**

| Load | Requests/s | Output tok/s | TTFT p50 / p90 | E2E p50 / p90 |
|---|---|---|---|---|
| `ladder-throughput` | 0.135 | 16.8 | 210.6 s / 398.0 s | 216.6 s / 407.3 s |
| `long-throughput` | 0.051 | 6.5 | 68.2 s / 123.3 s | 87.7 s / 142.9 s |

**Serving (p50 / p90 / p99)**

| Load | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|
| `ladder-serve-light` (0.1/s) | 99% | 1.0 / 9.7 / 13.8 s | 56 / 67 / 74 ms | 52 / 66 / 166 ms | 9.9 / 15.2 / 22.4 s |
| `long-serve-low` (0.03/s) | 98% | 0.4 / 8.6 / - s | 149 / 154 / - ms | 150 / 156 / 159 ms | 19.4 / 28.0 / - s |
| `long-serve` (0.07/s) | 85%, saturated | 61.3 / 97.4 / - s | 156 / 157 / - ms | 156 / 160 / 162 ms | 81.2 / 117.3 / - s |

**Fixed batch of 8 (`latency`, p50):** a decode step takes 39 ms and the batch 21.7 s. Requests are served one at a time, so "prefill" (until all 8 have a first token) is most of the batch: 19.2 s.

**Cold start (p50):** ready after 21.4 s, of which loading weights is 16.1 s. The first request's first token takes 3.0 s, the second's 36 ms.

### Roofline

Measured ceilings: 15,306 GFLOP/s (bfloat16 matmul) and 182 GB/s. Arithmetic intensity (AI) is FLOPs per byte read; the ridge point is 84, below which a step is limited by memory and above which by compute.

| Length | GFLOP | GB read | AI | Limit | Floor | Step (mean) | Of ceiling | GPU busy |
|---|---|---|---|---|---|---|---|---|
| 128 | 126 | 1.19 | 106 | compute | 8 ms | 37 ms | 22% | 27 ms |
| 512 | 493 | 1.19 | 414 | compute | 32 ms | 79 ms | 41% | 75 ms |
| 1,024 | 1,036 | 1.19 | 869 | compute | 68 ms | 143 ms | 47% | 140 ms |
| 2,048 | 2,302 | 1.19 | 1,931 | compute | 150 ms | 278 ms | 54% | 278 ms |
| 4,096 | 5,555 | 1.19 | 4,660 | compute | 363 ms | 630 ms | 58% | 637 ms |

![roofline](docs/results/roofline-c3f71be127df.png)

**Reading them**

- Every token costs more as the sequence grows, because the whole sequence is recomputed.
- Every step is compute-bound. From 512 tokens the GPU is busy for nearly the whole step, yet reaches at most 58% of the matmul peak.
- At 128 tokens the GPU is idle for about 10 ms of a 37 ms step.
- Long requests (1024 in, 128 out) are served at 0.051 per second at most. At 0.07 per second the queue keeps growing and TTFT is mostly waiting.
- At 128 and 512 tokens some steps are far slower than the median (p99 about 160 to 170 ms). The cause has not been investigated.

**Limits of these numbers:** `long-*` and `ladder-throughput` ran once; the long loads have only 8 or 20 requests, so no p99 for TTFT, TPOT or E2E. The GPU was read once at the start and once at the end of each run: runs ended at 73 to 86 °C, 1.67 to 1.91 GHz and 49 to 66 W (driver limit 80 W). The lowest clocks came at 86 °C, so some thermal slowdown in the long runs cannot be ruled out.

## Layout

```
impl/       engine.py, layers.py, models/, sampling.py, config.py, loader.py
bench/      the benchmark harness
reference/  the test prompts and Hugging Face's answers to them
tests/
```
