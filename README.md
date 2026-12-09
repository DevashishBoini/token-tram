# token-tram · Stage 00: naive

[Overview](https://github.com/DevashishBoini/token-tram) · [Write-up and charts](https://devashish-boini.vercel.app/projects/token-tram) · [Stage 01 →](https://github.com/DevashishBoini/token-tram/tree/stage-01)

An LLM inference engine built one stage at a time, each stage adding one technique and measured against the one before. Model: `Qwen/Qwen3-0.6B`.

## Contents

| Section | What is in it |
|---|---|
| [Overview](#overview) | What this stage does, why, and its limits |
| [Headline results](#headline-results) | Speed by prompt length, capacity |
| [Full results](#full-results) | All tables and roofline |
| [Run it](#run-it) | Setup, tests, benchmarks |
| [Loads and metrics](#loads-and-metrics) | What is sent and what is measured |
| [Layout](#layout) | Folders in the repo |

---

## Overview

- **What it does:** Serves one request at a time, first come first served. Every step runs the model over the whole sequence so far and takes one token.
- **Why start here:** It is the simplest correct engine: the reference for output and the baseline for speed.
- **Limits:** The work per token grows with the sequence length, and a request waits for every request ahead of it.

<details>
<summary>Design decisions</summary>

- The engine interface is fixed now and kept by later stages: `add_request`, `step`, `abort`, `has_unfinished`.
- The caller drives the loop. There is no server yet.
- A request that cannot be served (bad token ids or sampling settings, too long) is refused with an error event, so it never fails inside a step.
- Attention is PyTorch's `scaled_dot_product_attention` with grouped-query heads.

</details>

---

## Headline results

One request at a time (batch of 1), p50 of 5 runs.

| Input tokens | Output tokens | Prefill (first token) | Decode (each later token) | Whole request |
|---|---|---|---|---|
| 128 | 64 | 15.3 ms | 15.2 ms | 1.0 s |
| 512 | 64 | 17.9 ms | 19.6 ms | 1.3 s |
| 1,024 | 64 | 27.3 ms | 28.0 ms | 1.8 s |
| 2,048 | 64 | 50.1 ms | 51.7 ms | 3.3 s |
| 4,096 | 64 | 108.9 ms | 114.9 ms | 7.3 s |

- Every token reruns the whole sequence, so a decode step costs about the same as a prefill and grows with length: 7.6× from 128 to 4,096 tokens.
- Short sequences are hidden by a fixed step of about 15 ms (the CPU launching work; the GPU is busy for 6.1 ms of it).
- From 512 tokens every step is compute-bound, at most 51% of the matmul peak.
- Capacity: 0.464 requests per second on common traffic (256 in, 128 out) and 0.269 on long prompts (1,024 in). At 3.5 requests per second only 14% of the planned rate is kept.

---

## Full results

| Setup | Details |
|---|---|
| GPU | RTX 5070 Ti (16 GB) |
| System | WSL2, 16 CPUs, 15 GiB RAM |
| Software | PyTorch 2.15.0 (CUDA 13.2) |
| Model | Qwen3-0.6B, bfloat16 |
| Method | Stages 00 to 03 were measured in one session on an idle machine, taking turns on each load |

Full tables, charts and raw result files are in [docs/results](docs/results/RESULTS.md). The result files name the commits they were measured at; the published stages hold the same code, with the results and documentation added.

Click a section below to expand it.

<details>
<summary>One request, by prompt length (p50 of 5 runs, 64 output tokens)</summary>

| Prompt tokens | First token | Each later token | Whole request |
|---|---|---|---|
| 128 | 15.3 ms | 15.2 ms | 1.0 s |
| 512 | 17.9 ms | 19.6 ms | 1.3 s |
| 1,024 | 27.3 ms | 28.0 ms | 1.8 s |
| 2,048 | 50.1 ms | 51.7 ms | 3.3 s |
| 4,096 | 108.9 ms | 114.9 ms | 7.3 s |

</details>

<details>
<summary>All requests at once</summary>

| Load | Measure | Stage 00 |
|---|---|---|
| `shared-throughput` | Requests/s | 0.46 |
|  | Output tok/s | 59.3 |
|  | TTFT p50 | 132.5 s |
|  | E2E p50 | 135.2 s |
| `long-throughput` | Requests/s | 0.27 |
|  | Output tok/s | 34.4 |
|  | TTFT p50 | 184.4 s |
|  | E2E p50 | 188.2 s |

</details>

<details>
<summary>Serving (p50 / p90 / p99)</summary>

| Load | Stage | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|---|
| `shared-serve-light` (0.4/s) | 00 | 98% | 2.0 / 7.0 / 13.0 s | 16.7 / 17.7 / 18.1 ms | 16.8 / 18.6 / 22.0 ms | 4.2 / 8.9 / 15.8 s |
| `shared-serve-main` (3.5/s) | 00 | 14%, saturated | 176.5 / 332.8 / 366.2 s | 16.8 / 17.6 / 17.8 ms | 16.8 / 18.6 / 22.0 ms | 179.0 / 334.5 / 369.0 s |
| `long-serve` (0.22/s) | 00 | 99% | 1.0 / 5.3 / 9.6 s | 29.1 / 29.4 / 29.6 ms | 28.9 / 30.8 / 32.6 ms | 4.7 / 9.0 / 13.3 s |
| `long-serve-over` (0.45/s) | 00 | 69%, saturated | 65.2 / 115.4 / 119.8 s | 30.3 / 30.5 / 30.6 ms | 30.2 / 32.2 / 34.1 ms | 69.0 / 119.2 / 123.6 s |

</details>

<details>
<summary>Fixed batch and cold start</summary>

| Measure (p50) | Stage 00 |
|---|---|
| `latency` prefill, until all 8 have a first token | 7.39 s |
| `latency` decode step (batch of 8) | 15.8 ms |
| `latency` whole batch | 8.44 s |
| Cold start to ready | 2.6 s |
| First request TTFT | 0.65 s |

Requests are served one at a time, so "prefill" (until all 8 have a first token) is most of the batch.

</details>

<details>
<summary>Roofline and reading</summary>

Measured ceilings: 95,016 GFLOP/s (bfloat16 matmul) and 736 GB/s. The ridge point is 129 FLOP/byte.

| Length | GFLOP | GB read | AI | Limit | Floor | Step (mean) | Of ceiling | GPU busy |
|---|---|---|---|---|---|---|---|---|
| 128 | 126 | 1.19 | 106 | memory | 1.6 ms | 16.3 ms | 10% | 6.1 ms |
| 512 | 493 | 1.19 | 414 | compute | 5.2 ms | 19.8 ms | 26% | 12.3 ms |
| 1,024 | 1,036 | 1.19 | 869 | compute | 10.9 ms | 27.8 ms | 39% | 21.5 ms |
| 2,048 | 2,302 | 1.19 | 1,931 | compute | 24.2 ms | 51.2 ms | 47% | 46.1 ms |
| 4,096 | 5,555 | 1.19 | 4,660 | compute | 58.5 ms | 114.6 ms | 51% | 110.5 ms |

![roofline](docs/results/roofline-c3f71be127df.png)

**Reading them**

- A step costs about 16 ms however short the sequence is, and at 128 tokens the GPU is busy for only 6.1 ms of it. The rest is the CPU launching work, so recomputing a short sequence is hidden. The step grows past that fixed cost only beyond about 512 tokens, reaching 115 ms at 4,096.
- From 512 tokens every step is compute-bound, but reaches at most 51% of the matmul peak.
- Common traffic is served at 0.464 requests per second at most and long prompts at 0.269. At the main rate of 3.5 per second only 14% of the planned rate is kept: the queue grows throughout and TTFT is mostly waiting.

</details>

---

## Run it

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/                      # correctness
./run_shared.sh stage-00-naive             # all loads, then results/RESULTS.md and charts
poetry run python -m bench latency            # or one mode: latency, throughput, serve, coldstart, roofline
```

`tests/test_golden.py` compares the engine with Hugging Face run on the same machine: bfloat16 near-ties come out differently on different GPUs, so the reference is computed at test time, not stored. A benchmark run in which any request produces the wrong number of tokens is rejected. Results go to `results/<label>/`; the report only compares runs of the same workload.

---

## Loads and metrics

<details>
<summary>Loads</summary>

Prompts are seeded random token ids, decoding is greedy, and every request generates a fixed number of tokens (end-of-sequence is ignored). The engine is called directly, without HTTP.

| Load | Arrivals | Requests | Tokens in / out | Measured runs | Question it answers |
|---|---|---|---|---|---|
| `latency` | One fixed batch | 8 | 128 / 64 | 10, after 3 warmups | How long does a step take? |
| `shared-throughput` | All at once | 128 | 256 / 128, each ±50% | 1 | Capacity on the common traffic |
| `shared-serve-light` | Random (Poisson), 0.4 per second | 150 | 256 / 128, each ±50% | 1 | How long do users wait under light traffic? |
| `shared-serve-main` | Poisson, 3.5 per second | 200 | 256 / 128, each ±50% | 1 | The rate every stage is compared at |
| `coldstart` | A fresh process | 2 | 128 / 16 | 5 | How slow is start-up? |
| `roofline` | One request alone | 1 | 128 to 4096 / 22 | 3 timed stretches of 16 steps | How close is a step to the GPU's limits? |
| `ctx-128` to `ctx-4096` | One request alone | 1 | 128 to 4096 / 64 | 5, after 1 warmup | Does a step slow down as the text grows? |
| `long-throughput` | All at once | 100 | 1024 / 128 | 1 | Capacity on long prompts |
| `long-serve` | Poisson, 0.22 per second | 100 | 1024 / 128 | 1 | Waiting time on long prompts |
| `long-serve-over` | Poisson, 0.45 per second | 100 | 1024 / 128 | 1 | What happens when traffic is too heavy? |

Throughput and serving loads send 4 untimed warmup requests before each measured run. With three runs, the median is reported.

</details>

<details>
<summary>Metrics</summary>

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

</details>

---

## Layout

```
impl/       engine.py, layers.py, models/, sampling.py, config.py, loader.py
bench/      the benchmark harness
reference/  the test prompts and Hugging Face's answers to them
tests/
```
