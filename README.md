# token-tram · Stage 08: fused kernels

[Overview](https://github.com/DevashishBoini/token-tram) · [Write-up and charts](https://devashish-boini.vercel.app/projects/token-tram) · [← Stage 07](https://github.com/DevashishBoini/token-tram/tree/stage-07) · [Stage 09 →](https://github.com/DevashishBoini/token-tram/tree/stage-09)

An LLM inference engine built one stage at a time, each stage adding one technique and measured against the one before. Model: `Qwen/Qwen3-0.6B`.

## Contents

| Section | What is in it |
|---|---|
| [What changed and why](#what-changed-and-why) | Fewer, larger kernel launches |
| [Stage 08 against stage 07](#stage-08-against-stage-07) | What it gains and what it costs |
| [Full results](#full-results) | All tables and roofline |
| [Run it](#run-it) | Setup, tests, benchmarks |
| [Loads and metrics](#loads-and-metrics) | What is sent and what is measured |
| [Layout](#layout) | Folders in the repo |

---

## What changed and why

A step of stage 07 spent most of its time on the CPU, launching kernels one by one: a profile of a decode step found about 1,370 launches, taking 11.1 ms of 11.6 ms.

| What changed | Why |
|---|---|
| Each small operation is one Triton kernel (`impl/kernels.py`): adding the residual with the next norm, the norm and rotation of queries and keys with the KV cache write, attention, and the MLP's activation | A norm written in PyTorch is eight launches and a rotary embedding six |
| `q`, `k`, `v` are one matrix multiplication, and so are `gate` and `up` | They multiply the same input |
| The tokens of a step lie one after another, with no padding | A short prompt piece no longer costs as much as the longest one |
| One attention kernel reads the KV pages where they lie, for prompt pieces and for decoding | Both kinds of token can then share a step |
| `mixed` is the default schedule: every request that can decode does, and prompt pieces fill the rest of the budget | A prefill step no longer holds back the requests that are decoding |
| The kernels are compiled when the engine starts | The first request used to pay for it |

**Not changed:** the pages, the prefix cache and overlap. The changes were measured together, so how much each one gives is not known.

---

## Stage 08 against stage 07

| Output tokens/s, all requests at once | Stage 07 | Stage 08 | Change |
|---|---|---|---|
| Common traffic (256 in, 128 out, each ±50%) | 4,112 | 8,536 | +108% |
| Mixed lengths (512 in, 256 out, each ±50%) | 3,200 | 6,136 | +92% |
| Long prompts (1,024 in, 128 out) | 1,580 | 3,125 | +98% |
| Very long prompts (3,072 in, 128 out) | 519 | 954 | +84% |
| Widely varying prompts (102 to 1,945 in) | 1,440 | 2,539 | +76% |
| Shared 1,024-token prefix | 5,415 | 8,047 | +49% |

| Load, at a rate | First token p50, 07 → 08 | Gap between tokens p50, 07 → 08 | Whole request p50, 07 → 08 |
|---|---|---|---|
| `shared-serve-main` | 32 ms → 10.2 ms | 12.0 ms → 3.7 ms | 1.73 s → 497 ms |
| `mixed-serve` | 40 ms → 14.6 ms | 11.7 ms → 3.7 ms | 3.31 s → 1.04 s |
| `long-serve` | 44 ms → 25 ms | 11.5 ms → 3.9 ms | 1.60 s → 569 ms |
| `longctx-serve` | 134 ms → 80 ms | 11.4 ms → 4.4 ms | 1.93 s → 650 ms |
| `prefix-serve` | 33 ms → 10.5 ms | 11.7 ms → 3.7 ms | 1.64 s → 489 ms |
| `squeeze-serve` | 38 ms → 12.8 ms | 11.2 ms → 3.6 ms | 3.14 s → 983 ms |

- **Throughput is 49 to 108% higher,** and the gaps between tokens are about a third of what they were.
- **The first request of a process is much faster** (877 ms → 56 ms), and **starting takes longer** (1.9 → 3.4 s), because the kernels are compiled then.
- **The cost in code:** the engine now relies on kernels written for this model family. Machines without a GPU use a plain PyTorch path.

---

## Full results

| Setup | Details |
|---|---|
| GPU | RTX 5070 Ti (16 GB) |
| System | WSL2, 16 CPUs, 15 GiB RAM |
| Software | PyTorch 2.15.0 (CUDA 13.2) |
| Model | Qwen3-0.6B, bfloat16 |
| Method | Stage 07 was measured again on the same day and GPU as stage 08. Each load ran once, so small differences mean little. Some stage 07 loads ran with about 14% of the GPU busy with other work |

Full tables, charts and raw result files are in [docs/results](docs/results/RESULTS.md). The result files name the commits they were measured at; the published stages hold the same code, with the results and documentation added.

Click a section below to expand it.

<details>
<summary>One request, by prompt length</summary>

| Prompt tokens | Stage 07: first token | Stage 08: first token | Stage 07: later token | Stage 08: later token |
|---|---|---|---|---|
| 128 | 24.0 ms | 8.6 ms | 11.0 ms | 4.0 ms |
| 512 | 28.4 ms | 9.4 ms | 11.5 ms | 4.7 ms |
| 1,024 | 38.2 ms | 18.5 ms | 13.4 ms | 3.7 ms |
| 2,048 | 79.1 ms | 41.5 ms | 11.2 ms | 3.8 ms |
| 4,096 | 188.3 ms | 102.0 ms | 11.2 ms | 5.1 ms |

</details>

<details>
<summary>All requests at once</summary>

| Load | Measure | Stage 07 | Stage 08 |
|---|---|---|---|
| `shared-throughput` | Requests/s | 32.16 | 66.76 |
|  | Output tok/s | 4,112 | 8,536 |
|  | TTFT p50 | 664 ms | 299 ms |
|  | ITL p50 | 14.7 ms | 8.4 ms |
|  | ITL p99 | 20 ms | 12.7 ms |
|  | E2E p50 | 3.16 s | 1.47 s |
| `mixed-throughput` | Requests/s | 12.45 | 23.88 |
|  | Output tok/s | 3,200 | 6,136 |
|  | TTFT p50 | 2.06 s | 1.36 s |
|  | ITL p50 | 19.0 ms | 13.7 ms |
|  | ITL p99 | 89 ms | 19.4 ms |
|  | E2E p50 | 11.18 s | 5.88 s |
| `long-throughput` | Requests/s | 12.34 | 24.42 |
|  | Output tok/s | 1,580 | 3,125 |
|  | TTFT p50 | 1.72 s | 1.34 s |
|  | ITL p50 | 19.0 ms | 15.5 ms |
|  | ITL p99 | 26 ms | 17.6 ms |
|  | E2E p50 | 4.94 s | 3.35 s |
| `longctx-throughput` | Requests/s | 4.06 | 7.46 |
|  | Output tok/s | 519 | 954 |
|  | TTFT p50 | 6.77 s | 3.52 s |
|  | ITL p50 | 18.5 ms | 19.8 ms |
|  | ITL p99 | 169 ms | 23 ms |
|  | E2E p50 | 11.34 s | 6.15 s |
| `skew-throughput` | Requests/s | 11.77 | 20.75 |
|  | Output tok/s | 1,440 | 2,539 |
|  | TTFT p50 | 6.64 s | 3.34 s |
|  | ITL p50 | 19.3 ms | 19.5 ms |
|  | ITL p99 | 177 ms | 24 ms |
|  | E2E p50 | 11.64 s | 5.88 s |
| `prefix-throughput` | Requests/s | 42.11 | 62.58 |
|  | Output tok/s | 5,415 | 8,047 |
|  | TTFT p50 | 710 ms | 404 ms |
|  | ITL p50 | 19.6 ms | 14.9 ms |
|  | ITL p99 | 22 ms | 25 ms |
|  | E2E p50 | 3.83 s | 2.49 s |

</details>

<details>
<summary>Serving (p50 / p90 / p99)</summary>

| Load | Stage | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|---|
| `shared-serve-light` (0.4/s) | 07 | 100% | 29 / 42 / 162 ms | 11.9 / 12.6 / 13.5 ms | 11.6 / 13.7 / 15.6 ms | 1.59 / 2.20 / 2.40 s |
|  | 08 | 100% | 13.6 / 29 / 72 ms | 4.3 / 7.1 / 12.6 ms | 4.2 / 6.3 / 17.0 ms | 0.61 / 0.85 / 1.73 s |
| `shared-serve-main` (3.5/s) | 07 | 97% | 32 / 39 / 44 ms | 12.9 / 13.5 / 13.9 ms | 12.0 / 14.3 / 27 ms | 1.73 / 2.35 / 2.52 s |
|  | 08 | 99% | 10.2 / 13.7 / 18.9 ms | 3.8 / 4.1 / 4.5 ms | 3.7 / 4.4 / 5.5 ms | 0.50 / 0.68 / 0.75 s |
| `shared-serve-stress` (8/s) | 07 | 96% | 33 / 40 / 45 ms | 13.7 / 15.0 / 16.0 ms | 12.2 / 16.2 / 30 ms | 1.74 / 2.45 / 2.79 s |
|  | 08 | 99% | 10.6 / 12.9 / 14.3 ms | 3.9 / 4.2 / 4.4 ms | 3.8 / 4.5 / 5.5 ms | 0.49 / 0.70 / 0.77 s |
| `mixed-serve` (2.5/s) | 07 | 95% | 40 / 52 / 63 ms | 12.9 / 13.3 / 14.0 ms | 11.7 / 14.0 / 36 ms | 3.31 / 4.57 / 4.96 s |
|  | 08 | 99% | 14.6 / 19.3 / 37 ms | 3.9 / 4.2 / 5.9 ms | 3.7 / 4.6 / 7.4 ms | 1.04 / 1.39 / 1.64 s |
| `mixed-serve-over` (3.3/s) | 07 | 94% | 39 / 50 / 62 ms | 12.8 / 13.8 / 14.2 ms | 11.6 / 14.0 / 37 ms | 3.29 / 4.57 / 5.03 s |
|  | 08 | 98% | 14.3 / 19.7 / 27 ms | 4.0 / 4.3 / 4.5 ms | 3.9 / 4.6 / 5.9 ms | 1.06 / 1.43 / 1.59 s |
| `long-serve` (0.22/s) | 07 | 100% | 44 / 157 / 223 ms | 12.0 / 12.9 / 13.4 ms | 11.5 / 13.9 / 15.0 ms | 1.60 / 1.74 / 1.80 s |
|  | 08 | 100% | 25 / 119 / 212 ms | 4.2 / 4.6 / 4.8 ms | 3.9 / 5.4 / 6.6 ms | 0.57 / 0.63 / 0.73 s |
| `long-serve-over` (0.45/s) | 07 | 99% | 44 / 51 / 72 ms | 12.2 / 13.4 / 14.0 ms | 11.6 / 14.0 / 15.2 ms | 1.60 / 1.74 / 1.83 s |
|  | 08 | 100% | 18.5 / 25 / 102 ms | 3.8 / 4.2 / 4.3 ms | 3.6 / 4.5 / 5.8 ms | 0.50 / 0.55 / 0.64 s |
| `longctx-serve` (1.5/s) | 07 | 98% | 134 / 141 / 245 ms | 13.8 / 16.0 / 19.0 ms | 11.4 / 13.7 / 127 ms | 1.93 / 2.17 / 2.55 s |
|  | 08 | 99% | 80 / 89 / 143 ms | 4.5 / 5.0 / 5.4 ms | 4.4 / 4.7 / 13.6 ms | 0.65 / 0.73 / 0.77 s |
| `longctx-serve-over` (2.4/s) | 07 | 97% | 137 / 177 / 255 ms | 16.2 / 19.4 / 23 ms | 12.1 / 14.0 / 132 ms | 2.19 / 2.63 / 3.02 s |
|  | 08 | 98% | 87 / 112 / 162 ms | 5.1 / 6.1 / 7.0 ms | 4.6 / 5.8 / 15.0 ms | 0.74 / 0.88 / 1.00 s |
| `skew-serve` (3/s) | 07 | 96% | 58 / 83 / 126 ms | 13.3 / 15.0 / 17.3 ms | 11.5 / 14.0 / 58 ms | 1.73 / 2.91 / 3.40 s |
|  | 08 | 99% | 24 / 39 / 47 ms | 3.8 / 4.2 / 4.5 ms | 3.7 / 4.4 / 8.9 ms | 0.49 / 0.84 / 0.96 s |
| `skew-serve-over` (5.5/s) | 07 | 93% | 60 / 87 / 146 ms | 14.9 / 17.3 / 19.7 ms | 11.7 / 14.6 / 76 ms | 1.90 / 3.21 / 3.73 s |
|  | 08 | 98% | 25 / 40 / 54 ms | 4.0 / 4.5 / 5.1 ms | 3.8 / 4.6 / 10.1 ms | 0.53 / 0.91 / 1.03 s |
| `squeeze-serve` (0.5/s, 0.5 GiB cache) | 07 | 99% | 38 / 48 / 56 ms | 11.7 / 12.5 / 13.0 ms | 11.2 / 13.6 / 14.9 ms | 3.14 / 4.09 / 4.42 s |
|  | 08 | 100% | 12.8 / 17.3 / 48 ms | 3.8 / 4.0 / 4.1 ms | 3.6 / 4.3 / 5.4 ms | 0.98 / 1.31 / 1.44 s |
| `prefix-serve` (4/s) | 07 | 98% | 33 / 38 / 43 ms | 12.9 / 13.9 / 14.8 ms | 11.7 / 14.2 / 27 ms | 1.64 / 2.35 / 2.61 s |
|  | 08 | 99% | 10.5 / 13.0 / 15.3 ms | 3.8 / 4.1 / 4.3 ms | 3.7 / 4.4 / 5.3 ms | 0.49 / 0.69 / 0.76 s |
| `prefix-serve-over` (12/s) | 07 | 92% | 33 / 40 / 44 ms | 14.6 / 16.5 / 17.3 ms | 12.6 / 24 / 38 ms | 1.87 / 2.69 / 3.15 s |
|  | 08 | 98% | 11.2 / 13.8 / 16.7 ms | 4.1 / 4.5 / 4.9 ms | 4.0 / 4.9 / 6.5 ms | 0.53 / 0.76 / 0.84 s |
| `prefix-cold-serve` (4/s, cold) | 07 | 98% | 32 / 38 / 43 ms | 12.8 / 13.8 / 14.4 ms | 11.6 / 14.3 / 28 ms | 1.64 / 2.33 / 2.54 s |
|  | 08 | 99% | 10.7 / 13.7 / 22 ms | 4.0 / 4.7 / 5.5 ms | 3.9 / 4.9 / 6.6 ms | 0.52 / 0.74 / 0.87 s |
| `prefix3k-serve` (2/s, 3,072-token prefix) | 07 | 98% | 32 / 39 / 43 ms | 12.5 / 13.6 / 14.3 ms | 11.7 / 14.2 / 24 ms | 1.61 / 2.34 / 2.55 s |
|  | 08 | 99% | 13.7 / 17.1 / 19.3 ms | 4.5 / 4.7 / 5.2 ms | 4.5 / 4.8 / 6.9 ms | 0.59 / 0.83 / 0.90 s |

</details>

<details>
<summary>Fixed batch and cold start</summary>

| Measure (p50) | Stage 07 | Stage 08 |
|---|---|---|
| `latency` prefill, until all 8 have a first token | 38 ms | 23 ms |
| `latency` decode step (batch of 8) | 11.6 ms | 4.0 ms |
| `latency` whole batch | 0.79 s | 0.28 s |
| Cold start to ready | 1.9 s | 3.4 s |
| First request TTFT | 877 ms | 56 ms |

</details>

<details>
<summary>Roofline and reading</summary>

A step of one request, against the ceilings measured on the same GPU (memory limits it at every length):

| Length | Step, 07 → 08 | GPU busy, 07 → 08 | Of ceiling, 07 → 08 |
|---|---|---|---|
| 128 | 14.7 → 3.8 ms | 3.5 → 2.1 ms | 11 → 43% |
| 512 | 17.8 → 4.6 ms | 3.9 → 2.4 ms | 9 → 36% |
| 1,024 | 17.8 → 4.5 ms | 4.2 → 2.6 ms | 10 → 39% |
| 2,048 | 16.9 → 4.3 ms | 4.8 → 3.2 ms | 11 → 45% |
| 4,096 | 18.4 → 5.2 ms | 6.0 → 4.5 ms | 12 → 43% |

![roofline](docs/results/roofline-c3f71be127df.png)

![decode step by length](docs/results/decode-step-by-length.png)

The work and the bytes per step are unchanged. The step is shorter because less time goes to launching it, and the GPU is idle for less of it.

</details>

---

## Run it

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/                                          # correctness
./run_shared.sh stage-08-fused-kernels                            # all loads, then results/RESULTS.md and charts
./run_shared.sh stage-08-prefill-first --schedule prefill-first   # the same with separate steps
```

The kernels are written in Triton, which needs a C compiler the first time they run. Without a system one, `conda install gcc_linux-64` and set `CC=x86_64-conda-linux-gnu-gcc`. On a machine without a GPU the engine uses the plain PyTorch path.

`tests/test_golden.py` compares the engine with Hugging Face run on the same machine, under every schedule, with overlap on and off. Where bfloat16 breaks a near-tie the other way, a different token is accepted. A benchmark run in which any request produces the wrong number of tokens, or leaves a page held, is rejected. Results go to `results/<label>/`; the report only compares runs of the same workload.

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
| `shared-serve-stress` | Poisson, 8 per second | 400 | 256 / 128, each ±50% | 1 | What happens beyond the main rate? (stages 02 and later) |
| `coldstart` | A fresh process | 2 | 128 / 16 | 5 | How slow is start-up? |
| `roofline` | One request alone | 1 | 128 to 4096 / 22 | 3 timed stretches of 16 steps | How close is a step to the GPU's limits? |
| `ctx-128` to `ctx-4096` | One request alone | 1 | 128 to 4096 / 64 | 5, after 1 warmup | Does a step slow down as the text grows? |
| `long-throughput` | All at once | 100 | 1024 / 128 | 1 | Capacity on long prompts |
| `long-serve` | Poisson, 0.22 per second | 100 | 1024 / 128 | 1 | Waiting time on long prompts |
| `long-serve-over` | Poisson, 0.45 per second | 100 | 1024 / 128 | 1 | What happens when traffic is too heavy? |
| `mixed-throughput` | All at once | 200 | 512 / 256, each ±50% | 1 | Capacity when request lengths differ widely (stages 02 and later) |
| `mixed-serve` | Poisson, 2.5 per second | 200 | 512 / 256, each ±50% | 1 | Waiting time with mixed lengths |
| `mixed-serve-over` | Poisson, 3.3 per second | 200 | 512 / 256, each ±50% | 1 | A heavier rate |
| `longctx-throughput` | All at once | 64 | 3,072 / 128 | 1 | Capacity when one prompt is long enough to hold others up |
| `longctx-serve`, `longctx-serve-over` | Poisson, 1.5 and 2.4 per second | 100 | 3,072 / 128 | 1 | Gaps between tokens while long prompts arrive |
| `skew-throughput` | All at once | 200 | 102 to 1,945 / 12 to 243 | 1 | Capacity when most requests are far shorter than the longest |
| `skew-serve`, `skew-serve-over` | Poisson, 3 and 5.5 per second | 200 | 102 to 1,945 / 12 to 243 | 1 | The same, at a rate |
| `squeeze-serve` | Poisson, 0.5 per second, 0.5 GiB of cache | 100 | 512 / 256, each ±50% | 1 | Does it hold up with very little cache? |
| `prefix-throughput` | All at once | 200 | 1,024 shared + 64 to 192 / 64 to 192 | 1 | Capacity when every prompt starts the same way |
| `prefix-serve`, `prefix-serve-over` | Poisson, 4 and 12 per second | 300 | the same | 1 | The same, at a rate, with the prefix already cached |
| `prefix-cold-serve` | Poisson, 4 per second, empty cache | 300 | the same | 1 | The same, when the first requests have to fill the cache |
| `prefix3k-serve` | Poisson, 2 per second | 200 | 3,072 shared + 64 to 192 / 64 to 192 | 1 | A long shared system prompt |

Throughput and serving loads send 4 untimed warmup requests before each measured run. With three runs, the median is reported.

The engine is given 8 GiB of cache, about 75,000 tokens in pages of 16, and a batch limit of 256 (`--kv-gib 8 --max-batch 256`), except where the table says otherwise. A warm run keeps what the warmup requests cached; a cold run empties the cache first.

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
impl/       engine.py, kernels.py, kv_cache.py, radix_cache.py, layers.py, models/, sampling.py, config.py, loader.py
bench/      the benchmark harness
reference/  the test prompts and Hugging Face's answers to them
tests/
```
