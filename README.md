# token-tram · Stage 02: static batching

[Overview](https://github.com/DevashishBoini/token-tram) · [Write-up and charts](https://devashish-boini.vercel.app/projects/token-tram) · [← Stage 01](https://github.com/DevashishBoini/token-tram/tree/stage-01) · [Stage 03 →](https://github.com/DevashishBoini/token-tram/tree/stage-03)

An LLM inference engine built one stage at a time, each stage adding one technique and measured against the one before. Model: `Qwen/Qwen3-0.6B`.

## Contents

| Section | What is in it |
|---|---|
| [What changed and why](#what-changed-and-why) | Batches of requests, and the reason for each change |
| [Stage 02 against stage 01](#stage-02-against-stage-01) | The comparison in short |
| [Full results](#full-results) | All tables and roofline |
| [Run it](#run-it) | Setup, tests, benchmarks |
| [Loads and metrics](#loads-and-metrics) | What is sent and what is measured |
| [Layout](#layout) | Folders in the repo |

---

## What changed and why

| What changed | Why |
|---|---|
| Up to 64 requests run together as a batch (`impl/engine.py`) | A step costs about the same for one sequence as for many, so every request added to a step is nearly free |
| The cache has one row per request, all allocated up front (`KVCache(rows, …)`) | The rows are fixed in size, so a batch needs no memory management. 8 GiB split over 64 rows is about 1,170 tokens each |
| The batch is prefilled in one pass, prompts right-padded to the longest, with a causal mask | One pass instead of one per prompt |
| A decode step runs every row, with a mask only when the lengths differ | Rows of different lengths share one step, and a batch of equal lengths pays for no mask |
| A finished row keeps computing with a dummy input until the whole batch ends | Static batching: nobody joins or leaves while the batch runs, so the batch's shape never changes |
| The cache is zero-filled, not left uninitialised | Unused cells are masked out, but a stray NaN there would still leak through the mask into every row |
| One argmax over the batch picks all greedy tokens | One transfer to the CPU per step instead of one per row |

**Not changed:** a request that arrives while a batch is running waits for the whole batch to finish, and a request longer than one cache row (about 1,170 tokens) is refused.

---

## Stage 02 against stage 01

| Capacity, all requests at once | Stage 01 | Stage 02 | Change |
|---|---|---|---|
| Common traffic (256 in, 128 out, each ±50%) | 0.51 req/s | 8.63 req/s | 17× |
| Long prompts (1,024 in, 128 out) | 0.51 req/s | 10.47 req/s | 21× |
| Mixed lengths (512 in, 256 out, each ±50%) | 0.24 req/s | 2.78 req/s | 12× |

Median wait for a first token (TTFT) and for the whole request, serving at a rate:

| Load | Stage 01: TTFT, whole request | Stage 02: TTFT, whole request | Rate kept, 01 → 02 |
|---|---|---|---|
| `shared-serve-light` (0.4/s) | 1.32 s, 3.27 s | 456 ms, 2.80 s | 99% → 99% |
| `shared-serve-main` (3.5/s) | 153.3 s, 155.5 s | 1.83 s, 4.19 s | 15% → 90% |

- **Batching gives the throughput:** 17× on common traffic and 21× on long prompts. On `long-serve-over` a token takes 16.2 ms per request against 15.5 ms in stage 01, so every extra request in the batch is nearly free.
- **Mixed lengths:** with requests of 256 to 768 tokens in and 128 to 384 out, stage 02 does 2.78 requests per second against 0.24 in stage 01 (12×), but a short request waits for the longest in its batch: at 2.5 requests per second the median first token takes 6.84 s and only 80% of the planned rate is kept.
- **A single request is unchanged:** one decode step is about 15 ms, as in stage 01.
- **The main rate is now served:** at 3.5 requests per second the first token arrives after 1.83 s instead of 153.3 s.
- **The cost is waiting for the batch:** a request arriving mid-batch waits for it to end, so even at 0.4 requests per second the first token takes 456 ms (p90 2.14 s), and a short request in a batch lasts as long as the longest.
- **It runs out at 8 requests per second** (87% of the planned rate kept, first token 2.96 s). Letting requests in and out of the batch is the next stage's job.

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
<summary>One request, by prompt length</summary>

| Prompt tokens | First token, 01 → 02 | Each later token, 01 → 02 | Whole request, 01 → 02 |
|---|---|---|---|
| 128 | 17.4 → 15.8 ms | 15.9 → 15.0 ms | 1.07 → 0.99 s |
| 512 | 18.1 → 18.7 ms | 15.4 → 15.3 ms | 1.03 → 1.01 s |
| 1,024 | 26.5 → 26.6 ms | 14.8 → 14.8 ms | 0.99 → 0.98 s |
| 2,048 | 48.8 → 52.3 ms | 15.5 → 15.3 ms | 1.04 → 1.05 s |
| 4,096 | 114.3 → 113.3 ms | 15.2 → 15.9 ms | 1.08 → 1.14 s |

</details>

<details>
<summary>All requests at once</summary>

| Load | Measure | Stage 01 | Stage 02 | Change |
|---|---|---|---|---|
| `shared-throughput` | Requests/s | 0.51 | 8.63 | 17× |
|  | Output tok/s | 65.6 | 1,103.2 | 17× |
|  | TTFT p50 | 120.4 s | 4.40 s | 27× better |
|  | E2E p50 | 123.0 s | 8.94 s | 14× better |
| `long-throughput` | Requests/s | 0.51 | 10.47 | 21× |
|  | Output tok/s | 65.3 | 1,339.7 | 21× |
|  | TTFT p50 | 97.5 s | 1.72 s | 57× better |
|  | E2E p50 | 99.4 s | 5.59 s | 18× better |
| `mixed-throughput` | Requests/s | 0.24 | 2.78 | 12× |
|  | Output tok/s | 60.6 | 714.0 | 12× |
|  | TTFT p50 | 419.6 s | 21.6 s | 19× better |
|  | E2E p50 | 424.3 s | 35.6 s | 12× better |

</details>

<details>
<summary>Serving (p50 / p90 / p99)</summary>

| Load | Stage | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|---|
| `shared-serve-light` (0.4/s) | 01 | 99% | 1.3 / 4.7 / 10.9 s | 15.2 / 15.9 / 16.3 ms | 14.8 / 17.6 / 21.2 ms | 3.3 / 6.9 / 13.4 s |
|  | 02 | 99% | 0.46 / 2.14 / 2.84 s | 16.1 / 18.2 / 22.2 ms | 16.0 / 19.6 / 25.1 ms | 2.8 / 4.4 / 5.4 s |
| `shared-serve-main` (3.5/s) | 01 | 15%, saturated | 153.3 / 290.6 / 320.7 s | 15.0 / 15.4 / 15.7 ms | 14.6 / 17.1 / 20.9 ms | 155.5 / 292.0 / 323.3 s |
|  | 02 | 90% | 1.8 / 3.3 / 3.7 s | 18.7 / 19.5 / 19.8 ms | 18.6 / 20.4 / 23.7 ms | 4.2 / 5.9 / 7.1 s |
| `shared-serve-stress` (8/s) | 02 | 87%, saturated | 3.0 / 5.4 / 6.4 s | 28.3 / 31.2 / 32.5 ms | 28.2 / 31.9 / 36.2 ms | 6.3 / 9.4 / 11.0 s |
| `long-serve` (0.22/s) | 01 | 100% | 0.05 / 1.21 / 1.93 s | 14.8 / 15.8 / 17.2 ms | 14.5 / 17.3 / 21.0 ms | 2.0 / 3.3 / 3.8 s |
|  | 02 | 100% | 0.05 / 1.07 / 1.90 s | 15.2 / 16.1 / 16.4 ms | 14.9 / 17.7 / 21.2 ms | 2.1 / 3.0 / 3.9 s |
| `long-serve-over` (0.45/s) | 01 | 99% | 0.96 / 3.66 / 7.76 s | 15.5 / 16.3 / 16.7 ms | 15.3 / 17.9 / 21.6 ms | 2.9 / 5.7 / 9.8 s |
|  | 02 | 99% | 0.37 / 1.59 / 1.99 s | 16.2 / 16.7 / 16.8 ms | 15.7 / 18.5 / 21.9 ms | 2.4 / 3.6 / 4.1 s |
| `mixed-serve` (2.5/s) | 02 | 80%, saturated | 6.8 / 12.5 / 15.3 s | 33.7 / 39.1 / 39.7 ms | 34.0 / 40.3 / 43.8 ms | 15.2 / 23.4 / 26.4 s |
| `mixed-serve-over` (3.3/s) | 02 | 70%, saturated | 8.9 / 16.8 / 20.6 s | 39.9 / 48.2 / 49.6 ms | 40.2 / 49.1 / 53.8 ms | 19.5 / 29.0 / 34.5 s |

</details>

<details>
<summary>Fixed batch and cold start</summary>

| Measure (p50) | Stage 01 | Stage 02 |
|---|---|---|
| `latency` prefill, until all 8 have a first token | 7.04 s | 25 ms |
| `latency` decode step (batch of 8) | 15.3 ms | 15.7 ms |
| `latency` whole batch | 8.03 s | 1.04 s |
| Cold start to ready | 2.7 s | 2.6 s |
| First request TTFT | 0.57 s | 0.65 s |

</details>

<details>
<summary>Roofline and reading</summary>

Measured ceilings: about 97,480 GFLOP/s (bfloat16 matmul) and 734 GB/s; the ridge point is 133 FLOP/byte. The roofline load runs one request alone, so this is the step of a batch of 1 (`--max-batch 1`).

| Length | AI, 01 → 02 | Limit, 01 → 02 | Floor, 01 → 02 | Step (mean), 01 → 02 | Of ceiling, 01 → 02 | GPU busy, 01 → 02 |
|---|---|---|---|---|---|---|
| 128 | 1 → 1.0 | memory → memory | 1.7 → 1.6 ms | 15.9 → 16.4 ms | 11 → 10% | 3.6 → 3.5 ms |
| 512 | 1 → 1.0 | memory → memory | 1.7 → 1.7 ms | 18.3 → 20.6 ms | 9 → 8% | 3.7 → 3.8 ms |
| 1,024 | 1 → 1.1 | memory → memory | 1.8 → 1.8 ms | 17.7 → 19.3 ms | 10 → 9% | 3.9 → 3.7 ms |
| 2,048 | 1 → 1.2 | memory → memory | 2.0 → 1.9 ms | 16.9 → 17.4 ms | 12 → 11% | 4.1 → 4.1 ms |
| 4,096 | 1 → 1.3 | memory → memory | 2.3 → 2.3 ms | 17.2 → 18.1 ms | 13 → 12% | 4.2 → 4.5 ms |

![roofline](docs/results/roofline-c3f71be127df.png)

![decode step by length](docs/results/decode-step-by-length.png)

**Reading them**

- A step of one request is unchanged from stage 01: about 16 to 21 ms, with the GPU busy for only 3.5 to 4.5 ms. The rest is the CPU launching work.
- That fixed cost is what batching shares: a step for a full batch costs 16 ms per token under load, so the engine produces 21× the tokens per second of stage 01.
- The GPU is far from its limits: 1,340 output tokens per second is about 1.6 TFLOP/s of decode work, about 2% of the matmul peak (prefill adds some).

</details>

---

## Run it

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/                      # correctness
./run_shared.sh stage-02-static-batching   # all loads, then results/RESULTS.md and charts
poetry run python -m bench latency            # or one mode: latency, throughput, serve, coldstart, roofline
```

`tests/test_golden.py` compares the engine with Hugging Face run on the same machine: bfloat16 near-ties come out differently on different GPUs, so the reference is computed at test time, not stored. Batched runs can differ from a single run at such a near-tie too, so the batch test accepts a different token only where the two top scores are nearly equal. A benchmark run in which any request produces the wrong number of tokens is rejected. Results go to `results/<label>/`; the report only compares runs of the same workload.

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
| `mixed-serve-over` | Poisson, 3.3 per second | 200 | 512 / 256, each ±50% | 1 | A heavier rate: stage 02 is already saturated, stage 03 only just |

Throughput and serving loads send 4 untimed warmup requests before each measured run. With three runs, the median is reported.

From stage 02 the engine is given a batch limit of 64 and 8 GiB of cache (`--max-batch 64 --kv-gib 8`), which is about 1,170 tokens per request. `roofline` and `ctx-*` run one request alone, so they use `--max-batch 1`. A 64-request warmup gave the same numbers as the 4-request one, within the run-to-run spread of about 5%.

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
impl/       engine.py, kv_cache.py, layers.py, models/, sampling.py, config.py, loader.py
bench/      the benchmark harness
reference/  the test prompts and Hugging Face's answers to them
tests/
```
