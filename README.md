# token-tram · Stage 03: continuous batching

[Overview](https://github.com/DevashishBoini/token-tram) · [Write-up and charts](https://devashish-boini.vercel.app/projects/token-tram) · [← Stage 02](https://github.com/DevashishBoini/token-tram/tree/stage-02) · [Stage 04 →](https://github.com/DevashishBoini/token-tram/tree/stage-04)

An LLM inference engine built one stage at a time, each stage adding one technique and measured against the one before. Model: `Qwen/Qwen3-0.6B`.

## Contents

| Section | What is in it |
|---|---|
| [What changed and why](#what-changed-and-why) | Requests join and leave the batch, and the reason for each change |
| [Stage 03 against stage 02](#stage-03-against-stage-02) | The comparison in short |
| [Full results](#full-results) | All tables and roofline |
| [Run it](#run-it) | Setup, tests, benchmarks |
| [Loads and metrics](#loads-and-metrics) | What is sent and what is measured |
| [Layout](#layout) | Folders in the repo |

---

## What changed and why

| What changed | Why |
|---|---|
| A request's cache row is freed the moment it finishes | In stage 02 a finished row kept computing a dummy input until the whole batch ended |
| The last running row moves into the freed one (`KVCache.move`), so the rows in use stay together | A step then covers only the rows that are running, with no gaps |
| Each step either prefills every waiting request that fits a free row, or decodes every running row | A new request starts within one step of arriving, instead of waiting for the batch to end. Prefill goes first |
| Prefill writes into the rows `first` to `first + count` | Waiting requests are prefilled together, without touching the rows already running |
| Aborting a request frees its row at once | A cancelled request stops using the batch immediately |

**Not changed:** each request still reserves a whole cache row (about 1,170 tokens) whatever its length, a long prompt is prefilled in one piece, and while a prefill runs no request decodes.

---

## Stage 03 against stage 02

| Capacity, all requests at once | Stage 02 | Stage 03 | Change |
|---|---|---|---|
| Common traffic (256 in, 128 out, each ±50%) | 8.63 req/s | 10.32 req/s | 1.2× |
| Long prompts (1,024 in, 128 out) | 10.47 req/s | 10.55 req/s | same |
| Mixed lengths (512 in, 256 out, each ±50%) | 2.78 req/s | 3.83 req/s | 1.4× |

Median wait for a first token (TTFT) and for the whole request, serving at a rate:

| Load | Stage 02: TTFT, whole request | Stage 03: TTFT, whole request | Rate kept, 02 → 03 |
|---|---|---|---|
| `shared-serve-light` (0.4/s) | 456 ms, 2.80 s | 22 ms, 2.15 s | 99% → 99% |
| `shared-serve-main` (3.5/s) | 1.83 s, 4.19 s | 27 ms, 2.49 s | 90% → 95% |
| `shared-serve-stress` (8/s) | 2.96 s, 6.34 s | 29 ms, 3.28 s | 87% → 94% |
| `mixed-serve` (2.5/s) | 6.84 s, 15.2 s | 36 ms, 7.68 s | 80% → 90% |
| `mixed-serve-over` (3.3/s) | 8.94 s, 19.5 s | 38 ms, 9.73 s | 70% → 85% |

- **The wait for a first token disappears:** 22 to 29 ms at every rate up to 8 requests per second, against seconds in stage 02. A new request no longer waits for a batch to end.
- **Whole requests finish sooner:** at 3.5 requests per second the median is 2.49 s against 4.19 s, and at 8 per second 3.28 s against 6.34 s.
- **More work gets done when lengths vary:** the wider the spread, the bigger the gain, because freed rows are refilled at once. Capacity is 1.20× on common traffic (±50% around 256 in, 128 out) and 1.38× on mixed lengths (2.78 → 3.83 requests per second); at 8 requests per second the output is 1.08× and at 3.3 mixed requests per second 1.22×.
- **Mixed lengths also cut the whole request:** at 2.5 requests per second the median whole request takes 7.68 s against 15.2 s, because a short request no longer waits for the longest in its batch.
- **Stage 03 also falls behind at 3.3 mixed requests per second** (85% of the planned rate kept), though its first token still arrives in 38 ms.
- **No gain on equal-length requests:** on long prompts every request is the same size, so a batch ends together and both stages do 10.6 requests per second.
- **The cost is a slower token for running requests:** prefill goes first, so requests already decoding pause while newcomers prefill. On `long-serve-over` a token takes 17.4 ms against 16.2 ms, and the 99th-percentile gap between tokens is 25 ms against 22 ms.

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

| Prompt tokens | First token, 02 → 03 | Each later token, 02 → 03 | Whole request, 02 → 03 |
|---|---|---|---|
| 128 | 15.8 → 16.0 ms | 15.0 → 14.7 ms | 0.99 → 0.97 s |
| 512 | 18.7 → 19.5 ms | 15.3 → 15.1 ms | 1.01 → 1.00 s |
| 1,024 | 26.6 → 27.0 ms | 14.8 → 15.2 ms | 0.98 → 1.01 s |
| 2,048 | 52.3 → 49.7 ms | 15.3 → 16.5 ms | 1.05 → 1.11 s |
| 4,096 | 113.3 → 113.1 ms | 15.9 → 16.0 ms | 1.14 → 1.15 s |

</details>

<details>
<summary>All requests at once</summary>

| Load | Measure | Stage 02 | Stage 03 | Change |
|---|---|---|---|---|
| `shared-throughput` | Requests/s | 8.63 | 10.32 | 1.2× |
|  | Output tok/s | 1,103.2 | 1,319.2 | 1.2× |
|  | TTFT p50 | 4.40 s | 1.74 s | 2.5× better |
|  | E2E p50 | 8.94 s | 7.87 s | same |
| `long-throughput` | Requests/s | 10.47 | 10.55 | same |
|  | Output tok/s | 1,339.7 | 1,350.6 | same |
|  | TTFT p50 | 1.72 s | 1.75 s | same |
|  | E2E p50 | 5.59 s | 5.61 s | same |
| `mixed-throughput` | Requests/s | 2.78 | 3.83 | 1.4× |
|  | Output tok/s | 714.0 | 985.2 | 1.4× |
|  | TTFT p50 | 21.6 s | 16.3 s | 1.3× better |
|  | E2E p50 | 35.6 s | 32.1 s | same |

</details>

<details>
<summary>Serving (p50 / p90 / p99)</summary>

| Load | Stage | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|---|
| `shared-serve-light` (0.4/s) | 02 | 99% | 0.46 / 2.14 / 2.84 s | 16.1 / 18.2 / 22.2 ms | 16.0 / 19.6 / 25.1 ms | 2.8 / 4.4 / 5.4 s |
|  | 03 | 99% | 22 / 30 / 43 ms | 16.4 / 17.6 / 18.5 ms | 16.1 / 19.2 / 24.5 ms | 2.1 / 2.9 / 3.4 s |
| `shared-serve-main` (3.5/s) | 02 | 90% | 1.8 / 3.3 / 3.7 s | 18.7 / 19.5 / 19.8 ms | 18.6 / 20.4 / 23.7 ms | 4.2 / 5.9 / 7.1 s |
|  | 03 | 95% | 27 / 34 / 37 ms | 19.1 / 20.2 / 20.5 ms | 18.1 / 21.1 / 37.8 ms | 2.5 / 3.4 / 3.8 s |
| `shared-serve-stress` (8/s) | 02 | 87%, saturated | 3.0 / 5.4 / 6.4 s | 28.3 / 31.2 / 32.5 ms | 28.2 / 31.9 / 36.2 ms | 6.3 / 9.4 / 11.0 s |
|  | 03 | 94% | 29 / 39 / 48 ms | 26.4 / 31.9 / 35.5 ms | 23.9 / 41.3 / 60.6 ms | 3.3 / 4.9 / 5.8 s |
| `long-serve` (0.22/s) | 02 | 100% | 0.05 / 1.07 / 1.90 s | 15.2 / 16.1 / 16.4 ms | 14.9 / 17.7 / 21.2 ms | 2.1 / 3.0 / 3.9 s |
|  | 03 | 100% | 35 / 50 / 91 ms | 16.1 / 17.8 / 19.1 ms | 15.9 / 19.0 / 22.8 ms | 2.1 / 2.3 / 2.5 s |
| `long-serve-over` (0.45/s) | 02 | 99% | 0.37 / 1.59 / 1.99 s | 16.2 / 16.7 / 16.8 ms | 15.7 / 18.5 / 21.9 ms | 2.4 / 3.6 / 4.1 s |
|  | 03 | 99% | 37 / 51 / 94 ms | 17.4 / 18.9 / 19.6 ms | 17.2 / 19.9 / 24.8 ms | 2.2 / 2.4 / 2.5 s |
| `mixed-serve` (2.5/s) | 02 | 80%, saturated | 6.8 / 12.5 / 15.3 s | 33.7 / 39.1 / 39.7 ms | 34.0 / 40.3 / 43.8 ms | 15.2 / 23.4 / 26.4 s |
|  | 03 | 90% | 36 / 49 / 64 ms | 31.2 / 35.5 / 37.7 ms | 30.0 / 37.3 / 59.1 ms | 7.7 / 11.5 / 12.7 s |
| `mixed-serve-over` (3.3/s) | 02 | 70%, saturated | 8.9 / 16.8 / 20.6 s | 39.9 / 48.2 / 49.6 ms | 40.2 / 49.1 / 53.8 ms | 19.5 / 29.0 / 34.5 s |
|  | 03 | 85%, saturated | 38 / 57 / 67 ms | 37.9 / 46.9 / 49.7 ms | 36.8 / 49.2 / 74.1 ms | 9.7 / 13.9 / 16.9 s |

</details>

<details>
<summary>Fixed batch and cold start</summary>

| Measure (p50) | Stage 02 | Stage 03 |
|---|---|---|
| `latency` prefill, until all 8 have a first token | 25 ms | 25 ms |
| `latency` decode step (batch of 8) | 15.7 ms | 15.7 ms |
| `latency` whole batch | 1.04 s | 1.05 s |
| Cold start to ready | 2.6 s | 2.6 s |
| First request TTFT | 0.65 s | 0.58 s |

</details>

<details>
<summary>Roofline and reading</summary>

Measured ceilings: about 86,296 GFLOP/s (bfloat16 matmul) and 672 GB/s; the ridge point is 128 FLOP/byte. The roofline load runs one request alone, so this is the step of a batch of 1 (`--max-batch 1`).

| Length | AI, 02 → 03 | Limit, 02 → 03 | Floor, 02 → 03 | Step (mean), 02 → 03 | Of ceiling, 02 → 03 | GPU busy, 02 → 03 |
|---|---|---|---|---|---|---|
| 128 | 1 → 1.0 | memory → memory | 1.6 → 1.8 ms | 16.4 → 15.8 ms | 10 → 11% | 3.5 → 3.6 ms |
| 512 | 1 → 1.0 | memory → memory | 1.7 → 1.9 ms | 20.6 → 17.9 ms | 8 → 10% | 3.8 → 3.8 ms |
| 1,024 | 1 → 1.1 | memory → memory | 1.8 → 2.0 ms | 19.3 → 17.9 ms | 9 → 11% | 3.7 → 3.9 ms |
| 2,048 | 1 → 1.2 | memory → memory | 1.9 → 2.1 ms | 17.4 → 18.8 ms | 11 → 11% | 4.1 → 4.1 ms |
| 4,096 | 1 → 1.3 | memory → memory | 2.3 → 2.5 ms | 18.1 → 18.1 ms | 12 → 14% | 4.5 → 4.4 ms |

![roofline](docs/results/roofline-c3f71be127df.png)

![decode step by length](docs/results/decode-step-by-length.png)

**Reading them**

- A step of one request is unchanged from stage 02: about 16 to 19 ms, with the GPU busy for 3.6 to 4.4 ms. Continuous batching changes which requests share a step, not what a step costs.
- Under load the step is longer: a token takes 26 ms at 8 requests per second, with more requests sharing each step and prefills squeezed in between.
- Cache memory sets the batch size: every request reserves a full row of about 1,170 tokens, however short it is, so the 8 GiB buffer holds only 64 requests.

</details>

---

## Run it

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/                      # correctness
./run_shared.sh stage-03-continuous        # all loads, then results/RESULTS.md and charts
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
