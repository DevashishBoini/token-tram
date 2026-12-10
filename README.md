# token-tram · Stage 04: chunked prefill

[Overview](https://github.com/DevashishBoini/token-tram) · [Write-up and charts](https://devashish-boini.vercel.app/projects/token-tram) · [← Stage 03](https://github.com/DevashishBoini/token-tram/tree/stage-03) · [Stage 05 →](https://github.com/DevashishBoini/token-tram/tree/stage-05)

An LLM inference engine built one stage at a time, each stage adding one technique and measured against the one before. Model: `Qwen/Qwen3-0.6B`.

## Contents

| Section | What is in it |
|---|---|
| [What changed and why](#what-changed-and-why) | Prompts go in piece by piece, and two ways to schedule that |
| [Stage 04 against stage 03](#stage-04-against-stage-03) | The comparison in short |
| [Budget sweep](#budget-sweep) | How big should a piece be? |
| [Full results](#full-results) | All tables and roofline |
| [Run it](#run-it) | Setup, tests, benchmarks |
| [Loads and metrics](#loads-and-metrics) | What is sent and what is measured |
| [Layout](#layout) | Folders in the repo |

---

## What changed and why

| What changed | Why |
|---|---|
| A prefill step takes at most `--prefill-budget` prompt tokens (default 512) | In stage 03 a long prompt was prefilled in one pass, and every decoding request waited for it |
| A longer prompt goes in over several steps (`Chunk`), and gets its first token when the last piece is in | The model sees the same tokens, in pieces |
| A row still being prefilled is carried through a decode step with a dummy input | The rows stay packed, as in stage 03 |
| `--schedule prefill-first` (default) or `alternate` | prefill-first runs prefill steps until no prompt is left, which is what the original engine did. alternate puts a decode step after every prefill step |

**Not changed:** each request still reserves a whole cache row, and a step is either a prefill or a decode, never both.

---

## Stage 04 against stage 03

**On this machine, chunked prefill mostly does not pay off.** It was meant to shorten the worst gaps between tokens when long prompts arrive. With prefill-first the gaps got longer; only `alternate` shortens them, and it pays with capacity and a slower first token.

| Load | Stage 03: TTFT p50, ITL p99 | Stage 04: TTFT p50, ITL p99 | Stage 04, alternate: TTFT p50, ITL p99 |
|---|---|---|---|
| `shared-serve-main` (3.5/s) | 27 ms, 38 ms | 28 ms, 42 ms | 31 ms, 42 ms |
| `shared-serve-stress` (8/s) | 29 ms, 61 ms | 32 ms, 69 ms | 35 ms, 58 ms |
| `mixed-serve-over` (3.3/s) | 38 ms, 74 ms | 53 ms, 96 ms | 79 ms, 80 ms |
| `longctx-serve` (1.5/s) | 100 ms, 130 ms | 196 ms, 226 ms | 389 ms, 80 ms |
| `longctx-serve-over` (2.4/s) | 172 ms, 142 ms | 3.04 s, 403 ms | 4.31 s, 89 ms |

| Capacity in requests/s, all requests at once | Stage 03 | Stage 04 | Stage 04, alternate |
|---|---|---|---|
| Common traffic (256 in, 128 out, each ±50%) | 10.32 | 9.05 | 8.89 |
| Mixed lengths (512 in, 256 out, each ±50%) | 3.83 | 3.54 | 3.48 |
| Long prompts (1,024 in, 128 out) | 10.55 | 8.28 | 5.14 |
| Very long prompts (3,072 in, 128 out) | 3.23 | 2.58 | 1.64 |

- **Why prefill-first does not help:** decoding still waits until every prompt is in, so the wait is as long as before, plus the cost of cutting the prompt up. The budget limits how big a step is, not how long decoding waits.
- **What alternate buys:** a running request waits for one piece at most. On `longctx-serve-over` the 99th-percentile gap is 89 ms against 142 ms in stage 03.
- **What it costs:** the prompt now takes turns with decoding, so the first token on that load takes 4.31 s against 172 ms, and capacity on 3,072-token prompts drops from 3.23 to 1.64 requests per second.
- **Why there is little to gain here:** a whole prompt of 3,072 tokens takes only about a tenth of a second on this GPU, while every extra step costs about 15 ms of launching work whatever its size. The technique pays when a prefill is long compared with a step.

---

## Budget sweep

`longctx-serve` (3,072-token prompts, 1.5 per second):

| Budget per prefill step | prefill-first: TTFT p50, ITL p99 | alternate: TTFT p50, ITL p99 |
|---|---|---|
| 256 tokens | 285 ms, 559 ms | 2.01 s, 70 ms |
| 512 tokens (default) | 196 ms, 226 ms | 389 ms, 80 ms |
| 1,024 tokens | 155 ms, 185 ms | 233 ms, 104 ms |
| 2,048 tokens | 132 ms, 159 ms | 169 ms, 108 ms |
| No limit (stage 03) | 100 ms, 130 ms | |

- With prefill-first a **larger** budget is better on both counts: fewer, bigger pieces.
- With alternate the budget trades one for the other: small pieces keep the gaps short and make the first token slow.

---

## Full results

| Setup | Details |
|---|---|
| GPU | RTX 5070 Ti (16 GB) |
| System | WSL2, 16 CPUs, 15 GiB RAM |
| Software | PyTorch 2.15.0 (CUDA 13.2) |
| Model | Qwen3-0.6B, bfloat16 |
| Method | Stage 03 was measured on an idle machine in the session that measured stages 00 to 02; stage 04 (and stage 03 on the 3,072-token loads) on the same GPU a few hours later. Runs vary by about 5% |

Full tables, charts and raw result files are in [docs/results](docs/results/RESULTS.md). The result files name the commits they were measured at; the published stages hold the same code, with the results and documentation added.

Click a section below to expand it.

<details>
<summary>One request, by prompt length</summary>

| Prompt tokens | Stage 03: first token | Stage 04: first token | Stage 04, alternate: first token | Stage 03: later token | Stage 04: later token | Stage 04, alternate: later token |
|---|---|---|---|---|---|---|
| 128 | 16.0 ms | 17.6 ms | 19.0 ms | 14.7 ms | 16.4 ms | 16.0 ms |
| 512 | 19.5 ms | 20.8 ms | 20.2 ms | 15.1 ms | 16.3 ms | 16.8 ms |
| 1,024 | 27.0 ms | 47.0 ms | 46.6 ms | 15.2 ms | 15.9 ms | 16.9 ms |
| 2,048 | 49.7 ms | 106.9 ms | 108.4 ms | 16.5 ms | 16.0 ms | 17.2 ms |
| 4,096 | 113.1 ms | 256.3 ms | 266.1 ms | 16.0 ms | 15.9 ms | 17.2 ms |

</details>

<details>
<summary>All requests at once</summary>

| Load | Measure | Stage 03 | Stage 04 | Stage 04, alternate |
|---|---|---|---|---|
| `shared-throughput` | Requests/s | 10.32 | 9.05 | 8.89 |
|  | Output tok/s | 1,319 | 1,158 | 1,137 |
|  | TTFT p50 | 1.74 s | 2.49 s | 2.76 s |
|  | ITL p50 | 35 ms | 38 ms | 39 ms |
|  | ITL p99 | 62 ms | 84 ms | 80 ms |
|  | E2E p50 | 7.87 s | 9.16 s | 9.47 s |
| `mixed-throughput` | Requests/s | 3.83 | 3.54 | 3.48 |
|  | Output tok/s | 985 | 911 | 894 |
|  | TTFT p50 | 16.3 s | 17.9 s | 18.5 s |
|  | ITL p50 | 56 ms | 57 ms | 59 ms |
|  | ITL p99 | 91 ms | 129 ms | 102 ms |
|  | E2E p50 | 32.1 s | 34.7 s | 35.6 s |
| `long-throughput` | Requests/s | 10.55 | 8.28 | 5.14 |
|  | Output tok/s | 1,351 | 1,059 | 658 |
|  | TTFT p50 | 1.75 s | 2.33 s | 5.95 s |
|  | ITL p50 | 29 ms | 32 ms | 76 ms |
|  | ITL p99 | 35 ms | 39 ms | 92 ms |
|  | E2E p50 | 5.61 s | 7.14 s | 15.9 s |
| `longctx-throughput` | Requests/s | 3.23 | 2.58 | 1.64 |
|  | Output tok/s | 414 | 331 | 209 |
|  | TTFT p50 | 8.99 s | 10.8 s | 16.6 s |
|  | ITL p50 | 27 ms | 26 ms | 71 ms |
|  | ITL p99 | 31 ms | 32 ms | 89 ms |
|  | E2E p50 | 12.4 s | 15.5 s | 25.5 s |

</details>

<details>
<summary>Serving (p50 / p90 / p99)</summary>

| Load | Stage | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|---|
| `shared-serve-light` (0.4/s) | 03 | 99% | 22 / 30 / 43 ms | 16.4 / 17.6 / 18.5 ms | 16.1 / 19.2 / 24.5 ms | 2.1 / 2.9 / 3.4 s |
|  | 04 | 99% | 29 / 57 / 157 ms | 17.6 / 18.8 / 19.4 ms | 17.2 / 20.2 / 25.3 ms | 2.3 / 3.2 / 3.5 s |
|  | 04 alt | 99% | 29 / 58 / 125 ms | 17.9 / 19.1 / 19.7 ms | 17.4 / 20.4 / 26.2 ms | 2.3 / 3.2 / 3.6 s |
| `shared-serve-main` (3.5/s) | 03 | 95% | 27 / 34 / 37 ms | 19.1 / 20.2 / 20.5 ms | 18.1 / 21.1 / 37.8 ms | 2.5 / 3.4 / 3.8 s |
|  | 04 | 95% | 28 / 37 / 47 ms | 21.2 / 23.2 / 23.5 ms | 19.9 / 23.5 / 41.6 ms | 2.7 / 3.9 / 4.2 s |
|  | 04 alt | 95% | 31 / 40 / 68 ms | 21.6 / 23.4 / 24.3 ms | 20.3 / 24.5 / 42.4 ms | 2.8 / 3.9 / 4.3 s |
| `shared-serve-stress` (8/s) | 03 | 94% | 29 / 39 / 48 ms | 26.4 / 31.9 / 35.5 ms | 23.9 / 41.3 / 60.6 ms | 3.3 / 4.9 / 5.8 s |
|  | 04 | 94% | 32 / 45 / 66 ms | 30.7 / 36.7 / 40.6 ms | 27.6 / 46.7 / 69.5 ms | 3.8 / 5.8 / 6.8 s |
|  | 04 alt | 94% | 35 / 59 / 97 ms | 31.5 / 37.7 / 41.9 ms | 28.4 / 47.5 / 58.0 ms | 3.9 / 5.9 / 7.0 s |
| `mixed-serve` (2.5/s) | 03 | 90% | 36 / 49 / 64 ms | 31.2 / 35.5 / 37.7 ms | 30.0 / 37.3 / 59.1 ms | 7.7 / 11.5 / 12.7 s |
|  | 04 | 90%, saturated | 47 / 64 / 101 ms | 33.0 / 38.3 / 40.8 ms | 31.0 / 38.9 / 76.7 ms | 8.1 / 12.2 / 13.7 s |
|  | 04 alt | 90%, saturated | 70 / 105 / 175 ms | 33.2 / 39.0 / 41.2 ms | 31.2 / 43.2 / 60.3 ms | 8.2 / 12.2 / 13.9 s |
| `mixed-serve-over` (3.3/s) | 03 | 85%, saturated | 38 / 57 / 67 ms | 37.9 / 46.9 / 49.7 ms | 36.8 / 49.2 / 74.1 ms | 9.7 / 13.9 / 16.9 s |
|  | 04 | 84%, saturated | 53 / 81 / 114 ms | 40.5 / 50.4 / 53.6 ms | 38.1 / 51.8 / 95.6 ms | 10.5 / 14.7 / 17.9 s |
|  | 04 alt | 84%, saturated | 79 / 143 / 232 ms | 41.2 / 51.9 / 55.3 ms | 39.4 / 59.2 / 80.0 ms | 10.8 / 15.2 / 18.5 s |
| `long-serve` (0.22/s) | 03 | 100% | 35 / 50 / 91 ms | 16.1 / 17.8 / 19.1 ms | 15.9 / 19.0 / 22.8 ms | 2.1 / 2.3 / 2.5 s |
|  | 04 | 100% | 61 / 113 / 220 ms | 17.0 / 19.5 / 20.0 ms | 16.9 / 20.3 / 24.0 ms | 2.2 / 2.5 / 2.7 s |
|  | 04 alt | 100% | 72 / 108 / 168 ms | 17.3 / 19.6 / 20.7 ms | 17.0 / 20.5 / 26.7 ms | 2.3 / 2.6 / 2.7 s |
| `long-serve-over` (0.45/s) | 03 | 99% | 37 / 51 / 94 ms | 17.4 / 18.9 / 19.6 ms | 17.2 / 19.9 / 24.8 ms | 2.2 / 2.4 / 2.5 s |
|  | 04 | 99% | 58 / 87 / 161 ms | 18.3 / 20.1 / 20.5 ms | 18.1 / 20.8 / 26.4 ms | 2.4 / 2.6 / 2.7 s |
|  | 04 alt | 99% | 75 / 90 / 187 ms | 18.4 / 20.2 / 21.1 ms | 18.1 / 21.0 / 39.7 ms | 2.4 / 2.6 / 2.8 s |
| `longctx-serve` (1.5/s) | 03 | 96% | 100 / 115 / 189 ms | 37.4 / 44.2 / 47.0 ms | 32.9 / 42.1 / 129.7 ms | 4.8 / 5.8 / 6.1 s |
|  | 04 | 96% | 196 / 226 / 358 ms | 44.7 / 55.4 / 60.2 ms | 33.7 / 46.1 / 225.6 ms | 5.9 / 7.2 / 7.8 s |
|  | 04 alt | 95% | 0.39 / 0.76 / 1.05 s | 47.3 / 55.9 / 60.2 ms | 40.9 / 71.8 / 80.4 ms | 6.5 / 7.8 / 8.1 s |
| `longctx-serve-over` (2.4/s) | 03 | 92% | 0.17 / 1.75 / 2.87 s | 56.9 / 59.7 / 59.8 ms | 48.2 / 53.7 / 142.3 ms | 7.5 / 9.3 / 10.4 s |
|  | 04 | 84%, saturated | 3.0 / 6.6 / 7.1 s | 68.2 / 69.6 / 69.8 ms | 48.6 / 52.3 / 403.2 ms | 10.8 / 15.2 / 15.9 s |
|  | 04 alt | 81%, saturated | 4.3 / 8.4 / 9.0 s | 70.1 / 70.4 / 70.4 ms | 73.3 / 85.4 / 89.1 ms | 12.2 / 17.3 / 17.9 s |

</details>

<details>
<summary>Fixed batch and cold start</summary>

| Measure (p50) | Stage 03 | Stage 04 | Stage 04, alternate |
|---|---|---|---|
| `latency` prefill, until all 8 have a first token | 25 ms | 40 ms | 57 ms |
| `latency` decode step (batch of 8) | 15.7 ms | 16.7 ms | 18.8 ms |
| `latency` whole batch | 1.05 s | 1.11 s | 1.26 s |
| Cold start to ready | 2.6 s | 2.7 s | 2.7 s |
| First request TTFT | 0.58 s | 0.59 s | 0.57 s |

</details>

<details>
<summary>Roofline and reading</summary>

Measured ceilings: about 87,258 GFLOP/s (bfloat16 matmul) and 694 GB/s; the ridge point is 126 FLOP/byte. The roofline load runs one request alone, so this is the step of a batch of 1.

| Length | AI, 03 → 04 | Limit, 03 → 04 | Floor, 03 → 04 | Step (mean), 03 → 04 | Of ceiling, 03 → 04 | GPU busy, 03 → 04 |
|---|---|---|---|---|---|---|
| 128 | 1 → 1.0 | memory → memory | 1.8 → 1.7 ms | 15.8 → 16.2 ms | 11 → 11% | 3.6 → 3.7 ms |
| 512 | 1 → 1.0 | memory → memory | 1.9 → 1.8 ms | 17.9 → 18.6 ms | 10 → 10% | 3.8 → 3.9 ms |
| 1,024 | 1 → 1.1 | memory → memory | 2.0 → 1.9 ms | 17.9 → 20.0 ms | 11 → 9% | 3.9 → 4.0 ms |
| 2,048 | 1 → 1.2 | memory → memory | 2.1 → 2.1 ms | 18.8 → 17.9 ms | 11 → 12% | 4.1 → 4.3 ms |
| 4,096 | 1 → 1.3 | memory → memory | 2.5 → 2.4 ms | 18.1 → 18.3 ms | 14 → 13% | 4.4 → 4.6 ms |

![roofline](docs/results/roofline-c3f71be127df.png)

![decode step by length](docs/results/decode-step-by-length.png)

**Reading them**

- A decode step of one request is unchanged: chunking only changes how prompts go in.
- A 4,096-token prompt takes 256 ms to its first token against 113 ms in stage 03: it now goes in as eight pieces of 512, each a step with its own launch cost, and every piece after the first needs a mask the first does not.

</details>

---

## Run it

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/                                                  # correctness
./run_shared.sh stage-04-chunked                                          # all loads, prefill-first
./run_shared.sh stage-04-chunked-alternate --schedule alternate           # all loads, alternate
poetry run python -m bench serve --prefill-budget 1024                    # or one load with another budget
```

`tests/test_golden.py` compares the engine with Hugging Face run on the same machine. Where bfloat16 breaks a near-tie the other way, a different token is accepted. A benchmark run in which any request produces the wrong number of tokens is rejected. Results go to `results/<label>/`; the report only compares runs of the same workload.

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

Throughput and serving loads send 4 untimed warmup requests before each measured run. With three runs, the median is reported.

The engine is given a batch limit of 64 and 8 GiB of cache (about 1,170 tokens per request). The 3,072-token loads use `--max-batch 16`, about 4,680 tokens per request. `roofline` and `ctx-*` use `--max-batch 1`.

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
