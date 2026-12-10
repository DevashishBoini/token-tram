# token-tram · Stage 05: paged KV cache

[Overview](https://github.com/DevashishBoini/token-tram) · [Write-up and charts](https://devashish-boini.vercel.app/projects/token-tram) · [← Stage 04](https://github.com/DevashishBoini/token-tram/tree/stage-04) · [Stage 06 →](https://github.com/DevashishBoini/token-tram/tree/stage-06)

An LLM inference engine built one stage at a time, each stage adding one technique and measured against the one before. Model: `Qwen/Qwen3-0.6B`.

## Contents

| Section | What is in it |
|---|---|
| [What changed and why](#what-changed-and-why) | A pool of pages instead of one row per request |
| [Stage 05 against stage 04](#stage-05-against-stage-04) | The comparison in short |
| [Full results](#full-results) | All tables and roofline |
| [Run it](#run-it) | Setup, tests, benchmarks |
| [Loads and metrics](#loads-and-metrics) | What is sent and what is measured |
| [Layout](#layout) | Folders in the repo |

---

## What changed and why

| What changed | Why |
|---|---|
| The KV cache is a pool of 16-token pages, and a request holds a list of them | A row had to be sized for the longest request, so short requests wasted most of it and the batch stayed small |
| A finished request returns its pages | Nothing has to be moved to keep rows packed |
| When the pool runs dry, the newest running request is preempted and later prefilled again | A request's length is not known in advance, so memory can run out mid-way |
| A request is admitted only if a free page remains for each running request | Admitting until the pool is full only leads to preemption: on a skewed load this cut preemptions from 275 to 59 in a trial run |
| A decode step uses a Triton kernel that reads the pages where they lie (`paged_attention.py`) | The first version copied each request's pages together before attending, which made a decode step about three times slower than stage 04 |
| Prefill pieces of several requests share one forward pass | With pages there is nothing special about rows that are not next to each other |
| The batch limit goes from 64 to 256 | Pages, not rows, now limit the memory |

**Not changed:** the scheduling of stage 04 (prefill-first by default), and each request still computes its whole prompt.

---

## Stage 05 against stage 04

| Capacity in requests/s, all requests at once | Stage 04 | Stage 05 |
|---|---|---|
| Common traffic (256 in, 128 out, each ±50%) | 9.05 | 26.20 |
| Mixed lengths (512 in, 256 out, each ±50%) | 3.54 | 9.88 |
| Long prompts (1,024 in, 128 out) | 8.28 | 9.99 |
| Very long prompts (3,072 in, 128 out) | 2.58 | 3.01 |
| Widely varying prompts (102 to 1,945 in) | 4.25 | 7.93 |

On the widely varying load stage 04 needs `--max-batch 32`, so that each row fits the longest request; on 3,072-token prompts it needs `--max-batch 16`.

| Load | Stage 04: TTFT p50, ITL p99 | Stage 05: TTFT p50, ITL p99 |
|---|---|---|
| `shared-serve-main` (3.5/s) | 28 ms, 42 ms | 24 ms, 33 ms |
| `shared-serve-stress` (8/s) | 32 ms, 69 ms | 26 ms, 52 ms |
| `mixed-serve-over` (3.3/s) | 53 ms, 96 ms | 40 ms, 55 ms |
| `longctx-serve-over` (2.4/s) | 3.04 s, 403 ms | 165 ms, 174 ms |
| `skew-serve-over` (5.5/s) | 371 ms, 175 ms | 67 ms, 137 ms |

- **Capacity roughly triples where requests are short:** 2.9× on common traffic and 2.8× on mixed lengths. Two things changed together and were not measured apart: up to 256 requests share a step instead of 64, and the decode step itself is faster.
- **Memory goes where the tokens are:** on the widely varying load capacity is 1.9×, and at 5.5 requests per second stage 05 keeps 91% of the rate against 76%.
- **Long prompts no longer queue for a row:** at 2.4 requests per second the median first token takes 165 ms against 3.04 s.
- **The usual gap between tokens shrinks:** at 8 requests per second 16 ms against 28 ms.
- **The cost is a longer tail when the pool runs dry:** with every request sent at once, a preempted request is prefilled again while the others wait. On `longctx-throughput` the 99th-percentile gap is 212 ms against 32 ms.

---

## Full results

| Setup | Details |
|---|---|
| GPU | RTX 5070 Ti (16 GB) |
| System | WSL2, 16 CPUs, 15 GiB RAM |
| Software | PyTorch 2.15.0 (CUDA 13.2) |
| Model | Qwen3-0.6B, bfloat16 |
| Method | Stages 04 and 05 were measured on the same GPU on one day, one load at a time. Runs vary by about 5% |

Full tables, charts and raw result files are in [docs/results](docs/results/RESULTS.md). The result files name the commits they were measured at; the published stages hold the same code, with the results and documentation added.

Click a section below to expand it.

<details>
<summary>One request, by prompt length</summary>

| Prompt tokens | Stage 04: first token | Stage 05: first token | Stage 04: later token | Stage 05: later token |
|---|---|---|---|---|
| 128 | 17.6 ms | 16.3 ms | 16.4 ms | 13.4 ms |
| 512 | 20.8 ms | 20.2 ms | 16.3 ms | 13.6 ms |
| 1,024 | 47.0 ms | 41.5 ms | 15.9 ms | 13.8 ms |
| 2,048 | 106.9 ms | 92.8 ms | 16.0 ms | 14.7 ms |
| 4,096 | 256.3 ms | 225.9 ms | 15.9 ms | 13.9 ms |

</details>

<details>
<summary>All requests at once</summary>

| Load | Measure | Stage 04 | Stage 05 |
|---|---|---|---|
| `shared-throughput` | Requests/s | 9.05 | 26.20 |
|  | Output tok/s | 1,158 | 3,351 |
|  | TTFT p50 | 2.49 s | 793 ms |
|  | ITL p50 | 38 ms | 18 ms |
|  | ITL p99 | 84 ms | 26 ms |
|  | E2E p50 | 9.16 s | 3.88 s |
| `mixed-throughput` | Requests/s | 3.54 | 9.88 |
|  | Output tok/s | 911 | 2,539 |
|  | TTFT p50 | 17.9 s | 2.54 s |
|  | ITL p50 | 57 ms | 24 ms |
|  | ITL p99 | 129 ms | 114 ms |
|  | E2E p50 | 34.7 s | 14.1 s |
| `long-throughput` | Requests/s | 8.28 | 9.99 |
|  | Output tok/s | 1,059 | 1,279 |
|  | TTFT p50 | 2.33 s | 2.11 s |
|  | ITL p50 | 32 ms | 23 ms |
|  | ITL p99 | 39 ms | 27 ms |
|  | E2E p50 | 7.14 s | 6.07 s |
| `longctx-throughput` | Requests/s | 2.58 | 3.01 |
|  | Output tok/s | 331 | 385 |
|  | TTFT p50 | 10.8 s | 8.89 s |
|  | ITL p50 | 26 ms | 23 ms |
|  | ITL p99 | 32 ms | 212 ms |
|  | E2E p50 | 15.5 s | 15.8 s |
| `skew-throughput` | Requests/s | 4.25 | 7.93 |
|  | Output tok/s | 521 | 970 |
|  | TTFT p50 | 19.4 s | 10.2 s |
|  | ITL p50 | 47 ms | 25 ms |
|  | ITL p99 | 158 ms | 222 ms |
|  | E2E p50 | 25.1 s | 17.9 s |

</details>

<details>
<summary>Serving (p50 / p90 / p99)</summary>

| Load | Stage | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|---|
| `shared-serve-light` (0.4/s) | 04 | 99% | 29 / 57 / 157 ms | 17.6 / 18.8 / 19.4 ms | 17.2 / 20.2 / 25.3 ms | 2.3 / 3.2 / 3.5 s |
|  | 05 | 99% | 27 / 69 / 179 ms | 14.7 / 15.7 / 16.1 ms | 14.1 / 16.8 / 19.4 ms | 1.9 / 2.7 / 3.0 s |
| `shared-serve-main` (3.5/s) | 04 | 95% | 28 / 37 / 47 ms | 21.2 / 23.2 / 23.5 ms | 19.9 / 23.5 / 41.6 ms | 2.7 / 3.9 / 4.2 s |
|  | 05 | 96% | 24 / 31 / 38 ms | 15.1 / 15.6 / 16.2 ms | 13.9 / 16.8 / 33.4 ms | 2.0 / 2.7 / 2.9 s |
| `shared-serve-stress` (8/s) | 04 | 94% | 32 / 45 / 66 ms | 30.7 / 36.7 / 40.6 ms | 27.6 / 46.7 / 69.5 ms | 3.8 / 5.8 / 6.8 s |
|  | 05 | 95% | 26 / 34 / 47 ms | 17.8 / 18.9 / 19.6 ms | 15.7 / 29.9 / 52.0 ms | 2.2 / 3.2 / 3.5 s |
| `mixed-serve` (2.5/s) | 04 | 90%, saturated | 47 / 64 / 101 ms | 33.0 / 38.3 / 40.8 ms | 31.0 / 38.9 / 76.7 ms | 8.1 / 12.2 / 13.7 s |
|  | 05 | 94% | 37 / 51 / 72 ms | 16.0 / 16.8 / 17.3 ms | 14.6 / 17.1 / 52.2 ms | 4.1 / 5.7 / 6.2 s |
| `mixed-serve-over` (3.3/s) | 04 | 84%, saturated | 53 / 81 / 114 ms | 40.5 / 50.4 / 53.6 ms | 38.1 / 51.8 / 95.6 ms | 10.5 / 14.7 / 17.9 s |
|  | 05 | 92% | 40 / 53 / 74 ms | 17.1 / 18.2 / 19.1 ms | 15.9 / 17.8 / 55.3 ms | 4.3 / 6.1 / 6.7 s |
| `long-serve` (0.22/s) | 04 | 100% | 61 / 113 / 220 ms | 17.0 / 19.5 / 20.0 ms | 16.9 / 20.3 / 24.0 ms | 2.2 / 2.5 / 2.7 s |
|  | 05 | 100% | 59 / 131 / 231 ms | 15.1 / 15.7 / 16.0 ms | 14.3 / 16.7 / 18.4 ms | 2.0 / 2.1 / 2.1 s |
| `long-serve-over` (0.45/s) | 04 | 99% | 58 / 87 / 161 ms | 18.3 / 20.1 / 20.5 ms | 18.1 / 20.8 / 26.4 ms | 2.4 / 2.6 / 2.7 s |
|  | 05 | 99% | 53 / 99 / 161 ms | 15.2 / 15.8 / 16.5 ms | 14.4 / 16.8 / 19.0 ms | 2.0 / 2.1 / 2.2 s |
| `longctx-serve` (1.5/s) | 04 | 96% | 196 / 226 / 358 ms | 44.7 / 55.4 / 60.2 ms | 33.7 / 46.1 / 225.6 ms | 5.9 / 7.2 / 7.8 s |
|  | 05 | 97% | 162 / 172 / 303 ms | 18.3 / 22.3 / 25.8 ms | 14.7 / 16.9 / 168.3 ms | 2.5 / 3.0 / 3.4 s |
| `longctx-serve-over` (2.4/s) | 04 | 84%, saturated | 3.0 / 6.6 / 7.1 s | 68.2 / 69.6 / 69.8 ms | 48.6 / 52.3 / 403.2 ms | 10.8 / 15.2 / 15.9 s |
|  | 05 | 96% | 165 / 226 / 311 ms | 23.2 / 28.6 / 32.7 ms | 16.5 / 18.6 / 173.9 ms | 3.1 / 3.8 / 4.3 s |
| `skew-serve` (3/s) | 04 | 93% | 65 / 97 / 158 ms | 28.6 / 35.2 / 39.1 ms | 24.9 / 32.9 / 111.6 ms | 3.4 / 6.3 / 7.8 s |
|  | 05 | 95% | 62 / 96 / 157 ms | 17.1 / 19.2 / 22.0 ms | 14.3 / 17.2 / 97.2 ms | 2.2 / 3.6 / 4.2 s |
| `skew-serve-over` (5.5/s) | 04 | 76%, saturated | 0.37 / 4.68 / 5.92 s | 56.2 / 59.1 / 66.6 ms | 46.0 / 84.1 / 174.9 ms | 8.1 / 12.9 / 14.9 s |
|  | 05 | 91% | 67 / 105 / 174 ms | 21.0 / 24.3 / 30.8 ms | 15.1 / 18.8 / 137.1 ms | 2.6 / 4.5 / 5.4 s |

</details>

<details>
<summary>Fixed batch and cold start</summary>

| Measure (p50) | Stage 04 | Stage 05 |
|---|---|---|
| `latency` prefill, until all 8 have a first token | 40 ms | 36 ms |
| `latency` decode step (batch of 8) | 16.7 ms | 13.9 ms |
| `latency` whole batch | 1.11 s | 0.93 s |
| Cold start to ready | 2.7 s | 2.3 s |
| First request TTFT | 0.59 s | 0.77 s |

</details>

<details>
<summary>Roofline and reading</summary>

Measured ceilings: about 92,312 GFLOP/s (bfloat16 matmul) and 692 GB/s; the ridge point is 133 FLOP/byte. The roofline load runs one request alone, so this is the step of a batch of 1.

| Length | AI, 04 → 05 | Limit, 04 → 05 | Floor, 04 → 05 | Step (mean), 04 → 05 | Of ceiling, 04 → 05 | GPU busy, 04 → 05 |
|---|---|---|---|---|---|---|
| 128 | 1 → 1.0 | memory → memory | 1.7 → 1.7 ms | 16.2 → 14.1 ms | 11 → 12% | 3.7 → 3.7 ms |
| 512 | 1 → 1.0 | memory → memory | 1.8 → 1.8 ms | 18.6 → 16.4 ms | 10 → 11% | 3.9 → 3.9 ms |
| 1,024 | 1 → 1.1 | memory → memory | 1.9 → 1.9 ms | 20.0 → 16.6 ms | 9 → 11% | 4.0 → 4.2 ms |
| 2,048 | 1 → 1.2 | memory → memory | 2.1 → 2.1 ms | 17.9 → 24.5 ms | 12 → 8% | 4.3 → 4.9 ms |
| 4,096 | 1 → 1.3 | memory → memory | 2.4 → 2.4 ms | 18.3 → 16.3 ms | 13 → 15% | 4.6 → 6.0 ms |

![roofline](docs/results/roofline-c3f71be127df.png)

![decode step by length](docs/results/decode-step-by-length.png)

**Reading them**

- A decode step of one request is slightly faster: 16.4 → 13.4 ms at 128 tokens and 15.9 → 13.9 ms at 4,096.
- The work and the bytes a step needs are the same: paging changes where the keys and values lie, not how much of them is read.
- The first request of a process is slower (589 → 771 ms): the decode kernel is compiled or loaded the first time it is used.

</details>

<details>
<summary>Loads only stage 05 ran (the baseline for the prefix cache in stage 06)</summary>

| Load | Stage | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|---|
| `squeeze-serve` (0.5/s, 0.5 GiB cache) | 05 | 99% | 38 / 57 / 145 ms | 14.7 / 15.4 / 15.7 ms | 14.0 / 16.7 / 18.9 ms | 3.8 / 5.0 / 5.6 s |
| `prefix-serve` (4/s) | 05 | 97% | 69 / 102 / 127 ms | 19.1 / 22.3 / 24.1 ms | 14.6 / 17.4 / 127.9 ms | 2.5 / 3.6 / 4.2 s |
| `prefix-serve-over` (12/s) | 05 | 61%, saturated | 4.3 / 12.3 / 13.1 s | 63.7 / 69.4 / 77.6 ms | 24.6 / 131.2 / 239.1 ms | 13.5 / 17.8 / 20.1 s |
| `prefix-cold-serve` (4/s, cold) | 05 | 97% | 70 / 102 / 137 ms | 19.2 / 22.6 / 24.5 ms | 14.6 / 17.6 / 129.0 ms | 2.5 / 3.6 / 4.2 s |
| `prefix3k-serve` (2/s, 3,072-token prefix) | 05 | 97% | 193 / 361 / 550 ms | 25.0 / 35.4 / 41.0 ms | 16.6 / 19.4 / 364.7 ms | 3.4 / 5.5 / 6.5 s |

| Load | Requests/s | Output tok/s |
|---|---|---|
| `prefix-throughput` | 7.45 | 958 |

</details>

---

## Run it

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/                      # correctness
./run_shared.sh stage-05-paged                # all loads, then results/RESULTS.md and charts
poetry run python -m bench serve --kv-gib 4   # or one load with a smaller cache
```

The decode kernel is written in Triton, which needs a C compiler the first time it runs. Without a system one, `conda install gcc_linux-64` and set `CC=x86_64-conda-linux-gnu-gcc`. On a machine without a GPU the engine uses the plain PyTorch path.

`tests/test_golden.py` compares the engine with Hugging Face run on the same machine. Where bfloat16 breaks a near-tie the other way, a different token is accepted. A benchmark run in which any request produces the wrong number of tokens, or leaves a page held, is rejected. Results go to `results/<label>/`; the report only compares runs of the same workload.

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

The engine is given 8 GiB of cache, about 75,000 tokens in pages of 16, and a batch limit of 256 (`--kv-gib 8 --max-batch 256`), except where the table says otherwise.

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
impl/       engine.py, kv_cache.py, paged_attention.py, layers.py, models/, sampling.py, config.py, loader.py
bench/      the benchmark harness
reference/  the test prompts and Hugging Face's answers to them
tests/
```
