# token-tram · Stage 06: prefix cache

[Overview](https://github.com/DevashishBoini/token-tram) · [Write-up and charts](https://devashish-boini.vercel.app/projects/token-tram) · [← Stage 05](https://github.com/DevashishBoini/token-tram/tree/stage-05) · [Stage 07 →](https://github.com/DevashishBoini/token-tram/tree/stage-07)

An LLM inference engine built one stage at a time, each stage adding one technique and measured against the one before. Model: `Qwen/Qwen3-0.6B`.

## Contents

| Section | What is in it |
|---|---|
| [What changed and why](#what-changed-and-why) | Keep full pages, and reuse them for prompts that start the same way |
| [Stage 06 against stage 05](#stage-06-against-stage-05) | The comparison in short |
| [Full results](#full-results) | All tables and roofline |
| [Run it](#run-it) | Setup, tests, benchmarks |
| [Loads and metrics](#loads-and-metrics) | What is sent and what is measured |
| [Layout](#layout) | Folders in the repo |

---

## What changed and why

| What changed | Why |
|---|---|
| Full pages are kept in a radix tree over their tokens (`radix_cache.py`) | A page's keys and values depend only on its tokens and everything before them, so a path in the tree names its contents |
| A new request takes the longest cached prefix of its prompt, in whole pages, and prefills only the rest | A shared system prompt is computed once instead of once per request |
| A request locks the path it uses | Several requests can read the same pages, and none of them can lose them |
| Pages nobody has locked stay cached until the free list is empty, then the least recently used ends of branches go first | The cache costs no extra memory: it is the memory that would otherwise sit idle |
| A page goes into the tree as soon as it is full, after a prefill piece or a decode step | Later requests can share a request that is still running |
| A preempted request's pages usually stay in the tree | It comes back without computing them again |
| `--no-prefix-cache` turns it off | To measure what it is worth |

**Not changed:** the pages, the decode kernel and the scheduling of stage 05. At least the last token of a prompt is always computed, since the first output token comes from it.

---

## Stage 06 against stage 05

Every prompt in the `prefix-*` loads starts with the same 1,024 tokens (3,072 in `prefix3k-serve`) and ends with 64 to 192 of its own.

| Capacity in requests/s, all requests at once | Stage 05 | Stage 06 | Change |
|---|---|---|---|
| Shared 1,024-token prefix | 7.45 | 34.70 | 4.7× |
| Common traffic, nothing shared | 26.20 | 25.62 | same |
| Mixed lengths, nothing shared | 9.88 | 10.05 | same |
| Widely varying prompts, nothing shared | 7.93 | 9.49 | 1.2× |

| Load with a shared prefix | Stage 05: TTFT p50, ITL p99, whole request | Stage 06: TTFT p50, ITL p99, whole request | Rate kept, 05 → 06 |
|---|---|---|---|
| `prefix-serve` (4/s) | 69 ms, 128 ms, 2.50 s | 25 ms, 37 ms, 2.05 s | 97% → 97% |
| `prefix-serve-over` (12/s) | 4.30 s, 239 ms, 13.5 s | 27 ms, 56 ms, 2.45 s | 61% → 90% |
| `prefix-cold-serve` (4/s, cold) | 70 ms, 129 ms, 2.48 s | 25 ms, 36 ms, 1.96 s | 97% → 97% |
| `prefix3k-serve` (2/s, 3,072-token prefix) | 193 ms, 365 ms, 3.37 s | 30 ms, 38 ms, 1.98 s | 97% → 98% |

- **Most of the prompt is never computed:** 89% of prompt tokens came from the cache with the 1,024-token prefix, 96% with the 3,072-token one.
- **4.7× the capacity** when every request shares the prefix.
- **A rate stage 05 cannot keep becomes easy:** at 12 requests per second the median first token takes 27 ms against 4.30 s.
- **Running requests stop being held up:** with little left to prefill, the 99th-percentile gap between tokens with the 3,072-token prefix is 38 ms against 365 ms.
- **An empty cache barely matters here:** it fills with the first requests, and `prefix-cold-serve` matches the warm run.
- **No real cost when nothing is shared:** on the other loads capacity and median latencies are within the run-to-run spread, or better. p99 values move both ways by up to some tens of milliseconds, as they also do between two runs of the same code.
- **Preemption got cheaper:** on `skew-throughput`, which shares nothing, preemptions fell from 59 to 21 and capacity rose, most likely because a preempted request finds its own pages still cached.
- **What this does not show:** the prompts here share one prefix exactly. Real traffic shares less, and the gain shrinks with the shared part.

---

## Full results

| Setup | Details |
|---|---|
| GPU | RTX 5070 Ti (16 GB) |
| System | WSL2, 16 CPUs, 15 GiB RAM |
| Software | PyTorch 2.15.0 (CUDA 13.2) |
| Model | Qwen3-0.6B, bfloat16 |
| Method | Stages 05 and 06 were measured on the same GPU, one load at a time. Loads during which something else was using the GPU were run again. Runs vary by about 5% |

Full tables, charts and raw result files are in [docs/results](docs/results/RESULTS.md). The result files name the commits they were measured at; the published stages hold the same code, with the results and documentation added.

Click a section below to expand it.

<details>
<summary>One request, by prompt length</summary>

| Prompt tokens | Stage 05: first token | Stage 06: first token | Stage 05: later token | Stage 06: later token |
|---|---|---|---|---|
| 128 | 16.3 ms | 14.8 ms | 13.4 ms | 13.2 ms |
| 512 | 20.2 ms | 19.7 ms | 13.6 ms | 13.3 ms |
| 1,024 | 41.5 ms | 39.6 ms | 13.8 ms | 14.8 ms |
| 2,048 | 92.8 ms | 88.4 ms | 14.7 ms | 13.7 ms |
| 4,096 | 225.9 ms | 215.1 ms | 13.9 ms | 14.3 ms |

</details>

<details>
<summary>All requests at once</summary>

| Load | Measure | Stage 05 | Stage 06 |
|---|---|---|---|
| `shared-throughput` | Requests/s | 26.20 | 25.62 |
|  | Output tok/s | 3,351 | 3,275 |
|  | TTFT p50 | 793 ms | 778 ms |
|  | ITL p50 | 18 ms | 18 ms |
|  | ITL p99 | 26 ms | 24 ms |
|  | E2E p50 | 3.88 s | 3.90 s |
| `mixed-throughput` | Requests/s | 9.88 | 10.05 |
|  | Output tok/s | 2,539 | 2,583 |
|  | TTFT p50 | 2.54 s | 2.46 s |
|  | ITL p50 | 24 ms | 24 ms |
|  | ITL p99 | 114 ms | 112 ms |
|  | E2E p50 | 14.1 s | 13.9 s |
| `long-throughput` | Requests/s | 9.99 | 10.30 |
|  | Output tok/s | 1,279 | 1,319 |
|  | TTFT p50 | 2.11 s | 2.04 s |
|  | ITL p50 | 23 ms | 23 ms |
|  | ITL p99 | 27 ms | 26 ms |
|  | E2E p50 | 6.07 s | 5.88 s |
| `longctx-throughput` | Requests/s | 3.01 | 3.25 |
|  | Output tok/s | 385 | 416 |
|  | TTFT p50 | 8.89 s | 8.44 s |
|  | ITL p50 | 23 ms | 23 ms |
|  | ITL p99 | 212 ms | 208 ms |
|  | E2E p50 | 15.8 s | 14.2 s |
| `skew-throughput` | Requests/s | 7.93 | 9.49 |
|  | Output tok/s | 970 | 1,161 |
|  | TTFT p50 | 10.2 s | 8.40 s |
|  | ITL p50 | 25 ms | 24 ms |
|  | ITL p99 | 222 ms | 214 ms |
|  | E2E p50 | 17.9 s | 14.6 s |
| `prefix-throughput` | Requests/s | 7.45 | 34.70 |
|  | Output tok/s | 958 | 4,463 |
|  | TTFT p50 | 10.3 s | 821 ms |
|  | ITL p50 | 24 ms | 25 ms |
|  | ITL p99 | 191 ms | 28 ms |
|  | E2E p50 | 18.0 s | 4.68 s |

</details>

<details>
<summary>Serving (p50 / p90 / p99)</summary>

| Load | Stage | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|---|
| `prefix-serve` (4/s) | 05 | 97% | 69 / 102 / 127 ms | 19.1 / 22.3 / 24.1 ms | 14.6 / 17.4 / 127.9 ms | 2.5 / 3.6 / 4.2 s |
|  | 06 | 97% | 25 / 33 / 39 ms | 16.3 / 17.4 / 18.2 ms | 14.9 / 18.6 / 36.7 ms | 2.1 / 2.9 / 3.2 s |
| `prefix-serve-over` (12/s) | 05 | 61%, saturated | 4.3 / 12.3 / 13.1 s | 63.7 / 69.4 / 77.6 ms | 24.6 / 131.2 / 239.1 ms | 13.5 / 17.8 / 20.1 s |
|  | 06 | 90% | 27 / 34 / 39 ms | 19.6 / 21.1 / 22.3 ms | 16.0 / 33.0 / 55.7 ms | 2.4 / 3.5 / 3.9 s |
| `prefix-cold-serve` (4/s, cold) | 05 | 97% | 70 / 102 / 137 ms | 19.2 / 22.6 / 24.5 ms | 14.6 / 17.6 / 129.0 ms | 2.5 / 3.6 / 4.2 s |
|  | 06 | 97% | 25 / 30 / 37 ms | 15.8 / 17.0 / 18.0 ms | 14.3 / 17.8 / 35.5 ms | 2.0 / 2.9 / 3.2 s |
| `prefix3k-serve` (2/s, 3,072-token prefix) | 05 | 97% | 193 / 361 / 550 ms | 25.0 / 35.4 / 41.0 ms | 16.6 / 19.4 / 364.7 ms | 3.4 / 5.5 / 6.5 s |
|  | 06 | 98% | 30 / 36 / 45 ms | 15.6 / 16.9 / 19.0 ms | 14.5 / 17.8 / 37.7 ms | 2.0 / 2.9 / 3.4 s |
| `shared-serve-light` (0.4/s) | 05 | 99% | 27 / 69 / 179 ms | 14.7 / 15.7 / 16.1 ms | 14.1 / 16.8 / 19.4 ms | 1.9 / 2.7 / 3.0 s |
|  | 06 | 99% | 26 / 48 / 81 ms | 14.4 / 15.2 / 15.8 ms | 13.9 / 16.2 / 20.1 ms | 1.9 / 2.6 / 2.8 s |
| `shared-serve-main` (3.5/s) | 05 | 96% | 24 / 31 / 38 ms | 15.1 / 15.6 / 16.2 ms | 13.9 / 16.8 / 33.4 ms | 2.0 / 2.7 / 2.9 s |
|  | 06 | 96% | 25 / 34 / 41 ms | 15.1 / 17.8 / 20.2 ms | 14.2 / 18.6 / 38.6 ms | 2.0 / 2.9 / 3.3 s |
| `shared-serve-stress` (8/s) | 05 | 95% | 26 / 34 / 47 ms | 17.8 / 18.9 / 19.6 ms | 15.7 / 29.9 / 52.0 ms | 2.2 / 3.2 / 3.5 s |
|  | 06 | 95% | 26 / 32 / 41 ms | 16.9 / 18.0 / 18.9 ms | 14.6 / 29.0 / 47.2 ms | 2.1 / 3.0 / 3.4 s |
| `mixed-serve` (2.5/s) | 05 | 94% | 37 / 51 / 72 ms | 16.0 / 16.8 / 17.3 ms | 14.6 / 17.1 / 52.2 ms | 4.1 / 5.7 / 6.2 s |
|  | 06 | 94% | 36 / 50 / 65 ms | 15.9 / 17.3 / 19.1 ms | 14.5 / 17.7 / 50.5 ms | 4.1 / 5.6 / 6.3 s |
| `mixed-serve-over` (3.3/s) | 05 | 92% | 40 / 53 / 74 ms | 17.1 / 18.2 / 19.1 ms | 15.9 / 17.8 / 55.3 ms | 4.3 / 6.1 / 6.7 s |
|  | 06 | 92% | 38 / 51 / 83 ms | 16.7 / 18.1 / 19.1 ms | 15.1 / 18.0 / 54.1 ms | 4.2 / 5.8 / 6.6 s |
| `long-serve` (0.22/s) | 05 | 100% | 59 / 131 / 231 ms | 15.1 / 15.7 / 16.0 ms | 14.3 / 16.7 / 18.4 ms | 2.0 / 2.1 / 2.1 s |
|  | 06 | 100% | 53 / 111 / 203 ms | 14.5 / 15.9 / 18.7 ms | 14.1 / 16.8 / 22.4 ms | 1.9 / 2.1 / 2.4 s |
| `long-serve-over` (0.45/s) | 05 | 99% | 53 / 99 / 161 ms | 15.2 / 15.8 / 16.5 ms | 14.4 / 16.8 / 19.0 ms | 2.0 / 2.1 / 2.2 s |
|  | 06 | 99% | 50 / 66 / 133 ms | 14.8 / 15.5 / 16.0 ms | 14.0 / 16.5 / 20.2 ms | 1.9 / 2.0 / 2.1 s |
| `longctx-serve` (1.5/s) | 05 | 97% | 162 / 172 / 303 ms | 18.3 / 22.3 / 25.8 ms | 14.7 / 16.9 / 168.3 ms | 2.5 / 3.0 / 3.4 s |
|  | 06 | 97% | 158 / 177 / 297 ms | 18.6 / 21.8 / 24.7 ms | 14.9 / 17.4 / 166.8 ms | 2.5 / 2.9 / 3.3 s |
| `longctx-serve-over` (2.4/s) | 05 | 96% | 165 / 226 / 311 ms | 23.2 / 28.6 / 32.7 ms | 16.5 / 18.6 / 173.9 ms | 3.1 / 3.8 / 4.3 s |
|  | 06 | 96% | 163 / 230 / 311 ms | 23.0 / 29.0 / 32.8 ms | 16.1 / 18.7 / 180.1 ms | 3.1 / 3.9 / 4.3 s |
| `skew-serve` (3/s) | 05 | 95% | 62 / 96 / 157 ms | 17.1 / 19.2 / 22.0 ms | 14.3 / 17.2 / 97.2 ms | 2.2 / 3.6 / 4.2 s |
|  | 06 | 95% | 62 / 97 / 153 ms | 17.3 / 19.0 / 21.3 ms | 14.5 / 17.0 / 94.4 ms | 2.2 / 3.7 / 4.2 s |
| `skew-serve-over` (5.5/s) | 05 | 91% | 67 / 105 / 174 ms | 21.0 / 24.3 / 30.8 ms | 15.1 / 18.8 / 137.1 ms | 2.6 / 4.5 / 5.4 s |
|  | 06 | 92% | 67 / 121 / 244 ms | 20.7 / 38.6 / 48.7 ms | 15.2 / 36.8 / 158.7 ms | 2.6 / 6.4 / 8.5 s |
| `squeeze-serve` (0.5/s, 0.5 GiB cache) | 05 | 99% | 38 / 57 / 145 ms | 14.7 / 15.4 / 15.7 ms | 14.0 / 16.7 / 18.9 ms | 3.8 / 5.0 / 5.6 s |
|  | 06 | 99% | 37 / 52 / 81 ms | 14.4 / 15.5 / 16.5 ms | 13.9 / 16.5 / 20.6 ms | 3.7 / 5.1 / 5.8 s |

</details>

<details>
<summary>Fixed batch and cold start</summary>

| Measure (p50) | Stage 05 | Stage 06 |
|---|---|---|
| `latency` prefill, until all 8 have a first token | 36 ms | 35 ms |
| `latency` decode step (batch of 8) | 13.9 ms | 14.0 ms |
| `latency` whole batch | 0.93 s | 0.94 s |
| Cold start to ready | 2.3 s | 2.4 s |
| First request TTFT | 0.77 s | 0.75 s |

</details>

<details>
<summary>Roofline and reading</summary>

Measured ceilings: about 96,365 GFLOP/s (bfloat16 matmul) and 726 GB/s; the ridge point is 133 FLOP/byte. The roofline load runs one request alone, so this is the step of a batch of 1.

| Length | AI, 05 → 06 | Limit, 05 → 06 | Floor, 05 → 06 | Step (mean), 05 → 06 | Of ceiling, 05 → 06 | GPU busy, 05 → 06 |
|---|---|---|---|---|---|---|
| 128 | 1 → 1.0 | memory → memory | 1.7 → 1.7 ms | 14.1 → 13.6 ms | 12 → 12% | 3.7 → 3.5 ms |
| 512 | 1 → 1.0 | memory → memory | 1.8 → 1.7 ms | 16.4 → 16.6 ms | 11 → 10% | 3.9 → 3.7 ms |
| 1,024 | 1 → 1.1 | memory → memory | 1.9 → 1.8 ms | 16.6 → 16.2 ms | 11 → 11% | 4.2 → 4.0 ms |
| 2,048 | 1 → 1.2 | memory → memory | 2.1 → 2.0 ms | 24.5 → 16.0 ms | 8 → 12% | 4.9 → 4.6 ms |
| 4,096 | 1 → 1.3 | memory → memory | 2.4 → 2.3 ms | 16.3 → 16.7 ms | 15 → 14% | 6.0 → 5.8 ms |

![roofline](docs/results/roofline-c3f71be127df.png)

![decode step by length](docs/results/decode-step-by-length.png)

**Reading them**

- A step of one request costs the same as in stage 05: 13.4 and 13.2 ms at 128 tokens, 13.9 and 14.3 ms at 4,096.
- The prefix cache does not make a step faster. It removes prefill work: tokens already cached are never run through the model again.

</details>

---

## Run it

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/                      # correctness
./run_shared.sh stage-06-prefix               # all loads, then results/RESULTS.md and charts
poetry run python -m bench serve --dataset shared-prefix --prefix-len 1024 --no-prefix-cache   # one load, cache off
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
impl/       engine.py, kv_cache.py, paged_attention.py, radix_cache.py, layers.py, models/, sampling.py, config.py, loader.py
bench/      the benchmark harness
reference/  the test prompts and Hugging Face's answers to them
tests/
```
