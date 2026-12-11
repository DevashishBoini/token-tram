# token-tram · Stage 07: overlap

[Overview](https://github.com/DevashishBoini/token-tram) · [Write-up and charts](https://devashish-boini.vercel.app/projects/token-tram) · [← Stage 06](https://github.com/DevashishBoini/token-tram/tree/stage-06) · [Stage 08 →](https://github.com/DevashishBoini/token-tram/tree/stage-08)

An LLM inference engine built one stage at a time, each stage adding one technique and measured against the one before. Model: `Qwen/Qwen3-0.6B`.

## Contents

| Section | What is in it |
|---|---|
| [What changed and why](#what-changed-and-why) | Launch the next step before reading this one |
| [Stage 07 against stage 06](#stage-07-against-stage-06) | What it gains and what it costs |
| [Full results](#full-results) | All tables and roofline |
| [Run it](#run-it) | Setup, tests, benchmarks |
| [Loads and metrics](#loads-and-metrics) | What is sent and what is measured |
| [Layout](#layout) | Folders in the repo |

---

## What changed and why

| What changed | Why |
|---|---|
| A step is launched before the tokens of the step before it are read | The CPU waited for the GPU, and then the GPU waited while the CPU prepared the next step |
| The chosen tokens stay on the GPU, and the next step takes them as input there | The next step can be launched without the CPU knowing them |
| Data goes to the GPU through pinned memory, without waiting (`to_device`) | Building a GPU tensor from a Python list waits for all queued GPU work, which cancelled the overlap: the first version was slower with overlap than without |
| An end-of-sequence token is found one step late, and the extra token is dropped | By the time it is read, the next step is already running |
| Before a request is preempted, the tokens in flight are read | It will be prefilled again from them |
| `--no-overlap` turns it off | To measure what it is worth |

**Not changed:** the pages, the prefix cache, the decode kernel and the scheduling of stage 06.

---

## Stage 07 against stage 06

**On this machine overlap gains little, and the first token arrives one step later.** The table compares the same code with overlap off and on:

| Output tokens/s, median of 3 runs (lowest to highest) | Overlap off | Overlap on | Change |
|---|---|---|---|
| Common traffic (256 in, 128 out, each ±50%) | 3,517 (3,514 to 3,597) | 3,626 (3,427 to 3,683) | +3% |
| Mixed lengths (512 in, 256 out, each ±50%) | 2,678 (2,659 to 2,707) | 2,795 (2,795 to 2,796) | +4% |
| Long prompts (1,024 in, 128 out) | 1,345 (1,341 to 1,351) | 1,396 (1,395 to 1,399) | +4% |
| Very long prompts (3,072 in, 128 out) | 448 (393 to 450) | 458 (458 to 459) | +2% |
| Widely varying prompts (102 to 1,945 in) | 1,197 (1,074 to 1,202) | 1,222 (1,071 to 1,271) | +2% |
| Shared 1,024-token prefix | 4,614 (4,541 to 4,631) | 4,520 (3,212 to 4,554) | -2% |

- **About 2 to 4% more throughput** on five of the six loads, and none on the shared-prefix load.
- **It is clearest on mixed lengths and long prompts** (+4% and +4%), where every run with overlap beat every run without it. Elsewhere the difference is within what two runs of the same code can differ by, which on this machine is occasionally far more than 5%, so the table gives medians.

**The cost: a token is reported one step later.**

| Load, at a rate | First token p50, 06 → 07 | Gap between tokens p50, 06 → 07 | Whole request p50, 06 → 07 |
|---|---|---|---|
| `shared-serve-light` (0.4/s) | 26 ms → 39 ms | 13.9 → 13.1 ms | 1.86 s → 1.82 s |
| `shared-serve-main` (3.5/s) | 25 ms → 37 ms | 14.2 → 13.8 ms | 2.04 s → 2.01 s |
| `shared-serve-stress` (8/s) | 26 ms → 38 ms | 14.6 → 14.2 ms | 2.12 s → 2.02 s |
| `mixed-serve` (2.5/s) | 36 ms → 49 ms | 14.5 → 14.0 ms | 4.10 s → 3.96 s |
| `prefix-serve` (4/s) | 25 ms → 39 ms | 14.9 → 14.1 ms | 2.05 s → 1.99 s |

- **The first token takes about one step longer** at low and moderate rates. The gaps between later tokens do not grow.
- **The first request of a process takes longer:** 750 → 1021 ms. It now waits for the first decode step to be launched too, which is when that kernel is first loaded; with `--no-overlap` the same code takes about as long as stage 06.
- **Why so little to gain:** a step here is mostly the CPU launching work. The GPU is busy for only about a third of it, and overlap can at best hide the shorter of the two.

---

## Full results

| Setup | Details |
|---|---|
| GPU | RTX 5070 Ti (16 GB) |
| System | WSL2, 16 CPUs, 15 GiB RAM |
| Software | PyTorch 2.15.0 (CUDA 13.2) |
| Model | Qwen3-0.6B, bfloat16 |
| Method | Stages 06 and 07 were measured on the same GPU, one load at a time. Loads during which something else was using the GPU were run again. Runs vary by about 5% |

Full tables, charts and raw result files are in [docs/results](docs/results/RESULTS.md). The result files name the commits they were measured at; the published stages hold the same code, with the results and documentation added.

Click a section below to expand it.

<details>
<summary>One request, by prompt length</summary>

| Prompt tokens | Stage 06: first token | Stage 07: first token | Stage 06: later token | Stage 07: later token |
|---|---|---|---|---|
| 128 | 14.8 ms | 27.3 ms | 13.2 ms | 12.9 ms |
| 512 | 19.7 ms | 29.3 ms | 13.3 ms | 13.3 ms |
| 1,024 | 39.6 ms | 45.4 ms | 14.8 ms | 13.1 ms |
| 2,048 | 88.4 ms | 91.9 ms | 13.7 ms | 13.0 ms |
| 4,096 | 215.1 ms | 213.2 ms | 14.3 ms | 13.2 ms |

</details>

<details>
<summary>All requests at once</summary>

| Load | Measure | Stage 06 | Stage 07 |
|---|---|---|---|
| `shared-throughput` | Requests/s | 25.62 | 28.04 |
|  | Output tok/s | 3,275 | 3,586 |
|  | TTFT p50 | 778 ms | 753 ms |
|  | ITL p50 | 18 ms | 17 ms |
|  | ITL p99 | 24 ms | 28 ms |
|  | E2E p50 | 3.90 s | 3.61 s |
| `mixed-throughput` | Requests/s | 10.05 | 10.30 |
|  | Output tok/s | 2,583 | 2,646 |
|  | TTFT p50 | 2.46 s | 2.47 s |
|  | ITL p50 | 24 ms | 22 ms |
|  | ITL p99 | 112 ms | 109 ms |
|  | E2E p50 | 13.9 s | 13.6 s |
| `long-throughput` | Requests/s | 10.30 | 10.62 |
|  | Output tok/s | 1,319 | 1,359 |
|  | TTFT p50 | 2.04 s | 1.99 s |
|  | ITL p50 | 23 ms | 22 ms |
|  | ITL p99 | 26 ms | 31 ms |
|  | E2E p50 | 5.88 s | 5.69 s |
| `longctx-throughput` | Requests/s | 3.25 | 3.41 |
|  | Output tok/s | 416 | 436 |
|  | TTFT p50 | 8.44 s | 7.88 s |
|  | ITL p50 | 23 ms | 22 ms |
|  | ITL p99 | 208 ms | 206 ms |
|  | E2E p50 | 14.2 s | 13.4 s |
| `skew-throughput` | Requests/s | 9.49 | 9.86 |
|  | Output tok/s | 1,161 | 1,207 |
|  | TTFT p50 | 8.40 s | 8.00 s |
|  | ITL p50 | 24 ms | 23 ms |
|  | ITL p99 | 214 ms | 210 ms |
|  | E2E p50 | 14.6 s | 13.9 s |
| `prefix-throughput` | Requests/s | 34.70 | 35.56 |
|  | Output tok/s | 4,463 | 4,572 |
|  | TTFT p50 | 821 ms | 834 ms |
|  | ITL p50 | 25 ms | 23 ms |
|  | ITL p99 | 28 ms | 31 ms |
|  | E2E p50 | 4.68 s | 4.59 s |

</details>

<details>
<summary>Serving (p50 / p90 / p99)</summary>

| Load | Stage | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|---|
| `shared-serve-light` (0.4/s) | 06 | 99% | 26 / 48 / 81 ms | 14.4 / 15.2 / 15.8 ms | 13.9 / 16.2 / 20.1 ms | 1.9 / 2.6 / 2.8 s |
|  | 07 | 99% | 39 / 57 / 138 ms | 13.5 / 14.6 / 15.0 ms | 13.1 / 15.7 / 18.4 ms | 1.8 / 2.5 / 2.7 s |
| `shared-serve-main` (3.5/s) | 06 | 96% | 25 / 34 / 41 ms | 15.1 / 17.8 / 20.2 ms | 14.2 / 18.6 / 38.6 ms | 2.0 / 2.9 / 3.3 s |
|  | 07 | 96% | 37 / 46 / 55 ms | 14.9 / 15.6 / 16.4 ms | 13.8 / 17.0 / 30.6 ms | 2.0 / 2.7 / 3.0 s |
| `shared-serve-stress` (8/s) | 06 | 95% | 26 / 32 / 41 ms | 16.9 / 18.0 / 18.9 ms | 14.6 / 29.0 / 47.2 ms | 2.1 / 3.0 / 3.4 s |
|  | 07 | 96% | 38 / 45 / 52 ms | 16.1 / 17.1 / 18.0 ms | 14.2 / 25.6 / 41.9 ms | 2.0 / 2.9 / 3.1 s |
| `mixed-serve` (2.5/s) | 06 | 94% | 36 / 50 / 65 ms | 15.9 / 17.3 / 19.1 ms | 14.5 / 17.7 / 50.5 ms | 4.1 / 5.6 / 6.3 s |
|  | 07 | 94% | 49 / 62 / 95 ms | 15.4 / 15.8 / 16.1 ms | 14.0 / 17.2 / 44.9 ms | 4.0 / 5.4 / 5.8 s |
| `mixed-serve-over` (3.3/s) | 06 | 92% | 38 / 51 / 83 ms | 16.7 / 18.1 / 19.1 ms | 15.1 / 18.0 / 54.1 ms | 4.2 / 5.8 / 6.6 s |
|  | 07 | 92% | 47 / 62 / 79 ms | 15.6 / 16.7 / 17.5 ms | 14.1 / 17.6 / 47.6 ms | 4.0 / 5.6 / 6.2 s |
| `long-serve` (0.22/s) | 06 | 100% | 53 / 111 / 203 ms | 14.5 / 15.9 / 18.7 ms | 14.1 / 16.8 / 22.4 ms | 1.9 / 2.1 / 2.4 s |
|  | 07 | 100% | 74 / 144 / 214 ms | 13.9 / 18.2 / 19.6 ms | 14.2 / 18.7 / 25.0 ms | 1.9 / 2.4 / 2.6 s |
| `long-serve-over` (0.45/s) | 06 | 99% | 50 / 66 / 133 ms | 14.8 / 15.5 / 16.0 ms | 14.0 / 16.5 / 20.2 ms | 1.9 / 2.0 / 2.1 s |
|  | 07 | 99% | 59 / 78 / 169 ms | 14.3 / 16.1 / 17.1 ms | 13.8 / 16.8 / 21.8 ms | 1.9 / 2.1 / 2.3 s |
| `longctx-serve` (1.5/s) | 06 | 97% | 158 / 177 / 297 ms | 18.6 / 21.8 / 24.7 ms | 14.9 / 17.4 / 166.8 ms | 2.5 / 2.9 / 3.3 s |
|  | 07 | 98% | 169 / 191 / 304 ms | 18.0 / 21.9 / 24.8 ms | 14.2 / 17.3 / 160.6 ms | 2.5 / 3.0 / 3.3 s |
| `longctx-serve-over` (2.4/s) | 06 | 96% | 163 / 230 / 311 ms | 23.0 / 29.0 / 32.8 ms | 16.1 / 18.7 / 180.1 ms | 3.1 / 3.9 / 4.3 s |
|  | 07 | 96% | 168 / 222 / 305 ms | 20.4 / 26.4 / 29.3 ms | 14.7 / 17.4 / 164.1 ms | 2.8 / 3.6 / 3.9 s |
| `skew-serve` (3/s) | 06 | 95% | 62 / 97 / 153 ms | 17.3 / 19.0 / 21.3 ms | 14.5 / 17.0 / 94.4 ms | 2.2 / 3.7 / 4.2 s |
|  | 07 | 95% | 69 / 105 / 162 ms | 16.5 / 19.8 / 21.7 ms | 14.1 / 18.1 / 84.6 ms | 2.2 / 3.6 / 4.3 s |
| `skew-serve-over` (5.5/s) | 06 | 92% | 67 / 121 / 244 ms | 20.7 / 38.6 / 48.7 ms | 15.2 / 36.8 / 158.7 ms | 2.6 / 6.4 / 8.5 s |
|  | 07 | 92% | 75 / 121 / 182 ms | 19.2 / 26.1 / 31.3 ms | 14.6 / 21.4 / 122.4 ms | 2.4 / 4.5 / 5.7 s |
| `squeeze-serve` (0.5/s, 0.5 GiB cache) | 06 | 99% | 37 / 52 / 81 ms | 14.4 / 15.5 / 16.5 ms | 13.9 / 16.5 / 20.6 ms | 3.7 / 5.1 / 5.8 s |
|  | 07 | 99% | 47 / 62 / 102 ms | 13.9 / 14.6 / 15.1 ms | 13.4 / 15.7 / 18.1 ms | 3.6 / 4.8 / 5.4 s |
| `prefix-serve` (4/s) | 06 | 97% | 25 / 33 / 39 ms | 16.3 / 17.4 / 18.2 ms | 14.9 / 18.6 / 36.7 ms | 2.1 / 2.9 / 3.2 s |
|  | 07 | 97% | 39 / 55 / 67 ms | 15.0 / 20.7 / 21.9 ms | 14.1 / 21.2 / 40.8 ms | 2.0 / 3.1 / 3.7 s |
| `prefix-serve-over` (12/s) | 06 | 90% | 27 / 34 / 39 ms | 19.6 / 21.1 / 22.3 ms | 16.0 / 33.0 / 55.7 ms | 2.4 / 3.5 / 3.9 s |
|  | 07 | 92% | 37 / 46 / 67 ms | 17.0 / 18.1 / 19.0 ms | 14.1 / 27.4 / 43.2 ms | 2.1 / 3.1 / 3.4 s |
| `prefix-cold-serve` (4/s, cold) | 06 | 97% | 25 / 30 / 37 ms | 15.8 / 17.0 / 18.0 ms | 14.3 / 17.8 / 35.5 ms | 2.0 / 2.9 / 3.2 s |
|  | 07 | 97% | 40 / 52 / 66 ms | 15.7 / 18.1 / 22.6 ms | 14.6 / 20.0 / 38.2 ms | 2.0 / 2.9 / 3.6 s |
| `prefix3k-serve` (2/s, 3,072-token prefix) | 06 | 98% | 30 / 36 / 45 ms | 15.6 / 16.9 / 19.0 ms | 14.5 / 17.8 / 37.7 ms | 2.0 / 2.9 / 3.4 s |
|  | 07 | 98% | 43 / 56 / 61 ms | 15.5 / 17.7 / 18.3 ms | 15.6 / 18.1 / 35.5 ms | 2.1 / 3.0 / 3.3 s |

</details>

<details>
<summary>Fixed batch and cold start</summary>

| Measure (p50) | Stage 06 | Stage 07 |
|---|---|---|
| `latency` prefill, until all 8 have a first token | 35 ms | 43 ms |
| `latency` decode step (batch of 8) | 14.0 ms | 13.2 ms |
| `latency` whole batch | 0.94 s | 0.88 s |
| Cold start to ready | 2.4 s | 2.4 s |
| First request TTFT | 0.75 s | 1.02 s |

</details>

<details>
<summary>Roofline and reading</summary>

Measured ceilings: about 96,301 GFLOP/s (bfloat16 matmul) and 723 GB/s; the ridge point is 133 FLOP/byte. The roofline load runs one request alone, so this is the step of a batch of 1.

| Length | AI, 06 → 07 | Limit, 06 → 07 | Floor, 06 → 07 | Step (mean), 06 → 07 | Of ceiling, 06 → 07 | GPU busy, 06 → 07 |
|---|---|---|---|---|---|---|
| 128 | 1 → 1.0 | memory → memory | 1.7 → 1.7 ms | 13.6 → 12.9 ms | 12 → 13% | 3.5 → 3.5 ms |
| 512 | 1 → 1.0 | memory → memory | 1.7 → 1.7 ms | 16.6 → 16.6 ms | 10 → 10% | 3.7 → 3.7 ms |
| 1,024 | 1 → 1.1 | memory → memory | 1.8 → 1.8 ms | 16.2 → 18.1 ms | 11 → 10% | 4.0 → 4.0 ms |
| 2,048 | 1 → 1.2 | memory → memory | 2.0 → 2.0 ms | 16.0 → 17.1 ms | 12 → 12% | 4.6 → 4.7 ms |
| 4,096 | 1 → 1.3 | memory → memory | 2.3 → 2.3 ms | 16.7 → 16.1 ms | 14 → 14% | 5.8 → 5.8 ms |

![roofline](docs/results/roofline-c3f71be127df.png)

![decode step by length](docs/results/decode-step-by-length.png)

**Reading them**

- The GPU does the same work per step. Overlap changes when the CPU waits for it.
- A step of one request: 13.2 → 12.9 ms at 128 tokens, 14.3 → 13.2 ms at 4,096.
- The GPU is busy for 3.5 to 5.8 ms of a step of 12.9 to 18.1 ms. The rest is the CPU launching the work, which overlap cannot hide.

</details>

---

## Run it

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/                           # correctness
./run_shared.sh stage-07-overlap                   # all loads, then results/RESULTS.md and charts
./run_shared.sh stage-07-no-overlap --no-overlap   # the same with overlap off
```

The decode kernel is written in Triton, which needs a C compiler the first time it runs. Without a system one, `conda install gcc_linux-64` and set `CC=x86_64-conda-linux-gnu-gcc`. On a machine without a GPU the engine uses the plain PyTorch path.

`tests/test_golden.py` compares the engine with Hugging Face run on the same machine, with overlap on and off. Where bfloat16 breaks a near-tie the other way, a different token is accepted. A benchmark run in which any request produces the wrong number of tokens, or leaves a page held, is rejected. Results go to `results/<label>/`; the report only compares runs of the same workload.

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
