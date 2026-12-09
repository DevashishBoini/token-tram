# token-tram · Stage 01: KV cache

[Overview](https://github.com/DevashishBoini/token-tram) · [Write-up and charts](https://devashish-boini.vercel.app/projects/token-tram) · [← Stage 00](https://github.com/DevashishBoini/token-tram/tree/stage-00) · [Stage 02 →](https://github.com/DevashishBoini/token-tram/tree/stage-02)

An LLM inference engine built one stage at a time, each stage adding one technique and measured against the one before. Model: `Qwen/Qwen3-0.6B`.

## Contents

| Section | What is in it |
|---|---|
| [What changed and why](#what-changed-and-why) | The KV cache, and the reason for each change |
| [Stage 01 against stage 00](#stage-01-against-stage-00) | The comparison in short |
| [Full results](#full-results) | All tables and roofline |
| [Run it](#run-it) | Setup, tests, benchmarks |
| [Loads and metrics](#loads-and-metrics) | What is sent and what is measured |
| [Layout](#layout) | Folders in the repo |

---

## What changed and why

| What changed | Why |
|---|---|
| The keys and values of every earlier token are kept (`impl/kv_cache.py`) | Stage 00 recomputed them for every output token, so each token cost more than the last |
| After the prompt, each step runs the model on one new token | The earlier tokens are already in the cache, so a decode step's work drops from up to 5,555 GFLOP to about 2 |
| One contiguous buffer per request, reserved for prompt plus maximum output | Nothing is reallocated while decoding. A request that stops early leaves part of it unused |
| Only the key-value heads are stored | About 112 KiB per token, instead of one copy for every query head |
| Only the first input gets a causal mask | A later input is a single token, which may attend to everything before it |

**Not changed:** requests are still served one at a time, so a request waits for every request ahead of it.

---

## Stage 01 against stage 00

One request at a time (batch of 1), p50 of 5 runs.

| Input tokens | Output tokens | Prefill, 00 → 01 | Decode, 00 → 01 | Whole request, 00 → 01 |
|---|---|---|---|---|
| 128 | 64 | 15.3 → 17.4 ms | 15.2 → 15.9 ms | 0.99 → 1.07 s |
| 512 | 64 | 17.9 → 18.1 ms | 19.6 → 15.4 ms | 1.27 → 1.03 s |
| 1,024 | 64 | 27.3 → 26.5 ms | 28.0 → 14.8 ms | 1.79 → 0.99 s |
| 2,048 | 64 | 50.1 → 48.8 ms | 51.7 → 15.5 ms | 3.28 → 1.04 s |
| 4,096 | 64 | 108.9 → 114.3 ms | 114.9 → 15.2 ms | 7.28 → 1.08 s |

| Capacity, all requests at once | Stage 00 | Stage 01 | Change |
|---|---|---|---|
| Common traffic (256 in, 128 out, each ±50%) | 0.46 req/s | 0.51 req/s | same |
| Long prompts (1,024 in, 128 out) | 0.27 req/s | 0.51 req/s | 1.9× |

- **Decode is now flat** at about 15 ms at every length: 7.6× faster at 4,096 tokens.
- **Prefill is unchanged:** the cache has nothing to reuse on the first pass.
- **Short requests gain little:** at 128 tokens a step costs about 16 ms in both stages, because the CPU launching work hides the saved GPU work. The gain shows from about 512 tokens (1.3×).
- **The main rate (3.5 req/s) is still saturated** in both stages (14% and 15% of the planned rate kept). Batching is the next stage's job.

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

| Prompt tokens | First token, 00 → 01 | Each later token, 00 → 01 | Whole request, 00 → 01 |
|---|---|---|---|
| 128 | 15.3 → 17.4 ms | 15.2 → 15.9 ms | 0.99 → 1.07 s |
| 512 | 17.9 → 18.1 ms | 19.6 → 15.4 ms | 1.27 → 1.03 s |
| 1,024 | 27.3 → 26.5 ms | 28.0 → 14.8 ms | 1.79 → 0.99 s |
| 2,048 | 50.1 → 48.8 ms | 51.7 → 15.5 ms | 3.28 → 1.04 s |
| 4,096 | 108.9 → 114.3 ms | 114.9 → 15.2 ms | 7.28 → 1.08 s |

</details>

<details>
<summary>All requests at once</summary>

| Load | Measure | Stage 00 | Stage 01 | Change |
|---|---|---|---|---|
| `shared-throughput` | Requests/s | 0.46 | 0.51 | same |
|  | Output tok/s | 59.3 | 65.6 | same |
|  | TTFT p50 | 132.5 s | 120.4 s | same |
|  | E2E p50 | 135.2 s | 123.0 s | same |
| `long-throughput` | Requests/s | 0.27 | 0.51 | 1.9× |
|  | Output tok/s | 34.4 | 65.3 | 1.9× |
|  | TTFT p50 | 184.4 s | 97.5 s | 1.9× better |
|  | E2E p50 | 188.2 s | 99.4 s | 1.9× better |

</details>

<details>
<summary>Serving (p50 / p90 / p99)</summary>

| Load | Stage | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|---|
| `shared-serve-light` (0.4/s) | 00 | 98% | 2.0 / 7.0 / 13.0 s | 16.7 / 17.7 / 18.1 ms | 16.8 / 18.6 / 22.0 ms | 4.2 / 8.9 / 15.8 s |
|  | 01 | 99% | 1.3 / 4.7 / 10.9 s | 15.2 / 15.9 / 16.3 ms | 14.8 / 17.6 / 21.2 ms | 3.3 / 6.9 / 13.4 s |
| `shared-serve-main` (3.5/s) | 00 | 14%, saturated | 176.5 / 332.8 / 366.2 s | 16.8 / 17.6 / 17.8 ms | 16.8 / 18.6 / 22.0 ms | 179.0 / 334.5 / 369.0 s |
|  | 01 | 15%, saturated | 153.3 / 290.6 / 320.7 s | 15.0 / 15.4 / 15.7 ms | 14.6 / 17.1 / 20.9 ms | 155.5 / 292.0 / 323.3 s |
| `long-serve` (0.22/s) | 00 | 99% | 1.0 / 5.3 / 9.6 s | 29.1 / 29.4 / 29.6 ms | 28.9 / 30.8 / 32.6 ms | 4.7 / 9.0 / 13.3 s |
|  | 01 | 100% | 0.05 / 1.21 / 1.93 s | 14.8 / 15.8 / 17.2 ms | 14.5 / 17.3 / 21.0 ms | 2.0 / 3.3 / 3.8 s |
| `long-serve-over` (0.45/s) | 00 | 69%, saturated | 65.2 / 115.4 / 119.8 s | 30.3 / 30.5 / 30.6 ms | 30.2 / 32.2 / 34.1 ms | 69.0 / 119.2 / 123.6 s |
|  | 01 | 99% | 0.96 / 3.66 / 7.76 s | 15.5 / 16.3 / 16.7 ms | 15.3 / 17.9 / 21.6 ms | 2.9 / 5.7 / 9.8 s |

</details>

<details>
<summary>Fixed batch and cold start</summary>

| Measure (p50) | Stage 00 | Stage 01 |
|---|---|---|
| `latency` prefill, until all 8 have a first token | 7.39 s | 7.04 s |
| `latency` decode step (batch of 8) | 15.8 ms | 15.3 ms |
| `latency` whole batch | 8.44 s | 8.03 s |
| Cold start to ready | 2.6 s | 2.7 s |
| First request TTFT | 0.65 s | 0.57 s |

</details>

<details>
<summary>Roofline and reading</summary>

Measured ceilings: about 90,689 GFLOP/s (bfloat16 matmul) and 725 GB/s. Arithmetic intensity (AI) is FLOPs per byte read; the ridge point is 125, below which a step is limited by memory and above which by compute.

| Length | AI, 00 → 01 | Limit, 00 → 01 | Floor, 00 → 01 | Step (mean), 00 → 01 | Of ceiling, 00 → 01 | GPU busy, 00 → 01 |
|---|---|---|---|---|---|---|
| 128 | 106 → 1.0 | memory → memory | 1.6 → 1.7 ms | 16.3 → 15.9 ms | 10 → 11% | 6.1 → 3.6 ms |
| 512 | 414 → 1.0 | compute → memory | 5.2 → 1.7 ms | 19.8 → 18.3 ms | 26 → 9% | 12.3 → 3.7 ms |
| 1,024 | 869 → 1.1 | compute → memory | 10.9 → 1.8 ms | 27.8 → 17.7 ms | 39 → 10% | 21.5 → 3.9 ms |
| 2,048 | 1,931 → 1.2 | compute → memory | 24.2 → 2.0 ms | 51.2 → 16.9 ms | 47 → 12% | 46.1 → 4.1 ms |
| 4,096 | 4,660 → 1.3 | compute → memory | 58.5 → 2.3 ms | 114.6 → 17.2 ms | 51 → 13% | 110.5 → 4.2 ms |

![roofline](docs/results/roofline-c3f71be127df.png)

![decode step by length](docs/results/decode-step-by-length.png)

**Reading them**

- A step costs about 16 ms whatever the work, and the GPU is busy for only 4 to 4 ms of it in stage 01. On this fast GPU a step is limited by the CPU launching work, not by the GPU, so the cache's saving shows only once the recomputed work exceeds that fixed cost.
- That is why the two stages are close on common traffic (256 in, 128 out, so sequences of at most 384 tokens): `shared-throughput` is 0.464 against 0.513 requests per second. The cache pays off on long sequences: 1.9× on 1,024-token prompts, and 7.6× per token at 4,096.
- The cache moves the step from compute-bound to memory-bound, with an AI of about 1; it then reaches only 9 to 13% of the bandwidth ceiling.
- At 0.22 requests per second on long prompts the naive engine just keeps up; at 0.45 it falls behind (69% of the rate kept, TTFT 65 s) while the cached engine does not.
- At the main rate of 3.5 per second both stages keep only about 15% of the planned rate. Requests are still served one at a time, so with many at once the first token waits. Batching is the next stage's job.

</details>

---

## Run it

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/                      # correctness
./run_shared.sh stage-01-kv-cache          # all loads, then results/RESULTS.md and charts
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
impl/       engine.py, kv_cache.py, layers.py, models/, sampling.py, config.py, loader.py
bench/      the benchmark harness
reference/  the test prompts and Hugging Face's answers to them
tests/
```
