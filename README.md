# token-tram

An LLM inference engine built one stage at a time. Each stage adds one technique and is measured
against the one before. Model: `Qwen/Qwen3-0.6B`.

## Stage 01: KV cache

**What it adds.** The keys and values of every earlier token are kept, so after the prompt each step runs the model on one new token.

**What it replaces.** Stage 00 reran the whole sequence for every token, so each token cost more than the last.

**Decisions.**

- One contiguous buffer per request, reserved for prompt plus maximum output when the request starts. Nothing is reallocated while decoding.
- Only the key-value heads are stored: about 112 KiB per token for Qwen3-0.6B in bfloat16.
- The first input is masked causally; every later input is a single token, which may see everything, so it needs no mask.

**Limits.** A request that stops early has reserved memory it never used. A request still waits for every request ahead of it.

**Expected against stage 00.** Time between tokens stays flat as output grows; end-to-end latency and throughput improve, most on long outputs.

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
./run_ladder.sh stage-01-kv-cache          # this stage's loads, then results/RESULTS.md and charts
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

## Results: stage 01 against stage 00

Same loads, seeds and machine for both, alternating between the two stages load by load with a 45 s pause: an RTX 3050 Laptop GPU (4 GB) under WSL2, with 4 CPUs, 4.8 GiB RAM, PyTorch 2.14.1 (CUDA 13.0) and Qwen3-0.6B in bfloat16. Measured on 5 December 2026.

Full tables, charts and raw result files are in [docs/results](docs/results/RESULTS.md). The result files name the commits they were measured at (`b8f7c87`, `928a39a`); the published commits differ from those only in the report code and documentation.

**One request, by prompt length (p50 of 5 runs, 64 output tokens)**

| Prompt tokens | First token, 00 → 01 | Each later token, 00 → 01 | Change per token | Whole request, 00 → 01 |
|---|---|---|---|---|
| 128 | 34 → 36 ms | 35 → 36 ms | same | 2.4 → 2.3 s |
| 512 | 67 → 73 ms | 80 → 37 ms | 2.2× better | 5.6 → 2.5 s |
| 1,024 | 132 → 142 ms | 146 → 37 ms | 3.9× better | 9.3 → 3.7 s |
| 2,048 | 274 → 276 ms | 291 → 38 ms | 7.7× better | 18.6 → 2.9 s |
| 4,096 | 631 → 599 ms | 657 → 39 ms | 17× better | 42.0 → 3.1 s |

**All requests at once**

| Load | Measure | Stage 00 | Stage 01 | Change |
|---|---|---|---|---|
| `ladder-throughput` | Output tok/s | 16.8 | 23.8 | 1.4× |
| | TTFT p50 | 210.6 s | 162.8 s | 23% better |
| | E2E p50 | 216.6 s | 166.4 s | 23% better |
| `long-throughput` | Output tok/s | 6.5 | 23.4 | 3.6× |
| | TTFT p50 | 68.2 s | 18.7 s | 3.6× better |
| | E2E p50 | 87.7 s | 24.6 s | 3.6× better |

**Serving (p50 / p90 / p99)**

| Load | Stage | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|---|
| `ladder-serve-light` (0.1/s) | 00 | 99% | 1.0 / 9.7 / 13.8 s | 56 / 67 / 74 ms | 52 / 66 / 166 ms | 9.9 / 15.2 / 22.4 s |
| | 01 | 99% | 0.3 / 5.1 / 7.7 s | 40 / 56 / 77 ms | 37 / 40 / 174 ms | 6.7 / 10.2 / 12.8 s |
| `long-serve-low` (0.03/s) | 00 | 98% | 0.4 / 8.6 / - s | 149 / 154 / - ms | 150 / 156 / 159 ms | 19.4 / 28.0 / - s |
| | 01 | 99% | 0.4 / 0.4 / - s | 39 / 47 / - ms | 37 / 40 / 121 ms | 5.3 / 6.4 / - s |
| `long-serve` (0.07/s) | 00 | 85%, saturated | 61.3 / 97.4 / - s | 156 / 157 / - ms | 156 / 160 / 162 ms | 81.2 / 117.3 / - s |
| | 01 | 99% | 0.4 / 0.7 / - s | 38 / 43 / - ms | 37 / 40 / 167 ms | 5.3 / 6.4 / - s |

**Fixed batch and cold start (p50)**

| | Stage 00 | Stage 01 |
|---|---|---|
| `latency` decode step (batch of 8) | 39 ms | 37 ms |
| `latency` whole batch | 21.7 s | 20.5 s |
| Cold start to ready | 21.4 s | 20.7 s |
| First request TTFT | 3.0 s | 3.3 s |

### Roofline

Measured ceilings: about 15,300 GFLOP/s (bfloat16 matmul) and 182 GB/s. Arithmetic intensity (AI) is FLOPs per byte read; the ridge point is 84, below which a step is limited by memory and above which by compute.

| Length | AI, 00 → 01 | Limit, 00 → 01 | Floor, 00 → 01 | Step (mean), 00 → 01 | Of ceiling, 00 → 01 | GPU busy, 00 → 01 |
|---|---|---|---|---|---|---|
| 128 | 106 → 1.0 | compute → memory | 8 → 7 ms | 37 → 36 ms | 22 → 18% | 27 → 11 ms |
| 512 | 414 → 1.0 | compute → memory | 32 → 7 ms | 79 → 44 ms | 41 → 16% | 75 → 10 ms |
| 1,024 | 869 → 1.1 | compute → memory | 68 → 7 ms | 143 → 43 ms | 47 → 17% | 140 → 10 ms |
| 2,048 | 1,931 → 1.2 | compute → memory | 150 → 8 ms | 278 → 44 ms | 54 → 18% | 278 → 11 ms |
| 4,096 | 4,660 → 1.3 | compute → memory | 363 → 9 ms | 630 → 44 ms | 58 → 21% | 637 → 12 ms |

![roofline](docs/results/roofline-c3f71be127df.png)

![decode step by length](docs/results/decode-step-by-length.png)

**Reading them**

- The cache cuts the work of a decode step to about 1.2 to 2.1 GFLOP, so the step moves from compute-bound to memory-bound: it now mostly reads the weights.
- The typical step stays near 37 ms at every length, so the gain is large on long prompts and absent at 128 tokens.
- The GPU is busy for only 10 to 12 ms of each step, so most of the step is spent outside GPU execution. This has not been profiled further.
- Some steps take about 170 ms instead of 37 ms. At 1,024 tokens the mean step is 54 ms and p90 171 ms, which is why that whole request takes longer than the 2,048 one. The cause has not been investigated.
- The first token (prefill) is not helped by the cache: the two stages are within 10% of each other.
- At 0.07 requests per second the naive engine falls behind (it manages 0.051) and its TTFT is mostly queueing; the cached engine keeps up.
- Requests are still served one at a time, so with many at once the first token waits. Batching is the next stage's job.

**Limits of these numbers:** `long-*` and `ladder-throughput` ran once; the long loads have only 8 or 20 requests, so no p99 for TTFT, TPOT or E2E. The GPU was read once at the start and once at the end of each run: stage 00 runs ended at 73 to 86 °C, 1.67 to 1.91 GHz and 49 to 66 W; stage 01 runs at 55 to 69 °C, 1.28 to 1.91 GHz and 15 to 36 W (driver limit 80 W). Some thermal slowdown in stage 00's long runs cannot be ruled out.

## Layout

```
impl/       engine.py, kv_cache.py, layers.py, models/, sampling.py, config.py, loader.py
bench/      the benchmark harness
reference/  the test prompts and Hugging Face's answers to them
tests/
```
