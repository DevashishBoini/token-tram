# token-tram · Stage 11: split-key attention

[Overview](https://github.com/DevashishBoini/token-tram) · [Write-up and charts](https://devashish-boini.vercel.app/projects/token-tram) · [← Stage 10](https://github.com/DevashishBoini/token-tram/tree/stage-10)

An LLM inference engine built one stage at a time, each stage adding one technique. Model: `Qwen/Qwen3-0.6B`.

This is the finished engine. Attention on a decode step with only a few requests now splits each request's keys across several GPU programs, which keeps the step flat as the context grows. Below is how it compares with vLLM and SGLang.

Live write-up: [devashish-boini.vercel.app/projects/token-tram](https://devashish-boini.vercel.app/projects/token-tram)

## Contents

| Section | What is in it |
|---|---|
| [What changed and why](#what-changed-and-why) | Split-key attention |
| [Final results](#final-results) | token-tram against vLLM and SGLang |
| [Run it](#run-it) | Setup, server, tests, benchmarks |
| [Loads and metrics](#loads-and-metrics) | What is sent and what is measured |

---

## What changed and why

| What changed | Why |
|---|---|
| `impl/kernels.py`: the attention kernel can split a request's keys across up to 8 programs, and a second kernel merges the partial results | With one long request, attention ran as one program per KV head over the whole context, so most of the GPU sat idle and the step grew with the context |
| Splitting is used only when a step has few requests: 8 parts for up to 2 requests, 4 for up to 4, otherwise 1 | With many requests the GPU is already busy, and splitting only adds work |
| `tests/test_kv_cache.py`: the split kernel against the plain form, for several request counts and context lengths | The merge must give the same answer however the keys are split |
| `run_serving.sh`: vLLM keeps its Triton attention with graphs on, and all three engines use one 2,048-token prefill budget | So the comparison does not favour either engine by a default |

**Not changed:** anything else of stage 10.

---

## Final results

**token-tram, vLLM and SGLang, all over HTTP, on the same GPU, with CUDA graphs on for all three.** Best value for each engine, 42 loads in all.

| Output tokens/s, all sent at once | token-tram | vLLM | SGLang |
|---|---|---|---|
| Common traffic (256 in, 128 out, each ±50%) | 9,668 | 9,625 | 7,834 |
| Mixed lengths (512 in, 256 out, each ±50%) | 6,304 | 6,413 | 5,959 |
| Long outputs (1,024 in, 128 out) | 3,183 | 3,267 | 3,175 |
| Long prompts (3,072 in, 128 out) | 1,036 | 1,079 | 1,021 |
| Widely varying lengths (102 to 1,945 in) | 3,065 | 3,232 | 2,658 |
| Shared 1,024-token prefix | 9,291 | 9,442 | 8,354 |

token-tram is within 6% of the faster of vLLM and SGLang on all six loads.

| One request, decode step (ms) | token-tram | vLLM | SGLang |
|---|---|---|---|
| 128 | 1.98 | 1.98 | 2.00 |
| 512 | 2.08 | 2.06 | 2.07 |
| 1,024 | 2.15 | 2.12 | 2.12 |
| 2,048 | 2.31 | 2.27 | 2.26 |
| 4,096 | 2.59 | 2.54 | 2.56 |

First token on the common traffic at 3.5 requests a second: token-tram 10.9 ms, vLLM 11.7 ms, SGLang 13.7 ms.

| Requests a second | Time per token, common traffic (ms): token-tram / vLLM / SGLang | Time per token, shared prefix (ms): token-tram / vLLM / SGLang |
|---|---|---|
| 4 | 2.4 / 2.4 / 2.5 | 2.6 / 2.6 / 2.6 |
| 8 | 2.6 / 2.6 / 2.7 | 2.8 / 2.7 / 2.8 |
| 16 | 2.8 / 2.8 / 3.1 | 3.3 / 3.0 / 3.2 |
| 32 | 3.3 / 3.2 / 3.9 | 3.8 / 3.8 / 4.3 |
| 40 | 3.6 / 3.5 / 4.7 | 4.6 / 4.0 / 6.4 |
| 48 | 4.3 / 3.9 / 6.0 | 5.4 / 4.6 / 10.0 |
| 64 | 7.3 / 5.3 / 11.5 | 9.0 / 6.6 / 23.0 |

- **Up to 48 requests a second** token-tram stays close to vLLM, and SGLang falls behind from 32.
- **At 64 requests a second** token-tram is behind vLLM (7.3 against 5.3 ms per token on common traffic, 9.0 against 6.6 with a shared prefix). A step profile of the common load shows decode steps waiting on the GPU, while steps that carry prompt chunks spend about 5 of their 7 to 9 ms launching kernels, which CUDA graphs do not cover yet. SGLang is slowest at this rate; the cause has not been profiled, and none of the SGLang settings tried (scheduling policy, decode steps per round, prefill size) closed the gap.
- **This is one small model on one GPU with synthetic prompts.** It does not show larger models, several GPUs or real chat traffic, and token-tram is not claimed to be faster than vLLM in general.

| Setup | Details |
|---|---|
| GPU | RTX 5070 Ti (16 GB) |
| System | WSL2, 16 CPUs, 15 GiB RAM; servers and load generator on the same machine |
| Software | token-tram on PyTorch 2.15.0; vLLM 0.35.0 on PyTorch 2.14.0 (Triton attention); SGLang 1.0.0 on PyTorch 2.14.1 |
| Settings for all three | 8 GiB KV cache, page size 16, at most 256 running requests, a 2,048-token prefill budget, chunked prefill, prefix cache on, CUDA graphs on |
| Method | A new server for each load, the three engines taking turns. The GPU also drives the Windows desktop |

The raw result files for every load are in [docs/results/final](docs/results/final). The files name the commit they were measured at, which is this stage's code.

---

## Run it

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/                              # correctness, the server included
poetry run python -m impl.server --port 8000          # the server
```

```bash
./run_serving.sh token-tram tram                                                  # every load over HTTP
VLLM_PYTHON=/path/to/vllm-env/bin/python ./run_serving.sh vllm-graphs vllm-graphs
SGLANG_PYTHON=/path/to/sglang-env/bin/python ./run_serving.sh sglang-graphs sglang-graphs
```

The server takes `prompt` as text or token ids, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stream`, `ignore_eos` and `return_token_ids`. The kernels are written in Triton, which needs a C compiler the first time they run (`conda install gcc_linux-64` and set `CC=x86_64-conda-linux-gnu-gcc` if there is none).

---

## Loads and metrics

<details>
<summary>Loads</summary>

Prompts are seeded random token ids, decoding is greedy, and every request generates a fixed number of tokens (end-of-sequence is ignored). `run_shared.sh` calls the engine directly; `run_serving.sh` sends the same loads over HTTP, starting a new server for each.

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
| `sweep-serve-4` to `sweep-serve-64` | Poisson, 4 to 64 per second | 200 to 1,000 | 256 / 128, each ±50% | 1 | Where does an engine stop keeping up? |
| `sweep-prefix-serve-4` to `-64` | Poisson, 4 to 64 per second | 200 to 1,000 | the shared-prefix traffic | 1 | The same, with a shared prefix |
| `squeeze-serve` | Poisson, 0.5 per second, 0.5 GiB of cache | 100 | 512 / 256, each ±50% | 1 | Does it hold up with very little cache? |
| `prefix-throughput` | All at once | 200 | 1,024 shared + 64 to 192 / 64 to 192 | 1 | Capacity when every prompt starts the same way |
| `prefix-serve`, `prefix-serve-over` | Poisson, 4 and 12 per second | 300 | the same | 1 | The same, at a rate, with the prefix already cached |
| `prefix-cold-serve` | Poisson, 4 per second, empty cache | 300 | the same | 1 | The same, when the first requests have to fill the cache |
| `prefix3k-serve` | Poisson, 2 per second | 200 | 3,072 shared + 64 to 192 / 64 to 192 | 1 | A long shared system prompt |

Throughput and serving loads send 4 untimed warmup requests before each measured run.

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
