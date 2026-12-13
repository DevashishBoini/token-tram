# token-tram · Stage 09: HTTP serving

[Overview](https://github.com/DevashishBoini/token-tram) · [Write-up and charts](https://devashish-boini.vercel.app/projects/token-tram) · [← Stage 08](https://github.com/DevashishBoini/token-tram/tree/stage-08) · [Stage 10 →](https://github.com/DevashishBoini/token-tram/tree/stage-10)

An LLM inference engine built one stage at a time, each stage adding one technique and measured against the one before. Model: `Qwen/Qwen3-0.6B`.

This stage puts a server in front of the engine, and measures it against vLLM and SGLang over the same protocol.

## Contents

| Section | What is in it |
|---|---|
| [What changed and why](#what-changed-and-why) | The server |
| [token-tram against vLLM and SGLang](#token-tram-against-vllm-and-sglang) | The comparison, and what it can and cannot say |
| [Full results](#full-results) | All tables |
| [Run it](#run-it) | Setup, server, tests, benchmarks |
| [Loads and metrics](#loads-and-metrics) | What is sent and what is measured |
| [Layout](#layout) | Folders in the repo |

---

## What changed and why

| What changed | Why |
|---|---|
| `impl/server.py`: OpenAI-style `/v1/completions`, streaming or not | So the engine can be used, and compared as it would be used |
| The engine runs in its own process (`impl/worker.py`), connected by a pipe | Parsing requests and writing replies must not hold the interpreter while a step is being launched |
| Text is decoded piece by piece (`impl/tokenizer.py`) | Decoding all tokens again for every new one grows with the square of the output |
| A client that goes away has its request aborted | Its pages and its place in the batch are needed by others |
| `bench/http.py` and `run_serving.sh` | One load generator for all three servers |

**Not changed:** the engine of stage 08, except that a finished request reports how much of its prompt was cached.

---

## token-tram against vLLM and SGLang

**All three over HTTP, on the same GPU, with CUDA graphs and torch.compile off.**

| Output tokens/s, all sent at once | token-tram | vLLM | SGLang | token-tram, called directly |
|---|---|---|---|---|
| Common traffic (256 in, 128 out, each ±50%) | 7,372 | 5,236 | 5,181 | 8,536 |
| Mixed lengths (512 in, 256 out, each ±50%) | 5,547 | 4,834 | 4,447 | 6,136 |
| Long prompts (1,024 in, 128 out) | 2,717 | 2,533 | 2,419 | 3,125 |
| Very long prompts (3,072 in, 128 out) | 857 | 915 | 848 | 954 |
| Widely varying prompts (102 to 1,945 in) | 2,583 | 2,368 | 1,487 | 2,539 |
| Shared 1,024-token prefix | 8,128 | 6,796 | 6,942 | 8,047 |

| Load | First token p50: token-tram / vLLM / SGLang | Time per token p50: token-tram / vLLM / SGLang |
|---|---|---|
| `shared-serve-main` | 14.6 / 32 / 31 ms | 4.3 / 10.6 / 10.7 ms |
| `mixed-serve` | 20 / 38 / 38 ms | 4.6 / 10.8 / 11.1 ms |
| `long-serve` | 24 / 39 / 40 ms | 4.4 / 10.3 / 10.0 ms |
| `longctx-serve` | 96 / 109 / 100 ms | 5.3 / 10.9 / 12.2 ms |
| `skew-serve` | 30 / 50 / 53 ms | 4.6 / 10.6 / 11.7 ms |
| `prefix-serve` | 14.8 / 32 / 31 ms | 4.5 / 10.5 / 10.7 ms |
| `squeeze-serve` | 17.5 / 31 / 36 ms | 4.3 / 9.2 / 10.0 ms |

- **Time per token at a rate** was 4.3 to 5.6 ms for token-tram, 9.2 to 11.1 ms for vLLM and 10.0 to 13.8 ms for SGLang, over the 16 serving loads.
- **Throughput:** token-tram was ahead on five of the six loads, by 7 to 41% over vLLM. On very long prompts vLLM was ahead by 6%.
- **The slowest first tokens are not always ahead:** token-tram's p99 time to first token was higher than the best of the other two on 5 of the 16 serving loads (`long-serve`, `long-serve-over`, `longctx-serve-over`, `shared-serve-light`, `squeeze-serve`), for example 117 ms against 58 ms on `squeeze-serve`.
- **What HTTP costs token-tram:** 10 to 14% of its throughput on four loads, compared with calling the engine directly, and nothing on the shared-prefix and widely varying loads.
- **SGLang on widely varying prompts** measured far below its other results here (1,487 tokens/s). Later runs with CUDA graphs on gave 2,200 to 2,650, so do not read much into that one number.

### What was matched, and what was not

| Matched | Not matched |
|---|---|
| GPU, model, bfloat16 | Kernels: token-tram's are written for this model family; vLLM and SGLang use their Triton attention and their own other operations |
| KV cache memory (8 GiB, 74,898 tokens), page size 16 | Scheduling: token-tram and vLLM put prefill and decode in one step, SGLang does not |
| 256 requests at once, 512 prompt tokens per step | Features: vLLM and SGLang support far more models and request options |
| Prefix cache on, overlap or async scheduling on | |
| The same requests, client and measurements | |

**This is not how vLLM and SGLang are deployed.** With CUDA graphs on, both would be faster; that was not measured.

The three were also asked for 32 greedy tokens on 8 prompts: token-tram's reply was the same as vLLM's on 7 and as SGLang's on 5, and vLLM's and SGLang's were the same on 5. In bfloat16, different kernels break near-ties differently, and the counts move by one or two between runs.

---

## Full results

| Setup | Details |
|---|---|
| GPU | RTX 5070 Ti (16 GB) |
| System | WSL2, 16 CPUs, 15 GiB RAM; servers and load generator on the same machine |
| Software | token-tram on PyTorch 2.15.0; vLLM 0.35.0 on PyTorch 2.14.0; SGLang 1.0.0 on PyTorch 2.14.1 |
| Model | Qwen3-0.6B, bfloat16 |
| Method | A new server for each load, the three taking turns. Throughput loads are the median of 3 runs, serving loads one run. The GPU also drives the Windows desktop, which keeps it about 10% busy |

Full tables, charts and raw result files are in [docs/results](docs/results/RESULTS.md): `0-token-tram-direct` is stage 08, called directly; the other three are over HTTP. The change column there is against the row above. The result files name the commits they were measured at; the published stage holds the same code, with the results and documentation added.

Click a section below to expand it.

<details>
<summary>All requests at once</summary>

| Load | Measure | token-tram | vLLM | SGLang |
|---|---|---|---|---|
| `shared-throughput` | Requests/s, median (lowest to highest) | 57.7 (56.6 to 58.5) | 40.9 (38.9 to 41.0) | 40.5 (40.4 to 41.0) |
|  | Output tok/s | 7,372 | 5,236 | 5,181 |
|  | TTFT p50 | 376 ms | 501 ms | 473 ms |
|  | E2E p50 | 1.69 s | 2.09 s | 2.41 s |
| `mixed-throughput` | Requests/s, median (lowest to highest) | 21.6 (21.5 to 21.6) | 18.8 (18.7 to 18.9) | 17.3 (16.7 to 17.7) |
|  | Output tok/s | 5,547 | 4,834 | 4,447 |
|  | TTFT p50 | 1577 ms | 1645 ms | 3043 ms |
|  | E2E p50 | 6.53 s | 6.74 s | 7.17 s |
| `long-throughput` | Requests/s, median (lowest to highest) | 21.2 (21.2 to 21.2) | 19.8 (19.6 to 20.0) | 18.9 (18.3 to 18.9) |
|  | Output tok/s | 2,717 | 2,533 | 2,419 |
|  | TTFT p50 | 1502 ms | 1508 ms | 1143 ms |
|  | E2E p50 | 3.87 s | 3.77 s | 3.21 s |
| `longctx-throughput` | Requests/s, median (lowest to highest) | 6.7 (6.7 to 6.7) | 7.1 (7.1 to 7.2) | 6.6 (6.6 to 6.6) |
|  | Output tok/s | 857 | 915 | 848 |
|  | TTFT p50 | 3937 ms | 3597 ms | 4186 ms |
|  | E2E p50 | 6.85 s | 6.14 s | 6.89 s |
| `skew-throughput` | Requests/s, median (lowest to highest) | 21.1 (21.0 to 21.1) | 19.3 (19.3 to 19.5) | 12.1 (12.1 to 12.2) |
|  | Output tok/s | 2,583 | 2,368 | 1,487 |
|  | TTFT p50 | 3723 ms | 3669 ms | 6321 ms |
|  | E2E p50 | 5.96 s | 5.81 s | 10.29 s |
| `prefix-throughput` | Requests/s, median (lowest to highest) | 63.2 (63.0 to 63.6) | 52.8 (52.7 to 53.0) | 54.0 (52.5 to 54.7) |
|  | Output tok/s | 8,128 | 6,796 | 6,942 |
|  | TTFT p50 | 448 ms | 564 ms | 467 ms |
|  | E2E p50 | 2.49 s | 2.64 s | 2.93 s |

</details>

<details>
<summary>Serving (p50 / p90 / p99)</summary>

| Load | Engine | Rate kept | TTFT | TPOT | ITL | E2E |
|---|---|---|---|---|---|---|
| `long-serve` | token-tram | 100% | 24 / 181 / 248 ms | 4.4 / 4.7 / 5.0 ms | 4.2 / 5.5 / 8.8 ms | 0.60 / 0.75 / 0.84 s |
|  | vLLM | 100% | 39 / 166 / 228 ms | 10.3 / 11.1 / 11.5 ms | 10.0 / 12.4 / 16.9 ms | 1.36 / 1.50 / 1.61 s |
|  | SGLang | 100% | 40 / 54 / 165 ms | 10.0 / 11.1 / 11.5 ms | 9.7 / 12.1 / 16.6 ms | 1.31 / 1.45 / 1.56 s |
| `long-serve-over` | token-tram | 100% | 23 / 34 / 151 ms | 4.4 / 4.7 / 5.0 ms | 4.1 / 5.6 / 9.3 ms | 0.58 / 0.63 / 0.71 s |
|  | vLLM | 100% | 38 / 57 / 156 ms | 10.4 / 11.0 / 11.8 ms | 10.2 / 12.5 / 16.4 ms | 1.37 / 1.46 / 1.56 s |
|  | SGLang | 100% | 42 / 53 / 60 ms | 10.7 / 12.1 / 15.7 ms | 10.4 / 13.7 / 22 ms | 1.39 / 1.59 / 2.05 s |
| `longctx-serve` | token-tram | 99% | 96 / 107 / 165 ms | 5.3 / 6.0 / 6.5 ms | 4.8 / 6.3 / 15.6 ms | 0.77 / 0.84 / 0.93 s |
|  | vLLM | 98% | 109 / 116 / 186 ms | 10.9 / 11.4 / 11.9 ms | 10.4 / 13.1 / 17.1 ms | 1.49 / 1.56 / 1.62 s |
|  | SGLang | 98% | 100 / 126 / 201 ms | 12.2 / 14.2 / 15.1 ms | 10.8 / 13.8 / 82 ms | 1.65 / 1.91 / 2.03 s |
| `longctx-serve-over` | token-tram | 99% | 99 / 108 / 181 ms | 5.6 / 6.5 / 7.3 ms | 5.0 / 7.1 / 16.5 ms | 0.81 / 0.93 / 1.03 s |
|  | vLLM | 97% | 110 / 122 / 191 ms | 11.1 / 11.6 / 11.9 ms | 10.5 / 13.8 / 17.5 ms | 1.52 / 1.59 / 1.64 s |
|  | SGLang | 97% | 91 / 98 / 155 ms | 11.5 / 12.9 / 13.8 ms | 9.7 / 11.2 / 81 ms | 1.56 / 1.73 / 1.85 s |
| `mixed-serve` | token-tram | 99% | 20 / 27 / 33 ms | 4.6 / 4.9 / 5.1 ms | 4.4 / 6.1 / 9.4 ms | 1.19 / 1.64 / 1.82 s |
|  | vLLM | 96% | 38 / 49 / 62 ms | 10.8 / 11.2 / 11.5 ms | 10.4 / 12.8 / 16.9 ms | 2.79 / 3.85 / 4.15 s |
|  | SGLang | 96% | 38 / 51 / 67 ms | 11.1 / 12.1 / 13.6 ms | 10.3 / 13.7 / 31 ms | 2.89 / 3.99 / 4.36 s |
| `mixed-serve-over` | token-tram | 98% | 19.8 / 25 / 29 ms | 4.6 / 4.9 / 5.0 ms | 4.4 / 6.0 / 8.9 ms | 1.20 / 1.62 / 1.83 s |
|  | vLLM | 95% | 38 / 47 / 54 ms | 10.7 / 10.8 / 11.0 ms | 10.3 / 12.5 / 17.8 ms | 2.76 / 3.78 / 4.08 s |
|  | SGLang | 95% | 38 / 49 / 62 ms | 10.8 / 11.8 / 12.3 ms | 10.0 / 12.6 / 32 ms | 2.81 / 3.79 / 4.38 s |
| `prefix-cold-serve` | token-tram | 99% | 15.1 / 19.4 / 25 ms | 4.4 / 4.7 / 5.0 ms | 4.1 / 5.7 / 8.9 ms | 0.56 / 0.80 / 0.88 s |
|  | vLLM | 98% | 34 / 41 / 50 ms | 11.0 / 11.8 / 12.3 ms | 10.7 / 13.3 / 18.2 ms | 1.42 / 2.01 / 2.22 s |
|  | SGLang | 98% | 32 / 39 / 44 ms | 10.7 / 11.4 / 12.5 ms | 10.0 / 12.6 / 24 ms | 1.36 / 1.97 / 2.16 s |
| `prefix-serve` | token-tram | 99% | 14.8 / 18.9 / 24 ms | 4.5 / 4.8 / 4.9 ms | 4.2 / 5.7 / 8.8 ms | 0.58 / 0.82 / 0.89 s |
|  | vLLM | 98% | 32 / 39 / 45 ms | 10.5 / 11.1 / 11.4 ms | 10.2 / 12.5 / 16.1 ms | 1.34 / 1.92 / 2.08 s |
|  | SGLang | 98% | 31 / 37 / 45 ms | 10.7 / 11.3 / 11.9 ms | 10.0 / 12.6 / 22 ms | 1.36 / 1.96 / 2.14 s |
| `prefix-serve-over` | token-tram | 97% | 15.5 / 19.9 / 26 ms | 4.6 / 4.9 / 5.0 ms | 4.4 / 5.9 / 8.8 ms | 0.58 / 0.85 / 0.93 s |
|  | vLLM | 93% | 34 / 41 / 46 ms | 11.1 / 11.6 / 11.9 ms | 10.9 / 13.3 / 18.0 ms | 1.41 / 2.03 / 2.18 s |
|  | SGLang | 93% | 35 / 43 / 48 ms | 13.2 / 14.6 / 15.0 ms | 11.5 / 22 / 33 ms | 1.65 / 2.43 / 2.72 s |
| `prefix3k-serve` | token-tram | 99% | 17.7 / 22 / 27 ms | 5.0 / 5.2 / 5.2 ms | 4.9 / 5.6 / 9.7 ms | 0.66 / 0.92 / 0.99 s |
|  | vLLM | 99% | 33 / 41 / 47 ms | 10.8 / 11.5 / 11.8 ms | 10.6 / 12.9 / 17.4 ms | 1.39 / 2.00 / 2.18 s |
|  | SGLang | 99% | 31 / 38 / 44 ms | 10.6 / 11.3 / 11.9 ms | 10.1 / 12.3 / 21 ms | 1.36 / 1.97 / 2.13 s |
| `shared-serve-light` | token-tram | 100% | 12.6 / 18.4 / 107 ms | 4.4 / 4.7 / 5.1 ms | 4.1 / 5.7 / 8.4 ms | 0.58 / 0.81 / 0.89 s |
|  | vLLM | 100% | 27 / 37 / 188 ms | 10.3 / 11.2 / 11.5 ms | 10.0 / 12.4 / 16.8 ms | 1.34 / 1.91 / 2.11 s |
|  | SGLang | 100% | 30 / 35 / 45 ms | 10.1 / 11.0 / 12.6 ms | 9.8 / 12.2 / 17.8 ms | 1.38 / 1.87 / 2.09 s |
| `shared-serve-main` | token-tram | 99% | 14.6 / 19.6 / 31 ms | 4.3 / 4.6 / 4.8 ms | 4.0 / 5.8 / 9.0 ms | 0.58 / 0.78 / 0.86 s |
|  | vLLM | 97% | 32 / 40 / 50 ms | 10.6 / 11.3 / 12.0 ms | 10.2 / 12.7 / 17.5 ms | 1.40 / 1.92 / 2.11 s |
|  | SGLang | 97% | 31 / 37 / 59 ms | 10.7 / 12.1 / 13.8 ms | 10.2 / 13.2 / 23 ms | 1.43 / 1.98 / 2.23 s |
| `shared-serve-stress` | token-tram | 99% | 15.3 / 19.4 / 26 ms | 4.6 / 4.9 / 5.4 ms | 4.4 / 6.1 / 9.2 ms | 0.60 / 0.83 / 0.93 s |
|  | vLLM | 97% | 33 / 40 / 53 ms | 10.9 / 11.6 / 12.1 ms | 10.6 / 13.3 / 18.4 ms | 1.40 / 1.97 / 2.19 s |
|  | SGLang | 97% | 34 / 42 / 54 ms | 12.3 / 13.3 / 14.1 ms | 11.2 / 16.2 / 31 ms | 1.55 / 2.20 / 2.53 s |
| `skew-serve` | token-tram | 98% | 30 / 48 / 58 ms | 4.6 / 5.0 / 5.2 ms | 4.3 / 6.1 / 11.6 ms | 0.60 / 1.01 / 1.16 s |
|  | vLLM | 97% | 50 / 65 / 74 ms | 10.6 / 11.2 / 11.8 ms | 10.2 / 12.6 / 17.2 ms | 1.36 / 2.28 / 2.58 s |
|  | SGLang | 97% | 53 / 71 / 84 ms | 11.7 / 13.0 / 15.5 ms | 10.4 / 13.5 / 50 ms | 1.51 / 2.49 / 2.96 s |
| `skew-serve-over` | token-tram | 97% | 33 / 53 / 66 ms | 4.8 / 5.3 / 5.9 ms | 4.4 / 6.5 / 12.1 ms | 0.62 / 1.07 / 1.24 s |
|  | vLLM | 93% | 51 / 70 / 97 ms | 11.1 / 11.9 / 12.3 ms | 10.8 / 13.4 / 17.3 ms | 1.39 / 2.42 / 2.71 s |
|  | SGLang | 93% | 57 / 81 / 115 ms | 13.8 / 17.4 / 19.5 ms | 11.7 / 17.0 / 67 ms | 1.75 / 3.10 / 3.79 s |
| `squeeze-serve` | token-tram | 100% | 17.5 / 23 / 117 ms | 4.3 / 4.6 / 4.7 ms | 4.0 / 5.6 / 9.2 ms | 1.13 / 1.51 / 1.66 s |
|  | vLLM | 99% | 31 / 41 / 64 ms | 9.2 / 10.4 / 11.1 ms | 8.9 / 11.1 / 15.0 ms | 2.43 / 3.20 / 3.58 s |
|  | SGLang | 99% | 36 / 46 / 58 ms | 10.0 / 10.8 / 11.4 ms | 9.7 / 12.0 / 16.8 ms | 2.59 / 3.55 / 3.87 s |

</details>

<details>
<summary>One request at a time, by prompt length</summary>

A batch of 8 for the decode step is in `latency`; here one request runs alone.

| Prompt tokens | First token: token-tram / vLLM / SGLang | Later token: token-tram / vLLM / SGLang |
|---|---|---|
| 128 | 9.5 / 22 / 26 ms | 3.9 / 8.9 / 9.6 ms |
| 512 | 9.2 / 21 / 27 ms | 3.7 / 8.8 / 9.5 ms |
| 1,024 | 17.8 / 34 / 38 ms | 3.9 / 9.0 / 9.6 ms |
| 2,048 | 39 / 48 / 62 ms | 3.6 / 9.1 / 9.6 ms |
| 4,096 | 98 / 102 / 125 ms | 4.6 / 9.3 / 9.5 ms |

</details>

---

## Run it

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/                              # correctness, the server included
poetry run python -m impl.server --port 8000          # the server
```

```bash
curl http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}'
```

```bash
./run_serving.sh token-tram tram                                                  # every load over HTTP
VLLM_PYTHON=/path/to/vllm-env/bin/python ./run_serving.sh vllm vllm               # vLLM 0.35.0 in its own environment
SGLANG_PYTHON=/path/to/sglang-env/bin/python ./run_serving.sh sglang sglang       # SGLang 1.0.0 in its own environment
./run_shared.sh stage-09-direct                                                   # the engine called directly
```

The server takes `prompt` as text or token ids, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stream`, `ignore_eos` and `return_token_ids`. It refuses `n` other than 1, `logprobs`, `stop`, `echo` and `suffix`, and has no chat endpoint.

The kernels are written in Triton, which needs a C compiler the first time they run. Without a system one, `conda install gcc_linux-64` and set `CC=x86_64-conda-linux-gnu-gcc`. On a machine without a GPU the engine uses the plain PyTorch path.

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
impl/       server.py, worker.py, tokenizer.py, engine.py, kernels.py, kv_cache.py, radix_cache.py, layers.py, models/, sampling.py, config.py, loader.py
bench/      the benchmark harness
reference/  the test prompts and Hugging Face's answers to them
tests/
```
