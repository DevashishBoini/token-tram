# token-tram

**An LLM inference engine written from scratch in PyTorch and Triton: within 6% of vLLM and SGLang on throughput, and level with both on long-context decoding.**

- Decode step at 4,096 tokens: **96 ms → 2.6 ms** (vLLM 2.5, SGLang 2.6)
- Median first token: **1,794 ms → 24 ms** with continuous batching; 10.9 ms at typical load against 11.7 (vLLM) and 13.7 (SGLang)
- Fused Triton kernels and CUDA graphs: **1,597 → 6** kernel launches per step, decode step 13.5 → 3.4 ms
- **12 tagged stages**, 42 workloads, p50 and p99, one RTX 5070 Ti. The limits are documented too: at 64 requests a second the p99 first token is behind vLLM

An LLM inference engine written from scratch in PyTorch and Triton, built one stage at a time. Each stage adds one technique and is a git tag with only that stage's code and a README. Model: `Qwen/Qwen3-0.6B` in bfloat16, with no quantisation.

**Write-up with interactive charts: [devashish-boini.vercel.app/projects/token-tram](https://devashish-boini.vercel.app/projects/token-tram)**

## At a glance

![Throughput, stage by stage](docs/charts/01-throughput-by-stage.png)

![Offline throughput against vLLM and SGLang](docs/charts/04-offline-throughput.png)

| | |
|---|---|
| ![Decode step, stage by stage](docs/charts/02-decode-step-by-stage.png) | ![Time to first token, stage by stage](docs/charts/03-ttft-by-stage.png) |
| ![Time per token as traffic rises](docs/charts/05-time-per-token-vs-rate.png) | ![Decode step as the prompt grows](docs/charts/06-decode-step-by-prompt-length.png) |
| ![Tail: time per token, p99](docs/charts/07-time-per-token-p99.png) | ![Tail: time to first token, p99](docs/charts/08-first-token-p99.png) |

## Results

The finished engine (stage 11) against vLLM 0.35.0 and SGLang 1.0.0, over HTTP, on one RTX 5070 Ti, with CUDA graphs on for all three. All three run the weights and the KV cache in bfloat16, with no quantisation. 42 loads in all.

| | token-tram | vLLM | SGLang |
|---|---|---|---|
| Output tokens/s, common traffic | 9,668 | 9,625 | 7,834 |
| Output tokens/s, shared prefix | 9,291 | 9,442 | 8,354 |
| Output tokens/s, mixed lengths | 6,304 | 6,413 | 5,959 |
| Decode step at 4,096 tokens (ms, median) | 2.59 | 2.54 | 2.56 |
| First token, typical load (ms, median) | 10.9 | 11.7 | 13.7 |
| Time per token at 48 req/s (ms, median) | 4.3 | 3.9 | 6.0 |
| Time per token at 64 req/s (ms, median) | 7.3 | 5.3 | 11.5 |

token-tram is within 6% of the faster of vLLM and SGLang on offline throughput, and close to vLLM on median time per token up to 48 requests a second. At 64 requests a second it falls behind vLLM. This is one small model on one GPU, so it says nothing about larger models. The full comparison, the settings and the raw result files are in [stage 11](https://github.com/DevashishBoini/token-tram/tree/stage-11).

### Median and tail

Latencies above are medians (p50) of per-request values; offline throughput is a total over the run. The tail (p99, the value 1 request in 100 is slower than) is where token-tram is weakest:

| p99, ms | token-tram | vLLM | SGLang |
|---|---|---|---|
| First token, typical load | 37.6 | 35.6 | 42.5 |
| First token at 40 req/s | 161 | 38 | 110 |
| First token at 48 req/s | 255 | 37 | 85 |
| First token at 64 req/s | 494 | 42 | 280 |
| Time per token at 48 req/s | 7.7 | 5.0 | 8.1 |
| Time per token at 64 req/s | 11.8 | 7.3 | 18.8 |

Up to about 32 requests a second the tail is level with the other two. From 40 a second, token-tram's slowest requests wait much longer for a first token. The cause has not been profiled.

## Stages

Each stage is a git tag with only that stage's code and a README, measured against the stage before.

| Stage | What it adds | What it bought |
|---|---|---|
| 00 | [Naive engine](https://github.com/DevashishBoini/token-tram/tree/stage-00) | The baseline: 69 tokens/s, and a 96 ms decode step with a 4,096-token prompt |
| 01 | [KV cache](https://github.com/DevashishBoini/token-tram/tree/stage-01) | Decode step at 4,096 tokens: 96 → 13 ms |
| 02 | [Static batching](https://github.com/DevashishBoini/token-tram/tree/stage-02) | 67 → 1,322 tokens/s |
| 03 | [Continuous batching](https://github.com/DevashishBoini/token-tram/tree/stage-03) | Median first token under steady traffic: 1,794 → 24 ms |
| 04 | [Chunked prefill](https://github.com/DevashishBoini/token-tram/tree/stage-04) | Mostly no gain on this GPU. The README says why |
| 05 | [Paged KV cache](https://github.com/DevashishBoini/token-tram/tree/stage-05) | 2.9× the capacity on common traffic (9.05 → 26.20 requests/s) |
| 06 | [Prefix cache on a radix tree](https://github.com/DevashishBoini/token-tram/tree/stage-06) | 4.7× the capacity when requests share a prefix; first token 4.30 s → 27 ms at 12 requests/s |
| 07 | [Overlap](https://github.com/DevashishBoini/token-tram/tree/stage-07) | 2 to 4% more throughput, with the first token one step later |
| 08 | [Fused kernels](https://github.com/DevashishBoini/token-tram/tree/stage-08) | 49 to 108% more throughput; decode step with 8 requests 13.5 → 3.4 ms |
| 09 | [HTTP serving](https://github.com/DevashishBoini/token-tram/tree/stage-09) | The path all three engines are compared on |
| 10 | [CUDA graphs](https://github.com/DevashishBoini/token-tram/tree/stage-10) | Kernel launches per step 260 → 6; one-request step 4.1 → 2.6 ms |
| 11 | [Split-key attention](https://github.com/DevashishBoini/token-tram/tree/stage-11) | Step with a 4,096-token prompt 4.9 → 3.2 ms, level with vLLM and SGLang |

The gains compare each stage with the one before it, from the numbers in that stage's README.

## Run it

```bash
git checkout stage-11
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/
poetry run python -m impl.server --port 8000
```

## Send it a request

With the server running (`poetry run python -m impl.server --port 8000`), it speaks the OpenAI completions format:

```bash
curl localhost:8000/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}'
```

```json
{"object":"text_completion","model":"token-tram","choices":[{"index":0,"text":" Paris. The capital of France is also the capital of the Republic of France.","finish_reason":"length"}],"usage":{"prompt_tokens":5,"completion_tokens":16,"total_tokens":21}}
```

Add `"stream": true` to receive the tokens as they are produced, as server-sent events (`data: {...}` lines):

```bash
curl -N localhost:8000/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt": "Write one sentence about trams.", "max_tokens": 24, "temperature": 0, "stream": true}'
```

`prompt` can be text or a list of token ids. Other fields: `temperature`, `top_p`, `top_k`, `seed`, `ignore_eos`, `return_token_ids`. `GET /v1/models` and `GET /health` also work.

Each stage's README says what changed and how to run it. The kernels are written in Triton, which needs a C compiler the first time they run.

## License

MIT
