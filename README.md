# token-tram
An LLM inference engine built to serve requests with high throughput, low cost per token, and latency that stays within an SLA under concurrent load.

The engine is built stage by stage. Each stage adds one technique and is measured against the previous one, so every change has a number attached:

- **Throughput:** more tokens per second per GPU, and more requests served concurrently.
- **Cost:** less GPU memory and compute per generated token.
- **Latency SLA:** time to first token and inter-token latency stay within target as load rises (p50, p95 and p99 are reported).

Model: `Qwen/Qwen3-0.6B`

## Setup

Uses [Poetry](https://python-poetry.org/). Install it once (`pipx install poetry`), then from the repo root:

```bash
poetry install             # creates the venv and installs runtime + dev deps from poetry.lock
```

Run commands inside the venv with `poetry run`, e.g. `poetry run pytest tests/`.

## Model

Download once into `weights/` (git-ignored):

```bash
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
```

## Reference outputs

Run from the repo root:

```bash
poetry run python reference/make_golden.py   # writes both files below
```

Two reference files, one per setting, so each test compares against the file for the path it runs:
- `reference/golden_nocache.json`: Hugging Face with `use_cache=False` (the stage 1 path).
- `reference/golden_cache.json`: Hugging Face with `use_cache=True` (the stage 4 path).

## Tests

```bash
poetry run pytest tests/
```

## Benchmarks

Stage 1 benchmark: one request at a time, greedy, no KV cache. Run from the repo root (on the GPU VM):

```bash
poetry run python -m bench.run --stage 01 --prompt-lens 128 512 --output-len 128
```

It prints one line per prompt length (TTFT, ITL, E2E, output tok/s, peak memory) and writes `results/stage-01-<commit>/result.json` with the environment, the protocol, and every request's token timestamps. Options: `--requests` (measured, default 10), `--warmup` (default 2), `--seed`, `--device`.

Sampling (stage 2): `--temperature` (default 0 = greedy), `--top-k` (default 0 = off), `--top-p` (default 1.0 = off). The sampling settings are recorded in the result file's protocol block. Stage 2 run:

```bash
poetry run python -m bench.run --stage 02 --prompt-lens 128 256 512 --output-len 128 --temperature 0.8 --top-k 50 --top-p 0.95
```

Compare it with the stage 1 greedy run to measure the sampling overhead.

KV cache (stage 4): decoding keeps the keys and values of every token so far, so each step runs the model on one new token. `--output-len` takes several values here, and the result folder records the protocol `kv_cache: true`. The baseline is the same code with the cache off (the stage 1 behaviour), so the comparison runs on the same commit:

Correctness gate first. Golden references exist for both settings (`reference/golden_nocache.json`, `reference/golden_cache.json`), and `tests/test_golden.py` checks each against the path it names. Benchmark numbers only count once these pass:

```bash
poetry run pytest tests/test_golden.py -v
poetry run pytest tests/ -v
```

Benchmark, cache on and then off, on the same commit and workload:

```bash
poetry run python -m bench.run --stage 04 --prompt-lens 128 512 --output-len 64 256 1024
poetry run python -m bench.run --stage 04-nocache --no-kv-cache --prompt-lens 128 512 --output-len 64 256 1024
```

Each run writes `results/stage-04-<commit>/result.json` and `results/stage-04-nocache-<commit>/result.json`, so the two never overwrite each other. Each log line gives the output length, TTFT, ITL, E2E, tok/s and peak memory.

Per-run charts:

```bash
poetry run python -m bench.plot results/stage-04-<commit>/result.json
poetry run python -m bench.plot results/stage-04-nocache-<commit>/result.json
```

Cache vs no-cache comparison (table on stdout, charts in `results/stage-04-compare/`):

```bash
poetry run python -m bench.compare_kv \
    results/stage-04-<commit>/result.json \
    results/stage-04-nocache-<commit>/result.json
```

`compare_kv` reads each file's `protocol.kv_cache` flag, so the argument order does not matter. It writes `kv_itl.png` (mean ITL, cache solid, no cache dashed) and `kv_memory.png` (peak memory, same styles), and prints the E2E speedup per configuration.

`bench.plot` writes `itl_vs_output.png` (mean ITL against output length, one line per prompt length) next to `itl.png` and `latency.png`. With the cache, ITL should stay flat as output grows. Without it, each step reruns the whole sequence, so ITL rises with length. Peak memory grows with the cache: about 112 KiB per token for Qwen3-0.6B in bf16 (2 × 28 layers × 8 KV heads × 128 head dim × 2 bytes), reserved for prompt + output.

## Serving benchmark (stage 3)

Stage 3 serves the model over HTTP and drives it at several concurrency levels. The serving stack is four processes: the HTTP frontend, a tokenizer, the engine (which owns the model and runs one request at a time, FIFO), and a detokenizer. They talk over ZMQ `PUSH`/`PULL` sockets on local `ipc://` addresses. The benchmark runs the frontend on 127.0.0.1 and starts the others itself. Run from the repo root (on the GPU VM, ideally in tmux, since the concurrency-64 runs take several minutes). Run both APIs:

```bash
poetry run python -m bench.run_http --api token --stage 03 --prompt-lens 128 256 --output-len 128 --concurrency 1 4 16 64
poetry run python -m bench.run_http --api completions --stage 03 --prompt-lens 128 256 --output-len 128 --concurrency 1 4 16 64
poetry run python -m bench.plot_http results/stage-03-completions-<commit>/result.json
poetry run python -m bench.plot_compare results/stage-03-token-<commit>/result.json results/stage-03-completions-<commit>/result.json
```

`plot_compare` writes `compare_e2e.png` (E2E p50 for each API) and `ttft_vs_queue.png` (TTFT against server-side queue wait) into `results/stage-03-compare/`.

Each run writes `results/stage-03-<api>-<commit>/result.json`. Options: `--requests` (measured per configuration, default 64), `--warmup` (default 2), `--port` (default 8000). The result file records whether the served output matched direct generation for the first request, and the tokenizer timings for the completions run. The charts are `http_latency.png` and `http_throughput.png`.

Workload: seeded random ids drawn from single-token ASCII pieces (`ascii_token_pool`), so the same token sequence reaches the model in both runs. This differs from the stage 1 workload (random ids below `vocab - 1024`), so stage 3 numbers are not comparable with stage 1 directly. The completions run decodes the ids to text before sending; `prompt_token_mismatches` in each config counts requests where the server's tokenization changed the length. It should be 0.

### API

`/v1/completions` and `/v1/chat/completions` follow the OpenAI shapes: request fields (`model`, `prompt` or `messages`, `max_tokens`, `temperature`, `top_p`, `seed`, `stream`), `object` names, `choices` with `finish_reason`, `usage`, the SSE stream (`data: {...}` events, then `data: [DONE]`), and OpenAI-style 400 errors. Defaults follow OpenAI (`temperature` 1.0, `max_tokens` 16).

- Not supported (400): `n` other than 1, `logprobs`.
- Accepted and ignored: other OpenAI fields (`stop`, `presence_penalty`, `tools`, ...).
- Extensions, not in OpenAI: `top_k`, `ignore_eos`.
- Not OpenAI: `/generate`, the token-id endpoint the benchmark uses for the token run. It takes `input_ids` and streams `{"token": id}` lines, with no tokenizer involved.
- Not implemented: `usage` streaming options, tool calls, multi-choice output, and the Responses API.

### Request lifecycle

Path: frontend → tokenizer → engine → detokenizer → frontend (`impl/pipeline/`).

- Each request gets a uid, returned as `X-Request-Id` and used in the response `id` (`cmpl-<uid>`, `chatcmpl-<uid>`).
- The frontend runs the Chapter 5 reply design: one shared listener takes every reply from the detokenizer and appends it to `ack_map[uid]`, then sets `event_map[uid]`. Each request waits on its event, clears it, swaps its list for an empty one, and yields what it took.
- Tokenizer: encodes the prompt (text or chat template) in its own process, so the frontend's event loop never blocks on it.
- Engine: a FIFO queue (`--max-queue`, default 256). A full queue returns 503 with `Retry-After`. It runs one request at a time, with no scheduler. `X-Queue-Wait-Ms` gives the time from enqueue to start; the benchmark records it per request (`queue_wait_p50_ms`, `queue_wait_p95_ms` per config).
- Detokenizer: a separate process keeps a streaming decoder per text request, so text work is off the engine's critical path.
- Credits: each request gets `--buffer-tokens` (default 64) credits. The engine spends one per token. The frontend returns one (an `Ack`) each time the client reads a token. A slow reader therefore slows the engine instead of letting tokens pile up. If no ack arrives for `stall_timeout_s` (default 30 s), the request is cancelled and the stream ends with an error.
- If the client leaves before the request ends, the frontend sends `Abort`. The engine removes a queued request or stops a running one before its next step.
- Transport: ZMQ `PUSH`/`PULL` over `ipc://`. Chapter 5 uses ZMQ for the same hops. The engine's queue is an in-process FIFO, not a ZMQ queue.
- Gaps: a non-streaming request is not checked for disconnects. The 503 path, the stall timeout and the abort path are not covered by automated tests; they need a live server to check. The aborted-before-arrival set in the engine is not pruned.

### Text overhead

Text handling adds two costs on the server: encoding the prompt (once per request, before the first token) and detokenizing (one decode of the whole output per token, so O(n²) per request). To measure the overhead, compare the two runs at the same concurrency:

- At concurrency 1: overhead ≈ E2E p50 (completions) − E2E p50 (token). This is the cost users see end to end.
- Expected per-request cost in isolation: `tokenizer_overhead` in the completions result file (`encode_ms_by_prompt_len`, `stream_detokenize_ms_per_request`, `stream_detokenize_us_per_token`, `full_decode_ms`). These are medians with no server or model running, so they show where the time goes; the A/B difference also includes JSON and SSE framing.
- Where the cost lands now: tokenization runs in the tokenizer process and detokenization in the detokenizer process. Neither blocks the frontend's event loop or the engine's model step, but they still add latency to each request, and the detokenizer's work per token is on the request's path. At high concurrency, compare the completions and token runs at 16 and 64 to see whether the extra hops change queue wait (`queue_wait_p95_ms`).

Each run gets its own folder, `results/stage-01-<commit>/`, which is committed so results can be compared across commits.

To chart a result file:

```bash
poetry run python -m bench.plot results/stage-01-<commit>/result.json
```

This writes `itl.png` (inter-token latency against output token number, one line per prompt length) and `latency.png` (TTFT and E2E p50 against prompt length) into the same folder.

Matplotlib is a dependency. After pulling this change on a machine, run `poetry lock` and `poetry install` so `poetry.lock` includes it.

## Layout

```
impl/
  config.py        ModelConfig read from config.json (+ EOS ids from generation_config.json)
  layers.py        shared blocks: RMSNorm, RoPE, GQA attention, gated MLP
  models/
    base.py        CausalLM base class (forward contract)
    qwen3.py       Qwen3 built from the shared layers
    __init__.py    REGISTRY: config.architectures[0] -> model class
  loader.py        build model + load safetensors weights
  sampling.py      next-token choice: greedy, or temperature / top-k / top-p
  kv_cache.py      preallocated per-layer keys and values for one request (stage 4)
  generate.py      generation loop, KV cache on by default (use_cache=False is stage 1); greedy is temperature 0
  tokenizer.py     text <-> ids with the model's tokenizer; streaming detokenizer (stage 3)
  server.py        frontend (HTTP): OpenAI-style /v1/completions and /v1/chat/completions, /generate; reply listener (stage 3)
  pipeline/
    messages.py    what the processes send each other (Tokenize, Request, Ack, Abort, Event)
    engine.py      engine process: FIFO queue, one request at a time, credits, cancellation (no scheduler)
    tokenizer_proc.py    tokenizer process
    detokenizer.py       detokenizer process: one streaming decoder per text request
    launch.py      addresses and process startup (spawn); control channel for the benchmark
bench/
  workload.py      seeded synthetic prompts
  metrics.py       TTFT, ITL, E2E, tok/s from token timestamps
  run.py           benchmark CLI, writes results/<run>/result.json
  client.py        closed-loop HTTP load generator (stage 3)
  run_http.py      HTTP benchmark CLI, concurrency sweep (stage 3)
  plot_http.py     charts for the HTTP result file (stage 3)
tests/
  test_layers.py   CPU unit tests for the shared layers
  test_forward.py  logits vs Hugging Face (needs model, runs on CPU)
  test_golden.py   greedy outputs vs golden_nocache.json (use_cache=False) and golden_cache.json (use_cache=True) (needs model)
  test_bench.py    benchmark metrics and workload (no model)
  test_sampling.py sampler masks and distributions (no model)
  test_server.py   full pipeline in threads over ipc: API shapes, output vs direct generate(), 503, one-token buffer (stand-in model, no weights)
  test_generate_cancel.py  generate() stops when its cancel event is set (no weights)
  test_detokenizer.py  streamed text deltas add up to the full decode (no weights)
  test_kv_cache.py     cached logits and tokens match the no-cache forward; chunked prefill; capacity (tiny random model)
```

To add a model family: add `impl/models/<family>.py` with a `CausalLM` subclass built from `impl/layers.py`, then register it in `impl/models/__init__.py`.

## Progress

- [x] Stage 1: forward pass and greedy generation, no KV cache
- [x] Stage 2: sampling (temperature, top-k, top-p)
- [x] Stage 3: HTTP serving with streaming (concurrency sweep)
- [ ] Stage 4: KV cache (output 64/256/1024, cache on vs off)
