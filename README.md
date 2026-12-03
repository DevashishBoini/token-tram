# token-tram
An LLM inference engine built to serve requests with high throughput, low cost per token, and latency that stays within an SLA under concurrent load.

The engine is built stage by stage. Each stage adds one technique and is measured against the previous one, so every change has a number attached:

- **Throughput:** more tokens per second per GPU, and more requests served concurrently.
- **Cost:** less GPU memory and compute per generated token.
- **Latency SLA:** time to first token and inter-token latency stay within target as load rises (p50, p90 and p99 are reported).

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

One harness drives the engine in-process (no HTTP):

```bash
poetry run python -m bench serve --label dev              # Poisson arrivals; the main benchmark
poetry run python -m bench throughput --label dev         # everything at t=0
poetry run python -m bench latency --label dev            # one fixed batch
poetry run python -m bench coldstart --label dev          # fresh processes
poetry run python -m bench report                         # results/RESULTS.md and charts
./run_ladder.sh dev                                       # the whole fixed set
```

- **Variations are flags:** `--dataset shared-prefix`, `--input-len`, `--cancel-ratio`, `--kv-budget-gib`, and the engine flags (`--help` lists them).
- **Shared prefix, warm or cold:** by default the warmup requests carry the measured prefix with their own suffixes, and the cache is kept for the measured run. `--cold` empties it first, so the measured requests have to fill it. The two never share a table in the report.
- **Metrics:** TTFT (planned arrival to first token), TPOT, inter-token latency, end-to-end latency, throughput, goodput (`--goodput ttft:500 tpot:50`). p99 is left empty below 100 samples.
- **A run with wrong results is rejected:** every request must produce exactly its output length (EOS is ignored), and no KV page may stay held afterwards.
- **Repeats:** `serve` and `throughput` run three times and report the median, after separate warmup requests.
- **Output:** `results/<label>/<name>.json` with the commit, configuration, engine statistics and GPU state, and a `.log` beside it. A progress bar shows requests done, tokens per second and ETA.
- **Comparable only like for like:** the report puts runs in one table only when their workloads match.

## Engine

The engine runs many requests at once. Every engine step is one of two kinds, never both:

- **Prefill step:** prompt tokens from waiting or partly prefilled requests, packed into one forward pass. `--prefill-token-budget` caps the tokens per step. A longer prompt is chunked across steps, and its cache is reserved once, at the first chunk. A request joins decoding only when its whole prompt is in the cache.
- **Decode step:** one new token for each decoding request that has client credits.

Which kind goes next is `--schedule`:

- **`prefill-first`** (default, the original behaviour): prefill whenever it has work. A new prompt delays running requests until it is fully prefilled. The token budget bounds a step's size, not that delay.
- **`alternate`:** after a prefill step, a decode step if any request can decode. Running requests then wait for at most one prefill step between tokens, and a long prompt takes longer to reach its first token.

**Overlapped execution** (on by default, for prefill and decode alike): each step is launched on the GPU before the previous step's tokens are read. The host's reading and bookkeeping overlap with GPU compute, and a decode step takes its input tokens from the previous step's output on the device, so the host never waits just to feed the next step. A request that ends on EOS may get one extra token computed in that window; the engine drops it. Length limits are known before launch, so they cost nothing. `--no-overlap` reads each step before launching the next, which is the baseline for measuring the gain. The core is `impl/engine.py` (`add_request`, `step`, `abort`).

Admission is FIFO: the head of the queue is never skipped. `--kv-budget-gib` is converted to token positions using the model's bytes per token (about 112 KiB for Qwen3-0.6B in bf16). `--max-batch` caps the requests in flight. A request with no client credits is left out of decode steps, so a slow reader does not hold up the others. A request's output is capped at the model's context length minus its prompt. A prompt that fills the context is rejected.

## Paged KV cache

A contiguous cache reserves one buffer per request, sized for its whole sequence. Short answers leave most of that buffer unused, and the reserved space can't be given to anyone else. The paged cache splits memory into pages of `--page-size` token positions, takes them from one pool as the sequence grows, and returns them when the request ends.

**How it works here** (`impl/paged_kv.py`):

- **Pool:** one `PagePool` per model. It holds `num_pages` pages for every layer, sized from `--kv-budget-gib`, and is allocated once at start-up.
- **Block table:** each request's `PagedCache` keeps the list of its pages. Position `p` lives in page `pages[p // page_size]` at offset `p % page_size`.
- **Growth:** pages are taken when a step writes positions past the last page. Nothing is reserved in physical memory up front.
- **Release:** a request that ends returns its pages to the pool.
- **Reads:** attention needs one contiguous view, so each step gathers the request's keys and values from its pages. PagedAttention reads pages inside the kernel; this copies the history every step instead. That copy is the cost of paging here, and the benchmark measures it.

**Admission** has two modes:

- **Optimistic (the default with the paged layout):** a request is admitted when the pages for its prompt are free, with one page of headroom per running request. It takes pages as it grows. When the pool runs out, the most recently admitted request that holds pages is **preempted**: its pages are freed, and it goes back to the front of the queue. When it is admitted again it recomputes its sequence (prompt plus the output it already produced) and continues. The tokens it had produced are kept, so the output is the same as if it had never been interrupted (`test_recomputing_after_preemption_gives_the_same_logits`). A preempted request costs recomputation time, so the benefit depends on how many preemptions happen. The step statistics count them (`summary.engine.preemptions`).
- **Reserve (`--reserve-admission`):** a request reserves its whole worst case (prompt plus maximum output, rounded to pages) when admitted. Nothing is preempted, but a request that stops early still holds the rest of its reservation.

Admission is FIFO in both modes. A request that does not fit waits; the ones behind it do not overtake it.

**Decode** on pages: each step builds one slot table for the whole batch on the device (each request's slot ids, padded), and every layer then does one scatter for the new tokens and one gather for the keys and values. One attention call covers the batch, with the padding masked out. Prefill still reads each request's pages separately, since prompts are packed rather than batched. The slot ids of a request are extended once per page, not rebuilt per layer.

**Contiguous baseline:** `--contiguous-kv` keeps one buffer per request.

Tests: `tests/test_paged_kv.py` checks that paged decoding, chunked prefill and batched decoding give the same logits as the contiguous cache across page boundaries, and checks page accounting, release, pool exhaustion and page-rounded reservations.

## Prefix cache

Requests often start with the same tokens: a system prompt, a shared document, the earlier turns of a conversation. Their keys and values for those positions are identical, so computing them again for every request is wasted prefill. The prefix cache remembers which pages hold them, so a new request takes those pages and prefills only what follows. This builds on the paged cache: a shared prefix is shared pages.

**How it works here** (`impl/radix_cache.py`, used by the scheduler and engine):

- **Radix tree:** each node holds a run of whole pages: the token ids they cover and the pool page ids. The path from the root spells a token sequence, and the pages along it are its cache. Children are keyed by their first page of tokens. If a new sequence agrees with the first `k` pages of a node and then differs, the node is split in two; only the tree changes, no page moves.
- **Whole pages only:** a partly filled page is still being written by its request, so it is never shared. A cached page is full and is never written again, so sharing needs no copy-on-write.
- **Lookup at admission:** the request's sequence is matched in the tree (the prompt, or after a preemption the prompt plus its output so far). At least one token is always left to prefill: the step that finishes the prompt produces the logits for the first output token. The matched pages become the first pages of the request's cache, and its prefill starts after them.
- **Locks:** a request locks the tree node it matched while it runs. A lock counts every node up to the root, so those pages cannot be evicted under it. The lock is returned when the request ends, is preempted, or is taken back before running.
- **Publishing:** after every prefill piece, and again when a request ends, its full pages are inserted into the tree under their tokens. So a long prompt's pages can serve others while it is still being chunked. Output is not shared until its request ends. With prefill going first, another request joins a half-prefilled prompt only when that step's budget has room left. Only positions whose keys and values are stored and whose tokens are known are inserted (a step in flight can have run ahead of the tokens read). If another request already inserted the same tokens, the request switches to the tree's pages and frees its own copies. A request that failed with an error does not publish.
- **Eviction:** cached pages that no request holds count as free for admission. When the pool needs room, the engine evicts unlocked leaves, least recently used first (a parent whose last child was evicted can follow), before it preempts any request.

**What it does not do:** it is off by default and needs the paged layout with optimistic admission (`--prefix-cache` refuses `--contiguous-kv` and `--reserve-admission`). Scheduling stays FIFO and does not reorder requests to favour cache hits. Page counts are kept as running totals; an eviction walks the tree once to collect its leaves.

**Accounting:** `summary.engine.prefix_hit_tokens` and `prefix_hit_rate` count the prompt positions taken from the cache against the positions looked up (a preempted request that is admitted again is counted again). The utilization figure counts a shared page once, and includes pages that only the cache holds, so a warm cache lowers it.

Tests: `tests/test_radix_cache.py` (matching, splitting, duplicates, locks, eviction), `tests/test_paged_kv.py` (a request that starts from shared pages gets the logits of a full prefill; `free` leaves shared pages alone), `tests/test_prefix_scheduler.py` (admission, locks, publishing), and `tests/test_prefix_engine.py` (the engine on a tiny model gives the same tokens as direct generation and reports hits).

## Serving

```bash
poetry run python -m impl.serve --model weights/Qwen3-0.6B --port 8000
```

`/v1/completions` and `/v1/chat/completions` follow the OpenAI shapes: request fields (`model`, `prompt` or `messages`, `max_tokens`, `temperature`, `top_p`, `seed`, `stream`), `object` names, `choices` with `finish_reason`, `usage`, the SSE stream (`data: {...}` events, then `data: [DONE]`), and OpenAI-style 400 errors. Defaults follow OpenAI (`temperature` 1.0, `max_tokens` 16).

- Not supported (400): `n` other than 1, `logprobs`.
- Accepted and ignored: other OpenAI fields (`stop`, `presence_penalty`, `tools`, ...).
- Extensions, not in OpenAI: `top_k`, `ignore_eos`.
- Not OpenAI: `/generate`, a token-id endpoint. It takes `input_ids` and streams `{"token": id}` lines, with no tokenizer involved.
- Also served: `GET /v1/models` and `GET /health`.
- Streams: the last token's chunk carries `finish_reason`; with `stream_options.include_usage`, usage follows in its own chunk.
- Not implemented: tool calls, multi-choice output, thinking mode and the Responses API.

### Request lifecycle

Path: frontend → tokenizer → engine → detokenizer → frontend (`impl/pipeline/`).

- Each request gets a uid, returned as `X-Request-Id` and used in the response `id` (`cmpl-<uid>`, `chatcmpl-<uid>`).
- The frontend uses one shared reply listener: takes every reply from the detokenizer and appends it to `ack_map[uid]`, then sets `event_map[uid]`. Each request waits on its event, clears it, swaps its list for an empty one, and yields what it took.
- Tokenizer: encodes the prompt (text or chat template) in its own process, so the frontend's event loop never blocks on it.
- Engine: a FIFO queue (`--max-queue`). A full queue returns 503 with `Retry-After`. A prompt with token ids outside the vocabulary, or an invalid seed, is refused with 400. `X-Queue-Wait-Ms` gives the time from enqueue to start.
- Detokenizer: a separate process keeps a streaming decoder per text request. It decodes a window of recent ids, so the cost per token does not grow with the output.
- Credits: each request gets `--buffer-tokens` (default 64) credits. The engine spends one per token and the frontend returns one each time the client reads a token. With no ack for `--stall-timeout` (default 30 s) the request ends with an error.
- A client that leaves, while queued or running, sends `Abort`. If a pipeline process exits, waiting requests end with an error and `/health` returns 503.
- Transport: ZMQ `PUSH`/`PULL` over `ipc://`.

## Layout

```
impl/
  engine.py        the engine core: admit, prefill or decode, overlap, preemption
  scheduler.py     FIFO admission under max_batch and the KV budget; prefill planning
  paged_kv.py      page pool and per-request block table
  radix_cache.py   radix tree from token prefixes to KV pages, with locks and LRU eviction
  kv_cache.py      one contiguous buffer per request
  layers.py        RMSNorm, RoPE, grouped-query attention, gated MLP
  models/          CausalLM base, Qwen3, registry
  sampling.py      greedy, or temperature / top-k / top-p
  generate.py      single-request generation, the reference for the engine
  stats.py         per-step records and totals
  server.py        HTTP frontend
  serve.py         starts the server
  pipeline/        engine, tokenizer and detokenizer processes and their messages
  config.py, loader.py, tokenizer.py
bench/             the benchmark harness (python -m bench --help)
tests/             CPU tests on tiny random models; golden tests need the weights
```

To add a model family: add `impl/models/<family>.py` with a `CausalLM` subclass built from `impl/layers.py`, then register it in `impl/models/__init__.py`.
