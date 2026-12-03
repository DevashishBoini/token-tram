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
mkdir -p results
poetry run pytest tests/ -v 2>&1 | tee results/pytest.log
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

## Continuous batching benchmark (stage 5)

The engine runs many requests at once. Every engine step is one of two kinds, never both:

- **Prefill step:** prompt tokens from waiting or partly prefilled requests, packed into one forward pass. `--prefill-token-budget` caps the tokens per step. A longer prompt is chunked across steps, and its cache is reserved once, at the first chunk. A request joins decoding only when its whole prompt is in the cache.
- **Decode step:** one new token for each decoding request that has client credits.

Prefill goes first whenever it has work. A new arrival's prefill therefore delays the next decode step of running requests. The token budget bounds that delay.

**Overlapped execution** (on by default, for prefill and decode alike): each step is launched on the GPU before the previous step's tokens are read. The host's reading and bookkeeping overlap with GPU compute, and a decode step takes its input tokens from the previous step's output on the device, so the host never waits just to feed the next step. A request that ends on EOS may get one extra token computed in that window; the engine drops it. Length limits are known before launch, so they cost nothing. `--no-overlap` reads each step before launching the next, which is the baseline for measuring the gain.

Admission is FIFO and counts capacity in token positions: a request reserves prompt + max output positions, and `--kv-budget-gib` is converted to positions using the bytes per token of the model. `--max-batch` caps the requests in flight. A request with no client credits is left out of decode steps, so a slow reader does not hold up the others. A request's output is capped at the model's context length minus its prompt. A prompt that fills the context is rejected.

### What the engine implements

- **Steps:** each engine iteration runs one step, either a prefill step or a decode step, never both. Prefill goes first whenever it has work.
- **Admission:** FIFO. A request is admitted when its prompt plus its maximum output fit the KV capacity (`--kv-budget-gib`, converted to token positions with the model's bytes per token) and a request slot (`--max-batch`) is free. The head of the queue is never skipped.
- **Prefill budget and chunking:** `--prefill-token-budget` caps the prompt tokens in one prefill step. A longer prompt is split across steps, and unfinished prompts are continued first.
- **Packed prefill:** the prompt pieces of several requests run as one sequence with no padding. The projections run once over all tokens; attention runs per request against its own cache.
- **Batched decode:** each decoding request contributes one token per step. The projections run once over the batch; attention runs per request.
- **Overlap:** each step is launched on the GPU before the previous step's tokens are read. Decode steps take their input tokens from the previous step's output on the device. `--no-overlap` turns this off.
- **Output limit:** a request's output is capped at the model's context length minus its prompt. A prompt that fills the context is rejected.
- **Credits, cancellation and stalls:** a request with no free credit is skipped in decode steps. A cancelled request, or one that gets no client credit for `stall_timeout_s`, leaves the batch and releases its reservation.

### Design choices

- **Capacity is a reservation.** A request reserves its whole sequence (prompt plus maximum output) when it is admitted, rounded up to whole pages in the default paged layout. Pages are taken as the sequence grows and returned when the request ends (see the stage 6 section). `--contiguous-kv` keeps one buffer per request instead. Prefix reuse (stage 7) comes later.
- **Decode order is admission order.** Requests keep the order in which they were admitted, and each decode step lists them in that order.
- **Intermediate chunks compute no logits.** The LM head runs only for requests whose prompt completes in the step.

### Observability

Every engine step is one of two kinds, `StepKind.PREFILL` or `StepKind.DECODE` (`impl/stats.py`). Each step is recorded once, when it is launched, with:

- `requests`: prompt pieces (prefill) or decoding requests (decode) in the step;
- `tokens`: prompt tokens (prefill) or one per request (decode);
- `chunked`: prefill pieces that are only part of their prompt (0 for decode);
- `running` and `waiting`: requests admitted and queued at that moment.

The engine keeps the records in memory. The benchmark reads them through the engine's control channel: it clears them before each measured run (`reset_stats`) and reads them after (`stats`). Warmup requests are not counted.

Each configuration in the result file has:

- `summary.engine`: prefill and decode step counts, prefill and decode token totals, prefill pieces and chunked pieces (with `chunked_share`), average prefill requests per step, average and maximum decode batch, the maximum number of running requests, the peak pages in use, and `utilization` (positions stored over positions allocated, averaged over the steps that hold memory);
- `engine_steps`: every recorded step, in launch order.

The benchmark log prints the average decode batch, the maximum, the prefill step count and the chunk count for each row.

Charts from `bench.plot_http`, written into the run folder:

- `http_batching.png`: average decode batch and max running (left), prefill and decode step counts (right), against concurrency.
- `http_timeline.png`: every step of the highest-concurrency run, in order. Decode steps are blue, whole prefill steps orange, and prefill steps that include a chunk red. The vertical axis is requests in the step.

Results from before this tracing have no step statistics; `plot_http` then writes only the latency and throughput charts.

### Commands for stage 5

Run from the repo root on the GPU VM. The benchmarks are sized for a 4 GB card: one prompt length, 16 requests per configuration, and a 1.0 GiB KV budget. Run them in tmux and keep each log with `tee`.

Set up the branch and dependencies:

```bash
git fetch origin && git switch ph5/continuous-batching && git pull --ff-only
poetry install
```

Correctness gate, before reading any benchmark number:

```bash
mkdir -p results
poetry run pytest tests/ -v 2>&1 | tee results/pytest.log
```

Batched run with overlap on (the default):

```bash
poetry run python -m bench.run_http --api completions --stage 05 \
    --prompt-lens 128 --output-min 16 --output-max 512 \
    --concurrency 1 16 --requests 16 --warmup 1 \
    --max-batch 16 --kv-budget-gib 1.0 2>&1 | tee results/run-05.log
```

Batched run with overlap off:

```bash
poetry run python -m bench.run_http --api completions --stage 05-nooverlap --no-overlap \
    --prompt-lens 128 --output-min 16 --output-max 512 \
    --concurrency 1 16 --requests 16 --warmup 1 \
    --max-batch 16 --kv-budget-gib 1.0 2>&1 | tee results/run-05-nooverlap.log
```

Chunked prefill: 512-token prompts over a 384-token budget, so every prompt is split into a 384-token chunk and a 128-token chunk:

```bash
poetry run python -m bench.run_http --api completions --stage 05-chunk \
    --prompt-lens 512 --output-min 16 --output-max 512 \
    --concurrency 1 16 --requests 16 --warmup 1 \
    --max-batch 16 --kv-budget-gib 1.0 --prefill-token-budget 384 \
    2>&1 | tee results/run-05-chunk.log
```

Charts, one set per run. Replace `<commit>` with the hash in each run's `wrote ...` line:

```bash
poetry run python -m bench.plot_http results/stage-05-completions-<commit>/result.json
poetry run python -m bench.plot_http results/stage-05-nooverlap-completions-<commit>/result.json
poetry run python -m bench.plot_http results/stage-05-chunk-completions-<commit>/result.json
```

One chart for all the runs, and a table with the decode batch and chunk counts. Replace `<commit>` as above:

```bash
poetry run python -m bench.compare_runs \
    overlap=results/stage-05-completions-<commit>/result.json \
    no-overlap=results/stage-05-nooverlap-completions-<commit>/result.json \
    chunked=results/stage-05-chunk-completions-<commit>/result.json
```

This writes `results/stage-05-compare/compare_latency.png` and `compare_throughput.png`.

What to compare:

- **Overlap:** the overlap-on and overlap-off runs share the workload. Compare E2E p50 and output tok/s at concurrency 16 in `http_latency.png` and `http_throughput.png`, or in the log rows.
- **Chunked prefill:** the chunked run uses 512-token prompts, so compare it on its own. Check the `chunks` column in its log, and the step charts (`http_batching.png`, `http_timeline.png`), which show the chunked prefill steps in red.

Before reading any number, check that `served_matches_direct` is `true` in each result file.

## Paged KV cache (stage 6)

A contiguous cache reserves one buffer per request, sized for its whole sequence. Short answers leave most of that buffer unused, and the reserved space can't be given to anyone else. The paged cache splits memory into pages of `--page-size` token positions, takes them from one pool as the sequence grows, and returns them when the request ends. This follows Chapter 7 of the course (blocks, block table, logical-to-physical mapping).

**How it works here** (`impl/paged_kv.py`):

- **Pool:** one `PagePool` per model. It holds `num_pages` pages for every layer, sized from `--kv-budget-gib`, and is allocated once at start-up.
- **Block table:** each request's `PagedCache` keeps the list of its pages. Position `p` lives in page `pages[p // page_size]` at offset `p % page_size`.
- **Growth:** pages are taken when a step writes positions past the last page. Nothing is reserved in physical memory up front.
- **Release:** a request that ends returns its pages to the pool.
- **Reads:** attention needs one contiguous view, so each step gathers the request's keys and values from its pages. PagedAttention reads pages inside the kernel; this copies the history every step instead. That copy is the cost of paging here, and the benchmark measures it.

**Admission** has two modes:

- **Optimistic (the default with the paged layout):** a request is admitted when the pages for its prompt are free, with one page of headroom per running request. It takes pages as it grows. When the pool runs out, the most recently admitted request that holds pages is **preempted**: its pages are freed, and it goes back to the front of the queue. When it is admitted again it recomputes its sequence (prompt plus the output it already produced) and continues. The tokens it had produced are kept, so the output is the same as if it had never been interrupted (`test_recomputing_after_preemption_gives_the_same_logits`). A preempted request costs recomputation time, so the benefit depends on how many preemptions happen. The step statistics count them (`summary.engine.preemptions`).
- **Reserve (`--reserve-admission`):** a request reserves its whole worst case (prompt plus maximum output, rounded to pages) when admitted, as in stage 5. Nothing is preempted, but a request that stops early still holds the rest of its reservation.

Admission is FIFO in both modes. A request that does not fit waits; the ones behind it do not overtake it.

**Decode** on pages: each step builds one slot table for the whole batch on the device (each request's slot ids, padded), and every layer then does one scatter for the new tokens and one gather for the keys and values. One attention call covers the batch, with the padding masked out. Prefill still reads each request's pages separately, since prompts are packed rather than batched. The slot ids of a request are extended once per page, not rebuilt per layer.

**Contiguous baseline:** `--contiguous-kv` keeps one buffer per request, as in stage 5. The result file records the layout (`kv_layout`).

Tests: `tests/test_paged_kv.py` checks that paged decoding, chunked prefill and batched decoding give the same logits as the contiguous cache across page boundaries, and checks page accounting, release, pool exhaustion and page-rounded reservations.

### Commands for stage 6

Same 4 GB settings as stage 5: one prompt length, 16 requests per configuration, a 1.0 GiB KV budget.

Correctness gate:

```bash
mkdir -p results
poetry run pytest tests/ -v 2>&1 | tee results/pytest.log
```

Paged run (the default layout):

```bash
poetry run python -m bench.run_http --api completions --stage 06-paged \
    --prompt-lens 128 --output-min 16 --output-max 512 \
    --concurrency 1 16 --requests 16 --warmup 1 \
    --max-batch 16 --kv-budget-gib 1.0 --page-size 16 2>&1 | tee results/run-06-paged.log
```

Contiguous baseline, the same workload:

```bash
poetry run python -m bench.run_http --api completions --stage 06-contig --contiguous-kv \
    --prompt-lens 128 --output-min 16 --output-max 512 \
    --concurrency 1 16 --requests 16 --warmup 1 \
    --max-batch 16 --kv-budget-gib 1.0 2>&1 | tee results/run-06-contig.log
```

Admission comparison: the same paged layout with the worst-case reservation, so only admission differs:

```bash
poetry run python -m bench.run_http --api completions --stage 06-reserve --reserve-admission \
    --prompt-lens 128 --output-min 16 --output-max 512 \
    --concurrency 1 16 --requests 16 --warmup 1 \
    --max-batch 16 --kv-budget-gib 1.0 --page-size 16 2>&1 | tee results/run-06-reserve.log
```

Comparison, one chart and a table with the KV utilization column. Replace `<commit>` with the hash in each run's `wrote ...` line:

```bash
poetry run python -m bench.compare_runs --out results/stage-06-compare \
    paged=results/stage-06-paged-completions-<commit>/result.json \
    contig=results/stage-06-contig-completions-<commit>/result.json
```

What to compare:

- **Memory:** `KV used/alloc` in the table, which is the utilization above. The paged run should be close to 1, since only the last page of each request is partly empty. The contiguous ratio is the share of its reservation that requests actually fill, which is the waste the reservation causes.
- **Speed:** E2E p50, tok/s and ITL at concurrency 16. The gather copy shows up here as ITL that grows with output length. If the gap is large, that is the cost of reading pages without a kernel.
- **Concurrency:** the paged run with optimistic admission should admit more requests at the same budget, and the decode batch should be larger. Compare it with `--reserve-admission` (same layout, worst-case admission): that isolates admission from layout.
- **Preemptions:** `summary.engine.preemptions` in the result file. Each one is recomputation, so count them with the throughput.

The benefit appears when outputs are shorter than the maximum: optimistic admission admits more requests than their worst case would allow, and the pages they do not use go to other requests. When outputs are long, preemptions cost recomputation, and the throughput can fall. The comparison below shows which case the workload is in.

## Prefix cache (stage 7)

Requests often start with the same tokens: a system prompt, a shared document, the earlier turns of a conversation. Their keys and values for those positions are identical, so computing them again for every request is wasted prefill. The prefix cache remembers which pages hold them, so a new request takes those pages and prefills only what follows. This builds on the paged cache: a shared prefix is shared pages.

**How it works here** (`impl/radix_cache.py`, used by the scheduler and engine):

- **Radix tree:** each node holds a run of whole pages: the token ids they cover and the pool page ids. The path from the root spells a token sequence, and the pages along it are its cache. Children are keyed by their first page of tokens. If a new sequence agrees with the first `k` pages of a node and then differs, the node is split in two; only the tree changes, no page moves.
- **Whole pages only:** a partly filled page is still being written by its request, so it is never shared. A cached page is full and is never written again, so sharing needs no copy-on-write.
- **Lookup at admission:** the request's sequence is matched in the tree (the prompt, or after a preemption the prompt plus its output so far). At least one token is always left to prefill: the step that finishes the prompt produces the logits for the first output token. The matched pages become the first pages of the request's cache, and its prefill starts after them.
- **Locks:** a request locks the tree node it matched while it runs. A lock counts every node up to the root, so those pages cannot be evicted under it. The lock is returned when the request ends, is preempted, or is taken back before running.
- **Publishing:** when a prompt finishes prefill, and again when a request ends, its full pages are inserted into the tree under their tokens. Only positions whose keys and values are stored and whose tokens are known are inserted (a step in flight can have run ahead of the tokens read). If another request already inserted the same tokens, the request switches to the tree's pages and frees its own copies. A request that failed with an error does not publish.
- **Eviction:** cached pages that no request holds count as free for admission. When the pool needs room, the engine evicts unlocked leaves, least recently used first (a parent whose last child was evicted can follow), before it preempts any request.

**What it does not do:** it is off by default and needs the paged layout with optimistic admission (`--prefix-cache` refuses `--contiguous-kv` and `--reserve-admission`). Scheduling stays FIFO and does not reorder requests to favour cache hits. The tree walks all nodes to evict, which is fine for the sizes here.

**Accounting:** `summary.engine.prefix_hit_tokens` and `prefix_hit_rate` count the prompt positions taken from the cache against the positions looked up (a preempted request that is admitted again is counted again). `KV used/alloc` counts a shared page once, and includes pages that only the cache holds, so a warm cache lowers it.

Tests: `tests/test_radix_cache.py` (matching, splitting, duplicates, locks, eviction), `tests/test_paged_kv.py` (a request that starts from shared pages gets the logits of a full prefill; `free` leaves shared pages alone), `tests/test_prefix_scheduler.py` (admission, locks, publishing), and `tests/test_prefix_engine.py` (the engine on a tiny model gives the same tokens as direct generation and reports hits).

### Commands for stage 7

Same 4 GB settings as stage 6. Use the token API: the completions route re-tokenizes the prompt text, which can change where the shared prefix ends (see the known issue under stage 3). `--shared-prefix-len 96` makes the first 96 tokens of every 128-token prompt the same, which is 6 full pages of 16. Each configuration starts with an empty cache, and its warmup requests fill it with the shared prefix.

Correctness gate:

```bash
mkdir -p results
poetry run pytest tests/ -v 2>&1 | tee results/pytest.log
```

Paged baseline on the shared-prefix workload (no cache):

```bash
poetry run python -m bench.run_http --api token --stage 07-base \
    --prompt-lens 128 --shared-prefix-len 96 --output-min 16 --output-max 128 \
    --concurrency 1 16 --requests 16 --warmup 2 \
    --max-batch 16 --kv-budget-gib 1.0 2>&1 | tee results/run-07-base.log
```

The same workload with the prefix cache:

```bash
poetry run python -m bench.run_http --api token --stage 07-prefix --prefix-cache \
    --prompt-lens 128 --shared-prefix-len 96 --output-min 16 --output-max 128 \
    --concurrency 1 16 --requests 16 --warmup 2 \
    --max-batch 16 --kv-budget-gib 1.0 2>&1 | tee results/run-07-prefix.log
```

The cost when nothing is shared: random prompts with the cache on. Compare it with the baseline above, which computes the same amount of work:

```bash
poetry run python -m bench.run_http --api token --stage 07-unique --prefix-cache \
    --prompt-lens 128 --output-min 16 --output-max 128 \
    --concurrency 1 16 --requests 16 --warmup 2 \
    --max-batch 16 --kv-budget-gib 1.0 2>&1 | tee results/run-07-unique.log
```

Comparison. Replace `<commit>` with the hash in each run's `wrote ...` line:

```bash
poetry run python -m bench.compare_runs --out results/stage-07-compare \
    base=results/stage-07-base-token-<commit>/result.json \
    prefix=results/stage-07-prefix-token-<commit>/result.json \
    unique=results/stage-07-unique-token-<commit>/result.json
```

What to compare:

- **Hit rate:** the `prefix hit` column. With a 96-token shared prefix in 128-token prompts the expected rate is about 75% (96 of 128 positions); the base run shows 0%.
- **Prefill work:** `prefill_tokens` in the result file and TTFT p50. The prefix run should prefill about a quarter of the tokens, and its time to first token should drop, most of all at concurrency 16 where prompts queue behind each other.
- **Throughput and E2E:** tok/s and E2E p50 at concurrency 16. Output lengths are short here (16 to 128), so prefill is a large share of each request and the saving shows.
- **Overhead:** the unique run against the base run. Hit rate should be near 0% and throughput close to the base; the gap is the cost of matching, publishing and the pages the cache keeps.
- **Correctness:** `served_matches_direct` must be true in the prefix run.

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

Workload: seeded random ids drawn from single-token ASCII pieces (`ascii_token_pool`), so the token route gets the same ids the generator drew. The completions route does not: see the known issue below. This differs from the stage 1 workload (random ids below `vocab - 1024`), so stage 3 numbers are not comparable with stage 1 directly. The completions run decodes the ids to text before sending; `prompt_token_mismatches` in each config counts requests where the server's tokenization changed the length. Non-zero values mean the completions prompt changed length. For the measured runs it did for almost every request.

### Known issue: completions prompts change length

The completions benchmark sends each prompt as text. The ids come from `ascii_token_pool`, which checks each piece on its own: each one decodes to text that encodes back to the same single id. The benchmark joins 128 pieces into one string, and the tokenizer re-encodes the whole string. Its pre-tokenizer groups neighbouring pieces differently, so the token count changes. Measured on Qwen3-0.6B with `prompt_len 128` and seed 0, the re-encoded prompts had 134, 132 and 131 tokens.

What this affects:

- **Labels:** a completions run's prompt length is not the labelled one. `prompt_token_mismatches` was 16 of 16 in the stage 6 runs.
- **Text overhead:** the token route and the completions route send different ids, so their difference is not the cost of the text handling alone.
- **Output check:** `served_matches_direct` compares against generation from the original ids, so it can fail for this reason, not because of the engine.
- **Chunked prefill:** a prompt that is only a little longer than the budget left in a step splits into a chunk. Some runs show chunks for this reason, not because of the scheduler.

Until this is fixed, use the token route for comparisons of scheduling and memory. The stage 5 and stage 6 comparisons are fair between their own runs, since both get the same text, but their absolute prompt lengths are not the labelled ones.

```bash
poetry run python -m bench.run_http --api token --stage 06-token \
    --prompt-lens 128 --output-min 16 --output-max 512 \
    --concurrency 1 16 --requests 16 --warmup 1 \
    --max-batch 16 --kv-budget-gib 1.0 --page-size 16 2>&1 | tee results/run-06-token.log
```

To check the lengths for a workload, run:

```bash
poetry run python - <<'EOF'
from transformers import AutoTokenizer
from bench.workload import make_requests, ascii_token_pool
tok = AutoTokenizer.from_pretrained("weights/Qwen3-0.6B")
pool = ascii_token_pool(tok, 151936)
reqs = make_requests(vocab_size=151936, prompt_len=128, output_len=16, count=3, seed=0, pool=pool)
for r in reqs:
    print(len(r.prompt_ids), len(tok.encode(tok.decode(r.prompt_ids), add_special_tokens=False)))
EOF
```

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
- The frontend uses one shared reply listener: takes every reply from the detokenizer and appends it to `ack_map[uid]`, then sets `event_map[uid]`. Each request waits on its event, clears it, swaps its list for an empty one, and yields what it took.
- Tokenizer: encodes the prompt (text or chat template) in its own process, so the frontend's event loop never blocks on it.
- Engine: a FIFO queue (`--max-queue`, default 256). A full queue returns 503 with `Retry-After`. Stage 3 ran one request at a time; stage 5 batches them (see the stage 5 section). `X-Queue-Wait-Ms` gives the time from enqueue to start; the benchmark records it per request (`queue_wait_p50_ms`, `queue_wait_p95_ms` per config).
- Detokenizer: a separate process keeps a streaming decoder per text request, so text work is off the engine's critical path.
- Credits: each request gets `--buffer-tokens` (default 64) credits. The engine spends one per token. The frontend returns one (an `Ack`) each time the client reads a token. A slow reader therefore slows the engine instead of letting tokens pile up. If no ack arrives for `stall_timeout_s` (default 30 s), the request is cancelled and the stream ends with an error.
- If the client leaves before the request ends, the frontend sends `Abort`. The engine removes a queued request or stops a running one before its next step.
- Transport: ZMQ `PUSH`/`PULL` over `ipc://`. ZMQ carries the same hops. The engine's queue is an in-process FIFO, not a ZMQ queue.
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
  paged_kv.py      page pool and per-request block table, for paged KV (stage 6)
  radix_cache.py   radix tree from token prefixes to KV pages, with locks and LRU eviction (stage 7)
  generate.py      generation loop, KV cache on by default (use_cache=False is stage 1); greedy is temperature 0
  tokenizer.py     text <-> ids with the model's tokenizer; streaming detokenizer (stage 3)
  server.py        frontend (HTTP): OpenAI-style /v1/completions and /v1/chat/completions, /generate; reply listener (stage 3)
  pipeline/
    messages.py    what the processes send each other (Tokenize, Request, Ack, Abort, Event)
    engine.py      engine process: continuous batching loop (admit, prefill, one decode step over the batch), credits, cancellation
  scheduler.py     admission under max_batch and the KV budget; FIFO; prefill planning under a token budget (stage 5)
  stats.py         step tracing: StepKind, per-step records, totals for the benchmark (stage 5)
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
  compare_runs.py  several HTTP runs on shared charts, with a table (stage 5)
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
  test_paged_kv.py     paged decoding matches the contiguous cache; batched paged decode; recomputation after preemption (tiny random model)
  test_preemption.py   optimistic admission, preemption, replay and un-admission on a real page pool (no model)
  test_radix_cache.py  prefix tree: match, split, duplicates, locks, eviction (no model, no torch)
  test_prefix_scheduler.py  prefix matching at admission, locks, publishing, eviction-aware admission (no model)
  test_prefix_engine.py     engine with the prefix cache: same tokens as direct generation, hits reported (tiny random model)
  test_batch.py        batched decode matches one request at a time; scheduler admission rules and worked schedule (tiny random model)
  test_stats.py        step records, totals, reset and snapshot (no model)
  test_plot_http.py    HTTP benchmark charts, including the step charts (synthetic results)
  test_compare_runs.py label parsing, rows, table and the shared charts (synthetic results)
```

To add a model family: add `impl/models/<family>.py` with a `CausalLM` subclass built from `impl/layers.py`, then register it in `impl/models/__init__.py`.

## Progress

- [x] Stage 1: forward pass and greedy generation, no KV cache
- [x] Stage 2: sampling (temperature, top-k, top-p)
- [x] Stage 3: HTTP serving with streaming (concurrency sweep)
- [ ] Stage 4: KV cache (output 64/256/1024, cache on vs off)
- [ ] Stage 5: continuous batching (sampled output 16 to 512, concurrency 16 and 64, batch vs one-at-a-time)
- [ ] Stage 6: paged KV cache (page pool and block table; utilization against the contiguous baseline)
- [ ] Stage 7: prefix cache (radix tree over token prefixes; shared-prefix workload, hit rate, prefill saved)
