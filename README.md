# token-tram · Stage 10: CUDA graphs

[Overview](https://github.com/DevashishBoini/token-tram) · [Write-up and charts](https://devashish-boini.vercel.app/projects/token-tram) · [← Stage 09](https://github.com/DevashishBoini/token-tram/tree/stage-09) · [Stage 11 →](https://github.com/DevashishBoini/token-tram/tree/stage-11)

An LLM inference engine built one stage at a time, each stage adding one technique. Model: `Qwen/Qwen3-0.6B`.

A decode step launches many small GPU kernels one after another, and for a small model the launching costs about as much as the work. This stage records the step once and replays it.

---

## What changed and why

| What changed | Why |
|---|---|
| `impl/graphs.py`: one CUDA graph for each batch size (1, 2, 4 up to the batch limit), recorded once at start-up | Replaying a recorded step is one launch instead of hundreds |
| A step is padded up to the next recorded size, and its inputs are copied into the buffers the graph reads | A graph has fixed shapes and fixed memory |
| A graph is used only when every row of the step takes one token | A longer prompt piece has no fixed shape. A step with one runs as before, in one pass |
| `--no-graphs` on the server and the benchmark | To launch every kernel as before |
| `bench/hf.py`, `--backend hf` | Hugging Face as a baseline: one request at a time, or in static batches |
| The rate sweep (`sweep-serve-4` to `sweep-prefix-serve-64`) and goodput in `bench` and `run_shared.sh` | To see where an engine stops keeping up, and how many requests a second meet a first-token and per-token target |
| `run_serving.sh`: `vllm-graphs` and `sglang-graphs` | The same comparison with CUDA graphs on for the other two engines |

**Not changed:** scheduling, the KV cache, the prefix cache and the kernels of stage 08.

---

## Results

Direct calls to the engine on the RTX 5070 Ti, stage 09 (every kernel launched) against this stage. Decode steps of a batch of requests with 512 tokens of context.

| | Stage 09 | Stage 10 |
|---|---|---|
| Decode step, 1 request | 4.1 ms | 2.6 ms |
| Decode step, 8 requests | 4.4 ms | 3.4 ms |
| Decode step, 64 requests | 8.6 ms | 8.7 ms |
| Kernel launches per step (1, 8, 64 requests) | 260, 260, 316 | 6, 8, 8 |
| CPU time launching a step, 1 request | 1.6 ms | 0.2 ms |
| Time per token at 3.5 requests a second | 3.8 ms | 2.9 ms |

- **It helps when few requests run:** the step is short, so the cost of launching the kernels was a large part of it. At 64 requests the GPU is the limit and the step does not change.
- **Throughput does not rise:** offline, with all requests at once, the GPU is the limit, so launching kernels faster does not help.
- **A step that carries a prompt piece still launches every kernel,** because its shape is not fixed. Under heavy traffic those steps spend most of their time launching.

Results for the finished engine, with stage 11 included, are in [stage 11](https://github.com/DevashishBoini/token-tram/tree/stage-11).

---

## Run it

```bash
poetry install
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
poetry run pytest tests/                              # correctness, graphs included
poetry run python -m impl.server --port 8000          # graphs on; add --no-graphs to turn them off
```

```bash
./run_shared.sh stage-10-direct                       # the engine called directly
./run_serving.sh token-tram tram                      # every load over HTTP
VLLM_PYTHON=/path/to/vllm-env/bin/python ./run_serving.sh vllm-graphs vllm-graphs
SGLANG_PYTHON=/path/to/sglang-env/bin/python ./run_serving.sh sglang-graphs sglang-graphs
ONLY="sweep-serve-64 sweep-prefix-serve-64" ./run_serving.sh token-tram tram      # just the heaviest rate
```

The kernels are written in Triton, which needs a C compiler the first time they run. Without a system one, `conda install gcc_linux-64` and set `CC=x86_64-conda-linux-gnu-gcc`. On a machine without a GPU the engine uses the plain PyTorch path, which is how the graph tests run.
