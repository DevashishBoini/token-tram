# token-tram
Mini inference engine (learning project)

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
poetry run python reference/make_golden.py   # writes reference/golden.json
```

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
  generate.py      greedy generation, no KV cache (stage 1)
bench/
  workload.py      seeded synthetic prompts
  metrics.py       TTFT, ITL, E2E, tok/s from token timestamps
  run.py           benchmark CLI, writes results/<run>/result.json
tests/
  test_layers.py   CPU unit tests for the shared layers
  test_forward.py  logits vs Hugging Face (needs model, runs on CPU)
  test_golden.py   greedy outputs vs reference/golden.json (needs model)
  test_bench.py    benchmark metrics and workload (no model)
```

To add a model family: add `impl/models/<family>.py` with a `CausalLM` subclass built from `impl/layers.py`, then register it in `impl/models/__init__.py`.

## Progress

- [x] Stage 1: forward pass and greedy generation, no KV cache
- [ ] Stage 2: sampling
