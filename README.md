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
tests/
  test_layers.py   CPU unit tests for the shared layers
  test_forward.py  logits vs Hugging Face (needs model)
  test_golden.py   greedy outputs vs reference/golden.json (needs model)
```

To add a model family: add `impl/models/<family>.py` with a `CausalLM` subclass built from `impl/layers.py`, then register it in `impl/models/__init__.py`.

## Progress

- [x] Stage 1: forward pass and greedy generation, no KV cache
- [ ] Stage 2: sampling
